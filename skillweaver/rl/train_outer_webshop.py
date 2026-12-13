"""Outer-Loop RL (Dynamic Curriculum Bandit) for WebShop Skill-Policy Co-Evolution.

Runs transactional skill-library evolution rounds driven by a frozen Student
policy (Base 7B for M2 ablation, or GRPO-trained LoRA adapter π_1 for Stage 2
co-evolution):
  0. Optional full-pool diagnostic bootstrap on `train_feedback` to measure
     exact per-arm gap rates and dynamically birth arms from residual clusters.
  1. Choose an arm via `DynamicCurriculumBandit` (Gap-Weighted Discounted UCB).
  2. Sample arm-aligned tasks strictly from `train_explore` and run Teacher
     exploration in a transactional sandbox KB copy (with AST + NoveltyGate +
     ReplayGate).
  3. Short-circuit if no new/upgraded verified skill passed gating (saves eval
     compute).
  4. Otherwise run paired `before` vs `after` evaluation with the frozen Student
     on the full fixed panel. Accept only positive mean reward changes.
  5. Update bandit rewards, refresh empirical gap rates / dynamic arm birth &
     retirement, and persist Dashboard-compatible `curriculum_bandit.json` and
     `feedback_rounds.json`.
"""
from __future__ import annotations

import argparse
import ast
import math
import asyncio
import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import requests
from .validation import admission_panel

from .curriculum_bandit import (
    ArmSpec,
    DynamicCurriculumBandit,
    paired_feedback,
)
from .data import load_manifest, select_tasks, digest
from .evaluation_batching import add_evaluation_arguments, policy_batching_kwargs, run_evaluation_tasks
from .local_policy import ContextBudgetError, LocalToolPolicy, PolicyOutputError, load_policy
from .outer_curriculum import OuterArmCurriculum, select_explore_tasks_for_arm
from skillweaver.retrieval.hybrid_router import preflight_semantic_model
from .runtime import PROTOCOL, atomic_json, opened_item_stats, verify_live_dataset
from .train_webshop import kb_fingerprint


def copy_kb_snapshot(src_prefix: str | Path, dst_prefix: str | Path) -> Path:
    """Copy a KB snapshot (`*_code.py`, `*_metadata.json`, etc.) to a new prefix."""
    src = Path(src_prefix)
    dst = Path(dst_prefix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    matched = sorted(src.parent.glob(src.name + "*"))
    if not matched:
        raise FileNotFoundError(f"KB snapshot not found for prefix: {src_prefix}")
    for path in matched:
        if path.is_file():
            suffix = path.name[len(src.name):]
            shutil.copy2(path, dst.parent / (dst.name + suffix))
    return dst


def runtime_kb_fingerprint(prefix: str | Path) -> str:
    """Only executable AST and actual tool contracts affect admission."""
    from skillweaver.knowledge_base.knowledge_base import skill_runtime_views
    names = list_verified_skill_names(prefix)
    return digest(skill_runtime_views(Path(f"{prefix}_code.py").read_text(),
        json.loads(Path(f"{prefix}_metadata.json").read_text()), names))


def find_latest_kb_prefix(explore_dir: str | Path) -> Path | None:
    """Locate the latest `iter_*/kb_post` prefix produced inside a sandbox exploration run."""
    root = Path(explore_dir)
    if not root.is_dir():
        return None
    iter_dirs = sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name.startswith("iter_")],
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1,
    )
    for it_dir in reversed(iter_dirs):
        if (it_dir / "kb_post_code.py").exists() and (it_dir / "kb_post_metadata.json").exists():
            return it_dir / "kb_post"
    return None


def list_verified_skill_names(kb_prefix: str | Path) -> set[str]:
    meta_path = Path(f"{kb_prefix}_metadata.json")
    if not meta_path.exists():
        return set()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fns = meta.get("functions") or {}
    return {
        name for name, info in fns.items()
        if isinstance(info, dict) and info.get("verified", True) and info.get("test_count", 1) > 0
    }


def assess_feedback(tasks, before, after, new_skills, *, full):
    ids = [task["task_id"] for task in tasks]
    result = paired_feedback(ids, before, after)
    calls = {name: sum(row["tool_usage"].get(name, 0) for row in after) for name in new_skills}
    multi = {t["task_id"] for t in tasks if len(t["goal_options"]) >= 2}
    old = {row["task_id"]: row for row in before}
    opt = [row["r_opt"] - old[row["task_id"]]["r_opt"] for row in after if row["task_id"] in multi]
    delta_opt = math.fsum(opt) / len(opt) if opt else None
    gain = result["delta_reward"]
    reasons = [] if gain > 0 else ["no_full_gain" if full else "no_screen_gain"]
    result.update(accept=not reasons, reasons=reasons, calls_by_skill=calls,
                  bandit_reward=min(0.0, gain) if reasons else gain,
                  delta_success_rate=result["delta_successes"] / len(tasks),
                  multi_axis_count=len(multi), delta_multi_axis_r_opt=delta_opt,
                  mean_steps_delta=math.fsum(row["decision_steps"] - old[row["task_id"]]["decision_steps"]
                                             for row in after) / len(tasks))
    return result


async def evaluate_candidate(screen, pool, new_skills, evaluate):
    """Complete the original screen to a full paired panel without double-counting."""
    before, after = await evaluate(screen)
    first = assess_feedback(screen, before, after, new_skills, full=False)
    seen = set(first["task_ids"])
    remaining = [t for t in pool if t["task_id"] not in seen]
    if remaining:
        more_before, more_after = await evaluate(remaining)
        before = before + more_before
        after = after + more_after
    final = assess_feedback(pool, before, after, new_skills, full=True)
    return {**final, "stage": "full", "screen": first}, before, after


def enrich_feedback_row(
    task: dict[str, Any],
    eval_row: dict[str, Any],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Attach diagnostic telemetry (not_offered, press count, ref_in_page1, tool usage) to an eval row."""
    ref_asin = str(task.get("reference_asin") or "")
    goal_opts = task.get("goal_options") or {}
    press_count = 0
    not_offered_count = 0
    pages_visited: set[int] = set()
    ref_in_page1: bool | None = None
    tool_usage: dict[str, int] = {}
    trace = []

    from .runtime import executed_tool_calls
    for tc in executed_tool_calls(actions):
        name = str(tc.get("name") or "")
        if name:
            tool_usage[name] = tool_usage.get(name, 0) + 1
        args = tc.get("arguments") or {}
        if name == "prim_press_option":
            press_count += 1
        if name == "prim_search_products":
            try:
                pages_visited.add(int(args.get("page_number") or 1))
            except (TypeError, ValueError):
                pages_visited.add(1)
        out = tc['execution_result'].get("output")
        trace.append({"tool": name, "status": str(out.get("status") or "")[:50] if isinstance(out, dict) else ""})
        if isinstance(out, dict):
            if out.get("status") == "not_offered":
                not_offered_count += 1
            items = out.get("results") or out.get("items")
            if isinstance(items, list) and ref_asin and ref_in_page1 is None:
                asins = {
                    str(it.get("asin") or it.get("label") or "")
                    for it in items if isinstance(it, dict)
                }
                if asins:
                    ref_in_page1 = ref_asin in asins

    miss_parts = []
    if eval_row["r_type"] < 0.9999:
        miss_parts.append("type")
    if eval_row["r_att"] < 0.9999:
        miss_parts.append("att")
    if eval_row["r_opt"] < 0.9999:
        miss_parts.append("opt")
    if eval_row["r_price"] < 0.9999:
        miss_parts.append("price")
    summary_parts = [f"miss:{'+'.join(miss_parts)}" if miss_parts else "ok"]
    summary_parts.append(f"opened:{eval_row.get('items_opened', 0)}")
    if ref_in_page1 is False:
        summary_parts.append("search:not_in_page1")
    if not_offered_count > 0:
        summary_parts.append("not_offered")
    if eval_row.get("error_type"):
        summary_parts.append(f"error:{eval_row['error_type']}")

    return {
        **eval_row,
        "task_id": str(task["task_id"]),
        "goal_options_count": len(goal_opts) if isinstance(goal_opts, dict) else 0,
        "press_option_count": press_count,
        "not_offered_count": not_offered_count,
        "search_pages_visited": max(1, len(pages_visited)) if pages_visited else 0,
        "ref_in_page1": ref_in_page1,
        "tool_usage": tool_usage,
        "tool_trace": trace[:24],
        "failure_summary": " ".join(summary_parts),
    }


def make_llm_arm_proposer(teacher_lm):
    """Wrap SkillWeaver LM into a structured ArmSpec proposer for residual clusters."""
    def _propose(cluster: list[dict[str, Any]], existing_ids: list[str]) -> dict[str, Any] | None:
        samples = "\n".join(
            f"- task={c.get('task_id')} reward={c.get('reward')} tags={c.get('tags')} summary={c.get('summary')}"
            for c in cluster[:8]
        )
        prompt = (
            "You are designing a new curriculum exploration arm for a WebShop agent RL bandit.\n"
            f"Existing arm IDs (do NOT duplicate): {existing_ids}\n"
            f"Recurring uncovered failure cluster ({len(cluster)} cases):\n{samples}\n\n"
            "Return ONLY a JSON object with keys:\n"
            '  "arm_id": short snake_case id starting with "dyn_",\n'
            '  "description": 1 concise sentence describing this capability gap,\n'
            '  "explore_guidance": concrete instruction telling the Teacher what reusable skill to synthesize/upgrade,\n'
            '  "diagnosis_rule": JSON dict using supported keys among '
            '["miss_any", "require_bought", "require_not_in_page1", "require_policy_error", "max_items_opened", "require_tags"].'
        )
        try:
            res = asyncio.get_event_loop().run_until_complete(
                teacher_lm([{"role": "user", "content": prompt}])
            )
            text = res if isinstance(res, str) else str(res.get("content") or "")
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                return json.loads(text[start : end + 1])
        except Exception:
            return None
        return None
    return _propose


async def evaluate_feedback_subset(
    playwright,
    shared_browser,
    policy: LocalToolPolicy,
    kb,
    tasks: list[dict[str, Any]],
    *,
    base_url: str,
    out_dir: Path,
    max_steps: int,
    retrieval_mode: str = "bm25",
    skip_screenshots: bool = True,
    concurrency: int = 12,
) -> list[dict[str, Any]]:
    """Evaluate frozen Student on a training-side probe or paired feedback batch."""
    from skillweaver.attempt_task import attempt_task
    from skillweaver.environment import make_browser

    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    async def evaluate_task(task, task_policy):
        tid = str(task["task_id"])
        sid = uuid4().hex
        cookies = {"webshop_session": sid}
        resp = await asyncio.to_thread(
            requests.post,
            f"{base_url.rstrip('/')}/__webshop/session/reset",
            cookies=cookies,
            params={"task_id": tid},
            timeout=20,
        )
        resp.raise_for_status()
        cookie = {
            "name": "webshop_session",
            "value": sid,
            "expires": -1,
            "httpOnly": True,
            "secure": False,
            "sameSite": "Lax",
            "domain": urlparse(base_url).hostname,
            "path": "/",
        }
        browser = await make_browser(
            playwright,
            base_url,
            headless=True,
            storage_state={"cookies": [cookie], "origins": []},
            shared_browser=shared_browser,
            skip_screenshots=skip_screenshots,
        )
        task_dir = out_dir / tid
        actions: list[dict[str, Any]] = []
        states = []
        err_type = ""
        err_str = ""
        t0 = time.time()
        try:
            try:
                states, actions = await attempt_task(
                    browser,
                    task_policy,
                    {
                        "type": "prod",
                        "task": (
                            task["instruction_text"]
                            + " Select all required options and click Buy Now to finish. "
                            + "The /done page ends the task."
                        ),
                    },
                    max_steps=max_steps,
                    knowledge_base=kb,
                    store_dir=str(task_dir),
                    task_id=tid,
                    execution_mode="function_calling",
                    retrieval_mode=retrieval_mode,
                    retrieval_layer_routing="two_tier",
                    enable_fast_path=False,
                    enable_loop_guard=True,
                    allow_recovery=False,
                    self_healer=None,
                    terminal_url_patterns=["/done"],
                )
            except (PolicyOutputError, ContextBudgetError) as exc:
                # PolicyOutputError is a valid trainable/policy failure (not an infra error).
                err_type = type(exc).__name__
                err_str = f"{err_type}: {exc}"
            if not actions and task_dir.is_dir():
                for af in sorted(task_dir.glob("*_action.json")):
                    try:
                        actions.append(json.loads(af.read_text(encoding="utf-8")))
                    except Exception:
                        pass

            state_resp = await asyncio.to_thread(
                requests.get,
                f"{base_url.rstrip('/')}/__webshop/session/state",
                cookies=cookies,
                timeout=20,
            )
            state_resp.raise_for_status()
            state = state_resp.json()
            if state.get("task_id") != tid:
                raise RuntimeError("Environment task changed during feedback evaluation")
            rb = state.get("reward_breakdown") or {}
            reward = float(rb.get("reward", 0.0))
            base_row = {
                "id": tid,
                "task_id": tid,
                "success": reward >= 0.9999,
                "reward": reward,
                "r_type": float(rb.get("r_type", 0.0)),
                "r_att": float(rb.get("r_att", 0.0)),
                "r_opt": float(rb.get("r_opt", 0.0)),
                "r_price": float(rb.get("r_price", 0.0)),
                "purchased_asin": state.get("purchased_asin") or "",
                "steps": len(actions),
                "decision_steps": len(task_policy.steps),
                **opened_item_stats(actions, [st.url for st in states]),
                "time_s": round(time.time() - t0, 2),
                "error_type": err_type,
                # Keep `error` empty for PolicyOutputError so paired_feedback treats it as 0-reward policy outcome,
                # while real HTTP/Playwright exceptions propagate and abort/retry cleanly.
                "error": "",
            }
            return enrich_feedback_row(task, base_row, actions)
        finally:
            await browser.close()
    def on_result(row, completed, total):
        atomic_json(out_dir / row['task_id'] / 'eval_result.json', row)
        atomic_json(out_dir / 'progress.json', {'completed': completed, 'total': total,
                                                'inference_stats': LocalToolPolicy.combined_stats(policy)})
        print(json.dumps({'event': 'feedback_eval_task', 'completed': completed,
                          'total': total, 'task_id': row['task_id'], 'reward': row['reward']}), flush=True)

    rows = await run_evaluation_tasks(tasks, policy, evaluate_task,
                                      concurrency=concurrency, on_result=on_result)
    atomic_json(out_dir / 'inference_stats.json', {
        'elapsed_seconds': time.time() - started, 'tasks': len(tasks),
        'concurrency': concurrency, 'batch_size': policy.rollout_batch_size,
        'max_batch_tokens': policy.rollout_max_batch_tokens,
        'cumulative_model_stats': LocalToolPolicy.combined_stats(policy),
    })
    return rows


def validated_bootstrap_reuse(source, args, manifest, kb_hash):
    """Reuse only frozen-student diagnostics under the exact evaluation contract."""
    source = Path(source)
    meta = json.loads((source / 'run_config.json').read_text())
    bootstrap_path = source / 'bootstrap_feedback.json'
    data = json.loads(bootstrap_path.read_text())
    if meta['manifest_sha256'] != manifest['manifest_sha256'] or data['kb_sha256'] != kb_hash:
        raise ValueError('Bootstrap dataset or initial KB differs')
    fields = ['model_path', 'student_adapter', 'precision', 'max_steps', 'max_context',
              'max_new_tokens', 'retrieval_mode', 'seed', 'eval_batch_size',
              'eval_concurrency', 'eval_batch_wait_s', 'eval_max_batch_tokens']
    for key in fields:
        if meta['args'].get(key) != getattr(args, key):
            raise ValueError('Bootstrap evaluation setting differs: ' + key)
    rows = data['rows']
    expected = set(manifest['splits']['train_feedback'])
    actual = [row['task_id'] for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Bootstrap must contain exactly the current feedback pool')
    # These weights are frozen. Refuse reuse if artifacts were modified later.
    for folder in (args.model_path, args.student_adapter):
        if folder:
            for path in Path(folder).glob('*.safetensors'):
                if path.stat().st_mtime > bootstrap_path.stat().st_mtime:
                    raise ValueError('Frozen weights changed after the saved bootstrap')
    return {**data, 'reused_from_run_id': meta['run_id'], 'reused_from_path': str(source)}


def student_evidence(tasks, rows, allowed_ids):
    """Expose only same-task train_explore observations, never reference answers."""
    expected = {t["task_id"] for t in tasks}
    if (not expected <= set(allowed_ids) or len(rows) != len(expected)
            or {r["task_id"] for r in rows} != expected):
        raise ValueError("Student probe must match train_explore tasks exactly")
    result = {}
    for row in rows:
        if row.get("error") or not 0 <= row["reward"] <= 1:
            raise ValueError("Invalid student probe")
        result[row["task_id"]] = {k: row[k] for k in (
            "reward", "r_type", "r_att", "r_opt", "r_price", "decision_steps",
            "tool_usage", "tool_trace", "failure_summary", "error_type", "not_offered_count") if k in row}
    return result


async def run_outer(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from playwright.async_api import async_playwright
    from benchmarks.webshop_data import load_webshop_dataset
    from skillweaver.environment.patches import apply_patches
    from skillweaver.explore import explore
    from skillweaver.knowledge_base.knowledge_base import load_knowledge_base
    from skillweaver.lm import LM

    _, current, _ = load_webshop_dataset()
    manifest = load_manifest(args.manifest, current)
    await asyncio.to_thread(verify_live_dataset, args.base_url, manifest)
    feedback_tasks_all = select_tasks(manifest, "train_feedback", training=True)
    feedback_by_id = {t["task_id"]: t for t in feedback_tasks_all}

    out = Path(args.output)
    if args.resume:
        if not (out / 'run_config.json').exists():
            raise ValueError('--resume requires an existing outer experiment')
    else:
        out.mkdir(parents=True, exist_ok=False)
    bandit_path = out / "curriculum_bandit.json"
    rounds_path = out / "feedback_rounds.json"
    status_path = out / "outer_status.json"

    if args.resume and not all(p.exists() for p in (bandit_path, rounds_path, status_path)):
        raise ValueError('Resume requires a committed outer round with bandit/round/status state')

    # Initialize or resume outer state
    if args.resume and bandit_path.exists() and rounds_path.exists():
        bandit = DynamicCurriculumBandit.from_dict(json.loads(bandit_path.read_text(encoding="utf-8")))
        feedback_rounds: list[dict[str, Any]] = json.loads(rounds_path.read_text(encoding="utf-8"))
        status_data = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        current_kb_prefix = Path(status_data.get("current_kb_prefix") or args.kb_prefix)
        used_explore_ids = set(status_data.get("used_explore_ids") or [])
        start_round = len(feedback_rounds) + 1
    else:
        bandit = DynamicCurriculumBandit(
            discount=args.discount,
            exploration=args.exploration,
            min_cluster_size=args.min_cluster_size,
            max_arms=args.max_arms,
        )
        feedback_rounds = []
        current_kb_prefix = copy_kb_snapshot(args.kb_prefix, out / "kb_initial" / "kb_post")
        used_explore_ids = set()
        start_round = 1

    atomic_json(out / 'progress.json', {'phase': 'preflight', 'started_at': time.time()})
    semantic_report = await asyncio.to_thread(preflight_semantic_model)
    atomic_json(out / 'semantic_model_preflight.json', semantic_report)
    pool_ids = manifest["splits"]["train_feedback"]
    panel = pool_ids if args.smoke else admission_panel(pool_ids)
    if args.resume:
        saved = json.loads((out / "run_config.json").read_text())
        panel = saved["config"].get("admission_ids", pool_ids)
        args.feedback_batch_size = saved["args"]["feedback_batch_size"]
    if len(set(panel)) != len(panel) or not set(panel) <= set(pool_ids):
        raise ValueError("Admission panel outside train_feedback")
    if not args.smoke and (len(panel), args.feedback_batch_size) not in {(72, 24), (80, 20)}:
        raise ValueError("Expected 24-task screen and 72-task admission panel")
    admission_tasks = [feedback_by_id[tid] for tid in panel]
    initial_kb_hash = kb_fingerprint(current_kb_prefix)
    run_cfg = {
        "run_id": uuid4().hex,
        "protocol": f"{PROTOCOL}_outer_paired_v2",
        "args": vars(args),
        "manifest_sha256": manifest["manifest_sha256"],
        "kb_sha256": initial_kb_hash,
        "student_adapter": args.student_adapter or "",
        "smoke": bool(args.smoke),
        "config": {
            "model": args.model_path,
            "split_targets": manifest["counts"],
            "outer_rounds": 1 if args.smoke else args.outer_rounds,
            "explore_tasks_per_round": args.explore_tasks_per_round,
            "admission_ids": panel,
            "feedback_batch_size": min(args.feedback_batch_size, len(feedback_tasks_all)),
        },
        "schedule": {"total_rounds": 1 if args.smoke else args.outer_rounds},
    }
    if args.resume:
        previous = json.loads((out / 'run_config.json').read_text())
        clean = lambda a: {k: v for k, v in a.items() if k not in {'resume', 'output'}}
        if previous['protocol'] != run_cfg['protocol'] or clean(previous['args']) != clean(vars(args)) or previous['manifest_sha256'] != manifest['manifest_sha256']:
            raise ValueError('Resume arguments or dataset differ from the saved experiment')
        run_cfg = previous  # Preserve identity and initial KB provenance.
    else:
        atomic_json(out / 'run_config.json', run_cfg)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, tokenizer = load_policy(
        args.model_path,
        args.precision,
        adapter=args.student_adapter,
        trainable=False,
    )
    student_policy = LocalToolPolicy(
        model,
        tokenizer,
        temperature=0.0,
        max_context=args.max_context,
        max_new_tokens=args.max_new_tokens,
        compute_logps=False,
        **policy_batching_kwargs(args),
    )
    teacher_lm = LM(args.teacher_lm)
    synthesis_lm = LM(args.api_synthesis_lm or args.teacher_lm)
    check_lm = LM(args.success_check_lm or args.teacher_lm)
    llm_proposer = make_llm_arm_proposer(teacher_lm) if args.enable_llm_arm_naming else None
    apply_patches()

    # Cache `before` eval rows by (kb_hash, task_id) since frozen Student greedy eval is deterministic.
    before_cache: dict[tuple[str, str], dict[str, Any]] = {}
    bootstrap_path = out / "bootstrap_feedback.json"
    if args.bootstrap_from_run and not args.resume:
        reused = validated_bootstrap_reuse(args.bootstrap_from_run, args, manifest, initial_kb_hash)
        atomic_json(bootstrap_path, reused)
    if bootstrap_path.exists():
        b_data = json.loads(bootstrap_path.read_text(encoding="utf-8"))
        b_hash = b_data.get("kb_sha256", "")
        if not args.resume:
            # Rebuild a fresh Bandit from valid diagnostics, never import failed-run rewards.
            bandit.observe_feedback(0, b_data['rows'], llm_proposer=llm_proposer)
            atomic_json(bandit_path, bandit.to_dict())
        for row in b_data.get("rows") or []:
            before_cache[(b_hash, row["task_id"])] = row

    async with async_playwright() as playwright:
        shared_browser = await playwright.chromium.launch(
            executable_path=os.getenv("SW_BROWSER_EXECUTABLE") or None,
            traces_dir=None,
            headless=True,
            args=[
                "--incognito",
                "--disable-blink-features=AutomationControlled",
                "--ignore-certificate-errors",
                "--disable-features=CrossSiteDocumentBlockingAlways,CrossSiteDocumentBlockingIfIsolating",
            ],
            chromium_sandbox=True if not os.getenv("DOCKER") else False,
            ignore_default_args=["--hide-scrollbars"],
        )
        try:
            # Stage 0: Full-pool diagnostic bootstrap on train_feedback (before Round 1)
            if args.bootstrap_full_feedback and start_round == 1 and not bootstrap_path.exists():
                bootstrap_limit = min(4, args.bootstrap_limit or 4) if args.smoke else args.bootstrap_limit
                boot_tasks = feedback_tasks_all[:bootstrap_limit] if bootstrap_limit > 0 else feedback_tasks_all
                kb_boot = load_knowledge_base(str(current_kb_prefix))
                kb_boot.hide_unverified = True
                t_b = time.time()
                atomic_json(out / 'progress.json', {'phase': 'bootstrap', 'total_tasks': len(boot_tasks)})
                boot_rows = await evaluate_feedback_subset(
                    playwright,
                    shared_browser,
                    student_policy,
                    kb_boot,
                    boot_tasks,
                    base_url=args.base_url,
                    out_dir=out / "bootstrap_eval",
                    concurrency=args.eval_concurrency,
                    max_steps=args.max_steps,
                    retrieval_mode=args.retrieval_mode,
                    skip_screenshots=True,
                )
                boot_diag = bandit.observe_feedback(0, boot_rows, llm_proposer=llm_proposer)
                cur_hash = kb_fingerprint(current_kb_prefix)
                for r in boot_rows:
                    before_cache[(cur_hash, r["task_id"])] = r
                atomic_json(bootstrap_path, {
                    "kb_sha256": cur_hash,
                    "elapsed_seconds": round(time.time() - t_b, 2),
                    "diagnosis": boot_diag,
                    "rows": boot_rows,
                })
                atomic_json(bandit_path, bandit.to_dict())
                print(json.dumps({"event": "outer_bootstrap", **boot_diag}), flush=True)

            previous = Path(args.student_adapter).parent.parent.parent if args.student_adapter else None
            report_path = out / "inherited_topics.json"
            if not args.resume and previous and (previous/"checkpoint_selection.json").exists():
                from .joint_curriculum import review, apply_review
                cached = previous/"next_topics.json"
                report = json.loads(cached.read_text()) if cached.exists() else await review(previous, manifest, teacher_lm)
                if (report["manifest"] != manifest["manifest_sha256"] or
                        Path(args.student_adapter).parent.name != f"round_{report['selected_round']:03d}"):
                    raise ValueError("Previous review does not match Student checkpoint")
                apply_review(bandit, report)
                atomic_json(report_path, report)
                atomic_json(bandit_path, bandit.to_dict())
            priority = json.loads(report_path.read_text())["priority"] if report_path.exists() else []
            total_rounds = 1 if args.smoke else args.outer_rounds
            batch_size = min(args.feedback_batch_size, len(feedback_tasks_all))
            if args.smoke:
                batch_size = min(4, batch_size)

            for round_id in range(start_round, total_rounds + 1):
                t0 = time.time()
                r_dir = out / f"round_{round_id:03d}"
                if args.resume and r_dir.exists():
                    archive = out / "interrupted"
                    archive.mkdir(exist_ok=True)
                    r_dir.rename(archive / (r_dir.name + "_" + uuid4().hex[:8]))
                r_dir.mkdir(parents=True, exist_ok=True)
                preferred = priority[round_id-1] if round_id <= len(priority) else None
                arm_id = (preferred if preferred in bandit.arms and bandit.arms[preferred].status == "active"
                          else bandit.choose())
                arm = bandit.arms[arm_id]
                cur_kb_hash = kb_fingerprint(current_kb_prefix)
                skills_before = list_verified_skill_names(current_kb_prefix)

                # 1. Select arm-aligned tasks strictly from train_explore
                n_exp = 1 if args.smoke else args.explore_tasks_per_round
                explore_tasks = select_explore_tasks_for_arm(
                    manifest,
                    arm,
                    count=n_exp if args.smoke else 4 * n_exp,
                    used_task_ids=used_explore_ids,
                    seed=args.seed + round_id,
                )
                # Diagnose the actual frozen student on this round's training tasks.
                # Never use a feedback/test trajectory as a synthesis example.
                atomic_json(out / "progress.json", dict(phase="student_probe", round=round_id,
                            total_rounds=total_rounds, arm=arm_id))
                probe_kb = load_knowledge_base(str(current_kb_prefix))
                probe_kb.hide_unverified = True
                probe_rows = await evaluate_feedback_subset(
                    playwright, shared_browser, student_policy, probe_kb, explore_tasks,
                    out_dir=r_dir / "student_probe", base_url=args.base_url,
                    concurrency=args.eval_concurrency, max_steps=args.max_steps,
                    retrieval_mode=args.retrieval_mode)
                evidence = student_evidence(explore_tasks, probe_rows, manifest["splits"]["train_explore"])
                atomic_json(r_dir / "student_evidence.json", evidence)
                # Stable ties preserve the arm ranking. Only Teacher tasks consume the exploration budget.
                explore_tasks = sorted(explore_tasks, key=lambda t: evidence[t["task_id"]]["reward"])[:n_exp]
                used_explore_ids.update(t["task_id"] for t in explore_tasks)
                arm_curriculum = OuterArmCurriculum(
                    manifest,
                    arm,
                    explore_tasks,
                    round_id=round_id,
                    seed=args.seed + round_id,
                )

                arm_curriculum.student_evidence = evidence

                # 2. Sandbox exploration with full SkillWeaver gates
                sandbox_dir = r_dir / "sandbox_explore"
                initial_kb = load_knowledge_base(str(current_kb_prefix), discard_references=True)
                initial_kb.hide_unverified = False
                atomic_json(out / 'progress.json', {'phase': 'explore', 'round': round_id,
                                                     'total_rounds': total_rounds, 'arm': arm_id})
                await explore(
                    agent_lm=teacher_lm,
                    success_check_lm=check_lm,
                    api_synthesis_lm=synthesis_lm,
                    base_urls=[args.base_url],
                    storage_states=[None],
                    iterations=n_exp,
                    store_dir=str(sandbox_dir.resolve()),
                    is_live_website=False,
                    initial_knowledge_base=initial_kb,
                    warm_start_kb_prefix=str(current_kb_prefix),
                    allow_recovery=True,
                    explore_schedule="test_probability:0.0",
                    allow_retrieval_module=True,
                    return_home_every_n_iterations=1,
                    num_workers=1,
                    enable_site_probe=False,
                    enable_negative_ledger=True,
                    enable_explore_grounding=True,
                    enable_loop_guard=True,
                    enable_hybrid_rag=False,
                    enable_ast_quality_gate=True,
                    enable_replay_gate=True,
                    replay_gate_max_repairs=1,
                    enable_novelty_gate=True,
                    novelty_dup_threshold=0.65,
                    custom_webshop_curriculum=arm_curriculum,
                    utility_check_every=0,
                    fail_on_runtime_error=True,
                )

                cand_kb_prefix = find_latest_kb_prefix(sandbox_dir)
                cand_kb_hash = kb_fingerprint(cand_kb_prefix) if cand_kb_prefix is not None else cur_kb_hash
                kb_changed = (cand_kb_prefix is not None) and (
                    runtime_kb_fingerprint(cand_kb_prefix) != runtime_kb_fingerprint(current_kb_prefix))
                skills_after = list_verified_skill_names(cand_kb_prefix) if cand_kb_prefix else skills_before
                new_skills = sorted(skills_after - skills_before)

                # 3. Short-circuit if no verified skill changed
                offset = ((round_id - 1) * batch_size) % len(panel)
                batch_ids = (panel + panel)[offset:offset + batch_size]
                batch_tasks = [feedback_by_id[tid] for tid in batch_ids]
                new_skill_calls = 0
                if not kb_changed:
                    fb_result = {
                        "delta_reward": 0.0,
                        "delta_successes": 0,
                        "accept": False,
                        "task_ids": batch_ids,
                        "short_circuited": True,
                        "bandit_reward": 0.0,
                    }
                    before_mean = after_mean = None
                    diag_report = None
                else:
                    # 4. Paired feedback evaluation (reuse cached greedy `before` for same KB hash)
                    kb_cur_eval = load_knowledge_base(str(current_kb_prefix))
                    kb_cur_eval.hide_unverified = True
                    kb_cand_eval = load_knowledge_base(str(cand_kb_prefix))
                    kb_cand_eval.hide_unverified = True

                    async def paired_subset(tasks):
                        atomic_json(out / "progress.json", {
                            "phase": "paired_feedback", "round": round_id, "total_rounds": total_rounds,
                            "arm": arm_id, "stage": "screen" if tasks is batch_tasks else "full",
                        })
                        missing = [t for t in tasks if (cur_kb_hash, t["task_id"]) not in before_cache]
                        kwargs = dict(base_url=args.base_url, concurrency=args.eval_concurrency,
                                      max_steps=args.max_steps, retrieval_mode=args.retrieval_mode)
                        if missing:
                            fresh = await evaluate_feedback_subset(
                                playwright, shared_browser, student_policy, kb_cur_eval, missing,
                                out_dir=r_dir / "eval_before", **kwargs)
                            for row in fresh:
                                before_cache[(cur_kb_hash, row["task_id"])] = row
                        old = [before_cache[(cur_kb_hash, t["task_id"])] for t in tasks]
                        new = await evaluate_feedback_subset(
                            playwright, shared_browser, student_policy, kb_cand_eval, tasks,
                            out_dir=r_dir / "eval_after", **kwargs)
                        return old, new

                    fb_result, before_rows, after_rows = await evaluate_candidate(
                        batch_tasks, batch_tasks if args.smoke else admission_tasks, new_skills, paired_subset)
                    batch_ids = fb_result["task_ids"]
                    atomic_json(r_dir / "admission.json", fb_result)
                    before_mean = round(sum(r["reward"] for r in before_rows) / len(before_rows), 4)
                    after_mean = round(sum(r["reward"] for r in after_rows) / len(after_rows), 4)
                    new_skill_calls = sum(fb_result["calls_by_skill"].values())
                    accepted = bool(fb_result["accept"])
                    if accepted:
                        committed_prefix = copy_kb_snapshot(cand_kb_prefix, r_dir / "kb_committed" / "kb_post")
                        current_kb_prefix = committed_prefix
                        new_hash = kb_fingerprint(current_kb_prefix)
                        for row in after_rows:
                            before_cache[(new_hash, row["task_id"])] = row
                        diag_report = bandit.observe_feedback(round_id, after_rows, llm_proposer=llm_proposer)
                    else:
                        diag_report = bandit.observe_feedback(round_id, before_rows, llm_proposer=llm_proposer)

                # 5. Update DynamicCurriculumBandit and persist audit/Dashboard artifacts
                accepted = bool(fb_result["accept"])
                bandit.update(
                    round_id,
                    arm_id,
                    fb_result["bandit_reward"],
                    accepted=accepted,
                    kb_changed=kb_changed,
                    meta={
                        "new_skills": new_skills,
                        "new_skill_calls": new_skill_calls,
                        "delta_successes": fb_result["delta_successes"],
                    },
                )
                round_summary = {
                    "round": round_id,
                    "arm": arm_id,
                    "arm_origin": arm.origin,
                    "explore_task_ids": [t["task_id"] for t in explore_tasks],
                    "feedback_task_ids": batch_ids,
                    "admission": fb_result,
                    "kb_changed": kb_changed,
                    "short_circuited": bool(fb_result.get("short_circuited", False)),
                    "new_skills": new_skills,
                    "new_skill_calls": new_skill_calls,
                    "before_mean_reward": before_mean,
                    "after_mean_reward": after_mean,
                    "delta_reward": float(fb_result["delta_reward"]),
                    "delta_successes": int(fb_result["delta_successes"]),
                    "accepted": accepted,
                    "current_kb_sha256": kb_fingerprint(current_kb_prefix),
                    "diagnosis": diag_report,
                    "elapsed_seconds": round(time.time() - t0, 2),
                }
                feedback_rounds.append(round_summary)
                atomic_json(bandit_path, bandit.to_dict())
                atomic_json(rounds_path, feedback_rounds)
                atomic_json(status_path, {
                    "completed_outer_rounds": round_id,
                    "current_kb_prefix": str(current_kb_prefix),
                    "current_kb_sha256": kb_fingerprint(current_kb_prefix),
                    "used_explore_ids": sorted(used_explore_ids),
                })
                # Write Dashboard-compatible per-round metrics.json too
                atomic_json(r_dir / "metrics.json", {
                    "round": round_id,
                    "trajectories": 0 if round_summary['short_circuited'] else len(batch_ids),
                    "mean_reward": after_mean if accepted else before_mean,
                    "evaluation_status": "skipped_no_change" if round_summary['short_circuited'] else "evaluated",
                    "informative_groups": None,
                    "groups": None,
                    "updates": [],
                    "optimizer_steps": 0,
                    "bandit_reward": fb_result["bandit_reward"],
                    "elapsed_seconds": round_summary["elapsed_seconds"],
                    "peak_allocated_gib": (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0.0,
                    "peak_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else 0.0,
                })
                print(json.dumps({"event": "outer_round", **round_summary}, ensure_ascii=False), flush=True)
        finally:
            await shared_browser.close()

    final_prefix = copy_kb_snapshot(current_kb_prefix, out / 'kb_final' / 'kb_post')
    summary = {
        "output": str(out),
        "completed_rounds": len(feedback_rounds),
        "final_kb_prefix": str(final_prefix),
        "final_kb_sha256": kb_fingerprint(current_kb_prefix),
        "bandit": bandit.to_dict(),
        "run_id": run_cfg['run_id'],
    }
    atomic_json(out / 'outer_summary.json', summary)
    atomic_json(out / 'progress.json', {'phase': 'complete', 'completed_rounds': len(feedback_rounds),
                                      'final_kb_prefix': str(final_prefix)})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--student-adapter", default=None, help="Optional LoRA adapter (e.g. GRPO π_1) for co-evolution.")
    parser.add_argument("--manifest", default="configs/rl/webshop_v1/split_manifest_v3.json")
    parser.add_argument("--kb-prefix", default="configs/rl/frozen_atomic_v6/kb_post")
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "nf4"], default="auto")
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--retrieval-mode", default="bm25")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--outer-rounds", type=int, default=8)
    parser.add_argument("--explore-tasks-per-round", type=int, default=3)
    parser.add_argument("--feedback-batch-size", type=int, default=24)
    parser.add_argument("--bootstrap-full-feedback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bootstrap-from-run", default=None, help="Reuse a validated full feedback bootstrap; start a fresh Bandit.")
    parser.add_argument("--bootstrap-limit", type=int, default=0, help="0 = full train_feedback pool.")
    parser.add_argument("--teacher-lm", default="deepseek-chat")
    parser.add_argument("--api-synthesis-lm", default=None)
    parser.add_argument("--success-check-lm", default=None)
    parser.add_argument("--enable-llm-arm-naming", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--discount", type=float, default=0.85)
    parser.add_argument("--exploration", type=float, default=0.5)
    parser.add_argument("--min-cluster-size", type=int, default=3)
    parser.add_argument("--max-arms", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    progress_path = Path(args.output) / 'progress.json'
    previous_bytes = progress_path.read_bytes() if progress_path.exists() else None
    try:
        asyncio.run(run_outer(args))
    except BaseException as error:
        current_bytes = progress_path.read_bytes() if progress_path.exists() else None
        # A rejected startup (e.g. existing output or incompatible resume) must
        # not overwrite a previous experiment's completed/running state.
        if current_bytes is not None and current_bytes != previous_bytes:
            previous = json.loads(current_bytes)
            atomic_json(progress_path, {'phase': 'failed', 'last_phase': previous,
                                       'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == "__main__":
    main()
