"""Frozen split-manifest evaluation for Base / LoRA LocalToolPolicy on WebShop."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import requests
from playwright.async_api import async_playwright

from skillweaver.attempt_task import attempt_task
from skillweaver.environment import make_browser
from skillweaver.environment.patches import apply_patches
from skillweaver.knowledge_base.knowledge_base import load_knowledge_base

from .data import load_manifest, select_tasks
from .evaluation_batching import add_evaluation_arguments, policy_batching_kwargs, execution_settings, run_evaluation_tasks
from .local_policy import ContextBudgetError, LocalToolPolicy, PolicyOutputError, load_policy
from .train_webshop import kb_fingerprint, write_json
from .runtime import opened_item_stats, tool_usage_counts, PROTOCOL


def _load_webshop_tasks(base_url: str, split: str) -> list[dict[str, Any]]:
    resp = requests.get(f"{base_url.rstrip('/')}/__webshop/tasks", params={"split": split}, timeout=20)
    resp.raise_for_status()
    return resp.json().get("tasks", [])


def _count_opened_items(actions: list[dict[str, Any]]) -> int:
    return opened_item_stats(actions)["items_opened"]


def _count_validation_failures(actions: list[dict[str, Any]]) -> int:
    return sum(int(act.get("validation_failures") or 0) for act in actions)


def summarize_eval_results(
    details: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
) -> dict[str, Any]:
    n = max(1, len(details))
    return {
        **meta,
        "num_tasks": len(details),
        "avg_reward": round(sum(d["reward"] for d in details) / n, 4),
        "success_rate": round(sum(1 for d in details if d["success"]) / n, 4),
        "bought_count": sum(1 for d in details if d.get("purchased_asin")),
        "avg_r_type": round(sum(d["r_type"] for d in details) / n, 4),
        "avg_r_att": round(sum(d["r_att"] for d in details) / n, 4),
        "avg_r_opt": round(sum(d["r_opt"] for d in details) / n, 4),
        "avg_r_price": round(sum(d["r_price"] for d in details) / n, 4),
        "avg_steps": round(sum(d["steps"] for d in details) / n, 2),
        "avg_time_s": round(sum(d["time_s"] for d in details) / n, 2),
        "avg_open_attempts": round(sum(d.get("open_attempts", 0) for d in details) / n, 2),
        "avg_items_opened": round(sum(d.get("items_opened", 0) for d in details) / n, 2),
        "total_validation_failures": sum(d.get("validation_failures", 0) for d in details),
        "policy_output_errors": sum(1 for d in details if d.get("error_type") == "PolicyOutputError"),
        "context_budget_errors": sum(1 for d in details if d.get("error_type") == "ContextBudgetError"),
        "tool_usage": {name: sum(d.get('tool_usage', {}).get(name, 0) for d in details)
            for name in {n for d in details for n in d.get('tool_usage', {})}},
        "details": details,
    }


async def evaluate_one_task(
    playwright,
    policy: LocalToolPolicy,
    kb,
    task: dict[str, Any],
    *,
    base_url: str,
    task_dir: Path,
    max_steps: int,
    retrieval_mode: str,
    shared_browser=None,
) -> dict[str, Any]:
    sid = uuid4().hex
    cookies = {"webshop_session": sid}
    resp = await asyncio.to_thread(
        requests.post,
        f"{base_url.rstrip('/')}/__webshop/session/reset",
        cookies=cookies,
        params={"task_id": task["task_id"]},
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
        skip_screenshots=True,
    )
    policy.steps = []
    actions: list[dict[str, Any]] = []
    states = []
    err_str = ""
    err_type = ""
    t0 = time.time()
    try:
        try:
            states, actions = await attempt_task(
                browser,
                policy,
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
                task_id=task["task_id"],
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
            err_type = type(exc).__name__
            err_str = f"{err_type}: {exc}"
        except Exception as exc:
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
        if state.get("task_id") != task["task_id"]:
            raise RuntimeError("Environment task changed during evaluation")

        rb = state.get("reward_breakdown") or {}
        reward = float(rb.get("reward", 0.0))
        return {
            "id": task["task_id"],
            "instruction": task["instruction_text"],
            "success": reward >= 0.9999,
            "reward": reward,
            "r_type": float(rb.get("r_type", 0.0)),
            "r_att": float(rb.get("r_att", 0.0)),
            "r_opt": float(rb.get("r_opt", 0.0)),
            "r_price": float(rb.get("r_price", 0.0)),
            "purchased_asin": state.get("purchased_asin") or "",
            "steps": len(actions),
            "decision_steps": len(policy.steps),
            "tool_usage": tool_usage_counts(actions),
            **opened_item_stats(actions, [state.url for state in states]),
            "validation_failures": _count_validation_failures(actions),
            "time_s": round(time.time() - t0, 2),
            "error_type": err_type,
            "error": err_str,
        }
    finally:
        await browser.close()


async def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    live_tasks = _load_webshop_tasks(args.base_url, "train") + _load_webshop_tasks(args.base_url, "test")
    manifest = load_manifest(args.manifest, live_tasks)
    tasks = select_tasks(manifest, args.split, training=False)
    if args.limit is not None and args.limit > 0:
        tasks = tasks[: args.limit]

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    kb_hash = kb_fingerprint(args.kb_prefix)
    kb = load_knowledge_base(args.kb_prefix)
    kb.hide_unverified = True

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    contract = {"manifest_sha256": manifest["manifest_sha256"], "kb_sha256": kb_hash,
        "action_protocol": PROTOCOL, "max_steps": args.max_steps, "max_context": args.max_context,
        "max_new_tokens": args.max_new_tokens, "retrieval_mode": args.retrieval_mode,
        "temperature": args.temperature, "precision": args.precision,
        "model_path": args.model_path, "split": args.split, "seed": args.seed}
    source_run_id = None
    compare_run = getattr(args, "compare_run", None)
    if args.adapter and not compare_run:
        compare_run = next((str(p / "run_config.json") for p in Path(args.adapter).resolve().parents
                            if (p / "run_config.json").exists()), None)
    if compare_run:
        source = Path(compare_run)
        if source.is_dir():
            source = source / "run_config.json"
        run_meta = json.loads(source.read_text())
        if run_meta.get("evaluation_contract") != contract or not run_meta.get("run_id"):
            raise ValueError("Evaluation settings differ from the selected run contract")
        if args.adapter and not Path(args.adapter).resolve().is_relative_to(source.parent.resolve()):
            raise ValueError("Adapter does not belong to the selected run")
        source_run_id = run_meta["run_id"]
    model, tokenizer = load_policy(
        args.model_path,
        args.precision,
        adapter=args.adapter,
        trainable=False,
    )
    policy = LocalToolPolicy(
        model,
        tokenizer,
        temperature=args.temperature,
        max_context=args.max_context,
        max_new_tokens=args.max_new_tokens,
        compute_logps=False,
        **policy_batching_kwargs(args),
    )
    apply_patches()

    started = time.time()
    async with async_playwright() as playwright:
        shared_browser = await playwright.chromium.launch(
            executable_path=os.getenv('SW_BROWSER_EXECUTABLE') or None,
            headless=True, chromium_sandbox=not bool(os.getenv('DOCKER')),
        )
        try:
            async def evaluate_task(task, task_policy):
                return await evaluate_one_task(
                    playwright, task_policy, kb, task, base_url=args.base_url,
                    task_dir=out / task['task_id'], max_steps=args.max_steps,
                    retrieval_mode=args.retrieval_mode, shared_browser=shared_browser,
                )

            def on_result(row, completed, total):
                write_json(out / row['id'] / 'eval_result.json', row)
                write_json(out / 'progress.json', {'completed': completed, 'total': total,
                                                  'elapsed_seconds': time.time() - started})
                print(f"[{completed}/{total}] {row['id']} rew={row['reward']:.4f} "
                      f"steps={row['steps']} {row['error_type']}", flush=True)

            details = await run_evaluation_tasks(tasks, policy, evaluate_task,
                                                 concurrency=args.eval_concurrency,
                                                 on_result=on_result)
        finally:
            await shared_browser.close()

    summary = summarize_eval_results(
        details,
        meta={
            "benchmark": "webshop",
            "inference_execution": execution_settings(args),
            "inference_stats": policy.combined_stats(),
            "elapsed_seconds": round(time.time() - started, 2),
            "source_run_id": source_run_id,
            "evaluation_contract": contract,
            "action_protocol": PROTOCOL,
            "split": args.split,
            "model_path": args.model_path,
            "adapter": args.adapter or "",
            "precision": args.precision,
            "temperature": args.temperature,
            "kb_prefix": args.kb_prefix,
            "kb_sha256": kb_hash,
            "manifest_sha256": manifest["manifest_sha256"],
            "retrieval_mode": args.retrieval_mode,
            "retrieval_layer_routing": "two_tier",
            "execution_mode": "function_calling",
            "enable_fast_path": False,
        },
    )
    write_json(out / "summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "details"},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--compare-run", default=None, help="Run directory or run_config.json for a comparable Base evaluation")
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "nf4"], default="auto")
    parser.add_argument("--manifest", default="configs/rl/webshop_v1/split_manifest.json")
    parser.add_argument("--split", choices=["test", "train_feedback", "train_rl"], default="test")
    parser.add_argument("--kb-prefix", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--retrieval-mode", default="bm25")
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--seed", type=int, default=42)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
