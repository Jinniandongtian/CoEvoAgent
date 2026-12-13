"""Concurrent batched browser rollout + single-GPU multi-turn GRPO, no external API.

Run --help for deployment flags. Only train_rl tasks are accepted. A smoke run
uses one task group and one optimizer update; it does not modify the base model.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import time
from urllib.parse import urlparse
from uuid import uuid4

from .data import load_manifest, select_tasks, digest
from .schedule import training_schedule
from .local_policy import LocalToolPolicy, PolicyOutputError, ContextBudgetError, load_policy
from .grpo import group_advantages, training_reward, update_batch
from .runtime import training_compatibility, atomic_json, verify_live_dataset, committed_checkpoints, retry_infrastructure, PROTOCOL
from .checkpoint import save_checkpoint, restore_checkpoint, save_update, resume_update


def write_json(path, value):
    atomic_json(path, value)


def partition_rollouts(job_specs, results):
    """Exclude incomplete GRPO groups without converting context errors to rewards."""
    skipped = set()
    errors = []
    by_key = {}
    for key, result in zip(job_specs, results, strict=True):
        if isinstance(result, ContextBudgetError):
            skipped.add(key[0])
        elif isinstance(result, BaseException):
            errors.append(result)
        else:
            tid, sample, trajectory = result
            by_key[tid, sample] = trajectory
    if not errors and not any(tid not in skipped for tid, _ in job_specs):
        errors.append(ContextBudgetError("No complete task group fits the context budget"))
    return by_key, sorted(skipped), errors


def kb_fingerprint(prefix):
    files = sorted(Path(prefix).parent.glob(Path(prefix).name + "*"))
    if not files:
        raise ValueError("Frozen skill snapshot is missing")
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()})


async def collect(
    playwright,
    policy,
    kb,
    task,
    base_url,
    directory,
    max_steps,
    *,
    shared_browser=None,
    skip_screenshots=True,
):
    import requests
    from skillweaver.environment import make_browser
    from skillweaver.attempt_task import attempt_task

    sid = uuid4().hex
    cookies = {"webshop_session": sid}
    response = await asyncio.to_thread(
        requests.post,
        base_url + "/__webshop/session/reset",
        cookies=cookies,
        params={"task_id": task["task_id"]},
        timeout=20,
    )
    response.raise_for_status()
    cookie = {"name": "webshop_session", "value": sid, "expires": -1, "httpOnly": True,
              "secure": False, "sameSite": "Lax", "domain": urlparse(base_url).hostname, "path": "/"}
    browser = await make_browser(
        playwright,
        base_url,
        headless=True,
        storage_state={"cookies": [cookie], "origins": []},
        shared_browser=shared_browser,
        skip_screenshots=skip_screenshots,
    )
    traj_policy = policy.new_trajectory()
    invalid = None
    try:
        with policy.track_trajectory():
            try:
                _, actions = await attempt_task(
                    browser,
                    traj_policy,
                    {"type": "prod", "task": task["instruction_text"] +
                     " Select all required options and click Buy Now to finish. The /done page ends the task."},
                    max_steps=max_steps,
                    knowledge_base=kb,
                    store_dir=str(directory),
                    task_id=task["task_id"],
                    execution_mode="function_calling",
                    retrieval_mode="bm25",
                    retrieval_layer_routing="two_tier",
                    enable_fast_path=False,
                    enable_loop_guard=True,
                    allow_recovery=False,
                    self_healer=None,
                    terminal_url_patterns=["/done"],
                )
            except ContextBudgetError as exc:
                write_json(directory / "context_budget_error.json", {"task_id": task["task_id"], "error": str(exc)})
                raise
            except PolicyOutputError as exc:
                # Invalid generated actions are legitimate policy failures, not failed HTTP requests.
                invalid = str(exc)
        result = await asyncio.to_thread(
            requests.get,
            base_url + "/__webshop/session/state",
            cookies=cookies,
            timeout=20,
        )
        result.raise_for_status()
        state = result.json()
        if state["task_id"] != task["task_id"]:
            raise RuntimeError("Environment task changed during rollout")
        reward = float((state.get("reward_breakdown") or {}).get("reward", 0.0))
        from .runtime import tool_usage_counts
        if invalid:
            actions = [json.loads(p.read_text()) for p in sorted(directory.glob('*_action.json'))]
        if not traj_policy.steps:
            raise RuntimeError("Rollout contains no model decisions")
        return {
            "task_id": task["task_id"],
            "reward": reward,
            "steps": traj_policy.steps,
            "invalid_action": invalid,
            "decision_steps": len(traj_policy.steps),
            "reward_breakdown": state.get("reward_breakdown"),
            "split": "train_rl",
            "tool_usage": tool_usage_counts(actions),
        }
    finally:
        await browser.close()


async def run(args):
    import torch
    from playwright.async_api import async_playwright
    from skillweaver.environment.patches import apply_patches
    from skillweaver.knowledge_base.knowledge_base import load_knowledge_base
    from benchmarks.webshop_data import load_webshop_dataset

    config = json.loads(Path(args.config).read_text())
    _, current, _ = load_webshop_dataset()
    manifest = load_manifest(args.manifest, current)
    await asyncio.to_thread(verify_live_dataset, args.base_url, manifest)
    tasks = {t["task_id"]: t for t in select_tasks(manifest, "train_rl", training=True)}
    schedule = training_schedule(manifest, config)
    from .validation import validate_policy, validation_due
    validation_every = config.get('validation_every', 0)
    if type(validation_every) is not int or validation_every < 0:
        raise ValueError('validation_every must be a nonnegative integer')
    schedule['validation_every'] = validation_every or None
    validation_tasks = select_tasks(manifest, 'train_feedback', training=True) if validation_every else []
    if args.smoke:
        schedule["rounds"] = schedule["rounds"][:1]
        schedule["rounds"][0]["task_ids"] = schedule["rounds"][0]["task_ids"][:1]
    out = Path(args.output)
    if args.resume:
        if not (out / "run_config.json").exists():
            raise ValueError("--resume requires an existing v2 run")
    else:
        out.mkdir(parents=True, exist_ok=False)
    if validation_every and not args.smoke:
        from .validation import selection_panel
        validation_ids = selection_panel(out, manifest)
        by_id = {t["task_id"]: t for t in validation_tasks}
        validation_tasks = [by_id[tid] for tid in validation_ids]
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    kb_hash = kb_fingerprint(args.kb_prefix)
    kb = load_knowledge_base(args.kb_prefix)
    kb.hide_unverified = True
    reference_hash = kb_fingerprint(Path(args.init_adapter) / "adapter") if args.init_adapter else None
    reward_protocol = "webshop_success_step_v1"
    compatibility = training_compatibility(vars(args), config, manifest["manifest_sha256"], kb_hash,
                                            reference_hash, reward_protocol)
    if args.resume:
        run_meta = json.loads((out / "run_config.json").read_text())
        if run_meta.get("compatibility") != compatibility:
            raise ValueError("Resume configuration/protocol differs; start a new run")
        checkpoints = committed_checkpoints(out, compatibility)
        if not checkpoints:
            raise ValueError("No complete checkpoint to resume")
    else:
        checkpoints = []
        run_meta = {"run_id": uuid4().hex, "args": vars(args), "config": config,
            "compatibility": compatibility, "manifest_sha256": manifest["manifest_sha256"],
            "kb_sha256": kb_hash, "protocol": PROTOCOL, "action_protocol": PROTOCOL,
            "reference": "frozen_previous_policy" if args.init_adapter else "base_model_without_lora",
            "reference_sha256": reference_hash, "retrieval": "bm25_two_tier",
            "fast_path": False, "reward": reward_protocol, "smoke": args.smoke, "schedule": schedule,
            "evaluation_contract": {"manifest_sha256": manifest["manifest_sha256"], "kb_sha256": kb_hash,
                "action_protocol": PROTOCOL, "max_steps": config["max_decision_steps"],
                "max_context": args.max_context, "max_new_tokens": args.max_new_tokens,
                "retrieval_mode": "bm25", "temperature": 0.0, "precision": args.precision,
                "model_path": args.model_path, "split": "test", "seed": config["seed"]}}
        write_json(out / "run_config.json", run_meta)
    completed_round = checkpoints[-1][0] if checkpoints else 0
    adapter = str(checkpoints[-1][1] / "adapter") if checkpoints else (args.init_adapter or None)
    model, tokenizer = load_policy(args.model_path, args.precision, config["lora_rank"], adapter=adapter,
                                   reference_adapter=args.init_adapter)
    policy = LocalToolPolicy(
        model,
        tokenizer,
        temperature=config["temperature"],
        max_context=args.max_context,
        max_new_tokens=args.max_new_tokens,
        rollout_batch_size=args.rollout_batch_size,
        batch_wait_s=args.batch_wait_s,
        rollout_max_batch_tokens=args.rollout_max_batch_tokens,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=not torch.cuda.is_bf16_supported())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    if checkpoints:
        restore_checkpoint(checkpoints[-1][1], optimizer, scaler)
        marker = json.loads((checkpoints[-1][1] / "complete.json").read_text())
        if marker.get("metrics"):
            write_json(out / f"round_{completed_round:03d}" / "metrics.json", marker["metrics"])
    else:
        save_checkpoint(out, 0, model, optimizer, scaler, compatibility)
    apply_patches()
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
            for row in schedule["rounds"]:
                if row["round"] <= completed_round:
                    if row['round'] == completed_round and validation_due(completed_round, validation_every):
                        vd = out / 'validation' / f'round_{completed_round:03d}'
                        if not (vd/'summary.json').exists():
                            await validate_policy(model, tokenizer, playwright, shared_browser, kb,
                                validation_tasks, args, vd, config['max_decision_steps'])
                    continue
                if kb_fingerprint(args.kb_prefix) != kb_hash:
                    raise RuntimeError("Frozen KB changed during training")
                start = time.time()
                round_dir = out / f"round_{row['round']:03d}"
                if round_dir.exists() and not args.resume:
                    archive = out / "interrupted"
                    archive.mkdir(exist_ok=True)
                    round_dir.rename(archive / (round_dir.name + "_" + uuid4().hex[:8]))
                round_dir.mkdir(exist_ok=True)
                torch.cuda.reset_peak_memory_stats()
                write_json(out / "status.json", {"phase": "rollout", "round": row["round"], "run_id": run_meta["run_id"]})
                group_size = config["trajectories_per_task"]
                divisor = int(os.getenv("SW_RL_DIVISOR", "1"))
                sem = asyncio.Semaphore(max(1, args.rollout_concurrency * (2 if policy.peer else 1) // divisor))

                async def _run_one(tid: str, sample: int):
                    saved = round_dir / f"{tid}_{sample}" / "trajectory.json"
                    if args.resume and saved.exists():
                        traj = json.loads(saved.read_text())
                        if (traj["run_id"], traj["sample"], traj["task_id"]) != (run_meta["run_id"], sample, tid):
                            raise ValueError("Mismatched rollout identity")
                        return tid, sample, traj
                    excluded = saved.with_name("context_excluded.json")
                    if args.resume and excluded.exists():
                        marker = json.loads(excluded.read_text())
                        if marker["run_id"] != run_meta["run_id"]:
                            raise ValueError("Mismatched exclusion identity")
                        raise ContextBudgetError(marker["error"])
                    async with sem:
                        offset = 1 + max((int(d.name[8:]) for d in saved.parent.glob("attempt_*")
                                          if d.name[8:].isdigit()), default=-1)
                        async def attempt(index):
                            index += offset
                            result = await collect(playwright, policy, kb, tasks[tid], args.base_url,
                                round_dir / f"{tid}_{sample}" / f"attempt_{index}",
                                config["max_decision_steps"], shared_browser=shared_browser,
                                skip_screenshots=args.skip_screenshots)
                            result["attempt"] = index
                            return result
                        def log_error(index, exc):
                            write_json(round_dir / f"{tid}_{sample}" / f"infrastructure_error_{index + offset}.json",
                                       {"error": f"{type(exc).__name__}: {exc}"})
                        try:
                            traj = await retry_infrastructure(attempt, attempts=args.infrastructure_attempts, on_error=log_error)
                        except ContextBudgetError as exc:
                            write_json(excluded, {"run_id": run_meta["run_id"], "error": str(exc)})
                            raise
                        traj["sample"] = sample
                        traj["run_id"] = run_meta["run_id"]
                        write_json(round_dir / f"{tid}_{sample}" / "trajectory.json", traj)
                        print(json.dumps({"event": "rollout", "round": row["round"], "task": tid,
                                          "sample": sample, "reward": traj["reward"],
                                          "steps": traj["decision_steps"]}), flush=True)
                        return tid, sample, traj

                job_specs = [(tid, sample) for tid in row["task_ids"] for sample in range(group_size)]
                results = await asyncio.gather(*[_run_one(tid, sample) for tid, sample in job_specs], return_exceptions=True)
                by_key, skipped, errors = partition_rollouts(job_specs, results)
                if skipped:
                    print(f"Context budget excluded task groups: {skipped}", flush=True)
                if errors:
                    write_json(out / "status.json", {"phase": "failed", "round": row["round"],
                        "errors": [f"{type(e).__name__}: {e}" for e in errors], "resume_from": completed_round})
                    raise RuntimeError("Round not updated; completed trajectories saved; resume from last commit") from errors[0]

                trajectories = []
                informative_groups = 0
                for tid in row["task_ids"]:
                    if tid in skipped:
                        continue
                    group = [by_key[(tid, sample)] for sample in range(group_size)]
                    for t in group:
                        t["train_reward"] = training_reward(t["reward"])
                    rewards = [t["train_reward"] for t in group]
                    informative_groups += len(set(rewards)) > 1
                    for trajectory, advantage in zip(group, group_advantages(rewards)):
                        trajectory["advantage"] = advantage
                    trajectories.extend(group)

                rollout_seconds = time.time() - start
                write_json(round_dir / "rollouts.json", trajectories)
                torch.cuda.empty_cache()
                batch = len(trajectories) if args.smoke else config["optimizer_batch_trajectories"]
                stats = []
                rollout_memory = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
                torch.cuda.reset_peak_memory_stats()
                write_json(out / "status.json", {"phase": "update", "round": row["round"]})
                update_start = time.time()
                partial = round_dir / "update.pt"
                identity = (run_meta["run_id"], row["round"], batch,
                            hashlib.sha256((round_dir / "rollouts.json").read_bytes()).hexdigest())
                if args.resume and partial.exists():
                    stats = resume_update(partial, identity, policy, optimizer, scaler)
                    print(f"Resumed {len(stats)} optimizer updates", flush=True)
                for i in range(len(stats) * batch, len(trajectories), batch):
                    stats.append(
                        update_batch(
                            policy,
                            optimizer,
                            trajectories[i:i + batch],
                            beta=args.beta,
                            scaler=scaler,
                            micro_batch_steps=max(1, args.backward_micro_batch // divisor),
                        )
                    )
                    save_update(partial, identity, model, optimizer, scaler, stats)
                update_seconds = time.time() - update_start
                torch.cuda.empty_cache()
                metrics = {
                    "round": row["round"],
                    "trajectories": len(trajectories),
                    "mean_train_reward": sum(t["train_reward"] for t in trajectories) / len(trajectories),
                    "success_rate": sum(t["reward"] >= .9999 for t in trajectories) / len(trajectories),
                    "mean_reward": sum(t["reward"] for t in trajectories) / len(trajectories),
                    "informative_groups": informative_groups,
                    "groups": len(row["task_ids"]) - len(skipped),
                    "context_excluded_tasks": skipped,
                    "tool_usage": {name: sum(t.get('tool_usage', {}).get(name, 0) for t in trajectories)
                        for name in {n for t in trajectories for n in t.get('tool_usage', {})}},
                    "optimizer_steps": len(stats),
                    "inference_stats": policy.combined_stats(),
                    "updates": stats,
                    "elapsed_seconds": time.time() - start,
                    "rollout_seconds": rollout_seconds,
                    "update_seconds": update_seconds,
                    "rollout_peak_allocated_gib": rollout_memory["allocated"] / 2**30,
                    "rollout_peak_reserved_gib": rollout_memory["reserved"] / 2**30,
                    "update_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "update_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "peak_allocated_gib": max(rollout_memory["allocated"], torch.cuda.max_memory_allocated()) / 2**30,
                    "peak_reserved_gib": max(rollout_memory["reserved"], torch.cuda.max_memory_reserved()) / 2**30,
                }
                save_checkpoint(out, row["round"], model, optimizer, scaler, compatibility, metrics)
                partial.unlink(missing_ok=True)
                completed_round = row["round"]
                write_json(round_dir / "metrics.json", metrics)
                write_json(out / "status.json", {"phase": "round_committed", "round": completed_round})
                print(json.dumps(metrics), flush=True)
                if validation_due(completed_round, validation_every):
                    write_json(out/'status.json', {'phase':'validation','round':completed_round})
                    await validate_policy(model, tokenizer, playwright, shared_browser, kb,
                        validation_tasks, args, out/'validation'/f'round_{completed_round:03d}',
                        config['max_decision_steps'])
        finally:
            await shared_browser.close()
    status = {'phase':'complete','round':completed_round,'run_id':run_meta['run_id']}
    if validation_every and not args.smoke:
        from .validation import select_checkpoint
        selected = select_checkpoint(out, range(validation_every, completed_round+1, validation_every),
                                     validation_ids, compatibility)
        write_json(out / "checkpoint_selection.json", selected)
        status["selected_round"] = selected["selected_round"]
    write_json(out/'status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/root/autodl-tmp/models/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--config", default="configs/rl/webshop_v1/config.json")
    parser.add_argument("--manifest", default="configs/rl/webshop_v1/split_manifest.json")
    parser.add_argument("--kb-prefix", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "nf4"], default="auto")
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--rollout-batch-size", type=int, default=12)
    parser.add_argument("--rollout-max-batch-tokens", type=int, default=32000)
    parser.add_argument("--rollout-concurrency", type=int, default=16)
    parser.add_argument("--batch-wait-s", type=float, default=0.5)
    parser.add_argument("--backward-micro-batch", type=int, default=3)
    parser.add_argument("--skip-screenshots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-adapter", default=None, help="Warm-start LoRA weights from a prior stage adapter (Stage 3 co-evolution).")
    parser.add_argument("--infrastructure-attempts", type=int, default=3)
    args = parser.parse_args()
    if args.infrastructure_attempts < 1:
        parser.error("infrastructure-attempts must be positive")
    if args.learning_rate is None:
        args.learning_rate = 4e-6 if args.init_adapter else 1e-5
    if args.learning_rate <= 0 or args.beta < 0:
        parser.error("learning-rate must be positive; beta nonnegative")
    if args.rollout_max_batch_tokens < 1 or args.rollout_batch_size < 1 or args.rollout_concurrency < 1 or args.backward_micro_batch < 1:
        parser.error("batch/concurrency settings must be >= 1")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
