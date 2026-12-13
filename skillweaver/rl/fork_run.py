"""Fork a committed run for an explicitly recorded inference-budget change."""
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4
from .runtime import training_compatibility, atomic_json, committed_checkpoints, PROTOCOL


def fork(source, destination, *, round_id, max_new_tokens, rollout_batch_size,
         rollout_concurrency, backward_micro_batch, rollout_max_batch_tokens=32000):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    meta = json.loads((source / "run_config.json").read_text())
    if meta.get("protocol") != PROTOCOL or not meta.get("run_id"):
        raise ValueError("Source must be a committed compatible v2 run")
    checkpoints = committed_checkpoints(source, meta["compatibility"])
    selected = [(r, p) for r, p in checkpoints if r <= round_id]
    if not selected or selected[-1][0] != round_id:
        raise ValueError("Requested committed round does not exist")
    if any(type(n) is not int or n < 1 for n in (max_new_tokens, rollout_batch_size, rollout_concurrency, backward_micro_batch, rollout_max_batch_tokens)):
        raise ValueError("All limits must be positive integers")
    args = dict(meta["args"])
    previous = {k: args[k] for k in ("max_new_tokens", "rollout_batch_size", "rollout_concurrency", "backward_micro_batch")}
    args.update(max_new_tokens=max_new_tokens, rollout_batch_size=rollout_batch_size,
                rollout_concurrency=rollout_concurrency, backward_micro_batch=backward_micro_batch,
                rollout_max_batch_tokens=rollout_max_batch_tokens, output=str(destination), resume=False)
    compat = training_compatibility(args, meta["config"], meta["manifest_sha256"], meta["kb_sha256"],
                                    meta.get("reference_sha256"), meta.get("reward"))
    every = meta["config"].get("validation_every", 0)
    if every and round_id > every and previous["max_new_tokens"] != max_new_tokens:
        raise ValueError("Cannot select checkpoints across different validation token budgets")
    new_meta = dict(meta)
    new_meta.update(run_id=uuid4().hex, args=args, compatibility=compat,
                    lineage={"source_run_id": meta["run_id"], "source_path": str(source),
                             "source_round": round_id, "previous_settings": previous})
    new_meta["evaluation_contract"] = {**meta["evaluation_contract"], "max_new_tokens": max_new_tokens}
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "checkpoints").mkdir()
    for number, path in selected:
        target = destination / "checkpoints" / path.name
        shutil.copytree(path, target)
        marker = json.loads((target / "complete.json").read_text())
        marker["compatibility"] = compat
        marker["inherited_from"] = meta["run_id"]
        atomic_json(target / "complete.json", marker)
        if every and number and number % every == 0 and previous["max_new_tokens"] == max_new_tokens:
            summary = source / "validation" / path.name / "summary.json"
            if summary.exists():
                atomic_json(destination / "validation" / path.name / "summary.json", json.loads(summary.read_text()))
        if number and marker.get("metrics"):
            atomic_json(destination / f"round_{number:03d}" / "metrics.json", marker["metrics"])
    atomic_json(destination / "run_config.json", new_meta)
    atomic_json(destination / "status.json", {"phase": "forked", "round": round_id, "run_id": new_meta["run_id"]})
    return new_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--rollout-batch-size", type=int, required=True)
    parser.add_argument("--rollout-max-batch-tokens", type=int, default=32000)
    parser.add_argument("--rollout-concurrency", type=int, required=True)
    parser.add_argument("--backward-micro-batch", type=int, required=True)
    args = parser.parse_args()
    result = fork(args.source, args.output, round_id=args.round, max_new_tokens=args.max_new_tokens,
                  rollout_batch_size=args.rollout_batch_size, rollout_concurrency=args.rollout_concurrency,
                  backward_micro_batch=args.backward_micro_batch, rollout_max_batch_tokens=args.rollout_max_batch_tokens)
    print(json.dumps({"run_id": result["run_id"], "lineage": result["lineage"]}, indent=2))

if __name__ == "__main__": main()
