"""Prepare frozen data and a dry-run schedule; does not launch model training.

python -m skillweaver.rl.prepare --analyzed-summary <historical summary.json> --out-dir <new directory>
"""
import argparse
import json
from pathlib import Path

from .data import build_manifest
from .schedule import training_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyzed-summary", action="append", required=True)
    parser.add_argument("--config", default="configs/rl/webshop.json")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    from benchmarks.webshop_data import load_webshop_dataset
    config = json.loads(Path(args.config).read_text())
    _, tasks, source = load_webshop_dataset()
    if not source.startswith("official_princeton_webshop_1000"):
        raise ValueError("Official dataset required; refusing built-in fallback")
    analyzed = set()
    for filename in args.analyzed_summary:
        summary = json.loads(Path(filename).read_text())
        rows = summary["details"]
        if not rows:
            raise ValueError("Historical summary is empty")
        for row in rows:
            tid = row.get("task_id") or row.get("id")
            if not tid:
                raise ValueError("Historical result is missing task ID")
            analyzed.add(tid)
    manifest = build_manifest(tasks, analyzed, config["split_targets"], config["seed"])
    schedule = training_schedule(manifest, config)
    target = Path(args.out_dir)
    # Never overwrite an existing protocol or experiment.
    target.mkdir(parents=True, exist_ok=False)
    for name, value in (("split_manifest.json", manifest), ("training_schedule.json", schedule), ("config.json", config)):
        (target / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source": source, "counts": manifest["counts"],
                      "manifest_sha256": manifest["manifest_sha256"],
                      "total_trajectories": schedule["total_trajectories"],
                      "total_optimizer_steps": schedule["total_optimizer_steps"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
