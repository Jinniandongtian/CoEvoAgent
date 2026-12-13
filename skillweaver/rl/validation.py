"""Read-only training-side validation; restores training RNG after evaluation."""
from contextlib import contextmanager
import random
import json
import math
from pathlib import Path


def admission_panel(ids):
    """Fixed seeded panel, independent of scores and other RNG consumers."""
    if len(set(ids)) != len(ids) or len(ids) < 72:
        raise ValueError("Need at least 72 unique train_feedback tasks")
    return random.Random(42).sample(sorted(ids), 72)


def selection_panel(out, manifest):
    """Pin the same panel across resume and independent pipeline verification."""
    from .runtime import atomic_json
    path = Path(out) / 'validation_panel.json'
    pool = manifest['splits']['train_feedback']
    ids = admission_panel(pool)
    if path.exists():
        if json.loads(path.read_text()) != ids:
            raise ValueError("Validation panel differs from manifest")
    elif any((Path(out)/"validation").glob("round_*/summary.json")):
        # Already-scored runs must never mix panels.
        return pool
    else:
        atomic_json(path, ids)
    return ids


@contextmanager
def preserved_rng():
    import torch
    import numpy as np
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
             torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        yield
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state_all(state[3])


def validation_due(round_id, every):
    return every > 0 and round_id > 0 and round_id % every == 0


async def validate_policy(model, tokenizer, playwright, browser, kb, tasks, args, out_dir, max_steps):
    import torch
    from .local_policy import LocalToolPolicy
    from .train_outer_webshop import evaluate_feedback_subset
    from .runtime import atomic_json
    was_training = model.training
    with preserved_rng():
        try:
            model.eval()
            policy = LocalToolPolicy(model, tokenizer, temperature=0.0, compute_logps=False,
                max_context=args.max_context, max_new_tokens=args.max_new_tokens,
                rollout_batch_size=args.rollout_batch_size, batch_wait_s=args.batch_wait_s,
                rollout_max_batch_tokens=args.rollout_max_batch_tokens)
            rows = await evaluate_feedback_subset(playwright, browser, policy, kb, tasks,
                base_url=args.base_url, out_dir=out_dir, max_steps=max_steps,
                concurrency=min(12, args.rollout_concurrency))
            usage = {}
            for row in rows:
                for name, count in row['tool_usage'].items():
                    usage[name] = usage.get(name, 0) + count
            summary = {'split': 'train_feedback', 'num_tasks': len(rows),
                'mean_reward': sum(r['reward'] for r in rows)/len(rows),
                'success_rate': sum(r['reward'] >= .9999 for r in rows)/len(rows),
                'tool_usage': usage, 'rows': rows, 'controls_training': False, 'used_for_checkpoint_selection': True}
            atomic_json(out_dir/'summary.json', summary)
            return summary
        finally:
            model.train(was_training)
            torch.cuda.empty_cache()

def select_checkpoint(out, rounds, feedback_ids, compatibility):
    """Rank committed checkpoints using only complete, paired train_feedback rows."""
    out = Path(out)
    expected = set(feedback_ids)
    if not expected or len(expected) != len(feedback_ids):
        raise ValueError("Invalid selection pool")
    scores = []
    for number in rounds:
        directory = f"round_{number:03d}"
        ck = out / "checkpoints" / directory
        marker = json.loads((ck / "complete.json").read_text())
        if (marker["completed_round"] != number or marker["compatibility"] != compatibility
                or not (ck / "adapter" / "adapter_config.json").is_file()):
            raise ValueError("Missing or incompatible checkpoint")
        summary = json.loads((out / "validation" / directory / "summary.json").read_text())
        rows = summary["rows"]
        if (summary["split"] != "train_feedback" or summary["num_tasks"] != len(expected)
                or len(rows) != len(expected) or {r["task_id"] for r in rows} != expected
                or any(r.get("error") or not 0 <= r["reward"] <= 1 for r in rows)):
            raise ValueError("Incomplete or invalid train_feedback validation")
        mean = sum(r["reward"] for r in rows) / len(rows)
        sr = sum(r["reward"] >= .9999 for r in rows) / len(rows)
        if not math.isclose(summary["mean_reward"], mean):
            raise ValueError("Validation summary does not match its rows")
        scores.append(dict(round=number, mean_reward=mean, success_rate=sr, score=mean))
    best = max(scores, key=lambda s: (s["mean_reward"], -s["round"]))
    return {"split": "train_feedback", "selected_round": best["round"], "criterion": "mean_reward",
            "candidates": scores, "adapter": f"checkpoints/round_{best['round']:03d}/adapter"}
