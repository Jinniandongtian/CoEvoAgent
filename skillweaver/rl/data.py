"""Immutable, auditable custom split; original benchmark splits are never edited."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SPLITS = ("train_explore", "train_rl", "train_feedback", "test")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def family_groups(tasks):
    """Connected components: shared ASIN, normalized instruction or explicit family."""
    parents = list(range(len(tasks)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, task in enumerate(tasks):
        for field in ("reference_asin", "instruction_text", "family_id"):
            value = " ".join(str(task.get(field) or "").casefold().split())
            if value:
                key = (field, value)
                if key in seen:
                    parents[root(i)] = root(seen[key])
                seen[key] = i
    groups = {}
    for i, task in enumerate(tasks):
        groups.setdefault(root(i), []).append(task)
    return list(groups.values())


def build_manifest(tasks, analyzed_ids, targets, seed=42):
    tasks = sorted(tasks, key=lambda t: t["task_id"])
    ids = [t["task_id"] for t in tasks]
    analyzed_ids = set(analyzed_ids)
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValueError("Missing or duplicate task IDs")
    if set(targets) != set(SPLITS) or any(type(v) is not int or v <= 0 for v in targets.values()):
        raise ValueError("All four positive split targets are required")
    if sum(targets.values()) != len(tasks):
        raise ValueError("Split targets must sum to dataset size; no tasks may be silently dropped")
    if not analyzed_ids or not analyzed_ids <= set(ids):
        raise ValueError("Explicit known analyzed task IDs are required")
    if any(t.get("split") not in {"train", "test"} or not t.get("instruction_text") for t in tasks):
        raise ValueError("Every task needs an original split and instruction")
    groups = family_groups(tasks)
    rng = random.Random(seed)
    rng.shuffle(groups)
    eligible = [g for g in groups if all(t["split"] == "test" and t["task_id"] not in analyzed_ids for t in g)]
    # Choose whole families, using subset sum to hit the requested test size if possible.
    reachable = {0: []}
    for i, group in enumerate(eligible):
        for count, chosen in list(reachable.items()):
            new = count + len(group)
            if new <= targets["test"] and new not in reachable:
                reachable[new] = chosen + [i]
    if targets["test"] not in reachable:
        raise ValueError("Cannot select requested untouched test size without splitting families; adjust targets")
    test_ids = {t["task_id"] for i in reachable[targets["test"]] for t in eligible[i]}
    assignments = {key: [] for key in SPLITS}
    assignments["test"] = sorted(test_ids)
    remaining = [g for g in groups if g[0]["task_id"] not in test_ids]
    # Large families first, then deterministic shuffled ties. Preserve groups over exact counts.
    remaining.sort(key=len, reverse=True)
    for group in remaining:
        split = max(SPLITS[:3], key=lambda s: (targets[s] - len(assignments[s])) / targets[s])
        assignments[split].extend(t["task_id"] for t in group)
    for values in assignments.values():
        values.sort()
    result = {"schema_version": 1, "seed": seed, "protocol": "custom_train_feedback_test_no_dev",
              "dataset_sha256": digest(tasks), "tasks": tasks, "analyzed_ids": sorted(analyzed_ids),
              "targets": targets, "splits": assignments,
              "counts": {s: len(v) for s, v in assignments.items()}}
    result["manifest_sha256"] = digest(result)
    validate_manifest(result)
    return result


def validate_manifest(manifest, current_tasks=None):
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if manifest.get("schema_version") != 1 or digest(payload) != manifest.get("manifest_sha256"):
        raise ValueError("Manifest format/hash mismatch")
    tasks = manifest["tasks"]
    if digest(tasks) != manifest["dataset_sha256"]:
        raise ValueError("Dataset hash mismatch")
    if current_tasks is not None and digest(sorted(current_tasks, key=lambda t: t["task_id"])) != manifest["dataset_sha256"]:
        raise ValueError("Live dataset differs from frozen manifest")
    splits = manifest["splits"]
    if set(splits) != set(SPLITS):
        raise ValueError("Unexpected split set")
    flat = [tid for values in splits.values() for tid in values]
    if len(flat) != len(set(flat)) or set(flat) != {t["task_id"] for t in tasks}:
        raise ValueError("Missing, duplicated or overlapping task assignments")
    if manifest["counts"] != {s: len(v) for s, v in splits.items()}:
        raise ValueError("Manifest counts mismatch")
    owners = {tid: split for split, values in splits.items() for tid in values}
    for group in family_groups(tasks):
        if len({owners[t["task_id"]] for t in group}) != 1:
            raise ValueError("Task family crosses splits")
    test = set(splits["test"])
    if test & set(manifest["analyzed_ids"]) or any(t["split"] != "test" for t in tasks if t["task_id"] in test):
        raise ValueError("Final test contains analyzed or original training tasks")


def load_manifest(path, current_tasks=None):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(result, current_tasks)
    return result


def select_tasks(manifest, split, *, training=False):
    validate_manifest(manifest)
    if split not in SPLITS or (training and split == "test"):
        raise ValueError("Requested split is not allowed for this operation")
    lookup = {t["task_id"]: t for t in manifest["tasks"]}
    return [dict(lookup[tid], original_split=lookup[tid]["split"], split=split)
            for tid in manifest["splits"][split]]


def derive_expanded_feedback_manifest(manifest, feedback_target=100, *, seed=None):
    """Expand train_feedback exclusively from untouched train_explore families.

    Guarantees zero leakage into train_rl and test: both train_rl and test IDs
    remain strictly identical to the parent manifest, and whole task families
    are never split.
    """
    validate_manifest(manifest)
    if type(feedback_target) is not int or feedback_target <= len(manifest["splits"]["train_feedback"]):
        raise ValueError("feedback_target must be an int greater than current train_feedback size")
    explore_set = set(manifest["splits"]["train_explore"])
    feedback_ids = list(manifest["splits"]["train_feedback"])
    needed = feedback_target - len(feedback_ids)

    explore_tasks = [t for t in manifest["tasks"] if t["task_id"] in explore_set]
    groups = family_groups(explore_tasks)
    rng = random.Random(manifest["seed"] if seed is None else seed)
    rng.shuffle(groups)
    # Deterministic subset-sum over whole explore families to hit target cleanly without splitting families.
    reachable = {0: []}
    for idx, group in enumerate(groups):
        g_len = len(group)
        for count, chosen in list(reachable.items()):
            nxt = count + g_len
            if nxt <= needed and nxt not in reachable:
                reachable[nxt] = chosen + [idx]
    best = max(reachable)
    if best <= 0 or best >= len(explore_tasks):
        raise ValueError("Cannot expand train_feedback without emptying train_explore")

    moved_ids = {t["task_id"] for idx in reachable[best] for t in groups[idx]}
    new_explore = sorted(explore_set - moved_ids)
    new_feedback = sorted(set(feedback_ids) | moved_ids)
    new_splits = {
        "train_explore": new_explore,
        "train_rl": list(manifest["splits"]["train_rl"]),
        "train_feedback": new_feedback,
        "test": list(manifest["splits"]["test"]),
    }
    new_counts = {s: len(v) for s, v in new_splits.items()}
    derived = {
        "schema_version": 1,
        "seed": manifest["seed"],
        "protocol": manifest["protocol"],
        "parent_manifest_sha256": manifest["manifest_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "tasks": manifest["tasks"],
        "analyzed_ids": list(manifest["analyzed_ids"]),
        "targets": dict(new_counts),
        "splits": new_splits,
        "counts": new_counts,
    }
    derived["manifest_sha256"] = digest(derived)
    validate_manifest(derived)
    # Hard lineage assertions
    if derived["splits"]["train_rl"] != manifest["splits"]["train_rl"]:
        raise AssertionError("train_rl mutated during feedback expansion")
    if derived["splits"]["test"] != manifest["splits"]["test"]:
        raise AssertionError("test mutated during feedback expansion")
    if (set(new_explore) | set(new_feedback)) != (explore_set | set(feedback_ids)):
        raise AssertionError("train_explore U train_feedback conservation violated")
    return derived
