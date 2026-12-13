"""Explicit rollout / optimizer units, independent of a GPU trainer implementation."""
import random


def training_schedule(manifest, config):
    from .data import validate_manifest
    validate_manifest(manifest)
    keys = ("inner_rounds", "tasks_per_round", "trajectories_per_task",
            "optimizer_batch_trajectories", "micro_batch_trajectories", "rollout_epochs")
    if any(type(config.get(k)) is not int or config[k] <= 0 for k in keys):
        raise ValueError("Training counts must be positive integers")
    group = config["trajectories_per_task"]
    batch = config["optimizer_batch_trajectories"]
    micro = config["micro_batch_trajectories"]
    size = config["tasks_per_round"]
    count = size * group
    if group < 2 or batch % group or count % batch or batch % micro:
        raise ValueError("Optimizer batches must preserve whole groups and divide rollouts/micro-batches")
    if config["rollout_epochs"] != 1:
        raise ValueError("Initial protocol requires one pass over fresh rollouts")
    pool = list(manifest["splits"]["train_rl"])
    if size > len(pool):
        raise ValueError("Not enough distinct training tasks for one round")
    quota = config.get("option_axis_quota")
    if quota is None:
        buckets, quota = [pool], [size]
    else:
        if len(quota) != 3 or any(type(n) is not int or n < 0 for n in quota) or sum(quota) != size:
            raise ValueError("Expected quotas for zero, one and multiple axes adding to tasks_per_round")
        tasks = {t["task_id"]: t for t in manifest["tasks"]}
        buckets = [[], [], []]
        for tid in pool:
            buckets[min(2, len(tasks[tid]["goal_options"]))].append(tid)
        if any(len(bucket) < n for bucket, n in zip(buckets, quota)):
            raise ValueError("Insufficient distinct train_rl tasks in an option stratum")

    plan = config.get('joint_plan')
    if plan:
        planned = plan['rounds']
        flat = [t for row in planned for t in row]
        if (plan['manifest'] != manifest['manifest_sha256'] or len(planned) != config['inner_rounds']
                or len(flat) != len(set(flat)) or not set(flat) <= set(pool)
                or any(len(row) != size or [len(set(row) & set(b)) for b in buckets] != quota
                       for row in planned)):
            raise ValueError("Invalid joint training plan")
    rng = random.Random(config["seed"])
    queues = [[] for _ in buckets]
    rounds = []
    offset = config.get("schedule_offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid schedule_offset")
    for index in range(-offset, config["inner_rounds"]):
        selected = []
        for bucket, queue, count_needed in zip(buckets, queues, quota):
            for _ in range(count_needed):
                if not queue:
                    queue.extend(bucket)
                    rng.shuffle(queue)
                # At a cycle boundary defer repeats until the next round.
                pos = next(i for i, tid in enumerate(queue) if tid not in selected)
                selected.append(queue.pop(pos))
        if len(buckets) > 1:
            rng.shuffle(selected)
        if index < 0:
            continue
        if plan:
            selected = planned[index]
        rounds.append({"round": index + 1, "task_ids": selected, "trajectories": count,
                       "groups": [{"task_id": tid, "samples": group} for tid in selected],
                       "optimizer_steps": count // batch,
                       "gradient_accumulation_steps": batch // micro})
    return {"manifest_sha256": manifest["manifest_sha256"], "rounds": rounds,
            "total_trajectories": count * len(rounds),
            "total_optimizer_steps": count // batch * len(rounds),
            "validation_every": None, "test_during_training": False}
