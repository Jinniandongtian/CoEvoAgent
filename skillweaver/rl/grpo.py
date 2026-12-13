"""Memory-bounded multi-turn GRPO update on complete task groups.

Each turn is recomputed with its exact original context. Only newly generated
assistant tokens enter the objective. The reference stays fixed throughout a stage. No separate reference model or simultaneous vLLM allocation.
Supports length-sorted micro-batched backward passes mathematically identical
to single-step gradient accumulation.
"""
import math


def training_reward(raw):
    if not 0 <= raw <= 1:
        raise ValueError("Invalid WebShop reward")
    return 0.65 * raw + 0.35 * (raw >= 0.999)


def group_advantages(rewards, epsilon=1e-6):
    if len(rewards) < 2 or any(not math.isfinite(r) or not 0 <= r <= 1 for r in rewards):
        raise ValueError("Need a complete reward group in [0,1]")
    if min(rewards) == max(rewards):
        return [0.0] * len(rewards)
    mean = math.fsum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + epsilon) for r in rewards]


def update_batch(
    policy,
    optimizer,
    trajectories,
    *,
    beta=0.02,
    clip=0.2,
    max_grad_norm=1.0,
    scaler=None,
    micro_batch_steps=1,
    max_micro_batch_tokens=14000,
):
    import torch
    if not trajectories:
        raise ValueError("Empty optimizer batch")
    if micro_batch_steps < 1:
        raise ValueError("micro_batch_steps must be >= 1")
    watched = next(p for name, p in policy.network.named_parameters() if "lora_B" in name and p.requires_grad)
    before = watched.detach().clone()
    policy.network.train()
    optimizer.zero_grad(set_to_none=True)
    stats = {"loss": 0.0, "kl": 0.0, "trajectories": len(trajectories), "action_tokens": 0}

    # Flatten all trajectory steps with exact per-trajectory normalization denominators.
    flat_steps = []
    num_trajs = len(trajectories)
    for trajectory in trajectories:
        total_tokens = sum(len(step["completion_ids"]) for step in trajectory["steps"])
        if not total_tokens:
            raise ValueError("Trajectory has no recorded actions")
        denom = float(num_trajs * total_tokens)
        adv = trajectory["advantage"]
        for step in trajectory["steps"]:
            flat_steps.append((step, adv, denom))

    # Group into length-sorted micro-batches when micro_batch_steps > 1.
    if micro_batch_steps > 1 and hasattr(policy, "logps_batch"):
        flat_steps.sort(key=lambda item: len(item[0]["prompt_ids"]) + len(item[0]["completion_ids"]))
        micro_batches = []
        curr = []
        curr_max_len = 0
        curr_min_p = 0
        for item in flat_steps:
            p_len = len(item[0]["prompt_ids"])
            t_len = p_len + len(item[0]["completion_ids"])
            if not curr:
                curr = [item]
                curr_max_len = t_len
                curr_min_p = p_len
                continue
            new_max_len = max(curr_max_len, t_len)
            new_min_p = min(curr_min_p, p_len)
            if (
                len(curr) < micro_batch_steps
                and (len(curr) + 1) * new_max_len <= max_micro_batch_tokens
                and (new_max_len - new_min_p + 1) <= 512
            ):
                curr.append(item)
                curr_max_len = new_max_len
                curr_min_p = new_min_p
            else:
                micro_batches.append(curr)
                curr = [item]
                curr_max_len = t_len
                curr_min_p = p_len
        if curr:
            micro_batches.append(curr)
    else:
        micro_batches = [[item] for item in flat_steps]

    peer = getattr(policy, "peer", None)
    if peer and scaler is not None:
        # Initialize GradScaler once on the optimizer device.
        scale = scaler.scale(watched.new_ones((), dtype=torch.float32)).item()
    else:
        scale = None

    def accumulate(policy, batches, stats):
        for mb in batches:
            if len(mb) == 1:
                step, advantage, denom = mb[0]
                currents = [policy.logps(step["prompt_ids"], step["completion_ids"])]
            else:
                currents = policy.logps_batch([(s["prompt_ids"], s["completion_ids"]) for s, _, _ in mb])

            mb_loss = None
            for current, (step, advantage, denom) in zip(currents, mb):
                old = torch.tensor(step["old_logps"], device=current.device)
                reference = torch.tensor(step["reference_logps"], device=current.device)
                if current.shape != old.shape or old.shape != reference.shape:
                    raise ValueError("Recorded token log-probability length mismatch")
                ratio = (current - old).exp()
                surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
                diff = reference - current
                kl = diff.exp() - diff - 1
                step_loss = (-surrogate + beta * kl).sum() / denom
                if not torch.isfinite(step_loss):
                    raise FloatingPointError("Nonfinite GRPO loss")
                mb_loss = step_loss if mb_loss is None else (mb_loss + step_loss)
                stats["loss"] += step_loss.detach().item()
                stats["kl"] += kl.detach().sum().item() / denom
                stats["action_tokens"] += current.numel()
                del old, reference, ratio, surrogate, diff, kl, step_loss

            if scaler is None:
                mb_loss.backward()
            else:
                (scaler.scale(mb_loss) if scale is None else mb_loss * scale).backward()
            del currents, mb_loss

    if peer:
        from concurrent.futures import ThreadPoolExecutor
        other = dict(loss=0., kl=0., action_tokens=0)
        peer.network.train()
        peer.network.zero_grad(set_to_none=True)

        def secondary():
            with torch.cuda.device(1):
                accumulate(peer, micro_batches[1::2], other)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(secondary)
            accumulate(policy, micro_batches[::2], stats)
            future.result()
        for key, value in other.items():
            stats[key] += value
        # Each loss already uses the global denominator. Sum before clipping.
        params = dict(policy.network.named_parameters())
        for name, param in peer.network.named_parameters():
            if param.grad is not None:
                main = params[name]
                grad = param.grad.to(main.device)
                if main.grad is None:
                    main.grad = grad
                else:
                    main.grad.add_(grad)
        peer.network.zero_grad(set_to_none=True)
    else:
        accumulate(policy, micro_batches, stats)

    if scaler is not None:
        scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_([p for p in policy.network.parameters() if p.requires_grad], max_grad_norm,
                                         error_if_nonfinite=True)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if peer:
        from .local_policy import sync_trainable
        sync_trainable(policy.network, peer.network)
    stats["grad_norm"] = float(norm)
    stats["parameter_changed"] = bool((before != watched.detach()).any())
    return stats
