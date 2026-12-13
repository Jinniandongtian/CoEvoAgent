"""Bounded browser concurrency over one shared GPU inference batcher."""
from __future__ import annotations
import asyncio
import math


def _positive(value):
    value = int(value)
    if value < 1:
        raise ValueError('Must be a positive integer')
    return value


def _nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('Must be nonnegative')
    return value


def add_evaluation_arguments(parser):
    parser.add_argument('--eval-batch-size', type=_positive, default=12)
    parser.add_argument('--eval-concurrency', type=_positive, default=12)
    parser.add_argument('--eval-batch-wait-s', type=_nonnegative, default=0.25)
    parser.add_argument('--eval-max-batch-tokens', type=_positive, default=32000)


def policy_batching_kwargs(args):
    return dict(rollout_batch_size=args.eval_batch_size,
                batch_wait_s=args.eval_batch_wait_s,
                rollout_max_batch_tokens=args.eval_max_batch_tokens)


def execution_settings(args):
    return {k: v for k, v in vars(args).items() if k.startswith('eval_')}


async def run_evaluation_tasks(tasks, policy, worker, *, concurrency=12, on_result=None):
    """Isolate histories, limit live contexts, preserve input order, drain on failure.

    worker(task, trajectory_policy) must close its own browser context in finally.
    There is one LocalToolPolicy/model; workers never call model.generate directly.
    """
    if concurrency < 1:
        raise ValueError('concurrency must be positive')
    import os
    replicas = 2 if getattr(policy, "peer", None) else 1
    semaphore = asyncio.Semaphore(max(1, concurrency * replicas // int(os.getenv("SW_RL_DIVISOR", "1"))))
    completed = 0

    async def run_one(task):
        nonlocal completed
        async with semaphore:
            with policy.track_trajectory():
                row = await worker(task, policy.new_trajectory())
                completed += 1
                if on_result is not None:
                    on_result(row, completed, len(tasks))
                return row

    pending = [asyncio.create_task(run_one(task)) for task in tasks]
    try:
        return await asyncio.gather(*pending)
    except BaseException:
        # gather alone does not cancel siblings when one worker fails. Drain all
        # browser cleanup before the caller closes the shared Chromium instance.
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise
