"""Durable experiment boundaries and train-only runtime checks."""
from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

PROTOCOL = "webshop_grpo_action_boundary_v2"


def training_compatibility(args, config, manifest_hash, kb_hash, reference_hash, reward):
    from .data import digest
    execution = {k: v for k, v in args.items() if k not in {"output", "resume", "base_url"}}
    return digest({"reward": reward, "reference_sha256": reference_hash, "execution": execution,
                   "config": config, "manifest": manifest_hash, "kb": kb_hash, "protocol": PROTOCOL})


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid4().hex)
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify_live_dataset(base_url, manifest):
    import requests
    from .data import validate_manifest
    tasks = []
    for split in ("train", "test"):
        res = requests.get(base_url.rstrip("/") + "/__webshop/tasks", params={"split": split}, timeout=20)
        res.raise_for_status()
        tasks.extend(res.json()["tasks"])
    validate_manifest(manifest, tasks)


def committed_checkpoints(out, compatibility):
    """Only complete renamed checkpoints count; an interrupted write is ignored."""
    rows = []
    for path in sorted((Path(out) / "checkpoints").glob("round_*")):
        marker = path / "complete.json"
        if not marker.exists():
            continue
        data = json.loads(marker.read_text())
        if data["compatibility"] != compatibility:
            raise ValueError("Checkpoint does not match model/data/KB/config/protocol")
        if not (path / "adapter" / "adapter_config.json").exists() or not (path / "training_state.pt").exists():
            raise ValueError("Committed checkpoint files are missing")
        rows.append((data["completed_round"], path))
    if rows and [r for r, _ in rows] != list(range(rows[-1][0] + 1)):
        raise ValueError("Checkpoint sequence has gaps")
    return rows


async def retry_infrastructure(operation, *, attempts=3, on_error=None):
    import requests
    from playwright.async_api import Error as BrowserError
    for attempt in range(attempts):
        try:
            return await operation(attempt)
        except (requests.RequestException, BrowserError, OSError, asyncio.TimeoutError) as exc:
            if on_error:
                on_error(attempt, exc)
            if attempt + 1 == attempts:
                raise
            await asyncio.sleep(min(2 ** attempt, 4))


def executed_tool_calls(actions):
    """Read execution receipts once; sequence requests after early stop are not calls.

    Older receipts may lack tool_results; only those use top-level request data.
    Code-fallback source is deliberately not counted as executed skill calls.
    """
    def expand(name, arguments, execution):
        yield {'name': name, 'arguments': arguments, 'execution_result': execution}
        if name == 'run_skill_sequence':
            output = execution.get('output') or {}
            for step in output.get('steps', []) if isinstance(output, dict) else []:
                if not step.get('validation_error'):
                    yield from expand(step.get('skill_name') or step.get('name'),
                                      step.get('arguments') or {},
                                      step.get('result') or step.get('execution_result') or {})
    for action in actions:
        if 'tool_results' in action:
            for result in action.get('tool_results') or []:
                if not result.get('validation_error'):
                    yield from expand(result.get('name'), result.get('arguments') or {},
                                      result.get('execution_result') or {})
        else:
            for call in action.get('tool_calls') or []:
                yield from expand(call.get('name'), call.get('arguments') or {}, action.get('result') or {})


def tool_usage_counts(actions):
    from collections import Counter
    return dict(Counter(call['name'] for call in executed_tool_calls(actions) if call['name']))


def opened_item_stats(actions, observed_urls=()):
    """Count attempted opens separately from confirmed unique item URLs/ASINs."""
    import re
    from urllib.parse import unquote
    attempts = 0
    asins = set()
    def inspect(name, args, execution, valid=True):
        nonlocal attempts
        if name == "prim_open_search_result":
            attempts += 1
            if not valid or execution.get("exception"):
                return
            output = execution.get("output")
            if isinstance(output, dict):
                if output.get("status") in {"failure", "failed", "not_found", "incomplete"} or output.get("success") is False:
                    return
                # URL in a successful execution receipt confirms the actual opened item.
                candidates = [output.get(k) for k in ("url", "current_url", "final_url", "asin", "selected_asin")]
                for value in candidates:
                    if not isinstance(value, str):
                        continue
                    match = re.search(r"/item/([^/?#]+)", value)
                    asin = unquote(match.group(1)) if match else value if re.fullmatch(r"[A-Z0-9]{10}", value) else None
                    if asin:
                        asins.add(asin)
        if name == "run_skill_sequence":
            output = execution.get("output") or {}
            for step in output.get("steps", []) if isinstance(output, dict) else []:
                if isinstance(step, dict):
                    inspect(step.get("skill_name") or step.get("name"), step.get("arguments") or {},
                            step.get("result") or step.get("execution_result") or {}, not step.get("validation_error"))
    for action in actions:
        results = action.get("tool_results") or []
        for result in results:
            inspect(result.get("name"), result.get("arguments") or {}, result.get("execution_result") or {},
                    not result.get("validation_error"))
    for url in observed_urls:
        match = re.search(r"/item/([^/?#]+)", str(url))
        if match:
            asins.add(unquote(match.group(1)))
    return {"open_attempts": attempts, "items_opened": len(asins), "opened_asins": sorted(asins)}
