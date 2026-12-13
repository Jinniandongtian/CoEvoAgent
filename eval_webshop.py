"""WebShop（NeurIPS 2022）自动化公认基准评测脚本。

同时输出官方双指标：
  1. `avg_reward`：WebShop 连续标量奖励均值 r ∈ [0, 1]（含 r_type / r_att / r_opt / r_price 细粒度归因）；
  2. `success_rate`：WebShop Full Success Rate（r == 1.0 全约束 100% 满足占比）；
  并兼容 Dashboard Tab 3（自动扫描 logs/eval_* 里的 summary.json）。

典型命令（在 SkillWeaver 目录下）：
  # 1. 启动 WebShop 服务（也可加 --auto-server 由本脚本自动拉起）
  .venv/bin/uvicorn benchmarks.webshop_server:app --host 127.0.0.1 --port 8003

  # 2. 跑零样本 Baseline（10 题 test split）
  .venv/bin/python eval_webshop.py --out-dir logs/eval_webshop_exp0 --num-tasks 10 --auto-server

  # 3. 跑挂载 WebShop 自进化技能库 + Hybrid RAG + LoopGuard + KV-Cache + FastPath
  .venv/bin/python eval_webshop.py \
    --kb-prefix logs/explore_webshop_v1/iter_7/kb_post \
    --out-dir logs/eval_webshop_ours --num-tasks 10 \
    --retrieval-mode hybrid_rerank --enable-loop-guard \
    --allow-recovery --enable-self-heal --enable-fast-path --auto-server
"""

from __future__ import annotations
from skillweaver.util.job_progress import JobProgress

from urllib.parse import urlparse
from uuid import uuid4

import asyncio
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

import dotenv
import requests
import typer
import uvicorn
from playwright.async_api import async_playwright

from skillweaver.attempt_task import attempt_task
from skillweaver.environment import make_browser
from skillweaver.environment.patches import apply_patches
from skillweaver.evolution.self_healer import ProductionSelfHealer
from skillweaver.evolution.versioned_store import VersionedSkillStore
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase, load_knowledge_base
from skillweaver.lm import LM, resolve_lm_temperature
from skillweaver.util.perfmon import monitor

dotenv.load_dotenv(override=True)


def _start_embedded_webshop_server(port: int) -> None:
    from benchmarks.webshop_server import app as ws_app

    config = uvicorn.Config(ws_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(50):
        try:
            r = requests.get(f"http://127.0.0.1:{port}/__webshop/tasks", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"Embedded WebShop server failed to start on port {port}.")


def _init_versioned_store(kb_prefix: Optional[str], kb: KnowledgeBase) -> VersionedSkillStore:
    if kb_prefix:
        p = Path(kb_prefix).resolve()
        cand = p.parent.parent / "skill_store"
        if (cand / "registry.json").exists():
            return VersionedSkillStore.load(cand)
    store = VersionedSkillStore()
    if kb.code.strip():
        store.import_knowledge_base(kb.code, kb.metadata)
    return store


async def run_webshop_eval(
    base_url: str,
    kb_prefix: Optional[str],
    lm_name: str,
    out_dir: str,
    split: str = "test",
    num_tasks: int = 10,
    max_steps: int = 12,
    enable_loop_guard: bool = True,
    retrieval_mode: str = "hybrid_rerank",
    allow_recovery: bool = False,
    enable_self_heal: bool = False,
    enable_fast_path: bool = False,
    enable_kv_cache_context: bool = True,
    auto_server: bool = False,
    execution_mode: str = "codegen",
    retrieval_top_k: int = 3,
    retrieval_layer_routing: Optional[str] = None,
    temperature: Optional[float] = None,
    rl_manifest: Optional[str] = None,
) -> None:
    if enable_self_heal:
        raise ValueError("Formal evaluation is read-only. Run skill healing and pruning in exploration.")
    if execution_mode not in {"codegen", "function_calling"}:
        raise ValueError(f"Unknown execution_mode: {execution_mode}")
    temperature = resolve_lm_temperature(temperature)
    kb = load_knowledge_base(kb_prefix) if kb_prefix else KnowledgeBase()
    if auto_server:
        port = int(base_url.rstrip("/").split(":")[-1])
        _start_embedded_webshop_server(port)

    os.makedirs(out_dir, exist_ok=True)
    apply_patches()

    manifest_hash = None
    if rl_manifest:
        from skillweaver.rl.data import load_manifest, select_tasks
        live_tasks = []
        for original_split in ("train", "test"):
            response = requests.get(f"{base_url}/__webshop/tasks", params={"split": original_split}, timeout=10)
            response.raise_for_status()
            tasks_resp = response.json()
            live_tasks.extend(tasks_resp.get("tasks") or [])
        manifest = load_manifest(rl_manifest, live_tasks)
        tasks = select_tasks(manifest, split)
        manifest_hash = manifest["manifest_sha256"]
        if num_tasks < 0:
            raise ValueError("num_tasks must be nonnegative")
        if num_tasks:
            tasks = tasks[:num_tasks]
    else:
        if num_tasks <= 0:
            raise ValueError("num_tasks must be positive without an RL manifest")
        response = requests.get(f"{base_url}/__webshop/tasks", params={"split": split}, timeout=10)
        response.raise_for_status()
        tasks_resp = response.json()
        tasks = (tasks_resp.get("tasks") or [])[:num_tasks]
    dataset_source = tasks_resp.get("dataset_source", "webshop")
    if not tasks:
        raise RuntimeError(f"No WebShop tasks found for split={split!r}.")

    effective_allow_recovery = bool(allow_recovery or enable_self_heal)
    lm = LM(lm_name, default_kwargs={"temperature": temperature} if temperature is not None else {})
    if kb_prefix:
        kb.hide_unverified = True

    self_healer: ProductionSelfHealer | None = None
    if enable_self_heal and kb_prefix:
        vstore = _init_versioned_store(kb_prefix, kb)
        self_healer = ProductionSelfHealer(
            knowledge_base=kb,
            versioned_store=vstore,
            store_dir=os.path.join(out_dir, "healed_skill_store"),
            enforce_quality_gates=True,
        )

    def _build_summary(recs: list[dict]) -> dict:
        cnt = max(len(recs), 1)
        total_in = sum(r["input_tokens"] for r in recs)
        total_ca = sum(r["cached_tokens"] for r in recs)
        return {
            "benchmark": "webshop",
            "dataset_source": dataset_source,
            "split": split,
            "rl_manifest_sha256": manifest_hash,
            "num_tasks": len(recs),
            "kb_prefix": kb_prefix,
            "lm_name": lm_name,
            "temperature": temperature,
            "execution_mode": execution_mode,
            "ui_version": "webshop",
            "retrieval_mode": retrieval_mode,
            "retrieval_top_k": retrieval_top_k,
            "retrieval_layer_routing": retrieval_layer_routing or "two_tier",
            "enable_loop_guard": enable_loop_guard,
            "allow_recovery": effective_allow_recovery,
            "enable_self_heal": enable_self_heal,
            "enable_fast_path": enable_fast_path,
            "enable_kv_cache_context": enable_kv_cache_context,
            "avg_reward": round(sum(r["reward"] for r in recs) / cnt, 4),
            "success_rate": round(sum(r["success"] for r in recs) / cnt, 4),
            "avg_r_type": round(sum(r["r_type"] for r in recs) / cnt, 4),
            "avg_r_att": round(sum(r["r_att"] for r in recs) / cnt, 4),
            "avg_r_opt": round(sum(r["r_opt"] for r in recs) / cnt, 4),
            "avg_r_price": round(sum(r["r_price"] for r in recs) / cnt, 4),
            "validation_failure_rate": round(
                sum(r["validation_failures"] for r in recs)
                / max(sum(r["validation_attempts"] for r in recs), 1),
                4,
            ),
            "avg_steps": round(sum(r["steps"] for r in recs) / cnt, 2),
            "avg_time_s": round(sum(r["time_s"] for r in recs) / cnt, 2),
            "avg_tokens": round(sum(r["tokens"] for r in recs) / cnt, 1),
            "total_cached_tokens": total_ca,
            "cache_hit_rate": round(total_ca / total_in, 4) if total_in > 0 else 0.0,
            "total_recoveries": sum(r["recovery_count"] for r in recs),
            "total_hotfixes": sum(r["hotfix_count"] for r in recs),
            "details": recs,
        }

    results = []
    progress = JobProgress(len(tasks), "题")
    async with async_playwright() as p:
        for item in tasks:
            progress.begin(item["task_id"] if "task_id" in item else item["id"])
            tid = item["task_id"]
            session_id = uuid4().hex
            cookies = {"webshop_session": session_id}
            requests.post(f"{base_url}/__webshop/session/reset", cookies=cookies, params={"task_id": tid}, timeout=5).raise_for_status()
            monitor.reset()
            t0 = time.time()
            task_store_dir = os.path.join(out_dir, tid)
            if os.path.exists(task_store_dir):
                shutil.rmtree(task_store_dir, ignore_errors=True)

            actions: list[dict] = []
            task_error: str | None = None
            cookie = {"name": "webshop_session", "value": session_id, "expires": -1,
                      "httpOnly": True, "secure": False, "sameSite": "Lax",
                      "domain": urlparse(base_url).hostname, "path": "/"}
            browser = await make_browser(p, base_url, headless=True,
                                         storage_state={"cookies": [cookie], "origins": []})
            try:
                task_prompt = (
                    f"WebShop Shopping Task: {item['instruction_text']} "
                    "Search for matching products, open promising items to check their Features/Description "
                    "and Price, select ALL required option buttons (such as color/size/flavor/volume), "
                    "and click 'Buy Now' to complete the purchase. "
                    "Once you click 'Buy Now' and land on the order confirmation page (/done), the task is finished."
                )
                _, actions = await attempt_task(
                    browser,
                    lm,
                    {"type": "prod", "task": task_prompt},
                    max_steps=max_steps,
                    knowledge_base=kb,
                    store_dir=task_store_dir,
                    allow_recovery=effective_allow_recovery,
                    enable_loop_guard=enable_loop_guard,
                    retrieval_mode=retrieval_mode,
                    self_healer=self_healer,
                    task_id=tid,
                    enable_fast_path=enable_fast_path,
                    enable_kv_cache_context=enable_kv_cache_context,
                    terminal_url_patterns=["/done"],
                    execution_mode=execution_mode,
                    retrieval_top_k=retrieval_top_k,
                    retrieval_layer_routing=retrieval_layer_routing,
                )
            except Exception as exc:
                # 单题异常隔离：落盘完整 traceback 并继续评测剩余题目，避免单题偶发故障毁掉整轮长评测
                tb_str = traceback.format_exc()
                task_error = f"{type(exc).__name__}: {exc}"
                os.makedirs(task_store_dir, exist_ok=True)
                with open(os.path.join(task_store_dir, "error.txt"), "w", encoding="utf-8") as ef:
                    ef.write(tb_str)
                print(f"❌ [{tid}] Task raised unhandled exception (isolated):\n{tb_str}", flush=True)
            finally:
                await browser.close()

            elapsed = round(time.time() - t0, 2)
            state = requests.get(f"{base_url}/__webshop/session/state", cookies=cookies, timeout=5).json()
            rb = state.get("reward_breakdown") or {
                "reward": 0.0,
                "success": False,
                "r_type": 0.0,
                "r_att": 0.0,
                "r_opt": 0.0,
                "r_price": 0.0,
                "purchased_asin": "",
            }
            usages = monitor.as_dict().get("token_usages", [])
            input_tokens = sum(u.get("input_tokens", 0) for u in usages)
            cached_tokens = sum(u.get("cached_tokens", 0) for u in usages)
            tokens = sum(u.get("input_tokens", 0) + u.get("output_tokens", 0) for u in usages)
            recov_cnt = sum(len((a.get("result") or {}).get("recovery_results") or []) for a in actions)
            hotfix_cnt = sum(sum(1 for h in (a.get("hotfix_events") or []) if h.get("applied")) for a in actions)

            rec = {
                "id": tid,
                "instruction": item["instruction_text"],
                "success": bool(rb.get("success", False)),
                "reward": float(rb.get("reward", 0.0)),
                "r_type": float(rb.get("r_type", 0.0)),
                "r_att": float(rb.get("r_att", 0.0)),
                "r_opt": float(rb.get("r_opt", 0.0)),
                "r_price": float(rb.get("r_price", 0.0)),
                "purchased_asin": rb.get("purchased_asin", ""),
                "steps": len(actions),
                "time_s": elapsed,
                "tokens": tokens,
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "recovery_count": recov_cnt,
                "hotfix_count": hotfix_cnt,
                "validation_failures": sum(
                    a.get("validation_failures", 0) for a in actions
                ),
                "validation_attempts": sum(
                    a.get("validation_attempts", 1) for a in actions
                ),
                "error": task_error,
            }
            results.append(rec)
            progress.finish(item["task_id"] if "task_id" in item else item["id"])
            # 每完成一题增量落盘 summary.json，即使中途手动停止也保留全部已完成结果
            with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(_build_summary(results), f, indent=2, ensure_ascii=False)
            print(
                f"{tid} | reward={rec['reward']:.3f} (ok={rec['success']}) "
                f"[type={rec['r_type']:.2f} att={rec['r_att']:.2f} opt={rec['r_opt']:.2f} price={rec['r_price']:.0f}] "
                f"| steps={rec['steps']} | time={elapsed}s | tok={tokens} (cache={cached_tokens})"
                + (f" | ERROR={task_error}" if task_error else ""),
                flush=True,
            )

    summary = _build_summary(results)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== WEBSHOP SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2, ensure_ascii=False))
    try:
        await lm.client.close()
    except Exception:
        pass


def cli(
    base_url: str = "http://127.0.0.1:8003",
    kb_prefix: Optional[str] = None,
    lm_name: str = os.getenv("DEFAULT_LM_NAME", "deepseek-flash"),
    out_dir: str = "logs/eval_webshop_exp0",
    split: str = "test",
    num_tasks: int = 10,
    max_steps: int = 12,
    enable_loop_guard: bool = True,
    retrieval_mode: str = "hybrid_rerank",
    allow_recovery: bool = False,
    enable_self_heal: bool = False,
    enable_fast_path: bool = False,
    enable_kv_cache_context: bool = True,
    auto_server: bool = False,
    execution_mode: str = "codegen",
    retrieval_top_k: int = 3,
    retrieval_layer_routing: Optional[str] = None,
    temperature: Optional[float] = None,
    rl_manifest: Optional[str] = None,
):
    exit_code = 0
    try:
        asyncio.run(
            run_webshop_eval(
                base_url=base_url,
                kb_prefix=kb_prefix,
                lm_name=lm_name,
                temperature=temperature,
                rl_manifest=rl_manifest,
                out_dir=out_dir,
                split=split,
                num_tasks=num_tasks,
                max_steps=max_steps,
                enable_loop_guard=enable_loop_guard,
                retrieval_mode=retrieval_mode,
                allow_recovery=allow_recovery,
                enable_self_heal=enable_self_heal,
                enable_fast_path=enable_fast_path,
                enable_kv_cache_context=enable_kv_cache_context,
                auto_server=auto_server,
                execution_mode=execution_mode,
                retrieval_top_k=retrieval_top_k,
                retrieval_layer_routing=retrieval_layer_routing,
            )
        )
    except Exception:
        exit_code = 1
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


if __name__ == "__main__":
    typer.run(cli)
