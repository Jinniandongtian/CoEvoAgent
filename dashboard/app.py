"""SkillWeaver 轻量化本地可观测与控制面板（FastAPI, 零前端构建依赖）。

启动命令（在 SkillWeaver 目录下）：
    .venv/bin/uvicorn dashboard.app:app --host 127.0.0.1 --port 8001
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import threading
from uuid import uuid4
from pathlib import Path
from typing import Literal, Optional

from skillweaver.util.job_progress import latest_progress

import dotenv
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from dashboard.data_loader import (
    LOGS_DIR,
    PROJECT_ROOT,
    RL_REPORTS_DIR,
    list_eval_runs,
    list_explore_runs,
    list_healed_kbs,
    list_rl_runs,
    load_explore_run,
    load_rl_rollout_detail,
    load_rl_round_groups,
    load_rl_run,
    load_tasks,
    load_trajectory,
    safe_resolve_log_path,
)
from skillweaver.evolution.versioned_store import VersionedSkillStore
from skillweaver.evolution.utility import SkillUtility, UtilityConfig
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
from skillweaver.knowledge_base.skill_card import extract_skill_dependencies, topological_sort_skills

TARGET_BASE_URL = os.getenv("OPS_ADMIN_URL", "http://127.0.0.1:8000").rstrip("/")
UI_HTML_PATH = Path(__file__).resolve().parent / "ui.html"
SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")
SAFE_MODEL_RE = re.compile(r"^[a-zA-Z0-9._:/\-]+$")

app = FastAPI(title="SkillWeaver Control & Observability Dashboard")
STATE_LOCK = threading.RLock()


class JobManager:
    """单并发受控子进程执行器（无 shell=True，防并发踩踏数据库与浏览器）。"""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.job_type: str | None = None
        self.cmd_display: str = ""
        self.log_file_path: str | None = None
        self._log_handle = None
        self._utility_config_path: Path | None = None

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, job_type: str, cmd: list[str]) -> dict:
        with STATE_LOCK:
            if self.is_running():
                raise HTTPException(status_code=409, detail="已有任务正在运行，请等待完成或先点击停止。")
            if self._log_handle is not None:
                try:
                    self._log_handle.close()
                except Exception:
                    pass
            tmp = tempfile.NamedTemporaryFile(
                mode="w+", prefix=f"sw_job_{job_type}_", suffix=".log", delete=False, encoding="utf-8"
            )
            self.log_file_path = tmp.name
            self._log_handle = tmp
            self.job_type = job_type
            self.cmd_display = " ".join(cmd)
            if self._utility_config_path is not None:
                self._utility_config_path.unlink(missing_ok=True)
                self._utility_config_path = None
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=tmp,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            if "--utility-config-path" in cmd:
                self._utility_config_path = Path(cmd[cmd.index("--utility-config-path") + 1])
            return self.status()

    def stop(self) -> dict:
        if self.is_running() and self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        return self.status()

    def status(self) -> dict:
        running = self.is_running()
        returncode = None if self.proc is None else self.proc.poll()
        if not running and self._utility_config_path is not None:
            self._utility_config_path.unlink(missing_ok=True)
            self._utility_config_path = None
        log_tail = ""
        progress = None
        if self.log_file_path and os.path.exists(self.log_file_path):
            try:
                with open(self.log_file_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                log_tail = "".join(lines[-80:])
                progress = latest_progress(lines)
            except Exception:
                log_tail = ""
        return {
            "running": running,
            "job_type": self.job_type,
            "pid": self.proc.pid if self.proc else None,
            "returncode": returncode,
            "command": self.cmd_display,
            "log_tail": log_tail,
            "progress": progress,
        }


job_manager = JobManager()
_WEBSHOP_PROC: subprocess.Popen | None = None


def _ensure_webshop_server_running(target_url: str) -> None:
    """若探索目标为本地 WebShop (:8003) 且尚未启动，自动在后台拉起 webshop_server。"""
    global _WEBSHOP_PROC
    clean = target_url.rstrip("/")
    try:
        r = requests.get(f"{clean}/__webshop/tasks", timeout=1.0)
        if r.status_code == 200:
            return
    except Exception:
        pass

    port = int(clean.split(":")[-1])
    py = _python_bin()
    _WEBSHOP_PROC = subprocess.Popen(
        [py, "-m", "uvicorn", "benchmarks.webshop_server:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(50):
        try:
            r = requests.get(f"{clean}/__webshop/tasks", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(0.1)
    raise HTTPException(status_code=503, detail=f"自动拉起 WebShop 服务 ({clean}) 超时，请手动启动后重试。")


def _python_bin() -> str:
    venv_py = PROJECT_ROOT / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.exists() else sys.executable


def _validate_safe_dir_name(name: str, field_name: str) -> str:
    cleaned = name.strip()
    if not cleaned or not SAFE_NAME_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} 仅允许字母、数字、下划线和短横线。",
        )
    return cleaned


def _validate_kb_prefix(kb_prefix: Optional[str]) -> Optional[str]:
    if not kb_prefix or not kb_prefix.strip():
        return None
    cleaned = kb_prefix.strip()
    if ".." in cleaned or not cleaned.startswith("logs/"):
        raise HTTPException(status_code=400, detail="kb_prefix 必须位于 logs/ 目录下。")
    code_file = PROJECT_ROOT / f"{cleaned}_code.py"
    if not code_file.exists():
        raise HTTPException(status_code=404, detail=f"未找到技能库文件: {cleaned}_code.py")
    return cleaned


def _validate_lm_name(lm_name: Optional[str]) -> Optional[str]:
    if not lm_name or not lm_name.strip():
        return None
    cleaned = lm_name.strip()
    if not SAFE_MODEL_RE.match(cleaned):
        raise HTTPException(status_code=400, detail="非法的模型名称格式。")
    return cleaned


class UtilityOptions(BaseModel):
    reward_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    health_weight: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    steps_weight: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    tokens_weight: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    step_scale: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    token_scale: float = Field(default=10000.0, gt=0, allow_inf_nan=False)
    empty_penalty: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    dominance_similarity: float = Field(default=0.85, ge=0, le=1, allow_inf_nan=False)
    minimum_calls: int = Field(default=3, ge=3, le=1000)
    enable_toxic: bool = True
    enable_zombie: bool = True
    enable_dominance: bool = True


class StartJobRequest(BaseModel):
    job_type: Literal["explore", "eval", "eval_webshop", "attempt"]
    out_name: Optional[str] = None
    lm_name: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    iterations: int = Field(default=6, ge=1, le=50)
    num_tasks: int = Field(default=10, ge=1, le=100)
    target_url: Optional[str] = None
    kb_prefix: Optional[str] = None
    task: Optional[str] = None
    enable_site_probe: bool = True
    enable_negative_ledger: bool = True
    enable_explore_grounding: bool = True
    enable_loop_guard: bool = True
    enable_hybrid_rag: bool = True
    enable_ast_quality_gate: bool = True
    enable_replay_gate: bool = True
    webshop_train_curriculum: bool = False
    curriculum_seed: int = Field(default=42, ge=0, le=999999)
    enable_utility: bool = False
    utility_check_every: int = Field(default=5, ge=1, le=50)
    utility_validation_size: int = Field(default=15, ge=1, le=100)
    utility_config: UtilityOptions = Field(default_factory=UtilityOptions)
    retrieval_mode: str = "hybrid_rerank"
    ui_version: Optional[str] = None
    allow_recovery: bool = False
    enable_self_heal: bool = False
    enable_fast_path: bool = False
    safety_policy: Literal["audit", "dry_run", "strict"] = "audit"
    enable_kv_cache_context: bool = True
    execution_mode: Literal["codegen", "function_calling"] = "codegen"


class RollbackRequest(BaseModel):
    skill_name: str
    target_version: Optional[int] = None
    reason: str = "dashboard_rollback"


# ==============================================================================
# 1. 页面与只读可观测 API
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))


class RestoreSkillRequest(BaseModel):
    skill_name: str


def _save_current_library(run_dir, store, kb):
    store.save(run_dir / "skill_store")
    kb.save(str(run_dir / "kb_frozen"))
    iterations = [p for p in run_dir.glob("iter_*") if p.is_dir() and p.name[5:].isdigit()]
    if iterations:
        kb.save(str(max(iterations, key=lambda p: int(p.name[5:])) / "kb_post"))


@app.post("/api/explore-runs/{run_name}/restore")
def api_restore_skill(run_name: str, req: RestoreSkillRequest):
    with STATE_LOCK:
        if job_manager.is_running():
            raise HTTPException(status_code=409, detail="请先停止正在运行的任务，再恢复技能。")
        run_dir = (LOGS_DIR / run_name).resolve()
        if not run_dir.is_relative_to(LOGS_DIR.resolve()) or not run_dir.is_dir():
            raise HTTPException(status_code=404, detail="未找到探索目录")
        try:
            store = VersionedSkillStore.load(run_dir / "skill_store")
            record = store.records.get(req.skill_name)
            if record is None:
                raise KeyError(req.skill_name)
            if store.get_active_verified(req.skill_name) is not None:
                return {"ok": True, "restored_skills": [], "already_active": True}
            utility_path = run_dir / "utility_telemetry.json"
            utility = None
            batch = None
            if utility_path.exists():
                raw = json.loads(utility_path.read_text())
                utility = SkillUtility(utility_path, set(raw["allowed_train_ids"]))
                batch = next((b for b in reversed(utility.batches)
                              if b["status"] == "applied" and b["versions"].get(req.skill_name) ==
                              next((v.version for v in reversed(record.versions) if v.gate_passed), None)), None)
            kb = KnowledgeBase()
            if batch is not None:
                utility.restore_batch(store, kb, batch["id"])
                restored = list(batch["versions"])
            else:
                pending = [req.skill_name]
                selected = {}
                while pending:
                    name = pending.pop()
                    if name in selected or store.get_active_verified(name) is not None:
                        continue
                    rec = store.records.get(name)
                    target = next((v for v in reversed(rec.versions) if v.gate_passed), None) if rec else None
                    if target is None:
                        raise ValueError(f"技能 {name} 没有已验证版本，无法恢复。")
                    selected[name] = target
                    pending.extend(extract_skill_dependencies(target.source, store.records))
                order, cycles = topological_sort_skills({n: v.source for n, v in selected.items()})
                if cycles:
                    raise ValueError("恢复目标包含环依赖。")
                for name in order:
                    store.rollback(name, selected[name].version, reason="dashboard_restore")
                SkillUtility.sync_knowledge_base(store, kb)
                restored = order
            _save_current_library(run_dir, store, kb)
            return {"ok": True, "restored_skills": restored,
                    "batch_id": batch["id"] if batch else None}
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models")
def api_models():
    """读取 .env 中已配置的 API Provider，动态返回可在探索/评测页切换的模型列表。"""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        dotenv.load_dotenv(env_file, override=True)

    default_model = (os.getenv("DEFAULT_LM_NAME") or "glm-4.5-air").strip()
    models: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(model_id: str, label: str, provider: str) -> None:
        if model_id and model_id not in seen:
            seen.add(model_id)
            models.append({"id": model_id, "label": label, "provider": provider})

    if os.getenv("ZHIPU_API_KEY"):
        _add("glm-5.4", "智谱 · glm-5.4（5.4旗舰思考）", "zhipu")
        _add("glm-5.3", "智谱 · glm-5.3（5.3思考）", "zhipu")
        _add("glm-5.3-flash", "智谱 · glm-5.3-flash（5.3轻量思考）", "zhipu")
        _add("glm-5.3-flashx", "智谱 · glm-5.3-flashx（5.3极速思考）", "zhipu")
        _add("glm-5.2", "智谱 · glm-5.2", "zhipu")
        _add("glm-5.1", "智谱 · glm-5.1", "zhipu")
        _add("glm-5-turbo", "智谱 · glm-5-turbo（5系高速）", "zhipu")
        _add("glm-5", "智谱 · glm-5（5系旗舰）", "zhipu")
        _add("glm-4.7", "智谱 · glm-4.7（4.7旗舰）", "zhipu")
        _add("glm-4.5-air", "智谱 · glm-4.5-air（高速 / KV-Cache）", "zhipu")
        _add("glm-4.5-flash", "智谱 · glm-4.5-flash（免费 / KV-Cache）", "zhipu")
        _add("glm-4.5v", "智谱 · glm-4.5v（多模态视觉）", "zhipu")

    if os.getenv("DEEPSEEKER_API_KEY") or os.getenv("DEEPSEEK_API_KEY"):
        _add("deepseek-chat", "DeepSeek · deepseek-chat（V3 标准）", "deepseek")
        _add("deepseek-flash", "DeepSeek · deepseek-flash（高速）", "deepseek")
        _add("deepseek-reasoner", "DeepSeek · deepseek-reasoner（推理）", "deepseek")

    if (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")) and (
        os.getenv("HUGGINGFACE_BASE_URL") or os.getenv("HF_BASE_URL")
    ):
        quantization = (os.getenv("HUGGINGFACE_QUANTIZATION") or "").strip()
        detail = f"7B / 纯文本 / {quantization}" if quantization else "7B / 纯文本"
        _add("Qwen/Qwen2.5-Coder-7B-Instruct", f"Hugging Face · Qwen2.5-Coder-7B-Instruct（{detail}）", "huggingface")

    if os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY"):
        _add(
            "Qwen/Qwen3.5-9B:deepinfra",
            "Hugging Face · Qwen3.5-9B（DeepInfra / 托管 API）",
            "huggingface",
        )

    if os.getenv("SILICONFLOW_API_KEY"):
        _add("Qwen/Qwen3.5-9B", "硅基流动 · Qwen3.5-9B（9B / 文本评测 / 非思考）", "siliconflow")

    if os.getenv("OPENAI_API_KEY"):
        _add("gpt-4o", "OpenAI · gpt-4o", "openai")
        _add("gpt-4o-mini", "OpenAI · gpt-4o-mini", "openai")

    if default_model and default_model not in seen:
        models.insert(0, {"id": default_model, "label": f"默认 · {default_model}", "provider": "default"})

    return {"default_model": default_model, "models": models}


@app.get("/api/explore-runs")
def api_explore_runs():
    return {"runs": list_explore_runs(), "healed_kbs": list_healed_kbs()}


@app.get("/api/explore-runs/{run_name}")
def api_explore_run_detail(run_name: str):
    detail = load_explore_run(run_name)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Explore run '{run_name}' not found")
    return detail


@app.post("/api/explore-runs/{run_name}/rollback")
def api_explore_run_rollback(run_name: str, req: RollbackRequest):
    with STATE_LOCK:
        if job_manager.is_running():
            raise HTTPException(status_code=409, detail="请先停止正在运行的任务，再回滚技能。")
        """三态技能库一键回滚：将指定技能回滚到目标已验证版本并同步更新最新 kb_post_code.py。"""
        run_dir = (LOGS_DIR / run_name).resolve()
        try:
            run_dir.relative_to(LOGS_DIR.resolve())
        except Exception:
            raise HTTPException(status_code=400, detail="非法的实验目录名称")
        store_dir = run_dir / "skill_store"
        if not (store_dir / "registry.json").exists():
            raise HTTPException(status_code=404, detail=f"实验 '{run_name}' 未启用三态版本库（无 skill_store/registry.json）")

        try:
            store = VersionedSkillStore.load(store_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            restored = store.rollback(
                name=req.skill_name,
                target_version=req.target_version,
                reason=req.reason,
                reference="dashboard_rollback",
            )
        except (KeyError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))

        store.save(store_dir)

        kb = KnowledgeBase()
        SkillUtility.sync_knowledge_base(store, kb)
        _save_current_library(run_dir, store, kb)

        return {
            "ok": True,
            "skill_name": req.skill_name,
            "restored_version": restored.version,
            "state": restored.state,
        }



@app.get("/api/tasks")
def api_tasks():
    return {"tasks": load_tasks()}


@app.get("/api/eval-runs")
def api_eval_runs():
    return {"evals": list_eval_runs()}


@app.delete("/api/eval-runs/{run_name}")
def api_delete_eval_run(run_name: str):
    """Remove a finished evaluation from the dashboard; retain files in a trash directory."""
    with STATE_LOCK:
        name = _validate_safe_dir_name(run_name, "run_name")
        if job_manager.is_running():
            raise HTTPException(status_code=409, detail="请等待当前任务结束或先停止任务，再删除实验。")
        root = LOGS_DIR.resolve()
        source = root / name
        if source.is_symlink() or source.resolve().parent != root:
            raise HTTPException(status_code=400, detail="不能删除符号链接或 logs 外的目录。")
        if not source.is_dir():
            raise HTTPException(status_code=404, detail="实验不存在或已删除。")
        try:
            summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise HTTPException(status_code=400, detail="该目录不是有效的评估实验。")
        if not isinstance(summary, dict) or not isinstance(summary.get("details"), list):
            raise HTTPException(status_code=400, detail="该目录不是有效的评估实验。")
        trash = root / ".deleted_evals"
        if trash.is_symlink():
            raise HTTPException(status_code=400, detail="回收目录不能是符号链接。")
        trash.mkdir(exist_ok=True)
        target = trash / f"{name}_{time.time_ns()}_{uuid4().hex[:8]}"
        source.rename(target)
        return {"ok": True, "name": name, "archived_to": str(target.relative_to(root))}


@app.get("/api/mcp/tools")
def api_mcp_tools(run_name: str = Query(...)):
    """将指定探索实验的 Verified 技能库实时编译为标准 MCP Tools 描述符清单。"""
    from skillweaver.mcp_server import SkillWeaverMCPGateway

    run_dir = (LOGS_DIR / run_name).resolve()
    try:
        run_dir.relative_to(LOGS_DIR.resolve())
    except Exception:
        raise HTTPException(status_code=400, detail="非法的实验目录名")
    store_dir = run_dir / "skill_store"
    if not (store_dir / "registry.json").exists():
        raise HTTPException(status_code=404, detail=f"实验 '{run_name}' 未启用三态版本库，无法编译 MCP Tools。")
    try:
        gw = SkillWeaverMCPGateway.from_paths(store_dir=str(store_dir), base_url=TARGET_BASE_URL)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"run_name": run_name, "protocolVersion": "2024-11-05", "tools": gw.list_tools()}


@app.get("/api/trajectory")
def api_trajectory(rel_dir: str = Query(...)):
    trace = load_trajectory(rel_dir)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trajectory '{rel_dir}' not found")
    return trace


@app.get("/api/image")
def api_image(path: str = Query(...)):
    resolved = safe_resolve_log_path(path)
    if resolved is None or resolved.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(resolved)


# ==============================================================================
# 2. 靶场状态监控与一键控制代理（mock_ops_admin :8000）
# ==============================================================================
@app.get("/api/target/state")
def api_target_state():
    try:
        r = requests.get(f"{TARGET_BASE_URL}/__admin/state", timeout=2.5)
        r.raise_for_status()
        data = r.json()
        return {"online": True, "base_url": TARGET_BASE_URL, **data}
    except Exception as e:
        return {"online": False, "base_url": TARGET_BASE_URL, "error": str(e)}


@app.post("/api/target/reset")
def api_target_reset():
    try:
        r = requests.post(f"{TARGET_BASE_URL}/__admin/reset", timeout=3.0)
        r.raise_for_status()
        return {"ok": True, **r.json()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"无法连接靶场 {TARGET_BASE_URL}: {e}")


@app.post("/api/target/ui-version")
def api_target_ui_version(version: Literal["v1", "v2"] = Query(...)):
    try:
        r = requests.post(f"{TARGET_BASE_URL}/__admin/ui_version", params={"version": version}, timeout=3.0)
        r.raise_for_status()
        return {"ok": True, **r.json()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"无法切换靶场 UI 版本: {e}")


# ==============================================================================
# 3. 受控任务启动与日志流查看
# ==============================================================================
@app.get("/api/jobs/status")
def api_jobs_status():
    return job_manager.status()


@app.post("/api/jobs/stop")
def api_jobs_stop():
    return job_manager.stop()


@app.post("/api/jobs/start")
def api_jobs_start(req: StartJobRequest):
    if req.job_type in ("eval", "eval_webshop") and req.enable_self_heal:
        raise HTTPException(status_code=400, detail="正式评估冻结技能库，请在探索阶段自愈。")
    py = _python_bin()
    kb_prefix = _validate_kb_prefix(req.kb_prefix)
    lm_name = _validate_lm_name(req.lm_name)

    if req.job_type == "explore":
        if req.enable_utility and (not req.webshop_train_curriculum or not req.enable_replay_gate):
            raise HTTPException(status_code=400, detail="效用体检需要启用 WebShop Train 课程与 ReplayGate。")
        out_name = _validate_safe_dir_name(req.out_name or "explore_ui_run", "out_name")
        out_dir = f"logs/{out_name}"
        if (PROJECT_ROOT / out_dir).exists():
            raise HTTPException(status_code=400, detail=f"输出目录 {out_dir} 已存在，请换个名称避免覆盖。")
        explore_target = (req.target_url or TARGET_BASE_URL).strip()
        if not explore_target.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise HTTPException(status_code=400, detail="target_url 仅允许本地靶场地址（127.0.0.1 / localhost）。")
        if explore_target.rstrip("/").endswith(":8003"):
            _ensure_webshop_server_running(explore_target)
        elif req.webshop_train_curriculum:
            raise HTTPException(
                status_code=400,
                detail="webshop_train_curriculum 仅支持 WebShop (:8003) 靶场，请先切换目标站点。",
            )
        cmd = [
            py,
            "-m",
            "skillweaver.explore",
            explore_target,
            out_dir,
            "--iterations",
            str(req.iterations),
            "--enable-site-probe" if req.enable_site_probe else "--no-enable-site-probe",
            "--enable-negative-ledger" if req.enable_negative_ledger else "--no-enable-negative-ledger",
            "--enable-explore-grounding" if req.enable_explore_grounding else "--no-enable-explore-grounding",
            "--enable-loop-guard" if req.enable_loop_guard else "--no-enable-loop-guard",
            "--enable-hybrid-rag" if req.enable_hybrid_rag else "--no-enable-hybrid-rag",
            "--enable-ast-quality-gate" if req.enable_ast_quality_gate else "--no-enable-ast-quality-gate",
            "--enable-replay-gate" if req.enable_replay_gate else "--no-enable-replay-gate",
            "--webshop-train-curriculum" if req.webshop_train_curriculum else "--no-webshop-train-curriculum",
            "--curriculum-seed",
            str(req.curriculum_seed),
        ]
        cmd.extend(["--utility-check-every", str(req.utility_check_every if req.enable_utility else 0),
                    "--utility-validation-size", str(req.utility_validation_size)])
        if req.enable_utility:
            if job_manager.is_running():
                raise HTTPException(status_code=409, detail="已有任务正在运行")
            with tempfile.NamedTemporaryFile(mode="w", prefix="sw_utility_", suffix=".json", delete=False) as config:
                json.dump(req.utility_config.model_dump(), config)
                config_path = config.name
            cmd.extend(["--utility-config-path", config_path])
        if lm_name:
            cmd.extend([
                "--agent-lm-name",
                lm_name,
                "--api-synthesis-lm-name",
                lm_name,
                "--success-check-lm-name",
                lm_name,
            ])
        if kb_prefix:
            cmd.extend(["--knowledge-base-path-prefix", kb_prefix])
        try:
            return job_manager.start("explore", cmd)
        except Exception:
            if req.enable_utility:
                Path(config_path).unlink(missing_ok=True)
            raise

    if req.job_type == "eval":
        out_name = _validate_safe_dir_name(req.out_name or "eval_ui_run", "out_name")
        mode = req.retrieval_mode if req.retrieval_mode in ("llm", "bm25", "dense", "hybrid_rrf", "hybrid_rerank") else "hybrid_rerank"
        cmd = [
            py,
            "eval_baseline.py",
            "--base-url",
            TARGET_BASE_URL,
            "--out-dir",
            f"logs/{out_name}",
            "--retrieval-mode",
            mode,
            "--enable-loop-guard" if req.enable_loop_guard else "--no-enable-loop-guard",
            "--allow-recovery" if (req.allow_recovery or req.enable_self_heal) else "--no-allow-recovery",
            "--enable-self-heal" if req.enable_self_heal else "--no-enable-self-heal",
            "--enable-fast-path" if req.enable_fast_path else "--no-enable-fast-path",
            "--safety-policy",
            req.safety_policy,
            "--enable-kv-cache-context" if req.enable_kv_cache_context else "--no-enable-kv-cache-context",
        ]
        if req.temperature is not None:
            cmd.extend(["--temperature", str(req.temperature)])
        if lm_name:
            cmd.extend(["--lm-name", lm_name])
        if req.ui_version in ("v1", "v2"):
            cmd.extend(["--ui-version", req.ui_version])
        if kb_prefix:
            cmd.extend(["--kb-prefix", kb_prefix])
        return job_manager.start("eval", cmd)

    if req.job_type == "eval_webshop":
        out_name = _validate_safe_dir_name(req.out_name or "eval_webshop_run", "out_name")
        mode = req.retrieval_mode if req.retrieval_mode in ("llm", "bm25", "dense", "hybrid_rrf", "hybrid_rerank") else "hybrid_rerank"
        cmd = [
            py,
            "eval_webshop.py",
            "--out-dir",
            f"logs/{out_name}",
            "--num-tasks",
            str(req.num_tasks),
            "--retrieval-mode",
            mode,
            "--enable-loop-guard" if req.enable_loop_guard else "--no-enable-loop-guard",
            "--allow-recovery" if (req.allow_recovery or req.enable_self_heal) else "--no-allow-recovery",
            "--enable-self-heal" if req.enable_self_heal else "--no-enable-self-heal",
            "--enable-fast-path" if req.enable_fast_path else "--no-enable-fast-path",
            "--enable-kv-cache-context" if req.enable_kv_cache_context else "--no-enable-kv-cache-context",
            "--execution-mode",
            req.execution_mode,
            "--auto-server",
        ]
        if req.temperature is not None:
            cmd.extend(["--temperature", str(req.temperature)])
        if lm_name:
            cmd.extend(["--lm-name", lm_name])
        if kb_prefix:
            cmd.extend(["--kb-prefix", kb_prefix])
        return job_manager.start("eval_webshop", cmd)

    if req.job_type == "attempt":
        task_text = (req.task or "").strip()
        if not task_text:
            raise HTTPException(status_code=400, detail="请输入要执行的单任务描述。")
        cmd = [
            py,
            "-m",
            "skillweaver.attempt_task",
            TARGET_BASE_URL,
            task_text,
            "--headless",
        ]
        if lm_name:
            cmd.extend(["--agent-lm-name", lm_name])
        if kb_prefix:
            cmd.extend(["--knowledge-base-path-prefix", kb_prefix])
        return job_manager.start("attempt", cmd)

    raise HTTPException(status_code=400, detail="Unsupported job type")


# ==============================================================================
# 4. RL 实验监控与远程日志轻量同步
# ==============================================================================
@app.get("/api/rl/runs")
def api_rl_runs():
    return {"runs": list_rl_runs()}


@app.get("/api/rl/runs/{run_name}")
def api_rl_run_detail(run_name: str):
    name = _validate_safe_dir_name(run_name, "run_name")
    data = load_rl_run(name)
    if data is None:
        raise HTTPException(status_code=404, detail=f"RL run '{name}' not found")
    return data


@app.get("/api/rl/runs/{run_name}/rounds/{round_id}")
def api_rl_round_groups(run_name: str, round_id: int):
    name = _validate_safe_dir_name(run_name, "run_name")
    if round_id < 0 or round_id > 9999:
        raise HTTPException(status_code=400, detail="Invalid round_id")
    data = load_rl_round_groups(name, round_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Round {round_id} rollouts not found")
    return data


@app.get("/api/rl/runs/{run_name}/rounds/{round_id}/rollout")
def api_rl_rollout_detail(
    run_name: str,
    round_id: int,
    task_id: str = Query(...),
    sample: int = Query(..., ge=0, le=100),
):
    name = _validate_safe_dir_name(run_name, "run_name")
    tid = _validate_safe_dir_name(task_id, "task_id")
    data = load_rl_rollout_detail(name, round_id, tid, sample)
    if data is None:
        raise HTTPException(status_code=404, detail="Rollout detail not found")
    return data


@app.post("/api/rl/sync-remote")
def api_rl_sync_remote(
    include_images: bool = Query(False),
    server: Literal["autodl", "youyun"] = Query("autodl"),
):
    """从所选训练机增量拉取 RL 日志，不下载模型权重。"""
    from dashboard.remote_sync import sync_rl_logs
    try:
        return sync_rl_logs(PROJECT_ROOT, LOGS_DIR, RL_REPORTS_DIR,
                            server=server, include_images=include_images)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="远程机器配置文件不存在") from error
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
