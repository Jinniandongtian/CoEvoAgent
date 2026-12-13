"""数据读取与日志解析层（Single Source of Truth）。

纯只读扫描本地 `logs/` 与 `mock_ops_admin/tasks.json`，将散落的 JSON/Python 产物
聚合成结构化的技能清单、迭代演化 Diff、失败归因、检索追踪与消融对比矩阵。
"""

from __future__ import annotations

import ast
import difflib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
RL_REPORTS_DIR = PROJECT_ROOT / "deployment_reports"
TASKS_PATH = PROJECT_ROOT / "mock_ops_admin" / "tasks.json"

# 统一特性注册表：顶部徽章悬停气泡 + “演化时间线”版本改动对比卡均由此处驱动
FEATURE_CATALOG: list[dict[str, str]] = [
    {
        "key": "enable_site_probe",
        "badge": "SiteProbe",
        "color": "b-blue",
        "title": "只读站点拓扑探测",
        "summary": "探索前用零 LLM 消耗的只读 BFS 扫描代表性页面、表单字段和表格结构，生成站点真实能力图谱。",
        "solves": "根治原版仅凭首页脑补不存在功能（如建订单/建工单）导致的 57% 探索算力浪费。",
        "code_ref": "skillweaver/exploration/site_probe.py",
    },
    {
        "key": "enable_negative_ledger",
        "badge": "NegativeLedger",
        "color": "b-purple",
        "title": "失败任务负向台账",
        "summary": "持久化记录已失败/已证伪的探索任务与归因类别，并在后续选题 Prompt 中显式屏蔽。",
        "solves": "根治跨轮失忆（如 iter_0 撞墙后 iter_3 又重复提出同一不可行任务）。",
        "code_ref": "skillweaver/exploration/negative_ledger.py",
    },
    {
        "key": "enable_explore_grounding",
        "badge": "ExploreGrounding",
        "color": "b-green",
        "title": "探索态自采样指令",
        "summary": "区分离线探索态与生产问答态，要求 Agent 自主从当前页面采样真实记录跑完闭环并验证持久化。",
        "solves": "根治探索期因未给具体参数而提前反问用户放弃（如原版 iter_4）。",
        "code_ref": "skillweaver/templates/__init__.py",
    },
    {
        "key": "enable_loop_guard",
        "badge": "LoopGuard",
        "color": "b-amber",
        "title": "两级无进展死循环熔断",
        "summary": "基于 URL+AXTree 哈希指纹检测状态停滞：连续 2 步无变化注入软警告纠偏，连续 3 步硬熔断止损。",
        "solves": "打破无强反馈表单的重复点击死循环，并在底层卡死时及时止损省 Token。",
        "code_ref": "skillweaver/exploration/loop_guard.py",
    },
    {
        "key": "enable_hybrid_rag",
        "badge": "HybridRAG",
        "color": "b-blue",
        "title": "混合检索与重排技能路由",
        "summary": "BM25 词法匹配 + Dense 语义召回 + RRF 融合 + Cross-Encoder 重排 + 置信度阈值门控。",
        "solves": "替代原版全量塞给 LLM 硬挑，消除技能膨胀与无关任务 Token 倒挂。",
        "code_ref": "skillweaver/retrieval/hybrid_router.py",
    },
    {
        "key": "enable_ast_quality_gate",
        "badge": "ASTQualityGate",
        "color": "b-green",
        "title": "AST 参数覆盖与回执静态门控",
        "summary": "在技能入库前用 AST 强制校验所有业务入参 100% 被实际引用，且必须返回非 None 显式回执。",
        "solves": "拦截忽略入参写死常量的伪泛化技能，以及静默操作无回执的盲执行函数。",
        "code_ref": "skillweaver/knowledge_base/code_verification.py",
    },
    {
        "key": "enable_replay_gate",
        "badge": "ReplayGate",
        "color": "b-purple",
        "title": "三态版本库与回放门控",
        "summary": "以 Draft / Verified / Deprecated 三态管理技能版本，新候选须通过静态 AST + 动态回放 + 历史回归防退化才可晋升，支持一键回滚。",
        "solves": "根治原版覆盖写脏技能库且无法回退的问题，防止退化或半成品技能污染生产路由。",
        "code_ref": "skillweaver/evolution/replay_gate.py",
    },
]


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def safe_resolve_log_path(rel_path: str) -> Path | None:
    """严格校验相对路径位于 logs/ 或 deployment_reports/ 目录内，防止路径穿越。"""
    try:
        roots = [LOGS_DIR.resolve()]
        if RL_REPORTS_DIR.exists():
            roots.append(RL_REPORTS_DIR.resolve())
        if rel_path.startswith("deployment_reports/") and RL_REPORTS_DIR.exists():
            sub = rel_path[len("deployment_reports/"):]
            candidate = (RL_REPORTS_DIR / sub).resolve()
            candidate.relative_to(RL_REPORTS_DIR.resolve())
            if candidate.exists() and candidate.is_file():
                return candidate
        candidate = (LOGS_DIR / rel_path).resolve()
        candidate.relative_to(roots[0])
        if candidate.exists() and candidate.is_file():
            return candidate
    except Exception:
        return None
    return None


def parse_skills_from_kb(code_path: Path, metadata_path: Path) -> list[dict[str, Any]]:
    """使用 AST 解析 kb_post_code.py 并合并 kb_post_metadata.json 的版本/验证状态。"""
    if not code_path.exists():
        return []
    code = code_path.read_text(encoding="utf-8")
    metadata = _read_json(metadata_path, default={}) or {}
    fn_meta_map: dict[str, dict[str, Any]] = metadata.get("functions", {})

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines = code.splitlines()
    skills: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        start = (node.lineno or 1) - 1
        end = node.end_lineno or len(lines)
        source = "\n".join(lines[start:end])
        doc = ast.get_docstring(node) or ""
        doc_summary = doc.strip().splitlines()[0] if doc.strip() else ""

        args = []
        for arg in node.args.args:
            if arg.arg == "page":
                continue
            ann = ast.unparse(arg.annotation) if arg.annotation is not None else "Any"
            args.append(f"{arg.arg}: {ann}")

        meta = fn_meta_map.get(node.name, {})
        test_count = int(meta.get("test_count", 0))
        version = int(meta.get("version", 0))
        events = meta.get("events", [])
        status = "Verified" if test_count > 0 else "Draft"

        skills.append(
            {
                "name": node.name,
                "signature": f"async def {node.name}(page, {', '.join(args)})"
                if args
                else f"async def {node.name}(page)",
                "args": args,
                "doc_summary": doc_summary,
                "docstring": doc,
                "source": source,
                "version": version,
                "test_count": test_count,
                "status": status,
                "events": events,
            }
        )
    return skills


def list_explore_runs() -> list[dict[str, Any]]:
    """列出所有包含 iter_* 或 explore_params.json 的自进化探索目录。"""
    if not LOGS_DIR.exists():
        return []
    runs = []
    for d in sorted(LOGS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        iter_dirs = sorted(
            [p for p in d.iterdir() if p.is_dir() and p.name.startswith("iter_")],
            key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1,
        )
        if not (d / "explore_params.json").exists() and not iter_dirs:
            continue
        params = _read_json(d / "explore_params.json", default={}) or {}
        # 选取最后一个真实落盘了 kb_post_code.py 的轮次，避免中途手动停止的空轮次导致挂载 404
        valid_kb_iters = [p for p in iter_dirs if (p / "kb_post_code.py").exists()]
        latest_kb_dir = valid_kb_iters[-1] if valid_kb_iters else (iter_dirs[-1] if iter_dirs else None)
        latest_kb_meta = (
            _read_json(latest_kb_dir / "kb_post_metadata.json", default={}) if latest_kb_dir else {}
        ) or {}
        fns = latest_kb_meta.get("functions", {})
        host_str = str(params.get("host", ""))
        site_tag = "webshop" if (":8003" in host_str or "webshop" in d.name.lower()) else "ops_admin"
        runs.append(
            {
                "name": d.name,
                "site_tag": site_tag,
                "iterations": len(iter_dirs),
                "model": params.get("agent_lm_name", "unknown"),
                "total_skills": len(fns),
                "verified_skills": sum(1 for v in fns.values() if v.get("test_count", 0) > 0),
                "has_site_probe": bool(params.get("enable_site_probe", False)),
                "has_loop_guard": bool(params.get("enable_loop_guard", False)),
                "has_negative_ledger": bool(params.get("enable_negative_ledger", False)),
                "has_ast_quality_gate": bool(params.get("enable_ast_quality_gate", False)),
                "has_replay_gate": bool(params.get("enable_replay_gate", False)),
                "kb_prefix": f"logs/{d.name}/{latest_kb_dir.name}/kb_post"
                if (latest_kb_dir and (latest_kb_dir / "kb_post_code.py").exists())
                else None,
            }
        )
    return runs


def list_healed_kbs() -> list[dict[str, Any]]:
    """列出评测目录中由在线自愈热修产出的 healed_kb 技能库。"""
    if not LOGS_DIR.exists():
        return []
    healed = []
    for d in sorted(LOGS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        code_path = d / "healed_kb_code.py"
        meta_path = d / "healed_kb_metadata.json"
        if not (code_path.exists() and meta_path.exists()):
            continue
        skills = parse_skills_from_kb(code_path, meta_path)
        healed.append(
            {
                "name": f"{d.name} (healed_kb)",
                "kb_prefix": f"logs/{d.name}/healed_kb",
                "total_skills": len(skills),
            }
        )
    return healed


def _parse_single_skill_source(skill_name: str, source: str) -> dict[str, Any]:
    """从单函数源码中提取参数签名与 docstring，供三态版本库中的仅 Draft/Deprecated 技能展示。"""
    args: list[str] = []
    doc = ""
    try:
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
                doc = ast.get_docstring(node) or ""
                for arg in node.args.args:
                    if arg.arg == "page":
                        continue
                    ann = ast.unparse(arg.annotation) if arg.annotation is not None else "Any"
                    args.append(f"{arg.arg}: {ann}")
                break
    except SyntaxError:
        pass
    doc_summary = doc.strip().splitlines()[0] if doc.strip() else ""
    sig = (
        f"async def {skill_name}(page, {', '.join(args)})"
        if args
        else f"async def {skill_name}(page)"
    )
    return {
        "signature": sig,
        "args": args,
        "doc_summary": doc_summary,
        "docstring": doc,
    }


def load_explore_run(run_name: str) -> dict[str, Any] | None:
    """加载指定探索目录的完整详情（技能库、三态版本库、逐轮演化 Diff、站点图谱、负向台账、统计指标）。"""
    run_dir = (LOGS_DIR / run_name).resolve()
    try:
        run_dir.relative_to(LOGS_DIR.resolve())
    except Exception:
        return None
    if not run_dir.is_dir():
        return None

    params = _read_json(run_dir / "explore_params.json", default={}) or {}
    site_map = _read_json(run_dir / "site_map.json", default=None)
    negative_ledger = _read_json(run_dir / "negative_ledger.json", default=[]) or []
    versioned_store = _read_json(run_dir / "skill_store" / "registry.json", default=None)

    iter_dirs = sorted(
        [p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("iter_")],
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1,
    )

    iterations_data: list[dict[str, Any]] = []
    prev_fn_versions: dict[str, int] = {}
    explore_total = explore_ok = test_total = test_ok = 0
    total_steps = total_tokens = lg_warn = lg_abort = 0
    rg_promoted = rg_rejected = ast_blocked = ast_self_repaired = 0
    failure_taxonomy: dict[str, int] = {}

    for it_dir in iter_dirs:
        task = _read_json(it_dir / "task.json", default={}) or {}
        succ = _read_json(it_dir / "success_check.json", default=None)
        lg = _read_json(it_dir / "loop_guard.json", default=[]) or []
        perf = _read_json(it_dir / "perfmon.json", default={}) or {}
        retrieval = _read_json(it_dir / "relevant_function_prediction.json", default={}) or {}
        kb_meta = _read_json(it_dir / "kb_post_metadata.json", default={}) or {}
        replay_gate = _read_json(it_dir / "replay_gate.json", default=[]) or []
        kb_diag = _read_json(it_dir / "kb_update_diagnostics.json", default={}) or {}
        err_text = (
            (it_dir / "error.txt").read_text(encoding="utf-8", errors="ignore").strip()
            if (it_dir / "error.txt").exists()
            else ""
        )

        for rep in replay_gate:
            if isinstance(rep, dict):
                if rep.get("passed"):
                    rg_promoted += 1
                else:
                    rg_rejected += 1
                if rep.get("static_violations"):
                    ast_blocked += 1
        if kb_diag.get("static_violations"):
            ast_blocked += 1

        # 统计合成重试阶段被 AST / 静态规则拦住并成功促成模型自修复的次数
        synth_attempts = (kb_diag.get("procedures") or {}).get("attempts", []) or []
        iter_ast_retries = sum(
            1 for a in synth_attempts if isinstance(a, dict) and a.get("violations")
        )
        if iter_ast_retries > 0 and not kb_diag.get("static_violations"):
            ast_self_repaired += iter_ast_retries

        steps = len(list(it_dir.glob("*_action.json")))
        tokens = sum(
            u.get("input_tokens", 0) + u.get("output_tokens", 0)
            for u in perf.get("token_usages", [])
        )
        duration_s = round(
            sum(e.get("duration", 0.0) for e in perf.get("timing_events", [])), 2
        )
        total_steps += steps
        total_tokens += tokens

        lg_statuses = [e.get("status") for e in lg]
        lg_warn += sum(1 for s in lg_statuses if s == "warn")
        lg_abort += sum(1 for s in lg_statuses if s == "abort")

        curr_fns: dict[str, dict[str, Any]] = kb_meta.get("functions", {})
        added_skills = [name for name in curr_fns if name not in prev_fn_versions]
        updated_skills = [
            name
            for name, meta in curr_fns.items()
            if name in prev_fn_versions and meta.get("version", 0) > prev_fn_versions[name]
        ]
        prev_fn_versions = {name: int(meta.get("version", 0)) for name, meta in curr_fns.items()}

        ttype = task.get("type", "unknown")
        if ttype == "explore":
            explore_total += 1
            if err_text:
                outcome = "error"
                failure_taxonomy["runtime_error"] = failure_taxonomy.get("runtime_error", 0) + 1
            elif succ and succ.get("success"):
                outcome = "success"
                explore_ok += 1
            else:
                outcome = "failed"
                cat = "stuck_loop" if "abort" in lg_statuses else "explore_failed"
                failure_taxonomy[cat] = failure_taxonomy.get(cat, 0) + 1
            task_title = task.get("task", "")
        elif ttype == "test":
            test_total += 1
            if err_text:
                outcome = "error"
            elif succ is None or succ.get("success"):
                outcome = "fast_pass" if succ is None else "success"
                test_ok += 1
            else:
                outcome = "failed"
            task_title = f"{task.get('function_name', '')}({json.dumps(task.get('function_args', {}), ensure_ascii=False)})"
        else:
            outcome = "unknown"
            task_title = str(task)

        retrieved_names = [f.get("name", "") for f in retrieval.get("functions", []) if isinstance(f, dict)]

        iterations_data.append(
            {
                "iter": it_dir.name,
                "trace_rel_dir": f"{run_name}/{it_dir.name}",
                "type": ttype,
                "task": task_title,
                "steps": steps,
                "tokens": tokens,
                "duration_s": duration_s,
                "outcome": outcome,
                "judge_reasoning": (succ or {}).get("step_by_step_reasoning", ""),
                "error_tail": err_text.splitlines()[-1] if err_text else "",
                "loop_guard": lg_statuses,
                "retrieved_skills": retrieved_names,
                "added_skills": added_skills,
                "updated_skills": updated_skills,
                "replay_gate": replay_gate,
                "ast_retries": iter_ast_retries,
                "total_skills_after": len(curr_fns),
            }
        )

    latest_skills: list[dict[str, Any]] = []
    latest_kb_prefix = None
    if iter_dirs:
        last_dir = iter_dirs[-1]
        latest_skills = parse_skills_from_kb(
            last_dir / "kb_post_code.py", last_dir / "kb_post_metadata.json"
        )
        latest_kb_prefix = f"logs/{run_name}/{last_dir.name}/kb_post"

    # 若存在三态版本库（skill_store/registry.json），合并三态版本历史、回放门控报告与回滚审计记录
    def _norm_state(raw: str | None) -> str:
        low = (raw or "draft").strip().lower()
        return {"verified": "Verified", "deprecated": "Deprecated", "draft": "Draft"}.get(low, "Draft")

    store_skills_map: dict[str, dict[str, Any]] = (
        (versioned_store or {}).get("skills", {}) if isinstance(versioned_store, dict) else {}
    )
    deprecated_versions_total = 0
    draft_versions_total = 0
    rollback_count = 0
    if store_skills_map:
        skill_by_name = {sk["name"]: sk for sk in latest_skills}
        for sname, rec in store_skills_map.items():
            raw_versions = rec.get("versions", []) or []
            versions = [{**v, "state": _norm_state(v.get("state"))} for v in raw_versions]
            history = rec.get("history", []) or []
            active_ver = rec.get("active_version")
            dep_cnt = sum(1 for v in versions if v["state"] == "Deprecated")
            drf_cnt = sum(1 for v in versions if v["state"] == "Draft")
            deprecated_versions_total += dep_cnt
            draft_versions_total += drf_cnt
            rollback_count += sum(1 for h in history if h.get("event") == "rollback")

            active_obj = next((v for v in versions if v.get("version") == active_ver), None)
            display_obj = active_obj or (versions[-1] if versions else None)
            derived_status = (
                "Verified"
                if active_obj is not None
                else (_norm_state(display_obj.get("state")) if display_obj else "Draft")
            )
            display_ver = display_obj.get("version", 0) if display_obj else 0

            if sname in skill_by_name:
                sk = skill_by_name[sname]
                sk["status"] = derived_status
                sk["version"] = display_ver
                sk["active_version"] = active_ver
                sk["version_count"] = len(versions)
                sk["deprecated_count"] = dep_cnt
                sk["draft_count"] = drf_cnt
                sk["versions"] = versions
                sk["history"] = history
                sk["regression_cases"] = rec.get("regression_cases", [])
                if display_obj and display_obj.get("source"):
                    sk["source"] = display_obj["source"]
            elif display_obj is not None:
                parsed = _parse_single_skill_source(sname, display_obj.get("source", ""))
                latest_skills.append(
                    {
                        "name": sname,
                        "signature": parsed["signature"],
                        "args": parsed["args"],
                        "doc_summary": parsed["doc_summary"],
                        "docstring": parsed["docstring"],
                        "source": display_obj.get("source", ""),
                        "version": display_ver,
                        "test_count": 0,
                        "status": derived_status,
                        "events": [],
                        "active_version": active_ver,
                        "version_count": len(versions),
                        "deprecated_count": dep_cnt,
                        "draft_count": drf_cnt,
                        "versions": versions,
                        "history": history,
                        "regression_cases": rec.get("regression_cases", []),
                    }
                )
        # 若历史没有 iter 级 replay_gate.json（例如手工或测试构建的 store），也可从 history 补充统计
        if rg_promoted == 0 and rg_rejected == 0:
            for rec in store_skills_map.values():
                for h in rec.get("history", []) or []:
                    if h.get("event") == "promoted":
                        rg_promoted += 1
                    elif h.get("event") == "rejected":
                        rg_rejected += 1

    utility_data = _read_json(run_dir / "utility_telemetry.json", default={}) or {}
    utility_report = _read_json(run_dir / "utility_report.json", default={}) or {}
    utility_error = None
    telemetry = None
    if utility_data:
        try:
            from skillweaver.evolution.utility import SkillUtility
            telemetry = SkillUtility(run_dir / "utility_telemetry.json", set(utility_data["allowed_train_ids"]))
        except (ValueError, KeyError, TypeError) as exc:
            utility_error = str(exc)
    for sk in latest_skills:
        passed = [v for v in sk.get("versions", []) if v.get("gate_passed")]
        sk["is_out"] = sk.get("active_version") is None and bool(passed)
        sk["can_restore"] = sk["is_out"]
        sk["restore_version"] = passed[-1]["version"] if passed else None
        batch = next((b for b in reversed(utility_data.get("pruning_batches", []))
                      if b["status"] == "applied" and b["versions"].get(sk["name"]) == sk["restore_version"]), None)
        sk["restore_batch_id"] = batch["id"] if sk["is_out"] and batch else None
        sk["restore_count"] = len(batch["versions"]) if sk["restore_batch_id"] else 1
        sk["out_reason"] = (batch["reason"].get(sk["name"], "dependency_deprecated")
                            if sk["is_out"] and batch else "")
        version = sk.get("active_version") or sk.get("restore_version") or sk["version"]
        sk["utility"] = telemetry.profile(sk["name"], version) if telemetry else None

    # 若负向台账存在更细的失败分类，优先汇总其分类统计
    if negative_ledger:
        failure_taxonomy = {}
        for item in negative_ledger:
            c = item.get("category", "unknown")
            failure_taxonomy[c] = failure_taxonomy.get(c, 0) + 1

    # 组装“本实验版本特性与实测生效证据”，便于在顶部徽章与演化时间线中直观对比
    feature_diff: list[dict[str, Any]] = []
    for feat in FEATURE_CATALOG:
        k = feat["key"]
        enabled = bool(params.get(k, False))
        if k == "enable_site_probe":
            evidence = (
                f"探测到 {len((site_map or {}).get('pages', []))} 个页面模板"
                if enabled and site_map
                else ("已启用（无图谱记录）" if enabled else "未启用")
            )
        elif k == "enable_negative_ledger":
            evidence = (
                f"已记录 {len(negative_ledger)} 条失败防重复"
                if enabled
                else "未启用"
            )
        elif k == "enable_explore_grounding":
            refused = failure_taxonomy.get("refused_missing_params", 0)
            evidence = (
                f"缺参拒答 {refused} 次" if enabled else "未启用"
            )
        elif k == "enable_loop_guard":
            evidence = (
                f"软警告 {lg_warn} 次 / 硬熔断 {lg_abort} 次"
                if enabled
                else "未启用"
            )
        elif k == "enable_hybrid_rag":
            evidence = "已启用本地混合检索路由" if enabled else "未启用（原版 LLM 全量筛选）"
        elif k == "enable_ast_quality_gate":
            evidence = (
                f"拦截促修复 {ast_self_repaired} 次 / 终态拒绝 {ast_blocked} 次"
                if enabled
                else "未启用"
            )
        elif k == "enable_replay_gate":
            evidence = (
                f"晋升 {rg_promoted} 次 / 拦截 {rg_rejected} 次 / 回滚 {rollback_count} 次"
                if enabled or store_skills_map
                else "未启用"
            )
        else:
            evidence = "已启用" if enabled else "未启用"
        feature_diff.append({**feat, "enabled": enabled, "evidence": evidence})

    return {
        "name": run_name,
        "params": params,
        "kb_prefix": latest_kb_prefix,
        "feature_diff": feature_diff,
        "has_versioned_store": bool(store_skills_map),
        "summary": {
            "explore_ok": explore_ok,
            "explore_total": explore_total,
            "explore_rate": round(explore_ok / explore_total, 4) if explore_total else 0.0,
            "test_ok": test_ok,
            "test_total": test_total,
            "total_skills": len(latest_skills),
            "verified_skills": sum(1 for s in latest_skills if s["status"] == "Verified"),
            "draft_skills": sum(1 for s in latest_skills if s["status"] == "Draft"),
            "out_skills": sum(1 for sk in latest_skills if sk["is_out"]),
            "deprecated_skills": sum(1 for s in latest_skills if s["status"] == "Deprecated"),
            "deprecated_versions": deprecated_versions_total,
            "draft_versions": draft_versions_total,
            "replay_gate_promoted": rg_promoted,
            "replay_gate_rejected": rg_rejected,
            "ast_self_repaired": ast_self_repaired,
            "ast_blocked": ast_blocked,
            "rollback_count": rollback_count,
            "total_steps": total_steps,
            "total_tokens": total_tokens,
            "loop_guard_warn": lg_warn,
            "loop_guard_abort": lg_abort,
            "failure_taxonomy": failure_taxonomy,
        },
        "skills": latest_skills,
        "iterations": iterations_data,
        "site_map": site_map,
        "negative_ledger": negative_ledger,
        "versioned_store": versioned_store,
        "utility": {"config": utility_data.get("config"),
                    "context": utility_data.get("context"),
                    "pruning_batches": utility_data.get("pruning_batches", []),
                    "dominance_errors": utility_report.get("dominance_errors", []),
                    "error": utility_error},
    }


def load_trajectory(rel_dir: str) -> dict[str, Any] | None:
    """加载单次执行目录（iter_X 或 eval_X/task_01）的逐步轨迹（截图路径 + 思考 + 代码 + 报错 + 恢复）。"""
    target_dir = (LOGS_DIR / rel_dir).resolve()
    try:
        target_dir.relative_to(LOGS_DIR.resolve())
    except Exception:
        return None
    if not target_dir.is_dir():
        return None

    task = _read_json(target_dir / "task.json", default={}) or {}
    retrieval = _read_json(target_dir / "relevant_function_prediction.json", default={}) or {}
    lg = _read_json(target_dir / "loop_guard.json", default=[]) or []
    succ = _read_json(target_dir / "success_check.json", default=None)
    fast_path = _read_json(target_dir / "fast_path.json", default=None)

    action_files = sorted(target_dir.glob("*_action.json"))
    steps = []
    for idx, af in enumerate(action_files):
        action = _read_json(af, default={}) or {}
        state_before_misc = _read_json(target_dir / f"{idx:03d}_state_misc.json", default={}) or {}
        state_after_misc = _read_json(target_dir / f"{idx+1:03d}_state_misc.json", default={}) or {}
        img_before = f"{rel_dir}/{idx:03d}_state_screenshot.png"
        img_after = f"{rel_dir}/{idx+1:03d}_state_screenshot.png"
        res = action.get("result") or {}
        steps.append(
            {
                "step": idx,
                "url_before": state_before_misc.get("url", ""),
                "url_after": state_after_misc.get("url", ""),
                "screenshot_before": img_before if (LOGS_DIR / img_before).exists() else None,
                "screenshot_after": img_after if (LOGS_DIR / img_after).exists() else None,
                "reasoning": action.get("step_by_step_reasoning", ""),
                "python_code": action.get("python_code", ""),
                "terminate_with_result": action.get("terminate_with_result", ""),
                "stdout": res.get("stdout", ""),
                "exception": res.get("exception"),
                "recovery_count": len(res.get("recovery_results") or []),
                "hotfix_events": action.get("hotfix_events") or [],
                "loop_guard_abort": action.get("loop_guard_abort"),
            }
        )

    return {
        "rel_dir": rel_dir,
        "task": task,
        "retrieved_skills": [
            f.get("name", "") for f in retrieval.get("functions", []) if isinstance(f, dict)
        ],
        "retrieval_mode": retrieval.get("retrieval_mode", "llm"),
        "retrieval_trace": retrieval.get("retrieval_trace"),
        "retrieval_reasoning": retrieval.get("reasoning", ""),
        "loop_guard": lg,
        "success_check": succ,
        "fast_path": fast_path,
        "steps": steps,
    }


def load_tasks() -> list[dict[str, Any]]:
    return _read_json(TASKS_PATH, default=[]) or []


def list_eval_runs() -> list[dict[str, Any]]:
    """扫描 logs/ 下所有含 summary.json 的评测实验，构建跨实验消融对比表。"""
    if not LOGS_DIR.exists():
        return []
    evals = []
    for d in sorted(LOGS_DIR.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        summary = _read_json(d / "summary.json", default=None)
        if not isinstance(summary, dict) or "details" not in summary:
            continue
        details = summary.get("details", [])
        for item in details:
            tid = item.get("id", "")
            item["trace_rel_dir"] = f"{d.name}/{tid}" if (d / tid).is_dir() else None
        hotfix_events = _read_json(d / "hotfix_events.json", default=[]) or []
        evals.append(
            {
                "name": d.name,
                "benchmark": summary.get("benchmark", "ops_admin"),
                "split": summary.get("split", ""),
                "dataset_source": summary.get("dataset_source", ""),
                "kb_prefix": summary.get("kb_prefix"),
                "lm_name": summary.get("lm_name") or summary.get("model_path", ""),
                "adapter": summary.get("adapter", ""),
                "precision": summary.get("precision", ""),
                "execution_mode": summary.get("execution_mode", "codegen"),
                "temperature": summary.get("temperature"),
                "avg_items_opened": summary.get("avg_items_opened"),
                "policy_output_errors": int(summary.get("policy_output_errors", 0)),
                "ui_version": summary.get("ui_version", "v1"),
                "retrieval_mode": summary.get("retrieval_mode", "llm"),
                "allow_recovery": bool(summary.get("allow_recovery", False)),
                "enable_self_heal": bool(summary.get("enable_self_heal", False)),
                "enable_fast_path": bool(summary.get("enable_fast_path", False)),
                "safety_policy": summary.get("safety_policy", "audit"),
                "enable_kv_cache_context": bool(summary.get("enable_kv_cache_context", False)),
                "fast_path_hit_rate": float(summary.get("fast_path_hit_rate", 0.0)),
                "safety_blocked_count": int(summary.get("safety_blocked_count", 0)),
                "cache_hit_rate": float(summary.get("cache_hit_rate", 0.0)),
                "total_cached_tokens": int(summary.get("total_cached_tokens", 0)),
                "avg_reward": summary.get("avg_reward"),
                "avg_r_type": summary.get("avg_r_type"),
                "avg_r_att": summary.get("avg_r_att"),
                "avg_r_opt": summary.get("avg_r_opt"),
                "avg_r_price": summary.get("avg_r_price"),
                "success_rate": summary.get("success_rate", 0.0),
                "avg_steps": summary.get("avg_steps", 0.0),
                "avg_time_s": summary.get("avg_time_s", 0.0),
                "avg_tokens": summary.get("avg_tokens", 0.0),
                "total_recoveries": int(summary.get("total_recoveries", 0)),
                "total_hotfixes": int(summary.get("total_hotfixes", 0)),
                "healed_skills": summary.get("healed_skills", []),
                "hotfix_events": hotfix_events,
                "details": details,
            }
        )
    return evals


# ==============================================================================
# RL 训练与协同进化日志解析（logs/rl_* & deployment_reports/*）
# ==============================================================================
def _is_safe_single_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and ".." not in name and not name.startswith(".")


def _resolve_rl_run_dir(run_name: str) -> tuple[str, Path] | None:
    if not _is_safe_single_name(run_name):
        return None
    for source, base in (("logs", LOGS_DIR), ("deployment_reports", RL_REPORTS_DIR)):
        if not base.exists():
            continue
        candidate = base / run_name
        try:
            if candidate.is_symlink() or candidate.resolve().parent != base.resolve():
                continue
        except Exception:
            continue
        if candidate.is_dir() and (
            (candidate / "run_config.json").exists()
            or any(candidate.glob("round_*/metrics.json"))
        ):
            return source, candidate
    return None


def _iter_rl_run_dirs() -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for source, base in (("logs", LOGS_DIR), ("deployment_reports", RL_REPORTS_DIR)):
        if not base.exists():
            continue
        for d in sorted(base.iterdir(), key=lambda p: p.name):
            if not d.is_dir() or d.is_symlink() or d.name.startswith("."):
                continue
            if (d / "run_config.json").exists() or any(d.glob("round_*/metrics.json")):
                found.append((source, d))
    return found


def _collect_round_metrics(run_dir: Path) -> list[dict[str, Any]]:
    rounds: list[dict[str, Any]] = []
    outer = (run_dir / 'curriculum_bandit.json').exists()
    feedback = {int(r['round']): r for r in (_read_json(run_dir / 'feedback_rounds.json', default=[]) or [])}
    for rd in sorted(run_dir.glob("round_*"), key=lambda p: p.name):
        if not rd.is_dir():
            continue
        m = _read_json(rd / "metrics.json", default=None)
        if not isinstance(m, dict):
            continue
        updates = m.get("updates") or []
        last_upd = updates[-1] if updates and isinstance(updates[-1], dict) else {}
        groups = int(m['groups']) if m.get('groups') is not None else None
        inf_groups = int(m['informative_groups']) if m.get('informative_groups') is not None else None
        row = feedback.get(int(m.get('round') or 0), {})
        skipped = outer and bool(row.get('short_circuited') or m.get('evaluation_status') == 'skipped_no_change')
        reward = m.get('mean_reward')
        if outer and row:
            reward = None if skipped else row.get('after_mean_reward') if row.get('accepted') else row.get('before_mean_reward')
        exclusion = ('no_skill_change' if skipped or row.get('kb_changed') is False else
                     'not_committed' if outer and row.get('accepted') is not True else
                     'missing_reward' if reward is None else None)
        rounds.append(
            {
                "round": int(m.get("round") or 0),
                "round_dir": rd.name,
                "trajectories": 0 if skipped else int(m.get("trajectories") or 0),
                "mean_reward": float(reward) if reward is not None else None,
                "evaluation_status": 'skipped_no_change' if skipped else m.get('evaluation_status', 'evaluated'),
                "informative_groups": None if outer else inf_groups,
                "groups": None if outer else groups,
                "informative_rate": round(inf_groups / groups, 4) if not outer and groups and groups > 0 and inf_groups is not None else None,
                "chart_exclusion_reason": exclusion,
                "optimizer_steps": int(m.get("optimizer_steps") or len(updates)),
                "loss": float(last_upd.get("loss") or 0.0),
                "kl": None if outer else float(last_upd.get("kl") or 0.0),
                "grad_norm": None if outer else float(last_upd.get("grad_norm") or 0.0),
                "action_tokens": sum(int(u.get("action_tokens") or 0) for u in updates if isinstance(u, dict)),
                "elapsed_seconds": round(float(m.get("elapsed_seconds") or 0.0), 2),
                "peak_allocated_gib": round(float(m.get("peak_allocated_gib") or 0.0), 2),
                "peak_reserved_gib": round(float(m.get("peak_reserved_gib") or 0.0), 2),
                "has_rollouts": (rd / "rollouts.json").exists(),
            }
        )
    rounds.sort(key=lambda r: r["round"])
    return rounds


def _find_matching_rl_evals(run_name: str, kb_sha256: str = "", run_config=None) -> list[dict[str, Any]]:
    """收集相关的冻结评测（Base + 各轮 Adapter Checkpoint，含同 run 下 final_evaluation），严格校验 provenance。"""
    if not LOGS_DIR.exists():
        return []
    matched: list[dict[str, Any]] = []
    candidates: list[tuple[str, Path]] = []
    for d in sorted(LOGS_DIR.iterdir(), key=lambda p: p.name):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if (d / "summary.json").exists():
            candidates.append((d.name, d / "summary.json"))
        if d.name == run_name and (d / "final_evaluation").is_dir():
            for sub in sorted((d / "final_evaluation").iterdir(), key=lambda p: p.name):
                if sub.is_dir() and (sub / "summary.json").exists():
                    candidates.append((f"{run_name}/final_evaluation/{sub.name}", sub / "summary.json"))

    for entry_name, sum_path in candidates:
        s = _read_json(sum_path, default=None)
        if not isinstance(s, dict) or "details" not in s:
            continue
        adapter = str(s.get("adapter") or "")
        cfg = run_config or {}
        # Historical results remain available in the experiment table, but cannot
        # be silently merged into a v2 training curve without exact provenance.
        if (not cfg.get("run_id") or not cfg.get("evaluation_contract")
            or s.get("source_run_id") != cfg["run_id"]
            or s.get("evaluation_contract") != cfg["evaluation_contract"]):
            continue
        details = s.get("details") or []
        n = max(1, len(details))
        early_quits = sum(
            1
            for row in details
            if not row.get("purchased_asin") and int(row.get("items_opened") or 0) <= 1 and not row.get("error_type")
        )
        # 提取轮次标签（Base=0, round_004=4）
        round_num = 0
        if "round_" in adapter:
            try:
                part = adapter.split("round_", 1)[1].split("/", 1)[0]
                round_num = int(part)
            except Exception:
                round_num = 0
        matched.append(
            {
                "name": entry_name,
                "label": f"GRPO R{round_num}" if round_num > 0 else ("Adapter" if adapter else "Base 7B"),
                "round": round_num,
                "adapter": adapter,
                "split": s.get("split", "test"),
                "num_tasks": int(s.get("num_tasks") or len(details)),
                "avg_reward": float(s.get("avg_reward") or 0.0),
                "success_rate": float(s.get("success_rate") or 0.0),
                "bought_count": int(s.get("bought_count") or sum(1 for r in details if r.get("purchased_asin"))),
                "avg_r_type": float(s.get("avg_r_type") or 0.0),
                "avg_r_att": float(s.get("avg_r_att") or 0.0),
                "avg_r_opt": float(s.get("avg_r_opt") or 0.0),
                "avg_r_price": float(s.get("avg_r_price") or 0.0),
                "avg_steps": float(s.get("avg_steps") or 0.0),
                "avg_time_s": float(s.get("avg_time_s") or 0.0),
                "avg_items_opened": float(s.get("avg_items_opened") or 0.0),
                "early_quit_rate": round(early_quits / n, 4),
                "total_validation_failures": int(s.get("total_validation_failures") or 0),
                "policy_output_errors": int(s.get("policy_output_errors") or 0),
            }
        )
    matched.sort(key=lambda x: (x["round"], x["name"]))
    return matched


def _pipeline_labels(base):
    labels = {}
    for cfg in sorted(base.glob("rl_*/pipeline_config.json")):
        if cfg.parent.is_symlink():
            continue
        identity = (_read_json(cfg, default={}) or {}).get("identity") or {}
        outer = Path(identity.get("outer_run") or "").name
        if outer:
            labels[outer] = cfg.parent.name + " · 外层探索"
            labels[cfg.parent.name + "_grpo"] = cfg.parent.name + " · 内层训练"
    return labels


def list_rl_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    labels = {}
    for source, d in _iter_rl_run_dirs():
        if source not in labels:
            labels[source] = _pipeline_labels(d.parent)
        cfg = _read_json(d / "run_config.json", default={}) or {}
        rounds = _collect_round_metrics(d)
        latest = rounds[-1] if rounds else {}
        inner_cfg = cfg.get("config") or {}
        progress = _read_json(d / "progress.json", default={}) or _read_json(d / "status.json", default={}) or {}
        mtime = max((f.stat().st_mtime for f in (d/"status.json", d/"progress.json", d/"feedback_rounds.json", d/"run_config.json") if f.exists()), default=d.stat().st_mtime)
        for rd in d.glob("round_*/metrics.json"):
            try:
                mtime = max(mtime, rd.stat().st_mtime)
            except OSError:
                pass
        runs.append(
            {
                "name": d.name,
                "pipeline_label": labels[source].get(d.name),
                "phase": progress.get("phase"),
                "active_round": progress.get("round"),
                "source": source,
                "model": inner_cfg.get("model") or "Qwen/Qwen2.5-Coder-7B-Instruct",
                "protocol": cfg.get("protocol", "multi_turn_grpo"),
                "smoke": bool(cfg.get("smoke", False)),
                "rounds_completed": len(rounds),
                "total_rounds": int((cfg.get("schedule") or {}).get("total_rounds") or len((cfg.get("schedule") or {}).get("rounds") or []) or inner_cfg.get("inner_rounds") or len(rounds)),
                "latest_mean_reward": latest.get("mean_reward"),
                "latest_informative_rate": latest.get("informative_rate"),
                "latest_kl": latest.get("kl"),
                "peak_allocated_gib": max((r["peak_allocated_gib"] for r in rounds), default=0.0),
                "kb_sha256": cfg.get("kb_sha256", ""),
                "manifest_sha256": cfg.get("manifest_sha256", ""),
                "split_counts": inner_cfg.get("split_targets") or {},
                "has_curriculum_bandit": (d / "curriculum_bandit.json").exists(),
                "_sort_mtime": mtime,
            }
        )
    # 优先展示非 smoke 正式实验；同类按最新更新时间倒序，避免默认选中旧的失败 smoke 实验
    runs.sort(key=lambda r: (0 if not r["smoke"] else 1, -r["_sort_mtime"], r["name"]))
    for r in runs:
        r.pop("_sort_mtime", None)
    return runs


def _outer_functions(prefix: Path) -> dict[str, tuple[str, str]] | None:
    path = Path(str(prefix) + "_code.py")
    try:
        code = path.read_text(encoding="utf-8")
        tree = ast.parse(code)
    except (OSError, SyntaxError):
        return None
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            source = ast.get_source_segment(code, node) or ""
            if ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:]
            result[node.name] = (source, ast.dump(node, include_attributes=False))
    return result


def _outer_skill_diff(before: Path, after: Path) -> dict[str, Any]:
    old, new = _outer_functions(before), _outer_functions(after)
    if old is None or new is None:
        return {"available": False, "items": []}
    items = []
    for name in sorted(old.keys() | new.keys()):
        a, b = old.get(name), new.get(name)
        if a == b:
            continue
        kind = "added" if a is None else "removed" if b is None else "documentation" if a[1] == b[1] else "implementation"
        diff = "\n".join(difflib.unified_diff(
            (a[0] if a else "").splitlines(), (b[0] if b else "").splitlines(),
            fromfile=name + " before", tofile=name + " after", n=3))
        items.append({"name": name, "kind": kind, "diff": diff})
    return {"available": True, "items": items}


def _outer_change_history(directory: Path, feedback: list, progress: dict) -> tuple[list, dict | None]:
    baseline = directory / "kb_initial" / "kb_post"
    history = []
    for row in feedback:
        rd = directory / f"round_{int(row['round']):03d}"
        snapshots = sorted((rd / "sandbox_explore").glob("iter_*/kb_post_code.py"),
                           key=lambda p: int(p.parent.name.split('_')[-1]))
        candidate = Path(str(snapshots[-1])[:-8]) if snapshots else rd / "kb_committed" / "kb_post"
        changes = _outer_skill_diff(baseline, candidate)
        results = [_read_json(p, default=None) for p in (rd / "eval_after").glob("*/eval_result.json")]
        if results and len(results) == len(row.get("feedback_task_ids") or []) and all(
                isinstance(r, dict) and isinstance(r.get("tool_usage"), dict) for r in results):
            for item in changes["items"]:
                item["calls"] = sum(r["tool_usage"].get(item["name"], 0) for r in results)
        history.append({**row, "skill_changes": changes})
        if row.get("accepted"):
            baseline = rd / "kb_committed" / "kb_post"
    pending = None
    round_id = progress.get("round")
    if round_id and round_id not in {r["round"] for r in feedback}:
        snapshots = sorted((directory / f"round_{int(round_id):03d}" / "sandbox_explore").glob("iter_*/kb_post_code.py"),
                           key=lambda p: int(p.parent.name.split('_')[-1]))
        if snapshots:
            pending = {"round": round_id, "skill_changes": _outer_skill_diff(baseline, Path(str(snapshots[-1])[:-8]))}
    return history, pending


def load_rl_run(run_name: str) -> dict[str, Any] | None:
    resolved = _resolve_rl_run_dir(run_name)
    if resolved is None:
        return None
    source, d = resolved
    cfg = _read_json(d / "run_config.json", default={}) or {}
    rounds = _collect_round_metrics(d)
    kb_sha = str(cfg.get("kb_sha256") or "")
    eval_checkpoints = _find_matching_rl_evals(run_name, kb_sha256=kb_sha, run_config=cfg)
    curriculum_bandit = _read_json(d / "curriculum_bandit.json", default=None)
    feedback_rounds = _read_json(d / "feedback_rounds.json", default=None)
    progress = _read_json(d / "progress.json", default={}) or {}
    feedback_rounds, pending = _outer_change_history(d, feedback_rounds or [], progress)
    errors = list(d.glob("round_*/sandbox_explore/iter_*/error.txt"))
    return {
        "name": d.name,
        "source": source,
        "run_config": cfg,
        "rounds": rounds,
        "chart_rounds": [r for r in rounds if r['chart_exclusion_reason'] is None],
        "eval_checkpoints": eval_checkpoints,
        "curriculum_bandit": curriculum_bandit,
        "feedback_rounds": feedback_rounds,
        "pending_skill_changes": pending,
        "progress": progress,
        "exploration_error_count": len(errors),
        "local_log_updated_at": max((f.stat().st_mtime for f in
            [d / 'progress.json', d / 'feedback_rounds.json'] if f.exists()), default=d.stat().st_mtime),
    }


def load_rl_round_groups(run_name: str, round_id: int) -> dict[str, Any] | None:
    resolved = _resolve_rl_run_dir(run_name)
    if resolved is None:
        return None
    source, d = resolved
    rd = d / f"round_{round_id:03d}"
    rollouts = _read_json(rd / "rollouts.json", default=None)
    if not isinstance(rollouts, list):
        return None
    groups_map: dict[str, list[dict[str, Any]]] = {}
    sample_counter: dict[str, int] = {}
    for item in rollouts:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("task_id") or "")
        s_idx = sample_counter.get(tid, 0)
        sample_counter[tid] = s_idx + 1
        steps_list = item.get("steps") or []
        action_tokens = sum(len(st.get("completion_ids") or []) for st in steps_list if isinstance(st, dict))
        groups_map.setdefault(tid, []).append(
            {
                "task_id": tid,
                "sample": s_idx,
                "reward": float(item.get("reward") or 0.0),
                "advantage": float(item.get("advantage") or 0.0),
                "decision_steps": int(item.get("decision_steps") or len(steps_list)),
                "action_tokens": action_tokens,
                "invalid_action": item.get("invalid_action"),
                "reward_breakdown": item.get("reward_breakdown") or {},
            }
        )
    groups = []
    for tid, samples in groups_map.items():
        rewards = [s["reward"] for s in samples]
        groups.append(
            {
                "task_id": tid,
                "informative": len(set(rewards)) > 1,
                "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
                "max_reward": max(rewards, default=0.0),
                "min_reward": min(rewards, default=0.0),
                "samples": samples,
            }
        )
    return {"run_name": run_name, "source": source, "round": round_id, "groups": groups}


def load_rl_rollout_detail(
    run_name: str, round_id: int, task_id: str, sample: int
) -> dict[str, Any] | None:
    resolved = _resolve_rl_run_dir(run_name)
    if resolved is None or not _is_safe_single_name(task_id):
        return None
    source, d = resolved
    rd = d / f"round_{round_id:03d}"
    rollouts = _read_json(rd / "rollouts.json", default=None)
    if not isinstance(rollouts, list):
        return None

    matched_item = None
    seen = 0
    for item in rollouts:
        if isinstance(item, dict) and item.get("task_id") == task_id:
            if seen == sample:
                matched_item = item
                break
            seen += 1
    if matched_item is None:
        return None

    turns = []
    for idx, st in enumerate(matched_item.get("steps") or []):
        if not isinstance(st, dict):
            continue
        turns.append(
            {
                "step": idx,
                "raw_output": st.get("raw_output") or "",
                "prompt_tokens": len(st.get("prompt_ids") or []),
                "action_tokens": len(st.get("completion_ids") or []),
                "truncated": bool(st.get("truncated", False)),
            }
        )

    # 若本地已同步对应浏览器轨迹截图/动作，附带回来供可视化
    traj_rel = f"{'deployment_reports/' if source == 'deployment_reports' else ''}{run_name}/round_{round_id:03d}/{task_id}_{sample}"
    traj_dir = rd / f"{task_id}_{sample}"
    attempt = matched_item.get("attempt")
    if type(attempt) is int and 0 <= attempt <= 100:
        traj_dir = traj_dir / f"attempt_{attempt}"
        traj_rel += f"/attempt_{attempt}"
    browser_steps = []
    if traj_dir.is_dir():
        idx = 0
        while (traj_dir / f"{idx:03d}_action.json").exists():
            act = _read_json(traj_dir / f"{idx:03d}_action.json", default={}) or {}
            img_after = traj_dir / f"{idx + 1:03d}_state_screenshot.png"
            browser_steps.append(
                {
                    "step": idx,
                    "python_code": act.get("python_code") or "",
                    "tool_calls": act.get("tool_calls") or [],
                    "output": (act.get("result") or {}).get("output"),
                    "exception": (act.get("result") or {}).get("exception"),
                    "screenshot_after": f"{traj_rel}/{img_after.name}" if img_after.exists() else None,
                }
            )
            idx += 1

    return {
        "run_name": run_name,
        "round": round_id,
        "task_id": task_id,
        "sample": sample,
        "reward": float(matched_item.get("reward") or 0.0),
        "advantage": float(matched_item.get("advantage") or 0.0),
        "invalid_action": matched_item.get("invalid_action"),
        "reward_breakdown": matched_item.get("reward_breakdown") or {},
        "turns": turns,
        "browser_steps": browser_steps,
    }
