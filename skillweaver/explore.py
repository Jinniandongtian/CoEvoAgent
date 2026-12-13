"""
Generating trajectories with an exploration loop. This is a revision of the prior exploration loop that I proposed several weeks ago.

【文件导读 - 外层“探索 → 演练 → 进化”总控循环】
这个文件是 SkillWeaver 自进化的最外层大脑。它会反复执行 N 轮迭代（iteration），每一轮做 4 件事：
  1. 观察当前网页状态（screenshot + A11y树）
  2. 决定本轮任务类型：
     - 探索新技能（explore）：让 LLM 看页面，自己想一个“值得封装成 API 的任务”
     - 测试旧技能（test）：从技能库里挑一个还没测过的函数，生成测试参数去跑一遍
  3. 调用 attempt_task() 让 Agent 去真正操作浏览器完成这个任务
  4. 结算与进化：如果任务成功，就调用 knowledge_base.update() 把操作轨迹蒸馏成 Python 函数存进技能库。

建议阅读顺序：先看 _run_explore_iteration()（核心单轮逻辑） -> 再看 _choose_explore_task() / _choose_test_task() -> 最后看 explore()（多 worker 并发调度）。
"""

from skillweaver.util.job_progress import JobProgress
from skillweaver.retrieval.hybrid_router import SemanticModelUnavailableError, preflight_semantic_model
import ast
import copy
from skillweaver.evolution.utility import SkillUtility, SkillTrace, UtilityConfig, active_trace
from skillweaver.exploration.utility_validation import run_utility_validation
from skillweaver.knowledge_base.skill_card import topological_sort_skills, extract_skill_dependencies, infer_skill_layer
import asyncio
import json
import os
import random
import traceback
from pathlib import Path
from typing import Annotated, Any, Optional
from urllib.parse import urlparse

import dotenv

dotenv.load_dotenv(override=True)
import nest_asyncio
import numpy as np
import typer
from aioconsole import aprint
from playwright.async_api import async_playwright

from skillweaver.agent import codegen_trajectory_to_string
from skillweaver.attempt_task import _is_function_called_in_act_function, attempt_task
from skillweaver.containerization.containers import containers
from skillweaver.environment import Browser, State, make_browsers
from skillweaver.environment.patches import apply_patches
from skillweaver.evaluation.webarena_login import login_subprocess
from skillweaver.evolution import (
    NoveltyGate,
    ReplayCase,
    ReplayGate,
    VersionedSkillStore,
)
from skillweaver.evolution.replay_gate import make_playwright_replay_executor
from skillweaver.exploration import (
    CurriculumTaskSpec,
    NegativeLedger,
    WebShopTrainCurriculum,
    classify_explore_failure,
    probe_site_capabilities,
)
from skillweaver.knowledge_base.check_success import check_success_simple
from skillweaver.knowledge_base.generate_schema import (
    coerce_arguments_to_function_ast,
    generate_schema,
)
from skillweaver.knowledge_base.knowledge_base import (
    Function,
    KnowledgeBase,
    load_knowledge_base,
)
from skillweaver.lm import LM, MalformedModelJSON
from skillweaver.templates import generate_practice_args, propose_skill_templ
from skillweaver.util import J
from skillweaver.util.perfmon import monitor


async def _drain_exploration_batch(coroutines):
    tasks = [asyncio.create_task(item) for item in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _extract_named_async_function(code: str, skill_name: str) -> str | None:
    """从 LLM 返回的代码文本中剥离 Markdown 围栏并精准提取指定名称的 `async def` 源码。"""
    cleaned = (code or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    if not cleaned:
        return None
    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        return None
    lines = cleaned.splitlines()
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == skill_name:
            return "\n".join(lines[(node.lineno or 1) - 1 : (node.end_lineno or len(lines))])
    return None


async def repair_failed_skill_draft(
    api_synthesis_lm: LM,
    skill_name: str,
    failed_source: str,
    report: Any,
    previous_verified_source: str | None = None,
    site_probe_summary: str = "",
) -> tuple[str | None, str]:
    """当候选技能在 ReplayGate 动态回放或历史回归中失败时，执行一次定向反思修复（Reflexion Repair）。

    返回 `(repaired_source_or_None, analysis)`。
    """
    rep_dict = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    failed_cases_lines: list[str] = []
    for cr in rep_dict.get("case_results") or []:
        if not cr.get("passed"):
            tag = "[HISTORICAL REGRESSION]" if cr.get("is_regression") else "[NEW REPLAY CASE]"
            failed_cases_lines.append(
                f"- {tag} `{cr.get('case_name')}` with args={json.dumps(cr.get('args', {}), ensure_ascii=False)}\n"
                f"  exception={cr.get('exception')}\n"
                f"  recovery_count={cr.get('recovery_count', 0)}\n"
                f"  return_preview={cr.get('return_preview')}\n"
                f"  post_check={cr.get('post_check_msg') or ''}"
            )
    static_viols = rep_dict.get("static_violations") or []
    failure_block = (
        "\n".join(failed_cases_lines)
        if failed_cases_lines
        else f"Static/Gate failure: {rep_dict.get('reason', '')} | violations={static_viols}"
    )

    prev_block = (
        "\n\n=== PREVIOUS VERIFIED VERSION (MUST REMAIN BACKWARD-COMPATIBLE WITH ITS CALLERS) ===\n"
        + previous_verified_source.strip()
        if previous_verified_source and previous_verified_source.strip()
        else ""
    )
    probe_block = (
        "\n\n=== SITE PROBE REFERENCE ===\n" + site_probe_summary.strip()[:1200]
        if site_probe_summary.strip()
        else ""
    )

    prompt = (
        f"You are repairing a Playwright browser skill `{skill_name}` that FAILED ReplayGate dynamic verification.\n\n"
        f"=== FAILED CANDIDATE SOURCE ===\n{failed_source.strip()}\n\n"
        f"=== REPLAY GATE FAILURE DIAGNOSTICS ===\n"
        f"Summary: {rep_dict.get('reason', '')}\n"
        f"{failure_block}"
        f"{prev_block}"
        f"{probe_block}\n\n"
        "=== STRICT REPAIR RULES ===\n"
        f"1. Keep the exact function name `async def {skill_name}(page, ...)`.\n"
        "2. Fix the exact root cause shown in the failed replay/regression case(s).\n"
        "3. If a HISTORICAL REGRESSION case failed (e.g. missing default for a newly added parameter, changed return shape, or broken old workflow), restore backward compatibility (e.g. give new parameters sensible default values such as `category: str = ''` or untyped `category=None`; only `str`, `int`, `float`, `bool`, `list[...]` annotations are permitted, NEVER `str | None`) while still supporting the new case.\n"
        "4. Every parameter must be used, return an explicit non-empty receipt (never None or {'success': False} on normal execution), avoid broad `except Exception`, and use Accessibility Tree locators (`get_by_role`, `get_by_label`, `get_by_text`) rather than `.locator()`.\n"
        "5. Return ONLY a JSON object with `analysis` (root cause + fix summary) and `fixed_code` (the complete corrected `async def` function)."
    )

    resp = await api_synthesis_lm(
        [
            {"role": "system", "content": "You are an expert Python & Playwright skill debugger."},
            {"role": "user", "content": prompt},
        ],
        json_schema=J.struct(analysis=J.string(), fixed_code=J.string()),
        key="replay_gate_reflexion_repair",
    )
    if not isinstance(resp, dict):
        return None, ""
    analysis = str(resp.get("analysis") or "").strip()
    fixed_raw = str(resp.get("fixed_code") or "")
    extracted = _extract_named_async_function(fixed_raw, skill_name)
    if not extracted or extracted.strip() == failed_source.strip():
        return None, analysis
    return extracted, analysis


async def evaluate_skill_with_reflexion_repair(
    gate: ReplayGate,
    versioned_store: VersionedSkillStore,
    skill_name: str,
    initial_source: str,
    replay_args: dict,
    executor: Any,
    api_synthesis_lm: LM,
    iteration: int,
    max_repairs: int = 1,
    site_probe_summary: str = "",
    replay_setup_code: str = "",
    novelty_cases: list[dict] | None = None,
    novelty_baseline_code: str | None = None,
) -> tuple[Any, str, list[dict]]:
    """对候选技能执行 ReplayGate；若动态回放/历史回归失败，最多执行 `max_repairs` 轮定向反思修复。

    若全部修复均失败，原有 Verified 版本（v1）在 VersionedSkillStore 中保持活跃不受污染。
    返回 `(final_report, final_source, all_gate_report_dicts)`。
    """
    reports_log: list[dict] = []
    prev_verified = versioned_store.get_active_verified(skill_name)
    prev_verified_src = prev_verified.source if prev_verified is not None else None

    curr_source = initial_source
    sv = versioned_store.submit_draft(
        skill_name, curr_source, reference=f"iter_{iteration}"
    )
    report = await gate.evaluate_and_apply(
        store=versioned_store,
        skill_name=skill_name,
        draft_version=sv.version,
        cases=[ReplayCase(name=f"iter_{iteration}_replay", args=replay_args, setup_code=replay_setup_code)],
        executor=executor,
        context_code=versioned_store.export_code(include_drafts=False),
        reference=f"iter_{iteration}:replay_gate",
        novelty_cases=novelty_cases,
        novelty_baseline_code=novelty_baseline_code,
    )
    rep_dict = report.to_dict()
    rep_dict["repair_attempt"] = 0
    reports_log.append(rep_dict)

    repair_attempt = 0
    while not report.passed and repair_attempt < max_repairs:
        repair_attempt += 1
        await aprint(
            f"🔧 ReplayGate failed for {skill_name} v{sv.version} ({report.reason}); "
            f"running Reflexion Repair #{repair_attempt}/{max_repairs}..."
        )
        repaired_src, analysis = await repair_failed_skill_draft(
            api_synthesis_lm=api_synthesis_lm,
            skill_name=skill_name,
            failed_source=curr_source,
            report=report,
            previous_verified_source=prev_verified_src,
            site_probe_summary=site_probe_summary,
        )
        if not repaired_src:
            await aprint(
                f"⚠️ Reflexion Repair #{repair_attempt} produced no valid patch for {skill_name}; keeping fallback."
            )
            break

        curr_source = repaired_src
        # 若修复后函数签名变更，重新按新 AST 强制对齐入参类型
        try:
            rep_tree = ast.parse(curr_source)
            rep_node = next(
                (n for n in rep_tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == skill_name),
                None,
            )
            coerced_args = (
                coerce_arguments_to_function_ast(rep_node, replay_args)
                if rep_node is not None
                else replay_args
            )
        except Exception:
            coerced_args = replay_args

        sv = versioned_store.submit_draft(
            skill_name,
            curr_source,
            reference=f"iter_{iteration}:reflexion_repair_{repair_attempt}",
        )
        report = await gate.evaluate_and_apply(
            store=versioned_store,
            skill_name=skill_name,
            draft_version=sv.version,
            cases=[ReplayCase(name=f"iter_{iteration}_replay_repair_{repair_attempt}", args=coerced_args, setup_code=replay_setup_code)],
            executor=executor,
            context_code=versioned_store.export_code(include_drafts=False),
            reference=f"iter_{iteration}:replay_gate_repair_{repair_attempt}",
            novelty_cases=novelty_cases,
            novelty_baseline_code=novelty_baseline_code,
        )
        rep_dict = report.to_dict()
        rep_dict["repair_attempt"] = repair_attempt
        rep_dict["repair_analysis"] = analysis
        reports_log.append(rep_dict)

    return report, curr_source, reports_log


def _extract_trajectory_hint(actions: list[dict], max_chars: int = 1400) -> str:
    """从刚刚跑通的探索轨迹中提取动作代码摘要，为 ReplayGate 参数生成提供真实实体与枚举锚点。"""
    snippets: list[str] = []
    for idx, act in enumerate(actions):
        code = (act.get("python_code") or "").strip()
        if code:
            snippets.append(f"[Step {idx}]\n{code}")
    joined = "\n\n".join(snippets)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


# 【辅助函数 1】为“测试模式（test）”与“ReplayGate 回放门控”生成函数的实测参数
# 注入 SiteProbe 扫描出的表单合法 <option> 枚举与刚刚跑通的探索轨迹片段，杜绝编造不存在的下拉枚举值（如 'processing'）
async def _generate_test_case_arguments(
    lm: LM,
    state: State,
    function: Function,
    site_probe_summary: str = "",
    trajectory_hint: str = "",
):
    args = function["args"].copy()
    args.pop("page", None)  # page 是浏览器对象，不需要 LLM 生成，只需要生成业务参数

    prompt_text = generate_practice_args(
        function["name"],
        function["source"],
        state.get_axtree_string(),
    )
    grounding_blocks: list[str] = []
    if site_probe_summary.strip():
        grounding_blocks.append(
            "=== SITE PROBE VALID FORM ENUMS & SAMPLE ENTITIES ===\n"
            + site_probe_summary.strip()
        )
    if trajectory_hint.strip():
        grounding_blocks.append(
            "=== RECENT SUCCESSFUL EXPLORATION ACTIONS (REAL VALUES THAT JUST WORKED) ===\n"
            + trajectory_hint.strip()
        )
    if grounding_blocks:
        prompt_text += (
            "\n\n"
            + "\n\n".join(grounding_blocks)
            + "\n\nSTRICT GROUNDING RULES FOR TEST ARGUMENTS:\n"
            "1. For any dropdown/select argument (e.g., status, category, assignee), you MUST ONLY choose one of the exact option values listed in `options=[...]` above or in the function docstring. NEVER invent enum values that do not exist in the dropdown.\n"
            "2. For existing entity identifiers (order/ticket/SKU to update), pick a real entity from the site probe or trajectory above.\n"
            "3. For creation functions requiring a unique identifier (e.g., creating a new SKU), choose a fresh unused identifier (such as incrementing the numeric suffix) to avoid duplicate-key conflicts."
        )

    return await lm(
        [
            {
                "role": "system",
                "content": (
                    "You are asked to supply grounded, valid test-case arguments for a web automation skill. "
                    "Strictly obey all observed dropdown option enums and entity formats."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt_text,
                    },
                    lm.image_url_content_piece(state.screenshot),
                ],
            },
        ],
        json_schema=J.struct(
            step_by_step_reasoning=J.string(),
            args={
                "schema": {
                    "type": "object",
                    "properties": args,
                    "required": list(args.keys()),
                    "additionalProperties": False,
                }
            },
        ),
    )


# 【辅助函数 2】在“测试模式（test）”下，挑选一个未测试过的 Skill 函数，并生成测试参数
async def _choose_test_task(
    lm: LM,
    state: State,
    knowledge_base: KnowledgeBase,
    untested: list[Function],
    site_probe_summary: str = "",
):
    # 按“交互步数 - 版本号”给每个未测函数打分（交互越复杂、修改次数越少，越优先测）
    scores = [(knowledge_base.rate_practice_utility(fn), fn) for fn in untested]
    # 用 Softmax 把分数转成概率分布，随机抽一个函数来测
    probs = np.array([score for score, _ in scores])
    probs = np.exp(probs) / np.sum(np.exp(probs))
    idx = np.random.choice(len(untested), p=probs)
    function = untested[idx]
    meta = {}
    meta["practice_utility_scores"] = {fn["name"]: score for score, fn in scores}
    args_result = await _generate_test_case_arguments(
        lm, state, function, site_probe_summary=site_probe_summary
    )
    task_ = {
        "type": "test",
        "function_name": function["name"],
        "function_args": args_result["args"],
    }
    meta["args_result"] = args_result
    meta["task"] = task_

    return (meta, task_)


# 【辅助函数 3】在“探索模式（explore）”下，让 LLM 结合当前页面、站点真实能力图谱、
# 已有技能列表以及负向失败台账，提出一个全新且真实可行的探索任务
async def _choose_explore_task(
    lm: LM,
    state: State,
    knowledge_base: KnowledgeBase,
    is_live_website: bool,
    site_probe_summary: str = "",
    negative_ledger: NegativeLedger | None = None,
    current_iteration: int | None = None,
):
    meta = {}
    # 把已有技能名字 + 首行功能摘要列出来，防止 LLM 换个说法重复提出已经学过的技能
    existing_lines = []
    for fn in knowledge_base.get_functions():
        first_doc_line = (fn.get("docstring") or "").strip().splitlines()[0] if (fn.get("docstring") or "").strip() else ""
        arg_names = ", ".join(k for k in fn.get("args", {}).keys() if k != "page")
        summary = f" - {fn['name']}({arg_names})"
        if first_doc_line:
            summary += f": {first_doc_line}"
        existing_lines.append(summary)
    procedural_knowledge = "\n".join(existing_lines)

    semantic_sections = []
    if knowledge_base.semantic_knowledge.strip():
        semantic_sections.append(knowledge_base.semantic_knowledge.strip())
    if site_probe_summary.strip():
        semantic_sections.append(site_probe_summary.strip())
    if negative_ledger is not None:
        ledger_block = negative_ledger.to_prompt_block(current_iteration=current_iteration)
        if ledger_block:
            semantic_sections.append(ledger_block)
    combined_semantic_knowledge = "\n\n".join(semantic_sections)

    response = await lm(
        [
            {
                "role": "system",
                "content": (
                    "You propose tasks that would make good 'tools' for external users of a website. "
                    "Ground every proposed skill strictly in pages, tables, and forms that actually exist on the site, "
                    "and never repeat skills that already exist or tasks that previously failed."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": propose_skill_templ(
                            procedural_knowledge=procedural_knowledge,
                            semantic_knowledge=combined_semantic_knowledge,
                            ax_tree=state.get_axtree_string(),
                            is_live_website=is_live_website,
                        ),
                    },
                    lm.image_url_content_piece(state.screenshot),
                ],
            },
        ],
        json_schema=J.cot_schema("proposed_skill"),
    )

    reasoning = ""
    proposed_skill = ""
    if isinstance(response, dict):
        reasoning = str(
            response.get("step_by_step_reasoning") or response.get("reasoning") or ""
        )
        proposed_skill = str(
            response.get("proposed_skill") or response.get("task") or ""
        ).strip()
    if not proposed_skill:
        proposed_skill = (
            "Search the website for a product, inspect its details page, and return the structured summary."
        )

    await aprint("Task proposal:\n\n" + (proposed_skill or reasoning))

    # Propose a new task.
    task_ = {"type": "explore", "task": proposed_skill}
    meta["task"] = task_
    meta["reasoning"] = reasoning

    return (meta, task_)


# 【注意！原版核心漏洞之一】判断一个“测试任务”是否一次无报错跑通
# 漏洞点：它只检查了“最后一步代码里有没有调用该函数”以及“有没有抛 Python 异常/触发恢复”，
# 完全没有检查网页/数据库的业务终态是否真的生效！（例如点了错误按钮但没报错，也会被判成功）
def _successfully_executes_function_without_errors(task, last_action):
    if task["type"] != "test":
        return False
    if "python_code" not in last_action or "result" not in last_action:
        return False
    last_has_call_to_test_function = _is_function_called_in_act_function(
        last_action["python_code"], task["function_name"]
    )
    last_has_exception = last_action["result"]["exception"] is not None
    last_has_recovery_attempts = (
        # Has a recovery, this should be put into the knowledge base.
        last_action["result"]["recovery_results"] is not None
        and len(last_action["result"]["recovery_results"]) > 0
    )
    return last_has_call_to_test_function and not (
        last_has_exception or last_has_recovery_attempts
    )


def _should_perform_test(explore_schedule: str, iter_number: int):
    """决定当前这一轮迭代应该"测试已有技能"还是"探索新技能"。

    自进化循环里每轮只有两种工作模式：
      - 探索(explore)：让 Agent 自由操作网站，提出并合成新的技能函数；
      - 测试(test)：从知识库中挑一个尚未验证的技能函数，实际跑一遍看是否可用。

    explore_schedule 支持两种写法：
      1. "test_probability:X"（如 "test_probability:0.5"）
         每轮以概率 X 独立随机决定是否测试，其余轮次用于探索。
      2. "explore:X,test:Y"（如 "explore:3,test:1"）
         按固定周期交替：每个周期共 X+Y 轮，前 X 轮探索，后 Y 轮测试。
         例如 explore:3,test:1 时，第 0/1/2 轮探索，第 3 轮测试，第 4 轮重新开始探索。

    Args:
        explore_schedule: 调度配置字符串，格式见上。
        iter_number: 当前迭代轮次（从 0 开始）。

    Returns:
        True 表示本轮执行测试，False 表示本轮执行探索。
    """
    if explore_schedule.startswith("test_probability:"):
        test_chance = float(explore_schedule.split(":")[1])
        do_test = random.random() < test_chance
    else:
        explore_tag, test_tag = explore_schedule.split(",")
        explore_for_n_iters = int(explore_tag.split(":")[1])
        test_for_n_iters = int(test_tag.split(":")[1])
        period = explore_for_n_iters + test_for_n_iters
        # 取模得到周期内位置，落在 [explore_for_n_iters, period) 区间即为测试轮
        do_test = iter_number % period >= explore_for_n_iters

    return do_test


# ==============================================================================
# 【核心必读函数】单轮自进化迭代：观察 -> 选题(探索/测试) -> 执行 -> 裁判 -> 更新技能库
# ==============================================================================
async def _run_explore_iteration(
    store_dir: str,
    iteration: int,
    browser: Browser,
    agent_lm: LM,
    success_check_lm: LM,
    api_synthesis_lm: LM,
    knowledge_base: KnowledgeBase,
    explore_schedule: str,
    is_live_website: bool,
    allow_recovery: bool,
    allow_retrieval_module: bool,
    return_home_every_n_iterations: int,
    base_url: str,
    site_probe_summary: str = "",
    negative_ledger: NegativeLedger | None = None,
    enable_explore_grounding: bool = False,
    enable_loop_guard: bool = False,
    retrieval_mode: str = "llm",
    versioned_store: VersionedSkillStore | None = None,
    enable_replay_gate: bool = False,
    enable_ast_quality_gate: bool = True,
    replay_gate_max_repairs: int = 1,
    enable_novelty_gate: bool = True,
    novelty_gate: NoveltyGate | None = None,
    webshop_curriculum: WebShopTrainCurriculum | None = None,
    skill_utility: SkillUtility | None = None,
    fail_on_runtime_error: bool = False,
):
    await aprint("Iteration:", iteration)

    iter_dir = f"{store_dir}/iter_{iteration}"
    os.makedirs(iter_dir)

    # 步骤 1：观察当前浏览器画面（获取页面截图 + 无障碍树 AXTree）
    state = await browser.observe()

    # 步骤 2：决定本轮是“测试已有未验证 Skill”还是“探索新 Skill”
    ### CHOOSE A TASK ###
    curriculum_spec: CurriculumTaskSpec | None = None
    curriculum_session_id: str | None = None
    async with knowledge_base.lock:
        untested_functions = knowledge_base.get_untested_functions()
        if (
            _should_perform_test(explore_schedule, iteration)
            and len(untested_functions) > 0
        ):
            meta, task = await _choose_test_task(
                agent_lm,
                state,
                knowledge_base,
                untested_functions,
                site_probe_summary=site_probe_summary,
            )
        elif webshop_curriculum is not None:
            curriculum_spec = webshop_curriculum.next_curriculum_task()
            webshop_curriculum.save_audit(store_dir)
            task = {
                "type": "explore",
                "task": curriculum_spec.prompt,
                "curriculum_stage": curriculum_spec.stage,
                "curriculum_task_id": curriculum_spec.task_id,
                "curriculum_split": curriculum_spec.split,
            }
            probe = getattr(webshop_curriculum, "student_evidence", {}).get(curriculum_spec.task_id)
            if probe is not None:
                task["student_probe"] = probe
                task["task"] += (
                    "\nFrozen Qwen attempt on this task (observations only): "
                    + json.dumps(probe) +
                    "\nDemonstrate how to avoid the student's failure. Verify the missed constraints."
                )
            meta = {
                "source": "webshop_train_curriculum",
                "stage": curriculum_spec.stage,
                "task_id": curriculum_spec.task_id,
                "split": curriculum_spec.split,
                "category": curriculum_spec.category,
                "requires_purchase": curriculum_spec.requires_purchase,
                "goal_options": curriculum_spec.goal_options,
                "price_upper": curriculum_spec.price_upper,
                "task": task,
            }
        else:
            meta, task = await _choose_explore_task(
                agent_lm,
                state,
                knowledge_base,
                is_live_website,
                site_probe_summary=site_probe_summary,
                negative_ledger=negative_ledger,
                current_iteration=iteration,
            )

    if webshop_curriculum is not None and curriculum_spec is not None:
        curriculum_session_id = await webshop_curriculum.sync_browser_session(
            browser, base_url, curriculum_spec.task_id
        )
        await aprint(
            f"🎓 [WebShopTrainCurriculum] Iter {iteration} -> {curriculum_spec.stage} "
            f"(train task_id={curriculum_spec.task_id}, options={curriculum_spec.goal_options})"
        )

    with open(iter_dir + "/choose_task_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    await aprint("Task:\n" + json.dumps(task, indent=2))

    # 步骤 3：调用 attempt_task.py 执行具体任务（最多 10 步），拿到完整状态序列 states 和动作序列 actions
    ### ATTEMPT THE TASK ###
    tracing_started = False
    kb_saved = False
    perfmon_flushed = False
    trace_token = None
    utility_trace = None
    utility_recorded = False
    actions = []
    try:
        await browser.context.tracing.start(snapshots=True, screenshots=True)
        tracing_started = True

        utility_trace = None
        trace_token = None
        attempt_kb = knowledge_base
        if skill_utility is not None and curriculum_spec is not None:
            utility_trace = SkillTrace({
                name: v.version for name in versioned_store.records
                if (v := versioned_store.get_active_verified(name)) is not None
            })
            attempt_kb = KnowledgeBase(
                knowledge_base.code, copy.deepcopy(knowledge_base.metadata),
                knowledge_base.semantic_knowledge,
            )
            trace_token = active_trace.set(utility_trace)
        token_start = len(monitor.token_usages)
        (states, actions) = await attempt_task(
            browser,
            agent_lm,
            task,
            max_steps=10,
            knowledge_base=attempt_kb,
            store_dir=iter_dir,
            allow_recovery=allow_recovery,
            enable_retrieval_module_for_exploration=allow_retrieval_module,
            enable_explore_grounding=enable_explore_grounding,
            enable_loop_guard=enable_loop_guard,
            retrieval_mode=retrieval_mode,
            terminal_url_patterns=(
                ["/done"]
                if (curriculum_spec is not None and curriculum_spec.requires_purchase)
                else None
            ),
        )  # type: ignore

        if trace_token is not None:
            active_trace.reset(trace_token)
            trace_token = None
        if utility_trace is not None:
            attempt_tokens = sum(row["input_tokens"] + row["output_tokens"]
                                 for row in monitor.token_usages[token_start:])
            skill_utility.record(
                f"explore:{iteration}", curriculum_spec.task_id, "train_explore",
                utility_trace, None, len(actions), attempt_tokens,
            )
            utility_recorded = True

        # Write trajectory as string for easy inspection.
        trajectory_string = codegen_trajectory_to_string(states, actions)

        with open(iter_dir + "/trajectory_pretty.txt", "w") as f:
            f.write(trajectory_string)

        if task["type"] == "test":
            task_string = f'Test the function {task["function_name"]} with args {json.dumps(task["function_args"], indent=2)}'
        elif task["type"] == "explore":
            task_string = task["task"]

        # 步骤 4：结算与技能库更新（核心进化环节！）
        # Apply an update to the knowledge base.
        async with knowledge_base.lock:
            # 分支 A：如果是 test 任务且无报错跑通 -> 直接给该函数的 test_count + 1（标记为已验证）
            if actions and _successfully_executes_function_without_errors(task, actions[-1]):
                knowledge_base.increment_test_count(
                    task["function_name"], "iter_" + str(iteration)
                )
            else:
                # 分支 B：探索任务（或测试任务触发了纠错/失败）-> 调 LLM 裁判看轨迹+末帧截图判断是否成功
                # 【注意！原版漏洞】：只靠 LLM 主观猜，无客观 DB/DOM 终态校验，容易把半成品技能写进库
                # Check for success.
                success_check = await check_success_simple(
                    success_check_lm,
                    task_string,
                    trajectory_string,
                    states[-1].screenshot,
                )
                # WebShop 训练集课程客观硬裁判：拦截漏选规格按钮/超预算的伪成功购买，以及 Stage 1 误点 Buy Now
                if webshop_curriculum is not None and curriculum_spec is not None:
                    if curriculum_spec.requires_purchase and curriculum_session_id:
                        hard_ok, ws_state, hard_msg = (
                            webshop_curriculum.evaluate_train_purchase_reward(
                                base_url,
                                curriculum_session_id,
                                curriculum_spec.goal_options,
                            )
                        )
                        with open(f"{iter_dir}/webshop_train_reward.json", "w", encoding="utf-8") as wf:
                            json.dump(ws_state, wf, indent=2, ensure_ascii=False)
                        success_check["webshop_hard_verifier"] = {
                            "passed": hard_ok,
                            "message": hard_msg,
                            "reward_breakdown": ws_state.get("reward_breakdown"),
                        }
                        await aprint(f"🧪 {hard_msg}")
                        if not hard_ok:
                            success_check["success"] = False
                            success_check["step_by_step_reasoning"] = (
                                str(success_check.get("step_by_step_reasoning") or "")
                                + f"\n[Hard Verifier Override] {hard_msg}"
                            ).strip()
                    elif not curriculum_spec.requires_purchase and "/done" in (states[-1].relative_url or ""):
                        hard_msg = (
                            "Stage 1 read-only curriculum task unexpectedly clicked 'Buy Now' and reached /done."
                        )
                        success_check["webshop_hard_verifier"] = {
                            "passed": False,
                            "message": hard_msg,
                        }
                        success_check["success"] = False
                        success_check["step_by_step_reasoning"] = (
                            str(success_check.get("step_by_step_reasoning") or "")
                            + f"\n[Hard Verifier Override] {hard_msg}"
                        ).strip()
                        await aprint(f"🧪 {hard_msg}")

                with open(f"{iter_dir}/success_check.json", "w") as f:
                    json.dump(success_check, f, indent=2)

                if success_check["success"]:
                    # 如果裁判认为成功，就让 api_synthesis_lm 把刚才的操作轨迹蒸馏/更新为 Python Skill 函数
                    await aprint("Successful attempt! Updating knowledge base...")
                    use_gate = enable_replay_gate and versioned_store is not None
                    update_diagnostics = await knowledge_base.update(
                        api_synthesis_lm,
                        task,
                        trajectory_string,
                        f"iter_{iteration}",
                        apply_immediately=not use_gate,
                        enforce_quality_gates=enable_ast_quality_gate,
                        enable_novelty_gate=enable_novelty_gate,
                        novelty_gate=novelty_gate,
                        candidate_audit_dir=f"{iter_dir}/synthesis_candidates",
                    )
                    with open(f"{iter_dir}/kb_update_diagnostics.json", "w") as f:
                        json.dump(update_diagnostics, f, indent=2)

                    if use_gate and versioned_store is not None:
                        candidate_code = update_diagnostics.get("candidate_code", "")
                        gate_reports = []
                        if candidate_code.strip():
                            try:
                                cand_tree = ast.parse(candidate_code)
                                cand_lines = candidate_code.splitlines()
                                gate = ReplayGate(
                                    require_non_empty_receipt=True,
                                    enforce_ast_quality_gates=enable_ast_quality_gate,
                                )
                                executor = make_playwright_replay_executor(
                                    browser.active_page, base_url=base_url
                                )
                                candidate_nodes = {
                                    node.name: node for node in cand_tree.body if isinstance(node, ast.AsyncFunctionDef)
                                }
                                candidate_sources = {
                                    name: ast.get_source_segment(candidate_code, node)
                                    for name, node in candidate_nodes.items()
                                }
                                order, cycles = topological_sort_skills(candidate_sources)
                                if cycles:
                                    raise ValueError(f"Circular candidate dependencies: {cycles}")
                                novelty_baseline_code = versioned_store.export_code()
                                rejected = set()
                                for name in order:
                                    node = candidate_nodes[name]
                                    dependencies = extract_skill_dependencies(node, candidate_nodes)
                                    if rejected.intersection(dependencies):
                                        rejected.add(name)
                                        gate_reports.append({"skill_name": name, "passed": False,
                                                             "reason": "A candidate dependency was rejected."})
                                        continue
                                    if not isinstance(node, ast.AsyncFunctionDef):
                                        continue
                                    fn_src = "\n".join(
                                        cand_lines[(node.lineno or 1) - 1 : (node.end_lineno or len(cand_lines))]
                                    )
                                    schema = generate_schema(node)
                                    fn_dict: Function = {
                                        "name": node.name,
                                        "args": schema,
                                        "docstring": ast.get_docstring(node) or "",
                                        "source": fn_src,
                                        "is_synchronous": False,
                                    }
                                    non_page_args = {k: v for k, v in schema.items() if k != "page"}
                                    if non_page_args:
                                        args_res = await _generate_test_case_arguments(
                                            agent_lm,
                                            state,
                                            fn_dict,
                                            site_probe_summary=site_probe_summary,
                                            trajectory_hint=_extract_trajectory_hint(actions),
                                        )
                                        replay_args = coerce_arguments_to_function_ast(
                                            node, args_res.get("args", {})
                                        )
                                    else:
                                        replay_args = {}
                                    replay_setup_code = ""
                                    page_local = (
                                        infer_skill_layer(node, versioned_store.records) == "atomic"
                                        or any(line.strip().lower().startswith(("precondition:", "preconditions:"))
                                               for line in (ast.get_docstring(node) or "").splitlines())
                                    )
                                    if page_local and "page.goto(" not in fn_src:
                                        setup_result = await agent_lm(
                                            [{"role": "user", "content":
                                              "Create a reproducible browser setup for this page-local skill. "
                                              "Return setup_code containing only async def setup(page). "
                                              "Navigate from the site home to the required page and establish its preconditions. "
                                              "Use only Playwright and already Verified skills, never the skill under test. "
                                              f"Site: {base_url}\nPrimitive:\n{fn_src}\nArguments: {replay_args!r}\n"
                                              f"Verified skills:\n{versioned_store.export_code()}\n"
                                              f"Successful trajectory:\n{_extract_trajectory_hint(actions)}"}],
                                            json_schema=J.struct(setup_code=J.string()),
                                            key="replay_setup",
                                        )
                                        replay_setup_code = setup_result["setup_code"]
                                        if not replay_setup_code.strip():
                                            raise ValueError("Page-local skills require replay setup.")
                                        setup_tree = ast.parse(replay_setup_code)
                                        if len(setup_tree.body) != 1 or not isinstance(setup_tree.body[0], ast.AsyncFunctionDef):
                                            raise ValueError("Replay setup must contain one async function.")
                                    report, final_src, attempt_reports = await evaluate_skill_with_reflexion_repair(
                                        gate=gate,
                                        versioned_store=versioned_store,
                                        skill_name=node.name,
                                        initial_source=fn_src,
                                        replay_args=replay_args,
                                        executor=executor,
                                        api_synthesis_lm=api_synthesis_lm,
                                        iteration=iteration,
                                        novelty_cases=update_diagnostics.get("novelty_cases", {}).get(node.name),
                                        novelty_baseline_code=novelty_baseline_code,
                                        replay_setup_code=replay_setup_code,
                                        max_repairs=replay_gate_max_repairs,
                                        site_probe_summary=site_probe_summary,
                                    )
                                    knowledge_base.maintainer_notes[node.name] = versioned_store.get_latest_version(node.name).maintainer_notes
                                    gate_reports.extend(attempt_reports)
                                    if report.passed:
                                        knowledge_base._apply(final_src, f"iter_{iteration}")
                                        knowledge_base.increment_test_count(
                                            node.name, f"iter_{iteration}:replay_gate"
                                        )
                                        repaired_cnt = max(0, len(attempt_reports) - 1)
                                        tag = (
                                            f"REFLEXION-REPAIRED ({repaired_cnt}x) & PROMOTED"
                                            if repaired_cnt > 0
                                            else "PROMOTED"
                                        )
                                        await aprint(
                                            f"🟢 ReplayGate {tag} {node.name} v{report.version} -> Verified!"
                                        )
                                    else:
                                        rejected.add(node.name)
                                        await aprint(
                                            f"🔴 ReplayGate REJECTED {node.name} v{report.version} "
                                            f"(after {max(0, len(attempt_reports) - 1)} repair(s)): {report.reason}"
                                        )
                            except Exception as gate_exc:
                                gate_reports.append({"passed": False, "error": f"{type(gate_exc).__name__}: {gate_exc}"})
                                await aprint(f"🔴 ReplayGate execution error: {gate_exc}")

                        with open(f"{iter_dir}/replay_gate.json", "w") as f:
                            json.dump(gate_reports, f, indent=2, ensure_ascii=False)
                        versioned_store.save(os.path.join(store_dir, "skill_store"))

                    # 若该任务曾在负向台账中记录过失败，重试成功后自动消账
                    if task["type"] == "explore" and negative_ledger is not None:
                        if negative_ledger.mark_resolved(task["task"], iteration):
                            negative_ledger.save(os.path.join(store_dir, "negative_ledger.json"))
                            await aprint("✅ Resolved previously failed task in NegativeLedger.")
                elif task["type"] == "explore" and negative_ledger is not None:
                    reason = success_check.get("step_by_step_reasoning", "Task failed.")
                    category = classify_explore_failure(actions, reason)
                    entry = negative_ledger.record(
                        iteration=iteration,
                        task=task["task"],
                        category=category,
                        reason=reason,
                    )
                    negative_ledger.save(os.path.join(store_dir, "negative_ledger.json"))
                    await aprint(
                        f"📒 Recorded failed explore task in NegativeLedger ({category}, status={entry.status})."
                    )

            if skill_utility is not None:
                skill_utility.prune(versioned_store, knowledge_base, periodic=False)
                versioned_store.save(os.path.join(store_dir, "skill_store"))
            # 每轮结束后都把当前技能库落盘保存（*_code.py, *_metadata.json）
            knowledge_base.save(f"{iter_dir}/kb_post")
            kb_saved = True

        # Store the performance monitoring.
        with open(iter_dir + "/perfmon.json", "w") as f:
            json.dump(monitor.as_dict(), f)
        monitor.reset()
        perfmon_flushed = True

    except Exception as e:
        await aprint(f"Error in iteration {iteration}: {e}")
        await aprint(traceback.format_exc())

        with open(f"{iter_dir}/error.txt", "w") as f:
            f.write(traceback.format_exc())
        if isinstance(e, MalformedModelJSON):
            await aprint("Skipping iteration after model JSON retries; keeping KB snapshot.")
        elif fail_on_runtime_error or isinstance(e, SemanticModelUnavailableError):
            # No NegativeLedger or Bandit penalty for a broken environment/API.
            raise
        elif task["type"] == "explore" and negative_ledger is not None:
            async with knowledge_base.lock:
                entry = negative_ledger.record(
                    iteration=iteration,
                    task=task["task"],
                    category="runtime_error",
                    reason=f"{type(e).__name__}: {e}",
                )
                negative_ledger.save(os.path.join(store_dir, "negative_ledger.json"))
                await aprint(
                    f"📒 Recorded runtime_error in NegativeLedger (status={entry.status}, cooldown_until={entry.cooldown_until})."
                )

    finally:
        if trace_token is not None:
            active_trace.reset(trace_token)
        if utility_trace is not None and not utility_recorded:
            attempt_tokens = sum(row["input_tokens"] + row["output_tokens"]
                                 for row in monitor.token_usages[token_start:])
            skill_utility.record(
                f"explore:{iteration}", curriculum_spec.task_id, "train_explore",
                utility_trace, None, len(actions), attempt_tokens,
            )
            async with knowledge_base.lock:
                skill_utility.prune(versioned_store, knowledge_base, periodic=False)
                versioned_store.save(os.path.join(store_dir, "skill_store"))
        # 兜底 1：无论是否抛异常，都保存本轮 kb_post 快照，保证演化时间线连续不出现空洞
        if not kb_saved:
            async with knowledge_base.lock:
                knowledge_base.save(f"{iter_dir}/kb_post")
        # 兜底 2：无论是否抛异常，都落盘本轮 perfmon.json 并重置 monitor，彻底杜绝 Token 串味到下一轮
        if not perfmon_flushed:
            with open(iter_dir + "/perfmon.json", "w") as f:
                json.dump(monitor.as_dict(), f)
            monitor.reset()
        # 兜底 3：安全停止 Playwright tracing，不因 tracing 异常阻断清理
        if tracing_started:
            try:
                await browser.context.tracing.stop(path=f"{iter_dir}/trace.zip")
            except Exception as trace_err:
                await aprint(f"Warning: failed to stop tracing in iter_{iteration}: {trace_err}")

    ### This is ONLY if we want to return to the homepage every iteration. ###
    # Another approach which only returns to homepage if we left the original website
    # (or return_home_every_n_iterations has passed)

    # add information seeksing
    same_host = urlparse(browser.active_page.url).netloc == urlparse(base_url).netloc
    extension_of_root = urlparse(browser.active_page.url).path.startswith(
        urlparse(base_url).path
    )
    go_back_home = (
        not same_host
        or not extension_of_root
        or (iteration + 1) % return_home_every_n_iterations == 0
    )
    if go_back_home:
        await browser.active_page.goto(base_url)


def load_parent_versioned_store(
    kb_prefix: Optional[str],
) -> Optional[VersionedSkillStore]:
    """根据热启动 `kb_prefix` 自动定位并无缝继承父实验的 `VersionedSkillStore`。

    兼容三种常见布局：
      1. `logs/explore_xxx/iter_N/kb_post` -> `logs/explore_xxx/skill_store/registry.json`
      2. `logs/eval_xxx/healed_skill_store/kb_latest` -> `logs/eval_xxx/healed_skill_store/registry.json`
      3. `<dir>/kb_post` -> `<dir>/skill_store/registry.json`
    """
    if not kb_prefix:
        return None
    p = Path(kb_prefix).resolve()
    candidates = [
        p.parent.parent / "skill_store",
        p.parent / "skill_store",
        p.parent,
    ]
    for cand in candidates:
        if (cand / "registry.json").exists():
            return VersionedSkillStore.load(cand)
    return None


async def explore(
    agent_lm: LM,
    success_check_lm: LM,
    api_synthesis_lm: LM,
    base_urls: list[str],
    storage_states: list[str | None],
    iterations: int,
    store_dir: str,
    is_live_website: bool,
    allow_recovery: bool,
    initial_knowledge_base: KnowledgeBase | None,
    # can be "test_probability:X" or "explore:X,test:Y" to alternate between exploration and testing (explore X iters, and test Y iters)
    explore_schedule: str,
    return_home_every_n_iterations: int,
    allow_retrieval_module: bool,
    # Number of workers to use for parallel exploration.
    num_workers: int,
    enable_site_probe: bool = True,
    enable_negative_ledger: bool = True,
    enable_explore_grounding: bool = True,
    enable_loop_guard: bool = True,
    enable_hybrid_rag: bool = True,
    enable_ast_quality_gate: bool = True,
    enable_replay_gate: bool = True,
    replay_gate_max_repairs: int = 1,
    enable_novelty_gate: bool = True,
    novelty_dup_threshold: float = 0.65,
    initial_versioned_store: VersionedSkillStore | None = None,
    warm_start_kb_prefix: str | None = None,
    webshop_train_curriculum: bool = False,
    custom_webshop_curriculum: WebShopTrainCurriculum | None = None,
    curriculum_seed: int = 42,
    utility_check_every: int = 5,
    utility_validation_size: int = 15,
    utility_config_path: str | None = None,
    fail_on_runtime_error: bool = False,
):
    """SkillWeaver 自进化主入口：并行跑 N 轮「探索/测试 -> 裁判 -> 更新技能库」。

    整体流程：
      1. 初始化：落盘超参、加载（或新建）知识库、创建 num_workers 个浏览器实例；
      2. 并发调度：共 iterations 轮迭代，用信号量限制同时运行的轮数不超过 num_workers，
         每轮从空闲 worker 池里取一个浏览器 + 对应 base_url 执行 _run_explore_iteration；
      3. 收尾：所有轮次结束后关闭全部浏览器。

    每轮迭代内部（见 _run_explore_iteration）会：
      观察当前页面 -> 按 explore_schedule 决定探索还是测试 -> 执行最多 10 步
      -> 用 LLM 裁判判定成功与否 -> 成功则把轨迹蒸馏成 Python 技能写入知识库。

    Args:
        agent_lm: 负责操作网页（生成动作代码）的 Agent 模型。
        success_check_lm: 裁判模型，看轨迹 + 末帧截图判断任务是否成功。
        api_synthesis_lm: 技能合成模型，把成功轨迹蒸馏成可复用的 Python 函数。
        base_urls: 每个 worker 对应的网站根地址，长度应与 num_workers 一致。
        storage_states: 每个 worker 的登录态文件路径（None 表示未登录）。
        iterations: 总迭代轮数（每轮 = 一次探索或一次测试）。
        store_dir: 输出目录，保存每轮的轨迹、截图、裁判结果、技能库快照等。
        is_live_website: 是否为真实线上网站（影响提示词中的安全约束）。
        allow_recovery: 动作失败时是否允许 Agent 尝试纠错重试。
        initial_knowledge_base: 初始技能库；为 None 时从空库开始。
        explore_schedule: 探索/测试调度策略，见 _should_perform_test。
        return_home_every_n_iterations: 每 N 轮强制回到首页（防止在站内越走越偏）。
        allow_retrieval_module: 探索时是否允许调用检索模块查询已有技能。
        num_workers: 并行 worker 数，即同时打开的浏览器数量。
    """
    if enable_novelty_gate:
        await asyncio.to_thread(preflight_semantic_model)
    os.makedirs(store_dir, exist_ok=True)
    with open(store_dir + "/explore_params.json", "w") as f:
        json.dump(
            {
                "agent_lm_name": agent_lm.model,
                "success_check_lm_name": success_check_lm.model,
                "api_synthesis_lm_name": api_synthesis_lm.model,
                "host": base_urls,
                "iterations": iterations,
                "is_live_website": is_live_website,
                "storage_state": storage_states,
                "allow_recovery": allow_recovery,
                "enable_site_probe": enable_site_probe,
                "enable_negative_ledger": enable_negative_ledger,
                "enable_explore_grounding": enable_explore_grounding,
                "enable_loop_guard": enable_loop_guard,
                "enable_hybrid_rag": enable_hybrid_rag,
                "enable_ast_quality_gate": enable_ast_quality_gate,
                "enable_replay_gate": enable_replay_gate,
                "replay_gate_max_repairs": replay_gate_max_repairs,
                "enable_novelty_gate": enable_novelty_gate,
                "novelty_dup_threshold": novelty_dup_threshold,
                "warm_start_kb_prefix": warm_start_kb_prefix,
                "webshop_train_curriculum": webshop_train_curriculum,
                "curriculum_seed": curriculum_seed,
                "utility_check_every": utility_check_every,
                "utility_validation_size": utility_validation_size,
                "utility_config_path": utility_config_path,
            },
            f,
            indent=2,
        )

    knowledge_base = initial_knowledge_base or KnowledgeBase()
    negative_ledger = NegativeLedger() if enable_negative_ledger else None
    shared_novelty_gate = (
        NoveltyGate(dup_threshold=novelty_dup_threshold) if enable_novelty_gate else None
    )
    shared_webshop_curriculum: WebShopTrainCurriculum | None = custom_webshop_curriculum
    if shared_webshop_curriculum is not None:
        shared_webshop_curriculum.save_audit(store_dir)
    elif webshop_train_curriculum:
        shared_webshop_curriculum = WebShopTrainCurriculum.from_server(
            base_urls[0], seed=curriculum_seed
        )
        if utility_check_every > 0:
            if not enable_replay_gate or utility_validation_size <= 0:
                raise ValueError("Utility pruning requires ReplayGate and a positive validation size.")
            shared_webshop_curriculum.reserve_validation(utility_validation_size)
        shared_webshop_curriculum.save_audit(store_dir)
        await aprint(
            "🎓 [WebShopTrainCurriculum] Strict train/test isolation verified "
            f"(train={shared_webshop_curriculum.audit['train_count']}, "
            f"test={shared_webshop_curriculum.audit['test_count']}, "
            f"overlap_ids=0, overlap_asins=0)."
        )
    versioned_store = (
        initial_versioned_store if initial_versioned_store is not None else VersionedSkillStore()
    ) if enable_replay_gate else None
    if versioned_store is not None:
        if knowledge_base.code.strip():
            # Import only validated current-format snapshots.
            versioned_store.import_knowledge_base(knowledge_base.code, knowledge_base.metadata)
        knowledge_base.maintainer_notes = {
            name: record.versions[-1].maintainer_notes
            for name, record in versioned_store.records.items() if record.versions
        }
        if versioned_store.records:
            versioned_store.save(os.path.join(store_dir, "skill_store"))
    active_retrieval_mode = "hybrid_rerank" if enable_hybrid_rag else "llm"
    skill_utility = (
        SkillUtility(Path(store_dir) / "utility_telemetry.json",
                     shared_webshop_curriculum._allowed_train_ids,
                     UtilityConfig(**json.loads(Path(utility_config_path).read_text())) if utility_config_path else None,
                     context={"model": agent_lm.model, "model_kwargs": agent_lm.default_kwargs,
                              "baseline": "empty_kb", "max_steps": 12, "retrieval_mode": active_retrieval_mode,
                              "validation_ids": shared_webshop_curriculum.audit["train_val_task_ids"],
                              "training_manifest": shared_webshop_curriculum.audit["utility_manifest_sha256"]})
        if shared_webshop_curriculum is not None and utility_check_every > 0 else None
    )
    site_probe_summary = ""
    # worker 池：worker_availabilities[i] 表示第 i 个浏览器当前是否空闲
    worker_availabilities = [True] * num_workers
    # 信号量限制并发轮数，避免同时启动超过 num_workers 个迭代
    worker_semaphore = asyncio.Semaphore(num_workers)
    global_iter_num = 0
    progress = JobProgress(iterations, "轮")

    async def _find_worker_and_run_iteration():
        """领取一个空闲 worker 并执行一轮迭代，结束后归还 worker。"""
        nonlocal global_iter_num

        async with worker_semaphore:
            monitor.start_iteration()
            # 轮次编号在并发下也必须唯一，故用 nonlocal 计数器而非循环变量
            iteration = global_iter_num
            global_iter_num += 1
            progress.begin(f"iter_{iteration}")

            worker_idx = worker_availabilities.index(True)
            worker_availabilities[worker_idx] = False

            browser = browsers[worker_idx]
            base_url = base_urls[worker_idx]

            try:
                await _run_explore_iteration(
                    store_dir,
                    iteration,
                    browser,
                    agent_lm,
                    success_check_lm,
                    api_synthesis_lm,
                    knowledge_base,
                    explore_schedule,
                    is_live_website,
                    allow_recovery,
                    allow_retrieval_module,
                    return_home_every_n_iterations,
                    base_url=base_url,
                    site_probe_summary=site_probe_summary,
                    negative_ledger=negative_ledger,
                    enable_explore_grounding=enable_explore_grounding,
                    enable_loop_guard=enable_loop_guard,
                    retrieval_mode=active_retrieval_mode,
                    versioned_store=versioned_store,
                    enable_replay_gate=enable_replay_gate,
                    enable_ast_quality_gate=enable_ast_quality_gate,
                    replay_gate_max_repairs=replay_gate_max_repairs,
                    enable_novelty_gate=enable_novelty_gate,
                    novelty_gate=shared_novelty_gate,
                    webshop_curriculum=shared_webshop_curriculum,
                    skill_utility=skill_utility,
                    fail_on_runtime_error=fail_on_runtime_error,
                )
            finally:
                # 无论成功失败都要归还 worker，否则后续轮次会拿不到浏览器
                worker_availabilities[worker_idx] = True
                progress.finish(f"iter_{iteration}")

    async with async_playwright() as playwright:
        browsers = await make_browsers(
            playwright,
            base_urls,
            storage_states,
            headless=True,
            video_dirs=[store_dir + "/videos_" + str(i) for i in range(num_workers)],
        )
        try:
            if enable_site_probe:
                await aprint("🧭 Running read-only site topology probe...")
                probe_res = await probe_site_capabilities(
                    browsers[0].active_page, base_urls[0]
                )
                probe_res.save(os.path.join(store_dir, "site_map.json"))
                site_probe_summary = probe_res.to_prompt_summary()
                await aprint(
                    f"🧭 Site probe discovered {len(probe_res.pages)} representative page patterns."
                )

            batch_size = utility_check_every if skill_utility is not None else max(1, iterations)
            for offset in range(0, iterations, batch_size):
                await _drain_exploration_batch([
                    _find_worker_and_run_iteration()
                    for _ in range(min(batch_size, iterations - offset))
                ])
                if skill_utility is not None:
                    await run_utility_validation(
                        playwright, agent_lm, shared_webshop_curriculum, versioned_store,
                        knowledge_base, skill_utility, base_urls[0], store_dir,
                        round_id=offset + min(batch_size, iterations - offset),
                        retrieval_mode=active_retrieval_mode,
                    )

        finally:
            # Close all browsers.
            await asyncio.gather(*[browser.close() for browser in browsers])


def _get_dir(path: str):
    """解析输出目录路径，避免多次实验互相覆盖。

    若路径中不含 "{i}" 占位符，直接原样返回（调用方自行保证目录唯一）。
    若含 "{i}"（如 "out/run_{i}"），则从 0 开始递增，返回第一个尚不存在的目录名，
    从而让每次运行自动落到 run_0、run_1、run_2 ... 这样的新目录。

    Args:
        path: 输出目录模板，可包含 "{i}" 占位符。

    Returns:
        实际可用的目录路径（不保证已创建，调用方需自行 makedirs）。
    """
    if "{i}" not in path:
        return path
    i = 0
    while os.path.exists(path.format(i=i)):
        i += 1

    return path.format(i=i)


def cli(
    website: str,
    out_dir: str,
    knowledge_base_path_prefix: Optional[str] = None,
    iterations: int = 10,
    agent_lm_name: str = os.getenv("DEFAULT_LM_NAME", "gpt-4o"),
    api_synthesis_lm_name: str = os.getenv("DEFAULT_LM_NAME", "o3-mini"),
    success_check_lm_name: str = os.getenv("DEFAULT_LM_NAME", "gpt-4o"),
    allow_recovery: bool = True,
    allow_retrieval_module: bool = True,
    explore_schedule: Annotated[
        str,
        typer.Option(
            help="Can be 'test_probability:X' or 'explore:X,test:Y' to alternate between exploration and testing (explore X iters, and test Y iters)"
        ),
    ] = "test_probability:0.5",
    num_workers: int = 1,
    enable_site_probe: bool = True,
    enable_negative_ledger: bool = True,
    enable_explore_grounding: bool = True,
    enable_loop_guard: bool = True,
    enable_hybrid_rag: bool = True,
    enable_ast_quality_gate: bool = True,
    enable_replay_gate: bool = True,
    replay_gate_max_repairs: int = 1,
    enable_novelty_gate: bool = True,
    novelty_dup_threshold: float = 0.65,
    webshop_train_curriculum: bool = False,
    custom_webshop_curriculum: WebShopTrainCurriculum | None = None,
    curriculum_seed: int = 42,
    utility_check_every: int = 5,
    utility_validation_size: int = 15,
    utility_config_path: str | None = None,
):
    """命令行入口：准备环境后启动 SkillWeaver 自进化探索。

    职责分三步：
      1. 准备输出目录（_get_dir 去重 + makedirs）、打补丁、按需加载已有技能库；
      2. 构造三个 LM（Agent / 裁判 / 技能合成），其中 api_synthesis_lm_name 支持
         "模型名:reasoning_effort" 形式，如 "o3-mini-2025-01-31:medium"；
      3. 在 inner() 中按 website 分两条路径启动 explore()：
         - WebArena 内置站点（reddit/gitlab/shopping/shopping_admin/map）：
           用 containers() 拉起本地容器实例，为每个 worker 生成独立站点 ID，
           再逐个登录拿 storage_state（失败重试 4 次），shopping_admin 需加 /admin 前缀；
         - 其他地址：直接当作 URL 使用，所有 worker 共享同一地址且无登录态。

    注意：finally 中调用 os._exit(0) 强制退出进程，用于规避 Playwright/容器
    残留句柄导致的挂起，因此该函数不会正常返回。

    Args:
        website: 站点标识（WebArena 站点名）或直接可访问的 URL。
        out_dir: 输出目录，支持 "{i}" 占位符自动递增避免覆盖。
        knowledge_base_path_prefix: 已有技能库路径前缀；None 表示从空库开始。
        iterations: 总迭代轮数。
        agent_lm_name: 操作网页的 Agent 模型名。
        api_synthesis_lm_name: 技能合成模型名，可带 ":reasoning_effort" 后缀。
        success_check_lm_name: 裁判模型名。
        allow_recovery: 动作失败时是否允许纠错重试。
        allow_retrieval_module: 探索时是否允许检索已有技能。
        explore_schedule: 探索/测试调度策略，见 _should_perform_test。
        num_workers: 并行 worker 数（= 浏览器实例数）。
    """
    out_dir = _get_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Always apply patches.
    apply_patches()

    initial_knowledge_base = (
        load_knowledge_base(knowledge_base_path_prefix, discard_references=True)
        if knowledge_base_path_prefix is not None
        else None
    )
    initial_versioned_store = (
        load_parent_versioned_store(knowledge_base_path_prefix)
        if knowledge_base_path_prefix is not None
        else None
    )
    if initial_knowledge_base is not None:
        initial_knowledge_base.hide_unverified = False

    agent_lm = LM(agent_lm_name)
    success_check_lm = LM(success_check_lm_name)

    """
    For example, "o3-mini-2025-01-31:medium" would be interpreted as the LM "o3-mini-2025-01-31" with the reasoning effort set to "medium".
    """
    if ":" in api_synthesis_lm_name:
        api_synthesis_lm_name, api_synthesis_reasoning_effort = (
            api_synthesis_lm_name.split(":")
        )
        api_synthesis_lm = LM(
            api_synthesis_lm_name,
            default_kwargs={"reasoning_effort": api_synthesis_reasoning_effort},
        )
    else:
        api_synthesis_lm = LM(api_synthesis_lm_name)

    async def inner():
        exit_code = 1
        try:
            if website in ["reddit", "gitlab", "shopping", "shopping_admin", "map"]:
                # Spin up a WebArena instance.
                # 每个 worker 需要独立的站点实例，第 0 个用原名，其余加 ":i" 后缀
                website_ids = []
                for i in range(num_workers):
                    if i > 0:
                        website_ids.append(website + ":" + str(i))
                    else:
                        website_ids.append(website)

                async with containers(website_ids) as addresses:
                    base_urls = []
                    storage_states = []

                    for key in addresses:
                        # shopping_admin 的后台入口在 /admin 路径下
                        base_url = (
                            addresses[key]
                            if not key.startswith("shopping_admin")
                            else addresses[key] + "/admin"
                        )
                        base_urls.append("http://" + base_url)

                        # 登录可能因容器尚未就绪而失败，最多重试 4 次
                        for _login_attempt in range(4):
                            try:
                                storage_states.append(
                                    login_subprocess({website: base_url})
                                )
                                break
                            except Exception as e:
                                await aprint(f"Error during worker login: {e}")
                                await aprint(traceback.format_exc())

                                if _login_attempt == 3:
                                    raise Exception(
                                        "Failed to log in to website after 4 attempts."
                                    )

                    await explore(
                        agent_lm=agent_lm,
                        success_check_lm=success_check_lm,
                        api_synthesis_lm=api_synthesis_lm,
                        base_urls=base_urls,
                        storage_states=storage_states,
                        iterations=iterations,
                        store_dir=os.path.abspath(out_dir),
                        is_live_website=False,
                        initial_knowledge_base=initial_knowledge_base,
                        initial_versioned_store=initial_versioned_store,
                        warm_start_kb_prefix=knowledge_base_path_prefix,
                        allow_recovery=allow_recovery,
                        explore_schedule=explore_schedule,
                        allow_retrieval_module=allow_retrieval_module,
                        return_home_every_n_iterations=1,
                        num_workers=num_workers,
                        enable_site_probe=enable_site_probe,
                        enable_negative_ledger=enable_negative_ledger,
                        enable_explore_grounding=enable_explore_grounding,
                        enable_loop_guard=enable_loop_guard,
                        enable_hybrid_rag=enable_hybrid_rag,
                        enable_ast_quality_gate=enable_ast_quality_gate,
                        enable_replay_gate=enable_replay_gate,
                        replay_gate_max_repairs=replay_gate_max_repairs,
                        enable_novelty_gate=enable_novelty_gate,
                        novelty_dup_threshold=novelty_dup_threshold,
                    )
            else:
                # 非内置站点：兼容传入 "127.0.0.1:8000" 或 "http://127.0.0.1:8000"
                target_url = (
                    website
                    if website.startswith(("http://", "https://"))
                    else "http://" + website
                )
                await explore(
                    agent_lm=agent_lm,
                    success_check_lm=success_check_lm,
                    api_synthesis_lm=api_synthesis_lm,
                    base_urls=[target_url] * num_workers,
                    storage_states=[None] * num_workers,
                    iterations=iterations,
                    store_dir=os.path.abspath(out_dir),
                    is_live_website=False,
                    initial_knowledge_base=initial_knowledge_base,
                    initial_versioned_store=initial_versioned_store,
                    warm_start_kb_prefix=knowledge_base_path_prefix,
                    allow_recovery=allow_recovery,
                    explore_schedule=explore_schedule,
                    allow_retrieval_module=allow_retrieval_module,
                    return_home_every_n_iterations=1,
                    num_workers=num_workers,
                    enable_site_probe=enable_site_probe,
                    enable_negative_ledger=enable_negative_ledger,
                    enable_explore_grounding=enable_explore_grounding,
                    enable_loop_guard=enable_loop_guard,
                    enable_hybrid_rag=enable_hybrid_rag,
                    enable_ast_quality_gate=enable_ast_quality_gate,
                    enable_replay_gate=enable_replay_gate,
                    replay_gate_max_repairs=replay_gate_max_repairs,
                    enable_novelty_gate=enable_novelty_gate,
                    novelty_dup_threshold=novelty_dup_threshold,
                    webshop_train_curriculum=webshop_train_curriculum,
                    curriculum_seed=curriculum_seed,
                    utility_check_every=utility_check_every,
                    utility_validation_size=utility_validation_size,
                    utility_config_path=utility_config_path,
                )
            exit_code = 0
        except Exception as e:
            await aprint(f"Error: {e}")
            await aprint(traceback.format_exc())
            with open(f"{out_dir}/error.txt", "w") as f:
                f.write(traceback.format_exc())
        finally:
            # 强制退出，避免 Playwright / 容器残留句柄导致进程挂起
            os._exit(exit_code)

    asyncio.run(inner())


if __name__ == "__main__":
    dotenv.load_dotenv()
    nest_asyncio.apply()

    typer.run(cli)
