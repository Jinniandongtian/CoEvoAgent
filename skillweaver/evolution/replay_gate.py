"""回放门控验证器（Replay Gate：静态 AST 安检 + 动态沙盒回放 + 历史回归防退化）。

核心职责：
  任何新蒸馏或热修出来的候选技能（Draft），必须通过三道硬门槛才允许晋升为 Verified：
    1. 静态 AST 质量门控：语法合法 + 所有业务入参 100% 被实际使用 + 存在非空 return 回执；
    2. 动态回放验证：在真实浏览器（或可注入执行器）中以新参数调用该函数，要求：
       - 无 Python / Playwright 异常；
       - 未触发运行期 Locator 补救（必须原生选择器一次跑通）；
       - 实际返回值非 None 且非空（动态验证 Return Receipt）；
       - 若配置了客观 Hard Verifier 断言回调，必须断言通过；
    3. 历史回归防退化：若该技能已有历史通过用例，新版本必须同时跑通历史用例，否则拦截拒绝。
"""

from __future__ import annotations

import asyncio
import ast
import json
import importlib.util
import os
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Literal

from skillweaver.evolution.versioned_store import VersionedSkillStore
from skillweaver.knowledge_base.code_verification import check_code

ReplayExecutor = Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]]
PostCheckFn = Callable[[dict[str, Any], Any], Awaitable[tuple[bool, str]] | tuple[bool, str]]


@dataclass
class ReplayCase:
    name: str
    args: dict[str, Any]
    is_regression: bool = False
    post_check: PostCheckFn | None = None
    setup_code: str = ""
    target_skill: str | None = None  # 若为 DAG 级联回归用例，指定要验证的上层依赖技能名


@dataclass
class ReplayCaseResult:
    case_name: str
    args: dict[str, Any]
    is_regression: bool
    passed: bool
    return_preview: str = ""
    exception: str | None = None
    recovery_count: int = 0
    post_check_msg: str = ""
    latency_ms: float = 0.0
    pruned_as_stale: bool = False
    comparison: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplayGateReport:
    skill_name: str
    version: int
    passed: bool
    decision: Literal["promote", "reject"]
    reason: str
    static_violations: list[str] = field(default_factory=list)
    case_results: list[ReplayCaseResult] = field(default_factory=list)
    regression_passed: bool = True
    pruned_regression_cases: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        comparisons = [c.comparison for c in self.case_results if c.comparison]
        return {
            "one_call_replay": {
                "cases": len(comparisons),
                **{f"{side}_success_rate": sum(c[f"{side}_success"] for c in comparisons) / len(comparisons)
                   for side in ("candidate", "baseline")},
            } if comparisons else None,
            "skill_name": self.skill_name,
            "version": self.version,
            "passed": self.passed,
            "decision": self.decision,
            "reason": self.reason,
            "static_violations": self.static_violations,
            "regression_passed": self.regression_passed,
            "pruned_regression_cases": self.pruned_regression_cases,
            "case_results": [asdict(c) for c in self.case_results],
        }


def _is_non_empty_receipt(value: Any) -> bool:
    """校验动态返回值是否为有效回执（禁止返回 None / 空串 / 空容器）。"""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) > 0
    return True


def is_explicit_failure_receipt(value: Any) -> bool:
    """统一回执协议下的失败/未完成拦截：拒绝 `outcome in {failure, incomplete}` 及旧协议显式失败/未完成状态。"""
    from skillweaver.execution.receipt import classify_receipt

    outcome, _ = classify_receipt(value)
    return outcome in ("failure", "incomplete")


def make_playwright_replay_executor(
    page: Any,
    base_url: str | None = None,
    timeout_s: float = 25.0,
) -> ReplayExecutor:
    """构造基于真实 Playwright Page 的动态回放执行器（支持超时熔断）。"""

    async def _execute(module_source: str, fn_name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        tmp_path = None
        try:
            if base_url:
                await asyncio.wait_for(page.goto(base_url, wait_until="domcontentloaded"), timeout=timeout_s)
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", prefix=f"sw_replay_{fn_name}_", delete=False, encoding="utf-8"
            ) as f:
                f.write("import asyncio, re\n\n" + module_source + "\n")
                tmp_path = f.name

            spec = importlib.util.spec_from_file_location(f"sw_replay_{fn_name}", tmp_path)
            if spec is None or spec.loader is None:
                return {"output": None, "exception": "Failed to load dynamic replay module", "recovery_count": 0}
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, fn_name)
            output = await asyncio.wait_for(fn(page, **kwargs), timeout=timeout_s)
            return {"output": output, "exception": None, "recovery_count": 0}
        except Exception as e:
            return {
                "output": None,
                "exception": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
                "recovery_count": 0,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    return _execute


class ReplayGate:
    """三道门控引擎：静态 AST 安检 -> 动态回放 -> 差分历史回归防退化（含过期用例自动剪枝） -> 自动 Promote/Reject。"""

    def __init__(
        self,
        require_non_empty_receipt: bool = True,
        run_type_check: bool = True,
        enforce_ast_quality_gates: bool = True,
        enable_differential_regression: bool = True,
        enable_dependent_cascade: bool = True,
    ) -> None:
        self.require_non_empty_receipt = require_non_empty_receipt
        self.run_type_check = run_type_check
        self.enforce_ast_quality_gates = enforce_ast_quality_gates
        self.enable_differential_regression = enable_differential_regression
        self.enable_dependent_cascade = enable_dependent_cascade

    async def _run_case_once(
        self,
        executor: ReplayExecutor,
        module_source: str,
        skill_name: str,
        case: ReplayCase,
    ) -> tuple[bool, str, str, str | None, int, float]:
        """用统一验收标准在给定模块源码上执行单条用例。"""
        t0 = time.perf_counter()
        target_fn = case.target_skill or skill_name
        if case.setup_code:
            setup_tree = ast.parse(case.setup_code)
            if len(setup_tree.body) != 1 or not isinstance(setup_tree.body[0], ast.AsyncFunctionDef):
                raise ValueError("Replay setup must contain one async function.")
            setup_fn = setup_tree.body[0]
            setup_fn.name = "__replay_setup"
            wrapper = (
                "async def __replay_case(page):\n"
                "    await __replay_setup(page)\n"
                f"    return await {target_fn}(page, **{case.args!r})\n"
            )
            module_source += "\n\n" + ast.unparse(setup_tree) + "\n\n" + wrapper
            exec_res = await executor(module_source, "__replay_case", {})
        else:
            exec_res = await executor(module_source, target_fn, case.args)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        exc = exec_res.get("exception")
        recov = int(exec_res.get("recovery_count", 0))
        output = exec_res.get("output")
        preview = repr(output)[:160]

        passed = True
        fail_msg = ""
        if exc is not None:
            passed = False
            fail_msg = f"Exception during replay: {exc}"
        elif recov > 0:
            passed = False
            fail_msg = f"Required {recov} locator recovery attempt(s) during replay"
        elif self.require_non_empty_receipt and not _is_non_empty_receipt(output):
            passed = False
            fail_msg = f"Empty return receipt ({preview}); skill must return an observable confirmation value"
        elif is_explicit_failure_receipt(output):
            passed = False
            fail_msg = f"Skill returned explicit failure receipt ({preview})"

        post_msg = ""
        if passed and case.post_check is not None:
            chk = case.post_check(case.args, output)
            if asyncio.iscoroutine(chk):
                chk = await chk
            ok_post, post_msg = chk  # type: ignore[misc]
            if not ok_post:
                passed = False
                fail_msg = f"Post-state verifier failed: {post_msg}"

        return passed, (post_msg or fail_msg), preview, exc, recov, latency_ms

    async def evaluate_and_apply(
        self,
        store: VersionedSkillStore,
        skill_name: str,
        draft_version: int,
        cases: list[ReplayCase],
        executor: ReplayExecutor,
        context_code: str = "",
        reference: str = "replay_gate",
        novelty_cases: list[dict[str, Any]] | None = None,
        novelty_baseline_code: str | None = None,
    ) -> ReplayGateReport:
        sv = store.get_version(skill_name, draft_version)
        if sv is None:
            raise KeyError(f"Draft '{skill_name}' v{draft_version} not found in store.")

        # Gate 1: 静态 AST 质量安检（语法 + 未使用参数 + 必须有 return 回执 + Playwright 规范）
        static_violations = check_code(
            sv.source,
            "import asyncio\n" + context_code,
            enforce_quality_gates=self.enforce_ast_quality_gates,
            run_type_check=self.run_type_check,
        )
        if static_violations:
            reason = f"Static AST gate failed ({len(static_violations)} violations): {static_violations[0]}"
            report = ReplayGateReport(
                skill_name=skill_name,
                version=draft_version,
                passed=False,
                decision="reject",
                reason=reason,
                static_violations=static_violations,
                regression_passed=True,
            )
            store.reject_draft(skill_name, draft_version, reason=reason, gate_report=report.to_dict(), reference=reference)
            return report

        # 合并新用例、已有历史回归用例、以及 DAG 上层依赖技能的级联回归用例（防改坏底层原语带崩上层）
        rec = store.records[skill_name]
        all_cases: list[ReplayCase] = list(cases)
        existing_arg_list = [c.args for c in all_cases if c.target_skill is None]
        for idx, reg_args in enumerate(rec.regression_cases):
            if reg_args not in existing_arg_list:
                all_cases.append(
                    ReplayCase(name=f"regression_{idx}", args=dict(reg_args), is_regression=True,
                               setup_code=rec.regression_setups.get(json.dumps(reg_args, sort_keys=True), ""))
                )

        dependent_sources: list[str] = []
        if self.enable_dependent_cascade:
            for dep_name in store.get_dependents(skill_name):
                dep_rec = store.records.get(dep_name)
                dep_ver = store.get_active_verified(dep_name)
                if dep_rec is None or dep_ver is None or not dep_rec.regression_cases:
                    continue
                if f"def {dep_name}(" not in context_code:
                    dependent_sources.append(dep_ver.source.strip())
                for idx, reg_args in enumerate(dep_rec.regression_cases):
                    all_cases.append(
                        ReplayCase(
                            name=f"cascade:{dep_name}:{idx}",
                            args=dict(reg_args),
                            is_regression=True,
                            target_skill=dep_name,
                            setup_code=dep_rec.regression_setups.get(json.dumps(reg_args, sort_keys=True), ""),
                        )
                    )

        if not all_cases:
            reason = "No replay test cases provided to verify candidate skill."
            report = ReplayGateReport(
                skill_name=skill_name,
                version=draft_version,
                passed=False,
                decision="reject",
                reason=reason,
            )
            store.reject_draft(skill_name, draft_version, reason=reason, gate_report=report.to_dict(), reference=reference)
            return report

        # 构造可执行模块源码（已验证库依赖 + 当前候选 Draft 函数 + 级联上层依赖技能）
        context_code = store.export_code() + "\n\n" + context_code
        dep_block = ("\n\n" + "\n\n".join(dependent_sources)) if dependent_sources else ""
        full_module_source = (context_code.strip() + "\n\n" + sv.source.strip() + dep_block).strip()
        baseline_verified = store.get_active_verified(skill_name)
        baseline_module_source = (
            (context_code.strip() + "\n\n" + baseline_verified.source.strip() + dep_block).strip()
            if baseline_verified is not None
            else None
        )

        # Gate 2 & 3: 动态回放 + 差分历史回归检查（区分“真退化”与“环境改版导致的历史用例过期”）
        case_results: list[ReplayCaseResult] = []
        pruned_regression_cases: list[dict[str, Any]] = []
        pruned_args_list: list[dict[str, Any]] = []
        regression_passed = True
        first_failure_reason = ""

        for case in all_cases:
            passed, msg, preview, exc, recov, latency_ms = await self._run_case_once(
                executor, full_module_source, skill_name, case
            )
            pruned_as_stale = False

            # Differential Regression Check：历史回归用例失败时，拿线上旧版 v1 在当前同环境对照重跑
            if (
                not passed
                and case.is_regression
                and self.enable_differential_regression
                and baseline_verified is not None
                and baseline_module_source is not None
            ):
                base_passed, base_msg, _, _, _, _ = await self._run_case_once(
                    executor, baseline_module_source, skill_name, case
                )
                if not base_passed:
                    # 旧版 v1 在当前环境同样跑不通 -> 属于环境/数据漂移导致的老用例过期，自动剪枝不阻断进化
                    pruned_as_stale = True
                    passed = True
                    if case.target_skill is None:
                        pruned_args_list.append(dict(case.args))
                    pruned_regression_cases.append(
                        {
                            "case_name": case.name,
                            "args": dict(case.args),
                            "draft_error": msg,
                            "baseline_version": baseline_verified.version,
                            "baseline_error": base_msg,
                        }
                    )
                    msg = (
                        f"[Stale regression pruned] Both draft v{draft_version} and baseline "
                        f"v{baseline_verified.version} failed on current environment "
                        f"(draft={msg}; baseline={base_msg})."
                    )
                else:
                    # 旧版 v1 在当前环境仍能跑通，而新版 v2 挂了 -> 铁证真退化，严格拦截！
                    msg = (
                        f"[Confirmed True Regression: baseline v{baseline_verified.version} still passes] "
                        f"{msg}"
                    )

            if not passed:
                if case.is_regression:
                    regression_passed = False
                if not first_failure_reason:
                    first_failure_reason = f"Case '{case.name}' failed: {msg}"

            case_results.append(
                ReplayCaseResult(
                    case_name=case.name,
                    args=case.args,
                    is_regression=case.is_regression,
                    passed=passed,
                    return_preview=preview,
                    exception=exc,
                    recovery_count=recov,
                    post_check_msg=msg,
                    latency_ms=latency_ms,
                    pruned_as_stale=pruned_as_stale,
                )
            )

        if novelty_cases and all(result.passed for result in case_results):
            from skillweaver.evolution.novelty_validation import validate_capability_case, compare_capability
            # The baseline sees only the previously Verified library, never candidate drafts.
            old_module = store.export_code() if novelty_baseline_code is None else novelty_baseline_code
            old_sources = {
                node.name: ast.get_source_segment(old_module, node) for node in ast.parse(old_module).body
                if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
            }
            for idx, novelty_case in enumerate(novelty_cases):
                comparison = {}
                try:
                    validate_capability_case(novelty_case, old_sources)
                    passed, message, preview = await compare_capability(
                        executor, full_module_source, old_module, skill_name, novelty_case, metrics=comparison
                    )
                except (ValueError, TypeError, KeyError, SyntaxError) as exc:
                    passed, message, preview = False, f"Invalid novelty verification case: {exc}", ""
                case_results.append(ReplayCaseResult(
                    case_name=f"novelty:{idx}", args=novelty_case.get("args", {}),
                    is_regression=False, passed=passed, return_preview=preview, post_check_msg=message,
                    comparison=comparison,
                ))
                if not passed and not first_failure_reason:
                    first_failure_reason = message

        all_passed = all(r.passed for r in case_results)
        if all_passed:
            # 仅在候选版本最终通过并晋升时，从历史回归池正式剪枝已确认过期的旧用例
            if pruned_args_list:
                rec.regression_cases = [
                    rg for rg in rec.regression_cases if rg not in pruned_args_list
                ]
            prune_note = (
                f" (pruned {len(pruned_regression_cases)} stale regression case(s) due to environment drift)"
                if pruned_regression_cases
                else ""
            )
            report = ReplayGateReport(
                skill_name=skill_name,
                version=draft_version,
                passed=True,
                decision="promote",
                reason=f"Passed static AST gates and {len(case_results)}/{len(case_results)} dynamic replay cases{prune_note}.",
                static_violations=[],
                case_results=case_results,
                regression_passed=True,
                pruned_regression_cases=pruned_regression_cases,
            )
            primary_args = cases[0].args if cases else None
            store.promote(
                skill_name,
                draft_version,
                gate_report=report.to_dict(),
                reference=reference,
                regression_args=primary_args,
                regression_setup_code=cases[0].setup_code if cases else "",
            )
            return report

        report = ReplayGateReport(
            skill_name=skill_name,
            version=draft_version,
            passed=False,
            decision="reject",
            reason=first_failure_reason,
            static_violations=[],
            case_results=case_results,
            regression_passed=regression_passed,
            pruned_regression_cases=pruned_regression_cases,
        )
        store.reject_draft(
            skill_name,
            draft_version,
            reason=first_failure_reason,
            gate_report=report.to_dict(),
            reference=reference,
        )
        return report
