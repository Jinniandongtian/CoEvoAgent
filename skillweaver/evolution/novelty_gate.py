"""Static DAG-expanded novelty scoring followed by evidence-based review."""

from __future__ import annotations

from skillweaver.knowledge_base.skill_card import (
    SkillLayer,
    check_layered_budget,
    check_single_responsibility,
    infer_skill_layer,
    layer_conflict,
)

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from skillweaver.exploration.site_probe import normalize_path_pattern
from skillweaver.knowledge_base.generate_schema import generate_schema
from skillweaver.retrieval.hybrid_router import (
    DenseEncoderBackend,
    FastEmbedDenseBackend,
    build_skill_semantic_doc,
)

NoveltyDecisionType = Literal[
    "ALLOW_NEW",
    "ALLOW_UPGRADE",
    "BLOCK_LOW_VALUE",
    "BLOCK_DUPLICATE",
    "REQUIRE_REPLAY",
    "BLOCK_RESPONSIBILITY",
    "BLOCK_BLOAT",
]

_INTERACTIVE_METHODS = frozenset(
    {
        "click",
        "dblclick",
        "fill",
        "type",
        "press",
        "select_option",
        "check",
        "uncheck",
        "set_input_files",
        "tap",
        "drag_to",
        "dispatch_event",
    }
)

_OBSERVATION_METHODS = frozenset(
    {
        "inner_text",
        "all_inner_texts",
        "text_content",
        "input_value",
        "get_attribute",
        "content",
        "all_text_contents",
        "evaluate",
        "eval_on_selector",
        "eval_on_selector_all",
    }
)

_LOCATOR_METHODS = frozenset(
    {
        "get_by_role",
        "get_by_label",
        "get_by_placeholder",
        "get_by_text",
        "get_by_test_id",
        "get_by_title",
        "get_by_alt_text",
    }
)


@dataclass
class SkillAstFingerprint:
    name: str
    signature: str
    docstring: str
    business_params: list[str]
    effective_stmt_count: int
    has_interaction: bool
    url_patterns: set[str] = field(default_factory=set)
    op_tokens: set[str] = field(default_factory=set)
    called_verified_skills: set[str] = field(default_factory=set)


@dataclass
class NoveltyDecision:
    skill_name: str
    decision: NoveltyDecisionType
    passed: bool
    s_dup: float = 0.0
    semantic_sim: float = 0.0
    structural_jaccard: float = 0.0
    composition_bonus: float = 0.0
    matched_skill: str | None = None
    matched_signature: str | None = None
    shared_ops: list[str] = field(default_factory=list)
    reason: str = ""
    retry_guidance: str = ""
    nearest_skills: list[str] = field(default_factory=list)
    verification_cases: list[dict[str, Any]] = field(default_factory=list)
    review_rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_signature(fn_node: ast.AsyncFunctionDef | ast.FunctionDef) -> str:
    args_parts: list[str] = []
    pos_args = fn_node.args.args
    defaults = fn_node.args.defaults
    default_offset = len(pos_args) - len(defaults)
    for idx, arg in enumerate(pos_args):
        part = arg.arg
        if arg.annotation is not None:
            try:
                part += f": {ast.unparse(arg.annotation)}"
            except Exception:
                pass
        if idx >= default_offset:
            try:
                part += f"={ast.unparse(defaults[idx - default_offset])}"
            except Exception:
                pass
        args_parts.append(part)
    prefix = "async def" if isinstance(fn_node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {fn_node.name}({', '.join(args_parts)})"


def _extract_url_paths_from_expr(expr: ast.AST) -> list[str]:
    """从 goto() 入参表达式（字面量、f-string、字符串拼接）中尽量还原静态路径片段。"""
    raw_chunks: list[str] = []
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        raw_chunks.append(expr.value)
    elif isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for val in expr.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append("X")
        raw_chunks.append("".join(parts))
    elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _extract_url_paths_from_expr(expr.left)
        right = _extract_url_paths_from_expr(expr.right)
        if left and right:
            raw_chunks.append(left[0] + right[0])
        else:
            raw_chunks.extend(left or right)

    patterns: list[str] = []
    for chunk in raw_chunks:
        cleaned = chunk.strip()
        if not cleaned:
            continue
        # 剥离协议与域名，保留相对路径
        cleaned = re.sub(r"^https?://[^/]+", "", cleaned)
        if not cleaned.startswith("/"):
            continue
        path_only = cleaned.split("?", 1)[0].split("#", 1)[0]
        patterns.append(normalize_path_pattern(path_only))
    return patterns


def _is_dynamic_goto_arg(expr: ast.AST) -> bool:
    """判断 goto() 参数是否含动态查询/业务实体（如 `/search_results?q=...` 或 `/item/{asin}`），而非仅回首页 `"/"`。"""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        s = expr.value.strip()
        s = re.sub(r"^https?://[^/]+", "", s)
        return s not in ("", "/")
    return True


def _count_effective_statements(fn_node: ast.AsyncFunctionDef | ast.FunctionDef) -> int:
    """统计函数体有效语句数（排除 docstring、纯 import 与 pass）。"""
    count = 0
    for idx, stmt in enumerate(fn_node.body):
        if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        count += 1
    return count


def _workflow_ops(fn, known):
    """Keep control-flow signals local so a wrapper cannot inherit the exemption."""
    tags = set()
    for arg in [*fn.args.args, *fn.args.kwonlyargs]:
        if arg.annotation:
            for name in ast.walk(arg.annotation):
                if isinstance(name, ast.Name) and name.id.lower() in {"dict", "list", "set", "tuple"}:
                    tags.add("input:" + name.id.lower())
    outputs = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.DictComp,
                             ast.SetComp, ast.GeneratorExp)):
            if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                   and c.func.id in known for c in ast.walk(node)):
                tags.add("flow:batch_skill")
        if isinstance(node, ast.Assign) and any(
            isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in known
            for c in ast.walk(node.value)
        ):
            outputs.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if isinstance(node, ast.If) and any(isinstance(child, (ast.Continue, ast.Break)) or
                (isinstance(child, ast.Attribute) and child.attr in {"goto", "go_back"})
                for child in ast.walk(node)):
            tags.add("flow:conditional_backtrack")
        if isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name) and node.func.id == "sorted" or
            isinstance(node.func, ast.Attribute) and node.func.attr == "sort"
        ):
            tags.add("flow:rank")
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.IfExp, ast.Assert, ast.Compare)):
            test = node if isinstance(node, ast.Compare) else node.test
            if any((isinstance(c, ast.Name) and c.id in outputs) or
                   (isinstance(c, ast.Await) and isinstance(c.value, ast.Call)
                    and isinstance(c.value.func, ast.Name) and c.value.func.id in known)
                   for c in ast.walk(test)):
                tags.add("flow:post_check")
    return tags


def extract_ast_fingerprint(
    fn_node: ast.AsyncFunctionDef | ast.FunctionDef,
    verified_skill_names: set[str] | None = None,
    skill_sources: dict[str, str] | None = None,
) -> SkillAstFingerprint:
    """通过 AST 提取技能函数的操作指纹（零 LLM 成本）。"""
    known_skills = verified_skill_names or set()
    business_params = [a.arg for a in fn_node.args.args if a.arg != "page"]
    docstring = ast.get_docstring(fn_node) or ""
    signature = _format_signature(fn_node)
    effective_stmts = _count_effective_statements(fn_node)

    has_interaction = False
    url_patterns: set[str] = set()
    op_tokens = _workflow_ops(fn_node, known_skills)
    called_verified: set[str] = set()

    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            callee = node.func.id
            if callee in known_skills and callee != fn_node.name:
                called_verified.add(callee)
                op_tokens.add(f"call:{callee}")
        elif isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in _INTERACTIVE_METHODS:
                has_interaction = True
                op_tokens.update({f"act:{attr}", "effect:mutate"})
            elif attr in _OBSERVATION_METHODS:
                op_tokens.add(f"obs:{attr}")
            elif attr == "goto":
                op_tokens.add("act:goto")
                if node.args:
                    if _is_dynamic_goto_arg(node.args[0]):
                        has_interaction = True
                    for pat in _extract_url_paths_from_expr(node.args[0]):
                        url_patterns.add(pat)
                        op_tokens.add(f"url:{pat}")
            elif attr in _LOCATOR_METHODS:
                role_tag = attr
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    role_tag = f"{attr}:{node.args[0].value.strip().lower()}"
                op_tokens.add(f"loc:{role_tag}")
                for kw in node.keywords:
                    if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        op_tokens.add(f"name:{kw.value.value.strip().lower()[:32]}")

    if skill_sources is not None:
        expanded: set[str] = set()
        visited: set[str] = set()
        active: set[str] = set()

        def expand(name: str, root: ast.AST) -> None:
            if name in active:
                raise ValueError(f"Circular novelty dependency at {name}")
            if name in visited:
                return
            active.add(name)
            direct = extract_ast_fingerprint(root, set(skill_sources))
            expanded.update(token for token in direct.op_tokens if not token.startswith("call:"))
            if name.startswith("prim_"):
                expanded.add(f"prim:{name}")
            for callee in sorted(direct.called_verified_skills):
                expand(callee, ast.parse(skill_sources[callee]).body[0])
            active.remove(name)
            visited.add(name)

        expand(fn_node.name, fn_node)
        op_tokens = expanded

    return SkillAstFingerprint(
        name=fn_node.name,
        signature=signature,
        docstring=docstring,
        business_params=business_params,
        effective_stmt_count=effective_stmts,
        has_interaction=has_interaction,
        url_patterns=url_patterns,
        op_tokens=op_tokens,
        called_verified_skills=called_verified,
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


class NoveltyGate:
    """探索期边际增益与去重门控（Layer 1 价值过滤 + Layer 2 双模态融合去重）。"""

    def __init__(
        self,
        dup_threshold: float = 0.65,
        semantic_weight: float = 0.60,
        structural_weight: float = 0.40,
        dense_backend: DenseEncoderBackend | None = None,
    ) -> None:
        self.dup_threshold = dup_threshold
        self.semantic_weight = semantic_weight
        self.structural_weight = structural_weight
        self._dense_backend: DenseEncoderBackend = dense_backend or FastEmbedDenseBackend()

    async def review_high_similarity(self, decisions, candidate_code, verified_functions, lm):
        from skillweaver.util import J
        from skillweaver.evolution.novelty_validation import validate_capability_case

        existing = {fn["name"]: fn for fn in verified_functions}
        candidates = {
            n.name: ast.get_source_segment(candidate_code, n)
            for n in ast.parse(candidate_code).body if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))
        }
        for decision in decisions:
            if decision.decision != "BLOCK_DUPLICATE":
                continue
            nearest = decision.nearest_skills
            review_names = set(nearest)
            pending = list(nearest)
            while pending:
                source = existing[pending.pop()]["source"]
                for call in ast.walk(ast.parse(source)):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                        name = call.func.id
                        if name in existing and name not in review_names:
                            review_names.add(name)
                            pending.append(name)
            review_library = {name: existing[name] for name in sorted(review_names)}
            # Include dependency implementations, so composition benefits can be assessed.
            prompt = (
                "Compare this candidate with the nearest existing skills and their available implementation library. "
                "The caller uses Function Calling. Replacing two or more tool decisions with one call "
                "that verifies final state can justify a composite even without new DOM operations. "
                "Consider batch selection, budget ranking and conditional backtracking. "
                "Do not assume the caller can write a Python loop. "
                "Recommend adding ONLY for a concrete uncovered capability or measurable composition benefit. "
                "Capacity, naming differences, calling two skills, or documentation changes are insufficient. "
                "Otherwise recommend reuse/split and return add=false. "
                "For add=true provide at least one executable distinguishing test. Each case must include "
                "difference (specific benefit), args (candidate keyword args excluding page), "
                "setup_code (one async def setup(page), restoring the SAME initial state before each run), "
                "baseline_code (one async def baseline(page), exactly return await closest_skill(page, ...) using ONLY the first tool listed in Nearest, no additional logic), "
                "verifier_code (one async def verify(page, result), returning a bool from objective output/DOM checks). "
                "The SAME verifier must pass for the candidate and fail for the old solution. "
                "Check actual final state or shared output, not differences in result schema. "
                "Do not return constant verdicts even in branches. "
                "Avoid purchases or other irreversible side effects unless setup can reset all affected state. "
                "Do not deliberately cripple the baseline or hardcode answers. "
                "Return review as a JSON string with add:boolean, rationale:string, cases:list.\n"
                f"Candidate:\n{candidates[decision.skill_name]}\nNearest: {nearest}\n"
                f"Existing library:\n{json.dumps(review_library, ensure_ascii=False)}"
            )
            messages = [{"role": "user", "content": prompt}]
            for attempt in range(2):
                response = await lm(messages, json_schema=J.struct(review=J.string()),
                                    key="novelty_capability_review")
                try:
                    review = json.loads(response["review"])
                    if not isinstance(review, dict):
                        raise ValueError("Novelty review must be a JSON object.")
                    decision.review_rationale = str(review.get("rationale", ""))
                    if review.get("add") is not True:
                        break
                    cases = review.get("cases")
                    if not decision.review_rationale.strip() or not isinstance(cases, list) or not cases:
                        raise ValueError("Provide rationale and distinguishing verification cases.")
                    for case in cases:
                        validate_capability_case(case, {nearest[0]: existing[nearest[0]]["source"]})
                    decision.decision = "REQUIRE_REPLAY"
                    decision.passed = True
                    decision.reason = decision.review_rationale
                    decision.verification_cases = cases
                    break
                except (ValueError, KeyError, TypeError, SyntaxError) as exc:
                    if attempt:
                        decision.retry_guidance += f" Invalid novelty evidence: {exc}"
                        break
                    messages = [*messages, {"role": "assistant", "content": json.dumps(response)},
                                {"role": "user", "content": f"Correct the evidence and return the full review. Error: {exc}"}]
        return decisions

    def evaluate_module(
        self,
        candidate_code: str,
        existing_verified_functions: Sequence[dict[str, Any]],
    ) -> list[NoveltyDecision]:
        """对候选代码中的每个新函数执行边际增益与去重门控。"""
        if not (candidate_code or "").strip():
            return []

        try:
            cand_tree = ast.parse(candidate_code)
        except SyntaxError:
            return []

        cand_lines = candidate_code.splitlines()
        verified_map: dict[str, dict[str, Any]] = {}
        verified_fps: dict[str, SkillAstFingerprint] = {}
        verified_sem_docs: dict[str, str] = {}
        verified_layers: dict[str, SkillLayer] = {}
        verified_names = {str(f.get("name", "")) for f in existing_verified_functions if f.get("name")}
        cand_names = {
            n.name
            for n in cand_tree.body
            if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))
        }
        all_known_names = verified_names | cand_names
        # 记录被同批次候选函数（如 Layer 1 Composite）实际调用的同批原语，避免被误判为孤立零参废壳
        called_by_cand_siblings: set[str] = set()
        for cn in cand_tree.body:
            if isinstance(cn, (ast.AsyncFunctionDef, ast.FunctionDef)):
                for sub in ast.walk(cn):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id in cand_names
                        and sub.func.id != cn.name
                    ):
                        called_by_cand_siblings.add(sub.func.id)

        for fn in existing_verified_functions:
            fname = str(fn.get("name") or "")
            fsrc = str(fn.get("source") or "")
            if not fname or not fsrc.strip():
                continue
            verified_map[fname] = fn
            try:
                ftree = ast.parse(fsrc)
                fnode = next(
                    (n for n in ftree.body if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))),
                    None,
                )
                if fnode is not None:
                    verified_fps[fname] = extract_ast_fingerprint(fnode, verified_names)
                    verified_layers[fname] = infer_skill_layer(fnode, verified_names)
            except SyntaxError:
                pass
            verified_sem_docs[fname] = build_skill_semantic_doc(fn)

        verified_sources = {name: fn["source"] for name, fn in verified_map.items()}
        candidate_sources = {
            n.name: ast.get_source_segment(candidate_code, n)
            for n in cand_tree.body if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))
        }
        expanded_sources = {**verified_sources, **candidate_sources}
        for name, fn in verified_map.items():
            verified_fps[name] = extract_ast_fingerprint(
                ast.parse(fn["source"]).body[0], verified_names, verified_sources
            )

        known_atomic_names = {n for n, lyr in verified_layers.items() if lyr == "atomic"}

        # 预编码已有技能语义向量（一次批量编码）
        ordered_verified_names = list(verified_fps.keys())
        verified_vecs = (
            self._dense_backend.embed_texts([verified_sem_docs[n] for n in ordered_verified_names])
            if ordered_verified_names
            else np.zeros((0, 1), dtype=np.float32)
        )

        decisions: list[NoveltyDecision] = []
        for node in cand_tree.body:
            if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
                continue

            fn_src = "\n".join(
                cand_lines[(node.lineno or 1) - 1 : (node.end_lineno or len(cand_lines))]
            )
            cand_layer = infer_skill_layer(node, all_known_names)
            if conflict := layer_conflict(node, all_known_names):
                decisions.append(NoveltyDecision(node.name, "BLOCK_RESPONSIBILITY", False,
                                                 reason=conflict, retry_guidance=conflict))
                continue

            # 豁免规则 1：同名函数属于原地升级（v1 -> v2），校验单一职责 + 分层容量防膨胀后交给 ReplayGate
            if node.name in verified_map:
                old = ast.parse(verified_map[node.name]["source"]).body[0]
                violations = check_single_responsibility(node, old)
                if violations:
                    decisions.append(
                        NoveltyDecision(
                            skill_name=node.name,
                            decision="BLOCK_RESPONSIBILITY",
                            passed=False,
                            reason=violations[0],
                            retry_guidance=violations[0],
                        )
                    )
                    continue
                bloat_violations = check_layered_budget(
                    node,
                    layer=cand_layer,
                    known_atomic_names=known_atomic_names - {node.name},
                    previous=old,
                )
                if bloat_violations:
                    guidance = (
                        f"[NoveltyGate BLOCK_BLOAT] {bloat_violations[0]} "
                        "Instead of expanding this function in-place past its layer budget, "
                        "extract reusable page operations into a compact `prim_*` Atomic Primitive "
                        "or create a separate focused Layer 1 Composite skill."
                    )
                    decisions.append(
                        NoveltyDecision(
                            skill_name=node.name,
                            decision="BLOCK_BLOAT",
                            passed=False,
                            matched_skill=node.name,
                            reason=bloat_violations[0],
                            retry_guidance=guidance,
                        )
                    )
                    continue
                decisions.append(
                    NoveltyDecision(
                        skill_name=node.name,
                        decision="ALLOW_UPGRADE",
                        passed=True,
                        matched_skill=node.name,
                        reason=f"In-place upgrade of existing Verified skill `{node.name}` ({cand_layer}); delegated to ReplayGate.",
                    )
                )
                continue

            fp = extract_ast_fingerprint(node, all_known_names, expanded_sources)

            # Layer 1A：拦截无业务参数 + 无交互动作 + 未组合已有技能 + 未被同批编排调用的寄生纯读废壳
            if (
                len(fp.business_params) == 0
                and not fp.has_interaction
                and len(fp.called_verified_skills) == 0
                and node.name not in called_by_cand_siblings
            ):
                guidance = (
                    f"[NoveltyGate BLOCK_LOW_VALUE] Candidate `{node.name}` takes no business parameters, "
                    "performs no browser interaction, and composes no existing skills (trivial read-only helper). "
                    "Such low-value helpers pollute Top-K retrieval without adding reusable capability. "
                    "Either: (A) upgrade an existing Verified skill in-place with backward-compatible defaults, "
                    "or (B) synthesize a genuinely parameterized interactive workflow, "
                    "or (C) return an empty `python_code` string (\"\") if this trajectory adds no new reusable capability."
                )
                decisions.append(
                    NoveltyDecision(
                        skill_name=node.name,
                        decision="BLOCK_LOW_VALUE",
                        passed=False,
                        reason="Zero-parameter read-only helper with no browser interaction or skill composition.",
                        retry_guidance=guidance,
                    )
                )
                continue

            # Layer 1B：拦截单行薄套壳（有效语句 <= 3 且仅无交互透传调用 1 个已有技能）
            if (
                fp.effective_stmt_count <= 3
                and len(fp.called_verified_skills) == 1
                and not fp.has_interaction
                and not _workflow_ops(node, all_known_names).intersection(
                    {"flow:batch_skill", "flow:post_check", "flow:rank", "flow:conditional_backtrack"})
            ):
                wrapped = next(iter(fp.called_verified_skills))
                wrapped_sig = verified_fps[wrapped].signature if wrapped in verified_fps else wrapped
                guidance = (
                    f"[NoveltyGate BLOCK_LOW_VALUE] Candidate `{node.name}` is a thin wrapper "
                    f"({fp.effective_stmt_count} statements, no extra browser interaction) around existing "
                    f"Verified skill `{wrapped_sig}`. Do NOT create a wrapper alias. "
                    f"Either: (A) upgrade `{wrapped}` in-place with optional parameters, "
                    "or (B) return an empty `python_code` string (\"\") if no new capability is needed."
                )
                decisions.append(
                    NoveltyDecision(
                        skill_name=node.name,
                        decision="BLOCK_LOW_VALUE",
                        passed=False,
                        matched_skill=wrapped,
                        matched_signature=wrapped_sig,
                        reason=f"Thin wrapper around existing skill `{wrapped}`.",
                        retry_guidance=guidance,
                    )
                )
                continue

            # 若尚无已有 Verified 技能，直接放行
            if not ordered_verified_names:
                decisions.append(
                    NoveltyDecision(
                        skill_name=node.name,
                        decision="ALLOW_NEW",
                        passed=True,
                        reason="First skill in library; no duplication possible.",
                    )
                )
                continue

            # Layer 2：双模态融合冗余度打分（0.6 * 语义余弦 + 0.4 * 操作指纹 Jaccard - 复合编排豁免）
            cand_dict = {
                "name": node.name,
                "args": generate_schema(node),
                "docstring": fp.docstring,
                "source": fn_src,
            }
            cand_vec = self._dense_backend.embed_texts([build_skill_semantic_doc(cand_dict)])[0]
            sem_sims = verified_vecs @ cand_vec

            best_s_dup = 0.0
            best_sem = 0.0
            best_jac = 0.0
            best_name = ""
            best_shared: list[str] = []
            same_layer_best_s_dup = 0.0
            same_layer_best_name = ""

            ranked_similarities = []
            for idx, vname in enumerate(ordered_verified_names):
                vfp = verified_fps[vname]
                sem = float(max(0.0, min(1.0, sem_sims[idx])))
                jac = _jaccard(fp.op_tokens, vfp.op_tokens)

                s_dup = max(
                    0.0,
                    min(1.0, self.semantic_weight * sem + self.structural_weight * jac),
                )
                ranked_similarities.append((s_dup, vname))
                if s_dup > best_s_dup:
                    best_s_dup = s_dup
                    best_sem = sem
                    best_jac = jac
                    best_name = vname
                    best_shared = sorted(fp.op_tokens & vfp.op_tokens)[:8]
                # 同层去重隔离：仅同层（atomic vs atomic, composite vs composite）触发冗余拦截
                if verified_layers.get(vname, "atomic") == cand_layer and s_dup > same_layer_best_s_dup:
                    same_layer_best_s_dup = s_dup
                    same_layer_best_name = vname

            best_sig = verified_fps[best_name].signature if best_name in verified_fps else best_name

            block_target = same_layer_best_name
            if same_layer_best_s_dup < self.dup_threshold:
                decisions.append(
                    NoveltyDecision(
                        skill_name=node.name,
                        decision="ALLOW_NEW",
                        passed=True,
                        s_dup=round(best_s_dup, 4),
                        semantic_sim=round(best_sem, 4),
                        structural_jaccard=round(best_jac, 4),
                        composition_bonus=0.0,
                        matched_skill=best_name,
                        matched_signature=best_sig,
                        shared_ops=best_shared,
                        reason=(
                            f"Novelty check passed (layer={cand_layer}, same_layer_S_dup={same_layer_best_s_dup:.3f} "
                            f"< {self.dup_threshold:.2f}, nearest=`{best_name}`)."
                        ),
                    )
                )
            else:
                best_name = block_target
                best_sig = verified_fps[best_name].signature
                best_s_dup = same_layer_best_s_dup
                idx = ordered_verified_names.index(best_name)
                vfp = verified_fps[best_name]
                best_sem = float(max(0.0, min(1.0, sem_sims[idx])))
                best_jac = _jaccard(fp.op_tokens, vfp.op_tokens)
                best_shared = sorted(fp.op_tokens & vfp.op_tokens)[:8]
                guidance = (
                    f"[NoveltyGate BLOCK_DUPLICATE] Candidate `{node.name}` is highly redundant with existing "
                    f"Verified skill `{best_sig}` "
                    f"(S_dup={best_s_dup:.3f} >= {self.dup_threshold:.2f}: "
                    f"semantic={best_sem:.2f}, structural_jaccard={best_jac:.2f}, "
                    f"shared_ops={best_shared}). "
                    "Reuse existing skills or split responsibilities into focused primitives. "
                    "Do not force an oversized in-place upgrade. A separate skill requires concrete capability "
                    "evidence and a distinguishing ReplayGate case. Return empty python_code if no new capability exists."
                )
                decisions.append(
                    NoveltyDecision(
                        skill_name=node.name,
                        decision="BLOCK_DUPLICATE",
                        passed=False,
                        nearest_skills=[best_name] + [name for _, name in sorted(ranked_similarities, reverse=True)
                                                           if name != best_name][:2],
                        s_dup=round(best_s_dup, 4),
                        semantic_sim=round(best_sem, 4),
                        structural_jaccard=round(best_jac, 4),
                        composition_bonus=0.0,
                        matched_skill=best_name,
                        matched_signature=best_sig,
                        shared_ops=best_shared,
                        reason=(
                            f"Redundant with existing Verified skill `{best_name}` "
                            f"(S_dup={best_s_dup:.3f} >= {self.dup_threshold:.2f})."
                        ),
                        retry_guidance=guidance,
                    )
                )

        return decisions
