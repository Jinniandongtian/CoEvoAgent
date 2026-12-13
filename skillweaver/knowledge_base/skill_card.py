"""Deterministic caller and maintainer views of skill documentation & layered skill contracts."""

from __future__ import annotations

import ast
import inspect
import re
from typing import Iterable, Literal

SkillLayer = Literal["atomic", "composite"]

ATOMIC_PREFIX = "prim_"
ATOMIC_MAX_PARAMS = 4
ATOMIC_MAX_LINES = 80
COMPOSITE_MAX_PARAMS = 6
COMPOSITE_MAX_LINES = 100
COMPOSITE_MAX_DIRECT_DOM_CALLS = 2

_LAYER_TAG_RE = re.compile(r"(?im)^\s*layer\s*[:：]\s*(atomic|composite)\b")
_DIRECT_DOM_ACTION_METHODS = frozenset(
    {
        "click",
        "dblclick",
        "fill",
        "type",
        "press",
        "select_option",
        "hover",
        "check",
        "uncheck",
        "inner_text",
        "all_inner_texts",
        "text_content",
        "all_text_contents",
        "input_value",
        "get_attribute",
        "evaluate",
        "eval_on_selector",
        "eval_on_selector_all",
    }
)

CONTRACT = re.compile(r"^(parameters?|args|arguments|returns?|raises|preconditions?)(?:\b.*)?[:：]?$", re.I)
NOTES = re.compile(
    r"^(mechanics observed\b.*|usage log|unexpected\s*/\s*useful behavior|related skills|hotfix(?: history| records)?)[：:]?$",
    re.I,
)


def split_doc_sections(doc: str) -> tuple[list[tuple[str, str]], str]:
    """Keep section order and indentation, including contracts following notes."""
    sections = []
    current = []
    kind = "summary"
    for line in inspect.cleandoc(doc).splitlines():
        stripped = line.strip()
        heading = None
        # Argument descriptions and nested bullets are never section headings.
        if line == line.lstrip() and stripped:
            if NOTES.fullmatch(stripped):
                heading = "notes"
            elif CONTRACT.fullmatch(stripped):
                heading = "returns" if stripped.lower().startswith("return") else "contract"
            elif stripped.endswith(":") and not stripped.startswith(("-", "*")):
                heading = "other"
        if heading:
            if current:
                sections.append((kind, "\n".join(current).rstrip()))
            kind, current = heading, []
        current.append(line)
    if current:
        sections.append((kind, "\n".join(current).rstrip()))
    notes = "\n\n".join(text for kind, text in sections if kind == "notes")
    return sections, notes


def prune_docstring(doc: str, budget: int = 2500, summary_sentence: bool = False) -> str:
    sections, _ = split_doc_sections(doc)
    kept = [(kind, text) for kind, text in sections if kind != "notes"]
    if summary_sentence:
        kept = [
            (kind, re.split(r"(?<=[.!?])\s+", text.replace("\n", " "), maxsplit=1)[0]
             if kind == "summary" else text)
            for kind, text in kept
        ]
    result = "\n\n".join(text for _, text in kept)
    if len(result) <= budget:
        return result
    # Budget is soft. Never discard parameter names, sections, or return schemas.
    protected = sum(len(text) for kind, text in kept if kind == "returns")
    lines = sum(len(text.splitlines()) for kind, text in kept if kind != "returns")
    limit = max(80, (budget - protected) // max(lines, 1))
    return "\n\n".join(
        text if kind == "returns" else "\n".join(
            line if len(line) <= limit else line[:limit].rstrip() + " …"
            for line in text.splitlines()
        )
        for kind, text in kept
    )


def _compact_caller_returns(text: str, max_chars: int = 320, max_lines: int = 8) -> str:
    """将冗长的 Returns 文档压缩为紧凑契约视图，保留返回类型与全部顶层键名（避免调用方猜错 KeyError）。"""
    if len(text) <= max_chars:
        return text
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    if not lines:
        return text[:max_chars]

    key_re = re.compile(r"^(\s*)(?:[-*]\s+)?['\"]([a-zA-Z_]\w*)['\"]\s*(?::|\()")
    key_indents = [
        len(m.group(1))
        for line in lines[1:]
        if (m := key_re.match(line))
    ]
    top_indent = min(key_indents) if key_indents else None

    out: list[str] = [lines[0]]
    used = len(lines[0])
    shown_keys: set[str] = set()
    cutoff_idx: int | None = None
    for idx, line in enumerate(lines[1:], start=1):
        compact_line = line if len(line) <= 90 else line[:87].rstrip() + " …"
        if len(out) >= max_lines or used + len(compact_line) + 1 > max_chars:
            cutoff_idx = idx
            break
        m = key_re.match(line)
        if m:
            shown_keys.add(m.group(2))
        out.append(compact_line)
        used += len(compact_line) + 1

    if cutoff_idx is not None:
        omitted = len(lines) - cutoff_idx
        if omitted > 0:
            other_keys: list[str] = []
            for line in lines[cutoff_idx:]:
                m = key_re.match(line)
                if not m:
                    continue
                if top_indent is not None and len(m.group(1)) > top_indent:
                    continue
                k = m.group(2)
                if k not in shown_keys and k not in other_keys:
                    other_keys.append(k)
            if other_keys:
                preview = ", ".join(repr(k) for k in other_keys[:8])
                if len(other_keys) > 8:
                    preview += ", …"
                out.append(f"  … (+{omitted} more return lines; other keys: {preview})")
            else:
                out.append(f"  … (+{omitted} more return lines)")
    return "\n".join(out)


def extract_arg_summaries(doc: str) -> dict[str, str]:
    """从 docstring 的 Args/Parameters 段落中确定性提取 {param_name: single_line_desc}。"""
    if not doc:
        return {}
    sections, _ = split_doc_sections(doc)
    args_text = ""
    for kind, text in sections:
        if kind == "contract":
            head = text.splitlines()[0].strip().lower()
            if head.startswith(("arg", "param")):
                args_text = text
                break
    if not args_text:
        return {}
    body_lines = [l.rstrip() for l in args_text.splitlines()[1:] if l.strip()]
    if not body_lines:
        return {}
    # 识别每个参数项起始行所处的最小缩进层级（如 4 空格或 2 空格）
    entry_re = re.compile(r"^(\s*)([a-zA-Z_]\w*)(?:\s*\(([^)]*)\))?\s*:\s*(.*)$")
    candidate_indents = [
        len(m.group(1))
        for line in body_lines
        if (m := entry_re.match(line))
    ]
    if not candidate_indents:
        return {}
    base_indent = min(candidate_indents)
    entries: dict[str, list[str]] = {}
    current_name: str | None = None
    for line in body_lines:
        m = entry_re.match(line)
        if m and len(m.group(1)) == base_indent:
            name = m.group(2)
            type_hint = (m.group(3) or "").strip()
            rest = (m.group(4) or "").strip()
            first = f"({type_hint}) {rest}".strip() if type_hint else rest
            current_name = name
            entries[current_name] = [first] if first else []
        elif current_name is not None:
            piece = line.strip()
            if piece.startswith(("*", "-")) and len(piece) > 1 and piece[1] == " ":
                piece = piece[2:].strip()
            if piece:
                entries[current_name].append(piece)
    return {
        name: re.sub(r"\s+", " ", " ".join(parts)).strip()
        for name, parts in entries.items()
    }


def _truncate_clean(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 12:
        return text[: max(1, limit - 1)].rstrip() + "…"
    cut = text[: limit - 1]
    if " " in cut[limit // 2 :]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _compact_caller_args(
    text: str,
    param_names: list[str] | None = None,
    max_chars: int = 440,
) -> str:
    """按参数逐项保留紧凑说明（跳过 page），绝不静默丢弃排在后面的参数。"""
    parsed = extract_arg_summaries(text)
    if not parsed:
        return _compact_caller_section(text, max_chars=max_chars, max_lines=8)
    ordered_names: list[str] = []
    if param_names:
        for p in param_names:
            if p != "page" and p in parsed and p not in ordered_names:
                ordered_names.append(p)
    for k in parsed:
        if k != "page" and k not in ordered_names:
            ordered_names.append(k)
    if not ordered_names:
        return _compact_caller_section(text, max_chars=max_chars, max_lines=8)

    heading = text.splitlines()[0].strip()
    n = len(ordered_names)
    # 给每个参数均分预算，同时确保总量不超过 max_chars
    overhead_per_item = 6  # "    " + ": "
    avail_total = max(120, max_chars - len(heading) - 2)
    per_item_total = max(28, avail_total // n)

    out_lines = [heading]
    for name in ordered_names:
        desc = parsed[name] or "see signature"
        desc_budget = max(18, per_item_total - len(name) - overhead_per_item)
        out_lines.append(f"    {name}: {_truncate_clean(desc, desc_budget)}")
    return "\n".join(out_lines)


def _extract_concrete_example(doc: str, fn_name: str, max_chars: int = 180) -> str | None:
    """从 docstring 的 Example/Examples 段落提取第一条真实调用示例，压缩为单行。"""
    if not doc or not fn_name:
        return None
    sections, _ = split_doc_sections(doc)
    for kind, text in sections:
        if kind != "other":
            continue
        head = text.splitlines()[0].strip().lower()
        if not head.startswith("example"):
            continue
        body_lines = text.splitlines()[1:]
        if not body_lines:
            continue
        # 找到包含 fn_name( 的调用表达式并匹配闭合括号
        start_idx = None
        for idx, line in enumerate(body_lines):
            if f"{fn_name}(" in line:
                start_idx = idx
                break
        if start_idx is None:
            continue
        collected: list[str] = []
        depth = 0
        started = False
        for line in body_lines[start_idx:]:
            stripped = line.strip()
            if not stripped:
                if started and depth <= 0:
                    break
                continue
            collected.append(stripped)
            for ch in stripped:
                if ch == "(":
                    depth += 1
                    started = True
                elif ch == ")":
                    depth -= 1
            if started and depth <= 0:
                break
        if not collected:
            continue
        snippet = re.sub(r"\s+", " ", " ".join(collected)).strip()
        snippet = re.sub(r"\(\s+", "(", snippet)
        snippet = re.sub(r"\s+\)", ")", snippet)
        snippet = re.sub(r",\s*\)", ")", snippet)
        # 去掉前缀赋值（如 "result = await foo(...)" -> "await foo(...)"）
        m = re.match(r"^[a-zA-Z_]\w*\s*=\s*(.+)$", snippet)
        if m and f"{fn_name}(" in m.group(1):
            snippet = m.group(1).strip()
        if len(snippet) <= max_chars:
            return snippet
        return _truncate_clean(snippet, max_chars)
    return None


def _compact_caller_section(text: str, max_chars: int = 240, max_lines: int = 6) -> str:
    if len(text) <= max_chars:
        return text
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    if not lines:
        return text[:max_chars]
    out: list[str] = [lines[0]]
    used = len(lines[0])
    for line in lines[1:]:
        compact_line = line if len(line) <= 90 else line[:87].rstrip() + " …"
        if len(out) >= max_lines or used + len(compact_line) + 1 > max_chars:
            break
        out.append(compact_line)
        used += len(compact_line) + 1
    return "\n".join(out)


def build_skill_views(source: str, caller_budget: int = 1050) -> tuple[str, str]:
    fn = next(n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    doc = ast.get_docstring(fn) or ""
    args = [a for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs] if a.arg != "page"]
    arg_names = [a.arg for a in args]
    sections, _ = split_doc_sections(doc)
    notes = "\n\n".join(text for kind, text in sections if kind in ("notes", "other"))
    caller_parts: list[str] = []
    for kind, text in sections:
        if kind == "summary":
            first_sent = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "), maxsplit=1)[0]
            caller_parts.append(first_sent[:180])
        elif kind == "returns":
            caller_parts.append(_compact_caller_returns(text))
        elif kind == "contract":
            head_low = text.splitlines()[0].strip().lower()
            if head_low.startswith("raise"):
                caller_parts.append(_compact_caller_section(text, max_chars=140, max_lines=3))
            elif head_low.startswith("precondition"):
                caller_parts.append(_compact_caller_section(text, max_chars=160, max_lines=3))
            elif head_low.startswith(("arg", "param")):
                caller_parts.append(_compact_caller_args(text, param_names=arg_names, max_chars=440))
            else:
                caller_parts.append(_compact_caller_section(text, max_chars=320, max_lines=8))
    caller_doc = "\n\n".join(p for p in caller_parts if p.strip())
    signature = f"{fn.name}({ast.unparse(fn.args)})"
    contract = prune_docstring(caller_doc, budget=caller_budget, summary_sentence=True)
    if not re.search(r"(?im)^(parameters?|args|arguments)\b", contract):
        contract += "\n\nParameters:\n" + "\n".join(
            f"  {arg.arg}: {ast.unparse(arg.annotation) if arg.annotation else 'see signature'}" for arg in args
        )
    if not re.search(r"(?im)^returns?\b", contract):
        contract += "\n\nReturns:\n  " + (ast.unparse(fn.returns) if fn.returns else "Unspecified by the skill author.")
    concrete_example = _extract_concrete_example(doc, fn.name)
    if concrete_example:
        example_line = f"Example: {concrete_example}"
    else:
        example = ", ".join(["page", *(f"{arg.arg}=<{arg.arg}>" for arg in args)])
        example_line = f"Example: {'await ' if isinstance(fn, ast.AsyncFunctionDef) else ''}{fn.name}({example})"
    return f"# Skill: {signature}\n{contract}\n{example_line}\n\n", notes


def skill_is_at_capacity(source: str) -> bool:
    fn = next(n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    args = [a for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs] if a.arg != "page"]
    return len(args) >= 6 or len(source.splitlines()) > 150 or len(source) > 12000


def check_single_responsibility(fn: ast.AsyncFunctionDef, previous: ast.AST | None = None) -> list[str]:
    """Reject newly introduced mode dispatch while allowing legacy code to be repaired."""
    doc = ast.get_docstring(fn) or ""
    previous_doc = ast.get_docstring(previous) or "" if previous else ""
    modes = set(re.findall(r"\bMODE\s*([123])\b", doc, re.I))
    old_modes = set(re.findall(r"\bMODE\s*([123])\b", previous_doc, re.I))
    params = {a.arg for a in [*fn.args.args, *fn.args.kwonlyargs]}
    old_params = {a.arg for a in [*previous.args.args, *previous.args.kwonlyargs]} if previous else set()
    if previous and fn.name == "prim_press_option" and "options" in params - old_params:
        old_order = [a.arg for a in previous.args.args]
        new_order = [a.arg for a in fn.args.args]
        required = set(new_order[:len(new_order) - len(fn.args.defaults)])
        required.update(a.arg for a,d in zip(fn.args.kwonlyargs,fn.args.kw_defaults) if d is None)
        if new_order[:len(old_order)] != old_order or required - {"page"}:
            return [f"{fn.name}: Preserve positional scalar arguments and default option_label, axis "
                    "and options so both legacy scalar calls and options-only calls work."]
    dispatch = (params - old_params) & {"mode", "operation", "return_type", "output_mode"}
    if (len(modes) >= 2 and modes - old_modes) or dispatch:
        return [f"{fn.name}: Single-responsibility violation. Preserve one return contract. "
                "Create a focused skill for a different workflow or return type instead of MODE 1/2/3 dispatch."]
    def return_shapes(node):
        shapes = set()

        def visit(part):
            if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                return
            if isinstance(part, ast.Return):
                value = part.value
                if isinstance(value, (ast.List, ast.ListComp)):
                    shapes.add("list")
                elif isinstance(value, (ast.Dict, ast.DictComp)):
                    shapes.add("dict")
                elif isinstance(value, ast.Tuple):
                    shapes.add("tuple")
                elif isinstance(value, ast.Constant) and value.value is not None:
                    shapes.add(type(value.value).__name__)
            for child in ast.iter_child_nodes(part):
                visit(child)

        for statement in node.body:
            visit(statement)
        return shapes

    if previous:
        old_shapes, new_shapes = return_shapes(previous), return_shapes(fn)
        if old_shapes and new_shapes - old_shapes:
            return [f"{fn.name}: In-place upgrade introduced a different return shape. "
                    "Keep the existing return contract and create a focused skill for the new result."]
    if previous and previous.returns and fn.returns and ast.dump(previous.returns) != ast.dump(fn.returns):
        return [f"{fn.name}: In-place upgrade changed the annotated return contract; create a focused skill instead."]
    return []


def _parse_single_fn(fn_or_source: ast.AST | str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    if isinstance(fn_or_source, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return fn_or_source
    tree = ast.parse(str(fn_or_source))
    return next(
        n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    )


def get_business_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [
        a.arg
        for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
        if a.arg != "page"
    ]


def count_function_code_lines(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """统计不含 Docstring 的函数体有效代码行数（避免写详尽文档被误判臃肿）。"""
    body = list(fn.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return 0
    first_line = getattr(body[0], "lineno", None)
    last_line = getattr(body[-1], "end_lineno", None) or getattr(body[-1], "lineno", None)
    if first_line is not None and last_line is not None and last_line >= first_line:
        return int(last_line - first_line + 1)
    return len(body)


def count_direct_dom_calls(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """统计函数体内直接调用 Playwright 底层 DOM 交互/提取方法的次数。"""
    count = 0
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _DIRECT_DOM_ACTION_METHODS
        ):
            count += 1
    return count


def extract_skill_dependencies(
    fn_or_source: ast.AST | str,
    known_skill_names: Iterable[str] = (),
) -> list[str]:
    """静态提取某技能直接调用的其它已有技能名列表（去重排序，不含自调用）。"""
    fn = _parse_single_fn(fn_or_source)
    known = set(known_skill_names)
    deps: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            callee = node.func.id
            if callee in known:
                deps.add(callee)
    return sorted(deps)


def infer_skill_layer(
    fn_or_source: ast.AST | str,
    known_skill_names: Iterable[str] = (),
) -> SkillLayer:
    """Skill dependencies take precedence over naming and documentation."""
    fn = _parse_single_fn(fn_or_source)
    if extract_skill_dependencies(fn, known_skill_names):
        return "composite"
    tag = _LAYER_TAG_RE.search(ast.get_docstring(fn) or "")
    return "composite" if tag and tag.group(1).lower() == "composite" else "atomic"


def layer_conflict(fn, known_skill_names):
    if not extract_skill_dependencies(fn, known_skill_names):
        return None
    tags = _LAYER_TAG_RE.findall(ast.get_docstring(fn) or "")
    if fn.name.startswith(ATOMIC_PREFIX) or any(t.lower() == "atomic" for t in tags):
        return (f"{fn.name} calls other skills. Rename without prim_ and declare Layer: composite. "
                "Document Precondition: for a workflow on the current page.")
    return None


def check_layered_budget(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    layer: SkillLayer,
    known_atomic_names: Iterable[str] = (),
    previous: ast.FunctionDef | ast.AsyncFunctionDef | None = None,
) -> list[str]:
    """分层体量与职责硬门禁（防原地升级与单体函数膨胀）：
    - Atomic 层：code_lines <= 80, business_params <= 4；
    - Composite 层：code_lines <= 100, business_params <= 6, direct_dom_calls <= 2；
    - 所有新增与升级函数均执行相同硬上限。
    """
    params = get_business_param_names(fn)
    code_lines = count_function_code_lines(fn)
    dom_calls = count_direct_dom_calls(fn)
    known_atomics = set(known_atomic_names)
    called_atomics = [d for d in extract_skill_dependencies(fn, known_atomics) if d in known_atomics]

    violations: list[str] = []
    if layer == "atomic":
        if len(params) > ATOMIC_MAX_PARAMS:
            violations.append(
                f"{fn.name} [Layer 0 Atomic]: Too many business parameters ({len(params)} > {ATOMIC_MAX_PARAMS}). "
                "Keep Atomic Primitives focused on a single UI/DOM capability, or compose a Layer 1 Composite skill."
            )
        if code_lines > ATOMIC_MAX_LINES:
            violations.append(
                f"{fn.name} [Layer 0 Atomic]: Function body too large ({code_lines} > {ATOMIC_MAX_LINES} code lines). "
                "Split multi-page logic into smaller `prim_*` Atomic Primitives and orchestrate them in a Composite skill."
            )
    else:
        if len(params) > COMPOSITE_MAX_PARAMS:
            violations.append(
                f"{fn.name} [Layer 1 Composite]: Too many business parameters ({len(params)} > {COMPOSITE_MAX_PARAMS}). "
                "Create a focused Composite workflow instead of cramming optional flags into one god-function."
            )
        if code_lines > COMPOSITE_MAX_LINES:
            violations.append(
                f"{fn.name} [Layer 1 Composite]: Function body too large ({code_lines} > {COMPOSITE_MAX_LINES} code lines). "
                "Extract reusable DOM/page parsing loops into Layer 0 `prim_*` Atomic Primitives."
            )
        if dom_calls > COMPOSITE_MAX_DIRECT_DOM_CALLS:
            violations.append(
                f"{fn.name} [Layer 1 Composite]: Too many direct Playwright DOM calls ({dom_calls} > {COMPOSITE_MAX_DIRECT_DOM_CALLS}). "
                "Composite workflows must orchestrate Layer 0 `prim_*` Atomic Primitives instead of repeating raw DOM scraping/clicking loops."
            )
        if known_atomics and not called_atomics and not extract_skill_dependencies(fn, known_atomics):
            # 若显式标为 Composite 且库中已有原子原语，提醒至少复用 1 个原语
            doc = ast.get_docstring(fn) or ""
            if _LAYER_TAG_RE.search(doc):
                violations.append(
                    f"{fn.name} [Layer 1 Composite]: Declared as `Layer: composite` but calls no Atomic Primitives. "
                    f"Reuse existing `prim_*` primitives ({sorted(known_atomics)[:5]}) or declare it as `Layer: atomic`."
                )

    return violations


def topological_sort_skills(
    sources_by_name: dict[str, str],
    explicit_layers: dict[str, SkillLayer] | None = None,
) -> tuple[list[str], list[str]]:
    """按技能依赖 DAG 拓扑排序（Layer 0 Atomic 在前、被依赖者在调用者之前）。

    Returns:
        (ordered_names, cycle_names): 无环时 cycle_names 为空；有环时返回成环节点列表。
    """
    names = list(sources_by_name.keys())
    known = set(names)
    layers: dict[str, SkillLayer] = {}
    deps_map: dict[str, set[str]] = {n: set() for n in names}
    rev_map: dict[str, set[str]] = {n: set() for n in names}

    for n, src in sources_by_name.items():
        try:
            fn = _parse_single_fn(src)
            layer = (explicit_layers or {}).get(n) or infer_skill_layer(fn, known)
            deps = set(extract_skill_dependencies(fn, known))
        except Exception:
            layer = (explicit_layers or {}).get(n) or (
                "atomic" if n.startswith(ATOMIC_PREFIX) else "composite"
            )
            deps = set()
        layers[n] = layer
        deps_map[n] = deps
        for d in deps:
            if d in rev_map:
                rev_map[d].add(n)

    in_degree = {n: len(deps_map[n]) for n in names}
    ready = sorted(
        [n for n, deg in in_degree.items() if deg == 0],
        key=lambda x: (0 if layers.get(x) == "atomic" else 1, x),
    )
    ordered: list[str] = []
    while ready:
        curr = ready.pop(0)
        ordered.append(curr)
        for nxt in rev_map[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda x: (0 if layers.get(x) == "atomic" else 1, x))

    cycles = sorted([n for n in names if n not in set(ordered)])
    return ordered, cycles
