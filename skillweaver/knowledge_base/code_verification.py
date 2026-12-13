import ast
import re

from skillweaver.knowledge_base.skill_card import (
    ATOMIC_PREFIX,
    check_layered_budget,
    check_single_responsibility,
    extract_skill_dependencies,
    infer_skill_layer,
    layer_conflict,
    topological_sort_skills,
)

import astor

from skillweaver.knowledge_base.generate_schema import generate_schema
from skillweaver.knowledge_base.type_checking import find_type_errors

_EXPLICIT_ATOMIC_DOC_RE = re.compile(
    r"(?im)^\s*(?:layer\s*[:：]\s*atomic\b|preconditions?\s*[:：])"
)


def _has_goto_in_call_chain(
    fn_name: str,
    fn_sources: dict[str, str],
    fn_deps: dict[str, list[str]],
    visited: set[str] | None = None,
) -> bool:
    seen = visited if visited is not None else set()
    if fn_name in seen or fn_name not in fn_sources:
        return False
    seen.add(fn_name)
    if "await page.goto(" in fn_sources[fn_name]:
        return True
    for dep in fn_deps.get(fn_name, ()):
        if _has_goto_in_call_chain(dep, fn_sources, fn_deps, seen):
            return True
    return False


def _is_correct_syntax(code: str) -> list[str]:
    try:
        ast.parse(code)
        return []
    except SyntaxError as e:
        return ["SyntaxError: " + str(e)]


def _check_params(fn: ast.AsyncFunctionDef) -> list[str]:
    if len(fn.args.args) == 0 or fn.args.args[0].arg != "page":
        return [f"{fn.name}: The first parameter of your function must be `page`."]

    violations: list[str] = []

    try:
        generate_schema(fn)
    except ValueError as e:
        violations.append(
            f"{fn.name}: Only `str`, `int`, `float`, `bool`, `list[...]`, and `dict[str, str]` annotations are permitted. Received invalid annotation: {e}"
        )

    for p in fn.args.args:
        if p.arg.endswith("_id"):
            violations.append(
                f"{fn.name}, argument {p.arg}: Parameter names should not end with `_id`. This is too 'under-the-hood' - prefer to use information that is readily available to the human user."
            )

    return violations


def check_unused_parameters(fn: ast.AsyncFunctionDef) -> list[str]:
    """AST 参数覆盖检查：确保函数签名中声明的所有业务参数在函数体内均被实际使用。

    直接根治 SkillWeaver 论文中的经典残次品 Bug（定义了过滤/备注参数却未写入表单逻辑）。
    """
    declared: list[str] = []
    for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        if arg.arg != "page" and not arg.arg.startswith("_"):
            declared.append(arg.arg)
    if fn.args.vararg and not fn.args.vararg.arg.startswith("_"):
        declared.append(fn.args.vararg.arg)
    if fn.args.kwarg and not fn.args.kwarg.arg.startswith("_"):
        declared.append(fn.args.kwarg.arg)

    if not declared:
        return []

    # 跳过首条 docstring 表达式，仅扫描函数体中实际被读取（ast.Load）的变量名
    body_stmts = fn.body
    if (
        body_stmts
        and isinstance(body_stmts[0], ast.Expr)
        and isinstance(body_stmts[0].value, ast.Constant)
        and isinstance(body_stmts[0].value.value, str)
    ):
        body_stmts = body_stmts[1:]

    loaded_names: set[str] = set()
    for stmt in body_stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded_names.add(node.id)

    unused = [p for p in declared if p not in loaded_names]
    if not unused:
        return []
    return [
        f"{fn.name}: Unused parameter(s) detected: {', '.join(unused)}. "
        "Every declared parameter MUST be actually used inside the function body (or removed from the signature)."
    ]


def check_return_receipt(fn: ast.AsyncFunctionDef) -> list[str]:
    """AST 返回回执检查：确保每个 Skill 至少有一条显式非 None 的 return 语句。

    直接根治“坑 5（无回执技能导致的静默执行盲区）”：调用方拿到明确返回值后，
    不会因 stdout/result 为空而怀疑未保存并重复点击。
    """
    has_non_none_return = False

    def _visit(node: ast.AST) -> None:
        nonlocal has_non_none_return
        if has_non_none_return:
            return
        # 不把嵌套内部函数的 return 错算作外层 Skill 的返回值
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            return
        if isinstance(node, ast.Return):
            if node.value is not None and not (
                isinstance(node.value, ast.Constant) and node.value.value is None
            ):
                has_non_none_return = True
                return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in fn.body:
        _visit(stmt)

    if has_non_none_return:
        return []
    return [
        f"{fn.name}: Missing observable return receipt. "
        "Every skill MUST explicitly `return` a non-None confirmation value (e.g., updated row text, status dict, or retrieved list) "
        "so callers can verify persistence without repeating actions."
    ]


def check_code(
    code: str,
    context: str,
    enforce_quality_gates: bool = True,
    run_type_check: bool = True,
) -> list[str]:
    """
    Returns a list of strings describing errors in the code.
    """

    if syntax_violations_ := _is_correct_syntax(code):
        return syntax_violations_

    violations: list[str] = []

    tree = ast.parse(code)

    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            violations.append(
                "You must check for errors proactively (i.e. using await locator.count(), etc.). You cannot just create a global try/catch block to avoid your code breaking. You should clearly describe in the function documentation what initial UI state the website should be in before calling."
            )
        elif isinstance(node, ast.While):
            violations.append(
                "You should not use `while` loops in your code. This is because `while` loops can easily lead to infinite loops, which can be difficult to debug."
            )

    # 解析已有技能上下文与候选模块中的全部函数，构建分层视图与 DAG
    existing_fns: dict[str, ast.AsyncFunctionDef] = {}
    try:
        ctx_tree = ast.parse(context or "")
        for n in ctx_tree.body:
            if isinstance(n, ast.AsyncFunctionDef):
                existing_fns[n.name] = n
    except SyntaxError:
        pass

    cand_fns: dict[str, ast.AsyncFunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
    }
    all_fn_nodes: dict[str, ast.AsyncFunctionDef] = {**existing_fns, **cand_fns}
    all_known_names = set(all_fn_nodes.keys())
    all_fn_sources = {name: astor.to_source(node) for name, node in all_fn_nodes.items()}
    all_fn_layers = {
        name: infer_skill_layer(node, all_known_names)
        for name, node in all_fn_nodes.items()
    }
    all_fn_deps = {
        name: extract_skill_dependencies(node, all_known_names)
        for name, node in all_fn_nodes.items()
    }
    known_atomics = {n for n, lyr in all_fn_layers.items() if lyr == "atomic"}

    # 检查技能依赖 DAG 是否存在环依赖（如 A -> B -> A）
    _, cycle_names = topological_sort_skills(all_fn_sources, explicit_layers=all_fn_layers)
    cand_cycles = [c for c in cycle_names if c in cand_fns]
    if cand_cycles:
        violations.append(
            f"Circular skill dependency detected involving: {', '.join(cand_cycles)}. "
            "Skills must form an acyclic DAG (Layer 1 Composite -> Layer 0 Atomic)."
        )

    for s in tree.body:
        if isinstance(s, ast.FunctionDef):
            violations.append("Only `async` functions are permitted: " + s.name)

        elif isinstance(s, ast.AsyncFunctionDef):
            if param_violations_ := _check_params(s):
                violations.extend(param_violations_)

            if s.name == "act":
                violations.append(
                    "Please rename your function to something other than `act`. `act` is a reserved function name."
                )

            # make sure there is a docstring
            doc = ast.get_docstring(s) or ""
            if not doc:
                violations.append(
                    f"Please include a docstring for your function `{s.name}`."
                )
            else:
                non_docstring_statements = s.body[1:]
                if len(non_docstring_statements) == 0:
                    violations.append("Empty function definition: " + s.name)

            layer = all_fn_layers.get(s.name, "atomic")
            # 分层 `page.goto()` 规则：
            # - Layer 0 页内原子原语（prim_* 或声明 Layer: atomic / Precondition:）允许无 goto；
            # - Layer 1 组合技能只要自身或依赖的 Atomic 原语调用链中包含 page.goto() 即通过。
            is_page_local_atomic = layer == "atomic" and (
                s.name.startswith(ATOMIC_PREFIX) or bool(_EXPLICIT_ATOMIC_DOC_RE.search(doc))
            )
            if conflict := layer_conflict(s, all_known_names):
                violations.append(conflict)
            local_workflow = (layer == "composite" and all_fn_deps[s.name]
                              and re.search(r"(?im)^\s*preconditions?\s*[:：][ \t]*\S", doc))
            if not (is_page_local_atomic or local_workflow) and not _has_goto_in_call_chain(
                s.name, all_fn_sources, all_fn_deps
            ):
                violations.append(
                    f"Please include an `await page.goto(url)` command (or call a navigation `prim_*` Atomic Primitive) "
                    f"in `{s.name}` so the browser starts from a deterministic state. "
                    "For page-local Atomic Primitives that operate on the current page, name them `prim_*` and document `Precondition:`."
                )

            if enforce_quality_gates:
                previous = existing_fns.get(s.name)
                violations.extend(check_single_responsibility(s, previous))
                violations.extend(
                    check_layered_budget(
                        s,
                        layer=layer,
                        known_atomic_names=known_atomics - {s.name},
                        previous=previous,
                    )
                )
                violations.extend(check_unused_parameters(s))
                violations.extend(check_return_receipt(s))

        else:
            violations.append(
                "Only `async` function definitions are permitted in your response. If you need to import something, place it *inside* the function body."
            )

    if ".locator(" in code or ".query_selector(" in code:
        violations.append(
            "Please use Accessibility Tree-centric selectors, like `page.get_by_role()`, `.nth()`, instead of the CSS-style selectors used in `.locator()`."
        )

    # Static analysis for type errors.
    if run_type_check:
        relevant_violations = find_type_errors(code, context)
        for message, rule, start_line, end_line in relevant_violations:
            violations.append(f"Type error: {message} ({rule}) at {start_line}:{end_line}")

    for a in ["click", "type", "fill", "hover", "wait_for_selector"]:
        if "page." + a in code:
            if a == "wait_for_selector":
                violations.append(
                    f"Please use `<locator>.wait_for()` instead of page.wait_for_`selector(selector)`."
                )
            else:
                violations.append(
                    f"Please use `<locator>.{a}()` instead of `page.{a}(selector)`."
                )

    return violations
