"""Executable capability differences proposed during novelty review."""

import ast
import copy
import inspect
from typing import Any


def _function(source: str, parameters: list[str]) -> ast.AsyncFunctionDef:
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.AsyncFunctionDef):
        raise ValueError("Evidence code must contain exactly one async function.")
    fn = tree.body[0]
    if [arg.arg for arg in fn.args.args] != parameters or fn.decorator_list:
        raise ValueError(f"Evidence function requires parameters {parameters}.")
    if fn.args.defaults or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs:
        raise ValueError("Evidence functions cannot use variadic or extra parameters.")
    return fn


def validate_capability_case(case: dict[str, Any], verified_names: set[str] | dict[str, str]) -> None:
    if not isinstance(case, dict) or not isinstance(case.get("args"), dict):
        raise ValueError("Evidence must contain candidate args.")
    if "page" in case["args"] or not isinstance(case.get("difference"), str) or not case["difference"].strip():
        raise ValueError("Evidence must describe the capability difference and omit page from args.")
    _function(case["setup_code"], ["page"])
    baseline = _function(case["baseline_code"], ["page"])
    verifier = _function(case["verifier_code"], ["page", "result"])
    # One Function Calling decision. A Python loop would give the baseline a
    # capability the Student does not have in a single scalar tool call.
    body = baseline.body[1:] if ast.get_docstring(baseline) is not None else baseline.body
    if (len(body) != 1 or not isinstance(body[0], ast.Return)
            or not isinstance(body[0].value, ast.Await)):
        raise ValueError("Baseline must directly return await nearest_skill(page, ...)")
    call = body[0].value.value
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.func.id not in verified_names or not call.args
            or not isinstance(call.args[0], ast.Name) or call.args[0].id != "page"):
        raise ValueError("Baseline must invoke one nearest verified tool with page first")
    for arg in [*call.args[1:], *(kw.value for kw in call.keywords)]:
        ast.literal_eval(arg)
    if isinstance(verified_names, dict):
        fn = ast.parse(verified_names[call.func.id]).body[0]
        parameters = []
        positional = [*fn.args.posonlyargs, *fn.args.args]
        first_default = len(positional) - len(fn.args.defaults)
        for idx, arg in enumerate(positional):
            parameters.append(inspect.Parameter(
                arg.arg, inspect.Parameter.POSITIONAL_ONLY if idx < len(fn.args.posonlyargs)
                else inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None if idx >= first_default else inspect.Parameter.empty,
            ))
        if fn.args.vararg:
            parameters.append(inspect.Parameter(fn.args.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
        for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            parameters.append(inspect.Parameter(
                arg.arg, inspect.Parameter.KEYWORD_ONLY,
                default=None if default is not None else inspect.Parameter.empty,
            ))
        if fn.args.kwarg:
            parameters.append(inspect.Parameter(fn.args.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
            raise ValueError("Baseline skill arguments must be explicit for signature validation.")
        try:
            inspect.Signature(parameters).bind(
                *[None for _ in call.args], **{kw.arg: None for kw in call.keywords}
            )
        except TypeError as exc:
            raise ValueError(f"Invalid old-solution call to {call.func.id}: {exc}") from exc
    for fn in (baseline, verifier):
        if not any(isinstance(node, ast.Return) for node in ast.walk(fn)):
            raise ValueError("Baseline and verifier require return values.")
    if not any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
               and node.id in {"result", "page"} for node in ast.walk(verifier)):
        raise ValueError("Verifier must check actual output or page state.")
    if any(isinstance(node, ast.Return) and isinstance(node.value, ast.Constant)
           for node in ast.walk(verifier)):
        raise ValueError("Verifier cannot return a hardcoded verdict.")


def _renamed(source: str, name: str, parameters: list[str]) -> str:
    fn = copy.deepcopy(_function(source, parameters))
    fn.name = name
    return ast.unparse(fn)


async def compare_capability(executor, candidate_module: str, baseline_module: str,
                             candidate_name: str, case: dict, *, metrics=None) -> tuple[bool, str, str]:
    """Require candidate success and old-solution failure under the same check."""
    setup = _renamed(case["setup_code"], "__novelty_setup", ["page"])
    baseline = _renamed(case["baseline_code"], "__novelty_baseline", ["page"])
    verifier = _renamed(case["verifier_code"], "__novelty_verify", ["page", "result"])

    async def run(module: str, call: str):
        # Setup exceptions propagate, so an invalid fixture never proves novelty.
        wrapper = (
            "async def __novelty_case(page):\n"
            "    await __novelty_setup(page)\n"
            f"    result = await {call}\n"
            "    verdict = await __novelty_verify(page, result)\n"
            "    return {'verified': verdict is True, 'valid_verdict': type(verdict) is bool}\n"
        )
        return await executor("\n\n".join([module, setup, baseline, verifier, wrapper]),
                              "__novelty_case", {})

    candidate = await run(candidate_module, f"{candidate_name}(page, **{case['args']!r})")
    old = await run(baseline_module, "__novelty_baseline(page)")
    for label, outcome in (("candidate", candidate), ("baseline", old)):
        if outcome.get("exception") is not None or outcome.get("recovery_count", 0):
            return False, f"{label} comparison setup/execution failed", repr(outcome)
        receipt = outcome.get("output")
        if not isinstance(receipt, dict) or receipt.get("valid_verdict") is not True:
            return False, f"{label} verifier did not produce a boolean", repr(outcome)
    if metrics is not None:
        # Count Student decisions, never DOM actions or setup/verifier calls.
        metrics.update(candidate_steps=1, baseline_steps=1,
                       candidate_success=candidate["output"]["verified"],
                       baseline_success=old["output"]["verified"])
    passed = candidate["output"]["verified"] is True and old["output"]["verified"] is False
    return passed, ("Capability difference verified" if passed else
                    "Candidate must pass the verifier and the old solution must fail it"), repr({
                        "candidate": candidate["output"], "baseline": old["output"]
                    })
