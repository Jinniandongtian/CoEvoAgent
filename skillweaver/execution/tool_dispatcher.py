"""OpenAI tool contracts and sequential, safety-gated execution.

Only deterministic wrappers skip code-generation validation. Every browser action
still enters codegen_do, including telemetry, safety guards and locator recovery.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skillweaver.util.json_safe import dataclass_to_json_dict
from skillweaver.execution.receipt import classify_receipt
from skillweaver.execution.schema_guard import validate_skill_arguments
from skillweaver.knowledge_base.generate_schema import coerce_arguments_to_function_ast

META_NAMES = {
    "execute_playwright_code",
    "terminate_task",
    "run_skill_sequence",
    "defer_to_slow_path",
}


def object_schema(properties, required):
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def function_tool(name, description, parameters):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
            "strict": False,
        },
    }


def get_meta_tools(skill_names):
    text = {"type": "string"}
    return [
        function_tool(
            "execute_playwright_code",
            "Fallback for actions unsupported by retrieved skills. Use accessibility selectors and async def act(page).",
            object_schema(
                {"python_code": text, "reasoning": text}, ["python_code", "reasoning"]
            ),
        ),
        function_tool(
            "terminate_task",
            "Finish only after verifying the requested outcome.",
            object_schema(
                {"result": {"type": "string", "minLength": 1}, "reasoning": text},
                ["result", "reasoning"],
            ),
        ),
        function_tool(
            "run_skill_sequence",
            "Run 2-4 known skill calls sequentially in one round (e.g. size, color, buy). Use only grounded arguments; stops on failure or incomplete receipt. Never replay an executed prefix.",
            object_schema(
                {
                    "steps": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 4,
                        "items": object_schema(
                            {
                                "skill_name": {
                                    "type": "string",
                                    "enum": list(skill_names),
                                },
                                "arguments": {"type": "object"},
                            },
                            ["skill_name", "arguments"],
                        ),
                    }
                },
                ["steps"],
            ),
        ),
    ]


@dataclass
class ToolDispatchResult:
    tool_call_id: str
    name: str
    arguments: Any
    equivalent_python_code: str = ""
    execution_result: dict = field(default_factory=dict)
    receipt_class: str = "invalid"
    terminate_with_result: str = ""
    validation_error: str = ""

    def to_dict(self):
        return dataclass_to_json_dict(self)


def error_outcome(message):
    return {
        "output": None,
        "exception": {
            "type": "ToolValidationError",
            "args": [message],
            "traceback": "",
        },
        "stdout": "",
        "warnings": [],
        "recovery_results": [],
    }


class ToolDispatcher:
    def __init__(
        self,
        *,
        browser,
        knowledge_base,
        visible_functions,
        disabled_function_names,
        store_dir,
        lm=None,
        allow_recovery=False,
        safety_policy="audit",
        terminal_url_patterns=None,
        self_healer=None,
        task_id="",
        step=0,
        cooldown_skills: dict[str, str] | None = None,
    ):
        self.browser = browser
        self.kb = knowledge_base
        self.visible_names = {f["name"] for f in visible_functions} - META_NAMES
        self.disabled = disabled_function_names
        # Cooldown-blocked skills are enforced at dispatch time WITHOUT mutating
        # `self.tools()` so OpenAI Prefix KV-Cache stays byte-for-byte frozen!
        self.cooldown_skills: dict[str, str] = dict(cooldown_skills or {})
        self.store_dir = store_dir
        self.lm = lm
        self.allow_recovery = allow_recovery
        self.safety_policy = safety_policy
        self.terminal_url_patterns = terminal_url_patterns or []
        self.self_healer = self_healer
        self.task_id = task_id
        self.step = step
        self.counter = 0

    def tools(self):
        skills = self.kb.get_openai_tools(
            [{"name": n} for n in self.visible_names], self.disabled
        )
        names = [t["function"]["name"] for t in skills]
        # Empty enums are not legal schemas on several providers.
        return skills + [
            t
            for t in get_meta_tools(names)
            if names or t["function"]["name"] != "run_skill_sequence"
        ]

    def validate_skill(self, name, arguments):
        if name in self.cooldown_skills:
            raise ValueError(self.cooldown_skills[name])
        if (
            name not in self.visible_names
            or name in self.disabled
            or not self.kb.is_tested(name)
        ):
            raise ValueError(
                f"Skill {name!r} is not an enabled retrieved Verified skill"
            )
        fn = next((f for f in self.kb.get_functions() if f["name"] == name), None)
        if fn is None or not isinstance(arguments, dict):
            raise ValueError("Skill arguments must be a JSON object")
        node = next(
            n
            for n in ast.parse(fn["source"]).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        checked = validate_skill_arguments(
            fn["source"], coerce_arguments_to_function_ast(node, arguments)
        )
        if not checked.valid:
            raise ValueError("; ".join(checked.errors))
        return checked.validated_args

    @staticmethod
    def wrapper(name, args, synchronous=False, positional_only=()):
        call = ast.Call(
            func=ast.Name(id=name, ctx=ast.Load()),
            args=[ast.Name(id="page", ctx=ast.Load())]
            + [ast.parse(repr(args[k]), mode="eval").body for k in positional_only],
            keywords=[
                ast.keyword(arg=k, value=ast.parse(repr(v), mode="eval").body)
                for k, v in args.items()
                if k not in positional_only
            ],
        )
        return (
            "async def act(page):\n    return "
            + ("" if synchronous else "await ")
            + ast.unparse(call)
            + "\n"
        )

    def skill_wrapper(self, name, args):
        fn = next(f for f in self.kb.get_functions() if f["name"] == name)
        node = next(
            n
            for n in ast.parse(fn["source"]).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        positional_only = [a.arg for a in node.args.posonlyargs if a.arg != "page"]
        return self.wrapper(
            name, args, fn.get("is_synchronous", False), positional_only
        )

    @staticmethod
    def sequence_audit_code(codes):
        if not codes:
            return ""
        expressions = [
            ast.unparse(ast.parse(code).body[0].body[0].value) for code in codes
        ]
        return (
            "async def act(page):\n    results = []\n"
            + "".join(f"    results.append({expr})\n" for expr in expressions)
            + "    return results\n"
        )

    async def execute(self, code):
        from skillweaver.agent import codegen_do, offload_large_action_result

        self.counter += 1
        # A dispatcher exists per step; indices also distinguish batch subcalls.
        filename = str(Path(self.store_dir) / f"tool_{self.step}_{self.counter}.py")
        result = await codegen_do(
            browser=self.browser,
            knowledge_base=self.kb,
            code=code,
            filename=filename,
            disabled_function_names=self.disabled,
            allow_recovery=self.allow_recovery,
            recovery_lm=self.lm,
            safety_policy=self.safety_policy,
        )
        if self.self_healer and result.get("recovery_results"):
            try:
                events = self.self_healer.apply_recoveries(
                    result["recovery_results"],
                    task_id=self.task_id,
                    step=self.step,
                    disabled_function_names=self.disabled,
                )
                result["hotfix_events"] = [e.to_dict() for e in events]
            except Exception as exc:
                # Browser side effects already happened; keep the execution receipt.
                result.setdefault("warnings", []).append(
                    f"Self-healer failed after execution: {type(exc).__name__}: {exc}"
                )
        offload_large_action_result(
            result,
            store_dir=str(Path(self.store_dir) / "tool_outputs" / str(self.step)),
            step=self.counter,
        )
        return result

    async def dispatch(self, call):
        out = ToolDispatchResult(
            call.get("id", ""), call.get("name", ""), call.get("arguments")
        )
        try:
            args = out.arguments
            if not isinstance(args, dict):
                raise ValueError("Malformed JSON arguments: expected an object")
            if out.name == "terminate_task":
                if (
                    set(args) != {"result", "reasoning"}
                    or not isinstance(args["result"], str)
                    or not args["result"].strip()
                    or not isinstance(args["reasoning"], str)
                ):
                    raise ValueError(
                        "terminate_task requires nonempty result and reasoning strings"
                    )
                out.terminate_with_result = args["result"]
                out.receipt_class = "success"
            elif out.name == "run_skill_sequence":
                steps = args.get("steps")
                if (
                    set(args) != {"steps"}
                    or not isinstance(steps, list)
                    or not 2 <= len(steps) <= 4
                ):
                    raise ValueError("Sequence must contain 2-4 steps")
                prepared = []
                for item in steps:
                    if (
                        not isinstance(item, dict)
                        or set(item) != {"skill_name", "arguments"}
                        or not isinstance(item["skill_name"], str)
                    ):
                        raise ValueError("Each step needs skill_name and arguments")
                    prepared.append(
                        (
                            item["skill_name"],
                            self.validate_skill(item["skill_name"], item["arguments"]),
                        )
                    )
                records, codes = [], []
                stopped = "completed"
                from urllib.parse import urlsplit
                from skillweaver.attempt_task import _matches_terminal_url

                for index, (name, values) in enumerate(prepared):
                    url = urlsplit(self.browser.active_page.url)
                    if _matches_terminal_url(
                        url.path + ("?" + url.query if url.query else ""),
                        self.terminal_url_patterns,
                    ):
                        stopped = "terminal_url"
                        break
                    # Recheck Verified/disabled state after any earlier hotfix.
                    values = self.validate_skill(name, values)
                    code = self.skill_wrapper(name, values)
                    result = await self.execute(code)
                    outcome = classify_receipt(result.get("output"))[0]
                    records.append(
                        {
                            "index": index,
                            "skill_name": name,
                            "arguments": values,
                            "result": result,
                            "receipt_class": outcome,
                        }
                    )
                    codes.append(code)
                    if result.get("exception") or outcome != "success":
                        stopped = "exception" if result.get("exception") else outcome
                        break
                out.equivalent_python_code = self.sequence_audit_code(codes)
                # Do not execute concatenated wrappers: these are audit records only.
                out.execution_result = {
                    "output": {
                        "steps": records,
                        "stopped_reason": stopped,
                        "executed_steps": len(records),
                        "total_steps": len(prepared),
                    },
                    "exception": next(
                        (
                            r["result"]["exception"]
                            for r in records
                            if r["result"].get("exception")
                        ),
                        None,
                    ),
                    "stdout": "",
                    "warnings": [
                        w for r in records for w in r["result"].get("warnings", [])
                    ],
                    "recovery_results": [
                        v
                        for r in records
                        for v in (r["result"].get("recovery_results") or [])
                    ],
                    "hotfix_events": [
                        e for r in records for e in r["result"].get("hotfix_events", [])
                    ],
                }
                out.receipt_class = (
                    "success"
                    if stopped in ("completed", "terminal_url")
                    else (
                        "failure"
                        if stopped in ("exception", "failure", "invalid")
                        else "incomplete"
                    )
                )
            elif out.name == "execute_playwright_code":
                if set(args) != {"python_code", "reasoning"} or not all(
                    isinstance(v, str) for v in args.values()
                ):
                    raise ValueError(
                        "Code fallback requires python_code and reasoning strings"
                    )
                from skillweaver.agent import fix_code_formatting
                from skillweaver.sanity_check_code import sanity_check_codegen_code

                code = fix_code_formatting(
                    args["python_code"], known_skill_names=self.visible_names
                )
                # Explicit skill calls in fallback obey the same retrieval whitelist.
                known = {f["name"] for f in self.kb.get_functions()}
                for node in ast.walk(ast.parse(code)):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in known
                    ):
                        if node.func.id in self.cooldown_skills:
                            raise ValueError(self.cooldown_skills[node.func.id])
                        if (
                            node.func.id not in self.visible_names
                            or node.func.id in self.disabled
                            or not self.kb.is_tested(node.func.id)
                        ):
                            raise ValueError(f"Skill {node.func.id!r} is not callable")
                errors = sanity_check_codegen_code(code, self.disabled, self.kb, False)
                if errors:
                    raise ValueError("; ".join(errors))
                out.equivalent_python_code = code
                out.execution_result = await self.execute(code)
                out.receipt_class = (
                    "failure"
                    if out.execution_result.get("exception")
                    else classify_receipt(out.execution_result.get("output"))[0]
                )
            else:
                values = self.validate_skill(out.name, args)
                out.equivalent_python_code = self.skill_wrapper(out.name, values)
                out.execution_result = await self.execute(out.equivalent_python_code)
                out.receipt_class = (
                    "failure"
                    if out.execution_result.get("exception")
                    else classify_receipt(out.execution_result.get("output"))[0]
                )
        except Exception as exc:
            out.validation_error = f"{type(exc).__name__}: {exc}"
            # Preserve partial receipts if a later sequence step fails validation.
            if "records" in locals():
                out.execution_result = error_outcome(out.validation_error)
                out.execution_result["output"] = {
                    "steps": records,
                    "executed_steps": len(records),
                    "stopped_reason": "validation_error",
                }
                out.equivalent_python_code = self.sequence_audit_code(codes)
            else:
                out.execution_result = error_outcome(out.validation_error)
        return out
