"""基于 AST + Pydantic v2 的动态 Skill 参数强校验与 JSON Schema 导出器。

职责：
  1. 解析任意 Skill 函数源码的 AST 签名（参数名、类型注解、默认值），动态构建 Pydantic v2 BaseModel；
  2. 施加企业后台通用业务域约束（如折扣 0~90、价格 > 0、库存 >= 0、关键标识不可为空字符串），
     禁止未知多余字段（extra="forbid"）；
  3. 导出标准 JSON Schema，同时服务于 Fast Path 纯文本参数抽取与 Legacy-Web-to-MCP Server 工具注册。
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, ValidationError, create_model, field_validator


@dataclass
class SchemaValidationResult:
    valid: bool
    skill_name: str
    validated_args: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    required_params: list[str] = field(default_factory=list)
    json_schema: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_annotation(ann_node: ast.AST | None) -> Any:
    """将 AST 类型注解映射为安全的 Python / Pydantic 类型。"""
    if ann_node is None:
        return Any
    if isinstance(ann_node, ast.Name):
        mapping = {
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "list": list[Any],
            "dict": dict[str, Any],
            "Any": Any,
        }
        return mapping.get(ann_node.id, Any)
    if isinstance(ann_node, ast.Subscript) and isinstance(ann_node.value, ast.Name):
        outer = ann_node.value.id
        inner = _resolve_annotation(ann_node.slice)
        if outer == "list":
            return list[inner]  # type: ignore[valid-type]
        if outer == "Optional":
            return Optional[inner]  # type: ignore[valid-type]
        if outer == "dict":
            if isinstance(ann_node.slice, ast.Tuple) and len(ann_node.slice.elts) == 2:
                return dict[str, _resolve_annotation(ann_node.slice.elts[1])]
            return dict[str, Any]
    if isinstance(ann_node, ast.BinOp) and isinstance(ann_node.op, ast.BitOr):
        left = _resolve_annotation(ann_node.left)
        right = _resolve_annotation(ann_node.right)
        if right is type(None) or (isinstance(ann_node.right, ast.Constant) and ann_node.right.value is None):
            return Optional[left]  # type: ignore[valid-type]
        return Any
    return Any


def _safe_eval_default(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _parse_skill_fn(fn_source: str) -> ast.AsyncFunctionDef | ast.FunctionDef:
    tree = ast.parse(fn_source)
    for node in tree.body:
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            return node
    raise ValueError("No function definition found in skill source.")


def _make_domain_validator(field_name: str, is_required: bool):
    """按企业运维字段语义生成 Pydantic 字段级校验器。"""
    low = field_name.lower()

    def _validate(cls, v: Any) -> Any:
        if v is None:
            if is_required:
                raise ValueError(f"Parameter '{field_name}' cannot be None.")
            return v

        # 关键业务标识字段不允许空字符串
        if isinstance(v, str) and is_required and any(
            tok in low for tok in ("sku", "order", "ticket", "name", "category", "status", "assignee", "tracking")
        ):
            if not v.strip():
                raise ValueError(f"Parameter '{field_name}' must be a non-empty string.")

        # 折扣百分比：允许数字或数字字符串，但必须在 [0, 90] 范围内
        if "discount" in low:
            try:
                num = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"Parameter '{field_name}' must be numeric, got {v!r}.")
            if num < 0 or num > 90:
                raise ValueError(f"Parameter '{field_name}' out of valid range [0, 90]: {num}.")

        # 价格必须严格大于 0
        if low in ("price", "unit_price", "new_price"):
            try:
                num = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"Parameter '{field_name}' must be numeric, got {v!r}.")
            if num <= 0:
                raise ValueError(f"Parameter '{field_name}' must be > 0, got {num}.")

        # 库存数量必须 >= 0
        if low in ("stock", "stock_quantity", "qty", "quantity"):
            try:
                num = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"Parameter '{field_name}' must be numeric, got {v!r}.")
            if num < 0:
                raise ValueError(f"Parameter '{field_name}' must be >= 0, got {num}.")

        return v

    return field_validator(field_name)(_validate)


def build_pydantic_model_for_skill(fn_source: str) -> tuple[str, type[BaseModel], list[str]]:
    """从 Skill 源码动态构造 Pydantic v2 参数契约模型。"""
    fn = _parse_skill_fn(fn_source)
    args = [a for a in [*fn.args.posonlyargs, *fn.args.args] if a.arg != "page"]
    defaults = fn.args.defaults
    num_required = len(args) - len(defaults)

    fields: dict[str, tuple[Any, Any]] = {}
    required_params: list[str] = []
    validators: dict[str, Any] = {}

    for idx, arg in enumerate(args):
        py_type = _resolve_annotation(arg.annotation)
        if idx < num_required:
            fields[arg.arg] = (py_type, ...)
            required_params.append(arg.arg)
            validators[f"_val_{arg.arg}"] = _make_domain_validator(arg.arg, is_required=True)
        else:
            default_val = _safe_eval_default(defaults[idx - num_required])
            fields[arg.arg] = (py_type, default_val)
            validators[f"_val_{arg.arg}"] = _make_domain_validator(arg.arg, is_required=False)

    # 同时支持 kwonlyargs
    for kw_arg, kw_def in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        if kw_arg.arg == "page":
            continue
        py_type = _resolve_annotation(kw_arg.annotation)
        if kw_def is None:
            fields[kw_arg.arg] = (py_type, ...)
            required_params.append(kw_arg.arg)
            validators[f"_val_{kw_arg.arg}"] = _make_domain_validator(kw_arg.arg, is_required=True)
        else:
            fields[kw_arg.arg] = (py_type, _safe_eval_default(kw_def))
            validators[f"_val_{kw_arg.arg}"] = _make_domain_validator(kw_arg.arg, is_required=False)

    model_cls = create_model(
        f"{fn.name}_ArgsModel",
        __config__=ConfigDict(extra="forbid"),
        __validators__=validators,
        **fields,  # type: ignore[arg-type]
    )
    return fn.name, model_cls, required_params


def build_skill_json_schema(fn_source: str) -> dict[str, Any]:
    """导出兼容 MCP / OpenAI Structured Outputs 的标准 JSON Schema。"""
    _, model_cls, required_params = build_pydantic_model_for_skill(fn_source)
    schema = model_cls.model_json_schema()
    schema.pop("title", None)
    schema["type"] = "object"
    schema.setdefault("properties", {})
    schema["required"] = required_params
    schema["additionalProperties"] = False
    return schema


def validate_skill_arguments(
    fn_source: str,
    raw_args: dict[str, Any],
) -> SchemaValidationResult:
    """对即将传给 Skill 的参数执行 Pydantic v2 强校验，返回清洗后的 kwargs 或字段级错误列表。"""
    skill_name, model_cls, required_params = build_pydantic_model_for_skill(fn_source)
    json_schema = build_skill_json_schema(fn_source)
    try:
        instance = model_cls(**(raw_args or {}))
        return SchemaValidationResult(
            valid=True,
            skill_name=skill_name,
            validated_args=instance.model_dump(),
            errors=[],
            required_params=required_params,
            json_schema=json_schema,
        )
    except ValidationError as exc:
        errs = []
        for e in exc.errors():
            loc = ".".join(str(x) for x in e.get("loc", [])) or "<root>"
            errs.append(f"{loc}: {e.get('msg', 'validation error')}")
        return SchemaValidationResult(
            valid=False,
            skill_name=skill_name,
            validated_args={},
            errors=errs,
            required_params=required_params,
            json_schema=json_schema,
        )
