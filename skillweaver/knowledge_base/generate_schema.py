import ast
import json
from typing import Any

import astor
from typing_extensions import OrderedDict


def _schemify_annotation(annotation: ast.expr) -> dict:
    if (isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr)
            and isinstance(annotation.right, ast.Constant) and annotation.right.value is None):
        inner = _schemify_annotation(annotation.left)
        if inner.get("type") == "object":
            return {"anyOf": [inner, {"type": "null"}]}
    if isinstance(annotation, ast.Name):
        mapping = {
            "str": {"type": "string"},
            "int": {"type": "integer"},
            "float": {"type": "number"},
            "bool": {"type": "boolean"},
            # "dict": {"type": "object"},
            "list": {"type": "array", "items": {"type": "string"}},
        }
        if annotation.id in mapping:
            return mapping[annotation.id]

    elif isinstance(annotation, ast.Subscript):
        assert isinstance(annotation.value, ast.Name)
        if annotation.value.id.lower() == "list":
            return {
                "type": "array",
                "items": _schemify_annotation(annotation.slice),
            }
        elif annotation.value.id.lower() == "union":
            return {"anyOf": [_schemify_annotation(el) for el in annotation.slice.elts]}  # type: ignore
        elif annotation.value.id.lower() == "literal":
            return {
                "type": "string",
                "enum": [el.value for el in annotation.slice.elts],  # type: ignore
            }
        elif annotation.value.id == "dict" and isinstance(annotation.slice, ast.Tuple):
            if len(annotation.slice.elts) == 2 and all(
                isinstance(t, ast.Name) and t.id == "str" for t in annotation.slice.elts
            ):
                return {"type": "object", "additionalProperties": {"type": "string"}}

    raise ValueError(f"Unsupported annotation: {astor.to_source(annotation)}")


def _infer_schema_from_default_or_name(arg_name: str, default_node: ast.expr | None) -> dict:
    """当函数参数未写显式类型注解时，优先按默认值字面量推断类型，其次按常见命名启发式推断。"""
    if default_node is not None:
        try:
            val = ast.literal_eval(default_node)
            if isinstance(val, bool):
                return {"type": "boolean"}
            if isinstance(val, int):
                return {"type": "integer"}
            if isinstance(val, float):
                return {"type": "number"}
            if isinstance(val, (list, tuple)):
                return {"type": "array", "items": {"type": "string"}}
            if isinstance(val, str):
                return {"type": "string"}
        except Exception:
            pass

    low = arg_name.lower()
    if low in ("page_number", "page_num", "max_pages", "max_results", "max_tickets", "limit", "top_k", "count", "stock", "qty", "quantity"):
        return {"type": "integer"}
    if low in ("price", "max_price", "min_price", "budget", "amount"):
        return {"type": "number"}
    if low.startswith(("is_", "has_", "include_", "refund_", "enable_")):
        return {"type": "boolean"}
    if low in ("options", "option_values", "required_options", "required_features", "required_keywords", "keywords", "attributes"):
        return {"type": "array", "items": {"type": "string"}}
    return {"type": "string"}


def generate_schema(
    func: ast.AsyncFunctionDef | ast.FunctionDef,
) -> OrderedDict[str, dict]:
    """
    Given a Python Abstract Syntax Tree for a function declaration, generate a dictionary of argname -> JSON schema.
    """
    # Remove the `page` parameter, because it is provided by us.
    all_args = [*func.args.posonlyargs, *func.args.args]
    defaults = list(func.args.defaults)
    pad = len(all_args) - len(defaults)
    aligned_defaults: list[ast.expr | None] = [None] * pad + defaults

    pairs = list(zip(all_args, aligned_defaults))
    if pairs and pairs[0][0].arg == "page":
        pairs = pairs[1:]

    result: OrderedDict[str, dict] = OrderedDict()
    for arg, default_node in pairs:
        if arg.annotation is not None:
            result[arg.arg] = _schemify_annotation(arg.annotation)
        else:
            result[arg.arg] = _infer_schema_from_default_or_name(arg.arg, default_node)

    # 同时覆盖 kwonlyargs
    for kw_arg, kw_def in zip(func.args.kwonlyargs, func.args.kw_defaults):
        if kw_arg.annotation is not None:
            result[kw_arg.arg] = _schemify_annotation(kw_arg.annotation)
        else:
            result[kw_arg.arg] = _infer_schema_from_default_or_name(kw_arg.arg, kw_def)

    return result


def _coerce_value(val: Any, schema: dict) -> Any:
    """将 LLM json_object 模式下容易串化的参数（如 '2' / '65.00' / 'False' / '["a","b"]'）精准转回目标 Python 类型。"""
    if val is None:
        return None
    t = schema.get("type")

    if t == "boolean":
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no", ""):
                return False
        return val

    if t == "integer":
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, int):
            return val
        if isinstance(val, float):
            return int(val) if val.is_integer() else val
        if isinstance(val, str):
            cleaned = val.strip().replace(",", "")
            try:
                number = float(cleaned)
                return int(number) if number.is_integer() else val
            except ValueError:
                return val
        return val

    if t == "number":
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, str):
            cleaned = val.strip().lstrip("$").replace(",", "")
            try:
                return float(cleaned)
            except ValueError:
                return val
        return val

    if t == "array":
        item_schema = schema.get("items") or {"type": "string"}
        if isinstance(val, list):
            return [_coerce_value(x, item_schema) for x in val]
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return []
            # 优先解析 JSON / Python 字面量列表（如 '["black", "8"]'）
            if s.startswith("[") and s.endswith("]"):
                for parser in (json.loads, ast.literal_eval):
                    try:
                        parsed = parser(s)
                        if isinstance(parsed, list):
                            return [_coerce_value(x, item_schema) for x in parsed]
                    except Exception:
                        pass
            # 退化按逗号拆分（如 'crimson red, 9' -> ['crimson red', '9']）
            parts = [p.strip() for p in s.split(",") if p.strip()]
            return [_coerce_value(x, item_schema) for x in parts]
        return [val]

    return val


def coerce_arguments_to_function_ast(
    func: ast.AsyncFunctionDef | ast.FunctionDef,
    raw_args: dict[str, Any],
) -> dict[str, Any]:
    """依据函数 AST 签名与默认值类型，对测试/回放参数做安全类型转换，彻底根治 str vs int/list 误杀。"""
    schema = generate_schema(func)
    coerced: dict[str, Any] = {}
    for k, v in (raw_args or {}).items():
        if k in schema:
            coerced[k] = _coerce_value(v, schema[k])
        else:
            coerced[k] = v
    return coerced
