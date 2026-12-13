from skillweaver.knowledge_base.storage_format import SKILL_SCHEMA_VERSION, validate_library_metadata
from skillweaver.knowledge_base.skill_card import (
    SkillLayer,
    build_skill_views,
    extract_arg_summaries,
    extract_skill_dependencies,
    infer_skill_layer,
    prune_docstring,
    topological_sort_skills,
)
"""
【文件导读 - 技能库大脑（存储、蒸馏合成、合并更新、检索）】
SkillWeaver 的“技能库”本质上就是：
  1. self.code：一个包含所有合成的 `async def xxx(page, ...)` 函数的 Python 源码大字符串
  2. self.metadata：记录每个函数的 version（修改次数）和 test_count（测试通过次数）

建议阅读顺序（只看 KnowledgeBase 类里的 3 个核心方法，其余工具函数先跳过）：
  1. update()（第 263 行）：如何把一条成功的网页操作轨迹，蒸馏成 Python Skill 函数，并用 check_code 做静态检查
  2. _apply()（第 181 行）：如何用 AST 把新生成的函数直接覆盖合并进 self.code
  3. retrieve()（第 438 行）：执行任务前，如何从技能库里挑出相关函数（【重点看它的原始写法，这就是我们用 Hybrid RAG 改进的地方】）
"""
import ast
import asyncio
import json
import re
from typing import Any, Literal

import astor
import black
import numpy as np
import openai
from aioconsole import aprint
from openai.types.chat import ChatCompletionToolParam
from openai.types.responses import FunctionToolParam
from typing_extensions import OrderedDict, TypedDict

from skillweaver.knowledge_base.code_verification import check_code
from skillweaver.knowledge_base.generate_schema import generate_schema
from skillweaver.lm import LM
from skillweaver.templates import (
    kb_procedural_update_single_templ,
    predict_relevant_functions_templ,
)
from skillweaver.util import J


class Function(TypedDict):
    name: str
    args: OrderedDict[str, dict]
    docstring: str
    source: str
    is_synchronous: bool


def get_json_schema_from_function(function: Function):
    # Identify arguments in the docstring, so we can directly attach the argument docs to the OpenAI spec.
    in_args = False
    arg_infos = {}
    for line in function["docstring"].split("\n"):
        line = line.strip()
        if line.strip() == "Arguments:":
            in_args = True

        if in_args and line.startswith("- "):
            match_result = re.match(
                r"(- )?\`?(?P<argname>\w+)\`?: (?P<argdesc>.+)", line
            )
            if match_result is not None:
                arg_infos[match_result.group("argname")] = match_result.group("argdesc")
            else:
                in_args = False

    return {
        "type": "object",
        "properties": {
            arg: {
                **function["args"][arg],
                # Add the "description" key directly into the arg.
                **(
                    {"description": truncate_string_if_too_long(arg_infos[arg])}
                    if arg in arg_infos
                    else {}
                ),
            }
            for arg in function["args"].keys()
        },
        "required": list(function["args"].keys()),
        "additionalProperties": False,
    }


def count_interactions(fn: Function):
    # return num of clicks, types, fills, hovers, select_options
    # at some point we should incorporate interaction counts for subfunctions (ie composite actions)
    src = fn["source"]
    count = 0
    for a in ["click", "type", "fill", "hover", "select_option"]:
        count += src.count(f".{a}(")

    return count


def _get_function_signature_string(fn: Function):
    # Return the function up until the closing parenthesis.
    return fn["source"][: fn["source"].index(")") + 1]


def _get_unindented_docstring(fn: Function):
    # Unindent docstring.
    docstring_lines = fn["docstring"].strip().split("\n")
    base_indent = 0
    if len(docstring_lines) > 1:
        base_indent = len(docstring_lines[1]) - len(docstring_lines[1].lstrip())

    docstring_unindented = "\n".join(
        [docstring_lines[0], *[line[base_indent:] for line in docstring_lines[1:]]]
    )
    return docstring_unindented


def format_function_as_pretty_string(fn: Function):
    return build_skill_views(fn["source"])[0]


def format_atomic_signature_index(atomic_skills: list[Function]) -> str:
    """将 Layer 0 Atomic 原语压缩为紧凑单行签名索引，并保留无注解参数的类型/格式提示，供 SlowPath 安全调用。"""
    if not atomic_skills:
        return ""
    lines = [
        "# Available Layer-0 Atomic Primitives (use directly in SlowPath if a Composite does not fit):"
    ]
    for fn in sorted(atomic_skills, key=lambda x: x["name"]):
        unannotated_params: list[str] = []
        try:
            node = next(
                n
                for n in ast.parse(fn["source"]).body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            sig = f"{node.name}({ast.unparse(node.args)})"
            prefix = "await " if isinstance(node, ast.AsyncFunctionDef) else ""
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            unannotated_params = [
                a.arg for a in all_args if a.arg != "page" and a.annotation is None
            ]
        except Exception:
            arg_names = ["page", *(k for k in (fn.get("args") or {}).keys() if k != "page")]
            sig = f"{fn['name']}({', '.join(arg_names)})"
            prefix = "" if fn.get("is_synchronous") else "await "
            unannotated_params = [a for a in arg_names if a != "page"]
        doc_raw = (fn.get("docstring") or "").strip()
        first_line = (
            re.split(r"(?<=[.!?])\s+", doc_raw.replace("\n", " "), maxsplit=1)[0].strip()
            if doc_raw
            else ""
        )
        if len(first_line) > 76:
            first_line = first_line[:73].rstrip() + "..."
        arg_hint_str = ""
        if unannotated_params and doc_raw:
            arg_docs = extract_arg_summaries(doc_raw)
            matched = [(p, arg_docs[p]) for p in unannotated_params if arg_docs.get(p)]
            if matched:
                per_cap = 88 if len(matched) == 1 else 44
                hint_bits: list[str] = []
                for p_name, p_desc in matched[:3]:
                    compact = p_desc
                    if len(compact) > per_cap:
                        cut = compact[: per_cap - 1]
                        if " " in cut[per_cap // 2 :]:
                            cut = cut.rsplit(" ", 1)[0]
                        compact = cut.rstrip(" ,;:") + "…"
                    hint_bits.append(f"{p_name}: {compact}")
                arg_hint_str = " | args: " + "; ".join(hint_bits)
        comment_body = f"{first_line}{arg_hint_str}".strip()
        comment = f"  # {comment_body}" if comment_body else ""
        lines.append(f"- `{prefix}{sig}`{comment}")
    return "\n".join(lines) + "\n"


def truncate_string_if_too_long(s: str, max_length=1000):
    if len(s) > max_length:
        return s[: max_length - 3] + "..."

    return s


_embed_cache = {}


async def embed(string: str):
    if string in _embed_cache:
        return _embed_cache[string]

    oai = openai.AsyncOpenAI()
    result = await oai.embeddings.create(input=string, model="text-embedding-3-small")
    embed = np.array(result.data[0].embedding)
    _embed_cache[string] = embed
    return embed


def get_openai_responses_tool_param(
    function: Function, strict: bool = False
) -> FunctionToolParam:
    return {
        "type": "function",
        **get_openai_chat_tool_param(function, strict=strict)["function"],
    }


def get_openai_chat_tool_param(
    function: Function, strict: bool = False
) -> ChatCompletionToolParam:
    from skillweaver.execution.schema_guard import build_skill_json_schema
    from skillweaver.execution.receipt import infer_skill_capability
    from skillweaver.knowledge_base.skill_card import (
        extract_arg_summaries,
        build_skill_views,
    )

    schema = build_skill_json_schema(function["source"])
    for name, description in extract_arg_summaries(
        function.get("docstring", "")
    ).items():
        if name in schema["properties"]:
            schema["properties"][name]["description"] = description
    capability = infer_skill_capability(
        function["name"],
        source=function["source"],
        docstring=function.get("docstring", ""),
    )
    return {
        "type": "function",
        "function": {
            "name": function["name"],
            "strict": strict,
            "parameters": schema,
            "description": f"[layer={function.get('layer', 'composite')} capability={capability}] "
            + build_skill_views(function["source"])[0],
        },
    }


def executable_bodies(code):
    bodies = {}
    for fn in ast.parse(code).body:
        if isinstance(fn, (ast.AsyncFunctionDef, ast.FunctionDef)):
            if ast.get_docstring(fn) is not None:
                fn.body = fn.body[1:]
            bodies[fn.name] = ast.dump(fn)
    return bodies


def skill_runtime_views(code, metadata=None, verified=None):
    """Mirror ToolDispatcher and compare executable AST without docstrings."""
    views = {}
    bodies = executable_bodies(code)
    for item in KnowledgeBase(code=code, metadata=metadata).get_functions():
        name = item["name"]
        if verified is not None and name not in verified:
            continue
        views[name] = (bodies[name], get_openai_chat_tool_param(item))
    return views


def unsupported_doc_edits(code, candidate, probe):
    """A caller-only fix needs an observed invocation, missed reward and a visible change."""
    old = executable_bodies(code)
    unchanged = [name for name, body in executable_bodies(candidate).items()
                 if old.get(name) == body]
    if not unchanged or probe.get("reward", 1) >= 1:
        return unchanged
    called = probe.get("tool_usage") or {}
    before = skill_runtime_views(code, verified=unchanged)
    after = skill_runtime_views(candidate, verified=unchanged)
    return [name for name in unchanged if not called.get(name) or before[name] == after[name]]


class KnowledgeBase:
    def __init__(
        self,
        code: str = "",
        metadata: dict | None = None,
        semantic_knowledge="",
    ):
        self.metadata = metadata or {"schema_version": SKILL_SCHEMA_VERSION, "functions": {}, "global_version": 0}
        self.code = code
        self.semantic_knowledge = semantic_knowledge
        self.lock = asyncio.Lock()
        self.hide_unverified = False
        self.last_retrieval_trace: dict | None = None
        self.maintainer_notes: dict[str, str] = {}

    def mark_all_as_tested(self):
        for f in self.metadata["functions"]:
            fn = self.metadata["functions"][f]
            fn["test_count"] = 1
            fn["version"] = 1
            fn["references"] = ["mark_all_as_tested"]
            fn["events"] = [
                {"type": "mark_all_as_tested", "reference": "mark_all_as_tested"}
            ]

    def copy(self) -> "KnowledgeBase":
        kb = KnowledgeBase(
            code=self.code,
            metadata=self.metadata,
            semantic_knowledge=self.semantic_knowledge,
        )
        kb.hide_unverified = self.hide_unverified
        return kb

    # 【核心方法 2】AST 合并：把新蒸馏出的函数代码合并进总技能库 self.code
    # 【注意！原版漏洞】：无版本回滚、无 Draft/Verified 隔离、无历史回归用例回放门控（Replay Gate），
    # 一旦新版本改坏了底层高频 Skill，直接覆盖会导致系统进化退化！
    def _apply(self, code_update: str, reference: str):
        """把新写好的函数"贴"进技能库源码 self.code，同名函数则整段替换。

        ============================ 大白话版 ============================
        一句话：技能库是一本活页笔记本，这个函数负责"换页"。

        打个比方：技能库 self.code 是一本活页笔记本，每一页是一个函数。
          - 新学到的函数如果**名字是新的** → 直接插一页新的；
          - 新学到的函数如果**名字已存在** → 把旧的那页抽掉，换上新的一页
            （这就是"更新技能"的本质：同名覆盖）。

        为什么用 AST 而不是字符串拼接？
          因为字符串拼接很容易拼坏（缩进错、括号不配对、函数边界找不准）。
          这里先把两边都解析成语法树，按"函数名"当字典的 key 做合并，
          再序列化回源码，最后用 black 统一格式化。安全得多。

        ⚠️ 三个重要局限（原版设计缺陷）：
          1. **没有回滚**：新版本直接覆盖旧版本，改坏了就永久坏了；
          2. **没有 Draft/Verified 隔离**：新函数和已验证的老函数混在同一本笔记本里；
          3. **没有回归回放门控（Replay Gate:防止新改动把老技能改坏）**：不会拿历史用例把老技能跑一遍，
             所以"改好了 A 却改坏了 B"这种退化完全检测不到。

        Args:
            code_update: 新函数的源码字符串（可能包含多个函数定义）。
            reference: 溯源标记，如 "iter_3"，记进 metadata 方便日后追查。
        ==================================================================
        """
        # 把"现有技能库"和"新代码"都解析成语法树（AST），后面按函数名做字典合并
        existing_tree = ast.parse(self.code)
        new_tree = ast.parse(code_update)
        # 小工具：判断一个 AST 节点是不是函数定义（普通函数或 async 函数都算）
        is_function_def = lambda node: isinstance(node, ast.FunctionDef) or isinstance(
            node, ast.AsyncFunctionDef
        )
        # 把现有技能库整理成 {函数名: AST节点} 的字典，方便按名字查找/覆盖
        existing_functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
            node.name: node for node in existing_tree.body if is_function_def(node)  # type: ignore
        }
        # 复制一份再改，避免中途出错时把原字典改脏
        updated_functions = existing_functions.copy()

        prospective = {**existing_functions, **{
            n.name: n for n in new_tree.body if is_function_def(n)
        }}
        _, cycles = topological_sort_skills({name: astor.to_source(fn) for name, fn in prospective.items()})
        if cycles:
            raise ValueError(f"Circular skill dependency: {cycles}")

        # 遍历新代码里的每个函数定义，逐个"插页"或"换页"
        for node in new_tree.body:
            if is_function_def(node):
                assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                # 关键一步：按函数名覆盖。名字已存在就是"换页"，不存在就是"插页"
                # Update the source.
                updated_functions[node.name] = node
                # 同步更新 metadata（版本号、测试计数、溯源记录）
                if node.name not in self.metadata["functions"]:
                    # 全新函数：版本从 0 开始，test_count=0 表示"还没验证过"
                    # Update the version number and success counts.
                    self.metadata["functions"][node.name] = {
                        "version": 0,
                        "test_count": 0,
                        "references": [reference],
                        "events": [{"type": "update", "reference": reference}],
                    }
                else:
                    # 已有函数被改写：版本号 +1，并把 test_count 清零
                    # ⚠️ 注意 test_count 清零：改过的函数立刻变回"未验证"状态，
                    #    需要重新跑一次 test 任务才能重新标记为已验证
                    self.metadata["functions"][node.name]["version"] += 1
                    self.metadata["functions"][node.name]["test_count"] = 0
                    self.metadata["functions"][node.name]["references"].append(
                        reference
                    )
                    self.metadata["functions"][node.name]["events"].append(
                        {"type": "update", "reference": reference}
                    )

        # 按 DAG 拓扑序（Layer 0 Atomic 在前、被依赖者在调用者之前）重新组装并同步层级/依赖元数据
        all_names = set(updated_functions.keys())
        sources_by_name = {
            fname: astor.to_source(fnode) for fname, fnode in updated_functions.items()
        }
        explicit_layers: dict[str, SkillLayer] = {}
        for fname, fnode in updated_functions.items():
            deps = extract_skill_dependencies(fnode, all_names)
            layer = infer_skill_layer(fnode, all_names)
            saved = self.metadata["functions"].get(fname, {})
            if fnode is existing_functions.get(fname) and saved.get("dependencies") == deps:
                layer = saved.get("layer", layer)
            explicit_layers[fname] = layer
            if fname in self.metadata["functions"]:
                self.metadata["functions"][fname]["layer"] = layer
                self.metadata["functions"][fname]["dependencies"] = deps

        ordered_names, cycle_names = topological_sort_skills(
            sources_by_name, explicit_layers=explicit_layers
        )
        if cycle_names:
            raise ValueError(f"Circular skill dependency: {cycle_names}")
        final_order = ordered_names
        merged_tree = ast.Module(
            body=[updated_functions[n] for n in final_order], type_ignores=[]
        )
        merged_code = astor.to_source(merged_tree)
        # 用 black 统一格式化（缩进、换行、引号风格），保证技能库源码始终整洁可读
        merged_code = black.format_str(merged_code, mode=black.FileMode())

        # 覆盖内存里的技能库源码。注意：这里没有备份旧版本，也没有回滚机制
        self.code = merged_code

    def increment_test_count(self, function_name: str, reference: str):
        self.metadata["global_version"] += 1
        self.metadata["functions"][function_name]["test_count"] += 1
        self.metadata["functions"][function_name]["references"].append(reference)
        self.metadata["functions"][function_name]["events"].append(
            {"type": "exception_free_test", "reference": reference}
        )

    async def get_most_relevant_functions_via_embedding_similarity(
        self, task_string: str
    ) -> list[Function]:
        fns = self.get_functions()
        if len(fns) < 5:
            return fns

        function_embeddings = np.array(
            await asyncio.gather(
                *[
                    embed(
                        (
                            "A Python function with the name "
                            + f["name"]
                            + "\n\n"
                            + f["docstring"]
                        ).strip()
                    )
                    for f in fns
                ]
            )
        )
        task_embedding = await embed(task_string)
        scores = np.dot(function_embeddings, task_embedding)
        # choose top 5 scores
        top5 = np.argsort(scores)[-5:]
        best_matches = [fns[i] for i in top5]
        return best_matches

    def rate_practice_utility(self, fn: Function):
        return (
            count_interactions(fn) - self.metadata["functions"][fn["name"]]["version"]
        )

    # 【核心方法 1】技能蒸馏：把一次成功的轨迹（trajectory_string）抽象成可复用的参数化 Python API
    async def update(
        self,
        lm: LM,
        task: dict,
        trajectory_string: str,
        reference: str,
        feedback: str = "",
        additional_used_functions: list[str] = [],
        apply_immediately: bool = True,
        enforce_quality_gates: bool = True,
        enable_novelty_gate: bool = True,
        novelty_dup_threshold: float = 0.65,
        novelty_gate: Any = None,
        candidate_audit_dir: str | None = None,
    ):
        """把"这一次成功完成任务的操作记录"蒸馏成一个可复用的 Python 技能函数，并合并进技能库。

        ============================ 大白话版 ============================
        一句话：把"我这次是怎么一步步点成功的"这份流水账，改写成一本
        "以后照着做就行的操作手册"，然后放进技能库的柜子里。

        打个比方：这是"老师傅带徒弟"里的**写教材**环节。
          - 徒弟（agent）刚刚在网站上摸索着把一件事办成了，
            全程被录了像（trajectory_string：每一步点了什么、页面变成什么样）；
          - 现在让一位"教材编辑"（api_synthesis_lm）看录像，把这次的具体操作
            抽象成一本通用手册：把"搜索 laptop"改成"搜索 {query}"，
            把"点第 3 个商品"改成"点名字叫 {item_name} 的商品"；
          - 写好的手册要过质检（check_code），不合格就打回重写，最多 10 次；
          - 质检通过就归档进技能库（_apply），以后别的任务可以直接调用。

        为什么要"抽象"而不是直接存录像？
          因为录像只能重放一模一样的事（搜 laptop 就只能搜 laptop），
          而手册能举一反三（搜任何东西）。这就是"技能"和"轨迹"的区别。

        ⚠️ 三个重要局限（原版设计缺陷）：
          1. 只做**静态检查**（语法/类型/禁用写法），**没有动态回放验证**——
             手册写得再漂亮，也没人真的照着跑一遍看能不能用；
          2. 没有 Draft/Verified 隔离，也没有回滚——新版本直接覆盖旧版本，
             改坏了高频技能就永久退化；
          3. 不检查"声明的参数是否在函数体里真的被用到"，可能出现
             `def f(page, query)` 但函数体里根本没用到 query 的假参数化。

        Args:
            lm: 负责"写教材"的模型（explore.py 里传的是 api_synthesis_lm）。
            task: 本次任务的字典，含 type（explore/test/prod）、描述等。
            trajectory_string: 本次完整操作轨迹的文本（由 codegen_trajectory_to_string 生成）。
            reference: 溯源标记，如 "iter_3"，记录这个技能是哪一轮学来的。
            feedback: 可选的成功/失败反馈文本，会拼进 prompt 让模型参考。
            additional_used_functions: 本轮额外调用过的函数名，即使没测过也允许作为参考。

        Returns:
            {"procedures": 蒸馏过程诊断（每次尝试的代码/违规项/CoT）,
             "semantics": 语义知识更新诊断（当前恒为 None，语义库未实现自动更新）}
        ==================================================================
        """
        self.metadata["global_version"] += 1

        task_string = json.dumps(task)

        # 语义知识库的更新诊断；目前恒为 None（原版没有实现语义库自动更新）
        semantic_update_diagnostics = None

        # 只把“已经测过的函数 + 本轮刚用到的函数”放进上下文，让合成模型参考（避免引用未验证函数）
        # Filter to verified code!! (e.g. code that has been unit-tested)
        # We also include any functions that were called during the episode.
        # 大白话：给"教材编辑"看的参考资料，只挑"已经过质检的"和"这次真用过的"，
        # 免得它抄了一个还没验证过的半成品函数进去。
        reference_fns = [
            f
            for f in self.get_functions()
            if self.is_tested(f["name"])
            or (task["type"] == "test" and task["function_name"] == f["name"])
            or f["name"] in additional_used_functions
        ]
        atomic_ref_srcs = [f["source"] for f in reference_fns if f.get("layer") == "atomic"]
        composite_ref_srcs = [f["source"] for f in reference_fns if f.get("layer") != "atomic"]
        ref_sections: list[str] = []
        if atomic_ref_srcs:
            ref_sections.append(
                "# === LAYER 0: ATOMIC PRIMITIVES (REUSE THESE IN COMPOSITE WORKFLOWS) ===\n\n"
                + "\n\n".join(atomic_ref_srcs)
            )
        if composite_ref_srcs:
            ref_sections.append(
                "# === LAYER 1: COMPOSITE WORKFLOWS ===\n\n"
                + "\n\n".join(composite_ref_srcs)
            )
        filtered_code = "\n\n".join(ref_sections)

        # 拼出"写教材"的完整指令：参考资料 + 语义知识 + 这次的操作录像 + 任务目标 + 反馈
        archived_notes = getattr(self, "maintainer_notes", {})
        if archived_notes:
            filtered_code += "\n\n<maintainer_notes>\n" + json.dumps(archived_notes) + "\n</maintainer_notes>"
        instructions = kb_procedural_update_single_templ(
            procedural_knowledge=filtered_code,
            semantic_knowledge=self.semantic_knowledge,
            action_history=trajectory_string,
            intended_task=task_string,
            feedback=feedback,
        )

        probe = task.get("student_probe")
        if probe is not None:
            instructions += """
Priority for this outer RL run: optimize the frozen Qwen student.
The successful trajectory is the Teacher demonstration. Compare it to the
student_probe on this exact train_explore task. Identify the missed constraint,
the failing tool or missing operation, and explain how your executable fix
addresses it. Qwen succeeding already is reason to return empty python_code.
Only correct a caller contract without changing code if the student actually
used that tool, lost reward and misunderstood a visible instruction or parameter.
Explain the specific misuse. Never append usage logs or hardcode task details.
If no reusable fix is justified, return empty python_code.
"""
        # 诊断记录：每次尝试的代码、违规项、CoT 都存下来，最后返回给调用方落盘
        procedures_update_diagnostics = {
            "attempts": [],
            "successful": True,
            "instructions": instructions,
        }
        novelty_gate_log: list[list[dict[str, Any]]] = []
        novelty_cases = {}
        novelty_block_count = 0
        max_novelty_retries = 2
        active_novelty_gate = novelty_gate
        if enable_novelty_gate and active_novelty_gate is None:
            from skillweaver.evolution.novelty_gate import NoveltyGate

            active_novelty_gate = NoveltyGate(dup_threshold=novelty_dup_threshold)

        # 质检重试循环：最多让模型重写 10 次，直到静态检查 + 边际增益去重门控全部通过
        updated_code = ""
        malformed_count = 0
        while len(procedures_update_diagnostics["attempts"]) < 10:
            if len(procedures_update_diagnostics["attempts"]) > 0:
                await aprint("Retrying...")
                await aprint("Violations were:")
                for v in procedures_update_diagnostics["attempts"][-1]["violations"]:
                    await aprint(" - " + v)

            # 把之前每一次失败的"代码 + 违规原因"都追加进对话，
            # 让模型看到自己错在哪，避免重复犯同样的错
            retry_messages = []
            for i, attempt_ in enumerate(procedures_update_diagnostics["attempts"]):
                retry_messages.append(
                    {
                        "role": "user",
                        "content": f"During attempt {i + 1} of completion, your code violated some checks. Your code:\n\n<code>\n{attempt_['code']}\n</code>\n\nViolations:\n<violations>{attempt_['violations']}</violations>",
                    }
                )
            prompt_msgs = [
                {
                    "role": "system",
                    "content": "You are an excellent Python developer who writes Playwright automations.",
                },
                {
                    "role": "user",
                    "content": instructions,
                },
                *retry_messages,
            ]
            # 要求模型先写 step_by_step_reasoning 再写 python_code（CoT 结构化输出）
            updated_code = ""
            try:
                response = await lm(
                    prompt_msgs, json_schema=J.cot_schema("python_code"),
                    key="update_knowledge_base",
                )
            except ValueError as exc:
                from skillweaver.lm import MalformedModelJSON
                if not isinstance(exc, (MalformedModelJSON, json.JSONDecodeError)) and not str(exc).startswith(
                    "Model JSON response missing required schema keys:"
                ):
                    raise
                response = None
                await aprint(f"Teacher synthesis rejected: {exc}")
            if not isinstance(response, dict) or not isinstance(
                response.get("python_code", response.get("code")), str
            ):
                missing_msg = (
                    "Your JSON response missed the required `python_code` field. "
                    'Return a JSON object with `step_by_step_reasoning` and `python_code` (use `""` if no new skill is needed).'
                )
                procedures_update_diagnostics["attempts"].append(
                    {
                        "code": "",
                        "violations": [missing_msg],
                        "cot": str(response.get("step_by_step_reasoning", "")) if isinstance(response, dict) else "",
                    }
                )
                malformed_count += 1
                if malformed_count >= 2:
                    await aprint("Skipping malformed Teacher candidate after correction.")
                    break
                continue

            raw_code = response.get("python_code")
            if raw_code is None:
                raw_code = response.get("code")
            updated_code: str = str(raw_code or "")
            # 模型有时会把代码包在 ```python 里，这里手工剥掉
            updated_code = (
                updated_code.replace("```python3", "")
                .replace("```python", "")
                .replace("```", "")
                .strip()
            )
            procedures_update_diagnostics["attempts"].append(
                {
                    "code": updated_code,
                    "violations": [],
                    "cot": str(response.get("step_by_step_reasoning") or response.get("reasoning") or ""),
                }
            )

            await aprint("Resulting code:")
            await aprint(updated_code)

            # 若模型主动返回空代码（例如经 NoveltyGate 提醒后确认本轮无需新增技能），优雅跳过不污染技能库
            if not updated_code.strip():
                await aprint("ℹ️ Synthesizer returned empty code (no new skill needed); skipping.")
                break

            # 1) 静态 AST / 类型 / 质量门控检查
            violations = check_code(
                updated_code,
                "import asyncio\n" + self.code,
                enforce_quality_gates=enforce_quality_gates,
            )
            if len(violations) > 0:
                procedures_update_diagnostics["attempts"][-1]["violations"].extend(
                    violations
                )
                continue

            if probe is not None:
                # Reject note-only patches before novelty/replay, even in mixed batches.
                unchanged = unsupported_doc_edits(self.code, updated_code, probe)
                if unchanged:
                    procedures_update_diagnostics["attempts"][-1]["violations"].append(
                        f"Unchanged executable logic for {unchanged}. Remove these definitions "
                        "or fix the Qwen failure. Empty python_code is allowed.")
                    updated_code = ""
                    if len(procedures_update_diagnostics["attempts"]) >= 3:
                        break
                    continue

            if candidate_audit_dir is not None:
                from pathlib import Path
                audit = Path(candidate_audit_dir)
                audit.mkdir(parents=True, exist_ok=True)
                number = len(procedures_update_diagnostics['attempts'])
                (audit / f'candidate_{number:03d}.py').write_text(updated_code, encoding='utf-8')

            # 2) 写时边际增益与去重门控（NoveltyGate：拦截寄生废壳与 S_dup >= 0.65 冗余分身，引导合并升级）
            if enable_novelty_gate and active_novelty_gate is not None:
                verified_fns = [
                    f
                    for f in self.get_functions(force_return_all=True)
                    if self.is_tested(f["name"])
                ]
                decisions = active_novelty_gate.evaluate_module(updated_code, verified_fns)
                decisions = await active_novelty_gate.review_high_similarity(
                    decisions, updated_code, verified_fns, lm
                )
                for decision in decisions:
                    if decision.verification_cases and apply_immediately:
                        decision.passed = False
                        decision.retry_guidance = "Capability evidence requires ReplayGate. Enable replay before adding this skill."
                novelty_gate_log.append([d.to_dict() for d in decisions])
                blocked = [d for d in decisions if not d.passed]
                if blocked:
                    novelty_block_count += 1
                    guidance_msgs = [d.retry_guidance for d in blocked if d.retry_guidance]
                    procedures_update_diagnostics["attempts"][-1]["violations"].extend(
                        guidance_msgs
                    )
                    if novelty_block_count <= max_novelty_retries:
                        await aprint(
                            f"🛡️ NoveltyGate blocked candidate ({blocked[0].decision}: {blocked[0].reason}); "
                            f"guiding merge/skip retry #{novelty_block_count}/{max_novelty_retries}..."
                        )
                        continue
                    await aprint(
                        f"🛡️ NoveltyGate rejected redundant candidate after {max_novelty_retries} retries; "
                        "skipping skill insertion to protect library purity."
                    )
                    updated_code = ""
                    break

            novelty_cases = {
                decision.skill_name: decision.verification_cases for decision in decisions
                if decision.verification_cases
            } if enable_novelty_gate and active_novelty_gate is not None else {}
            break

        final_violations = (
            procedures_update_diagnostics["attempts"][-1]["violations"]
            if procedures_update_diagnostics["attempts"]
            else ["No synthesis attempt produced code."]
        )
        procedures_update_diagnostics["successful"] = len(final_violations) == 0

        # 若启用了 Replay Gate（apply_immediately=False），由门控验证通过后再正式合入；
        # 若开启质量门控且重试后仍有违规或模型主动跳过（空代码），不写入技能库
        if (
            apply_immediately
            and updated_code.strip()
            and (not enforce_quality_gates or len(final_violations) == 0)
        ):
            self._apply(updated_code, reference)

        return {
            "procedures": procedures_update_diagnostics,
            "semantics": semantic_update_diagnostics,
            "candidate_code": updated_code,
            "static_violations": final_violations,
            "novelty_gate": novelty_gate_log,
            "novelty_cases": novelty_cases,
        }

    def save(self, prefix_path: str):
        with open(prefix_path + "_code.py", "w") as f:
            f.write(self.code)

        with open(prefix_path + "_metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=2)

        with open(prefix_path + "_semantic_knowledge.txt", "w") as f:
            f.write(self.semantic_knowledge)

    def is_tested(self, function_name: str) -> bool:
        return function_name in self.metadata["functions"] and (
            self.metadata["functions"][function_name]["test_count"] > 0
        )

    def get_functions(self, force_return_all=False) -> list[Function]:
        tree = ast.parse(self.code)
        all_defined = [
            f for f in tree.body if isinstance(f, (ast.AsyncFunctionDef, ast.FunctionDef))
        ]
        all_names = {f.name for f in all_defined}
        functions = [
            f
            for f in all_defined
            if (force_return_all or not self.hide_unverified or self.is_tested(f.name))
        ]
        lines = self.code.split("\n")
        fn_meta_map = (self.metadata or {}).get("functions", {})
        result: list[Function] = []
        for f in functions:
            meta = fn_meta_map.get(f.name, {})
            layer = meta.get("layer") or infer_skill_layer(f, all_names)
            deps = meta.get("dependencies")
            if deps is None:
                deps = extract_skill_dependencies(f, all_names)
            result.append(
                {
                    "name": f.name,
                    "args": generate_schema(f),
                    "docstring": ast.get_docstring(f) or "",
                    "source": "\n".join(lines[f.lineno - 1 : f.end_lineno]),
                    "is_synchronous": isinstance(f, ast.FunctionDef),
                    "layer": layer,  # type: ignore[typeddict-unknown-key]
                    "dependencies": list(deps),  # type: ignore[typeddict-unknown-key]
                }
            )
        return result

    def get_untested_functions(self) -> list[Function]:
        return [f for f in self.get_functions() if not self.is_tested(f["name"])]

    def get_openai_tools(
        self, visible_functions=None, disabled_function_names=None, strict=False
    ):
        disabled = set(disabled_function_names or [])
        visible = (
            None
            if visible_functions is None
            else {f["name"] for f in visible_functions}
        )
        return [
            get_openai_chat_tool_param(f, strict=strict)
            for f in self.get_functions()
            if self.is_tested(f["name"])
            and f["name"] not in disabled
            and (visible is None or f["name"] in visible)
        ]

    def get_tools_for_openai(self) -> list[ChatCompletionToolParam]:
        return self.get_openai_tools()

    def get_tools_for_openai_responses(self) -> list[FunctionToolParam]:
        return [
            {"type": "function", **tool["function"]} for tool in self.get_openai_tools()
        ]

    def get_functions_string(
        self,
        format: Literal["code", "pretty"] = "code",
        only_verified: bool = False,
        extra_functions: list[str] = [],
    ):
        fns = [
            f
            for f in self.get_functions()
            if f["name"] in extra_functions
            or (not only_verified or self.is_tested(f["name"]))
        ]
        return fns, "\n\n".join(
            [
                f["source"] if format == "code" else format_function_as_pretty_string(f)
                for f in fns
            ]
        )

    # ==============================================================================
    # 【核心方法 3 - 重点改进点！】技能检索路由
    # 【原版巨大痛点】：它把技能库里“全部函数”塞进一次 LLM Prompt 让模型硬挑名字！
    # 技能一多（30~100个）不仅 Token 爆炸，而且没有 BM25 精确匹配 + Dense 向量 + RRF + Rerank，
    # 极易漏召回或调错技能。我们 Phase 2 会把这里重构成工业级 Hybrid RAG + Rerank 路由！
    # ==============================================================================
    async def retrieve(self, task: str, lm: LM) -> tuple[list[Function], str, str]:
        """从技能库里挑出"这次任务可能用得上"的函数（技能检索路由）。

        ==== 大白话版 ====
        想象你是个新来的客服，面前有个巨大的"操作手册柜"，里面塞了 100 本手册。
        现在客户来了一个具体问题，你不可能把 100 本全读一遍（Token 爆炸 + 抓不住重点）。
        于是你找了个"老员工"（LLM），把 100 本手册的**目录**（函数签名 + docstring）拍给他，
        问他："客户要办这件事，你觉得哪几本用得上？"

        老员工看完，给你报了几个书名（函数名），还顺手写了他的思考过程。
        你拿着书名去柜子里取——**取不到的就跳过并警告**（老员工可能记错书名）。
        最后你把取到的几本手册正文交给真正干活的人（agent）。

        注意：这里只给了"目录"，没给"正文"。所以老员工是**只看名字和说明猜的**，
        并没有真的读过函数实现。这就是为什么它可能挑错、漏挑。

        ==== 技术说明 ====
        这是"检索增强"（retrieval）环节，只在三种情况下被调用（见
        create_skill_library_prompt.py:97-101）：
          - task["type"] == "prod"（生产评测，技能库可能很大）
          - task["type"] in ("test", "explore") 且开启了
            enable_retrieval_module_for_exploration
        其余情况走 get_functions_string() 直接全量塞入，不经过这里。

        实现方式是**纯 LLM 语义挑选**，没有任何向量检索：
          - 没有 BM25 / TF-IDF 关键词匹配
          - 没有 embedding 向量相似度（文件里的 embed() 函数从未被调用）
          - 没有 RRF 融合、没有 rerank 重排
        技能一多（30~100 个）就容易漏召回或挑错，这是本项目已知的瓶颈。

        Args:
            task: 任务的自然语言描述字符串（不是 dict，调用方已用
                get_task_string() 转成字符串）。
            lm: 用来做挑选的模型。注意它和真正执行任务的模型是同一个 LM 实例，
                但这次调用只做"选书"这一件事。

        Returns:
            (valid_functions, fns_string, reasoning) 三元组：
              - valid_functions: list[Function]，挑中且**确实存在于技能库**的函数。
                顺序 = LLM 报出的顺序，已去重（因为用 next() 按名字查，同名只取第一个）。
              - fns_string: str，把这些函数用 pretty 格式（签名 + docstring）拼成的大字符串，
                直接塞进下一步的 prompt。**注意不含函数体源码**。
              - reasoning: str，LLM 的 step_by_step_reasoning，即它为什么挑这几个。
                调用方通常用不到（多处写成 `_`），但调试时很有用。
        """
        # 取出技能库里全部函数（每个是 dict：name / args / docstring / source / is_synchronous）
        skills = self.get_functions()

        # 空库直接短路返回。第三个元素是个固定提示串，不是 LLM 的 reasoning
        if len(skills) == 0:
            return [], "", "<no skills available>"

        # 把"全部函数的目录"（签名 + docstring）塞进模板，让 LLM 挑名字。
        # 注意 predict_relevant_functions_templ 内部会对每个函数调用
        # format_function_as_pretty_string()，只输出 `# Skill: 签名` + docstring，
        # 不含函数体 —— 所以 LLM 是在"只看说明书标题"的情况下做判断的。
        response = await lm(
            [
                {
                    "role": "user",
                    "content": predict_relevant_functions_templ(
                        function_space=skills, task=task
                    ),
                }
            ],
            # 用 JSON Schema 强约束输出结构，避免 LLM 自由发挥导致解析失败。
            # 两个字段：先写推理（step_by_step_reasoning），再给名字列表
            # （relevant_function_names）。先推理后结论，是 CoT 的常见写法。
            json_schema=J.struct(
                step_by_step_reasoning=J.string(),
                relevant_function_names=J.list_of(J.struct(name=J.string())),
            ),
        )
        fns_string = ""
        valid_functions = []
        # 逐个校验 LLM 报回来的名字：可能带括号、可能拼错、可能幻觉出不存在的函数
        for function_name_struct in response["relevant_function_names"]:
            function_name = function_name_struct["name"]
            # LLM 经常把名字写成 "login(page, username)" 这种带签名的形式，
            # 这里截掉第一个 "(" 之后的部分，只留纯函数名
            if "(" in function_name:
                function_name = function_name[: function_name.index("(")]
            # 按名字回查技能库。找不到就是 None（LLM 幻觉或拼写错误）
            function = next((f for f in skills if f["name"] == function_name), None)
            if function is not None:
                # 找到了：拼进 fns_string（pretty 格式，签名 + docstring，无函数体）
                fns_string += format_function_as_pretty_string(function)
                valid_functions.append(function)
            else:
                # 找不到：只打警告，不抛异常。宁可少给几个函数，也不能让整个任务崩掉
                await aprint(
                    f"Warning: function returned from the retrieval step was not found in knowledge base: {function_name}"
                )

        # 第三个返回值是 LLM 的推理过程，调用方多半忽略（写成 `_`），
        # 但排查"为什么没挑中某个函数"时是唯一的线索
        self.last_retrieval_trace = {
            "mode": "llm",
            "query": task,
            "selected_names": [f["name"] for f in valid_functions],
        }
        return (valid_functions, fns_string, response["step_by_step_reasoning"])

    def retrieve_hybrid(
        self,
        task: str,
        top_k: int = 3,
        mode: Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"] = "hybrid_rerank",
        apply_gate: bool = True,
        router=None,
        layer_routing: Literal["flat", "two_tier"] = "flat",
        include_atomic_index: bool = True,
    ) -> tuple[list[Function], str, str]:
        """本地毫秒级混合检索路由（BM25 + Dense + RRF + Cross-Encoder Rerank + 置信度阈值门控）。

        支持 `layer_routing="two_tier"` 两级分层检索：
          - Tier 1 主检索池仅检索 Layer 1 Composite Workflows（消除原子原语造成的 Skill Shadowing，压缩前缀 Token）；
          - 若 Tier 1 未命中门控，则自动降级到 Tier 2 检索 Layer 0 Atomic Primitives（Top-2）作为 SlowPath 兜底工具；
          - 若技能库尚只有单一层级，则自动无缝退化为全池扁平检索。
        """
        from skillweaver.retrieval.hybrid_router import get_default_router

        skills = self.get_functions()
        if len(skills) == 0:
            self.last_retrieval_trace = {
                "mode": mode,
                "query": task,
                "latency_ms": 0.0,
                "gate_triggered": False,
                "selected_names": [],
                "candidates": [],
                "layer_routing": layer_routing,
                "tier_used": "empty",
            }
            return [], "", "<no skills available>"

        active_router = router or get_default_router()
        composite_skills = [s for s in skills if s.get("layer") == "composite"]
        atomic_skills = [s for s in skills if s.get("layer") == "atomic"]

        tier_used = "flat"
        tier1_gate_triggered = False

        if layer_routing == "two_tier" and composite_skills and atomic_skills:
            result = active_router.retrieve(
                query=task,
                skills=composite_skills,
                top_k=top_k,
                mode=mode,
                apply_gate=apply_gate,
            )
            if result.selected_skills:
                tier_used = "tier1_composite"
            else:
                tier1_gate_triggered = True
                result = active_router.retrieve(
                    query=task,
                    skills=atomic_skills,
                    top_k=min(top_k, 2),
                    mode=mode,
                    apply_gate=apply_gate,
                )
                tier_used = "tier2_atomic_fallback" if result.selected_skills else "gate_empty"
        else:
            if layer_routing == "two_tier":
                tier_used = "flat_single_layer"
            result = active_router.retrieve(
                query=task,
                skills=skills,
                top_k=top_k,
                mode=mode,
                apply_gate=apply_gate,
            )

        trace = result.to_trace_dict()
        trace["layer_routing"] = layer_routing
        trace["tier_used"] = tier_used
        trace["tier1_pool_size"] = len(composite_skills)
        trace["tier2_pool_size"] = len(atomic_skills)
        if tier1_gate_triggered:
            trace["tier1_gate_triggered"] = True
        self.last_retrieval_trace = trace

        valid_functions: list[Function] = result.selected_skills  # type: ignore[assignment]
        fns_string = "".join(
            format_function_as_pretty_string(fn) for fn in valid_functions
        )
        # Tier 1 命中 Composite 时，附带极紧凑 Layer 0 单行签名速查表（不进入 valid_functions，不干扰 FastPath 候选）
        if tier_used == "tier1_composite" and include_atomic_index and atomic_skills:
            atomic_index = format_atomic_signature_index(atomic_skills)
            if atomic_index:
                fns_string = fns_string + "\n" + atomic_index
                trace["atomic_index_count"] = len(atomic_skills)
        self.last_retrieval_trace = trace
        summary_lines = [
            f"[{mode}|{tier_used}] latency={result.latency_ms:.1f}ms | gate_triggered={result.gate_triggered} | selected={[f['name'] for f in valid_functions]}"
        ]
        for c in result.candidates[:5]:
            summary_lines.append(
                f" - {c.name}: bm25={c.bm25_score:.2f} dense={c.dense_score:.3f} rrf={c.rrf_score:.4f} rerank_prob={c.rerank_prob} selected={c.selected}"
            )
        return valid_functions, fns_string, "\n".join(summary_lines)

    def get_browser_use_controller(self, function_names: list[str], debug=False):
        """
        Create a controller for interfacing with Browser-Use.

        For example,

        ```python
        from skillweaver.knowledge_base import load_knowledge_base
        from skillweaver.lm import LM
        from browser_use import Agent

        lm = LM('gpt-4o')
        kb = load_knowledge_base("path/to/knowledge_base")
        task = ...
        (functions, _, _) = kb.retrieve(task, lm)
        controller = kb.get_browser_use_controller(functions)
        agent = Agent(
            task=task,
            controller=controller,
        )
        ```

        NOTE: Exception tracking cannot be done with Browser Use controller.
        If used in a subprocess, this function must be instantiated after
        containers have been created and environment variables have been set
        appropriately.
        """

        # Perform import inside function in case people don't want to install browser-use.
        from browser_use import Controller

        # Functions that were parsed using the abstract syntax tree.
        parsed_functions = {
            function["name"]: function
            for function in self.get_functions(force_return_all=True)
        }
        assert all(
            function_name in parsed_functions for function_name in function_names
        ), "All function names must be present in the knowledge base."

        controller = Controller()

        # Capture functions
        CAPTURE_CODE_SNIPPET = f"""
for function_name in {function_names}:
    functions[function_name] = locals()[function_name]
"""

        IMPORTS = "import asyncio, re"

        CODE = f"""
{IMPORTS}

{self.code}

{CAPTURE_CODE_SNIPPET}     
"""

        # Extract pointers to the function objects
        function_objects = {}
        exec(CODE, globals(), {"functions": function_objects})

        # Identify function parameters.
        function_docs = {
            function_name: prune_docstring(function["docstring"])
            for function_name, function in parsed_functions.items()
        }

        # Set up a sandbox code block for the functions to be added.
        sandbox_code = ""
        for function_name, function in parsed_functions.items():
            if function_name not in function_names:
                continue

            function_ast = ast.parse(function["source"]).body[0]
            assert isinstance(function_ast, (ast.FunctionDef, ast.AsyncFunctionDef))

            for arg in function_ast.args.args:
                if arg.arg == "page":
                    # Rename first 'page' parameter to 'browser' (which is what browser-use expects)
                    arg.annotation = None
                    arg.arg = "browser"
                else:
                    # Add 'str' annotations to unannotated arguments.
                    if arg.annotation is None:
                        arg.annotation = ast.Name(id="str")

            modified_signature_function_source = astor.to_source(function_ast)
            modified_signature_string = modified_signature_function_source[
                : modified_signature_function_source.index(")") + 1
            ]

            if not isinstance(function_ast, ast.AsyncFunctionDef):
                modified_signature_string = "async " + modified_signature_string
            maybe_await = "await " if not function["is_synchronous"] else ""
            sandbox_code += f"""

@controller.action(function_docs['{function_name}'])
{modified_signature_string}:
    global function_objects
    page = await browser.get_current_page()
    arguments = {{k: v for k, v in locals().items() if k not in ['page', 'browser']}}
    return {maybe_await} function_objects['{function_name}'](page, **arguments)

            """

        if debug:
            with open("sandbox_code.py", "w") as f:
                f.write(sandbox_code)

            print(function_objects.keys())

        exec(
            sandbox_code,
            {
                **globals(),
                "function_objects": function_objects,
                "function_docs": function_docs,
                "controller": controller,
            },
        )

        return controller


def load_knowledge_base(prefix_path: str, discard_references=False):
    with open(prefix_path + "_code.py") as f:
        code = f.read()

    try:
        with open(prefix_path + "_metadata.json") as f:
            metadata = json.load(f)
    except FileNotFoundError as exc:
        raise ValueError("Skill library metadata is required. Rebuild the library.") from exc
    validate_library_metadata(code, metadata)

    try:
        with open(prefix_path + "_semantic_knowledge.txt") as f:
            semantic_knowledge = f.read()
    except FileNotFoundError:
        semantic_knowledge = ""

    kb = KnowledgeBase(code, metadata, semantic_knowledge)

    if discard_references:
        for fn_name in kb.metadata["functions"].keys():
            kb.metadata["functions"][fn_name]["references"] = []

    return kb
