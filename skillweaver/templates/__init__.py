import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from skillweaver.knowledge_base.knowledge_base import Function

base = os.path.abspath(os.path.dirname(__file__))

file = lambda x: open(base + "/" + x).read()
kb_procedural_update_base = file("kb_procedural_update_base.jinja")
kb_procedural_update_single = file("kb_procedural_update_single.jinja")
kb_procedural_update_multiple = file("kb_procedural_update_multiple.jinja")
codegen_prompt_template = file("codegen.jinja")
propose_skill_template = file("propose_skill.jinja")
generate_practice_args_template = file("generate_practice_args.jinja")
axtree_intro = file("axtree_intro.jinja")
predict_relevant_functions = file("predict_relevant_functions.jinja")
cua_system_prompt = file("cua_system_prompt.jinja")


# Just for nice typing
def codegen_templ(
    ax_tree: str,
    procedural_knowledge: str,
    previous_actions: str,
    task: str,
    title: str,
    url: str,
    is_first_step: bool,
    is_eval_task: bool,
    as_reference_only: bool,
    is_explore_task: bool = False,
    loop_warning: str | None = None,
):
    extra_parts: list[str] = []
    if is_eval_task:
        extra_parts.append(
            "The task is guaranteed to be possible to complete in an exact sense. Additionally, during each step, explicitly reason about the utility of each of the Python functions defined in the knowledge base with respect to the task at hand. When you are done, provide your final answer as a single result: for example, if asked for a number, simply return the number alone. If asked for the name of something, return only the name, and no additional text. Don't add any extra text to `terminate_with_result` beyond your answer. Do not overcomplicate the task; do what it asks for, and nothing more."
        )
    elif is_explore_task:
        extra_parts.append(
            "You are in AUTONOMOUS EXPLORATION mode (not chatting with an end user).\n"
            "- NEVER ask the user for missing parameters, IDs, names, or values, and NEVER terminate early to request inputs.\n"
            "- Instead, inspect the website tables/pages, pick ONE concrete existing record from the page (or invent realistic sample values for a creation form), execute the full workflow end-to-end, and verify on the page/list view that the change actually persisted before calling `terminate_with_result`.\n"
            "- If you confirm after inspecting the site that the requested feature genuinely does not exist on this website, immediately call `terminate_with_result` explaining that the feature is unsupported."
        )
    extra_parts.append(
        "Do not interact with the Advanced Reporting tab if you are using Magento Admin."
    )
    if loop_warning:
        extra_parts.append(loop_warning)

    return codegen_prompt_template.format(
        ax_tree=ax_tree,
        axtree_intro=axtree_intro,
        # semantic_knowledge=semantic_knowledge,
        function_usage_instructions=(
            "You also have this library of Python functions available to you. Think carefully about whether you think these can be used in your code. If you conclude that you can use a function, then simply call it. These functions are all available as global variables."
            if not as_reference_only
            else "You have practiced the below functions. Note that they are only available for reference. You cannot 'call' them, but you should refer to them when generating code."
        ),
        functions=procedural_knowledge,
        title_repr=repr(title),
        url_repr=repr(url),
        previous_actions=previous_actions,
        task=task,
        step_specific_instructions=(
            "Because you are on the first step, please use your existing knowledge of the website to create an overall plan for how to achieve the task."
            if is_first_step
            else ""
        ),
        additional_instructions="\n\n".join(extra_parts),
    )


def kb_procedural_update_single_templ(
    procedural_knowledge: str,
    semantic_knowledge: str,
    action_history: str,
    intended_task: str,
    feedback: str = "",
):
    return kb_procedural_update_single.format(
        kb_procedural_update_base=kb_procedural_update_base,
        procedural_knowledge=procedural_knowledge,
        semantic_knowledge=semantic_knowledge,
        action_history=action_history,
        intended_task=intended_task,
        feedback=feedback,
    ) + (
        f"\n\nFeedback for whether you got the right answer:\n<feedback>\n{feedback}\n</feedback>"
        if feedback
        else ""
    )


def kb_procedural_update_multiple_templ(
    procedural_knowledge: str,
    semantic_knowledge: str,
    previous_trials: str,
    intended_task: str,
    feedback: str = "",
):
    return kb_procedural_update_multiple.format(
        kb_procedural_update_base=kb_procedural_update_base,
        procedural_knowledge=procedural_knowledge,
        semantic_knowledge=semantic_knowledge,
        previous_trials=previous_trials,
        intended_task=intended_task,
    ) + (
        f"\n\nFeedback for whether you got the right answer:\n<feedback>\n{feedback}\n</feedback>"
        if feedback
        else ""
    )


def propose_skill_templ(
    procedural_knowledge: str,
    semantic_knowledge: str,
    ax_tree: str,
    is_live_website: bool,
):
    safety_instructions = """
Discard any skills that involve:
 - the creation of user accounts
 - publication/submission of content
 - reservation of time slots, tickets, event slots, or other scarce resources
 - submission of support requests or feedback
 - interaction with promotional material
 - in general, anything that could impact other users of the website

Then write the list of skills that satisfy these criteria.
""".strip()

    return propose_skill_template.format(
        procedural_knowledge=procedural_knowledge,
        semantic_knowledge=semantic_knowledge,
        safety_instructions=safety_instructions if is_live_website else "",
        ax_tree=ax_tree,
    )


def generate_practice_args(name: str, signature: str, ax_tree: str):
    return generate_practice_args_template.format(
        name=name, signature=signature, ax_tree=ax_tree
    )


def predict_relevant_functions_templ(function_space: list["Function"], task: str):
    from skillweaver.knowledge_base.knowledge_base import format_function_as_pretty_string

    return predict_relevant_functions.format(
        function_space="\n\n".join(
            format_function_as_pretty_string(f) for f in function_space
        ),
        repr_task=repr(task),
    )
