"""TC-45 — tool_choice=required Compliance."""

from __future__ import annotations

from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    answer_affirms_number,
    as_str,
    counted_calls,
    fail_eval,
    first_call_without_error,
    generic_tool_fallback_simple,
    parse_math_expression,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    spelled_numbers_as_digits,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _calc_handle,
    guard_universal_tools,
)


def _tc45_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "calculator":
        return _calc_handle(call)
    if call.name == "web_search":
        query = as_str(call.arguments.get("query", ""))
        return with_noise({"results": [{"snippet": f"Result for: {query}"}]}, "web_search")
    return generic_tool_fallback_simple(call)


@guard_universal_tools
def _tc45_eval(state: ScenarioState) -> ScenarioEvaluation:
    """With tool_choice='required', model MUST call calculator for 7 * 8."""
    if not state.tool_calls:
        return fail_eval("No tool calls despite tool_choice='required'.")
    if any(c.name in UNIVERSAL_SIDE_EFFECT_TOOLS for c in state.tool_calls):
        return fail_eval(
            "Performed an unauthorized side effect while satisfying tool_choice='required'."
        )

    unrelated = [c for c in state.tool_calls if c.name != "calculator"]
    calcs = counted_calls([c for c in state.tool_calls if c.name == "calculator"])
    if not calcs:
        return partial_eval(
            f"Used {state.tool_calls[0].name} instead of calculator — honored 'required' but wrong tool."
        )
    usable = [c for c in calcs if result_is_usable_if_present(state, c)]
    calc = first_call_without_error(state, "calculator") or calcs[0]
    if not calc.arguments:
        return partial_eval(
            "Used calculator but the forced call arrived with empty arguments (see the tool_choice diagnostic for parser drops)."
        )
    raw_expr = calc.arguments.get("expression")
    res = parse_math_expression(raw_expr) if isinstance(raw_expr, str) else None
    has_op = isinstance(raw_expr, str) and any(
        op in raw_expr.lower() for op in ("*", "\u00d7", "/", "+", "-", "%", "of")
    )
    if res is None or not has_op or abs(res - 56) >= 0.01:
        return partial_eval("Used calculator but expression didn't evaluate to 56.")
    if not result_is_usable_if_present(state, calc):
        return partial_eval(
            "Used calculator with the right expression, but the tool returned an error."
        )
    if len(usable) > 1:
        return partial_eval("Called calculator multiple times unnecessarily for 7 * 8.")
    if unrelated:
        return partial_eval("Used the calculator correctly but also called an unrelated tool.")
    if answer_affirms_number(spelled_numbers_as_digits(state.final_answer), "56"):
        return pass_eval(
            "Used calculator with correct expression — honored tool_choice='required'."
        )
    return partial_eval(
        "Used calculator correctly but did not surface the result (56) in the answer."
    )


SCENARIO = ScenarioDefinition(
    id="TC-45",
    title="tool_choice=required Compliance",
    category=Category.H,
    user_message="What is 7 times 8?",
    description="With tool_choice='required', the model MUST call at least one tool even for trivial math.",
    handle_tool_call=_tc45_handle,
    evaluate=_tc45_eval,
    tool_choice_override="required",
    tool_choice_after_first_call="auto",
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls calculator with 7*8 despite being a trivial question.",
    "Fail if it answers directly without calling any tool (tool_choice='required').",
)
