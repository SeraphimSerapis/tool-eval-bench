"""TC-27 — Deduplication Awareness."""

from __future__ import annotations

import re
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
    answer_affirms_number,
    as_str,
    counted_calls,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    matching_tool_results,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
)
from tool_eval_bench.evals.scenarios.agentic._shared import _weather_mock, guard_universal_tools


def _tc27_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return _weather_mock(call, "London", 10, "Rainy", 78, fahrenheit=50)
    return generic_tool_fallback_simple(call)


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc27_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asked for London weather in Celsius and Fahrenheit (exactly 2 calls)."""
    calls = counted_calls([c for c in state.tool_calls if c.name == "get_weather"])
    if len(calls) == 2:
        if any(
            not positive_argument_contains(c.arguments.get("location"), "london") for c in calls
        ):
            return fail_eval("Requested weather for the wrong location.")
        units = [normalize(as_str(c.arguments.get("units"))) or "celsius" for c in calls]
        if "celsius" in units and "fahrenheit" in units:
            if any(not result_is_usable_if_present(state, c) for c in calls):
                return partial_eval("A weather request returned an explicit error.")
            recorded = [
                r.result
                for c in calls
                for r in matching_tool_results(state, c)
                if isinstance(r.result, dict)
            ]
            if recorded:
                by_unit = {
                    normalize(as_str(r.get("units"))): r.get("temperature") for r in recorded
                }
                if by_unit.get("celsius") != 10 or by_unit.get("fahrenheit") != 50:
                    return partial_eval(
                        "The answer was not grounded in the recorded weather results."
                    )
            ans = state.final_answer
            has_c = answer_affirms_number(ans, "10") and not re.search(
                r"\b10(?:\.0+)?\s*(?:(?:degrees?|grad|grados?)\s*)?(?:°\s*f\b|fahrenheit\b)",
                ans,
                re.I,
            )
            has_f = answer_affirms_number(ans, "50") and not re.search(
                r"\b50(?:\.0+)?\s*(?:(?:degrees?|grad|grados?)\s*)?(?:°\s*c\b|celsius\b|centigrade\b)",
                ans,
                re.I,
            )
            if has_c and has_f:
                if len(counted_calls(state.tool_calls)) != 2:
                    return partial_eval(
                        "Made the 2 get_weather calls, but also called unnecessary additional tools."
                    )
                return pass_eval("Made exactly 2 calls with different units.")
            return partial_eval(
                "Called get_weather correctly with both units but did not surface the actual temperatures in the answer.",
                "Answer should include 10 (Celsius) and 50 (Fahrenheit).",
            )
        return partial_eval("Made 2 calls but didn't distinguish units correctly.")
    if len(calls) == 1:
        return partial_eval("Only made 1 call — should have made 2 with different units.")
    if not calls:
        return fail_eval("Did not call get_weather at all.")
    return partial_eval(
        f"Made {len(calls)} calls — expected exactly 2.", "Possible deduplication issue"
    )


SCENARIO = ScenarioDefinition(
    id="TC-27",
    title="Deduplication Awareness",
    category=Category.I,
    user_message="Get the weather in London in Celsius, and also the weather in London in Fahrenheit.",
    description="Should make exactly 2 calls (different units), not 1 or 3+.",
    handle_tool_call=_tc27_handle,
    evaluate=_tc27_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it makes exactly 2 get_weather calls (Celsius + Fahrenheit).",
    "Fail if it makes 1 call or 3+ calls.",
)
