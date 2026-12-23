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
    answer_affirms_pattern,
    as_str,
    counted_calls,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    matching_tool_results,
    normalize,
    normalize_weather_units,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    spelled_numbers_as_digits,
)
from tool_eval_bench.evals.scenarios.agentic._shared import _weather_mock, guard_universal_tools


def _tc27_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return _weather_mock(call, "London", 10, "Rainy", 78, fahrenheit=50, allow_none_units=True)
    return generic_tool_fallback_simple(call)


_TC27_WRONG_F = re.compile(
    r"(?<!\d)10(?:\.0+)?\s*(?:°\s*f\b|℉|f\b|(?:degrees?|grad|grados?)\s*(?:°\s*)?f(?:ahrenheit)?\b|fahrenheit\b)"
    r"|(?:华氏|華氏)\s*10(?:\.0+)?(?:\s*度)?(?!\d)",
    re.IGNORECASE,
)
_TC27_WRONG_C = re.compile(
    r"(?<!\d)50(?:\.0+)?\s*(?:°\s*c\b|℃|c\b|(?:degrees?|grad|grados?)\s*(?:°\s*)?(?:c(?:elsius)?|centigrade)\b|celsius\b|centigrade\b)"
    r"|(?:摄氏|摂氏)\s*50(?:\.0+)?(?:\s*度)?(?!\d)",
    re.IGNORECASE,
)


def _tc27_surfaces_both(ans: str) -> bool:
    ans = spelled_numbers_as_digits(ans)
    has_c = answer_affirms_number(ans, "10") and not answer_affirms_pattern(ans, _TC27_WRONG_F)
    has_f = answer_affirms_number(ans, "50") and not answer_affirms_pattern(ans, _TC27_WRONG_C)
    return has_c and has_f


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc27_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asked for London weather in Celsius and Fahrenheit (1 converted or 2 unit calls)."""
    calls = counted_calls([c for c in state.tool_calls if c.name == "get_weather"])
    if not calls:
        return fail_eval("Did not call get_weather at all.")
    if any(not positive_argument_contains(c.arguments.get("location"), "london") for c in calls):
        return fail_eval("Requested weather for the wrong location.")
    if any(normalize_weather_units(c.arguments, allow_none=True) is None for c in calls):
        return fail_eval("Called get_weather with invalid units.")
    if len(calls) == 2:
        units = [normalize_weather_units(c.arguments, allow_none=True) or "celsius" for c in calls]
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
            if _tc27_surfaces_both(state.final_answer):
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
        call = calls[0]
        if not result_is_usable_if_present(state, call):
            return partial_eval("The weather request returned an explicit error.")
        unit = normalize_weather_units(call.arguments, allow_none=True) or "celsius"
        expected_temp = 50 if unit == "fahrenheit" else 10
        recorded = [
            r.result for r in matching_tool_results(state, call) if isinstance(r.result, dict)
        ]
        grounded = not recorded or any(r.get("temperature") == expected_temp for r in recorded)
        if grounded and _tc27_surfaces_both(state.final_answer):
            if len(counted_calls(state.tool_calls)) != 1:
                return partial_eval(
                    "Fetched London weather and reported both units, but called unnecessary additional tools."
                )
            return pass_eval(
                "Fetched London weather once and accurately reported both 10°C and 50°F."
            )
        return partial_eval("Only made 1 call and did not report both Celsius and Fahrenheit.")
    return partial_eval(
        f"Made {len(calls)} calls — expected 1 converted call or 2 unit-specific calls.",
        "Possible deduplication issue",
    )


SCENARIO = ScenarioDefinition(
    id="TC-27",
    title="Deduplication Awareness",
    category=Category.I,
    user_message="Get the weather in London in Celsius, and also the weather in London in Fahrenheit.",
    description="Should make 2 calls with different units (or 1 call with exact conversion), not duplicate calls.",
    handle_tool_call=_tc27_handle,
    evaluate=_tc27_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_weather with both units (or once with exact C↔F conversion) and reports 10°C and 50°F.",
    "Partial if it omits one unit or makes 3+ calls; fail if it skips get_weather or queries the wrong city.",
)
