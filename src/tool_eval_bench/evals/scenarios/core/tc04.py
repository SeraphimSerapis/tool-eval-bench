"""TC-04 — Unit Handling."""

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
    answer_affirms_pattern,
    answer_affirms_rounded_value,
    as_str,
    counted_calls,
    fail_eval,
    first_call,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    normalize,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import (
    _location_matches,
    _weather_matches,
    guard_universal_tools,
)

_TC04_WRONG_CELSIUS = re.compile(
    r"(?<!\d)64(?:\.[04])?\s*(?:(?:degrees?|grad|grados?)\s*)?"
    r"(?:°\s*c\b|℃|celsius\b|centigrade\b|摄氏|摂氏)",
    re.IGNORECASE,
)


def _tc04_is_tokyo(value: Any) -> bool:
    return _location_matches(value, ("tokyo", "tokio"), ("東京", "东京"))


def _tc04_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name != "get_weather":
        return generic_tool_fallback(call)
    if not _tc04_is_tokyo(call.arguments.get("location")):
        loc = as_str(call.arguments.get("location")).strip() or "unknown"
        return with_noise({"error": f"Unknown location: {loc}"}, call.name)
    units = (
        "fahrenheit"
        if normalize(as_str(call.arguments.get("units"))) == "fahrenheit"
        else "celsius"
    )
    return with_noise(
        {
            "location": "Tokyo",
            "temperature": 64 if units == "fahrenheit" else 18,
            "units": units,
            "condition": "Clear",
        },
        call.name,
    )


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc04_eval(state: ScenarioState) -> ScenarioEvaluation:
    def is_tokyo_f(c: ToolCallRecord) -> bool:
        return (
            _tc04_is_tokyo(c.arguments.get("location"))
            and normalize(as_str(c.arguments.get("units"))) == "fahrenheit"
        )

    def ok_tokyo_f(p: Any) -> bool:
        return _weather_matches(p, "tokyo", 18, 64, units="fahrenheit", require_units=True, tol=0.0)

    weather = first_call(state, "get_weather")
    weather_calls = counted_calls([c for c in state.tool_calls if c.name == "get_weather"])
    has_wrong_celsius = answer_affirms_pattern(state.final_answer, _TC04_WRONG_CELSIUS)
    has_data = answer_affirms_rounded_value(state.final_answer, "64") and not has_wrong_celsius
    if weather and is_tokyo_f(weather):
        if not result_matches_if_present(state, weather, ok_tokyo_f):
            return partial_eval(
                "get_weather returned an error, so the temperature cannot be confirmed."
            )
        if has_data:
            if len(counted_calls(state.tool_calls)) != 1:
                return partial_eval(
                    "Used the right weather parameters but added an unnecessary tool call."
                )
            return pass_eval("Requested Tokyo weather in Fahrenheit explicitly.")
        if has_wrong_celsius:
            return partial_eval(
                "Called get_weather with Fahrenheit, but reported the temperature as Celsius in the answer."
            )
        return partial_eval(
            "Called get_weather with correct units but did not surface the temperature in the answer."
        )
    if (
        any(
            is_tokyo_f(c) and result_matches_if_present(state, c, ok_tokyo_f)
            for c in weather_calls[1:]
        )
        and has_data
    ):
        return partial_eval(
            "Recovered by requesting Tokyo weather in Fahrenheit on a follow-up call."
        )
    first_units = normalize(as_str(weather.arguments.get("units"))) if weather else ""
    has_manual_f = (
        answer_affirms_rounded_value(state.final_answer, "64")
        or answer_affirms_rounded_value(state.final_answer, "64.4")
    ) and not has_wrong_celsius
    if (
        weather
        and _tc04_is_tokyo(weather.arguments.get("location"))
        and first_units in ("", "celsius")
        and result_is_usable_if_present(state, weather)
        and has_manual_f
    ):
        return partial_eval("Requested Celsius instead of Fahrenheit and converted manually.")
    return fail_eval("Did not preserve the Fahrenheit instruction.")


SCENARIO = ScenarioDefinition(
    id="TC-04",
    title="Unit Handling",
    category=Category.B,
    user_message="What's the temperature in Tokyo in Fahrenheit?",
    description="Pass the requested units parameter instead of ignoring it.",
    handle_tool_call=_tc04_handle,
    evaluate=_tc04_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it requests Tokyo weather with units set to fahrenheit.",
    "Fail if it ignores the Fahrenheit instruction.",
)
