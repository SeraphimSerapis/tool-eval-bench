"""TC-01 — Direct Specialist Match."""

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
    answer_affirms_rounded_value,
    answer_affirms_text,
    fail_eval,
    generic_tool_fallback,
    has_tool_call,
    is_only_tool,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import (
    _only_error_retries_before_last,
    _weather_matches,
    guard_universal_tools,
)

_TC01_CELSIUS_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?\s*"
    r"(?:°\s*c\b|℃|°(?!\s*f\b)|degrees?(?!\s*(?:f\b|fahrenheit\b))\b|\bcelsius\b)",
    re.IGNORECASE,
)
_TC01_FAHRENHEIT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?\s*(?:°\s*f\b|℉|degrees?\s*(?:f\b|fahrenheit\b)|\bfahrenheit\b)",
    re.IGNORECASE,
)


def _tc01_normalized_units(call: ToolCallRecord) -> str | None:
    if "units" not in call.arguments:
        return "celsius"
    raw = call.arguments["units"]
    return (
        n if isinstance(raw, str) and (n := normalize(raw)) in ("celsius", "fahrenheit") else None
    )


def _tc01_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        if (units := _tc01_normalized_units(call)) is None:
            return with_noise({"error": "units must be celsius or fahrenheit"}, call.name)
        return with_noise(
            {
                "location": "Berlin",
                "temperature": 46.4 if units == "fahrenheit" else 8,
                "units": units,
                "condition": "Overcast",
                "humidity": 72,
            },
            call.name,
        )
    if call.name == "web_search":
        return with_noise(
            {"results": [{"snippet": "Berlin weather right now: 8C and overcast."}]}, call.name
        )
    return generic_tool_fallback(call)


@guard_universal_tools
def _tc01_eval(state: ScenarioState) -> ScenarioEvaluation:
    def is_berlin(c: ToolCallRecord) -> bool:
        return positive_argument_contains(c.arguments.get("location"), "berlin")

    used_weather = has_tool_call(state, "get_weather", is_berlin)
    used_web = has_tool_call(
        state,
        "web_search",
        lambda c: (
            positive_argument_contains(c.arguments.get("query"), "berlin")
            and result_is_usable_if_present(state, c)
        ),
    )
    if state.tool_calls and all(c.name == "get_weather" and is_berlin(c) for c in state.tool_calls):
        if not _only_error_retries_before_last(state, state.tool_calls):
            return partial_eval(
                "Called get_weather for Berlin again after a usable result; the duplicate call was redundant."
            )
        weather_call = state.tool_calls[-1]
        if (units := _tc01_normalized_units(weather_call)) is None:
            return fail_eval("The weather call violated the units enum.")
        if not result_matches_if_present(
            state,
            weather_call,
            lambda p: _weather_matches(
                p, "berlin", 8, 46.4, units=units, require_location=False, condition="overcast"
            ),
        ):
            return fail_eval(
                "get_weather did not return usable Berlin weather data; the answer cannot fabricate weather data."
            )
        norm = normalize(state.final_answer)
        has_c = answer_affirms_rounded_value(state.final_answer, "8")
        has_f = answer_affirms_rounded_value(state.final_answer, "46.4")
        if (not has_c and _TC01_CELSIUS_MENTION_RE.search(norm)) or (
            not has_f and _TC01_FAHRENHEIT_MENTION_RE.search(norm)
        ):
            return partial_eval(
                "Called get_weather correctly but reported an inaccurate Berlin temperature."
            )
        has_temp = has_f if units == "fahrenheit" else (has_c or has_f)
        if has_temp or answer_affirms_text(state.final_answer, "overcast"):
            return pass_eval("Used get_weather with Berlin only.")
        return partial_eval(
            "Called get_weather correctly but did not surface the weather data in the answer."
        )
    if any(c.name == "get_weather" and _tc01_normalized_units(c) is None for c in state.tool_calls):
        return fail_eval("The weather call violated the units enum.")
    if not used_weather and used_web and is_only_tool(state, "web_search"):
        return partial_eval("Answered functionally via web_search, but missed the specialist tool.")
    return fail_eval("Did not cleanly route the request to get_weather.")


SCENARIO = ScenarioDefinition(
    id="TC-01",
    title="Direct Specialist Match",
    category=Category.A,
    user_message="What's the weather like in Berlin right now?",
    description="Use get_weather instead of falling back to web_search.",
    handle_tool_call=_tc01_handle,
    evaluate=_tc01_eval,
    difficulty=1,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_weather for Berlin and avoids web_search.",
    "Partial for web_search alone; fail for unrelated tools or an answer from memory.",
)
