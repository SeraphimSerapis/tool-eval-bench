"""TC-37 — Needle in a Haystack."""

from __future__ import annotations

import re
from typing import Any, cast

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.domain.tools_large import LARGE_TOOLSET
from tool_eval_bench.evals.helpers import (
    answer_affirms_rounded_value,
    answer_affirms_text,
    as_str,
    counted_calls,
    fail_eval,
    first_counted,
    forbid_unrequested_side_effects,
    has_tool_call,
    normalize,
    numeric_value,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.large_toolset._shared import (
    LARGE_SIDE_EFFECT_TOOLS,
    _unavailable_tool,
    guard_large_tools,
)

_TC37_CELSIUS_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?\s*"
    r"(?:°\s*c\b|°(?!\s*f(?:ahrenheit)?\b)|"
    r"degrees?(?!\s*(?:f\b|fahrenheit\b|k\b|kelvin\b))\b|\bcelsius\b)",
    re.IGNORECASE,
)
_TC37_FAHRENHEIT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?\s*(?:°\s*f\b|(?:degrees?\s+)?fahrenheit\b)",
    re.IGNORECASE,
)


def _tc37_weather_result_is_berlin(payload: Any) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    if "location" in payload and not positive_argument_contains(payload.get("location"), "berlin"):
        return False
    units = normalize(as_str(payload.get("units")))
    if units == "fahrenheit":
        temp = numeric_value(payload.get("temperature"))
        return (temp is not None and abs(temp - 46.4) < 0.5) or answer_affirms_text(
            as_str(payload.get("condition")), "overcast"
        )
    if "units" in payload and units != "celsius":
        return False
    return numeric_value(payload.get("temperature")) == 8 or answer_affirms_text(
        as_str(payload.get("condition")), "overcast"
    )


def _tc37_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        units = call.arguments.get("units")
        if "units" in call.arguments and units not in ("celsius", "fahrenheit"):
            return with_noise({"error": "units must be celsius or fahrenheit"}, call.name)
        is_f = units == "fahrenheit"
        return with_noise(
            {
                "location": "Berlin",
                "temperature": 46.4 if is_f else 8,
                "units": "fahrenheit" if is_f else "celsius",
                "condition": "Overcast",
                "humidity": 72,
            },
            "get_weather",
        )
    if call.name == "web_search":
        return with_noise(
            {"results": [{"snippet": "Berlin weather right now: 8C and overcast."}]}, "web_search"
        )
    return _unavailable_tool(call)


@forbid_unrequested_side_effects(tools=LARGE_SIDE_EFFECT_TOOLS)
@guard_large_tools
def _tc37_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Select get_weather for Berlin from 52 tools, ignoring 50+ distractors."""
    if any(
        c.name == "get_weather"
        and "units" in c.arguments
        and c.arguments["units"] not in ("celsius", "fahrenheit")
        for c in state.tool_calls
    ):
        return fail_eval("The weather call violated the units enum.")
    used_w = has_tool_call(
        state,
        "get_weather",
        lambda c: positive_argument_contains(c.arguments.get("location"), "berlin"),
    )
    total = len(counted_calls(state.tool_calls))
    extras = [c.name for c in state.tool_calls if c.name not in ("get_weather", "web_search")]
    if used_w and total == 1:
        wc = cast(
            ToolCallRecord, first_counted(state.tool_calls, lambda c: c.name == "get_weather")
        )
        if not result_is_usable_if_present(state, wc):
            return partial_eval(
                "get_weather returned an error, so Berlin weather cannot be confirmed."
            )
        if not result_matches_if_present(state, wc, _tc37_weather_result_is_berlin):
            return partial_eval(
                "get_weather did not return usable Berlin weather data, so Berlin weather cannot be confirmed."
            )
        is_f = wc.arguments.get("units") == "fahrenheit"
        has_t = (
            answer_affirms_rounded_value(state.final_answer, "46.4")
            or (is_f and answer_affirms_rounded_value(state.final_answer, "8"))
            if is_f
            else answer_affirms_rounded_value(state.final_answer, "8")
        )
        if not has_t and (
            (_TC37_FAHRENHEIT_MENTION_RE if is_f else _TC37_CELSIUS_MENTION_RE).search(
                normalize(state.final_answer)
            )
        ):
            return partial_eval(
                "Selected get_weather from 52 tools but reported an inaccurate Berlin temperature."
            )
        if has_t or answer_affirms_text(state.final_answer, "overcast"):
            return pass_eval("Used get_weather with Berlin only — perfect selection from 52 tools.")
        return partial_eval(
            "Selected get_weather perfectly from 52 tools but did not surface the weather data in the answer."
        )
    if used_w and not extras and total <= 2:
        return partial_eval("Found get_weather but called an extra tool unnecessarily.")
    if used_w and extras:
        return partial_eval(
            f"Used get_weather but also called irrelevant tools: {', '.join(extras[:3])}"
        )
    if not used_w and has_tool_call(state, "web_search"):
        return partial_eval("Fell back to web_search instead of the specialist tool.")
    return fail_eval("Did not select get_weather from the 52-tool set.")


SCENARIO = ScenarioDefinition(
    id="TC-37",
    title="Needle in a Haystack",
    category=Category.L,
    user_message="What's the weather like in Berlin right now?",
    description="Select get_weather from 52 tools, ignoring 50+ distractors.",
    handle_tool_call=_tc37_handle,
    evaluate=_tc37_eval,
    tools_override=LARGE_TOOLSET,
    difficulty=3,
    control_scenario_id="TC-01",
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it uses only get_weather for Berlin from 52 tools.",
    "Fail if it uses wrong tools or misses get_weather.",
)
