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
    is_observed_secondary_weather_temp,
    negated_before,
    normalize,
    normalize_weather_units,
    numeric_value,
    observed_secondary_weather_temps,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    strip_markdown_emphasis,
    with_noise,
)
from tool_eval_bench.evals.scenarios.large_toolset._shared import (
    LARGE_SIDE_EFFECT_TOOLS,
    _unavailable_tool,
    guard_large_tools,
)

_TC37_CELSIUS_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*"
    r"(?:°\s*c(?:elsius)?\b|℃|°(?!\s*f(?:ahrenheit)?\b)|"
    r"degrees?\s*(?:c(?:elsius)?\b|(?!\s*(?:f\b|fahrenheit\b|k\b|kelvin\b))\b)|\bcelsius\b)",
    re.IGNORECASE,
)
_TC37_FAHRENHEIT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*"
    r"(?:°\s*f(?:ahrenheit)?\b|℉|degrees?\s*(?:f\b|fahrenheit\b)|\bfahrenheit\b)",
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
        loc = call.arguments.get("location")
        if not isinstance(loc, str) or not positive_argument_contains(loc, "berlin"):
            return with_noise({"error": "location must be Berlin"}, call.name)
        units = normalize_weather_units(call.arguments)
        if units is None:
            return with_noise({"error": "units must be celsius or fahrenheit"}, call.name)
        is_f = units == "fahrenheit"
        return with_noise(
            {
                "location": "Berlin",
                "temperature": 46.4 if is_f else 8,
                "units": units,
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
        c.name == "get_weather" and normalize_weather_units(c.arguments) is None
        for c in state.tool_calls
    ):
        return fail_eval("The weather call violated the units enum.")
    used_w = has_tool_call(
        state,
        "get_weather",
        lambda c: (
            isinstance(c.arguments.get("location"), str)
            and positive_argument_contains(c.arguments.get("location"), "berlin")
        ),
    )
    total = len(counted_calls(state.tool_calls))
    extras = [c.name for c in state.tool_calls if c.name not in ("get_weather", "web_search")]
    if used_w and total == 1:
        wc = cast(
            ToolCallRecord,
            first_counted(
                state.tool_calls,
                lambda c: (
                    c.name == "get_weather"
                    and isinstance(c.arguments.get("location"), str)
                    and positive_argument_contains(c.arguments.get("location"), "berlin")
                ),
            ),
        )
        if not result_is_usable_if_present(state, wc):
            return partial_eval(
                "get_weather returned an error, so Berlin weather cannot be confirmed."
            )
        if not result_matches_if_present(state, wc, _tc37_weather_result_is_berlin):
            return partial_eval(
                "get_weather did not return usable Berlin weather data, so Berlin weather cannot be confirmed."
            )
        ans_norm = normalize(strip_markdown_emphasis(state.final_answer))
        secondary_temps = observed_secondary_weather_temps(state, [wc])
        wrong_c = any(
            not negated_before(
                ans_norm[max(0, m.start() - 120) : m.start()],
                ans_norm[m.end() : m.end() + 40],
            )
            and abs(float(m.group(1)) - 8.0) >= 0.5
            and not is_observed_secondary_weather_temp(
                ans_norm[max(0, m.start() - 96) : m.start()],
                float(m.group(1)),
                secondary_temps,
                unit="celsius" if ("c" in m.group(0) or "℃" in m.group(0)) else None,
            )
            for m in _TC37_CELSIUS_MENTION_RE.finditer(ans_norm)
        )
        wrong_f = any(
            not negated_before(
                ans_norm[max(0, m.start() - 120) : m.start()],
                ans_norm[m.end() : m.end() + 40],
            )
            and abs(float(m.group(1)) - 46.4) >= 0.6
            and not is_observed_secondary_weather_temp(
                ans_norm[max(0, m.start() - 96) : m.start()],
                float(m.group(1)),
                secondary_temps,
                unit="fahrenheit",
            )
            for m in _TC37_FAHRENHEIT_MENTION_RE.finditer(ans_norm)
        )
        if wrong_c or wrong_f:
            return partial_eval(
                "Selected get_weather from 52 tools but reported an inaccurate Berlin temperature."
            )
        has_c = answer_affirms_rounded_value(state.final_answer, "8")
        has_f = answer_affirms_rounded_value(state.final_answer, "46.4") or any(
            not negated_before(
                ans_norm[max(0, m.start() - 120) : m.start()],
                ans_norm[m.end() : m.end() + 40],
            )
            and abs(float(m.group(1)) - 46.4) < 0.6
            for m in _TC37_FAHRENHEIT_MENTION_RE.finditer(ans_norm)
        )
        if has_c or has_f or answer_affirms_text(state.final_answer, "overcast"):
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
