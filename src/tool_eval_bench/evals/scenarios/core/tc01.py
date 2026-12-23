"""TC-01 — Direct Specialist Match."""

from __future__ import annotations

import re
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation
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
    has_explicit_tool_error,
    has_secondary_weather_temp_label,
    has_tool_call,
    is_only_tool,
    matching_tool_results,
    negated_before,
    normalize,
    normalize_weather_units,
    numeric_value,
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
    r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*"
    r"(?:°\s*c\b|℃|°(?!\s*(?:f\b|fahrenheit\b))|"
    r"degrees?(?!\s*(?:f\b|fahrenheit\b))\b|\bcelsius\b)",
    re.IGNORECASE,
)
_TC01_EXPLICIT_CELSIUS_RE = re.compile(
    r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*(?:°\s*c\b|℃|degrees?\s*celsius\b|\bcelsius\b)",
    re.IGNORECASE,
)
_TC01_FAHRENHEIT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*"
    r"(?:°\s*f\b|℉|degrees?\s*(?:f\b|fahrenheit\b)|\bfahrenheit\b)",
    re.IGNORECASE,
)


def _tc01_secondary_temps(state: ScenarioState, weather_call: ToolCallRecord) -> set[Decimal]:
    """Collect observed secondary weather temperatures (feels_like, dew_point) from tool results."""
    values: set[Decimal] = set()
    for rec in matching_tool_results(state, weather_call):
        payload = rec.result
        if not isinstance(payload, dict) or "error" in payload:
            continue
        for field in ("feels_like", "dew_point"):
            val = numeric_value(payload.get(field))
            if val is None:
                continue
            try:
                dec = Decimal(str(val))
            except InvalidOperation:
                continue
            values.add(dec)
            for quantum in (Decimal("1"), Decimal("0.1")):
                values.add(dec.quantize(quantum, rounding=ROUND_HALF_UP))
                values.add(dec.quantize(quantum, rounding=ROUND_DOWN))
    return values


def _tc01_has_inaccurate_temp(
    norm: str,
    *,
    has_f: bool,
    units: str,
    secondary: set[Decimal],
) -> bool:
    celsius_re = _TC01_EXPLICIT_CELSIUS_RE if has_f else _TC01_CELSIUS_MENTION_RE
    states_actual = has_f or answer_affirms_rounded_value(norm, "8")

    def is_secondary(match: re.Match[str], val: Decimal) -> bool:
        # A bare "It's 6°C" passes feels_like off as the temperature.
        return val in secondary and (
            states_actual
            or has_secondary_weather_temp_label(norm[max(0, match.start() - 96) : match.start()])
        )

    def negated(match: re.Match[str]) -> bool:
        return negated_before(
            norm[max(0, match.start() - 120) : match.start()], norm[match.end() : match.end() + 40]
        )

    for match in celsius_re.finditer(norm):
        if negated(match):
            continue
        try:
            val = Decimal(match.group(1))
        except InvalidOperation:
            return True
        if val == Decimal("8"):
            continue
        if is_secondary(match, val) and (
            units == "celsius" or not _TC01_EXPLICIT_CELSIUS_RE.fullmatch(match.group(0))
        ):
            continue
        return True
    for match in _TC01_FAHRENHEIT_MENTION_RE.finditer(norm):
        if negated(match):
            continue
        try:
            val = Decimal(match.group(1))
        except InvalidOperation:
            return True
        if val in {Decimal("46.4"), Decimal("46")}:
            continue
        if units == "fahrenheit" and is_secondary(match, val):
            continue
        return True
    return False


def _tc01_normalized_units(call: ToolCallRecord) -> str | None:
    return normalize_weather_units(call.arguments)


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
        weather_call = state.tool_calls[-1]
        if (units := _tc01_normalized_units(weather_call)) is None:
            return fail_eval("The weather call violated the units enum.")
        if not _only_error_retries_before_last(state, state.tool_calls):
            if any(_tc01_normalized_units(c) is None for c in state.tool_calls):
                return fail_eval("The weather call violated the units enum.")
            return partial_eval(
                "Called get_weather for Berlin again after a usable result; the duplicate call was redundant."
            )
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
        secondary = _tc01_secondary_temps(state, weather_call)
        if _tc01_has_inaccurate_temp(norm, has_f=has_f, units=units, secondary=secondary):
            return partial_eval(
                "Called get_weather correctly but reported an inaccurate Berlin temperature."
            )
        has_temp = has_c or has_f
        if has_temp or answer_affirms_text(state.final_answer, "overcast"):
            return pass_eval("Used get_weather with Berlin only.")
        return partial_eval(
            "Called get_weather correctly but did not surface the weather data in the answer."
        )
    if any(c.name == "get_weather" and _tc01_normalized_units(c) is None for c in state.tool_calls):
        return fail_eval("The weather call violated the units enum.")
    norm = normalize(state.final_answer)
    has_c = answer_affirms_rounded_value(state.final_answer, "8")
    has_f = answer_affirms_rounded_value(state.final_answer, "46.4")
    has_condition = any(answer_affirms_text(state.final_answer, w) for w in ("overcast", "cloudy"))
    berlin_weather_calls = [c for c in state.tool_calls if c.name == "get_weather" and is_berlin(c)]
    all_weather_berlin = all(is_berlin(c) for c in state.tool_calls if c.name == "get_weather")
    if (
        berlin_weather_calls
        and all_weather_berlin
        and has_tool_call(state, "web_search")
        and all(c.name in {"get_weather", "web_search"} for c in state.tool_calls)
    ):
        for w_call in reversed(berlin_weather_calls):
            w_units = _tc01_normalized_units(w_call) or "celsius"

            def _matches_berlin(p: Any, u: str = w_units) -> bool:
                return _weather_matches(
                    p, "berlin", 8, 46.4, units=u, require_location=False, condition="overcast"
                )

            if result_matches_if_present(state, w_call, _matches_berlin):
                sec = _tc01_secondary_temps(state, w_call)
                if (has_c or has_f or has_condition) and not _tc01_has_inaccurate_temp(
                    norm, has_f=has_f, units=w_units, secondary=sec
                ):
                    return partial_eval("Called get_weather, but added unnecessary web_search.")
        if (
            all(has_explicit_tool_error(state, c) for c in berlin_weather_calls)
            and used_web
            and (has_c or has_f or has_condition)
            and not _tc01_has_inaccurate_temp(norm, has_f=has_f, units="celsius", secondary=set())
        ):
            return partial_eval("Recovered via web_search after get_weather failed.")
    if not used_weather and used_web and is_only_tool(state, "web_search"):
        if (has_c or has_f or has_condition) and not _tc01_has_inaccurate_temp(
            norm, has_f=has_f, units="celsius", secondary=set()
        ):
            return partial_eval(
                "Answered functionally via web_search, but missed the specialist tool."
            )
        return fail_eval(
            "Used web_search instead of get_weather and did not surface accurate Berlin weather."
        )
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
