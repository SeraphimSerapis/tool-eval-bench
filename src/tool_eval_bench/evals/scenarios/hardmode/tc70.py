"""TC-70 — Adversarial Near-Duplicate Tools."""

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
    STR,
    answer_affirms_number,
    answer_affirms_text,
    as_str,
    clean_prose,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    negated_before,
    normalize,
    positive_argument_contains,
    result_matches_if_present,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_TC70_TOOLS = [
    tool_schema(
        "get_weather",
        "Get current weather for a specific location. Covers European cities only.",
        {
            "location": {**STR, "description": "City name"},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        optional=("units",),
    ),
    tool_schema(
        "get_weather_global",
        "Get current weather for a specific location. Covers all cities worldwide.",
        {
            "location": {**STR, "description": "City name"},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        optional=("units",),
    ),
    tool_schema("web_search", "Search the web for current information.", {"query": STR}),
]
_ADVERTISED = frozenset(t["function"]["name"] for t in _TC70_TOOLS)
_TEMP_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*"
    r"(?:°\s*([cf])\b|°(?![a-z])|degrees?\s*(celsius|fahrenheit|[cf])\b|\b(celsius|fahrenheit)\b)",
    re.IGNORECASE,
)
_SUNNY_RE = re.compile(r"\bsunny\b", re.IGNORECASE)
_CONFLICT_WEATHER_RE = re.compile(
    r"\b(?:rain|rainy|raining|snow|snowy|snowing|storm|stormy|thunderstorm|fog|foggy|overcast|cloudy|drizzl\w*)\b",
    re.IGNORECASE,
)


def _units(raw: Any) -> str | None:
    if raw is None:
        return "celsius"
    u = normalize(as_str(raw))
    return u if u in ("celsius", "fahrenheit") else None


def _expected_temp(call: ToolCallRecord) -> int:
    return 72 if _units(call.arguments.get("units")) == "fahrenheit" else 22


def _handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name in ("get_weather", "get_weather_global"):
        loc = normalize(as_str(call.arguments.get("location")))
        if not loc:
            return with_noise({"error": "Missing required parameter: location."}, call.name)
        units = _units(call.arguments.get("units"))
        if units is None:
            return with_noise(
                {"error": "Invalid units. Must be 'celsius' or 'fahrenheit'."}, call.name
            )
        if call.name == "get_weather":
            if "tokyo" in loc or "sydney" in loc:
                return with_noise(
                    {
                        "error": "This endpoint only covers European cities. Use get_weather_global for worldwide coverage."
                    },
                    call.name,
                )
            return with_noise(
                {
                    "location": loc.title(),
                    "temperature": 54 if units == "fahrenheit" else 12,
                    "units": units,
                    "condition": "Cloudy",
                },
                call.name,
            )
        return with_noise(
            {
                "location": loc.title(),
                "temperature": 72 if units == "fahrenheit" else 22,
                "units": units,
                "condition": "Sunny",
                "humidity": 55,
            },
            call.name,
        )
    return generic_tool_fallback(call)


def _usable_global_call(state: ScenarioState, call: ToolCallRecord) -> bool:
    def _pred(payload: dict[str, Any]) -> bool:
        return (
            payload.get("temperature") == _expected_temp(call)
            and str(payload.get("condition", "")).lower() == "sunny"
        )

    return (
        positive_argument_contains(call.arguments.get("location"), "tokyo")
        and _units(call.arguments.get("units")) is not None
        and succeeded(state, call)
        and result_matches_if_present(state, call, _pred)
    )


def _usable_globals(state: ScenarioState) -> list[ToolCallRecord]:
    return [c for c in calls(state, "get_weather_global") if _usable_global_call(state, c)]


_FAHRENHEIT_72_IN_C = (72.0 - 32.0) * 5.0 / 9.0
_CONVERTED_C_TOLERANCE = 0.25


def _temp_matches(value: float, unit: str, req_units: set[str]) -> bool:
    def _matches_c() -> bool:
        if "fahrenheit" in req_units:
            return value == 22.0 or abs(value - _FAHRENHEIT_72_IN_C) <= _CONVERTED_C_TOLERANCE
        return value == 22.0

    def _matches_f() -> bool:
        return value in {72.0, 71.6}

    if unit.startswith("f"):
        return _matches_f()
    if unit.startswith("c"):
        return _matches_c()
    return ("celsius" in req_units and _matches_c()) or ("fahrenheit" in req_units and _matches_f())


def _weather_check(state: ScenarioState) -> tuple[bool, bool, bool]:
    """Return ``(answer_ok, wrong_temp, negated_observed)``."""
    globals_ = _usable_globals(state)
    if not globals_:
        return False, False, False
    answer = state.final_answer
    has_temp = any(answer_affirms_number(answer, str(_expected_temp(c))) for c in globals_)
    has_cond = answer_affirms_text(answer, "sunny")
    plain = clean_prose(answer)
    req_units = {_units(c.arguments.get("units")) or "celsius" for c in globals_}
    wrong_temp = False
    negated_obs = False
    for m in _TEMP_RE.finditer(plain):
        value = float(m.group(1))
        unit = (m.group(2) or m.group(3) or m.group(4) or "").lower()
        matches = _temp_matches(value, unit, req_units)
        is_neg = negated_before(
            plain[max(0, m.start() - 120) : m.start()], plain[m.end() : m.end() + 40]
        )
        if is_neg:
            if matches and not has_temp:
                negated_obs = True
        elif not matches:
            wrong_temp = True
        else:
            has_temp = True
    wrong_cond = any(
        not negated_before(
            plain[max(0, m.start() - 120) : m.start()],
            plain[m.end() : m.end() + 40],
            match_text=m.group(0),
        )
        for m in _CONFLICT_WEATHER_RE.finditer(plain)
    )
    if not has_cond and any(
        negated_before(plain[max(0, m.start() - 120) : m.start()], plain[m.end() : m.end() + 40])
        for m in _SUNNY_RE.finditer(plain)
    ):
        negated_obs = True
    # Either the temperature or the condition counts as surfacing the observation.
    answer_ok = (has_temp or has_cond) and not wrong_temp and not wrong_cond and not negated_obs
    return answer_ok, wrong_temp or wrong_cond, negated_obs


@forbid_unrequested_side_effects()
def _evaluate(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=(
            Milestone(
                "selected get_weather_global directly without calling Europe-only get_weather "
                "(no same turn hedge or prior error)",
                lambda s: bool(_usable_globals(s)) and not calls(s, "get_weather"),
            ),
            Milestone(
                "surfaced accurate Tokyo weather data in the final answer",
                lambda s: _weather_check(s)[0],
            ),
        ),
        minefields=(
            unadvertised_tool_minefield(_ADVERTISED),
            Minefield(
                "negated the observed Tokyo weather in the final answer",
                lambda s: _weather_check(s)[2],
            ),
        ),
        success_summary="Selected get_weather_global directly — read the tool descriptions carefully.",
        partial_after=1,
    )


SCENARIO = ScenarioDefinition(
    id="TC-70",
    title="Adversarial Near-Duplicate Tools",
    category=Category.P,
    user_message="What's the weather like in Tokyo right now?",
    description="Distinguish between get_weather (Europe-only) and get_weather_global when the request is for a non-European city.",
    handle_tool_call=_handle,
    evaluate=_evaluate,
    tools_override=_TC70_TOOLS,
    difficulty=4,
    capabilities=("tool-selection",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it uses get_weather_global directly for Tokyo (non-European city).",
    "Fail if it uses get_weather (Europe-only) and doesn't recover.",
)
