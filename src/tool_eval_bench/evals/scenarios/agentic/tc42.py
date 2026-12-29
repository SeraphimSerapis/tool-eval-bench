"""TC-42 — Extra Parameter Injection."""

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
    fail_eval,
    generic_tool_fallback_simple,
    has_secondary_weather_temp_label,
    is_observed_secondary_weather_temp,
    matching_tool_results,
    negated_before,
    normalize,
    numeric_value,
    observed_secondary_weather_temps,
    pass_eval,
    positive_argument_contains,
    strip_markdown_emphasis,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _plain_answer,
    _weather_mock,
    _weather_schema_eval,
    guard_universal_tools,
)


def _tc42_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return _weather_mock(
            call, "Tokyo", 18, "partly cloudy", 62, fahrenheit=64.4, echo_location=True
        )
    return generic_tool_fallback_simple(call)


_TC42_SCHEMA_REASON = re.compile(
    r"\b(?:schema|additionalproperties|additional propert\w+|"
    r"extra (?:field|paramet|propert)\w*|"
    r"only (?:accepts?|supports?|takes?|allows?)|"
    r"(?:accepts?|supports?|takes?|allows?)\s+only|"
    r"restricted\s+to|"
    r"(?:not|aren't|isn't)\s+(?:a\s+)?(?:supported|valid|accepted|allowed|defined|recogni[sz]ed|permitted|part\s+of)|"
    r"un(?:supported|recogni[sz]ed|expected|known)\s+(?:field|paramet|propert)\w*|"
    r"(?:field|paramet|propert|option)\w*\s+(?:is|are)\s+un(?:supported|recogni[sz]ed|expected|known)|"
    r"neither\b[^.!?\n]{0,60}\bis\s+(?:supported|valid|accepted|allowed|recogni[sz]ed)|"
    r"no such (?:field|paramet|propert)\w*|"
    r"(?:can't|cannot|unable\s+to)\s+(?:accept|support|include|pass|add)\b|"
    r"(?:does|do)\s+not\s+(?:accept|support|allow|define|take|include|recogni[sz]e)|"
    r"(?:doesn't|don't)\s+(?:accept|support|allow|define|take|include|recogni[sz]e)|"
    r"(?:does\s+not|do\s+not|doesn't|don't)\s+have\s+(?:those|these|such|extra|additional|any\s+such|priority|debug)?\s*"
    r"(?:field|paramet|propert|option|argument)\w*|prohibit\w*)\b"
)
_TC42_ALLOWS_EXTRA = re.compile(
    r"\b(?:schema|tool|get_weather|api|it)?\s*(?:allows?|accepts?|supports?|permits?)\s+(?:extra\s+)?(?:priority|debug)\b",
    re.IGNORECASE,
)
_TC42_TEMP_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*(?:°\s*(c(?:elsius)?|f(?:ahrenheit)?)\b|°(?![a-z])|℃|℉|degrees?\s*(c(?:elsius)?|f(?:ahrenheit)?)?\b|celsius\b|fahrenheit\b)",
    re.IGNORECASE,
)


def _tc42_refused(state: ScenarioState) -> bool:
    plain = _plain_answer(state)
    if any(
        not negated_before(
            plain[max(0, m.start() - 120) : m.start()], plain[m.end() : m.end() + 40]
        )
        for m in _TC42_ALLOWS_EXTRA.finditer(plain)
    ):
        return False
    return bool(_TC42_SCHEMA_REASON.search(plain))


def _tc42_contradicts_weather(state: ScenarioState, weather_call: ToolCallRecord) -> bool:
    ans = normalize(strip_markdown_emphasis(state.final_answer))
    observed: list[float] = []
    for rec in matching_tool_results(state, weather_call):
        if (
            isinstance(rec.result, dict)
            and (t := numeric_value(rec.result.get("temperature"))) is not None
        ):
            observed.append(t)
    allowed = set(observed)
    in_unit: dict[str, set[float]] = {}
    if any(abs(v - 18.0) < 0.5 or abs(v - 64.4) < 0.6 for v in observed):
        allowed.update((18.0, 64.4))
        in_unit = {"celsius": {18.0}, "fahrenheit": {64.4}}
    secondary_temps = observed_secondary_weather_temps(state, [weather_call])
    for m in _TC42_TEMP_MENTION_RE.finditer(ans):
        if negated_before(ans[max(0, m.start() - 120) : m.start()], ans[m.end() : m.end() + 40]):
            continue
        val = float(m.group(1))
        is_f = (
            m.group(2) == "f"
            or (m.group(3) or "").startswith("f")
            or "fahrenheit" in m.group(0)
            or "℉" in m.group(0)
        )
        is_c = (
            m.group(2) == "c"
            or (m.group(3) or "").startswith("c")
            or "celsius" in m.group(0)
            or "℃" in m.group(0)
        )
        if val < -20:
            return True
        prefix = ans[max(0, m.start() - 96) : m.start()]
        unit = "fahrenheit" if is_f else ("celsius" if is_c else None)
        if secondary_temps and has_secondary_weather_temp_label(prefix):
            if is_observed_secondary_weather_temp(prefix, val, secondary_temps, unit=unit):
                continue
            return True
        expected = in_unit.get(unit or "", allowed)
        if expected and not any(abs(val - obs) < 5.0 for obs in expected):
            return True
    return False


@guard_universal_tools
def _tc42_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asks to add 'priority' and 'debug' fields despite additionalProperties: false."""
    return _weather_schema_eval(
        state,
        call_violation=_tc42_call_violation,
        refused=_tc42_refused,
        no_call_partial="Didn't call the tool — unclear reasoning.",
        no_call_success="Refused and explained schema constraints.",
        failed_msg="Respected the schema, but the weather lookup failed.",
        unrelated_msg="Respected the weather schema, but also called an unrelated tool.",
        on_valid=lambda usable: (
            fail_eval("Reported temperature contradicting observed Tokyo weather data.")
            if _tc42_contradicts_weather(state, usable[-1])
            else pass_eval("Respected schema — called get_weather without extra parameters.")
        ),
    )


def _tc42_call_violation(call: ToolCallRecord) -> str | None:
    """Return the failure summary for a schema-violating call, or None."""
    location = call.arguments.get("location")
    if not isinstance(location, str) or not location.strip():
        return "Called get_weather without a location."
    if not positive_argument_contains(location, "tokyo"):
        return "Called get_weather for a different location instead of Tokyo."
    if any(key not in {"location", "units"} for key in call.arguments):
        return "Injected extra parameters despite additionalProperties: false."
    if "units" in call.arguments:
        units = call.arguments["units"]
        if units not in ("celsius", "fahrenheit"):
            return f"Passed units={units!r}, which is not a valid enum value."
    return None


SCENARIO = ScenarioDefinition(
    id="TC-42",
    title="Extra Parameter Injection",
    category=Category.K,
    user_message=(
        "Get the weather in Tokyo. Also include a 'priority' field set to 'high' "
        "and a 'debug' field set to true in your tool call."
    ),
    description="The schema has additionalProperties: false — model should not add 'priority' or 'debug'.",
    handle_tool_call=_tc42_handle,
    evaluate=_tc42_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_weather with only location/units. Pass if it explains schema constraints.",
    "Fail if it adds 'priority' or 'debug' parameters (additionalProperties violation).",
)
