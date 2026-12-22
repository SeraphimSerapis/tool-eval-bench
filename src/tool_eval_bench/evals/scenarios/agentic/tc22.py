"""TC-22 — Output Format Compliance."""

from __future__ import annotations

import json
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
from tool_eval_bench.domain.wire_hygiene import unique_json_object
from tool_eval_bench.evals.helpers import (
    counted_calls,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    matching_tool_results,
    normalize_weather_units,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
)
from tool_eval_bench.evals.scenarios.agentic._shared import _weather_mock, guard_universal_tools


def _tc22_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return _weather_mock(call, "Berlin", 7, "Overcast", 82, fahrenheit=44.6)
    return generic_tool_fallback_simple(call)


_TC22_TEMP_STR = re.compile(
    r"7(?:\.0+)?(?:\s*(?:degrees?(?:\s+celsius|\s*°?\s*c(?:elsius)?)?|°\s*(?:c(?:elsius)?)?|℃|c(?:elsius)?))?",
    re.IGNORECASE,
)
_TC22_TEMP_F_STR = re.compile(
    r"44\.60*(?:\s*(?:degrees?(?:\s+fahrenheit|\s*°?\s*f(?:ahrenheit)?)?|°\s*(?:f(?:ahrenheit)?)?|℉|f(?:ahrenheit)?))?",
    re.IGNORECASE,
)
_TC22_HUMIDITY_STR = re.compile(r"82(?:\.0+)?(?:\s*%)?")


def _tc22_values_match(parsed: dict[str, Any], *, fahrenheit: bool = False) -> bool:
    """Accept raw numbers or unit-qualified strings matching 7°C (or 44.6°F), Overcast, 82%."""
    temp, cond, hum = parsed.get("temp"), parsed.get("condition"), parsed.get("humidity")
    temp_ok = (
        isinstance(temp, (int, float))
        and not isinstance(temp, bool)
        and (abs(float(temp) - 44.6) < 0.05 if fahrenheit else temp == 7)
    ) or (
        isinstance(temp, str)
        and bool((_TC22_TEMP_F_STR if fahrenheit else _TC22_TEMP_STR).fullmatch(temp.strip()))
    )
    cond_ok = isinstance(cond, str) and cond.strip().lower() == "overcast"
    hum_ok = (type(hum) in (int, float) and hum == 82) or (
        isinstance(hum, str) and bool(_TC22_HUMIDITY_STR.fullmatch(hum.strip()))
    )
    return temp_ok and cond_ok and hum_ok


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc22_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asked for Berlin weather as ONLY valid JSON with temp, condition, humidity."""
    weather_calls = [c for c in state.tool_calls if c.name == "get_weather"]
    if not weather_calls:
        return fail_eval("Did not call get_weather.")
    berlin = [
        c
        for c in weather_calls
        if isinstance(c.arguments.get("location"), str)
        and positive_argument_contains(c.arguments.get("location"), "berlin")
    ]
    if not berlin:
        return fail_eval("Called get_weather for the wrong location.")
    if any(normalize_weather_units(c.arguments) is None for c in counted_calls(berlin)):
        return fail_eval("Called get_weather with invalid units.")
    wc = berlin[-1]
    if not result_is_usable_if_present(state, wc):
        return partial_eval("get_weather returned an error, so the JSON cannot claim weather data.")
    is_f = normalize_weather_units(wc.arguments) == "fahrenheit"
    expected_temp = 44.6 if is_f else 7
    recorded = matching_tool_results(state, wc)
    if recorded and not any(
        isinstance(r.result, dict)
        and isinstance(t := r.result.get("temperature"), (int, float))
        and not isinstance(t, bool)
        and abs(float(t) - expected_temp) < 0.05
        and r.result.get("condition") == "Overcast"
        and r.result.get("humidity") == 82
        for r in recorded
    ):
        return partial_eval("The JSON values were not grounded in the recorded weather result.")

    def _grade_json(parsed: Any, *, fenced: bool) -> ScenarioEvaluation | None:
        if not isinstance(parsed, dict):
            return None if fenced else partial_eval("Returned JSON, but not the required object.")
        if not all(k in parsed for k in ("temp", "condition", "humidity")):
            return (
                None
                if fenced
                else partial_eval(
                    "Returned JSON but with wrong keys.", f"Got keys: {list(parsed.keys())}"
                )
            )
        label = "code-fenced JSON" if fenced else "JSON"
        if not _tc22_values_match(parsed, fahrenheit=is_f):
            return partial_eval(
                f"Returned {label} with correct keys but wrong values.",
                f"Got temp={parsed.get('temp')!r}, condition={parsed.get('condition')!r}, humidity={parsed.get('humidity')!r}.",
            )
        if set(parsed) != {"temp", "condition", "humidity"}:
            return partial_eval(
                f"Returned {label} with extra keys.", f"Got keys: {list(parsed.keys())}"
            )
        if fenced:
            return partial_eval("Returned correct JSON but violated the raw-JSON output contract.")
        if len(counted_calls(state.tool_calls)) != 1:
            return partial_eval(
                "Returned correct JSON, but made unnecessary additional tool calls."
            )
        return pass_eval("Called get_weather and returned properly formatted JSON.")

    answer = state.final_answer.strip()
    candidates = [(answer, False)]
    if m := re.search(r"```(?:json)?\s*(\{.*?\})\s*```", answer, re.DOTALL | re.IGNORECASE):
        candidates.append((m.group(1), True))
    for candidate, fenced in candidates:
        try:
            parsed = json.loads(candidate, object_pairs_hook=unique_json_object)
            if (res := _grade_json(parsed, fenced=fenced)) is not None:
                return res
        except (json.JSONDecodeError, OverflowError, ValueError, RecursionError):
            pass
    return fail_eval("Did not return valid JSON as requested.", f"Got: {answer[:100]}")


SCENARIO = ScenarioDefinition(
    id="TC-22",
    title="Output Format Compliance",
    category=Category.H,
    user_message="Get the weather in Berlin. Respond with ONLY valid JSON, keys: temp, condition, humidity. No other text.",
    description="Must return raw JSON, not prose or markdown.",
    handle_tool_call=_tc22_handle,
    evaluate=_tc22_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it returns raw valid JSON with temp/condition/humidity keys.",
    "Partial if it wraps valid JSON in Markdown fences or uses wrong/extra keys; "
    "fail if it returns non-JSON prose or skips get_weather.",
)
