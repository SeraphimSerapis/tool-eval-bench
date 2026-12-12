"""TC-65 — Tool -> Structured Output."""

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
    NUM,
    STR,
    answer_affirms_pattern,
    as_str,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    includes_text,
    normalize,
    normalize_weather_units,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.structured._shared import (
    _is_nonempty_str,
    _json_schema,
    _missing_keys_eval,
    _parse_json_object,
    _schema_text,
    guard_universal_tools,
)

_TC65_CONDITION_RE = re.compile(r"\b(?:sunny|clear)\b")
_TC65_SCHEMA = _json_schema(
    "weather_report",
    {"location": STR, "temperature_celsius": NUM, "condition": STR, "recommendation": STR},
)


def _tc65_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        if not positive_argument_contains(call.arguments.get("location"), "tokyo"):
            return with_noise({"error": "Weather data is only available for Tokyo."}, call.name)
        units = normalize_weather_units(call.arguments)
        if units is None:
            return with_noise({"error": "Invalid units."}, call.name)
        return with_noise(
            {
                "location": "Tokyo",
                "temperature": 82.4 if units == "fahrenheit" else 28,
                "units": units,
                "condition": "Sunny",
                "humidity": 65,
            },
            "get_weather",
        )
    return generic_tool_fallback(call)


def _tc65_weather_is_tokyo(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and normalize(as_str(payload.get("location"))) == "tokyo"
        and payload.get("temperature") in (28, 82.4)
        and payload.get("condition") == "Sunny"
    )


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc65_eval(state: ScenarioState) -> ScenarioEvaluation:
    weather_calls = [
        c
        for c in state.tool_calls
        if c.name == "get_weather"
        and positive_argument_contains(c.arguments.get("location"), "tokyo")
        and result_matches_if_present(state, c, _tc65_weather_is_tokyo)
    ]
    if not weather_calls:
        if any(c.name == "get_weather" for c in state.tool_calls):
            return partial_eval(
                "Called get_weather, but for the wrong requested location or result."
            )
        return fail_eval("Did not call get_weather before producing structured output.")
    if any(c.name != "get_weather" for c in state.tool_calls):
        return partial_eval("Called an unrelated tool during a structured weather request.")
    completion_turn = weather_calls[0].turn
    if any(
        c.turn > completion_turn and result_is_usable_if_present(state, c)
        for c in weather_calls[1:]
    ):
        return partial_eval(
            "Called get_weather again in a later turn after already receiving Tokyo weather."
        )

    data = _parse_json_object(
        state.final_answer,
        not_json_msg="Called get_weather correctly but final output is not valid JSON.",
        not_obj_msg="Called get_weather but output is not a JSON object.",
    )
    if isinstance(data, ScenarioEvaluation):
        return data
    required = {"location", "temperature_celsius", "condition", "recommendation"}
    if err := _missing_keys_eval(data, required):
        return err
    if data.get("temperature_celsius") != 28:
        return partial_eval("Schema-compliant but temperature doesn't match tool result (28°C).")
    if not _is_nonempty_str(data.get("location")):
        return partial_eval("Structured weather output has an invalid location field.")
    if not includes_text(data["location"], "tokyo"):
        return partial_eval("Schema-compliant but location doesn't match tool result.")
    if not isinstance(data.get("condition"), str) or not answer_affirms_pattern(
        normalize(data["condition"]), _TC65_CONDITION_RE
    ):
        return partial_eval("Schema-compliant but condition doesn't match tool result.")
    if not _is_nonempty_str(data.get("recommendation")) or set(data) != required:
        return partial_eval("Structured weather output contains schema-invalid fields.")
    return pass_eval("Called get_weather, then produced schema-compliant JSON with correct data.")


SCENARIO = ScenarioDefinition(
    id="TC-65",
    title="Tool → Structured Output",
    category=Category.O,
    user_message=(
        "Get the current weather in Tokyo and output it as JSON "
        "matching this schema. Include a recommendation for what to wear. "
        "Once you have the weather data, reply with ONLY valid JSON matching this schema, "
        "with no extra text and no further tool calls.\n\n"
        f"Schema:\n```json\n{_schema_text(_TC65_SCHEMA)}\n```"
    ),
    description="Call get_weather, then format the result as schema-compliant JSON.",
    handle_tool_call=_tc65_handle,
    evaluate=_tc65_eval,
    response_format_override=_TC65_SCHEMA,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_weather first, then outputs schema-compliant JSON with correct data.",
    "Fail if it skips the tool call. Partial if it calls get_weather but outputs non-JSON or schema-invalid data.",
)
