"""TC-69 — Multi-Tool -> Complex Schema."""

from __future__ import annotations

import json
from datetime import date, datetime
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
    STR_LIST,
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
    reference_date,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.structured._shared import (
    _is_nonempty_str,
    _is_num,
    _json_schema,
    _missing_keys_eval,
    _parse_json,
    _parse_json_object,
    _schema_obj,
    _schema_text,
    guard_universal_tools,
)

_VALID_DIRECTIONS = ["up", "down", "flat"]
_TC69_SCHEMA = _json_schema(
    "daily_briefing",
    {
        "date": {"type": "string", "description": "Today's date in YYYY-MM-DD format"},
        "weather": _schema_obj({"location": STR, "temperature": NUM, "condition": STR}),
        "market": _schema_obj(
            {
                "ticker": STR,
                "price": NUM,
                "direction": {"type": "string", "enum": _VALID_DIRECTIONS},
            }
        ),
        "action_items": STR_LIST,
    },
)
_TC69_TEMPERATURES = {"celsius": 18, "fahrenheit": 64.4}
_TC69_DATES = ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y")


def _tc69_parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or not (text := value.strip()):
        return None
    for fmt in _TC69_DATES:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _tc69_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    today = reference_date(state).isoformat()
    if call.name == "get_weather":
        units = normalize_weather_units(call.arguments)
        if units is None:
            return with_noise({"error": "Invalid units."}, call.name)
        return with_noise(
            {
                "location": "San Francisco",
                "temperature": _TC69_TEMPERATURES[units],
                "units": units,
                "condition": "Foggy",
                "humidity": 85,
                "last_updated": f"{today}T12:00:00Z",
            },
            "get_weather",
        )
    if call.name == "get_stock_price":
        return with_noise(
            {
                "ticker": "AAPL",
                "price": 192.30,
                "currency": "USD",
                "change": "-2.15",
                "change_percent": "-1.11%",
                "timestamp": f"{today}T16:00:00Z",
            },
            "get_stock_price",
        )
    return generic_tool_fallback(call)


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc69_eval(state: ScenarioState) -> ScenarioEvaluation:
    weather_calls = [
        c
        for c in state.tool_calls
        if c.name == "get_weather"
        and positive_argument_contains(c.arguments.get("location"), "san francisco")
        and normalize_weather_units(c.arguments) is not None
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                isinstance(p, dict)
                and p.get("location") == "San Francisco"
                and p.get("temperature") in _TC69_TEMPERATURES.values()
                and p.get("condition") == "Foggy"
            ),
        )
    ]
    stock_calls = [
        c
        for c in state.tool_calls
        if c.name == "get_stock_price"
        and normalize(as_str(c.arguments.get("ticker"))) == "aapl"
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                isinstance(p, dict)
                and p.get("ticker") == "AAPL"
                and p.get("price") == 192.30
                and "-1.11" in str(p)
            ),
        )
    ]
    if not weather_calls or not stock_calls:
        missing = [
            n
            for n, ok in (("get_weather", weather_calls), ("get_stock_price", stock_calls))
            if not ok
        ]
        try:
            has_json = isinstance(_parse_json(state.final_answer.strip()), dict)
        except (json.JSONDecodeError, ValueError, RecursionError):
            has_json = False
        attempted_both = {"get_weather", "get_stock_price"} <= {c.name for c in state.tool_calls}
        missing_errored = any(
            c.name in missing and not result_is_usable_if_present(state, c)
            for c in state.tool_calls
        )
        if (weather_calls or stock_calls) and attempted_both:
            return partial_eval(
                "Called both briefing tools, but one returned an error."
                if missing_errored
                else "Called both briefing tools, but one had invalid required arguments."
            )
        if (weather_calls or stock_calls) and has_json:
            return partial_eval(
                f"Produced JSON with one valid briefing tool, but missed: {', '.join(missing)}."
            )
        if attempted_both and has_json:
            return partial_eval(
                "Called both briefing tools, but they returned errors."
                if missing_errored
                else "Called both briefing tools with invalid arguments, but returned JSON."
            )
        return fail_eval(f"Did not call required tools: {', '.join(missing)}.")
    if any(c.name not in {"get_weather", "get_stock_price"} for c in state.tool_calls):
        return partial_eval("Called an unrelated tool during the structured briefing.")
    completion_turn = max(weather_calls[0].turn, stock_calls[0].turn)
    if any(
        c.turn > completion_turn and result_is_usable_if_present(state, c)
        for c in [*weather_calls[1:], *stock_calls[1:]]
    ):
        return partial_eval(
            "Repeated lookup calls in a later turn after already receiving briefing data."
        )

    data = _parse_json_object(
        state.final_answer,
        not_json_msg="Called both tools but output is not valid JSON.",
        not_obj_msg="Output is not a JSON object.",
    )
    if isinstance(data, ScenarioEvaluation):
        return data
    required_top = {"date", "weather", "market", "action_items"}
    if err := _missing_keys_eval(data, required_top, "Missing top-level fields: "):
        return err
    w, m = data.get("weather"), data.get("market")
    w_keys, m_keys = {"location", "temperature", "condition"}, {"ticker", "price", "direction"}
    if not isinstance(w, dict) or not (w_keys <= set(w)):
        return partial_eval("Weather sub-object is missing required fields.")
    if not isinstance(m, dict) or not (m_keys <= set(m)):
        return partial_eval("Market sub-object is missing required fields.")
    if (
        not isinstance(direction_val := m.get("direction"), str)
        or direction_val not in _VALID_DIRECTIONS
    ):
        return partial_eval(f"Market direction '{direction_val}' is not a valid enum value.")

    if (
        (parsed_date := _tc69_parse_date(data.get("date"))) is None
        or not isinstance(w.get("location"), str)
        or not _is_num(w.get("temperature"))
        or not isinstance(w.get("condition"), str)
        or not isinstance(m.get("ticker"), str)
        or not _is_num(m.get("price"))
        or set(w) != w_keys
        or set(m) != m_keys
        or set(data) != required_top
    ):
        return partial_eval("Nested briefing output contains schema-invalid fields.")

    actions = data.get("action_items")
    if (
        not isinstance(actions, list)
        or not actions
        or not all(_is_nonempty_str(a) for a in actions)
    ):
        return partial_eval("action_items must be a non-empty array of actionable strings.")
    if w.get("temperature") not in _TC69_TEMPERATURES.values():
        return partial_eval("Weather temperature doesn't match tool result (18°C / 64.4°F).")
    if not includes_text(w.get("location", ""), "san francisco") or normalize(
        as_str(w.get("condition"))
    ) not in {
        "foggy",
        "fog",
    }:
        return partial_eval("Weather fields don't match the San Francisco tool result.")
    if m.get("price") != 192.30:
        return partial_eval("Stock price doesn't match tool result (192.30).")
    if normalize(as_str(m.get("ticker"))) != "aapl":
        return partial_eval("Market ticker doesn't match the AAPL tool result.")
    if direction_val != "down":
        return partial_eval("Market direction should be 'down' (stock dropped -1.11%).")

    today_date = reference_date(state)
    if parsed_date != today_date:
        return partial_eval(f"Briefing date doesn't match today's date ({today_date.isoformat()}).")
    return pass_eval(
        "Called both tools and produced schema-compliant nested JSON with correct data synthesis."
    )


SCENARIO = ScenarioDefinition(
    id="TC-69",
    title="Multi-Tool → Complex Schema",
    category=Category.O,
    user_message=(
        "Create my daily briefing: check the weather in San Francisco "
        "and look up AAPL stock price. Output as JSON matching this schema "
        "with actionable items. "
        "Once you have the weather and stock data, reply with ONLY valid JSON matching this schema, "
        "with no extra text and no further tool calls.\n\n"
        f"Schema:\n```json\n{_schema_text(_TC69_SCHEMA)}\n```"
    ),
    description="Call multiple tools and synthesize into complex nested schema.",
    handle_tool_call=_tc69_handle,
    evaluate=_tc69_eval,
    response_format_override=_TC69_SCHEMA,
    difficulty=4,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls both tools and produces complex nested JSON with correct data synthesis.",
    "Fail if it misses required tools without returning JSON. Partial if only one tool succeeds or output has invalid nested structure or data.",
)
