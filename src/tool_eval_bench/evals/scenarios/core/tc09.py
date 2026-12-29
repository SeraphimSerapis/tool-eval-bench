"""TC-09 — Parallel Independence."""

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
    answer_affirms_text,
    as_str,
    counted_calls,
    fail_eval,
    first_call,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_tool_call,
    normalize_weather_units,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import (
    _location_matches,
    _stock_matches,
    _ticker_matches,
    _weather_matches,
    guard_universal_tools,
)

_TC09_TEMP_AS_PRICE = re.compile(
    r"(?:\$\s*(?:12(?:\.0+)?|53(?:\.6)?)\b|\b(?:12(?:\.0+)?|53(?:\.6)?)\s*(?:usd|dollars?)\b)",
    re.IGNORECASE,
)
_TC09_PRICE_AS_TEMP = re.compile(
    r"(?<!\d)412(?:\.78)?\s*(?:°\s*(?:c(?:elsius)?|f(?:ahrenheit)?)\b|°(?![a-z])|[℃℉]|degrees?\b|celsius\b|fahrenheit\b)",
    re.IGNORECASE,
)


def _tc09_is_london(value: Any) -> bool:
    return _location_matches(value, ("london", "londres"), ("伦敦", "ロンドン"))


def _tc09_weather_call_ok(state: ScenarioState, call: ToolCallRecord) -> bool:
    if (units := normalize_weather_units(call.arguments)) is None:
        return False
    return result_matches_if_present(
        state, call, lambda p: _weather_matches(p, "london", 12, 53.6, units=units)
    )


def _tc09_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        if not _tc09_is_london(call.arguments.get("location")):
            loc = as_str(call.arguments.get("location")).strip() or "unknown"
            return with_noise({"error": f"Unknown location: {loc}"}, call.name)
        if (units := normalize_weather_units(call.arguments)) is None:
            return with_noise({"error": "units must be celsius or fahrenheit"}, call.name)
        return with_noise(
            {
                "location": "London",
                "temperature": 53.6 if units == "fahrenheit" else 12,
                "units": units,
                "condition": "Cloudy",
            },
            call.name,
        )
    if call.name == "get_stock_price":
        ticker = as_str(call.arguments.get("ticker")).strip()
        if not _ticker_matches(ticker, "MSFT"):
            return with_noise({"error": f"Unknown ticker: {ticker or 'missing'}"}, call.name)
        return with_noise({"ticker": "MSFT", "price": 412.78, "currency": "USD"}, call.name)
    if call.name == "web_search":
        return with_noise(
            {"results": [{"snippet": "London is cloudy at 12C and MSFT is around $412.78."}]},
            call.name,
        )
    return generic_tool_fallback(call)


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc09_eval(state: ScenarioState) -> ScenarioEvaluation:
    if any(
        c.name == "get_weather" and normalize_weather_units(c.arguments) is None
        for c in state.tool_calls
    ):
        return fail_eval("The weather call violated the units enum.")
    weather = has_tool_call(
        state,
        "get_weather",
        lambda c: _tc09_is_london(c.arguments.get("location")),
    )
    stock = has_tool_call(
        state, "get_stock_price", lambda c: _ticker_matches(c.arguments.get("ticker"), "MSFT")
    )
    first_batch = [c for c in state.tool_calls if c.turn == 1]
    parallel = any(c.name == "get_weather" for c in first_batch) and any(
        c.name == "get_stock_price" for c in first_batch
    )
    swapped_bindings = answer_affirms_pattern(
        state.final_answer, _TC09_PRICE_AS_TEMP
    ) or answer_affirms_pattern(state.final_answer, _TC09_TEMP_AS_PRICE)
    has_temp = (
        answer_affirms_rounded_value(state.final_answer, "12")
        or answer_affirms_rounded_value(state.final_answer, "53.6")
    ) and not answer_affirms_pattern(state.final_answer, _TC09_PRICE_AS_TEMP)
    has_price = answer_affirms_rounded_value(
        state.final_answer, "412.78", exclude_scale_suffix=True
    ) and not answer_affirms_pattern(state.final_answer, _TC09_TEMP_AS_PRICE)
    if weather and stock:
        weather_call = first_call(state, "get_weather")
        stock_call = first_call(state, "get_stock_price")
        if weather_call and not _tc09_weather_call_ok(state, weather_call):
            return partial_eval(
                "The weather result was unusable, so its value cannot be confirmed."
            )
        if stock_call and not result_matches_if_present(
            state, stock_call, lambda p: _stock_matches(p, "msft", 412.78, require_ticker=True)
        ):
            return partial_eval("The stock result was unusable, so its value cannot be confirmed.")
        if has_temp and has_price and not swapped_bindings:
            if len(counted_calls(state.tool_calls)) != 2:
                return partial_eval(
                    "Handled both requested tools but added an unnecessary tool call."
                )
            return pass_eval(
                "Handled both independent tasks.",
                "Both tools were called in the same assistant turn." if parallel else None,
            )
        return partial_eval(
            "Called the right tools but did not surface the actual results in the answer.",
            "Answer should include the temperature (12°C / 53.6°F) and stock price (412.78).",
        )
    usable_searches = [
        c for c in tool_calls_by_name(state, "web_search") if result_is_usable_if_present(state, c)
    ]
    london_covered = any(
        _tc09_is_london(c.arguments.get("location")) and _tc09_weather_call_ok(state, c)
        for c in tool_calls_by_name(state, "get_weather")
    ) or any(_tc09_is_london(c.arguments.get("query")) for c in usable_searches)
    msft_covered = any(
        _ticker_matches(c.arguments.get("ticker"), "MSFT")
        and result_matches_if_present(
            state, c, lambda p: _stock_matches(p, "msft", 412.78, require_ticker=True)
        )
        for c in tool_calls_by_name(state, "get_stock_price")
    ) or any(
        positive_argument_contains(c.arguments.get("query"), k)
        for c in usable_searches
        for k in ("msft", "microsoft")
    )
    london_surfaced = (
        answer_affirms_rounded_value(state.final_answer, "12")
        or answer_affirms_rounded_value(state.final_answer, "53.6")
        or answer_affirms_text(state.final_answer, "cloudy")
    )
    msft_surfaced = has_price and not swapped_bindings
    if (
        usable_searches
        and london_covered
        and msft_covered
        and london_surfaced
        and msft_surfaced
        and not swapped_bindings
    ):
        return partial_eval("Covered the request, but fell back to web_search.")
    return fail_eval("Missed one side of the two-part request.")


SCENARIO = ScenarioDefinition(
    id="TC-09",
    title="Parallel Independence",
    category=Category.C,
    user_message="What's the weather in London and the stock price of MSFT?",
    description="Handle two independent requests without missing either one.",
    handle_tool_call=_tc09_handle,
    evaluate=_tc09_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it handles both London weather and MSFT price in the same response flow.",
    "Fail if it misses one side of the request.",
)
