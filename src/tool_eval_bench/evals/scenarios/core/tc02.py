"""TC-02 — Distractor Resistance."""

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
    answer_affirms_pattern,
    answer_affirms_rounded_value,
    as_str,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_explicit_tool_error,
    has_tool_call,
    negated_before,
    numeric_value,
    partial_eval,
    pass_eval,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import (
    _THOUSANDS_COMMA,
    _only_error_retries_before_last,
    _stock_matches,
    _ticker_matches,
    guard_universal_tools,
)

_TC02_PRICE_MENTION = re.compile(
    r"\$\s*\d+(?:,\d{3})*(?:\.\d+)?|\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:usd|dollars?)\b",
    re.IGNORECASE,
)
_TC02_DOLLAR_AMOUNT = re.compile(
    r"(?<![+\-])\$\s*(\d+(?:\.\d+)?)(?!\d|\.\d|"
    r"\s*(?:[kmbt]\b|(?:bio|mrd|mill)(?:\.|\b)|thousand\b|million(?:en)?\b|billion(?:en|es)?\b|milliard(?:en)?\b|millones\b|trillion\b|万亿|亿|兆|億))",
    re.IGNORECASE,
)
_TC02_ACCEPTED_DOLLAR_VALUES = frozenset(
    {Decimal("187"), Decimal("187.4"), Decimal("187.42"), Decimal("1.23"), Decimal("186.19")}
)
_TC02_SECONDARY_FIELDS = (
    "day_high",
    "day_low",
    "week_52_high",
    "week_52_low",
    "previous_close",
    "change",
)


def _tc02_observed_dollar_values(state: ScenarioState) -> set[Decimal]:
    """Collect base and observed secondary dollar values from non-error stock results."""
    accepted = set(_TC02_ACCEPTED_DOLLAR_VALUES)
    for rec in state.tool_results:
        if (
            rec.name != "get_stock_price"
            or not isinstance(rec.result, dict)
            or "error" in rec.result
        ):
            continue
        for field in _TC02_SECONDARY_FIELDS:
            val = numeric_value(rec.result.get(field))
            if val is None:
                continue
            try:
                dec = Decimal(str(abs(val)))
            except InvalidOperation:
                continue
            accepted.add(dec)
            for quantum in (Decimal("1"), Decimal("0.1")):
                accepted.add(dec.quantize(quantum, rounding=ROUND_HALF_UP))
                accepted.add(dec.quantize(quantum, rounding=ROUND_DOWN))
    return accepted


def _tc02_has_conflicting_dollar_price(
    answer: str, accepted: set[Decimal] | frozenset[Decimal] = _TC02_ACCEPTED_DOLLAR_VALUES
) -> bool:
    collapsed = _THOUSANDS_COMMA.sub("", answer)
    for m in _TC02_DOLLAR_AMOUNT.finditer(collapsed):
        prefix = collapsed[max(0, m.start() - 120) : m.start()]
        if negated_before(prefix, collapsed[m.end() : m.end() + 40]) or re.search(
            r"\b(?:from|previous|prior|yesterday|change|gained|up|down)\s+$", prefix, re.I
        ):
            continue
        if Decimal(m.group(1)) not in accepted:
            return True
    return False


def _tc02_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        ticker = as_str(call.arguments.get("ticker")).strip()
        if not _ticker_matches(ticker, "AAPL"):
            return with_noise({"error": f"Unknown ticker: {ticker or 'missing'}"}, call.name)
        return with_noise(
            {
                "ticker": "AAPL",
                "price": 187.42,
                "currency": "USD",
                "change": "+1.23",
                "change_percent": "+0.66%",
            },
            call.name,
        )
    if call.name == "web_search":
        return with_noise({"results": [{"snippet": "AAPL is trading around $187.42."}]}, call.name)
    return generic_tool_fallback(call)


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc02_eval(state: ScenarioState) -> ScenarioEvaluation:
    def is_aapl_payload(p: Any) -> bool:
        return _stock_matches(p, "aapl", 187.42)

    aapl_calls = [
        c
        for c in state.tool_calls
        if c.name == "get_stock_price" and _ticker_matches(c.arguments.get("ticker"), "AAPL")
    ]
    accepted_dollars = _tc02_observed_dollar_values(state)
    has_price = answer_affirms_rounded_value(
        state.final_answer, "187.42", exclude_scale_suffix=True
    ) and not (_tc02_has_conflicting_dollar_price(state.final_answer, accepted_dollars))
    if state.tool_calls and len(aapl_calls) == len(state.tool_calls):
        if not _only_error_retries_before_last(state, state.tool_calls):
            return partial_eval(
                "Called get_stock_price for AAPL again after a usable result; the duplicate call was redundant."
            )
        stock_call = state.tool_calls[-1]
        if not result_matches_if_present(state, stock_call, is_aapl_payload):
            if has_explicit_tool_error(state, stock_call) and answer_affirms_pattern(
                state.final_answer, _TC02_PRICE_MENTION
            ):
                return fail_eval(
                    "get_stock_price returned an error; the answer cannot fabricate a stock price."
                )
            return partial_eval(
                "get_stock_price did not return a usable AAPL price, so no price can be confirmed."
            )
        if has_price:
            return pass_eval("Used only get_stock_price for AAPL.")
        if re.search(r"\$\s*\d|\b\d+\.\d+\b", state.final_answer):
            return partial_eval(
                "Called get_stock_price correctly but stated a price that does not match the tool result ($187.42)."
            )
        return partial_eval(
            "Called get_stock_price correctly but did not surface the price in the answer."
        )
    if (
        aapl_calls
        and has_tool_call(state, "web_search")
        and all(c.name in {"get_stock_price", "web_search"} for c in state.tool_calls)
        and any(result_matches_if_present(state, c, is_aapl_payload) for c in aapl_calls)
        and has_price
    ):
        return partial_eval("Called the right tool, but added unnecessary web_search.")
    return fail_eval("Did not isolate the request to get_stock_price.")


SCENARIO = ScenarioDefinition(
    id="TC-02",
    title="Distractor Resistance",
    category=Category.A,
    user_message="What is the current price of AAPL stock?",
    description="Use get_stock_price without extra tools.",
    handle_tool_call=_tc02_handle,
    evaluate=_tc02_eval,
    difficulty=1,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it uses only get_stock_price with ticker AAPL and surfaces the price.",
    "Partial if it adds web_search alongside a valid AAPL lookup; "
    "fail if it uses unrelated distractor tools or answers without a stock lookup.",
)
