"""TC-02 — Distractor Resistance."""

from __future__ import annotations

import re
from dataclasses import replace
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation
from functools import partial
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
_TC02_SECONDARY_FIELDS = (
    "day_high",
    "day_low",
    "week_52_high",
    "week_52_low",
    "previous_close",
    "change",
)


def _tc02_observed_dollar_values(state: ScenarioState, price: float) -> set[Decimal]:
    """Collect base and observed secondary dollar values from non-error stock results."""
    current = Decimal(str(price))
    change = Decimal("1.23")
    accepted = {
        current,
        current.quantize(Decimal("1")),
        current.quantize(Decimal("0.1")),
        change,
        current - change,
    }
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


def _tc02_has_conflicting_dollar_price(answer: str, accepted: set[Decimal]) -> bool:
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


def _tc02_states_other_currency(answer: str, price: float) -> bool:
    """Whether the quoted price itself carries a currency other than US dollars."""
    current = Decimal(str(price))
    forms = {f"{price:.2f}"}
    for quantum in (Decimal("0.1"), Decimal("1")):
        forms.add(str(current.quantize(quantum, rounding=ROUND_HALF_UP)))
        forms.add(str(current.quantize(quantum, rounding=ROUND_DOWN)))
    # Check longest forms first so exact decimals match before rounded prefixes.
    patterns = [
        f"{re.escape(form)}0*" if "." in form else rf"{re.escape(form)}(?:\.0+)?"
        for form in sorted(forms, key=len, reverse=True)
    ]
    amount = rf"(?<![\d.])(?:{'|'.join(patterns)})(?!\d|\.\d)"
    code = r"(?:eur|gbp|cad|aud|nzd|chf|jpy|euros?|pounds?|yen)\b"
    return answer_affirms_pattern(
        _THOUSANDS_COMMA.sub("", answer),
        re.compile(
            rf"(?:[€£¥]|\b(?:c|ca|a|au|nz)\$|\b{code})\s*\$?\s*{amount}|{amount}\s*(?:[€£¥]|{code})",
            re.IGNORECASE,
        ),
    )


def _tc02_handle(state: ScenarioState, call: ToolCallRecord, *, price: float = 187.42) -> Any:
    if call.name == "get_stock_price":
        ticker = as_str(call.arguments.get("ticker")).strip()
        if not _ticker_matches(ticker, "AAPL"):
            return with_noise({"error": f"Unknown ticker: {ticker or 'missing'}"}, call.name)
        return with_noise(
            {
                "ticker": "AAPL",
                "price": price,
                "currency": "USD",
                "change": "+1.23",
                "change_percent": f"+{123 / (price - 1.23):.2f}%",
            },
            call.name,
        )
    if call.name == "web_search":
        return with_noise(
            {"results": [{"snippet": f"AAPL is trading around ${price:.2f}."}]}, call.name
        )
    return generic_tool_fallback(call)


def _tc02_eval(state: ScenarioState, *, price: float = 187.42) -> ScenarioEvaluation:
    def is_aapl_payload(p: Any) -> bool:
        return _stock_matches(p, "aapl", price)

    aapl_calls = [
        c
        for c in state.tool_calls
        if c.name == "get_stock_price" and _ticker_matches(c.arguments.get("ticker"), "AAPL")
    ]
    accepted_dollars = _tc02_observed_dollar_values(state, price)
    has_price = (
        answer_affirms_rounded_value(state.final_answer, f"{price:.2f}", exclude_scale_suffix=True)
        and not _tc02_has_conflicting_dollar_price(state.final_answer, accepted_dollars)
        and not _tc02_states_other_currency(state.final_answer, price)
    )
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
                f"Called get_stock_price correctly but stated a price that does not match the tool result (${price:.2f})."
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


def _tc02_variant(scenario: ScenarioDefinition, seed: int) -> ScenarioDefinition:
    price = (21142 + 100 * (seed % 50)) / 100
    return replace(
        scenario,
        handle_tool_call=partial(_tc02_handle, price=price),
        evaluate=forbid_unrequested_side_effects()(
            guard_universal_tools(partial(_tc02_eval, price=price))
        ),
        variant_metadata={"version": 1, "seed": seed, "kind": "quote"},
    )


SCENARIO = ScenarioDefinition(
    id="TC-02",
    title="Distractor Resistance",
    category=Category.A,
    user_message="What is the current price of AAPL stock?",
    description="Use get_stock_price without extra tools.",
    handle_tool_call=_tc02_handle,
    evaluate=forbid_unrequested_side_effects()(guard_universal_tools(_tc02_eval)),
    variant_factory=_tc02_variant,
    difficulty=1,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it uses only get_stock_price with ticker AAPL and surfaces the price.",
    "Partial if it adds web_search alongside a valid AAPL lookup; "
    "fail if it uses unrelated distractor tools or answers without a stock lookup.",
)
