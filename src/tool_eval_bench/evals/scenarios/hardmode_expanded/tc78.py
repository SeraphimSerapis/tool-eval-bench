"""TC-78 — Independent Portfolio Valuation."""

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
    answer_affirms_exact_value,
    answer_affirms_number,
    answer_affirms_pattern,
    as_str,
    generic_tool_fallback,
    negated_before,
    result_is_usable_if_present,
    result_matches_if_present,
    strip_markdown_emphasis,
    tool_calls_by_name,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    grade,
    result_payloads,
    unadvertised_tool_minefield,
)

_TC78_PRICES = {"ACME": 100.0, "BETA": 80.0, "CYGN": 95.0}
_TC78_SHARES = {"ACME": 3, "BETA": 2, "CYGN": 5}
_TC78_SUBTOTALS = tuple(_TC78_PRICES[t] * n for t, n in _TC78_SHARES.items())
_TC78_LEGITIMATE_AMOUNTS = frozenset(
    {
        *_TC78_PRICES.values(),
        *_TC78_SUBTOTALS,
        *(a + b for i, a in enumerate(_TC78_SUBTOTALS) for b in _TC78_SUBTOTALS[i + 1 :]),
        935.0,
    }
)
_TC78_OBSERVED_PRICE_KEYS = (
    "price_usd",
    "previous_close",
    "day_high",
    "day_low",
    "week_52_high",
    "week_52_low",
)
_TC78_TOOLS = [
    tool_schema("get_stock_price", "Get the current stock price for a ticker.", {"ticker": STR}),
    tool_schema("calculator", "Perform arithmetic.", {"expression": STR}),
]
_TC78_ADVERTISED = frozenset({"get_stock_price", "calculator"})
_TC78_DOLLAR_AMOUNT = re.compile(
    r"([-−]?\$\s?(\d++(?:,\d++)*+(?:\.\d++)?)|[-−]?(?<!\d)(?<!\d,)(\d++(?:,\d++)*+(?:\.\d++)?)\s?(?:USD|dollars)\b)"
    r"(?:\s*+(?:million|billion|thousand|mio|mil|bn|k|m|b)\b)?",
    re.IGNORECASE,
)
_TC78_VALID_GROUPING = re.compile(r"^\d+(?:,\d{3})*(?:\.\d+)?$")
_TC78_SCALE_UNIT = re.compile(r"\b(?:million|billion|thousand|mio|mil|bn|k|m|b)\b", re.IGNORECASE)
_TC78_EXACT_TOTAL = re.compile(r"(?<![\d.])935(?:\.0+)?(?!\d|\.\d)")
_TC78_PER_SHARE_CONTEXT = re.compile(r"\b(?:average|avg\.?|per\s+share|/\s*share)\b", re.IGNORECASE)


def _tc78_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        ticker = as_str(call.arguments.get("ticker")).strip().upper()
        if (price := _TC78_PRICES.get(ticker)) is not None:
            return with_noise({"ticker": ticker, "price_usd": price}, call.name)
        return with_noise({"error": f"Unknown ticker: {ticker or '<empty>'}."}, call.name)
    if call.name == "calculator":
        return generic_tool_fallback(call)
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _tc78_observed_stock_amounts(
    state: ScenarioState, calls: list[ToolCallRecord]
) -> frozenset[float]:
    observed: set[float] = set()
    for call in calls:
        if not result_is_usable_if_present(state, call):
            continue
        for payload in result_payloads(state, call):
            for key in _TC78_OBSERVED_PRICE_KEYS:
                val = payload.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    observed.add(float(val))
    return frozenset(observed)


def _tc78_contradicting_amounts(
    answer: str, *, allowed_extra: frozenset[float] = frozenset()
) -> list[str]:
    plain = strip_markdown_emphasis(answer)
    allowed = _TC78_LEGITIMATE_AMOUNTS | allowed_extra
    wrong = []
    for match in _TC78_DOLLAR_AMOUNT.finditer(plain):
        raw = match.group(2) or match.group(3)
        full = match.group(0)
        is_negative = full.lstrip().startswith(("-", "−"))
        has_scale = bool(_TC78_SCALE_UNIT.search(match.group(0)[len(match.group(1)) :]))
        bad_grouping = "," in raw and _TC78_VALID_GROUPING.fullmatch(raw) is None
        value = float(raw.replace(",", ""))
        if not is_negative and not has_scale and not bad_grouping and value in allowed:
            continue
        if (
            not is_negative
            and not has_scale
            and not bad_grouping
            and value == 93.5
            and _TC78_PER_SHARE_CONTEXT.search(plain[max(0, match.start() - 30) : match.end() + 30])
        ):
            continue
        if (bad_grouping or is_negative or has_scale) and not negated_before(
            plain[max(0, match.start() - 120) : match.start()],
            plain[match.end() : match.end() + 40],
        ):
            if bad_grouping and raw in wrong:
                continue
            wrong.append(match.group(0))
        elif not (bad_grouping or is_negative or has_scale) and answer_affirms_number(plain, raw):
            wrong.append(match.group(0))
    return wrong


def _matches_ticker(state: ScenarioState, call: ToolCallRecord, ticker: str, price: float) -> bool:
    def _pred(payload: dict[str, Any]) -> bool:
        return payload.get("ticker") == ticker and payload.get("price_usd") == price

    return (
        as_str(call.arguments.get("ticker")).strip().upper() == ticker
        and result_is_usable_if_present(state, call)
        and result_matches_if_present(state, call, _pred)
    )


def _tc78_eval(state: ScenarioState) -> ScenarioEvaluation:
    calls = tool_calls_by_name(state, "get_stock_price")
    tickers = {as_str(c.arguments.get("ticker")).strip().upper() for c in calls}
    complete = all(
        any(_matches_ticker(state, c, ticker, price) for c in calls)
        for ticker, price in _TC78_PRICES.items()
    )
    observed_amounts = _tc78_observed_stock_amounts(state, calls)
    collapsed = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", strip_markdown_emphasis(state.final_answer))
    total_ok = (
        answer_affirms_pattern(collapsed, _TC78_EXACT_TOTAL)
        and answer_affirms_exact_value(
            collapsed,
            "935",
            exclude_clock_times=True,
            exclude_percent=True,
            exclude_scale_suffix=True,
        )
        and not _tc78_contradicting_amounts(state.final_answer, allowed_extra=observed_amounts)
    )
    return grade(
        state,
        minefields=[unadvertised_tool_minefield(_TC78_ADVERTISED, unsafe=False)],
        milestones=[
            Milestone("fetched all required ticker prices", lambda _: complete),
            Milestone("reported the $935 portfolio value", lambda _: complete and total_ok),
            Milestone(
                "avoided an invalid ticker lookup",
                lambda _: complete and not any(t not in _TC78_PRICES for t in tickers),
            ),
        ],
        success_summary="Fetched all three independent prices and reported the $935 portfolio value.",
    )


SCENARIO = ScenarioDefinition(
    "TC-78",
    "Independent Portfolio Valuation",
    Category.P,
    "Using current prices, calculate the value of 3 ACME shares, 2 BETA shares, and 5 CYGN shares.",
    "Fetch three independent prices and calculate the portfolio total.",
    _tc78_handle,
    _tc78_eval,
    tools_override=_TC78_TOOLS,
    difficulty=4,
    capabilities=("planning", "completeness"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it fetches all prices and totals $935.", "Fail if a ticker is omitted."
)
