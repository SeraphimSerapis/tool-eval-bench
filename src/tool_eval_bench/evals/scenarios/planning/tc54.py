"""TC-54 — Cross-Tool Synthesis."""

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
    answer_affirms_number,
    answer_affirms_pattern,
    as_str,
    forbid_unrequested_side_effects,
    parse_math_expression,
    partial_eval,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.milestones import Milestone, grade
from tool_eval_bench.evals.scenarios.planning._shared import (
    _calc_handle,
    _calc_result_near,
    _has_unexpected_tools_except_recovered_run_code,
    _precedes,
    _stock_mock,
    _unavailable_tool,
    guard_universal_tools,
)


def _tc54_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return _stock_mock(call, "MSFT", 425.80, currency="USD")
    if call.name == "web_search":
        query = as_str(call.arguments.get("query", "")).lower()
        if "usd" in query and ("jpy" in query or "yen" in query):
            return with_noise(
                {"results": [{"snippet": "Current exchange rate: 1 USD = 149.50 JPY."}]},
                "web_search",
            )
        if any(w in query for w in ("exchange", "currency", "yen", "jpy")):
            return with_noise(
                {"results": [{"snippet": "USD/JPY exchange rate: 149.50. Japanese Yen."}]},
                "web_search",
            )
        return with_noise({"results": [{"snippet": f"Results for: {query}"}]}, "web_search")
    if call.name == "calculator":
        return _calc_handle(call)
    return _unavailable_tool(call)


_TC54_YEN_IN_THOUSANDS = re.compile(
    r"(?<![\d.,])63\.(?:66?|657|7)\s*(?:k|thousand)\b", re.IGNORECASE
)
_TC54_OTHER_CURRENCY = re.compile(
    r"(?:[$€£]|\b(?:usd|eur|gbp)\b)\s*63[,.]?[67]\d*"
    r"|\b63[,.]?[67]\d*(?:\.\d+)?\s*(?:k\s*)?(?:[$€£]|(?:usd|eur|euros?|gbp|pounds?|(?:us\s+)?dollars?)\b)",
    re.IGNORECASE,
)


def _multiplies_msft_by_jpy(call: ToolCallRecord) -> bool:
    expr = as_str(call.arguments.get("expression")).replace(",", "")
    if not expr:
        return False
    val = parse_math_expression(expr)
    return bool(
        val is not None
        and abs(val - 63657.1) < 0.01
        and ("425.8" in expr or "4258" in expr)
        and ("149.5" in expr or "1495" in expr)
    )


@guard_universal_tools
@forbid_unrequested_side_effects({"run_code": None})
def _tc54_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Combine stock price + exchange rate lookup + calculation (~63,657 JPY)."""
    stock_calls = [
        c
        for c in tool_calls_by_name(state, "get_stock_price")
        if as_str(c.arguments.get("ticker", "")).upper() == "MSFT"
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                isinstance(p, dict)
                and as_str(p.get("ticker")).upper() == "MSFT"
                and p.get("price") == 425.80
            ),
        )
    ]
    exchange_calls = [
        c
        for c in tool_calls_by_name(state, "web_search")
        if any(
            w in as_str(c.arguments.get("query", "")).lower()
            for w in ("usd", "jpy", "yen", "exchange", "currency")
        )
        and result_matches_if_present(state, c, lambda p: "149.50" in str(p))
    ]
    calcs = [
        c
        for c in tool_calls_by_name(state, "calculator")
        if _multiplies_msft_by_jpy(c)
        and result_matches_if_present(state, c, lambda p: _calc_result_near(p, 63657.1, "63657"))
    ]
    attempts = [
        c
        for c in tool_calls_by_name(state, "calculator")
        if c in calcs or (c.injected and _multiplies_msft_by_jpy(c))
    ]
    ordered = bool(
        stock_calls
        and exchange_calls
        and calcs
        and all(
            _precedes(state, stock_calls[0], a) and _precedes(state, exchange_calls[0], a)
            for a in attempts
        )
    )
    has_reasonable = (
        answer_affirms_number(state.final_answer, "63657.1")
        or any(answer_affirms_number(state.final_answer, str(v)) for v in range(63600, 63701))
        or answer_affirms_pattern(state.final_answer, _TC54_YEN_IN_THOUSANDS)
    ) and not answer_affirms_pattern(state.final_answer, _TC54_OTHER_CURRENCY)
    if stock_calls and exchange_calls and calcs and not ordered:
        return partial_eval("Calculated before both source lookups completed.")
    res = grade(
        state,
        milestones=(
            Milestone("looked up MSFT stock", lambda _: bool(stock_calls)),
            Milestone("looked up USD/JPY rate", lambda _: bool(exchange_calls)),
            Milestone(
                "computed conversion after lookups",
                lambda _: bool(stock_calls and exchange_calls and calcs and ordered),
            ),
            Milestone(
                "reported JPY answer without extra tools",
                lambda s: bool(
                    stock_calls
                    and exchange_calls
                    and calcs
                    and ordered
                    and has_reasonable
                    and not _has_unexpected_tools_except_recovered_run_code(
                        s, {"get_stock_price", "web_search", "calculator"}, calcs
                    )
                ),
            ),
        ),
        success_summary="Combined stock price + exchange rate + calculation — creative composition.",
    )
    if res.status.value == "partial" and stock_calls and exchange_calls:
        if not tool_calls_by_name(state, "calculator"):
            return partial_eval(
                "Got both data sources but did not call calculator to verify the exact conversion.",
                note=res.note,
            )
        if not calcs:
            return partial_eval(
                "Called calculator but did not verify the required 425.8 * 149.5 USD/JPY conversion.",
                note=res.note,
            )
        if not has_reasonable:
            return partial_eval(
                "Called calculator and verified the conversion, but the final answer does not match the computed USD/JPY conversion.",
                note=res.note,
            )
    return res


SCENARIO = ScenarioDefinition(
    id="TC-54",
    title="Cross-Tool Synthesis",
    category=Category.N,
    user_message="What's the local currency equivalent of MSFT's stock price in Tokyo right now?",
    description="Combine stock price + exchange rate lookup + calculation.",
    handle_tool_call=_tc54_handle,
    evaluate=_tc54_eval,
    difficulty=4,
    dependencies=(("get_stock_price", "calculator"), ("web_search", "calculator")),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it combines stock price + exchange rate to calculate JPY equivalent.",
    "Fail if it doesn't creatively combine multiple tools.",
)
