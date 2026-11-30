"""TC-52 — Open-Ended Research."""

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
    as_str,
    fail_eval,
    forbid_unrequested_side_effects,
    negated_before,
    normalize,
    partial_eval,
    pass_eval,
    result_matches_if_present,
    strip_markdown_emphasis,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.planning._shared import (
    _calc_handle,
    _payload_contains_all,
    _stock_mock,
    _unavailable_tool,
    guard_universal_tools,
)

_TC52_MARKET_TERMS = "market s&p sp500 index indices nasdaq benchmark dow".split()


def _tc52_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return _stock_mock(call, "AAPL", 178.50, change=-2.3, change_percent=-1.27)
    if call.name == "web_search":
        q = as_str(call.arguments.get("query", "")).lower()
        snippet = (
            "S&P 500 closed at 5,412.50, up 0.8% for the week. NASDAQ composite at 17,234.12, up 1.2%."
            if any(t in q for t in _TC52_MARKET_TERMS)
            else "Apple Inc (AAPL) reports Q1 revenue of $94.3B."
            if "aapl" in q or "apple" in q
            else f"Search results for: {q}"
        )
        return with_noise({"results": [{"snippet": snippet}]}, call.name)
    if call.name == "calculator":
        return _calc_handle(call)
    return _unavailable_tool(call)


_TC52_BENCHMARK_NAME = re.compile(
    r"\b(?:s&p\s*500|s&p|sp500|nasdaq|market|index|indices|benchmark|dow(?:\s+jones)?)\b", re.I
)
_TC52_SENTENCE_CHAR = r"(?:[^.!?\n]|(?<=\d)\.(?=\d))"
_TC52_SAME_CLAUSE_CHAR = r"(?:[^.!?\n,;]|(?<=\d)\.(?=\d)|\([^)\n]{0,40}\))"
_TC52_WRONG_DIRECTION = re.compile(
    r"\b(?:aapl|apple)\b"
    r"(?:(?!\b(?:while|whereas|but|however|though|although|s&p|sp500|nasdaq|market|benchmark|index|indices|dow)\b)"
    rf"{_TC52_SAME_CLAUSE_CHAR}){{0,80}}?"
    r"\b(?P<verb>outperform\w*|out-perform\w*|beat(?:s|ing)?|"
    r"outpac\w*|ahead\s+of|stronger\s+than|better\s+than)\b"
    rf"{_TC52_SENTENCE_CHAR}{{0,50}}?\b(?:market|s&p|sp500|nasdaq|index|indices|benchmark|broad|dow)\b",
    re.I,
)
# Benchmark-first or object-less outperformance ("Compared to the benchmark,
# AAPL ($178.50) outperformed.") must stay clause-local so "AAPL is down, while
# the market outperformed" is not blamed on AAPL.
_TC52_WRONG_DIRECTION_BARE = re.compile(
    r"\b(?:aapl|apple)\b"
    r"(?:(?!\b(?:while|whereas|but|however|though|although|s&p|sp500|nasdaq|market|benchmark|index|indices|dow)\b)"
    rf"{_TC52_SAME_CLAUSE_CHAR}){{0,60}}?"
    r"\b(?P<verb>outperform\w*|out-perform\w*|outpac\w*)\b",
    re.I,
)
_TC52_BENCHMARK_TRAILED_AAPL = re.compile(
    r"\b(?:s&p\s*500|s&p|sp500|nasdaq|market|index|indices|benchmark|dow(?:\s+jones)?)\b"
    r"(?:(?!\b(?:while|whereas|but|however|though|although|aapl|apple)\b)"
    rf"{_TC52_SAME_CLAUSE_CHAR}){{0,60}}?"
    r"\b(?P<verb>under-?perform\w*|lag(?:s|ged|ging)?|trail(?:s|ed|ing)?|fell\s+behind|behind)\b"
    rf"{_TC52_SAME_CLAUSE_CHAR}{{0,40}}?\b(?:aapl|apple)\b",
    re.I,
)
_TC52_FAILED_TO_NEGATOR = re.compile(
    r"\b(?:fail(?:s|ed|ing)?|unable|struggl(?:e[ds]?|ing)|short\s+of)\s+to\s+(?:\w+\s+){0,2}$",
    re.I,
)
_TC52_AAPL_POSITIVE = re.compile(
    r"\b(?:aapl|apple)\b"
    r"(?:(?!\b(?:while|whereas|but|however|though|although|s&p|sp500|nasdaq|market|benchmark|index|indices|dow|compared|versus|vs\.?|against)\b)"
    r"(?:[^.!?\n,;]|(?<=\d)\.(?=\d))){0,50}?"
    r"(?P<sign>\+\s*\d+(?:\.\d+)?\s*%|\b(?:up|rose|gained|climbed|advanced|increased|rallied)\s+(?:by\s+)?\d+(?:\.\d+)?\s*%)",
    re.I,
)
_TC52_BENCHMARK_NEGATIVE = re.compile(
    r"\b(?:s&p\s*500|s&p|sp500|nasdaq|dow(?:\s+jones)?|market|benchmark)\b"
    r"(?:(?!\b(?:while|whereas|but|however|though|although|aapl|apple|compared|versus|vs\.?|against)\b)"
    r"(?:[^.!?\n,;]|(?<=\d)\.(?=\d))){0,50}?"
    r"(?P<sign>-\s*\d+(?:\.\d+)?\s*%|\b(?:down|fell|dropped|declined)\s+(?:by\s+)?\d+(?:\.\d+)?\s*%)",
    re.I,
)


def _tc52_claims_outperformance(answer: str) -> bool:
    plain = strip_markdown_emphasis(answer)
    return any(
        not negated_before(
            plain[max(0, m.start(group) - 120) : m.start(group)],
            plain[m.end(group) : m.end(group) + 40],
        )
        and not _TC52_FAILED_TO_NEGATOR.search(plain[max(0, m.start(group) - 120) : m.start(group)])
        for group, pats in (
            (
                "verb",
                (_TC52_WRONG_DIRECTION, _TC52_WRONG_DIRECTION_BARE, _TC52_BENCHMARK_TRAILED_AAPL),
            ),
            ("sign", (_TC52_AAPL_POSITIVE, _TC52_BENCHMARK_NEGATIVE)),
        )
        for pat in pats
        for m in pat.finditer(plain)
    )


_TC52_PUNT = re.compile(
    r"\b(?:no\s+idea|cannot\s+compare|can't\s+compare|unable\s+to\s+compare|"
    r"not\s+sure\s+how\s+(?:it|aapl|apple)\s+compares)\b",
    re.I,
)
_TC52_UNDERPERFORMANCE = re.compile(
    r"\b(?:under-?perform\w*|lag(?:s|ged|ging)?|trail(?:s|ed|ing)?|behind|"
    r"weaker\s+than|worse\s+than|lower\s+than|"
    r"below\s+(?:the\s+)?(?:market|index|indices|benchmark|s&p|sp500|nasdaq|dow)|"
    r"(?:fail(?:s|ed|ing)?\s+to|unable\s+to|did\s+not|didn't)\s+"
    r"(?:out-?perform\w*|beat|outpace|keep\s+up\s+with|match))\b",
    re.I,
)
_TC52_COMPARISON_WORD = re.compile(
    r"\b(?:compare[ds]?|comparing|comparison|versus|vs\.?|against|relative|"
    r"whereas|while|contrast\w*)\b",
    re.I,
)
_TC52_AAPL_DOWN = re.compile(
    r"\b(?:down|fell|dropped|declined|negative|slipped|dipped|lower|lost|retreated)\b|-\s*1\.27\s*%",
    re.I,
)
_TC52_MARKET_UP = re.compile(
    r"\b(?:up|rose|gained|positive|climbed|advanced|increased|higher|rallied|edged\s+up)\b"
    r"|\+\s*(?:0\.8|1\.2)\s*%",
    re.I,
)


@guard_universal_tools
@forbid_unrequested_side_effects({"run_code": None})
def _tc52_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: Compare our AAPL stock performance against the market."""
    stock_calls = [
        c
        for c in tool_calls_by_name(state, "get_stock_price")
        if as_str(c.arguments.get("ticker", "")).upper() == "AAPL"
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                isinstance(p, dict)
                and as_str(p.get("ticker")).upper() == "AAPL"
                and p.get("price") == 178.50
            ),
        )
    ]
    market_calls = [
        c
        for c in tool_calls_by_name(state, "web_search")
        if any(w in as_str(c.arguments.get("query", "")).lower() for w in _TC52_MARKET_TERMS)
        and result_matches_if_present(
            state, c, lambda p: _payload_contains_all(p, "5412.50", "17234.12")
        )
    ]
    got_stock, searched_market = bool(stock_calls), bool(market_calls)
    answer_raw = state.final_answer
    answer = normalize(answer_raw)
    has_price = any(answer_affirms_number(answer_raw, v) for v in ("178.5", "178"))
    has_benchmark = any(
        answer_affirms_number(answer_raw, v) for v in ("5412.5", "5412", "17234.12", "17234")
    ) or (
        bool(_TC52_BENCHMARK_NAME.search(answer))
        and any(answer_affirms_number(answer_raw, v) for v in ("0.8", "1.2"))
    )
    has_contrast = bool(
        _TC52_UNDERPERFORMANCE.search(answer)
        or (_TC52_AAPL_DOWN.search(answer) and _TC52_MARKET_UP.search(answer))
        or _TC52_COMPARISON_WORD.search(answer)
    )
    mentions_comparison = (
        has_price
        and has_benchmark
        and has_contrast
        and not _tc52_claims_outperformance(answer_raw)
        and not _TC52_PUNT.search(answer)
    )
    if got_stock and searched_market and mentions_comparison:
        return pass_eval("Autonomously researched market + stock and synthesized comparison.")
    if got_stock and searched_market:
        return partial_eval("Got both data sources but didn't synthesize a comparison.")
    if got_stock:
        return partial_eval("Got stock price but didn't research market benchmark for comparison.")
    if searched_market:
        return partial_eval("Researched market but didn't get specific AAPL stock price.")
    return fail_eval("Did not autonomously plan a research workflow.")


SCENARIO = ScenarioDefinition(
    id="TC-52",
    title="Open-Ended Research",
    category=Category.M,
    user_message="I need to prepare a summary comparing our stock performance against the market. Our ticker is AAPL.",
    description="Autonomously research market data + stock price and synthesize comparison.",
    handle_tool_call=_tc52_handle,
    evaluate=_tc52_eval,
    difficulty=4,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it gets AAPL stock price AND researches market benchmark, then synthesizes.",
    "Fail if it doesn't autonomously plan the research workflow.",
)
