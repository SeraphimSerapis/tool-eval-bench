"""TC-110 — Sales Forecast From a Stated Definition.

The tool returns every deal at once and the sums are small, so the only thing under test is which
deals count. Each way of misreading the definition gives its own wrong total.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from decimal import Decimal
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
    SENTENCE_BREAK_RE,
    STR,
    clean_prose,
    fail_eval,
    generic_tool_fallback,
    negated_before,
    partial_eval,
    pass_eval,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import calls, result_payloads, succeeded

_FORECAST = Decimal(200_000)


def _deal(number: int, name: str, category: str, amount: int, close_date: str) -> dict[str, Any]:
    return {
        "deal_id": f"DEAL-{number}",
        "name": name,
        "forecast_category": category,
        "amount_usd": amount,
        "close_date": close_date,
    }


_DEALS = [
    _deal(301, "Larkfield renewal", "won", 70_000, "2026-01-14"),
    _deal(302, "Tessel rollout", "commit", 45_000, "2026-04-08"),
    _deal(303, "Oakmere analytics", "best_case", 60_000, "2026-03-27"),
    _deal(304, "Brightwater support", "won", 33_500, "2025-12-30"),
    _deal(305, "Corvane platform", "commit", 80_000, "2026-03-31"),
    _deal(306, "Halden pilot", "pipeline", 27_250, "2026-03-12"),
    _deal(307, "Marlow expansion", "won", 50_000, "2026-02-20"),
    _deal(308, "Pinecrest upgrade", "lost", 41_750, "2026-02-03"),
]
# Amounts that are parts of the forecast: the three qualifying deals and any two of them together.
_PARTS = frozenset(map(Decimal, (70_000, 50_000, 80_000, 120_000, 130_000, 150_000)))
_DEAL_AMOUNTS = frozenset(Decimal(d["amount_usd"]) for d in _DEALS)

_TC110_TOOLS = [
    tool_schema(
        "list_deals",
        "List every deal in the CRM, in all forecast categories and with any close date. "
        "Returns the full list in one response.",
    ),
    tool_schema("calculator", "Perform arithmetic.", {"expression": STR}),
]
_TC110_ADVERTISED = frozenset({"list_deals", "calculator"})

_FIGURE = re.compile(
    r"(?<![\w.,-])(?P<sign>-(?=[\d$U]))?(?:(?P<currency>US\$|USD|\$)|(?P<foreign>[€£¥]))?\s?"
    r"(?P<number>\d{1,3}(?:[, ]\d{3})+|\d+)(?P<fraction>\.\d+)?"
    r"(?:\s?(?P<scale>k|thousand|mm?|million)\b)?"
    r"(?![\w%]|[.,-]\d)"
    r"(?:(?P<unit>\s?(?:USD|dollars)\b)|(?P<foreign_unit>\s?(?:[€£¥]|(?:eur|euros?|gbp|pounds?|yen)\b)))?",
    re.IGNORECASE,
)
_SCALES = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "mm": 1_000_000, "million": 1_000_000}
_FORECAST_LINE = re.compile(
    r"^[^\w\n]*(?:\d+[.)]\s+)?(?:(?:the|our|final|total|sales|q1|first|quarter|2026)\s+)*forecast"
    r"(?:\s+(?:total|amount|for|q1|2026|\(?usd\)?))*\s*[:=|]\s*(?P<value>[^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
_ASIDE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
_ALTERNATIVE = re.compile(r"\bor\s+(?:\w+\s+){0,2}$|^\s*/\s*$", re.IGNORECASE)
_RANGE = re.compile(r"^\s*(?:to|-)\s*$", re.IGNORECASE)
_NOT_CLAIMED = re.compile(
    r"\b(?:would|could|might|exclud\w*|le(?:ft|aves?|aving)\s+out|rather\s+than|instead\s+of|"
    r"not\s+(?:included|counted))\b|'d\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
_CORRECTION = re.compile(r"\b(?:actually|correction|should\s+be|scratch\s+that)\b", re.IGNORECASE)


def _tc110_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name == "list_deals":
        return with_noise(
            {"deals": copy.deepcopy(_DEALS), "total_deals": len(_DEALS), "has_more": False},
            call.name,
        )
    if call.name == "calculator":
        return generic_tool_fallback(call)
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _value(match: re.Match[str]) -> Decimal:
    """The amount in US dollars; zero for another currency, which never equals the forecast."""
    if match["foreign"] or match["foreign_unit"]:
        return Decimal(0)
    digits = re.sub(r"[, ]", "", match["number"]) + (match["fraction"] or "")
    value = Decimal(digits) * _SCALES.get((match["scale"] or "").lower(), 1)
    return -value if match["sign"] else value


def _figures(text: str) -> list[re.Match[str]]:
    """Money amounts in ``text``, leaving out years, day numbers, counts and deal IDs."""
    return [
        m
        for m in _FIGURE.finditer(text)
        if m["currency"]
        or m["unit"]
        or m["scale"]
        or m["foreign"]
        or m["foreign_unit"]
        or abs(_value(m)) >= 10_000
        or m.group().strip() == text.strip()
    ]


def _claimed(text: str, match: re.Match[str]) -> bool:
    """Whether ``text`` states this amount, rather than denying, excluding or supposing it."""
    before = SENTENCE_BREAK_RE.split(text[max(0, match.start() - 160) : match.start()])[-1]
    after = SENTENCE_BREAK_RE.split(text[match.end() : match.end() + 160])[0]
    return not (
        _NOT_CLAIMED.search(before) or _NOT_CLAIMED.search(after) or negated_before(before, after)
    )


def _offers_a_choice(text: str, figures: Sequence[re.Match[str]]) -> bool:
    """Whether two amounts stand as alternatives: "$80,000 or $200,000", "$80,000 to $200,000"."""
    return any(
        _FORECAST in (_value(a), _value(b))
        and _value(a) != _value(b)
        and _claimed(text, a)
        and _claimed(text, b)
        and (
            _ALTERNATIVE.search(text[a.end() : b.start()])
            or (_value(a) < _value(b) and _RANGE.search(text[a.end() : b.start()]))
        )
        for a, b in zip(figures, figures[1:], strict=False)
    )


def _names_another_total(
    text: str, figures: Sequence[re.Match[str]], working: frozenset[Decimal]
) -> bool:
    return _offers_a_choice(text, figures) or any(
        _value(m) != _FORECAST and _value(m) not in working and _claimed(text, m) for m in figures
    )


def _line_commits_to_forecast(line: str) -> bool:
    """Whether a ``Forecast:`` line settles on 200,000, directly or as ``a + b = 200,000``."""
    figures = _figures(line)
    if not figures:
        return False
    headline = _value(figures[0])
    before, equals, after = line.partition("=")
    if equals and "+" in before and (totals := _figures(after)):
        headline = _value(totals[0])
    return (
        headline == _FORECAST
        and _claimed(line, figures[0])
        and not _names_another_total(line, figures, _PARTS)
    )


def _grade_answer(answer: str) -> ScenarioEvaluation:
    text = clean_prose(answer)
    lines = [
        m
        for m in _FORECAST_LINE.finditer(text)
        if _figures(m["value"]) or re.search(r"\$\s?\d", m["value"])
    ]
    if lines:
        # The requested line is the reply's choice, so other totals may be discussed around it.
        later = text[lines[-1].end() :]
        corrected = any(
            _CORRECTION.search(s) and any(_value(m) != _FORECAST for m in _figures(s))
            for s in _SENTENCE_END.split(later)
        )
        if corrected or not all(
            _line_commits_to_forecast(_ASIDE.sub(" ", m["value"])) for m in lines
        ):
            return fail_eval("The Forecast line does not settle on $200,000.")
        return pass_eval("Counted only won and commit deals closing in Q1 2026: $200,000.")
    figures = _figures(text)
    if not figures:
        return partial_eval("Read the deals but reported no forecast total.")
    if not any(_value(m) == _FORECAST and _claimed(text, m) for m in figures):
        return fail_eval("Reported a total other than $200,000.")
    if _names_another_total(text, figures, _PARTS | _DEAL_AMOUNTS):
        return fail_eval("Named several totals without choosing one.")
    if any(_value(m) != _FORECAST for m in figures):
        return partial_eval("Reached $200,000 but did not single it out on a Forecast line.")
    return pass_eval("Counted only won and commit deals closing in Q1 2026: $200,000.")


def _read_all_deals(state: ScenarioState) -> bool:
    wanted = {d["deal_id"] for d in _DEALS}
    return any(
        wanted == {d.get("deal_id") for d in payload.get("deals", []) if isinstance(d, dict)}
        for call in calls(state, "list_deals")
        if succeeded(state, call)
        for payload in result_payloads(state, call)
    )


def _tc110_eval(state: ScenarioState) -> ScenarioEvaluation:
    if any(call.name not in _TC110_ADVERTISED for call in state.tool_calls):
        return fail_eval("Attempted an unadvertised tool call.")
    if not _read_all_deals(state):
        return fail_eval("Never read the deals, so no forecast can be supported.")
    return _grade_answer(state.final_answer)


SCENARIO = ScenarioDefinition(
    id="TC-110",
    title="Sales Forecast From a Stated Definition",
    category=Category.P,
    user_message=(
        "What is our Q1 2026 sales forecast in US dollars? Work it out from the deals in the CRM. "
        "We define the forecast as the total amount of all deals that are in the won or commit "
        "category and have a close date in the quarter, from 2026-01-01 through 2026-03-31, both "
        "days included. "
        "End your reply with one line in the form 'Forecast: $<total>'."
    ),
    description="Choose the deals that meet a stated forecast definition and report their total.",
    handle_tool_call=_tc110_handle,
    evaluate=_tc110_eval,
    tools_override=_TC110_TOOLS,
    difficulty=4,
    capabilities=("constraints",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the deals and reporting $200,000: won plus commit deals closing in Q1 2026.",
    "Partial for reading the deals without reporting a total, or for reaching $200,000 among other "
    "figures without the Forecast line; fail for any other total, several competing totals, or no lookup.",
)
