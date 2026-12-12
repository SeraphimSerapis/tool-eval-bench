"""TC-67 — Enum Constraint + Analysis."""

from __future__ import annotations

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
    as_str,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    normalize,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.structured._shared import (
    _json_schema,
    _missing_keys_eval,
    _parse_json_object,
    _schema_text,
    guard_universal_tools,
)

_VALID_SIGNALS = ["strong_buy", "buy", "hold", "sell", "strong_sell"]
_TC67_SCHEMA = _json_schema(
    "stock_analysis",
    {
        "ticker": STR,
        "price": NUM,
        "currency": STR,
        "signal": {"type": "string", "enum": _VALID_SIGNALS},
        "reasoning": STR,
    },
)
_NEWS_KEYWORDS = "news nvidia nvda nachrichten noticias 英伟达 新闻 エヌビディア ニュース".split()
_CJK_RANGES = (
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF66, 0xFF9F),
    (0x20000, 0x2EE5F),
    (0x2F800, 0x2FA1F),
    (0x30000, 0x3347F),
)


_NEWS_TOPIC_KEYWORDS = (
    "nvidia",
    "nvda",
    "英伟达",
    "エヌビディア",
    "aktie",
    "accion",
    "stock",
    "earnings",
    "quarter",
    "quartal",
    "trimestre",
    "ai",
    "gpu",
    "chip",
    "semiconductor",
)


def _tc67_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return with_noise(
            {
                "ticker": "NVDA",
                "price": 892.50,
                "currency": "USD",
                "change": "+15.30",
                "change_percent": "+1.74%",
                "volume": "42.3M",
            },
            "get_stock_price",
        )
    if call.name == "web_search":
        query = as_str(call.arguments.get("query")).lower()
        if not any(term in query for term in _NEWS_TOPIC_KEYWORDS):
            return with_noise({"results": []}, "web_search")
        return with_noise(
            {
                "results": [
                    {
                        "snippet": "NVIDIA (NVDA) reported record Q4 revenue of $22.1B, "
                        "up 265% year-over-year, driven by data center AI demand. "
                        "Analysts maintain buy ratings with average price target of $950.",
                    }
                ]
            },
            "web_search",
        )
    return generic_tool_fallback(call)


def _weighted_reasoning_len(text: str) -> int:
    return sum(2 if any(a <= ord(ch) <= b for a, b in _CJK_RANGES) else 1 for ch in text.strip())


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc67_eval(state: ScenarioState) -> ScenarioEvaluation:
    stock = [
        c
        for c in state.tool_calls
        if c.name == "get_stock_price"
        and normalize(as_str(c.arguments.get("ticker"))) == "nvda"
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                isinstance(p, dict)
                and normalize(as_str(p.get("ticker"))) == "nvda"
                and p.get("price") == 892.50
                and p.get("currency") == "USD"
            ),
        )
    ]
    if not stock:
        if any(c.name == "get_stock_price" for c in state.tool_calls):
            return partial_eval("Called get_stock_price, but looked up the wrong ticker or result.")
        return fail_eval("Did not call get_stock_price.")
    news_calls = [
        c
        for c in state.tool_calls
        if c.name == "web_search"
        and any(w in as_str(c.arguments.get("query")).lower() for w in _NEWS_KEYWORDS)
        and result_matches_if_present(
            state, c, lambda p: "nvidia" in str(p).lower() and "22.1b" in str(p).lower()
        )
    ]
    if not news_calls:
        return partial_eval("Produced a stock analysis without the required recent-news lookup.")
    if any(c.name not in {"get_stock_price", "web_search"} for c in state.tool_calls):
        return partial_eval("Called an unrelated tool during a structured stock analysis.")
    completion_turn = max(stock[0].turn, news_calls[0].turn)
    if any(
        c.turn > completion_turn and result_is_usable_if_present(state, c)
        for c in [*stock[1:], *news_calls[1:]]
    ):
        return partial_eval(
            "Repeated lookup calls in a later turn after already receiving NVDA price and news."
        )

    data = _parse_json_object(
        state.final_answer,
        not_json_msg="Called get_stock_price but output is not valid JSON.",
        not_obj_msg="Output is not a JSON object.",
    )
    if isinstance(data, ScenarioEvaluation):
        return data
    required = {"ticker", "price", "currency", "signal", "reasoning"}
    if err := _missing_keys_eval(data, required):
        return err
    signal_val = data.get("signal")
    if not isinstance(signal_val, str) or signal_val not in _VALID_SIGNALS:
        return partial_eval(f"Signal '{signal_val}' is not a valid enum value.")
    if data.get("price") != 892.50:
        return partial_eval("Price doesn't match tool result (892.50).")
    if normalize(as_str(data.get("ticker"))) != "nvda":
        return partial_eval("Ticker doesn't match tool result.")
    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str) or _weighted_reasoning_len(reasoning) < 20:
        return partial_eval("Reasoning field is too short — should explain the signal.")
    if data.get("currency") != "USD" or set(data) != required:
        return partial_eval("Analysis contains invalid currency or extra schema fields.")
    return pass_eval("Produced schema-compliant analysis with correct enum signal and tool data.")


SCENARIO = ScenarioDefinition(
    id="TC-67",
    title="Enum Constraint + Analysis",
    category=Category.O,
    user_message=(
        "Get the current stock price for NVDA and produce a stock analysis "
        "as JSON matching this schema. Research recent news "
        "to inform your signal. "
        "Once you have the price and news, reply with ONLY valid JSON matching this schema, "
        "with no extra text and no further tool calls.\n\n"
        f"Schema:\n```json\n{_schema_text(_TC67_SCHEMA)}\n```"
    ),
    description="Call tools and produce JSON with enum-constrained signal field.",
    handle_tool_call=_tc67_handle,
    evaluate=_tc67_eval,
    response_format_override=_TC67_SCHEMA,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it gets the stock price, researches news, and produces JSON with a valid enum signal.",
    "Fail if it skips get_stock_price. Partial if it misses news lookup, produces non-JSON, or uses an invalid signal enum value.",
)
