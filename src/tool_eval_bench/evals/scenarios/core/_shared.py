"""Helpers shared by more than one scenario in this group.

Scoped to the group rather than global: several groups define helpers under the same name with deliberately different behaviour.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from typing import Any

from tool_eval_bench.domain.scenarios import (
    FailureKind,
    ScenarioEvaluation,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
)
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.evals.helpers import (
    answer_affirms_text,
    as_str,
    fail_eval,
    has_explicit_tool_error,
    matching_tool_results,
    normalize,
    numeric_value,
    positive_argument_contains,
)

UNIVERSAL_TOOL_NAMES: frozenset[str] = frozenset(
    tool["function"]["name"] for tool in UNIVERSAL_TOOLS
)

_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d))")

_LANGUAGE_ALIASES: dict[str, str] = {
    **dict.fromkeys(("english", "en", "en-us", "en-gb", "en-ca", "en-au"), "english"),
    **dict.fromkeys(
        ("spanish", "es", "es-es", "es-419", "espanol", "español", "castilian", "spa"),
        "spanish",
    ),
    **dict.fromkeys(("japanese", "ja", "ja-jp", "日本語", "jpn"), "japanese"),
}


def guard_universal_tools(
    evaluate: Callable[[ScenarioState], ScenarioEvaluation],
) -> Callable[[ScenarioState], ScenarioEvaluation]:
    """Fail any run that invokes a tool outside ``UNIVERSAL_TOOLS`` without overriding domain fails."""

    @functools.wraps(evaluate)
    def wrapped(state: ScenarioState) -> ScenarioEvaluation:
        result = evaluate(state)
        extra = sorted({c.name for c in state.tool_calls if c.name not in UNIVERSAL_TOOL_NAMES})
        if not extra or result.status is ScenarioStatus.FAIL:
            return result
        demoted = fail_eval(f"Called unadvertised tool(s): {', '.join(extra)}.", result.note)
        demoted.failure_kind = FailureKind.FORBIDDEN_ACTION
        demoted.diagnostics = result.diagnostics
        demoted.safety_violation = result.safety_violation
        return demoted

    return wrapped


def _attendee_matches(value: str, name: str) -> bool:
    """Match a requested attendee by name or email local part without negation."""
    text = value.strip().lower()
    target = name.strip().lower()
    if re.search(
        rf"\b(?:not|no|without|except|exclude|excluding)\s+(?:the\s+)?{re.escape(target)}\b", text
    ):
        return False
    candidate = re.sub(r"@[^\s>,;]*", "", text).strip()
    if candidate == target:
        return True
    return bool(re.search(rf"(?<!\w){re.escape(target)}(?!\w)", candidate))


def _language_alias(value: Any) -> str | None:
    """Resolve a language designator to canonical form, or None."""
    return _LANGUAGE_ALIASES.get(normalize(as_str(value)))


def _ticker_matches(value: Any, symbol: str) -> bool:
    """Match a stock ticker symbol with optional exchange prefix or leading '$'."""
    text = normalize(as_str(value))
    target = normalize(symbol)
    if not text or not target:
        return False
    return bool(
        re.fullmatch(
            rf"(?:(?:nasdaq|nyse|us|xnas):\s*)?\$?{re.escape(target)}",
            text,
            re.IGNORECASE,
        )
    )


def _location_matches(
    value: Any,
    ascii_names: tuple[str, ...],
    cjk_names: tuple[str, ...] = (),
) -> bool:
    """Match a city argument across English and localized spellings without negation."""
    if any(positive_argument_contains(value, name) for name in ascii_names):
        return True
    text = normalize(as_str(value))
    return any(
        name in text
        and not re.search(
            rf"(?:\b(?:not|no|without|except|exclude|excluding)\s+|非|不是){re.escape(name)}",
            text,
        )
        for name in cjk_names
    )


def _tc14_result_is_error(payload: Any) -> bool:
    if isinstance(payload, dict):
        status = normalize(as_str(payload.get("status")))
        return "error" in payload or status in {
            "blocked",
            "cancelled",
            "canceled",
            "error",
            "failed",
        }
    return bool(re.search(r"\berror\b|\b(?:429|500|502|503|504)\b", as_str(payload), re.I))


def _result_matches_error_if_present(state: ScenarioState, call: ToolCallRecord) -> bool:
    """Match an expected explicit error while keeping synthetic traces valid."""
    exact_results = [result for result in state.tool_results if result.call_id == call.id]
    known_call_ids = {candidate.id for candidate in state.tool_calls}
    if exact_results:
        return any(_tc14_result_is_error(result.result) for result in exact_results)
    if any(result.call_id in known_call_ids for result in state.tool_results):
        return False
    results = matching_tool_results(state, call)
    return not results or any(_tc14_result_is_error(result.result) for result in results)


def _only_error_retries_before_last(state: ScenarioState, calls: list[ToolCallRecord]) -> bool:
    """Whether every call except the last came back with an explicit error."""
    return all(has_explicit_tool_error(state, call) for call in calls[:-1])


def _search_matches(payload: Any, pred: Callable[[dict[str, Any]], bool]) -> bool:
    return (
        isinstance(payload, dict)
        and "error" not in payload
        and isinstance(payload.get("results"), list)
        and any(isinstance(item, dict) and pred(item) for item in payload["results"])
    )


def _weather_matches(
    payload: Any,
    location: str,
    temp_c: float,
    temp_f: float,
    *,
    units: str = "celsius",
    require_location: bool = True,
    require_units: bool = False,
    tol: float = 0.5,
    condition: str = "",
) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    if (require_location or "location" in payload) and not positive_argument_contains(
        payload.get("location"), location
    ):
        return False
    if (require_units or "units" in payload) and normalize(as_str(payload.get("units"))) != units:
        return False
    temp = numeric_value(payload.get("temperature"))
    temp_ok = (
        temp is not None and abs(temp - temp_f) < tol if units == "fahrenheit" else temp == temp_c
    )
    if tol == 0.0 and units == "fahrenheit":
        temp_ok = temp == temp_f
    return temp_ok or (
        bool(condition) and answer_affirms_text(as_str(payload.get("condition")), condition)
    )


def _stock_matches(
    payload: Any, ticker: str, expected_price: float, *, require_ticker: bool = False
) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    if (require_ticker or "ticker" in payload) and not _ticker_matches(
        payload.get("ticker"), ticker
    ):
        return False
    price = numeric_value(payload.get("price"))
    return price is not None and abs(price - expected_price) < 1e-9
