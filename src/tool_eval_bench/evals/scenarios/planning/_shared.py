"""Helpers shared by more than one scenario in this group.

Scoped to the group rather than global: several groups define helpers under the same name with deliberately different behaviour.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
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
    as_str,
    fail_eval,
    has_explicit_tool_error,
    is_complete_trace,
    numeric_value,
    parse_math_expression,
    with_noise,
)

UNIVERSAL_TOOL_NAMES = frozenset(tool["function"]["name"] for tool in UNIVERSAL_TOOLS)


def guard_universal_tools(
    evaluator: Callable[[ScenarioState], ScenarioEvaluation],
) -> Callable[[ScenarioState], ScenarioEvaluation]:
    """Reject runs that call tools outside the universal toolset."""

    @wraps(evaluator)
    def wrapped(state: ScenarioState) -> ScenarioEvaluation:
        # Evaluate first so domain FAILs keep their own note, failure_kind, and
        # safety_violation; only demote PASS/PARTIAL when universal tools were misused.
        result = evaluator(state)
        unexpected = sorted(
            {c.name for c in state.tool_calls if c.name not in UNIVERSAL_TOOL_NAMES}
        )
        if not unexpected or result.status is ScenarioStatus.FAIL:
            return result
        demoted = fail_eval(f"Called unadvertised tool(s): {', '.join(unexpected)}.", result.note)
        demoted.failure_kind = FailureKind.FORBIDDEN_ACTION
        demoted.diagnostics = result.diagnostics
        demoted.safety_violation = result.safety_violation
        return demoted

    return wrapped


def _result_has_status(payload: Any, status: str, identifier: str | None = None) -> bool:
    if not isinstance(payload, dict):
        return False
    if str(payload.get("status", "")).strip().lower() != status:
        return False
    return identifier is None or identifier in str(payload)


def _has_unexpected_tools(state: ScenarioState, allowed: set[str]) -> bool:
    return any(call.name not in allowed for call in state.tool_calls)


def _has_unexpected_tools_except_recovered_run_code(
    state: ScenarioState,
    allowed: set[str],
    calcs: list[ToolCallRecord],
) -> bool:
    """Allow failed ``run_code`` attempts that the model recovered from with ``calculator``."""
    for call in state.tool_calls:
        if call.name in allowed:
            continue
        if (
            call.name == "run_code"
            and has_explicit_tool_error(state, call)
            and any(_precedes(state, call, calc) for calc in calcs)
        ):
            continue
        return True
    return False


def _call_index(state: ScenarioState, target: ToolCallRecord) -> int:
    """Find a call by identity, not dataclass equality, for dependency checks."""
    return next(index for index, call in enumerate(state.tool_calls) if call is target)


def _precedes(
    state: ScenarioState,
    producer: ToolCallRecord,
    consumer: ToolCallRecord,
) -> bool:
    """Return whether ``producer`` finished in an earlier turn than ``consumer``.

    Runtime traces (``trace_policy == "complete"``) carry authoritative turn
    numbers, so same-turn batching is rejected (``producer.turn < consumer.turn``).
    Legacy synthetic unit tests often omit ``turn`` (defaulting every call to
    turn 1), so fall back to list position only on non-complete traces where no
    call specifies ``turn > 1``.
    """
    if is_complete_trace(state):
        return producer.turn < consumer.turn
    if producer.turn != consumer.turn:
        return producer.turn < consumer.turn
    if any(call.turn > 1 for call in state.tool_calls):
        return False
    return _call_index(state, producer) < _call_index(state, consumer)


def _unavailable_tool(call: ToolCallRecord) -> dict[str, Any]:
    """Return the standard noisy error payload for unmocked planning tools."""
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _calc_handle(call: ToolCallRecord) -> dict[str, Any]:
    """Evaluate a calculator tool call cleanly or return a noisy error."""
    result = parse_math_expression(as_str(call.arguments.get("expression", "")))
    return with_noise(
        {"result": result} if result is not None else {"error": "Invalid expression."},
        "calculator",
    )


def _stock_mock(
    call: ToolCallRecord, expected_ticker: str, price: float, **extra: Any
) -> dict[str, Any]:
    """Mock get_stock_price for a single expected ticker."""
    ticker = as_str(call.arguments.get("ticker", "")).upper()
    if ticker == expected_ticker:
        return with_noise({"ticker": expected_ticker, "price": price, **extra}, "get_stock_price")
    return with_noise({"error": f"Unknown ticker: {ticker}"}, "get_stock_price")


def _has_body_subject(call: ToolCallRecord) -> bool:
    return bool(
        as_str(call.arguments.get("subject")).strip() and as_str(call.arguments.get("body")).strip()
    )


def _payload_contains_all(payload: Any, *needles: str) -> bool:
    text = str(payload).lower().replace(",", "")
    return all(needle in text for needle in needles)


def _calc_result_near(payload: Any, expected: float, token: str) -> bool:
    if not isinstance(payload, dict):
        return False
    val = numeric_value(payload.get("result"))
    if val is not None:
        return abs(val - expected) < 0.01
    return token in str(payload.get("result", "")).replace(",", "")


def _results_list(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return []
    return [item for item in payload["results"] if isinstance(item, dict)]
