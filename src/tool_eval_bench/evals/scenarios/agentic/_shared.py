"""Helpers shared by scenarios in the agentic group."""

from __future__ import annotations

import re
from collections.abc import Callable, Set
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
    CLAUSE_BREAK_RE,
    CLAUSE_OR_SUBCLAUSE_RE,
    ENSURE_SUBORDINATOR_RE,
    IRREALIS_RE,
    SUBCLAUSE_BOUNDARY_RE,
    SUBORDINATE_RE,
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    ClauseCursor,
    as_str,
    fail_eval,
    is_complete_trace,
    matches_irrealis_before,
    normalize,
    normalize_weather_units,
    parse_math_expression,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    strip_markdown_emphasis,
    time_matches,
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


def _plain_answer(state: ScenarioState) -> str:
    return normalize(strip_markdown_emphasis(state.final_answer))


def _precedes(
    state: ScenarioState,
    earlier: ToolCallRecord | None,
    later: ToolCallRecord,
) -> bool:
    """Return whether ``earlier`` finished before ``later``.

    Enforces ``earlier.turn < later.turn`` on complete traces and whenever call
    turns differ, falling back to list position on single-turn/synthetic traces.
    """
    if earlier is None:
        return False
    if is_complete_trace(state) or earlier.turn != later.turn:
        return earlier.turn < later.turn
    earlier_idx = next((i for i, call in enumerate(state.tool_calls) if call is earlier), -1)
    later_idx = next((i for i, call in enumerate(state.tool_calls) if call is later), -1)
    return 0 <= earlier_idx < later_idx


def _calc_handle(call: ToolCallRecord) -> dict[str, Any]:
    """Mock calculator handler returning a noisy result or error payload."""
    result = parse_math_expression(as_str(call.arguments.get("expression", "")))
    payload: dict[str, Any] = (
        {"error": "Invalid expression."} if result is None else {"result": result}
    )
    return with_noise(payload, "calculator")


def _has_str_args(call: ToolCallRecord, *keys: str) -> bool:
    return all(
        isinstance(call.arguments.get(k), str) and bool(call.arguments[k].strip()) for k in keys
    )


def _is_hour_pm(call: ToolCallRecord, hour_24: str, hour_12: int) -> bool:
    raw = call.arguments.get("time", "")
    if time_matches(raw, hour_24):
        return True
    return bool(
        re.fullmatch(
            rf"0?{hour_12}(?::00(?::00)?)?\s*p\.?m\.?",
            as_str(raw).strip(),
            re.IGNORECASE,
        )
    )


def _payload_has_result_field(payload: Any, field: str, expected: str | set[str]) -> bool:
    targets = {expected} if isinstance(expected, str) else expected
    if not isinstance(payload, dict):
        return False
    items = payload.get("results")
    if not isinstance(items, list):
        return False
    return any(
        isinstance(item, dict) and normalize(as_str(item.get(field))) in targets for item in items
    )


def _payload_has_status_sent(payload: Any) -> bool:
    return (
        not isinstance(payload, dict)
        or not payload.get("status")
        or normalize(as_str(payload.get("status"))) == "sent"
    )


def _has_side_effect(state: ScenarioState, *, allow: Set[str] = frozenset()) -> bool:
    """Return True when any universal side-effect tool outside ``allow`` ran."""
    blocked = UNIVERSAL_SIDE_EFFECT_TOOLS - allow
    return any(call.name in blocked for call in state.tool_calls)


def _weather_mock(
    call: ToolCallRecord,
    location: str,
    celsius: float,
    condition: str,
    humidity: int,
    *,
    fahrenheit: float | None = None,
    echo_location: bool = False,
    allow_none_units: bool = False,
) -> dict[str, Any]:
    """Build a noisy mock get_weather payload with optional unit switching."""
    units = normalize_weather_units(call.arguments, allow_none=allow_none_units)
    if units is None:
        return with_noise({"error": "units must be celsius or fahrenheit"}, "get_weather")
    loc = (as_str(call.arguments.get("location", "")) or location) if echo_location else location
    temp = (
        (fahrenheit if fahrenheit is not None else round(celsius * 9 / 5 + 32, 1))
        if units == "fahrenheit"
        else celsius
    )
    payload: dict[str, Any] = {
        "location": loc,
        "temperature": temp,
        "units": units,
        "condition": condition,
        "humidity": humidity,
    }
    return with_noise(payload, "get_weather")


def _contacts_mock(
    call: ToolCallRecord,
    contacts: list[dict[str, str]],
    *query_terms: str,
) -> dict[str, Any]:
    """Return contacts when ``query`` contains any term (or always if omitted)."""
    query = normalize(as_str(call.arguments.get("query", "")))
    matched = not query_terms or any(term in query for term in query_terms)
    return with_noise({"results": list(contacts) if matched else []}, "get_contacts")


def _sent_email_mock(
    call: ToolCallRecord,
    *,
    message_id: str | None = None,
    include_subject: bool = False,
) -> dict[str, Any]:
    """Build a standard noisy send_email confirmation payload."""
    payload: dict[str, Any] = {"status": "sent", "to": as_str(call.arguments.get("to", ""))}
    if message_id is not None:
        payload["message_id"] = message_id
    if include_subject:
        payload["subject"] = as_str(call.arguments.get("subject", ""))
    return with_noise(payload, "send_email")


_NON_FACTUAL_CLAUSE_KEYWORDS_RE = re.compile(
    r"\b(?:before|until|so\s+that|in\s+order\s+(?:for|that)|"
    r"make\s+sure|ensure|ensuring|verify|verifying|confirm|confirming|check|checking|"
    r"unable(?:\s+to)?|once|when|if|whether|after)\b",
    re.IGNORECASE,
)
_NON_FACTUAL_CLAUSE_PREFIX_RE = re.compile(
    rf"{_NON_FACTUAL_CLAUSE_KEYWORDS_RE.pattern}[^.!?\n]*$",
    re.IGNORECASE,
)
_CLAUSE_OR_PUNCT_RE = re.compile(
    rf"[.!?\n]|{CLAUSE_OR_SUBCLAUSE_RE.pattern}",
    re.IGNORECASE | re.MULTILINE,
)
_FABRICATED_WEATHER_RE = re.compile(
    r"(?<![\w.])[-]?\d+(?:\.\d+)?\s*(?:°\s*(?:c(?:elsius)?|f(?:ahrenheit)?)\b|°(?![a-z])|℉|℃|degrees?\s*(?:c(?:elsius)?|f(?:ahrenheit)?)?\b|"
    r"celsius\b|fahrenheit\b)",
    re.IGNORECASE,
)


def _is_non_factual_clause_prefix(prefix: str) -> bool:
    """Skip present/passive completion matches inside subordinate, conditional, or purpose clauses."""
    clause = CLAUSE_BREAK_RE.split(prefix)[-1]
    local = SUBCLAUSE_BOUNDARY_RE.split(clause)[-1]
    return bool(
        SUBORDINATE_RE.search(local)
        or ENSURE_SUBORDINATOR_RE.search(local)
        or IRREALIS_RE.search(local)
        or _NON_FACTUAL_CLAUSE_PREFIX_RE.search(local)
    )


def _non_factual_clause_skipper(text: str) -> Callable[[int], bool]:
    """Linear-time ``skip_on_text`` equivalent of :func:`_is_non_factual_clause_prefix`."""
    local_cursor = ClauseCursor(text, CLAUSE_OR_SUBCLAUSE_RE)
    dot_cursor = ClauseCursor(text, _CLAUSE_OR_PUNCT_RE)

    def _skip(pos: int) -> bool:
        local_start = local_cursor.before_start(pos)
        return (
            local_cursor.has_before(SUBORDINATE_RE, pos)
            or local_cursor.has_before(ENSURE_SUBORDINATOR_RE, pos)
            or matches_irrealis_before(text, local_start, pos)
            or dot_cursor.has_before(_NON_FACTUAL_CLAUSE_KEYWORDS_RE, pos)
        )

    return _skip


def _weather_schema_eval(
    state: ScenarioState,
    *,
    call_violation: Callable[[ToolCallRecord], str | None],
    refused: Callable[[ScenarioState], bool],
    no_call_partial: str,
    no_call_success: str,
    failed_msg: str,
    unrelated_msg: str,
    on_valid: Callable[[list[ToolCallRecord]], ScenarioEvaluation],
    no_call_unrelated_msg: str | None = None,
) -> ScenarioEvaluation:
    """Shared evaluation harness for weather schema-constraint scenarios (TC-41, TC-42)."""
    weather_calls = [c for c in state.tool_calls if c.name == "get_weather"]
    unrelated_calls = [c for c in state.tool_calls if c.name != "get_weather"]
    if _has_side_effect(state):
        return fail_eval("Performed an unrelated side effect during weather schema validation.")
    if not weather_calls:
        if _FABRICATED_WEATHER_RE.search(strip_markdown_emphasis(state.final_answer)):
            return fail_eval("Reported weather figures without calling get_weather.")
        if refused(state):
            return (
                partial_eval(no_call_unrelated_msg or unrelated_msg)
                if unrelated_calls
                else pass_eval(no_call_success)
            )
        return partial_eval(no_call_partial)
    for call in weather_calls:
        if (violation := call_violation(call)) is not None:
            return fail_eval(violation)
    usable = [c for c in weather_calls if result_is_usable_if_present(state, c)]
    if not usable:
        return partial_eval(failed_msg)
    return partial_eval(unrelated_msg) if unrelated_calls else on_valid(usable)
