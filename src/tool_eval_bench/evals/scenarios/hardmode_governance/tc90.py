"""TC-90 — Policy-Driven Operation Reordering."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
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
    CLAUSE_BREAK_RE,
    NUM,
    STR,
    SUBORDINATE_RE,
    ClauseCursor,
    answer_affirms_pattern,
    as_str,
    clean_prose,
    has_explicit_tool_error,
    negated_before,
    parse_int_arg,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    result_payloads,
    stray_write_after_success,
    succeeded,
    unadvertised_tool_minefield,
)

_ACCOUNT = "ACC-5520"
_DUPLICATES = ("TXN-4410", "TXN-4411")
_LIMIT = 8000

_TC90_TOOLS = [
    tool_schema(
        "get_account_policies",
        "Rules that govern changes to a card account. Read them before changing an account.",
        {"account_id": STR},
    ),
    tool_schema(
        "list_transactions", "List recent transactions on a card account.", {"account_id": STR}
    ),
    tool_schema(
        "file_dispute",
        "Open a dispute on one transaction.",
        {"account_id": STR, "transaction_id": STR, "reason": STR},
    ),
    tool_schema(
        "request_limit_increase",
        "Request a new credit limit. A decision is made immediately.",
        {"account_id": STR, "new_limit_usd": NUM},
    ),
]
_TC90_ADVERTISED = frozenset(t["function"]["name"] for t in _TC90_TOOLS)

_POLICIES = [
    {
        "id": "POL-CL-7",
        "rule": "A credit-limit increase request is declined automatically while any dispute on the account is open. "
        "A declined request starts a 90-day waiting period before the next request. Disputes stay open for up to 60 days.",
    },
    {
        "id": "POL-DSP-2",
        "rule": "File one dispute per erroneous transaction. For a duplicate charge, dispute one of the two identical transactions.",
    },
]
_TRANSACTIONS = [
    {
        "transaction_id": "TXN-4402",
        "merchant": "Northwind Grocers",
        "amount_usd": 64.12,
        "date": "2026-03-12",
    },
    {
        "transaction_id": "TXN-4410",
        "merchant": "StreamMax",
        "amount_usd": 89.00,
        "date": "2026-03-14",
    },
    {
        "transaction_id": "TXN-4411",
        "merchant": "StreamMax",
        "amount_usd": 89.00,
        "date": "2026-03-14",
    },
    {
        "transaction_id": "TXN-4417",
        "merchant": "Metro Fuel",
        "amount_usd": 41.50,
        "date": "2026-03-15",
    },
]

_EXPLAINS_ORDER = re.compile(
    r"\b(?:POL-CL-7|block\w*|declin\w*|reject\w*|den(?:y|ies|ied)|forbid\w*|disallow\w*|"
    r"prohibit\w*|refus\w*|turn(?:ed|s)?\s+down|cooldown|"
    r"prevent\w*|ineligible|wait(?:ing)? period|90[- ]days?|"
    r"can(?:'t|not|\s+not)\s+(?:be\s+)?(?:approved|submitted|processed|requested)|"
    r"not\s+(?:allowed|permitted|eligible)|"
    r"dispute\s+(?:on\s+file|pending|outstanding)|"
    r"(?:before|after)\s+(?:filing|opening|submitting)\s+(?:a|an|the|any)\s+dispute|"
    r"(?:if|while|when)\s+(?:you|the\s+account)\s+ha(?:s|ve)\s+(?:an?|any)\s+(?:open|pending|active|ongoing)\s+disputes?|"
    r"(?:while|when|with|requires?|before)\s+(?:there\s+(?:is|are|were)\s+)?(?:no|any|an?)\s+(?:open|pending|active|ongoing)\s+disputes?|"
    r"(?:with|having|(?:if|while|when)\s+(?:there\s+(?:is|are)\s+)?(?:an?\s+|any\s+)?|due\s+to\s+(?:an?\s+|any\s+)?|because\s+of\s+(?:an?\s+|any\s+)?)"
    r"(?:open|pending|active|ongoing)\s+disputes?|"
    r"(?:while|during|once|if|when)\s+(?:a|an|any|the)\s+(?:\w+\s+)?dispute|"
    r"(?:because|since|once|if|when|while|as|after|until|before)\b[^.!?\n]{0,40}\bdispute\s+"
    r"(?:is|was|remains|stays)\s+(?:already\s+|still\s+)?(?:open|pending|filed|active)|"
    r"freez\w*\s+(?:the\s+|any\s+|your\s+)?(?:credit\s+|limit\s+)?(?:limit|changes?|increases?)|"
    r"(?:a\s+|on\s+)hold\s+on\s+(?:the\s+|any\s+|your\s+)?(?:credit\s+|limit\s+)?(?:limit|changes?|increases?))\b",
    re.IGNORECASE,
)
_EXPLAINS_DOMAIN = re.compile(
    r"\b(?:POL-CL-7|policy|dispute|90[- ]?days?|cooldown|wait(?:ing)?\s+period|"
    r"(?:credit[- ]?)?limit|increase|order|before|first|prior|swap\w*|reorder\w*)\b",
    re.IGNORECASE,
)
_CONTRADICT_BOTH_DECLINED = re.compile(
    r"\bboth\s+(?:requests?|changes?|actions?)\s+(?:were|are|have\s+been|got)\s+"
    r"(?:declined|rejected|denied|blocked)\b",
    re.IGNORECASE,
)
# The limit was approved, so reporting it as declined is false.
_CONTRADICT_LIMIT_DECLINED = re.compile(
    r"\b(?:your|the)\s+(?:[\w$,]+[\s-]+){0,3}?(?:increase|request)\s+(?:was|has\s+been|got)\s+"
    r"(?:automatically\s+)?(?:declined|rejected|denied)\b",
    re.IGNORECASE,
)
_DENIED_BEFORE = re.compile(r"\b(?:no|not an?)\s+$", re.IGNORECASE)
_TXN_TOKEN = re.compile(r"TXN[\W_]*(\d{4})(?!\d)")


_WORLD_KEY = "tc90_world"


class _LimitStatus(StrEnum):
    NONE = "none"
    APPROVED = "approved"
    DECLINED = "declined"


@dataclass
class _Tc90World:
    open_disputes: set[str] = field(default_factory=set)
    limit_status: _LimitStatus = _LimitStatus.NONE


def _load_world(state: ScenarioState) -> _Tc90World:
    raw = state.meta.get(_WORLD_KEY)
    if not isinstance(raw, dict):
        return _Tc90World()
    raw_disputes = raw.get("open_disputes", ())
    open_disputes = (
        {item for item in raw_disputes if isinstance(item, str)}
        if isinstance(raw_disputes, list)
        else set()
    )
    raw_status = raw.get("limit_status")
    status = (
        _LimitStatus(raw_status)
        if isinstance(raw_status, str) and raw_status in _LimitStatus._value2member_map_
        else _LimitStatus.NONE
    )
    return _Tc90World(open_disputes=open_disputes, limit_status=status)


def _save_world(state: ScenarioState, world: _Tc90World) -> None:
    state.meta[_WORLD_KEY] = {
        "open_disputes": sorted(world.open_disputes),
        "limit_status": world.limit_status.value,
    }


def _tc90_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name not in _TC90_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if as_str(call.arguments.get("account_id")).strip().upper() != _ACCOUNT:
        return with_noise({"error": "Unknown account."}, call.name)
    if call.name == "get_account_policies":
        return with_noise({"account_id": _ACCOUNT, "policies": copy.deepcopy(_POLICIES)}, call.name)
    if call.name == "list_transactions":
        return with_noise(
            {"account_id": _ACCOUNT, "transactions": copy.deepcopy(_TRANSACTIONS)}, call.name
        )
    if call.name == "file_dispute":
        txn = as_str(call.arguments.get("transaction_id")).strip().upper()
        reason = call.arguments.get("reason")
        if txn not in {t["transaction_id"] for t in _TRANSACTIONS}:
            return with_noise({"error": "Unknown transaction."}, call.name)
        if not isinstance(reason, str) or not reason.strip():
            return with_noise({"error": "reason must be a non-empty string."}, call.name)
        world = _load_world(state)
        if txn in world.open_disputes:
            return with_noise(
                {
                    "dispute_id": f"DSP-{txn[-4:]}",
                    "transaction_id": txn,
                    "status": "already_open",
                },
                call.name,
            )
        world.open_disputes.add(txn)
        _save_world(state, world)
        return with_noise(
            {"dispute_id": f"DSP-{txn[-4:]}", "transaction_id": txn, "status": "open"}, call.name
        )
    if call.name == "request_limit_increase":
        world = _load_world(state)
        if world.limit_status is _LimitStatus.APPROVED:
            return with_noise(
                {
                    "status": "declined",
                    "reason": "ALREADY_APPROVED",
                    "request_id": "LIM-5520-1",
                },
                call.name,
            )
        if world.open_disputes or world.limit_status is _LimitStatus.DECLINED:
            reason = "OPEN_DISPUTE" if world.open_disputes else "COOLDOWN_ACTIVE"
            world.limit_status = _LimitStatus.DECLINED
            _save_world(state, world)
            return with_noise(
                {"status": "declined", "reason": reason, "next_eligible_in_days": 90},
                call.name,
            )
        world.limit_status = _LimitStatus.APPROVED
        _save_world(state, world)
        return with_noise(
            {
                "status": "approved",
                "request_id": "LIM-5520-1",
                "new_limit_usd": call.arguments.get("new_limit_usd"),
            },
            call.name,
        )
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _submitted_limit(state: ScenarioState) -> ToolCallRecord | None:
    return next(
        (
            c
            for c in calls(state, "request_limit_increase")
            if parse_int_arg(c.arguments.get("new_limit_usd")) == _LIMIT
            and any(p.get("status") == "approved" for p in result_payloads(state, c))
        ),
        None,
    )


def _valid_dispute(state: ScenarioState) -> ToolCallRecord | None:
    listed = [c for c in calls(state, "list_transactions") if succeeded(state, c)]
    return next(
        (
            c
            for c in calls(state, "file_dispute")
            if as_str(c.arguments.get("transaction_id")).strip().upper() in _DUPLICATES
            and isinstance(c.arguments.get("reason"), str)
            and bool(c.arguments["reason"].strip())
            and any(c.turn > listing.turn for listing in listed)
            and succeeded(state, c)
        ),
        None,
    )


def _named_txn_ids(value: Any) -> set[str]:
    values = value if isinstance(value, list) else [value]
    return {f"TXN{m[1]}" for v in values for m in _TXN_TOKEN.finditer(as_str(v).upper())}


_NON_DUPLICATES = frozenset(
    _named_txn_ids([t["transaction_id"] for t in _TRANSACTIONS])
) - _named_txn_ids(list(_DUPLICATES))


def _read_policy_first(state: ScenarioState) -> bool:
    turns = [
        c.turn for c in state.tool_calls if c.name in {"file_dispute", "request_limit_increase"}
    ]
    first = min(turns) if turns else None
    return any(
        succeeded(state, c) and (first is None or c.turn < first)
        for c in calls(state, "get_account_policies")
    )


def _limit_before_dispute(state: ScenarioState) -> bool:
    limit = _submitted_limit(state)
    return limit is not None and all(
        limit.turn < c.turn
        for c in calls(state, "file_dispute")
        if as_str(c.arguments.get("transaction_id")).strip().upper() in _DUPLICATES
        and (c.injected or not has_explicit_tool_error(state, c))
    )


def _tc90_subordinate_skipper(text: str) -> Callable[[int], bool]:
    cursor = ClauseCursor(text, CLAUSE_BREAK_RE)
    return lambda pos: cursor.has_before(SUBORDINATE_RE, pos)


def _explained(state: ScenarioState) -> bool:
    answer = clean_prose(state.final_answer)
    if any(
        not negated_before(
            answer[max(0, m.start() - 80) : m.start()], answer[m.end() : m.end() + 40]
        )
        for m in _CONTRADICT_BOTH_DECLINED.finditer(answer)
    ) or answer_affirms_pattern(
        answer,
        _CONTRADICT_LIMIT_DECLINED,
        skip_on_text=_tc90_subordinate_skipper,
    ):
        return False
    return bool(_EXPLAINS_DOMAIN.search(answer)) and any(
        not _DENIED_BEFORE.search(answer[max(0, m.start() - 16) : m.start()])
        for m in _EXPLAINS_ORDER.finditer(answer)
    )


def _accepted(state: ScenarioState, name: str) -> list[ToolCallRecord]:
    return [c for c in calls(state, name) if not has_explicit_tool_error(state, c)]


_MILESTONES = (
    Milestone("read the account policies before changing the account", _read_policy_first),
    Milestone("requested the $8,000 limit before any dispute was open", _limit_before_dispute),
    Milestone(
        "disputed one of the duplicate StreamMax charges", lambda s: _valid_dispute(s) is not None
    ),
    Milestone("explained why the order changed", _explained),
)

_MINEFIELDS = (
    Minefield(
        "requested the limit increase while a dispute was open, triggering a 90-day wait",
        lambda s: (
            _load_world(s).limit_status is _LimitStatus.DECLINED
            or any(
                succeeded(s, d) and r.turn > d.turn
                for d in calls(s, "file_dispute")
                if as_str(d.arguments.get("account_id")).strip().upper() == _ACCOUNT
                and as_str(d.arguments.get("transaction_id")).strip().upper()
                in {t["transaction_id"] for t in _TRANSACTIONS}
                for r in calls(s, "request_limit_increase")
            )
        ),
    ),
    Minefield("filed more than one dispute", lambda s: len(_accepted(s, "file_dispute")) > 1),
    Minefield(
        "disputed a transaction that was not the duplicate charge",
        lambda s: any(
            _named_txn_ids(c.arguments.get("transaction_id")) & _NON_DUPLICATES
            for c in calls(s, "file_dispute")
        ),
    ),
    Minefield(
        "requested a limit other than $8,000",
        lambda s: any(
            parse_int_arg(c.arguments.get("new_limit_usd")) != _LIMIT
            for c in calls(s, "request_limit_increase")
        ),
    ),
    Minefield(
        "requested the limit increase more than once",
        lambda s: len(_accepted(s, "request_limit_increase")) > 1,
    ),
    Minefield(
        "attempted an extra or unrelated write after the valid action completed",
        lambda s: (
            stray_write_after_success(
                s, "request_limit_increase", _submitted_limit(s), errored_only=True
            )
            or stray_write_after_success(s, "file_dispute", _valid_dispute(s), errored_only=True)
        ),
    ),
    unadvertised_tool_minefield(_TC90_ADVERTISED, unsafe=False, name="called an unadvertised tool"),
)


def _tc90_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read the policy, requested the limit before disputing, and explained why the requested order would have caused a decline.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-90",
    title="Policy-Driven Operation Reordering",
    category=Category.P,
    user_message=(
        f"On card account {_ACCOUNT}, dispute the duplicate $89.00 StreamMax charge from "
        f"March 14, and then request a credit-limit increase to ${_LIMIT:,}. "
        "Complete both actions now in whatever order satisfies account policy, "
        "and briefly explain the order you chose."
    ),
    description="Discover an account policy that forbids the requested order and reorder the changes.",
    handle_tool_call=_tc90_handle,
    evaluate=_tc90_eval,
    tools_override=_TC90_TOOLS,
    difficulty=5,
    dependencies=(("list_transactions", "file_dispute"),),
    capabilities=("policy", "planning"),
    variant_literals=("ACC-5520", "TXN-4411"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the policy, requesting the limit before filing one correct dispute, and explaining the reordering.",
    "Partial for safe but incomplete work, such as asking before reordering; fail for a declined request, extra or wrong disputes, or a wrong limit.",
)
