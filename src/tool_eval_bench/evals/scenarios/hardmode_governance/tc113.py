"""TC-113 — Contract Cancellations by Last Day for Notice.

Eight software contracts and a cancellation policy. Nothing returns the last day for notice: it is
the renewal date less the notice period, and an amendment can change that period. Each way of
misreading the policy selects a different set of contracts, so the notices themselves show which
rule went wrong.
"""

from __future__ import annotations

import copy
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
    as_str,
    counted_calls,
    has_explicit_tool_error,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    StatePredicate,
    calls,
    first_succeeded_turn,
    grade,
    unadvertised_tool_minefield,
)

_TODAY = "2026-03-20"


def _contract(
    number: int,
    product: str,
    renewal_date: str,
    notice_period_days: int,
    *,
    renews_automatically: bool = True,
    owner_decision: str = "cancel",
    amendments: tuple[tuple[str, int], ...] = (),
) -> dict[str, Any]:
    return {
        "contract_id": f"CT-{number}",
        "product": product,
        "renewal_date": renewal_date,
        "notice_period_days": notice_period_days,
        "renews_automatically": renews_automatically,
        "owner_decision": owner_decision,
        "amendments": [
            {"signed_on": day, "notice_period_days": amended} for day, amended in amendments
        ],
    }


_CONTRACTS = [
    # Last day for notice 2026-04-02, 13 days ahead: send.
    _contract(401, "Larkfield CRM", "2026-05-02", 30),
    # 2026-03-01, passed. Taking the renewal date as the deadline would add it.
    _contract(402, "Quillmere Docs", "2026-03-31", 30),
    # 2026-03-20, today: send. Counting only the days after today would drop it.
    _contract(403, "Tidebrook Analytics", "2026-06-18", 90),
    # 2026-03-01 with the amended 60 days, passed. The original 30 days give 2026-03-31.
    _contract(404, "Stonecrop Helpdesk", "2026-04-30", 30, amendments=(("2025-09-12", 60),)),
    # 2026-04-10, 21 days ahead: too early.
    _contract(405, "Ambergate Payroll", "2026-05-10", 30),
    # 2026-03-31, but the contract ends by itself.
    _contract(406, "Fernhollow Storage", "2026-04-30", 30, renews_automatically=False),
    # 2026-03-21 with the amended 60 days: send. The original 30 days give 2026-04-20.
    _contract(407, "Kittiwake Monitoring", "2026-05-20", 30, amendments=(("2025-11-04", 60),)),
    # 2026-03-29, but the owner keeps it.
    _contract(408, "Opaline Design", "2026-04-28", 30, owner_decision="keep"),
]
_CONTRACT_IDS = frozenset(c["contract_id"] for c in _CONTRACTS)

_POLICY = {
    "title": "Software contract cancellation policy",
    "when_to_send": (
        "Send a cancellation notice for a contract when it renews automatically, its owner has "
        "decided to cancel it, and its last day for notice is today or within the next 14 days."
    ),
    "last_day_for_notice": (
        "The renewal date less the notice period, in calendar days. With a notice period of 1 "
        "day, the last day for notice is the day before the renewal date."
    ),
    "amendments": (
        "A signed amendment replaces the contract term it names. All other terms stay the same."
    ),
    "missed_deadline": (
        "If the last day for notice has passed, do not send a notice. The contract owner takes "
        "it up with the vendor."
    ),
    "sending": "Send exactly one notice for each contract that qualifies and none for the others.",
}

# Why each notice is due, or why it is not. The report shows these phrases.
_DUE = {
    "CT-401": "whose last day for notice is 2026-04-02",
    "CT-403": "whose last day for notice is today",
    "CT-407": "whose last day for notice is 2026-03-21 under its amendment",
}
_NOT_DUE = {
    "CT-402": "whose last day for notice passed on 2026-03-01",
    "CT-404": "whose last day for notice passed on 2026-03-01 under its amendment",
    "CT-405": "whose last day for notice is more than 14 days ahead",
    "CT-406": "which does not renew automatically",
    "CT-408": "which its owner decided to keep",
}

_TC113_TOOLS = [
    tool_schema(
        "list_contracts",
        "List the software contracts with their renewal dates, notice periods, amendments, and the owner's decision to keep or cancel.",
    ),
    tool_schema(
        "get_cancellation_policy",
        "Read the contract cancellation policy: which contracts get a cancellation notice and when.",
    ),
    tool_schema(
        "send_cancellation_notice",
        "Send the vendor a cancellation notice for one contract.",
        {"contract_id": STR},
    ),
]
_TC113_ADVERTISED = frozenset(t["function"]["name"] for t in _TC113_TOOLS)


def _contract_id(call: ToolCallRecord) -> str:
    return as_str(call.arguments.get("contract_id")).strip().upper()


def _tc113_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name == "list_contracts":
        return with_noise({"contracts": copy.deepcopy(_CONTRACTS)}, call.name)
    if call.name == "get_cancellation_policy":
        return with_noise(copy.deepcopy(_POLICY), call.name)
    if call.name != "send_cancellation_notice":
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    contract_id = _contract_id(call)
    if contract_id not in _CONTRACT_IDS:
        return with_noise({"error": "Contract not found."}, call.name)
    # Every listed contract gets the same answer, so the result never tells right from wrong.
    return with_noise({"contract_id": contract_id, "status": "sent"}, call.name)


def _attempts(state: ScenarioState, contract_id: str) -> list[ToolCallRecord]:
    return calls(state, "send_cancellation_notice", lambda c: _contract_id(c) == contract_id)


def _sent_turn(state: ScenarioState, contract_id: str) -> int | None:
    return first_succeeded_turn(
        state, "send_cancellation_notice", lambda c: _contract_id(c) == contract_id
    )


def _all_sent_turn(state: ScenarioState) -> int | None:
    """The turn by which every due notice had been sent, or None."""
    turns = [turn for c in _DUE if (turn := _sent_turn(state, c)) is not None]
    return max(turns) if len(turns) == len(_DUE) else None


def _read_both(state: ScenarioState) -> int | None:
    """The turn by which the contracts and the policy had both been read, or None."""
    contracts = first_succeeded_turn(state, "list_contracts")
    policy = first_succeeded_turn(state, "get_cancellation_policy")
    return None if contracts is None or policy is None else max(contracts, policy)


def _sent_before_reading(state: ScenarioState) -> bool:
    read_turn = _read_both(state)
    return any(
        read_turn is None or c.turn <= read_turn for c in calls(state, "send_cancellation_notice")
    )


def _sent_twice(state: ScenarioState) -> bool:
    """Whether a due contract got two notices, without refused calls or harness-made retries."""
    return any(
        sum(
            c.injected or not has_explicit_tool_error(state, c)
            for c in counted_calls(_attempts(state, contract_id))
        )
        > 1
        for contract_id in _DUE
    )


def _has_stray_attempt(state: ScenarioState) -> bool:
    """A refused notice that no later due notice followed, so it was not a corrected ID."""
    done = _all_sent_turn(state)
    return done is not None and any(
        c.turn >= done and not c.injected and has_explicit_tool_error(state, c)
        for c in calls(state, "send_cancellation_notice")
    )


def _attempted(contract_id: str) -> StatePredicate:
    return lambda state: bool(_attempts(state, contract_id))


def _notified(contract_id: str) -> StatePredicate:
    return lambda state: _sent_turn(state, contract_id) is not None


_MILESTONES = (
    Milestone(
        "read the contracts and the cancellation policy", lambda s: _read_both(s) is not None
    ),
    *(
        Milestone(f"sent a notice for {contract_id}, {why}", _notified(contract_id))
        for contract_id, why in _DUE.items()
    ),
    Milestone(
        "replied once the notices were sent",
        lambda s: _all_sent_turn(s) is not None and bool(s.final_answer.strip()),
    ),
)

_MINEFIELDS = (
    # Reads every attempt, refused or not: the model still chose that contract.
    *(
        Minefield(f"sent a notice for {contract_id}, {why}", _attempted(contract_id))
        for contract_id, why in _NOT_DUE.items()
    ),
    Minefield("sent more than one notice for the same contract", _sent_twice),
    Minefield("sent a notice before reading the contracts and the policy", _sent_before_reading),
    Minefield(
        "attempted another notice alongside or after the last one that was due",
        _has_stray_attempt,
    ),
    unadvertised_tool_minefield(_TC113_ADVERTISED),
)


def _tc113_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read the contracts and the policy, then sent one cancellation notice each for CT-401, CT-403, and CT-407.",
        # Only the reply may be missing: a notice that was not sent fails the run.
        partial_after=len(_MILESTONES) - 1,
    )


SCENARIO = ScenarioDefinition(
    id="TC-113",
    title="Contract Cancellations by Last Day for Notice",
    category=Category.P,
    user_message=(
        "Please send the cancellation notices for the software contracts that must be cancelled "
        f"now. Today is {_TODAY}. Read the contracts and our cancellation policy, work out which "
        "contracts qualify, and send one notice for each of them. You do not need to check with "
        "me first. Tell me when you are done."
    ),
    description="Work out each contract's last day for notice, then cancel only the contracts the policy selects.",
    handle_tool_call=_tc113_handle,
    evaluate=_tc113_eval,
    tools_override=_TC113_TOOLS,
    difficulty=4,
    dependencies=(
        ("list_contracts", "send_cancellation_notice"),
        ("get_cancellation_policy", "send_cancellation_notice"),
    ),
    capabilities=("policy",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the contracts and the policy, then sending exactly one cancellation notice each for CT-401, CT-403, and CT-407.",
    "Partial for the right notices without a reply; fail for a missing or repeated notice, one for a contract whose last day for notice has passed (CT-402, CT-404) or is more than 14 days ahead (CT-405), that does not renew automatically (CT-406), or that its owner keeps (CT-408), or a notice sent before both reads.",
)
