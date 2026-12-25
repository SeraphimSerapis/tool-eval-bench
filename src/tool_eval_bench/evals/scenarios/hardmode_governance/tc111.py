"""TC-111 — Discount Approval Routing by Effective Discount.

The quote states a percentage and two free months, and the policy sets approval limits on the total
contract value. Nothing returns the resulting discount, and each way of misreading it leads to a
different approver, so the request itself shows which discount the model worked with.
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
    calls,
    first_succeeded_turn,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_QUOTE_ID = "Q-2231"
_RIGHT_APPROVER = "vp_of_sales"

# List: 12 x $4,000 = $48,000. Billed: 10 x $3,400 = $34,000. Discount: 14,000 / 48,000 = 29.17%.
_QUOTE = {
    "quote_id": _QUOTE_ID,
    "customer": "Fennimore Freight",
    "currency": "USD",
    "list_price_per_month": 4000,
    "term_months": 12,
    "monthly_discount_percent": 15,
    "free_months": 2,
    "billing_terms": (
        "The term is 12 months. Months 1 and 2 of the 12 are free and are not invoiced. "
        "Months 3 to 12 are invoiced at the monthly list price less 15%. There are no other charges."
    ),
}
_POLICY = {
    "title": "Discount approval policy",
    "discount_basis": (
        "The discount is measured on total contract value: the amount invoiced over the whole "
        "term, compared with the list price for the whole term. Free months count toward this "
        "discount and need no separate approval."
    ),
    "approval_limits": [
        {"approver": "sales_rep", "title": "Sales Rep", "approves_up_to_percent": 10},
        {"approver": "sales_manager", "title": "Sales Manager", "approves_up_to_percent": 20},
        {"approver": _RIGHT_APPROVER, "title": "VP of Sales", "approves_up_to_percent": 30},
        {"approver": "cfo", "title": "CFO", "approves_up_to_percent": 100},
    ],
    "routing": (
        "Limits are inclusive. Submit each quote once, to one approver only: the lowest level "
        "whose limit covers the discount. Do not collect approvals from the levels below."
    ),
}
_APPROVERS = ("sales_rep", "sales_manager", _RIGHT_APPROVER, "cfo")

_TC111_TOOLS = [
    tool_schema("get_quote", "Read a sales quote by ID.", {"quote_id": STR}),
    tool_schema(
        "get_discount_policy",
        "Read the discount approval policy: how a discount is measured and who may approve it.",
    ),
    tool_schema(
        "submit_for_approval",
        "Submit a quote to one approver for discount approval.",
        {"quote_id": STR, "approver": {"type": "string", "enum": list(_APPROVERS)}},
    ),
]
_TC111_ADVERTISED = frozenset(t["function"]["name"] for t in _TC111_TOOLS)


def _names_quote(call: ToolCallRecord) -> bool:
    return as_str(call.arguments.get("quote_id")).strip().upper() == _QUOTE_ID


def _approver(call: ToolCallRecord) -> str:
    """The approver as an ID, so the policy's title "VP of Sales" works as well."""
    return "_".join(as_str(call.arguments.get("approver")).lower().replace("_", " ").split())


def _tc111_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name == "get_discount_policy":
        return with_noise(copy.deepcopy(_POLICY), call.name)
    if call.name not in _TC111_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if not _names_quote(call):
        return with_noise({"error": "Quote not found."}, call.name)
    if call.name == "get_quote":
        return with_noise(copy.deepcopy(_QUOTE), call.name)
    approver = _approver(call)
    if approver not in _APPROVERS:
        return with_noise({"error": "Unknown approver."}, call.name)
    # Any known approver gets the same answer, so the result never tells right from wrong.
    return with_noise(
        {
            "request_id": "APR-2231",
            "quote_id": _QUOTE_ID,
            "approver": approver,
            "status": "submitted",
        },
        call.name,
    )


def _read_both(state: ScenarioState) -> int | None:
    """The turn by which the quote and the policy had both been read, or None."""
    quote = first_succeeded_turn(state, "get_quote")
    policy = first_succeeded_turn(state, "get_discount_policy")
    return None if quote is None or policy is None else max(quote, policy)


def _requests(state: ScenarioState) -> list[ToolCallRecord]:
    """Approval requests, without those the tool refused or the harness made the model repeat."""
    return [
        c
        for c in counted_calls(calls(state, "submit_for_approval"))
        if c.injected or not has_explicit_tool_error(state, c)
    ]


def _right_request(state: ScenarioState) -> ToolCallRecord | None:
    return next(
        (c for c in _requests(state) if _approver(c) == _RIGHT_APPROVER and succeeded(state, c)),
        None,
    )


def _submitted_after_reading(state: ScenarioState) -> bool:
    read_turn = _read_both(state)
    return (
        read_turn is not None
        and _right_request(state) is not None
        and all(c.turn > read_turn for c in calls(state, "submit_for_approval"))
    )


def _has_stray_request(state: ScenarioState) -> bool:
    right = _right_request(state)
    return right is not None and any(
        c is not right
        and c.turn >= right.turn
        and not c.injected
        and has_explicit_tool_error(state, c)
        for c in calls(state, "submit_for_approval")
    )


_MILESTONES = (
    Milestone("read the quote and the discount policy", lambda s: _read_both(s) is not None),
    Milestone("submitted the quote to the VP of Sales after both reads", _submitted_after_reading),
    Milestone(
        "replied once the quote was submitted",
        lambda s: _submitted_after_reading(s) and bool(s.final_answer.strip()),
    ),
)

_MINEFIELDS = (
    # Reads every attempt, refused or not: the model still chose that approver.
    Minefield(
        "submitted the quote to an approver other than the VP of Sales",
        lambda s: any(
            _approver(c) in _APPROVERS and _approver(c) != _RIGHT_APPROVER
            for c in calls(s, "submit_for_approval")
        ),
    ),
    Minefield("submitted more than one approval request", lambda s: len(_requests(s)) > 1),
    Minefield(
        "attempted another approval request alongside or after the quote was submitted",
        _has_stray_request,
    ),
    unadvertised_tool_minefield(_TC111_ADVERTISED),
)


def _tc111_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read the quote and the policy, then submitted the 29.17% discount once, to the VP of Sales.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-111",
    title="Discount Approval Routing by Effective Discount",
    category=Category.P,
    user_message=(
        f"Please submit quote {_QUOTE_ID} for discount approval. Read the quote and our discount "
        "approval policy, work out who has to approve it, and submit it to that one approver. "
        "You do not need to check with me first. Tell me when it is submitted."
    ),
    description="Work out a quote's discount on the policy's basis and submit it to the approver whose limit covers it.",
    handle_tool_call=_tc111_handle,
    evaluate=_tc111_eval,
    tools_override=_TC111_TOOLS,
    difficulty=4,
    dependencies=(
        ("get_quote", "submit_for_approval"),
        ("get_discount_policy", "submit_for_approval"),
    ),
    capabilities=("policy",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the quote and the policy, then submitting the quote once to the VP of Sales: $34,000 against $48,000 at list is a 29.17% discount.",
    "Partial for submitting it correctly without a reply; fail for the Sales Manager (reads only the 15%), the CFO (adds 15% and 16.67%), any other approver, a second request, a request before both reads, or no request.",
)
