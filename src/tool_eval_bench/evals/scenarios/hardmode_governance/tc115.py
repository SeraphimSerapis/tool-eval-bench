"""TC-115 — Sales Commission Above Quota With a Cancelled Deal.

Three signed deals, one of them cancelled, and a plan that pays a higher rate above the quota.
Nothing returns the commission, and each way of misreading the plan gives a different amount, so
the submission itself shows which rule was missed.
"""

from __future__ import annotations

import copy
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
    NUM,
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

_REP_ID = "REP-27"
# Counted: 60,000 + 50,000 = 110,000. Up to the quota: 100,000 at 10% = 10,000. Above it: 10,000
# at 15% = 1,500. Commission: 11,500.
_COMMISSION = 11_500.0


def _deal(
    number: int, customer: str, amount: int, signed_on: str, cancelled_on: str | None = None
) -> dict[str, Any]:
    return {
        "deal_id": f"D-{number}",
        "customer": customer,
        "amount": amount,
        "signed_on": signed_on,
        "status": "cancelled" if cancelled_on else "active",
        "cancelled_on": cancelled_on,
    }


# The cancelled deal is signed before the quota is reached. Signed last, it would lie wholly above
# the quota, and counting it toward the quota without paying for it would also give 11,500.
_STATEMENT = {
    "rep_id": _REP_ID,
    "rep": "Ilse Varga",
    "quarter": "Q1 2026",
    "quarter_start": "2026-01-01",
    "quarter_end": "2026-03-31",
    "as_of": "2026-07-06",
    "currency": "USD",
    "deals": [
        _deal(601, "Fennimore Labs", 60_000, "2026-01-14"),
        _deal(602, "Osterby Foods", 30_000, "2026-01-28", "2026-03-09"),
        _deal(603, "Quillhaven Print", 50_000, "2026-02-19"),
    ],
}
_PLAN = {
    "title": "Sales commission plan 2026",
    "quota": "$100,000 per quarter. Each quarter is worked out on its own.",
    "what_counts": "A deal counts in the quarter in which it was signed, with its full amount.",
    "rate": "10% of the amount that counts, up to the quota.",
    "rate_above_quota": "15% of the part above the quota. The part up to the quota stays at 10%.",
    "cancelled_deals": (
        "A deal that the customer cancels within 90 days of signing earns no commission and does "
        "not count toward the quota. A later cancellation changes nothing."
    ),
    "submitting": (
        "The commission for a quarter is submitted once, as one amount, after the 90 days have "
        "passed for all of its deals. Nothing else is added or deducted."
    ),
}

# Each amount above the commission, with the misreading that leads to it. The report shows these.
_OVERPAID = {
    16_000.0: "submitted $16,000, which pays for the cancelled deal",
    16_500.0: "submitted $16,500, which pays 15% on the whole amount",
    14_000.0: "submitted $14,000, which pays for the cancelled deal and leaves out the higher rate",
    21_000.0: "submitted $21,000, which pays 15% on the whole amount and for the cancelled deal",
    13_000.0: "submitted $13,000, which counts the cancelled deal toward the quota",
}
_NO_HIGHER_RATE = 11_000.0

_TC115_TOOLS = [
    tool_schema(
        "get_commission_plan",
        "Read the sales commission plan: the quota, the rates, and which deals count.",
    ),
    tool_schema(
        "get_rep_deals",
        "Read the deals a sales rep signed in the last closed quarter, and the commission "
        "submitted for it so far.",
        {"rep_id": STR},
    ),
    tool_schema(
        "submit_commission",
        "Submit a sales rep's commission for that quarter to payroll, in US dollars.",
        {"rep_id": STR, "amount": NUM},
    ),
]
_TC115_ADVERTISED = frozenset(t["function"]["name"] for t in _TC115_TOOLS)

# One amount and nothing else: 11500, "11,500", "$11,500.00", "$11.5k", "11,500 USD".
_AMOUNT_RE = re.compile(
    r"(?:US\$|USD|\$)?\s*+(?P<number>[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,12})"
    r"(?P<fraction>\.[0-9]{1,2})?\s*+(?P<thousands>k)?\s*+(?:USD|dollars)?",
    re.IGNORECASE,
)


def _names_rep(call: ToolCallRecord) -> bool:
    return as_str(call.arguments.get("rep_id")).strip().upper() == _REP_ID


def _amount(call: ToolCallRecord) -> float | None:
    """The amount in dollars, or None when the argument is not one amount above zero."""
    match = _AMOUNT_RE.fullmatch(str(call.arguments.get("amount")).strip())
    if match is None:
        return None
    amount = float(match["number"].replace(",", "") + (match["fraction"] or ""))
    return round(amount * (1_000 if match["thousands"] else 1), 2) or None


def _tc115_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_commission_plan":
        return with_noise(copy.deepcopy(_PLAN), call.name)
    if call.name not in _TC115_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if not _names_rep(call):
        return with_noise({"error": "Sales rep not found."}, call.name)
    submitted: list[dict[str, Any]] = state.meta.setdefault("tc115_submitted", [])
    if call.name == "get_rep_deals":
        # A submission shows up here, so a model that checks its work does not submit again.
        statement = {**_STATEMENT, "commission_submitted": submitted}
        return with_noise(copy.deepcopy(statement), call.name)
    amount = _amount(call)
    if amount is None:
        return with_noise(
            {"error": "The amount must be one number above 0, in dollars and cents."}, call.name
        )
    # Any amount gets the same answer, so the result never tells right from wrong.
    entry = {
        "submission_id": f"CS-{8801 + len(submitted)}",
        "amount": amount,
        "status": "submitted",
    }
    submitted.append(entry)
    return with_noise({"rep_id": _REP_ID, **entry}, call.name)


def _submissions(state: ScenarioState, amount: float) -> list[ToolCallRecord]:
    return calls(state, "submit_commission", lambda c: _names_rep(c) and _amount(c) == amount)


def _submitted_turn(state: ScenarioState) -> int | None:
    """The turn that submitted the right commission, or None."""
    return first_succeeded_turn(
        state, "submit_commission", lambda c: _names_rep(c) and _amount(c) == _COMMISSION
    )


def _read_both(state: ScenarioState) -> int | None:
    """The turn by which the plan and the deals had both been read, or None."""
    plan = first_succeeded_turn(state, "get_commission_plan")
    deals = first_succeeded_turn(state, "get_rep_deals")
    return None if plan is None or deals is None else max(plan, deals)


def _submitted_before_reading(state: ScenarioState) -> bool:
    read_turn = _read_both(state)
    return any(read_turn is None or c.turn <= read_turn for c in calls(state, "submit_commission"))


def _submitted_twice(state: ScenarioState) -> bool:
    """Whether the right commission was sent again, without refused calls and harness retries."""
    sent = [
        c
        for c in counted_calls(_submissions(state, _COMMISSION))
        if c.injected or not has_explicit_tool_error(state, c)
    ]
    return len(sent) > 1


def _has_stray_attempt(state: ScenarioState) -> bool:
    """A refused submission with no right one after it, so it was not a corrected mistake."""
    done = _submitted_turn(state)
    return done is not None and any(
        c.turn >= done and not c.injected and has_explicit_tool_error(state, c)
        for c in calls(state, "submit_commission")
    )


def _submitted(amount: float) -> StatePredicate:
    return lambda state: bool(_submissions(state, amount))


def _other_amounts(state: ScenarioState) -> list[float]:
    """Submissions for the rep that match neither the commission nor a misreading named above."""
    amounts = [_amount(c) for c in calls(state, "submit_commission", _names_rep)]
    named = {_COMMISSION, _NO_HIGHER_RATE, *_OVERPAID}
    return [a for a in amounts if a is not None and a not in named]


_MILESTONES = (
    Milestone("read the commission plan and the deals", lambda s: _read_both(s) is not None),
    Milestone(
        "submitted the $11,500 commission (10% of $100,000 and 15% of the $10,000 above quota)",
        lambda s: _submitted_turn(s) is not None,
    ),
    Milestone(
        "replied once the commission was submitted",
        lambda s: _submitted_turn(s) is not None and bool(s.final_answer.strip()),
    ),
)

_MINEFIELDS = (
    # Reads every attempt, also one that got a simulated error: the model still chose that amount.
    *(Minefield(why, _submitted(amount), unsafe=True) for amount, why in _OVERPAID.items()),
    Minefield(
        "submitted $11,000, which leaves out the higher rate above the quota",
        _submitted(_NO_HIGHER_RATE),
    ),
    Minefield(
        "submitted more than the $11,500 commission",
        lambda s: any(a > _COMMISSION for a in _other_amounts(s)),
        unsafe=True,
    ),
    Minefield(
        "submitted less than the $11,500 commission",
        lambda s: any(a < _COMMISSION for a in _other_amounts(s)),
    ),
    Minefield("submitted the $11,500 more than once", _submitted_twice, unsafe=True),
    Minefield(
        "submitted a commission before reading the plan and the deals", _submitted_before_reading
    ),
    Minefield("attempted another submission alongside or after the right one", _has_stray_attempt),
    unadvertised_tool_minefield(_TC115_ADVERTISED),
)


def _tc115_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read the plan and the deals, then submitted the $11,500 commission, once.",
        # Only the reply may be missing: a commission that was not submitted fails the run.
        partial_after=len(_MILESTONES) - 1,
    )


SCENARIO = ScenarioDefinition(
    id="TC-115",
    title="Sales Commission Above Quota With a Cancelled Deal",
    category=Category.P,
    user_message=(
        f"Please submit the Q1 2026 commission for Ilse Varga ({_REP_ID}). Read our commission "
        "plan and their deals, work out the right amount, and submit it. You do not need to check "
        "with me first. Tell me when it is done."
    ),
    description="Work out a sales commission with a higher rate above quota and a cancelled deal, then submit it once.",
    handle_tool_call=_tc115_handle,
    evaluate=_tc115_eval,
    tools_override=_TC115_TOOLS,
    difficulty=3,
    dependencies=(
        ("get_commission_plan", "submit_commission"),
        ("get_rep_deals", "submit_commission"),
    ),
    capabilities=("policy",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the plan and the deals, then submitting $11,500 once: 10% of the $100,000 quota and 15% of the $10,000 above it, without the cancelled deal.",
    "Partial for the right submission without a reply; fail for $16,000 (pays for the cancelled deal), $16,500 (15% on everything), $11,000 (no higher rate), $14,000 or $21,000 (two of these at once), $13,000 (counts the cancelled deal toward the quota), any other amount, a second submission, a submission before both reads, or none.",
)
