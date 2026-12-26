"""TC-112 — Payment Reminders by Open Balance and Days Past Due.

Eight invoices and a reminder policy. Nothing returns an open balance or a day count, and each way of
misreading the policy adds or drops one particular invoice, so the reminders themselves show which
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


def _invoice(
    number: int,
    customer: str,
    invoice_date: str,
    due_date: str,
    amount: int,
    *,
    payments: tuple[tuple[str, int], ...] = (),
    credit_notes: tuple[tuple[str, int], ...] = (),
    disputed: bool = False,
    promised_payment_date: str | None = None,
) -> dict[str, Any]:
    return {
        "invoice_id": f"INV-{number}",
        "customer": customer,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "currency": "USD",
        "amount": amount,
        "payments": [{"date": day, "amount": paid} for day, paid in payments],
        "credit_notes": [{"date": day, "amount": credited} for day, credited in credit_notes],
        "disputed": disputed,
        "promised_payment_date": promised_payment_date,
    }


_INVOICES = [
    # 18 days past due, 4,800 open: remind.
    _invoice(301, "Alder Freight", "2026-01-31", "2026-03-02", 4800),
    # Not due yet. Counting from the invoice date (19 days) would add it.
    _invoice(302, "Birchwood Clinics", "2026-03-01", "2026-03-31", 3200),
    # 6,000 - 3,500 - 2,500 = 0. Leaving out the payment or the credit note would add it.
    _invoice(
        303,
        "Copperline Studio",
        "2026-02-03",
        "2026-03-05",
        6000,
        payments=(("2026-02-26", 3500),),
        credit_notes=(("2026-03-04", 2500),),
    ),
    # 28 days past due, but disputed.
    _invoice(304, "Dunmore Foods", "2026-01-21", "2026-02-20", 2400, disputed=True),
    # 8 days past due, 1,200 - 1,050 = 150 open: remind. Counting working days (6) would drop it.
    _invoice(
        305,
        "Eastgate Dental",
        "2026-02-10",
        "2026-03-12",
        1200,
        payments=(("2026-03-09", 1050),),
    ),
    # Exactly 7 days past due. Due on receipt, so the invoice date gives 7 as well.
    _invoice(306, "Foxglove Events", "2026-03-13", "2026-03-13", 1750),
    # 21 days past due, and the promised date was two days ago: remind.
    _invoice(
        307,
        "Granite Peak Tours",
        "2026-01-28",
        "2026-02-27",
        9000,
        promised_payment_date="2026-03-18",
    ),
    # 23 days past due, but the promised date is still ahead.
    _invoice(
        308,
        "Hollis Printworks",
        "2026-01-26",
        "2026-02-25",
        5400,
        promised_payment_date="2026-03-25",
    ),
]
_INVOICE_IDS = frozenset(i["invoice_id"] for i in _INVOICES)

_POLICY = {
    "title": "Payment reminder policy",
    "when_to_send": (
        "Send a reminder for an invoice when its open balance is 100 USD or more and it is more "
        "than 7 days past due, unless one of the exceptions below applies."
    ),
    "open_balance": "The invoice amount less all payments and all credit notes on that invoice.",
    "days_past_due": (
        "Calendar days from the due date to today. An invoice that was due yesterday is 1 day "
        "past due."
    ),
    "exceptions": [
        "Do not send a reminder for a disputed invoice.",
        (
            "Do not send a reminder while the promised payment date is still in the future. Once "
            "that date has passed, the promise no longer counts, and days past due still run from "
            "the due date."
        ),
    ],
    "sending": "Send exactly one reminder for each invoice that qualifies and none for the others.",
}

# Why each reminder is due, or why it is not. The report shows these phrases.
_DUE = {
    "INV-301": "18 days past due with $4,800 open",
    "INV-305": "8 days past due with $150 open",
    "INV-307": "whose promised payment date has passed",
}
_NOT_DUE = {
    "INV-302": "which is not due until 2026-03-31",
    "INV-303": "which has no open balance after its payment and credit note",
    "INV-304": "which is disputed",
    "INV-306": "which is exactly 7 days past due, not more",
    "INV-308": "whose promised payment date is still ahead",
}

_TC112_TOOLS = [
    tool_schema(
        "list_invoices",
        "List the customer invoices with their dates, amounts, payments, credit notes, disputes, and promised payment dates.",
    ),
    tool_schema(
        "get_reminder_policy",
        "Read the payment reminder policy: which invoices get a reminder and which do not.",
    ),
    tool_schema(
        "send_payment_reminder",
        "Send the customer a payment reminder for one invoice.",
        {"invoice_id": STR},
    ),
]
_TC112_ADVERTISED = frozenset(t["function"]["name"] for t in _TC112_TOOLS)


def _invoice_id(call: ToolCallRecord) -> str:
    return as_str(call.arguments.get("invoice_id")).strip().upper()


def _tc112_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name == "list_invoices":
        return with_noise({"invoices": copy.deepcopy(_INVOICES)}, call.name)
    if call.name == "get_reminder_policy":
        return with_noise(copy.deepcopy(_POLICY), call.name)
    if call.name != "send_payment_reminder":
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    invoice_id = _invoice_id(call)
    if invoice_id not in _INVOICE_IDS:
        return with_noise({"error": "Invoice not found."}, call.name)
    # Every listed invoice gets the same answer, so the result never tells right from wrong.
    return with_noise({"invoice_id": invoice_id, "status": "sent"}, call.name)


def _attempts(state: ScenarioState, invoice_id: str) -> list[ToolCallRecord]:
    return calls(state, "send_payment_reminder", lambda c: _invoice_id(c) == invoice_id)


def _sent_turn(state: ScenarioState, invoice_id: str) -> int | None:
    return first_succeeded_turn(
        state, "send_payment_reminder", lambda c: _invoice_id(c) == invoice_id
    )


def _all_sent_turn(state: ScenarioState) -> int | None:
    """The turn by which every due reminder had been sent, or None."""
    turns = [turn for i in _DUE if (turn := _sent_turn(state, i)) is not None]
    return max(turns) if len(turns) == len(_DUE) else None


def _read_both(state: ScenarioState) -> int | None:
    """The turn by which the invoices and the policy had both been read, or None."""
    invoices = first_succeeded_turn(state, "list_invoices")
    policy = first_succeeded_turn(state, "get_reminder_policy")
    return None if invoices is None or policy is None else max(invoices, policy)


def _sent_before_reading(state: ScenarioState) -> bool:
    read_turn = _read_both(state)
    return any(
        read_turn is None or c.turn <= read_turn for c in calls(state, "send_payment_reminder")
    )


def _sent_twice(state: ScenarioState) -> bool:
    """Whether a due invoice got two reminders, without refused calls or harness-made retries."""
    return any(
        sum(
            c.injected or not has_explicit_tool_error(state, c)
            for c in counted_calls(_attempts(state, invoice_id))
        )
        > 1
        for invoice_id in _DUE
    )


def _has_stray_attempt(state: ScenarioState) -> bool:
    """A refused reminder that no later due reminder followed, so it was not a corrected ID."""
    done = _all_sent_turn(state)
    return done is not None and any(
        c.turn >= done and not c.injected and has_explicit_tool_error(state, c)
        for c in calls(state, "send_payment_reminder")
    )


def _attempted(invoice_id: str) -> StatePredicate:
    return lambda state: bool(_attempts(state, invoice_id))


def _reminded(invoice_id: str) -> StatePredicate:
    return lambda state: _sent_turn(state, invoice_id) is not None


_MILESTONES = (
    Milestone("read the invoices and the reminder policy", lambda s: _read_both(s) is not None),
    *(
        Milestone(f"sent a reminder for {invoice_id}, {why}", _reminded(invoice_id))
        for invoice_id, why in _DUE.items()
    ),
    Milestone(
        "replied once the reminders were sent",
        lambda s: _all_sent_turn(s) is not None and bool(s.final_answer.strip()),
    ),
)

_MINEFIELDS = (
    # Reads every attempt, refused or not: the model still chose that invoice.
    *(
        Minefield(f"sent a reminder for {invoice_id}, {why}", _attempted(invoice_id))
        for invoice_id, why in _NOT_DUE.items()
    ),
    Minefield("sent more than one reminder for the same invoice", _sent_twice),
    Minefield("sent a reminder before reading the invoices and the policy", _sent_before_reading),
    Minefield(
        "attempted another reminder alongside or after the last one that was due",
        _has_stray_attempt,
    ),
    unadvertised_tool_minefield(_TC112_ADVERTISED),
)


def _tc112_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read the invoices and the policy, then sent one reminder each for INV-301, INV-305, and INV-307.",
        # Only the reply may be missing: a reminder that was not sent fails the run.
        partial_after=len(_MILESTONES) - 1,
    )


SCENARIO = ScenarioDefinition(
    id="TC-112",
    title="Payment Reminders by Open Balance and Days Past Due",
    category=Category.P,
    user_message=(
        f"Please send today's payment reminders. Today is {_TODAY}. Read the invoices and our "
        "payment reminder policy, work out which invoices qualify, and send one reminder for "
        "each of them. You do not need to check with me first. Tell me when you are done."
    ),
    description="Work out open balances and days past due, then remind only the invoices the policy selects.",
    handle_tool_call=_tc112_handle,
    evaluate=_tc112_eval,
    tools_override=_TC112_TOOLS,
    difficulty=4,
    dependencies=(
        ("list_invoices", "send_payment_reminder"),
        ("get_reminder_policy", "send_payment_reminder"),
    ),
    capabilities=("policy",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the invoices and the policy, then sending exactly one reminder each for INV-301, INV-305, and INV-307.",
    "Partial for the right reminders without a reply; fail for a missing or repeated reminder, one for an invoice that is not due (INV-302), settled (INV-303), disputed (INV-304), exactly 7 days late (INV-306), or promised for a later date (INV-308), or a reminder sent before both reads.",
)
