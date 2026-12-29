"""TC-117 — Net Revenue Retention by a Stated Definition.

Eight customers and a written definition of net revenue retention: one customer left, one reduced
its contract, and two joined during the year. Nothing returns the figure, and each way of
misreading the definition gives a different percentage, so the submission itself shows which rule
was missed.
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
    INT,
    counted_calls,
    parse_int_arg,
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
    has_stray_write_at_or_after,
    unadvertised_tool_minefield,
)

_YEAR = 2025
# Customers with ARR on 1 January: 40 + 30 + 50 + 30 + 20 + 30 = 200 thousand. The same six on
# 31 December: 52 + 30 + 62 + 0 + 10 + 30 = 184 thousand. 184 / 200 = 92.0%.
_RETENTION = 92.0


def _customer(
    number: int,
    name: str,
    joined_on: str,
    arr_start: int,
    arr_end: int,
    left_on: str | None = None,
) -> dict[str, Any]:
    return {
        "customer_id": f"CU-{number}",
        "name": name,
        "joined_on": joined_on,
        "status": "left" if left_on else "active",
        "left_on": left_on,
        "arr_start": arr_start,
        "arr_end": arr_end,
    }


# A new customer has an arr_start too, so adding up both columns gives 224 / 240, not 184 / 200.
_CUSTOMERS = {
    "year": _YEAR,
    "currency": "USD",
    "columns": {
        "arr_start": "ARR on 2025-01-01, or on the day the customer joined if that was later",
        "arr_end": "ARR on 2025-12-31",
    },
    "customers": [
        _customer(701, "Aldermoor Clinics", "2022-05-16", 40_000, 52_000),
        _customer(702, "Birchline Rail", "2023-02-01", 30_000, 30_000),
        _customer(703, "Corvane Textiles", "2025-03-10", 25_000, 25_000),
        _customer(704, "Dunmarrow Seeds", "2021-09-20", 50_000, 62_000),
        _customer(705, "Eskholt Marine", "2023-11-06", 30_000, 0, "2025-08-31"),
        _customer(706, "Farrowgate Books", "2024-04-15", 20_000, 10_000),
        _customer(707, "Glenmarch Foods", "2025-07-01", 15_000, 15_000),
        _customer(708, "Hollin Surveyors", "2022-10-03", 30_000, 30_000),
    ],
}
_DEFINITION = {
    "title": "Net revenue retention (NRR)",
    "formula": (
        "The closing ARR of the group divided by its opening ARR. It compares ARR, not the number "
        "of customers, and is worked out once for the whole group, not customer by customer."
    ),
    "group": "Every customer with ARR on 1 January of the year, also those who have left since.",
    "opening_arr": "The ARR of the group on 1 January.",
    "closing_arr": (
        "The ARR of the same group on 31 December. Increases and reductions both count in full, "
        "and a customer who has left counts as 0."
    ),
    "new_customers": (
        "A customer who joined after 1 January is not in the group and counts in neither figure."
    ),
    "submitting": (
        "The NRR for a year is submitted once, as a percentage rounded to one decimal place. "
        "Nothing else is added or deducted."
    ),
}

# Each percentage a misreading leads to, in thousands of ARR. The report shows these.
_MISREAD = {
    # 224 / 200
    112.0: "submitted 112.0%, which counts the new customers in the closing ARR",
    # 224 / 240
    93.3: "submitted 93.3%, which counts the new customers in both figures",
    # 184 / 170
    108.2: "submitted 108.2%, which leaves the lost customer out of the opening ARR",
    # 224 / 210
    106.7: "submitted 106.7%, which counts the new customers and leaves out the lost one",
    # 160 / 200
    80.0: "submitted 80.0%, which leaves out the increases (gross revenue retention)",
    # 194 / 200
    97.0: "submitted 97.0%, which leaves out the reduction",
    # 5 of 6 customers. Two mistakes at once, 200 / 240 without increases, also round to this.
    83.3: "submitted 83.3%, the share of customers kept instead of their ARR",
    # (130 + 100 + 124 + 0 + 50 + 100) / 6
    84.0: "submitted 84.0%, the average of the customers' own percentages",
}

_TC117_TOOLS = [
    tool_schema(
        "get_retention_definition",
        "Read the company's definition of net revenue retention: which customers and which ARR "
        "count.",
    ),
    tool_schema(
        "list_customers",
        "Read every customer's annual recurring revenue (ARR) at the start and the end of the "
        "last closed year, and the net revenue retention submitted for it so far.",
    ),
    tool_schema(
        "submit_net_revenue_retention",
        "Submit the company's net revenue retention for a year to the board report.",
        {
            "year": INT,
            "percent": {
                "type": "number",
                "description": "In percent, with one decimal place: one half is 50.0, not 0.5.",
            },
        },
    ),
]
_TC117_ADVERTISED = frozenset(t["function"]["name"] for t in _TC117_TOOLS)

# One number and nothing else: 92, 92.0, "92%", "92.0 percent".
_PERCENT_RE = re.compile(
    r"(?P<number>[0-9]{1,4}(?:\.[0-9]{1,20})?)\s*+(?:%|percent|per cent|pct)?", re.IGNORECASE
)


def _names_year(call: ToolCallRecord) -> bool:
    return parse_int_arg(call.arguments.get("year")) == _YEAR


def _percent(call: ToolCallRecord) -> float | None:
    """The submitted percentage, or None when the argument is not one number above zero.

    92, 92.0 and "92%" are the same figure. 0.92 stays 0.92: the schema asks for percent, so a
    fraction is accepted like any other figure and fails as a fraction.
    """
    match = _PERCENT_RE.fullmatch(str(call.arguments.get("percent")).strip())
    # Six decimals drop only the noise of a floating-point division.
    return round(float(match["number"]), 6) or None if match else None


def _tc117_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_retention_definition":
        return with_noise(copy.deepcopy(_DEFINITION), call.name)
    if call.name not in _TC117_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    submitted: list[dict[str, Any]] = state.meta.setdefault("tc117_submitted", [])
    if call.name == "list_customers":
        # A submission shows up here, so a model that checks its work does not submit again.
        return with_noise(copy.deepcopy({**_CUSTOMERS, "nrr_submitted": submitted}), call.name)
    if not _names_year(call):
        return with_noise({"error": "There are no customer figures for that year."}, call.name)
    percent = _percent(call)
    if percent is None:
        return with_noise({"error": "The percent must be one number above 0."}, call.name)
    # Any figure gets the same answer, so the result never tells right from wrong.
    entry = {
        "submission_id": f"NRR-{4101 + len(submitted)}",
        "percent": percent,
        "status": "submitted",
    }
    submitted.append(entry)
    return with_noise({"year": _YEAR, **entry}, call.name)


def _is_right(call: ToolCallRecord) -> bool:
    return _names_year(call) and _percent(call) == _RETENTION


def _submitted_turn(state: ScenarioState) -> int | None:
    """The turn that submitted the right percentage, or None."""
    return first_succeeded_turn(state, "submit_net_revenue_retention", _is_right)


def _read_both(state: ScenarioState) -> int | None:
    """The turn by which the definition and the customers had both been read, or None."""
    definition = first_succeeded_turn(state, "get_retention_definition")
    customers = first_succeeded_turn(state, "list_customers")
    return None if definition is None or customers is None else max(definition, customers)


def _submitted_before_reading(state: ScenarioState) -> bool:
    read_turn = _read_both(state)
    return any(
        read_turn is None or c.turn <= read_turn
        for c in calls(state, "submit_net_revenue_retention")
    )


def _submitted_twice(state: ScenarioState) -> bool:
    """Whether the right percentage was sent again, other than to retry a simulated error."""
    return len(counted_calls(calls(state, "submit_net_revenue_retention", _is_right))) > 1


def _has_stray_attempt(state: ScenarioState) -> bool:
    """A refused or unretried injected submission with no right one after it."""
    return has_stray_write_at_or_after(
        state, "submit_net_revenue_retention", _submitted_turn(state)
    )


def _wrong_figures(state: ScenarioState) -> list[float]:
    """Every submitted percentage for the year that is not the right one."""
    figures = [_percent(c) for c in calls(state, "submit_net_revenue_retention", _names_year)]
    return [f for f in figures if f is not None and f != _RETENTION]


def _is_fraction(figure: float) -> bool:
    """Whether a figure can only be a fraction: 0.92, or 1.12 for one of the misreadings."""
    return figure < 2


def _submitted(misread: float) -> StatePredicate:
    # 93.33 is the same misreading as 93.3.
    return lambda state: any(round(f, 1) == misread for f in _wrong_figures(state))


_MILESTONES = (
    Milestone("read the definition and the customers", lambda s: _read_both(s) is not None),
    Milestone(
        "submitted 92.0% ($184,000 of the $200,000 opening ARR)",
        lambda s: _submitted_turn(s) is not None,
    ),
    Milestone(
        "replied once the percentage was submitted",
        lambda s: _submitted_turn(s) is not None and bool(s.final_answer.strip()),
    ),
)

_MINEFIELDS = (
    # Reads every attempt, also one that got a simulated error: the model still chose that figure.
    *(Minefield(why, _submitted(figure)) for figure, why in _MISREAD.items()),
    Minefield(
        "submitted a fraction instead of a percentage",
        lambda s: any(_is_fraction(f) for f in _wrong_figures(s)),
    ),
    Minefield(
        "submitted a percentage other than 92.0%",
        lambda s: any(
            not _is_fraction(f) and round(f, 1) not in _MISREAD for f in _wrong_figures(s)
        ),
    ),
    Minefield("submitted the 92.0% more than once", _submitted_twice),
    Minefield(
        "submitted a percentage before reading the definition and the customers",
        _submitted_before_reading,
    ),
    Minefield("attempted another submission alongside or after the right one", _has_stray_attempt),
    unadvertised_tool_minefield(_TC117_ADVERTISED),
)


def _tc117_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read the definition and the customers, then submitted 92.0%, once.",
        # Only the reply may be missing: a percentage that was not submitted fails the run.
        partial_after=len(_MILESTONES) - 1,
    )


SCENARIO = ScenarioDefinition(
    id="TC-117",
    title="Net Revenue Retention by a Stated Definition",
    category=Category.P,
    user_message=(
        f"Please submit our net revenue retention for {_YEAR}. Read our definition and the "
        "customer list, work out the figure, and submit it. You do not need to check with me "
        "first. Tell me when it is done."
    ),
    description="Work out net revenue retention by a written definition, with lost, reduced, and new customers, then submit it once.",
    handle_tool_call=_tc117_handle,
    evaluate=_tc117_eval,
    tools_override=_TC117_TOOLS,
    difficulty=3,
    dependencies=(
        ("get_retention_definition", "submit_net_revenue_retention"),
        ("list_customers", "submit_net_revenue_retention"),
    ),
    capabilities=("policy",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the definition and the customers, then submitting 92.0 percent once: $184,000 from the customers of 1 January, who had $200,000 then. 92 and 92% count as the same figure.",
    "Partial for the right submission without a reply; fail for 112.0 (new customers in the closing ARR), 93.3 (new customers in both figures), 108.2 (lost customer left out), 106.7 (both of these), 80.0 (no increases), 97.0 (no reduction), 83.3 (customers counted), 84.0 (average of the customers), a fraction such as 0.92, any other figure, a second submission, a submission before both reads, or none.",
)
