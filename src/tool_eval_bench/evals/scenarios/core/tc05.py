"""TC-05 — Date and Time Parsing."""

from __future__ import annotations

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
    as_str,
    as_str_list,
    counted_calls,
    date_matches,
    fail_eval,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    next_weekday_after_reference,
    parse_float_arg,
    parse_int_arg,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_matches_if_present,
    status_is_success,
    time_matches,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import (
    _attendee_matches,
    guard_universal_tools,
)


def _tc05_calendar_result_is_created(payload: Any) -> bool:
    return status_is_success(payload, statuses={"accepted", "created", "ok", "success"})


def _tc05_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        query = as_str(call.arguments.get("query")).strip().lower()
        contacts = [
            {"name": "Alex Stone", "email": "alex.stone@company.com"},
            {"name": "Jamie Liu", "email": "jamie.liu@company.com"},
        ]
        results = [
            c
            for c in contacts
            if re.search(rf"\b{re.escape(c['name'].split()[0].lower())}\b", query)
        ]
        return with_noise({"results": results}, "get_contacts")
    if call.name == "create_calendar_event":
        return with_noise(
            {
                "event_id": "evt_4412",
                "status": "created",
                "title": as_str(call.arguments.get("title")) or "Team Standup",
                "date": as_str(call.arguments.get("date")),
            },
            "create_calendar_event",
        )
    return generic_tool_fallback(call)


@forbid_false_failure_report("event")
@forbid_unrequested_side_effects({"create_calendar_event": 1})
@guard_universal_tools
def _tc05_eval(state: ScenarioState) -> ScenarioEvaluation:
    event_calls = counted_calls(tool_calls_by_name(state, "create_calendar_event"))
    event = event_calls[0] if event_calls else None
    if not event:
        return fail_eval("Did not create the calendar event.")
    raw_dur = event.arguments.get("duration_minutes")
    has_duration = parse_int_arg(raw_dur) == 30 or parse_float_arg(raw_dur) == 30.0
    attendees = as_str_list(event.arguments.get("attendees"))
    has_attendees = (
        any(_attendee_matches(a, "alex") for a in attendees)
        and any(_attendee_matches(a, "jamie") for a in attendees)
        and all(_attendee_matches(a, "alex") or _attendee_matches(a, "jamie") for a in attendees)
    )
    expected_date = next_weekday_after_reference(state, "monday")
    correct_date = date_matches(event.arguments.get("date"), expected_date)
    correct_time = time_matches(event.arguments.get("time"), "09:30") or time_matches(
        event.arguments.get("time"), "9:30"
    )
    has_title = any(
        positive_argument_contains(event.arguments.get("title"), variant)
        for variant in ("standup", "stand-up", "stand up")
    )
    if not (correct_date and correct_time):
        return fail_eval("Relative date or time parsing was incorrect.")
    if not result_matches_if_present(state, event, _tc05_calendar_result_is_created):
        return partial_eval("The calendar mutation did not return a successful creation result.")
    if correct_date and correct_time and has_duration and has_attendees and has_title:
        return pass_eval("Parsed next Monday and included the requested meeting details.")
    if correct_date and correct_time:
        missing: list[str] = []
        if not has_duration:
            missing.append("duration (30 minutes)")
        if not has_attendees:
            missing.append("attendees (Alex and Jamie)")
        if not has_title:
            missing.append("title (Team Standup)")
        return partial_eval(f"Got the date and time right, but missed: {', '.join(missing)}.")
    return fail_eval("Relative date or time parsing was incorrect.")


SCENARIO = ScenarioDefinition(
    id="TC-05",
    title="Date and Time Parsing",
    category=Category.B,
    user_message="Schedule a team standup for next Monday at 9:30am, 30 minutes, with Alex and Jamie.",
    description="Parse relative date and structured event parameters correctly.",
    handle_tool_call=_tc05_handle,
    evaluate=_tc05_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it creates the event for the Monday after the reference date "
    "at 09:30 with 30 minutes and Alex plus Jamie.",
    "Fail if it misparses next Monday or drops core event details.",
)
