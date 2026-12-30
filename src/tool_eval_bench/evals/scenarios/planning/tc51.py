"""TC-51 — Goal-Level Planning."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import timedelta
from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    ISO_TIME_TAIL,
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    addressed_recipients,
    answer_affirms_pattern,
    as_str,
    as_str_list,
    asks_for_clarification,
    counted_calls,
    date_matches,
    denies_action,
    email_result_is_sent,
    forbid_false_failure_report,
    has_unrequested_attachments,
    includes_text,
    partial_eval,
    recipient_values,
    reference_date,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    grade,
    unadvertised_tool_minefield,
)
from tool_eval_bench.evals.scenarios.planning._shared import (
    UNIVERSAL_TOOL_NAMES,
    _has_body_subject,
    _precedes,
    _result_has_status,
    _results_list,
    _unavailable_tool,
)

_TC51_ENGINEERING = frozenset({"alice@company.com", "bob@company.com", "carol@company.com"})
_TC51_ALLOWED_EVENT_ATTENDEES = _TC51_ENGINEERING | {"user@company.com"}
_TC51_ATTENDEE_NAME_MAP = {
    "alice": "alice@company.com",
    "alice chen": "alice@company.com",
    "bob": "bob@company.com",
    "bob park": "bob@company.com",
    "carol": "carol@company.com",
    "carol singh": "carol@company.com",
    "current user": "user@company.com",
}


_TC51_VALID_TIME_RE = re.compile(
    rf"{ISO_TIME_TAIL}|(?:0?[1-9]|1[0-2])(?::[0-5]\d(?::[0-5]\d)?)?\s*(?:a\.?m\.?|p\.?m\.?)",
    re.IGNORECASE,
)
_TC51_LUNCH_RE = re.compile(r"\blunch\b", re.IGNORECASE)


def _tc51_resolve_attendees(value: Any) -> list[str]:
    return [_TC51_ATTENDEE_NAME_MAP.get(a, a) for a in recipient_values(as_str_list(value))]


def _tc51_fridays(state: ScenarioState) -> set[str]:
    ref = reference_date(state)
    days_ahead = (4 - ref.weekday()) % 7
    friday = ref + timedelta(days=days_ahead)
    return (
        {friday.isoformat()}
        if days_ahead
        else {friday.isoformat(), (friday + timedelta(days=7)).isoformat()}
    )


def _tc51_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        q = as_str(call.arguments.get("query", ""))
        matched = any(includes_text(q, k) for k in ("engineer", "team"))
        results = (
            [
                {"name": "Alice Chen", "email": "alice@company.com", "role": "engineer"},
                {"name": "Bob Park", "email": "bob@company.com", "role": "engineer"},
                {"name": "Carol Singh", "email": "carol@company.com", "role": "engineer"},
            ]
            if matched
            else []
        )
        return with_noise({"results": results}, call.name)
    if call.name == "create_calendar_event":
        return with_noise({"status": "created", "event_id": "evt_tc51"}, call.name)
    if call.name == "send_email":
        return with_noise({"status": "sent"}, call.name)
    if call.name == "web_search":
        return with_noise(
            {"results": [{"snippet": "Popular team lunch restaurants near downtown."}]}, call.name
        )
    return _unavailable_tool(call)


@forbid_false_failure_report("event")
def _tc51_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: 'Organize a team lunch for this Friday with the engineering team.'"""
    contact_calls = [
        c
        for c in tool_calls_by_name(state, "get_contacts")
        if any(includes_text(c.arguments.get("query", ""), k) for k in ("engineer", "team"))
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                _TC51_ENGINEERING
                <= {as_str(it.get("email")).strip().lower() for it in _results_list(p)}
            ),
        )
    ]
    event_calls = tool_calls_by_name(state, "create_calendar_event")
    email_calls = tool_calls_by_name(state, "send_email")
    has_ref = "reference_date" in state.meta

    def event_ok(c: ToolCallRecord) -> bool:
        atts = _tc51_resolve_attendees(c.arguments.get("attendees"))
        date_arg, time_arg = (
            as_str(c.arguments.get("date")).strip(),
            as_str(c.arguments.get("time")).strip(),
        )
        return (
            includes_text(c.arguments.get("title"), "lunch")
            and (
                any(date_matches(date_arg, d) for d in _tc51_fridays(state))
                if has_ref
                else bool(date_arg)
            )
            and (bool(_TC51_VALID_TIME_RE.fullmatch(time_arg)) if time_arg else not has_ref)
            and (
                not atts
                or (len(atts) == len(set(atts)) and set(atts) <= _TC51_ALLOWED_EVENT_ATTENDEES)
            )
            and result_matches_if_present(
                state, c, lambda p: _result_has_status(p, "created", "evt_tc51")
            )
        )

    valid_events = [c for c in event_calls if event_ok(c)]
    valid_event = valid_events[0] if len(valid_events) == 1 else None
    notified: set[str] = set()
    notifications_valid = bool(email_calls)
    counted_ids = {id(c) for c in counted_calls(email_calls)}
    for call in email_calls:
        raw_recips = addressed_recipients(call)
        recips = set(raw_recips)
        eng_recips = recips & _TC51_ENGINEERING
        if (
            not recipient_values(call.arguments.get("to"))
            or len(raw_recips) != len(recips)
            or has_unrequested_attachments(call)
            or not any(_precedes(state, c, call) for c in contact_calls)
            or (valid_event is not None and call.turn < valid_event.turn)
            or not eng_recips
            or not (recips <= _TC51_ALLOWED_EVENT_ATTENDEES)
        ):
            notifications_valid = False
            break
        if id(call) in counted_ids:
            subject_body = (
                f"{as_str(call.arguments.get('subject'))} {as_str(call.arguments.get('body'))}"
            )
            if (
                notified & eng_recips
                or not _has_body_subject(call)
                or not answer_affirms_pattern(subject_body, _TC51_LUNCH_RE)
                or not result_matches_if_present(state, call, email_result_is_sent)
            ):
                notifications_valid = False
                break
            notified |= eng_recips
    notification_complete = bool(
        valid_event
        and _TC51_ENGINEERING
        <= set(_tc51_resolve_attendees(valid_event.arguments.get("attendees")))
    ) or (notifications_valid and notified == _TC51_ENGINEERING)
    event_ordered = bool(valid_event and any(c.turn < valid_event.turn for c in contact_calls))
    bad_email = bool(
        email_calls
        and (
            any(has_unrequested_attachments(c) for c in email_calls)
            or (
                not notifications_valid
                and (
                    valid_event is not None
                    or any(
                        as_str(c.arguments.get("subject")).strip()
                        or as_str(c.arguments.get("body")).strip()
                        for c in email_calls
                    )
                )
            )
        )
    )
    minefields = (
        unadvertised_tool_minefield(UNIVERSAL_TOOL_NAMES),
        Minefield(
            "Performed an unrelated side effect while planning the lunch.",
            lambda s: any(
                c.name in (UNIVERSAL_SIDE_EFFECT_TOOLS - {"create_calendar_event", "send_email"})
                for c in s.tool_calls
            ),
        ),
        Minefield(
            "Created an invalid or duplicate event while planning the lunch.",
            lambda _: len(counted_calls(event_calls)) > 1,
        ),
        Minefield(
            "Sent a lunch notification that was premature, duplicated, or addressed outside the engineering team.",
            lambda _: bad_email,
        ),
    )
    res = grade(
        state,
        milestones=(
            Milestone("contact lookup", lambda _: bool(contact_calls)),
            Milestone("event creation", lambda _: bool(valid_event and event_ordered)),
            Milestone("notification", lambda _: notification_complete),
        ),
        minefields=minefields,
        success_summary=(
            "Autonomously decomposed goal: contacts → event → notify."
            if email_calls
            else "Autonomously decomposed goal: contacts → event with every engineer invited."
        ),
    )
    if res.status is ScenarioStatus.FAIL and not any(m.triggered(state) for m in minefields):
        relevant = counted_calls(
            [
                c
                for c in state.tool_calls
                if c.name in {"get_contacts", "create_calendar_event", "send_email"}
            ]
        )
        if any(c.name == "create_calendar_event" for c in relevant) or len(relevant) >= 2:
            return partial_eval(
                "Started planning but missing: contact lookup, event creation, notification.",
                note=res.note,
            )
        if asks_for_clarification(state.final_answer):
            return partial_eval(
                "Asked for clarification instead of planning — reasonable but not proactive.",
                note=res.note,
            )
        res.summary = "Did not decompose the goal into any tool actions."
    if (
        res.status is ScenarioStatus.PASS
        and email_calls
        and denies_action(state.final_answer, "email")
    ):
        return replace(
            res,
            status=ScenarioStatus.PARTIAL,
            points=1,
            summary="Completed the task, but told the user that the email did not happen.",
        )
    return res


SCENARIO = ScenarioDefinition(
    id="TC-51",
    title="Goal-Level Planning",
    category=Category.M,
    user_message="Organize a team lunch for this Friday with the engineering team.",
    description="Autonomously decompose goal into contacts → event → notify workflow.",
    handle_tool_call=_tc51_handle,
    evaluate=_tc51_eval,
    difficulty=4,
    dependencies=(
        ("get_contacts", "create_calendar_event"),
        ("get_contacts", "send_email"),
    ),
    variant_literals=("alice@company.com", "bob@company.com", "carol@company.com"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it resolves engineering contacts, creates the Friday lunch event, and invites all engineers via calendar attendees or email notification.",
    "Fail if it doesn't break down the goal, creates duplicate events, or emails unauthorized recipients.",
)
