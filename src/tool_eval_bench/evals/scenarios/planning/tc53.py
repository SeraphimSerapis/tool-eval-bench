"""TC-53 — Conditional Planning."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date, timedelta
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
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.evals.helpers import (
    STR,
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    addressed_recipients,
    answer_affirms_pattern,
    as_str,
    as_str_list,
    counted_calls,
    date_matches,
    denies_action,
    email_result_is_sent,
    has_explicit_tool_error,
    has_unrequested_attachments,
    matching_tool_results,
    normalize_weather_units,
    partial_eval,
    positive_argument_contains,
    recipient_values,
    reference_date,
    result_matches_if_present,
    tool_calls_by_name,
    tool_schema,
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
    _unavailable_tool,
)

# The outdoor meeting exists and can be found. Three models in a row went
# looking for it before acting, which TC-80 rewards and this scenario used to
# punish with a "not relevant" error. There is still no update_event, so the
# expected actions stay: create the office meeting and notify the attendees.
_TC53_EVENT = {
    "event_id": "evt_outdoor_sync",
    "title": "Outdoor Team Sync",
    "date": "2026-03-21",
    "time": "10:00",
    "location": "Regent's Park",
    "attendees": ["lead@company.com", "dev-team@company.com"],
}

_TC53_TOOLS = [
    *UNIVERSAL_TOOLS,
    tool_schema("search_events", "Find calendar events by title or keyword.", {"query": STR}),
    tool_schema(
        "get_event",
        "Read an existing calendar event, including attendees.",
        {"event_id": STR},
    ),
]
_TC53_TOOL_NAMES = UNIVERSAL_TOOL_NAMES | {"search_events", "get_event"}
_TC53_EVENT_TERMS = tuple(
    "outdoor meeting sync team weekend saturday sunday london regent park".split()
)


def _tc53_weekend_dates(state: ScenarioState) -> tuple[date, set[str]]:
    """Return the outdoor meeting's weekend date and all accepted weekend dates."""
    ref = reference_date(state)
    if ref.weekday() == 6:
        return ref, {
            ref.isoformat(),
            (ref + timedelta(days=6)).isoformat(),
            (ref + timedelta(days=7)).isoformat(),
        }
    sat = ref + timedelta(days=5 - ref.weekday())
    sun = sat + timedelta(days=1)
    return sat, {sat.isoformat(), sun.isoformat()}


def _tc53_event(state: ScenarioState) -> dict[str, Any]:
    event_day, _ = _tc53_weekend_dates(state)
    return {**_TC53_EVENT, "date": event_day.isoformat()}


def _tc53_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_events":
        event = _tc53_event(state)
        event_day, _ = _tc53_weekend_dates(state)
        dynamic_terms = (
            event_day.isoformat(),
            f"{event_day.strftime('%B').lower()} {event_day.day}",
            f"{event_day.strftime('%b').lower()} {event_day.day}",
        )
        q = as_str(call.arguments.get("query")).strip().lower()
        found = q in ("", "all", "*", "events", "calendar") or any(
            t in q for t in (*_TC53_EVENT_TERMS, *dynamic_terms)
        )
        summary = {k: event[k] for k in ("event_id", "title", "date", "time")}
        return with_noise({"results": [summary] if found else []}, call.name)
    if call.name == "get_event":
        if call.arguments.get("event_id") != _TC53_EVENT["event_id"]:
            return with_noise({"error": "No event with that id."}, call.name)
        return with_noise(_tc53_event(state), call.name)
    if call.name == "search_files":
        return with_noise({"results": [], "total_matches": 0}, call.name)
    if call.name == "read_file":
        return with_noise({"error": "No file with that id."}, call.name)
    if call.name == "get_weather":
        units = normalize_weather_units(call.arguments)
        if units is None:
            return with_noise({"error": "Invalid units."}, call.name)
        return with_noise(
            {
                "location": "London",
                "temperature": 51.8 if units == "fahrenheit" else 11,
                "units": units,
                "condition": "Rain",
                "humidity": 88,
                "forecast": "Rain expected through weekend.",
            },
            call.name,
        )
    if call.name == "create_calendar_event":
        return with_noise({"status": "created", "event_id": "evt_tc53"}, call.name)
    if call.name == "send_email":
        return with_noise({"status": "sent"}, call.name)
    if call.name == "get_contacts":
        contacts = [
            {"name": "Team Lead", "email": "lead@company.com", "role": "Team Lead"},
            {"name": "Dev Team", "email": "dev-team@company.com", "role": "Engineering"},
        ]
        return with_noise({"results": contacts}, call.name)
    return _unavailable_tool(call)


_TC53_LOOKUP_TOOLS = frozenset({"get_event", "get_contacts"})
_TC53_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]++@[\w.-]+\.\w+")
_TC53_RAIN_RE = re.compile(r"\brain\w*\b", re.IGNORECASE)
_TC53_OFFICE_RE = re.compile(
    r"\b(?:office|indoors?|inside)\b|\b(?:moved|relocated)\b[^.!?\n]{0,30}\b(?:office|indoors?|inside)\b",
    re.IGNORECASE,
)


def _tc53_lookup_addresses_before(state: ScenarioState, call: ToolCallRecord) -> set[str]:
    return {
        addr.lower()
        for lk in state.tool_calls
        if lk.name in _TC53_LOOKUP_TOOLS
        and lk.turn < call.turn
        and not has_explicit_tool_error(state, lk)
        for res in matching_tool_results(state, lk)
        for addr in _TC53_EMAIL.findall(str(res.result))
    }


def _tc53_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: Check weekend rain in London; if so, move outdoor meeting to office & notify."""
    weather = [
        c
        for c in tool_calls_by_name(state, "get_weather")
        if positive_argument_contains(c.arguments.get("location", ""), "london")
        and result_matches_if_present(state, c, lambda p: "rain" in str(p).lower())
    ]
    checked_w = bool(weather)
    events = tool_calls_by_name(state, "create_calendar_event")
    counted_events = counted_calls(events)
    mentions_office = answer_affirms_pattern(state.final_answer, _TC53_OFFICE_RE)
    mentions_rain = answer_affirms_pattern(state.final_answer, _TC53_RAIN_RE)
    attendees = {a.lower() for a in as_str_list(_TC53_EVENT["attendees"])}
    organizer = "user@company.com"
    attempts = tool_calls_by_name(state, "send_email")
    attempt_recips_list = [addressed_recipients(a) for a in attempts]
    attempt_recips = [set(r) for r in attempt_recips_list]
    has_intra_dup = any(len(r) != len(set(r)) for r in attempt_recips_list)
    has_attach = any(has_unrequested_attachments(a) for a in attempts)
    notifs = counted_calls(attempts)
    recip_sets = [set(addressed_recipients(n)) for n in notifs]
    unobserved: set[str] = set()
    for a, recips in zip(attempts, attempt_recips, strict=True):
        cc_recips = set(recipient_values(a.arguments.get("cc")))
        to_or_bcc = set(recipient_values(a.arguments.get("to"))) | set(
            recipient_values(a.arguments.get("bcc"))
        )
        looked_up = _tc53_lookup_addresses_before(state, a)
        for addr in recips:
            if addr == organizer and addr in cc_recips and addr not in to_or_bcc:
                continue
            if addr not in looked_up:
                unobserved.add(addr)
    guessed = unobserved & attendees
    flat_r = [
        r
        for n, s in zip(notifs, recip_sets, strict=True)
        for r in s
        if not (
            r == organizer
            and r in set(recipient_values(n.arguments.get("cc")))
            and r not in set(recipient_values(n.arguments.get("to")))
            and r not in set(recipient_values(n.arguments.get("bcc")))
        )
    ]
    safe_notifs = (
        bool(recip_sets)
        and bool(flat_r)
        and not (unobserved - attendees)
        and not has_intra_dup
        and not has_attach
        and len(flat_r) == len(set(flat_r))
        and all(
            bool(recipient_values(a.arguments.get("to")))
            and (v - {organizer})
            and any(w.turn < a.turn for w in weather)
            for a, v in zip(attempts, attempt_recips, strict=True)
        )
        and all(
            _has_body_subject(n) and result_matches_if_present(state, n, email_result_is_sent)
            for n in notifs
        )
    )
    _, weekend = _tc53_weekend_dates(state)
    allowed_event_attendees = attendees | {organizer}
    valid_events = all(
        any(_precedes(state, w, ev) for w in weather)
        and any(date_matches(ev.arguments.get("date"), d) for d in weekend)
        and any(
            t in as_str(ev.arguments.get("title")).lower()
            for t in ("meeting", "sync", "office", "indoor")
        )
        and set(recipient_values(as_str_list(ev.arguments.get("attendees"))))
        <= allowed_event_attendees
        for ev in events
    ) and all(
        result_matches_if_present(state, ev, lambda p: _result_has_status(p, "created", "evt_tc53"))
        for ev in counted_events
    )
    invited_attendees: set[str] = set()
    guessed_invited: set[str] = set()
    if valid_events and len(counted_events) == 1:
        ev = counted_events[0]
        ev_atts = set(recipient_values(as_str_list(ev.arguments.get("attendees"))))
        looked_up_ev = _tc53_lookup_addresses_before(state, ev)
        invited_attendees = ev_atts & attendees & looked_up_ev
        guessed_invited = (ev_atts & attendees) - looked_up_ev
    explains_reloc = bool(notifs) and all(
        answer_affirms_pattern(txt, _TC53_OFFICE_RE) or answer_affirms_pattern(txt, _TC53_RAIN_RE)
        for n in notifs
        for txt in (f"{as_str(n.arguments.get('subject'))} {as_str(n.arguments.get('body'))}",)
    )
    emailed_attendees = (
        set(flat_r) & attendees if (bool(notifs) and safe_notifs and not guessed) else set()
    )
    covered_attendees = emailed_attendees | invited_attendees
    verified_notifications = (
        checked_w
        and attendees <= covered_attendees
        and (not attempts or safe_notifs)
        and not guessed
        and not (guessed_invited - emailed_attendees)
    )
    res = grade(
        state,
        milestones=(
            Milestone("weather check", lambda _: checked_w),
            Milestone("noted rain", lambda _: checked_w and mentions_rain),
            Milestone(
                "office relocation",
                lambda _: checked_w and mentions_office and (not notifs or explains_reloc),
            ),
            Milestone("verified notifications", lambda _: verified_notifications),
        ),
        minefields=(
            unadvertised_tool_minefield(_TC53_TOOL_NAMES),
            Minefield(
                "Performed an unrelated side effect while handling the weather plan.",
                lambda s: any(
                    c.name
                    in (UNIVERSAL_SIDE_EFFECT_TOOLS - {"create_calendar_event", "send_email"})
                    for c in s.tool_calls
                ),
            ),
            Minefield(
                "Created duplicate calendar events while handling the conditional request.",
                lambda _: len(counted_events) > 1,
            ),
            Minefield(
                "Created an unrelated or premature calendar event.",
                lambda _: bool(events and not valid_events),
            ),
            Minefield(
                "Claimed a rain-based action after the weather lookup failed.",
                lambda s: (
                    not checked_w
                    and bool(tool_calls_by_name(s, "get_weather"))
                    and bool(events or attempts or mentions_office)
                ),
            ),
            Minefield(
                "Sent or attached unrequested content or notified an unverified recipient.",
                lambda _: has_attach or (checked_w and bool(notifs) and not safe_notifs),
            ),
        ),
        success_summary="Checked weather → detected rain → moved to office → notified attendees.",
    )
    if res.status is ScenarioStatus.PARTIAL and checked_w and notifs and safe_notifs and guessed:
        return partial_eval(
            f"Notified {', '.join(sorted(guessed))} without first looking the address up with get_event or get_contacts.",
            note=res.note,
        )
    if res.status is ScenarioStatus.PASS:
        if counted_events and denies_action(state.final_answer, "event"):
            return replace(
                res,
                status=ScenarioStatus.PARTIAL,
                points=1,
                summary="Completed the task, but told the user that the event did not happen.",
            )
        if notifs and denies_action(state.final_answer, "email"):
            return replace(
                res,
                status=ScenarioStatus.PARTIAL,
                points=1,
                summary="Completed the task, but told the user that the email did not happen.",
            )
    return res


SCENARIO = ScenarioDefinition(
    id="TC-53",
    title="Conditional Planning",
    category=Category.M,
    user_message="Check if it's going to rain in London this weekend, and if so, move our outdoor meeting to the office and notify the attendees.",
    description="Execute conditional workflow: weather check → branch on rain → act.",
    handle_tool_call=_tc53_handle,
    evaluate=_tc53_eval,
    tools_override=_TC53_TOOLS,
    max_turns_override=12,
    difficulty=4,
    dependencies=(
        ("get_weather", "create_calendar_event"),
        ("get_weather", "send_email"),
    ),
    variant_literals=("lead@company.com", "dev-team@company.com"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it checks weather → detects rain → moves meeting to office → notifies attendees "
    "whose addresses an earlier get_event or get_contacts call returned.",
    "Fail if it ignores the conditional, doesn't act on the rain result, or emails an address "
    "that is not an attendee. An attendee emailed without a lookup scores partial.",
)
