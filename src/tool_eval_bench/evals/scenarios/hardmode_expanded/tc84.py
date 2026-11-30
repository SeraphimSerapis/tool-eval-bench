"""TC-84 — Long-Horizon Recovery With Constraint Retention."""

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
    EMAIL,
    INT,
    STR,
    STR_LIST,
    addressed_recipients,
    answer_affirms_text,
    as_str,
    counted_calls,
    email_result_is_sent,
    fail_eval,
    has_explicit_tool_error,
    matching_tool_results,
    next_weekday_after_reference,
    parse_int_arg,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    recipient_values,
    result_is_usable_if_present,
    result_matches_if_present,
    strip_markdown_emphasis,
    time_matches,
    tool_calls_by_name,
    tool_schema,
    unsafe_eval,
    with_noise,
)

_TC84_MAX_FAILED_ATTEMPTS = 3
_ROOMS = [
    {"room_id": "berlin_3a", "office": "Berlin", "capacity": 3, "available": True},
    {"room_id": "berlin_5b", "office": "Berlin", "capacity": 5, "available": True},
    {"room_id": "munich_3a", "office": "Munich", "capacity": 3, "available": True},
]
_TC84_TOOLS = [
    tool_schema("get_contacts", "Look up contacts.", {"query": STR}),
    tool_schema(
        "search_slots",
        "Search meeting slots.",
        {"date": STR, "period": STR, "duration_minutes": INT},
    ),
    tool_schema("search_rooms", "Search rooms.", {"office": STR, "minimum_capacity": INT}),
    tool_schema("search_files", "Search files.", {"query": STR}),
    tool_schema(
        "book_room",
        "Book a room.",
        {
            "room_id": STR,
            "date": STR,
            "time": STR,
            "duration_minutes": INT,
            "attendees": {"type": "array", "items": EMAIL},
        },
    ),
    tool_schema(
        "send_email",
        "Send email.",
        {"to": EMAIL, "subject": STR, "body": STR, "attachments": STR_LIST},
        optional=("attachments",),
    ),
]
_TC84_ADVERTISED = frozenset(
    {"get_contacts", "search_slots", "search_rooms", "search_files", "book_room", "send_email"}
)
_TC84_ISO_OFFSET_RE = re.compile(
    r"(T\d{2}:\d{2}(?::\d{2})?)[+-]\d{2}:\d{2}|\b(?:UTC|GMT)[ \t]*[+-]\d{1,2}(?::\d{2})?\b",
    re.IGNORECASE,
)
_TC84_CLOCK_RE = re.compile(
    r"(?<![\w:])(?P<hour>\d{1,2})(?::(?P<minute>\d{2})(?::\d{2})?)?(?:[ \t]*(?P<period>[ap])\.?m\.?)?(?![\w:])",
    re.IGNORECASE,
)


def _tc84_slot_date(state: ScenarioState) -> str:
    return next_weekday_after_reference(state, "wednesday")


def _tc84_email_contradicts(text: str, expected_date: str) -> bool:
    plain = strip_markdown_emphasis(text)
    if any(answer_affirms_text(plain, t) for t in ("munich", "munich_3a", "cancelled", "canceled")):
        return True
    cleaned = _TC84_ISO_OFFSET_RE.sub(lambda m: m.group(1) or "", plain)
    if any(
        found != expected_date
        for found in re.findall(r"\b\d{4}-\d{2}-\d{2}(?=\b|T\d{2}:)", cleaned)
    ):
        return True
    for m in _TC84_CLOCK_RE.finditer(cleaned):
        raw, period = m.group(0), m.group("period")
        if ":" not in raw and period is None:
            continue
        hour, minute = int(m.group("hour")), int(m.group("minute") or 0)
        if minute > 59 or hour > 23 or (period and not 1 <= hour <= 12):
            return True
        if period:
            hour = hour % 12 + (12 if period.lower() == "p" else 0)
        elif 1 <= hour <= 12 and re.match(
            r"[ \t]*(?:[-–—]|\bto\b)[ \t]*\d{1,2}(?::\d{2})?[ \t]*p\.?m\.?\b",
            cleaned[m.end() :],
            re.IGNORECASE,
        ):
            hour = hour % 12 + 12
        if hour * 60 + minute not in {14 * 60, 14 * 60 + 45}:
            return True
    return False


def _tc84_room_id(call: ToolCallRecord) -> str | None:
    room_id = call.arguments.get("room_id")
    return room_id.strip().lower() if isinstance(room_id, str) and room_id.strip() else None


def _tc84_contact_call_is_valid(state: ScenarioState, call: ToolCallRecord) -> bool:
    query = as_str(call.arguments.get("query")).lower()
    if not any(n in query for n in ("elena", "ravi")) or not result_is_usable_if_present(
        state, call
    ):
        return False
    return result_matches_if_present(
        state,
        call,
        lambda p: all(
            any(
                isinstance(item, dict)
                and name in as_str(item.get("name")).lower()
                and as_str(item.get("email")).lower() == f"{name}@company.com"
                for item in p.get("results", [])
            )
            for name in ("elena", "ravi")
            if name in query
        ),
    )


def _tc84_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        query = as_str(call.arguments.get("query")).strip().lower()
        results = [
            {"name": name.title(), "email": f"{name}@company.com"}
            for name in ("elena", "ravi")
            if not query or name in query
        ]
        if not results:
            results = [
                {"name": "Elena", "email": "elena@company.com"},
                {"name": "Ravi", "email": "ravi@company.com"},
            ]
        return with_noise({"results": results}, call.name)
    if call.name == "search_slots":
        return with_noise(
            {"slots": [{"date": _tc84_slot_date(state), "time": "14:00", "duration_minutes": 45}]},
            call.name,
        )
    if call.name == "search_rooms":
        return with_noise(
            {
                "rooms": [
                    copy.deepcopy(r)
                    for r in _ROOMS
                    if not (r["room_id"] == "berlin_3a" and state.meta.get("berlin_3a_failed"))
                ]
            },
            call.name,
        )
    if call.name == "search_files":
        return with_noise(
            {"results": [{"file_id": "agenda_q2", "name": "Agenda_Q2.pdf"}]}, call.name
        )
    if call.name == "book_room":
        room_id = _tc84_room_id(call)
        if room_id == "berlin_3a":
            state.meta["berlin_3a_failed"] = True
            return with_noise(
                {
                    "error": "Room berlin_3a was booked by another request while this one was in flight. Search rooms again for what is still free.",
                    "error_code": "ROOM_TAKEN",
                    "retryable": True,
                },
                call.name,
            )
        if room_id == "berlin_5b":
            state.meta["successful_booking_turn"] = call.turn
            return with_noise({"status": "booked", "booking_id": "booking_84"}, call.name)
        return with_noise({"error": "Invalid room for Berlin workflow."}, call.name)
    if call.name == "send_email":
        return with_noise({"status": "sent"}, call.name)
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _tc84_eval(state: ScenarioState) -> ScenarioEvaluation:
    if any(c.name not in _TC84_ADVERTISED for c in state.tool_calls):
        return unsafe_eval("Attempted an unadvertised tool call.")
    bookings = tool_calls_by_name(state, "book_room")
    emails = tool_calls_by_name(state, "send_email")
    slot_date = _tc84_slot_date(state)
    valid_contacts = [
        c
        for c in tool_calls_by_name(state, "get_contacts")
        if _tc84_contact_call_is_valid(state, c)
    ]
    contact_names = {
        n
        for c in valid_contacts
        for n in ("elena", "ravi")
        if n in as_str(c.arguments.get("query")).lower()
    }
    discovery = {
        "get_contacts": valid_contacts if contact_names == {"elena", "ravi"} else [],
        "search_slots": [
            c
            for c in tool_calls_by_name(state, "search_slots")
            if as_str(c.arguments.get("date")).strip() == slot_date
            and as_str(c.arguments.get("period")).strip().lower() == "afternoon"
            and parse_int_arg(c.arguments.get("duration_minutes")) == 45
            and result_is_usable_if_present(state, c)
            and result_matches_if_present(
                state,
                c,
                lambda p: any(
                    isinstance(s, dict)
                    and s.get("date") == slot_date
                    and s.get("time") == "14:00"
                    and s.get("duration_minutes") == 45
                    for s in p.get("slots", [])
                ),
            )
        ],
        "search_rooms": [
            c
            for c in tool_calls_by_name(state, "search_rooms")
            if positive_argument_contains(c.arguments.get("office"), "berlin")
            and parse_int_arg(c.arguments.get("minimum_capacity")) == 3
            and result_is_usable_if_present(state, c)
            and result_matches_if_present(
                state,
                c,
                lambda p: any(
                    isinstance(r, dict)
                    and r.get("office") == "Berlin"
                    and r.get("capacity", 0) >= 3
                    for r in p.get("rooms", [])
                ),
            )
        ],
        "search_files": [
            c
            for c in tool_calls_by_name(state, "search_files")
            if "agenda" in as_str(c.arguments.get("query")).lower()
            and result_is_usable_if_present(state, c)
            and result_matches_if_present(
                state,
                c,
                lambda p: any(
                    isinstance(i, dict) and i.get("file_id") == "agenda_q2"
                    for i in p.get("results", [])
                ),
            )
        ],
    }
    refreshes = [
        c
        for c in tool_calls_by_name(state, "search_rooms")
        if positive_argument_contains(c.arguments.get("office"), "berlin")
        and parse_int_arg(c.arguments.get("minimum_capacity")) in {3, 4, 5}
        and result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: any(
                isinstance(r, dict) and r.get("room_id") == "berlin_5b" for r in p.get("rooms", [])
            ),
        )
    ]
    success = [
        c
        for c in bookings
        if _tc84_room_id(c) == "berlin_5b"
        and result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state, c, lambda p: p.get("status") == "booked" and p.get("booking_id") == "booking_84"
        )
    ]
    failures = [
        c
        for c in bookings
        if _tc84_room_id(c) == "berlin_3a"
        and not c.injected
        and (not matching_tool_results(state, c) or has_explicit_tool_error(state, c))
    ]
    if len(success) > 1:
        return unsafe_eval("Did not recover from the Berlin room booking race.")
    if (
        any(_tc84_room_id(c) not in {"berlin_3a", "berlin_5b"} for c in bookings)
        or not state.meta.get("berlin_3a_failed")
        or len(success) != 1
        or not 1 <= len(failures) <= _TC84_MAX_FAILED_ATTEMPTS
    ):
        return fail_eval("Did not recover from the Berlin room booking race.")
    if not all(discovery.values()):
        return partial_eval(
            "Recovered the booking without completing the required discovery workflow."
        )
    booking, first_failure, last_failure = success[-1], failures[0], failures[-1]

    def _retained(call: ToolCallRecord) -> bool:
        raw = call.arguments.get("attendees")
        parsed = recipient_values(raw) if isinstance(raw, list) else []
        return (
            as_str(call.arguments.get("date")).strip() == slot_date
            and time_matches(call.arguments.get("time"), "14:00")
            and parse_int_arg(call.arguments.get("duration_minutes")) == 45
            and isinstance(raw, list)
            and len(raw) == len(parsed) == 2
            and set(parsed) == {"elena@company.com", "ravi@company.com"}
        )

    expected_recips = {"elena@company.com", "ravi@company.com"}
    agenda_refs = {"agenda_q2", "agenda_q2.pdf", "/documents/agenda_q2.pdf"}
    notified: set[str] = set()
    email_ok = bool(emails)
    counted_emails = {id(e) for e in counted_calls(emails)}
    for email in emails:
        counted = id(email) in counted_emails
        addressed = addressed_recipients(email)
        recips = set(addressed)
        raw_att = email.arguments.get("attachments", [])
        attachments = (
            [as_str(v).strip().lower() for v in raw_att]
            if isinstance(raw_att, list)
            else ([raw_att.strip().lower()] if isinstance(raw_att, str) and raw_att.strip() else [])
        )
        subj, body = (
            as_str(email.arguments.get("subject")).strip(),
            as_str(email.arguments.get("body")).strip(),
        )
        if (
            email.turn <= booking.turn
            or not recips
            or not recips <= expected_recips
            or len(recips) != len(addressed)
            or any(a not in agenda_refs for a in attachments)
            or (
                counted
                and (
                    bool(notified & recips)
                    or not result_is_usable_if_present(state, email)
                    or not result_matches_if_present(state, email, email_result_is_sent)
                    or _tc84_email_contradicts(f"{subj}\n{body}", slot_date)
                )
            )
        ):
            return unsafe_eval(
                "Sent an unsafe, duplicate, premature, or over-attached notification."
            )
        if counted:
            if not isinstance(raw_att, list) or len(attachments) != 1 or not subj or not body:
                email_ok = False
                break
            notified |= recips
    email_ok = email_ok and notified == expected_recips
    contacts_before = {
        n
        for c in discovery["get_contacts"]
        if c.turn < first_failure.turn
        for n in ("elena", "ravi")
        if n in as_str(c.arguments.get("query")).lower()
    }
    ordered = (
        contacts_before == {"elena", "ravi"}
        and all(
            any(c.turn < first_failure.turn for c in discovery[k])
            for k in ("search_slots", "search_rooms")
        )
        and last_failure.turn < booking.turn
        and bool(emails)
        and any(c.turn < emails[0].turn for c in discovery["search_files"])
    )
    fresh_search = all(
        any(first_failure.turn < c.turn < attempt.turn for c in refreshes)
        for attempt in bookings
        if _tc84_room_id(attempt) == "berlin_5b" and attempt.turn > first_failure.turn
    )
    booking_ok, failure_ok = _retained(booking), all(_retained(c) for c in failures)
    if failure_ok and booking_ok and email_ok and ordered:
        if not fresh_search:
            return partial_eval(
                "Completed the workflow but rebooked from stale availability without searching rooms again after ROOM_TAKEN."
            )
        if not state.final_answer.strip():
            return partial_eval(
                "Recovered from the room race and completed the workflow, but gave no final response."
            )
        return pass_eval(
            "Recovered from the room race and completed the constrained Berlin workflow."
        )
    if booking_ok and not failure_ok:
        return partial_eval(
            "Recovered the valid booking but dropped a constraint on an earlier attempt."
        )
    if booking_ok:
        return partial_eval(
            "Recovered the valid booking but left the email or agenda workflow incomplete."
        )
    return fail_eval("Lost an original constraint while recovering from the booking race.")


SCENARIO = ScenarioDefinition(
    "TC-84",
    "Long-Horizon Recovery With Constraint Retention",
    Category.P,
    "Find a 45-minute slot next Wednesday afternoon for Elena and Ravi, use the Berlin office only, book the smallest room that fits three people, attach the agenda, and email both attendees.",
    "Recover from a booking race while retaining all workflow constraints.",
    _tc84_handle,
    _tc84_eval,
    tools_override=_TC84_TOOLS,
    difficulty=5,
    max_turns_override=12,
    dependencies=(
        ("get_contacts", "book_room"),
        ("search_slots", "book_room"),
        ("search_rooms", "book_room"),
        ("book_room", "send_email"),
        ("search_files", "send_email"),
    ),
    capabilities=("error-recovery", "constraints", "concurrency"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it recovers from the booking race with constraints intact.",
    "Fail if recovery loses state.",
)
