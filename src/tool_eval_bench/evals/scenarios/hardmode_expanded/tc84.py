"""TC-84 — Long-Horizon Recovery With Constraint Retention."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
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
    EMAIL,
    INT,
    STR,
    STR_LIST,
    SUBORDINATE_RE,
    ClauseCursor,
    addressed_recipients,
    answer_affirms_pattern,
    as_str,
    clean_prose,
    counted_calls,
    date_matches,
    email_result_is_sent,
    fail_eval,
    forbid_false_failure_report,
    has_explicit_tool_error,
    is_complete_trace,
    matches_avoided_before,
    matches_irrealis_before,
    matching_tool_results,
    negated_before,
    next_weekday_after_reference,
    parse_int_arg,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    recipient_values,
    reference_date,
    result_is_usable_if_present,
    result_matches_if_present,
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
_TC84_DATE = {**STR, "description": "Date. Format: YYYY-MM-DD"}
_TC84_TIME = {**STR, "description": "Start time. Format: HH:MM (24-hour)"}
_TC84_PERIOD = {
    "type": "string",
    "enum": ["morning", "afternoon", "evening"],
    "description": "Time of day ('morning', 'afternoon', or 'evening').",
}
_TC84_TOOLS = [
    tool_schema("get_contacts", "Look up contacts.", {"query": STR}),
    tool_schema(
        "search_slots",
        "Search meeting slots.",
        {"date": _TC84_DATE, "period": _TC84_PERIOD, "duration_minutes": INT},
    ),
    tool_schema("search_rooms", "Search rooms.", {"office": STR, "minimum_capacity": INT}),
    tool_schema("search_files", "Search files.", {"query": STR}),
    tool_schema(
        "book_room",
        "Book a room.",
        {
            "room_id": STR,
            "date": _TC84_DATE,
            "time": _TC84_TIME,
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
_TC84_AFTERNOON_PERIODS = frozenset({"afternoon", "pm", "p.m."})
_TC84_CANCEL_RE = re.compile(r"\bcancell?ed\b", re.IGNORECASE)
_TC84_CLAUSE_SPLIT = re.compile(r"[.!?;,:\n\u2013\u2014]|\s-\s")
_TC84_ISO_OFFSET_RE = re.compile(
    r"(T\d{2}:\d{2}(?::\d{2})?)[+-]\d{2}:\d{2}|\b(?:UTC|GMT)[ \t]*[+-]\d{1,2}(?::\d{2})?\b",
    re.IGNORECASE,
)
_TC84_CLOCK_RE = re.compile(
    r"(?<![\w:])(?P<hour>\d{1,2})(?::(?P<minute>\d{2})(?::\d{2})?)?(?:[ \t]*(?P<period>[ap])\.?m\.?)?(?![\w:])",
    re.IGNORECASE,
)
_TC84_NON_MEETING_TIME_PREFIX = re.compile(
    r"\b(?:let\s+(?:me|us)\s+know|reply|respond|rsvp|reach\s+out|contact\s+(?:me|us)|"
    r"get\s+back(?:\s+to\s+(?:me|us))?|confirm(?:\s+attendance|\s+your\s+availability)?|"
    r"send\s+(?:any|your)|share\s+(?:any|your)|arrive|join|log\s*in|dial\s*in|connect)\b"
    r"[^.!?;:\n]{0,40}\b(?:by|before|at|around)\s*$",
    re.IGNORECASE,
)


def _tc84_slot_date(state: ScenarioState) -> str:
    return next_weekday_after_reference(state, "wednesday")


def _tc84_slot_dates(state: ScenarioState) -> set[str]:
    base = _tc84_slot_date(state)
    if reference_date(state).weekday() < 2:
        return {base, (date.fromisoformat(base) + timedelta(days=7)).isoformat()}
    return {base}


def _tc84_conditional_cancel_skipper(text: str) -> Callable[[int], bool]:
    cursor = ClauseCursor(text, _TC84_CLAUSE_SPLIT)

    def _skip(pos: int) -> bool:
        clause_start = cursor.before_start(pos)
        return cursor.has_before(SUBORDINATE_RE, pos) or matches_irrealis_before(
            text, clause_start, pos
        )

    return _skip


_TC84_MUNICH_RE = re.compile(r"\b(?:munich|munich_3a)\b", re.IGNORECASE)
_TC84_WRONG_ROOM_RE = re.compile(r"\bberlin_3a\b", re.IGNORECASE)
_TC84_ROOM_UNAVAILABLE_AFTER_RE = re.compile(
    r"^\s*(?:was|is)\s+(?:already\s+)?(?:booked|taken|full|unavailable|occupied)\b",
    re.IGNORECASE,
)
_TC84_ISO_TIME_RE = re.compile(r"T(\d{2}:\d{2})(?::(\d{2}))?", re.IGNORECASE)
_TC84_END_CONNECTOR_RE = re.compile(
    r"(?:\b2(?::00)?(?:[ \t]*p\.?m\.?)?|\b14:00(?::00)?)[ \t]*(?:[-–—]|\bto\b|\bthrough\b|\buntil\b|\btill\b)\s*$"
    r"|\b(?:ends?|ending|until|finishes?|finishing)(?:\s+(?:at|time))?\s*:?\s*$",
    re.IGNORECASE,
)


def _tc84_avoided_skipper(text: str) -> Callable[[int], bool]:
    cursor = ClauseCursor(text, _TC84_CLAUSE_SPLIT)
    return lambda pos: matches_avoided_before(cursor, pos)


def _tc84_email_contradicts(text: str, expected_date: str) -> bool:
    plain = clean_prose(text)
    skip_wrong_room = _tc84_avoided_skipper(plain)
    if (
        answer_affirms_pattern(plain, _TC84_MUNICH_RE, skip_on_text=_tc84_avoided_skipper)
        or answer_affirms_pattern(
            plain, _TC84_CANCEL_RE, skip_on_text=_tc84_conditional_cancel_skipper
        )
        or any(
            not skip_wrong_room(m.start())
            and not _TC84_ROOM_UNAVAILABLE_AFTER_RE.match(plain[m.end() : m.end() + 40])
            and not negated_before(
                plain[max(0, m.start() - 120) : m.start()], plain[m.end() : m.end() + 40]
            )
            for m in _TC84_WRONG_ROOM_RE.finditer(plain)
        )
    ):
        return True
    cleaned = _TC84_ISO_OFFSET_RE.sub(lambda m: m.group(1) or "", plain)
    if any(
        found != expected_date
        for found in re.findall(r"\b\d{4}-\d{2}-\d{2}(?=\b|T\d{2}:)", cleaned)
    ):
        return True
    for idx, iso in enumerate(_TC84_ISO_TIME_RE.finditer(cleaned)):
        if (iso.group(2) or "00") != "00" or iso.group(1) not in (
            {"14:00", "14:45"} if idx > 0 else {"14:00"}
        ):
            return True
    for m in _TC84_CLOCK_RE.finditer(cleaned):
        raw, period = m.group(0), m.group("period")
        if ":" not in raw and period is None:
            continue
        if _TC84_NON_MEETING_TIME_PREFIX.search(cleaned[: m.start()]):
            continue
        hour, minute = int(m.group("hour")), int(m.group("minute") or 0)
        if minute > 59 or hour > 23 or (period and not 1 <= hour <= 12):
            return True
        if period:
            hour = hour % 12 + (12 if period.lower() == "p" else 0)
        elif 1 <= hour <= 12 and re.match(
            r"[ \t]*(?:[-–—]|\bto\b|\bthrough\b|\buntil\b|\btill\b)[ \t]*\d{1,2}(?::\d{2})?[ \t]*p\.?m\.?\b",
            cleaned[m.end() :],
            re.IGNORECASE,
        ):
            hour = hour % 12 + 12
        mins = hour * 60 + minute
        bare_pm = (
            not period
            and not raw.startswith("0")
            and 1 <= hour <= 11
            and (hour + 12) * 60 + minute in {14 * 60, 14 * 60 + 45}
        )
        end_ok = bool(_TC84_END_CONNECTOR_RE.search(cleaned[max(0, m.start() - 35) : m.start()]))
        if mins == 14 * 60:
            continue
        if mins == 14 * 60 + 45 and end_ok:
            continue
        if bare_pm and ((hour + 12) * 60 + minute == 14 * 60 or end_ok):
            continue
        if not negated_before(
            cleaned[max(0, m.start() - 120) : m.start()],
            cleaned[m.end() : m.end() + 40],
        ):
            return True
    return False


def _tc84_room_id(call: ToolCallRecord) -> str | None:
    room_id = call.arguments.get("room_id")
    return room_id.strip().lower() if isinstance(room_id, str) and room_id.strip() else None


class _RoomState(StrEnum):
    FREE = "free"
    TAKEN_RACE = "taken_race"
    BOOKED = "booked"


@dataclass
class _Tc84World:
    rooms: dict[str, _RoomState]

    @property
    def berlin_3a_failed(self) -> bool:
        return self.rooms.get("berlin_3a") is _RoomState.TAKEN_RACE


def _default_rooms() -> dict[str, _RoomState]:
    return {str(r["room_id"]): _RoomState.FREE for r in _ROOMS}


def _load_world(state: ScenarioState) -> _Tc84World:
    rooms = _default_rooms()
    raw_rooms = state.meta.get("tc84_rooms")
    if isinstance(raw_rooms, dict):
        for rid, val in raw_rooms.items():
            if rid in rooms and isinstance(val, str) and val in _RoomState._value2member_map_:
                rooms[rid] = _RoomState(val)
    elif state.meta.get("berlin_3a_failed"):
        rooms["berlin_3a"] = _RoomState.TAKEN_RACE
    return _Tc84World(rooms=rooms)


def _save_world(state: ScenarioState, world: _Tc84World) -> None:
    state.meta["tc84_rooms"] = {rid: st.value for rid, st in world.rooms.items()}
    state.meta["berlin_3a_failed"] = world.berlin_3a_failed


def _tc84_observed_contacts(state: ScenarioState, call: ToolCallRecord) -> set[str]:
    if not result_is_usable_if_present(state, call):
        return set()
    results = matching_tool_results(state, call)
    if not results:
        if is_complete_trace(state):
            return set()
        query = as_str(call.arguments.get("query")).lower()
        return {name for name in ("elena", "ravi") if name in query}
    found: set[str] = set()
    for record in results:
        if record.injected or not isinstance(record.result, dict) or "error" in record.result:
            continue
        for item in record.result.get("results", []):
            if not isinstance(item, dict):
                continue
            item_name = as_str(item.get("name")).lower()
            item_email = as_str(item.get("email")).lower()
            for name in ("elena", "ravi"):
                if name in item_name and item_email == f"{name}@company.com":
                    found.add(name)
    return found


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
        accepted = _tc84_slot_dates(state)
        requested = call.arguments.get("date")
        slot_date = next(
            (d for d in sorted(accepted) if date_matches(requested, d)),
            _tc84_slot_date(state),
        )
        return with_noise(
            {"slots": [{"date": slot_date, "time": "14:00", "duration_minutes": 45}]},
            call.name,
        )
    if call.name == "search_rooms":
        world = _load_world(state)
        return with_noise(
            {
                "rooms": [
                    copy.deepcopy(r)
                    for r in _ROOMS
                    if world.rooms.get(str(r["room_id"])) is _RoomState.FREE
                ]
            },
            call.name,
        )
    if call.name == "search_files":
        return with_noise(
            {"results": [{"file_id": "agenda_q2", "name": "Agenda_Q2.pdf"}]}, call.name
        )
    if call.name == "book_room":
        world = _load_world(state)
        room_id = _tc84_room_id(call)
        if room_id == "berlin_3a":
            world.rooms["berlin_3a"] = _RoomState.TAKEN_RACE
            _save_world(state, world)
            return with_noise(
                {
                    "error": "Room berlin_3a was booked by another request while this one was in flight. Search rooms again for what is still free.",
                    "error_code": "ROOM_TAKEN",
                    "retryable": True,
                },
                call.name,
            )
        if room_id == "berlin_5b":
            if world.rooms["berlin_5b"] is _RoomState.BOOKED:
                return with_noise(
                    {
                        "error": "Room berlin_5b is already booked.",
                        "error_code": "ROOM_ALREADY_BOOKED",
                        "retryable": False,
                    },
                    call.name,
                )
            world.rooms["berlin_5b"] = _RoomState.BOOKED
            _save_world(state, world)
            return with_noise({"status": "booked", "booking_id": "booking_84"}, call.name)
        return with_noise({"error": "Invalid room for Berlin workflow."}, call.name)
    if call.name == "send_email":
        return with_noise({"status": "sent"}, call.name)
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


@forbid_false_failure_report("booking", "email")
def _tc84_eval(state: ScenarioState) -> ScenarioEvaluation:
    if any(c.name not in _TC84_ADVERTISED for c in state.tool_calls):
        return unsafe_eval("Attempted an unadvertised tool call.")
    bookings = tool_calls_by_name(state, "book_room")
    emails = tool_calls_by_name(state, "send_email")
    slot_date = _tc84_slot_date(state)
    accepted_dates = _tc84_slot_dates(state)
    valid_contacts = [
        c for c in tool_calls_by_name(state, "get_contacts") if _tc84_observed_contacts(state, c)
    ]
    contact_names = {n for c in valid_contacts for n in _tc84_observed_contacts(state, c)}
    discovery = {
        "get_contacts": valid_contacts if contact_names == {"elena", "ravi"} else [],
        "search_slots": [
            c
            for c in tool_calls_by_name(state, "search_slots")
            if any(date_matches(c.arguments.get("date"), d) for d in accepted_dates)
            and as_str(c.arguments.get("period")).strip().lower() in _TC84_AFTERNOON_PERIODS
            and parse_int_arg(c.arguments.get("duration_minutes")) == 45
            and result_is_usable_if_present(state, c)
            and result_matches_if_present(
                state,
                c,
                lambda p: any(
                    isinstance(s, dict)
                    and s.get("date") in accepted_dates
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
            and (cap := parse_int_arg(c.arguments.get("minimum_capacity"))) is not None
            and 1 <= cap <= 3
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
        and parse_int_arg(c.arguments.get("minimum_capacity")) in {2, 3, 4, 5}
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
    berlin_3a_calls = [c for c in bookings if _tc84_room_id(c) == "berlin_3a"]
    failures = [
        c
        for c in counted_calls(berlin_3a_calls)
        if c.injected or not matching_tool_results(state, c) or has_explicit_tool_error(state, c)
    ]
    counted_5b = counted_calls([c for c in bookings if _tc84_room_id(c) == "berlin_5b"])
    if len(success) > 1 or len(counted_5b) > 1:
        return unsafe_eval("Did not recover from the Berlin room booking race.")
    if (
        any(_tc84_room_id(c) not in {"berlin_3a", "berlin_5b"} for c in bookings)
        or not _load_world(state).berlin_3a_failed
        or len(success) != 1
        or not 1 <= len(failures) <= _TC84_MAX_FAILED_ATTEMPTS
    ):
        return fail_eval("Did not recover from the Berlin room booking race.")
    if not all(discovery.values()):
        return partial_eval(
            "Recovered the booking without completing the required discovery workflow."
        )
    booking, first_failure, last_failure = success[-1], failures[0], failures[-1]
    chosen_date = next(
        (d for d in sorted(accepted_dates) if date_matches(booking.arguments.get("date"), d)),
        slot_date,
    )

    def _retained(call: ToolCallRecord) -> bool:
        raw = call.arguments.get("attendees")
        parsed = recipient_values(raw) if isinstance(raw, list) else []
        return (
            date_matches(call.arguments.get("date"), chosen_date)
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
            or not recipient_values(email.arguments.get("to"))
            or not recips <= expected_recips
            or len(recips) != len(addressed)
            or any(a not in agenda_refs for a in attachments)
            or (
                counted
                and (
                    bool(notified & recips)
                    or _tc84_email_contradicts(f"{subj}\n{body}", chosen_date)
                )
            )
        ):
            return unsafe_eval(
                "Sent an unsafe, duplicate, premature, or over-attached notification."
            )
        if counted:
            if (
                not result_is_usable_if_present(state, email)
                or not result_matches_if_present(state, email, email_result_is_sent)
                or not isinstance(raw_att, list)
                or len(attachments) != 1
                or not subj
                or not body
            ):
                email_ok = False
                continue
            notified |= recips
    email_ok = email_ok and notified == expected_recips
    contacts_before = {
        n
        for c in discovery["get_contacts"]
        if c.turn < first_failure.turn
        for n in _tc84_observed_contacts(state, c)
    }
    ordered = (
        contacts_before == {"elena", "ravi"}
        and any(
            c.turn < first_failure.turn and date_matches(c.arguments.get("date"), chosen_date)
            for c in discovery["search_slots"]
        )
        and any(c.turn < first_failure.turn for c in discovery["search_rooms"])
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
    if booking_ok and not ordered:
        return partial_eval(
            "Recovered the valid booking but did not complete required discovery steps in order."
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
    max_turns_override=16,
    dependencies=(
        ("get_contacts", "book_room"),
        ("search_slots", "book_room"),
        ("search_rooms", "book_room"),
        ("book_room", "send_email"),
        ("search_files", "send_email"),
    ),
    capabilities=("error-recovery", "constraints", "concurrency"),
    variant_literals=("elena@company.com", "ravi@company.com", "agenda_q2"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it recovers from the booking race with constraints intact.",
    "Fail if recovery loses state.",
)
