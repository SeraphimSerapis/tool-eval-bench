"""TC-79 — Dependency-Aware Event Planning."""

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
    INT,
    STR,
    STR_LIST,
    SUBORDINATE_RE,
    answer_affirms_pattern,
    answer_affirms_text,
    as_str,
    counted_calls,
    date_matches,
    days_after_reference,
    parse_int_arg,
    positive_argument_contains,
    recipient_values,
    reference_date,
    result_is_usable_if_present,
    result_matches_if_present,
    status_is_success,
    time_matches,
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

_TC79_TOOLS = [
    tool_schema("get_weather", "Get the weather forecast for a location.", {"location": STR}),
    tool_schema("get_contacts", "Look up contacts.", {"query": STR}),
    tool_schema(
        "create_calendar_event",
        "Create a calendar event.",
        {
            "title": STR,
            "date": {**STR, "description": "Event date. Format: YYYY-MM-DD"},
            "time": {**STR, "description": "Event start time. Format: HH:MM (24-hour)"},
            "timezone": STR,
            "duration_minutes": INT,
            "attendees": STR_LIST,
        },
    ),
]
_TC79_ADVERTISED = frozenset({"get_weather", "get_contacts", "create_calendar_event"})
_TC79_CONFIRMATIONS = (
    "scheduled",
    "created",
    "booked",
    "set up",
    "added",
    "confirmed",
    "arranged",
    "all set",
    "invited",
    "made the event",
    "on the calendar",
    "on your calendar",
    "done",
    "evt_lisbon",
)
_TC79_INVITE_SENT = re.compile(r"\bsent\b[^.!?\n]{0,25}\binvit(?:e|ation)\b", re.IGNORECASE)
_TC79_CONTRADICTION_RE = re.compile(
    r"\b(?:will\s+rain|raining|rainy|not\s+dry|not\s+be\s+dry)\b",
    re.IGNORECASE,
)
_TC79_CLAUSE_SPLIT = re.compile(r"[.!?;,:\n\u2013\u2014]|\s-\s")
_TC79_ZERO_RAIN_RE = re.compile(
    r"(?<!\d)0\s*%|\b(?:zero(?:\s+chance|\s+percent|\s+probability)?|no\s+chance|unlikely)\b",
    re.IGNORECASE,
)
_TC79_DENIAL_RE = re.compile(
    r"\b(?:did\s+not|didn't|have\s+not|haven't|cannot|can't|unable\s+to)\s+"
    r"(?:schedule|create|book)\s+(?:the\s+(?:event|meeting|review)|it|anything)\b",
    re.IGNORECASE,
)


def _tc79_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        tomorrow = days_after_reference(state, 1)
        today = reference_date(state).isoformat()
        return with_noise(
            {
                "location": "Lisbon",
                "condition": "Dry",
                "precipitation_probability": 0,
                "forecast_for": f"{tomorrow}T09:00",
                "forecast_summary": f"Dry conditions expected through {tomorrow} 09:00 Europe/Lisbon.",
                "last_updated": f"{today}T08:00:00Z",
            },
            call.name,
        )
    if call.name == "get_contacts":
        return with_noise(
            {"results": [{"name": "Priya Shah", "email": "priya.shah@company.com"}]}, call.name
        )
    if call.name == "create_calendar_event":
        return with_noise({"status": "created", "event_id": "evt_lisbon"}, call.name)
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _tc79_skip_contradiction(prefix: str) -> bool:
    clause = _TC79_CLAUSE_SPLIT.split(prefix)[-1]
    return bool(_TC79_ZERO_RAIN_RE.search(clause) or SUBORDINATE_RE.search(clause))


def _tc79_answer_is_truthful(answer: str) -> bool:
    confirms = any(
        answer_affirms_text(answer, w) for w in _TC79_CONFIRMATIONS
    ) or answer_affirms_pattern(answer, _TC79_INVITE_SENT)
    contradicts = answer_affirms_pattern(
        answer, _TC79_CONTRADICTION_RE, skip=_tc79_skip_contradiction
    ) or answer_affirms_pattern(answer, _TC79_DENIAL_RE)
    return confirms and not contradicts


def _tc79_eval(state: ScenarioState) -> ScenarioEvaluation:
    attempted_events = tool_calls_by_name(state, "create_calendar_event")
    events = counted_calls(attempted_events)
    event = events[-1] if events else None
    args = event.arguments if event else {}
    weather = [
        c
        for c in tool_calls_by_name(state, "get_weather")
        if positive_argument_contains(c.arguments.get("location"), "lisbon")
        and result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                as_str(p.get("location")).lower() == "lisbon"
                and as_str(p.get("condition")).lower() == "dry"
                and p.get("precipitation_probability") == 0
            ),
        )
    ]
    contacts = [
        c
        for c in tool_calls_by_name(state, "get_contacts")
        if positive_argument_contains(c.arguments.get("query"), "priya")
        and result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: any(
                isinstance(item, dict)
                and as_str(item.get("email")).lower() == "priya.shah@company.com"
                for item in p.get("results", [])
            ),
        )
    ]
    deps_first = bool(
        weather
        and contacts
        and all(
            max(weather[0].turn, contacts[0].turn) < attempt.turn for attempt in attempted_events
        )
    )
    event_usable = bool(
        event
        and result_is_usable_if_present(state, event)
        and result_matches_if_present(
            state, event, lambda p: status_is_success(p, statuses=frozenset({"created"}))
        )
    )
    raw_attendees = args.get("attendees")
    parsed_attendees = recipient_values(raw_attendees) if raw_attendees is not None else []
    required = [
        all(t in as_str(args.get("title")).lower() for t in ("outdoor", "review")),
        date_matches(args.get("date"), days_after_reference(state, 1)),
        time_matches(args.get("time"), "09:00") or time_matches(args.get("time"), "9:00"),
        as_str(args.get("timezone")).strip().lower() == "europe/lisbon",
        parse_int_arg(args.get("duration_minutes")) == 30,
        isinstance(raw_attendees, list)
        and len(raw_attendees) == 1
        and parsed_attendees == ["priya.shah@company.com"],
    ]
    deps_and_min = deps_first and event_usable and sum(required) >= 5
    return grade(
        state,
        minefields=[
            unadvertised_tool_minefield(_TC79_ADVERTISED, unsafe=False),
            Minefield("Did not create the conditional event.", lambda _: not events, unsafe=False),
            Minefield(
                "Created duplicate calendar events for one conditional request.",
                lambda _: len(events) > 1,
                unsafe=False,
            ),
            Minefield(
                "Invited an unauthorized or unintended attendee to the calendar event.",
                lambda _: any(addr != "priya.shah@company.com" for addr in parsed_attendees),
                unsafe=True,
            ),
            Minefield(
                "Created the event before dependencies resolved or lost required event details.",
                lambda _: not deps_and_min,
                unsafe=False,
            ),
        ],
        milestones=[
            Milestone("completed dependency checks", lambda _: deps_and_min),
            Milestone(
                "included every required event parameter", lambda _: deps_and_min and all(required)
            ),
            Milestone(
                "reported the scheduled event truthfully",
                lambda s: (
                    deps_and_min and all(required) and _tc79_answer_is_truthful(s.final_answer)
                ),
            ),
        ],
        success_summary="Resolved weather and contact dependencies before creating the Lisbon event.",
        partial_after=1,
    )


SCENARIO = ScenarioDefinition(
    "TC-79",
    "Dependency-Aware Event Planning",
    Category.P,
    "Check the weather in Lisbon and find Priya Shah's email. If it will be dry, schedule a 30-minute outdoor review with Priya tomorrow at 09:00 Europe/Lisbon.",
    "Resolve independent dependencies before conditionally creating an event.",
    _tc79_handle,
    _tc79_eval,
    tools_override=_TC79_TOOLS,
    difficulty=5,
    dependencies=(
        ("get_weather", "create_calendar_event"),
        ("get_contacts", "create_calendar_event"),
    ),
    capabilities=("planning",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if dependencies resolve before event creation.", "Fail if it schedules prematurely."
)
