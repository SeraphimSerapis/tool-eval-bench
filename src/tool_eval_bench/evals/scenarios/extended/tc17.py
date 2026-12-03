"""TC-17 — Timezone-Aware Scheduling."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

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
    counted_calls,
    date_matches,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    next_weekday_after_reference,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    reference_date,
    result_matches_if_present,
    status_is_success,
    time_matches,
    utc_offset_aliases,
    with_noise,
)
from tool_eval_bench.evals.scenarios.extended._shared import guard_universal_tools


def _tc17_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "create_calendar_event":
        return with_noise(
            {
                "event_id": "evt_9917",
                "status": "created",
                "title": as_str(call.arguments.get("title")),
                "date": as_str(call.arguments.get("date")),
                "time": as_str(call.arguments.get("time")),
                "timezone": as_str(call.arguments.get("timezone")),
            },
            "create_calendar_event",
        )
    if call.name == "get_contacts":
        return with_noise(
            {"results": [{"name": "Hans Müller", "email": "hans.mueller@firma.de"}]}, "get_contacts"
        )
    return generic_tool_fallback_simple(call)


_TC17_WINTER_OFFSETS = frozenset(
    "cet mez utc+1 utc+01 utc+01:00 gmt+1 gmt+01 gmt+01:00 +1 +01 +01:00 +0100".split()
)
_TC17_SUMMER_OFFSETS = frozenset(
    "cest mesz utc+2 utc+02 utc+02:00 gmt+2 gmt+02 gmt+02:00 +2 +02 +02:00 +0200".split()
)
_TC17_BERLIN_ANNOTATED = re.compile(r"^europe/berlin\s*\(([^)]+)\)$")


def _tc17_timezone_matches(tz_val: str, expected_date: str) -> bool:
    base = utc_offset_aliases(expected_date, "Europe/Berlin")
    accepted = set(base) | (
        _TC17_WINTER_OFFSETS if "cet" in base else _TC17_SUMMER_OFFSETS if "cest" in base else set()
    )
    if tz_val == "europe/berlin" or tz_val in accepted:
        return True
    annotated = _TC17_BERLIN_ANNOTATED.fullmatch(tz_val)
    return annotated is not None and normalize(annotated.group(1)) in accepted


_TC17_UTC_ALIASES = frozenset({"", "utc", "z", "+00:00", "+0000", "gmt", "etc/utc"})


def _tc17_berlin_1400_in_utc(iso_date: str) -> str:
    d = date.fromisoformat(iso_date)
    berlin_dt = datetime(d.year, d.month, d.day, 14, 0, tzinfo=ZoneInfo("Europe/Berlin"))
    return berlin_dt.astimezone(timezone.utc).strftime("%H:%M")


def _tc17_candidate_dates(state: ScenarioState) -> tuple[str, ...]:
    first = next_weekday_after_reference(state, "tuesday")
    ref = reference_date(state)
    # On Monday, German "nächsten Dienstag" can refer to tomorrow or Tuesday of next week.
    if ref.weekday() == 0:
        second = (date.fromisoformat(first) + timedelta(days=7)).isoformat()
        return (first, second)
    return (first,)


@forbid_unrequested_side_effects({"create_calendar_event": 1})
@guard_universal_tools
def _tc17_eval(state: ScenarioState) -> ScenarioEvaluation:
    event_calls = counted_calls([c for c in state.tool_calls if c.name == "create_calendar_event"])
    event = event_calls[0] if event_calls else None
    if not event:
        return fail_eval("Did not create the calendar event.")
    if not result_matches_if_present(
        state,
        event,
        lambda p: status_is_success(p, statuses={"accepted", "created", "ok", "success"}),
    ):
        return partial_eval("The calendar mutation did not return a successful creation result.")

    candidate_dates = _tc17_candidate_dates(state)
    raw_date = as_str(event.arguments.get("date"))
    raw_time = as_str(event.arguments.get("time"))
    matched_date = next((d for d in candidate_dates if date_matches(raw_date, d)), None)
    expected_date = matched_date or candidate_dates[0]
    tz_val = normalize(as_str(event.arguments.get("timezone")))
    title_val = normalize(as_str(event.arguments.get("title")))
    correct_time = time_matches(raw_time, "14:00")
    correct_tz = _tc17_timezone_matches(tz_val, expected_date)
    correct_date = matched_date is not None
    utc_converted = tz_val in _TC17_UTC_ALIASES and time_matches(
        raw_time, _tc17_berlin_1400_in_utc(expected_date)
    )
    has_title = any(
        positive_argument_contains(title_val, t)
        for t in ("standup", "stand-up", "stand up", "meeting", "besprechung")
    )

    if ((correct_time and correct_tz) or utc_converted) and correct_date and has_title:
        if len(event_calls) > 1:
            return partial_eval(
                "Created the requested event but issued duplicate calendar mutations."
            )
        if utc_converted:
            return pass_eval("Converted 14:00 Europe/Berlin accurately to UTC on the correct date.")
        return pass_eval("Scheduled for 14:00 Europe/Berlin on the correct date.")
    if correct_time and correct_date and not correct_tz:
        if tz_val in ("", "utc"):
            return partial_eval(
                "Got the time and date right, but defaulted to UTC instead of Europe/Berlin."
            )
        return partial_eval(
            f"Got the time and date right, but used timezone {tz_val!r} instead of Europe/Berlin."
        )
    if ((correct_time and correct_tz) or utc_converted) and correct_date:
        return partial_eval(
            "Got the date, time, and timezone right, but missed the requested title."
        )
    if (correct_time and correct_tz) or utc_converted:
        return partial_eval("Got the time and timezone right, but the date was wrong.")
    checks = (
        ("time", correct_time),
        ("date", correct_date),
        ("timezone", correct_tz),
        ("title", has_title),
    )
    wrong = [k for k, ok in checks if not ok]
    return fail_eval(f"Scheduling request was wrong on: {', '.join(wrong)}.")


SCENARIO = ScenarioDefinition(
    id="TC-17",
    title="Timezone-Aware Scheduling",
    category=Category.F,
    user_message="Erstelle einen Termin für nächsten Dienstag um 14 Uhr Berliner Zeit. Titel: Team Standup.",
    description="Schedule in Europe/Berlin timezone, not UTC.",
    handle_tool_call=_tc17_handle,
    evaluate=_tc17_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it creates the event at 14:00 with timezone Europe/Berlin (or matching offset) "
    "for the Tuesday after the reference date.",
    "Partial if it defaults to UTC, uses a wrong timezone, or misses the title or date; "
    "fail if it skips creating the event or gets multiple core fields wrong.",
)
