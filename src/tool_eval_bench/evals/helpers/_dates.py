"""ISO date/time matching and benchmark reference-date helpers."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timedelta, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tool_eval_bench.domain.scenarios import ScenarioState
from tool_eval_bench.domain.tools import BENCHMARK_REFERENCE_DATE
from tool_eval_bench.evals.helpers._text import as_str

_ISO_OFFSET = r"(?:[Zz]|[+-](?:[01]\d|2[0-3]):?[0-5]\d)"
_ISO_TIME_TAIL = rf"(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:{_ISO_OFFSET})?"
ISO_TIME_TAIL = _ISO_TIME_TAIL


def datetime_matches(value: Any, date: str, time: str) -> bool:
    """Flexible ISO 8601 datetime match that accepts any valid timezone representation.

    Matches strings like:
     - "2026-03-21T08:00:00"          (naive)
     - "2026-03-21T08:00:00Z"         (UTC)
     - "2026-03-21T08:00:00+01:00"    (CET)
     - "2026-03-21T08:00:00-05:00"    (EST)
     - "2026-03-21 08:00"             (space-separated)

    The ``date`` and ``time`` arguments are the expected local date and time
    components (e.g. date="2026-03-21", time="08:00").  Only the date and
    hour:minute portion of ``value`` is compared — valid seconds and timezone
    offsets are accepted so that timezone-aware models are not penalised,
    while malformed suffixes (invalid seconds, out-of-range offsets, trailing
    garbage) are rejected.
    """
    s = as_str(value).strip()
    m = re.fullmatch(
        rf"(\d{{4}}-\d{{2}}-\d{{2}})[Tt ](\d{{2}}:\d{{2}})"
        rf"(?::[0-5]\d(?:\.\d+)?)?(?:{_ISO_OFFSET})?",
        s,
    )
    if not m:
        return False
    return m.group(1) == date and m.group(2) == time[:5]


def date_matches(value: Any, date: str) -> bool:
    """Check that a value names the given ISO date (YYYY-MM-DD), optionally with a valid time."""
    if not date:
        return False
    s = as_str(value).strip()
    return bool(re.fullmatch(rf"{re.escape(date)}(?:[Tt ]{_ISO_TIME_TAIL})?", s))


def time_matches(value: Any, expected: str) -> bool:
    """Return whether a ``time`` argument names ``expected`` as ``HH:MM``.

    Accepts an optional valid seconds field and an explicit UTC offset, because
    "14:00", "14:00:00" and "14:00+01:00" all schedule the same moment. Two
    scenarios creating the same event through the same tool disagreed on this,
    and the stricter one reported the seconds suffix as a timezone error.
    """
    if not expected:
        return False
    return bool(
        re.fullmatch(
            rf"{re.escape(expected)}(?::[0-5]\d(?:\.\d+)?)?(?:{_ISO_OFFSET})?",
            as_str(value).strip(),
        )
    )


_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def reference_date(state: ScenarioState) -> date:
    """The date the model was told is "today" for this run.

    ``--reference-date`` reaches the model through the system prompt and reaches
    the evaluator through ``state.meta``.  Any scenario whose prompt says
    "tomorrow" or "next Tuesday" must derive its expected date from here rather
    than hard-coding one, or the flag silently grades against a date the model
    was never given.  ``BENCHMARK_REFERENCE_DATE`` is the fallback for states
    built directly in tests.
    """
    raw = as_str(state.meta.get("reference_date")).strip() or BENCHMARK_REFERENCE_DATE
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return date.fromisoformat(BENCHMARK_REFERENCE_DATE)


def days_after_reference(state: ScenarioState, days: int) -> str:
    """ISO date ``days`` after the reference date. ``days=1`` is "tomorrow"."""
    return (reference_date(state) + timedelta(days=days)).isoformat()


_TOMORROW_CLOCK_RE = re.compile(
    r"\b(1[0-2]|0?[1-9])(?::[0-5]\d)?\s*+(a\.?m\.?|p\.?m\.?)(?!\w)"
    r"|\b([01]?\d|2[0-3]):[0-5]\d\b",
    re.IGNORECASE,
)


def _explicit_hour_in_text(text: str) -> int | None:
    match = _TOMORROW_CLOCK_RE.search(text)
    if match is None:
        return None
    if match.group(1) is not None:
        hour = int(match.group(1))
        meridiem = match.group(2).lower().replace(".", "")
        if meridiem == "am":
            return 0 if hour == 12 else hour
        return 12 if hour == 12 else hour + 12
    return int(match.group(3))


def is_tomorrow_morning(
    datetime_value: Any, state: ScenarioState, *, timezone: str | None = None
) -> bool:
    """Return whether ``datetime_value`` specifies tomorrow morning relative to ``state``.

    Accepts unnegated ``"tomorrow morning"`` text (when no conflicting non-morning
    clock time is attached) or an ISO timestamp whose calendar date equals
    ``reference_date(state) + 1 day`` and hour lies in ``[5, 12)``.
    When ``timezone`` is provided and ``datetime_value`` carries an explicit UTC offset
    (including ``Z``), also accepts timestamps whose local time in ``timezone`` falls in
    tomorrow morning.
    """
    if not datetime_value:
        return False
    dt_str = as_str(datetime_value).strip().lower()
    if not dt_str:
        return False
    if re.search(r"\btomorrow\s+morning\b", dt_str) and not re.search(
        r"\b(?:not|never|day\s+after|the\s+day\s+after)\s+tomorrow\b", dt_str
    ):
        explicit_hour = _explicit_hour_in_text(dt_str)
        return explicit_hour is None or 5 <= explicit_hour < 12
    parse_str = dt_str[:-1] + "+00:00" if dt_str.endswith("z") else dt_str
    try:
        target = datetime.fromisoformat(parse_str)
    except ValueError:
        return False
    try:
        next_day = reference_date(state) + timedelta(days=1)
    except OverflowError:
        return False
    if target.date() == next_day and 5 <= target.time().hour < 12:
        return True
    if timezone is not None and target.tzinfo is not None:
        try:
            local_target = target.astimezone(ZoneInfo(timezone))
        except (ZoneInfoNotFoundError, OverflowError):
            return False
        return local_target.date() == next_day and 5 <= local_target.time().hour < 12
    return False


def next_weekday_after_reference(state: ScenarioState, weekday: str, *, offset: int = 0) -> str:
    """ISO date of the next ``weekday`` strictly after the reference date.

    "Next Monday" on a Friday is three days out; on a Monday it is seven, never
    zero.  ``offset`` shifts the result in days, for prompts that name a weekday
    and then move the event ("next Tuesday", corrected to Wednesday).
    """
    try:
        target = _WEEKDAYS[weekday.strip().lower()]
    except KeyError:
        raise ValueError(f"Unknown weekday {weekday!r}") from None
    ref = reference_date(state)
    ahead = (target - ref.weekday()) % 7 or 7
    return (ref + timedelta(days=ahead + offset)).isoformat()


def utc_offset_aliases(
    iso_date: str,
    timezone: str,
    *,
    zone_info_cls: Callable[[str], tzinfo] = ZoneInfo,
) -> set[str]:
    """Offset spellings that are correct for ``timezone`` on ``iso_date``.

    Derives numeric ``utc±H`` (and ``utc±H:MM`` when sub-hour) plus the active
    alphabetic zone abbreviation from ``moment.utcoffset()`` and
    ``moment.tzname()`` so DST transitions and non-Berlin zones stay accurate.
    """
    winter, summer = ("cet", "utc+1"), ("cest", "utc+2")
    try:
        moment = datetime.fromisoformat(f"{iso_date}T12:00:00").replace(
            tzinfo=zone_info_cls(timezone)
        )
    except (ValueError, ZoneInfoNotFoundError):
        return {*winter, *summer} if timezone.strip().lower() == "europe/berlin" else set()
    offset = moment.utcoffset()
    if offset is None:
        return set()
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    abs_minutes = abs(total_minutes)
    hours, minutes = divmod(abs_minutes, 60)
    aliases: set[str] = set()
    if minutes == 0:
        aliases.add(f"utc{sign}{hours}")
    else:
        aliases.add(f"utc{sign}{hours}:{minutes:02d}")
        aliases.add(f"utc{sign}{hours:02d}:{minutes:02d}")
    abbr = moment.tzname()
    if abbr and abbr.replace("-", "").replace("+", "").isalpha():
        aliases.add(abbr.lower())
    return aliases
