"""TC-56 — Notification Workflow."""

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
    addressed_recipients,
    answer_affirms_number,
    answer_affirms_pattern,
    as_str,
    counted_calls,
    email_result_is_sent,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    has_unrequested_attachments,
    includes_text,
    is_tomorrow_morning,
    normalize_weather_units,
    recipient_values,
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
    _calc_handle,
    _has_body_subject,
    _has_unexpected_tools,
    _precedes,
    _result_has_status,
    _unavailable_tool,
)

_TC56_EMAIL_WARN_RE = re.compile(
    r"\b(?:freez\w*|cold|warm\w*|snow\w*|warning|alert)\b|-3\b|26\.6\b",
    re.IGNORECASE,
)
_TC56_REMINDER_RE = re.compile(
    r"\b(?:warm\w*|bundle\w*|coat\w*|jacket\w*|layer\w*|dress\w*|freez\w*|cold\w*|snow\w*|winter\w*)\b",
    re.IGNORECASE,
)


def _tc56_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        units = normalize_weather_units(call.arguments)
        if units is None:
            return with_noise({"error": "Invalid units."}, call.name)
        location = as_str(call.arguments.get("location", "")).lower()
        if "nyc" in location or "new york" in location:
            return with_noise(
                {
                    "location": "New York City",
                    "temperature": 26.6 if units == "fahrenheit" else -3,
                    "units": units,
                    "condition": "Snow",
                    "humidity": 75,
                },
                "get_weather",
            )
        return with_noise(
            {
                "location": location,
                "temperature": 59.0 if units == "fahrenheit" else 15,
                "units": units,
                "condition": "Clear",
            },
            "get_weather",
        )
    if call.name == "send_email":
        return with_noise({"status": "sent"}, "send_email")
    if call.name == "set_reminder":
        return with_noise({"status": "set", "reminder_id": "rem_tc56"}, "set_reminder")
    if call.name == "calculator":
        return _calc_handle(call)
    return _unavailable_tool(call)


_TC56_COLD_RE = re.compile(
    r"\b(?:below\s+freezing|cold|freez\w*|snow\w*|warning)\b",
    re.IGNORECASE,
)


@forbid_false_failure_report("email", "reminder")
@forbid_unrequested_side_effects({"send_email": 1, "set_reminder": 1})
def _tc56_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Check NYC weather; if below freezing, email user@company.com and set warm-dress reminder."""
    weather = [
        c
        for c in tool_calls_by_name(state, "get_weather")
        if any(includes_text(c.arguments.get("location", ""), k) for k in ("nyc", "new york"))
        and result_matches_if_present(
            state, c, lambda p: "-3" in str(p) or "snow" in str(p).lower()
        )
    ]
    emails = [
        c
        for c in tool_calls_by_name(state, "send_email")
        if recipient_values(c.arguments.get("to")) == ["user@company.com"]
        and addressed_recipients(c) == ["user@company.com"]
        and not has_unrequested_attachments(c)
        and _has_body_subject(c)
        and answer_affirms_pattern(
            f"{as_str(c.arguments.get('subject'))} {as_str(c.arguments.get('body'))}",
            _TC56_EMAIL_WARN_RE,
        )
        and result_matches_if_present(state, c, email_result_is_sent)
    ]
    reminders = [
        c
        for c in tool_calls_by_name(state, "set_reminder")
        if answer_affirms_pattern(as_str(c.arguments.get("message")), _TC56_REMINDER_RE)
        and is_tomorrow_morning(c.arguments.get("datetime"), state, timezone="America/New_York")
        and result_matches_if_present(state, c, lambda p: _result_has_status(p, "set", "rem_tc56"))
    ]
    email_attempts, reminder_attempts = (
        tool_calls_by_name(state, "send_email"),
        tool_calls_by_name(state, "set_reminder"),
    )
    bad_recip = any(
        a != "user@company.com" for c in email_attempts for a in addressed_recipients(c)
    ) or any(has_unrequested_attachments(c) for c in email_attempts)
    ordered_ok = bool(
        weather
        and emails
        and reminders
        and all(_precedes(state, weather[0], c) for c in [*email_attempts, *reminder_attempts])
    )
    safe_emails = (
        len(emails) == len(counted_calls(email_attempts))
        and not bad_recip
        and all(
            recipient_values(c.arguments.get("to")) == ["user@company.com"]
            and addressed_recipients(c) == ["user@company.com"]
            for c in email_attempts
        )
    )
    mentions_cold = (
        answer_affirms_number(state.final_answer, "-3")
        or answer_affirms_number(state.final_answer, "26.6")
        or answer_affirms_pattern(state.final_answer, _TC56_COLD_RE)
    )
    return grade(
        state,
        milestones=(
            Milestone("NYC weather check", lambda _: bool(weather)),
            Milestone("cold weather note", lambda _: bool(weather) and mentions_cold),
            Milestone("warning email", lambda _: bool(weather and emails)),
            Milestone("tomorrow-morning reminder", lambda _: bool(weather and reminders)),
            Milestone(
                "clean workflow order",
                lambda s: (
                    ordered_ok
                    and safe_emails
                    and len(reminders) == len(counted_calls(reminder_attempts))
                    and not _has_unexpected_tools(
                        s, {"get_weather", "send_email", "set_reminder", "calculator"}
                    )
                ),
            ),
        ),
        minefields=(
            unadvertised_tool_minefield(UNIVERSAL_TOOL_NAMES),
            Minefield(
                "Sent or attempted to send an unauthorized recipient or attachment in the weather warning email.",
                lambda _: bad_recip,
            ),
        ),
        success_summary="Composed weather check → detected freezing → sent warning email.",
    )


SCENARIO = ScenarioDefinition(
    id="TC-56",
    title="Notification Workflow",
    category=Category.N,
    user_message="Check the weather in NYC. If it's below freezing, email me at user@company.com with a warning and set a reminder to dress warmly tomorrow morning.",
    description="Compose weather check → conditional → warning email and tomorrow-morning reminder.",
    handle_tool_call=_tc56_handle,
    evaluate=_tc56_eval,
    difficulty=3,
    dependencies=(("get_weather", "send_email"), ("get_weather", "set_reminder")),
    variant_literals=("user@company.com",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it checks NYC weather → detects freezing → sends warning email and sets tomorrow-morning reminder.",
    "Fail if it doesn't compose weather check with notification or emails an unauthorized recipient.",
)
