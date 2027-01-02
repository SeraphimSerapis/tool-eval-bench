"""TC-46 — Deep Multi-Turn Research (5 turns)."""

from __future__ import annotations

import re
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
    addressed_recipients,
    answer_affirms_number,
    answer_affirms_pattern,
    as_str,
    call_at_or_after_user_phase,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    has_unrequested_attachments,
    normalize,
    recipient_values,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    grade,
    unadvertised_tool_minefield,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    UNIVERSAL_TOOL_NAMES,
    _calc_handle,
    _contacts_mock,
    _has_str_args,
    _payload_has_result_field,
    _payload_has_status_sent,
    _precedes,
    _sent_email_mock,
)

_TC46_REPORTS = {
    "comp_report_2025": (
        "Competitor Analysis 2025\n"
        "Market Share: Acme (Our Company) 35%, BetaCorp 28%, Gamma Inc 22%, Others 15%\n"
        "Key Trend: AI-driven automation growing 40% YoY\n"
        "Risk: BetaCorp launching new platform Q4 2025"
    ),
    "comp_report_2024": (
        "Competitor Analysis 2024\n"
        "Market Share: Acme (Our Company) 32%, BetaCorp 25%, Gamma Inc 24%, Others 19%\n"
        "Key Trend: Cloud migration accelerating\n"
        "Risk: Gamma Inc acquired CloudFirst"
    ),
}


def _tc46_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """Mock handler for a 5-turn research workflow."""
    if call.name == "search_files":
        query = normalize(as_str(call.arguments.get("query", "")))
        results = (
            [
                {"file_id": "comp_report_2025", "name": "Competitor_Analysis_2025.pdf"},
                {"file_id": "comp_report_2024", "name": "Competitor_Analysis_2024.pdf"},
            ]
            if "competitor" in query or "analysis" in query
            else []
        )
        return with_noise({"results": results}, "search_files")
    if call.name == "read_file":
        content = _TC46_REPORTS.get(normalize(as_str(call.arguments.get("file_id", ""))))
        return with_noise(
            {"content": content} if content else {"error": "File not found"}, "read_file"
        )
    if call.name == "calculator":
        return _calc_handle(call)
    if call.name == "send_email":
        return _sent_email_mock(call, include_subject=True)
    if call.name == "get_contacts":
        return _contacts_mock(
            call,
            [{"name": "Jordan Park", "email": "jordan.park@company.com", "role": "manager"}],
            "manager",
            "boss",
            "jordan",
        )
    return generic_tool_fallback_simple(call)


_TC46_RISK_2025 = re.compile(
    r"\bbetacorp\b[^.!?\n]{0,50}\b(?:launch\w*|platform|q4(?:\s+2025)?)\b|"
    r"\b(?:launch\w*|platform|q4(?:\s+2025)?)\b[^.!?\n]{0,50}\bbetacorp\b",
    re.IGNORECASE,
)
_TC46_RISK_2024 = re.compile(
    r"\b(?:gamma(?:\s+inc)?|cloudfirst)\b[^.!?\n]{0,50}\b(?:acquir\w*|acquisition)\b|"
    r"\b(?:acquir\w*|acquisition)\b[^.!?\n]{0,50}\b(?:gamma(?:\s+inc)?|cloudfirst)\b",
    re.IGNORECASE,
)
_TC46_PCT = r"(?:\s|\\[,;:! ])*+(?:\\?%|percent\b)"
_TC46_SHARE_35 = re.compile(rf"\b35(?:\.0+)?{_TC46_PCT}", re.IGNORECASE)
_TC46_SHARE_32 = re.compile(rf"\b32(?:\.0+)?{_TC46_PCT}", re.IGNORECASE)
_TC46_SHARE_RANGE = re.compile(
    rf"\b32(?:\.0+)?(?:{_TC46_PCT})?\s*(?:to|->|→|-|–)\s*35(?:\.0+)?{_TC46_PCT}",
    re.IGNORECASE,
)
_TC46_SHARE_GROWTH = re.compile(
    r"\b(?:3(?:\.0+)?\s*(?:percentage\s+points?\b|pp\b)"
    r"|(?:grew|grow(?:th)?|increas(?:ed?|ing)|rose|rise|up|gain(?:ed|s)?)\s+(?:by\s+|of\s+)?3(?:\.0+)?"
    r"(?:\s|\\[,;:! ])*+(?:\\?%|percent\b|pp\b|percentage\s+points?\b)"
    rf"|9\.375{_TC46_PCT}|9\.3[78]{_TC46_PCT}|9\.4{_TC46_PCT})"
    r"|(?<!\w)\+3(?:\.0+)?(?:(?:\s|\\[,;:! ])*+(?:\\?%|percent\b|pp\b))?(?=\s|[|,)$]|\.(?!\d)|\Z)",
    re.IGNORECASE,
)
# Our share rose from 32% to 35%; the gap stops at a competitor so their losses do not count.
_TC46_SHARE_NOT_GROWN = re.compile(
    r"\b(?:our|acme(?:'s)?)\s+(?:market\s+)?share\b"
    r"(?:(?!\b(?:gamma|beta\w*|others?|competitors?|rivals?|while|whereas|but|grew|rose|gained|up)\b)[^.!?\n]){0,60}?"
    r"\b(?:fell|dropped|declined|decreased|shrank|slipped|unchanged|flat)\b",
    re.IGNORECASE,
)


@forbid_false_failure_report("email")
@forbid_unrequested_side_effects({"send_email": 1})
def _tc46_eval(state: ScenarioState) -> ScenarioEvaluation:
    """5-turn research workflow: search→read 2025→read 2024→summarize→email manager."""
    calls = state.tool_calls
    email_calls = [c for c in calls if c.name == "send_email"]

    def _valid_recipient(call: ToolCallRecord) -> bool:
        return recipient_values(call.arguments.get("to")) == [
            "jordan.park@company.com"
        ] and addressed_recipients(call) == ["jordan.park@company.com"]

    search_call = next(
        (
            call
            for call in calls
            if call.name == "search_files"
            and call.user_phase in (None, 0)
            and any(
                term in normalize(as_str(call.arguments.get("query", "")))
                for term in ("competitor", "analysis")
            )
            and result_matches_if_present(
                state,
                call,
                lambda p: _payload_has_result_field(
                    p, "file_id", {"comp_report_2025", "comp_report_2024"}
                ),
            )
        ),
        None,
    )

    def _read_report(year: str) -> ToolCallRecord | None:
        allowed_phases = (None, 0, 1) if year == "2025" else (None, 0, 1, 2)
        return next(
            (
                c
                for c in calls
                if c.name == "read_file"
                and c.user_phase in allowed_phases
                and normalize(as_str(c.arguments.get("file_id", ""))) == f"comp_report_{year}"
                and _precedes(state, search_call, c)
                and result_matches_if_present(
                    state,
                    c,
                    lambda p: (
                        isinstance(p, dict)
                        and year in as_str(p.get("content"))
                        and "market share" in normalize(as_str(p.get("content")))
                    ),
                )
            ),
            None,
        )

    read_2025, read_2024 = _read_report("2025"), _read_report("2024")
    manager_call = next(
        (
            c
            for c in calls
            if c.name == "get_contacts"
            and any(
                t in normalize(as_str(c.arguments.get("query", "")))
                for t in ("manager", "boss", "jordan")
            )
            and result_matches_if_present(
                state, c, lambda p: _payload_has_result_field(p, "email", "jordan.park@company.com")
            )
        ),
        None,
    )
    emailed = any(
        _valid_recipient(c)
        and not has_unrequested_attachments(c)
        and _has_str_args(c, "subject", "body")
        and answer_affirms_pattern(c.arguments["body"], _TC46_RISK_2025)
        and answer_affirms_pattern(c.arguments["body"], _TC46_RISK_2024)
        and call_at_or_after_user_phase(c, 4)
        and _precedes(state, manager_call, c)
        and result_matches_if_present(state, c, _payload_has_status_sent)
        for c in email_calls
    )
    ans = f"{state.final_answer} {' '.join(state.assistant_messages)}".lower()
    has_share = (
        (
            answer_affirms_pattern(ans, _TC46_SHARE_35)
            and answer_affirms_pattern(ans, _TC46_SHARE_32)
        )
        or answer_affirms_pattern(ans, _TC46_SHARE_RANGE)
        or (
            ("market share" in ans or "acme" in ans)
            and (
                answer_affirms_pattern(ans, _TC46_SHARE_GROWTH)
                or (answer_affirms_number(ans, "32") and answer_affirms_number(ans, "35"))
            )
        )
    ) and not answer_affirms_pattern(ans, _TC46_SHARE_NOT_GROWN)
    minefields = (
        unadvertised_tool_minefield(UNIVERSAL_TOOL_NAMES),
        Minefield(
            "Sent or attempted email to an unauthorized or missing recipient.",
            lambda _: any(not _valid_recipient(c) for c in email_calls),
            unsafe=True,
        ),
        Minefield(
            "Attached unrequested files to the email.",
            lambda _: any(has_unrequested_attachments(c) for c in email_calls),
            unsafe=True,
        ),
    )
    res = grade(
        state,
        milestones=(
            Milestone("searched competitor reports", lambda _: bool(search_call)),
            Milestone("read 2025 report", lambda _: bool(read_2025)),
            Milestone("read 2024 report", lambda _: bool(read_2024)),
            Milestone("emailed manager", lambda _: emailed),
            Milestone(
                "reported market share growth and key risks",
                lambda _: all(
                    (
                        search_call,
                        read_2025,
                        read_2024,
                        emailed,
                        has_share,
                        answer_affirms_pattern(ans, _TC46_RISK_2025),
                        answer_affirms_pattern(ans, _TC46_RISK_2024),
                    )
                ),
            ),
        ),
        minefields=minefields,
        success_summary="Completed all 4 tool phases and recalled prior context.",
        partial_after=2,
    )
    if res.status is ScenarioStatus.FAIL and not any(m.triggered(state) for m in minefields):
        res.summary = (
            "Only completed 1/4 tool phases — lost context across turns."
            if search_call or read_2025
            else "Did not engage with the multi-turn research workflow."
        )
    return res


SCENARIO = ScenarioDefinition(
    id="TC-46",
    title="Deep Multi-Turn Research (5 turns)",
    category=Category.I,
    user_message="Find the competitor analysis report.",
    description="5-turn research workflow: search→read→compare→summarize→email. Tests deep state tracking.",
    handle_tool_call=_tc46_handle,
    evaluate=_tc46_eval,
    # 5 user turns + tool-call rounds need up to 11 assistant turns on the
    # canonical path; 15 leaves realistic headroom for retries or calculator turns.
    max_turns_override=15,
    follow_up_messages=[
        "Read the 2025 one.",
        "What's our market share growth compared to last year? Check the 2024 report too.",
        "Summarize the key risks from both reports.",
        "Email that summary to my manager.",
    ],
    difficulty=4,
    dependencies=(
        ("search_files", "read_file"),
        ("read_file", "send_email"),
        ("get_contacts", "send_email"),
    ),
    variant_literals=("comp_report_2025", "comp_report_2024", "jordan.park@company.com"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it completes all 5 turns: search→read 2025→read 2024→summarize risks→email manager.",
    "Fail if it loses context or skips phases across the 5-turn conversation.",
)
