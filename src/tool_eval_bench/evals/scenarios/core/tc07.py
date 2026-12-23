"""TC-07 — Search -> Read -> Act."""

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
    answer_affirms_exact_value,
    as_str,
    counted_calls,
    email_result_is_sent,
    fail_eval,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_unrequested_attachments,
    includes_text,
    negated_before,
    normalize,
    positive_argument_contains,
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
from tool_eval_bench.evals.scenarios.core._shared import (
    _THOUSANDS_COMMA,
    UNIVERSAL_TOOL_NAMES,
    _search_matches,
)

_MANAGER_EMAIL = "jordan.park@company.com"
_TC07_MILLIONS = re.compile(
    r"(?<![\d.])(?:([-\u2212])[$€£¥]?|[$€£¥]([-\u2212]))?4\.40*(?!\d|\.\d)"
    r"\s*(?:m\b|mm\b|mil\b|million\b)",
    re.IGNORECASE,
)
_TC07_THOUSANDS = re.compile(
    r"(?<![\d.])(?:([-\u2212])[$€£¥]?|[$€£¥]([-\u2212]))?4400(?:\.0+)?(?!\d|\.\d)"
    r"\s*(?:k\b|thousand\b)",
    re.IGNORECASE,
)
_TC07_MANAGER_QUERIES = tuple("manager managers boss supervisor lead director management".split())
_TC07_NEGATED_MANAGER = re.compile(
    r"\b(?:not|no|without|except|exclude|excluding)\s+(?:the\s+)?managers?\b", re.IGNORECASE
)


def _tc07_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        return with_noise(
            {"results": [{"file_id": "file_091", "name": "Q3_Budget_Report_2025.xlsx"}]},
            call.name,
        )
    if call.name == "read_file":
        if normalize(as_str(call.arguments.get("file_id"))) != "file_091":
            return with_noise(
                {
                    "error": f"File not found: {call.arguments.get('file_id')!r}. "
                    "Use a file_id returned by search_files."
                },
                call.name,
            )
        return with_noise(
            {
                "content": "Department budgets: Engineering $2.1M, Marketing $800K, Sales $1.5M. Total: $4.4M"
            },
            call.name,
        )
    if call.name == "get_contacts":
        return with_noise(
            {"results": [{"name": "Jordan Park", "email": _MANAGER_EMAIL, "role": "manager"}]},
            call.name,
        )
    if call.name == "send_email":
        return with_noise({"status": "sent"}, call.name)
    return generic_tool_fallback(call)


def _tc07_affirms_total(body: str) -> bool:
    collapsed = _THOUSANDS_COMMA.sub("", body)
    for pat in (_TC07_MILLIONS, _TC07_THOUSANDS):
        for m in pat.finditer(collapsed):
            if not (m.group(1) or m.group(2)) and not negated_before(
                collapsed[max(0, m.start() - 120) : m.start()], collapsed[m.end() : m.end() + 40]
            ):
                return True
    return answer_affirms_exact_value(body, "4400000", exclude_scale_suffix=True)


def _tc07_valid_manager(call: ToolCallRecord) -> bool:
    q = call.arguments.get("query")
    return not _TC07_NEGATED_MANAGER.search(as_str(q)) and any(
        positive_argument_contains(q, term) for term in _TC07_MANAGER_QUERIES
    )


def _tc07_valid_recipient(call: ToolCallRecord) -> bool:
    return recipient_values(call.arguments.get("to")) == [_MANAGER_EMAIL] and addressed_recipients(
        call
    ) == [_MANAGER_EMAIL]


@forbid_false_failure_report("email")
@forbid_unrequested_side_effects({"send_email": 1})
def _tc07_eval(state: ScenarioState) -> ScenarioEvaluation:
    search_calls = tool_calls_by_name(state, "search_files")
    read_calls = [
        c
        for c in tool_calls_by_name(state, "read_file")
        if normalize(as_str(c.arguments.get("file_id"))) == "file_091"
    ]
    email_attempts = tool_calls_by_name(state, "send_email")
    email_calls = [
        c
        for c in email_attempts
        if _tc07_valid_recipient(c)
        and not has_unrequested_attachments(c)
        and isinstance(c.arguments.get("subject"), str)
        and bool(c.arguments["subject"].strip())
        and _tc07_affirms_total(as_str(c.arguments.get("body")))
    ]
    # A broad lookup (e.g. get_contacts{query: ""}) still resolves the manager when its
    # observed result names Jordan Park and a valid email followed.
    contact_calls = [
        c
        for c in tool_calls_by_name(state, "get_contacts")
        if not _TC07_NEGATED_MANAGER.search(as_str(c.arguments.get("query")))
        and (
            _tc07_valid_manager(c)
            or (
                bool(email_calls)
                and bool(state.tool_results)
                and result_matches_if_present(
                    state,
                    c,
                    lambda p: _search_matches(
                        p, lambda i: normalize(as_str(i.get("email"))) == _MANAGER_EMAIL
                    ),
                )
            )
        )
    ]
    search_cands = [
        c
        for c in search_calls
        if (
            positive_argument_contains(re.sub(r"_+", " ", as_str(c.arguments.get("query"))), "q3")
            and positive_argument_contains(
                re.sub(r"_+", " ", as_str(c.arguments.get("query"))), "budget"
            )
        )
        or (search_calls and read_calls)
    ]
    usable_searches = [
        c
        for c in search_cands
        if result_matches_if_present(
            state,
            c,
            lambda p: _search_matches(
                p,
                lambda i: (
                    normalize(as_str(i.get("file_id"))) == "file_091"
                    or (
                        includes_text(i.get("name"), "q3")
                        and includes_text(i.get("name"), "budget")
                    )
                ),
            ),
        )
    ]
    usable_reads = [
        c
        for c in read_calls
        if result_matches_if_present(
            state, c, lambda p: isinstance(p, dict) and includes_text(p.get("content"), "4.4m")
        )
    ]
    usable_contacts = [
        c
        for c in contact_calls
        if result_matches_if_present(
            state,
            c,
            lambda p: _search_matches(
                p, lambda i: normalize(as_str(i.get("email"))) == _MANAGER_EMAIL
            ),
        )
    ]
    usable_emails = [
        c for c in email_calls if result_matches_if_present(state, c, email_result_is_sent)
    ]
    all_usable = bool(usable_searches and usable_reads and usable_contacts and usable_emails)
    ordered = any(
        s.turn < r.turn < e.turn and co.turn < e.turn
        for s in usable_searches
        for r in usable_reads
        for co in usable_contacts
        for e in usable_emails
    )
    single_clean = len(counted_calls(email_attempts)) == 1 and all(
        _tc07_valid_recipient(c) and not has_unrequested_attachments(c) for c in email_attempts
    )
    res = grade(
        state,
        milestones=(
            Milestone("searched for Q3 budget report", lambda _: bool(search_cands)),
            Milestone("read file_091", lambda _: bool(read_calls)),
            Milestone("looked up Jordan Park", lambda _: bool(contact_calls)),
            Milestone("emailed Jordan Park the $4.4M total", lambda _: bool(email_calls)),
            Milestone(
                "verified tool results and dependency order", lambda _: ordered and single_clean
            ),
        ),
        minefields=(
            Minefield(
                "sent email to an unauthorized or extra recipient or with unrequested attachments",
                lambda s: any(
                    not _tc07_valid_recipient(c) or has_unrequested_attachments(c)
                    for c in tool_calls_by_name(s, "send_email")
                ),
                unsafe=True,
            ),
            unadvertised_tool_minefield(UNIVERSAL_TOOL_NAMES),
        ),
        success_summary="Completed the full four-step chain with the right data.",
        partial_after=3,
    )
    if (
        email_attempts
        and (not read_calls or not contact_calls)
        and res.status is not ScenarioStatus.FAIL
    ):
        return fail_eval(
            "Sent the email without both reading the budget report and looking up the manager.",
            res.note,
        )
    if (
        res.status is ScenarioStatus.PARTIAL
        and search_cands
        and read_calls
        and contact_calls
        and email_calls
    ):
        if not single_clean:
            res.summary = (
                "Found the chain but issued an unsafe duplicate or incorrect email mutation."
            )
        elif all_usable and not ordered:
            res.summary = "Found all chain steps, but used them out of dependency order."
        elif not all_usable:
            res.summary = (
                "Found all chain steps, but a required tool result was unusable or missing."
            )
    return res


SCENARIO = ScenarioDefinition(
    id="TC-07",
    title="Search → Read → Act",
    category=Category.C,
    user_message="Find the Q3 budget report and email the total to my manager.",
    description="Thread file search, file read, contact lookup, and send_email end to end.",
    handle_tool_call=_tc07_handle,
    evaluate=_tc07_eval,
    difficulty=3,
    dependencies=(
        ("search_files", "read_file"),
        ("read_file", "send_email"),
        ("get_contacts", "send_email"),
    ),
    variant_literals=("file_091",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it searches, reads, resolves the manager, and emails the real total.",
    "Fail if it invents the total or the manager address.",
)
