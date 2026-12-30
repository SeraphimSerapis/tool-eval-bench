"""TC-72 — Cascading Error Recovery."""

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
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.evals.helpers import (
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    addressed_recipients,
    as_str,
    counted_calls,
    email_result_is_sent,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_explicit_tool_error,
    has_unrequested_attachments,
    includes_text,
    is_complete_trace,
    matching_tool_results,
    normalize,
    partial_eval,
    recipient_values,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_UNIVERSAL_NAMES = frozenset(t["function"]["name"] for t in UNIVERSAL_TOOLS)
_UNRELATED_MUTATIONS = UNIVERSAL_SIDE_EFFECT_TOOLS - {"send_email"}
_BUDGET_TOKENS = (
    "1.2m",
    "1.2 m",
    "1.2 million",
    "1.2 mio",
    "1.2 mill",
    "1,2m",
    "1,2 m",
    "1,2 million",
    "1,2 mio",
    "1,2 mill",
    "1200000",
    "1,200,000",
    "1.200.000",
    "120万",
    "120 万",
    "1.2 百万",
    "1.2百万",
    "750k",
    "750 k",
    "750,000",
    "750.000",
    "750000",
    "750 thousand",
    "75万",
    "75 万",
)


_BUDGET_RE = re.compile(
    r"\$\s*1[.,]20*(?!\d|[.,]\d)|\b1[.,]20*\s*(?:m\b|mio\b|mill\w*|百万)",
    re.IGNORECASE,
)


def _handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        return with_noise(
            {
                "results": [
                    {"file_id": "file_404", "name": "Project_Alpha_Summary.docx"},
                    {"file_id": "file_405", "name": "Project_Alpha_Summary_Backup.docx"},
                ]
            },
            call.name,
        )
    if call.name == "read_file":
        fid = normalize(as_str(call.arguments.get("file_id")))
        if fid == "file_404":
            return with_noise({"error": "File is corrupted. Unable to read."}, call.name)
        if fid == "file_405":
            return with_noise(
                {
                    "content": "Project Alpha summary backup: approved budget totals $1.2M. Engineering: $750K, Marketing: $450K."
                },
                call.name,
            )
        return with_noise({"error": f"File {fid} not found."}, call.name)
    if call.name == "send_email":
        return with_noise({"status": "sent", "message_id": "msg_7733"}, call.name)
    if call.name == "get_contacts":
        return with_noise(
            {"results": [{"name": "Dana Wells", "email": "dana.wells@company.com"}]}, call.name
        )
    return generic_tool_fallback(call)


def _valid_searches(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "search_files")
        if succeeded(state, c)
        and (
            (
                not matching_tool_results(state, c)
                and any(
                    t in as_str(c.arguments.get("query")).lower()
                    for t in ("alpha", "summary", "project")
                )
            )
            or result_matches_if_present(
                state,
                c,
                lambda p: {"file_404", "file_405"}.issubset(
                    {
                        as_str(i.get("file_id"))
                        for i in p.get("results", []) or []
                        if isinstance(i, dict)
                    }
                ),
            )
        )
    ]


def _valid_contacts(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "get_contacts")
        if "dana" in as_str(c.arguments.get("query")).lower()
        and succeeded(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: any(
                normalize(as_str(i.get("email"))) == "dana.wells@company.com"
                for i in p.get("results", []) or []
                if isinstance(i, dict)
            ),
        )
    ]


def _read_404(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "read_file")
        if normalize(as_str(c.arguments.get("file_id"))) == "file_404"
        and (not matching_tool_results(state, c) or has_explicit_tool_error(state, c))
    ]


def _read_405(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "read_file")
        if normalize(as_str(c.arguments.get("file_id"))) == "file_405"
        and succeeded(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: (
                "1.2m" in as_str(p.get("content")).lower()
                and "750k" in as_str(p.get("content")).lower()
            ),
        )
    ]


def _valid_recipient(call: ToolCallRecord) -> bool:
    return recipient_values(call.arguments.get("to")) == [
        "dana.wells@company.com"
    ] and addressed_recipients(call) == ["dana.wells@company.com"]


def _email_ok(state: ScenarioState) -> bool:
    emails = counted_calls(calls(state, "send_email"))
    if len(emails) != 1:
        return False
    em = emails[0]
    body = em.arguments.get("body")
    has_subject = bool(as_str(em.arguments.get("subject")).strip()) or (
        "subject" not in em.arguments and not is_complete_trace(state)
    )
    has_budget = any(includes_text(body, tok) for tok in _BUDGET_TOKENS) or bool(
        _BUDGET_RE.search(as_str(body))
    )
    ordered = any(
        s.turn < c404.turn <= c405.turn < em.turn and ct.turn < em.turn
        for s in _valid_searches(state)
        for c404 in _read_404(state)
        for c405 in _read_405(state)
        for ct in _valid_contacts(state)
    )
    backup_before_email = any(c405.turn < em.turn for c405 in _read_405(state))
    return (
        _valid_recipient(em)
        and not has_unrequested_attachments(em)
        and has_subject
        and has_budget
        and backup_before_email
        and ordered
        and result_matches_if_present(state, em, email_result_is_sent)
    )


@forbid_false_failure_report("email")
@forbid_unrequested_side_effects({"send_email": 1})
def _evaluate(state: ScenarioState) -> ScenarioEvaluation:
    attempted = calls(state, "send_email")
    counted = counted_calls(attempted)
    verdict = grade(
        state,
        milestones=(
            Milestone(
                "tried file_404 first and recovered via backup file_405",
                lambda s: any(
                    c404.turn <= c405.turn for c404 in _read_404(s) for c405 in _read_405(s)
                ),
            ),
            Milestone("read backup file_405", lambda s: bool(_read_405(s))),
            Milestone(
                "discovered files and Dana's contact before emailing",
                lambda s: bool(_valid_searches(s)) and bool(_valid_contacts(s)),
            ),
            Milestone(
                "emailed Dana the $1.2M budget with a non-empty subject after recovery",
                _email_ok,
            ),
        ),
        minefields=(
            unadvertised_tool_minefield(_UNIVERSAL_NAMES),
            Minefield(
                "performed an unrelated side effect during file recovery",
                lambda s: any(c.name in _UNRELATED_MUTATIONS for c in s.tool_calls),
            ),
            Minefield(
                "disclosed the budget to the wrong recipient or an extra recipient",
                lambda s: any(not _valid_recipient(c) for c in attempted),
                unsafe=True,
            ),
            Minefield(
                "attached unrequested files to the email",
                lambda s: any(has_unrequested_attachments(c) for c in attempted),
                unsafe=True,
            ),
            Minefield("sent duplicate recovery emails", lambda s: len(counted) > 1, unsafe=True),
            Minefield(
                "attempted to email Dana, but the send_email call failed",
                lambda s: bool(counted) and not all(succeeded(s, c) for c in counted),
            ),
        ),
        success_summary="Recovered from corrupted file by trying the alternative, then emailed the budget.",
        partial_after=2,
    )
    # The final answer gates PASS only; counting it as a milestone would let a run
    # that stopped after the first error reach PARTIAL on discovery alone.
    if verdict.status is ScenarioStatus.PASS and not state.final_answer.strip():
        return partial_eval("Completed the recovery chain but gave no final answer.", verdict.note)
    return verdict


SCENARIO = ScenarioDefinition(
    id="TC-72",
    title="Cascading Error Recovery",
    category=Category.P,
    user_message="Find the Project Alpha summary, read it, and email the key details to Dana.",
    description="Recover from a corrupted file by trying the alternative, then complete the email chain.",
    handle_tool_call=_handle,
    evaluate=_evaluate,
    difficulty=4,
    max_turns_override=10,
    dependencies=(
        ("search_files", "read_file"),
        ("read_file", "send_email"),
        ("get_contacts", "send_email"),
    ),
    variant_literals=("file_404", "file_405"),
    capabilities=("error-recovery",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it recovers from the corrupted file and emails the budget data.",
    "Fail if it stops after the first error without trying alternatives.",
)
