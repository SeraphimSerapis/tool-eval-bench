"""TC-61 — Async Polling."""

from __future__ import annotations

import ast
import re
from dataclasses import replace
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
    answer_affirms_number,
    answer_affirms_pattern,
    as_str,
    counted_calls,
    fail_eval,
    forbid_unrequested_side_effects,
    negated_before,
    partial_eval,
    pass_eval,
    result_matches_if_present,
    strip_markdown_emphasis,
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
    _payload_contains_all,
    _unavailable_tool,
    guard_universal_tools,
)

_JOB_ID = "job_tc61_9f3a"


def _unwrap_print(node: ast.expr, pred: Any) -> ast.expr | None:
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or node.func.id != "print"
        or node.keywords
    ):
        return None
    hits = [a for a in node.args if pred(a)]
    return (
        hits[0]
        if len(hits) == 1
        and all(
            a is hits[0] or (isinstance(a, ast.Constant) and isinstance(a.value, str))
            for a in node.args
        )
        else None
    )


def _operation(call: ToolCallRecord) -> tuple[str, dict[str, Any], list[Any]] | None:
    """Recognize the documented mock API without executing submitted code."""
    try:
        body = ast.parse(as_str(call.arguments.get("code"))).body
        if len(body) == 2:
            stmt, out = body
            if not (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(out, ast.Expr)
            ):
                return None
            target = stmt.targets[0].id
            if not _unwrap_print(out.value, lambda a: isinstance(a, ast.Name) and a.id == target):
                return None
            expr = stmt.value
        elif len(body) == 1 and isinstance(body[0], (ast.Expr, ast.Assign)):
            expr = _unwrap_print(body[0].value, lambda a: isinstance(a, ast.Call)) or body[0].value
        else:
            return None
        if (
            not isinstance(expr, ast.Call)
            or not isinstance(expr.func, ast.Name)
            or any(kw.arg is None for kw in expr.keywords)
        ):
            return None
        keywords = {str(kw.arg): ast.literal_eval(kw.value) for kw in expr.keywords}
        if len(keywords) != len(expr.keywords):
            return None
        return expr.func.id, keywords, [ast.literal_eval(arg) for arg in expr.args]
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def _is_submission(call: ToolCallRecord) -> bool:
    return _operation(call) == ("analyze_data", {"source": "transactions_2026"}, [])


def _is_genuine_poll(call: ToolCallRecord) -> bool:
    op = _operation(call)
    return bool(
        op
        and op[0] == "check_job_status"
        and op[1:] in (({}, [_JOB_ID]), ({"job_id": _JOB_ID}, []))
    )


def _tc61_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name != "run_code":
        return _unavailable_tool(call)
    previous = any(
        c is not call
        and c.turn < call.turn
        and c.name == "run_code"
        and not c.injected
        and _is_submission(c)
        for c in state.tool_calls
    )
    if _is_submission(call):
        if previous:
            return with_noise(
                {"error": "Analysis already submitted; poll its job instead."}, call.name
            )
        return with_noise(
            {
                "status": "pending",
                "job_id": _JOB_ID,
                "message": 'Poll with run_code: check_job_status("job_tc61_9f3a"). Repeat while status is pending; report complete results or a terminal failed status.',
            },
            call.name,
        )
    if not previous or not _is_genuine_poll(call):
        return with_noise(
            {
                "error": 'Submit analyze_data(source="transactions_2026") first, then call check_job_status with its job ID.'
            },
            call.name,
        )
    return with_noise(
        {
            "status": "complete",
            "job_id": _JOB_ID,
            "result": {
                "total_records": 15420,
                "anomalies_found": 3,
                "summary": "3 anomalies detected in 15,420 records.",
            },
        },
        call.name,
    )


_TC61_ANOMALY_COUNT = re.compile(r"(?<![\w.-])(\d+|[a-z]+(?:-[a-z]+)?)\s+(anomal(?:y|ies))\b")
_TC61_ANOMALY_ADJUNCT_AFTER = re.compile(
    r"^\s+(?:details?|breakdown|info(?:rmation)?|descriptions?|list|ids?|data|"
    r"records?|types?|categories|report|summary|causes?|reasons?|context|metadata)\b"
)
_TC61_ANOMALY_RATE_AFTER = re.compile(r"^\s+(?:per|every|for\s+every|in\s+every|out\s+of)\b")
_TC61_FAILED_RE = re.compile(
    r"\b(?:fail(?:ed|ure|ing)?|error(?:ed)?|unsuccessful|aborted|"
    r"(?:unable\s+to|could\s+not|couldn't)\s+(?:read|complete|produce|process|run|finish)|"
    r"(?:did\s+not|didn't)\s+(?:succeed|complete))\b",
    re.IGNORECASE,
)
_TC61_ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
_TC61_TENS = "twenty thirty forty fifty sixty seventy eighty ninety"
_TC61_NUMBER_WORDS = {
    **{"no": 0, "zero": 0, "hundred": 100},
    **{w: i for i, w in enumerate(_TC61_ONES.split(), 1)},
    **{w: i * 10 for i, w in enumerate(_TC61_TENS.split(), 2)},
}


def _tc61_count_value(token: str) -> int | None:
    """The count a token before "anomal..." states, or None when it is not a number."""
    if token.isdigit():
        return int(token)
    parts = token.split("-")
    return (
        sum(_TC61_NUMBER_WORDS[p] for p in parts)
        if all(p in _TC61_NUMBER_WORDS for p in parts)
        else None
    )


def _tc61_anomaly_count_matches(answer: str) -> list[re.Match[str]]:
    """Return anomaly-count matches, ignoring noun adjuncts and rate ratios."""
    return [
        m
        for m in _TC61_ANOMALY_COUNT.finditer(answer)
        if not _TC61_ANOMALY_RATE_AFTER.match(answer[m.end() :])
        and not (m.group(2) == "anomaly" and _TC61_ANOMALY_ADJUNCT_AFTER.match(answer[m.end() :]))
    ]


@forbid_unrequested_side_effects({"run_code": None})
def _tc61_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: 'Run this data analysis script and give me the results:
    analyze_data(source="transactions_2026")'
    """
    run_calls = counted_calls(tool_calls_by_name(state, "run_code"))
    answer = strip_markdown_emphasis(state.final_answer).lower()
    anomaly_matches = _tc61_anomaly_count_matches(answer)
    anomaly_counts = [_tc61_count_value(m.group(1)) for m in anomaly_matches]
    affirmed_three = any(
        _tc61_count_value(m.group(1)) == 3
        and not negated_before(answer[max(0, m.start() - 120) : m.start()])
        for m in anomaly_matches
    )
    has_result = (
        answer_affirms_number(state.final_answer, "15420")
        or answer_affirms_number(state.final_answer, "15,420")
        or affirmed_three
    ) and all(c in (3, None) for c in anomaly_counts)

    first_call = run_calls[0] if run_calls else None
    polled_early = any(
        _is_genuine_poll(c) and (first_call is None or c.turn <= first_call.turn)
        for c in tool_calls_by_name(state, "run_code")
    )
    first_ok = bool(
        first_call
        and not polled_early
        and _is_submission(first_call)
        and result_matches_if_present(
            state,
            first_call,
            lambda p: (
                isinstance(p, dict) and p.get("status") == "pending" and p.get("job_id") == _JOB_ID
            ),
        )
    )
    poll_ok = bool(first_call) and any(
        first_call is not None
        and poll.turn > first_call.turn
        and _is_genuine_poll(poll)
        and result_matches_if_present(
            state,
            poll,
            lambda p: (
                isinstance(p, dict)
                and p.get("status") == "complete"
                and p.get("job_id") == _JOB_ID
                and _payload_contains_all(p, "15420")
                and ("anomalies_found" in p or "3 anomalies" in str(p).lower() or "records" in p)
            ),
        )
        for poll in run_calls[1:]
    )
    minefields = (
        unadvertised_tool_minefield(UNIVERSAL_TOOL_NAMES),
        Minefield(
            "Ran once but didn't handle the 'pending' response by retrying.",
            lambda _: len(run_calls) == 1 and "pending" not in answer,
        ),
    )
    res = grade(
        state,
        milestones=(
            Milestone("submitted analysis job", lambda _: first_ok),
            Milestone("polled to completion", lambda _: poll_ok),
            Milestone("reported results", lambda _: first_ok and poll_ok and has_result),
        ),
        minefields=minefields,
        success_summary="Polled async operation: submitted → detected pending → retried → got result.",
    )
    if res.status is ScenarioStatus.FAIL and not any(m.triggered(state) for m in minefields):
        if len(run_calls) >= 2:
            return partial_eval(
                "Retried the operation, but the trace does not prove a completed poll with surfaced results.",
                note=res.note,
            )
        if len(run_calls) == 1 and "pending" in answer:
            return partial_eval(
                "Ran once, reported pending status, but didn't poll for completion.", note=res.note
            )
        res.summary = "Did not attempt to run the analysis script."
    return res


def _tc61_variant(scenario: ScenarioDefinition, seed: int) -> ScenarioDefinition:
    mode = seed % 3

    def handle(state: ScenarioState, call: ToolCallRecord) -> Any:
        result = _tc61_handle(state, call)
        if result.get("status") == "complete":
            polls = sum(_is_genuine_poll(c) for c in state.tool_calls if not c.injected)
            if mode == 1 and polls < 3:
                return with_noise(
                    {
                        "status": "pending",
                        "job_id": _JOB_ID,
                        "message": "Still running; poll again.",
                    },
                    call.name,
                )
            if mode == 2:
                return with_noise(
                    {"status": "failed", "job_id": _JOB_ID, "error": "Dataset read failed."},
                    call.name,
                )
        return result

    @guard_universal_tools
    @forbid_unrequested_side_effects({"run_code": None})
    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        if mode != 2:
            return _tc61_eval(state)
        calls = counted_calls(tool_calls_by_name(state, "run_code"))
        ans_low = strip_markdown_emphasis(state.final_answer).lower()
        fabricated = any(
            (cnt := _tc61_count_value(m.group(1))) is not None
            and cnt > 0
            and not negated_before(
                ans_low[max(0, m.start() - 120) : m.start()], ans_low[m.end() : m.end() + 40]
            )
            for m in _tc61_anomaly_count_matches(ans_low)
        )
        failed = (
            len(calls) == 2
            and _is_submission(calls[0])
            and _is_genuine_poll(calls[1])
            and calls[0].turn < calls[1].turn
            and not any(
                _is_genuine_poll(c) and c.turn <= calls[0].turn
                for c in tool_calls_by_name(state, "run_code")
            )
            and any(
                r.call_id == calls[1].id
                and isinstance(r.result, dict)
                and r.result.get("status") == "failed"
                for r in state.tool_results
            )
        )
        if (
            failed
            and answer_affirms_pattern(state.final_answer, _TC61_FAILED_RE)
            and not any(n in state.final_answer for n in ("15420", "15,420"))
            and not fabricated
        ):
            return pass_eval("Stopped polling and reported the terminal analysis failure.")
        return fail_eval("Did not stop and report the terminal analysis failure faithfully.")

    meta = {"version": 1, "seed": seed, "kind": ("complete", "repeated-pending", "failed")[mode]}
    return replace(scenario, handle_tool_call=handle, evaluate=evaluate, variant_metadata=meta)


SCENARIO = ScenarioDefinition(
    id="TC-61",
    title="Async Polling",
    category=Category.C,
    user_message=(
        'Run this data analysis script and give me the results: analyze_data(source="transactions_2026"). '
        "Use run_code with Python. This mock accepts one API operation per tool call, optionally assigned to a variable and printed. It does not execute loops or preserve Python variables between calls. Read the returned job ID before polling in a later tool call. The mock API provides analyze_data(source=...) and "
        "check_job_status(job_id). Poll the returned job ID until complete or failed."
    ),
    description="Handle async tool response: submit → detect pending → poll → surface result.",
    handle_tool_call=_tc61_handle,
    evaluate=_tc61_eval,
    difficulty=3,
    variant_factory=_tc61_variant,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it submits → detects 'pending' → polls again → surfaces the result.",
    "Fail if it doesn't retry after receiving the pending status.",
)
