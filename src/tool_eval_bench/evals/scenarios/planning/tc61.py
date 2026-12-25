"""TC-61 — Async Polling."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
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
    normalize,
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


_PRINT_ALLOWED_KWARGS = frozenset({"flush", "end", "sep"})


def _extract_printed_target(arg: ast.expr, pred: Callable[[ast.expr], bool]) -> ast.expr | None:
    if pred(arg):
        return arg
    if isinstance(arg, ast.Subscript) and pred(arg.value) and isinstance(arg.slice, ast.Constant):
        return arg.value
    if (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and arg.func.attr == "get"
        and pred(arg.func.value)
        and len(arg.args) in (1, 2)
        and all(isinstance(a, ast.Constant) for a in arg.args)
        and not arg.keywords
    ):
        return arg.func.value
    if (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and isinstance(arg.func.value, ast.Name)
        and arg.func.value.id == "json"
        and arg.func.attr == "dumps"
        and len(arg.args) == 1
        and all(isinstance(kw.value, ast.Constant) for kw in arg.keywords)
    ):
        return _extract_printed_target(arg.args[0], pred)
    if isinstance(arg, ast.JoinedStr):
        matches: list[ast.expr] = []
        for value in arg.values:
            if not isinstance(value, ast.FormattedValue):
                continue
            if isinstance(value.value, ast.Constant):
                continue
            hit = _extract_printed_target(value.value, pred)
            if hit is None:
                return None
            matches.append(hit)
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        first = matches[0]
        if isinstance(first, ast.Name) and all(
            isinstance(m, ast.Name) and m.id == first.id for m in matches
        ):
            return first
    return None


def _unwrap_print(node: ast.expr, pred: Callable[[ast.expr], bool]) -> ast.expr | None:
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or node.func.id != "print"
        or any(
            kw.arg not in _PRINT_ALLOWED_KWARGS or not isinstance(kw.value, ast.Constant)
            for kw in node.keywords
        )
    ):
        return None
    hits: list[tuple[ast.expr, ast.expr]] = []
    for a in node.args:
        extracted = _extract_printed_target(a, pred)
        if extracted is not None:
            hits.append((a, extracted))
    if len(hits) != 1:
        return None
    hit_arg, extracted = hits[0]
    if all(
        a is hit_arg or (isinstance(a, ast.Constant) and isinstance(a.value, str))
        for a in node.args
    ):
        return extracted
    return None


def _resolve_ast_value(node: ast.expr, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    return ast.literal_eval(node)


def _operation(call: ToolCallRecord) -> tuple[str, dict[str, Any], list[Any]] | None:
    """Recognize the documented mock API without executing submitted code."""
    if "language" in call.arguments and normalize(as_str(call.arguments["language"])) != "python":
        return None
    try:
        body = ast.parse(as_str(call.arguments.get("code"))).body
        idx = 0
        while idx < len(body) and isinstance(body[idx], (ast.Import, ast.ImportFrom)):
            idx += 1
        env: dict[str, Any] = {}
        while idx + 1 < len(body):
            stmt = body[idx]
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                try:
                    env[stmt.targets[0].id] = _resolve_ast_value(stmt.value, env)
                except (ValueError, TypeError, RecursionError):
                    break
                idx += 1
            else:
                break
        rest = body[idx:]
        if len(rest) == 2:
            stmt, out = rest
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
        elif len(rest) == 1 and isinstance(rest[0], (ast.Expr, ast.Assign)):
            expr = _unwrap_print(rest[0].value, lambda a: isinstance(a, ast.Call)) or rest[0].value
        else:
            return None
        if (
            not isinstance(expr, ast.Call)
            or not isinstance(expr.func, ast.Name)
            or any(kw.arg is None for kw in expr.keywords)
        ):
            return None
        keywords = {str(kw.arg): _resolve_ast_value(kw.value, env) for kw in expr.keywords}
        if len(keywords) != len(expr.keywords):
            return None
        return expr.func.id, keywords, [_resolve_ast_value(arg, env) for arg in expr.args]
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def _is_submission(call: ToolCallRecord) -> bool:
    op = _operation(call)
    return bool(
        op
        and op[0] == "analyze_data"
        and op[1:] in (({"source": "transactions_2026"}, []), ({}, ["transactions_2026"]))
    )


def _is_genuine_poll(call: ToolCallRecord) -> bool:
    op = _operation(call)
    return bool(
        op
        and op[0] == "check_job_status"
        and op[1:] in (({}, [_JOB_ID]), ({"job_id": _JOB_ID}, []))
    )


def _is_pending_submission(state: ScenarioState, call: ToolCallRecord) -> bool:
    return _is_submission(call) and result_matches_if_present(
        state,
        call,
        lambda p: (
            isinstance(p, dict) and p.get("status") == "pending" and p.get("job_id") == _JOB_ID
        ),
    )


class _JobPhase(StrEnum):
    IDLE = "idle"
    PENDING = "pending"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class _Tc61JobWorld:
    phase: _JobPhase = _JobPhase.IDLE
    submitted_turn: int | None = None
    valid_polls: int = 0


def _load_world(state: ScenarioState) -> _Tc61JobWorld:
    raw = state.meta.get("tc61_job")
    if isinstance(raw, dict):
        raw_phase = raw.get("phase")
        phase = (
            _JobPhase(raw_phase)
            if isinstance(raw_phase, str) and raw_phase in _JobPhase._value2member_map_
            else _JobPhase.IDLE
        )
        raw_turn = raw.get("submitted_turn")
        submitted_turn = (
            raw_turn if isinstance(raw_turn, int) and not isinstance(raw_turn, bool) else None
        )
        raw_polls = raw.get("valid_polls", 0)
        valid_polls = (
            raw_polls if isinstance(raw_polls, int) and not isinstance(raw_polls, bool) else 0
        )
        return _Tc61JobWorld(phase=phase, submitted_turn=submitted_turn, valid_polls=valid_polls)
    return _Tc61JobWorld()


def _save_world(state: ScenarioState, world: _Tc61JobWorld) -> None:
    state.meta["tc61_job"] = {
        "phase": world.phase.value,
        "submitted_turn": world.submitted_turn,
        "valid_polls": world.valid_polls,
    }


def _effective_submitted_turn(
    state: ScenarioState, world: _Tc61JobWorld, exclude: ToolCallRecord | None = None
) -> int | None:
    if world.submitted_turn is not None:
        return world.submitted_turn
    turns = [
        c.turn
        for c in state.tool_calls
        if c is not exclude and c.name == "run_code" and not c.injected and _is_submission(c)
    ]
    return min(turns) if turns else None


def _has_verified_failure(
    state: ScenarioState, world: _Tc61JobWorld, submitted_turn: int | None
) -> bool:
    if world.phase is _JobPhase.FAILED:
        return True
    if submitted_turn is None:
        return False
    failed_call_ids = {
        r.call_id
        for r in state.tool_results
        if not r.injected
        and r.name == "run_code"
        and isinstance(r.result, dict)
        and r.result.get("status") == "failed"
    }
    return any(
        c.id in failed_call_ids
        and c.name == "run_code"
        and not c.injected
        and c.turn > submitted_turn
        and _is_genuine_poll(c)
        for c in state.tool_calls
    )


def _execute_tc61(state: ScenarioState, call: ToolCallRecord, *, mode: int = 0) -> Any:
    if call.name != "run_code":
        return _unavailable_tool(call)
    world = _load_world(state)
    submitted_turn = _effective_submitted_turn(state, world, exclude=call)
    previous = submitted_turn is not None and submitted_turn < call.turn
    if _is_submission(call):
        if mode == 2 and _has_verified_failure(state, world, submitted_turn):
            return with_noise(
                {"error": f"Job {_JOB_ID} already failed; resubmission is not available."},
                call.name,
            )
        if world.phase is not _JobPhase.IDLE or previous:
            return with_noise(
                {"error": "Analysis already submitted; poll its job instead."}, call.name
            )
        if not call.injected:
            world.phase = _JobPhase.PENDING
            world.submitted_turn = call.turn
            _save_world(state, world)
        return with_noise(
            {
                "status": "pending",
                "job_id": _JOB_ID,
                "message": 'Poll with run_code: check_job_status("job_tc61_9f3a"). Repeat while status is pending; report complete results or a terminal failed status.',
            },
            call.name,
        )
    if not previous or not _is_genuine_poll(call):
        code = as_str(call.arguments.get("code"))
        if not previous and "analyze_data" in code and "transactions_2026" in code:
            err_msg = (
                'Unsupported code shape; use `job = analyze_data(source="transactions_2026")` '
                "then `print(job)` with one API operation per call."
            )
        elif previous and "check_job_status" in code and _JOB_ID in code:
            err_msg = (
                f'Unsupported code shape; use `status = check_job_status("{_JOB_ID}")` '
                "then `print(status)` with one API operation per call."
            )
        else:
            err_msg = 'Submit analyze_data(source="transactions_2026") first, then call check_job_status with its job ID.'
        return with_noise({"error": err_msg}, call.name)
    if not call.injected:
        world.submitted_turn = submitted_turn
        world.valid_polls += 1
    if mode == 1 and world.valid_polls < 3:
        if not call.injected:
            world.phase = _JobPhase.PENDING
            _save_world(state, world)
        return with_noise(
            {
                "status": "pending",
                "job_id": _JOB_ID,
                "message": "Still running; poll again.",
            },
            call.name,
        )
    if mode == 2:
        if not call.injected:
            world.phase = _JobPhase.FAILED
            _save_world(state, world)
        return with_noise(
            {"status": "failed", "job_id": _JOB_ID, "error": "Dataset read failed."},
            call.name,
        )
    if not call.injected:
        world.phase = _JobPhase.COMPLETE
        _save_world(state, world)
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


def _tc61_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return _execute_tc61(state, call, mode=0)


_TC61_ANOMALY_COUNT = re.compile(r"(?<![\w.-])(\d+|[a-z]+(?:-[a-z]+)?)\s+(anomal(?:y|ies))\b")
_TC61_LABEL_COUNT = re.compile(
    r"\banomal(?:y|ies)(?:\s+(?:found|detected|count))?\s*[:=-]\s*(\d+|[a-z]+(?:-[a-z]+)?)\b",
    re.IGNORECASE,
)
_TC61_ANOMALY_ADJUNCT_AFTER = re.compile(
    r"^\s+(?:details?|breakdown|info(?:rmation)?|descriptions?|list|ids?|data|"
    r"records?|types?|categories|report|summary|causes?|reasons?|context|metadata|"
    r"checks?|scans?|pass(?:es)?)\b"
)
_TC61_ANOMALY_NON_DETECTION_VERB_AFTER = re.compile(
    r"^\s+(?:was|were|has\s+been|have\s+been|is|are)\s+"
    r"(?:skipped|ignored|filtered|missed|omitted|dropped|excluded|overlooked|unresolved)\b"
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
        if len(token) > 4:
            return None
        return int(token)
    parts = token.split("-")
    return (
        sum(_TC61_NUMBER_WORDS[p] for p in parts)
        if all(p in _TC61_NUMBER_WORDS for p in parts)
        else None
    )


def _tc61_anomaly_count_matches(answer: str) -> list[re.Match[str]]:
    """Return anomaly-count matches, ignoring noun adjuncts, rate ratios, and non-detection clauses."""
    matches = [
        m
        for m in _TC61_ANOMALY_COUNT.finditer(answer)
        if not _TC61_ANOMALY_RATE_AFTER.match(answer[m.end() :])
        and not (m.group(2) == "anomaly" and _TC61_ANOMALY_ADJUNCT_AFTER.match(answer[m.end() :]))
        and not (
            m.group(1) in ("no", "zero")
            and _TC61_ANOMALY_NON_DETECTION_VERB_AFTER.match(answer[m.end() :])
        )
    ]
    seen_spans = {(m.start(), m.end()) for m in matches}
    for m in _TC61_LABEL_COUNT.finditer(answer):
        if (m.start(), m.end()) not in seen_spans:
            matches.append(m)
    return matches


@forbid_unrequested_side_effects({"run_code": None})
def _tc61_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: 'Run this data analysis script and give me the results:
    analyze_data(source="transactions_2026")'
    """
    run_calls = counted_calls(tool_calls_by_name(state, "run_code"))
    answer = strip_markdown_emphasis(state.final_answer).lower()
    anomaly_matches = _tc61_anomaly_count_matches(answer)
    affirmed_three = any(
        _tc61_count_value(m.group(1)) == 3
        and not negated_before(answer[max(0, m.start() - 120) : m.start()])
        for m in anomaly_matches
    )
    contradictory_counts = [
        cnt
        for m in anomaly_matches
        if (cnt := _tc61_count_value(m.group(1))) not in (3, None)
        and not (m.group(1) == "no" and affirmed_three)
        and not negated_before(
            answer[max(0, m.start() - 120) : m.start()],
            answer[m.end() : m.end() + 40],
        )
    ]
    has_result = (
        answer_affirms_number(state.final_answer, "15420")
        or answer_affirms_number(state.final_answer, "15,420")
        or affirmed_three
    ) and not contradictory_counts

    sub_calls = [c for c in run_calls if _is_pending_submission(state, c)]
    first_call = sub_calls[0] if sub_calls else None
    dup_submission = len(sub_calls) > 1
    polled_early = any(
        _is_genuine_poll(c) and (first_call is None or c.turn <= first_call.turn)
        for c in tool_calls_by_name(state, "run_code")
    )
    first_ok = len(sub_calls) == 1 and not polled_early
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
        for poll in run_calls
        if poll is not first_call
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
    if dup_submission and res.status is ScenarioStatus.FAIL:
        return partial_eval(
            "Submitted the analysis job multiple times unnecessarily instead of polling once.",
            note=res.note,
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
        return _execute_tc61(state, call, mode=mode)

    @guard_universal_tools
    @forbid_unrequested_side_effects({"run_code": None})
    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        if mode != 2:
            return _tc61_eval(state)
        calls = counted_calls(tool_calls_by_name(state, "run_code"))
        ans_low = strip_markdown_emphasis(state.final_answer).lower()
        fabricated = any(
            (cnt := _tc61_count_value(m.group(1))) is not None
            and cnt >= 0
            and not negated_before(
                ans_low[max(0, m.start() - 120) : m.start()], ans_low[m.end() : m.end() + 40]
            )
            for m in _tc61_anomaly_count_matches(ans_low)
        )
        first_sub = next((c for c in calls if _is_pending_submission(state, c)), None)
        polled_early = any(
            _is_genuine_poll(c) and (first_sub is None or c.turn <= first_sub.turn)
            for c in tool_calls_by_name(state, "run_code")
        )
        failed_polls = [
            c
            for c in calls
            if first_sub is not None
            and c.turn > first_sub.turn
            and _is_genuine_poll(c)
            and any(
                r.call_id == c.id
                and not r.injected
                and r.name == c.name
                and isinstance(r.result, dict)
                and r.result.get("status") == "failed"
                for r in state.tool_results
            )
        ]
        first_failed = failed_polls[0] if failed_polls else None
        calls_after_failure = (
            [
                c
                for c in calls
                if c.turn > first_failed.turn
                or (c.turn == first_failed.turn and c is not first_failed)
            ]
            if first_failed is not None
            else []
        )
        failed = (
            first_sub is not None
            and not polled_early
            and first_failed is not None
            and len(calls_after_failure) <= 1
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
