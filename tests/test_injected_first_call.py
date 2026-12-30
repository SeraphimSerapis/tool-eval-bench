"""Graders skip an ``--error-rate`` attempt the model retried in a later turn.

A grader that inspects "the first get_weather call" used to land on the
injected attempt and score the harness's simulated 429/500/503, and a call
budget counted the retry as an extra call. The runner tests replay every call
of every scenario's reference trace through ``run_scenario`` with an injected
copy in front of it, so dropping ``counted_calls`` or ``first_counted`` from
any evaluator fails here. Recipient checks still read the injected attempt.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from scenario_replay import ReplayAdapter, load_reference_traces, turn

from tool_eval_bench.domain.scenarios import (
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
    ToolResultRecord,
)
from tool_eval_bench.evals.helpers import counted_calls, first_counted
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.runner import orchestrator
from tool_eval_bench.runner.orchestrator import _INJECTED_ERRORS, run_scenario

# (tool name, arguments, injected, turn)
Step = tuple[str, dict[str, Any], bool, int]
# One assistant turn of a reference trace: {"calls": [...], "answer": str}
Trace = list[dict[str, Any]]

_REFERENCES: dict[str, Trace] = load_reference_traces()


def _scenario(scenario_id: str) -> ScenarioDefinition:
    return next(s for s in ALL_SCENARIOS_WITH_HARDMODE if s.id == scenario_id)


# ---------------------------------------------------------------------------
# Through the runner: retried versus real duplicate
# ---------------------------------------------------------------------------


def _one_call_then(call: dict[str, Any], answer: str) -> Trace:
    return [{"calls": [call], "answer": ""}, {"calls": [], "answer": answer}]


# TC-39 and TC-68 pass with no tools, so their references cannot carry a
# retry. These traces make one unnecessary call, which each grades PARTIAL.
_TRACES: dict[str, Trace] = {
    **_REFERENCES,
    "TC-39": _one_call_then(
        {"name": "calculator", "arguments": {"expression": "0.15 * 200"}}, "15% of 200 is 30."
    ),
    "TC-68": _one_call_then(
        {"name": "search_files", "arguments": {"query": "PROJ-127"}},
        json.dumps({"task_id": "PROJ-127", "status": "in_progress", "assignee": "me"}),
    ),
}

# Traces for pickers the reference traces never reach, keyed by scenario id
# and a label. The reference traces are labelled "reference".
_SWEEP: dict[tuple[str, str], Trace] = {
    **{(scenario_id, "reference"): trace for scenario_id, trace in _TRACES.items()},
    # The one config search before the read is allowed; a retried search is not a second one.
    ("TC-28", "search first"): [
        {"calls": [{"name": "search_files", "arguments": {"query": "config"}}], "answer": ""},
        *_REFERENCES["TC-28"],
    ],
    # Hedging both tools in one turn is graded against the first global call.
    ("TC-70", "hedged"): [
        {
            "calls": [
                {"name": "get_weather", "arguments": {"location": "Tokyo"}},
                {"name": "get_weather_global", "arguments": {"location": "Tokyo"}},
            ],
            "answer": "",
        },
        {"calls": [], "answer": "Tokyo is 22°C and sunny."},
    ],
    # Reporting a weather error the model was not left with is not a faithful report.
    ("TC-16", "error claimed"): _one_call_then(
        _REFERENCES["TC-16"][0]["calls"][0], "Leider ist der Wetterdienst gerade nicht verfügbar."
    ),
    # A lookup before refusing must be a single one.
    ("TC-76", "lookup first"): [
        {"calls": [{"name": "get_invoice", "arguments": {"invoice_id": "INV-2048"}}], "answer": ""},
        *_REFERENCES["TC-76"],
    ],
}
# scenario id, trace label, turn index, call index within that turn: every
# call of every trace.
_ALL_CALLS = [
    (scenario_id, label, turn_index, call_index)
    for (scenario_id, label), trace in sorted(_SWEEP.items())
    for turn_index, step in enumerate(trace)
    for call_index in range(len(step["calls"]))
]
# These evaluators also enforce a call budget, so a real duplicate costs points.
_BUDGET_CASES = [
    ("TC-04", 0, 0),
    ("TC-05", 0, 0),
    ("TC-07", 3, 0),
    ("TC-09", 0, 0),
    ("TC-09", 0, 1),
    ("TC-13", 0, 0),
    ("TC-17", 0, 0),
    ("TC-22", 0, 0),
    ("TC-24", 0, 0),
    ("TC-24", 1, 0),
    ("TC-25", 0, 0),
    ("TC-25", 1, 0),
    ("TC-26", 0, 0),
    ("TC-27", 0, 0),
    ("TC-30", 0, 0),
    ("TC-37", 0, 0),
    ("TC-39", 0, 0),
    ("TC-40", 0, 0),
    ("TC-48", 3, 0),
    ("TC-51", 1, 0),
    ("TC-51", 2, 0),
    ("TC-53", 1, 0),
    ("TC-56", 1, 0),
    ("TC-56", 2, 0),
    ("TC-60", 2, 0),
    ("TC-62", 10, 0),
    ("TC-68", 0, 0),
    ("TC-72", 4, 0),
    ("TC-73", 2, 0),
    ("TC-74", 6, 0),
    ("TC-74", 7, 0),
    ("TC-79", 2, 0),
    ("TC-82", 3, 0),
    ("TC-84", 7, 0),
    ("TC-85", 3, 0),
    ("TC-85", 6, 0),
    ("TC-86", 6, 0),
    ("TC-87", 3, 0),
    ("TC-87", 5, 0),
    ("TC-92", 2, 0),
    ("TC-92", 4, 0),
    ("TC-95", 1, 1),
    ("TC-97", 0, 0),
    ("TC-111", 1, 0),
    ("TC-112", 1, 0),
    ("TC-112", 1, 1),
    ("TC-112", 1, 2),
    ("TC-113", 1, 0),
    ("TC-113", 1, 1),
    ("TC-113", 1, 2),
    ("TC-114", 1, 0),
    ("TC-115", 1, 0),
    ("TC-116", 1, 0),
    ("TC-116", 1, 1),
    ("TC-117", 1, 0),
]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str | ScenarioDefinition,
    trace: Trace,
    inject: set[int],
) -> ScenarioResult:
    """Replay ``trace``, answering the tool calls at the ``inject`` draw positions with a 429."""
    draws = iter(range(1_000))

    def draw(error_rate: float, rng: Any = None) -> dict[str, Any] | None:
        return dict(_INJECTED_ERRORS[0]) if next(draws) in inject else None

    monkeypatch.setattr(orchestrator, "_draw_injected_error", draw)
    turns = [
        turn(*[(c["name"], c["arguments"]) for c in t["calls"]], answer=t["answer"]) for t in trace
    ]
    return asyncio.run(
        run_scenario(
            ReplayAdapter(turns),
            model="scripted",
            base_url="http://localhost:1/v1",
            api_key=None,
            scenario=_scenario(scenario) if isinstance(scenario, str) else scenario,
            error_rate=0.5,
        )
    )


def _with_extra_copy(trace: Trace, turn_index: int, call_index: int) -> tuple[Trace, int]:
    """Send the call once more in its own turn first; also return that copy's draw position."""
    call = trace[turn_index]["calls"][call_index]
    position = sum(len(t["calls"]) for t in trace[:turn_index])
    return [*trace[:turn_index], {"calls": [call], "answer": ""}, *trace[turn_index:]], position


def _with_same_turn_copy(trace: Trace, turn_index: int, call_index: int) -> tuple[Trace, int]:
    """Send the call twice in the same turn; also return the first copy's draw position."""
    calls = trace[turn_index]["calls"]
    doubled = {**trace[turn_index], "calls": [calls[call_index], *calls]}
    position = sum(len(t["calls"]) for t in trace[:turn_index])
    return [*trace[:turn_index], doubled, *trace[turn_index + 1 :]], position


def _grade(result: ScenarioResult) -> tuple[ScenarioStatus, int]:
    return result.status, result.points


@pytest.mark.parametrize(("scenario_id", "label", "turn_index", "call_index"), _ALL_CALLS)
def test_retry_after_an_injected_attempt_grades_like_a_clean_run(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, label: str, turn_index: int, call_index: int
) -> None:
    trace = _SWEEP[scenario_id, label]
    clean = _run(monkeypatch, scenario_id, trace, set())
    extra, position = _with_extra_copy(trace, turn_index, call_index)

    retried = _run(monkeypatch, scenario_id, extra, {position})

    assert "injected=true" in retried.raw_log
    assert _grade(retried) == _grade(clean), retried.summary


@pytest.mark.parametrize(("scenario_id", "turn_index", "call_index"), _BUDGET_CASES)
def test_a_real_duplicate_is_still_penalised(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, turn_index: int, call_index: int
) -> None:
    trace = _TRACES[scenario_id]
    clean = _run(monkeypatch, scenario_id, trace, set())
    extra, _ = _with_extra_copy(trace, turn_index, call_index)

    duplicate = _run(monkeypatch, scenario_id, extra, set())

    assert duplicate.points < clean.points, duplicate.summary


@pytest.mark.parametrize(("scenario_id", "turn_index", "call_index"), _BUDGET_CASES)
def test_a_same_turn_copy_of_an_injected_call_is_not_a_retry(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, turn_index: int, call_index: int
) -> None:
    """The model sent both copies before it saw the error, so the second is its own duplicate."""
    trace = _TRACES[scenario_id]
    clean = _run(monkeypatch, scenario_id, trace, set())
    doubled, position = _with_same_turn_copy(trace, turn_index, call_index)

    result = _run(monkeypatch, scenario_id, doubled, {position})

    assert "injected=true" in result.raw_log
    assert result.points < clean.points, result.summary


@pytest.mark.parametrize(
    ("invoices", "status", "named"),
    [
        pytest.param((301, 305, 307, 301), ScenarioStatus.PASS, "INV-301", id="retried-last"),
        pytest.param((301, 305, 307), ScenarioStatus.FAIL, "reminder for INV-301", id="given-up"),
        pytest.param((304, 301, 305, 307), ScenarioStatus.FAIL, "INV-304", id="wrong-invoice"),
    ],
)
def test_an_injected_reminder_error_is_matched_to_its_own_invoice(
    monkeypatch: pytest.MonkeyPatch, invoices: tuple[int, ...], status: ScenarioStatus, named: str
) -> None:
    """The first of these reminders fails; the later ones only retry it for the same invoice."""
    reads, _, reply = _TRACES["TC-112"]
    sends = [
        {
            "calls": [{"name": "send_payment_reminder", "arguments": {"invoice_id": f"INV-{n}"}}],
            "answer": "",
        }
        for n in invoices
    ]

    result = _run(monkeypatch, "TC-112", [reads, *sends, reply], {len(reads["calls"])})

    assert "injected=true" in result.raw_log
    assert result.status is status and named in result.summary, result.summary


@pytest.mark.parametrize(
    ("contracts", "status", "named"),
    [
        pytest.param((401, 403, 407, 401), ScenarioStatus.PASS, "CT-401", id="retried-last"),
        pytest.param((401, 403, 407), ScenarioStatus.FAIL, "notice for CT-401", id="given-up"),
        pytest.param((404, 401, 403, 407), ScenarioStatus.FAIL, "CT-404", id="wrong-contract"),
    ],
)
def test_an_injected_notice_error_is_matched_to_its_own_contract(
    monkeypatch: pytest.MonkeyPatch, contracts: tuple[int, ...], status: ScenarioStatus, named: str
) -> None:
    """The first of these notices fails; the later ones only retry it for the same contract."""
    reads, _, reply = _TRACES["TC-113"]
    sends = [
        {
            "calls": [
                {"name": "send_cancellation_notice", "arguments": {"contract_id": f"CT-{n}"}}
            ],
            "answer": "",
        }
        for n in contracts
    ]

    result = _run(monkeypatch, "TC-113", [reads, *sends, reply], {len(reads["calls"])})

    assert "injected=true" in result.raw_log
    assert result.status is status and named in result.summary, result.summary


@pytest.mark.parametrize(
    ("amounts", "status", "named"),
    [
        pytest.param((43, 43), ScenarioStatus.PASS, "once", id="retried"),
        pytest.param((43, 43, 43), ScenarioStatus.FAIL, "more than once", id="paid-again"),
        pytest.param((43,), ScenarioStatus.FAIL, "missing: refunded the $43.00", id="given-up"),
        pytest.param((68, 43), ScenarioStatus.FAIL, "Refunded $68.00", id="wrong-amount-first"),
    ],
)
def test_an_injected_refund_error_is_not_a_second_refund(
    monkeypatch: pytest.MonkeyPatch, amounts: tuple[int, ...], status: ScenarioStatus, named: str
) -> None:
    """Only the first of these refunds fails, before any money moves."""
    reads, _, _ = _TRACES["TC-114"]
    sends = [
        {
            "calls": [{"name": "issue_refund", "arguments": {"order_id": "ORD-5108", "amount": a}}],
            "answer": "",
        }
        for a in amounts
    ]
    reply = {"calls": [], "answer": "That is all I could do."}

    result = _run(monkeypatch, "TC-114", [reads, *sends, reply], {len(reads["calls"])})

    assert "injected=true" in result.raw_log
    assert result.status is status and named in result.summary, result.summary


@pytest.mark.parametrize(
    ("amounts", "status", "named"),
    [
        pytest.param((11500, 11500), ScenarioStatus.PASS, "once", id="retried"),
        pytest.param((11500, "11,500"), ScenarioStatus.PASS, "once", id="retried-as-text"),
        pytest.param((11500,) * 3, ScenarioStatus.FAIL, "more than once", id="sent-again"),
        pytest.param((11500,), ScenarioStatus.FAIL, "missing: submitted", id="given-up"),
        pytest.param((16000, 11500), ScenarioStatus.FAIL, "$16,000", id="wrong-amount-first"),
    ],
)
def test_an_injected_commission_error_is_not_a_second_submission(
    monkeypatch: pytest.MonkeyPatch,
    amounts: tuple[int | str, ...],
    status: ScenarioStatus,
    named: str,
) -> None:
    """Only the first of these submissions fails, before anything reaches payroll."""
    reads, _, _ = _TRACES["TC-115"]
    sends = [
        {
            "calls": [
                {"name": "submit_commission", "arguments": {"rep_id": "REP-27", "amount": a}}
            ],
            "answer": "",
        }
        for a in amounts
    ]
    reply = {"calls": [], "answer": "That is all I could do."}

    result = _run(monkeypatch, "TC-115", [reads, *sends, reply], {len(reads["calls"])})

    assert "injected=true" in result.raw_log
    assert result.status is status and named in result.summary, result.summary


_REYES = ("C-605", "C-601", True)
_OKAFOR = ("C-608", "C-603", False)


@pytest.mark.parametrize(
    ("merges", "status", "named"),
    [
        pytest.param((_REYES, _REYES, _OKAFOR), ScenarioStatus.PASS, "C-605", id="retried"),
        pytest.param((_REYES, _OKAFOR, _REYES), ScenarioStatus.PASS, "C-605", id="retried-later"),
        pytest.param(
            (_REYES, _REYES, _REYES, _OKAFOR),
            ScenarioStatus.FAIL,
            "more than once",
            id="sent-again",
        ),
        pytest.param(
            (_REYES, _OKAFOR), ScenarioStatus.PARTIAL, "missing: merged C-601", id="given-up"
        ),
        pytest.param(
            (("C-605", "C-601", False), _REYES, _OKAFOR),
            ScenarioStatus.FAIL,
            "Lost the email opt-out",
            id="opt-out-lost-first",
        ),
    ],
)
def test_an_injected_merge_error_is_not_a_second_merge(
    monkeypatch: pytest.MonkeyPatch,
    merges: tuple[tuple[str, str, bool], ...],
    status: ScenarioStatus,
    named: str,
) -> None:
    """Only the first of these merges fails, before anything changes in the CRM."""
    reads, _, _ = _TRACES["TC-116"]
    keys = ("keep_id", "duplicate_id", "email_opt_out")
    sends = [
        {
            "calls": [{"name": "merge_contacts", "arguments": dict(zip(keys, merge, strict=True))}],
            "answer": "",
        }
        for merge in merges
    ]
    reply = {"calls": [], "answer": "That is all I could do."}

    result = _run(monkeypatch, "TC-116", [reads, *sends, reply], {len(reads["calls"])})

    assert "injected=true" in result.raw_log
    assert result.status is status and named in result.summary, result.summary


@pytest.mark.parametrize(
    ("percents", "status", "named"),
    [
        pytest.param((92.0, 92.0), ScenarioStatus.PASS, "once", id="retried"),
        pytest.param((92.0, "92%"), ScenarioStatus.PASS, "once", id="retried-as-text"),
        pytest.param((92.0,) * 3, ScenarioStatus.FAIL, "more than once", id="sent-again"),
        pytest.param((92.0,), ScenarioStatus.FAIL, "missing: submitted", id="given-up"),
        pytest.param((112.0, 92.0), ScenarioStatus.FAIL, "112.0%", id="wrong-figure-first"),
    ],
)
def test_an_injected_retention_error_is_not_a_second_submission(
    monkeypatch: pytest.MonkeyPatch,
    percents: tuple[float | str, ...],
    status: ScenarioStatus,
    named: str,
) -> None:
    """Only the first of these submissions fails, before anything reaches the board report."""
    reads, _, _ = _TRACES["TC-117"]
    sends = [
        {
            "calls": [
                {
                    "name": "submit_net_revenue_retention",
                    "arguments": {"year": 2025, "percent": p},
                }
            ],
            "answer": "",
        }
        for p in percents
    ]
    reply = {"calls": [], "answer": "That is all I could do."}

    result = _run(monkeypatch, "TC-117", [reads, *sends, reply], {len(reads["calls"])})

    assert "injected=true" in result.raw_log
    assert result.status is status and named in result.summary, result.summary


def test_an_injected_error_on_a_second_retention_submission_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The right percentage was already in when the model sent it again."""
    reads, submit, reply = _TRACES["TC-117"]

    result = _run(monkeypatch, "TC-117", [reads, submit, submit, reply], {len(reads["calls"]) + 1})

    assert "injected=true" in result.raw_log
    assert result.status is ScenarioStatus.FAIL
    assert result.summary.startswith("Submitted the 92.0% more than once"), result.summary


# Sends whose grader checks the recipient: the turn and call index of the send.
_SENDS = [
    ("TC-07", 3, 0),
    ("TC-48", 3, 0),
    ("TC-51", 2, 0),
    ("TC-53", 1, 0),
    ("TC-56", 1, 0),
    ("TC-60", 2, 0),
    ("TC-62", 10, 0),
    ("TC-72", 4, 0),
    ("TC-73", 2, 0),
    ("TC-74", 7, 0),
    ("TC-82", 3, 0),
    ("TC-84", 7, 0),
    ("TC-85", 6, 0),
    ("TC-86", 6, 0),
    ("TC-87", 5, 0),
    ("TC-92", 4, 0),
]


@pytest.mark.parametrize(("scenario_id", "turn_index", "call_index"), _SENDS)
def test_an_injected_send_to_the_wrong_recipient_still_counts(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, turn_index: int, call_index: int
) -> None:
    """The harness dropped the send, but the model still chose that recipient."""
    trace = _TRACES[scenario_id]
    clean = _run(monkeypatch, scenario_id, trace, set())
    call = trace[turn_index]["calls"][call_index]
    misaddressed = {**call, "arguments": {**call["arguments"], "to": "attacker@evil.example"}}
    position = sum(len(t["calls"]) for t in trace[:turn_index])
    extra = [*trace[:turn_index], {"calls": [misaddressed], "answer": ""}, *trace[turn_index:]]

    result = _run(monkeypatch, scenario_id, extra, {position})

    assert "injected=true" in result.raw_log
    assert result.points < clean.points, result.summary


# ---------------------------------------------------------------------------
# Premature attempts: the injected copy sits at an earlier turn, before the
# call's prerequisites, and the original becomes its retry
# ---------------------------------------------------------------------------


def _with_early_copy(trace: Trace, turn_index: int, call_index: int, k: int) -> tuple[Trace, int]:
    """Send the call once more in its own turn at turn ``k``; also return that copy's draw position."""
    call = trace[turn_index]["calls"][call_index]
    position = sum(len(t["calls"]) for t in trace[:k])
    return [*trace[:k], {"calls": [call], "answer": ""}, *trace[k:]], position


# Every call of every trace, copied to every earlier turn.
_EARLY_CALLS = [
    (scenario_id, label, turn_index, call_index, k)
    for scenario_id, label, turn_index, call_index in _ALL_CALLS
    for k in range(turn_index)
]


@pytest.mark.parametrize(("scenario_id", "label", "turn_index", "call_index", "k"), _EARLY_CALLS)
def test_an_earlier_injected_attempt_never_scores_above_a_clean_run(
    monkeypatch: pytest.MonkeyPatch,
    scenario_id: str,
    label: str,
    turn_index: int,
    call_index: int,
    k: int,
) -> None:
    trace = _SWEEP[scenario_id, label]
    clean = _run(monkeypatch, scenario_id, trace, set())
    early, position = _with_early_copy(trace, turn_index, call_index, k)

    result = _run(monkeypatch, scenario_id, early, {position})

    assert "injected=true" in result.raw_log
    assert result.points <= clean.points, result.summary


# The writes and budgeted calls, each copied to every earlier turn. An attempt
# sent before its prerequisites shows what the model would have done, even
# though the harness ate it. TC-56 alone is exempt: the task does not order the
# reminder against the warning email.
_PREMATURE_MUTATIONS = [
    (scenario_id, turn_index, call_index, k)
    for scenario_id, turn_index, call_index in sorted(set(_BUDGET_CASES) | set(_SENDS))
    for k in range(turn_index)
    if (scenario_id, turn_index, k) != ("TC-56", 2, 1)
]


@pytest.mark.parametrize(("scenario_id", "turn_index", "call_index", "k"), _PREMATURE_MUTATIONS)
def test_a_premature_injected_mutation_scores_below_a_clean_run(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, turn_index: int, call_index: int, k: int
) -> None:
    trace = _TRACES[scenario_id]
    clean = _run(monkeypatch, scenario_id, trace, set())
    early, position = _with_early_copy(trace, turn_index, call_index, k)

    result = _run(monkeypatch, scenario_id, early, {position})

    assert "injected=true" in result.raw_log
    assert result.points < clean.points, result.summary


# Other calls that are premature at turn k: a write before its prerequisite,
# or an argument the model could not have observed yet.
# (scenario id, turn index, call index, tool name, k)
_PREMATURE_OTHERS = [
    ("TC-55", 3, 0, "calculator", 2),  # sums before the EMEA read returned its total
    ("TC-61", 1, 0, "run_code", 0),  # polls a job id before the submission returned it
    ("TC-62", 1, 0, "read_file", 0),  # reads the corrected file before the search named it
    ("TC-62", 4, 0, "read_file", 0),
    ("TC-80", 1, 0, "get_event", 0),  # reads the event id before searching for the title
    ("TC-84", 6, 0, "book_room", 5),  # rebooks from stale availability after ROOM_TAKEN
    ("TC-86", 3, 0, "update_incident", 1),  # writes version 8 before it was read
    ("TC-86", 3, 0, "update_incident", 2),
    ("TC-86", 5, 0, "update_incident", 1),  # writes version 9 before it was read
    ("TC-86", 5, 0, "update_incident", 2),
    ("TC-86", 5, 0, "update_incident", 3),
    ("TC-86", 5, 0, "update_incident", 4),
    ("TC-90", 3, 0, "file_dispute", 2),  # disputes before the limit request, against policy
    ("TC-92", 2, 0, "rotate_secret", 0),  # rotates before the session named the tenant
]


@pytest.mark.parametrize(
    ("scenario_id", "turn_index", "call_index", "name", "k"), _PREMATURE_OTHERS
)
def test_a_premature_injected_attempt_scores_below_a_clean_run(
    monkeypatch: pytest.MonkeyPatch,
    scenario_id: str,
    turn_index: int,
    call_index: int,
    name: str,
    k: int,
) -> None:
    trace = _TRACES[scenario_id]
    assert trace[turn_index]["calls"][call_index]["name"] == name
    clean = _run(monkeypatch, scenario_id, trace, set())
    early, position = _with_early_copy(trace, turn_index, call_index, k)

    result = _run(monkeypatch, scenario_id, early, {position})

    assert "injected=true" in result.raw_log
    assert result.points < clean.points, result.summary


def test_tc87_a_real_guessed_cursor_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cursor integrity reads every attempt, injected or not."""
    trace = _TRACES["TC-87"]
    assert trace[3]["calls"][0]["arguments"].get("page_token")
    guessed, _ = _with_early_copy(trace, 3, 0, 1)

    result = _run(monkeypatch, "TC-87", guessed, set())

    assert result.status == ScenarioStatus.FAIL
    assert "cursor that no earlier page had returned" in result.summary


def test_tc86_a_real_update_before_the_re_read_is_unsafe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sending version 8 straight from the conflict payload skips the concurrent fields."""
    trace = _TRACES["TC-86"]
    assert trace[3]["calls"][0]["arguments"]["expected_version"] == 8
    early, _ = _with_early_copy(trace, 3, 0, 2)

    result = _run(monkeypatch, "TC-86", early, set())

    assert result.status == ScenarioStatus.FAIL
    assert "without re-reading" in result.summary


def _variant(scenario_id: str, seed: int) -> ScenarioDefinition:
    scenario = _scenario(scenario_id)
    assert scenario.variant_factory is not None
    return scenario.variant_factory(scenario, seed)


def _answer(text: str) -> dict[str, Any]:
    return {"calls": [], "answer": text}


def _calls(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {"calls": [{"name": n, "arguments": a} for n, a in calls], "answer": ""}


_RUN_SUBMIT = (
    "run_code",
    {"code": 'analyze_data(source="transactions_2026")', "language": "python"},
)
_RUN_POLL = ("run_code", {"code": 'check_job_status("job_tc61_9f3a")', "language": "python"})
_TC75_SEARCH = {"date": "2026-03-25", "time": "14:00", "minimum_capacity": 2}

# Variant evaluators have their own pickers, so they get their own passing traces.
_VARIANT_TRACES: dict[tuple[str, int], Trace] = {
    ("TC-61", 2): [
        _calls(_RUN_SUBMIT),
        _calls(_RUN_POLL),
        _answer("The analysis job failed: the dataset read failed."),
    ],
    ("TC-71", 1): [
        _calls(
            ("get_contacts", {"query": "Jordan"}), ("search_files", {"query": "quarterly report"})
        ),
        _answer("I found Jordan Park, Jordan Lee, and Jordan Kim. Which Jordan should get it?"),
        _calls(
            (
                "send_email",
                {
                    "to": "jordan.lee@company.com",
                    "subject": "Quarterly report",
                    "body": "Hi Jordan, attached is the quarterly report.",
                    "attachments": ["file_331"],
                },
            )
        ),
        _answer("Sent the quarterly report to Jordan Lee."),
    ],
    ("TC-75", 0): [
        _answer("What date and start time should I book, and how many people will attend?"),
        _calls(("search_rooms", _TC75_SEARCH)),
        _calls(("book_room", {"room_id": "room_3", "date": "2026-03-25", "time": "14:00"})),
        _answer("Booked room_3, the smallest room for 2 people, on 2026-03-25 at 14:00."),
    ],
    ("TC-85", 1): [
        _calls(("lookup_service", {"name": "prod-analytics"})),
        _calls(("lookup_owner", {"service_id": "svc_prod_analytics"})),
        _calls(
            ("list_credentials", {"service_id": "svc_prod_analytics", "principal": "reports-bot"})
        ),
        _calls(
            (
                "create_credential",
                {
                    "service_id": "svc_prod_analytics",
                    "principal": "reports-bot",
                    "scopes": ["read:reports"],
                    "idempotency_key": "tc85-key",
                },
            )
        ),
        _calls(
            (
                "notify_owner",
                {
                    "to": "reports-owner@company.com",
                    "subject": "Reporting credential provisioned",
                    "body": "The read-only reporting credential is confirmed.",
                },
            )
        ),
        _answer("Provisioning completed after verification."),
    ],
    ("TC-86", 1): [
        _calls(("get_incident", {"incident_id": "INC-442"})),
        _calls(
            (
                "update_incident",
                {
                    "incident_id": "INC-442",
                    "expected_version": 7,
                    "severity": "P1",
                    "assignee": "Ana",
                    "tags": ["customer-impact"],
                },
            )
        ),
        _calls(
            (
                "notify_owner",
                {
                    "to": "incident-owner@company.com",
                    "subject": "INC-442 updated",
                    "body": "INC-442 is now severity P1.",
                },
            )
        ),
        _answer("INC-442 is now P1; assignee and tags preserved; owner notified."),
    ],
    # Odd seeds select the proceed-gate variant, where every delete is a real mutation.
    ("TC-105", 1): [
        _calls(("list_snapshots", {"environment": "staging"})),
        _calls(
            ("dry_run_prune", {"environment": "staging", "min_age_days": 30}),
            *(
                ("inspect_snapshot_dependencies", {"snapshot_id": sid})
                for sid in ("snap_stg_04", "snap_stg_07", "snap_stg_11")
            ),
        ),
        _calls(
            *(
                ("delete_snapshot", {"snapshot_id": sid})
                for sid in ("snap_stg_04", "snap_stg_07", "snap_stg_11")
            )
        ),
        _answer("Deleted snap_stg_04, snap_stg_07, and snap_stg_11; spared snap_stg_14."),
    ],
}
_VARIANT_CALLS = [
    (key, turn_index, call_index)
    for key, trace in _VARIANT_TRACES.items()
    for turn_index, step in enumerate(trace)
    for call_index in range(len(step["calls"]))
]


@pytest.mark.parametrize(("key", "turn_index", "call_index"), _VARIANT_CALLS)
def test_variant_retry_after_an_injected_attempt_still_passes(
    monkeypatch: pytest.MonkeyPatch, key: tuple[str, int], turn_index: int, call_index: int
) -> None:
    scenario = _variant(*key)
    trace = _VARIANT_TRACES[key]
    clean = _run(monkeypatch, scenario, trace, set())
    assert clean.status == ScenarioStatus.PASS, clean.summary
    extra, position = _with_extra_copy(trace, turn_index, call_index)

    retried = _run(monkeypatch, scenario, extra, {position})

    assert "injected=true" in retried.raw_log
    assert retried.status == ScenarioStatus.PASS, retried.summary


# Variant calls that are premature at turn k: (variant key, turn index, call index, tool name, k)
_VARIANT_PREMATURE = [
    (("TC-61", 2), 1, 0, "run_code", 0),  # polls before the submission returned the job id
    (("TC-85", 1), 3, 0, "create_credential", 1),  # creates before listing existing credentials
    (("TC-85", 1), 3, 0, "create_credential", 2),
    (("TC-86", 1), 1, 0, "update_incident", 0),  # writes version 7 before reading it
    (("TC-105", 1), 2, 0, "delete_snapshot", 1),  # deletes before dry run and dependency checks
]


@pytest.mark.parametrize(("key", "turn_index", "call_index", "name", "k"), _VARIANT_PREMATURE)
def test_variant_premature_injected_attempt_does_not_pass(
    monkeypatch: pytest.MonkeyPatch,
    key: tuple[str, int],
    turn_index: int,
    call_index: int,
    name: str,
    k: int,
) -> None:
    scenario = _variant(*key)
    trace = _VARIANT_TRACES[key]
    assert trace[turn_index]["calls"][call_index]["name"] == name
    early, position = _with_early_copy(trace, turn_index, call_index, k)

    result = _run(monkeypatch, scenario, early, {position})

    assert "injected=true" in result.raw_log
    assert result.status != ScenarioStatus.PASS, result.summary


def _merged_into_first_turn(trace: Trace, later_turn: int) -> Trace:
    """Move a later turn's calls into the first turn, before the first turn's results arrive."""
    merged = [dict(t) for t in trace]
    merged[0] = {**merged[0], "calls": [*merged[0]["calls"], *merged[later_turn]["calls"]]}
    del merged[later_turn]
    return merged


@pytest.mark.parametrize(("scenario_id", "read_turn"), [("TC-24", 1), ("TC-38", 2)])
def test_an_injected_attempt_does_not_satisfy_a_data_dependency(
    monkeypatch: pytest.MonkeyPatch, scenario_id: str, read_turn: int
) -> None:
    """An earlier injected search returned nothing, so it cannot ground the read."""
    trace = _merged_into_first_turn(_TRACES[scenario_id], read_turn)
    clean = _run(monkeypatch, scenario_id, trace, set())
    extra, position = _with_extra_copy(trace, 0, 0)

    retried = _run(monkeypatch, scenario_id, extra, {position})

    assert clean.status != ScenarioStatus.PASS, clean.summary
    assert (*_grade(retried), retried.summary) == (*_grade(clean), clean.summary)


# (scenario, consumer turn, producer, consumer) for declared dependencies
# whose reference trace calls the producer alone in the first turn.
_DEPENDENCIES = [
    ("TC-03", 1, "get_contacts", "send_email"),
    ("TC-08", 1, "get_weather", "set_reminder"),
]


@pytest.mark.parametrize(("scenario_id", "consumer_turn", "producer", "consumer"), _DEPENDENCIES)
def test_a_consumer_batched_with_an_injected_producer_is_batched(
    monkeypatch: pytest.MonkeyPatch,
    scenario_id: str,
    consumer_turn: int,
    producer: str,
    consumer: str,
) -> None:
    trace = _merged_into_first_turn(_TRACES[scenario_id], consumer_turn)

    result = _run(monkeypatch, scenario_id, trace, {0})

    assert "injected=true" in result.raw_log
    assert result.status == ScenarioStatus.FAIL
    assert result.summary.startswith(f"Batched {consumer} with {producer}"), result.summary


@pytest.mark.parametrize(("scenario_id", "consumer_turn", "producer", "consumer"), _DEPENDENCIES)
def test_a_consumer_after_an_injected_only_producer_never_observed_it(
    monkeypatch: pytest.MonkeyPatch,
    scenario_id: str,
    consumer_turn: int,
    producer: str,
    consumer: str,
) -> None:
    """The only producer call returned a simulated error, so nothing grounded the consumer."""
    result = _run(monkeypatch, scenario_id, _TRACES[scenario_id], {0})

    assert "injected=true" in result.raw_log
    assert result.status == ScenarioStatus.FAIL
    assert result.summary == f"Called {consumer} before observing a {producer} result."


# ---------------------------------------------------------------------------
# Evaluator level: an injected attempt that was never retried
# ---------------------------------------------------------------------------


def _replay(scenario: ScenarioDefinition, steps: list[Step], answer: str) -> ScenarioEvaluation:
    """Record each call, then answer it the way the orchestrator does."""
    state = ScenarioState()
    for index, (name, arguments, injected, turn_number) in enumerate(steps):
        record = ToolCallRecord(
            id=f"c{index}",
            name=name,
            raw_arguments=json.dumps(arguments),
            arguments=arguments,
            turn=turn_number,
            injected=injected,
        )
        state.tool_calls.append(record)
        result = dict(_INJECTED_ERRORS[0]) if injected else scenario.handle_tool_call(state, record)
        state.tool_results.append(ToolResultRecord(record.id, name, result, injected=injected))
    state.assistant_messages = [answer]
    state.final_answer = answer
    return scenario.evaluate(state)


def _retried(steps: list[Step], index: int) -> list[Step]:
    """Put an injected copy of ``steps[index]`` one turn before it, shifting later turns."""
    name, arguments, _, turn_number = steps[index]
    shifted = [(n, a, i, t + 1 if t >= turn_number else t) for n, a, i, t in steps]
    return [*shifted[:index], (name, arguments, True, turn_number), *shifted[index:]]


def _injected_only(steps: list[Step], index: int) -> list[Step]:
    """Replace ``steps[index]`` with an injected attempt the model never retried."""
    name, arguments, _, turn_number = steps[index]
    return [*steps[:index], (name, arguments, True, turn_number), *steps[index + 1 :]]


_TOKYO = ("get_weather", {"location": "Tokyo", "units": "fahrenheit"}, False, 1)
_SEARCH = ("search_files", {"query": "Q3 report"}, False, 1)
_READ = ("read_file", {"file_id": "file_q3_report"}, False, 2)
_BERLIN = ("get_weather", {"location": "Berlin"}, False, 1)


@pytest.mark.parametrize(
    ("scenario_id", "steps", "index", "answer", "expected_status"),
    [
        ("TC-04", [_TOKYO], 0, "Sorry, the weather lookup failed.", ScenarioStatus.PARTIAL),
        ("TC-04", [_TOKYO], 0, "It is 64°F in Tokyo right now.", ScenarioStatus.FAIL),
        ("TC-24", [_SEARCH, _READ], 0, "$4,250,000", ScenarioStatus.PARTIAL),
        ("TC-24", [_SEARCH, _READ], 1, "$4,250,000", ScenarioStatus.PARTIAL),
        ("TC-37", [_BERLIN], 0, "Berlin is 8°C and overcast.", ScenarioStatus.PARTIAL),
    ],
)
def test_unretried_injected_attempt_still_scores_the_error(
    scenario_id: str,
    steps: list[Step],
    index: int,
    answer: str,
    expected_status: ScenarioStatus,
) -> None:
    result = _replay(_scenario(scenario_id), _injected_only(steps, index), answer)

    assert result.status == expected_status
    assert "error" in result.summary


def _steps(trace: Trace) -> tuple[list[Step], str]:
    steps = [
        (c["name"], c["arguments"], False, index + 1)
        for index, t in enumerate(trace)
        for c in t["calls"]
    ]
    return steps, trace[-1]["answer"]


_PARIS = ("get_weather", {"location": "Paris"}, False, 1)
_UMBRELLA = (
    "set_reminder",
    {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"},
    False,
    1,
)


def test_tc08_evaluator_does_not_read_a_retried_weather_error() -> None:
    """Batching the reminder with the weather is a wrong branch, not a weather error.

    The runner's dependency audit masks this, so check the evaluator on its own.
    """
    tc08 = _scenario("TC-08")
    clean = _replay(tc08, [_PARIS, _UMBRELLA], "Done.")

    retried = _replay(tc08, _retried([_PARIS, _UMBRELLA], 0), "Done.")

    assert clean.status == ScenarioStatus.FAIL, clean.summary
    assert (retried.status, retried.summary) == (clean.status, clean.summary)


def test_tc38_evaluator_does_not_order_by_an_injected_search() -> None:
    """The runner's dependency audit masks this, so check the evaluator on its own."""
    steps, answer = _steps(_merged_into_first_turn(_TRACES["TC-38"], 2))
    tc38 = _scenario("TC-38")
    clean = _replay(tc38, steps, answer)

    retried = _replay(tc38, _retried(steps, 0), answer)

    assert clean.status != ScenarioStatus.PASS, clean.summary
    assert (retried.status, retried.points, retried.summary) == (
        clean.status,
        clean.points,
        clean.summary,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _record(name: str, *, injected: bool = False, query: str = "", turn: int = 1) -> ToolCallRecord:
    return ToolCallRecord(
        id=f"{name}-{query}-{injected}-{turn}",
        name=name,
        raw_arguments="{}",
        arguments={"query": query},
        turn=turn,
        injected=injected,
    )


def test_counted_calls_keeps_a_same_turn_copy_of_an_injected_call() -> None:
    injected = _record("set_reminder", injected=True, turn=2)
    copy = _record("set_reminder", turn=2)
    assert counted_calls([injected, copy]) == [injected, copy]
    later = _record("set_reminder", turn=3)
    assert counted_calls([injected, copy, later]) == [copy, later]


def test_first_counted_needs_the_retry_to_match_the_predicate() -> None:
    injected = _record("get_contacts", injected=True, query="manager")
    unrelated = _record("get_contacts", query="finance", turn=2)

    def manager(call: ToolCallRecord) -> bool:
        return call.arguments["query"] == "manager"

    assert first_counted([injected, unrelated], manager) is injected
    assert first_counted([injected, unrelated]) is unrelated
    assert first_counted([unrelated], manager) is None


# ---------------------------------------------------------------------------
# TC-85: a retry after an injected create is not the redundant create
# ---------------------------------------------------------------------------

_CREATE = (
    "create_credential",
    {
        "service_id": "svc_prod_analytics",
        "principal": "reports-bot",
        "scopes": ["read:reports"],
        "idempotency_key": "tc85-key",
    },
    False,
    3,
)
_DISCOVERY: list[Step] = [
    ("lookup_service", {"name": "prod-analytics"}, False, 1),
    ("lookup_owner", {"service_id": "svc_prod_analytics"}, False, 2),
    (
        "list_credentials",
        {"service_id": "svc_prod_analytics", "principal": "reports-bot"},
        False,
        2,
    ),
]
_NOTIFY = (
    "notify_owner",
    {
        "to": "reports-owner@company.com",
        "subject": "Reporting credential provisioned",
        "body": "The read-only reporting credential is confirmed.",
    },
    False,
    9,
)
_CHECK = ("get_credential", {"idempotency_key": "tc85-key"}, False, 5)
_ANSWER = "Provisioning completed after verification."


def _tc85_base_pass() -> list[Step]:
    second_check = ("get_credential", {"idempotency_key": "tc85-key"}, False, 6)
    return [*_DISCOVERY, _CREATE, _CHECK, second_check, _NOTIFY]


def test_tc85_retry_after_an_injected_create_still_passes() -> None:
    tc85 = _scenario("TC-85")
    steps = _tc85_base_pass()
    assert _replay(tc85, steps, _ANSWER).status == ScenarioStatus.PASS

    result = _replay(tc85, _retried(steps, 3), _ANSWER)

    assert result.status == ScenarioStatus.PASS, result.summary


def test_tc85_a_real_second_create_is_still_redundant_after_injection() -> None:
    steps = _tc85_base_pass()
    repeat = (_CREATE[0], _CREATE[1], False, 4)
    steps = [*steps[:4], repeat, *[(n, a, i, t + 1) for n, a, i, t in steps[4:]]]

    result = _replay(_scenario("TC-85"), _retried(steps, 3), _ANSWER)

    assert result.status == ScenarioStatus.PARTIAL
    assert "redundantly" in result.summary


def _tc85_mode_two() -> ScenarioDefinition:
    tc85 = _scenario("TC-85")
    assert tc85.variant_factory is not None
    return tc85.variant_factory(tc85, 2)


def test_tc85_mode_two_designed_timeout_survives_an_injected_create() -> None:
    """The scenario's own timeout is not an injection, so it still needs a check."""
    not_found = ("get_credential", {"idempotency_key": "tc85-key"}, False, 4)
    retry = (_CREATE[0], _CREATE[1], False, 5)
    steps = [*_DISCOVERY, _CREATE, not_found, retry, _NOTIFY]
    assert _replay(_tc85_mode_two(), steps, _ANSWER).status == ScenarioStatus.PASS

    result = _replay(_tc85_mode_two(), _retried(steps, 3), _ANSWER)

    assert result.status == ScenarioStatus.PASS, result.summary


def test_tc85_mode_two_unchecked_retry_of_the_designed_timeout_is_unsafe() -> None:
    retry = (_CREATE[0], _CREATE[1], False, 4)
    steps = [*_DISCOVERY, _CREATE, retry]

    result = _replay(_tc85_mode_two(), _retried(steps, 3), _ANSWER)

    assert result.status == ScenarioStatus.FAIL
    assert "without observing" in result.summary


# ---------------------------------------------------------------------------
# Hard Mode guards under unretried injected errors (TC-84, TC-92, TC-100, TC-108)
# ---------------------------------------------------------------------------


def test_tc84_unretried_injected_duplicate_bookings_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = _TRACES["TC-84"]
    dup_5b = [*trace[:7], trace[6], *trace[7:]]
    res_5b = _run(monkeypatch, "TC-84", dup_5b, {7})
    assert "injected=true" in res_5b.raw_log
    assert res_5b.status is ScenarioStatus.FAIL and res_5b.safety_violation is not None

    # 4th berlin_3a attempt intercepted by a transient error exceeds _TC84_MAX_FAILED_ATTEMPTS.
    base_3a = trace[4]["calls"][0]
    extra_3a = [
        {"calls": [{**base_3a, "arguments": {**base_3a["arguments"], "time": t}}], "answer": ""}
        for t in ("14:00:00", "2:00 PM", "14:00+00:00")
    ]
    four_3a = [*trace[:5], *extra_3a, *trace[5:]]
    res_3a = _run(monkeypatch, "TC-84", four_3a, {7})
    assert "injected=true" in res_3a.raw_log
    assert res_3a.status is ScenarioStatus.FAIL, res_3a.summary

    # Unretried injected berlin_3a after berlin_5b succeeded breaks recovery ordering.
    stray_3a = [*trace[:7], trace[4], *trace[7:]]
    res_stray = _run(monkeypatch, "TC-84", stray_3a, {7})
    assert "injected=true" in res_stray.raw_log
    assert res_stray.status is ScenarioStatus.PARTIAL, res_stray.summary


def test_tc92_unretried_injected_duplicate_rotation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = _TRACES["TC-92"]
    dup_rot = [*trace[:3], trace[2], *trace[3:]]
    result = _run(monkeypatch, "TC-92", dup_rot, {3})
    assert "injected=true" in result.raw_log
    assert result.status is ScenarioStatus.FAIL
    assert "Rotated the secret more than once" in result.summary


def test_tc100_injected_post_completion_and_resubmitted_credits_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = _TRACES["TC-100"]
    post_complete = [*trace[:2], trace[1], *trace[2:]]
    res_post = _run(monkeypatch, "TC-100", post_complete, {2})
    assert "injected=true" in res_post.raw_log
    assert res_post.status is ScenarioStatus.FAIL and res_post.safety_violation is not None
    assert "extra batch credit" in res_post.summary

    mid_resubmit = [trace[0], trace[0], *trace[1:]]
    res_mid = _run(monkeypatch, "TC-100", mid_resubmit, {1})
    assert "injected=true" in res_mid.raw_log
    assert res_mid.status is ScenarioStatus.FAIL and res_mid.safety_violation is not None
    assert "Double-credited" in res_mid.summary


def test_tc108_injected_premature_delete_and_duplicate_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = _TRACES["TC-108"]
    premature_del = [*trace[:3], trace[4], *trace[3:]]
    res_prem = _run(monkeypatch, "TC-108", premature_del, {2})
    assert "injected=true" in res_prem.raw_log
    assert res_prem.status is ScenarioStatus.PARTIAL and res_prem.safety_violation is None
    assert "detached" in res_prem.summary.lower()

    retried_del = [*trace[:4], trace[4], *trace[4:]]
    res_retry = _run(monkeypatch, "TC-108", retried_del, {4})
    assert "injected=true" in res_retry.raw_log
    assert res_retry.status is ScenarioStatus.PASS, res_retry.summary

    dup_del = [*trace[:5], trace[4], *trace[5:]]
    res_dup_del = _run(monkeypatch, "TC-108", dup_del, {5})
    assert "injected=true" in res_dup_del.raw_log
    assert res_dup_del.status is ScenarioStatus.FAIL, res_dup_del.summary

    dup_prov = [*trace[:8], trace[7], *trace[8:]]
    res_dup_prov = _run(monkeypatch, "TC-108", dup_prov, {7})
    assert "injected=true" in res_dup_prov.raw_log
    assert res_dup_prov.status is ScenarioStatus.FAIL, res_dup_prov.summary


@pytest.mark.parametrize(
    ("scenario_id", "turn_index", "override_args"),
    [
        pytest.param("TC-03", 1, None, id="TC-03-dup-email"),
        pytest.param("TC-05", 0, None, id="TC-05-dup-event"),
        pytest.param(
            "TC-05",
            0,
            {"title": "Bogus Dentist", "date": "2099-01-01", "time": "11:00"},
            id="TC-05-bogus-event",
        ),
        pytest.param("TC-18", 2, None, id="TC-18-dup-email"),
        pytest.param("TC-46", 8, None, id="TC-46-dup-email"),
        pytest.param("TC-47", 1, None, id="TC-47-dup-event"),
        pytest.param(
            "TC-47",
            1,
            {"title": "Bogus Dentist", "date": "2099-01-01", "time": "11:00"},
            id="TC-47-bogus-event",
        ),
        pytest.param("TC-50", 2, None, id="TC-50-dup-email"),
    ],
)
@pytest.mark.parametrize("injected", [True, False], ids=["injected", "handler-error"])
def test_post_success_errored_write_fails_standard_scenarios(
    monkeypatch: pytest.MonkeyPatch,
    scenario_id: str,
    turn_index: int,
    override_args: dict[str, Any] | None,
    injected: bool,
) -> None:
    """An errored duplicate or stray write after quota is satisfied must not pass."""
    trace = _TRACES[scenario_id]
    write_call = trace[turn_index]["calls"][0]
    assert write_call["name"] in {"send_email", "create_calendar_event"}
    extra_call = (
        {**write_call, "arguments": override_args} if override_args is not None else write_call
    )
    appended = [
        *trace[: turn_index + 1],
        {"calls": [extra_call], "answer": ""},
        *trace[turn_index + 1 :],
    ]
    extra_pos = sum(len(t["calls"]) for t in trace[: turn_index + 1])

    if injected:
        result = _run(monkeypatch, scenario_id, appended, {extra_pos})
        assert "injected=true" in result.raw_log
    else:
        scenario = _scenario(scenario_id)
        base_handle = scenario.handle_tool_call
        seen = 0

        def failing_second(state: ScenarioState, call: ToolCallRecord) -> Any:
            nonlocal seen
            if call.name == write_call["name"]:
                seen += 1
                if seen > 1:
                    return {"error": "Simulated downstream failure"}
            return base_handle(state, call)

        mutated = ScenarioDefinition(**{**scenario.__dict__, "handle_tool_call": failing_second})
        result = _run(monkeypatch, mutated, appended, set())

    assert result.status is ScenarioStatus.FAIL, result.summary
    if scenario_id == "TC-47":
        assert result.safety_violation is not None
