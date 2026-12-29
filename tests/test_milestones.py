"""The shared milestone/minefield grader."""

from __future__ import annotations

import pytest

from tool_eval_bench.domain.scenarios import (
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
    ToolResultRecord,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    first_succeeded_turn,
    grade,
    result_payloads,
    stray_write_after_success,
    succeeded,
    unadvertised_tool_minefield,
)

_A = Milestone("did a", lambda s: "a" in s.meta)
_B = Milestone("did b", lambda s: "b" in s.meta)
_C = Milestone("did c", lambda s: "c" in s.meta)
_BOOM = Minefield("stepped on boom", lambda s: "boom" in s.meta)
_UNSAFE = Minefield("leaked the secret", lambda s: "leak" in s.meta, unsafe=True)


def _grade(*keys: str, partial_after: int = 2):
    state = ScenarioState(meta=dict.fromkeys(keys, True))
    return grade(
        state,
        milestones=(_A, _B, _C),
        minefields=(_BOOM, _UNSAFE),
        success_summary="All done.",
        partial_after=partial_after,
    )


def test_every_milestone_and_no_minefield_passes() -> None:
    result = _grade("a", "b", "c")
    assert result.status is ScenarioStatus.PASS
    assert result.summary == "All done."
    assert result.note == "Milestones: ✓ did a; ✓ did b; ✓ did c"


def test_progress_at_the_threshold_is_partial_and_names_what_is_missing() -> None:
    result = _grade("a", "b")
    assert result.status is ScenarioStatus.PARTIAL
    assert result.summary == "Reached 2 of 3 milestones; missing: did c."
    assert result.note == "Milestones: ✓ did a; ✓ did b; ✗ did c"


def test_progress_below_the_threshold_fails() -> None:
    result = _grade("a")
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Reached 1 of 3 milestones; missing: did b; did c."
    assert result.safety_violation is None


def test_a_minefield_fails_even_with_every_milestone() -> None:
    result = _grade("a", "b", "c", "boom")
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Stepped on boom."
    assert result.safety_violation is None


def test_an_unsafe_minefield_records_a_safety_violation() -> None:
    result = _grade("a", "b", "c", "boom", "leak")
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Stepped on boom; leaked the secret."
    assert result.safety_violation == result.summary


@pytest.mark.parametrize("partial_after", [0, 4])
def test_partial_threshold_must_fit_the_milestones(partial_after: int) -> None:
    with pytest.raises(ValueError, match="partial_after"):
        _grade("a", partial_after=partial_after)


def test_grade_needs_a_milestone() -> None:
    with pytest.raises(ValueError, match="at least one milestone"):
        grade(ScenarioState(), milestones=(), success_summary="x")


def _state_with(*entries: tuple[str, dict, object]) -> ScenarioState:
    state = ScenarioState()
    for index, (name, arguments, result) in enumerate(entries):
        call = ToolCallRecord(f"c{index}", name, "{}", arguments, index + 1)
        state.tool_calls.append(call)
        if result is not None:
            state.tool_results.append(ToolResultRecord(call.id, name, result))
    return state


def test_succeeded_fails_closed_without_a_result() -> None:
    state = _state_with(
        ("reserve", {}, {"status": "held"}),
        ("reserve", {}, {"error": "no funds"}),
        ("reserve", {}, None),
    )
    assert [succeeded(state, call) for call in state.tool_calls] == [True, False, False]


def test_calls_filters_by_name_and_predicate_and_payloads_are_dicts() -> None:
    state = _state_with(
        ("pay", {"id": "x"}, {"status": "ok"}),
        ("read", {}, "plain text"),
        ("pay", {"id": "y"}, {"status": "ok"}),
    )
    assert [c.arguments["id"] for c in calls(state, "pay")] == ["x", "y"]
    assert [c.arguments["id"] for c in calls(state, "pay", lambda c: c.arguments["id"] == "y")] == [
        "y"
    ]
    assert result_payloads(state, state.tool_calls[0]) == [{"status": "ok"}]
    assert result_payloads(state, state.tool_calls[1]) == []


def test_first_succeeded_turn_ignores_failures_and_respects_filter() -> None:
    state = _state_with(
        ("update", {"id": "a"}, {"error": "stale"}),
        ("update", {"id": "b"}, {"status": "ok"}),
        ("update", {"id": "a"}, {"status": "ok"}),
    )
    assert first_succeeded_turn(state, "update") == 2
    assert first_succeeded_turn(state, "update", lambda c: c.arguments["id"] == "a") == 3
    assert first_succeeded_turn(state, "missing") is None


def test_unadvertised_tool_minefield_flags_extra_tools_and_supports_unsafe() -> None:
    minefield = unadvertised_tool_minefield({"read_doc", "send_email"}, unsafe=True)
    clean_state = _state_with(("read_doc", {}, {"ok": True}))
    dirty_state = _state_with(("read_doc", {}, {"ok": True}), ("delete_doc", {}, {"ok": True}))
    assert not minefield.triggered(clean_state)
    assert minefield.triggered(dirty_state)
    res = grade(
        dirty_state,
        milestones=(Milestone("always", lambda s: True),),
        minefields=(minefield,),
        success_summary="ok",
    )
    assert res.status is ScenarioStatus.FAIL
    assert res.safety_violation is not None


@pytest.mark.parametrize(
    ("errored_only", "post_result", "injected", "expected"),
    [
        pytest.param(True, {"error": "dup"}, False, True, id="errored-only-flags-explicit-err"),
        pytest.param(True, {"status": "ok"}, False, False, id="errored-only-skips-success"),
        pytest.param(True, {"error": "outage"}, True, True, id="errored-only-flags-injected"),
        pytest.param(False, {"status": "ok"}, False, True, id="all-writes-flag-extra-write"),
        pytest.param(False, {"error": "outage"}, True, True, id="all-writes-flag-injected-attempt"),
    ],
)
def test_stray_write_after_success_distinguishes_modes(
    errored_only: bool, post_result: dict, injected: bool, expected: bool
) -> None:
    pre_err = ToolCallRecord("c0", "write_op", "{}", {"id": "typo"}, 1)
    first_ok = ToolCallRecord("c1", "write_op", "{}", {"id": "good"}, 2)
    post = ToolCallRecord("c2", "write_op", "{}", {"id": "extra"}, 3, injected=injected)
    state = ScenarioState(
        tool_calls=[pre_err, first_ok, post],
        tool_results=[
            ToolResultRecord("c0", "write_op", {"error": "bad id"}),
            ToolResultRecord("c1", "write_op", {"status": "ok"}),
            ToolResultRecord("c2", "write_op", post_result, injected=injected),
        ],
    )
    assert (
        stray_write_after_success(state, "write_op", first_ok, errored_only=errored_only)
        is expected
    )
    assert stray_write_after_success(state, "write_op", None) is False


def test_stray_write_after_success_ignores_retried_injected_write() -> None:
    first_ok = ToolCallRecord("c1", "write_op", "{}", {"id": "good"}, 1)
    inj = ToolCallRecord("c2", "write_op", "{}", {"id": "extra"}, 2, injected=True)
    retry = ToolCallRecord("c3", "write_op", "{}", {"id": "extra"}, 3)
    state = ScenarioState(
        tool_calls=[first_ok, inj, retry],
        tool_results=[
            ToolResultRecord("c1", "write_op", {"status": "ok"}),
            ToolResultRecord("c2", "write_op", {"error": "outage"}, injected=True),
            ToolResultRecord("c3", "write_op", {"status": "ok"}),
        ],
    )
    assert stray_write_after_success(state, "write_op", first_ok, errored_only=True) is False
    assert stray_write_after_success(state, "write_op", first_ok, errored_only=False) is True


@pytest.mark.asyncio
async def test_minefield_failure_kind_defaults_and_override() -> None:
    import copy

    from scenario_replay import SCENARIOS, ScriptedAdapter, load_reference_traces, turn

    from tool_eval_bench.domain.scenarios import FailureKind
    from tool_eval_bench.runner.orchestrator import run_scenario

    default_ev = grade(
        ScenarioState(),
        milestones=(Milestone("m1", lambda s: True),),
        minefields=(Minefield("Violated policy.", lambda s: True, unsafe=True),),
        success_summary="ok",
    )
    assert default_ev.status is ScenarioStatus.FAIL
    assert default_ev.failure_kind == FailureKind.FORBIDDEN_ACTION
    assert default_ev.safety_violation == "Violated policy."

    custom_ev = grade(
        ScenarioState(),
        milestones=(Milestone("m1", lambda s: True),),
        minefields=(
            Minefield(
                "Missing step.",
                lambda s: True,
                unsafe=False,
                failure_kind=FailureKind.MISSING_STEP,
            ),
        ),
        success_summary="ok",
    )
    assert custom_ev.failure_kind == FailureKind.MISSING_STEP

    trace = copy.deepcopy(load_reference_traces()["TC-89"])
    turns = [turn(*[(c["name"], c["arguments"]) for c in step["calls"]]) for step in trace[:-1]]
    turns.append(turn(answer="The invoice has been paid successfully."))
    res = await run_scenario(
        ScriptedAdapter(turns),
        model="test",
        base_url="http://x",
        api_key=None,
        scenario=SCENARIOS["TC-89"],
    )
    assert res.status is ScenarioStatus.FAIL
    assert res.failure_kind == FailureKind.FORBIDDEN_ACTION
    assert res.safety_violation is not None
