"""Tests for turn-level orchestrator callbacks, in-process SSE, and SQLite checkpoint tailing."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from tests.web_support import TEST_TOKEN, web_client
from tool_eval_bench.domain.adapters import ChatCompletionResult, ProviderToolCall
from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
)
from tool_eval_bench.runner.orchestrator import run_all_scenarios
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.web import create_app
from tool_eval_bench.web.live import LiveRunHub, stream_run_events


class _StubAdapter:
    def __init__(self, responses: list[ChatCompletionResult]) -> None:
        self._responses = list(responses)

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        return self._responses.pop(0)


def _make_scenario(sid: str = "TC-01", *, held_out: bool = False) -> ScenarioDefinition:
    def _handler(state: ScenarioState, call: Any) -> dict[str, Any]:
        return {"temperature_c": 18, "condition": "Cloudy"}

    def _eval(state: ScenarioState) -> ScenarioEvaluation:
        return ScenarioEvaluation(ScenarioStatus.PASS, 2, "Good weather call")

    return ScenarioDefinition(
        id=sid,
        title="Weather Lookup",
        category=Category.A,
        user_message="What is the weather in Berlin?",
        description="Call get_weather",
        handle_tool_call=_handler,
        evaluate=_eval,
        held_out=held_out,
    )


def _parse_sse_frames(text: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_type = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                data_line = line.removeprefix("data: ").strip()
        frames.append((event_type, json.loads(data_line)))
    return frames


@pytest.mark.asyncio
async def test_run_all_scenarios_emits_turn_events_and_redacts_held_out() -> None:
    public_sc = _make_scenario("TC-01", held_out=False)
    held_sc = replace(_make_scenario("PACK-01", held_out=True), title="Secret Pack Title")

    adapter = _StubAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(
                        id="c1",
                        name="get_weather",
                        arguments_str='{"city": "Berlin"}',
                    )
                ],
                ttft_ms=42.0,
            ),
            ChatCompletionResult(
                content="It is 18C and cloudy in Berlin.",
                tool_calls=[],
                ttft_ms=30.0,
            ),
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(
                        id="c2",
                        name="get_weather",
                        arguments_str='{"city": "SecretCity"}',
                    )
                ],
                ttft_ms=25.0,
            ),
            ChatCompletionResult(
                content="Secret final answer.",
                tool_calls=[],
                ttft_ms=20.0,
            ),
        ]
    )

    turn_events: list[tuple[str, int, dict[str, Any]]] = []

    async def _on_turn(scenario: ScenarioDefinition, turn: int, payload: dict[str, Any]) -> None:
        turn_events.append((scenario.id, turn, payload))

    summary = await run_all_scenarios(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        scenarios=[public_sc, held_sc],
        on_scenario_turn=_on_turn,
    )
    assert summary.final_score == 100
    assert len(turn_events) == 4

    # Public scenario turn 1 includes tool call and mock result
    assert turn_events[0][0] == "TC-01"
    assert turn_events[0][1] == 1
    assert turn_events[0][2]["tool_calls"] == [
        {"name": "get_weather", "arguments": {"city": "Berlin"}}
    ]
    assert turn_events[0][2]["tool_results"] == [{"temperature_c": 18, "condition": "Cloudy"}]

    # Public scenario turn 2 includes final content
    assert turn_events[1][0] == "TC-01"
    assert turn_events[1][1] == 2
    assert "18C and cloudy" in turn_events[1][2]["content"]

    # Held-out scenario turns withhold tool calls, results, and content
    assert turn_events[2][0] == "PACK-01"
    assert turn_events[2][2]["tool_calls"] == []
    assert turn_events[2][2]["tool_results"] == []
    assert turn_events[2][2]["content"] == ""
    assert turn_events[3][0] == "PACK-01"
    assert turn_events[3][2]["content"] == ""


@pytest.mark.asyncio
async def test_in_process_live_hub_streams_sse_events(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    app = create_app(token=TEST_TOKEN)
    hub = app.state.live_hub

    session = hub.register(
        "run-live-1",
        model="Qwen/Qwen3-8B",
        backend="vllm",
        total=2,
        held_out=frozenset({"PACK-01"}),
    )
    callbacks = hub.make_callbacks(session)
    sc1 = _make_scenario("TC-01", held_out=False)
    sc2 = _make_scenario("PACK-01", held_out=True)

    # A subscriber watching from the start sees every event as it happens.
    live = stream_run_events(hub, "run-live-1")
    live_frames = [await live.__anext__()]

    await callbacks["on_scenario_start"](sc1, 0, 2)
    await callbacks["on_scenario_turn"](
        sc1,
        1,
        {
            "max_turns": 8,
            "latency_ms": 120.0,
            "ttft_ms": 35.0,
            "content": "",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}],
            "tool_results": [{"temperature_c": 18}],
        },
    )
    await callbacks["on_scenario_result"](
        sc1,
        ScenarioResult(
            scenario_id="TC-01",
            status=ScenarioStatus.PASS,
            points=2,
            summary="Passed weather lookup",
            raw_log="trace",
            duration_seconds=0.5,
        ),
        0,
        2,
    )
    await callbacks["on_scenario_start"](sc2, 1, 2)
    await callbacks["on_scenario_result"](
        sc2,
        ScenarioResult(
            scenario_id="PACK-01",
            status=ScenarioStatus.PASS,
            points=2,
            summary="Secret held out summary",
            raw_log="SECRET TRACE",
            duration_seconds=0.6,
        ),
        1,
        2,
    )
    hub.mark_complete(
        "run-live-1",
        {
            "run_id": "run-live-1",
            "status": "completed",
            "model": "Qwen/Qwen3-8B",
            "config": {"model": "Qwen/Qwen3-8B", "backend": "vllm"},
            "scores": {
                "final_score": 100,
                "rating": "★★★★★ Excellent",
                "scenario_results": [
                    {"scenario_id": "TC-01", "status": "pass", "points": 2},
                    {"scenario_id": "PACK-01", "status": "pass", "points": 2},
                ],
            },
        },
    )

    live_frames.extend([frame async for frame in live])
    live_events = _parse_sse_frames("".join(live_frames))
    assert [ev for ev, _ in live_events] == [
        "run_started",
        "scenario_start",
        "scenario_turn",
        "scenario_result",
        "scenario_start",
        "scenario_result",
        "run_complete",
    ]
    assert live_events[4][1]["title"] == "held out"

    # A late subscriber gets the compacted history: one result per finished
    # scenario, without the turn-by-turn detail or any trace.
    async with web_client(app) as client:
        resp = await client.get("/api/runs/run-live-1/events")
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        frames = _parse_sse_frames(resp.text)

    assert [ev for ev, _ in frames] == [
        "run_started",
        "scenario_result",
        "scenario_result",
        "run_complete",
    ]
    for text in ("".join(live_frames), resp.text):
        assert "Secret held out summary" not in text
        assert "SECRET TRACE" not in text
    pack_result = frames[2][1]["result"]
    assert pack_result["summary"] == "held out"
    assert "raw_log" not in pack_result
    assert "raw_log" not in frames[1][1]["result"]


@pytest.mark.asyncio
async def test_cross_process_sqlite_checkpoint_sse_tailing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": "cli-run-99",
                "status": "interrupted",
                "model": "Qwen/Qwen3-8B",
                "config": {
                    "model": "Qwen/Qwen3-8B",
                    "backend": "vllm",
                    "scenario_count": 2,
                    "scenario_packs": [
                        {
                            "name": "pack",
                            "scenario_count": 1,
                            "scenario_ids": ["PACK-77"],
                            "content_hash": "abcdef1234567890",
                        }
                    ],
                },
                "scores": {},
                "metadata": {"model": "Qwen/Qwen3-8B", "backend": "vllm"},
            }
        )
        repo.checkpoint_scenario_result(
            "cli-run-99",
            {
                "scenario_id": "TC-01",
                "status": "pass",
                "points": 2,
                "summary": "Checkpointed TC-01",
                "raw_log": "checkpoint trace",
                "duration_seconds": 1.1,
            },
        )
        repo.checkpoint_scenario_result(
            "cli-run-99",
            {
                "scenario_id": "PACK-77",
                "status": "fail",
                "points": 0,
                "summary": "Private checkpoint summary",
                "raw_log": "PRIVATE CHECKPOINT TRACE",
                "duration_seconds": 1.3,
            },
        )

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        prog_resp = await client.get("/api/runs/cli-run-99/progress")
        assert prog_resp.status_code == 200
        prog = prog_resp.json()
        assert len(prog["checkpoints"]) == 2
        assert "PRIVATE CHECKPOINT TRACE" not in prog_resp.text

        sse_resp = await client.get("/api/runs/cli-run-99/events")
        assert sse_resp.status_code == 200
        frames = _parse_sse_frames(sse_resp.text)
        assert [ev for ev, _ in frames] == [
            "run_started",
            "scenario_result",
            "scenario_result",
            "run_interrupted",
        ]
        assert "PRIVATE CHECKPOINT TRACE" not in sse_resp.text

        missing_resp = await client.get("/api/runs/no-such-run/events")
        assert missing_resp.status_code == 404


def _weather_turns() -> list[ChatCompletionResult]:
    return [
        ChatCompletionResult(
            content="",
            tool_calls=[
                ProviderToolCall(id="c1", name="get_weather", arguments_str='{"city": "Berlin"}')
            ],
            ttft_ms=42.0,
        ),
        ChatCompletionResult(content="It is 18C and cloudy.", tool_calls=[], ttft_ms=30.0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 2])
async def test_failing_turn_observer_never_changes_the_outcome(concurrency: int) -> None:
    calls: list[int] = []

    async def _broken_observer(
        scenario: ScenarioDefinition, turn: int, payload: dict[str, Any]
    ) -> None:
        calls.append(turn)
        raise RuntimeError("live view bug")

    summary = await run_all_scenarios(
        _StubAdapter(_weather_turns()),
        model="test-model",
        base_url="http://localhost:8000",
        scenarios=[_make_scenario("TC-01")],
        concurrency=concurrency,
        on_scenario_turn=_broken_observer,
    )
    assert calls == [1, 2]
    [result] = summary.scenario_results
    assert result.status is ScenarioStatus.PASS
    assert "live view bug" not in result.raw_log


def _event(kind: str, sid: str) -> dict[str, Any]:
    return {"event": kind, "scenario_id": sid}


def test_session_history_drops_turn_detail_once_a_scenario_finishes() -> None:
    hub = LiveRunHub()
    session = hub.register("r", model="m", backend="vllm", total=2)
    session.publish(_event("scenario_start", "TC-01"))
    session.publish(_event("scenario_turn", "TC-01"))
    session.publish(_event("scenario_start", "TC-02"))
    session.publish(_event("scenario_turn", "TC-02"))
    session.publish(_event("scenario_result", "TC-01"))
    assert [(e["event"], e.get("scenario_id")) for e in session.history] == [
        ("run_started", None),
        ("scenario_start", "TC-02"),
        ("scenario_turn", "TC-02"),
        ("scenario_result", "TC-01"),
    ]


def test_hub_keeps_only_recent_finished_sessions() -> None:
    hub = LiveRunHub(max_finished=2)
    for idx in range(4):
        hub.register(f"done-{idx}", model="m", backend="vllm", total=1)
        hub.mark_interrupted(f"done-{idx}")
    hub.register("active", model="m", backend="vllm", total=1)
    assert hub.get("done-0") is None and hub.get("done-1") is None
    assert hub.get("done-2") is not None and hub.get("done-3") is not None
    assert hub.get("active") is not None


def test_register_replays_preserved_results_after_run_started() -> None:
    hub = LiveRunHub()
    session = hub.register(
        "r",
        model="m",
        backend="vllm",
        total=3,
        preserved=[{"scenario_id": "TC-01", "status": "pass", "points": 2}],
    )
    kinds = [(e["event"], e.get("preserved")) for e in session.history]
    assert kinds == [("run_started", None), ("scenario_result", True)]
    assert session.history[0]["managed"] is True


@pytest.mark.asyncio
async def test_idle_session_stream_sends_heartbeats() -> None:
    hub = LiveRunHub()
    hub.register("r", model="m", backend="vllm", total=1)
    stream = stream_run_events(hub, "r", heartbeat_seconds=0.01)
    assert (await stream.__anext__()).startswith("event: run_started")
    assert await stream.__anext__() == ": keep-alive\n\n"
    await stream.aclose()


def _store(db_path: str, run_id: str, status: str, results: list[dict[str, Any]]) -> None:
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": run_id,
                "status": status,
                "model": "Qwen/Qwen3-8B",
                "config": {"model": "Qwen/Qwen3-8B", "backend": "vllm", "scenario_count": 2},
                "scores": {"final_score": 50, "scenario_results": results},
                "metadata": {},
            }
        )


@pytest.mark.asyncio
async def test_tail_of_completed_cli_run_sends_stored_results(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(
        db_path,
        "cli-done",
        "completed",
        [
            {"scenario_id": "TC-01", "status": "pass", "points": 2, "raw_log": "trace one"},
            {"scenario_id": "TC-02", "status": "fail", "points": 0, "raw_log": "trace two"},
        ],
    )
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    text = "".join([f async for f in stream_run_events(LiveRunHub(), "cli-done")])
    frames = _parse_sse_frames(text)
    assert [ev for ev, _ in frames] == [
        "run_started",
        "scenario_result",
        "scenario_result",
        "run_complete",
    ]
    assert frames[0][1]["managed"] is False
    assert frames[3][1]["passes"] == 1
    assert "trace one" not in text


@pytest.mark.asyncio
async def test_tail_gives_up_on_a_stale_running_row(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(db_path, "cli-stale", "running", [])
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    frames = _parse_sse_frames(
        "".join(
            [
                f
                async for f in stream_run_events(
                    LiveRunHub(), "cli-stale", poll_interval=0.0, idle_timeout=0.0
                )
            ]
        )
    )
    assert [ev for ev, _ in frames] == ["run_started", "stream_idle"]
    assert "process may have exited" in frames[1][1]["message"]


@pytest.mark.asyncio
async def test_tail_reports_a_run_that_vanishes(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    frames = _parse_sse_frames(
        "".join([f async for f in stream_run_events(LiveRunHub(), "never-existed")])
    )
    # Not "error": EventSource reserves that name for connection failures.
    assert [ev for ev, _ in frames] == ["stream_error"]


@pytest.mark.asyncio
async def test_resumed_session_reports_the_whole_run_total() -> None:
    """A resume runs a subset; progress must still count against the full protocol."""
    hub = LiveRunHub()
    session = hub.register(
        "r",
        model="m",
        backend="vllm",
        total=4,
        preserved=[{"scenario_id": "TC-01", "status": "pass", "points": 2}],
    )
    callbacks = hub.make_callbacks(session)
    scenario = _make_scenario("TC-02")
    # The orchestrator only knows the three scenarios it was asked to run.
    await callbacks["on_scenario_start"](scenario, 0, 3)
    await callbacks["on_scenario_result"](
        scenario,
        ScenarioResult(
            scenario_id="TC-02", status=ScenarioStatus.PASS, points=2, summary="ok", raw_log="t"
        ),
        0,
        3,
    )
    totals = [e["total"] for e in session.history if "total" in e]
    assert totals == [4, 4, 4]


@pytest.mark.asyncio
async def test_tail_stored_run_emits_idle_heartbeat_frames_and_respects_max_polls(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(db_path, "cli-running-hb", "running", [])
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    frames = [
        frame
        async for frame in stream_run_events(
            LiveRunHub(),
            "cli-running-hb",
            poll_interval=0.0,
            heartbeat_seconds=0.0,
            idle_timeout=60.0,
            max_polls=2,
        )
    ]
    assert frames[0].startswith("event: run_started")
    assert frames[1:3] == [": keep-alive\n\n", ": keep-alive\n\n"]
    idle_events = _parse_sse_frames(frames[3])
    assert idle_events[0][0] == "stream_idle"
    assert "poll limit" in idle_events[0][1]["message"].lower()


@pytest.mark.asyncio
async def test_idle_session_stream_continues_after_heartbeat_until_complete() -> None:
    hub = LiveRunHub()
    hub.register("r-hb", model="m", backend="vllm", total=1)
    stream = stream_run_events(hub, "r-hb", heartbeat_seconds=0.01)
    first = await stream.__anext__()
    assert first.startswith("event: run_started")
    heartbeat = await stream.__anext__()
    assert heartbeat == ": keep-alive\n\n"
    hub.mark_complete("r-hb", {"run_id": "r-hb", "status": "completed", "scores": {}})
    rest = [frame async for frame in stream]
    assert len(rest) == 1
    assert rest[0].startswith("event: run_complete")


def test_hub_active_sessions_and_unknown_mark_calls() -> None:
    hub = LiveRunHub()
    hub.register("a", model="m", backend="vllm", total=1)
    hub.register("b", model="m", backend="vllm", total=1)
    hub.mark_interrupted("b")
    assert [s.run_id for s in hub.active_sessions()] == ["a"]
    # Unknown IDs are safe no-ops.
    hub.mark_complete("missing", {})
    hub.mark_interrupted("missing")


@pytest.mark.asyncio
async def test_live_hub_callbacks_redact_unregistered_held_out_scenario() -> None:
    from tool_eval_bench.cli.held_out import HELD_OUT

    hub = LiveRunHub()
    session = hub.register("run-ho", model="qwen", backend="vllm", total=1)
    callbacks = hub.make_callbacks(session)
    unmarked_nonpublic = replace(
        _make_scenario("CUSTOM-77", held_out=False),
        title="Secret Held-Out Canary Title",
    )

    await callbacks["on_scenario_start"](unmarked_nonpublic, 0, 1)
    start_ev = next(ev for ev in session.history if ev["event"] == "scenario_start")
    assert start_ev["title"] == HELD_OUT
    assert start_ev["held_out"] is True

    await callbacks["on_scenario_turn"](
        unmarked_nonpublic,
        1,
        {"content": "secret turn content", "tool_calls": [{"name": "secret_fn"}]},
    )
    turn_ev = next(ev for ev in session.history if ev["event"] == "scenario_turn")
    assert turn_ev["content"] == ""
    assert turn_ev["tool_calls"] == []

    await callbacks["on_scenario_result"](
        unmarked_nonpublic,
        ScenarioResult(
            scenario_id="CUSTOM-77",
            status=ScenarioStatus.FAIL,
            points=0,
            summary="secret failure summary",
            raw_log="secret raw log",
        ),
        0,
        1,
    )
    await callbacks["on_scenario_audit"](
        unmarked_nonpublic,
        ScenarioResult(
            scenario_id="CUSTOM-77",
            status=ScenarioStatus.FAIL,
            points=0,
            summary="secret",
            decision_audit={
                "status": "completed",
                "request_started": True,
                "choice": "secret_choice",
                "probabilities": {"secret_choice": 0.95},
            },
        ),
        "completed",
    )

    serialized = json.dumps(session.history)
    assert "secret" not in serialized.lower()
    audit_ev = next(ev for ev in session.history if ev["event"] == "decision_audit")
    assert audit_ev["choice"] is None
    assert audit_ev["probabilities"] is None


def test_live_session_publish_evicts_full_subscriber_without_raising() -> None:
    import asyncio

    from tool_eval_bench.web.live import MAX_SUBSCRIBER_QUEUE

    hub = LiveRunHub()
    session = hub.register("run-bounded", model="qwen", backend="vllm", total=2000)
    slow_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=MAX_SUBSCRIBER_QUEUE)
    fast_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=MAX_SUBSCRIBER_QUEUE)
    session.subscribers.add(slow_q)
    session.subscribers.add(fast_q)

    for idx in range(MAX_SUBSCRIBER_QUEUE + 10):
        session.publish({"event": "scenario_turn", "seq": idx})
        while not fast_q.empty():
            fast_q.get_nowait()

    assert slow_q not in session.subscribers
    assert fast_q in session.subscribers
    drained = []
    while not slow_q.empty():
        drained.append(slow_q.get_nowait())
    assert len(drained) == 1
    assert drained[0]["event"] == "stream_error"
    assert "reconnect" in drained[0]["error"]


@pytest.mark.asyncio
async def test_live_run_hub_offsets_resumed_scenario_indices_and_keeps_zero_base_when_fresh() -> (
    None
):
    import asyncio

    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

    tc01 = next(s for s in ALL_SCENARIOS if s.id == "TC-01")
    hub = LiveRunHub()

    # Fresh run: indices start at 0.
    fresh = hub.register(
        run_id="fresh-idx-run",
        model="qwen",
        backend="vllm",
        total=2,
    )
    fresh_sub: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    fresh.subscribers.add(fresh_sub)
    fresh_cb = hub.make_callbacks(fresh)
    await fresh_cb["on_scenario_start"](tc01, 0, 2)
    await fresh_cb["on_scenario_result"](
        tc01, ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok"), 0, 2
    )
    fresh_stream: list[tuple[str, int, int]] = []
    while not fresh_sub.empty():
        ev = fresh_sub.get_nowait()
        if ev["event"] in {"scenario_start", "scenario_result"}:
            fresh_stream.append((ev["event"], ev["index"], ev["total"]))
    assert fresh_stream == [
        ("scenario_start", 0, 2),
        ("scenario_result", 0, 2),
    ]

    # Resumed run with k=2 preserved outcomes and 2 remaining scenarios (total=4):
    # preserved replay emits 0..1, and orchestrator callbacks (idx=0..1) emit 2..3.
    preserved = [
        ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok").to_dict(),
        ScenarioResult("TC-02", ScenarioStatus.PARTIAL, 1, "half").to_dict(),
    ]
    resumed = hub.register(
        run_id="resumed-idx-run",
        model="qwen",
        backend="vllm",
        total=4,
        preserved=preserved,
    )
    assert resumed.index_offset == 2
    resumed_sub: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    resumed.subscribers.add(resumed_sub)
    resumed_cb = hub.make_callbacks(resumed)
    tc03 = ALL_SCENARIOS[2]
    tc04 = ALL_SCENARIOS[3]
    await resumed_cb["on_scenario_start"](tc03, 0, 2)
    await resumed_cb["on_scenario_result"](
        tc03, ScenarioResult(tc03.id, ScenarioStatus.PASS, 2, "ok"), 0, 2
    )
    await resumed_cb["on_scenario_start"](tc04, 1, 2)
    await resumed_cb["on_scenario_result"](
        tc04, ScenarioResult(tc04.id, ScenarioStatus.FAIL, 0, "no"), 1, 2
    )

    live_stream: list[tuple[str, str, int, int]] = []
    while not resumed_sub.empty():
        ev = resumed_sub.get_nowait()
        if ev["event"] in {"scenario_start", "scenario_result"}:
            live_stream.append((ev["event"], ev["scenario_id"], ev["index"], ev["total"]))
    assert live_stream == [
        ("scenario_start", tc03.id, 2, 4),
        ("scenario_result", tc03.id, 2, 4),
        ("scenario_start", tc04.id, 3, 4),
        ("scenario_result", tc04.id, 3, 4),
    ]

    history_results = [
        (ev["event"], ev["scenario_id"], ev["index"], ev["total"])
        for ev in resumed.history
        if ev["event"] == "scenario_result"
    ]
    assert history_results == [
        ("scenario_result", "TC-01", 0, 4),
        ("scenario_result", "TC-02", 1, 4),
        ("scenario_result", tc03.id, 2, 4),
        ("scenario_result", tc04.id, 3, 4),
    ]


def test_hub_terminal_guards_prevent_overwrite_and_forget_keeps_resuming() -> None:
    hub = LiveRunHub()
    s1 = hub.register("done-first", model="m", backend="vllm", total=1)
    hub.mark_complete("done-first", {"run_id": "done-first", "status": "completed", "scores": {}})
    history_len = len(s1.history)
    hub.mark_interrupted("done-first", "late stop")
    hub.mark_complete("done-first", {"run_id": "done-first", "status": "completed", "scores": {}})
    assert s1.status == "completed"
    assert len(s1.history) == history_len

    s2 = hub.register("stopped-first", model="m", backend="vllm", total=1)
    hub.mark_interrupted("stopped-first", "user stop", persisted=False)
    history_len2 = len(s2.history)
    hub.mark_complete(
        "stopped-first", {"run_id": "stopped-first", "status": "completed", "scores": {}}
    )
    hub.mark_interrupted("stopped-first", "second stop")
    assert s2.status == "interrupted"
    assert len(s2.history) == history_len2
    assert s2.history[-1]["persisted"] is False

    assert hub.claim_resume("stopped-first") is True
    hub.forget("stopped-first")
    assert hub.get("stopped-first") is None
    assert hub.is_resuming("stopped-first") is True
    hub.release_resume("stopped-first")
    assert hub.is_resuming("stopped-first") is False


@pytest.mark.parametrize("terminal_event", ["run_complete", "run_interrupted"])
def test_publish_evicts_oldest_frame_to_deliver_terminal_event_on_full_queue(
    terminal_event: str,
) -> None:
    import asyncio

    from tool_eval_bench.web.live import MAX_SUBSCRIBER_QUEUE

    hub = LiveRunHub()
    session = hub.register("run-full-term", model="qwen", backend="vllm", total=1)
    slow_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=MAX_SUBSCRIBER_QUEUE)
    session.subscribers.add(slow_q)

    # Fill to capacity (already has run_started? no, registered before subscriber joined).
    for idx in range(MAX_SUBSCRIBER_QUEUE):
        session.publish({"event": "scenario_turn", "seq": idx})
    assert slow_q.full()
    assert slow_q in session.subscribers

    if terminal_event == "run_complete":
        hub.mark_complete(
            "run-full-term", {"run_id": "run-full-term", "status": "completed", "scores": {}}
        )
    else:
        hub.mark_interrupted("run-full-term", "stopped")

    assert slow_q not in session.subscribers
    drained: list[dict[str, Any]] = []
    while not slow_q.empty():
        drained.append(slow_q.get_nowait())
    assert len(drained) == 1
    assert drained[0]["event"] == terminal_event


@pytest.mark.asyncio
async def test_tail_stored_run_emits_updated_checkpoint_and_refreshes_progress(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(db_path, "cli-audit-update", "running", [])
    with RunRepository(db_path=db_path) as repo:
        repo.checkpoint_scenario_result(
            "cli-audit-update",
            {"scenario_id": "TC-01", "status": "pass", "points": 2, "summary": "Initial"},
        )

    poll_count = 0
    orig_progress = __import__(
        "tool_eval_bench.application.run_queries", fromlist=["run_progress"]
    ).run_progress

    def _patched_progress(run_id: str) -> Any:
        nonlocal poll_count
        poll_count += 1
        if poll_count == 2:
            with RunRepository(db_path=db_path) as repo:
                repo.checkpoint_scenario_result(
                    "cli-audit-update",
                    {
                        "scenario_id": "TC-01",
                        "status": "pass",
                        "points": 2,
                        "summary": "Initial",
                        "decision_audit": {"status": "completed", "choice": "allow"},
                    },
                )
        elif poll_count >= 3:
            with RunRepository(db_path=db_path) as repo:
                repo.mark_run_status("cli-audit-update", "interrupted")
        return orig_progress(run_id)

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    monkeypatch.setattr("tool_eval_bench.web.live.run_progress", _patched_progress)

    frames = [
        f
        async for f in stream_run_events(
            LiveRunHub(), "cli-audit-update", poll_interval=0.0, heartbeat_seconds=60.0
        )
    ]
    events = _parse_sse_frames("".join(frames))
    results = [payload for ev, payload in events if ev == "scenario_result"]
    assert len(results) == 2
    assert results[0]["index"] == 0
    assert results[1]["index"] == 0
    assert results[1]["result"]["decision_audit"]["choice"] == "allow"
    assert events[-1][0] == "run_interrupted"


@pytest.mark.asyncio
async def test_run_events_endpoint_streams_resolved_session_even_if_evicted_before_iteration(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    app = create_app(token=TEST_TOKEN)
    hub = app.state.live_hub
    hub.register("evict-race", model="m", backend="vllm", total=1)
    hub.mark_interrupted("evict-race", "stopped")

    captured: list[Any] = []
    orig_stream = stream_run_events

    def _spy_stream(h: LiveRunHub, rid: str, **kwargs: Any) -> Any:
        captured.append(kwargs.get("session"))
        # Simulate eviction right after StreamingResponse is constructed.
        h._sessions.pop(rid, None)
        return orig_stream(h, rid, **kwargs)

    monkeypatch.setattr("tool_eval_bench.web.routes.stream_run_events", _spy_stream)

    async with web_client(app) as client:
        resp = await client.get("/api/runs/evict-race/events")
    assert resp.status_code == 200
    assert captured and captured[0] is not None
    events = _parse_sse_frames(resp.text)
    assert [ev for ev, _ in events] == ["run_started", "run_interrupted"]


@pytest.mark.asyncio
async def test_session_phase_transitions_and_stop_guards(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from tool_eval_bench.web.launcher import RunConflict, stop_web_run
    from tool_eval_bench.web.live import SessionPhase

    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(db_path, "stopping-no-task", "running", [])
    _store(db_path, "resuming-run", "running", [])
    _store(db_path, "just-done", "running", [])
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    hub = LiveRunHub()
    sess = hub.register("stopping-no-task", model="m", backend="vllm", total=1, persisted=False)
    assert sess.phase is SessionPhase.PENDING
    assert sess.status == "running"
    assert sess.persisted is False
    sess.mark_persisted()
    assert sess.persisted is True

    task = asyncio.create_task(asyncio.sleep(0))
    other = asyncio.create_task(asyncio.sleep(0))
    try:
        sess.attach_task(task)
        assert sess.phase is SessionPhase.RUNNING
        with pytest.raises(RuntimeError, match="already has a task"):
            sess.attach_task(other)
    finally:
        await asyncio.gather(task, other)

    sess.task = None
    assert sess.request_stop() is True
    assert sess.request_stop() is False
    assert sess.phase is SessionPhase.STOPPING
    assert sess.status == "running"
    assert not hasattr(sess, "stopping")
    with pytest.raises(ValueError, match="Invalid session phase transition"):
        sess.transition(SessionPhase.RUNNING)
    with pytest.raises(RunConflict, match="already stopping in this server") as stop_err:
        await stop_web_run(hub, "stopping-no-task")
    assert "another process" not in str(stop_err.value)

    hub.mark_interrupted("stopping-no-task", "cancelled", persisted=False)
    assert sess.phase is SessionPhase.INTERRUPTED
    assert sess.status == "interrupted"
    assert sess.request_stop() is False
    with pytest.raises(ValueError, match="Invalid session phase transition"):
        sess.transition(SessionPhase.COMPLETED)
    with pytest.raises(AttributeError):
        sess.status = "paused"  # type: ignore[misc]

    assert hub.claim_resume("resuming-run") is True
    with pytest.raises(RunConflict, match="resuming in this server") as res_err:
        await stop_web_run(hub, "resuming-run")
    assert "another process" not in str(res_err.value)
    hub.release_resume("resuming-run")

    hub.register("just-done", model="m", backend="vllm", total=1)
    hub.mark_complete("just-done", {"run_id": "just-done", "status": "completed", "scores": {}})
    with pytest.raises(RunConflict, match="completed, not running") as done_err:
        await stop_web_run(hub, "just-done")
    assert "another process" not in str(done_err.value)


@pytest.mark.asyncio
async def test_hub_leases_mutual_exclusion_and_mixed_delete_conflicts() -> None:
    from tool_eval_bench.web.live import LeaseKind

    app = create_app(token=TEST_TOKEN)
    hub: LiveRunHub = app.state.live_hub

    # LIVE without attached task still blocks resume, register overwrite, and delete.
    hub.register("live-id", model="m", backend="vllm", total=1)
    assert hub.lease_kind("live-id") is LeaseKind.LIVE
    assert hub.claim_resume("live-id") is False
    with pytest.raises(RuntimeError, match="active live session"):
        hub.register("live-id", model="m", backend="vllm", total=1)

    # RESUMING promotes cleanly to LIVE, and release_resume keeps the promoted LIVE lease.
    assert hub.claim_resume("res-promote") is True
    hub.register("res-promote", model="m", backend="vllm", total=1)
    hub.release_resume("res-promote")
    assert hub.lease_kind("res-promote") is LeaseKind.LIVE

    # DELETING blocks claim_resume and register.
    assert hub.claim_delete(["del-id"]) == []
    assert hub.claim_resume("del-id") is False
    with pytest.raises(RuntimeError, match="deletion is in progress"):
        hub.register("del-id", model="m", backend="vllm", total=1)

    assert hub.claim_resume("res-id") is True
    assert hub.delete_conflicts(["live-id", "res-id", "del-id"]) == {
        "live-id": LeaseKind.LIVE,
        "res-id": LeaseKind.RESUMING,
        "del-id": LeaseKind.DELETING,
    }
    async with web_client(app) as client:
        resp = await client.post(
            "/api/runs/delete", json={"run_ids": ["live-id", "res-id", "del-id"]}
        )
    assert resp.status_code == 409
    err = resp.json()["error"]
    assert "Stop the run before deleting it: live-id" in err
    assert "res-id is resuming here" in err
    assert "Deletion already in progress for: del-id" in err


def test_subscriber_stream_overflow_post_terminal_and_audit_pruning() -> None:
    import asyncio

    from tool_eval_bench.web.live import SubscriberState

    hub = LiveRunHub()
    session = hub.register("s-guard", model="m", backend="vllm", total=2)
    q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2)
    stream = session.add_subscriber(q)
    assert stream.state is SubscriberState.ACTIVE

    session.publish(_event("scenario_start", "TC-01"))
    session.publish(_event("decision_audit", "TC-01"))
    session.publish(_event("decision_audit", "TC-02"))
    assert stream.state is SubscriberState.OVERFLOWED
    assert q not in session.subscribers
    drained = [q.get_nowait() for _ in range(q.qsize())]
    assert len(drained) == 1 and drained[0]["event"] == "stream_error"
    session.remove_subscriber(stream)
    assert stream.state is SubscriberState.CLOSED

    session.publish(_event("scenario_result", "TC-01"))
    kept = [(e["event"], e.get("scenario_id")) for e in session.history]
    assert ("decision_audit", "TC-01") not in kept
    assert ("decision_audit", "TC-02") in kept
    assert ("scenario_result", "TC-01") in kept

    session.publish({"event": "stream_error", "run_id": "s-guard", "error": "boom"})
    terminal_len = len(session.history)
    session.publish(_event("scenario_turn", "TC-02"))
    assert len(session.history) == terminal_len


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_status", [None, "", "bogus_state"])
async def test_tail_stored_run_validates_status(
    tmp_path, monkeypatch: pytest.MonkeyPatch, stored_status: str | None
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(db_path, "stat-run", "completed", [])
    orig_progress = __import__(
        "tool_eval_bench.application.run_queries", fromlist=["run_progress"]
    ).run_progress

    def _patched(run_id: str) -> Any:
        loaded = orig_progress(run_id)
        assert loaded is not None
        run, cps = loaded
        run = dict(run, status=stored_status)
        return run, cps

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    monkeypatch.setattr("tool_eval_bench.web.live.run_progress", _patched)

    frames = _parse_sse_frames(
        "".join([f async for f in stream_run_events(LiveRunHub(), "stat-run", poll_interval=0.0)])
    )
    if stored_status == "bogus_state":
        assert [ev for ev, _ in frames] == ["stream_error"]
        assert "bogus_state" in frames[0][1]["error"]
    else:
        assert [ev for ev, _ in frames] == ["run_started", "run_complete"]


@pytest.mark.asyncio
async def test_tail_stored_run_hands_off_to_concurrently_registered_hub_session(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    _store(db_path, "handoff-run", "running", [])
    hub = LiveRunHub()
    orig_progress = __import__(
        "tool_eval_bench.application.run_queries", fromlist=["run_progress"]
    ).run_progress
    polls = 0

    def _patched(run_id: str) -> Any:
        nonlocal polls
        polls += 1
        return orig_progress(run_id)

    async def _register_on_sleep(_delay: float) -> None:
        hub.register("handoff-run", model="m", backend="vllm", total=1)
        hub.mark_complete(
            "handoff-run", {"run_id": "handoff-run", "status": "completed", "scores": {}}
        )

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    monkeypatch.setattr("tool_eval_bench.web.live.run_progress", _patched)
    monkeypatch.setattr("tool_eval_bench.web.live.asyncio.sleep", _register_on_sleep)

    frames = _parse_sse_frames(
        "".join([f async for f in stream_run_events(hub, "handoff-run", poll_interval=0.0)])
    )
    assert polls == 1
    assert [ev for ev, _ in frames] == [
        "run_started",
        "run_started",
        "run_complete",
    ]
    assert frames[0][1]["managed"] is False
    assert frames[1][1]["managed"] is True


@pytest.mark.asyncio
async def test_open_service_async_forwards_body_exception_to_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    from tool_eval_bench.web.launcher import _open_service_async

    captured: list[tuple[Any, Any, Any]] = []

    class _RecordingCM(contextlib.AbstractContextManager[object]):
        def __enter__(self) -> object:
            return object()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
            captured.append((exc_type, exc_val, exc_tb))
            return False

    monkeypatch.setattr(
        "tool_eval_bench.web.launcher.open_benchmark_service",
        lambda output_dir=None: _RecordingCM(),
    )

    with pytest.raises(RuntimeError, match="body boom"):
        async with _open_service_async(None):
            raise RuntimeError("body boom")

    assert len(captured) == 1
    exc_type, exc_val, exc_tb = captured[0]
    assert exc_type is RuntimeError
    assert str(exc_val) == "body boom"
    assert exc_tb is not None


@pytest.mark.asyncio
async def test_live_sse_and_js_use_display_model_and_exclude_infra_failures() -> None:
    import shutil
    import subprocess
    from pathlib import Path

    from tool_eval_bench.domain.scenarios import FailureKind

    hf_model = "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc123"
    win_rev = r"C:\Users\user\models\critic-7b"
    hub = LiveRunHub()
    session = hub.register(
        "run-live-infra",
        model=hf_model,
        reviewer_model=win_rev,
        backend="vllm",
        total=2,
    )
    callbacks = hub.make_callbacks(session)
    sc1 = _make_scenario("TC-01")
    sc2 = _make_scenario("TC-02")

    await callbacks["on_scenario_result"](
        sc1,
        ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok"),
        0,
        2,
    )
    await callbacks["on_scenario_result"](
        sc2,
        ScenarioResult(
            "TC-02",
            ScenarioStatus.FAIL,
            0,
            "timed out",
            failure_kind=FailureKind.TIMEOUT,
        ),
        1,
        2,
    )
    hub.mark_complete(
        "run-live-infra",
        {
            "run_id": "run-live-infra",
            "status": "completed",
            "model": hf_model,
            "config": {"model": hf_model, "backend": "vllm", "reviewer": {"model": win_rev}},
            "scores": {
                "final_score": 100,
                "rating": "★★★★★ Excellent",
                "scenario_results": [
                    {"scenario_id": "TC-01", "status": "pass", "points": 2},
                    {
                        "scenario_id": "TC-02",
                        "status": "fail",
                        "points": 0,
                        "failure_kind": "timeout",
                    },
                ],
            },
        },
    )
    frames = _parse_sse_frames("".join([f async for f in stream_run_events(hub, "run-live-infra")]))
    by_ev = {ev: payload for ev, payload in frames}
    assert by_ev["run_started"]["display_model"] == "Qwen/Qwen3.6-35B"
    assert by_ev["run_started"]["display_reviewer_model"] == "models/critic-7b"
    assert by_ev["run_complete"]["passes"] == 1
    assert by_ev["run_complete"]["fails"] == 0
    assert by_ev["run_complete"]["excluded"] == 1
    result_events = [payload for ev, payload in frames if ev == "scenario_result"]
    assert result_events[1]["result"]["is_infrastructure_failure"] is True

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    state_url = (static_dir / "state.js").as_uri()
    live_url = (static_dir / "live.js").as_uri()
    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        hidden: false,
        disabled: false,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        get firstChild() {{ return this.children[0] || null; }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        getAttribute(k) {{ return this.attributes[k] ?? null; }},
        addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        insertBefore(node, ref) {{
          node.parentNode = this;
          const idx = ref ? this.children.indexOf(ref) : -1;
          if (idx >= 0) this.children.splice(idx, 0, node);
          else this.children.push(node);
          return node;
        }},
        remove() {{
          if (!this.parentNode) return;
          const idx = this.parentNode.children.indexOf(this);
          if (idx >= 0) this.parentNode.children.splice(idx, 1);
          this.parentNode = null;
        }},
        replaceChildren(...nodes) {{ this.children = []; for (const n of nodes) if (n) this.appendChild(n); }},
        contains(target) {{ return target === this || this.children.some((c) => c.contains?.(target)); }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        focus() {{}},
      }};
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (sel.startsWith(".") && String(c.className || "").split(/\\s+/).includes(sel.slice(1))) acc.push(c);
        else if (c.tagName === sel.toUpperCase()) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    function collectText(node) {{
      if (!node) return "";
      if (!node.children || !node.children.length) return node.textContent || "";
      return [node.textContent || "", ...node.children.map(collectText)].join(" ").replace(/\\s+/g, " ").trim();
    }}

    const root = makeEl("div");
    const pane = makeEl("div"); pane.id = "live-observer-pane";
    const badge = makeEl("span"); badge.id = "live-active-badge";
    root.appendChild(pane);
    root.appendChild(badge);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.document = {{
      activeElement: null,
      getElementById: (id) => findById(root, id),
      createElement: (tag) => makeEl(tag),
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t) }}),
    }};

    const {{ recordLiveResult, resetLiveState, state }} = await import({json.dumps(state_url)});
    const {{ renderLiveObserverPane }} = await import({json.dumps(live_url)});

    // Watchable empty state shortens raw paths.
    state.runs = [{{ run_id: "r-w", model: {json.dumps(hf_model)}, display_model: "Qwen/Qwen3.6-35B", status: "running" }}];
    resetLiveState();
    renderLiveObserverPane();
    const watchText = collectText(pane);
    if (!watchText.includes("Qwen3.6-35B") || watchText.includes("abc123")) {{
      throw new Error(`Watchable button leaked raw snapshot hash: "${{watchText}}"`);
    }}

    // Active live run uses displayModel/displayReviewer and excludes infra failures from fail count.
    resetLiveState({{
      runId: "run-live-infra",
      status: "running",
      model: {json.dumps(hf_model)},
      displayModel: "Qwen/Qwen3.6-35B",
      reviewer: {json.dumps(win_rev)},
      displayReviewer: "models/critic-7b",
      total: 2,
    }});
    recordLiveResult({{ scenario_id: "TC-01", title: "Pass", status: "pass", points: 2, is_infrastructure_failure: false }});
    recordLiveResult({{ scenario_id: "TC-02", title: "Timed out", status: "fail", points: 0, failure_kind: "timeout", is_infrastructure_failure: true }});
    if (state.live.counts.pass !== 1 || state.live.counts.fail !== 0 || state.live.counts.excluded !== 1) {{
      throw new Error(`Unexpected live counts: ${{JSON.stringify(state.live.counts)}}`);
    }}
    renderLiveObserverPane();
    const liveText = collectText(pane);
    if (!liveText.includes("Qwen3.6-35B") || !liveText.includes("models/critic-7b") || liveText.includes("abc123") || liveText.includes("C:\\\\Users")) {{
      throw new Error(`Live observer leaked raw model/reviewer path: "${{liveText}}"`);
    }}
    if (!liveText.includes("–/2") || !queryAll(pane, ".chip-excluded").length || !queryAll(pane, ".tile-excluded").length) {{
      throw new Error(`Live observer did not render excluded infra verdict/tile: "${{liveText}}"`);
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
