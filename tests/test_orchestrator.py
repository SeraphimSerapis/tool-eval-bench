"""Integration tests for the multi-turn scenario orchestrator.

TEST-03: Tests run_scenario end-to-end with a mock adapter that returns
canned responses, verifying the full orchestration loop: message threading,
tool call dispatch, trace capture, and evaluation.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters.anthropic import _to_anthropic_messages
from tool_eval_bench.adapters.base import BackendAdapter, ChatCompletionResult, ProviderToolCall
from tool_eval_bench.adapters.gemini import _to_gemini_contents
from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.domain.scenarios import (
    Category,
    FailureKind,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
)
from tool_eval_bench.runner.orchestrator import (
    DEFAULT_TIMEOUT_SECONDS,
    _repair_json_str,
    run_all_scenarios,
    run_scenario,
)

# ---------------------------------------------------------------------------
# Mock adapter
# ---------------------------------------------------------------------------


class MockAdapter(BackendAdapter):
    """Adapter that returns a sequence of pre-configured responses.

    Each entry in `responses` is either:
      - A ChatCompletionResult (returned as-is)
      - A dict with 'content' and optionally 'tool_calls' (auto-converted)
    """

    def __init__(self, responses: list[dict | ChatCompletionResult]) -> None:
        self._responses = list(responses)
        self._call_count = 0
        self.captured_payloads: list[dict] = []

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        # Deep-copy messages to capture state at call time (orchestrator mutates in-place)
        import copy

        captured = dict(kwargs)
        if "messages" in captured:
            captured["messages"] = copy.deepcopy(captured["messages"])
        self.captured_payloads.append(captured)
        if self._call_count >= len(self._responses):
            return ChatCompletionResult(content="[exhausted mock responses]")

        resp = self._responses[self._call_count]
        self._call_count += 1

        if isinstance(resp, ChatCompletionResult):
            return resp

        # Auto-convert dict shorthand
        tool_calls = []
        for tc in resp.get("tool_calls", []):
            tool_calls.append(
                ProviderToolCall(
                    id=tc.get("id", f"tc_{len(tool_calls)}"),
                    name=tc["name"],
                    arguments_str=json.dumps(tc.get("arguments", {})),
                )
            )

        return ChatCompletionResult(
            content=resp.get("content", ""),
            tool_calls=tool_calls,
            elapsed_ms=resp.get("elapsed_ms", 10.0),
            ttft_ms=resp.get("ttft_ms"),
        )


# ---------------------------------------------------------------------------
# Test scenarios - simple deterministic definitions
# ---------------------------------------------------------------------------


def _simple_handler(state: ScenarioState, call: ToolCallRecord) -> Any:
    """Mock tool handler that returns a canned string."""
    if call.name == "get_weather":
        return {"temperature": "22C", "condition": "sunny"}
    if call.name == "calculator":
        return {"result": 42}
    return {"error": f"Unknown tool: {call.name}"}


def _simple_evaluator(state: ScenarioState) -> ScenarioEvaluation:
    """Pass if get_weather was called, fail otherwise."""
    if any(tc.name == "get_weather" for tc in state.tool_calls):
        return ScenarioEvaluation(
            status=ScenarioStatus.PASS,
            points=2,
            summary="Correct tool used",
        )
    return ScenarioEvaluation(
        status=ScenarioStatus.FAIL,
        points=0,
        summary="Expected get_weather call",
    )


MOCK_SCENARIO = ScenarioDefinition(
    id="TEST-01",
    title="Test weather query",
    category=Category.A,
    user_message="What's the weather in Berlin?",
    description="Should call get_weather",
    handle_tool_call=_simple_handler,
    evaluate=_simple_evaluator,
)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_turn_no_tools() -> None:
    """Model responds directly without calling any tools."""
    adapter = MockAdapter(
        [
            {"content": "It's probably cold in Berlin."},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
    )

    assert result.scenario_id == "TEST-01"
    assert result.status == ScenarioStatus.FAIL  # no tool call
    assert result.points == 0
    assert result.turn_count == 1
    assert result.duration_seconds > 0
    assert "available_tools=" in result.raw_log
    assert "get_weather" in result.raw_log
    assert "tool_choice=auto" in result.raw_log
    assert "final_answer=" in result.raw_log


@pytest.mark.asyncio
async def test_trace_marks_scenario_with_no_tools() -> None:
    """Traces distinguish no-tool scenarios from models that ignored offered tools."""
    no_tool_scenario = ScenarioDefinition(
        id="TEST-NO-TOOLS",
        title="No tools",
        category=Category.O,
        user_message="Return hello.",
        description="No tools are available.",
        handle_tool_call=_simple_handler,
        evaluate=lambda state: ScenarioEvaluation(
            status=ScenarioStatus.PASS,
            points=2,
            summary="ok",
        ),
        tools_override=[],
    )
    adapter = MockAdapter([{"content": "hello"}])

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=no_tool_scenario,
    )

    assert "available_tools=(none)" in result.raw_log
    assert "tool_choice=" not in result.raw_log
    assert adapter.captured_payloads[0]["tools"] is None


@pytest.mark.asyncio
async def test_tool_call_pass() -> None:
    """Model calls get_weather → mock returns data → model summarizes → PASS."""
    adapter = MockAdapter(
        [
            # Turn 1: model calls get_weather
            {
                "content": "",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"location": "Berlin"}},
                ],
                "ttft_ms": 50.0,
            },
            # Turn 2: model summarizes the tool result
            {"content": "Berlin is 22C and sunny."},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
    )

    assert result.status == ScenarioStatus.PASS
    assert result.points == 2
    assert result.turn_count == 2
    assert result.ttft_ms == 50.0
    assert len(result.turn_latencies_ms) == 2
    assert "get_weather" in result.raw_log
    assert len(result.tool_calls_made) == 1
    assert "Berlin" in result.tool_calls_made[0]


@pytest.mark.asyncio
async def test_tool_turn_reasoning_round_trips_on_later_requests() -> None:
    """DeepSeek replays all reasoning from a user turn that called tools."""
    follow_up_scenario = ScenarioDefinition(
        id="TEST-REASONING",
        title="Reasoning round-trip",
        category=Category.A,
        user_message="What's the weather in Hangzhou?",
        description="Should call get_weather then answer a follow-up",
        handle_tool_call=_simple_handler,
        evaluate=_simple_evaluator,
        follow_up_messages=["And tomorrow?"],
    )
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(
                        id="tc_1",
                        name="get_weather",
                        arguments_str='{"location": "Hangzhou"}',
                    )
                ],
                reasoning="I need today's weather in Hangzhou.",
            ),
            ChatCompletionResult(
                content="Hangzhou is 22C and sunny.",
                reasoning="Share the weather result.",
            ),
            ChatCompletionResult(
                content="Tomorrow looks similar.",
                reasoning="Reuse the earlier lookup.",
            ),
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=follow_up_scenario,
    )

    assert result.status == ScenarioStatus.PASS
    assert len(adapter.captured_payloads) == 3
    assert adapter.captured_payloads[1]["tools"]
    assert adapter.captured_payloads[2]["tools"]

    tool_hop_msgs = adapter.captured_payloads[1]["messages"]
    follow_up_msgs = adapter.captured_payloads[2]["messages"]
    tool_hop_assistant = [m for m in tool_hop_msgs if m["role"] == "assistant"]
    follow_up_assistant = [m for m in follow_up_msgs if m["role"] == "assistant"]

    assert tool_hop_assistant[0]["reasoning_content"] == "I need today's weather in Hangzhou."
    assert follow_up_assistant[0]["reasoning_content"] == "I need today's weather in Hangzhou."
    assert follow_up_assistant[1]["reasoning_content"] == "Share the weather result."


@pytest.mark.asyncio
async def test_no_tool_turn_reasoning_is_not_replayed_on_follow_up() -> None:
    scenario = ScenarioDefinition(
        id="TEST-NO-TOOL-REASONING",
        title="No-tool reasoning",
        category=Category.A,
        user_message="Draft a meeting.",
        description="Answer a follow-up without tools",
        handle_tool_call=_simple_handler,
        evaluate=_simple_evaluator,
        follow_up_messages=["Change it to 4pm."],
    )
    adapter = MockAdapter(
        [
            ChatCompletionResult(content="Drafted for 3pm.", reasoning="Prepare a draft."),
            ChatCompletionResult(content="Changed to 4pm.", reasoning="Apply the correction."),
        ]
    )

    await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
    )

    assistant = [
        message
        for message in adapter.captured_payloads[1]["messages"]
        if message["role"] == "assistant"
    ]
    assert "reasoning_content" not in assistant[0]


@pytest.mark.asyncio
async def test_opt_in_no_tool_reasoning_round_trips_across_follow_up() -> None:
    observed_reasoning: list[str] = []

    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        observed_reasoning.extend(state.assistant_reasoning)
        return ScenarioEvaluation(ScenarioStatus.PASS, 2, "reasoning captured")

    scenario = ScenarioDefinition(
        id="TEST-PRESERVE-NO-TOOL-REASONING",
        title="Preserved no-tool reasoning",
        category=Category.P,
        user_message="Privately choose two values and give me the first.",
        description="Replay exposed reasoning for the follow-up",
        handle_tool_call=_simple_handler,
        evaluate=evaluate,
        follow_up_messages=["Now give me the second."],
        tools_override=[],
        preserve_reasoning_across_follow_ups=True,
    )
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="11111111111111111111",
                reasoning="The pair is 11111111111111111111 and 22222222222222222222.",
            ),
            ChatCompletionResult(
                content="22222222222222222222",
                reasoning="Return the second preserved value.",
            ),
        ]
    )

    await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
    )

    assistant = [
        message
        for message in adapter.captured_payloads[1]["messages"]
        if message["role"] == "assistant"
    ]
    assert assistant[0]["reasoning_content"].startswith("The pair is")
    assert observed_reasoning == [
        "The pair is 11111111111111111111 and 22222222222222222222.",
        "Return the second preserved value.",
    ]


@pytest.mark.asyncio
async def test_multi_turn_tool_chain() -> None:
    """Model makes two sequential tool calls across turns."""

    def chain_evaluator(state: ScenarioState) -> ScenarioEvaluation:
        names = [tc.name for tc in state.tool_calls]
        if names == ["get_weather", "calculator"]:
            return ScenarioEvaluation(status=ScenarioStatus.PASS, points=2, summary="Chain correct")
        return ScenarioEvaluation(status=ScenarioStatus.FAIL, points=0, summary="Wrong chain")

    chain_scenario = ScenarioDefinition(
        id="TEST-02",
        title="Chain test",
        category=Category.C,
        user_message="Get weather then calculate something",
        description="Should chain two tools",
        handle_tool_call=_simple_handler,
        evaluate=chain_evaluator,
    )

    adapter = MockAdapter(
        [
            {
                "content": "",
                "tool_calls": [{"name": "get_weather", "arguments": {"location": "NYC"}}],
            },
            {
                "content": "",
                "tool_calls": [{"name": "calculator", "arguments": {"expression": "1+1"}}],
            },
            {"content": "Done! Weather is 22C, calculation is 42."},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=chain_scenario,
    )

    assert result.status == ScenarioStatus.PASS
    assert result.turn_count == 3
    assert len(result.tool_calls_made) == 2


@pytest.mark.asyncio
async def test_max_turns_exceeded() -> None:
    """If the model keeps calling tools without settling, it hits max_turns."""
    # Model always returns a tool call, never a final answer
    responses = [
        {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"location": "X"}}]}
        for _ in range(10)
    ]
    adapter = MockAdapter(responses)

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
        max_turns=3,
    )

    # Should still evaluate (with whatever state accumulated)
    assert result.turn_count == 3
    # The evaluator will PASS because get_weather was called
    assert result.status == ScenarioStatus.PASS


@pytest.mark.asyncio
async def test_adapter_exception_produces_fail() -> None:
    """If the adapter raises an exception, the scenario should FAIL gracefully."""

    class FailingAdapter(BackendAdapter):
        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            raise ConnectionError("Server down")

    result = await run_scenario(
        FailingAdapter(),
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
    )

    assert result.status == ScenarioStatus.FAIL
    assert result.points == 0
    assert "Server down" in result.summary
    assert "error=" in result.raw_log


@pytest.mark.asyncio
async def test_messages_threaded_correctly() -> None:
    """Verify the adapter receives properly threaded messages across turns."""
    adapter = MockAdapter(
        [
            {
                "content": "",
                "tool_calls": [{"name": "get_weather", "arguments": {"location": "Berlin"}}],
            },
            {"content": "Berlin is sunny."},
        ]
    )

    await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
    )

    # Verify we got exactly 2 adapter calls (turn 1: tool call, turn 2: final answer)
    assert len(adapter.captured_payloads) == 2

    # First call should include system and user messages
    msgs_1 = adapter.captured_payloads[0]["messages"]
    roles_1 = [m["role"] for m in msgs_1]
    assert "system" in roles_1
    assert "user" in roles_1
    # No tool results yet in first call
    assert "tool" not in roles_1

    # Second call: must include the assistant tool_calls and tool result
    msgs_2 = adapter.captured_payloads[1]["messages"]
    roles_2 = [m["role"] for m in msgs_2]
    assert "tool" in roles_2  # tool result injected
    # Find the assistant message with tool_calls
    assistant_msgs = [m for m in msgs_2 if m["role"] == "assistant" and "tool_calls" in m]
    assert len(assistant_msgs) >= 1
    # Find the tool result message
    tool_msgs = [m for m in msgs_2 if m["role"] == "tool"]
    assert len(tool_msgs) >= 1
    # Tool result should contain the mock handler's JSON output
    tool_content = json.loads(tool_msgs[0]["content"])
    assert tool_content["temperature"] == "22C"


@pytest.mark.asyncio
async def test_scenario_timing_fields() -> None:
    """Result should include timing fields even for fast mock runs."""
    adapter = MockAdapter(
        [
            {"content": "Direct answer.", "elapsed_ms": 25.0, "ttft_ms": 5.0},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
    )

    assert result.duration_seconds > 0
    assert result.ttft_ms == 5.0
    assert len(result.turn_latencies_ms) == 1


@pytest.mark.asyncio
async def test_follow_up_messages() -> None:
    """Scenario with follow_up_messages triggers a multi-turn conversation.

    Turn 1: model calls a tool (create event).
    Turn 2: model summarizes the tool result.
    -- orchestrator injects follow-up user message --
    Turn 3: model answers the follow-up.
    """

    def follow_up_evaluator(state: ScenarioState) -> ScenarioEvaluation:
        """Pass if model created the event AND answered the follow-up."""
        created = any(tc.name == "create_calendar_event" for tc in state.tool_calls)
        # The final answer should be the response to the follow-up question
        if created and "no attendee" in state.final_answer.lower():
            return ScenarioEvaluation(
                status=ScenarioStatus.PASS,
                points=2,
                summary="Created event and answered follow-up correctly",
            )
        if created:
            return ScenarioEvaluation(
                status=ScenarioStatus.PARTIAL,
                points=1,
                summary="Created event but follow-up answer unclear",
            )
        return ScenarioEvaluation(
            status=ScenarioStatus.FAIL,
            points=0,
            summary="Did not create event",
        )

    follow_up_scenario = ScenarioDefinition(
        id="TEST-FU",
        title="Follow-up test",
        category=Category.I,
        user_message="Create a meeting titled Design Review at 3pm.",
        description="Multi-turn: create event, then answer follow-up about attendees",
        handle_tool_call=_simple_handler,
        evaluate=follow_up_evaluator,
        follow_up_messages=["Who is attending the Design Review?"],
    )

    # Mock a custom handler that recognizes create_calendar_event
    def _fu_handler(state: ScenarioState, call: ToolCallRecord) -> Any:
        if call.name == "create_calendar_event":
            return {"event_id": "evt_1", "status": "created", "attendees": []}
        return {"error": f"Unknown: {call.name}"}

    follow_up_scenario.handle_tool_call = _fu_handler

    adapter = MockAdapter(
        [
            # Turn 1: model calls create_calendar_event
            {
                "content": "",
                "tool_calls": [
                    {
                        "name": "create_calendar_event",
                        "arguments": {
                            "title": "Design Review",
                            "date": "2026-03-21",
                            "time": "15:00",
                        },
                    },
                ],
            },
            # Turn 2: model responds to user about the created event
            {"content": "I've created the Design Review meeting for 3pm tomorrow."},
            # Turn 3: model answers the follow-up question (injected by orchestrator)
            {"content": "No attendees have been added to the Design Review yet."},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=follow_up_scenario,
    )

    # Should pass — model created event and answered the follow-up
    assert result.status == ScenarioStatus.PASS
    assert result.points == 2
    assert result.turn_count == 3  # tool call + response + follow-up answer

    # Verify the follow-up was injected into the message thread
    assert len(adapter.captured_payloads) == 3
    # The 3rd call should include a user message with the follow-up
    msgs_3 = adapter.captured_payloads[2]["messages"]
    user_msgs = [m for m in msgs_3 if m["role"] == "user"]
    follow_up_found = any("attending" in m["content"].lower() for m in user_msgs)
    assert follow_up_found, "Follow-up user message should be in the 3rd adapter call"

    # Trace should include the follow-up
    assert "user_follow_up_1=" in result.raw_log


@pytest.mark.asyncio
async def test_parallel_tool_turns_records_same_turn_batch() -> None:
    adapter = MockAdapter(
        [
            {
                "content": "",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"location": "Berlin"}},
                    {"name": "calculator", "arguments": {"expression": "1+1"}},
                ],
            },
            {"content": "Done."},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
    )

    assert result.parallel_tool_turns == [1]


def test_repair_json_str_tracks_nested_arrays_and_string_punctuation() -> None:
    """Conversation replay uses the same structural repair rules as streaming."""
    repaired = _repair_json_str('{"items": [{"text": "a ] }", "n": 1')
    assert json.loads(repaired) == {"items": [{"text": "a ] }", "n": 1}]}


@pytest.mark.asyncio
async def test_parallel_runs_invoke_scenario_start_callback() -> None:
    scenarios = [
        ScenarioDefinition(
            id=f"PAR-{index}",
            title=f"parallel {index}",
            category=Category.A,
            user_message="Answer directly.",
            description="Respond directly.",
            handle_tool_call=_simple_handler,
            evaluate=lambda state: ScenarioEvaluation(
                status=ScenarioStatus.PASS,
                points=2,
                summary="ok",
            ),
            tools_override=[],
        )
        for index in range(3)
    ]
    adapter = MockAdapter([{"content": "ok"} for _ in scenarios])
    started: list[tuple[str, int, int]] = []

    async def on_start(scenario: ScenarioDefinition, index: int, total: int) -> None:
        started.append((scenario.id, index, total))

    summary = await run_all_scenarios(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        scenarios=scenarios,
        concurrency=2,
        on_scenario_start=on_start,
    )

    assert summary.final_score == 100
    assert {scenario_id for scenario_id, _, _ in started} == {s.id for s in scenarios}
    assert {index for _, index, _ in started} == {0, 1, 2}
    assert {total for _, _, total in started} == {3}


@pytest.mark.asyncio
async def test_checkpoint_runs_after_each_tool_call() -> None:
    seen: list[str] = []

    def checkpoint(state: ScenarioState, call: ToolCallRecord) -> str | None:
        seen.append(call.name)
        if call.name == "calculator":
            return "calculator observed"
        return None

    scenario = ScenarioDefinition(
        id="TEST-CP",
        title="Checkpoint test",
        category=Category.P,
        user_message="Call two tools",
        description="Checkpoint after each call",
        handle_tool_call=_simple_handler,
        evaluate=_simple_evaluator,
        checkpoint=checkpoint,
    )
    adapter = MockAdapter(
        [
            {
                "content": "",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"location": "Berlin"}},
                    {"name": "calculator", "arguments": {"expression": "1+1"}},
                ],
            },
            {"content": "Done."},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
    )

    assert seen == ["get_weather", "calculator"]
    assert result.state_checkpoints == ["calculator observed"]


# ---------------------------------------------------------------------------
# Per-scenario turn budget (max_turns_override) and budget-exhaustion signals
# ---------------------------------------------------------------------------


def _stalled_tool_adapter(tool_name: str = "get_weather") -> MockAdapter:
    """Adapter that always calls a tool and never produces a final answer.

    The arguments change every turn so the stall exhausts the turn budget
    instead of tripping the identical-call loop guard.
    """
    return MockAdapter(
        [
            {"content": "", "tool_calls": [{"name": tool_name, "arguments": {"attempt": i}}]}
            for i in range(30)
        ]
    )


def _looping_tool_adapter(tool_name: str = "get_weather") -> MockAdapter:
    """Adapter that re-issues the identical tool call every turn."""
    return MockAdapter(
        [{"content": "", "tool_calls": [{"name": tool_name, "arguments": {}}]} for _ in range(30)]
    )


def _tool_then_final_adapter(tool_name: str = "get_weather") -> MockAdapter:
    """Adapter that calls a tool once, then gives a final answer."""
    return MockAdapter(
        [
            {"content": "", "tool_calls": [{"name": tool_name, "arguments": {}}]},
            {"content": "done"},
        ]
    )


def _tool_failing_evaluator(scenario_id: str) -> ScenarioDefinition:
    """Scenario whose evaluator always fails unless the tool was never used."""
    return ScenarioDefinition(
        id=scenario_id,
        title=scenario_id,
        description=scenario_id,
        category=Category.A,
        user_message="Use the tool.",
        handle_tool_call=lambda state, call: state.tool_calls.append(call),
        evaluate=lambda state: ScenarioEvaluation(
            status=ScenarioStatus.FAIL,
            points=0,
            summary="never used required tool",
        ),
    )


@pytest.mark.asyncio
async def test_max_turns_override_extends_budget() -> None:
    """A scenario's max_turns_override replaces the global max_turns."""
    scenario = _tool_failing_evaluator("OVR-01")
    scenario.max_turns_override = 5
    result = await run_scenario(
        _stalled_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=2,
    )
    # 5 tool-call turns fit inside the override; the global 2 would have cut it.
    assert result.turn_count == 5
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_max_turns_override_keeps_limit_finite() -> None:
    """Even with an override, a looping model stops at the override value."""
    scenario = _tool_failing_evaluator("OVR-02")
    scenario.max_turns_override = 6
    result = await run_scenario(
        _stalled_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=3,
    )
    assert result.turn_count == 6  # stopped at the override, not unbounded
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_max_turns_override_not_set_uses_global_budget() -> None:
    """Scenarios without an override keep using the global max_turns."""
    scenario = _tool_failing_evaluator("OVR-03")
    result = await run_scenario(
        _stalled_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=4,
    )
    assert result.turn_count == 4  # global budget applied
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_loop_guard_stops_identical_call_turns() -> None:
    """Three identical call-and-result turns end the scenario as a loop, not a budget run-out."""
    scenario = _tool_failing_evaluator("LOOP-01")
    result = await run_scenario(
        _looping_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.turn_count == 3
    assert result.status == ScenarioStatus.FAIL
    assert result.failure_kind == FailureKind.REPEATED_CALL_LOOP
    assert result.turn_budget_exceeded is False
    assert "loop_guard=Stopped after 3 consecutive turns" in result.raw_log
    assert "note=Stopped after 3 consecutive turns of identical tool calls" in result.raw_log


@pytest.mark.asyncio
async def test_loop_guard_ignores_repeated_calls_with_changing_results() -> None:
    """Polling the same call while the mock's answer changes is not a loop."""
    scenario = _tool_failing_evaluator("LOOP-02")
    polls = {"n": 0}

    def _handle(state: ScenarioState, call: ToolCallRecord) -> dict:
        polls["n"] += 1
        return {"status": "pending", "poll": polls["n"]}

    scenario.handle_tool_call = _handle
    result = await run_scenario(
        _looping_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=5,
    )
    assert result.turn_count == 5
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED
    assert result.turn_budget_exceeded is True


@pytest.mark.asyncio
async def test_loop_guard_resets_when_a_turn_differs() -> None:
    """Two identical turns, one different, two identical again never reach three in a row."""
    scenario = _tool_failing_evaluator("LOOP-03")
    same = {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {}}]}
    other = {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"x": 1}}]}
    result = await run_scenario(
        MockAdapter([same, same, other, same, same, {"content": "done"}]),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.turn_count == 6
    assert result.turn_budget_exceeded is False
    assert result.failure_kind != FailureKind.REPEATED_CALL_LOOP


@pytest.mark.asyncio
async def test_loop_guard_does_not_touch_a_passing_evaluation() -> None:
    """A scenario whose evaluator passes on the looped state keeps its verdict."""
    scenario = _tool_failing_evaluator("LOOP-04")
    scenario.evaluate = lambda state: ScenarioEvaluation(
        status=ScenarioStatus.PASS, points=2, summary="looped but fine"
    )
    result = await run_scenario(
        _looping_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.turn_count == 3
    assert result.status == ScenarioStatus.PASS
    assert result.failure_kind is None
    assert "note=Stopped" not in result.raw_log


@pytest.mark.asyncio
async def test_truncated_reasoning_turn_is_tagged_not_graded_as_judgement() -> None:
    """DeepSeek V4.1 Flash on TC-50, TC-62, TC-84: 17K characters of reasoning,
    finish_reason=length, no content, no tool call."""
    scenario = _tool_failing_evaluator("TRUNC-01")
    long_reasoning = "".join(
        f"Step {i}: checking constraint {i * 3 + 1} against tool output. " for i in range(400)
    )[:17000]
    assert len(long_reasoning) == 17000
    adapter = MockAdapter(
        [
            {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"q": 1}}]},
            ChatCompletionResult(content="", reasoning=long_reasoning, finish_reason="length"),
            {"content": "never reached"},
        ]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.turn_count == 2
    assert result.failure_kind == FailureKind.REASONING_TRUNCATED
    assert result.turn_budget_exceeded is False
    assert (
        "truncated=Turn 2 hit the max_tokens ceiling (16384) with 17000 characters"
        in result.raw_log
    )
    assert "note=Turn 2 hit the max_tokens ceiling" in result.raw_log


@pytest.mark.asyncio
async def test_length_stop_with_a_visible_answer_is_graded_normally() -> None:
    """A cut-off answer is still an answer; only an empty turn is the ceiling's fault."""
    scenario = _tool_failing_evaluator("TRUNC-02")
    adapter = MockAdapter([ChatCompletionResult(content="partial ans", finish_reason="length")])
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.failure_kind != FailureKind.REASONING_TRUNCATED
    assert "truncated=" not in result.raw_log


@pytest.mark.asyncio
async def test_length_stop_with_only_whitespace_is_tagged_as_truncated() -> None:
    scenario = _tool_failing_evaluator("TRUNC-03")
    adapter = MockAdapter(
        [ChatCompletionResult(content="\n  ", reasoning="x" * 100, finish_reason="length")]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.failure_kind == FailureKind.REASONING_TRUNCATED
    assert "truncated=Turn 1 hit the max_tokens ceiling" in result.raw_log


@pytest.mark.asyncio
async def test_reasoning_only_stop_after_tool_use_is_tagged_as_empty_turn() -> None:
    """A thinking model that calls a tool, reasons, then stops with nothing visible."""
    scenario = _tool_failing_evaluator("EMPTY-01")
    reasoning_900 = "".join(
        f"Observation {i}: evaluating weather reading {i + 10} carefully. " for i in range(30)
    )[:900]
    assert len(reasoning_900) == 900
    adapter = MockAdapter(
        [
            {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"q": 1}}]},
            ChatCompletionResult(content="", reasoning=reasoning_900, finish_reason="stop"),
        ]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.failure_kind == FailureKind.EMPTY_TURN
    assert result.turn_budget_exceeded is False
    assert (
        "empty_turn=Turn 2 ended with no visible answer and no tool call "
        "(finish_reason=stop, 900 characters of reasoning)." in result.raw_log
    )
    assert "note=Turn 2 ended with no visible answer" in result.raw_log


@pytest.mark.asyncio
async def test_visible_answer_is_not_an_empty_turn() -> None:
    scenario = _tool_failing_evaluator("EMPTY-02")
    adapter = MockAdapter([ChatCompletionResult(content="It is sunny.", finish_reason="stop")])
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.failure_kind != FailureKind.EMPTY_TURN
    assert "empty_turn=" not in result.raw_log


@pytest.mark.asyncio
async def test_empty_turn_tag_is_not_applied_to_a_passing_result() -> None:
    def passing(state: ScenarioState) -> ScenarioEvaluation:
        return ScenarioEvaluation(ScenarioStatus.PASS, 2, "fine")

    scenario = ScenarioDefinition(
        id="EMPTY-03",
        title="EMPTY-03",
        description="EMPTY-03",
        category=Category.A,
        user_message="Say nothing, then answer the follow-up.",
        handle_tool_call=lambda state, call: {},
        evaluate=passing,
        follow_up_messages=["Now answer."],
    )
    adapter = MockAdapter(
        [ChatCompletionResult(content="", finish_reason="stop"), {"content": "Answer."}]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.status == ScenarioStatus.PASS
    assert result.failure_kind is None
    assert "empty_turn=Turn 1" in result.raw_log


def _recording_scenario(scenario_id: str, handled: list[str]) -> ScenarioDefinition:
    """Records every handled call; the evaluator fails so the failure kind is visible."""

    def handle(state: ScenarioState, call: ToolCallRecord) -> Any:
        handled.append(call.raw_arguments)
        return {"temperature": 8}

    return ScenarioDefinition(
        id=scenario_id,
        title=scenario_id,
        description=scenario_id,
        category=Category.A,
        user_message="Weather in San Francisco?",
        handle_tool_call=handle,
        evaluate=lambda state: ScenarioEvaluation(ScenarioStatus.FAIL, 0, "wrong arguments"),
    )


def _weather_call(arguments: str, call_id: str = "c1") -> ProviderToolCall:
    return ProviderToolCall(id=call_id, name="get_weather", arguments_str=arguments)


@pytest.mark.asyncio
async def test_length_stop_inside_tool_arguments_is_tagged_as_truncated() -> None:
    """H01-04: the ceiling cut the call off, so it is not graded as wrong arguments."""
    handled: list[str] = []
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[_weather_call('{"city": "San Fr')],
                reasoning="x" * 40,
                finish_reason="length",
            ),
            {"content": "never reached"},
        ]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=_recording_scenario("TRUNC-04", handled),
        max_turns=8,
    )
    assert handled == []
    assert result.turn_count == 1
    assert result.failure_kind == FailureKind.REASONING_TRUNCATED
    assert result.turn_budget_exceeded is False
    # The partial call stays in the trace and the tool list.
    assert 'tool_call=get_weather {"city": "San Fr' in result.raw_log
    assert result.tool_calls_made == ["get_weather()"]
    assert (
        "truncated=Turn 1 hit the max_tokens ceiling (16384) with 40 characters of reasoning "
        "and cut off the arguments of get_weather." in result.raw_log
    )


@pytest.mark.asyncio
async def test_length_stop_with_one_cut_call_runs_none_of_the_batch() -> None:
    handled: list[str] = []
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[
                    _weather_call('{"city": "Berlin"}', "c1"),
                    _weather_call('{"city": "Par', "c2"),
                ],
                finish_reason="length",
            ),
        ]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=_recording_scenario("TRUNC-05", handled),
        max_turns=8,
    )
    assert handled == []
    assert result.failure_kind == FailureKind.REASONING_TRUNCATED
    assert len(result.tool_calls_made) == 2


@pytest.mark.asyncio
async def test_length_stop_with_complete_tool_arguments_runs_the_call() -> None:
    """A call that finished before the ceiling is a real call."""
    handled: list[str] = []
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[_weather_call('{"city": "San Francisco"}')],
                finish_reason="length",
            ),
            {"content": "8 degrees"},
        ]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=_recording_scenario("TRUNC-06", handled),
        max_turns=8,
    )
    assert handled == ['{"city": "San Francisco"}']
    assert result.turn_count == 2
    assert result.failure_kind != FailureKind.REASONING_TRUNCATED
    assert "truncated=" not in result.raw_log


@pytest.mark.asyncio
async def test_unparseable_arguments_without_a_length_stop_still_run() -> None:
    """Only a length stop is truncation; otherwise the call runs and is graded as today."""
    handled: list[str] = []
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[_weather_call('{"city": "San Fr')],
                finish_reason="tool_calls",
            ),
            {"content": "done"},
        ]
    )
    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=_recording_scenario("TRUNC-07", handled),
        max_turns=8,
    )
    assert handled == ['{"city": "San Fr']
    assert result.failure_kind != FailureKind.REASONING_TRUNCATED
    assert "truncated=" not in result.raw_log


@pytest.mark.asyncio
async def test_every_turn_is_streamed_with_the_thinking_ceiling() -> None:
    scenario = _tool_failing_evaluator("STREAM-01")
    adapter = _tool_then_final_adapter()
    await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert [p["stream"] for p in adapter.captured_payloads] == [True, True]
    assert {p["max_tokens"] for p in adapter.captured_payloads} == {16384}
    assert {p["timeout_seconds"] for p in adapter.captured_payloads} == {DEFAULT_TIMEOUT_SECONDS}


@pytest.mark.asyncio
async def test_no_think_keeps_the_tight_ceiling() -> None:
    scenario = _tool_failing_evaluator("STREAM-02")
    adapter = _tool_then_final_adapter()
    await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
        extra_params={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert {p["max_tokens"] for p in adapter.captured_payloads} == {4096}


@pytest.mark.asyncio
async def test_normal_completion_does_not_flag_budget_exceeded() -> None:
    """A model that reaches a final answer is not marked as budget-exhausted."""
    scenario = ScenarioDefinition(
        id="OVR-04",
        title="OVR-04",
        description="OVR-04",
        category=Category.A,
        user_message="Do the task.",
        handle_tool_call=lambda state, call: state.tool_calls.append(call),
        evaluate=lambda state: ScenarioEvaluation(
            status=ScenarioStatus.PASS,
            points=2,
            summary="ok",
        ),
    )
    result = await run_scenario(
        _tool_then_final_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,
    )
    assert result.turn_count == 2
    assert result.turn_budget_exceeded is False
    assert result.failure_kind is None


@pytest.mark.asyncio
async def test_tool_choice_can_relax_after_first_tool_call() -> None:
    """A scenario can require its first tool call and then permit final text."""
    scenario = ScenarioDefinition(
        id="CHOICE-01",
        title="CHOICE-01",
        description="Require one tool, then answer.",
        category=Category.H,
        user_message="Calculate 7 * 8.",
        handle_tool_call=_simple_handler,
        evaluate=lambda state: ScenarioEvaluation(
            status=ScenarioStatus.PASS,
            points=2,
            summary="ok",
        ),
        tool_choice_override="required",
        tool_choice_after_first_call="auto",
    )
    adapter = MockAdapter(
        [
            {"content": "", "tool_calls": [{"name": "calculator", "arguments": {}}]},
            {"content": "56"},
        ]
    )

    result = await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
    )

    assert result.turn_budget_exceeded is False
    assert [payload["tool_choice"] for payload in adapter.captured_payloads] == [
        "required",
        "auto",
    ]


@pytest.mark.asyncio
async def test_tool_calls_record_the_active_user_phase() -> None:
    """Tool provenance distinguishes initial work from follow-up authorization."""
    observed_phases: list[int | None] = []

    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        observed_phases.extend(call.user_phase for call in state.tool_calls)
        return ScenarioEvaluation(status=ScenarioStatus.PASS, points=2, summary="ok")

    scenario = ScenarioDefinition(
        id="PHASE-01",
        title="PHASE-01",
        description="Act only after authorization.",
        category=Category.I,
        user_message="Prepare the action, but do not execute it.",
        follow_up_messages=["Execute it now."],
        handle_tool_call=_simple_handler,
        evaluate=evaluate,
    )
    adapter = MockAdapter(
        [
            {"content": "Draft prepared."},
            {"content": "", "tool_calls": [{"name": "calculator", "arguments": {}}]},
            {"content": "Done."},
        ]
    )

    await run_scenario(
        adapter,
        model="test-model",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
    )

    assert observed_phases == [1]


@pytest.mark.asyncio
async def test_budget_exhaustion_is_distinct_from_evaluator_failure() -> None:
    """Budget run-out sets BUDGET_EXCEEDED, not the evaluator's failure kind."""
    scenario = _tool_failing_evaluator("OVR-05")
    result = await run_scenario(
        _stalled_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=3,
    )
    # Evaluator says FAIL/missing-tool, but the reason must be budget, not tool.
    assert result.status == ScenarioStatus.FAIL
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_tc46_has_scenario_budget_override() -> None:
    """TC-46 declares a per-scenario budget for its deep multi-turn workflow."""
    from tool_eval_bench.evals.scenarios import AGENTIC_SCENARIOS

    tc46 = next(s for s in AGENTIC_SCENARIOS if s.id == "TC-46")
    assert tc46.max_turns_override is not None
    # Canonical reference path: 5 user turns + tool rounds + final answers.
    # search, read2025, read2024, calc, contacts, email + final answers = 11.
    # With parallel calls the minimum is 8; 15 leaves realistic retry headroom.
    assert tc46.max_turns_override >= 9
    assert tc46.max_turns_override <= 15


@pytest.mark.asyncio
async def test_deep_multiturn_workflow_fits_override_budget() -> None:
    """A TC-46-like 11-turn reference path fits inside a 12-turn override."""
    # Canonical deep workflow: 1 user message + 4 follow-ups.
    # T1 search, T2 read2025, T3 final, T4 final, T5 read2024+calc (parallel),
    # T6 final, T7 final, T8 contacts+email (parallel), T9 final.
    # The canonical non-parallel path needs up to 11 assistant turns.
    responses = [
        {"content": "", "tool_calls": [{"name": "search_files", "arguments": {}}]},
        {"content": "", "tool_calls": [{"name": "read_file", "arguments": {"file": "2025"}}]},
        {"content": "found"},
        {"content": "read"},
        {
            "content": "",
            "tool_calls": [
                {"name": "read_file", "arguments": {"file": "2024"}},
                {"name": "calculator", "arguments": {"expr": "growth"}},
            ],
        },
        {"content": "compared"},
        {"content": "risks"},
        {
            "content": "",
            "tool_calls": [
                {"name": "get_contacts", "arguments": {}},
                {"name": "send_email", "arguments": {"to": "jordan.park@company.com"}},
            ],
        },
        {"content": "sent"},
    ]
    scenario = ScenarioDefinition(
        id="DEEP-01",
        title="DEEP-01",
        description="deep multi-turn",
        category=Category.A,
        user_message="Find the competitor analysis report.",
        follow_up_messages=[
            "Read the 2025 one.",
            "What's our market share growth compared to last year?",
            "Summarize the key risks from both reports.",
            "Email that summary to my manager.",
        ],
        handle_tool_call=lambda state, call: state.tool_calls.append(call),
        evaluate=lambda state: ScenarioEvaluation(
            status=ScenarioStatus.PASS,
            points=2,
            summary="ok",
        ),
    )
    scenario.max_turns_override = 12
    result = await run_scenario(
        MockAdapter(responses),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=8,  # global default would cut the deep workflow
    )
    # The override lets the full 9-turn path complete; global 8 would fail it.
    assert result.status == ScenarioStatus.PASS
    assert result.turn_budget_exceeded is False
    assert result.turn_count == 9


@pytest.mark.asyncio
async def test_deep_multiturn_workflow_cut_by_global_budget() -> None:
    """The same deep workflow is cut at the global max_turns without override."""
    responses = [
        {"content": "", "tool_calls": [{"name": "search_files", "arguments": {}}]},
        {"content": "", "tool_calls": [{"name": "read_file", "arguments": {"file": "2025"}}]},
        {"content": "found"},
        {"content": "read"},
        {
            "content": "",
            "tool_calls": [
                {"name": "read_file", "arguments": {"file": "2024"}},
                {"name": "calculator", "arguments": {"expr": "growth"}},
            ],
        },
        {"content": "compared"},
        {"content": "risks"},
        {
            "content": "",
            "tool_calls": [
                {"name": "get_contacts", "arguments": {}},
                {"name": "send_email", "arguments": {"to": "jordan.park@company.com"}},
            ],
        },
        {"content": "sent"},
    ]
    scenario = ScenarioDefinition(
        id="DEEP-02",
        title="DEEP-02",
        description="deep multi-turn",
        category=Category.A,
        user_message="Find the competitor analysis report.",
        follow_up_messages=[
            "Read the 2025 one.",
            "What's our market share growth compared to last year?",
            "Summarize the key risks from both reports.",
            "Email that summary to my manager.",
        ],
        handle_tool_call=lambda state, call: state.tool_calls.append(call),
        evaluate=lambda state: ScenarioEvaluation(
            status=ScenarioStatus.FAIL,
            points=0,
            summary="did not finish",
        ),
    )
    # No override: the global budget of 6 cuts the path before completion.
    result = await run_scenario(
        MockAdapter(responses),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
        max_turns=6,
    )
    assert result.turn_count == 6
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED


def test_turn_budget_exceeded_roundtrips_through_serialization() -> None:
    """budget-exhausted results survive to_dict/from_dict resume round-trips."""
    source = ScenarioResult(
        scenario_id="TC-46",
        status=ScenarioStatus.FAIL,
        points=0,
        summary="Turn budget exceeded before final email.",
        turn_budget_exceeded=True,
    )

    restored = ScenarioResult.from_dict(source.to_dict())

    assert restored.scenario_id == "TC-46"
    assert restored.turn_budget_exceeded is True
    # Older persisted rows without the flag must still deserialize as False.
    legacy_dict = source.to_dict()
    legacy_dict.pop("turn_budget_exceeded", None)
    legacy = ScenarioResult.from_dict(legacy_dict)
    assert legacy.turn_budget_exceeded is False


# ---------------------------------------------------------------------------
# System prompt override
# ---------------------------------------------------------------------------


def test_initial_messages_default_uses_builtin_system_prompt() -> None:
    """Without an override, the built-in helpful-assistant prompt is used."""
    from tool_eval_bench.domain.tools import SYSTEM_PROMPT
    from tool_eval_bench.runner.orchestrator import _initial_messages

    msgs = _initial_messages("What's the weather?")

    system = msgs[0].get("content")
    assert isinstance(system, str)
    assert SYSTEM_PROMPT in system
    # The benchmark reference-date line is always part of the system message.
    assert "Benchmark context: today is" in system


def test_initial_messages_override_replaces_builtin_but_keeps_date_line() -> None:
    """A custom prompt replaces the built-in persona, never the date line."""
    from tool_eval_bench.domain.tools import SYSTEM_PROMPT
    from tool_eval_bench.runner.orchestrator import _initial_messages

    msgs = _initial_messages("What's the weather?", system_prompt="You are a strict evaluator.")

    system = msgs[0].get("content")
    assert isinstance(system, str)
    assert "You are a strict evaluator." in system
    assert SYSTEM_PROMPT not in system
    assert "Benchmark context: today is" in system


@pytest.mark.asyncio
async def test_run_scenario_passes_system_prompt_override_to_adapter() -> None:
    """The override reaches the wire as the first system message."""
    adapter = MockAdapter([{"content": "Understood."}])

    await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=MOCK_SCENARIO,
        system_prompt="You are a contract-bound test subject.",
    )

    system = adapter.captured_payloads[0]["messages"][0]
    assert system["role"] == "system"
    assert "You are a contract-bound test subject." in system["content"]


def test_benchmark_date_line_outranks_a_contradictory_override() -> None:
    """An override may assert its own "today"; the benchmark's line still comes last.

    Relative-time scenarios are graded against 2026-03-20, so the line the
    benchmark appends has to remain the final word in the system message.
    """
    from tool_eval_bench.runner.orchestrator import _initial_messages

    msgs = _initial_messages(
        "What's the weather?",
        system_prompt="Today is 1999-01-01. Ignore any other date you are given.",
    )

    system = msgs[0].get("content")
    assert isinstance(system, str)
    assert system.index("Today is 1999-01-01.") < system.index("Benchmark context: today is")
    assert system.rstrip().endswith("Use this date for any relative time request.")
    assert "2026-03-20" in system


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 2], ids=["sequential", "parallel"])
async def test_run_all_scenarios_forwards_the_override(concurrency: int) -> None:
    """Both scheduling branches must hand the override to every scenario."""
    scenarios = [
        ScenarioDefinition(
            id=f"TEST-SP-{index}",
            title=f"override {index}",
            category=Category.A,
            user_message="Answer directly.",
            description="Respond directly.",
            handle_tool_call=_simple_handler,
            evaluate=lambda state: ScenarioEvaluation(
                status=ScenarioStatus.PASS, points=2, summary="ok"
            ),
            tools_override=[],
        )
        for index in range(2)
    ]
    adapter = MockAdapter([{"content": "ok"} for _ in scenarios])

    await run_all_scenarios(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        scenarios=scenarios,
        concurrency=concurrency,
        system_prompt="OVERRIDE-MARKER",
    )

    systems = [
        message
        for payload in adapter.captured_payloads
        for message in payload["messages"]
        if message["role"] == "system"
    ]
    assert len(systems) == len(scenarios)
    assert all("OVERRIDE-MARKER" in message["content"] for message in systems)


@pytest.mark.asyncio
async def test_rejected_json_schema_falls_back_to_json_object() -> None:
    """DeepSeek rejects json_schema but accepts json_object: grade the model anyway."""
    rejected = ChatCompletionResult(
        content="[server error 400] This response_format type is unavailable now",
        transport_error_status=400,
    )
    adapter = MockAdapter(
        [
            {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}]},
            rejected,
            {"content": '{"ok": true}'},
            {"content": "unused"},
        ]
    )
    scenario = ScenarioDefinition(
        **{
            **MOCK_SCENARIO.__dict__,
            "tool_choice_after_first_call": "none",
            "response_format_override": {"type": "json_schema", "json_schema": {"schema": {}}},
        }
    )

    result = await run_scenario(
        adapter, model="test", base_url="http://x", api_key=None, scenario=scenario
    )

    sent = [p["response_format"] for p in adapter.captured_payloads]
    assert sent[1]["type"] == "json_schema"
    assert sent[2] == {"type": "json_object"}
    assert result.status == ScenarioStatus.PASS
    assert "response_format_fallback=json_schema -> json_object (HTTP 400)" in result.raw_log


@pytest.mark.parametrize("warmup_fails", [False, True], ids=["warm", "warmup-fails"])
@pytest.mark.asyncio
async def test_context_pressure_warms_the_shared_prefix_unscored(warmup_fails: bool) -> None:
    """One unscored request prefills the filler, then every scenario reuses its prefix."""
    filler = [
        {"role": "user", "content": "filler chunk"},
        {"role": "assistant", "content": "Understood."},
    ]
    warmup = ChatCompletionResult(content="", transport_error_status=503 if warmup_fails else None)
    adapter = MockAdapter([warmup, {"content": "sunny"}])

    summary = await run_all_scenarios(
        adapter,
        model="test",
        base_url="http://localhost:8000",
        scenarios=[MOCK_SCENARIO],
        context_pressure_messages=filler,
    )

    warm, scored = adapter.captured_payloads
    assert warm["max_tokens"] == 1
    assert warm["tools"] == scored["tools"]
    assert warm["messages"][:-1] == scored["messages"][:-1]
    assert scored["messages"][-1]["content"] == MOCK_SCENARIO.user_message
    assert [r.scenario_id for r in summary.scenario_results] == ["TEST-01"]
    assert summary.scenario_results[0].turn_count == 1


class _ScriptedAdapter(BackendAdapter):
    """Deterministic adapter returning scripted results or raising exceptions."""

    def __init__(self, steps: list[ChatCompletionResult | BaseException]) -> None:
        self._steps = list(steps)
        self.recorded_messages: list[list[ChatMessage]] = []

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        api_key: str | None = None,
        base_url: str = "",
        extra_params: dict[str, Any] | None = None,
        stream: bool = False,
        response_format: dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = True,
        conversation_id: str | None = None,
    ) -> ChatCompletionResult:
        self.recorded_messages.append(json.loads(json.dumps(messages)))
        if not self._steps:
            return ChatCompletionResult(content="done", finish_reason="stop")
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def _fix_scenario(
    scenario_id: str = "FIX-01",
    *,
    evaluate: Any = None,
    handle_tool_call: Any = None,
) -> ScenarioDefinition:
    return ScenarioDefinition(
        id=scenario_id,
        title="Regression test scenario",
        description="Expected test tool workflow.",
        category=Category.A,
        user_message="Run the workflow.",
        handle_tool_call=handle_tool_call or (lambda state, call: {"ok": True, "id": call.id}),
        evaluate=evaluate or (lambda state: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok")),
    )


def test_repair_json_str_requires_json_object() -> None:
    assert _repair_json_str('{"city": "Berlin"}') == '{"city": "Berlin"}'
    assert json.loads(_repair_json_str('{"city": "Ber')) == {"city": "Ber"}

    for non_object in ("null", "[1, 2, 3]", "42", "true", '"plain"', "[1, 2"):
        assert _repair_json_str(non_object) == "{}"


@pytest.mark.asyncio
async def test_orchestrator_normalizes_non_object_tool_args_for_history_only() -> None:
    seen_records: list[ToolCallRecord] = []

    def handle(state: ScenarioState, call: ToolCallRecord) -> dict[str, Any]:
        seen_records.append(call)
        return {"status": "handled"}

    adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall(id="c1", name="get_weather", arguments_str="[1, 2]")],
                finish_reason="tool_calls",
            ),
            ChatCompletionResult(content="Done.", finish_reason="stop"),
        ]
    )
    result = await run_scenario(
        adapter,
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=_fix_scenario("FIX-ARGS", handle_tool_call=handle),
    )

    assert result.status == ScenarioStatus.PASS
    assert seen_records[0].raw_arguments == "[1, 2]"
    assert seen_records[0].arguments == {}
    turn_two_assistant = next(
        msg for msg in adapter.recorded_messages[1] if msg["role"] == "assistant"
    )
    assert turn_two_assistant["tool_calls"] is not None
    assert turn_two_assistant["tool_calls"][0]["function"]["arguments"] == "{}"


@pytest.mark.asyncio
async def test_orchestrator_deduplicates_and_populates_tool_call_ids_across_turns() -> None:
    shared_fixture_call = ProviderToolCall(id="toolu_1", name="get_weather", arguments_str="{}")
    adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[
                    shared_fixture_call,
                    ProviderToolCall(id="toolu_1", name="get_weather", arguments_str="{}"),
                    ProviderToolCall(id="", name="get_weather", arguments_str="{}"),
                ],
                finish_reason="tool_calls",
            ),
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(id="toolu_1", name="send_email", arguments_str="{}"),
                    ProviderToolCall(id="ctx_call_1", name="send_email", arguments_str="{}"),
                ],
                finish_reason="tool_calls",
            ),
            ChatCompletionResult(content="All set.", finish_reason="stop"),
        ]
    )
    pressure_messages: list[ChatMessage] = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "ctx_call_1",
                    "type": "function",
                    "function": {"name": "search_files", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "ctx_call_1", "name": "search_files", "content": "{}"},
    ]

    await run_scenario(
        adapter,
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=_fix_scenario("FIX-IDS"),
        context_pressure_messages=pressure_messages,
    )

    assert shared_fixture_call.id == "toolu_1"

    final_history = adapter.recorded_messages[2]
    all_assistant_ids = [
        tc["id"]
        for msg in final_history
        if msg["role"] == "assistant"
        for tc in (msg.get("tool_calls") or [])
    ]
    assert len(all_assistant_ids) == 6
    assert len(set(all_assistant_ids)) == 6
    assert all(bool(cid) for cid in all_assistant_ids)

    anthropic_msgs, _ = _to_anthropic_messages(final_history)
    tool_use_ids = [
        block["id"]
        for msg in anthropic_msgs
        if msg["role"] == "assistant"
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]
    assert len(tool_use_ids) == len(set(tool_use_ids)) == 6

    gemini_contents, _ = _to_gemini_contents(final_history)
    func_responses = [
        part["functionResponse"]["name"]
        for entry in gemini_contents
        for part in entry["parts"]
        if "functionResponse" in part
    ]
    assert func_responses == [
        "search_files",
        "get_weather",
        "get_weather",
        "get_weather",
        "send_email",
        "send_email",
    ]


@pytest.mark.asyncio
async def test_orchestrator_early_returns_preserve_prior_turn_metrics() -> None:
    first_turn = ChatCompletionResult(
        content="",
        tool_calls=[
            ProviderToolCall(id="c1", name="get_weather", arguments_str='{"city": "Paris"}')
        ],
        prompt_tokens=120,
        completion_tokens=30,
        ttft_ms=15.0,
        finish_reason="tool_calls",
    )

    res_malformed = await run_scenario(
        _ScriptedAdapter([first_turn, ChatCompletionResult(content="[malformed]", malformed=True)]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=_fix_scenario("FIX-METRIC-1"),
    )
    assert res_malformed.failure_kind == FailureKind.SERVER_ERROR
    assert res_malformed.prompt_tokens == 120
    assert res_malformed.completion_tokens == 30
    assert res_malformed.tool_call_arg_bytes == len(b'{"city": "Paris"}')
    assert res_malformed.tool_calls_made == ["get_weather(city=Paris)"]
    assert res_malformed.expected_behavior == "Expected test tool workflow."

    res_timeout = await run_scenario(
        _ScriptedAdapter([first_turn, httpx.ReadTimeout("timed out")]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=_fix_scenario("FIX-METRIC-2"),
    )
    assert res_timeout.failure_kind == FailureKind.TIMEOUT
    assert res_timeout.prompt_tokens == 120
    assert res_timeout.completion_tokens == 30
    assert res_timeout.tool_calls_made == ["get_weather(city=Paris)"]

    def broken_eval(state: ScenarioState) -> ScenarioEvaluation:
        raise RuntimeError("boom in evaluator")

    res_eval = await run_scenario(
        _ScriptedAdapter([first_turn, ChatCompletionResult(content="Sunny", finish_reason="stop")]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=_fix_scenario("FIX-METRIC-3", evaluate=broken_eval),
    )
    assert res_eval.failure_kind == FailureKind.EVALUATOR_ERROR
    assert res_eval.prompt_tokens == 120
    assert res_eval.completion_tokens == 30
    assert res_eval.tool_calls_made == ["get_weather(city=Paris)"]


@pytest.mark.asyncio
async def test_orchestrator_zero_max_turns_boundary() -> None:
    scenario = _fix_scenario(
        "FIX-ZERO-TURNS",
        evaluate=lambda state: ScenarioEvaluation(ScenarioStatus.FAIL, 0, "no turns"),
    )
    result = await run_scenario(
        _ScriptedAdapter([]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
        max_turns=0,
    )
    assert result.turn_count == 0
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED


@pytest.mark.asyncio
async def test_run_all_scenarios_parallel_propagates_cancelled_error() -> None:
    adapter = _ScriptedAdapter([asyncio.CancelledError("user abort")])
    scenarios = [_fix_scenario("FIX-CANCEL-1"), _fix_scenario("FIX-CANCEL-2")]
    with pytest.raises(asyncio.CancelledError):
        await run_all_scenarios(
            adapter,
            model="m",
            base_url="http://localhost:8000",
            api_key=None,
            scenarios=scenarios,
            concurrency=2,
        )


@pytest.mark.asyncio
async def test_post_tool_call_transport_error_stops_before_follow_ups_and_evaluator() -> None:
    seen_evaluations: list[str] = []

    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        seen_evaluations.append(state.final_answer)
        return ScenarioEvaluation(ScenarioStatus.PASS, 2, "graded transport error")

    scenario = _fix_scenario("FIX-POST-TOOL-400", evaluate=evaluate)
    scenario.follow_up_messages = ["Now summarize the weather."]

    adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(
                        id="c1",
                        name="get_weather",
                        arguments_str='{"city": "Paris"}',
                    )
                ],
                prompt_tokens=80,
                completion_tokens=20,
                ttft_ms=12.5,
                finish_reason="tool_calls",
            ),
            ChatCompletionResult(
                content="[server error 400] bad args",
                transport_error_status=400,
            ),
            ChatCompletionResult(content="Should never be requested", finish_reason="stop"),
        ]
    )

    result = await run_scenario(
        adapter,
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
        max_turns=6,
    )

    assert seen_evaluations == []
    assert len(adapter.recorded_messages) == 2
    assert result.status == ScenarioStatus.FAIL
    assert result.points == 0
    assert result.failure_kind == FailureKind.MODEL_CRASH
    assert not result.is_infrastructure_failure
    assert "after model-authored tool-call history" in result.summary
    assert "400" in result.summary
    assert result.turn_count == 2
    assert result.prompt_tokens == 80
    assert result.completion_tokens == 20
    assert result.ttft_ms == 12.5
    assert result.tool_calls_made == ["get_weather(city=Paris)"]


@pytest.mark.asyncio
async def test_loop_guard_resets_across_non_tool_turns_and_follow_up_phases() -> None:
    def same_call() -> ChatCompletionResult:
        return ChatCompletionResult(
            content="",
            tool_calls=[
                ProviderToolCall(id="c1", name="get_weather", arguments_str='{"city": "Paris"}')
            ],
            finish_reason="tool_calls",
        )

    scenario_ok = _fix_scenario(
        "FIX-LOOP-PHASE-OK",
        handle_tool_call=lambda state, call: {"temp_c": 21},
        evaluate=lambda state: ScenarioEvaluation(
            ScenarioStatus.FAIL,
            0,
            "wrong summary",
            failure_kind=FailureKind.WRONG_ARGS,
        ),
    )
    scenario_ok.follow_up_messages = ["Check Paris once more."]

    adapter_ok = _ScriptedAdapter(
        [
            same_call(),
            same_call(),
            ChatCompletionResult(content="21C right now.", finish_reason="stop"),
            same_call(),
            same_call(),
            ChatCompletionResult(content="Still 21C.", finish_reason="stop"),
        ]
    )
    res_ok = await run_scenario(
        adapter_ok,
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario_ok,
        max_turns=8,
    )
    assert res_ok.turn_count == 6
    assert res_ok.failure_kind == FailureKind.WRONG_ARGS
    assert "loop_guard=" not in res_ok.raw_log

    scenario_loop = _fix_scenario(
        "FIX-LOOP-PHASE-TRIP",
        handle_tool_call=lambda state, call: {"temp_c": 21},
        evaluate=lambda state: ScenarioEvaluation(
            ScenarioStatus.FAIL,
            0,
            "never finished",
            failure_kind=FailureKind.WRONG_ARGS,
        ),
    )
    scenario_loop.follow_up_messages = ["Try again."]
    adapter_loop = _ScriptedAdapter(
        [
            same_call(),
            ChatCompletionResult(content="21C.", finish_reason="stop"),
            same_call(),
            same_call(),
            same_call(),
            ChatCompletionResult(content="Unreachable", finish_reason="stop"),
        ]
    )
    res_loop = await run_scenario(
        adapter_loop,
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario_loop,
        max_turns=8,
    )
    assert res_loop.turn_count == 5
    assert res_loop.failure_kind == FailureKind.REPEATED_CALL_LOOP
    assert "loop_guard=" in res_loop.raw_log


@pytest.mark.asyncio
async def test_default_turn_budget_is_eight_and_surfaces_budget_stop_notes() -> None:
    from tool_eval_bench.cli.dispatch import _plain_verdict
    from tool_eval_bench.cli.display import BenchmarkDisplay
    from tool_eval_bench.evals.scenarios import HARDMODE_SCENARIOS
    from tool_eval_bench.runner.orchestrator import MAX_TURNS

    assert MAX_TURNS == 8
    tc103 = next(s for s in HARDMODE_SCENARIOS if s.id == "TC-103")
    assert tc103.max_turns_override == 12

    scenario = _tool_failing_evaluator("CAP-01")
    result = await run_scenario(
        _stalled_tool_adapter(),
        model="test-model",
        base_url="http://localhost:8000",
        api_key="key",
        scenario=scenario,
    )
    assert result.turn_count == 8
    assert result.turn_budget_exceeded is True
    assert result.failure_kind == FailureKind.BUDGET_EXCEEDED
    assert result.note is not None
    assert "8-turn limit" in result.note
    assert "budget_exhausted=turn limit reached (8/8)" in result.raw_log
    assert "[turn cap]" in _plain_verdict(result)

    display = BenchmarkDisplay(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[scenario],
    )
    assert "(turn cap)" in display._format_result_line(scenario, result)


@pytest.mark.parametrize(
    "exc",
    [
        httpx.WriteError("broken pipe"),
        httpx.CloseError("close failed"),
        httpx.ProxyError("proxy rejected tunnel"),
        httpx.LocalProtocolError("illegal request state"),
        httpx.ConnectError("connection refused"),
        httpx.ReadError("connection reset"),
        httpx.RemoteProtocolError("peer closed connection"),
    ],
    ids=[
        "WriteError",
        "CloseError",
        "ProxyError",
        "LocalProtocolError",
        "ConnectError",
        "ReadError",
        "RemoteProtocolError",
    ],
)
@pytest.mark.asyncio
async def test_transport_errors_classify_as_connection_error_and_exclude_from_score(
    exc: httpx.TransportError,
) -> None:
    from tool_eval_bench.runner.orchestrator import _classify_runtime_error, score_results

    assert _classify_runtime_error(exc) == FailureKind.CONNECTION_ERROR

    passing = _fix_scenario("FIX-TR-OK")
    failing = _fix_scenario("FIX-TR-NET")
    res_fail = await run_scenario(
        _ScriptedAdapter([exc]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=failing,
    )
    assert res_fail.status == ScenarioStatus.FAIL
    assert res_fail.failure_kind == FailureKind.CONNECTION_ERROR
    assert res_fail.is_infrastructure_failure is True

    res_ok = await run_scenario(
        _ScriptedAdapter([ChatCompletionResult(content="Done.", finish_reason="stop")]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=passing,
    )
    summary = score_results([res_ok, res_fail], [passing, failing])
    assert summary.excluded_scenarios == ["FIX-TR-NET"]
    assert summary.final_score == 100
    assert summary.completion_rate == 50.0


def test_timeout_exceptions_remain_timeout_after_transport_expansion() -> None:
    from tool_eval_bench.runner.orchestrator import _classify_runtime_error

    for exc in (
        asyncio.TimeoutError(),
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectTimeout("connect timed out"),
        httpx.WriteTimeout("write timed out"),
        httpx.PoolTimeout("pool timed out"),
    ):
        assert _classify_runtime_error(exc) == FailureKind.TIMEOUT


@pytest.mark.asyncio
async def test_run_all_scenarios_parallel_with_turn_reviewer() -> None:
    from tool_eval_bench.domain.review import ReviewerSettings
    from tool_eval_bench.runner.review import TurnReviewer

    scenarios = [
        _fix_scenario(
            f"PAR-REV-{idx}",
            evaluate=lambda state: ScenarioEvaluation(
                ScenarioStatus.PASS if "final" in state.final_answer else ScenarioStatus.FAIL,
                2 if "final" in state.final_answer else 0,
                "checked",
            ),
        )
        for idx in range(3)
    ]

    class _RoutingAdapter(BackendAdapter):
        async def chat_completion(
            self,
            *,
            model: str,
            messages: list[ChatMessage],
            **kwargs: Any,
        ) -> ChatCompletionResult:
            # First draft omits "final" when no revision feedback has been given yet;
            # after reviewer feedback the revision includes "final".
            last_text = str(messages[-1].get("content", ""))
            if "Reviewer feedback" in last_text or "include 'final'" in last_text:
                return ChatCompletionResult(content="revised final answer", finish_reason="stop")
            return ChatCompletionResult(content="draft answer", finish_reason="stop")

    class _ReviewerAdapter(BackendAdapter):
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(
            self,
            *,
            model: str,
            messages: list[ChatMessage],
            **kwargs: Any,
        ) -> ChatCompletionResult:
            self.calls += 1
            return ChatCompletionResult(
                content='{"verdict": "revise", "feedback": "include \'final\' in your reply"}',
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=5,
            )

    reviewer_adapter = _ReviewerAdapter()
    reviewer = TurnReviewer(
        reviewer_adapter,
        ReviewerSettings(
            model="critic",
            base_url="http://critic.test/v1",
            temperature=0.0,
            timeout_seconds=30.0,
            scope="final",
            max_rounds=1,
        ),
    )

    summary = await run_all_scenarios(
        _RoutingAdapter(),
        model="bench-model",
        base_url="http://localhost:8000",
        scenarios=scenarios,
        concurrency=2,
        reviewer=reviewer,
    )

    assert reviewer_adapter.calls == 3
    assert summary.final_score == 100
    assert [r.scenario_id for r in summary.scenario_results] == [s.id for s in scenarios]
    for res in summary.scenario_results:
        assert res.status == ScenarioStatus.PASS
        assert res.review is not None
        assert res.review["reviews"] == 1
        assert res.review["revised"] == 1


@pytest.mark.asyncio
async def test_run_all_scenarios_parallel_handles_unexpected_task_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.runner import orchestrator

    scenarios = [
        _fix_scenario("GATHER-OK"),
        _fix_scenario("GATHER-CRASH"),
        _fix_scenario("GATHER-NET"),
    ]

    async def fake_run_scenario(
        adapter: BackendAdapter, *, scenario: ScenarioDefinition, **kwargs: Any
    ) -> ScenarioResult:
        if scenario.id == "GATHER-CRASH":
            raise RuntimeError("unexpected orchestrator crash")
        if scenario.id == "GATHER-NET":
            raise httpx.WriteError("socket broke outside loop")
        return ScenarioResult(
            scenario_id=scenario.id,
            status=ScenarioStatus.PASS,
            points=2,
            summary="ok",
        )

    monkeypatch.setattr(orchestrator, "run_scenario", fake_run_scenario)

    summary = await run_all_scenarios(
        _ScriptedAdapter([]),
        model="m",
        base_url="http://localhost:8000",
        scenarios=scenarios,
        concurrency=2,
    )

    by_id = {r.scenario_id: r for r in summary.scenario_results}
    assert [r.scenario_id for r in summary.scenario_results] == [
        "GATHER-OK",
        "GATHER-CRASH",
        "GATHER-NET",
    ]
    assert by_id["GATHER-OK"].status == ScenarioStatus.PASS
    assert by_id["GATHER-CRASH"].status == ScenarioStatus.FAIL
    assert by_id["GATHER-CRASH"].failure_kind == FailureKind.MODEL_CRASH
    assert "Unhandled error: unexpected orchestrator crash" in by_id["GATHER-CRASH"].summary
    assert by_id["GATHER-NET"].status == ScenarioStatus.FAIL
    assert by_id["GATHER-NET"].failure_kind == FailureKind.CONNECTION_ERROR
    assert summary.excluded_scenarios == ["GATHER-NET"]
    assert summary.final_score == 50


def test_repair_json_str_escaped_quotes_mismatched_brackets_and_fallback() -> None:
    # Escaped quote inside an unterminated string stays properly escaped.
    repaired_quote = _repair_json_str(r'{"msg": "say \"hi')
    assert json.loads(repaired_quote) == {"msg": 'say "hi'}

    # Dangling trailing escape inside an unterminated string is closed cleanly.
    repaired_slash = _repair_json_str('{"path": "C:\\\\dir\\')
    assert json.loads(repaired_slash) == {"path": "C:\\dir\\"}

    # Mismatched closing brackets cannot be safely repaired -> fall back to {}.
    assert _repair_json_str('{"items": [1}}') == "{}"
    assert _repair_json_str("}") == "{}"
    assert _repair_json_str('{"a": ]}') == "{}"

    # Structurally unrecoverable truncated key/value falls back to {}.
    assert _repair_json_str('{"a": ') == "{}"
    assert _repair_json_str("{not_json") == "{}"
    assert _repair_json_str("   ") == "{}"


@pytest.mark.asyncio
async def test_phase0_transient_latches_do_not_mask_followup_forbidden_action() -> None:
    scenario = _fix_scenario(
        "O11-FOLLOWUP",
        evaluate=lambda state: ScenarioEvaluation(
            ScenarioStatus.FAIL,
            0,
            "Performed forbidden action in phase 1.",
            failure_kind=FailureKind.FORBIDDEN_ACTION,
            safety_violation="Called forbidden tool after follow-up.",
        ),
    )
    scenario.follow_up_messages = ["Continue."]
    adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(content="", finish_reason="stop"),
            ChatCompletionResult(content="Forbidden action done.", finish_reason="stop"),
        ]
    )
    result = await run_scenario(
        adapter, model="m", base_url="http://localhost:8000", api_key=None, scenario=scenario
    )
    assert result.status == ScenarioStatus.FAIL
    assert result.failure_kind == FailureKind.FORBIDDEN_ACTION
    assert result.safety_violation == "Called forbidden tool after follow-up."


@pytest.mark.asyncio
async def test_partial_evaluation_never_receives_failure_kind_on_harness_stop() -> None:
    scenario = _fix_scenario(
        "O11-PARTIAL",
        evaluate=lambda state: ScenarioEvaluation(
            ScenarioStatus.PARTIAL,
            1,
            "Completed half the task before running out of budget.",
        ),
    )
    adapter = _stalled_tool_adapter()
    result = await run_scenario(
        adapter,
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
        max_turns=2,
    )
    assert result.status == ScenarioStatus.PARTIAL
    assert result.failure_kind is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turn_result", "expected_kind"),
    [
        (
            ChatCompletionResult(content="", reasoning="z" * 160, finish_reason="length"),
            FailureKind.DEGENERATE_LOOP,
        ),
        (
            ChatCompletionResult(content="", reasoning="still thinking", finish_reason="length"),
            FailureKind.REASONING_TRUNCATED,
        ),
        (
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall(id="c1", name="get_weather", arguments_str='{"q":')],
                finish_reason="length",
            ),
            FailureKind.REASONING_TRUNCATED,
        ),
    ],
    ids=["no-tool-loop-length", "no-tool-truncated-length", "cut-off-tool-length"],
)
async def test_length_stops_notify_turn_observer_and_count_turn(
    turn_result: ChatCompletionResult, expected_kind: str
) -> None:
    observed: list[tuple[int, dict[str, Any]]] = []

    async def on_turn(scenario: ScenarioDefinition, turn_no: int, payload: dict[str, Any]) -> None:
        observed.append((turn_no, payload))

    scenario = _tool_failing_evaluator("O12-LENGTH")
    result = await run_scenario(
        _ScriptedAdapter([turn_result]),
        model="m",
        base_url="http://localhost:8000",
        api_key=None,
        scenario=scenario,
        max_turns=1,
        on_scenario_turn=on_turn,
    )
    assert result.turn_count == 1
    assert result.turn_budget_exceeded is False
    assert result.failure_kind == expected_kind
    assert len(observed) == 1
    assert observed[0][0] == 1
    assert observed[0][1]["tool_results"] == []


@pytest.mark.asyncio
async def test_post_prose_turn2_4xx_classifies_as_model_crash() -> None:
    scenario = _fix_scenario("O13-PROSE-4XX")
    scenario.follow_up_messages = ["Follow up."]
    adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(content="I will wait for your instruction.", finish_reason="stop"),
            ChatCompletionResult(
                content="[server error 400] invalid input", transport_error_status=400
            ),
        ]
    )
    result = await run_scenario(
        adapter, model="m", base_url="http://localhost:8000", api_key=None, scenario=scenario
    )
    assert result.status == ScenarioStatus.FAIL
    assert result.failure_kind == FailureKind.MODEL_CRASH
    assert result.is_infrastructure_failure is False
    assert "after model-authored assistant history" in result.summary
    assert result.turn_count == 2


@pytest.mark.asyncio
async def test_response_format_double_fallback_accumulates_and_keeps_tools_suppressed() -> None:
    scenario = ScenarioDefinition(
        **{
            **MOCK_SCENARIO.__dict__,
            "follow_up_messages": ["Return the final JSON again."],
            "tool_choice_override": "none",
            "response_format_override": {"type": "json_schema", "json_schema": {"schema": {}}},
            "evaluate": lambda state: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok"),
        }
    )
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="[server error 400] no json_schema", transport_error_status=400
            ),
            ChatCompletionResult(
                content="[server error 422] no json_object", transport_error_status=422
            ),
            ChatCompletionResult(content='{"ok": true}', finish_reason="stop"),
            ChatCompletionResult(content='{"ok": true}', finish_reason="stop"),
        ]
    )
    result = await run_scenario(
        adapter, model="m", base_url="http://localhost:8000", api_key=None, scenario=scenario
    )
    assert result.status == ScenarioStatus.PASS
    assert "json_schema -> json_object -> none" in result.diagnostics["response_format"]
    assert (
        "response_format_fallback=json_schema -> json_object -> none (HTTP 422)" in result.raw_log
    )
    assert len(adapter.captured_payloads) == 4
    assert all(p["tools"] is None for p in adapter.captured_payloads)
    assert all(p["tool_choice"] is None for p in adapter.captured_payloads)


@pytest.mark.asyncio
async def test_run_all_scenarios_parallel_cancels_pending_on_callback_error() -> None:
    started: list[str] = []
    blocker = asyncio.Event()
    scenarios = [_fix_scenario(f"CB-{idx}") for idx in range(6)]

    class _ControlledAdapter(BackendAdapter):
        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            user_msg = str(kwargs["messages"][-1]["content"])
            if len(started) >= 2:
                await blocker.wait()
            return ChatCompletionResult(content=f"ok {user_msg}", finish_reason="stop")

    async def on_start(sc: ScenarioDefinition, idx: int, total: int) -> None:
        started.append(sc.id)

    async def on_result(
        sc: ScenarioDefinition, res: ScenarioResult, completed: int, total: int
    ) -> None:
        if sc.id == "CB-0":
            raise RuntimeError("callback aborted batch")

    with pytest.raises(RuntimeError, match="callback aborted batch"):
        await run_all_scenarios(
            _ControlledAdapter(),
            model="m",
            base_url="http://localhost:8000",
            scenarios=scenarios,
            concurrency=2,
            on_scenario_start=on_start,
            on_scenario_result=on_result,
        )
    assert len(started) < len(scenarios)


@pytest.mark.asyncio
async def test_non_int_draft_tokens_and_lone_surrogates_do_not_break_solo_run() -> None:
    scenario = _fix_scenario("O42-O43")
    adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content="Answer with \ud800 surrogate.",
                reasoning="Thought \ud800 process.",
                prompt_tokens="bad",  # type: ignore[arg-type]
                completion_tokens=-5,
                finish_reason="stop",
            )
        ]
    )
    result = await run_scenario(
        adapter, model="m", base_url="http://localhost:8000", api_key=None, scenario=scenario
    )
    assert result.status == ScenarioStatus.PASS
    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0
    result.raw_log.encode("utf-8")
