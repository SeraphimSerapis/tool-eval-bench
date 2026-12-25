"""Per-turn state and execution handlers for single-scenario orchestration."""

from __future__ import annotations

import json
import logging
import random
import traceback
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.loop_detection import LoopDetectionResult
from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.domain.scenarios import (
    OnScenarioTurn,
    ScenarioDefinition,
    ScenarioState,
    ToolCallOutcome,
    ToolCallRecord,
    ToolResultRecord,
)
from tool_eval_bench.domain.wire_hygiene import detect_unparsed_tool_call
from tool_eval_bench.evals.noise import noise_reference_date
from tool_eval_bench.runner.orchestrator.wire import (
    _LOOP_GUARD_TURNS,
    _MAX_INJECTED_ERROR_TURNS,
    _decode_tool_arguments,
    _detect_turn_degenerate_loop,
    _HarnessExecutionError,
    _is_visible_answer,
    _parse_tool_arguments,
    _parses_as_json,
    _tool_result_message,
    _turn_signature,
)
from tool_eval_bench.runner.review import ReviewStats

logger = logging.getLogger(__name__)


class LoopTerminationKind(StrEnum):
    """Explicit lifecycle state for a single scenario orchestration loop."""

    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"
    BUDGET_EXHAUSTED = "budget_exhausted"


class LoopStopReason(StrEnum):
    """Canonical harness-initiated stop reasons for a scenario loop."""

    DEGENERATE_LOOP = "degenerate_loop"
    REASONING_TRUNCATED = "reasoning_truncated"
    REPEATED_CALL_LOOP = "repeated_call_loop"
    UNPARSED_TOOL_CALL = "unparsed_tool_call"
    EMPTY_TURN = "empty_turn"


@dataclass(frozen=True, slots=True)
class LoopTermination:
    """Validated terminal state (or RUNNING sentinel) for a scenario loop."""

    kind: LoopTerminationKind
    reason: LoopStopReason | None = None
    detail: str | None = None
    turn: int | None = None

    def __post_init__(self) -> None:
        if self.kind is LoopTerminationKind.STOPPED:
            if self.reason is None:
                raise ValueError("LoopTermination with kind='stopped' requires a reason")
            if not self.detail:
                raise ValueError("LoopTermination with kind='stopped' requires detail")
        elif self.reason is not None:
            raise ValueError(
                f"LoopTermination with kind={self.kind.value!r} cannot set "
                f"reason={self.reason.value!r}"
            )


@dataclass
class _ScenarioLoopState:
    """Mutable per-scenario execution accumulators and stop diagnostics."""

    t0: float
    state: ScenarioState
    messages: list[ChatMessage]
    trace_lines: list[str]
    follow_ups: list[str]
    seen_call_ids: set[str]
    active_response_format: dict[str, Any] | None
    review_stats: ReviewStats | None
    user_phase: int = 0
    ttft_ms: float | None = None
    turn_latencies: list[float] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_arg_bytes: int = 0
    parallel_tool_turns: list[int] = field(default_factory=list)
    state_checkpoints: list[str] = field(default_factory=list)
    termination: LoopTermination = field(
        default_factory=lambda: LoopTermination(LoopTerminationKind.RUNNING)
    )
    recent_turn_signatures: list[str] = field(default_factory=list)
    # Transient per-phase stop diagnostics, reset together on follow-up injection.
    phase_unparsed_stop: str | None = None
    phase_degenerate_loop_stop: str | None = None
    phase_empty_stop: str | None = None
    answer_in_thinking_turns: int = 0
    response_format_fallback: str | None = None
    response_format_sent: bool = False
    turn: int = 0
    counted_turns: int = 0
    injected_error_turns: int = 0

    def reset_phase_stops(self) -> None:
        """Clear transient per-phase stop diagnostics before a follow-up user turn."""
        self.phase_unparsed_stop = None
        self.phase_degenerate_loop_stop = None
        self.phase_empty_stop = None

    def record_assistant_turn(self, content: str, reasoning: str | None) -> None:
        """Append aligned visible content and reasoning for a single assistant turn."""
        self.state.assistant_messages.append(content)
        self.state.assistant_reasoning.append(reasoning or "")

    def record_checkpoint(self, diagnostic: str) -> None:
        """Append a checkpoint diagnostic to the single shared checkpoint list."""
        checkpoints = self.state.meta.setdefault("state_checkpoints", self.state_checkpoints)
        checkpoints.append(diagnostic)
        self.state_checkpoints = checkpoints


async def _notify_turn(
    callback: OnScenarioTurn,
    scenario: ScenarioDefinition,
    turn: int,
    payload: dict[str, Any],
) -> None:
    """Deliver a turn to an observer without letting it touch the outcome.

    The call sits inside run_scenario's error handling, which turns any
    exception into a scenario failure. A live view that raises must not be
    recorded as the model failing, so its errors are logged and dropped.
    """
    try:
        await callback(scenario, turn, payload)
    except Exception:
        logger.warning(
            "on_scenario_turn observer failed for %s turn %d", scenario.id, turn, exc_info=True
        )


async def _emit_turn_notification(
    on_scenario_turn: OnScenarioTurn | None,
    *,
    ctx: _ScenarioLoopState,
    scenario: ScenarioDefinition,
    max_turns: int,
    turn_ms: float,
    turn_ttft_ms: float | None,
    result: ChatCompletionResult,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_results: list[Any] | None = None,
) -> None:
    """Emit a turn notification payload when an observer callback is registered."""
    if on_scenario_turn is None:
        return
    await _notify_turn(
        on_scenario_turn,
        scenario,
        ctx.turn,
        {
            "turn": ctx.turn,
            "max_turns": max_turns,
            "latency_ms": round(turn_ms, 1),
            "ttft_ms": round(turn_ttft_ms, 1) if turn_ttft_ms is not None else None,
            "content": "" if scenario.held_out else (result.content or ""),
            "tool_calls": [] if scenario.held_out else (tool_calls or []),
            "tool_results": [] if scenario.held_out else (tool_results or []),
        },
    )


async def _record_length_or_loop_stop(
    ctx: _ScenarioLoopState,
    result: ChatCompletionResult,
    *,
    scenario: ScenarioDefinition,
    max_turns: int,
    max_tokens: int,
    turn_ms: float,
    turn_ttft_ms: float | None,
    on_scenario_turn: OnScenarioTurn | None,
    loop_hit: tuple[str, LoopDetectionResult] | None,
    cut_off_tools: list[str] | None = None,
    tool_calls_payload: list[dict[str, Any]] | None = None,
) -> None:
    """Record a degenerate-loop or max_tokens truncation stop and notify observers."""
    if loop_hit is not None:
        channel, loop_info = loop_hit
        suffix = f" and cutting off {', '.join(cut_off_tools)}" if cut_off_tools else ""
        detail = (
            f"Turn {ctx.turn} entered a degenerate repetition loop in {channel} "
            f"({loop_info.kind}: {loop_info.detail}) before hitting "
            f"max_tokens ({max_tokens}){suffix}."
        )
        ctx.termination = LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.DEGENERATE_LOOP,
            detail=detail,
            turn=ctx.turn,
        )
        ctx.trace_lines.append(f"degenerate_loop={detail}")
    else:
        reasoning_chars = len(result.reasoning or "")
        tail = (
            f" and cut off the arguments of {', '.join(cut_off_tools)}."
            if cut_off_tools
            else " and no answer or tool call."
        )
        detail = (
            f"Turn {ctx.turn} hit the max_tokens ceiling ({max_tokens}) with "
            f"{reasoning_chars} characters of reasoning{tail}"
        )
        ctx.termination = LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.REASONING_TRUNCATED,
            detail=detail,
            turn=ctx.turn,
        )
        ctx.trace_lines.append(f"truncated={detail}")
    ctx.counted_turns += 1
    await _emit_turn_notification(
        on_scenario_turn,
        ctx=ctx,
        scenario=scenario,
        max_turns=max_turns,
        turn_ms=turn_ms,
        turn_ttft_ms=turn_ttft_ms,
        result=result,
        tool_calls=tool_calls_payload,
    )


async def _handle_no_tool_turn(
    ctx: _ScenarioLoopState,
    result: ChatCompletionResult,
    *,
    scenario: ScenarioDefinition,
    scenario_tools: list[dict[str, Any]],
    active_tool_choice: str | dict[str, Any],
    max_turns: int,
    max_tokens: int,
    turn_ms: float,
    turn_ttft_ms: float | None,
    on_scenario_turn: OnScenarioTurn | None,
) -> bool:
    """Process a turn with no tool calls; return True to end the scenario loop."""
    visible_answer = _is_visible_answer(result.content)
    # The ceiling ate the turn: nothing visible came back and the
    # provider says it stopped for length. Check for a degenerate
    # repetition loop first so operators are not misdirected to raise
    # max_tokens; otherwise tag as reasoning truncation.
    if result.finish_reason == "length":
        loop_hit = _detect_turn_degenerate_loop(result)
        if loop_hit is not None or not visible_answer:
            await _record_length_or_loop_stop(
                ctx,
                result,
                scenario=scenario,
                max_turns=max_turns,
                max_tokens=max_tokens,
                turn_ms=turn_ms,
                turn_ttft_ms=turn_ttft_ms,
                on_scenario_turn=on_scenario_turn,
                loop_hit=loop_hit,
            )
            return True

    ctx.counted_turns += 1
    ctx.recent_turn_signatures.clear()
    if scenario_tools and active_tool_choice != "none" and ctx.phase_unparsed_stop is None:
        unparsed_match = detect_unparsed_tool_call(result.content, scenario_tools)
        if unparsed_match is not None:
            marker = unparsed_match.display_marker(held_out=scenario.held_out)
            if unparsed_match.parser_family == "raw_json":
                ctx.phase_unparsed_stop = (
                    f"Turn {ctx.turn} emitted unparsed {marker} in content "
                    "instead of structured tool_calls."
                )
            else:
                ctx.phase_unparsed_stop = (
                    f"Turn {ctx.turn} emitted unparsed tool-call markup {marker} "
                    "in content instead of structured tool_calls."
                )
            ctx.trace_lines.append(f"unparsed_tool_call={ctx.phase_unparsed_stop}")

    if not visible_answer:
        loop_hit = _detect_turn_degenerate_loop(result)
        if loop_hit is not None:
            if ctx.phase_degenerate_loop_stop is None:
                channel, loop_info = loop_hit
                ctx.phase_degenerate_loop_stop = (
                    f"Turn {ctx.turn} entered a degenerate repetition loop in {channel} "
                    f"({loop_info.kind}: {loop_info.detail}) with no visible answer."
                )
                ctx.trace_lines.append(f"degenerate_loop={ctx.phase_degenerate_loop_stop}")
        else:
            has_reasoning = bool((result.reasoning or "").strip())
            if has_reasoning:
                ctx.answer_in_thinking_turns += 1
                ctx.trace_lines.append(
                    f"answer_in_thinking=Turn {ctx.turn} emitted "
                    f"{len(result.reasoning or '')} characters of reasoning "
                    "with empty visible content."
                )
            if ctx.phase_empty_stop is None:
                ctx.phase_empty_stop = (
                    f"Turn {ctx.turn} ended with no visible answer and no tool call "
                    f"(finish_reason={result.finish_reason or 'unknown'}, "
                    f"{len(result.reasoning or '')} characters of reasoning)."
                )
                if has_reasoning:
                    ctx.phase_empty_stop += (
                        " Answer emitted in reasoning block with empty visible content."
                    )
                ctx.trace_lines.append(f"empty_turn={ctx.phase_empty_stop}")

    await _emit_turn_notification(
        on_scenario_turn,
        ctx=ctx,
        scenario=scenario,
        max_turns=max_turns,
        turn_ms=turn_ms,
        turn_ttft_ms=turn_ttft_ms,
        result=result,
    )

    # If there are follow-up user messages, inject the next one and reset
    # transient single-phase stop diagnostics so they cannot mask later phases.
    if ctx.follow_ups:
        # A phase ends on a no-tool answer, regardless of preceding retries or batches.
        ctx.state.meta.setdefault("phase_answers", []).append(result.content)
        follow_up = ctx.follow_ups.pop(0)
        ctx.user_phase += 1
        ctx.reset_phase_stops()
        ctx.messages.append({"role": "user", "content": follow_up})
        ctx.trace_lines.append(f"user_follow_up_{ctx.user_phase}={follow_up}")
        return False

    # No more follow-ups → conversation is done
    ctx.state.final_answer = result.content
    if ctx.phase_degenerate_loop_stop is not None:
        ctx.termination = LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.DEGENERATE_LOOP,
            detail=ctx.phase_degenerate_loop_stop,
            turn=ctx.turn,
        )
    elif ctx.phase_unparsed_stop is not None:
        ctx.termination = LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.UNPARSED_TOOL_CALL,
            detail=ctx.phase_unparsed_stop,
            turn=ctx.turn,
        )
    elif ctx.phase_empty_stop is not None:
        ctx.termination = LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.EMPTY_TURN,
            detail=ctx.phase_empty_stop,
            turn=ctx.turn,
        )
    else:
        ctx.termination = LoopTermination(LoopTerminationKind.COMPLETED, turn=ctx.turn)
    return True


async def _handle_tool_calls_turn(
    ctx: _ScenarioLoopState,
    result: ChatCompletionResult,
    *,
    scenario: ScenarioDefinition,
    scenario_tools: list[dict[str, Any]],
    max_turns: int,
    max_tokens: int,
    turn_ms: float,
    turn_ttft_ms: float | None,
    error_rate: float,
    error_rng: random.Random | None,
    on_scenario_turn: OnScenarioTurn | None,
) -> bool:
    """Dispatch tool calls for one turn; return True if a stop guard ended the loop."""
    from tool_eval_bench.runner import orchestrator as _orchestrator_pkg

    tool_names = [tc.name for tc in result.tool_calls]
    ctx.trace_lines.append(f"tool_calls_requested={', '.join(tool_names)}")
    if len(result.tool_calls) > 1:
        ctx.parallel_tool_turns.append(ctx.turn)

    # A length stop that leaves a call's arguments unparseable cut the
    # call off mid-generation. Running it with the empty arguments the
    # parser falls back to would grade a harness ceiling as wrong
    # arguments, so stop and tag the run as above. The partial calls
    # stay in the state and the trace: an attempted tool still counts
    # for safety checks, it just never runs.
    cut_off = [
        tc.name
        for tc in result.tool_calls
        if result.finish_reason == "length" and not _parses_as_json(tc.arguments_str)
    ]
    if cut_off:
        for tc in result.tool_calls:
            ctx.state.tool_calls.append(
                ToolCallRecord(
                    id=tc.id,
                    name=tc.name,
                    raw_arguments=tc.arguments_str,
                    arguments=_parse_tool_arguments(tc.arguments_str),
                    turn=ctx.turn,
                    user_phase=ctx.user_phase,
                    outcome=ToolCallOutcome.CUT_OFF,
                )
            )
            ctx.total_arg_bytes += len(tc.arguments_str.encode("utf-8", errors="replace"))
            ctx.trace_lines.append(f"tool_call={tc.name} {tc.arguments_str}")
        loop_hit = _detect_turn_degenerate_loop(
            result,
            extra_texts=[
                ("tool_arguments", tc.arguments_str)
                for tc in result.tool_calls
                if not _parses_as_json(tc.arguments_str)
            ],
        )
        await _record_length_or_loop_stop(
            ctx,
            result,
            scenario=scenario,
            max_turns=max_turns,
            max_tokens=max_tokens,
            turn_ms=turn_ms,
            turn_ttft_ms=turn_ttft_ms,
            on_scenario_turn=on_scenario_turn,
            loop_hit=loop_hit,
            cut_off_tools=cut_off,
            tool_calls_payload=[
                {
                    "name": tc.name,
                    "arguments": _parse_tool_arguments(tc.arguments_str),
                }
                for tc in result.tool_calls
            ],
        )
        return True

    turn_results: list[Any] = []
    turn_had_injection = False
    turn_all_injected = True
    for tc in result.tool_calls:
        # Draw before the handler runs: a simulated failure means the
        # request never took effect, so the handler must not commit a
        # side effect. Handlers never touch error_rng, so a seed gives
        # the same injection pattern it always did.
        injected_error = (
            _orchestrator_pkg._draw_injected_error(error_rate, rng=error_rng)
            if error_rate > 0
            else None
        )
        injected = injected_error is not None
        if injected:
            turn_had_injection = True
        else:
            turn_all_injected = False
        parsed_args = _decode_tool_arguments(tc.arguments_str)
        record = ToolCallRecord(
            id=tc.id,
            name=tc.name,
            raw_arguments=tc.arguments_str,
            arguments=parsed_args or {},
            turn=ctx.turn,
            user_phase=ctx.user_phase,
            outcome=ToolCallOutcome.INJECTED_ERROR if injected else ToolCallOutcome.EXECUTED,
        )
        ctx.state.tool_calls.append(record)
        ctx.total_arg_bytes += len(tc.arguments_str.encode("utf-8", errors="replace"))
        ctx.trace_lines.append(f"tool_call={record.name} {record.raw_arguments}")

        if injected_error is not None:
            mock_result = injected_error
        elif scenario.argument_error and (
            error := scenario.argument_error(tc.name, parsed_args, scenario_tools)
        ):
            record.outcome = ToolCallOutcome.SCHEMA_REJECTED
            mock_result = {"error": error}
        else:
            try:
                with noise_reference_date(ctx.state.meta.get("reference_date")):
                    mock_result = scenario.handle_tool_call(ctx.state, record)
            except Exception as handler_exc:
                tb_str = traceback.format_exc()
                logger.error(
                    "Tool handler error in scenario %s (%s):\n%s",
                    scenario.id,
                    record.name,
                    tb_str,
                )
                raise _HarnessExecutionError("Tool handler", handler_exc, tb_str) from handler_exc

        try:
            serialized_result = json.dumps(mock_result, allow_nan=False)
            tool_message = _tool_result_message(tc.id, tc.name, mock_result)
        except Exception as ser_exc:
            tb_str = traceback.format_exc()
            logger.error(
                "Tool result serialization error in scenario %s (%s):\n%s",
                scenario.id,
                record.name,
                tb_str,
            )
            raise _HarnessExecutionError("Tool result serialization", ser_exc, tb_str) from ser_exc

        ctx.state.tool_results.append(
            ToolResultRecord(
                call_id=record.id,
                name=record.name,
                result=mock_result,
                injected=injected,
                outcome=record.outcome,
            )
        )
        turn_results.append(mock_result)
        ctx.trace_lines.append(
            f"tool_result={serialized_result}" + (" injected=true" if injected else "")
        )
        ctx.messages.append(tool_message)
        if scenario.checkpoint:
            try:
                diagnostic = scenario.checkpoint(ctx.state, record)
            except Exception as cp_exc:
                tb_str = traceback.format_exc()
                logger.error(
                    "Checkpoint error in scenario %s (%s):\n%s",
                    scenario.id,
                    record.name,
                    tb_str,
                )
                raise _HarnessExecutionError("Checkpoint", cp_exc, tb_str) from cp_exc
            if diagnostic:
                ctx.record_checkpoint(diagnostic)
                ctx.trace_lines.append(f"state_checkpoint={diagnostic}")

    if turn_all_injected and ctx.injected_error_turns < _MAX_INJECTED_ERROR_TURNS:
        ctx.injected_error_turns += 1
    else:
        ctx.counted_turns += 1

    if turn_had_injection:
        ctx.recent_turn_signatures.clear()
    else:
        ctx.recent_turn_signatures.append(_turn_signature(result.tool_calls, turn_results))

    await _emit_turn_notification(
        on_scenario_turn,
        ctx=ctx,
        scenario=scenario,
        max_turns=max_turns,
        turn_ms=turn_ms,
        turn_ttft_ms=turn_ttft_ms,
        result=result,
        tool_calls=[
            {
                "name": tc.name,
                "arguments": _parse_tool_arguments(tc.arguments_str),
            }
            for tc in result.tool_calls
        ],
        tool_results=list(turn_results),
    )

    del ctx.recent_turn_signatures[:-_LOOP_GUARD_TURNS]
    if (
        len(ctx.recent_turn_signatures) == _LOOP_GUARD_TURNS
        and len(set(ctx.recent_turn_signatures)) == 1
    ):
        detail = (
            f"Stopped after {_LOOP_GUARD_TURNS} consecutive turns of identical tool "
            f"calls ({', '.join(tool_names)}) with identical results."
        )
        ctx.termination = LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.REPEATED_CALL_LOOP,
            detail=detail,
            turn=ctx.turn,
        )
        ctx.trace_lines.append(f"loop_guard={detail}")
        return True
    return False
