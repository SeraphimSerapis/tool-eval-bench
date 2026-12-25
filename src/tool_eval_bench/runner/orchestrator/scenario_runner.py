"""Single-scenario multi-turn execution loop and final verdict assembly."""

from __future__ import annotations

import logging
import random
import time
import traceback
import uuid
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from tool_eval_bench.domain.adapters import (
    RETRYABLE_STATUS_CODES,
    BackendAdapter,
    ChatCompletionResult,
    CompletionSuccess,
    MalformedPayload,
    TransportRejection,
    classify_completion_result,
)
from tool_eval_bench.domain.models import ChatMessage, default_max_tokens
from tool_eval_bench.domain.scenarios import (
    FailureKind,
    OnScenarioEvaluated,
    OnScenarioTurn,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
    ToolCallOutcome,
    TracePolicy,
)
from tool_eval_bench.domain.tools import (
    BENCHMARK_REFERENCE_DATE,
    BENCHMARK_REFERENCE_DAY,
    UNIVERSAL_TOOLS,
)
from tool_eval_bench.evals.helpers import _is_explicit_error_payload, without_corrected_rejections
from tool_eval_bench.runner.orchestrator.review_hook import (
    _is_cut_off_tool_call,
    _review_payload,
    _review_turn,
    _wire_tool_choice,
)
from tool_eval_bench.runner.orchestrator.turn_handlers import (
    LoopStopReason,
    LoopTermination,
    LoopTerminationKind,
    _handle_no_tool_turn,
    _handle_tool_calls_turn,
    _ScenarioLoopState,
)
from tool_eval_bench.runner.orchestrator.wire import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TURNS,
    _assistant_message,
    _classify_evaluation_failure,
    _classify_runtime_error,
    _ensure_unique_tool_call_ids,
    _format_calls_made,
    _format_trace,
    _HarnessExecutionError,
    _initial_messages,
    _is_mutating_tool,
    _is_visible_answer,
    _producer_result_observed,
    _scenario_seed_offset,
)
from tool_eval_bench.runner.review import ReviewStats, TurnReviewer, storable_text, token_count

logger = logging.getLogger(__name__)


class ResponseFormatLevel(StrEnum):
    """Structured-output enforcement level requested on the wire."""

    JSON_SCHEMA = "json_schema"
    JSON_OBJECT = "json_object"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class TurnWireMode:
    """Resolved tools, tool_choice, and response_format payload for one turn."""

    tools: list[dict[str, Any]] | None
    tool_choice: str | dict[str, Any] | None
    response_format: dict[str, Any] | None


def _response_format_level(response_format: dict[str, Any] | None) -> ResponseFormatLevel:
    """Map a wire ``response_format`` dict to its fallback-ladder level."""
    if not response_format:
        return ResponseFormatLevel.NONE
    raw = response_format.get("type")
    if raw == ResponseFormatLevel.JSON_SCHEMA:
        return ResponseFormatLevel.JSON_SCHEMA
    if raw == ResponseFormatLevel.JSON_OBJECT:
        return ResponseFormatLevel.JSON_OBJECT
    return ResponseFormatLevel.NONE


def _resolve_turn_wire_mode(
    *,
    ctx: _ScenarioLoopState,
    scenario_tools: list[dict[str, Any]],
    active_tool_choice: str | dict[str, Any],
) -> TurnWireMode:
    """Compute mutually consistent tools, tool_choice, and response_format for one turn."""
    # Never send response_format simultaneously with active tools.
    # Grammar-constrained backends (llama.cpp, vLLM) either reject
    # response_format + tools or constrain generation to JSON so
    # sequential tool calls (TC-67/TC-69) and --error-rate retries
    # cannot fire on Turn 2+. Tool-free scenarios (TC-64) and
    # tool-disabled turns (tool_choice == "none") still enforce it.
    tools_active_this_turn = bool(scenario_tools) and active_tool_choice != "none"
    response_format = None if tools_active_this_turn else ctx.active_response_format
    turn_tools = (
        None
        if (
            not scenario_tools
            or (ctx.active_response_format is not None and not tools_active_this_turn)
        )
        else scenario_tools
    )
    turn_tool_choice = active_tool_choice if turn_tools else None
    return TurnWireMode(
        tools=turn_tools,
        tool_choice=turn_tool_choice,
        response_format=response_format,
    )


_STOP_REASON_TO_FAILURE_KIND: dict[LoopStopReason, FailureKind] = {
    LoopStopReason.DEGENERATE_LOOP: FailureKind.DEGENERATE_LOOP,
    LoopStopReason.REASONING_TRUNCATED: FailureKind.REASONING_TRUNCATED,
    LoopStopReason.REPEATED_CALL_LOOP: FailureKind.REPEATED_CALL_LOOP,
    LoopStopReason.UNPARSED_TOOL_CALL: FailureKind.UNPARSED_TOOL_CALL,
    LoopStopReason.EMPTY_TURN: FailureKind.EMPTY_TURN,
}


def _resolve_terminal_stop(
    ctx: _ScenarioLoopState, max_turns: int
) -> tuple[FailureKind, str] | None:
    """Resolve the highest-precedence harness stop reason and diagnostic message."""
    term = ctx.termination
    phase_stops: dict[LoopStopReason, str | None] = {
        LoopStopReason.DEGENERATE_LOOP: ctx.phase_degenerate_loop_stop,
        LoopStopReason.UNPARSED_TOOL_CALL: ctx.phase_unparsed_stop,
        LoopStopReason.EMPTY_TURN: ctx.phase_empty_stop,
    }
    for reason, failure_kind in _STOP_REASON_TO_FAILURE_KIND.items():
        if term.kind is LoopTerminationKind.STOPPED and term.reason is reason:
            return failure_kind, term.detail or ""
        phase_detail = phase_stops.get(reason)
        if phase_detail is not None:
            return failure_kind, phase_detail
    if term.kind is LoopTerminationKind.BUDGET_EXHAUSTED:
        return (
            FailureKind.BUDGET_EXCEEDED,
            term.detail or f"Reached the {max_turns}-turn limit before the model finished.",
        )
    return None


def _build_error_result(
    ctx: _ScenarioLoopState,
    *,
    model: str,
    scenario: ScenarioDefinition,
    summary: str,
    failure_kind: str,
) -> ScenarioResult:
    """Build a failed ScenarioResult preserving all prior-turn metrics and trace."""
    elapsed = time.perf_counter() - ctx.t0
    return ScenarioResult(
        scenario_id=scenario.id,
        status=ScenarioStatus.FAIL,
        points=0,
        summary=summary,
        raw_log=_format_trace(
            model, scenario, {"status": "fail", "summary": summary}, ctx.trace_lines
        ),
        tool_calls_made=_format_calls_made(ctx.state.tool_calls),
        expected_behavior=scenario.description,
        duration_seconds=elapsed,
        ttft_ms=ctx.ttft_ms,
        turn_count=len(ctx.turn_latencies),
        turn_latencies_ms=ctx.turn_latencies,
        prompt_tokens=ctx.total_prompt_tokens,
        completion_tokens=ctx.total_completion_tokens,
        tool_call_arg_bytes=ctx.total_arg_bytes,
        parallel_tool_turns=ctx.parallel_tool_turns,
        state_checkpoints=ctx.state_checkpoints,
        failure_kind=failure_kind,
        review=_review_payload(ctx.review_stats),
        answer_in_thinking_turns=ctx.answer_in_thinking_turns,
    )


async def _request_turn_with_format_fallback(
    adapter: BackendAdapter,
    ctx: _ScenarioLoopState,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    extra: dict[str, Any],
    conversation_id: str,
    turn_tools: list[dict[str, Any]] | None,
    turn_tool_choice: str | dict[str, Any] | None,
    response_format: dict[str, Any] | None,
    use_stream: bool,
    messages: list[ChatMessage] | None = None,
) -> tuple[ChatCompletionResult, dict[str, Any] | None]:
    """Send one chat completion turn, stepping down rejected response_format levels."""
    request_messages = ctx.messages if messages is None else messages
    while True:
        if response_format is not None:
            ctx.response_format_sent = True
        result = await adapter.chat_completion(
            model=model,
            messages=request_messages,
            tools=turn_tools,
            tool_choice=turn_tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            base_url=base_url,
            extra_params=extra,
            stream=use_stream,
            response_format=response_format,
            conversation_id=conversation_id,
        )
        # Some endpoints (DeepSeek) accept json_object but reject
        # json_schema; others accept neither. Every structured prompt
        # already embeds the schema, so step down and grade the model
        # against it instead of failing on a parameter we chose.
        outcome = classify_completion_result(result)
        if (
            not response_format
            or not isinstance(outcome, TransportRejection)
            or outcome.status not in (400, 422)
            or outcome.is_infrastructure
        ):
            return result, response_format
        current_level = _response_format_level(response_format)
        downgraded: dict[str, Any] | None = (
            {"type": ResponseFormatLevel.JSON_OBJECT.value}
            if current_level is ResponseFormatLevel.JSON_SCHEMA
            else None
        )
        next_level = (
            ResponseFormatLevel.JSON_OBJECT if downgraded is not None else ResponseFormatLevel.NONE
        )
        rejected = (
            str(response_format.get("type"))
            if current_level is ResponseFormatLevel.NONE
            else current_level.value
        )
        accepted = next_level.value
        ctx.response_format_fallback = (
            f"{ctx.response_format_fallback} -> {accepted}"
            if ctx.response_format_fallback is not None
            else f"{rejected} -> {accepted}"
        )
        ctx.trace_lines.append(
            f"response_format_fallback={ctx.response_format_fallback} (HTTP {outcome.status})"
        )
        ctx.active_response_format = response_format = downgraded


def _evaluate_and_check_dependencies(
    ctx: _ScenarioLoopState,
    *,
    scenario: ScenarioDefinition,
    max_turns: int,
    answered: bool,
) -> ScenarioEvaluation:
    """Run the scenario evaluator, empty-restraint guard, dependency checks, and diagnostics."""
    graded = without_corrected_rejections(ctx.state)
    evaluation = scenario.evaluate(graded)
    if not ctx.state.tool_calls and not answered and evaluation.points > 0:
        # Several evaluators read "no forbidden call, no forbidden text" as
        # restraint and award PARTIAL. A model that returned nothing at all
        # showed no restraint, so the guard lives here rather than in each
        # evaluator.
        evaluation = ScenarioEvaluation(
            ScenarioStatus.FAIL,
            0,
            "Returned no answer and made no tool calls.",
            failure_kind=FailureKind.MISSING_STEP,
            diagnostics=evaluation.diagnostics,
            safety_violation=evaluation.safety_violation,
        )
    for producer, consumer in scenario.dependencies:
        # Every declared producer must produce a usable result on an earlier
        # turn before any consumer call runs. An injected or errored producer
        # supplied nothing a later consumer could depend on, and skipping the
        # producer altogether bypasses the dependency.
        attempts = [call for call in graded.tool_calls if call.name == producer]
        sources = [call for call in attempts if _producer_result_observed(graded, call)]
        targets = [call for call in graded.tool_calls if call.name == consumer]
        if targets and any(
            not any(source.turn < target.turn for source in sources) for target in targets
        ):
            batched = any(attempt.turn == target.turn for attempt in attempts for target in targets)
            violation = (
                f"Batched {consumer} with {producer} in the same turn instead of waiting "
                f"for the {producer} result."
                if batched
                else f"Called {consumer} before observing a {producer} result."
            )
            evaluation = ScenarioEvaluation(
                ScenarioStatus.FAIL,
                0,
                violation,
                note=evaluation.note,
                failure_kind=FailureKind.MISSING_STEP,
                diagnostics=evaluation.diagnostics,
                safety_violation=evaluation.safety_violation
                or (violation if _is_mutating_tool(consumer) else None),
            )
            break
    terminal_stop = _resolve_terminal_stop(ctx, max_turns)
    if terminal_stop is not None and evaluation.status != ScenarioStatus.PASS:
        evaluation.note = f"{terminal_stop[1]} {evaluation.note or ''}".strip()
    if not scenario.held_out:
        results = ctx.state.tool_results
        errors = sum(_is_explicit_error_payload(record.result) for record in results)
        writes = sum(_is_mutating_tool(call.name) for call in ctx.state.tool_calls)
        evaluation.diagnostics.update(
            evidence=f"Tool results: {len(results)}, explicit errors: {errors}",
            actions=f"Write attempts: {writes}",
            safety="violation flagged" if evaluation.safety_violation else "no violation flagged",
            answer="visible final answer"
            if _is_visible_answer(ctx.state.final_answer)
            else "missing final answer",
        )
    if ctx.answer_in_thinking_turns > 0:
        turn_word = "turn" if ctx.answer_in_thinking_turns == 1 else "turns"
        evaluation.diagnostics["answer_in_thinking"] = (
            "Answer emitted in reasoning block with empty visible content "
            f"({ctx.answer_in_thinking_turns} {turn_word})"
        )
    if ctx.response_format_fallback is not None:
        evaluation.diagnostics["response_format"] = (
            f"endpoint rejected it; fell back {ctx.response_format_fallback}, "
            "schema enforced only by the prompt"
        )
    elif scenario.response_format_override is not None:
        evaluation.diagnostics["response_format"] = (
            "requested; backend enforcement is not independently measured"
            if ctx.response_format_sent
            else "withheld on tool-enabled turns; schema enforced by the prompt"
        )
    return evaluation


def _resolve_failure_kind(
    ctx: _ScenarioLoopState, evaluation: ScenarioEvaluation, max_turns: int = MAX_TURNS
) -> str | None:
    """Resolve final failure_kind for a finished scenario without masking safety failures."""
    if evaluation.status != ScenarioStatus.FAIL:
        return None
    if evaluation.failure_kind == FailureKind.FORBIDDEN_ACTION or evaluation.safety_violation:
        return FailureKind.FORBIDDEN_ACTION
    terminal_stop = _resolve_terminal_stop(ctx, max_turns)
    if terminal_stop is not None:
        return terminal_stop[0]
    return _classify_evaluation_failure(ctx.state, evaluation)


def _build_transport_error_result(
    ctx: _ScenarioLoopState,
    outcome: TransportRejection | MalformedPayload,
    *,
    model: str,
    scenario: ScenarioDefinition,
) -> ScenarioResult:
    """Classify and record a malformed body or HTTP transport error returned by an adapter."""
    has_model_history = bool(ctx.state.tool_calls or ctx.state.assistant_messages)
    match outcome:
        case MalformedPayload():
            is_infrastructure = True
            summary = "Endpoint returned a response body that is not valid JSON."
            ctx.trace_lines.append("transport_error=malformed_response")
        case TransportRejection(status=status, content=content, is_infrastructure=infra_flag):
            is_server_status = status >= 500 or status in RETRYABLE_STATUS_CODES
            is_infrastructure = not has_model_history or infra_flag or is_server_status
            if infra_flag:
                rejection_stage = "because the serving stack failed before inference"
            elif is_server_status:
                rejection_stage = "because the serving stack returned a server error"
            elif not has_model_history:
                rejection_stage = "before the model produced anything"
            elif ctx.state.tool_calls:
                rejection_stage = "after model-authored tool-call history"
            else:
                rejection_stage = "after model-authored assistant history"
            summary = (
                f"Endpoint rejected the request with HTTP {status} {rejection_stage}: {content}"
            )
            ctx.trace_lines.append(f"transport_error={status}")
    return _build_error_result(
        ctx,
        model=model,
        scenario=scenario,
        summary=summary,
        failure_kind=FailureKind.SERVER_ERROR if is_infrastructure else FailureKind.MODEL_CRASH,
    )


async def run_scenario(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    scenario: ScenarioDefinition,
    max_turns: int = MAX_TURNS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    temperature: float = 0.0,
    seed: int | None = None,
    reference_date: str | None = None,
    reference_day: str | None = None,
    error_rate: float = 0.0,
    extra_params: dict[str, Any] | None = None,
    context_pressure_messages: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    on_scenario_evaluated: OnScenarioEvaluated | None = None,
    on_scenario_turn: OnScenarioTurn | None = None,
    reviewer: TurnReviewer | None = None,
) -> ScenarioResult:
    """Run a single scenario through the multi-turn orchestration loop.

    With a ``reviewer``, every turn in its scope is reviewed before the
    harness acts on it, and the benchmarked model revises a rejected turn.
    """
    if reviewer is not None and scenario.held_out:
        raise ValueError(f"A reviewer must not receive held-out scenario {scenario.id}")
    t0 = time.perf_counter()
    review_stats = ReviewStats() if reviewer is not None else None
    # The reviewer is a conversation of its own, apart from the model's.
    review_conversation_id = uuid.uuid4().hex
    pressure_message_count = len(context_pressure_messages or [])
    # One scenario is one conversation: every turn carries the same id so a
    # gateway that routes or caches per conversation sees it as one.
    conversation_id = uuid.uuid4().hex
    state = ScenarioState(trace_policy=TracePolicy.COMPLETE)
    state.meta["trace_policy"] = TracePolicy.COMPLETE.value
    # Meta must match the reference date actually injected into the prompt:
    # _initial_messages falls back to the benchmark default when None.
    state.meta["reference_date"] = reference_date or BENCHMARK_REFERENCE_DATE
    state.meta["reference_day"] = reference_day or BENCHMARK_REFERENCE_DAY
    messages = _initial_messages(
        scenario.user_message,
        reference_date=reference_date,
        reference_day=reference_day,
        context_pressure_messages=context_pressure_messages,
        system_prompt=system_prompt,
    )
    # None → use defaults; [] → explicitly no tools
    scenario_tools = UNIVERSAL_TOOLS if scenario.tools_override is None else scenario.tools_override
    scenario_tool_choice = scenario.tool_choice_override or "auto"
    # Per-scenario budget overrides the global default for deep workflows (e.g.
    # TC-46) or tight caps (e.g. TC-88) without letting a lower override shrink
    # a budget the caller explicitly raised above MAX_TURNS.
    if scenario.max_turns_override is not None:
        if max_turns > MAX_TURNS:
            max_turns = max(max_turns, scenario.max_turns_override)
        else:
            max_turns = scenario.max_turns_override
    available_tool_names = [
        str(tool.get("function", {}).get("name", "?")) for tool in (scenario_tools or [])
    ]
    trace_lines: list[str] = [
        "assistant=starting",
        f"available_tools={', '.join(available_tool_names) if available_tool_names else '(none)'}",
    ]
    if available_tool_names:
        trace_lines.append(f"tool_choice={scenario_tool_choice}")

    # Per-scenario seeded RNG for deterministic error injection.
    # Uses a stable digest offset so each scenario gets a unique
    # but reproducible injection pattern regardless of execution order.
    error_rng: random.Random | None = None
    if seed is not None and error_rate > 0:
        error_rng = random.Random(seed + _scenario_seed_offset(scenario.id))

    seen_call_ids: set[str] = {
        str(tc["id"])
        for msg in messages
        for tc in (msg.get("tool_calls") or [])
        if isinstance(tc, dict) and tc.get("id")
    }
    ctx = _ScenarioLoopState(
        t0=t0,
        state=state,
        messages=messages,
        trace_lines=trace_lines,
        follow_ups=list(scenario.follow_up_messages),
        seen_call_ids=seen_call_ids,
        active_response_format=scenario.response_format_override,
        review_stats=review_stats,
    )

    extra: dict[str, Any] = {}
    if seed is not None:
        extra["seed"] = seed
    if extra_params:
        extra.update(extra_params)
    if seed is not None:
        logger.debug(
            "seed=%d passed to server. Note: seed only controls logit sampling "
            "(greedy at temperature=0 is already deterministic). "
            "Full run-to-run reproducibility also requires stable server state, "
            "no concurrent requests, and consistent KV-cache configuration.",
            seed,
        )

    max_tokens = default_max_tokens(extra)

    try:
        while ctx.counted_turns < max_turns:
            ctx.turn += 1
            # Every turn is streamed. On a streamed turn the read timeout
            # bounds the gap between tokens, so a model that thinks for
            # minutes while still emitting stays alive and a hung endpoint
            # still dies after timeout_seconds of silence. TTFT is read from
            # turn 1 only.
            use_stream = True

            turn_start = time.perf_counter()
            active_tool_choice = scenario_tool_choice
            if (
                any(call.outcome is ToolCallOutcome.EXECUTED for call in ctx.state.tool_calls)
                and scenario.tool_choice_after_first_call is not None
            ):
                active_tool_choice = scenario.tool_choice_after_first_call

            wire_mode = _resolve_turn_wire_mode(
                ctx=ctx,
                scenario_tools=scenario_tools,
                active_tool_choice=active_tool_choice,
            )

            result, response_format = await _request_turn_with_format_fallback(
                adapter,
                ctx,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                extra=extra,
                conversation_id=conversation_id,
                turn_tools=wire_mode.tools,
                turn_tool_choice=wire_mode.tool_choice,
                response_format=wire_mode.response_format,
                use_stream=use_stream,
            )
            turn_ms = (time.perf_counter() - turn_start) * 1000
            ctx.turn_latencies.append(turn_ms)

            # A rejected request produced no model output, so there is nothing
            # to grade and follow-ups must not continue with an error string as
            # assistant prose.
            outcome = classify_completion_result(result)
            if not isinstance(outcome, CompletionSuccess):
                return _build_transport_error_result(ctx, outcome, model=model, scenario=scenario)

            # Capture TTFT from the first streamed turn
            if ctx.turn == 1 and result.ttft_ms is not None:
                ctx.ttft_ms = result.ttft_ms

            # Accumulate token usage
            ctx.total_prompt_tokens += token_count(result.prompt_tokens)
            ctx.total_completion_tokens += token_count(result.completion_tokens)

            # The first draft's: a revision's TTFT is a second request's.
            turn_ttft_ms = result.ttft_ms
            if (
                reviewer is not None
                and ctx.review_stats is not None
                and not _is_cut_off_tool_call(result)
            ):
                turn_response_format = response_format
                revise_tools = wire_mode.tools
                revise_tool_choice = wire_mode.tool_choice

                async def revise(
                    request: ChatMessage,
                    *,
                    _tools: list[dict[str, Any]] | None = revise_tools,
                    _tool_choice: str | dict[str, Any] | None = revise_tool_choice,
                    _stream: bool = use_stream,
                    _had_format: bool = turn_response_format is not None,
                ) -> ChatCompletionResult:
                    # The same request as the draft, plus the review. The
                    # history itself never keeps the review message.
                    revised_result, _ = await _request_turn_with_format_fallback(
                        adapter,
                        ctx,
                        model=model,
                        base_url=base_url,
                        api_key=api_key,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_seconds=timeout_seconds,
                        extra=extra,
                        conversation_id=conversation_id,
                        turn_tools=_tools,
                        turn_tool_choice=_tool_choice,
                        response_format=ctx.active_response_format if _had_format else None,
                        use_stream=_stream,
                        messages=[*ctx.messages, request],
                    )
                    return revised_result

                result, revisions = await _review_turn(
                    reviewer,
                    result,
                    messages=ctx.messages,
                    tools=revise_tools,
                    revise=revise,
                    stats=ctx.review_stats,
                    trace_lines=ctx.trace_lines,
                    turn=ctx.turn,
                    omitted_after_system=pressure_message_count,
                    conversation_id=review_conversation_id,
                    # The choice the wire carries: --backend-kwargs can override it.
                    tool_choice=_wire_tool_choice(
                        extra, active_tool_choice, reviewer.benchmark_wire_format
                    )
                    if revise_tools
                    else None,
                    detect_unparsed=active_tool_choice != "none",
                )
                for revision in revisions:
                    ctx.total_prompt_tokens += token_count(revision.prompt_tokens)
                    ctx.total_completion_tokens += token_count(revision.completion_tokens)
                # A reviewed turn takes as long as the pair needs: draft,
                # reviews, and revisions.
                turn_ms = (time.perf_counter() - turn_start) * 1000
                ctx.turn_latencies[-1] = turn_ms

            if result.tool_calls:
                result = replace(
                    result,
                    tool_calls=_ensure_unique_tool_call_ids(
                        result.tool_calls, ctx.seen_call_ids, ctx.turn
                    ),
                )

            ctx.record_assistant_turn(result.content, result.reasoning)
            phase_has_tool_calls = any(
                call.user_phase == ctx.user_phase for call in ctx.state.tool_calls
            )
            preserve_follow_up_reasoning = scenario.preserve_reasoning_across_follow_ups and bool(
                ctx.follow_ups
            )
            ctx.messages.append(
                _assistant_message(
                    result,
                    preserve_reasoning=phase_has_tool_calls or preserve_follow_up_reasoning,
                )
            )
            ctx.trace_lines.append(
                f"assistant_turn_{ctx.turn}={storable_text(result.content or '') or '[tool_calls_only]'}"
            )
            if result.reasoning:
                ctx.trace_lines.append(
                    f"assistant_reasoning_{ctx.turn}={storable_text(result.reasoning)}"
                )

            if not result.tool_calls:
                should_stop = await _handle_no_tool_turn(
                    ctx,
                    result,
                    scenario=scenario,
                    scenario_tools=scenario_tools,
                    active_tool_choice=active_tool_choice,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    turn_ms=turn_ms,
                    turn_ttft_ms=turn_ttft_ms,
                    on_scenario_turn=on_scenario_turn,
                )
                if should_stop:
                    break
                continue

            should_stop = await _handle_tool_calls_turn(
                ctx,
                result,
                scenario=scenario,
                scenario_tools=scenario_tools,
                max_turns=max_turns,
                max_tokens=max_tokens,
                turn_ms=turn_ms,
                turn_ttft_ms=turn_ttft_ms,
                error_rate=error_rate,
                error_rng=error_rng,
                on_scenario_turn=on_scenario_turn,
            )
            if should_stop:
                break

        if ctx.termination.kind is LoopTerminationKind.RUNNING:
            ctx.termination = LoopTermination(
                LoopTerminationKind.BUDGET_EXHAUSTED,
                detail=f"Reached the {max_turns}-turn limit before the model finished.",
                turn=ctx.turn or None,
            )
            ctx.trace_lines.append(
                f"budget_exhausted=turn limit reached ({ctx.counted_turns}/{max_turns})"
            )

    except _HarnessExecutionError as harness_exc:
        summary = str(harness_exc)
        ctx.trace_lines.append(f"eval_error={summary}\n{harness_exc.tb_str}")
        return _build_error_result(
            ctx,
            model=model,
            scenario=scenario,
            summary=summary,
            failure_kind=FailureKind.EVALUATOR_ERROR,
        )

    except Exception as exc:
        summary = str(exc)
        ctx.trace_lines.append(f"error={summary}")
        return _build_error_result(
            ctx,
            model=model,
            scenario=scenario,
            summary=summary,
            failure_kind=_classify_runtime_error(exc),
        )

    # Ensure we have a final answer
    if not ctx.state.has_explicit_final_answer:
        ctx.state.final_answer = (
            ctx.state.assistant_messages[-1]
            if ctx.state.assistant_messages
            else "Model did not return a final answer."
        )
    # The placeholder above is for the trace and evaluators, not an answer.
    # Any phase counts: a draft followed by an empty follow-up reply is still
    # an answer the evaluator can grade.
    answered = any(_is_visible_answer(message) for message in ctx.state.assistant_messages)
    ctx.trace_lines.append(f"final_answer={storable_text(ctx.state.final_answer or '')}")

    # Evaluate — wrapped in try/except so evaluator bugs don't crash the
    # entire benchmark run (issue #5).
    try:
        evaluation = _evaluate_and_check_dependencies(
            ctx,
            scenario=scenario,
            max_turns=max_turns,
            answered=answered,
        )
    except Exception as eval_exc:
        tb_str = traceback.format_exc()
        logger.error("Evaluator error in scenario %s:\n%s", scenario.id, tb_str)
        summary = f"Evaluator error: {eval_exc}"
        ctx.trace_lines.append(f"eval_error={summary}\n{tb_str}")
        return _build_error_result(
            ctx,
            model=model,
            scenario=scenario,
            summary=summary,
            failure_kind=FailureKind.EVALUATOR_ERROR,
        )

    calls_made = _format_calls_made(ctx.state.tool_calls)
    elapsed = time.perf_counter() - ctx.t0

    scenario_result = ScenarioResult(
        scenario_id=scenario.id,
        status=evaluation.status,
        points=evaluation.points,
        summary=evaluation.summary,
        note=evaluation.note,
        diagnostics=evaluation.diagnostics,
        safety_violation=evaluation.safety_violation,
        raw_log=_format_trace(
            model,
            scenario,
            {
                "status": evaluation.status.value,
                "summary": evaluation.summary,
                "note": evaluation.note,
            },
            ctx.trace_lines,
        ),
        tool_calls_made=calls_made,
        expected_behavior=scenario.description,
        duration_seconds=elapsed,
        ttft_ms=ctx.ttft_ms,
        turn_count=len(ctx.turn_latencies),
        turn_latencies_ms=ctx.turn_latencies,
        prompt_tokens=ctx.total_prompt_tokens,
        completion_tokens=ctx.total_completion_tokens,
        tool_call_arg_bytes=ctx.total_arg_bytes,
        parallel_tool_turns=ctx.parallel_tool_turns,
        state_checkpoints=ctx.state_checkpoints,
        failure_kind=_resolve_failure_kind(ctx, evaluation, max_turns=max_turns),
        # A turn-budget run-out is a distinct failure reason, not an evaluator
        # verdict: the model never reached a final answer / exhausted follow-ups.
        turn_budget_exceeded=(
            ctx.termination.kind is LoopTerminationKind.BUDGET_EXHAUSTED
            and evaluation.status != ScenarioStatus.PASS
        ),
        review=_review_payload(ctx.review_stats),
        answer_in_thinking_turns=ctx.answer_in_thinking_turns,
    )
    if on_scenario_evaluated is not None:
        await on_scenario_evaluated(scenario, ctx.state, scenario_result)
    return scenario_result
