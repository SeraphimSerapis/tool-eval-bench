"""Turn-review integration and revision validation helpers for the orchestrator."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from tool_eval_bench.domain.adapters import (
    ChatCompletionResult,
    CompletionSuccess,
    MalformedPayload,
    TransportRejection,
    classify_completion_result,
)
from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.domain.wire_hygiene import detect_unparsed_tool_call
from tool_eval_bench.runner.orchestrator.wire import (
    _detect_turn_degenerate_loop,
    _is_visible_answer,
    _parses_as_json,
)
from tool_eval_bench.runner.review import (
    ReviewStats,
    TurnReviewer,
    finish_reason_label,
    revision_request,
    storable_text,
    storable_value,
)


class ReviewRoundKind(StrEnum):
    """Outcome of a single review round."""

    NOT_APPLICABLE = "not_applicable"
    VERDICT_STOP = "verdict_stop"
    REVISION_ERROR = "revision_error"
    REVISION_UNUSABLE = "revision_unusable"
    REVISED = "revised"


@dataclass(frozen=True)
class ReviewRoundOutcome:
    """Structured outcome for one iteration of the review loop."""

    kind: ReviewRoundKind
    draft: ChatCompletionResult
    revision: ChatCompletionResult | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ReviewSession:
    """Per-turn review context shared across all rounds of a turn."""

    reviewer: TurnReviewer
    stats: ReviewStats
    trace_lines: list[str]
    turn: int
    omitted_after_system: int
    conversation_id: str
    tool_choice: str | dict[str, Any] | None = None
    detect_unparsed: bool = True


@dataclass(frozen=True)
class ReviewTurnResult:
    """Final turn and categorized revision history returned by ``run_review_turn``."""

    turn: ChatCompletionResult
    all_revisions: list[ChatCompletionResult]
    accepted_revisions: list[ChatCompletionResult]
    rejected_revisions: list[ChatCompletionResult]
    final_round_unreviewed: bool


def _review_payload(stats: ReviewStats | None) -> dict[str, Any] | None:
    return stats.to_dict() if stats is not None else None


async def _run_review_round(
    session: ReviewSession,
    draft: ChatCompletionResult,
    *,
    round_no: int,
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None,
    revise: Callable[[ChatMessage], Awaitable[ChatCompletionResult]],
) -> tuple[ReviewRoundOutcome, ChatCompletionResult | None]:
    from tool_eval_bench.runner import orchestrator as _orchestrator_pkg

    if not session.reviewer.applies(
        has_tool_calls=bool(draft.tool_calls), has_answer=_is_visible_answer(draft.content)
    ):
        return ReviewRoundOutcome(kind=ReviewRoundKind.NOT_APPLICABLE, draft=draft), None
    verdict = await session.reviewer.review(
        messages=messages,
        tools=tools,
        draft=draft,
        omitted_after_system=session.omitted_after_system,
        conversation_id=session.conversation_id,
        tool_choice=session.tool_choice,
    )
    session.stats.record(verdict)
    tag = f"{session.turn}.{round_no}"
    session.trace_lines.append(f"review_{tag}={verdict.trace_text()}")
    if verdict.verdict != "revise":
        return ReviewRoundOutcome(kind=ReviewRoundKind.VERDICT_STOP, draft=draft), None
    try:
        raw_revision = await revise(revision_request(draft, verdict.feedback))
    except Exception as exc:  # noqa: BLE001 - keep the draft, as for a reviewer error
        session.stats.revision_errors += 1
        # The type only: exception text can quote a server's reply.
        reason = type(exc).__name__
        session.trace_lines.append(f"revision_error_{tag}={reason}; kept the draft")
        return (
            ReviewRoundOutcome(kind=ReviewRoundKind.REVISION_ERROR, draft=draft, reason=reason),
            None,
        )
    match classify_completion_result(raw_revision):
        case TransportRejection(status=status):
            reason = f"HTTP {status}"
            session.stats.revision_errors += 1
            session.trace_lines.append(f"revision_error_{tag}={reason}; kept the draft")
            return (
                ReviewRoundOutcome(kind=ReviewRoundKind.REVISION_ERROR, draft=draft, reason=reason),
                None,
            )
        case MalformedPayload():
            reason = "malformed response"
            session.stats.revision_errors += 1
            session.trace_lines.append(f"revision_error_{tag}={reason}; kept the draft")
            return (
                ReviewRoundOutcome(kind=ReviewRoundKind.REVISION_ERROR, draft=draft, reason=reason),
                None,
            )
        case CompletionSuccess():
            pass

    # The revision becomes model output in the trace and the report, both
    # written as UTF-8; a lone surrogate from a JSON escape would break them.
    storable_revised = _storable_revision(raw_revision)
    try:
        # A revision is judged by the same markup rule as the turn path,
        # which follows the scenario's choice, not a wire override.
        detect = tools if session.detect_unparsed else None
        unusable = _orchestrator_pkg._unusable_revision(storable_revised, detect)
    except Exception as exc:  # noqa: BLE001 - a revision we cannot inspect is not used
        unusable = f"revision could not be inspected ({type(exc).__name__})"
    if unusable is not None:
        session.stats.revision_errors += 1
        session.trace_lines.append(f"revision_error_{tag}={unusable}; kept the draft")
        return (
            ReviewRoundOutcome(
                kind=ReviewRoundKind.REVISION_UNUSABLE,
                draft=draft,
                revision=raw_revision,
                reason=unusable,
            ),
            raw_revision,
        )
    session.trace_lines.append(
        f"rejected_draft_{tag}={storable_text(draft.content or '') or '[tool_calls_only]'}"
    )
    for call in draft.tool_calls:
        session.trace_lines.append(
            f"rejected_tool_call_{tag}={storable_text(call.name)} "
            f"{storable_text(call.arguments_str)}"
        )
    session.stats.revised += 1
    return (
        ReviewRoundOutcome(kind=ReviewRoundKind.REVISED, draft=draft, revision=storable_revised),
        raw_revision,
    )


async def run_review_turn(
    session: ReviewSession,
    draft: ChatCompletionResult,
    *,
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None,
    revise: Callable[[ChatMessage], Awaitable[ChatCompletionResult]],
) -> ReviewTurnResult:
    """Review ``draft`` and let the benchmarked model revise it on feedback.

    Returns the turn to act on and every revision the model produced, grouped
    into all, accepted, and rejected revisions, plus whether the final round
    accepted a revision without a subsequent review.
    """
    current_draft = draft
    all_revisions: list[ChatCompletionResult] = []
    accepted_revisions: list[ChatCompletionResult] = []
    rejected_revisions: list[ChatCompletionResult] = []
    final_round_unreviewed = False

    for round_no in range(1, session.reviewer.max_rounds + 1):
        outcome, raw_revision = await _run_review_round(
            session,
            current_draft,
            round_no=round_no,
            messages=messages,
            tools=tools,
            revise=revise,
        )
        if raw_revision is not None:
            all_revisions.append(raw_revision)
        match outcome.kind:
            case ReviewRoundKind.REVISED:
                if outcome.revision is not None:
                    accepted_revisions.append(outcome.revision)
                    current_draft = outcome.revision
                if round_no == session.reviewer.max_rounds:
                    final_round_unreviewed = True
                    session.trace_lines.append(
                        f"review_{session.turn}.{round_no}_note="
                        "revision accepted on final round (unreviewed)"
                    )
            case ReviewRoundKind.REVISION_UNUSABLE:
                if raw_revision is not None:
                    rejected_revisions.append(raw_revision)
                break
            case (
                ReviewRoundKind.NOT_APPLICABLE
                | ReviewRoundKind.VERDICT_STOP
                | ReviewRoundKind.REVISION_ERROR
            ):
                break

    return ReviewTurnResult(
        turn=current_draft,
        all_revisions=all_revisions,
        accepted_revisions=accepted_revisions,
        rejected_revisions=rejected_revisions,
        final_round_unreviewed=final_round_unreviewed,
    )


async def _review_turn(
    reviewer: TurnReviewer,
    draft: ChatCompletionResult,
    *,
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None,
    revise: Callable[[ChatMessage], Awaitable[ChatCompletionResult]],
    stats: ReviewStats,
    trace_lines: list[str],
    turn: int,
    omitted_after_system: int,
    conversation_id: str,
    tool_choice: str | dict[str, Any] | None = None,
    detect_unparsed: bool = True,
) -> tuple[ChatCompletionResult, list[ChatCompletionResult]]:
    """Review ``draft`` and let the benchmarked model revise it on feedback.

    Returns the turn to act on and every revision the model produced, used or
    not, so the caller can count their tokens. A reviewer error, a revision
    request the endpoint rejects, or a revision with nothing to act on leaves
    the current draft in place: review must never turn a working turn into a
    failed one. Replaced drafts appear only in the trace, never in
    ``messages`` or the scenario state.
    """
    session = ReviewSession(
        reviewer=reviewer,
        stats=stats,
        trace_lines=trace_lines,
        turn=turn,
        omitted_after_system=omitted_after_system,
        conversation_id=conversation_id,
        tool_choice=tool_choice,
        detect_unparsed=detect_unparsed,
    )
    result = await run_review_turn(
        session,
        draft,
        messages=messages,
        tools=tools,
        revise=revise,
    )
    return result.turn, result.all_revisions


def _wire_tool_choice(
    extra: dict[str, Any], choice: str | dict[str, Any], wire_format: str = "openai"
) -> str | dict[str, Any]:
    """The tool choice a request carries once ``--backend-kwargs`` overrides apply.

    Each adapter honours a different override: the OpenAI one sends
    ``tool_choice`` from the extra params over its own, the Gemini one sends
    ``toolConfig``, and the Messages API adapter drops both. A malformed
    override leaves the scenario's own choice in place.
    """
    if wire_format == "openai":
        overridden = extra.get("tool_choice")
        if isinstance(overridden, str | dict):
            return overridden
    elif wire_format == "gemini":
        native = extra.get("toolConfig")
        config = native.get("functionCallingConfig") if isinstance(native, dict) else None
        mode = config.get("mode") if isinstance(config, dict) else None
        if isinstance(mode, str):
            return {"NONE": "none", "ANY": "required", "AUTO": "auto"}.get(mode.upper(), choice)
    return choice


def _storable_revision(result: ChatCompletionResult) -> ChatCompletionResult:
    """``result`` with every text field UTF-8 can encode.

    Content, reasoning, and tool calls all reach the trace, tool arguments are
    measured as UTF-8, and IDs and provider metadata are replayed in the next
    request; an unencodable character in any of them would fail a scenario
    whose draft worked.
    """
    return replace(
        result,
        content=storable_text(result.content or ""),
        reasoning=storable_text(result.reasoning) if result.reasoning is not None else None,
        message_extra_content=storable_value(result.message_extra_content),
        tool_calls=[
            replace(
                call,
                id=storable_text(str(call.id)) if call.id is not None else call.id,
                name=storable_text(call.name),
                arguments_str=storable_text(call.arguments_str),
                extra_content=storable_value(call.extra_content),
            )
            for call in result.tool_calls
        ],
    )


def _is_cut_off_tool_call(result: ChatCompletionResult) -> bool:
    """Whether ``result`` stopped at ``max_tokens`` mid-way through tool arguments."""
    return result.finish_reason == "length" and any(
        not _parses_as_json(call.arguments_str) for call in result.tool_calls
    )


def _unusable_revision(
    result: ChatCompletionResult, tools: list[dict[str, Any]] | None
) -> str | None:
    """Why a revision gives the harness nothing to act on, or None when it does.

    A revision that stops at the token ceiling with no answer, enters a
    degenerate repetition loop, cuts off its tool arguments mid-generation, or
    emits tool-call markup the server did not parse would turn a draft that
    worked into a turn the harness tags as looping, truncated, empty, or
    unparsed. Those failures say nothing about the draft, so the draft stays.
    """
    if result.tool_calls and _is_cut_off_tool_call(result):
        return "revision cut off its tool-call arguments at the token ceiling"
    loop_hit = _detect_turn_degenerate_loop(result)
    if loop_hit is not None:
        channel, loop_info = loop_hit
        return (
            f"revision entered a degenerate repetition loop in {channel} "
            f"({loop_info.kind}: {loop_info.detail})"
        )
    if result.tool_calls:
        return None
    if tools and detect_unparsed_tool_call(result.content, tools) is not None:
        return "revision emitted tool-call markup the server did not parse"
    if _is_visible_answer(result.content):
        return None
    return (
        "revision had no answer and no tool call "
        f"(finish_reason={finish_reason_label(result.finish_reason)})"
    )
