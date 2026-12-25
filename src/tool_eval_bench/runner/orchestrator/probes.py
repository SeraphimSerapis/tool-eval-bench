"""Diagnostic tool-call and tool_choice wire probes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from tool_eval_bench.domain.adapters import BackendAdapter, ChatCompletionResult
from tool_eval_bench.domain.wire_hygiene import (
    detect_unparsed_tool_call,
    format_tool_parser_advice,
)
from tool_eval_bench.runner.orchestrator.wire import DEFAULT_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

# A trivial call for checking the endpoint's required-tool-call response path.
# Success does not prove server-side enforcement rather than model cooperation.
_TOOL_CHOICE_PROBE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "probe_ping",
            "description": "Acknowledge the probe. Call this with any value.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }
]


@dataclass(frozen=True)
class ToolChoiceProbe:
    """What the forced-call probe established about the endpoint.

    ``enforced`` is a legacy name for whether a tool call came back at all,
    not proof of server-side enforcement. False also covers inconclusive
    probes; ``detail`` explains why. ``arguments_intact``
    is whether that call carried the schema's required argument: an endpoint
    whose tool parser drops arguments under a forced call produces ``{}``,
    which a scenario would otherwise grade as the model sending an empty
    expression. ``detail`` is the sentence the report shows.
    """

    enforced: bool
    arguments_intact: bool
    detail: str


@dataclass(frozen=True)
class ToolCallWireProbe:
    """What the auto tool-call wire probe established about parser hygiene."""

    parsed: bool
    arguments_intact: bool
    detail: str
    unparsed_marker: str | None = None
    parser_family: str | None = None

    @property
    def enforced(self) -> bool:
        """Compatibility alias matching ToolChoiceProbe.enforced."""
        return self.parsed


@dataclass(frozen=True)
class _PingProbeOutcome:
    """Raw outcome from the shared probe_ping request/retry loop."""

    result: ChatCompletionResult | None
    attempts: tuple[str, ...]
    error: Exception | None = None


def _strip_probe_max_tokens(extra_params: dict[str, Any] | None) -> dict[str, Any]:
    """Remove caller token ceilings so a probe owns its retry budget."""
    probe_extra = dict(extra_params or {})
    for key in ("max_tokens", "max_completion_tokens", "maxOutputTokens"):
        probe_extra.pop(key, None)
    generation_config = probe_extra.get("generationConfig")
    if isinstance(generation_config, dict) and "maxOutputTokens" in generation_config:
        probe_extra["generationConfig"] = {
            k: v for k, v in generation_config.items() if k != "maxOutputTokens"
        }
    return probe_extra


async def _run_ping_probe(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    tool_choice: str,
    extra_params: dict[str, Any] | None,
    attempt_style: Literal["paren", "colon"],
) -> _PingProbeOutcome:
    """Execute the shared 2-budget ``probe_ping`` request loop."""
    probe_extra = _strip_probe_max_tokens(extra_params)
    attempts: list[str] = []
    result: ChatCompletionResult | None = None
    for max_tokens in (256, 4096):
        label = "probe" if not attempts else "retry"
        try:
            result = await adapter.chat_completion(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": "Call probe_ping with value 'ok'.",
                    }
                ],
                tools=_TOOL_CHOICE_PROBE_TOOLS,
                tool_choice=tool_choice,
                temperature=0.0,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                api_key=api_key,
                base_url=base_url,
                extra_params=probe_extra or None,
                stream=False,
            )
        except Exception as exc:  # noqa: BLE001 - a failed probe is inconclusive
            if attempt_style == "paren":
                logger.warning(
                    "tool_choice=required %s failed (%s); probe inconclusive", label, exc
                )
                attempts.append(f"{label}(max_tokens={max_tokens}, request failed)")
            else:
                logger.warning("tool-call wire %s failed: %s; probe inconclusive", label, exc)
                attempts.append(f"{label}: max_tokens={max_tokens}, request failed")
            return _PingProbeOutcome(result=None, attempts=tuple(attempts), error=exc)

        if attempt_style == "paren":
            attempts.append(
                f"{label}(max_tokens={max_tokens}, finish_reason={result.finish_reason}, "
                f"completion_tokens={result.completion_tokens})"
            )
        else:
            attempts.append(
                f"{label}: max_tokens={max_tokens}, finish_reason={result.finish_reason}, "
                f"completion_tokens={result.completion_tokens}"
            )
        if (
            result.transport_error_status is not None
            or result.malformed
            or result.tool_calls
            or result.finish_reason != "length"
        ):
            break

    return _PingProbeOutcome(result=result, attempts=tuple(attempts))


def _ping_arguments_intact(result: ChatCompletionResult) -> bool:
    """Return whether the first tool call is ``probe_ping`` with a non-empty ``value``."""
    call = result.tool_calls[0]
    if call.name != "probe_ping" or not isinstance(call.arguments, dict):
        return False
    raw_value = call.arguments.get("value")
    return raw_value is not None and bool(str(raw_value).strip())


@dataclass(frozen=True)
class _PingProbeSpec:
    """Mode-specific request mode and wording templates for ``probe_ping`` probes."""

    tool_choice: str
    attempt_style: Literal["paren", "colon"]
    error_prefix: Callable[[Exception | None], str]
    unparsed_raw_json: Callable[[str, str], str]
    unparsed_markup: Callable[[str, str], str]
    prose_detail: str
    intact_detail: str
    empty_args_detail: str


@dataclass(frozen=True)
class _ClassifiedPingProbe:
    """Unified classification across both ``tool_choice`` and parser probes."""

    observed: bool
    arguments_intact: bool
    detail: str
    unparsed_marker: str | None = None
    parser_family: str | None = None


_REQUIRED_PROBE_SPEC = _PingProbeSpec(
    tool_choice="required",
    attempt_style="paren",
    error_prefix=lambda err: f"inconclusive; probe request failed ({err})",
    unparsed_raw_json=lambda marker, advice: (
        f"unverified; the endpoint emitted unparsed {marker} in content instead of "
        f"structured tool_calls. {advice}"
    ),
    unparsed_markup=lambda marker, advice: (
        f"unverified; the endpoint emitted raw unparsed tool-call markup {marker} "
        f"in content instead of structured tool_calls. {advice}"
    ),
    prose_detail="unverified; the endpoint answered in prose instead of calling the tool",
    intact_detail=(
        "parsed tool call observed with tool_choice='required'; probe call carried arguments"
    ),
    empty_args_detail=(
        "parsed tool call observed with tool_choice='required', but it arrived with empty "
        "arguments; empty-argument calls in this scenario may be the tool parser rather than "
        "the model"
    ),
)

_PARSING_PROBE_SPEC = _PingProbeSpec(
    tool_choice="auto",
    attempt_style="colon",
    error_prefix=lambda err: f"inconclusive; probe request failed with {err}",
    unparsed_raw_json=lambda marker, advice: (
        f"unparsed tool call; the endpoint emitted {marker} in content instead of "
        f"structured tool_calls. {advice}"
    ),
    unparsed_markup=lambda marker, advice: (
        f"unparsed tool call; the endpoint emitted raw tool-call markup {marker} "
        f"in content instead of structured tool_calls. {advice}"
    ),
    prose_detail="no tool call; the model answered in prose instead of calling probe_ping",
    intact_detail="structured tool_calls parsed with intact arguments",
    empty_args_detail="structured tool_calls parsed, but probe_ping arrived with empty arguments",
)


async def _run_classified_ping_probe(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    extra_params: dict[str, Any] | None,
    spec: _PingProbeSpec,
) -> _ClassifiedPingProbe:
    """Execute ``_run_ping_probe`` and classify the response uniformly for either probe mode."""
    outcome = await _run_ping_probe(
        adapter,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        tool_choice=spec.tool_choice,
        extra_params=extra_params,
        attempt_style=spec.attempt_style,
    )
    attempts_suffix = "; ".join(outcome.attempts)
    if outcome.error is not None or outcome.result is None:
        return _ClassifiedPingProbe(
            False,
            False,
            f"{spec.error_prefix(outcome.error)}; {attempts_suffix}",
        )

    result = outcome.result
    observed = False
    arguments_intact = False
    unparsed_marker: str | None = None
    parser_family: str | None = None

    if result.transport_error_status is not None:
        detail = f"probe request rejected with HTTP {result.transport_error_status}"
    elif result.malformed:
        detail = "inconclusive; probe response was not valid JSON"
    elif not result.tool_calls:
        unparsed_match = detect_unparsed_tool_call(result.content, _TOOL_CHOICE_PROBE_TOOLS)
        if unparsed_match is not None:
            advice = format_tool_parser_advice(parser_family=unparsed_match.parser_family)
            formatter = (
                spec.unparsed_raw_json
                if unparsed_match.parser_family == "raw_json"
                else spec.unparsed_markup
            )
            detail = formatter(unparsed_match.marker, advice)
            unparsed_marker = unparsed_match.marker
            parser_family = unparsed_match.parser_family
        elif result.finish_reason == "length":
            detail = "inconclusive; probe exhausted both token budgets without a tool call"
            # Truncated text may be prose or a call cut off before it parsed,
            # so it is reported, not read as non-enforcement.
            if result.content.strip():
                detail += ", leaving partial text"
        elif result.content.strip():
            detail = spec.prose_detail
        else:
            detail = "inconclusive; probe returned no tool call or answer"
    else:
        observed = True
        arguments_intact = _ping_arguments_intact(result)
        detail = spec.intact_detail if arguments_intact else spec.empty_args_detail

    return _ClassifiedPingProbe(
        observed=observed,
        arguments_intact=arguments_intact,
        detail=f"{detail}; {attempts_suffix}",
        unparsed_marker=unparsed_marker,
        parser_family=parser_family,
    )


async def probe_tool_choice_required(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    extra_params: dict[str, Any] | None = None,
) -> ToolChoiceProbe:
    """Check for a parsed call with ``tool_choice="required"``, without gating scoring.

    The prompt agrees with the wire constraint. Contradictory instructions can
    derail reasoning models even when the scenario's own request works.
    A successful probe confirms a parsed call, not server-side enforcement;
    a failed probe cannot establish that a different prompt would fail.
    Retry truncation once because reasoning can consume the initial budget.
    """
    classified = await _run_classified_ping_probe(
        adapter,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        extra_params=extra_params,
        spec=_REQUIRED_PROBE_SPEC,
    )
    return ToolChoiceProbe(classified.observed, classified.arguments_intact, classified.detail)


async def probe_tool_call_parsing(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    extra_params: dict[str, Any] | None = None,
) -> ToolCallWireProbe:
    """Check whether a simple auto tool-call request returns structured tool_calls."""
    classified = await _run_classified_ping_probe(
        adapter,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        extra_params=extra_params,
        spec=_PARSING_PROBE_SPEC,
    )
    return ToolCallWireProbe(
        classified.observed,
        classified.arguments_intact,
        classified.detail,
        unparsed_marker=classified.unparsed_marker,
        parser_family=classified.parser_family,
    )


async def supports_tool_choice_required(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    extra_params: dict[str, Any] | None = None,
) -> bool:
    """Compatibility wrapper: whether a required-tool probe returned a parsed call."""
    probe = await probe_tool_choice_required(
        adapter,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        extra_params=extra_params,
    )
    return probe.enforced
