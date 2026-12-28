"""Inference-server validation and warm-up helpers."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NoReturn, TypeVar

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from tool_eval_bench.adapters.factory import build_adapter
from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.adapters.requests import minimal_request
from tool_eval_bench.cli.helpers import emit_headless_error
from tool_eval_bench.cli.helpers import redact_url as _redact_url
from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.errors import CONNECTION_FAILED, INVALID_RESPONSE, MODEL_NOT_AVAILABLE
from tool_eval_bench.domain.measurement import MeasurementClientFactory
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS
from tool_eval_bench.domain.wire_hygiene import format_tool_parser_advice
from tool_eval_bench.runner.latency_probe import (
    ApiTelemetryCheck,
    CacheRestoreResult,
    IdleBaseline,
    LatencyProbeReport,
    run_latency_probe,
)
from tool_eval_bench.runner.orchestrator import ToolCallWireProbe, probe_tool_call_parsing
from tool_eval_bench.runner.template_probe import ChatTemplateProbe, probe_chat_template_fidelity
from tool_eval_bench.utils.openai_compat import (
    max_tokens_retry_payload,
    output_token_limit_reached,
    sampling_retry_payload,
)
from tool_eval_bench.utils.tokenizers import extract_special_tokens, resolve_tokenizer
from tool_eval_bench.utils.urls import redact_urls

_T = TypeVar("_T")

_OUTPUT_TOKEN_CEILING_KEYS: frozenset[str] = frozenset(
    {"max_tokens", "max_completion_tokens", "maxOutputTokens"}
)


def _strip_output_token_ceilings(extra_params: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a copy of *extra_params* without output-token ceilings.

    Keeps the 1-token preflight and 4-token warm-up probes bounded even when
    ``--max-tokens`` or ``--backend-kwargs`` sets a large per-turn ceiling.
    """
    if not extra_params:
        return None
    cleaned: dict[str, Any] = {}
    for key, value in extra_params.items():
        if key in _OUTPUT_TOKEN_CEILING_KEYS:
            continue
        if key == "generationConfig" and isinstance(value, Mapping):
            nested = {k: v for k, v in value.items() if k not in _OUTPUT_TOKEN_CEILING_KEYS}
            if nested:
                cleaned[key] = nested
            continue
        cleaned[key] = value
    return cleaned or None


class PreflightOutcome(StrEnum):
    """Canonical outcome of a per-cell matrix pre-flight probe."""

    OK = "ok"
    REJECTED = "rejected"
    ERROR = "error"


@dataclass(frozen=True, slots=True, init=False)
class CellPreflightResult:
    """Non-exiting result of a 1-token per-cell matrix pre-flight check."""

    ok: bool
    rejected: bool
    status_code: int | None
    error: str | None
    outcome: PreflightOutcome

    def __init__(
        self,
        ok: bool | None = None,
        rejected: bool | None = None,
        status_code: int | None = None,
        error: str | None = None,
        *,
        outcome: PreflightOutcome | None = None,
    ) -> None:
        if outcome is not None:
            if not isinstance(outcome, PreflightOutcome):
                raise ValueError(f"invalid preflight outcome: {outcome!r}")
            expected_ok = outcome is PreflightOutcome.OK
            expected_rejected = outcome is PreflightOutcome.REJECTED
            if ok is not None and bool(ok) is not expected_ok:
                raise ValueError(f"ok={ok!r} contradicts outcome={outcome.value!r}")
            if rejected is not None and bool(rejected) is not expected_rejected:
                raise ValueError(f"rejected={rejected!r} contradicts outcome={outcome.value!r}")
            resolved_ok = expected_ok
            resolved_rejected = expected_rejected
            resolved_outcome = outcome
        else:
            if ok is None:
                raise ValueError("CellPreflightResult requires either ok or outcome")
            resolved_ok = bool(ok)
            resolved_rejected = bool(rejected)
            resolved_outcome = (
                PreflightOutcome.OK
                if resolved_ok
                else (PreflightOutcome.REJECTED if resolved_rejected else PreflightOutcome.ERROR)
            )
        object.__setattr__(self, "ok", resolved_ok)
        object.__setattr__(self, "rejected", resolved_rejected)
        object.__setattr__(self, "status_code", status_code)
        object.__setattr__(self, "error", error)
        object.__setattr__(self, "outcome", resolved_outcome)
        self.__post_init__()

    def __post_init__(self) -> None:
        if self.ok and self.rejected:
            raise ValueError("CellPreflightResult cannot be both ok and rejected")
        if self.ok and self.error is not None:
            raise ValueError("CellPreflightResult with ok=True cannot set error")
        if self.ok is not (self.outcome is PreflightOutcome.OK):
            raise ValueError(f"ok={self.ok!r} contradicts outcome={self.outcome.value!r}")
        if self.rejected is not (self.outcome is PreflightOutcome.REJECTED):
            raise ValueError(
                f"rejected={self.rejected!r} contradicts outcome={self.outcome.value!r}"
            )


def _emit_probe_event(event: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(event) + "\n")
    sys.stderr.flush()


def _emit_probe_summary(summary: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(summary) + "\n")
    sys.stdout.flush()


def _fail_preflight(
    console: Console,
    *,
    headless: bool,
    error_code: str,
    headless_msg: str,
    exit_code: int,
    heading: str,
    lines: tuple[tuple[str, str], ...],
    redact: bool,
) -> NoReturn:
    if headless:
        emit_headless_error(error_code, headless_msg, exit_code=exit_code)
    console.print(heading)
    for text, style in lines:
        shown = redact_urls(text) if redact else text
        console.print(f"[{style}]{escape(shown)}[/]" if style else shown)
    sys.exit(exit_code)


def _is_json_object(response: Any) -> bool:
    """Whether a response body parses as a JSON object, as every wire format answers."""
    try:
        return isinstance(response.json(), dict)
    except ValueError:
        return False


def preflight_model_check(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    headless: bool = False,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    temperature: float = 0.0,
    extra_params: dict[str, Any] | None = None,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
) -> None:
    """Verify that a listed model can serve a minimal completion."""
    import httpx

    show_url = display_url or base_url
    redact = show_url != base_url
    url, payload, req_headers = minimal_request(
        base_url,
        model,
        api_key,
        wire_format=wire_format,
        temperature=temperature,
        max_tokens=1,
        extra_params=_strip_output_token_ceilings(extra_params),
        headers=headers,
    )

    async def check() -> httpx.Response:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=req_headers)
            retry = max_tokens_retry_payload(
                payload, resp.status_code, resp.text
            ) or sampling_retry_payload(payload, resp.status_code, resp.text)
            return (
                await client.post(url, json=retry, headers=req_headers)
                if retry is not None
                else resp
            )

    try:
        response = asyncio.run(check())
        if response.status_code >= 400 and not output_token_limit_reached(
            response.status_code, response.text
        ):
            body = response.text[:300].strip()
            _fail_preflight(
                console,
                headless=headless,
                error_code=MODEL_NOT_AVAILABLE,
                headless_msg=(
                    f"Model '{model}' is listed in /v1/models but returned "
                    f"HTTP {response.status_code} on a test request: {body}"
                ),
                exit_code=3,
                heading="[bold red]✗ Model not available[/]",
                lines=(
                    (
                        f"Model '{model}' is listed in /v1/models but returned HTTP {response.status_code} on a test request.",
                        "red",
                    ),
                    (f"  {body}", "dim"),
                    (
                        "\n[yellow]The server lists this model but cannot serve it. Check server logs for model loading errors.[/]",
                        "",
                    ),
                ),
                redact=redact,
            )
        if response.status_code < 400 and not _is_json_object(response):
            # Reject non-JSON 200 replies (e.g. proxy HTML) before running scenarios.
            content_type = response.headers.get("Content-Type", "unknown")
            message = (
                f"Pre-flight request for model '{model}' returned a body that is not a JSON "
                f"object (HTTP {response.status_code}, Content-Type: {content_type}). "
                f"Body snippet: {response.text[:200]!r}"
            )
            _fail_preflight(
                console,
                headless=headless,
                error_code=INVALID_RESPONSE,
                headless_msg=message,
                exit_code=2,
                heading="[bold red]✗ Invalid response[/]",
                lines=((message, "red"),),
                redact=redact,
            )
    except httpx.ConnectError:
        _fail_preflight(
            console,
            headless=headless,
            error_code=CONNECTION_FAILED,
            headless_msg=f"Could not connect to {base_url} for pre-flight check.",
            exit_code=2,
            heading=f"[bold red]✗ Cannot connect to {escape(show_url)}[/]",
            lines=(),
            redact=False,
        )
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        _fail_preflight(
            console,
            headless=headless,
            error_code=MODEL_NOT_AVAILABLE,
            headless_msg=f"Pre-flight check failed with unexpected error: {detail}",
            exit_code=3,
            heading=f"[bold red]✗ Pre-flight check failed:[/] {escape(redact_urls(detail) if redact else detail)}",
            lines=(),
            redact=False,
        )


def check_cell_preflight(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    temperature: float = 0.0,
    extra_params: dict[str, Any] | None = None,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
) -> CellPreflightResult:
    """Run a non-exiting 1-token probe for one matrix cell's resolved config.

    Keeps the cell's thinking and reasoning-effort fields intact while
    stripping output-token ceilings so rejected 4xx configs are recorded as
    ``rejected`` instead of scored 0% across every scenario.
    """
    import httpx

    url, payload, req_headers = minimal_request(
        base_url,
        model,
        api_key,
        wire_format=wire_format,
        temperature=temperature,
        max_tokens=1,
        extra_params=_strip_output_token_ceilings(extra_params),
        headers=headers,
        preserve_thinking=True,
    )

    async def check() -> httpx.Response:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=req_headers)
            retry = max_tokens_retry_payload(
                payload, resp.status_code, resp.text
            ) or sampling_retry_payload(payload, resp.status_code, resp.text)
            return (
                await client.post(url, json=retry, headers=req_headers)
                if retry is not None
                else resp
            )

    try:
        response = asyncio.run(check())
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        return CellPreflightResult(outcome=PreflightOutcome.ERROR, error=redact_urls(detail))

    if response.status_code >= 400 and not output_token_limit_reached(
        response.status_code, response.text
    ):
        body = response.text[:300].strip()
        detail = f"HTTP {response.status_code}: {body}" if body else f"HTTP {response.status_code}"
        return CellPreflightResult(
            outcome=(
                PreflightOutcome.REJECTED
                if 400 <= response.status_code < 500
                else PreflightOutcome.ERROR
            ),
            status_code=response.status_code,
            error=redact_urls(detail),
        )
    if response.status_code < 400 and not _is_json_object(response):
        content_type = response.headers.get("Content-Type", "unknown")
        return CellPreflightResult(
            outcome=PreflightOutcome.ERROR,
            status_code=response.status_code,
            error=redact_urls(
                f"Non-JSON response (HTTP {response.status_code}, Content-Type: {content_type})"
            ),
        )
    return CellPreflightResult(outcome=PreflightOutcome.OK, status_code=response.status_code)


def warmup_server(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    wire_format: str = "openai",
    temperature: float = 0.0,
    extra_params: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
) -> None:
    """Prime the model server before measuring benchmark behavior."""
    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
    from tool_eval_bench.runner.throughput import WARMUP_EXTRA_PARAMS, WARMUP_MAX_TOKENS, warmup

    warmup_params = dict(_strip_output_token_ceilings(extra_params) or {})
    warmup_params.setdefault("chat_template_kwargs", WARMUP_EXTRA_PARAMS["chat_template_kwargs"])
    request = minimal_request(
        base_url,
        model,
        api_key,
        wire_format=wire_format,
        temperature=temperature,
        max_tokens=WARMUP_MAX_TOKENS,
        extra_params=warmup_params,
        headers=headers,
    )
    with console.status(
        "[dim]  Warming up server… (first request may be slow with speculative decoding)[/]",
        spinner="dots",
    ):
        try:
            ms = asyncio.run(
                warmup(
                    base_url,
                    model,
                    api_key,
                    timeout=120.0,
                    client_factory=HTTPMeasurementClient,
                    request=request,
                )
            )
            suffix = " — JIT/CUDA graph compilation on first request" if ms > 10_000 else ""
            console.print(f"  [bold green]✓[/] Warm-up complete [dim]({ms:.0f} ms{suffix})[/]")
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            body = getattr(getattr(exc, "response", None), "text", "").strip()
            if body and body not in message:
                message = f"{message}: {body[:300]}"
            if display_url is not None and display_url != base_url:
                message = redact_urls(message)
            console.print(f"  [bold yellow]⚠[/] Warm-up failed [dim]({escape(message)})[/]")


def _with_probe_adapter(
    *,
    base_url: str,
    wire_format: str,
    headers: Mapping[str, str] | None,
    adapter: BackendAdapter | None,
    run_check: Callable[[BackendAdapter], Awaitable[_T]],
) -> _T:
    """Run an async probe against *adapter*, closing an owned adapter cleanly."""

    async def _run() -> _T:
        owned = adapter is None
        active = (
            adapter
            if adapter is not None
            else build_adapter(base_url, wire_format=wire_format, default_headers=headers)
        )
        try:
            return await run_check(active)
        finally:
            if owned and (aclose := getattr(active, "aclose", None)) is not None:
                await aclose()

    return asyncio.run(_run())


def _tool_probe_event(probe: ToolCallWireProbe, advice: str | None) -> dict[str, Any]:
    ok = probe.parsed and probe.arguments_intact
    event: dict[str, Any] = {
        "event": "tool_call_probe",
        "status": "ok" if ok else "failed",
        "parsed": probe.parsed,
        "arguments_intact": probe.arguments_intact,
        "detail": redact_urls(probe.detail),
    }
    for key, val in (
        ("unparsed_marker", probe.unparsed_marker),
        ("parser_family", probe.parser_family),
        ("advice", advice),
    ):
        if val is not None:
            event[key] = val
    return event


def _render_tool_call_probe(
    console: Console,
    probe: ToolCallWireProbe,
    *,
    base_url: str,
    display_url: str | None = None,
    backend: str | None = None,
    engine_name: str | None = None,
    headless: bool = False,
) -> bool:
    """Render or emit one tool-call wire probe result and return whether it passed."""
    show_url = display_url or base_url
    ok = probe.parsed and probe.arguments_intact
    advice = (
        None
        if ok
        else format_tool_parser_advice(
            backend=backend, engine_name=engine_name, parser_family=probe.parser_family
        )
    )
    if headless:
        _emit_probe_event(_tool_probe_event(probe, advice))
    elif ok:
        console.print(
            "  [bold green]✓[/] Tool-call wire parsing verified: structured tool_calls arrived with intact arguments"
        )
    else:
        if probe.unparsed_marker is not None:
            console.print(
                f"  [bold yellow]⚠[/] [yellow]Unparsed tool-call output detected: endpoint emitted "
                f"{escape(probe.unparsed_marker)} in content instead of tool_calls.[/]"
            )
        else:
            detail = redact_urls(probe.detail) if show_url != base_url else probe.detail
            console.print(
                f"  [bold yellow]⚠[/] [yellow]Tool-call wire check did not confirm structured tool_calls: {escape(detail)}[/]"
            )
        if advice is not None:
            console.print(f"  [yellow]  {escape(advice)}[/]")
    return ok


def check_tool_call_wire_parsing(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    backend: str | None = None,
    engine_name: str | None = None,
    headless: bool = False,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    extra_params: dict[str, Any] | None = None,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
    adapter: BackendAdapter | None = None,
    exit_on_failure: bool = False,
) -> ToolCallWireProbe:
    """Verify that the endpoint parses a simple tool call into structured tool_calls."""
    probe = _with_probe_adapter(
        base_url=base_url,
        wire_format=wire_format,
        headers=headers,
        adapter=adapter,
        run_check=lambda active: probe_tool_call_parsing(
            active,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            extra_params=extra_params,
        ),
    )
    ok = _render_tool_call_probe(
        console,
        probe,
        base_url=base_url,
        display_url=display_url,
        backend=backend,
        engine_name=engine_name,
        headless=headless,
    )
    if exit_on_failure and not ok:
        sys.exit(1)
    return probe


def _template_probe_advice(
    probe: ChatTemplateProbe,
    *,
    backend: str | None = None,
    engine_name: str | None = None,
) -> str | None:
    """Return concrete remediation advice for a failed chat-template probe."""
    if probe.passed:
        return None
    if probe.parser_family is not None:
        return format_tool_parser_advice(
            backend=backend, engine_name=engine_name, parser_family=probe.parser_family
        )
    return {
        "tool_replay_template_error": (
            "Inspect the server chat template (--chat-template on vLLM/SGLang or "
            "--jinja on llama.cpp); tool-response messages were not preserved."
        ),
        "multi_turn_template_error": (
            "Inspect the server chat template; multi-turn user/assistant history was dropped or mangled."
        ),
        "template_token_leak": (
            "Check stop tokens and chat-template or reasoning-parser settings on the "
            "serving stack; special control tokens leaked into visible output."
        ),
    }.get(probe.diagnosis)


def _template_probe_event(
    probe: ChatTemplateProbe,
    *,
    tokenizer_source: str | None = None,
    advice: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "template_probe",
        "status": "ok" if probe.passed else "failed",
        "passed": probe.passed,
        "diagnosis": probe.diagnosis,
        "detail": redact_urls(probe.detail),
        **({"tokenizer_source": tokenizer_source} if tokenizer_source is not None else {}),
        "tokenizer_tokens_checked": probe.tokenizer_tokens_checked,
        "checks": [
            {
                **check.to_dict(),
                "detail": redact_urls(check.detail),
                **({"error": redact_urls(check.error)} if check.error is not None else {}),
            }
            for check in probe.checks
        ],
    }
    for key, val in (
        ("diagnoses", list(probe.diagnoses) if probe.diagnoses else None),
        ("leaked_tokens", list(probe.leaked_tokens) if probe.leaked_tokens else None),
        ("unparsed_marker", probe.unparsed_marker),
        ("parser_family", probe.parser_family),
        ("advice", advice),
    ):
        if val is not None:
            event[key] = val
    return event


def _render_template_probe(
    console: Console,
    probe: ChatTemplateProbe,
    *,
    tokenizer_source: str,
    base_url: str,
    display_url: str | None = None,
    backend: str | None = None,
    engine_name: str | None = None,
    headless: bool = False,
) -> None:
    """Render or emit one chat-template fidelity probe result."""
    show_url = display_url or base_url
    advice = _template_probe_advice(probe, backend=backend, engine_name=engine_name)
    redact = show_url != base_url
    if headless:
        _emit_probe_event(
            _template_probe_event(probe, tokenizer_source=tokenizer_source, advice=advice)
        )
        return
    if probe.passed:
        console.print(
            "  [bold green]✓[/] Chat-template fidelity verified: "
            "tool replay, multi-turn history, and token hygiene passed"
        )
    else:
        detail = redact_urls(probe.detail) if redact else probe.detail
        console.print(
            f"  [bold yellow]⚠[/] [yellow]Chat-template fidelity check failed "
            f"({escape(probe.diagnosis)}): {escape(detail)}[/]"
        )
    if probe.tokenizer_tokens_checked > 0:
        console.print(
            f"  [dim]  Checked {probe.tokenizer_tokens_checked} tokenizer control "
            f"token(s) ({escape(tokenizer_source)})[/]"
        )
    for check in probe.checks:
        mark = "[green]✓[/]" if check.passed else "[red]✗[/]"
        check_detail = redact_urls(check.detail) if redact else check.detail
        console.print(f"    {mark} {escape(check.name)}: [dim]{escape(check_detail)}[/]")
    if not probe.passed and advice is not None:
        console.print(f"  [yellow]  {escape(advice)}[/]")


def check_chat_template_fidelity(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    backend: str | None = None,
    engine_name: str | None = None,
    headless: bool = False,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    extra_params: dict[str, Any] | None = None,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
    tokenizer: str | None = None,
    adapter: BackendAdapter | None = None,
    exit_on_failure: bool = False,
) -> ChatTemplateProbe:
    """Verify chat-template replay fidelity and absence of leaked special tokens."""
    resolution = resolve_tokenizer(model, explicit=tokenizer)
    special_tokens = (
        extract_special_tokens(resolution.path) if resolution.path is not None else frozenset()
    )
    probe = _with_probe_adapter(
        base_url=base_url,
        wire_format=wire_format,
        headers=headers,
        adapter=adapter,
        run_check=lambda active: probe_chat_template_fidelity(
            active,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            extra_params=extra_params,
            special_tokens=special_tokens,
        ),
    )
    _render_template_probe(
        console,
        probe,
        tokenizer_source=resolution.source,
        base_url=base_url,
        display_url=display_url,
        backend=backend,
        engine_name=engine_name,
        headless=headless,
    )
    if exit_on_failure and not probe.passed:
        sys.exit(1)
    return probe


_DEFAULT_CHECK_TOOL_CALL = check_tool_call_wire_parsing
_DEFAULT_CHECK_CHAT_TEMPLATE = check_chat_template_fidelity


@dataclass(frozen=True, slots=True)
class FunctionalProbesResult:
    """Combined outcome of tool-call wire and chat-template probes."""

    tool_probe: ToolCallWireProbe | None = None
    tool_error: Exception | None = None
    template_probe: ChatTemplateProbe | None = None
    template_error: Exception | None = None


def run_functional_probes(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    check_tools: bool = True,
    check_template: bool = True,
    backend: str | None = None,
    engine_name: str | None = None,
    headless: bool = False,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    extra_params: dict[str, Any] | None = None,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
    tokenizer: str | None = None,
    adapter: BackendAdapter | None = None,
    isolate_errors: bool = False,
) -> FunctionalProbesResult:
    """Run requested functional probes, sharing one adapter and event loop when both run."""
    if not check_tools and not check_template:
        return FunctionalProbesResult()

    unpatched = (
        check_tool_call_wire_parsing is _DEFAULT_CHECK_TOOL_CALL
        and check_chat_template_fidelity is _DEFAULT_CHECK_CHAT_TEMPLATE
    )
    if check_tools and check_template and unpatched:

        async def _run_both(
            active: BackendAdapter,
        ) -> tuple[
            ToolCallWireProbe | BaseException,
            tuple[ChatTemplateProbe, str] | BaseException,
        ]:
            async def _run_tools() -> ToolCallWireProbe:
                return await probe_tool_call_parsing(
                    active,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_seconds=timeout_seconds,
                    extra_params=extra_params,
                )

            async def _run_template() -> tuple[ChatTemplateProbe, str]:
                resolution = resolve_tokenizer(model, explicit=tokenizer)
                special_tokens = (
                    extract_special_tokens(resolution.path)
                    if resolution.path is not None
                    else frozenset()
                )
                probe = await probe_chat_template_fidelity(
                    active,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_seconds=timeout_seconds,
                    extra_params=extra_params,
                    special_tokens=special_tokens,
                )
                return probe, resolution.source

            tool_res, tpl_res = await asyncio.gather(
                _run_tools(), _run_template(), return_exceptions=True
            )
            return tool_res, tpl_res

        tool_res, tpl_res = _with_probe_adapter(
            base_url=base_url,
            wire_format=wire_format,
            headers=headers,
            adapter=adapter,
            run_check=_run_both,
        )
        if isinstance(tool_res, BaseException) and not isinstance(tool_res, Exception):
            raise tool_res
        if isinstance(tpl_res, BaseException) and not isinstance(tpl_res, Exception):
            raise tpl_res

        tool_probe: ToolCallWireProbe | None = None
        tool_error: Exception | None = None
        if isinstance(tool_res, Exception):
            if not isolate_errors:
                raise tool_res
            tool_error = tool_res
        else:
            tool_probe = tool_res
            _render_tool_call_probe(
                console,
                tool_probe,
                base_url=base_url,
                display_url=display_url,
                backend=backend,
                engine_name=engine_name,
                headless=headless,
            )

        template_probe: ChatTemplateProbe | None = None
        template_error: Exception | None = None
        if isinstance(tpl_res, Exception):
            if not isolate_errors:
                raise tpl_res
            template_error = tpl_res
        else:
            template_probe, tokenizer_source = tpl_res
            _render_template_probe(
                console,
                template_probe,
                tokenizer_source=tokenizer_source,
                base_url=base_url,
                display_url=display_url,
                backend=backend,
                engine_name=engine_name,
                headless=headless,
            )
        return FunctionalProbesResult(
            tool_probe=tool_probe,
            tool_error=tool_error,
            template_probe=template_probe,
            template_error=template_error,
        )

    tool_probe = None
    tool_error = None
    if check_tools:
        try:
            tool_probe = check_tool_call_wire_parsing(
                console,
                base_url,
                model,
                api_key,
                backend=backend,
                engine_name=engine_name,
                headless=headless,
                timeout_seconds=timeout_seconds,
                extra_params=extra_params,
                wire_format=wire_format,
                headers=headers,
                display_url=display_url,
                adapter=adapter,
                exit_on_failure=False,
            )
        except Exception as exc:  # noqa: BLE001
            if not isolate_errors:
                raise
            tool_error = exc

    template_probe = None
    template_error = None
    if check_template:
        try:
            template_probe = check_chat_template_fidelity(
                console,
                base_url,
                model,
                api_key,
                backend=backend,
                engine_name=engine_name,
                headless=headless,
                timeout_seconds=timeout_seconds,
                extra_params=extra_params,
                wire_format=wire_format,
                headers=headers,
                display_url=display_url,
                tokenizer=tokenizer,
                adapter=adapter,
                exit_on_failure=False,
            )
        except Exception as exc:  # noqa: BLE001
            if not isolate_errors:
                raise
            template_error = exc

    return FunctionalProbesResult(
        tool_probe=tool_probe,
        tool_error=tool_error,
        template_probe=template_probe,
        template_error=template_error,
    )


def _render_cache_latency_table(
    console: Console,
    report: LatencyProbeReport,
    *,
    base_url: str,
    display_url: str | None,
) -> None:
    ib = report.idle_baseline
    cr = report.cache_restore
    tel = report.telemetry
    table = Table(
        title="[bold]Cache & Latency Probe[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
    )
    table.add_column("Metric", no_wrap=True)
    table.add_column("Value", justify="right")

    idle_val = (
        f"{ib.median_ttft_ms:.1f} ms / {ib.p90_ttft_ms:.1f} ms"
        if ib.successful_requests > 0
        else "—"
    )
    table.add_row("Idle TTFT (median / p90)", idle_val)

    if cr.cold_ttft_ms > 0 and cr.cached_ttft_ms > 0 and cr.speedup_ratio is not None:
        restore_val = (
            f"{cr.speedup_ratio:.2f}x ({cr.cold_ttft_ms:.0f} -> {cr.cached_ttft_ms:.0f} ms)"
        )
    else:
        restore_val = "—"
    table.add_row("Cache Restore Speedup", restore_val)

    hit_val = f"{cr.cache_hit_rate * 100:.1f}%" if cr.cache_hit_rate is not None else "not reported"
    table.add_row("Cache Hit %", hit_val)

    block_val = f"{cr.kv_block_size} tokens" if cr.kv_block_size is not None else "—"
    table.add_row("Inferred KV Block Size", block_val)

    telemetry_flags = (
        f"usage={'yes' if tel.usage_present else 'no'}, "
        f"cached={'yes' if tel.cached_tokens_reported else 'no'}, "
        f"reasoning={'yes' if tel.reasoning_tokens_reported else 'no'}, "
        f"timings={'yes' if tel.timings_present else 'no'}"
    )
    table.add_row("API Telemetry", telemetry_flags)

    if report.latency_model is not None:
        table.add_row("Fixed (s)", f"{report.latency_model.fixed_s:.4f}")
        if report.latency_model.fresh_s_per_token > 0:
            table.add_row(
                "Fresh Prefill", f"{1.0 / report.latency_model.fresh_s_per_token:,.0f} tok/s"
            )

    console.print(table)
    if tel.stream_buffered:
        console.print(
            "  [bold yellow]⚠[/] [yellow]Stream buffering detected: SSE chunks arrived in a burst; client-side TTFT and decode rates may be distorted.[/]"
        )
    if not report.passed:
        err_msg = (
            tel.error or cr.error or (ib.errors[0] if ib.errors else "cache/latency probe failed")
        )
        shown_err = redact_urls(err_msg) if (display_url or base_url) != base_url else err_msg
        console.print(f"  [bold red]✗[/] [red]Cache & latency probe failed: {escape(shown_err)}[/]")


def check_cache_and_latency(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    headless: bool = False,
    quick: bool = False,
    full: bool = False,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
    client_factory: MeasurementClientFactory | None = None,
    exit_on_failure: bool = False,
) -> LatencyProbeReport:
    """Measure telemetry honesty, idle TTFT, KV prefix restoration, and latency scaling."""
    active_factory = client_factory or HTTPMeasurementClient
    try:
        report = asyncio.run(
            run_latency_probe(
                base_url,
                model,
                api_key,
                client_factory=active_factory,
                quick=quick,
                full=full,
                timeout=timeout_seconds,
                headers=headers,
            )
        )
    except Exception as exc:
        err = redact_urls(str(exc).strip() or type(exc).__name__)
        report = LatencyProbeReport(
            model=model,
            base_url=_redact_url(base_url),
            quick=quick,
            full=full,
            telemetry=ApiTelemetryCheck(error=err),
            idle_baseline=IdleBaseline(),
            cache_restore=CacheRestoreResult(error=err),
            passed=False,
        )

    if headless:
        _emit_probe_event(
            {
                "event": "cache_latency_probe",
                "status": "ok" if report.passed else "failed",
                **report.to_dict(),
            }
        )
    else:
        _render_cache_latency_table(console, report, base_url=base_url, display_url=display_url)
    if exit_on_failure and not report.passed:
        sys.exit(1)
    return report


def _fail_probe(
    console: Console,
    *,
    headless: bool,
    check_tools: bool,
    check_template: bool,
    check_cache: bool = False,
    base_url: str = "",
) -> NoReturn:
    """Emit structured or Rich unresolved-model failures for extended probes and exit 1."""
    if headless:
        detail = "No model could be resolved from --model or /v1/models."
        checks: dict[str, Any] = {}
        if check_tools:
            tool_ev = {
                "event": "tool_call_probe",
                "status": "failed",
                "parsed": False,
                "arguments_intact": False,
                "detail": detail,
            }
            _emit_probe_event(tool_ev)
            checks["tools"] = {k: v for k, v in tool_ev.items() if k != "event"}
        if check_template:
            tpl_ev = {
                "event": "template_probe",
                "status": "failed",
                "passed": False,
                "diagnosis": "model_or_endpoint_failure",
                "detail": detail,
            }
            _emit_probe_event(tpl_ev)
            checks["template"] = {k: v for k, v in tpl_ev.items() if k != "event"}
        if check_cache:
            cache_ev = {
                "event": "cache_latency_probe",
                "status": "failed",
                "passed": False,
                "detail": detail,
            }
            _emit_probe_event(cache_ev)
            checks["cache"] = {k: v for k, v in cache_ev.items() if k != "event"}
        _emit_probe_summary(
            {
                "event": "probe_summary",
                "status": "failed",
                "passed": False,
                "model": None,
                "base_url": _redact_url(base_url),
                "checks": checks,
            }
        )
    else:
        for enabled, label in (
            (check_tools, "tool-call wire parsing"),
            (check_template, "chat-template fidelity"),
            (check_cache, "cache and latency behavior"),
        ):
            if enabled:
                console.print(
                    f"  [bold red]✗[/] [red]Cannot verify {label}: pass --model or ensure /v1/models lists at least one model.[/]"
                )
    sys.exit(1)


def run_probe_mode(
    args: argparse.Namespace,
    console: Console,
    endpoint: Any,
    *,
    parser: argparse.ArgumentParser | None = None,
) -> None:
    """``--probe``: check server reachability and optional tool/template/cache probes."""
    from tool_eval_bench.cli import arg_validation as _arg_validation
    from tool_eval_bench.cli import model_probe as _model_probe
    from tool_eval_bench.cli.legacy_parser import _make_parser

    display_url = _redact_url(endpoint.base_url) if args.redact_url else endpoint.base_url
    probe_full = bool(getattr(args, "probe_full", False))
    probe_quick = bool(getattr(args, "probe_quick", False))
    check_tools = bool(getattr(args, "check_tools", False)) or probe_full
    check_template = bool(getattr(args, "check_template", False)) or probe_full
    check_cache = bool(getattr(args, "check_cache", False)) or probe_full or probe_quick
    probe_target = {
        "display_url": display_url,
        "headless": args.json,
        "wire_format": endpoint.wire_format,
        "headers": endpoint.probe_headers,
    }
    if not (check_tools or check_template or check_cache):
        _model_probe._probe_server(console, endpoint.base_url, endpoint.api_key, **probe_target)
        return
    model_ids = _model_probe.probe_server_models(
        console, endpoint.base_url, endpoint.api_key, **probe_target
    )
    resolved_model = args.model or endpoint.model or (model_ids[0] if model_ids else None)
    if not isinstance(resolved_model, str) or not resolved_model:
        _fail_probe(
            console,
            headless=bool(args.json),
            check_tools=check_tools,
            check_template=check_template,
            check_cache=check_cache,
            base_url=endpoint.base_url,
        )

    extra_params = _arg_validation._build_extra_params(
        args,
        parser if parser is not None else _make_parser(),
        wire_format=endpoint.wire_format,
        backend=endpoint.backend,
        base_url=endpoint.base_url,
        model=resolved_model,
    )
    common = {
        "backend": endpoint.backend,
        "headless": bool(args.json),
        "timeout_seconds": args.timeout,
        "extra_params": extra_params or None,
        "wire_format": endpoint.wire_format,
        "headers": endpoint.probe_headers,
        "display_url": display_url,
    }
    failed = False
    summary_checks: dict[str, Any] = {}
    if check_tools or check_template:
        probes = run_functional_probes(
            console,
            endpoint.base_url,
            resolved_model,
            endpoint.api_key,
            check_tools=check_tools,
            check_template=check_template,
            tokenizer=getattr(args, "tokenizer", None),
            **common,
        )
        if check_tools and probes.tool_probe is not None:
            tp = probes.tool_probe
            tools_ok = tp.parsed and tp.arguments_intact
            failed = failed or not tools_ok
            tools_advice = (
                None
                if tools_ok
                else format_tool_parser_advice(
                    backend=endpoint.backend, parser_family=tp.parser_family
                )
            )
            tools_payload = _tool_probe_event(tp, tools_advice)
            tools_payload.pop("event", None)
            tools_payload["passed"] = tools_ok
            summary_checks["tools"] = tools_payload
        if check_template and probes.template_probe is not None:
            tpl = probes.template_probe
            failed = failed or not tpl.passed
            tpl_advice = _template_probe_advice(tpl, backend=endpoint.backend)
            tpl_payload = _template_probe_event(tpl, advice=tpl_advice)
            tpl_payload.pop("event", None)
            summary_checks["template"] = tpl_payload
    if check_cache:
        if getattr(endpoint, "wire_format", "openai") != "openai":
            detail = f"Skipped on {endpoint.wire_format} wire format (OpenAI SSE required)."
            if bool(args.json):
                _emit_probe_event(
                    {
                        "event": "cache_latency_probe",
                        "status": "skipped",
                        "passed": True,
                        "detail": detail,
                    }
                )
            else:
                console.print(f"  [dim]• Cache/latency probe skipped: {escape(detail)}[/]")
            summary_checks["cache"] = {
                "status": "skipped",
                "passed": True,
                "detail": detail,
            }
        else:
            cache_report = check_cache_and_latency(
                console,
                endpoint.base_url,
                resolved_model,
                endpoint.api_key,
                headless=bool(args.json),
                quick=probe_quick,
                full=probe_full,
                timeout_seconds=args.timeout,
                headers=endpoint.probe_headers,
                display_url=display_url,
                exit_on_failure=False,
            )
            failed = failed or not cache_report.passed
            summary_checks["cache"] = {
                "status": "ok" if cache_report.passed else "failed",
                **cache_report.to_dict(),
            }
    if bool(args.json):
        _emit_probe_summary(
            {
                "event": "probe_summary",
                "status": "failed" if failed else "ok",
                "passed": not failed,
                "model": resolved_model,
                "base_url": _redact_url(endpoint.base_url),
                "checks": summary_checks,
            }
        )
    sys.exit(1 if failed else 0)
