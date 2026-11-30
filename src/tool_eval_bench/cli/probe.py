"""Inference-server validation and warm-up helpers."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, NoReturn, TypeVar

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.adapters.factory import build_adapter
from tool_eval_bench.adapters.requests import minimal_request
from tool_eval_bench.cli.helpers import emit_headless_error
from tool_eval_bench.cli.helpers import redact_url as _redact_url
from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.errors import CONNECTION_FAILED, INVALID_RESPONSE, MODEL_NOT_AVAILABLE
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS
from tool_eval_bench.domain.wire_hygiene import format_tool_parser_advice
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


def _emit_probe_event(event: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(event) + "\n")
    sys.stderr.flush()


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
        extra_params=extra_params,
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

    warmup_params = dict(extra_params or {})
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
    show_url = display_url or base_url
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
    ok = probe.parsed and probe.arguments_intact
    advice = (
        None
        if ok
        else format_tool_parser_advice(
            backend=backend, engine_name=engine_name, parser_family=probe.parser_family
        )
    )
    if headless:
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
        _emit_probe_event(event)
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
    show_url = display_url or base_url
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
    advice = _template_probe_advice(probe, backend=backend, engine_name=engine_name)
    redact = show_url != base_url
    if headless:
        event: dict[str, Any] = {
            "event": "template_probe",
            "status": "ok" if probe.passed else "failed",
            "passed": probe.passed,
            "diagnosis": probe.diagnosis,
            "detail": redact_urls(probe.detail),
            "tokenizer_source": resolution.source,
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
        _emit_probe_event(event)
    else:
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
                f"token(s) ({escape(resolution.source)})[/]"
            )
        for check in probe.checks:
            mark = "[green]✓[/]" if check.passed else "[red]✗[/]"
            check_detail = redact_urls(check.detail) if redact else check.detail
            console.print(f"    {mark} {escape(check.name)}: [dim]{escape(check_detail)}[/]")
        if not probe.passed and advice is not None:
            console.print(f"  [yellow]  {escape(advice)}[/]")
    if exit_on_failure and not probe.passed:
        sys.exit(1)
    return probe


def _fail_probe(
    console: Console, *, headless: bool, check_tools: bool, check_template: bool
) -> NoReturn:
    """Emit structured or Rich unresolved-model failures for extended probes and exit 1."""
    if headless:
        detail = "No model could be resolved from --model or /v1/models."
        if check_tools:
            _emit_probe_event(
                {
                    "event": "tool_call_probe",
                    "status": "failed",
                    "parsed": False,
                    "arguments_intact": False,
                    "detail": detail,
                }
            )
        if check_template:
            _emit_probe_event(
                {
                    "event": "template_probe",
                    "status": "failed",
                    "passed": False,
                    "diagnosis": "model_or_endpoint_failure",
                    "detail": detail,
                }
            )
    else:
        for enabled, label in (
            (check_tools, "tool-call wire parsing"),
            (check_template, "chat-template fidelity"),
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
    """``--probe``: check server reachability and optional tool/template fidelity."""
    from tool_eval_bench.cli import arg_validation as _arg_validation
    from tool_eval_bench.cli import model_probe as _model_probe
    from tool_eval_bench.cli.legacy_parser import _make_parser

    display_url = _redact_url(endpoint.base_url) if args.redact_url else endpoint.base_url
    check_tools = bool(getattr(args, "check_tools", False))
    check_template = bool(getattr(args, "check_template", False))
    probe_target = {
        "display_url": display_url,
        "headless": args.json,
        "wire_format": endpoint.wire_format,
        "headers": endpoint.probe_headers,
    }
    if not (check_tools or check_template):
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
        )

    extra_params = _arg_validation._build_extra_params(
        args, parser if parser is not None else _make_parser()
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
    if check_tools:
        tp = check_tool_call_wire_parsing(
            console,
            endpoint.base_url,
            resolved_model,
            endpoint.api_key,
            exit_on_failure=not check_template,
            **common,
        )
        failed = failed or not (tp.parsed and tp.arguments_intact)
    if check_template:
        tpl = check_chat_template_fidelity(
            console,
            endpoint.base_url,
            resolved_model,
            endpoint.api_key,
            tokenizer=getattr(args, "tokenizer", None),
            exit_on_failure=not check_tools,
            **common,
        )
        failed = failed or not tpl.passed
    sys.exit(1 if failed else 0)
