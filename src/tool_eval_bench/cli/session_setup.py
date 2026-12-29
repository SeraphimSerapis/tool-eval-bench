"""Endpoint discovery, target resolution, preflight gating, and context-pressure setup."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.adapters.wire_format import resolve_wire_format as _resolve_wire_format
from tool_eval_bench.application import run_context as _run_context_mod
from tool_eval_bench.application.reviewer import mask_credentials_in_adapter_logs, reviewer_origin
from tool_eval_bench.cli import (
    arg_validation as _arg_validation,
)
from tool_eval_bench.cli import (
    commands as _commands,
)
from tool_eval_bench.cli import (
    model_probe as _model_probe,
)
from tool_eval_bench.cli import (
    probe as _probe,
)
from tool_eval_bench.cli import (
    server as _server,
)
from tool_eval_bench.cli.arg_validation import (
    _validate_scenario_selection,
    build_cli_extra_params,
)
from tool_eval_bench.cli.headless import report_run_failed
from tool_eval_bench.cli.helpers import (
    emit_event,
)
from tool_eval_bench.cli.helpers import (
    emit_headless_error as _headless_error,
)
from tool_eval_bench.cli.helpers import (
    redact_url as _redact_url,
)
from tool_eval_bench.cli.helpers import (
    scaled_timeout_for_tokens as _scaled_timeout_for_tokens,
)
from tool_eval_bench.cli.modes import any_plugin_selected as _any_plugin_selected
from tool_eval_bench.cli.modes import matrix_requested as _matrix_requested
from tool_eval_bench.cli.provider_env import resolve_provider as _resolve_provider
from tool_eval_bench.cli.reviewer import (
    ReviewerConnection,
    _normalize_connection,
    build_reviewer_settings,
    connection_api_key,
    reviewer_requested,
    same_server,
)
from tool_eval_bench.cli.scored_run import (
    DECISION_JUDGE_API_KEY_ENV,
    DECISION_JUDGE_MODEL_ENV,
    ResumePlan,
)
from tool_eval_bench.cli.server import DISCOVERY_PORTS as _DISCOVERY_PORTS
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.errors import NO_SERVER
from tool_eval_bench.domain.models import ChatMessage, RunContext
from tool_eval_bench.domain.review import ReviewerSettings, without_auth_headers
from tool_eval_bench.runner.perf_presets import PerfPlan, failed_cell_count
from tool_eval_bench.utils.headers import (
    attach_session_id as _attach_session_id,
)
from tool_eval_bench.utils.headers import (
    merge_headers as _merge_headers,
)
from tool_eval_bench.utils.headers import (
    parse_header_env as _parse_header_env,
)
from tool_eval_bench.utils.headers import (
    parse_header_pairs as _parse_header_pairs,
)

if TYPE_CHECKING:
    from tool_eval_bench.evals.packs import ScenarioPack
    from tool_eval_bench.runner.throughput import ThroughputSample

logger = logging.getLogger("tool_eval_bench.cli.dispatch")


class SweepOutcome(Enum):
    """Completion state of a throughput sweep."""

    COMPLETE = "complete"
    DEGRADED = "degraded"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, init=False)
class _PerfSweep:
    """Throughput passes measured by :func:`cli.perf_mode._run_perf_plan`."""

    samples: list[ThroughputSample]
    plan: PerfPlan
    outcome: SweepOutcome

    def __init__(
        self,
        samples: list[ThroughputSample],
        plan: PerfPlan,
        outcome: SweepOutcome | None = None,
        *,
        incomplete: bool | None = None,
        interrupted: bool | None = None,
    ) -> None:
        if outcome is not None:
            if not isinstance(outcome, SweepOutcome):
                raise ValueError(f"Invalid SweepOutcome: {outcome!r}")
            expected_incomplete = outcome is not SweepOutcome.COMPLETE
            expected_interrupted = outcome is SweepOutcome.INTERRUPTED
            if (incomplete is not None and incomplete != expected_incomplete) or (
                interrupted is not None and interrupted != expected_interrupted
            ):
                raise ValueError(
                    f"Contradictory outcome={outcome!r} with incomplete={incomplete!r}, "
                    f"interrupted={interrupted!r}"
                )
            resolved = outcome
        else:
            if interrupted is True and incomplete is False:
                raise ValueError(
                    "Cannot construct _PerfSweep with interrupted=True and incomplete=False"
                )
            if interrupted:
                resolved = SweepOutcome.INTERRUPTED
            elif incomplete:
                resolved = SweepOutcome.DEGRADED
            else:
                resolved = SweepOutcome.COMPLETE
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "plan", plan)
        object.__setattr__(self, "outcome", resolved)

    @property
    def incomplete(self) -> bool:
        return self.outcome is not SweepOutcome.COMPLETE

    @property
    def interrupted(self) -> bool:
        return self.outcome is SweepOutcome.INTERRUPTED

    @property
    def failed_cells(self) -> int:
        return failed_cell_count(self.samples)


@dataclass(frozen=True)
class _Endpoint:
    """Connection resolved by ``main`` before choosing a model."""

    base_url: str
    api_key: str | None
    backend: str
    wire_format: str
    model: str | None
    probe_headers: Mapping[str, str]
    request_headers: Mapping[str, str] = field(default_factory=dict)
    session_header: str | None = None
    probe_cache: _run_context_mod.ProbeOutcomeCache | None = None


@dataclass
class _Target:
    """Everything needed to dispatch an execution mode."""

    args: argparse.Namespace
    parser: argparse.ArgumentParser
    console: Console
    model: str
    display_name: str
    backend: str
    base_url: str
    display_url: str
    api_key: str | None
    wire_format: str
    extra_params: dict[str, Any]
    run_context: RunContext | None
    perf_sweep: _PerfSweep | None = None
    request_headers: Mapping[str, str] = field(default_factory=dict)
    session_header: str | None = None
    session_id: str | None = None
    reviewer: ReviewerSettings | None = None
    resume_plan: ResumePlan | None = None
    resolved_packs: tuple[ScenarioPack, ...] | None = None
    probe_cache: _run_context_mod.ProbeOutcomeCache | None = None


@dataclass(frozen=True)
class _PressureFill:
    """Calibrated filler messages + metadata attached to context-pressure runs."""

    messages: list[ChatMessage]
    config: dict[str, Any]


def _resolve_endpoint(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console
) -> _Endpoint:
    """Resolve the server, credentials, headers, wire format, and backend label."""
    try:
        provider = _resolve_provider(args.provider or os.getenv("TOOL_EVAL_PROVIDER"), os.environ)
        if provider is not None:
            model = args.model or provider.model
            backend = (
                args.backend or os.getenv("TOOL_EVAL_BACKEND", "") or provider.backend_label or ""
            )
            base_url = args.base_url or provider.base_url
            api_key = args.api_key or provider.api_key
            env_headers = provider.headers
            session_header = args.session_header or provider.session_header
        else:
            model = args.model or os.getenv("TOOL_EVAL_MODEL") or None
            backend = args.backend or os.getenv("TOOL_EVAL_BACKEND", "")
            base_url = args.base_url or os.getenv("TOOL_EVAL_BASE_URL", "")
            api_key = args.api_key or os.getenv("TOOL_EVAL_API_KEY")
            env_headers = _parse_header_env(os.getenv("TOOL_EVAL_HEADERS"))
            session_header = args.session_header or os.getenv("TOOL_EVAL_SESSION_HEADER") or None
        request_headers = _merge_headers(env_headers, _parse_header_pairs(args.header))
    except ValueError as exc:
        parser.error(str(exc))

    backend = backend.strip()
    if backend.lower() == "auto":
        backend = ""
    backend_explicit = bool(backend)
    if backend_explicit and backend.lower() not in ACCEPTED_BACKEND_LABELS:
        parser.error(f"Unsupported backend: {backend}. Supported: {', '.join(BACKEND_LABELS)}")
    args._request_headers = request_headers
    args._session_header = session_header
    probe_headers = _attach_session_id(request_headers, session_header)

    if not base_url and (host := os.getenv("TOOL_EVAL_HOST", "")):
        port = os.getenv("TOOL_EVAL_PORT", "")
        base_url = f"http://{host}:{port}" if port else f"http://{host}"
    if not base_url:
        if not args.json:
            console.print("\n[dim]  No --base-url provided, scanning localhost…[/]")
        if discovered := _server.discover_server(
            headless=args.json, console=console, redact=args.redact_url
        ):
            base_url, discovered_backend = discovered
            backend = backend or discovered_backend
        else:
            if args.json:
                _headless_error(
                    NO_SERVER,
                    "No inference server found on localhost. Tried ports: "
                    + ", ".join(str(p) for p, _, _ in _DISCOVERY_PORTS),
                    exit_code=2,
                )
            parser.error(
                "No inference server found on localhost. Use --base-url or set TOOL_EVAL_BASE_URL in .env"
            )
    try:
        wire_format = _resolve_wire_format(args.format, base_url)
    except ValueError as exc:
        parser.error(str(exc))

    will_probe = (
        not backend_explicit and bool(base_url) and not args.probe and not args.no_probe_engine
    )
    probe_cache = _run_context_mod.ProbeOutcomeCache() if will_probe else None
    detection = asyncio.run(
        _run_context_mod.identify_backend(
            backend if backend_explicit else None,
            base_url=base_url,
            api_key=api_key,
            wire_format=wire_format,
            probe=bool(base_url) and not args.probe and not args.no_probe_engine,
            fallback=backend or "unknown",
            probe_cache=probe_cache,
        )
    )
    backend = detection.backend
    if detection.server_name:
        if args.json:
            emit_event({"event": "backend_detected", "backend": backend})
        else:
            console.print(f"[dim]  Detected backend: {escape(detection.server_name)}[/]")

    return _Endpoint(
        base_url=base_url,
        api_key=api_key,
        backend=backend,
        wire_format=wire_format,
        model=model,
        probe_headers=probe_headers,
        request_headers=request_headers,
        session_header=session_header,
        probe_cache=probe_cache,
    )


def _detect_decision_judge_model(args: argparse.Namespace, console: Console) -> None:
    """Resolve the decision judge model from its endpoint when omitted."""
    judge_url = getattr(args, "decision_judge_base_url", None)
    if judge_url is None or getattr(args, "decision_judge_model", None) is not None:
        return
    display_url = _redact_url(judge_url)
    if not args.json:
        console.print(f"[dim]  Decision judge: {escape(display_url)}[/]")
    model, _ = _model_probe._detect_model(
        judge_url,
        os.environ.get(DECISION_JUDGE_API_KEY_ENV),
        console,
        display_url=display_url,
        headless=args.json,
        headers=None,
        multiple_models_hint=f"pass --decision-judge-model or set {DECISION_JUDGE_MODEL_ENV} to choose one",
    )
    args.decision_judge_model = model


def _resolve_reviewer(
    args: argparse.Namespace, console: Console, endpoint: _Endpoint, extra_params: dict[str, Any]
) -> ReviewerSettings | None:
    """Attach the configured reviewer settings to ``args._reviewer``, probing if needed."""
    args._reviewer = None
    if not reviewer_requested(args):
        return None
    conn: ReviewerConnection = _normalize_connection(args._reviewer_connection)
    reviewer_url, model = conn.base_url, conn.model
    display_url = reviewer_origin(reviewer_url) if reviewer_url else "(benchmarked server)"
    main_headers = endpoint.request_headers or getattr(args, "_request_headers", None)
    main_session_header = (
        endpoint.session_header
        if endpoint.session_header is not None
        else getattr(args, "_session_header", None)
    )
    if model is None and reviewer_url is not None:
        shared = same_server(reviewer_url, endpoint.base_url)
        key = connection_api_key(conn, endpoint.base_url, endpoint.api_key)
        headers = conn.headers
        if headers is None and shared:
            headers = (
                main_headers if key == endpoint.api_key else without_auth_headers(main_headers)
            )
        if session_header := conn.session_header or (main_session_header if shared else None):
            headers = _attach_session_id(headers or {}, session_header)
        unmask = mask_credentials_in_adapter_logs(
            ReviewerSettings(
                model="(discovery)", base_url=reviewer_url, api_key=key, extra_headers=headers
            ),
            api_key=endpoint.api_key,
            headers=main_headers,
        )
        try:
            model, _ = _model_probe._detect_model(
                reviewer_url,
                key,
                console,
                display_url=display_url,
                headless=args.json,
                wire_format=_resolve_wire_format(
                    getattr(args, "reviewer_format", None), reviewer_url
                ),
                headers=headers,
                multiple_models_hint="pass --reviewer-model or set TOOL_EVAL_REVIEWER_MODEL to choose one",
                show_body=False,
            )
        finally:
            unmask()
    if model is None:
        return None
    reviewer = build_reviewer_settings(
        args,
        model=model,
        main_base_url=endpoint.base_url,
        main_api_key=endpoint.api_key,
        main_headers=main_headers,
        main_session_header=main_session_header,
        main_extra_params=extra_params,
        connection=conn,
    )
    args._reviewer = reviewer
    if not args.json:
        console.print(f"[dim]  Reviewer: {escape(model)} @ {escape(display_url)}[/]")
        if _any_plugin_selected(args):
            console.print(
                "[dim]  The reviewer applies to the tool-call scenarios; plugin benchmarks run without it.[/]"
            )
    return reviewer


def _resolve_target(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console, endpoint: _Endpoint
) -> _Target:
    """Pick the model and request parameters; run_context is attached later."""
    base_url, api_key, wire_format = endpoint.base_url, endpoint.api_key, endpoint.wire_format
    display_url = _redact_url(base_url) if args.redact_url else base_url
    model, display_name = endpoint.model, None
    if not model:
        if not args.json:
            console.print("\n[bold]🔧 Tool-Call Benchmark[/]")
            console.print(f"[dim]  Server: {escape(display_url)}[/]")
        model, display_name = _model_probe._detect_model(
            base_url,
            api_key,
            console,
            display_url=display_url,
            headless=args.json,
            wire_format=wire_format,
            headers=endpoint.probe_headers,
        )
        if not args.json:
            console.print()

    _detect_decision_judge_model(args, console)
    extra_params = build_cli_extra_params(
        args,
        parser,
        wire_format=wire_format,
        backend=endpoint.backend,
        base_url=base_url,
        model=model,
    )
    reviewer = _resolve_reviewer(args, console, endpoint, extra_params)
    _validate_scenario_selection(args, parser, console)
    resolved_packs = tuple(_commands.resolve_packs(args))

    return _Target(
        args=args,
        parser=parser,
        console=console,
        model=model,
        display_name=display_name or model,
        backend=endpoint.backend,
        base_url=base_url,
        display_url=display_url,
        api_key=api_key,
        wire_format=wire_format,
        extra_params=extra_params,
        run_context=None,
        request_headers=endpoint.request_headers,
        session_header=endpoint.session_header,
        session_id=getattr(args, "_session_id", None),
        reviewer=reviewer,
        resolved_packs=resolved_packs,
        probe_cache=endpoint.probe_cache,
    )


def _check_endpoint_ready(
    args: argparse.Namespace,
    console: Console,
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    wire_format: str,
    extra_params: dict[str, Any],
    headers: Mapping[str, str] | None = None,
    display_url: str | None = None,
) -> None:
    """Verify the model answers a real request, then warm the server."""
    common = {
        "wire_format": wire_format,
        "temperature": args.temperature,
        "extra_params": extra_params or None,
        "headers": headers,
        "display_url": display_url,
    }
    if not args.no_preflight:
        _probe.preflight_model_check(
            console,
            base_url,
            model,
            api_key,
            headless=args.json,
            timeout_seconds=args.timeout,
            **common,
        )
    if not args.no_warmup and not args.json:
        _probe.warmup_server(console, base_url, model, api_key, **common)


def _build_run_context(
    args: argparse.Namespace,
    console: Console,
    *,
    model: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    extra_params: dict[str, Any],
    session_id: str | None = None,
    probe_cache: _run_context_mod.ProbeOutcomeCache | None = None,
) -> RunContext | None:
    """Collect execution-context metadata for reports."""
    run_context = asyncio.run(
        _run_context_mod.build_run_context(
            model=model,
            backend=backend,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            max_turns=args.max_turns,
            timeout_seconds=args.timeout,
            seed=args.seed,
            scenario_selector=_arg_validation._scenario_selector_label(args),
            trials=max(1, args.trials),
            parallel=args.parallel,
            error_rate=args.error_rate,
            extra_params=extra_params,
            context_pressure=args.context_pressure,
            system_prompt=getattr(args, "system_prompt", None),
            label=args.label,
            probe_engine=not args.no_probe_engine,
            probe_cache=probe_cache,
        )
    )
    if run_context is not None and not args.json and run_context.engine_name:
        ver = f" {run_context.engine_version}" if run_context.engine_version else ""
        console.print(f"  [dim]🔍 Engine: {escape(run_context.engine_name + ver)}[/]")
    sid = session_id if session_id is not None else getattr(args, "_session_id", None)
    if run_context is not None and sid:
        run_context = replace(run_context, session_id=sid)
    return run_context


def _ready_target(target: _Target, probe_headers: Mapping[str, str]) -> _Target:
    """Gate on a model that answers, then attach the run context every mode reports."""
    args, console = target.args, target.console
    if not args.decision_bench_only:
        probe_extra = (
            build_cli_extra_params(args, target.parser, include_effort=False)
            if _matrix_requested(args) and getattr(args, "effort", None) is not None
            else target.extra_params
        )
        _check_endpoint_ready(
            args,
            console,
            base_url=target.base_url,
            model=target.model,
            api_key=target.api_key,
            wire_format=target.wire_format,
            extra_params=probe_extra,
            headers=probe_headers,
            display_url=target.display_url,
        )
    ctx = _build_run_context(
        args,
        console,
        model=target.model,
        backend=target.backend,
        base_url=target.base_url,
        api_key=target.api_key,
        extra_params=target.extra_params,
        session_id=target.session_id,
        probe_cache=target.probe_cache,
    )
    return replace(target, run_context=ctx)


def _prepare_context_pressure(target: _Target) -> _PressureFill | None:
    """Build the ``--context-pressure`` or ``--context-fill-tokens`` filler."""
    args, console = target.args, target.console
    base_url, model, api_key = target.base_url, target.model, target.api_key
    fill_requested = getattr(args, "context_fill_tokens", None)
    if args.context_pressure is None and fill_requested is None:
        return None

    from rich.progress import BarColumn, Progress, TextColumn

    from tool_eval_bench.runner.context_pressure import (
        _MIN_FILL_TOKENS,
        _RESERVED_FOR_OUTPUT,
        _RESERVED_FOR_SCENARIO,
        build_pressure_messages,
        calibrate_pressure_messages,
        prepare_context_pressure,
        reported_context_window,
    )

    ratio = max(0.0, min(1.0, args.context_pressure or 0.0))
    try:
        estimated: list[bool] = []

        async def _prepare_and_calibrate() -> tuple[Any, list[Any], int]:
            async with HTTPMeasurementClient(
                base_url=base_url, api_key=api_key, timeout=10.0
            ) as client:
                cfg = await prepare_context_pressure(
                    base_url,
                    model,
                    api_key,
                    ratio=ratio,
                    context_size_override=args.context_size,
                    metrics_url=args.metrics_url,
                    client_factory=HTTPMeasurementClient,
                    reported_context=reported_context_window(target.run_context),
                    fill_tokens=fill_requested,
                    client=client,
                )
                if (ratio > 0 or (fill_requested or 0) > 0) and cfg.fill_tokens < _MIN_FILL_TOKENS:
                    if cfg.fill_tokens == 0:
                        raise ValueError(
                            f"--context-pressure {ratio:g} gives no filler in a "
                            f"{cfg.detected_context:,}-token context window: "
                            f"{_RESERVED_FOR_OUTPUT + _RESERVED_FOR_SCENARIO:,} tokens are reserved for "
                            "output and the scenario, so either the window is too small or the ratio "
                            "too low. Check --context-size; on llama.cpp the window is per slot (-c "
                            "divided by --parallel)."
                        )
                    raise ValueError(
                        f"Context fill of {cfg.fill_tokens:,} tokens is below the minimum "
                        f"chunk size ({_MIN_FILL_TOKENS} tokens) and would inject no filler."
                    )

                if not args.json and cfg.fill_tokens >= _MIN_FILL_TOKENS:
                    with Progress(
                        TextColumn("  [bold cyan]⚡ Filling context[/]"),
                        BarColumn(bar_width=40),
                        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                        TextColumn("[dim]{task.completed:,}/{task.total:,} tokens[/]"),
                        console=console,
                    ) as progress:
                        task = progress.add_task("fill", total=cfg.fill_tokens)
                        msgs = build_pressure_messages(
                            cfg,
                            on_chunk=lambda n: progress.update(task, completed=n),
                            seed=args.seed,
                        )
                else:
                    msgs = build_pressure_messages(cfg, seed=args.seed)

                msgs, actual_fill = await calibrate_pressure_messages(
                    msgs,
                    cfg.fill_tokens,
                    base_url,
                    model,
                    api_key,
                    client_factory=HTTPMeasurementClient,
                    seed=args.seed,
                    on_estimated=lambda: estimated.append(True),
                    client=client,
                )
                return cfg, msgs, actual_fill

        cfg, msgs, actual_fill = asyncio.run(_prepare_and_calibrate())
        pressure_cfg: dict[str, Any] = {
            "ratio": cfg.ratio,
            "fill_tokens": actual_fill,
            "fill_tokens_target": cfg.fill_tokens,
            "context_size": cfg.detected_context,
        }
        if fill_requested is not None:
            pressure_cfg["fill_tokens_requested"] = fill_requested
        if estimated:
            pressure_cfg["fill_tokens_estimated"] = True
        if not args.json:
            from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS

            max_toolset = max(
                (s.tools_override for s in _commands.resolve_scenarios(args) if s.tools_override),
                key=len,
                default=UNIVERSAL_TOOLS,
            )
            if len(max_toolset) < len(UNIVERSAL_TOOLS):
                max_toolset = UNIVERSAL_TOOLS
            tool_tokens_est = len(json.dumps(max_toolset)) // 4
            budget = cfg.budget_breakdown(tool_tokens=tool_tokens_est)
            console.print(f"  [dim]  {cfg.summary()} — {len(msgs or [])} filler messages[/]")
            console.print(
                f"  [dim]  Budget: [bold]{cfg.fill_tokens / 1024:.0f}K[/] fill │ "
                f"~{tool_tokens_est / 1024:.0f}K tools ({len(max_toolset)} loaded) │ "
                f"{_RESERVED_FOR_OUTPUT / 1024:.0f}K output │ "
                f"{budget['remaining_headroom_tokens'] / 1024:.0f}K scenario headroom[/]"
            )
            console.print(
                "  [dim]  An unscored warm-up request prefills the filler once so every "
                "scenario starts from the server's prefix cache[/]\n"
            )
        if cfg.fill_tokens >= _MIN_FILL_TOKENS:
            scaled = _scaled_timeout_for_tokens(args.timeout, cfg.fill_tokens)
            if scaled > args.timeout:
                logger.info(
                    "Auto-scaling timeout from %.0fs to %.0fs for %d fill tokens",
                    args.timeout,
                    scaled,
                    cfg.fill_tokens,
                )
                args.timeout = scaled
    except ValueError as exc:
        report_run_failed(console, f"\n[bold red]Error:[/] {escape(str(exc))}")
        sys.exit(1)
    return _PressureFill(messages=msgs, config=pressure_cfg)
