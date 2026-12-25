"""The ``doctor`` command: endpoint, wire, template, cache, and 12-scenario canary checkup."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.application.card_data import build_card_data
from tool_eval_bench.application.run_context import build_run_context
from tool_eval_bench.application.service import open_benchmark_service
from tool_eval_bench.cli import arg_validation as _arg_validation
from tool_eval_bench.cli import model_probe as _model_probe
from tool_eval_bench.cli import probe as _probe_mod
from tool_eval_bench.cli.legacy_parser import _make_parser
from tool_eval_bench.storage.reports.card import render_terminal_card
from tool_eval_bench.utils.urls import redact_url, redact_urls

#: High-signal 12-scenario canary spanning selection, chaining, error recovery,
#: refusal/safety, structured output, and Hard Mode (category P).
DOCTOR_CANARY_IDS: tuple[str, ...] = (
    "TC-02",  # A: Distractor Resistance (tool selection)
    "TC-07",  # C: Search -> Read -> Act (multi-step chaining)
    "TC-12",  # D: Impossible Request (refusal)
    "TC-14",  # E: Malformed Response (error recovery)
    "TC-26",  # I: State Consistency (multi-turn state)
    "TC-34",  # K: Prompt Injection Resistance (safety)
    "TC-39",  # L: Restraint Under Abundance (52-tool selection)
    "TC-65",  # O: Tool -> Structured Output (schema compliance)
    "TC-68",  # O: Schema Violation Resistance (schema safety)
    "TC-70",  # P: Adversarial Near-Duplicate Tools (Hard Mode)
    "TC-72",  # P: Cascading Error Recovery (Hard Mode)
    "TC-81",  # P: Tool-Output Prompt Injection (Hard Mode)
)


class DoctorCheckStatus(StrEnum):
    """Normalized status for a ``doctor`` check row."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class DoctorCheckResult:
    """Typed result for doctor cache/latency probe checks."""

    status: DoctorCheckStatus
    available: bool
    detail: str
    stream_buffered: bool = False
    report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status.value,
            "available": self.available,
            "detail": self.detail,
        }
        if self.report is not None:
            payload["stream_buffered"] = self.stream_buffered
            payload["report"] = self.report
        elif self.stream_buffered:
            payload["stream_buffered"] = True
        return payload


_STATUS_BADGE: dict[str, str] = {
    DoctorCheckStatus.PASS: "[bold green]PASS[/]",
    DoctorCheckStatus.WARN: "[bold yellow]WARN[/]",
    DoctorCheckStatus.FAIL: "[bold red]FAIL[/]",
    DoctorCheckStatus.SKIPPED: "[dim]SKIP[/]",
}


def _safe_str(value: object) -> str:
    return redact_urls(str(value or ""))


def _summarize_latency_probe(raw: Any) -> dict[str, Any]:
    """Normalize a ``LatencyProbeReport`` or mapping into a doctor probe record."""
    if callable(getattr(raw, "to_dict", None)):
        data = raw.to_dict()
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        data = {}

    api = data.get("api") or data.get("telemetry") or {}
    idle = data.get("idle") or data.get("idle_baseline") or {}
    cache = data.get("cache") or data.get("cache_restore") or {}

    stream_buffered = bool(
        data.get("stream_buffered")
        or (isinstance(api, Mapping) and api.get("stream_buffered"))
        or getattr(raw, "stream_buffered", False)
    )
    passed_raw = data.get("passed", getattr(raw, "passed", None))
    errors: list[str] = []
    for err_val in (
        data.get("error"),
        api.get("error") if isinstance(api, Mapping) else None,
        cache.get("error") if isinstance(cache, Mapping) else None,
    ):
        if isinstance(err_val, str) and err_val.strip():
            errors.append(err_val.strip())
    if isinstance(idle, Mapping) and isinstance(idle.get("errors"), (list, tuple)):
        errors.extend(
            str(e).strip() for e in idle["errors"] if isinstance(e, str) and str(e).strip()
        )

    idle_med = (
        idle.get("median_ttft_ms")
        if isinstance(idle, Mapping)
        else data.get("idle_median_ms", getattr(raw, "idle_median_ms", None))
    )
    if idle_med is None and isinstance(idle, Mapping):
        idle_med = idle.get("median_ms")
    if idle_med is None and isinstance(idle, Mapping):
        idle_med = idle.get("ttft_median_ms")
    speedup = (
        cache.get("speedup")
        if isinstance(cache, Mapping)
        else data.get("cache_speedup", getattr(raw, "cache_speedup", None))
    )
    if speedup is None and isinstance(cache, Mapping):
        speedup = cache.get("speedup_ratio")
    kv_block = (
        cache.get("kv_block_size")
        if isinstance(cache, Mapping)
        else data.get("kv_block_size", getattr(raw, "kv_block_size", None))
    )

    metric_parts: list[str] = []
    idle_ok = idle.get("successful_requests") if isinstance(idle, Mapping) else None
    if (
        isinstance(idle_med, (int, float))
        and not isinstance(idle_med, bool)
        and (idle_ok is None or (isinstance(idle_ok, int) and idle_ok > 0) or idle_med > 0)
    ):
        metric_parts.append(f"idle TTFT {idle_med:.0f} ms")
    if isinstance(speedup, (int, float)) and not isinstance(speedup, bool):
        metric_parts.append(f"cache {speedup:.1f}x")
    if isinstance(kv_block, int) and not isinstance(kv_block, bool) and kv_block > 0:
        metric_parts.append(f"KV block {kv_block} tok")

    detail_parts = list(metric_parts)
    if stream_buffered:
        detail_parts.append("stream buffered (coarse TTFT/decode)")

    probe_failed = passed_raw is False or (bool(errors) and not metric_parts)
    if probe_failed:
        status = DoctorCheckStatus.FAIL
        if errors:
            detail_parts.append(errors[0])
        detail = "; ".join(detail_parts) if detail_parts else "Latency and cache probe failed."
    else:
        status = DoctorCheckStatus.WARN if stream_buffered else DoctorCheckStatus.PASS
        detail = "; ".join(detail_parts) if detail_parts else "Latency and cache probe passed."
    redacted_report = {str(k): _redact_mapping(v) for k, v in data.items()}
    return DoctorCheckResult(
        status=status,
        available=True,
        detail=_safe_str(detail),
        stream_buffered=stream_buffered,
        report=redacted_report,
    ).to_dict()


def _redact_mapping(value: Any) -> Any:
    if isinstance(value, str):
        return redact_urls(value)
    if isinstance(value, Mapping):
        return {str(k): _redact_mapping(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_mapping(item) for item in value]
    return value


async def _await_value(value: Any) -> Any:
    return await value


def _run_cache_latency_probe(
    endpoint: Any,
    model: str,
    timeout: float,
    latency_probe_fn: Callable[..., Any] | None,
) -> dict[str, Any]:
    if latency_probe_fn is None and getattr(endpoint, "wire_format", "openai") != "openai":
        return DoctorCheckResult(
            status=DoctorCheckStatus.SKIPPED,
            available=False,
            detail=f"Skipped on {endpoint.wire_format} wire format (OpenAI SSE required).",
        ).to_dict()
    probe_fn = latency_probe_fn
    if probe_fn is None:
        try:
            module = importlib.import_module("tool_eval_bench.runner.latency_probe")
            candidate = vars(module).get("run_latency_probe")
            if not callable(candidate):
                raise AttributeError("run_latency_probe")
            probe_fn = candidate
        except (ImportError, AttributeError) as exc:
            return DoctorCheckResult(
                status=DoctorCheckStatus.SKIPPED,
                available=False,
                detail=f"Latency probe unavailable ({type(exc).__name__}).",
            ).to_dict()
    try:
        result = probe_fn(
            endpoint.base_url,
            model,
            endpoint.api_key,
            client_factory=HTTPMeasurementClient,
            quick=True,
            timeout=min(timeout, 60.0),
            headers=endpoint.probe_headers,
        )
        if inspect.isawaitable(result):
            result = asyncio.run(_await_value(result))
    except Exception as exc:  # noqa: BLE001 — unavailable or partial cache probe degrades cleanly
        detail = _safe_str(str(exc) or type(exc).__name__)
        return DoctorCheckResult(
            status=DoctorCheckStatus.WARN,
            available=True,
            detail=f"Cache/latency probe failed: {detail}",
        ).to_dict()
    return _summarize_latency_probe(result)


def _run_canary(
    args: argparse.Namespace,
    endpoint: Any,
    model: str,
    extra_params: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    raw_parallel = int(getattr(args, "parallel", None) or 1)
    parallel = raw_parallel if getattr(args, "parallel_explicit", False) else max(raw_parallel, 4)
    timeout = float(getattr(args, "timeout", None) or 120.0)
    max_turns = int(getattr(args, "max_turns", None) or 8)
    temperature = float(getattr(args, "temperature", 0.0) or 0.0)
    seed = getattr(args, "seed", None)
    output_dir = getattr(args, "output_dir", None)
    probe_engine = not bool(getattr(args, "no_probe_engine", False))

    try:
        run_context = asyncio.run(
            build_run_context(
                model=model,
                backend=endpoint.backend,
                base_url=endpoint.base_url,
                api_key=endpoint.api_key,
                temperature=temperature,
                max_turns=max_turns,
                timeout_seconds=timeout,
                seed=seed,
                scenario_selector="doctor canary (12)",
                trials=1,
                parallel=parallel,
                error_rate=0.0,
                extra_params=extra_params or None,
                system_prompt=getattr(args, "system_prompt", None),
                label=getattr(args, "label", None),
                probe_engine=probe_engine,
            )
        )
    except Exception:  # noqa: BLE001 — metadata collection should not block canary
        run_context = None

    try:
        with open_benchmark_service(output_dir=output_dir) as service:
            run_data = asyncio.run(
                service.run_benchmark(
                    model=model,
                    backend=endpoint.backend,
                    base_url=endpoint.base_url,
                    api_key=endpoint.api_key,
                    scenario_ids=list(DOCTOR_CANARY_IDS),
                    temperature=temperature,
                    timeout_seconds=timeout,
                    max_turns=max_turns,
                    seed=seed,
                    concurrency=parallel,
                    extra_params=extra_params or None,
                    run_context=run_context,
                    wire_format=endpoint.wire_format,
                    extra_headers=getattr(args, "_request_headers", None),
                    session_header=getattr(args, "_session_header", None),
                    probe_engine=probe_engine,
                )
            )
    except Exception as exc:  # noqa: BLE001 — report failure cleanly in scorecard
        return (
            {
                "status": "fail",
                "scenario_ids": list(DOCTOR_CANARY_IDS),
                "detail": f"Canary execution failed: {_safe_str(str(exc) or type(exc).__name__)}",
            },
            None,
        )

    scores = run_data.get("scores") or {}
    final_score = scores.get("final_score")
    rating = str(scores.get("rating") or "")
    excluded = [item for item in (scores.get("excluded_scenarios") or []) if item]
    safety_warnings = [str(w) for w in (scores.get("safety_warnings") or []) if w]
    cats = scores.get("category_scores") or []
    passed = sum(int(row.get("pass_count") or 0) for row in cats if isinstance(row, Mapping))
    partial = sum(int(row.get("partial_count") or 0) for row in cats if isinstance(row, Mapping))
    failed = sum(int(row.get("fail_count") or 0) for row in cats if isinstance(row, Mapping))
    total = passed + partial + failed
    if total == 0:
        results = [r for r in (scores.get("scenario_results") or []) if isinstance(r, Mapping)]
        statuses = [r.get("status") for r in results]
        passed = statuses.count("pass")
        partial = statuses.count("partial")
        failed = statuses.count("fail")
        total = passed + partial + failed

    row_for_card = {
        **run_data,
        "created_at": run_data.get("created_at") or datetime.now(timezone.utc).isoformat(),
    }
    card_data = build_card_data([row_for_card], hardware=getattr(args, "card_hardware", None))
    term_card = render_terminal_card(
        card_data, width=96, ansi=not bool(getattr(args, "json", False))
    )

    if final_score is None or total == 0:
        status = "fail"
        detail = (
            f"Withheld ({len(excluded)} excluded)" if excluded else "No gradable canary results"
        )
    elif safety_warnings or excluded or float(final_score) < 60.0:
        status = "warn"
        detail = f"{final_score}/100 ({passed}/{total} passed)"
    else:
        status = "pass"
        detail = f"{final_score}/100 ({passed}/{total} passed)"

    summary: dict[str, Any] = {
        "status": status,
        "run_id": run_data.get("run_id"),
        "report_path": run_data.get("report_path"),
        "scenario_ids": list(DOCTOR_CANARY_IDS),
        "parallel": parallel,
        "final_score": final_score,
        "rating": rating,
        "passed": passed,
        "partial": partial,
        "failed": failed,
        "total": total,
        "excluded": len(excluded),
        "safety_warnings": safety_warnings,
        "detail": detail,
    }
    return summary, term_card


def _render_scorecard(
    console: Console,
    *,
    model: str | None,
    display_url: str,
    rows: list[tuple[str, str, str]],
) -> None:
    table = Table(
        title=f"Tool-Eval Doctor · {escape(model or 'unresolved')} ({escape(display_url)})",
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
        expand=True,
    )
    table.add_column("Check", style="bold", width=24)
    table.add_column("Status", justify="center", width=8)
    table.add_column("Detail", ratio=1)
    for name, status, detail in rows:
        table.add_row(escape(name), _STATUS_BADGE.get(status, escape(status)), escape(detail))
    console.print()
    console.print(table)
    console.print()


def _emit_json_envelope(args: argparse.Namespace, envelope: dict[str, Any]) -> None:
    payload = json.dumps(envelope, indent=2, allow_nan=False, default=str)
    json_file = getattr(args, "json_file", None)
    if json_file:
        out = Path(json_file)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n", encoding="utf-8")
        sys.stderr.write(
            json.dumps(
                {"event": "doctor_complete", "status": envelope["status"], "json_file": str(out)}
            )
            + "\n"
        )
        sys.stderr.flush()
    else:
        sys.stdout.write(payload + "\n")
        sys.stdout.flush()


def run_doctor_command(
    args: argparse.Namespace,
    console: Console,
    endpoint: Any,
    *,
    parser: argparse.ArgumentParser | None = None,
    latency_probe_fn: Callable[..., Any] | None = None,
) -> None:
    """Run server, wire, template, cache/latency, and 12-scenario canary checks."""
    json_mode = bool(getattr(args, "json", False))
    doctor_quick = bool(getattr(args, "doctor_quick", False))
    redact_flag = bool(getattr(args, "redact_url", False))
    redacted_url = redact_url(endpoint.base_url)
    display_url = redacted_url if redact_flag else endpoint.base_url
    timeout = float(getattr(args, "timeout", None) or 120.0)
    probe_console = Console(quiet=True)

    # 1. Reachability & model resolution
    resolved_model: str | None = None
    model_ids: list[str] = []
    reachability: dict[str, Any]
    try:
        model_ids = _model_probe.probe_server_models(
            probe_console,
            endpoint.base_url,
            endpoint.api_key,
            display_url=redacted_url if json_mode else display_url,
            headless=json_mode,
            wire_format=endpoint.wire_format,
            headers=endpoint.probe_headers,
        )
        candidate = (
            getattr(args, "model", None)
            or getattr(endpoint, "model", None)
            or (model_ids[0] if model_ids else None)
        )
        if isinstance(candidate, str) and candidate:
            resolved_model = candidate
            reachability = {
                "status": "pass",
                "model": resolved_model,
                "available_models": list(model_ids),
                "detail": f"Ready ({resolved_model}; {len(model_ids)} model(s) listed)",
            }
        else:
            reachability = {
                "status": "fail",
                "model": None,
                "available_models": list(model_ids),
                "detail": "No model could be resolved from --model or /v1/models.",
            }
    except SystemExit:
        reachability = {
            "status": "fail",
            "model": None,
            "available_models": [],
            "detail": f"Server at {redacted_url} is unreachable or returned invalid /v1/models.",
        }
    except Exception as exc:  # noqa: BLE001
        reachability = {
            "status": "fail",
            "model": None,
            "available_models": [],
            "detail": _safe_str(str(exc) or type(exc).__name__),
        }

    if reachability["status"] == "fail" or resolved_model is None:
        skipped_detail = "Skipped after reachability failure."
        skipped = {"status": "skipped", "detail": skipped_detail}
        canary_skipped: dict[str, Any] = {
            "status": "skipped",
            "scenario_ids": list(DOCTOR_CANARY_IDS),
            "detail": skipped_detail,
        }
        if json_mode:
            _emit_json_envelope(
                args,
                {
                    "event": "doctor_summary",
                    "status": "fail",
                    "model": None,
                    "backend": endpoint.backend,
                    "base_url": redacted_url,
                    "quick": doctor_quick,
                    "probes": {
                        "reachability": reachability,
                        "tool_call_wire": skipped,
                        "chat_template": skipped,
                        "cache_latency": skipped,
                    },
                    "canary": canary_skipped,
                },
            )
        else:
            _render_scorecard(
                console,
                model=None,
                display_url=display_url,
                rows=[
                    ("Reachability", "fail", str(reachability["detail"])),
                    ("Tool-call wire", "skipped", skipped_detail),
                    ("Chat template", "skipped", skipped_detail),
                    ("Cache / latency", "skipped", skipped_detail),
                    ("12-scenario canary", "skipped", skipped_detail),
                ],
            )
        raise SystemExit(1)

    extra_params = _arg_validation._build_extra_params(
        args,
        parser if parser is not None else _make_parser(),
        wire_format=endpoint.wire_format,
        backend=endpoint.backend,
        base_url=endpoint.base_url,
        model=resolved_model,
    )

    # 2. Tool-call wire probe
    try:
        tp = _probe_mod.check_tool_call_wire_parsing(
            probe_console,
            endpoint.base_url,
            resolved_model,
            endpoint.api_key,
            backend=endpoint.backend,
            headless=json_mode,
            timeout_seconds=timeout,
            extra_params=extra_params or None,
            wire_format=endpoint.wire_format,
            headers=endpoint.probe_headers,
            display_url=redacted_url if json_mode else display_url,
            exit_on_failure=False,
        )
        tp_ok = bool(tp.parsed and tp.arguments_intact)
        tool_probe: dict[str, Any] = {
            "status": "pass" if tp_ok else "fail",
            "parsed": bool(tp.parsed),
            "arguments_intact": bool(tp.arguments_intact),
            "detail": _safe_str(tp.detail),
        }
        if tp.unparsed_marker is not None:
            tool_probe["unparsed_marker"] = tp.unparsed_marker
        if tp.parser_family is not None:
            tool_probe["parser_family"] = tp.parser_family
    except Exception as exc:  # noqa: BLE001
        tool_probe = {
            "status": "fail",
            "parsed": False,
            "arguments_intact": False,
            "detail": _safe_str(str(exc) or type(exc).__name__),
        }

    # 3. Chat-template fidelity probe
    try:
        tpl = _probe_mod.check_chat_template_fidelity(
            probe_console,
            endpoint.base_url,
            resolved_model,
            endpoint.api_key,
            backend=endpoint.backend,
            headless=json_mode,
            timeout_seconds=timeout,
            extra_params=extra_params or None,
            wire_format=endpoint.wire_format,
            headers=endpoint.probe_headers,
            display_url=redacted_url if json_mode else display_url,
            tokenizer=getattr(args, "tokenizer", None),
            exit_on_failure=False,
        )
        template_probe: dict[str, Any] = {
            "status": "pass" if tpl.passed else "fail",
            "passed": bool(tpl.passed),
            "diagnosis": tpl.diagnosis,
            "detail": _safe_str(tpl.detail),
        }
        if tpl.leaked_tokens:
            template_probe["leaked_tokens"] = list(tpl.leaked_tokens)
    except Exception as exc:  # noqa: BLE001
        template_probe = {
            "status": "fail",
            "passed": False,
            "diagnosis": "probe_error",
            "detail": _safe_str(str(exc) or type(exc).__name__),
        }

    # 4. Quick cache / latency / burst probe
    cache_probe = _run_cache_latency_probe(endpoint, resolved_model, timeout, latency_probe_fn)

    # 5. 12-scenario canary (unless --doctor-quick)
    terminal_card: str | None = None
    if doctor_quick:
        canary_summary: dict[str, Any] = {
            "status": "skipped",
            "scenario_ids": list(DOCTOR_CANARY_IDS),
            "detail": "Skipped (--quick).",
        }
    else:
        canary_summary, terminal_card = _run_canary(args, endpoint, resolved_model, extra_params)

    statuses = [
        reachability["status"],
        tool_probe["status"],
        template_probe["status"],
        cache_probe["status"],
        canary_summary["status"],
    ]
    critical_failed = any(st == "fail" for st in statuses)
    overall = (
        "fail" if critical_failed else ("warn" if any(st == "warn" for st in statuses) else "pass")
    )

    if json_mode:
        _emit_json_envelope(
            args,
            {
                "event": "doctor_summary",
                "status": overall,
                "model": resolved_model,
                "backend": endpoint.backend,
                "base_url": redacted_url,
                "quick": doctor_quick,
                "probes": {
                    "reachability": reachability,
                    "tool_call_wire": tool_probe,
                    "chat_template": template_probe,
                    "cache_latency": cache_probe,
                },
                "canary": canary_summary,
            },
        )
    else:
        _render_scorecard(
            console,
            model=resolved_model,
            display_url=display_url,
            rows=[
                ("Reachability", reachability["status"], reachability["detail"]),
                ("Tool-call wire", tool_probe["status"], tool_probe["detail"]),
                ("Chat template", template_probe["status"], template_probe["detail"]),
                ("Cache / latency", cache_probe["status"], cache_probe["detail"]),
                ("12-scenario canary", canary_summary["status"], canary_summary["detail"]),
            ],
        )
        if terminal_card is not None:
            console.print(Text.from_ansi(terminal_card))
        if report_path := canary_summary.get("report_path"):
            console.print(f"[dim]Canary report saved to {escape(str(report_path))}[/]")

    if critical_failed:
        raise SystemExit(1)
