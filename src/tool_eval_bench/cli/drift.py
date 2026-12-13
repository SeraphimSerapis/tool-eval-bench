"""CLI runner and Rich / JSON rendering for Token-Distribution KL Drift."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any, NoReturn

import httpx
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from tool_eval_bench.adapters.kl_client import DriftRoute
from tool_eval_bench.application.kl_drift import (
    DriftCaptureResult,
    DriftLiveResult,
    capture_drift_pack,
    compare_live_drift,
    comparison_to_dict,
    diff_drift_packs,
)
from tool_eval_bench.application.mode_runs import ModeRun
from tool_eval_bench.cli.headless import (
    HeadlessConsole,
    exit_invalid_arguments,
    report_run_failed,
    report_run_saved,
)
from tool_eval_bench.domain.kl_drift import DriftComparison
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.storage.reports import slugify_label


def _fmt_kl(val: float) -> str:
    return "inf" if math.isinf(val) else f"{val:.4f}"


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _emit_json_payload(payload: dict[str, Any], *, json_file: str | None = None) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if json_file:
        target = Path(json_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def _capture_result_to_dict(result: DriftCaptureResult) -> dict[str, Any]:
    pack = result.pack
    rep_val = (
        None
        if (pack.self_repeat_kl_mean is None or math.isinf(pack.self_repeat_kl_mean))
        else pack.self_repeat_kl_mean
    )
    return {
        "event": "drift_capture",
        "path": str(result.path),
        "content_sha256": result.content_sha256,
        "format_version": pack.format_version,
        "metric_version": pack.metric_version,
        "probe_manifest_sha256": pack.probe_manifest_sha256,
        "requested_k": pack.requested_k,
        "identity_mode": pack.identity_mode,
        "certified_top_k": pack.certified_top_k,
        "probe_count": len(pack.observations),
        "self_repeat_kl_mean": rep_val,
        "self_repeat_kl_is_infinite": (
            pack.self_repeat_kl_mean is not None and math.isinf(pack.self_repeat_kl_mean)
        ),
        "deployment": {
            "model": pack.deployment.model,
            "backend": pack.deployment.backend,
            "base_url": redact_url(pack.deployment.base_url),
            "route_used": pack.deployment.route_used,
            "engine_name": pack.deployment.engine_name,
            "quantization": pack.deployment.quantization,
        },
    }


def render_drift_capture(console: Console, result: DriftCaptureResult) -> None:
    """Render a Rich summary for a captured ``.kl.json.gz`` pack."""
    pack = result.pack
    rep_str = (
        f"{_fmt_kl(pack.self_repeat_kl_mean)} nats (not subtracted)"
        if pack.self_repeat_kl_mean is not None
        else "n/a (repeats=1)"
    )
    mean_tail = math.fsum(obs.distribution.tail_mass for obs in pack.observations) / len(
        pack.observations
    )
    console.print()
    console.print(
        Panel(
            f"[bold]{escape(pack.deployment.model)}[/] ({escape(pack.deployment.backend)})\n"
            f"[dim]Server:[/] {escape(redact_url(pack.deployment.base_url))}  "
            f"[dim]Route:[/] {escape(pack.capability.route)}  "
            f"[dim]Identity:[/] {escape(pack.identity_mode)}\n"
            f"[dim]Probes:[/] {len(pack.observations)}  "
            f"[dim]k={pack.requested_k}[/]  "
            f"[dim]Certified top-K:[/] {'yes' if pack.certified_top_k else 'no'}  "
            f"[dim]Mean tail:[/] {_fmt_pct(mean_tail)}\n"
            f"[dim]Self-repeat KL:[/] {rep_str}\n"
            f"[dim]Saved:[/] {escape(str(result.path))} ([dim]sha256={result.content_sha256[:16]}…[/])",
            title="[bold]KL Drift Reference Pack Captured[/]",
            border_style="bright_cyan",
        )
    )
    for warning in pack.capability.warnings:
        console.print(f"  [yellow]⚠ {escape(redact_urls(warning))}[/]")
    console.print()


def render_drift_comparison(console: Console, comparison: DriftComparison) -> None:
    """Render Rich summary table with units (nats/bits/%), coverage, and repeatability."""
    ref_dep = comparison.ref_deployment
    cand_dep = comparison.cand_deployment
    w = comparison.overall_weighted

    ref_rep = (
        f"{_fmt_kl(comparison.ref_self_repeat_kl_mean)} nats"
        if comparison.ref_self_repeat_kl_mean is not None
        else "n/a"
    )
    cand_rep = (
        f"{_fmt_kl(comparison.cand_self_repeat_kl_mean)} nats"
        if comparison.cand_self_repeat_kl_mean is not None
        else "n/a"
    )

    console.print()
    console.print(
        Panel(
            f"[bold]{escape(cand_dep.model)}[/] vs [bold]{escape(ref_dep.model)}[/]\n"
            f"[dim]Scope:[/] [bold]{escape(comparison.comparison_scope)}[/]  "
            f"[dim]common_k:[/] {comparison.common_k}  "
            f"[dim]identity:[/] {escape(comparison.identity_mode)}  "
            f"[dim]positions:[/] {comparison.total_positions}\n"
            f"[dim]Coverage (mean tail mass):[/] ref={_fmt_pct(w.mean_ref_tail_mass)}  "
            f"cand={_fmt_pct(w.mean_cand_tail_mass)}  "
            f"[dim]high-tail-unc (>15%):[/] {_fmt_pct(w.high_tail_uncertainty_rate)}  "
            f"[dim]uncertain:[/] {w.numerically_uncertain_count}  "
            f"[dim]inf:[/] {w.infinite_kl_count}\n"
            f"[dim]Repeatability (baseline noise, not subtracted):[/] ref={ref_rep}  cand={cand_rep}",
            title="[bold]Token-Distribution KL Drift Summary[/]",
            border_style="bright_cyan",
        )
    )

    table = Table(
        title="Drift by Stratum (KL lower bound in nats, JSD lower bound in bits)",
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
    )
    table.add_column("Stratum", no_wrap=True)
    table.add_column("n", justify="right", no_wrap=True)
    table.add_column("p50 KL\n(nats)", justify="right", no_wrap=True)
    table.add_column("p95 KL\n(nats)", justify="right", no_wrap=True)
    table.add_column("p99 KL\n(nats)", justify="right", no_wrap=True)
    table.add_column("Max KL\n(nats)", justify="right", no_wrap=True)
    table.add_column("Mean JSD\n(bits)", justify="right", no_wrap=True)
    table.add_column("Top-1\nAgree (%)", justify="right", no_wrap=True)
    table.add_column("Near-Tie\n(%)", justify="right", no_wrap=True)
    table.add_column("Ref Win\nin K (%)", justify="right", no_wrap=True)
    table.add_column("High Tail\nUnc (%)", justify="right", no_wrap=True)

    for st in (*comparison.strata, comparison.overall_weighted, comparison.overall_macro):
        is_overall = st.stratum in ("overall_weighted", "overall_macro")
        label = (
            "[bold]Overall (weighted)[/]"
            if st.stratum == "overall_weighted"
            else (
                "[bold]Overall (macro)[/]" if st.stratum == "overall_macro" else escape(st.stratum)
            )
        )
        table.add_row(
            label,
            str(st.count),
            _fmt_kl(st.p50_kl_lb_nats),
            _fmt_kl(st.p95_kl_lb_nats),
            _fmt_kl(st.p99_kl_lb_nats),
            _fmt_kl(st.max_kl_lb_nats),
            f"{st.mean_jsd_lb_bits:.4f}",
            _fmt_pct(st.top1_agreement_rate),
            _fmt_pct(st.near_tie_rate),
            _fmt_pct(st.ref_winner_in_cand_topk_rate),
            _fmt_pct(st.high_tail_uncertainty_rate),
            style="bold" if is_overall else None,
        )

    console.print(table)
    for warning in comparison.warnings:
        console.print(f"  [yellow]⚠ {escape(redact_urls(warning))}[/]")
    console.print()


def _parse_int_tuple(raw: object, default: tuple[int, ...] = (0,)) -> tuple[int, ...]:
    if raw is None:
        return default
    if isinstance(raw, (list, tuple)):
        return tuple(int(v) for v in raw)
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return tuple(int(p) for p in parts) if parts else default
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return (int(raw),)
    raise ValueError(f"Expected integer depth list, got {raw!r}")


def _parse_str_tuple(raw: object) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        items = [str(v).strip() for v in raw if str(v).strip()]
        return tuple(items) if items else None
    if isinstance(raw, str):
        items = [p.strip() for p in raw.split(",") if p.strip()]
        return tuple(items) if items else None
    return (str(raw),)


def _fail_cli(console: Console, message: str, *, json_mode: bool, code: int = 1) -> NoReturn:
    redacted = redact_urls(message)
    if json_mode or isinstance(console, HeadlessConsole):
        if code == 2:
            exit_invalid_arguments(redacted)
        report_run_failed(console, redacted)
    else:
        console.print(f"\n[bold red]Error:[/] {escape(redacted)}\n")
    raise SystemExit(code)


def run_drift_diff_command(
    args: argparse.Namespace,
    console: Console,
    *,
    ref_path: str | Path | None = None,
    cand_path: str | Path | None = None,
) -> DriftComparison:
    """Offline KL drift pack diff command (zero HTTP calls, zero SQLite writes)."""
    json_mode = bool(getattr(args, "json", False))
    json_file = getattr(args, "json_file", None)

    pair = getattr(args, "drift_diff", None)
    eff_ref = (
        ref_path
        or (pair[0] if isinstance(pair, (list, tuple)) and len(pair) >= 1 else None)
        or getattr(args, "drift_ref", None)
    )
    eff_cand = (
        cand_path
        or (pair[1] if isinstance(pair, (list, tuple)) and len(pair) >= 2 else None)
        or getattr(args, "drift_cand", None)
    )
    if not eff_ref or not eff_cand:
        _fail_cli(
            console,
            "Both reference and candidate drift pack paths are required for diff.",
            json_mode=json_mode,
            code=2,
        )

    try:
        comparison = diff_drift_packs(eff_ref, eff_cand)
    except Exception as exc:
        _fail_cli(console, str(exc), json_mode=json_mode, code=1)

    if json_mode:
        payload = {"event": "drift_diff", **comparison_to_dict(comparison)}
        _emit_json_payload(payload, json_file=json_file)
    else:
        render_drift_comparison(console, comparison)
    return comparison


def run_drift_cli(
    args: argparse.Namespace,
    console: Console,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    backend: str | None = None,
    route: DriftRoute | None = None,
    extra_params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    run_context: RunContext | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> DriftCaptureResult | DriftLiveResult | DriftComparison:
    """Dispatch KL drift capture, live comparison against a pack, or offline diff."""
    json_mode = bool(getattr(args, "json", False))
    json_file = getattr(args, "json_file", None)

    if getattr(args, "drift_diff", None) or (
        getattr(args, "drift_ref", None) and getattr(args, "drift_cand", None)
    ):
        return run_drift_diff_command(args, console)

    eff_base_url = base_url or getattr(args, "base_url", None)
    eff_model = model or getattr(args, "model", None)
    eff_api_key = api_key if api_key is not None else getattr(args, "api_key", None)
    eff_backend = backend or getattr(args, "backend", None) or "unknown"
    raw_route = route or getattr(args, "drift_route", None)
    eff_route: DriftRoute | None = None if raw_route == "auto" else raw_route
    eff_k = int(getattr(args, "drift_k", None) or 20)
    eff_repeats = int(getattr(args, "drift_repeats", 1) or 1)
    eff_timeout = float(getattr(args, "timeout", 30.0) or 30.0)
    eff_vocab_sha = getattr(args, "drift_vocab_sha256", None)
    eff_tokenizer_id = getattr(args, "tokenizer", None)

    if not eff_base_url or not eff_model:
        _fail_cli(
            console,
            "--model and --base-url are required for live KL drift capture or comparison.",
            json_mode=json_mode,
            code=2,
        )

    drift_ref = getattr(args, "drift_ref", None)
    try:
        if drift_ref:
            save_cand = getattr(args, "drift_out", None) or getattr(args, "drift_cand_out", None)
            live_result = asyncio.run(
                compare_live_drift(
                    reference_pack_path=drift_ref,
                    model=eff_model,
                    base_url=eff_base_url,
                    backend=eff_backend,
                    api_key=eff_api_key,
                    k=getattr(args, "drift_k", None),
                    repeats=eff_repeats,
                    route=eff_route,
                    timeout=eff_timeout,
                    headers=headers,
                    extra_params=extra_params,
                    transport=transport,
                    probe_engine=(not bool(getattr(args, "no_probe_engine", False))),
                    output_dir=getattr(args, "output_dir", None),
                    label=getattr(args, "label", None),
                    save_candidate_path=save_cand,
                    run_context=run_context,
                    vocabulary_sha256=eff_vocab_sha,
                    tokenizer_id=eff_tokenizer_id,
                )
            )
            if json_mode:
                run = ModeRun(
                    run_type="kl-drift",
                    config={},
                    scores={},
                    status="completed",
                )
                report_run_saved(console, run, live_result.finalized)
                payload = {
                    "event": "drift_compare",
                    "run_id": live_result.finalized.run_id,
                    "report_path": str(live_result.finalized.report_path),
                    **comparison_to_dict(live_result.comparison),
                }
                _emit_json_payload(payload, json_file=json_file)
            else:
                render_drift_comparison(console, live_result.comparison)
                console.print(
                    f"  [dim]Report saved to {escape(str(live_result.finalized.report_path))}[/]\n"
                )
            return live_result

        raw_capture = getattr(args, "drift_capture", None)
        capture_path = (
            raw_capture
            if isinstance(raw_capture, (str, Path)) and not isinstance(raw_capture, bool)
            else None
        )
        default_name = f"{slugify_label(eff_model) or 'model'}.kl.json.gz"
        out_path = getattr(args, "drift_out", None) or capture_path or default_name
        depths = _parse_int_tuple(getattr(args, "drift_depths", None), default=(0,))
        strata = _parse_str_tuple(getattr(args, "drift_strata", None))
        styles = _parse_str_tuple(getattr(args, "drift_styles", None))

        capture_result = asyncio.run(
            capture_drift_pack(
                model=eff_model,
                base_url=eff_base_url,
                output_path=out_path,
                backend=eff_backend,
                api_key=eff_api_key,
                k=eff_k,
                repeats=eff_repeats,
                depths=depths,
                strata=strata,
                template_styles=styles,
                route=eff_route,
                timeout=eff_timeout,
                headers=headers,
                extra_params=extra_params,
                transport=transport,
                probe_engine=(not bool(getattr(args, "no_probe_engine", False))),
                run_context=run_context,
                vocabulary_sha256=eff_vocab_sha,
                tokenizer_id=eff_tokenizer_id,
            )
        )
    except Exception as exc:
        _fail_cli(console, str(exc), json_mode=json_mode, code=1)

    if json_mode:
        _emit_json_payload(_capture_result_to_dict(capture_result), json_file=json_file)
    else:
        render_drift_capture(console, capture_result)
    return capture_result
