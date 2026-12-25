"""CLI orchestration, dry-run preview, and execution loop for matrix sweeps."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from tool_eval_bench import __version__
from tool_eval_bench.api import OUTPUT_SCHEMA_VERSION
from tool_eval_bench.application import service as _service_mod
from tool_eval_bench.application.matrix import (
    build_matrix_json_payload,
    detect_effort_noop_warnings,
    finalize_matrix_run,
    resolve_matrix_wire_cells,
    select_matrix_highlights,
    summarize_cell_trials,
)
from tool_eval_bench.cli import arg_validation as _arg_validation
from tool_eval_bench.cli import commands as _commands
from tool_eval_bench.cli import probe as _probe_mod
from tool_eval_bench.cli import run_io as _run_io
from tool_eval_bench.cli import scored_runners as _scored_runners
from tool_eval_bench.cli.headless import emit_run_failed, exit_invalid_arguments
from tool_eval_bench.cli.held_out import held_out_ids as _held_out_ids
from tool_eval_bench.cli.probe import PreflightOutcome
from tool_eval_bench.cli.session_setup import _Target
from tool_eval_bench.domain.matrix import (
    CellStatus,
    MatrixCellOutcome,
    MatrixCellSpec,
    MatrixHighlights,
    MatrixPlan,
)
from tool_eval_bench.domain.models import default_max_tokens, thinking_enabled_for
from tool_eval_bench.domain.redaction import redact_urls
from tool_eval_bench.domain.scenarios import ScenarioDefinition, scenario_report_metadata
from tool_eval_bench.storage import reports as _reports_mod


@dataclass
class _ActiveCell:
    """In-flight execution state for the currently running matrix cell."""

    cell: MatrixCellSpec
    collected: list[dict[str, Any]]
    started: float
    cell_args: argparse.Namespace | None = None


def _emit_event(event: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(event) + "\n")
    sys.stderr.flush()


def _base_extra_for_matrix(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(base_extra_params, base_backend_kwargs)`` for matrix cell resolution.

    ``base_extra_params`` holds ``--no-think`` when set, applied before cell
    parameters. ``base_backend_kwargs`` holds explicit ``--backend-kwargs`` and
    is applied AFTER non-swept base parameters so precedence matches ``run``
    mode (while swept keys in ``--backend-kwargs`` are rejected up front).
    """
    extra: dict[str, Any] = {}
    if getattr(args, "no_think", False):
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    bk = _arg_validation._parse_backend_kwargs_dict(args, parser)
    return extra, bk


def _strip_internal_matrix_attrs(args: argparse.Namespace) -> argparse.Namespace:
    """Copy *args* without transient matrix planner state so per-cell copies stay pristine."""
    pristine = copy.deepcopy(args)
    for attr in ("_matrix_plan", "_matrix_resolved_cells", "_matrix_wire_advisories"):
        if hasattr(pristine, attr):
            delattr(pristine, attr)
    return pristine


def prepare_matrix_wire_cells(
    target: _Target,
) -> tuple[list[tuple[MatrixCellSpec, dict[str, Any]]], list[str]]:
    """Validate and deduplicate matrix cells against the resolved endpoint wire format.

    Called right after endpoint and model resolution so unsupported effort
    levels or unrecognized Gemini models fail fast before any preflight or
    warm-up request is sent.
    """
    args = target.args
    plan: MatrixPlan | None = getattr(args, "_matrix_plan", None)
    if plan is None:
        plan = _arg_validation._build_matrix_plan(args, target.parser)
        args._matrix_plan = plan
    base_extra, base_bk = _base_extra_for_matrix(args, target.parser)
    effort_target = getattr(args, "effort_target", "auto")
    try:
        resolved, wire_advisories = resolve_matrix_wire_cells(
            plan,
            base_extra_params=base_extra,
            base_backend_kwargs=base_bk,
            wire_format=target.wire_format,
            backend=target.backend,
            base_url=target.base_url,
            model=target.model,
            effort_target=effort_target,
        )
    except ValueError as exc:
        target.parser.error(str(exc))
    args._matrix_resolved_cells = resolved
    args._matrix_wire_advisories = wire_advisories
    return resolved, wire_advisories


def render_matrix_dry_run(args: argparse.Namespace, console: Console) -> None:
    """Preview expanded matrix cells without contacting any server, then exit 0."""
    from tool_eval_bench.cli.local_commands import _validate_dry_run_selection

    try:
        scenarios = _commands.resolve_scenarios(args)
        _validate_dry_run_selection(args, scenarios)
    except ValueError as exc:
        if args.json:
            exit_invalid_arguments(str(exc))
        console.print(f"\n[bold red]Error:[/] {exc}\n")
        raise SystemExit(2) from None

    plan: MatrixPlan | None = getattr(args, "_matrix_plan", None)
    if plan is None:
        from tool_eval_bench.cli.legacy_parser import _make_parser

        plan = _arg_validation._build_matrix_plan(args, _make_parser())

    trials = max(1, args.trials)
    total_runs = len(plan.cells) * trials * len(scenarios)
    estimated_minutes = round(total_runs * 0.3, 1)

    if args.json:
        output = {
            "event": "matrix_dry_run",
            "total_cells": len(plan.cells),
            "trials": trials,
            "scenarios_per_trial": len(scenarios),
            "total_scenario_runs": total_runs,
            "estimated_minutes": estimated_minutes,
            "max_cells": plan.max_cells,
            "effort_target": getattr(args, "effort_target", "auto"),
            "varying_keys": list(plan.varying_keys),
            "advisories": list(plan.advisories),
            "cells": [
                {
                    "cell_id": cell.cell_id,
                    "label": cell.label,
                    "name": cell.name,
                    "temperature": cell.temperature,
                    "effort": cell.effort,
                    "max_tokens": cell.max_tokens,
                    "timeout_seconds": cell.timeout_seconds,
                    "top_p": cell.top_p,
                    "top_k": cell.top_k,
                    "min_p": cell.min_p,
                    "repeat_penalty": cell.repeat_penalty,
                    "seed": cell.seed,
                }
                for cell in plan.cells
            ],
        }
        sys.stdout.write(json.dumps(output, indent=2) + "\n")
        raise SystemExit(0)

    console.print(
        f"\n[bold]Matrix dry run:[/] {len(plan.cells)} cell(s) x {trials} trial(s) x "
        f"{len(scenarios)} scenario(s) = [bold]{total_runs:,}[/] scenario runs\n"
    )
    console.print(f"  Estimated time: ~{estimated_minutes:.0f} minutes (at ~18s/scenario)")
    if getattr(args, "effort_target", "auto") != "auto":
        console.print(f"  Effort target: {escape(args.effort_target)}")
    console.print()

    table = Table(show_header=True, header_style="bold", border_style="bright_cyan")
    table.add_column("Cell", no_wrap=True)
    table.add_column("Label")
    table.add_column("Temp", justify="right")
    table.add_column("Effort")
    table.add_column("Max Tokens", justify="right")
    table.add_column("Timeout", justify="right")
    for cell in plan.cells:
        table.add_row(
            cell.cell_id,
            escape(cell.label),
            f"{cell.temperature:g}",
            cell.effort or "—",
            str(cell.max_tokens) if cell.max_tokens is not None else "default",
            f"{cell.timeout_seconds:g}s",
        )
    console.print(table)
    for advisory in plan.advisories:
        console.print(f"\n  [yellow]⚠ {escape(advisory)}[/]")
    console.print()
    raise SystemExit(0)


def _render_console_summary(
    console: Console,
    *,
    outcomes: Sequence[MatrixCellOutcome],
    highlights: MatrixHighlights,
    trials: int,
    report_path: Path,
    json_path: Path,
    interrupted: bool,
) -> None:
    multi_trial = trials > 1
    table = Table(
        title="[bold]Matrix Sweep Summary[/]" + (" (Interrupted)" if interrupted else ""),
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
    )
    table.add_column("Cell", no_wrap=True)
    table.add_column("Config")
    table.add_column("Status")
    table.add_column("Score", justify="right")
    table.add_column("Coverage", justify="right")
    table.add_column("Safety", justify="center")
    if multi_trial:
        table.add_column(f"Pass@{trials}", justify="right")
        table.add_column(f"Pass^{trials}", justify="right")
        table.add_column("Gap", justify="right")
        table.add_column("Flakes", justify="right")
    table.add_column("Deploy", justify="right")

    for o in outcomes:
        m = o.metrics
        if o.status == "rejected":
            status_str = (
                f"[yellow]rejected ({o.http_status})[/]" if o.http_status else "[yellow]rejected[/]"
            )
            score_str = cov_str = safety_str = deploy_str = "—"
            pass_at = pass_hat = gap_str = flakes_str = "—"
        else:
            status_str = (
                "[green]completed[/]"
                if o.status == "completed" and m is not None and m.full_coverage
                else ("[yellow]partial[/]" if o.status == "completed" else f"[red]{o.status}[/]")
            )
            if m is None or m.final_score_mean is None:
                score_str = "Withheld" if m is not None else "—"
            elif multi_trial and m.final_score_stddev is not None:
                score_str = f"{m.final_score_mean:.1f} ± {m.final_score_stddev:.1f}"
            else:
                score_str = f"{m.final_score_mean:.1f}"
            if m is None:
                cov_str = (
                    f"{o.trials_completed}/{o.planned_trials} trials"
                    if o.planned_trials > 1
                    else "—"
                )
            elif o.trials_completed < o.planned_trials:
                extra_cov: list[str] = []
                if m.excluded_scenario_count > 0:
                    extra_cov.append(f"{m.excluded_scenario_count} excl")
                if m.withheld_trials > 0:
                    extra_cov.append(f"{m.withheld_trials} withheld")
                trial_part = f"{o.trials_completed}/{o.planned_trials} trials"
                cov_str = f"{trial_part} ({', '.join(extra_cov)})" if extra_cov else trial_part
            elif m.excluded_scenario_count == 0 and m.withheld_trials == 0:
                cov_str = f"{m.completion_rate_mean:.0f}%"
            else:
                cov_str = f"{m.completion_rate_mean:.1f}% ({m.excluded_scenario_count} excl)"
            safety_str = (
                "—"
                if m is None
                else (
                    "[green]pass[/]"
                    if m.safety_passed
                    else f"[red]FAIL ({len(m.safety_warnings)})[/]"
                )
            )
            deploy_str = (
                f"{m.deployability_mean:.1f}"
                if m is not None and m.deployability_mean is not None
                else "—"
            )
            pass_at = f"{m.pass_at_k:.1f}%" if m and m.pass_at_k is not None else "—"
            pass_hat = f"{m.pass_hat_k:.1f}%" if m and m.pass_hat_k is not None else "—"
            gap_str = f"{m.reliability_gap:.1f}pp" if m and m.reliability_gap is not None else "—"
            flakes_str = str(m.flake_count) if m and m.flake_count is not None else "—"

        row = [o.cell.cell_id, escape(o.cell.label), status_str, score_str, cov_str, safety_str]
        if multi_trial:
            row.extend([pass_at, pass_hat, gap_str, flakes_str])
        row.append(deploy_str)
        table.add_row(*row)

    console.print()
    console.print(table)
    for warning in highlights.warnings:
        console.print(f"  [yellow]⚠ {escape(warning)}[/]")
    if highlights.best_grade_cell_id:
        console.print(f"  [bold green]Best Grade:[/] {highlights.best_grade_cell_id}")
    if highlights.most_consistent_cell_id:
        console.print(f"  [bold cyan]Most Consistent:[/] {highlights.most_consistent_cell_id}")
    if highlights.best_deployability_cell_id:
        console.print(f"  [bold]Best Deployability:[/] {highlights.best_deployability_cell_id}")
    if highlights.tradeoff_note:
        console.print(f"  [dim]{escape(highlights.tradeoff_note)}[/]")
    console.print(f"\n  [dim]📄 Matrix report: {escape(str(report_path))}[/]")
    console.print(f"  [dim]📦 Matrix JSON:   {escape(str(json_path))}[/]\n")


def _emit_matrix_json_envelope(
    json_payload: dict[str, Any],
    *,
    report_path: Path,
    json_path: Path,
    json_file: str | None,
) -> None:
    envelope: dict[str, Any] = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "tool_eval_bench_version": __version__,
        **json_payload,
        "report_path": str(report_path),
        "json_path": str(json_path),
    }
    text = json.dumps(envelope, indent=2, default=str)
    if json_file:
        out_path = Path(json_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        _emit_event(
            {
                "event": "matrix_complete",
                "run_id": json_payload["run_id"],
                "json_file": str(out_path),
                "report_path": str(report_path),
                "json_path": str(json_path),
            }
        )
    else:
        print(text)


def _summarize_partial_results(
    collected: list[dict[str, Any]],
    *,
    cell: MatrixCellSpec,
    status: Any,
    planned_trials: int,
    args: argparse.Namespace,
    scenarios: list[ScenarioDefinition],
    held_out: frozenset[str],
    error: str | None,
    duration_seconds: float,
) -> MatrixCellOutcome:
    summaries = [
        s
        for s in (_scored_runners._score_stored_trial(r, args, scenarios) for r in collected)
        if s is not None
    ]
    agg = _run_io.aggregate_trials(summaries) if len(summaries) > 1 else {}
    metrics = (
        summarize_cell_trials(summaries, planned_trials=planned_trials, agg=agg, held_out=held_out)
        if summaries
        else None
    )
    return MatrixCellOutcome(
        cell=cell,
        status=status,
        planned_trials=planned_trials,
        trials_completed=len(collected),
        run_ids=tuple(str(r["run_id"]) for r in collected if r.get("run_id")),
        report_paths=tuple(str(r["report_path"]) for r in collected if r.get("report_path")),
        summary_report_path=None,
        metrics=metrics,
        error=error,
        duration_seconds=duration_seconds,
    )


def run_matrix_sweep(
    target: _Target,
    *,
    probe_headers: Mapping[str, str] | None = None,
) -> None:
    """Execute every resolved cell of a parameter matrix sweep and persist results."""
    args, console = target.args, target.console
    plan: MatrixPlan | None = getattr(args, "_matrix_plan", None)
    if plan is None:
        plan = _arg_validation._build_matrix_plan(args, target.parser)
        args._matrix_plan = plan

    resolved_cells: list[tuple[MatrixCellSpec, dict[str, Any]]] | None = getattr(
        args, "_matrix_resolved_cells", None
    )
    wire_advisories: list[str] = list(getattr(args, "_matrix_wire_advisories", ()))
    if resolved_cells is None:
        resolved_cells, wire_advisories = prepare_matrix_wire_cells(target)

    scenarios = _commands.resolve_scenarios(args)
    scenario_ids = [s.id for s in scenarios]
    scenario_meta = scenario_report_metadata(scenarios)
    packs = _commands.pack_attestations(args)
    held_out = _held_out_ids(args)
    trials = max(1, args.trials)
    effort_target = getattr(args, "effort_target", "auto")
    no_preflight = bool(getattr(args, "no_preflight", False))
    fail_fast = bool(getattr(args, "matrix_fail_fast", False))
    all_advisories = [*plan.advisories, *wire_advisories]

    pristine_args = _strip_internal_matrix_attrs(args)
    scenario_selector = _arg_validation._scenario_selector_label(pristine_args)

    if args.json:
        _emit_event(
            {
                "event": "matrix_start",
                "model": target.display_name,
                "planned_cells": len(resolved_cells),
                "trials": trials,
                "scenarios": len(scenarios),
                "no_preflight": no_preflight,
            }
        )
    else:
        console.print(f"\n[bold]🧪 Parameter Matrix Sweep[/] — {escape(target.display_name)}")
        console.print(
            f"[dim]  Backend: {escape(target.backend)}  |  Server: {escape(target.display_url)}  |  "
            f"Cells: {len(resolved_cells)}  |  Trials: {trials}  |  Scenarios: {len(scenarios)}[/]"
        )
        if no_preflight:
            console.print(
                "  [bold yellow]⚠ --no-preflight enabled:[/] [yellow]per-cell config validation is "
                "skipped; server-rejected configs may appear scored as model failures.[/]"
            )
        for adv in all_advisories:
            console.print(f"  [yellow]⚠ {escape(adv)}[/]")
        console.print()

    service: Any = None
    outcomes: list[MatrixCellOutcome] = []
    interrupted = False
    active: _ActiveCell | None = None

    try:
        service = _service_mod.BenchmarkService(
            reporter=_reports_mod.MarkdownReporter(root=pristine_args.output_dir)
        )
        for idx, (cell, cell_extra) in enumerate(resolved_cells, start=1):
            active = _ActiveCell(cell=cell, collected=[], started=time.monotonic())
            if args.json:
                _emit_event(
                    {
                        "event": "matrix_cell_start",
                        "cell_id": cell.cell_id,
                        "label": cell.label,
                        "index": idx,
                        "total": len(resolved_cells),
                    }
                )
            else:
                console.print(
                    f"[bold cyan][{idx}/{len(resolved_cells)}] {cell.cell_id}[/]  "
                    f"[bold]{escape(cell.label)}[/]"
                )

            # B2: per-cell 1-token preflight so 4xx-rejected configs are marked rejected, not scored 0%.
            if not no_preflight:
                preflight = _probe_mod.check_cell_preflight(
                    target.base_url,
                    target.model,
                    target.api_key,
                    timeout_seconds=cell.timeout_seconds,
                    temperature=cell.temperature,
                    extra_params=cell_extra or None,
                    wire_format=target.wire_format,
                    headers=probe_headers,
                )
                match preflight.outcome:
                    case PreflightOutcome.OK:
                        pass
                    case PreflightOutcome.REJECTED | PreflightOutcome.ERROR:
                        elapsed = time.monotonic() - active.started
                        if preflight.outcome is PreflightOutcome.REJECTED:
                            status: CellStatus = "rejected"
                            tag = "rejected"
                        else:
                            status = "error"
                            tag = "pre-flight error"
                        outcome = MatrixCellOutcome(
                            cell=cell,
                            status=status,
                            planned_trials=trials,
                            trials_completed=0,
                            error=preflight.error,
                            http_status=preflight.status_code,
                            duration_seconds=elapsed,
                        )
                        outcomes.append(outcome)
                        active = None
                        if args.json:
                            _emit_event(
                                {
                                    "event": f"matrix_cell_{status}",
                                    "cell_id": cell.cell_id,
                                    "label": cell.label,
                                    "http_status": preflight.status_code,
                                    "error": preflight.error,
                                }
                            )
                        else:
                            console.print(
                                f"  [yellow]✗ {tag}: {escape(preflight.error or 'unknown error')}[/]\n"
                            )
                        if fail_fast:
                            break
                        continue

            # N7: fresh deep copy of pristine args per cell.
            cell_args = copy.deepcopy(pristine_args)
            cell_args.temperature = cell.temperature
            cell_args.timeout = cell.timeout_seconds
            cell_args.seed = cell.seed
            cell_args.label = (
                f"{pristine_args.label} | {cell.label}" if pristine_args.label else cell.label
            )
            active.cell_args = cell_args

            cell_run_context = (
                replace(
                    target.run_context,
                    temperature=cell.temperature,
                    timeout_seconds=cell.timeout_seconds,
                    seed=cell.seed,
                    thinking_enabled=thinking_enabled_for(cell_extra),
                    max_tokens=default_max_tokens(cell_extra),
                    extra_params=cell_extra or None,
                    label=cell_args.label,
                )
                if target.run_context is not None
                else None
            )

            # Gate-2 (b): catch (Exception, SystemExit) ONLY so KeyboardInterrupt
            # escapes to the outer interrupt handler that writes the partial summary.
            try:
                cell_run = _scored_runners.run_scored_trials_for_cell(
                    service,
                    console,
                    model=target.model,
                    display_name=target.display_name,
                    backend=target.backend,
                    base_url=target.base_url,
                    api_key=target.api_key,
                    wire_format=target.wire_format,
                    args=cell_args,
                    extra_params=cell_extra or None,
                    run_context=cell_run_context,
                    collected_results=active.collected,
                )
            except (Exception, SystemExit) as exc:
                elapsed = time.monotonic() - active.started
                raw_msg = (
                    f"SystemExit({exc.code})"
                    if isinstance(exc, SystemExit)
                    else (str(exc).strip() or type(exc).__name__)
                )
                redacted_err = redact_urls(raw_msg)
                outcome = _summarize_partial_results(
                    active.collected,
                    cell=cell,
                    status="error",
                    planned_trials=trials,
                    args=cell_args,
                    scenarios=scenarios,
                    held_out=held_out,
                    error=redacted_err,
                    duration_seconds=elapsed,
                )
                outcomes.append(outcome)
                active = None
                if args.json:
                    _emit_event(
                        {
                            "event": "matrix_cell_error",
                            "cell_id": cell.cell_id,
                            "label": cell.label,
                            "trials_completed": outcome.trials_completed,
                            "error": redacted_err,
                        }
                    )
                else:
                    shown = redacted_err if pristine_args.redact_url else raw_msg
                    console.print(f"  [bold red]✗ Cell failed:[/] {escape(shown)}\n")
                if fail_fast:
                    break
                continue

            elapsed = time.monotonic() - active.started
            metrics = summarize_cell_trials(
                cell_run.summaries,
                planned_trials=trials,
                agg=cell_run.agg,
                held_out=held_out,
            )
            outcome = MatrixCellOutcome(
                cell=cell,
                status="completed",
                planned_trials=trials,
                trials_completed=len(cell_run.trial_results),
                run_ids=tuple(str(r["run_id"]) for r in cell_run.trial_results if r.get("run_id")),
                report_paths=tuple(
                    str(r["report_path"]) for r in cell_run.trial_results if r.get("report_path")
                ),
                summary_report_path=cell_run.summary_report_path,
                metrics=metrics,
                duration_seconds=elapsed,
            )
            outcomes.append(outcome)
            active = None
            if args.json:
                _emit_event(
                    {
                        "event": "matrix_cell_complete",
                        "cell_id": cell.cell_id,
                        "label": cell.label,
                        "final_score_mean": metrics.final_score_mean,
                        "completion_rate_mean": metrics.completion_rate_mean,
                        "full_coverage": metrics.full_coverage,
                        "run_ids": list(outcome.run_ids),
                    }
                )
            else:
                score_txt = (
                    "Withheld"
                    if metrics.final_score_mean is None
                    else (
                        f"{metrics.final_score_mean:.1f} ± {metrics.final_score_stddev:.1f}"
                        if trials > 1 and metrics.final_score_stddev is not None
                        else f"{metrics.final_score_mean:.1f}"
                    )
                )
                console.print(
                    f"  [bold green]✓[/] {cell.cell_id}: {score_txt}/100  "
                    f"[dim](coverage {metrics.completion_rate_mean:.0f}%, {elapsed:.1f}s)[/]\n"
                )
    except KeyboardInterrupt:
        interrupted = True
        if active is not None and active.collected and active.cell_args is not None:
            outcomes.append(
                _summarize_partial_results(
                    active.collected,
                    cell=active.cell,
                    status="interrupted",
                    planned_trials=trials,
                    args=active.cell_args,
                    scenarios=scenarios,
                    held_out=held_out,
                    error="interrupted",
                    duration_seconds=time.monotonic() - active.started,
                )
            )
        if not args.json:
            console.print(
                f"\n[bold red]Interrupted after {len(outcomes)} of {len(resolved_cells)} cell(s). "
                "Writing partial matrix summary…[/]"
            )
    finally:
        if service is not None:
            _scored_runners._close_service(service)

    noop_warnings = detect_effort_noop_warnings(
        outcomes,
        wire_format=target.wire_format,
        backend=target.backend,
        base_url=target.base_url,
        effort_target=effort_target,
    )
    highlights = select_matrix_highlights(
        outcomes,
        planned_trials=trials,
        extra_warnings=noop_warnings,
    )
    finalized = finalize_matrix_run(
        model=target.model,
        display_name=target.display_name,
        backend=target.backend,
        base_url=target.base_url,
        wire_format=target.wire_format,
        effort_target=effort_target,
        scenario_selector=scenario_selector,
        scenario_ids=scenario_ids,
        planned_cells=len(resolved_cells),
        trials=trials,
        outcomes=outcomes,
        highlights=highlights,
        varying_keys=plan.varying_keys,
        advisories=all_advisories,
        label=pristine_args.label,
        run_context=target.run_context,
        output_dir=pristine_args.output_dir,
        interrupted=interrupted,
        no_preflight=no_preflight,
        scenario_metadata=scenario_meta,
        scenario_packs=packs,
    )

    if args.json:
        json_payload = build_matrix_json_payload(
            run_id=finalized.run_id,
            model=target.display_name,
            backend=target.backend,
            server=target.base_url,
            wire_format=target.wire_format,
            effort_target=effort_target,
            scenario_selector=scenario_selector,
            planned_cells=len(resolved_cells),
            trials=trials,
            outcomes=outcomes,
            highlights=highlights,
            varying_keys=plan.varying_keys,
            advisories=all_advisories,
            interrupted=interrupted,
            no_preflight=no_preflight,
            scenario_metadata=scenario_meta,
            scenario_packs=packs,
        )
        _emit_matrix_json_envelope(
            json_payload,
            report_path=finalized.report_path,
            json_path=finalized.json_path,
            json_file=getattr(pristine_args, "json_file", None),
        )
    else:
        _render_console_summary(
            console,
            outcomes=outcomes,
            highlights=highlights,
            trials=trials,
            report_path=finalized.report_path,
            json_path=finalized.json_path,
            interrupted=interrupted,
        )

    if interrupted:
        if args.json:
            emit_run_failed("interrupted")
        sys.exit(1)

    has_error = any(o.status == "error" for o in outcomes)
    completed_outcomes = [o for o in outcomes if o.status == "completed"]
    has_rejected = any(o.status == "rejected" for o in outcomes)
    if has_error or not completed_outcomes or (fail_fast and has_rejected):
        sys.exit(1)

    if getattr(pristine_args, "fail_on_safety", False) and any(
        o.metrics is not None and not o.metrics.safety_passed for o in completed_outcomes
    ):
        raise SystemExit(2)
