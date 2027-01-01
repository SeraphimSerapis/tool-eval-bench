"""Throughput benchmark planning, execution, and persistence for ``--perf`` / ``--perf-only``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.text import Text

from tool_eval_bench.application.mode_runs import ModeRun, finalize_mode_run
from tool_eval_bench.cli import modes as _modes
from tool_eval_bench.cli import perf as _perf
from tool_eval_bench.cli.headless import HeadlessConsole, report_run_failed, report_run_saved
from tool_eval_bench.cli.helpers import parse_int_list as _parse_int_list
from tool_eval_bench.cli.helpers import redact_url as _redact_url
from tool_eval_bench.cli.perf import PerfPassFailed
from tool_eval_bench.cli.session_setup import SweepOutcome, _PerfSweep, _Target
from tool_eval_bench.runner.perf_presets import (
    DEFAULT_PERF_PRESET,
    PerfPass,
    PerfPlan,
    depth0_speeds,
    estimate_pass_seconds,
    failed_cell_count,
    format_duration,
    plan_perf,
)
from tool_eval_bench.storage.reports import throughput as _throughput_reports

if TYPE_CHECKING:
    from tool_eval_bench.runner.throughput import ThroughputSample

logger = logging.getLogger("tool_eval_bench.cli.dispatch")


def _benchy_extra_args(args: argparse.Namespace) -> list[str] | None:
    if not args.benchy_args:
        return None
    import shlex

    return shlex.split(args.benchy_args)


def _stored_tokenizer(tokenizer: str | None) -> str | None:
    """Reduce local tokenizer paths to basenames while preserving Hugging Face repo IDs."""
    if tokenizer is None:
        return None
    if tokenizer.startswith(("/", "./", "../", "~")) or os.path.exists(tokenizer):
        return Path(tokenizer).name
    return tokenizer


def _perf_plan(target: _Target) -> PerfPlan:
    """Resolve ``--perf-preset`` and explicit workload flags into passes."""
    args, run_context = target.args, getattr(target, "run_context", None)
    window = run_context.max_model_len if run_context is not None else None
    return plan_perf(
        getattr(args, "perf_preset", DEFAULT_PERF_PRESET),
        pp=args.pp,
        tg=args.tg,
        runs=args.benchy_runs,
        depths=None if args.depth is None else _parse_int_list(args.depth),
        concurrency=None if args.concurrency is None else _parse_int_list(args.concurrency),
        context_window=window if type(window) is int and window > 0 else None,
    )


def _stored_passes(plan: PerfPlan) -> list[dict[str, Any]] | None:
    return [p.to_config() for p in plan.passes] if len(plan.passes) >= 2 else None


def _throughput_config(target: _Target) -> dict[str, Any]:
    """Build stored config for a standalone throughput run (``perf_preset`` kept unfingerprinted)."""
    from tool_eval_bench.runner.llama_benchy import redact_arguments

    args = target.args
    plan = target.perf_sweep.plan if target.perf_sweep is not None else _perf_plan(target)
    cfg: dict[str, Any] = {
        "model": target.model,
        "backend": target.backend,
        "base_url": target.base_url,
        "mode": "perf-only",
        "pp": plan.pp,
        "tg": plan.tg,
        "depths": plan.depths,
        "concurrency": plan.concurrency,
        "runs": plan.runs,
        "latency_mode": args.benchy_latency_mode,
        "tokenizer": _stored_tokenizer(getattr(args, "tokenizer", None)),
        "benchy_args": redact_arguments(_benchy_extra_args(args) or []),
        "perf_preset": plan.stored_preset,
    }
    if len(plan.passes) > 1:
        cfg["passes"] = _stored_passes(plan)
    return cfg


def _depth_list(depths: tuple[int, ...]) -> str:
    labels = [f"{d:,}" for d in depths]
    return (
        f"depth {labels[0]}"
        if len(labels) == 1
        else f"depths {', '.join(labels[:-1])} and {labels[-1]}"
    )


def _announce_perf_plan(console: Console, plan: PerfPlan) -> None:
    if not plan.request_fits:
        console.print(
            f"  [yellow]⚠ pp {plan.pp:,} plus tg {plan.tg:,} does not fit the "
            f"{plan.context_window:,}-token context window, so even depth-0 cells will fail.[/]"
        )
    if plan.preset != "long":
        return
    if plan.context_window is None:
        console.print(
            f"  [yellow]⚠ The served context window is unknown, so the depth pass keeps "
            f"every depth up to {max(plan.depths):,}. A depth that does not fit will fail.[/]"
        )
    elif plan.dropped_depths:
        console.print(
            f"  [dim]Skipping {_depth_list(plan.dropped_depths)} in the depth pass: depth plus "
            f"pp and tg does not fit the {plan.context_window:,}-token context window.[/]"
        )


def _print_pass_estimate(
    console: Console, plan: PerfPlan, perf_pass: PerfPass, samples: list[ThroughputSample]
) -> None:
    if (speeds := depth0_speeds(samples)) is None:
        console.print(
            "  [dim]No single-stream depth-0 result, so no runtime estimate for the depth pass.[/]"
        )
        return
    pp_tps, tg_tps = speeds
    secs = estimate_pass_seconds(
        perf_pass, pp=plan.pp, tg=plan.tg, runs=plan.runs, pp_tps=pp_tps, tg_tps=tg_tps
    )
    console.print(
        f"  [bold]⏱ Depth pass estimate: at least {format_duration(secs)}.[/] "
        f"[dim]{len(perf_pass.depths)} depths x {plan.runs + 1} runs each, the discarded "
        f"warm-up included, at the depth-0 speeds of {pp_tps:,.0f} pp t/s and "
        f"{tg_tps:,.1f} tg t/s. Both slow down as depth grows, so expect longer.[/]"
    )


def _unfinished_pass_samples(plan: PerfPlan, perf_pass: PerfPass) -> list[ThroughputSample]:
    from tool_eval_bench.runner.throughput import ThroughputSample

    return [
        ThroughputSample(
            pp_tokens=plan.pp,
            tg_tokens=plan.tg,
            depth=depth,
            concurrency=level,
            requested_pp=plan.pp,
            requested_depth=depth,
            calibration_confidence="llama-benchy",
            error=f"pp{plan.pp} tg{plan.tg} @ d{depth} c{level}: not measured, llama-benchy stopped before this cell finished",
        )
        for depth in perf_pass.depths
        for level in perf_pass.concurrency
    ]


def _perf_notice(console: Console, markup: str) -> None:
    if isinstance(console, HeadlessConsole):
        logger.warning("%s", " ".join(Text.from_markup(markup).plain.split()))
    else:
        console.print(markup)


def _run_perf_plan(target: _Target, plan: PerfPlan) -> _PerfSweep:
    """Run every pass of *plan*, aborting or degrading gracefully on failed passes."""
    args, console = target.args, target.console
    _announce_perf_plan(console, plan)
    tokenizer = getattr(args, "tokenizer", None)
    if len(plan.passes) > 1:
        tokenizer = _perf._resolve_benchy_tokenizer(
            console,
            target.model,
            target.display_name,
            target.base_url,
            tokenizer,
            api_key=target.api_key,
            probe_cache=target.probe_cache,
        )
    samples: list[ThroughputSample] = []
    for index, perf_pass in enumerate(plan.passes):
        if index > 0:
            if not any(not s.error for s in samples):
                _perf_notice(
                    console,
                    "  [yellow]Skipping the depth pass: the first pass has no successful cell.[/]",
                )
                return _PerfSweep(samples, plan.first_passes(index), outcome=SweepOutcome.DEGRADED)
            _print_pass_estimate(console, plan, perf_pass, samples)
        try:
            samples.extend(
                _perf.run_llama_benchy(
                    console,
                    target.model,
                    target.display_name,
                    target.base_url,
                    target.api_key,
                    pp=[plan.pp],
                    tg=[plan.tg],
                    depths=list(perf_pass.depths),
                    concurrency_levels=list(perf_pass.concurrency),
                    runs=plan.runs,
                    latency_mode=args.benchy_latency_mode,
                    skip_coherence=True,
                    extra_args=_benchy_extra_args(args),
                    skip_warmup=False,
                    tokenizer=tokenizer,
                    backend=target.backend,
                    enable_prefix_caching=perf_pass.prefix_caching,
                    title=f"pass {index + 1}/{len(plan.passes)}" if len(plan.passes) > 1 else None,
                    probe_cache=target.probe_cache,
                )
            )
        except PerfPassFailed as failure:
            if index == 0 and (failure.interrupted or not _modes.has_downstream_after_perf(args)):
                report_run_failed(console, failure.markup)
                sys.exit(1)
            unfinished = _unfinished_pass_samples(plan, perf_pass)
            reason = "" if failure.interrupted else f"{failure.markup.strip()}\n"
            msg = (
                f"{reason}  [yellow]⚠ Throughput pass stopped. Counting its {len(unfinished)} cell(s) as failed and continuing.[/]"
                if index == 0
                else f"{reason}  [yellow]⚠ Pass {index + 1} stopped. Keeping the earlier passes and counting its {len(unfinished)} cell(s) as failed.[/]"
            )
            _perf_notice(console, msg)
            samples.extend(unfinished)
            return _PerfSweep(
                samples,
                plan.first_passes(index + 1),
                outcome=SweepOutcome.INTERRUPTED if failure.interrupted else SweepOutcome.DEGRADED,
            )
    return _PerfSweep(samples, plan, outcome=SweepOutcome.COMPLETE)


def _save_throughput(target: _Target, throughput_samples: list[ThroughputSample]) -> int:
    """Persist a standalone throughput sweep and return its failed-cell count."""
    args, console, sweep = target.args, target.console, target.perf_sweep
    failed_count = failed_cell_count(throughput_samples)
    incomplete = sweep is not None and sweep.incomplete
    scores: dict[str, Any] = {"samples": len(throughput_samples)}
    if failed_count:
        scores.update(
            {"successful": sum(not s.error for s in throughput_samples), "failed": failed_count}
        )
    if incomplete:
        scores["incomplete"] = True
    scores["results"] = [s.to_result() for s in throughput_samples if not s.error]
    run_context = target.run_context
    run = ModeRun(
        run_type="perf",
        config=_throughput_config(target),
        scores=scores,
        status="failed" if failed_count or incomplete else "completed",
        unfingerprinted=("perf_preset",),
    )
    finalized = finalize_mode_run(
        run,
        _throughput_reports.throughput_report(
            target.display_name,
            throughput_samples,
            label=args.label,
            backend=target.backend,
            server=_redact_url(target.base_url),
            served_model=target.model,
            model_root=run_context.server_model_root if run_context is not None else None,
        ),
        run_context=run_context,
        output_dir=args.output_dir,
    )
    report_run_saved(console, run, finalized)
    console.print(f"\n  [dim]Report saved to {finalized.report_path}[/]\n")
    return failed_count


def _exit_if_throughput_failed(target: _Target, failed_count: int) -> None:
    if failed_count:
        report_run_failed(
            target.console, f"[bold red]Throughput benchmark failed in {failed_count} cell(s).[/]"
        )
        sys.exit(1)


def _run_throughput_mode(target: _Target) -> tuple[list, bool]:
    """Run the llama-benchy throughput sweep; return ``(samples, finished_cli)``."""
    args = target.args
    if not (args.perf or args.perf_only):
        return [], False
    sweep = _run_perf_plan(target, _perf_plan(target))
    target.perf_sweep = sweep
    args._perf_preset = sweep.plan.stored_preset
    args._perf_passes = _stored_passes(sweep.plan)
    args._perf_incomplete = sweep.incomplete
    if sweep.interrupted:
        _save_throughput(target, sweep.samples)
        skipped = (
            " The tool-call scenarios were not run."
            if not args.perf_only and _modes.scored_run_follows(args)
            else ""
        )
        report_run_failed(
            target.console,
            f"[bold red]Interrupted.[/] The finished throughput passes are saved.{skipped}",
        )
        sys.exit(1)
    if not args.perf_only:
        if sweep.failed_cells and _modes.scored_run_follows(args):
            state = ", the sweep is incomplete" if sweep.incomplete else ""
            _perf_notice(
                target.console,
                f"  [yellow]⚠ Throughput: {sweep.failed_cells} cell(s) failed{state}. The scored run records this under its throughput results.[/]",
            )
        return sweep.samples, False
    _exit_if_throughput_failed(target, _save_throughput(target, sweep.samples))
    return sweep.samples, True
