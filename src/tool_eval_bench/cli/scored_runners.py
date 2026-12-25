"""Scored tool-call scenario runners (live Rich, headless JSON, and plain text)."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import sqlite3
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.application import service as _service_mod
from tool_eval_bench.cli import commands as _commands
from tool_eval_bench.cli import display as _display_mod
from tool_eval_bench.cli import history as _history
from tool_eval_bench.cli import resume_mode as _resume_mode
from tool_eval_bench.cli import run_io as _run_io
from tool_eval_bench.cli.display import decision_audit_line
from tool_eval_bench.cli.headless import emit_run_failed
from tool_eval_bench.cli.held_out import HELD_OUT
from tool_eval_bench.cli.held_out import held_out_ids as _held_out_ids
from tool_eval_bench.cli.held_out import redact_run as _redact_run
from tool_eval_bench.cli.helpers import trial_safety_warnings as _trial_safety_warnings
from tool_eval_bench.cli.helpers import trials_safety_gate_failed as _trials_safety_gate_failed
from tool_eval_bench.cli.scored_run import _UNSET, ScoredRun, _UnsetType
from tool_eval_bench.cli.session_setup import _PerfSweep, _PressureFill, _Target
from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.domain.scenarios import (
    AuditPhase,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioResult,
    ScenarioStatus,
    scenario_report_metadata,
)
from tool_eval_bench.storage import reports as _reports_mod
from tool_eval_bench.utils.urls import redact_urls as _redact_urls

if TYPE_CHECKING:
    from tool_eval_bench.cli.resume_mode import ResumePlan
    from tool_eval_bench.domain.review import ReviewerSettings
    from tool_eval_bench.runner.throughput import ThroughputSample

logger = logging.getLogger("tool_eval_bench.cli.dispatch")

GREEN, YELLOW, RED, BOLD, DIM, RESET = (
    "\033[92m",
    "\033[93m",
    "\033[91m",
    "\033[1m",
    "\033[2m",
    "\033[0m",
)
STATUS_STYLE = {
    ScenarioStatus.PASS: f"{GREEN}✅ PASS{RESET}",
    ScenarioStatus.PARTIAL: f"{YELLOW}⚠️  PARTIAL{RESET}",
    ScenarioStatus.FAIL: f"{RED}❌ FAIL{RESET}",
}


def _plain_verdict(result: ScenarioResult, *, redact_held_out: bool = False) -> str:
    style = STATUS_STYLE.get(result.status, "?")
    cap = (
        " [turn cap]"
        if result.turn_budget_exceeded and result.status != ScenarioStatus.PASS
        else ""
    )
    summary = HELD_OUT if redact_held_out else result.summary
    return f"{style}  ({result.points}/2){cap} {DIM}{summary}{RESET}"


def _is_held_out(scenario: ScenarioDefinition) -> bool:
    return bool(getattr(scenario, "held_out", False))


async def _plain_on_start(
    scenario: ScenarioDefinition, idx: int, total: int, *, redact: bool = True
) -> None:
    title = HELD_OUT if redact and _is_held_out(scenario) else scenario.title
    print(f"  {DIM}[{idx + 1}/{total}]{RESET} {scenario.id} {title}... ", end="", flush=True)


async def _plain_on_result(
    scenario: ScenarioDefinition,
    result: ScenarioResult,
    idx: int,
    total: int,
    *,
    redact: bool = True,
) -> None:
    print(_plain_verdict(result, redact_held_out=redact and _is_held_out(scenario)))


async def _plain_on_parallel_result(
    scenario: ScenarioDefinition,
    result: ScenarioResult,
    done: int,
    total: int,
    *,
    redact: bool = True,
) -> None:
    # Parallel completions arrive out of order, so print the complete line on finish (#311).
    hide = redact and _is_held_out(scenario)
    title = HELD_OUT if hide else scenario.title
    print(
        f"  {DIM}[{done + 1}/{total}]{RESET} {scenario.id} {title}... "
        f"{_plain_verdict(result, redact_held_out=hide)}",
        flush=True,
    )


async def _plain_on_audit(
    scenario: ScenarioDefinition, result: ScenarioResult, phase: AuditPhase
) -> None:
    if (line := decision_audit_line(scenario.id, result, phase)) is not None:
        print(line.plain, flush=True)


def _report_model_label(
    display_name: str,
    args: argparse.Namespace,
    *,
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
) -> str:
    """The model a cross-trial summary names: the pair when a reviewer took part."""
    resolved = getattr(args, "_reviewer", None) if isinstance(reviewer, _UnsetType) else reviewer
    return f"{display_name} + reviewer {resolved.model}" if resolved is not None else display_name


def _score_stored_trial(
    result: dict[str, Any],
    args: argparse.Namespace,
    scenarios: list[ScenarioDefinition],
    *,
    resume_scenarios: list[ScenarioDefinition] | None | _UnsetType = _UNSET,
) -> ModelScoreSummary | None:
    """Score one finished trial using the same protocol definitions the service stored."""
    from tool_eval_bench.runner.orchestrator import score_results

    results = [
        ScenarioResult.from_dict(data)
        for data in result.get("scores", {}).get("scenario_results", [])
    ]
    if not results:
        return None
    known = {
        s.id: s for s in _commands.resolve_all_scenarios_for_ids([r.scenario_id for r in results])
    }
    protocol = (
        getattr(args, "_resume_scenarios", None)
        if isinstance(resume_scenarios, _UnsetType)
        else resume_scenarios
    )
    known.update({s.id: s for s in protocol or []})
    known.update({s.id: s for s in scenarios})
    raw_parallel = (
        (result.get("scores") or {}).get("parallel")
        or (result.get("config") or {}).get("concurrency")
        or getattr(args, "parallel", 1)
    )
    parallel = (
        raw_parallel if isinstance(raw_parallel, int) and not isinstance(raw_parallel, bool) else 1
    )
    return score_results(
        results,
        [known[r.scenario_id] for r in results],
        alpha=args.alpha,
        weight_by_difficulty=getattr(args, "weight_by_difficulty", False),
        parallel=parallel,
    )


def _resolve_diff_target(args: argparse.Namespace) -> str | None:
    """Resolve ``--diff`` before the run starts so ``latest`` does not compare with itself."""
    args._diff_target = None
    if not (diff := getattr(args, "diff", None)):
        return None
    if args.json:
        logger.warning("--diff prints a console table and is ignored with --json")
        return None
    if diff.lower() != "latest":
        args._diff_target = diff
        return diff
    from tool_eval_bench.application.run_queries import resolve_run

    try:
        resolved = resolve_run(diff, run_type="tool_eval", status="completed")
    except (sqlite3.Error, OSError) as exc:
        logger.warning("--diff skipped: could not read previous runs (%s)", exc)
        args.diff = None
        return None
    target = resolved[0] if resolved is not None else None
    args._diff_target = target
    return target


def _show_diff(
    console: Console,
    results: list[ScenarioResult],
    args: argparse.Namespace,
    *,
    diff_target: str | None | _UnsetType = _UNSET,
) -> None:
    """Print the ``--diff`` table against the run fixed by ``_resolve_diff_target``."""
    if not getattr(args, "diff", None):
        return
    target = (
        getattr(args, "_diff_target", None) if isinstance(diff_target, _UnsetType) else diff_target
    )
    if target is None:
        console.print("\n  [yellow]No previous runs found for comparison.[/]\n")
        return
    if ids := _held_out_ids(args):
        _history.print_diff(console, results, target, held_out_ids=ids)
    else:
        _history.print_diff(console, results, target)


def _print_trials_summary(console: Console, agg: dict) -> None:
    """Print aggregated trial statistics."""
    if not agg:
        return
    from rich.panel import Panel

    n, mean, std, ci, median = (
        agg["trials"],
        agg["final_score_mean"],
        agg["final_score_stddev"],
        agg["final_score_ci95"],
        agg["final_score_median"],
    )
    if mean is None:
        lines = [
            f"  [bold]Trials:[/]  {n}",
            "  [bold]Score:[/]   [yellow]Withheld[/] [dim](no gradable scenarios)[/]",
            "  [bold]Median:[/]  —",
            "  [bold]95% CI:[/]  —",
        ]
    else:
        lines = [
            f"  [bold]Trials:[/]  {n}",
            f"  [bold]Score:[/]   {mean:.1f} ± {0.0 if std is None else std:.1f} / 100",
            f"  [bold]Median:[/]  {median:.1f}" if median is not None else "  [bold]Median:[/]  —",
            f"  [bold]95% CI:[/]  [{ci[0]:.1f}, {ci[1]:.1f}]"
            if ci is not None
            else "  [bold]95% CI:[/]  — [dim](no spread between trials to measure)[/]",
        ]
    lines.append(
        f"  [bold]Points:[/]  {agg['total_points_mean']:.1f} ± {agg['total_points_stddev']:.1f}"
    )
    if "pass_at_k" in agg:
        gap = agg["reliability_gap"]
        lines.extend(
            [
                "",
                f"  [bold]Pass@{n}:[/]  {agg['pass_at_k']:.1f}%  [dim](capability ceiling)[/]",
                f"  [bold]Pass^{n}:[/]  {agg['pass_hat_k']:.1f}%  [dim](reliability floor)[/]",
            ]
        )
        if gap > 5:
            lines.append(
                f"  [bold yellow]⚠ Gap:[/]    {gap:.1f}pp  [dim](high variance — consistency issue)[/]"
            )
        elif gap > 0:
            lines.append(f"  [bold]Gap:[/]     {gap:.1f}pp")
    if cat_lines := [
        f"    {k} {cs['label']}: {cs['mean_percent']:.0f}% ± {cs['stddev_percent']:.1f}%"
        for k, cs in agg["per_category"].items()
        if cs["stddev_percent"] > 0
    ]:
        lines.extend(["", "  [bold]Categories with variance:[/]", *cat_lines])
    if unstable := [(sid, st) for sid, st in agg["per_scenario"].items() if st["stddev"] > 0]:
        lines.extend(
            [
                "",
                f"  [bold yellow]⚡ {len(unstable)} unstable scenario(s):[/]",
                *(
                    f"    {sid}: {st['mean']:.1f} ± {st['stddev']:.1f}  [dim]({','.join(str(p) for p in st['points'])})[/]"
                    for sid, st in unstable
                ),
            ]
        )
    console.print(
        Panel(
            "\n".join(lines) + "\n",
            title="[bold]📊 Trial Statistics[/]",
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )
    console.print()


def _write_trials_summary_report(
    console: Console,
    *,
    run_id_base: str,
    display_name: str,
    args: argparse.Namespace,
    summaries: list[ModelScoreSummary],
    agg: dict[str, Any],
    throughput_samples: list | None,
    report_paths: list[str],
    run_context: Any | None,
    scenarios: list[ScenarioDefinition],
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
    resume_scenarios: list[ScenarioDefinition] | None | _UnsetType = _UNSET,
) -> None:
    """Write and announce the consolidated multi-trial Markdown summary report."""
    if not agg or len(summaries) <= 1:
        return
    reporter = _reports_mod.MarkdownReporter(root=args.output_dir)
    protocol = (
        getattr(args, "_resume_scenarios", None)
        if isinstance(resume_scenarios, _UnsetType)
        else resume_scenarios
    )
    protocol_scenarios = protocol or scenarios
    summary_path = reporter.write_summary_report(
        run_id=run_id_base,
        model=_report_model_label(display_name, args, reviewer=reviewer),
        summaries=summaries,
        agg=agg,
        throughput_samples=throughput_samples,
        report_paths=report_paths,
        run_context=run_context,
        scenario_metadata=scenario_report_metadata(protocol_scenarios),
        scenario_packs=_commands.pack_attestations(args),
    )
    console.print(f"  [dim]📊 Summary report: {escape(str(summary_path))}[/]\n")


def _close_service(service: Any) -> None:
    if callable(close := getattr(service, "close", None)):
        close()
    elif callable(repo_close := getattr(getattr(service, "repo", None), "close", None)):
        repo_close()


def _report_json_exception(exc: Exception, *, json_file: str | None) -> NoReturn:
    """Emit the ``--json`` error envelope and ``run_failed`` event, then exit 1."""
    message = _redact_urls(str(exc))
    try:
        _run_io.emit_json_output({"error": message}, json_file=json_file, failed=True)
    except Exception as write_exc:
        message = f"{message} (and the --json-file could not be written: {write_exc})"
    emit_run_failed(message)
    sys.exit(1)


def _finalize_multi_trial_console(
    console: Console,
    results: list[dict[str, Any]],
    args: argparse.Namespace,
    scenarios: list[ScenarioDefinition],
    *,
    display_name: str,
    throughput_samples: list | None,
    run_context: Any | None,
    summaries: list[ModelScoreSummary] | None = None,
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
    resume_scenarios: list[ScenarioDefinition] | None | _UnsetType = _UNSET,
) -> None:
    """Aggregate, print, and report statistics when multiple scored trials ran."""
    if max(1, args.trials) <= 1:
        return
    if summaries is None:
        scored = (
            _score_stored_trial(r, args, scenarios, resume_scenarios=resume_scenarios)
            for r in results
        )
        summaries = [s for s in scored if s is not None]
    agg = _run_io.aggregate_trials(summaries) if summaries else {}
    _print_trials_summary(console, agg)
    _write_trials_summary_report(
        console,
        run_id_base=results[0].get("run_id", "summary") if results else "summary",
        display_name=display_name,
        args=args,
        summaries=summaries,
        agg=agg,
        throughput_samples=throughput_samples,
        report_paths=[str(r["report_path"]) for r in results if r.get("report_path")],
        run_context=run_context,
        scenarios=scenarios,
        reviewer=reviewer,
        resume_scenarios=resume_scenarios,
    )


@dataclass(frozen=True, slots=True)
class _TrialSpec:
    model: str
    backend: str
    base_url: str
    api_key: str | None
    wire_format: str = "openai"
    throughput_samples: list | None = None
    extra_params: dict[str, Any] | None = None
    context_pressure_messages: list[ChatMessage] | None = None
    context_pressure_config: dict | None = None
    run_context: Any | None = None
    extra_headers: Mapping[str, str] | None | _UnsetType = _UNSET
    session_header: str | None | _UnsetType = _UNSET
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET
    resume_plan: ResumePlan | None | _UnsetType = _UNSET
    perf_sweep: _PerfSweep | None | _UnsetType = _UNSET


def _execute_scored_trials(
    service: Any,
    args: argparse.Namespace,
    spec: _TrialSpec,
    first_callbacks: Callable[[ScoredRun, list[ScenarioDefinition]], dict[str, Any]],
    *,
    console: Console | None = None,
    later_callbacks: Callable[[ScoredRun, list[ScenarioDefinition]], dict[str, Any]] | None = None,
    on_first_complete: Callable[[dict[str, Any], list[ScenarioDefinition]], Awaitable[None]]
    | None = None,
    before_later_trial: Callable[[int, int], None] | None = None,
    on_later_complete: Callable[[dict[str, Any], list[ScenarioDefinition]], None] | None = None,
    on_interrupt: Callable[[], None] | None = None,
    on_error: Callable[[Exception], None] | None = None,
    exit_on_error: bool = True,
    collected_results: list[dict[str, Any]] | None = None,
) -> tuple[list[ScenarioDefinition], list[dict[str, Any]]]:
    """Execute trials 1..N in one event loop with shared lifecycle and error handling."""
    trials = max(1, args.trials)
    results: list[dict[str, Any]] = collected_results if collected_results is not None else []
    scenarios: list[ScenarioDefinition] = []
    typed_plan = None if isinstance(spec.resume_plan, _UnsetType) else spec.resume_plan

    async def _invoke(req: ScoredRun, callbacks: dict[str, Any]) -> dict[str, Any]:
        allow_running = (
            typed_plan.allow_running_claim
            if typed_plan is not None
            else bool(getattr(args, "_resume_allow_running_claim", False))
        )
        extra = {"allow_running_claim": True} if req.resume_run_id and allow_running else {}
        return await service.run_benchmark(
            **req.service_kwargs(),
            throughput_samples=spec.throughput_samples or [],
            **extra,
            **callbacks,
        )

    async def _run_loop() -> None:
        nonlocal scenarios
        scenarios = _resume_mode._execution_scenarios(args, typed_plan)
        req = ScoredRun.from_args(
            args,
            model=spec.model,
            backend=spec.backend,
            base_url=spec.base_url,
            api_key=spec.api_key,
            wire_format=spec.wire_format,
            scenarios=scenarios,
            extra_params=spec.extra_params,
            scenario_packs=_commands.pack_attestations(args),
            context_pressure_messages=spec.context_pressure_messages,
            context_pressure_config=spec.context_pressure_config,
            run_context=spec.run_context,
            extra_headers=spec.extra_headers,
            session_header=spec.session_header,
            reviewer=spec.reviewer,
            resume_plan=spec.resume_plan,
            perf_sweep=spec.perf_sweep,
        )
        first = await _invoke(req, first_callbacks(req, scenarios))
        results.append(first)
        if on_first_complete is not None:
            await on_first_complete(first, scenarios)
        if trials > 1:
            later, later_cb = req.later_trial(), (later_callbacks or first_callbacks)
            for trial_num in range(2, trials + 1):
                if before_later_trial is not None:
                    before_later_trial(trial_num, trials)
                res = await _invoke(later, later_cb(later, scenarios))
                results.append(res)
                if on_later_complete is not None:
                    on_later_complete(res, scenarios)

    try:
        asyncio.run(_run_loop())
    except KeyboardInterrupt:
        if on_interrupt is not None:
            on_interrupt()
        elif exit_on_error and console is not None:
            console.print("\n[bold red]Interrupted.[/]")
        if exit_on_error:
            sys.exit(1)
        raise
    except Exception as exc:
        if on_error is not None:
            on_error(exc)
        elif exit_on_error and console is not None:
            _print_console_error(console, args, exc)
        if exit_on_error:
            sys.exit(1)
        raise
    return scenarios, results


@dataclass(frozen=True, slots=True)
class CellTrialRun:
    """Result bundle returned by :func:`run_scored_trials_for_cell`."""

    scenarios: list[ScenarioDefinition]
    trial_results: list[dict[str, Any]]
    summaries: list[ModelScoreSummary]
    agg: dict[str, Any]
    summary_report_path: str | None


def run_scored_trials_for_cell(
    service: Any,
    console: Console,
    *,
    model: str,
    display_name: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    wire_format: str,
    args: argparse.Namespace,
    extra_params: dict[str, Any] | None = None,
    run_context: Any | None = None,
    collected_results: list[dict[str, Any]] | None = None,
) -> CellTrialRun:
    """Execute trials 1..N for one matrix cell without calling ``sys.exit``.

    Re-raises exceptions and ``KeyboardInterrupt`` so the matrix loop controls
    per-cell error isolation and partial-sweep reporting.
    """
    unredacted = bool(getattr(args, "include_held_out", False))
    if args.json:
        on_start = (
            _run_io.stderr_progress_start_unredacted
            if unredacted
            else _run_io.stderr_progress_start
        )

        def _callbacks(_req: ScoredRun, _s: list[ScenarioDefinition]) -> dict[str, Any]:
            return {
                "on_scenario_start": on_start,
                "on_scenario_result": _run_io.stderr_progress_result,
            }

        before_later = None
    else:

        def _cb(fn: Any) -> Any:
            return functools.partial(fn, redact=False) if unredacted else fn

        def _callbacks(_req: ScoredRun, _s: list[ScenarioDefinition]) -> dict[str, Any]:
            if args.parallel > 1:
                return {"on_scenario_result": _cb(_plain_on_parallel_result)}
            return {
                "on_scenario_start": _cb(_plain_on_start),
                "on_scenario_result": _cb(_plain_on_result),
            }

        before_later = lambda t, n: console.print(f"\n[dim]  --- Trial {t}/{n} ---[/]\n")  # noqa: E731

    spec = _TrialSpec(
        model=model,
        backend=backend,
        base_url=base_url,
        api_key=api_key,
        wire_format=wire_format,
        extra_params=extra_params,
        run_context=run_context,
    )
    resolved, trial_results = _execute_scored_trials(
        service,
        args,
        spec,
        _callbacks,
        console=console,
        before_later_trial=before_later,
        exit_on_error=False,
        collected_results=collected_results,
    )
    summaries = [
        s for s in (_score_stored_trial(r, args, resolved) for r in trial_results) if s is not None
    ]
    agg = _run_io.aggregate_trials(summaries) if len(summaries) > 1 else {}
    summary_report_path: str | None = None
    if agg and len(summaries) > 1:
        reporter = _reports_mod.MarkdownReporter(root=args.output_dir)
        summary_path = reporter.write_summary_report(
            run_id=trial_results[0].get("run_id", "summary"),
            model=_report_model_label(display_name, args),
            summaries=summaries,
            agg=agg,
            report_paths=[str(r["report_path"]) for r in trial_results if r.get("report_path")],
            run_context=run_context,
            scenario_metadata=scenario_report_metadata(resolved),
            scenario_packs=_commands.pack_attestations(args),
        )
        summary_report_path = str(summary_path)
    return CellTrialRun(
        scenarios=resolved,
        trial_results=trial_results,
        summaries=summaries,
        agg=agg,
        summary_report_path=summary_report_path,
    )


def _print_console_error(console: Console, args: argparse.Namespace, exc: Exception) -> None:
    detail = _redact_urls(str(exc)) if args.redact_url else str(exc)
    console.print(f"\n[bold red]Error: {escape(detail)}[/]")


def _run_scored_mode(
    target: _Target, throughput_samples: list[ThroughputSample], pressure: _PressureFill | None
) -> None:
    """Run the tool-call scenarios through the live, JSON, or plain runner."""
    args, console = target.args, target.console
    service: Any = None
    try:
        try:
            service = _service_mod.BenchmarkService(
                reporter=_reports_mod.MarkdownReporter(root=args.output_dir)
            )
            if target.resume_plan is None and not getattr(args, "_resume_planned", False):
                _resume_mode._plan_resume(target, pressure)
            diff_target = _resolve_diff_target(args)
        except Exception as exc:
            if args.json:
                _report_json_exception(exc, json_file=getattr(args, "json_file", None))
            raise
        if (trials := max(1, args.trials)) > 1 and not args.json:
            console.print(f"[dim]  Running {trials} trials for statistical measurement…[/]\n")
        extra_headers: Mapping[str, str] | None | _UnsetType = (
            target.request_headers
            if target.request_headers or not hasattr(args, "_request_headers")
            else _UNSET
        )
        session_header: str | None | _UnsetType = (
            target.session_header
            if target.session_header is not None or not hasattr(args, "_session_header")
            else _UNSET
        )
        reviewer: ReviewerSettings | None | _UnsetType = (
            target.reviewer
            if target.reviewer is not None or not hasattr(args, "_reviewer")
            else _UNSET
        )
        resume_plan: ResumePlan | None | _UnsetType = (
            target.resume_plan if target.resume_plan is not None else _UNSET
        )
        perf_sweep: _PerfSweep | None | _UnsetType = (
            target.perf_sweep if target.perf_sweep is not None else _UNSET
        )
        common: dict[str, Any] = {
            "throughput_samples": throughput_samples,
            "extra_params": target.extra_params or None,
            "context_pressure_messages": pressure.messages if pressure is not None else None,
            "context_pressure_config": pressure.config if pressure is not None else None,
            "run_context": target.run_context,
            "wire_format": target.wire_format,
            "extra_headers": extra_headers,
            "session_header": session_header,
            "reviewer": reviewer,
            "resume_plan": resume_plan,
            "perf_sweep": perf_sweep,
        }
        if args.json:
            _run_json(
                service,
                target.model,
                target.backend,
                target.base_url,
                target.api_key,
                args,
                **common,
            )
        else:
            runner = _run_plain if args.no_live else _run_with_live_display
            runner(
                service,
                console,
                target.model,
                target.display_name,
                target.backend,
                target.base_url,
                target.api_key,
                args,
                display_url=target.display_url,
                diff_target=diff_target,
                **common,
            )
    finally:
        if service is not None:
            _close_service(service)


def _run_with_live_display(
    service: Any,
    console: Console,
    model: str,
    display_name: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    throughput_samples: list | None = None,
    extra_params: dict[str, Any] | None = None,
    context_pressure_messages: list[ChatMessage] | None = None,
    context_pressure_config: dict | None = None,
    display_url: str | None = None,
    run_context: Any | None = None,
    wire_format: str = "openai",
    extra_headers: Mapping[str, str] | None | _UnsetType = _UNSET,
    session_header: str | None | _UnsetType = _UNSET,
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
    resume_plan: ResumePlan | None | _UnsetType = _UNSET,
    perf_sweep: _PerfSweep | None | _UnsetType = _UNSET,
    diff_target: str | None | _UnsetType = _UNSET,
) -> None:
    """Run with Rich live display — the default visual mode."""
    from tool_eval_bench.runner.orchestrator import score_results

    typed_plan = None if isinstance(resume_plan, _UnsetType) else resume_plan
    resume_scenarios: list[ScenarioDefinition] | None | _UnsetType = (
        typed_plan.scenarios if typed_plan is not None else _UNSET
    )
    has_prior_results = (
        bool(typed_plan.prior_results)
        if typed_plan is not None
        else bool(getattr(args, "_resume_prior_results", None))
    )
    scenarios = _resume_mode._execution_scenarios(args, typed_plan)
    resolved_reviewer = (
        getattr(args, "_reviewer", None) if isinstance(reviewer, _UnsetType) else reviewer
    )
    display = _display_mod.BenchmarkDisplay(
        display_name,
        backend,
        display_url or base_url,
        scenarios,
        run_context=run_context,
        reviewer_model=resolved_reviewer.model if resolved_reviewer is not None else None,
        redact_held_out=not getattr(args, "include_held_out", False),
    )
    display.start()
    all_summaries: list[ModelScoreSummary] = []

    def _first_callbacks(req: ScoredRun, _s: list[ScenarioDefinition]) -> dict[str, Any]:
        cbs: dict[str, Any] = {
            "on_scenario_start": display.on_scenario_start,
            "on_scenario_result": display.on_scenario_result,
            "rate_limit_observer": display.on_rate_limit,
        }
        if req.audits_answers:
            cbs["on_scenario_audit"] = display.on_scenario_audit
        return cbs

    def _later_callbacks(req: ScoredRun, _s: list[ScenarioDefinition]) -> dict[str, Any]:
        return {"on_scenario_audit": display.on_scenario_audit} if req.audits_answers else {}

    async def _on_first(result: dict[str, Any], scens: list[ScenarioDefinition]) -> None:
        merged = (
            _score_stored_trial(result, args, scens, resume_scenarios=resume_scenarios)
            if has_prior_results
            else None
        )
        if merged is not None:
            all_summaries.append(merged)
            display.set_finished(merged, throughput_samples=throughput_samples)
            _show_diff(console, merged.scenario_results, args, diff_target=diff_target)
        elif all_results := [display.results[s.id] for s in scens if s.id in display.results]:
            summary = score_results(
                all_results,
                scens,
                alpha=args.alpha,
                weight_by_difficulty=getattr(args, "weight_by_difficulty", False),
                parallel=getattr(args, "parallel", 1),
            )
            all_summaries.append(summary)
            display.set_finished(summary, throughput_samples=throughput_samples)
            _show_diff(console, all_results, args, diff_target=diff_target)
        else:
            display.stop()
        if report_path := result.get("report_path"):
            console.print(f"\n  [dim]📄 Full report: {escape(str(report_path))}[/]\n")

    def _on_later(trial_result: dict[str, Any], scens: list[ScenarioDefinition]) -> None:
        if (
            ts := _score_stored_trial(trial_result, args, scens, resume_scenarios=resume_scenarios)
        ) is None:
            return
        all_summaries.append(ts)
        console.print(
            "[bold yellow]Withheld[/]"
            if ts.final_score is None
            else f"[bold]{ts.final_score}[/]/100"
        )

    def _on_interrupt() -> None:
        display.stop()
        console.print("\n[bold red]Interrupted.[/]")

    def _on_error(exc: Exception) -> None:
        display.stop()
        console.print(
            f"\n[bold red]Error: {escape(_redact_urls(str(exc)) if args.redact_url else str(exc))}[/]"
        )

    spec = _TrialSpec(
        model,
        backend,
        base_url,
        api_key,
        wire_format,
        throughput_samples,
        extra_params,
        context_pressure_messages,
        context_pressure_config,
        run_context,
        extra_headers=extra_headers,
        session_header=session_header,
        reviewer=reviewer,
        resume_plan=resume_plan,
        perf_sweep=perf_sweep,
    )
    _, trial_results = _execute_scored_trials(
        service,
        args,
        spec,
        _first_callbacks,
        console=console,
        later_callbacks=_later_callbacks,
        on_first_complete=_on_first,
        before_later_trial=lambda t, n: console.print(
            f"  [dim]Running trial {t}/{n}\u2026[/]", end=" "
        ),
        on_later_complete=_on_later,
        on_interrupt=_on_interrupt,
        on_error=_on_error,
    )
    # Aggregation and the summary report can fail after every trial ran; report
    # that through the same redacted ``Error:`` line instead of a traceback.
    try:
        _finalize_multi_trial_console(
            console,
            trial_results,
            args,
            scenarios,
            display_name=display_name,
            throughput_samples=throughput_samples,
            run_context=run_context,
            summaries=all_summaries,
            reviewer=reviewer,
            resume_scenarios=resume_scenarios,
        )
    except Exception as exc:
        _on_error(exc)
        sys.exit(1)
    if _trials_safety_gate_failed(args, trial_results):
        raise SystemExit(2)


def _run_json(
    service: Any,
    model: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    throughput_samples: list | None = None,
    extra_params: dict[str, Any] | None = None,
    context_pressure_messages: list[ChatMessage] | None = None,
    context_pressure_config: dict | None = None,
    run_context: Any | None = None,
    wire_format: str = "openai",
    extra_headers: Mapping[str, str] | None | _UnsetType = _UNSET,
    session_header: str | None | _UnsetType = _UNSET,
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
    resume_plan: ResumePlan | None | _UnsetType = _UNSET,
    perf_sweep: _PerfSweep | None | _UnsetType = _UNSET,
) -> None:
    """Run and output raw JSON (with optional JSONL progress on stderr)."""
    json_file = getattr(args, "json_file", None)
    typed_plan = None if isinstance(resume_plan, _UnsetType) else resume_plan
    resume_scenarios: list[ScenarioDefinition] | None | _UnsetType = (
        typed_plan.scenarios if typed_plan is not None else _UNSET
    )
    on_start = (
        _run_io.stderr_progress_start_unredacted
        if getattr(args, "include_held_out", False)
        else _run_io.stderr_progress_start
    )
    spec = _TrialSpec(
        model,
        backend,
        base_url,
        api_key,
        wire_format,
        throughput_samples,
        extra_params,
        context_pressure_messages,
        context_pressure_config,
        run_context,
        extra_headers=extra_headers,
        session_header=session_header,
        reviewer=reviewer,
        resume_plan=resume_plan,
        perf_sweep=perf_sweep,
    )
    resolved, results = _execute_scored_trials(
        service,
        args,
        spec,
        lambda _r, _s: {
            "on_scenario_start": on_start,
            "on_scenario_result": _run_io.stderr_progress_result,
            "on_scenario_audit": _run_io.stderr_progress_audit,
        },
        on_interrupt=lambda: emit_run_failed("interrupted"),
        on_error=lambda exc: _report_json_exception(exc, json_file=json_file),
    )
    held_out = _held_out_ids(args)
    if len(results) == 1:
        _run_io.emit_json_output(_redact_run(results[0], held_out), json_file=json_file)
    else:
        summaries = [
            s
            for s in (
                _score_stored_trial(r, args, resolved, resume_scenarios=resume_scenarios)
                for r in results
            )
            if s is not None
        ]
        output = results[-1]
        if summaries and (agg := _run_io.aggregate_trials(summaries)):
            output["trial_statistics"] = agg
        union = _trial_safety_warnings(results)
        output["safety_warnings"] = union
        output["safety_gate"] = {"passed": not union, "warnings": union}
        _run_io.emit_json_output(_redact_run(output, held_out), json_file=json_file)
    if _trials_safety_gate_failed(args, results):
        raise SystemExit(2)


def _run_plain(
    service: Any,
    console: Console,
    model: str,
    display_name: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    throughput_samples: list | None = None,
    extra_params: dict[str, Any] | None = None,
    context_pressure_messages: list[ChatMessage] | None = None,
    context_pressure_config: dict | None = None,
    display_url: str | None = None,
    run_context: Any | None = None,
    wire_format: str = "openai",
    extra_headers: Mapping[str, str] | None | _UnsetType = _UNSET,
    session_header: str | None | _UnsetType = _UNSET,
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
    resume_plan: ResumePlan | None | _UnsetType = _UNSET,
    perf_sweep: _PerfSweep | None | _UnsetType = _UNSET,
    diff_target: str | None | _UnsetType = _UNSET,
) -> None:
    """Run with simple line-by-line output."""
    console.print(f"\n[bold]Tool-Call Benchmark[/] — {escape(display_name)}")
    console.print(
        f"[dim]  Backend: {escape(backend)}  |  Server: {escape(str(display_url or base_url))}[/]\n"
    )
    started = time.time()
    unredacted = bool(getattr(args, "include_held_out", False))
    typed_plan = None if isinstance(resume_plan, _UnsetType) else resume_plan
    resume_scenarios: list[ScenarioDefinition] | None | _UnsetType = (
        typed_plan.scenarios if typed_plan is not None else _UNSET
    )

    def _cb(fn: Any) -> Any:
        return functools.partial(fn, redact=False) if unredacted else fn

    def _callbacks(req: ScoredRun, _s: list[ScenarioDefinition]) -> dict[str, Any]:
        cbs: dict[str, Any] = {"on_scenario_audit": _plain_on_audit} if req.audits_answers else {}
        if args.parallel > 1:
            cbs["on_scenario_result"] = _cb(_plain_on_parallel_result)
        else:
            cbs["on_scenario_start"], cbs["on_scenario_result"] = (
                _cb(_plain_on_start),
                _cb(_plain_on_result),
            )
        return cbs

    spec = _TrialSpec(
        model,
        backend,
        base_url,
        api_key,
        wire_format,
        throughput_samples,
        extra_params,
        context_pressure_messages,
        context_pressure_config,
        run_context,
        extra_headers=extra_headers,
        session_header=session_header,
        reviewer=reviewer,
        resume_plan=resume_plan,
        perf_sweep=perf_sweep,
    )
    resolved, all_results = _execute_scored_trials(
        service,
        args,
        spec,
        _callbacks,
        console=console,
        before_later_trial=lambda t, n: console.print(f"\n[dim]  --- Trial {t}/{n} ---[/]\n"),
    )
    scores = all_results[-1].get("scores", {})
    final_score = scores.get("final_score")
    console.print(
        f"\n[bold]Score: {'Withheld' if final_score is None else f'{final_score} / 100'}  — {scores.get('rating', '')}[/]"
    )
    if scores.get("weighted_score") is not None:
        console.print(
            f"[bold]Weighted Score: {scores['weighted_score']} / 100[/]  [dim](difficulty-weighted)[/]"
        )
    if excluded := (scores.get("excluded_scenarios") or []):
        console.print(
            f"[yellow]{len(excluded)} scenario(s) excluded from scoring: "
            f"{escape(', '.join(excluded))}; completion rate {scores.get('completion_rate', 100.0)}%[/]"
        )
    console.print(f"[dim]Completed in {time.time() - started:.1f}s[/]\n")
    if getattr(args, "diff", None):
        _show_diff(
            console,
            [ScenarioResult.from_dict(r) for r in scores.get("scenario_results") or []],
            args,
            diff_target=diff_target,
        )
    try:
        _finalize_multi_trial_console(
            console,
            all_results,
            args,
            resolved,
            display_name=display_name,
            throughput_samples=throughput_samples,
            run_context=run_context,
            reviewer=reviewer,
            resume_scenarios=resume_scenarios,
        )
    except Exception as exc:
        _print_console_error(console, args, exc)
        sys.exit(1)
    if _trials_safety_gate_failed(args, all_results):
        raise SystemExit(2)
