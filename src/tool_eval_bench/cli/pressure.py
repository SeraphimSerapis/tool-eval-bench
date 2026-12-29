"""Context-pressure sweep runner for the CLI."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import sys
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from tool_eval_bench.adapters import factory as _factory
from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.application.mode_runs import ModeRun, finalize_mode_run
from tool_eval_bench.cli.commands import pack_attestations, resolve_scenarios
from tool_eval_bench.cli.headless import report_run_failed, report_run_saved
from tool_eval_bench.cli.helpers import (
    adapter_options,
    detect_effective_context_size,
    parse_sweep_range,
    redact_url,
    scaled_timeout_for_tokens,
)
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import scenario_report_metadata
from tool_eval_bench.runner import orchestrator as _orchestrator
from tool_eval_bench.storage.reports.pressure import pressure_sweep_report
from tool_eval_bench.utils.urls import redact_urls

logger = logging.getLogger(__name__)

_STATUS_EMOJI = {"pass": "✅", "partial": "⚠️ ", "fail": "❌"}
_EXCLUDED_EMOJI = "➖"


class _PressureLevelKind(StrEnum):
    """Execution classification for one context-pressure sweep level."""

    SCORED = "scored"
    UNSCORED = "unscored"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class _PressureLevelOutcome:
    """Typed outcome of executing one context-pressure sweep level."""

    ratio: float
    level_kind: _PressureLevelKind
    results: dict[str, str]
    scenario_results: list[dict[str, Any]]
    score_pct: float | None
    pass_count: int
    fill_tokens: int
    excluded_count: int
    excluded_scenarios: list[str]
    error: str | None = None
    fill_tokens_estimated: bool = False

    def __post_init__(self) -> None:
        if self.level_kind is _PressureLevelKind.SCORED and self.score_pct is None:
            raise ValueError("scored pressure level requires a numeric score_pct")
        if self.level_kind is not _PressureLevelKind.SCORED and self.score_pct is not None:
            raise ValueError("unscored or errored pressure level must have score_pct=None")
        if self.level_kind is _PressureLevelKind.ERROR and self.error is None:
            raise ValueError("errored pressure level requires an error message")
        if self.level_kind is not _PressureLevelKind.ERROR and self.error is not None:
            raise ValueError("only errored pressure levels may set error")

    @property
    def is_scored(self) -> bool:
        return self.level_kind is _PressureLevelKind.SCORED

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ratio": self.ratio,
            "results": self.results,
            "scenario_results": self.scenario_results,
            "score_pct": self.score_pct,
            "pass_count": self.pass_count,
            "fill_tokens": self.fill_tokens,
            "excluded_count": self.excluded_count,
            "excluded_scenarios": self.excluded_scenarios,
        }
        if self.error is not None:
            data["error"] = self.error
        if self.fill_tokens_estimated:
            data["fill_tokens_estimated"] = True
        return data


@dataclass
class _SweepStopTracker:
    """Early-stop counter for context-pressure sweeps.

    By design (see ``docs/context-pressure.md``), unscored and errored levels
    advance ``consecutive_unscored`` without resetting ``consecutive_all_fail``:
    an infrastructure outage between two all-fail scored levels must not erase
    the all-fail streak.
    """

    consecutive_all_fail: int = 0
    consecutive_unscored: int = 0

    def record(self, level: _PressureLevelOutcome) -> str | None:
        if level.is_scored:
            self.consecutive_unscored = 0
            self.consecutive_all_fail = (
                self.consecutive_all_fail + 1 if level.pass_count == 0 else 0
            )
        else:
            # Intentionally preserve consecutive_all_fail across unscored/errored levels.
            self.consecutive_unscored += 1
        if self.consecutive_all_fail >= 2:
            return "2 consecutive all-fail levels"
        if self.consecutive_unscored >= 2:
            return "2 consecutive levels with nothing scored"
        return None


@dataclass(frozen=True, slots=True)
class _BreakingPointResult:
    """Summary metrics derived from executed context-pressure sweep levels."""

    breaking_point: float | None
    first_degradation: float | None
    lower_bound: bool


def _emoji_row(scenario_ids: list[str], excluded: set[str], results_map: dict[str, str]) -> str:
    return "  ".join(
        _EXCLUDED_EMOJI
        if sid in excluded
        else _STATUS_EMOJI.get(results_map.get(sid, "fail"), "❌")
        for sid in scenario_ids
    )


async def _run_pressure_level(adapter: Any, run_scenarios: Any, **kwargs: Any) -> Any:
    """Run one sweep level and always release its adapter."""
    try:
        return await run_scenarios(adapter, **kwargs)
    finally:
        if callable(aclose := getattr(adapter, "aclose", None)):
            await aclose()


async def _execute_pressure_level(
    console: Console,
    *,
    level_idx: int,
    total_levels: int,
    ratio: float,
    context_size: int,
    model: str,
    base_url: str,
    api_key: str | None,
    scenarios: list[Any],
    scenario_ids: list[str],
    args: argparse.Namespace,
    extra_params: dict[str, Any] | None,
    measure_client: Any,
    tokenize_available: list[bool],
    get_adapter: Any,
) -> _PressureLevelOutcome:
    from tool_eval_bench.runner.context_pressure import (
        ContextPressureConfig,
        build_pressure_messages,
        calibrate_pressure_messages,
        compute_fill_budget,
    )

    fill_tokens = compute_fill_budget(context_size, ratio)
    cfg = ContextPressureConfig(ratio=ratio, fill_tokens=fill_tokens, detected_context=context_size)
    level_seed = (args.seed + level_idx) if args.seed is not None else None
    msgs = build_pressure_messages(cfg, seed=level_seed)
    bar_filled = int((level_idx + 1) / total_levels * 20)
    prefix = (
        f"  [bold cyan]⚡[/] Sweep {level_idx + 1}/{total_levels}: [bold]{ratio:>4.0%}[/] pressure  "
        f"{'█' * bar_filled}{'░' * (20 - bar_filled)}  "
    )
    progress_printed = False
    estimated: list[bool] = []
    try:
        msgs, actual_fill = await calibrate_pressure_messages(
            msgs,
            fill_tokens,
            base_url,
            model,
            api_key,
            client_factory=HTTPMeasurementClient,
            seed=level_seed,
            on_estimated=functools.partial(estimated.append, True),
            client=measure_client,
            tokenize_available=tokenize_available,
        )

        logger.info(
            "Sweep %d/%d: ratio=%.4f fill_target=%d actual=%d delta=%+d msg_pairs=%d",
            level_idx + 1,
            total_levels,
            ratio,
            fill_tokens,
            actual_fill,
            actual_fill - fill_tokens,
            len(msgs) // 2,
        )
        effective_timeout = scaled_timeout_for_tokens(getattr(args, "timeout", 60.0), fill_tokens)
        console.print(prefix, end="")
        progress_printed = True

        adapter = get_adapter()
        summary = await _orchestrator.run_all_scenarios(
            adapter,
            model=model,
            base_url=base_url,
            api_key=api_key,
            scenarios=scenarios,
            temperature=0.0,
            timeout_seconds=effective_timeout,
            extra_params=extra_params,
            context_pressure_messages=msgs,
            system_prompt=getattr(args, "system_prompt", None),
        )
        results_map = {sr.scenario_id: sr.status.value for sr in summary.scenario_results}
        excluded = {
            sr.scenario_id for sr in summary.scenario_results if sr.is_infrastructure_failure
        }
        pass_count = sum(1 for st in results_map.values() if st == "pass")
        scored_total = len(scenarios) - len(excluded)
        score_pct: float | None = pass_count / scored_total * 100 if scored_total > 0 else None
        level_kind = _PressureLevelKind.SCORED if scored_total > 0 else _PressureLevelKind.UNSCORED
        score_text = f"{score_pct:.0f}%" if score_pct is not None else "n/a"
        excl_text = f"  [dim]({len(excluded)} excluded)[/]" if excluded else ""
        console.print(
            f"{_emoji_row(scenario_ids, excluded, results_map)}  [bold]{score_text}[/]{excl_text}"
        )
        return _PressureLevelOutcome(
            ratio=ratio,
            level_kind=level_kind,
            results=results_map,
            scenario_results=[r.to_dict() for r in summary.scenario_results],
            score_pct=score_pct,
            pass_count=pass_count,
            fill_tokens=fill_tokens,
            excluded_count=len(excluded),
            excluded_scenarios=[sid for sid in scenario_ids if sid in excluded],
            fill_tokens_estimated=bool(estimated),
        )
    except Exception as exc:
        if not progress_printed:
            console.print(prefix, end="")
        error = redact_urls(str(exc))
        console.print(
            f"[red]error: {escape(error if getattr(args, 'redact_url', False) else str(exc))}[/]"
        )
        return _PressureLevelOutcome(
            ratio=ratio,
            level_kind=_PressureLevelKind.ERROR,
            results={sid: "fail" for sid in scenario_ids},
            scenario_results=[
                {
                    "scenario_id": sid,
                    "status": "fail",
                    "points": 0,
                    "summary": f"Sweep level failed: {error}",
                    "note": None,
                    "tool_calls_made": [],
                    "expected_behavior": "",
                    "duration_seconds": 0.0,
                    "turn_count": 0,
                    "raw_log": error,
                }
                for sid in scenario_ids
            ],
            score_pct=None,
            pass_count=0,
            fill_tokens=fill_tokens,
            excluded_count=len(scenario_ids),
            excluded_scenarios=list(scenario_ids),
            error=error,
            fill_tokens_estimated=bool(estimated),
        )


def _summarize_and_render_sweep(
    console: Console,
    *,
    scenario_ids: list[str],
    level_results: list[_PressureLevelOutcome],
    planned_count: int,
    interrupted: bool,
    stop_reason: str | None,
) -> _BreakingPointResult:
    """Compute breaking point / degradation metrics and render the Rich summary panel."""
    console.print()
    lines: list[str] = []
    breaking_point: float | None = None
    first_degradation: float | None = None
    breaking_index = -1

    for index, lr in enumerate(level_results):
        ratio, score = lr.ratio, lr.score_pct
        excluded = set(lr.excluded_scenarios)
        emoji_str = _emoji_row(scenario_ids, excluded, lr.results)
        if score is None:
            lines.append(f"  [bold]{ratio:>4.0%}[/]  {emoji_str}   n/a  {'░' * 20}")
            continue
        bar_len = int(score / 100 * 20)
        bar_color = "green" if score >= 100 else ("yellow" if score >= 50 else "red")
        lines.append(
            f"  [bold]{ratio:>4.0%}[/]  {emoji_str}   {score:>3.0f}%  [{bar_color}]{'█' * bar_len}[/]{'░' * (20 - bar_len)}"
        )
        all_pass = all(v == "pass" for sid, v in lr.results.items() if sid not in excluded)
        if all_pass:
            breaking_point, breaking_index = ratio, index
        elif first_degradation is None:
            first_degradation = ratio

    if interrupted:
        breaking_point = None
    higher = level_results[breaking_index + 1 :]
    lower_bound = (
        breaking_point is not None
        and all(not lr.is_scored for lr in higher)
        and (bool(higher) or len(level_results) < planned_count)
    )
    lines.append("")
    if interrupted:
        lines.append(
            f"  [bold red]Breaking point:[/] withheld (interrupted after {len(level_results)} of {planned_count} levels)"
        )
    elif breaking_point is not None and lower_bound:
        lines.append(
            f"  [bold yellow]Breaking point:[/] at least {breaking_point:.0%} (all scenarios pass; no higher level was scored)"
        )
    elif breaking_point is not None:
        lines.append(f"  [bold green]Breaking point:[/] {breaking_point:.0%} (all scenarios pass)")
    elif all(not lr.is_scored for lr in level_results):
        lines.append("  [bold red]Breaking point:[/] n/a (no level was scored)")
    else:
        lines.append("  [bold red]Breaking point:[/] none (no level had all scenarios pass)")
    if first_degradation is not None:
        lines.append(
            f"  [bold yellow]Degradation:[/]    {first_degradation:.0%} (first partial/fail)"
        )
    if stop_reason is not None:
        lines.append(f"  [dim]Stopped early: {stop_reason}[/]")
    if any(lr.excluded_scenarios for lr in level_results):
        lines.append(
            f"  [dim]{_EXCLUDED_EMOJI} excluded from scoring (timeout, server or connection error, or not hostable on this endpoint)[/]"
        )

    lines.insert(0, f"  [dim]      {'  '.join(f'[dim]{sid}[/]' for sid in scenario_ids)}[/]")
    console.print(
        Panel(
            "\n".join(lines),
            title="[bold]⚡ Context Pressure Sweep Results[/]",
            border_style="bright_cyan",
            padding=(1, 1),
        )
    )
    console.print()
    return _BreakingPointResult(
        breaking_point=breaking_point,
        first_degradation=first_degradation,
        lower_bound=lower_bound,
    )


def run_pressure_sweep(
    console: Console,
    model: str,
    display_name: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    display_url: str | None = None,
    extra_params: dict[str, Any] | None = None,
    label: str | None = None,
    run_context: RunContext | None = None,
) -> None:
    """Run scenarios at increasing context pressure and report breaking point."""
    from tool_eval_bench.runner.context_pressure import (
        _RESERVED_FOR_OUTPUT,
        _RESERVED_FOR_SCENARIO,
        _TOKENS_PER_FILLER_CHUNK,
        compute_fill_budget,
    )

    try:
        start, end = parse_sweep_range(args.context_pressure_sweep)
    except ValueError as exc:
        report_run_failed(console, f"\n[bold red]Error:[/] {escape(str(exc))}")
        sys.exit(1)

    steps = max(2, args.sweep_steps)
    levels = [round(start + i * (end - start) / (steps - 1), 4) for i in range(steps)]
    if not (scenarios := resolve_scenarios(args)):
        report_run_failed(console, "[bold red]Error:[/] No scenarios matched.")
        sys.exit(1)
    scenario_ids = [s.id for s in scenarios]

    console.print(f"\n[bold]⚡ Context Pressure Sweep[/] — {escape(display_name)}")
    console.print(
        f"[dim]  Backend: {escape(backend)}  |  Server: {escape(str(display_url or base_url))}[/]"
    )
    console.print(
        f"[dim]  Range: {start:.0%} → {end:.0%}  |  {len(levels)} levels  |  {len(scenarios)} scenario{'s' if len(scenarios) != 1 else ''}[/]\n"
    )

    try:
        context_size = detect_effective_context_size(
            console,
            base_url,
            model,
            api_key,
            args,
            run_context=run_context,
            missing_error="[bold red]Error:[/] Could not auto-detect context size. Use --context-size to specify it.",
            report_hybrid=True,
        )
        if context_size is None:
            sys.exit(1)
        console.print(f"  [dim]Context window: {context_size:,} tokens[/]\n")
    except Exception as exc:
        detail = redact_urls(str(exc)) if getattr(args, "redact_url", False) else str(exc)
        report_run_failed(console, f"\n[bold red]Error:[/] {escape(detail)}")
        sys.exit(1)

    if (top_fill := compute_fill_budget(context_size, end)) < _TOKENS_PER_FILLER_CHUNK:
        report_run_failed(
            console,
            f"[bold red]Error:[/] Context window {context_size:,} tokens is too small for a pressure sweep: "
            f"{_RESERVED_FOR_OUTPUT + _RESERVED_FOR_SCENARIO:,} tokens are reserved for output and the scenario, "
            f"leaving {top_fill:,} filler tokens at {end:.0%}, less than one {_TOKENS_PER_FILLER_CHUNK:,}-token filler chunk. "
            "Check --context-size; on llama.cpp the window is per slot (-c divided by --parallel).",
        )
        sys.exit(1)

    level_results: list[_PressureLevelOutcome] = []
    stop_tracker = _SweepStopTracker()
    interrupted = False
    stop_reason: str | None = None

    async def _run_sweep_loop() -> None:
        nonlocal stop_reason
        adapter: Any | None = None
        tokenize_available = [True]

        def _get_adapter() -> Any:
            nonlocal adapter
            if adapter is None:
                adapter = _factory.build_adapter(base_url, **adapter_options(args))
            return adapter

        try:
            async with HTTPMeasurementClient(
                base_url=base_url, api_key=api_key, timeout=10.0
            ) as measure_client:
                for idx, ratio in enumerate(levels):
                    level = await _execute_pressure_level(
                        console,
                        level_idx=idx,
                        total_levels=len(levels),
                        ratio=ratio,
                        context_size=context_size,
                        model=model,
                        base_url=base_url,
                        api_key=api_key,
                        scenarios=scenarios,
                        scenario_ids=scenario_ids,
                        args=args,
                        extra_params=extra_params,
                        measure_client=measure_client,
                        tokenize_available=tokenize_available,
                        get_adapter=_get_adapter,
                    )
                    level_results.append(level)
                    stop_reason = stop_tracker.record(level)
                    if stop_reason is not None:
                        console.print(f"  [dim]··· stopped ({stop_reason})[/]")
                        break
        finally:
            if adapter is not None and callable(aclose := getattr(adapter, "aclose", None)):
                await aclose()

    try:
        asyncio.run(_run_sweep_loop())
    except KeyboardInterrupt:
        interrupted = True
        if level_results:
            console.print("\n[bold red]Interrupted.[/]")

    if not level_results:
        report_run_failed(
            console,
            f"\n[bold red]{'Interrupted. No results collected.' if interrupted else 'No results collected.'}[/]",
        )
        sys.exit(1)

    summary = _summarize_and_render_sweep(
        console,
        scenario_ids=scenario_ids,
        level_results=level_results,
        planned_count=len(levels),
        interrupted=interrupted,
        stop_reason=stop_reason,
    )
    level_dicts = [lr.to_dict() for lr in level_results]
    sweep_cfg: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "mode": "context-pressure-sweep",
        "start": start,
        "end": end,
        "steps": steps,
        "context_size": context_size,
        "seed": args.seed,
        "scenarios": scenario_ids,
    }
    if getattr(args, "system_prompt", None) is not None:
        sweep_cfg["system_prompt"] = args.system_prompt
    if (packs := pack_attestations(args)) is not None:
        sweep_cfg["scenario_packs"] = packs

    run = ModeRun(
        run_type="context-pressure",
        config=sweep_cfg,
        scores={
            "levels": len(level_results),
            "planned_levels": len(levels),
            "interrupted": interrupted,
            "stop_reason": stop_reason,
            "breaking_point": summary.breaking_point,
            "breaking_point_lower_bound": summary.lower_bound,
            "first_degradation": summary.first_degradation,
            "level_results": level_dicts,
        },
        status="completed" if any(lr.is_scored for lr in level_results) else "failed",
    )
    finalized = finalize_mode_run(
        run,
        pressure_sweep_report(
            model=display_name,
            backend=backend,
            server=redact_url(base_url),
            context_size=context_size,
            level_results=level_dicts,
            breaking_point=summary.breaking_point,
            first_degradation=summary.first_degradation,
            label=label,
            planned_levels=len(levels),
            interrupted=interrupted,
            stop_reason=stop_reason,
            breaking_point_lower_bound=summary.lower_bound,
            scenario_metadata=scenario_report_metadata(scenarios),
            scenario_packs=packs,
        ),
        run_context=run_context,
        output_dir=getattr(args, "output_dir", None),
    )
    report_run_saved(console, run, finalized)
    console.print(f"  [dim]Report saved to {escape(str(finalized.report_path))}[/]\n")
