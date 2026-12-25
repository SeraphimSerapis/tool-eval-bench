"""Resume validation and checkpoint recovery planning for ``--resume``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.adapters.wire_format import resolve_wire_format as _resolve_wire_format
from tool_eval_bench.application.resume import prior_results_for_resume
from tool_eval_bench.application.resume import (
    result_requires_rerun as _resume_result_requires_rerun,
)
from tool_eval_bench.application.run_config import build_run_config, resume_mismatches
from tool_eval_bench.cli import commands as _commands
from tool_eval_bench.cli.headless import report_run_failed
from tool_eval_bench.cli.scored_run import _UNSET, ScoredRun, _UnsetType
from tool_eval_bench.cli.session_setup import _PerfSweep, _PressureFill, _Target
from tool_eval_bench.domain.scenarios import ScenarioDefinition

if TYPE_CHECKING:
    from tool_eval_bench.domain.review import ReviewerSettings


@dataclass(frozen=True)
class ResumePlan:
    """Resolved checkpoint recovery plan for one invocation."""

    run_id: str | None = None
    prior_results: list[dict[str, Any]] | None = None
    scenarios: list[ScenarioDefinition] | None = None
    remaining_scenarios: list[ScenarioDefinition] | None = None
    allow_running_claim: bool = False


def _resume_config_mismatches(
    previous: dict[str, Any],
    *,
    model: str,
    backend: str,
    base_url: str,
    scenarios: list[ScenarioDefinition],
    args: argparse.Namespace,
    extra_params: dict[str, Any] | None,
    scenario_packs: list[dict[str, Any]] | None,
    context_pressure: dict[str, Any] | None,
    wire_format: str | None = None,
    extra_headers: Mapping[str, str] | None | _UnsetType = _UNSET,
    session_header: str | None | _UnsetType = _UNSET,
    reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
    perf_sweep: _PerfSweep | None | _UnsetType = _UNSET,
) -> list[str]:
    """Compare every user-controlled scoring condition persisted in a run.

    The current config is built the way the service builds the one it stores,
    so both sides share one schema and the comparison cannot drift from it.
    ``wire_format`` is the run's ``--format`` choice; None detects it from
    ``base_url``. It decides how the endpoint identity canonicalises the URL.
    """
    resolved_format = _resolve_wire_format(wire_format, base_url)
    request = ScoredRun.from_args(
        args,
        model=model,
        backend=backend,
        base_url=base_url,
        # Never reaches the stored config.
        api_key=None,
        wire_format=resolved_format,
        scenarios=scenarios,
        extra_params=extra_params,
        scenario_packs=scenario_packs,
        context_pressure_config=context_pressure,
        # The caller's scenarios are the protocol being compared, whatever an
        # earlier resume left on args.
        resume_scenarios=scenarios,
        extra_headers=extra_headers,
        session_header=session_header,
        reviewer=reviewer,
        perf_sweep=perf_sweep,
    )
    # Metadata only feeds the fingerprint, which resume does not compare.
    current = build_run_config(
        request.run_settings(),
        scenarios=request.config_scenarios(),
        metadata={},
        scenario_packs=scenario_packs,
    )
    return resume_mismatches(
        previous,
        current,
        base_url=base_url,
        judge_base_url=request.judge.base_url if request.judge else None,
        wire_format=resolved_format,
    )


def _execution_scenarios(
    args: argparse.Namespace, resume_plan: ResumePlan | None = None
) -> list[ScenarioDefinition]:
    """Return the explicit resume subset, including an intentionally empty one."""
    if resume_plan is not None:
        if resume_plan.remaining_scenarios is not None:
            return resume_plan.remaining_scenarios
        return _commands.resolve_scenarios(args)
    subset = getattr(args, "_resume_remaining_scenarios", None)
    if subset is not None:
        return subset
    return _commands.resolve_scenarios(args)


def _load_resumable(
    args: argparse.Namespace, console: Console
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read the ``--resume`` run and its checkpoints; exit 1 when it cannot resume."""
    from tool_eval_bench.application.run_queries import resume_state

    resumable = resume_state(args.resume)
    if resumable is None:
        report_run_failed(
            console,
            f"\n  [bold red]✗[/] Run '{args.resume}' not found in history.\n"
            "  [dim]Use --history to list available runs.[/]\n",
        )
        sys.exit(1)
    prev_run, prev_checkpoints = resumable
    if prev_run.get("status") == "completed":
        report_run_failed(
            console,
            "\n  [bold red]✗ Resume aborted: run is already completed[/]\n"
            "  [dim]Completed scenario outcomes are immutable. Start a fresh run to retry.[/]\n",
        )
        sys.exit(1)
    run_type = prev_run.get("run_type", "tool_eval")
    if run_type != "tool_eval":
        report_run_failed(
            console,
            "\n  [bold red]✗ Resume aborted: only tool_eval runs can be resumed[/]\n"
            f"  [dim]Run '{escape(str(args.resume))}' has run_type '{escape(str(run_type))}'.[/]\n",
        )
        sys.exit(1)
    return prev_run, prev_checkpoints


def _resumed_session_id(prev_run: Mapping[str, Any]) -> str | None:
    """The session a ``--resume`` invocation joins, or None to start a new one.

    A resume finishes the interrupted invocation's scored run under its
    original run ID, so it keeps that invocation's session id too. The plugin,
    standalone perf, and other rows written before the interruption then share
    a session with the completed scored run, and a card of that session shows
    them together. Throughput from ``--perf`` alongside scenarios is the
    exception: those samples ride in memory until the scored run is saved, so
    an interruption loses them. Any rows the resume invocation writes join the
    same session. A run stored before session ids existed has none, so the
    resume starts a fresh session.

    The column wins over the metadata copy: a write without a session, such as
    a Python API resume, replaces the metadata but keeps the column.
    """
    session_id = prev_run.get("session_id") or (prev_run.get("metadata") or {}).get("session_id")
    return session_id if isinstance(session_id, str) and session_id else None


def _plan_resume(target: _Target, pressure: _PressureFill | None) -> ResumePlan:
    """Preserve completed model outcomes under the original run ID.

    Attaches the resolved :class:`ResumePlan` to ``target.resume_plan`` and
    mirrors it onto ``args._resume_*`` (and narrows ``args.scenarios`` to the
    rerun subset) for compatibility; exits 1 when the run cannot be resumed.
    """
    args, console = target.args, target.console
    resume_run_id: str | None = None
    resume_prior_results: list[dict[str, Any]] | None = None
    resume_scenarios: list[ScenarioDefinition] | None = None
    remaining_scenarios: list[ScenarioDefinition] | None = None
    allow_running_claim = False
    if args.resume:
        prev_run, prev_checkpoints = _load_resumable(args, console)
        allow_running_claim = prev_run.get("status") == "running"

        # Resolve before changing args.scenarios.  These definitions are needed
        # to rescore checkpointed Hard Mode and held-out-pack results.
        resume_scenarios = _commands.resolve_scenarios(args)

        # Validate every persisted benchmark condition, not merely model/backend.
        prev_config = prev_run.get("config") or {}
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
        perf_sweep: _PerfSweep | None | _UnsetType = (
            target.perf_sweep if target.perf_sweep is not None else _UNSET
        )
        mismatches = _resume_config_mismatches(
            prev_config,
            model=target.model,
            backend=target.backend,
            base_url=target.base_url,
            scenarios=resume_scenarios,
            args=args,
            extra_params=target.extra_params or None,
            scenario_packs=_commands.pack_attestations(args),
            context_pressure=pressure.config if pressure is not None else None,
            wire_format=target.wire_format,
            extra_headers=extra_headers,
            session_header=session_header,
            reviewer=reviewer,
            perf_sweep=perf_sweep,
        )
        if mismatches:
            report_run_failed(
                console,
                f"\n  [bold red]✗ Resume aborted: configuration mismatch[/]\n"
                f"  [dim]Prior run differs in: {escape(', '.join(mismatches))}[/]\n"
                f"  [dim]Start a fresh run instead of resuming.[/]\n",
            )
            sys.exit(1)

        escaped_resume = escape(str(args.resume))
        prev_results = prior_results_for_resume(prev_run, prev_checkpoints)
        if prev_checkpoints and not args.json:
            console.print(
                f"  [dim]ℹ Recovered {len(prev_checkpoints)} checkpointed scenario(s) from "
                f"interrupted run {escaped_resume}.[/]"
            )
        if not prev_results:
            if not args.json:
                console.print(
                    f"  [dim]ℹ No scenario results in run {escaped_resume} — running all.[/]"
                )
        else:
            prior_by_id = {
                result["scenario_id"]: result
                for result in prev_results
                if result.get("scenario_id") and not _resume_result_requires_rerun(result)
            }
            rerun_ids = {
                scenario.id
                for scenario in resume_scenarios
                if _resume_result_requires_rerun(
                    next(
                        (
                            result
                            for result in prev_results
                            if result.get("scenario_id") == scenario.id
                        ),
                        {},
                    )
                )
            }

            if not prior_by_id:
                if not args.json:
                    console.print(
                        f"  [dim]ℹ No reusable scenario outcomes in run {escaped_resume}"
                        " — running all.[/]"
                    )
            else:
                remaining_scenarios = [s for s in resume_scenarios if s.id in rerun_ids]
                if not args.json:
                    console.print(
                        f"  [bold cyan]↻ Resume:[/] preserving {len(prior_by_id)} completed outcomes "
                        f"in [dim]{escaped_resume}[/], "
                        f"running {len(remaining_scenarios)} remaining"
                    )
                # An empty subset is intentional: service finalizes the fully
                # checkpointed interrupted run without changing any outcome.
                args.scenarios = [s.id for s in remaining_scenarios]
                args._resume_remaining_scenarios = remaining_scenarios
                resume_prior_results = list(prior_by_id.values())
        resume_run_id = args.resume

    plan = ResumePlan(
        run_id=resume_run_id,
        prior_results=resume_prior_results,
        scenarios=resume_scenarios,
        remaining_scenarios=remaining_scenarios,
        allow_running_claim=allow_running_claim,
    )
    target.resume_plan = plan
    args._resume_run_id = plan.run_id
    args._resume_allow_running_claim = plan.allow_running_claim
    args._resume_prior_results = plan.prior_results
    args._resume_scenarios = plan.scenarios
    if not hasattr(args, "_resume_remaining_scenarios"):
        args._resume_remaining_scenarios = None
    args._resume_planned = True
    return plan
