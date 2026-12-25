"""Which benchmark modes an invocation runs, read from the parsed flags.

``main()`` routes through the modes in a fixed order and stops at the first one
that finishes the invocation. These helpers mirror that routing so argument
validation and ``--dry-run`` can reason about it without importing dispatch.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import StrEnum

from tool_eval_bench.cli.command_registry import PLUGIN_FLAG_STEMS
from tool_eval_bench.cli.reviewer import reviewer_requested


class InvocationKind(StrEnum):
    """Top-level mode routed for a CLI invocation."""

    LOCAL_COMMAND = "local_command"
    PROBE = "probe"
    DOCTOR = "doctor"
    SPEC_LIVE = "spec_live"
    DECISION_LIVE = "decision_live"
    DRIFT_LIVE = "drift_live"
    MATRIX = "matrix"
    BENCHMARK_PIPELINE = "benchmark_pipeline"


class LocalCommandKind(StrEnum):
    """Server-independent command handled without inference-server discovery."""

    HISTORY = "history"
    LEADERBOARD = "leaderboard"
    EXPORT = "export"
    COMPARE = "compare"
    RETEST_DIFFS = "retest_diffs"
    DRIFT_DIFF = "drift_diff"
    SERVE = "serve"
    CARD = "card"
    DELETE = "delete"
    DRY_RUN = "dry_run"


class DriftLiveAction(StrEnum):
    """Live KL drift action once offline pack diffs are excluded."""

    CAPTURE = "capture"
    COMPARE = "compare"


@dataclass(frozen=True)
class ExecutionPlan:
    """Resolved execution plan derived once from parsed CLI flags."""

    kind: InvocationKind
    local_command: LocalCommandKind | None = None
    drift_action: DriftLiveAction | None = None
    run_perf: bool = False
    perf_only: bool = False
    run_spec_bench: bool = False
    run_pressure_sweep: bool = False
    run_scored: bool = False
    run_plugins: bool = False
    skip_tool_eval: bool = False
    dry_run_plan: ExecutionPlan | None = None


def matrix_requested(args: argparse.Namespace) -> bool:
    """Whether any matrix-sweep specification flag was passed."""
    return bool(
        getattr(args, "matrix_temperatures", None) is not None
        or getattr(args, "matrix_efforts", None) is not None
        or getattr(args, "matrix_cell", None)
        or getattr(args, "matrix_file", None) is not None
    )


def offline_drift_diff(args: argparse.Namespace) -> bool:
    """Whether the invocation diffs two KL drift packs offline (no server needed)."""
    return bool(getattr(args, "drift_diff", None)) or (
        bool(getattr(args, "drift_ref", None)) and bool(getattr(args, "drift_cand", None))
    )


def _drift_requested(args: argparse.Namespace) -> bool:
    return bool(
        getattr(args, "drift", False)
        or getattr(args, "drift_capture", False)
        or getattr(args, "drift_ref", None)
        or getattr(args, "drift_diff", None)
    )


def _card_requested(args: argparse.Namespace) -> bool:
    return bool(
        getattr(args, "card", None) is not None
        or getattr(args, "card_run", None)
        or getattr(args, "card_terminal", False)
        or getattr(args, "card_vs", None) is not None
        or getattr(args, "card_vs_run", None)
    )


def any_plugin_selected(args: argparse.Namespace) -> bool:
    """Whether any accuracy plugin runs, through ``--<plugin>`` or ``--<plugin>-only``."""
    return any(
        getattr(args, stem, False) or getattr(args, f"{stem}_only", False)
        for stem in PLUGIN_FLAG_STEMS.values()
    )


def _any_plugin_only_selected(args: argparse.Namespace) -> bool:
    return any(getattr(args, f"{stem}_only", False) for stem in PLUGIN_FLAG_STEMS.values())


def _resolve_local_command(args: argparse.Namespace) -> LocalCommandKind | None:
    if getattr(args, "history", False):
        return LocalCommandKind.HISTORY
    if getattr(args, "leaderboard", False):
        return LocalCommandKind.LEADERBOARD
    if getattr(args, "export", None):
        return LocalCommandKind.EXPORT
    if getattr(args, "compare", None):
        return (
            LocalCommandKind.RETEST_DIFFS
            if getattr(args, "retest_diffs", False)
            else LocalCommandKind.COMPARE
        )
    if offline_drift_diff(args):
        return LocalCommandKind.DRIFT_DIFF
    if getattr(args, "serve", False):
        return LocalCommandKind.SERVE
    if _card_requested(args):
        return LocalCommandKind.CARD
    if getattr(args, "delete", None) is not None:
        # Ahead of --dry-run, which a delete reads as "list, do not delete".
        return LocalCommandKind.DELETE
    if getattr(args, "dry_run", False):
        return LocalCommandKind.DRY_RUN
    return None


def _resolve_non_local_plan(args: argparse.Namespace) -> ExecutionPlan:
    skip_tool_eval = bool(getattr(args, "skip_tool_eval", False))
    if getattr(args, "probe", False):
        return ExecutionPlan(kind=InvocationKind.PROBE, skip_tool_eval=skip_tool_eval)
    if getattr(args, "doctor", False):
        return ExecutionPlan(kind=InvocationKind.DOCTOR, skip_tool_eval=skip_tool_eval)
    if getattr(args, "spec_live", False):
        return ExecutionPlan(kind=InvocationKind.SPEC_LIVE, skip_tool_eval=skip_tool_eval)
    if getattr(args, "decision_live", False):
        return ExecutionPlan(kind=InvocationKind.DECISION_LIVE, skip_tool_eval=skip_tool_eval)
    if (
        getattr(args, "drift", False)
        or getattr(args, "drift_capture", False)
        or getattr(args, "drift_ref", None)
    ):
        action = (
            DriftLiveAction.COMPARE if getattr(args, "drift_ref", None) else DriftLiveAction.CAPTURE
        )
        return ExecutionPlan(
            kind=InvocationKind.DRIFT_LIVE,
            drift_action=action,
            skip_tool_eval=skip_tool_eval,
        )
    if matrix_requested(args):
        return ExecutionPlan(kind=InvocationKind.MATRIX, skip_tool_eval=skip_tool_eval)

    perf_only = bool(getattr(args, "perf_only", False))
    run_perf = bool(getattr(args, "perf", False) or perf_only)
    spec_bench = bool(getattr(args, "spec_bench", False))
    pressure_sweep = getattr(args, "context_pressure_sweep", None) is not None
    plugins_selected = any_plugin_selected(args)
    plugin_only = _any_plugin_only_selected(args)

    if perf_only:
        return ExecutionPlan(
            kind=InvocationKind.BENCHMARK_PIPELINE,
            run_perf=True,
            perf_only=True,
            skip_tool_eval=skip_tool_eval,
        )
    if spec_bench and not plugins_selected and (skip_tool_eval or not run_perf):
        return ExecutionPlan(
            kind=InvocationKind.BENCHMARK_PIPELINE,
            run_perf=run_perf,
            run_spec_bench=True,
            skip_tool_eval=skip_tool_eval,
        )
    if pressure_sweep:
        return ExecutionPlan(
            kind=InvocationKind.BENCHMARK_PIPELINE,
            run_perf=run_perf,
            run_spec_bench=spec_bench,
            run_pressure_sweep=True,
            skip_tool_eval=skip_tool_eval,
        )
    return ExecutionPlan(
        kind=InvocationKind.BENCHMARK_PIPELINE,
        run_perf=run_perf,
        run_spec_bench=spec_bench,
        run_scored=not skip_tool_eval and not plugin_only,
        run_plugins=plugins_selected,
        skip_tool_eval=skip_tool_eval,
    )


def resolve_execution_plan(args: argparse.Namespace) -> ExecutionPlan:
    """Resolve the single authoritative :class:`ExecutionPlan` for *args*."""
    local_command = _resolve_local_command(args)
    if local_command is not None:
        dry_run_plan = (
            _resolve_non_local_plan(args) if local_command is LocalCommandKind.DRY_RUN else None
        )
        return ExecutionPlan(
            kind=InvocationKind.LOCAL_COMMAND,
            local_command=local_command,
            dry_run_plan=dry_run_plan,
        )
    return _resolve_non_local_plan(args)


def runs_storage_command(args: argparse.Namespace) -> bool:
    """Whether the invocation only reads, serves, deletes, or diffs stored artifacts."""
    plan = resolve_execution_plan(args)
    return (
        plan.kind is InvocationKind.LOCAL_COMMAND
        and plan.local_command is not LocalCommandKind.DRY_RUN
    )


def _effective_plan(args: argparse.Namespace) -> ExecutionPlan:
    plan = resolve_execution_plan(args)
    if plan.local_command is LocalCommandKind.DRY_RUN and plan.dry_run_plan is not None:
        return plan.dry_run_plan
    return plan


def sends_system_prompt(args: argparse.Namespace) -> bool:
    """Whether this invocation runs tool-call scenarios, the override's only consumer.

    Also gates the checks that only matter when scenarios run, such as rejecting
    an empty scenario selection.

    Derived from :func:`resolve_execution_plan` (unwrapping ``--dry-run`` to the
    invocation it previews).
    """
    plan = _effective_plan(args)
    return plan.kind in {InvocationKind.MATRIX, InvocationKind.PROBE} or (
        plan.kind is InvocationKind.BENCHMARK_PIPELINE
        and (plan.run_scored or plan.run_pressure_sweep)
    )


def scored_run_follows(args: argparse.Namespace) -> bool:
    """Whether a scored tool-call run follows the throughput sweep in ``_run_cli``.

    A context-pressure sweep or matrix sweep runs scenarios but stores its own
    runs, so it does not carry ``--perf`` samples.
    """
    plan = _effective_plan(args)
    return plan.kind is InvocationKind.BENCHMARK_PIPELINE and plan.run_scored


def has_downstream_after_perf(args: argparse.Namespace) -> bool:
    """Whether any benchmark stage runs after throughput measurement."""
    plan = resolve_execution_plan(args)
    if plan.kind is not InvocationKind.BENCHMARK_PIPELINE or plan.perf_only:
        return False
    return plan.run_scored or plan.run_spec_bench or plan.run_pressure_sweep or plan.run_plugins


def _selected_plugin_flags(args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    for stem in PLUGIN_FLAG_STEMS.values():
        flag = "--" + stem.replace("_", "-")
        if getattr(args, stem):
            flags.append(flag)
        if getattr(args, f"{stem}_only"):
            flags.append(f"{flag}-only")
    return flags


def mode_conflict(args: argparse.Namespace) -> str | None:
    """Describe a combination of mode flags where one mode would never run.

    ``main()`` stops at the first mode that finishes the invocation, so each of
    these used to exit 0 with a requested mode silently skipped. Returns None
    when every requested mode runs. The rules are listed in
    ``docs/cli-reference.md`` under "Combining modes".
    """
    plugins = _selected_plugin_flags(args)
    monitors = [
        flag
        for flag, selected in (
            ("--spec-live", args.spec_live),
            ("--decision-live", args.decision_live),
            ("--serve", getattr(args, "serve", False)),
        )
        if selected
    ]
    benchmarks = [
        flag
        for flag, selected in (
            ("--perf", args.perf),
            ("--perf-only", args.perf_only),
            ("--spec-bench", args.spec_bench),
            ("--context-pressure-sweep", args.context_pressure_sweep is not None),
        )
        if selected
    ] + plugins

    if matrix_requested(args):
        matrix_conflicts = [
            flag
            for flag, active in (
                *[(flag, True) for flag in plugins],
                ("--perf", args.perf),
                ("--perf-only", args.perf_only),
                ("--spec-bench", args.spec_bench),
                ("--spec-live", args.spec_live),
                ("--decision-live", args.decision_live),
                ("--context-pressure", getattr(args, "context_pressure", None) is not None),
                ("--context-fill-tokens", getattr(args, "context_fill_tokens", None) is not None),
                ("--context-pressure-sweep", args.context_pressure_sweep is not None),
                ("--reviewer", reviewer_requested(args)),
                ("--resume", bool(getattr(args, "resume", None))),
                ("--doctor", bool(getattr(args, "doctor", False))),
                ("--drift", _drift_requested(args)),
                ("--probe", bool(getattr(args, "probe", False))),
                ("--serve", bool(getattr(args, "serve", False))),
                ("--history", bool(getattr(args, "history", False))),
                ("--leaderboard", bool(getattr(args, "leaderboard", False))),
                ("--export", bool(getattr(args, "export", None))),
                ("--compare", bool(getattr(args, "compare", None))),
                (
                    "--card",
                    bool(
                        getattr(args, "card", None) is not None
                        or getattr(args, "card_run", None)
                        or getattr(args, "card_terminal", False)
                        or getattr(args, "card_vs", None) is not None
                        or getattr(args, "card_vs_run", None)
                    ),
                ),
                ("--delete", getattr(args, "delete", None) is not None),
                ("--diff", bool(getattr(args, "diff", None))),
                ("--retest-diffs", bool(getattr(args, "retest_diffs", False))),
                ("--skip-tool-eval", bool(getattr(args, "skip_tool_eval", False))),
            )
            if active
        ]
        if matrix_conflicts:
            return (
                f"matrix mode runs tool-call scenarios only and cannot be combined with "
                f"{matrix_conflicts[0]}"
            )

    others = monitors[1:] + benchmarks
    if monitors and others:
        return f"{monitors[0]} is a live monitor and cannot be combined with {others[0]}"

    for flag, active in (
        ("--doctor", bool(getattr(args, "doctor", False))),
        ("--drift", _drift_requested(args)),
    ):
        if active and (monitors or benchmarks):
            conflict_flag = (monitors + benchmarks)[0]
            return f"{flag} runs standalone and cannot be combined with {conflict_flag}"
    if getattr(args, "doctor", False) and _drift_requested(args):
        return "--doctor runs standalone and cannot be combined with --drift"

    if args.perf_only:
        dropped = [flag for flag in benchmarks if flag not in {"--perf", "--perf-only"}]
        if dropped:
            return (
                f"--perf-only runs throughput alone and cannot be combined with {dropped[0]}; "
                "use --perf to run both"
            )

    if args.context_pressure_sweep is not None:
        if args.spec_bench:
            return "--context-pressure-sweep cannot be combined with --spec-bench"
        if plugins:
            return f"--context-pressure-sweep cannot be combined with {plugins[0]}"

    only = [flag for flag in plugins if flag.endswith("-only")]
    if only:
        stem = only[0].removesuffix("-only")
        other = next((flag for flag in plugins if flag.removesuffix("-only") != stem), None)
        if other is not None:
            return (
                f"{only[0]} runs one plugin alone and cannot be combined with {other}; "
                "use the plain plugin flags with --skip-tool-eval to run several"
            )
    return None
