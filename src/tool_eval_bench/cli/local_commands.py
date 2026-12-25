"""Server-independent legacy CLI command handlers."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from rich.console import Console

from tool_eval_bench.cli import commands as _commands
from tool_eval_bench.cli import history as _history
from tool_eval_bench.cli import leaderboard as _leaderboard
from tool_eval_bench.cli.headless import exit_invalid_arguments
from tool_eval_bench.cli.modes import (
    InvocationKind,
    LocalCommandKind,
    resolve_execution_plan,
    sends_system_prompt,
)
from tool_eval_bench.domain.scenarios import CATEGORY_LABELS, Category


def _validate_dry_run_selection(args: argparse.Namespace, scenarios: list[Any]) -> None:
    """Reject selectors that would otherwise make a dry run deceptively empty."""
    if args.categories:
        valid_categories = {category.value for category in Category}
        invalid = sorted({category.upper() for category in args.categories} - valid_categories)
        if invalid:
            raise ValueError(
                f"Unknown categories: {', '.join(invalid)}. "
                f"Valid: {', '.join(sorted(valid_categories))}"
            )

    if args.scenarios:
        resolved_ids = {scenario.id for scenario in scenarios}
        unknown = sorted(set(args.scenarios) - resolved_ids)
        if unknown:
            raise ValueError(f"Unknown scenarios: {', '.join(unknown)}")

    if not scenarios:
        raise ValueError("No scenarios matched the selected filters")


def _render_dry_run(args: argparse.Namespace, console: Console) -> None:
    runs_scenarios = sends_system_prompt(args)
    try:
        scenarios = _commands.resolve_scenarios(args)
        if runs_scenarios:
            _validate_dry_run_selection(args, scenarios)
    except ValueError as exc:
        if args.json:
            exit_invalid_arguments(str(exc))
        console.print(f"\n[bold red]Error:[/] {exc}\n")
        raise SystemExit(2) from None
    if not runs_scenarios:
        # The selection flags are inert here: the invocation stops before the scenarios.
        scenarios = []
    if args.json:
        category_counts: dict[str, int] = {}
        for scenario in scenarios:
            category = scenario.category.value
            category_counts[category] = category_counts.get(category, 0) + 1
        output = {
            "event": "dry_run",
            "total_scenarios": len(scenarios),
            "estimated_minutes": round(len(scenarios) * 0.3, 1),
            "categories": {
                category: {
                    "label": CATEGORY_LABELS.get(
                        next(
                            scenario.category
                            for scenario in scenarios
                            if scenario.category.value == category
                        ),
                        category,
                    ),
                    "count": count,
                }
                for category, count in sorted(category_counts.items())
            },
            "scenarios": [
                {
                    "id": scenario.id,
                    "title": scenario.title,
                    "category": scenario.category.value,
                    "difficulty": scenario.difficulty,
                }
                for scenario in scenarios
            ],
        }
        sys.stdout.write(json.dumps(output, indent=2) + "\n")
    else:
        console.print(f"\n[bold]Dry run:[/] {len(scenarios)} scenarios would execute\n")
        if not runs_scenarios:
            console.print("  This invocation runs no tool-call scenarios.\n")
        elif args.resume:
            console.print("  Resume: the remaining subset is decided when the run starts.\n")
        console.print(f"  Estimated time: ~{len(scenarios) * 0.3:.0f} minutes (at ~18s/scenario)\n")
        category_counts = {}
        for scenario in scenarios:
            label = CATEGORY_LABELS.get(scenario.category, scenario.category.value)
            category_counts[label] = category_counts.get(label, 0) + 1
        for label, count in sorted(category_counts.items()):
            console.print(f"  {label}: {count} scenarios")
        console.print()
        difficulty_stars = {1: "★", 2: "★★", 3: "★★★", 4: "★★★★", 5: "★★★★★"}
        for scenario in scenarios:
            difficulty = (
                difficulty_stars.get(scenario.difficulty, "?") if scenario.difficulty else "?"
            )
            console.print(f"  [dim]{scenario.id}[/]  {difficulty:>5s}  {scenario.title}")
        console.print()
    raise SystemExit(0)


def handle_local_command(
    args: argparse.Namespace,
    console: Console,
    **_: Any,
) -> bool:
    """Handle a command that does not need inference-server discovery."""
    plan = resolve_execution_plan(args)
    if plan.kind is not InvocationKind.LOCAL_COMMAND or plan.local_command is None:
        return False
    cmd = plan.local_command
    if cmd is LocalCommandKind.HISTORY:
        _reject_json(args, "--history")
        _history.print_history(console)
    elif cmd is LocalCommandKind.LEADERBOARD:
        _reject_json(args, "--leaderboard")
        _leaderboard.print_leaderboard(console)
    elif cmd is LocalCommandKind.EXPORT:
        if args.export != "json":
            _reject_json(args, f"--export {args.export}")
        _leaderboard.export_runs(console, fmt=args.export, output=args.export_output)
    elif cmd is LocalCommandKind.RETEST_DIFFS:
        _reject_json(args, "--retest-diffs")
        from tool_eval_bench.cli.retest_diffs import run_retest_diffs_command

        run_retest_diffs_command(args, console)
    elif cmd is LocalCommandKind.COMPARE:
        _reject_json(args, "--compare")
        _history.compare_runs(console, args.compare[0], args.compare[1])
    elif cmd is LocalCommandKind.DRIFT_DIFF:
        from tool_eval_bench.cli.drift import run_drift_diff_command
        from tool_eval_bench.cli.headless import HeadlessConsole

        diff_console: Console = HeadlessConsole() if getattr(args, "json", False) else console
        run_drift_diff_command(args, diff_console)
    elif cmd is LocalCommandKind.SERVE:
        _reject_json(args, "--serve")
        from tool_eval_bench.web import run_web_server

        run_web_server(
            console,
            host=getattr(args, "serve_host", "127.0.0.1"),
            port=getattr(args, "serve_port", None),
            output_dir=getattr(args, "output_dir", None),
            redact_url=bool(getattr(args, "redact_url", False)),
        )
    elif cmd is LocalCommandKind.CARD:
        _reject_json(args, "--card")
        from tool_eval_bench.cli.card import run_card_command

        run_card_command(args, console)
    elif cmd is LocalCommandKind.DELETE:
        _reject_json(args, "--delete")
        from tool_eval_bench.cli.delete import run_delete_command

        run_delete_command(args, console)
    elif cmd is LocalCommandKind.DRY_RUN:
        if plan.dry_run_plan is not None and plan.dry_run_plan.kind is InvocationKind.MATRIX:
            from tool_eval_bench.cli.matrix import render_matrix_dry_run

            render_matrix_dry_run(args, console)
        else:
            _render_dry_run(args, console)
    else:  # pragma: no cover - exhaustive over LocalCommandKind
        raise AssertionError(f"Unhandled LocalCommandKind: {cmd!r}")
    return True


def _reject_json(args: argparse.Namespace, flag: str) -> None:
    """Refuse ``--json`` for a command that renders Rich tables to stdout."""
    if args.json:
        exit_invalid_arguments(
            f"{flag} does not support --json; use --export json for machine-readable run data"
        )
