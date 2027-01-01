"""CLI sub-commands: run history listing, diff, and comparison."""

from __future__ import annotations

import shlex
import sys
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.application.comparison import (
    build_run_comparison,
    compute_paired_comparison,
    is_infrastructure_failure_dict,
)
from tool_eval_bench.cli.held_out import HELD_OUT
from tool_eval_bench.storage.reports import safe_label_text

STATUS_SYMBOLS = {"pass": "✅", "partial": "⚠️", "fail": "❌"}

_VERDICT_MESSAGES = {
    "no_shared_scenarios": (
        "  [yellow]Signal vs noise verdict:[/] No shared non-infrastructure scenarios to compare."
    ),
    "identical": (
        "  [dim]Signal vs noise verdict:[/] Identical outcomes across all shared scenarios."
    ),
    "significant_improvement": (
        "  [bold green]Signal vs noise verdict:[/] Statistically significant improvement "
        "in B over A across shared scenarios (paired sign test); run --retest-diffs "
        "or --trials to check run-to-run variance."
    ),
    "significant_regression": (
        "  [bold red]Signal vs noise verdict:[/] Statistically significant regression "
        "in B relative to A across shared scenarios (paired sign test); run --retest-diffs "
        "or --trials to check run-to-run variance."
    ),
}


def _extract_context_summary(run: dict) -> str:
    """Short context summary string from metadata; tolerates sparse legacy rows."""
    metadata, config = run.get("metadata") or {}, run.get("config") or {}
    parts: list[str] = []
    if label := metadata.get("label") or config.get("label"):
        parts.append(escape(safe_label_text(str(label))))
    if version := metadata.get("tool_version"):
        parts.append(escape(f"v{version}"))
    if backend := metadata.get("backend") or config.get("backend"):
        parts.append(escape(str(backend)))
    if engine_name := metadata.get("engine_name"):
        ver = metadata.get("engine_version")
        parts.append(escape(f"{engine_name} {ver}" if ver else str(engine_name)))
    if (temp := metadata.get("temperature")) is not None and temp != 0.0:
        parts.append(f"t={temp}")
    if quant := metadata.get("quantization"):
        parts.append(escape(str(quant)))
    return "  ".join(parts) if parts else ""


def _extract_context_panel(run: dict) -> list[str]:
    """Rich-formatted context lines for comparison panels."""
    m, cfg = run.get("metadata") or {}, run.get("config") or {}
    lines: list[str] = []
    if label := m.get("label") or cfg.get("label"):
        lines.append(f"  [bold]Label:[/] {escape(safe_label_text(str(label)))}")
    if version := m.get("tool_version"):
        sha = m.get("git_sha", "")
        lines.append(
            f"  [dim]tool-eval-bench:[/] {escape(f'v{version}' + (f' {sha}' if sha else ''))}"
        )
    if engine := m.get("engine_name"):
        eng_ver = m.get("engine_version", "")
        lines.append(f"  [dim]Engine:[/] {escape(f'{engine} {eng_ver}')}")
    if m.get("max_model_len"):
        lines.append(f"  [dim]Context:[/] {m['max_model_len']:,} tokens")
    if quant := m.get("quantization"):
        lines.append(f"  [dim]Quantization:[/] {escape(str(quant))}")
    if m.get("slot_count"):
        lines.append(f"  [dim]Server slots:[/] {m['slot_count']}")
    root = m.get("server_model_root")
    if root and root != (m.get("model") or cfg.get("model")):
        lines.append(f"  [dim]Model root:[/] {escape(str(root))}")
    if m.get("temperature") is not None:
        lines.append(f"  [dim]Temperature:[/] {m['temperature']}")
    if m.get("seed") is not None:
        lines.append(f"  [dim]Seed:[/] {m['seed']}")
    if (thinking := m.get("thinking_enabled")) is not None:
        lines.append(f"  [dim]Thinking:[/] {'enabled' if thinking else 'disabled'}")
    if host := m.get("hostname"):
        lines.append(f"  [dim]Host:[/] {escape(str(host))}")
    return lines


def _paired_model_label(run: Mapping[str, Any], model: str) -> str:
    """``model``, or ``model + reviewer X`` when a reviewer took part."""
    config = run.get("config")
    reviewer = config.get("reviewer") if isinstance(config, Mapping) else None
    if isinstance(reviewer, Mapping) and reviewer.get("model"):
        return f"{model} + reviewer {reviewer['model']}"
    return model


def _format_stored_score(scores: Mapping[str, Any], *, compact: bool = False) -> str:
    """Format stored ``scores["final_score"]`` without printing ``None``."""
    if "final_score" not in scores:
        return "?"
    value = scores["final_score"]
    if value is None:
        return "Withheld" if not compact and scores.get("rating") == "Withheld" else "—"
    return str(value)


def print_history(console: Console) -> None:
    """List recent benchmark runs from SQLite."""
    from rich.table import Table

    from tool_eval_bench.application.run_queries import recent_runs
    from tool_eval_bench.domain.models import RUN_STATUS_COMPLETED

    if not (runs := recent_runs(limit=15)):
        console.print("\n  [dim]No previous runs found.[/]\n")
        return

    table = Table(
        title="[bold]Recent Benchmark Runs[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_blue",
        expand=True,
    )
    for col, kw in (
        ("Run ID", {"min_width": 30, "no_wrap": True}),
        ("Session", {"width": 8, "no_wrap": True}),
        ("Model", {"min_width": 20}),
        ("Score", {"justify": "right", "width": 8}),
        ("Rating", {"min_width": 16}),
        ("Context", {"min_width": 25, "no_wrap": True}),
        ("Date", {"width": 20}),
    ):
        table.add_column(col, **kw)

    for run in runs:
        scores = run.get("scores") or {}
        score = _format_stored_score(scores, compact=True)
        rating = escape(str(scores.get("rating", "")))
        if run.get("status") != RUN_STATUS_COMPLETED:
            status = escape(str(run.get("status", "unknown")))
            suffix = " — resumable" if run.get("run_type", "tool_eval") == "tool_eval" else ""
            rating = f"[yellow]{status}{suffix}[/]"
        context = _extract_context_summary(run)
        sid = run.get("session_id")
        table.add_row(
            f"[dim]{escape(str(run['run_id']))}[/]",
            f"[dim]{escape(str(sid)[:8])}[/]" if sid else "[dim]—[/]",
            escape(_paired_model_label(run, str(run.get("model", "?")))),
            f"[bold]{escape(str(score))}[/]",
            rating,
            f"[dim]{context}[/]" if context else "[dim]—[/]",
            f"[dim]{escape(run.get('created_at', '?')[:19])}[/]",
        )
    console.print()
    console.print(table)
    console.print()


def _scenario_result_dict(cr: Any) -> dict[str, Any]:
    """Convert an in-memory ``ScenarioResult`` into the dict shape ``build_run_comparison`` expects."""
    return {
        "scenario_id": cr.scenario_id,
        "status": cr.status.value,
        "points": cr.points,
        "duration_seconds": cr.duration_seconds,
        "failure_kind": cr.failure_kind,
        "summary": cr.summary,
        "held_out": bool(getattr(cr, "held_out", False)),
    }


def _format_status_cell(
    result: Mapping[str, Any],
    *,
    dim: bool = False,
    show_denominator: bool = False,
) -> str:
    """Format one side of a scenario comparison row, flagging infrastructure failures."""
    if is_infrastructure_failure_dict(result):
        return "[yellow]⚠ infra[/]"
    pts = int(result.get("points") or 0)
    if show_denominator:
        return f"[dim]{pts}/2[/]" if dim else f"[bold]{pts}[/]/2"
    symbol = STATUS_SYMBOLS.get(str(result.get("status") or "fail"), "?")
    return f"[dim]{symbol} {pts}[/]" if dim else f"{symbol} [bold]{pts}[/]"


def _render_comparison_table(
    deltas: Sequence[Mapping[str, Any]],
    *,
    left_header: str,
    right_header: str,
    added_note: str,
    title: str | None = None,
    show_summary: bool = False,
    held_out_ids: AbstractSet[str] = frozenset(),
) -> Any:
    """Build the Rich scenario-delta table shared by ``print_diff`` and ``compare_runs``."""
    from rich.table import Table

    table = Table(
        title=title,
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
        expand=True,
    )
    columns: list[tuple[str, dict[str, Any]]] = [("ID", {"width": 6, "no_wrap": True})]
    if show_summary:
        columns.append(("Scenario", {"min_width": 20, "no_wrap": True}))
    columns.extend(
        [
            (left_header, {"justify": "center", "width": 8}),
            ("→", {"justify": "center", "width": 3}),
            (right_header, {"justify": "center", "width": 8}),
            ("Δ", {"justify": "center", "width": 6}),
            ("Time Δ", {"justify": "right", "width": 8}),
            ("Note", {"ratio": 1}),
        ]
    )
    for col, kw in columns:
        table.add_column(col, **kw)

    for entry in deltas:
        sc_id = entry["scenario_id"]
        outcome = entry["outcome"]
        ra = entry["a"]
        rb = entry["b"]

        if outcome == "removed":
            col_a = _format_status_cell(ra, dim=True, show_denominator=True)
            col_b = "[dim]—[/]"
            delta_str, dur_str, note = "", "", "[dim]removed in B[/]"
        elif outcome == "added":
            col_a = "[dim]—[/]"
            col_b = _format_status_cell(rb, show_denominator=True)
            delta_str, dur_str, note = "[dim]new[/]", "", f"[dim]{added_note}[/]"
        else:
            col_a = _format_status_cell(ra, dim=True)
            col_b = _format_status_cell(rb)
            dur_a = float(ra.get("duration_seconds") or 0.0)
            dur_b = float(rb.get("duration_seconds") or 0.0)
            dur_delta = dur_b - dur_a
            dur_str = (
                f"[dim]{'+' if dur_delta >= 0 else ''}{dur_delta:.1f}s[/]" if dur_a > 0 else ""
            )
            if outcome == "improved":
                delta_str, note = f"[bold green]+{entry['points_delta']}[/]", "[green]improved[/]"
            elif outcome == "regressed":
                delta_str, note = f"[bold red]{entry['points_delta']}[/]", "[red]regressed[/]"
            elif outcome == "excluded":
                delta_str, note = "[yellow]skip[/]", "[yellow]infrastructure failure excluded[/]"
            else:
                delta_str, note = "[dim]=[/]", ""

        row: list[str] = [escape(sc_id)]
        if show_summary:
            is_held_out = (
                sc_id in held_out_ids
                or bool(rb and rb.get("held_out"))
                or bool(ra and ra.get("held_out"))
            )
            raw_summary = str((rb or {}).get("summary") or "")[:30]
            summary_cell = HELD_OUT if is_held_out else escape(raw_summary)
            row.append(f"[dim]{summary_cell}[/]" if outcome == "unchanged" else summary_cell)
        row.extend([col_a, "→", col_b, delta_str, dur_str, note])
        table.add_row(*row)
    return table


def _render_comparison_summary(
    summary_data: Mapping[str, Any],
    *,
    added_count: int = 0,
    score_line: str | None = None,
) -> Any:
    """Build the Rich comparison summary panel shared by ``print_diff`` and ``compare_runs``."""
    from rich.panel import Panel

    total_delta = summary_data["total_delta"]
    delta_color = "green" if total_delta > 0 else ("red" if total_delta < 0 else "dim")
    counts = (
        f"  [green]↑ {summary_data['improved']} improved[/]  "
        f"[red]↓ {summary_data['regressed']} regressed[/]  "
        f"[dim]= {summary_data['unchanged']} unchanged[/]"
    )
    if excluded := summary_data.get("excluded", 0):
        counts += f"  [yellow]⚠ {excluded} excluded[/]"
    if added_count:
        counts += f"  [cyan]+ {added_count} new[/]"
    lines = [
        counts,
        f"  [bold]Points: {summary_data['total_points_a']} → {summary_data['total_points_b']} "
        f"([{delta_color}]{'+' if total_delta > 0 else ''}{total_delta}[/])[/]",
    ]
    if score_line:
        lines.append(score_line)
    return Panel("\n".join(lines), border_style="bright_cyan", padding=(0, 2))


def print_diff(
    console: Console,
    current_results: list,
    diff_run_id: str,
    *,
    held_out_ids: AbstractSet[str] = frozenset(),
) -> None:
    """Compare current results against a previous run and print a diff table."""
    from tool_eval_bench.application.run_queries import resolve_run, scenario_results

    resolved = resolve_run(diff_run_id)
    if resolved is None and diff_run_id.lower() == "latest":
        console.print("\n  [yellow]No previous runs found for comparison.[/]\n")
        return
    if resolved is not None:
        diff_run_id = resolved[0]

    prev_results = scenario_results(diff_run_id)
    if prev_results is None:
        console.print(f"\n  [yellow]Run '{escape(diff_run_id)}' not found in database.[/]\n")
        return

    comparison = build_run_comparison(
        {"scores": {"scenario_results": prev_results}},
        {"scores": {"scenario_results": [_scenario_result_dict(cr) for cr in current_results]}},
        bootstrap_samples=0,
        round_stats=False,
    )
    deltas_by_id = {entry["scenario_id"]: entry for entry in comparison["deltas"]}
    cur_ids = list(dict.fromkeys(cr.scenario_id for cr in current_results))
    deltas = [deltas_by_id[sc_id] for sc_id in cur_ids]
    added_count = sum(1 for entry in deltas if entry["outcome"] == "added")

    console.print()
    console.print(
        _render_comparison_table(
            deltas,
            left_header="Prev",
            right_header="Now",
            added_note="new scenario",
            title=f"[bold]Diff vs {escape(diff_run_id[:30])}…[/]",
            show_summary=True,
            held_out_ids=held_out_ids,
        )
    )
    console.print(_render_comparison_summary(comparison["summary"], added_count=added_count))
    console.print()


def compare_runs(console: Console, run_id_a: str, run_id_b: str) -> None:
    """Compare two stored runs from SQLite and print a diff table."""
    from rich.panel import Panel

    from tool_eval_bench.application.run_queries import resolve_run

    def _resolve(rid: str) -> tuple[str, dict] | None:
        if (resolved := resolve_run(rid)) is not None:
            return resolved
        if rid.lower() == "latest":
            console.print("\n  [red]No runs found in database.[/]\n")
        else:
            console.print(f"\n  [red]Run '{escape(rid)}' not found in database.[/]\n")
            console.print("  [dim]Use --history to list available runs.[/]\n")
        return None

    resolved_a = _resolve(run_id_a)
    if resolved_a is None:
        sys.exit(1)
    resolved_b = _resolve(run_id_b)
    if resolved_b is None:
        sys.exit(1)
    id_a, run_a = resolved_a
    id_b, run_b = resolved_b
    if not run_a.get("scores", {}).get("scenario_results") or not run_b.get("scores", {}).get(
        "scenario_results"
    ):
        console.print("\n  [red]One or both runs have no scenario results.[/]\n")
        return

    comparison = build_run_comparison(run_a, run_b, round_stats=False)
    if comparison["config_mismatch"]:
        console.print(
            Panel(
                f"  [bold yellow]⚠ These runs have different configurations[/]\n"
                f"  [dim]{escape(', '.join(comparison['config_diffs']))}[/]\n"
                "  [dim]McNemar results may not be meaningful.[/]",
                border_style="yellow",
            )
        )

    model_a = _paired_model_label(run_a, str(run_a.get("config", {}).get("model", "?")))
    model_b = _paired_model_label(run_b, str(run_b.get("config", {}).get("model", "?")))
    header_lines = [
        f"  [bold]A (baseline):[/] {escape(id_a[:40])}  [dim]model={escape(str(model_a))}[/]",
        *_extract_context_panel(run_a),
        f"  [bold]B (current):[/]  {escape(id_b[:40])}  [dim]model={escape(str(model_b))}[/]",
        *_extract_context_panel(run_b),
    ]
    console.print()
    console.print(
        Panel(
            "\n".join(header_lines), title="[bold]📊 Run Comparison[/]", border_style="bright_cyan"
        )
    )

    console.print()
    console.print(
        _render_comparison_table(
            comparison["deltas"],
            left_header="A",
            right_header="B",
            added_note="new in B",
        )
    )
    score_line = (
        f"  [bold]Score:  {_format_stored_score(run_a.get('scores') or {})} → "
        f"{_format_stored_score(run_b.get('scores') or {})}[/]"
    )
    console.print(_render_comparison_summary(comparison["summary"], score_line=score_line))
    _print_paired_stats(console, id_a, id_b, {}, {}, [], paired=comparison["paired_stats"])
    _print_mcnemar(console, {}, {}, [], stats=comparison["mcnemar"])
    console.print()


def _format_signed_pct(value: float) -> str:
    return f"{'+' if value > 0 else ''}{value:.2f}"


def _print_paired_stats(
    console: Console,
    id_a: str,
    id_b: str,
    map_a: dict[str, dict],
    map_b: dict[str, dict],
    all_ids: list[str],
    *,
    run_a: Mapping[str, Any] | None = None,
    run_b: Mapping[str, Any] | None = None,
    paired: Mapping[str, Any] | None = None,
) -> None:
    """Display 3-tier paired statistical analysis and targeted re-test hints."""
    if paired is None:
        paired = compute_paired_comparison(map_a, map_b, all_ids, run_a=run_a, run_b=run_b)
    lines: list[str] = []
    if paired["shared_count"] > 0:
        sign_p = paired["sign_p_value"]
        sign_style = "bold green" if sign_p < 0.05 else "dim"
        lines.extend(
            [
                f"  [bold]Paired quality delta:[/] {_format_signed_pct(paired['mean_pct_delta'])} pts, "
                f"95% CI [{_format_signed_pct(paired['ci95_low_pct'])}, {_format_signed_pct(paired['ci95_high_pct'])}] pts "
                f"across {paired['shared_count']} shared scenarios",
                f"  [bold]3-tier exact sign test:[/] [{sign_style}]p={sign_p:.4f}[/]  "
                f"[dim]{len(paired['improved_ids'])} improved, {len(paired['regressed_ids'])} regressed[/]",
            ]
        )
    if infra_ids := paired["infra_excluded_ids"]:
        lines.append(
            f"  [yellow]Excluded infrastructure failures:[/] {len(infra_ids)} "
            f"{'pair' if len(infra_ids) == 1 else 'pairs'} skipped: {', '.join(escape(s) for s in infra_ids)}"
        )
    if discordant_ids := paired["discordant_scenario_ids"]:
        lines.append(
            f"  [bold]Discordant scenario IDs:[/] {len(discordant_ids)} total: {', '.join(escape(s) for s in discordant_ids)}"
        )
    if warnings := (paired.get("comparability_warnings") or []):
        lines.append("  [bold yellow]Comparability warnings:[/]")
        lines.extend(f"    [yellow]⚠ {escape(str(w))}[/]" for w in warnings)

    verdict = paired["verdict"]
    if verdict in _VERDICT_MESSAGES:
        lines.append(_VERDICT_MESSAGES[verdict])
    else:
        qa, qb = escape(shlex.quote(id_a)), escape(shlex.quote(id_b))
        lines.extend(
            [
                "  [bold yellow]Signal vs noise verdict:[/] Inconclusive difference across shared "
                "scenarios (paired sign test); run --retest-diffs or --trials to measure run-to-run variance.",
                "  [dim]Re-test discordant scenarios across multiple trials:[/]",
                f"    [cyan]tool-eval-bench compare {qa} {qb} --retest-diffs --trials 5[/]",
                f"    [cyan]tool-eval-bench run --scenarios-from-diff {qa} {qb} --trials 5[/]",
            ]
        )
    console.print()
    console.print("\n".join(lines))


def _print_mcnemar(
    console: Console,
    map_a: dict[str, dict],
    map_b: dict[str, dict],
    all_ids: list[str],
    *,
    stats: Mapping[str, Any] | None = None,
) -> None:
    """Display McNemar's test for statistical significance."""
    from tool_eval_bench.application.leaderboard import compute_mcnemar_stats

    if stats is None:
        stats = compute_mcnemar_stats(map_a, map_b, all_ids)
    if (n_disc := stats["discordant_pairs"]) == 0:
        console.print(
            "  [dim]McNemar: no discordant pairs — runs are identical (no significance test needed).[/]"
        )
        return
    p_value, sig = stats["p_value"], stats["significant"]
    sig_str = (
        f"[bold green]significant (p={p_value:.4f})[/]"
        if sig
        else f"[dim]not significant (p={p_value:.4f})[/]"
    )
    parts = [
        f"  [bold]McNemar's test:[/] {sig_str}",
        f"  [dim]Discordant pairs: {n_disc} (A→fail: {stats['a_only_pass']}, A→pass: {stats['b_only_pass']}, χ²={stats['chi2']:.2f})[/]",
    ]
    if sig:
        parts.append(f"  [bold]→ {stats['direction']} is statistically better[/]")
    console.print()
    console.print("\n".join(parts))
