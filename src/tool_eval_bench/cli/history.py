"""CLI sub-commands: run history listing, diff, and comparison."""

from __future__ import annotations

import shlex
import sys
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.application.comparison import (
    build_run_comparison,
    compute_paired_comparison,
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


def print_diff(
    console: Console,
    current_results: list,
    diff_run_id: str,
    *,
    held_out_ids: AbstractSet[str] = frozenset(),
) -> None:
    """Compare current results against a previous run and print a diff table."""
    from rich.panel import Panel
    from rich.table import Table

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

    prev_map = {r["scenario_id"]: r for r in prev_results}
    improved = regressed = unchanged = new_scenarios = 0

    table = Table(
        title=f"[bold]Diff vs {escape(diff_run_id[:30])}…[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
        expand=True,
    )
    for col, kw in (
        ("ID", {"width": 6, "no_wrap": True}),
        ("Scenario", {"min_width": 20, "no_wrap": True}),
        ("Prev", {"justify": "center", "width": 6}),
        ("→", {"justify": "center", "width": 3}),
        ("Now", {"justify": "center", "width": 6}),
        ("Δ", {"justify": "center", "width": 6}),
        ("Time Δ", {"justify": "right", "width": 8}),
        ("Note", {"ratio": 1}),
    ):
        table.add_column(col, **kw)

    for cr in current_results:
        sc_id = cr.scenario_id
        prev = prev_map.get(sc_id)
        cur_pts, cur_status, cur_dur = cr.points, cr.status.value, cr.duration_seconds
        is_held_out = (
            sc_id in held_out_ids
            or bool(getattr(cr, "held_out", False))
            or bool(prev and prev.get("held_out"))
        )
        summary_cell = HELD_OUT if is_held_out else escape(cr.summary[:30])
        if prev is None:
            new_scenarios += 1
            table.add_row(
                escape(sc_id),
                summary_cell,
                "[dim]—[/]",
                "→",
                f"[bold]{cur_pts}[/]/2",
                "[dim]new[/]",
                "",
                "[dim]new scenario[/]",
            )
            continue

        prev_pts = int(prev.get("points") or 0)
        prev_status = prev.get("status") or "fail"
        prev_dur = float(prev.get("duration_seconds") or 0.0)
        delta = cur_pts - prev_pts
        if delta > 0:
            improved += 1
            delta_str, note = f"[bold green]+{delta}[/]", "[green]✅ improved[/]"
        elif delta < 0:
            regressed += 1
            delta_str, note = f"[bold red]{delta}[/]", "[red]❌ regressed[/]"
        else:
            unchanged += 1
            delta_str, note = "[dim]=[/]", ""

        dur_delta = cur_dur - prev_dur
        dur_str = f"[dim]{'+' if dur_delta >= 0 else ''}{dur_delta:.1f}s[/]" if prev_dur > 0 else ""
        table.add_row(
            escape(sc_id),
            summary_cell if delta != 0 else f"[dim]{summary_cell}[/]",
            f"[dim]{STATUS_SYMBOLS.get(prev_status, '?')} {prev_pts}[/]",
            "→",
            f"{STATUS_SYMBOLS.get(cur_status, '?')} [bold]{cur_pts}[/]",
            delta_str,
            dur_str,
            note,
        )

    console.print()
    console.print(table)

    cur_ids = {cr.scenario_id for cr in current_results}
    cur_total = sum(r.points for r in current_results if r.scenario_id in prev_map)
    prev_total = sum(int(r.get("points") or 0) for r in prev_results if r["scenario_id"] in cur_ids)
    total_delta = cur_total - prev_total
    delta_color = "green" if total_delta > 0 else ("red" if total_delta < 0 else "dim")
    summary = (
        f"  [green]↑ {improved} improved[/]  [red]↓ {regressed} regressed[/]  [dim]= {unchanged} unchanged[/]"
        + (f"  [cyan]+ {new_scenarios} new[/]" if new_scenarios else "")
        + f"\n  [bold]Points: {prev_total} → {cur_total} ([{delta_color}]{'+' if total_delta > 0 else ''}{total_delta}[/])[/]"
    )
    console.print(Panel(summary, border_style="bright_cyan", padding=(0, 2)))
    console.print()


def compare_runs(console: Console, run_id_a: str, run_id_b: str) -> None:
    """Compare two stored runs from SQLite and print a diff table."""
    from rich.panel import Panel
    from rich.table import Table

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

    table = Table(show_header=True, header_style="bold", border_style="bright_cyan", expand=True)
    for col, kw in (
        ("ID", {"width": 6, "no_wrap": True}),
        ("A", {"justify": "center", "width": 8}),
        ("→", {"justify": "center", "width": 3}),
        ("B", {"justify": "center", "width": 8}),
        ("Δ", {"justify": "center", "width": 6}),
        ("Time Δ", {"justify": "right", "width": 8}),
        ("Note", {"ratio": 1}),
    ):
        table.add_column(col, **kw)

    _outcome_cells = {
        "excluded": ("[yellow]skip[/]", "[yellow]infrastructure failure excluded[/]"),
        "unchanged": ("[dim]=[/]", ""),
    }
    for entry in comparison["deltas"]:
        sc_id, outcome, ra, rb = entry["scenario_id"], entry["outcome"], entry["a"], entry["b"]
        if outcome == "removed" and ra:
            table.add_row(
                escape(sc_id),
                f"[dim]{int(ra.get('points') or 0)}/2[/]",
                "→",
                "[dim]—[/]",
                "",
                "",
                "[dim]removed in B[/]",
            )
            continue
        if outcome == "added" and rb:
            table.add_row(
                escape(sc_id),
                "[dim]—[/]",
                "→",
                f"[bold]{int(rb.get('points') or 0)}/2[/]",
                "[dim]new[/]",
                "",
                "[dim]new in B[/]",
            )
            continue
        if ra is None or rb is None:
            continue
        pts_a, pts_b = int(ra.get("points") or 0), int(rb.get("points") or 0)
        dur_a, dur_b = (
            float(ra.get("duration_seconds") or 0.0),
            float(rb.get("duration_seconds") or 0.0),
        )
        p_delta = entry["points_delta"]
        if outcome == "improved":
            delta_str, note = f"[bold green]+{p_delta}[/]", "[green]improved[/]"
        elif outcome == "regressed":
            delta_str, note = f"[bold red]{p_delta}[/]", "[red]regressed[/]"
        else:
            delta_str, note = _outcome_cells[outcome]
        dur_delta = dur_b - dur_a
        dur_str = f"[dim]{'+' if dur_delta >= 0 else ''}{dur_delta:.1f}s[/]" if dur_a > 0 else ""
        table.add_row(
            escape(sc_id),
            f"[dim]{STATUS_SYMBOLS.get(ra.get('status') or 'fail', '?')} {pts_a}[/]",
            "→",
            f"{STATUS_SYMBOLS.get(rb.get('status') or 'fail', '?')} [bold]{pts_b}[/]",
            delta_str,
            dur_str,
            note,
        )

    console.print()
    console.print(table)

    sd = comparison["summary"]
    total_delta = sd["total_delta"]
    delta_color = "green" if total_delta > 0 else ("red" if total_delta < 0 else "dim")
    summary_text = (
        f"  [green]↑ {sd['improved']} improved[/]  [red]↓ {sd['regressed']} regressed[/]  [dim]= {sd['unchanged']} unchanged[/]\n"
        f"  [bold]Points: {sd['total_points_a']} → {sd['total_points_b']} ([{delta_color}]{'+' if total_delta > 0 else ''}{total_delta}[/])[/]\n"
        f"  [bold]Score:  {_format_stored_score(run_a.get('scores') or {})} → {_format_stored_score(run_b.get('scores') or {})}[/]"
    )
    console.print(Panel(summary_text, border_style="bright_cyan", padding=(0, 2)))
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
