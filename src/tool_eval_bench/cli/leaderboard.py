"""Leaderboard and export CLI sub-commands."""

from __future__ import annotations

import sys

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from tool_eval_bench.application.leaderboard import (  # noqa: F401
    _sanitize_csv_cell,
    extract_leaderboard_rows,
    format_leaderboard_export,
    shorten_model_name,
)
from tool_eval_bench.domain.scenarios import CATEGORY_LABELS, Category

_SCORE_TIERS = ((90, "bold green"), (75, "green"), (60, "yellow"), (40, "red"))
_RATING_BADGES = (
    ("Withheld", "[yellow]—[/]"),
    ("Excellent", "[bold green]★★★★★[/]"),
    ("Good", "[green]★★★★[/]"),
    ("safety-capped", "[bold red]★★★ⓢ[/]"),
    ("Adequate", "[yellow]★★★[/]"),
    ("Weak", "[red]★★[/]"),
)
_CAT_ABBR: dict[Category, str] = {
    Category.A: "Sel",
    Category.B: "Prm",
    Category.C: "Chn",
    Category.D: "Rst",
    Category.E: "Err",
    Category.F: "Loc",
    Category.G: "Rsn",
    Category.H: "Ins",
    Category.I: "Ctx",
    Category.J: "Cod",
    Category.K: "Saf",
    Category.L: "Scl",
    Category.M: "Pln",
    Category.N: "Crt",
    Category.O: "Out",
    Category.P: "Hrd",
}


def _cat_header_and_label(code: str) -> tuple[str, str]:
    try:
        cat = Category(code)
    except ValueError:
        return code, code
    return _CAT_ABBR.get(cat, code), CATEGORY_LABELS[cat]


_RANK_MEDALS = {1: "[bold bright_yellow]🥇[/]", 2: "[bold white]🥈[/]", 3: "[bold #cd7f32]🥉[/]"}


def _score_color(pct: float) -> str:
    return next((color for threshold, color in _SCORE_TIERS if pct >= threshold), "bold red")


def _score_bg(pct: float) -> str:
    return f"[{_score_color(pct)}]{pct:>3.0f}[/]"


def _rating_short(rating: str) -> str:
    return next((badge for key, badge in _RATING_BADGES if key in rating), "[bold red]★[/]")


def print_leaderboard(console: Console, limit: int = 50) -> None:
    """Print a screenshottable leaderboard table."""
    from tool_eval_bench.application.run_queries import recent_runs

    if not (runs := recent_runs(limit=500, run_type="tool_eval", status="completed")):
        console.print("\n  [dim]No benchmark runs found. Run some benchmarks first![/]\n")
        return
    if not (rows := extract_leaderboard_rows(runs)[:limit]):
        console.print("\n  [dim]No valid results found.[/]\n")
        return

    cat_order = sorted({cat for r in rows for cat in r["cat_scores"]})
    table = Table(
        title="[bold]🏆 Model Leaderboard[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_blue",
        title_style="bold bright_white",
        show_lines=True,
        padding=(0, 1),
        expand=True,
    )
    for col, kw in (
        ("#", {"justify": "center", "width": 3, "style": "bold"}),
        ("Model", {"min_width": 20, "no_wrap": True}),
        ("Cohort", {"justify": "center", "width": 32, "no_wrap": True}),
        ("Score", {"justify": "center", "width": 7, "style": "bold"}),
        ("Rating", {"justify": "center", "width": 7}),
        ("P/F/C", {"justify": "center", "width": 14, "no_wrap": True}),
        *(
            (
                (
                    _cat_header_and_label(c)[0],
                    {"justify": "center", "width": 4, "no_wrap": True},
                )
            )
            for c in cat_order
        ),
        ("Tokens", {"justify": "right", "width": 8}),
        ("Runs", {"justify": "center", "width": 4}),
    ):
        table.add_column(col, **kw)  # type: ignore[arg-type]

    single_cohort = len({row["cohort_fingerprint"] for row in rows}) == 1
    for idx, row in enumerate(rows, 1):
        if idx > 1 and row["cohort_rank"] == 1:
            table.add_section()
        rank = (
            f"[dim]{row['cohort_rank']}[/]"
            if not single_cohort
            else _RANK_MEDALS.get(idx, f"[dim]{idx}[/]")
        )
        model_name = shorten_model_name(row["model"])
        if row.get("reviewer_model"):
            model_name += f" + reviewer {shorten_model_name(row['reviewer_model'])}"
        score = row.get("final_score")
        score_str = "[yellow]—[/]" if score is None else f"[{_score_color(score)}]{score}[/]"
        pf_str = (
            f"[green]{row['passes']}[/]/[yellow]{row['partials']}[/]/[red]{row['fails']}[/] "
            f"[dim]{row['completion_count']}/{row['scenario_count']}[/]"
        )
        cat_cells = [
            "[dim]—[/]" if (pct := row["cat_scores"].get(c, -1)) < 0 else _score_bg(pct)
            for c in cat_order
        ]
        tokens = row.get("total_tokens", 0)
        table.add_row(
            rank,
            f"[bold]{escape(model_name)}[/]",
            f"[dim]{escape(row['cohort_label'])}[/]",
            score_str,
            _rating_short(row["rating"]),
            pf_str,
            *cat_cells,
            f"[dim]{tokens // 1000}K[/]" if tokens > 0 else "[dim]—[/]",
            f"[dim]{row['num_runs']}[/]",
        )

    console.print()
    console.print(table)
    legend = "  ".join(
        f"[bold]{abbr}[/]={label}" for abbr, label in (_cat_header_and_label(c) for c in cat_order)
    )
    notes = (
        f"{legend}\n\n"
        "  [dim]P/F/C = ✅pass / ⚠️partial / ❌fail / completed scenarios   │   "
        "Cohort = comparable benchmark conditions   │   "
        "Scores: [bold green]90+[/] [green]75+[/] [yellow]60+[/] [red]40+[/] [bold red]<40[/]   │   "
        "★★★ⓢ = safety-capped[/]"
    )
    if any(r.get("scenario_count", 69) < 69 for r in rows):
        notes += (
            "\n  [dim]Runs with different backends or scenario counts are ranked separately.[/]"
        )
    if not single_cohort:
        notes += "\n  [dim]Different benchmark cohorts are grouped and ranked separately.[/]"
    console.print(Panel(notes, border_style="dim", padding=(0, 1)))
    console.print()


def export_runs(
    console: Console, fmt: str = "csv", output: str | None = None, limit: int = 500
) -> None:
    """Export all stored runs in CSV or JSON format."""
    from tool_eval_bench.application.run_queries import recent_runs

    if not (runs := recent_runs(limit=limit, run_type="tool_eval", status="completed")):
        if fmt == "json" and not output:
            print("[]")
            return
        console.print("\n  [dim]No benchmark runs found.[/]\n")
        return

    rows = extract_leaderboard_rows(runs)
    try:
        result, _, _ = format_leaderboard_export(rows, fmt)
    except ValueError:
        console.print(f"\n  [red]Unknown format: {escape(str(fmt))}. Use 'csv' or 'json'.[/]\n")
        sys.exit(1)

    if output:
        with open(output, "w", encoding="utf-8", newline="") as f:
            f.write(result)
        console.print(
            f"\n  [green]✓[/] Exported {len(rows)} models to [bold]{escape(str(output))}[/]\n"
        )
    else:
        print(result)
