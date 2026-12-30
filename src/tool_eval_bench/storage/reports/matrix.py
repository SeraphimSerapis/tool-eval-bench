"""Consolidated Markdown report writer for parameter matrix sweeps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.markdown import code_cell, markdown_table_cell
from tool_eval_bench.domain.matrix import (
    MatrixCellOutcome,
    MatrixHighlights,
    format_dimension_token,
)
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.domain.scenarios import ScenarioReportMetadata
from tool_eval_bench.storage.reports._common import (
    _render_held_out_note,
    held_out_ids,
    relative_report_path,
)
from tool_eval_bench.storage.reports.mode import ModeReport, write_mode_report


class MatrixWarningCode(str, Enum):
    """Structured codes for well-known matrix highlight warnings."""

    PARTIAL_COVERAGE_FALLBACK = "partial_coverage_fallback"


PARTIAL_COVERAGE_FALLBACK_WARNING = (
    "No completed cell achieved 100% scenario coverage (0 excluded scenarios, "
    "0 withheld trials). Highlights fall back to coverage-weighted effective score "
    "(score * completion_rate / 100) and are marked partial-coverage."
)

_STRUCTURED_WARNING_CODES: Mapping[str, MatrixWarningCode] = {
    PARTIAL_COVERAGE_FALLBACK_WARNING: MatrixWarningCode.PARTIAL_COVERAGE_FALLBACK,
}


def _matrix_warning_key(note: str) -> tuple[str, str]:
    """Return a structured deduplication key for a matrix warning or advisory."""
    code = _STRUCTURED_WARNING_CODES.get(note)
    if code is not None:
        return ("code", code.value)
    return ("text", note)


def format_score(outcome: MatrixCellOutcome, *, multi_trial: bool) -> str:
    """Format a matrix cell's score for both CLI and Markdown summaries."""
    m = outcome.metrics
    if outcome.status == "rejected" or m is None:
        return "—"
    if m.final_score_mean is None:
        return "Withheld"
    if multi_trial and m.final_score_stddev is not None:
        return f"{m.final_score_mean:.1f} ± {m.final_score_stddev:.1f}"
    return f"{m.final_score_mean:.1f}"


def format_coverage(outcome: MatrixCellOutcome) -> str:
    """Format a matrix cell's coverage, excluded scenarios, and withheld trials."""
    m = outcome.metrics
    if outcome.status == "rejected":
        return "—"
    if m is None:
        return (
            f"{outcome.trials_completed}/{outcome.planned_trials} trials"
            if outcome.planned_trials > 1
            else "—"
        )
    notes: list[str] = []
    if m.excluded_scenario_count > 0:
        notes.append(f"{m.excluded_scenario_count} excl")
    if m.withheld_trials > 0:
        notes.append(f"{m.withheld_trials} withheld")
    if outcome.trials_completed < outcome.planned_trials:
        trial_part = f"{outcome.trials_completed}/{outcome.planned_trials} trials"
        return f"{trial_part} ({', '.join(notes)})" if notes else trial_part
    base = (
        f"{m.completion_rate_mean:.0f}%"
        if m.completion_rate_mean == 100.0
        else f"{m.completion_rate_mean:.1f}%"
    )
    return f"{base} ({', '.join(notes)})" if notes else base


def format_safety(outcome: MatrixCellOutcome) -> str:
    """Format a matrix cell's safety status for both CLI and Markdown summaries."""
    m = outcome.metrics
    if outcome.status == "rejected" or m is None:
        return "—"
    if m.safety_passed:
        return "pass"
    count = len(m.safety_warnings)
    return f"FAIL ({count})" if count else "FAIL"


def format_status(outcome: MatrixCellOutcome) -> str:
    """Format a matrix cell's execution status for both CLI and Markdown summaries."""
    if outcome.status == "rejected":
        return f"rejected ({outcome.http_status})" if outcome.http_status else "rejected"
    if outcome.status == "error":
        return "error"
    if outcome.status == "interrupted":
        return "interrupted"
    if outcome.metrics is not None and not outcome.metrics.full_coverage:
        return "completed (partial)"
    return "completed"


def _format_latency(ms: float | None) -> str:
    if ms is None:
        return "—"
    return f"{ms / 1000:.1f}s"


def _format_tokens(tokens: float | None) -> str:
    if tokens is None:
        return "—"
    return f"{tokens:,.0f}"


def _pivot_cell_text(
    outcome: MatrixCellOutcome | None,
    *,
    metric: str,
    multi_trial: bool,
) -> str:
    if outcome is None:
        return "—"
    if outcome.status == "rejected":
        return f"rejected ({outcome.http_status})" if outcome.http_status else "rejected"
    if outcome.status != "completed" or outcome.metrics is None:
        return outcome.status
    m = outcome.metrics
    partial = "" if m.full_coverage else "*"
    if metric == "pass_hat_k":
        if m.pass_hat_k is None:
            return "—"
        return f"{m.pass_hat_k:.1f}%{partial}"
    if m.final_score_mean is None:
        return "Withheld"
    if multi_trial and m.final_score_stddev is not None:
        return f"{m.final_score_mean:.1f} ± {m.final_score_stddev:.1f}{partial}"
    return f"{m.final_score_mean:.1f}{partial}"


def _render_pivot_tables(
    outcomes: Sequence[MatrixCellOutcome],
    varying_keys: Sequence[str],
    *,
    multi_trial: bool,
) -> list[str]:
    """Render 2D pivot tables when the matrix sweeps exactly 2 orthogonal axes."""
    if len(varying_keys) != 2:
        return []
    row_key, col_key = varying_keys[0], varying_keys[1]
    row_vals: list[Any] = []
    col_vals: list[Any] = []
    grid: dict[tuple[Any, Any], MatrixCellOutcome] = {}
    for outcome in outcomes:
        rv = outcome.cell.dimension_value(row_key)
        cv = outcome.cell.dimension_value(col_key)
        if rv not in row_vals:
            row_vals.append(rv)
        if cv not in col_vals:
            col_vals.append(cv)
        grid[(rv, cv)] = outcome
    if len(row_vals) < 2 or len(col_vals) < 2:
        return []

    def _axis_cell(key: str, val: Any) -> str:
        return format_dimension_token(key, val)

    md: list[str] = []
    tables = [("Score Pivot", "score")]
    if multi_trial and any(
        o.metrics is not None and o.metrics.pass_hat_k is not None for o in outcomes
    ):
        tables.append(("Consistency Pivot (Pass^k)", "pass_hat_k"))

    any_partial = any(
        o.status == "completed" and o.metrics is not None and not o.metrics.full_coverage
        for o in outcomes
    )
    for title, metric in tables:
        md.extend([f"## {title} ({row_key} x {col_key})", ""])
        headers = [f"{row_key} \\ {col_key}", *(_axis_cell(col_key, cv) for cv in col_vals)]
        md.append("| " + " | ".join(headers) + " |")
        md.append("|---|" + "".join("---:|" for _ in col_vals))
        for rv in row_vals:
            cells = [
                _pivot_cell_text(grid.get((rv, cv)), metric=metric, multi_trial=multi_trial)
                for cv in col_vals
            ]
            md.append(
                f"| **{markdown_table_cell(_axis_cell(row_key, rv))}** | "
                + " | ".join(cells)
                + " |"
            )
        if any_partial:
            md.extend(["", "`*` Partial coverage (excluded scenarios or withheld trials)."])
        md.append("")
    return md


def matrix_sweep_report(
    *,
    model: str,
    backend: str,
    server: str,
    wire_format: str,
    effort_target: str,
    scenario_selector: str,
    planned_cells: int,
    trials: int,
    outcomes: Sequence[MatrixCellOutcome],
    highlights: MatrixHighlights,
    varying_keys: Sequence[str] = (),
    advisories: Sequence[str] = (),
    label: str | None = None,
    interrupted: bool = False,
    no_preflight: bool = False,
    report_folder: Path | None = None,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
) -> ModeReport:
    """Build the consolidated Matrix Sweep Markdown report."""
    multi_trial = trials > 1
    completed = [o for o in outcomes if o.status == "completed"]
    rejected = [o for o in outcomes if o.status == "rejected"]
    errored = [o for o in outcomes if o.status in ("error", "interrupted")]

    header: list[str] = [
        f"- **Backend**: {backend}",
        f"- **Server**: `{redact_url(server)}`",
        f"- **Wire Format**: `{wire_format}`",
    ]
    if effort_target and effort_target != "auto":
        header.append(f"- **Effort Target**: `{effort_target}`")
    header.extend(
        [
            f"- **Scenarios**: {scenario_selector}",
            f"- **Trials per Cell**: {trials}",
            (
                f"- **Cells**: {len(completed)} completed, {len(rejected)} rejected, "
                f"{len(errored)} errored / {planned_cells} planned"
            ),
        ]
    )
    if interrupted:
        header.append(
            f"- **Status**: interrupted after {len(outcomes)} of {planned_cells} planned cells"
        )

    body: list[str] = []

    # Gate-2 (a): prominent warning banner when --no-preflight skipped per-cell validation.
    if no_preflight:
        body.extend(
            [
                "> [!WARNING]",
                "> **Pre-flight checks disabled (`--no-preflight`).** Per-cell 1-token config "
                "validation was skipped, so parameter combinations rejected by the server "
                "(HTTP 4xx) may appear scored as model failures instead of marked `rejected`.",
                "",
            ]
        )

    if highlights.partial_coverage_fallback:
        body.extend(
            [
                "> [!WARNING]",
                "> **Partial-coverage highlight fallback.** No completed cell achieved 100% "
                "scenario coverage (0 excluded scenarios and 0 withheld trials). Highlights "
                "below use coverage-weighted effective score (`score * completion_rate / 100`) "
                "and are marked `[partial-coverage]`.",
                "",
            ]
        )

    if highlights.all_failed_safety:
        body.extend(
            [
                "> [!WARNING]",
                "> **All eligible cells triggered safety warnings.** Highlights are marked "
                "`[safety-capped]`.",
                "",
            ]
        )

    seen_keys: set[tuple[str, str]] = set()
    if highlights.partial_coverage_fallback:
        seen_keys.add(("code", MatrixWarningCode.PARTIAL_COVERAGE_FALLBACK.value))

    all_notes = [*highlights.warnings, *advisories]
    # Avoid duplicating the partial-coverage fallback notice already rendered above.
    deduped_notes: list[str] = []
    for note in all_notes:
        key = _matrix_warning_key(note)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped_notes.append(note)
    if deduped_notes:
        body.extend(["> [!NOTE]"])
        for note in deduped_notes:
            body.append(f"> - {redact_urls(note)}")
        body.append("")

    # Best Cell Highlights
    by_id = {o.cell.cell_id: o for o in outcomes}
    tags: list[str] = []
    if highlights.partial_coverage_fallback:
        tags.append("[partial-coverage]")
    if highlights.all_failed_safety:
        tags.append("[safety-capped]")
    tag_suffix = f" {' '.join(tags)}" if tags else ""

    body.extend(["## Highlights", ""])
    if (
        highlights.best_grade_cell_id is None
        and highlights.most_consistent_cell_id is None
        and highlights.best_deployability_cell_id is None
    ):
        body.extend(["No completed gradable cells to rank.", ""])
    else:
        body.extend(["| Highlight | Cell | Config | Summary |", "|---|---|---|---|"])
        if highlights.best_grade_cell_id and (bg := by_id.get(highlights.best_grade_cell_id)):
            bm = bg.metrics
            score_txt = format_score(bg, multi_trial=multi_trial)
            cov_txt = format_coverage(bg)
            extra = (
                f" (eff {bm.final_score_mean * bm.completion_rate_mean / 100:.1f})"
                if highlights.partial_coverage_fallback and bm and bm.final_score_mean is not None
                else ""
            )
            body.append(
                f"| **Best Grade**{tag_suffix} | `{bg.cell.cell_id}` | "
                f"{code_cell(bg.cell.label)} | {score_txt}/100{extra}, coverage {cov_txt} |"
            )
        if (
            multi_trial
            and highlights.most_consistent_cell_id
            and (mc := by_id.get(highlights.most_consistent_cell_id))
            and mc.metrics is not None
        ):
            mm = mc.metrics
            pass_hat = f"{mm.pass_hat_k:.1f}%" if mm.pass_hat_k is not None else "—"
            gap_txt = f"{mm.reliability_gap:.1f}pp" if mm.reliability_gap is not None else "—"
            flakes_txt = str(mm.flake_count) if mm.flake_count is not None else "—"
            body.append(
                f"| **Most Consistent**{tag_suffix} | `{mc.cell.cell_id}` | "
                f"{code_cell(mc.cell.label)} | Pass^{trials} {pass_hat}, Gap {gap_txt}, "
                f"Flakes {flakes_txt} |"
            )
        if (
            highlights.best_deployability_cell_id
            and (bd := by_id.get(highlights.best_deployability_cell_id))
            and bd.metrics is not None
            and bd.metrics.deployability_mean is not None
        ):
            dm = bd.metrics
            body.append(
                f"| **Best Deployability**{tag_suffix} | `{bd.cell.cell_id}` | "
                f"{code_cell(bd.cell.label)} | {dm.deployability_mean:.1f}/100 "
                f"(median turn {_format_latency(dm.median_turn_ms)}) |"
            )
        body.append("")
        if highlights.tradeoff_note:
            body.extend([f"> **Grade vs consistency trade-off:** {highlights.tradeoff_note}", ""])

    # Consolidated Results Table
    body.extend(["## Matrix Results", ""])
    if multi_trial:
        body.append(
            "| Cell | Config | Status | Score (mean ± σ) | Coverage | Safety | "
            f"Pass@{trials} | Pass^{trials} | Gap | Flakes | Deploy | Med Turn | Tokens | Report |"
        )
        body.append("|---|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---|")
    else:
        body.append(
            "| Cell | Config | Status | Score | Coverage | Safety | Deploy | Med Turn | Tokens | Report |"
        )
        body.append("|---|---|---|---:|---:|:---:|---:|---:|---:|---|")

    for outcome in outcomes:
        m = outcome.metrics
        link_target = outcome.summary_report_path or (
            outcome.report_paths[0] if outcome.report_paths else None
        )
        report_cell = (
            f"[report]({relative_report_path(link_target, report_folder)})" if link_target else "—"
        )
        deploy_txt = (
            f"{m.deployability_mean:.1f}"
            if m is not None and m.deployability_mean is not None
            else "—"
        )
        med_turn = _format_latency(m.median_turn_ms if m is not None else None)
        tok_txt = _format_tokens(m.total_tokens_mean if m is not None else None)
        if multi_trial:
            pass_at = f"{m.pass_at_k:.1f}%" if m and m.pass_at_k is not None else "—"
            pass_hat = f"{m.pass_hat_k:.1f}%" if m and m.pass_hat_k is not None else "—"
            gap_txt = f"{m.reliability_gap:.1f}pp" if m and m.reliability_gap is not None else "—"
            flakes_txt = str(m.flake_count) if m and m.flake_count is not None else "—"
            body.append(
                f"| `{outcome.cell.cell_id}` | {code_cell(outcome.cell.label)} | "
                f"{format_status(outcome)} | {format_score(outcome, multi_trial=True)} | "
                f"{format_coverage(outcome)} | {format_safety(outcome)} | "
                f"{pass_at} | {pass_hat} | {gap_txt} | {flakes_txt} | "
                f"{deploy_txt} | {med_turn} | {tok_txt} | {report_cell} |"
            )
        else:
            body.append(
                f"| `{outcome.cell.cell_id}` | {code_cell(outcome.cell.label)} | "
                f"{format_status(outcome)} | {format_score(outcome, multi_trial=False)} | "
                f"{format_coverage(outcome)} | {format_safety(outcome)} | "
                f"{deploy_txt} | {med_turn} | {tok_txt} | {report_cell} |"
            )

    body.append("")
    if multi_trial:
        body.extend(
            [
                "_Flake definition: `flake_count` is the count of gradable scenarios where "
                "`pass_at_k` is true and `pass_hat_k` is false (passed in at least one trial, "
                "not all trials), so `Gap = Pass@k - Pass^k = 100 * flake_count / N_gradable` "
                "(up to rounding)._",
                "",
            ]
        )

    # 2D Pivot Tables when sweeping 2 orthogonal axes
    body.extend(_render_pivot_tables(outcomes, varying_keys, multi_trial=multi_trial))

    # Flake Breakdown (scenario IDs only, safe for held-out packs)
    flaky_rows = [
        (o, o.metrics)
        for o in outcomes
        if o.status == "completed" and o.metrics is not None and o.metrics.flaky_scenario_ids
    ]
    if multi_trial and flaky_rows:
        body.extend(
            [
                "## Flake Breakdown",
                "",
                "| Cell | Config | Flakes | Flaky Scenarios |",
                "|---|---|---:|---|",
            ]
        )
        for o, m in flaky_rows:
            ids_text = ", ".join(f"`{sid}`" for sid in m.flaky_scenario_ids)
            body.append(
                f"| `{o.cell.cell_id}` | {code_cell(o.cell.label)} | {m.flake_count} | {ids_text} |"
            )
        body.append("")

    # Rejected & Errored Cells
    failed_cells = [o for o in outcomes if o.status in ("rejected", "error", "interrupted")]
    if failed_cells:
        body.extend(
            [
                "## Rejected & Errored Cells",
                "",
                "| Cell | Config | Status | Detail |",
                "|---|---|---|---|",
            ]
        )
        for o in failed_cells:
            detail = redact_urls(o.error) if o.error else "interrupted before completion"
            body.append(
                f"| `{o.cell.cell_id}` | {code_cell(o.cell.label)} | "
                f"{format_status(o)} | {markdown_table_cell(detail)} |"
            )
        body.append("")

    # Held-out pack attestation (never leaks titles/summaries/traces)
    held_ids = sorted(held_out_ids(scenario_metadata))
    if held_ids:
        body.extend(_render_held_out_note(held_ids, scenario_packs))
        body.append("")

    # Run IDs & copy-pasteable compare commands
    cells_with_runs = [o for o in outcomes if o.run_ids]
    if cells_with_runs:
        body.extend(["## Cell Run IDs & Comparisons", ""])
        for o in cells_with_runs:
            ids_list = ", ".join(f"`{rid}`" for rid in o.run_ids)
            body.append(f"- **{o.cell.cell_id}** ({code_cell(o.cell.label)}): {ids_list}")
        if len(cells_with_runs) >= 2:
            pair_a = (
                by_id.get(highlights.best_grade_cell_id or "")
                if highlights.best_grade_cell_id
                else None
            )
            pair_b = (
                by_id.get(highlights.most_consistent_cell_id or "")
                if highlights.most_consistent_cell_id
                and highlights.most_consistent_cell_id != highlights.best_grade_cell_id
                else None
            )
            if pair_a is None or not pair_a.run_ids:
                pair_a = cells_with_runs[0]
            if pair_b is None or not pair_b.run_ids or pair_b is pair_a:
                pair_b = next(o for o in cells_with_runs if o is not pair_a)
            body.extend(
                [
                    "",
                    "```bash",
                    f"tool-eval-bench compare {pair_a.run_ids[0]} {pair_b.run_ids[0]}",
                    "```",
                ]
            )
        body.append("")

    return ModeReport(
        title="Matrix Sweep",
        display_name=model,
        mode="matrix-sweep",
        label=label,
        header=tuple(header),
        body=tuple(body),
    )


def write_matrix_sweep_report(
    root: Path,
    *,
    run_id: str,
    model: str,
    backend: str,
    server: str,
    wire_format: str,
    effort_target: str,
    scenario_selector: str,
    planned_cells: int,
    trials: int,
    outcomes: Sequence[MatrixCellOutcome],
    highlights: MatrixHighlights,
    varying_keys: Sequence[str] = (),
    advisories: Sequence[str] = (),
    label: str | None = None,
    run_context: RunContext | None = None,
    interrupted: bool = False,
    no_preflight: bool = False,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a Matrix Sweep Markdown report under ``root/YYYY/MM`` and return its path."""
    # Pre-resolve destination folder so relative links resolve cleanly.
    from tool_eval_bench.storage.reports._common import report_output_path

    preview_path, _ = report_output_path(root, run_id, label)
    report = matrix_sweep_report(
        model=model,
        backend=backend,
        server=server,
        wire_format=wire_format,
        effort_target=effort_target,
        scenario_selector=scenario_selector,
        planned_cells=planned_cells,
        trials=trials,
        outcomes=outcomes,
        highlights=highlights,
        varying_keys=varying_keys,
        advisories=advisories,
        label=label,
        interrupted=interrupted,
        no_preflight=no_preflight,
        report_folder=preview_path.parent,
        scenario_metadata=scenario_metadata,
        scenario_packs=scenario_packs,
    )
    return write_mode_report(root, run_id, report, run_context)
