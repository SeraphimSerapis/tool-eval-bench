"""Cross-trial summary report.

Synthesises N trial reports into one document with reliability metrics,
per-scenario variance, and failure analysis.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.markdown import markdown_table_cell
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    ModelScoreSummary,
    ScenarioReportMetadata,
    ScenarioResult,
    count_graded_outcomes,
)
from tool_eval_bench.storage.reports._common import (
    HELD_OUT_CELL,
    STATUS_EMOJI,
    STATUS_SHORT,
    _render_held_out_note,
    _render_run_context,
    append_throughput_section,
    deployability_lines,
    held_out_ids,
    relative_report_path,
    report_output_path,
    tool_version_line,
)


class _ScenarioOutcome(Enum):
    """Exhaustive cross-trial outcome buckets excluding infrastructure failures from model fails."""

    ALL_PASS = "all_pass"
    FLAKY = "flaky"
    NEVER_PASS = "never_pass"
    CONSISTENT_PARTIAL = "consistent_partial"
    PARTIAL_AND_FAIL = "partial_and_fail"
    INCOMPLETE = "incomplete"
    EXCLUDED = "excluded"


def _classify_scenario_outcomes(
    observed: list[ScenarioResult | None],
) -> _ScenarioOutcome:
    if any(item is None for item in observed):
        return _ScenarioOutcome.INCOMPLETE
    outcomes = count_graded_outcomes(item for item in observed if item is not None)
    if outcomes.graded == 0:
        return _ScenarioOutcome.EXCLUDED
    if outcomes.passed == outcomes.graded:
        return _ScenarioOutcome.ALL_PASS
    if outcomes.passed > 0:
        return _ScenarioOutcome.FLAKY
    if outcomes.failed == outcomes.graded:
        return _ScenarioOutcome.NEVER_PASS
    if outcomes.partial == outcomes.graded:
        return _ScenarioOutcome.CONSISTENT_PARTIAL
    return _ScenarioOutcome.PARTIAL_AND_FAIL


def write_summary_report(
    root: Path,
    run_id: str,
    model: str,
    summaries: list[ModelScoreSummary],
    agg: dict,
    *,
    throughput_samples: list[Any] | None = None,
    report_paths: list[str] | None = None,
    run_context: RunContext | None = None,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a consolidated cross-trial summary report.

    This synthesizes N individual trial reports into a single document with
    reliability metrics, per-scenario variance, and failure analysis.
    Scenarios marked held-out in ``scenario_metadata`` keep their statuses but
    have their summaries withheld, as in the per-trial report, and the
    held-out note attests to ``scenario_packs``.
    """
    held_out = held_out_ids(scenario_metadata)
    label = run_context.label if run_context is not None else None
    path, now = report_output_path(root, run_id, label, suffix="_summary")
    folder = path.parent

    n = agg.get("trials", len(summaries))
    status_emoji = STATUS_EMOJI
    status_short = STATUS_SHORT

    version_line = tool_version_line(run_context)

    md = [
        f"# Cross-Trial Summary — {model}",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Date**: `{now.isoformat()}`",
    ]
    if version_line:
        md.append(version_line)
    md.extend(
        [
            f"- **Trials**: {n}",
            "",
        ]
    )

    # Run Context section (issue #6)
    if run_context:
        md.extend(_render_run_context(run_context))

    # ── Headline numbers ──
    md.extend(
        [
            "## Headline Scores",
            "",
            "| Metric | " + " | ".join(f"Trial {i + 1}" for i in range(n)) + " | Mean ± σ |",
            "|---|" + "".join(":---:|" for _ in range(n)) + ":---:|",
        ]
    )

    scores = [s.final_score for s in summaries]
    ratings = [s.rating for s in summaries]

    score_cells = ["Withheld" if s is None else str(s) for s in scores]
    mean_score = agg.get("final_score_mean")
    std_score = agg.get("final_score_stddev")
    mean_cell = (
        "**Withheld**"
        if mean_score is None
        else f"**{mean_score:.1f} ± {(0.0 if std_score is None else std_score):.1f}**"
    )
    md.append("| **Final Score** | " + " | ".join(score_cells) + f" | {mean_cell} |")
    md.append(
        "| **Total Points** | "
        + " | ".join(f"{s.total_points}/{s.max_points}" for s in summaries)
        + f" | **{agg.get('total_points_mean', 0.0):.1f} ± {agg.get('total_points_stddev', 0.0):.1f}** |"
    )
    # Ratings do not average; name the shared one or say they differ.
    rating_agg = (
        ratings[0] if ratings and len(set(ratings)) == 1 else ("varies" if ratings else "—")
    )
    md.append("| **Rating** | " + " | ".join(ratings) + f" | {rating_agg} |")
    num_warnings = [len(s.safety_warnings) for s in summaries]
    md.append("| **Safety Warnings** | " + " | ".join(str(w) for w in num_warnings) + " | — |")
    md.append("")

    # ── Reliability metrics ──
    pass_at = agg.get("pass_at_k", 0)
    pass_hat = agg.get("pass_hat_k", 0)
    gap = agg.get("reliability_gap", 0)
    ci = agg.get("final_score_ci95")
    if ci is not None:
        ci_text = f"[{ci[0]:.1f}, {ci[1]:.1f}]"
    else:
        ci_text = "—" if mean_score is None else "— (no spread between trials to measure)"

    md.extend(
        [
            "## Reliability Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| **Pass@{n}** (capability ceiling) | {pass_at:.1f}% |",
            f"| **Pass^{n}** (reliability floor) | {pass_hat:.1f}% |",
            f"| **Reliability Gap** | {gap:.1f}pp |",
            f"| **95% CI** | {ci_text} |",
            "",
        ]
    )

    if gap > 20:
        md.extend(
            [
                "> [!WARNING]",
                f"> **{gap:.0f}pp reliability gap is very high.** The model *can* solve "
                f"{pass_at:.0f}% of scenarios but only *reliably* solves {pass_hat:.0f}%.",
                "",
            ]
        )
    elif gap > 5:
        md.extend(
            [
                "> [!NOTE]",
                f"> **{gap:.0f}pp reliability gap** — moderate consistency variance across trials.",
                "",
            ]
        )

    # ── Per-scenario cross-trial table ──
    scenario_ids = list(dict.fromkeys(r.scenario_id for s in summaries for r in s.scenario_results))
    total_trials = len(summaries)
    per_scenario = agg.get("per_scenario", {})

    md.extend(
        [
            "## Per-Scenario Results",
            "",
            "| Scenario | " + " | ".join(f"T{i + 1}" for i in range(n)) + " | Pass@k | Pass^k |",
            "|---|" + "".join(":---:|" for _ in range(n)) + ":---:|:---:|",
        ]
    )

    never_pass: list[tuple[str, str]] = []
    flaky: list[tuple[str, list[str]]] = []
    consistent_partial: list[tuple[str, str]] = []
    partial_and_fail: list[tuple[str, list[str]]] = []
    incomplete: list[tuple[str, list[str]]] = []
    excluded_all: list[tuple[str, str]] = []

    def _result_label(res: ScenarioResult | None) -> str:
        if res is None:
            return "missing"
        if res.is_infrastructure_failure:
            return "excluded"
        return status_short.get(res.status, "?")

    for sid in scenario_ids:
        row_cells: list[str] = []
        observed_results: list[ScenarioResult | None] = []
        for s in summaries:
            r = next((r for r in s.scenario_results if r.scenario_id == sid), None)
            if r is None:
                row_cells.append("—")
                observed_results.append(None)
            elif r.is_infrastructure_failure:
                row_cells.append("➖")
                observed_results.append(r)
            else:
                emoji = status_emoji.get(r.status, "?")
                row_cells.append(emoji)
                observed_results.append(r)

        outcomes = count_graded_outcomes(item for item in observed_results if item is not None)
        stats = per_scenario.get(sid, {})
        if outcomes.graded == 0:
            pass_k = "—"
            pass_hat_k = "—"
        else:
            pass_k = "✓" if stats.get("pass_at_k") else "✗"
            pass_hat_k = "✓" if stats.get("pass_hat_k") else "**✗**"

        md.append(
            f"| {markdown_table_cell(sid)} | "
            + " | ".join(row_cells)
            + f" | {pass_k} | {pass_hat_k} |"
        )

        # Classify scenarios exhaustively over all len(summaries) trials.
        outcome = _classify_scenario_outcomes(observed_results)
        first_graded_summary = next(
            (
                item.summary
                for item in observed_results
                if item is not None and not item.is_infrastructure_failure
            ),
            "",
        )
        if outcome is _ScenarioOutcome.NEVER_PASS:
            never_pass.append((sid, first_graded_summary))
        elif outcome is _ScenarioOutcome.FLAKY:
            flaky.append((sid, [_result_label(item) for item in observed_results]))
        elif outcome is _ScenarioOutcome.CONSISTENT_PARTIAL:
            consistent_partial.append((sid, first_graded_summary))
        elif outcome is _ScenarioOutcome.PARTIAL_AND_FAIL:
            partial_and_fail.append((sid, [_result_label(item) for item in observed_results]))
        elif outcome is _ScenarioOutcome.INCOMPLETE:
            incomplete.append((sid, [_result_label(item) for item in observed_results]))
        elif outcome is _ScenarioOutcome.EXCLUDED:
            first_excluded = next(
                (item for item in observed_results if item is not None),
                None,
            )
            detail = (
                (first_excluded.note or first_excluded.summary or first_excluded.failure_kind or "")
                if first_excluded is not None
                else ""
            )
            excluded_all.append((sid, detail))

    md.append("")

    # ── Category variance ──
    cat_stats = agg.get("per_category", {})
    if cat_stats and summaries:
        md.extend(
            [
                "## Category Variance",
                "",
                "| Category | " + " | ".join(f"T{i + 1}" for i in range(n)) + " | Variance |",
                "|---|" + "".join(":---:|" for _ in range(n)) + ":---|",
            ]
        )

        for cs in summaries[0].category_scores:
            cat_key = cs.category.value
            stats = cat_stats.get(cat_key, {})
            percents = []
            for s in summaries:
                c = next((c for c in s.category_scores if c.category == cs.category), None)
                percents.append(f"{c.percent:.0f}%" if c else "—")

            stddev = stats.get("stddev_percent", 0)
            if stddev > 15:
                variance = f"⚠️ **{stddev:.0f}pp swing**"
            elif stddev == 0:
                variance = "**Zero variance**"
            else:
                variance = f"{stddev:.1f}pp"

            md.append(
                f"| {markdown_table_cell(stats.get('label', cat_key))} | "
                + " | ".join(percents)
                + f" | {variance} |"
            )

        md.append("")

    # ── Failure analysis ──
    if never_pass or flaky or consistent_partial or partial_and_fail or incomplete or excluded_all:
        md.extend(["## Failure Analysis", ""])

    if never_pass:
        md.extend(
            [
                f"### ❌ Never Passes (0/{total_trials} trials)",
                "",
                "| Scenario | Issue |",
                "|---|---|",
            ]
        )
        for sid, summary in never_pass:
            md.append(f"| **{markdown_table_cell(sid)}** | {_issue_cell(sid, summary, held_out)} |")
        md.append("")

    if flaky:
        md.extend(
            [
                "### 🔀 Flaky (passes in some trials, not all)",
                "",
                "| Scenario | Results |",
                "|---|---|",
            ]
        )
        for sid, statuses_list in flaky:
            results_str = ", ".join(statuses_list)
            md.append(f"| **{markdown_table_cell(sid)}** | {results_str} |")
        md.append("")

    if consistent_partial:
        md.extend(
            [
                "### ⚠️ Consistently Partial",
                "",
                "| Scenario | Issue |",
                "|---|---|",
            ]
        )
        for sid, summary in consistent_partial:
            md.append(f"| {markdown_table_cell(sid)} | {_issue_cell(sid, summary, held_out)} |")
        md.append("")

    if partial_and_fail:
        md.extend(
            [
                f"### ⚠️ Mixed Partial & Fail (0/{total_trials} passes)",
                "",
                "| Scenario | Results |",
                "|---|---|",
            ]
        )
        for sid, statuses_list in partial_and_fail:
            results_str = ", ".join(statuses_list)
            md.append(f"| **{markdown_table_cell(sid)}** | {results_str} |")
        md.append("")

    if incomplete:
        md.extend(
            [
                f"### ➖ Incomplete (missing from some of {total_trials} trials)",
                "",
                "| Scenario | Results |",
                "|---|---|",
            ]
        )
        for sid, statuses_list in incomplete:
            results_str = ", ".join(statuses_list)
            md.append(f"| **{markdown_table_cell(sid)}** | {results_str} |")
        md.append("")

    if excluded_all:
        md.extend(
            [
                f"### ➖ Excluded (infrastructure failure in all {total_trials} trials)",
                "",
                "| Scenario | Issue |",
                "|---|---|",
            ]
        )
        for sid, summary in excluded_all:
            md.append(f"| **{markdown_table_cell(sid)}** | {_issue_cell(sid, summary, held_out)} |")
        md.append("")

    shown_held_out = sorted(held_out & set(scenario_ids))
    if shown_held_out:
        md.extend(_render_held_out_note(shown_held_out, scenario_packs))
        md.append("")

    # ── Deployability (from first summary with data) ──
    deploy_summary = next((s for s in summaries if s.deployability is not None), None)
    if deploy_summary:
        md.extend(deployability_lines(deploy_summary, as_table=True))

    # ── Throughput ──
    append_throughput_section(md, throughput_samples, trailing_blank=True)

    # ── Links to individual trial reports ──
    if report_paths:
        md.extend(["## Individual Trial Reports", ""])
        for i, rp in enumerate(report_paths):
            md.append(f"- Trial {i + 1}: `{relative_report_path(rp, folder)}`")
        md.append("")

    path.write_text("\n".join(md), encoding="utf-8", errors="replace")
    return path


def _issue_cell(scenario_id: str, summary: str, held_out: set[str]) -> str:
    """Render an evaluator summary, which for a pack scenario can name the answer."""
    if scenario_id in held_out:
        return HELD_OUT_CELL
    return markdown_table_cell(summary)
