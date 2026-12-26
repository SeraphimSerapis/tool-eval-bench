"""Markdown report writers for benchmark runs.

`MarkdownReporter` is the public entry point for scenario and cross-trial
summary reports. Single-purpose mode runs (context-pressure, throughput-only,
spec-bench, and benchmark plugins) build a :class:`ModeReport` and write via
:func:`tool_eval_bench.storage.reports.mode.write_mode_report`; parameter
matrix sweeps write via
:func:`tool_eval_bench.storage.reports.matrix.write_matrix_sweep_report`.

Every completed run must produce a Markdown artifact under `runs/YYYY/MM/`, so
these writers are part of the run contract rather than a convenience.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import ModelScoreSummary, ScenarioReportMetadata
from tool_eval_bench.storage.reports._common import (
    PP_ESTIMATED_NOTE,
    _render_run_context,
    benchy_row_label,
    benchy_tokens_label,
    held_out_ids,
    markdown_label,
    report_filename,
    safe_label_text,
    sample_pp_estimated,
    slugify_label,
)
from tool_eval_bench.storage.reports._common import (
    _code_cell as code_cell,
)
from tool_eval_bench.storage.reports._common import (
    _default_reports_root as default_reports_root,
)
from tool_eval_bench.storage.reports._common import (
    _markdown_table_cell as markdown_table_cell,
)
from tool_eval_bench.storage.reports.scenario import write_scenario_report
from tool_eval_bench.storage.reports.summary import write_summary_report

__all__ = [
    "MarkdownReporter",
    "PP_ESTIMATED_NOTE",
    "_render_run_context",
    "benchy_row_label",
    "benchy_tokens_label",
    "code_cell",
    "default_reports_root",
    "held_out_ids",
    "markdown_label",
    "markdown_table_cell",
    "report_filename",
    "safe_label_text",
    "sample_pp_estimated",
    "slugify_label",
]


class MarkdownReporter:
    """Writes scenario and cross-trial summary artifacts under a reports root.

    A thin facade over the scenario and summary report modules.  It owns only
    the output directory; each writer owns its own layout.
    """

    def __init__(self, root: str | None = None) -> None:
        self.root = Path(root or default_reports_root())

    def write_scenario_report(
        self,
        run_id: str,
        model: str,
        summary: ModelScoreSummary,
        *,
        throughput_samples: list[Any] | None = None,
        context_pressure_config: dict[str, Any] | None = None,
        run_context: RunContext | None = None,
        scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
        scenario_packs: list[dict[str, Any]] | None = None,
        reviewer: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write the Markdown report for a scenario-based benchmark run."""
        return write_scenario_report(
            self.root,
            run_id,
            model,
            summary,
            throughput_samples=throughput_samples,
            context_pressure_config=context_pressure_config,
            run_context=run_context,
            scenario_metadata=scenario_metadata,
            scenario_packs=scenario_packs,
            reviewer=reviewer,
        )

    def write_summary_report(
        self,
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
        """Write a consolidated cross-trial summary report."""
        return write_summary_report(
            self.root,
            run_id,
            model,
            summaries,
            agg,
            throughput_samples=throughput_samples,
            report_paths=report_paths,
            run_context=run_context,
            scenario_metadata=scenario_metadata,
            scenario_packs=scenario_packs,
        )
