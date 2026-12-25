"""Markdown report writers for benchmark runs.

`MarkdownReporter` is the public entry point and stays the only thing callers
need.  The five report types have nothing in common beyond an output directory,
so each lives in its own module and the reporter delegates to it.

Every completed run must produce a Markdown artifact under `runs/YYYY/MM/`, so
these writers are part of the run contract rather than a convenience.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from tool_eval_bench.domain.matrix import MatrixCellOutcome, MatrixHighlights
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import ModelScoreSummary, ScenarioReportMetadata
from tool_eval_bench.storage.reports._common import (
    PP_ESTIMATED_NOTE,
    _default_reports_root,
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
from tool_eval_bench.storage.reports.matrix import write_matrix_sweep_report
from tool_eval_bench.storage.reports.pressure import write_pressure_sweep_report
from tool_eval_bench.storage.reports.scenario import write_scenario_report
from tool_eval_bench.storage.reports.spec_decode import write_spec_decode_report
from tool_eval_bench.storage.reports.summary import write_summary_report
from tool_eval_bench.storage.reports.throughput import write_throughput_report

__all__ = [
    "MarkdownReporter",
    "PP_ESTIMATED_NOTE",
    "_default_reports_root",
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
    """Writes run artifacts under a reports root.

    A thin facade over the per-report modules.  It owns only the output
    directory; each writer owns its own layout.
    """

    def __init__(self, root: str | None = None) -> None:
        self.root = Path(root or _default_reports_root())

    def write_pressure_sweep_report(
        self,
        *,
        run_id: str,
        model: str,
        backend: str,
        display_url: str,
        context_size: int,
        level_results: list[dict[str, Any]],
        breaking_point: float | None,
        first_degradation: float | None,
        label: str | None = None,
        run_context: RunContext | None = None,
        planned_levels: int | None = None,
        interrupted: bool = False,
        stop_reason: str | None = None,
        breaking_point_lower_bound: bool = False,
        scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
        scenario_packs: list[dict[str, Any]] | None = None,
    ) -> Path:
        """Write a trace-complete artifact for a context-pressure sweep."""
        return write_pressure_sweep_report(
            self.root,
            run_id=run_id,
            model=model,
            backend=backend,
            display_url=display_url,
            context_size=context_size,
            level_results=level_results,
            breaking_point=breaking_point,
            first_degradation=first_degradation,
            label=label,
            run_context=run_context,
            planned_levels=planned_levels,
            interrupted=interrupted,
            stop_reason=stop_reason,
            breaking_point_lower_bound=breaking_point_lower_bound,
            scenario_metadata=scenario_metadata,
            scenario_packs=scenario_packs,
        )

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

    def write_throughput_report(
        self,
        run_id: str,
        model: str,
        throughput_samples: list[Any],
        *,
        run_context: RunContext | None = None,
    ) -> Path:
        """Write a standalone Markdown report for throughput-only runs."""
        return write_throughput_report(
            self.root, run_id, model, throughput_samples, run_context=run_context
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

    def write_spec_decode_report(
        self,
        run_id: str,
        model: str,
        spec_samples: list[Any],
        label: str | None = None,
        temperature: float | None = None,
        run_context: RunContext | None = None,
    ) -> Path:
        """Write a Markdown report for speculative decoding benchmark results."""
        return write_spec_decode_report(
            self.root,
            run_id,
            model,
            spec_samples,
            label,
            temperature=temperature,
            run_context=run_context,
        )

    def write_matrix_sweep_report(
        self,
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
        outcomes: list[MatrixCellOutcome],
        highlights: MatrixHighlights,
        varying_keys: tuple[str, ...] = (),
        advisories: tuple[str, ...] = (),
        label: str | None = None,
        run_context: RunContext | None = None,
        interrupted: bool = False,
        no_preflight: bool = False,
        scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
        scenario_packs: list[dict[str, Any]] | None = None,
    ) -> Path:
        """Write a consolidated Markdown report for a parameter matrix sweep."""
        return write_matrix_sweep_report(
            self.root,
            run_id=run_id,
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
            run_context=run_context,
            interrupted=interrupted,
            no_preflight=no_preflight,
            scenario_metadata=scenario_metadata,
            scenario_packs=scenario_packs,
        )
