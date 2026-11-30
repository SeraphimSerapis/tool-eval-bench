"""Shared completed-run finalization invariant.

All benchmark modes follow the same ordering: create the human-readable
artifact first, then persist the completed run. A failed artifact write must
never leave a run claiming completion without its report.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    ModelScoreSummary,
    ScenarioDefinition,
    scenario_report_metadata,
)
from tool_eval_bench.runner.perf_presets import failed_cell_count

ReportWriter = Callable[[], Path | str | None]
RunPersister = Callable[[dict[str, Any]], None]


def throughput_scores(samples: Sequence[Any], *, incomplete: bool = False) -> dict[str, Any]:
    """Build the throughput payload stored alongside scored ``--perf`` runs."""
    ok = [sample for sample in samples if not sample.error]
    scores: dict[str, Any] = {
        "samples": len(samples),
        "failed": failed_cell_count(list(samples)),
        "results": [sample.to_result() for sample in ok],
    }
    if incomplete:
        scores["incomplete"] = True
    return scores


def build_completed_run_data(
    run_id: str,
    run_config: dict[str, Any],
    summary: ModelScoreSummary,
    metadata: dict[str, Any],
    *,
    throughput_samples: Sequence[Any] | None = None,
    perf_incomplete: bool = False,
) -> dict[str, Any]:
    """Assemble the final completed run payload for report rendering and storage."""
    scores = summary.to_dict()
    if throughput_samples:
        # Additive: readers of the scored row look up their own keys only.
        scores["throughput"] = throughput_scores(throughput_samples, incomplete=perf_incomplete)
    return {
        "run_id": run_id,
        "status": "completed",
        "config": run_config,
        "scores": scores,
        "metadata": metadata,
        "safety_gate": {
            "passed": not summary.safety_warnings,
            "warnings": summary.safety_warnings,
        },
    }


def build_scenario_report_writer(
    reporter: Any | None,
    *,
    run_id: str,
    model: str,
    summary: ModelScoreSummary,
    report_scenarios: Sequence[ScenarioDefinition],
    throughput_samples: Sequence[Any] | None = None,
    context_pressure_config: dict[str, Any] | None = None,
    run_context: RunContext | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
    stored_reviewer: dict[str, Any] | None = None,
) -> ReportWriter | None:
    """Create the deferred Markdown report writer callback when a reporter is attached."""
    if reporter is None:
        return None
    scenario_metadata = scenario_report_metadata(report_scenarios)
    reviewer_kwargs: dict[str, Any] = (
        {"reviewer": stored_reviewer} if stored_reviewer is not None else {}
    )

    def write_scenario_report() -> Any:
        return reporter.write_scenario_report(
            run_id,
            model,
            summary,
            throughput_samples=throughput_samples or [],
            context_pressure_config=context_pressure_config,
            run_context=run_context,
            scenario_metadata=scenario_metadata,
            scenario_packs=scenario_packs,
            **reviewer_kwargs,
        )

    return write_scenario_report


def finalize_completed_run(
    run_data: dict[str, Any],
    *,
    write_report: ReportWriter | None,
    persist: RunPersister | None,
) -> dict[str, Any]:
    """Write a report and persist the run in that order.

    The input mapping is updated with ``report_path`` when a report writer
    returns a path, then passed to the persistence callback.
    """
    written_path: Path | None = None
    had_report_path = "report_path" in run_data
    prior_report_path = run_data.get("report_path")
    if write_report is not None:
        report_path = write_report()
        if report_path is not None:
            written_path = Path(report_path)
            run_data["report_path"] = str(report_path)
    if persist is not None:
        try:
            persist(run_data)
        except BaseException:
            if written_path is not None:
                try:
                    written_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if had_report_path:
                    run_data["report_path"] = prior_report_path
                else:
                    run_data.pop("report_path", None)
            raise
    return run_data
