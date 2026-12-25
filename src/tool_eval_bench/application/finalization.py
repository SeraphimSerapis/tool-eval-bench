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


class PendingArtifacts:
    """Track written report artifacts until the matching persistence commit succeeds.

    Paths registered via :meth:`register` are unlinked in reverse order on
    :meth:`rollback` or when exiting the context manager uncommitted. Once
    :meth:`commit` is called, rollback becomes a no-op so committed artifacts
    are never unlinked.
    """

    def __init__(self) -> None:
        self._paths: list[Path] = []
        self._committed = False

    def register(self, path: Path | str) -> Path:
        """Register a written artifact path for rollback if persistence fails."""
        artifact = Path(path)
        if artifact not in self._paths:
            self._paths.append(artifact)
        return artifact

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return registered artifact paths in registration order."""
        return tuple(self._paths)

    @property
    def committed(self) -> bool:
        """Whether the transaction has been committed."""
        return self._committed

    def commit(self) -> None:
        """Mark persisted state as committed so registered files are retained."""
        self._committed = True

    def rollback(self) -> None:
        """Unlink uncommitted artifacts in reverse registration order."""
        if self._committed:
            return
        for artifact in reversed(self._paths):
            try:
                artifact.unlink(missing_ok=True)
            except OSError:
                pass
        self._paths.clear()

    def __enter__(self) -> PendingArtifacts:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if not self._committed:
            self.rollback()


def finalize_completed_run(
    run_data: dict[str, Any],
    *,
    write_report: ReportWriter | None,
    persist: RunPersister | None,
) -> dict[str, Any]:
    """Write a report and persist the run in that order.

    The input mapping is updated with ``report_path`` only after persistence
    succeeds (or immediately when ``persist`` is ``None``). If persistence
    raises before commit, registered artifacts are unlinked and ``run_data`` is
    left unmutated.
    """
    with PendingArtifacts() as artifacts:
        report_path_str: str | None = None
        if write_report is not None:
            report_path = write_report()
            if report_path is not None:
                artifacts.register(report_path)
                report_path_str = str(report_path)
        if persist is not None:
            payload = (
                {**run_data, "report_path": report_path_str}
                if report_path_str is not None
                else run_data
            )
            persist(payload)
        artifacts.commit()
        if report_path_str is not None:
            run_data["report_path"] = report_path_str
    return run_data
