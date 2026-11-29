"""Shared completed-run finalization invariant.

All benchmark modes follow the same ordering: create the human-readable
artifact first, then persist the completed run. A failed artifact write must
never leave a run claiming completion without its report.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

ReportWriter = Callable[[], Path | str | None]
RunPersister = Callable[[dict[str, Any]], None]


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
