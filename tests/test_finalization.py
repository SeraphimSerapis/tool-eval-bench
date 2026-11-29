from __future__ import annotations

from pathlib import Path

import pytest

from tool_eval_bench.application.finalization import finalize_completed_run


def test_finalization_writes_artifact_before_persisting() -> None:
    events: list[str] = []
    run_data = {"run_id": "r1", "status": "completed"}
    # str(Path(...)) uses the platform separator, so name the expectation the
    # same way rather than hardcoding a forward slash.
    report = Path("runs") / "r1.md"

    result = finalize_completed_run(
        run_data,
        write_report=lambda: events.append("report") or report,
        persist=lambda data: events.append(f"persist:{data['report_path']}"),
    )

    assert result["report_path"] == str(report)
    assert events == ["report", f"persist:{report}"]


def test_finalization_does_not_persist_when_report_fails() -> None:
    persisted = False

    def fail_report() -> Path:
        raise OSError("disk full")

    def persist(_data: dict) -> None:
        nonlocal persisted
        persisted = True

    with pytest.raises(OSError, match="disk full"):
        finalize_completed_run({}, write_report=fail_report, persist=persist)
    assert persisted is False


def test_finalization_unlinks_written_report_when_persist_fails(tmp_path: Path) -> None:
    report = tmp_path / "runs" / "2026" / "11" / "r1.md"
    run_data: dict[str, str] = {"run_id": "r1", "status": "completed"}

    def write_report() -> Path:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("# report\n", encoding="utf-8")
        return report

    def fail_persist(_data: dict[str, object]) -> None:
        raise RuntimeError("sqlite commit failed")

    with pytest.raises(RuntimeError, match="sqlite commit failed"):
        finalize_completed_run(run_data, write_report=write_report, persist=fail_persist)

    assert not report.exists()
    assert "report_path" not in run_data
