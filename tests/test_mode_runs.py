"""Ordering and persistence contract of the shared mode-run finalization."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tests._mode_harness import (
    BASE_URL as _G_BASE_URL,
)
from tests._mode_harness import (
    SWEEP_FLAGS as _G_SWEEP_FLAGS,
)
from tests._mode_harness import (
    mode_args as _g_args,
)
from tests._mode_harness import (
    mode_context as _g_context,
)
from tests._mode_harness import (
    mode_target as _g_target,
)
from tests._mode_harness import (
    offline_datasets as _offline_datasets,  # noqa: F401  (fixture)
)
from tests._mode_harness import (
    patch_gsm8k as _g_gsm8k,
)
from tests._mode_harness import (
    patch_sweep as _g_patch_sweep,
)
from tests._mode_harness import (
    spec_samples as _g_spec_samples,
)
from tests._mode_harness import (
    throughput_samples as _g_throughput_samples,
)
from tool_eval_bench.application import mode_runs, run_queries
from tool_eval_bench.application.mode_runs import ModeRun, finalize_mode_run
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.storage.reports.mode import ModeReport


def _run() -> ModeRun:
    return ModeRun(
        run_type="spec-bench",
        config={"model": "m", "base_url": "http://user:secret@host:8000/v1", "mode": "spec-bench"},
        scores={"samples": 1},
        status="completed",
    )


def _report(*, label: str | None = None) -> ModeReport:
    return ModeReport(
        title="Speculative Decoding Benchmark",
        display_name="Display",
        mode="spec-bench",
        label=label,
        header=[],
        body=["## Results", ""],
    )


def _context() -> RunContext:
    return RunContext(
        tool_version="1.2.3",
        git_sha=None,
        hostname="host",
        platform_info="linux",
        python_version="3.13",
        model="m",
        backend="vllm",
        base_url="http://***:8000",
    )


@pytest.fixture
def persisted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", rows.append)
    return rows


def test_report_failure_prevents_completed_persistence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    def fail_report(*_args: object) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(mode_runs, "write_mode_report", fail_report)
    with pytest.raises(OSError, match="disk full"):
        finalize_mode_run(
            _run(),
            _report(),
            run_context=None,
            output_dir=str(tmp_path),
        )

    assert persisted == []


def test_persisted_run_points_at_the_written_report(
    tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    context = _context()

    finalized = finalize_mode_run(
        _run(),
        _report(label="nightly"),
        run_context=context,
        output_dir=str(tmp_path),
    )

    [run] = persisted
    assert list(run) == [
        "run_id",
        "run_type",
        "status",
        "config",
        "scores",
        "metadata",
        "report_path",
    ]
    assert run["run_id"] == finalized.run_id
    assert Path(run["report_path"]) == finalized.report_path
    assert finalized.report_path.is_file()
    assert finalized.report_path.is_relative_to(tmp_path)
    assert "secret" not in str(run["config"])
    assert run["config"]["config_fingerprint"]
    assert run["metadata"] == {**context.to_dict(), "label": "nightly"}


def test_persister_is_resolved_at_call_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A patch applied after import still intercepts persistence."""
    first: list[dict[str, Any]] = []
    second: list[dict[str, Any]] = []

    monkeypatch.setattr(run_queries, "persist_run", first.append)
    finalize_mode_run(_run(), _report(), run_context=None, output_dir=str(tmp_path))
    monkeypatch.setattr(run_queries, "persist_run", second.append)
    finalized = finalize_mode_run(_run(), _report(), run_context=None, output_dir=str(tmp_path))

    assert len(first) == 1
    assert [run["run_id"] for run in second] == [finalized.run_id]
    assert second[0]["metadata"] == {}


def test_label_survives_a_missing_run_context(
    tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    """Without a RunContext the label still names the report and reaches metadata."""
    finalized = finalize_mode_run(
        _run(), _report(label="nightly"), run_context=None, output_dir=str(tmp_path)
    )

    assert persisted[0]["metadata"] == {"label": "nightly"}
    assert finalized.report_path.name == f"{finalized.run_id}--nightly.md"
    assert "- **Label**: " in finalized.report_path.read_text(encoding="utf-8")


def _fingerprint(tmp_path: Path, persisted: list[dict[str, Any]], context: RunContext) -> str:
    finalize_mode_run(_run(), _report(), run_context=context, output_dir=str(tmp_path))
    return str(persisted[-1]["config"]["config_fingerprint"])


def test_fingerprint_splits_on_code_and_deployment_identity(
    tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    """Mode runs from another commit or engine are not comparable, as for scored runs."""
    base = _fingerprint(tmp_path, persisted, _context())

    other_commit = _context()
    other_commit.git_sha = "abc1234"
    other_engine = _context()
    other_engine.engine_version = "0.9.0"

    assert _fingerprint(tmp_path, persisted, other_commit) != base
    assert _fingerprint(tmp_path, persisted, other_engine) != base


def test_fingerprint_splits_on_tool_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    import tool_eval_bench

    base = _fingerprint(tmp_path, persisted, _context())
    monkeypatch.setattr(tool_eval_bench, "__version__", "99.0.0")

    assert _fingerprint(tmp_path, persisted, _context()) != base


def test_fingerprint_ignores_host_facts_outside_the_comparison_keys(
    tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    """The machine that ran the client and the label do not split a cohort."""
    base = _fingerprint(tmp_path, persisted, _context())

    other_host = _context()
    other_host.hostname = "elsewhere"
    other_host.python_version = "3.11"
    finalize_mode_run(
        _run(), _report(label="nightly"), run_context=other_host, output_dir=str(tmp_path)
    )

    assert persisted[-1]["config"]["config_fingerprint"] == base


def test_persist_failure_cleans_up_written_mode_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_persist(_run_data: dict[str, Any]) -> None:
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(run_queries, "persist_run", fail_persist)
    with pytest.raises(RuntimeError, match="db unavailable"):
        finalize_mode_run(_run(), _report(), run_context=None, output_dir=str(tmp_path))

    assert list(tmp_path.rglob("*.md")) == []


# ---------------------------------------------------------------------------
# Absorbed from test_finalization.py
# ---------------------------------------------------------------------------


def test_finalization_writes_artifact_before_persisting() -> None:
    from tool_eval_bench.application.finalization import finalize_completed_run

    events: list[str] = []
    run_data = {"run_id": "r1", "status": "completed"}
    report = Path("runs") / "r1.md"

    result = finalize_completed_run(
        run_data,
        write_report=lambda: events.append("report") or report,
        persist=lambda data: events.append(f"persist:{data['report_path']}"),
    )

    assert result["report_path"] == str(report)
    assert events == ["report", f"persist:{report}"]


def test_finalization_does_not_persist_when_report_fails() -> None:
    from tool_eval_bench.application.finalization import finalize_completed_run

    persisted_called = False

    def fail_report() -> Path:
        raise OSError("disk full")

    def persist(_data: dict) -> None:
        nonlocal persisted_called
        persisted_called = True

    with pytest.raises(OSError, match="disk full"):
        finalize_completed_run({}, write_report=fail_report, persist=persist)
    assert persisted_called is False


def test_finalization_unlinks_written_report_when_persist_fails(tmp_path: Path) -> None:
    from tool_eval_bench.application.finalization import finalize_completed_run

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


# ---------------------------------------------------------------------------
# Absorbed from test_mode_run_persistence.py
# ---------------------------------------------------------------------------


def _sweep_mode_fn(monkeypatch: pytest.MonkeyPatch, out: Path) -> Callable[[], Any]:
    from tool_eval_bench.cli.dispatch import _run_pressure_sweep_mode

    _g_patch_sweep(monkeypatch)
    target = _g_target(_g_args(out, *_G_SWEEP_FLAGS), _g_context())
    return lambda: _run_pressure_sweep_mode(target)


def _spec_mode_fn(monkeypatch: pytest.MonkeyPatch, out: Path) -> Callable[[], Any]:
    from tool_eval_bench.cli.dispatch import _run_spec_bench_mode
    from tool_eval_bench.runner import speculative

    samples = _g_spec_samples("response", 1)

    async def fake_run(*args: Any, on_sample: Callable[..., Any], **kwargs: Any) -> list[Any]:
        for index, sample in enumerate(samples):
            await on_sample(sample, index, len(samples))
        return samples

    monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
    args = _g_args(out, "--spec-bench", "--depth", "0,4096", "--spec-prompts", "filler,code")
    target = _g_target(args, _g_context())
    return lambda: _run_spec_bench_mode(target)


def _throughput_mode_fn(monkeypatch: pytest.MonkeyPatch, out: Path) -> Callable[[], Any]:
    from tool_eval_bench.cli import perf, perf_mode

    monkeypatch.setattr(perf, "run_llama_benchy", lambda *a, **k: _g_throughput_samples(False))
    target = _g_target(_g_args(out, "--perf-only"), _g_context())
    return lambda: perf_mode._run_throughput_mode(target)


def _plugin_mode_fn(monkeypatch: pytest.MonkeyPatch, out: Path) -> Callable[[], Any]:
    runner, flags = _g_gsm8k(monkeypatch)
    args = _g_args(out, *flags)
    return lambda: runner(
        Console(record=True, width=200),
        "m",
        "Golden Model",
        _G_BASE_URL,
        None,
        args,
        extra_params=None,
        output_dir=str(out),
        run_context=_g_context(),
    )


@pytest.mark.usefixtures("_offline_datasets")
@pytest.mark.parametrize(
    "mode",
    [_sweep_mode_fn, _spec_mode_fn, _throughput_mode_fn, _plugin_mode_fn],
    ids=["sweep", "spec-bench", "throughput", "plugin"],
)
def test_unwritable_report_persists_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],
    mode: Callable[[pytest.MonkeyPatch, Path], Callable[[], Any]],
) -> None:
    out = tmp_path / "not-a-directory"
    out.write_text("", encoding="utf-8")
    run = mode(monkeypatch, out)

    with pytest.raises(OSError):
        run()

    assert persisted == []


def test_throughput_mode_long_preset_degrades_after_second_pass_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dataclasses import replace

    from tool_eval_bench.cli import perf, perf_mode
    from tool_eval_bench.cli.headless import HeadlessConsole
    from tool_eval_bench.cli.perf import PerfPassFailed
    from tool_eval_bench.runner.throughput import ThroughputSample

    monkeypatch.setattr(perf, "_resolve_benchy_tokenizer", lambda *_a, **_k: "tok")
    pass_calls = 0

    def fake_benchy(*_a: Any, depths: list[int], concurrency_levels: list[int], **_kw: Any) -> Any:
        nonlocal pass_calls
        pass_calls += 1
        if pass_calls == 2:
            raise PerfPassFailed("[red]pass 2 failed[/]", interrupted=False)
        return [
            ThroughputSample(
                pp_tokens=512, tg_tokens=128, depth=d, concurrency=c, pp_tps=1000.0, tg_tps=50.0
            )
            for d in depths
            for c in concurrency_levels
        ]

    monkeypatch.setattr(perf, "run_llama_benchy", fake_benchy)
    args = _g_args(tmp_path, "--perf", "--perf-preset", "long", "--json")
    ctx = replace(_g_context(), max_model_len=65_536)
    target = replace(_g_target(args, ctx), console=HeadlessConsole())

    samples, finished = perf_mode._run_throughput_mode(target)
    assert finished is False
    assert args._perf_incomplete is True
    assert any(s.error for s in samples)
    assert any(not s.error for s in samples)


def test_throughput_mode_interrupt_saves_incomplete_row_and_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, persisted: list[dict[str, Any]]
) -> None:
    from dataclasses import replace

    from tool_eval_bench.cli import perf, perf_mode
    from tool_eval_bench.cli.perf import PerfPassFailed
    from tool_eval_bench.runner.throughput import ThroughputSample

    monkeypatch.setattr(perf, "_resolve_benchy_tokenizer", lambda *_a, **_k: "tok")
    pass_calls = 0

    def interrupt_pass_2(
        *_a: Any, depths: list[int], concurrency_levels: list[int], **_kw: Any
    ) -> Any:
        nonlocal pass_calls
        pass_calls += 1
        if pass_calls == 2:
            raise PerfPassFailed("cancelled", interrupted=True)
        return [
            ThroughputSample(
                pp_tokens=512, tg_tokens=128, depth=d, concurrency=c, pp_tps=1000.0, tg_tps=50.0
            )
            for d in depths
            for c in concurrency_levels
        ]

    monkeypatch.setattr(perf, "run_llama_benchy", interrupt_pass_2)
    args = _g_args(tmp_path, "--perf", "--perf-preset", "long")
    ctx = replace(_g_context(), max_model_len=65_536)
    target = _g_target(args, ctx)

    with pytest.raises(SystemExit) as exited:
        perf_mode._run_throughput_mode(target)
    assert exited.value.code == 1
    assert persisted[0]["scores"]["incomplete"] is True
