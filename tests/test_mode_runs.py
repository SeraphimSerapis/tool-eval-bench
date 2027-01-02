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


# ---------------------------------------------------------------------------
# Report edge cases (pressure, spec_decode, cross-trial summary)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected_line"),
    [
        (
            {
                "level_results": [],
                "breaking_point": None,
                "breaking_point_lower_bound": False,
                "interrupted": False,
            },
            "- **Breaking Point**: n/a (no level was scored)",
        ),
        (
            {
                "level_results": [
                    {"ratio": 0.5, "fill_tokens": 1000, "score_pct": None, "scenario_results": []}
                ],
                "breaking_point": None,
                "breaking_point_lower_bound": False,
                "interrupted": False,
            },
            "- **Breaking Point**: n/a (no level was scored)",
        ),
        (
            {
                "level_results": [
                    {"ratio": 0.5, "fill_tokens": 1000, "score_pct": 50.0, "scenario_results": []}
                ],
                "breaking_point": None,
                "breaking_point_lower_bound": False,
                "interrupted": False,
            },
            "- **Breaking Point**: none",
        ),
        (
            {
                "level_results": [
                    {"ratio": 0.5, "fill_tokens": 1000, "score_pct": 100.0, "scenario_results": []}
                ],
                "breaking_point": 0.5,
                "breaking_point_lower_bound": False,
                "interrupted": False,
            },
            "- **Breaking Point**: 50%",
        ),
        (
            {
                "level_results": [
                    {"ratio": 0.5, "fill_tokens": 1000, "score_pct": 100.0, "scenario_results": []}
                ],
                "breaking_point": 0.5,
                "breaking_point_lower_bound": True,
                "interrupted": False,
            },
            "- **Breaking Point**: at least 50% (no higher level was scored)",
        ),
        (
            {
                "level_results": [
                    {"ratio": 0.5, "fill_tokens": 1000, "score_pct": 100.0, "scenario_results": []}
                ],
                "breaking_point": 0.5,
                "breaking_point_lower_bound": True,
                "interrupted": True,
                "planned_levels": 3,
            },
            "- **Breaking Point**: withheld (interrupted after 1 of 3 levels; lower bound only)",
        ),
    ],
)
def test_pressure_sweep_report_breaking_point_states(
    kwargs: dict[str, Any], expected_line: str
) -> None:
    from tool_eval_bench.storage.reports.pressure import pressure_sweep_report

    report = pressure_sweep_report(
        model="m",
        backend="vllm",
        server="http://test/v1",
        context_size=8192,
        first_degradation=None,
        label=None,
        **kwargs,
    )
    assert expected_line in report.header


def test_pressure_sweep_report_rejects_lower_bound_without_breaking_point() -> None:
    from tool_eval_bench.storage.reports.pressure import (
        BreakingPointDisplay,
        pressure_sweep_report,
        resolve_breaking_point,
    )

    with pytest.raises(ValueError, match="breaking_point_lower_bound"):
        pressure_sweep_report(
            model="m",
            backend="vllm",
            server="http://test/v1",
            context_size=8192,
            level_results=[],
            breaking_point=None,
            first_degradation=None,
            label=None,
            breaking_point_lower_bound=True,
        )

    assert resolve_breaking_point(
        executed_levels=1,
        has_scored_level=True,
        breaking_point=None,
        interrupted=True,
        planned_levels=None,
    ) == (
        resolve_breaking_point(
            executed_levels=1,
            has_scored_level=True,
            breaking_point=0.5,
            interrupted=True,
            planned_levels=None,
        )
    )
    interrupted = resolve_breaking_point(
        executed_levels=1,
        has_scored_level=True,
        breaking_point=None,
        interrupted=True,
        planned_levels=3,
    )
    assert interrupted.state is BreakingPointDisplay.INTERRUPTED
    assert interrupted.markdown_text == "withheld (interrupted after 1 of 3 levels)"
    assert interrupted.console_text == interrupted.markdown_text

    lb = resolve_breaking_point(
        executed_levels=2,
        has_scored_level=True,
        breaking_point=0.5,
        breaking_point_lower_bound=True,
    )
    assert lb.state is BreakingPointDisplay.LOWER_BOUND
    assert lb.markdown_text == "at least 50% (no higher level was scored)"
    assert lb.console_text == "at least 50% (all scenarios pass; no higher level was scored)"

    exact = resolve_breaking_point(
        executed_levels=2,
        has_scored_level=True,
        breaking_point=0.75,
    )
    assert exact.state is BreakingPointDisplay.EXACT
    assert exact.markdown_text == "75%"
    assert exact.console_text == "75% (all scenarios pass)"

    unscored = resolve_breaking_point(
        executed_levels=1,
        has_scored_level=False,
        breaking_point=None,
    )
    assert unscored.state is BreakingPointDisplay.UNSCORED
    assert unscored.markdown_text == unscored.console_text == "n/a (no level was scored)"

    none = resolve_breaking_point(
        executed_levels=1,
        has_scored_level=True,
        breaking_point=None,
    )
    assert none.state is BreakingPointDisplay.NONE
    assert none.markdown_text == "none"
    assert none.console_text == "none (no level had all scenarios pass)"


def test_spec_decode_report_draft_without_acceptance_rate_keeps_columns_and_source() -> None:
    from types import SimpleNamespace

    from tool_eval_bench.storage.reports.spec_decode import spec_decode_report

    draft_only = SimpleNamespace(
        spec_method="draft_model",
        runs=1,
        prompt_type="code",
        depth=0,
        effective_tg_tps=88.0,
        tg_tps=80.0,
        acceptance_rate=None,
        acceptance_source="timings",
        draft_window=4.0,
        draft_tps=120.5,
        verify_steps_per_s=30.0,
        speedup_ratio=1.5,
        ttft_ms=50.0,
        total_ms=1000.0,
        tg_tokens=64,
    )
    report = spec_decode_report("m", [draft_only], label=None, temperature=0.0)
    header = "\n".join(report.header)
    body = "\n".join(report.body)
    assert "- **Acceptance Source**: per-request response timings (exact)" in header
    assert (
        "| Prompt | Depth | Eff t/s | Stream t/s | Window | Draft t/s | Steps/s | Speedup |" in body
    )
    assert "α (accept)" not in body.splitlines()[2]
    assert "| code | 0 | 88.0 | 80.0 | 4 | 120.5 | 30.0 | 1.50x | 50 | 1,000 | 64 |" in body

    idle_timings = SimpleNamespace(
        spec_method="none",
        runs=1,
        prompt_type="code",
        depth=0,
        effective_tg_tps=40.0,
        tg_tps=40.0,
        acceptance_rate=None,
        acceptance_source="timings",
        draft_tps=None,
        speedup_ratio=None,
        ttft_ms=50.0,
        total_ms=1000.0,
        tg_tokens=40,
    )
    idle_report = spec_decode_report("m", [idle_timings], label=None, temperature=0.0)
    assert "Acceptance Source" not in "\n".join(idle_report.header)
    assert "Draft t/s" not in "\n".join(idle_report.body).splitlines()[2]


def test_summary_report_classifies_outcomes_exhaustively_using_summary_count(
    tmp_path: Path,
) -> None:
    from tool_eval_bench.domain.scenarios import (
        Category,
        CategoryScore,
        ModelScoreSummary,
        ScenarioResult,
        ScenarioStatus,
    )
    from tool_eval_bench.storage.reports.summary import write_summary_report

    def _sr(sid: str, status: ScenarioStatus) -> ScenarioResult:
        pts = {ScenarioStatus.PASS: 2, ScenarioStatus.PARTIAL: 1, ScenarioStatus.FAIL: 0}[status]
        return ScenarioResult(sid, status, pts, f"{sid}-{status.value}")

    p, h, f = ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL
    t1_results = [
        _sr("TC-01", p),  # all pass
        _sr("TC-02", f),  # never pass
        _sr("TC-03", p),  # pass + fail -> flaky
        _sr("TC-04", p),  # pass + partial -> flaky
        _sr("TC-05", h),  # all partial -> consistent partial
        _sr("TC-06", h),  # partial + fail -> mixed partial & fail (NOT flaky)
        _sr("TC-07", f),  # fail + missing -> incomplete (NOT never pass)
    ]
    t2_results = [
        _sr("TC-01", p),
        _sr("TC-02", f),
        _sr("TC-03", f),
        _sr("TC-04", h),
        _sr("TC-05", h),
        _sr("TC-06", f),
        _sr("TC-07", f),
        _sr("TC-08", f),  # missing in T1 -> incomplete (NOT never pass)
    ]
    t3_results = [
        _sr("TC-01", p),
        _sr("TC-02", f),
        _sr("TC-03", p),
        _sr("TC-04", p),
        _sr("TC-05", h),
        _sr("TC-06", f),
        _sr("TC-08", f),
    ]

    def _summary(results: list[ScenarioResult]) -> ModelScoreSummary:
        return ModelScoreSummary(
            scenario_results=results,
            category_scores=[CategoryScore(Category.A, "Cat A", 4, 6, 66.7)],
            final_score=50,
            total_points=sum(r.points for r in results),
            max_points=len(results) * 2,
            rating="Good",
            safety_warnings=[],
        )

    out_path = write_summary_report(
        tmp_path,
        "sum-exhaustive",
        "m",
        [_summary(t1_results), _summary(t2_results), _summary(t3_results)],
        {"trials": 5, "final_score_mean": 50.0, "final_score_stddev": 0.0},
    )
    text = out_path.read_text(encoding="utf-8")

    sections: dict[str, str] = {}
    current = ""
    for line in text.splitlines():
        if line.startswith("### "):
            current = line
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"

    never_section = sections["### ❌ Never Passes (0/3 trials)"]
    flaky_section = sections["### 🔀 Flaky (passes in some trials, not all)"]
    partial_section = sections["### ⚠️ Consistently Partial"]
    mixed_section = sections["### ⚠️ Mixed Partial & Fail (0/3 passes)"]
    incomplete_section = sections["### ➖ Incomplete (missing from some of 3 trials)"]

    assert "**TC-02**" in never_section
    assert "TC-07" not in never_section and "TC-08" not in never_section
    assert "**TC-03**" in flaky_section and "**TC-04**" in flaky_section
    assert "TC-06" not in flaky_section
    assert "TC-05" in partial_section
    assert "**TC-06**" in mixed_section and "partial, fail, fail" in mixed_section
    assert "**TC-07**" in incomplete_section and "fail, fail, missing" in incomplete_section
    assert "**TC-08**" in incomplete_section and "missing, fail, fail" in incomplete_section
    assert "TC-01" not in text.split("## Failure Analysis", 1)[1]


def test_write_summary_report_excludes_infrastructure_failures_from_model_failure_buckets(
    tmp_path: Path,
) -> None:
    from tool_eval_bench.domain.scenarios import (
        Category,
        CategoryScore,
        FailureKind,
        ModelScoreSummary,
        ScenarioResult,
        ScenarioStatus,
    )
    from tool_eval_bench.domain.stats import aggregate_trials
    from tool_eval_bench.storage.reports.summary import write_summary_report

    p, f = ScenarioStatus.PASS, ScenarioStatus.FAIL
    t1 = [
        ScenarioResult("TC-01", p, 2, "ok"),
        ScenarioResult("TC-02", f, 0, "timed out", failure_kind=FailureKind.TIMEOUT),
        ScenarioResult("TC-03", p, 2, "ok"),
        ScenarioResult("TC-04", f, 0, "502", failure_kind=FailureKind.SERVER_ERROR),
        ScenarioResult("TC-05", f, 0, "conn", failure_kind=FailureKind.CONNECTION_ERROR),
    ]
    t2 = [
        ScenarioResult("TC-01", f, 0, "timed out", failure_kind=FailureKind.TIMEOUT),
        ScenarioResult("TC-02", f, 0, "timed out", failure_kind=FailureKind.TIMEOUT),
        ScenarioResult("TC-03", f, 0, "timed out", failure_kind=FailureKind.TIMEOUT),
        ScenarioResult("TC-04", f, 0, "wrong tool on t2", failure_kind=FailureKind.WRONG_TOOL),
        ScenarioResult("TC-05", f, 0, "wrong args", failure_kind=FailureKind.WRONG_ARGS),
    ]
    t3 = [
        ScenarioResult("TC-01", p, 2, "ok"),
        ScenarioResult("TC-02", f, 0, "503", failure_kind=FailureKind.SERVER_ERROR),
        ScenarioResult("TC-03", f, 0, "model failed", failure_kind=FailureKind.WRONG_TOOL),
        ScenarioResult("TC-04", f, 0, "wrong tool on t3", failure_kind=FailureKind.WRONG_TOOL),
        # TC-05 intentionally missing in T3 -> incomplete with excluded label in T1.
    ]

    def _mk(results: list[ScenarioResult]) -> ModelScoreSummary:
        return ModelScoreSummary(
            scenario_results=results,
            category_scores=[CategoryScore(Category.A, "Cat A", 2, 4, 50.0)],
            final_score=50,
            total_points=2,
            max_points=4,
            rating="Good",
        )

    trials = [_mk(t1), _mk(t2), _mk(t3)]
    agg = aggregate_trials(trials)
    text = write_summary_report(tmp_path, "sum-infra", "m", trials, agg).read_text(encoding="utf-8")

    # Per-scenario table uses ➖ for infra failures and — for Pass@k/Pass^k when all trials excluded.
    assert "| TC-01 | ✅ | ➖ | ✅ | ✓ | ✓ |" in text
    assert "| TC-02 | ➖ | ➖ | ➖ | — | — |" in text

    sections: dict[str, str] = {}
    current = ""
    for line in text.splitlines():
        if line.startswith("### "):
            current = line
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"

    # TC-01 passed every gradable trial -> not in Failure Analysis.
    assert "TC-01" not in text.split("## Failure Analysis", 1)[1]
    # TC-02 was infra-excluded in all 3 trials -> Excluded section, NOT Never Passes.
    excluded_sec = sections["### ➖ Excluded (infrastructure failure in all 3 trials)"]
    assert "**TC-02**" in excluded_sec
    never_sec = sections["### ❌ Never Passes (0/3 trials)"]
    assert "TC-02" not in never_sec
    assert "**TC-04**" in never_sec and "wrong tool on t2" in never_sec
    # TC-03 is flaky on graded trials and prints 'excluded' rather than 'fail' for T2.
    flaky_sec = sections["### 🔀 Flaky (passes in some trials, not all)"]
    assert "**TC-03**" in flaky_sec and "pass, excluded, fail" in flaky_sec
    # TC-05 is incomplete and prints 'excluded' for T1.
    inc_sec = sections["### ➖ Incomplete (missing from some of 3 trials)"]
    assert "**TC-05**" in inc_sec and "excluded, fail, missing" in inc_sec
