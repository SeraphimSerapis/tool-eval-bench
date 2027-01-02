"""ScoredRun turns the flags into run_benchmark kwargs and the resume RunSettings."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

import pytest

from tool_eval_bench.application import service as service_module
from tool_eval_bench.application.run_config import build_run_config
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli.commands import resolve_scenarios
from tool_eval_bench.cli.dispatch import _resume_config_mismatches
from tool_eval_bench.cli.legacy_parser import make_parser
from tool_eval_bench.cli.scored_run import ScoredRun

# Supplied per call site by the runners, never by the builder.
RUNNER_OWNED = {
    "on_scenario_start",
    "on_scenario_result",
    "on_scenario_audit",
    "on_scenario_turn",
    "rate_limit_observer",
    "throughput_samples",
    "allow_running_claim",
}
JUDGE_KWARGS = {
    "decision_judge_base_url",
    "decision_judge_model",
    "decision_judge_api_key",
    "decision_judge",
}
SCORING_FLAGS = [
    "--temperature",
    "0.3",
    "--timeout",
    "45",
    "--max-turns",
    "5",
    "--seed",
    "7",
    "--reference-date",
    "2026-03-20",
    "--parallel",
    "2",
    "--error-rate",
    "0.1",
    "--alpha",
    "0.5",
    "--weight-by-difficulty",
    "--system-prompt",
    "Be terse.",
    "--variant-seed",
    "3",
]
JUDGE_FLAGS = [
    "--decision-judge-base-url",
    "http://judge.test/v1",
    "--decision-judge-model",
    "judge-model",
]


def _request(flags: list[str], scenarios: list[Any] | None = None, **hidden: Any) -> ScoredRun:
    """Build a request the way a runner does; ``hidden`` sets dispatch's ``args._*`` attributes."""
    args = make_parser().parse_args(flags)
    for name, value in hidden.items():
        setattr(args, name, value)
    return ScoredRun.from_args(
        args,
        model="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        scenarios=scenarios if scenarios is not None else resolve_scenarios(args),
        extra_params={"top_p": 0.9},
        scenario_packs=None,
        context_pressure_config={"ratio": 0.5},
    )


def _service_parameters() -> set[str]:
    params = inspect.signature(BenchmarkService.run_benchmark).parameters
    # scenario_ids is the API's alternative to scenarios; the CLI always resolves.
    return set(params) - {"self", "scenario_ids"}


def test_service_kwargs_cover_every_service_parameter_with_a_judge() -> None:
    request = _request([*SCORING_FLAGS, *JUDGE_FLAGS])

    assert set(request.service_kwargs()) == _service_parameters() - RUNNER_OWNED


def test_service_kwargs_omit_the_judge_without_a_judge_url() -> None:
    request = _request(SCORING_FLAGS)

    assert not request.audits_answers
    assert set(request.service_kwargs()) == _service_parameters() - RUNNER_OWNED - JUDGE_KWARGS


def test_judge_key_is_read_from_the_environment_only_with_a_judge_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOOL_EVAL_DECISION_JUDGE_API_KEY", "judge-secret")

    assert _request(SCORING_FLAGS).judge is None
    judged = _request([*SCORING_FLAGS, *JUDGE_FLAGS]).service_kwargs()
    assert judged["decision_judge_api_key"] == "judge-secret"


def test_run_settings_match_what_the_service_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    full = resolve_scenarios(make_parser().parse_args([]))
    # A resume: the run executes a subset but records the original protocol.
    request = _request(
        [*SCORING_FLAGS, *JUDGE_FLAGS],
        full[:3],
        _resume_run_id="run-1",
        _resume_prior_results=[],
        _resume_scenarios=full,
    )
    assert request.scenarios == full[:3]
    stored: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    def capture(
        settings: Any,
        *,
        scenarios: Any,
        metadata: Any,
        scenario_packs: Any,
        perf_preset: Any,
        perf_passes: Any,
    ) -> None:
        stored.update(settings=settings, scenarios=scenarios, scenario_packs=scenario_packs)
        raise _Stop

    monkeypatch.setattr(service_module, "build_run_config", capture)
    monkeypatch.setattr(service_module, "_collect_metadata_safe", _no_metadata)
    with pytest.raises(_Stop):
        asyncio.run(
            BenchmarkService(repo=None, reporter=None).run_benchmark(**request.service_kwargs())
        )

    settings = request.run_settings()
    assert stored["settings"] == settings
    assert settings.decision_judge is not None and settings.decision_judge["checks"]
    assert [s.id for s in stored["scenarios"]] == [s.id for s in request.config_scenarios()]
    assert [s.user_message for s in stored["scenarios"]] == [
        s.user_message for s in request.config_scenarios()
    ]


async def _no_metadata(*_args: Any) -> dict[str, Any]:
    return {}


def test_resume_check_compares_the_callers_scenarios_not_a_stale_args_attribute() -> None:
    full = resolve_scenarios(make_parser().parse_args([]))
    args = make_parser().parse_args([*SCORING_FLAGS, *JUDGE_FLAGS])
    stored = _request([*SCORING_FLAGS, *JUDGE_FLAGS], full)
    previous = build_run_config(
        stored.run_settings(),
        scenarios=stored.config_scenarios(),
        metadata={},
        scenario_packs=None,
    )
    # Left by an earlier resume plan; the explicit scenarios must still win.
    args._resume_scenarios = full[:3]

    mismatches = _resume_config_mismatches(
        previous,
        model="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        scenarios=full,
        args=args,
        extra_params={"top_p": 0.9},
        scenario_packs=None,
        context_pressure={"ratio": 0.5},
    )

    assert mismatches == []


# ---------------------------------------------------------------------------
# Scored --perf samples & SQLite storage / reader compatibility
# ---------------------------------------------------------------------------


async def _no_metadata(*_args: Any) -> dict[str, Any]:
    return {}


@pytest.mark.parametrize(
    "mode_flags", [[], ["--no-live"], ["--json"]], ids=["live", "plain", "json"]
)
def test_scored_perf_row_counts_failed_cells_in_every_mode(
    mode_flags: list[str],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import os
    import sys

    from tests._mode_harness import FAILED_CELL, OK_CELL
    from tests.conftest import open_repository
    from tests.test_e2e import SmokeMockAdapter
    from tool_eval_bench.cli import dispatch, helpers, perf, session_setup

    for key in list(os.environ):
        if key.startswith("TOOL_EVAL_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(perf, "run_llama_benchy", lambda *a, **k: [OK_CELL, FAILED_CELL])
    monkeypatch.setattr(session_setup, "_build_run_context", lambda *a, **k: None)
    monkeypatch.setattr(service_module, "_collect_metadata_safe", _no_metadata)
    monkeypatch.setattr(
        BenchmarkService, "_adapter_for", lambda *_args, **_kwargs: SmokeMockAdapter()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "--base-url",
            "http://localhost:9999",
            "--model",
            "perf-model",
            "--backend",
            "vllm",
            "--scenarios",
            "TC-01",
            "--perf",
            "--no-preflight",
            "--no-warmup",
            "--no-probe-engine",
            "--output-dir",
            str(tmp_path / "runs"),
            *mode_flags,
        ],
    )

    dispatch.main()

    capsys.readouterr()
    (stored,) = open_repository(db_path=str(tmp_path / "data" / "benchmarks.sqlite")).list()
    assert stored["scores"]["throughput"] == {
        "samples": 2,
        "failed": 1,
        "results": [OK_CELL.to_result()],
    }


def test_scored_report_is_identical_with_or_without_failed_cells(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timezone

    from tests._mode_harness import FAILED_CELL, OK_CELL
    from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus
    from tool_eval_bench.evals.scenarios import SCENARIOS
    from tool_eval_bench.runner.orchestrator import score_results
    from tool_eval_bench.storage.reports import MarkdownReporter
    from tool_eval_bench.storage.reports import scenario as scenario_report

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _FrozenDatetime:
            return cls(2026, 10, 9, 4, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(scenario_report, "datetime", _FrozenDatetime)
    tc01 = next(s for s in SCENARIOS if s.id == "TC-01")
    summary = score_results([ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok")], [tc01])

    def report(samples: list[Any], root: Any) -> bytes:
        path = MarkdownReporter(root=str(root)).write_scenario_report(
            "run-1", "perf-model", summary, throughput_samples=samples
        )
        return path.read_bytes()

    with_failed = report([OK_CELL, FAILED_CELL], tmp_path / "a")
    successful_only = report([OK_CELL], tmp_path / "b")
    assert with_failed == successful_only
    assert b"## Throughput Metrics" in with_failed


async def _run_scored_with_perf(tmp_path: Any, throughput: list[Any] | None) -> dict[str, Any]:
    from tests.conftest import open_repository
    from tests.test_e2e import SmokeMockAdapter
    from tool_eval_bench.evals.scenarios import SCENARIOS
    from tool_eval_bench.storage.reports import MarkdownReporter

    tc01 = next(s for s in SCENARIOS if s.id == "TC-01")
    svc = BenchmarkService(
        repo=open_repository(db_path=str(tmp_path / "bench.sqlite")),
        reporter=MarkdownReporter(root=str(tmp_path / "runs")),
    )
    svc._adapter_for = lambda *_args, **_kwargs: SmokeMockAdapter()  # type: ignore[method-assign]
    return await svc.run_benchmark(
        model="perf-model",
        backend="vllm",
        base_url="http://localhost:9999",
        scenarios=[tc01],
        timeout_seconds=10.0,
        throughput_samples=throughput,
    )


@pytest.mark.asyncio
async def test_scored_perf_stores_throughput_and_readers_ignore_it(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import copy
    import json

    from rich.console import Console

    from tests._mode_harness import FAILED_CELL, OK_CELL
    from tests.conftest import open_repository
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli.history import compare_runs, print_history
    from tool_eval_bench.cli.leaderboard import export_runs, print_leaderboard

    with_perf = await _run_scored_with_perf(tmp_path, [OK_CELL, FAILED_CELL])
    without_perf = await _run_scored_with_perf(tmp_path, None)
    repo = open_repository(db_path=str(tmp_path / "bench.sqlite"))
    stored = repo.get(with_perf["run_id"])
    assert stored["scores"]["throughput"] == {
        "samples": 2,
        "failed": 1,
        "results": [OK_CELL.to_result()],
    }
    assert stored["scores"]["throughput"]["results"][0]["tg_tps"] == 94.81
    assert "secret" not in json.dumps(stored)
    assert stored["scores"]["final_score"] == 100
    assert "throughput" not in repo.get(without_perf["run_id"])["scores"]
    assert with_perf["config"]["config_fingerprint"] == without_perf["config"]["config_fingerprint"]

    rows = repo.list()
    stripped = copy.deepcopy(rows)
    for row in stripped:
        row["scores"].pop("throughput", None)

    def render_all(runs: list[dict[str, Any]]) -> dict[str, str]:
        by_id = {run["run_id"]: run for run in runs}
        monkeypatch.setattr(
            run_queries, "recent_runs", lambda limit=15, **_f: copy.deepcopy(runs[:limit])
        )
        monkeypatch.setattr(
            run_queries,
            "recent_leaderboard_runs",
            lambda limit=500, **_f: copy.deepcopy(runs[:limit]),
        )
        monkeypatch.setattr(
            run_queries,
            "resolve_run",
            lambda run_id: (run_id, copy.deepcopy(by_id[run_id])) if run_id in by_id else None,
        )
        out: dict[str, str] = {}
        for name, render in {
            "history": print_history,
            "leaderboard": print_leaderboard,
            "compare": lambda c: compare_runs(c, runs[1]["run_id"], runs[0]["run_id"]),
            "export-json": lambda c: export_runs(c, fmt="json"),
            "export-csv": lambda c: export_runs(c, fmt="csv"),
        }.items():
            console = Console(record=True, width=200)
            capsys.readouterr()
            render(console)
            out[name] = console.export_text() + capsys.readouterr().out
        return out

    with_key = render_all(rows)
    without_key = render_all(stripped)
    assert with_key == without_key
    assert rows[0]["run_id"] in with_key["history"]
    assert "perf-model" in with_key["leaderboard"]
    assert json.loads(with_key["export-json"])[0]["model"] == "perf-model"
    assert rows[0]["run_id"] in with_key["export-csv"]
    assert "TC-01" in with_key["compare"]


# ---------------------------------------------------------------------------
# Trial statistics & web run summaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["live", "plain", "json"])
@pytest.mark.parametrize("resumed", [False, True])
def test_trial_statistics_agree_across_runners_for_timeouts_and_resumes(
    mode: str, resumed: bool, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    from rich.console import Console

    from tool_eval_bench.cli import display, run_io, scored_runners
    from tool_eval_bench.domain.scenarios import ModelScoreSummary, ScenarioResult, ScenarioStatus
    from tool_eval_bench.evals.scenarios import SCENARIOS
    from tool_eval_bench.runner.orchestrator import score_results

    tc01 = next(s for s in SCENARIOS if s.id == "TC-01")
    tc04 = next(s for s in SCENARIOS if s.id == "TC-04")
    pass_01 = ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok")
    second = (
        ScenarioResult("TC-04", ScenarioStatus.PASS, 2, "ok")
        if resumed
        else ScenarioResult("TC-04", ScenarioStatus.FAIL, 0, "timed out", failure_kind="timeout")
    )

    class _Service:
        def __init__(self, rows: list[ScenarioResult]) -> None:
            self.executed = {r.scenario_id: r for r in rows}
            self.stored = rows
            self.calls: list[dict[str, Any]] = []

        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            scenarios = kwargs["scenarios"]
            for idx, sc in enumerate(scenarios):
                if on_result := kwargs.get("on_scenario_result"):
                    await on_result(sc, self.executed[sc.id], idx, len(scenarios))
            return {
                "run_id": "run-1",
                "scores": {
                    "final_score": 0,
                    "scenario_results": [copy.deepcopy(r.to_dict()) for r in self.stored],
                },
            }

    class _Display:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.results: dict[str, ScenarioResult] = {}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        async def on_scenario_start(self, *a: Any) -> None:
            pass

        async def on_scenario_result(
            self, scenario: Any, result: ScenarioResult, idx: int, total: int
        ) -> None:
            self.results[scenario.id] = result

        def on_rate_limit(self, *a: Any) -> None:
            pass

        def set_finished(self, *a: Any, **kw: Any) -> None:
            pass

    def key(s: ModelScoreSummary) -> tuple[Any, ...]:
        return (
            s.final_score,
            s.total_points,
            s.max_points,
            s.weighted_score,
            s.excluded_scenarios,
            [(c.category, c.earned, c.max_points) for c in s.category_scores],
        )

    args = make_parser().parse_args(
        [
            "--scenarios",
            "TC-01",
            "TC-04",
            "--trials",
            "2",
            "--output-dir",
            str(tmp_path),
            *(["--weight-by-difficulty"] if resumed else []),
        ]
    )
    if resumed:
        args.scenarios = ["TC-04"]
        args._resume_remaining_scenarios = [tc04]
        args._resume_scenarios = [tc01, tc04]
        args._resume_prior_results = [pass_01.to_dict()]
        args._resume_run_id = "run-1"

    rows = [pass_01, second]
    service = _Service(rows)
    summaries: list[ModelScoreSummary] = []
    monkeypatch.setattr(run_io, "aggregate_trials", lambda t: (summaries.extend(t), {})[1])
    monkeypatch.setattr(display, "BenchmarkDisplay", _Display)
    monkeypatch.setattr(run_io, "emit_json_output", lambda *a, **k: None)
    console = Console(record=True)
    if mode == "live":
        scored_runners._run_with_live_display(service, console, "m", "M", "vllm", "url", None, args)  # type: ignore[arg-type]
    elif mode == "plain":
        scored_runners._run_plain(service, console, "m", "M", "vllm", "url", None, args)  # type: ignore[arg-type]
    else:
        scored_runners._run_json(service, "m", "vllm", "url", None, args)  # type: ignore[arg-type]

    expected = score_results(
        [ScenarioResult.from_dict(r.to_dict()) for r in rows],
        [tc01, tc04],
        alpha=0.7,
        weight_by_difficulty=resumed,
    )
    assert [key(s) for s in summaries] == [key(expected)] * 2
    if resumed:
        assert expected.max_points == 4 and expected.weighted_score is not None
        assert service.calls[0]["resume_run_id"] == "run-1" and [
            s.id for s in service.calls[0]["scenarios"]
        ] == ["TC-04"]
        assert service.calls[1]["resume_run_id"] is None and [
            s.id for s in service.calls[1]["scenarios"]
        ] == ["TC-01", "TC-04"]
    else:
        assert expected.final_score == 100 and expected.excluded_scenarios == ["TC-04"]


@pytest.mark.asyncio
async def test_run_summaries_headlines_details_and_sessions(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re
    from importlib.resources import files

    from tests.web_support import TEST_TOKEN, web_client
    from tool_eval_bench.application.run_summary import (
        RUN_TYPE_LABELS,
        detail,
        headline,
        session_entry,
        type_label,
    )
    from tool_eval_bench.storage.db import RunRepository
    from tool_eval_bench.web import create_app

    def run_row(rt: str, scores: dict[str, Any], **cfg: Any) -> dict[str, Any]:
        return {
            "run_id": f"r-{rt}",
            "run_type": rt,
            "status": "completed",
            "config": cfg,
            "scores": scores,
        }

    spec = run_row(
        "spec-bench",
        {
            "samples": 2,
            "failed": 0,
            "results": [
                {
                    "prompt_type": "code",
                    "depth": 0,
                    "tg_tps": 80.0,
                    "effective_tg_tps": 120.0,
                    "acceptance_rate": 0.8,
                    "acceptance_length": 3.2,
                    "speedup_ratio": None,
                    "ttft_ms": 41.6,
                },
                {
                    "prompt_type": "filler",
                    "depth": 4096,
                    "tg_tps": 70.0,
                    "effective_tg_tps": 100.0,
                    "acceptance_rate": 0.6,
                    "acceptance_length": 2.4,
                    "speedup_ratio": None,
                    "ttft_ms": 90.2,
                },
            ],
        },
        method="mtp",
    )
    perf = run_row(
        "perf",
        {
            "samples": 3,
            "results": [
                {"depth": 0, "concurrency": 1, "pp_tps": 3000.0, "tg_tps": 55.0, "ttft_ms": 120.0},
                {"depth": 0, "concurrency": 4, "pp_tps": 5000.0, "tg_tps": 160.0, "ttft_ms": 300.0},
                {
                    "depth": 32768,
                    "concurrency": 1,
                    "pp_tps": 2500.0,
                    "tg_tps": 40.0,
                    "ttft_ms": 900.0,
                },
            ],
        },
        perf_preset="long",
        pp=2048,
        tg=128,
    )
    pressure = run_row(
        "context-pressure",
        {
            "levels": 3,
            "planned_levels": 3,
            "breaking_point": 0.75,
            "first_degradation": 0.9,
            "level_results": [
                {"ratio": 0.5, "fill_tokens": 60000, "score_pct": 100.0, "pass_count": 5},
                {"ratio": 0.75, "fill_tokens": 90000, "score_pct": 100.0, "pass_count": 5},
                {
                    "ratio": 0.9,
                    "fill_tokens": 108000,
                    "score_pct": 40.0,
                    "pass_count": 2,
                    "error": "Sweep level failed: http://10.0.0.5:8000 refused",
                },
            ],
        },
    )
    needle = run_row(
        "needle",
        {
            "final_score": 75,
            "accuracy": 75.0,
            "effective_context": 65536,
            "cells": [
                {"context_tokens": 32768, "depth_percent": 50.0, "found": True},
                {"context_tokens": 65536, "depth_percent": 50.0, "found": True},
                {"context_tokens": 131072, "depth_percent": 50.0, "found": False},
                {"context_tokens": 131072, "depth_percent": 90.0, "found": True},
                {"context_tokens": 262144, "depth_percent": 50.0, "found": False, "error": True},
            ],
        },
    )
    gsm8k = run_row(
        "gsm8k",
        {
            "final_score": 90,
            "accuracy": 90.0,
            "correct": 45,
            "total": 50,
            "errors": 0,
            "dataset_size": 1319,
            "n_shots": 8,
        },
    )
    mmlu_pro = run_row(
        "mmlu-pro",
        {
            "final_score": 72,
            "accuracy": 72.0,
            "correct": 360,
            "total": 500,
            "errors": 0,
            "dataset_size": 10689,
            "n_shots": 5,
            "dataset": "clean",
        },
    )

    assert headline(spec) == {
        "label": "effective decode",
        "value": 110.0,
        "unit": "tok/s",
        "detail": "70% accepted",
    }
    hp = headline(perf)
    assert hp is not None and (hp["label"], hp["value"], hp["unit"]) == ("decode", 55.0, "tok/s")
    assert headline(pressure) == {
        "label": "holds to",
        "value": 75.0,
        "unit": "% fill",
        "detail": None,
    }
    assert (
        headline(run_row("context-pressure", {"breaking_point": None, "first_degradation": 0.5}))[
            "label"
        ]
        == "degrades at"
    )  # type: ignore[index]
    assert headline(run_row("context-pressure", {"levels": 0})) is None
    hn = headline(needle)
    assert hn is not None and (hn["value"], hn["detail"]) == (75.0, "effective to 65,536 tokens")
    hg = headline(gsm8k)
    assert hg is not None and (hg["value"], hg["detail"]) == (90.0, "50 of 1,319 q, 8-shot")
    hmp = headline(mmlu_pro)
    assert hmp is not None and (hmp["label"], hmp["value"], hmp["unit"], hmp["detail"]) == (
        "accuracy",
        72.0,
        "%",
        "500 of 10,689 q, 5-shot, clean",
    )
    assert headline(run_row("mmlu-pro", {"correct": 0, "total": 5, "errors": 5})) is None
    assert headline(run_row("gsm8k", {"correct": 0, "total": 5, "errors": 5})) is None
    assert all(
        headline(x) is None
        for x in (
            run_row("tool_eval", {"final_score": 90}),
            {"run_id": "old", "scores": {"final_score": 90}},
            run_row("spec-bench", {"results": []}),
            run_row("perf", {"samples": 3}),
        )
    )
    ht = headline(run_row("toolscale", {"accuracy": 62.5}))
    assert ht is not None and (ht["label"], ht["value"]) == ("accuracy", 62.5)

    d_spec = detail(spec)
    assert d_spec is not None and d_spec["table"] is not None
    assert "speedup_ratio" not in [c["key"] for c in d_spec["table"]["columns"]]
    assert d_spec["table"]["rows"][0]["acceptance_rate"] == 80.0
    assert {"label": "Method", "value": "mtp", "unit": ""} in d_spec["stats"]
    assert {"label": "Mean acceptance", "value": 70.0, "unit": "%"} in d_spec["stats"]
    d_perf = detail(perf)
    assert d_perf is not None and d_perf["table"] is not None
    rows_p = d_perf["table"]["rows"]
    assert [(r["depth"], r["concurrency"]) for r in rows_p] == [(0, 1), (0, 4), (32768, 1)]
    assert (rows_p[1]["tg_tps"], rows_p[1]["tg_tps_total"]) == (40.0, 160.0)
    d_pres = detail(pressure)
    assert d_pres is not None and d_pres["table"] is not None
    assert [r["outcome"] for r in d_pres["table"]["rows"]] == [
        "",
        "",
        "error",
    ] and "10.0.0.5" not in repr(d_pres)
    d_ndl = detail(needle)
    assert d_ndl is not None and d_ndl["table"] is not None
    assert [r["outcome"] for r in d_ndl["table"]["rows"]] == [
        "found",
        "found",
        "missed",
        "found",
        "error",
    ]
    d_mpro = detail(mmlu_pro)
    assert d_mpro == {
        "stats": [
            {"label": "Accuracy", "value": 72.0, "unit": "%"},
            {"label": "Items", "value": 500, "unit": ""},
            {"label": "Errors", "value": 0, "unit": ""},
            {"label": "Sample", "value": "500 of 10,689 q, 5-shot, clean", "unit": ""},
        ],
        "table": None,
    }
    assert detail(run_row("tool_eval", {})) is None
    assert detail(run_row("decision", {"accuracy": 80.0, "rating": "Good", "flag": True})) == {
        "stats": [{"label": "Accuracy", "value": 80.0, "unit": ""}],
        "table": None,
    }

    assert session_entry(needle)["final_score"] is None
    t_ent = session_entry(run_row("tool_eval", {"final_score": 93}))
    assert (t_ent["final_score"], t_ent["type_label"], t_ent["headline"]) == (
        93,
        "Tool calls",
        None,
    )
    assert (
        type_label("spec-bench") == "Spec decode"
        and type_label("mmlu-pro") == "MMLU-Pro"
        and type_label("new_mode") == "New mode"
    )

    html = files("tool_eval_bench.web.static").joinpath("index.html").read_text(encoding="utf-8")
    sel = html[html.index('id="history-type-filter"') :]
    option_pairs = [
        (val, label.strip())
        for val, label in re.findall(
            r'<option value="([^"]*)">([^<]+)</option>', sel[: sel.index("</select>")]
        )
        if val
    ]
    assert len(option_pairs) == len(dict(option_pairs)), "duplicate run_type options in index.html"
    assert dict(option_pairs) == RUN_TYPE_LABELS

    monkeypatch.chdir(tmp_path)
    with RunRepository() as repo:
        for rid, rt, sc in (
            ("tool", "tool_eval", {"final_score": 93, "scenario_results": []}),
            ("spec", "spec-bench", spec["scores"]),
            ("needle", "needle", needle["scores"]),
        ):
            repo.upsert_scenario_run(
                {
                    "run_id": rid,
                    "run_type": rt,
                    "config": {"model": "qwen3.8-flash-next"},
                    "metadata": {"session_id": "sess-1"},
                    "scores": sc,
                }
            )
        repo.upsert_scenario_run(
            {
                "run_id": "other",
                "config": {"model": "qwen3.8-flash-next"},
                "metadata": {"session_id": "sess-2"},
                "scores": {"final_score": 50},
            }
        )
        repo.upsert_scenario_run({"run_id": "lone", "config": {"model": "m"}, "scores": {}})
    async with web_client(create_app(token=TEST_TOKEN)) as client:
        tool_j = (await client.get("/api/runs/tool")).json()
        spec_j = (await client.get("/api/runs/spec")).json()
        listed = {r["run_id"]: r for r in (await client.get("/api/runs")).json()["runs"]}
        lone_j = (await client.get("/api/runs/lone")).json()
    assert [e["run_id"] for e in tool_j["session"]] == ["spec", "needle"] and tool_j[
        "detail"
    ] is None
    assert tool_j["session"][0]["headline"]["label"] == "effective decode"
    assert (
        [e["run_id"] for e in spec_j["session"]] == ["tool", "needle"]
        and spec_j["session"][0]["final_score"] == 93
        and spec_j["detail"]["table"]["rows"]
    )
    assert (
        listed["spec"]["type_label"] == "Spec decode"
        and listed["spec"]["headline"]["unit"] == "tok/s"
        and listed["tool"]["headline"] is None
    )
    assert lone_j["session"] == []


def test_scored_runners_propagate_parallel_to_live_and_stored_summaries(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from tool_eval_bench.cli import display, scored_runners
    from tool_eval_bench.domain.scenarios import ModelScoreSummary, ScenarioResult, ScenarioStatus
    from tool_eval_bench.evals.scenarios import SCENARIOS

    tc01 = next(s for s in SCENARIOS if s.id == "TC-01")
    res01 = ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok", turn_latencies_ms=[2500.0])

    args = make_parser().parse_args(
        ["--scenarios", "TC-01", "--parallel", "4", "--output-dir", str(tmp_path)]
    )

    stored_from_config = scored_runners._score_stored_trial(
        {
            "config": {"concurrency": 4},
            "scores": {"scenario_results": [res01.to_dict()]},
        },
        make_parser().parse_args(["--scenarios", "TC-01", "--output-dir", str(tmp_path)]),
        [tc01],
    )
    assert stored_from_config is not None and stored_from_config.parallel == 4

    finished: list[ModelScoreSummary] = []

    class _Service:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            if on_result := kwargs.get("on_scenario_result"):
                await on_result(tc01, res01, 0, 1)
            return {
                "run_id": "run-par-live",
                "config": {"concurrency": 4},
                "scores": {
                    "final_score": 100,
                    "parallel": 4,
                    "scenario_results": [res01.to_dict()],
                },
            }

    class _Display:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.results: dict[str, ScenarioResult] = {}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        async def on_scenario_start(self, *a: Any) -> None:
            pass

        async def on_scenario_result(
            self, scenario: Any, result: ScenarioResult, idx: int, total: int
        ) -> None:
            self.results[scenario.id] = result

        def on_rate_limit(self, *a: Any) -> None:
            pass

        def set_finished(self, summary: ModelScoreSummary, **kw: Any) -> None:
            finished.append(summary)

    monkeypatch.setattr(display, "BenchmarkDisplay", _Display)
    scored_runners._run_with_live_display(
        _Service(),
        Console(record=True),
        "m",
        "M",
        "vllm",
        "http://localhost:8000",
        None,
        args,  # type: ignore[arg-type]
    )
    assert len(finished) == 1 and finished[0].parallel == 4


def test_perf_sweep_outcome_state_machine_and_validation() -> None:
    from tool_eval_bench.cli.session_setup import SweepOutcome, _PerfSweep
    from tool_eval_bench.runner.perf_presets import plan_perf

    plan = plan_perf("short")
    complete = _PerfSweep([], plan)
    degraded = _PerfSweep([], plan, incomplete=True, interrupted=False)
    interrupted = _PerfSweep([], plan, interrupted=True)
    explicit = _PerfSweep([], plan, SweepOutcome.DEGRADED)

    assert (complete.outcome, complete.incomplete, complete.interrupted) == (
        SweepOutcome.COMPLETE,
        False,
        False,
    )
    assert (degraded.outcome, degraded.incomplete, degraded.interrupted) == (
        SweepOutcome.DEGRADED,
        True,
        False,
    )
    assert (interrupted.outcome, interrupted.incomplete, interrupted.interrupted) == (
        SweepOutcome.INTERRUPTED,
        True,
        True,
    )
    assert explicit.outcome is SweepOutcome.DEGRADED

    with pytest.raises(ValueError, match="interrupted=True and incomplete=False"):
        _PerfSweep([], plan, incomplete=False, interrupted=True)
    with pytest.raises(ValueError, match="Contradictory outcome"):
        _PerfSweep([], plan, SweepOutcome.COMPLETE, incomplete=True)


def test_scored_run_from_args_prefers_explicit_typed_kwargs_over_hidden_attrs() -> None:
    from tool_eval_bench.cli.resume_mode import ResumePlan
    from tool_eval_bench.cli.session_setup import SweepOutcome, _PerfSweep
    from tool_eval_bench.domain.review import ReviewerSettings
    from tool_eval_bench.runner.perf_presets import plan_perf

    full = resolve_scenarios(make_parser().parse_args([]))
    args = make_parser().parse_args(["--perf", "--scenarios", "TC-01"])
    args._request_headers = {"X-Stale": "1"}
    args._session_header = "X-Stale-Session"
    args._reviewer = ReviewerSettings(model="stale-critic")
    args._resume_run_id = "stale-run"
    args._resume_prior_results = [{"scenario_id": "TC-01"}]
    args._resume_scenarios = full[:1]
    args._perf_preset = "short"
    args._perf_passes = [{"fake": True}]
    args._perf_incomplete = False

    typed_reviewer = ReviewerSettings(model="typed-critic")
    typed_resume = ResumePlan(run_id="typed-run", prior_results=[], scenarios=full[:2])
    typed_sweep = _PerfSweep([], plan_perf("short", pp=512), SweepOutcome.DEGRADED)

    req = ScoredRun.from_args(
        args,
        model="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        scenarios=full[:1],
        extra_params=None,
        scenario_packs=None,
        extra_headers={"X-Typed": "2"},
        session_header="X-Typed-Session",
        reviewer=typed_reviewer,
        resume_plan=typed_resume,
        perf_sweep=typed_sweep,
    )
    assert req.extra_headers == {"X-Typed": "2"}
    assert req.session_header == "X-Typed-Session"
    assert req.reviewer is typed_reviewer
    assert (req.resume_run_id, req.resume_prior_results, req.resume_scenarios) == (
        "typed-run",
        [],
        full[:2],
    )
    assert (req.perf_preset, req.perf_passes, req.perf_incomplete) == ("custom", None, True)

    cleared = ScoredRun.from_args(
        args,
        model="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        scenarios=full[:1],
        extra_params=None,
        scenario_packs=None,
        extra_headers=None,
        session_header=None,
        reviewer=None,
        resume_plan=None,
        perf_sweep=None,
    )
    assert (
        cleared.extra_headers,
        cleared.session_header,
        cleared.reviewer,
        cleared.resume_run_id,
        cleared.perf_incomplete,
    ) == (None, None, None, None, False)


@pytest.mark.parametrize(
    ("target_fields", "legacy_attrs", "expected"),
    [
        pytest.param(
            {
                "request_headers": {"X-Target": "1"},
                "session_header": "X-Target-Session",
                "reviewer": "typed",
                "perf_sweep": "typed",
            },
            {
                "_request_headers": {"X-Legacy": "0"},
                "_session_header": "X-Legacy-Session",
                "_reviewer": "legacy",
            },
            {
                "extra_headers": {"X-Target": "1"},
                "session_header": "X-Target-Session",
                "reviewer": "typed",
                "perf_sweep": "typed",
            },
            id="target-fields-win-over-legacy-attrs",
        ),
        pytest.param(
            {"request_headers": {}, "session_header": None, "reviewer": None, "perf_sweep": None},
            {
                "_request_headers": {"X-Legacy": "1"},
                "_session_header": "X-Legacy-Session",
                "_reviewer": "legacy",
            },
            {
                "extra_headers": "UNSET",
                "session_header": "UNSET",
                "reviewer": "UNSET",
                "perf_sweep": "UNSET",
            },
            id="empty-headers-and-none-fall-back-when-legacy-attrs-present",
        ),
        pytest.param(
            {"request_headers": {}, "session_header": None, "reviewer": None, "perf_sweep": None},
            {},
            {
                "extra_headers": {},
                "session_header": None,
                "reviewer": None,
                "perf_sweep": "UNSET",
            },
            id="explicit-empty-and-none-without-legacy-attrs",
        ),
    ],
)
def test_plan_resume_and_run_scored_mode_forward_identical_target_options(
    target_fields: dict[str, Any],
    legacy_attrs: dict[str, Any],
    expected: dict[str, Any],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rich.console import Console

    from tool_eval_bench.cli import resume_mode, scored_runners
    from tool_eval_bench.cli.scored_run import _UNSET, ResumePlan, target_option_overrides
    from tool_eval_bench.cli.session_setup import _PerfSweep, _Target
    from tool_eval_bench.domain.review import ReviewerSettings
    from tool_eval_bench.runner.perf_presets import plan_perf

    typed_reviewer = ReviewerSettings(model="typed-critic")
    legacy_reviewer = ReviewerSettings(model="legacy-critic")
    typed_sweep = _PerfSweep([], plan_perf("short"))

    def _materialize(value: Any) -> Any:
        if value == "typed":
            return typed_reviewer
        if value == "legacy":
            return legacy_reviewer
        if value == "UNSET":
            return _UNSET
        return value

    parser = make_parser()
    args = parser.parse_args(
        ["--resume", "run-prev", "--no-live", "--output-dir", str(tmp_path / "runs")]
    )
    for attr, val in legacy_attrs.items():
        setattr(args, attr, _materialize(val))

    target = _Target(
        args=args,
        parser=parser,
        console=Console(quiet=True),
        model="m",
        display_name="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        display_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        extra_params={},
        run_context=None,
        request_headers=target_fields["request_headers"],
        session_header=target_fields["session_header"],
        reviewer=_materialize(target_fields["reviewer"]),
        perf_sweep=typed_sweep if target_fields["perf_sweep"] == "typed" else None,
    )

    expected_resolved = {
        "extra_headers": _materialize(expected["extra_headers"]),
        "session_header": _materialize(expected["session_header"]),
        "reviewer": _materialize(expected["reviewer"]),
        "perf_sweep": typed_sweep if expected["perf_sweep"] == "typed" else _UNSET,
    }
    assert target_option_overrides(target, args) == expected_resolved

    resume_captured: dict[str, Any] = {}
    runner_captured: dict[str, Any] = {}

    monkeypatch.setattr(
        resume_mode,
        "_load_resumable",
        lambda *_a, **_kw: ({"config": {}, "status": "interrupted"}, []),
    )
    monkeypatch.setattr(resume_mode._commands, "resolve_scenarios", lambda _args: [])
    monkeypatch.setattr(resume_mode._commands, "pack_attestations", lambda _args: None)
    monkeypatch.setattr(resume_mode, "prior_results_for_resume", lambda *_a, **_kw: [])

    def _capture_resume(*_a: Any, **kw: Any) -> list[str]:
        resume_captured.update(
            {k: kw[k] for k in ("extra_headers", "session_header", "reviewer", "perf_sweep")}
        )
        return []

    def _capture_runner(*_a: Any, **kw: Any) -> None:
        runner_captured.update(
            {k: kw[k] for k in ("extra_headers", "session_header", "reviewer", "perf_sweep")}
        )

    monkeypatch.setattr(resume_mode, "_resume_config_mismatches", _capture_resume)
    monkeypatch.setattr(scored_runners, "_resolve_diff_target", lambda _args: None)
    monkeypatch.setattr(scored_runners, "_run_plain", _capture_runner)

    resume_mode._plan_resume(target, None)
    target.resume_plan = ResumePlan()
    scored_runners._run_scored_mode(target, [], None)

    assert resume_captured == expected_resolved
    assert runner_captured == expected_resolved
    for key in ("extra_headers", "session_header", "reviewer", "perf_sweep"):
        if expected_resolved[key] is _UNSET:
            assert resume_captured[key] is _UNSET
            assert runner_captured[key] is _UNSET
