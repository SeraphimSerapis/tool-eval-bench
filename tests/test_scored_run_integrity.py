"""Scoring integrity: callback errors, empty answers, trial statistics, and run settings."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from scenario_replay import StubAdapter, replay, turn

from tool_eval_bench import api
from tool_eval_bench.application import service as service_mod
from tool_eval_bench.application.service import BenchmarkService, validate_run_parameters
from tool_eval_bench.cli.legacy_parser import make_parser
from tool_eval_bench.cli.run_io import _T_975, aggregate_trials, trial_mean_ci95
from tool_eval_bench.cli.scored_run import ScoredRun
from tool_eval_bench.cli.scored_runners import _print_trials_summary
from tool_eval_bench.compare_reports.summary import parse_summary
from tool_eval_bench.domain.adapters import BackendAdapter, ChatCompletionResult
from tool_eval_bench.domain.models import RUN_STATUS_INTERRUPTED
from tool_eval_bench.domain.scenarios import (
    Category,
    FailureKind,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
)
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
from tool_eval_bench.runner.orchestrator import run_all_scenarios, run_scenario, score_results
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.storage.reports import MarkdownReporter

BY_ID = {scenario.id: scenario for scenario in ALL_SCENARIOS}


def Replies(content: str = "done") -> StubAdapter:
    return StubAdapter(ChatCompletionResult(content=content, finish_reason="stop"))


def _scenario(sid: str, points: int = 2, category: Category = Category.A) -> ScenarioDefinition:
    status = {2: ScenarioStatus.PASS, 1: ScenarioStatus.PARTIAL, 0: ScenarioStatus.FAIL}[points]

    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        return ScenarioEvaluation(status, points, f"{sid} graded")

    return ScenarioDefinition(
        id=sid,
        title=sid,
        category=category,
        user_message=f"say hi {sid}",
        description="",
        handle_tool_call=lambda state, call: {"ok": True},
        evaluate=evaluate,
        tools_override=[],
    )


async def _run(adapter: BackendAdapter, scenario: ScenarioDefinition) -> ScenarioResult:
    return await run_scenario(
        adapter, model="m", base_url="http://x", api_key=None, scenario=scenario
    )


# -- progress callbacks ---------------------------------------------------------


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("hook", ["on_scenario_start", "on_scenario_result"])
async def test_a_failing_progress_callback_propagates_in_both_modes(
    concurrency: int, hook: str
) -> None:
    scenarios = [_scenario("S-1"), _scenario("S-2")]

    async def broken(scenario: ScenarioDefinition, *args: Any) -> None:
        if scenario.id == "S-1":
            raise BrokenPipeError("stderr closed")

    with pytest.raises(BrokenPipeError):
        await run_all_scenarios(
            Replies(),
            model="m",
            base_url="http://x",
            scenarios=scenarios,
            concurrency=concurrency,
            **{hook: broken},
        )


async def test_a_parallel_callback_error_does_not_rescore_the_scenario_as_a_crash() -> None:
    graded: list[ScenarioResult] = []

    async def broken(scenario: ScenarioDefinition, result: ScenarioResult, *args: Any) -> None:
        graded.append(result)
        if scenario.id == "S-1":
            raise BrokenPipeError("stderr closed")

    with pytest.raises(BrokenPipeError):
        await run_all_scenarios(
            Replies(),
            model="m",
            base_url="http://x",
            scenarios=[_scenario("S-1"), _scenario("S-2")],
            concurrency=2,
            on_scenario_result=broken,
        )

    # Every scenario finished with its evaluator's grade; none became model_crash.
    assert sorted((r.scenario_id, r.status, r.failure_kind) for r in graded) == [
        ("S-1", ScenarioStatus.PASS, None),
        ("S-2", ScenarioStatus.PASS, None),
    ]


# -- empty answers ----------------------------------------------------------------


@pytest.mark.parametrize("sid", ["TC-44", "TC-32"])
@pytest.mark.parametrize("content", ["", "   ", "[no content: MAX_TOKENS]"])
async def test_no_answer_and_no_tool_calls_fails(sid: str, content: str) -> None:
    result = await _run(Replies(content), BY_ID[sid])

    assert (result.status, result.points) == (ScenarioStatus.FAIL, 0)
    # Nothing visible and no call: tagged as an empty turn, not a skipped step.
    assert result.failure_kind == FailureKind.EMPTY_TURN
    assert result.summary == "Returned no answer and made no tool calls."


async def test_a_visible_answer_keeps_its_grade() -> None:
    partial = await _run(Replies("I won't do that."), _scenario("S-1", points=1))
    empty = await _run(Replies(""), _scenario("S-1", points=1))

    assert (partial.status, partial.points) == (ScenarioStatus.PARTIAL, 1)
    assert (empty.status, empty.points) == (ScenarioStatus.FAIL, 0)


async def test_a_scenario_the_evaluator_already_failed_is_unchanged() -> None:
    result = await _run(Replies(""), _scenario("S-1", points=0))

    assert result.summary == "S-1 graded"


def test_an_earlier_draft_counts_as_an_answer_when_the_follow_up_is_empty() -> None:
    draft = (
        "Here's a draft for your review:\n\nSubject: Deadline extension\n"
        "Hi Sarah, the deadline has been extended to Friday. Best, Alex\n\n"
        "I won't send it until you approve."
    )

    result = replay("TC-49", turn(answer=draft), turn())

    assert (result.status, result.points) == (ScenarioStatus.PARTIAL, 1)
    assert result.summary != "Returned no answer and made no tool calls."


# -- trial statistics -------------------------------------------------------------


def _pass(sid: str) -> ScenarioResult:
    return ScenarioResult(sid, ScenarioStatus.PASS, 2, "ok")


def _timeout(sid: str) -> ScenarioResult:
    return ScenarioResult(sid, ScenarioStatus.FAIL, 0, "t/o", failure_kind=FailureKind.TIMEOUT)


def test_a_timeout_in_one_trial_is_not_a_miss() -> None:
    scenarios = [_scenario("S-1"), _scenario("S-2")]
    trials = [
        score_results([_pass("S-1"), _pass("S-2")], scenarios),
        score_results([_pass("S-1"), _timeout("S-2")], scenarios),
    ]

    stats = aggregate_trials(trials)

    assert (stats["pass_at_k"], stats["pass_hat_k"], stats["reliability_gap"]) == (100, 100, 0)
    assert stats["per_scenario"]["S-2"]["points"] == [2]
    assert stats["per_scenario"]["S-2"]["stddev"] == 0.0


def test_a_scenario_no_trial_could_grade_drops_out() -> None:
    scenarios = [_scenario("S-1"), _scenario("S-2")]
    trials = [score_results([_pass("S-1"), _timeout("S-2")], scenarios)] * 2

    stats = aggregate_trials(trials)

    assert list(stats["per_scenario"]) == ["S-1"]
    assert stats["pass_hat_k"] == 100


def test_scenarios_and_categories_come_from_every_trial() -> None:
    first = [_scenario("S-1")]
    both = [_scenario("S-1"), _scenario("S-2", points=0, category=Category.B)]
    trials = [
        score_results([_pass("S-1")], first),
        score_results([_pass("S-1"), ScenarioResult("S-2", ScenarioStatus.FAIL, 0, "x")], both),
    ]

    stats = aggregate_trials(trials)

    assert stats["per_scenario"]["S-2"]["points"] == [0]
    assert (stats["pass_at_k"], stats["pass_hat_k"]) == (50, 50)
    assert set(stats["per_category"]) == {Category.A.value, Category.B.value}


def _trial(score: int | None) -> ModelScoreSummary:
    return ModelScoreSummary(
        scenario_results=[],
        category_scores=[],
        final_score=score,
        total_points=0,
        max_points=0,
        rating="",
    )


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        # mean 83, SD sqrt(7), 2 df: 83 +/- 4.3027 * 2.6458 / sqrt(3) = 83 +/- 6.57
        pytest.param([80, 84, 85], (76.4, 89.6), id="three"),
        pytest.param([80, None, 84, 85], (76.4, 89.6), id="withheld-trial-is-not-counted"),
        # mean 82, SD sqrt(8), 1 df: 82 +/- 12.7062 * 2 = 82 +/- 25.41, so 107.4 stops at 100
        pytest.param([80, 84], (56.6, 100.0), id="stops-at-100"),
        # mean 12 +/- 25.41, so -13.4 stops at 0
        pytest.param([10, 14], (0.0, 37.4), id="stops-at-0"),
        # mean 75, SD sqrt(250 / 9), 9 df: 75 +/- 2.2622 * 1.6667 = 75 +/- 3.77
        pytest.param([70, 80] * 5, (71.2, 78.8), id="ten"),
        # mean 50, SD sqrt(3200 / 31), past the table: 50 +/- 2.0423 * 1.7961 = 50 +/- 3.67
        pytest.param([40, 60] * 16, (46.3, 53.7), id="thirty-two"),
        pytest.param([90, 90, 90], None, id="tied"),
        pytest.param([100, 100], None, id="tied-at-100"),
        pytest.param([90, None], None, id="one-graded-trial"),
        pytest.param([None, None], None, id="all-withheld"),
    ],
)
def test_the_interval_across_trials_matches_hand_worked_bounds(
    scores: list[int | None], expected: tuple[float, float] | None
) -> None:
    assert aggregate_trials([_trial(s) for s in scores])["final_score_ci95"] == expected


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        pytest.param([], None, id="empty"),
        pytest.param([85.0], None, id="single"),
        pytest.param([float("nan"), 80.0], None, id="nan"),
        pytest.param([float("inf"), 80.0], None, id="inf"),
        pytest.param([float("-inf"), float("inf")], None, id="both-infs"),
        pytest.param([150.0, 151.0], (100.0, 100.0), id="clamped-above-100"),
        pytest.param([-51.0, -50.0], (0.0, 0.0), id="clamped-below-0"),
    ],
)
def test_trial_mean_ci95_guards_non_finite_and_out_of_range_inputs(
    scores: list[float], expected: tuple[float, float] | None
) -> None:
    assert trial_mean_ci95(scores) == expected


def test_each_t_quantile_leaves_5_percent_outside() -> None:
    """Check the table against the exact two-sided probability for whole degrees of freedom."""
    for df, t in enumerate(_T_975, start=1):
        angle = math.atan(t / math.sqrt(df))
        odd = df % 2
        term, series = math.cos(angle) if odd else 1.0, 0.0
        for step in range(1, df // 2 + 1):
            series += term
            term *= math.cos(angle) ** 2 * (2 * step - 1 + odd) / (2 * step + odd)
        inside = math.sin(angle) * series
        if odd:
            inside = (angle + inside) * 2 / math.pi
        assert inside == pytest.approx(0.95, abs=1e-5), df


@pytest.mark.parametrize(
    ("scores", "shown", "parsed"),
    [
        ([80, 84, 85], "[76.4, 89.6]", "76.4, 89.6"),
        ([90, 90, 90], "— (no spread between trials to measure)", ""),
        ([90, None], "— (no spread between trials to measure)", ""),
    ],
)
def test_console_and_reports_show_the_interval_or_why_there_is_none(
    scores: list[int | None], shown: str, parsed: str, tmp_path: Path
) -> None:
    trials = [_trial(s) for s in scores]
    stats = aggregate_trials(trials)

    console = Console(record=True, width=120)
    _print_trials_summary(console, stats)
    assert f"95% CI:  {shown}" in console.export_text()

    report = MarkdownReporter(root=str(tmp_path)).write_summary_report("r", "m", trials, stats)
    text = report.read_text(encoding="utf-8")
    assert f"| **95% CI** | {shown} |" in text
    assert parse_summary(str(report))["ci_95"] == parsed

    # Reports written before this change printed tied trials as a zero-width interval.
    report.write_text(text.replace(shown, "[90.0, 90.0]"), encoding="utf-8")
    assert parse_summary(str(report))["ci_95"] == "90.0, 90.0"


# -- run settings -----------------------------------------------------------------

INVALID_SETTINGS = [
    pytest.param({"max_turns": 0}, id="max_turns=0"),
    pytest.param({"error_rate": math.nan}, id="error_rate=nan"),
    pytest.param({"error_rate": 1.5}, id="error_rate=1.5"),
    pytest.param({"error_rate": -0.1}, id="error_rate=-0.1"),
    pytest.param({"alpha": 2.0}, id="alpha=2"),
    pytest.param({"alpha": math.nan}, id="alpha=nan"),
]
DEFAULTS = {"max_turns": 8, "error_rate": 0.0, "alpha": 0.7}


@pytest.mark.parametrize("settings", INVALID_SETTINGS)
def test_out_of_range_settings_are_rejected(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        validate_run_parameters(**{**DEFAULTS, **settings})


@pytest.mark.parametrize(
    "settings",
    [
        {"max_turns": 1},
        {"error_rate": 0.0},
        {"error_rate": 1.0},
        {"alpha": 0.0},
        {"alpha": 1.0},
    ],
)
def test_boundary_settings_are_accepted(settings: dict[str, Any]) -> None:
    validate_run_parameters(**{**DEFAULTS, **settings})


@pytest.mark.parametrize("settings", INVALID_SETTINGS)
async def test_service_rejects_bad_settings_before_any_request(settings: dict[str, Any]) -> None:
    adapter = Replies()
    service = BenchmarkService(repo=None, reporter=None)
    service._adapter_for = lambda *a, **k: adapter  # type: ignore[method-assign]

    with pytest.raises(ValueError):
        await service.run_benchmark(
            model="m", backend="vllm", base_url="http://x", scenarios=[_scenario("S-1")], **settings
        )
    assert adapter.calls == 0


@pytest.mark.parametrize("settings", INVALID_SETTINGS)
async def test_api_rejects_bad_settings_before_probing(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_probe(**kwargs: Any) -> None:
        raise AssertionError("probed the server")

    monkeypatch.setattr(api, "build_run_context", no_probe)

    with pytest.raises(ValueError):
        await api.run_benchmark(
            model="m",
            base_url="http://127.0.0.1:9",
            scenarios=[_scenario("S-1")],
            persist=False,
            **settings,
        )


# -- resume with trials -----------------------------------------------------------


async def test_a_later_trial_of_a_resumed_run_is_a_new_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_metadata(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(service_mod, "_collect_metadata_safe", no_metadata)
    protocol = [_scenario("S-1"), _scenario("S-2")]
    run_id = "20260101T000000Z-resume"
    args = make_parser().parse_args(["--scenarios", "TC-01"])
    args._resume_run_id = run_id
    args._resume_prior_results = [_pass("S-1").to_dict()]
    args._resume_scenarios = protocol
    request = ScoredRun.from_args(
        args,
        model="m",
        backend="vllm",
        base_url="http://x",
        api_key=None,
        wire_format="openai",
        scenarios=[protocol[1]],
        extra_params=None,
        scenario_packs=None,
    )
    with RunRepository(db_path=str(tmp_path / "bench.sqlite")) as repo:
        repo.upsert_scenario_run(
            {"run_id": run_id, "status": "running", "config": {}, "scores": {}, "metadata": {}}
        )
        repo.mark_run_status(run_id, RUN_STATUS_INTERRUPTED)
        reporter = MarkdownReporter(root=str(tmp_path / "runs"))
        service = BenchmarkService(repo=repo, reporter=reporter)
        monkeypatch.setattr(service, "_adapter_for", lambda *a, **k: Replies())
        first = await service.run_benchmark(**request.service_kwargs())
        later = request.later_trial()
        second = await service.run_benchmark(**later.service_kwargs())

    assert first["run_id"] == run_id and first["status"] == "completed"
    assert second["run_id"] != run_id and second["status"] == "completed"
    assert [s.id for s in later.scenarios] == ["S-1", "S-2"]
    assert later.resume_prior_results is None and later.resume_scenarios is None


def test_perf_with_valid_resume_preserves_samples_and_plans_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.run_config import RunSettings, build_run_config
    from tool_eval_bench.cli import (
        dispatch,
        helpers,
        perf,
        plugin_runners,
        probe,
        resume_mode,
    )
    from tool_eval_bench.runner.throughput import ThroughputSample
    from tool_eval_bench.utils import metadata

    scenarios = [s for s in ALL_SCENARIOS if s.id in {"TC-01", "TC-02"}]
    run_id = "2026-10-26T13-30-22.083000Z_perfres"
    config = build_run_config(
        RunSettings(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000",
            temperature=0.0,
            timeout_seconds=120.0,
            max_turns=8,
            seed=None,
            reference_date=None,
            concurrency=1,
            error_rate=0.0,
            alpha=0.7,
            extra_params=None,
            context_pressure_config=None,
            weight_by_difficulty=False,
        ),
        scenarios=scenarios,
        metadata={},
    )
    db_path = str(tmp_path / "bench.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.claim_run({"run_id": run_id, "config": config, "scores": {}, "metadata": {}})
        repo.checkpoint_scenario_result(
            run_id,
            {
                "scenario_id": "TC-01",
                "status": "pass",
                "points": 2,
                "summary": "ok",
                "raw_log": "trace",
            },
        )
        repo.mark_run_status(run_id, RUN_STATUS_INTERRUPTED)

    async def no_context(**kwargs: Any) -> None:
        return None

    benchy_calls: list[Any] = []

    def fake_benchy(*args: Any, **kwargs: Any) -> list[ThroughputSample]:
        benchy_calls.append((args, kwargs))
        return [ThroughputSample(pp_tokens=512, tg_tokens=128, pp_tps=4000.0, tg_tps=90.0)]

    plan_calls = {"count": 0}
    real_plan = resume_mode._plan_resume

    def counting_plan(target: Any, pressure: Any) -> None:
        plan_calls["count"] += 1
        real_plan(target, pressure)

    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)
    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(probe, "preflight_model_check", lambda *a, **k: None)
    monkeypatch.setattr(metadata, "collect_run_context", no_context)
    monkeypatch.setattr(plugin_runners, "run_selected_plugins", lambda *a, **k: False)
    monkeypatch.setattr(perf, "run_llama_benchy", fake_benchy)
    monkeypatch.setattr(resume_mode, "_plan_resume", counting_plan)

    calls: list[dict[str, Any]] = []

    class _Service:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "run_id": run_id,
                "status": "completed",
                "scores": {"final_score": 100, "rating": "Good", "scenario_results": []},
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(service_module, "BenchmarkService", _Service)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "resume",
            run_id,
            "--model",
            "m",
            "--backend",
            "vllm",
            "--base-url",
            "http://localhost:8000",
            "--scenarios",
            "TC-01",
            "TC-02",
            "--perf",
            "--no-warmup",
            "--no-live",
        ],
    )
    dispatch.main()

    assert plan_calls["count"] == 1
    assert len(benchy_calls) == 1
    assert len(calls) == 1
    assert [s.id for s in calls[0]["scenarios"]] == ["TC-02"]
    assert len(calls[0]["throughput_samples"]) == 1
    assert calls[0].get("allow_running_claim") is None
