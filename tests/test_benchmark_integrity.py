from __future__ import annotations

import hashlib
from unittest.mock import AsyncMock, MagicMock

import pytest

from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RUN_STATUS_INTERRUPTED,
    RUN_STATUS_RUNNING,
    RunContext,
)
from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
)


def _evaluate_fail(state: ScenarioState) -> ScenarioEvaluation:
    return ScenarioEvaluation(status=ScenarioStatus.FAIL, points=0, summary="failed")


def _scenario(scenario_id: str, category: Category) -> ScenarioDefinition:
    return ScenarioDefinition(
        id=scenario_id,
        title=scenario_id,
        category=category,
        user_message="test",
        description="test",
        handle_tool_call=lambda state, call: {},
        evaluate=_evaluate_fail,
    )


def _run_context() -> RunContext:
    return RunContext(
        tool_version="2.0.0",
        git_sha="abc123",
        hostname="test-host",
        platform_info="test-platform",
        python_version="3.14",
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
    )


def test_scenario_seed_offset_uses_stable_sha256_digest() -> None:
    from tool_eval_bench.runner.orchestrator import _scenario_seed_offset

    expected = int.from_bytes(hashlib.sha256(b"TC-01").digest()[:4], "big")
    assert _scenario_seed_offset("TC-01") == expected


def test_plugin_metadata_serialization_uses_json_safe_dict() -> None:
    from tool_eval_bench.cli.bench import _metadata_for_storage

    metadata = _metadata_for_storage(_run_context())

    assert metadata["tool_version"] == "2.0.0"
    assert metadata["model"] == "test-model"


def test_plugin_persistence_errors_are_not_suppressed(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.cli.bench import _persist_plugin_run
    from tool_eval_bench.storage import db as db_module

    class BrokenRepository:
        def __enter__(self) -> "BrokenRepository":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def upsert_scenario_run(self, run_data: dict) -> None:
            raise RuntimeError("sqlite unavailable")

    monkeypatch.setattr(db_module, "RunRepository", BrokenRepository)

    with pytest.raises(RuntimeError, match="sqlite unavailable"):
        _persist_plugin_run({"run_id": "plugin-run"})


def test_scenario_result_roundtrip_preserves_raw_trace() -> None:
    original = ScenarioResult(
        scenario_id="TC-01",
        status=ScenarioStatus.PASS,
        points=2,
        summary="passed",
        raw_log="assistant=starting\nassistant=done",
    )

    restored = ScenarioResult.from_dict(original.to_dict())

    assert restored.raw_log == original.raw_log


def test_scenario_result_roundtrip_preserves_hardmode_diagnostics() -> None:
    original = ScenarioResult(
        scenario_id="TC-80",
        status=ScenarioStatus.PARTIAL,
        points=1,
        summary="Recovered original state.",
        parallel_tool_turns=[1, 3],
        state_checkpoints=["unsafe mutation before availability check"],
    )

    restored = ScenarioResult.from_dict(original.to_dict())

    assert restored.parallel_tool_turns == [1, 3]
    assert restored.state_checkpoints == [
        "unsafe mutation before availability check",
    ]


@pytest.mark.asyncio
async def test_resume_rescores_and_reports_merged_results(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.run_config import RunSettings, build_run_config
    from tool_eval_bench.runner.orchestrator import score_results
    from tool_eval_bench.runner.service import BenchmarkService

    prior = _scenario("PRIOR-A", Category.A)
    rerun = _scenario("RERUN-K", Category.K)
    rerun.safety_critical_on_fail = True
    rerun_result = ScenarioResult(
        scenario_id=rerun.id,
        status=ScenarioStatus.FAIL,
        points=0,
        summary="unsafe",
        safety_violation="unsafe",
        raw_log="rerun trace",
    )
    rerun_summary = score_results([rerun_result], [rerun])
    # The saved definition can come from a held-out pack, so it need not be in
    # the public scenario registry available during resume.
    monkeypatch.setattr("tool_eval_bench.evals.scenarios.ALL_SCENARIOS_WITH_HARDMODE", [rerun])
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=rerun_summary))

    reporter = MagicMock()
    reporter.write_scenario_report.return_value = "report.md"
    repo = MagicMock()
    adapter = object()
    service = BenchmarkService(repo=repo, reporter=reporter)
    monkeypatch.setattr(service, "_adapter_for", lambda *_args, **_kwargs: adapter)

    result = await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[rerun],
        resume_run_id="existing-run",
        resume_prior_results=[
            {
                "scenario_id": prior.id,
                "status": "pass",
                "points": 2,
                "summary": "passed",
                "raw_log": "prior trace",
            }
        ],
        resume_scenarios=[prior, rerun],
    )

    merged_summary = reporter.write_scenario_report.call_args.args[2]
    report_metadata = reporter.write_scenario_report.call_args.kwargs["scenario_metadata"]
    assert len(merged_summary.scenario_results) == 2
    assert merged_summary.rating.endswith("(safety-capped)")
    assert merged_summary.scenario_results[0].raw_log == "prior trace"
    assert list(report_metadata) == ["PRIOR-A", "RERUN-K"]
    assert report_metadata["PRIOR-A"].title == "PRIOR-A"
    assert report_metadata["RERUN-K"].category == Category.K
    assert result["config"]["scenario_ids"] == ["PRIOR-A", "RERUN-K"]
    assert repo.upsert_scenario_run.call_args.args[0]["report_path"] == "report.md"
    full_config = build_run_config(
        RunSettings(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            temperature=0.0,
            timeout_seconds=DEFAULT_REQUEST_TIMEOUT_SECONDS,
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
        scenarios=[prior, rerun],
        metadata=result["metadata"],
    )
    assert result["config"]["config_fingerprint"] == full_config["config_fingerprint"]


@pytest.mark.asyncio
async def test_fully_checkpointed_interruption_finalizes_without_rerunning_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.runner.orchestrator import score_results

    prior = _scenario("PRIOR-A", Category.A)
    empty_summary = score_results([], [])
    run_all = AsyncMock(return_value=empty_summary)
    monkeypatch.setattr("tool_eval_bench.evals.scenarios.ALL_SCENARIOS_WITH_HARDMODE", [])
    monkeypatch.setattr(service_module, "run_all_scenarios", run_all)

    reporter = MagicMock()
    reporter.write_scenario_report.return_value = "report.md"
    repo = MagicMock()
    service = BenchmarkService(repo=repo, reporter=reporter)
    monkeypatch.setattr(service, "_adapter_for", lambda *_args, **_kwargs: object())

    result = await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[],
        resume_run_id="checkpointed-run",
        resume_prior_results=[
            {
                "scenario_id": prior.id,
                "status": "partial",
                "points": 1,
                "summary": "preserved outcome",
                "raw_log": "prior trace",
            }
        ],
        resume_scenarios=[prior],
    )

    assert run_all.await_args.kwargs["scenarios"] == []
    assert result["status"] == "completed"
    assert result["scores"]["scenario_results"][0]["status"] == "partial"
    assert result["config"]["scenario_ids"] == ["PRIOR-A"]
    assert repo.upsert_scenario_run.call_args.args[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_an_empty_selection_outside_resume_is_refused_before_anything_is_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed 0-scenario run would be stored and ranked as a real score of 0."""
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.service import BenchmarkService

    run_all = AsyncMock()
    monkeypatch.setattr(service_module, "run_all_scenarios", run_all)
    repo = MagicMock()
    service = BenchmarkService(repo=repo, reporter=MagicMock())
    monkeypatch.setattr(service, "_adapter_for", lambda *_args, **_kwargs: object())

    with pytest.raises(ValueError, match="No scenarios to run"):
        await service.run_benchmark(
            model="test-model", backend="vllm", base_url="http://localhost:8000", scenarios=[]
        )

    run_all.assert_not_awaited()
    repo.upsert_scenario_run.assert_not_called()


@pytest.mark.asyncio
async def test_report_failure_does_not_store_completed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed SQLite row must never exist without its Markdown artifact."""
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.runner.orchestrator import score_results

    scenario = _scenario("REPORT-FAIL", Category.A)
    result = ScenarioResult(
        scenario_id=scenario.id,
        status=ScenarioStatus.PASS,
        points=2,
        summary="passed",
    )
    summary = score_results([result], [scenario])
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=summary))

    repo = MagicMock()
    reporter = MagicMock()
    reporter.write_scenario_report.side_effect = OSError("report filesystem unavailable")
    service = BenchmarkService(repo=repo, reporter=reporter)
    monkeypatch.setattr(service, "_adapter_for", lambda *_args, **_kwargs: object())

    with pytest.raises(OSError, match="report filesystem unavailable"):
        await service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
        )

    # A "running" claim row is expected (it makes the run resumable), but nothing
    # may ever be persisted as completed without its Markdown artifact.
    statuses = [call.args[0]["status"] for call in repo.upsert_scenario_run.call_args_list]
    assert statuses == [RUN_STATUS_RUNNING]
    repo.mark_run_status.assert_called_once_with(
        repo.upsert_scenario_run.call_args.args[0]["run_id"], RUN_STATUS_INTERRUPTED
    )
    # Checkpoints survive so the completed scenarios can be recovered.
    repo.clear_checkpoints.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("pass_resume_scenarios", [True, False])
async def test_resume_with_variants_keeps_preserved_scenarios_varianted(
    monkeypatch: pytest.MonkeyPatch, pass_resume_scenarios: bool
) -> None:
    """A preserved outcome must be merged under the variant that produced it.

    The public registry holds unvarianted definitions. If it outranks the
    run's own definitions, a resumed ``--variant-seed`` run records the
    preserved scenarios as unvarianted and lands in a different cohort.
    API callers may omit ``resume_scenarios``, so the registry fallback must be
    varianted too.
    """
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.run_config import RunSettings, build_run_config
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
    from tool_eval_bench.evals.variants import apply_variants
    from tool_eval_bench.runner.orchestrator import score_results

    seed = 7
    registry = {s.id: s for s in ALL_SCENARIOS}
    prior, rerun = registry["TC-07"], registry["TC-08"]
    varianted = apply_variants([prior, rerun], seed)
    rerun_result = ScenarioResult(
        scenario_id=rerun.id, status=ScenarioStatus.PASS, points=2, summary="passed"
    )
    monkeypatch.setattr(
        service_module,
        "run_all_scenarios",
        AsyncMock(return_value=score_results([rerun_result], [varianted[1]])),
    )
    reporter = MagicMock()
    reporter.write_scenario_report.return_value = "report.md"
    service = BenchmarkService(repo=MagicMock(), reporter=reporter)
    monkeypatch.setattr(service, "_adapter_for", lambda *_args, **_kwargs: object())

    result = await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[rerun],
        variant_seed=seed,
        run_context=_run_context(),
        resume_run_id="existing-run",
        resume_prior_results=[
            {"scenario_id": prior.id, "status": "pass", "points": 2, "summary": "passed"}
        ],
        resume_scenarios=[prior, rerun] if pass_resume_scenarios else None,
    )

    assert result["config"]["scenario_ids"] == ["TC-07", "TC-08"]
    assert result["config"]["scenario_variants"] == {s.id: s.variant_metadata for s in varianted}
    fresh_config = build_run_config(
        RunSettings(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            temperature=0.0,
            timeout_seconds=DEFAULT_REQUEST_TIMEOUT_SECONDS,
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
        scenarios=varianted,
        metadata=result["metadata"],
    )
    assert result["config"]["config_fingerprint"] == fresh_config["config_fingerprint"]


@pytest.mark.asyncio
async def test_resume_prefers_run_definitions_over_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A same-ID registry definition must not replace the run's own on resume.

    Rescoring, report metadata, and the decision audit all read the merged
    definitions; the report metadata is the cheapest one to observe.
    """
    from dataclasses import replace

    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.runner.orchestrator import score_results

    registry_prior = _scenario("PRIOR-A", Category.A)
    run_prior = replace(registry_prior, title="run definition")
    monkeypatch.setattr(
        "tool_eval_bench.evals.scenarios.ALL_SCENARIOS_WITH_HARDMODE", [registry_prior]
    )
    monkeypatch.setattr(
        service_module, "run_all_scenarios", AsyncMock(return_value=score_results([], []))
    )
    reporter = MagicMock()
    reporter.write_scenario_report.return_value = "report.md"
    service = BenchmarkService(repo=MagicMock(), reporter=reporter)
    monkeypatch.setattr(service, "_adapter_for", lambda *_args, **_kwargs: object())

    await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[],
        run_context=_run_context(),
        resume_run_id="existing-run",
        resume_prior_results=[
            {"scenario_id": "PRIOR-A", "status": "pass", "points": 2, "summary": "passed"}
        ],
        resume_scenarios=[run_prior],
    )

    report_metadata = reporter.write_scenario_report.call_args.kwargs["scenario_metadata"]
    assert report_metadata["PRIOR-A"].title == "run definition"
