"""Behavioral tests for BenchmarkService locale filtering, cleanup, and DB resilience."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.storage.db import RunRepository


def _dummy_scenario(scenario_id: str = "CUSTOM-01") -> ScenarioDefinition:
    return ScenarioDefinition(
        id=scenario_id,
        title="Dummy Scenario",
        category=Category.A,
        user_message="Say hello.",
        description="Respond politely.",
        handle_tool_call=lambda _state, _call: {"ok": True},
        evaluate=lambda _state: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok"),
    )


class _TrackingAdapter:
    def __init__(self, *, response: str = "Hello!", fail_with: Exception | None = None) -> None:
        self._response = response
        self._fail_with = fail_with
        self.closed = False

    async def chat_completion(self, **_kwargs: Any) -> ChatCompletionResult:
        if self._fail_with is not None:
            raise self._fail_with
        return ChatCompletionResult(content=self._response, finish_reason="stop")

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_run_benchmark_raises_when_locale_filters_all_selected_scenarios_to_empty() -> None:
    service = BenchmarkService(repo=None, reporter=None)
    unlocalized = _dummy_scenario("CUSTOM-UNLOCALIZED")

    with pytest.raises(ValueError, match="None of the selected scenarios support --locale de"):
        await service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[unlocalized],
            locale="de",
            probe_engine=False,
        )


@pytest.mark.asyncio
async def test_run_benchmark_resolves_scenario_ids_and_rejects_unknown_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _TrackingAdapter()
    service = BenchmarkService(repo=None, reporter=None)
    monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: adapter)

    with pytest.raises(ValueError, match="Unknown scenario IDs: NOPE-99"):
        await service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenario_ids=["TC-01", "NOPE-99"],
            probe_engine=False,
        )

    result = await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenario_ids=["TC-01"],
        probe_engine=False,
    )
    assert [r["scenario_id"] for r in result["scores"]["scenario_results"]] == ["TC-01"]
    assert adapter.closed is True


@pytest.mark.asyncio
async def test_run_benchmark_closes_reviewer_adapter_on_success_failure_and_claim_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    scenario = _dummy_scenario("CUSTOM-REV")
    reviewer_settings = ReviewerSettings(model="critic", base_url="http://critic.local:8001")

    # 1. Normal completion closes both main and reviewer adapters in finally.
    main_ok = _TrackingAdapter(response="Done.")
    reviewer_ok = _TrackingAdapter(response='{"verdict": "approve", "feedback": ""}')
    service_ok = BenchmarkService(repo=None, reporter=None)
    monkeypatch.setattr(service_ok, "_adapter_for", lambda *_a, **_k: main_ok)
    monkeypatch.setattr(
        "tool_eval_bench.application.service.build_adapter",
        lambda *_a, **_k: reviewer_ok,
    )

    result = await service_ok.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[scenario],
        reviewer=reviewer_settings,
        probe_engine=False,
    )
    assert result["status"] == "completed"
    assert main_ok.closed is True
    assert reviewer_ok.closed is True

    # 2. Failure during run_all_scenarios still closes reviewer adapter in finally.
    main_err = _TrackingAdapter(response="Done.")
    reviewer_err = _TrackingAdapter(response='{"verdict": "approve", "feedback": ""}')
    service_err = BenchmarkService(repo=None, reporter=None)
    monkeypatch.setattr(service_err, "_adapter_for", lambda *_a, **_k: main_err)
    monkeypatch.setattr(
        "tool_eval_bench.application.service.build_adapter",
        lambda *_a, **_k: reviewer_err,
    )

    async def _explode(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("orchestrator crashed")

    monkeypatch.setattr("tool_eval_bench.application.service.run_all_scenarios", _explode)
    with pytest.raises(RuntimeError, match="orchestrator crashed"):
        await service_err.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            reviewer=reviewer_settings,
            probe_engine=False,
        )
    assert main_err.closed is True
    assert reviewer_err.closed is True

    # 3. Failure in _claim_run (resuming an already-completed run) closes reviewer adapter too.
    db_path = str(tmp_path / "bench.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": "already-done-run",
                "status": "completed",
                "config": {"model": "test-model"},
                "scores": {},
                "metadata": {},
            }
        )
        main_claim = _TrackingAdapter(response="Done.")
        reviewer_claim = _TrackingAdapter(response='{"verdict": "approve", "feedback": ""}')
        service_claim = BenchmarkService(repo=repo, reporter=None)
        monkeypatch.setattr(service_claim, "_adapter_for", lambda *_a, **_k: main_claim)
        monkeypatch.setattr(
            "tool_eval_bench.application.service.build_adapter",
            lambda *_a, **_k: reviewer_claim,
        )
        with pytest.raises(ValueError, match="already completed"):
            await service_claim.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                reviewer=reviewer_settings,
                resume_run_id="already-done-run",
                probe_engine=False,
            )
    assert main_claim.closed is True
    assert reviewer_claim.closed is True


@pytest.mark.asyncio
async def test_run_benchmark_survives_db_errors_on_checkpoint_clear_and_interrupted_mark(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    scenario = _dummy_scenario("CUSTOM-DB")

    # 1. Checkpoint clear error after finalization must not fail a completed run.
    repo_clear_fail = MagicMock()
    repo_clear_fail.get.return_value = None
    repo_clear_fail.clear_checkpoints.side_effect = RuntimeError("sqlite busy on clear")

    async def _noop_checkpoint(*_a: Any, **_k: Any) -> None:
        return None

    repo_clear_fail.acheckpoint_scenario_result = _noop_checkpoint

    service_ok = BenchmarkService(repo=repo_clear_fail, reporter=None)
    monkeypatch.setattr(service_ok, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

    with caplog.at_level("WARNING", logger="tool_eval_bench.application.service"):
        completed = await service_ok.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            probe_engine=False,
        )

    assert completed["status"] == "completed"
    assert any("Failed to clear checkpoints" in rec.message for rec in caplog.records)

    # 2. DB error while marking a failed run interrupted must not mask the run failure.
    caplog.clear()
    repo_mark_fail = MagicMock()
    repo_mark_fail.get.return_value = None
    repo_mark_fail.mark_run_status.side_effect = RuntimeError("disk full")
    repo_mark_fail.acheckpoint_scenario_result = _noop_checkpoint

    service_fail = BenchmarkService(repo=repo_mark_fail, reporter=None)
    monkeypatch.setattr(service_fail, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

    async def _fail_run(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("primary run failure")

    monkeypatch.setattr("tool_eval_bench.application.service.run_all_scenarios", _fail_run)

    with caplog.at_level("WARNING", logger="tool_eval_bench.application.service"):
        with pytest.raises(RuntimeError, match="primary run failure"):
            await service_fail.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                probe_engine=False,
            )

    assert any("Could not mark run" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_run_benchmark_allow_running_claim_controls_running_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.runner.orchestrator import score_results

    scenario = _dummy_scenario("CUSTOM-RUN")
    result = ScenarioResult(
        scenario_id=scenario.id, status=ScenarioStatus.PASS, points=2, summary="ok"
    )
    summary = score_results([result], [scenario])
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=summary))

    with RunRepository(db_path=str(tmp_path / "running.sqlite")) as repo:
        repo.claim_run(
            {
                "run_id": "active-run",
                "config": {"model": "test-model"},
                "scores": {},
                "metadata": {},
            }
        )
        service = BenchmarkService(repo=repo, reporter=None)
        monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

        with pytest.raises(ValueError, match="already running"):
            await service.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                resume_run_id="active-run",
                probe_engine=False,
            )

        completed = await service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            resume_run_id="active-run",
            allow_running_claim=True,
            probe_engine=False,
        )
        assert completed["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_before_cancel", [True, False])
async def test_run_benchmark_late_cancel_around_finalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path, commit_before_cancel: bool
) -> None:
    import asyncio
    import threading

    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.runner.orchestrator import score_results

    scenario = _dummy_scenario("CUSTOM-FIN")
    result = ScenarioResult(
        scenario_id=scenario.id, status=ScenarioStatus.PASS, points=2, summary="ok"
    )
    summary = score_results([result], [scenario])
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=summary))

    entered = threading.Event()
    release = threading.Event()

    def gated_finalize(
        run_data: dict[str, Any], *, write_report: Any, persist: Any
    ) -> dict[str, Any]:
        entered.set()
        release.wait(timeout=2.0)
        if not commit_before_cancel:
            raise OSError("disk full during late cancel")
        if persist is not None:
            persist(run_data)
        return run_data

    monkeypatch.setattr(service_module, "finalize_completed_run", gated_finalize)

    with RunRepository(db_path=str(tmp_path / "late-cancel.sqlite")) as repo:
        service = BenchmarkService(repo=repo, reporter=None)
        monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

        task = asyncio.create_task(
            service.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                resume_run_id="late-cancel-run",
                probe_engine=False,
            )
        )
        await asyncio.to_thread(entered.wait, 2.0)
        task.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        stored = repo.get("late-cancel-run", include_traces=False)
        assert stored is not None
        expected_status = "completed" if commit_before_cancel else "interrupted"
        assert stored["status"] == expected_status


@pytest.mark.asyncio
async def test_run_benchmark_cancel_during_claim_marks_interrupted_and_closes_adapters(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import asyncio
    import threading

    scenario = _dummy_scenario("CUSTOM-CLAIM-CANCEL")
    adapter = _TrackingAdapter()
    entered = threading.Event()
    release = threading.Event()

    with RunRepository(db_path=str(tmp_path / "claim-cancel.sqlite")) as repo:
        orig_claim = repo.claim_run

        def slow_claim(run_data: dict[str, Any], *, allow_running: bool = False) -> None:
            orig_claim(run_data, allow_running=allow_running)
            entered.set()
            release.wait(timeout=2.0)

        monkeypatch.setattr(repo, "claim_run", slow_claim)
        service = BenchmarkService(repo=repo, reporter=None)
        monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: adapter)

        task = asyncio.create_task(
            service.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                resume_run_id="claim-cancel-run",
                probe_engine=False,
            )
        )
        await asyncio.to_thread(entered.wait, 2.0)
        task.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        stored = repo.get("claim-cancel-run", include_traces=False)
        assert stored is not None
        assert stored["status"] == "interrupted"
        assert adapter.closed is True


@pytest.mark.asyncio
async def test_run_benchmark_unguarded_post_claim_errors_mark_interrupted(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.runner.orchestrator import score_results

    scenario = _dummy_scenario("TC-01")
    result = ScenarioResult(scenario_id="TC-01", status=ScenarioStatus.PASS, points=2, summary="ok")
    summary = score_results([result], [scenario])
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=summary))

    with RunRepository(db_path=str(tmp_path / "post-claim.sqlite")) as repo:
        service = BenchmarkService(repo=repo, reporter=None)
        monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

        # Failure in build_decision_adapter (after scenarios, before audit loop try).
        monkeypatch.setattr(
            service_module,
            "selected_audit",
            lambda _sc, _set: object(),
        )
        monkeypatch.setattr(
            service_module,
            "build_decision_adapter",
            MagicMock(side_effect=RuntimeError("judge builder exploded")),
        )
        with pytest.raises(RuntimeError, match="judge builder exploded"):
            await service.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                decision_judge_base_url="http://judge.local:8002",
                decision_judge_model="judge-model",
                resume_run_id="post-claim-judge-fail",
                probe_engine=False,
            )
        stored = repo.get("post-claim-judge-fail", include_traces=False)
        assert stored is not None and stored["status"] == "interrupted"

        # Failure during summary/report preparation before finalization.
        monkeypatch.setattr(
            summary,
            "to_dict",
            MagicMock(side_effect=RuntimeError("summary prep exploded")),
        )
        with pytest.raises(RuntimeError, match="summary prep exploded"):
            await service.run_benchmark(
                model="test-model",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[scenario],
                resume_run_id="post-claim-prep-fail",
                probe_engine=False,
            )
        stored_prep = repo.get("post-claim-prep-fail", include_traces=False)
        assert stored_prep is not None and stored_prep["status"] == "interrupted"


@pytest.mark.asyncio
async def test_run_benchmark_resolves_hardmode_scenario_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
    from tool_eval_bench.runner.orchestrator import score_results

    tc70 = next(s for s in ALL_SCENARIOS_WITH_HARDMODE if s.id == "TC-70")
    run_mock = AsyncMock(
        return_value=score_results(
            [
                ScenarioResult(
                    scenario_id="TC-70", status=ScenarioStatus.PASS, points=2, summary="ok"
                )
            ],
            [tc70],
        )
    )
    monkeypatch.setattr(service_module, "run_all_scenarios", run_mock)
    service = BenchmarkService(repo=None, reporter=None)
    monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

    run_data = await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenario_ids=["TC-70"],
        probe_engine=False,
    )
    assert run_mock.call_args.kwargs["scenarios"] == [tc70]
    assert run_data["config"]["scenario_ids"] == ["TC-70"]


@pytest.mark.asyncio
async def test_failed_claim_on_resume_skips_checkpoints_and_never_marks_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.service import RunPhase
    from tool_eval_bench.runner.orchestrator import score_results

    scenario = _dummy_scenario("CUSTOM-UNCLAIMED")
    result = ScenarioResult(
        scenario_id=scenario.id, status=ScenarioStatus.PASS, points=2, summary="ok"
    )
    summary = score_results([result], [scenario])

    repo = MagicMock()
    repo.claim_run.side_effect = RuntimeError("sqlite busy")
    repo.get.return_value = None
    repo.acheckpoint_scenario_result = AsyncMock()

    async def fail_after_callback(_adapter: Any, **kwargs: Any) -> Any:
        await kwargs["on_scenario_result"](scenario, result, 1, 1)
        raise RuntimeError("orchestrator failed")

    monkeypatch.setattr(service_module, "run_all_scenarios", fail_after_callback)
    service = BenchmarkService(repo=repo, reporter=None)
    monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

    with pytest.raises(RuntimeError, match="orchestrator failed"):
        await service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            resume_run_id="other-process-run",
            probe_engine=False,
        )

    assert RunPhase.UNTRACKED.value == "untracked"
    repo.acheckpoint_scenario_result.assert_not_awaited()
    repo.mark_run_status.assert_not_called()

    # Completed untracked run succeeds when no conflicting row exists.
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=summary))
    completed = await service.run_benchmark(
        model="test-model",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[scenario],
        resume_run_id="free-run",
        probe_engine=False,
    )
    assert completed["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_status", ["running", "completed"])
async def test_untracked_run_refuses_to_overwrite_existing_active_or_completed_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path, existing_status: str
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.runner.orchestrator import score_results

    scenario = _dummy_scenario("CUSTOM-GUARD")
    result = ScenarioResult(
        scenario_id=scenario.id, status=ScenarioStatus.PASS, points=2, summary="ok"
    )
    summary = score_results([result], [scenario])
    monkeypatch.setattr(service_module, "run_all_scenarios", AsyncMock(return_value=summary))

    report_path = tmp_path / "untracked.md"
    reporter = MagicMock()

    def _write_report(*_a: Any, **_k: Any) -> Any:
        report_path.write_text("# report\n", encoding="utf-8")
        return report_path

    reporter.write_scenario_report.side_effect = _write_report

    repo = MagicMock()
    repo.claim_run.side_effect = RuntimeError("transient lock")
    repo.get.return_value = {"run_id": "guarded-run", "status": existing_status}
    service = BenchmarkService(repo=repo, reporter=reporter)
    monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

    with pytest.raises(ValueError, match="already running|already completed"):
        await service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            resume_run_id="guarded-run",
            probe_engine=False,
        )

    assert not report_path.exists()
    repo.upsert_scenario_run.assert_not_called()
    repo.mark_run_status.assert_not_called()


@pytest.mark.asyncio
async def test_claim_cancel_marks_interrupted_off_event_loop_and_skips_failed_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading

    scenario = _dummy_scenario("CUSTOM-THREAD")
    loop_thread_id = threading.get_ident()
    mark_thread_ids: list[int] = []
    entered = threading.Event()
    release = threading.Event()

    repo = MagicMock()

    def slow_claim(_payload: dict[str, Any], *, allow_running: bool = False) -> None:
        entered.set()
        release.wait(timeout=2.0)

    def record_mark(_run_id: str, _status: str) -> bool:
        mark_thread_ids.append(threading.get_ident())
        return True

    repo.claim_run.side_effect = slow_claim
    repo.mark_run_status.side_effect = record_mark
    service = BenchmarkService(repo=repo, reporter=None)
    monkeypatch.setattr(service, "_adapter_for", lambda *_a, **_k: _TrackingAdapter())

    task = asyncio.create_task(
        service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            resume_run_id="shield-cancel-run",
            probe_engine=False,
        )
    )
    await asyncio.to_thread(entered.wait, 2.0)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(mark_thread_ids) == 1
    assert mark_thread_ids[0] != loop_thread_id

    # If claim failed during cancellation, do not mark the unowned row interrupted.
    entered.clear()
    release.clear()
    mark_thread_ids.clear()

    def failing_claim(_payload: dict[str, Any], *, allow_running: bool = False) -> None:
        entered.set()
        release.wait(timeout=2.0)
        raise RuntimeError("lock timeout")

    repo.claim_run.side_effect = failing_claim
    task_fail = asyncio.create_task(
        service.run_benchmark(
            model="test-model",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[scenario],
            resume_run_id="unowned-cancel-run",
            probe_engine=False,
        )
    )
    await asyncio.to_thread(entered.wait, 2.0)
    task_fail.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task_fail

    assert mark_thread_ids == []


def test_claim_run_fallback_repository_enforces_completed_and_running_guards() -> None:
    class _FallbackRepo:
        def __init__(self, existing: dict[str, Any] | None) -> None:
            self._existing = existing
            self.upserted: list[dict[str, Any]] = []

        def get(self, _run_id: str, *, include_traces: bool = True) -> dict[str, Any] | None:
            return self._existing

        def upsert_scenario_run(self, payload: dict[str, Any]) -> None:
            self.upserted.append(payload)

    with pytest.raises(ValueError, match="already completed"):
        BenchmarkService(repo=_FallbackRepo({"status": "completed"}), reporter=None)._claim_run(  # type: ignore[arg-type]
            "r1", "m", {}, {}
        )
    with pytest.raises(ValueError, match="already running"):
        BenchmarkService(repo=_FallbackRepo({"status": "running"}), reporter=None)._claim_run(  # type: ignore[arg-type]
            "r1", "m", {}, {}
        )
    ok_repo = _FallbackRepo({"status": "running"})
    BenchmarkService(repo=ok_repo, reporter=None)._claim_run(  # type: ignore[arg-type]
        "r1", "m", {}, {}, allow_running=True
    )
    assert len(ok_repo.upserted) == 1


def test_pending_artifacts_and_finalize_completed_run_transaction_semantics(tmp_path) -> None:
    from tool_eval_bench.application.finalization import PendingArtifacts, finalize_completed_run

    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    a.write_text("a", encoding="utf-8")
    b.write_text("b", encoding="utf-8")

    # Rollback unlinks registered files (deduplicated) when uncommitted.
    with pytest.raises(RuntimeError, match="boom"):
        with PendingArtifacts() as pending:
            pending.register(a)
            pending.register(a)
            pending.register(b)
            assert pending.paths == (a, b)
            raise RuntimeError("boom")
    assert not a.exists() and not b.exists()

    # After commit(), rollback and context-manager exit keep every artifact intact.
    c = tmp_path / "c.md"
    c.write_text("c", encoding="utf-8")
    with pytest.raises(RuntimeError, match="post-commit"):
        with PendingArtifacts() as committed:
            committed.register(c)
            committed.commit()
            assert committed.committed is True
            committed.rollback()
            raise RuntimeError("post-commit")
    assert c.exists()

    # Prior report_path is untouched when persist() raises, and updated only after commit.
    new_report = tmp_path / "new.md"
    run_data = {"run_id": "r-fin", "status": "completed", "report_path": "prior.md"}

    def _write() -> Any:
        new_report.write_text("new", encoding="utf-8")
        return new_report

    def _fail_persist(payload: dict[str, Any]) -> None:
        assert payload["report_path"] == str(new_report)
        assert run_data["report_path"] == "prior.md"
        raise RuntimeError("persist failed")

    with pytest.raises(RuntimeError, match="persist failed"):
        finalize_completed_run(run_data, write_report=_write, persist=_fail_persist)
    assert run_data["report_path"] == "prior.md"
    assert not new_report.exists()

    finalize_completed_run(run_data, write_report=_write, persist=None)
    assert run_data["report_path"] == str(new_report)
    assert new_report.exists()
