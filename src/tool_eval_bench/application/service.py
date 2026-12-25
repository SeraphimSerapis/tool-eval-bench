"""Benchmark runner service — orchestrates scenario-based tool-call evaluation."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from enum import Enum
from typing import Any, cast

import httpx

from tool_eval_bench.adapters.factory import build_adapter, build_decision_adapter
from tool_eval_bench.adapters.openai_compat import RateLimitObserver
from tool_eval_bench.adapters.wire_format import resolve_wire_format
from tool_eval_bench.application.decision_audit import (
    DecisionJudgeSet,
    capture_decision_audit,
    decision_judge_config,
    run_decision_audit,
    run_post_run_audits,
    selected_audit,
    with_selected_checks,
)
from tool_eval_bench.application.finalization import (
    build_completed_run_data,
    build_scenario_report_writer,
    finalize_completed_run,
)
from tool_eval_bench.application.resume import merge_resumed_results
from tool_eval_bench.application.reviewer import (
    benchmark_credentials,
    check_reviewer,
    mask_credentials_in_adapter_logs,
    reject_held_out,
    resolve_reviewer,
    reviewer_config,
)
from tool_eval_bench.application.run_config import (
    RunSettings,
    build_run_config,
    parse_reference_date,
    validate_run_parameters,
)
from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RUN_STATUS_COMPLETED,
    RUN_STATUS_INTERRUPTED,
    RUN_STATUS_RUNNING,
    ChatMessage,
    RunContext,
)
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.domain.scenarios import (
    OnScenarioAudit,
    OnScenarioResult,
    OnScenarioStart,
    OnScenarioTurn,
    ScenarioDefinition,
    ScenarioResult,
    ScenarioState,
)
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS, ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.evals.variants import prepare_scenarios
from tool_eval_bench.runner.orchestrator import run_all_scenarios
from tool_eval_bench.runner.review import TurnReviewer
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.storage.reports import MarkdownReporter
from tool_eval_bench.utils.ids import build_run_id
from tool_eval_bench.utils.system_prompt import normalize_system_prompt

logger = logging.getLogger(__name__)

_SUPPORTED_BACKENDS = ACCEPTED_BACKEND_LABELS


class RunPhase(Enum):
    """Explicit lifecycle phase for one ``BenchmarkService.run_benchmark`` execution."""

    UNCLAIMED = "unclaimed"
    RUNNING = "running"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    UNTRACKED = "untracked"


class _ClaimOutcome(Enum):
    """Result of attempting to claim a run row before execution."""

    CLAIMED = "claimed"
    NO_REPO = "no_repo"
    FAILED = "failed"


__all__ = [
    "BenchmarkService",
    "RunPhase",
    "await_shielded_task",
    "open_benchmark_service",
    "validate_run_parameters",
]


async def await_shielded_task(task: asyncio.Task[Any]) -> bool:
    """Wait for a background thread task across caller cancellation."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not task.done():
                raise
            break
    return cancelled


def _resolve_scenarios(
    scenarios: list[ScenarioDefinition] | None,
    scenario_ids: list[str] | None,
    *,
    variant_seed: int | None,
    locale: str | None,
    resume_run_id: str | None,
    resume_prior_results: list[dict[str, Any]] | None,
    resume_scenarios: list[ScenarioDefinition] | None,
) -> tuple[list[ScenarioDefinition], list[ScenarioDefinition] | None]:
    if scenarios is not None:
        resolved = scenarios
    elif scenario_ids:
        requested = set(scenario_ids)
        resolved = [s for s in ALL_SCENARIOS_WITH_HARDMODE if s.id in requested]
        missing = requested - {s.id for s in resolved}
        if missing:
            raise ValueError(f"Unknown scenario IDs: {', '.join(sorted(missing))}")
    else:
        resolved = ALL_SCENARIOS
    if not resolved and not (resume_run_id is not None and resume_prior_results):
        raise ValueError("No scenarios to run")
    before_locale = resolved
    resolved = prepare_scenarios(resolved, variant_seed=variant_seed, locale=locale)
    if locale is not None and before_locale and not resolved:
        raise ValueError(f"None of the selected scenarios support --locale {locale}.")
    prepared_resume = (
        prepare_scenarios(resume_scenarios, variant_seed=variant_seed, locale=locale)
        if resume_scenarios is not None
        else None
    )
    return resolved, prepared_resume


async def _run_shielded_thread(
    func: Callable[..., Any], *args: Any, **kwargs: Any
) -> tuple[Any, bool]:
    task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    cancelled = await await_shielded_task(task)
    exc = asyncio.CancelledError() if task.cancelled() else task.exception()
    if exc is not None:
        if cancelled:
            raise asyncio.CancelledError from exc
        raise exc
    return task.result(), cancelled


class BenchmarkService:
    _SENTINEL = object()

    def __init__(
        self,
        repo: RunRepository | None | object = _SENTINEL,
        reporter: MarkdownReporter | None | object = _SENTINEL,
    ) -> None:
        self.repo: RunRepository | None = (
            RunRepository() if repo is self._SENTINEL else cast(RunRepository | None, repo)
        )
        self.reporter: MarkdownReporter | None = (
            MarkdownReporter()
            if reporter is self._SENTINEL
            else cast(MarkdownReporter | None, reporter)
        )

    def _adapter_for(
        self,
        backend: str,
        base_url: str = "",
        wire_format: str | None = None,
        *,
        extra_headers: Mapping[str, str] | None = None,
        session_header: str | None = None,
        max_concurrency: int | None = None,
    ) -> BackendAdapter:
        backend_l = backend.lower()
        if backend_l not in _SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend: {backend}. Supported: {', '.join(BACKEND_LABELS)}"
            )
        return build_adapter(
            base_url,
            wire_format=wire_format,
            default_headers=extra_headers,
            session_header=session_header,
            max_concurrency=max_concurrency,
        )

    async def run_benchmark(
        self,
        *,
        model: str,
        backend: str,
        base_url: str,
        api_key: str | None = None,
        scenario_ids: list[str] | None = None,
        scenarios: list[ScenarioDefinition] | None = None,
        temperature: float = 0.0,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_turns: int = 8,
        seed: int | None = None,
        variant_seed: int | None = None,
        locale: str | None = None,
        reference_date: str | None = None,
        on_scenario_start: OnScenarioStart | None = None,
        on_scenario_result: OnScenarioResult | None = None,
        throughput_samples: list[Any] | None = None,
        concurrency: int = 1,
        error_rate: float = 0.0,
        alpha: float = 0.7,
        extra_params: dict[str, Any] | None = None,
        context_pressure_messages: list[ChatMessage] | None = None,
        context_pressure_config: dict[str, Any] | None = None,
        run_context: RunContext | None = None,
        weight_by_difficulty: bool = False,
        resume_run_id: str | None = None,
        resume_prior_results: list[dict[str, Any]] | None = None,
        resume_scenarios: list[ScenarioDefinition] | None = None,
        scenario_packs: list[dict[str, Any]] | None = None,
        rate_limit_observer: RateLimitObserver | None = None,
        wire_format: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        session_header: str | None = None,
        system_prompt: str | None = None,
        decision_judge_base_url: str | None = None,
        decision_judge_model: str | None = None,
        decision_judge_api_key: str | None = None,
        on_scenario_audit: OnScenarioAudit | None = None,
        on_scenario_turn: OnScenarioTurn | None = None,
        decision_judge: DecisionJudgeSet | None = None,
        perf_preset: str | None = None,
        perf_passes: list[dict[str, Any]] | None = None,
        perf_incomplete: bool = False,
        probe_engine: bool = True,
        reviewer: ReviewerSettings | None = None,
        allow_running_claim: bool = False,
    ) -> dict[str, Any]:
        """Run the tool-call benchmark against a model and persist results."""
        validate_run_parameters(max_turns=max_turns, error_rate=error_rate, alpha=alpha)
        resolved_reviewer = (
            resolve_reviewer(
                reviewer,
                base_url=base_url,
                api_key=api_key,
                wire_format=wire_format,
                extra_headers=extra_headers,
                session_header=session_header,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                seed=seed,
                extra_params=extra_params,
            )
            if reviewer is not None
            else None
        )
        stored_perf_preset = perf_preset if throughput_samples else None
        stored_perf_passes = perf_passes if throughput_samples else None
        judge_config = decision_judge_config(
            decision_judge_base_url, decision_judge_model, decision_judge_api_key, decision_judge
        )
        adapter = self._adapter_for(
            backend,
            base_url,
            wire_format,
            extra_headers=extra_headers,
            session_header=session_header,
            max_concurrency=concurrency,
        )
        if rate_limit_observer is not None:
            setter = getattr(adapter, "set_rate_limit_observer", None)
            if setter is not None:
                setter(rate_limit_observer)

        ref_day = parse_reference_date(reference_date)
        if system_prompt is not None:
            system_prompt = normalize_system_prompt(system_prompt)

        resolved, resume_scenarios = _resolve_scenarios(
            scenarios,
            scenario_ids,
            variant_seed=variant_seed,
            locale=locale,
            resume_run_id=resume_run_id,
            resume_prior_results=resume_prior_results,
            resume_scenarios=resume_scenarios,
        )
        report_scenarios = resolved

        if run_context:
            metadata = run_context.to_dict()
        elif probe_engine:
            metadata = await _collect_metadata_safe(model, backend, base_url, api_key)
        else:
            metadata = {}

        config_scenarios = resume_scenarios or resolved
        if resolved_reviewer is not None:
            reject_held_out([*config_scenarios, *resolved])
        stored_reviewer = (
            reviewer_config(resolved_reviewer) if resolved_reviewer is not None else None
        )
        if judge_config is not None:
            judge_config = with_selected_checks(judge_config, config_scenarios)
        settings = RunSettings(
            model=model,
            backend=backend,
            base_url=base_url,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_turns=max_turns,
            seed=seed,
            reference_date=reference_date,
            concurrency=concurrency,
            error_rate=error_rate,
            alpha=alpha,
            extra_params=extra_params,
            context_pressure_config=context_pressure_config,
            weight_by_difficulty=weight_by_difficulty,
            system_prompt=system_prompt,
            decision_judge=judge_config,
            wire_format=wire_format,
            reviewer=stored_reviewer,
        )
        run_config = build_run_config(
            settings,
            scenarios=config_scenarios,
            metadata=metadata,
            scenario_packs=scenario_packs,
            perf_preset=stored_perf_preset,
            perf_passes=stored_perf_passes,
        )
        run_id = resume_run_id or build_run_id(run_config)

        turn_reviewer, unmask_logs = await _prepare_reviewer(
            resolved_reviewer,
            resolved=resolved,
            base_url=base_url,
            api_key=api_key,
            wire_format=wire_format,
            extra_headers=extra_headers,
            concurrency=concurrency,
            adapter=adapter,
        )

        phase = RunPhase.UNCLAIMED
        claim_task = asyncio.create_task(
            asyncio.to_thread(
                self._claim_run,
                run_id,
                model,
                run_config,
                metadata,
                allow_running=allow_running_claim,
            )
        )
        claim_cancelled = await await_shielded_task(claim_task)
        claim_exc = asyncio.CancelledError() if claim_task.cancelled() else claim_task.exception()
        if claim_exc is not None:
            await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)
            if claim_cancelled:
                raise asyncio.CancelledError from claim_exc
            raise claim_exc
        claim_outcome: _ClaimOutcome = claim_task.result()
        if claim_cancelled:
            try:
                if claim_outcome is _ClaimOutcome.CLAIMED:
                    await _run_shielded_thread(self._mark_interrupted, run_id)
                    phase = RunPhase.INTERRUPTED
            finally:
                await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)
            raise asyncio.CancelledError

        if claim_outcome is _ClaimOutcome.CLAIMED:
            phase = RunPhase.RUNNING
            can_checkpoint = True
        else:
            phase = RunPhase.UNTRACKED
            can_checkpoint = False
        try:
            checkpointing_result_cb = self._checkpointing_callback(
                run_id, on_scenario_result, skip_write=not can_checkpoint
            )
            evaluated_hook: dict[str, Any] = {}
            if judge_config is not None:
                judge_set: DecisionJudgeSet = judge_config["set"]

                async def capture_audit(
                    scenario: ScenarioDefinition, state: ScenarioState, result: ScenarioResult
                ) -> None:
                    capture_decision_audit(scenario, state, result, judge_set=judge_set)

                evaluated_hook["on_scenario_evaluated"] = capture_audit
            if on_scenario_turn is not None:
                evaluated_hook["on_scenario_turn"] = on_scenario_turn
            if turn_reviewer is not None:
                evaluated_hook["reviewer"] = turn_reviewer

            try:
                summary = await run_all_scenarios(
                    adapter,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    scenarios=resolved,
                    max_turns=max_turns,
                    timeout_seconds=timeout_seconds,
                    temperature=temperature,
                    seed=seed,
                    reference_date=reference_date,
                    reference_day=ref_day,
                    on_scenario_start=on_scenario_start,
                    on_scenario_result=checkpointing_result_cb,
                    concurrency=concurrency,
                    error_rate=error_rate,
                    alpha=alpha,
                    extra_params=extra_params,
                    context_pressure_messages=context_pressure_messages,
                    weight_by_difficulty=weight_by_difficulty,
                    system_prompt=system_prompt,
                    probe_engine=probe_engine,
                    **evaluated_hook,
                )
            finally:
                status = getattr(adapter, "rate_limit_status", None)
                if status is not None and status.retries:
                    logger.info(
                        "Endpoint rate-limited this run: %d retries, %.0fs spent waiting",
                        status.retries,
                        status.total_wait_seconds,
                    )
                await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)

            if resume_prior_results:
                summary, report_scenarios, run_config = merge_resumed_results(
                    summary,
                    resolved,
                    resume_prior_results,
                    resume_scenarios=resume_scenarios,
                    variant_seed=variant_seed,
                    locale=locale,
                    alpha=alpha,
                    weight_by_difficulty=weight_by_difficulty,
                    settings=settings,
                    metadata=metadata,
                    scenario_packs=scenario_packs,
                    stored_perf_preset=stored_perf_preset,
                    stored_perf_passes=stored_perf_passes,
                )

            if judge_config is not None:
                await run_post_run_audits(
                    summary,
                    report_scenarios,
                    judge_config,
                    judge_url=cast(str, decision_judge_base_url),
                    decision_judge_api_key=decision_judge_api_key,
                    on_scenario_audit=on_scenario_audit,
                    audit_checkpoint=(
                        self._checkpointing_callback(run_id, None) if can_checkpoint else None
                    ),
                    selected_audit_fn=selected_audit,
                    build_adapter_fn=build_decision_adapter,
                    run_audit_fn=run_decision_audit,
                    concurrency=concurrency,
                )

            run_data = build_completed_run_data(
                run_id,
                run_config,
                summary,
                metadata,
                throughput_samples=throughput_samples,
                perf_incomplete=perf_incomplete,
            )
            report_writer = build_scenario_report_writer(
                self.reporter,
                run_id=run_id,
                model=model,
                summary=summary,
                report_scenarios=report_scenarios,
                throughput_samples=throughput_samples,
                context_pressure_config=context_pressure_config,
                run_context=run_context,
                scenario_packs=scenario_packs,
                stored_reviewer=stored_reviewer,
            )

            repo = self.repo
            persist_fn: Callable[[dict[str, Any]], None] | None = None
            if repo is not None:
                active_repo = repo

                def _persist_run(data: dict[str, Any]) -> None:
                    if claim_outcome is _ClaimOutcome.FAILED:
                        existing = active_repo.get(run_id, include_traces=False)
                        if isinstance(existing, dict):
                            existing_status = existing.get("status")
                            if existing_status == RUN_STATUS_COMPLETED:
                                raise ValueError(
                                    f"Run {run_id} is already completed and its results are immutable."
                                )
                            if existing_status == RUN_STATUS_RUNNING and not allow_running_claim:
                                raise ValueError(
                                    f"Run {run_id} is already running in another process; "
                                    "refusing untracked persist."
                                )
                    active_repo.upsert_scenario_run(data)

                persist_fn = _persist_run
            if phase is RunPhase.RUNNING:
                phase = RunPhase.FINALIZING
            _, finalize_cancelled = await _run_shielded_thread(
                finalize_completed_run,
                run_data,
                write_report=report_writer,
                persist=persist_fn,
            )
            phase = RunPhase.COMPLETED
            if finalize_cancelled:
                raise asyncio.CancelledError
        except BaseException:
            if phase in (RunPhase.RUNNING, RunPhase.FINALIZING):
                await _run_shielded_thread(self._mark_interrupted, run_id)
                phase = RunPhase.INTERRUPTED
            raise

        if self.repo is not None:
            try:
                await asyncio.to_thread(self.repo.clear_checkpoints, run_id)
            except Exception as exc:  # noqa: BLE001 — cleanup must not fail a good run
                logger.warning("Failed to clear checkpoints for run %s: %s", run_id, exc)
        return run_data

    # -- Crash-resilience helpers ------------------------------------------

    def _claim_run(
        self,
        run_id: str,
        model: str,
        run_config: dict[str, Any],
        metadata: dict[str, Any],
        *,
        allow_running: bool = False,
    ) -> _ClaimOutcome:
        """Insert a ``running`` row so an interrupted run is discoverable."""
        if self.repo is None:
            return _ClaimOutcome.NO_REPO
        payload = {
            "run_id": run_id,
            "status": RUN_STATUS_RUNNING,
            "config": run_config,
            "scores": {},
            "metadata": metadata,
        }
        try:
            if "claim_run" in dir(self.repo):
                self.repo.claim_run(payload, allow_running=allow_running)
                return _ClaimOutcome.CLAIMED
            existing = self.repo.get(run_id, include_traces=False)
            if isinstance(existing, dict):
                if existing.get("status") == RUN_STATUS_COMPLETED:
                    raise ValueError(
                        f"Run {run_id} is already completed and its results are immutable."
                    )
                if existing.get("status") == RUN_STATUS_RUNNING and not allow_running:
                    raise ValueError(f"Run {run_id} is already running in another process.")
            self.repo.upsert_scenario_run(payload)
            return _ClaimOutcome.CLAIMED
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001 — never block a run on bookkeeping
            logger.warning("Could not claim run row %s: %s", run_id, exc)
            return _ClaimOutcome.FAILED

    def _mark_interrupted(self, run_id: str) -> None:
        if self.repo is None:
            return
        try:
            self.repo.mark_run_status(run_id, RUN_STATUS_INTERRUPTED)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not mark run %s interrupted: %s", run_id, exc)
        else:
            logger.info("Run %s interrupted; resume with --resume %s", run_id, run_id)

    def _checkpointing_callback(
        self, run_id: str, inner: OnScenarioResult | None, *, skip_write: bool = False
    ) -> OnScenarioResult | None:
        """Wrap the caller's result callback with durable checkpointing."""
        if self.repo is None:
            return inner
        repo = self.repo

        async def on_result(
            scenario: ScenarioDefinition,
            result: ScenarioResult,
            index: int,
            total: int,
        ) -> None:
            if not skip_write:
                try:
                    await repo.acheckpoint_scenario_result(run_id, result.to_dict())
                except Exception as exc:  # noqa: BLE001 — a lost checkpoint is not fatal
                    logger.warning("Failed to checkpoint %s: %s", result.scenario_id, exc)
            if inner is not None:
                await inner(scenario, result, index, total)

        return on_result


def _nothing() -> None:
    """The undo of a step that did nothing."""


async def _prepare_reviewer(
    resolved_reviewer: Any,
    *,
    resolved: list[ScenarioDefinition],
    base_url: str,
    api_key: str | None,
    wire_format: str | None,
    extra_headers: Mapping[str, str] | None,
    concurrency: int,
    adapter: BackendAdapter,
) -> tuple[TurnReviewer | None, Callable[[], None]]:
    if resolved_reviewer is None or not resolved:
        return None, _nothing
    unmask_logs = mask_credentials_in_adapter_logs(
        resolved_reviewer, api_key=api_key, headers=extra_headers
    )
    reviewer_adapter = build_adapter(
        resolved_reviewer.base_url or base_url,
        wire_format=resolved_reviewer.wire_format,
        default_headers=resolved_reviewer.extra_headers,
        session_header=resolved_reviewer.session_header,
        max_concurrency=concurrency,
    )
    turn_reviewer = TurnReviewer(
        reviewer_adapter,
        resolved_reviewer,
        benchmark_wire_format=resolve_wire_format(wire_format, base_url),
        benchmark_secrets=benchmark_credentials(base_url, api_key=api_key, headers=extra_headers),
    )
    try:
        await check_reviewer(turn_reviewer)
    except BaseException:
        await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)
        raise
    return turn_reviewer, unmask_logs


async def _cleanup_run_adapters(
    adapter: BackendAdapter,
    turn_reviewer: TurnReviewer | None,
    unmask_logs: Callable[[], None],
) -> None:
    """Close main and reviewer adapters and unmask credential log filters."""
    try:
        await _close_quietly(adapter, "inference adapter")
    finally:
        try:
            if turn_reviewer is not None:
                await _close_quietly(turn_reviewer.adapter, "reviewer")
        finally:
            unmask_logs()


async def _close_quietly(adapter: BackendAdapter, what: str) -> None:
    """Close an adapter's connection pool; a failure to close never fails a run."""
    if not hasattr(adapter, "aclose"):
        return
    try:
        await adapter.aclose()
    except Exception as exc:  # noqa: BLE001 - cleanup cannot fail or mask a run
        logger.warning("Could not close %s: %s", what, type(exc).__name__)


async def _collect_metadata_safe(
    model: str, backend: str, base_url: str, api_key: str | None
) -> dict[str, Any]:
    """Collect run metadata (legacy path), swallowing errors."""
    try:
        from tool_eval_bench.domain.models import BenchmarkConfig
        from tool_eval_bench.utils.metadata import collect_run_metadata

        config = BenchmarkConfig(model=model, backend=backend, base_url=base_url, api_key=api_key)
        return await collect_run_metadata(config)
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        from tool_eval_bench.domain.redaction import redact_urls

        redacted = redact_urls(str(exc))
        logger.warning("Failed to collect metadata: %s", redacted)
        return {"error": redacted}


@contextmanager
def open_benchmark_service(output_dir: str | None = None) -> Iterator[BenchmarkService]:
    """Yield a persisting service whose SQLite connection closes on exit."""
    with RunRepository() as repo:
        yield BenchmarkService(repo=repo, reporter=MarkdownReporter(root=output_dir))
