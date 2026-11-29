"""Benchmark runner service — orchestrates scenario-based tool-call evaluation.

This replaces the old throughput-focused runner with the new multi-turn
scenario benchmark system.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from typing import Any, cast

import httpx

from tool_eval_bench.adapters.factory import build_adapter, build_decision_adapter
from tool_eval_bench.adapters.openai_compat import RateLimitObserver
from tool_eval_bench.adapters.wire_format import resolve_wire_format
from tool_eval_bench.application.decision_audit import (
    DecisionJudgeSet,
    audit_metadata,
    capture_decision_audit,
    decision_judge_config,
    refresh_saved_audit,
    run_decision_audit,
    selected_audit,
    with_selected_checks,
)
from tool_eval_bench.application.finalization import finalize_completed_run
from tool_eval_bench.application.reviewer import (
    benchmark_credentials,
    check_reviewer,
    mask_credentials_in_adapter_logs,
    reject_held_out,
    resolve_reviewer,
    reviewer_config,
)
from tool_eval_bench.application.run_config import RunSettings, build_run_config
from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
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
    scenario_report_metadata,
)
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
from tool_eval_bench.runner.orchestrator import run_all_scenarios, score_results
from tool_eval_bench.runner.perf_presets import failed_cell_count
from tool_eval_bench.runner.review import TurnReviewer
from tool_eval_bench.runner.throughput import ThroughputSample
from tool_eval_bench.storage.db import (
    RunRepository,
)
from tool_eval_bench.storage.reports import MarkdownReporter
from tool_eval_bench.utils.ids import build_run_id
from tool_eval_bench.utils.system_prompt import normalize_system_prompt

logger = logging.getLogger(__name__)


def _throughput_scores(
    samples: Sequence[ThroughputSample], *, incomplete: bool = False
) -> dict[str, Any]:
    """The throughput measurements a scored ``--perf`` run stores beside its score.

    The same shape as a ``--perf-only`` row: ``samples`` counts every result
    row, ``results`` holds the successful ones, and ``failed`` counts the grid
    cells (depth x concurrency) without a usable sample. A failed cell is only
    counted, because its error text can quote the server URL. ``incomplete``
    is present, and True, when a planned throughput pass did not finish.
    """
    ok = [sample for sample in samples if not sample.error]
    scores: dict[str, Any] = {
        "samples": len(samples),
        "failed": failed_cell_count(samples),
        "results": [sample.to_result() for sample in ok],
    }
    if incomplete:
        scores["incomplete"] = True
    return scores


_SUPPORTED_BACKENDS = ACCEPTED_BACKEND_LABELS


def validate_run_parameters(*, max_turns: int, error_rate: float, alpha: float) -> None:
    """Reject run settings that would complete with impossible numbers.

    ``max_turns < 1`` grades a placeholder answer without asking the model,
    ``error_rate`` is a probability, and ``alpha`` outside [0, 1] puts
    deployability outside 0-100. Written as ``0 <= x <= 1`` so NaN fails too.
    """
    if max_turns < 1:
        raise ValueError(f"max_turns must be at least 1, got {max_turns!r}")
    if not (0.0 <= error_rate <= 1.0):
        raise ValueError(f"error_rate must be between 0 and 1, got {error_rate!r}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}")


class BenchmarkService:
    _SENTINEL = object()

    def __init__(
        self,
        repo: RunRepository | None | object = _SENTINEL,
        reporter: MarkdownReporter | None | object = _SENTINEL,
    ) -> None:
        # Distinguish "not provided" (create defaults) from "explicitly None"
        # (skip persistence).  The previous ``repo or RunRepository()`` pattern
        # silently defeated ``persist=False`` by replacing None with a default.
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
        """Return the adapter for a backend label and endpoint.

        ``backend`` is a reporting label (vllm, litellm, …); the request format
        follows the endpoint itself, detected from ``base_url`` unless
        ``wire_format`` names one explicitly.  ``extra_headers`` ride on every
        request; ``session_header`` names the header that carries the
        per-conversation id.
        """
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
        """Run the tool-call benchmark against a model and persist results.

        When ``resume_run_id`` is set, the run reuses the original run ID.
        When ``resume_prior_results`` is provided (a list of scenario result
        dicts from a previous run), those results are merged into the final
        summary so the stored run contains the complete result set.
        ``resume_scenarios`` retains definitions that are not in the rerun
        subset, including held-out pack and Hard Mode scenarios.
        ``perf_preset`` names the throughput plan that produced
        ``throughput_samples`` (``short``, ``long``, or ``custom``) and
        ``perf_passes`` lists its passes; both are stored only when samples
        are attached. ``perf_incomplete`` marks a plan with a pass that did not
        finish. Throughput never changes the scored status: a failed cell or
        an unfinished pass is recorded under ``scores["throughput"]``.
        ``probe_engine=False`` skips the required-tool diagnostic probe and
        the legacy engine metadata probe when no run context was supplied.
        ``reviewer`` pairs the model with a second model that reviews each turn
        in its scope before the harness acts on it; unset fields inherit from
        this run (see :class:`~tool_eval_bench.domain.review.ReviewerSettings`).
        """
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

        # Compute reference day name from date if provided
        ref_day: str | None = None
        if reference_date:
            try:
                ref_day = datetime.strptime(reference_date, "%Y-%m-%d").strftime("%A")
            except ValueError:
                raise ValueError(
                    f"Invalid --reference-date '{reference_date}'. "
                    f"Expected format: YYYY-MM-DD (e.g. 2026-03-20)"
                ) from None

        # The same canonical text is persisted, fingerprinted, and sent, whether it
        # arrived from the CLI (already normalized, so this is a no-op) or the API.
        if system_prompt is not None:
            system_prompt = normalize_system_prompt(system_prompt)

        # Resolve scenarios: explicit list > ID filter > base default
        if scenarios is not None:
            resolved = scenarios
        elif scenario_ids:
            requested = set(scenario_ids)
            resolved = [s for s in ALL_SCENARIOS if s.id in requested]
            missing = requested - {s.id for s in resolved}
            if missing:
                raise ValueError(f"Unknown scenario IDs: {', '.join(sorted(missing))}")
        else:
            resolved = ALL_SCENARIOS
        # A completed run with nothing in it would be stored and ranked as a
        # real score of 0.  A resume may legitimately have nothing left to run
        # only when preserved prior results already cover the protocol.
        if not resolved and not (resume_run_id is not None and resume_prior_results):
            raise ValueError("No scenarios to run")
        from tool_eval_bench.evals.variants import prepare_scenarios

        before_locale = resolved
        resolved = prepare_scenarios(resolved, variant_seed=variant_seed, locale=locale)
        if locale is not None and before_locale and not resolved:
            raise ValueError(f"None of the selected scenarios support --locale {locale}.")
        if resume_scenarios is not None:
            resume_scenarios = prepare_scenarios(
                resume_scenarios, variant_seed=variant_seed, locale=locale
            )
        report_scenarios = resolved

        # Build metadata from RunContext (preferred) or legacy probe
        if run_context:
            metadata = run_context.to_dict()
        elif probe_engine:
            metadata = await _collect_metadata_safe(model, backend, base_url, api_key)
        else:
            metadata = {}

        # Resume executes only the unresolved subset, but the durable run
        # configuration must keep the original complete protocol.  Otherwise a
        # second interruption would overwrite its scenario identity and make a
        # later resume appear incompatible.
        config_scenarios = resume_scenarios or resolved
        if resolved_reviewer is not None:
            reject_held_out([*config_scenarios, *resolved])
        stored_reviewer = (
            reviewer_config(resolved_reviewer) if resolved_reviewer is not None else None
        )
        if judge_config is not None:
            judge_config = with_selected_checks(judge_config, config_scenarios)
        # Captured once: the resume path below rebuilds the config against a
        # different scenario list, and the fingerprint must not otherwise move.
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

        # Build run ID (reuse original for resumed runs)
        run_id = resume_run_id or build_run_id(run_config)

        turn_reviewer: TurnReviewer | None = None
        unmask_logs: Callable[[], None] = _nothing
        # A resume whose scenarios all finished only merges stored results:
        # no request reaches the reviewer, so it need not be reachable.
        if resolved_reviewer is not None and resolved:
            # Checked before the run row exists, so a misconfigured reviewer
            # leaves nothing behind to resume.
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
                benchmark_secrets=benchmark_credentials(
                    base_url, api_key=api_key, headers=extra_headers
                ),
            )
            try:
                await check_reviewer(turn_reviewer)
            except BaseException:
                await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)
                raise

        # Claim the run row up front and checkpoint each finished scenario, so an
        # interrupted long run can be resumed instead of thrown away.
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
        claim_cancelled = False
        while not claim_task.done():
            try:
                await asyncio.shield(claim_task)
            except asyncio.CancelledError:
                claim_cancelled = True
            except BaseException:
                if not claim_task.done():
                    raise
                break
        claim_exc = claim_task.exception()
        if claim_exc is not None:
            await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)
            if claim_cancelled:
                raise asyncio.CancelledError from claim_exc
            raise claim_exc
        claimed = claim_task.result()
        if claim_cancelled:
            try:
                if claimed is not False or resume_run_id is not None:
                    self._mark_interrupted(run_id)
            finally:
                await _cleanup_run_adapters(adapter, turn_reviewer, unmask_logs)
            raise asyncio.CancelledError

        can_checkpoint = claimed is not False or resume_run_id is not None
        finalized_completed = False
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

            # Run all scenarios (close adapter connection pool when done)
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

            # Merge prior results for resumed runs
            if resume_prior_results:
                from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE

                merged_results = list(summary.scenario_results)
                existing_ids = {r.scenario_id for r in merged_results}
                prior_by_id: dict[str, ScenarioResult] = {}
                for pr in resume_prior_results:
                    sid = pr.get("scenario_id")
                    if sid and sid not in existing_ids:
                        prior_by_id[str(sid)] = ScenarioResult.from_dict(pr)
                merged_results.extend(prior_by_id.values())
                # The registry is only a fallback for callers that omit
                # resume_scenarios. It ranks below the run's own definitions and
                # gets the run's variants, or preserved outcomes would be recorded
                # as unvarianted and move the run's fingerprint.
                registry = prepare_scenarios(
                    ALL_SCENARIOS_WITH_HARDMODE, variant_seed=variant_seed, locale=locale
                )
                scenario_by_id = {
                    s.id: s for s in [*registry, *(resume_scenarios or []), *resolved]
                }
                missing_ids = {r.scenario_id for r in merged_results} - scenario_by_id.keys()
                if missing_ids:
                    raise ValueError(
                        "Cannot resume unknown scenarios: " + ", ".join(sorted(missing_ids))
                    )
                result_by_id = {r.scenario_id: r for r in merged_results}
                ordered_ids = list(
                    dict.fromkeys(
                        s.id
                        for s in [*(resume_scenarios or []), *registry, *resolved]
                        if s.id in result_by_id
                    )
                )
                merged_results = [result_by_id[scenario_id] for scenario_id in ordered_ids]
                merged_scenarios = [scenario_by_id[scenario_id] for scenario_id in ordered_ids]
                report_scenarios = merged_scenarios
                summary = score_results(
                    merged_results,
                    merged_scenarios,
                    alpha=alpha,
                    weight_by_difficulty=weight_by_difficulty,
                )
                run_config = build_run_config(
                    settings,
                    scenarios=merged_scenarios,
                    metadata=metadata,
                    scenario_packs=scenario_packs,
                    perf_preset=stored_perf_preset,
                    perf_passes=stored_perf_passes,
                )
                logger.info(
                    "Resume merge: %d prior + %d new = %d total scenarios (score: %s)",
                    len(merged_results) - len(existing_ids),
                    len(existing_ids),
                    len(merged_results),
                    "Withheld" if summary.final_score is None else summary.final_score,
                )

            # Audit after all benchmark requests so judge latency cannot distort
            # per-scenario timing or delay sibling model requests under concurrency.
            if judge_config is not None:
                # decision_judge_config returns None without a URL, so it is set.
                # The stored config holds the redacted URL; requests need this one.
                judge_url = cast(str, decision_judge_base_url)
                scenario_by_id = {s.id: s for s in report_scenarios}
                audit_results = [
                    (result, definition)
                    for result in summary.scenario_results
                    if (
                        definition := selected_audit(
                            scenario_by_id[result.scenario_id], judge_config["set"]
                        )
                    )
                    is not None
                ]
                if audit_results:
                    judge = build_decision_adapter()  # No benchmark headers or session identity.
                    audit_checkpoint = (
                        self._checkpointing_callback(run_id, None) if can_checkpoint else None
                    )
                    try:
                        for index, (result, definition) in enumerate(audit_results):
                            if result.decision_audit is None:
                                result.decision_audit = {
                                    "status": "unavailable",
                                    **audit_metadata(definition),
                                    "error_type": "NoEvaluationEvidence",
                                }
                            else:
                                result.decision_audit = refresh_saved_audit(
                                    result.decision_audit, definition
                                )
                            await run_decision_audit(
                                judge,
                                result.decision_audit,
                                config=judge_config,
                                base_url=judge_url,
                                api_key=decision_judge_api_key,
                                on_progress=(
                                    partial(
                                        on_scenario_audit,
                                        scenario_by_id[result.scenario_id],
                                        result,
                                    )
                                    if on_scenario_audit is not None
                                    else None
                                ),
                            )
                            if audit_checkpoint is not None:
                                await audit_checkpoint(
                                    scenario_by_id[result.scenario_id],
                                    result,
                                    index,
                                    len(audit_results),
                                )
                    finally:
                        try:
                            await judge.aclose()
                        except Exception as exc:  # noqa: BLE001 — cleanup cannot fail a run
                            logger.warning("Could not close decision judge: %s", type(exc).__name__)

            # Persist
            scores = summary.to_dict()
            if throughput_samples:
                # Additive: readers of the scored row look up their own keys only.
                scores["throughput"] = _throughput_scores(
                    throughput_samples, incomplete=perf_incomplete
                )
            run_data = {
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

            report_writer = None
            if self.reporter is not None:
                reporter = self.reporter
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

                report_writer = write_scenario_report

            # RunRepository opens SQLite with check_same_thread=False and serialises
            # access via its RLock; asyncio.to_thread also propagates contextvars
            # (invocation_session) so report writing and SQLite persistence stay off
            # the event loop without losing session identity.
            persist_fn = self.repo.upsert_scenario_run if self.repo is not None else None
            finalize_task = asyncio.create_task(
                asyncio.to_thread(
                    finalize_completed_run,
                    run_data,
                    write_report=report_writer,
                    persist=persist_fn,
                )
            )
            finalize_cancelled = False
            while not finalize_task.done():
                try:
                    await asyncio.shield(finalize_task)
                except asyncio.CancelledError:
                    finalize_cancelled = True
                except BaseException:
                    if not finalize_task.done():
                        raise
                    break
            finalize_exc = finalize_task.exception()
            if finalize_exc is not None:
                if finalize_cancelled:
                    raise asyncio.CancelledError from finalize_exc
                raise finalize_exc
            finalized_completed = True
            if finalize_cancelled:
                raise asyncio.CancelledError
        except BaseException:
            # The run never reached a committed completed state (or was
            # cancelled after committing, which finalized_completed guards).
            if not finalized_completed and can_checkpoint:
                self._mark_interrupted(run_id)
            raise
        # Final scores now hold everything the checkpoints held.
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
    ) -> bool:
        """Insert a ``running`` row so an interrupted run is discoverable."""
        if self.repo is None:
            return True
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
                return True
            existing = self.repo.get(run_id, include_traces=False)
            if isinstance(existing, dict):
                if existing.get("status") == "completed":
                    raise ValueError(
                        f"Run {run_id} is already completed and its results are immutable."
                    )
                if existing.get("status") == "running" and not allow_running:
                    raise ValueError(f"Run {run_id} is already running in another process.")
            self.repo.upsert_scenario_run(payload)
            return True
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001 — never block a run on bookkeeping
            logger.warning("Could not claim run row %s: %s", run_id, exc)
            return False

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
                    # Offloaded to a worker thread: a synchronous fsync here stalls
                    # every scenario in flight once --parallel is above 1.
                    await repo.acheckpoint_scenario_result(run_id, result.to_dict())
                except Exception as exc:  # noqa: BLE001 — a lost checkpoint is not fatal
                    logger.warning("Failed to checkpoint %s: %s", result.scenario_id, exc)
            if inner is not None:
                await inner(scenario, result, index, total)

        return on_result


def _nothing() -> None:
    """The undo of a step that did nothing."""


async def _cleanup_run_adapters(
    adapter: BackendAdapter,
    turn_reviewer: TurnReviewer | None,
    unmask_logs: Callable[[], None],
) -> None:
    """Close main and reviewer adapters and unmask credential log filters."""
    # Nested, so a cancellation during one close still runs the rest.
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
    """Yield a persisting service whose SQLite connection closes on exit.

    The CLI runs one benchmark per process and lets exit release the
    connection. A long-lived caller such as the web server runs many, so it
    opens the service per run through this instead.
    """
    with RunRepository() as repo:
        yield BenchmarkService(repo=repo, reporter=MarkdownReporter(root=output_dir))
