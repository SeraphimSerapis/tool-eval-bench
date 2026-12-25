"""Batch execution runner across scenarios with optional concurrency and warm-up."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.domain.scenarios import (
    ModelScoreSummary,
    OnScenarioEvaluated,
    OnScenarioResult,
    OnScenarioStart,
    OnScenarioTurn,
    ScenarioDefinition,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.runner.orchestrator.probes import ToolChoiceProbe, probe_tool_choice_required
from tool_eval_bench.runner.orchestrator.scoring import score_results
from tool_eval_bench.runner.orchestrator.wire import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TURNS,
    _classify_runtime_error,
    _initial_messages,
)
from tool_eval_bench.runner.review import TurnReviewer

logger = logging.getLogger(__name__)


class BatchAbortState(IntEnum):
    """Monotonic abort severity for the parallel scenario batch loop."""

    RUNNING = 0
    CALLBACK_ERROR = 1
    FATAL_BASE_EXC = 2


class _CallbackError(Exception):
    """A caller's progress callback raised; ``original`` is what it raised."""

    def __init__(self, original: Exception) -> None:
        super().__init__(str(original))
        self.original = original


@dataclass
class _BatchFailureState:
    """Tracks the highest-severity abort failure seen while running or draining tasks."""

    state: BatchAbortState = BatchAbortState.RUNNING
    callback_error: _CallbackError | None = None
    fatal_base_exc: BaseException | None = None

    def record_fatal(self, exc: BaseException) -> None:
        """Record a non-``Exception`` base exception; first fatal wins."""
        if self.fatal_base_exc is None:
            self.fatal_base_exc = exc
        if self.state < BatchAbortState.FATAL_BASE_EXC:
            self.state = BatchAbortState.FATAL_BASE_EXC

    def record_callback(self, exc: _CallbackError) -> None:
        """Record a callback error unless already escalated to a fatal base exception."""
        if self.state >= BatchAbortState.FATAL_BASE_EXC:
            return
        if self.callback_error is None:
            self.callback_error = exc
        if self.state < BatchAbortState.CALLBACK_ERROR:
            self.state = BatchAbortState.CALLBACK_ERROR

    @property
    def aborted(self) -> bool:
        return self.state is not BatchAbortState.RUNNING

    def raise_if_aborted(self) -> None:
        if self.state is BatchAbortState.FATAL_BASE_EXC and self.fatal_base_exc is not None:
            raise self.fatal_base_exc
        if self.state is BatchAbortState.CALLBACK_ERROR and self.callback_error is not None:
            raise self.callback_error.original


def _collect_ordered_results(
    ordered_results: list[ScenarioResult | None],
    target_scenarios: list[ScenarioDefinition],
) -> list[ScenarioResult]:
    """Return populated scenario results in order, raising if any slot is missing."""
    missing_ids = [
        sc.id for sc, res in zip(target_scenarios, ordered_results, strict=True) if res is None
    ]
    if missing_ids:
        raise RuntimeError(
            f"Parallel scenario batch finished with missing results: {', '.join(missing_ids)}"
        )
    return [r for r in ordered_results if r is not None]


def _tag_errors(callback: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap a caller's callback so what it raises arrives as a ``_CallbackError``."""

    async def call(*args: Any) -> None:
        try:
            await callback(*args)
        except Exception as exc:
            raise _CallbackError(exc) from exc

    return call


async def _warm_pressure_cache(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    timeout_seconds: float,
    temperature: float,
    reference_date: str | None,
    reference_day: str | None,
    extra_params: dict[str, Any] | None,
    context_pressure_messages: list[ChatMessage],
    system_prompt: str | None,
) -> None:
    """Prefill the shared filler once, unscored, so no scenario pays the cold prefill.

    Sends the prefix every default-toolset scenario starts with: the same tools,
    system prompt, and filler. Best effort: a failure only means the first
    scenario prefills cold, as it would without the warm-up.
    """
    # ponytail: warms the default toolset only; scenarios with tools_override
    # still prefill cold. Warm each distinct toolset if that cost shows up.
    try:
        result = await adapter.chat_completion(
            model=model,
            messages=_initial_messages(
                "Reply with the single word OK.",
                reference_date=reference_date,
                reference_day=reference_day,
                context_pressure_messages=context_pressure_messages,
                system_prompt=system_prompt,
            ),
            tools=UNIVERSAL_TOOLS,
            tool_choice="auto",
            temperature=temperature,
            max_tokens=1,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            base_url=base_url,
            extra_params=extra_params,
            stream=False,
        )
    except Exception as exc:  # noqa: BLE001 - the warm-up must never fail the run
        logger.warning("Prefix-cache warm-up failed (%s); the first scenario prefills cold", exc)
        return
    if result.transport_error_status is not None:
        logger.warning(
            "Prefix-cache warm-up got HTTP %d; the first scenario prefills cold",
            result.transport_error_status,
        )


async def run_all_scenarios(
    adapter: BackendAdapter,
    *,
    model: str,
    base_url: str,
    api_key: str | None = None,
    scenarios: list[ScenarioDefinition],
    max_turns: int = MAX_TURNS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    temperature: float = 0.0,
    seed: int | None = None,
    reference_date: str | None = None,
    reference_day: str | None = None,
    on_scenario_start: OnScenarioStart | None = None,
    on_scenario_result: OnScenarioResult | None = None,
    concurrency: int = 1,
    error_rate: float = 0.0,
    alpha: float = 0.7,
    extra_params: dict[str, Any] | None = None,
    context_pressure_messages: list[ChatMessage] | None = None,
    weight_by_difficulty: bool = False,
    system_prompt: str | None = None,
    on_scenario_evaluated: OnScenarioEvaluated | None = None,
    on_scenario_turn: OnScenarioTurn | None = None,
    probe_engine: bool = True,
    reviewer: TurnReviewer | None = None,
) -> ModelScoreSummary:
    """Run every scenario and produce an aggregate score summary.

    Args:
        concurrency: max parallel scenario runs. 1 = sequential (default).
        system_prompt: replaces the built-in system prompt for every scenario.
        probe_engine: whether to run the diagnostic required-tool probe.
        reviewer: reviews each turn in its scope before the harness acts on it.
    """
    from tool_eval_bench.runner import orchestrator as _orchestrator_pkg

    target_scenarios = scenarios
    total = len(target_scenarios)
    if reviewer is not None:
        held_out = [s.id for s in target_scenarios if s.held_out]
        if held_out:
            raise ValueError(
                "A reviewer must not receive held-out scenarios: " + ", ".join(held_out)
            )

    # The probe describes its own request, not whether a scenario can run.
    forced_tool_choice = [s for s in target_scenarios if s.tool_choice_override == "required"]
    probe: ToolChoiceProbe | None = None
    if forced_tool_choice and probe_engine:
        probe = await probe_tool_choice_required(
            adapter,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            extra_params=extra_params,
        )
        if not probe.enforced:
            logger.warning(
                "tool_choice='required' probe: %s; running selected scenarios regardless",
                probe.detail,
            )
    forced_ids = {s.id for s in forced_tool_choice}

    if context_pressure_messages:
        await _warm_pressure_cache(
            adapter,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            reference_date=reference_date,
            reference_day=reference_day,
            extra_params=extra_params,
            context_pressure_messages=context_pressure_messages,
            system_prompt=system_prompt,
        )

    def _attach_probe(result: ScenarioResult) -> ScenarioResult:
        # Preserve the scenario verdict; a separate probe cannot establish
        # whether the model or endpoint caused a missing call or argument.
        if result.scenario_id in forced_ids:
            result.diagnostics["tool_choice"] = (
                probe.detail if probe is not None else "unverified; probe disabled"
            )
        return result

    if concurrency <= 1:
        # Sequential path — original behavior, preserves ordering guarantees
        turn_kwargs: dict[str, Any] = (
            {"on_scenario_turn": on_scenario_turn} if on_scenario_turn is not None else {}
        )
        if reviewer is not None:
            turn_kwargs["reviewer"] = reviewer
        results: list[ScenarioResult] = []
        for idx, scenario in enumerate(target_scenarios):
            if on_scenario_start:
                await on_scenario_start(scenario, idx, total)
            result = await _orchestrator_pkg.run_scenario(
                adapter,
                model=model,
                base_url=base_url,
                api_key=api_key,
                scenario=scenario,
                max_turns=max_turns,
                timeout_seconds=timeout_seconds,
                temperature=temperature,
                seed=seed,
                reference_date=reference_date,
                reference_day=reference_day,
                error_rate=error_rate,
                extra_params=extra_params,
                context_pressure_messages=context_pressure_messages,
                system_prompt=system_prompt,
                on_scenario_evaluated=on_scenario_evaluated,
                **turn_kwargs,
            )
            results.append(_attach_probe(result))
            if on_scenario_result:
                await on_scenario_result(scenario, result, idx, total)
        return score_results(
            results,
            target_scenarios,
            alpha=alpha,
            weight_by_difficulty=weight_by_difficulty,
            parallel=concurrency,
        )

    # Parallel path with semaphore-bounded concurrency.
    # `concurrency <= 1` returned above, so every run reaching here is parallel.
    logger.warning(
        "Running %d scenarios concurrently (--parallel %d). "
        "Server saturation under load can cause timeouts (recorded as FAIL even when the "
        "model reasoned correctly) and inflate turn latency, skewing responsiveness and "
        "deployability scores. Use --parallel 1 for reproducible quality and solo "
        "responsiveness, or --perf for concurrent throughput.",
        total,
        concurrency,
    )

    sem = asyncio.Semaphore(concurrency)
    ordered_results: list[ScenarioResult | None] = [None] * total
    progress_counter = 0  # Shared counter for progress reporting
    progress_lock = asyncio.Lock()

    # A raising callback is the caller's failure, not the model's: tag it so
    # the gather below can tell it from a scenario crash.
    start_cb = _tag_errors(on_scenario_start) if on_scenario_start else None
    result_cb = _tag_errors(on_scenario_result) if on_scenario_result else None
    evaluated_cb = _tag_errors(on_scenario_evaluated) if on_scenario_evaluated else None
    # Not tagged like the callbacks above: run_scenario already isolates the
    # turn observer, so its failures never abort or fail a scenario.
    parallel_turn_kwargs: dict[str, Any] = (
        {"on_scenario_turn": on_scenario_turn} if on_scenario_turn is not None else {}
    )
    if reviewer is not None:
        parallel_turn_kwargs["reviewer"] = reviewer

    async def _run_one(idx: int, scenario: ScenarioDefinition) -> None:
        nonlocal progress_counter
        async with sem:
            if start_cb:
                await start_cb(scenario, idx, total)
            result = await _orchestrator_pkg.run_scenario(
                adapter,
                model=model,
                base_url=base_url,
                api_key=api_key,
                scenario=scenario,
                max_turns=max_turns,
                timeout_seconds=timeout_seconds,
                temperature=temperature,
                seed=seed,
                reference_date=reference_date,
                reference_day=reference_day,
                error_rate=error_rate,
                extra_params=extra_params,
                context_pressure_messages=context_pressure_messages,
                system_prompt=system_prompt,
                on_scenario_evaluated=evaluated_cb,
                **parallel_turn_kwargs,
            )
            ordered_results[idx] = _attach_probe(result)
            if result_cb:
                async with progress_lock:
                    try:
                        await result_cb(scenario, result, progress_counter, total)
                    finally:
                        progress_counter += 1

    task_to_idx = {
        asyncio.create_task(_run_one(idx, sc)): idx for idx, sc in enumerate(target_scenarios)
    }
    pending: set[asyncio.Task[None]] = set(task_to_idx)
    failures = _BatchFailureState()

    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                idx = task_to_idx[task]
                exc: BaseException | None = (
                    asyncio.CancelledError() if task.cancelled() else task.exception()
                )
                if exc is None:
                    continue
                if not isinstance(exc, Exception):
                    failures.record_fatal(exc)
                elif isinstance(exc, _CallbackError):
                    # The caller's callback failed, not the model; abort sibling tasks.
                    failures.record_callback(exc)
                elif ordered_results[idx] is None:
                    sc = target_scenarios[idx]
                    logger.error("Scenario %s crashed: %s", sc.id, exc)
                    ordered_results[idx] = ScenarioResult(
                        scenario_id=sc.id,
                        status=ScenarioStatus.FAIL,
                        points=0,
                        summary=f"Unhandled error: {exc}",
                        tool_call_arg_bytes=0,
                        failure_kind=_classify_runtime_error(exc),
                    )
            if failures.aborted:
                for task in pending:
                    task.cancel()
                break
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            drained = await asyncio.gather(*pending, return_exceptions=True)
            for res in drained:
                if (
                    isinstance(res, BaseException)
                    and not isinstance(res, Exception)
                    and not isinstance(res, asyncio.CancelledError)
                ):
                    failures.record_fatal(res)

    failures.raise_if_aborted()

    final_results = _collect_ordered_results(ordered_results, target_scenarios)
    return score_results(
        final_results,
        target_scenarios,
        alpha=alpha,
        weight_by_difficulty=weight_by_difficulty,
        parallel=concurrency,
    )
