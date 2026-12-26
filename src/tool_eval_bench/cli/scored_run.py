"""The inputs of one scored tool-call run, read from the CLI namespace once.

The live, plain, and JSON runners and the resume compatibility check all need
the same values. Before this module each built them from ``args`` by hand, so a
flag could reach the service call but not the resume comparison, or the
reverse. ``ScoredRun`` is now the one place that turns the flags, and the
``args._resume_*``, ``args._request_headers`` and ``args._session_header``
attributes ``dispatch`` leaves on the namespace, into ``run_benchmark`` kwargs
and the resume ``RunSettings``.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from tool_eval_bench.application.decision_audit import decision_judge_config, with_selected_checks
from tool_eval_bench.application.reviewer import resolve_reviewer, reviewer_config
from tool_eval_bench.application.run_config import RunSettings
from tool_eval_bench.domain.models import ChatMessage, RunContext
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.domain.scenarios import ScenarioDefinition

DECISION_JUDGE_API_KEY_ENV = "TOOL_EVAL_DECISION_JUDGE_API_KEY"
DECISION_JUDGE_BASE_URL_ENV = "TOOL_EVAL_DECISION_JUDGE_BASE_URL"
DECISION_JUDGE_MODEL_ENV = "TOOL_EVAL_DECISION_JUDGE_MODEL"


class _UnsetType:
    """Sentinel type distinguishing omitted optional kwargs from explicit ``None``."""


_UNSET = _UnsetType()


class _PerfPlanLike(Protocol):
    @property
    def passes(self) -> Sequence[Any]: ...

    @property
    def stored_preset(self) -> str | None: ...


class _PerfSweepLike(Protocol):
    @property
    def plan(self) -> _PerfPlanLike: ...

    @property
    def incomplete(self) -> bool: ...


if TYPE_CHECKING:

    class _TargetOptionsLike(Protocol):
        @property
        def request_headers(self) -> Mapping[str, str]: ...

        @property
        def session_header(self) -> str | None: ...

        @property
        def reviewer(self) -> ReviewerSettings | None: ...

        @property
        def perf_sweep(self) -> _PerfSweepLike | None: ...


class TargetOptionOverrides(TypedDict):
    """Resolved optional kwargs shared by resume checks and scored runners."""

    extra_headers: Mapping[str, str] | None | _UnsetType
    session_header: str | None | _UnsetType
    reviewer: ReviewerSettings | None | _UnsetType
    perf_sweep: _PerfSweepLike | None | _UnsetType


def target_option_overrides(
    target: _TargetOptionsLike, args: argparse.Namespace
) -> TargetOptionOverrides:
    """Map ``_Target`` fields to explicit overrides or ``_UNSET`` legacy fallbacks."""
    return {
        "extra_headers": (
            target.request_headers
            if target.request_headers or not hasattr(args, "_request_headers")
            else _UNSET
        ),
        "session_header": (
            target.session_header
            if target.session_header is not None or not hasattr(args, "_session_header")
            else _UNSET
        ),
        "reviewer": (
            target.reviewer
            if target.reviewer is not None or not hasattr(args, "_reviewer")
            else _UNSET
        ),
        "perf_sweep": target.perf_sweep if target.perf_sweep is not None else _UNSET,
    }


@dataclass(frozen=True)
class ResumePlan:
    """Resolved checkpoint recovery plan for one invocation."""

    run_id: str | None = None
    prior_results: list[dict[str, Any]] | None = None
    scenarios: list[ScenarioDefinition] | None = None
    remaining_scenarios: list[ScenarioDefinition] | None = None
    allow_running_claim: bool = False


@dataclass(frozen=True)
class JudgeConnection:
    """The decision-judge flags as given; ``None`` on ``ScoredRun`` when none was."""

    base_url: str | None
    model: str | None
    judge_set: str | None
    # Read only with a base URL: the judge key is never sent anywhere else.
    api_key: str | None

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> JudgeConnection | None:
        base_url = getattr(args, "decision_judge_base_url", None)
        model = getattr(args, "decision_judge_model", None)
        judge_set = getattr(args, "decision_judge", None)
        if base_url is None and model is None and judge_set is None:
            return None
        api_key = os.environ.get(DECISION_JUDGE_API_KEY_ENV) if base_url is not None else None
        return cls(base_url=base_url, model=model, judge_set=judge_set, api_key=api_key)

    def service_kwargs(self) -> dict[str, Any]:
        """The service's judge kwargs; empty without a base URL, as the service expects."""
        if self.base_url is None:
            return {}
        return {
            "decision_judge_base_url": self.base_url,
            "decision_judge_model": self.model,
            "decision_judge_api_key": self.api_key,
            "decision_judge": self.judge_set,
        }


@dataclass(frozen=True)
class ScoredRun:
    """Every ``BenchmarkService.run_benchmark`` input except callbacks and perf samples."""

    model: str
    backend: str
    base_url: str
    api_key: str | None
    wire_format: str
    extra_headers: Mapping[str, str] | None
    session_header: str | None
    scenarios: list[ScenarioDefinition]
    temperature: float
    timeout_seconds: float
    max_turns: int
    reference_date: str | None
    seed: int | None
    variant_seed: int | None
    locale: str | None
    concurrency: int
    error_rate: float
    alpha: float
    weight_by_difficulty: bool
    system_prompt: str | None
    extra_params: dict[str, Any] | None
    context_pressure_messages: list[ChatMessage] | None
    context_pressure_config: dict[str, Any] | None
    run_context: RunContext | None
    scenario_packs: list[dict[str, Any]] | None
    resume_run_id: str | None
    resume_prior_results: list[dict[str, Any]] | None
    resume_scenarios: list[ScenarioDefinition] | None
    judge: JudgeConnection | None
    #: The preset of the throughput plan that ran first under ``--perf``:
    #: ``short``, ``long``, or ``custom`` when overrides changed the grid. The
    #: service stores it only if throughput samples actually reach the run.
    perf_preset: str | None = None
    #: The throughput passes of that plan, or None for a single-pass plan.
    perf_passes: list[dict[str, Any]] | None = None
    #: Whether a planned throughput pass was interrupted, failed, or skipped.
    perf_incomplete: bool = False
    probe_engine: bool = True
    #: The reviewer ``dispatch`` left on ``args._reviewer``, or None for a solo run.
    reviewer: ReviewerSettings | None = None

    @classmethod
    def from_args(
        cls,
        args: argparse.Namespace,
        *,
        model: str,
        backend: str,
        base_url: str,
        api_key: str | None,
        wire_format: str,
        scenarios: list[ScenarioDefinition],
        extra_params: dict[str, Any] | None,
        scenario_packs: list[dict[str, Any]] | None,
        context_pressure_messages: list[ChatMessage] | None = None,
        context_pressure_config: dict[str, Any] | None = None,
        run_context: RunContext | None = None,
        resume_scenarios: list[ScenarioDefinition] | None = None,
        extra_headers: Mapping[str, str] | None | _UnsetType = _UNSET,
        session_header: str | None | _UnsetType = _UNSET,
        reviewer: ReviewerSettings | None | _UnsetType = _UNSET,
        resume_plan: ResumePlan | None | _UnsetType = _UNSET,
        perf_sweep: _PerfSweepLike | None | _UnsetType = _UNSET,
    ) -> ScoredRun:
        """Read the run from ``args`` at the moment of the call.

        Call it where the run starts, not earlier: ``dispatch`` scales
        ``args.timeout`` for context pressure and rewrites the resume
        attributes before the run, and both must be seen. Explicit typed
        kwargs take precedence over ``args._*`` compatibility attributes; a
        non-None ``resume_scenarios`` replaces the planned resume protocol.
        """
        resolved_headers = (
            getattr(args, "_request_headers", None)
            if isinstance(extra_headers, _UnsetType)
            else extra_headers
        )
        resolved_session_header = (
            getattr(args, "_session_header", None)
            if isinstance(session_header, _UnsetType)
            else session_header
        )
        resolved_reviewer = (
            getattr(args, "_reviewer", None) if isinstance(reviewer, _UnsetType) else reviewer
        )
        if isinstance(resume_plan, _UnsetType):
            resume_run_id = getattr(args, "_resume_run_id", None)
            resume_prior_results = getattr(args, "_resume_prior_results", None)
            planned_scenarios = getattr(args, "_resume_scenarios", None)
        elif resume_plan is None:
            resume_run_id = None
            resume_prior_results = None
            planned_scenarios = None
        else:
            resume_run_id = resume_plan.run_id
            resume_prior_results = resume_plan.prior_results
            planned_scenarios = resume_plan.scenarios

        return cls(
            model=model,
            backend=backend,
            base_url=base_url,
            api_key=api_key,
            wire_format=wire_format,
            extra_headers=resolved_headers,
            session_header=resolved_session_header,
            scenarios=scenarios,
            temperature=args.temperature,
            timeout_seconds=args.timeout,
            max_turns=args.max_turns,
            reference_date=args.reference_date,
            seed=args.seed,
            variant_seed=getattr(args, "variant_seed", None),
            locale=getattr(args, "locale", None),
            concurrency=args.parallel,
            error_rate=args.error_rate,
            alpha=args.alpha,
            weight_by_difficulty=getattr(args, "weight_by_difficulty", False),
            system_prompt=getattr(args, "system_prompt", None),
            extra_params=extra_params,
            context_pressure_messages=context_pressure_messages,
            context_pressure_config=context_pressure_config,
            run_context=run_context,
            scenario_packs=scenario_packs,
            resume_run_id=resume_run_id,
            resume_prior_results=resume_prior_results,
            resume_scenarios=(
                resume_scenarios if resume_scenarios is not None else planned_scenarios
            ),
            judge=JudgeConnection.from_args(args),
            probe_engine=not getattr(args, "no_probe_engine", False),
            reviewer=resolved_reviewer,
            **_perf_fields(args, perf_sweep=perf_sweep),
        )

    @property
    def audits_answers(self) -> bool:
        """Whether a decision judge runs, so the runner should attach an audit callback."""
        return self.judge is not None and self.judge.base_url is not None

    def later_trial(self) -> ScoredRun:
        """The request for trials 2..N: a new run of the complete protocol.

        Trial 1 of a resumed run finalizes the resumed ID, and a completed run
        is immutable. Later trials therefore run every scenario under their
        own run IDs instead of reusing the resume plan.
        """
        if self.resume_run_id is None:
            return self
        return replace(
            self,
            scenarios=self.resume_scenarios or self.scenarios,
            resume_run_id=None,
            resume_prior_results=None,
            resume_scenarios=None,
        )

    def service_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``run_benchmark``, without callbacks or perf samples.

        The judge kwargs are present only when a judge base URL is configured.
        """
        return {
            "model": self.model,
            "backend": self.backend,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "scenarios": self.scenarios,
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
            "max_turns": self.max_turns,
            "reference_date": self.reference_date,
            "system_prompt": self.system_prompt,
            "variant_seed": self.variant_seed,
            "locale": self.locale,
            "seed": self.seed,
            "concurrency": self.concurrency,
            "error_rate": self.error_rate,
            "alpha": self.alpha,
            "extra_params": self.extra_params,
            "context_pressure_messages": self.context_pressure_messages,
            "context_pressure_config": self.context_pressure_config,
            "run_context": self.run_context,
            "weight_by_difficulty": self.weight_by_difficulty,
            "resume_run_id": self.resume_run_id,
            "resume_prior_results": self.resume_prior_results,
            "resume_scenarios": self.resume_scenarios,
            "scenario_packs": self.scenario_packs,
            "wire_format": self.wire_format,
            "extra_headers": self.extra_headers,
            "session_header": self.session_header,
            "perf_preset": self.perf_preset,
            "perf_passes": self.perf_passes,
            "perf_incomplete": self.perf_incomplete,
            "probe_engine": self.probe_engine,
            "reviewer": self.reviewer,
            **(self.judge.service_kwargs() if self.judge is not None else {}),
        }

    def config_scenarios(self) -> list[ScenarioDefinition]:
        """The scenarios the service records in the run config.

        A resumed run records its complete original protocol, not the rerun
        subset, with the run's variants applied, exactly as the service does.
        """
        from tool_eval_bench.evals.variants import prepare_scenarios

        return prepare_scenarios(
            self.resume_scenarios or self.scenarios,
            variant_seed=self.variant_seed,
            locale=self.locale,
        )

    def run_settings(self) -> RunSettings:
        """The persisted-config view of this run; resume compares it with the stored one."""
        judge_config = None
        if self.judge is not None:
            # Validates as the service does, so an incomplete judge still raises.
            judge_config = decision_judge_config(
                self.judge.base_url, self.judge.model, judge_set=self.judge.judge_set
            )
        return RunSettings(
            model=self.model,
            backend=self.backend,
            base_url=self.base_url,
            temperature=self.temperature,
            timeout_seconds=self.timeout_seconds,
            max_turns=self.max_turns,
            seed=self.seed,
            reference_date=self.reference_date,
            concurrency=self.concurrency,
            error_rate=self.error_rate,
            alpha=self.alpha,
            extra_params=self.extra_params,
            context_pressure_config=self.context_pressure_config,
            weight_by_difficulty=self.weight_by_difficulty,
            system_prompt=self.system_prompt,
            decision_judge=(
                with_selected_checks(judge_config, self.config_scenarios())
                if judge_config is not None
                else None
            ),
            wire_format=self.wire_format,
            reviewer=self._stored_reviewer(),
        )

    def _stored_reviewer(self) -> dict[str, Any] | None:
        """The reviewer block the service will store, resolved the way it resolves it."""
        if self.reviewer is None:
            return None
        return reviewer_config(
            resolve_reviewer(
                self.reviewer,
                base_url=self.base_url,
                api_key=self.api_key,
                wire_format=self.wire_format,
                extra_headers=self.extra_headers,
                session_header=self.session_header,
                temperature=self.temperature,
                timeout_seconds=self.timeout_seconds,
                seed=self.seed,
                extra_params=self.extra_params,
            )
        )


def _perf_fields(
    args: argparse.Namespace, *, perf_sweep: _PerfSweepLike | None | _UnsetType = _UNSET
) -> dict[str, Any]:
    """The throughput plan fields of a ``--perf`` run, or none without ``--perf``.

    ``dispatch`` stashes the plan that actually ran as ``args._perf_*`` and on
    ``target.perf_sweep``, so a run whose overrides changed the grid records
    ``custom`` rather than the flag. Before the throughput mode runs,
    ``--perf-preset`` stands in.
    """
    if not getattr(args, "perf", False):
        return {}
    if isinstance(perf_sweep, _UnsetType):
        return {
            "perf_preset": getattr(args, "_perf_preset", getattr(args, "perf_preset", None)),
            "perf_passes": getattr(args, "_perf_passes", None),
            "perf_incomplete": bool(getattr(args, "_perf_incomplete", False)),
        }
    if perf_sweep is None:
        return {
            "perf_preset": getattr(args, "perf_preset", None),
            "perf_passes": None,
            "perf_incomplete": False,
        }
    passes = (
        [p.to_config() for p in perf_sweep.plan.passes]
        if len(perf_sweep.plan.passes) >= 2
        else None
    )
    return {
        "perf_preset": perf_sweep.plan.stored_preset,
        "perf_passes": passes,
        "perf_incomplete": perf_sweep.incomplete,
    }
