"""Scenario preset resolution, schema generation, and background run management."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import TracebackType

from tool_eval_bench.adapters.wire_format import resolve_wire_format
from tool_eval_bench.application.leaderboard import shorten_model_name
from tool_eval_bench.application.resume import plan_stored_resume
from tool_eval_bench.application.reviewer import (
    reject_held_out,
    resolve_reviewer,
    reviewer_config,
    validate_reviewer,
)
from tool_eval_bench.application.run_config import RunSettings, build_run_config
from tool_eval_bench.application.run_context import build_run_context, identify_backend
from tool_eval_bench.application.run_queries import get_run, resume_state
from tool_eval_bench.application.scenarios import resolve_scenarios
from tool_eval_bench.application.service import (
    BenchmarkService,
    await_shielded_task,
    open_benchmark_service,
    validate_run_parameters,
)
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RUN_STATUS_INTERRUPTED,
    RUN_STATUS_RUNNING,
)
from tool_eval_bench.domain.redaction import redact_urls
from tool_eval_bench.domain.review import (
    DEFAULT_REVIEW_MAX_ROUNDS,
    DEFAULT_REVIEW_SCOPE,
    ReviewerSettings,
)
from tool_eval_bench.domain.scenarios import CATEGORY_LABELS, Category, ScenarioDefinition
from tool_eval_bench.schema import ARGS_SCHEMA, get_schema
from tool_eval_bench.utils.ids import build_run_id
from tool_eval_bench.utils.system_prompt import normalize_system_prompt
from tool_eval_bench.utils.urls import is_same_origin, validate_http_url
from tool_eval_bench.web.live import LiveRunHub, LiveRunSession, SessionPhase
from tool_eval_bench.web.probe import restore_env_base_url, sanitize_default_base_url
from tool_eval_bench.web.sanitize import sanitize_result, stored_held_out_ids

logger = logging.getLogger(__name__)

_DEFAULT_MAX_TURNS = 8
_DEFAULT_ALPHA = 0.7
# Matches the Launch & Live form's upper bound so web clients cannot spawn unbounded tasks.
_MAX_CONCURRENCY = 32
_VALID_PRESETS = frozenset({"short", "standard", "hardmode", "hardmode_only", "custom"})
_REVIEWER_FIELDS = frozenset(
    {
        "reviewer_base_url",
        "reviewer_model",
        "reviewer_api_key",
        "reviewer_scope",
        "reviewer_max_rounds",
        "reviewer_temperature",
    }
)


class RunConflict(Exception):
    """The request conflicts with the run's current state (HTTP 409)."""


def build_launcher_schema(redact_url: bool = False) -> dict[str, Any]:
    """Return presets, categories, scenarios, backends, and CLI argument schema."""
    from tool_eval_bench.evals.scenarios import (
        ALL_SCENARIOS,
        ALL_SCENARIOS_WITH_HARDMODE,
        HARDMODE_SCENARIOS,
        SCENARIOS,
    )

    cat_counts: dict[str, int] = {}
    for sc in ALL_SCENARIOS_WITH_HARDMODE:
        cat_counts[sc.category.value] = cat_counts.get(sc.category.value, 0) + 1

    preset_defs = (
        ("short", f"Core 15 (--short · {len(SCENARIOS)} scenarios)", len(SCENARIOS)),
        ("standard", f"Standard Suite ({len(ALL_SCENARIOS)} scenarios)", len(ALL_SCENARIOS)),
        (
            "hardmode",
            f"Standard + Hard Mode ({len(ALL_SCENARIOS_WITH_HARDMODE)} scenarios)",
            len(ALL_SCENARIOS_WITH_HARDMODE),
        ),
        (
            "hardmode_only",
            f"Hard Mode Only (Category P · {len(HARDMODE_SCENARIOS)} scenarios)",
            len(HARDMODE_SCENARIOS),
        ),
        ("custom", "Custom Categories or Scenario IDs", None),
    )
    return {
        "schema": get_schema(),
        "args": ARGS_SCHEMA,
        "backends": list(BACKEND_LABELS),
        "wire_formats": ["auto", "openai", "gemini", "anthropic"],
        "presets": [{"id": pid, "label": lbl, "count": cnt} for pid, lbl, cnt in preset_defs],
        "categories": [
            {
                "id": cat.value,
                "label": CATEGORY_LABELS.get(cat, cat.value),
                "count": cat_counts.get(cat.value, 0),
                "hardmode": cat == Category.P,
            }
            for cat in Category
        ],
        "scenarios": [
            {
                "id": sc.id,
                "title": sc.title,
                "category": sc.category.value,
                "difficulty": sc.difficulty,
                "hardmode": sc.category == Category.P,
            }
            for sc in ALL_SCENARIOS_WITH_HARDMODE
        ],
        "defaults": {
            "base_url": sanitize_default_base_url(
                os.getenv("TOOL_EVAL_BASE_URL"), redact=redact_url
            ),
            "model": os.getenv("TOOL_EVAL_MODEL") or "",
            "backend": os.getenv("TOOL_EVAL_BACKEND") or "unknown",
            "temperature": 0.0,
            "timeout_seconds": DEFAULT_REQUEST_TIMEOUT_SECONDS,
            "max_turns": _DEFAULT_MAX_TURNS,
            "concurrency": 1,
            "error_rate": 0.0,
            "alpha": _DEFAULT_ALPHA,
        },
    }


def _number(
    payload: Mapping[str, Any],
    key: str,
    default: float,
    *,
    minimum: float | None = None,
    exclusive_minimum: bool = False,
    maximum: float | None = None,
) -> float:
    """Read a finite number from the request, raising ValueError with the field name."""
    raw = payload.get(key)
    if raw is None or raw == "":
        # float(): an int default would reach _integer's is_integer(), which
        # int only gained in Python 3.12.
        return float(default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"{key} must be a number")
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{key} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    if minimum is not None and (value <= minimum if exclusive_minimum else value < minimum):
        relation = "greater than" if exclusive_minimum else "at least"
        raise ValueError(f"{key} must be {relation} {minimum:g}, got {value:g}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{key} must be at most {maximum:g}, got {value:g}")
    return value


def _integer(
    payload: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Read a whole number from the request, raising ValueError with the field name."""
    value = _number(payload, key, default, minimum=minimum, maximum=maximum)
    if not value.is_integer():
        raise ValueError(f"{key} must be a whole number, got {value:g}")
    return int(value)


def _optional_text(payload: Mapping[str, Any], key: str) -> str | None:
    raw = payload.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{key} must be a string")
    return raw.strip() or None


def _boolean(payload: Mapping[str, Any], key: str, default: bool = False) -> bool:
    """Read a boolean flag from the request, rejecting non-boolean values."""
    raw = payload.get(key)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ValueError(f"{key} must be a boolean")
    return raw


def _api_key(payload: Mapping[str, Any]) -> str | None:
    """The caller's key, else ``TOOL_EVAL_API_KEY``, matching the CLI's precedence."""
    return _optional_text(payload, "api_key") or os.getenv("TOOL_EVAL_API_KEY") or None


def _resolve_base_url(payload: Mapping[str, Any], *, missing_message: str) -> str:
    submitted = _optional_text(payload, "base_url") or ""
    base_url = (
        restore_env_base_url(submitted)
        if submitted
        else (os.getenv("TOOL_EVAL_BASE_URL") or "").strip()
    )
    if not base_url:
        raise ValueError(missing_message)
    validate_http_url(base_url, what="base_url")
    return base_url


def _reviewer_from_payload(
    payload: Mapping[str, Any], *, base_url: str, api_key: str | None
) -> ReviewerSettings | None:
    """The reviewer a launch request asks for, or None for a solo run.

    ``reviewer_model`` enables it; ``reviewer_base_url`` defaults to the
    benchmarked server. The run's key travels only to the same origin; a
    reviewer elsewhere authenticates with ``reviewer_api_key`` alone.
    """
    given = {str(key) for key in payload if str(key).startswith("reviewer")}
    unknown = sorted(given - _REVIEWER_FIELDS)
    if unknown:
        raise ValueError(f"Unknown reviewer field(s): {', '.join(unknown)}")
    model = _optional_text(payload, "reviewer_model")
    url = _optional_text(payload, "reviewer_base_url")
    if model is None:
        if any(payload.get(key) not in (None, "") for key in given):
            raise ValueError("reviewer_model is required to run with a reviewer")
        return None
    if url is not None:
        validate_http_url(url, what="reviewer_base_url")
    own_key = _optional_text(payload, "reviewer_api_key")
    shared = url is None or is_same_origin(url, base_url)
    raw_temperature = payload.get("reviewer_temperature")
    settings = ReviewerSettings(
        model=model,
        base_url=url,
        api_key=own_key or (api_key if shared else None),
        scope=_optional_text(payload, "reviewer_scope") or DEFAULT_REVIEW_SCOPE,
        max_rounds=_integer(payload, "reviewer_max_rounds", DEFAULT_REVIEW_MAX_ROUNDS, minimum=1),
        temperature=(
            None
            if raw_temperature in (None, "")
            else _number(payload, "reviewer_temperature", 0.0, minimum=0.0)
        ),
    )
    validate_reviewer(settings)
    return settings


def _resolve_launcher_scenarios(
    payload: Mapping[str, Any],
) -> tuple[list[ScenarioDefinition], list[dict[str, Any]] | None, frozenset[str]]:
    """Resolve scenarios from a launch request payload."""
    if "scenario_pack" in payload or "pack_only" in payload:
        raise ValueError(
            "Held-out scenario packs are only supported from the CLI (--scenario-pack)"
        )
    raw_preset = payload.get("preset")
    if raw_preset is None or raw_preset == "":
        preset = "short"
    elif not isinstance(raw_preset, str):
        raise ValueError("preset must be a string")
    else:
        preset = raw_preset.strip().lower()
    if preset not in _VALID_PRESETS:
        raise ValueError(
            f"Unsupported preset {raw_preset!r}. Choose from: {', '.join(sorted(_VALID_PRESETS))}"
        )
    raw_categories = payload.get("categories")
    if raw_categories is None:
        categories = None
    elif not isinstance(raw_categories, list) or not all(
        isinstance(c, str) for c in raw_categories
    ):
        raise ValueError("categories must be a list of strings")
    else:
        categories = [c.strip().upper() for c in raw_categories if c.strip()]
    raw_scenarios = payload.get("scenarios")
    if raw_scenarios is None:
        scenarios_list = None
    elif isinstance(raw_scenarios, str):
        scenarios_list = [
            s.strip().upper() for s in raw_scenarios.replace(",", " ").split() if s.strip()
        ]
    elif isinstance(raw_scenarios, list) and all(isinstance(s, str) for s in raw_scenarios):
        scenarios_list = [s.strip().upper() for s in raw_scenarios if s.strip()]
    else:
        raise ValueError("scenarios must be a string or list of strings")
    hardmode_flag = _boolean(payload, "hardmode", False)

    resolved = resolve_scenarios(
        short=preset == "short",
        hardmode=preset == "hardmode"
        or hardmode_flag
        or (categories is not None and "P" in categories),
        hardmode_only=preset == "hardmode_only",
        scenarios=scenarios_list or None,
        categories=categories or None,
    )
    if not resolved:
        raise ValueError("No scenarios matched the selected filters")
    return resolved, None, frozenset()


async def _safe_get_run(run_id: str) -> dict[str, Any] | None:
    """Read stored run metadata without letting cancellation abort or exceptions propagate."""
    try:
        task = asyncio.create_task(asyncio.to_thread(get_run, run_id, include_traces=False))
        await await_shielded_task(task)
        return task.result()
    except Exception:  # noqa: BLE001
        return None


async def _exit_cm(
    cm: contextlib.AbstractContextManager[BenchmarkService],
    exc_type: type[BaseException] | None = None,
    exc_val: BaseException | None = None,
    exc_tb: TracebackType | None = None,
) -> bool:
    """Exit *cm* in a worker thread without letting cancellation abort cleanup."""
    exit_task = asyncio.create_task(asyncio.to_thread(cm.__exit__, exc_type, exc_val, exc_tb))
    cancelled = await await_shielded_task(exit_task)
    exc = None if exit_task.cancelled() else exit_task.exception()
    if exc is not None:
        raise exc
    return cancelled


@contextlib.asynccontextmanager
async def _open_service_async(output_dir: str | None) -> AsyncIterator[BenchmarkService]:
    """Open and close ``BenchmarkService`` off the event loop.

    ``RunRepository`` opens SQLite with ``check_same_thread=False`` and guards
    access with an internal lock and single-thread writer pool, so running WAL
    setup and connection close in a worker thread is safe and avoids stalling
    uvicorn's event loop.
    """
    cm = open_benchmark_service(output_dir=output_dir)
    enter_task = asyncio.create_task(asyncio.to_thread(cm.__enter__))
    entered = False
    exc_type: type[BaseException] | None = None
    exc_val: BaseException | None = None
    exc_tb: TracebackType | None = None
    try:
        service = await asyncio.shield(enter_task)
        entered = True
        yield service
    except BaseException as exc:
        if entered:
            exc_type = type(exc)
            exc_val = exc
            exc_tb = exc.__traceback__
        raise
    finally:
        if not entered:
            with contextlib.suppress(BaseException):
                await await_shielded_task(enter_task)
                if not enter_task.cancelled() and enter_task.exception() is None:
                    await _exit_cm(cm)
        else:
            exit_cancelled = await _exit_cm(cm, exc_type, exc_val, exc_tb)
            if exit_cancelled and exc_val is None:
                raise asyncio.CancelledError


async def _finalize_stopped_session(
    hub: LiveRunHub,
    run_id: str,
    reason: str,
    *,
    run_data: Mapping[str, Any] | None = None,
) -> bool:
    """Mark *run_id* complete if it already persisted completion, else interrupted."""
    if run_data is not None:
        hub.mark_complete(run_id, run_data)
        return True
    stored = await _safe_get_run(run_id)
    if stored is not None and stored.get("status") == "completed":
        hub.mark_complete(run_id, stored)
        return True
    hub.mark_interrupted(run_id, reason, persisted=stored is not None)
    return False


def _start_task(
    hub: LiveRunHub,
    session: LiveRunSession,
    output_dir: str | None,
    run_kwargs: dict[str, Any],
) -> None:
    """Run the benchmark in the background and report its end to the hub."""
    run_id = session.run_id
    callbacks = hub.make_callbacks(session)

    async def _execute() -> None:
        run_data: dict[str, Any] | None = None
        try:
            async with _open_service_async(output_dir) as service:
                run_data = await service.run_benchmark(**run_kwargs, **callbacks)
        except asyncio.CancelledError:
            await _finalize_stopped_session(hub, run_id, "stopped by user", run_data=run_data)
            raise
        except Exception as exc:  # noqa: BLE001
            reason = redact_urls(str(exc)) or type(exc).__name__
            if not await _finalize_stopped_session(hub, run_id, reason, run_data=run_data):
                logger.warning("Web benchmark run %s failed: %s", run_id, reason)
            return
        hub.mark_complete(run_id, run_data)

    def _on_done(done_task: asyncio.Task[Any]) -> None:
        if session.is_terminal:
            return
        if done_task.cancelled():
            hub.mark_interrupted(run_id, "stopped by user", persisted=session.persisted)
            return
        exc = done_task.exception()
        reason = redact_urls(str(exc)) or type(exc).__name__ if exc is not None else "interrupted"
        hub.mark_interrupted(run_id, reason, persisted=session.persisted)

    task = asyncio.create_task(_execute(), name=f"web-run-{run_id}")
    task.add_done_callback(_on_done)
    session.attach_task(task)


def _start_run_session(
    hub: LiveRunHub,
    *,
    run_id: str,
    settings: RunSettings,
    api_key: str | None,
    scenarios: list[ScenarioDefinition],
    total: int,
    output_dir: str | None,
    run_context: Any,
    reviewer: ReviewerSettings | None,
    held_out: frozenset[str] = frozenset(),
    preserved: list[dict[str, Any]] | None = None,
    persisted: bool = True,
    scenario_packs: list[dict[str, Any]] | None = None,
    resume_prior_results: list[dict[str, Any]] | None = None,
    resume_scenarios: list[ScenarioDefinition] | None = None,
    extra_response: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Register a live hub session, start the background benchmark task, and build the 202 payload."""
    reviewer_model = reviewer.model if reviewer is not None else None
    session = hub.register(
        run_id,
        model=settings.model,
        backend=settings.backend,
        total=total,
        held_out=held_out,
        preserved=preserved,
        reviewer_model=reviewer_model,
        persisted=persisted,
    )
    run_kwargs: dict[str, Any] = {
        "reviewer": reviewer,
        "model": settings.model,
        "backend": settings.backend,
        "base_url": settings.base_url,
        "api_key": api_key,
        "scenarios": scenarios,
        "temperature": settings.temperature,
        "timeout_seconds": settings.timeout_seconds,
        "max_turns": settings.max_turns,
        "seed": settings.seed,
        "reference_date": settings.reference_date,
        "concurrency": settings.concurrency,
        "error_rate": settings.error_rate,
        "alpha": settings.alpha,
        "extra_params": settings.extra_params,
        "weight_by_difficulty": settings.weight_by_difficulty,
        "run_context": run_context,
        "resume_run_id": run_id,
        "wire_format": settings.wire_format,
        "system_prompt": settings.system_prompt,
    }
    if scenario_packs is not None:
        run_kwargs["scenario_packs"] = scenario_packs
    if resume_prior_results is not None:
        run_kwargs["resume_prior_results"] = resume_prior_results
    if resume_scenarios is not None:
        run_kwargs["resume_scenarios"] = resume_scenarios
    _start_task(hub, session, output_dir, run_kwargs)
    response: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "model": settings.model,
        "display_model": shorten_model_name(settings.model),
        "reviewer_model": reviewer_model,
        "display_reviewer_model": (shorten_model_name(reviewer_model) if reviewer_model else None),
        "backend": settings.backend,
        "total_scenarios": total,
    }
    if extra_response:
        response.update(extra_response)
    return response


async def _build_web_run_context(
    settings: RunSettings,
    *,
    api_key: str | None,
    scenario_selector: str,
    label: str | None,
    session_id: str | None = None,
) -> Any:
    ctx = await build_run_context(
        model=settings.model,
        backend=settings.backend,
        base_url=settings.base_url,
        api_key=api_key,
        temperature=settings.temperature,
        max_turns=settings.max_turns,
        timeout_seconds=settings.timeout_seconds,
        seed=settings.seed,
        scenario_selector=scenario_selector,
        trials=1,
        parallel=settings.concurrency,
        error_rate=settings.error_rate,
        extra_params=settings.extra_params,
        system_prompt=settings.system_prompt,
        label=label,
        probe_engine=False,
    )
    if ctx is not None and session_id:
        ctx = replace(ctx, session_id=session_id)
    return ctx


def _ensure_resumable_session(
    hub: LiveRunHub, run_id: str, *, allowed_statuses: frozenset[str]
) -> None:
    session = hub.get(run_id)
    if session is None:
        return
    if session.is_live:
        raise RunConflict("This run is already running in this server")
    if session.status not in allowed_statuses:
        raise RunConflict(f"Only interrupted runs can be resumed; this run is {session.status}")


async def launch_web_run(
    hub: LiveRunHub,
    payload: Mapping[str, Any],
    *,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Validate a run request, claim a run ID, and start the benchmark in the background."""
    base_url = _resolve_base_url(payload, missing_message="base_url is required")
    model = _optional_text(payload, "model") or (os.getenv("TOOL_EVAL_MODEL") or "").strip()
    if not model:
        raise ValueError("model is required")

    api_key = _api_key(payload)
    wire_format = resolve_wire_format(
        (_optional_text(payload, "wire_format") or "auto").lower(), base_url
    )
    reviewer = _reviewer_from_payload(payload, base_url=base_url, api_key=api_key)

    backend_raw = (_optional_text(payload, "backend") or "unknown").lower()
    if backend_raw not in ACCEPTED_BACKEND_LABELS:
        raise ValueError(
            f"Unsupported backend {payload.get('backend')!r}. "
            f"Choose from: {', '.join(BACKEND_LABELS)}"
        )
    temperature = _number(payload, "temperature", 0.0, minimum=0.0)
    timeout_seconds = _number(
        payload,
        "timeout_seconds",
        DEFAULT_REQUEST_TIMEOUT_SECONDS,
        minimum=0.0,
        exclusive_minimum=True,
    )
    max_turns = _integer(payload, "max_turns", _DEFAULT_MAX_TURNS, minimum=1)
    concurrency = _integer(payload, "concurrency", 1, minimum=1, maximum=_MAX_CONCURRENCY)
    error_rate = _number(payload, "error_rate", 0.0)
    alpha = _number(payload, "alpha", _DEFAULT_ALPHA)
    seed_raw = payload.get("seed")
    seed = None if seed_raw in (None, "") else _integer(payload, "seed", 0)
    weight_by_difficulty = _boolean(payload, "weight_by_difficulty", False)
    label = _optional_text(payload, "label")
    system_prompt_raw = _optional_text(payload, "system_prompt")
    system_prompt = normalize_system_prompt(system_prompt_raw) if system_prompt_raw else None

    validate_run_parameters(max_turns=max_turns, error_rate=error_rate, alpha=alpha)
    scenarios, scenario_packs, held_out = _resolve_launcher_scenarios(payload)
    stored_reviewer = None
    if reviewer is not None:
        # Before the run is registered: a refused reviewer leaves nothing behind.
        reject_held_out(scenarios)
        stored_reviewer = reviewer_config(
            resolve_reviewer(
                reviewer,
                base_url=base_url,
                api_key=api_key,
                wire_format=wire_format,
                extra_headers=None,
                session_header=None,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                seed=seed,
                extra_params=None,
            )
        )

    detection = await identify_backend(
        backend_raw if backend_raw and backend_raw != "unknown" else None,
        base_url=base_url,
        api_key=api_key,
        wire_format=wire_format,
        probe=False,
        fallback=backend_raw or "unknown",
    )
    settings = RunSettings(
        model=model,
        backend=detection.backend,
        base_url=base_url,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        max_turns=max_turns,
        seed=seed,
        reference_date=None,
        concurrency=concurrency,
        error_rate=error_rate,
        alpha=alpha,
        extra_params=None,
        context_pressure_config=None,
        weight_by_difficulty=weight_by_difficulty,
        system_prompt=system_prompt,
        decision_judge=None,
        wire_format=wire_format,
        reviewer=stored_reviewer,
    )
    run_context = await _build_web_run_context(
        settings, api_key=api_key, scenario_selector=f"web ({len(scenarios)})", label=label
    )
    metadata = run_context.to_dict() if run_context is not None else {}
    run_config = build_run_config(
        settings, scenarios=scenarios, metadata=metadata, scenario_packs=scenario_packs
    )
    # Claimed here so the browser can subscribe before the first scenario
    # starts; the service reuses it through resume_run_id.
    return _start_run_session(
        hub,
        run_id=build_run_id(run_config),
        settings=settings,
        api_key=api_key,
        scenarios=scenarios,
        total=len(scenarios),
        output_dir=output_dir,
        run_context=run_context,
        reviewer=reviewer,
        held_out=held_out,
        persisted=False,
        scenario_packs=scenario_packs,
    )


async def stop_web_run(hub: LiveRunHub, run_id: str) -> dict[str, Any]:
    """Cancel a benchmark this server launched.

    A run started by another process cannot be stopped from here: rewriting its
    row would not stop the process, which would later overwrite the change.
    """
    session = hub.get(run_id)
    if (
        session is not None
        and session.task is not None
        and (session.is_live or session.phase is SessionPhase.STOPPING)
    ):
        if session.request_stop():
            session.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await session.task
        if session.phase is SessionPhase.COMPLETED:
            raise RunConflict(f"Run '{run_id}' is completed, not running")
        if not session.is_terminal and await _finalize_stopped_session(
            hub, run_id, "stopped by user"
        ):
            raise RunConflict(f"Run '{run_id}' is completed, not running")
        return {"run_id": run_id, "status": RUN_STATUS_INTERRUPTED}

    if hub.is_resuming(run_id):
        raise RunConflict(f"Run '{run_id}' is currently resuming in this server")
    if session is not None:
        if session.phase is SessionPhase.STOPPING:
            raise RunConflict(f"Run '{run_id}' is already stopping in this server")
        if session.is_terminal:
            raise RunConflict(f"Run '{run_id}' is {session.status}, not running")
        raise RunConflict(f"Run '{run_id}' is {session.phase.value} in this server")

    run = await asyncio.to_thread(get_run, run_id, include_traces=False)
    if run is None:
        raise KeyError(run_id)
    status = run.get("status") or "completed"
    if status == RUN_STATUS_RUNNING:
        raise RunConflict(
            "This run was started by another process, so it can only be stopped there "
            "(Ctrl+C in its terminal)."
        )
    raise RunConflict(f"Run '{run_id}' is {status}, not running")


async def resume_web_run(
    hub: LiveRunHub,
    run_id: str,
    payload: Mapping[str, Any] | None = None,
    *,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Resume an interrupted tool-call run from its saved SQLite checkpoints.

    Only runs marked ``interrupted`` qualify. A ``running`` row may belong to a
    live process, and a second writer would corrupt it; the CLI can resume one
    whose process is gone. The conditions come from the stored config and must
    pass the same compatibility check the CLI applies.
    """
    if not hub.claim_resume(run_id):
        if hub.is_deleting(run_id):
            raise RunConflict("This run is currently being deleted")
        raise RunConflict("This run is already running in this server")

    try:
        return await _resume_claimed_run(hub, run_id, payload, output_dir=output_dir)
    finally:
        hub.release_resume(run_id)


async def _resume_claimed_run(
    hub: LiveRunHub,
    run_id: str,
    payload: Mapping[str, Any] | None,
    *,
    output_dir: str | None,
) -> dict[str, Any]:
    loaded = await asyncio.to_thread(resume_state, run_id)
    if loaded is None:
        raise KeyError(run_id)
    prev_run, checkpoints = loaded

    _ensure_resumable_session(
        hub, run_id, allowed_statuses=frozenset({RUN_STATUS_INTERRUPTED, RUN_STATUS_RUNNING})
    )
    status = prev_run.get("status") or "completed"
    if status == RUN_STATUS_RUNNING:
        raise RunConflict(
            "This run is still marked running and may belong to a live process. If that "
            f"process is gone, resume it from the CLI: tool-eval-bench resume {run_id}"
        )
    if status != RUN_STATUS_INTERRUPTED:
        raise RunConflict(f"Only interrupted runs can be resumed; this run is {status}")
    if prev_run.get("run_type", "tool_eval") != "tool_eval":
        raise ValueError("Only tool_eval runs can be resumed")

    payload = payload or {}
    base_url = _resolve_base_url(
        payload,
        missing_message=(
            "base_url is required: the stored URL is redacted, so enter the endpoint "
            "in the launcher or set TOOL_EVAL_BASE_URL"
        ),
    )
    wire_format = _optional_text(payload, "wire_format") or "auto"
    reviewer_url = _optional_text(payload, "reviewer_base_url")
    if reviewer_url is not None:
        validate_http_url(reviewer_url, what="reviewer_base_url")
    plan = plan_stored_resume(
        prev_run,
        checkpoints,
        base_url=base_url,
        wire_format=wire_format,
        reviewer_base_url=reviewer_url,
    )
    settings = plan.settings
    api_key = _api_key(payload)
    reviewer = plan.reviewer
    if reviewer is not None:
        # The stored block holds no key: the reviewer's own, else the run's on
        # the same origin only.
        shared = reviewer_url is None or is_same_origin(reviewer_url, base_url)
        own_key = _optional_text(payload, "reviewer_api_key")
        reviewer = replace(reviewer, api_key=own_key or (api_key if shared else None))
    held_out = stored_held_out_ids(prev_run)
    prev_meta = prev_run.get("metadata")
    prev_cfg = prev_run.get("config")
    meta_map = prev_meta if isinstance(prev_meta, Mapping) else {}
    cfg_map = prev_cfg if isinstance(prev_cfg, Mapping) else {}
    prior_label = meta_map.get("label") or cfg_map.get("label")
    prior_selector = meta_map.get("scenario_selector") or f"web ({len(plan.scenarios)})"
    prior_session_id = prev_run.get("session_id") or meta_map.get("session_id")
    run_context = await _build_web_run_context(
        settings,
        api_key=api_key,
        scenario_selector=str(prior_selector),
        label=str(prior_label) if prior_label else None,
        session_id=prior_session_id if isinstance(prior_session_id, str) else None,
    )

    _ensure_resumable_session(hub, run_id, allowed_statuses=frozenset({RUN_STATUS_INTERRUPTED}))

    return _start_run_session(
        hub,
        run_id=run_id,
        settings=settings,
        api_key=api_key,
        scenarios=plan.remaining,
        total=len(plan.scenarios),
        output_dir=output_dir,
        run_context=run_context,
        reviewer=reviewer,
        held_out=held_out,
        preserved=[sanitize_result(result, held_out) for result in plan.reusable],
        resume_prior_results=plan.reusable,
        resume_scenarios=plan.scenarios,
        extra_response={
            "preserved_scenarios": len(plan.reusable),
            "remaining_scenarios": len(plan.remaining),
        },
    )
