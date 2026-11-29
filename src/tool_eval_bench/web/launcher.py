"""Endpoint probing, scenario preset resolution, and background run management for the web UI."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import os
from collections.abc import AsyncIterator, Awaitable, Mapping
from dataclasses import replace
from typing import Any, TypeVar

import httpx

from tool_eval_bench.adapters.wire_format import resolve_wire_format
from tool_eval_bench.application.resume import plan_stored_resume
from tool_eval_bench.application.reviewer import (
    mask_credentials_in_adapter_logs,
    reject_held_out,
    resolve_reviewer,
    reviewer_config,
    reviewer_origin,
    validate_reviewer,
)
from tool_eval_bench.application.run_config import RunSettings, build_run_config
from tool_eval_bench.application.run_context import build_run_context, identify_backend
from tool_eval_bench.application.run_queries import get_run, resume_state
from tool_eval_bench.application.service import (
    BenchmarkService,
    open_benchmark_service,
    validate_run_parameters,
)
from tool_eval_bench.cli.commands import resolve_scenarios
from tool_eval_bench.cli.model_probe import _models_request
from tool_eval_bench.cli.server import _discover_async
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RUN_STATUS_INTERRUPTED,
    RUN_STATUS_RUNNING,
)
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.domain.review import (
    DEFAULT_REVIEW_MAX_ROUNDS,
    DEFAULT_REVIEW_SCOPE,
    ReviewerSettings,
)
from tool_eval_bench.domain.scenarios import (
    CATEGORY_LABELS,
    Category,
    ScenarioDefinition,
)
from tool_eval_bench.evals.scenarios import (
    ALL_SCENARIOS,
    ALL_SCENARIOS_WITH_HARDMODE,
    HARDMODE_SCENARIOS,
    SCENARIOS,
)
from tool_eval_bench.runner.review import (
    credential_values,
    path_credential_values,
    scrub,
    url_credential_values,
)
from tool_eval_bench.schema import ARGS_SCHEMA, get_schema
from tool_eval_bench.utils.ids import build_run_id
from tool_eval_bench.utils.system_prompt import normalize_system_prompt
from tool_eval_bench.utils.urls import is_same_origin, root_endpoint_url, validate_http_url
from tool_eval_bench.web.live import LiveRunHub, LiveRunSession
from tool_eval_bench.web.sanitize import sanitize_result, stored_held_out_ids

logger = logging.getLogger(__name__)

_DEFAULT_MAX_TURNS = 8
_DEFAULT_ALPHA = 0.7
# Matches the Launch & Live form's upper bound so web clients cannot spawn unbounded tasks.
_MAX_CONCURRENCY = 32


class RunConflict(Exception):
    """The request conflicts with the run's current state (HTTP 409)."""


def build_launcher_schema() -> dict[str, Any]:
    """Return presets, categories, scenarios, backends, and CLI argument schema."""
    cat_counts: dict[str, int] = {}
    for sc in ALL_SCENARIOS_WITH_HARDMODE:
        cat_counts[sc.category.value] = cat_counts.get(sc.category.value, 0) + 1

    return {
        "schema": get_schema(),
        "args": ARGS_SCHEMA,
        "backends": list(BACKEND_LABELS),
        "wire_formats": ["auto", "openai", "gemini", "anthropic"],
        "presets": [
            {
                "id": "short",
                "label": f"Core 15 (--short · {len(SCENARIOS)} scenarios)",
                "count": len(SCENARIOS),
            },
            {
                "id": "standard",
                "label": f"Standard Suite ({len(ALL_SCENARIOS)} scenarios)",
                "count": len(ALL_SCENARIOS),
            },
            {
                "id": "hardmode",
                "label": f"Standard + Hard Mode ({len(ALL_SCENARIOS_WITH_HARDMODE)} scenarios)",
                "count": len(ALL_SCENARIOS_WITH_HARDMODE),
            },
            {
                "id": "hardmode_only",
                "label": f"Hard Mode Only (Category P · {len(HARDMODE_SCENARIOS)} scenarios)",
                "count": len(HARDMODE_SCENARIOS),
            },
            {
                "id": "custom",
                "label": "Custom Categories or Scenario IDs",
                "count": None,
            },
        ],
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
            "base_url": os.getenv("TOOL_EVAL_BASE_URL") or "",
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
    stripped = raw.strip()
    return stripped or None


def _api_key(payload: Mapping[str, Any]) -> str | None:
    """The caller's key, else ``TOOL_EVAL_API_KEY``, matching the CLI's precedence."""
    return _optional_text(payload, "api_key") or os.getenv("TOOL_EVAL_API_KEY") or None


#: The reviewer fields a launch request may carry.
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


def _reviewer_from_payload(
    payload: Mapping[str, Any], *, base_url: str, api_key: str | None
) -> ReviewerSettings | None:
    """The reviewer a launch request asks for, or None for a solo run.

    ``reviewer_model`` enables it; ``reviewer_base_url`` defaults to the
    benchmarked server. The run's key travels only to the same origin; a
    reviewer elsewhere authenticates with ``reviewer_api_key`` alone.
    """
    given = {str(key) for key, value in payload.items() if str(key).startswith("reviewer")}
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


async def _fetch_models_json(
    resolved_url: str,
    models_endpoint: str,
    headers: Mapping[str, str],
    resolved_format: str,
) -> Any:
    """Query the endpoint's model listing and return the parsed JSON body."""
    async with httpx.AsyncClient(timeout=6.0) as client:
        resp = await client.get(models_endpoint, headers=headers)
        if resp.status_code == 404 and resolved_format == "openai":
            fallback = root_endpoint_url(resolved_url, "/models")
            resp = await client.get(fallback, headers=headers)
        resp.raise_for_status()
        return resp.json()


async def probe_endpoint_models(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    wire_format: str = "auto",
    redact: bool = False,
    reviewer: bool = False,
) -> dict[str, Any]:
    """Probe an endpoint for its models; ``reviewer`` probes a reviewer endpoint.

    A reviewer probe needs an explicit URL, never sends ``TOOL_EVAL_API_KEY``,
    masks the URL's and key's credentials in HTTPX and adapter logs while it
    runs, and answers with the redacted origin and a scrubbed error only.
    """
    if not reviewer:
        return await _probe_endpoint_models(
            base_url=base_url, api_key=api_key, wire_format=wire_format, redact=redact
        )
    url = (base_url or "").strip()
    if not url:
        return {"reachable": False, "error": "Enter the reviewer's Base URL.", "models": []}
    try:
        validate_http_url(url, what="reviewer base_url")
    except ValueError:
        return {
            "reachable": False,
            "error": "The reviewer Base URL is not a valid http(s) URL.",
            "models": [],
        }
    undo = mask_credentials_in_adapter_logs(
        ReviewerSettings(model="(probe)", base_url=url, api_key=api_key),
        api_key=None,
        headers=None,
    )
    try:
        result = await _probe_endpoint_models(
            base_url=url, api_key=api_key, wire_format=wire_format, redact=True, reviewer=True
        )
    finally:
        undo()
    secrets = [
        *credential_values(api_key, None),
        *url_credential_values(url),
        *path_credential_values(url),
    ]
    result["base_url"] = reviewer_origin(url)
    result.pop("resolved_base_url", None)
    if isinstance(result.get("error"), str):
        result["error"] = scrub(result["error"], sorted(set(secrets), key=len, reverse=True))
    return result


async def _probe_endpoint_models(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    wire_format: str = "auto",
    redact: bool = False,
    reviewer: bool = False,
) -> dict[str, Any]:
    """Discover a local server or probe an explicit base_url for available models.

    With ``redact`` set the response never echoes the endpoint unmasked, so the
    browser cannot fill in a discovered URL; the user types it instead.
    ``reviewer`` probes a reviewer endpoint: it needs an explicit URL, and
    ``TOOL_EVAL_API_KEY``, which belongs to the benchmarked server, is never
    sent to it.
    """
    resolved_url = (base_url or "").strip()
    if not resolved_url:
        env_url = (os.getenv("TOOL_EVAL_BASE_URL") or "").strip()
        if env_url:
            resolved_url = env_url
        else:
            discovered = await _discover_async()
            if discovered is None:
                return {
                    "reachable": False,
                    "error": "No inference server found on localhost. Enter a Base URL.",
                    "models": [],
                }
            resolved_url = discovered[0]

    shown_url = redact_url(resolved_url) if redact else resolved_url
    effective_key = api_key or (None if reviewer else os.getenv("TOOL_EVAL_API_KEY")) or None
    try:
        validate_http_url(resolved_url, what="base_url")
        resolved_format = resolve_wire_format(wire_format, resolved_url)
    except ValueError as exc:
        return {"reachable": False, "error": redact_urls(str(exc)), "models": []}

    models_endpoint, headers = _models_request(resolved_url, effective_key, resolved_format)
    try:
        body = await _fetch_models_json(resolved_url, models_endpoint, headers, resolved_format)
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "base_url": shown_url,
            # httpx quotes the full request URL, query credentials included.
            "error": redact_urls(str(exc)),
            "models": [],
        }

    listed = (body.get("data") or body.get("models") or []) if isinstance(body, dict) else []
    models: list[dict[str, str]] = []
    if isinstance(listed, list):
        for item in listed:
            if not isinstance(item, Mapping):
                continue
            api_id = str(item.get("id") or str(item.get("name", "")).removeprefix("models/"))
            if not api_id:
                continue
            # Label entries with the id, not the server's ``root`` name.
            # LoRA-style servers report the same root for the base model and
            # every adapter, which collapsed the picker into duplicate,
            # indistinguishable entries that could not be selected apart.
            models.append({"id": api_id, "display_name": api_id})

    detection = await identify_backend(
        None,
        base_url=resolved_url,
        api_key=effective_key,
        wire_format=resolved_format,
        probe=True,
        fallback="unknown",
    )
    result: dict[str, Any] = {
        "reachable": True,
        "base_url": shown_url,
        "backend": detection.backend,
        "server_name": detection.server_name,
        "wire_format": resolved_format,
        "models": models,
    }
    if not redact:
        result["resolved_base_url"] = resolved_url
    return result


_VALID_PRESETS = frozenset({"short", "standard", "hardmode", "hardmode_only", "custom"})


def _resolve_launcher_scenarios(
    payload: Mapping[str, Any],
) -> tuple[list[ScenarioDefinition], list[dict[str, Any]] | None, frozenset[str]]:
    """Resolve scenarios from a launch request payload."""
    if "scenario_pack" in payload or "pack_only" in payload:
        raise ValueError(
            "Held-out scenario packs are only supported from the CLI (--scenario-pack)"
        )
    raw_preset = payload.get("preset")
    preset = "short" if raw_preset in (None, "") else str(raw_preset).strip().lower()
    if preset not in _VALID_PRESETS:
        raise ValueError(
            f"Unsupported preset {raw_preset!r}. Choose from: {', '.join(sorted(_VALID_PRESETS))}"
        )
    raw_categories = payload.get("categories")
    categories = (
        [str(c).upper() for c in raw_categories if str(c).strip()]
        if isinstance(raw_categories, list)
        else None
    )
    raw_scenarios = payload.get("scenarios")
    if isinstance(raw_scenarios, str):
        scenarios_list = [
            s.strip().upper() for s in raw_scenarios.replace(",", " ").split() if s.strip()
        ]
    elif isinstance(raw_scenarios, list):
        scenarios_list = [str(s).strip().upper() for s in raw_scenarios if str(s).strip()]
    else:
        scenarios_list = None

    ns = argparse.Namespace(
        short=preset == "short",
        hardmode=preset == "hardmode"
        or bool(payload.get("hardmode", False))
        or (categories is not None and "P" in categories),
        hardmode_only=preset == "hardmode_only",
        scenarios=scenarios_list or None,
        categories=categories or None,
        scenario_pack=None,
        pack_only=False,
    )
    resolved = resolve_scenarios(ns)
    if not resolved:
        raise ValueError("No scenarios matched the selected filters")
    return resolved, None, frozenset()


_T = TypeVar("_T")


async def _await_uninterrupted(
    awaitable: Awaitable[_T],
) -> tuple[_T, asyncio.CancelledError | None]:
    """Wait for *awaitable* to finish even if repeated cancellations arrive."""
    task = asyncio.ensure_future(awaitable)
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            result = await asyncio.shield(task)
            return result, cancelled
        except asyncio.CancelledError as exc:
            cancelled = exc


async def _safe_get_run(run_id: str) -> dict[str, Any] | None:
    """Read stored run metadata without letting cancellation abort or exceptions propagate."""
    try:
        stored, _ = await _await_uninterrupted(
            asyncio.to_thread(get_run, run_id, include_traces=False)
        )
        return stored
    except Exception:  # noqa: BLE001
        return None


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
    try:
        service = await asyncio.shield(enter_task)
    except BaseException:
        with contextlib.suppress(BaseException):
            await _await_uninterrupted(enter_task)
            await _await_uninterrupted(asyncio.to_thread(cm.__exit__, None, None, None))
        raise
    try:
        yield service
    finally:
        _, cancelled = await _await_uninterrupted(asyncio.to_thread(cm.__exit__, None, None, None))
        if cancelled is not None:
            raise cancelled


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
            if run_data is not None:
                hub.mark_complete(run_id, run_data)
            else:
                stored = await _safe_get_run(run_id)
                if stored is not None and stored.get("status") == "completed":
                    hub.mark_complete(run_id, stored)
                else:
                    hub.mark_interrupted(run_id, "stopped by user", persisted=stored is not None)
            raise
        except Exception as exc:  # noqa: BLE001
            if run_data is not None:
                hub.mark_complete(run_id, run_data)
                return
            stored = await _safe_get_run(run_id)
            if stored is not None and stored.get("status") == "completed":
                hub.mark_complete(run_id, stored)
                return
            reason = redact_urls(str(exc)) or type(exc).__name__
            logger.warning("Web benchmark run %s failed: %s", run_id, reason)
            hub.mark_interrupted(run_id, reason, persisted=stored is not None)
            return
        hub.mark_complete(run_id, run_data)

    def _on_done(done_task: asyncio.Task[Any]) -> None:
        if session.status != "running":
            return
        if done_task.cancelled():
            hub.mark_interrupted(run_id, "stopped by user", persisted=session.persisted)
            return
        exc = done_task.exception()
        reason = redact_urls(str(exc)) or type(exc).__name__ if exc is not None else "interrupted"
        hub.mark_interrupted(run_id, reason, persisted=session.persisted)

    task = asyncio.create_task(_execute(), name=f"web-run-{run_id}")
    task.add_done_callback(_on_done)
    session.task = task


async def launch_web_run(
    hub: LiveRunHub,
    payload: Mapping[str, Any],
    *,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Validate a run request, claim a run ID, and start the benchmark in the background."""
    base_url = str(payload.get("base_url") or os.getenv("TOOL_EVAL_BASE_URL") or "").strip()
    model = str(payload.get("model") or os.getenv("TOOL_EVAL_MODEL") or "").strip()
    if not base_url:
        raise ValueError("base_url is required")
    if not model:
        raise ValueError("model is required")
    validate_http_url(base_url, what="base_url")

    api_key = _api_key(payload)
    wire_format_raw = str(payload.get("wire_format") or "auto").strip().lower()
    wire_format = resolve_wire_format(wire_format_raw, base_url)
    reviewer = _reviewer_from_payload(payload, base_url=base_url, api_key=api_key)

    backend_raw = str(payload.get("backend") or "unknown").strip().lower()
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
    weight_by_difficulty = bool(payload.get("weight_by_difficulty", False))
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
    backend = detection.backend

    run_context = await build_run_context(
        model=model,
        backend=backend,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        seed=seed,
        scenario_selector=f"web ({len(scenarios)})",
        trials=1,
        parallel=concurrency,
        error_rate=error_rate,
        extra_params=None,
        system_prompt=system_prompt,
        label=label,
        probe_engine=False,
    )
    metadata = run_context.to_dict() if run_context is not None else {}

    settings = RunSettings(
        model=model,
        backend=backend,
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
    run_config = build_run_config(
        settings,
        scenarios=scenarios,
        metadata=metadata,
        scenario_packs=scenario_packs,
    )
    # Claimed here so the browser can subscribe before the first scenario
    # starts; the service reuses it through resume_run_id.
    run_id = build_run_id(run_config)

    session = hub.register(
        run_id,
        model=model,
        backend=backend,
        total=len(scenarios),
        held_out=held_out,
        reviewer_model=reviewer.model if reviewer is not None else None,
        persisted=False,
    )
    _start_task(
        hub,
        session,
        output_dir,
        {
            "reviewer": reviewer,
            "model": model,
            "backend": backend,
            "base_url": base_url,
            "api_key": api_key,
            "scenarios": scenarios,
            "temperature": temperature,
            "timeout_seconds": timeout_seconds,
            "max_turns": max_turns,
            "seed": seed,
            "concurrency": concurrency,
            "error_rate": error_rate,
            "alpha": alpha,
            "weight_by_difficulty": weight_by_difficulty,
            "run_context": run_context,
            "resume_run_id": run_id,
            "scenario_packs": scenario_packs,
            "wire_format": wire_format,
            "system_prompt": system_prompt,
        },
    )
    return {
        "run_id": run_id,
        "status": "running",
        "model": model,
        "reviewer_model": reviewer.model if reviewer is not None else None,
        "backend": backend,
        "total_scenarios": len(scenarios),
    }


async def stop_web_run(hub: LiveRunHub, run_id: str) -> dict[str, Any]:
    """Cancel a benchmark this server launched.

    A run started by another process cannot be stopped from here: rewriting its
    row would not stop the process, which would later overwrite the change.
    """
    session = hub.get(run_id)
    if session is not None and session.is_live and session.task is not None:
        if not session.stopping:
            session.stopping = True
            session.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await session.task
        if session.status == "completed":
            raise RunConflict(f"Run '{run_id}' is completed, not running")
        if session.status == "running":
            stored = await _safe_get_run(run_id)
            if stored is not None and stored.get("status") == "completed":
                hub.mark_complete(run_id, stored)
                raise RunConflict(f"Run '{run_id}' is completed, not running")
            hub.mark_interrupted(run_id, "stopped by user", persisted=stored is not None)
        return {"run_id": run_id, "status": RUN_STATUS_INTERRUPTED}

    run = await asyncio.to_thread(get_run, run_id, include_traces=False)
    if run is None:
        if session is not None:
            raise RunConflict(f"Run '{run_id}' is {session.status}, not running")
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
    session = hub.get(run_id)
    if session is not None and session.is_live:
        raise RunConflict("This run is already running in this server")
    if hub.is_deleting(run_id):
        raise RunConflict("This run is currently being deleted")
    if not hub.claim_resume(run_id):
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

    session = hub.get(run_id)
    if session is not None and session.is_live:
        raise RunConflict("This run is already running in this server")
    if session is not None and session.status not in {RUN_STATUS_INTERRUPTED, RUN_STATUS_RUNNING}:
        raise RunConflict(f"Only interrupted runs can be resumed; this run is {session.status}")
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
    base_url = str(payload.get("base_url") or os.getenv("TOOL_EVAL_BASE_URL") or "").strip()
    if not base_url:
        raise ValueError(
            "base_url is required: the stored URL is redacted, so enter the endpoint "
            "in the launcher or set TOOL_EVAL_BASE_URL"
        )
    validate_http_url(base_url, what="base_url")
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
    run_context = await build_run_context(
        model=settings.model,
        backend=settings.backend,
        base_url=base_url,
        api_key=api_key,
        temperature=settings.temperature,
        max_turns=settings.max_turns,
        timeout_seconds=settings.timeout_seconds,
        seed=settings.seed,
        scenario_selector=str(prior_selector),
        trials=1,
        parallel=settings.concurrency,
        error_rate=settings.error_rate,
        extra_params=settings.extra_params,
        system_prompt=settings.system_prompt,
        label=str(prior_label) if prior_label else None,
        probe_engine=False,
    )
    prior_session_id = prev_run.get("session_id") or meta_map.get("session_id")
    if run_context is not None and isinstance(prior_session_id, str) and prior_session_id:
        run_context = replace(run_context, session_id=prior_session_id)

    current = hub.get(run_id)
    if current is not None and current.is_live:
        raise RunConflict("This run is already running in this server")
    if current is not None and current.status != RUN_STATUS_INTERRUPTED:
        raise RunConflict(f"Only interrupted runs can be resumed; this run is {current.status}")

    session = hub.register(
        run_id,
        model=settings.model,
        backend=settings.backend,
        total=len(plan.scenarios),
        held_out=held_out,
        preserved=[sanitize_result(result, held_out) for result in plan.reusable],
        reviewer_model=reviewer.model if reviewer is not None else None,
    )
    _start_task(
        hub,
        session,
        output_dir,
        {
            "model": settings.model,
            "backend": settings.backend,
            "base_url": base_url,
            "api_key": api_key,
            "scenarios": plan.remaining,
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
            "resume_prior_results": plan.reusable,
            "resume_scenarios": plan.scenarios,
            "wire_format": settings.wire_format,
            "system_prompt": settings.system_prompt,
            "reviewer": reviewer,
        },
    )
    return {
        "run_id": run_id,
        "status": "running",
        "model": settings.model,
        "reviewer_model": reviewer.model if reviewer is not None else None,
        "backend": settings.backend,
        "preserved_scenarios": len(plan.reusable),
        "remaining_scenarios": len(plan.remaining),
        "total_scenarios": len(plan.scenarios),
    }
