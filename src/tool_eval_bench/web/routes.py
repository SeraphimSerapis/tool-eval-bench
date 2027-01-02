"""HTTP route handlers for the local web UI."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import partial
from importlib.resources import files
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from tool_eval_bench import __version__
from tool_eval_bench.application.comparison import build_run_comparison
from tool_eval_bench.application.leaderboard import (
    extract_leaderboard_rows,
    format_leaderboard_export,
    shorten_model_name,
)
from tool_eval_bench.application.run_deletion import ActiveRunDeletionError, delete_runs
from tool_eval_bench.application.run_queries import (
    get_run,
    get_scenario_trace,
    leaderboard_freshness,
    recent_leaderboard_runs,
    recent_run_summaries,
    recent_runs,
    resolve_run,
    run_progress,
    session_run_summaries,
)
from tool_eval_bench.application.run_summary import detail, session_entry
from tool_eval_bench.domain.redaction import HELD_OUT, redact_urls
from tool_eval_bench.web.launcher import (
    RunConflict,
    build_launcher_schema,
    launch_web_run,
    resume_web_run,
    stop_web_run,
)
from tool_eval_bench.web.live import LeaseKind, stream_run_events
from tool_eval_bench.web.probe import probe_endpoint_models
from tool_eval_bench.web.sanitize import (
    is_public_scenario_id,
    sanitize_result,
    sanitize_run_for_web,
    sanitize_run_summary_for_web,
    stored_held_out_ids,
)

# Matches the CLI leaderboard's window, so both rank the same runs.
_LEADERBOARD_WINDOW = 500
# /api/runs returns at most this many runs, so a delete from the list never needs more.
_MAX_DELETE_IDS = 500


def _read_static_asset(name: str, mime_types: Mapping[str, str]) -> tuple[bytes, str] | None:
    content_type = mime_types.get(name)
    if content_type is None:
        return None
    resource = files("tool_eval_bench.web.static").joinpath(name)
    if not resource.is_file():
        return None
    return resource.read_bytes(), content_type


def _parse_limit(raw: str) -> int | None:
    try:
        return max(1, min(500, int(raw)))
    except ValueError:
        return None


def _parse_include_traces(params: Mapping[str, str]) -> bool:
    return params.get("include_traces", "1").strip().lower() not in {"0", "false", "no"}


def _scenario_exists_in_run(run: Mapping[str, Any], scenario_id: str) -> bool:
    scores = run.get("scores")
    if not isinstance(scores, Mapping):
        return False
    results = scores.get("scenario_results")
    if isinstance(results, list) and any(
        isinstance(item, Mapping) and str(item.get("scenario_id") or "") == scenario_id
        for item in results
    ):
        return True
    levels = scores.get("level_results")
    if isinstance(levels, list):
        for level in levels:
            if not isinstance(level, Mapping):
                continue
            level_results = level.get("scenario_results")
            if isinstance(level_results, list) and any(
                isinstance(item, Mapping) and str(item.get("scenario_id") or "") == scenario_id
                for item in level_results
            ):
                return True
    return False


def _build_comparison_payload(
    raw_a: Mapping[str, Any], raw_b: Mapping[str, Any], *, include_traces: bool = True
) -> dict[str, Any]:
    """Compare two stored runs after applying web redaction and enrichment."""
    payload = build_run_comparison(
        sanitize_run_for_web(raw_a, include_traces=include_traces),
        sanitize_run_for_web(raw_b, include_traces=include_traces),
    )
    # Keep per-scenario entries and traces once in `deltas` instead of duplicating them.
    for side in ("run_a", "run_b"):
        run_obj = payload.get(side)
        if isinstance(run_obj, dict) and isinstance(run_obj.get("scores"), dict):
            run_obj["scores"] = {
                k: v for k, v in run_obj["scores"].items() if k != "scenario_results"
            }
    return payload


async def _json_object(request: Request, *, required: bool) -> dict[str, Any]:
    """Parse the request body as a JSON object, raising ValueError for the client."""
    raw = await request.body()
    if not raw:
        if required:
            raise ValueError("Request body must be a JSON object")
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Request body must be valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


def _error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def index_page(request: Request) -> Response:
    asset = _read_static_asset("index.html", request.app.state.static_mime_types)
    if asset is None:
        return _error("UI assets missing", 500)
    body, content_type = asset
    return Response(body, media_type=content_type)


def static_asset(request: Request) -> Response:
    asset = _read_static_asset(
        request.path_params.get("filename", ""), request.app.state.static_mime_types
    )
    if asset is None:
        return _error("Asset not found", 404)
    body, content_type = asset
    return Response(body, media_type=content_type)


def list_runs_endpoint(request: Request) -> JSONResponse:
    params = request.query_params
    limit = _parse_limit(params.get("limit", "50"))
    if limit is None:
        return _error(f"Invalid limit: {params.get('limit')!r}", 400)
    model = params.get("model") or None
    run_type = params.get("run_type") or None
    status = params.get("status") or None
    search = (params.get("q") or "").strip() or None
    if params.get("detail") == "full":
        stored = recent_runs(
            limit=limit, model=model, run_type=run_type, status=status, search=search
        )
        runs = [sanitize_run_for_web(run, include_traces=False) for run in stored]
    else:
        runs = [
            sanitize_run_summary_for_web(row)
            for row in recent_run_summaries(
                limit=limit, model=model, run_type=run_type, status=status, search=search
            )
        ]
    return JSONResponse({"version": __version__, "runs": runs})


def get_run_endpoint(request: Request) -> JSONResponse:
    run_id = request.path_params.get("run_id", "")
    include_traces = _parse_include_traces(request.query_params)
    if run_id.lower() == "latest":
        resolved = resolve_run("latest", include_traces=include_traces)
        run = resolved[1] if resolved is not None else None
    else:
        run = get_run(run_id, include_traces=include_traces)
    if run is None:
        return _error(f"Run '{run_id}' not found", 404)
    payload = sanitize_run_for_web(run, include_traces=include_traces)
    payload["detail"] = detail(payload)
    # The other runs one CLI invocation stored, such as the spec-decode or
    # needle rows of a scored run, so the UI can link them together.
    session_id = run.get("session_id")
    current_id = run.get("run_id")
    payload["session"] = (
        [
            session_entry(other)
            for other in session_run_summaries(
                session_id,
                exclude_run_id=str(current_id) if current_id is not None else None,
            )
        ]
        if session_id
        else []
    )
    return JSONResponse(payload)


def get_scenario_trace_endpoint(request: Request) -> JSONResponse:
    run_id = request.path_params.get("run_id", "")
    scenario_id = request.path_params.get("scenario_id", "")
    if run_id.lower() == "latest":
        resolved = resolve_run("latest", include_traces=False)
        run = resolved[1] if resolved is not None else None
    else:
        run = get_run(run_id, include_traces=False)
    if run is None:
        return _error(f"Run '{run_id}' not found", 404)
    resolved_run_id = str(run.get("run_id") or run_id)
    held_out = stored_held_out_ids(run)
    if scenario_id in held_out or not is_public_scenario_id(scenario_id):
        return JSONResponse(
            {
                "run_id": resolved_run_id,
                "scenario_id": scenario_id,
                "raw_log": HELD_OUT,
                "held_out": True,
            }
        )
    raw_log = get_scenario_trace(resolved_run_id, scenario_id)
    if raw_log is None:
        if not _scenario_exists_in_run(run, scenario_id):
            return _error(f"Scenario '{scenario_id}' not found in run '{resolved_run_id}'", 404)
        raw_log = ""
    return JSONResponse(
        {
            "run_id": resolved_run_id,
            "scenario_id": scenario_id,
            "raw_log": redact_urls(raw_log),
            "held_out": False,
        }
    )


def _attach_leaderboard_display_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in rows:
        row["display_model"] = shorten_model_name(str(row["model"]))
        reviewer = row.get("reviewer_model")
        row["display_reviewer_model"] = shorten_model_name(str(reviewer)) if reviewer else None
    return rows


def _leaderboard_rows(request: Request) -> list[dict[str, Any]]:
    window = getattr(request.app.state, "leaderboard_window", _LEADERBOARD_WINDOW)
    cache = getattr(request.app.state, "leaderboard_cache", None)
    if cache is None:
        return _attach_leaderboard_display_models(
            extract_leaderboard_rows(recent_leaderboard_runs(limit=window))
        )
    freshness_key = (window, leaderboard_freshness(limit=window))
    with cache["lock"]:
        if cache["key"] == freshness_key and cache["rows"] is not None:
            return [dict(row) for row in cache["rows"]]
        rows = _attach_leaderboard_display_models(
            extract_leaderboard_rows(recent_leaderboard_runs(limit=window))
        )
        cache["key"] = freshness_key
        cache["rows"] = rows
        return [dict(row) for row in rows]


def leaderboard_endpoint(request: Request) -> JSONResponse:
    params = request.query_params
    limit = _parse_limit(params.get("limit", "50"))
    if limit is None:
        return _error(f"Invalid limit: {params.get('limit')!r}", 400)

    cohort_filter = (params.get("cohort") or "").strip()
    backend_filter = (params.get("backend") or "").strip().lower()
    search = (params.get("q") or "").strip().lower()

    all_rows = _leaderboard_rows(request)
    cohorts_map: dict[str, dict[str, Any]] = {}
    for row in all_rows:
        row.setdefault("display_model", shorten_model_name(str(row["model"])))
        reviewer = row.get("reviewer_model")
        row.setdefault(
            "display_reviewer_model", shorten_model_name(str(reviewer)) if reviewer else None
        )
        fp = row["cohort_fingerprint"]
        if fp not in cohorts_map:
            cohorts_map[fp] = {
                "cohort_fingerprint": fp,
                "cohort_label": row["cohort_label"],
                "count": 0,
            }
        cohorts_map[fp]["count"] += 1

    filtered = all_rows
    if cohort_filter:
        filtered = [r for r in filtered if r["cohort_fingerprint"] == cohort_filter]
    if backend_filter:
        filtered = [r for r in filtered if str(r.get("backend", "")).lower() == backend_filter]
    if search:
        filtered = [
            r
            for r in filtered
            if search in str(r.get("model", "")).lower()
            or search in str(r.get("display_model", "")).lower()
            or search in str(r.get("cohort_label", "")).lower()
        ]

    filtered = filtered[:limit]
    all_cats: set[str] = set()
    for row in filtered:
        all_cats.update(row.get("cat_scores", {}).keys())
    return JSONResponse(
        {
            "rows": filtered,
            "cohorts": list(cohorts_map.values()),
            "categories": sorted(all_cats),
        }
    )


def export_endpoint(request: Request) -> Response:
    fmt = (request.query_params.get("format") or "json").lower()
    if fmt not in {"csv", "json"}:
        return _error(f"Unsupported format {fmt!r}. Use 'csv' or 'json'.", 400)
    body, content_type, filename = format_leaderboard_export(_leaderboard_rows(request), fmt)
    return Response(
        body,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def compare_endpoint(request: Request) -> JSONResponse:
    params = request.query_params
    left = (params.get("left") or "").strip()
    right = (params.get("right") or "").strip()
    if not left or not right:
        return _error("Both 'left' and 'right' run IDs are required", 400)
    include_traces = _parse_include_traces(params)
    res_a = resolve_run(left, include_traces=include_traces)
    if res_a is None:
        return _error(f"Run '{left}' not found", 404)
    res_b = resolve_run(right, include_traces=include_traces)
    if res_b is None:
        return _error(f"Run '{right}' not found", 404)

    _, raw_a = res_a
    _, raw_b = res_b
    results_a = (raw_a.get("scores") or {}).get("scenario_results")
    results_b = (raw_b.get("scores") or {}).get("scenario_results")
    if not results_a or not results_b:
        return _error("Both runs must contain scenario results to compare", 400)
    return JSONResponse(_build_comparison_payload(raw_a, raw_b, include_traces=include_traces))


def run_progress_endpoint(request: Request) -> JSONResponse:
    run_id = request.path_params.get("run_id", "")
    progress = run_progress(run_id)
    if progress is None:
        return _error(f"Run '{run_id}' not found", 404)
    run, checkpoints = progress
    held_out = stored_held_out_ids(run)
    return JSONResponse(
        {
            "run": sanitize_run_for_web(run, include_traces=False),
            "checkpoints": [
                sanitize_result(cp, held_out) for cp in checkpoints if isinstance(cp, Mapping)
            ],
        }
    )


def schema_endpoint(request: Request) -> JSONResponse:
    return JSONResponse(build_launcher_schema(redact_url=bool(request.app.state.redact_url)))


async def run_events_endpoint(request: Request) -> Response:
    run_id = request.path_params.get("run_id", "")
    hub = request.app.state.live_hub
    session = hub.get(run_id)
    if session is None:
        stored = await run_in_threadpool(get_run, run_id, include_traces=False)
        if stored is None:
            return _error(f"Run '{run_id}' not found", 404)
    return StreamingResponse(
        stream_run_events(hub, run_id, session=session),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def probe_endpoint(request: Request) -> JSONResponse:
    try:
        payload = await _json_object(request, required=False)
    except ValueError as exc:
        return _error(str(exc), 400)
    result = await probe_endpoint_models(
        base_url=str(payload.get("base_url") or "") or None,
        api_key=str(payload.get("api_key") or "") or None,
        wire_format=str(payload.get("wire_format") or "auto"),
        redact=bool(request.app.state.redact_url),
        reviewer=payload.get("purpose") == "reviewer",
    )
    return JSONResponse(result)


async def launch_run_endpoint(request: Request) -> JSONResponse:
    try:
        payload = await _json_object(request, required=True)
        started = await launch_web_run(
            request.app.state.live_hub, payload, output_dir=request.app.state.output_dir
        )
    except ValueError as exc:
        return _error(str(exc), 400)
    return JSONResponse(started, status_code=202)


async def stop_run_endpoint(request: Request) -> JSONResponse:
    run_id = request.path_params.get("run_id", "")
    try:
        stopped = await stop_web_run(request.app.state.live_hub, run_id)
    except KeyError:
        return _error(f"Run '{run_id}' not found", 404)
    except RunConflict as exc:
        return _error(str(exc), 409)
    return JSONResponse(stopped)


async def resume_run_endpoint(request: Request) -> JSONResponse:
    run_id = request.path_params.get("run_id", "")
    try:
        payload = await _json_object(request, required=False)
        resumed = await resume_web_run(
            request.app.state.live_hub,
            run_id,
            payload,
            output_dir=request.app.state.output_dir,
        )
    except KeyError:
        return _error(f"Run '{run_id}' not found", 404)
    except RunConflict as exc:
        return _error(str(exc), 409)
    except ValueError as exc:
        return _error(str(exc), 400)
    return JSONResponse(resumed, status_code=202)


async def delete_runs_endpoint(request: Request) -> JSONResponse:
    try:
        payload = await _json_object(request, required=True)
    except ValueError as exc:
        return _error(str(exc), 400)
    run_ids = payload.get("run_ids")
    if (
        not isinstance(run_ids, list)
        or not run_ids
        or not all(isinstance(run_id, str) and run_id for run_id in run_ids)
    ):
        return _error("'run_ids' must be a non-empty list of run IDs", 400)
    if len(run_ids) > _MAX_DELETE_IDS:
        return _error(f"Delete at most {_MAX_DELETE_IDS} runs per request", 400)
    hub = request.app.state.live_hub
    conflicts = hub.claim_delete(run_ids)
    if conflicts:
        kinds = hub.delete_conflicts(conflicts)
        live = [rid for rid, kind in kinds.items() if kind is LeaseKind.LIVE]
        resuming = [rid for rid, kind in kinds.items() if kind is LeaseKind.RESUMING]
        deleting = [rid for rid, kind in kinds.items() if kind is LeaseKind.DELETING]
        parts: list[str] = []
        if live:
            parts.append(
                f"Stop the run before deleting it: {', '.join(live)} is still running here"
            )
        if resuming:
            parts.append(f"Wait for resume to finish: {', '.join(resuming)} is resuming here")
        if deleting:
            parts.append(f"Deletion already in progress for: {', '.join(deleting)}")
        return _error("; ".join(parts), 409)
    try:
        try:
            result = await run_in_threadpool(
                partial(
                    delete_runs,
                    run_ids,
                    allow_running=False,
                    output_dir=request.app.state.output_dir,
                )
            )
        except ActiveRunDeletionError as exc:
            return _error(
                f"Cannot delete run(s) still marked running: {', '.join(exc.run_ids)}",
                409,
            )
        hub.forget(*result.deleted, *result.missing)
    finally:
        hub.release_delete(run_ids)
    return JSONResponse(
        {
            "deleted": list(result.deleted),
            "missing": list(result.missing),
            "reports_removed": len(result.reports_removed),
            "reports_kept": [
                {"run_id": kept.run_id, "reason": kept.reason} for kept in result.reports_kept
            ],
        }
    )


ROUTES = [
    Route("/", endpoint=index_page, methods=["GET"]),
    Route("/static/{filename:path}", endpoint=static_asset, methods=["GET"]),
    Route("/api/schema", endpoint=schema_endpoint, methods=["GET"]),
    Route("/api/probe", endpoint=probe_endpoint, methods=["POST"]),
    Route("/api/runs", endpoint=list_runs_endpoint, methods=["GET"]),
    Route("/api/runs", endpoint=launch_run_endpoint, methods=["POST"]),
    Route("/api/runs/delete", endpoint=delete_runs_endpoint, methods=["POST"]),
    Route("/api/runs/{run_id}", endpoint=get_run_endpoint, methods=["GET"]),
    Route(
        "/api/runs/{run_id}/scenarios/{scenario_id}/trace",
        endpoint=get_scenario_trace_endpoint,
        methods=["GET"],
    ),
    Route("/api/runs/{run_id}/progress", endpoint=run_progress_endpoint, methods=["GET"]),
    Route("/api/runs/{run_id}/events", endpoint=run_events_endpoint, methods=["GET"]),
    Route("/api/runs/{run_id}/stop", endpoint=stop_run_endpoint, methods=["POST"]),
    Route("/api/runs/{run_id}/resume", endpoint=resume_run_endpoint, methods=["POST"]),
    Route("/api/leaderboard", endpoint=leaderboard_endpoint, methods=["GET"]),
    Route("/api/export", endpoint=export_endpoint, methods=["GET"]),
    Route("/api/compare", endpoint=compare_endpoint, methods=["GET"]),
]
