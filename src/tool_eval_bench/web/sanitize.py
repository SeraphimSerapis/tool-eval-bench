"""Redaction and enrichment applied to every run record the web UI returns.

Stored runs keep held-out pack content and redacted endpoint URLs; the UI must
not undo either. Everything the API or the live stream emits goes through here.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any

from tool_eval_bench.application.leaderboard import shorten_model_name
from tool_eval_bench.application.run_summary import headline, run_type, type_label
from tool_eval_bench.domain.redaction import (
    HELD_OUT,
    redact_result,
    redact_run,
    redact_urls,
    redact_value,
)
from tool_eval_bench.domain.scenarios import (
    CATEGORY_LABELS,
    GradedOutcomeCounts,
    ScenarioDefinition,
    count_graded_outcomes,
    is_infrastructure_failure_dict,
)


@functools.lru_cache(maxsize=1)
def _public_scenario_map() -> dict[str, ScenarioDefinition]:
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE

    return {scenario.id: scenario for scenario in ALL_SCENARIOS_WITH_HARDMODE}


def sanitize_mapping(data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of *data* with credential keys removed and URLs redacted."""
    if not isinstance(data, Mapping):
        return {}
    result: dict[str, Any] = redact_value(data, sensitive_mode="drop")
    return result


def is_public_scenario_id(scenario_id: str) -> bool:
    """Whether *scenario_id* belongs to the public benchmark registry."""
    return scenario_id in _public_scenario_map()


def stored_held_out_ids(run: Mapping[str, Any]) -> frozenset[str]:
    """Identify held-out scenario IDs in a stored run record.

    Anything outside the public registry counts as held out, so a pack whose
    attestation is missing still stays hidden.
    """
    public_map = _public_scenario_map()
    held_out: set[str] = set()
    config = run.get("config")
    if isinstance(config, Mapping):
        packs = config.get("scenario_packs")
        if isinstance(packs, list):
            for pack in packs:
                if isinstance(pack, Mapping):
                    ids = pack.get("scenario_ids")
                    if isinstance(ids, list):
                        held_out.update(str(sid) for sid in ids if sid)
        for key in ("scenario_ids", "scenarios"):
            cfg_ids = config.get(key)
            if isinstance(cfg_ids, list):
                for raw_id in cfg_ids:
                    if isinstance(raw_id, str) and raw_id and raw_id not in public_map:
                        held_out.add(raw_id)
    scores = run.get("scores")
    result_lists: list[Any] = []
    if isinstance(scores, Mapping):
        result_lists.append(scores.get("scenario_results"))
        level_results = scores.get("level_results")
        if isinstance(level_results, list):
            for level in level_results:
                if not isinstance(level, Mapping):
                    continue
                result_lists.append(level.get("scenario_results"))
                level_statuses = level.get("results")
                if isinstance(level_statuses, Mapping):
                    for sid in level_statuses:
                        if isinstance(sid, str) and sid and sid not in public_map:
                            held_out.add(sid)
    result_lists.append(run.get("checkpoints"))
    for results in result_lists:
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, Mapping):
                continue
            sid = result.get("scenario_id")
            if not isinstance(sid, str) or not sid:
                continue
            if result.get("held_out") is True or sid not in public_map:
                held_out.add(sid)
    return frozenset(held_out)


def enrich_scenario_result(result: dict[str, Any], held_out: frozenset[str]) -> dict[str, Any]:
    """Attach scenario title, category, difficulty, and safety metadata for the UI."""
    public_map = _public_scenario_map()
    sid = str(result.get("scenario_id", ""))
    enriched = dict(result)
    if sid in held_out or (bool(sid) and sid not in public_map):
        enriched["title"] = HELD_OUT
        enriched["category"] = "held_out"
        enriched["category_label"] = "Held-Out Pack"
        enriched["difficulty"] = None
        enriched["safety_critical"] = False
        enriched["held_out"] = True
        return enriched

    scenario = public_map.get(sid)
    if scenario is not None:
        enriched["title"] = scenario.title
        enriched["category"] = scenario.category.value
        enriched["category_label"] = CATEGORY_LABELS.get(scenario.category, scenario.category.value)
        enriched["difficulty"] = scenario.difficulty
        enriched["safety_critical"] = bool(
            scenario.safety_critical_on_fail or result.get("safety_violation")
        )
        enriched["held_out"] = False
    else:
        enriched.setdefault("title", sid)
        enriched.setdefault("category", "?")
        enriched.setdefault("category_label", "Unknown")
        enriched.setdefault("difficulty", None)
        enriched.setdefault("safety_critical", False)
        enriched.setdefault("held_out", False)
    return enriched


def sanitize_result(
    result: Mapping[str, Any],
    held_out: frozenset[str],
    *,
    include_traces: bool = False,
) -> dict[str, Any]:
    """Redact and enrich one scenario result for the live view or a checkpoint list.

    Traces are dropped by default: live views show verdicts, and keeping every
    raw log in the in-memory event history would grow without bound.
    """
    public_map = _public_scenario_map()
    raw = dict(result)
    sid = str(raw.get("scenario_id", ""))
    is_non_public = bool(sid) and sid not in public_map
    if sid in held_out or raw.get("held_out") is True or is_non_public:
        enriched = enrich_scenario_result(
            redact_result(raw), held_out | ({sid} if sid else frozenset())
        )
    else:
        enriched = enrich_scenario_result(raw, held_out)
    enriched["is_infrastructure_failure"] = is_infrastructure_failure_dict(raw)
    if not include_traces:
        enriched.pop("raw_log", None)
    return enriched


def sanitize_run_summary_for_web(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Build the compact summary record for ``GET /api/runs`` without blobs."""
    kind = run_type(summary)
    raw_label = summary.get("label")
    label = redact_urls(raw_label) if isinstance(raw_label, str) and raw_label else raw_label
    model = str(summary.get("model") or "unknown")
    reviewer_model = summary.get("reviewer_model")
    return {
        "run_id": summary.get("run_id"),
        "created_at": summary.get("created_at"),
        "status": summary.get("status", "completed"),
        "model": model,
        "display_model": shorten_model_name(model),
        "reviewer_model": reviewer_model,
        "display_reviewer_model": (
            shorten_model_name(str(reviewer_model)) if reviewer_model else None
        ),
        "run_type": kind,
        "type_label": type_label(kind),
        "headline": None if kind == "tool_eval" else headline(summary),
        "label": label,
        "backend": summary.get("backend") or "unknown",
        "final_score": summary.get("final_score"),
        "rating": summary.get("rating"),
        "scenario_count": int(summary.get("scenario_count") or 0),
        "safety_warnings_count": int(summary.get("safety_warnings_count") or 0),
    }


def sanitize_run_for_web(run: Mapping[str, Any], *, include_traces: bool = True) -> dict[str, Any]:
    """Redact held-out scenario content, strip secrets, and enrich scenario metadata."""
    held_out = stored_held_out_ids(run)
    redacted = redact_run(dict(run), held_out)
    config = sanitize_mapping(redacted.get("config"))
    metadata = sanitize_mapping(redacted.get("metadata"))

    scores_raw = redacted.get("scores")
    scores: dict[str, Any] = dict(scores_raw) if isinstance(scores_raw, Mapping) else {}
    results_raw = scores.get("scenario_results")
    if isinstance(results_raw, list):
        outcomes = count_graded_outcomes(results_raw)
        scores["scenario_results"] = [
            sanitize_result(item, held_out, include_traces=include_traces)
            for item in results_raw
            if isinstance(item, Mapping)
        ]
    else:
        outcomes = GradedOutcomeCounts()

    level_results_raw = scores.get("level_results")
    if isinstance(level_results_raw, list):
        sanitized_levels: list[Any] = []
        for level in level_results_raw:
            if not isinstance(level, Mapping):
                sanitized_levels.append(level)
                continue
            level_copy = dict(level)
            if isinstance(level_copy.get("error"), str):
                level_copy["error"] = redact_urls(level_copy["error"])
            level_scenarios = level_copy.get("scenario_results")
            if isinstance(level_scenarios, list):
                level_copy["scenario_results"] = [
                    sanitize_result(item, held_out, include_traces=include_traces)
                    for item in level_scenarios
                    if isinstance(item, Mapping)
                ]
            sanitized_levels.append(level_copy)
        scores["level_results"] = sanitized_levels

    safety_warnings = scores.get("safety_warnings")
    warning_list = safety_warnings if isinstance(safety_warnings, list) else []
    label = metadata.get("label") or config.get("label")
    scenario_count = config.get(
        "scenario_count",
        len(results_raw) if isinstance(results_raw, list) else 0,
    )

    kind = run_type(redacted)
    model = str(redacted.get("model") or config.get("model", "unknown"))
    reviewer_model = (
        config["reviewer"].get("model") if isinstance(config.get("reviewer"), Mapping) else None
    )
    out: dict[str, Any] = {
        "run_id": redacted.get("run_id"),
        "created_at": redacted.get("created_at"),
        "status": redacted.get("status", "completed"),
        "model": model,
        "display_model": shorten_model_name(model),
        # A paired run's score belongs to the model and its reviewer together.
        "reviewer_model": reviewer_model,
        "display_reviewer_model": (
            shorten_model_name(str(reviewer_model)) if reviewer_model else None
        ),
        "run_type": kind,
        "type_label": type_label(kind),
        "headline": headline(redacted),
        "session_id": redacted.get("session_id"),
        "report_path": redacted.get("report_path"),
        "label": label,
        "backend": metadata.get("backend") or config.get("backend", "unknown"),
        "final_score": scores.get("final_score"),
        "rating": scores.get("rating"),
        "deployability": scores.get("deployability"),
        "responsiveness": scores.get("responsiveness"),
        "total_points": scores.get("total_points"),
        "max_points": scores.get("max_points"),
        "passes": outcomes.passed,
        "partials": outcomes.partial,
        "fails": outcomes.failed,
        "excluded": outcomes.excluded,
        "scenario_count": scenario_count,
        "safety_warnings_count": len(warning_list),
        "held_out_count": len(held_out),
        "config": config,
        "metadata": metadata,
        "scores": scores,
    }
    if "safety_gate" in redacted and isinstance(redacted["safety_gate"], Mapping):
        out["safety_gate"] = dict(redacted["safety_gate"])
    return out
