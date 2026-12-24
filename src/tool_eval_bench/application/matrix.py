"""Application orchestration helpers for parameter matrix sweeps.

Owns file loading, wire-level cell resolution/deduplication, trial aggregation,
coverage-gated highlight selection, redaction/withholding for the companion
JSON sidecar, and Markdown+JSON-before-SQLite persistence.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import yaml

from tool_eval_bench.adapters.requests import minimal_request
from tool_eval_bench.application import run_queries
from tool_eval_bench.application.finalization import finalize_completed_run
from tool_eval_bench.domain.effort import (
    deep_merge_extra_params,
    effort_extra_params,
    is_hosted_openai_endpoint,
    is_litellm_backend,
    resolve_effort_override_conflicts,
)
from tool_eval_bench.domain.matrix import (
    MatrixCellMetrics,
    MatrixCellOutcome,
    MatrixCellSpec,
    MatrixHighlights,
    MatrixPlan,
)
from tool_eval_bench.domain.models import RunContext, default_max_tokens
from tool_eval_bench.domain.redaction import is_sensitive_key, redact_url, redact_urls
from tool_eval_bench.domain.scenarios import ModelScoreSummary, ScenarioReportMetadata
from tool_eval_bench.storage.reports import MarkdownReporter
from tool_eval_bench.storage.reports._common import held_out_ids as _report_held_out_ids
from tool_eval_bench.storage.reports.matrix import write_matrix_sweep_report
from tool_eval_bench.utils.fingerprint import with_config_fingerprint
from tool_eval_bench.utils.ids import build_run_id

_HELD_OUT = "held out"


@dataclass(frozen=True, slots=True)
class FinalizedMatrixRun:
    """Artifacts and run ID written for one consolidated matrix sweep."""

    run_id: str
    report_path: Path
    json_path: Path


def load_matrix_spec_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON ``--matrix-file`` document from disk."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read --matrix-file '{path}': {exc}") from exc
    if not raw_text.strip():
        raise ValueError(f"--matrix-file '{path}' is empty")
    try:
        parsed = (
            json.loads(raw_text)
            if file_path.suffix.lower() == ".json"
            else yaml.safe_load(raw_text)
        )
    except (json.JSONDecodeError, yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"Invalid syntax in --matrix-file '{path}': {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"--matrix-file '{path}' must contain a YAML/JSON object at the top level, "
            f"got {type(parsed).__name__}"
        )
    return parsed


def build_cell_extra_params(
    cell: MatrixCellSpec,
    *,
    base_extra_params: Mapping[str, Any] | None = None,
    base_backend_kwargs: Mapping[str, Any] | None = None,
    wire_format: str,
    backend: str | None,
    base_url: str,
    model: str,
    effort_target: str = "auto",
) -> dict[str, Any]:
    """Build one cell's resolved ``extra_params`` with strict wire validation.

    Precedence matches standalone ``run`` mode:
    1. ``base_extra_params`` (e.g. ``--no-think``)
    2. cell/base sampling & effort flags (``effort``, ``top_p``, ``max_tokens``, ...)
    3. ``base_backend_kwargs`` (explicit base ``--backend-kwargs`` wins over non-swept
       base flags; swept keys colliding with ``base_backend_kwargs`` are already
       rejected by :func:`plan_matrix_sweep`)
    4. per-cell ``cell.backend_kwargs`` (from ``--matrix-file``), merged last.
    """
    extra: dict[str, Any] = copy.deepcopy(dict(base_extra_params or {}))
    if cell.effort is not None:
        effort_overlay = effort_extra_params(
            cell.effort,
            wire_format=wire_format,
            backend=backend,
            base_url=base_url,
            model=model,
            effort_target=effort_target,
        )
        extra = deep_merge_extra_params(extra, effort_overlay)

    for attr, key in (
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("repeat_penalty", "repetition_penalty"),
    ):
        val = getattr(cell, attr)
        if val is not None:
            extra[key] = val

    if cell.max_tokens is not None:
        extra["max_tokens"] = cell.max_tokens

    if base_backend_kwargs:
        extra = resolve_effort_override_conflicts(extra, base_backend_kwargs)

    if cell.backend_kwargs:
        extra = resolve_effort_override_conflicts(extra, cell.backend_kwargs)

    return extra


def resolve_matrix_wire_cells(
    plan: MatrixPlan,
    *,
    base_extra_params: Mapping[str, Any] | None = None,
    base_backend_kwargs: Mapping[str, Any] | None = None,
    wire_format: str,
    backend: str | None,
    base_url: str,
    model: str,
    effort_target: str = "auto",
) -> tuple[list[tuple[MatrixCellSpec, dict[str, Any]]], list[str]]:
    """Resolve every cell to its adapter wire payload, failing fast and deduplicating."""
    resolved: list[tuple[MatrixCellSpec, dict[str, Any]]] = []
    seen_wire: dict[str, str] = {}
    advisories: list[str] = []

    for cell in plan.cells:
        cell_extra = build_cell_extra_params(
            cell,
            base_extra_params=base_extra_params,
            base_backend_kwargs=base_backend_kwargs,
            wire_format=wire_format,
            backend=backend,
            base_url=base_url,
            model=model,
            effort_target=effort_target,
        )
        wire_extra = dict(cell_extra)
        if cell.seed is not None:
            wire_extra["seed"] = cell.seed
        _, wire_payload, _ = minimal_request(
            base_url,
            model,
            None,
            wire_format=wire_format,
            temperature=cell.temperature,
            max_tokens=default_max_tokens(cell_extra),
            extra_params=wire_extra,
            preserve_thinking=True,
        )
        wire_key = json.dumps(
            {"payload": wire_payload, "timeout_seconds": cell.timeout_seconds},
            sort_keys=True,
            separators=(",", ":"),
        )
        if wire_key in seen_wire:
            advisories.append(
                f"Skipped duplicate cell {cell.cell_id} ({cell.label}): identical resolved "
                f"wire payload to {seen_wire[wire_key]}."
            )
            continue
        new_id = f"C{len(resolved) + 1:02d}"
        kept_cell = cell if cell.cell_id == new_id else replace(cell, cell_id=new_id)
        seen_wire[wire_key] = f"{kept_cell.cell_id} ({kept_cell.label})"
        resolved.append((kept_cell, cell_extra))

    return resolved, advisories


def _redact_warnings(warnings: Iterable[str], held_out: frozenset[str]) -> list[str]:
    if not held_out:
        return [redact_urls(w) for w in warnings]
    out: list[str] = []
    for warning in warnings:
        matched = next(
            (sid for sid in held_out if warning.startswith((f"{sid} (", f"{sid}:"))),
            None,
        )
        out.append(f"{matched}: {_HELD_OUT}" if matched is not None else redact_urls(warning))
    return out


def _trial_completion_tokens(summary: ModelScoreSummary) -> int | None:
    gradable = [r for r in summary.scenario_results if not r.is_infrastructure_failure]
    vals = [r.completion_tokens for r in gradable if r.completion_tokens > 0]
    if not vals:
        return None
    return sum(vals)


def _median_float(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n % 2 == 1:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def summarize_cell_trials(
    summaries: Sequence[ModelScoreSummary],
    *,
    planned_trials: int,
    agg: Mapping[str, Any] | None = None,
    held_out: frozenset[str] = frozenset(),
) -> MatrixCellMetrics:
    """Aggregate quality, reliability, coverage, and token metrics for one cell."""
    completed_trials = len(summaries)
    excluded_scenario_count = sum(len(s.excluded_scenarios) for s in summaries)
    withheld_trials = sum(1 for s in summaries if s.final_score is None)
    completion_rate_mean = (
        round(mean(s.completion_rate for s in summaries), 1) if summaries else 0.0
    )

    union_warnings_raw: list[str] = []
    for s in summaries:
        for w in s.safety_warnings:
            if w not in union_warnings_raw:
                union_warnings_raw.append(w)
    safety_warnings = tuple(_redact_warnings(union_warnings_raw, held_out))
    safety_passed = not safety_warnings

    deploy_vals = [float(s.deployability) for s in summaries if s.deployability is not None]
    resp_vals = [float(s.responsiveness) for s in summaries if s.responsiveness is not None]
    lat_vals = [float(s.median_turn_ms) for s in summaries if s.median_turn_ms is not None]
    tok_vals = [float(s.total_tokens) for s in summaries if s.total_tokens > 0]
    comp_tok_vals = [
        float(ct) for s in summaries if (ct := _trial_completion_tokens(s)) is not None
    ]

    deployability_mean = round(mean(deploy_vals), 1) if deploy_vals else None
    responsiveness_mean = round(mean(resp_vals), 1) if resp_vals else None
    median_turn_ms = round(mean(lat_vals), 1) if lat_vals else None
    total_tokens_mean = round(mean(tok_vals), 1) if tok_vals else None
    completion_tokens_mean = round(mean(comp_tok_vals), 1) if comp_tok_vals else None

    ratings = [s.rating for s in summaries]
    rating = ratings[0] if ratings and len(set(ratings)) == 1 else ("varies" if ratings else "—")
    max_points = max((s.max_points for s in summaries), default=0)

    if planned_trials <= 1 or completed_trials <= 1:
        sole = summaries[0] if summaries else None
        final_mean = float(sole.final_score) if sole and sole.final_score is not None else None
        pts_mean = float(sole.total_points) if sole is not None else None
        gradable_count = (
            sum(1 for r in sole.scenario_results if not r.is_infrastructure_failure)
            if sole is not None
            else 0
        )
        full_coverage = (
            completed_trials == planned_trials
            and excluded_scenario_count == 0
            and withheld_trials == 0
            and final_mean is not None
        )
        return MatrixCellMetrics(
            final_score_mean=final_mean,
            final_score_stddev=None,
            final_score_median=final_mean,
            final_score_ci95=None,
            total_points_mean=pts_mean,
            total_points_stddev=None,
            max_points=max_points,
            rating=rating,
            pass_at_k=None,
            pass_hat_k=None,
            reliability_gap=None,
            flake_count=None,
            gradable_scenarios=gradable_count,
            flaky_scenario_ids=(),
            safety_passed=safety_passed,
            safety_warnings=safety_warnings,
            deployability_mean=deployability_mean,
            responsiveness_mean=responsiveness_mean,
            median_turn_ms=median_turn_ms,
            total_tokens_mean=total_tokens_mean,
            completion_tokens_mean=completion_tokens_mean,
            excluded_scenario_count=excluded_scenario_count,
            withheld_trials=withheld_trials,
            completion_rate_mean=completion_rate_mean,
            full_coverage=full_coverage,
        )

    # Multi-trial aggregation (exact B6 flake definition: pass_at_k and not pass_hat_k).
    points_by_scenario: dict[str, list[int]] = {}
    for summary in summaries:
        for result in summary.scenario_results:
            graded = points_by_scenario.setdefault(result.scenario_id, [])
            if not result.is_infrastructure_failure:
                graded.append(result.points)

    gradable_scenarios = 0
    pass_at_k_count = 0
    pass_hat_k_count = 0
    flaky_ids: list[str] = []
    for sid, pts in points_by_scenario.items():
        if not pts:
            continue
        gradable_scenarios += 1
        passed_once = any(p == 2 for p in pts)
        passed_always = all(p == 2 for p in pts)
        pass_at_k_count += int(passed_once)
        pass_hat_k_count += int(passed_always)
        if passed_once and not passed_always:
            flaky_ids.append(sid)

    pass_at_k = (
        round(100.0 * pass_at_k_count / gradable_scenarios, 1) if gradable_scenarios else 0.0
    )
    pass_hat_k = (
        round(100.0 * pass_hat_k_count / gradable_scenarios, 1) if gradable_scenarios else 0.0
    )
    reliability_gap = round(pass_at_k - pass_hat_k, 1)
    flake_count = len(flaky_ids)

    scores = [float(s.final_score) for s in summaries if s.final_score is not None]
    if agg and "final_score_mean" in agg:
        final_mean = agg["final_score_mean"]
        final_std = agg["final_score_stddev"]
        final_med = agg["final_score_median"]
        raw_ci = agg.get("final_score_ci95")
        final_ci = (float(raw_ci[0]), float(raw_ci[1])) if raw_ci is not None else None
        pts_mean = agg.get("total_points_mean")
        pts_std = agg.get("total_points_stddev")
    else:
        if len(scores) >= 2:
            final_mean = round(mean(scores), 1)
            final_std = round(stdev(scores), 1)
            final_med = round(_median_float(scores), 1)
            final_ci = None
        elif len(scores) == 1:
            final_mean = round(scores[0], 1)
            final_std = 0.0
            final_med = final_mean
            final_ci = (final_mean, final_mean)
        else:
            final_mean = final_std = final_med = None
            final_ci = None
        all_pts = [float(s.total_points) for s in summaries]
        pts_mean = round(mean(all_pts), 1)
        pts_std = round(stdev(all_pts), 1) if len(all_pts) >= 2 else 0.0

    full_coverage = (
        completed_trials == planned_trials
        and excluded_scenario_count == 0
        and withheld_trials == 0
        and final_mean is not None
    )

    return MatrixCellMetrics(
        final_score_mean=final_mean,
        final_score_stddev=final_std,
        final_score_median=final_med,
        final_score_ci95=final_ci,
        total_points_mean=pts_mean,
        total_points_stddev=pts_std,
        max_points=max_points,
        rating=rating,
        pass_at_k=pass_at_k,
        pass_hat_k=pass_hat_k,
        reliability_gap=reliability_gap,
        flake_count=flake_count,
        gradable_scenarios=gradable_scenarios,
        flaky_scenario_ids=tuple(flaky_ids),
        safety_passed=safety_passed,
        safety_warnings=safety_warnings,
        deployability_mean=deployability_mean,
        responsiveness_mean=responsiveness_mean,
        median_turn_ms=median_turn_ms,
        total_tokens_mean=total_tokens_mean,
        completion_tokens_mean=completion_tokens_mean,
        excluded_scenario_count=excluded_scenario_count,
        withheld_trials=withheld_trials,
        completion_rate_mean=completion_rate_mean,
        full_coverage=full_coverage,
    )


def detect_effort_noop_warnings(
    outcomes: Sequence[MatrixCellOutcome],
    *,
    wire_format: str = "openai",
    backend: str | None = None,
    base_url: str = "",
    effort_target: str = "auto",
) -> list[str]:
    """Emit N9 semantic warning when effort cells have near-identical completion tokens."""
    groups: dict[str, list[MatrixCellOutcome]] = {}
    for outcome in outcomes:
        if (
            outcome.status != "completed"
            or outcome.metrics is None
            or outcome.metrics.completion_tokens_mean is None
            or outcome.cell.effort is None
        ):
            continue
        other_key = json.dumps(
            {
                "temperature": outcome.cell.temperature,
                "max_tokens": outcome.cell.max_tokens,
                "timeout_seconds": outcome.cell.timeout_seconds,
                "top_p": outcome.cell.top_p,
                "top_k": outcome.cell.top_k,
                "min_p": outcome.cell.min_p,
                "repeat_penalty": outcome.cell.repeat_penalty,
                "seed": outcome.cell.seed,
                "backend_kwargs": outcome.cell.backend_kwargs,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        groups.setdefault(other_key, []).append(outcome)

    is_local_openai = (
        (wire_format or "openai").lower() == "openai"
        and not is_hosted_openai_endpoint(backend=backend, base_url=base_url)
        and not is_litellm_backend(backend=backend)
    )
    warnings: list[str] = []
    for group in groups.values():
        efforts = list(dict.fromkeys(o.cell.effort for o in group if o.cell.effort is not None))
        if len(efforts) < 2:
            continue
        tokens = [
            o.metrics.completion_tokens_mean
            for o in group
            if o.metrics is not None and o.metrics.completion_tokens_mean is not None
        ]
        if len(tokens) < 2:
            continue
        lo, hi = min(tokens), max(tokens)
        delta = hi - lo
        rel = delta / max(hi, 1.0)
        if rel < 0.05 and delta < 50.0:
            temp = group[0].cell.temperature
            msg = (
                f"Effort cells ({', '.join(efforts)} at t={temp:g}) produced nearly identical "
                f"mean completion tokens ({lo:.0f} to {hi:.0f}, delta {delta:.0f} tok / "
                f"{rel * 100:.1f}%): the server or chat template may be ignoring reasoning_effort."
            )
            if is_local_openai and effort_target != "chat-template":
                msg += " On local servers, try --effort-target chat-template."
            warnings.append(msg)
    return warnings


def select_matrix_highlights(
    outcomes: Sequence[MatrixCellOutcome],
    *,
    planned_trials: int,
    extra_warnings: Sequence[str] = (),
) -> MatrixHighlights:
    """Rank completed cells with B1 full-coverage gating and safety-first selection."""
    warnings = list(extra_warnings)
    completed: list[tuple[MatrixCellOutcome, MatrixCellMetrics]] = [
        (o, o.metrics)
        for o in outcomes
        if o.status == "completed"
        and o.metrics is not None
        and o.metrics.final_score_mean is not None
    ]
    if not completed:
        return MatrixHighlights(warnings=tuple(warnings))

    full = [(o, m) for o, m in completed if m.full_coverage]
    partial_fallback = not bool(full)
    eligible = full if full else completed
    if partial_fallback:
        warnings.insert(
            0,
            "No completed cell achieved 100% scenario coverage (0 excluded scenarios, "
            "0 withheld trials). Highlights fall back to coverage-weighted effective score "
            "(score * completion_rate / 100) and are marked partial-coverage.",
        )

    safe = [(o, m) for o, m in eligible if m.safety_passed]
    pool = safe if safe else eligible
    all_failed_safety = not bool(safe)

    def _eff_score(m: MatrixCellMetrics) -> float:
        base = m.final_score_mean or 0.0
        return base * (m.completion_rate_mean / 100.0) if partial_fallback else base

    def _eff_pass_hat(m: MatrixCellMetrics) -> float:
        base = m.pass_hat_k if m.pass_hat_k is not None else -1.0
        if base < 0:
            return base
        return base * (m.completion_rate_mean / 100.0) if partial_fallback else base

    def _eff_deploy(m: MatrixCellMetrics) -> float:
        base = m.deployability_mean if m.deployability_mean is not None else -1.0
        if base < 0:
            return base
        return base * (m.completion_rate_mean / 100.0) if partial_fallback else base

    def _grade_key(
        item: tuple[MatrixCellOutcome, MatrixCellMetrics],
    ) -> tuple[float, float, float, float, float, float]:
        _, m = item
        return (
            _eff_score(m),
            m.completion_rate_mean,
            _eff_pass_hat(m),
            -(m.final_score_stddev or 0.0),
            _eff_deploy(m),
            -(m.median_turn_ms if m.median_turn_ms is not None else float("inf")),
        )

    best_grade, bg_m = max(pool, key=_grade_key)

    most_consistent: MatrixCellOutcome | None = None
    mc_m: MatrixCellMetrics | None = None
    if planned_trials > 1:
        with_consistency = [(o, m) for o, m in pool if m.pass_hat_k is not None]
        if with_consistency:

            def _consistency_key(
                item: tuple[MatrixCellOutcome, MatrixCellMetrics],
            ) -> tuple[float, float, float, float, float, float]:
                _, m = item
                return (
                    _eff_pass_hat(m),
                    m.completion_rate_mean,
                    -(m.reliability_gap if m.reliability_gap is not None else float("inf")),
                    -(float(m.flake_count) if m.flake_count is not None else float("inf")),
                    -(m.final_score_stddev if m.final_score_stddev is not None else float("inf")),
                    _eff_score(m),
                )

            most_consistent, mc_m = max(with_consistency, key=_consistency_key)

    best_deploy: MatrixCellOutcome | None = None
    with_deploy = [(o, m) for o, m in pool if m.deployability_mean is not None]
    if with_deploy:

        def _deploy_key(
            item: tuple[MatrixCellOutcome, MatrixCellMetrics],
        ) -> tuple[float, float, float, float]:
            _, m = item
            return (
                _eff_deploy(m),
                m.completion_rate_mean,
                _eff_score(m),
                -(m.median_turn_ms if m.median_turn_ms is not None else float("inf")),
            )

        best_deploy, _ = max(with_deploy, key=_deploy_key)

    tradeoff_note: str | None = None
    if (
        most_consistent is not None
        and mc_m is not None
        and best_grade.cell.cell_id != most_consistent.cell.cell_id
        and (bg_m.final_score_mean != mc_m.final_score_mean or bg_m.pass_hat_k != mc_m.pass_hat_k)
    ):
        tradeoff_note = (
            f"{best_grade.cell.cell_id} ({best_grade.cell.label}) scored highest "
            f"({bg_m.final_score_mean:.1f}/100, Pass^{planned_trials} "
            f"{bg_m.pass_hat_k:.1f}%), while {most_consistent.cell.cell_id} "
            f"({most_consistent.cell.label}) was more consistent "
            f"(Pass^{planned_trials} {mc_m.pass_hat_k:.1f}%, Gap {mc_m.reliability_gap:.1f}pp, "
            f"score {mc_m.final_score_mean:.1f}/100)."
            if bg_m.final_score_mean is not None
            and bg_m.pass_hat_k is not None
            and mc_m.final_score_mean is not None
            and mc_m.pass_hat_k is not None
            and mc_m.reliability_gap is not None
            else (
                f"{best_grade.cell.cell_id} ({best_grade.cell.label}) leads on score while "
                f"{most_consistent.cell.cell_id} ({most_consistent.cell.label}) leads on consistency."
            )
        )

    return MatrixHighlights(
        best_grade_cell_id=best_grade.cell.cell_id,
        most_consistent_cell_id=most_consistent.cell.cell_id if most_consistent else None,
        best_deployability_cell_id=best_deploy.cell.cell_id if best_deploy else None,
        all_failed_safety=all_failed_safety,
        partial_coverage_fallback=partial_fallback,
        tradeoff_note=tradeoff_note,
        warnings=tuple(warnings),
    )


def redact_matrix_value(value: Any) -> Any:
    """Recursively mask sensitive keys and redact URLs in serialized matrix JSON."""
    if isinstance(value, str):
        return redact_urls(value)
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if is_sensitive_key(key_str):
                sanitized[key_str] = "***"
            else:
                sanitized[key_str] = redact_matrix_value(v)
        return sanitized
    if isinstance(value, list):
        return [redact_matrix_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_matrix_value(item) for item in value]
    return value


def _serialize_cell_outcome(
    outcome: MatrixCellOutcome,
    *,
    held_out: frozenset[str],
) -> dict[str, Any]:
    cell = outcome.cell
    m = outcome.metrics
    entry: dict[str, Any] = {
        "cell_id": cell.cell_id,
        "label": cell.label,
        "name": cell.name,
        "params": {
            "temperature": cell.temperature,
            "effort": cell.effort,
            "max_tokens": cell.max_tokens,
            "timeout_seconds": cell.timeout_seconds,
            "top_p": cell.top_p,
            "top_k": cell.top_k,
            "min_p": cell.min_p,
            "repeat_penalty": cell.repeat_penalty,
            "seed": cell.seed,
            "backend_kwargs": redact_matrix_value(cell.backend_kwargs),
        },
        "status": outcome.status,
        "planned_trials": outcome.planned_trials,
        "trials_completed": outcome.trials_completed,
        "run_ids": list(outcome.run_ids),
        "duration_seconds": round(outcome.duration_seconds, 2),
    }
    if outcome.http_status is not None:
        entry["http_status"] = outcome.http_status
    if outcome.error is not None:
        entry["error"] = redact_urls(outcome.error)
    if m is not None:
        entry["metrics"] = {
            "final_score_mean": m.final_score_mean,
            "final_score_stddev": m.final_score_stddev,
            "final_score_median": m.final_score_median,
            "final_score_ci95": list(m.final_score_ci95)
            if m.final_score_ci95 is not None
            else None,
            "total_points_mean": m.total_points_mean,
            "total_points_stddev": m.total_points_stddev,
            "max_points": m.max_points,
            "rating": m.rating,
            "pass_at_k": m.pass_at_k,
            "pass_hat_k": m.pass_hat_k,
            "reliability_gap": m.reliability_gap,
            "flake_count": m.flake_count,
            "gradable_scenarios": m.gradable_scenarios,
            "flaky_scenario_ids": list(m.flaky_scenario_ids),
            "safety_passed": m.safety_passed,
            "safety_warnings": _redact_warnings(m.safety_warnings, held_out),
            "deployability_mean": m.deployability_mean,
            "responsiveness_mean": m.responsiveness_mean,
            "median_turn_ms": m.median_turn_ms,
            "total_tokens_mean": m.total_tokens_mean,
            "completion_tokens_mean": m.completion_tokens_mean,
            "excluded_scenario_count": m.excluded_scenario_count,
            "withheld_trials": m.withheld_trials,
            "completion_rate_mean": m.completion_rate_mean,
            "full_coverage": m.full_coverage,
        }
    return entry


def build_matrix_json_payload(
    *,
    run_id: str,
    model: str,
    backend: str,
    server: str,
    wire_format: str,
    effort_target: str,
    scenario_selector: str,
    planned_cells: int,
    trials: int,
    outcomes: Sequence[MatrixCellOutcome],
    highlights: MatrixHighlights,
    varying_keys: Sequence[str] = (),
    advisories: Sequence[str] = (),
    interrupted: bool = False,
    no_preflight: bool = False,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the redacted, held-out-safe companion JSON sidecar payload."""
    held_out = frozenset(_report_held_out_ids(scenario_metadata))
    completed = sum(1 for o in outcomes if o.status == "completed")
    rejected = sum(1 for o in outcomes if o.status == "rejected")
    errored = sum(1 for o in outcomes if o.status in ("error", "interrupted"))

    payload: dict[str, Any] = {
        "run_id": run_id,
        "run_type": "matrix",
        "model": model,
        "backend": backend,
        "server": redact_url(server),
        "wire_format": wire_format,
        "effort_target": effort_target,
        "scenario_selector": scenario_selector,
        "planned_cells": planned_cells,
        "completed_cells": completed,
        "rejected_cells": rejected,
        "errored_cells": errored,
        "trials": trials,
        "interrupted": interrupted,
        "no_preflight": no_preflight,
        "varying_keys": list(varying_keys),
        "advisories": [redact_urls(a) for a in advisories],
        "warnings": [redact_urls(w) for w in highlights.warnings],
        "highlights": {
            "best_grade_cell_id": highlights.best_grade_cell_id,
            "most_consistent_cell_id": highlights.most_consistent_cell_id,
            "best_deployability_cell_id": highlights.best_deployability_cell_id,
            "all_failed_safety": highlights.all_failed_safety,
            "partial_coverage_fallback": highlights.partial_coverage_fallback,
            "tradeoff_note": (
                redact_urls(highlights.tradeoff_note) if highlights.tradeoff_note else None
            ),
        },
        "cells": [_serialize_cell_outcome(o, held_out=held_out) for o in outcomes],
    }
    if scenario_packs:
        payload["scenario_packs"] = [
            {
                "name": pack.get("name"),
                "scenario_count": pack.get("scenario_count"),
                "content_hash": pack.get("content_hash"),
            }
            for pack in scenario_packs
        ]
    if held_out:
        payload["held_out_scenario_count"] = len(held_out)
    return payload


def finalize_matrix_run(
    *,
    model: str,
    display_name: str,
    backend: str,
    base_url: str,
    wire_format: str,
    effort_target: str,
    scenario_selector: str,
    scenario_ids: Sequence[str],
    planned_cells: int,
    trials: int,
    outcomes: Sequence[MatrixCellOutcome],
    highlights: MatrixHighlights,
    varying_keys: Sequence[str] = (),
    advisories: Sequence[str] = (),
    label: str | None = None,
    run_context: RunContext | None = None,
    output_dir: str | None = None,
    interrupted: bool = False,
    no_preflight: bool = False,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
) -> FinalizedMatrixRun:
    """Write Matrix Summary Markdown + companion JSON BEFORE persisting SQLite.

    If SQLite persistence fails, both the ``.md`` report and ``.json`` sidecar
    are unlinked so no orphaned artifacts remain on disk.
    """
    metadata = run_context.to_dict() if run_context is not None else {}
    raw_config: dict[str, Any] = {
        "model": model,
        "base_url": redact_url(base_url),
        "mode": "matrix",
        "wire_format": wire_format,
        "effort_target": effort_target,
        "planned_cells": planned_cells,
        "trials": trials,
        "scenarios": list(scenario_ids),
        "varying_keys": list(varying_keys),
    }
    if scenario_packs:
        raw_config["scenario_packs"] = [
            {
                "name": pack.get("name"),
                "scenario_count": pack.get("scenario_count"),
                "content_hash": pack.get("content_hash"),
            }
            for pack in scenario_packs
        ]
    config = with_config_fingerprint(raw_config, metadata)
    run_id = build_run_id(config)
    if label:
        metadata["label"] = label

    json_payload = build_matrix_json_payload(
        run_id=run_id,
        model=display_name,
        backend=backend,
        server=base_url,
        wire_format=wire_format,
        effort_target=effort_target,
        scenario_selector=scenario_selector,
        planned_cells=planned_cells,
        trials=trials,
        outcomes=outcomes,
        highlights=highlights,
        varying_keys=varying_keys,
        advisories=advisories,
        interrupted=interrupted,
        no_preflight=no_preflight,
        scenario_metadata=scenario_metadata,
        scenario_packs=scenario_packs,
    )

    completed_count = json_payload["completed_cells"]
    status = "interrupted" if interrupted else ("completed" if completed_count > 0 else "failed")
    run_data: dict[str, Any] = {
        "run_id": run_id,
        "run_type": "matrix",
        "status": status,
        "config": config,
        "scores": {
            "planned_cells": planned_cells,
            "completed_cells": completed_count,
            "rejected_cells": json_payload["rejected_cells"],
            "errored_cells": json_payload["errored_cells"],
            "trials": trials,
            "interrupted": interrupted,
            "no_preflight": no_preflight,
            "varying_keys": list(varying_keys),
            "highlights": json_payload["highlights"],
            "warnings": json_payload["warnings"],
            "cells": json_payload["cells"],
        },
        "metadata": metadata,
    }

    root = MarkdownReporter(root=output_dir).root
    written_json_path: list[Path] = []

    def _write_artifacts() -> Path:
        md_path = write_matrix_sweep_report(
            root,
            run_id=run_id,
            model=display_name,
            backend=backend,
            server=base_url,
            wire_format=wire_format,
            effort_target=effort_target,
            scenario_selector=scenario_selector,
            planned_cells=planned_cells,
            trials=trials,
            outcomes=outcomes,
            highlights=highlights,
            varying_keys=varying_keys,
            advisories=advisories,
            label=label,
            run_context=run_context,
            interrupted=interrupted,
            no_preflight=no_preflight,
            scenario_metadata=scenario_metadata,
            scenario_packs=scenario_packs,
        )
        json_path = md_path.with_suffix(".json")
        json_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")
        written_json_path.append(json_path)
        return md_path

    try:
        finalize_completed_run(
            run_data,
            write_report=_write_artifacts,
            persist=run_queries.persist_run,
        )
    except BaseException:
        if written_json_path:
            try:
                written_json_path[0].unlink(missing_ok=True)
            except OSError:
                pass
        raise

    report_path = Path(run_data["report_path"])
    json_path = written_json_path[0] if written_json_path else report_path.with_suffix(".json")
    return FinalizedMatrixRun(run_id=run_id, report_path=report_path, json_path=json_path)
