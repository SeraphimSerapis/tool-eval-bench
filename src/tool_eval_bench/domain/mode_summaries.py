"""Shared pure mode summary projections and finite-number coercion helpers.

Both compact SQLite summary projection (``storage._migrations``) and full run
readers (``application.run_summary``, ``application.card_data``) share this
module so perf, spec-bench, needle, matrix, and accuracy aggregation rules
stay in one place without violating layer import boundaries.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from tool_eval_bench.domain.card import (
    AccuracyResult,
    NeedleCell,
    NeedleSummary,
    PerfPoint,
)

ACCURACY_RUN_NAMES: Mapping[str, str] = {
    "gsm8k": "GSM8K",
    "mmlu": "MMLU",
    "mmlu-pro": "MMLU-Pro",
    "ifeval": "IFEval",
}

ACCURACY_SCORE_FIELDS: tuple[str, ...] = (
    "correct",
    "prompts_passed",
    "total",
    "errors",
    "accuracy",
    "n_shots",
    "dataset_size",
    "dataset",
)

KL_OVERALL_SUMMARY_FIELDS: tuple[str, ...] = (
    "top1_agreement_rate",
    "mean_kl_lb_nats",
    "mean_kl_lb_is_infinite",
    "p95_kl_lb_nats",
    "p95_kl_lb_is_infinite",
)


def finite_number(value: Any) -> float | None:
    """Return a finite number (preserving ``int`` vs ``float``), or ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def finite_float(value: Any) -> float | None:
    """Return a finite ``float``, or ``None`` for booleans, non-numbers, or NaN/Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def finite_int(value: Any) -> int | None:
    """Return an ``int`` from a finite non-boolean number, or ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if math.isfinite(value) else None


def nonempty_str(value: Any) -> str | None:
    """Return *value* when it is a non-blank string, else ``None``."""
    return value if isinstance(value, str) and value.strip() else None


def coerce_int(value: Any, default: int = 0) -> int:
    """Defensively coerce *value* to ``int``, returning *default* on malformed input."""
    if value is None or value == "" or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(value) else default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def coerce_float(value: Any, default: float = 0.0) -> float:
    """Defensively coerce *value* to finite ``float``, returning *default* on malformed input."""
    if value is None or value == "" or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def mean_finite(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """Return the arithmetic mean of finite numeric values for *key* across *rows*."""
    values = [num for row in rows if (num := finite_float(row.get(key))) is not None]
    return fmean(values) if values else None


def _mean_coerced(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return fmean(coerce_float(row.get(key)) for row in rows)


def aggregate_perf_points(rows: Sequence[Mapping[str, Any]]) -> tuple[PerfPoint, ...]:
    """Average stored throughput rows per ``(depth, concurrency)`` cell.

    Stored ``tg_tps`` is per request at concurrency 1 and the batch total
    above it. Newer rows also store the measured per-request rate as
    ``tg_req_tps``; when every decode row in a cell carries a finite
    ``tg_req_tps``, that measured mean is used, otherwise per-request decode
    speed falls back to ``tg_total / concurrency``.

    Under prefix caching a cell has both context-load rows
    (``is_context_prefill``) and warm inference rows. When both exist, cold
    prefill and TTFT come from the context-load rows, ``cached_ttft_ms`` comes
    from the warm rows, and decode speed comes from the warm rows.
    """
    cells: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        concurrency = max(coerce_int(row.get("concurrency") or 1, 1), 1)
        depth = coerce_int(row.get("requested_depth") or row.get("depth") or 0, 0)
        cells[(depth, concurrency)].append(row)

    points: list[PerfPoint] = []
    for (depth, concurrency), cell_rows in sorted(cells.items()):
        cold = [row for row in cell_rows if row.get("is_context_prefill")]
        warm = [row for row in cell_rows if not row.get("is_context_prefill")]
        decode_rows = warm or cold
        prefill_rows = cold if cold and warm else decode_rows
        tg_total = _mean_coerced(decode_rows, "tg_tps")
        measured = all(finite_float(row.get("tg_req_tps")) is not None for row in decode_rows)
        tg_request = (
            _mean_coerced(decode_rows, "tg_req_tps") if measured else tg_total / concurrency
        )
        points.append(
            PerfPoint(
                depth=depth,
                concurrency=concurrency,
                pp_tps=_mean_coerced(prefill_rows, "pp_tps"),
                tg_tps=tg_request,
                tg_tps_total=tg_total,
                ttft_ms=_mean_coerced(prefill_rows, "ttft_ms"),
                cached_ttft_ms=_mean_coerced(warm, "ttft_ms") if cold and warm else None,
                pp_estimated=any(row.get("pp_estimated") for row in prefill_rows),
                # At concurrency 1 the stored rate is already per request.
                tg_estimated=not measured and concurrency > 1,
                stream_buffered=any(bool(row.get("stream_buffered")) for row in cell_rows),
            )
        )
    return tuple(points)


def select_perf_headline_point(points: Sequence[PerfPoint]) -> PerfPoint | None:
    """Pick the single-concurrency shallowest-depth point (or shallowest overall)."""
    if not points:
        return None
    single = [point for point in points if point.concurrency == 1] or list(points)
    return min(single, key=lambda point: point.depth)


@dataclass(frozen=True)
class SpecBenchSummary:
    """Aggregated headline metrics for a ``spec-bench`` run."""

    effective_tg_tps: float
    acceptance_rate: float | None = None
    speedup_ratio: float | None = None


def summarize_spec_bench(scores: Mapping[str, Any]) -> SpecBenchSummary | None:
    """Compute finite mean effective decode, acceptance rate, and speedup."""
    raw_results = scores.get("results")
    if not isinstance(raw_results, list):
        return None
    rows = [row for row in raw_results if isinstance(row, Mapping)]
    effective = mean_finite(rows, "effective_tg_tps") or mean_finite(rows, "tg_tps")
    if effective is None:
        return None
    return SpecBenchSummary(
        effective_tg_tps=effective,
        acceptance_rate=mean_finite(rows, "acceptance_rate"),
        speedup_ratio=mean_finite(rows, "speedup_ratio"),
    )


def summarize_needle(scores: Mapping[str, Any]) -> NeedleSummary:
    """Build a :class:`NeedleSummary` from a needle run's ``scores`` mapping."""
    raw_cells = scores.get("cells")
    cells = (
        tuple(
            NeedleCell(
                context_tokens=coerce_int(cell.get("context_tokens"), 0),
                depth_percent=coerce_float(cell.get("depth_percent"), 0.0),
                found=bool(cell.get("found")) and not cell.get("error"),
                error=bool(cell.get("error")),
            )
            for cell in raw_cells
            if isinstance(cell, Mapping)
        )
        if isinstance(raw_cells, (list, tuple))
        else ()
    )
    flagged = sum(cell.error for cell in cells)
    errors = max(flagged, finite_int(scores.get("errors")) or 0)
    total = len(cells) if cells else finite_int(scores.get("total"))
    found = sum(cell.found for cell in cells) if cells else finite_int(scores.get("retrieved"))
    if total is not None and found is not None:
        answered = total - errors
        if answered > 0:
            accuracy = found / answered
        else:
            # Preserve 0.0 when cells carry explicit error flags; for count-only
            # legacy runs use NaN so renderers can distinguish 0 answered from
            # 0% retrieved across answered cells.
            accuracy = 0.0 if cells else math.nan
    else:
        stored = finite_float(scores.get("accuracy"))
        accuracy = stored / 100 if stored is not None else 0.0
    return NeedleSummary(
        cells=cells,
        accuracy=accuracy,
        effective_context=finite_int(scores.get("effective_context")),
        errors=errors,
    )


def matrix_best_score(scores: Mapping[str, Any]) -> float | None:
    """Return the highlighted best-grade score, or the max finite cell score."""
    raw_cells = scores.get("cells")
    cells = [c for c in raw_cells if isinstance(c, Mapping)] if isinstance(raw_cells, list) else []
    if not cells:
        return None
    highlights = scores.get("highlights")
    best_id = highlights.get("best_grade_cell_id") if isinstance(highlights, Mapping) else None
    best_cell = next((c for c in cells if c.get("cell_id") == best_id), None)
    best_score: float | None = None
    if best_cell is not None and isinstance(best_cell.get("metrics"), Mapping):
        best_score = finite_float(best_cell["metrics"].get("final_score_mean"))
    if best_score is None:
        candidate_scores = [
            score
            for c in cells
            if isinstance(c.get("metrics"), Mapping)
            and (score := finite_float(c["metrics"].get("final_score_mean"))) is not None
        ]
        if not candidate_scores:
            return None
        best_score = max(candidate_scores)
    return best_score


def summarize_accuracy(
    name: str,
    scores: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> AccuracyResult | None:
    """Build an :class:`AccuracyResult` from stored accuracy counts or fallback score."""
    correct = finite_int(scores.get("correct"))
    if correct is None:
        correct = finite_int(scores.get("prompts_passed"))
    total = finite_int(scores.get("total"))
    errors = max(finite_int(scores.get("errors")) or 0, 0)
    stored = scores.get("accuracy")
    if correct is not None and total is not None:
        answered = total - errors
        accuracy = correct / answered if answered > 0 else math.nan
    elif (stored_num := finite_float(stored)) is not None:
        accuracy = stored_num / 100
    else:
        return None

    cfg = config if isinstance(config, Mapping) else {}
    shots = finite_int(scores.get("n_shots"))
    if shots is None:
        shots = finite_int(cfg.get("n_shots"))
    dataset = finite_int(scores.get("dataset_size"))
    unit = "prompts" if name == "IFEval" else "q"
    parts: list[str] = []
    if total and dataset and total < dataset:
        parts.append(f"{total:,} of {dataset:,} {unit}")
    elif total:
        parts.append(f"{total:,} {unit}")
    if shots is not None and name != "IFEval":
        parts.append(f"{shots}-shot")
    if name == "MMLU-Pro":
        variant = nonempty_str(scores.get("dataset")) or nonempty_str(cfg.get("dataset"))
        if variant is not None:
            parts.append(variant.strip())
    return AccuracyResult(
        name=name,
        accuracy=accuracy,
        detail=", ".join(parts) or None,
        errors=errors,
        items=total,
    )


def _project_perf(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    raw_results = scores.get("results")
    if not isinstance(raw_results, list):
        return
    best = select_perf_headline_point(aggregate_perf_points(raw_results))
    if best is None:
        return
    summary["results"] = [
        {
            "depth": best.depth,
            "concurrency": best.concurrency,
            "tg_tps": best.tg_tps_total,
            "tg_req_tps": best.tg_tps,
        }
    ]


def _project_spec_bench(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    spec = summarize_spec_bench(scores)
    if spec is None:
        return
    compact_row: dict[str, Any] = {
        "effective_tg_tps": spec.effective_tg_tps,
        "tg_tps": spec.effective_tg_tps,
    }
    if spec.acceptance_rate is not None:
        compact_row["acceptance_rate"] = spec.acceptance_rate
    if spec.speedup_ratio is not None:
        compact_row["speedup_ratio"] = spec.speedup_ratio
    summary["results"] = [compact_row]


def _project_needle(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    needle = summarize_needle(scores)
    if needle.cells:
        total = len(needle.cells)
        found = sum(cell.found for cell in needle.cells)
        if total - needle.errors > 0:
            summary["total"] = total
            summary["retrieved"] = found
            summary["errors"] = needle.errors
        else:
            # Preserve non-empty cells semantics: summarize_needle returns
            # 0.0 (not NaN) when cells are present even if every cell errored.
            summary["cells"] = [
                {"context_tokens": 0, "depth_percent": 0.0, "found": False, "error": True}
            ]
            summary["errors"] = 1
        if "effective_context" in scores:
            summary["effective_context"] = scores["effective_context"]
        return
    for key in ("total", "retrieved", "errors", "accuracy", "effective_context"):
        if key in scores:
            summary[key] = scores[key]


def _project_matrix(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    best_score = matrix_best_score(scores)
    if best_score is None:
        return
    summary["cells"] = [{"cell_id": "best", "metrics": {"final_score_mean": best_score}}]
    summary["highlights"] = {"best_grade_cell_id": "best"}
    for key in ("completed_cells", "planned_cells"):
        if key in scores:
            summary[key] = scores[key]


def build_mode_summary(
    run_type: str,
    scores: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact summary fields for a non-``tool_eval`` scores mapping."""
    summary: dict[str, Any] = {}
    for key in ("final_score", "rating"):
        if key in scores:
            summary[key] = scores[key]
    raw_warnings = scores.get("safety_warnings")
    if isinstance(raw_warnings, list) and raw_warnings:
        summary["safety_warnings_count"] = len(raw_warnings)
    raw_scenarios = scores.get("scenario_results")
    if isinstance(raw_scenarios, list) and raw_scenarios:
        summary["scenario_results_count"] = len(raw_scenarios)

    if run_type == "perf":
        _project_perf(scores, summary)
    elif run_type == "spec-bench":
        _project_spec_bench(scores, summary)
    elif run_type == "context-pressure":
        for key in ("breaking_point", "first_degradation"):
            if key in scores:
                summary[key] = scores[key]
    elif run_type == "needle":
        _project_needle(scores, summary)
    elif run_type == "kl-drift":
        overall = scores.get("overall_weighted")
        if isinstance(overall, Mapping):
            summary["overall_weighted"] = {
                key: overall[key] for key in KL_OVERALL_SUMMARY_FIELDS if key in overall
            }
    elif run_type == "matrix":
        _project_matrix(scores, summary)
    elif run_type in ACCURACY_RUN_NAMES:
        for key in ACCURACY_SCORE_FIELDS:
            if key in scores:
                summary[key] = scores[key]
        if isinstance(config, Mapping):
            if finite_int(scores.get("n_shots")) is None:
                cfg_shots = finite_int(config.get("n_shots"))
                if cfg_shots is not None:
                    summary["n_shots"] = cfg_shots
            if run_type == "mmlu-pro" and nonempty_str(scores.get("dataset")) is None:
                cfg_dataset = nonempty_str(config.get("dataset"))
                if cfg_dataset is not None:
                    summary["dataset"] = cfg_dataset
    elif "accuracy" in scores:
        summary["accuracy"] = scores["accuracy"]
    return summary
