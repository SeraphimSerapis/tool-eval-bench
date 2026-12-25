"""Trial aggregation helpers used by CLI output modes."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tool_eval_bench.domain.scenarios import AuditPhase, ScenarioDefinition, ScenarioResult

# 97.5% quantiles of Student's t for 1 to 30 degrees of freedom. More trials use
# the last value, which makes the interval at most 4.2% too wide, never too narrow.
# fmt: off
_T_975 = (
    12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
    2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
    2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423,
)
# fmt: on


def _scenario_start_event(
    scenario: ScenarioDefinition, idx: int, total: int, *, title: str
) -> None:
    message = {
        "event": "scenario_start",
        "scenario_id": scenario.id,
        "title": title,
        "category": scenario.category.value,
        "index": idx,
        "total": total,
    }
    sys.stderr.write(json.dumps(message) + "\n")
    sys.stderr.flush()


async def stderr_progress_start(scenario: ScenarioDefinition, idx: int, total: int) -> None:
    """Emit a JSONL progress event when a scenario starts.

    A held-out pack scenario's title is withheld: it names the prompt, and
    stderr is what CI logs capture.
    """
    title = "held out" if scenario.held_out else scenario.title
    _scenario_start_event(scenario, idx, total, title=title)


async def stderr_progress_start_unredacted(
    scenario: ScenarioDefinition, idx: int, total: int
) -> None:
    """The ``scenario_start`` event with every title, for ``--include-held-out``."""
    _scenario_start_event(scenario, idx, total, title=scenario.title)


async def stderr_progress_result(
    scenario: ScenarioDefinition, result: ScenarioResult, idx: int, total: int
) -> None:
    """Emit a JSONL progress event when a scenario completes."""
    message = {
        "event": "scenario_result",
        "scenario_id": scenario.id,
        "status": result.status.value,
        "points": result.points,
        "index": idx,
        "total": total,
        "duration_seconds": round(result.duration_seconds, 2),
    }
    sys.stderr.write(json.dumps(message) + "\n")
    sys.stderr.flush()


async def stderr_progress_audit(
    scenario: ScenarioDefinition, result: ScenarioResult, phase: AuditPhase
) -> None:
    """Emit summary-only judge events; never send raw audit evidence to stderr."""
    if not result.was_decision_audited:
        return
    audit = result.decision_audit or {}
    message: dict[str, Any] = {
        "event": "decision_audit_start" if phase == "started" else "decision_audit_result",
        "scenario_id": scenario.id,
        "model": audit.get("model"),
        "check_id": audit.get("check_id"),
    }
    if phase != "started":
        for key in (
            "status",
            "choice",
            "probabilities",
            "disagreement",
            "elapsed_ms",
            "error_type",
        ):
            if key in audit:
                message[key] = audit[key]
        if phase == "reused":
            message["reused"] = True
    sys.stderr.write(json.dumps(message) + "\n")
    sys.stderr.flush()


def write_json_output(
    payload: dict[str, Any],
    *,
    json_file: str | None = None,
    completion_event: dict[str, Any] | None = None,
) -> None:
    """Serialize *payload* as strict RFC 8259 JSON to *json_file* or stdout."""
    text = json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n"
    if json_file:
        output = Path(json_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        if completion_event is not None:
            sys.stderr.write(json.dumps(completion_event, allow_nan=False) + "\n")
            sys.stderr.flush()
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def emit_json_output(
    data: dict[str, Any], *, json_file: str | None = None, failed: bool = False
) -> None:
    """Write a versioned result envelope to stdout or a file.

    A *failed* run writes its error envelope the same way but emits no
    ``benchmark_complete`` event; the caller reports the failure itself.
    """
    from tool_eval_bench.api import format_result

    envelope = format_result(data)
    completion_event = (
        {
            "event": "benchmark_complete",
            "json_file": str(Path(json_file)),
            "final_score": envelope.get("final_score"),
        }
        if json_file and not failed
        else None
    )
    write_json_output(envelope, json_file=json_file, completion_event=completion_event)


def trial_mean_ci95(scores: list[float]) -> tuple[float, float] | None:
    """Return a 95% Student-t interval for the mean 0-100 score of repeated trials.

    It covers how much the score moves when the same scenarios run again, not
    how it would move on other scenarios. The bounds stop at 0 and 100 because
    the mean score cannot lie outside them. Returns ``None`` when the trials
    show no spread (one score, or every score equal): the interval would have
    zero width, which reads as certainty that so few trials cannot give.
    """
    if not all(math.isfinite(score) for score in scores) or len(set(scores)) < 2:
        return None
    degrees_of_freedom = len(scores) - 1
    t = _T_975[min(degrees_of_freedom, len(_T_975)) - 1]
    center = mean(scores)
    margin = t * stdev(scores) / math.sqrt(len(scores))
    return (
        round(min(100.0, max(0.0, center - margin)), 1),
        round(max(0.0, min(100.0, center + margin)), 1),
    )


def median(values: list[float]) -> float:
    """Return the median of a non-empty sequence."""
    ordered = sorted(values)
    size = len(ordered)
    if size % 2 == 1:
        return ordered[size // 2]
    return (ordered[size // 2 - 1] + ordered[size // 2]) / 2


def aggregate_trials(summaries: list) -> dict:
    """Compute score, category, and reliability statistics across trials.

    Per-scenario points, Pass@k, and Pass^k read only gradable results: an
    infrastructure failure (timeout, connection error, 5xx) is excluded from a
    trial's score, so it is excluded here too rather than counted as a miss. A
    scenario no trial could grade drops out of the Pass@k and Pass^k
    denominators. Scenarios and categories come from every trial, not only the
    first.
    """
    count = len(summaries)
    if count <= 1:
        return {}

    final_scores = [summary.final_score for summary in summaries if summary.final_score is not None]
    withheld_trials = count - len(final_scores)
    total_points = [summary.total_points for summary in summaries]
    if len(final_scores) >= 2:
        score_floats = [float(score) for score in final_scores]
        final_score_mean: float | None = round(mean(final_scores), 1)
        final_score_stddev: float | None = round(stdev(final_scores), 1)
        final_score_median: float | None = round(median(score_floats), 1)
        final_score_ci95: tuple[float, float] | None = trial_mean_ci95(score_floats)
    elif len(final_scores) == 1:
        sole = round(float(final_scores[0]), 1)
        final_score_mean = sole
        final_score_stddev = 0.0
        final_score_median = sole
        final_score_ci95 = None
    else:
        final_score_mean = None
        final_score_stddev = None
        final_score_median = None
        final_score_ci95 = None

    points_by_scenario: dict[str, list[int]] = {}
    for summary in summaries:
        for result in summary.scenario_results:
            graded = points_by_scenario.setdefault(result.scenario_id, [])
            if not result.is_infrastructure_failure:
                graded.append(result.points)

    scenario_stats: dict[str, dict] = {}
    pass_at_k_count = 0
    pass_hat_k_count = 0
    for scenario_id, points in points_by_scenario.items():
        if not points:
            continue
        passed_once = any(point == 2 for point in points)
        passed_always = all(point == 2 for point in points)
        pass_at_k_count += passed_once
        pass_hat_k_count += passed_always
        scenario_stats[scenario_id] = {
            "mean": round(mean(points), 2),
            "stddev": round(stdev(points), 2) if len(points) > 1 else 0.0,
            "points": points,
            "pass_at_k": passed_once,
            "pass_hat_k": passed_always,
        }

    percentages_by_category: dict[Any, list[float]] = {}
    labels: dict[Any, str] = {}
    for summary in summaries:
        for category_score in summary.category_scores:
            labels.setdefault(category_score.category, category_score.label)
            percentages_by_category.setdefault(category_score.category, []).append(
                category_score.percent
            )
    category_stats: dict[str, dict] = {
        category.value: {
            "label": labels[category],
            "mean_percent": round(mean(percentages), 1),
            "stddev_percent": round(stdev(percentages), 1) if len(percentages) > 1 else 0.0,
        }
        for category, percentages in percentages_by_category.items()
    }

    total_scenarios = len(scenario_stats)
    pass_at_k = round(100 * pass_at_k_count / total_scenarios, 1) if total_scenarios else 0.0
    pass_hat_k = round(100 * pass_hat_k_count / total_scenarios, 1) if total_scenarios else 0.0
    agg: dict[str, Any] = {
        "trials": count,
        "final_score_mean": final_score_mean,
        "final_score_stddev": final_score_stddev,
        "final_score_median": final_score_median,
        "final_score_ci95": final_score_ci95,
        "total_points_mean": round(mean(total_points), 1),
        "total_points_stddev": round(stdev(total_points), 1),
        "pass_at_k": pass_at_k,
        "pass_hat_k": pass_hat_k,
        "reliability_gap": round(pass_at_k - pass_hat_k, 1),
        "per_scenario": scenario_stats,
        "per_category": category_stats,
    }
    if withheld_trials > 0:
        agg["withheld_trials"] = withheld_trials
    return agg
