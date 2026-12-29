"""Pure-domain descriptive and multi-trial statistics helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean, stdev
from statistics import median as _statistics_median
from typing import Any

from tool_eval_bench.domain.scenarios import ModelScoreSummary

__all__ = [
    "_T_975",
    "aggregate_trials",
    "median",
    "percentile",
    "trial_mean_ci95",
]

# 97.5% quantiles of Student's t for 1 to 30 degrees of freedom. More trials use
# the last value, which makes the interval at most 4.2% too wide, never too narrow.
# fmt: off
_T_975 = (
    12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
    2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
    2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423,
)
# fmt: on


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]; 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence."""
    return float(_statistics_median(values))


def trial_mean_ci95(scores: Sequence[float]) -> tuple[float, float] | None:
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


def aggregate_trials(summaries: Sequence[ModelScoreSummary]) -> dict[str, Any]:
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

    scenario_stats: dict[str, dict[str, Any]] = {}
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
    category_stats: dict[str, dict[str, Any]] = {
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
