"""Paired 3-tier statistical comparison shared by the CLI and web UI.

Binary McNemar's test collapses 3-tier scenario scores of 0, 1, and 2 into pass
vs not-pass, missing partial-credit transitions between 0 and 1. This module
computes paired percentage-point deltas, deterministic paired
percentile-bootstrap confidence intervals, and an exact two-sided binomial sign
test over 3-tier point changes while excluding transient infrastructure
failures.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from tool_eval_bench.application.leaderboard import (
    comparability_warnings,
    compute_mcnemar_stats,
)
from tool_eval_bench.application.leaderboard import (
    is_infrastructure_failure_dict as is_infrastructure_failure_dict,
)


class DeltaOutcome(StrEnum):
    """Per-scenario comparison outcome between two benchmark runs."""

    REMOVED = "removed"
    ADDED = "added"
    EXCLUDED = "excluded"
    IMPROVED = "improved"
    REGRESSED = "regressed"
    UNCHANGED = "unchanged"


_RUBRIC_VERSION_FIELDS: tuple[tuple[str, str], ...] = (
    ("eval_rubric_version", "Eval rubric version"),
    ("locale_version", "Locale version"),
    ("noise_version", "Noise version"),
)


def _nonempty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def compare_comparability_warnings(
    run_a: Mapping[str, Any],
    run_b: Mapping[str, Any],
) -> list[str]:
    """Return deterministic comparability warnings for a pair of runs.

    Surfaces per-run warnings for Run A and Run B plus cross-run rubric or
    version mismatches when the two runs were graded under different rules.
    """
    warnings: list[str] = []
    for warning in comparability_warnings(run_a):
        warnings.append(f"Run A: {warning}")
    for warning in comparability_warnings(run_b):
        warnings.append(f"Run B: {warning}")

    raw_meta_a = run_a.get("metadata")
    raw_meta_b = run_b.get("metadata")
    meta_a: Mapping[str, Any] = raw_meta_a if isinstance(raw_meta_a, Mapping) else {}
    meta_b: Mapping[str, Any] = raw_meta_b if isinstance(raw_meta_b, Mapping) else {}

    has_rubric_a = _nonempty_str(meta_a.get("eval_rubric_version")) is not None
    has_rubric_b = _nonempty_str(meta_b.get("eval_rubric_version")) is not None

    if has_rubric_a or has_rubric_b:
        for field, label in _RUBRIC_VERSION_FIELDS:
            va = _nonempty_str(meta_a.get(field))
            vb = _nonempty_str(meta_b.get(field))
            if va != vb:
                warnings.append(
                    f"{label} mismatch ({va or 'unversioned'} vs {vb or 'unversioned'})"
                )
    else:
        for field, label in (("tool_version", "Tool version"), ("git_sha", "Git SHA")):
            va = _nonempty_str(meta_a.get(field))
            vb = _nonempty_str(meta_b.get(field))
            if va != vb and (va is not None or vb is not None):
                warnings.append(f"{label} mismatch ({va or 'unknown'} vs {vb or 'unknown'})")

    return list(dict.fromkeys(warnings))


def _effective_run_for_warnings(
    run: Mapping[str, Any] | None,
    result_map: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Attach scenario results from *result_map* when *run* does not carry them."""
    if run is None:
        return {"scores": {"scenario_results": list(result_map.values())}}
    raw_scores = run.get("scores")
    scores = dict(raw_scores) if isinstance(raw_scores, Mapping) else {}
    if "scenario_results" not in scores and result_map:
        scores["scenario_results"] = list(result_map.values())
        return {**run, "scores": scores}
    return run


def _result_points(result: Mapping[str, Any]) -> int:
    raw = result.get("points")
    if isinstance(raw, bool) or raw is None:
        return 0
    return int(raw)


def extract_result_maps(
    results_a: Sequence[Mapping[str, Any]],
    results_b: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], list[str]]:
    """Build scenario lookup maps and ordered union of scenario IDs for two runs."""
    # Stored rows are untrusted JSON: skip non-objects rather than letting a
    # string's substring test or a None row raise.
    map_a = {
        str(r["scenario_id"]): r for r in results_a if isinstance(r, Mapping) and "scenario_id" in r
    }
    map_b = {
        str(r["scenario_id"]): r for r in results_b if isinstance(r, Mapping) and "scenario_id" in r
    }
    all_ids = list(dict.fromkeys([*map_a.keys(), *map_b.keys()]))
    return map_a, map_b, all_ids


def _paired_bootstrap_ci95(
    pct_deltas: Sequence[float],
    *,
    mean_pct_delta: float,
    bootstrap_samples: int,
    seed: int,
) -> tuple[float, float]:
    """Compute a deterministic paired 95% percentile-bootstrap CI on the mean."""
    if not math.isfinite(mean_pct_delta) or not all(math.isfinite(v) for v in pct_deltas):
        return (0.0, 0.0)
    n = len(pct_deltas)
    if n == 0 or bootstrap_samples <= 0 or len(set(pct_deltas)) <= 1:
        return (mean_pct_delta, mean_pct_delta)

    rng = random.Random(seed)
    values = list(pct_deltas)
    sample_means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(bootstrap_samples))
    low_idx = int(0.025 * bootstrap_samples)
    high_idx = min(bootstrap_samples - 1, max(low_idx, int(0.975 * bootstrap_samples) - 1))
    return (sample_means[low_idx], sample_means[high_idx])


def exact_two_sided_sign_p_value(regressed_count: int, improved_count: int) -> float:
    """Compute the exact two-sided binomial sign test p-value under p = 0.5."""
    if regressed_count < 0 or improved_count < 0:
        raise ValueError("regressed_count and improved_count must be non-negative")
    n_discordant = regressed_count + improved_count
    if n_discordant == 0:
        return 1.0
    smaller_side = min(regressed_count, improved_count)
    tail_combinations = sum(math.comb(n_discordant, idx) for idx in range(smaller_side + 1))
    return min(1.0, (2 * tail_combinations) / (1 << n_discordant))


def compute_paired_comparison(
    map_a: Mapping[str, Mapping[str, Any]],
    map_b: Mapping[str, Mapping[str, Any]],
    all_ids: Sequence[str],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
    run_a: Mapping[str, Any] | None = None,
    run_b: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute paired 3-tier quality deltas, 95% CI, sign test, and McNemar stats.

    Scenarios missing from either run are skipped, and shared scenarios where
    either run encountered a timeout, connection error, or server error are
    recorded in ``infra_excluded_ids`` and excluded from quality statistics so
    transport glitches do not masquerade as model quality changes.
    """
    unique_ids = list(dict.fromkeys(all_ids))
    infra_excluded_ids: list[str] = []
    non_infra_ids: list[str] = []
    discordant_scenario_ids: list[str] = []
    improved_ids: list[str] = []
    regressed_ids: list[str] = []
    pct_deltas: list[float] = []
    total_point_delta = 0

    for sc_id in unique_ids:
        ra = map_a.get(sc_id)
        rb = map_b.get(sc_id)
        if ra is None or rb is None:
            continue
        if is_infrastructure_failure_dict(ra) or is_infrastructure_failure_dict(rb):
            infra_excluded_ids.append(sc_id)
            continue

        non_infra_ids.append(sc_id)
        pts_a = _result_points(ra)
        pts_b = _result_points(rb)
        st_a = str(ra.get("status") or "fail")
        st_b = str(rb.get("status") or "fail")

        delta_pts = pts_b - pts_a
        total_point_delta += delta_pts
        # Each scenario is worth 2 points, so +1 point is +50 percentage points.
        pct_deltas.append(delta_pts * 50.0)

        if pts_a != pts_b or st_a != st_b:
            discordant_scenario_ids.append(sc_id)
        if delta_pts > 0:
            improved_ids.append(sc_id)
        elif delta_pts < 0:
            regressed_ids.append(sc_id)

    shared_count = len(non_infra_ids)
    mean_pct_delta = (total_point_delta / (2 * shared_count)) * 100.0 if shared_count > 0 else 0.0
    ci95_low_pct, ci95_high_pct = _paired_bootstrap_ci95(
        pct_deltas,
        mean_pct_delta=mean_pct_delta,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    sign_p_value = exact_two_sided_sign_p_value(len(regressed_ids), len(improved_ids))
    mcnemar = compute_mcnemar_stats(map_a, map_b, non_infra_ids)

    if shared_count == 0:
        verdict = "no_shared_scenarios"
    elif not discordant_scenario_ids:
        verdict = "identical"
    elif sign_p_value < 0.05 and len(improved_ids) > len(regressed_ids) and mean_pct_delta > 0:
        verdict = "significant_improvement"
    elif sign_p_value < 0.05 and len(regressed_ids) > len(improved_ids) and mean_pct_delta < 0:
        verdict = "significant_regression"
    else:
        verdict = "inconclusive_noise"

    eff_a = _effective_run_for_warnings(run_a, map_a)
    eff_b = _effective_run_for_warnings(run_b, map_b)
    if run_a is not None and run_b is not None:
        warnings = compare_comparability_warnings(eff_a, eff_b)
    else:
        warnings = [
            *(f"Run A: {w}" for w in comparability_warnings(eff_a)),
            *(f"Run B: {w}" for w in comparability_warnings(eff_b)),
        ]

    return {
        "shared_count": shared_count,
        "infra_excluded_ids": infra_excluded_ids,
        "discordant_scenario_ids": discordant_scenario_ids,
        "improved_ids": improved_ids,
        "regressed_ids": regressed_ids,
        "mean_pct_delta": mean_pct_delta,
        "ci95_low_pct": ci95_low_pct,
        "ci95_high_pct": ci95_high_pct,
        "sign_p_value": sign_p_value,
        "mcnemar": mcnemar,
        "verdict": verdict,
        "comparability_warnings": warnings,
    }


def _extract_run_score(run: Mapping[str, Any]) -> Any:
    if "final_score" in run:
        return run["final_score"]
    scores = run.get("scores")
    return scores.get("final_score") if isinstance(scores, Mapping) else None


def build_run_comparison(
    run_a: Mapping[str, Any],
    run_b: Mapping[str, Any],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
    round_stats: bool = True,
) -> dict[str, Any]:
    """Compare two benchmark runs, excluding infrastructure failures from outcome tallies.

    ``round_stats`` rounds the statistics for JSON consumers. Callers that format
    the numbers themselves pass False: rounding a p-value to 6 places and then
    printing it with 4 rounds twice (0.4239502 would print as 0.4239).
    """
    results_a = list(((run_a.get("scores") or {}).get("scenario_results") or []))
    results_b = list(((run_b.get("scores") or {}).get("scenario_results") or []))
    map_a, map_b, all_ids = extract_result_maps(results_a, results_b)

    cfg_a = run_a.get("config") or {}
    cfg_b = run_b.get("config") or {}
    fp_a = cfg_a.get("config_fingerprint")
    fp_b = cfg_b.get("config_fingerprint")
    config_mismatch = bool(fp_a and fp_b and fp_a != fp_b)
    config_diffs: list[str] = []
    if config_mismatch:
        for key in ("scenario_count", "backend", "temperature", "seed", "error_rate"):
            va, vb = cfg_a.get(key), cfg_b.get(key)
            if va != vb:
                config_diffs.append(f"{key} ({va} vs {vb})")
        if not config_diffs:
            config_diffs.append("config fingerprints differ")

    improved = regressed = unchanged = excluded = 0
    total_a = total_b = 0
    deltas: list[dict[str, Any]] = []
    for sc_id in all_ids:
        ra = map_a.get(sc_id)
        rb = map_b.get(sc_id)
        ref = rb if rb is not None else (ra if ra is not None else {})
        title = ref.get("title", sc_id)
        category = ref.get("category", "?")

        if ra is not None and rb is None:
            deltas.append(
                {
                    "scenario_id": sc_id,
                    "title": title,
                    "category": category,
                    "outcome": DeltaOutcome.REMOVED.value,
                    "points_delta": None,
                    "duration_delta": None,
                    "a": ra,
                    "b": None,
                }
            )
            continue
        if rb is not None and ra is None:
            deltas.append(
                {
                    "scenario_id": sc_id,
                    "title": title,
                    "category": category,
                    "outcome": DeltaOutcome.ADDED.value,
                    "points_delta": None,
                    "duration_delta": None,
                    "a": None,
                    "b": rb,
                }
            )
            continue
        if ra is None or rb is None:
            continue
        if is_infrastructure_failure_dict(ra) or is_infrastructure_failure_dict(rb):
            excluded += 1
            deltas.append(
                {
                    "scenario_id": sc_id,
                    "title": title,
                    "category": category,
                    "outcome": DeltaOutcome.EXCLUDED.value,
                    "points_delta": None,
                    "duration_delta": None,
                    "a": ra,
                    "b": rb,
                }
            )
            continue

        pts_a = _result_points(ra)
        pts_b = _result_points(rb)
        total_a += pts_a
        total_b += pts_b
        dur_a = float(ra.get("duration_seconds", 0.0) or 0.0)
        dur_b = float(rb.get("duration_seconds", 0.0) or 0.0)
        p_delta = pts_b - pts_a
        if p_delta > 0:
            improved += 1
            outcome = DeltaOutcome.IMPROVED
        elif p_delta < 0:
            regressed += 1
            outcome = DeltaOutcome.REGRESSED
        else:
            unchanged += 1
            outcome = DeltaOutcome.UNCHANGED

        deltas.append(
            {
                "scenario_id": sc_id,
                "title": title,
                "category": category,
                "outcome": outcome.value,
                "points_delta": p_delta,
                "duration_delta": round(dur_b - dur_a, 2),
                "a": ra,
                "b": rb,
            }
        )
    score_a = _extract_run_score(run_a)
    score_b = _extract_run_score(run_b)
    score_delta = (
        score_b - score_a
        if isinstance(score_a, (int, float))
        and not isinstance(score_a, bool)
        and isinstance(score_b, (int, float))
        and not isinstance(score_b, bool)
        else None
    )
    mcnemar = compute_mcnemar_stats(map_a, map_b, all_ids)
    paired_stats = compute_paired_comparison(
        map_a,
        map_b,
        all_ids,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        run_a=run_a,
        run_b=run_b,
    )
    if round_stats:
        mcnemar["chi2"] = round(mcnemar["chi2"], 4)
        mcnemar["p_value"] = round(mcnemar["p_value"], 6)
        paired_stats["mean_pct_delta"] = round(paired_stats["mean_pct_delta"], 2)
        paired_stats["ci95_low_pct"] = round(paired_stats["ci95_low_pct"], 2)
        paired_stats["ci95_high_pct"] = round(paired_stats["ci95_high_pct"], 2)
        paired_stats["sign_p_value"] = round(paired_stats["sign_p_value"], 6)
        paired_stats["mcnemar"] = {
            **paired_stats["mcnemar"],
            "chi2": round(paired_stats["mcnemar"]["chi2"], 4),
            "p_value": round(paired_stats["mcnemar"]["p_value"], 6),
        }

    return {
        "run_a": dict(run_a),
        "run_b": dict(run_b),
        "config_mismatch": config_mismatch,
        "config_diffs": config_diffs,
        "summary": {
            "improved": improved,
            "regressed": regressed,
            "unchanged": unchanged,
            "excluded": excluded,
            "total_points_a": total_a,
            "total_points_b": total_b,
            "total_delta": total_b - total_a,
            "score_a": score_a,
            "score_b": score_b,
            "score_delta": score_delta,
        },
        "mcnemar": mcnemar,
        "paired_stats": paired_stats,
        "comparability_warnings": list(paired_stats["comparability_warnings"]),
        "deltas": deltas,
    }
