"""Interval estimates for the toolscale report.

Deterministic on purpose: a bootstrap seeded from a constant gives the same
interval for the same data, so two reports of one run never disagree.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import repeat
from operator import itemgetter
from statistics import fmean, stdev

_BOOTSTRAP_SEED = 104729
_MAX_CACHED_PLANS = 8
_MAX_CACHED_PLAN_WORK = 1_000_000


def _build_resample_weights(n: int, resamples: int) -> tuple[tuple[float, ...], ...]:
    rng = random.Random(_BOOTSTRAP_SEED)
    population = range(n)
    # Reuse a small float pool across weight tuples so cached plans hold
    # pointers instead of allocating n * resamples distinct float objects.
    float_pool = [float(i) for i in range(n + 1)]
    plan: list[tuple[float, ...]] = []
    for _ in range(resamples):
        counts = [0] * n
        for idx in rng.choices(population, k=n):
            counts[idx] += 1
        plan.append(tuple(float_pool[c] for c in counts))
    return tuple(plan)


@lru_cache(maxsize=_MAX_CACHED_PLANS)
def _cached_resample_weights(n: int, resamples: int) -> tuple[tuple[float, ...], ...]:
    return _build_resample_weights(n, resamples)


@lru_cache(maxsize=_MAX_CACHED_PLANS)
def _cached_resample_getters(
    n: int, resamples: int
) -> tuple[Callable[[Sequence[float]], tuple[float, ...]], ...]:
    rng = random.Random(_BOOTSTRAP_SEED)
    population = range(n)
    return tuple(itemgetter(*rng.choices(population, k=n)) for _ in range(resamples))


def _resample_means_getters(values: Sequence[float], resamples: int) -> list[float]:
    getters = _cached_resample_getters(len(values), resamples)
    return sorted(fmean(getter(values)) for getter in getters)


def sample_stddev(values: Sequence[float]) -> float:
    """Sample standard deviation, 0 for fewer than two or non-finite values."""
    if len(values) < 2 or not all(math.isfinite(v) for v in values):
        return 0.0
    return stdev(values)


def bootstrap_mean_interval(
    values: Sequence[float], *, resamples: int = 2000, ci: float = 0.95
) -> tuple[float, float]:
    """Percentile-bootstrap interval for the mean of *values*.

    The toolscale contrasts are paired: each value is one target's difference
    between two cells, so resampling targets keeps each pair together.
    """
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    if not (math.isfinite(ci) and 0.0 < ci < 1.0):
        raise ValueError("ci must be a finite number strictly between 0 and 1")
    if not values or not all(math.isfinite(v) for v in values):
        return (0.0, 0.0)
    first = values[0]
    if len(values) == 1 or all(v == first for v in values[1:]):
        return (first, first)
    n = len(values)
    alpha = 1.0 - ci
    low_idx = min(resamples - 1, max(0, int(alpha / 2 * resamples)))
    high_idx = min(resamples - 1, max(low_idx, int((1.0 - alpha / 2) * resamples) - 1))
    if n * resamples > _MAX_CACHED_PLAN_WORK:
        rng = random.Random(_BOOTSTRAP_SEED)
        means = sorted(fmean(rng.choices(values, k=n)) for _ in range(resamples))
    elif sys.version_info >= (3, 12):
        vals = [float(v) for v in values]
        plan = _cached_resample_weights(n, resamples)
        sums = sorted(map(math.sumprod, repeat(vals), plan))
        return (sums[low_idx] / n, sums[high_idx] / n)
    else:
        means = _resample_means_getters(values, resamples)
    return (means[low_idx], means[high_idx])


def repeat_design_effect(targets: Sequence[tuple[int, int]]) -> float:
    """How many times over a cell counts its evidence, from ``(correct, trials)`` per target.

    Trials of one target are only partly independent, so *n* items are worth
    ``n / effect`` independent ones. The effect is the variance of the accuracy
    measured between targets over the variance *n* independent items would have
    (Rao and Scott 1992, https://doi.org/10.2307/2532311). Dividing both counts
    by it before the Wilson formula follows Franco et al. 2019
    (https://doi.org/10.1093/jssam/smy019).

    It is kept between 1, every trial independent, and the value at which
    repeats add nothing, which is the trial count when all targets have the
    same. The upper value is also used when the variance cannot be measured:
    a single target, or a cell that is all right or all wrong.
    """
    valid = [(min(trials, max(0, hits)), trials) for hits, trials in targets if trials > 0]
    total = sum(trials for _, trials in valid)
    if total <= 0:
        return 1.0
    correct = sum(hits for hits, _ in valid)
    repeats_add_nothing = sum(trials * trials for _, trials in valid) / total
    if len(valid) < 2 or correct in (0, total):
        return repeats_add_nothing
    p = correct / total
    q = (total - correct) / total
    spread = sum((hits - trials * p) ** 2 for hits, trials in valid)
    measured = len(valid) / (len(valid) - 1) * spread / (total * p * q)
    return min(repeats_add_nothing, max(1.0, measured))


def slope_per_doubling(points: Sequence[tuple[int, float]]) -> float | None:
    """Least-squares slope of accuracy against log2(tool count).

    Read as "points of accuracy lost (negative) or gained per doubling of the
    tool list". ``None`` when any count is non-positive, any accuracy is
    non-finite, or fewer than two distinct counts were measured.
    """
    if any(count <= 0 or not math.isfinite(acc) for count, acc in points):
        return None
    xs = [math.log2(count) for count, _ in points]
    ys = [acc for _, acc in points]
    if len(set(xs)) < 2:
        return None
    mx, my = fmean(xs), fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return sxy / sxx
