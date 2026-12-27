"""Pure speculative-decoding arithmetic shared by runners and report renderers.

vLLM's ``--per-request-spec-decode-metrics detailed`` returns, per request,
the number of tokens drafted and accepted at every speculative step. This
module turns those step arrays into per-position acceptance rates, and
derives draft-window utilization, without depending on any transport or
storage layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DraftWindowSummary:
    """Aggregated draft-window efficiency metrics across samples with window data."""

    avg_window: float
    avg_tau: float
    utilization_pct: float
    avg_waste_pct: float | None
    suggested_window: int | None


@dataclass(frozen=True, slots=True)
class SpecBenchSummary:
    """Shared summary aggregation for CLI and Markdown spec-decode reports."""

    has_acceptance_rate: bool
    has_draft_metrics: bool
    acceptance_sources: frozenset[str]
    per_position_rates: tuple[float, ...]
    highest_acceptance: tuple[str, float] | None
    lowest_acceptance: tuple[str, float] | None
    draft_window: DraftWindowSummary | None
    speedup_ceiling_range: tuple[float, float] | None


def window_utilization(acceptance_length: float, draft_window: float) -> float | None:
    """Fraction of drafted positions the verifier accepted: ``(τ − 1) ÷ window``.

    τ follows vLLM's convention and counts the verifier's bonus token, which
    was never drafted, so it is subtracted before dividing by the window.
    Because the draft window is drafted tokens per step, this equals α for
    counter backends; the report shows it next to the window to make the
    tuning question explicit. Returns None for an empty window.
    """
    if draft_window <= 0:
        return None
    return max(acceptance_length - 1.0, 0.0) / draft_window


def suggested_draft_window(acceptance_length: float, draft_window: float) -> int | None:
    """A smaller ``num_speculative_tokens`` worth trying, or None.

    The suggestion leaves 50% headroom over the accepted drafts per step
    (``τ − 1``), with a floor of 2. None when that would not shrink the
    current window, so a window of 2 is never told to "reduce" to 2.
    """
    optimal = max(int((acceptance_length - 1.0) * 1.5), 2)
    return optimal if optimal < round(draft_window) else None


def per_position_acceptance(
    steps: Iterable[tuple[Sequence[int], Sequence[int]]],
) -> list[float]:
    """Acceptance rate at each draft position, aggregated over step arrays.

    Each item in *steps* is ``(per_step_accepted, per_step_drafted)`` for one
    request. Position ``p`` counts as drafted in a step when that step drafted
    more than ``p`` tokens, and as accepted when more than ``p`` were accepted.
    Verification stops at the first rejection, so accepted counts are prefix
    lengths and this is exact rather than an estimate.

    Returns one rate per position up to the longest draft seen. Requests whose
    two arrays differ in length are skipped: they cannot be paired step by
    step, and silently truncating would bias later positions.
    """
    drafted_at: list[int] = []
    accepted_at: list[int] = []
    for accepted, drafted in steps:
        if len(accepted) != len(drafted):
            continue
        for a, d in zip(accepted, drafted, strict=True):
            if d > len(drafted_at):
                drafted_at.extend([0] * (d - len(drafted_at)))
                accepted_at.extend([0] * (d - len(accepted_at)))
            for pos in range(d):
                drafted_at[pos] += 1
            for pos in range(min(a, d)):
                accepted_at[pos] += 1
    return [acc / drf if drf else 0.0 for acc, drf in zip(accepted_at, drafted_at, strict=True)]


def summarize_spec_samples(samples: Sequence[Any]) -> SpecBenchSummary:
    """Aggregate speculative-decoding sample metrics consistently across renderers."""
    has_ar = any(getattr(s, "acceptance_rate", None) is not None for s in samples)
    has_draft = any(getattr(s, "draft_tps", None) is not None for s in samples)
    sources = (
        frozenset(
            src
            for s in samples
            if isinstance(src := getattr(s, "acceptance_source", None), str) and src
        )
        if has_ar or has_draft
        else frozenset()
    )

    step_arrays = [
        (s.per_step_accepted, s.per_step_drafted)
        for s in samples
        if getattr(s, "per_step_accepted", None) is not None
        and getattr(s, "per_step_drafted", None) is not None
    ]
    per_pos = tuple(per_position_acceptance(step_arrays)) if step_arrays else ()

    with_ar = [
        (str(getattr(s, "prompt_type", "?")), float(ar))
        for s in samples
        if (ar := getattr(s, "acceptance_rate", None)) is not None
    ]
    highest = max(with_ar, key=lambda item: item[1]) if with_ar else None
    lowest = min(with_ar, key=lambda item: item[1]) if with_ar else None

    with_window = [
        s
        for s in samples
        if getattr(s, "draft_window", None) is not None
        and getattr(s, "acceptance_length", None) is not None
    ]
    draft_window: DraftWindowSummary | None = None
    if with_window:
        avg_window = sum(s.draft_window for s in with_window) / len(with_window)
        avg_tau = sum(s.acceptance_length for s in with_window) / len(with_window)
        utilization_pct = (window_utilization(avg_tau, avg_window) or 0.0) * 100.0
        wrs = [wr for s in with_window if (wr := getattr(s, "waste_ratio", None)) is not None]
        avg_waste_pct = sum(wrs) / len(wrs) * 100.0 if wrs else None
        draft_window = DraftWindowSummary(
            avg_window=avg_window,
            avg_tau=avg_tau,
            utilization_pct=utilization_pct,
            avg_waste_pct=avg_waste_pct,
            suggested_window=suggested_draft_window(avg_tau, avg_window),
        )

    ceilings = [
        s.effective_tg_tps / steps
        for s in samples
        if (steps := getattr(s, "verify_steps_per_s", None))
    ]
    ceiling_range = (min(ceilings), max(ceilings)) if ceilings else None

    return SpecBenchSummary(
        has_acceptance_rate=has_ar,
        has_draft_metrics=has_draft,
        acceptance_sources=sources,
        per_position_rates=per_pos,
        highest_acceptance=highest,
        lowest_acceptance=lowest,
        draft_window=draft_window,
        speedup_ceiling_range=ceiling_range,
    )
