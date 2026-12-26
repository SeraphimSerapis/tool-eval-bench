"""Shared comparison-card delta math and row assembly.

Both the SVG shootout card (:mod:`_compare`) and the terminal shootout card
(:mod:`_terminal`) build hero deltas, category swings, and accuracy/retrieval
deltas from the helpers here so deadbands, polarity rules, single-sided labels,
non-finite guards, and row ordering cannot drift between renderers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from tool_eval_bench.domain.card import CardData
from tool_eval_bench.storage.reports.card import _format as fmt
from tool_eval_bench.storage.reports.card._data import base_point, deepest_point
from tool_eval_bench.storage.reports.card._svg import clean

DeltaPolarity = Literal["better", "worse", "neutral", "muted"]

POINTS_DEADBAND = 0.05
RELATIVE_DEADBAND = 0.005
PP_DEADBAND = 0.05
CATEGORY_DEADBAND = 0.5


@dataclass(frozen=True)
class HeroDelta:
    """One top-level comparison metric shared by SVG and terminal shootout cards."""

    key: Literal["tool_eval", "decode", "prefill", "ttft", "needle"]
    left_text: str
    right_text: str
    delta: str
    polarity: DeltaPolarity
    unit: str = ""


@dataclass(frozen=True)
class CategoryDeltaRow:
    """One category delta row, pre-sorted by shared presence then largest swing."""

    code: str
    name: str
    left_percent: float | None
    right_percent: float | None
    left_text: str
    right_text: str
    delta: str
    polarity: DeltaPolarity


@dataclass(frozen=True)
class AccuracyDeltaRow:
    """One accuracy or needle retrieval delta row."""

    label: str
    left_accuracy: float | None
    right_accuracy: float | None
    left_text: str
    right_text: str
    delta: str
    polarity: DeltaPolarity
    sub: str | None = None


def _missing_label(
    a: float | None,
    b: float | None,
    *,
    single_sided_labels: bool,
) -> tuple[str, DeltaPolarity]:
    if not single_sided_labels or (a is None and b is None):
        return ("—", "muted")
    return ("B only" if a is None else "A only", "muted")


def points_delta(
    a: float | None,
    b: float | None,
    *,
    single_sided_labels: bool = True,
) -> tuple[str, DeltaPolarity]:
    """Format a 0-100 score delta in points with a 0.05-pt neutral deadband."""
    if a is None or b is None:
        return _missing_label(a, b, single_sided_labels=single_sided_labels)
    if not (math.isfinite(a) and math.isfinite(b)):
        return ("—", "muted")
    pts = b - a
    if abs(pts) < POINTS_DEADBAND:
        return ("0.0 pts", "neutral")
    if pts > 0:
        return (f"+{pts:.1f} pts", "better")
    return (f"{fmt.MINUS}{abs(pts):.1f} pts", "worse")


def relative_delta(
    a: float | None,
    b: float | None,
    *,
    higher_is_better: bool = True,
    single_sided_labels: bool = True,
) -> tuple[str, DeltaPolarity]:
    """Format a relative percent delta with a 0.5% (0.005) neutral deadband."""
    if a is None or b is None:
        return _missing_label(a, b, single_sided_labels=single_sided_labels)
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0 or b < 0:
        return ("—", "muted")
    chg = b / a - 1.0
    txt = fmt.signed_percent(chg)
    if abs(chg) < RELATIVE_DEADBAND:
        return (txt, "neutral")
    better = chg > 0 if higher_is_better else chg < 0
    return (txt, "better" if better else "worse")


def pp_delta(
    a: float | None,
    b: float | None,
    *,
    single_sided_labels: bool = False,
) -> tuple[str, DeltaPolarity]:
    """Format a 0-1 accuracy delta in percentage points with a 0.05-pp deadband."""
    if a is None or b is None:
        return _missing_label(a, b, single_sided_labels=single_sided_labels)
    if not (math.isfinite(a) and math.isfinite(b)):
        return ("—", "muted")
    pp = (b - a) * 100.0
    if abs(pp) < PP_DEADBAND:
        return ("0 pp", "muted")
    if pp > 0:
        return (f"+{pp:.1f} pp", "better")
    return (f"{fmt.MINUS}{abs(pp):.1f} pp", "worse")


def category_delta(a: float | None, b: float | None) -> tuple[str, DeltaPolarity]:
    """Format a 0-100 category score delta with a consistent < 0.5 deadband."""
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return ("—", "muted")
    diff = b - a
    if abs(diff) < CATEGORY_DEADBAND:
        return ("0", "muted")
    rounded = int(math.floor(abs(diff) + 0.5))
    if diff > 0:
        return (f"+{rounded}", "better")
    return (f"{fmt.MINUS}{rounded}", "worse")


def build_hero_deltas(
    left: CardData,
    right: CardData,
    *,
    include_needle: bool = False,
) -> list[HeroDelta]:
    """Build top-level comparison metrics measured on at least one side."""
    heroes: list[HeroDelta] = []
    la, rb = left.tool_eval, right.tool_eval
    if la is not None or rb is not None:
        sa = fmt.score(la.score) if la is not None and math.isfinite(la.score) else "—"
        sb = fmt.score(rb.score) if rb is not None and math.isfinite(rb.score) else "—"
        d_txt, polarity = points_delta(
            la.score if la is not None else None,
            rb.score if rb is not None else None,
        )
        heroes.append(HeroDelta("tool_eval", sa, sb, d_txt, polarity, unit="/100"))

    lb, rb_p = base_point(left), base_point(right)
    if lb is not None or rb_p is not None:
        da = fmt.rate(lb.tg_tps) if lb is not None else "—"
        db = fmt.rate(rb_p.tg_tps) if rb_p is not None else "—"
        d_txt, polarity = relative_delta(
            lb.tg_tps if lb is not None else None,
            rb_p.tg_tps if rb_p is not None else None,
            higher_is_better=True,
        )
        heroes.append(HeroDelta("decode", da, db, d_txt, polarity, unit="tok/s"))

        pa = fmt.rate(lb.pp_tps) if lb is not None else "—"
        pb = fmt.rate(rb_p.pp_tps) if rb_p is not None else "—"
        p_txt, p_pol = relative_delta(
            lb.pp_tps if lb is not None else None,
            rb_p.pp_tps if rb_p is not None else None,
            higher_is_better=True,
        )
        heroes.append(HeroDelta("prefill", pa, pb, p_txt, p_pol, unit="tok/s"))

    ld, rd = deepest_point(left), deepest_point(right)
    if ld is not None or rd is not None:
        ta = fmt.duration_text(ld.ttft_ms) if ld is not None else "—"
        tb = fmt.duration_text(rd.ttft_ms) if rd is not None else "—"
        t_txt, t_pol = relative_delta(
            ld.ttft_ms if ld is not None else None,
            rd.ttft_ms if rd is not None else None,
            higher_is_better=False,
        )
        heroes.append(HeroDelta("ttft", ta, tb, t_txt, t_pol))

    if include_needle and (left.needle is not None or right.needle is not None):
        na_raw = left.needle.accuracy if left.needle is not None else None
        nb_raw = right.needle.accuracy if right.needle is not None else None
        na = fmt.percent(na_raw) if na_raw is not None and math.isfinite(na_raw) else "—"
        nb = fmt.percent(nb_raw) if nb_raw is not None and math.isfinite(nb_raw) else "—"
        n_txt, n_pol = pp_delta(na_raw, nb_raw, single_sided_labels=True)
        heroes.append(HeroDelta("needle", na, nb, n_txt, n_pol))

    return heroes


def build_category_deltas(left: CardData, right: CardData) -> list[CategoryDeltaRow]:
    """Return category delta rows ordered by shared presence, largest swing, then code."""
    cats_a = {c.code: c for c in (left.tool_eval.categories if left.tool_eval else ())}
    cats_b = {c.code: c for c in (right.tool_eval.categories if right.tool_eval else ())}
    codes = list(dict.fromkeys([*cats_a.keys(), *cats_b.keys()]))
    if not codes:
        return []

    def _sort_key(code: str) -> tuple[int, float, str]:
        ca, cb = cats_a.get(code), cats_b.get(code)
        both = 0 if (ca is not None and cb is not None) else 1
        diff = (
            abs(cb.percent - ca.percent)
            if ca is not None
            and cb is not None
            and math.isfinite(ca.percent)
            and math.isfinite(cb.percent)
            else 0.0
        )
        return (both, -diff, code)

    rows: list[CategoryDeltaRow] = []
    for code in sorted(codes, key=_sort_key):
        ca, cb = cats_a.get(code), cats_b.get(code)
        ref = cb if cb is not None else cats_a[code]
        pa = ca.percent if ca is not None and math.isfinite(ca.percent) else None
        pb = cb.percent if cb is not None and math.isfinite(cb.percent) else None
        d_txt, polarity = category_delta(pa, pb)
        rows.append(
            CategoryDeltaRow(
                code=code,
                name=clean(ref.name),
                left_percent=pa,
                right_percent=pb,
                left_text=fmt.score(pa) if pa is not None else "—",
                right_text=fmt.score(pb) if pb is not None else "—",
                delta=d_txt,
                polarity=polarity,
            )
        )
    return rows


def build_accuracy_deltas(
    left: CardData,
    right: CardData,
    *,
    include_needle: bool = False,
) -> list[AccuracyDeltaRow]:
    """Return accuracy (and optionally needle retrieval) delta rows.

    Benchmark entries whose cleaned name is empty are dropped in both renderers.
    """
    rows: list[AccuracyDeltaRow] = []
    if include_needle and (left.needle is not None or right.needle is not None):
        na_raw = left.needle.accuracy if left.needle is not None else None
        nb_raw = right.needle.accuracy if right.needle is not None else None
        na = na_raw if na_raw is not None and math.isfinite(na_raw) else None
        nb = nb_raw if nb_raw is not None and math.isfinite(nb_raw) else None
        eff_a = (
            f"~{fmt.tokens(left.needle.effective_context)}"
            if left.needle and left.needle.effective_context
            else "—"
        )
        eff_b = (
            f"~{fmt.tokens(right.needle.effective_context)}"
            if right.needle and right.needle.effective_context
            else "—"
        )
        sub = f"eff ctx {eff_a}\u2192{eff_b}" if (eff_a != "—" or eff_b != "—") else None
        d_txt, polarity = pp_delta(na_raw, nb_raw, single_sided_labels=False)
        rows.append(
            AccuracyDeltaRow(
                label="Needle Retrieval",
                left_accuracy=na,
                right_accuracy=nb,
                left_text=fmt.percent(na) if na is not None else "—",
                right_text=fmt.percent(nb) if nb is not None else "—",
                delta=d_txt,
                polarity=polarity,
                sub=sub,
            )
        )

    acc_a = {name: r for r in left.accuracy if (name := clean(r.name))}
    acc_b = {name: r for r in right.accuracy if (name := clean(r.name))}
    for name in dict.fromkeys([*acc_a.keys(), *acc_b.keys()]):
        ra, rb = acc_a.get(name), acc_b.get(name)
        va_raw = ra.accuracy if ra is not None else None
        vb_raw = rb.accuracy if rb is not None else None
        va = va_raw if va_raw is not None and math.isfinite(va_raw) else None
        vb = vb_raw if vb_raw is not None and math.isfinite(vb_raw) else None
        d_txt, polarity = pp_delta(va_raw, vb_raw, single_sided_labels=False)
        rows.append(
            AccuracyDeltaRow(
                label=name,
                left_accuracy=va,
                right_accuracy=vb,
                left_text=fmt.percent(va) if va is not None else "—",
                right_text=fmt.percent(vb) if vb is not None else "—",
                delta=d_txt,
                polarity=polarity,
            )
        )
    return rows
