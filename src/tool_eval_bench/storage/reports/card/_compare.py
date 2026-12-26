"""Side-by-side A/B shootout SVG card renderer."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tool_eval_bench.domain.card import (
    CardData,
    CardLayout,
)
from tool_eval_bench.storage.reports.card import _format as fmt
from tool_eval_bench.storage.reports.card._allocator import Slot, row, stack
from tool_eval_bench.storage.reports.card._compare_data import (
    AccuracyDeltaRow,
    CategoryDeltaRow,
    DeltaPolarity,
    build_accuracy_deltas,
    build_category_deltas,
    build_hero_deltas,
    relative_delta,
)
from tool_eval_bench.storage.reports.card._data import (
    base_point,
    concurrency_series,
    deepest_point,
    display_date,
    plottable,
    public_version,
    single_stream,
    stream_concurrency,
    version_label,
)
from tool_eval_bench.storage.reports.card._fonts import FAMILIES, text_width
from tool_eval_bench.storage.reports.card._header import REPO, _chips, _model_lines
from tool_eval_bench.storage.reports.card._layout import SIZES, scope_ids
from tool_eval_bench.storage.reports.card._primitives import (
    HEADER_H,
    MID,
    bar_color,
    content_box,
    frame,
    panel_header,
)
from tool_eval_bench.storage.reports.card._svg import (
    Run,
    attrs,
    clean,
    esc,
    first_fit,
    fit,
    line,
    rect,
    runs_text,
    runs_width,
    text,
    tspan,
)
from tool_eval_bench.storage.reports.card._theme import (
    BRAND_A,
    BRAND_B,
    DECODE,
    FAIL,
    FAINT,
    GAP,
    MUTED,
    PAD,
    PASS,
    PREFILL,
    STROKE,
    TEXT,
    TEXT_2,
    TOOL,
    TTFT,
    Box,
    background,
    defs,
)

_POLARITY_COLORS: dict[DeltaPolarity, str] = {
    "better": PASS,
    "worse": FAIL,
    "neutral": TEXT_2,
    "muted": MUTED,
}


@dataclass(frozen=True)
class _DeltaHero:
    label: str
    color: str
    value: str
    unit: str = ""
    delta: str = "—"
    delta_color: str = TEXT_2
    sub: tuple[str, ...] = ()
    sub_color: str = MUTED


def render_comparison_card_svg(
    left: CardData,
    right: CardData,
    *,
    comparison: Mapping[str, Any] | None = None,
    layout: CardLayout = "landscape",
) -> str:
    """Render an A/B shootout SVG comparing ``left`` (baseline) and ``right`` (candidate)."""
    if layout not in SIZES:
        raise ValueError(f"unknown card layout: {layout!r}")
    width, height = SIZES[layout]
    left = plottable(left)
    right = plottable(right)
    body = _render_body(
        left, right, comparison=comparison, layout=layout, width=width, height=height
    )
    title = esc(f"{clean(left.model)} vs {clean(right.model)} shootout card")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f"<title>{title}</title>"
        "<style>text{font-variant-numeric:tabular-nums;font-kerning:normal}</style>"
        f"{defs(width, height)}{background(width, height)}{body}</svg>"
    )
    return scope_ids(svg)


def _render_body(
    left: CardData,
    right: CardData,
    *,
    comparison: Mapping[str, Any] | None,
    layout: CardLayout,
    width: int,
    height: int,
) -> str:
    margin = 48 if layout == "landscape" else 56
    x, inner, right_x = margin, width - 2 * margin, width - margin
    top = 40.0
    footer_y, bottom = height - 32.0, height - 70.0
    out = [_compare_brand_row(x, top, right_x, left, right)]

    # Side-by-side model cards (A vs B)
    col_y = 76.0
    col_h = 136.0 if layout == "landscape" else 152.0
    col_w = (inner - GAP) / 2
    out.append(
        _side_card(
            Box(x, col_y, col_w, col_h),
            left,
            tag="BASELINE (A)",
            accent=BRAND_A,
            max_lines=1 if layout == "landscape" else 2,
        )
    )
    out.append(
        _side_card(
            Box(x + col_w + GAP, col_y, col_w, col_h),
            right,
            tag="CANDIDATE (B)",
            accent=BRAND_B,
            max_lines=1 if layout == "landscape" else 2,
        )
    )

    cur_y = col_y + col_h + GAP
    heroes = _build_delta_heroes(left, right, comparison)
    if heroes:
        if layout == "portrait" and len(heroes) == 4:
            hero_h = 122.0
            hw = (inner - GAP) / 2
            boxes = [
                Box(x, cur_y, hw, hero_h),
                Box(x + hw + GAP, cur_y, hw, hero_h),
                Box(x, cur_y + hero_h + GAP, hw, hero_h),
                Box(x + hw + GAP, cur_y + hero_h + GAP, hw, hero_h),
            ]
            out.append(_delta_hero_row(boxes, heroes))
            cur_y += 2 * hero_h + 2 * GAP
        else:
            hero_h = 132.0 if layout == "landscape" else 136.0
            hw = (inner - GAP * (len(heroes) - 1)) / len(heroes)
            boxes = [Box(x + i * (hw + GAP), cur_y, hw, hero_h) for i in range(len(heroes))]
            out.append(_delta_hero_row(boxes, heroes))
            cur_y += hero_h + GAP

    body_box = Box(x, cur_y, inner, bottom - cur_y)
    cat_slot = _category_delta_slot(left, right, comparison)
    acc_slot = _accuracy_needle_slot(left, right)
    perf_slot = _perf_delta_slot(left, right)

    slots: list[Slot] = []
    if layout == "landscape":
        if cat_slot is not None and acc_slot is not None:
            slots.append(row([cat_slot, acc_slot], [3, 2]))
        elif cat_slot is not None and perf_slot is not None:
            slots.append(row([cat_slot, perf_slot], [3, 2]))
        elif acc_slot is not None and perf_slot is not None:
            slots.append(row([perf_slot, acc_slot], [1, 1]))
        else:
            slots.extend(s for s in (cat_slot, acc_slot, perf_slot) if s is not None)
    else:
        slots.extend(s for s in (cat_slot, acc_slot) if s is not None)
        if perf_slot is not None and len(slots) < 2:
            slots.append(perf_slot)

    out.append(stack(body_box, slots))
    out.append(_compare_footer(x, footer_y, right_x, left, right, comparison))
    return "".join(out)


def _compare_brand_row(x: float, y: float, right_x: float, left: CardData, right: CardData) -> str:
    brand = "TOOL-EVAL-BENCH \u00b7 A/B SHOOTOUT"
    brand_w = 32 + text_width(brand, 13, font="mono", weight=500, tracking=2.4)
    da = clean(display_date(left.created_at))
    db = clean(display_date(right.created_at))
    if da and db and da != db:
        date_opts = [f"{da} vs {db}", db]
    else:
        date_opts = [db or da]
    date_room = max(right_x - (x + brand_w + 16), 40.0)
    date_str = first_fit([d for d in date_opts if d] or [""], date_room, 13, font="mono")
    return (
        rect(x, y, 20, 20, fill="url(#brand)", rx=6)
        + rect(x + 6, y + 6, 8, 8, fill="#05070D", rx=2, opacity=0.85)
        + text(
            x + 32,
            y + 15,
            brand,
            size=13,
            fill=TEXT_2,
            font="mono",
            weight=500,
            tracking=2.4,
        )
        + text(right_x, y + 15, date_str, size=13, fill=MUTED, font="mono", anchor="end")
    )


def _side_card(
    box: Box,
    data: CardData,
    *,
    tag: str,
    accent: str,
    max_lines: int,
) -> str:
    x = box.x + PAD
    room = box.w - 2 * PAD
    out = [
        frame(box),
        rect(x, box.y, min(56.0, room), 3, fill=accent, rx=1.5),
    ]
    tag_y = box.y + 28
    out.append(text(x, tag_y, tag, size=12, fill=accent, font="mono", weight=600, tracking=1.4))
    tag_w = text_width(tag, 12, font="mono", weight=600, tracking=1.4)
    meta_parts = []
    if data.seed is not None:
        meta_parts.append(f"seed {data.seed}")
    if data.fingerprint:
        meta_parts.append(f"cfg {clean(data.fingerprint)[:8]}")
    if meta_parts:
        meta_room = room - tag_w - 16
        if meta_room >= 60:
            meta = first_fit([MID.join(meta_parts), meta_parts[-1]], meta_room, 12, font="mono")
            out.append(
                text(box.right - PAD, tag_y, meta, size=12, fill=MUTED, font="mono", anchor="end")
            )

    chips_y = box.bottom - 16 - 32
    max_sz, min_sz = (32, 20) if max_lines == 1 else (26, 18)
    size, lines = _model_lines(data.model, room, max_sz, min_sz, max_lines)
    if len(lines) == 1:
        first_y = tag_y + (chips_y - tag_y) * 0.56 + size * 0.22
    else:
        first_y = tag_y + 26 + size * 0.6
        # Ensure second line stays clearly above chips_y
        max_second = chips_y - 12
        second_y = first_y + size * 1.08
        if second_y > max_second:
            first_y -= second_y - max_second
    model_txt = clean(data.model)
    org = model_txt[: model_txt.rfind("/") + 1] if "/" in model_txt else ""
    for i, line_txt in enumerate(lines):
        baseline = first_y + i * size * 1.08
        if org and i == 0 and line_txt.startswith(org):
            body = tspan(org, fill=TEXT_2, fill_opacity=0.62) + esc(line_txt[len(org) :])
        else:
            body = esc(line_txt)
        out.append(
            f"<text {attrs(x=float(x), y=float(baseline), font_family=FAMILIES['display'], font_size=float(size), font_weight=700, fill=TEXT, letter_spacing=-1.0)}>{body}</text>"
        )
    out.append(_chips(x, chips_y, room, data))
    return "".join(out)


def _stat_sublines(comparison: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not comparison:
        return ()
    ps = comparison.get("paired_stats")
    mc = comparison.get("mcnemar")
    out: list[str] = []
    if isinstance(ps, Mapping) and int(ps.get("shared_count") or 0) > 0:
        p_val = ps.get("sign_p_value")
        verdict = str(ps.get("verdict") or "")
        verdict_short = {
            "significant_improvement": "sig. gain",
            "significant_regression": "sig. drop",
            "identical": "identical",
            "inconclusive_noise": "inconclusive",
        }.get(verdict, "")
        if isinstance(p_val, (int, float)) and not isinstance(p_val, bool) and math.isfinite(p_val):
            ci_lo = ps.get("ci95_low_pct")
            ci_hi = ps.get("ci95_high_pct")
            if (
                verdict_short
                and isinstance(ci_lo, (int, float))
                and isinstance(ci_hi, (int, float))
                and math.isfinite(ci_lo)
                and math.isfinite(ci_hi)
            ):
                out.append(
                    f"{verdict_short}{MID}sign p={p_val:.3f}{MID}CI [{ci_lo:+.1f}, {ci_hi:+.1f}]"
                )
            if verdict_short:
                out.append(f"{verdict_short}{MID}sign p={p_val:.3f}")
            out.append(f"sign p={p_val:.3f}")
    if isinstance(mc, Mapping) and int(mc.get("discordant_pairs") or 0) > 0:
        mp = mc.get("p_value")
        if isinstance(mp, (int, float)) and not isinstance(mp, bool) and math.isfinite(mp):
            out.append(f"McNemar p={mp:.3f}")
    return tuple(dict.fromkeys(out))


def _build_delta_heroes(
    left: CardData,
    right: CardData,
    comparison: Mapping[str, Any] | None,
) -> list[_DeltaHero]:
    heroes: list[_DeltaHero] = []
    lb, rb_p = base_point(left), base_point(right)
    ld, rd = deepest_point(left), deepest_point(right)
    for item in build_hero_deltas(left, right, include_needle=False):
        val = f"{item.left_text} \u2192 {item.right_text}"
        d_col = _POLARITY_COLORS[item.polarity]
        if item.key == "tool_eval":
            sub = _stat_sublines(comparison)
            if not sub and left.tool_eval and right.tool_eval:
                sub = (
                    f"{left.tool_eval.passed}/{left.tool_eval.total}"
                    f" \u2192 {right.tool_eval.passed}/{right.tool_eval.total} passed",
                )
            heroes.append(_DeltaHero("TOOL CALLING", TOOL, val, item.unit, item.delta, d_col, sub))
        elif item.key == "decode":
            c_a, c_b = stream_concurrency(left), stream_concurrency(right)
            sub_d = (
                ("single stream",)
                if lb and rb_p and c_a == 1 and c_b == 1
                else (f"c={c_a} vs c={c_b}",)
                if lb and rb_p
                else ()
            )
            heroes.append(_DeltaHero("DECODE", DECODE, val, item.unit, item.delta, d_col, sub_d))
        elif item.key == "prefill":
            sub_p = (
                (f"depth {fmt.tokens(lb.depth)}",)
                if lb and rb_p and lb.depth == rb_p.depth
                else (
                    f"depth {fmt.tokens(lb.depth) if lb else '?'} vs"
                    f" {fmt.tokens(rb_p.depth) if rb_p else '?'}",
                )
            )
            heroes.append(_DeltaHero("PREFILL", PREFILL, val, item.unit, item.delta, d_col, sub_p))
        else:
            if ld and rd and ld.depth == rd.depth and ld.depth:
                lbl = f"TTFT @ {fmt.tokens(ld.depth)}"
                sub_t: tuple[str, ...] = ("cold prefill",)
            elif ld and rd:
                lbl = "TTFT"
                sub_t = (f"@{fmt.tokens(ld.depth)} vs @{fmt.tokens(rd.depth)}",)
            else:
                lbl = "TTFT"
                sub_t = ()
            heroes.append(_DeltaHero(lbl, TTFT, val, item.unit, item.delta, d_col, sub_t))

    return heroes


def _delta_runs(hero: _DeltaHero, size: float) -> list[Run]:
    runs = [Run(hero.value, size, TEXT, "display", 700, tracking=-0.4)]
    if hero.unit:
        runs.append(
            Run(hero.unit, max(11.0, round(size * 0.4)), hero.color, "sans", 600, gap=size * 0.12)
        )
    return runs


def _delta_hero_row(boxes: list[Box], heroes: list[_DeltaHero]) -> str:
    size = 34.0
    for hero, box in zip(heroes, boxes, strict=True):
        room = box.w - 2 * PAD
        while size > 16 and runs_width(_delta_runs(hero, size)) > room:
            size -= 2
    out = []
    for box, hero in zip(boxes, heroes, strict=True):
        x = box.x + PAD
        room = box.w - 2 * PAD
        out.append(frame(box))
        out.append(rect(x, box.y, min(56.0, room), 3, fill=hero.color, rx=1.5))
        label_y = box.y + PAD + 10
        out.append(
            text(
                x,
                label_y,
                fit(hero.label, room, 13, weight=600, tracking=1.4),
                size=13,
                fill=TEXT_2,
                weight=600,
                tracking=1.4,
            )
        )
        # Value line
        runs = _delta_runs(hero, size)
        if runs_width(runs) > room:
            val_fit = fit(
                hero.value,
                room - (text_width(hero.unit, 11, weight=600) + 6 if hero.unit else 0),
                size,
                font="display",
                weight=700,
            )
            runs = _delta_runs(_DeltaHero(hero.label, hero.color, val_fit, hero.unit), size)
        val_y = label_y + 18 + size * 0.78
        out.append(runs_text(x, val_y, runs))
        # Bottom delta + optional sub
        bottom_y = box.bottom - PAD + 4
        delta_w = text_width(hero.delta, 15, font="mono", weight=600)
        out.append(
            text(
                x,
                bottom_y,
                fit(hero.delta, room, 15, font="mono", weight=600),
                size=15,
                fill=hero.delta_color,
                font="mono",
                weight=600,
            )
        )
        sub_room = room - delta_w - 12
        if hero.sub and sub_room >= 48:
            sub_txt = first_fit(list(hero.sub), sub_room, 12, font="mono")
            out.append(
                text(
                    box.right - PAD,
                    bottom_y,
                    sub_txt,
                    size=12,
                    fill=hero.sub_color,
                    font="mono",
                    anchor="end",
                )
            )
    return "".join(out)


def _category_delta_slot(
    left: CardData, right: CardData, comparison: Mapping[str, Any] | None
) -> Slot | None:
    cat_rows = build_category_deltas(left, right)
    if not cat_rows:
        return None
    subtitle_opts = ["ordered by largest swing"]
    if comparison and isinstance(summary := comparison.get("summary"), Mapping):
        imp = int(summary.get("improved") or 0)
        reg = int(summary.get("regressed") or 0)
        unc = int(summary.get("unchanged") or 0)
        subtitle_opts.insert(0, f"{imp} improved{MID}{reg} regressed{MID}{unc} unchanged")

    def draw(box: Box) -> str:
        return _draw_category_deltas(box, cat_rows, subtitle_opts)

    count = min(len(cat_rows), 16)
    min_h = PAD + HEADER_H + 16 + min(count, 6) * 26.0 + PAD
    max_h = PAD + HEADER_H + 16 + count * 34.0 + PAD
    return Slot(draw, min_h, max(min_h, max_h), sink=True, floor=180.0)


def _draw_category_deltas(
    box: Box,
    cat_rows: list[CategoryDeltaRow],
    subtitle_opts: list[str],
) -> str:
    out = [
        frame(box),
        panel_header(box, "CATEGORY DELTAS", TOOL, subtitle=subtitle_opts),
    ]
    body = content_box(box)
    max_rows = max(int(body.h // 24.0), 1)
    two_col = body.w >= 820 and len(cat_rows) > max_rows
    cols = 2 if two_col else 1
    shown = cat_rows[: max_rows * cols]
    rows = math.ceil(len(shown) / cols)
    col_gap = 40.0
    col_w = (body.w - col_gap * (cols - 1)) / cols
    row_h = min(34.0, body.h / max(rows, 1))
    font_sz = max(12.0, min(14.0, row_h * 0.44))

    for i, item in enumerate(shown):
        col, r = divmod(i, rows)
        x = body.x + col * (col_w + col_gap)
        cy = body.y + r * row_h + row_h / 2
        chip = max(min(font_sz + 8, row_h - 4), 14.0)
        out.append(rect(x, cy - chip / 2, chip, chip, fill=STROKE, rx=4, opacity=0.07))
        out.append(
            text(
                x + chip / 2,
                cy + font_sz * 0.35,
                clean(item.code)[:2],
                size=max(12.0, font_sz - 1),
                fill=TEXT,
                font="mono",
                weight=500,
                anchor="middle",
            )
        )
        # Right columns: "100→100" + "+12"
        pair_txt = f"{item.left_text}\u2192{item.right_text}"
        d_col = _POLARITY_COLORS[item.polarity]

        delta_col_w = 42.0
        pair_col_w = 68.0
        bar_w = max(min(col_w * 0.28, 160.0), 54.0)
        name_x = x + chip + 10
        name_room = max(col_w - chip - 10 - bar_w - pair_col_w - delta_col_w - 20, 48.0)
        out.append(
            text(
                name_x,
                cy + font_sz * 0.35,
                fit(item.name, name_room, font_sz),
                size=font_sz,
                fill=TEXT_2,
            )
        )
        bar_x = x + col_w - delta_col_w - pair_col_w - bar_w - 12
        # Paired slim bars: A on top (BRAND_A), B on bottom (bar_color)
        pct_a = max(0.0, min(item.left_percent, 100.0)) if item.left_percent is not None else 0.0
        pct_b = max(0.0, min(item.right_percent, 100.0)) if item.right_percent is not None else 0.0
        out.append(rect(bar_x, cy - 5, bar_w, 4, fill=FAINT, rx=2))
        if pct_a > 0:
            out.append(
                rect(
                    bar_x,
                    cy - 5,
                    max(bar_w * pct_a / 100.0, 4.0),
                    4,
                    fill=BRAND_A,
                    rx=2,
                    opacity=0.75,
                )
            )
        out.append(rect(bar_x, cy + 1, bar_w, 4, fill=FAINT, rx=2))
        if pct_b > 0:
            out.append(
                rect(bar_x, cy + 1, max(bar_w * pct_b / 100.0, 4.0), 4, fill=bar_color(pct_b), rx=2)
            )

        out.append(
            text(
                x + col_w - delta_col_w - 8,
                cy + font_sz * 0.35,
                pair_txt,
                size=12,
                fill=TEXT,
                font="mono",
                anchor="end",
            )
        )
        out.append(
            text(
                x + col_w,
                cy + font_sz * 0.35,
                item.delta,
                size=13,
                fill=d_col,
                font="mono",
                weight=600,
                anchor="end",
            )
        )
    return "".join(out)


def _accuracy_needle_slot(left: CardData, right: CardData) -> Slot | None:
    acc_rows = build_accuracy_deltas(left, right, include_needle=True)
    if not acc_rows:
        return None
    has_needle = left.needle is not None or right.needle is not None
    has_acc = len(acc_rows) > (1 if has_needle else 0)
    count = len(acc_rows)
    min_h = PAD + HEADER_H + 16 + count * 44.0 + PAD
    max_h = PAD + HEADER_H + 16 + count * 76.0 + PAD

    def draw(box: Box) -> str:
        return _draw_accuracy_needle_deltas(box, acc_rows, has_needle=has_needle, has_acc=has_acc)

    return Slot(draw, min_h, max(min_h, max_h), sink=False, floor=130.0)


def _draw_accuracy_needle_deltas(
    box: Box,
    acc_rows: list[AccuracyDeltaRow],
    *,
    has_needle: bool,
    has_acc: bool,
) -> str:
    title = (
        "ACCURACY & RETRIEVAL"
        if has_acc and has_needle
        else ("RETRIEVAL DELTA" if has_needle else "ACCURACY DELTAS")
    )
    out = [frame(box), panel_header(box, title, PREFILL)]
    body = content_box(box)

    max_rows = max(int(body.h // 40.0), 1)
    shown = acc_rows[:max_rows]
    row_h = min(body.h / max(len(shown), 1), 76.0)
    top = body.y + max((body.h - row_h * len(shown)) / 2, 0.0)

    for i, item in enumerate(shown):
        ry = top + i * row_h
        base = ry + row_h * 0.42
        d_s = item.delta
        d_col = _POLARITY_COLORS[item.polarity]
        right_txt = f"{item.left_text} \u2192 {item.right_text}"
        delta_w = text_width(d_s, 13, font="mono", weight=600) + 12
        right_w = text_width(right_txt, 14, font="mono", weight=500)
        left_room = max(body.w - delta_w - right_w - 20, 48.0)
        lbl_runs = [Run(fit(item.label, left_room, 14, weight=600), 14, TEXT_2, "sans", 600)]
        if item.sub:
            lbl_w = runs_width(lbl_runs)
            if left_room - lbl_w >= 80:
                lbl_runs.append(
                    Run(
                        fit(item.sub, left_room - lbl_w - 10, 12, font="mono"),
                        12,
                        MUTED,
                        "mono",
                        gap=10,
                    )
                )
        out.append(runs_text(body.x, base, lbl_runs))
        out.append(
            text(
                body.right - delta_w,
                base,
                right_txt,
                size=14,
                fill=TEXT,
                font="mono",
                weight=500,
                anchor="end",
            )
        )
        out.append(
            text(body.right, base, d_s, size=13, fill=d_col, font="mono", weight=600, anchor="end")
        )
        bar_y = base + 10
        if bar_y + 12 <= ry + row_h:
            pct_a = max(0.0, min((item.left_accuracy or 0.0) * 100.0, 100.0))
            pct_b = max(0.0, min((item.right_accuracy or 0.0) * 100.0, 100.0))
            out.append(rect(body.x, bar_y, body.w, 4, fill=FAINT, rx=2))
            if pct_a > 0:
                out.append(
                    rect(
                        body.x,
                        bar_y,
                        max(body.w * pct_a / 100.0, 4.0),
                        4,
                        fill=BRAND_A,
                        rx=2,
                        opacity=0.75,
                    )
                )
            out.append(rect(body.x, bar_y + 6, body.w, 4, fill=FAINT, rx=2))
            if pct_b > 0:
                out.append(
                    rect(
                        body.x,
                        bar_y + 6,
                        max(body.w * pct_b / 100.0, 4.0),
                        4,
                        fill=bar_color(pct_b),
                        rx=2,
                    )
                )
    return "".join(out)


def _perf_delta_slot(left: CardData, right: CardData) -> Slot | None:
    la_s, rb_s = single_stream(left), single_stream(right)
    ca_s, cb_s = concurrency_series(left), concurrency_series(right)
    if not la_s and not rb_s and not ca_s and not cb_s:
        return None
    la_by_d = {p.depth: p for p in la_s}
    rb_by_d = {p.depth: p for p in rb_s}
    depths = sorted({*la_by_d.keys(), *rb_by_d.keys()})
    rows_n = min(len(depths), 5) + (1 if (len(ca_s) >= 2 or len(cb_s) >= 2) else 0)
    min_h = PAD + HEADER_H + 16 + max(rows_n, 1) * 30.0 + PAD
    max_h = PAD + HEADER_H + 16 + max(rows_n, 1) * 52.0 + PAD

    def draw(box: Box) -> str:
        out = [frame(box), panel_header(box, "THROUGHPUT DELTAS", DECODE)]
        body = content_box(box)
        items: list[tuple[str, float | None, float | None, str, str, str]] = []
        for d in depths[:5]:
            pa, pb = la_by_d.get(d), rb_by_d.get(d)
            va = f"{fmt.rate(pa.tg_tps)} tok/s" if pa else "—"
            vb = f"{fmt.rate(pb.tg_tps)} tok/s" if pb else "—"
            d_s, polarity = relative_delta(
                pa.tg_tps if pa is not None else None,
                pb.tg_tps if pb is not None else None,
                higher_is_better=True,
                single_sided_labels=False,
            )
            items.append(
                (
                    f"Depth {fmt.tokens(d)} decode",
                    pa.tg_tps if pa else None,
                    pb.tg_tps if pb else None,
                    f"{va} \u2192 {vb}",
                    d_s,
                    _POLARITY_COLORS[polarity],
                )
            )
        if len(ca_s) >= 2 or len(cb_s) >= 2:
            pa_pk = max(ca_s, key=lambda p: p.tg_tps_total) if ca_s else None
            pb_pk = max(cb_s, key=lambda p: p.tg_tps_total) if cb_s else None
            va = f"{fmt.rate(pa_pk.tg_tps_total)} (c={pa_pk.concurrency})" if pa_pk else "—"
            vb = f"{fmt.rate(pb_pk.tg_tps_total)} (c={pb_pk.concurrency})" if pb_pk else "—"
            d_s, polarity = relative_delta(
                pa_pk.tg_tps_total if pa_pk is not None else None,
                pb_pk.tg_tps_total if pb_pk is not None else None,
                higher_is_better=True,
                single_sided_labels=False,
            )
            items.append(
                (
                    "Peak aggregate",
                    pa_pk.tg_tps_total if pa_pk else None,
                    pb_pk.tg_tps_total if pb_pk else None,
                    f"{va} \u2192 {vb}",
                    d_s,
                    _POLARITY_COLORS[polarity],
                )
            )

        max_fit = max(int(body.h // 32.0), 1)
        shown = items[:max_fit]
        row_h = min(body.h / max(len(shown), 1), 64.0)
        top = body.y + max((body.h - row_h * len(shown)) / 2, 0.0)
        for idx, (lbl, va_num, vb_num, vals, d_s, d_col) in enumerate(shown):
            ry = top + idx * row_h
            y_pos = ry + row_h * 0.48
            d_w = text_width(d_s, 13, font="mono", weight=600) + 12
            v_w = text_width(vals, 13, font="mono")
            show_bars = body.w >= 540 and row_h >= 42.0
            bar_w = min(body.w * 0.34, 340.0) if show_bars else 0.0
            lbl_room = max(body.w - d_w - v_w - bar_w - (36.0 if show_bars else 16.0), 48.0)
            out.append(
                text(
                    body.x,
                    y_pos,
                    fit(lbl, lbl_room, 14, weight=500),
                    size=14,
                    fill=TEXT_2,
                    weight=500,
                )
            )
            if show_bars:
                bar_x = body.right - d_w - v_w - bar_w - 16
                peak = max(va_num or 0.0, vb_num or 0.0, 1e-9)
                out.append(rect(bar_x, y_pos - 9, bar_w, 4, fill=FAINT, rx=2))
                if va_num and va_num > 0:
                    out.append(
                        rect(
                            bar_x,
                            y_pos - 9,
                            max(bar_w * va_num / peak, 4.0),
                            4,
                            fill=BRAND_A,
                            rx=2,
                            opacity=0.75,
                        )
                    )
                out.append(rect(bar_x, y_pos - 3, bar_w, 4, fill=FAINT, rx=2))
                if vb_num and vb_num > 0:
                    out.append(
                        rect(
                            bar_x, y_pos - 3, max(bar_w * vb_num / peak, 4.0), 4, fill=BRAND_B, rx=2
                        )
                    )
            out.append(
                text(body.right - d_w, y_pos, vals, size=13, fill=TEXT, font="mono", anchor="end")
            )
            out.append(
                text(
                    body.right,
                    y_pos,
                    d_s,
                    size=13,
                    fill=d_col,
                    font="mono",
                    weight=600,
                    anchor="end",
                )
            )
        return "".join(out)

    return Slot(draw, min_h, max(min_h, max_h), sink=False, floor=110.0)


def _compare_footer(
    x: float,
    y: float,
    right_x: float,
    left: CardData,
    right: CardData,
    comparison: Mapping[str, Any] | None,
) -> str:
    room = right_x - x - text_width(REPO, 12, font="mono") - 32
    va = version_label(clean(left.tool_version) or "unknown")
    vb = version_label(clean(right.tool_version) or "unknown")
    head = (
        f"tool-eval-bench {va}"
        if va == vb
        else f"tool-eval-bench {va} vs {public_version(clean(right.tool_version) or 'unknown')}"
    )
    parts = [head]
    fa = clean(left.fingerprint or "")[:8]
    fb = clean(right.fingerprint or "")[:8]
    if fa or fb:
        parts.append(f"cfg {fa or '?'}\u2192{fb or '?'}")
    if comparison:
        warns = comparison.get("comparability_warnings") or []
        if warns:
            n = len(warns)
            parts.append(f"{n} comparability {'warning' if n == 1 else 'warnings'}")
    receipt = fit(MID.join(parts), max(room, 120.0), 12, font="mono")
    return (
        line(x, y - 22, right_x, y - 22, stroke=STROKE, opacity=0.08)
        + text(x, y, receipt, size=12, fill=MUTED, font="mono")
        + text(right_x, y, REPO, size=12, fill=TEXT_2, font="mono", anchor="end")
    )
