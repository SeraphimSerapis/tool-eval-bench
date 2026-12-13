"""Card composition: hero row and portrait/landscape layout orchestration."""

from __future__ import annotations

import hashlib
import math
import re

from tool_eval_bench.domain.card import CardData, CardLayout, ToolEvalSummary
from tool_eval_bench.storage.reports.card import _format as fmt
from tool_eval_bench.storage.reports.card._allocator import (
    ACCURACY_HINT,
    NEEDLE_HINT,
    SPEED_HINT,
    TOOL_HINT,
    Slot,
    allocate,
    hint_rows,
    row,
    stack,
)
from tool_eval_bench.storage.reports.card._data import (
    base_point,
    cached_ttft_label,
    concurrency_series,
    deepest_point,
    has_long_context,
    is_subset,
    needs_caution,
    paired_wordings,
    plottable,
    rating_parts,
    scope_label,
    score_details,
    stream_concurrency,
    suite_tag,
)
from tool_eval_bench.storage.reports.card._header import (
    CHIP_GAP,
    CHIP_PAD,
    REPO,
    _brand_row,
    _chips,
    _footer,
    _model_lines,
    _model_name,
    _stamp,
    chip_labels,
    footer_receipt,
    stamp_runs,
)
from tool_eval_bench.storage.reports.card._panels import (
    MID,
    Hero,
    accuracy_height,
    accuracy_min_height,
    accuracy_panel,
    concurrency_panel,
    hero_tile,
    hero_value_size,
    long_context_panel,
    needle_panel,
    score_block,
    smarts_height,
    smarts_panel,
)
from tool_eval_bench.storage.reports.card._svg import clean, esc
from tool_eval_bench.storage.reports.card._theme import (
    DECODE,
    GAP,
    MUTED,
    PREFILL,
    TOOL,
    TTFT,
    WARN,
    Box,
    background,
    defs,
)

SIZES: dict[str, tuple[int, int]] = {"portrait": (1080, 1350), "landscape": (1600, 900)}

__all__ = [
    "ACCURACY_HINT",
    "CHIP_GAP",
    "CHIP_PAD",
    "NEEDLE_HINT",
    "REPO",
    "SIZES",
    "SPEED_HINT",
    "TOOL_HINT",
    "Slot",
    "_model_lines",
    "allocate",
    "chip_labels",
    "footer_receipt",
    "hint_rows",
    "render",
    "scope_ids",
    "stamp_runs",
]


def render(data: CardData, layout: CardLayout) -> str:
    if layout not in SIZES:
        raise ValueError(f"unknown card layout: {layout!r}")
    width, height = SIZES[layout]
    data = plottable(data)
    body = (
        _portrait(data, width, height) if layout == "portrait" else _landscape(data, width, height)
    )
    title = esc(f"{clean(data.model)} benchmark card")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f"<title>{title}</title>"
        "<style>text{font-variant-numeric:tabular-nums;font-kerning:normal}</style>"
        f"{defs(width, height)}{background(width, height)}{body}</svg>"
    )
    return scope_ids(svg)


_ID = re.compile(r'id="([A-Za-z][\w-]*)"')
_URL = re.compile(r'="url\(#([A-Za-z][\w-]*)\)"')


def scope_ids(svg: str) -> str:
    """Prefix every id with a hash of the card, so two cards inlined in one page do not collide."""
    prefix = "c" + hashlib.sha256(svg.encode()).hexdigest()[:8]
    ids = set(_ID.findall(svg))
    svg = _ID.sub(lambda m: f'id="{prefix}-{m.group(1)}"', svg)
    return _URL.sub(
        lambda m: f'="url(#{prefix}-{m.group(1)})"' if m.group(1) in ids else m.group(0), svg
    )


def _long_slot(data: CardData) -> Slot:
    draw = lambda b: long_context_panel(b, data)  # noqa: E731
    if has_long_context(data):
        return Slot(draw, 300, 460, sink=True, floor=250)
    return Slot(draw, 144, 152, rigid=True)


def _concurrency_slot(data: CardData, *, paired: bool = True, lone: bool = False) -> Slot:
    draw = lambda b: concurrency_panel(b, data)  # noqa: E731
    if len(concurrency_series(data)) >= 2:
        expand = paired or lone
        return Slot(draw, 200, 340, sink=expand, rigid=not expand, floor=172)
    return Slot(draw, 128, 152, rigid=True)


def _needle_slot(data: CardData) -> Slot | None:
    if data.needle is None:
        return None
    draw = lambda b: needle_panel(b, data)  # noqa: E731
    if data.needle.cells:
        return Slot(draw, 200, 360, sink=True, floor=172)
    return Slot(draw, 150, 220, floor=128)


def _smarts_slot(
    data: CardData, width: float, *, show_outcome: bool = True, show_chips: bool = True
) -> Slot:
    floor, low, high = smarts_height(data, width, show_outcome=show_outcome, show_chips=show_chips)
    return Slot(
        lambda b: smarts_panel(b, data, show_outcome=show_outcome, show_chips=show_chips),
        low,
        high,
        rigid=True,
        floor=floor,
    )


def _accuracy_slot(data: CardData, *, sink: bool = False, rigid: bool = False) -> Slot:
    count = len(data.accuracy)
    return Slot(
        lambda b: accuracy_panel(b, data),
        accuracy_min_height(count),
        accuracy_height(count),
        sink=sink,
        rigid=rigid,
        floor=accuracy_min_height(count) - 8 * count,
    )


def _score_slot(te: ToolEvalSummary, *, sink: bool = True) -> Slot:
    return Slot(lambda b: score_block(b, te), 260, 440, sink=sink, rigid=not sink, floor=240)


def _evidence(data: CardData, width: float) -> Slot | None:
    if data.tool_eval is not None:
        return _smarts_slot(data, width, show_chips=bool(data.accuracy))
    if data.accuracy:
        return _accuracy_slot(data)
    return None


def _heroes(data: CardData) -> list[Hero]:
    base, deep = base_point(data), deepest_point(data)
    heroes: list[Hero] = []
    if base is not None and deep is not None:
        level = stream_concurrency(data)
        where = f"depth {fmt.tokens(base.depth)}"
        tg = f"{MID}tg {data.perf_tg:,}" if data.perf_tg else ""
        pp = f"{MID}pp {data.perf_pp:,}" if data.perf_pp else ""
        variants = (
            ["single stream"] if level == 1 else [f"per request at c={level}", f"at c={level}"]
        )
        if base.tg_estimated:
            variants = [*(f"{v}, estimated" for v in variants), "estimated"]
        heroes.append(
            Hero(
                "DECODE",
                DECODE,
                fmt.rate(base.tg_tps),
                "tok/s",
                tuple(variants),
                sub2=f"{where}{tg}",
            )
        )
        if base.pp_estimated:
            pp_sub: str | tuple[str, ...] = "estimated"
        elif level == 1:
            pp_sub = "prompt processing"
        else:
            pp_sub = (f"prompt processing at c={level}", f"at c={level}")
        heroes.append(
            Hero("PREFILL", PREFILL, fmt.rate(base.pp_tps), "tok/s", pp_sub, sub2=f"{where}{pp}")
        )
        number, unit = fmt.duration(deep.ttft_ms)
        label = f"TTFT @ {fmt.tokens(deep.depth)}" if deep.depth else "TIME TO FIRST TOKEN"
        cold = (
            ("cold, full context prefill", "cold, full prefill")
            if deep.depth
            else "cold, full prefill"
        )
        cached = (
            cached_ttft_label(data, fmt.duration_text(deep.cached_ttft_ms))
            if deep.cached_ttft_ms is not None
            else None
        )
        heroes.append(Hero(label, TTFT, number, unit, cold, sub2=cached))
    if data.tool_eval is not None:
        heroes.append(_tool_hero(data))
    return heroes


def _tool_hero(data: CardData) -> Hero:
    te = data.tool_eval
    if te is None:
        return Hero("TOOL CALLING", TOOL, flags=("drop --perf-only",))
    if not math.isfinite(te.score):
        return Hero(
            "TOOL CALLING",
            TOOL,
            "—",
            "",
            sub=(te.rating or "Withheld",),
            sub_color=WARN,
            sub2=tuple(score_details(te)),
            sub2_color=WARN if needs_caution(te) else MUTED,
        )
    score = fmt.score(te.score)
    if is_subset(te):
        extra = [f"{te.passed} of {te.total} passed"]
        if te.trials > 1:
            extra.append(f"mean of {te.trials} trials")
        if te.safety_capped:
            extra.append("safety-capped")
        tag = suite_tag(te)
        scopes = (
            scope_label(te),
            *([f"subset: {te.total} of {te.suite_size}{MID}{tag}"] if tag else []),
            scope_label(te, tag=False),
            f"subset: {te.total} of {te.suite_size}",
        )
        return Hero(
            "TOOL CALLING",
            TOOL,
            score,
            "/100",
            sub=tuple(paired_wordings(te, list(dict.fromkeys(scopes)))),
            sub_color=WARN,
            sub2=(MID.join(extra), extra[0]),
        )
    return Hero(
        "TOOL CALLING",
        TOOL,
        score,
        "/100",
        stars=rating_parts(te.rating),
        capped=te.safety_capped,
        sub2=tuple(score_details(te)),
        sub2_color=WARN if needs_caution(te) else MUTED,
    )


def _hero_boxes(x: float, y: float, width: float, height: float, count: int) -> list[Box]:
    w = (width - GAP * (count - 1)) / count
    return [Box(x + i * (w + GAP), y, w, height) for i in range(count)]


def _hero_row(boxes: list[Box], heroes: list[Hero]) -> str:
    size = hero_value_size(heroes, boxes, max_size=56)
    return "".join(hero_tile(b, h, size) for b, h in zip(boxes, heroes, strict=True))


def _portrait(data: CardData, width: int, height: int) -> str:
    margin = 56
    x, inner, right = margin, width - 2 * margin, width - margin
    out = [_brand_row(x, 40, right, data)]
    size, lines = _model_lines(data.model, inner, 60, 34, 1)
    out.append(_model_name(x, 114, data, size, lines))
    out.append(_chips(x, 132, inner, data))
    footer_y, bottom = height - 32, height - 70
    slots: list[Slot] = []
    if data.perf:
        out.append(_stamp(x, 180, inner, data))
        heroes = _heroes(data)
        out.append(_hero_row(_hero_boxes(x, 220, inner, 152, len(heroes)), heroes))
        top = 220 + 152 + GAP
        slots.append(_long_slot(data))
        needle = _needle_slot(data)
        has_evidence = data.tool_eval is not None or bool(data.accuracy)
        conc = _concurrency_slot(
            data, paired=needle is not None, lone=needle is None and not has_evidence
        )
        slots.append(row([conc, needle]) if needle else conc)
        if data.tool_eval is not None:
            slots.append(_smarts_slot(data, inner, show_chips=bool(data.accuracy)))
        elif data.accuracy:
            slots.append(_accuracy_slot(data, sink=True))
    else:
        top = 188
        te = data.tool_eval
        needle = _needle_slot(data)
        if te is not None and data.accuracy:
            slots.append(
                row([_score_slot(te, sink=False), _accuracy_slot(data, rigid=True)], [3, 2])
            )
        elif te is not None:
            slots.append(_score_slot(te, sink=needle is None))
        elif data.accuracy:
            slots.append(_accuracy_slot(data, sink=needle is None))
        if te is not None:
            slots.append(_smarts_slot(data, inner, show_outcome=False, show_chips=False))
        if needle is not None:
            slots.append(needle)
    out.append(stack(Box(x, top, inner, bottom - top), slots))
    out.append(_footer(x, footer_y, right, data))
    return "".join(out)


def _landscape(data: CardData, width: int, height: int) -> str:
    margin, left_w = 48, 520
    x, right = margin, width - margin
    area_x = x + left_w + 24
    area_w = right - area_x
    col_w = (area_w - 24) / 2
    footer_y, bottom, top = height - 32, height - 70, 40
    solo_non_perf = (
        not data.perf
        and data.tool_eval is None
        and (bool(data.accuracy) ^ (data.needle is not None))
    )
    header_w = right - x if solo_non_perf else left_w
    out = [_brand_row(x, top, right if solo_non_perf else x + left_w, data)]
    size, lines = _model_lines(
        data.model, header_w, 56 if solo_non_perf else 52, 30, 1 if solo_non_perf else 2
    )
    first_baseline = top + 36 + size * 0.78
    out.append(_model_name(x, first_baseline, data, size, lines))
    chips_y = first_baseline + (len(lines) - 1) * size * 1.08 + 20
    out.append(_chips(x, chips_y, header_w, data))
    below_chips = chips_y + 32 + 24
    area = Box(area_x, top, area_w, bottom - top)
    if data.perf:
        out.append(_stamp(x, below_chips, left_w, data))
        tiles_y, tile_h = below_chips + 40, 152
        heroes = _heroes(data)
        needle = _needle_slot(data)
        has_evidence = data.tool_eval is not None or bool(data.accuracy)
        if not has_long_context(data) and needle is None and not has_evidence:
            stacked_h = min(
                168.0, (bottom - tiles_y - GAP * max(len(heroes) - 1, 0)) / max(len(heroes), 1)
            )
            boxes = [
                Box(x, tiles_y + i * (stacked_h + GAP), left_w, stacked_h)
                for i in range(len(heroes))
            ]
            out.append(_hero_row(boxes, heroes))
            conc_slot = _concurrency_slot(data, paired=False, lone=True)
            out.append(stack(area, [_long_slot(data), conc_slot]))
        else:
            if len(heroes) == 4:
                boxes = _hero_boxes(x, tiles_y, left_w, tile_h, 2) + _hero_boxes(
                    x, tiles_y + tile_h + GAP, left_w, tile_h, 2
                )
            elif len(heroes) == 3:
                boxes = _hero_boxes(x, tiles_y, left_w, tile_h, 2) + [
                    Box(x, tiles_y + tile_h + GAP, left_w, tile_h)
                ]
            else:
                boxes = _hero_boxes(x, tiles_y, left_w, tile_h, max(len(heroes), 1))
            out.append(_hero_row(boxes, heroes))
            conc_y = tiles_y + 2 * tile_h + 2 * GAP
            out.append(concurrency_panel(Box(x, conc_y, left_w, bottom - conc_y), data))
            out.append(_landscape_perf_area(data, area, col_w))
    elif solo_non_perf:
        full_area = Box(x, below_chips, right - x, bottom - below_chips)
        slot = _accuracy_slot(data, sink=True) if data.accuracy else _needle_slot(data)
        if slot is not None:
            out.append(stack(full_area, [slot]))
    else:
        out.append(
            _landscape_score_area(data, Box(x, below_chips, left_w, bottom - below_chips), area)
        )
    out.append(_footer(x, footer_y, right, data))
    return "".join(out)


def _landscape_perf_area(data: CardData, area: Box, col_w: float) -> str:
    needle = _needle_slot(data)
    if has_long_context(data):
        evidence = _evidence(data, col_w)
        right_slots = [s for s in (evidence, needle) if s is not None]
        if not right_slots:
            return long_context_panel(area, data)
        first = Box(area.x, area.y, col_w, area.h)
        second = Box(area.right - col_w, area.y, col_w, area.h)
        return long_context_panel(first, data) + stack(second, right_slots)
    pair_w = col_w if needle is not None else area.w
    evidence = _evidence(data, pair_w)
    pair = [s for s in (needle, evidence) if s is not None]
    slots = [_long_slot(data)]
    if pair:
        slots.append(row(pair))
    return stack(area, slots)


def _landscape_score_area(data: CardData, left: Box, area: Box) -> str:
    te = data.tool_eval
    needle = _needle_slot(data)
    if te is not None:
        left_slots: list[Slot] = [_score_slot(te)]
        if data.accuracy:
            left_slots.append(_accuracy_slot(data, sink=False))
        right_slots: list[Slot] = [_smarts_slot(data, area.w, show_outcome=False, show_chips=False)]
        if needle is not None:
            right_slots.append(needle)
        return stack(left, left_slots) + stack(area, right_slots)
    if data.accuracy and needle is not None:
        return stack(left, [_accuracy_slot(data, sink=True)]) + stack(area, [needle])
    if data.accuracy:
        return stack(area, [_accuracy_slot(data, sink=True)])
    if needle is not None:
        return stack(area, [needle])
    return ""
