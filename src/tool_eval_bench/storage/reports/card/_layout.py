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
    Hint,
    Slot,
    _hint_slot,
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


def _concurrency_slot(data: CardData, *, paired: bool = True) -> Slot:
    draw = lambda b: concurrency_panel(b, data)  # noqa: E731
    if len(concurrency_series(data)) >= 2:
        return Slot(draw, 200, 340, sink=paired, rigid=not paired, floor=172)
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


def _evidence(data: CardData, width: float, hints: list[Hint]) -> Slot | None:
    if data.tool_eval is not None:
        return _smarts_slot(data, width)
    if data.accuracy:
        return _accuracy_slot(data)
    hints.append(ACCURACY_HINT)
    return None


def _heroes(data: CardData) -> list[Hero]:
    base, deep = base_point(data), deepest_point(data)
    heroes: list[Hero] = []
    if base is None or deep is None:
        heroes += [
            Hero("DECODE", DECODE, flags=("--perf",)),
            Hero("PREFILL", PREFILL, flags=("--perf",)),
            Hero("TIME TO FIRST TOKEN", TTFT, flags=("--perf",)),
        ]
    else:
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
    hints: list[Hint] = []
    slots: list[Slot] = []
    if data.perf:
        out.append(_stamp(x, 180, inner, data))
        out.append(_hero_row(_hero_boxes(x, 220, inner, 152, 4), _heroes(data)))
        top = 220 + 152 + GAP
        slots.append(_long_slot(data))
        needle = _needle_slot(data)
        conc = _concurrency_slot(data, paired=needle is not None)
        slots.append(
            row([conc, needle]) if needle else row([conc, _hint_slot(NEEDLE_HINT)], [2, 1])
        )
        if data.tool_eval is not None:
            slots.append(_smarts_slot(data, inner))
        elif data.accuracy:
            slots.append(_accuracy_slot(data))
        else:
            hints.append(ACCURACY_HINT)
    else:
        top = 188
        te = data.tool_eval
        hints.append(SPEED_HINT)
        if te is not None and data.accuracy:
            slots.append(
                row([_score_slot(te, sink=False), _accuracy_slot(data, rigid=True)], [3, 2])
            )
        elif te is not None:
            slots.append(_score_slot(te, sink=False))
        elif data.accuracy:
            slots.append(_accuracy_slot(data, sink=True))
        if te is not None:
            slots.append(_smarts_slot(data, inner, show_outcome=False, show_chips=False))
        needle = _needle_slot(data)
        if needle is not None:
            slots.append(needle)
        else:
            hints.append(NEEDLE_HINT)
        if te is None:
            hints.append(TOOL_HINT)
        if not data.accuracy:
            hints.append(ACCURACY_HINT)
    slots += hint_rows(hints, inner, alone=not slots)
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
    out = [_brand_row(x, top, x + left_w, data)]
    size, lines = _model_lines(data.model, left_w, 52, 30, 2)
    first_baseline = top + 36 + size * 0.78
    out.append(_model_name(x, first_baseline, data, size, lines))
    chips_y = first_baseline + (len(lines) - 1) * size * 1.08 + 20
    out.append(_chips(x, chips_y, left_w, data))
    below_chips = chips_y + 32 + 24
    area = Box(area_x, top, area_w, bottom - top)
    if data.perf:
        out.append(_stamp(x, below_chips, left_w, data))
        tiles_y, tile_h = below_chips + 40, 152
        boxes = _hero_boxes(x, tiles_y, left_w, tile_h, 2) + _hero_boxes(
            x, tiles_y + tile_h + GAP, left_w, tile_h, 2
        )
        out.append(_hero_row(boxes, _heroes(data)))
        conc_y = tiles_y + 2 * tile_h + 2 * GAP
        out.append(concurrency_panel(Box(x, conc_y, left_w, bottom - conc_y), data))
        out.append(_landscape_perf_area(data, area, col_w))
    else:
        out.append(
            _landscape_score_area(data, Box(x, below_chips, left_w, bottom - below_chips), area)
        )
    out.append(_footer(x, footer_y, right, data))
    return "".join(out)


def _landscape_perf_area(data: CardData, area: Box, col_w: float) -> str:
    hints: list[Hint] = []
    needle = _needle_slot(data)
    if has_long_context(data):
        first, second = (
            Box(area.x, area.y, col_w, area.h),
            Box(area.right - col_w, area.y, col_w, area.h),
        )
        slots: list[Slot] = []
        evidence = _evidence(data, col_w, hints)
        if evidence is not None:
            slots.append(evidence)
        if needle is not None:
            slots.append(needle)
        else:
            hints.insert(0, NEEDLE_HINT)
        slots += hint_rows(hints, col_w, alone=not slots)
        return long_context_panel(first, data) + stack(second, slots)
    if needle is None:
        hints.append(NEEDLE_HINT)
    pair_w = col_w if needle is not None else area.w
    evidence = _evidence(data, pair_w, hints)
    pair = [s for s in (needle, evidence) if s is not None]
    slots = [_long_slot(data)]
    if pair:
        slots.append(row(pair))
    slots += hint_rows(hints, area.w)
    return stack(area, slots)


def _landscape_score_area(data: CardData, left: Box, area: Box) -> str:
    te = data.tool_eval
    hints: list[Hint] = [SPEED_HINT]
    left_slots: list[Slot] = []
    if te is not None:
        left_slots.append(_score_slot(te))
    if data.accuracy:
        left_slots.append(_accuracy_slot(data, sink=te is None))
    left_hints: list[Hint] = []
    if te is None:
        (hints if left_slots else left_hints).append(TOOL_HINT)
    if not data.accuracy:
        (hints if left_slots else left_hints).append(ACCURACY_HINT)
    slots: list[Slot] = []
    if te is not None:
        slots.append(_smarts_slot(data, area.w, show_outcome=False, show_chips=False))
    needle = _needle_slot(data)
    if needle is not None:
        slots.append(needle)
    else:
        hints.insert(1, NEEDLE_HINT)
    slots += hint_rows(hints, area.w, alone=not slots)
    left_slots += hint_rows(left_hints, left.w, alone=not left_slots)
    return stack(left, left_slots) + stack(area, slots)
