"""Card brand header, model title, metadata chips, perf stamp, and footer receipt."""

from __future__ import annotations

from tool_eval_bench.domain.card import CardData
from tool_eval_bench.storage.reports.card import _format as fmt
from tool_eval_bench.storage.reports.card._data import (
    cap_note,
    concurrency_series,
    display_date,
    engine_label,
    perf_warnings,
    pp_tg_label,
    preset_label,
    single_stream,
    version_label,
    window_capped,
)
from tool_eval_bench.storage.reports.card._fonts import FAMILIES, text_width
from tool_eval_bench.storage.reports.card._panels import MID, pill
from tool_eval_bench.storage.reports.card._svg import (
    ELLIPSIS,
    Run,
    attrs,
    clean,
    esc,
    fit,
    line,
    rect,
    runs_text,
    runs_width,
    text,
    tspan,
)
from tool_eval_bench.storage.reports.card._theme import DECODE, MUTED, STROKE, TEXT, TEXT_2, WARN

REPO = "github.com/SeraphimSerapis/tool-eval-bench"
CHIP_GAP = 8.0
CHIP_PAD = 14.0
CHIP_MIN = 90.0


def _brand_row(x: float, y: float, right: float, data: CardData) -> str:
    out = [
        rect(x, y, 20, 20, fill="url(#brand)", rx=6),
        rect(x + 6, y + 6, 8, 8, fill="#05070D", rx=2, opacity=0.85),
        text(
            x + 32,
            y + 15,
            "TOOL-EVAL-BENCH",
            size=13,
            fill=TEXT_2,
            font="mono",
            weight=500,
            tracking=2.6,
        ),
        text(
            right,
            y + 15,
            display_date(data.created_at),
            size=13,
            fill=MUTED,
            font="mono",
            anchor="end",
        ),
    ]
    return "".join(out)


def _model_lines(
    model: str, width: float, max_size: int, min_size: int, max_lines: int
) -> tuple[int, list[str]]:
    """Largest size that fits on one line, else a two-line break, else an ellipsis."""
    model = clean(model) or "unknown model"

    def w(s: str, size: int) -> float:
        return text_width(s, size, font="display", weight=700, tracking=-1.0)

    for size in range(max_size, min_size - 1, -2):
        if w(model, size) <= width:
            return size, [model]
    if max_lines >= 2:
        breaks = [i + 1 for i, ch in enumerate(model) if ch in "/-_ ." and 0 < i < len(model) - 1]
        for size in range(max_size, min_size - 1, -2):
            best: tuple[float, list[str]] | None = None
            for b in breaks:
                a, c = model[:b].rstrip(), model[b:].lstrip()
                worst = max(w(a, size), w(c, size))
                if worst <= width and (best is None or worst < best[0]):
                    best = (worst, [a, c])
            if best is not None:
                return size, best[1]
        first = ""
        for b in reversed(breaks):
            if w(model[:b], min_size) <= width:
                first = model[:b]
                break
        if not first:
            first = fit(model, width, min_size, font="display", weight=700, tracking=-1.0).rstrip(
                ELLIPSIS
            )
        rest = model[len(first) :].lstrip()
        second = fit(rest, width, min_size, font="display", weight=700, tracking=-1.0, middle=True)
        return min_size, [first.rstrip(), second]
    return min_size, [
        fit(model, width, min_size, font="display", weight=700, tracking=-1.0, middle=True)
    ]


def _model_name(x: float, y: float, data: CardData, size: int, lines: list[str]) -> str:
    """Model name with the organisation prefix (``org/``) dimmed."""
    model = clean(data.model)
    org = model[: model.rfind("/") + 1] if "/" in model else ""
    out = []
    for i, line_text in enumerate(lines):
        baseline = y + i * size * 1.08
        if org and i == 0 and line_text.startswith(org):
            body = tspan(org, fill=TEXT_2, fill_opacity=0.62) + esc(line_text[len(org) :])
        else:
            body = esc(line_text)
        out.append(
            f"<text {attrs(x=float(x), y=float(baseline), font_family=FAMILIES['display'], font_size=float(size), font_weight=700, fill=TEXT, letter_spacing=-1.0)}>{body}</text>"
        )
    return "".join(out)


def chip_labels(data: CardData, width: float) -> list[str]:
    """Header chip texts that fit ``width`` together, shortened as needed."""
    context = fmt.tokens(data.max_context) if data.max_context else None
    labels = [
        clean(label)
        for label in (
            engine_label(data.engine, data.engine_version),
            data.quantization,
            data.hardware,
            f"{context} context" if context else None,
        )
        if label and clean(label)
    ]

    def chip_w(label: str) -> float:
        return text_width(label, 14, weight=500) + 2 * CHIP_PAD

    def total(items: list[str]) -> float:
        return sum(chip_w(lbl) for lbl in items) + CHIP_GAP * max(len(items) - 1, 0)

    if context and total(labels) > width:
        labels[-1] = f"{context} ctx"
    while labels and total(labels) > width:
        gaps = CHIP_GAP * (len(labels) - 1)
        if sum(min(chip_w(lbl), CHIP_MIN) for lbl in labels) + gaps > width:
            labels.pop()
            continue
        lo, hi = CHIP_MIN, max(chip_w(lbl) for lbl in labels)
        for _ in range(24):
            mid = (lo + hi) / 2
            if sum(min(chip_w(lbl), mid) for lbl in labels) + gaps <= width:
                lo = mid
            else:
                hi = mid
        labels = [
            lbl if chip_w(lbl) <= lo else fit(lbl, lo - 2 * CHIP_PAD, 14, weight=500)
            for lbl in labels
        ]
    return labels


def _chips(x: float, y: float, width: float, data: CardData) -> str:
    out = []
    px = x
    for label in chip_labels(data, width):
        chip, w = pill(
            px, y, label, size=14, font="sans", weight=500, color=TEXT_2, height=32, pad=CHIP_PAD
        )
        out.append(chip)
        px += w + CHIP_GAP
    return "".join(out)


def stamp_runs(data: CardData, room: float) -> list[Run]:
    """The sweep shape beside the preset stamp, and any reason it is partial."""
    series = single_stream(data)
    levels = concurrency_series(data)
    parts = [p for p in (pp_tg_label(data),) if p]
    if len(series) > 1:
        parts.append(f"depth {fmt.tokens(series[0].depth)}\u2013{fmt.tokens(series[-1].depth)}")
    if len(levels) > 1:
        parts.append(f"c={levels[0].concurrency}\u2013{levels[-1].concurrency}")
    warnings = perf_warnings(data)
    capped = window_capped(data)
    warn_options = [
        MID.join([*warnings, cap_note(data)] if capped else warnings),
        MID.join([*warnings, f"capped at {fmt.tokens(series[-1].depth)}"] if capped else warnings),
    ]

    def build(keep: int, warn: str) -> list[Run]:
        runs = []
        if keep:
            runs.append(Run(MID.join(parts[:keep]), 13, MUTED, "mono"))
        if warn:
            runs.append(Run(warn, 13, WARN, "mono", 500, gap=12 if keep else 0))
        return runs

    for warn in dict.fromkeys(warn_options):
        for keep in range(len(parts), -1, -1):
            runs = build(keep, warn)
            if not runs or runs_width(runs) <= room:
                return runs
    warn = warn_options[-1]
    return (
        [Run(fit(warn, room, 13, font="mono", weight=500), 13, WARN, "mono", 500)] if warn else []
    )


def _stamp(x: float, y: float, width: float, data: CardData) -> str:
    """The perf preset stamp, kept beside the speed numbers."""
    label = preset_label(data)
    if label is None:
        return ""
    chip, w = pill(
        x,
        y,
        label,
        size=12,
        font="mono",
        weight=500,
        color=DECODE,
        fill=DECODE,
        fill_opacity=0.10,
        stroke_opacity=0.45,
        height=28,
        tracking=1.2,
    )
    runs = stamp_runs(data, width - w - 12)
    return chip + runs_text(x + w + 12, y + 19, runs) if runs else chip


def footer_receipt(data: CardData, room: float) -> str:
    """Version, seed, and config fingerprint."""
    rest = []
    if data.seed is not None:
        rest.append(f"seed {data.seed}")
    if data.fingerprint:
        rest.append(f"cfg {clean(data.fingerprint)[:12]}")
    head = f"tool-eval-bench {version_label(clean(data.tool_version))}"
    receipt = MID.join([head, *rest])
    if text_width(receipt, 12, font="mono") <= room:
        return receipt
    head_room = room - text_width(MID + MID.join(rest), 12, font="mono") if rest else room
    head = fit(head, max(head_room, 120.0), 12, font="mono")
    return fit(MID.join([head, *rest]), room, 12, font="mono")


def _footer(x: float, y: float, right: float, data: CardData) -> str:
    room = right - x - text_width(REPO, 12, font="mono") - 32
    receipt = footer_receipt(data, room)
    return (
        line(x, y - 22, right, y - 22, stroke=STROKE, opacity=0.08)
        + text(x, y, receipt, size=12, fill=MUTED, font="mono")
        + text(right, y, REPO, size=12, fill=TEXT_2, font="mono", anchor="end")
    )
