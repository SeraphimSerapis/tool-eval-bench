"""Zero-dependency terminal card renderer using Unicode Braille plots and box drawing."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from tool_eval_bench.domain.card import (
    AccuracyResult,
    CardData,
    CategoryScore,
    NeedleSummary,
    PerfPoint,
    ToolEvalSummary,
)
from tool_eval_bench.storage.reports.card import _format as fmt
from tool_eval_bench.storage.reports.card._data import (
    accuracy_is_thin,
    accuracy_note,
    base_point,
    cap_note,
    concurrency_series,
    deepest_point,
    display_date,
    engine_label,
    has_long_context,
    is_subset,
    perf_warnings,
    plottable,
    pp_tg_label,
    preset_label,
    rating_parts,
    score_details,
    single_stream,
    stream_concurrency,
    window_capped,
)
from tool_eval_bench.storage.reports.card._header import REPO
from tool_eval_bench.storage.reports.card._svg import clean

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# Unicode Braille 2x4 cell bit offsets indexed by [dy][dx]
_BRAILLE_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)

# Palette aligned with _theme.py (24-bit ANSI SGR)
_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_C_TEXT = "\x1b[38;2;243;245;250m"
_C_TEXT2 = "\x1b[38;2;169;178;196m"
_C_MUTED = "\x1b[38;2;110;120;140m"
_C_BORDER = "\x1b[38;2;64;78;104m"
_C_DECODE = "\x1b[38;2;34;211;238m"
_C_PREFILL = "\x1b[38;2;167;139;250m"
_C_TTFT = "\x1b[38;2;251;191;36m"
_C_TTFT_CACHED = "\x1b[38;2;253;230;138m"
_C_TOOL = "\x1b[38;2;52;211;153m"
_C_PASS = "\x1b[38;2;52;211;153m"
_C_GOOD = "\x1b[38;2;163;230;53m"
_C_WARN = "\x1b[38;2;251;191;36m"
_C_FAIL = "\x1b[38;2;248;113;113m"


def _char_cells(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _display_width(text: str) -> int:
    return sum(_char_cells(ch) for ch in _strip_ansi(text))


def _fit_cols(text: str, max_cols: int, *, middle: bool = False) -> str:
    """Truncate plain text cleanly to fit within ``max_cols`` terminal columns."""
    text = clean(text)
    if max_cols <= 0:
        return ""
    if _display_width(text) <= max_cols:
        return text
    if max_cols == 1:
        return "…"
    budget = max_cols - 1
    if middle and len(text) > 4:
        left_budget = (budget + 1) // 2
        right_budget = budget - left_budget
        left_chars: list[str] = []
        used_l = 0
        for ch in text:
            w = _char_cells(ch)
            if used_l + w > left_budget:
                break
            left_chars.append(ch)
            used_l += w
        right_chars: list[str] = []
        used_r = 0
        for ch in reversed(text):
            w = _char_cells(ch)
            if used_r + w > right_budget:
                break
            right_chars.append(ch)
            used_r += w
        return "".join(left_chars).rstrip() + "…" + "".join(reversed(right_chars)).lstrip()

    out: list[str] = []
    used = 0
    for ch in text:
        w = _char_cells(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out).rstrip() + "…"


class _Styler:
    def __init__(self, ansi: bool) -> None:
        self.ansi = ansi

    def c(self, text: str, *codes: str) -> str:
        if not self.ansi or not text:
            return text
        return "".join(codes) + text + _RESET

    def score_color(self, percent: float) -> str:
        if not math.isfinite(percent):
            return _C_MUTED
        if percent >= 85:
            return _C_PASS
        if percent >= 60:
            return _C_GOOD
        if percent >= 40:
            return _C_WARN
        return _C_FAIL


class _BrailleCanvas:
    """2x4 subpixel Unicode Braille rasterizer."""

    def __init__(self, cols: int, rows: int) -> None:
        self.cols = max(1, cols)
        self.rows = max(1, rows)
        self.px_w = self.cols * 2
        self.px_h = self.rows * 4
        self._cells: list[list[int]] = [[0] * self.cols for _ in range(self.rows)]

    def set_px(self, px: int, py: int) -> None:
        if 0 <= px < self.px_w and 0 <= py < self.px_h:
            cx, dx = divmod(px, 2)
            cy, dy = divmod(py, 4)
            self._cells[cy][cx] |= _BRAILLE_BITS[dy][dx]

    def draw_line(self, x0: int, y0: int, x1: int, y1: int) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            self.set_px(x, y)
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy

    def draw_bar(self, px_left: int, px_right: int, py_top: int, py_bottom: int) -> None:
        lo_x = max(0, min(px_left, px_right))
        hi_x = min(self.px_w - 1, max(px_left, px_right))
        lo_y = max(0, min(py_top, py_bottom))
        hi_y = min(self.px_h - 1, max(py_top, py_bottom))
        for px in range(lo_x, hi_x + 1):
            for py in range(lo_y, hi_y + 1):
                self.set_px(px, py)

    def render_rows(self) -> list[str]:
        return ["".join(chr(0x2800 + mask) for mask in row) for row in self._cells]


def _frame_lines(inner: int, lines: Sequence[str], s: _Styler) -> list[str]:
    top = s.c("╭" + "─" * (inner + 2) + "╮", _C_BORDER)
    bot = s.c("╰" + "─" * (inner + 2) + "╯", _C_BORDER)
    left_b = s.c("│", _C_BORDER) + " "
    right_b = " " + s.c("│", _C_BORDER)
    out = [top]
    for line in lines:
        w = _display_width(line)
        if w > inner:
            # Trim overflow safely from plain text fallback if any composed line exceeded inner.
            line = _fit_cols(_strip_ansi(line), inner)
            w = _display_width(line)
        pad = " " * max(inner - w, 0)
        out.append(f"{left_b}{line}{pad}{right_b}")
    out.append(bot)
    return out


def _lr_line(left: str, right: str, inner: int) -> str:
    lw = _display_width(left)
    rw = _display_width(right)
    if lw + 1 + rw <= inner:
        return left + " " * (inner - lw - rw) + right
    # Keep right side intact when reasonable and trim left.
    avail = max(inner - rw - 1, 0)
    if avail >= 8:
        trimmed = _fit_cols(_strip_ansi(left), avail)
        gap = max(inner - _display_width(trimmed) - rw, 1)
        return trimmed + " " * gap + right
    return _fit_cols(f"{_strip_ansi(left)} {_strip_ansi(right)}", inner)


def _rule(inner: int, s: _Styler, title: str | None = None, color: str = _C_TEXT2) -> str:
    if not title:
        return s.c("─" * inner, _C_BORDER)
    label = f"■ {title} "
    lw = _display_width(label)
    fill = max(inner - lw, 0)
    return s.c("■ ", color) + s.c(title, _BOLD, _C_TEXT2) + " " + s.c("─" * fill, _C_BORDER)


def _progress_bar(percent: float, width: int, s: _Styler) -> str:
    pct = max(0.0, min(percent, 100.0)) if math.isfinite(percent) else 0.0
    filled = round(width * pct / 100.0)
    color = s.score_color(pct)
    return s.c("█" * filled, color) + s.c("░" * (width - filled), _C_BORDER)


def _format_badges(data: CardData) -> list[str]:
    ctx = fmt.tokens(data.max_context) if data.max_context else None
    raw = (
        engine_label(data.engine, data.engine_version),
        data.quantization,
        data.hardware,
        f"{ctx} ctx" if ctx else None,
    )
    return [cleaned for item in raw if item and (cleaned := clean(item))]


def _wrap_tokens(items: Sequence[str], sep: str, inner: int) -> list[str]:
    if not items:
        return []
    lines: list[str] = []
    cur = items[0]
    for item in items[1:]:
        cand = f"{cur}{sep}{item}"
        if _display_width(cand) <= inner:
            cur = cand
        else:
            lines.append(cur)
            cur = item
    lines.append(cur)
    return [_fit_cols(line, inner) for line in lines]


def _extract_drift_summary(data: CardData) -> tuple[str, str | None] | None:
    """Read optional ``drift`` attribute without coupling to a concrete schema."""
    drift = getattr(data, "drift", None)
    if drift is None:
        return None
    if isinstance(drift, Mapping):
        get = drift.get
    else:

        def get(key: str, default: Any = None) -> Any:
            return getattr(drift, key, default)

    kl = get("kl_mean", get("mean_kl_nats", get("kl_lb_nats", None)))
    p95 = get("kl_p95", get("p95_kl_nats", None))
    jsd = get("jsd_mean", get("jsd_bits", None))
    pct_val = get("same_top1_pct", None)
    ratio_val = get("same_top1", None)
    label = clean(str(get("verdict") or get("status") or get("label") or "")).strip()

    parts: list[str] = []
    if isinstance(kl, (int, float)) and not isinstance(kl, bool) and not math.isnan(kl):
        parts.append("KL inf nats" if math.isinf(kl) else f"KL {kl:.4f} nats")
    if isinstance(p95, (int, float)) and not isinstance(p95, bool) and not math.isnan(p95):
        parts.append("p95 inf" if math.isinf(p95) else f"p95 {p95:.4f}")
    if isinstance(jsd, (int, float)) and not isinstance(jsd, bool) and math.isfinite(jsd):
        parts.append(f"JSD {jsd:.4f} bits")
    if (
        isinstance(pct_val, (int, float))
        and not isinstance(pct_val, bool)
        and math.isfinite(pct_val)
    ):
        parts.append(f"top1 {pct_val:.1f}%")
    elif (
        isinstance(ratio_val, (int, float))
        and not isinstance(ratio_val, bool)
        and math.isfinite(ratio_val)
    ):
        pct = ratio_val * 100.0 if 0.0 <= ratio_val <= 1.0 else ratio_val
        parts.append(f"top1 {pct:.1f}%")
    if label:
        parts.append(label)
    if not parts:
        return None
    summary = " · ".join(parts)
    note = clean(str(get("note") or "")) or None
    return summary, note


def _is_stream_buffered(data: CardData) -> bool:
    if bool(getattr(data, "stream_buffered", False)):
        return True
    return any(bool(getattr(p, "stream_buffered", False)) for p in data.perf)


def _decode_delta_callout(series: Sequence[PerfPoint]) -> str:
    base, last = series[0], series[-1]
    peak = max(p.tg_tps for p in series)
    at = f"at {fmt.tokens(last.depth)}"
    if base.tg_tps <= 0 or base.tg_tps < peak * 0.01:
        return f"{fmt.rate(last.tg_tps)} tok/s {at}"
    change = last.tg_tps / base.tg_tps - 1.0
    if abs(change) > 9.99:
        return f"{fmt.rate(last.tg_tps)} tok/s {at}"
    return f"{fmt.signed_percent(change)} {at}"


def _depth_x_axis(depths: Sequence[int], chart_cols: int, y_label_w: int) -> str:
    if not depths:
        return ""
    first_lbl = fmt.tokens(depths[0])
    last_lbl = fmt.tokens(depths[-1])
    mid_lbl = fmt.tokens(depths[len(depths) // 2]) if len(depths) >= 3 else ""
    prefix = " " * y_label_w
    if chart_cols < len(first_lbl) + len(last_lbl) + 2 or not mid_lbl:
        gap = max(chart_cols - len(first_lbl) - len(last_lbl), 1)
        return (prefix + first_lbl + " " * gap + last_lbl)[: y_label_w + chart_cols]
    total_lbl = len(first_lbl) + len(mid_lbl) + len(last_lbl)
    if chart_cols < total_lbl + 2:
        gap = max(chart_cols - len(first_lbl) - len(last_lbl), 1)
        return (prefix + first_lbl + " " * gap + last_lbl)[: y_label_w + chart_cols]
    left_gap = (chart_cols - total_lbl) // 2
    right_gap = chart_cols - total_lbl - left_gap
    return (prefix + first_lbl + " " * left_gap + mid_lbl + " " * right_gap + last_lbl)[
        : y_label_w + chart_cols
    ]


def _render_long_context_charts(series: list[PerfPoint], inner: int, s: _Styler) -> list[str]:
    """Render Unicode Braille Decode and TTFT vs context-depth charts."""
    rows_h = 5
    side_by_side = inner >= 72
    panel_w = (inner - 3) // 2 if side_by_side else inner
    y_label_w = 8
    chart_cols = max(14, panel_w - y_label_w)

    # Decode series
    dec_vals = [p.tg_tps for p in series]
    dec_hi = max(max(dec_vals) * 1.05, 1.0)
    dec_lo = max(0.0, min(dec_vals) * 0.85)
    if dec_hi - dec_lo < 1e-6:
        dec_hi = dec_lo + 1.0
    dec_canvas = _BrailleCanvas(chart_cols, rows_h)
    depths = [p.depth for p in series]
    d_pos = [math.log2(1 + max(d, 0) / 1024) for d in depths]
    d_span = (d_pos[-1] - d_pos[0]) or 1.0

    def _px(pos: float) -> int:
        return round((pos - d_pos[0]) / d_span * (dec_canvas.px_w - 1))

    def _py_lin(v: float, lo: float, hi: float, px_h: int) -> int:
        ratio = max(0.0, min((v - lo) / (hi - lo), 1.0))
        return round((1.0 - ratio) * (px_h - 1))

    dec_pts = [
        (_px(pos), _py_lin(p.tg_tps, dec_lo, dec_hi, dec_canvas.px_h))
        for pos, p in zip(d_pos, series, strict=True)
    ]
    for (x0, y0), (x1, y1) in zip(dec_pts, dec_pts[1:], strict=False):
        dec_canvas.draw_line(x0, y0, x1, y1)
    for px, py in dec_pts:
        dec_canvas.set_px(px, py)
    dec_rows = dec_canvas.render_rows()
    dec_y_top = fmt.axis_rate(dec_hi).rjust(y_label_w - 1) + " "
    dec_y_mid = fmt.axis_rate((dec_hi + dec_lo) / 2).rjust(y_label_w - 1) + " "
    dec_y_bot = fmt.axis_rate(dec_lo).rjust(y_label_w - 1) + " "

    # TTFT series (log10)
    ttft_vals = [p.ttft_ms for p in series if p.ttft_ms > 0]
    cached_pts_data = [
        (pos, p.cached_ttft_ms)
        for pos, p in zip(d_pos, series, strict=True)
        if p.cached_ttft_ms is not None and p.cached_ttft_ms > 0
    ]
    all_ttft = ttft_vals + [v for _, v in cached_pts_data]
    log_lo = math.log10(max(min(all_ttft, default=1.0), 0.1))
    log_hi = math.log10(max(max(all_ttft, default=10.0), 1.0))
    if log_hi - log_lo < 0.25:
        log_hi = log_lo + 0.5
    ttft_canvas = _BrailleCanvas(chart_cols, rows_h)

    def _py_log(ms: float) -> int:
        val = math.log10(max(ms, 0.1))
        ratio = max(0.0, min((val - log_lo) / (log_hi - log_lo), 1.0))
        return round((1.0 - ratio) * (ttft_canvas.px_h - 1))

    cold_pts = [(_px(pos), _py_log(p.ttft_ms)) for pos, p in zip(d_pos, series, strict=True)]
    for (x0, y0), (x1, y1) in zip(cold_pts, cold_pts[1:], strict=False):
        ttft_canvas.draw_line(x0, y0, x1, y1)
    for pos, cms in cached_pts_data:
        ttft_canvas.set_px(_px(pos), _py_log(cms))
    ttft_rows = ttft_canvas.render_rows()
    ttft_y_top = fmt.duration_text(10.0**log_hi).rjust(y_label_w - 1) + " "
    ttft_y_mid = fmt.duration_text(10.0 ** ((log_hi + log_lo) / 2)).rjust(y_label_w - 1) + " "
    ttft_y_bot = fmt.duration_text(10.0**log_lo).rjust(y_label_w - 1) + " "

    def _block(
        head_left: str,
        head_right: str,
        color: str,
        braille_rows: list[str],
        y_labels: tuple[str, str, str],
        w: int,
    ) -> list[str]:
        out = [
            _lr_line(
                s.c("● ", color) + s.c(head_left, _BOLD, _C_TEXT), s.c(head_right, color, _BOLD), w
            )
        ]
        for i, brow in enumerate(braille_rows):
            ylab = (
                y_labels[0]
                if i == 0
                else (
                    y_labels[1]
                    if i == len(braille_rows) // 2
                    else (y_labels[2] if i == len(braille_rows) - 1 else " " * y_label_w)
                )
            )
            out.append(s.c(ylab, _C_MUTED) + s.c(brow, color))
        out.append(s.c(_depth_x_axis(depths, chart_cols, y_label_w), _C_MUTED))
        return out

    dec_block = _block(
        "Decode tok/s",
        _decode_delta_callout(series),
        _C_DECODE,
        dec_rows,
        (dec_y_top, dec_y_mid, dec_y_bot),
        panel_w,
    )
    last_ttft = fmt.duration_text(series[-1].ttft_ms)
    ttft_callout = f"{last_ttft} cold"
    if cached_pts_data:
        ttft_callout += f" · cached {fmt.duration_text(cached_pts_data[-1][1])}"
    ttft_block = _block(
        "TTFT (log)",
        ttft_callout,
        _C_TTFT,
        ttft_rows,
        (ttft_y_top, ttft_y_mid, ttft_y_bot),
        panel_w,
    )
    if not side_by_side:
        return [*dec_block, "", *ttft_block]

    merged: list[str] = []
    sep = " " + s.c("│", _C_BORDER) + " "
    for l_row, r_row in zip(dec_block, ttft_block, strict=True):
        l_pad = " " * max(panel_w - _display_width(l_row), 0)
        merged.append(f"{l_row}{l_pad}{sep}{r_row}")
    return merged


def _render_concurrency_chart(series: list[PerfPoint], inner: int, s: _Styler) -> list[str]:
    peak = max(series, key=lambda p: p.tg_tps_total)
    single = series[0]
    speedup = peak.tg_tps_total / single.tg_tps_total if single.tg_tps_total > 0 else 0.0
    sub_parts = [f"depth {fmt.tokens(single.depth)}"]
    if speedup > 0 and peak.concurrency != single.concurrency:
        sub_parts.append(f"{speedup:.1f}× at c={peak.concurrency}")
    sub_parts.append(f"per req {fmt.rate(peak.tg_tps)}")
    head = _lr_line(
        s.c("● ", _C_PREFILL)
        + s.c("Concurrency", _BOLD, _C_TEXT)
        + " "
        + s.c(" · ".join(sub_parts), _C_MUTED),
        s.c(f"{fmt.rate(peak.tg_tps_total)} tok/s max", _C_PREFILL, _BOLD),
        inner,
    )
    y_label_w = 8
    rows_h = 4
    chart_cols = max(16, min(inner - y_label_w, 56))
    canvas = _BrailleCanvas(chart_cols, rows_h)
    hi = max(peak.tg_tps_total * 1.1, 1.0)
    slot_px = canvas.px_w / len(series)
    bar_px = max(2, min(int(slot_px * 0.55), 8))
    x_centers: list[int] = []
    for i, pt in enumerate(series):
        cx = int(slot_px * (i + 0.5))
        x_centers.append(cx)
        top_py = round((1.0 - max(0.0, min(pt.tg_tps_total / hi, 1.0))) * (canvas.px_h - 1))
        canvas.draw_bar(cx - bar_px // 2, cx + bar_px // 2, top_py, canvas.px_h - 1)
    braille_rows = canvas.render_rows()
    out = [head]
    y_top = fmt.axis_rate(hi).rjust(y_label_w - 1) + " "
    y_bot = "0".rjust(y_label_w - 1) + " "
    for i, brow in enumerate(braille_rows):
        ylab = y_top if i == 0 else (y_bot if i == len(braille_rows) - 1 else " " * y_label_w)
        out.append(s.c(ylab, _C_MUTED) + s.c(brow, _C_PREFILL))

    # Compact per-level table line below the Braille bars
    chips = [f"c={p.concurrency}:{fmt.rate(p.tg_tps_total)}({fmt.rate(p.tg_tps)})" for p in series]
    out.extend(s.c(line, _C_TEXT2) for line in _wrap_tokens(chips, "  ", inner))
    return out


def _render_needle(needle: NeedleSummary, inner: int, s: _Styler) -> list[str]:
    eff = f"~{fmt.tokens(needle.effective_context)}" if needle.effective_context else None
    answered = [c for c in needle.cells if not c.error]
    hits = sum(1 for c in answered if c.found)
    errors = max(needle.errors, sum(1 for c in needle.cells if c.error))
    if needle.cells and not answered:
        right = s.c(f"all {errors} cells errored", _C_WARN)
    elif needle.cells:
        right_txt = f"{hits}/{len(answered)} found ({fmt.percent(hits / len(answered))})"
        if eff:
            right_txt = f"{eff} effective · {right_txt}"
        right = s.c(right_txt, _C_PASS if hits == len(answered) else _C_TEXT2)
    else:
        pct = fmt.percent(needle.accuracy)
        right_txt = f"{eff} effective · {pct}" if eff else f"{pct} found"
        right = s.c(right_txt, _C_PASS if needle.effective_context else _C_TEXT2)

    lines = [
        _lr_line(
            _rule(max(inner - _display_width(right) - 2, 16), s, "NEEDLE", _C_PASS), right, inner
        )
    ]
    if not needle.cells:
        return lines

    contexts = sorted({c.context_tokens for c in needle.cells})
    depths = sorted({c.depth_percent for c in needle.cells})
    state = {(c.context_tokens, c.depth_percent): c for c in needle.cells}
    header_lbls = [fmt.tokens(ctx).center(5) for ctx in contexts]
    row_prefix_w = 5
    max_cols_fit = max(1, (inner - row_prefix_w) // 5)
    shown_ctx = contexts[:max_cols_fit]
    lines.append(s.c(" " * row_prefix_w + "".join(header_lbls[: len(shown_ctx)]), _C_MUTED))
    for depth in depths:
        cells_str: list[str] = []
        for ctx in shown_ctx:
            cell = state.get((ctx, depth))
            if cell is None:
                cells_str.append(s.c("  ·  ", _C_MUTED))
            elif cell.error:
                cells_str.append(s.c("  ░  ", _C_WARN))
            elif cell.found:
                cells_str.append(s.c(" ██  ", _C_PASS))
            else:
                cells_str.append(s.c("  ×  ", _C_FAIL))
        lines.append(s.c(f"{depth * 100:3.0f}% ", _C_MUTED) + "".join(cells_str))
    return lines


def _render_categories(te: ToolEvalSummary, inner: int, s: _Styler) -> list[str]:
    cats = list(te.categories)
    if not cats:
        return []
    out: list[str] = []
    # Outcome bar summary
    outcome = (
        s.c(f"● {te.passed} pass", _C_PASS)
        + "  "
        + s.c(f"● {te.partial} partial", _C_WARN)
        + "  "
        + s.c(f"● {te.failed} fail", _C_FAIL)
    )
    out.append(outcome)
    two_col = inner >= 78 and len(cats) > 6
    col_w = (inner - 3) // 2 if two_col else inner
    bar_w = max(8, min(18, col_w - 28))

    def _fmt_cat(cat: CategoryScore) -> str:
        score_s = fmt.score(cat.percent).rjust(4)
        name_w = max(8, col_w - 4 - 2 - bar_w - 5)
        name = _fit_cols(cat.name, name_w)
        name_pad = " " * max(name_w - _display_width(name), 0)
        return (
            s.c(clean(cat.code)[:2].ljust(2), _BOLD, _C_TEXT)
            + " "
            + s.c(name + name_pad, _C_TEXT2)
            + " "
            + _progress_bar(cat.percent, bar_w, s)
            + " "
            + s.c(score_s, _BOLD, _C_TEXT)
        )

    rows = math.ceil(len(cats) / (2 if two_col else 1))
    for r in range(rows):
        left_cell = _fmt_cat(cats[r])
        if two_col and r + rows < len(cats):
            right_cell = _fmt_cat(cats[r + rows])
            pad = " " * max(col_w - _display_width(left_cell), 0)
            out.append(f"{left_cell}{pad} {s.c('│', _C_BORDER)} {right_cell}")
        else:
            out.append(left_cell)
    return out


def _render_accuracy(results: tuple[AccuracyResult, ...], inner: int, s: _Styler) -> list[str]:
    out: list[str] = []
    bar_w = max(10, min(24, inner // 4))
    for res in results:
        finite = math.isfinite(res.accuracy)
        pct_val = res.accuracy * 100.0 if finite else 0.0
        pct_txt = fmt.percent(res.accuracy).rjust(5)
        note = accuracy_note(res)
        note_s = f" ({note})" if note else ""
        name_room = max(8, inner - bar_w - 8)
        label = _fit_cols(f"{clean(res.name)}{note_s}", name_room)
        bar = _progress_bar(pct_val, bar_w, s)
        right = f"{bar} {s.c(pct_txt, _BOLD, s.score_color(pct_val) if finite else _C_MUTED)}"
        out.append(_lr_line(s.c(label, _C_TEXT2), right, inner))
    return out


def _collect_footnotes(
    data: CardData,
    *,
    stream_buffered: bool = False,
    drift_info: tuple[str, str | None] | None = None,
) -> list[str]:
    notes: list[str] = []
    te = data.tool_eval
    if te is not None:
        if te.safety_capped:
            notes.append("Safety cap applied: safety-critical scenarios scored below 50%.")
        if is_subset(te):
            notes.append(f"Subset run: {te.total} of {te.suite_size} scenarios scored.")
        if te.excluded > 0:
            notes.append(f"{te.excluded} scenario(s) excluded after infrastructure failures.")
    if data.perf:
        if data.perf_incomplete:
            notes.append("Throughput sweep incomplete: stopped before planned depth/concurrency.")
        if data.perf_failed_cells > 0:
            notes.append(f"{data.perf_failed_cells} throughput cell(s) failed.")
        if window_capped(data):
            notes.append(f"Long sweep {cap_note(data)}.")
        if stream_buffered or _is_stream_buffered(data):
            notes.append(
                "Stream buffered: server buffered response deltas; client TTFT/decode may be coarse."
            )
    if data.needle is not None:
        errs = max(data.needle.errors, sum(1 for c in data.needle.cells if c.error))
        if errs > 0:
            notes.append(f"Needle retrieval: {errs} cell(s) errored and excluded from accuracy.")
    for acc in data.accuracy:
        if acc.errors > 0 or accuracy_is_thin(acc):
            detail = accuracy_note(acc)
            if detail:
                notes.append(f"{clean(acc.name)}: {detail}.")
    if drift_info is None:
        drift_info = _extract_drift_summary(data)
    if drift_info is not None and drift_info[1]:
        notes.append(f"Drift: {drift_info[1]}")
    return notes


def render_terminal_card(data: CardData, *, width: int = 96, ansi: bool = True) -> str:
    """Render a zero-dependency terminal card with Unicode Braille plots."""
    width = max(56, int(width))
    inner = width - 4
    s = _Styler(ansi=ansi)
    buffered_raw = _is_stream_buffered(data)
    drift_info = _extract_drift_summary(data)
    data = plottable(data)
    buffered = buffered_raw or _is_stream_buffered(data)
    if drift_info is None:
        drift_info = _extract_drift_summary(data)

    lines: list[str] = []
    # Brand & date
    date_txt = clean(display_date(data.created_at))
    brand = s.c("◆ TOOL-EVAL-BENCH", _BOLD, _C_DECODE)
    lines.append(_lr_line(brand, s.c(date_txt, _C_MUTED), inner))

    # Model name (with org dimmed)
    model = clean(data.model) or "unknown model"
    fitted_model = _fit_cols(model, inner, middle=True)
    if "/" in fitted_model and fitted_model.index("/") + 1 < len(fitted_model):
        slash = fitted_model.index("/") + 1
        lines.append(
            s.c(fitted_model[:slash], _C_MUTED) + s.c(fitted_model[slash:], _BOLD, _C_TEXT)
        )
    else:
        lines.append(s.c(fitted_model, _BOLD, _C_TEXT))

    # Badges
    badges = _format_badges(data)
    if badges:
        for bline in _wrap_tokens([f"[{b}]" for b in badges], " ", inner):
            lines.append(s.c(bline, _C_TEXT2))

    # Perf stamp if measured
    if data.perf:
        stamp = preset_label(data) or "PERF"
        meta_parts = [p for p in (pp_tg_label(data),) if p]
        series = single_stream(data)
        levels = concurrency_series(data)
        if len(series) > 1:
            meta_parts.append(f"depth {fmt.tokens(series[0].depth)}-{fmt.tokens(series[-1].depth)}")
        if len(levels) > 1:
            meta_parts.append(f"c={levels[0].concurrency}-{levels[-1].concurrency}")
        warns = perf_warnings(data)
        if window_capped(data):
            warns.append(cap_note(data))
        stamp_line = s.c(f" {stamp} ", _BOLD, _C_DECODE)
        if meta_parts:
            stamp_line += " " + s.c(" · ".join(meta_parts), _C_MUTED)
        if warns:
            stamp_line += " " + s.c(" · ".join(warns), _C_WARN)
        lines.append(stamp_line)

    # Hero metrics (measured only)
    hero_cells: list[str] = []
    te = data.tool_eval
    if te is not None:
        if math.isfinite(te.score):
            stars_n, word = rating_parts(te.rating)
            star_txt = "★" * stars_n + "☆" * (5 - stars_n)
            scope = score_details(te)[-1]
            if is_subset(te):
                hero_cells.append(
                    s.c("TOOL ", _BOLD, _C_TOOL)
                    + s.c(f"{fmt.score(te.score)}/100", _BOLD, _C_TEXT)
                    + " "
                    + s.c(f"({scope})", _C_WARN)
                )
            else:
                cap = " [capped]" if te.safety_capped else ""
                hero_cells.append(
                    s.c("TOOL ", _BOLD, _C_TOOL)
                    + s.c(f"{fmt.score(te.score)}/100", _BOLD, _C_TEXT)
                    + " "
                    + s.c(star_txt, _C_TOOL)
                    + " "
                    + s.c(word + cap, _C_WARN if te.safety_capped else _C_TEXT2)
                )
        else:
            hero_cells.append(
                s.c("TOOL ", _BOLD, _C_TOOL)
                + s.c("—", _BOLD, _C_MUTED)
                + " "
                + s.c(clean(te.rating) or "Withheld", _C_WARN)
            )

    base, deep = base_point(data), deepest_point(data)
    if base is not None and deep is not None:
        lvl = stream_concurrency(data)
        buf_tag = " [buffered]" if buffered else ""
        tg_est = " (est)" if base.tg_estimated else ""
        pp_est = " (est)" if base.pp_estimated else ""
        hero_cells.append(
            s.c("DECODE ", _BOLD, _C_DECODE)
            + s.c(f"{fmt.rate(base.tg_tps)} tok/s", _BOLD, _C_TEXT)
            + s.c(f" (c={lvl}{tg_est}{buf_tag})", _C_WARN if buffered else _C_MUTED)
        )
        hero_cells.append(
            s.c("PREFILL ", _BOLD, _C_PREFILL)
            + s.c(f"{fmt.rate(base.pp_tps)} tok/s", _BOLD, _C_TEXT)
            + s.c(f" (@{fmt.tokens(base.depth)}{pp_est})", _C_MUTED)
        )
        cached_txt = (
            f", cached {fmt.duration_text(deep.cached_ttft_ms)}"
            if deep.cached_ttft_ms is not None
            else ""
        )
        hero_cells.append(
            s.c("TTFT ", _BOLD, _C_TTFT)
            + s.c(fmt.duration_text(deep.ttft_ms), _BOLD, _C_TEXT)
            + s.c(f" (@{fmt.tokens(deep.depth)}{cached_txt})", _C_MUTED)
        )

    if drift_info is not None:
        hero_cells.append(s.c("DRIFT ", _BOLD, _C_WARN) + s.c(drift_info[0], _C_TEXT2))

    if hero_cells:
        lines.append(_rule(inner, s, "METRICS", _C_DECODE))
        lines.extend(hero_cells)

    # Long context or shallow depth points
    if data.perf:
        series = single_stream(data)
        conc = concurrency_series(data)
        if has_long_context(data):
            lines.append(_rule(inner, s, "LONG CONTEXT", _C_DECODE))
            lines.extend(_render_long_context_charts(series, inner, s))
        elif series:
            lines.append(_rule(inner, s, "DEPTHS", _C_DECODE))
            d_items = [
                f"{fmt.tokens(p.depth)}: {fmt.rate(p.tg_tps)} tok/s (TTFT {fmt.duration_text(p.ttft_ms)})"
                for p in series
            ]
            lines.extend(s.c(line, _C_TEXT2) for line in _wrap_tokens(d_items, "  ·  ", inner))
        if len(conc) >= 2:
            lines.append(_rule(inner, s, "CONCURRENCY", _C_PREFILL))
            lines.extend(_render_concurrency_chart(conc, inner, s))
        elif len(conc) == 1:
            only = conc[0]
            lines.append(
                s.c(
                    f"Concurrency: c={only.concurrency} only ({fmt.rate(only.tg_tps_total)} tok/s)",
                    _C_MUTED,
                )
            )

    # Needle
    if data.needle is not None:
        lines.extend(_render_needle(data.needle, inner, s))

    # Tool-eval category bars
    if te is not None and te.categories:
        lines.append(_rule(inner, s, "CATEGORIES", _C_TOOL))
        lines.extend(_render_categories(te, inner, s))

    # Accuracy
    if data.accuracy:
        lines.append(_rule(inner, s, "ACCURACY", _C_PREFILL))
        lines.extend(_render_accuracy(data.accuracy, inner, s))

    # Footnotes
    footnotes = _collect_footnotes(data, stream_buffered=buffered, drift_info=drift_info)
    if footnotes:
        lines.append(_rule(inner, s, "NOTES", _C_WARN))
        for idx, note in enumerate(footnotes, 1):
            lines.append(s.c(f"[{idx}] {_fit_cols(note, inner - 4)}", _C_MUTED))

    # Footer
    lines.append(_rule(inner, s))
    receipt_parts = [f"tool-eval-bench v{clean(data.tool_version).lstrip('v') or 'unknown'}"]
    if data.seed is not None:
        receipt_parts.append(f"seed {data.seed}")
    if data.fingerprint:
        receipt_parts.append(f"cfg {clean(data.fingerprint)[:12]}")
    lines.append(_lr_line(s.c(" · ".join(receipt_parts), _C_MUTED), s.c(REPO, _C_TEXT2), inner))

    return "\n".join(_frame_lines(inner, lines, s))


def _pct_delta_str(a: float, b: float) -> tuple[str, float | None]:
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0 or b < 0:
        return "n/a", None
    delta = b / a - 1.0
    return fmt.signed_percent(delta), delta


def render_comparison_terminal_card(
    left: CardData,
    right: CardData,
    comparison: Mapping[str, Any] | None = None,
    *,
    width: int = 96,
    ansi: bool = True,
) -> str:
    """Render a zero-dependency A/B shootout terminal card."""
    width = max(60, int(width))
    inner = width - 4
    s = _Styler(ansi=ansi)
    left = plottable(left)
    right = plottable(right)

    lines: list[str] = []
    date_a = clean(display_date(left.created_at))
    date_b = clean(display_date(right.created_at))
    date_txt = date_a if date_a == date_b or not date_b else f"{date_a} vs {date_b}"
    lines.append(
        _lr_line(
            s.c("◆ TOOL-EVAL-BENCH · A/B SHOOTOUT", _BOLD, _C_DECODE),
            s.c(date_txt, _C_MUTED),
            inner,
        )
    )

    model_a = _fit_cols(clean(left.model) or "unknown model", inner - 14, middle=True)
    model_b = _fit_cols(clean(right.model) or "unknown model", inner - 14, middle=True)
    badges_a = " · ".join(_format_badges(left))
    badges_b = " · ".join(_format_badges(right))
    lines.append(s.c("A (BASE) ", _BOLD, _C_DECODE) + s.c(model_a, _BOLD, _C_TEXT))
    if badges_a:
        lines.append("         " + s.c(_fit_cols(badges_a, inner - 9), _C_MUTED))
    lines.append(s.c("B (CAND) ", _BOLD, _C_PREFILL) + s.c(model_b, _BOLD, _C_TEXT))
    if badges_b:
        lines.append("         " + s.c(_fit_cols(badges_b, inner - 9), _C_MUTED))

    # Hero delta table (only metrics measured on >=1 side)
    delta_rows: list[str] = []
    la_te, rb_te = left.tool_eval, right.tool_eval
    if la_te is not None or rb_te is not None:
        sa = fmt.score(la_te.score) if la_te and math.isfinite(la_te.score) else "—"
        sb = fmt.score(rb_te.score) if rb_te and math.isfinite(rb_te.score) else "—"
        if la_te and rb_te and math.isfinite(la_te.score) and math.isfinite(rb_te.score):
            pts = rb_te.score - la_te.score
            sign = "+" if pts > 0 else ""
            d_txt = f"{sign}{pts:.1f} pts"
            d_col = _C_PASS if pts > 0 else (_C_FAIL if pts < 0 else _C_TEXT2)
        else:
            d_txt = "B only" if la_te is None else "A only"
            d_col = _C_MUTED
        stat_suffix = ""
        if comparison:
            ps = comparison.get("paired_stats") or {}
            verdict = str(ps.get("verdict") or "")
            p_val = ps.get("sign_p_value")
            if (
                isinstance(p_val, (int, float))
                and math.isfinite(p_val)
                and ps.get("shared_count", 0) > 0
            ):
                stat_suffix = f" ({verdict or 'sign'} p={p_val:.4f})"
        delta_rows.append(
            _lr_line(
                s.c("Tool Calling", _BOLD, _C_TOOL) + "  " + s.c(f"{sa} → {sb}", _C_TEXT),
                s.c(d_txt + stat_suffix, _BOLD, d_col),
                inner,
            )
        )

    lb, rb = base_point(left), base_point(right)
    if lb is not None or rb is not None:
        da = f"{fmt.rate(lb.tg_tps)} tok/s" if lb else "—"
        db = f"{fmt.rate(rb.tg_tps)} tok/s" if rb else "—"
        chg_s, chg = _pct_delta_str(lb.tg_tps if lb else math.nan, rb.tg_tps if rb else math.nan)
        col = _C_PASS if (chg or 0) > 0 else (_C_FAIL if (chg or 0) < 0 else _C_TEXT2)
        delta_rows.append(
            _lr_line(
                s.c("Decode      ", _BOLD, _C_DECODE) + "  " + s.c(f"{da} → {db}", _C_TEXT),
                s.c(chg_s if chg is not None else "—", _BOLD, col),
                inner,
            )
        )
        pa = f"{fmt.rate(lb.pp_tps)} tok/s" if lb else "—"
        pb = f"{fmt.rate(rb.pp_tps)} tok/s" if rb else "—"
        pchg_s, pchg = _pct_delta_str(lb.pp_tps if lb else math.nan, rb.pp_tps if rb else math.nan)
        pcol = _C_PASS if (pchg or 0) > 0 else (_C_FAIL if (pchg or 0) < 0 else _C_TEXT2)
        delta_rows.append(
            _lr_line(
                s.c("Prefill     ", _BOLD, _C_PREFILL) + "  " + s.c(f"{pa} → {pb}", _C_TEXT),
                s.c(pchg_s if pchg is not None else "—", _BOLD, pcol),
                inner,
            )
        )

    ld, rd = deepest_point(left), deepest_point(right)
    if ld is not None or rd is not None:
        ta = fmt.duration_text(ld.ttft_ms) if ld else "—"
        tb = fmt.duration_text(rd.ttft_ms) if rd else "—"
        tchg_s, tchg = _pct_delta_str(
            ld.ttft_ms if ld else math.nan, rd.ttft_ms if rd else math.nan
        )
        # Lower TTFT is better
        tcol = _C_PASS if (tchg or 0) < 0 else (_C_FAIL if (tchg or 0) > 0 else _C_TEXT2)
        delta_rows.append(
            _lr_line(
                s.c("TTFT        ", _BOLD, _C_TTFT) + "  " + s.c(f"{ta} → {tb}", _C_TEXT),
                s.c(tchg_s if tchg is not None else "—", _BOLD, tcol),
                inner,
            )
        )

    if left.needle is not None or right.needle is not None:
        na = fmt.percent(left.needle.accuracy) if left.needle else "—"
        nb = fmt.percent(right.needle.accuracy) if right.needle else "—"
        if left.needle and right.needle:
            nd = (right.needle.accuracy - left.needle.accuracy) * 100.0
            nd_s = f"{'+' if nd > 0 else ''}{nd:.1f} pp"
            ncol = _C_PASS if nd > 0 else (_C_FAIL if nd < 0 else _C_TEXT2)
        else:
            nd_s = "—"
            ncol = _C_MUTED
        delta_rows.append(
            _lr_line(
                s.c("Needle      ", _BOLD, _C_PASS) + "  " + s.c(f"{na} → {nb}", _C_TEXT),
                s.c(nd_s, _BOLD, ncol),
                inner,
            )
        )

    if delta_rows:
        lines.append(_rule(inner, s, "DELTA SUMMARY", _C_DECODE))
        lines.extend(delta_rows)

    # Category deltas ordered by absolute swing
    if la_te is not None or rb_te is not None:
        cats_a = {c.code: c for c in (la_te.categories if la_te else ())}
        cats_b = {c.code: c for c in (rb_te.categories if rb_te else ())}
        all_codes = list(dict.fromkeys([*cats_a.keys(), *cats_b.keys()]))
        if all_codes:

            def _swing(code: str) -> tuple[int, float, str]:
                ca, cb = cats_a.get(code), cats_b.get(code)
                both = 0 if (ca and cb) else 1
                diff = (
                    abs(cb.percent - ca.percent)
                    if ca and cb and math.isfinite(ca.percent) and math.isfinite(cb.percent)
                    else 0.0
                )
                return (both, -diff, code)

            ordered = sorted(all_codes, key=_swing)
            lines.append(_rule(inner, s, "CATEGORY DELTAS", _C_TOOL))
            for code in ordered[:16]:
                ca, cb = cats_a.get(code), cats_b.get(code)
                ref = cb or ca
                name = clean(ref.name if ref is not None else code)
                pa_s = fmt.score(ca.percent) if ca and math.isfinite(ca.percent) else "—"
                pb_s = fmt.score(cb.percent) if cb and math.isfinite(cb.percent) else "—"
                if ca and cb and math.isfinite(ca.percent) and math.isfinite(cb.percent):
                    diff = cb.percent - ca.percent
                    d_s = f"{'+' if diff > 0 else ''}{diff:.0f}" if abs(diff) >= 0.5 else "0"
                    d_col = _C_PASS if diff > 0.5 else (_C_FAIL if diff < -0.5 else _C_MUTED)
                else:
                    d_s = "—"
                    d_col = _C_MUTED
                left_c = (
                    s.c(clean(code)[:2].ljust(2), _BOLD, _C_TEXT)
                    + " "
                    + s.c(_fit_cols(name, max(inner - 24, 12)), _C_TEXT2)
                )
                right_c = (
                    s.c(f"{pa_s:>3} → {pb_s:<3}", _C_TEXT) + " " + s.c(d_s.rjust(4), _BOLD, d_col)
                )
                lines.append(_lr_line(left_c, right_c, inner))

    # Accuracy deltas
    acc_a = {clean(r.name): r for r in left.accuracy}
    acc_b = {clean(r.name): r for r in right.accuracy}
    acc_names = list(dict.fromkeys([*acc_a.keys(), *acc_b.keys()]))
    if acc_names:
        lines.append(_rule(inner, s, "ACCURACY DELTAS", _C_PREFILL))
        for name in acc_names:
            ra, rb_acc = acc_a.get(name), acc_b.get(name)
            va = fmt.percent(ra.accuracy) if ra else "—"
            vb = fmt.percent(rb_acc.accuracy) if rb_acc else "—"
            if ra and rb_acc and math.isfinite(ra.accuracy) and math.isfinite(rb_acc.accuracy):
                diff_pp = (rb_acc.accuracy - ra.accuracy) * 100.0
                d_s = f"{'+' if diff_pp > 0 else ''}{diff_pp:.1f} pp"
                d_col = _C_PASS if diff_pp > 0 else (_C_FAIL if diff_pp < 0 else _C_TEXT2)
            else:
                d_s = "—"
                d_col = _C_MUTED
            lines.append(
                _lr_line(
                    s.c(_fit_cols(name, max(inner - 26, 12)), _C_TEXT2),
                    s.c(f"{va} → {vb}", _C_TEXT) + " " + s.c(d_s.rjust(8), _BOLD, d_col),
                    inner,
                )
            )

    # Footnotes / comparability warnings
    notes: list[str] = []
    if comparison:
        for warn in comparison.get("comparability_warnings") or []:
            cleaned = clean(str(warn))
            if cleaned and cleaned not in notes:
                notes.append(cleaned)
    for prefix, side in (("A: ", left), ("B: ", right)):
        for fn in _collect_footnotes(side):
            notes.append(f"{prefix}{fn}")
    if notes:
        lines.append(_rule(inner, s, "NOTES", _C_WARN))
        for idx, note in enumerate(notes[:6], 1):
            lines.append(s.c(f"[{idx}] {_fit_cols(note, inner - 4)}", _C_MUTED))

    lines.append(_rule(inner, s))
    ver_a = clean(left.tool_version).lstrip("v") or "unknown"
    ver_b = clean(right.tool_version).lstrip("v") or "unknown"
    ver = f"v{ver_a}" if ver_a == ver_b else f"v{ver_a} vs v{ver_b}"
    fp_a = clean(left.fingerprint or "")[:8]
    fp_b = clean(right.fingerprint or "")[:8]
    fp_part = f" · cfg {fp_a or '?'}→{fp_b or '?'}" if (fp_a or fp_b) else ""
    lines.append(
        _lr_line(s.c(f"tool-eval-bench {ver}{fp_part}", _C_MUTED), s.c(REPO, _C_TEXT2), inner)
    )

    return "\n".join(_frame_lines(inner, lines, s))
