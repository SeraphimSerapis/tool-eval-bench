"""Shared pure-Rich rendering helpers for speculative decoding dashboards."""

from __future__ import annotations

import math

from rich.table import Table
from rich.text import Text

from tool_eval_bench.domain.spec_decode import suggested_draft_window, window_utilization
from tool_eval_bench.runner.spec_live import SpecLiveDelta

_HISTORY_LEN = 60
_POLL_INTERVAL = 1.0
_ROLLING_WINDOW_S = 30.0
_SPARK_CHARS = " ▁▂▃▄▅▆▇█"
_AR_COLORS = (
    (0.8, "bright_green"),
    (0.65, "green_yellow"),
    (0.5, "yellow"),
    (0.35, "dark_orange"),
    (0.2, "red"),
)
_ACTIVITY_FRAMES = ["◆", "◇", "◈", "◇"]
_METHOD_LABELS = {
    "dflash": ("Draft Flash", "bold bright_cyan"),
    "dspark": ("DSpark", "bold bright_cyan"),
    "mtp": ("Multi-Token Prediction", "bold bright_yellow"),
    "eagle": ("EAGLE", "bold bright_green"),
    "eagle3": ("EAGLE-3", "bold bright_green"),
    "extract_hidden_states": ("Extract Hidden States", "bold bright_green"),
    "mlp_speculator": ("MLP Speculator", "bold bright_cyan"),
    "ngram": ("N-Gram", "bold bright_magenta"),
    "ngram_gpu": ("N-Gram (GPU)", "bold bright_magenta"),
    "medusa": ("Medusa", "bold bright_yellow"),
    "suffix": ("Suffix Decoding", "bold bright_magenta"),
    "custom_class": ("Custom Speculator", "bold bright_cyan"),
    "draft_model": ("Draft Model", "bold bright_cyan"),
    "draft_model_parallel": ("Draft Model (parallel)", "bold bright_cyan"),
    "draft_model_dynamic": ("Draft Model (dynamic)", "bold bright_cyan"),
    "eagle_parallel": ("EAGLE (parallel)", "bold bright_green"),
    "eagle_dynamic": ("EAGLE (dynamic)", "bold bright_green"),
    "unknown": ("Speculative Decoding", "bold dim"),
}


def _ar_color(rate: float) -> str:
    """Return a Rich color for an acceptance rate value."""
    return next((c for thresh, c in _AR_COLORS if rate >= thresh), "bright_red")


def _fill_bar(text: Text, ratio: float, width: int, fill: str, empty: str, style: str) -> None:
    filled = max(0, min(width, int(ratio * width)))
    text.append(fill * filled, style=style)
    text.append(empty * (width - filled), style="dim")


def _gauge_bar(value: float, width: int = 40, fill: str = "━", empty: str = "╌") -> Text:
    color = _ar_color(value)
    bar = Text()
    _fill_bar(bar, value, width, fill, empty, f"bold {color}")
    bar.append(f" {value * 100:5.1f}%", style=f"bold {color}")
    return bar


def _utilization_bar(value: float, width: int = 12, label: str = "") -> Text:
    clamped = max(0.0, min(1.0, value))
    color = "bright_green" if clamped < 0.5 else ("yellow" if clamped < 0.8 else "bright_red")
    bar = Text()
    if label:
        bar.append(f"{label} ", style="dim")
    _fill_bar(bar, clamped, width, "▰", "▱", f"bold {color}")
    bar.append(f" {clamped * 100:.0f}%", style=f"bold {color}")
    return bar


def _mini_gauge(value: float, width: int = 12) -> Text:
    bar = Text()
    _fill_bar(bar, value, width, "▓", "░", _ar_color(value) if value <= 1.0 else "bright_red")
    return bar


def _sparkline(values: list[float], width: int = 40) -> Text:
    data = values[-width:]
    if not data:
        return Text("─" * width, style="dim")
    mn, mx = min(data), max(data)
    rng = mx - mn if mx > mn else 1.0
    spark = Text()
    for v in data:
        idx = max(0, min(len(_SPARK_CHARS) - 1, int((v - mn) / rng * (len(_SPARK_CHARS) - 1))))
        style = (
            "bright_green"
            if idx >= 6
            else ("green" if idx >= 4 else ("yellow" if idx >= 2 else "bright_red"))
        )
        spark.append(_SPARK_CHARS[idx], style=style)
    return (
        Text.assemble(Text("─" * (width - len(data)), style="dim"), spark)
        if len(data) < width
        else spark
    )


def _position_bars(rates: dict[int, float], max_positions: int = 8, bar_width: int = 20) -> Table:
    """Render per-position acceptance rates as a waterfall bar chart."""
    table = Table.grid(padding=(0, 1))
    for col, kw in (
        ("pos", {"justify": "right", "width": 3, "no_wrap": True}),
        ("bar", {"width": bar_width + 2, "no_wrap": True}),
        ("pct", {"justify": "right", "width": 6, "no_wrap": True}),
        ("note", {"width": 6, "no_wrap": True}),
    ):
        table.add_column(col, **kw)
    if not (positions := sorted(rates.keys())[:max_positions]):
        return table
    tail_off = next((p for p in positions if rates[p] < 0.10), None)
    for pos in positions:
        rate, color = rates[pos], _ar_color(rates[pos])
        bar = Text()
        _fill_bar(bar, rate, bar_width, "█", "░", color)
        note = (
            Text("best", style="dim")
            if pos == 0
            else (Text("↓tail", style="dim yellow") if pos == tail_off else Text())
        )
        table.add_row(
            Text(f"p{pos}", style="bold"),
            bar,
            Text(f"{rate * 100:5.1f}%", style=f"bold {color}"),
            note,
        )
    return table


def _position_bars_horizontal(
    rates: dict[int, float], max_positions: int = 64, inner_w: int = 80
) -> Table:
    """Render per-position acceptance rates as wrapping horizontal inline bars."""
    if not (positions := sorted(rates.keys())[:max_positions]):
        return Table.grid()
    min_cell_w = 14
    per_row = min(max(1, (inner_w - 4) // min_cell_w), len(positions))
    bar_w = max(4, max(min_cell_w, (inner_w - 4) // per_row - 2) - 10)
    table = Table.grid(padding=(0, 1), expand=True)
    for _ in range(per_row):
        table.add_column(no_wrap=True)
    for row_start in range(0, len(positions), per_row):
        cells = []
        for pos in positions[row_start : row_start + per_row]:
            rate, color = rates[pos], _ar_color(rates[pos])
            cell = Text()
            cell.append(f"p{pos} ", style="bold dim")
            _fill_bar(cell, rate, bar_w, "\u2588", "\u2591", color)
            cell.append(f" {rate * 100:.0f}%", style=f"bold {color}")
            cells.append(cell)
        cells.extend(Text("") for _ in range(per_row - len(cells)))
        table.add_row(*cells)
    return table


def _format_uptime(seconds: float) -> str:
    h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _spec_method_label(method: str) -> tuple[str, str]:
    return _METHOD_LABELS.get(method, (method.upper(), "dim"))


def _efficiency_insight(delta: SpecLiveDelta) -> Text:
    """Generate a one-line efficiency insight based on current metrics."""
    text = Text()
    if (ar := delta.cumulative_acceptance_rate) is None:
        return Text.assemble(
            ("  ℹ ", "dim"), ("awaiting acceptance data from server", "dim italic")
        )
    icon, label, style, detail = (
        ("  ✦ ", "Excellent", "bright_green", " — draft model is well-aligned")
        if ar >= 0.6
        else ("  ✦ ", "Good", "yellow", " — moderate acceptance, decent speedup")
        if ar >= 0.4
        else ("  ⚡ ", "Fair", "dark_orange", " — high waste ratio")
        if ar >= 0.2
        else ("  ⚠ ", "Poor", "bright_red", " — draft tokens mostly rejected")
    )
    text.append(icon, style=style)
    text.append(label, style=f"bold {style}")
    text.append(detail, style="dim")

    tau, win, method = (
        delta.cumulative_acceptance_length,
        delta.cumulative_draft_window,
        delta.spec_method,
    )
    if win is not None and tau is not None and win > 0:
        util = window_utilization(tau, win) or 0.0
        optimal = suggested_draft_window(tau, win)
        if util < 0.3 and optimal is not None:
            nst = delta.num_spec_tokens
            cur = f"(current: {nst})" if nst else f"(current window ≈{win:.0f})"
            knob = (
                "num_speculative_tokens"
                if delta.counter_metrics_available
                else "--speculative-num-draft-tokens"
            )
            if not delta.counter_metrics_available:
                optimal += 1
            text.append(f"\n  💡 Consider reducing {knob} to ~{optimal} {cur}", style="dim yellow")
        if method == "mtp" and util > 0.5:
            text.append(
                f"\n  ℹ MTP benefits from native multi-token heads — acceptance at {ar * 100:.0f}% is typical for MTP",
                style="dim cyan",
            )
        elif method == "dflash" and util < 0.5 and (nst := delta.num_spec_tokens) and nst > 3:
            text.append(
                f"\n  ℹ dflash with {nst} draft tokens — try reducing for better latency/throughput balance",
                style="dim cyan",
            )
    return text


def _per_position_decay_summary(rates: dict[int, float]) -> Text | None:
    if not rates or len(positions := sorted(rates.keys())) < 2:
        return None
    effective, total = sum(1 for p in positions if rates[p] > 0.20), len(positions)
    p0_rate = rates.get(0, rates[positions[0]])
    half_point = next(
        (pos for pos in positions[1:] if p0_rate > 0 and rates[pos] < p0_rate * 0.5), None
    )
    eff_color = (
        "bright_green"
        if effective >= total * 0.6
        else ("yellow" if effective >= total * 0.3 else "bright_red")
    )
    text = Text("  ")
    text.append(f"{effective}/{total}", style=f"bold {eff_color}")
    text.append(" effective positions (>20%)", style="dim")
    if half_point is not None:
        text.append(f"  │  50% drop at p{half_point}", style="dim")
    last_pos, last_rate = positions[-1], rates[positions[-1]]
    if p0_rate > 0 and last_rate > 0 and last_pos > 0:
        text.append(
            f"  │  γ={math.exp(math.log(last_rate / p0_rate) / last_pos):.2f}/pos", style="dim"
        )
    return text
