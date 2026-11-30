"""Pure Rich layout builders for the ``--spec-live`` speculative decoding dashboard."""

from __future__ import annotations

import time
from collections import deque
from statistics import mean

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tool_eval_bench.cli.spec_live_rendering import (
    _ACTIVITY_FRAMES,
    _HISTORY_LEN,
    _POLL_INTERVAL,
    _ROLLING_WINDOW_S,
    _ar_color,
    _efficiency_insight,
    _format_uptime,
    _gauge_bar,
    _per_position_decay_summary,
    _position_bars_horizontal,
    _sparkline,
    _spec_method_label,
    _utilization_bar,
)
from tool_eval_bench.runner.spec_live import (
    MetricsSnapshot,
    ServerSpecInfo,
    SpecLiveDelta,
    counter_delta,
)


def _range_label(values: list[float], *, scale: float = 1.0, suffix: str = "") -> str:
    return (
        f"↕{min(values) * scale:.0f}–{max(values) * scale:.0f}{suffix}" if len(values) > 1 else ""
    )


def _build_header(
    delta: SpecLiveDelta | None,
    *,
    uptime: float,
    model_name: str,
    poll_count: int,
    server_spec_info: ServerSpecInfo | None,
    failed_polls: int,
    last_scrape_age_s: float | None,
) -> Table:
    """Build the top status header with activity indicator, model/draft names, and poll counters."""
    stale = failed_polls > 0
    activity = "✗" if stale else _ACTIVITY_FRAMES[poll_count % len(_ACTIVITY_FRAMES)]
    color = "bright_red" if stale else ("bright_green" if delta is not None else "yellow")

    header = Table.grid(padding=0, expand=True)
    header.add_column("left", no_wrap=True, ratio=1)
    header.add_column("right", no_wrap=True, justify="right")

    left = Text()
    left.append(f" {activity} ", style=f"bold {color}")
    left.append("SPECULATIVE DECODING MONITOR", style="bold bright_magenta")
    if delta is not None:
        method_label, method_style = _spec_method_label(delta.spec_method)
        if method_label:
            left.append("  ╌╌ ", style="dim")
            left.append(f"⟨ {method_label} ⟩", style=method_style)
    left.append("\n ", style="")
    left.append(" ▸ ", style="dim cyan")
    left.append(model_name, style="bold cyan")
    if server_spec_info and server_spec_info.draft_model_name:
        left.append("  ← ", style="dim")
        left.append(server_spec_info.draft_model_name, style="dim italic cyan")

    right = Text()
    if stale:
        age = f", data {_format_uptime(last_scrape_age_s)} old" if last_scrape_age_s else ""
        right.append(f"⚠ {failed_polls} failed polls{age}", style="bold bright_red")
        right.append("  │  ", style="dim")
    right.append(f"⏱  {_format_uptime(uptime)}", style="dim")
    right.append("  │  ", style="dim")
    right.append(f"📡 {poll_count}", style="dim")
    if delta is not None and delta.num_spec_tokens is not None:
        right.append("  │  ", style="dim")
        right.append(f"k={delta.num_spec_tokens}", style="bold cyan")

    header.add_row(left, right)
    return header


def _build_acceptance_panel(
    delta: SpecLiveDelta, *, gauge_w: int
) -> tuple[Text, Text, Table, float | None, float | None]:
    """Build the rolling acceptance gauge, efficiency insight, and 3-column metrics grid."""
    session_ar = delta.cumulative_acceptance_rate
    rolling = delta.rolling_acceptance_rate
    ar = rolling if rolling is not None else session_ar
    ar_label = (
        f" ◈ ACCEPTANCE RATE ({_ROLLING_WINDOW_S:g}s)  "
        if rolling is not None
        else " ◈ ACCEPTANCE RATE  "
    )

    gauge_line = Text()
    gauge_line.append("\n ")
    gauge_line.append(ar_label, style="bold bright_magenta")
    gauge_line.append_text(_gauge_bar(ar if ar is not None else 0.0, width=gauge_w))
    tau, win, nst = (
        delta.cumulative_acceptance_length,
        delta.cumulative_draft_window,
        delta.num_spec_tokens,
    )
    if tau and win and win > 0:
        gauge_line.append(f"  τ={tau:.1f} win={win:.0f}", style="dim")
        if nst is not None:
            gauge_line.append(f"  [k={nst}]", style="dim cyan")

    metrics = Table.grid(padding=(0, 1), expand=True)
    for col, width in (
        ("l1", 15),
        ("v1", 10),
        ("sep1", 1),
        ("l2", 15),
        ("v2", 10),
        ("sep2", 1),
        ("l3", 15),
        ("v3", 10),
    ):
        metrics.add_column(col, no_wrap=True, width=width)

    waste = (1.0 - ar) if ar is not None else None
    waste_color = (
        "bright_green"
        if waste is not None and waste < 0.3
        else "yellow"
        if waste is not None and waste < 0.6
        else "bright_red"
    )
    has_counters = delta.counter_metrics_available
    rolling_tau = delta.rolling_acceptance_length
    sep = Text("│", style="dim")
    metrics.add_row(
        Text("  τ Acc Length", style="dim"),
        Text(f"{tau:.2f}" if tau is not None else "—", style="bold cyan"),
        sep,
        Text("  Draft Window", style="dim"),
        Text(f"{win:.1f}" if win is not None else "—", style="bold"),
        sep,
        Text("  Spec Tokens", style="dim"),
        Text(str(nst) if nst is not None else "—", style="bold cyan"),
    )
    metrics.add_row(
        Text("  Accepted t/s", style="dim"),
        Text(f"{delta.accepted_tps:.1f}", style="bold green") if has_counters else Text("—", "dim"),
        sep,
        Text("  Drafted t/s", style="dim"),
        Text(f"{delta.drafted_tps:.1f}", style="bold") if has_counters else Text("—", "dim"),
        sep,
        Text("  Waste Ratio", style="dim"),
        Text(
            f"{waste * 100:.1f}%" if waste is not None else "—",
            style=f"bold {waste_color}" if waste is not None else "dim",
        ),
    )
    metrics.add_row(
        Text("  Gen t/s", style="dim"),
        Text(f"{delta.generation_tps:.1f}", style="bold bright_green"),
        sep,
        Text("  Session α", style="dim"),
        Text(
            f"{session_ar * 100:.1f}%" if session_ar is not None else "—",
            style=f"bold {_ar_color(session_ar)}" if session_ar is not None else "dim",
        ),
        sep,
        Text(f"  τ ({_ROLLING_WINDOW_S:g}s)", style="dim"),
        Text(f"{rolling_tau:.2f}" if rolling_tau is not None else "—", style="bold cyan"),
    )
    return gauge_line, _efficiency_insight(delta), metrics, ar, waste


def _build_engine_panel(
    delta: SpecLiveDelta,
    baseline_snap: MetricsSnapshot | None,
    *,
    left_col_w: int,
    fallback_ar: float | None,
) -> tuple[Panel, float | None]:
    """Build the Engine & Session panel and return ``(panel, session_ar)``."""
    cache_bar = _utilization_bar(
        delta.gpu_cache_pct / 100.0, width=max(6, min(10, left_col_w - 20))
    )
    engine_table = Table.grid(padding=(0, 1))
    engine_table.add_column("label", no_wrap=True, width=13)
    engine_table.add_column("value", no_wrap=True)

    prefix_pct = delta.prefix_cache_hit_pct
    prefix_color = "bright_green" if prefix_pct > 50 else "cyan" if prefix_pct > 0 else "dim"
    for label_text, value_renderable in (
        ("KV Cache", cache_bar),
        ("Prefix Cache", Text(f"{prefix_pct:.1f}%", style=f"bold {prefix_color}")),
        (
            "Running",
            Text(f"{delta.running_reqs}", style="bold yellow" if delta.running_reqs > 0 else "dim"),
        ),
        (
            "Waiting",
            Text(f"{delta.waiting_reqs}", style="bold red" if delta.waiting_reqs > 0 else "dim"),
        ),
        ("Prompt t/s", Text(f"{delta.prompt_tps:,.0f}", style="bold cyan")),
    ):
        engine_table.add_row(Text(label_text, style="dim"), value_renderable)

    session_table = Table.grid(padding=(0, 2))
    session_table.add_column("label", no_wrap=True, width=15)
    session_table.add_column("value", no_wrap=True)

    if delta.counter_metrics_available:
        if baseline_snap is not None:
            s_acc = counter_delta(baseline_snap.accepted_tokens, float(delta.total_accepted))
            s_drf = counter_delta(baseline_snap.draft_tokens, float(delta.total_drafted))
        else:
            s_acc, s_drf = float(delta.total_accepted), float(delta.total_drafted)
        acc_text, drf_text = f"{int(s_acc):,}", f"{int(s_drf):,}"
        session_ar: float | None = s_acc / s_drf if s_drf > 0 else 0.0
    else:
        acc_text = drf_text = "—"
        session_ar = fallback_ar

    session_table.add_row(Text("Accepted", style="dim"), Text(acc_text, style="bold"))
    session_table.add_row(Text("Drafted", style="dim"), Text(drf_text, style="bold"))
    session_table.add_row(
        Text("Session α", style="dim"),
        Text(f"{session_ar * 100:.1f}%", style=f"bold {_ar_color(session_ar)}")
        if session_ar is not None
        else Text("—", style="dim"),
    )
    panel = Panel(
        Group(engine_table, Text(""), session_table),
        title="[bold]⚙ Engine & Session[/]",
        border_style="dim cyan",
        padding=(0, 1),
    )
    return panel, session_ar


def _build_history_column(
    delta: SpecLiveDelta,
    history: deque[SpecLiveDelta],
    *,
    ar: float | None,
    waste: float | None,
    session_ar: float | None,
    spark_w: int,
    poll_interval: float,
) -> Group:
    """Build the sparklines + session averages right-hand column."""
    has_counters = delta.counter_metrics_available
    ar_hist = [
        rate
        for d in history
        if (
            rate := d.rolling_acceptance_rate
            if d.rolling_acceptance_rate is not None
            else d.cumulative_acceptance_rate
        )
        is not None
    ]
    gen_hist = [d.generation_tps for d in history]
    acc_hist = [d.accepted_tps for d in history if d.had_activity and d.counter_metrics_available]
    waste_hist = [1.0 - rate for rate in ar_hist]

    spark_table = Table.grid(padding=(0, 1))
    spark_table.add_column("label", width=13, no_wrap=True)
    spark_table.add_column("spark", no_wrap=True)
    spark_table.add_column("val", width=7, justify="right", no_wrap=True)
    spark_table.add_column("range", width=16, justify="right", no_wrap=True)

    rows = (
        (
            "Accept Rate",
            ar_hist,
            Text(
                f"{ar * 100:.1f}%" if ar is not None else "—",
                style=f"bold {_ar_color(ar)}" if ar is not None else "dim",
            ),
            _range_label(ar_hist, scale=100, suffix="%"),
        ),
        (
            "Gen t/s",
            gen_hist,
            Text(f"{delta.generation_tps:.1f}", style="bold bright_green"),
            _range_label(gen_hist),
        ),
        (
            "Accepted t/s",
            acc_hist,
            Text(f"{delta.accepted_tps:.1f}", style="bold green")
            if has_counters
            else Text("—", "dim"),
            _range_label(acc_hist),
        ),
        (
            "Waste",
            [1.0 - w for w in waste_hist] if waste_hist else [],
            Text(
                f"{waste * 100:.0f}%" if waste is not None else "—",
                style=f"bold {_ar_color(1.0 - waste)}" if waste is not None else "dim",
            ),
            _range_label(waste_hist, scale=100, suffix="%"),
        ),
    )
    for label_text, series, val_text, range_text in rows:
        spark_table.add_row(
            Text(label_text, style="bold"),
            _sparkline(series, width=spark_w),
            val_text,
            Text(range_text, style="dim"),
        )

    sparkline_panel = Panel(
        spark_table,
        title=f"[bold]📊 History ({len(history)}/{_HISTORY_LEN} polls · {_format_uptime(_HISTORY_LEN * poll_interval)})[/]",
        border_style="bright_cyan",
        padding=(0, 1),
    )

    avg_table = Table.grid(padding=(0, 2))
    avg_table.add_column("label", no_wrap=True, width=14)
    avg_table.add_column("value", no_wrap=True)
    avg_ar = session_ar if session_ar is not None else 0.0
    generating = [v for v in gen_hist if v > 0]
    avg_table.add_row(
        Text("Session α", style="dim"),
        Text(f"{avg_ar * 100:.1f}%", style=f"bold {_ar_color(avg_ar)}"),
    )
    avg_table.add_row(
        Text("Avg Gen t/s", style="dim"),
        Text(f"{mean(generating) if generating else 0.0:.1f}", style="bold bright_green"),
    )
    avg_table.add_row(
        Text("Avg Acc t/s", style="dim"),
        Text(f"{mean(acc_hist) if acc_hist else 0.0:.1f}", style="bold green")
        if has_counters
        else Text("—", "dim"),
    )
    avg_panel = Panel(
        avg_table, title="[bold]⌀ Session Averages[/]", border_style="dim cyan", padding=(0, 1)
    )
    return Group(sparkline_panel, avg_panel)


def _build_position_panel(delta: SpecLiveDelta, *, inner_w: int) -> Panel | None:
    """Build the full-width per-position acceptance panel when rates are present."""
    if not delta.per_position_rates:
        return None
    bars = _position_bars_horizontal(delta.per_position_rates, inner_w=inner_w)
    decay = _per_position_decay_summary(delta.per_position_rates)
    content: RenderableType = Group(bars, decay) if decay else bars
    return Panel(
        content,
        title="[bold]▊ Per-Position Acceptance[/]",
        border_style="bright_cyan",
        padding=(0, 1),
        expand=True,
    )


def _build_footer_subtitle(poll_interval: float) -> str:
    return f"[dim italic]Ctrl+R reset  ·  Ctrl+C exit  ·  Refreshing every {poll_interval:g}s[/]"


def _build_dashboard(
    delta: SpecLiveDelta | None,
    history: deque[SpecLiveDelta],
    start_time: float,
    model_name: str,
    metrics_endpoint: str,
    poll_count: int,
    baseline_snap: MetricsSnapshot | None = None,
    term_width: int = 120,
    server_spec_info: ServerSpecInfo | None = None,
    reset_flash: bool = False,
    poll_interval: float = _POLL_INTERVAL,
    failed_polls: int = 0,
    last_scrape_age_s: float | None = None,
) -> Panel:
    """Build the full dashboard layout scaled to *term_width*."""
    inner_w = max(60, term_width - 4)
    gauge_w = max(20, min(60, int(inner_w * 0.35)))
    spark_w = max(16, min(50, int(inner_w * 0.25)))
    divider_w = max(40, inner_w - 4)
    left_col_w = max(30, int(inner_w * 0.38))

    header = _build_header(
        delta,
        uptime=time.time() - start_time,
        model_name=model_name,
        poll_count=poll_count,
        server_spec_info=server_spec_info,
        failed_polls=failed_polls,
        last_scrape_age_s=last_scrape_age_s,
    )
    subtitle = _build_footer_subtitle(poll_interval)
    if delta is None:
        waiting = Text.assemble(
            ("\n\n  ", ""),
            ("⏳ ", "bold yellow"),
            ("Connecting to ", ""),
            (metrics_endpoint, "bold cyan"),
            (" …\n", ""),
            ("  Waiting for speculative decoding metrics.\n", "dim"),
            ("  Make sure the server has spec decode enabled and is serving requests.\n\n", "dim"),
        )
        return Panel(
            Group(header, waiting),
            border_style="bright_magenta",
            title="[bold bright_magenta]─── ◆ spec-live ◆ ───[/]",
            subtitle=subtitle,
        )

    gauge_line, insight, metrics, ar, waste = _build_acceptance_panel(delta, gauge_w=gauge_w)
    bottom = Table.grid(padding=(0, 1), expand=True)
    bottom.add_column("left", width=left_col_w, no_wrap=False)
    bottom.add_column("right", ratio=1, no_wrap=False)
    engine_panel, session_ar = _build_engine_panel(
        delta, baseline_snap, left_col_w=left_col_w, fallback_ar=ar
    )
    bottom.add_row(
        engine_panel,
        _build_history_column(
            delta,
            history,
            ar=ar,
            waste=waste,
            session_ar=session_ar,
            spark_w=spark_w,
            poll_interval=poll_interval,
        ),
    )

    parts: list[Text | Table | Panel] = [
        header,
        gauge_line,
        insight,
        Text(""),
        metrics,
        Text("  ╶" + "─" * divider_w + "╴", style="dim bright_magenta"),
        Text(""),
        bottom,
    ]
    if (per_pos := _build_position_panel(delta, inner_w=inner_w)) is not None:
        parts.extend([Text(""), per_pos])
    if reset_flash:
        parts.append(
            Text.assemble(
                ("\n  ⟳ Session reset  ", "bold bright_yellow"),
                ("— counters & history cleared", "dim yellow"),
            )
        )
    return Panel(
        Group(*parts),
        border_style="bright_magenta",
        title="[bold bright_magenta]─── ◆ spec-live ◆ ───[/]",
        subtitle=subtitle,
        padding=(0, 1),
    )
