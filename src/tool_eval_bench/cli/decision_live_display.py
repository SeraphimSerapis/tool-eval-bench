"""Rich Live terminal dashboard for decision models (``--decision-live``)."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys  # noqa: F401  (re-exported for test_decision_live monkeypatching)
import time
from collections.abc import Awaitable
from typing import Any, TypeVar

import httpx
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tool_eval_bench.adapters.factory import build_decision_adapter
from tool_eval_bench.cli._live_tty import (
    LiveShutdownState,
    _FlashBanner,
    attach_signal_handlers,
    remove_signal_handlers,
    wait_for_poll_or_reset,
)
from tool_eval_bench.cli.spec_live_rendering import _ACTIVITY_FRAMES, _format_uptime
from tool_eval_bench.domain.decision import DecisionUnsupportedError
from tool_eval_bench.plugins.decision.live import (
    HISTOGRAM_BINS,
    ROLLING_WINDOW,
    CaseProbe,
    LiveStats,
    LoadTrend,
    canary_cases,
    probe_once,
    scrape_server_load,
)
from tool_eval_bench.plugins.decision.render import bar
from tool_eval_bench.plugins.decision.typed_decisions import dataset_info
from tool_eval_bench.utils.urls import metrics_request_target, redact_url

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL = 0.5
_SPARK_CHARS = " ▁▂▃▄▅▆▇█"
_TREND_WIDTH = 30
_BAR_WIDTH = 20
_FLASH_TICKS = 6
_UNREACHABLE_AFTER = 3
_T = TypeVar("_T")


def _trend(
    values: list[float], style: str, *, ceiling: float | None = None, width: int = _TREND_WIDTH
) -> Text:
    """Zero-anchored sparkline so flat latency/ECE stays visually flat."""
    data = values[-width:]
    if not data:
        return Text("─" * width, style="dim")
    top = ceiling if ceiling is not None else (max(data) or 1.0)
    line = "".join(
        _SPARK_CHARS[max(0, min(len(_SPARK_CHARS) - 1, round(v / top * (len(_SPARK_CHARS) - 1))))]
        for v in data
    )
    return Text.assemble(Text("─" * (width - len(data)), style="dim"), Text(line, style=style))


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _quality_style(accuracy: float) -> str:
    return "bright_green" if accuracy >= 0.85 else ("yellow" if accuracy >= 0.6 else "bright_red")


def _now_panel(probe: CaseProbe | None, spinner: str) -> Panel:
    if probe is None:
        return Panel(
            Text("  waiting for the first answer…", style="dim italic"),
            title=f"{spinner} now",
            border_style="dim",
        )
    right, total = probe.correct, len(probe.decisions)
    lines: list[RenderableType] = [
        Text.assemble(
            Text(f"{right}/{total}  ", style="bold green" if right == total else "bold yellow"),
            Text(f"{probe.case_id}  ", style="bold"),
            Text(_clip(probe.state, 70), style="italic dim"),
            no_wrap=True,
            overflow="ellipsis",
        )
    ]
    width = max(len(d.question) for d in probe.decisions)
    for d in probe.decisions:
        row = Text("  ")
        row.append("✓ " if d.correct else "✗ ", style="bold green" if d.correct else "bold red")
        row.append(f"{d.question:<{width}}  ", style="bold")
        row.append(f"{d.question_type:<6}  ", style="dim")
        row.append(bar(d.confidence, _BAR_WIDTH), style="bright_green" if d.correct else "red")
        row.append(f" {d.confidence:5.3f}  ")
        row.append(f"pred {d.predicted}", style="bold" if d.correct else "bold red")
        if not d.correct:
            row.append(f"  gold {d.gold}", style="green")
        lines.append(row)
    lines.append(
        Text(f"  {probe.latency_ms:.0f} ms · {probe.input_tokens:,} input tokens", style="dim")
    )
    border = "green" if right == total else ("yellow" if right else "red")
    return Panel(Group(*lines), title=f"{spinner} now", border_style=border)


def _grid3() -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True)
    return grid


def _quality_panel(stats: LiveStats) -> Panel:
    grid = _grid3()
    acc = stats.rolling_accuracy
    style = _quality_style(acc)
    cm = stats.confident_mistakes
    for row in (
        (
            f"accuracy ({min(len(stats.events), ROLLING_WINDOW)} decisions)",
            Text.assemble(
                Text(bar(acc, _BAR_WIDTH), style=style), Text(f" {acc:6.1%}", style=style)
            ),
            _trend(list(stats.accuracy_trend), style, ceiling=1.0),
        ),
        (
            "calibration error (ECE)",
            Text(f"{stats.rolling_ece:.3f}", style="bold"),
            _trend(list(stats.ece_trend), "cyan"),
        ),
        (
            "Brier vs gold",
            Text(f"{stats.rolling_brier:.3f}", style="bold"),
            Text("0 matches the gold distribution", style="dim"),
        ),
        (
            "mean confidence",
            Text(f"{stats.rolling_confidence:.1%}", style="bold"),
            Text(f"session accuracy {stats.session_accuracy:.1%}", style="dim"),
        ),
        (
            "confident mistakes",
            Text(str(cm), style="bold bright_red" if cm else "bold bright_green"),
            Text("wrong at 90% confidence or more", style="dim"),
        ),
    ):
        grid.add_row(*row)
    return Panel(grid, title="quality", border_style="bright_cyan")


def _types_panel(stats: LiveStats) -> Panel:
    if not (accuracy := stats.type_accuracy()):
        return Panel(
            Text("  no data yet", style="dim"), title="by question type", border_style="dim"
        )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(justify="right", style="dim", no_wrap=True)
    for qt, val in accuracy.items():
        grid.add_row(
            qt,
            Text.assemble(
                Text(bar(val, _BAR_WIDTH), style=_quality_style(val)),
                Text(f" {val:5.1%}", style="bold"),
            ),
            f"n={stats.question_types[qt][1]}",
        )
    return Panel(grid, title="by question type", border_style="bright_cyan")


def _histogram_panel(stats: LiveStats) -> Panel:
    counts = stats.confidence_histogram()
    peak = max(counts) or 1
    grid = Table.grid(padding=(0, 1))
    grid.add_column(style="dim", justify="right", no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(style="dim", justify="right", no_wrap=True)
    for i, count in enumerate(counts):
        low = i / HISTOGRAM_BINS
        grid.add_row(
            f"{low:.1f}–{low + 1 / HISTOGRAM_BINS:.1f}",
            Text(bar(count / peak, _BAR_WIDTH), style="bright_cyan" if count else "dim"),
            str(count),
        )
    return Panel(grid, title="confidence histogram", border_style="bright_cyan")


def _server_panel(stats: LiveStats, trend: LoadTrend) -> Panel:
    p50, p95 = stats.latency_percentiles()
    grid = _grid3()
    grid.add_row(
        "latency",
        Text(f"p50 {p50:.0f} ms · p95 {p95:.0f} ms", style="bold"),
        _trend(list(stats.latency_trend), "yellow"),
    )
    grid.add_row(
        "input tokens",
        Text(f"{stats.input_tokens:,}", style="bold"),
        Text("sent by this monitor", style="dim"),
    )
    if (load := trend.latest) is None:
        grid.add_row("server", Text("no /metrics (load panels off)", style="dim italic"), "")
    else:
        rps, tps = list(trend.requests_per_s), list(trend.input_tokens_per_s)
        grid.add_row(
            "requests/s",
            Text(f"{rps[-1]:.1f}" if rps else "–", style="bold"),
            _trend(rps, "bright_cyan"),
        )
        grid.add_row(
            "input tokens/s",
            Text(f"{tps[-1]:,.0f}" if tps else "–", style="bold"),
            _trend(tps, "bright_cyan"),
        )
        grid.add_row(
            "slots",
            Text(
                f"{load.busy_slots:.0f} busy · {load.processing:.0f} processing · {load.deferred:.0f} queued",
                style="bold",
            ),
            "",
        )
    return Panel(grid, title="server", border_style="bright_cyan")


def _alerts(stats: LiveStats, flash: str | None, unreachable: bool) -> list[RenderableType]:
    lines: list[RenderableType] = []
    if unreachable:
        lines.append(Text(f"  ⚠ model unreachable: {stats.last_error}", style="bold bright_red"))
    if flash:
        lines.append(Text(f"  {flash}", style="bold black on yellow"))
    if (miss := stats.last_miss) is not None:
        lines.append(
            Text.assemble(
                Text("  last miss  ", style="dim"),
                Text(f"{miss.decision_id} ", style="bold"),
                Text(f"gold {miss.gold}, predicted {miss.predicted} at {miss.confidence:.2f}"),
            )
        )
    return lines


def build_dashboard(
    stats: LiveStats,
    trend: LoadTrend,
    *,
    model_name: str,
    url: str,
    tick: int,
    flash: str | None = None,
    unreachable: bool = False,
    attribution: str | None = None,
) -> RenderableType:
    """Compose the whole screen cleanly for live rendering and tests."""
    spinner = _ACTIVITY_FRAMES[tick % len(_ACTIVITY_FRAMES)]
    header = Text.assemble(
        Text(f"{spinner} ⚖️  Decision Live  ", style="bold bright_cyan"),
        Text(model_name, style="bold"),
        Text(f"  {url}", style="dim"),
        Text(
            f"  up {_format_uptime(time.time() - stats.started)} · "
            f"{stats.probes} cases · {stats.total} decisions · {stats.errors} failed cases",
            style="dim",
        ),
    )
    middle = Table.grid(expand=True, padding=(0, 1))
    middle.add_column(ratio=1)
    middle.add_column(ratio=1)
    middle.add_row(_types_panel(stats), _histogram_panel(stats))
    footer = Text("  Ctrl+R reset session · Ctrl+C quit", style="dim")
    if attribution:
        footer.append(f"\n  Cases: {attribution}")
    return Group(
        header,
        _now_panel(stats.last_probe, spinner),
        _quality_panel(stats),
        middle,
        _server_panel(stats, trend),
        *_alerts(stats, flash, unreachable),
        footer,
    )


async def _wait(stop: asyncio.Event, timeout: float) -> bool:
    """Wait up to ``timeout`` seconds; returns True when Ctrl+R was pressed."""
    return await wait_for_poll_or_reset(stop, timeout, require_tty=True)


async def _await_or_stop(coro: Awaitable[_T], stop: asyncio.Event) -> tuple[bool, _T | None]:
    """Run *coro* until completion or *stop*; always cancel and await cleanup."""
    task: asyncio.Task[_T] = asyncio.ensure_future(coro)
    stopper = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait({task, stopper}, return_when=asyncio.FIRST_COMPLETED)
        if task in done and not stop.is_set():
            return True, task.result()
        task.cancel()
        return False, None
    except BaseException:
        task.cancel()
        raise
    finally:
        stopper.cancel()
        await asyncio.gather(task, stopper, return_exceptions=True)


async def run_decision_live(
    base_url: str,
    *,
    model: str,
    api_key: str | None = None,
    metrics_url: str | None = None,
    display_url: str | None = None,
    interval: float = DEFAULT_INTERVAL,
    timeout_seconds: float = 10.0,
    adapter_options: dict[str, Any] | None = None,
) -> None:
    """Run the live decision monitor until Ctrl+C."""
    attribution = dataset_info().attribution
    cases = canary_cases()
    first = next(cases)
    adapter = build_decision_adapter(**(adapter_options or {}))
    scrape_url, scrape_headers = metrics_request_target(base_url, metrics_url, api_key)

    stats, trend, consecutive_failures = LiveStats(), LoadTrend(), 0
    try:
        stats.record(
            await probe_once(
                adapter,
                first,
                model=model,
                base_url=base_url,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
            )
        )
    except DecisionUnsupportedError:
        await adapter.aclose()
        raise
    except Exception as exc:
        logger.debug("First probe failed: %s", exc)
        consecutive_failures += 1
        stats.record_error(f"{type(exc).__name__}: {exc}")

    shutdown = LiveShutdownState()
    loop = asyncio.get_running_loop()

    def _handle_signal(sig: signal.Signals) -> None:
        shutdown.request_stop(sig)

    attached = attach_signal_handlers(loop, (signal.SIGINT, signal.SIGTERM), _handle_signal)
    shown_url = display_url or redact_url(base_url)
    tick = 0
    banner: _FlashBanner | None = None

    def _frame(*, is_unreachable: bool) -> RenderableType:
        return build_dashboard(
            stats,
            trend,
            model_name=model,
            url=shown_url,
            tick=tick,
            flash=banner.message if banner is not None else None,
            unreachable=is_unreachable,
            attribution=attribution,
        )

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            with Live(
                _frame(is_unreachable=consecutive_failures >= _UNREACHABLE_AFTER),
                console=Console(),
                refresh_per_second=4,
                screen=True,
            ) as live:
                while not shutdown.stop_event.is_set():
                    try:
                        ok, outcome = await _await_or_stop(
                            probe_once(
                                adapter,
                                next(cases),
                                model=model,
                                base_url=base_url,
                                api_key=api_key,
                                timeout_seconds=timeout_seconds,
                            ),
                            shutdown.stop_event,
                        )
                    except DecisionUnsupportedError:
                        raise
                    except Exception as exc:
                        consecutive_failures += 1
                        stats.record_error(f"{type(exc).__name__}: {exc}")
                    else:
                        if not ok or outcome is None:
                            break
                        consecutive_failures = 0
                        stats.record(outcome)
                        if mistakes := [d for d in outcome.decisions if d.confident_mistake]:
                            w = max(mistakes, key=lambda d: d.confidence)
                            banner = _FlashBanner(
                                f"⚠ CONFIDENT MISTAKE  {w.decision_id}: predicted {w.predicted} at {w.confidence:.2f}, gold {w.gold}",
                                _FLASH_TICKS,
                            )

                    ok_load, load = await _await_or_stop(
                        scrape_server_load(client, scrape_url, scrape_headers),
                        shutdown.stop_event,
                    )
                    if not ok_load:
                        break
                    if load is not None:
                        trend.update(load)
                    tick += 1
                    if banner is not None:
                        banner = banner.tick()
                    live.update(_frame(is_unreachable=consecutive_failures >= _UNREACHABLE_AFTER))

                    if await _wait(shutdown.stop_event, interval):
                        stats.reset()
                        trend = LoadTrend()
                        consecutive_failures = 0
                        tick = 0
                        cases = canary_cases()
                        banner = _FlashBanner("↺ session reset", _FLASH_TICKS)
                        live.update(_frame(is_unreachable=False))
    finally:
        remove_signal_handlers(loop, attached)
        await adapter.aclose()
