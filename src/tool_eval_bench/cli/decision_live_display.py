"""Rich Live terminal dashboard for decision models.

Powers ``--decision-live``.  Sends one typed-decisions case at a time to the
model and draws each of its five answers against gold, rolling accuracy, Brier
and calibration, a confidence histogram, latency, and the server's load
counters.  Ctrl+R resets the session and Ctrl+C exits.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys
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
# Ticks a banner stays up after a confident mistake or a reset.
_FLASH_TICKS = 6
# Probes in a row that may fail before the dashboard says the model is unreachable.
_UNREACHABLE_AFTER = 3


def _trend(
    values: list[float], style: str, *, ceiling: float | None = None, width: int = _TREND_WIDTH
) -> Text:
    """A one-colour sparkline anchored at zero.

    The speculative-decoding sparkline colours low values red, which is wrong
    for latency and calibration error, where low is good.  Anchoring at zero
    keeps a flat series flat instead of stretching its noise to full height.
    """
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
    return "bright_green" if accuracy >= 0.85 else "yellow" if accuracy >= 0.6 else "bright_red"


def _now_panel(probe: CaseProbe | None, spinner: str) -> Panel:
    if probe is None:
        body: RenderableType = Text("  waiting for the first answer…", style="dim italic")
        return Panel(body, title=f"{spinner} now", border_style="dim")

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
    border = "green" if right == total else "yellow" if right else "red"
    return Panel(Group(*lines), title=f"{spinner} now", border_style=border)


def _quality_panel(stats: LiveStats) -> Panel:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True)

    acc = stats.rolling_accuracy
    style = _quality_style(acc)
    grid.add_row(
        f"accuracy ({min(len(stats.events), ROLLING_WINDOW)} decisions)",
        Text.assemble(Text(bar(acc, _BAR_WIDTH), style=style), Text(f" {acc:6.1%}", style=style)),
        _trend(list(stats.accuracy_trend), style, ceiling=1.0),
    )
    ece = stats.rolling_ece
    grid.add_row(
        "calibration error (ECE)",
        Text(f"{ece:.3f}", style="bold"),
        _trend(list(stats.ece_trend), "cyan"),
    )
    grid.add_row(
        "Brier vs gold",
        Text(f"{stats.rolling_brier:.3f}", style="bold"),
        Text("0 matches the gold distribution", style="dim"),
    )
    grid.add_row(
        "mean confidence",
        Text(f"{stats.rolling_confidence:.1%}", style="bold"),
        Text(f"session accuracy {stats.session_accuracy:.1%}", style="dim"),
    )
    cm = stats.confident_mistakes
    grid.add_row(
        "confident mistakes",
        Text(str(cm), style="bold bright_red" if cm else "bold bright_green"),
        Text("wrong at 90% confidence or more", style="dim"),
    )
    return Panel(grid, title="quality", border_style="bright_cyan")


def _types_panel(stats: LiveStats) -> Panel:
    accuracy = stats.type_accuracy()
    if not accuracy:
        return Panel(
            Text("  no data yet", style="dim"), title="by question type", border_style="dim"
        )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(justify="right", style="dim", no_wrap=True)
    for question_type, value in accuracy.items():
        seen = stats.question_types[question_type][1]
        grid.add_row(
            question_type,
            Text.assemble(
                Text(bar(value, _BAR_WIDTH), style=_quality_style(value)),
                Text(f" {value:5.1%}", style="bold"),
            ),
            f"n={seen}",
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
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True)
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
    load = trend.latest
    if load is None:
        grid.add_row("server", Text("no /metrics (load panels off)", style="dim italic"), "")
    else:
        rps = list(trend.requests_per_s)
        tps = list(trend.input_tokens_per_s)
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
                f"{load.busy_slots:.0f} busy · {load.processing:.0f} processing · "
                f"{load.deferred:.0f} queued",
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
    miss = stats.last_miss
    if miss is not None:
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
    """Compose the whole screen.  Pure, so it can be rendered in a test."""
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
    """Wait up to ``timeout`` seconds.  Returns True when Ctrl+R was pressed.

    Reads one key in cbreak mode so Ctrl+C still raises its signal.  Without a
    terminal (piped output, Windows) it just sleeps, so the loop never spins.
    """
    try:
        import termios
        import tty
    except ImportError:
        termios = tty = None  # type: ignore[assignment]

    fd = None
    old = None
    if termios is not None and tty is not None and sys.stdin.isatty():
        try:
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
        except (termios.error, OSError, ValueError):
            fd = None

    reset = asyncio.Event()
    loop = asyncio.get_running_loop()
    reader_added = False
    try:
        if fd is not None and tty is not None:
            tty.setcbreak(fd)

            def on_key() -> None:
                nonlocal reader_added
                try:
                    ch = sys.stdin.read(1)
                except (OSError, ValueError):
                    ch = ""
                if ch == "":
                    if reader_added and fd is not None:
                        reader_added = False
                        with contextlib.suppress(OSError, ValueError):
                            loop.remove_reader(fd)
                    return
                if ch == "\x12":  # Ctrl+R
                    reset.set()

            loop.add_reader(fd, on_key)
            reader_added = True
            stop_task = asyncio.create_task(stop.wait())
            reset_task = asyncio.create_task(reset.wait())
            try:
                await asyncio.wait(
                    {stop_task, reset_task},
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                stop_task.cancel()
                reset_task.cancel()
                await asyncio.gather(stop_task, reset_task, return_exceptions=True)
        else:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=timeout)
    finally:
        if reader_added and fd is not None:
            with contextlib.suppress(OSError, ValueError):
                loop.remove_reader(fd)
        if fd is not None and old is not None and termios is not None:
            with contextlib.suppress(termios.error, OSError, ValueError):
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return reset.is_set()


_T = TypeVar("_T")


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
    """Run the live decision monitor until Ctrl+C.

    Raises ``DecisionUnsupportedError`` when the server has no decision endpoint
    and ``DatasetIntegrityError`` when the vendored data fails its check, both
    before the screen is taken over, so the message lands in the normal terminal.
    """
    attribution = dataset_info().attribution
    cases = canary_cases()
    # canary_cases() is lazy: pulling the first case loads and checks the data,
    # so a damaged file fails here, before there is an adapter to close.
    first = next(cases)
    adapter = build_decision_adapter(**(adapter_options or {}))
    scrape_url, scrape_headers = metrics_request_target(base_url, metrics_url, api_key)

    stats = LiveStats()
    trend = LoadTrend()
    consecutive_failures = 0
    # A first probe outside the alternate screen surfaces an unsupported
    # endpoint as a normal error instead of an empty dashboard.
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

    # Handlers go in only after the first probe, so a Ctrl+C during it takes the
    # normal KeyboardInterrupt path and the unsupported-endpoint exit has nothing
    # to detach.
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    attached: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
            attached.append(sig)

    console = Console()
    shown_url = display_url or redact_url(base_url)
    tick = 0
    flash: str | None = None
    flash_left = 0

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            with Live(
                build_dashboard(
                    stats,
                    trend,
                    model_name=model,
                    url=shown_url,
                    tick=tick,
                    unreachable=consecutive_failures >= _UNREACHABLE_AFTER,
                    attribution=attribution,
                ),
                console=console,
                refresh_per_second=4,
                screen=True,
            ) as live:
                while not stop.is_set():
                    case = next(cases)
                    try:
                        ok, outcome = await _await_or_stop(
                            probe_once(
                                adapter,
                                case,
                                model=model,
                                base_url=base_url,
                                api_key=api_key,
                                timeout_seconds=timeout_seconds,
                            ),
                            stop,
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
                        mistakes = [d for d in outcome.decisions if d.confident_mistake]
                        if mistakes:
                            worst = max(mistakes, key=lambda d: d.confidence)
                            flash = (
                                f"⚠ CONFIDENT MISTAKE  {worst.decision_id}: predicted "
                                f"{worst.predicted} at {worst.confidence:.2f}, gold {worst.gold}"
                            )
                            flash_left = _FLASH_TICKS

                    ok_load, load = await _await_or_stop(
                        scrape_server_load(client, scrape_url, scrape_headers),
                        stop,
                    )
                    if not ok_load:
                        break
                    if load is not None:
                        trend.update(load)

                    tick += 1
                    if flash_left > 0:
                        flash_left -= 1
                        if flash_left == 0:
                            flash = None
                    live.update(
                        build_dashboard(
                            stats,
                            trend,
                            model_name=model,
                            url=shown_url,
                            tick=tick,
                            flash=flash,
                            unreachable=consecutive_failures >= _UNREACHABLE_AFTER,
                            attribution=attribution,
                        )
                    )

                    if await _wait(stop, interval):
                        stats.reset()
                        trend = LoadTrend()
                        consecutive_failures = 0
                        flash, flash_left = "↺ session reset", _FLASH_TICKS
                        live.update(
                            build_dashboard(
                                stats,
                                trend,
                                model_name=model,
                                url=shown_url,
                                tick=tick,
                                flash=flash,
                                unreachable=False,
                                attribution=attribution,
                            )
                        )
    finally:
        for sig in attached:
            loop.remove_signal_handler(sig)
        await adapter.aclose()
