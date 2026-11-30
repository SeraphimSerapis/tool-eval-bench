"""Rich Live terminal dashboard for speculative decoding stats (``--spec-live``)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import httpx
from rich.console import Console, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from tool_eval_bench.cli._live_tty import (
    attach_signal_handlers,
    enter_alt_screen,
    leave_alt_screen,
    remove_signal_handlers,
    wait_for_poll_or_reset,
)
from tool_eval_bench.cli.spec_live_dashboard import _build_dashboard
from tool_eval_bench.cli.spec_live_rendering import (
    _HISTORY_LEN,
    _POLL_INTERVAL,
    _ROLLING_WINDOW_S,
    _ar_color,
    _format_uptime,
)
from tool_eval_bench.runner.spec_live import (
    MetricsSnapshot,
    ServerSpecInfo,
    SpecLiveDelta,
    apply_rolling_rates,
    compute_delta,
    counter_delta,
    per_position_rates_from_counters,
    probe_server_spec_info,
    scrape_snapshot,
)
from tool_eval_bench.utils.urls import metrics_request_target, redact_url

logger = logging.getLogger(__name__)
_STICKY_GAUGE_MAX_AGE_S = 10.0


@dataclass
class _StickyGauge:
    """The last non-zero reading of a gauge that can flicker to zero."""

    value: float = 0.0
    seen_at: float | None = None

    def apply(self, reading: float, now: float, *, may_hold: bool) -> float:
        if reading > 0:
            self.value, self.seen_at = reading, now
            return reading
        if may_hold and self.seen_at is not None and now - self.seen_at <= _STICKY_GAUGE_MAX_AGE_S:
            return self.value
        return reading


@dataclass
class _SpecLiveSession:
    """Mutable state tracked across ``--spec-live`` polls and resets."""

    history: deque[SpecLiveDelta] = field(default_factory=lambda: deque(maxlen=_HISTORY_LEN))
    prev_snap: MetricsSnapshot | None = None
    baseline_snap: MetricsSnapshot | None = None
    start_time: float = field(default_factory=time.time)
    poll_count: int = 0
    last_delta: SpecLiveDelta | None = None
    reset_flash_remaining: int = 0
    failed_polls: int = 0
    last_scrape_ok: float | None = None
    gen_tps_sum: float = 0.0
    gen_tps_count: int = 0
    gen_tps_peak: float = 0.0
    sticky_gen_tps: _StickyGauge = field(default_factory=_StickyGauge)
    sticky_prompt_tps: _StickyGauge = field(default_factory=_StickyGauge)
    sticky_prefix_cache_pct: _StickyGauge = field(default_factory=_StickyGauge)
    session_offset_accepted: float = 0.0
    session_offset_drafted: float = 0.0
    session_offset_drafts: float = 0.0
    session_offset_pos_acc: dict[int, float] = field(default_factory=dict)
    session_offset_pos_draft: dict[int, float] = field(default_factory=dict)
    rebaselined: bool = False

    def reset_sticky(self) -> None:
        self.sticky_gen_tps, self.sticky_prompt_tps, self.sticky_prefix_cache_pct = (
            _StickyGauge(),
            _StickyGauge(),
            _StickyGauge(),
        )

    def reset(self) -> None:
        self.history.clear()
        self.prev_snap = self.baseline_snap = self.last_delta = self.last_scrape_ok = None
        self.session_offset_accepted = self.session_offset_drafted = self.session_offset_drafts = (
            0.0
        )
        self.session_offset_pos_acc.clear()
        self.session_offset_pos_draft.clear()
        self.rebaselined = False
        self.start_time = time.time()
        self.poll_count = self.failed_polls = self.gen_tps_count = 0
        self.gen_tps_sum = self.gen_tps_peak = 0.0
        self.reset_sticky()
        self.reset_flash_remaining = 3

    def _rebase_on_restart(self, snap: MetricsSnapshot) -> None:
        if (prev := self.prev_snap) is None:
            return
        attrs = (
            "accepted_tokens",
            "draft_tokens",
            "num_drafts",
            "generation_tokens_total",
            "prompt_tokens_total",
            "llamacpp_predicted_tokens_total",
            "llamacpp_prompt_tokens_total",
        )
        if not any(getattr(snap, a) < getattr(prev, a) for a in attrs):
            return
        if (base := self.baseline_snap) is not None:
            self.session_offset_accepted += counter_delta(
                base.accepted_tokens, prev.accepted_tokens
            )
            self.session_offset_drafted += counter_delta(base.draft_tokens, prev.draft_tokens)
            self.session_offset_drafts += counter_delta(base.num_drafts, prev.num_drafts)
            for offsets, prev_map, base_map in (
                (
                    self.session_offset_pos_acc,
                    prev.per_position_counters,
                    base.per_position_counters,
                ),
                (
                    self.session_offset_pos_draft,
                    prev.per_position_drafted_counters,
                    base.per_position_drafted_counters,
                ),
            ):
                for pos, count in prev_map.items():
                    offsets[pos] = offsets.get(pos, 0.0) + counter_delta(
                        base_map.get(pos, 0.0), count
                    )
        self.baseline_snap = replace(
            snap,
            accepted_tokens=0.0,
            draft_tokens=0.0,
            num_drafts=0.0,
            llamacpp_accepted_tokens=0.0,
            llamacpp_draft_tokens=0.0,
            llamacpp_num_drafts=0.0,
            per_position_counters={},
            per_position_drafted_counters={},
        )
        self.rebaselined = True
        self.reset_sticky()

    def _apply_session_counters(self, snap: MetricsSnapshot, delta: SpecLiveDelta) -> None:
        base = self.baseline_snap
        if base is None or not (delta.counter_metrics_available and snap.has_counter_spec_decode):
            return
        s_acc = self.session_offset_accepted + counter_delta(
            base.accepted_tokens, snap.accepted_tokens
        )
        s_drf = self.session_offset_drafted + counter_delta(base.draft_tokens, snap.draft_tokens)
        s_cnt = self.session_offset_drafts + counter_delta(base.num_drafts, snap.num_drafts)
        if self.rebaselined:
            delta.total_accepted, delta.total_drafted, delta.total_drafts = (
                int(s_acc),
                int(s_drf),
                int(s_cnt),
            )
        delta.cumulative_acceptance_rate = (s_acc / s_drf) if s_drf > 0 else None
        if s_cnt > 0:
            delta.cumulative_acceptance_length = 1.0 + s_acc / s_cnt
            delta.cumulative_draft_window = s_drf / s_cnt
            delta.num_spec_tokens = round(s_drf / s_cnt)
        else:
            delta.cumulative_acceptance_length = delta.cumulative_draft_window = (
                delta.num_spec_tokens
            ) = None

        if snap.per_position_counters or self.session_offset_pos_acc:
            sess_acc_pos = {
                p: self.session_offset_pos_acc.get(p, 0.0)
                + counter_delta(
                    base.per_position_counters.get(p, 0.0), snap.per_position_counters.get(p, 0.0)
                )
                for p in set(self.session_offset_pos_acc) | set(snap.per_position_counters)
            }
            sess_drf_pos = {
                p: self.session_offset_pos_draft.get(p, 0.0)
                + counter_delta(
                    base.per_position_drafted_counters.get(p, 0.0),
                    snap.per_position_drafted_counters.get(p, 0.0),
                )
                for p in set(self.session_offset_pos_draft)
                | set(snap.per_position_drafted_counters)
            }
            delta.per_position_rates = (
                per_position_rates_from_counters(sess_acc_pos, sess_drf_pos, s_cnt)
                if s_cnt > 0 or any(v > 0 for v in sess_drf_pos.values())
                else {}
            )
        elif s_cnt == 0 and not snap.per_position_drafted_counters:
            delta.per_position_rates = {}

    def record_snapshot(
        self,
        snap: MetricsSnapshot | None,
        *,
        spec_method: str | None,
        server_spec_info: ServerSpecInfo | None,
    ) -> None:
        self.poll_count += 1
        had_outage = self.failed_polls > 0
        if snap is None:
            self.failed_polls += 1
        else:
            self.failed_polls = 0
            self.last_scrape_ok = time.time()

        if snap is not None and (snap.has_spec_decode or snap.has_llamacpp_metrics):
            self._rebase_on_restart(snap)
            if (
                had_outage
                and self.prev_snap is not None
                and (snap.timestamp - self.prev_snap.timestamp) > _ROLLING_WINDOW_S
            ):
                self.prev_snap = None
            if self.baseline_snap is None:
                self.baseline_snap = snap
            if self.prev_snap is not None:
                delta = compute_delta(self.prev_snap, snap)
                self._apply_session_counters(snap, delta)
                if spec_method is not None:
                    delta.spec_method = spec_method
                elif server_spec_info and server_spec_info.spec_method:
                    delta.spec_method = server_spec_info.spec_method
                self.history.append(delta)
                apply_rolling_rates(self.history, _ROLLING_WINDOW_S)
                if delta.generation_tps > 0:
                    self.gen_tps_sum += delta.generation_tps
                    self.gen_tps_count += 1
                    self.gen_tps_peak = max(self.gen_tps_peak, delta.generation_tps)
                now = snap.timestamp
                self.last_delta = replace(
                    delta,
                    generation_tps=self.sticky_gen_tps.apply(
                        delta.generation_tps, now, may_hold=delta.generation_tps_is_gauge
                    ),
                    prompt_tps=self.sticky_prompt_tps.apply(
                        delta.prompt_tps, now, may_hold=delta.prompt_tps_is_gauge
                    ),
                    prefix_cache_hit_pct=self.sticky_prefix_cache_pct.apply(
                        delta.prefix_cache_hit_pct, now, may_hold=True
                    ),
                )
            self.prev_snap = snap
        elif snap is not None:
            self.baseline_snap = self.baseline_snap or snap
            self.prev_snap = self.prev_snap or snap

        if self.reset_flash_remaining > 0:
            self.reset_flash_remaining -= 1

    def render(
        self,
        model_name: str,
        shown_endpoint: str,
        term_width: int,
        server_spec_info: ServerSpecInfo | None,
        poll_interval: float,
        *,
        force_flash: bool = False,
    ) -> RenderableType:
        return _build_dashboard(
            self.last_delta,
            self.history,
            self.start_time,
            model_name,
            shown_endpoint,
            self.poll_count,
            self.baseline_snap,
            term_width=term_width,
            server_spec_info=server_spec_info,
            reset_flash=force_flash or self.reset_flash_remaining > 0,
            poll_interval=poll_interval,
            failed_polls=self.failed_polls,
            last_scrape_age_s=(time.time() - self.last_scrape_ok if self.last_scrape_ok else None),
        )


def _print_session_summary(session: _SpecLiveSession) -> None:
    """Print the post-shutdown session summary to the restored normal terminal."""
    console = Console()
    console.print("\n  [bold bright_magenta]◆ spec-live[/] stopped.")
    if (last := session.last_delta) is not None and last.cumulative_acceptance_rate is not None:
        ar, tau = last.cumulative_acceptance_rate, last.cumulative_acceptance_length
        rolling = [
            d.rolling_acceptance_rate
            for d in session.history
            if d.rolling_acceptance_rate is not None
        ]
        avg_gen = session.gen_tps_sum / session.gen_tps_count if session.gen_tps_count else 0.0
        if not last.counter_metrics_available:
            s_acc = s_drf = "—"
        elif session.baseline_snap:
            s_acc = f"{int(counter_delta(session.baseline_snap.accepted_tokens, last.total_accepted)):,}"
            s_drf = (
                f"{int(counter_delta(session.baseline_snap.draft_tokens, last.total_drafted)):,}"
            )
        else:
            s_acc, s_drf = f"{last.total_accepted:,}", f"{last.total_drafted:,}"
        alpha_line: list[tuple[str, str]] = [
            ("  Session α:       ", "dim"),
            (f"{ar * 100:.1f}%", f"bold {_ar_color(ar)}"),
        ]
        if len(rolling) > 1:
            alpha_line.append(
                (
                    f"  ({_ROLLING_WINDOW_S:g}s window ranged {min(rolling) * 100:.0f}–{max(rolling) * 100:.0f}%)",
                    "dim",
                )
            )
        if tau is not None:
            alpha_line.extend([("  │  τ ", "dim"), (f"{tau:.2f}", "bold cyan")])
        console.print()
        console.print(
            Panel(
                Text.assemble(
                    ("  Duration:        ", "dim"),
                    (_format_uptime(time.time() - session.start_time), "bold"),
                    ("  │  ", "dim"),
                    (f"{session.poll_count} polls", "dim"),
                    ("\n", ""),
                    *alpha_line,
                    ("\n", ""),
                    ("  Avg Gen t/s:     ", "dim"),
                    (f"{avg_gen:.1f}", "bold bright_green"),
                    ("  ", ""),
                    ("peak ", "dim"),
                    (f"{session.gen_tps_peak:.1f}", "bold"),
                    ("\n", ""),
                    ("  Session tokens:  ", "dim"),
                    (s_acc, "bold"),
                    (" accepted  / ", "dim"),
                    (s_drf, "bold"),
                    (" drafted", "dim"),
                ),
                title="[bold]Session Summary[/]",
                border_style="bright_magenta",
                padding=(0, 1),
            )
        )
    console.print()


async def run_spec_live(
    base_url: str,
    *,
    api_key: str | None = None,
    metrics_url: str | None = None,
    model_name: str = "unknown",
    poll_interval: float = _POLL_INTERVAL,
    spec_method: str | None = None,
    redact_endpoint: bool = False,
) -> None:
    """Run the live speculative decoding monitor until Ctrl+C."""
    url, metrics_headers = metrics_request_target(base_url, metrics_url, api_key)
    shown_endpoint = redact_url(url) if redact_endpoint else url
    server_spec_info: ServerSpecInfo | None = None
    try:
        server_spec_info = await probe_server_spec_info(
            base_url, api_key=api_key, primary_model=model_name
        )
    except Exception:
        logger.debug("Server spec info probe failed — using Prometheus heuristics")

    session, stop_event = _SpecLiveSession(), asyncio.Event()
    signal_count, received_hup = 0, False
    poll_task: asyncio.Task[MetricsSnapshot | None] | None = None
    tty_restore: Callable[[], None] | None = None

    def _set_tty_restore(fn: Callable[[], None] | None) -> None:
        nonlocal tty_restore
        tty_restore = fn

    def _handle_signal(sig: signal.Signals) -> None:
        nonlocal received_hup, signal_count
        if hasattr(signal, "SIGHUP") and sig == signal.SIGHUP:
            received_hup = True
        signal_count += 1
        if signal_count >= 2:
            if tty_restore is not None:
                with contextlib.suppress(OSError, ValueError):
                    tty_restore()
            leave_alt_screen()
            logger.warning("Second termination signal received — forcing exit")
            os._exit(130)
        stop_event.set()
        if poll_task is not None:
            poll_task.cancel()

    loop = asyncio.get_event_loop()
    sigs: tuple[signal.Signals, ...] = (signal.SIGINT, signal.SIGTERM)
    if hasattr(signal, "SIGHUP"):
        sigs = (*sigs, signal.SIGHUP)
    attached = attach_signal_handlers(loop, sigs, _handle_signal)
    enter_alt_screen()
    try:
        console = Console()
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(10.0),
            limits=httpx.Limits(max_connections=5, max_keepalive_connections=2),
        ) as client:
            with Live(
                session.render(
                    model_name, shown_endpoint, console.width, server_spec_info, poll_interval
                ),
                console=console,
                refresh_per_second=2,
                transient=False,
                screen=False,
            ) as live:
                while not stop_event.is_set():
                    poll_task = asyncio.create_task(scrape_snapshot(client, url, metrics_headers))
                    try:
                        snap = await poll_task
                    except asyncio.CancelledError:
                        if stop_event.is_set():
                            break
                        raise
                    finally:
                        poll_task = None
                    session.record_snapshot(
                        snap, spec_method=spec_method, server_spec_info=server_spec_info
                    )
                    live.update(
                        session.render(
                            model_name,
                            shown_endpoint,
                            console.width,
                            server_spec_info,
                            poll_interval,
                        )
                    )
                    reset_pressed = await wait_for_poll_or_reset(
                        stop_event, poll_interval, set_tty_restore=_set_tty_restore
                    )
                    if stop_event.is_set():
                        break
                    if reset_pressed:
                        session.reset()
                        live.update(
                            session.render(
                                model_name,
                                shown_endpoint,
                                console.width,
                                server_spec_info,
                                poll_interval,
                                force_flash=True,
                            )
                        )
    except OSError:
        if not received_hup:
            raise
    finally:
        leave_alt_screen()
        remove_signal_handlers(loop, attached)

    if not received_hup:
        _print_session_summary(session)


__all__ = ["_build_dashboard", "run_spec_live"]
