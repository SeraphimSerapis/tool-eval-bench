"""The live monitor's actual work: deltas, sticky gauges, and the exit summary.

Every existing `run_spec_live` test scrapes `None`, so the loop body that
computes and renders a session was never exercised. That body is most of the
module, and it is what a user watching the dashboard is looking at.
"""

from __future__ import annotations

import asyncio
import signal
from collections import deque
from collections.abc import Callable
from io import StringIO
from typing import Any

import pytest
from rich.console import Console

from tests.conftest import requires_termios
from tool_eval_bench.cli import spec_live_display as display
from tool_eval_bench.cli.spec_live_display import _build_dashboard
from tool_eval_bench.runner.spec_live import (
    MetricsSnapshot,
    SpecLiveDelta,
    SpecTelemetryMode,
    _parse_snapshot,
    apply_rolling_rates,
    per_position_rates_from_counters,
)


class _CapturingLive:
    """The subset of Rich Live that `run_spec_live` uses, keeping every frame."""

    frames: list[Any] = []

    def __init__(self, renderable: Any, *args: Any, **kwargs: Any) -> None:
        type(self).frames = [renderable]

    def __enter__(self) -> _CapturingLive:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, renderable: Any) -> None:
        type(self).frames.append(renderable)


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch):
    """Run the monitor over a scripted series of scrapes and return what it drew.

    Unlike the shutdown tests, `_build_dashboard` is left real: the point here
    is to exercise the rendering, not to stub past it.
    """
    handlers: dict[signal.Signals, Callable[[], None]] = {}
    buffer = StringIO()

    monkeypatch.setattr(display, "Console", lambda *a, **k: Console(file=buffer, width=120))
    monkeypatch.setattr(display, "Live", _CapturingLive)

    async def no_probe(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(display, "probe_server_spec_info", no_probe)

    async def run(snapshots: list[MetricsSnapshot | None], **kwargs: Any):
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(
            loop,
            "add_signal_handler",
            lambda sig, fn, *a: handlers.__setitem__(sig, lambda: fn(*a)),
        )
        monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: True)
        remaining = list(snapshots)

        async def scrape(*args: Any, **kw: Any) -> MetricsSnapshot | None:
            if not remaining:
                handlers[signal.SIGINT]()
                return None
            return remaining.pop(0)

        monkeypatch.setattr(display, "scrape_snapshot", scrape)
        await asyncio.wait_for(
            display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=0.001, **kwargs),
            timeout=5.0,
        )
        return _CapturingLive.frames, buffer.getvalue()

    return run


def _vllm(timestamp: float, *, accepted: float, drafted: float, gen_tps: float) -> MetricsSnapshot:
    return MetricsSnapshot(
        timestamp=timestamp,
        accepted_tokens=accepted,
        draft_tokens=drafted,
        num_drafts=drafted / 4,
        generation_tps=gen_tps,
        prompt_tps=gen_tps * 3,
        gpu_cache_usage=0.42,
        running_reqs=2,
        spec_method="eagle",
        vllm_spec_metrics_present=True,
        spec_backend="vllm",
        per_position_rates={0: 0.9, 1: 0.6, 2: 0.3},
    )


@pytest.mark.asyncio
async def test_a_session_renders_a_frame_for_every_scrape(monitor) -> None:
    frames, _ = await monitor(
        [
            _vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0),
            _vllm(1001.0, accepted=180, drafted=300, gen_tps=45.0),
            _vllm(1002.0, accepted=260, drafted=400, gen_tps=50.0),
        ]
    )

    # One frame built before the loop, then one per scrape.
    assert len(frames) >= 4


@pytest.mark.asyncio
async def test_the_exit_summary_reports_the_session(monitor) -> None:
    _, output = await monitor(
        [
            _vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0),
            _vllm(1001.0, accepted=180, drafted=300, gen_tps=45.0),
        ]
    )

    assert "spec-live" in output and "stopped" in output
    assert "Duration" in output


@pytest.mark.asyncio
async def test_a_single_scrape_leaves_no_delta_to_summarise(monitor) -> None:
    """One snapshot cannot produce a rate, and must not divide by zero."""
    _, output = await monitor([_vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0)])

    assert "stopped" in output


@pytest.mark.asyncio
async def test_a_server_without_spec_metrics_still_renders(monitor) -> None:
    plain = MetricsSnapshot(timestamp=1000.0, generation_tps=30.0)

    frames, output = await monitor([plain, plain])

    assert frames
    assert "stopped" in output


@pytest.mark.asyncio
async def test_a_llamacpp_session_is_rendered(monitor) -> None:
    def snap(timestamp: float, accepted: float, drafted: float) -> MetricsSnapshot:
        return MetricsSnapshot(
            timestamp=timestamp,
            llamacpp_accepted_tokens=accepted,
            llamacpp_draft_tokens=drafted,
            llamacpp_num_drafts=drafted / 5,
            llamacpp_predicted_tokens_seconds=55.0,
            llamacpp_prompt_tokens_seconds=210.0,
            llamacpp_predicted_tokens_total=drafted,
            llamacpp_kv_cache_usage_ratio=0.3,
            llamacpp_metrics_present=True,
            llamacpp_spec_metrics_present=True,
            spec_backend="llamacpp",
        )

    frames, output = await monitor([snap(1000.0, 50, 100), snap(1001.0, 130, 200)])

    assert len(frames) >= 3
    assert "stopped" in output


@pytest.mark.asyncio
async def test_an_sglang_session_uses_its_gauges(monitor) -> None:
    def snap(timestamp: float, rate: float) -> MetricsSnapshot:
        return MetricsSnapshot(
            timestamp=timestamp,
            sglang_acceptance_rate=rate,
            sglang_acceptance_length=2.4,
            sglang_num_steps=1000,
            sglang_num_draft_tokens=4000,
            sglang_spec_metrics_present=True,
            generation_tps=60.0,
            spec_backend="sglang",
        )

    frames, output = await monitor([snap(1000.0, 0.7), snap(1001.0, 0.75)])

    assert len(frames) >= 3
    assert "stopped" in output


def _frame_text(frame: Any) -> str:
    out = StringIO()
    Console(file=out, width=120, no_color=True).print(frame)
    return out.getvalue()


@pytest.mark.asyncio
async def test_rolling_gauge_tracks_a_workload_change_while_session_alpha_pools(
    monitor,
) -> None:
    # 20 s apart: the first interval is high acceptance, then it collapses.
    frames, output = await monitor(
        [
            _vllm(1000.0, accepted=0, drafted=0, gen_tps=40.0),
            _vllm(1020.0, accepted=80, drafted=100, gen_tps=40.0),
            _vllm(1040.0, accepted=100, drafted=200, gen_tps=40.0),
            _vllm(1060.0, accepted=120, drafted=300, gen_tps=40.0),
        ]
    )
    last = _frame_text(frames[-1])
    assert "ACCEPTANCE RATE (30s)" in last
    assert "20.0%" in last  # rolling: the last two intervals
    assert "40.0%" in last  # session: 120 / 300
    assert "Session α:       40.0%" in output
    assert "30s window ranged 20–80%" in output
    assert "τ 2.60" in output  # 1 + 120 / 75 drafts


@pytest.mark.asyncio
async def test_a_dead_server_is_flagged_instead_of_freezing_quietly(monitor) -> None:
    frames, _ = await monitor(
        [
            _vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0),
            _vllm(1001.0, accepted=180, drafted=300, gen_tps=45.0),
            None,
            None,
        ]
    )
    # The scrape that stops the loop is cancelled before it renders, so the
    # final frame is the one after the second failure.
    last = _frame_text(frames[-1])
    assert "✗" in last
    assert "2 failed polls" in last
    assert "80.0%" in last  # session α 80/100 stays on screen, dated


@pytest.mark.asyncio
async def test_a_reset_after_activity_recovers(monitor) -> None:
    frames, _ = await monitor(
        [
            _vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0),
            None,
            _vllm(1002.0, accepted=180, drafted=300, gen_tps=45.0),
        ]
    )
    assert "1 failed polls" in _frame_text(frames[-2])
    healthy = _frame_text(frames[-1])
    assert "failed polls" not in healthy
    assert "✗" not in healthy


@pytest.mark.asyncio
async def test_a_zero_gauge_does_not_wipe_the_last_real_reading(monitor) -> None:
    """vLLM zeroes its gauges between its internal updates; the panel must not flicker.

    The sticky value is only established once a delta has carried a non-zero
    reading, so this needs three scrapes: two to produce that delta, and a
    third reporting zero.
    """
    zeroed = _vllm(1002.0, accepted=260, drafted=400, gen_tps=0.0)
    zeroed.gpu_cache_usage = 0.0

    frames, _ = await monitor(
        [
            _vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0),
            _vllm(1001.0, accepted=180, drafted=300, gen_tps=45.0),
            zeroed,
        ]
    )

    final = _render(frames[-1])
    gen_line = next(line for line in final.split("\n") if "Gen t/s" in line)
    assert "45" in gen_line, f"a zero reading wiped the last real one: {gen_line.strip()}"


def _render(frame: Any) -> str:
    buffer = StringIO()
    Console(file=buffer, width=140, no_color=True).print(frame)
    return buffer.getvalue()


def _grid_line(frame: Any, *labels: str) -> str:
    """The metrics-grid row holding every one of *labels*."""
    return next(line for line in _render(frame).split("\n") if all(lb in line for lb in labels))


@pytest.mark.asyncio
async def test_a_held_gauge_lapses_once_the_server_has_been_idle(monitor) -> None:
    """The sticky value bridges a refresh, not thirty seconds of silence."""
    snaps = [
        _vllm(1000.0, accepted=0, drafted=0, gen_tps=0.0),
        _vllm(1001.0, accepted=80, drafted=100, gen_tps=200.0),
    ]
    snaps += [_vllm(1002.0 + i, accepted=80, drafted=100, gen_tps=0.0) for i in range(30)]

    frames, _ = await monitor(snaps)

    gen_line = _grid_line(frames[-1], "Gen t/s", "Session α")
    assert "200.0" not in gen_line, gen_line.strip()
    assert "0.0" in gen_line


@pytest.mark.asyncio
async def test_a_counter_derived_idle_poll_is_not_held(monitor) -> None:
    """A zero token-counter delta means nothing was generated; showing the old rate lies."""

    def counted(timestamp: float, tokens: float) -> MetricsSnapshot:
        snap = _vllm(timestamp, accepted=tokens / 2, drafted=tokens, gen_tps=0.0)
        snap.generation_tokens_total = tokens
        return snap

    frames, _ = await monitor([counted(1000.0, 0), counted(1001.0, 150), counted(1002.0, 150)])

    assert "150.0" in _grid_line(frames[-2], "Gen t/s", "Session α")
    assert "150.0" not in _grid_line(frames[-1], "Gen t/s", "Session α")


@pytest.mark.asyncio
async def test_session_average_gen_tps_ignores_idle_polls(monitor) -> None:
    """Idle polls must not be averaged in at the last reading."""
    snaps = [
        _vllm(1000.0, accepted=0, drafted=0, gen_tps=0.0),
        _vllm(1001.0, accepted=80, drafted=100, gen_tps=200.0),
        _vllm(1002.0, accepted=160, drafted=200, gen_tps=200.0),
        _vllm(1003.0, accepted=170, drafted=220, gen_tps=20.0),
    ]
    snaps += [_vllm(1004.0 + i, accepted=170, drafted=220, gen_tps=0.0) for i in range(10)]

    frames, output = await monitor(snaps)

    # (200 + 200 + 20) / 3, the polls that generated tokens.
    assert "Avg Gen t/s:     140.0" in output
    assert "140.0" in _grid_line(frames[-1], "Avg Gen t/s")


@pytest.mark.asyncio
async def test_zero_acceptance_is_shown_as_zero_not_as_no_data(monitor) -> None:
    """Every draft rejected is a real 0%, so waste is 100%, not a dash."""
    frames, _ = await monitor(
        [_vllm(1000.0 + i, accepted=0, drafted=100.0 * i, gen_tps=30.0) for i in range(4)]
    )

    waste = _grid_line(frames[-1], "Waste Ratio").split("Waste Ratio")[1]
    assert "100.0%" in waste
    assert "0.0%" in _grid_line(frames[-1], "ACCEPTANCE RATE")


@pytest.mark.asyncio
async def test_zero_waste_is_coloured_as_good(monitor) -> None:
    """Every draft accepted: 0.0% waste must not take the no-data colour, red."""
    frames, _ = await monitor(
        [_vllm(1000.0 + i, accepted=100.0 * i, drafted=100.0 * i, gen_tps=30.0) for i in range(4)]
    )

    buffer = StringIO()
    Console(file=buffer, width=140, force_terminal=True, color_system="standard").print(frames[-1])
    line = next(row for row in buffer.getvalue().split("\n") if "Waste Ratio" in row)
    waste = line.split("Waste Ratio")[1]
    assert "0.0%" in waste
    assert "\x1b[1;92m" in waste  # bold bright_green
    assert "91m" not in waste  # no bright_red


@pytest.mark.asyncio
async def test_sglang_token_rates_are_unknown_not_zero(monitor) -> None:
    """SGLang exposes acceptance gauges but no token counters."""

    def snap(timestamp: float) -> MetricsSnapshot:
        return MetricsSnapshot(
            timestamp=timestamp,
            sglang_acceptance_rate=0.7,
            sglang_acceptance_length=3.1,
            sglang_spec_metrics_present=True,
            generation_tps=60.0,
            spec_backend="sglang",
        )

    frames, _ = await monitor([snap(1000.0), snap(1001.0), snap(1002.0)])

    rates = _grid_line(frames[-1], "Accepted t/s", "Drafted t/s").split("Waste Ratio")[0]
    accepted, drafted = rates.split("Drafted t/s")
    assert accepted.split("Accepted t/s")[1].split()[0] == "—"
    assert drafted.split()[0] == "—"
    assert "—" in _grid_line(frames[-1], "Avg Acc t/s")


class _FakeStdin:
    """A stdin with a real-looking descriptor; pytest's capture has none."""

    def __init__(self, char: str = "\x12") -> None:
        self._char = char

    def fileno(self) -> int:
        return 0

    def read(self, count: int) -> str:
        return self._char


@requires_termios
@pytest.mark.asyncio
async def test_ctrl_r_restarts_the_session_throughput_average(
    monitor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exit summary's gen t/s must not span a reset the user asked for."""
    import sys
    import termios
    import tty

    monkeypatch.setattr(sys, "stdin", _FakeStdin())
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(termios, "tcsetattr", lambda fd, when, old: None)
    monkeypatch.setattr(tty, "setcbreak", lambda fd: None)

    waits = 0

    def add_reader(fd: int, fn: Any, *args: Any) -> None:
        nonlocal waits
        waits += 1
        # Press Ctrl+R once, after the third frame; every other wait times out.
        if waits == 3:
            fn(*args)

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_reader", add_reader)
    monkeypatch.setattr(loop, "remove_reader", lambda fd: True)

    _, output = await monitor(
        [
            _vllm(1000.0, accepted=100, drafted=200, gen_tps=10.0),
            _vllm(1001.0, accepted=180, drafted=300, gen_tps=20.0),
            _vllm(1002.0, accepted=260, drafted=400, gen_tps=30.0),
            _vllm(1003.0, accepted=340, drafted=500, gen_tps=100.0),  # baseline after reset
            _vllm(1004.0, accepted=420, drafted=600, gen_tps=200.0),
        ]
    )
    assert "Avg Gen t/s:     200.0  peak 200.0" in output
    assert "Session tokens:  80 accepted  / 100 drafted" in output


@pytest.mark.asyncio
@pytest.mark.parametrize("redact", [True, False])
async def test_the_header_endpoint_honours_redact_url(monitor, redact: bool) -> None:
    frames, _ = await monitor(
        [_vllm(1000.0, accepted=100, drafted=200, gen_tps=40.0)], redact_endpoint=redact
    )

    shown = {_render(frame).count("127.0.0.1:8000") > 0 for frame in frames}
    assert shown == {not redact}
    if redact:
        assert all("http://***:8000/metrics" in _render(frame) for frame in frames)


@pytest.mark.asyncio
async def test_poll1_without_spec_preserves_poll2_session_delta_and_restart_offsets(
    monitor,
) -> None:
    # R4.6: Poll 1 has no spec decode metrics -> baseline_snap still anchors at 0.
    empty_snap = MetricsSnapshot(timestamp=1000.0)
    pre_restart_1 = _vllm(1001.0, accepted=40, drafted=80, gen_tps=50.0)
    pre_restart_2 = _vllm(1002.0, accepted=100, drafted=200, gen_tps=60.0)
    # R4.5: Server restarts (counters drop below prev_snap) -> session totals keep 100/200 + 20/40.
    post_restart = _vllm(1003.0, accepted=20, drafted=40, gen_tps=0.0)

    frames, output = await monitor([empty_snap, pre_restart_1, pre_restart_2, post_restart])
    assert "Session tokens:  120 accepted  / 240 drafted" in output
    # R4.9: Sticky gauge was cleared on restart so 0.0 gen_tps after restart does not hold 60.0.
    final_frame_text = _render(frames[-1])
    assert "120" in final_frame_text and "240" in final_frame_text
    assert "60.0 tok/s" not in final_frame_text


@pytest.mark.asyncio
async def test_outage_longer_than_rolling_window_preserves_prior_rolling_history(monitor) -> None:
    # R4.7: Failed poll + gap > _ROLLING_WINDOW_S resets prev_snap so rolling window stays intact.
    s1 = _vllm(1000.0, accepted=0, drafted=0, gen_tps=10.0)
    s2 = _vllm(1002.0, accepted=40, drafted=50, gen_tps=20.0)
    # Failed poll followed by > 30s recovery -> should not erase prior rolling delta.
    s3 = _vllm(1050.0, accepted=80, drafted=100, gen_tps=30.0)
    frames, _ = await monitor([s1, s2, None, s3])
    # Frame right after s3 recovery (before next delta) still retains s2 rolling AR (80.0%).
    assert "80.0%" in _render(frames[-1])


@pytest.mark.asyncio
async def test_flare_per_position_rates_kept_when_sess_drafts_zero(monitor) -> None:
    # R4.8: Flare reports per_position_drafted_counters without incrementing num_drafts.
    f0 = MetricsSnapshot(
        timestamp=1000.0,
        flare_spec_metrics_present=True,
        spec_backend="flare",
        accepted_tokens=0.0,
        draft_tokens=0.0,
        num_drafts=0.0,
        per_position_counters={0: 0.0},
        per_position_drafted_counters={0: 0.0},
    )
    f1 = MetricsSnapshot(
        timestamp=1001.0,
        flare_spec_metrics_present=True,
        spec_backend="flare",
        accepted_tokens=90.0,
        draft_tokens=100.0,
        num_drafts=0.0,
        per_position_counters={0: 90.0},
        per_position_drafted_counters={0: 100.0},
        per_position_rates={0: 0.9},
    )
    frames, _ = await monitor([f0, f1])
    assert "90%" in _render(frames[-1]) or "0.9" in _render(frames[-1])


@requires_termios
@pytest.mark.asyncio
async def test_ctrl_r_resets_failed_polls_and_renders_before_scraping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # R4.10: Ctrl+R clears failed_polls & updates Live immediately BEFORE next scrape.
    import sys
    import termios
    import tty

    monkeypatch.setattr(sys, "stdin", _FakeStdin())
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(termios, "tcsetattr", lambda fd, when, old: None)
    monkeypatch.setattr(tty, "setcbreak", lambda fd: None)

    handlers: dict[signal.Signals, Callable[[], None]] = {}
    frames: list[Any] = []

    class _RecordingLive:
        def __init__(self, renderable: Any, *args: Any, **kwargs: Any) -> None:
            frames.append(("init", renderable))

        def __enter__(self) -> _RecordingLive:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def update(self, renderable: Any) -> None:
            frames.append(("update", renderable))

    monkeypatch.setattr(display, "Console", lambda *a, **k: Console(file=StringIO(), width=120))
    monkeypatch.setattr(display, "Live", _RecordingLive)

    async def no_probe(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(display, "probe_server_spec_info", no_probe)
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        loop, "add_signal_handler", lambda sig, fn, *a: handlers.__setitem__(sig, lambda: fn(*a))
    )
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: True)

    waits = 0
    scrapes = 0
    seen_reset_frame_before_poll4 = False
    saw_failed_before_reset = False

    async def scrape(*args: Any, **kwargs: Any) -> MetricsSnapshot | None:
        nonlocal scrapes, seen_reset_frame_before_poll4, saw_failed_before_reset
        scrapes += 1
        if scrapes == 1:
            return _vllm(1000.0, accepted=10, drafted=20, gen_tps=40.0)
        if scrapes == 2:
            return _vllm(1001.0, accepted=30, drafted=60, gen_tps=50.0)
        if scrapes == 4:
            # Frame right before reset (index -2) showed failed poll; frame from
            # Ctrl+R update (index -1) cleared failed_polls and reset poll count to 0.
            prev_rendered = _render(frames[-2][1])
            reset_rendered = _render(frames[-1][1])
            saw_failed_before_reset = "1 failed polls" in prev_rendered
            seen_reset_frame_before_poll4 = (
                "failed polls" not in reset_rendered and "📡 0" in reset_rendered
            )
            handlers[signal.SIGINT]()
            return None
        return None  # failed poll on scrape 3 so failed_polls == 1 before Ctrl+R

    def add_reader(fd: int, fn: Any, *args: Any) -> None:
        nonlocal waits
        waits += 1
        if waits == 3:
            fn(*args)

    monkeypatch.setattr(loop, "add_reader", add_reader)
    monkeypatch.setattr(loop, "remove_reader", lambda fd: True)

    monkeypatch.setattr(display, "scrape_snapshot", scrape)
    await asyncio.wait_for(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=0.001),
        timeout=5.0,
    )
    assert saw_failed_before_reset is True
    assert seen_reset_frame_before_poll4 is True


# ---------------------------------------------------------------------------
# Rolling-window rates, per-position denominators, and dashboard health
# (folded from test_spec_live_rolling.py)
# ---------------------------------------------------------------------------


def _delta(accepted: float, drafted: float, drafts: float, elapsed: float = 10.0) -> SpecLiveDelta:
    return SpecLiveDelta(
        elapsed_s=elapsed,
        delta_accepted=accepted,
        delta_drafted=drafted,
        delta_drafts=drafts,
        had_activity=drafted > 0,
    )


def test_rolling_window_pools_only_recent_intervals() -> None:
    history = deque(
        [
            _delta(80, 100, 25),
            _delta(80, 100, 25),
            _delta(10, 100, 25),
            _delta(10, 100, 25),
            _delta(10, 100, 25),
        ]
    )
    apply_rolling_rates(history, window_s=30.0)
    latest = history[-1]
    assert latest.rolling_acceptance_rate == pytest.approx(0.1)
    assert latest.rolling_acceptance_length == pytest.approx(1.0 + 30 / 75)
    assert latest.rolling_draft_window == pytest.approx(4.0)
    assert history[0].rolling_acceptance_rate is None


def test_rolling_window_spans_idle_polls_and_stays_none_without_drafts() -> None:
    history = deque([_delta(50, 100, 25, elapsed=1.0)] + [_delta(0, 0, 0, elapsed=1.0)] * 5)
    apply_rolling_rates(history, window_s=30.0)
    assert history[-1].rolling_acceptance_rate == pytest.approx(0.5)

    idle = deque([_delta(0, 0, 0)] * 3)
    apply_rolling_rates(idle, window_s=30.0)
    assert idle[-1].rolling_acceptance_rate is None
    assert idle[-1].rolling_acceptance_length is None

    apply_rolling_rates(deque(), window_s=30.0)


def test_rolling_window_leaves_gauge_backends_alone() -> None:
    sglang = _delta(50, 100, 25)
    sglang.telemetry_mode = SpecTelemetryMode.SGLANG_GAUGES
    history = deque([sglang])
    apply_rolling_rates(history, window_s=30.0)
    assert sglang.rolling_acceptance_rate is None


def test_drafted_per_pos_counter_is_the_denominator_when_present() -> None:
    accepted = {0: 90.0, 1: 40.0, 2: 5.0}
    drafted = {0: 100.0, 1: 50.0, 2: 10.0}
    assert per_position_rates_from_counters(accepted, drafted, 100.0) == pytest.approx(
        {0: 0.9, 1: 0.8, 2: 0.5}
    )
    assert per_position_rates_from_counters(accepted, {}, 100.0) == pytest.approx(
        {0: 0.9, 1: 0.4, 2: 0.05}
    )
    assert per_position_rates_from_counters({0: 1.0}, {0: 0.0}, 5.0) == {}


def test_parse_snapshot_reads_drafted_per_pos_counters() -> None:
    text = """\
vllm:spec_decode_num_drafts_total{engine="0"} 100.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 150.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 95.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 90.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 5.0
vllm:spec_decode_num_accepted_tokens_per_pos_created{engine="0",position="0"} 1.7e+09
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",position="0"} 100.0
vllm:spec_decode_num_draft_tokens_per_pos_total{engine="0",position="1"} 50.0
vllm:spec_decode_num_draft_tokens_per_pos_created{engine="0",position="0"} 1.7e+09
"""
    snap = _parse_snapshot(text)
    assert snap.per_position_drafted_counters == {0: 100.0, 1: 50.0}
    assert snap.draft_tokens == 150.0
    assert snap.per_position_rates == pytest.approx({0: 0.9, 1: 0.1})


def test_gauge_and_grid_show_rolling_and_session_separately() -> None:
    delta = SpecLiveDelta(
        elapsed_s=1.0,
        had_activity=True,
        cumulative_acceptance_rate=0.4,
        cumulative_acceptance_length=2.6,
        cumulative_draft_window=4.0,
        rolling_acceptance_rate=0.2,
        rolling_acceptance_length=1.8,
        generation_tps=50.0,
    )
    text = _render(
        _build_dashboard(delta, deque([delta]), 0.0, "m", "http://x/metrics", 1, poll_interval=5.0)
    )
    assert "ACCEPTANCE RATE (30s)" in text
    assert "20.0%" in text
    assert "Session α" in text and "40.0%" in text
    assert "τ (30s)" in text and "1.80" in text
    assert "Session Averages" in text
    assert "Refreshing every 5s" in text
    assert "60 polls · 05:00" in text


def test_gauge_falls_back_to_session_without_a_rolling_value() -> None:
    delta = SpecLiveDelta(cumulative_acceptance_rate=0.4, generation_tps=50.0)
    text = _render(_build_dashboard(delta, deque([delta]), 0.0, "m", "http://x/metrics", 1))
    assert "ACCEPTANCE RATE  " in text and "(30s)" not in text.split("Session α")[0]
    assert "40.0%" in text


def test_failed_polls_turn_the_header_red_and_date_the_data() -> None:
    delta = SpecLiveDelta(cumulative_acceptance_rate=0.4, generation_tps=50.0)
    text = _render(
        _build_dashboard(
            delta,
            deque([delta]),
            0.0,
            "m",
            "http://x/metrics",
            7,
            failed_polls=3,
            last_scrape_age_s=42.0,
        )
    )
    assert "✗" in text
    assert "3 failed polls, data 00:42 old" in text
    waiting = _render(
        _build_dashboard(None, deque(), 0.0, "m", "http://x/metrics", 2, failed_polls=2)
    )
    assert "2 failed polls" in waiting and "Connecting to" in waiting


# ---------------------------------------------------------------------------
# Graceful shutdown & TTY lifecycle (folded from test_spec_live_shutdown.py)
# ---------------------------------------------------------------------------


class DummyConsole:
    """Small stand-in for Rich Console used by the live monitor."""

    width = 100

    def print(self, *args: Any, **kwargs: Any) -> None:
        return None


class DummyLive:
    """Context manager matching the subset of Rich Live used by run_spec_live."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.updates: list[Any] = []

    def __enter__(self) -> DummyLive:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def update(self, renderable: Any) -> None:
        self.updates.append(renderable)


def install_spec_live_harness(monkeypatch: pytest.MonkeyPatch):
    """Patch terminal/Rich dependencies and capture production signal handlers."""
    loop = asyncio.get_running_loop()
    handlers: dict[signal.Signals, Callable[[], None]] = {}
    removed: list[signal.Signals] = []

    def add_signal_handler(sig: signal.Signals, handler: Callable[..., None], *args: Any) -> None:
        handlers[sig] = lambda: handler(*args)

    def remove_signal_handler(sig: signal.Signals) -> bool:
        removed.append(sig)
        return True

    async def probe_server_spec_info(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(loop, "add_signal_handler", add_signal_handler)
    monkeypatch.setattr(loop, "remove_signal_handler", remove_signal_handler)
    monkeypatch.setattr(display, "Console", DummyConsole)
    monkeypatch.setattr(display, "Live", DummyLive)
    monkeypatch.setattr(display, "_build_dashboard", lambda *args, **kwargs: "dashboard")
    monkeypatch.setattr(display, "probe_server_spec_info", probe_server_spec_info)
    return handlers, removed


@pytest.mark.asyncio
async def test_signal_handlers_include_sighup_and_are_removed(monkeypatch):
    """Production run_spec_live must wire SIGHUP and detach handlers on exit."""
    handlers, removed = install_spec_live_harness(monkeypatch)
    scrape_started = asyncio.Event()

    async def scrape_snapshot(*args: Any, **kwargs: Any) -> None:
        scrape_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(display, "scrape_snapshot", scrape_snapshot)

    task = asyncio.create_task(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=0.01)
    )
    await asyncio.wait_for(scrape_started.wait(), timeout=1.0)

    assert signal.SIGINT in handlers
    assert signal.SIGTERM in handlers
    if hasattr(signal, "SIGHUP"):
        assert signal.SIGHUP in handlers
        handlers[signal.SIGHUP]()
    else:
        handlers[signal.SIGTERM]()

    await asyncio.wait_for(task, timeout=1.0)
    assert set(removed) == set(handlers)


@pytest.mark.asyncio
async def test_first_signal_cancels_hung_scrape_and_exits(monkeypatch):
    """A single Ctrl+C must cancel the in-flight scrape and exit gracefully."""
    handlers, _removed = install_spec_live_harness(monkeypatch)
    scrape_started = asyncio.Event()
    scrape_cancelled = asyncio.Event()

    async def scrape_snapshot(*args: Any, **kwargs: Any) -> None:
        scrape_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            scrape_cancelled.set()
            raise

    monkeypatch.setattr(display, "scrape_snapshot", scrape_snapshot)

    task = asyncio.create_task(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=30.0)
    )
    await asyncio.wait_for(scrape_started.wait(), timeout=1.0)

    handlers[signal.SIGINT]()
    await asyncio.wait_for(scrape_cancelled.wait(), timeout=1.0)
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_second_signal_forces_nonzero_exit(monkeypatch):
    """A second termination signal must use the production os._exit path."""
    handlers, _removed = install_spec_live_harness(monkeypatch)
    scrape_started = asyncio.Event()
    exit_codes: list[int] = []

    async def scrape_snapshot(*args: Any, **kwargs: Any) -> None:
        scrape_started.set()
        await asyncio.Event().wait()

    def fake_exit(code: int) -> None:
        exit_codes.append(code)

    monkeypatch.setattr(display, "scrape_snapshot", scrape_snapshot)
    monkeypatch.setattr(display.os, "_exit", fake_exit)

    task = asyncio.create_task(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=30.0)
    )
    await asyncio.wait_for(scrape_started.wait(), timeout=1.0)

    handlers[signal.SIGINT]()
    handlers[signal.SIGINT]()

    assert exit_codes == [130]
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
@requires_termios
async def test_signal_during_idle_wait_exits_promptly(monkeypatch):
    """A signal arriving during the idle poll wait unblocks promptly without waiting."""
    handlers, _removed = install_spec_live_harness(monkeypatch)

    import sys as _sys
    import termios as termios_mod
    import tty as tty_mod

    monkeypatch.setattr(_sys.stdin, "fileno", lambda: 99)
    monkeypatch.setattr(termios_mod, "tcgetattr", lambda fd: [0] * 7)
    monkeypatch.setattr(termios_mod, "tcsetattr", lambda *a, **k: None)
    monkeypatch.setattr(tty_mod, "setcbreak", lambda fd: None)

    loop = asyncio.get_running_loop()
    reader_added = asyncio.Event()
    monkeypatch.setattr(loop, "add_reader", lambda fd, cb: reader_added.set())
    monkeypatch.setattr(loop, "remove_reader", lambda fd: None)

    scrape_calls = 0

    async def scrape_snapshot(*args: Any, **kwargs: Any) -> None:
        nonlocal scrape_calls
        scrape_calls += 1
        return None

    monkeypatch.setattr(display, "scrape_snapshot", scrape_snapshot)

    task = asyncio.create_task(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=30.0)
    )
    await asyncio.wait_for(reader_added.wait(), timeout=1.0)
    assert scrape_calls >= 1

    loop.call_soon(handlers[signal.SIGINT])
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.asyncio
async def test_sighup_suppresses_terminal_summary(monkeypatch):
    """On SIGHUP run_spec_live skips the post-shutdown summary on a closed terminal."""
    if not hasattr(signal, "SIGHUP"):
        pytest.skip("SIGHUP not available on this platform")

    handlers, _removed = install_spec_live_harness(monkeypatch)
    prints: list[Any] = []

    class CountingConsole(DummyConsole):
        def print(self, *args: Any, **kwargs: Any) -> None:
            prints.append(args)

    monkeypatch.setattr(display, "Console", CountingConsole)
    scrape_started = asyncio.Event()

    async def scrape_snapshot(*args: Any, **kwargs: Any) -> None:
        scrape_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(display, "scrape_snapshot", scrape_snapshot)

    task = asyncio.create_task(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=30.0)
    )
    await asyncio.wait_for(scrape_started.wait(), timeout=1.0)

    handlers[signal.SIGHUP]()
    await asyncio.wait_for(task, timeout=1.0)
    assert prints == [], "SIGHUP path must not print a summary to a dead terminal"


@requires_termios
@pytest.mark.asyncio
async def test_stdin_eof_removes_reader_and_ignores_non_ctrl_r(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import termios
    import tty

    class _SeqStdin:
        def __init__(self, chars: list[str]) -> None:
            self._chars = list(chars)

        def fileno(self) -> int:
            return 0

        def read(self, count: int) -> str:
            return self._chars.pop(0) if self._chars else ""

    monkeypatch.setattr(termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(termios, "tcsetattr", lambda fd, when, old: None)
    monkeypatch.setattr(tty, "setcbreak", lambda fd: None)

    loop = asyncio.get_running_loop()
    handlers, _ = install_spec_live_harness(monkeypatch)
    monkeypatch.setattr(sys, "stdin", _SeqStdin(["a", ""]))
    removed_readers: list[int] = []

    def add_reader_seq(fd: int, fn: Any, *a: Any) -> None:
        fn(*a)
        fn(*a)

    monkeypatch.setattr(loop, "add_reader", add_reader_seq)
    monkeypatch.setattr(loop, "remove_reader", lambda fd: removed_readers.append(fd) or True)

    scrapes = 0

    async def scrape_once(*args: Any, **kwargs: Any) -> None:
        nonlocal scrapes
        scrapes += 1
        if scrapes >= 2:
            handlers[signal.SIGINT]()
        return None

    monkeypatch.setattr(display, "scrape_snapshot", scrape_once)
    await asyncio.wait_for(
        display.run_spec_live("http://127.0.0.1:8000/v1", poll_interval=0.01),
        timeout=2.0,
    )
    assert scrapes == 2
    assert 0 in removed_readers


def test_spec_live_phase_outage_sticky_reset_and_session_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = display._SpecLiveSession()
    assert session.phase is display.SpecLivePhase.CONNECTING
    assert session.baseline_snap is None and session.rebaselined is False
    assert (
        session.session_offset_accepted,
        session.session_offset_drafted,
        session.session_offset_drafts,
    ) == (0.0, 0.0, 0.0)
    assert session.session_offset_pos_acc == {} and session.session_offset_pos_draft == {}
    assert session.session_totals() is None

    # Failed poll while connecting stays CONNECTING.
    session.record_snapshot(None, spec_method=None, server_spec_info=None)
    assert session.phase is display.SpecLivePhase.CONNECTING

    # Non-spec poll primes the baseline at zero (R4.6), then spec poll goes ACTIVE.
    session.record_snapshot(
        MetricsSnapshot(timestamp=1000.0), spec_method=None, server_spec_info=None
    )
    assert session.phase is display.SpecLivePhase.PRIMING
    session.record_snapshot(
        _vllm(1001.0, accepted=40, drafted=80, gen_tps=55.0),
        spec_method=None,
        server_spec_info=None,
    )
    assert session.phase is display.SpecLivePhase.ACTIVE
    assert session.sticky_gen_tps.value == pytest.approx(55.0)

    # Failed poll moves to STALE; long outage resets prev_snap and clears sticky gauges.
    session.record_snapshot(None, spec_method=None, server_spec_info=None)
    assert session.phase is display.SpecLivePhase.STALE
    session.record_snapshot(
        _vllm(1050.0, accepted=80, drafted=160, gen_tps=0.0),
        spec_method=None,
        server_spec_info=None,
    )
    assert session.phase is display.SpecLivePhase.PRIMING
    assert session.sticky_gen_tps.value == 0.0 and session.sticky_gen_tps.seen_at is None

    # Reset restores CONNECTING and arms a 3-tick flash banner.
    session.reset()
    assert session.phase is display.SpecLivePhase.CONNECTING and session.reset_flash is not None
    assert session.reset_flash.ticks_left == 3
    for remaining in (2, 1):
        session.record_snapshot(None, spec_method=None, server_spec_info=None)
        assert session.reset_flash is not None and session.reset_flash.ticks_left == remaining
    session.record_snapshot(None, spec_method=None, server_spec_info=None)
    assert session.reset_flash is None

    # _print_session_summary reads session.session_totals() even when base counters are non-zero.
    custom = display._SpecLiveSession()
    base_snap = _vllm(2000.0, accepted=100, drafted=200, gen_tps=40.0)
    curr_snap = _vllm(2002.0, accepted=130, drafted=250, gen_tps=50.0)
    custom.baseline = display.CounterBaseline(
        base=base_snap,
        accepted_offset=10.0,
        drafted_offset=20.0,
        drafts_offset=5.0,
        rebaselined=True,
    )
    custom.prev_snap = curr_snap
    custom.last_delta = SpecLiveDelta(
        cumulative_acceptance_rate=0.5,
        cumulative_acceptance_length=2.0,
        total_accepted=9999,
        total_drafted=9999,
    )
    buf = StringIO()
    monkeypatch.setattr(display, "Console", lambda *a, **k: Console(file=buf, width=120))
    display._print_session_summary(custom)
    assert "40 accepted  / 70 drafted" in buf.getvalue()


@requires_termios
@pytest.mark.asyncio
async def test_live_shutdown_state_and_reader_add_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import termios
    import tty

    from tool_eval_bench.cli._live_tty import (
        LiveShutdownState,
        _ShutdownPhase,
        wait_for_poll_or_reset,
    )

    state = LiveShutdownState()
    assert state.phase is _ShutdownPhase.RUNNING and not state.stop_event.is_set()
    assert state.request_stop(signal.SIGINT) is _ShutdownPhase.STOPPING
    assert state.stop_event.is_set()
    assert state.request_stop(signal.SIGTERM) is _ShutdownPhase.FORCE_EXIT
    if hasattr(signal, "SIGHUP"):
        assert state.request_stop(signal.SIGHUP) is _ShutdownPhase.FORCE_EXIT
        assert state.received_hup is True

    monkeypatch.setattr(sys, "stdin", _FakeStdin())
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(termios, "tcsetattr", lambda fd, when, old: None)
    monkeypatch.setattr(tty, "setcbreak", lambda fd: None)
    loop = asyncio.get_running_loop()
    removed: list[int] = []
    monkeypatch.setattr(
        loop, "add_reader", lambda fd, fn, *a: (_ for _ in ()).throw(OSError("bad fd"))
    )
    monkeypatch.setattr(loop, "remove_reader", lambda fd: removed.append(fd))
    with pytest.raises(OSError, match="bad fd"):
        await wait_for_poll_or_reset(asyncio.Event(), 0.01)
    assert removed == []
