"""Live decision-model monitor: rolling stats, server load, dashboard, and run loop."""

from __future__ import annotations

import asyncio
import signal
import sys
from collections.abc import Callable, Mapping
from io import StringIO
from typing import Any

import httpx
import pytest
from rich.console import Console

from tests.test_decision_typed import (
    FakeTypedBackend,
    _hand_case,
    _right_on_yes_no_only,
)
from tool_eval_bench.cli import decision_live_display as display
from tool_eval_bench.cli import dispatch, helpers
from tool_eval_bench.cli.command_registry import commands_schema
from tool_eval_bench.cli.legacy_parser import make_parser
from tool_eval_bench.cli.parser import parse_cli_args
from tool_eval_bench.domain.decision import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionBackend,
    DecisionQuestion,
    DecisionResult,
    DecisionState,
    DecisionUnsupportedError,
    ScoreAnswer,
    ScoreQuestion,
    YesNoAnswer,
    YesNoQuestion,
)
from tool_eval_bench.plugins.decision import live
from tool_eval_bench.plugins.decision.live import (
    HISTOGRAM_BINS,
    LATENCY_WINDOW,
    CaseProbe,
    LiveStats,
    LoadTrend,
    ProbeEvent,
    ServerLoad,
    canary_cases,
    parse_server_load,
    probe_once,
    scrape_server_load,
)
from tool_eval_bench.plugins.decision.typed_decisions import (
    DatasetIntegrityError,
    GoldAnswer,
    load_cases,
)


def _event(**overrides: Any) -> ProbeEvent:
    defaults: dict[str, Any] = {
        "decision_id": "customer_service_000001/category",
        "question": "category",
        "question_type": "choice",
        "gold": "billing",
        "predicted": "billing",
        "correct": True,
        "confidence": 0.9,
        "brier": 0.02,
    }
    return ProbeEvent(**{**defaults, **overrides})


def _probe(*events: ProbeEvent, **overrides: Any) -> CaseProbe:
    defaults: dict[str, Any] = {
        "case_id": "customer_service_000001",
        "state": '{"thread": ["charged twice"]}',
        "decisions": events or (_event(),),
        "latency_ms": 20.0,
        "input_tokens": 40,
    }
    return CaseProbe(**{**defaults, **overrides})


LLAMA_METRICS = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
llamacpp:prompt_tokens_total 16279
llamacpp:n_decode_total 250
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
llamacpp:n_busy_slots_per_decode 1
"""


@pytest.mark.asyncio
async def test_canary_and_probe_once() -> None:
    cases = load_cases()
    gen = canary_cases()
    first = [next(gen).id for _ in range(len(cases))]
    assert sorted(first) == sorted(c.id for c in cases) and first == [
        next(gen).id for _ in range(len(cases))
    ]
    ten = [c.id for _, c in zip(range(10), canary_cases(), strict=False)]
    assert ten == [c.id for _, c in zip(range(10), canary_cases(), strict=False)]
    assert len({i.rsplit("_", 1)[0] for i in ten}) > 1
    exp = canary_cases([_hand_case("a1", "alpha"), _hand_case("b1", "beta")])
    assert sorted(next(exp).id for _ in range(2)) == ["a1", "b1"]

    case = _hand_case("a1", "alpha")
    backend = FakeTypedBackend([case], _right_on_yes_no_only)
    probe = await probe_once(
        backend, case, model="m", base_url="u", api_key=None, timeout_seconds=1.0
    )
    assert backend.calls == 1 and probe.case_id == "a1" and probe.correct == 1
    assert [d.decision_id for d in probe.decisions] == ["a1/flag", "a1/pick", "a1/level"]
    assert [d.question_type for d in probe.decisions] == ["noul", "choice", "score"]
    assert [d.correct for d in probe.decisions] == [True, False, False]
    assert (probe.latency_ms, probe.input_tokens, probe.state) == (40.0, 100, '{"id": "a1"}')
    flag, pick, level = probe.decisions
    assert flag.brier == pytest.approx(0.02) and pick.gold == "b" and pick.predicted == "a"
    assert pick.confident_mistake and level.confident_mistake and not flag.confident_mistake


def test_live_stats_aggregation_window_histogram_and_reset() -> None:
    empty = LiveStats()
    assert (
        empty.rolling_accuracy,
        empty.rolling_ece,
        empty.rolling_brier,
        empty.session_accuracy,
    ) == (0.0, 0.0, 0.0, 0.0)
    assert empty.type_accuracy() == {} and empty.latency_percentiles() == (0.0, 0.0)

    s = LiveStats()
    miss = _event(decision_id="c/urgency", question="urgency", question_type="score", correct=False)
    p = _probe(_event(), _event(question_type="noul"), miss)
    s.record(p)
    assert (s.probes, s.total, s.correct) == (1, 3, 2) and s.session_accuracy == pytest.approx(
        2 / 3
    )
    assert list(s.type_accuracy().items()) == [("noul", 1.0), ("choice", 1.0), ("score", 0.0)]
    assert s.last_miss is miss and s.last_probe is p

    s_lat = LiveStats()
    s_lat.record(_probe(_event(), _event(), latency_ms=10.0, input_tokens=900))
    s_lat.record(_probe(_event(), _event(), latency_ms=30.0, input_tokens=800))
    assert s_lat.input_tokens == 1700 and s_lat.latency_percentiles() == (20.0, pytest.approx(29.0))
    assert list(s_lat.latency_trend) == [10.0, 30.0] and len(s_lat.accuracy_trend) == 2

    s_brier = LiveStats()
    s_brier.record(_probe(_event(brier=0.1), _event(brier=0.3)))
    assert s_brier.rolling_brier == pytest.approx(0.2)

    s_cm = LiveStats()
    s_cm.record(
        _probe(_event(correct=False, confidence=0.89), _event(correct=True, confidence=0.99))
    )
    assert s_cm.confident_mistakes == 0
    s_cm.record(_probe(_event(correct=False, confidence=0.9)))
    assert s_cm.confident_mistakes == 1

    s_win = LiveStats(window=3)
    s_win.record(_probe(*[_event(correct=False, confidence=0.5)] * 3))
    s_win.record(_probe(*[_event(correct=True, confidence=0.5)] * 3))
    assert (s_win.rolling_accuracy, s_win.session_accuracy, s_win.total) == (1.0, 0.5, 6)

    s_ece = LiveStats()
    s_ece.record(
        _probe(*(_event(correct=ok, confidence=0.95) for ok in (True, True, False, False)))
    )
    assert s_ece.rolling_ece == pytest.approx(0.45) and s_ece.rolling_confidence == pytest.approx(
        0.95
    )

    s_hist = LiveStats()
    s_hist.record(_probe(_event(confidence=1.0), _event(confidence=0.05)))
    c1 = s_hist.confidence_histogram()
    assert len(c1) == HISTOGRAM_BINS and (c1[0], c1[-1], sum(c1)) == (1, 1, 2)

    s_clamp = LiveStats()
    s_clamp.record(
        _probe(
            _event(confidence=-0.2),
            _event(confidence=float("nan")),
            _event(confidence=float("inf")),
            _event(confidence=1.5),
        )
    )
    c2 = s_clamp.confidence_histogram()
    assert (c2[0], c2[-1], sum(c2)) == (3, 1, 4)

    s_bound = LiveStats(window=7)
    for _ in range(200):
        s_bound.record(_probe())
    assert len(s_bound.accuracy_trend) == len(s_bound.ece_trend) == 60
    s_bound.record_error("TimeoutError: slow")
    assert s_bound.errors == 1 and s_bound.last_error == "TimeoutError: slow"
    s_bound.record(_probe())
    assert s_bound.errors == 1 and s_bound.last_error is None
    s_bound.record_error("ConnectError: dropped")
    s_bound.reset()
    assert (
        s_bound.total,
        s_bound.probes,
        s_bound.errors,
        s_bound.confident_mistakes,
        s_bound.input_tokens,
    ) == (0, 0, 0, 0, 0)
    assert (s_bound.last_probe, s_bound.last_miss, s_bound.last_error, s_bound.window) == (
        None,
        None,
        None,
        7,
    ) and not s_bound.events
    assert (s_bound.events.maxlen, s_bound.latencies.maxlen) == (7, LATENCY_WINDOW)


@pytest.mark.asyncio
async def test_server_load_parsing_trends_and_scraping() -> None:
    assert parse_server_load(LLAMA_METRICS, at=5.0) == ServerLoad(
        at=5.0, prompt_tokens=16279, decodes=250, processing=1, deferred=2, busy_slots=1
    )
    assert (
        parse_server_load("vllm:num_requests_running 3\n") is None and parse_server_load("") is None
    )
    opt = parse_server_load("llamacpp:n_decode_total 9\n", at=1.0)
    assert opt is not None and (opt.processing, opt.prompt_tokens) == (0, 0)

    labelled = live.parse_server_load(
        'llamacpp:requests_processing{slot="0"} 3\nllamacpp:requests_deferred{slot="0"} 1\n'
        'llamacpp:n_busy_slots_per_decode{slot="0"} 2\nllamacpp:prompt_tokens_total{slot="0"} NaN\n'
        'llamacpp:prompt_tokens_total{slot="0"} inf\nllamacpp:n_decode_total{slot="0"} 120\n'
    )
    assert labelled is not None and (
        labelled.processing,
        labelled.deferred,
        labelled.busy_slots,
        labelled.prompt_tokens,
        labelled.decodes,
    ) == (3, 1, 2, 0, 120)

    # Quoted closing braces, escaped quotes, leading whitespace, and NaN/inf before finite sample.
    tricky = live.parse_server_load(
        '   llamacpp:prompt_tokens_total{model="foo{bar}"} NaN\n'
        '   llamacpp:prompt_tokens_total{model="foo\\"}\\"bar"} 512\n'
        '   llamacpp:n_decode_total{model="a}b"} inf\n'
        '   llamacpp:n_decode_total{model="a}b"} 42 \n'
        '  llamacpp:requests_processing{note="x}y"} 2\n',
        at=7.0,
    )
    assert tricky == ServerLoad(
        at=7.0, prompt_tokens=512.0, decodes=42.0, processing=2.0, deferred=0.0, busy_slots=0.0
    )

    trend = LoadTrend()
    trend.update(ServerLoad(10.0, 1000, 100, 0, 0, 0))
    assert not trend.requests_per_s
    trend.update(ServerLoad(12.0, 1500, 120, 1, 0, 1))
    assert list(trend.requests_per_s) == [10.0] and list(trend.input_tokens_per_s) == [250.0]
    assert trend.latest is not None and trend.latest.processing == 1

    reset_trend = LoadTrend()
    reset_trend.update(ServerLoad(10.0, 9000, 900, 0, 0, 0))
    reset_trend.update(ServerLoad(11.0, 50, 5, 0, 0, 0))
    assert list(reset_trend.requests_per_s) == [0.0] and list(reset_trend.input_tokens_per_s) == [
        0.0
    ]

    same_t = LoadTrend()
    same_t.update(ServerLoad(10.0, 0, 1, 0, 0, 0))
    same_t.update(ServerLoad(10.0, 0, 2, 0, 0, 0))
    assert not same_t.requests_per_s

    for handler, expected in [
        (lambda r: httpx.Response(200, text=LLAMA_METRICS), True),
        (lambda r: httpx.Response(500, text="no"), False),
        (lambda r: httpx.Response(200, text="unrelated 1\n"), False),
    ]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert (
                await scrape_server_load(client, "http://h/metrics", {}) is not None
            ) is expected

    seen: dict[str, str] = {}

    def boom_handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        raise httpx.ConnectError("down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(boom_handler)) as client:
        assert (
            await scrape_server_load(client, "http://h/metrics", {"Authorization": "Bearer t"})
            is None
        )
    assert seen["authorization"] == "Bearer t"


def _render_dash(**kwargs: Any) -> str:
    buf = StringIO()
    Console(file=buf, width=120, record=False, force_terminal=False).print(
        display.build_dashboard(
            **{
                "stats": LiveStats(),
                "trend": LoadTrend(),
                "model_name": "laya",
                "url": "http://host:8084",
                "tick": 0,
                **kwargs,
            }
        )
    )
    return buf.getvalue()


def test_dashboard_and_trend_rendering() -> None:
    empty_txt = _render_dash()
    for s in (
        "Decision Live",
        "laya",
        "waiting for the first answer",
        "no data yet",
        "no /metrics",
        "Ctrl+R reset",
    ):
        assert s in empty_txt

    stats = LiveStats()
    stats.record(
        _probe(
            _event(
                decision_id="c1/needs_human",
                question="needs_human",
                question_type="noul",
                predicted="true",
            ),
            _event(
                decision_id="c1/category",
                correct=False,
                predicted="shipping",
                gold="billing",
                confidence=0.7,
            ),
            case_id="c1",
            input_tokens=1674,
        )
    )
    populated = _render_dash(stats=stats)
    for s in (
        "1/2",
        "c1",
        "needs_human",
        "pred true",
        "pred shipping",
        "gold billing",
        "0.700",
        "20 ms",
        "1,674 input tokens",
        "last miss",
        "c1/category",
    ):
        assert s in populated

    brier_stats = LiveStats()
    brier_stats.record(_probe(_event(brier=0.25), _event(question_type="score", correct=False)))
    brier_txt = _render_dash(stats=brier_stats)
    assert all(
        s in brier_txt
        for s in (
            "Brier vs gold",
            "by question type",
            "choice",
            "score",
            "1 cases · 2 decisions · 0 failed cases",
        )
    )

    assert "Cases: Typed Decisions (LocalLLaMA/x), Apache-2.0" in _render_dash(
        attribution="Typed Decisions (LocalLLaMA/x), Apache-2.0"
    )

    trend = LoadTrend()
    trend.update(ServerLoad(10.0, 1000, 100, 0, 0, 0))
    trend.update(ServerLoad(11.0, 1250, 110, 1, 2, 1))
    load_txt = _render_dash(trend=trend)
    assert (
        all(
            s in load_txt
            for s in ("requests/s", "10.0", "input tokens/s", "250", "1 busy", "2 queued")
        )
        and "no /metrics" not in load_txt
    )

    stats.record_error("ConnectError: refused")
    banner_txt = _render_dash(stats=stats, flash="⚠ CONFIDENT MISTAKE x", unreachable=True)
    assert (
        "CONFIDENT MISTAKE" in banner_txt
        and "model unreachable: ConnectError: refused" in banner_txt
    )

    s_long = LiveStats()
    s_long.record(_probe(state="word " * 60))
    long_txt = _render_dash(stats=s_long)
    assert "…" in long_txt and all(len(ln) <= 120 for ln in long_txt.splitlines())

    assert display._trend([], "cyan").plain == "─" * 30
    flat = display._trend([5.0] * 8, "cyan").plain
    assert flat.endswith("█" * 8) and flat.startswith("─")
    assert display._trend([0.5], "cyan", ceiling=1.0).plain.endswith("▄")
    assert display._trend([9.0], "cyan", ceiling=1.0).plain.endswith("█")


class _CapturingLive:
    frames: list[Any] = []

    def __init__(self, renderable: Any, *args: Any, **kwargs: Any) -> None:
        type(self).frames = [renderable]

    def __enter__(self) -> _CapturingLive:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, renderable: Any) -> None:
        type(self).frames.append(renderable)


class _FailingBackend(DecisionBackend):
    calls = 0

    async def decide(
        self,
        *,
        model: str,
        state: DecisionState,
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float = 60.0,
        api_key: str | None = None,
        base_url: str = "",
    ) -> DecisionResult:
        self.calls += 1
        raise TimeoutError("synthetic")

    async def aclose(self) -> None:
        return None


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    handlers: dict[signal.Signals, Callable[[], None]] = {}
    removed: list[signal.Signals] = []
    buffer = StringIO()
    monkeypatch.setattr(display, "Console", lambda *a, **k: Console(file=buffer, width=120))
    monkeypatch.setattr(display, "Live", _CapturingLive)

    async def run(backend: Any, *, cycles: int, reset_on: int | None = None, **kwargs: Any):
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(
            loop, "add_signal_handler", lambda sig, fn, *a: handlers.__setitem__(sig, fn)
        )
        monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: removed.append(sig) or True)
        monkeypatch.setattr(display, "build_decision_adapter", lambda **_kw: backend)
        waits = 0

        async def fake_wait(stop: asyncio.Event, timeout: float) -> bool:
            nonlocal waits
            waits += 1
            if waits >= cycles:
                handlers[signal.SIGINT]()
            return reset_on is not None and waits == reset_on

        monkeypatch.setattr(display, "_wait", fake_wait)
        monkeypatch.setattr(display, "scrape_server_load", lambda *a, **k: asyncio.sleep(0))
        await asyncio.wait_for(
            display.run_decision_live("http://h:1", model="laya", interval=0.0, **kwargs),
            timeout=10.0,
        )
        return waits

    return run, handlers, removed, buffer


def _confidently_first(_name: str, question: DecisionQuestion, _gold: GoldAnswer) -> DecisionAnswer:
    if isinstance(question, YesNoQuestion):
        return YesNoAnswer(0.97)
    if isinstance(question, ChoiceQuestion):
        names = list(question.options)
        rest = 0.03 / (len(names) - 1)
        return ChoiceAnswer(names[0], {n: 0.97 if i == 0 else rest for i, n in enumerate(names)})
    assert isinstance(question, ScoreQuestion)
    levels = len(question.levels)
    rest = 0.03 / (levels - 1)
    return ScoreAnswer(0.0, {str(i): 0.97 if i == 0 else rest for i in range(levels)})


def _frame_text(frame: Any) -> str:
    buf = StringIO()
    Console(file=buf, width=120).print(frame)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_run_loop_lifecycle_resets_errors_and_cleanup(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, handlers, removed, _ = harness
    cases = load_cases()

    backend = FakeTypedBackend(cases)
    waits = await run(backend, cycles=4)
    assert backend.calls == 1 + waits == 5 and set(removed) == {signal.SIGINT, signal.SIGTERM}
    last_txt = _frame_text(_CapturingLive.frames[-1])
    assert (
        "5 cases · 25 decisions" in last_txt
        and "Cases: Typed Decisions (LocalLLaMA/typed-decisions" in last_txt
    )

    seen_q: list[int] = []

    class Counting(FakeTypedBackend):
        async def decide(self, **kwargs: Any) -> DecisionResult:
            seen_q.append(len(kwargs["questions"]))
            return await super().decide(**kwargs)

    await run(Counting(cases), cycles=3)
    assert seen_q == [5, 5, 5, 5]

    await run(FakeTypedBackend(cases), cycles=3, reset_on=2)
    assert " 1 cases · 5 decisions" in _frame_text(_CapturingLive.frames[-1])

    handlers.clear()
    removed.clear()
    with pytest.raises(DecisionUnsupportedError):
        await run(FakeTypedBackend([], unsupported=True), cycles=3)
    assert not handlers and not removed

    await run(_FailingBackend(), cycles=5)
    dead_txt = _frame_text(_CapturingLive.frames[-1])
    assert "model unreachable" in dead_txt and "TimeoutError" in dead_txt

    await run(FakeTypedBackend(cases, _confidently_first), cycles=5)
    assert any("CONFIDENT MISTAKE" in _frame_text(f) for f in _CapturingLive.frames)


@pytest.mark.asyncio
async def test_run_loop_damaged_data_wait_signals_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stop = asyncio.Event()
    assert await display._wait(stop, 0.01) is False
    stop.set()
    t0 = asyncio.get_running_loop().time()
    assert await display._wait(stop, 5.0) is False and asyncio.get_running_loop().time() - t0 < 1.0

    # Damaged data stops before building adapter
    with monkeypatch.context() as mp:
        built: list[int] = []
        mp.setattr(
            live,
            "load_cases",
            lambda *_a: (_ for _ in ()).throw(
                DatasetIntegrityError("typed-decisions data has sha256 abc")
            ),
        )
        mp.setattr(display, "build_decision_adapter", lambda **_kw: built.append(1))
        with pytest.raises(DatasetIntegrityError, match="sha256 abc"):
            await display.run_decision_live("http://h:1", model="laya")
        assert not built

    # Wait detaches reader on stdin EOF
    try:
        import termios
        import tty
    except ImportError:
        pytest.skip("termios required")

    with monkeypatch.context() as mp:
        mp.setattr(display.sys.stdin, "isatty", lambda: True)
        mp.setattr(display.sys.stdin, "fileno", lambda: 0)
        mp.setattr(display.sys.stdin, "read", lambda n=1: "")
        mp.setattr(termios, "tcgetattr", lambda fd: [])
        mp.setattr(termios, "tcsetattr", lambda fd, when, old: None)
        mp.setattr(tty, "setcbreak", lambda fd: None)
        loop = asyncio.get_running_loop()
        removed_fds: list[int] = []
        mp.setattr(loop, "add_reader", lambda fd, fn, *a: fn(*a))
        mp.setattr(loop, "remove_reader", lambda fd: removed_fds.append(fd) or True)
        assert await display._wait(asyncio.Event(), 0.01) is False and removed_fds == [0]

    # Stop during scrape cancels scrape before aclose
    events: list[str] = []
    scrape_started = asyncio.Event()
    handlers: dict[signal.Signals, Any] = {}
    loop = asyncio.get_running_loop()

    class _TrackedBackend(FakeTypedBackend):
        async def aclose(self) -> None:
            events.append("aclose")

    async def slow_scrape(*args: Any, **kwargs: Any) -> None:
        scrape_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("scrape_cancelled")
            raise

    with monkeypatch.context() as mp:
        mp.setattr(loop, "add_signal_handler", lambda sig, fn, *a: handlers.__setitem__(sig, fn))
        mp.setattr(loop, "remove_signal_handler", lambda sig: True)
        mp.setattr(display, "Console", lambda *a, **k: Console(file=StringIO(), width=140))
        mp.setattr(display, "Live", _CapturingLive)
        mp.setattr(display, "scrape_server_load", slow_scrape)
        mp.setattr(display, "build_decision_adapter", lambda **_kw: _TrackedBackend(load_cases()))
        task = asyncio.create_task(
            display.run_decision_live("http://h:1", model="laya", interval=1.0)
        )
        await asyncio.wait_for(scrape_started.wait(), timeout=2.0)
        handlers[signal.SIGINT]()
        await asyncio.wait_for(task, timeout=2.0)
        assert events == ["scrape_cancelled", "aclose"]

    # Pre-loop failure counts toward unreachable, and Ctrl+R clears it
    class _FlakyBackend(FakeTypedBackend):
        def __init__(self) -> None:
            super().__init__(load_cases())

        async def decide(self, **kwargs: Any) -> Any:
            if self.calls < 3:
                self.calls += 1
                raise TimeoutError("down")
            self.calls += 1
            return await super().decide(**kwargs)

    waits2 = 0

    async def fake_wait2(s: asyncio.Event, timeout: float) -> bool:
        nonlocal waits2
        waits2 += 1
        if waits2 == 2:
            return True
        if waits2 >= 3:
            handlers[signal.SIGINT]()
        return False

    with monkeypatch.context() as mp:
        mp.setattr(loop, "add_signal_handler", lambda sig, fn, *a: handlers.__setitem__(sig, fn))
        mp.setattr(loop, "remove_signal_handler", lambda sig: True)
        mp.setattr(display, "Console", lambda *a, **k: Console(file=StringIO(), width=140))
        mp.setattr(display, "Live", _CapturingLive)
        mp.setattr(display, "build_decision_adapter", lambda **_kw: _FlakyBackend())
        mp.setattr(display, "_wait", fake_wait2)
        mp.setattr(display, "scrape_server_load", lambda *a, **k: asyncio.sleep(0))
        await asyncio.wait_for(
            display.run_decision_live("http://h:1", model="laya", interval=0.0), timeout=2.0
        )
        assert "model unreachable" in _frame_text(_CapturingLive.frames[2])
        resets = [
            _frame_text(f) for f in _CapturingLive.frames if "session reset" in _frame_text(f)
        ]
        assert resets and "model unreachable" not in resets[0]


@pytest.mark.usefixtures("no_dns")
def test_decision_live_cli_and_damaged_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _parse(argv: list[str]) -> Any:
        return parse_cli_args(make_parser, argv)[1]

    args = _parse(["--decision-live", "--decision-live-interval", "0.25"])
    assert args.decision_live is True and args.decision_live_interval == 0.25
    short = _parse(["--short"])
    assert short.decision_live is False and short.decision_live_interval == 0.5
    assert _parse(["decision-live"]).decision_live is True
    assert "decision-live" in commands_schema()

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(
        live,
        "load_cases",
        lambda *_a: (_ for _ in ()).throw(
            DatasetIntegrityError("typed-decisions data has sha256 abc")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "--model",
            "m",
            "--base-url",
            "http://h:1",
            "--no-probe-engine",
            "--decision-live",
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        dispatch.main()
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "Decision monitor error:" in out and "sha256 abc" in out and "Traceback" not in out


@pytest.mark.asyncio
async def test_flash_banner_and_ctrl_r_resets_tick_and_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.cli._live_tty import _FlashBanner

    with pytest.raises(ValueError, match="positive"):
        _FlashBanner("bad", 0)
    b = _FlashBanner("hi", 2)
    b1 = b.tick()
    assert b1 == _FlashBanner("hi", 1)
    assert b1.tick() is None

    cases = load_cases()
    expected_first = next(canary_cases(cases)).id
    seen_ids: list[str] = []
    handlers: dict[signal.Signals, Callable[[], None]] = {}
    ticks_seen: list[int] = []

    class _TrackingBackend(FakeTypedBackend):
        async def decide(self, **kwargs: Any) -> DecisionResult:
            state = kwargs["state"]
            case = next(c for c in cases if c.state == state)
            seen_ids.append(case.id)
            return await super().decide(**kwargs)

    real_build = display.build_dashboard

    def _capture_build(*args: Any, **kwargs: Any) -> Any:
        ticks_seen.append(kwargs["tick"])
        return real_build(*args, **kwargs)

    waits = 0

    async def fake_wait(stop: asyncio.Event, timeout: float) -> bool:
        nonlocal waits
        waits += 1
        if waits == 2:
            return True  # Ctrl+R after tick == 2
        if waits >= 3:
            handlers[signal.SIGINT]()
        return False

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        loop, "add_signal_handler", lambda sig, fn, *a: handlers.__setitem__(sig, fn)
    )
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: True)
    monkeypatch.setattr(display, "Console", lambda *a, **k: Console(file=StringIO(), width=120))
    monkeypatch.setattr(display, "Live", _CapturingLive)
    monkeypatch.setattr(display, "build_dashboard", _capture_build)
    monkeypatch.setattr(display, "build_decision_adapter", lambda **_kw: _TrackingBackend(cases))
    monkeypatch.setattr(display, "_wait", fake_wait)
    monkeypatch.setattr(display, "scrape_server_load", lambda *a, **k: asyncio.sleep(0))

    await asyncio.wait_for(
        display.run_decision_live("http://h:1", model="laya", interval=0.0), timeout=5.0
    )
    # Initial frame (tick 0), poll 1 (tick 1), poll 2 (tick 2), Ctrl+R frame (tick 0), poll 3 (tick 1)
    assert ticks_seen == [0, 1, 2, 0, 1]
    assert seen_ids[0] == expected_first
    assert seen_ids[-1] == expected_first
