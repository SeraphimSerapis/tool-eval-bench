"""Needle-in-a-haystack: case construction, placement, grading, and scoring."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

import httpx
import pytest
from rich.console import Console

from tool_eval_bench.adapters import factory, measurement
from tool_eval_bench.cli import plugin_needle
from tool_eval_bench.cli.legacy_parser import make_parser
from tool_eval_bench.cli.parser import parse_cli_args
from tool_eval_bench.cli.plugin_needle import (
    needle_context_lengths as _needle_context_lengths,
)
from tool_eval_bench.cli.plugin_needle import (
    needle_depths as _needle_depths,
)
from tool_eval_bench.cli.plugin_runners import run_selected_plugins
from tool_eval_bench.domain.filler import build_haystack_text
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.plugin import BenchmarkResult
from tool_eval_bench.plugins.needle import plugin as needle_plugin
from tool_eval_bench.plugins.needle.haystack import (
    NeedleCase,
    _insert_at_depth,
    build_cases,
    build_needle_messages,
    grade_response,
)
from tool_eval_bench.plugins.needle.plugin import NeedlePlugin, _effective_context
from tool_eval_bench.plugins.registry import available_plugins, get_plugin
from tool_eval_bench.runner import context_pressure


def _case(**overrides: Any) -> NeedleCase:
    answer = overrides.pop("answer", "K7QM-2XPD-9WLR")
    defaults: dict[str, Any] = {
        "context_tokens": 2048,
        "depth_percent": 0.5,
        "needle": f"The maintenance passphrase for the Helios relay is {answer}.",
        "question": "What is the maintenance passphrase for the Helios relay?",
        "answer": answer,
    }
    return NeedleCase(**{**defaults, **overrides})


def _cases(depths: tuple[float, ...], *, context_tokens: int = 1024) -> list[NeedleCase]:
    return [
        _case(context_tokens=context_tokens, depth_percent=d, answer=f"ANSWER-{i}")
        for i, d in enumerate(depths)
    ]


class _StubResponse:
    def __init__(
        self,
        content: str,
        *,
        reasoning: str | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int = 100,
        completion_tokens: int = 10,
    ) -> None:
        self.content = content
        self.reasoning = reasoning
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.finish_reason = finish_reason
        self.transport_error_status = None
        self.malformed = False


class _StubAdapter:
    def __init__(self, *, miss: set[str] | None = None, raises: set[str] | None = None) -> None:
        self.miss = miss or set()
        self.raises = raises or set()
        self.calls = 0

    async def chat_completion(self, **kwargs: Any) -> _StubResponse:
        self.calls += 1
        user = kwargs["messages"][1]["content"]
        answer = user.split("relay is ")[1].split(".")[0] if "relay is " in user else ""
        for cell in self.raises:
            if cell in user:
                raise RuntimeError("server exploded")
        if any(marker in user for marker in self.miss):
            return _StubResponse("I could not find it.")
        return _StubResponse(answer)


def test_haystack_text_grid_and_placement() -> None:
    assert build_haystack_text(1024, seed=7) == build_haystack_text(1024, seed=7)
    assert build_haystack_text(1024, seed=1) != build_haystack_text(1024, seed=2)
    assert len(build_haystack_text(4096, seed=3)) > len(build_haystack_text(512, seed=3)) * 4
    assert build_haystack_text(0, seed=1) == "" and build_haystack_text(-1, seed=1) == ""

    cases = build_cases([1024, 2048], [0.0, 0.5, 1.0], seed=1)
    assert len(cases) == 6
    assert {c.context_tokens for c in cases} == {1024, 2048}
    assert {c.depth_percent for c in cases} == {0.0, 0.5, 1.0}
    assert [c.context_tokens for c in build_cases([1024, 2048], [0.0, 1.0], seed=1)] == [
        1024,
        1024,
        2048,
        2048,
    ]
    grid = build_cases([1024, 2048, 4096], [0.0, 0.5, 1.0], seed=42)
    assert len({c.answer for c in grid}) == len(grid)
    for c in build_cases([1024], [0.0, 0.25, 0.5, 0.75, 1.0], seed=9):
        assert c.answer in c.needle
    assert [c.answer for c in build_cases([1024], [0.0, 1.0], seed=5)] == [
        c.answer for c in build_cases([1024], [0.0, 1.0], seed=5)
    ]
    assert build_cases([], [0.5], seed=1) == [] and build_cases([1024], [], seed=1) == []
    assert _case(context_tokens=8192, depth_percent=0.25).cell_id == "8K@25%"

    haystack = "One. Two. Three. Four. Five. Six. Seven. Eight. Nine. Ten."
    for depth in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert "NEEDLE." in _insert_at_depth(haystack, "NEEDLE.", depth)
    assert _insert_at_depth(haystack, "NEEDLE.", 0.0).startswith("NEEDLE.")
    assert _insert_at_depth(haystack, "NEEDLE.", 1.0).rstrip().endswith("NEEDLE.")
    assert _insert_at_depth(haystack, "NEEDLE.", 0.2).index("NEEDLE.") < _insert_at_depth(
        haystack, "NEEDLE.", 0.8
    ).index("NEEDLE.")
    mid = _insert_at_depth(haystack, "NEEDLE.", 0.5)
    assert all(s in mid for s in ("One.", "Five.", "Ten."))
    assert "NEEDLE." in _insert_at_depth("Only one sentence.", "NEEDLE.", 0.5)

    case = _case()
    msgs = build_needle_messages(case, seed=11)
    assert (
        msgs[0]["role"] == "system"
        and case.needle in msgs[1]["content"]
        and msgs[1]["content"].rstrip().endswith(case.question)
    )

    assert _needle_depths(5) == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert _needle_depths(1) == [0.5]
    lengths = _needle_context_lengths(32768, 4)
    assert lengths == sorted(lengths) and len(lengths) == 4 and lengths[-1] < 32768
    assert len(_needle_context_lengths(2048, 4)) == 1
    assert (
        _effective_context([1024, 4096, 16384], {"1024": 100.0, "4096": 100.0, "16384": 60.0})
        == 4096
    )
    assert _effective_context([1024], {"1024": 80.0}) is None
    assert (
        _effective_context([1024, 4096, 16384], {"1024": 100.0, "4096": 40.0, "16384": 100.0})
        == 16384
    )


@pytest.mark.parametrize(
    ("answer", "response", "expected"),
    [
        ("K7QM-2XPD-9WLR", "K7QM-2XPD-9WLR", True),
        ("K7QM-2XPD-9WLR", "The passphrase is K7QM-2XPD-9WLR.", True),
        ("K7QM-2XPD-9WLR", "k7qm 2xpd 9wlr", True),
        ("K7QM-2XPD-9WLR", "K7QM2XPD9WLR", True),
        ("245", "The 245th day.", True),
        ("4821", "4,821 pallets", True),
        ("AB-123456", "The code is AB-123456.", True),
        ("AB-123456", "ab 123456", True),
        ("K7QM-2XPD-9WLR", "K7QM-2XPD-9WLX", False),
        ("K7QM-2XPD-9WLR", "The document does not mention a passphrase.", False),
        ("K7QM-2XPD-9WLR", "", False),
        ("K7QM-2XPD-9WLR", "   ", False),
        ("4821", "The count was 482.", False),
        ("245", "Ticket SRE-2451 was closed.", False),
        ("4821", "Order #48210 shipped.", False),
        ("4821", "48 and 21", False),
        ("AB-123456", "XAB-123456", False),
        ("AB-123456", "AB-1234567", False),
    ],
)
def test_grade_response(answer: str, response: str, expected: bool) -> None:
    assert grade_response(_case(answer=answer), response) is expected


@pytest.mark.asyncio
async def test_needle_plugin_execution_errors_truncation_and_lazy_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = NeedlePlugin()
    cases = _cases((0.0, 1.0))

    full = await plugin.run(_StubAdapter(), model="m", base_url="http://x", cases=cases)
    assert (full.score, full.details["retrieved"], full.details["effective_context"]) == (
        100.0,
        2,
        1024,
    )

    partial = await plugin.run(
        _StubAdapter(miss={cases[1].answer}),
        model="m",
        base_url="http://x",
        cases=cases,
        context_size=4096,
    )
    assert partial.score == 50.0 and partial.details["effective_context"] is None
    assert partial.details["cells"] == [
        {"context_tokens": 1024, "depth_percent": 0.0, "found": True},
        {"context_tokens": 1024, "depth_percent": 1.0, "found": False},
    ]
    # Grid cells are not independent questions, so retrieval carries no interval.
    assert "accuracy_ci95" not in partial.details
    report = "\n".join(plugin.render_report_section(partial))
    assert all(
        s in report
        for s in ("Needle in a Haystack", "Retrieval Grid", "Missed Needles", cases[1].answer)
    )

    errored = await plugin.run(
        _StubAdapter(raises={cases[0].answer}), model="m", base_url="http://x", cases=cases
    )
    assert (
        errored.details["errors"],
        errored.details["retrieved"],
        errored.details["incomplete"],
        errored.details["completion_rate"],
    ) == (1, 1, True, 50.0)
    assert errored.details["cells"] == [
        {"context_tokens": 1024, "depth_percent": 0.0, "found": False, "error": True},
        {"context_tokens": 1024, "depth_percent": 1.0, "found": True},
    ]

    empty = await plugin.run(_StubAdapter(), model="m", base_url="http://x", cases=[])
    assert (empty.score, empty.details["total"]) == (0.0, 0)
    with pytest.raises(ValueError, match="concurrency"):
        await plugin.run(
            _StubAdapter(), model="m", base_url="http://x", cases=[_case()], concurrency=0
        )

    seen_progress: list[int] = []
    seen_extra: list[dict[str, Any] | None] = []

    class _RecordingAdapter(_StubAdapter):
        async def chat_completion(self, **kwargs: Any) -> _StubResponse:
            seen_extra.append(kwargs.get("extra_params"))
            return await super().chat_completion(**kwargs)

    await plugin.run(
        _RecordingAdapter(),
        model="m",
        base_url="http://x",
        cases=cases,
        seed=42,
        extra_params={"top_k": 20},
        on_progress=lambda cur, total, info: seen_progress.append(cur),  # type: ignore[arg-type,return-value]
    )
    assert sorted(seen_progress) == [1, 2]
    assert seen_extra == [{"seed": 42, "top_k": 20}, {"seed": 42, "top_k": 20}]

    # Truncated reasoning retries within remaining context headroom, and persistent truncation tracks cells.
    budgets_ok: list[int] = []

    class _RetryTruncAdapter:
        async def chat_completion(self, **kwargs: Any) -> _StubResponse:
            budgets_ok.append(kwargs["max_tokens"])
            if kwargs["max_tokens"] <= 256:
                return _StubResponse(
                    "",
                    reasoning="Scanning...",
                    finish_reason="length",
                    prompt_tokens=3000,
                    completion_tokens=256,
                )
            return _StubResponse(
                "The passphrase is K7QM-2XPD-9WLR.", prompt_tokens=3000, completion_tokens=420
            )

    recovered = await plugin.run(
        _RetryTruncAdapter(),
        model="m",
        base_url="http://x",
        cases=[_case(context_tokens=1024)],
        context_size=4096,
    )
    assert (
        budgets_ok,
        recovered.score,
        recovered.details["truncated"],
        recovered.item_results[0]["truncated"],
    ) == ([256, 1096], 100.0, 0, False)

    for content in ("", "[no content: MAX_TOKENS]"):
        budgets_fail: list[int] = []

        class _AlwaysTrunc:
            def __init__(self, _budgets: list[int] = budgets_fail, _content: str = content) -> None:
                self._budgets = _budgets
                self._content = _content

            async def chat_completion(self, **kwargs: Any) -> _StubResponse:
                self._budgets.append(kwargs["max_tokens"])
                return _StubResponse(
                    self._content,
                    reasoning="Still thinking...",
                    finish_reason="length",
                    prompt_tokens=1200,
                    completion_tokens=kwargs["max_tokens"],
                )

        stuck = await plugin.run(
            _AlwaysTrunc(),
            model="m",
            base_url="http://x",
            cases=[_case(context_tokens=1024)],
            context_size=8192,
        )
        assert (budgets_fail, stuck.score, stuck.details["truncated"]) == ([256, 2048], 0.0, 1)
        assert stuck.details["cells"] == [
            {"context_tokens": 1024, "depth_percent": 0.5, "found": False, "truncated": True}
        ]
        trunc_report = "\n".join(plugin.render_report_section(stuck))
        assert "**Truncated**: 1." in trunc_report and "*(truncated)*" in trunc_report

    # Crash in build_needle_messages inside semaphore + lazy construction check.
    orig_build = needle_plugin.build_needle_messages
    built = 0
    in_flight, release = asyncio.Event(), asyncio.Event()

    def tracking_build(c: NeedleCase, *, seed: int | None = None) -> Any:
        nonlocal built
        built += 1
        return orig_build(c, seed=seed)

    monkeypatch.setattr(needle_plugin, "build_needle_messages", tracking_build)

    class _PausingAdapter(_StubAdapter):
        async def chat_completion(self, **kwargs: Any) -> _StubResponse:
            if self.calls == 0:
                in_flight.set()
                await release.wait()
            return await super().chat_completion(**kwargs)

    task = asyncio.create_task(
        plugin.run(
            _PausingAdapter(),
            model="m",
            base_url="http://x",
            cases=_cases((0.0, 0.5, 1.0)),
            concurrency=1,
        )
    )
    await in_flight.wait()
    await asyncio.sleep(0)
    assert built == 1
    release.set()
    assert (await task).score == 100.0 and built == 3

    monkeypatch.setattr(
        needle_plugin,
        "build_needle_messages",
        lambda c, *, seed=None: (
            (_ for _ in ()).throw(RuntimeError("crash"))
            if c.depth_percent == 0.0
            else orig_build(c, seed=seed)
        ),
    )
    crash_res = await plugin.run(
        _StubAdapter(), model="m", base_url="http://x", cases=cases, concurrency=2
    )
    assert (
        crash_res.details["errors"],
        crash_res.details["retrieved"],
        crash_res.details["incomplete"],
    ) == (1, 1, True)
    assert (
        crash_res.item_results[0]["is_error"] is True
        and crash_res.item_results[0]["found"] is False
    )
    assert crash_res.details["cells"] == [
        {"context_tokens": 1024, "depth_percent": 0.0, "found": False, "error": True},
        {"context_tokens": 1024, "depth_percent": 1.0, "found": True},
    ]


def _needle_args(**overrides: Any) -> Any:
    defaults: dict[str, Any] = {
        "needle_depths": 2,
        "needle_lengths": 2,
        "context_size": 8192,
        "metrics_url": None,
        "seed": 1,
        "parallel": 2,
        "temperature": 0.0,
        "timeout": 1.0,
        "format": None,
    }
    return argparse.Namespace(**{**defaults, **overrides})


def test_needle_cli_runner_context_resolution_and_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    assert "needle" in available_plugins() and get_plugin("needle").name == "needle"

    # 1. Persist and report
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())

    async def fake_run(self: Any, adapter: Any, *, on_progress: Any = None, **kw: Any) -> Any:
        await on_progress(1, 2, {"cell_id": "1K@0%", "found": True, "model_response": "ok"})
        await on_progress(2, 2, {"cell_id": "5K@100%", "found": False, "model_response": "no"})
        return BenchmarkResult(
            "needle",
            50,
            "50%",
            "★★ Weak",
            details={
                "total": 2,
                "retrieved": 1,
                "errors": 0,
                "answered": 2,
                "completion_rate": 100.0,
                "accuracy": 50.0,
                "context_size": 8192,
                "context_lengths": [1024, 5120],
                "depths": [0.0, 1.0],
                "effective_context": 1024,
            },
            item_results=[
                {"context_tokens": 1024, "depth_percent": 0.0, "found": True},
                {"context_tokens": 5120, "depth_percent": 1.0, "found": False},
            ],
            duration_seconds=1,
            total_tokens=10,
        )

    monkeypatch.setattr(NeedlePlugin, "run", fake_run)
    monkeypatch.setattr(NeedlePlugin, "render_report_section", lambda self, r: ["report"])
    monkeypatch.setattr(
        "tool_eval_bench.application.mode_runs.with_config_fingerprint", lambda v, *_: v
    )
    persisted: list[dict] = []
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", persisted.append)

    console = Console(record=True, width=180)
    plugin_needle.run_needle_benchmark(
        console, "m", "Display", "url", None, _needle_args(), output_dir=str(tmp_path)
    )
    assert [p["run_type"] for p in persisted] == ["needle"]
    out = console.export_text()
    assert all(s in out for s in ("Retrieval Accuracy", "Effective context", "Retrieval grid"))

    # 2. Undetectable context size & RunContext handoff
    seen_ctx: list[Any] = []

    async def no_context(*a: Any, **k: Any) -> None:
        seen_ctx.append(k.get("reported_context"))
        return None

    with monkeypatch.context() as mp:
        mp.setattr(context_pressure, "detect_context_size", no_context)
        c_warn = Console(record=True, width=180)
        plugin_needle.run_needle_benchmark(
            c_warn, "m", "Display", "url", None, _needle_args(context_size=None)
        )
        assert "Could not auto-detect the context window" in c_warn.export_text()

        rc = RunContext(
            tool_version="test",
            git_sha=None,
            hostname="host",
            platform_info="linux",
            python_version="3.13",
            model="m",
            backend="llamacpp",
            base_url="url",
            engine_name="llama.cpp",
            max_model_len=4096,
        )
        plugin_needle.run_needle_benchmark(
            Console(record=True),
            "m",
            "Display",
            "url",
            None,
            _needle_args(context_size=None),
            run_context=rc,
        )
        assert seen_ctx[-1] == 4096

    # 3. llama.cpp meta.n_ctx resolution & explicit override
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def models(self) -> httpx.Response:
            return httpx.Response(
                200,
                json={"data": [{"id": "gemma4", "meta": {"n_ctx": 81920}}]},
                request=httpx.Request("GET", "http://t"),
            )

        async def metrics(self, *, metrics_url: str | None = None) -> httpx.Response:
            return httpx.Response(404)

    monkeypatch.setattr(measurement, "HTTPMeasurementClient", lambda **kw: Client())
    rc_80k = RunContext(
        tool_version="test",
        git_sha=None,
        hostname="host",
        platform_info="linux",
        python_version="3.13",
        model="gemma4",
        backend="llamacpp",
        base_url="http://t",
        engine_name="llama.cpp",
        max_model_len=81920,
    )
    for explicit, expected in [(None, 81920), (8192, 8192)]:
        assert (
            plugin_needle.resolve_needle_context_size(
                Console(record=True),
                "http://t",
                "gemma4",
                None,
                _needle_args(context_size=explicit),
                run_context=rc_80k,
            )
            == expected
        )

    # 4. Flat flag & bench dispatch parity
    def dispatch(argv: list[str]) -> tuple[list[str], bool]:
        _, args = parse_cli_args(make_parser, argv)
        calls: list[str] = []
        stopped = run_selected_plugins(
            Console(),
            "m",
            "d",
            "http://s",
            None,
            args,
            runners={
                n: (lambda *_a, _n=n, **_k: calls.append(_n))
                for n in ("gsm8k", "mmlu", "ifeval", "needle")
            },
            extra_params=None,
            output_dir=None,
            run_context=None,
        )
        return calls, stopped

    assert parse_cli_args(make_parser, ["--needle"])[1].needle is True and dispatch(
        ["--needle"]
    ) == (["needle"], False)
    chained = parse_cli_args(make_parser, ["--hardmode", "--seed", "42", "--perf", "--needle"])[1]
    assert (chained.hardmode, chained.seed, chained.perf, chained.needle) == (True, 42, True, True)
    assert dispatch(["--hardmode", "--seed", "42", "--perf", "--needle"]) == (["needle"], False)
    grid = parse_cli_args(
        make_parser, ["--needle", "--needle-depths", "8", "--needle-lengths", "6"]
    )[1]
    assert (grid.needle_depths, grid.needle_lengths) == (8, 6)
    assert dispatch(["--needle-only"]) == (["needle"], True)
    assert dispatch(["--needle", "--gsm8k", "--ifeval"]) == (["gsm8k", "ifeval", "needle"], False)
    flat, bench = (
        parse_cli_args(make_parser, ["--needle", "--seed", "42"])[1],
        parse_cli_args(make_parser, ["bench", "--needle", "--seed", "42"])[1],
    )
    assert (flat.needle, flat.seed) == (bench.needle, bench.seed)
    off = parse_cli_args(make_parser, ["--short"])[1]
    assert not off.needle and not off.needle_only and dispatch(["--short"]) == ([], False)
