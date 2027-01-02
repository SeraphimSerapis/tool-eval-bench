"""Probing an endpoint must cost one connection pool, and two timeouts at worst.

Each probe used to open its own `AsyncClient` and the ladder ran to the end
regardless, so a wrong `--base-url` spent `_PROBE_TIMEOUT` per rung before the
run could start. A refused connection ends the ladder at once; a server that
accepts connections and never answers ends it after two timeouts in a row.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from unittest.mock import AsyncMock

import httpx
import pytest

from tool_eval_bench.api import run_benchmark
from tool_eval_bench.application import service as service_module
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
from tool_eval_bench.runner.orchestrator import score_results
from tool_eval_bench.utils import engine_probe, metadata
from tool_eval_bench.utils.engine_probe import ProbeSession

_REAL_CLIENT = httpx.AsyncClient


class _CountingClient:
    """Records every GET, and fails the way a dead host does."""

    def __init__(self, *, connect_error: bool = False) -> None:
        self.urls: list[str] = []
        self._connect_error = connect_error

    async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
        self.urls.append(url)
        if self._connect_error:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(404, request=httpx.Request("GET", url))

    async def __aenter__(self) -> _CountingClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """Install one client for the whole probe sequence and hand it back."""

    def install(**kwargs) -> _CountingClient:
        made = _CountingClient(**kwargs)
        monkeypatch.setattr(metadata.httpx, "AsyncClient", lambda **_: made)
        return made

    return install


@pytest.mark.asyncio
async def test_an_unreachable_endpoint_stops_the_ladder_after_one_attempt(client) -> None:
    dead = client(connect_error=True)

    assert await metadata.probe_backend_hint("http://127.0.0.1:9") is None
    assert dead.urls == ["http://127.0.0.1:9/metrics"], (
        f"probed {len(dead.urls)} endpoints on a host that is not answering"
    )


@pytest.mark.asyncio
async def test_an_unreachable_endpoint_stops_the_engine_probes_too(client) -> None:
    dead = client(connect_error=True)

    result = await metadata._probe_engine("http://127.0.0.1:9", None, "unknown")

    assert result == {}
    assert len(dead.urls) == 1


LADDER = {"/metrics", "/version", "/v1/models", "/health", "/.well-known/serviceinfo", "/props"}


def _paths(client: _CountingClient) -> list[str]:
    return [url.removeprefix("http://localhost:8000") for url in client.urls]


@pytest.mark.asyncio
async def test_a_responding_endpoint_still_walks_every_rung(client) -> None:
    """A 404 says something about the server; it must not end the sequence.

    Each endpoint is asked once: later rungs reuse answers earlier ones fetched.
    """
    answering = client()

    assert await metadata.probe_backend_hint("http://localhost:8000") is None
    paths = _paths(answering)
    assert len(paths) == len(set(paths)), f"fetched an endpoint twice: {paths}"
    assert set(paths) == LADDER


@pytest.mark.asyncio
async def test_unlabelled_engine_probe_asks_each_endpoint_once(client) -> None:
    answering = client()

    assert await metadata._probe_engine("http://localhost:8000", None, "unknown") == {}
    paths = _paths(answering)
    assert len(paths) == len(set(paths)), f"fetched an endpoint twice: {paths}"
    assert set(paths) == LADDER - {"/metrics"}


@pytest.mark.asyncio
async def test_separate_probe_calls_do_not_share_answers(client) -> None:
    answering = client()

    await metadata.probe_backend_hint("http://localhost:8000")
    await metadata.probe_backend_hint("http://localhost:8000")

    paths = _paths(answering)
    assert sorted(paths) == sorted([*LADDER, *LADDER])


class _KeyedClient:
    """Refuses requests without the key, and fails to connect on /dead."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
        auth = (headers or {}).get("Authorization")
        self.calls.append((url, auth))
        if url.endswith("/dead"):
            raise httpx.ConnectError("connection refused")
        status = 200 if auth == "Bearer k" else 401
        return httpx.Response(status, request=httpx.Request("GET", url))


@pytest.mark.asyncio
async def test_a_keyless_refusal_does_not_answer_a_keyed_request() -> None:
    keyed = _KeyedClient()
    session = ProbeSession(keyed)
    url = "http://test/props"

    refused = await engine_probe._probe_get(session, url, headers={}, what="t")
    accepted = await engine_probe._probe_get(
        session, url, headers={"Authorization": "Bearer k"}, what="t"
    )

    assert refused is not None and refused.status_code == 401
    assert accepted is not None and accepted.status_code == 200
    assert keyed.calls == [(url, None), (url, "Bearer k")]


@pytest.mark.asyncio
async def test_an_answer_survives_a_later_connect_failure() -> None:
    keyed = _KeyedClient()
    session = ProbeSession(keyed)
    headers = {"Authorization": "Bearer k"}

    first = await engine_probe._probe_get(session, "http://test/props", headers=headers, what="t")
    assert (
        await engine_probe._probe_get(session, "http://test/dead", headers=headers, what="t")
        is None
    )
    assert session.unreachable

    again = await engine_probe._probe_get(session, "http://test/props", headers=headers, what="t")
    assert again is first
    assert (
        await engine_probe._probe_get(session, "http://test/other", headers=headers, what="t")
        is None
    )
    assert [url for url, _ in keyed.calls] == ["http://test/props", "http://test/dead"]


@pytest.mark.asyncio
async def test_the_whole_ladder_shares_one_connection_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = 0

    def count(**kwargs) -> _CountingClient:
        nonlocal built
        built += 1
        return _CountingClient()

    monkeypatch.setattr(metadata.httpx, "AsyncClient", count)

    await metadata.probe_backend_hint("http://localhost:8000")

    assert built == 1, f"opened {built} clients for one endpoint"


# -- A server that accepts connections and never answers ---------------------

TIMEOUTS = [httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout]


def _serve(monkeypatch: pytest.MonkeyPatch, handler) -> list[str]:
    """Route every probe through *handler* and return the paths it was asked for."""
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return handler(request)

    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(respond), **kw),
    )
    return paths


def _hang(timeout: type[httpx.TimeoutException]):
    def handler(request: httpx.Request) -> httpx.Response:
        raise timeout("timed out", request=request)

    return handler


def _latch_records(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    return [
        (r.levelno, r.message)
        for r in caplog.records
        if r.name == metadata.__name__ and r.levelno >= logging.INFO
    ]


def _latch_message(purpose: str) -> str:
    return (
        "The server did not answer 2 probes in a row within 5 s; "
        f"skipping the remaining {purpose} probes"
    )


@pytest.mark.parametrize("timeout", TIMEOUTS)
async def test_a_silent_server_stops_the_ladder_after_two_timeouts(
    monkeypatch, caplog, timeout
) -> None:
    paths = _serve(monkeypatch, _hang(timeout))

    with caplog.at_level(logging.INFO, logger=metadata.__name__):
        assert await metadata.probe_backend_hint("http://test") is None

    assert paths == ["/metrics", "/version"]
    # INFO, never WARNING: the CLI has no logging config, so a warning would
    # print plain text on stderr, which --json reserves for JSON lines.
    assert _latch_records(caplog) == [(logging.INFO, _latch_message("backend detection"))]


@pytest.mark.parametrize("timeout", TIMEOUTS)
async def test_a_silent_server_stops_the_engine_probes_after_two_timeouts(
    monkeypatch, caplog, timeout
) -> None:
    paths = _serve(monkeypatch, _hang(timeout))

    with caplog.at_level(logging.INFO, logger=metadata.__name__):
        context = await metadata.collect_run_context(
            model="m", backend="unknown", base_url="http://test"
        )

    assert paths == ["/v1/models", "/version"]
    assert _latch_records(caplog) == [(logging.INFO, _latch_message("engine metadata"))]
    assert context.model == "m"
    assert context.engine_name is None
    assert context.server_model_id is None
    assert context.max_model_len is None


async def test_one_slow_endpoint_does_not_end_the_ladder(monkeypatch) -> None:
    """llama-server answers /metrics from its task queue, behind a decode step."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            raise httpx.ReadTimeout("busy", request=request)
        body = {
            "/v1/models": {"data": [{"id": "m", "owned_by": "llamacpp"}]},
            "/props": {"build_info": "b1-abc", "total_slots": 1},
        }.get(request.url.path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    _serve(monkeypatch, handler)

    assert await metadata.probe_backend_hint("http://test") == ("llamacpp", "llama.cpp")


async def test_an_answer_between_timeouts_resets_the_count() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/slow"):
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(404)

    async with _REAL_CLIENT(transport=httpx.MockTransport(handler)) as client:
        session = ProbeSession(client)

        async def get(path: str) -> httpx.Response | None:
            return await engine_probe._probe_get(
                session, f"http://test{path}", headers={}, what=path
            )

        await get("/slow1")
        await get("/fine")
        await get("/slow2")
        assert not session.unreachable, "two timeouts with an answer between them latched"

        await get("/slow3")
        assert session.unreachable
        assert await get("/fine2") is None


async def test_probe_outcome_classification_and_circuit_state_transitions(caplog) -> None:
    from tool_eval_bench.utils.engine_probe import (
        ProbeSession,
        _probe_get_outcome,
        _ProbeCircuitState,
        _ProbeOutcomeKind,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            return httpx.Response(404)
        if request.url.path.startswith("/slow"):
            raise httpx.ReadTimeout("slow", request=request)
        if request.url.path == "/proto":
            raise httpx.RemoteProtocolError("bad http", request=request)
        if request.url.path == "/down":
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/oserr":
            raise OSError("network down")
        raise AssertionError(f"unexpected path: {request.url.path}")

    async with _REAL_CLIENT(transport=httpx.MockTransport(handler)) as client:
        session = ProbeSession(client)
        assert session.circuit_state is _ProbeCircuitState.HEALTHY

        ok = await _probe_get_outcome(session, "http://test/ok", headers={}, what="/ok")
        assert ok.kind is _ProbeOutcomeKind.RESPONSE and ok.response is not None
        assert session.circuit_state is _ProbeCircuitState.HEALTHY

        proto_ok = await _probe_get_outcome(session, "http://test/proto", headers={}, what="/proto")
        assert proto_ok.kind is _ProbeOutcomeKind.HTTP_FAILED and proto_ok.response is None
        assert session.circuit_state is _ProbeCircuitState.HEALTHY

        slow1 = await _probe_get_outcome(session, "http://test/slow1", headers={}, what="/slow1")
        assert slow1.kind is _ProbeOutcomeKind.TIMED_OUT and slow1.response is None
        assert session.circuit_state is _ProbeCircuitState.DEGRADED
        assert not session.unreachable

        # An HTTP protocol failure leaves DEGRADED intact rather than resetting or opening.
        cached_proto = await _probe_get_outcome(
            session, "http://test/proto", headers={}, what="/proto"
        )
        assert cached_proto is proto_ok
        assert session.circuit_state is _ProbeCircuitState.DEGRADED

        # Recovery on a real response resets DEGRADED -> HEALTHY.
        session2 = ProbeSession(client)
        assert (
            await _probe_get_outcome(session2, "http://test/slow1", headers={}, what="/slow1")
        ).kind is _ProbeOutcomeKind.TIMED_OUT
        assert session2.circuit_state is _ProbeCircuitState.DEGRADED
        assert (
            await _probe_get_outcome(session2, "http://test/ok", headers={}, what="/ok")
        ).kind is _ProbeOutcomeKind.RESPONSE
        assert session2.circuit_state is _ProbeCircuitState.HEALTHY

        # Two consecutive timeouts open the breaker; further uncached fetches short-circuit.
        with caplog.at_level(logging.INFO, logger="tool_eval_bench.utils.engine_probe"):
            slow2 = await _probe_get_outcome(
                session, "http://test/slow2", headers={}, what="/slow2"
            )
        assert slow2.kind is _ProbeOutcomeKind.TIMED_OUT
        assert session.circuit_state is _ProbeCircuitState.OPEN
        assert session.unreachable
        short = await _probe_get_outcome(session, "http://test/down", headers={}, what="/down")
        assert short.kind is _ProbeOutcomeKind.UNREACHABLE and short.response is None
        assert session.outcome("http://test/down", headers={}) is None
        assert session.outcome("http://test/slow2", headers={}) is slow2
        # Confirm ConnectError and non-timeout OSError each open a fresh session as UNREACHABLE.
        for path in ("/down", "/oserr"):
            fresh = ProbeSession(client)
            err = await _probe_get_outcome(fresh, f"http://test{path}", headers={}, what=path)
            assert err.kind is _ProbeOutcomeKind.UNREACHABLE
            assert fresh.circuit_state is _ProbeCircuitState.OPEN


async def test_concurrent_probe_completion_after_open_keeps_latch_and_logs_once(caplog) -> None:
    from tool_eval_bench.utils.engine_probe import (
        ProbeSession,
        _probe_get_outcome,
        _ProbeCircuitState,
        _ProbeOutcomeKind,
    )

    gate = asyncio.Event()
    started = asyncio.Event()

    class _ConcurrentClient:
        async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            if url.endswith("/slow-flight"):
                started.set()
                await gate.wait()
                return httpx.Response(200, request=httpx.Request("GET", url))
            raise httpx.ReadTimeout("timed out", request=httpx.Request("GET", url))

    session = ProbeSession(_ConcurrentClient())
    in_flight = asyncio.create_task(
        _probe_get_outcome(session, "http://test/slow-flight", headers={}, what="/slow-flight")
    )
    await started.wait()

    with caplog.at_level(logging.INFO, logger="tool_eval_bench.utils.engine_probe"):
        await _probe_get_outcome(session, "http://test/t1", headers={}, what="/t1")
        await _probe_get_outcome(session, "http://test/t2", headers={}, what="/t2")
        assert session.circuit_state is _ProbeCircuitState.OPEN
        gate.set()
        late = await in_flight

    assert late.kind is _ProbeOutcomeKind.RESPONSE
    assert session.circuit_state is _ProbeCircuitState.OPEN
    assert session.unreachable
    info_logs = [
        r
        for r in caplog.records
        if r.name == "tool_eval_bench.utils.engine_probe" and r.levelno == logging.INFO
    ]
    assert len(info_logs) == 1


async def test_a_silent_server_still_lets_an_api_run_start(monkeypatch) -> None:
    scenario = next(s for s in ALL_SCENARIOS if s.id == "TC-01")
    summary = score_results([ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok")], [scenario])
    run_all = AsyncMock(return_value=summary)
    monkeypatch.setattr(service_module, "run_all_scenarios", run_all)
    monkeypatch.setattr(BenchmarkService, "_adapter_for", lambda *a, **k: object())
    paths = _serve(monkeypatch, _hang(httpx.ReadTimeout))

    result = await run_benchmark(
        model="m", base_url="http://test", scenarios=[scenario], persist=False
    )

    run_all.assert_awaited_once()
    assert result["status"] == "completed"
    assert result["metadata"]["backend"] == "unknown"
    # Backend detection and run-context collection share a ProbeOutcomeCache,
    # so the OPEN circuit latched after two timeouts skips run-context probes.
    assert paths == ["/metrics", "/version"]


def test_probe_outcome_cache_shares_across_separate_event_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        return httpx.Response(404, request=request)

    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw),
    )

    cache = metadata.ProbeOutcomeCache()
    assert asyncio.run(metadata.probe_backend_hint("http://test", probe_cache=cache)) is None
    assert (
        asyncio.run(metadata._probe_engine("http://test", None, "unknown", probe_cache=cache)) == {}
    )
    assert len(requested) == len(LADDER)
    assert set(requested) == LADDER


async def test_collect_run_context_overlaps_git_sha_with_engine_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    git_started = threading.Event()
    probe_started = threading.Event()
    both_started = threading.Event()

    def fake_git_sha() -> str:
        git_started.set()
        if probe_started.is_set():
            both_started.set()
        assert both_started.wait(timeout=2.0), "_git_sha did not overlap with _probe_engine"
        return "abc1234"

    async def fake_probe_engine(*args: object, **kwargs: object) -> dict[str, object]:
        probe_started.set()
        if git_started.is_set():
            both_started.set()
        # Wait on the shared threading.Event in a worker thread without blocking the loop.
        assert await asyncio.to_thread(both_started.wait, 2.0), (
            "_probe_engine did not overlap with _git_sha"
        )
        return {"engine_name": "vLLM"}

    monkeypatch.setattr(metadata, "_git_sha", fake_git_sha)
    monkeypatch.setattr(metadata, "_probe_engine", fake_probe_engine)

    ctx = await metadata.collect_run_context(model="m", backend="vllm", base_url="http://test")
    assert ctx.git_sha == "abc1234"
    assert ctx.engine_name == "vLLM"


async def test_probe_backend_hint_fans_out_when_models_response_is_preseeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[str] = []
    started = asyncio.Event()
    in_flight = 0

    class _BarrierClient:
        async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            nonlocal in_flight
            path = httpx.URL(url).path
            requested.append(path)
            if path in {"/metrics", "/version"}:
                in_flight += 1
                if in_flight == 2:
                    started.set()
                await asyncio.wait_for(started.wait(), timeout=2.0)
            return httpx.Response(404, request=httpx.Request("GET", url))

        async def __aenter__(self) -> _BarrierClient:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(metadata.httpx, "AsyncClient", lambda **_: _BarrierClient())
    cache = metadata.ProbeOutcomeCache()
    cache.seed_response(
        "http://test/v1/models",
        httpx.Response(
            200,
            json={"data": [{"id": "m", "owned_by": "local"}]},
            headers={"Server": "Splash"},
            request=httpx.Request("GET", "http://test/v1/models"),
        ),
    )

    assert await metadata.probe_backend_hint("http://test", probe_cache=cache) == (
        "splash",
        "Splash",
    )
    assert set(requested) == {"/metrics", "/version"}
    assert "/v1/models" not in requested


async def test_a_real_socket_that_never_answers_costs_two_timeouts(monkeypatch) -> None:
    """End to end over TCP: httpx raises ReadTimeout and the ladder stops."""
    connections = 0

    async def accept_and_ignore(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal connections
        connections += 1
        try:
            await reader.read()  # until the client gives up and closes
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()

    server = await asyncio.start_server(accept_and_ignore, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(metadata, "_PROBE_TIMEOUT", 0.05)
    try:
        started = time.monotonic()
        assert await metadata.probe_backend_hint(f"http://127.0.0.1:{port}") is None
        elapsed = time.monotonic() - started
    finally:
        server.close()
        await server.wait_closed()

    assert connections == 2
    # The full ladder is six rungs, 0.30 s at this timeout; 1.5 s leaves ample CI slack.
    assert elapsed < 1.5


async def test_a_body_that_trickles_forever_is_cut_off_at_the_probe_timeout(monkeypatch) -> None:
    """httpx's timeout is per read, so a server that drips its body never trips it.

    Each probe must still end at ``_PROBE_TIMEOUT``, and the overrun must count
    as a timeout: two in a row end the ladder, not one (the builtin
    ``TimeoutError`` is an ``OSError``, which would latch it at once).
    """
    connections = 0

    async def drip(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal connections
        connections += 1
        try:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\n\r\n")
            while True:
                writer.write(b"x")
                await writer.drain()
                await asyncio.sleep(0.005)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()

    server = await asyncio.start_server(drip, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(metadata, "_PROBE_TIMEOUT", 0.05)
    try:
        started = time.monotonic()
        # The outer bound only keeps a regression from hanging the suite.
        hint = await asyncio.wait_for(metadata.probe_backend_hint(f"http://127.0.0.1:{port}"), 10)
        elapsed = time.monotonic() - started
    finally:
        server.close()
        await server.wait_closed()

    assert hint is None
    assert connections == 2
    assert elapsed < 1.5


# ---------------------------------------------------------------------------
# Tool-choice probe CLI/API integration & warmup/preflight hint fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode_flags", [[], ["--no-live"], ["--json"]], ids=["live", "plain", "json"]
)
@pytest.mark.parametrize("disable_probe", [False, True])
def test_cli_runs_tc45_and_reports_actual_exclusions_under_probe_failure(
    mode_flags: list[str],
    disable_probe: bool,
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    import os
    import re
    import sys
    from pathlib import Path
    from typing import Any

    from tests.conftest import open_repository
    from tool_eval_bench.cli import dispatch, helpers, session_setup
    from tool_eval_bench.domain.adapters import (
        BackendAdapter,
        ChatCompletionResult,
        ProviderToolCall,
    )

    class _ProbeFailAd(BackendAdapter):
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        async def chat_completion(self, **kwargs: object) -> ChatCompletionResult:
            self.requests.append(kwargs)
            tools = kwargs.get("tools") or []
            if tools and tools[0]["function"]["name"] == "probe_ping":
                return ChatCompletionResult(
                    content="unfinished",
                    finish_reason="length",
                    completion_tokens=kwargs["max_tokens"],
                )
            if not tools:
                return ChatCompletionResult(
                    content="server unavailable", transport_error_status=500
                )
            if any(m["role"] == "tool" for m in kwargs["messages"]):
                return ChatCompletionResult(content="56", finish_reason="stop")
            return ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall("calc", "calculator", json.dumps({"expression": "7 * 8"}))
                ],
                finish_reason="tool_calls",
            )

    ad = _ProbeFailAd()

    async def no_meta(*_a: object, **_k: object) -> dict[str, Any]:
        return {}

    for key in list(os.environ):
        if key.startswith("TOOL_EVAL_"):
            monkeypatch.delenv(key)
    root = Path(str(tmp_path))
    monkeypatch.chdir(root)
    monkeypatch.setattr(BenchmarkService, "_adapter_for", lambda *a, **kw: ad)
    monkeypatch.setattr(service_module, "_collect_metadata_safe", no_meta)
    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(session_setup, "_build_run_context", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "--base-url",
            "http://localhost:9999",
            "--model",
            "probe-test",
            "--backend",
            "vllm",
            "--scenarios",
            "TC-45",
            "TC-64",
            "--parallel",
            "4",
            "--no-preflight",
            "--no-warmup",
            "--output-dir",
            str(root / "runs"),
            *(["--no-probe-engine"] if disable_probe else []),
            *mode_flags,
        ],
    )
    dispatch.main()
    out = capsys.readouterr().out
    (stored,) = open_repository(db_path=str(root / "data" / "benchmarks.sqlite")).list()
    scores = stored["scores"]
    assert (
        scores["excluded_scenarios"] == ["TC-64"]
        and scores["max_points"] == scores["total_points"] == 2
    )
    tc45 = {r["scenario_id"]: r for r in scores["scenario_results"]}["TC-45"]
    assert (
        tc45["status"] == "pass"
        and ("probe disabled" if disable_probe else "inconclusive")
        in tc45["diagnostics"]["tool_choice"]
    )
    assert len(ad.requests) == (3 if disable_probe else 5)
    if not disable_probe:
        assert [r["max_tokens"] for r in ad.requests[:2]] == [256, 4096]
    assert any(p.suffix == ".md" for p in (root / "runs").rglob("*"))
    if "--json" in mode_flags:
        assert json.loads(out)["scores"]["excluded_scenarios"] == ["TC-64"]
    else:
        assert re.search(r"1 scenario\(s\) excluded.*?TC-64", out, re.DOTALL)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_engine", [False, True])
async def test_api_probe_setting_reaches_execution(
    probe_engine: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from typing import Any

    import tool_eval_bench.api as api
    from tool_eval_bench.domain.adapters import (
        BackendAdapter,
        ChatCompletionResult,
        ProviderToolCall,
    )

    class _ProbeFailAd(BackendAdapter):
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        async def chat_completion(self, **kwargs: object) -> ChatCompletionResult:
            self.requests.append(kwargs)
            tools = kwargs.get("tools") or []
            if tools and tools[0]["function"]["name"] == "probe_ping":
                return ChatCompletionResult(
                    content="unfinished",
                    finish_reason="length",
                    completion_tokens=kwargs["max_tokens"],
                )
            if any(m["role"] == "tool" for m in kwargs["messages"]):
                return ChatCompletionResult(content="56", finish_reason="stop")
            return ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall("calc", "calculator", json.dumps({"expression": "7 * 8"}))
                ],
                finish_reason="tool_calls",
            )

    ad = _ProbeFailAd()

    async def no_meta(*_a: object, **_k: object) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(BenchmarkService, "_adapter_for", lambda *a, **kw: ad)
    monkeypatch.setattr(service_module, "_collect_metadata_safe", no_meta)
    monkeypatch.setattr(api, "build_run_context", no_meta)
    res = await api.run_benchmark(
        model="probe-test",
        backend="vllm",
        base_url="http://localhost:9999",
        scenarios=[s for s in ALL_SCENARIOS if s.id == "TC-45"],
        probe_engine=probe_engine,
        persist=False,
    )
    assert res["scores"]["max_points"] == res["scores"]["total_points"] == 2
    assert len(ad.requests) == (4 if probe_engine else 2)


@pytest.mark.asyncio
async def test_warmup_hint_fallback_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    from tool_eval_bench.runner import throughput

    class _Resp:
        def __init__(self, status_code: int, text: str = "unknown field") -> None:
            self.status_code, self.text = status_code, text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _RecClient:
        def __init__(self, reject_key: str | None = None, status_code: int = 400) -> None:
            self._reject_key, self._status_code = reject_key, status_code
            self.calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
            self.completion_url = "http://server/v1/chat/completions"
            self.completion_headers: dict[str, str] = {}

        async def __aenter__(self) -> _RecClient:
            return self

        async def __aexit__(self, *a: object) -> None:
            return None

        async def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            self.calls.append((url, json, headers))
            if self._reject_key is not None and self._reject_key in json:
                msg = (
                    "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    if self._reject_key == "max_tokens"
                    else "unknown field"
                )
                return _Resp(self._status_code, msg)
            return _Resp(200)

        async def completion(self, payload: dict[str, Any]) -> _Resp:
            return await self.post(
                self.completion_url, json=payload, headers=self.completion_headers
            )

        def factory(self, **kw: Any) -> _RecClient:
            self.completion_url = kw.get("completion_url") or "http://server/v1/chat/completions"
            self.completion_headers = kw.get("completion_headers") or {}
            return self

    for code in (400, 422):
        c1 = _RecClient("chat_template_kwargs", status_code=code)
        assert (
            await throughput.warmup("http://server/v1", "m", "key", client_factory=c1.factory) >= 0
        )
        assert (
            len(c1.calls) == 2
            and "chat_template_kwargs" in c1.calls[0][1]
            and "chat_template_kwargs" not in c1.calls[1][1]
        )
        assert (
            c1.calls[1][1]["model"] == "m"
            and c1.calls[1][1]["max_tokens"] == throughput.WARMUP_MAX_TOKENS
        )

    c_tok = _RecClient("max_tokens")
    tok_cfg = throughput.TokenizerConfig()
    await throughput.warmup("http://server/v1", "m", tok_cfg=tok_cfg, client_factory=c_tok.factory)
    assert len(c_tok.calls) == 2 and "max_tokens" not in c_tok.calls[1][1]
    assert (
        c_tok.calls[1][1]["max_completion_tokens"] == throughput.WARMUP_MAX_TOKENS
        and tok_cfg.output_token_field == "max_completion_tokens"
    )

    class _RejectBoth(_RecClient):
        async def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            self.calls.append((url, json, headers))
            if "chat_template_kwargs" in json:
                return _Resp(400)
            if "max_tokens" in json:
                return _Resp(
                    400, "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                )
            return _Resp(200)

    c_both = _RejectBoth()
    await throughput.warmup("http://server/v1", "m", client_factory=c_both.factory)
    assert (
        len(c_both.calls) == 3
        and "chat_template_kwargs" not in c_both.calls[1][1]
        and c_both.calls[2][1]["max_completion_tokens"] == throughput.WARMUP_MAX_TOKENS
    )

    class _Exhausted(_RecClient):
        async def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]) -> _Resp:
            self.calls.append((url, json, headers))
            if "max_tokens" in json:
                return _Resp(
                    400, "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                )
            if "chat_template_kwargs" in json:
                return _Resp(400)
            return _Resp(
                400,
                "Could not finish the message because max_tokens or model output limit was reached.",
            )

    c_exh = _Exhausted()
    assert (
        await throughput.warmup("http://server/v1", "reasoning-model", client_factory=c_exh.factory)
        >= 0
        and len(c_exh.calls) == 3
    )

    c_bad = _RecClient("model")
    with pytest.raises(RuntimeError, match="HTTP 400"):
        await throughput.warmup("http://server/v1", "m", client_factory=c_bad.factory)
    assert len(c_bad.calls) == 2

    c_gem = _RecClient("contents")
    with pytest.raises(RuntimeError, match="HTTP 400"):
        await throughput.warmup(
            "ignored",
            "m",
            request=("http://gemini/models/m:generateContent", {"contents": []}, {}),
            client_factory=c_gem.factory,
        )
    assert len(c_gem.calls) == 1

    c_ok = _RecClient()
    await throughput.warmup("http://server/v1", "m", client_factory=c_ok.factory)
    assert len(c_ok.calls) == 1

    c_500 = _RecClient("chat_template_kwargs", status_code=500)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await throughput.warmup("http://server/v1", "m", client_factory=c_500.factory)
    assert len(c_500.calls) == 1

    c_req = _RecClient()
    req = (
        "http://gemini/v1beta/models/m:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": "Say hello."}]}]},
        {"x-goog-api-key": "k"},
    )
    await throughput.warmup("ignored", "m", "ignored", request=req, client_factory=c_req.factory)
    assert c_req.calls[0] == req

    stripped = throughput._without_optional_hints(
        {
            "contents": [{"role": "user", "parts": [{"text": "Say hello."}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
    )
    assert (
        stripped is not None
        and "thinkingConfig" not in stripped["generationConfig"]
        and stripped["generationConfig"]["maxOutputTokens"] == 4
    )
    assert throughput._without_optional_hints({"model": "m"}) is None


def test_warmup_and_preflight_cli_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    from rich.console import Console

    from tests.coverage_helpers import async_return
    from tool_eval_bench.cli import probe
    from tool_eval_bench.runner import throughput

    observed: dict[str, Any] = {}

    async def rec_warm(*_a: object, **kw: object) -> float:
        observed.update(kw)
        return 1.0

    with monkeypatch.context() as mp:
        mp.setattr(throughput, "warmup", rec_warm)
        probe.warmup_server(
            Console(),
            "http://server/v1",
            "reasoning-model",
            None,
            temperature=1.0,
            extra_params={"reasoning_effort": "low", "chat_template_kwargs": {"thinking": True}},
        )
        assert (
            observed["request"][1]["temperature"] == 1.0
            and observed["request"][1]["reasoning_effort"] == "low"
        )

    class _CliClient:
        mode = "ok"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def post(self, url, **kwargs):
            if self.mode == "connect":
                raise httpx.ConnectError("down")
            if self.mode == "error":
                raise RuntimeError("unexpected")
            if self.mode == "blank_error":
                raise RuntimeError()
            req = httpx.Request("POST", url)
            if self.mode == "http":
                return httpx.Response(500, text="bad", request=req)
            observed["last_url"], observed["last_post"] = url, kwargs
            return httpx.Response(200, json={"choices": [{}]}, request=req)

    cl = _CliClient()
    console = Console(record=True)
    with monkeypatch.context() as mp:
        mp.setattr(httpx, "AsyncClient", lambda **kw: (observed.update({"client_kw": kw}), cl)[1])
        probe.preflight_model_check(
            console,
            "http://server/v1",
            "m",
            "key",
            timeout_seconds=17.5,
            temperature=0.4,
            extra_params={"reasoning_effort": "low", "top_p": 0.9},
        )
        assert observed["client_kw"] == {"timeout": 17.5}
        p = observed["last_post"]["json"]
        assert (p["reasoning_effort"], p["top_p"], p["temperature"], p["model"]) == (
            "low",
            0.9,
            0.4,
            "m",
        )
        for mode, code in (("http", 3), ("connect", 2), ("error", 3), ("blank_error", 3)):
            cl.mode = mode
            with pytest.raises(SystemExit) as exc:
                probe.preflight_model_check(console, "url", "m", None)
            assert exc.value.code == code
        assert "RuntimeError" in console.export_text()

        mp.setattr(throughput, "warmup", async_return(20_000))
        probe.warmup_server(console, "url", "m", None)
        mp.setattr(throughput, "warmup", async_return(10))
        probe.warmup_server(console, "url", "m", None)

        async def fail(*_a, **_kw):
            raise RuntimeError()

        mp.setattr(throughput, "warmup", fail)
        probe.warmup_server(console, "url", "m", None)
        assert "Warm-up failed" in console.export_text()

        async def fail_http(*_a, **_kw):
            req = httpx.Request("POST", "http://server/v1/chat/completions")
            raise httpx.HTTPStatusError(
                "bad req",
                request=req,
                response=httpx.Response(400, text="provider detail", request=req),
            )

        mp.setattr(throughput, "warmup", fail_http)
        probe.warmup_server(console, "url", "m", None)
        assert "provider detail" in console.export_text()

    for reply_code, reply_msg in (
        (200, None),
        (400, "Could not finish the message because max_tokens or model output limit was reached."),
    ):
        bodies: list[dict] = []

        class _RetryCl:
            def __init__(
                self,
                _bodies: list[dict] = bodies,
                _code: int = reply_code,
                _msg: str | None = reply_msg,
            ) -> None:
                self._bodies = _bodies
                self._code = _code
                self._msg = _msg

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

            async def post(self, url, *, json, headers):
                self._bodies.append(json)
                req = httpx.Request("POST", url)
                if "max_tokens" in json:
                    return httpx.Response(
                        400,
                        json={
                            "error": {
                                "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                            }
                        },
                        request=req,
                    )
                if self._code == 200:
                    return httpx.Response(200, json={"choices": [{}]})
                return httpx.Response(400, json={"error": {"message": self._msg}}, request=req)

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _RetryCl())
        probe.preflight_model_check(Console(), "http://server/v1", "m", None)
        assert (
            len(bodies) == 2
            and bodies[1]["max_completion_tokens"] == 1
            and "max_tokens" not in bodies[1]
        )


def test_check_cache_and_latency_and_run_probe_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: pytest.TempPathFactory,
) -> None:
    import json
    from io import StringIO
    from pathlib import Path
    from types import SimpleNamespace

    from rich.console import Console

    from tool_eval_bench.cli import model_probe, probe
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.domain.adapters import (
        BackendAdapter,
        ChatCompletionResult,
        ProviderToolCall,
    )
    from tool_eval_bench.runner.latency_probe import (
        ApiTelemetryCheck,
        CacheRestoreResult,
        IdleBaseline,
        LatencyModelFit,
        LatencyProbeReport,
    )
    from tool_eval_bench.runner.orchestrator import ToolCallWireProbe
    from tool_eval_bench.runner.template_probe import ChatTemplateProbe, TemplateProbeCheck

    # Preflight non-JSON 200 and headless fail path
    class _HtmlCliClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def post(self, url, **kwargs):
            return httpx.Response(
                200,
                text="<html>proxy</html>",
                headers={"Content-Type": "text/html"},
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _HtmlCliClient())
    with pytest.raises(SystemExit) as html_exc:
        probe.preflight_model_check(
            Console(quiet=True), "http://server/v1", "m", None, headless=True
        )
    assert html_exc.value.code == 2
    assert json.loads(capsys.readouterr().err.strip())["error"] == "invalid_response"

    # check_tool_call_wire_parsing and check_chat_template_fidelity via probe module
    class _ProbeAdapter(BackendAdapter):
        def __init__(self, responses: list[ChatCompletionResult]) -> None:
            self._responses = list(responses)
            self.closed = False

        async def chat_completion(self, **kwargs: object) -> ChatCompletionResult:
            return self._responses.pop(0)

        async def aclose(self) -> None:
            self.closed = True

    owned_tool = _ProbeAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall("c1", "probe_ping", '{"value": "ok"}')],
                finish_reason="tool_calls",
            )
        ]
    )
    monkeypatch.setattr(probe, "build_adapter", lambda *a, **kw: owned_tool)
    tool_buf = StringIO()
    tp_ok = probe.check_tool_call_wire_parsing(
        Console(file=tool_buf, width=160, no_color=True), "http://localhost:8000/v1", "qwen3", None
    )
    assert tp_ok.parsed is True and owned_tool.closed is True

    fail_tool = _ProbeAdapter(
        [
            ChatCompletionResult(
                content='<tool_call>{"name":"probe_ping","arguments":{"value":"ok"}}</tool_call>',
                finish_reason="stop",
            )
        ]
    )
    with pytest.raises(SystemExit) as tp_fail_exc:
        probe.check_tool_call_wire_parsing(
            Console(file=StringIO(), width=160, no_color=True),
            "http://localhost:8000/v1",
            "qwen3",
            None,
            backend="vllm",
            headless=True,
            adapter=fail_tool,
            exit_on_failure=True,
        )
    assert tp_fail_exc.value.code == 1
    assert json.loads(capsys.readouterr().err.strip())["event"] == "tool_call_probe"

    tok_file = Path(str(tmp_path)) / "tokenizer.json"
    tok_file.write_text(
        json.dumps({"added_tokens": [{"id": 1, "content": "<|eot|>", "special": True}]}),
        encoding="utf-8",
    )
    tpl_ok = _ProbeAdapter(
        [
            ChatCompletionResult(content="ALPHA-7942", finish_reason="stop"),
            ChatCompletionResult(content="ALPHA-7942", finish_reason="stop"),
            ChatCompletionResult(content="COBALT-41 AMBER-88", finish_reason="stop"),
            ChatCompletionResult(content="COBALT-41 AMBER-88", finish_reason="stop"),
        ]
    )
    tpl_buf = StringIO()
    tpl_res = probe.check_chat_template_fidelity(
        Console(file=tpl_buf, width=160, no_color=True),
        "http://localhost:8000/v1",
        "qwen3",
        None,
        tokenizer=str(tok_file),
        adapter=tpl_ok,
    )
    assert tpl_res.passed is True and "Chat-template fidelity verified" in tpl_buf.getvalue()

    tpl_fail = _ProbeAdapter(
        [
            ChatCompletionResult(content="ALPHA-7942<|eot|>", finish_reason="stop"),
            ChatCompletionResult(content="ALPHA-7942", finish_reason="stop"),
            ChatCompletionResult(content="COBALT-41 AMBER-88", finish_reason="stop"),
            ChatCompletionResult(content="COBALT-41 AMBER-88", finish_reason="stop"),
        ]
    )
    with pytest.raises(SystemExit) as tpl_fail_exc:
        probe.check_chat_template_fidelity(
            Console(file=StringIO(), width=160, no_color=True),
            "http://localhost:8000/v1",
            "qwen3",
            None,
            tokenizer=str(tok_file),
            headless=True,
            adapter=tpl_fail,
            exit_on_failure=True,
        )
    assert tpl_fail_exc.value.code == 1
    assert json.loads(capsys.readouterr().err.strip())["event"] == "template_probe"

    sample_report = LatencyProbeReport(
        model="qwen3",
        base_url="http://***:8000/v1",
        quick=False,
        full=True,
        telemetry=ApiTelemetryCheck(
            usage_present=True,
            cached_tokens_reported=True,
            reasoning_tokens_reported=True,
            timings_present=True,
            stream_buffered=True,
            prompt_tokens=100,
            completion_tokens=20,
            ttft_ms=15.0,
            total_ms=80.0,
        ),
        idle_baseline=IdleBaseline(
            requests=8, successful_requests=8, median_ttft_ms=14.5, p90_ttft_ms=22.0
        ),
        cache_restore=CacheRestoreResult(
            prompt_tokens=1792,
            cold_ttft_ms=420.0,
            cached_ttft_ms=28.0,
            speedup_ratio=15.0,
            hit_cached_tokens=1728,
            cache_hit_rate=0.964,
            kv_block_size=64,
        ),
        latency_model=LatencyModelFit(fixed_s=0.014, fresh_s_per_token=0.0005),
        passed=True,
    )

    monkeypatch.setattr(
        probe, "run_latency_probe", lambda *a, **kw: asyncio.sleep(0, result=sample_report)
    )
    buf = StringIO()
    con = Console(file=buf, width=160, no_color=True)
    res = probe.check_cache_and_latency(
        con, "http://secret.internal:8000/v1", "qwen3", None, full=True
    )
    rendered = buf.getvalue()
    assert res is sample_report
    assert "Idle TTFT (median / p90)" in rendered and "14.5 ms / 22.0 ms" in rendered
    assert "15.00x" in rendered and "96.4%" in rendered and "64 tokens" in rendered
    assert "Fixed (s)" in rendered and "0.0140" in rendered
    assert "Stream buffering detected" in rendered

    # Failed check_cache_and_latency with headless JSONL + exit_on_failure
    failed_report = LatencyProbeReport(
        model="qwen3",
        base_url="http://***:8000/v1",
        quick=False,
        full=False,
        telemetry=ApiTelemetryCheck(error="connect failed to http://user:pw@secret.internal:8000"),
        idle_baseline=IdleBaseline(),
        cache_restore=CacheRestoreResult(error="failed"),
        passed=False,
    )
    monkeypatch.setattr(
        probe, "run_latency_probe", lambda *a, **kw: asyncio.sleep(0, result=failed_report)
    )
    with pytest.raises(SystemExit) as exc_fail:
        probe.check_cache_and_latency(
            con,
            "http://user:pw@secret.internal:8000/v1",
            "qwen3",
            None,
            headless=True,
            exit_on_failure=True,
        )
    assert exc_fail.value.code == 1
    ev = json.loads(capsys.readouterr().err.strip())
    assert ev["event"] == "cache_latency_probe" and ev["status"] == "failed"

    # Exception in run_latency_probe is caught and redacted in console mode
    async def boom(*_a: object, **_kw: object) -> LatencyProbeReport:
        raise RuntimeError("boom http://user:pw@secret.internal:8000/v1")

    monkeypatch.setattr(probe, "run_latency_probe", boom)
    err_buf = StringIO()
    err_rep = probe.check_cache_and_latency(
        Console(file=err_buf, width=160, no_color=True),
        "http://user:pw@secret.internal:8000/v1",
        "qwen3",
        None,
        display_url="http://***:8000/v1",
    )
    assert err_rep.passed is False
    assert "secret.internal" not in err_buf.getvalue() and "pw" not in err_buf.getvalue()

    # run_probe_mode --probe-full --json emits stderr JSONL + ONE strict stdout probe_summary
    endpoint = SimpleNamespace(
        base_url="http://user:hunter2@gpu.internal:8000/v1",
        api_key="k",
        model="qwen3",
        backend="vllm",
        wire_format="openai",
        probe_headers=None,
    )
    parser = make_parser()
    monkeypatch.setattr(model_probe, "_probe_server", lambda *a, **kw: None)
    plain_args = parser.parse_args(["--probe", "--base-url", "http://gpu.test:8000"])
    probe.run_probe_mode(plain_args, Console(quiet=True), endpoint, parser=parser)

    monkeypatch.setattr(model_probe, "probe_server_models", lambda *a, **kw: ["qwen3"])
    monkeypatch.setattr(
        probe,
        "check_tool_call_wire_parsing",
        lambda *a, **kw: ToolCallWireProbe(parsed=True, arguments_intact=True, detail="ok"),
    )
    monkeypatch.setattr(
        probe,
        "check_chat_template_fidelity",
        lambda *a, **kw: ChatTemplateProbe(
            passed=True,
            diagnosis="ok",
            detail="all passed",
            checks=(TemplateProbeCheck("tool_replay", True, True, ("A",), "ok"),),
        ),
    )
    seen_cache_kw: dict[str, object] = {}

    def fake_cache(*a: object, **kw: object) -> LatencyProbeReport:
        seen_cache_kw.update(kw)
        probe.emit_event(
            {"event": "cache_latency_probe", "status": "ok", **sample_report.to_dict()}
        )
        return sample_report

    monkeypatch.setattr(probe, "check_cache_and_latency", fake_cache)
    args = parser.parse_args(["--probe", "--json", "--base-url", "http://gpu.test:8000"])
    args.probe_full = True
    args.probe_quick = False
    with pytest.raises(SystemExit) as exc_full:
        probe.run_probe_mode(args, Console(quiet=True), endpoint, parser=parser)
    assert exc_full.value.code == 0
    assert seen_cache_kw["full"] is True
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip())
    assert summary["event"] == "probe_summary"
    assert summary["status"] == "ok" and summary["passed"] is True
    assert summary["model"] == "qwen3"
    assert summary["base_url"] == "http://***:8000/v1"
    assert "hunter2" not in captured.out and "gpu.internal" not in captured.out
    assert set(summary["checks"]) == {"tools", "template", "cache"}
    stderr_events = [json.loads(ln) for ln in captured.err.splitlines() if ln.strip()]
    assert [e["event"] for e in stderr_events] == ["cache_latency_probe"]

    # Unresolved model with --check-cache --json and console mode
    monkeypatch.setattr(model_probe, "probe_server_models", lambda *a, **kw: [])
    endpoint_no_model = SimpleNamespace(**{**vars(endpoint), "model": None})
    args_cache = parser.parse_args(["--probe", "--json", "--base-url", "http://gpu.test:8000"])
    args_cache.check_cache = True
    with pytest.raises(SystemExit) as exc_nm:
        probe.run_probe_mode(args_cache, Console(quiet=True), endpoint_no_model, parser=parser)
    assert exc_nm.value.code == 1
    nm_cap = capsys.readouterr()
    nm_summary = json.loads(nm_cap.out.strip())
    assert nm_summary["event"] == "probe_summary" and nm_summary["status"] == "failed"
    assert "cache" in nm_summary["checks"]
    assert "hunter2" not in nm_cap.out and "gpu.internal" not in nm_cap.out
    nm_err = [json.loads(ln) for ln in nm_cap.err.splitlines() if ln.strip()]
    assert [e["event"] for e in nm_err] == ["cache_latency_probe"]

    args_nm_con = parser.parse_args(["--probe", "--base-url", "http://gpu.test:8000"])
    args_nm_con.check_tools = True
    args_nm_con.check_template = True
    args_nm_con.check_cache = True
    nm_buf = StringIO()
    with pytest.raises(SystemExit) as exc_nm_con:
        probe.run_probe_mode(
            args_nm_con,
            Console(file=nm_buf, width=160, no_color=True),
            endpoint_no_model,
            parser=parser,
        )
    assert exc_nm_con.value.code == 1
    assert "cache and latency behavior" in nm_buf.getvalue()

    # probe --quick alone activates quick cache/latency check and emits probe_summary
    seen_cache_kw.clear()
    args_q = parser.parse_args(["--probe", "--json", "--base-url", "http://gpu.test:8000"])
    args_q.probe_quick = True
    with pytest.raises(SystemExit) as exc_q:
        probe.run_probe_mode(args_q, Console(quiet=True), endpoint, parser=parser)
    assert exc_q.value.code == 0
    assert seen_cache_kw["quick"] is True and seen_cache_kw["full"] is False
    q_sum = json.loads(capsys.readouterr().out.strip())
    assert q_sum["event"] == "probe_summary" and "cache" in q_sum["checks"]

    # Non-OpenAI probe --full skips cache probe without failing tools/template
    ep_gemini = SimpleNamespace(**{**vars(endpoint), "wire_format": "gemini"})
    args_gem = parser.parse_args(["--probe", "--json", "--base-url", "http://gpu.test:8000"])
    args_gem.probe_full = True
    with pytest.raises(SystemExit) as exc_gem:
        probe.run_probe_mode(args_gem, Console(quiet=True), ep_gemini, parser=parser)
    assert exc_gem.value.code == 0
    gem_cap = capsys.readouterr()
    gem_sum = json.loads(gem_cap.out.strip())
    assert gem_sum["checks"]["cache"]["status"] == "skipped"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ok": True, "rejected": True},
        {"ok": True, "error": "boom"},
        {"ok": True, "error": ""},
        {},
        {"outcome": "ok"},
        {"outcome": "invalid"},
        {"outcome": "OK"},
    ],
)
def test_cell_preflight_result_rejects_invalid_and_empty_args(kwargs: dict[str, object]) -> None:
    from tool_eval_bench.cli.probe import CellPreflightResult

    with pytest.raises(ValueError):
        CellPreflightResult(**kwargs)  # type: ignore[arg-type]


def test_cell_preflight_result_invariants_and_check_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.cli import probe
    from tool_eval_bench.cli.probe import CellPreflightResult, PreflightOutcome

    ok_legacy = CellPreflightResult(ok=True, status_code=200)
    assert (ok_legacy.outcome, ok_legacy.rejected) == (PreflightOutcome.OK, False)
    rej_legacy = CellPreflightResult(ok=False, rejected=True, status_code=422, error="bad")
    assert rej_legacy.outcome is PreflightOutcome.REJECTED
    err_legacy = CellPreflightResult(ok=False, error="down")
    assert (err_legacy.outcome, err_legacy.rejected) == (PreflightOutcome.ERROR, False)

    for outcome, exp_ok, exp_rej, exp_err in (
        (PreflightOutcome.OK, True, False, None),
        (PreflightOutcome.REJECTED, False, True, "bad"),
        (PreflightOutcome.ERROR, False, False, "down"),
    ):
        res = CellPreflightResult(outcome=outcome, error=exp_err)
        assert (res.ok, res.rejected, res.outcome) == (exp_ok, exp_rej, outcome)

    for bad_combo in (
        {"outcome": PreflightOutcome.OK, "ok": False},
        {"outcome": PreflightOutcome.OK, "rejected": True},
        {"outcome": PreflightOutcome.OK, "error": "boom"},
        {"outcome": PreflightOutcome.REJECTED, "ok": True},
        {"outcome": PreflightOutcome.REJECTED, "rejected": False},
        {"outcome": PreflightOutcome.ERROR, "ok": True},
        {"outcome": PreflightOutcome.ERROR, "rejected": True},
    ):
        with pytest.raises(ValueError):
            CellPreflightResult(**bad_combo)  # type: ignore[arg-type]

    responses: list[httpx.Response | Exception] = [
        httpx.Response(200, json={"choices": [{}]}),
        httpx.Response(422, text="unsupported"),
        httpx.Response(503, text="overloaded"),
        httpx.Response(200, text="<html>err</html>", headers={"Content-Type": "text/html"}),
        httpx.ConnectError("refused"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw),
    )
    outcomes = [probe.check_cell_preflight("http://test/v1", "m", None).outcome for _ in range(5)]
    assert outcomes == [
        PreflightOutcome.OK,
        PreflightOutcome.REJECTED,
        PreflightOutcome.ERROR,
        PreflightOutcome.ERROR,
        PreflightOutcome.ERROR,
    ]


def test_run_functional_probes_concurrent_shared_adapter_order_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from io import StringIO
    from types import SimpleNamespace

    from rich.console import Console

    from tool_eval_bench.cli import probe
    from tool_eval_bench.runner.orchestrator import ToolCallWireProbe
    from tool_eval_bench.runner.template_probe import ChatTemplateProbe, TemplateProbeCheck

    built: list[object] = []
    closed = 0

    class _FakeAdapter:
        async def aclose(self) -> None:
            nonlocal closed
            closed += 1

    def fake_build_adapter(*args: object, **kwargs: object) -> _FakeAdapter:
        inst = _FakeAdapter()
        built.append(inst)
        return inst

    monkeypatch.setattr(probe, "build_adapter", fake_build_adapter)
    monkeypatch.setattr(
        probe, "resolve_tokenizer", lambda *a, **kw: SimpleNamespace(path=None, source="builtin")
    )

    tools_started: asyncio.Event | None = None
    tpl_started: asyncio.Event | None = None
    adapters_seen: list[object] = []

    async def fake_tool_probe(active: object, **kwargs: object) -> ToolCallWireProbe:
        nonlocal tools_started
        adapters_seen.append(active)
        assert tools_started is not None and tpl_started is not None
        tools_started.set()
        await asyncio.wait_for(tpl_started.wait(), timeout=2.0)
        return ToolCallWireProbe(parsed=True, arguments_intact=True, detail="ok")

    async def fake_tpl_probe(active: object, **kwargs: object) -> ChatTemplateProbe:
        nonlocal tpl_started
        adapters_seen.append(active)
        assert tools_started is not None and tpl_started is not None
        tpl_started.set()
        await asyncio.wait_for(tools_started.wait(), timeout=2.0)
        return ChatTemplateProbe(
            passed=True,
            diagnosis="ok",
            detail="all passed",
            checks=(TemplateProbeCheck("tool_replay", True, True, ("A",), "ok"),),
        )

    orig_with = probe._with_probe_adapter

    def init_events_with(**kw: object) -> object:
        nonlocal tools_started, tpl_started

        async def _wrap(active: object) -> object:
            nonlocal tools_started, tpl_started
            tools_started = asyncio.Event()
            tpl_started = asyncio.Event()
            return await kw["run_check"](active)  # type: ignore[operator]

        return orig_with(**{**kw, "run_check": _wrap})  # type: ignore[arg-type]

    monkeypatch.setattr(probe, "_with_probe_adapter", init_events_with)
    monkeypatch.setattr(probe, "probe_tool_call_parsing", fake_tool_probe)
    monkeypatch.setattr(probe, "probe_chat_template_fidelity", fake_tpl_probe)

    buf = StringIO()
    con = Console(file=buf, width=160, no_color=True)
    res = probe.run_functional_probes(
        con,
        "http://localhost:8000/v1",
        "m",
        None,
        check_tools=True,
        check_template=True,
    )
    assert res.tool_probe is not None and res.template_probe is not None
    assert res.tool_error is None and res.template_error is None
    assert len(built) == 1 and closed == 1
    assert adapters_seen == [built[0], built[0]]
    rendered = buf.getvalue()
    assert rendered.index("Tool-call wire parsing verified") < rendered.index(
        "Chat-template fidelity verified"
    )

    # Error isolation: one failing probe does not drop sibling probe when isolate_errors=True.
    monkeypatch.setattr(probe, "_with_probe_adapter", orig_with)

    async def boom_tools(active: object, **kwargs: object) -> ToolCallWireProbe:
        raise RuntimeError("wire down")

    async def ok_tpl(active: object, **kwargs: object) -> ChatTemplateProbe:
        return ChatTemplateProbe(passed=True, diagnosis="ok", detail="fine", checks=())

    monkeypatch.setattr(probe, "probe_tool_call_parsing", boom_tools)
    monkeypatch.setattr(probe, "probe_chat_template_fidelity", ok_tpl)
    iso = probe.run_functional_probes(
        Console(quiet=True),
        "http://localhost:8000/v1",
        "m",
        None,
        check_tools=True,
        check_template=True,
        isolate_errors=True,
    )
    assert iso.tool_probe is None and isinstance(iso.tool_error, RuntimeError)
    assert iso.template_probe is not None and iso.template_probe.passed is True
    assert iso.template_error is None
    assert len(built) == 2 and closed == 2


def test_run_functional_probes_offloads_tokenizer_parse_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking tokenizer lookup/parse runs via asyncio.to_thread and never stalls sibling tool probe."""
    import asyncio
    import threading
    from io import StringIO
    from types import SimpleNamespace

    from rich.console import Console

    from tool_eval_bench.cli import probe
    from tool_eval_bench.runner.orchestrator import ToolCallWireProbe
    from tool_eval_bench.runner.template_probe import ChatTemplateProbe, TemplateProbeCheck

    class _FakeAdapter:
        async def aclose(self) -> None:
            return None

    main_thread = threading.current_thread()
    tokenizer_started = threading.Event()
    tools_finished = threading.Event()
    tokenizer_threads: list[threading.Thread] = []
    seen_special_tokens: list[frozenset[str]] = []

    def blocking_resolve(*_a: object, **_kw: object) -> object:
        tokenizer_threads.append(threading.current_thread())
        return SimpleNamespace(path="/fake/tokenizer.json", source="explicit")

    def blocking_extract(_path: object) -> frozenset[str]:
        tokenizer_threads.append(threading.current_thread())
        tokenizer_started.set()
        assert tools_finished.wait(timeout=5.0), (
            "sibling tool probe was blocked by synchronous tokenizer extraction on event loop"
        )
        return frozenset({"<|im_end|>"})

    async def fake_tool_probe(active: object, **kwargs: object) -> ToolCallWireProbe:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        while not tokenizer_started.is_set():
            assert loop.time() < deadline, "tokenizer worker thread did not start in time"
            await asyncio.sleep(0)
        tools_finished.set()
        return ToolCallWireProbe(parsed=True, arguments_intact=True, detail="ok")

    async def fake_tpl_probe(active: object, **kwargs: object) -> ChatTemplateProbe:
        tokens = kwargs["special_tokens"]
        assert isinstance(tokens, frozenset)
        seen_special_tokens.append(tokens)
        return ChatTemplateProbe(
            passed=True,
            diagnosis="ok",
            detail="all passed",
            tokenizer_tokens_checked=len(tokens),
            checks=(TemplateProbeCheck("tool_replay", True, True, ("A",), "ok"),),
        )

    monkeypatch.setattr(probe, "build_adapter", lambda *a, **kw: _FakeAdapter())
    monkeypatch.setattr(probe, "resolve_tokenizer", blocking_resolve)
    monkeypatch.setattr(probe, "extract_special_tokens", blocking_extract)
    monkeypatch.setattr(probe, "probe_tool_call_parsing", fake_tool_probe)
    monkeypatch.setattr(probe, "probe_chat_template_fidelity", fake_tpl_probe)

    buf = StringIO()
    res = probe.run_functional_probes(
        Console(file=buf, width=160, no_color=True),
        "http://localhost:8000/v1",
        "m",
        None,
        check_tools=True,
        check_template=True,
        tokenizer="/fake/tokenizer.json",
    )

    assert res.tool_probe is not None and res.tool_probe.parsed is True
    assert res.template_probe is not None and res.template_probe.passed is True
    assert seen_special_tokens == [frozenset({"<|im_end|>"})]
    assert len(tokenizer_threads) == 2
    assert all(thread is not main_thread for thread in tokenizer_threads)
    assert "Checked 1 tokenizer control token(s) (explicit)" in buf.getvalue()


def test_preflight_probes_apply_two_step_compatibility_rewrites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both preflight entry points chain max_tokens -> max_completion_tokens and drop temperature."""
    import json

    from rich.console import Console

    from tool_eval_bench.cli import probe

    def _run_sequence(
        responses: list[httpx.Response],
    ) -> list[dict[str, object]]:
        sent: list[dict[str, object]] = []
        queue = list(responses)

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content.decode("utf-8")))
            return queue.pop(0)

        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw),
        )
        return sent

    two_step_responses = [
        httpx.Response(
            400,
            text="Unsupported parameter: 'max_tokens' is not supported, use 'max_completion_tokens'.",
        ),
        httpx.Response(
            400,
            text="Unsupported value: 'temperature' is not supported for this model.",
        ),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
    ]

    # 1. preflight_model_check chains both rewrites and succeeds on the 3rd POST.
    sent_main = _run_sequence(two_step_responses)
    probe.preflight_model_check(
        Console(quiet=True),
        "http://test/v1",
        "reasoning-model",
        None,
        extra_params={"max_tokens": 4096, "top_p": 0.9},
    )
    assert len(sent_main) == 3
    assert sent_main[0]["max_tokens"] == 1 and sent_main[0]["temperature"] == 0.0
    assert (
        "max_tokens" not in sent_main[1]
        and sent_main[1]["max_completion_tokens"] == 1
        and sent_main[1]["temperature"] == 0.0
    )
    assert (
        sent_main[2]["max_completion_tokens"] == 1
        and "temperature" not in sent_main[2]
        and "top_p" not in sent_main[2]
    )

    # 2. check_cell_preflight shares the exact same 2-step rewrite path.
    sent_cell = _run_sequence(two_step_responses)
    cell_ok = probe.check_cell_preflight(
        "http://test/v1",
        "reasoning-model",
        None,
        extra_params={"max_completion_tokens": 8192, "top_p": 0.9},
    )
    assert cell_ok.ok is True and cell_ok.outcome is probe.PreflightOutcome.OK
    assert sent_cell == sent_main

    # 3. Output-token exhaustion on the first 400 returns immediately without retrying.
    sent_exhaust = _run_sequence(
        [
            httpx.Response(
                400,
                text="Could not finish the message because max_tokens or model output limit was reached.",
            )
        ]
    )
    cell_exhaust = probe.check_cell_preflight("http://test/v1", "reasoning-model", None)
    assert cell_exhaust.ok is True and len(sent_exhaust) == 1

    # 4. Persistent 400 after 2 rewrites stops cleanly and reports REJECTED.
    sent_rejected = _run_sequence(
        [
            two_step_responses[0],
            two_step_responses[1],
            httpx.Response(400, text="still rejected"),
        ]
    )
    cell_rej = probe.check_cell_preflight("http://test/v1", "reasoning-model", None)
    assert (
        cell_rej.outcome is probe.PreflightOutcome.REJECTED
        and cell_rej.status_code == 400
        and len(sent_rejected) == 3
    )
