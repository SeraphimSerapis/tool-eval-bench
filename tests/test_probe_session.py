"""Probing an endpoint must cost one connection pool, and two timeouts at worst.

Each probe used to open its own `AsyncClient` and the ladder ran to the end
regardless, so a wrong `--base-url` spent `_PROBE_TIMEOUT` per rung before the
run could start. A refused connection ends the ladder at once; a server that
accepts connections and never answers ends it after two timeouts in a row.
"""

from __future__ import annotations

import asyncio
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
from tool_eval_bench.utils import metadata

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
    session = metadata._ProbeSession(keyed)
    url = "http://test/props"

    refused = await metadata._probe_get(session, url, headers={}, what="t")
    accepted = await metadata._probe_get(
        session, url, headers={"Authorization": "Bearer k"}, what="t"
    )

    assert refused is not None and refused.status_code == 401
    assert accepted is not None and accepted.status_code == 200
    assert keyed.calls == [(url, None), (url, "Bearer k")]


@pytest.mark.asyncio
async def test_an_answer_survives_a_later_connect_failure() -> None:
    keyed = _KeyedClient()
    session = metadata._ProbeSession(keyed)
    headers = {"Authorization": "Bearer k"}

    first = await metadata._probe_get(session, "http://test/props", headers=headers, what="t")
    assert await metadata._probe_get(session, "http://test/dead", headers=headers, what="t") is None
    assert session.unreachable

    again = await metadata._probe_get(session, "http://test/props", headers=headers, what="t")
    assert again is first
    assert (
        await metadata._probe_get(session, "http://test/other", headers=headers, what="t") is None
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
        session = metadata._ProbeSession(client)

        async def get(path: str) -> httpx.Response | None:
            return await metadata._probe_get(session, f"http://test{path}", headers={}, what=path)

        await get("/slow1")
        await get("/fine")
        await get("/slow2")
        assert not session.unreachable, "two timeouts with an answer between them latched"

        await get("/slow3")
        assert session.unreachable
        assert await get("/fine2") is None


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
    # Detection and metadata are separate sessions: two timeouts each, not one per rung.
    assert paths == ["/metrics", "/version", "/v1/models", "/version"]


async def test_a_real_socket_that_never_answers_costs_two_timeouts(monkeypatch) -> None:
    """End to end over TCP: httpx raises ReadTimeout and the ladder stops."""
    connections = 0

    async def accept_and_ignore(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal connections
        connections += 1
        await reader.read()  # until the client gives up and closes
        writer.close()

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

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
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

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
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
