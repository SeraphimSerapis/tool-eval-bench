"""Behavioral coverage for inference-server discovery."""

from __future__ import annotations

import httpx
import pytest
from rich.console import Console

from tool_eval_bench.cli import server


class _FakeAsyncClient:
    def __init__(self, responses):
        self._responses = iter(responses)
        self.headers_seen: list[dict[str, str] | None] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def get(self, url: str, *, headers: dict[str, str] | None = None):
        self.headers_seen.append(headers)
        result = next(self._responses)
        if isinstance(result, Exception):
            raise result
        return result


def _response(status: int, url: str, **kwargs) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("GET", url), **kwargs)


@pytest.mark.asyncio
async def test_discovery_skips_connection_errors_and_uses_models_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.utils.headers import USER_AGENT

    connect_error = httpx.ConnectError(
        "refused",
        request=httpx.Request("GET", "http://localhost:8000/v1/models"),
    )
    responses = [
        connect_error,
        _response(404, "http://localhost:4000/v1/models"),
        _response(
            200,
            "http://localhost:4000/models",
            headers={"server": "sglang"},
            json={"data": []},
        ),
    ]
    client = _FakeAsyncClient(responses)
    monkeypatch.setattr(
        server, "DISCOVERY_PORTS", [(8000, "vllm", "vLLM"), (4000, "litellm", "LiteLLM")]
    )
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kwargs: client)

    result = await server._discover_async()

    assert result == ("http://localhost:4000", "sglang", "SGLang", 4000)
    assert client.headers_seen
    assert all(h is not None and h.get("User-Agent") == USER_AGENT for h in client.headers_seen)


def test_discover_server_renders_interactive_success(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Console(record=True, width=100)
    discovered = ("http://localhost:8080", "llamacpp", "llama.cpp", 8080)
    monkeypatch.setattr(
        server.asyncio,
        "run",
        lambda coro: (coro.close(), discovered)[1],
    )

    assert server.discover_server(console=console) == ("http://localhost:8080", "llamacpp")
    assert "Auto-discovered llama.cpp" in console.export_text()


def test_headless_error_emits_structured_event_and_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from tool_eval_bench.cli.helpers import emit_headless_error

    with pytest.raises(SystemExit) as exc:
        emit_headless_error("no_server", "nothing listening", exit_code=3)

    assert exc.value.code == 3
    payload = json.loads(capsys.readouterr().err.strip())
    assert payload == {"event": "error", "error": "no_server", "message": "nothing listening"}


def _ports(monkeypatch: pytest.MonkeyPatch, responses: list) -> None:
    monkeypatch.setattr(
        server, "DISCOVERY_PORTS", [(3000, "unknown", "web app"), (8000, "unknown", "server")]
    )
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kwargs: _FakeAsyncClient(responses))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "imposter",
    [
        {"text": "<html>dev server</html>", "headers": {"Content-Type": "text/html"}},
        {"text": ""},
        {"json": ["not", "an", "object"]},
        {"json": {"status": "ok"}},
        {"json": {"data": "not a list"}},
        {"json": {"data": [1, 2, 3]}},
    ],
    ids=[
        "html",
        "empty",
        "json-array",
        "object-without-list",
        "data-not-a-list",
        "data-non-dict-items",
    ],
)
async def test_a_200_that_is_not_a_model_listing_is_skipped(
    monkeypatch: pytest.MonkeyPatch, imposter: dict
) -> None:
    _ports(
        monkeypatch,
        [
            _response(200, "http://localhost:3000/v1/models", **imposter),
            _response(200, "http://localhost:8000/v1/models", json={"data": [{"id": "m"}]}),
        ],
    )

    result = await server._discover_async()

    assert result is not None and result[0] == "http://localhost:8000"


@pytest.mark.asyncio
async def test_no_server_when_every_port_answers_with_html(monkeypatch: pytest.MonkeyPatch) -> None:
    _ports(
        monkeypatch,
        [
            _response(200, "http://localhost:3000/v1/models", text="<html></html>"),
            _response(200, "http://localhost:8000/v1/models", text="<html></html>"),
        ],
    )

    assert await server._discover_async() is None


@pytest.mark.asyncio
async def test_a_port_that_does_not_speak_http_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    request = httpx.Request("GET", "http://localhost:3000/v1/models")
    _ports(
        monkeypatch,
        [
            httpx.RemoteProtocolError("illegal status line", request=request),
            _response(200, "http://localhost:8000/v1/models", json={"models": []}),
        ],
    )

    result = await server._discover_async()

    assert result is not None and result[0] == "http://localhost:8000"


# ---------------------------------------------------------------------------
# Model detection, multi-model listing selection, & user-facing failures
# ---------------------------------------------------------------------------


class _ModelDetectClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requested: list[tuple[str, dict[str, str]]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def get(self, url: str, *, headers: dict[str, str]):
        self.requested.append((url, headers))
        resp = next(self.responses)
        if isinstance(resp, Exception):
            raise resp
        return resp


def test_detect_model_fallback_interactive_errors_and_hints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from tool_eval_bench.cli import model_probe
    from tool_eval_bench.utils.headers import USER_AGENT

    c1 = _ModelDetectClient(
        [
            _response(404, "https://secret.example/v1/models"),
            _response(
                200,
                "https://secret.example/models",
                json={
                    "data": [
                        {"id": "alias-a", "root": "org/model-a"},
                        {"id": "model-b"},
                        {"root": "missing-id"},
                    ]
                },
            ),
        ]
    )
    with monkeypatch.context() as mp:
        mp.setattr(httpx, "AsyncClient", lambda **kwargs: c1)
        choices = iter(["invalid", "9", "2"])
        mp.setattr("builtins.input", lambda _p: next(choices))
        console = Console(record=True, width=120)
        assert model_probe._detect_model(
            "https://user:password@secret.example/v1",
            "api-key",
            console,
            display_url="https://secret.example/v1",
        ) == ("model-b", "model-b")
        expected_headers = {"User-Agent": USER_AGENT, "Authorization": "Bearer api-key"}
        assert c1.requested == [
            ("https://user:password@secret.example/v1/models", expected_headers),
            ("https://user:password@secret.example/models", expected_headers),
        ]
        out = console.export_text()
        assert all(
            s in out
            for s in (
                "used /models fallback",
                "Please enter a number between 1 and 2",
                "Selected: model-b",
            )
        )

    err_cases = [
        (
            [
                httpx.ConnectError(
                    "refused", request=httpx.Request("GET", "http://localhost:8000/v1/models")
                )
            ],
            "Could not connect",
            2,
        ),
        ([_response(401, "http://localhost:8000/v1/models")], "Server returned 401", 2),
        (
            [
                _response(
                    200,
                    "http://localhost:8000/v1/models",
                    content=b"not-json",
                    headers={"content-type": "text/plain"},
                )
            ],
            "invalid JSON",
            2,
        ),
        (
            [_response(200, "http://localhost:8000/v1/models", json={"data": []})],
            "empty model list",
            3,
        ),
    ]
    for responses, msg, code in err_cases:
        with monkeypatch.context() as mp:
            mp.setattr(httpx, "AsyncClient", lambda _r=responses, **kwargs: _ModelDetectClient(_r))
            ce = Console(record=True, width=120)
            with pytest.raises(SystemExit) as exc:
                model_probe._detect_model("http://localhost:8000", None, ce)
            assert exc.value.code == code and msg in ce.export_text()

    for body in (
        {"data": ["llama-3"]},
        {"data": {"id": "m"}},
        {"data": [{"id": "ok"}, "stray"]},
        ["llama-3"],
    ):
        for headless in (False, True):
            with monkeypatch.context() as mp:
                mp.setattr(
                    httpx,
                    "AsyncClient",
                    lambda _b=body, **kwargs: _ModelDetectClient(
                        [_response(200, "http://localhost:8000/v1/models", json=_b)]
                    ),
                )
                cb = Console(record=True, width=120)
                with pytest.raises(SystemExit) as eb:
                    model_probe._detect_model("http://localhost:8000", None, cb, headless=headless)
                assert eb.value.code == 2
                if headless:
                    ev = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
                    assert (
                        ev["error"] == "invalid_response"
                        and "not a list of objects" in ev["message"]
                    )
                else:
                    assert "not a list of objects" in cb.export_text()

    with monkeypatch.context() as mp:
        mp.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: _ModelDetectClient(
                [
                    _response(
                        200,
                        "http://localhost:8000/v1/models",
                        json={"models": [{"id": "gemini-x"}]},
                    )
                ]
            ),
        )
        assert (
            model_probe._detect_model("http://localhost:8000", None, Console(record=True))[0]
            == "gemini-x"
        )

    def two() -> list[httpx.Response]:
        return [
            _response(
                200,
                "http://judge.test/v1/models",
                json={"data": [{"id": "clef-flash"}, {"id": "clef-pro"}]},
            )
        ]

    with monkeypatch.context() as mp:
        mp.setattr(httpx, "AsyncClient", lambda **kwargs: _ModelDetectClient(two()))
        with pytest.raises(SystemExit) as eh:
            model_probe._detect_model(
                "http://judge.test/v1",
                None,
                Console(),
                headless=True,
                multiple_models_hint="pass --decision-judge-model",
            )
        assert eh.value.code == 2
        evh = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert (
            evh["error"] == "invalid_arguments"
            and "2 models (clef-flash, clef-pro)" in evh["message"]
            and evh["message"].endswith("pass --decision-judge-model")
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: _ModelDetectClient(
                [_response(200, "http://judge.test/v1/models", json={"data": [{"id": "only"}]})]
            ),
        )
        assert model_probe._detect_model(
            "http://judge.test/v1", None, Console(), headless=True, multiple_models_hint="hint"
        ) == ("only", "only")

    with monkeypatch.context() as mp:
        mp.setattr(httpx, "AsyncClient", lambda **kwargs: _ModelDetectClient(two()))
        mp.setattr("builtins.input", lambda _p: "2")
        assert model_probe._detect_model(
            "http://judge.test/v1", None, Console(record=True), multiple_models_hint="hint"
        ) == ("clef-pro", "clef-pro")


@pytest.mark.asyncio
async def test_multi_model_listing_selection_and_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any
    from unittest.mock import AsyncMock, MagicMock

    from tool_eval_bench.runner.context_pressure import detect_context_size
    from tool_eval_bench.utils import metadata
    from tool_eval_bench.utils.fingerprint import comparison_fingerprint

    qwen = {
        "id": "qwen3-8b",
        "root": "Qwen/Qwen3-8B-AWQ",
        "max_model_len": 32768,
        "owned_by": "vllm",
    }
    gemma = {
        "id": "gemma-3-27b",
        "root": "google/gemma-3-27b-it-FP8",
        "max_model_len": 8192,
        "owned_by": "vllm",
    }
    gguf = {"id": "/models/x-Q4_K_M.gguf", "owned_by": "llamacpp"}
    real_client = httpx.AsyncClient

    def serve(mp: pytest.MonkeyPatch, listing: list[dict[str, Any]]) -> None:
        def respond(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"object": "list", "data": listing})
            if req.url.path == "/version":
                return httpx.Response(200, json={"version": "0.11.0"})
            return httpx.Response(404)

        mp.setattr(
            metadata.httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
        )

    def fp(ctx: Any) -> str:
        meta = ctx.to_dict()
        meta["git_sha"] = "pinned"
        return comparison_fingerprint({"model": ctx.model}, meta)

    with monkeypatch.context() as mp:
        serve(mp, [qwen, gemma])
        ctx = await metadata.collect_run_context(
            model="gemma-3-27b", backend="vllm", base_url="http://h:8000/v1"
        )
        assert (
            ctx.server_model_id,
            ctx.server_model_root,
            ctx.max_model_len,
            ctx.quantization,
        ) == ("gemma-3-27b", "google/gemma-3-27b-it-FP8", 8192, "FP8")
        serve(mp, [gemma, qwen])
        assert fp(ctx) == fp(
            await metadata.collect_run_context(
                model="gemma-3-27b", backend="vllm", base_url="http://h:8000/v1"
            )
        )
        serve(mp, [qwen, gemma])
        miss = await metadata.collect_run_context(
            model="llama-3-70b", backend="vllm", base_url="http://h:8000/v1"
        )
        assert (
            miss.server_model_id,
            miss.server_model_root,
            miss.max_model_len,
            miss.quantization,
        ) == (None, None, None, None)
        serve(mp, [gguf])
        assert (await metadata._probe_models("http://h:8080", None, model="whatever"))[
            "server_model_id"
        ] == "/models/x-Q4_K_M.gguf"
        serve(mp, [{**qwen, "owned_by": "tensorfold"}, gemma])
        owned = await metadata._probe_models("http://h:8000", None, model="gemma-3-27b")
        assert owned["owned_by"] == "tensorfold" and owned["server_model_id"] == "gemma-3-27b"

    for listing, model, expected in (
        ([qwen, gemma], "gemma-3-27b", 8192),
        ([gemma, qwen], "gemma-3-27b", 8192),
        ([qwen, gemma], "llama-3-70b", None),
        ([{"id": "/models/x.gguf", "max_model_len": 4096}], "anything", 4096),
    ):
        cl = AsyncMock()
        resp = MagicMock()
        resp.json.return_value = {"data": listing}
        cl.models = AsyncMock(return_value=resp)
        cl.__aenter__ = AsyncMock(return_value=cl)
        cl.__aexit__ = AsyncMock(return_value=False)
        assert (
            await detect_context_size(
                "http://h:8000", model, client_factory=lambda _cl=cl, **kw: _cl
            )
            == expected
        )


@pytest.mark.asyncio
async def test_discovery_probes_ports_concurrently_and_preserves_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    both_started = asyncio.Event()
    started: set[str] = set()
    cancelled_ports: list[str] = []

    class _ConcurrentClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return None

        async def get(self, url: str, *, headers: dict[str, str] | None = None):
            started.add(url)
            if len(started) >= 2:
                both_started.set()
            if ":8000/" in url:
                await asyncio.wait_for(both_started.wait(), timeout=2.0)
                return _response(200, url, json={"data": [{"id": "primary"}]})
            if ":11434/" in url:
                return _response(200, url, json={"models": [{"id": "fallback"}]})
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled_ports.append(url)
                raise
            raise AssertionError(f"Unexpected fall-through for {url}")

    monkeypatch.setattr(
        server,
        "DISCOVERY_PORTS",
        [
            (8000, "unknown", "primary"),
            (11434, "unknown", "fallback"),
            (5000, "unknown", "slow"),
        ],
    )
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kwargs: _ConcurrentClient())

    result = await server._discover_async()
    assert result is not None and result[3] == 8000
    assert any(":5000/" in u for u in cancelled_ports)
