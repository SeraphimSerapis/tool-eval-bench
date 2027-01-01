"""Tests for the low-level measurement transport seam."""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters.http_retry import ClientLifecycleState
from tool_eval_bench.adapters.measurement import (
    HTTPMeasurementClient,
    _ConfiguredMeasurementClient,
)
from tool_eval_bench.runner import context_pressure, speculative, throughput


class _FakeResponse:
    def __init__(self, body: dict[str, Any], content_type: str = "application/json") -> None:
        self.status_code = 200
        self.text = ""
        self.headers = {"content-type": content_type}
        self._body = body

    def json(self) -> dict[str, Any]:
        return self._body

    def raise_for_status(self) -> None:
        return None

    async def aread(self) -> bytes:
        return b""

    async def aiter_lines(self) -> AsyncIterator[str]:
        if False:
            yield ""


class _FakeMeasurementPort:
    """Semantic fake used by runners, never an HTTP-shaped test double."""

    _measurement_port = True

    async def tokenize(self, *, model: str, text: str) -> _FakeResponse:
        return _FakeResponse({"count": len(text)})

    async def models(self) -> _FakeResponse:
        return _FakeResponse({"data": []})

    async def metrics(self, *, metrics_url: str | None = None) -> _FakeResponse:
        return _FakeResponse({})

    async def completion(self, payload: dict[str, Any]) -> _FakeResponse:
        return _FakeResponse({})

    @asynccontextmanager
    async def stream_completion(self, payload: dict[str, Any]) -> AsyncIterator[_FakeResponse]:
        yield _FakeResponse(
            {
                "choices": [{"message": {"content": "complete response"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2},
            }
        )


@pytest.mark.asyncio
async def test_http_measurement_client_preserves_sse_lines() -> None:
    """The adapter exposes raw SSE lines without parsing or coalescing them."""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"choices": [{"delta": {"content": "one"}}]}\n\n'
            b'data:{"choices": [{"delta": {"content": "two"}}]}\n\n'
            b"data: [DONE]\n\n",
        )

    async with HTTPMeasurementClient(
        base_url="http://test",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        async with client.stream_completion({}) as response:
            assert [line async for line in response.aiter_lines() if line] == [
                'data: {"choices": [{"delta": {"content": "one"}}]}',
                'data:{"choices": [{"delta": {"content": "two"}}]}',
                "data: [DONE]",
            ]


@pytest.mark.asyncio
async def test_runner_counts_ordinary_json_when_streaming_is_ignored() -> None:
    """A 200 JSON completion is a valid fallback, not a zero-token stream."""
    sample = await throughput._stream_one(
        _FakeMeasurementPort(),
        "model",
        [{"role": "user", "content": "respond"}],
        4,
    )

    assert sample.error is None
    assert sample.pp_tokens == 11
    assert sample.tg_tokens == 2
    assert sample.ttft_ms >= 0


@pytest.mark.asyncio
async def test_adapter_owns_routes_auth_and_cross_origin_metrics_auth() -> None:
    """The HTTP adapter, not a runner, decides routes and credential scope."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [], "count": 3})

    async with HTTPMeasurementClient(
        base_url="http://api.example:8080/v1",
        api_key="test-key",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        await client.models()
        await client.tokenize(model="model", text="abc")
        await client.metrics(metrics_url="http://metrics.example:9090/metrics")

    assert [request.url.path for request in seen] == ["/v1/models", "/tokenize", "/metrics"]
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert seen[1].headers["authorization"] == "Bearer test-key"
    assert "authorization" not in seen[2].headers


@pytest.mark.asyncio
async def test_adapter_preserves_base_query_parameters_on_every_route() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [], "count": 3})

    async with HTTPMeasurementClient(
        base_url="https://api.example/proxy/v1?tenant=research",
        api_key="test-key",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        await client.models()
        await client.tokenize(model="model", text="abc")
        await client.health()
        await client.metrics()

    assert [request.url.path for request in seen] == [
        "/proxy/v1/models",
        "/proxy/tokenize",
        "/proxy/health",
        "/proxy/metrics",
    ]
    assert [request.url.query.decode() for request in seen] == ["tenant=research"] * 4


@pytest.mark.asyncio
async def test_adapter_preserves_explicit_empty_completion_headers() -> None:
    """Custom wire formats can intentionally opt out of bearer auth headers."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    async with HTTPMeasurementClient(
        base_url="http://api.example/v1",
        api_key="test-key",
        completion_url="http://custom.example/generate",
        completion_headers={},
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        await client.completion({"prompt": "hello"})

    assert seen[0].url == "http://custom.example/generate"
    assert "authorization" not in seen[0].headers


def test_measurement_runners_do_not_import_concrete_http_client() -> None:
    """HTTP ownership stays in the adapter, not the timing-sensitive runners."""
    for runner in (throughput, speculative, context_pressure):
        source = inspect.getsource(runner)
        assert "import httpx" not in source
        assert "utils.urls import" not in source
        assert "def _headers" not in source


@pytest.mark.asyncio
async def test_http_measurement_client_lifecycle_lazy_reentrant_and_aclose() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"data": [], "count": calls})

    client = HTTPMeasurementClient(
        base_url="http://test",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    )
    assert client._lifecycle.state is ClientLifecycleState.UNOPENED  # noqa: SLF001
    assert client._client is None  # noqa: SLF001
    await client.aclose()  # safe no-op when never entered
    assert client._lifecycle.state is ClientLifecycleState.CLOSED  # noqa: SLF001

    async with client:
        first_pool = client._client  # noqa: SLF001
        assert first_pool is not None
        assert client._lifecycle.state is ClientLifecycleState.OPEN  # noqa: SLF001
        with pytest.raises(RuntimeError, match="already open"):
            async with client:
                pass
        assert (await client.models()).json()["count"] == 1
    assert client._lifecycle.state is ClientLifecycleState.CLOSED  # noqa: SLF001
    assert client._client is None  # noqa: SLF001
    assert first_pool.is_closed

    async with client:
        second_pool = client._client  # noqa: SLF001
        assert second_pool is not None and second_pool is not first_pool
        assert client._lifecycle.state is ClientLifecycleState.OPEN  # noqa: SLF001
        assert (await client.models()).json()["count"] == 2
    assert client._lifecycle.state is ClientLifecycleState.CLOSED  # noqa: SLF001
    assert second_pool.is_closed

    # Standalone usage without async with + external close reconciliation
    assert (await client.models()).json()["count"] == 3
    standalone_pool = client._client  # noqa: SLF001
    assert standalone_pool is not None
    assert client._lifecycle.state is ClientLifecycleState.OPEN  # noqa: SLF001
    await standalone_pool.aclose()
    assert client._lifecycle.state is ClientLifecycleState.CLOSED  # noqa: SLF001
    assert client._client is None  # noqa: SLF001

    # Reopens cleanly after external close and supports explicit _client injection
    injected = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client._client = injected  # noqa: SLF001
    assert client._lifecycle.state is ClientLifecycleState.OPEN  # noqa: SLF001
    assert client._client is injected  # noqa: SLF001
    assert (await client.models()).json()["count"] == 4
    await client.aclose()
    assert client._lifecycle.state is ClientLifecycleState.CLOSED  # noqa: SLF001
    assert client._client is None  # noqa: SLF001
    assert injected.is_closed

    # Standalone call followed by explicit aclose()
    assert (await client.models()).json()["count"] == 5
    final_pool = client._client  # noqa: SLF001
    assert final_pool is not None
    await client.aclose()
    assert client._client is None  # noqa: SLF001
    assert final_pool.is_closed


@pytest.mark.asyncio
async def test_configured_measurement_client_requires_client_when_none() -> None:
    unconfigured = _ConfiguredMeasurementClient(base_url="http://test", api_key=None)
    with pytest.raises(RuntimeError, match="not configured"):
        await unconfigured.models()

    injected = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": []}))
    )
    try:
        configured = _ConfiguredMeasurementClient(injected, base_url="http://test", api_key=None)
        assert (await configured.models()).json() == {"data": []}
    finally:
        await injected.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    ["tokenize", "models", "health", "metrics", "completion", "stream_completion"],
)
async def test_measurement_client_redacts_urls_on_status_errors(method: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down", request=request)

    async with HTTPMeasurementClient(
        base_url="https://user:hunter2@secret.internal:8443/v1?api_key=sk-secret",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            if method == "tokenize":
                resp = await client.tokenize(model="m", text="hi")
                resp.raise_for_status()
            elif method == "models":
                resp = await client.models()
                resp.raise_for_status()
            elif method == "health":
                resp = await client.health()
                resp.raise_for_status()
            elif method == "metrics":
                resp = await client.metrics()
                resp.raise_for_status()
            elif method == "completion":
                resp = await client.completion({"model": "m"})
                resp.raise_for_status()
            else:
                async with client.stream_completion({"model": "m"}) as resp:
                    resp.raise_for_status()

    message = str(exc_info.value)
    assert "hunter2" not in message
    assert "secret.internal" not in message
    assert "sk-secret" not in message
    assert "https://***:8443/" in message


# ---------------------------------------------------------------------------
# Prometheus Accept header negotiation & Strata /metrics counter parsing
# ---------------------------------------------------------------------------


def _strata_prometheus(*, drafted: int, accepted: int) -> str:
    lab = 'model_name="Qwen3-8B"'
    return (
        f"vllm:num_requests_running{{{lab}}} 2\n"
        f"vllm:num_requests_waiting{{{lab}}} 1\n"
        f"vllm:kv_cache_usage_perc{{{lab}}} 0.25\n"
        f"vllm:generation_tokens_total{{{lab}}} 300\n"
        f"vllm:spec_decode_num_draft_tokens_total{{{lab}}} {drafted}\n"
        f"vllm:spec_decode_num_accepted_tokens_total{{{lab}}} {accepted}\n"
        f'strata:live_state{{{lab},state="generating"}} 1\n'
    )


def _strata_server(*, drafted: int = 120, accepted: int = 90):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        accept = req.headers.get("accept", "")
        if (
            "format=prometheus" in str(req.url.query)
            or "openmetrics" in accept
            or "text/plain" in accept
        ):
            return httpx.Response(200, text=_strata_prometheus(drafted=drafted, accepted=accepted))
        return httpx.Response(200, json={"live": {"state": "generating", "running": 2}})

    return handler, seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_key", "metrics_url", "authorization"),
    [
        (None, None, None),
        ("sk-test", None, "Bearer sk-test"),
        ("sk-test", "http://sidecar.test:9090/metrics", None),
    ],
)
async def test_measurement_scrape_sends_prometheus_accept_and_scoped_auth(
    api_key: str | None, metrics_url: str | None, authorization: str | None
) -> None:
    handler, seen = _strata_server()
    async with HTTPMeasurementClient(
        base_url="http://strata.test:8080/v1",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
        api_key=api_key,
    ) as client:
        await client.metrics(metrics_url=metrics_url)
    assert seen[0].headers["accept"] == "text/plain; version=0.0.4, */*;q=0.1"
    assert seen[0].headers.get("authorization") == authorization


@pytest.mark.asyncio
async def test_strata_prometheus_spec_counters_live_snapshot_and_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from tests.test_spec_live_session import install_spec_live_harness
    from tool_eval_bench.cli import spec_live_display as display
    from tool_eval_bench.runner.spec_detection import detect_spec_decoding, scrape_spec_metrics
    from tool_eval_bench.runner.spec_live import _parse_snapshot, compute_delta, scrape_snapshot
    from tool_eval_bench.utils import metadata
    from tool_eval_bench.utils.urls import metrics_request_target

    accept = "text/plain; version=0.0.4, */*;q=0.1"
    handler, seen = _strata_server(drafted=120, accepted=90)
    async with HTTPMeasurementClient(
        base_url="http://strata.test:8080/v1", timeout=1.0, transport=httpx.MockTransport(handler)
    ) as cl:
        counters = await scrape_spec_metrics(cl)
        info = await detect_spec_decoding(cl)
    assert counters is not None and (counters.draft_tokens, counters.accepted_tokens) == (120, 90)
    assert (
        counters.acceptance_rate == pytest.approx(0.75)
        and not counters.has_num_drafts
        and counters.acceptance_length is None
    )
    assert info.active and info.has_prometheus and info.method == "mtp"

    h_zero, _ = _strata_server(drafted=0, accepted=0)
    async with HTTPMeasurementClient(
        base_url="http://strata.test:8080/v1", timeout=1.0, transport=httpx.MockTransport(h_zero)
    ) as cl0:
        assert not (await detect_spec_decoding(cl0)).active
        h_hint = await detect_spec_decoding(cl0, backend_hint="mtp")
        assert h_hint.active and h_hint.method == "mtp"

    url, hdrs = metrics_request_target("http://strata.test:8080/v1", None, None)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hcl:
        snap = await scrape_snapshot(hcl, url, hdrs)
    assert seen[-1].headers["accept"] == accept and snap is not None
    assert (
        snap.running_reqs,
        snap.waiting_reqs,
        snap.generation_tokens_total,
        snap.draft_tokens,
        snap.accepted_tokens,
    ) == (2, 1, 300, 120, 90)
    assert snap.kv_cache_usage == pytest.approx(0.25)

    prev = _parse_snapshot(_strata_prometheus(drafted=100, accepted=70))
    curr = _parse_snapshot(_strata_prometheus(drafted=120, accepted=85))
    delta = compute_delta(prev, curr)
    assert (curr.spec_backend, curr.spec_method, delta.spec_method) == ("strata", "mtp", "mtp")
    assert (delta.delta_accepted, delta.delta_drafted) == (15.0, 20.0)
    assert delta.cumulative_acceptance_rate == pytest.approx(85 / 120)
    assert delta.counter_metrics_available

    lbl = _parse_snapshot(
        'vllm:spec_decode_num_draft_tokens_total{model_name="acme/strata:7b"} 120\n'
        'vllm:spec_decode_num_accepted_tokens_total{model_name="acme/strata:7b"} 90\n'
        'proxy:requests_info{model_name="x",note="\\nstrata:live_state"} 1\n'
    )
    assert lbl.spec_backend == "vllm" and lbl.spec_method == "unknown"

    for metrics_url, exp_hdr in (
        (None, {"Accept": accept, "Authorization": "Bearer sk-test"}),
        ("http://sidecar.test:9090/metrics", {"Accept": accept}),
    ):
        handlers, _ = install_spec_live_harness(monkeypatch)
        polled: list[Any] = []

        async def scrape(
            _c: Any,
            _u: str,
            headers: Any,
            _polled: list[Any] = polled,
            _handlers: dict[Any, Any] = handlers,
        ) -> None:
            _polled.append(dict(headers))
            next(iter(_handlers.values()))()

        with monkeypatch.context() as mp:
            mp.setattr(display, "scrape_snapshot", scrape)
            await asyncio.wait_for(
                display.run_spec_live(
                    "http://api.test:8000/v1",
                    api_key="sk-test",
                    metrics_url=metrics_url,
                    poll_interval=0.01,
                ),
                timeout=2.0,
            )
        assert polled[0] == exp_hdr

    real_cl = httpx.AsyncClient
    h_p, seen_p = _strata_server()
    with monkeypatch.context() as mp:
        mp.setattr(
            metadata.httpx,
            "AsyncClient",
            lambda **kw: real_cl(transport=httpx.MockTransport(h_p), **kw),
        )
        assert await metadata.probe_backend_hint("http://strata.test:8080/v1") == (
            "strata",
            "Strata",
        )
        assert [r.url.path for r in seen_p] == ["/metrics"] and seen_p[0].headers[
            "accept"
        ] == accept

    for model in ("acme/strata:7b", "acme/tensorfold:7b"):
        lab = f'engine="0",model_name="{model}"'
        txt = f"vllm:spec_decode_num_draft_tokens_total{{{lab}}} 0\nvllm:spec_decode_num_accepted_tokens_total{{{lab}}} 0\n"
        async with HTTPMeasurementClient(
            base_url="http://vllm.test:8000/v1",
            timeout=1.0,
            transport=httpx.MockTransport(lambda _r, _t=txt: httpx.Response(200, text=_t)),
        ) as cl_ns:
            ns_info = await detect_spec_decoding(cl_ns)
            assert (
                ns_info.active
                and ns_info.method == "unknown"
                and ns_info.detail
                == "Detected via Prometheus /metrics (spec_decode counters present)"
            )

    bad = _parse_snapshot(
        "vllm:spec_decode_num_draft_tokens_total 1e400\n"
        "vllm:spec_decode_num_accepted_tokens_total 12\n"
        "vllm:spec_decode_num_drafts_total 1e400\n"
        'vllm:spec_decode_per_position_acceptance_rate{position="bad"} 0.8\n'
        'vllm:spec_decode_per_position_acceptance_rate{position="-1"} 0.7\n'
        'vllm:spec_decode_per_position_acceptance_rate{position="0"} 0.9\n'
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="nope"} 5\n'
        'vllm:spec_decode_num_draft_tokens_per_pos_total{position="nope"} 5\n'
        "vllm:gpu_cache_usage_perc 1e400\n"
    )
    assert (
        bad.accepted_tokens,
        bad.draft_tokens,
        bad.gpu_cache_usage,
        bad.per_position_rates,
        bad.per_position_counters,
        bad.per_position_drafted_counters,
    ) == (12.0, 0.0, None, {0: 0.9}, {}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_status", [400, 422])
async def test_measurement_tokenize_dual_schema_fallback_caching_and_switch(
    reject_status: int,
) -> None:
    from tool_eval_bench.domain.measurement import parse_tokenize_count

    seen_bodies: list[dict[str, object]] = []
    accept_key = "content"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if accept_key in body:
            if accept_key == "content":
                return httpx.Response(200, json={"tokens": [10, 20, 30]})
            return httpx.Response(200, json={"count": 4})
        return httpx.Response(reject_status, text=f"require {accept_key}")

    async with HTTPMeasurementClient(
        base_url="http://user:secret@api.example:8080/v1",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        r1 = await client.tokenize(model="m", text="hello")
        assert r1.status_code == 200
        assert parse_tokenize_count(r1.json()) == 3
        assert len(seen_bodies) == 2
        assert seen_bodies[0] == {"model": "m", "prompt": "hello"}
        assert seen_bodies[1] == {"content": "hello", "add_special": True}

        # Cached schema uses a single POST on subsequent calls.
        r2 = await client.tokenize(model="m", text="again")
        assert r2.status_code == 200
        assert len(seen_bodies) == 3
        assert seen_bodies[2] == {"content": "again", "add_special": True}

        # Mid-session schema switch falls back and updates the cache.
        accept_key = "prompt"
        r3 = await client.tokenize(model="m", text="switched")
        assert r3.status_code == 200
        assert parse_tokenize_count(r3.json()) == 4
        assert len(seen_bodies) == 5
        assert seen_bodies[3] == {"content": "switched", "add_special": True}
        assert seen_bodies[4] == {"model": "m", "prompt": "switched"}

        r4 = await client.tokenize(model="m", text="cached-vllm")
        assert r4.status_code == 200
        assert len(seen_bodies) == 6
        assert seen_bodies[5] == {"model": "m", "prompt": "cached-vllm"}

        # Double 400/422 clears stale cache and preserves URL redaction on raise_for_status().
        accept_key = "neither"
        r5 = await client.tokenize(model="m", text="fail-both")
        assert r5.status_code == reject_status
        assert len(seen_bodies) == 8
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            r5.raise_for_status()
        assert "secret" not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 405, 501])
async def test_measurement_tokenize_absent_status_does_not_retry(status_code: int) -> None:
    posts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += 1
        return httpx.Response(status_code, text="unsupported")

    async with HTTPMeasurementClient(
        base_url="http://api.example:8080/v1",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        resp = await client.tokenize(model="m", text="hello")
        assert resp.status_code == status_code
        assert posts == 1
