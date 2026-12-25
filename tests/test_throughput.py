"""Tests for the throughput measurement module."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from tests.conftest import MeasurementTestClient
from tests.coverage_helpers import MagicAsyncClient
from tests.coverage_helpers import throughput_sample as _cov_sample
from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.runner import speculative, throughput, throughput_prompt
from tool_eval_bench.runner.throughput import (
    CalibrationState,
    CapabilityProbeState,
    KnobSupport,
    StreamPhase,
    ThroughputSample,
    TokenizerConfig,
    _build_exact_prompt,
    _build_filler_heuristic,
    _build_messages,
    _count_chunk_tokens,
    _stream_one,
    calibrate,
    estimate_latency,
    warmup,
)


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


class _StreamedBody(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):  # type: ignore[override]
        yield self._data


class _TickingSSEStream(httpx.AsyncByteStream):
    def __init__(
        self, chunks: list[bytes], advance: Callable[[float], None], step_s: float
    ) -> None:
        self._chunks = chunks
        self._advance = advance
        self._step_s = step_s

    async def __aiter__(self):
        for chunk in self._chunks:
            self._advance(self._step_s)
            yield chunk


class _ByteChunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _sse_ok() -> httpx.Response:
    return httpx.Response(
        200,
        stream=_StreamedBody(
            (_sse({"choices": [{"delta": {"content": "ok"}}]}) + "data: [DONE]\n\n").encode()
        ),
        headers={"content-type": "text/event-stream"},
    )


def _async_return(value: object):
    async def inner(*args: object, **kwargs: object):
        return value

    return inner


def _build_mtp_mock(tokens_per_chunk: int | None = 2, num_chunks: int = 5):
    per = tokens_per_chunk or 1
    total_tokens = per * num_chunks

    def handler(request: httpx.Request) -> httpx.Response:
        if "/chat/completions" not in str(request.url):
            return httpx.Response(404)
        lines = []
        for i in range(num_chunks):
            choice: dict = {"delta": {"content": f"tok{i}"}}
            if tokens_per_chunk is not None:
                choice["token_ids"] = list(range(i * tokens_per_chunk, (i + 1) * tokens_per_chunk))
            lines.append(_sse({"choices": [choice]}))
        lines.append(
            _sse(
                {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": total_tokens}}
            )
        )
        lines.append("data: [DONE]\n\n")
        return httpx.Response(
            200, content="".join(lines).encode(), headers={"content-type": "text/event-stream"}
        )

    return handler, total_tokens


async def _stream_with(
    handler,
    *,
    tg: int = 8,
    tok_cfg: TokenizerConfig | None = None,
    base_url: str = "http://localhost:8000/v1",
    temperature: float | None = None,
    **extra,
) -> ThroughputSample:
    async with HTTPMeasurementClient(
        base_url=base_url, timeout=5.0, transport=httpx.MockTransport(handler)
    ) as client:
        kw = {"temperature": temperature} if temperature is not None else {}
        return await _stream_one(
            client,
            base_url,
            "test-model",
            [{"role": "user", "content": "hi"}],
            tg,
            None,
            tok_cfg,
            **kw,
            **extra,
        )


def test_tokenizer_config_and_heuristic_filler() -> None:
    cfg = TokenizerConfig()
    assert cfg.chars_per_token > 0 and cfg.has_tokenize_endpoint is False
    pool1 = cfg.get_filler_pool(100)
    assert cfg.get_filler_pool(50) is pool1
    big = cfg.get_filler_pool(100_000)
    assert (
        len(big) >= 100_000 and len(big) > len(pool1) and len(cfg.get_filler_pool(10_000)) >= 10_000
    )

    assert _build_filler_heuristic(0) == ""
    small, large = _build_filler_heuristic(100), _build_filler_heuristic(200)
    assert len(large) == len(small) * 2 and len(small.strip()) > 0
    assert len(_build_filler_heuristic(200, TokenizerConfig(chars_per_token=2.5))) == 500
    c35 = TokenizerConfig(chars_per_token=3.5)
    assert len(_build_filler_heuristic(50_000, c35)) == 175_000 and _build_filler_heuristic(
        100, c35
    )[:50] in _build_filler_heuristic(50_000, c35)


@pytest.mark.parametrize(
    ("timestamps", "check"),
    [
        ([], lambda p: p == 0.0),
        ([100.0], lambda p: p == 0.0),
        ([100.0 + i * 0.05 for i in range(10)], lambda p: p > 20.0),
        ([100.0, 100.2, 100.4, 100.6, 100.8, 102.0, 102.5], lambda p: p == 5.0),
    ],
)
def test_peak_tg_tps(timestamps: list[float], check) -> None:
    assert check(ThroughputSample(token_timestamps=timestamps).peak_tg_tps)


@pytest.mark.parametrize(
    ("tg_tokens", "ttft_ms", "total_ms", "expected"),
    [
        (1, 500.0, 1500.0, 1.0),
        (11, 500.0, 2500.0, 5.0),
        (10, 0.0, 2000.0, 5.0),
        (0, 500.0, 2000.0, 0.0),
    ],
)
def test_effective_tg_tps_token_accounting(
    tg_tokens: int, ttft_ms: float, total_ms: float, expected: float
) -> None:
    assert ThroughputSample(
        tg_tokens=tg_tokens, ttft_ms=ttft_ms, total_ms=total_ms
    ).effective_tg_tps == pytest.approx(expected)


@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        ([{"token_ids": [101, 202, 303]}], 3),
        ([{"token_ids": [42]}], 1),
        ([{"delta": {"content": "hello"}}], 1),
        ([{"token_ids": []}], 1),
        ([], 1),
        ([{"token_ids": "not_a_list"}], 1),
    ],
)
def test_count_chunk_tokens(choices: list[dict], expected: int) -> None:
    assert _count_chunk_tokens(choices, "hello") == expected


@pytest.mark.parametrize(
    ("tokens_per_chunk", "num_chunks", "expected_mtp"),
    [(3, 4, True), (1, 8, False), (None, 5, False)],
)
@pytest.mark.asyncio
async def test_stream_one_token_counting_modes(
    tokens_per_chunk: int | None, num_chunks: int, expected_mtp: bool
) -> None:
    handler, expected_tokens = _build_mtp_mock(
        tokens_per_chunk=tokens_per_chunk, num_chunks=num_chunks
    )
    sample = await _stream_with(handler, tg=expected_tokens)
    assert sample.error is None
    assert sample.tg_tokens == expected_tokens
    assert sample.mtp_chunks_detected is expected_mtp
    assert len(sample.token_timestamps) == expected_tokens
    assert sample.tg_tps > 0


@pytest.mark.asyncio
async def test_stream_one_retries_and_errors(caplog: pytest.LogCaptureFixture) -> None:
    # 1. max_tokens -> max_completion_tokens retry (with explicit cfg & _include_token_ids=False, plus tok_cfg=None + return_token_ids retry)
    bodies: list[dict] = []

    def max_tok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        if "return_token_ids" in body:
            return httpx.Response(400, json={"error": "unknown field return_token_ids"})
        return _sse_ok()

    cfg = TokenizerConfig()
    s1 = await _stream_with(max_tok_handler, tg=9, tok_cfg=cfg, _include_token_ids=False)
    assert (
        s1.error is None
        and cfg.output_token_field == "max_completion_tokens"
        and bodies[1]["max_completion_tokens"] == 9
    )
    assert "max_tokens" not in bodies[1] and all("return_token_ids" not in b for b in bodies)

    bodies.clear()
    s_none = await _stream_with(max_tok_handler, tg=4, tok_cfg=None)
    assert (
        s_none.error is None
        and len(bodies) == 3
        and "max_completion_tokens" in bodies[-1]
        and "return_token_ids" not in bodies[-1]
    )

    # 2. Streamed 400 on return_token_ids preserves temperature; streamed 503 preserves url redaction & leaves supports_return_token_ids None
    temp_bodies: list[dict] = []

    def streamed_400(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        temp_bodies.append(body)
        if "return_token_ids" in body:
            return httpx.Response(400, stream=_StreamedBody(b'{"error": "unknown field"}'))
        return _sse_ok()

    cfg_stream = TokenizerConfig()
    s_stream = await _stream_with(
        streamed_400,
        tg=5,
        tok_cfg=cfg_stream,
        base_url="http://gpu-box.internal:8000/v1",
        temperature=0.7,
    )
    assert (
        s_stream.error is None
        and s_stream.tg_tokens == 1
        and cfg_stream.supports_return_token_ids is False
    )
    assert [("return_token_ids" in b, b["temperature"]) for b in temp_bodies] == [
        (True, 0.7),
        (False, 0.7),
    ]

    cfg_503 = TokenizerConfig()
    seen_503: list[httpx.Request] = []

    def handler_503(req: httpx.Request) -> httpx.Response:
        seen_503.append(req)
        return httpx.Response(503, stream=_StreamedBody(b"overloaded"))

    s_503 = await _stream_with(
        handler_503, tg=5, tok_cfg=cfg_503, base_url="http://gpu-box.internal:8000/v1"
    )
    assert (
        len(seen_503) == 1
        and s_503.error
        and "503" in s_503.error
        and "gpu-box" not in s_503.error
        and cfg_503.supports_return_token_ids is None
    )

    # 3. Connection error before response
    s_conn = await _stream_with(
        lambda _r: (_ for _ in ()).throw(httpx.ConnectError("connection refused")), tg=8
    )
    assert s_conn.error and "connection refused" in s_conn.error and s_conn.total_ms >= 0.0

    # 4. MTP warning logged once per TokenizerConfig
    mtp_handler, _ = _build_mtp_mock(tokens_per_chunk=3, num_chunks=2)
    cfg_mtp = TokenizerConfig()
    with caplog.at_level("INFO", logger="tool_eval_bench.runner.throughput"):
        async with MeasurementTestClient(transport=httpx.MockTransport(mtp_handler)) as client:
            a = await _stream_one(
                client,
                "http://localhost:8000/v1",
                "test-model",
                [{"role": "user", "content": "hi"}],
                6,
                None,
                cfg_mtp,
            )
            b = await _stream_one(
                client,
                "http://localhost:8000/v1",
                "test-model",
                [{"role": "user", "content": "hi"}],
                6,
                None,
                cfg_mtp,
            )
    assert a.mtp_chunks_detected and b.mtp_chunks_detected and cfg_mtp.mtp_warned is True
    assert (
        sum(1 for r in caplog.records if "Multi-token prediction (MTP) detected" in r.message) == 1
    )


@pytest.mark.parametrize(
    "delta", [{"content": "ok"}, {"reasoning": "thinking"}, {"reasoning_content": "thinking"}]
)
@pytest.mark.asyncio
async def test_stream_one_ttft_waits_for_first_event(
    delta: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0

    def advance(step_s: float) -> None:
        nonlocal now
        now += step_s

    monkeypatch.setattr(throughput, "time", SimpleNamespace(perf_counter=lambda: now))
    choice: dict = {"delta": delta}
    if "content" not in delta:
        choice["token_ids"] = [42]
    chunks = [_sse({"choices": [choice]}).encode(), b"data: [DONE]\n\n"]
    sample = await _stream_with(
        lambda _r: httpx.Response(
            200,
            stream=_TickingSSEStream(chunks, advance, 0.05),
            headers={"content-type": "text/event-stream"},
        ),
        tg=1,
    )
    assert sample.error is None
    assert sample.ttft_ms == pytest.approx(50.0)
    assert sample.total_ms == pytest.approx(100.0)
    if "content" not in delta:
        assert sample.tg_tokens == 1 and len(sample.token_timestamps) == 1


@pytest.mark.asyncio
async def test_calibrate_and_estimate_latency_modes() -> None:
    seen_retry: list[dict] = []

    def handler(mode: str):
        def inner(req: httpx.Request) -> httpx.Response:
            url = str(req.url)
            if mode == "tokenize" and "/tokenize" in url:
                return httpx.Response(
                    200, json={"count": len(json.loads(req.content).get("prompt", "")) // 4}
                )
            if "/tokenize" in url:
                return httpx.Response(404 if mode != "fail" else 500)
            if "/chat/completions" in url and mode == "probe":
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "hi"}}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 1},
                    },
                )
            if "/chat/completions" in url and mode == "probe_retry":
                body = json.loads(req.content)
                seen_retry.append(body)
                if "max_tokens" in body:
                    return httpx.Response(
                        400,
                        json={
                            "error": {
                                "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                            }
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": 220, "completion_tokens": 1},
                    },
                )
            if mode == "latency_ok":
                return httpx.Response(200, json={"data": []})
            return httpx.Response(500)

        return inner

    for mode, has_tok, default_cpt, conf in [
        ("tokenize", True, False, None),
        ("probe", False, False, None),
        ("fail", False, True, None),
        ("probe_retry", False, False, "probe"),
    ]:
        async with MeasurementTestClient(transport=httpx.MockTransport(handler(mode))) as client:
            cfg = await calibrate(client, "http://localhost:8000", "test-model")
        assert cfg.has_tokenize_endpoint is has_tok and cfg.chars_per_token > 0
        if default_cpt:
            assert cfg.chars_per_token == TokenizerConfig().chars_per_token
        if conf:
            assert (
                len(seen_retry) == 2
                and "max_tokens" in seen_retry[0]
                and "max_completion_tokens" in seen_retry[1]
            )
            assert (
                cfg.output_token_field == "max_completion_tokens"
                and cfg.calibration_confidence == conf
            )

    async with MeasurementTestClient(transport=httpx.MockTransport(handler("latency_ok"))) as ok_c:
        assert await estimate_latency(ok_c, "http://localhost:8000", rounds=3) >= 0.0
    async with MeasurementTestClient(transport=httpx.MockTransport(handler("fail"))) as err_c:
        assert await estimate_latency(err_c, "http://localhost:8000", rounds=3) == 0.0


@pytest.mark.asyncio
async def test_throughput_matrix_and_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TokenizerConfig(has_tokenize_endpoint=True, chars_per_token=2.0)
    counts = iter([5, 15, 10])
    monkeypatch.setattr(throughput_prompt, "_tokenize_text", _async_return(0))
    monkeypatch.setattr(
        throughput_prompt,
        "_tokenize_text",
        lambda *_a, **_kw: asyncio.sleep(0, result=next(counts)),
    )
    assert await throughput_prompt._build_exact_prompt(
        MagicAsyncClient(), "url", "model", 10, None, cfg
    )

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object):
            return None

    seen: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(throughput, "warmup", _async_return(1.0))
        mp.setattr(throughput, "calibrate", _async_return(cfg))
        mp.setattr(throughput, "estimate_latency", _async_return(2.0))
        mp.setattr(
            throughput,
            "detect_spec_decoding",
            _async_return(speculative.SpecDecodeInfo(active=True, method="mtp")),
        )
        mp.setattr(
            throughput,
            "measure_concurrent",
            lambda *_a, depth=0, concurrency=1, **_kw: asyncio.sleep(
                0, result=_cov_sample(depth=depth, concurrency=concurrency)
            ),
        )

        async def callback(_sample: ThroughputSample, idx: int, _total: int) -> None:
            seen.append(idx)

        result = await throughput.run_throughput_matrix(
            "url",
            "model",
            client_factory=lambda **_kw: Client(),
            depths=[0, 10],
            concurrency_levels=[2, 1],
            on_sample=callback,
        )
        assert (
            result.spec_decoding_detected is True
            and [s.concurrency for s in result.samples] == [1, 2, 1, 2]
            and seen == [0, 1, 2, 3]
        )

    monkeypatch.setattr(
        throughput,
        "_stream_one",
        _async_return(_cov_sample(pp_tokens=10, tg_tokens=5, ttft_ms=2, pp_tps=100)),
    )
    assert (
        await throughput.measure_single(MagicAsyncClient(), "url", "m", pp=10, tg=5, depth=2)
    ).requested_depth == 2
    agg = await throughput.measure_concurrent(
        MagicAsyncClient(), "url", "m", pp=10, tg=5, depth=2, concurrency=2
    )
    assert (
        agg.tg_tokens == 5
        and agg.concurrency == 2
        and agg.tg_tps == pytest.approx(10 / (agg.total_ms / 1000), rel=0.05)
    )

    for seq in (
        [_cov_sample(error="bad"), RuntimeError("boom")],
        [_cov_sample(pp_tokens=10, tg_tokens=5), _cov_sample(error="503 overloaded")],
    ):
        it = iter(seq)

        async def next_item(*_a: object, _it=it, **_kw: object):
            v = next(_it)
            if isinstance(v, Exception):
                raise v
            return v

        monkeypatch.setattr(throughput, "_stream_one", next_item)
        failed = await throughput.measure_concurrent(
            MagicAsyncClient(), "url", "m", pp=10, tg=5, depth=64, concurrency=2
        )
        assert (
            failed.error
            and failed.concurrency == 2
            and failed.requested_pp == 10
            and failed.requested_depth == 64
        )


@pytest.mark.asyncio
async def test_streamed_nulls_cancellation_and_fallback_prompts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(404)
        mode = request.headers.get("x-tp-mode", "json-stream")
        if mode == "probe-null":
            return httpx.Response(200, json={"usage": {"prompt_tokens": None}})
        if mode == "json-stream":
            payload = json.dumps(
                {
                    "choices": [{"message": {"content": "hello world"}}],
                    "usage": {"prompt_tokens": 14, "completion_tokens": 2},
                }
            ).encode()
            return httpx.Response(
                200, headers={"content-type": "application/json"}, stream=_ByteChunks([payload])
            )
        sse_chunks = (
            b'data: 5\r\n\r\ndata: {"choices": [{"delta": null}]}\r\n\r\ndata: {\r\n'
            b'data:   "choices": [{"delta": {"content": "tok"}}],\r\n'
            b'data:   "usage": {"prompt_tokens": 10, "completion_tokens": 3}\r\n'
            b'data: }\r\n\r\ndata: {"choices": [], "usage": {"prompt_tokens": null, "completion_tokens": null}}\r\n\r\ndata: [DONE]\r\n\r\n'
        )
        return httpx.Response(
            200, headers={"content-type": "text/plain"}, stream=_ByteChunks([sse_chunks])
        )

    async with HTTPMeasurementClient(
        base_url="http://localhost:8000",
        timeout=5.0,
        completion_headers={"x-tp-mode": "probe-null"},
        transport=httpx.MockTransport(handler),
    ) as c:
        assert (
            await calibrate(c, "http://localhost:8000", "m")
        ).calibration_confidence == "heuristic"
    for mode, pp, tg in [("json-stream", 14, 2), ("sse-nulls", 10, 3)]:
        async with HTTPMeasurementClient(
            base_url="http://localhost:8000",
            timeout=5.0,
            completion_headers={"x-tp-mode": mode},
            transport=httpx.MockTransport(handler),
        ) as c:
            s = await _stream_one(
                c,
                "http://localhost:8000",
                "m",
                [{"role": "user", "content": "hi"}],
                4,
                None,
                TokenizerConfig(supports_return_token_ids=False),
            )
            assert s.error is None and s.pp_tokens == pp and s.tg_tokens == tg

    async with HTTPMeasurementClient(
        base_url="http://localhost:8000",
        timeout=5.0,
        transport=httpx.MockTransport(
            lambda r: (
                (_ for _ in ()).throw(asyncio.CancelledError("abort"))
                if r.url.path.endswith("/chat/completions")
                else httpx.Response(404)
            )
        ),
    ) as cc:
        with pytest.raises(asyncio.CancelledError):
            await throughput.measure_concurrent(
                cc,
                "http://localhost:8000",
                "m",
                pp=32,
                tg=8,
                concurrency=2,
                tok_cfg=TokenizerConfig(supports_return_token_ids=False),
            )

    # Fallback heuristic for direct exact prompt and unreachable /tokenize
    assert (
        len(
            await _build_exact_prompt(
                MagicAsyncClient(),
                "http://localhost:8000",
                "m",
                25,
                None,
                TokenizerConfig(has_tokenize_endpoint=False, chars_per_token=4.0),
            )
        )
        == 100
    )
    async with MeasurementTestClient(
        transport=httpx.MockTransport(
            lambda _r: (_ for _ in ()).throw(httpx.ConnectError("unreachable"))
        )
    ) as c_err:
        msgs = await _build_messages(
            c_err,
            "http://localhost:8000",
            "m",
            pp=40,
            depth=20,
            api_key=None,
            tok_cfg=TokenizerConfig(has_tokenize_endpoint=True, chars_per_token=3.0),
        )
    assert (
        [m["role"] for m in msgs] == ["system", "user"]
        and len(msgs[0]["content"]) == 60
        and len(msgs[1]["content"]) == 120
    )


@pytest.mark.asyncio
async def test_warmup_rewrites_probe_serialization_and_bounded_hi() -> None:
    seen_warmup: list[dict] = []

    def rewrite_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_warmup.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens."
                    }
                },
            )
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "temperature must be default"}})
        if "chat_template_kwargs" in body:
            return httpx.Response(400, text="unknown extra field")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    cfg1 = TokenizerConfig()
    await warmup(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(
            HTTPMeasurementClient, transport=httpx.MockTransport(rewrite_handler)
        ),
        tok_cfg=cfg1,
    )
    assert (
        len(seen_warmup) == 4
        and cfg1.output_token_field == "max_completion_tokens"
        and cfg1.strip_sampling_params is True
    )
    assert (
        all(k not in seen_warmup[-1] for k in ("max_tokens", "temperature", "chat_template_kwargs"))
        and seen_warmup[-1]["max_completion_tokens"] > 0
    )

    # strip_sampling_params persists into _stream_one; concurrent probe serializes token_ids check + assigns distinct nonces
    reqs: list[dict] = []

    def conc_handler(req: httpx.Request) -> httpx.Response:
        p = json.loads(req.content)
        reqs.append(p)
        if "temperature" in p:
            return httpx.Response(400, json={"error": {"message": "unsupported temperature"}})
        if "return_token_ids" in p:
            return httpx.Response(
                400, json={"error": {"message": "unsupported parameter: return_token_ids"}}
            )
        return _sse_ok()

    cfg2 = TokenizerConfig(has_tokenize_endpoint=False, supports_return_token_ids=None)
    assert (
        await warmup(
            "http://localhost:8000/v1",
            "m",
            client_factory=lambda *_a, **_kw: MeasurementTestClient(
                transport=httpx.MockTransport(conc_handler)
            ),
            tok_cfg=cfg2,
        )
        > 0
    )
    assert cfg2.strip_sampling_params is True
    reqs.clear()
    async with MeasurementTestClient(transport=httpx.MockTransport(conc_handler)) as c2:
        s = await throughput.measure_concurrent(
            c2,
            "http://localhost:8000/v1",
            "m",
            pp=16,
            tg=2,
            depth=0,
            concurrency=4,
            api_key=None,
            tok_cfg=cfg2,
        )
    assert (
        s.error is None and cfg2.supports_return_token_ids is False and "temperature" not in reqs[0]
    )
    assert sum(1 for r in reqs if "return_token_ids" in r) == 1
    prompts = [r["messages"][0]["content"] for r in reqs if "return_token_ids" not in r]
    assert len(prompts) == 4 and len(set(prompts)) == 4

    # R2.2: confirmed supports_return_token_ids=True is not cleared by unrelated 400
    cfg_true = TokenizerConfig(supports_return_token_ids=True)
    err_s = await _stream_with(
        lambda _r: httpx.Response(400, json={"error": {"message": "temperature out of range"}}),
        tg=4,
        tok_cfg=cfg_true,
    )
    assert err_s.error is not None and cfg_true.supports_return_token_ids is True

    # R2.4: bounded hi + mid-search tokenize failure disables tokenize endpoint
    cfg_tok = TokenizerConfig(has_tokenize_endpoint=True, chars_per_token=4.0)
    cfg_tok.get_filler_pool(200_000)
    calls = 0

    def tok_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(req.content)
        assert len(body["content"]) <= 800
        return (
            httpx.Response(503, text="unavailable")
            if calls >= 2
            else httpx.Response(200, json={"tokens": list(range(len(body["content"]) // 4))})
        )

    async with MeasurementTestClient(transport=httpx.MockTransport(tok_handler)) as c_tok:
        assert (
            len(
                await _build_exact_prompt(
                    c_tok,
                    "http://localhost:8000",
                    "m",
                    target_tokens=20,
                    api_key=None,
                    tok_cfg=cfg_tok,
                )
            )
            > 0
        )
    assert (
        cfg_tok.has_tokenize_endpoint is False
        and cfg_tok.calibration_confidence == "heuristic"
        and cfg_tok.calibration_state is CalibrationState.HEURISTIC
    )


# ---------------------------------------------------------------------------
# Telemetry honesty, buffering reconciliation, prefill floor, & script collapse
# ---------------------------------------------------------------------------


class _ClockedSSEStream(httpx.AsyncByteStream):
    """Yield SSE byte frames while advancing a mocked ``perf_counter`` clock."""

    def __init__(self, steps: list[tuple[float, bytes]], clock: list[float]) -> None:
        self._steps = steps
        self._clock = clock

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for t, chunk in self._steps:
            self._clock[0] = t
            yield chunk


def test_throughput_sample_to_result_and_script_collapse() -> None:
    from tool_eval_bench.domain.loop_detection import detect_script_collapse

    clean = ThroughputSample(pp_tokens=100, tg_tokens=20)
    assert "stream_buffered" not in clean.to_result()
    assert "cached_tokens" not in clean.to_result()
    assert "reasoning_tokens" not in clean.to_result()

    enriched = ThroughputSample(
        pp_tokens=100,
        tg_tokens=20,
        stream_buffered=True,
        cached_tokens=64,
        reasoning_tokens=12,
    ).to_result()
    assert enriched["stream_buffered"] is True
    assert enriched["cached_tokens"] == 64
    assert enriched["reasoning_tokens"] == 12

    assert detect_script_collapse("") == (False, 0.0)
    assert detect_script_collapse("12345 — ° …") == (False, 0.0)
    assert detect_script_collapse("こんにちは世界") == (False, 1.0)
    assert detect_script_collapse("“Smart quotes” and 18°C in normal English prose.") == (
        False,
        0.0,
    )
    collapsed, ratio = detect_script_collapse("Normal English words then " + "崩" * 4)
    assert collapsed is True and ratio >= 0.05
    safe, ratio_low = detect_script_collapse("a" * 30 + "é")
    assert safe is False and ratio_low < 0.05


@pytest.mark.asyncio
async def test_stream_telemetry_tool_deltas_buffering_and_burst_honesty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])

    # 1. Tool-call fragments count as visible chunks + usage/timings extracted cleanly
    tool_steps = [
        (
            100.10,
            _sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "function": {"name": "search", "arguments": ""},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ).encode(),
        ),
        (
            100.20,
            _sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": '{"q":'}}]
                            }
                        }
                    ]
                }
            ).encode(),
        ),
        (
            100.30,
            _sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": '"hi"}'}}]
                            }
                        }
                    ]
                }
            ).encode(),
        ),
        (
            100.31,
            (
                _sse(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 40,
                            "completion_tokens": 3,
                            "prompt_cache_hit_tokens": 16,
                            "completion_tokens_details": {"reasoning_tokens": 0},
                        },
                        "timings": {"prompt_ms": 95.0, "predicted_ms": 200.0},
                    }
                )
                + "data: [DONE]\n\n"
            ).encode(),
        ),
    ]
    s_tool = await _stream_with(
        lambda _r: httpx.Response(
            200,
            stream=_ClockedSSEStream(tool_steps, clock),
            headers={"content-type": "text/event-stream"},
        ),
        tg=8,
        tok_cfg=TokenizerConfig(supports_return_token_ids=False),
    )
    assert s_tool.error is None
    assert s_tool.visible_chunks == 3
    assert s_tool.cached_tokens == 16
    assert s_tool.reasoning_tokens == 0
    assert (s_tool.server_prompt_ms, s_tool.server_predicted_ms) == (95.0, 200.0)
    assert s_tool.ttft_ms == pytest.approx(100.0)
    assert s_tool.stream_buffered is False

    # 2. Buffered single-chunk stream with bounded server timings reconciles TTFT and tg_tps
    clock[0] = 200.0
    buffered_steps = [
        (
            201.00,
            (
                _sse({"choices": [{"delta": {"content": "word " * 32}}]})
                + _sse(
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 33},
                        "timings": {"prompt_ms": 200.0, "predicted_ms": 800.0},
                    }
                )
                + "data: [DONE]\n\n"
            ).encode(),
        )
    ]
    s_buf = await _stream_with(
        lambda _r: httpx.Response(
            200,
            stream=_ClockedSSEStream(buffered_steps, clock),
            headers={"content-type": "text/event-stream"},
        ),
        tg=33,
        tok_cfg=TokenizerConfig(supports_return_token_ids=False),
    )
    assert s_buf.stream_buffered is True
    assert s_buf.ttft_ms == pytest.approx(200.0)
    assert s_buf.pp_tps == pytest.approx(1000.0)
    assert s_buf.tg_tps == pytest.approx(32 / 0.8)

    # 3. Buffered stream without valid bounded timings (or invalid negative/NaN timings) stays flagged
    clock[0] = 300.0
    unbounded_steps = [
        (
            300.50,
            (
                _sse({"choices": [{"delta": {"content": "word " * 20}}]})
                + _sse(
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                        "timings": {"prompt_ms": -5.0, "predicted_ms": float("nan")},
                    }
                )
                + "data: [DONE]\n\n"
            ).encode(),
        )
    ]
    s_unb = await _stream_with(
        lambda _r: httpx.Response(
            200,
            stream=_ClockedSSEStream(unbounded_steps, clock),
            headers={"content-type": "text/event-stream"},
        ),
        tg=20,
        tok_cfg=TokenizerConfig(supports_return_token_ids=False),
    )
    assert s_unb.stream_buffered is True
    assert s_unb.server_prompt_ms is None and s_unb.server_predicted_ms is None
    assert s_unb.ttft_ms == pytest.approx(500.0)

    # 4. Multi-char initial burst followed by paced chunks excludes burst chars proportionally
    clock[0] = 400.0
    burst_steps = [
        (400.2000, _sse({"choices": [{"delta": {"content": "A" * 90}}]}).encode()),
        (400.2004, _sse({"choices": [{"delta": {"content": "B" * 90}}]}).encode()),
        (400.7004, _sse({"choices": [{"delta": {"content": "C" * 10}}]}).encode()),
        (401.2004, _sse({"choices": [{"delta": {"content": "D" * 10}}]}).encode()),
        (
            401.2004,
            (
                _sse({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 100}})
                + "data: [DONE]\n\n"
            ).encode(),
        ),
    ]
    s_burst = await _stream_with(
        lambda _r: httpx.Response(
            200,
            stream=_ClockedSSEStream(burst_steps, clock),
            headers={"content-type": "text/event-stream"},
        ),
        tg=100,
        tok_cfg=TokenizerConfig(supports_return_token_ids=False),
    )
    # 180 of 200 chars arrived in first burst (ending at 400.2004); remaining 20 chars = 10% -> 10 tokens over 1.0s
    assert s_burst.stream_buffered is False
    assert s_burst.tg_tps == pytest.approx(10.0, rel=1e-3)


def test_fit_prefill_floor_and_estimate_queue_waits() -> None:
    from tool_eval_bench.runner.throughput import (
        PrefillFloorFit,
        estimate_queue_waits,
        fit_prefill_floor,
    )

    # True model: seconds = 0.04 + tokens / 2000.0; queue waits on top of ~70% of points
    pts: list[tuple[int, float]] = []
    for idx, tok in enumerate((256, 512, 1024, 2048, 4096)):
        floor = 0.04 + tok / 2000.0
        pts.append((tok, floor))
        pts.append((tok, floor + 0.02 * (idx + 1)))
        pts.append((tok, floor + 0.08 * (idx + 1)))

    fit = fit_prefill_floor(pts, quantile=0.10, resamples=100, seed=42)
    assert fit is not None
    assert fit.fixed_s == pytest.approx(0.04, abs=0.015)
    assert 0.0 <= fit.fixed_ci_low_s <= fit.fixed_ci_high_s
    assert fit.prefill_tps == pytest.approx(2000.0, rel=0.05)

    # Zero-intercept boundary fit
    zero_pts = [(512, 512 / 1000.0), (1024, 1024 / 1000.0), (2048, 2048 / 1000.0)]
    zfit = fit_prefill_floor(zero_pts)
    assert zfit is not None
    assert zfit.fixed_s == pytest.approx(0.0, abs=1e-6)
    assert zfit.prefill_tps == pytest.approx(1000.0, rel=1e-3)

    # Rejection cases: < 3 distinct sizes, flat/negative slopes, noisy >5% negative slopes, bad args
    assert fit_prefill_floor([(100, 0.1), (200, 0.2), (100, 0.15)]) is None
    assert fit_prefill_floor([(100, 0.2), (200, 0.2), (400, 0.2)]) is None
    assert fit_prefill_floor([(100, 0.5), (200, 0.4), (400, 0.1)]) is None
    assert fit_prefill_floor(pts, quantile=0.0) is None
    assert fit_prefill_floor(pts, resamples=0) is None
    noisy_neg = [
        (100, 0.5),
        (100, 0.05),
        (200, 0.08),
        (200, 0.4),
        (400, 0.06),
        (400, 0.3),
    ]
    assert fit_prefill_floor(noisy_neg, resamples=100, seed=42) is None

    # Queue wait estimation per concurrency (median and p90 ms)
    model_fit = PrefillFloorFit(
        fixed_s=0.05, fixed_ci_low_s=0.04, fixed_ci_high_s=0.06, prefill_tps=1000.0
    )
    # At pp_tokens=500 -> floor = (0.05 + 0.5) * 1000 = 550 ms
    samples = [
        ThroughputSample(pp_tokens=500, concurrency=1, ttft_ms=540.0),  # clamped to 0
        ThroughputSample(pp_tokens=500, concurrency=1, ttft_ms=560.0),  # 10 ms
        ThroughputSample(pp_tokens=500, concurrency=1, ttft_ms=580.0),  # 30 ms
        ThroughputSample(pp_tokens=500, concurrency=4, ttft_ms=650.0),  # 100 ms
        ThroughputSample(pp_tokens=500, concurrency=4, ttft_ms=750.0),  # 200 ms
        ThroughputSample(pp_tokens=500, concurrency=4, ttft_ms=950.0),  # 400 ms
        ThroughputSample(pp_tokens=500, concurrency=4, ttft_ms=9999.0, error="timeout"),
        ThroughputSample(pp_tokens=0, concurrency=2, ttft_ms=100.0),
    ]
    waits = estimate_queue_waits(samples, model_fit)
    assert list(waits) == [1, 4]
    assert waits[1][0] == pytest.approx(10.0)
    assert waits[1][1] == pytest.approx(26.0)
    assert waits[4][0] == pytest.approx(200.0)
    assert waits[4][1] == pytest.approx(360.0)
    assert estimate_queue_waits(samples, PrefillFloorFit(0.0, 0.0, 0.0, 0.0)) == {}


@pytest.mark.asyncio
async def test_measure_concurrent_propagates_telemetry_and_buffered_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.runner import throughput as tp_mod
    from tool_eval_bench.runner.throughput import (
        ThroughputSample,
        TokenizerConfig,
        measure_concurrent,
    )

    samples = [
        ThroughputSample(
            pp_tokens=128,
            tg_tokens=64,
            depth=0,
            concurrency=2,
            ttft_ms=20.0,
            total_ms=500.0,
            pp_tps=1000.0,
            tg_tps=80.0,
            stream_buffered=True,
            usage_present=True,
            cached_tokens=64,
            reasoning_tokens=10,
        ),
        ThroughputSample(
            pp_tokens=128,
            tg_tokens=64,
            depth=0,
            concurrency=2,
            ttft_ms=24.0,
            total_ms=520.0,
            pp_tps=950.0,
            tg_tps=76.0,
            stream_buffered=False,
            usage_present=True,
            timings_present=True,
            cached_tokens=32,
            reasoning_tokens=6,
        ),
    ]
    it = iter(samples)

    async def fake_stream_one(*args: object, **kwargs: object) -> ThroughputSample:
        return next(it)

    monkeypatch.setattr(tp_mod, "_stream_one", fake_stream_one)

    class _DummyClient:
        pass

    agg = await measure_concurrent(
        _DummyClient(),  # type: ignore[arg-type]
        "http://localhost:8000",
        "m",
        pp=128,
        tg=64,
        depth=0,
        concurrency=2,
        tok_cfg=TokenizerConfig(supports_return_token_ids=False),
    )
    assert agg.stream_buffered is True
    assert agg.tg_req_tps == pytest.approx(78.0)
    assert agg.usage_present is True
    assert agg.timings_present is True
    assert agg.cached_tokens == 96
    assert agg.reasoning_tokens == 16


@pytest.mark.asyncio
async def test_recalibration_failure_and_matrix_heuristic_log(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_tokenize_handler(mode: str):
        def inner(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/tokenize"):
                return httpx.Response(404)
            if mode == "probe_ok":
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 1},
                    },
                )
            return httpx.Response(500)

        return inner

    cfg_fail = TokenizerConfig(calibration_state=CalibrationState.TOKENIZE, chars_per_token=3.2)
    async with MeasurementTestClient(
        transport=httpx.MockTransport(fail_tokenize_handler("probe_fail"))
    ) as client:
        await calibrate(client, "http://localhost:8000", "m", tok_cfg=cfg_fail)
    assert (
        cfg_fail.calibration_state is CalibrationState.HEURISTIC
        and cfg_fail.has_tokenize_endpoint is False
        and cfg_fail.calibration_confidence == "heuristic"
    )

    cfg_probe = TokenizerConfig(has_tokenize_endpoint=True, chars_per_token=3.2)
    async with MeasurementTestClient(
        transport=httpx.MockTransport(fail_tokenize_handler("probe_ok"))
    ) as client:
        await calibrate(client, "http://localhost:8000", "m", tok_cfg=cfg_probe)
    assert (
        cfg_probe.calibration_state is CalibrationState.PROBE
        and cfg_probe.has_tokenize_endpoint is False
        and cfg_probe.calibration_confidence == "probe"
    )

    class _ClientCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object):
            return None

    with monkeypatch.context() as mp:
        mp.setattr(throughput, "warmup", _async_return(1.0))
        mp.setattr(throughput, "calibrate", _async_return(TokenizerConfig()))
        mp.setattr(throughput, "estimate_latency", _async_return(1.0))
        mp.setattr(
            throughput,
            "detect_spec_decoding",
            _async_return(speculative.SpecDecodeInfo(active=False)),
        )
        mp.setattr(
            throughput,
            "measure_concurrent",
            _async_return(_cov_sample(depth=0, concurrency=1)),
        )
        with caplog.at_level("INFO", logger="tool_eval_bench.runner.throughput"):
            await throughput.run_throughput_matrix(
                "url",
                "model",
                client_factory=lambda **_kw: _ClientCM(),
                depths=[0],
                concurrency_levels=[1],
            )
    assert any("chars/token (heuristic)" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_warmup_and_stream_probe_isolation() -> None:
    # 1. warmup honors pre-set max_completion_tokens rather than hardcoding max_tokens
    seen: list[dict] = []

    def mct_handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    field_name = "max_completion_tokens"
    cfg_mct = TokenizerConfig(output_token_field=field_name)
    await warmup(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(HTTPMeasurementClient, transport=httpx.MockTransport(mct_handler)),
        tok_cfg=cfg_mct,
    )
    assert (
        len(seen) == 1
        and "max_completion_tokens" in seen[0]
        and "max_tokens" not in seen[0]
        and cfg_mct.max_tokens_support is KnobSupport.UNSUPPORTED
    )

    # 2. _include_token_ids=False does not latch return_token_ids or capability_state as PROBED
    probe_bodies: list[dict] = []

    def record_sse(req: httpx.Request) -> httpx.Response:
        probe_bodies.append(json.loads(req.content))
        return _sse_ok()

    cfg_lazy = TokenizerConfig()
    s_no_ids = await _stream_with(record_sse, tg=4, tok_cfg=cfg_lazy, _include_token_ids=False)
    assert (
        s_no_ids.error is None
        and "return_token_ids" not in probe_bodies[0]
        and cfg_lazy.supports_return_token_ids is None
        and cfg_lazy.return_token_ids_support is KnobSupport.UNKNOWN
        and cfg_lazy.capability_state is CapabilityProbeState.UNPROBED
        and cfg_lazy.max_tokens_support is KnobSupport.SUPPORTED
        and cfg_lazy.sampling_params_support is KnobSupport.SUPPORTED
    )
    # A second _include_token_ids=False skips locking; a default call then probes return_token_ids
    assert cfg_lazy.needs_capability_probe(False) is False
    assert cfg_lazy.needs_capability_probe(None) is True
    s_with_ids = await _stream_with(record_sse, tg=4, tok_cfg=cfg_lazy)
    assert (
        s_with_ids.error is None
        and probe_bodies[1]["return_token_ids"] is True
        and cfg_lazy.supports_return_token_ids is True
        and cfg_lazy.capability_state is CapabilityProbeState.PROBED
    )

    # 3. Retryable 400 followed by transient 503 leaves shared tok_cfg unmutated
    def reject_then_503(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "unsupported parameter: max_tokens; use max_completion_tokens"
                    }
                },
            )
        if "return_token_ids" in body:
            return httpx.Response(
                400, json={"error": {"message": "unsupported parameter: return_token_ids"}}
            )
        return httpx.Response(503, text="overloaded")

    cfg_warmup_503 = TokenizerConfig()
    with pytest.raises(httpx.HTTPStatusError):
        await warmup(
            "http://localhost:8000/v1",
            "m",
            client_factory=partial(
                HTTPMeasurementClient, transport=httpx.MockTransport(reject_then_503)
            ),
            tok_cfg=cfg_warmup_503,
        )
    assert (
        cfg_warmup_503.output_token_field == "max_tokens"
        and cfg_warmup_503.max_tokens_support is KnobSupport.UNKNOWN
    )

    cfg_stream_503 = TokenizerConfig()
    err_503 = await _stream_with(reject_then_503, tg=4, tok_cfg=cfg_stream_503)
    assert (
        err_503.error is not None
        and cfg_stream_503.output_token_field == "max_tokens"
        and cfg_stream_503.supports_return_token_ids is None
        and cfg_stream_503.capability_state is CapabilityProbeState.UNPROBED
    )

    # 4. Explicit return_token_ids rejection followed by terminal 400 persists only that knob
    def explicit_then_400(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "return_token_ids" in body:
            return httpx.Response(
                400, json={"error": {"message": "unsupported parameter: return_token_ids"}}
            )
        return httpx.Response(400, json={"error": {"message": "invalid model"}})

    cfg_explicit_400 = TokenizerConfig()
    err_400 = await _stream_with(explicit_then_400, tg=4, tok_cfg=cfg_explicit_400)
    assert (
        err_400.error is not None
        and cfg_explicit_400.supports_return_token_ids is False
        and cfg_explicit_400.capability_state is CapabilityProbeState.UNPROBED
    )

    # 5. Lock-free apply_rejection / commit_definitive_rejection branches (non-4xx ignored)
    cfg_unlocked = TokenizerConfig()
    pending = throughput.PendingCapabilityUpdates()
    retry, reason = await throughput.apply_rejection(
        cfg_unlocked, {"max_tokens": 4}, 500, "server error", pending=pending
    )
    assert retry is None and reason is None
    pending.return_token_ids_explicit = True
    await cfg_unlocked.commit_definitive_rejection(pending, 400, lock_held=False)
    assert cfg_unlocked.return_token_ids_support is KnobSupport.UNSUPPORTED


def test_stream_accumulator_phases_guards_and_engine_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])

    # 1. Coarse/mocked clock where mark_done() lands at end_of_stream_time == t0 + double finalize guard
    sample = ThroughputSample()
    acc = throughput._StreamMetricsAccumulator(t0=100.0)
    assert acc.phase is StreamPhase.AWAITING_FIRST
    assert acc.end_of_stream_time is None
    acc.consume_chunk({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "t1"}]}}]}, sample)
    assert acc.phase is StreamPhase.TOOL_DELTA_ONLY
    acc.consume_chunk({"choices": [{"delta": {"content": "a"}}]}, sample)
    assert acc.phase is StreamPhase.FIRST_BURST
    clock[0] = 100.0
    acc.mark_done()
    assert acc.phase is StreamPhase.DONE and acc.end_of_stream_time == 100.0

    # Advance clock after [DONE]: post-done consume/mark_done/finalize must not inflate total_ms
    clock[0] = 105.0
    acc.mark_done()
    acc.consume_chunk({"choices": [{"delta": {"content": "late"}}]}, sample)
    out1 = acc.finalize(sample, None)
    assert (
        acc.phase is StreamPhase.FINALIZED
        and out1.total_ms == 0.0
        and out1.visible_chunks == 1
        and out1.stream_buffered is False
    )
    clock[0] = 110.0
    out2 = acc.finalize(sample, None)
    assert out2 is out1 and out2.total_ms == 0.0 and out2.stream_buffered is False

    # 2. Explicit "speculative": None falls through to "tensorfold"; empty/None later chunks don't overwrite
    s_eng = ThroughputSample()
    acc2 = throughput._StreamMetricsAccumulator(t0=200.0)
    clock[0] = 200.1
    acc2.consume_chunk(
        {
            "speculative": None,
            "tensorfold": {"draft_n": 6, "draft_n_accepted": 4},
            "metrics": {
                "speculative_decoding": {"accepted": 4},
                "speculation": {"draft_tokens": 6},
            },
            "choices": [{"delta": {"content": "x"}}],
        },
        s_eng,
    )
    assert s_eng.tensorfold_spec_metrics == {"draft_n": 6, "draft_n_accepted": 4}
    assert s_eng.spec_decode_metrics == {"accepted": 4}
    assert s_eng.splash_spec_metrics == {"draft_tokens": 6}

    clock[0] = 200.2
    acc2.consume_chunk(
        {
            "speculative": {},
            "tensorfold": None,
            "metrics": {"speculative_decoding": {}, "speculation": {}},
            "choices": [{"delta": {"content": "y"}}],
        },
        s_eng,
    )
    assert acc2.phase is StreamPhase.STREAMING
    assert s_eng.tensorfold_spec_metrics == {"draft_n": 6, "draft_n_accepted": 4}
    assert s_eng.spec_decode_metrics == {"accepted": 4}
    assert s_eng.splash_spec_metrics == {"draft_tokens": 6}

    # SSE error transitions accumulator to DONE and ignores subsequent chunks
    err = acc2.consume_chunk({"error": {"type": "invalid_request_error", "message": "boom"}}, s_eng)
    assert err is not None and err.error and acc2.phase is StreamPhase.DONE
    assert (
        acc2.consume_chunk({"choices": [{"delta": {"content": "ignored"}}]}, s_eng) is None
        and acc2.visible_chunks == 2
    )
