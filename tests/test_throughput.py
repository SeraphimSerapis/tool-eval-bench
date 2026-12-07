"""Tests for the throughput measurement module."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from functools import partial

import httpx
import pytest

from tests.conftest import MeasurementTestClient
from tests.coverage_helpers import MagicAsyncClient
from tests.coverage_helpers import throughput_sample as _cov_sample
from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.runner import speculative, throughput, throughput_prompt
from tool_eval_bench.runner.throughput import (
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

# Windows timers can wake asyncio.sleep slightly early, so TTFT assertions check half the delay.
_FIRST_EVENT_DELAY_S = 0.05


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


class _StreamedBody(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):  # type: ignore[override]
        yield self._data


class _DelayedSSEStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], delay_seconds: float) -> None:
        self._chunks = chunks
        self._delay_seconds = delay_seconds

    async def __aiter__(self):
        for chunk in self._chunks:
            await asyncio.sleep(self._delay_seconds)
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
async def test_stream_one_ttft_waits_for_first_event(delta: dict) -> None:
    choice: dict = {"delta": delta}
    if "content" not in delta:
        choice["token_ids"] = [42]
    chunks = [_sse({"choices": [choice]}).encode(), b"data: [DONE]\n\n"]
    sample = await _stream_with(
        lambda _r: httpx.Response(
            200,
            stream=_DelayedSSEStream(chunks, _FIRST_EVENT_DELAY_S),
            headers={"content-type": "text/event-stream"},
        ),
        tg=1,
    )
    assert sample.error is None and sample.ttft_ms >= _FIRST_EVENT_DELAY_S * 1000 / 2
    if "content" not in delta:
        assert (
            sample.ttft_ms < sample.total_ms
            and sample.tg_tokens == 1
            and len(sample.token_timestamps) == 1
        )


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
    assert cfg_tok.has_tokenize_endpoint is False
