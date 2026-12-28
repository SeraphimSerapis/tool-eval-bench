"""Tests for speculative decoding / MTP benchmarking module."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from tests.conftest import MeasurementTestClient
from tests.coverage_helpers import MagicAsyncClient
from tests.coverage_helpers import throughput_sample as _cov_sample
from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.domain.spec_decode import suggested_draft_window, window_utilization
from tool_eval_bench.runner import speculative
from tool_eval_bench.runner.speculative import (
    SpecDecodeCounters,
    SpecDecodeInfo,
    SpecDecodeSample,
    detect_spec_decoding,
    parse_prometheus_spec_metrics,
    pool_spec_samples,
    scrape_spec_metrics,
)
from tool_eval_bench.runner.throughput import ThroughputSample, TokenizerConfig


async def _detect_from_metrics(body: str, *, backend_hint: str = "auto") -> SpecDecodeInfo:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, text=body))
    async with MeasurementTestClient(transport=transport) as client:
        return await detect_spec_decoding(client, "http://host:8000/v1", backend_hint=backend_hint)


def _llamacpp_metrics(drafted: int, accepted: int, steps: int) -> str:
    return (
        "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed\n"
        "llamacpp:prompt_tokens_total 212548\n"
        f"llamacpp:spec_decode_num_draft_tokens_total {drafted}\n"
        f"llamacpp:spec_decode_num_accepted_tokens_total {accepted}\n"
        f"llamacpp:spec_decode_num_drafts_total {steps}\n"
    )


_VLLM_SPEC_LINES = """\
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{{engine="0",model_name="{model}"}} 50.0
vllm:spec_decode_num_draft_tokens_total{{engine="0",model_name="{model}"}} 200.0
vllm:spec_decode_num_accepted_tokens_total{{engine="0",model_name="{model}"}} 100.0
"""


@pytest.mark.parametrize(
    ("kwargs", "expected_rate", "expected_len"),
    [
        (dict(accepted_tokens=75, draft_tokens=100), 0.75, None),
        (dict(accepted_tokens=0, draft_tokens=0), None, None),
        (dict(accepted_tokens=120, num_drafts=40), None, 4.0),
        (dict(accepted_tokens=50, num_drafts=0), None, None),
        (dict(accepted_tokens=200, draft_tokens=300, num_drafts=80), 200 / 300, 3.5),
    ],
)
def test_spec_decode_counters(
    kwargs: dict, expected_rate: float | None, expected_len: float | None
) -> None:
    c = SpecDecodeCounters(**kwargs)
    assert (
        c.acceptance_rate == expected_rate
        if expected_rate is None
        else c.acceptance_rate == pytest.approx(expected_rate)
    )
    assert (
        c.acceptance_length == expected_len
        if expected_len is None
        else c.acceptance_length == pytest.approx(expected_len)
    )


@pytest.mark.parametrize(
    ("text", "acc", "draft", "steps", "rate", "length"),
    [
        (
            "# HELP vllm:spec_decode_num_accepted_tokens_total x\n"
            "vllm:spec_decode_num_accepted_tokens_total 1542\n"
            "vllm:spec_decode_num_draft_tokens_total 2100\n"
            "vllm:spec_decode_num_drafts_total 525\n",
            1542,
            2100,
            525,
            1542 / 2100,
            1 + 1542 / 525,
        ),
        (
            "spec_decode_num_accepted_tokens 800\nspec_decode_num_draft_tokens 1200\nspec_decode_num_drafts 300\n",
            800,
            1200,
            300,
            800 / 1200,
            1 + 800 / 300,
        ),
        (
            'vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="Qwen3.6-35B"} 6086.0\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen3.6-35B"} 7216.0\n'
            'vllm:spec_decode_num_drafts_total{engine="0",model_name="Qwen3.6-35B"} 3608.0\n',
            6086.0,
            7216.0,
            3608.0,
            6086 / 7216,
            1 + 6086 / 3608,
        ),
        (
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 40\n'
            'vllm:spec_decode_num_accepted_tokens_total{engine="1"} 60\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0"} 50\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="1"} 100\n'
            'vllm:spec_decode_num_drafts_total{engine="0"} 10\n'
            'vllm:spec_decode_num_drafts_total{engine="1"} 20\n',
            100,
            150,
            30,
            100 / 150,
            1 + 100 / 30,
        ),
        (
            "llamacpp:spec_decode_num_accepted_tokens_total 90\n"
            "llamacpp:spec_decode_num_draft_tokens_total 300\n"
            "llamacpp:spec_decode_num_drafts_total 30\n",
            90,
            300,
            30,
            0.3,
            4.0,
        ),
        (
            "spec_decode_num_accepted_tokens_total 500.0\nspec_decode_num_draft_tokens_total 750.0\nspec_decode_num_drafts_total 200.0\n",
            500,
            750,
            200,
            500 / 750,
            3.5,
        ),
        ("vllm:num_requests_running 0\n", 0, 0, None, None, None),
        (
            "spec_decode_num_accepted_tokens 100\nspec_decode_num_draft_tokens 200\n",
            100,
            200,
            None,
            0.5,
            None,
        ),
        (
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 1.5e+04\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0"} 2.1e+04\n'
            'vllm:spec_decode_num_drafts_total{engine="0"} 5.25e+03\n',
            15000.0,
            21000.0,
            5250.0,
            15000 / 21000,
            1 + 15000 / 5250,
        ),
    ],
)
def test_parse_prometheus_spec_metrics(
    text: str,
    acc: float,
    draft: float,
    steps: float | None,
    rate: float | None,
    length: float | None,
) -> None:
    counters = parse_prometheus_spec_metrics(text)
    assert (counters.accepted_tokens, counters.draft_tokens) == pytest.approx((acc, draft))
    assert (
        counters.num_drafts is None
        if steps is None
        else counters.num_drafts == pytest.approx(steps)
    )
    assert (
        counters.acceptance_rate is None
        if rate is None
        else counters.acceptance_rate == pytest.approx(rate)
    )
    assert (
        counters.acceptance_length is None
        if length is None
        else counters.acceptance_length == pytest.approx(length)
    )


def test_parse_prometheus_ignores_infinite_floats() -> None:
    counters = parse_prometheus_spec_metrics(
        "vllm:spec_decode_num_draft_tokens_total 1e400\n"
        "vllm:spec_decode_num_accepted_tokens_total 12\n"
        "vllm:spec_decode_num_drafts_total 1e400\n"
    )
    assert (counters.accepted_tokens, counters.draft_tokens, counters.has_num_drafts) == (
        12.0,
        0.0,
        False,
    )


def test_spec_decode_sample_and_window_metrics() -> None:
    assert SpecDecodeSample(
        tg_tokens=100, total_ms=2000, ttft_ms=500
    ).effective_tg_tps == pytest.approx(99 / 1.5)
    stream_matched = SpecDecodeSample(
        tg_tokens=101, total_ms=2100, ttft_ms=100, tg_tps=50.0, baseline_tg_tps=50.0
    )
    assert (stream_matched.effective_tg_tps, stream_matched.speedup_ratio) == (
        pytest.approx(50.0),
        pytest.approx(1.0),
    )
    assert SpecDecodeSample(
        tg_tokens=1, total_ms=1000, ttft_ms=500
    ).effective_tg_tps == pytest.approx(2.0)
    assert SpecDecodeSample(
        tg_tokens=50, total_ms=1000, ttft_ms=0
    ).effective_tg_tps == pytest.approx(50.0)
    assert SpecDecodeSample(tg_tokens=0, total_ms=1000).effective_tg_tps == 0.0

    assert SpecDecodeSample(
        tg_tokens=100, total_ms=2000, ttft_ms=500, accepted_tokens_delta=80
    ).goodput == pytest.approx(80 / 1.5, rel=0.01)
    assert SpecDecodeSample(tg_tokens=100, total_ms=2000, ttft_ms=500).goodput is None
    assert (
        SpecDecodeSample(tg_tokens=100, total_ms=2000, ttft_ms=500, accepted_tokens_delta=0).goodput
        == 0.0
    )
    assert SpecDecodeSample(tg_tokens=50, total_ms=0, accepted_tokens_delta=40).goodput == 0.0

    assert SpecDecodeSample(
        tg_tokens=100, total_ms=2000, ttft_ms=500, baseline_tg_tps=40.0
    ).speedup_ratio == pytest.approx((99 / 1.5) / 40.0)
    assert SpecDecodeSample(tg_tokens=100, total_ms=2000, ttft_ms=500).speedup_ratio is None

    assert SpecDecodeSample(
        tg_tokens=100, total_ms=2000, ttft_ms=500, draft_tokens_delta=300
    ).draft_tps == pytest.approx(200.0, rel=0.01)
    assert SpecDecodeSample(tg_tokens=100, total_ms=2000).draft_tps is None
    assert SpecDecodeSample(tg_tokens=100, total_ms=2000, draft_tokens_delta=0).draft_tps is None

    assert SpecDecodeSample(acceptance_rate=0.25).waste_ratio == pytest.approx(0.75)
    assert SpecDecodeSample(acceptance_rate=0.90).waste_ratio == pytest.approx(0.10)
    assert SpecDecodeSample().waste_ratio is None

    assert SpecDecodeSample(
        draft_tokens_delta=315, num_drafts_delta=21
    ).draft_window == pytest.approx(15.0)
    assert SpecDecodeSample(draft_tokens_delta=300).draft_window is None
    assert SpecDecodeSample(draft_tokens_delta=300, num_drafts_delta=0).draft_window is None

    from_ts = SpecDecodeSample.from_throughput_sample(
        ThroughputSample(
            pp_tokens=2048,
            tg_tokens=128,
            depth=0,
            concurrency=1,
            ttft_ms=200,
            total_ms=5000,
            pp_tps=10000,
            tg_tps=25.0,
        ),
        spec_method="mtp",
    )
    assert (from_ts.pp_tokens, from_ts.tg_tokens, from_ts.tg_tps, from_ts.spec_method) == (
        2048,
        128,
        25.0,
        "mtp",
    )
    assert from_ts.acceptance_rate is None and from_ts.effective_tg_tps > 0

    assert ThroughputSample(
        tg_tokens=128, total_ms=4000, ttft_ms=1000, tg_tps=30.0
    ).effective_tg_tps == pytest.approx(127 / 3.0, rel=0.01)
    assert ThroughputSample(tg_tokens=0, total_ms=1000).effective_tg_tps == 0.0
    assert ThroughputSample(
        tg_tokens=128, total_ms=2500, ttft_ms=500, tg_tps=30.0
    ).effective_tg_tps == pytest.approx(63.5)

    assert window_utilization(5.0, 4.0) == pytest.approx(1.0)
    assert window_utilization(1.0, 4.0) == 0.0
    assert window_utilization(2.0, 0.0) is None
    assert window_utilization(1 + 70 / 21, 15.0) == pytest.approx(70 / 315)
    assert suggested_draft_window(1.2, 2.0) is None
    assert suggested_draft_window(3.0, 15.0) == 3
    assert suggested_draft_window(3.0, 3.0) is None

    info = SpecDecodeInfo(active=True, has_prometheus=True, method="mtp")
    assert info.has_prometheus is True and not hasattr(info, "prometheus_available")
    assert SpecDecodeInfo(active=True, has_prometheus=False, method="mtp").has_prometheus is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "hint", "active", "has_prom", "has_timings", "method"),
    [
        (
            200,
            "spec_decode_num_accepted_tokens 100\nspec_decode_num_draft_tokens 200\n",
            "auto",
            True,
            True,
            False,
            "unknown",
        ),
        (
            200,
            "spec_decode_mtp_tokens 100\nspec_decode_num_draft_tokens 200\n",
            "mtp",
            True,
            True,
            False,
            "mtp",
        ),
        (404, "", "mtp", True, False, False, "mtp"),
        (
            200,
            "vllm:prompt_tokens_total 50000\nvllm:generation_tokens_total 12000\n",
            "auto",
            False,
            False,
            False,
            "unknown",
        ),
        (
            200,
            "llamacpp:prompt_tokens_total 19345\nllamacpp:tokens_predicted_total 1157\n",
            "mtp",
            True,
            False,
            True,
            "mtp",
        ),
        (
            200,
            "llamacpp:prompt_tokens_total 19345\nllamacpp:tokens_predicted_total 1157\n",
            "auto",
            False,
            False,
            True,
            "unknown",
        ),
        (200, _llamacpp_metrics(5017, 1787, 1261), "auto", True, True, True, "unknown"),
        (200, _llamacpp_metrics(0, 0, 0), "auto", False, True, True, "unknown"),
        (
            200,
            'vllm:spec_decode_num_draft_tokens_total{model_name="llamacpp:gemma"} 0\n',
            "auto",
            True,
            True,
            False,
            "unknown",
        ),
        (
            200,
            "spec_decode_num_accepted_tokens_total 0\nspec_decode_num_draft_tokens_total 0\n",
            "auto",
            False,
            True,
            False,
            "unknown",
        ),
        # vllm_ series that are all NaN are dropped by the parser, but the
        # prefix still marks a configured vLLM speculator.
        (
            200,
            "vllm_spec_decode_num_draft_tokens_total NaN\nvllm_spec_decode_num_drafts_total NaN\n",
            "auto",
            True,
            True,
            False,
            "unknown",
        ),
        (
            200,
            'vllm:spec_decode_num_draft_tokens_total 200\nexporter:speculative_config{spec_method="suffix"} 1\n',
            "auto",
            True,
            True,
            False,
            "suffix",
        ),
    ],
)
async def test_detect_spec_decoding_matrix(
    status: int,
    body: str,
    hint: str,
    active: bool,
    has_prom: bool,
    has_timings: bool,
    method: str,
) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(status, text=body))
    async with MeasurementTestClient(transport=transport) as client:
        info = await detect_spec_decoding(client, "http://host:8000/v1", backend_hint=hint)
    assert (info.active, info.has_prometheus, info.has_per_request_timings, info.method) == (
        active,
        has_prom,
        has_timings,
        method,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "acme/eagle-7b",
        "/models/ngram-lookup-test",
        "deepseek-ai/DeepSeek-V3-MTP",
        "qwen-multi_token-preview",
        'org/method=\\"eagle\\"',
    ],
)
async def test_detect_spec_decoding_ignores_method_words_in_model_name(model: str) -> None:
    info = await _detect_from_metrics(_VLLM_SPEC_LINES.format(model=model))
    assert (info.active, info.method) == (True, "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "# HELP vllm:spec_decode_num_draft_tokens_total EAGLE draft tokens.\nvllm:spec_decode_num_draft_tokens_total 200\n",
        "spec_decode_eagle_accepted 100\nspec_decode_num_draft_tokens 200\n",
        'vllm:spec_decode_num_draft_tokens_total 200\nhttp_requests_total{method="ngram"} 1\n',
        "# HELP llamacpp:spec_decode_num_draft_tokens_total x\nllamacpp:spec_decode_num_draft_tokens_total 5017\n"
        "llamacpp:spec_decode_num_accepted_tokens_total 1787\nllamacpp:spec_decode_num_drafts_total 1261\n"
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 737\n',
    ],
)
async def test_detect_spec_decoding_keeps_unknown_method_without_label(body: str) -> None:
    info = await _detect_from_metrics(body)
    assert (info.active, info.method) == (True, "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ('model_name="acme/ngram-7b",spec_method="eagle3"', "eagle3"),
        ('speculative_method="NEXTN"', "mtp"),
        ('method="ngram",model_name="acme/eagle-7b"', "ngram"),
    ],
)
async def test_detect_spec_decoding_reads_explicit_method_label(labels: str, expected: str) -> None:
    info = await _detect_from_metrics(f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} 200\n")
    assert info.method == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        ("mtp", "mtp"),
        ("draft_model", "draft_model"),
        ("extract_hidden_states", "extract_hidden_states"),
        ("DRAFT", "draft_model"),
        ("eagle_parallel", "eagle_parallel"),
    ],
)
async def test_detect_spec_decoding_hints_and_unknown_failures(hint: str, expected: str) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(404))
    async with MeasurementTestClient(transport=transport) as client:
        info = await detect_spec_decoding(client, "http://host:8000/v1", backend_hint=hint)
    assert (info.active, info.method) == (True, expected)

    for bad_transport in (
        httpx.MockTransport(lambda r: httpx.Response(404)),
        httpx.MockTransport(lambda r: (_ for _ in ()).throw(ConnectionError("down"))),
    ):
        async with MeasurementTestClient(transport=bad_transport) as client:
            bad = await detect_spec_decoding(
                client, "http://host:8000/v1", backend_hint="unknown_method"
            )
        assert bad.active is False


@pytest.mark.asyncio
async def test_scrape_metrics_states_and_override() -> None:
    for body, expect_none in [
        (
            "spec_decode_num_accepted_tokens 100\nspec_decode_num_draft_tokens 200\nspec_decode_num_drafts 50\n",
            False,
        ),
        ("spec_decode_num_accepted_tokens 0\nspec_decode_num_draft_tokens 0\n", False),
        ("some_other_metric 42\n", True),
    ]:
        async with MeasurementTestClient(
            transport=httpx.MockTransport(lambda r, b=body: httpx.Response(200, text=b))
        ) as client:
            got = await scrape_spec_metrics(client, "http://host:8000/v1")
        assert (got is None) is expect_none

    for bad_transport in (
        httpx.MockTransport(lambda r: httpx.Response(404)),
        httpx.MockTransport(lambda r: (_ for _ in ()).throw(ConnectionError("down"))),
    ):
        async with MeasurementTestClient(transport=bad_transport) as client:
            assert await scrape_spec_metrics(client, "http://host:8000/v1") is None

    mock_client = AsyncMock()
    resp = MagicMock(
        status_code=200,
        text="spec_decode_num_accepted_tokens_total 100\nspec_decode_num_draft_tokens_total 200\n",
    )
    mock_client.metrics = AsyncMock(return_value=resp)
    res = await scrape_spec_metrics(
        mock_client, "http://litellm:4000", metrics_url="http://vllm:8080/metrics"
    )
    assert res is not None and res.accepted_tokens == 100.0
    mock_client.metrics.assert_awaited_once_with(metrics_url="http://vllm:8080/metrics")

    det = await detect_spec_decoding(
        mock_client, "http://litellm:4000", metrics_url="http://vllm:8080/metrics"
    )
    assert (det.active, det.has_prometheus) == (True, True)


@pytest.mark.asyncio
async def test_measure_spec_single_prometheus_timings_reset_and_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Fixed code prompt forwards depth even with 0-token stub
    monkeypatch.setattr(
        speculative,
        "_stream_one",
        AsyncMock(
            return_value=ThroughputSample(pp_tokens=42, tg_tokens=4, total_ms=100, ttft_ms=10)
        ),
    )
    depth_sample = await speculative.measure_spec_single(
        None, "http://localhost:8000/v1", "m", pp=8192, tg=4, depth=4096, prompt_type="code"
    )  # type: ignore[arg-type]
    assert (depth_sample.depth, depth_sample.pp_tokens) == (4096, 42)

    # 2. Prometheus delta
    counters = iter(
        [
            SpecDecodeCounters(accepted_tokens=10, draft_tokens=20, num_drafts=5),
            SpecDecodeCounters(accepted_tokens=24, draft_tokens=40, num_drafts=9),
        ]
    )
    monkeypatch.setattr(
        speculative, "scrape_spec_metrics", AsyncMock(side_effect=lambda *a, **k: next(counters))
    )
    monkeypatch.setattr(speculative, "_stream_one", AsyncMock(return_value=_cov_sample()))
    prom = await speculative.measure_spec_single(
        MagicAsyncClient(),
        "url",
        "model",
        prompt_type="code",
        spec_info=SpecDecodeInfo(has_prometheus=True, method="mtp"),
    )
    assert (prom.acceptance_source, prom.acceptance_rate, prom.acceptance_length) == (
        "prometheus",
        0.7,
        4.5,
    )

    # 3. llama.cpp timings fallback & prompt construction
    seen_msgs: list[list[dict[str, object]]] = []

    async def stream_timings(client, base_url, model, messages, *a, **k):
        seen_msgs.append(messages)
        return _cov_sample(draft_n=10, draft_n_accepted=6)

    monkeypatch.setattr(speculative, "_stream_one", stream_timings)
    monkeypatch.setattr(speculative, "scrape_spec_metrics", AsyncMock(return_value=None))
    fb = await speculative.measure_spec_single(
        MagicAsyncClient(),
        "url",
        "model",
        depth=512,
        prompt_type="structured",
        tok_cfg=TokenizerConfig(chars_per_token=2.0),
        spec_info=SpecDecodeInfo(),
    )
    assert (fb.acceptance_source, fb.acceptance_rate) == ("timings", 0.6)
    assert len(str(seen_msgs[0][0]["content"])) >= 512

    # 4. Prometheus counter reset drops invalid deltas cleanly
    scrapes = [
        "vllm:spec_decode_num_draft_tokens_total 100\nvllm:spec_decode_num_accepted_tokens_total 80\nvllm:spec_decode_num_drafts_total 25\n",
        "vllm:spec_decode_num_draft_tokens_total 10\nvllm:spec_decode_num_accepted_tokens_total 8\nvllm:spec_decode_num_drafts_total 2\n",
    ]

    def reset_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/metrics"):
            return httpx.Response(200, text=scrapes.pop(0))
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"count": 16})
        sse = 'data: {"choices": [{"delta": {"content": "hello"}}], "usage": {"prompt_tokens": 16, "completion_tokens": 4}}\n\ndata: [DONE]\n\n'
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )

    monkeypatch.undo()
    async with HTTPMeasurementClient(
        base_url="http://localhost:8000", timeout=5.0, transport=httpx.MockTransport(reset_handler)
    ) as client:
        rst = await speculative.measure_spec_single(
            client,
            "http://localhost:8000",
            "m",
            pp=32,
            tg=4,
            tok_cfg=TokenizerConfig(has_tokenize_endpoint=True, supports_return_token_ids=False),
            spec_info=SpecDecodeInfo(method="eagle", has_prometheus=True),
        )
        assert (
            rst.error is None
            and rst.draft_tokens_delta is None
            and rst.accepted_tokens_delta is None
        )


def test_pool_spec_samples_edge_cases() -> None:
    empty = pool_spec_samples([])
    assert (empty.error, empty.runs) == ("no samples", 0)

    s1 = SpecDecodeSample(
        pp_tokens=100, tg_tokens=20, ttft_ms=50.0, total_ms=250.0, pp_tps=2000.0, tg_tps=100.0
    )
    s2 = SpecDecodeSample(
        pp_tokens=100,
        tg_tokens=20,
        ttft_ms=50.0,
        total_ms=250.0,
        pp_tps=2000.0,
        tg_tps=100.0,
        draft_tokens_delta=30,
        accepted_tokens_delta=24,
        acceptance_rate=0.8,
        acceptance_source="prometheus",
        num_spec_tokens=4,
    )
    pooled = pool_spec_samples([s1, s2])
    assert (pooled.acceptance_rate, pooled.acceptance_source, pooled.num_spec_tokens) == (
        pytest.approx(0.8),
        "prometheus",
        4,
    )

    failed = pool_spec_samples(
        [
            SpecDecodeSample(depth=0, prompt_type="filler", error="b1"),
            SpecDecodeSample(depth=0, prompt_type="filler", error="b2"),
        ]
    )
    assert (failed.runs, failed.failed_runs) == (2, 2)


@pytest.mark.asyncio
async def test_run_spec_bench_callback_and_crosstalk_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _ClientCM:
        async def __aenter__(self):
            return MagicAsyncClient()

        async def __aexit__(self, *args: object):
            return None

    monkeypatch.setattr(
        speculative,
        "calibrate",
        AsyncMock(return_value=TokenizerConfig(has_tokenize_endpoint=False)),
    )
    monkeypatch.setattr(
        speculative,
        "detect_spec_decoding",
        AsyncMock(return_value=SpecDecodeInfo(active=True, has_prometheus=True)),
    )

    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        speculative,
        "measure_spec_single",
        AsyncMock(
            side_effect=lambda *a, depth=0, prompt_type="filler", **k: SpecDecodeSample(
                depth=depth, prompt_type=prompt_type
            )
        ),
    )
    samples = await speculative.run_spec_bench(
        "url",
        "model",
        client_factory=lambda **kw: _ClientCM(),
        depths=[0, 1024],
        prompt_types=["filler", "code"],
        on_sample=AsyncMock(side_effect=lambda s, i, t: seen.append((i, t))),
    )
    assert len(samples) == 4 and seen == [(0, 4), (1, 4), (2, 4), (3, 4)]

    calls = 0

    async def err_then_ok(*a, **k):
        nonlocal calls
        calls += 1
        return (
            SpecDecodeSample(depth=0, prompt_type="filler", error="boom")
            if calls == 1
            else SpecDecodeSample(
                depth=4096,
                prompt_type="filler",
                pp_tps=100.0,
                tg_tps=50.0,
                acceptance_rate=0.75,
                acceptance_source="prometheus",
            )
        )

    monkeypatch.setattr(speculative, "measure_spec_single", err_then_ok)
    with caplog.at_level(logging.WARNING, logger="tool_eval_bench.runner.speculative"):
        out = await speculative.run_spec_bench(
            "http://localhost:8000/v1",
            "m",
            client_factory=lambda **kw: _ClientCM(),
            depths=[0, 4096],
            prompt_types=["filler"],
            runs=1,
        )
    assert len(out) == 2 and any("server-wide aggregates" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_run_spec_bench_reuses_exact_prompts_across_depths_prompts_and_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    tokenize_posts = 0
    seen_completion_prompts: list[tuple[int, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tokenize_posts
        if request.url.path.endswith("/tokenize"):
            tokenize_posts += 1
            body = json.loads(request.content)
            text = body.get("content") or body.get("prompt") or ""
            return httpx.Response(200, json={"count": max(1, len(text) // 4)})
        if request.url.path.endswith("/metrics"):
            return httpx.Response(404)
        body = json.loads(request.content)
        msgs = body["messages"]
        seen_completion_prompts.append((len(msgs), msgs[0]["content"], msgs[-1]["content"]))
        sse = (
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":64,"completion_tokens":4}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    monkeypatch.setattr(
        speculative,
        "detect_spec_decoding",
        AsyncMock(return_value=SpecDecodeInfo(active=False, has_prometheus=False)),
    )
    samples = await speculative.run_spec_bench(
        "http://localhost:8000/v1",
        "m",
        pp=32,
        tg=4,
        depths=[0, 64, 128],
        prompt_types=["filler", "code", "structured"],
        runs=3,
        client_factory=lambda **kw: HTTPMeasurementClient(
            transport=httpx.MockTransport(handler), **kw
        ),
    )
    assert len(samples) == 9
    assert all(s.error is None for s in samples)
    # 1 calibration POST + at most 12 binary-search POSTs for each of 3 unique target sizes
    # (pp=32, depth=64, depth=128) = <= 37 POSTs total (uncached across 27 runs would be > 100).
    assert tokenize_posts <= 37
    # All 3 runs of (depth=64, filler) receive identical system and user prompts.
    assert len(seen_completion_prompts) == 27
