"""Tests for the multi-stage latency, telemetry, and KV-cache probe runner."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from functools import partial
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
from tool_eval_bench.runner import latency_probe, throughput
from tool_eval_bench.runner.latency_probe import (
    ApiTelemetryCheck,
    CacheRestoreResult,
    IdleBaseline,
    LatencyModelFit,
    LatencyProbeReport,
    ProbeMode,
    fit_latency_model_wls,
    run_latency_probe,
)


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


class _ClockedStream(httpx.AsyncByteStream):
    def __init__(self, frames: list[tuple[float, bytes]], clock: list[float]) -> None:
        self._frames = frames
        self._clock = clock

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delta_s, payload in self._frames:
            self._clock[0] += delta_s
            yield payload


def _make_probe_transport(
    clock: list[float],
    *,
    block_size: int = 16,
    report_cached: bool = True,
    report_reasoning: bool = True,
    report_timings: bool = True,
    buffered_stage1: bool = False,
    fixed_s: float = 0.02,
    a_cached: float = 1e-5,
    b_fresh: float = 5e-4,
    c_inter: float = 1e-7,
    fail_all: bool = False,
    fail_indices: frozenset[int] = frozenset(),
) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    seen_payloads: list[dict[str, Any]] = []
    primed_prefixes: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_payloads.append(body)
        if fail_all or len(seen_payloads) in fail_indices:
            return httpx.Response(503, json={"error": "server unavailable"})

        messages = body["messages"]
        full_text = " ".join(m.get("content", "") for m in messages)
        approx_tokens = max(8, len(full_text) // 4)

        sys_text = messages[0]["content"] if messages[0]["role"] == "system" else ""
        cached_tok = 0
        if sys_text:
            matched_chars = 0
            for prev in primed_prefixes:
                if prev.startswith(sys_text) or sys_text.startswith(prev):
                    matched_chars = max(matched_chars, min(len(prev), len(sys_text)))
            if matched_chars > 0:
                raw_cached = matched_chars // 4
                cached_tok = (raw_cached // block_size) * block_size
            primed_prefixes.append(sys_text)
        fresh_tok = max(1, approx_tokens - cached_tok)

        ttft_s = (
            fixed_s + a_cached * cached_tok + b_fresh * fresh_tok + c_inter * fresh_tok * cached_tok
        )
        usage: dict[str, Any] = {
            "prompt_tokens": approx_tokens,
            "completion_tokens": 20 if len(seen_payloads) == 1 else 2,
        }
        if report_cached:
            usage["prompt_tokens_details"] = {"cached_tokens": cached_tok}
        if report_reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": 4}

        extra_chunk: dict[str, Any] = {"choices": [], "usage": usage}
        if report_timings:
            extra_chunk["timings"] = {"prompt_ms": ttft_s * 1000, "predicted_ms": 20.0}

        if len(seen_payloads) == 1 and buffered_stage1:
            frames = [
                (
                    ttft_s + 0.02,
                    (
                        _sse({"choices": [{"delta": {"content": "word " * 20}}]})
                        + _sse(extra_chunk)
                        + "data: [DONE]\n\n"
                    ).encode(),
                )
            ]
        elif len(seen_payloads) == 1:
            frames = [
                (ttft_s, _sse({"choices": [{"delta": {"content": f"t{i} "}}]}).encode())
                if i == 0
                else (0.005, _sse({"choices": [{"delta": {"content": f"t{i} "}}]}).encode())
                for i in range(20)
            ]
            frames.append((0.001, (_sse(extra_chunk) + "data: [DONE]\n\n").encode()))
        else:
            frames = [
                (ttft_s, _sse({"choices": [{"delta": {"content": "OK"}}]}).encode()),
                (
                    0.005,
                    (
                        _sse({"choices": [{"delta": {"content": "."}}]})
                        + _sse(extra_chunk)
                        + "data: [DONE]\n\n"
                    ).encode(),
                ),
            ]

        return httpx.Response(
            200,
            stream=_ClockedStream(frames, clock),
            headers={"content-type": "text/event-stream"},
        )

    return httpx.MockTransport(handler), seen_payloads


@pytest.mark.parametrize("block_size", [16, 64, 128])
@pytest.mark.asyncio
async def test_run_latency_probe_full_and_kv_block_inference(
    block_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [10.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])
    transport, seen = _make_probe_transport(clock, block_size=block_size)

    report = await run_latency_probe(
        "http://user:s3cr3t@gpu.internal:8000/v1",
        "test-model",
        api_key="sk-secret",
        client_factory=partial(HTTPMeasurementClient, transport=transport),
        quick=False,
        full=True,
        headers={"X-Custom": "1"},
    )

    assert report.passed is True
    assert "s3cr3t" not in report.base_url and "gpu.internal" not in report.base_url
    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}

    assert report.telemetry.usage_present is True
    assert report.telemetry.cached_tokens_reported is True
    assert report.telemetry.reasoning_tokens_reported is True
    assert report.telemetry.timings_present is True
    assert report.telemetry.stream_buffered is False

    assert report.idle_baseline.requests == 8
    assert report.idle_baseline.successful_requests == 8
    assert report.idle_baseline.median_ttft_ms > 0.0
    assert report.idle_baseline.p90_ttft_ms >= report.idle_baseline.median_ttft_ms

    assert report.cache_restore.prompt_tokens >= 1536
    assert report.cache_restore.cold_ttft_ms > report.cache_restore.cached_ttft_ms
    assert (
        report.cache_restore.speedup_ratio is not None and report.cache_restore.speedup_ratio > 2.0
    )
    assert (
        report.cache_restore.cache_hit_rate is not None
        and report.cache_restore.cache_hit_rate > 0.9
    )
    assert report.cache_restore.kv_block_size == block_size

    assert report.latency_model is not None
    assert report.latency_model.fixed_s == pytest.approx(0.02, abs=0.005)
    assert "fixed" in report.latency_model.active_terms
    assert "fresh" in report.latency_model.active_terms

    dumped = json.dumps(report.to_dict())
    assert "s3cr3t" not in dumped and "gpu.internal" not in dumped


@pytest.mark.asyncio
async def test_run_latency_probe_quick_buffered_uncached_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])

    # Quick mode + buffered stage 1 + no cached_tokens/reasoning/timings reported
    t_quick, seen_quick = _make_probe_transport(
        clock,
        report_cached=False,
        report_reasoning=False,
        report_timings=False,
        buffered_stage1=True,
    )
    rep_q = await run_latency_probe(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(HTTPMeasurementClient, transport=t_quick),
        quick=True,
        full=False,
    )
    # 1 telemetry + 4 idle + 1 cold + 3 hits = 9 requests total (no block probes or stage 4)
    assert len(seen_quick) == 9
    assert rep_q.passed is True
    assert rep_q.telemetry.stream_buffered is True
    assert rep_q.telemetry.bursty_chunks is True
    assert rep_q.telemetry.cached_tokens_reported is False
    assert rep_q.idle_baseline.requests == 4
    assert rep_q.cache_restore.cache_hit_rate is None
    assert rep_q.cache_restore.kv_block_size is None
    assert rep_q.latency_model is None
    assert any("Stream buffering" in w for w in rep_q.warnings)

    # All-failing endpoint marks passed=False and redacts URLs
    t_fail, _ = _make_probe_transport(clock, fail_all=True)
    rep_f = await run_latency_probe(
        "http://user:pw@secret.internal:8000/v1",
        "m",
        client_factory=partial(HTTPMeasurementClient, transport=t_fail),
        quick=True,
    )
    assert rep_f.passed is False
    assert rep_f.telemetry.error is not None and "secret.internal" not in rep_f.telemetry.error
    assert rep_f.idle_baseline.successful_requests == 0
    assert rep_f.cache_restore.error is not None
    assert not any("usage" in w.lower() for w in rep_f.warnings)

    # No-usage warning branch
    def no_usage_handler(_req: httpx.Request) -> httpx.Response:
        frames = [
            (0.01, _sse({"choices": [{"delta": {"content": "ok"}}]}).encode()),
            (0.01, b"data: [DONE]\n\n"),
        ]
        return httpx.Response(
            200,
            stream=_ClockedStream(frames, clock),
            headers={"content-type": "text/event-stream"},
        )

    rep_nu = await run_latency_probe(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(
            HTTPMeasurementClient, transport=httpx.MockTransport(no_usage_handler)
        ),
        quick=True,
    )
    assert rep_nu.telemetry.usage_present is False
    assert any("usage" in w.lower() for w in rep_nu.warnings)


def test_fit_latency_model_wls_backward_elimination_and_serialization() -> None:
    # Exact 4-term recovery
    pts_4 = [
        (c, f, 0.02 + 2e-5 * c + 5e-4 * f + 2e-7 * f * c)
        for c in (0, 400, 800, 1600)
        for f in (20, 200, 600)
    ]
    fit4 = fit_latency_model_wls(pts_4)
    assert fit4 is not None
    assert fit4.active_terms == ("fixed", "cached", "fresh", "fresh_x_cached")
    assert fit4.fixed_s == pytest.approx(0.02, abs=1e-9)
    assert fit4.cached_s_per_token == pytest.approx(2e-5, rel=1e-6)
    assert fit4.fresh_s_per_token == pytest.approx(5e-4, rel=1e-6)
    assert fit4.interaction_s_per_token2 == pytest.approx(2e-7, rel=1e-6)

    # Negative / weak terms eliminated while retaining fixed
    pts_drop_neg = [
        (c, f, 0.03 - 1e-5 * c + 4e-4 * f) for c in (0, 400, 800, 1600) for f in (20, 200, 600)
    ]
    fit_pos = fit_latency_model_wls(pts_drop_neg)
    assert fit_pos is not None
    assert fit_pos.active_terms == ("fixed", "fresh")
    assert fit_pos.cached_s_per_token == 0.0
    assert fit_pos.interaction_s_per_token2 == 0.0
    assert fit_pos.fresh_s_per_token > 0.0

    # Weak (< 2*SE) noisy term eliminated while retaining fixed + fresh
    pts_noisy = [
        (0, 20, 0.030),
        (0, 500, 0.230),
        (0, 1000, 0.430),
        (500, 20, 0.045),
        (500, 500, 0.215),
        (1000, 20, 0.025),
        (1000, 500, 0.245),
    ]
    fit_weak = fit_latency_model_wls(pts_noisy)
    assert fit_weak is not None
    assert "fixed" in fit_weak.active_terms and "fresh" in fit_weak.active_terms
    assert "fresh_x_cached" not in fit_weak.active_terms

    # Collinear cached=0 data drops cached & interaction cleanly
    fit_uncached = fit_latency_model_wls([(0, f, 0.025 + 3e-4 * f) for f in (10, 100, 400, 800)])
    assert fit_uncached is not None
    assert fit_uncached.active_terms == ("fixed", "fresh")
    assert fit_uncached.fixed_s == pytest.approx(0.025, abs=1e-9)

    assert fit_latency_model_wls([]) is None
    assert fit_latency_model_wls([(0, 10, float("nan"))]) is None

    # Dataclass serialization smoke check
    rep = LatencyProbeReport(
        model="m",
        base_url="http://user:pass@host:8000/v1",
        quick=False,
        full=True,
        telemetry=ApiTelemetryCheck(usage_present=True),
        idle_baseline=IdleBaseline(requests=4, successful_requests=4, median_ttft_ms=10.0),
        cache_restore=CacheRestoreResult(
            prompt_tokens=1600, cold_ttft_ms=100.0, cached_ttft_ms=10.0
        ),
        latency_model=LatencyModelFit(fixed_s=0.02),
        warnings=("warn",),
    )
    serialized = rep.to_dict()
    assert serialized["base_url"] == "http://***:8000/v1"
    assert serialized["latency_model"]["fixed_s"] == 0.02
    assert latency_probe._invert_matrix([[1.0, 2.0], [2.0, 4.0]]) is None  # noqa: SLF001


@pytest.mark.parametrize(
    ("quick", "full", "expected"),
    [
        (False, False, ProbeMode.STANDARD),
        (True, False, ProbeMode.QUICK),
        (False, True, ProbeMode.FULL),
    ],
)
def test_probe_mode_from_flags(quick: bool, full: bool, expected: ProbeMode) -> None:
    assert ProbeMode.from_flags(quick=quick, full=full) is expected


@pytest.mark.asyncio
async def test_run_latency_probe_rejects_quick_and_full_together() -> None:
    with pytest.raises(ValueError, match="quick and full cannot both be True"):
        await run_latency_probe(
            "http://localhost:8000/v1",
            "m",
            client_factory=HTTPMeasurementClient,
            quick=True,
            full=True,
        )


@pytest.mark.asyncio
async def test_run_latency_probe_standard_skips_stage4_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [50.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])
    stage4_calls = 0
    orig_sample = latency_probe._sample_stage4_point  # noqa: SLF001

    def spy_sample(*args: Any, **kwargs: Any) -> tuple[int, int, float] | None:
        nonlocal stage4_calls
        stage4_calls += 1
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(latency_probe, "_sample_stage4_point", spy_sample)
    transport, seen = _make_probe_transport(clock)

    report = await run_latency_probe(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(HTTPMeasurementClient, transport=transport),
    )

    # 1 telemetry + 8 idle + 1 cold + 3 hits + 4 block probes = 17 requests (no Stage 4)
    assert len(seen) == 17
    assert stage4_calls == 0
    assert report.passed is True
    assert report.quick is False and report.full is False
    assert report.latency_model is None


@pytest.mark.parametrize(
    ("fail_indices", "expected_requests"),
    [
        (frozenset({10}), 10),
        (frozenset({11, 12, 13}), 13),
    ],
    ids=["cold_prime_error", "all_repeat_hits_error"],
)
@pytest.mark.asyncio
async def test_run_latency_probe_full_gates_stage4_on_stage3_failure(
    fail_indices: frozenset[int],
    expected_requests: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [25.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])
    transport, seen = _make_probe_transport(clock, fail_indices=fail_indices)

    report = await run_latency_probe(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(HTTPMeasurementClient, transport=transport),
        full=True,
    )

    assert len(seen) == expected_requests
    assert report.cache_restore.error is not None
    assert report.latency_model is None
    assert report.passed is False


@pytest.mark.asyncio
async def test_run_latency_probe_full_fails_when_latency_model_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [10.0]
    monkeypatch.setattr(throughput.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(latency_probe, "fit_latency_model_wls", lambda _pts: None)
    transport, _ = _make_probe_transport(clock)

    report = await run_latency_probe(
        "http://localhost:8000/v1",
        "m",
        client_factory=partial(HTTPMeasurementClient, transport=transport),
        full=True,
    )

    assert report.telemetry.error is None
    assert report.idle_baseline.successful_requests == 8
    assert report.cache_restore.error is None
    assert report.latency_model is None
    assert report.passed is False
