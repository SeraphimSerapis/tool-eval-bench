"""Splash (incoai/splash) backend detection, metadata, and speculative metrics."""

from __future__ import annotations

import json
import logging
from io import StringIO
from typing import Any

import httpx
import pytest
from rich.console import Console

from tests.conftest import MeasurementTestClient
from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli import spec_bench as cli_spec_bench
from tool_eval_bench.cli.server import detect_backend_from_response
from tool_eval_bench.domain.engines import SPLASH, engine_profile
from tool_eval_bench.runner import speculative, throughput
from tool_eval_bench.runner.context_pressure import reported_context_window
from tool_eval_bench.runner.spec_detection import (
    SpecDecodeInfo,
    detect_spec_decoding,
    parse_prometheus_spec_metrics,
    scrape_spec_metrics,
)
from tool_eval_bench.runner.spec_live import _parse_snapshot, compute_delta
from tool_eval_bench.runner.speculative import (
    PerRequestSpecMetrics,
    SpecDecodeSample,
    parse_splash_spec_metrics,
)
from tool_eval_bench.runner.throughput import ThroughputSample, TokenizerConfig, _stream_one
from tool_eval_bench.storage.reports.spec_decode import spec_decode_report
from tool_eval_bench.utils import metadata

MODEL = "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M"
SPLASH_MODELS: dict[str, Any] = {
    "object": "list",
    "data": [
        {
            "id": MODEL,
            "object": "model",
            "created": 0,
            "owned_by": "splash",
            "max_model_len": 1010000,
            "context_length": 1010000,
            "vision": False,
            "input_modalities": ["text"],
            "limits": {
                "request_bytes": 134217728,
                "images": 64,
                "image_bytes": 33554432,
                "image_aspect": 200,
                "pdf_bytes": 67108864,
                "pdf_pages": 64,
            },
            "reasoning": {
                "thinks": True,
                "efforts": ["minimal", "low", "medium", "high", "xhigh"],
                "default": "high",
            },
        }
    ],
    "models": [{"name": MODEL, "description": "Splash resident model", "release_date": ""}],
}
SPLASH_STATUS: dict[str, Any] = {
    "schema_version": 8,
    "ready": True,
    "maximum_context_tokens": 1010000,
    "capabilities": {"max_context_tokens": 1010000},
    "frontend": {"preparation_capacity": 4, "active": 0, "waiting": 0},
}
_SCHED_IDLE = "splash_scheduler_queued 0\nsplash_scheduler_waiting_resources 0\nsplash_scheduler_waiting_prefix 0\nsplash_scheduler_prefilling 0\nsplash_scheduler_decoding 0\nsplash_scheduler_waiting_mask 0\n"
SPLASH_METRICS_T1 = (
    '# HELP splash_info Splash runtime metrics.\n# TYPE splash_info gauge\nsplash_info{runtime="native"} 1\nsplash_ready 1\nsplash_requests_submitted_total 842\n'
    + _SCHED_IDLE
    + 'splash_prefill_input_tokens_total 203880\nsplash_decode_output_tokens_total 357474\nsplash_decode_tokens_per_second 110.0006969\nsplash_drafted_tokens_total 583695\nsplash_accepted_draft_tokens_total 269850\nsplash_draft_acceptance_ratio 0.4622561755\n# TYPE splash_http_ttft_seconds histogram\nsplash_http_ttft_seconds_bucket{le="0.1"} 272\nsplash_http_ttft_seconds_count 833\nsplash_http_ttft_seconds_sum 213.12744368694257\n'
)
SPLASH_METRICS_T2 = (
    SPLASH_METRICS_T1.replace("submitted_total 842", "submitted_total 843")
    .replace("input_tokens_total 203880", "input_tokens_total 203913")
    .replace("output_tokens_total 357474", "output_tokens_total 357594")
    .replace("drafted_tokens_total 583695", "drafted_tokens_total 583927")
    .replace("accepted_draft_tokens_total 269850", "accepted_draft_tokens_total 269948")
)
SPLASH_METRICS_BUSY = SPLASH_METRICS_T2.replace(
    _SCHED_IDLE,
    "splash_scheduler_queued 1\nsplash_scheduler_waiting_resources 1\nsplash_scheduler_waiting_prefix 1\nsplash_scheduler_prefilling 1\nsplash_scheduler_decoding 2\nsplash_scheduler_waiting_mask 1\n",
)
SPLASH_METRICS_IDLE_ZERO = 'splash_info{runtime="native"} 1\nsplash_drafted_tokens_total 0\nsplash_accepted_draft_tokens_total 0\nsplash_draft_acceptance_ratio 0\n'
SPLASH_LOAD_ONLY = 'splash_info{runtime="native"} 1\nsplash_ready 1\n' + _SCHED_IDLE
SPLASH_SPECULATION = {"drafted_tokens": 135, "accepted_draft_tokens": 58, "cycles": 16}
SPLASH_TIMINGS_CHUNK = {
    "id": "chatcmpl-48e9bb3a566dffb85d1a8e217d610386",
    "object": "chat.completion.chunk",
    "created": 1795603504,
    "model": MODEL,
    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
    "timings": {
        "prompt_n": 110,
        "prompt_ms": 51.268,
        "prompt_per_second": 273.07482250136536,
        "predicted_n": 75,
        "predicted_ms": 469.389,
        "predicted_per_second": 157.65175579316943,
        "cache_n": 96,
        "draft_n": 135,
        "draft_n_accepted": 58,
    },
}
SPLASH_USAGE_CHUNK = {
    "id": "chatcmpl-48e9bb3a566dffb85d1a8e217d610386",
    "object": "chat.completion.chunk",
    "created": 1795603504,
    "model": MODEL,
    "choices": [],
    "usage": {
        "prompt_tokens": 110,
        "completion_tokens": 75,
        "total_tokens": 185,
        "prompt_tokens_details": {
            "cached_tokens": 96,
            "prefix_tokens": 96,
            "state_source": "memory",
            "lost_state": False,
        },
        "completion_tokens_details": {"reasoning_tokens": 40},
    },
    "metrics": {
        "prefill": {"tokens": 14},
        "decode": {"tokens": 74},
        "request_latency": {
            "start_to_first_token_ms": 51.268,
            "first_token_to_done_ms": 469.389,
            "wall_ms": 521.633,
            "ttft_ms": 52.24400000000003,
            "queue_to_start_ms": 0.9760000000000275,
            "stream_tokens_per_second": 157.65175579316943,
        },
        "cache": {"status": "hit", "matched_tokens": 96, "deduplicated_tokens": 0, "lane": 0},
        "speculation": SPLASH_SPECULATION,
    },
}
_CONTENT = {"choices": [{"index": 0, "delta": {"content": "Berlin"}, "finish_reason": None}]}


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _install_transport(monkeypatch: pytest.MonkeyPatch, respond) -> None:
    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kw: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(respond), **kw),
    )


class _MetricsClient:
    def __init__(self, text: str | None) -> None:
        self._text = text

    async def metrics(self, *, metrics_url: str | None = None) -> httpx.Response:
        return httpx.Response(404) if self._text is None else httpx.Response(200, text=self._text)


def _returns(value: object):
    async def inner(*args: object, **kwargs: object) -> object:
        return value

    return inner


def _patch_stream(monkeypatch: pytest.MonkeyPatch, sample: ThroughputSample) -> None:
    monkeypatch.setattr(speculative, "_stream_one", _returns(sample))


def _patch_scrape(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    async def scrape(*_a: object, **_kw: object) -> speculative.SpecDecodeCounters:
        calls.append(1)
        return speculative.SpecDecodeCounters(accepted_tokens=1000, draft_tokens=2000)

    monkeypatch.setattr(speculative, "scrape_spec_metrics", scrape)
    return calls


async def _stream(chunks: list[dict[str, Any]]) -> ThroughputSample:
    def handler(_r: httpx.Request) -> httpx.Response:
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200,
            content=body.encode(),
            headers={"content-type": "text/event-stream", "server": "Splash"},
        )

    async with MeasurementTestClient(transport=httpx.MockTransport(handler)) as client:
        return await _stream_one(
            client, "http://localhost:8000", MODEL, [{"role": "user", "content": "hi"}], 75, None
        )


@pytest.mark.asyncio
async def test_splash_identity_probing_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    _install_transport(
        monkeypatch,
        lambda r: (
            seen.append(r.url.path),
            httpx.Response(200, text=SPLASH_METRICS_T1)
            if r.url.path == "/metrics"
            else httpx.Response(404),
        )[1],
    )
    assert await metadata.probe_backend_hint("http://splash.test:8000") == (
        "splash",
        "Splash",
    ) and seen == ["/metrics"]

    seen.clear()
    _install_transport(
        monkeypatch,
        lambda r: (
            seen.append(r.url.path),
            httpx.Response(401)
            if r.headers.get("Authorization") != "Bearer k"
            else (
                httpx.Response(200, text=SPLASH_METRICS_T1)
                if r.url.path == "/metrics"
                else httpx.Response(404)
            ),
        )[1],
    )
    assert await metadata.probe_backend_hint("http://splash.test:8000/v1", "k") == (
        "splash",
        "Splash",
    ) and seen == ["/metrics"]

    _install_transport(
        monkeypatch,
        lambda r: (
            httpx.Response(200, json=SPLASH_MODELS)
            if r.url.path == "/v1/models"
            else httpx.Response(404)
        ),
    )
    assert await metadata.probe_backend_hint("http://splash.test:8000/v1") == ("splash", "Splash")

    assert metadata.backend_from_models(SPLASH_MODELS) == ("splash", "Splash")
    assert detect_backend_from_response(httpx.Response(200, json=SPLASH_MODELS), 8000) == (
        "splash",
        "Splash",
    )
    assert metadata.backend_from_response(
        httpx.Response(200, headers={"Server": "Splash"}, json={"data": [{"id": "m"}]})
    ) == ("splash", "Splash")

    for label in ("splash", "SPLASH", "Splash"):
        assert engine_profile(label) is SPLASH and isinstance(
            BenchmarkService(repo=None, reporter=None)._adapter_for(label), OpenAICompatibleAdapter
        )

    _install_transport(monkeypatch, lambda _req: httpx.Response(401))
    assert await metadata._probe_engine("http://proxy.test:8000/v1", None, "splash") == {
        "engine_name": "Splash"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", ["http://splash.test:8000", "http://splash.test:8000/v1"])
@pytest.mark.parametrize("backend", ["splash", "unknown"])
async def test_collect_run_context_reads_models_and_status(
    monkeypatch: pytest.MonkeyPatch, base_url: str, backend: str
) -> None:
    calls: list[tuple[str, str | None]] = []

    def respond(r: httpx.Request) -> httpx.Response:
        calls.append((r.url.path, r.headers.get("Authorization")))
        if r.url.path == "/v1/models":
            return httpx.Response(200, headers={"Server": "Splash"}, json=SPLASH_MODELS)
        if r.url.path == "/status":
            return httpx.Response(200, headers={"Server": "Splash"}, json=SPLASH_STATUS)
        if r.url.path == "/health":
            return httpx.Response(200, headers={"Server": "Splash"}, json={"status": "ok"})
        return httpx.Response(404, headers={"Server": "Splash"})

    _install_transport(monkeypatch, respond)
    ctx = await metadata.collect_run_context(
        model=MODEL, backend=backend, base_url=base_url, api_key="k"
    )
    assert (
        ctx.engine_name,
        ctx.engine_version,
        ctx.max_model_len,
        ctx.slot_count,
        ctx.server_model_id,
    ) == ("Splash", None, 1010000, 4, MODEL)
    assert reported_context_window(ctx) == 1010000
    paths = [p for p, _ in calls]
    assert (
        paths.count("/v1/models") == 1
        and paths.count("/status") == 1
        and ("/status", "Bearer k") in calls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [{**SPLASH_STATUS, "frontend": {"preparation_capacity": c}} for c in (0, -1, True, "4")]
    + [
        {**SPLASH_STATUS, "frontend": {}},
        {**SPLASH_STATUS, "frontend": [4]},
        {"schema_version": 8},
        [SPLASH_STATUS],
    ],
)
async def test_probe_splash_ignores_unusable_capacity(
    monkeypatch: pytest.MonkeyPatch, status: object
) -> None:
    _install_transport(
        monkeypatch,
        lambda r: (
            httpx.Response(200, json=SPLASH_MODELS)
            if r.url.path == "/v1/models"
            else (
                httpx.Response(200, json=status) if r.url.path == "/status" else httpx.Response(404)
            )
        ),
    )
    info = await metadata._probe_engine("http://splash.test:8000", None, "splash")
    assert (
        info["engine_name"] == "Splash"
        and info["max_model_len"] == 1010000
        and "slot_count" not in info
        and "engine_version" not in info
    )


@pytest.mark.asyncio
async def test_splash_prometheus_detection_and_speculation_parsing() -> None:
    counters = parse_prometheus_spec_metrics(SPLASH_METRICS_T2)
    assert (
        counters.draft_tokens,
        counters.accepted_tokens,
        counters.num_drafts,
        counters.has_num_drafts,
        counters.acceptance_length,
    ) == (583927.0, 269948.0, None, False, None)
    assert counters.acceptance_rate == pytest.approx(269948 / 583927)

    mixed = (
        "vllm:spec_decode_num_accepted_tokens_total 6\nvllm:spec_decode_num_draft_tokens_total 10\nvllm:spec_decode_num_drafts_total 4\n"
        + SPLASH_METRICS_T2
    )
    mc = parse_prometheus_spec_metrics(mixed)
    assert (mc.accepted_tokens, mc.draft_tokens, mc.num_drafts) == (6, 10, 4)
    assert (
        parse_prometheus_spec_metrics(
            'other_metric{name="splash_drafted_tokens_total 99"} 1\n'
        ).draft_tokens
        == 0.0
    )

    active = await scrape_spec_metrics(_MetricsClient(SPLASH_METRICS_T1), "http://s")  # type: ignore[arg-type]
    idle_s = await scrape_spec_metrics(_MetricsClient(SPLASH_METRICS_IDLE_ZERO), "http://s")  # type: ignore[arg-type]
    assert active is not None and (active.draft_tokens, active.accepted_tokens) == (
        583695.0,
        269850.0,
    )
    assert idle_s is not None and (idle_s.draft_tokens, idle_s.accepted_tokens) == (0.0, 0.0)
    assert await scrape_spec_metrics(_MetricsClient(SPLASH_LOAD_ONLY), "http://s") is None  # type: ignore[arg-type]

    idle = await detect_spec_decoding(_MetricsClient(SPLASH_METRICS_IDLE_ZERO), "http://s")  # type: ignore[arg-type]
    assert (
        idle.active,
        idle.has_prometheus,
        idle.has_per_request_timings,
        idle.method,
        idle.engine_name,
        idle.detail,
    ) == (False, True, True, "unknown", "Splash", SPLASH.spec_counter_detail)
    act = await detect_spec_decoding(_MetricsClient(SPLASH_METRICS_T1), "http://s")  # type: ignore[arg-type]
    assert act.active is True and act.engine_name == "Splash"
    lo = await detect_spec_decoding(_MetricsClient(SPLASH_LOAD_ONLY), "http://s")  # type: ignore[arg-type]
    assert (lo.active, lo.has_prometheus, lo.engine_name) == (False, False, None)

    flare_txt = "flare_verification_draft_tokens_total 1e309\n" + SPLASH_METRICS_T1
    assert parse_prometheus_spec_metrics(flare_txt).draft_tokens == 583695.0
    fi = await detect_spec_decoding(_MetricsClient(flare_txt), "http://s")  # type: ignore[arg-type]
    assert (
        fi.engine_name == "Splash"
        and fi.detail == SPLASH.spec_counter_detail
        and _parse_snapshot(flare_txt).spec_backend == "splash"
    )

    parsed = parse_splash_spec_metrics(SPLASH_SPECULATION)
    assert parsed is not None and (
        parsed.num_draft_tokens,
        parsed.num_accepted_draft_tokens,
        parsed.num_spec_steps,
    ) == (135, 58, 16)
    for bad in (
        None,
        [],
        {},
        {"drafted_tokens": 10},
        {"drafted_tokens": 10, "accepted_draft_tokens": 11, "cycles": 2},
        {"drafted_tokens": -1, "accepted_draft_tokens": 0, "cycles": 1},
        {"drafted_tokens": True, "accepted_draft_tokens": 0, "cycles": 1},
        {"drafted_tokens": "10", "accepted_draft_tokens": 5, "cycles": 2},
    ):
        assert parse_splash_spec_metrics(bad) is None
    for cycles in (None, 0, 11, -1, True, "2"):
        p_c = parse_splash_spec_metrics(
            {"drafted_tokens": 10, "accepted_draft_tokens": 4, "cycles": cycles}
        )
        assert p_c is not None and (
            p_c.num_draft_tokens,
            p_c.num_accepted_draft_tokens,
            p_c.num_spec_steps,
        ) == (10, 4, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other_ns",
    [
        'strata:live_state{state="generating"} 1\n',
        "llamacpp:prompt_tokens_total 212548\n",
        "tensorfold:requests_total 1\n",
    ],
    ids=["strata", "llamacpp", "tensorfold"],
)
async def test_a_load_only_namespace_does_not_claim_splash_counters(other_ns: str) -> None:
    text = other_ns + SPLASH_METRICS_T1
    info = await detect_spec_decoding(_MetricsClient(text), "http://s")  # type: ignore[arg-type]
    snap = _parse_snapshot(text)
    assert (info.engine_name, info.detail, info.has_per_request_timings, info.active) == (
        "Splash",
        SPLASH.spec_counter_detail,
        True,
        True,
    )
    assert snap.spec_backend == "splash" and info.method == snap.spec_method == "unknown"


@pytest.mark.asyncio
async def test_stream_and_measure_spec_single_splash_paths(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Any
) -> None:
    s1 = await _stream([_CONTENT, SPLASH_TIMINGS_CHUNK, SPLASH_USAGE_CHUNK])
    assert (
        s1.error is None
        and s1.splash_spec_metrics == SPLASH_SPECULATION
        and s1.spec_decode_metrics is None
        and (s1.draft_n, s1.draft_n_accepted, s1.server_header) == (135, 58, "Splash")
    )

    metrics = dict(SPLASH_USAGE_CHUNK["metrics"])
    metrics.pop("speculation")
    s2 = await _stream(
        [
            _CONTENT,
            {**SPLASH_TIMINGS_CHUNK, "timings": {"prompt_n": 110, "predicted_n": 75}},
            {**SPLASH_USAGE_CHUNK, "metrics": metrics},
        ]
    )
    assert s2.splash_spec_metrics is None and s2.timings_present is True and s2.draft_n is None

    _patch_stream(
        monkeypatch,
        ThroughputSample(
            tg_tokens=75,
            ttft_ms=52.2,
            total_ms=521.6,
            draft_n=135,
            draft_n_accepted=58,
            timings_present=True,
            splash_spec_metrics=SPLASH_SPECULATION,
        ),
    )
    calls1 = _patch_scrape(monkeypatch)
    sp1 = await speculative.measure_spec_single(
        None,
        "url",
        MODEL,
        prompt_type="code",
        spec_info=SpecDecodeInfo(has_prometheus=True, has_per_request_timings=True),
    )  # type: ignore[arg-type]
    assert sp1.acceptance_source == "response" and (
        sp1.draft_tokens_delta,
        sp1.accepted_tokens_delta,
        sp1.num_drafts_delta,
    ) == (135, 58, 16)
    assert (
        sp1.acceptance_rate == pytest.approx(58 / 135)
        and sp1.acceptance_length == pytest.approx(1 + 58 / 16)
        and sp1.draft_window == pytest.approx(135 / 16)
    )
    assert (
        sp1.steps_cover_first_token is True
        and sp1.verify_steps_per_s is None
        and sp1.to_result()["verify_steps_per_s"] is None
        and len(calls1) == 1
    )

    _patch_stream(monkeypatch, ThroughputSample(tg_tokens=75, timings_present=True))
    calls2 = _patch_scrape(monkeypatch)
    sp0 = await speculative.measure_spec_single(
        None,
        "url",
        MODEL,
        prompt_type="code",
        spec_info=SpecDecodeInfo(
            has_prometheus=True, has_per_request_timings=True, has_per_request_metrics=True
        ),
    )  # type: ignore[arg-type]
    assert (
        sp0.acceptance_source,
        sp0.draft_tokens_delta,
        sp0.accepted_tokens_delta,
        sp0.acceptance_rate,
        calls2,
    ) == ("timings", 0, 0, None, [])

    def splash_run(drafted: int, accepted: int, cycles: int) -> SpecDecodeSample:
        sm = SpecDecodeSample(tg_tokens=75, ttft_ms=50.0, total_ms=500.0)
        p = parse_splash_spec_metrics(
            {"drafted_tokens": drafted, "accepted_draft_tokens": accepted, "cycles": cycles}
        )
        assert p is not None
        sm.apply_per_request_metrics(p)
        return sm

    pooled = speculative.pool_spec_samples([splash_run(135, 58, 16), splash_run(132, 59, 15)])
    assert (
        pooled.runs == 2
        and pooled.acceptance_length == pytest.approx(1 + (58 + 59) / (16 + 15))
        and pooled.steps_cover_first_token is True
        and pooled.verify_steps_per_s is None
    )
    zero = SpecDecodeSample(tg_tokens=75, ttft_ms=50.0, total_ms=500.0)
    zero.apply_per_request_metrics(PerRequestSpecMetrics(0, 0, None))
    assert zero.steps_cover_first_token is False
    mixed = speculative.pool_spec_samples([splash_run(135, 58, 16), zero])
    assert (
        mixed.steps_cover_first_token is True
        and mixed.num_drafts_delta is not None
        and mixed.verify_steps_per_s is None
    )
    vllm = SpecDecodeSample(tg_tokens=75, ttft_ms=50.0, total_ms=500.0)
    vllm.apply_per_request_metrics(PerRequestSpecMetrics(135, 58, 16))
    assert vllm.verify_steps_per_s == pytest.approx(16 / 0.45)

    def rep_with(m: PerRequestSpecMetrics) -> str:
        sm = SpecDecodeSample(prompt_type="code", tg_tokens=64, ttft_ms=50.0, total_ms=500.0)
        sm.apply_per_request_metrics(m)
        return "\n".join(spec_decode_report(MODEL, [sm], label=None, temperature=0.0).body)

    sp_m = parse_splash_spec_metrics(SPLASH_SPECULATION)
    assert sp_m is not None
    caveat = "as Splash's cycles do, shows no Steps/s"
    assert caveat in rep_with(sp_m) and caveat not in rep_with(PerRequestSpecMetrics(135, 58, 16))

    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(speculative, "calibrate", _returns(TokenizerConfig()))
    monkeypatch.setattr(
        speculative,
        "detect_spec_decoding",
        _returns(
            SpecDecodeInfo(
                active=True, has_prometheus=True, has_per_request_timings=True, engine_name="Splash"
            )
        ),
    )
    monkeypatch.setattr(speculative, "measure_spec_single", _returns(SpecDecodeSample()))
    with caplog.at_level(logging.INFO, logger="tool_eval_bench.runner.speculative"):
        await speculative.run_spec_bench(
            "url", MODEL, client_factory=lambda **kw: Client(), prompt_types=["code"]
        )
    assert "Splash backend detected" in caplog.text and "llama.cpp" not in caplog.text


def test_cli_spec_bench_prints_no_speedup_ceiling_for_splash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    sp_m = parse_splash_spec_metrics(SPLASH_SPECULATION)
    assert sp_m is not None
    monkeypatch.setattr(
        "tool_eval_bench.storage.db._default_db_path", lambda: str(tmp_path / "b.sqlite")
    )

    def run_cli_with(m: PerRequestSpecMetrics) -> str:
        async def fake_run(*_a: object, on_sample=None, **_kw: object):
            sm = SpecDecodeSample(prompt_type="code", tg_tokens=64, ttft_ms=50.0, total_ms=500.0)
            sm.apply_per_request_metrics(m)
            if on_sample is not None:
                await on_sample(sm, 0, 1)
            return [sm]

        monkeypatch.setattr("tool_eval_bench.runner.speculative.run_spec_bench", fake_run)
        buf = StringIO()
        cli_spec_bench.run_spec_bench(
            Console(file=buf, width=200, no_color=True),
            MODEL,
            MODEL,
            "http://localhost:8001",
            None,
            pp=128,
            tg=64,
            depths=[0],
            prompt_types=["code"],
            output_dir=str(tmp_path / "runs"),
        )
        return buf.getvalue()

    assert "Speedup ceiling" not in run_cli_with(sp_m)
    assert "Speedup ceiling" in run_cli_with(PerRequestSpecMetrics(135, 58, 16))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hdr,timings,zero",
    [
        ("Splash", True, True),
        ("llama.cpp", True, True),
        ("Splash", False, False),
        ("strata", True, False),
        ("uvicorn", True, False),
        (None, True, False),
    ],
)
async def test_zero_drafts_need_the_response_to_name_its_engine(
    monkeypatch: pytest.MonkeyPatch, hdr: str | None, timings: bool, zero: bool
) -> None:
    _patch_stream(
        monkeypatch, ThroughputSample(tg_tokens=75, timings_present=timings, server_header=hdr)
    )
    calls = _patch_scrape(monkeypatch)
    sm = await speculative.measure_spec_single(
        None, "url", MODEL, prompt_type="code", spec_info=SpecDecodeInfo()
    )  # type: ignore[arg-type]
    assert calls == []
    assert (sm.acceptance_source, sm.draft_tokens_delta, sm.accepted_tokens_delta) == (
        ("timings", 0, 0) if zero else (None, None, None)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("info", "expected", "absent"),
    [
        (
            SpecDecodeInfo(has_prometheus=True, has_per_request_timings=True, engine_name="Splash"),
            "Splash backend detected; its draft counters are zero",
            "llama.cpp backend detected",
        ),
        (
            SpecDecodeInfo(has_per_request_timings=True, engine_name="llama.cpp"),
            "llama.cpp backend detected",
            "Splash",
        ),
        (SpecDecodeInfo(has_per_request_timings=True), "llama.cpp backend detected", "Splash"),
    ],
)
async def test_throughput_hint_names_the_detected_engine(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: SpecDecodeInfo,
    expected: str,
    absent: str,
) -> None:
    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    for attr, val in (
        ("warmup", 1.0),
        ("calibrate", TokenizerConfig()),
        ("estimate_latency", 2.0),
        ("detect_spec_decoding", info),
        ("measure_concurrent", ThroughputSample()),
    ):
        monkeypatch.setattr(throughput, attr, _returns(val))
    with caplog.at_level(logging.INFO, logger="tool_eval_bench.runner.throughput"):
        await throughput.run_throughput_matrix(
            "url", MODEL, client_factory=lambda **kw: Client(), depths=[0], concurrency_levels=[1]
        )
    assert expected in caplog.text and absent not in caplog.text


def test_spec_live_splash_counters_precedence_and_edge_cases() -> None:
    prev, curr = _parse_snapshot(SPLASH_METRICS_T1), _parse_snapshot(SPLASH_METRICS_T2)
    prev.timestamp, curr.timestamp = 100.0, 102.0
    assert (
        curr.spec_backend,
        curr.spec_method,
        curr.has_spec_decode,
        curr.has_counter_spec_decode,
    ) == ("splash", "unknown", True, True)
    assert (curr.draft_tokens, curr.accepted_tokens, curr.num_drafts, curr.per_position_rates) == (
        583927,
        269948,
        0,
        {},
    )

    d = compute_delta(prev, curr)
    assert (
        d.had_activity is True
        and d.counter_metrics_available is True
        and (d.delta_drafted, d.delta_accepted, d.delta_drafts) == (232, 98, 0)
    )
    assert (d.acceptance_rate, d.waste_ratio, d.cumulative_acceptance_rate) == pytest.approx(
        (98 / 232, 1 - 98 / 232, 269948 / 583927)
    )
    assert (
        d.acceptance_length,
        d.cumulative_acceptance_length,
        d.draft_window,
        d.num_spec_tokens,
    ) == (None, None, None, None)
    assert (d.accepted_tps, d.drafted_tps, d.prompt_tps, d.generation_tps) == pytest.approx(
        (49.0, 116.0, 16.5, 60.0)
    )
    assert (
        d.prompt_tps_is_gauge,
        d.generation_tps_is_gauge,
        d.running_reqs,
        d.waiting_reqs,
        d.gpu_cache_pct,
        d.prefix_cache_hit_pct,
    ) == (False, False, 0, 0, 0.0, 0.0)

    busy = _parse_snapshot(SPLASH_METRICS_BUSY)
    assert (busy.running_reqs, busy.waiting_reqs) == (4, 3)
    lo = _parse_snapshot(SPLASH_LOAD_ONLY)
    assert lo.spec_backend == "splash" and lo.has_spec_decode is False
    idle = _parse_snapshot(SPLASH_METRICS_IDLE_ZERO)
    assert (
        idle.spec_backend == "splash"
        and idle.has_spec_decode is True
        and compute_delta(idle, idle).had_activity is False
        and compute_delta(idle, idle).cumulative_acceptance_rate is None
    )

    p_v, c_v = (
        _parse_snapshot("vllm:generation_tokens_total 3\n" + SPLASH_METRICS_T1),
        _parse_snapshot("vllm:generation_tokens_total 0\n" + SPLASH_METRICS_T1),
    )
    p_v.timestamp, c_v.timestamp = 100.0, 101.0
    assert (p_v.generation_tokens_total, c_v.generation_tokens_total) == (3, 0) and compute_delta(
        p_v, c_v
    ).generation_tps == 0.0

    fl = _parse_snapshot(
        "flare_verification_draft_tokens_total 10\nflare_accepted_draft_tokens_total 5\nflare_draft_request_rounds_total 4\nflare_generated_tokens_total 0\nflare_active_requests 0\n"
        + SPLASH_METRICS_BUSY
    )
    assert (
        fl.spec_backend,
        fl.draft_tokens,
        fl.accepted_tokens,
        fl.num_drafts,
        fl.generation_tokens_total,
        fl.running_reqs,
        fl.prompt_tokens_total,
        fl.waiting_reqs,
    ) == ("flare", 10, 5, 4, 0, 0, 203913, 3)

    assert (
        _parse_snapshot(
            "vllm:generation_tokens_total 1e309\n" + SPLASH_METRICS_T2
        ).generation_tokens_total
        == 357594
    )
    mix = _parse_snapshot(
        "vllm:spec_decode_num_draft_tokens_total 10\nvllm:spec_decode_num_accepted_tokens_total 5\nvllm:spec_decode_num_drafts_total 4\n"
        + SPLASH_METRICS_T2
    )
    assert (mix.spec_backend, mix.draft_tokens, mix.accepted_tokens, mix.num_drafts) == (
        "vllm",
        10,
        5,
        4,
    )

    sglang_splash = _parse_snapshot("sglang:gen_throughput 55.0\n" + SPLASH_METRICS_T1)
    assert (
        sglang_splash.spec_backend,
        sglang_splash.draft_tokens,
        sglang_splash.accepted_tokens,
        sglang_splash.generation_tps,
    ) == ("splash", 583695.0, 269850.0, 55.0)
