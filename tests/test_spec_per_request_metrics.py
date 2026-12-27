"""vLLM ``--per-request-spec-decode-metrics`` and per-request timing support in spec-bench."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from tests.conftest import MeasurementTestClient
from tool_eval_bench.cli.spec_bench import run_spec_bench as run_spec_bench_cli
from tool_eval_bench.domain.spec_decode import per_position_acceptance
from tool_eval_bench.runner import speculative
from tool_eval_bench.runner.speculative import (
    SpecDecodeCounters,
    SpecDecodeInfo,
    SpecDecodeSample,
    parse_per_request_spec_metrics,
)
from tool_eval_bench.runner.throughput import ThroughputSample, _stream_one
from tool_eval_bench.storage.reports.mode import write_mode_report
from tool_eval_bench.storage.reports.spec_decode import spec_decode_report

DETAILED = {
    "mean_acceptance_length": 6.583333333333333,
    "draft_acceptance_rate": 0.7976190476190477,
    "acceptance_histogram": [0, 1, 0, 1, 1, 2, 0, 7],
    "num_spec_steps": 12,
    "num_accepted_draft_tokens": 67,
    "num_draft_tokens": 84,
    "num_spec_tokens": 7,
    "per_step_accepted": [7, 5, 5, 4, 1, 7, 7, 7, 7, 7, 7, 3],
    "per_step_drafted": [7] * 12,
}
SUMMARY = {k: v for k, v in DETAILED.items() if not k.startswith("per_step")}
_LLAMACPP_BEFORE = SpecDecodeCounters(accepted_tokens=1787, draft_tokens=5017, num_drafts=1261)
_LLAMACPP_AFTER = SpecDecodeCounters(accepted_tokens=1857, draft_tokens=5115, num_drafts=1286)


def _sse_handler(final_extra: dict) -> httpx.MockTransport:
    def handler(_req: httpx.Request) -> httpx.Response:
        chunks = [
            {"choices": [{"delta": {"content": "one"}, "token_ids": [1]}]},
            {"choices": [{"delta": {"content": "two"}, "token_ids": [2]}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}, **final_extra},
        ]
        return httpx.Response(
            200,
            content=(
                "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            ).encode(),
            headers={"content-type": "text/event-stream"},
        )

    return httpx.MockTransport(handler)


async def _run_stream(final_extra: dict) -> ThroughputSample:
    async with MeasurementTestClient(transport=_sse_handler(final_extra)) as client:
        return await _stream_one(
            client, "http://localhost:8000/v1", "m", [{"role": "user", "content": "hi"}], 2, None
        )


def _patch_scrape_sequence(
    monkeypatch: pytest.MonkeyPatch, *counters: SpecDecodeCounters
) -> list[int]:
    calls: list[int] = []

    async def scrape(*_a: object, **_kw: object) -> SpecDecodeCounters:
        calls.append(1)
        return counters[len(calls) - 1]

    monkeypatch.setattr(speculative, "scrape_spec_metrics", scrape)
    return calls


def _cli_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, samples: list) -> str:
    from tool_eval_bench.application import run_queries

    async def fake_run(*_a: object, on_sample=None, **_kw: object):
        for idx, sample in enumerate(samples):
            await on_sample(sample, idx, len(samples))
        return samples

    monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
    monkeypatch.setattr(run_queries, "persist_run", lambda _: None)
    console = Console(record=True, width=200)
    run_spec_bench_cli(
        console,
        "m",
        "Display",
        "http://test/v1",
        None,
        pp=100,
        tg=80,
        depths=[0],
        output_dir=str(tmp_path),
    )
    return console.export_text()


def _response_sample(prompt_type: str) -> SpecDecodeSample:
    sample = SpecDecodeSample(
        tg_tokens=80, total_ms=1100, ttft_ms=240, tg_tps=70, prompt_type=prompt_type
    )
    parsed = parse_per_request_spec_metrics(DETAILED)
    assert parsed is not None
    sample.apply_per_request_metrics(parsed)
    return sample


def test_per_position_and_parse_per_request_metrics() -> None:
    assert per_position_acceptance(
        [(DETAILED["per_step_accepted"], DETAILED["per_step_drafted"])]
    ) == pytest.approx([12 / 12, 11 / 12, 11 / 12, 10 / 12, 9 / 12, 7 / 12, 7 / 12])
    assert per_position_acceptance([([2, 1], [3, 1]), ([3, 0], [3, 3])]) == pytest.approx(
        [3 / 4, 2 / 3, 1 / 3]
    )
    assert (
        per_position_acceptance([]) == []
        and per_position_acceptance([([1, 2], [3])]) == []
        and per_position_acceptance([([5], [2])]) == [1.0, 1.0]
    )

    pd = parse_per_request_spec_metrics(DETAILED)
    assert pd is not None and (
        pd.num_draft_tokens,
        pd.num_accepted_draft_tokens,
        pd.num_spec_steps,
        pd.num_spec_tokens,
    ) == (84, 67, 12, 7)
    assert pd.per_step_accepted == DETAILED["per_step_accepted"] and pd.per_step_drafted == [7] * 12

    ps = parse_per_request_spec_metrics(SUMMARY)
    assert (
        ps is not None
        and ps.num_spec_tokens == 7
        and ps.per_step_accepted is None
        and ps.per_step_drafted is None
    )

    for bad in [
        {"per_step_drafted": [7] * 11},
        {"per_step_accepted": [7.0] * 12},
        {"per_step_accepted": [-1] + [0] * 11, "per_step_drafted": [7] * 12},
        {"per_step_accepted": [8] + [0] * 11, "per_step_drafted": [7] * 12},
        {"per_step_accepted": [0] * 12, "per_step_drafted": [-1] + [7] * 11},
    ]:
        p = parse_per_request_spec_metrics({**DETAILED, **bad})
        assert p is not None and p.per_step_accepted is None and p.per_step_drafted is None
    p_tok = parse_per_request_spec_metrics({**SUMMARY, "num_spec_tokens": "7"})
    assert p_tok is not None and p_tok.num_spec_tokens is None

    s_det = SpecDecodeSample(tg_tokens=80, total_ms=1100, ttft_ms=240)
    s_det.apply_per_request_metrics(pd)
    assert s_det.acceptance_source == "response" and s_det.acceptance_rate == pytest.approx(67 / 84)
    assert (
        s_det.acceptance_length == pytest.approx(DETAILED["mean_acceptance_length"])
        and s_det.draft_window == 7.0
        and s_det.num_spec_tokens == 7
    )
    assert s_det.per_position_acceptance is not None and len(s_det.per_position_acceptance) == 7

    s_zero = SpecDecodeSample()
    s_zero.apply_per_request_metrics(
        speculative.PerRequestSpecMetrics(
            num_draft_tokens=0, num_accepted_draft_tokens=0, num_spec_steps=0
        )
    )
    assert (
        s_zero.acceptance_source == "response"
        and s_zero.acceptance_rate is None
        and s_zero.acceptance_length is None
        and s_zero.per_position_acceptance is None
    )


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "not a dict",
        {},
        {**SUMMARY, "num_draft_tokens": "84"},
        {**SUMMARY, "num_spec_steps": -1},
        {**SUMMARY, "num_accepted_draft_tokens": True},
        {**SUMMARY, "num_draft_tokens": 10, "num_accepted_draft_tokens": 11},
        {k: v for k, v in SUMMARY.items() if k != "num_spec_steps"},
    ],
)
def test_parse_rejects_missing_or_malformed_counters(raw: object) -> None:
    assert parse_per_request_spec_metrics(raw) is None


@pytest.mark.asyncio
async def test_stream_one_captures_spec_metrics_and_timings() -> None:
    det = await _run_stream({"metrics": {"speculative_decoding": DETAILED}})
    assert det.error is None and det.tg_tokens == 2 and det.spec_decode_metrics == DETAILED
    assert (await _run_stream({})).spec_decode_metrics is None
    assert (
        await _run_stream({"metrics": {"time_to_first_token_ms": 3.0}})
    ).spec_decode_metrics is None

    no_draft = await _run_stream({"timings": {"prompt_n": 5, "predicted_n": 2}})
    assert no_draft.timings_present is True and no_draft.draft_n is None
    with_draft = await _run_stream(
        {"timings": {"predicted_n": 2, "draft_n": 4, "draft_n_accepted": 3}}
    )
    assert with_draft.timings_present is True and (
        with_draft.draft_n,
        with_draft.draft_n_accepted,
    ) == (4, 3)
    assert (await _run_stream({})).timings_present is False and (
        await _run_stream({"timings": None})
    ).timings_present is False


@pytest.mark.asyncio
async def test_measure_spec_single_source_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    def set_stream(sample: ThroughputSample) -> None:
        async def _s(*_a: object, **_kw: object) -> ThroughputSample:
            return sample

        monkeypatch.setattr(speculative, "_stream_one", _s)

    # Response wins over prometheus delta (after-scrape skipped); known per_request skips all scrapes
    set_stream(ThroughputSample(tg_tokens=80, spec_decode_metrics=DETAILED))
    c1 = _patch_scrape_sequence(monkeypatch, _LLAMACPP_BEFORE)
    s1 = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=SpecDecodeInfo(has_prometheus=True)
    )  # type: ignore[arg-type]
    assert s1.acceptance_source == "response" and s1.accepted_tokens_delta == 67 and len(c1) == 1

    set_stream(ThroughputSample(tg_tokens=80, spec_decode_metrics=SUMMARY))
    c2 = _patch_scrape_sequence(monkeypatch)
    s2 = await speculative.measure_spec_single(
        None,
        "url",
        "m",
        prompt_type="code",
        spec_info=SpecDecodeInfo(has_prometheus=True, has_per_request_metrics=True),
    )  # type: ignore[arg-type]
    assert s2.acceptance_source == "response" and s2.per_position_acceptance is None and c2 == []

    # Prometheus fallback and plain timings
    set_stream(ThroughputSample(tg_tokens=80))
    c3 = _patch_scrape_sequence(monkeypatch, _LLAMACPP_BEFORE, _LLAMACPP_AFTER)
    s3 = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=SpecDecodeInfo(has_prometheus=True)
    )  # type: ignore[arg-type]
    assert (
        s3.acceptance_source == "prometheus" and len(c3) == 2 and s3.per_position_acceptance is None
    )

    set_stream(ThroughputSample(tg_tokens=80, draft_n=10, draft_n_accepted=6))
    s4 = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=SpecDecodeInfo(has_per_request_timings=True)
    )  # type: ignore[arg-type]
    assert s4.acceptance_source == "timings" and s4.acceptance_rate == 0.6

    # Polluted delta, matching delta, off-by-one delta, missing draft_n, idle window, no-timings fallback
    hm_info = SpecDecodeInfo(has_prometheus=True, has_per_request_timings=True)
    set_stream(ThroughputSample(tg_tokens=96, draft_n=98, draft_n_accepted=70))
    polluted = SpecDecodeCounters(accepted_tokens=1869, draft_tokens=5155, num_drafts=1295)
    c_pol = _patch_scrape_sequence(monkeypatch, _LLAMACPP_BEFORE, polluted)
    sp = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=hm_info
    )  # type: ignore[arg-type]
    assert (
        len(c_pol) == 2
        and sp.acceptance_source == "timings"
        and (sp.draft_tokens_delta, sp.accepted_tokens_delta) == (98, 70)
        and sp.num_drafts_delta is None
        and sp.acceptance_length is None
    )

    _patch_scrape_sequence(monkeypatch, _LLAMACPP_BEFORE, _LLAMACPP_AFTER)
    sm = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=hm_info
    )  # type: ignore[arg-type]
    assert (
        sm.num_drafts_delta == 25
        and sm.acceptance_length == pytest.approx(1 + 70 / 25)
        and sm.draft_window == pytest.approx(98 / 25)
    )

    _patch_scrape_sequence(
        monkeypatch,
        _LLAMACPP_BEFORE,
        SpecDecodeCounters(accepted_tokens=1858, draft_tokens=5115, num_drafts=1286),
    )
    assert (
        await speculative.measure_spec_single(
            None, "url", "m", prompt_type="code", spec_info=hm_info
        )
    ).num_drafts_delta is None  # type: ignore[arg-type]

    # Strata timings vs prometheus fallback & llama.cpp zero drafts
    strata_before = SpecDecodeCounters(accepted_tokens=90, draft_tokens=120)
    strata_after = SpecDecodeCounters(accepted_tokens=150, draft_tokens=200)
    strata_info = SpecDecodeInfo(has_prometheus=True, method="mtp")
    set_stream(ThroughputSample(tg_tokens=64, draft_n=48, draft_n_accepted=30))
    _patch_scrape_sequence(monkeypatch, strata_before, strata_after)
    st = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=strata_info
    )  # type: ignore[arg-type]
    assert (
        st.acceptance_source == "timings"
        and (st.draft_tokens_delta, st.accepted_tokens_delta) == (48, 30)
        and st.acceptance_length is None
    )

    set_stream(ThroughputSample(tg_tokens=64, timings_present=True))
    _patch_scrape_sequence(monkeypatch, strata_before, strata_after)
    sf = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=strata_info
    )  # type: ignore[arg-type]
    assert sf.acceptance_source == "prometheus" and (
        sf.draft_tokens_delta,
        sf.accepted_tokens_delta,
    ) == (80, 60)

    set_stream(ThroughputSample(tg_tokens=96, timings_present=True))
    _patch_scrape_sequence(
        monkeypatch,
        _LLAMACPP_BEFORE,
        SpecDecodeCounters(accepted_tokens=1799, draft_tokens=5057, num_drafts=1270),
    )
    sz = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=hm_info
    )  # type: ignore[arg-type]
    assert (
        sz.acceptance_source == "timings"
        and (sz.draft_tokens_delta, sz.accepted_tokens_delta) == (0, 0)
        and sz.acceptance_rate is None
        and sz.num_drafts_delta is None
    )

    _patch_scrape_sequence(monkeypatch, _LLAMACPP_BEFORE, _LLAMACPP_BEFORE)
    si = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=hm_info
    )  # type: ignore[arg-type]
    assert (si.draft_tokens_delta, si.num_drafts_delta) == (0, 0) and si.acceptance_length is None

    # Label mentioning llamacpp: must not treat timings_present as llama.cpp zero drafts
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(
            200, text='vllm:num_requests_running{model_name="acme/llamacpp:7b"} 1\n'
        )
    )
    async with MeasurementTestClient(transport=transport) as client:
        lbl_info = await speculative.detect_spec_decoding(client, "http://test", backend_hint="mtp")
    set_stream(ThroughputSample(tg_tokens=64, timings_present=True))
    sl = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=lbl_info
    )  # type: ignore[arg-type]
    assert (
        lbl_info.has_per_request_timings is False
        and sl.acceptance_source is None
        and sl.draft_tokens_delta is None
    )

    set_stream(ThroughputSample(tg_tokens=96))
    _patch_scrape_sequence(monkeypatch, _LLAMACPP_BEFORE, _LLAMACPP_AFTER)
    assert (
        await speculative.measure_spec_single(
            None, "url", "m", prompt_type="code", spec_info=hm_info
        )
    ).draft_tokens_delta == 98  # type: ignore[arg-type]
    assert (
        await speculative.measure_spec_single(
            None,
            "url",
            "m",
            prompt_type="code",
            spec_info=SpecDecodeInfo(has_per_request_timings=True),
        )
    ).acceptance_source is None  # type: ignore[arg-type]
    set_stream(ThroughputSample(tg_tokens=80))
    assert (
        await speculative.measure_spec_single(
            None, "url", "m", prompt_type="code", spec_info=SpecDecodeInfo()
        )
    ).acceptance_rate is None  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_run_spec_bench_sweep_learning_and_warnings(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def calibrate(*_a: object, **_kw: object) -> speculative.TokenizerConfig:
        return speculative.TokenizerConfig()

    monkeypatch.setattr(speculative, "calibrate", calibrate)

    # 1. Timings suppress cross-talk warning
    async def detect_timings(*_a: object, **_kw: object) -> SpecDecodeInfo:
        return SpecDecodeInfo(has_prometheus=True, has_per_request_timings=True)

    monkeypatch.setattr(speculative, "detect_spec_decoding", detect_timings)
    monkeypatch.setattr(speculative, "_stream_one", lambda *_a, **_kw: _run_stream_sample())

    async def _run_stream_sample() -> ThroughputSample:
        return ThroughputSample(tg_tokens=96, draft_n=98, draft_n_accepted=70)

    _patch_scrape_sequence(
        monkeypatch,
        _LLAMACPP_BEFORE,
        SpecDecodeCounters(accepted_tokens=1869, draft_tokens=5155, num_drafts=1295),
    )
    with caplog.at_level("WARNING", logger=speculative.logger.name):
        s_tim = await speculative.run_spec_bench(
            "url", "m", client_factory=lambda **_kw: Client(), prompt_types=["code"]
        )
    assert [s.acceptance_source for s in s_tim] == ["timings"] and not [
        r for r in caplog.records if "server-wide aggregates" in r.getMessage()
    ]

    # 2. Learns per_request_metrics from first sample + warns once when prometheus used
    info = SpecDecodeInfo(has_prometheus=True)
    seen_flags: list[bool] = []

    async def detect_info(*_a: object, **_kw: object) -> SpecDecodeInfo:
        return info

    async def learn_measure(
        *_a: object, spec_info: SpecDecodeInfo, prompt_type: str = "filler", **_kw: object
    ) -> SpecDecodeSample:
        seen_flags.append(spec_info.has_per_request_metrics)
        s = SpecDecodeSample(prompt_type=prompt_type)
        s.apply_per_request_metrics(parse_per_request_spec_metrics(SUMMARY))  # type: ignore[arg-type]
        return s

    monkeypatch.setattr(speculative, "detect_spec_decoding", detect_info)
    monkeypatch.setattr(speculative, "measure_spec_single", learn_measure)
    assert (
        len(
            await speculative.run_spec_bench(
                "url", "m", client_factory=lambda **_kw: Client(), prompt_types=["filler", "code"]
            )
        )
        == 2
    )
    assert seen_flags == [False, True] and info.has_per_request_metrics is True

    source = "prometheus"

    async def src_measure(*_a: object, prompt_type: str = "filler", **_kw: object):
        return SpecDecodeSample(prompt_type=prompt_type, acceptance_source=source)

    monkeypatch.setattr(speculative, "measure_spec_single", src_measure)
    caplog.clear()
    with caplog.at_level("WARNING", logger=speculative.logger.name):
        await speculative.run_spec_bench(
            "url", "m", client_factory=lambda **_kw: Client(), prompt_types=["filler", "code"]
        )
    w = [r for r in caplog.records if "server-wide aggregates" in r.getMessage()]
    assert len(w) == 1 and "--per-request-spec-decode-metrics" in w[0].getMessage()
    caplog.clear()
    source = "response"
    with caplog.at_level("WARNING", logger=speculative.logger.name):
        await speculative.run_spec_bench(
            "url", "m", client_factory=lambda **_kw: Client(), prompt_types=["filler"]
        )
    assert not [r for r in caplog.records if "server-wide aggregates" in r.getMessage()]


def test_cli_and_markdown_report_acceptance_sources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prom = SpecDecodeSample(
        tg_tokens=80,
        total_ms=1100,
        acceptance_rate=0.7,
        draft_tokens_delta=40,
        accepted_tokens_delta=28,
        num_drafts_delta=5,
        acceptance_source="prometheus",
        prompt_type="code",
    )
    tim = SpecDecodeSample(
        tg_tokens=96,
        total_ms=1100,
        acceptance_rate=70 / 98,
        draft_tokens_delta=98,
        accepted_tokens_delta=70,
        acceptance_source="timings",
        prompt_type="code",
    )
    zero = SpecDecodeSample(
        tg_tokens=96,
        total_ms=1100,
        draft_tokens_delta=0,
        accepted_tokens_delta=0,
        acceptance_source="timings",
        prompt_type="code",
    )

    cli_resp = _cli_output(monkeypatch, tmp_path, [_response_sample("code")])
    assert (
        all(
            s in cli_resp
            for s in (
                "per-request response metrics",
                "Per-position acceptance:",
                "0:100%",
                "1:92%",
                "6:58%",
            )
        )
        and "Prometheus counter deltas" not in cli_resp
    )
    cli_prom = _cli_output(monkeypatch, tmp_path, [prom])
    assert (
        "Prometheus counter deltas" in cli_prom
        and "--per-request-spec-decode-metrics" in cli_prom
        and "Per-position acceptance" not in cli_prom
    )
    cli_tim = _cli_output(monkeypatch, tmp_path, [tim])
    assert "per-request response timings" in cli_tim and "Prometheus counter deltas" not in cli_tim

    rep_resp = write_mode_report(
        tmp_path,
        "run",
        spec_decode_report(
            "m",
            [_response_sample("code"), _response_sample("filler")],
            label=None,
            temperature=None,
        ),
        None,
    ).read_text(encoding="utf-8")
    assert all(
        s in rep_resp
        for s in (
            "- **Acceptance Source**: per-request response metrics (exact)",
            "## Per-Position Acceptance",
            "| 0 | 100.0% |",
            "| 1 | 91.7% |",
            "| 6 | 58.3% |",
        )
    )
    assert "Prometheus" not in rep_resp.split("## Interpretation Guide")[0]

    rep_prom = write_mode_report(
        tmp_path,
        "run",
        spec_decode_report("m", [prom], label=None, temperature=None),
        None,
    ).read_text(encoding="utf-8")
    assert (
        "- **Acceptance Source**: prometheus" in rep_prom
        and "--per-request-spec-decode-metrics" in rep_prom
        and "## Per-Position Acceptance" not in rep_prom
    )

    rep_tim = write_mode_report(
        tmp_path,
        "run",
        spec_decode_report("m", [tim], label=None, temperature=None),
        None,
    ).read_text(encoding="utf-8")
    assert (
        "- **Acceptance Source**: per-request response timings (exact)" in rep_tim
        and "server-wide Prometheus deltas" not in rep_tim
    )

    for empty_sample in (SpecDecodeSample(tg_tokens=80, total_ms=1100, prompt_type="code"), zero):
        rep_none = write_mode_report(
            tmp_path,
            "run",
            spec_decode_report("m", [empty_sample], label=None, temperature=None),
            None,
        ).read_text(encoding="utf-8")
        assert (
            "Acceptance Source" not in rep_none
            and "Acceptance rate metrics were not available" in rep_none
        )


def test_apply_per_request_metrics_clears_stale_rates_and_uses_enum() -> None:
    sample = SpecDecodeSample(
        acceptance_rate=0.9,
        acceptance_length=5.0,
        acceptance_source=speculative.SpecAcceptanceSource.PROMETHEUS,
    )
    assert speculative.SpecAcceptanceSource.RESPONSE == "response"
    assert speculative.SpecAcceptanceSource.TIMINGS == "timings"
    sample.apply_per_request_metrics(
        speculative.PerRequestSpecMetrics(
            num_draft_tokens=0, num_accepted_draft_tokens=0, num_spec_steps=0
        )
    )
    assert sample.acceptance_source is speculative.SpecAcceptanceSource.RESPONSE
    assert sample.acceptance_rate is None and sample.acceptance_length is None


@pytest.mark.asyncio
async def test_zero_draft_response_preserves_prometheus_while_inactive(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    zero_payload = {
        "num_draft_tokens": 0,
        "num_accepted_draft_tokens": 0,
        "num_spec_steps": 0,
    }
    responses = iter(
        [
            ThroughputSample(tg_tokens=16, spec_decode_metrics=zero_payload),
            ThroughputSample(tg_tokens=16),
        ]
    )

    async def fake_stream(*_a: object, **_kw: object) -> ThroughputSample:
        return next(responses)

    monkeypatch.setattr(speculative, "_stream_one", fake_stream)
    c_calls = _patch_scrape_sequence(
        monkeypatch, _LLAMACPP_BEFORE, _LLAMACPP_BEFORE, _LLAMACPP_AFTER
    )
    info = SpecDecodeInfo(has_prometheus=True, active=False)

    first = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=info
    )  # type: ignore[arg-type]
    assert first.acceptance_source is speculative.SpecAcceptanceSource.RESPONSE
    assert info.has_prometheus is True and info.has_per_request_metrics is False and not info.active

    second = await speculative.measure_spec_single(
        None, "url", "m", prompt_type="code", spec_info=info
    )  # type: ignore[arg-type]
    assert second.acceptance_source is speculative.SpecAcceptanceSource.PROMETHEUS
    assert second.draft_tokens_delta == 98 and len(c_calls) == 3

    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def fake_calibrate(*_a: object, **_kw: object) -> speculative.TokenizerConfig:
        return speculative.TokenizerConfig()

    run_info = SpecDecodeInfo(has_prometheus=True, active=False)

    async def fake_detect(*_a: object, **_kw: object) -> SpecDecodeInfo:
        return run_info

    seq = iter(
        [
            SpecDecodeSample(
                prompt_type="filler",
                acceptance_source=speculative.SpecAcceptanceSource.RESPONSE,
                draft_tokens_delta=0,
            ),
            SpecDecodeSample(
                prompt_type="code",
                acceptance_source=speculative.SpecAcceptanceSource.TIMINGS,
                draft_tokens_delta=10,
            ),
            SpecDecodeSample(
                prompt_type="structured",
                acceptance_source=speculative.SpecAcceptanceSource.PROMETHEUS,
                draft_tokens_delta=20,
            ),
        ]
    )

    async def fake_measure(*_a: object, **_kw: object) -> SpecDecodeSample:
        return next(seq)

    monkeypatch.setattr(speculative, "calibrate", fake_calibrate)
    monkeypatch.setattr(speculative, "detect_spec_decoding", fake_detect)
    monkeypatch.setattr(speculative, "measure_spec_single", fake_measure)
    caplog.clear()
    with caplog.at_level("INFO", logger=speculative.logger.name):
        await speculative.run_spec_bench(
            "url",
            "m",
            client_factory=lambda **_kw: Client(),
            prompt_types=["filler", "code", "structured"],
        )
    assert run_info.active is True and run_info.has_per_request_metrics is False
    # Zero-draft response logs first; subsequent prometheus fallback still warns once.
    msgs = [r.getMessage() for r in caplog.records]
    assert any("response body" in m for m in msgs)
    assert any("server-wide aggregates" in m for m in msgs)

    tim_seq = iter(
        [
            SpecDecodeSample(
                prompt_type="filler",
                acceptance_source=speculative.SpecAcceptanceSource.TIMINGS,
                draft_tokens_delta=10,
            ),
            SpecDecodeSample(
                prompt_type="code",
                acceptance_source=speculative.SpecAcceptanceSource.TIMINGS,
                draft_tokens_delta=12,
            ),
            SpecDecodeSample(
                prompt_type="structured",
                acceptance_source=speculative.SpecAcceptanceSource.PROMETHEUS,
                draft_tokens_delta=20,
            ),
        ]
    )
    monkeypatch.setattr(speculative, "measure_spec_single", lambda *_a, **_kw: _next_async(tim_seq))
    caplog.clear()
    with caplog.at_level("INFO", logger=speculative.logger.name):
        await speculative.run_spec_bench(
            "url",
            "m",
            client_factory=lambda **_kw: Client(),
            prompt_types=["filler", "code", "structured"],
        )
    tim_msgs = [r.getMessage() for r in caplog.records]
    assert sum("response timings" in m for m in tim_msgs) == 1
    assert sum("server-wide aggregates" in m for m in tim_msgs) == 1


async def _next_async(it):
    return next(it)


def test_spec_summary_cli_and_report_parity_for_waste_and_draft_only() -> None:
    import io
    from types import SimpleNamespace

    from tool_eval_bench.cli.spec_bench import _render_spec_results

    def _render_cli(samples: list[object]) -> str:
        buf = io.StringIO()
        con = Console(file=buf, width=140, force_terminal=False, no_color=True)
        _render_spec_results(con, samples, per_position_acceptance=None)
        return buf.getvalue()

    mixed = [
        SimpleNamespace(
            prompt_type="code",
            depth=0,
            effective_tg_tps=120.0,
            tg_tps=100.0,
            acceptance_rate=0.4,
            acceptance_rate_range=None,
            waste_ratio=0.6,
            acceptance_length=2.2,
            draft_window=4,
            draft_tps=150.0,
            verify_steps_per_s=50.0,
            speedup_ratio=None,
            ttft_ms=10.0,
            total_ms=100.0,
            tg_tokens=50,
            acceptance_source="response",
            per_step_accepted=None,
            per_step_drafted=None,
        ),
        SimpleNamespace(
            prompt_type="filler",
            depth=0,
            effective_tg_tps=110.0,
            tg_tps=95.0,
            acceptance_rate=0.5,
            acceptance_rate_range=None,
            waste_ratio=None,
            acceptance_length=2.2,
            draft_window=4,
            draft_tps=140.0,
            verify_steps_per_s=50.0,
            speedup_ratio=None,
            ttft_ms=12.0,
            total_ms=110.0,
            tg_tokens=50,
            acceptance_source="response",
            per_step_accepted=None,
            per_step_drafted=None,
        ),
    ]

    def _render_md(samples: list[object]) -> str:
        report = spec_decode_report("m", samples, label=None, temperature=0.0)
        return "\n".join((*report.header, *report.body))

    cli_mixed = _render_cli(mixed)
    md_mixed = _render_md(mixed)
    assert "Avg waste: 60%" in cli_mixed
    assert "| Avg Waste | 60% |" in md_mixed

    all_none = [
        SimpleNamespace(**{**vars(s), "waste_ratio": None, "acceptance_rate": None}) for s in mixed
    ]
    cli_draft_only = _render_cli(all_none)
    md_draft_only = _render_md(all_none)
    assert "Acceptance source:" in cli_draft_only
    assert "Draft window:" in cli_draft_only
    assert "Avg waste: —" in cli_draft_only
    assert "Speedup ceiling:" in cli_draft_only
    assert "- **Acceptance Source**: per-request response metrics (exact)" in md_draft_only
    assert "| Avg Waste | — |" in md_draft_only
