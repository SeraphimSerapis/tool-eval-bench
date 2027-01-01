"""Tests for live speculative decoding metrics parsing, deltas, probing, and dashboard rendering."""

from __future__ import annotations

import time
from collections import deque
from io import StringIO

import httpx
import pytest
from rich.console import Console

from tool_eval_bench.cli.spec_live_display import _build_dashboard
from tool_eval_bench.cli.spec_live_rendering import (
    _ar_color,
    _efficiency_insight,
    _format_uptime,
    _gauge_bar,
    _per_position_decay_summary,
    _position_bars_horizontal,
    _sparkline,
    _spec_method_label,
)
from tool_eval_bench.domain.spec_decode import window_utilization
from tool_eval_bench.runner import spec_live
from tool_eval_bench.runner.spec_live import (
    MetricsSnapshot,
    ServerSpecInfo,
    SpecLiveDelta,
    _parse_snapshot,
    compute_delta,
    probe_server_spec_info,
    scrape_snapshot,
)
from tool_eval_bench.utils.prometheus import parse_labels as _parse_labels
from tool_eval_bench.utils.prometheus import parse_prometheus_metrics
from tool_eval_bench.utils.urls import metrics_url as metrics_url_from_base

FULL_VLLM_METRICS = """\
# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens.
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="Qwen3.6-35B"} 1500.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen3.6-35B"} 5000.0
vllm:spec_decode_num_drafts_total{engine="0",model_name="Qwen3.6-35B"} 300.0
vllm:avg_prompt_throughput_toks_per_s{engine="0",model_name="Qwen3.6-35B"} 2580.9
vllm:avg_generation_throughput_toks_per_s{engine="0",model_name="Qwen3.6-35B"} 10.5
vllm:gpu_cache_usage_perc{engine="0",model_name="Qwen3.6-35B"} 0.034
vllm:num_requests_running{engine="0",model_name="Qwen3.6-35B"} 1.0
vllm:num_requests_waiting{engine="0",model_name="Qwen3.6-35B"} 0.0
vllm:prefix_cache_hit_rate{engine="0",model_name="Qwen3.6-35B"} 0.45
"""

LLAMACPP_METRICS = """\
llamacpp:prompt_tokens_total 19345
llamacpp:tokens_predicted_total 1157
llamacpp:predicted_tokens_seconds 28.3926
llamacpp:prompt_tokens_seconds 1234.5
llamacpp:requests_processing 2
llamacpp:requests_deferred 1
"""

SGLANG_METRICS = """\
sglang:spec_accept_rate{tp_rank="1",pp_rank="0"} 0.80
sglang:spec_accept_rate{tp_rank="0",pp_rank="0"} 0.40
sglang:spec_accept_length{tp_rank="1",pp_rank="0"} 2.80
sglang:spec_accept_length{tp_rank="0",pp_rank="0"} 1.40
sglang:spec_cap_length{tp_rank="0",pp_rank="0"} 4.0
sglang:spec_block_accept_length{tp_rank="0",pp_rank="0"} 3.2
sglang:spec_num_steps{tp_rank="0",pp_rank="0"} 2
sglang:spec_num_draft_tokens{tp_rank="0",pp_rank="0"} 6
sglang:gen_throughput{tp_rank="0",pp_rank="0"} 42.0
sglang:token_usage{tp_rank="0",pp_rank="0"} 0.25
sglang:num_running_reqs{tp_rank="0",pp_rank="0"} 1
sglang:num_queue_reqs{tp_rank="0",pp_rank="0"} 2
"""

LLAMACPP_SPEC_METRICS = """\
llamacpp:spec_decode_num_draft_tokens_total 300
llamacpp:spec_decode_num_accepted_tokens_total 90
llamacpp:spec_decode_num_drafts_total 30
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 30
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 20
"""

VLLM_PER_POS_COUNTER_METRICS = """\
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 1500.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 3000.0
vllm:spec_decode_num_drafts_total{engine="0"} 500.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 454.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 383.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="2"} 280.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="3"} 220.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="4"} 163.0
"""


def _snap(**kw) -> MetricsSnapshot:
    defaults = dict(
        timestamp=time.time(),
        accepted_tokens=0.0,
        draft_tokens=0.0,
        num_drafts=0.0,
        prompt_tps=0.0,
        generation_tps=0.0,
        running_reqs=0.0,
        waiting_reqs=0.0,
        prefix_cache_hit=0.0,
    )
    defaults.update(kw)
    return MetricsSnapshot(**defaults)


def _delta(**kw) -> SpecLiveDelta:
    defaults = dict(
        elapsed_s=1.0,
        had_activity=True,
        cumulative_acceptance_rate=0.22,
        cumulative_acceptance_length=2.75,
        cumulative_draft_window=8.0,
        acceptance_rate=0.22,
        acceptance_length=2.75,
        draft_window=8.0,
        waste_ratio=0.78,
        accepted_tps=8.4,
        drafted_tps=14.0,
        prompt_tps=2500.0,
        generation_tps=10.5,
        gpu_cache_pct=3.4,
        running_reqs=1,
        waiting_reqs=0,
        prefix_cache_hit_pct=0.0,
        per_position_rates={0: 0.65, 1: 0.45, 2: 0.26},
        total_accepted=1500,
        total_drafted=5000,
        total_drafts=300,
    )
    defaults.update(kw)
    return SpecLiveDelta(**defaults)


def _render(renderable, width: int = 120) -> str:
    out = StringIO()
    Console(file=out, width=width, no_color=True).print(renderable)
    return out.getvalue()


class TestParseSnapshot:
    def test_full_vllm_parse_and_timestamp(self):
        before = time.time()
        snap = _parse_snapshot(FULL_VLLM_METRICS)
        after = time.time()
        assert before <= snap.timestamp <= after
        assert snap.accepted_tokens == pytest.approx(1500.0) and snap.draft_tokens == pytest.approx(
            5000.0
        )
        assert snap.num_drafts == pytest.approx(300.0) and snap.prompt_tps == pytest.approx(2580.9)
        assert snap.generation_tps == pytest.approx(10.5) and snap.gpu_cache_usage == pytest.approx(
            0.034
        )
        assert (snap.running_reqs, snap.waiting_reqs, snap.prefix_cache_hit) == (
            1.0,
            0.0,
            pytest.approx(0.45),
        )
        assert snap.has_spec_decode is True and snap.has_llamacpp_metrics is False

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "spec_decode_num_accepted_tokens 800\nspec_decode_num_draft_tokens 1200\nspec_decode_num_drafts 300\n",
                {
                    "accepted_tokens": 800.0,
                    "draft_tokens": 1200.0,
                    "num_drafts": 300.0,
                    "has_spec_decode": True,
                },
            ),
            (
                "spec_decode_num_accepted_tokens_total 500.0\nspec_decode_num_draft_tokens_total 750.0\nspec_decode_num_drafts_total 200.0\n",
                {"accepted_tokens": 500.0, "draft_tokens": 750.0, "num_drafts": 200.0},
            ),
            (
                "vllm:spec_decode_num_accepted_tokens_total{engine='0'} 100.0\nvllm:spec_decode_num_draft_tokens_total{engine='0'} 500.0\n",
                {"per_position_rates": {}, "has_spec_decode": True},
            ),
            (
                "vllm:spec_decode_num_draft_tokens_total 100\n",
                {"spec_method": "unknown", "has_spec_decode": True},
            ),
            (
                "",
                {
                    "accepted_tokens": 0.0,
                    "draft_tokens": 0.0,
                    "has_spec_decode": False,
                    "has_llamacpp_metrics": False,
                    "per_position_rates": {},
                },
            ),
            (
                'python_gc_collections_total{generation="0"} 3\n',
                {"has_spec_decode": False, "has_llamacpp_metrics": False},
            ),
            (
                "vllm:num_requests_running 0\n",
                {"has_spec_decode": False, "kv_cache_usage": None, "gpu_cache_usage": None},
            ),
            (
                'vllm:kv_cache_usage_perc{engine="0"} 0.0\nvllm:gpu_cache_usage_perc{engine="0"} 0.034\n',
                {"kv_cache_usage": 0.0, "gpu_cache_usage": 0.034},
            ),
            ('vllm:kv_cache_usage_perc{engine="0"} 7.643e-03\n', {"kv_cache_usage": 0.007643}),
        ],
    )
    def test_snapshot_variants(self, text: str, expected: dict):
        snap = _parse_snapshot(text.replace("'", '"'))
        for field, want in expected.items():
            got = getattr(snap, field)
            assert got == (pytest.approx(want, rel=1e-3) if isinstance(want, float) else want)

    def test_per_position_rates_and_scientific_notation(self):
        per_pos = "".join(
            f'vllm:spec_decode_per_position_acceptance_rate{{engine="0",position="{i}"}} {r}\n'
            for i, r in enumerate((0.658, 0.447, 0.263, 0.184))
        )
        snap = _parse_snapshot(
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 100.0\nvllm:spec_decode_num_draft_tokens_total{engine="0"} 500.0\n'
            + per_pos
        )
        assert snap.per_position_rates == pytest.approx({0: 0.658, 1: 0.447, 2: 0.263, 3: 0.184})

        sci = _parse_snapshot(
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 100.0\nvllm:spec_decode_num_draft_tokens_total{engine="0"} 500.0\n'
            'vllm:prefix_cache_queries_total{engine="0"} 1.378852e+06\nvllm:prefix_cache_hits_total{engine="0"} 41920.0\n'
            'vllm:prompt_tokens_total{engine="0"} 2.5e+05\nvllm:generation_tokens_total{engine="0"} 3.79e+04\n'
        )
        assert (
            sci.prefix_cache_queries,
            sci.prefix_cache_hits,
            sci.prompt_tokens_total,
            sci.generation_tokens_total,
        ) == pytest.approx((1_378_852.0, 41920.0, 250_000.0, 37_900.0))

    def test_engine_aggregation_and_rank_zero_precedence(self):
        dp = """\
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 100
vllm:spec_decode_num_accepted_tokens_total{engine="1"} 50
vllm:spec_decode_num_draft_tokens_total{engine="0"} 200
vllm:spec_decode_num_draft_tokens_total{engine="1"} 100
vllm:spec_decode_num_drafts_total{engine="0"} 20
vllm:spec_decode_num_drafts_total{engine="1"} 10
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 80
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="1",position="0"} 40
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_running{engine="1",model_name="m"} 5.0
vllm:num_requests_waiting{engine="0",model_name="m"} 1.0
vllm:num_requests_waiting{engine="1",model_name="m"} 4.0
vllm:gpu_cache_usage_perc{engine="0",model_name="m"} 0.25
vllm:gpu_cache_usage_perc{engine="1",model_name="m"} 0.5
"""
        snap = _parse_snapshot(dp)
        assert (snap.accepted_tokens, snap.draft_tokens, snap.num_drafts) == pytest.approx(
            (150, 300, 30)
        )
        assert snap.per_position_counters == {
            0: pytest.approx(120)
        } and snap.gpu_cache_usage == pytest.approx(0.25)
        delta = compute_delta(snap, snap)
        assert (delta.running_reqs, delta.waiting_reqs) == (8, 5)

        ranked = _parse_snapshot(
            'vllm:avg_generation_throughput_toks_per_s{engine="1"} 999.0\nvllm:avg_generation_throughput_toks_per_s{engine="0"} 42.5\nvllm:kv_cache_usage_perc{engine="1"} 0.90\nvllm:kv_cache_usage_perc{engine="0"} 0.25\n'
        )
        assert ranked.generation_tps == pytest.approx(
            42.5
        ) and ranked.kv_cache_usage == pytest.approx(0.25)

    def test_single_pass_prometheus_parser_semantics(self):
        body = (
            "# HELP vllm:kv_cache_usage_perc KV cache\n# TYPE vllm:kv_cache_usage_perc gauge\n"
            'vllm_gpu_cache_usage_perc{engine="0"} 0.25 1700000000\nvllm:gpu_cache_usage_perc{engine="0"} 0.75\n'
            'vllm:kv_cache_usage_perc{engine="0"} 1e400\nvllm:kv_cache_usage_perc{engine="0"} NaN\n'
            'custom_metric{a="x\\"y"} 3.5\nbad_value_line 100abc\n'
        )
        parsed = parse_prometheus_metrics(body)
        assert parsed["vllm_gpu_cache_usage_perc"] == [({"engine": "0"}, 0.25)] and parsed[
            "vllm:gpu_cache_usage_perc"
        ] == [({"engine": "0"}, 0.75)]
        assert (
            "vllm:kv_cache_usage_perc" not in parsed
            and parsed["custom_metric"] == [({"a": 'x"y'}, 3.5)]
            and "bad_value_line" not in parsed
        )
        snap = _parse_snapshot(body)
        assert snap.gpu_cache_usage == pytest.approx(0.25) and snap.kv_cache_usage is None


class TestComputeDelta:
    @pytest.mark.parametrize(
        ("prev_kw", "curr_kw", "exp_gen", "exp_prompt", "gen_g", "prompt_g"),
        [
            ({}, {"generation_tps": 40.0, "prompt_tps": 90.0}, 40.0, 90.0, True, True),
            (
                {"generation_tokens_total": 100},
                {"generation_tokens_total": 150},
                50.0,
                0.0,
                False,
                False,
            ),
            (
                {"generation_tokens_total": 150},
                {"generation_tokens_total": 150},
                0.0,
                0.0,
                False,
                False,
            ),
            ({}, {}, 0.0, 0.0, False, False),
            (
                {"generation_tps": 45.0, "prompt_tps": 120.0},
                {"generation_tps": 0.0, "prompt_tps": 0.0},
                0.0,
                0.0,
                True,
                True,
            ),
            (
                {"generation_tokens_total": 500.0, "generation_tps": 80.0},
                {"generation_tokens_total": 0.0, "generation_tps": 0.0},
                0.0,
                0.0,
                False,
                False,
            ),
        ],
    )
    def test_throughput_gauge_vs_counter_flags(
        self,
        prev_kw: dict,
        curr_kw: dict,
        exp_gen: float,
        exp_prompt: float,
        gen_g: bool,
        prompt_g: bool,
    ):
        d = compute_delta(_snap(timestamp=100.0, **prev_kw), _snap(timestamp=101.0, **curr_kw))
        assert (d.generation_tps, d.prompt_tps) == pytest.approx((exp_gen, exp_prompt)) and (
            d.generation_tps_is_gauge,
            d.prompt_tps_is_gauge,
        ) == (gen_g, prompt_g)

    def test_basic_delta_and_per_position_forwarding(self):
        prev = _snap(timestamp=100.0, accepted_tokens=100, draft_tokens=400, num_drafts=50)
        curr = _snap(
            timestamp=110.0,
            accepted_tokens=200,
            draft_tokens=800,
            num_drafts=100,
            generation_tps=10.5,
            prompt_tps=2580.9,
            gpu_cache_usage=0.034,
            running_reqs=1,
            waiting_reqs=0,
            prefix_cache_hit=0.45,
            per_position_rates={0: 0.658, 1: 0.447, 2: 0.263},
        )
        d = compute_delta(prev, curr)
        assert d.had_activity is True and (
            d.elapsed_s,
            d.acceptance_rate,
            d.waste_ratio,
            d.acceptance_length,
            d.draft_window,
        ) == pytest.approx((10.0, 0.25, 0.75, 3.0, 8.0))
        assert (
            d.accepted_tps,
            d.drafted_tps,
            d.cumulative_acceptance_rate,
            d.cumulative_acceptance_length,
            d.cumulative_draft_window,
        ) == pytest.approx((10.0, 40.0, 0.25, 3.0, 8.0))
        assert (
            d.generation_tps,
            d.prompt_tps,
            d.gpu_cache_pct,
            d.prefix_cache_hit_pct,
        ) == pytest.approx((10.5, 2580.9, 3.4, 45.0))
        assert (d.running_reqs, d.waiting_reqs, d.total_accepted, d.total_drafted) == (
            1,
            0,
            200,
            800,
        ) and d.per_position_rates == {0: 0.658, 1: 0.447, 2: 0.263}

    def test_no_activity_and_zero_totals_and_zero_elapsed(self):
        idle = compute_delta(
            _snap(timestamp=100.0, accepted_tokens=500, draft_tokens=2000, num_drafts=250),
            _snap(timestamp=101.0, accepted_tokens=500, draft_tokens=2000, num_drafts=250),
        )
        assert idle.had_activity is False and (
            idle.acceptance_rate,
            idle.waste_ratio,
            idle.acceptance_length,
            idle.draft_window,
        ) == (None, None, None, None)
        assert (
            idle.accepted_tps,
            idle.drafted_tps,
            idle.cumulative_acceptance_rate,
            idle.cumulative_acceptance_length,
        ) == pytest.approx((0.0, 0.0, 0.25, 3.0))

        empty = compute_delta(_snap(timestamp=100.0), _snap(timestamp=101.0))
        assert (
            empty.cumulative_acceptance_rate,
            empty.cumulative_acceptance_length,
            empty.cumulative_draft_window,
        ) == (None, None, None)

        z = compute_delta(
            _snap(
                timestamp=100.0,
                accepted_tokens=100,
                draft_tokens=400,
                generation_tokens_total=50,
            ),
            _snap(
                timestamp=100.0,
                accepted_tokens=200,
                draft_tokens=800,
                generation_tokens_total=120,
            ),
        )
        assert (z.elapsed_s, z.accepted_tps, z.drafted_tps, z.generation_tps) == pytest.approx(
            (0.0, 0.0, 0.0, 0.0)
        )
        neg = compute_delta(
            _snap(timestamp=105.0, accepted_tokens=100, draft_tokens=400),
            _snap(timestamp=100.0, accepted_tokens=200, draft_tokens=800),
        )
        assert (neg.elapsed_s, neg.accepted_tps, neg.drafted_tps) == (0.0, 0.0, 0.0)

    def test_counter_reset_never_produces_negative_rates(self):
        prev = _snap(
            timestamp=100.0,
            accepted_tokens=1_000,
            draft_tokens=2_000,
            num_drafts=500,
            generation_tokens_total=10_000,
            prompt_tokens_total=20_000,
        )
        curr = _snap(
            timestamp=110.0,
            accepted_tokens=20,
            draft_tokens=40,
            num_drafts=10,
            generation_tokens_total=100,
            prompt_tokens_total=200,
        )
        d = compute_delta(prev, curr)
        assert d.had_activity is True and (
            d.acceptance_rate,
            d.accepted_tps,
            d.drafted_tps,
            d.generation_tps,
            d.prompt_tps,
        ) == pytest.approx((0.5, 2.0, 4.0, 10.0, 20.0))

    @pytest.mark.parametrize(
        ("kv_cache", "gpu_cache", "expected_pct"),
        [(0.0, None, 0.0), (None, 0.05, 5.0), (None, None, 0.0)],
    )
    def test_kv_cache_priority_and_fallback(
        self, kv_cache: float | None, gpu_cache: float | None, expected_pct: float
    ):
        curr = _snap(
            timestamp=101.0,
            accepted_tokens=100,
            draft_tokens=500,
            kv_cache_usage=kv_cache,
            gpu_cache_usage=gpu_cache,
        )
        assert compute_delta(_snap(timestamp=100.0), curr).gpu_cache_pct == pytest.approx(
            expected_pct
        )

    def test_counter_derived_rates(self):
        assert compute_delta(
            _snap(timestamp=100.0, generation_tokens_total=1000.0),
            _snap(
                timestamp=110.0,
                accepted_tokens=100,
                draft_tokens=500,
                generation_tokens_total=1500.0,
            ),
        ).generation_tps == pytest.approx(50.0)
        assert compute_delta(
            _snap(timestamp=100.0, prompt_tokens_total=10000.0),
            _snap(
                timestamp=110.0, accepted_tokens=100, draft_tokens=500, prompt_tokens_total=30000.0
            ),
        ).prompt_tps == pytest.approx(2000.0)
        assert compute_delta(
            _snap(timestamp=100.0),
            _snap(
                timestamp=101.0,
                accepted_tokens=100,
                draft_tokens=500,
                prefix_cache_queries=10000,
                prefix_cache_hits=800,
            ),
        ).prefix_cache_hit_pct == pytest.approx(8.0)


@pytest.mark.parametrize(
    "base_url",
    ["http://host:8000", "http://host:8000/", "http://host:8000/v1", "http://host:8000/v1/"],
)
def test_metrics_url_from_base(base_url: str) -> None:
    assert metrics_url_from_base(base_url) == "http://host:8000/metrics"


class TestLlamaCppAndSGLang:
    def test_llamacpp_snapshot_parsing(self):
        snap = _parse_snapshot(LLAMACPP_METRICS)
        assert (
            snap.llamacpp_prompt_tokens_total,
            snap.llamacpp_predicted_tokens_total,
            snap.llamacpp_predicted_tokens_seconds,
            snap.llamacpp_prompt_tokens_seconds,
            snap.llamacpp_requests_processing,
            snap.llamacpp_requests_deferred,
        ) == pytest.approx((19345.0, 1157.0, 28.3926, 1234.5, 2.0, 1.0))
        assert snap.has_spec_decode is False and snap.has_llamacpp_metrics is True
        assert _parse_snapshot(
            "llamacpp:kv_cache_usage_ratio 0.42\nllamacpp:tokens_predicted_total 100\n"
        ).llamacpp_kv_cache_usage_ratio == pytest.approx(0.42)

    @pytest.mark.parametrize(
        ("prev_kw", "curr_kw", "field", "expected"),
        [
            ({}, {"llamacpp_predicted_tokens_seconds": 28.39}, "generation_tps", 28.39),
            ({}, {"llamacpp_prompt_tokens_seconds": 1234.5}, "prompt_tps", 1234.5),
            (
                {"llamacpp_predicted_tokens_total": 1000.0},
                {
                    "llamacpp_predicted_tokens_total": 1500.0,
                    "llamacpp_predicted_tokens_seconds": 0.0,
                },
                "generation_tps",
                50.0,
            ),
            ({}, {"llamacpp_requests_processing": 3.0}, "running_reqs", 3),
            ({}, {"llamacpp_requests_deferred": 2.0}, "waiting_reqs", 2),
            ({}, {"llamacpp_kv_cache_usage_ratio": 0.35}, "gpu_cache_pct", 35.0),
            (
                {},
                {
                    "generation_tps": 55.0,
                    "running_reqs": 2.0,
                    "llamacpp_predicted_tokens_seconds": 28.39,
                    "llamacpp_requests_processing": 5.0,
                },
                "generation_tps",
                55.0,
            ),
        ],
    )
    def test_llamacpp_fallbacks_and_vllm_precedence(
        self, prev_kw: dict, curr_kw: dict, field: str, expected: float | int
    ):
        got = getattr(
            compute_delta(_snap(timestamp=100.0, **prev_kw), _snap(timestamp=110.0, **curr_kw)),
            field,
        )
        assert got == (pytest.approx(expected) if isinstance(expected, float) else expected)

    def test_llamacpp_spec_counters_and_reset(self):
        snap = _parse_snapshot(LLAMACPP_SPEC_METRICS)
        assert snap.spec_backend == "llamacpp" and snap.has_spec_decode is True
        assert (snap.accepted_tokens, snap.draft_tokens, snap.num_drafts) == pytest.approx(
            (90, 300, 30)
        )
        assert snap.per_position_counters == {
            0: 30.0,
            1: 20.0,
        } and snap.per_position_rates == pytest.approx({0: 1.0, 1: 2 / 3})

        d = compute_delta(MetricsSnapshot(timestamp=100.0), snap)
        assert d.counter_metrics_available is True and (
            d.cumulative_acceptance_rate,
            d.cumulative_acceptance_length,
            d.cumulative_draft_window,
        ) == pytest.approx((0.3, 4.0, 10.0))

        prev = _parse_snapshot(LLAMACPP_SPEC_METRICS)
        curr = _parse_snapshot(
            "llamacpp:spec_decode_num_draft_tokens_total 20\nllamacpp:spec_decode_num_accepted_tokens_total 8\nllamacpp:spec_decode_num_drafts_total 2\n"
        )
        prev.timestamp, curr.timestamp = 100.0, 101.0
        rd = compute_delta(prev, curr)
        assert (rd.acceptance_rate, rd.accepted_tps, rd.drafted_tps) == pytest.approx(
            (0.4, 8.0, 20.0)
        )

    def test_sglang_gauges_and_root_window(self):
        snap = _parse_snapshot(SGLANG_METRICS)
        assert snap.sglang_spec_metrics_present is True and snap.spec_backend == "sglang"
        assert (
            snap.sglang_acceptance_rate,
            snap.sglang_acceptance_length,
            snap.generation_tps,
            snap.kv_cache_usage,
            snap.running_reqs,
            snap.waiting_reqs,
        ) == pytest.approx((0.40, 1.40, 42.0, 0.25, 1.0, 2.0))

        d = compute_delta(
            MetricsSnapshot(timestamp=100.0),
            MetricsSnapshot(**{**snap.__dict__, "timestamp": 101.0}),
        )
        assert d.counter_metrics_available is False and (
            d.num_spec_tokens,
            d.spec_num_steps,
            d.total_accepted,
            d.total_drafted,
        ) == (6, 2, 0, 0)
        assert (
            d.cumulative_acceptance_rate,
            d.cumulative_acceptance_length,
            d.cumulative_draft_window,
            d.spec_cap_length,
            d.spec_block_accept_length,
        ) == pytest.approx((0.40, 1.40, 5.0, 4.0, 3.2))

        wd = compute_delta(
            MetricsSnapshot(timestamp=100.0),
            MetricsSnapshot(
                timestamp=101.0,
                sglang_acceptance_rate=1.0,
                sglang_acceptance_length=4.0,
                sglang_num_draft_tokens=4,
                sglang_spec_metrics_present=True,
                spec_backend="sglang",
            ),
        )
        assert wd.cumulative_draft_window == pytest.approx(3.0) and window_utilization(
            wd.cumulative_acceptance_length or 0.0, wd.cumulative_draft_window or 0.0
        ) == pytest.approx(1.0)

        zeros = _parse_snapshot(
            'sglang:spec_accept_rate{tp_rank="0"} 0\nsglang:spec_accept_length{tp_rank="0"} 0\nsglang:spec_num_steps{tp_rank="0"} 0\nsglang:spec_num_draft_tokens{tp_rank="0"} 0\n'
        )
        assert zeros.has_spec_decode is True and (
            zeros.sglang_acceptance_rate,
            zeros.sglang_acceptance_length,
        ) == pytest.approx((0.0, 0.0))

    @pytest.mark.parametrize("num_draft_tokens", [0, 1])
    def test_sglang_root_only_window_is_unknown(self, num_draft_tokens: int):
        d = compute_delta(
            MetricsSnapshot(timestamp=100.0),
            MetricsSnapshot(
                timestamp=101.0,
                sglang_acceptance_rate=0.5,
                sglang_acceptance_length=1.5,
                sglang_num_draft_tokens=num_draft_tokens,
                sglang_spec_metrics_present=True,
                spec_backend="sglang",
            ),
        )
        assert d.cumulative_draft_window is None and d.draft_window is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            '# HELP vllm:spec_decode_num_draft_tokens_total Total.\nvllm:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen3.6-35B",spec_method="dflash"} 5000.0\n',
            "dflash",
        ),
        ('vllm:spec_decode_num_draft_tokens_total{engine="0",spec_method="mtp"} 3000.0\n', "mtp"),
        ('spec_decode_num_draft_tokens{spec_method="mtp"} 100\n', "mtp"),
        ('spec_decode_num_draft_tokens{spec_method="eagle3"} 100\n', "eagle3"),
        ('spec_decode_num_draft_tokens{spec_method="eagle"} 100\n', "eagle"),
        ('spec_decode_num_draft_tokens{spec_method="ngram"} 100\n', "ngram"),
        ('spec_decode_num_draft_tokens{spec_method="ngram_gpu"} 100\n', "ngram_gpu"),
        ('spec_decode_num_draft_tokens{spec_method="NEXTN"} 100\n', "mtp"),
        ('spec_decode_num_draft_tokens{spec_method="STANDALONE"} 100\n', "draft_model"),
        ('spec_decode_num_draft_tokens{spec_method="draft_flash"} 100\n', "dflash"),
        ('spec_decode_num_draft_tokens{spec_method="prompt_lookup"} 100\n', "ngram"),
        ('spec_decode_num_draft_tokens{method="dflash"} 100\n', "dflash"),
        ('spec_decode_num_draft_tokens{method="eagle3"} 100\n', "eagle3"),
        (
            'vllm:spec_decode_num_draft_tokens_total{spec_method="mlp_speculator"} 100\n',
            "mlp_speculator",
        ),
        ("spec_decode_num_draft_tokens 100\n", "unknown"),
        ("vllm:num_requests_running 0\n", "unknown"),
        (
            'vllm:spec_decode_num_draft_tokens_total{model_name="acme/method=eagle"} 100\n',
            "unknown",
        ),
        (
            'vllm:spec_decode_num_draft_tokens_total{model_name="x",path="spec_method:ngram"} 1\n',
            "unknown",
        ),
        (
            "# HELP vllm:spec_decode_num_drafts_total Drafts by method: eagle\nvllm:spec_decode_num_drafts_total 10\n",
            "unknown",
        ),
    ],
)
def test_spec_method_inferred_from_prometheus_labels(text: str, expected: str) -> None:
    assert _parse_snapshot(text).spec_method == expected
    assert (
        compute_delta(
            MetricsSnapshot(timestamp=100.0), MetricsSnapshot(timestamp=110.0, spec_method=expected)
        ).spec_method
        == expected
    )


@pytest.mark.parametrize(
    ("curr_kwargs", "expected_tokens", "expected_method"),
    [
        ({"accepted_tokens": 150, "draft_tokens": 500, "num_drafts": 100}, 5, "unknown"),
        ({"accepted_tokens": 150, "draft_tokens": 330, "num_drafts": 100}, 3, "unknown"),
        ({}, None, "unknown"),
        (
            {"accepted_tokens": 450, "draft_tokens": 500, "num_drafts": 500, "spec_method": "mtp"},
            1,
            "mtp",
        ),
    ],
)
def test_inferred_num_spec_tokens(
    curr_kwargs: dict, expected_tokens: int | None, expected_method: str
) -> None:
    d = compute_delta(
        MetricsSnapshot(timestamp=100.0), MetricsSnapshot(timestamp=110.0, **curr_kwargs)
    )
    assert (d.num_spec_tokens, d.spec_method) == (expected_tokens, expected_method)


class TestPerPositionAndModelNames:
    def test_per_position_counters_rates_priority_zero_drafts_and_underscore(self):
        snap = _parse_snapshot(VLLM_PER_POS_COUNTER_METRICS)
        assert snap.per_position_counters[0] == 454.0 and snap.per_position_counters[4] == 163.0
        assert snap.per_position_rates[0] == pytest.approx(
            454.0 / 500.0
        ) and snap.per_position_rates[4] == pytest.approx(163.0 / 500.0)
        rates = [snap.per_position_rates[i] for i in sorted(snap.per_position_rates)]
        assert all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))

        wg = _parse_snapshot(
            VLLM_PER_POS_COUNTER_METRICS
            + 'vllm:spec_decode_per_position_acceptance_rate{position="0"} 0.99\nvllm:spec_decode_per_position_acceptance_rate{position="1"} 0.88\n'
        )
        assert (wg.per_position_rates[0], wg.per_position_rates[1]) == pytest.approx(
            (0.99, 0.88)
        ) and len(wg.per_position_counters) == 5

        zd = _parse_snapshot(
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 0.0\nvllm:spec_decode_num_drafts_total 0.0\n'
        )
        assert zd.per_position_counters == {0: 0.0} and zd.per_position_rates == {}

        us = _parse_snapshot(
            'vllm_spec_decode_num_accepted_tokens_per_pos_total{position="0"} 100.0\nvllm_spec_decode_num_accepted_tokens_per_pos_total{position="1"} 80.0\nvllm_spec_decode_num_drafts_total 200.0\n'
        )
        assert us.per_position_rates == pytest.approx({0: 0.5, 1: 0.4})

    def test_extract_model_names(self):
        text = 'vllm:spec_decode_num_accepted_tokens_total{model_name="MainModel"} 100\nvllm:generation_tokens_total{model_name="DraftModel"} 200\n'
        assert _parse_snapshot(text).model_names == {"MainModel", "DraftModel"}
        assert (
            _parse_snapshot("vllm:spec_decode_num_accepted_tokens_total 100\n").model_names == set()
        )


class TestDashboardAndRenderingHelpers:
    def test_scalar_rendering_helpers(self):
        assert [_ar_color(x) for x in (0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85)] == [
            "bright_red",
            "bright_red",
            "red",
            "dark_orange",
            "yellow",
            "green_yellow",
            "bright_green",
        ]
        assert (
            "50.0%" in str(_gauge_bar(0.5, width=20))
            and "150.0%" in str(_gauge_bar(1.5, width=10))
            and str(_gauge_bar(-0.1, width=10))
        )
        assert (
            len(str(_sparkline([], width=10))) == 10
            and str(_sparkline([5.0], width=10))
            and str(_sparkline([5.0, 5.0, 5.0], width=10))
            and len(str(_sparkline([1.0, 5.0, 3.0, 7.0, 2.0], width=10))) == 10
        )
        assert (_format_uptime(0), _format_uptime(65), _format_uptime(3661)) == (
            "00:00",
            "01:05",
            "1:01:01",
        )

    @pytest.mark.parametrize(
        ("rates", "expected_substrings", "forbidden"),
        [
            ({}, None, ()),
            ({0: 0.8}, None, ()),
            ({0: 0.80, 1: 0.60, 2: 0.40, 3: 0.15, 4: 0.05}, ("3/5", "effective"), ()),
            ({0: 0.80, 1: 0.60, 2: 0.35, 3: 0.15}, ("p2",), ()),
            ({0: 0.90, 1: 0.85, 2: 0.80}, ("3/3",), ("50% drop",)),
            ({0: 0.80, 1: 0.60, 2: 0.40, 3: 0.25}, ("γ=",), ()),
        ],
    )
    def test_per_position_decay_summary(
        self,
        rates: dict[int, float],
        expected_substrings: tuple[str, ...] | None,
        forbidden: tuple[str, ...],
    ) -> None:
        result = _per_position_decay_summary(rates)
        if expected_substrings is None:
            assert result is None
            return
        text = str(result)
        assert all(item in text for item in expected_substrings) and all(
            item not in text for item in forbidden
        )

    @pytest.mark.parametrize(
        ("method", "expected_label", "expected_style_sub"),
        [
            ("dflash", "Draft Flash", "cyan"),
            ("mtp", "Multi-Token Prediction", "yellow"),
            ("eagle", "EAGLE", ""),
            ("eagle3", "EAGLE-3", ""),
            ("ngram", "N-Gram", ""),
            ("unknown", "Speculative Decoding", "bold dim"),
            ("mlp_speculator", "MLP Speculator", ""),
        ],
    )
    def test_spec_method_label(
        self, method: str, expected_label: str, expected_style_sub: str
    ) -> None:
        label, style = _spec_method_label(method)
        assert label == expected_label and (not expected_style_sub or expected_style_sub in style)

    @pytest.mark.parametrize(
        ("n_pos", "width", "min_rows"),
        [(6, 120, 1), (12, 100, 2), (6, 50, 1), (20, 120, 1), (32, 120, 4)],
    )
    def test_horizontal_bars_scaling(self, n_pos: int, width: int, min_rows: int) -> None:
        rates = {i: max(0.01, 0.95 - i * (0.9 / n_pos)) for i in range(n_pos)}
        text = _render(_position_bars_horizontal(rates, inner_w=width), width=width)
        assert all(f"p{i}" in text for i in range(n_pos))
        assert len([line for line in text.strip().split("\n") if line.strip()]) >= min_rows

    @pytest.mark.parametrize(
        ("delta_kwargs", "expected", "forbidden"),
        [
            (
                {
                    "cumulative_acceptance_rate": 0.15,
                    "cumulative_acceptance_length": 1.5,
                    "cumulative_draft_window": 8.0,
                },
                ("num_speculative_tokens",),
                (),
            ),
            (
                {
                    "cumulative_acceptance_rate": 0.75,
                    "cumulative_acceptance_length": 6.0,
                    "cumulative_draft_window": 8.0,
                },
                (),
                ("num_speculative_tokens",),
            ),
            ({"cumulative_acceptance_rate": None}, ("awaiting",), ()),
            (
                {
                    "spec_method": "dflash",
                    "cumulative_acceptance_rate": 0.20,
                    "cumulative_acceptance_length": 1.5,
                    "cumulative_draft_window": 8.0,
                    "num_spec_tokens": 8,
                },
                ("num_speculative_tokens", "current: 8"),
                (),
            ),
            (
                {
                    "cumulative_acceptance_rate": 0.14,
                    "cumulative_acceptance_length": 2.0,
                    "cumulative_draft_window": 7.0,
                    "num_spec_tokens": 8,
                    "counter_metrics_available": False,
                },
                ("reducing --speculative-num-draft-tokens to ~3 (current: 8)",),
                (),
            ),
            (
                {
                    "cumulative_acceptance_rate": 0.14,
                    "cumulative_acceptance_length": 2.0,
                    "cumulative_draft_window": 7.0,
                    "num_spec_tokens": 7,
                },
                ("reducing num_speculative_tokens to ~2 (current: 7)",),
                (),
            ),
            (
                {
                    "spec_method": "mtp",
                    "cumulative_acceptance_rate": 0.65,
                    "cumulative_acceptance_length": 1.65,
                    "cumulative_draft_window": 1.0,
                    "num_spec_tokens": 1,
                },
                ("MTP",),
                (),
            ),
        ],
    )
    def test_efficiency_insight_variants(
        self, delta_kwargs: dict, expected: tuple[str, ...], forbidden: tuple[str, ...]
    ) -> None:
        text = str(_efficiency_insight(_delta(**delta_kwargs)))
        assert all(t in text for t in expected) and all(t not in text for t in forbidden)

    @pytest.mark.parametrize(
        ("use_delta", "delta_kwargs", "history_len", "extra_kwargs", "expected", "forbidden"),
        [
            (
                True,
                {},
                10,
                {},
                (
                    "SPECULATIVE DECODING MONITOR",
                    "TestModel",
                    "ACCEPTANCE RATE",
                    "Session Averages",
                    "Ctrl+R",
                ),
                ("Session reset",),
            ),
            (False, {}, 0, {}, ("Connecting to", "spec decode enabled", "Ctrl+R"), ()),
            (True, {"per_position_rates": {}}, 10, {}, ("Engine",), ("Per-Position",)),
            (True, {}, 3, {}, ("Session Averages",), ()),
            (
                True,
                {
                    "cumulative_acceptance_rate": 0.75,
                    "cumulative_acceptance_length": 6.0,
                    "cumulative_draft_window": 8.0,
                },
                10,
                {},
                ("Excellent",),
                (),
            ),
            (
                True,
                {
                    "cumulative_acceptance_rate": 0.10,
                    "cumulative_acceptance_length": 0.8,
                    "cumulative_draft_window": 8.0,
                },
                10,
                {},
                ("Poor",),
                (),
            ),
            (
                True,
                {"spec_method": "dflash", "num_spec_tokens": 5},
                10,
                {},
                ("Draft Flash", "k=5", "Spec Tokens"),
                ("Multi-Token",),
            ),
            (True, {"spec_method": "mtp"}, 10, {}, ("Multi-Token Prediction",), ("Draft Flash",)),
            (True, {"spec_method": "unknown"}, 10, {}, (), ("Draft Flash", "Multi-Token")),
            (
                True,
                {"per_position_rates": {0: 0.80, 1: 0.60, 2: 0.30, 3: 0.08, 4: 0.02}},
                10,
                {},
                ("p0", "p1", "Per-Position", "80%", "60%"),
                (),
            ),
            (
                True,
                {},
                5,
                {
                    "server_spec_info": ServerSpecInfo(
                        draft_model_name="Qwen/Qwen3-0.6B", spec_method="dflash"
                    )
                },
                ("Qwen/Qwen3-0.6B",),
                (),
            ),
            (
                True,
                {"model_names": {"Qwen/Qwen3-35B", "prom-draft-model"}},
                5,
                {"server_spec_info": ServerSpecInfo(draft_model_name="real-draft-model")},
                ("real-draft-model",),
                ("prom-draft-model",),
            ),
            (True, {}, 5, {"reset_flash": True}, ("Session reset",), ()),
            (
                True,
                {
                    "cumulative_acceptance_rate": 0.40,
                    "cumulative_acceptance_length": 8.0,
                    "cumulative_draft_window": 20.0,
                    "per_position_rates": {i: max(0.03, 0.85 - i * 0.04) for i in range(20)},
                    "num_spec_tokens": 20,
                },
                10,
                {},
                ("k=20", "p0", "p19", "Per-Position"),
                (),
            ),
        ],
    )
    def test_build_dashboard_variants(
        self,
        use_delta: bool,
        delta_kwargs: dict,
        history_len: int,
        extra_kwargs: dict,
        expected: tuple[str, ...],
        forbidden: tuple[str, ...],
    ) -> None:
        delta = _delta(**delta_kwargs) if use_delta else None
        history = deque([delta] * history_len, maxlen=60) if delta is not None else deque(maxlen=60)
        text = _render(
            _build_dashboard(
                delta,
                history,
                time.time() - 30,
                "TestModel",
                "http://localhost:8000/metrics",
                30,
                **extra_kwargs,
            ),
            width=120,
        )
        assert all(t in text for t in expected) and all(t not in text for t in forbidden)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('model_name="gpt-4", method="eagle"', {"model_name": "gpt-4", "method": "eagle"}),
        (r'a="x\"y"', {"a": 'x"y'}),
        ('a=""', {"a": ""}),
        ('a="unclosed', {}),
        ("", {}),
    ],
)
def test_parse_labels_reads_prometheus_label_sets(raw, expected):
    assert _parse_labels(raw) == expected


def test_parse_labels_does_not_backtrack_exponentially_on_an_unclosed_label():
    hostile = 'A="' + "\\!" * 64
    start = time.perf_counter()
    assert _parse_labels(hostile) == {} and time.perf_counter() - start < 1.0


class TestScrapeAndProbe:
    @pytest.mark.asyncio
    async def test_scrape_snapshot_handles_status_errors_and_200(self):
        def handler(request: httpx.Request) -> httpx.Response:
            mode = request.headers.get("x-mode", "200")
            if mode == "503":
                return httpx.Response(503, text="unavailable")
            if mode == "boom":
                raise httpx.ConnectError("refused")
            return httpx.Response(200, text="vllm:spec_decode_num_accepted_tokens_total 42\n")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert (
                await scrape_snapshot(client, "http://host:8000/metrics", {"x-mode": "503"}) is None
            )
            assert (
                await scrape_snapshot(client, "http://host:8000/metrics", {"x-mode": "boom"})
                is None
            )
            ok = await scrape_snapshot(client, "http://host:8000/metrics", {"x-mode": "200"})
            assert ok is not None and ok.accepted_tokens == pytest.approx(42.0)

    @pytest.mark.asyncio
    async def test_probe_models_do_not_claim_draft_and_reads_speculative_config(self, monkeypatch):
        real_client = httpx.AsyncClient

        def models_only_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={
                        "object": "list",
                        "data": [
                            {"id": "Qwen/Qwen3-35B", "object": "model"},
                            {"id": "Qwen/Qwen3-0.6B", "object": "model"},
                        ],
                    },
                )
            return httpx.Response(404)

        monkeypatch.setattr(
            spec_live.httpx,
            "AsyncClient",
            lambda *a, **kw: real_client(
                *a, **{**kw, "transport": httpx.MockTransport(models_only_handler)}
            ),
        )
        info_no_ver = await probe_server_spec_info(
            "http://localhost:8000/v1", primary_model="Qwen/Qwen3-35B"
        )
        assert (
            info_no_ver.draft_model_name is None
            and info_no_ver.target_model_name == "Qwen/Qwen3-35B"
            and info_no_ver.spec_method is None
        )

        seen_auth: list[str | None] = []
        seen_ua: list[str | None] = []

        def vllm_handler(request: httpx.Request) -> httpx.Response:
            seen_auth.append(request.headers.get("authorization"))
            seen_ua.append(request.headers.get("user-agent"))
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-32B"}]})
            if request.url.path.endswith("/version"):
                return httpx.Response(
                    200,
                    json={
                        "version": "0.11.0",
                        "speculative_config": {
                            "method": "eagle3",
                            "model": "Qwen/Qwen3-0.6B-Eagle3",
                            "num_speculative_tokens": 5,
                        },
                    },
                )
            return httpx.Response(404)

        monkeypatch.setattr(
            spec_live.httpx,
            "AsyncClient",
            lambda *a, **kw: real_client(
                *a, **{**kw, "transport": httpx.MockTransport(vllm_handler)}
            ),
        )
        from tool_eval_bench.utils.headers import USER_AGENT

        info = await probe_server_spec_info(
            "http://localhost:8000/v1", api_key="secret-token", primary_model="Qwen3-32B"
        )
        assert (
            info.target_model_name,
            info.spec_method,
            info.draft_model_name,
            info.num_speculative_tokens,
        ) == ("Qwen/Qwen3-32B", "eagle3", "Qwen/Qwen3-0.6B-Eagle3", 5)
        assert seen_auth == ["Bearer secret-token", "Bearer secret-token"]
        assert seen_ua == [USER_AGENT, USER_AGENT]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("models_payload", "primary_model", "expected_target"),
        [
            # Draft/prefix model listed first: exact match picks target, never draft.
            (
                {"data": [{"id": "Qwen/Qwen3-0.6B"}, {"id": "Qwen/Qwen3-35B"}]},
                "Qwen/Qwen3-35B",
                "Qwen/Qwen3-35B",
            ),
            # Unmatched multi-model listing stays None instead of falling back to entry 0.
            (
                {"data": [{"id": "Qwen/Qwen3-0.6B"}, {"id": "Qwen/Qwen3-35B"}]},
                "unknown",
                None,
            ),
            # Prefix substring alone must not match across a multi-model listing.
            (
                {"data": [{"id": "Qwen/Qwen3-0.6B"}, {"id": "Qwen/Qwen3-35B"}]},
                "Qwen3-35B",
                None,
            ),
            # Sole entry with empty id leaves target_model_name as None.
            ({"data": [{"id": ""}]}, "unknown", None),
        ],
    )
    async def test_probe_multi_model_selection_avoids_draft_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        models_payload: dict[str, object],
        primary_model: str,
        expected_target: str | None,
    ) -> None:
        from tool_eval_bench.utils.headers import USER_AGENT

        real_client = httpx.AsyncClient
        seen_ua: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_ua.append(request.headers.get("user-agent"))
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json=models_payload)
            return httpx.Response(404)

        monkeypatch.setattr(
            spec_live.httpx,
            "AsyncClient",
            lambda *a, **kw: real_client(*a, **{**kw, "transport": httpx.MockTransport(handler)}),
        )
        info = await probe_server_spec_info("http://localhost:8000/v1", primary_model=primary_model)
        assert info.target_model_name == expected_target
        assert seen_ua == [USER_AGENT, USER_AGENT]

    @pytest.mark.asyncio
    async def test_probe_handles_connection_failure(self):
        info = await probe_server_spec_info("http://localhost:1", primary_model="test")
        assert info.spec_method is None and info.draft_model_name is None


def test_spec_telemetry_mode_and_read_only_property() -> None:
    d_sg = SpecLiveDelta(counter_metrics_available=False)
    assert (
        d_sg.telemetry_mode is spec_live.SpecTelemetryMode.SGLANG_GAUGES
        and d_sg.counter_metrics_available is False
    )
    d_cnt = SpecLiveDelta(telemetry_mode=spec_live.SpecTelemetryMode.COUNTERS)
    assert d_cnt.counter_metrics_available is True
    with pytest.raises(AttributeError):
        d_cnt.counter_metrics_available = False  # type: ignore[misc]
    with pytest.raises(ValueError, match="disagree"):
        SpecLiveDelta(
            telemetry_mode=spec_live.SpecTelemetryMode.SGLANG_GAUGES,
            counter_metrics_available=True,
        )


def test_compute_delta_backend_switch_isolates_counters_and_gauges() -> None:
    prev = _snap(
        timestamp=100.0,
        spec_backend="vllm",
        accepted_tokens=100,
        draft_tokens=200,
        num_drafts=50,
        generation_tokens_total=1000,
        generation_tps=50.0,
    )
    curr = _snap(
        timestamp=102.0,
        spec_backend="llamacpp",
        accepted_tokens=300,
        draft_tokens=600,
        num_drafts=100,
        generation_tokens_total=5000,
        generation_tps=0.0,
    )
    d = compute_delta(prev, curr)
    assert d.spec_backend == "llamacpp"
    assert (d.delta_accepted, d.delta_drafted, d.delta_drafts) == (0.0, 0.0, 0.0)
    assert (d.had_activity, d.accepted_tps, d.drafted_tps) == (False, 0.0, 0.0)
    assert (d.generation_tps, d.generation_tps_is_gauge) == (0.0, False)
    assert d.cumulative_acceptance_rate == pytest.approx(0.5)


def test_apply_rolling_rates_excludes_incompatible_mode_and_backend() -> None:
    vllm_old = SpecLiveDelta(
        elapsed_s=5.0,
        delta_accepted=90,
        delta_drafted=100,
        delta_drafts=25,
        spec_backend="vllm",
        telemetry_mode=spec_live.SpecTelemetryMode.COUNTERS,
    )
    sglang_mid = SpecLiveDelta(
        elapsed_s=5.0,
        delta_accepted=50,
        delta_drafted=100,
        delta_drafts=25,
        spec_backend="sglang",
        telemetry_mode=spec_live.SpecTelemetryMode.SGLANG_GAUGES,
    )
    lc_new = SpecLiveDelta(
        elapsed_s=5.0,
        delta_accepted=20,
        delta_drafted=100,
        delta_drafts=20,
        spec_backend="llamacpp",
        telemetry_mode=spec_live.SpecTelemetryMode.COUNTERS,
    )
    history = deque([vllm_old, sglang_mid, lc_new])
    spec_live.apply_rolling_rates(history, window_s=30.0)
    assert lc_new.rolling_acceptance_rate == pytest.approx(0.2)
    assert lc_new.rolling_acceptance_length == pytest.approx(2.0)

    vllm_after = SpecLiveDelta(
        elapsed_s=5.0,
        delta_accepted=40,
        delta_drafted=100,
        delta_drafts=20,
        spec_backend="vllm",
        telemetry_mode=spec_live.SpecTelemetryMode.COUNTERS,
    )
    spec_live.apply_rolling_rates(deque([vllm_old, sglang_mid, vllm_after]), window_s=30.0)
    assert vllm_after.rolling_acceptance_rate == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("scrape", "exp_acc", "exp_draft", "exp_num_drafts"),
    [
        (
            "vllm:spec_decode_num_accepted_tokens_total 12\n"
            "vllm:spec_decode_num_draft_tokens_total 20\n"
            "vllm:spec_decode_num_drafts_total 5\n",
            12.0,
            20.0,
            5.0,
        ),
        (
            "tensorfold:spec_decode_num_accepted_tokens_total 15\n"
            "tensorfold:spec_decode_num_draft_tokens_total 30\n"
            "tensorfold:spec_decode_num_drafts_total 6\n",
            15.0,
            30.0,
            6.0,
        ),
        (
            "llamacpp:spec_decode_num_accepted_tokens_total 9\n"
            "llamacpp:spec_decode_num_draft_tokens_total 18\n"
            "llamacpp:spec_decode_num_drafts_total 3\n",
            9.0,
            18.0,
            3.0,
        ),
        (
            "flare_accepted_draft_tokens_total 21\n"
            "flare_verification_draft_tokens_total 42\n"
            "flare_draft_request_rounds_total 7\n",
            21.0,
            42.0,
            7.0,
        ),
        (
            "splash_accepted_draft_tokens_total 14\nsplash_drafted_tokens_total 28\n",
            14.0,
            28.0,
            None,
        ),
    ],
)
def test_spec_detection_and_spec_metrics_table_parity(
    scrape: str, exp_acc: float, exp_draft: float, exp_num_drafts: float | None
) -> None:
    from tool_eval_bench.runner.spec_detection import (
        _FLARE_PROM_METRIC_NAMES,
        _FLARE_SPEC_METRICS,
        _labelled_spec_method,
        parse_prometheus_spec_metrics,
    )

    det = parse_prometheus_spec_metrics(scrape)
    snap = spec_live._parse_snapshot(scrape)
    assert (det.accepted_tokens, det.draft_tokens, det.num_drafts) == (
        exp_acc,
        exp_draft,
        exp_num_drafts,
    )
    assert (snap.accepted_tokens, snap.draft_tokens, snap.num_drafts) == (
        exp_acc,
        exp_draft,
        0.0 if exp_num_drafts is None else exp_num_drafts,
    )
    assert _FLARE_SPEC_METRICS == frozenset(
        name for names in _FLARE_PROM_METRIC_NAMES.values() for name in names
    )
    from tool_eval_bench.domain.prometheus import parse_prometheus_metrics

    assert (
        _labelled_spec_method(
            parse_prometheus_metrics('flare_accepted_draft_tokens_total{method="eagle"} 10\n')
        )
        == "eagle"
    )


@pytest.mark.parametrize(
    ("scrape", "expected_backend"),
    [
        ("flare_active_requests 2\n", "flare"),
        ("splash_requests_running 1\n", "splash"),
        ("strata:requests_running 1\n", "strata"),
    ],
)
def test_parse_snapshot_fallback_backends_and_llamacpp_per_position(
    scrape: str, expected_backend: str
) -> None:
    snap = spec_live._parse_snapshot(scrape)
    assert snap.spec_backend == expected_backend
    for removed in (
        "llamacpp_per_position_counters",
        "flare_metrics_present",
        "splash_metrics_present",
        "strata_metrics_present",
    ):
        assert not hasattr(snap, removed)

    lc_scrape = (
        "llamacpp:spec_decode_num_draft_tokens_total 10\n"
        "llamacpp:spec_decode_num_accepted_tokens_total 6\n"
        'llamacpp:spec_decode_num_accepted_tokens_per_pos{position="0"} 4\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos{position="1"} 2\n'
    )
    lc_snap = spec_live._parse_snapshot(lc_scrape)
    assert lc_snap.spec_backend == "llamacpp"
    assert lc_snap.per_position_counters == {0: 4.0, 1: 2.0}
    assert lc_snap.llamacpp_accepted_tokens == 6.0
    assert lc_snap.llamacpp_draft_tokens == 10.0
