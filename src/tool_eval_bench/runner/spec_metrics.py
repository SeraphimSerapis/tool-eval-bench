"""Prometheus metric parsing and snapshot model for live speculative decoding."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from tool_eval_bench.domain.engines import (
    FLARE,
    SPLASH,
    STRATA,
    TENSORFOLD,
    engine_profile,
    metrics_namespace_present,
)
from tool_eval_bench.runner.spec_detection import (
    _counter_names,
    _detect_spec_method,
)
from tool_eval_bench.utils.prometheus import (
    PrometheusMetrics,
    PrometheusSample,
    parse_prometheus_metrics,
)

_VLLM_PREFIXES = ("", "vllm:", "vllm_")
_TENSORFOLD_PREFIXES = TENSORFOLD.metrics_prefixes
_LLAMACPP_PREFIXES = ("llamacpp:",)
_OPT_TOTAL = ("", "_total")

_VLLM_SPEC_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "accepted_tokens": _counter_names(
        _VLLM_PREFIXES, "spec_decode_num_accepted_tokens", _OPT_TOTAL
    ),
    "draft_tokens": _counter_names(_VLLM_PREFIXES, "spec_decode_num_draft_tokens", _OPT_TOTAL),
    "num_drafts": _counter_names(_VLLM_PREFIXES, "spec_decode_num_drafts", _OPT_TOTAL),
}
_VLLM_ENGINE_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "prompt_tps": _counter_names(_VLLM_PREFIXES, "avg_prompt_throughput_toks_per_s", ("",)),
    "generation_tps": _counter_names(_VLLM_PREFIXES, "avg_generation_throughput_toks_per_s", ("",)),
    "gpu_cache_usage": _counter_names(_VLLM_PREFIXES, "gpu_cache_usage_perc", ("",)),
    "kv_cache_usage": _counter_names(_VLLM_PREFIXES, "kv_cache_usage_perc", ("",)),
    "running_reqs": _counter_names(_VLLM_PREFIXES, "num_requests_running", ("",)),
    "waiting_reqs": _counter_names(_VLLM_PREFIXES, "num_requests_waiting", ("",)),
    "prefix_cache_hit": (
        *_counter_names(_VLLM_PREFIXES, "prefix_cache_hit_rate", ("",)),
        *_counter_names(_VLLM_PREFIXES, "gpu_prefix_cache_hit_rate", ("",)),
    ),
    "prefix_cache_queries": _counter_names(_VLLM_PREFIXES, "prefix_cache_queries", _OPT_TOTAL),
    "prefix_cache_hits": _counter_names(_VLLM_PREFIXES, "prefix_cache_hits", _OPT_TOTAL),
    "prompt_tokens_total": _counter_names(_VLLM_PREFIXES, "prompt_tokens_total", ("",)),
    "generation_tokens_total": _counter_names(_VLLM_PREFIXES, "generation_tokens_total", ("",)),
}
_TENSORFOLD_SPEC_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "accepted_tokens": _counter_names(
        _TENSORFOLD_PREFIXES, "spec_decode_num_accepted_tokens", _OPT_TOTAL
    ),
    "draft_tokens": _counter_names(
        _TENSORFOLD_PREFIXES, "spec_decode_num_draft_tokens", _OPT_TOTAL
    ),
    "num_drafts": _counter_names(_TENSORFOLD_PREFIXES, "spec_decode_num_drafts", _OPT_TOTAL),
}
_TENSORFOLD_ENGINE_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage": _counter_names(_TENSORFOLD_PREFIXES, "kv_cache_usage_perc", ("",)),
    "running_reqs": _counter_names(_TENSORFOLD_PREFIXES, "num_requests_running", ("",)),
    "waiting_reqs": _counter_names(_TENSORFOLD_PREFIXES, "num_requests_waiting", ("",)),
    "prompt_tokens_total": _counter_names(_TENSORFOLD_PREFIXES, "prompt_tokens_total", ("",)),
    "generation_tokens_total": _counter_names(
        _TENSORFOLD_PREFIXES, "generation_tokens_total", ("",)
    ),
}
_LLAMACPP_SPEC_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "accepted_tokens": _counter_names(
        _LLAMACPP_PREFIXES, "spec_decode_num_accepted_tokens", _OPT_TOTAL
    ),
    "draft_tokens": _counter_names(_LLAMACPP_PREFIXES, "spec_decode_num_draft_tokens", _OPT_TOTAL),
    "num_drafts": _counter_names(_LLAMACPP_PREFIXES, "spec_decode_num_drafts", _OPT_TOTAL),
}
_LLAMACPP_ENGINE_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "llamacpp_prompt_tokens_total": ("llamacpp:prompt_tokens_total",),
    "llamacpp_predicted_tokens_total": ("llamacpp:tokens_predicted_total",),
    "llamacpp_prompt_tokens_seconds": ("llamacpp:prompt_tokens_seconds",),
    "llamacpp_predicted_tokens_seconds": ("llamacpp:predicted_tokens_seconds",),
    "llamacpp_requests_processing": ("llamacpp:requests_processing",),
    "llamacpp_requests_deferred": ("llamacpp:requests_deferred",),
    "llamacpp_kv_cache_usage_ratio": ("llamacpp:kv_cache_usage_ratio",),
}

_PER_POSITION_RATE_METRIC_NAMES = _counter_names(
    ("vllm:", "vllm_"), "spec_decode_per_position_acceptance_rate", ("",)
)
_PER_POSITION_COUNTER_METRIC_NAMES = _counter_names(
    ("vllm:", "vllm_"), "spec_decode_num_accepted_tokens_per_pos", _OPT_TOTAL
)
_LLAMACPP_PER_POSITION_COUNTER_METRIC_NAMES = _counter_names(
    _LLAMACPP_PREFIXES, "spec_decode_num_accepted_tokens_per_pos", _OPT_TOTAL
)
_PER_POSITION_DRAFTED_METRIC_NAMES = _counter_names(
    ("vllm:", "vllm_"), "spec_decode_num_draft_tokens_per_pos", _OPT_TOTAL
)

_SGLANG_SPEC_METRICS = {
    "acceptance_length": "sglang:spec_accept_length",
    "acceptance_rate": "sglang:spec_accept_rate",
    "cap_length": "sglang:spec_cap_length",
    "block_accept_length": "sglang:spec_block_accept_length",
    "num_steps": "sglang:spec_num_steps",
    "num_draft_tokens": "sglang:spec_num_draft_tokens",
}
_SGLANG_ENGINE_METRICS = {
    "generation_tps": "sglang:gen_throughput",
    "cache_usage": "sglang:token_usage",
    "running_reqs": "sglang:num_running_reqs",
    "waiting_reqs": "sglang:num_queue_reqs",
    "prefix_cache_hit": "sglang:cache_hit_rate",
}
_FLARE_SPEC_METRICS = {
    "accepted_tokens": "flare_accepted_draft_tokens_total",
    "draft_tokens": "flare_verification_draft_tokens_total",
    "num_drafts": "flare_draft_request_rounds_total",
}
_FLARE_ENGINE_SUM_METRICS = {
    "prompt_tokens_total": "flare_prefill_tokens_total",
    "generation_tokens_total": "flare_generated_tokens_total",
    "running_reqs": "flare_active_requests",
    "waiting_reqs": "flare_pending_requests",
    "prefix_cache_queries": "flare_cache_lookups_total",
    "prefix_cache_hits": "flare_cache_hits_total",
}
_FLARE_ENGINE_GAUGE_METRICS = {
    "total_kv_pages": "flare_total_kv_pages",
    "free_kv_pages": "flare_free_kv_pages",
}
_FLARE_PER_POSITION_METRIC_NAME = "flare_speculative_drafts_total"
_SPLASH_SPEC_METRICS = {
    "accepted_tokens": "splash_accepted_draft_tokens_total",
    "draft_tokens": "splash_drafted_tokens_total",
}
_SPLASH_ENGINE_SUM_METRICS = {
    "prompt_tokens_total": "splash_prefill_input_tokens_total",
    "generation_tokens_total": "splash_decode_output_tokens_total",
}
_SPLASH_PHASE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "running_reqs",
        (
            "splash_scheduler_prefilling",
            "splash_scheduler_decoding",
            "splash_scheduler_waiting_mask",
        ),
    ),
    (
        "waiting_reqs",
        (
            "splash_scheduler_queued",
            "splash_scheduler_waiting_resources",
            "splash_scheduler_waiting_prefix",
        ),
    ),
)

_SUM_COUNTER_KEYS = frozenset(
    {
        "accepted_tokens",
        "draft_tokens",
        "num_drafts",
        "prefix_cache_queries",
        "prefix_cache_hits",
        "prompt_tokens_total",
        "generation_tokens_total",
        "llamacpp_prompt_tokens_total",
        "llamacpp_predicted_tokens_total",
    }
)
# Gauges are normally one engine's state; request queues are additive across workers.
_SUM_GAUGE_KEYS = frozenset({"running_reqs", "waiting_reqs"})
_SUM_KEYS = _SUM_COUNTER_KEYS | _SUM_GAUGE_KEYS
_CACHE_FIELDS = ("kv_cache_usage", "gpu_cache_usage")
_SGLANG_FILL_FIELDS = ("generation_tps", "running_reqs", "waiting_reqs", "prefix_cache_hit")
_FLARE_FILL_FIELDS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "running_reqs",
    "waiting_reqs",
    "prefix_cache_queries",
    "prefix_cache_hits",
)
_SPLASH_FILL_FIELDS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "running_reqs",
    "waiting_reqs",
)
_BACKEND_PRECEDENCE = ("tensorfold", "llamacpp", "sglang", FLARE.key, SPLASH.key)


@dataclass
class _EngineMetrics:
    """Metrics parsed strictly from one engine family's Prometheus namespace."""

    key: str
    metrics_present: bool = False
    spec_present: bool = False
    spec_counters: dict[str, float] = field(default_factory=dict)
    engine_values: dict[str, float] = field(default_factory=dict)
    sglang_spec: dict[str, float] = field(default_factory=dict)
    per_position_rates: dict[int, float] = field(default_factory=dict)
    per_position_accepted: dict[int, float] = field(default_factory=dict)
    per_position_drafted: dict[int, float] = field(default_factory=dict)


@dataclass
class MetricsSnapshot:
    """Single point-in-time scrape of server metrics."""

    timestamp: float = 0.0

    accepted_tokens: float = 0.0
    draft_tokens: float = 0.0
    num_drafts: float = 0.0

    # Direct SGLang gauges (instantaneous scheduler values, separate from cumulative totals).
    sglang_acceptance_rate: float | None = None
    sglang_acceptance_length: float | None = None
    sglang_cap_length: float | None = None
    sglang_block_accept_length: float | None = None
    sglang_num_steps: float | None = None
    sglang_num_draft_tokens: float | None = None

    # Engine gauges (vLLM)
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    gpu_cache_usage: float | None = None  # legacy: gpu_cache_usage_perc
    kv_cache_usage: float | None = None  # current: kv_cache_usage_perc
    running_reqs: float = 0.0
    waiting_reqs: float = 0.0
    prefix_cache_hit: float = 0.0  # legacy gauge (0-1)
    prefix_cache_queries: float = 0.0  # new counter
    prefix_cache_hits: float = 0.0  # new counter
    prompt_tokens_total: float = 0.0
    generation_tokens_total: float = 0.0

    per_position_rates: dict[int, float] = field(default_factory=dict)
    per_position_counters: dict[int, float] = field(default_factory=dict)
    per_position_drafted_counters: dict[int, float] = field(default_factory=dict)

    spec_method: str = "unknown"
    model_names: set[str] = field(default_factory=set)

    # -- llama.cpp metrics --
    llamacpp_prompt_tokens_total: float = 0.0
    llamacpp_predicted_tokens_total: float = 0.0
    llamacpp_prompt_tokens_seconds: float = 0.0
    llamacpp_predicted_tokens_seconds: float = 0.0
    llamacpp_requests_processing: float = 0.0
    llamacpp_requests_deferred: float = 0.0
    llamacpp_kv_cache_usage_ratio: float | None = None
    llamacpp_accepted_tokens: float = 0.0
    llamacpp_draft_tokens: float = 0.0
    llamacpp_num_drafts: float = 0.0
    llamacpp_per_position_counters: dict[int, float] = field(default_factory=dict)

    # Presence flags distinguish a legitimate zero gauge/counter from absence.
    vllm_spec_metrics_present: bool = False
    tensorfold_spec_metrics_present: bool = False
    sglang_spec_metrics_present: bool = False
    llamacpp_spec_metrics_present: bool = False
    llamacpp_metrics_present: bool = False
    flare_spec_metrics_present: bool = False
    flare_metrics_present: bool = False
    splash_spec_metrics_present: bool = False
    splash_metrics_present: bool = False
    strata_metrics_present: bool = False

    spec_backend: str = "unknown"

    @property
    def has_spec_decode(self) -> bool:
        return (
            self.vllm_spec_metrics_present
            or self.tensorfold_spec_metrics_present
            or self.sglang_spec_metrics_present
            or self.llamacpp_spec_metrics_present
            or self.flare_spec_metrics_present
            or self.splash_spec_metrics_present
            or self.draft_tokens > 0
            or self.accepted_tokens > 0
            or self.num_drafts > 0
        )

    @property
    def has_counter_spec_decode(self) -> bool:
        """Whether this scrape has cumulative spec counters."""
        return (
            self.vllm_spec_metrics_present
            or self.tensorfold_spec_metrics_present
            or self.llamacpp_spec_metrics_present
            or self.flare_spec_metrics_present
            or self.splash_spec_metrics_present
            or self.draft_tokens > 0
            or self.accepted_tokens > 0
            or self.num_drafts > 0
            or bool(self.per_position_counters)
        )

    @property
    def has_llamacpp_metrics(self) -> bool:
        """True if this snapshot contains llama.cpp backend metrics."""
        return (
            self.llamacpp_metrics_present
            or self.llamacpp_spec_metrics_present
            or self.llamacpp_predicted_tokens_seconds > 0
            or self.llamacpp_prompt_tokens_total > 0
            or self.llamacpp_predicted_tokens_total > 0
        )


def _parse_position_index(raw: str | None) -> int | None:
    """Parse a non-negative integer ``position`` label, or return None when malformed."""
    if raw is None:
        return None
    try:
        index = int(raw)
    except ValueError:
        return None
    return index if index >= 0 else None


def _parse_prometheus_metrics(text: str) -> PrometheusMetrics:
    """Parse Prometheus exposition text in one linear pass into ``name -> [(labels, value)]``."""
    return parse_prometheus_metrics(text)


def _is_rank_label(name: str) -> bool:
    """Identify labels that can distinguish replicated engine gauges."""
    return name == "rank" or name == "engine" or name.endswith("_rank")


def _gauge_series_key(item: PrometheusSample) -> tuple[object, ...]:
    """Prefer rank-zero gauges, then use labels for deterministic selection."""
    labels, _ = item
    rank_labels = sorted((name, value) for name, value in labels.items() if _is_rank_label(name))
    if rank_labels:
        non_zero = sum(value not in {"0", "0.0"} for _, value in rank_labels)
        return (0, non_zero, tuple(rank_labels), tuple(sorted(labels.items())))
    return (1, 0, (), tuple(sorted(labels.items())))


def _select_gauge_series(series: list[PrometheusSample]) -> float | None:
    """Select one rank-zero representative from replicated gauge series."""
    if not series:
        return None
    return min(series, key=_gauge_series_key)[1]


def counter_delta(previous: float, current: float) -> float:
    """Return a non-negative counter delta, treating a decrease as a reset."""
    return current - previous if current >= previous else max(0.0, current)


def per_position_rates_from_counters(
    accepted: dict[int, float],
    drafted: dict[int, float],
    num_drafts: float,
) -> dict[int, float]:
    """Acceptance rate per draft position from cumulative counters."""
    rates: dict[int, float] = {}
    for position_index, accepted_count in accepted.items():
        denominator = drafted.get(position_index, num_drafts) if drafted else num_drafts
        if denominator > 0:
            rates[position_index] = accepted_count / denominator
    return rates


def _extract_model_names_from_metrics(metrics: PrometheusMetrics) -> set[str]:
    names: set[str] = set()
    for samples in metrics.values():
        for labels, _ in samples:
            model_name = labels.get("model_name")
            if model_name:
                names.add(model_name)
    return names


def _extract_model_names(text: str) -> set[str]:
    """Extract all unique model_name label values from Prometheus text."""
    return _extract_model_names_from_metrics(parse_prometheus_metrics(text))


def _collect_metric_sums(
    metrics: PrometheusMetrics, mapping: Mapping[str, str]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for field_name, metric_name in mapping.items():
        series = metrics.get(metric_name)
        if series:
            out[field_name] = sum(val for _, val in series)
    return out


def _collect_metric_gauges(
    metrics: PrometheusMetrics, mapping: Mapping[str, str]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for field_name, metric_name in mapping.items():
        selected = _select_gauge_series(metrics.get(metric_name, []))
        if selected is not None:
            out[field_name] = selected
    return out


def _collect_metric_families(
    metrics: PrometheusMetrics,
    mapping: Mapping[str, tuple[str, ...]],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for field_name, metric_names in mapping.items():
        matched_names = [m for m in metric_names if m in metrics]
        if not matched_names:
            continue
        if field_name in _SUM_KEYS:
            out[field_name] = sum(val for m in matched_names for _, val in metrics[m])
        else:
            matched_set = set(matched_names)
            first_key = next(k for k in metrics if k in matched_set)
            selected = _select_gauge_series(metrics[first_key])
            if selected is not None:
                out[field_name] = selected
    return out


def _accumulate_per_position(
    metrics: PrometheusMetrics,
    metric_names: Iterable[str],
    target: dict[int, float],
) -> bool:
    found = False
    for metric_name in metric_names:
        for labels, value in metrics.get(metric_name, ()):
            position_index = _parse_position_index(labels.get("position"))
            if position_index is not None:
                target[position_index] = target.get(position_index, 0.0) + value
                found = True
    return found


def _parse_vllm_metrics(metrics: PrometheusMetrics) -> _EngineMetrics:
    spec_counters = _collect_metric_families(metrics, _VLLM_SPEC_METRIC_NAMES)
    engine_values = _collect_metric_families(metrics, _VLLM_ENGINE_METRIC_NAMES)
    per_pos_rates: dict[int, float] = {}
    for metric_name in _PER_POSITION_RATE_METRIC_NAMES:
        by_position: dict[int, list[PrometheusSample]] = {}
        for labels, value in metrics.get(metric_name, ()):
            position_index = _parse_position_index(labels.get("position"))
            if position_index is not None:
                by_position.setdefault(position_index, []).append((labels, value))
        for position_index, series in by_position.items():
            selected = _select_gauge_series(series)
            if selected is not None:
                per_pos_rates[position_index] = selected

    per_pos_accepted: dict[int, float] = {}
    per_pos_drafted: dict[int, float] = {}
    has_pos_accepted = _accumulate_per_position(
        metrics, _PER_POSITION_COUNTER_METRIC_NAMES, per_pos_accepted
    )
    _accumulate_per_position(metrics, _PER_POSITION_DRAFTED_METRIC_NAMES, per_pos_drafted)
    spec_present = bool(spec_counters) or has_pos_accepted
    return _EngineMetrics(
        key="vllm",
        metrics_present=spec_present or bool(engine_values or per_pos_rates or per_pos_drafted),
        spec_present=spec_present,
        spec_counters=spec_counters,
        engine_values=engine_values,
        per_position_rates=per_pos_rates,
        per_position_accepted=per_pos_accepted,
        per_position_drafted=per_pos_drafted,
    )


def _parse_tensorfold_metrics(metrics: PrometheusMetrics) -> _EngineMetrics:
    spec_counters = _collect_metric_families(metrics, _TENSORFOLD_SPEC_METRIC_NAMES)
    engine_values = _collect_metric_families(metrics, _TENSORFOLD_ENGINE_METRIC_NAMES)
    spec_present = bool(spec_counters)
    return _EngineMetrics(
        key="tensorfold",
        metrics_present=spec_present or bool(engine_values),
        spec_present=spec_present,
        spec_counters=spec_counters,
        engine_values=engine_values,
    )


def _parse_llamacpp_metrics(metrics: PrometheusMetrics) -> _EngineMetrics:
    spec_counters = _collect_metric_families(metrics, _LLAMACPP_SPEC_METRIC_NAMES)
    engine_values = _collect_metric_families(metrics, _LLAMACPP_ENGINE_METRIC_NAMES)
    per_pos_accepted: dict[int, float] = {}
    has_pos_accepted = _accumulate_per_position(
        metrics, _LLAMACPP_PER_POSITION_COUNTER_METRIC_NAMES, per_pos_accepted
    )
    spec_present = bool(spec_counters) or has_pos_accepted
    return _EngineMetrics(
        key="llamacpp",
        metrics_present=spec_present or bool(engine_values),
        spec_present=spec_present,
        spec_counters=spec_counters,
        engine_values=engine_values,
        per_position_accepted=per_pos_accepted,
    )


def _parse_sglang_metrics(metrics: PrometheusMetrics) -> _EngineMetrics:
    sglang_spec = _collect_metric_gauges(metrics, _SGLANG_SPEC_METRICS)
    engine_values = _collect_metric_gauges(metrics, _SGLANG_ENGINE_METRICS)
    spec_present = bool(sglang_spec)
    return _EngineMetrics(
        key="sglang",
        metrics_present=spec_present or bool(engine_values),
        spec_present=spec_present,
        engine_values=engine_values,
        sglang_spec=sglang_spec,
    )


def _parse_flare_metrics(text: str, metrics: PrometheusMetrics) -> _EngineMetrics:
    if not metrics_namespace_present(text, FLARE):
        return _EngineMetrics(key=FLARE.key)

    spec_counters = _collect_metric_sums(metrics, _FLARE_SPEC_METRICS)
    per_pos_accepted: dict[int, float] = {}
    per_pos_drafted: dict[int, float] = {}
    for labels, value in metrics.get(_FLARE_PER_POSITION_METRIC_NAME, ()):
        depth = _parse_position_index(labels.get("depth"))
        if depth is None or depth < 1:
            continue
        pos = depth - 1
        outcome = labels.get("outcome")
        if outcome == "accepted":
            per_pos_accepted[pos] = per_pos_accepted.get(pos, 0.0) + value
        elif outcome == "offered":
            per_pos_drafted[pos] = per_pos_drafted.get(pos, 0.0) + value
            per_pos_accepted.setdefault(pos, 0.0)

    engine_values = _collect_metric_sums(metrics, _FLARE_ENGINE_SUM_METRICS)
    page_gauges = _collect_metric_gauges(metrics, _FLARE_ENGINE_GAUGE_METRICS)
    engine_values.update(page_gauges)
    total_pages = page_gauges.get("total_kv_pages")
    free_pages = page_gauges.get("free_kv_pages")
    if total_pages is not None and free_pages is not None and total_pages > 0:
        engine_values["kv_cache_usage"] = max(
            0.0, min(1.0, (total_pages - free_pages) / total_pages)
        )

    spec_present = bool(spec_counters or per_pos_accepted or per_pos_drafted)
    return _EngineMetrics(
        key=FLARE.key,
        metrics_present=spec_present or bool(engine_values),
        spec_present=spec_present,
        spec_counters=spec_counters,
        engine_values=engine_values,
        per_position_accepted=per_pos_accepted,
        per_position_drafted=per_pos_drafted,
    )


def _parse_splash_metrics(text: str, metrics: PrometheusMetrics) -> _EngineMetrics:
    if not metrics_namespace_present(text, SPLASH):
        return _EngineMetrics(key=SPLASH.key)

    spec_counters = _collect_metric_sums(metrics, _SPLASH_SPEC_METRICS)
    engine_values = _collect_metric_sums(metrics, _SPLASH_ENGINE_SUM_METRICS)
    for field_name, metric_names in _SPLASH_PHASE_GROUPS:
        counts = [
            selected
            for name in metric_names
            if (selected := _select_gauge_series(metrics.get(name, []))) is not None
        ]
        if counts:
            engine_values[field_name] = sum(counts)

    return _EngineMetrics(
        key=SPLASH.key,
        metrics_present=True,
        spec_present=bool(spec_counters),
        spec_counters=spec_counters,
        engine_values=engine_values,
    )


def _fill_missing(
    snap: MetricsSnapshot,
    populated: set[str],
    values: Mapping[str, float],
    fields: Iterable[str],
) -> None:
    """Copy present engine fields into *snap* without overwriting explicit values (even 0.0)."""
    for field_name in fields:
        if field_name not in populated and field_name in values:
            setattr(snap, field_name, values[field_name])
            populated.add(field_name)


def _resolve_spec_backend(
    engines: Mapping[str, _EngineMetrics],
) -> tuple[str, _EngineMetrics | None]:
    """Select the winning ``spec_backend`` and its metrics record without mutation."""
    vllm = engines["vllm"]
    if vllm.spec_present:
        return (STRATA.key if engines["strata"].metrics_present else "vllm"), vllm

    for key in _BACKEND_PRECEDENCE:
        engine = engines[key]
        if engine.spec_present:
            return key, engine

    fallback_backends = (
        ("sglang", engines["sglang"].metrics_present),
        ("llamacpp", engines["llamacpp"].metrics_present),
        (FLARE.key, engines[FLARE.key].metrics_present),
        (SPLASH.key, engines[SPLASH.key].metrics_present),
        (STRATA.key, engines[STRATA.key].metrics_present),
    )
    for key, present in fallback_backends:
        if present:
            return key, None
    return "unknown", None


def _parse_snapshot(text: str) -> MetricsSnapshot:
    """Parse Prometheus text into a MetricsSnapshot."""
    snap = MetricsSnapshot(timestamp=time.time())
    metrics = _parse_prometheus_metrics(text)

    vllm = _parse_vllm_metrics(metrics)
    tensorfold = _parse_tensorfold_metrics(metrics)
    llamacpp = _parse_llamacpp_metrics(metrics)
    sglang = _parse_sglang_metrics(metrics)
    flare = _parse_flare_metrics(text, metrics)
    splash = _parse_splash_metrics(text, metrics)
    strata = _EngineMetrics(key=STRATA.key, metrics_present=metrics_namespace_present(text, STRATA))
    engines = {
        engine.key: engine for engine in (vllm, tensorfold, llamacpp, sglang, flare, splash, strata)
    }

    snap.vllm_spec_metrics_present = vllm.spec_present
    snap.tensorfold_spec_metrics_present = tensorfold.spec_present
    snap.sglang_spec_metrics_present = sglang.spec_present
    snap.llamacpp_spec_metrics_present = llamacpp.spec_present
    snap.llamacpp_metrics_present = llamacpp.metrics_present
    snap.flare_spec_metrics_present = flare.spec_present
    snap.flare_metrics_present = flare.metrics_present
    snap.splash_spec_metrics_present = splash.spec_present
    snap.splash_metrics_present = splash.metrics_present
    snap.strata_metrics_present = strata.metrics_present

    # Populate shared engine gauges in deterministic precedence order using
    # explicit field presence so legitimate 0.0 readings are never overwritten.
    populated: set[str] = set()
    _fill_missing(snap, populated, vllm.engine_values, vllm.engine_values.keys())
    _fill_missing(snap, populated, tensorfold.engine_values, tensorfold.engine_values.keys())
    _fill_missing(snap, populated, sglang.engine_values, _SGLANG_FILL_FIELDS)
    if not populated.intersection(_CACHE_FIELDS) and "cache_usage" in sglang.engine_values:
        snap.kv_cache_usage = sglang.engine_values["cache_usage"]
        populated.add("kv_cache_usage")
    _fill_missing(snap, populated, flare.engine_values, _FLARE_FILL_FIELDS)
    if not populated.intersection(_CACHE_FIELDS) and "kv_cache_usage" in flare.engine_values:
        snap.kv_cache_usage = flare.engine_values["kv_cache_usage"]
        populated.add("kv_cache_usage")
    _fill_missing(snap, populated, splash.engine_values, _SPLASH_FILL_FIELDS)

    for field_name, value in sglang.sglang_spec.items():
        setattr(snap, f"sglang_{field_name}", value)
    for field_name, value in llamacpp.engine_values.items():
        setattr(snap, field_name, value)
    if "accepted_tokens" in llamacpp.spec_counters:
        snap.llamacpp_accepted_tokens = llamacpp.spec_counters["accepted_tokens"]
    if "draft_tokens" in llamacpp.spec_counters:
        snap.llamacpp_draft_tokens = llamacpp.spec_counters["draft_tokens"]
    if "num_drafts" in llamacpp.spec_counters:
        snap.llamacpp_num_drafts = llamacpp.spec_counters["num_drafts"]
    snap.llamacpp_per_position_counters = dict(llamacpp.per_position_accepted)

    snap.spec_backend, winner = _resolve_spec_backend(engines)
    if winner is not None and winner.key != "sglang":
        snap.accepted_tokens = winner.spec_counters.get("accepted_tokens", 0.0)
        snap.draft_tokens = winner.spec_counters.get("draft_tokens", 0.0)
        snap.num_drafts = winner.spec_counters.get("num_drafts", 0.0)
        snap.per_position_counters = dict(winner.per_position_accepted)
        snap.per_position_drafted_counters = dict(winner.per_position_drafted)
        snap.per_position_rates = dict(winner.per_position_rates)
    elif winner is None and vllm.per_position_rates:
        snap.per_position_rates = dict(vllm.per_position_rates)

    if (
        not snap.per_position_rates
        and snap.per_position_counters
        and (snap.num_drafts > 0 or snap.per_position_drafted_counters)
    ):
        snap.per_position_rates = per_position_rates_from_counters(
            snap.per_position_counters, snap.per_position_drafted_counters, snap.num_drafts
        )

    snap.spec_method = _detect_spec_method(text, engine_profile(snap.spec_backend), parsed=metrics)
    snap.model_names = _extract_model_names_from_metrics(metrics)
    return snap
