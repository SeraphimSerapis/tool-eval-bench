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
_VLLM_OR_TENSORFOLD_PREFIXES = ("", "vllm:", "vllm_", "tensorfold:")
_OPT_TOTAL = ("", "_total")

# Declarative table mapping snapshot fields to candidate Prometheus metric names.
_COUNTER_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "accepted_tokens": _counter_names(
        _VLLM_OR_TENSORFOLD_PREFIXES, "spec_decode_num_accepted_tokens", _OPT_TOTAL
    ),
    "draft_tokens": _counter_names(
        _VLLM_OR_TENSORFOLD_PREFIXES, "spec_decode_num_draft_tokens", _OPT_TOTAL
    ),
    "num_drafts": _counter_names(
        _VLLM_OR_TENSORFOLD_PREFIXES, "spec_decode_num_drafts", _OPT_TOTAL
    ),
    "prompt_tps": _counter_names(_VLLM_PREFIXES, "avg_prompt_throughput_toks_per_s", ("",)),
    "generation_tps": _counter_names(_VLLM_PREFIXES, "avg_generation_throughput_toks_per_s", ("",)),
    "gpu_cache_usage": _counter_names(_VLLM_PREFIXES, "gpu_cache_usage_perc", ("",)),
    "kv_cache_usage": _counter_names(_VLLM_OR_TENSORFOLD_PREFIXES, "kv_cache_usage_perc", ("",)),
    "running_reqs": _counter_names(_VLLM_OR_TENSORFOLD_PREFIXES, "num_requests_running", ("",)),
    "waiting_reqs": _counter_names(_VLLM_OR_TENSORFOLD_PREFIXES, "num_requests_waiting", ("",)),
    "prefix_cache_hit": (
        *_counter_names(_VLLM_PREFIXES, "prefix_cache_hit_rate", ("",)),
        *_counter_names(_VLLM_PREFIXES, "gpu_prefix_cache_hit_rate", ("",)),
    ),
    "prefix_cache_queries": _counter_names(_VLLM_PREFIXES, "prefix_cache_queries", _OPT_TOTAL),
    "prefix_cache_hits": _counter_names(_VLLM_PREFIXES, "prefix_cache_hits", _OPT_TOTAL),
    "prompt_tokens_total": _counter_names(
        _VLLM_OR_TENSORFOLD_PREFIXES, "prompt_tokens_total", ("",)
    ),
    "generation_tokens_total": _counter_names(
        _VLLM_OR_TENSORFOLD_PREFIXES, "generation_tokens_total", ("",)
    ),
    "llamacpp_prompt_tokens_total": ("llamacpp:prompt_tokens_total",),
    "llamacpp_predicted_tokens_total": ("llamacpp:tokens_predicted_total",),
    "llamacpp_prompt_tokens_seconds": ("llamacpp:prompt_tokens_seconds",),
    "llamacpp_predicted_tokens_seconds": ("llamacpp:predicted_tokens_seconds",),
    "llamacpp_requests_processing": ("llamacpp:requests_processing",),
    "llamacpp_requests_deferred": ("llamacpp:requests_deferred",),
    "llamacpp_kv_cache_usage_ratio": ("llamacpp:kv_cache_usage_ratio",),
    "llamacpp_accepted_tokens": _counter_names(
        ("llamacpp:",), "spec_decode_num_accepted_tokens", _OPT_TOTAL
    ),
    "llamacpp_draft_tokens": _counter_names(
        ("llamacpp:",), "spec_decode_num_draft_tokens", _OPT_TOTAL
    ),
    "llamacpp_num_drafts": _counter_names(("llamacpp:",), "spec_decode_num_drafts", _OPT_TOTAL),
}

_PER_POSITION_RATE_METRIC_NAMES = _counter_names(
    ("vllm:", "vllm_"), "spec_decode_per_position_acceptance_rate", ("",)
)
_PER_POSITION_COUNTER_METRIC_NAMES = _counter_names(
    ("vllm:", "vllm_"), "spec_decode_num_accepted_tokens_per_pos", _OPT_TOTAL
)
_LLAMACPP_PER_POSITION_COUNTER_METRIC_NAMES = _counter_names(
    ("llamacpp:",), "spec_decode_num_accepted_tokens_per_pos", _OPT_TOTAL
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
        "llamacpp_accepted_tokens",
        "llamacpp_draft_tokens",
        "llamacpp_num_drafts",
    }
)
# Gauges are normally one engine's state; request queues are additive across workers.
_SUM_GAUGE_KEYS = frozenset({"running_reqs", "waiting_reqs"})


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


def _fill_if_zero(
    snap: MetricsSnapshot, values: Mapping[str, float], fields: Iterable[str]
) -> None:
    for field_name in fields:
        if getattr(snap, field_name) == 0:
            setattr(snap, field_name, values.get(field_name, 0.0))


def _parse_standard_counters(snap: MetricsSnapshot, metrics: PrometheusMetrics) -> set[str]:
    present: set[str] = set()
    for name, metric_names in _COUNTER_METRIC_NAMES.items():
        matched_names = [m for m in metric_names if m in metrics]
        if not matched_names:
            continue
        present.add(name)
        if name in _SUM_COUNTER_KEYS or name in _SUM_GAUGE_KEYS:
            setattr(snap, name, sum(val for m in matched_names for _, val in metrics[m]))
        else:
            matched_set = set(matched_names)
            first_key = next(k for k in metrics if k in matched_set)
            selected = _select_gauge_series(metrics[first_key])
            if selected is not None:
                setattr(snap, name, selected)
        if name in {"accepted_tokens", "draft_tokens", "num_drafts"}:
            for metric_name in matched_names:
                if metric_name.startswith(TENSORFOLD.metrics_prefixes):
                    snap.tensorfold_spec_metrics_present = True
                else:
                    snap.vllm_spec_metrics_present = True
        if name.startswith("llamacpp_"):
            snap.llamacpp_metrics_present = True
        if name in {"llamacpp_accepted_tokens", "llamacpp_draft_tokens", "llamacpp_num_drafts"}:
            snap.llamacpp_spec_metrics_present = True
    return present


def _parse_sglang_metrics(snap: MetricsSnapshot, metrics: PrometheusMetrics) -> dict[str, float]:
    spec_vals = _collect_metric_gauges(metrics, _SGLANG_SPEC_METRICS)
    for field_name, value in spec_vals.items():
        setattr(snap, f"sglang_{field_name}", value)
        snap.sglang_spec_metrics_present = True
    if snap.sglang_spec_metrics_present:
        snap.spec_backend = "sglang"

    engine_vals = _collect_metric_gauges(metrics, _SGLANG_ENGINE_METRICS)
    if engine_vals:
        snap.spec_backend = "sglang"
        _fill_if_zero(
            snap,
            engine_vals,
            ("generation_tps", "running_reqs", "waiting_reqs", "prefix_cache_hit"),
        )
        if snap.kv_cache_usage is None and snap.gpu_cache_usage is None:
            snap.kv_cache_usage = engine_vals.get("cache_usage")
    return engine_vals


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


def _parse_per_position_metrics(snap: MetricsSnapshot, metrics: PrometheusMetrics) -> None:
    for metric_name in _PER_POSITION_RATE_METRIC_NAMES:
        by_position: dict[int, list[PrometheusSample]] = {}
        for labels, value in metrics.get(metric_name, ()):
            position_index = _parse_position_index(labels.get("position"))
            if position_index is not None:
                by_position.setdefault(position_index, []).append((labels, value))
        for position_index, series in by_position.items():
            selected = _select_gauge_series(series)
            if selected is not None:
                snap.per_position_rates[position_index] = selected

    if _accumulate_per_position(
        metrics, _PER_POSITION_COUNTER_METRIC_NAMES, snap.per_position_counters
    ):
        snap.vllm_spec_metrics_present = True
    if _accumulate_per_position(
        metrics, _LLAMACPP_PER_POSITION_COUNTER_METRIC_NAMES, snap.llamacpp_per_position_counters
    ):
        snap.llamacpp_spec_metrics_present = True
    _accumulate_per_position(
        metrics, _PER_POSITION_DRAFTED_METRIC_NAMES, snap.per_position_drafted_counters
    )


def _parse_flare_metrics(
    snap: MetricsSnapshot, text: str, metrics: PrometheusMetrics
) -> tuple[dict[str, float], dict[str, float], dict[int, float], dict[int, float]]:
    spec_vals: dict[str, float] = {}
    engine_vals: dict[str, float] = {}
    per_pos_accepted: dict[int, float] = {}
    per_pos_drafted: dict[int, float] = {}
    if not metrics_namespace_present(text, FLARE):
        return spec_vals, engine_vals, per_pos_accepted, per_pos_drafted

    spec_vals = _collect_metric_sums(metrics, _FLARE_SPEC_METRICS)
    if spec_vals:
        snap.flare_spec_metrics_present = True
        snap.flare_metrics_present = True

    for labels, value in metrics.get(_FLARE_PER_POSITION_METRIC_NAME, ()):
        depth = _parse_position_index(labels.get("depth"))
        if depth is None or depth < 1:
            continue
        pos = depth - 1
        outcome = labels.get("outcome")
        if outcome == "accepted":
            per_pos_accepted[pos] = per_pos_accepted.get(pos, 0.0) + value
            snap.flare_spec_metrics_present = snap.flare_metrics_present = True
        elif outcome == "offered":
            per_pos_drafted[pos] = per_pos_drafted.get(pos, 0.0) + value
            per_pos_accepted.setdefault(pos, 0.0)
            snap.flare_spec_metrics_present = snap.flare_metrics_present = True

    engine_vals.update(_collect_metric_sums(metrics, _FLARE_ENGINE_SUM_METRICS))
    engine_vals.update(_collect_metric_gauges(metrics, _FLARE_ENGINE_GAUGE_METRICS))
    if engine_vals:
        snap.flare_metrics_present = True
        _fill_if_zero(
            snap,
            engine_vals,
            (
                "prompt_tokens_total",
                "generation_tokens_total",
                "running_reqs",
                "waiting_reqs",
                "prefix_cache_queries",
                "prefix_cache_hits",
            ),
        )
        if snap.kv_cache_usage is None and snap.gpu_cache_usage is None:
            total_pages = engine_vals.get("total_kv_pages")
            free_pages = engine_vals.get("free_kv_pages")
            if total_pages is not None and free_pages is not None and total_pages > 0:
                snap.kv_cache_usage = max(0.0, min(1.0, (total_pages - free_pages) / total_pages))

    return spec_vals, engine_vals, per_pos_accepted, per_pos_drafted


def _parse_splash_metrics(
    snap: MetricsSnapshot,
    text: str,
    metrics: PrometheusMetrics,
    blocked_fields: set[str],
) -> dict[str, float]:
    spec_vals: dict[str, float] = {}
    if not metrics_namespace_present(text, SPLASH):
        return spec_vals

    snap.splash_metrics_present = True
    spec_vals = _collect_metric_sums(metrics, _SPLASH_SPEC_METRICS)
    if spec_vals:
        snap.splash_spec_metrics_present = True

    engine_vals = _collect_metric_sums(metrics, _SPLASH_ENGINE_SUM_METRICS)
    for field_name, metric_names in _SPLASH_PHASE_GROUPS:
        counts = [
            selected
            for name in metric_names
            if (selected := _select_gauge_series(metrics.get(name, []))) is not None
        ]
        if counts:
            engine_vals[field_name] = sum(counts)

    for field_name, value in engine_vals.items():
        if field_name not in blocked_fields:
            setattr(snap, field_name, value)
    return spec_vals


def _finalize_spec_backend(
    snap: MetricsSnapshot,
    flare_spec: dict[str, float],
    flare_per_pos_accepted: dict[int, float],
    flare_per_pos_drafted: dict[int, float],
    splash_spec: dict[str, float],
) -> None:
    if snap.llamacpp_spec_metrics_present and not (
        snap.vllm_spec_metrics_present or snap.tensorfold_spec_metrics_present
    ):
        snap.spec_backend = "llamacpp"
        snap.accepted_tokens = snap.llamacpp_accepted_tokens
        snap.draft_tokens = snap.llamacpp_draft_tokens
        snap.num_drafts = snap.llamacpp_num_drafts
        snap.per_position_counters = dict(snap.llamacpp_per_position_counters)
    elif snap.vllm_spec_metrics_present:
        snap.spec_backend = "strata" if snap.strata_metrics_present else "vllm"
    elif snap.flare_spec_metrics_present and not snap.tensorfold_spec_metrics_present:
        snap.accepted_tokens = flare_spec.get("accepted_tokens", 0.0)
        snap.draft_tokens = flare_spec.get("draft_tokens", 0.0)
        snap.num_drafts = flare_spec.get("num_drafts", 0.0)
        if flare_per_pos_accepted:
            snap.per_position_counters = dict(flare_per_pos_accepted)
        if flare_per_pos_drafted:
            snap.per_position_drafted_counters = dict(flare_per_pos_drafted)
        if snap.spec_backend == "unknown":
            snap.spec_backend = FLARE.key
    elif snap.splash_spec_metrics_present and not snap.tensorfold_spec_metrics_present:
        snap.accepted_tokens = splash_spec.get("accepted_tokens", 0.0)
        snap.draft_tokens = splash_spec.get("draft_tokens", 0.0)
        if snap.spec_backend == "unknown":
            snap.spec_backend = SPLASH.key

    fallback_backends = (
        (snap.tensorfold_spec_metrics_present, "tensorfold"),
        (snap.llamacpp_metrics_present, "llamacpp"),
        (snap.flare_metrics_present, FLARE.key),
        (snap.splash_metrics_present, SPLASH.key),
    )
    if snap.spec_backend == "unknown":
        for present, key in fallback_backends:
            if present:
                snap.spec_backend = key
                break


def _parse_snapshot(text: str) -> MetricsSnapshot:
    """Parse Prometheus text into a MetricsSnapshot."""
    snap = MetricsSnapshot(timestamp=time.time())
    metrics = _parse_prometheus_metrics(text)
    snap.strata_metrics_present = metrics_namespace_present(text, STRATA)

    present_fields = _parse_standard_counters(snap, metrics)
    sglang_engine_vals = _parse_sglang_metrics(snap, metrics)
    _parse_per_position_metrics(snap, metrics)
    flare_spec, flare_engine_vals, flare_pos_acc, flare_pos_draft = _parse_flare_metrics(
        snap, text, metrics
    )
    splash_spec = _parse_splash_metrics(
        snap,
        text,
        metrics,
        present_fields | set(flare_engine_vals) | set(sglang_engine_vals),
    )
    _finalize_spec_backend(snap, flare_spec, flare_pos_acc, flare_pos_draft, splash_spec)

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
