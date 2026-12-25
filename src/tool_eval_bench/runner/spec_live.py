"""Live speculative decoding monitor.

Polls the Prometheus /metrics endpoint of a vLLM (or compatible) server
and maintains a rolling window of speculative decoding statistics for
real-time terminal visualization.

Usage:
    tool-eval-bench --spec-live
    tool-eval-bench --spec-live --metrics-url http://host:8000/metrics
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import httpx

from tool_eval_bench.runner.spec_detection import (
    _canonical_spec_method,
    _detect_spec_method,
    _parse_labels,
)
from tool_eval_bench.runner.spec_metrics import (
    MetricsSnapshot,
    _extract_model_names,
    _parse_prometheus_metrics,
    _parse_snapshot,
    _select_gauge_series,
    counter_delta,
    per_position_rates_from_counters,
)
from tool_eval_bench.utils.engine_probe import _probe_json
from tool_eval_bench.utils.metadata import _ProbeSession
from tool_eval_bench.utils.model_discovery import listed_model_ids
from tool_eval_bench.utils.urls import metrics_url as _metrics_url_from_base
from tool_eval_bench.utils.urls import models_url as _models_url_from_base
from tool_eval_bench.utils.urls import root_endpoint_url

logger = logging.getLogger(__name__)

__all__ = [
    "MetricsSnapshot",
    "ServerSpecInfo",
    "SpecLiveDelta",
    "SpecTelemetryMode",
    "_canonical_spec_method",
    "_detect_spec_method",
    "_extract_model_names",
    "_parse_labels",
    "_parse_prometheus_metrics",
    "_parse_snapshot",
    "_select_gauge_series",
    "apply_rolling_rates",
    "compute_delta",
    "counter_delta",
    "metrics_url_from_base",
    "per_position_rates_from_counters",
    "probe_server_spec_info",
    "scrape_snapshot",
]


class SpecTelemetryMode(Enum):
    """Telemetry representation exported by a live speculative decoding delta."""

    COUNTERS = "counters"
    SGLANG_GAUGES = "sglang_gauges"


@dataclass(init=False)
class SpecLiveDelta:
    """Computed delta between two snapshots.

    Fields are split into three categories:
    - **Cumulative rates**: computed from total counters, always meaningful
    - **Interval rates**: computed from the *last interval that had activity*
    - **Instantaneous gauges**: read directly from the current snapshot
    """

    elapsed_s: float = 0.0

    # --- Cumulative rates (always available once counters > 0) ---
    cumulative_acceptance_rate: float | None = None  # total_accepted / total_drafted
    cumulative_acceptance_length: float | None = None  # total_accepted / total_drafts
    cumulative_draft_window: float | None = None  # total_drafted / total_drafts

    # --- Interval rates (from the last interval with counter changes) ---
    acceptance_rate: float | None = None  # 0.0-1.0
    acceptance_length: float | None = None  # avg tokens per draft step
    draft_window: float | None = None  # avg drafted per step
    waste_ratio: float | None = None  # 1 - acceptance_rate

    # Raw counter deltas for this interval, kept so a rolling window can pool them.
    delta_accepted: float = 0.0
    delta_drafted: float = 0.0
    delta_drafts: float = 0.0

    # --- Rolling-window rates (pooled over the recent intervals) ---
    rolling_acceptance_rate: float | None = None
    rolling_acceptance_length: float | None = None
    rolling_draft_window: float | None = None

    # Throughput from deltas
    accepted_tps: float = 0.0
    drafted_tps: float = 0.0

    had_activity: bool = False

    # --- Instantaneous gauges (from current snapshot) ---
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    prompt_tps_is_gauge: bool = False
    generation_tps_is_gauge: bool = False
    gpu_cache_pct: float = 0.0
    running_reqs: int = 0
    waiting_reqs: int = 0
    prefix_cache_hit_pct: float = 0.0

    per_position_rates: dict[int, float] = field(default_factory=dict)

    total_accepted: int = 0
    total_drafted: int = 0
    total_drafts: int = 0

    spec_method: str = "unknown"
    model_names: set[str] = field(default_factory=set)
    num_spec_tokens: int | None = None
    spec_backend: str = "unknown"
    telemetry_mode: SpecTelemetryMode = SpecTelemetryMode.COUNTERS

    spec_cap_length: float | None = None
    spec_block_accept_length: float | None = None
    spec_num_steps: int | None = None

    def __init__(
        self,
        elapsed_s: float = 0.0,
        cumulative_acceptance_rate: float | None = None,
        cumulative_acceptance_length: float | None = None,
        cumulative_draft_window: float | None = None,
        acceptance_rate: float | None = None,
        acceptance_length: float | None = None,
        draft_window: float | None = None,
        waste_ratio: float | None = None,
        delta_accepted: float = 0.0,
        delta_drafted: float = 0.0,
        delta_drafts: float = 0.0,
        rolling_acceptance_rate: float | None = None,
        rolling_acceptance_length: float | None = None,
        rolling_draft_window: float | None = None,
        accepted_tps: float = 0.0,
        drafted_tps: float = 0.0,
        had_activity: bool = False,
        prompt_tps: float = 0.0,
        generation_tps: float = 0.0,
        prompt_tps_is_gauge: bool = False,
        generation_tps_is_gauge: bool = False,
        gpu_cache_pct: float = 0.0,
        running_reqs: int = 0,
        waiting_reqs: int = 0,
        prefix_cache_hit_pct: float = 0.0,
        per_position_rates: dict[int, float] | None = None,
        total_accepted: int = 0,
        total_drafted: int = 0,
        total_drafts: int = 0,
        spec_method: str = "unknown",
        model_names: set[str] | None = None,
        num_spec_tokens: int | None = None,
        spec_backend: str = "unknown",
        telemetry_mode: SpecTelemetryMode | None = None,
        spec_cap_length: float | None = None,
        spec_block_accept_length: float | None = None,
        spec_num_steps: int | None = None,
        *,
        counter_metrics_available: bool | None = None,
    ) -> None:
        if telemetry_mode is None:
            resolved_mode = (
                SpecTelemetryMode.SGLANG_GAUGES
                if counter_metrics_available is False
                else SpecTelemetryMode.COUNTERS
            )
        elif counter_metrics_available is not None and (
            (telemetry_mode is SpecTelemetryMode.COUNTERS) != bool(counter_metrics_available)
        ):
            raise ValueError("telemetry_mode and counter_metrics_available disagree")
        else:
            resolved_mode = telemetry_mode
        self.elapsed_s = elapsed_s
        self.cumulative_acceptance_rate = cumulative_acceptance_rate
        self.cumulative_acceptance_length = cumulative_acceptance_length
        self.cumulative_draft_window = cumulative_draft_window
        self.acceptance_rate = acceptance_rate
        self.acceptance_length = acceptance_length
        self.draft_window = draft_window
        self.waste_ratio = waste_ratio
        self.delta_accepted = delta_accepted
        self.delta_drafted = delta_drafted
        self.delta_drafts = delta_drafts
        self.rolling_acceptance_rate = rolling_acceptance_rate
        self.rolling_acceptance_length = rolling_acceptance_length
        self.rolling_draft_window = rolling_draft_window
        self.accepted_tps = accepted_tps
        self.drafted_tps = drafted_tps
        self.had_activity = had_activity
        self.prompt_tps = prompt_tps
        self.generation_tps = generation_tps
        self.prompt_tps_is_gauge = prompt_tps_is_gauge
        self.generation_tps_is_gauge = generation_tps_is_gauge
        self.gpu_cache_pct = gpu_cache_pct
        self.running_reqs = running_reqs
        self.waiting_reqs = waiting_reqs
        self.prefix_cache_hit_pct = prefix_cache_hit_pct
        self.per_position_rates = dict(per_position_rates) if per_position_rates is not None else {}
        self.total_accepted = total_accepted
        self.total_drafted = total_drafted
        self.total_drafts = total_drafts
        self.spec_method = spec_method
        self.model_names = set(model_names) if model_names is not None else set()
        self.num_spec_tokens = num_spec_tokens
        self.spec_backend = spec_backend
        self.telemetry_mode = resolved_mode
        self.spec_cap_length = spec_cap_length
        self.spec_block_accept_length = spec_block_accept_length
        self.spec_num_steps = spec_num_steps

    @property
    def counter_metrics_available(self) -> bool:
        """Whether this delta carries cumulative counter-based speculative metrics."""
        return self.telemetry_mode is SpecTelemetryMode.COUNTERS


def _snapshot_spec_counters(snapshot: MetricsSnapshot) -> tuple[float, float, float]:
    """Return accepted, drafted, and draft-step counters for a snapshot."""
    if snapshot.llamacpp_spec_metrics_present and not (
        snapshot.vllm_spec_metrics_present or snapshot.tensorfold_spec_metrics_present
    ):
        return (
            snapshot.llamacpp_accepted_tokens,
            snapshot.llamacpp_draft_tokens,
            snapshot.llamacpp_num_drafts,
        )
    return snapshot.accepted_tokens, snapshot.draft_tokens, snapshot.num_drafts


def _has_sglang_gauges(snapshot: MetricsSnapshot) -> bool:
    return any(
        value is not None
        for value in (
            snapshot.sglang_acceptance_rate,
            snapshot.sglang_acceptance_length,
            snapshot.sglang_num_steps,
            snapshot.sglang_num_draft_tokens,
        )
    )


def _resolve_tps(
    dt: float,
    gauge_tps: float,
    prev_counter: float,
    curr_counter: float,
    lc_gauge: float,
    prev_lc_counter: float,
    curr_lc_counter: float,
    *,
    prev_gauge_tps: float = 0.0,
    prev_lc_gauge: float = 0.0,
) -> tuple[float, bool]:
    """Resolve throughput from primary gauge, counter delta, or llama.cpp fallbacks."""
    tps = gauge_tps
    is_gauge = tps > 0
    if tps == 0 and dt > 0:
        d_tokens = counter_delta(prev_counter, curr_counter)
        if d_tokens > 0:
            tps = d_tokens / dt
    if tps == 0 and lc_gauge > 0:
        tps = lc_gauge
        is_gauge = True
    if tps == 0 and dt > 0:
        d_lc = counter_delta(prev_lc_counter, curr_lc_counter)
        if d_lc > 0:
            tps = d_lc / dt
    if tps == 0:
        has_counter = (
            curr_counter > 0 or prev_counter > 0 or curr_lc_counter > 0 or prev_lc_counter > 0
        )
        has_prior_gauge = prev_gauge_tps > 0 or prev_lc_gauge > 0
        is_gauge = has_prior_gauge and not has_counter
    return tps, is_gauge


def _compute_spec_rates(
    delta: SpecLiveDelta,
    curr: MetricsSnapshot,
    curr_accepted: float,
    curr_drafted: float,
    curr_drafts: float,
    d_accepted: float,
    d_drafted: float,
    d_drafts: float,
    is_sglang: bool,
) -> None:
    """Populate cumulative and interval speculative rates on *delta*."""
    if is_sglang:
        delta.cumulative_acceptance_rate = curr.sglang_acceptance_rate
        delta.acceptance_rate = curr.sglang_acceptance_rate
        if curr.sglang_acceptance_rate is not None:
            delta.waste_ratio = 1.0 - curr.sglang_acceptance_rate
        delta.cumulative_acceptance_length = curr.sglang_acceptance_length
        delta.acceptance_length = curr.sglang_acceptance_length
        delta.spec_cap_length = curr.sglang_cap_length
        delta.spec_block_accept_length = curr.sglang_block_accept_length
        if curr.sglang_num_draft_tokens is not None:
            window = curr.sglang_num_draft_tokens - 1
            delta.cumulative_draft_window = window if window > 0 else None
            delta.draft_window = delta.cumulative_draft_window
            delta.num_spec_tokens = round(curr.sglang_num_draft_tokens)
        if curr.sglang_num_steps is not None:
            delta.spec_num_steps = round(curr.sglang_num_steps)
        return

    if curr_drafted > 0:
        delta.cumulative_acceptance_rate = curr_accepted / curr_drafted
    if curr_drafts > 0:
        delta.cumulative_acceptance_length = 1.0 + curr_accepted / curr_drafts
        delta.cumulative_draft_window = curr_drafted / curr_drafts
        delta.num_spec_tokens = round(curr_drafted / curr_drafts)
    if d_drafted > 0:
        delta.acceptance_rate = d_accepted / d_drafted
        delta.waste_ratio = 1.0 - delta.acceptance_rate
    if d_drafts > 0:
        delta.acceptance_length = 1.0 + d_accepted / d_drafts
        delta.draft_window = d_drafted / d_drafts


def compute_delta(prev: MetricsSnapshot, curr: MetricsSnapshot) -> SpecLiveDelta:
    """Compute a delta between two consecutive snapshots."""
    raw_dt = curr.timestamp - prev.timestamp
    dt = raw_dt if raw_dt > 0 else 0.0

    prev_accepted, prev_drafted, prev_drafts = _snapshot_spec_counters(prev)
    curr_accepted, curr_drafted, curr_drafts = _snapshot_spec_counters(curr)
    has_sglang_values = _has_sglang_gauges(curr)
    is_sglang = curr.sglang_spec_metrics_present or has_sglang_values
    # Never subtract unrelated engine counters across a backend switch; treat
    # the new backend snapshot as a fresh baseline instead.
    backend_switched = bool(
        prev.spec_backend and curr.spec_backend and prev.spec_backend != curr.spec_backend
    )

    if backend_switched:
        d_accepted = d_drafted = d_drafts = 0.0
    else:
        d_accepted = counter_delta(prev_accepted, curr_accepted)
        d_drafted = counter_delta(prev_drafted, curr_drafted)
        d_drafts = counter_delta(prev_drafts, curr_drafts)
    had_activity = has_sglang_values if is_sglang else d_drafted > 0 or d_accepted > 0
    tps_dt = 0.0 if backend_switched else dt

    gen_tps, gen_is_gauge = _resolve_tps(
        tps_dt,
        curr.generation_tps,
        prev.generation_tokens_total,
        curr.generation_tokens_total,
        curr.llamacpp_predicted_tokens_seconds,
        prev.llamacpp_predicted_tokens_total,
        curr.llamacpp_predicted_tokens_total,
        prev_gauge_tps=0.0 if backend_switched else prev.generation_tps,
        prev_lc_gauge=0.0 if backend_switched else prev.llamacpp_predicted_tokens_seconds,
    )
    prompt_tps_val, prompt_is_gauge = _resolve_tps(
        tps_dt,
        curr.prompt_tps,
        prev.prompt_tokens_total,
        curr.prompt_tokens_total,
        curr.llamacpp_prompt_tokens_seconds,
        prev.llamacpp_prompt_tokens_total,
        curr.llamacpp_prompt_tokens_total,
        prev_gauge_tps=0.0 if backend_switched else prev.prompt_tps,
        prev_lc_gauge=0.0 if backend_switched else prev.llamacpp_prompt_tokens_seconds,
    )

    running = curr.running_reqs
    waiting = curr.waiting_reqs
    if running == 0 and curr.llamacpp_requests_processing > 0:
        running = curr.llamacpp_requests_processing
    if waiting == 0 and curr.llamacpp_requests_deferred > 0:
        waiting = curr.llamacpp_requests_deferred

    if curr.kv_cache_usage is not None:
        cache_frac = curr.kv_cache_usage
    elif curr.gpu_cache_usage is not None:
        cache_frac = curr.gpu_cache_usage
    elif curr.llamacpp_kv_cache_usage_ratio is not None:
        cache_frac = curr.llamacpp_kv_cache_usage_ratio
    else:
        cache_frac = 0.0

    prefix_hit_rate = curr.prefix_cache_hit
    if prefix_hit_rate == 0 and curr.prefix_cache_queries > 0:
        prefix_hit_rate = curr.prefix_cache_hits / curr.prefix_cache_queries

    delta = SpecLiveDelta(
        elapsed_s=dt,
        had_activity=had_activity,
        delta_accepted=d_accepted,
        delta_drafted=d_drafted,
        delta_drafts=d_drafts,
        prompt_tps=prompt_tps_val,
        generation_tps=gen_tps,
        prompt_tps_is_gauge=prompt_is_gauge,
        generation_tps_is_gauge=gen_is_gauge,
        gpu_cache_pct=cache_frac * 100,
        running_reqs=int(running),
        waiting_reqs=int(waiting),
        prefix_cache_hit_pct=prefix_hit_rate * 100,
        per_position_rates=dict(curr.per_position_rates),
        total_accepted=int(curr_accepted),
        total_drafted=int(curr_drafted),
        total_drafts=int(curr_drafts),
        spec_method=curr.spec_method,
        model_names=set(curr.model_names),
        spec_backend=curr.spec_backend,
        telemetry_mode=(
            SpecTelemetryMode.SGLANG_GAUGES if is_sglang else SpecTelemetryMode.COUNTERS
        ),
    )
    _compute_spec_rates(
        delta,
        curr,
        curr_accepted,
        curr_drafted,
        curr_drafts,
        d_accepted,
        d_drafted,
        d_drafts,
        is_sglang,
    )
    delta.accepted_tps = d_accepted / dt if dt > 0 else 0.0
    delta.drafted_tps = d_drafted / dt if dt > 0 else 0.0
    return delta


def apply_rolling_rates(history: Sequence[SpecLiveDelta], window_s: float) -> None:
    """Pool the counter deltas of the most recent ``window_s`` seconds."""
    if not history:
        return
    latest = history[-1]
    if latest.telemetry_mode is not SpecTelemetryMode.COUNTERS:
        return
    target_backend = latest.spec_backend
    accepted = drafted = drafts = elapsed = 0.0
    for delta in reversed(history):
        if elapsed >= window_s:
            break
        if (
            delta.telemetry_mode is not SpecTelemetryMode.COUNTERS
            or delta.spec_backend != target_backend
        ):
            break
        accepted += delta.delta_accepted
        drafted += delta.delta_drafted
        drafts += delta.delta_drafts
        elapsed += delta.elapsed_s
    if drafted > 0:
        latest.rolling_acceptance_rate = accepted / drafted
    if drafts > 0:
        latest.rolling_acceptance_length = 1.0 + accepted / drafts
        latest.rolling_draft_window = drafted / drafts


def metrics_url_from_base(base_url: str) -> str:
    """Build the /metrics URL from a base URL."""
    return _metrics_url_from_base(base_url)


async def scrape_snapshot(
    client: httpx.AsyncClient,
    url: str,
    headers: Mapping[str, str],
) -> MetricsSnapshot | None:
    """Scrape metrics endpoint and return a snapshot, or None on failure."""
    try:
        resp = await client.get(url, headers=dict(headers), timeout=5.0)
        if resp.status_code != 200:
            return None
        return _parse_snapshot(resp.text)
    except Exception as exc:
        logger.debug("Scrape failed: %s", exc)
        return None


@dataclass
class ServerSpecInfo:
    """Information about speculative decoding gathered from server APIs."""

    spec_method: str | None = None
    draft_model_name: str | None = None
    target_model_name: str | None = None
    num_speculative_tokens: int | None = None


async def probe_server_spec_info(
    base_url: str,
    *,
    api_key: str | None = None,
    primary_model: str = "unknown",
) -> ServerSpecInfo:
    """Probe the inference server for speculative decoding configuration."""
    info = ServerSpecInfo()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
        session = _ProbeSession(client, "speculative config", timeout=5.0, log=logger)
        models_body = await _probe_json(
            session, _models_url_from_base(base_url), headers=headers, what="/v1/models"
        )
        model_ids = listed_model_ids(models_body)
        if model_ids:
            primary_norm = primary_model.lower().replace("/", "").replace("-", "")
            info.target_model_name = next(
                (
                    model_id
                    for model_id in model_ids
                    if primary_norm in model_id.lower().replace("/", "").replace("-", "")
                    or model_id.lower().replace("/", "").replace("-", "") in primary_norm
                ),
                model_ids[0],
            )

        version_body = await _probe_json(
            session, root_endpoint_url(base_url, "/version"), headers=headers, what="/version"
        )
        spec_cfg = version_body.get("speculative_config") if version_body else None
        if isinstance(spec_cfg, dict):
            method = spec_cfg.get("method")
            if isinstance(method, str):
                method_name = _canonical_spec_method(method)
                if method_name is not None:
                    info.spec_method = method_name
            draft = spec_cfg.get("model")
            if isinstance(draft, str) and draft:
                info.draft_model_name = draft
            nst = spec_cfg.get("num_speculative_tokens")
            if isinstance(nst, int):
                info.num_speculative_tokens = nst
            logger.info(
                "Detected spec config from /version: method=%s, draft=%s, k=%s",
                info.spec_method,
                info.draft_model_name,
                info.num_speculative_tokens,
            )

    return info
