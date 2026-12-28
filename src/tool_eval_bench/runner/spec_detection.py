"""Speculative decoding detection and Prometheus counters, independent of benchmarks."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum

from tool_eval_bench.domain.engines import (
    FLARE,
    LLAMACPP,
    SPEC_COUNTER_ORDER,
    SPLASH,
    VLLM,
    EngineProfile,
    metrics_namespace_present,
)
from tool_eval_bench.domain.measurement import MeasurementClient
from tool_eval_bench.utils.prometheus import (
    PrometheusMetrics,
    parse_labels,
    parse_prometheus_metrics,
    sum_metric_values,
)

_parse_labels = parse_labels

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prometheus metric parsing
# ---------------------------------------------------------------------------


@dataclass
class SpecDecodeCounters:
    """Snapshot of speculative decoding counters from Prometheus /metrics."""

    accepted_tokens: float = 0.0
    draft_tokens: float = 0.0
    num_drafts: float | None = None
    timestamp: float = 0.0

    @property
    def has_num_drafts(self) -> bool:
        """Whether the scrape exported a finite non-negative draft-step counter."""
        return self.num_drafts is not None

    @property
    def acceptance_rate(self) -> float | None:
        """Draft token acceptance rate (0.0–1.0)."""
        if self.draft_tokens > 0:
            return self.accepted_tokens / self.draft_tokens
        return None

    @property
    def acceptance_length(self) -> float | None:
        """Average output tokens per speculative step, including the verifier token."""
        if self.num_drafts is not None and self.num_drafts > 0:
            return 1.0 + self.accepted_tokens / self.num_drafts
        return None


def _counter_names(
    prefixes: tuple[str, ...],
    stem: str,
    suffixes: tuple[str, ...] = ("", "_total"),
) -> tuple[str, ...]:
    return tuple(f"{prefix}{stem}{suffix}" for prefix in prefixes for suffix in suffixes)


def _standard_spec_metric_names(
    prefixes: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    """Build standard ``spec_decode_num_*`` Prometheus counter names for *prefixes*."""
    return {
        "accepted_tokens": _counter_names(prefixes, "spec_decode_num_accepted_tokens"),
        "draft_tokens": _counter_names(prefixes, "spec_decode_num_draft_tokens"),
        "num_drafts": _counter_names(prefixes, "spec_decode_num_drafts"),
    }


_STANDARD_SPEC_PREFIXES = ("", "vllm:", "vllm_", "llamacpp:", "tensorfold:")

# vLLM metrics (both prefix variants) and current llama.cpp / TensorFold counters.
_PROM_METRIC_NAMES: dict[str, tuple[str, ...]] = _standard_spec_metric_names(
    _STANDARD_SPEC_PREFIXES
)

# Flare exposes cumulative speculative counters under its own ``flare_``
# namespace rather than the ``spec_decode_`` naming family.
_FLARE_PROM_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "accepted_tokens": ("flare_accepted_draft_tokens_total",),
    "draft_tokens": ("flare_verification_draft_tokens_total",),
    "num_drafts": ("flare_draft_request_rounds_total",),
}

# Splash renders its lifetime decode-batch draft counters under ``splash_``
# (server/metrics.py PROMETHEUS_SERIES). It exports no draft-cycle counter, so
# a Splash scrape never carries ``num_drafts``.
_SPLASH_PROM_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "accepted_tokens": ("splash_accepted_draft_tokens_total",),
    "draft_tokens": ("splash_drafted_tokens_total",),
}

# Engines whose speculative counters carry their own names instead of the
# ``spec_decode_`` family, in the order a mixed scrape is read.
_NAMESPACED_SPEC_METRICS: tuple[tuple[EngineProfile, dict[str, tuple[str, ...]]], ...] = (
    (FLARE, _FLARE_PROM_METRIC_NAMES),
    (SPLASH, _SPLASH_PROM_METRIC_NAMES),
)


def _sum_non_negative(metrics: PrometheusMetrics, names: tuple[str, ...]) -> float | None:
    filtered = {
        name: [(labels, val) for labels, val in metrics[name] if val >= 0]
        for name in names
        if name in metrics
    }
    return sum_metric_values(filtered, names)


def _has_namespaced_spec_counters(
    text: str,
    profile: EngineProfile | None = None,
    *,
    parsed: PrometheusMetrics | None = None,
) -> bool:
    """Whether *text* holds a finite counter sample of an engine-named family.

    *profile* restricts the check to that engine's family; ``None`` checks all.
    Finite, as ``parse_prometheus_spec_metrics`` reads them, so detection never
    names a family whose only samples the parser discards.
    """
    metrics = parse_prometheus_metrics(text) if parsed is None else parsed
    return any(
        metrics_namespace_present(text, owner) and _parse_counter_family(metrics, names)[1]
        for owner, names in _NAMESPACED_SPEC_METRICS
        if profile is None or owner is profile
    )


def _parse_counter_family(
    metrics: PrometheusMetrics, metric_names: dict[str, tuple[str, ...]]
) -> tuple[SpecDecodeCounters, bool]:
    counters = SpecDecodeCounters(timestamp=time.time())
    matched = False
    for field_name, names in metric_names.items():
        total = _sum_non_negative(metrics, names)
        if total is not None:
            matched = True
            setattr(counters, field_name, total)
    return counters, matched


def _has_spec_decode_sample_line(text: str) -> bool:
    """Whether *text* has a non-comment Prometheus sample whose name mentions ``spec_decode``."""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] == "#":
            continue
        name = line.split("{", 1)[0].split(None, 1)[0]
        if "spec_decode" in name:
            return True
    return False


def parse_prometheus_spec_metrics(
    text: str, *, parsed: PrometheusMetrics | None = None
) -> SpecDecodeCounters:
    """Parse speculative decoding counters from Prometheus text format.

    Works with vLLM, llama.cpp, TensorFold, Strata (``spec_decode_``
    counters), Flare (``flare_*`` draft counters) and Splash (``splash_*``
    draft counters, without a step count). Only one counter family is summed
    so a mixed scrape never double-counts.
    """
    metrics = parse_prometheus_metrics(text) if parsed is None else parsed
    counters, matched = _parse_counter_family(metrics, _PROM_METRIC_NAMES)
    if matched:
        return counters
    for owner, names in _NAMESPACED_SPEC_METRICS:
        if metrics_namespace_present(text, owner):
            owned, owned_matched = _parse_counter_family(metrics, names)
            if owned_matched:
                return owned
    return counters


# ---------------------------------------------------------------------------
# Speculative method labels
# ---------------------------------------------------------------------------

# These are the method values accepted by current vLLM's SpeculativeConfig.
# Method detection only trusts an explicit method/config label.  Generic
# ``spec_decode_*`` counters prove that speculation is active, not whether it
# uses a draft model, MTP, EAGLE, or another proposer.
_SUPPORTED_SPEC_METHODS = frozenset(
    {
        "draft_model",
        "eagle",
        "eagle3",
        "extract_hidden_states",
        "mtp",
        "ngram",
        "ngram_gpu",
        "medusa",
        "mlp_speculator",
        "suffix",
        "dflash",
        "dspark",
        "custom_class",
    }
)

# ``method`` is generic enough to mean something else on an unrelated metric,
# so it only counts on a speculative series. The longer names are unambiguous.
_SPEC_SERIES_METHOD_LABELS = ("spec_method", "speculative_method", "method")
_ANY_SERIES_METHOD_LABELS = ("spec_method", "speculative_method")
_FLARE_SPEC_METRICS = frozenset(
    name for names in _FLARE_PROM_METRIC_NAMES.values() for name in names
)


def _canonical_spec_method(value: str) -> str | None:
    """Return a supported method name, preserving explicit variants."""
    method = value.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "draft": "draft_model",
        "draftmodel": "draft_model",
        "standalone": "draft_model",
        "draft_flash": "dflash",
        "multi_token_prediction": "mtp",
        "nextn": "mtp",
        "prompt_lookup": "ngram",
        "ngram_gpu": "ngram_gpu",
        "custom": "custom_class",
    }
    method = aliases.get(method, method)
    if method in _SUPPORTED_SPEC_METHODS:
        return method

    # Parallel drafting and batch-size schedules are config variants, not
    # separate upstream methods.  Keep an explicit suffix visible when a
    # provider chooses to expose it in a label.
    for suffix in ("_parallel", "_dynamic"):
        base = method.removesuffix(suffix)
        if base in _SUPPORTED_SPEC_METHODS:
            return method
    return None


def canonical_spec_method_hint(value: str) -> str | None:
    """The method name to report and store for a ``--spec-method`` value.

    Aliases such as ``draft``, ``standalone``, and ``nextn`` become
    ``draft_model`` and ``mtp``, so spec-bench, spec-live, and stored rows use
    one name per method. Returns None for ``auto`` (or an empty value).
    """
    if value in ("auto", ""):
        return None
    return _canonical_spec_method(value) or value


def _detect_spec_method(
    text: str,
    profile: EngineProfile | None = None,
    *,
    parsed: PrometheusMetrics | None = None,
) -> str:
    """Detect a method only when a sample carries an explicit method label.

    No vLLM, SGLang, or llama.cpp exporter puts a method label on its
    speculative series, so for them this returns ``unknown``. Only a label
    whose name says it holds the method counts. A model name, a path, or HELP
    text that happens to contain ``eagle`` or ``mtp`` says nothing about how
    the server drafts.

    When no label names a method, *profile*'s ``fixed_spec_method`` does.
    Detection and spec-live both resolve through here so they cannot disagree.
    """
    metrics = parse_prometheus_metrics(text) if parsed is None else parsed
    method = _labelled_spec_method(metrics)
    if method == "unknown" and profile is not None and profile.fixed_spec_method:
        return profile.fixed_spec_method
    return method


def _labelled_spec_method(metrics: PrometheusMetrics) -> str:
    for raw_name, samples in metrics.items():
        name = raw_name.lower()
        is_spec_series = (
            "spec_decode" in name
            or name.startswith("sglang:spec_")
            or name.startswith("flare_speculative_")
            or name in _FLARE_SPEC_METRICS
        )
        label_names = _SPEC_SERIES_METHOD_LABELS if is_spec_series else _ANY_SERIES_METHOD_LABELS
        for labels, _ in samples:
            for label_name in label_names:
                value = labels.get(label_name)
                if value is None:
                    continue
                method = _canonical_spec_method(value)
                if method is not None:
                    return method
    return "unknown"


async def scrape_spec_metrics(
    client: MeasurementClient,
    base_url: str,
    api_key: str | None = None,
    metrics_url: str | None = None,
) -> SpecDecodeCounters | None:
    """Scrape speculative decoding counters from /metrics endpoint.

    Returns None if the endpoint is unavailable or doesn't contain
    spec decode metrics.
    """
    try:
        measurement = client
        resp = await measurement.metrics(metrics_url=metrics_url)
        if resp.status_code != 200:
            return None
        counters = parse_prometheus_spec_metrics(resp.text)
        # Only return if at least one spec decode counter is non-zero
        # (meaning spec decode is actually active on the server)
        if counters.draft_tokens > 0 or counters.accepted_tokens > 0:
            return counters
        # Also return if counters are all zero but the metric names are present
        # (server has spec decode but hasn't processed any requests yet)
        if _has_spec_decode_sample_line(resp.text) or _has_namespaced_spec_counters(resp.text):
            return counters
        return None
    except Exception as exc:
        logger.debug("Could not scrape /metrics: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Spec decode detection
# ---------------------------------------------------------------------------


class SpecSourceMode(Enum):
    """Highest-precedence source observed or detected for spec-decode metrics."""

    NONE = "none"
    PROMETHEUS = "prometheus"
    TIMINGS = "timings"
    RESPONSE = "response"


_SOURCE_MODE_RANK: dict[SpecSourceMode, int] = {
    SpecSourceMode.NONE: 0,
    SpecSourceMode.PROMETHEUS: 1,
    SpecSourceMode.TIMINGS: 2,
    SpecSourceMode.RESPONSE: 3,
}


@dataclass(init=False)
class SpecDecodeInfo:
    """Information about the server's speculative decoding configuration."""

    active: bool = False
    method: str = "unknown"  # mtp, draft_model, ngram, eagle, unknown
    detail: str = ""
    # Display name of the engine whose counter rules detection applied, or
    # None when no engine-specific rule matched. Log hints name it.
    engine_name: str | None = None
    source_mode: SpecSourceMode = SpecSourceMode.NONE
    _has_prometheus: bool = field(default=False, repr=False)
    _has_per_request_timings: bool = field(default=False, repr=False)

    def __init__(
        self,
        active: bool = False,
        method: str = "unknown",
        has_prometheus: bool = False,
        has_per_request_timings: bool = False,
        has_per_request_metrics: bool = False,
        detail: str = "",
        engine_name: str | None = None,
        source_mode: SpecSourceMode = SpecSourceMode.NONE,
    ) -> None:
        self.active = active
        self.method = method
        self.detail = detail
        self.engine_name = engine_name
        self.source_mode = source_mode
        self._has_prometheus = bool(has_prometheus) or source_mode is SpecSourceMode.PROMETHEUS
        self._has_per_request_timings = (
            bool(has_per_request_timings) or source_mode is SpecSourceMode.TIMINGS
        )
        if has_per_request_metrics:
            self._promote_source(SpecSourceMode.RESPONSE)
        if self._has_per_request_timings:
            self._promote_source(SpecSourceMode.TIMINGS)
        if self._has_prometheus:
            self._promote_source(SpecSourceMode.PROMETHEUS)

    def _promote_source(self, mode: SpecSourceMode) -> bool:
        if _SOURCE_MODE_RANK[mode] > _SOURCE_MODE_RANK[self.source_mode]:
            self.source_mode = mode
            return True
        return False

    @property
    def has_prometheus(self) -> bool:
        """Whether Prometheus speculative counters were detected on /metrics."""
        return self._has_prometheus

    @has_prometheus.setter
    def has_prometheus(self, value: bool) -> None:
        enabled = bool(value)
        self._has_prometheus = enabled
        if enabled:
            self._promote_source(SpecSourceMode.PROMETHEUS)
        elif self.source_mode is SpecSourceMode.PROMETHEUS:
            self.source_mode = (
                SpecSourceMode.TIMINGS if self._has_per_request_timings else SpecSourceMode.NONE
            )

    @property
    def has_per_request_timings(self) -> bool:
        """Whether the engine reports draft counts in timings (absent ``draft_n`` means zero)."""
        return self._has_per_request_timings

    @has_per_request_timings.setter
    def has_per_request_timings(self, value: bool) -> None:
        enabled = bool(value)
        self._has_per_request_timings = enabled
        if enabled:
            self._promote_source(SpecSourceMode.TIMINGS)
        elif self.source_mode is SpecSourceMode.TIMINGS:
            self.source_mode = (
                SpecSourceMode.PROMETHEUS if self._has_prometheus else SpecSourceMode.NONE
            )

    @property
    def has_per_request_metrics(self) -> bool:
        """Whether responses carry exact per-request spec-decode metrics."""
        return self.source_mode is SpecSourceMode.RESPONSE

    @has_per_request_metrics.setter
    def has_per_request_metrics(self, value: bool) -> None:
        if value:
            self._promote_source(SpecSourceMode.RESPONSE)
        elif self.source_mode is SpecSourceMode.RESPONSE:
            if self._has_per_request_timings:
                self.source_mode = SpecSourceMode.TIMINGS
            elif self._has_prometheus:
                self.source_mode = SpecSourceMode.PROMETHEUS
            else:
                self.source_mode = SpecSourceMode.NONE

    def record_per_request_source(
        self,
        source: SpecSourceMode,
        *,
        observed_drafts: bool = False,
    ) -> bool:
        """Record an observed per-request speculative metrics source.

        Promotes ``source_mode`` monotonically (``NONE < PROMETHEUS < TIMINGS <
        RESPONSE``) without clearing ``has_prometheus`` or changing
        ``has_per_request_timings`` (which encodes ``absent_draft_n_is_zero``).
        Sets ``active = True`` only when *observed_drafts* is True.

        Returns True when ``source_mode`` or ``active`` changed.
        """
        if source not in (SpecSourceMode.TIMINGS, SpecSourceMode.RESPONSE):
            raise ValueError(f"Expected a per-request SpecSourceMode, got {source!r}")
        changed = self._promote_source(source)
        if observed_drafts and not self.active:
            self.active = True
            changed = True
        return changed


async def detect_spec_decoding(
    client: MeasurementClient,
    base_url: str,
    api_key: str | None = None,
    backend_hint: str = "auto",
    metrics_url: str | None = None,
) -> SpecDecodeInfo:
    """Probe whether speculative decoding is active on the server.

    Detection strategy:
    1. Check /metrics for spec_decode counters (vLLM / SGLang)
    2. Check /metrics for llamacpp: prefix (llama.cpp — per-request timings)
    3. Accept user hint via backend_hint
    """
    info = SpecDecodeInfo()

    # Try Prometheus endpoint
    try:
        measurement = client
        resp = await measurement.metrics(metrics_url=metrics_url)
        if resp.status_code == 200:
            text = resp.text
            parsed = parse_prometheus_metrics(text)

            # vLLM, Flare, Splash, and compatible exporters: look for spec counters.
            if _has_spec_decode_sample_line(text) or _has_namespaced_spec_counters(
                text, parsed=parsed
            ):
                info.active = True
                info.has_prometheus = True
                info.detail = "Detected via Prometheus /metrics (spec_decode counters present)"

                # Only trust an explicit method token. Generic counters prove
                # activity, but do not identify the configured proposer.
                # Namespaces are matched at line start so a label value such
                # as model_name="acme/strata:7b" does not name the engine.
                # Every engine in SPEC_COUNTER_ORDER renders its counters
                # whether or not it drafts, so only drafted tokens prove activity.
                _, has_standard_counters = _parse_counter_family(parsed, _PROM_METRIC_NAMES)
                namespaced = {owner for owner, _ in _NAMESPACED_SPEC_METRICS}
                # parse_prometheus_spec_metrics reads an engine-named family only
                # when no spec_decode_ family is present. The rules applied here
                # must belong to the family it reads, so a load-only namespace
                # (llamacpp:, strata:) never claims another engine's counters.
                reads_namespaced = not has_standard_counters and _has_namespaced_spec_counters(
                    text, parsed=parsed
                )
                for profile in SPEC_COUNTER_ORDER:
                    if profile in namespaced:
                        if not reads_namespaced or not _has_namespaced_spec_counters(
                            text, profile, parsed=parsed
                        ):
                            continue
                    elif reads_namespaced:
                        continue
                    if metrics_namespace_present(text, profile):
                        info.active = (
                            parse_prometheus_spec_metrics(text, parsed=parsed).draft_tokens > 0
                        )
                        info.has_per_request_timings = profile.absent_draft_n_is_zero
                        info.method = _detect_spec_method(text, profile, parsed=parsed)
                        info.detail = profile.spec_counter_detail or info.detail
                        info.engine_name = profile.display_name
                        break
                else:
                    # vLLM only exports spec_decode_* when speculation is configured,
                    # so zero-count vllm:/vllm_ series stay active; unprefixed
                    # exporters require positive drafted tokens to prove activity.
                    # Scan the raw text: the parser drops NaN samples, so a
                    # vllm_ family whose values are all NaN has no parsed name.
                    has_vllm_prefix = metrics_namespace_present(text, VLLM) or bool(
                        re.search(r"^vllm_spec_decode_", text, re.MULTILINE)
                    )
                    if not has_vllm_prefix:
                        info.active = (
                            parse_prometheus_spec_metrics(text, parsed=parsed).draft_tokens > 0
                        )
                    info.method = _detect_spec_method(text, parsed=parsed)

            # llama.cpp: no spec_decode counters, but we can detect the backend
            # and know that draft stats will come from per-request timings.
            # Anchored like the check above, so "llamacpp:" inside a label
            # value or HELP text does not make another server llama.cpp.
            elif metrics_namespace_present(text, LLAMACPP):
                info.has_per_request_timings = True
                info.engine_name = LLAMACPP.display_name
                info.detail = (
                    "llama.cpp detected — spec decode metrics available "
                    "via per-request timings (draft_n/draft_n_accepted)"
                )
                # Don't set active=True yet — we'll confirm per-request
    except Exception as exc:
        logger.debug("Spec decode detection probe failed: %s", exc)

    # Accept user hint
    if backend_hint not in ("auto", ""):
        canonical = _canonical_spec_method(backend_hint)
        if canonical is not None:
            info.method = canonical
            if not info.active:
                info.active = True
                # Preserve engine-specific detail when per-request timings were
                # already identified (e.g. llama.cpp/Splash) instead of overwriting it.
                if info.has_per_request_timings and info.detail:
                    info.detail = f"{info.detail} (assumed active via --spec-method={backend_hint})"
                else:
                    info.detail = f"Assumed active via --spec-method={backend_hint}"

    return info
