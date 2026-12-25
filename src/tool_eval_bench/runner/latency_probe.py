"""Multi-stage latency, telemetry honesty, and KV prefix-cache probe."""

from __future__ import annotations

import math
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from tool_eval_bench.domain.filler import FILLER_PARAGRAPHS
from tool_eval_bench.domain.measurement import MeasurementClient, MeasurementClientFactory
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.runner.throughput import (
    ThroughputSample,
    TokenizerConfig,
    _stream_one,
    percentile,
)
from tool_eval_bench.runner.throughput_prompt import _with_request_nonce

_CHARS_PER_TOKEN = 4
_CACHE_PRIME_TARGET_TOKENS = 1792
_BLOCK_PROBE_PREFIX_TOKENS = (297, 533, 847, 1169)
_FULL_UNCACHED_FRESH_TOKENS = (384, 768, 1280)
_FULL_CACHED_GRID: tuple[tuple[int, int], ...] = (
    (800, 16),
    (800, 384),
    (1792, 384),
    (1792, 768),
)
_WLS_TERM_NAMES = ("fixed", "cached", "fresh", "fresh_x_cached")
_MIN_WLS_WEIGHT_LATENCY_S = 1e-3
_NUMERICAL_ZERO_CONTRIBUTION_S = 1e-12


class ProbeMode(Enum):
    """Execution depth for the multi-stage latency and cache probe."""

    QUICK = "quick"
    STANDARD = "standard"
    FULL = "full"

    @classmethod
    def from_flags(cls, *, quick: bool = False, full: bool = False) -> ProbeMode:
        """Derive a validated probe mode from mutually exclusive quick/full flags."""
        if quick and full:
            raise ValueError("quick and full cannot both be True")
        if quick:
            return cls.QUICK
        if full:
            return cls.FULL
        return cls.STANDARD


@dataclass(frozen=True)
class ApiTelemetryCheck:
    """Stage 1 outcome: streaming API usage, timing, and chunking honesty."""

    usage_present: bool = False
    cached_tokens_reported: bool = False
    reasoning_tokens_reported: bool = False
    timings_present: bool = False
    stream_buffered: bool = False
    bursty_chunks: bool = False
    visible_chunks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 1 telemetry check fields for JSON output."""
        payload: dict[str, Any] = {
            "usage_present": self.usage_present,
            "cached_tokens_reported": self.cached_tokens_reported,
            "reasoning_tokens_reported": self.reasoning_tokens_reported,
            "timings_present": self.timings_present,
            "stream_buffered": self.stream_buffered,
            "bursty_chunks": self.bursty_chunks,
            "visible_chunks": self.visible_chunks,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
        }
        if self.cached_tokens is not None:
            payload["cached_tokens"] = self.cached_tokens
        if self.reasoning_tokens is not None:
            payload["reasoning_tokens"] = self.reasoning_tokens
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class IdleBaseline:
    """Stage 2 outcome: repeated uncached short-prompt TTFT baseline."""

    requests: int = 0
    successful_requests: int = 0
    median_ttft_ms: float = 0.0
    p90_ttft_ms: float = 0.0
    min_ttft_ms: float = 0.0
    max_ttft_ms: float = 0.0
    ttft_samples_ms: tuple[float, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 2 idle baseline metrics for JSON output."""
        payload: dict[str, Any] = {
            "requests": self.requests,
            "successful_requests": self.successful_requests,
            "median_ttft_ms": self.median_ttft_ms,
            "p90_ttft_ms": self.p90_ttft_ms,
            "min_ttft_ms": self.min_ttft_ms,
            "max_ttft_ms": self.max_ttft_ms,
            "ttft_samples_ms": list(self.ttft_samples_ms),
        }
        if self.errors:
            payload["errors"] = list(self.errors)
        return payload


@dataclass(frozen=True)
class CacheRestoreResult:
    """Stage 3 outcome: prefix-cache restoration and inferred KV block size."""

    prompt_tokens: int = 0
    cold_ttft_ms: float = 0.0
    cached_ttft_ms: float = 0.0
    cached_ttft_samples_ms: tuple[float, ...] = ()
    speedup_ratio: float | None = None
    cold_cached_tokens: int | None = None
    hit_cached_tokens: int | None = None
    cache_hit_rate: float | None = None
    kv_block_size: int | None = None
    block_probe_cached_tokens: tuple[int, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 3 prefix-cache restoration results for JSON output."""
        payload: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "cold_ttft_ms": self.cold_ttft_ms,
            "cached_ttft_ms": self.cached_ttft_ms,
            "cached_ttft_samples_ms": list(self.cached_ttft_samples_ms),
            "speedup_ratio": self.speedup_ratio,
            "cold_cached_tokens": self.cold_cached_tokens,
            "hit_cached_tokens": self.hit_cached_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "kv_block_size": self.kv_block_size,
        }
        if self.block_probe_cached_tokens:
            payload["block_probe_cached_tokens"] = list(self.block_probe_cached_tokens)
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class LatencyModelFit:
    """Stage 4 WLS regression fit ``first_output = fixed + a*cached + b*fresh + c*fresh*cached``."""

    fixed_s: float
    cached_s_per_token: float = 0.0
    fresh_s_per_token: float = 0.0
    interaction_s_per_token2: float = 0.0
    active_terms: tuple[str, ...] = ("fixed",)
    r_squared: float | None = None
    sample_count: int = 0
    se_by_term: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage 4 WLS model fit parameters for JSON output."""
        return {
            "fixed_s": self.fixed_s,
            "cached_s_per_token": self.cached_s_per_token,
            "fresh_s_per_token": self.fresh_s_per_token,
            "interaction_s_per_token2": self.interaction_s_per_token2,
            "active_terms": list(self.active_terms),
            "r_squared": self.r_squared,
            "sample_count": self.sample_count,
            "se_by_term": dict(self.se_by_term),
        }


@dataclass(frozen=True)
class LatencyProbeReport:
    """Complete report from ``run_latency_probe`` across all executed stages."""

    model: str
    base_url: str
    quick: bool
    full: bool
    telemetry: ApiTelemetryCheck
    idle_baseline: IdleBaseline
    cache_restore: CacheRestoreResult
    latency_model: LatencyModelFit | None = None
    passed: bool = True
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete latency probe report with redacted URLs."""
        return {
            "model": self.model,
            "base_url": redact_url(self.base_url),
            "quick": self.quick,
            "full": self.full,
            "passed": self.passed,
            "warnings": list(self.warnings),
            "telemetry": self.telemetry.to_dict(),
            "idle_baseline": self.idle_baseline.to_dict(),
            "cache_restore": self.cache_restore.to_dict(),
            "latency_model": (
                self.latency_model.to_dict() if self.latency_model is not None else None
            ),
        }


def _build_filler_text(target_tokens: int) -> str:
    """Build realistic prose of approximately *target_tokens* from domain filler."""
    target_chars = max(1, target_tokens * _CHARS_PER_TOKEN)
    unit = "\n\n".join(FILLER_PARAGRAPHS) + "\n\n"
    reps = max(1, target_chars // len(unit) + 1)
    pool = unit * reps
    if len(pool) <= target_chars:
        return pool
    cut = pool.rfind(" ", 0, target_chars)
    return pool[: cut if cut > 0 else target_chars]


def _slice_prefix_for_tokens(prefix_text: str, target_tokens: int) -> str:
    """Return a clean word-aligned slice of *prefix_text* targeting *target_tokens*."""
    target_chars = target_tokens * _CHARS_PER_TOKEN
    if target_chars >= len(prefix_text):
        return prefix_text
    cut = prefix_text.rfind(" ", 0, target_chars)
    return prefix_text[: cut if cut > 0 else target_chars]


def _completion_headers(
    api_key: str | None, headers: Mapping[str, str] | None
) -> dict[str, str] | None:
    if headers is None:
        return None
    merged: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        merged["Authorization"] = f"Bearer {api_key}"
    for key, value in headers.items():
        for existing in [k for k in merged if k.lower() == key.lower()]:
            del merged[existing]
        merged[key] = value
    return merged


def _invert_matrix(matrix: list[list[float]]) -> list[list[float]] | None:
    """Invert a small square matrix via Gauss-Jordan elimination, or return None if singular."""
    size = len(matrix)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(size)] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot_row = max(range(col, size), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) <= 1e-12:
            return None
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        diag = aug[col][col]
        for j in range(2 * size):
            aug[col][j] /= diag
        for r in range(size):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(2 * size):
                    aug[r][j] -= factor * aug[col][j]
    return [row[size:] for row in aug]


def fit_latency_model_wls(
    observations: Sequence[tuple[int, int, float]],
) -> LatencyModelFit | None:
    """Fit ``first_output = fixed + a*cached + b*fresh + c*fresh*cached`` via WLS.

    Uses inverse-squared latency weights ``1 / max(y, 1ms)^2`` and performs
    backward elimination of negative or statistically weak (``< 2*SE``) terms
    while always retaining ``fixed``.
    """
    valid = [
        (max(0, int(cached)), max(0, int(fresh)), float(sec))
        for cached, fresh, sec in observations
        if math.isfinite(sec) and sec >= 0.0
    ]
    if not valid:
        return None

    n = len(valid)
    ys = [y for _, _, y in valid]
    weights = [1.0 / (max(y, _MIN_WLS_WEIGHT_LATENCY_S) ** 2) for y in ys]
    raw_cols = [
        [1.0 for _ in valid],
        [float(cached) for cached, _, _ in valid],
        [float(fresh) for _, fresh, _ in valid],
        [float(cached * fresh) for cached, fresh, _ in valid],
    ]

    active = [0, 1, 2, 3]
    while True:
        p = len(active)
        if n <= p and p > 1:
            active.pop()
            continue

        scales: dict[int, float] = {}
        zero_col: int | None = None
        for idx in active:
            if idx == 0:
                scales[idx] = 1.0
            else:
                col_scale = max(abs(v) for v in raw_cols[idx])
                if col_scale <= 0.0:
                    zero_col = idx
                scales[idx] = col_scale
        if zero_col is not None:
            active.remove(zero_col)
            continue

        design = [[raw_cols[idx][i] / scales[idx] for idx in active] for i in range(n)]
        xtwx = [[0.0] * p for _ in range(p)]
        xtwy = [0.0] * p
        for i in range(n):
            wi = weights[i]
            xi = design[i]
            yi = ys[i]
            for a in range(p):
                wia = wi * xi[a]
                xtwy[a] += wia * yi
                for b in range(p):
                    xtwx[a][b] += wia * xi[b]

        inv_xtwx = _invert_matrix(xtwx)
        if inv_xtwx is None:
            if p > 1:
                active.pop()
                continue
            return None

        beta_scaled = [sum(inv_xtwx[a][b] * xtwy[b] for b in range(p)) for a in range(p)]
        rss = 0.0
        for i in range(n):
            pred = sum(design[i][a] * beta_scaled[a] for a in range(p))
            err = ys[i] - pred
            rss += weights[i] * err * err

        dof = max(n - p, 1)
        sigma2 = rss / dof
        betas = {active[a]: beta_scaled[a] / scales[active[a]] for a in range(p)}
        betas_s = {active[a]: beta_scaled[a] for a in range(p)}
        ses = {
            active[a]: math.sqrt(max(0.0, sigma2 * inv_xtwx[a][a])) / scales[active[a]]
            for a in range(p)
        }

        drop_idx: int | None = None
        worst_t = math.inf
        for idx in active:
            if idx == 0:
                continue
            coef = betas[idx]
            se = ses[idx]
            contrib = betas_s[idx]
            if contrib <= _NUMERICAL_ZERO_CONTRIBUTION_S or coef <= 0.0 or coef < 2.0 * se:
                if coef <= 0.0 or contrib <= _NUMERICAL_ZERO_CONTRIBUTION_S:
                    t_stat = -math.inf
                elif se > 0.0:
                    t_stat = coef / se
                else:
                    t_stat = math.inf
                if t_stat < worst_t:
                    worst_t = t_stat
                    drop_idx = idx

        if drop_idx is not None:
            active.remove(drop_idx)
            continue

        total_w = sum(weights)
        w_mean = sum(weights[i] * ys[i] for i in range(n)) / total_w if total_w > 0 else 0.0
        tss = sum(weights[i] * ((ys[i] - w_mean) ** 2) for i in range(n))
        r_squared = max(0.0, 1.0 - (rss / tss)) if tss > 0 else 1.0

        return LatencyModelFit(
            fixed_s=max(0.0, betas.get(0, 0.0)),
            cached_s_per_token=betas.get(1, 0.0),
            fresh_s_per_token=betas.get(2, 0.0),
            interaction_s_per_token2=betas.get(3, 0.0),
            active_terms=tuple(_WLS_TERM_NAMES[idx] for idx in active),
            r_squared=r_squared,
            sample_count=n,
            se_by_term={_WLS_TERM_NAMES[idx]: ses[idx] for idx in active},
        )


def _sample_stage4_point(
    sample: ThroughputSample,
    *,
    expected_cached: int,
    expected_fresh: int,
) -> tuple[int, int, float] | None:
    if sample.error is not None or not math.isfinite(sample.ttft_ms) or sample.ttft_ms < 0.0:
        return None
    if sample.cached_tokens is not None:
        cached = sample.cached_tokens
        total_pp = sample.pp_tokens if sample.pp_tokens > 0 else (cached + expected_fresh)
        fresh = max(0, total_pp - cached)
    else:
        cached = min(expected_cached, sample.pp_tokens) if sample.pp_tokens > 0 else expected_cached
        fresh = max(0, sample.pp_tokens - cached) if sample.pp_tokens > 0 else expected_fresh
    return (cached, fresh, sample.ttft_ms / 1000.0)


async def _run_stage1_telemetry(
    client: MeasurementClient,
    base_url: str,
    model: str,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
) -> ApiTelemetryCheck:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Count from 1 to 24 separated by spaces."}
    ]
    sample = await _stream_one(
        client,
        base_url,
        model,
        messages,
        32,
        api_key,
        tok_cfg,
        _include_token_ids=False,
        temperature=0.0,
    )
    if sample.error is not None:
        return ApiTelemetryCheck(error=redact_urls(sample.error), total_ms=sample.total_ms)
    bursty = sample.stream_buffered or (
        sample.tg_tokens > 4
        and (sample.visible_chunks <= 1 or (sample.tg_tokens / max(sample.visible_chunks, 1)) > 2.0)
    )
    return ApiTelemetryCheck(
        usage_present=sample.usage_present,
        cached_tokens_reported=sample.cached_tokens is not None,
        reasoning_tokens_reported=sample.reasoning_tokens is not None,
        timings_present=sample.timings_present,
        stream_buffered=sample.stream_buffered,
        bursty_chunks=bursty,
        visible_chunks=sample.visible_chunks,
        prompt_tokens=sample.pp_tokens,
        completion_tokens=sample.tg_tokens,
        cached_tokens=sample.cached_tokens,
        reasoning_tokens=sample.reasoning_tokens,
        ttft_ms=sample.ttft_ms,
        total_ms=sample.total_ms,
    )


async def _run_stage2_idle_baseline(
    client: MeasurementClient,
    base_url: str,
    model: str,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
    *,
    count: int,
    stage4_points: list[tuple[int, int, float]] | None,
) -> IdleBaseline:
    ttfts: list[float] = []
    errors: list[str] = []
    for idx in range(count):
        msgs = _with_request_nonce(
            [{"role": "user", "content": f"Reply with the single word: ready ({idx})."}]
        )
        sample = await _stream_one(
            client,
            base_url,
            model,
            msgs,
            4,
            api_key,
            tok_cfg,
            _include_token_ids=False,
            temperature=0.0,
        )
        if sample.error is not None:
            errors.append(redact_urls(sample.error))
            continue
        ttfts.append(sample.ttft_ms)
        if (
            stage4_points is not None
            and (pt := _sample_stage4_point(sample, expected_cached=0, expected_fresh=16))
            is not None
        ):
            stage4_points.append(pt)

    return IdleBaseline(
        requests=count,
        successful_requests=len(ttfts),
        median_ttft_ms=percentile(ttfts, 50.0) if ttfts else 0.0,
        p90_ttft_ms=percentile(ttfts, 90.0) if ttfts else 0.0,
        min_ttft_ms=min(ttfts) if ttfts else 0.0,
        max_ttft_ms=max(ttfts) if ttfts else 0.0,
        ttft_samples_ms=tuple(ttfts),
        errors=tuple(errors),
    )


async def _run_stage3_cache_restore(
    client: MeasurementClient,
    base_url: str,
    model: str,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
    *,
    mode: ProbeMode,
    stage4_points: list[tuple[int, int, float]] | None,
) -> tuple[CacheRestoreResult, str | None]:
    nonce = secrets.token_hex(6)
    prefix_text = f"[cache-probe:{nonce}] " + _build_filler_text(_CACHE_PRIME_TARGET_TOKENS)
    prime_messages: list[dict[str, Any]] = [
        {"role": "system", "content": prefix_text},
        {"role": "user", "content": "Acknowledge with OK."},
    ]

    cold_sample = await _stream_one(
        client,
        base_url,
        model,
        prime_messages,
        4,
        api_key,
        tok_cfg,
        _include_token_ids=False,
        temperature=0.0,
    )
    if cold_sample.error is not None:
        return (
            CacheRestoreResult(error=redact_urls(cold_sample.error)),
            None,
        )

    prompt_tokens = cold_sample.pp_tokens
    cold_ttft_ms = cold_sample.ttft_ms
    if (
        stage4_points is not None
        and (
            pt := _sample_stage4_point(
                cold_sample,
                expected_cached=0,
                expected_fresh=prompt_tokens or _CACHE_PRIME_TARGET_TOKENS,
            )
        )
        is not None
    ):
        stage4_points.append(pt)

    hit_ttfts: list[float] = []
    hit_cached_values: list[int] = []
    hit_errors: list[str] = []
    for _ in range(3):
        hit_sample = await _stream_one(
            client,
            base_url,
            model,
            prime_messages,
            4,
            api_key,
            tok_cfg,
            _include_token_ids=False,
            temperature=0.0,
        )
        if hit_sample.error is not None:
            hit_errors.append(redact_urls(hit_sample.error))
            continue
        hit_ttfts.append(hit_sample.ttft_ms)
        if hit_sample.cached_tokens is not None:
            hit_cached_values.append(hit_sample.cached_tokens)
        est_cached = max(0, (prompt_tokens or _CACHE_PRIME_TARGET_TOKENS) - 16)
        if (
            stage4_points is not None
            and (
                pt := _sample_stage4_point(
                    hit_sample,
                    expected_cached=est_cached,
                    expected_fresh=16,
                )
            )
            is not None
        ):
            stage4_points.append(pt)

    if not hit_ttfts:
        return (
            CacheRestoreResult(
                prompt_tokens=prompt_tokens,
                cold_ttft_ms=cold_ttft_ms,
                cold_cached_tokens=cold_sample.cached_tokens,
                error=hit_errors[0] if hit_errors else "Cache repeat hits failed.",
            ),
            None,
        )

    cached_ttft_ms = percentile(hit_ttfts, 50.0)
    speedup_ratio = (
        cold_ttft_ms / cached_ttft_ms if cold_ttft_ms > 0.0 and cached_ttft_ms > 0.0 else None
    )
    hit_cached_tokens = (
        int(round(percentile([float(v) for v in hit_cached_values], 50.0)))
        if hit_cached_values
        else None
    )
    cache_hit_rate = (
        min(1.0, max(0.0, hit_cached_tokens / prompt_tokens))
        if hit_cached_tokens is not None and prompt_tokens > 0
        else None
    )

    block_cached: list[int] = []
    kv_block_size: int | None = None
    if mode is not ProbeMode.QUICK and hit_cached_tokens is not None and hit_cached_tokens > 0:
        for step_idx, prefix_tokens in enumerate(_BLOCK_PROBE_PREFIX_TOKENS, 1):
            sliced = _slice_prefix_for_tokens(prefix_text, prefix_tokens)
            block_msgs: list[dict[str, Any]] = [
                {"role": "system", "content": sliced},
                {"role": "user", "content": f"Block probe {step_idx}: reply OK."},
            ]
            block_sample = await _stream_one(
                client,
                base_url,
                model,
                block_msgs,
                4,
                api_key,
                tok_cfg,
                _include_token_ids=False,
                temperature=0.0,
            )
            if block_sample.error is not None:
                continue
            if block_sample.cached_tokens is not None and block_sample.cached_tokens > 0:
                block_cached.append(block_sample.cached_tokens)
            if (
                stage4_points is not None
                and (
                    pt := _sample_stage4_point(
                        block_sample,
                        expected_cached=prefix_tokens,
                        expected_fresh=12,
                    )
                )
                is not None
            ):
                stage4_points.append(pt)

        distinct_positive = sorted({c for c in block_cached if c > 0})
        if len(distinct_positive) >= 2:
            kv_block_size = math.gcd(*distinct_positive)

    return (
        CacheRestoreResult(
            prompt_tokens=prompt_tokens,
            cold_ttft_ms=cold_ttft_ms,
            cached_ttft_ms=cached_ttft_ms,
            cached_ttft_samples_ms=tuple(hit_ttfts),
            speedup_ratio=speedup_ratio,
            cold_cached_tokens=cold_sample.cached_tokens,
            hit_cached_tokens=hit_cached_tokens,
            cache_hit_rate=cache_hit_rate,
            kv_block_size=kv_block_size,
            block_probe_cached_tokens=tuple(block_cached),
        ),
        prefix_text,
    )


async def _run_stage4_full_grid(
    client: MeasurementClient,
    base_url: str,
    model: str,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
    *,
    prefix_text: str,
    stage4_points: list[tuple[int, int, float]],
) -> LatencyModelFit | None:
    for fresh_tokens in _FULL_UNCACHED_FRESH_TOKENS:
        uncached_nonce = secrets.token_hex(6)
        msgs: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"[uncached:{uncached_nonce}] {_build_filler_text(fresh_tokens)} Reply OK.",
            }
        ]
        sample = await _stream_one(
            client,
            base_url,
            model,
            msgs,
            4,
            api_key,
            tok_cfg,
            _include_token_ids=False,
            temperature=0.0,
        )
        if (
            pt := _sample_stage4_point(sample, expected_cached=0, expected_fresh=fresh_tokens + 8)
        ) is not None:
            stage4_points.append(pt)

    for cached_tokens, fresh_tokens in _FULL_CACHED_GRID:
        sys_prefix = _slice_prefix_for_tokens(prefix_text, cached_tokens)
        fresh_nonce = secrets.token_hex(6)
        msgs = [
            {"role": "system", "content": sys_prefix},
            {
                "role": "user",
                "content": f"[fresh:{fresh_nonce}] {_build_filler_text(fresh_tokens)} Reply OK.",
            },
        ]
        sample = await _stream_one(
            client,
            base_url,
            model,
            msgs,
            4,
            api_key,
            tok_cfg,
            _include_token_ids=False,
            temperature=0.0,
        )
        if (
            pt := _sample_stage4_point(
                sample, expected_cached=cached_tokens, expected_fresh=fresh_tokens + 6
            )
        ) is not None:
            stage4_points.append(pt)

    return fit_latency_model_wls(stage4_points)


async def run_latency_probe(
    base_url: str,
    model: str,
    api_key: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    quick: bool = False,
    full: bool = False,
    timeout: float = 60.0,
    headers: Mapping[str, str] | None = None,
) -> LatencyProbeReport:
    """Run the 4-stage streaming telemetry, idle TTFT, cache-restore, and latency probe."""
    mode = ProbeMode.from_flags(quick=quick, full=full)
    tok_cfg = TokenizerConfig()
    stage4_points: list[tuple[int, int, float]] | None = [] if mode is ProbeMode.FULL else None

    completion_headers = _completion_headers(api_key, headers)
    factory_kwargs: dict[str, Any] = {
        "base_url": base_url,
        "api_key": api_key,
        "timeout": timeout,
    }
    if completion_headers is not None:
        factory_kwargs["completion_headers"] = completion_headers

    async with client_factory(**factory_kwargs) as client:
        telemetry = await _run_stage1_telemetry(client, base_url, model, api_key, tok_cfg)
        idle_count = 4 if mode is ProbeMode.QUICK else 8
        idle_baseline = await _run_stage2_idle_baseline(
            client,
            base_url,
            model,
            api_key,
            tok_cfg,
            count=idle_count,
            stage4_points=stage4_points,
        )
        cache_restore, prefix_text = await _run_stage3_cache_restore(
            client,
            base_url,
            model,
            api_key,
            tok_cfg,
            mode=mode,
            stage4_points=stage4_points,
        )
        latency_model = (
            await _run_stage4_full_grid(
                client,
                base_url,
                model,
                api_key,
                tok_cfg,
                prefix_text=prefix_text,
                stage4_points=stage4_points,
            )
            if stage4_points is not None and prefix_text is not None
            else None
        )

    warnings: list[str] = []
    if telemetry.stream_buffered:
        warnings.append(
            "Stream buffering detected; client-side TTFT and decode timings may be distorted."
        )
    elif telemetry.bursty_chunks:
        warnings.append("Bursty SSE chunking detected during telemetry check.")
    if telemetry.error is None and not telemetry.usage_present:
        warnings.append("Streaming usage statistics were not emitted despite include_usage=True.")

    passed = (
        telemetry.error is None
        and idle_baseline.successful_requests > 0
        and cache_restore.error is None
        and (mode is not ProbeMode.FULL or latency_model is not None)
    )
    return LatencyProbeReport(
        model=model,
        base_url=redact_url(base_url),
        quick=mode is ProbeMode.QUICK,
        full=mode is ProbeMode.FULL,
        telemetry=telemetry,
        idle_baseline=idle_baseline,
        cache_restore=cache_restore,
        latency_model=latency_model,
        passed=passed,
        warnings=tuple(warnings),
    )
