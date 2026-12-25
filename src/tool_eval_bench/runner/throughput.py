"""Server warm-up and streaming throughput measurement.

Provides llama-bench style pp/tg measurement using SSE streaming:
- warmup(): Prime the server with a small request before benchmarking.
- measure_single(): One streaming request -> TTFT + pp t/s + tg t/s.
- run_throughput_matrix(): Sweep over depth x concurrency.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from tool_eval_bench.domain.adapters import extract_openai_usage_tokens
from tool_eval_bench.domain.engines import LLAMACPP
from tool_eval_bench.domain.measurement import MeasurementClient, MeasurementClientFactory
from tool_eval_bench.runner.spec_detection import detect_spec_decoding
from tool_eval_bench.runner.throughput_prompt import (
    _DEFAULT_CHARS_PER_TOKEN,
    _FILLER_PARAGRAPH,
    _REJECTION_STATUS_CODES,
    CalibrationState,
    CapabilityProbeState,
    KnobSupport,
    PendingCapabilityUpdates,
    TokenizerConfig,
    _build_depth_system_text,
    _build_exact_prompt,
    _build_filler_heuristic,
    _build_messages,
    _is_return_token_ids_rejection,
    _tokenize_text,
    _with_request_nonce,
    apply_rejection,
    calibrate,
)
from tool_eval_bench.utils.openai_compat import (
    completion_stream_error,
    output_token_limit_reached,
)
from tool_eval_bench.utils.sse import SseDataBuffer, sse_payload

logger = logging.getLogger(__name__)

_sse_payload = sse_payload

BURST_GAP_SECONDS = 0.001
_BUFFERED_MIN_TOKENS = 16
_BUFFERED_MAX_TOKENS_PER_CHUNK = 64
_BUFFERED_MAX_RAW_TG_TPS = 5000.0
_SERVER_TIMING_SLACK = 1.05
_SLOPE_EPS = 1e-10

__all__ = [
    "BURST_GAP_SECONDS",
    "CalibrationState",
    "CapabilityProbeState",
    "KnobSupport",
    "OnThroughputSample",
    "PendingCapabilityUpdates",
    "PrefillFloorFit",
    "StreamPhase",
    "ThroughputMatrixResult",
    "ThroughputSample",
    "TokenizerConfig",
    "WARMUP_EXTRA_PARAMS",
    "WARMUP_MAX_TOKENS",
    "_DEFAULT_CHARS_PER_TOKEN",
    "_FILLER_PARAGRAPH",
    "_StreamMetricsAccumulator",
    "_build_depth_system_text",
    "_build_exact_prompt",
    "_build_filler_heuristic",
    "_build_messages",
    "_count_chunk_tokens",
    "_is_return_token_ids_rejection",
    "_sse_payload",
    "_stream_one",
    "_tokenize_text",
    "_with_request_nonce",
    "apply_rejection",
    "calibrate",
    "estimate_latency",
    "estimate_queue_waits",
    "fit_prefill_floor",
    "measure_concurrent",
    "measure_single",
    "run_throughput_matrix",
    "warmup",
]


@dataclass
class ThroughputSample:
    """Result of a single streaming throughput measurement."""

    pp_tokens: int = 0  # prompt tokens (from server usage)
    tg_tokens: int = 0  # generated tokens (counted from stream)
    depth: int = 0  # context depth (system-message tokens)
    concurrency: int = 1  # concurrent requests
    ttft_ms: float = 0.0  # time to first content token (ms)
    total_ms: float = 0.0  # total request time (ms)
    pp_tps: float = 0.0  # prefill tokens/sec
    tg_tps: float = 0.0  # token generation tokens/sec
    error: str | None = None  # error message if failed
    requested_pp: int = 0  # user-requested pp (for clean labels)
    requested_depth: int = 0  # user-requested depth (for clean labels)
    calibration_confidence: str = "heuristic"  # "tokenize" | "probe" | "heuristic"
    token_timestamps: list[float] = field(default_factory=list)
    mtp_chunks_detected: bool = False
    draft_n: int | None = None  # tokens drafted (llama.cpp timings)
    draft_n_accepted: int | None = None  # tokens accepted (llama.cpp timings)
    timings_present: bool = False
    spec_decode_metrics: dict[str, Any] | None = None
    tensorfold_spec_metrics: dict[str, Any] | None = None
    splash_spec_metrics: dict[str, Any] | None = None
    server_header: str | None = None
    pp_estimated: bool = False
    observed_tg_tokens: float | None = None
    is_context_prefill: bool = False
    tg_req_tps: float | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    stream_buffered: bool = False
    server_prompt_ms: float | None = None
    server_predicted_ms: float | None = None
    visible_chunks: int = 0
    usage_present: bool = False

    @property
    def effective_tg_tps(self) -> float:
        """Output tokens / wall-clock generation time.

        Excludes the first token generated during TTFT when multiple tokens were
        produced and TTFT was measured separately, matching ``_stream_one`` and
        ``SpecDecodeSample``.
        """
        if self.total_ms > 0 and self.tg_tokens > 0:
            gen_ms = self.total_ms - self.ttft_ms if self.ttft_ms > 0 else self.total_ms
            if gen_ms > 0:
                tokens = (
                    self.tg_tokens - 1
                    if self.ttft_ms > 0 and self.tg_tokens > 1
                    else self.tg_tokens
                )
                return tokens / (gen_ms / 1000)
        return 0.0

    @property
    def peak_tg_tps(self) -> float:
        """Peak token generation t/s over any 1-second sliding window."""
        if len(self.token_timestamps) < 2:
            return 0.0
        ts = sorted(self.token_timestamps)
        total_dur = ts[-1] - ts[0]
        if total_dur <= 0:
            return 0.0
        if total_dur < 1.0:
            return len(ts) / total_dur
        max_tokens = 0
        start_idx = 0
        for end_idx in range(len(ts)):
            while start_idx < end_idx and ts[start_idx] <= ts[end_idx] - 1.0:
                start_idx += 1
            count = end_idx - start_idx + 1
            if count > max_tokens:
                max_tokens = count
        return float(max_tokens)

    @property
    def label_pp(self) -> int:
        """PP value for display labels: requested value if set, else actual."""
        return self.requested_pp if self.requested_pp else self.pp_tokens

    @property
    def label_depth(self) -> int:
        """Depth value for display labels: requested value if set, else actual."""
        return self.requested_depth if self.requested_depth else self.depth

    def to_result(self) -> dict[str, Any]:
        """The measurements a ``--perf-only`` run stores for this cell."""
        result: dict[str, Any] = {
            "requested_pp": self.requested_pp,
            "requested_depth": self.requested_depth,
            "pp_tokens": self.pp_tokens,
            "tg_tokens": self.tg_tokens,
            "depth": self.depth,
            "concurrency": self.concurrency,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
            "pp_tps": self.pp_tps,
            "tg_tps": self.tg_tps,
            "pp_estimated": self.pp_estimated,
            "calibration_confidence": self.calibration_confidence,
        }
        if self.observed_tg_tokens is not None:
            result["observed_tg_tokens"] = self.observed_tg_tokens
        if self.is_context_prefill:
            result["is_context_prefill"] = True
        if self.tg_req_tps is not None:
            result["tg_req_tps"] = self.tg_req_tps
        if self.stream_buffered:
            result["stream_buffered"] = True
        if self.cached_tokens is not None:
            result["cached_tokens"] = self.cached_tokens
        if self.reasoning_tokens is not None:
            result["reasoning_tokens"] = self.reasoning_tokens
        return result


@dataclass
class ThroughputMatrixResult:
    """Full matrix sweep result."""

    model: str = ""
    backend: str = ""
    base_url: str = ""
    warmup_ms: float = 0.0
    latency_ms: float = 0.0
    samples: list[ThroughputSample] = field(default_factory=list)
    spec_decoding_detected: bool = False
    spec_decoding_method: str = ""


OnThroughputSample = Callable[[ThroughputSample, int, int], Awaitable[None]]


async def estimate_latency(
    client: MeasurementClient,
    base_url: str,
    api_key: str | None = None,
    rounds: int = 3,
) -> float:
    """Estimate network latency by calling /v1/models repeatedly (median ms)."""
    times: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        try:
            resp = await client.models()
            resp.raise_for_status()
        except Exception:
            logger.debug("Latency probe round failed, skipping")
            continue
        times.append((time.perf_counter() - t0) * 1000)

    if not times:
        return 0.0
    times.sort()
    return times[len(times) // 2]


WARMUP_MAX_TOKENS = 4
WARMUP_EXTRA_PARAMS: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
_OPTIONAL_WARMUP_KEYS = ("chat_template_kwargs", "extra_body")


def _without_optional_hints(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Strip speed hints from a warm-up payload, or return None if there are none."""
    stripped = {k: v for k, v in payload.items() if k not in _OPTIONAL_WARMUP_KEYS}
    config = payload.get("generationConfig")
    if isinstance(config, dict) and "thinkingConfig" in config:
        stripped["generationConfig"] = {k: v for k, v in config.items() if k != "thinkingConfig"}
    return stripped if stripped != payload else None


async def warmup(
    base_url: str,
    model: str,
    api_key: str | None = None,
    timeout: float = 120.0,
    *,
    client_factory: MeasurementClientFactory,
    request: tuple[str, dict[str, Any], dict[str, str]] | None = None,
    tok_cfg: TokenizerConfig | None = None,
) -> float:
    """Send a trivial completion to prime the server. Returns elapsed time in ms."""
    if request is None:
        completion_url = None
        completion_headers = None
        output_field = tok_cfg.output_token_field if tok_cfg is not None else "max_tokens"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello."},
            ],
            output_field: WARMUP_MAX_TOKENS,
            **WARMUP_EXTRA_PARAMS,
        }
        if not (tok_cfg is not None and tok_cfg.strip_sampling_params):
            payload["temperature"] = 0.0
    else:
        completion_url, payload, completion_headers = request

    pending = PendingCapabilityUpdates()
    t0 = time.perf_counter()
    async with client_factory(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        completion_url=completion_url,
        completion_headers=completion_headers,
    ) as client:
        for _ in range(4):
            resp = await client.completion(payload)
            if output_token_limit_reached(resp.status_code, resp.text):
                logger.debug("Warm-up reached the model's output-token limit")
                break
            if resp.status_code not in _REJECTION_STATUS_CODES:
                break
            retry_payload, reason = await apply_rejection(
                tok_cfg,
                payload,
                resp.status_code,
                resp.text,
                pending=pending,
                include_token_ids=False,
            )
            if retry_payload is not None:
                if reason == "max_tokens":
                    logger.debug("Warm-up rejected max_tokens; retrying with max_completion_tokens")
                elif reason == "sampling":
                    logger.debug("Warm-up rejected sampling parameters; retrying without them")
            else:
                retry_payload = _without_optional_hints(payload)
                if retry_payload is None:
                    break
                logger.debug(
                    "Warm-up rejected with HTTP %s; retrying without optional hints",
                    resp.status_code,
                )
            payload = retry_payload
        if not output_token_limit_reached(resp.status_code, resp.text):
            resp.raise_for_status()
        if tok_cfg is not None:
            await tok_cfg.commit_capabilities(
                pending,
                sent_max_tokens="max_tokens" in payload,
                sent_sampling="temperature" in payload,
                requested_token_ids=False,
            )
    return (time.perf_counter() - t0) * 1000


def _count_chunk_tokens(choices: list[dict[str, Any]], content: str) -> int:
    """Count actual tokens in a single SSE chunk using ``token_ids`` when present."""
    if choices and isinstance(choices[0], dict):
        token_ids = choices[0].get("token_ids")
        if token_ids and isinstance(token_ids, list):
            return len(token_ids)
    return 1


async def _completion_lines(response: Any) -> Any:
    """Yield SSE lines, or normalize a non-streaming JSON response once."""
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" not in content_type:
        await response.aread()
        try:
            data = response.json()
        except (ValueError, TypeError):
            pass
        else:
            if isinstance(data, dict):
                yield f"data: {json.dumps(data)}"
                return
    async for line in response.aiter_lines():
        yield line.rstrip("\r")


def _positive_finite_float(value: Any) -> float | None:
    """Return *value* as a float when it is finite and strictly positive."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def _tool_delta_text(tool_delta: Any) -> str:
    """Collect visible ``function.name`` and ``function.arguments`` fragments."""
    if not isinstance(tool_delta, list):
        return ""
    parts: list[str] = []
    for entry in tool_delta:
        if not isinstance(entry, dict):
            continue
        func = entry.get("function")
        if not isinstance(func, dict):
            continue
        name = func.get("name")
        if isinstance(name, str) and name:
            parts.append(name)
        args = func.get("arguments")
        if isinstance(args, str) and args:
            parts.append(args)
    return "".join(parts)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]; 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


@dataclass(frozen=True)
class PrefillFloorFit:
    """10th-percentile pinball regression fit for prefill latency floor."""

    fixed_s: float
    fixed_ci_low_s: float
    fixed_ci_high_s: float
    prefill_tps: float


def _pinball_loss(
    points: Sequence[tuple[int, float]], a: float, b: float, quantile: float
) -> float:
    total = 0.0
    for x, y in points:
        r = y - (a + b * x)
        total += quantile * r if r >= 0.0 else (quantile - 1.0) * r
    return total


def _opt_intercept_for_slope(
    points: Sequence[tuple[int, float]], b: float, quantile: float
) -> float:
    residuals = sorted(y - b * x for x, y in points)
    n = len(residuals)
    idx = max(0, min(n - 1, math.ceil(n * quantile) - 1))
    nt = n * quantile
    if abs(nt - round(nt)) < 1e-12 and idx + 1 < n:
        intercept = 0.5 * (residuals[idx] + residuals[idx + 1])
    else:
        intercept = residuals[idx]
    return max(0.0, intercept)


def _fit_pinball_line(points: Sequence[tuple[int, float]], quantile: float) -> tuple[float, float]:
    """Minimize pinball loss for ``y = a + b*x`` subject to ``a >= 0``."""
    xs = sorted({x for x, _ in points})
    ys = [y for _, y in points]
    min_dx = min(xs[i + 1] - xs[i] for i in range(len(xs) - 1))
    pos_xs = [x for x in xs if x > 0]
    denom = min(min_dx, pos_xs[0]) if pos_xs else min_dx
    y_span = max(abs(max(ys) - min(ys)), max(abs(y) for y in ys), 1.0)
    bound = (y_span / denom) * 1.1 + 1.0

    lo, hi = -bound, bound
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    def loss_at(b: float) -> float:
        return _pinball_loss(points, _opt_intercept_for_slope(points, b, quantile), b, quantile)

    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = loss_at(c), loss_at(d)
    for _ in range(90):
        if hi - lo <= 1e-13 * max(1.0, abs(lo) + abs(hi)):
            break
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = loss_at(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = loss_at(d)

    slope = 0.5 * (lo + hi)
    best_loss = loss_at(slope)
    if slope <= _SLOPE_EPS or loss_at(0.0) <= best_loss:
        slope = 0.0
    intercept = _opt_intercept_for_slope(points, slope, quantile)
    return intercept, slope


def fit_prefill_floor(
    points: Sequence[tuple[int, float]],
    *,
    quantile: float = 0.10,
    resamples: int = 100,
    seed: int = 42,
) -> PrefillFloorFit | None:
    """Fit ``seconds = fixed_s + tokens * slope`` via quantile pinball regression.

    Returns ``None`` if fewer than 3 distinct token sizes are present, the
    primary slope is non-positive, or at least 5% of identifiable bootstrap
    resamples produce ``slope <= 0``.
    """
    if not (0.0 < quantile < 1.0) or resamples < 1:
        return None
    valid = [
        (int(tok), float(sec))
        for tok, sec in points
        if not isinstance(tok, bool)
        and not isinstance(sec, bool)
        and tok >= 0
        and math.isfinite(sec)
        and sec >= 0.0
    ]
    if len({tok for tok, _ in valid}) < 3:
        return None

    fixed_s, slope = _fit_pinball_line(valid, quantile)
    if slope <= _SLOPE_EPS:
        return None

    rng = random.Random(seed)
    identifiable = 0
    non_positive = 0
    boot_fixed: list[float] = []
    n = len(valid)
    for _ in range(resamples):
        draw = rng.choices(valid, k=n)
        if len({tok for tok, _ in draw}) < 2:
            continue
        identifiable += 1
        b_fixed, b_slope = _fit_pinball_line(draw, quantile)
        if b_slope <= _SLOPE_EPS:
            non_positive += 1
        else:
            boot_fixed.append(b_fixed)

    if identifiable == 0 or (non_positive / identifiable) >= 0.05 or not boot_fixed:
        return None

    return PrefillFloorFit(
        fixed_s=fixed_s,
        fixed_ci_low_s=percentile(boot_fixed, 2.5),
        fixed_ci_high_s=percentile(boot_fixed, 97.5),
        prefill_tps=1.0 / slope,
    )


def estimate_queue_waits(
    samples: Sequence[ThroughputSample],
    fit: PrefillFloorFit,
) -> dict[int, tuple[float, float]]:
    """Return ``{concurrency: (median_wait_ms, p90_wait_ms)}`` above *fit*."""
    if fit.prefill_tps <= 0.0 or not math.isfinite(fit.prefill_tps):
        return {}
    by_conc: dict[int, list[float]] = {}
    for sample in samples:
        if (
            sample.error is not None
            or sample.pp_tokens <= 0
            or not math.isfinite(sample.ttft_ms)
            or sample.ttft_ms < 0.0
        ):
            continue
        floor_ms = (fit.fixed_s + sample.pp_tokens / fit.prefill_tps) * 1000.0
        wait_ms = max(0.0, sample.ttft_ms - floor_ms)
        by_conc.setdefault(sample.concurrency, []).append(wait_ms)
    return {
        conc: (percentile(waits, 50.0), percentile(waits, 90.0))
        for conc, waits in sorted(by_conc.items())
    }


class StreamPhase(Enum):
    """Lifecycle phase for one SSE stream metrics accumulator."""

    AWAITING_FIRST = "awaiting_first"
    TOOL_DELTA_ONLY = "tool_delta_only"
    FIRST_BURST = "first_burst"
    STREAMING = "streaming"
    DONE = "done"
    FINALIZED = "finalized"


@dataclass
class _StreamMetricsAccumulator:
    """Accumulate timing, token counts, and engine-specific SSE telemetry."""

    t0: float
    phase: StreamPhase = StreamPhase.AWAITING_FIRST
    first_usable_time: float | None = None
    first_content_time: float | None = None
    last_content_time: float = field(init=False)
    end_of_stream_time: float | None = None
    stream_token_count: int = 0
    server_completion_tokens: int = 0
    prompt_tokens: int = 0
    token_timestamps: list[float] = field(default_factory=list)
    mtp_detected: bool = False
    visible_chunks: int = 0
    first_burst_chars: int = 0
    first_burst_end_time: float | None = None
    total_visible_chars: int = 0
    usage_seen: bool = False

    def __post_init__(self) -> None:
        self.last_content_time = self.t0

    def mark_done(self) -> None:
        """Record stream end on ``[DONE]``."""
        if self.phase in (StreamPhase.DONE, StreamPhase.FINALIZED):
            return
        self.end_of_stream_time = time.perf_counter()
        self.phase = StreamPhase.DONE

    def consume_chunk(
        self, chunk: dict[str, Any], sample: ThroughputSample
    ) -> ThroughputSample | None:
        """Update counters/timestamps from one parsed SSE JSON object."""
        if self.phase in (StreamPhase.DONE, StreamPhase.FINALIZED):
            return None

        error = completion_stream_error(chunk)
        if error is not None:
            status, message = error
            now = time.perf_counter()
            self.end_of_stream_time = now
            self.phase = StreamPhase.DONE
            return ThroughputSample(
                error=f"[server error {status}] {message}",
                total_ms=(now - self.t0) * 1000,
            )

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage_seen = True
            raw_pt = usage.get("prompt_tokens")
            if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) and raw_pt >= 0:
                self.prompt_tokens = raw_pt
            raw_ct = usage.get("completion_tokens")
            if isinstance(raw_ct, int) and not isinstance(raw_ct, bool) and raw_ct > 0:
                self.server_completion_tokens = raw_ct
            cached_tok, reasoning_tok = extract_openai_usage_tokens(usage)
            if cached_tok is not None:
                sample.cached_tokens = cached_tok
            if reasoning_tok is not None:
                sample.reasoning_tokens = reasoning_tok

        metrics = chunk.get("metrics")
        if isinstance(metrics, dict):
            if (
                isinstance(spec_metrics := metrics.get("speculative_decoding"), dict)
                and spec_metrics
            ):
                sample.spec_decode_metrics = spec_metrics
            if isinstance(splash_metrics := metrics.get("speculation"), dict) and splash_metrics:
                sample.splash_spec_metrics = splash_metrics

        tensorfold = chunk.get("speculative") or chunk.get("tensorfold")
        if isinstance(tensorfold, dict) and tensorfold:
            sample.tensorfold_spec_metrics = tensorfold

        timings = chunk.get("timings")
        if timings and isinstance(timings, dict):
            sample.timings_present = True
            dn = timings.get("draft_n")
            dna = timings.get("draft_n_accepted")
            if dn is not None and not isinstance(dn, bool):
                sample.draft_n = int(dn)
            if dna is not None and not isinstance(dna, bool):
                sample.draft_n_accepted = int(dna)
            if (prompt_ms := _positive_finite_float(timings.get("prompt_ms"))) is not None:
                sample.server_prompt_ms = prompt_ms
            if (predicted_ms := _positive_finite_float(timings.get("predicted_ms"))) is not None:
                sample.server_predicted_ms = predicted_ms

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None

        raw_delta = choices[0].get("delta") or choices[0].get("message")
        delta = raw_delta if isinstance(raw_delta, dict) else {}
        content = delta.get("content")
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        tool_delta = delta.get("tool_calls")
        tool_text = _tool_delta_text(tool_delta)
        visible_text = "".join(
            part
            for part in (
                content if isinstance(content, str) else "",
                reasoning if isinstance(reasoning, str) else "",
                tool_text,
            )
            if part
        )
        now = time.perf_counter()
        if self.phase is StreamPhase.AWAITING_FIRST and (visible_text or tool_delta):
            self.first_usable_time = now
            if not visible_text:
                self.phase = StreamPhase.TOOL_DELTA_ONLY
                return None
        if not visible_text:
            return None

        self.visible_chunks += 1
        chars = len(visible_text)
        self.total_visible_chars += chars
        if self.first_content_time is None:
            self.first_content_time = now
            self.first_burst_chars = chars
            self.first_burst_end_time = now
            self.phase = StreamPhase.FIRST_BURST
        else:
            if (
                self.phase is StreamPhase.FIRST_BURST
                and (now - self.last_content_time) <= BURST_GAP_SECONDS
            ):
                self.first_burst_chars += chars
                self.first_burst_end_time = now
            else:
                self.phase = StreamPhase.STREAMING
        self.last_content_time = now

        chunk_tokens = _count_chunk_tokens(choices, visible_text)
        self.stream_token_count += chunk_tokens
        if chunk_tokens > 1:
            self.mtp_detected = True

        if chunk_tokens == 1:
            self.token_timestamps.append(now)
        else:
            prev_ts = (
                self.token_timestamps[-1]
                if self.token_timestamps
                else (self.first_content_time or self.t0)
            )
            time_window = now - prev_ts
            for i in range(chunk_tokens):
                self.token_timestamps.append(prev_ts + (time_window * (i + 1) / chunk_tokens))
        return None

    def finalize(
        self, sample: ThroughputSample, tok_cfg: TokenizerConfig | None
    ) -> ThroughputSample:
        """Populate throughput rates and counts onto *sample* after stream completion."""
        if self.phase is StreamPhase.FINALIZED:
            return sample
        if self.end_of_stream_time is None:
            self.end_of_stream_time = time.perf_counter()
        self.phase = StreamPhase.FINALIZED
        total_ms = (self.end_of_stream_time - self.t0) * 1000

        if self.mtp_detected and tok_cfg is not None and not tok_cfg.mtp_warned:
            tok_cfg.mtp_warned = True
            logger.info(
                "Multi-token prediction (MTP) detected: SSE chunks contain "
                "multiple token_ids. Token counts and timing are MTP-aware."
            )

        ttft_ms = (
            (self.first_usable_time - self.t0) * 1000
            if self.first_usable_time is not None
            else total_ms
        )
        generated_tokens = (
            self.server_completion_tokens
            if self.server_completion_tokens > 0
            else self.stream_token_count
        )

        gen_ms = 0.0
        if len(self.token_timestamps) >= 2:
            gen_ms = (self.token_timestamps[-1] - self.token_timestamps[0]) * 1000
        elif (
            self.first_content_time is not None and self.last_content_time > self.first_content_time
        ):
            gen_ms = (self.last_content_time - self.first_content_time) * 1000

        if gen_ms <= 0 and generated_tokens > 0:
            ref_time = self.first_usable_time or self.first_content_time or self.t0
            gen_ms = (self.end_of_stream_time - ref_time) * 1000

        raw_tg_tps = 0.0
        if gen_ms > 0 and generated_tokens > 1:
            raw_tg_tps = (generated_tokens - 1) / (gen_ms / 1000)
        elif gen_ms > 0 and generated_tokens > 0:
            raw_tg_tps = generated_tokens / (gen_ms / 1000)

        is_buffered = generated_tokens >= _BUFFERED_MIN_TOKENS and (
            self.visible_chunks <= 1
            or (generated_tokens / max(self.visible_chunks, 1)) > _BUFFERED_MAX_TOKENS_PER_CHUNK
            or raw_tg_tps > _BUFFERED_MAX_RAW_TG_TPS
        )

        tg_tps = raw_tg_tps
        if is_buffered:
            sample.stream_buffered = True
            if (
                sample.server_prompt_ms is not None
                and sample.server_predicted_ms is not None
                and total_ms > 0
            ):
                server_total = sample.server_prompt_ms + sample.server_predicted_ms
                if server_total <= total_ms * _SERVER_TIMING_SLACK:
                    ttft_ms = total_ms * (sample.server_prompt_ms / server_total)
                    decode_ms = total_ms * (sample.server_predicted_ms / server_total)
                    tg_tps = (
                        (generated_tokens - 1) / (decode_ms / 1000)
                        if decode_ms > 0 and generated_tokens > 1
                        else 0.0
                    )
        elif (
            self.first_burst_chars > 1
            and self.first_burst_end_time is not None
            and self.last_content_time > self.first_burst_end_time
            and self.total_visible_chars > self.first_burst_chars
        ):
            remaining_chars = self.total_visible_chars - self.first_burst_chars
            decode_span_ms = (self.last_content_time - self.first_burst_end_time) * 1000
            if decode_span_ms > 0:
                decode_tokens = generated_tokens * (remaining_chars / self.total_visible_chars)
                tg_tps = decode_tokens / (decode_span_ms / 1000)

        sample.visible_chunks = self.visible_chunks
        sample.usage_present = self.usage_seen
        sample.pp_tokens = self.prompt_tokens
        sample.tg_tokens = generated_tokens
        sample.ttft_ms = ttft_ms
        sample.total_ms = total_ms
        sample.pp_tps = (
            (self.prompt_tokens / (ttft_ms / 1000))
            if ttft_ms > 0 and self.prompt_tokens > 0
            else 0.0
        )
        sample.token_timestamps = self.token_timestamps
        sample.mtp_chunks_detected = self.mtp_detected
        sample.tg_tps = tg_tps
        return sample


async def _stream_one(
    client: MeasurementClient,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tg: int,
    api_key: str | None,
    tok_cfg: TokenizerConfig | None = None,
    _include_token_ids: bool | None = None,
    temperature: float = 0.0,
) -> ThroughputSample:
    """Execute a single streaming request and collect timing data."""
    sample = ThroughputSample()
    acc = _StreamMetricsAccumulator(time.perf_counter())

    probe_lock: asyncio.Lock | None = None
    if tok_cfg is not None and tok_cfg.needs_capability_probe(_include_token_ids):
        probe_lock = tok_cfg.capability_lock()
        await probe_lock.acquire()
        if not tok_cfg.needs_capability_probe(_include_token_ids):
            probe_lock.release()
            probe_lock = None
        elif _include_token_ids is not False:
            tok_cfg.capability_state = CapabilityProbeState.PROBING

    pending = PendingCapabilityUpdates()
    try:
        for _attempt in range(4):
            output_field = (
                "max_completion_tokens"
                if pending.max_tokens_support is KnobSupport.UNSUPPORTED
                else (tok_cfg.output_token_field if tok_cfg is not None else "max_tokens")
            )
            strip_sampling = pending.sampling_params_support is KnobSupport.UNSUPPORTED or (
                tok_cfg is not None and tok_cfg.strip_sampling_params
            )
            include_token_ids = (
                False
                if pending.return_token_ids_support is KnobSupport.UNSUPPORTED
                else (
                    _include_token_ids
                    if _include_token_ids is not None
                    else tok_cfg is None or tok_cfg.supports_return_token_ids is not False
                )
            )
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                output_field: tg,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if not strip_sampling:
                payload["temperature"] = temperature
            if include_token_ids:
                payload["return_token_ids"] = True

            acc = _StreamMetricsAccumulator(time.perf_counter())
            try:
                async with client.stream_completion(payload) as response:
                    if response.status_code >= 400:
                        await response.aread()
                    response.raise_for_status()
                    if tok_cfg is not None:
                        await tok_cfg.commit_capabilities(
                            pending,
                            sent_max_tokens="max_tokens" in payload,
                            sent_sampling="temperature" in payload,
                            requested_token_ids=(
                                include_token_ids or pending.return_token_ids_support is not None
                            ),
                            lock_held=probe_lock is not None,
                        )
                    if probe_lock is not None:
                        probe_lock.release()
                        probe_lock = None

                    sample.server_header = response.headers.get("server")
                    sse_buffer = SseDataBuffer()
                    async for raw_line in _completion_lines(response):
                        data_payload = sse_payload(raw_line)
                        if data_payload is None:
                            if raw_line == "" or raw_line.startswith(("event:", "id:", "retry:")):
                                sse_buffer.reset()
                            continue
                        if data_payload.strip() == "[DONE]":
                            sse_buffer.reset()
                            acc.mark_done()
                            break
                        chunk = sse_buffer.push_data(data_payload)
                        if chunk is None or not isinstance(chunk, dict):
                            continue
                        error_sample = acc.consume_chunk(chunk, sample)
                        if error_sample is not None:
                            return error_sample
                    break

            except Exception as exc:
                error_response: Any = getattr(exc, "response", None)
                if error_response is None:
                    return ThroughputSample(
                        error=str(exc), total_ms=(time.perf_counter() - acc.t0) * 1000
                    )
                await error_response.aread()
                retry_payload, _reason = await apply_rejection(
                    tok_cfg,
                    payload,
                    error_response.status_code,
                    error_response.text,
                    pending=pending,
                    include_token_ids=include_token_ids,
                    lock_held=probe_lock is not None,
                )
                if retry_payload is not None:
                    continue
                if tok_cfg is not None:
                    await tok_cfg.commit_definitive_rejection(
                        pending,
                        error_response.status_code,
                        lock_held=probe_lock is not None,
                    )
                return ThroughputSample(
                    error=str(exc), total_ms=(time.perf_counter() - acc.t0) * 1000
                )
    finally:
        if probe_lock is not None and probe_lock.locked():
            if tok_cfg is not None and tok_cfg.capability_state is CapabilityProbeState.PROBING:
                tok_cfg.capability_state = CapabilityProbeState.UNPROBED
            probe_lock.release()

    return acc.finalize(sample, tok_cfg)


async def measure_single(
    client: MeasurementClient,
    base_url: str,
    model: str,
    *,
    pp: int = 2048,
    tg: int = 128,
    depth: int = 0,
    api_key: str | None = None,
    tok_cfg: TokenizerConfig | None = None,
) -> ThroughputSample:
    """Measure throughput for a single configuration point."""
    tok_cfg = tok_cfg or TokenizerConfig()
    messages = _with_request_nonce(
        await _build_messages(client, base_url, model, pp, depth, api_key, tok_cfg)
    )
    sample = await _stream_one(client, base_url, model, messages, tg, api_key, tok_cfg)
    sample.depth = depth
    sample.concurrency = 1
    sample.requested_pp = pp
    sample.requested_depth = depth
    return sample


async def measure_concurrent(
    client: MeasurementClient,
    base_url: str,
    model: str,
    *,
    pp: int = 2048,
    tg: int = 128,
    depth: int = 0,
    concurrency: int = 1,
    api_key: str | None = None,
    tok_cfg: TokenizerConfig | None = None,
) -> ThroughputSample:
    """Measure aggregate throughput with N concurrent requests."""
    tok_cfg = tok_cfg or TokenizerConfig()
    if concurrency <= 1:
        return await measure_single(
            client,
            base_url,
            model,
            pp=pp,
            tg=tg,
            depth=depth,
            api_key=api_key,
            tok_cfg=tok_cfg,
        )

    base_messages = await _build_messages(client, base_url, model, pp, depth, api_key, tok_cfg)
    t0 = time.perf_counter()
    tasks = [
        _stream_one(
            client,
            base_url,
            model,
            _with_request_nonce(base_messages),
            tg,
            api_key,
            tok_cfg,
        )
        for _ in range(concurrency)
    ]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in raw_results:
        if isinstance(r, BaseException) and not isinstance(r, Exception):
            raise r
    results: list[ThroughputSample] = [
        r
        if isinstance(r, ThroughputSample)
        else ThroughputSample(error=str(r), concurrency=concurrency)
        for r in raw_results
    ]
    total_wall_ms = (time.perf_counter() - t0) * 1000

    errors = [r for r in results if r.error]
    successes = [r for r in results if not r.error]
    if errors:
        error_msg = "; ".join(e.error or "?" for e in errors[:3])
        if successes:
            error_msg = f"{len(errors)}/{len(results)} requests failed: {error_msg}"
        return ThroughputSample(
            error=error_msg,
            depth=depth,
            concurrency=concurrency,
            requested_pp=pp,
            requested_depth=depth,
        )

    avg_ttft = sum(s.ttft_ms for s in successes) / len(successes)
    total_tg_tokens = sum(s.tg_tokens for s in successes)
    avg_tg_tokens = total_tg_tokens / len(successes)
    avg_pp_tokens = sum(s.pp_tokens for s in successes) / len(successes)
    total_tg_tps = (total_tg_tokens / (total_wall_ms / 1000)) if total_wall_ms > 0 else 0
    avg_tg_req_tps = sum(s.tg_tps for s in successes) / len(successes)
    cached_vals = [s.cached_tokens for s in successes if s.cached_tokens is not None]
    reasoning_vals = [s.reasoning_tokens for s in successes if s.reasoning_tokens is not None]

    return ThroughputSample(
        pp_tokens=int(avg_pp_tokens),
        tg_tokens=int(avg_tg_tokens),
        depth=depth,
        concurrency=concurrency,
        ttft_ms=avg_ttft,
        total_ms=total_wall_ms,
        pp_tps=sum(s.pp_tps for s in successes) / len(successes),
        tg_tps=total_tg_tps,
        requested_pp=pp,
        requested_depth=depth,
        tg_req_tps=avg_tg_req_tps,
        stream_buffered=any(s.stream_buffered for s in successes),
        usage_present=any(s.usage_present for s in successes),
        timings_present=any(s.timings_present for s in successes),
        cached_tokens=sum(cached_vals) if cached_vals else None,
        reasoning_tokens=sum(reasoning_vals) if reasoning_vals else None,
    )


async def run_throughput_matrix(
    base_url: str,
    model: str,
    *,
    pp: int = 2048,
    tg: int = 128,
    depths: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
    client_factory: MeasurementClientFactory,
    on_sample: OnThroughputSample | None = None,
) -> ThroughputMatrixResult:
    """Run the full depth x concurrency sweep."""
    depths = depths or [0, 4096, 8192]
    concurrency_levels = concurrency_levels or [1, 2, 4]

    tok_cfg = TokenizerConfig()
    warmup_ms = await warmup(
        base_url, model, api_key, client_factory=client_factory, tok_cfg=tok_cfg
    )

    async with client_factory(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_connections=50,
        max_keepalive_connections=20,
    ) as client:
        tok_cfg = await calibrate(client, base_url, model, api_key, tok_cfg)
        method = (
            "/tokenize"
            if tok_cfg.calibration_state is CalibrationState.TOKENIZE
            else tok_cfg.calibration_state.value
        )
        logger.info(
            "Using %.2f chars/token (%s) for prompt building", tok_cfg.chars_per_token, method
        )

        spec_detected = False
        spec_method_name = ""
        try:
            spec_info = await detect_spec_decoding(client, base_url, api_key)
            if spec_info.active:
                spec_detected = True
                spec_method_name = spec_info.method
                logger.warning(
                    "Speculative decoding detected on server (method: %s). "
                    "Standard tg t/s under-reports real throughput for spec-decode models. "
                    "Run with --spec-bench to measure acceptance rate and effective t/s.",
                    spec_method_name or "auto",
                )
            elif spec_info.has_per_request_timings and spec_info.engine_name not in (
                None,
                LLAMACPP.display_name,
            ):
                logger.info(
                    "%s backend detected; its draft counters are zero. If speculative "
                    "decoding is enabled, run with --spec-bench to measure acceptance "
                    "rate and effective t/s from per-request draft counts.",
                    spec_info.engine_name,
                )
            elif spec_info.has_per_request_timings:
                logger.info(
                    "llama.cpp backend detected. If speculative decoding is enabled, "
                    "run with --spec-bench --spec-method=mtp to measure acceptance rate "
                    "and effective t/s via per-request timings.",
                )
        except Exception as exc:
            logger.debug("Spec decode detection during throughput: %s", exc)

        latency_ms = await estimate_latency(client, base_url, api_key)
        result = ThroughputMatrixResult(
            model=model,
            base_url=base_url,
            warmup_ms=warmup_ms,
            latency_ms=latency_ms,
            spec_decoding_detected=spec_detected,
            spec_decoding_method=spec_method_name,
        )

        combos = [(d, c) for d in depths for c in sorted(concurrency_levels)]
        total = len(combos)
        for idx, (depth, conc) in enumerate(combos):
            sample = await measure_concurrent(
                client,
                base_url,
                model,
                pp=pp,
                tg=tg,
                depth=depth,
                concurrency=conc,
                api_key=api_key,
                tok_cfg=tok_cfg,
            )
            sample.calibration_confidence = tok_cfg.calibration_confidence
            result.samples.append(sample)
            if on_sample:
                await on_sample(sample, idx, total)

    return result
