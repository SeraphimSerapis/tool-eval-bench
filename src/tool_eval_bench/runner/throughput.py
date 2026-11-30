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
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from tool_eval_bench.domain.engines import LLAMACPP
from tool_eval_bench.domain.measurement import MeasurementClient, MeasurementClientFactory
from tool_eval_bench.runner.spec_detection import detect_spec_decoding
from tool_eval_bench.runner.throughput_prompt import (
    _DEFAULT_CHARS_PER_TOKEN,
    _FILLER_PARAGRAPH,
    _REJECTION_STATUS_CODES,
    TokenizerConfig,
    _build_depth_system_text,
    _build_exact_prompt,
    _build_filler_heuristic,
    _build_messages,
    _tokenize_text,
    _with_request_nonce,
    calibrate,
)
from tool_eval_bench.utils.openai_compat import (
    completion_stream_error,
    max_tokens_retry_payload,
    output_token_limit_reached,
    sampling_retry_payload,
)
from tool_eval_bench.utils.sse import SseDataBuffer, sse_payload

logger = logging.getLogger(__name__)

_sse_payload = sse_payload

__all__ = [
    "OnThroughputSample",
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
    "_sse_payload",
    "_stream_one",
    "_tokenize_text",
    "_with_request_nonce",
    "calibrate",
    "estimate_latency",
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
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello."},
            ],
            "max_tokens": WARMUP_MAX_TOKENS,
            **WARMUP_EXTRA_PARAMS,
        }
        if not (tok_cfg is not None and tok_cfg.strip_sampling_params):
            payload["temperature"] = 0.0
    else:
        completion_url, payload, completion_headers = request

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
            retry_payload = max_tokens_retry_payload(payload, resp.status_code, resp.text)
            if retry_payload is not None:
                if tok_cfg is not None:
                    tok_cfg.output_token_field = "max_completion_tokens"
                logger.debug("Warm-up rejected max_tokens; retrying with max_completion_tokens")
            elif (
                retry_payload := sampling_retry_payload(payload, resp.status_code, resp.text)
            ) is not None:
                if tok_cfg is not None:
                    tok_cfg.strip_sampling_params = True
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


_TOKEN_IDS_REJECTION_MARKERS = (
    "unknown field",
    "unknown parameter",
    "unknown name",
    "unsupported parameter",
    "unsupported field",
    "unrecognized",
    "extra inputs",
    "extra_forbidden",
    "additional properties",
    "unexpected keyword",
)


def _is_return_token_ids_rejection(
    status_code: int, response_text: str, *, allow_generic: bool
) -> tuple[bool, bool]:
    """Return ``(should_retry, explicit_mention)`` for a ``return_token_ids`` 4xx."""
    if status_code not in _REJECTION_STATUS_CODES:
        return False, False
    text = response_text.lower()
    if "return_token_ids" in text:
        return True, True
    if allow_generic and any(marker in text for marker in _TOKEN_IDS_REJECTION_MARKERS):
        return True, False
    return False, False


@dataclass
class _StreamMetricsAccumulator:
    """Accumulate timing, token counts, and engine-specific SSE telemetry."""

    t0: float
    first_usable_time: float | None = None
    first_content_time: float | None = None
    last_content_time: float = field(init=False)
    end_of_stream_time: float = field(init=False)
    stream_token_count: int = 0
    server_completion_tokens: int = 0
    prompt_tokens: int = 0
    token_timestamps: list[float] = field(default_factory=list)
    mtp_detected: bool = False

    def __post_init__(self) -> None:
        self.last_content_time = self.t0
        self.end_of_stream_time = self.t0

    def mark_done(self) -> None:
        """Record stream end on ``[DONE]``."""
        self.end_of_stream_time = time.perf_counter()

    def consume_chunk(
        self, chunk: dict[str, Any], sample: ThroughputSample
    ) -> ThroughputSample | None:
        """Update counters/timestamps from one parsed SSE JSON object."""
        error = completion_stream_error(chunk)
        if error is not None:
            status, message = error
            return ThroughputSample(
                error=f"[server error {status}] {message}",
                total_ms=(time.perf_counter() - self.t0) * 1000,
            )

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            raw_pt = usage.get("prompt_tokens")
            if isinstance(raw_pt, int) and raw_pt >= 0:
                self.prompt_tokens = raw_pt
            raw_ct = usage.get("completion_tokens")
            if isinstance(raw_ct, int) and raw_ct > 0:
                self.server_completion_tokens = raw_ct

        metrics = chunk.get("metrics")
        if isinstance(metrics, dict):
            if isinstance(spec_metrics := metrics.get("speculative_decoding"), dict):
                sample.spec_decode_metrics = spec_metrics
            if isinstance(splash_metrics := metrics.get("speculation"), dict):
                sample.splash_spec_metrics = splash_metrics

        tensorfold = chunk.get("speculative", chunk.get("tensorfold"))
        if isinstance(tensorfold, dict):
            sample.tensorfold_spec_metrics = tensorfold

        timings = chunk.get("timings")
        if timings and isinstance(timings, dict):
            sample.timings_present = True
            dn = timings.get("draft_n")
            dna = timings.get("draft_n_accepted")
            if dn is not None:
                sample.draft_n = int(dn)
            if dna is not None:
                sample.draft_n_accepted = int(dna)

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None

        raw_delta = choices[0].get("delta") or choices[0].get("message")
        delta = raw_delta if isinstance(raw_delta, dict) else {}
        content = delta.get("content")
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        tool_delta = delta.get("tool_calls")
        generated_text = content or reasoning
        if self.first_usable_time is None and (generated_text or tool_delta):
            self.first_usable_time = time.perf_counter()
        if not generated_text:
            return None

        now = time.perf_counter()
        if self.first_content_time is None:
            self.first_content_time = now
        self.last_content_time = now

        chunk_tokens = _count_chunk_tokens(choices, generated_text)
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
        if self.end_of_stream_time == self.t0:
            self.end_of_stream_time = time.perf_counter()
        total_ms = (time.perf_counter() - self.t0) * 1000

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

        sample.pp_tokens = self.prompt_tokens
        sample.tg_tokens = generated_tokens
        sample.ttft_ms = ttft_ms
        sample.total_ms = total_ms
        sample.pp_tps = (
            (self.prompt_tokens / (ttft_ms / 1000)) if ttft_ms > 0 and self.prompt_tokens > 0 else 0
        )
        sample.token_timestamps = self.token_timestamps
        sample.mtp_chunks_detected = self.mtp_detected

        if gen_ms > 0 and generated_tokens > 1:
            sample.tg_tps = (generated_tokens - 1) / (gen_ms / 1000)
        elif gen_ms > 0 and generated_tokens > 0:
            sample.tg_tps = generated_tokens / (gen_ms / 1000)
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
    if tok_cfg is not None and (
        not tok_cfg._capability_probed
        or (_include_token_ids is None and tok_cfg.supports_return_token_ids is None)
    ):
        probe_lock = tok_cfg.capability_lock()
        await probe_lock.acquire()
        if tok_cfg._capability_probed and (
            _include_token_ids is not None or tok_cfg.supports_return_token_ids is not None
        ):
            probe_lock.release()
            probe_lock = None

    include_token_ids_override = _include_token_ids
    stripped_token_ids = False
    explicit_token_ids_rejection = False
    try:
        for _attempt in range(4):
            include_token_ids = (
                include_token_ids_override
                if include_token_ids_override is not None
                else tok_cfg is None or tok_cfg.supports_return_token_ids is not False
            )
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                (tok_cfg.output_token_field if tok_cfg else "max_tokens"): tg,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if not (tok_cfg is not None and tok_cfg.strip_sampling_params):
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
                        tok_cfg._capability_probed = True
                        if stripped_token_ids:
                            tok_cfg.supports_return_token_ids = False
                        elif include_token_ids and tok_cfg.supports_return_token_ids is None:
                            tok_cfg.supports_return_token_ids = True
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
                if (
                    max_tokens_retry_payload(
                        payload, error_response.status_code, error_response.text
                    )
                    is not None
                ):
                    if tok_cfg is None:
                        tok_cfg = TokenizerConfig()
                    tok_cfg.output_token_field = "max_completion_tokens"
                    continue
                if (
                    sampling_retry_payload(payload, error_response.status_code, error_response.text)
                    is not None
                ):
                    if tok_cfg is not None:
                        tok_cfg.strip_sampling_params = True
                    else:
                        tok_cfg = TokenizerConfig(strip_sampling_params=True)
                    continue
                allow_generic = tok_cfg is None or tok_cfg.supports_return_token_ids is None
                should_retry_token_ids, explicit = (
                    _is_return_token_ids_rejection(
                        error_response.status_code,
                        error_response.text,
                        allow_generic=allow_generic,
                    )
                    if include_token_ids
                    else (False, False)
                )
                if should_retry_token_ids:
                    include_token_ids_override = False
                    stripped_token_ids = True
                    explicit_token_ids_rejection = explicit_token_ids_rejection or explicit
                    if explicit and tok_cfg is not None:
                        tok_cfg.supports_return_token_ids = False
                    continue
                if stripped_token_ids and tok_cfg is not None and explicit_token_ids_rejection:
                    tok_cfg.supports_return_token_ids = False
                return ThroughputSample(
                    error=str(exc), total_ms=(time.perf_counter() - acc.t0) * 1000
                )
    finally:
        if probe_lock is not None and probe_lock.locked():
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
        method = "/tokenize" if tok_cfg.has_tokenize_endpoint else "probe"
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
