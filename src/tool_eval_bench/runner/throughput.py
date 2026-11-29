"""Server warm-up and streaming throughput measurement.

Provides llama-bench style pp/tg measurement using SSE streaming:
- warmup(): Prime the server with a small request before benchmarking.
- measure_single(): One streaming request → TTFT + pp t/s + tg t/s.
- run_throughput_matrix(): Sweep over depth × concurrency.

Uses the server's /tokenize endpoint (vLLM) for exact token counts,
falling back to calibration-based estimation for other backends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from tool_eval_bench.domain.engines import LLAMACPP
from tool_eval_bench.domain.measurement import MeasurementClient, MeasurementClientFactory
from tool_eval_bench.runner.spec_detection import detect_spec_decoding
from tool_eval_bench.utils.openai_compat import (
    completion_stream_error,
    max_tokens_retry_payload,
    output_token_limit_reached,
    sampling_retry_payload,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Filler text for prompt padding
# ---------------------------------------------------------------------------

_FILLER_PARAGRAPH = (
    "The server processed each request methodically, allocating memory for the "
    "key-value cache before any token generation could begin. During the prefill "
    "phase, every input token was evaluated in parallel, building the internal "
    "representation that would guide subsequent predictions. The attention "
    "mechanism compared each position against all previous positions, computing "
    "weighted scores that determined which context was most relevant for the "
    "next output. As the sequence grew longer, the computational cost scaled "
    "quadratically with the number of tokens, making efficient batching and "
    "memory management essential for maintaining acceptable throughput under "
    "production workloads. The scheduling algorithm balanced latency-sensitive "
    "interactive requests against throughput-optimized batch completions. "
)

# Default fallback — gets overridden by calibration
_DEFAULT_CHARS_PER_TOKEN = 4.0


@dataclass
class TokenizerConfig:
    """Calibration state for prompt building.

    Encapsulates per-model tokenizer data so the module is reentrant
    (safe for multi-model comparison without recalibration bugs).
    """

    chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN
    has_tokenize_endpoint: bool = False
    _filler_pool: str = ""
    _filler_pool_chars: int = 0
    # Confidence level for token count accuracy:
    #   "tokenize"  — exact counts from /tokenize endpoint (best)
    #   "probe"     — ratio estimated from a real request
    #   "heuristic" — 4 chars/token fallback (may be off by 20-40% for non-English text)
    calibration_confidence: str = "heuristic"
    # OpenAI-compatible endpoints disagree on the output-token field name.
    output_token_field: str = "max_tokens"
    # Per-run flag: ensures MTP detection is logged once per calibration
    # context instead of using module-level mutable state.
    mtp_warned: bool = False
    # ``return_token_ids`` is a useful vLLM/SGLang extension, but strict
    # OpenAI-compatible servers reject unknown request fields with 400/422.
    # ``None`` means capability is unknown and the field is probed once.
    supports_return_token_ids: bool | None = None
    strip_sampling_params: bool = False
    _capability_probed: bool = field(default=False, init=False, repr=False, compare=False)
    _capability_lock: asyncio.Lock | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def capability_lock(self) -> asyncio.Lock:
        """Return the per-config lock serializing initial capability probing."""
        if self._capability_lock is None:
            self._capability_lock = asyncio.Lock()
        return self._capability_lock

    def get_filler_pool(self, min_chars: int) -> str:
        """Return a cached filler text pool of at least min_chars length."""
        if self._filler_pool_chars >= min_chars:
            return self._filler_pool
        reps = max(1, min_chars // len(_FILLER_PARAGRAPH) + 1)
        self._filler_pool = _FILLER_PARAGRAPH * reps
        self._filler_pool_chars = len(self._filler_pool)
        return self._filler_pool


# ---------------------------------------------------------------------------
# Exact prompt building via /tokenize
# ---------------------------------------------------------------------------


async def _tokenize_text(
    client: MeasurementClient,
    base_url: str,
    model: str,
    text: str,
    api_key: str | None,
) -> int | None:
    """Count tokens via server's /tokenize endpoint. Returns None if unavailable."""
    try:
        measurement = client
        resp = await measurement.tokenize(model=model, text=text)
        if resp.status_code == 200:
            data = resp.json()
            count = data.get("count") or len(data.get("tokens", []))
            return count if count > 0 else None
    except Exception:
        logger.debug("/tokenize unavailable — expected for non-vLLM backends")
    return None


async def _build_exact_prompt(
    client: MeasurementClient,
    base_url: str,
    model: str,
    target_tokens: int,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
    role: str = "user",
) -> str:
    """Build a text that tokenizes to exactly target_tokens.

    Uses binary search with /tokenize to converge on the exact length.
    Falls back to heuristic if /tokenize is unavailable.
    """
    if not tok_cfg.has_tokenize_endpoint:
        return _build_filler_heuristic(target_tokens, tok_cfg)
    if target_tokens <= 0:
        return ""

    # Start with a rough estimate
    target_chars = int(target_tokens * tok_cfg.chars_per_token)

    # Get cached filler pool (at least 2× target to allow binary search)
    search_cap = max(target_chars * 2, 1)
    pool = tok_cfg.get_filler_pool(search_cap)

    # Binary search for the right character count, capped to 2x target so a
    # previously grown pool from a deep context cell does not coarsen steps.
    lo, hi = 1, min(len(pool), search_cap)
    best_text = pool[:target_chars]

    for _ in range(12):  # max 12 iterations for convergence
        if lo > hi:
            break
        mid = (lo + hi) // 2
        candidate = pool[:mid]
        count = await _tokenize_text(client, base_url, model, candidate, api_key)
        if count is None:
            tok_cfg.has_tokenize_endpoint = False
            return _build_filler_heuristic(target_tokens, tok_cfg)

        if count == target_tokens:
            return candidate
        elif count < target_tokens:
            lo = mid + 1
            best_text = candidate  # closest-from-below
        else:
            hi = mid - 1
            # Don't update best_text — this candidate overshot

    return best_text


def _build_filler_heuristic(target_tokens: int, tok_cfg: TokenizerConfig | None = None) -> str:
    """Build a text string of approximately target_tokens tokens (heuristic)."""
    cpt = tok_cfg.chars_per_token if tok_cfg else _DEFAULT_CHARS_PER_TOKEN
    target_chars = int(target_tokens * cpt)
    if tok_cfg:
        pool = tok_cfg.get_filler_pool(target_chars)
    else:
        reps = max(1, target_chars // len(_FILLER_PARAGRAPH) + 1)
        pool = _FILLER_PARAGRAPH * reps
    return pool[:target_chars]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


async def calibrate(
    client: MeasurementClient,
    base_url: str,
    model: str,
    api_key: str | None = None,
    tok_cfg: TokenizerConfig | None = None,
) -> TokenizerConfig:
    """Calibrate prompt building for accurate token counts.

    1. Try /tokenize endpoint for exact counts (preferred).
    2. Fall back to probe request + usage.prompt_tokens for ratio estimation.

    Returns a TokenizerConfig with the calibrated state.
    """
    cfg = tok_cfg or TokenizerConfig()

    # Try /tokenize first
    probe_text = _FILLER_PARAGRAPH * 3
    token_count = await _tokenize_text(client, base_url, model, probe_text, api_key)
    if token_count and token_count > 10:
        cfg.has_tokenize_endpoint = True
        cfg.calibration_confidence = "tokenize"
        cfg.chars_per_token = len(probe_text) / token_count
        logger.info(
            "Calibrated via /tokenize: %.2f chars/token (%d chars → %d tokens)",
            cfg.chars_per_token,
            len(probe_text),
            token_count,
        )
        return cfg

    # Fallback: send a real request and read usage.prompt_tokens
    logger.info("/tokenize not available, falling back to probe request calibration")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": probe_text}],
        cfg.output_token_field: 1,
    }
    if not cfg.strip_sampling_params:
        payload["temperature"] = 0.0
    try:
        measurement = client
        for _ in range(3):
            resp = await measurement.completion(payload)
            if resp.status_code not in _REJECTION_STATUS_CODES:
                break
            if (
                retry_payload := max_tokens_retry_payload(payload, resp.status_code, resp.text)
            ) is not None:
                cfg.output_token_field = "max_completion_tokens"
                payload = retry_payload
            elif (
                retry_payload := sampling_retry_payload(payload, resp.status_code, resp.text)
            ) is not None:
                cfg.strip_sampling_params = True
                payload = retry_payload
            else:
                break
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") if isinstance(data, dict) else None
        raw_pt = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0
        prompt_tokens = int(raw_pt) if isinstance(raw_pt, (int, float)) else 0
        if prompt_tokens > 10:
            content_tokens = prompt_tokens - 4  # subtract chat template overhead
            cfg.chars_per_token = len(probe_text) / content_tokens
            cfg.calibration_confidence = "probe"
            logger.info(
                "Calibrated via probe: %.2f chars/token (%d chars → %d pt)",
                cfg.chars_per_token,
                len(probe_text),
                prompt_tokens,
            )
            return cfg
    except Exception as exc:
        logger.warning("Calibration failed: %s — using default", exc)

    logger.warning(
        "Token calibration fell back to heuristic (%.1f chars/token). "
        "pp t/s figures may be inaccurate by 20-40%% for non-English models.",
        cfg.chars_per_token,
    )
    return cfg


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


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
    # Calibration confidence — propagated from TokenizerConfig so reports can warn
    # when token counts are heuristic estimates rather than exact measurements.
    calibration_confidence: str = "heuristic"  # "tokenize" | "probe" | "heuristic"
    # Per-token timestamps for accurate peak t/s calculation.
    # Each entry is the (real or interpolated) perf_counter time a token arrived.
    # Populated by _stream_one when token_ids are available in SSE chunks.
    token_timestamps: list[float] = field(default_factory=list)
    # Whether multi-token chunks were detected (MTP / speculative decoding).
    mtp_chunks_detected: bool = False
    # Per-request speculative decoding stats from llama.cpp timings object.
    # llama.cpp doesn't expose spec decode counters in Prometheus /metrics;
    # instead it embeds draft_n/draft_n_accepted in the response timings.
    draft_n: int | None = None  # tokens drafted (llama.cpp timings)
    draft_n_accepted: int | None = None  # tokens accepted (llama.cpp timings)
    # llama.cpp omits draft_n when nothing was drafted, so a timings object
    # without draft_n means zero drafts rather than "unreported".
    timings_present: bool = False
    # vLLM ``--per-request-spec-decode-metrics``: the raw
    # ``metrics.speculative_decoding`` object from the final usage chunk.
    # Kept raw here; ``runner.speculative`` owns the typed parse.
    spec_decode_metrics: dict[str, Any] | None = None
    tensorfold_spec_metrics: dict[str, Any] | None = None
    # Splash's raw ``metrics.speculation`` object: request-local draft counts
    # and draft cycles, present only when the request drafted.
    splash_spec_metrics: dict[str, Any] | None = None
    # The streamed response's own ``Server`` header, the engine's name for
    # itself on this very response.
    server_header: str | None = None
    # True when single-stream prefill was estimated from e2e_ttft because
    # llama-benchy counted a pre-content stream chunk as its first response.
    # Reports mark such rows with an asterisk.
    pp_estimated: bool = False
    # Mean output tokens per successful llama-benchy request in this cell.
    # ``tg_tokens`` stays the configured value because it is the cell key and
    # the row label; a model that stops early generates fewer. None when the
    # run emitted no per-request progress events. Under prefix caching the
    # context-load and inference rows share a cell key, so both carry the mean
    # over the requests of both phases.
    observed_tg_tokens: float | None = None
    # True for the context-load row llama-benchy adds under
    # ``--enable-prefix-caching``. It shares every other coordinate with the
    # inference row that follows it.
    is_context_prefill: bool = False
    # llama-benchy's mean per-request decode rate for a concurrent cell, where
    # ``tg_tps`` is the batch total. None at concurrency 1, where the two are
    # the same number and ``tg_tps`` already holds it.
    tg_req_tps: float | None = None

    @property
    def effective_tg_tps(self) -> float:
        """Output tokens ÷ wall-clock generation time.

        Unlike ``tg_tps`` (measured from stream inter-token timing), this
        metric captures the full benefit of speculative decoding and MTP
        since it measures what the user actually experiences.  For standard
        autoregressive decoding the two values should be similar; for
        spec-decode-enabled servers ``effective_tg_tps`` can be significantly
        higher.
        """
        if self.total_ms > 0 and self.tg_tokens > 0:
            gen_ms = self.total_ms - self.ttft_ms if self.ttft_ms > 0 else self.total_ms
            if gen_ms > 0:
                return self.tg_tokens / (gen_ms / 1000)
        return 0.0

    @property
    def peak_tg_tps(self) -> float:
        """Peak token generation t/s over any 1-second sliding window.

        Requires ``token_timestamps`` to be populated.  Returns 0.0 if
        fewer than 2 timestamps are available.
        """
        if len(self.token_timestamps) < 2:
            return 0.0
        ts = sorted(self.token_timestamps)
        total_dur = ts[-1] - ts[0]
        if total_dur <= 0:
            return 0.0
        # If the entire generation fits in < 1 second, use actual duration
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
        return float(max_tokens)  # tokens in best 1-second window

    @property
    def label_pp(self) -> int:
        """PP value for display labels: requested value if set, else actual."""
        return self.requested_pp if self.requested_pp else self.pp_tokens

    @property
    def label_depth(self) -> int:
        """Depth value for display labels: requested value if set, else actual."""
        return self.requested_depth if self.requested_depth else self.depth

    def to_result(self) -> dict[str, Any]:
        """The measurements a ``--perf-only`` run stores for this cell.

        The fields the throughput report prints, with floats raw rather than
        rounded. Error text is not part of it: a failed cell is only counted,
        because the message can quote the server URL. Per-token timestamps and
        the raw spec-decode payloads are left out; llama-benchy, which produces
        these samples, never fills them. ``observed_tg_tokens``,
        ``is_context_prefill``, and ``tg_req_tps`` appear only when they carry
        information, so rows from other producers keep their shape.
        """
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
    latency_ms: float = 0.0  # network/server latency estimate
    samples: list[ThroughputSample] = field(default_factory=list)
    # Set to True if speculative decoding was detected on the server during
    # this run. When True, the CLI will suggest running --spec-bench.
    spec_decoding_detected: bool = False
    spec_decoding_method: str = ""  # e.g. "mtp", "ngram", "eagle", or ""


# Callback type for throughput sample events
OnThroughputSample = Callable[[ThroughputSample, int, int], Awaitable[None]]
"""(sample, index, total) → called after each throughput measurement."""


# ---------------------------------------------------------------------------
# Latency estimation
# ---------------------------------------------------------------------------


async def estimate_latency(
    client: MeasurementClient,
    base_url: str,
    api_key: str | None = None,
    rounds: int = 3,
) -> float:
    """Estimate network latency by calling /v1/models repeatedly.

    Returns median latency in milliseconds.
    """
    measurement = client
    times: list[float] = []

    for _ in range(rounds):
        t0 = time.perf_counter()
        try:
            resp = await measurement.models()
            resp.raise_for_status()
        except Exception:
            logger.debug("Latency probe round failed, skipping")
            continue  # latency probe failure — skip this round
        times.append((time.perf_counter() - t0) * 1000)

    if not times:
        return 0.0
    times.sort()
    return times[len(times) // 2]


# ---------------------------------------------------------------------------
# Warm-up
# ---------------------------------------------------------------------------


WARMUP_MAX_TOKENS = 4

# Thinking/reasoning models (Qwen3.x, QwQ, Gemini 3, …) can spend a long time in
# an internal chain-of-thought phase before emitting visible tokens.  Warm-up
# only needs to prime the KV cache, so it asks for thinking to be turned off.
# vLLM and friends read ``chat_template_kwargs``; the Gemini adapter maps the
# same key onto ``generationConfig.thinkingConfig``.
WARMUP_EXTRA_PARAMS: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}

# Hints that speed warm-up up but are not part of any endpoint's contract.
# Strict endpoints (notably Gemini's OpenAI-compatibility layer) reject unknown
# request fields outright with HTTP 400 rather than ignoring them.
_OPTIONAL_WARMUP_KEYS = ("chat_template_kwargs", "extra_body")
_REJECTION_STATUS_CODES = (400, 422)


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
    """Send a trivial completion to prime the server.

    Returns elapsed time in milliseconds.

    ``request`` overrides the (url, payload, headers) triple, so callers that
    know the endpoint's wire format can supply a non-OpenAI request.  If the
    endpoint rejects the payload outright, warm-up retries once without the
    optional speed hints before giving up.
    """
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
        measurement = client
        # Up to 3 compatibility rewrites (max_tokens, sampling, optional hints) plus initial try.
        for _ in range(4):
            resp = await measurement.completion(payload)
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
    # Note: warmup intentionally uses its own client since it runs
    # before the throughput sweep and has a much longer timeout.


# ---------------------------------------------------------------------------
# MTP-aware token counting helpers
# ---------------------------------------------------------------------------


def _count_chunk_tokens(
    choices: list[dict[str, Any]],
    content: str,
) -> int:
    """Count actual tokens in a single SSE chunk.

    Strategy (mirrors llama-benchy's approach):
    1. If the server includes ``token_ids`` in the choice, use its length
       for an exact count.  vLLM/SGLang send this when ``return_token_ids``
       is in the request.
    2. Fall back to 1 token per chunk (standard autoregressive streaming).

    Returns the number of tokens in this chunk (≥ 1).
    """
    if choices and isinstance(choices[0], dict):
        token_ids = choices[0].get("token_ids")
        if token_ids and isinstance(token_ids, list):
            return len(token_ids)
    return 1


def _sse_payload(line: str) -> str | None:
    """Return the payload from an SSE data line, with or without a space."""
    if not line.startswith("data:"):
        return None
    payload = line[5:]
    return payload[1:] if payload.startswith(" ") else payload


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


# ---------------------------------------------------------------------------
# Single streaming measurement
# ---------------------------------------------------------------------------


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
    """Execute a single streaming request and collect timing data.

    Timing strategy:
    - **first_usable_time**: timestamp of the first SSE delta carrying generated
      content, reasoning, or a tool call.  HTTP headers can arrive before model
      output and are intentionally not used as TTFT.
    - **first_content_time / last_content_time**: timestamps of the first and
      last SSE chunks that carry ``delta.content``.  When the server streams
      token-by-token, ``last - first`` gives accurate inter-token generation
      time.
    - **end_of_stream_time**: timestamp of the ``[DONE]`` sentinel (or the
      last data line).  Used as a fallback generation window when all content
      arrives in a single chunk (``first == last``).

    Multi-token prediction (MTP) handling:
    - Reads ``token_ids`` from each SSE chunk to determine how many tokens
      arrived per event (1 for standard AR, 2-4+ for MTP/DFlash).
    - Interpolates per-token timestamps within multi-token chunks so that
      ``tg_tps`` and ``peak_tg_tps`` reflect the true generation speed.

    The generation speed (``tg_tps``) prefers inter-content-chunk timing, then
    falls back to ``end_of_stream - first_usable_time``, ensuring a non-zero
    measurement even when the server flushes everything in one burst.
    """
    sample = ThroughputSample()
    t0 = time.perf_counter()
    first_usable_time: float | None = None
    first_content_time: float | None = None
    last_content_time: float = t0
    end_of_stream_time: float = t0
    stream_token_count = 0
    server_completion_tokens = 0
    prompt_tokens = 0
    token_timestamps: list[float] = []
    mtp_detected = False

    measurement = client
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
                # Request token IDs for accurate MTP counting.  This is a vLLM/SGLang
                # extension, so strict OpenAI-compatible servers may reject it.
                payload["return_token_ids"] = True

            t0 = time.perf_counter()
            first_usable_time = None
            first_content_time = None
            last_content_time = t0
            end_of_stream_time = t0
            stream_token_count = 0
            server_completion_tokens = 0
            prompt_tokens = 0
            token_timestamps = []
            mtp_detected = False

            try:
                async with measurement.stream_completion(payload) as response:
                    if response.status_code >= 400:
                        # Read the error body while the stream is open. Leaving the
                        # ``async with`` closes it, and the retry checks below need
                        # the body text.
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

                    pending_data: list[str] = []
                    async for raw_line in _completion_lines(response):
                        data_payload = _sse_payload(raw_line)
                        if data_payload is None:
                            if raw_line == "" or raw_line.startswith(("event:", "id:", "retry:")):
                                pending_data.clear()
                            continue
                        data_str = data_payload.strip()
                        if data_str == "[DONE]":
                            pending_data.clear()
                            end_of_stream_time = time.perf_counter()
                            break

                        if not pending_data:
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                if data_str.startswith("{"):
                                    pending_data.append(data_payload)
                                continue
                        else:
                            combined = "\n".join([*pending_data, data_payload])
                            try:
                                chunk = json.loads(combined)
                                pending_data.clear()
                            except json.JSONDecodeError:
                                pending_data.append(data_payload)
                                continue

                        if not isinstance(chunk, dict):
                            continue

                        error = completion_stream_error(chunk)
                        if error is not None:
                            status, message = error
                            return ThroughputSample(
                                error=f"[server error {status}] {message}",
                                total_ms=(time.perf_counter() - t0) * 1000,
                            )

                        # Check for usage in final chunk
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            raw_pt = usage.get("prompt_tokens")
                            if isinstance(raw_pt, int) and raw_pt >= 0:
                                prompt_tokens = raw_pt
                            raw_ct = usage.get("completion_tokens")
                            if isinstance(raw_ct, int) and raw_ct > 0:
                                server_completion_tokens = raw_ct

                        # vLLM per-request spec decode metrics ride on the same
                        # final chunk as usage, and only when include_usage is set.
                        metrics = chunk.get("metrics")
                        if isinstance(metrics, dict):
                            spec_metrics = metrics.get("speculative_decoding")
                            if isinstance(spec_metrics, dict):
                                sample.spec_decode_metrics = spec_metrics
                            # Splash puts its request-local counts in the same
                            # metrics object, under its own key.
                            splash_metrics = metrics.get("speculation")
                            if isinstance(splash_metrics, dict):
                                sample.splash_spec_metrics = splash_metrics

                        # MLX carries speculative counters separately; CUDA puts
                        # engine stats in tensorfold. Neither exposes spec-step counts.
                        tensorfold = chunk.get("speculative", chunk.get("tensorfold"))
                        if isinstance(tensorfold, dict):
                            sample.tensorfold_spec_metrics = tensorfold

                        # llama.cpp embeds speculative decoding stats in timings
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
                        if (
                            not isinstance(choices, list)
                            or not choices
                            or not isinstance(choices[0], dict)
                        ):
                            continue

                        # Some OpenAI-compatible endpoints accept ``stream=true``
                        # but return a normal JSON completion. Treat its ``message``
                        # as one generated event instead of scoring zero tokens.
                        raw_delta = choices[0].get("delta") or choices[0].get("message")
                        delta = raw_delta if isinstance(raw_delta, dict) else {}
                        content = delta.get("content")
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        tool_delta = delta.get("tool_calls")
                        generated_text = content or reasoning
                        if first_usable_time is None and (generated_text or tool_delta):
                            first_usable_time = time.perf_counter()
                        if generated_text:
                            now = time.perf_counter()
                            if first_content_time is None:
                                first_content_time = now
                            last_content_time = now

                            # Count actual tokens in this chunk (MTP-aware)
                            chunk_tokens = _count_chunk_tokens(choices, generated_text)
                            stream_token_count += chunk_tokens

                            if chunk_tokens > 1:
                                mtp_detected = True

                            # Build per-token timestamps.
                            # Single-token chunks get the chunk arrival time directly.
                            # Multi-token chunks (MTP) get interpolated timestamps
                            # spread evenly across the time window since the last
                            # recorded timestamp.
                            if chunk_tokens == 1:
                                token_timestamps.append(now)
                            else:
                                prev_ts = (
                                    token_timestamps[-1]
                                    if token_timestamps
                                    else (first_content_time or t0)
                                )
                                time_window = now - prev_ts
                                for i in range(chunk_tokens):
                                    ts = prev_ts + (time_window * (i + 1) / chunk_tokens)
                                    token_timestamps.append(ts)

                    # If [DONE] was never received (unusual), use last timestamp
                    if end_of_stream_time == t0:
                        end_of_stream_time = time.perf_counter()
                    break

            except Exception as exc:
                # The measurement port deliberately does not expose a concrete HTTP
                # exception type. Adapters may surface native errors that carry a
                # response with the standard status/body facts below.
                error_response: Any = getattr(exc, "response", None)
                if error_response is None:
                    elapsed = (time.perf_counter() - t0) * 1000
                    return ThroughputSample(error=str(exc), total_ms=elapsed)
                await error_response.aread()
                retry_payload = max_tokens_retry_payload(
                    payload, error_response.status_code, error_response.text
                )
                if retry_payload is not None:
                    if tok_cfg is None:
                        tok_cfg = TokenizerConfig()
                    tok_cfg.output_token_field = "max_completion_tokens"
                    continue
                sampling_retry = sampling_retry_payload(
                    payload, error_response.status_code, error_response.text
                )
                if sampling_retry is not None:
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
                elapsed = (time.perf_counter() - t0) * 1000
                return ThroughputSample(error=str(exc), total_ms=elapsed)
    finally:
        if probe_lock is not None and probe_lock.locked():
            probe_lock.release()
    total_ms = (time.perf_counter() - t0) * 1000

    # Log MTP detection once per run (via tok_cfg to avoid module-level state)
    if mtp_detected and tok_cfg is not None and not tok_cfg.mtp_warned:
        tok_cfg.mtp_warned = True
        logger.info(
            "Multi-token prediction (MTP) detected: SSE chunks contain "
            "multiple token_ids. Token counts and timing are MTP-aware."
        )

    # TTFT must end at the first generated content, reasoning, or tool delta.
    # HTTP headers can arrive before the server flushes any model output, so
    # measuring them understates prefill latency on buffered or delayed streams.
    if first_usable_time is not None:
        ttft_ms = (first_usable_time - t0) * 1000
    else:
        ttft_ms = total_ms

    # Use server-reported count when available, fall back to stream-counted
    # tokens (now MTP-aware — counts actual token_ids per chunk).
    generated_tokens = (
        server_completion_tokens if server_completion_tokens > 0 else stream_token_count
    )

    # Generation time: prefer inter-content-chunk timing (most precise when
    # the server streams one token per SSE event).  When MTP is active, we
    # use the interpolated token timestamps for a more accurate window.
    gen_ms = 0.0
    if len(token_timestamps) >= 2:
        gen_ms = (token_timestamps[-1] - token_timestamps[0]) * 1000
    elif first_content_time is not None and last_content_time > first_content_time:
        gen_ms = (last_content_time - first_content_time) * 1000

    # Fallback: use the window from first usable output to end of
    # stream.  This captures generation time even when all content arrives in
    # a single SSE chunk.
    if gen_ms <= 0 and generated_tokens > 0:
        ref_time = first_usable_time or first_content_time or t0
        gen_ms = (end_of_stream_time - ref_time) * 1000

    sample.pp_tokens = prompt_tokens
    sample.tg_tokens = generated_tokens
    sample.ttft_ms = ttft_ms
    sample.total_ms = total_ms
    sample.pp_tps = (prompt_tokens / (ttft_ms / 1000)) if ttft_ms > 0 and prompt_tokens > 0 else 0
    sample.token_timestamps = token_timestamps
    sample.mtp_chunks_detected = mtp_detected

    # Compute tg_tps from the best available generation timing
    if gen_ms > 0 and generated_tokens > 1:
        sample.tg_tps = (generated_tokens - 1) / (gen_ms / 1000)
    elif gen_ms > 0 and generated_tokens > 0:
        sample.tg_tps = generated_tokens / (gen_ms / 1000)
    return sample


async def _build_depth_system_text(
    client: MeasurementClient,
    base_url: str,
    model: str,
    depth: int,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
) -> str:
    """System message carrying ``depth`` tokens of context (or the plain default at 0)."""
    if depth <= 0:
        return "You are a helpful assistant. Continue the text provided by the user."
    if tok_cfg.has_tokenize_endpoint:
        return await _build_exact_prompt(client, base_url, model, depth, api_key, tok_cfg, "system")
    return _build_filler_heuristic(depth, tok_cfg)


async def _build_messages(
    client: MeasurementClient,
    base_url: str,
    model: str,
    pp: int,
    depth: int,
    api_key: str | None,
    tok_cfg: TokenizerConfig,
) -> list[dict[str, Any]]:
    """Build the messages list with exact token counts where possible."""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": await _build_depth_system_text(
                client, base_url, model, depth, api_key, tok_cfg
            ),
        }
    ]

    if tok_cfg.has_tokenize_endpoint:
        user_text = await _build_exact_prompt(
            client,
            base_url,
            model,
            pp,
            api_key,
            tok_cfg,
            "user",
        )
    else:
        user_text = _build_filler_heuristic(pp, tok_cfg)
    messages.append({"role": "user", "content": user_text})

    return messages


def _with_request_nonce(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of *messages* with a unique per-request prefix nonce.

    Throughput sweeps repeat identical prompts across runs and concurrency
    slots; prefixing a fresh token-0 nonce prevents server prefix-cache hits
    from under-reporting ``ttft_ms`` and over-reporting ``pp_tps``.
    """
    nonce = secrets.token_hex(6)
    copied = [dict(msg) for msg in messages]
    if copied:
        copied[0]["content"] = f"[ref:{nonce}] {copied[0].get('content', '')}"
    return copied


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

    # Build base messages (exact token count), then vary per-request prefix
    # nonce so concurrent slots do not share a KV prefix cache.
    base_messages = await _build_messages(client, base_url, model, pp, depth, api_key, tok_cfg)

    # Launch N requests in parallel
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
    # Convert any bare exceptions to error samples
    results: list[ThroughputSample] = [
        r
        if isinstance(r, ThroughputSample)
        else ThroughputSample(error=str(r), concurrency=concurrency)
        for r in raw_results
    ]
    total_wall_ms = (time.perf_counter() - t0) * 1000

    # Aggregate
    errors: list[ThroughputSample] = [r for r in results if r.error]
    successes: list[ThroughputSample] = [r for r in results if not r.error]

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

    # Average per-request metrics
    avg_ttft = sum(s.ttft_ms for s in successes) / len(successes)
    total_tg_tokens = sum(s.tg_tokens for s in successes)
    avg_pp_tokens = sum(s.pp_tokens for s in successes) / len(successes)

    # Aggregate throughput: total tokens / wall clock time
    total_tg_tps = (total_tg_tokens / (total_wall_ms / 1000)) if total_wall_ms > 0 else 0

    return ThroughputSample(
        pp_tokens=int(avg_pp_tokens),
        tg_tokens=total_tg_tokens,
        depth=depth,
        concurrency=concurrency,
        ttft_ms=avg_ttft,
        total_ms=total_wall_ms,
        pp_tps=sum(s.pp_tps for s in successes) / len(successes),
        tg_tps=total_tg_tps,  # aggregate throughput
        requested_pp=pp,
        requested_depth=depth,
    )


# ---------------------------------------------------------------------------
# Matrix sweep
# ---------------------------------------------------------------------------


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
    """Run the full depth × concurrency sweep.

    Sweep order: all concurrency levels at depth 0, then depth 1, etc.
    Within each depth: c1, c2, c4... (ascending concurrency).

    Calls `on_sample(sample, idx, total)` after each measurement.

    Also probes /metrics for speculative decoding counters. If spec decode is
    active, ThroughputMatrixResult.spec_decoding_detected is set to True and
    the CLI will suggest running --spec-bench for acceptance rate metrics.
    """
    depths = depths or [0, 4096, 8192]
    concurrency_levels = concurrency_levels or [1, 2, 4]

    # Warm up first and retain any endpoint capability learned from its response.
    tok_cfg = TokenizerConfig()
    warmup_ms = await warmup(
        base_url, model, api_key, client_factory=client_factory, tok_cfg=tok_cfg
    )

    # Shared client for all throughput measurements
    async with client_factory(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_connections=50,
        max_keepalive_connections=20,
    ) as client:
        # Calibrate tokenizer ratio + detect /tokenize
        tok_cfg = await calibrate(client, base_url, model, api_key, tok_cfg)
        method = "/tokenize" if tok_cfg.has_tokenize_endpoint else "probe"
        logger.info(
            "Using %.2f chars/token (%s) for prompt building", tok_cfg.chars_per_token, method
        )

        # Probe for speculative decoding (async, non-blocking — best effort)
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
                # Another engine with per-request draft counts (Splash) whose
                # always-rendered draft counters are still zero.
                logger.info(
                    "%s backend detected; its draft counters are zero. If speculative "
                    "decoding is enabled, run with --spec-bench to measure acceptance "
                    "rate and effective t/s from per-request draft counts.",
                    spec_info.engine_name,
                )
            elif spec_info.has_per_request_timings:
                # llama.cpp detected — spec decode may be active but we can't
                # confirm from /metrics alone. Hint the user.
                logger.info(
                    "llama.cpp backend detected. If speculative decoding is enabled, "
                    "run with --spec-bench --spec-method=mtp to measure acceptance rate "
                    "and effective t/s via per-request timings.",
                )
        except Exception as exc:
            logger.debug("Spec decode detection during throughput: %s", exc)

        # Estimate latency
        latency_ms = await estimate_latency(client, base_url, api_key)

        result = ThroughputMatrixResult(
            model=model,
            base_url=base_url,
            warmup_ms=warmup_ms,
            latency_ms=latency_ms,
            spec_decoding_detected=spec_detected,
            spec_decoding_method=spec_method_name,
        )

        # Sweep: concurrency ascending within each depth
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
