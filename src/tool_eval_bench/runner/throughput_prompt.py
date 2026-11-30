"""Prompt building, tokenization, and calibration for throughput benchmarks."""

from __future__ import annotations

import asyncio
import logging
import secrets
from dataclasses import dataclass, field
from typing import Any

from tool_eval_bench.domain.measurement import MeasurementClient
from tool_eval_bench.utils.openai_compat import max_tokens_retry_payload, sampling_retry_payload

logger = logging.getLogger(__name__)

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

# Default fallback, overridden by calibration.
_DEFAULT_CHARS_PER_TOKEN = 4.0
_REJECTION_STATUS_CODES = (400, 422)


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
    # Confidence level: "tokenize" | "probe" | "heuristic"
    calibration_confidence: str = "heuristic"
    output_token_field: str = "max_tokens"
    mtp_warned: bool = False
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


async def _tokenize_text(
    client: MeasurementClient,
    base_url: str,
    model: str,
    text: str,
    api_key: str | None,
) -> int | None:
    """Count tokens via server's /tokenize endpoint. Returns None if unavailable."""
    try:
        resp = await client.tokenize(model=model, text=text)
        if resp.status_code == 200:
            data = resp.json()
            count = data.get("count") or len(data.get("tokens", []))
            return count if count > 0 else None
    except Exception:
        logger.debug("/tokenize unavailable (expected for non-vLLM backends)")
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
    """Build a text that tokenizes to approximately exact target_tokens via /tokenize."""
    if not tok_cfg.has_tokenize_endpoint:
        return _build_filler_heuristic(target_tokens, tok_cfg)
    if target_tokens <= 0:
        return ""

    target_chars = int(target_tokens * tok_cfg.chars_per_token)
    search_cap = max(target_chars * 2, 1)
    pool = tok_cfg.get_filler_pool(search_cap)

    lo, hi = 1, min(len(pool), search_cap)
    best_text = pool[:target_chars]

    for _ in range(12):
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
        if count < target_tokens:
            lo = mid + 1
            best_text = candidate
        else:
            hi = mid - 1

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


async def calibrate(
    client: MeasurementClient,
    base_url: str,
    model: str,
    api_key: str | None = None,
    tok_cfg: TokenizerConfig | None = None,
) -> TokenizerConfig:
    """Calibrate prompt building via /tokenize or a fallback probe completion."""
    cfg = tok_cfg or TokenizerConfig()

    probe_text = _FILLER_PARAGRAPH * 3
    token_count = await _tokenize_text(client, base_url, model, probe_text, api_key)
    if token_count and token_count > 10:
        cfg.has_tokenize_endpoint = True
        cfg.calibration_confidence = "tokenize"
        cfg.chars_per_token = len(probe_text) / token_count
        logger.info(
            "Calibrated via /tokenize: %.2f chars/token (%d chars -> %d tokens)",
            cfg.chars_per_token,
            len(probe_text),
            token_count,
        )
        return cfg

    logger.info("/tokenize not available, falling back to probe request calibration")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": probe_text}],
        cfg.output_token_field: 1,
    }
    if not cfg.strip_sampling_params:
        payload["temperature"] = 0.0
    try:
        for _ in range(3):
            resp = await client.completion(payload)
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
            content_tokens = prompt_tokens - 4
            cfg.chars_per_token = len(probe_text) / content_tokens
            cfg.calibration_confidence = "probe"
            logger.info(
                "Calibrated via probe: %.2f chars/token (%d chars -> %d pt)",
                cfg.chars_per_token,
                len(probe_text),
                prompt_tokens,
            )
            return cfg
    except Exception as exc:
        logger.warning("Calibration failed: %s (using default)", exc)

    logger.warning(
        "Token calibration fell back to heuristic (%.1f chars/token). "
        "pp t/s figures may be inaccurate by 20-40%% for non-English models.",
        cfg.chars_per_token,
    )
    return cfg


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
        user_text = await _build_exact_prompt(client, base_url, model, pp, api_key, tok_cfg, "user")
    else:
        user_text = _build_filler_heuristic(pp, tok_cfg)
    messages.append({"role": "user", "content": user_text})
    return messages


def _with_request_nonce(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of *messages* with a unique per-request prefix nonce."""
    nonce = secrets.token_hex(6)
    copied = [dict(msg) for msg in messages]
    if copied:
        copied[0]["content"] = f"[ref:{nonce}] {copied[0].get('content', '')}"
    return copied
