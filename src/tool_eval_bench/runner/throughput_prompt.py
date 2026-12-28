"""Prompt building, tokenization, and calibration for throughput benchmarks."""

from __future__ import annotations

import asyncio
import logging
import secrets
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from tool_eval_bench.domain.measurement import MeasurementClient, parse_tokenize_count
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
_DEFAULT_OUTPUT_TOKEN_FIELD = "max_tokens"
_REJECTION_STATUS_CODES = (400, 422)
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


class CalibrationState(Enum):
    """Single source of truth for prompt-token calibration confidence."""

    TOKENIZE = "tokenize"
    PROBE = "probe"
    HEURISTIC = "heuristic"


class CapabilityProbeState(Enum):
    """Lifecycle state of endpoint ``return_token_ids`` capability probing."""

    UNPROBED = "unprobed"
    PROBING = "probing"
    PROBED = "probed"


class KnobSupport(Enum):
    """Tri-state support status for a probed endpoint request parameter."""

    UNKNOWN = "unknown"
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


@dataclass
class PendingCapabilityUpdates:
    """Staged capability discoveries for one request, committed atomically."""

    max_tokens_support: KnobSupport | None = None
    sampling_params_support: KnobSupport | None = None
    return_token_ids_support: KnobSupport | None = None
    return_token_ids_explicit: bool = False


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
class TokenizerConfig:
    """Calibration and endpoint capability state for prompt building.

    Encapsulates per-model tokenizer data so the module is reentrant
    (safe for multi-model comparison without recalibration bugs).
    """

    chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN
    calibration_state: CalibrationState = CalibrationState.HEURISTIC
    _filler_pool: str = ""
    _filler_pool_chars: int = 0
    capability_state: CapabilityProbeState = CapabilityProbeState.UNPROBED
    max_tokens_support: KnobSupport = KnobSupport.UNKNOWN
    sampling_params_support: KnobSupport = KnobSupport.UNKNOWN
    return_token_ids_support: KnobSupport = KnobSupport.UNKNOWN
    mtp_warned: bool = False
    _capability_lock: asyncio.Lock | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _exact_prompt_cache: dict[tuple[str, str, int], str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __init__(
        self,
        chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN,
        has_tokenize_endpoint: bool = False,
        _filler_pool: str = "",
        _filler_pool_chars: int = 0,
        calibration_state: CalibrationState | None = None,
        output_token_field: str = _DEFAULT_OUTPUT_TOKEN_FIELD,
        mtp_warned: bool = False,
        supports_return_token_ids: bool | None = None,
        strip_sampling_params: bool = False,
    ) -> None:
        self.chars_per_token = chars_per_token
        if calibration_state is not None:
            self.calibration_state = calibration_state
        elif has_tokenize_endpoint:
            self.calibration_state = CalibrationState.TOKENIZE
        else:
            self.calibration_state = CalibrationState.HEURISTIC
        self._filler_pool = _filler_pool
        self._filler_pool_chars = _filler_pool_chars
        self.max_tokens_support = (
            KnobSupport.UNSUPPORTED
            if output_token_field == "max_completion_tokens"
            else KnobSupport.UNKNOWN
        )
        self.sampling_params_support = (
            KnobSupport.UNSUPPORTED if strip_sampling_params else KnobSupport.UNKNOWN
        )
        if supports_return_token_ids is True:
            self.return_token_ids_support = KnobSupport.SUPPORTED
            self.capability_state = CapabilityProbeState.PROBED
        elif supports_return_token_ids is False:
            self.return_token_ids_support = KnobSupport.UNSUPPORTED
            self.capability_state = CapabilityProbeState.PROBED
        else:
            self.return_token_ids_support = KnobSupport.UNKNOWN
            self.capability_state = CapabilityProbeState.UNPROBED
        self.mtp_warned = mtp_warned
        self._capability_lock = None
        self._exact_prompt_cache = {}

    @property
    def has_tokenize_endpoint(self) -> bool:
        """Whether ``/tokenize`` is the active calibration source."""
        return self.calibration_state is CalibrationState.TOKENIZE

    @property
    def calibration_confidence(self) -> str:
        """String confidence label derived from ``calibration_state``."""
        return self.calibration_state.value

    @property
    def output_token_field(self) -> str:
        """Preferred output-token budget key for chat completions."""
        return (
            "max_completion_tokens"
            if self.max_tokens_support is KnobSupport.UNSUPPORTED
            else "max_tokens"
        )

    @property
    def strip_sampling_params(self) -> bool:
        """Whether sampling parameters like ``temperature`` must be omitted."""
        return self.sampling_params_support is KnobSupport.UNSUPPORTED

    @property
    def supports_return_token_ids(self) -> bool | None:
        """Tri-state ``return_token_ids`` support mapped to ``bool | None``."""
        if self.return_token_ids_support is KnobSupport.SUPPORTED:
            return True
        if self.return_token_ids_support is KnobSupport.UNSUPPORTED:
            return False
        return None

    def downgrade_to_heuristic(self) -> None:
        """Transition calibration state to heuristic so flag and confidence stay synced."""
        self.calibration_state = CalibrationState.HEURISTIC
        self._exact_prompt_cache.clear()

    def capability_lock(self) -> asyncio.Lock:
        """Return the per-config lock serializing initial capability probing."""
        if self._capability_lock is None:
            self._capability_lock = asyncio.Lock()
        return self._capability_lock

    def needs_capability_probe(self, include_token_ids_override: bool | None) -> bool:
        """Return whether a request should serialize behind ``capability_lock``."""
        if include_token_ids_override is False:
            return (
                self.max_tokens_support is KnobSupport.UNKNOWN
                or self.sampling_params_support is KnobSupport.UNKNOWN
            )
        return (
            self.capability_state is not CapabilityProbeState.PROBED
            or self.return_token_ids_support is KnobSupport.UNKNOWN
        )

    async def commit_capabilities(
        self,
        pending: PendingCapabilityUpdates,
        *,
        sent_max_tokens: bool = False,
        sent_sampling: bool = False,
        requested_token_ids: bool = False,
        lock_held: bool = False,
    ) -> None:
        """Commit confirmed 2xx capability discoveries under ``capability_lock``."""

        def _apply() -> None:
            if pending.max_tokens_support is not None:
                self.max_tokens_support = pending.max_tokens_support
            elif sent_max_tokens and self.max_tokens_support is KnobSupport.UNKNOWN:
                self.max_tokens_support = KnobSupport.SUPPORTED
            if pending.sampling_params_support is not None:
                self.sampling_params_support = pending.sampling_params_support
            elif sent_sampling and self.sampling_params_support is KnobSupport.UNKNOWN:
                self.sampling_params_support = KnobSupport.SUPPORTED
            if pending.return_token_ids_support is not None:
                self.return_token_ids_support = pending.return_token_ids_support
                self.capability_state = CapabilityProbeState.PROBED
            elif requested_token_ids:
                if self.return_token_ids_support is KnobSupport.UNKNOWN:
                    self.return_token_ids_support = KnobSupport.SUPPORTED
                self.capability_state = CapabilityProbeState.PROBED

        if lock_held:
            _apply()
        else:
            async with self.capability_lock():
                _apply()

    async def commit_definitive_rejection(
        self,
        pending: PendingCapabilityUpdates,
        status_code: int,
        *,
        lock_held: bool = False,
    ) -> None:
        """Persist explicit ``return_token_ids`` rejections on terminal 400/422 only."""
        if status_code not in _REJECTION_STATUS_CODES or not pending.return_token_ids_explicit:
            return

        def _apply() -> None:
            self.return_token_ids_support = KnobSupport.UNSUPPORTED

        if lock_held:
            _apply()
        else:
            async with self.capability_lock():
                _apply()

    def get_filler_pool(self, min_chars: int) -> str:
        """Return a cached filler text pool of at least min_chars length."""
        if self._filler_pool_chars >= min_chars:
            return self._filler_pool
        reps = max(1, min_chars // len(_FILLER_PARAGRAPH) + 1)
        self._filler_pool = _FILLER_PARAGRAPH * reps
        self._filler_pool_chars = len(self._filler_pool)
        return self._filler_pool


def _classify_rejection(
    tok_cfg: TokenizerConfig | None,
    payload: dict[str, Any],
    status_code: int,
    response_text: str,
    pending: PendingCapabilityUpdates,
    include_token_ids: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    if status_code not in _REJECTION_STATUS_CODES:
        return None, None
    if (retry_payload := max_tokens_retry_payload(payload, status_code, response_text)) is not None:
        pending.max_tokens_support = KnobSupport.UNSUPPORTED
        return retry_payload, "max_tokens"
    if (retry_payload := sampling_retry_payload(payload, status_code, response_text)) is not None:
        pending.sampling_params_support = KnobSupport.UNSUPPORTED
        return retry_payload, "sampling"
    if include_token_ids:
        allow_generic = tok_cfg is None or (
            pending.return_token_ids_support is None
            and tok_cfg.return_token_ids_support is KnobSupport.UNKNOWN
        )
        should_retry, explicit = _is_return_token_ids_rejection(
            status_code, response_text, allow_generic=allow_generic
        )
        if should_retry:
            pending.return_token_ids_support = KnobSupport.UNSUPPORTED
            pending.return_token_ids_explicit = pending.return_token_ids_explicit or explicit
            return {k: v for k, v in payload.items() if k != "return_token_ids"}, "return_token_ids"
    return None, None


async def apply_rejection(
    tok_cfg: TokenizerConfig | None,
    payload: dict[str, Any],
    status_code: int,
    response_text: str,
    *,
    pending: PendingCapabilityUpdates,
    include_token_ids: bool = False,
    lock_held: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Classify a 400/422 rejection, stage updates into *pending*, and return retry payload."""
    if tok_cfg is not None and not lock_held:
        async with tok_cfg.capability_lock():
            return _classify_rejection(
                tok_cfg, payload, status_code, response_text, pending, include_token_ids
            )
    return _classify_rejection(
        tok_cfg, payload, status_code, response_text, pending, include_token_ids
    )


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
            count = parse_tokenize_count(resp.json())
            return count if count is not None and count > 0 else None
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

    cache_key = (base_url, model, target_tokens)
    cached = tok_cfg._exact_prompt_cache.get(cache_key)
    if cached is not None:
        return cached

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
            tok_cfg.downgrade_to_heuristic()
            return _build_filler_heuristic(target_tokens, tok_cfg)

        if count == target_tokens:
            if tok_cfg.has_tokenize_endpoint:
                tok_cfg._exact_prompt_cache[cache_key] = candidate
            return candidate
        if count < target_tokens:
            lo = mid + 1
            best_text = candidate
        else:
            hi = mid - 1

    if tok_cfg.has_tokenize_endpoint:
        tok_cfg._exact_prompt_cache[cache_key] = best_text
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
    cfg._exact_prompt_cache.clear()

    probe_text = _FILLER_PARAGRAPH * 3
    token_count = await _tokenize_text(client, base_url, model, probe_text, api_key)
    if token_count and token_count > 10:
        cfg.calibration_state = CalibrationState.TOKENIZE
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
    pending = PendingCapabilityUpdates()
    try:
        for _ in range(3):
            resp = await client.completion(payload)
            if resp.status_code not in _REJECTION_STATUS_CODES:
                break
            retry_payload, _reason = await apply_rejection(
                cfg,
                payload,
                resp.status_code,
                resp.text,
                pending=pending,
                include_token_ids=False,
            )
            if retry_payload is None:
                break
            payload = retry_payload
        resp.raise_for_status()
        await cfg.commit_capabilities(
            pending,
            sent_max_tokens="max_tokens" in payload,
            sent_sampling="temperature" in payload,
            requested_token_ids=False,
        )
        data = resp.json()
        usage = data.get("usage") if isinstance(data, dict) else None
        raw_pt = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0
        prompt_tokens = int(raw_pt) if isinstance(raw_pt, (int, float)) else 0
        if prompt_tokens > 10:
            content_tokens = prompt_tokens - 4
            cfg.chars_per_token = len(probe_text) / content_tokens
            cfg.calibration_state = CalibrationState.PROBE
            logger.info(
                "Calibrated via probe: %.2f chars/token (%d chars -> %d pt)",
                cfg.chars_per_token,
                len(probe_text),
                prompt_tokens,
            )
            return cfg
    except Exception as exc:
        logger.warning("Calibration failed: %s (using default)", exc)

    cfg.downgrade_to_heuristic()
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
