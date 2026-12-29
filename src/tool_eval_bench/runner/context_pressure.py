"""Context pressure: pre-fill the conversation window with filler turns.

Simulates real-world agentic conversations where the context is already
heavily utilized before the model needs to make tool-calling decisions.

Usage::

    pressure = await prepare_context_pressure(
        base_url, model, api_key, ratio=0.75,
        client_factory=client_factory,
    )
    messages = build_pressure_messages(pressure)
    # Prepend these messages before the real scenario messages.

``client_factory`` is supplied by the application composition layer.

Auto-detection strategy for context size:
  1. ``--context-size`` CLI override, when given
  2. ``/v1/models`` → ``max_model_len`` (vLLM)
  3. ``/v1/models`` → ``context_window`` or ``max_tokens`` (LiteLLM / others)
  4. TensorFold ``/health`` → ``context_length``
  5. llama.cpp or Strata ``/props`` → ``default_generation_settings.n_ctx``
     (Strata: or ``/health`` → ``max_context``), as already recorded in the run
     context (see :func:`reported_context_window`)
"""

from __future__ import annotations

import asyncio
import logging
import random
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from tool_eval_bench.domain.engines import TENSORFOLD, engine_profile_by_name
from tool_eval_bench.domain.filler import (
    CHARS_PER_TOKEN_ESTIMATE,
    FILLER_PARAGRAPHS,
    build_filler_text,
)
from tool_eval_bench.domain.measurement import (
    MeasurementClient,
    MeasurementClientFactory,
    parse_tokenize_count,
)
from tool_eval_bench.domain.models import ChatMessage, RunContext
from tool_eval_bench.utils.model_discovery import (
    extract_context_window,
    extract_tensorfold_context_length,
    model_listing_data,
    select_model_entry,
)
from tool_eval_bench.utils.prometheus import metric_series

logger = logging.getLogger(__name__)

# Short assistant acknowledgements for alternating turns
_ASSISTANT_RESPONSES = [
    "Understood. I've reviewed the background context you provided. Please continue.",
    "Thank you for the additional context. I'm ready for your next request.",
    "Got it. I've noted all the details. What would you like me to help with?",
    "I see. I've taken all of that into account. Please go ahead.",
    "Acknowledged. I have the full context now. How can I assist you?",
]

# Conservative defaults
RESERVED_FOR_OUTPUT = 4096  # max_tokens for generation
RESERVED_FOR_SCENARIO = 12000  # tool definitions + system prompt + user message +
# multi-turn conversation growth + token estimation
# margin.  The server counts tool schemas against
# the context window — the 52-tool LARGE_TOOLSET
# alone is ~6000 tokens.  The extra margin (~4K)
# absorbs char→token estimation error so that
# ratio=1.0 can still succeed.
TOKENS_PER_FILLER_CHUNK = 2048
MIN_FILL_TOKENS = 50
_RESERVED_CONTEXT_HINT = (
    "Check --context-size; on llama.cpp the window is per slot (-c divided by --parallel)."
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class PressureSizingMode(Enum):
    """How a ``ContextPressureConfig`` fill budget was determined."""

    UNPREPARED = "unprepared"
    RATIO = "ratio"
    FIXED_TOKENS = "fixed_tokens"


CalibrationSource = Literal["measured", "estimated"]


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Result of calibrating filler messages to a target token count."""

    messages: list[ChatMessage]
    token_count: int
    source: CalibrationSource


@dataclass(slots=True)
class ContextPressureConfig:
    """Configuration for context pressure pre-filling."""

    ratio: float = 0.75  # Fill this fraction of the available context
    context_size: int | None = None  # Override auto-detected context size
    fill_tokens: int = 0  # Computed: actual tokens to fill
    detected_context: int = 0  # Actual context size used
    fill_tokens_requested: int | None = None  # --context-fill-tokens; ratio is then derived

    def __post_init__(self) -> None:
        if self.fill_tokens_requested is None:
            self.ratio = max(0.0, min(1.0, self.ratio))

    @property
    def sizing_mode(self) -> PressureSizingMode:
        """Return whether this config is unprepared, ratio-sized, or fixed-token-sized."""
        if self.detected_context <= 0:
            return PressureSizingMode.UNPREPARED
        if self.fill_tokens_requested is not None:
            return PressureSizingMode.FIXED_TOKENS
        return PressureSizingMode.RATIO

    def summary(self) -> str:
        """Human-readable summary for display."""
        pct = int(self.ratio * 100)
        fill_k = self.fill_tokens / 1024
        ctx_k = self.detected_context / 1024
        if self.fill_tokens_requested is not None:
            return (
                f"~{fill_k:.0f}K tokens prefilled in {ctx_k:.0f}K context ({pct}% of fill budget)"
            )
        return (
            f"{pct}% of available fill budget "
            f"(~{fill_k:.0f}K tokens prefilled in {ctx_k:.0f}K context)"
        )

    def budget_breakdown(self, *, tool_tokens: int = 0) -> dict[str, int]:
        """Return a consistent token budget breakdown for display/reporting."""
        if self.sizing_mode is PressureSizingMode.UNPREPARED:
            raise ValueError(
                "ContextPressureConfig is unprepared (detected_context must be positive); "
                "call prepare_context_pressure() before budget_breakdown()."
            )
        scenario_budget = self.detected_context - self.fill_tokens - RESERVED_FOR_OUTPUT
        remaining_headroom = scenario_budget - tool_tokens
        return {
            "fill_tokens": self.fill_tokens,
            "tool_tokens": tool_tokens,
            "output_tokens": RESERVED_FOR_OUTPUT,
            "scenario_budget_tokens": scenario_budget,
            "remaining_headroom_tokens": remaining_headroom,
        }


# ---------------------------------------------------------------------------
# Context size detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KvCapacityInfo:
    """Result of KV cache capacity detection from vLLM /metrics."""

    capacity: int
    """Physical block capacity in tokens (num_gpu_blocks × block_size)."""
    num_blocks: int
    block_size: int
    is_hybrid: bool
    """True when the model uses hybrid attention (mamba/linear + full).

    For hybrid models, ``capacity`` is NOT the effective max context
    length — vLLM's hybrid KV cache manager maps physical blocks to
    larger logical token coverage.  KV capping should be skipped.
    """


@asynccontextmanager
async def _borrowed_or_new_client(
    *,
    client: MeasurementClient | None,
    client_factory: MeasurementClientFactory,
    base_url: str,
    api_key: str | None,
    timeout: float,
) -> AsyncIterator[MeasurementClient]:
    if client is not None:
        yield client
        return
    async with client_factory(base_url=base_url, api_key=api_key, timeout=timeout) as owned:
        yield owned


def _tokenize_unavailable(state: list[bool] | None) -> bool:
    return state is not None and bool(state) and not state[0]


def _mark_tokenize_unavailable(state: list[bool] | None) -> None:
    if state is None:
        return
    if state:
        state[0] = False
    else:
        state.append(False)


async def detect_kv_capacity(
    base_url: str,
    api_key: str | None = None,
    metrics_url: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    client: MeasurementClient | None = None,
) -> KvCapacityInfo | None:
    """Detect KV cache info from vLLM Prometheus /metrics.

    Parses ``vllm:cache_config_info`` to extract ``num_gpu_blocks``,
    ``block_size``, and ``mamba_cache_mode``.

    For **standard full-attention** models the physical block capacity
    (``num_gpu_blocks × block_size``) equals the effective max context.
    For **hybrid-attention** models (linear/mamba + full attention),
    vLLM's hybrid KV cache manager maps physical blocks to larger
    logical token coverage, so the physical capacity is NOT the
    effective max context.  The ``is_hybrid`` flag indicates this.

    Returns a :class:`KvCapacityInfo`, or ``None`` if detection fails
    (non-vLLM servers, metrics endpoint unavailable, etc.).
    """
    try:
        async with _borrowed_or_new_client(
            client=client,
            client_factory=client_factory,
            base_url=base_url,
            api_key=api_key,
            timeout=10.0,
        ) as active_client:
            resp = await active_client.metrics(metrics_url=metrics_url)
            if resp.status_code != 200:
                logger.debug("KV capacity detection: /metrics returned %d", resp.status_code)
                return None
            text = resp.text
    except Exception as exc:
        logger.debug("KV capacity detection failed: %s", exc)
        return None

    num_blocks = 0
    block_size = 0
    matched_labels: dict[str, str] | None = None
    for labels, _ in metric_series(text, "vllm:cache_config_info"):
        raw_blocks = labels.get("num_gpu_blocks")
        raw_size = labels.get("block_size")
        if raw_blocks is None or raw_size is None:
            continue
        try:
            num_blocks = int(raw_blocks)
            block_size = int(raw_size)
        except ValueError:
            continue
        matched_labels = labels
        break

    if matched_labels is None:
        logger.debug("No vllm:cache_config_info found in /metrics")
        return None
    if num_blocks <= 0 or block_size <= 0:
        return None

    # Detect hybrid-attention models via mamba_cache_mode.
    # For hybrid models (e.g. Qwen3.6-35B-A3B), num_gpu_blocks * block_size is
    # physical block capacity, not effective max context length.
    is_hybrid = False
    mode = matched_labels.get("mamba_cache_mode")
    if mode:
        is_hybrid = mode not in ("none", "None")
        if is_hybrid:
            logger.info(
                "Hybrid-attention model detected (mamba_cache_mode=%s); "
                "physical block capacity is not the effective max context",
                mode,
            )

    capacity = num_blocks * block_size
    logger.info(
        "Detected KV cache: %d blocks × %d block_size = %d physical token slots%s",
        num_blocks,
        block_size,
        capacity,
        " (hybrid — not capping)" if is_hybrid else "",
    )
    return KvCapacityInfo(
        capacity=capacity,
        num_blocks=num_blocks,
        block_size=block_size,
        is_hybrid=is_hybrid,
    )


def reported_context_window(run_context: RunContext | None) -> int | None:
    """Return the per-request context window the run-context probe recorded.

    Only engines whose recorded ``max_model_len`` is verified upstream to be the
    longest single request qualify (``EngineProfile.reports_request_context_window``).

    llama.cpp: the probe records ``/props`` ``default_generation_settings.n_ctx``.
    Upstream that value is the per-request limit, so it is taken as-is, never
    multiplied or divided by ``total_slots``. Older builds set it to
    ``n_ctx / n_parallel``; current builds report ``n_ctx_slot()``, the sequence
    context capped by ``--kv-unified-per-slot`` and the model's training
    context. Under ``--kv-unified`` every slot reports the whole shared pool,
    which one request can fill only while it runs alone.

    Strata: the probe records the same ``/props`` field, or ``/health``
    ``max_context`` when ``/props`` has none. Both report the context the
    engine announced at startup, and Strata never lets one request's prompt
    plus completion plus an 8-token margin exceed it (``serve/server.py``).

    vLLM and TensorFold windows already come from :func:`detect_context_size`'s
    own probes, and the semantics of other servers' llama-server-shaped
    ``/props``, such as TabbyAPI's, have not been verified.
    """
    if run_context is None:
        return None
    profile = engine_profile_by_name(run_context.engine_name)
    if profile is None or not profile.reports_request_context_window:
        return None
    window = run_context.max_model_len
    return window if type(window) is int and window > 0 else None


async def detect_context_size(
    base_url: str,
    model: str,
    api_key: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    reported_context: int | None = None,
    client: MeasurementClient | None = None,
) -> int | None:
    """Auto-detect context window size from /v1/models.

    Tries multiple fields in order of preference:
      - max_model_len (vLLM)
      - context_window (LiteLLM)
      - max_tokens (generic)

    ``reported_context`` is a window the caller already read from the server,
    such as :func:`reported_context_window`. It applies only when the model
    listing declares none, so the listing keeps precedence.

    Returns the context size in tokens, or None if detection fails.
    """
    detected = await _detect_from_model_listing(
        base_url, model, api_key, client_factory=client_factory, client=client
    )
    if detected is None and reported_context is not None and reported_context > 0:
        logger.info(
            "Detected context size: %d tokens (via server-reported run metadata)",
            reported_context,
        )
        return reported_context
    return detected


async def _detect_from_model_listing(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    client_factory: MeasurementClientFactory,
    client: MeasurementClient | None = None,
) -> int | None:
    try:
        async with _borrowed_or_new_client(
            client=client,
            client_factory=client_factory,
            base_url=base_url,
            api_key=api_key,
            timeout=10.0,
        ) as active_client:
            resp = await active_client.models()
            resp.raise_for_status()
            data = resp.json()
            model_list = model_listing_data(data)
            if not model_list:
                return None
            # Exact id match, or the only entry (llama.cpp lists a file path).
            # With several models and no match, sizing the fill from another
            # model's window is worse than not knowing it.
            target = select_model_entry(model_list, model)
            if target is None:
                logger.debug("No /v1/models entry matches %r", model)
                return None
            detected = extract_context_window(target)
            if detected is not None:
                val, field_name = detected
                logger.info("Detected context size: %d tokens (via %s)", val, field_name)
                return val
            # TensorFold CUDA declares its effective window in health instead
            # of the model listing. MLX currently needs --context-size.
            if str(target.get("owned_by", "")).lower() == TENSORFOLD.declared_name("owned_by"):
                health = await active_client.health()
                health.raise_for_status()
                window = extract_tensorfold_context_length(health.json())
                if window is not None:
                    return window
    except Exception as exc:
        logger.debug("Context size detection failed: %s", exc)
        return None

    logger.debug("No context size field found in model metadata")
    return None


# ---------------------------------------------------------------------------
# Server-side tokenization (vLLM /tokenize endpoint)
# ---------------------------------------------------------------------------


async def count_tokens(
    text: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    client: MeasurementClient | None = None,
) -> int | None:
    """Count tokens using the server's /tokenize endpoint.

    Uses vLLM's ``/tokenize`` endpoint for exact token counts with the
    model's actual tokenizer.  Returns None if the endpoint is
    unavailable (non-vLLM servers), in which case callers should fall
    back to character-based estimation.
    """
    try:
        async with _borrowed_or_new_client(
            client=client,
            client_factory=client_factory,
            base_url=base_url,
            api_key=api_key,
            timeout=10.0,
        ) as active_client:
            resp = await active_client.tokenize(model=model, text=text)
            resp.raise_for_status()
            return parse_tokenize_count(resp.json())
    except Exception as exc:
        logger.debug("Token counting via /tokenize failed: %s", exc)
    return None


async def count_messages_tokens(
    messages: list[ChatMessage],
    base_url: str,
    model: str,
    api_key: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    client: MeasurementClient | None = None,
) -> int | None:
    """Count total tokens in a list of chat messages.

    Concatenates all message content and counts via /tokenize.  Adds a
    small overhead estimate for chat formatting tokens (role tags, etc.).
    """
    if not messages:
        return 0
    # Concatenate all content for a single tokenization call
    all_text = "\n".join(msg.get("content") or "" for msg in messages)
    count = await count_tokens(
        all_text, base_url, model, api_key, client_factory=client_factory, client=client
    )
    if count is None:
        return None
    # Add ~4 tokens per message for chat template overhead (role, delimiters)
    overhead = len(messages) * 4
    return count + overhead


# ---------------------------------------------------------------------------
# Fill budget calculation
# ---------------------------------------------------------------------------


def _reserved_context_error(lead: str, detail: str) -> str:
    """Format a consistent context-window budget error message."""
    reserved = RESERVED_FOR_OUTPUT + RESERVED_FOR_SCENARIO
    return (
        f"{lead}: {reserved:,} tokens are reserved for output and the scenario, "
        f"{detail}. {_RESERVED_CONTEXT_HINT}"
    )


def compute_fill_budget(
    context_size: int,
    ratio: float,
) -> int:
    """Calculate how many tokens of filler to inject.

    Reserves space for output generation and the actual scenario content.

    The budget is quantised to multiples of ``TOKENS_PER_FILLER_CHUNK`` so
    that adjacent sweep levels whose raw token targets would straddle a
    chunk boundary produce the **same** number of filler message pairs.
    Without this, a sweep like 30% → 35% → 41% could alternate between N
    and N+1 filler chunks, creating a deterministic even/odd structural
    pattern in the prompt that manifests as alternating pass/fail results —
    regardless of the model or server (see NVIDIA Forum Issue, May 2026).
    """
    available = context_size - RESERVED_FOR_OUTPUT - RESERVED_FOR_SCENARIO
    if available <= 0:
        logger.warning(
            "Context size %d is too small for pressure testing "
            "(need at least %d for output + scenario overhead)",
            context_size,
            RESERVED_FOR_OUTPUT + RESERVED_FOR_SCENARIO,
        )
        return 0
    fill = int(available * max(0.0, min(1.0, ratio)))
    # Quantise to chunk boundaries so adjacent sweep levels cannot
    # straddle a chunk edge and produce different prompt structures.
    chunk_with_overhead = TOKENS_PER_FILLER_CHUNK + 20  # chunk + ack
    if fill >= chunk_with_overhead:
        fill = (fill // chunk_with_overhead) * chunk_with_overhead
    if fill < MIN_FILL_TOKENS:
        return 0
    return fill


def validate_sweep_budget(context_size: int, max_ratio: float) -> int:
    """Return the top sweep fill budget or raise ValueError if under one chunk."""
    top_fill = compute_fill_budget(context_size, max_ratio)
    if top_fill < TOKENS_PER_FILLER_CHUNK:
        raise ValueError(
            _reserved_context_error(
                f"Context window {context_size:,} tokens is too small for a pressure sweep",
                f"leaving {top_fill:,} filler tokens at {max_ratio:.0%}, "
                f"less than one {TOKENS_PER_FILLER_CHUNK:,}-token filler chunk",
            )
        )
    return top_fill


def validate_pressure_fill(
    config: ContextPressureConfig,
    *,
    ratio: float,
    fill_requested: int | None = None,
) -> None:
    """Raise ValueError when requested pressure yields no usable filler."""
    if (ratio > 0 or (fill_requested or 0) > 0) and config.fill_tokens < MIN_FILL_TOKENS:
        if config.fill_tokens == 0:
            raise ValueError(
                _reserved_context_error(
                    f"--context-pressure {ratio:g} gives no filler in a "
                    f"{config.detected_context:,}-token context window",
                    "so either the window is too small or the ratio too low",
                )
            )
        raise ValueError(
            f"Context fill of {config.fill_tokens:,} tokens is below the minimum "
            f"chunk size ({MIN_FILL_TOKENS} tokens) and would inject no filler."
        )


# ---------------------------------------------------------------------------
# Filler message builder
# ---------------------------------------------------------------------------


def build_pressure_messages(
    config: ContextPressureConfig,
    *,
    on_chunk: Callable[[int], None] | None = None,
    seed: int | None = None,
) -> list[ChatMessage]:
    """Build alternating user/assistant filler messages.

    Returns a list of messages to prepend before the real scenario messages.
    The structure creates a realistic-looking conversation history::

        [user]      "Here is some background context: <filler_chunk>"
        [assistant]  "Understood. I've reviewed the background context..."
        [user]      "<filler_chunk>"
        [assistant]  "Thank you for the additional context..."
        ... repeat ...

    Each user chunk is ~2048 tokens drawn from diverse source material
    (tech docs, meeting notes, code reviews, etc.) and shuffled per run
    to defeat prefix caching. A unique session nonce is prepended to each
    user message so that no two runs produce identical token prefixes.

    Args:
        config: Pressure configuration with fill_tokens set.
        on_chunk: Optional callback called after each chunk pair with the
            cumulative tokens used so far. Used for progress display.
        seed: Optional RNG seed for deterministic filler generation.
            When provided (e.g. from ``--seed``), the filler paragraph
            order and noise injection are fully reproducible per
            ``(seed, fill_tokens)`` combination.  When ``None``, uses
            OS entropy (``secrets.token_hex``) for a unique-per-call nonce.
    """
    fill_tokens = config.fill_tokens
    if fill_tokens <= 0:
        return []

    # Shuffle paragraph order per run to defeat cross-run prefix caching.
    # When a seed is provided, derive a deterministic sub-seed that also
    # incorporates fill_tokens so each sweep level is unique yet stable.
    pool_size = len(FILLER_PARAGRAPHS)
    paragraph_order = list(range(pool_size))
    if seed is not None:
        rng = random.Random(seed ^ hash(fill_tokens))
    else:
        # Seeded from OS entropy, not from a clock. `time.time_ns()` advances in
        # ~15.6ms steps on Windows, so two builds inside one tick drew the same
        # seed and produced byte-identical filler — exactly the prefix-cache
        # sharing this noise exists to defeat.
        rng = random.Random()
    rng.shuffle(paragraph_order)

    # Unique session nonce — ensures no two runs share token prefixes.
    # When seeded, derive from the seed so it's reproducible.
    if seed is not None:
        session_nonce = f"{seed:x}-{fill_tokens:x}"
    else:
        session_nonce = secrets.token_hex(8)

    messages: list[ChatMessage] = []
    tokens_used = 0
    chunk_idx = 0

    while tokens_used < fill_tokens:
        remaining = fill_tokens - tokens_used
        chunk_size = min(TOKENS_PER_FILLER_CHUNK, remaining)

        if chunk_size < MIN_FILL_TOKENS:
            # Too small for a meaningful chunk — stop
            break

        filler_text = build_filler_text(
            chunk_size,
            chunk_idx=chunk_idx,
            paragraph_order=paragraph_order,
            rng=rng,
        )

        # Unique prefix per chunk to bust prefix caching
        nonce_prefix = f"[ref:{session_nonce}-{chunk_idx:04d}] "

        # First chunk gets a framing prefix
        if chunk_idx == 0:
            content = (
                f"{nonce_prefix}Here is some background context for our "
                "conversation that you should keep in mind:\n\n" + filler_text
            )
        else:
            content = nonce_prefix + filler_text

        messages.append({"role": "user", "content": content})
        tokens_used += chunk_size

        # Add a short assistant acknowledgement
        ack = _ASSISTANT_RESPONSES[chunk_idx % len(_ASSISTANT_RESPONSES)]
        messages.append({"role": "assistant", "content": ack})
        # Assistant responses are ~20 tokens — count them against the budget
        tokens_used += 20

        chunk_idx += 1

        if on_chunk:
            on_chunk(tokens_used)

    logger.info(
        "Built %d pressure messages (~%d estimated tokens in %d turn pairs)",
        len(messages),
        tokens_used,
        chunk_idx,
    )
    return messages


_MIN_FILLER_USER_CHARS = 100


async def calibrate_pressure_messages_result(
    messages: list[ChatMessage],
    target_tokens: int,
    base_url: str,
    model: str,
    api_key: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    seed: int | None = None,
    client: MeasurementClient | None = None,
    tokenize_available: list[bool] | None = None,
) -> CalibrationResult:
    """Calibrate filler messages to hit the exact token target without mutating inputs.

    Returns a :class:`CalibrationResult` tagging whether ``token_count`` came
    from ``/tokenize`` (``"measured"``) or a fallback estimate (``"estimated"``).
    When *tokenize_available* is supplied as a mutable single-element flag,
    once ``/tokenize`` returns ``None`` subsequent calls skip probing it and
    fall back directly to the character-based estimate.
    """
    if not messages or target_tokens <= 0:
        return CalibrationResult(messages=list(messages), token_count=0, source="measured")

    if _tokenize_unavailable(tokenize_available):
        est = sum(len(m.get("content") or "") / CHARS_PER_TOKEN_ESTIMATE for m in messages)
        logger.debug(
            "Tokenizer unavailable (cached), using char estimate: ~%d tokens",
            int(est),
        )
        return CalibrationResult(messages=list(messages), token_count=int(est), source="estimated")

    async with _borrowed_or_new_client(
        client=client,
        client_factory=client_factory,
        base_url=base_url,
        api_key=api_key,
        timeout=10.0,
    ) as active_client:
        actual = await count_messages_tokens(
            messages, base_url, model, api_key, client_factory=client_factory, client=active_client
        )
        if actual is None:
            _mark_tokenize_unavailable(tokenize_available)
            # Tokenizer unavailable — return char-based estimate
            est = sum(len(m.get("content") or "") / CHARS_PER_TOKEN_ESTIMATE for m in messages)
            logger.debug(
                "Tokenizer unavailable, using char estimate: ~%d tokens",
                int(est),
            )
            return CalibrationResult(
                messages=list(messages), token_count=int(est), source="estimated"
            )

        delta = actual - target_tokens
        if abs(delta) <= target_tokens * 0.02:
            # Within 2% — close enough
            logger.info(
                "Filler calibration: %d actual tokens vs %d target (%.1f%% off, OK)",
                actual,
                target_tokens,
                abs(delta) / target_tokens * 100,
            )
            return CalibrationResult(messages=list(messages), token_count=actual, source="measured")

        if delta > 0:
            # Over target — distribute trimming proportionally across all user
            # filler chunks while keeping every message pair intact (never removing
            # a pair, which changes prompt structure and can re-introduce
            # alternating pass/fail) and preserving a minimum viable length per chunk.
            user_indices = [i for i, m in enumerate(messages) if m["role"] == "user"]
            total_chars = sum(len(m.get("content") or "") for m in messages)
            measured_cpt = total_chars / actual if actual > 0 else CHARS_PER_TOKEN_ESTIMATE
            chars_to_remove = int(delta * measured_cpt * 1.05)  # slight over-trim
            trimmable = [
                max(0, len(messages[i].get("content") or "") - _MIN_FILLER_USER_CHARS)
                for i in user_indices
            ]
            total_trimmable = sum(trimmable)
            if total_trimmable <= 0 or chars_to_remove <= 0:
                logger.info(
                    "Filler calibration: %d actual tokens vs %d target (cannot trim further)",
                    actual,
                    target_tokens,
                )
                return CalibrationResult(
                    messages=list(messages), token_count=actual, source="measured"
                )

            candidate: list[ChatMessage] = [m.copy() for m in messages]
            if chars_to_remove >= total_trimmable:
                for i, avail in zip(user_indices, trimmable, strict=True):
                    if avail > 0:
                        content = candidate[i].get("content") or ""
                        candidate[i]["content"] = content[: len(content) - avail]
            else:
                cuts = [
                    min(avail, int(chars_to_remove * avail / total_trimmable))
                    for avail in trimmable
                ]
                remainder = chars_to_remove - sum(cuts)
                for idx in range(len(cuts) - 1, -1, -1):
                    if remainder <= 0:
                        break
                    spare = trimmable[idx] - cuts[idx]
                    extra_cut = min(spare, remainder)
                    cuts[idx] += extra_cut
                    remainder -= extra_cut
                for i, cut in zip(user_indices, cuts, strict=True):
                    if cut > 0:
                        content = candidate[i].get("content") or ""
                        candidate[i]["content"] = content[:-cut]

            # Re-measure after trim
            recounted = await count_messages_tokens(
                candidate,
                base_url,
                model,
                api_key,
                client_factory=client_factory,
                client=active_client,
            )
            if recounted is None:
                _mark_tokenize_unavailable(tokenize_available)
            source: CalibrationSource = "estimated" if recounted is None else "measured"
            final = actual - delta if recounted is None else recounted
            logger.info(
                "Filler calibrated: %d → %d tokens (target %d, %.1f%% accuracy)",
                actual,
                final,
                target_tokens,
                (1 - abs(final - target_tokens) / target_tokens) * 100,
            )
            return CalibrationResult(messages=candidate, token_count=final, source=source)

        # Under target — extend the last user message with more filler
        shortfall = -delta
        if seed is not None:
            cal_rng = random.Random(seed ^ hash(target_tokens) ^ 0xCA1)
        else:
            cal_rng = random.Random()
        extra_text = build_filler_text(
            shortfall,
            chunk_idx=999,
            rng=cal_rng,
        )
        candidate = [m.copy() for m in messages]
        extended = False
        for i in range(len(candidate) - 1, -1, -1):
            if candidate[i]["role"] == "user":
                candidate[i]["content"] = (candidate[i].get("content") or "") + "\n\n" + extra_text
                extended = True
                break
        if not extended:
            return CalibrationResult(messages=list(messages), token_count=actual, source="measured")

        recounted = await count_messages_tokens(
            candidate,
            base_url,
            model,
            api_key,
            client_factory=client_factory,
            client=active_client,
        )
        if recounted is None:
            _mark_tokenize_unavailable(tokenize_available)
        source = "estimated" if recounted is None else "measured"
        final = actual + shortfall if recounted is None else recounted
        logger.info(
            "Filler calibrated: %d → %d tokens (target %d, %.1f%% accuracy)",
            actual,
            final,
            target_tokens,
            (1 - abs(final - target_tokens) / target_tokens) * 100,
        )
        return CalibrationResult(messages=candidate, token_count=final, source=source)


async def calibrate_pressure_messages(
    messages: list[ChatMessage],
    target_tokens: int,
    base_url: str,
    model: str,
    api_key: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    seed: int | None = None,
    on_estimated: Callable[[], None] | None = None,
    client: MeasurementClient | None = None,
    tokenize_available: list[bool] | None = None,
) -> tuple[list[ChatMessage], int]:
    """Calibrate filler messages to hit the exact token target.

    Uses the server's ``/tokenize`` endpoint to measure actual token
    counts, then trims proportionally across user filler chunks or extends
    the last user message content to match the target. Returns
    ``(calibrated_messages, actual_tokens)``.

    If tokenization is unavailable, returns the messages unchanged with
    the char-based estimate and calls *on_estimated*, so a caller that
    persists the count can mark it as an estimate rather than a measurement.
    """
    result = await calibrate_pressure_messages_result(
        messages,
        target_tokens,
        base_url,
        model,
        api_key,
        client_factory=client_factory,
        seed=seed,
        client=client,
        tokenize_available=tokenize_available,
    )
    if result.source == "estimated" and on_estimated is not None:
        on_estimated()
    return result.messages, result.token_count


# ---------------------------------------------------------------------------
# High-level: detect + build
# ---------------------------------------------------------------------------


async def prepare_context_pressure(
    base_url: str,
    model: str,
    api_key: str | None,
    ratio: float,
    context_size_override: int | None = None,
    metrics_url: str | None = None,
    *,
    client_factory: MeasurementClientFactory,
    reported_context: int | None = None,
    fill_tokens: int | None = None,
    client: MeasurementClient | None = None,
) -> ContextPressureConfig:
    """Detect context size and build the pressure config.

    ``fill_tokens`` (``--context-fill-tokens``) fills exactly that many tokens
    instead of a share of the window, so the same depth can be compared across
    models with different windows. ``ratio`` is ignored and recorded as the
    share of the fill budget the fill takes. The window is still detected, to
    refuse a fill that leaves no room for the scenario and the output.

    Uses ``min(max_model_len, kv_cache_capacity)`` as the effective context
    size so that pressure targets what the server can actually hold in KV
    cache, not just what the model architecture supports.

    Detection order:
      1. ``--context-size`` override (used as-is, no KV cap applied)
      2. ``max_model_len`` from ``/v1/models``, then ``reported_context``
         (see :func:`detect_context_size`), capped by KV capacity
         from ``/metrics`` (vLLM) if available

    Returns a fully populated ContextPressureConfig. If auto-detection
    fails and no override is provided, raises ValueError.
    """
    if context_size_override and context_size_override > 0:
        ctx_size: int = context_size_override
        logger.info("Using user-provided context size: %d", ctx_size)
    else:
        async with _borrowed_or_new_client(
            client=client,
            client_factory=client_factory,
            base_url=base_url,
            api_key=api_key,
            timeout=10.0,
        ) as active_client:
            detected_context, kv_info = await asyncio.gather(
                detect_context_size(
                    base_url,
                    model,
                    api_key,
                    client_factory=client_factory,
                    reported_context=reported_context,
                    client=active_client,
                ),
                detect_kv_capacity(
                    base_url,
                    api_key,
                    metrics_url=metrics_url,
                    client_factory=client_factory,
                    client=active_client,
                ),
            )
        if detected_context is None:
            raise ValueError(
                "Could not auto-detect context window size from /v1/models "
                "or the engine probe. Please provide --context-size explicitly "
                "(e.g. --context-size 32768)."
            )

        # Cap by actual KV cache capacity (vLLM: num_gpu_blocks × block_size).
        # max_model_len is the model's architectural limit, but the server
        # may have allocated far less KV cache depending on GPU memory,
        # model size, and gpu_memory_utilization.  Without this cap,
        # --context-pressure 0.9 on a 256K model with 117K KV cache would
        # try to fill 221K tokens — exceeding what the server can handle.
        #
        # EXCEPTION: hybrid-attention models (mamba/linear + full attention).
        # For these, num_gpu_blocks × block_size is the *physical* block
        # capacity, not the effective max context.  vLLM's hybrid KV cache
        # manager maps physical blocks to larger logical token coverage
        # (only a subset of layers need standard Transformer KV cache).
        # If the server starts and advertises max_model_len=X, it has
        # validated it can serve X tokens.  Trust it.
        ctx_size = detected_context
        if kv_info is not None and not kv_info.is_hybrid and kv_info.capacity < ctx_size:
            logger.info(
                "Capping context size from %d (max_model_len) to %d "
                "(KV cache capacity: %d blocks × %d)",
                ctx_size,
                kv_info.capacity,
                kv_info.num_blocks,
                kv_info.block_size,
            )
            ctx_size = kv_info.capacity
        elif kv_info is not None and kv_info.is_hybrid:
            logger.info(
                "Hybrid model: trusting max_model_len=%d "
                "(physical block capacity %d is not the effective limit)",
                ctx_size,
                kv_info.capacity,
            )

    if fill_tokens is not None:
        if fill_tokens < 0:
            raise ValueError(f"--context-fill-tokens must be non-negative, got {fill_tokens:,}.")
        if 0 < fill_tokens < MIN_FILL_TOKENS:
            raise ValueError(
                f"--context-fill-tokens must be 0 or at least {MIN_FILL_TOKENS}, "
                f"got {fill_tokens:,}."
            )
        available = ctx_size - RESERVED_FOR_OUTPUT - RESERVED_FOR_SCENARIO
        if fill_tokens > available:
            raise ValueError(
                _reserved_context_error(
                    f"--context-fill-tokens {fill_tokens:,} does not fit a "
                    f"{ctx_size:,}-token context window",
                    f"so at most {max(0, available):,} can be filled",
                )
            )
        return ContextPressureConfig(
            ratio=round(fill_tokens / available, 4) if available > 0 else 0.0,
            context_size=context_size_override,
            fill_tokens=fill_tokens,
            detected_context=ctx_size,
            fill_tokens_requested=fill_tokens,
        )

    config = ContextPressureConfig(
        ratio=ratio,
        context_size=context_size_override,
        fill_tokens=compute_fill_budget(ctx_size, ratio),
        detected_context=ctx_size,
    )
    return config
