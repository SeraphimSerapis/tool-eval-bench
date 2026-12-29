"""Domain ports for chat-completion backends.

The domain owns the request/response contract used by runners and benchmark
plugins. Concrete HTTP adapters implement this port in ``tool_eval_bench.adapters``.
"""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage

logger = logging.getLogger(__name__)


def parse_retry_after_header(
    raw: str | None,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (delta-seconds or RFC HTTP-date).

    Numeric values are returned as-is (including negative numbers) so callers
    can distinguish an explicit negative header from an absent or unparseable
    one. Past HTTP-dates are clamped to ``0.0``; empty, unparseable,
    overflowing, or non-finite values return ``None``.
    """
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        delay = float(text)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(text)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        reference = now if now is not None else datetime.now(timezone.utc)
        delay = max(0.0, (retry_at - reference).total_seconds())
    if not math.isfinite(delay):
        return None
    return delay


def optional_token_count(value: Any) -> int | None:
    """Return *value* as an ``int`` when it is a non-negative whole number, else None."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def optional_stream_index(value: Any) -> int | None:
    """Return a streamed block or tool-call index, or None when it is not a number."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def extract_openai_usage_tokens(usage: Any) -> tuple[int | None, int | None]:
    """Extract ``(cached_tokens, reasoning_tokens)`` from an OpenAI ``usage`` mapping."""
    if not isinstance(usage, Mapping):
        return None, None
    prompt_details = usage.get("prompt_tokens_details")
    cached = (
        optional_token_count(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, Mapping)
        else None
    )
    if cached is None:
        cached = optional_token_count(usage.get("prompt_cache_hit_tokens"))
    completion_details = usage.get("completion_tokens_details")
    reasoning = (
        optional_token_count(completion_details.get("reasoning_tokens"))
        if isinstance(completion_details, Mapping)
        else None
    )
    return cached, reasoning


# HTTP statuses an adapter should retry, and which — if they survive the retry
# budget — indicate a saturated endpoint rather than a bad request.  A 500 is
# excluded: it normally reflects a request the server cannot process at all.
# 529 is the Messages API's "overloaded", its equivalent of a 503.
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504, 529})


@dataclass
class ProviderToolCall:
    """A tool call returned by a model in OpenAI wire format."""

    id: str
    name: str
    arguments_str: str
    # Provider-specific fields must survive a multi-turn round trip. Gemini
    # uses this for the thought signature required by Gemini 3 function calls.
    extra_content: dict[str, Any] | None = None

    @property
    def arguments(self) -> dict[str, Any]:
        """Return parsed object arguments, or an empty mapping when invalid."""
        try:
            parsed = json.loads(self.arguments_str)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            logger.debug("Failed to parse tool call arguments: %.80s", self.arguments_str)
            return {}


@dataclass(frozen=True, slots=True)
class CompletionSuccess:
    """The backend returned a readable completion payload."""


@dataclass(frozen=True, slots=True)
class TransportRejection:
    """The backend rejected the request with an HTTP error status."""

    status: int
    content: str
    is_infrastructure: bool = False


@dataclass(frozen=True, slots=True)
class MalformedPayload:
    """The backend answered, but the response body was not valid JSON."""

    content: str


CompletionOutcome = CompletionSuccess | TransportRejection | MalformedPayload


def classify_completion_result(result: ChatCompletionResult) -> CompletionOutcome:
    """Classify *result* into one mutually exclusive transport outcome.

    Precedence is canonical across runners and plugins: an HTTP rejection
    (``transport_error_status is not None``) takes precedence over a body-parse
    failure (``malformed``), because the server never accepted the request for
    a normal completion response.
    """
    if result.transport_error_status is not None:
        return TransportRejection(
            status=result.transport_error_status,
            content=result.content,
            is_infrastructure=result.transport_error_is_infrastructure,
        )
    if result.malformed:
        return MalformedPayload(content=result.content)
    return CompletionSuccess()


def is_visible_no_content_placeholder(content: str | None) -> bool:
    """Return True when *content* is an adapter ``[no content: ...]`` placeholder."""
    return content is not None and content.lstrip().startswith("[no content:")


@dataclass
class ChatCompletionResult:
    """Result of a single chat completion request."""

    content: str
    tool_calls: list[ProviderToolCall] = field(default_factory=list)
    raw_response: dict = field(default_factory=dict)
    elapsed_ms: float = 0.0
    ttft_ms: float | None = None
    reasoning: str | None = None
    # Metadata attached to the assistant message itself, including provider
    # extensions from empty/content-only streaming deltas.
    message_extra_content: dict[str, Any] | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Why generation stopped, normalised to the OpenAI vocabulary: "stop",
    # "length", "tool_calls", or None when the provider did not say. "length"
    # with no content and no tool calls is a turn the token ceiling ate.
    finish_reason: str | None = None
    # HTTP status when the server rejected the request outright and the adapter
    # degraded to a soft result rather than raising. The turn produced no model
    # output at all, so a caller must not grade ``content`` as an answer. The
    # runner decides whether the request or the serving stack caused the error.
    transport_error_status: int | None = None
    # True when the adapter can identify a rejection that happened inside the
    # serving stack before inference, even if an earlier turn produced output.
    transport_error_is_infrastructure: bool = False
    # True when the server answered but the body was not valid JSON. The
    # adapter puts a "[malformed response]" placeholder in ``content``; like a
    # transport error, that is not a model answer and must not be graded.
    malformed: bool = False
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None

    @property
    def outcome(self) -> CompletionOutcome:
        """Return the canonical transport outcome for this result."""
        return classify_completion_result(self)


class BackendAdapter(ABC):
    """Port implemented by backend-specific chat-completion adapters."""

    @abstractmethod
    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        api_key: str | None = None,
        base_url: str = "",
        extra_params: dict[str, Any] | None = None,
        stream: bool = False,
        response_format: dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = True,
        conversation_id: str | None = None,
    ) -> ChatCompletionResult:
        """Send a full chat-completion request.

        ``conversation_id`` names the conversation the request continues.  It
        is stable across the turns of one scenario, and an adapter configured
        with a session header sends it there so a gateway can route and cache
        by conversation.  A single-shot caller leaves it unset.
        """
        ...
