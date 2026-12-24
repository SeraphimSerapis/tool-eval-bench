"""Shared HTTP retry, backoff, and rate-limit machinery for backend adapters.

Every wire format the benchmark speaks — OpenAI-compatible
(``/v1/chat/completions``), native Gemini (``:generateContent``), and the
Anthropic Messages API (``/v1/messages``) — hits the same operational
realities: transient gateway errors and, on hosted endpoints, per-minute
quotas.  The retry policy, the adaptive pacing, and the HTTP client lifecycle
live here so every adapter behaves identically under pressure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, TypeVar

import httpx

from tool_eval_bench.domain.adapters import RETRYABLE_STATUS_CODES, ChatCompletionResult
from tool_eval_bench.utils.headers import USER_AGENT, attach_session_id, merge_headers
from tool_eval_bench.utils.sse import (
    MAX_PRE_EVENT_CHARS,
    PreEventLines,
    SseDataBuffer,
    _sse_payload,
    parse_sse_error_field,
    sse_payload,
)
from tool_eval_bench.utils.urls import redact_url as _redact_url
from tool_eval_bench.utils.urls import redact_urls as _redact_urls

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Retries apply to fast failures only.  Read timeouts are deliberately NOT
# retried: the budget is already spent, and a retry would multiply the run's
# wall-clock time.  Timeouts are instead excluded from quality scoring — see
# domain.scenarios.INFRASTRUCTURE_FAILURE_KINDS.
DEFAULT_MAX_RETRIES = 2
_BACKOFF_BASE_SECONDS = 0.5
_BACKOFF_CAP_SECONDS = 8.0

# Rate limits get their own, much more patient budget.  A hosted endpoint with
# a per-minute quota (Gemini, OpenAI, Anthropic free/low tiers) will 429 an
# otherwise healthy benchmark run, and the generic transient budget above
# burns through in under two seconds — far shorter than the quota window.
DEFAULT_MAX_RATE_LIMIT_RETRIES = 6
_RATE_LIMIT_BASE_SECONDS = 2.0
_RATE_LIMIT_CAP_SECONDS = 60.0

# Adaptive pacing.  Backing off only for the failed request is not enough when
# the limit is a request *rate*: the next request runs straight back into it.
# After a 429 the adapter spaces subsequent requests out, then relaxes again
# once the endpoint stays healthy.
_PACING_STEP_SECONDS = 0.5
_PACING_MAX_SECONDS = 10.0
_PACING_DECAY_AFTER_SUCCESSES = 8


def _error_body(response: httpx.Response) -> dict | None:
    """Best-effort parse of a JSON error body; None if there isn't one."""
    try:
        data = response.json()
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _error_object(response: httpx.Response) -> dict | None:
    """Return the body's ``error`` object, or None when it is absent or not a dict.

    Google and OpenAI send ``{"error": {...}}``, but Hugging Face TGI and many
    small gateways send ``{"error": "<message>"}``. A string there must not
    break the retry loop.
    """
    data = _error_body(response)
    if data is None:
        return None
    error = data.get("error")
    return error if isinstance(error, dict) else None


def _dict_entries(value: object) -> list[dict]:
    """The dict entries of a JSON list, skipping anything else; [] for a non-list."""
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, dict)]


def _retry_delay_from_body(response: httpx.Response) -> float | None:
    """Parse Google's ``RetryInfo.retryDelay`` (e.g. ``"2s"``) from an error body.

    Only the native Gemini API sends this — OpenAI-compatible endpoints send
    ``Retry-After`` as a header instead — but checking a body that doesn't have
    it is a harmless no-op, so both wire formats can share this helper.
    """
    error = _error_object(response)
    if error is None:
        return None
    for detail in _dict_entries(error.get("details")):
        if not str(detail.get("@type", "")).endswith("RetryInfo"):
            continue
        raw = detail.get("retryDelay")
        if isinstance(raw, str) and raw.endswith("s"):
            try:
                return float(raw[:-1])
            except ValueError:
                return None
    return None


def _retry_after_seconds(
    response: httpx.Response,
    cap: float = _BACKOFF_CAP_SECONDS,
) -> float | None:
    """Parse a retry hint from the ``Retry-After`` header or a JSON error body."""
    raw = response.headers.get("Retry-After")
    delay: float | None = None
    if raw:
        try:
            delay = float(raw.strip())
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(raw)
            except (TypeError, ValueError, OverflowError):
                retry_at = None
            if retry_at is not None:
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
    if delay is None:
        delay = _retry_delay_from_body(response)
    if delay is None or not math.isfinite(delay):
        return None
    if delay < 0 or delay > cap:
        return None
    return delay


def _daily_quota_exhaustion(response: httpx.Response) -> str | None:
    """Describe a 429 as unrecoverable if it names a *daily* quota, else None.

    Google's Gemini API reports both per-minute and per-day quotas as a plain
    HTTP 429 with ``RESOURCE_EXHAUSTED``, and even attaches a ``RetryInfo``
    delay to the daily case — but that delay only reflects request pacing
    within the window, not when the daily quota itself resets. Retrying (for
    up to a few minutes, per the rate-limit budget) cannot succeed until then,
    so it is better to fail the request immediately with a clear reason than
    to silently burn the retry budget and surface as a generic timeout.
    """
    error = _error_object(response)
    if error is None:
        return None
    if error.get("status") != "RESOURCE_EXHAUSTED":
        return None
    for detail in _dict_entries(error.get("details")):
        if not str(detail.get("@type", "")).endswith("QuotaFailure"):
            continue
        for violation in _dict_entries(detail.get("violations")):
            quota_id = str(violation.get("quotaId", ""))
            if "PerDay" in quota_id:
                dims = violation.get("quotaDimensions")
                model = dims.get("model") if isinstance(dims, dict) else None
                limit = violation.get("quotaValue")
                where = f" for {model}" if model else ""
                how_many = f" (limit: {limit}/day)" if limit else ""
                return f"Daily quota exhausted{where}{how_many}"
    return None


def stream_error_is_infrastructure(status: int, *, context_overflow: bool = False) -> bool:
    """Whether an error reported inside an HTTP 200 stream is an infrastructure failure.

    Matches the retry policy: server errors and the retryable statuses (429
    included) are the endpoint's fault, not the model's. ``context_overflow``
    marks an error saying the prompt did not fit the server's context, which
    is not something the model's answer caused either.
    """
    return status >= 500 or status in RETRYABLE_STATUS_CODES or context_overflow


class _StreamAccumulator(Protocol):
    """Protocol for format-specific SSE chunk accumulators."""

    def consume(self, chunk: dict[str, Any], started: float) -> ChatCompletionResult | None: ...

    def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult: ...


__all__ = [
    "DEFAULT_MAX_RATE_LIMIT_RETRIES",
    "DEFAULT_MAX_RETRIES",
    "MAX_PRE_EVENT_CHARS",
    "PreEventLines",
    "RateLimitCoordinator",
    "RateLimitObserver",
    "RateLimitStatus",
    "RetryingHTTPAdapter",
    "SseDataBuffer",
    "_backoff_delay",
    "_daily_quota_exhaustion",
    "_rate_limit_delay",
    "_retry_after_seconds",
    "_sse_payload",
    "parse_sse_error_field",
    "sse_payload",
    "stream_error_is_infrastructure",
]


def _backoff_delay(attempt: int, response: httpx.Response | None = None) -> float:
    """Exponential backoff with full jitter, honoring a sane Retry-After."""
    if response is not None:
        hinted = _retry_after_seconds(response)
        if hinted is not None:
            return hinted
    window = min(_BACKOFF_BASE_SECONDS * (2**attempt), _BACKOFF_CAP_SECONDS)
    return random.uniform(0.0, window)


def _rate_limit_delay(attempt: int, response: httpx.Response | None = None) -> float:
    """Backoff for HTTP 429, honoring Retry-After up to a full quota window.

    Uses half jitter rather than full jitter: a near-zero sleep is wasted on a
    rate limit, but some spread is still needed so concurrent scenarios do not
    retry in lockstep.
    """
    if response is not None:
        hinted = _retry_after_seconds(response, cap=_RATE_LIMIT_CAP_SECONDS)
        if hinted is not None:
            return hinted
    window = min(_RATE_LIMIT_BASE_SECONDS * (2**attempt), _RATE_LIMIT_CAP_SECONDS)
    return window / 2 + random.uniform(0.0, window / 2)


@dataclass(frozen=True)
class RateLimitStatus:
    """Snapshot of rate-limit pressure, for progress display and reporting."""

    retries: int
    total_wait_seconds: float
    pacing_seconds: float


RateLimitObserver = Callable[[RateLimitStatus], None]

_ACQUIRED_GENERATION: ContextVar[tuple[RateLimitCoordinator, int] | None] = ContextVar(
    "_acquired_generation", default=None
)


class RateLimitCoordinator:
    """Shared rate-limit state for all requests issued by one adapter.

    Two mechanisms, both no-ops until the endpoint actually returns a 429:

    * a **pause** — every in-flight request waits out a rate-limit window
      observed by any one of them, instead of each discovering it separately;
    * **adaptive pacing** — a minimum interval between request starts that
      doubles on each rate limit and decays after sustained success.

    An optional observer receives a status snapshot whenever the pressure
    changes, so the CLI can show throttling in its progress footer instead of
    interleaving log lines with benchmark results.
    """

    def __init__(
        self,
        *,
        max_interval_seconds: float = _PACING_MAX_SECONDS,
        step_seconds: float = _PACING_STEP_SECONDS,
        observer: RateLimitObserver | None = None,
    ) -> None:
        self._lock = asyncio.Lock()
        self._max_interval = max_interval_seconds
        self._step = step_seconds
        self._observer = observer
        self._pause_until = 0.0
        self._min_interval = 0.0
        self._next_slot = 0.0
        self._pressure_generation = 0
        self._successes = 0
        self._retries = 0
        self._total_wait = 0.0

    @property
    def min_interval(self) -> float:
        """Current spacing between request starts (0.0 when unthrottled)."""
        return self._min_interval

    @property
    def generation(self) -> int:
        """Current rate-limit pressure generation."""
        return self._pressure_generation

    def set_observer(self, observer: RateLimitObserver | None) -> None:
        self._observer = observer

    def status(self) -> RateLimitStatus:
        return RateLimitStatus(
            retries=self._retries,
            total_wait_seconds=self._total_wait,
            pacing_seconds=self._min_interval,
        )

    def _notify(self) -> None:
        if self._observer is None:
            return
        try:
            self._observer(self.status())
        except Exception:  # pragma: no cover - display must never break a run
            logger.debug("Rate-limit observer raised", exc_info=True)

    async def acquire(self) -> int:
        """Wait for this request's turn under the current pacing and pause."""
        while True:
            async with self._lock:
                now = time.monotonic()
                start = max(now, self._pause_until, self._next_slot)
                reserved_next = start + self._min_interval
                self._next_slot = reserved_next
                generation = self._pressure_generation
                delay = start - now

            while True:
                if delay > 0:
                    try:
                        await asyncio.sleep(delay)
                    except BaseException:
                        if (
                            self._pressure_generation == generation
                            and self._next_slot == reserved_next
                        ):
                            self._next_slot = start
                        raise

                async with self._lock:
                    now = time.monotonic()
                    if generation != self._pressure_generation:
                        # A newer 429 changed the pause and pacing after this slot
                        # was reserved. Re-enter the queue under the new settings.
                        break
                    if now < self._pause_until:
                        break
                    if now < start:
                        # Sleep woke slightly before our reserved slot; finish
                        # waiting for the same slot rather than reserving another.
                        delay = start - now
                        continue
                    _ACQUIRED_GENERATION.set((self, generation))
                    return generation

    async def on_rate_limited(self, delay: float, *, generation: int | None = None) -> None:
        """Record a 429: pause everyone and widen the spacing."""
        async with self._lock:
            now = time.monotonic()
            target_pause = now + delay
            if generation is not None and generation < self._pressure_generation:
                if target_pause > self._pause_until:
                    self._total_wait += target_pause - max(now, self._pause_until)
                    self._pause_until = target_pause
                self._next_slot = max(self._next_slot, self._pause_until)
                self._retries += 1
                interval = self._min_interval
            else:
                self._pause_until = max(self._pause_until, target_pause)
                self._next_slot = self._pause_until
                self._min_interval = min(
                    max(self._min_interval * 2, self._step), self._max_interval
                )
                self._pressure_generation += 1
                self._successes = 0
                self._retries += 1
                self._total_wait += delay
                interval = self._min_interval
        logger.debug("Rate limited; pacing requests %.2fs apart", interval)
        self._notify()

    async def on_success(self, generation: int | None = None) -> None:
        """Record a healthy response, relaxing pacing after a quiet stretch."""
        async with self._lock:
            if self._min_interval <= 0.0:
                return
            if generation is not None and generation != self._pressure_generation:
                return
            self._successes += 1
            if self._successes < _PACING_DECAY_AFTER_SUCCESSES:
                return
            self._successes = 0
            relaxed = self._min_interval / 2
            self._min_interval = 0.0 if relaxed < self._step else relaxed
            interval = self._min_interval
        logger.debug("Rate limit eased; pacing now %.2fs apart", interval)
        self._notify()


class RetryingHTTPAdapter:
    """HTTP client lifecycle plus the shared retry / rate-limit policy.

    Concrete adapters implement the wire format; this base owns connection
    reuse, the retry budgets, the rate-limit coordinator, and the headers a
    user attaches to every request.

    ``default_headers`` ride on every request and override the adapter's own
    (a user who sets ``User-Agent`` means it).  ``session_header`` names a
    header that carries the conversation id, for gateways that route and
    cache by conversation; a request without an id gets a fresh one, since a
    single-shot question is its own conversation.
    """

    def __init__(
        self,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_rate_limit_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
        rate_limit_observer: RateLimitObserver | None = None,
        default_headers: Mapping[str, str] | None = None,
        session_header: str | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        self._client: httpx.AsyncClient | None = None
        self._max_retries = max_retries
        self._max_rate_limit_retries = max_rate_limit_retries
        self._rate_limits = RateLimitCoordinator(observer=rate_limit_observer)
        self._default_headers: dict[str, str] = dict(default_headers or {})
        self._session_header = session_header or None
        self._max_concurrency = max_concurrency

    def _request_headers(
        self, headers: Mapping[str, str], conversation_id: str | None
    ) -> dict[str, str]:
        """Merge the wire format's headers with the user's and the session id."""
        return attach_session_id(
            merge_headers({"User-Agent": USER_AGENT}, headers, self._default_headers),
            self._session_header,
            conversation_id,
        )

    def _get_client(self) -> httpx.AsyncClient:
        """Return the shared client, creating it lazily on first access.

        The client is created WITHOUT a fixed timeout — callers pass
        per-request timeouts to avoid mismatch between warm-up (60s),
        throughput (180s), and scenario requests.
        """
        if self._client is None or self._client.is_closed:
            concurrency = self._max_concurrency or 0
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(120.0),  # generous default; overridden per-request
                limits=httpx.Limits(
                    max_connections=max(20, concurrency + 4),
                    max_keepalive_connections=max(10, concurrency),
                ),
            )
        return self._client

    async def aclose(self) -> None:
        """Close the underlying HTTP client (releases connections)."""
        client = self._client
        self._client = None
        if client is not None and not client.is_closed:
            await client.aclose()

    @property
    def rate_limit_status(self) -> RateLimitStatus:
        """Cumulative rate-limit pressure seen by this adapter."""
        return self._rate_limits.status()

    def set_rate_limit_observer(self, observer: RateLimitObserver | None) -> None:
        """Route rate-limit status changes to a progress display."""
        self._rate_limits.set_observer(observer)

    def _resolved_generation(self, pre_generation: int) -> int:
        acquired = _ACQUIRED_GENERATION.get()
        if acquired is not None and acquired[0] is self._rate_limits:
            return acquired[1]
        return pre_generation

    async def _with_retries(
        self,
        attempt: Callable[[], Awaitable[_T]],
        *,
        url: str,
        max_retries: int | None = None,
        max_rate_limit_retries: int | None = None,
    ) -> _T:
        """Retry transient rate-limit / gateway failures with jittered backoff.

        Retries only conditions that fail fast and are plausibly self-healing.
        Rate limits (429) draw on a separate, larger budget than other transient
        failures, because a per-minute quota outlasts the generic backoff window.
        The final failure is re-raised so the orchestrator can classify it as an
        infrastructure failure rather than a model error.
        """
        budget = self._max_retries if max_retries is None else max_retries
        rate_limit_budget = (
            self._max_rate_limit_retries
            if max_rate_limit_retries is None
            else max_rate_limit_retries
        )
        retry_index = 0
        rate_limit_retries = 0
        while True:
            rate_limited = False
            pre_generation = self._rate_limits.generation
            token = _ACQUIRED_GENERATION.set(None)
            generation = pre_generation
            try:
                result = await attempt()
                generation = self._resolved_generation(pre_generation)
                err_status = getattr(result, "transport_error_status", None)
                is_malformed = bool(getattr(result, "malformed", False))
                if not is_malformed and (
                    err_status is None
                    or (err_status < 500 and err_status not in RETRYABLE_STATUS_CODES)
                ):
                    await self._rate_limits.on_success(generation)
                return result
            except httpx.HTTPStatusError as exc:
                generation = self._resolved_generation(pre_generation)
                # The message quotes the full request URL. Callers keep str(exc)
                # in traces, reports and stored scores, so redact it in place
                # before any of the re-raises below; type and response survive.
                exc.args = (_redact_urls(str(exc)),)
                status = exc.response.status_code
                if status not in RETRYABLE_STATUS_CODES:
                    raise
                rate_limited = status == 429
                if rate_limited:
                    exhaustion = _daily_quota_exhaustion(exc.response)
                    if exhaustion is not None:
                        logger.warning(
                            "%s from %s; not retrying (would not resolve within the retry budget)",
                            exhaustion,
                            _redact_url(url),
                        )
                        raise
                    if rate_limit_retries >= rate_limit_budget:
                        raise
                    rate_limit_retries += 1
                    delay = _rate_limit_delay(rate_limit_retries - 1, exc.response)
                    attempt_label = (rate_limit_retries, rate_limit_budget)
                else:
                    if retry_index >= budget:
                        raise
                    delay = _backoff_delay(retry_index, exc.response)
                    retry_index += 1
                    attempt_label = (retry_index + 1, budget + 1)
                reason = f"HTTP {status}"
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError) as exc:
                if retry_index >= budget:
                    raise
                delay = _backoff_delay(retry_index)
                retry_index += 1
                attempt_label = (retry_index + 1, budget + 1)
                reason = type(exc).__name__
            finally:
                _ACQUIRED_GENERATION.reset(token)

            if rate_limited:
                # Hold every other in-flight request too, and widen the spacing
                # between requests so the retry does not walk into the same wall.
                await self._rate_limits.on_rate_limited(delay, generation=generation)
                # Logged at debug: throttling is surfaced through the progress
                # display instead, so it does not interleave with result lines.
                logger.debug(
                    "Rate limited by %s; waiting %.2fs before retry %d/%d",
                    _redact_url(url),
                    delay,
                    *attempt_label,
                )
            else:
                logger.info(
                    "Transient failure from %s (%s); retrying in %.2fs (attempt %d/%d)",
                    _redact_url(url),
                    reason,
                    delay,
                    *attempt_label,
                )
                await asyncio.sleep(delay)

    @staticmethod
    def _malformed_result(elapsed_ms: float) -> ChatCompletionResult:
        """Return a standardized malformed-response placeholder result."""
        return ChatCompletionResult(
            content="[malformed response]",
            tool_calls=[],
            raw_response={},
            elapsed_ms=elapsed_ms,
            malformed=True,
        )

    @staticmethod
    def _graceful_error(
        exc: httpx.HTTPStatusError,
        url: str,
        elapsed_ms: float,
        body: str,
        *,
        label: str = "Server",
        log_level: int = logging.WARNING,
        is_infrastructure: bool = False,
        target_logger: logging.Logger | None = None,
    ) -> ChatCompletionResult | None:
        """Return a soft result for a 4xx, or None when the status must propagate."""
        status = exc.response.status_code
        if status >= 500 or status in RETRYABLE_STATUS_CODES:
            return None
        snippet = body[:200].strip()
        (target_logger or logger).log(
            log_level,
            "%s returned %d for %s: %s",
            label,
            status,
            _redact_url(url),
            snippet,
        )
        return ChatCompletionResult(
            content=f"[server error {status}] {snippet}",
            tool_calls=[],
            raw_response={},
            elapsed_ms=elapsed_ms,
            transport_error_status=status,
            transport_error_is_infrastructure=is_infrastructure,
        )

    async def _try_non_sse_json_fallback(
        self,
        response: httpx.Response,
        url: str,
        started: float,
        parse_body: Callable[[Any, float], ChatCompletionResult | None],
        active_logger: logging.Logger,
    ) -> ChatCompletionResult | None:
        """Parse a plain JSON HTTP-200 body when a streaming endpoint ignores ``stream=true``."""
        response_headers = getattr(response, "headers", None)
        content_type = str(
            response_headers.get("content-type", "text/event-stream")
            if response_headers is not None
            else "text/event-stream"
        )
        if "text/event-stream" in content_type.lower():
            return None
        body = await response.aread()
        try:
            data = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, RecursionError):
            # Some servers omit the content-type header while still sending SSE.
            return None
        elapsed_ms = (time.perf_counter() - started) * 1000
        parsed = parse_body(data, elapsed_ms)
        if parsed is not None:
            return parsed
        active_logger.warning(
            "Malformed non-SSE JSON from %s: unexpected %s",
            _redact_url(url),
            type(data).__name__,
        )
        return self._malformed_result(elapsed_ms)

    async def _execute_chat(
        self,
        *,
        url: str,
        payload: dict[str, Any],
        headers: Mapping[str, str],
        timeout_seconds: float,
        conversation_id: str | None,
        request_fn: Callable[
            [httpx.AsyncClient, str, dict[str, Any], dict[str, str], httpx.Timeout],
            Awaitable[ChatCompletionResult],
        ],
    ) -> ChatCompletionResult:
        """Merge headers, acquire rate-limit pacing, and dispatch with shared retries."""
        merged_headers = self._request_headers(headers, conversation_id)
        req_timeout = httpx.Timeout(timeout_seconds)

        async def attempt() -> ChatCompletionResult:
            await self._rate_limits.acquire()
            client = self._get_client()
            return await request_fn(client, url, payload, merged_headers, req_timeout)

        return await self._with_retries(attempt, url=url)

    async def _execute_json_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        parse_body: Callable[[Any, float], ChatCompletionResult | None],
        timeout: httpx.Timeout | None = None,
        retry_on_error: Callable[[int, str], bool] | None = None,
        error_label: str = "Server",
        error_log_level: Callable[[int], int] | None = None,
        is_infrastructure_error: Callable[[str], bool] | None = None,
        target_logger: logging.Logger | None = None,
    ) -> ChatCompletionResult:
        """Execute a non-streaming JSON POST with optional parameter-fallback retry."""
        max_attempts = 2 if retry_on_error is not None else 1
        active_logger = target_logger or logger
        for attempt_idx in range(max_attempts):
            started = time.perf_counter()
            response = await client.post(url, json=payload, headers=headers, timeout=timeout)
            elapsed_ms = (time.perf_counter() - started) * 1000
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                body_text = exc.response.text
                if (
                    attempt_idx == 0
                    and retry_on_error is not None
                    and retry_on_error(exc.response.status_code, body_text)
                ):
                    await self._rate_limits.acquire()
                    continue
                graceful = self._graceful_error(
                    exc,
                    url,
                    elapsed_ms,
                    body_text,
                    label=error_label,
                    log_level=(
                        error_log_level(exc.response.status_code)
                        if error_log_level is not None
                        else logging.WARNING
                    ),
                    is_infrastructure=(
                        is_infrastructure_error(body_text)
                        if is_infrastructure_error is not None
                        else False
                    ),
                    target_logger=active_logger,
                )
                if graceful is None:
                    raise
                return graceful
            try:
                data = response.json()
                parsed = parse_body(data, elapsed_ms)
                if parsed is None:
                    raise ValueError(f"unexpected JSON body type: {type(data).__name__}")
            except Exception as exc:
                active_logger.warning(
                    "Malformed JSON in response from %s: %s", _redact_url(url), exc
                )
                return self._malformed_result(elapsed_ms)
            return parsed
        raise AssertionError("unreachable")  # pragma: no cover

    async def _execute_sse_stream(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        make_accumulator: Callable[[], _StreamAccumulator],
        parse_fallback_body: Callable[[Any, float], ChatCompletionResult | None],
        timeout: httpx.Timeout | None = None,
        retry_on_error: Callable[[int, str], bool] | None = None,
        error_label: str = "Server",
        stream_error_label: str | None = None,
        error_log_level: Callable[[int], int] | None = None,
        is_infrastructure_error: Callable[[str], bool] | None = None,
        handle_error_line: bool = False,
        target_logger: logging.Logger | None = None,
    ) -> ChatCompletionResult:
        """Execute an SSE POST stream, handling 4xx fallback, non-SSE JSON, and chunk assembly."""
        max_attempts = 2 if retry_on_error is not None else 1
        active_logger = target_logger or logger
        label = stream_error_label or error_label
        for attempt_idx in range(max_attempts):
            started = time.perf_counter()
            accumulator = make_accumulator()
            saw_event = False
            saw_done = False
            unparsed_lines = PreEventLines()
            retry_needed = False

            async with client.stream(
                "POST", url, json=payload, headers=headers, timeout=timeout
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    if (
                        exc.response.status_code >= 500
                        or exc.response.status_code in RETRYABLE_STATUS_CODES
                    ):
                        await exc.response.aread()
                        raise
                    body_bytes = await exc.response.aread()
                    full_body_text = body_bytes.decode("utf-8", errors="replace")
                    if (
                        attempt_idx == 0
                        and retry_on_error is not None
                        and retry_on_error(exc.response.status_code, full_body_text)
                    ):
                        retry_needed = True
                    else:
                        graceful = self._graceful_error(
                            exc,
                            url,
                            elapsed_ms,
                            full_body_text,
                            label=label,
                            log_level=(
                                error_log_level(exc.response.status_code)
                                if error_log_level is not None
                                else logging.WARNING
                            ),
                            is_infrastructure=(
                                is_infrastructure_error(full_body_text)
                                if is_infrastructure_error is not None
                                else False
                            ),
                            target_logger=active_logger,
                        )
                        if graceful is None:
                            raise
                        return graceful

                if not retry_needed:
                    non_sse = await self._try_non_sse_json_fallback(
                        response, url, started, parse_fallback_body, active_logger
                    )
                    if non_sse is not None:
                        return non_sse

                    sse_buffer = SseDataBuffer()
                    async for raw_line in response.aiter_lines():
                        line = raw_line.rstrip("\r")
                        if not saw_event:
                            unparsed_lines.add(line)
                        if handle_error_line and line.startswith("error:"):
                            sse_buffer.reset()
                            chunk: dict[str, Any] = {"error": parse_sse_error_field(line[6:])}
                            saw_event = True
                            early = accumulator.consume(chunk, started)
                            if early is not None:
                                return early
                            continue

                        payload_str = sse_payload(line)
                        if payload_str is None:
                            if line == "" or line.startswith(("event:", "id:", "retry:")):
                                sse_buffer.reset()
                            continue
                        if not payload_str.strip():
                            sse_buffer.reset()
                            continue
                        if payload_str.strip() == "[DONE]":
                            sse_buffer.reset()
                            saw_event = True
                            saw_done = True
                            break

                        parsed_chunk = sse_buffer.push_data(payload_str)
                        if not isinstance(parsed_chunk, dict):
                            continue
                        saw_event = True
                        early = accumulator.consume(parsed_chunk, started)
                        if early is not None:
                            return early

            if retry_needed:
                await self._rate_limits.acquire()
                continue
            break

        elapsed_ms = (time.perf_counter() - started) * 1000
        if not saw_event:
            data = unparsed_lines.json()
            parsed = parse_fallback_body(data, elapsed_ms) if data is not None else None
            if parsed is not None:
                return parsed
            active_logger.warning("Malformed stream from %s: no SSE data event", _redact_url(url))
            return self._malformed_result(elapsed_ms)
        return accumulator.finalize(elapsed_ms, saw_done=saw_done)
