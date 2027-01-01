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
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, TypeVar

import httpx

from tool_eval_bench.domain.adapters import (
    RETRYABLE_STATUS_CODES,
    ChatCompletionResult,
    parse_retry_after_header,
)
from tool_eval_bench.utils.headers import USER_AGENT, attach_session_id, merge_headers
from tool_eval_bench.utils.sse import (
    PreEventLines,
    SseDataBuffer,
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
    delay = parse_retry_after_header(raw, now=datetime.now(timezone.utc)) if raw else None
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
    "AsyncClientLifecycle",
    "ClientLifecycleState",
    "DEFAULT_MAX_RATE_LIMIT_RETRIES",
    "DEFAULT_MAX_RETRIES",
    "PayloadFallback",
    "PreEventLines",
    "RateLimitCoordinator",
    "RateLimitObserver",
    "RateLimitPermit",
    "RateLimitStatus",
    "RetryingHTTPAdapter",
    "SseDataBuffer",
    "ThrottlePhase",
    "_backoff_delay",
    "_daily_quota_exhaustion",
    "_rate_limit_delay",
    "_retry_after_seconds",
    "parse_sse_error_field",
    "sse_payload",
    "stream_error_is_infrastructure",
]


class ClientLifecycleState(Enum):
    """Explicit lifecycle state for a lazily created ``httpx.AsyncClient``."""

    UNOPENED = "unopened"
    OPEN = "open"
    CLOSED = "closed"


class AsyncClientLifecycle:
    """Own creation, entry, external-close sync, and shutdown of one ``httpx.AsyncClient``.

    Defaults to strict one-shot semantics: double ``aenter()`` raises
    ``RuntimeError("HTTP client is already open")`` and post-close access raises
    ``RuntimeError("HTTP client is closed")``. Callers that intentionally reuse
    an adapter object after ``aclose()`` pass ``allow_reopen=True``.
    """

    def __init__(
        self,
        client_factory: Callable[[], httpx.AsyncClient],
        *,
        allow_reopen: bool = False,
    ) -> None:
        self._client_factory = client_factory
        self._allow_reopen = allow_reopen
        self._client: httpx.AsyncClient | None = None
        self._state = ClientLifecycleState.UNOPENED

    def _sync_closed_state(self) -> None:
        if self._client is not None and self._client.is_closed:
            self._client = None
            self._state = ClientLifecycleState.CLOSED

    @property
    def state(self) -> ClientLifecycleState:
        """Current lifecycle state, reconciled if the underlying client closed externally."""
        self._sync_closed_state()
        return self._state

    @property
    def client(self) -> httpx.AsyncClient | None:
        """Active open client, or None when unopened or closed."""
        self._sync_closed_state()
        return self._client

    def set_client(self, client: httpx.AsyncClient | None) -> None:
        """Install or clear a client instance (primarily for test injection)."""
        self._client = client
        if client is None:
            self._state = ClientLifecycleState.UNOPENED
        elif client.is_closed:
            self._state = ClientLifecycleState.CLOSED
        else:
            self._state = ClientLifecycleState.OPEN

    def get_client(self) -> httpx.AsyncClient:
        """Return the active client, creating it lazily on first use."""
        self._sync_closed_state()
        if self._state is ClientLifecycleState.CLOSED and not self._allow_reopen:
            raise RuntimeError("HTTP client is closed")
        if self._client is None:
            self._client = self._client_factory()
            self._state = ClientLifecycleState.OPEN
        return self._client

    async def aenter(self) -> httpx.AsyncClient:
        """Create and enter a fresh client, rejecting double-enter and post-close reuse."""
        self._sync_closed_state()
        if self._state is ClientLifecycleState.CLOSED and not self._allow_reopen:
            raise RuntimeError("HTTP client is closed")
        if self._state is ClientLifecycleState.OPEN:
            raise RuntimeError("HTTP client is already open")
        client = self._client_factory()
        self._client = client
        self._state = ClientLifecycleState.OPEN
        try:
            await client.__aenter__()
        except BaseException:
            if self._client is client:
                self._client = None
                self._state = ClientLifecycleState.CLOSED
            raise
        return client

    async def aclose(self) -> None:
        """Detach and close the active client idempotently."""
        client = self._client
        self._client = None
        self._state = ClientLifecycleState.CLOSED
        if client is not None and not client.is_closed:
            await client.aclose()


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


class ThrottlePhase(Enum):
    """Coarse throttling phase of a ``RateLimitCoordinator``."""

    IDLE = "idle"
    PAUSED = "paused"
    PACING = "pacing"


@dataclass(frozen=True, slots=True)
class RateLimitPermit:
    """Generation token issued by ``RateLimitCoordinator.acquire()``."""

    generation: int


RateLimitObserver = Callable[[RateLimitStatus], None]
PayloadFallback = Callable[[dict[str, Any], int, str], dict[str, Any] | None]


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
    def phase(self) -> ThrottlePhase:
        """Current throttling phase relative to the monotonic clock."""
        if time.monotonic() < self._pause_until:
            return ThrottlePhase.PAUSED
        if self._min_interval > 0.0:
            return ThrottlePhase.PACING
        return ThrottlePhase.IDLE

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

    async def acquire(self) -> RateLimitPermit:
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
                        async with self._lock:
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
                    return RateLimitPermit(generation=generation)

    async def on_rate_limited(
        self,
        delay: float,
        *,
        permit: RateLimitPermit | None = None,
        generation: int | None = None,
    ) -> None:
        """Record a 429: pause everyone and widen the spacing."""
        resolved_generation = permit.generation if permit is not None else generation
        async with self._lock:
            now = time.monotonic()
            target_pause = now + max(0.0, delay)
            # Count only the non-overlapping extension beyond any active pause.
            effective_wait = max(0.0, target_pause - max(now, self._pause_until))
            if resolved_generation is not None and resolved_generation < self._pressure_generation:
                if target_pause > self._pause_until:
                    self._pause_until = target_pause
                    self._total_wait += effective_wait
                    self._pressure_generation += 1
                    self._successes = 0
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
                self._total_wait += effective_wait
                interval = self._min_interval
        logger.debug("Rate limited; pacing requests %.2fs apart", interval)
        self._notify()

    async def on_success(
        self,
        permit: RateLimitPermit | None = None,
        *,
        generation: int | None = None,
    ) -> None:
        """Record a healthy response, relaxing pacing after a quiet stretch."""
        resolved_generation = permit.generation if permit is not None else generation
        async with self._lock:
            if self._min_interval <= 0.0:
                return
            if resolved_generation is not None and resolved_generation != self._pressure_generation:
                return
            if time.monotonic() < self._pause_until:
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


class _RetryKind(Enum):
    """Disposition of a retryable attempt failure."""

    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"


@dataclass(frozen=True, slots=True)
class _RetryAction:
    """Explicit retry decision produced by classifying a failed attempt."""

    kind: _RetryKind
    delay: float
    reason: str
    attempt: int
    total_attempts: int


class _SsePhase(Enum):
    """Lifecycle phase for a single SSE response stream."""

    PRE_EVENT = "pre_event"
    STREAMING = "streaming"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class _SseFallbackPayload:
    """Outcome carrying a rewritten payload for one 4xx parameter-fallback retry."""

    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _SseCompleted:
    """Outcome carrying the terminal result of one SSE stream attempt."""

    result: ChatCompletionResult


_SseAttemptOutcome = _SseFallbackPayload | _SseCompleted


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
        self._max_retries = max_retries
        self._max_rate_limit_retries = max_rate_limit_retries
        self._rate_limits = RateLimitCoordinator(observer=rate_limit_observer)
        self._default_headers: dict[str, str] = dict(default_headers or {})
        self._session_header = session_header or None
        self._max_concurrency = max_concurrency
        self._lifecycle = AsyncClientLifecycle(self._build_client, allow_reopen=True)

    @property
    def _client(self) -> httpx.AsyncClient | None:
        return self._lifecycle.client

    @_client.setter
    def _client(self, client: httpx.AsyncClient | None) -> None:
        self._lifecycle.set_client(client)

    def _build_client(self) -> httpx.AsyncClient:
        """Create the shared client without a fixed timeout (overridden per request)."""
        concurrency = self._max_concurrency or 0
        return httpx.AsyncClient(
            timeout=httpx.Timeout(120.0),  # generous default; overridden per-request
            limits=httpx.Limits(
                max_connections=max(20, concurrency + 4),
                max_keepalive_connections=max(10, concurrency),
            ),
        )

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
        return self._lifecycle.get_client()

    async def aclose(self) -> None:
        """Close the underlying HTTP client (releases connections)."""
        await self._lifecycle.aclose()

    @property
    def rate_limit_status(self) -> RateLimitStatus:
        """Cumulative rate-limit pressure seen by this adapter."""
        return self._rate_limits.status()

    def set_rate_limit_observer(self, observer: RateLimitObserver | None) -> None:
        """Route rate-limit status changes to a progress display."""
        self._rate_limits.set_observer(observer)

    async def _run_with_retries(
        self,
        attempt: Callable[[RateLimitPermit], Awaitable[_T]],
        *,
        url: str,
        acquire_permit: bool,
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
            permit = (
                await self._rate_limits.acquire()
                if acquire_permit
                else RateLimitPermit(generation=self._rate_limits.generation)
            )
            action: _RetryAction
            try:
                result = await attempt(permit)
                err_status = getattr(result, "transport_error_status", None)
                is_malformed = bool(getattr(result, "malformed", False))
                if not is_malformed and (
                    err_status is None
                    or (err_status < 500 and err_status not in RETRYABLE_STATUS_CODES)
                ):
                    await self._rate_limits.on_success(permit)
                return result
            except httpx.HTTPStatusError as exc:
                # The message quotes the full request URL. Callers keep str(exc)
                # in traces, reports and stored scores, so redact it in place
                # before any of the re-raises below; type and response survive.
                exc.args = (_redact_urls(str(exc)),)
                status = exc.response.status_code
                if status not in RETRYABLE_STATUS_CODES:
                    raise
                if status == 429:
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
                    action = _RetryAction(
                        kind=_RetryKind.RATE_LIMIT,
                        delay=_rate_limit_delay(rate_limit_retries - 1, exc.response),
                        reason=f"HTTP {status}",
                        attempt=rate_limit_retries,
                        total_attempts=rate_limit_budget,
                    )
                else:
                    if retry_index >= budget:
                        raise
                    delay = _backoff_delay(retry_index, exc.response)
                    retry_index += 1
                    action = _RetryAction(
                        kind=_RetryKind.TRANSIENT,
                        delay=delay,
                        reason=f"HTTP {status}",
                        attempt=retry_index + 1,
                        total_attempts=budget + 1,
                    )
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError) as exc:
                if retry_index >= budget:
                    raise
                delay = _backoff_delay(retry_index)
                retry_index += 1
                action = _RetryAction(
                    kind=_RetryKind.TRANSIENT,
                    delay=delay,
                    reason=type(exc).__name__,
                    attempt=retry_index + 1,
                    total_attempts=budget + 1,
                )

            if action.kind is _RetryKind.RATE_LIMIT:
                # Hold every other in-flight request too, and widen the spacing
                # between requests so the retry does not walk into the same wall.
                await self._rate_limits.on_rate_limited(action.delay, permit=permit)
                # Logged at debug: throttling is surfaced through the progress
                # display instead, so it does not interleave with result lines.
                logger.debug(
                    "Rate limited by %s; waiting %.2fs before retry %d/%d",
                    _redact_url(url),
                    action.delay,
                    action.attempt,
                    action.total_attempts,
                )
            else:
                logger.info(
                    "Transient failure from %s (%s); retrying in %.2fs (attempt %d/%d)",
                    _redact_url(url),
                    action.reason,
                    action.delay,
                    action.attempt,
                    action.total_attempts,
                )
                await asyncio.sleep(action.delay)

    async def _with_retries(
        self,
        attempt: Callable[[], Awaitable[_T]],
        *,
        url: str,
        acquire_permit: bool = False,
        max_retries: int | None = None,
        max_rate_limit_retries: int | None = None,
    ) -> _T:
        """Retry ``attempt`` under the shared policy, optionally acquiring a permit per attempt."""
        return await self._run_with_retries(
            lambda _permit: attempt(),
            url=url,
            acquire_permit=acquire_permit,
            max_retries=max_retries,
            max_rate_limit_retries=max_rate_limit_retries,
        )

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
        # Keep the caller's dict untouched if a parameter-fallback callback updates payload.
        attempt_payload = dict(payload)

        async def attempt(_permit: RateLimitPermit) -> ChatCompletionResult:
            client = self._get_client()
            return await request_fn(client, url, attempt_payload, merged_headers, req_timeout)

        return await self._run_with_retries(attempt, url=url, acquire_permit=True)

    async def _execute_json_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        parse_body: Callable[[Any, float], ChatCompletionResult | None],
        timeout: httpx.Timeout | None = None,
        fallback_payload_on_error: PayloadFallback | None = None,
        max_fallback_steps: int = 1,
        error_label: str = "Server",
        error_log_level: Callable[[int], int] | None = None,
        is_infrastructure_error: Callable[[str], bool] | None = None,
        target_logger: logging.Logger | None = None,
    ) -> ChatCompletionResult:
        """Execute a non-streaming JSON POST with optional 4xx payload-fallback retry."""
        active_payload = dict(payload)
        fallback_steps = 0
        active_logger = target_logger or logger
        while True:
            started = time.perf_counter()
            response = await client.post(url, json=active_payload, headers=headers, timeout=timeout)
            elapsed_ms = (time.perf_counter() - started) * 1000
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status >= 500 or status in RETRYABLE_STATUS_CODES:
                    raise
                body_text = exc.response.text
                if fallback_payload_on_error is not None and fallback_steps < max_fallback_steps:
                    replacement = fallback_payload_on_error(active_payload, status, body_text)
                    if replacement is not None and replacement != active_payload:
                        active_payload = dict(replacement)
                        fallback_steps += 1
                        await self._rate_limits.acquire()
                        continue
                graceful = self._graceful_error(
                    exc,
                    url,
                    elapsed_ms,
                    body_text,
                    label=error_label,
                    log_level=(
                        error_log_level(status) if error_log_level is not None else logging.WARNING
                    ),
                    is_infrastructure=(
                        is_infrastructure_error(body_text)
                        if is_infrastructure_error is not None
                        else False
                    ),
                    target_logger=active_logger,
                )
                if graceful is None:  # pragma: no cover - guarded by status check above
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

    async def _consume_sse_response(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        make_accumulator: Callable[[], _StreamAccumulator],
        parse_fallback_body: Callable[[Any, float], ChatCompletionResult | None],
        timeout: httpx.Timeout | None,
        fallback_payload_on_error: PayloadFallback | None,
        label: str,
        error_log_level: Callable[[int], int] | None,
        is_infrastructure_error: Callable[[str], bool] | None,
        handle_error_line: bool,
        active_logger: logging.Logger,
    ) -> _SseAttemptOutcome:
        """Consume one streaming POST response and return a tagged fallback or completion outcome."""
        started = time.perf_counter()
        accumulator = make_accumulator()
        phase = _SsePhase.PRE_EVENT
        unparsed_lines = PreEventLines()
        pending_graceful: tuple[httpx.HTTPStatusError, str] | None = None
        early_result: ChatCompletionResult | None = None
        fallback_result: ChatCompletionResult | None = None

        async with client.stream(
            "POST", url, json=payload, headers=headers, timeout=timeout
        ) as response:
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status >= 500 or status in RETRYABLE_STATUS_CODES:
                    await exc.response.aread()
                    raise
                body_bytes = await exc.response.aread()
                full_body_text = body_bytes.decode("utf-8", errors="replace")
                if fallback_payload_on_error is not None:
                    replacement = fallback_payload_on_error(payload, status, full_body_text)
                    if replacement is not None and replacement != payload:
                        return _SseFallbackPayload(payload=dict(replacement))
                pending_graceful = (exc, full_body_text)
            else:
                non_sse = await self._try_non_sse_json_fallback(
                    response, url, started, parse_fallback_body, active_logger
                )
                if non_sse is not None:
                    fallback_result = non_sse
                else:
                    sse_buffer = SseDataBuffer()
                    async for raw_line in response.aiter_lines():
                        line = raw_line.rstrip("\r")
                        if phase is _SsePhase.PRE_EVENT:
                            unparsed_lines.add(line)
                        if handle_error_line and line.startswith("error:"):
                            sse_buffer.reset()
                            chunk: dict[str, Any] = {"error": parse_sse_error_field(line[6:])}
                            phase = _SsePhase.STREAMING
                            early = accumulator.consume(chunk, started)
                            if early is not None:
                                early_result = early
                                break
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
                            # Transition directly to DONE so a bare [DONE] with zero
                            # prior events never falsely records STREAMING phase.
                            phase = _SsePhase.DONE
                            break

                        parsed_chunk = sse_buffer.push_data(payload_str)
                        if not isinstance(parsed_chunk, dict):
                            continue
                        phase = _SsePhase.STREAMING
                        early = accumulator.consume(parsed_chunk, started)
                        if early is not None:
                            early_result = early
                            break

        if fallback_result is not None:
            return _SseCompleted(fallback_result)
        if early_result is not None:
            return _SseCompleted(early_result)

        elapsed_ms = (time.perf_counter() - started) * 1000
        if pending_graceful is not None:
            graceful_exc, full_body_text = pending_graceful
            status = graceful_exc.response.status_code
            graceful = self._graceful_error(
                graceful_exc,
                url,
                elapsed_ms,
                full_body_text,
                label=label,
                log_level=(
                    error_log_level(status) if error_log_level is not None else logging.WARNING
                ),
                is_infrastructure=(
                    is_infrastructure_error(full_body_text)
                    if is_infrastructure_error is not None
                    else False
                ),
                target_logger=active_logger,
            )
            if graceful is None:  # pragma: no cover - guarded by status check above
                raise graceful_exc
            return _SseCompleted(graceful)

        if phase is _SsePhase.PRE_EVENT:
            data = unparsed_lines.json()
            parsed = parse_fallback_body(data, elapsed_ms) if data is not None else None
            if parsed is not None:
                return _SseCompleted(parsed)
            active_logger.warning("Malformed stream from %s: no SSE data event", _redact_url(url))
            return _SseCompleted(self._malformed_result(elapsed_ms))
        return _SseCompleted(accumulator.finalize(elapsed_ms, saw_done=(phase is _SsePhase.DONE)))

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
        fallback_payload_on_error: PayloadFallback | None = None,
        max_fallback_steps: int = 1,
        error_label: str = "Server",
        stream_error_label: str | None = None,
        error_log_level: Callable[[int], int] | None = None,
        is_infrastructure_error: Callable[[str], bool] | None = None,
        handle_error_line: bool = False,
        target_logger: logging.Logger | None = None,
    ) -> ChatCompletionResult:
        """Execute an SSE POST stream, handling 4xx fallback, non-SSE JSON, and chunk assembly."""
        active_payload = dict(payload)
        fallback_steps = 0
        active_logger = target_logger or logger
        label = stream_error_label or error_label
        while True:
            active_fallback = (
                fallback_payload_on_error if fallback_steps < max_fallback_steps else None
            )
            outcome = await self._consume_sse_response(
                client,
                url,
                active_payload,
                headers,
                make_accumulator=make_accumulator,
                parse_fallback_body=parse_fallback_body,
                timeout=timeout,
                fallback_payload_on_error=active_fallback,
                label=label,
                error_log_level=error_log_level,
                is_infrastructure_error=is_infrastructure_error,
                handle_error_line=handle_error_line,
                active_logger=active_logger,
            )
            if isinstance(outcome, _SseFallbackPayload):
                active_payload = outcome.payload
                fallback_steps += 1
                await self._rate_limits.acquire()
                continue
            return outcome.result
