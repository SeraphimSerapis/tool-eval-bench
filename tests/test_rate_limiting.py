"""Rate-limit handling in the OpenAI-compatible adapter.

Covers the 429-specific retry budget, Retry-After handling across a full quota
window, and the adaptive pacing that keeps a benchmark run alive against a
hosted endpoint with per-minute quotas.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from tool_eval_bench.adapters import http_retry
from tool_eval_bench.adapters.http_retry import (
    DEFAULT_MAX_RATE_LIMIT_RETRIES,
    DEFAULT_MAX_RETRIES,
    AsyncClientLifecycle,
    ClientLifecycleState,
    RateLimitCoordinator,
    RateLimitPermit,
    RetryingHTTPAdapter,
    ThrottlePhase,
    _daily_quota_exhaustion,
    _rate_limit_delay,
    _retry_after_seconds,
)
from tool_eval_bench.adapters.openai_compat import (
    OpenAICompatibleAdapter as Adapter,
)
from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.scenarios import FailureKind
from tool_eval_bench.runner.orchestrator import _classify_runtime_error

_OK = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}

# A real response body from Google's Gemini API for a daily free-tier quota.
_DAILY_QUOTA_BODY = {
    "error": {
        "code": 429,
        "message": "You exceeded your current quota... Please retry in 36.36s.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        "quotaDimensions": {"location": "global", "model": "gemini-3.7-flash"},
                        "quotaValue": "20",
                    }
                ],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "36s"},
        ],
    }
}

# A per-minute quota — the ordinary, retryable case.
_PER_MINUTE_QUOTA_BODY = {
    "error": {
        "code": 429,
        "message": "Quota exceeded.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                        "quotaValue": "15",
                    }
                ],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2s"},
        ],
    }
}


def _adapter(handler, *, paced: bool = False, **kwargs) -> Adapter:
    """Adapter over a mock transport, with pacing disabled unless asked for.

    Pacing sleeps for real; tests that care about it drive the coordinator
    directly rather than paying its wall-clock cost on every retry test.
    """
    adapter = Adapter(**kwargs)
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    if not paced:
        adapter._rate_limits = RateLimitCoordinator(
            max_interval_seconds=0.0,
            step_seconds=0.0,
            observer=kwargs.get("rate_limit_observer"),
        )
    return adapter


@pytest.fixture
def no_sleep(monkeypatch) -> None:
    """Make backoff instant so tests exercise control flow, not wall clock."""
    monkeypatch.setattr(
        "tool_eval_bench.adapters.http_retry._rate_limit_delay", lambda *a, **k: 0.0
    )
    monkeypatch.setattr("tool_eval_bench.adapters.http_retry._backoff_delay", lambda *a, **k: 0.0)


class TestRateLimitBackoff:
    def test_rate_limit_budget_is_larger_than_generic_budget(self) -> None:
        """A per-minute quota outlasts the generic transient window."""
        assert DEFAULT_MAX_RATE_LIMIT_RETRIES > DEFAULT_MAX_RETRIES

    def test_retry_after_beyond_generic_cap_is_honored_for_rate_limits(self) -> None:
        resp = httpx.Response(429, headers={"Retry-After": "30"})
        assert _retry_after_seconds(resp) is None  # generic cap rejects it
        assert _retry_after_seconds(resp, cap=60.0) == 30.0
        assert _rate_limit_delay(0, resp) == 30.0

    def test_absurd_retry_after_falls_back_to_computed_backoff(self) -> None:
        resp = httpx.Response(429, headers={"Retry-After": "9999"})
        assert 1.0 <= _rate_limit_delay(0, resp) <= 2.0

    def test_backoff_grows_and_is_capped(self) -> None:
        assert 1.0 <= _rate_limit_delay(0) <= 2.0
        assert 2.0 <= _rate_limit_delay(1) <= 4.0
        assert 30.0 <= _rate_limit_delay(20) <= 60.0

    def test_backoff_never_returns_a_useless_near_zero_sleep(self) -> None:
        assert all(_rate_limit_delay(0) >= 1.0 for _ in range(50))

    def test_retry_delay_parsed_from_gemini_body_when_no_header(self) -> None:
        """Gemini sends RetryInfo.retryDelay in the JSON body, not Retry-After."""
        resp = httpx.Response(429, json=_PER_MINUTE_QUOTA_BODY)
        assert _retry_after_seconds(resp, cap=60.0) == 2.0
        assert _rate_limit_delay(0, resp) == 2.0

    def test_header_wins_over_body_when_both_present(self) -> None:
        resp = httpx.Response(429, headers={"Retry-After": "5"}, json=_PER_MINUTE_QUOTA_BODY)
        assert _retry_after_seconds(resp, cap=60.0) == 5.0

    def test_http_date_retry_after_is_honored(self, monkeypatch) -> None:
        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 10, 19, 12, 0, 0, tzinfo=timezone.utc)

        monkeypatch.setattr(http_retry, "datetime", FixedDateTime)
        response = httpx.Response(
            429,
            headers={"Retry-After": "Mon, 19 Oct 2026 12:00:30 GMT"},
            json=_PER_MINUTE_QUOTA_BODY,
        )

        assert _retry_after_seconds(response, cap=60.0) == 30.0
        assert _rate_limit_delay(0, response) == 30.0

    def test_expired_http_date_does_not_add_backoff(self, monkeypatch) -> None:
        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 10, 19, 12, 0, 0, tzinfo=timezone.utc)

        monkeypatch.setattr(http_retry, "datetime", FixedDateTime)
        response = httpx.Response(429, headers={"Retry-After": "Sun, 18 Oct 2026 12:00:00 GMT"})

        assert _retry_after_seconds(response, cap=60.0) == 0.0

    def test_http_date_beyond_cap_falls_back_to_exponential_backoff(self, monkeypatch) -> None:
        class FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 10, 19, 12, 0, 0, tzinfo=timezone.utc)

        monkeypatch.setattr(http_retry, "datetime", FixedDateTime)
        response = httpx.Response(429, headers={"Retry-After": "Mon, 19 Oct 2026 12:05:00 GMT"})

        assert _retry_after_seconds(response, cap=60.0) is None

    def test_malformed_body_does_not_crash_retry_parsing(self) -> None:
        resp = httpx.Response(429, content=b"not json")
        assert _retry_after_seconds(resp, cap=60.0) is None


class TestDailyQuotaExhaustion:
    def test_daily_quota_is_detected(self) -> None:
        resp = httpx.Response(429, json=_DAILY_QUOTA_BODY)
        reason = _daily_quota_exhaustion(resp)
        assert reason is not None
        assert "gemini-3.7-flash" in reason
        assert "20" in reason

    def test_per_minute_quota_is_not_daily_exhaustion(self) -> None:
        resp = httpx.Response(429, json=_PER_MINUTE_QUOTA_BODY)
        assert _daily_quota_exhaustion(resp) is None

    def test_non_quota_429_is_not_daily_exhaustion(self) -> None:
        resp = httpx.Response(429, text="slow down")
        assert _daily_quota_exhaustion(resp) is None

    def test_ordinary_openai_error_body_is_not_daily_exhaustion(self) -> None:
        resp = httpx.Response(429, json={"error": {"message": "rate limited", "type": "..."}})
        assert _daily_quota_exhaustion(resp) is None

    @pytest.mark.asyncio
    async def test_daily_quota_fails_fast_without_burning_the_retry_budget(self, no_sleep) -> None:
        """A daily quota cannot recover within any retry budget; retrying wastes minutes
        and would otherwise surface as an unexplained scenario timeout."""
        attempts = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            return httpx.Response(429, json=_DAILY_QUOTA_BODY)

        adapter = _adapter(handler, max_rate_limit_retries=6)
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert excinfo.value.response.status_code == 429
        assert attempts["n"] == 1  # no retries at all
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_per_minute_quota_still_retries_normally(self, no_sleep) -> None:
        """Only the daily case should fail fast; ordinary rate limits still recover."""
        attempts = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx.Response(429, json=_PER_MINUTE_QUOTA_BODY)
            return httpx.Response(200, json=_OK)

        adapter = _adapter(handler)
        result = await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert result.content == "hi"
        assert attempts["n"] == 2
        await adapter.aclose()


# Hugging Face TGI's ``ErrorResponse`` shape, also common on small gateways.
_STRING_ERROR_BODY = {"error": "Model is overloaded", "error_type": "overloaded"}


@pytest.fixture
def instant_real_backoff(monkeypatch) -> None:
    """Run the real delay functions, so they parse the error body, then wait 0s."""
    real_rate_limit_delay = http_retry._rate_limit_delay
    real_backoff_delay = http_retry._backoff_delay

    def rate_limit_delay(attempt, response=None):
        real_rate_limit_delay(attempt, response)
        return 0.0

    def backoff_delay(attempt, response=None):
        real_backoff_delay(attempt, response)
        return 0.0

    monkeypatch.setattr(http_retry, "_rate_limit_delay", rate_limit_delay)
    monkeypatch.setattr(http_retry, "_backoff_delay", backoff_delay)


class TestNonDictErrorBodies:
    """Error bodies that are not Google's ``{"error": {...}}`` must not crash retries."""

    @pytest.mark.parametrize("status", [429, 503])
    def test_string_error_has_no_retry_hint_or_daily_quota(self, status) -> None:
        resp = httpx.Response(status, json=_STRING_ERROR_BODY)
        assert _retry_after_seconds(resp, cap=60.0) is None
        assert _daily_quota_exhaustion(resp) is None

    def test_malformed_quota_entries_are_skipped(self) -> None:
        body = {
            "error": {
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    "junk",
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            "junk",
                            {
                                "quotaId": "GenerateRequestsPerDayPerProjectPerModel",
                                "quotaDimensions": "global",
                                "quotaValue": "20",
                            },
                        ],
                    },
                ],
            }
        }
        resp = httpx.Response(429, json=body)
        assert _daily_quota_exhaustion(resp) == "Daily quota exhausted (limit: 20/day)"

    def test_non_list_details_are_ignored(self) -> None:
        body = {"error": {"status": "RESOURCE_EXHAUSTED", "details": 5}}
        resp = httpx.Response(429, json=body)
        assert _daily_quota_exhaustion(resp) is None
        assert _retry_after_seconds(resp, cap=60.0) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [429, 503])
    async def test_string_error_body_is_retried(self, instant_real_backoff, status) -> None:
        attempts = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx.Response(status, json=_STRING_ERROR_BODY)
            return httpx.Response(200, json=_OK)

        adapter = _adapter(handler)
        result = await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert result.content == "hi"
        assert attempts["n"] == 2
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_persistent_string_error_is_a_server_error(self, instant_real_backoff) -> None:
        """Once retries run out it must classify as infrastructure, not a model crash."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json=_STRING_ERROR_BODY)

        adapter = _adapter(handler, max_retries=1)
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert _classify_runtime_error(excinfo.value) == FailureKind.SERVER_ERROR
        await adapter.aclose()


class TestRateLimitRetries:
    @pytest.mark.asyncio
    async def test_run_survives_a_burst_of_rate_limits(self, no_sleep) -> None:
        """The generic budget (2) would have failed this scenario; 429s get more."""
        attempts = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] <= 4:
                return httpx.Response(429, text="quota exceeded")
            return httpx.Response(200, json=_OK)

        adapter = _adapter(handler)
        result = await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert result.content == "hi"
        assert attempts["n"] == 5
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_persistent_rate_limit_still_propagates(self, no_sleep) -> None:
        """A permanently throttled endpoint is infrastructure, not a model fail."""
        attempts = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            return httpx.Response(429, text="quota exceeded")

        adapter = _adapter(handler, max_rate_limit_retries=3)
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert excinfo.value.response.status_code == 429
        assert attempts["n"] == 4
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_rate_limits_do_not_consume_the_generic_budget(self, no_sleep) -> None:
        """429s then a 503 — the 503 must still get its own retries."""
        seen: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(len(seen))
            if len(seen) <= 3:
                return httpx.Response(429, text="slow down")
            if len(seen) <= 5:
                return httpx.Response(503, text="overloaded")
            return httpx.Response(200, json=_OK)

        adapter = _adapter(handler)
        result = await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert result.content == "hi"
        assert len(seen) == 6
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_streamed_rate_limit_is_retried(self, no_sleep) -> None:
        attempts = {"n": 0}
        body = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx.Response(429, text="slow down")
            return httpx.Response(
                200, content=body.encode(), headers={"content-type": "text/event-stream"}
            )

        adapter = _adapter(handler)
        result = await adapter.chat_completion(
            model="m", messages=[], base_url="http://x", stream=True
        )

        assert result.content == "hi"
        assert attempts["n"] == 2
        await adapter.aclose()


_REAL_SLEEP = asyncio.sleep


class _VirtualClock:
    """A clock the coordinator reads and the test advances.

    `RateLimitCoordinator` derives every delay from `time.monotonic` and then
    waits it out with `asyncio.sleep`. Substituting both inside the module
    under test turns "how long did the wall clock say this took" into "what
    spacing did the coordinator actually reserve", which is the thing worth
    asserting, and it runs in no time at all.

    `sleep` has to advance the clock rather than only record: `acquire` re-reads
    `time.monotonic` in a loop until a declared pause has expired, so a sleep
    that left the clock alone would spin there forever.
    """

    def __init__(self) -> None:
        self._start = 1_000.0
        self._now = self._start
        self.requested: list[float] = []
        self.sleep_gate: asyncio.Event | None = None

    def monotonic(self) -> float:
        return self._now

    async def sleep(self, delay: float) -> None:
        self.requested.append(delay)
        if self.sleep_gate is not None:
            await self.sleep_gate.wait()
        self._now += max(0.0, delay)
        await _REAL_SLEEP(0)  # yield, so gathered acquirers interleave

    @property
    def elapsed(self) -> float:
        return self._now - self._start


@pytest.fixture
def virtual_clock(monkeypatch) -> _VirtualClock:
    """Give `http_retry` a clock this test drives, and nothing else."""
    clock = _VirtualClock()
    # Patching the module's own names keeps the substitution out of every other
    # module. `http_retry` uses exactly `time.monotonic`, `asyncio.Lock` and
    # `asyncio.sleep`, so anything it grows later fails loudly here.
    monkeypatch.setattr(http_retry, "time", clock)
    monkeypatch.setattr(
        http_retry, "asyncio", SimpleNamespace(Lock=asyncio.Lock, sleep=clock.sleep)
    )
    return clock


class TestAdaptivePacing:
    @pytest.mark.asyncio
    async def test_pacing_stays_off_until_a_rate_limit_is_seen(self) -> None:
        """Local endpoints must not pay for hosted-quota handling."""
        adapter = _adapter(lambda request: httpx.Response(200, json=_OK), paced=True)
        for _ in range(3):
            await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert adapter._rate_limits.min_interval == 0.0
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_pacing_widens_on_each_rate_limit(self) -> None:
        coordinator = RateLimitCoordinator(max_interval_seconds=4.0, step_seconds=0.5)

        await coordinator.on_rate_limited(0.0)
        assert coordinator.min_interval == 0.5
        await coordinator.on_rate_limited(0.0)
        assert coordinator.min_interval == 1.0

        for _ in range(10):
            await coordinator.on_rate_limited(0.0)
        assert coordinator.min_interval == 4.0  # capped

    @pytest.mark.asyncio
    async def test_pacing_decays_after_sustained_success(self) -> None:
        coordinator = RateLimitCoordinator(step_seconds=0.5)
        await coordinator.on_rate_limited(0.0)
        await coordinator.on_rate_limited(0.0)
        assert coordinator.min_interval == 1.0

        for _ in range(8):
            await coordinator.on_success()
        assert coordinator.min_interval == 0.5

        for _ in range(8):
            await coordinator.on_success()
        assert coordinator.min_interval == 0.0  # below one step → unthrottled

    @pytest.mark.asyncio
    async def test_pause_holds_concurrent_requests_together(self, virtual_clock) -> None:
        """One request's 429 must slow the whole run, not just that request."""
        coordinator = RateLimitCoordinator()
        await coordinator.on_rate_limited(0.25)

        await asyncio.gather(*(coordinator.acquire() for _ in range(4)))

        # Four waits, not one: the request that saw the 429 waits out the pause
        # it declared, and the other three wait for the pacing that same 429
        # switched on.
        assert len(virtual_clock.requested) == 4
        assert virtual_clock.requested[0] == pytest.approx(0.25)
        assert virtual_clock.requested[1:] == pytest.approx([coordinator.min_interval] * 3)

    @pytest.mark.asyncio
    async def test_new_rate_limit_reschedules_requests_already_waiting(self, virtual_clock) -> None:
        coordinator = RateLimitCoordinator(step_seconds=0.1, max_interval_seconds=1.0)
        await coordinator.on_rate_limited(0.25)

        virtual_clock.sleep_gate = asyncio.Event()
        waiters = [asyncio.create_task(coordinator.acquire()) for _ in range(3)]
        while len(virtual_clock.requested) < 3:
            await _REAL_SLEEP(0)

        # These requests reserved slots under the first pause. A later 429
        # extends that pause and doubles the spacing while they are asleep.
        await coordinator.on_rate_limited(0.5)
        virtual_clock.sleep_gate.set()
        await asyncio.gather(*waiters)

        assert coordinator.min_interval == pytest.approx(0.2)
        assert virtual_clock.requested[-2:] == pytest.approx([0.2, 0.2])

    @pytest.mark.asyncio
    async def test_paced_requests_are_spaced_out(self, virtual_clock) -> None:
        coordinator = RateLimitCoordinator(step_seconds=0.1)
        await coordinator.on_rate_limited(0.0)  # min_interval = 0.1

        for _ in range(3):
            await coordinator.acquire()

        # The first acquire is free and the next two wait one step each, which
        # the old wall-clock lower bound could only approximate.
        assert virtual_clock.requested == pytest.approx([0.1, 0.1])
        assert virtual_clock.elapsed == pytest.approx(0.2)


class TestDisplayReporting:
    """Throttling belongs in the progress footer, not in log lines between results."""

    @pytest.mark.asyncio
    async def test_observer_receives_status_updates(self, no_sleep) -> None:
        seen: list[tuple[int, float]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if len(seen) < 2:
                return httpx.Response(429, text="slow down")
            return httpx.Response(200, json=_OK)

        adapter = _adapter(handler)
        adapter._rate_limits = RateLimitCoordinator(max_interval_seconds=0.01, step_seconds=0.001)
        adapter.set_rate_limit_observer(lambda s: seen.append((s.retries, s.pacing_seconds)))

        await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert [retries for retries, _ in seen] == [1, 2]
        assert seen[-1][1] > seen[0][1]  # pacing widened
        assert adapter.rate_limit_status.retries == 2
        await adapter.aclose()

    @pytest.mark.asyncio
    async def test_a_broken_observer_never_breaks_the_run(self, no_sleep) -> None:
        attempts = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx.Response(429, text="slow down")
            return httpx.Response(200, json=_OK)

        def boom(status) -> None:
            raise RuntimeError("display exploded")

        adapter = _adapter(handler, rate_limit_observer=boom)
        result = await adapter.chat_completion(model="m", messages=[], base_url="http://x")

        assert result.content == "hi"
        await adapter.aclose()

    def test_display_shows_throttling_in_footer_and_summary(self) -> None:
        from tool_eval_bench.adapters.http_retry import RateLimitStatus
        from tool_eval_bench.cli.display import BenchmarkDisplay

        display = BenchmarkDisplay("m", "vllm", "http://x", scenarios=[])
        assert "rate limit" not in display._build_footer().plain.lower()

        display.on_rate_limit(RateLimitStatus(retries=3, total_wait_seconds=12.0, pacing_seconds=1))
        footer = display._build_footer().plain

        assert "3 rate limits" in footer
        assert "pacing 1.0s" in footer


@pytest.mark.asyncio
async def test_http_retry_nan_slot_rollback_and_stream_error_pacing() -> None:
    for header_val in ("nan", "inf", "-inf"):
        resp = httpx.Response(429, headers={"Retry-After": header_val})
        assert _retry_after_seconds(resp) is None

    body_inf = httpx.Response(
        429,
        json={
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "Infinitys",
                    }
                ]
            }
        },
    )
    assert _retry_after_seconds(body_inf) is None

    coord = RateLimitCoordinator(step_seconds=5.0, max_interval_seconds=10.0)
    await coord.on_rate_limited(5.0)
    slot_before = coord._next_slot
    waiter = asyncio.create_task(coord.acquire())
    await asyncio.sleep(0)
    assert coord._next_slot > slot_before
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert coord._next_slot <= coord._pause_until

    retrying = RetryingHTTPAdapter()
    await retrying._rate_limits.on_rate_limited(0.0)
    assert retrying._rate_limits.min_interval == 0.5
    for _ in range(10):
        await retrying._with_retries(
            lambda: asyncio.sleep(
                0,
                result=ChatCompletionResult(content="[err]", transport_error_status=503),
            ),
            url="http://localhost:8000/v1/chat/completions",
        )
    assert retrying._rate_limits.min_interval == 0.5

    for _ in range(8):
        await retrying._with_retries(
            lambda: asyncio.sleep(0, result=ChatCompletionResult(content="ok")),
            url="http://localhost:8000/v1/chat/completions",
        )
    assert retrying._rate_limits.min_interval == 0.0


@pytest.mark.asyncio
async def test_rate_limit_coordinator_stale_success_locked_cancel_and_burst_coalescing(
    virtual_clock: _VirtualClock,
) -> None:
    # A1.1: pre-429 responses (stale generation) do not relax pacing after a 429.
    coord = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)
    permit0 = await coord.acquire()
    assert permit0 == RateLimitPermit(generation=0)
    await coord.on_rate_limited(0.0, permit=permit0)
    assert coord.min_interval == 0.5
    for _ in range(8):
        await coord.on_success(permit0)
    assert coord.min_interval == 0.5
    assert coord._successes == 0  # noqa: SLF001

    # A1.2: concurrent on_success checks _min_interval <= 0.0 under lock without double decay.
    notifications = 0
    coord.set_observer(lambda _s: nonlocal_inc())

    def nonlocal_inc() -> None:
        nonlocal notifications
        notifications += 1

    permit1 = RateLimitPermit(generation=coord.generation)
    for _ in range(7):
        await coord.on_success(generation=permit1.generation)
    assert coord.min_interval == 0.5
    await asyncio.gather(*(coord.on_success(permit1) for _ in range(4)))
    assert coord.min_interval == 0.0
    assert coord._successes == 0  # noqa: SLF001
    assert notifications == 1

    # A1.3: cancelling acquire while _lock is held waits for _lock before rolling back _next_slot.
    coord_cancel = RateLimitCoordinator(step_seconds=5.0, max_interval_seconds=10.0)
    await coord_cancel.on_rate_limited(5.0)
    slot_before = coord_cancel._next_slot  # noqa: SLF001
    virtual_clock.sleep_gate = asyncio.Event()
    waiter = asyncio.create_task(coord_cancel.acquire())
    while len(virtual_clock.requested) < 1:
        await _REAL_SLEEP(0)
    assert coord_cancel._next_slot > slot_before  # noqa: SLF001
    async with coord_cancel._lock:  # noqa: SLF001
        waiter.cancel()
        await _REAL_SLEEP(0)
        assert coord_cancel._next_slot > slot_before  # noqa: SLF001
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert coord_cancel._next_slot == pytest.approx(slot_before)  # noqa: SLF001
    virtual_clock.sleep_gate.set()

    # A1.4: simultaneous 429 burst from same generation coalesces interval, wait, and preserves _next_slot.
    coord_burst = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=8.0)
    permit = await coord_burst.acquire()
    await coord_burst.on_rate_limited(2.0, permit=permit)
    # Queue a gen-1 waiter so _next_slot advances ahead of _pause_until.
    virtual_clock.requested.clear()
    virtual_clock.sleep_gate = asyncio.Event()
    queued = asyncio.create_task(coord_burst.acquire())
    while not virtual_clock.requested:
        await _REAL_SLEEP(0)
    slot_after_queue = coord_burst._next_slot  # noqa: SLF001
    # Coalesced 429 from stale permit with shorter delay must not double interval,
    # double-count overlapping wait, bump generation, or pull _next_slot backward.
    await coord_burst.on_rate_limited(1.0, permit=permit)
    assert coord_burst.min_interval == pytest.approx(0.5)
    assert coord_burst.status().total_wait_seconds == pytest.approx(2.0)
    assert coord_burst.generation == 1
    assert coord_burst._next_slot == pytest.approx(slot_after_queue)  # noqa: SLF001
    # Coalesced 429 with longer delay only adds the non-overlapping extension and bumps generation.
    await coord_burst.on_rate_limited(3.5, permit=permit)
    assert coord_burst.min_interval == pytest.approx(0.5)
    assert coord_burst.status().total_wait_seconds == pytest.approx(3.5)
    assert coord_burst.generation == 2
    assert coord_burst._next_slot >= coord_burst._pause_until  # noqa: SLF001
    virtual_clock.sleep_gate.set()
    await queued


@pytest.mark.asyncio
async def test_with_retries_ignores_malformed_and_stale_pre429_successes_and_aclose_race(
    no_sleep,
) -> None:
    # A3.1: malformed results do not decay pacing.
    retrying = RetryingHTTPAdapter()
    await retrying._rate_limits.on_rate_limited(0.0)  # noqa: SLF001
    for _ in range(8):
        await retrying._with_retries(  # noqa: SLF001
            lambda: asyncio.sleep(
                0, result=ChatCompletionResult(content="[malformed]", malformed=True)
            ),
            url="http://localhost:8000/v1/chat/completions",
        )
    assert retrying._rate_limits.min_interval == 0.5  # noqa: SLF001

    # A1.1 end-to-end: in-flight task started before 429 cannot relax pacing after 429.
    in_flight_started = asyncio.Event()
    release_in_flight = asyncio.Event()
    calls = 0

    async def slow_pre429() -> ChatCompletionResult:
        await adapter._rate_limits.acquire()  # noqa: SLF001
        in_flight_started.set()
        await release_in_flight.wait()
        return ChatCompletionResult(content="ok")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json=_OK)

    adapter = _adapter(handler)
    adapter._rate_limits = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)  # noqa: SLF001
    adapter._rate_limits._successes = 0  # noqa: SLF001
    slow_task = asyncio.create_task(
        adapter._with_retries(slow_pre429, url="http://localhost:8000/v1/chat/completions")  # noqa: SLF001
    )
    await in_flight_started.wait()
    await adapter._rate_limits.on_rate_limited(0.0)  # noqa: SLF001
    adapter._rate_limits._successes = 7  # noqa: SLF001
    release_in_flight.set()
    await slow_task
    assert adapter._rate_limits.min_interval == 0.5  # noqa: SLF001
    assert adapter._rate_limits._successes == 7  # noqa: SLF001
    await adapter.aclose()

    # A2.1: concurrent _get_client during aclose is not overwritten with None.
    closing_started = asyncio.Event()
    release_close = asyncio.Event()

    class _SlowCloseClient:
        is_closed = False

        async def aclose(self) -> None:
            self.is_closed = True
            closing_started.set()
            await release_close.wait()

    adapter2 = RetryingHTTPAdapter()
    adapter2._client = _SlowCloseClient()  # type: ignore[assignment]  # noqa: SLF001
    close_task = asyncio.create_task(adapter2.aclose())
    await closing_started.wait()
    recreated = adapter2._get_client()  # noqa: SLF001
    release_close.set()
    await close_task
    assert adapter2._client is recreated  # noqa: SLF001
    await adapter2.aclose()


@pytest.mark.asyncio
async def test_throttle_phase_pause_blocks_decay_and_overlapping_waits(
    virtual_clock: _VirtualClock,
) -> None:
    coord = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)
    assert coord.phase is ThrottlePhase.IDLE

    p0 = await coord.acquire()
    await coord.on_rate_limited(5.0, permit=p0)
    assert coord.phase is ThrottlePhase.PAUSED
    assert coord.min_interval == pytest.approx(0.5)
    assert coord.status().total_wait_seconds == pytest.approx(5.0)
    assert coord.generation == 1

    # Overlapping current-generation 429 inside the active pause does not double-count wait.
    await coord.on_rate_limited(2.0, generation=coord.generation)
    assert coord.status().total_wait_seconds == pytest.approx(5.0)
    assert coord.min_interval == pytest.approx(1.0)
    assert coord.generation == 2

    # Extending past the active pause adds only the marginal extension.
    await coord.on_rate_limited(7.0, generation=coord.generation)
    assert coord.status().total_wait_seconds == pytest.approx(7.0)
    assert coord.min_interval == pytest.approx(2.0)
    assert coord.generation == 3

    # Successes during an active pause cannot decay _min_interval or advance _successes.
    active = RateLimitPermit(generation=coord.generation)
    for _ in range(16):
        await coord.on_success(active)
    assert coord.phase is ThrottlePhase.PAUSED
    assert coord.min_interval == pytest.approx(2.0)
    assert coord._successes == 0  # noqa: SLF001

    # Once the pause expires, phase moves to PACING and sustained successes relax to IDLE.
    virtual_clock._now += 7.0  # noqa: SLF001
    assert coord.phase is ThrottlePhase.PACING
    for _ in range(24):
        await coord.on_success(active)
    assert coord.min_interval == pytest.approx(0.0)
    assert coord.phase is ThrottlePhase.IDLE


@pytest.mark.asyncio
async def test_execute_chat_permit_flow_payload_isolation_and_429_guard(
    virtual_clock: _VirtualClock,
) -> None:
    calls = 0
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_OK)

    adapter = _adapter(handler)
    adapter._rate_limits = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)  # noqa: SLF001
    await adapter._rate_limits.on_rate_limited(0.0)  # noqa: SLF001
    adapter._rate_limits._successes = 7  # noqa: SLF001
    assert adapter._rate_limits.generation == 1  # noqa: SLF001

    # Queue _execute_chat behind a sleep, then bump generation to 2 before acquire finishes.
    virtual_clock.sleep_gate = asyncio.Event()

    async def mutating_request(
        _client: httpx.AsyncClient,
        _url: str,
        req_payload: dict[str, object],
        _headers: dict[str, str],
        _timeout: httpx.Timeout,
    ) -> ChatCompletionResult:
        seen_payloads.append(dict(req_payload))
        req_payload["mutated"] = True
        return ChatCompletionResult(content="ok")

    caller_payload: dict[str, object] = {"model": "m"}
    task = asyncio.create_task(
        adapter._execute_chat(  # noqa: SLF001
            url="http://x/v1/chat/completions",
            payload=caller_payload,
            headers={},
            timeout_seconds=5.0,
            conversation_id=None,
            request_fn=mutating_request,
        )
    )
    await _REAL_SLEEP(0)
    # Pause and bump generation while the waiter is still inside acquire().
    await adapter._rate_limits.on_rate_limited(0.5)  # noqa: SLF001
    adapter._rate_limits._successes = 7  # noqa: SLF001
    virtual_clock.sleep_gate.set()
    result = await task
    assert result.content == "ok"
    assert caller_payload == {"model": "m"}
    assert seen_payloads == [{"model": "m"}]
    # The request acquired generation=2 inside _run_with_retries, so its success relaxed gen 2.
    assert adapter._rate_limits.min_interval == pytest.approx(0.5)  # noqa: SLF001

    # Cancelling a waiter after a newer 429 bumped generation must not roll back the new slot.
    coord_gen_change = RateLimitCoordinator(step_seconds=5.0, max_interval_seconds=10.0)
    await coord_gen_change.on_rate_limited(5.0)
    virtual_clock.requested.clear()
    virtual_clock.sleep_gate = asyncio.Event()
    waiter = asyncio.create_task(coord_gen_change.acquire())
    while not virtual_clock.requested:
        await _REAL_SLEEP(0)
    await coord_gen_change.on_rate_limited(8.0)
    slot_after_new_429 = coord_gen_change._next_slot  # noqa: SLF001
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert coord_gen_change._next_slot == pytest.approx(slot_after_new_429)  # noqa: SLF001
    virtual_clock.sleep_gate.set()
    await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_execute_request_fallback_hook_preserves_429_tracking_and_retries_once(
    no_sleep, stream: bool
) -> None:
    # 1. HTTP 429 propagates to _run_with_retries without invoking fallback_payload_on_error.
    rl_calls = 0

    def rl_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal rl_calls
        rl_calls += 1
        if rl_calls == 1:
            return httpx.Response(429, text="slow down")
        if stream:
            return httpx.Response(
                200,
                content=b'data: {"ok": true}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_OK)

    class _SimpleAcc:
        def __init__(self) -> None:
            self.saw_chunk = False

        def consume(
            self, _chunk: dict[str, object], _started: float
        ) -> ChatCompletionResult | None:
            self.saw_chunk = True
            return None

        def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult:
            return ChatCompletionResult(
                content="ok" if self.saw_chunk and saw_done else "",
                elapsed_ms=elapsed_ms,
            )

    rl_adapter = _adapter(rl_handler)
    rl_adapter._rate_limits = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)  # noqa: SLF001
    fallback_calls = 0

    def always_fallback(
        req_payload: dict[str, object], _status: int, _body: str
    ) -> dict[str, object]:
        nonlocal fallback_calls
        fallback_calls += 1
        return {**req_payload, "rewritten": True}

    async def send_req(
        client: httpx.AsyncClient,
        url: str,
        req_payload: dict[str, object],
        headers: dict[str, str],
        timeout: httpx.Timeout,
    ) -> ChatCompletionResult:
        if stream:
            return await rl_adapter._execute_sse_stream(  # noqa: SLF001
                client,
                url,
                req_payload,
                headers,
                make_accumulator=_SimpleAcc,
                parse_fallback_body=lambda _data, _elapsed: None,
                timeout=timeout,
                fallback_payload_on_error=always_fallback,
            )
        return await rl_adapter._execute_json_request(  # noqa: SLF001
            client,
            url,
            req_payload,
            headers,
            parse_body=lambda _data, elapsed: ChatCompletionResult(
                content="ok", elapsed_ms=elapsed
            ),
            timeout=timeout,
            fallback_payload_on_error=always_fallback,
        )

    res_429 = await rl_adapter._execute_chat(  # noqa: SLF001
        url="http://x/v1/chat/completions",
        payload={"model": "m"},
        headers={},
        timeout_seconds=5.0,
        conversation_id=None,
        request_fn=send_req,
    )
    assert res_429.content == "ok"
    assert fallback_calls == 0
    assert rl_adapter.rate_limit_status.retries == 1
    await rl_adapter.aclose()

    # 2. Persistent 400 invokes fallback_payload_on_error once, rewrites the payload
    #    without mutating caller's dict, and returns a graceful error on the second 400.
    seen_bodies: list[dict[str, object]] = []

    def always_400(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(400, text="bad request")

    fb_adapter = _adapter(always_400)
    fb_calls = 0

    def rewrite_once(req_payload: dict[str, object], _status: int, _body: str) -> dict[str, object]:
        nonlocal fb_calls
        fb_calls += 1
        return {**req_payload, "fallback": True}

    caller_payload: dict[str, object] = {"model": "m"}
    if stream:
        res_400 = await fb_adapter._execute_sse_stream(  # noqa: SLF001
            fb_adapter._get_client(),  # noqa: SLF001
            "http://x/v1/chat/completions",
            caller_payload,
            {},
            make_accumulator=_SimpleAcc,
            parse_fallback_body=lambda _data, _elapsed: None,
            fallback_payload_on_error=rewrite_once,
        )
    else:
        res_400 = await fb_adapter._execute_json_request(  # noqa: SLF001
            fb_adapter._get_client(),  # noqa: SLF001
            "http://x/v1/chat/completions",
            caller_payload,
            {},
            parse_body=lambda _data, elapsed: ChatCompletionResult(
                content="ok", elapsed_ms=elapsed
            ),
            fallback_payload_on_error=rewrite_once,
        )
    assert res_400.transport_error_status == 400
    assert fb_calls == 1
    assert caller_payload == {"model": "m"}
    assert seen_bodies == [{"model": "m"}, {"model": "m", "fallback": True}]
    await fb_adapter.aclose()


@pytest.mark.asyncio
async def test_systemone_decide_preserves_fresh_permit_across_concurrent_429(
    virtual_clock: _VirtualClock,
) -> None:
    from tool_eval_bench.adapters.systemone import SystemOneAdapter
    from tool_eval_bench.domain.decision import YesNoAnswer, YesNoQuestion

    question = {"ok": YesNoQuestion(instructions="Is it ok?")}

    # 1. Queued decide() parked inside acquire() across a concurrent 429 receives a
    #    fresh gen-2 permit so its completion relaxes min_interval from 1.0 to 0.5.
    relax_calls = 0

    def ok_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal relax_calls
        relax_calls += 1
        return httpx.Response(200, json={"answers": {"ok": {"noul": 0.9}}})

    relax_adapter = SystemOneAdapter()
    relax_adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))  # noqa: SLF001
    relax_adapter._rate_limits = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)  # noqa: SLF001
    await relax_adapter._rate_limits.on_rate_limited(1.0)  # noqa: SLF001
    assert relax_adapter._rate_limits.generation == 1  # noqa: SLF001
    assert relax_adapter._rate_limits.min_interval == pytest.approx(0.5)  # noqa: SLF001

    virtual_clock.requested.clear()
    virtual_clock.sleep_gate = asyncio.Event()
    relax_task = asyncio.create_task(
        relax_adapter.decide(
            model="m",
            state={"x": 1},
            questions=question,
            base_url="http://x/v1",
        )
    )
    while not virtual_clock.requested:
        await _REAL_SLEEP(0)
    assert relax_calls == 0
    await relax_adapter._rate_limits.on_rate_limited(2.0)  # noqa: SLF001
    assert relax_adapter._rate_limits.generation == 2  # noqa: SLF001
    assert relax_adapter._rate_limits.min_interval == pytest.approx(1.0)  # noqa: SLF001
    relax_adapter._rate_limits._successes = 7  # noqa: SLF001
    virtual_clock.sleep_gate.set()

    relax_res = await relax_task
    assert relax_res.answers == {"ok": YesNoAnswer(probability_yes=0.9)}
    assert relax_calls == 1
    assert relax_adapter._rate_limits.min_interval == pytest.approx(0.5)  # noqa: SLF001
    await relax_adapter.aclose()

    # 2. Queued decide() parked inside acquire() across a concurrent 429 receives a
    #    fresh gen-2 permit so a subsequent fresh 429 widens min_interval from 1.0 to 2.0.
    calls = 0

    def rate_limit_then_ok(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="slow down")
        return httpx.Response(200, json={"answers": {"ok": {"noul": 0.1}}})

    widen_adapter = SystemOneAdapter()
    widen_adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(rate_limit_then_ok))  # noqa: SLF001
    widen_adapter._rate_limits = RateLimitCoordinator(step_seconds=0.5, max_interval_seconds=4.0)  # noqa: SLF001
    await widen_adapter._rate_limits.on_rate_limited(1.0)  # noqa: SLF001

    virtual_clock.requested.clear()
    virtual_clock.sleep_gate = asyncio.Event()
    widen_task = asyncio.create_task(
        widen_adapter.decide(
            model="m",
            state={"x": 1},
            questions=question,
            base_url="http://x/v1",
        )
    )
    while not virtual_clock.requested:
        await _REAL_SLEEP(0)
    assert calls == 0
    await widen_adapter._rate_limits.on_rate_limited(2.0)  # noqa: SLF001
    assert widen_adapter._rate_limits.generation == 2  # noqa: SLF001
    assert widen_adapter._rate_limits.min_interval == pytest.approx(1.0)  # noqa: SLF001
    virtual_clock.sleep_gate.set()

    widen_res = await widen_task
    assert widen_res.answers == {"ok": YesNoAnswer(probability_yes=0.1)}
    assert calls == 2
    assert widen_adapter._rate_limits.min_interval == pytest.approx(2.0)  # noqa: SLF001
    await widen_adapter.aclose()


@pytest.mark.asyncio
async def test_async_client_lifecycle_state_machine() -> None:
    created: list[httpx.AsyncClient] = []

    def factory() -> httpx.AsyncClient:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=_OK))
        )
        created.append(client)
        return client

    # Closing an unopened lifecycle transitions to CLOSED and blocks subsequent use.
    closed_unused = AsyncClientLifecycle(factory)
    assert closed_unused.state is ClientLifecycleState.UNOPENED
    assert closed_unused.client is None
    await closed_unused.aclose()
    assert closed_unused.state is ClientLifecycleState.CLOSED
    with pytest.raises(RuntimeError, match="HTTP client is closed"):
        closed_unused.get_client()
    with pytest.raises(RuntimeError, match="HTTP client is closed"):
        await closed_unused.aenter()
    assert created == []

    # Open via aenter(), reject double aenter(), reconcile external close.
    strict = AsyncClientLifecycle(factory)
    c1 = await strict.aenter()
    assert strict.state is ClientLifecycleState.OPEN
    assert strict.get_client() is c1
    with pytest.raises(RuntimeError, match="HTTP client is already open"):
        await strict.aenter()
    await c1.aclose()
    assert strict.state is ClientLifecycleState.CLOSED
    assert strict.client is None
    with pytest.raises(RuntimeError, match="HTTP client is closed"):
        strict.get_client()

    # Failing __aenter__ resets state cleanly to CLOSED, without clobbering a replacement.
    class _BoomClient:
        is_closed = False

        async def __aenter__(self) -> _BoomClient:
            raise OSError("enter failed")

        async def aclose(self) -> None:
            self.is_closed = True

    failing = AsyncClientLifecycle(lambda: _BoomClient())  # type: ignore[arg-type, return-value]
    with pytest.raises(OSError, match="enter failed"):
        await failing.aenter()
    assert failing.state is ClientLifecycleState.CLOSED
    assert failing.client is None

    replacement = factory()

    class _ReplacedBoomClient:
        is_closed = False

        async def __aenter__(self) -> _ReplacedBoomClient:
            replaced_lifecycle.set_client(replacement)
            raise OSError("replaced enter failed")

        async def aclose(self) -> None:
            self.is_closed = True

    replaced_lifecycle = AsyncClientLifecycle(lambda: _ReplacedBoomClient())  # type: ignore[arg-type, return-value]
    with pytest.raises(OSError, match="replaced enter failed"):
        await replaced_lifecycle.aenter()
    assert replaced_lifecycle.client is replacement
    assert replaced_lifecycle.state is ClientLifecycleState.OPEN
    await replaced_lifecycle.aclose()

    # allow_reopen=True permits reuse after aclose() and set_client() keeps state synced.
    reusable = AsyncClientLifecycle(factory, allow_reopen=True)
    c2 = await reusable.aenter()
    await reusable.aclose()
    assert reusable.state is ClientLifecycleState.CLOSED
    c3 = reusable.get_client()
    assert c3 is not c2 and reusable.state is ClientLifecycleState.OPEN
    await c3.aclose()
    reusable.set_client(c3)
    assert reusable.state is ClientLifecycleState.CLOSED
    reusable.set_client(None)
    assert reusable.state is ClientLifecycleState.UNOPENED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_body",
    [
        b"data: [DONE]\n\n",
        b'data: {"partial\n\ndata: [DONE]\n\n',
    ],
)
async def test_sse_bare_done_stays_out_of_streaming_phase(raw_body: bytes) -> None:
    class _SpyAccumulator:
        def __init__(self) -> None:
            self.consume_calls = 0
            self.finalize_calls: list[tuple[float, bool]] = []

        def consume(self, chunk: dict[str, object], started: float) -> ChatCompletionResult | None:
            self.consume_calls += 1
            return None

        def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult:
            self.finalize_calls.append((elapsed_ms, saw_done))
            return ChatCompletionResult(content="", tool_calls=[], elapsed_ms=elapsed_ms)

    spy = _SpyAccumulator()
    adapter = _adapter(
        lambda _r: httpx.Response(
            200, content=raw_body, headers={"content-type": "text/event-stream"}
        )
    )
    result = await adapter._execute_sse_stream(  # noqa: SLF001
        adapter._get_client(),  # noqa: SLF001
        "http://x/v1/chat/completions",
        {"model": "m", "stream": True},
        {},
        make_accumulator=lambda: spy,
        parse_fallback_body=lambda _data, _elapsed: None,
    )
    assert result.content == ""
    assert result.malformed is False
    assert result.elapsed_ms >= 0.0
    assert spy.consume_calls == 0
    assert len(spy.finalize_calls) == 1
    assert spy.finalize_calls[0][1] is True
    await adapter.aclose()


@pytest.mark.asyncio
async def test_sse_non_terminal_error_line_continues_to_done() -> None:
    chunks: list[dict[str, object]] = []

    class _RecordingAccumulator:
        def consume(self, chunk: dict[str, object], started: float) -> ChatCompletionResult | None:
            chunks.append(chunk)
            return None

        def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult:
            return ChatCompletionResult(
                content="ok" if saw_done else "", tool_calls=[], elapsed_ms=elapsed_ms
            )

    adapter = _adapter(
        lambda _r: httpx.Response(
            200,
            content=b'error: {"message": "warn"}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )
    result = await adapter._execute_sse_stream(  # noqa: SLF001
        adapter._get_client(),  # noqa: SLF001
        "http://x/v1/chat/completions",
        {"model": "m", "stream": True},
        {},
        make_accumulator=_RecordingAccumulator,
        parse_fallback_body=lambda _data, _elapsed: None,
        handle_error_line=True,
    )
    assert result.content == "ok"
    assert chunks == [{"error": {"message": "warn"}}]
    await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_execute_request_multi_step_fallback_and_noop_stop(no_sleep, stream: bool) -> None:
    class _SimpleAcc:
        def consume(
            self, _chunk: dict[str, object], _started: float
        ) -> ChatCompletionResult | None:
            return None

        def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult:
            return ChatCompletionResult(content="ok" if saw_done else "", elapsed_ms=elapsed_ms)

    async def _dispatch(
        adapter: RetryingHTTPAdapter,
        payload: dict[str, object],
        fallback: object,
        *,
        max_fallback_steps: int,
    ) -> ChatCompletionResult:
        if stream:
            return await adapter._execute_sse_stream(  # noqa: SLF001
                adapter._get_client(),  # noqa: SLF001
                "http://x/v1/chat/completions",
                payload,
                {},
                make_accumulator=_SimpleAcc,
                parse_fallback_body=lambda _data, _elapsed: None,
                fallback_payload_on_error=fallback,  # type: ignore[arg-type]
                max_fallback_steps=max_fallback_steps,
            )
        return await adapter._execute_json_request(  # noqa: SLF001
            adapter._get_client(),  # noqa: SLF001
            "http://x/v1/chat/completions",
            payload,
            {},
            parse_body=lambda _data, elapsed: ChatCompletionResult(
                content="ok", elapsed_ms=elapsed
            ),
            fallback_payload_on_error=fallback,  # type: ignore[arg-type]
            max_fallback_steps=max_fallback_steps,
        )

    # 1. Two sequential rewrites succeed on attempt 3 when max_fallback_steps=2.
    seen: list[dict[str, object]] = []

    def two_step_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "step1" in body:
            return httpx.Response(400, text="drop step1")
        if "step2" in body:
            return httpx.Response(400, text="drop step2")
        if stream:
            return httpx.Response(
                200,
                content=b'data: {"ok": true}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_OK)

    def drop_step(
        req_payload: dict[str, object], _status: int, body: str
    ) -> dict[str, object] | None:
        if "step1" in body and "step1" in req_payload:
            return {k: v for k, v in req_payload.items() if k != "step1"}
        if "step2" in body and "step2" in req_payload:
            return {k: v for k, v in req_payload.items() if k != "step2"}
        return None

    ad_ok = _adapter(two_step_handler)
    res_ok = await _dispatch(
        ad_ok,
        {"model": "m", "step1": 1, "step2": 2},
        drop_step,
        max_fallback_steps=2,
    )
    assert res_ok.content == "ok"
    assert len(seen) == 3
    await ad_ok.aclose()

    # 2. Stops at max_fallback_steps=2 cap even when callback keeps mutating.
    cap_calls = 0

    def always_400(_request: httpx.Request) -> httpx.Response:
        nonlocal cap_calls
        cap_calls += 1
        return httpx.Response(400, text="still bad")

    ad_cap = _adapter(always_400)
    res_cap = await _dispatch(
        ad_cap,
        {"model": "m", "n": 0},
        lambda p, _s, _b: {**p, "n": int(p["n"]) + 1},
        max_fallback_steps=2,
    )
    assert res_cap.transport_error_status == 400
    assert cap_calls == 3
    await ad_cap.aclose()

    # 3. Stops immediately without retrying when callback returns an unchanged payload.
    noop_calls = 0

    def noop_400(_request: httpx.Request) -> httpx.Response:
        nonlocal noop_calls
        noop_calls += 1
        return httpx.Response(400, text="unchanged")

    ad_noop = _adapter(noop_400)
    res_noop = await _dispatch(
        ad_noop,
        {"model": "m"},
        lambda p, _s, _b: dict(p),
        max_fallback_steps=2,
    )
    assert res_noop.transport_error_status == 400
    assert noop_calls == 1
    await ad_noop.aclose()
