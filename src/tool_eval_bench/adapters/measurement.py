"""HTTP adapters for the low-level measurement port.

Throughput, speculative decoding, and context pressure need exact arrival
timing, so they talk to a server through ``domain.measurement`` rather than
through ``BackendAdapter``: the measurement port hands back the raw response
and the unparsed SSE lines, which is what makes inter-token gaps measurable.

Two classes, one implementation.  ``_ConfiguredMeasurementClient`` holds the
request building and takes any client that satisfies the HTTP shape, so a test
can inject a transport double.  ``HTTPMeasurementClient`` adds ownership of a
real ``httpx.AsyncClient`` and its lifetime.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Protocol, cast

import httpx

from tool_eval_bench.adapters.http_retry import AsyncClientLifecycle
from tool_eval_bench.adapters.tokenize import TokenizeSchemaProber
from tool_eval_bench.domain.measurement import MeasurementResponse
from tool_eval_bench.utils.headers import bearer_auth_headers
from tool_eval_bench.utils.urls import (
    chat_completions_url,
    metrics_request_target,
    models_url,
    redact_urls,
    root_endpoint_url,
)


class _HTTPClient(Protocol):
    """The slice of ``httpx.AsyncClient`` this module actually uses.

    Narrow on purpose: a test double has three methods to implement, not the
    whole client surface.
    """

    async def get(self, url: str, **kwargs: Any) -> httpx.Response: ...

    async def post(self, url: str, **kwargs: Any) -> httpx.Response: ...

    def stream(
        self, method: str, url: str, **kwargs: Any
    ) -> AbstractAsyncContextManager[httpx.Response]: ...


class _ConfiguredMeasurementClient:
    """Request building for the measurement port, over any HTTP client.

    Knows the endpoint conventions (where ``/tokenize`` lives relative to a
    ``/v1`` base, which header carries the key, where metrics are scraped from)
    so callers state what they want measured rather than how to address it.
    """

    def __init__(
        self,
        client: _HTTPClient | None = None,
        *,
        base_url: str,
        api_key: str | None,
        completion_url: str | None = None,
        completion_headers: Mapping[str, str] | None = None,
    ) -> None:
        """Configure request building against *client*.

        *completion_url* and *completion_headers* override the defaults derived
        from *base_url*, which is how a non-OpenAI wire format reuses this
        client without a second implementation.
        """
        self._configured_client = client
        self._base_url = base_url
        self._api_key = api_key
        self._completion_url = completion_url or chat_completions_url(base_url)
        self._completion_headers = (
            dict(self._json_headers(api_key))
            if completion_headers is None
            else dict(completion_headers)
        )
        self._tokenize_prober = TokenizeSchemaProber()

    @staticmethod
    def _json_headers(api_key: str | None) -> dict[str, str]:
        """Return JSON headers, adding bearer auth only when a key is present."""
        return {"Content-Type": "application/json", **bearer_auth_headers(api_key)}

    def _get_http_client(self) -> _HTTPClient:
        """Return the client used to issue measurement requests."""
        if self._configured_client is None:
            raise RuntimeError("HTTP client is not configured")
        return self._configured_client

    async def tokenize(self, *, model: str, text: str) -> MeasurementResponse:
        """Count tokens server-side, for prompt sizing that matches the model.

        ``/tokenize`` sits at the server root rather than under ``/v1``, so a
        base URL ending in ``/v1`` has it stripped.
        """
        url = root_endpoint_url(self._base_url, "/tokenize")
        headers = self._json_headers(self._api_key)
        client = self._get_http_client()

        async def _post(payload: dict[str, Any]) -> httpx.Response:
            return await client.post(url, json=payload, headers=headers)

        return _StatusErrorRedactingResponse(
            await self._tokenize_prober.probe(_post, model=model, text=text)
        )

    async def models(self) -> MeasurementResponse:
        """List the endpoint's models, used for readiness and model detection."""
        return _StatusErrorRedactingResponse(
            await self._get_http_client().get(
                models_url(self._base_url), headers=self._json_headers(self._api_key)
            )
        )

    async def health(self) -> MeasurementResponse:
        """Read root-level health with the same authentication as model discovery."""
        return _StatusErrorRedactingResponse(
            await self._get_http_client().get(
                root_endpoint_url(self._base_url, "/health"),
                headers=self._json_headers(self._api_key),
            )
        )

    async def metrics(self, *, metrics_url: str | None = None) -> MeasurementResponse:
        """Scrape Prometheus metrics, for KV capacity and acceptance rates.

        Kept to a short timeout: metrics are supporting detail, and a server
        that does not export them should not delay the run.
        """
        url, headers = metrics_request_target(self._base_url, metrics_url, self._api_key)
        return _StatusErrorRedactingResponse(
            await self._get_http_client().get(url, headers=headers, timeout=5.0)
        )

    async def completion(self, payload: dict[str, Any]) -> MeasurementResponse:
        """Send one non-streaming completion and return the raw response."""
        return _StatusErrorRedactingResponse(
            await self._get_http_client().post(
                self._completion_url,
                json=payload,
                headers=self._completion_headers,
            )
        )

    def stream_completion(
        self, payload: dict[str, Any]
    ) -> AbstractAsyncContextManager[MeasurementResponse]:
        """Open a streaming completion, exposing the SSE lines as they arrive.

        Returns the context manager rather than awaiting it, so the caller
        controls when the stream opens and can timestamp each line itself.
        """
        return _redacting_status_errors(
            self._get_http_client().stream(
                "POST", self._completion_url, json=payload, headers=self._completion_headers
            )
        )


def _redact_status_error(exc: httpx.HTTPStatusError) -> None:
    # httpx quotes the full request URL, credentials included, in the message,
    # and runners keep str(exc) as an error that lands in reports and scores.
    exc.args = (redact_urls(str(exc)),)


class _StatusErrorRedactingResponse:
    """A response whose ``raise_for_status`` never quotes the request URL.

    Runners call ``raise_for_status()`` on a non-streaming completion after
    this client has returned it, outside any context it controls, so the
    redaction rides on the response itself.  Everything else is the httpx
    response unchanged.
    """

    def __init__(self, response: httpx.Response) -> None:
        self._response = response

    @property
    def status_code(self) -> int:
        return self._response.status_code

    @property
    def text(self) -> str:
        return self._response.text

    @property
    def headers(self) -> Mapping[str, str]:
        return self._response.headers

    def json(self) -> dict[str, Any]:
        return cast(dict[str, Any], self._response.json())

    def raise_for_status(self) -> httpx.Response:
        try:
            return self._response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            _redact_status_error(exc)
            raise

    async def aread(self) -> bytes:
        return await self._response.aread()

    def aiter_lines(self) -> AsyncIterator[str]:
        return self._response.aiter_lines()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)


@asynccontextmanager
async def _redacting_status_errors(
    stream: AbstractAsyncContextManager[httpx.Response],
) -> AsyncIterator[MeasurementResponse]:
    """Redact the request URL from a status error the caller raises inside the stream."""
    try:
        async with stream as response:
            yield _StatusErrorRedactingResponse(response)
    except httpx.HTTPStatusError as exc:
        _redact_status_error(exc)
        raise


class HTTPMeasurementClient(_ConfiguredMeasurementClient):
    """The production measurement client, owning its HTTP connection pool.

    Used as an async context manager so the pool is closed deterministically.
    Runners take it as a ``client_factory`` argument, which is the seam a test
    replaces with a double.
    """

    #: Marks the class as satisfying the measurement port, for runners that
    #: accept either a factory or a pre-built client.
    _measurement_port = True

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float,
        max_connections: int | None = None,
        max_keepalive_connections: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        completion_url: str | None = None,
        completion_headers: Mapping[str, str] | None = None,
    ) -> None:
        """Configure a client whose connection pool is created lazily on entry.

        Connection limits apply only when both are given; a partial pair would
        silently mix one explicit bound with httpx's default for the other.
        """
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            completion_url=completion_url,
            completion_headers=completion_headers,
        )
        self._timeout = timeout
        self._max_connections = max_connections
        self._max_keepalive_connections = max_keepalive_connections
        self._transport = transport
        # Existing callers and tests re-enter `async with client` across phases
        # and make standalone calls after exit, so allow reopening after close.
        self._lifecycle = AsyncClientLifecycle(self._build_client, allow_reopen=True)

    @property
    def _client(self) -> httpx.AsyncClient | None:
        return self._lifecycle.client

    @_client.setter
    def _client(self, client: httpx.AsyncClient | None) -> None:
        self._lifecycle.set_client(client)

    def _build_client(self) -> httpx.AsyncClient:
        if self._max_connections is not None and self._max_keepalive_connections is not None:
            limits = httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=self._max_keepalive_connections,
            )
            return httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout), limits=limits, transport=self._transport
            )
        return httpx.AsyncClient(timeout=httpx.Timeout(self._timeout), transport=self._transport)

    def _get_http_client(self) -> _HTTPClient:
        return cast(_HTTPClient, self._lifecycle.get_client())

    async def __aenter__(self) -> HTTPMeasurementClient:
        """Open the underlying connection pool."""
        await self._lifecycle.aenter()
        return self

    async def aclose(self) -> None:
        """Close the owned connection pool if one has been created."""
        await self._lifecycle.aclose()

    async def __aexit__(self, *args: object) -> None:
        """Close the pool, whether or not the measurement run succeeded."""
        await self.aclose()
