"""Shared dual-schema ``/tokenize`` probing for vLLM and llama.cpp servers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import httpx

_SCHEMA_MISMATCH_STATUS_CODES = frozenset({400, 422})

LLAMACPP_SCHEMA = 0
VLLM_SCHEMA = 1


def tokenize_payloads(*, model: str, text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the llama.cpp and vLLM ``/tokenize`` request bodies."""
    return (
        {"content": text, "add_special": True},
        {"model": model, "prompt": text},
    )


class TokenizeSchemaProber:
    """Probe ``/tokenize`` with vLLM and llama.cpp schemas, caching the winner per client."""

    def __init__(self) -> None:
        self._cached_schema: int | None = None

    async def probe(
        self,
        post: Callable[[dict[str, Any]], Awaitable[httpx.Response]],
        *,
        model: str,
        text: str,
        prefer_llamacpp: bool = False,
        accept_response: Callable[[httpx.Response], bool] | None = None,
    ) -> httpx.Response:
        """POST ``/tokenize`` with 400/422 dual-schema fallback and per-client caching.

        Retries the alternate schema at most once on HTTP 400 or 422, skips retries
        on HTTP 404/405/501 (or any other status), caches the winning schema on HTTP
        200 (when *accept_response* accepts it), and clears a stale cache if both
        schemas return HTTP 400 or 422.
        """
        payloads = tokenize_payloads(model=model, text=text)
        primary = (
            self._cached_schema
            if self._cached_schema is not None
            else (LLAMACPP_SCHEMA if prefer_llamacpp else VLLM_SCHEMA)
        )
        schema_idx = primary
        response = await post(payloads[schema_idx])
        if response.status_code in _SCHEMA_MISMATCH_STATUS_CODES:
            schema_idx = 1 - primary
            response = await post(payloads[schema_idx])

        if response.status_code == 200:
            if accept_response is None or accept_response(response):
                self._cached_schema = schema_idx
        elif (
            response.status_code in _SCHEMA_MISMATCH_STATUS_CODES
            and self._cached_schema is not None
        ):
            self._cached_schema = None
        return response
