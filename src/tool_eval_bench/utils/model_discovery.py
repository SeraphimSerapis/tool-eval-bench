"""Shared model-listing discovery, /models fallback, and response parsing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from tool_eval_bench.utils.headers import USER_AGENT, merge_headers, wire_format_headers
from tool_eval_bench.utils.urls import (
    anthropic_models_url,
    gemini_models_url,
    root_endpoint_url,
)
from tool_eval_bench.utils.urls import models_url as openai_models_url


@dataclass(frozen=True, slots=True)
class DiscoveredModel:
    """One normalized entry from an OpenAI or native Gemini model listing."""

    id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class ModelsFetchResult:
    """HTTP response returned when probing an endpoint's model listing."""

    response: httpx.Response
    used_fallback: bool
    endpoint: str


def models_request(
    base_url: str,
    api_key: str | None,
    wire_format: str = "openai",
    extra_headers: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Return the model-listing URL and headers for a wire format.

    *extra_headers* are the user's and are applied last.
    """
    headers = wire_format_headers(wire_format, api_key)
    if wire_format == "gemini":
        url = gemini_models_url(base_url)
    elif wire_format == "anthropic":
        url = anthropic_models_url(base_url)
    else:
        url = openai_models_url(base_url)
    return url, merge_headers({"User-Agent": USER_AGENT}, headers, extra_headers)


async def fetch_models_response(
    base_url: str,
    api_key: str | None = None,
    *,
    wire_format: str = "openai",
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 10.0,
    fallback_on_404: bool = True,
    client: httpx.AsyncClient | None = None,
) -> ModelsFetchResult:
    """Query the model-listing endpoint, falling back to ``/models`` on 404 for OpenAI."""
    endpoint, request_headers = models_request(base_url, api_key, wire_format, extra_headers)

    async def _do_get(active_client: httpx.AsyncClient) -> ModelsFetchResult:
        resp = await active_client.get(endpoint, headers=request_headers)
        used_fallback = False
        used_url = endpoint
        if (
            fallback_on_404
            and resp.status_code == 404
            and wire_format not in ("gemini", "anthropic")
        ):
            fallback_url = root_endpoint_url(base_url, "/models")
            resp = await active_client.get(fallback_url, headers=request_headers)
            used_fallback = True
            used_url = fallback_url
        return ModelsFetchResult(response=resp, used_fallback=used_fallback, endpoint=used_url)

    if client is not None:
        return await _do_get(client)
    async with httpx.AsyncClient(timeout=timeout) as owned_client:
        return await _do_get(owned_client)


async def fetch_models_json(
    base_url: str,
    api_key: str | None = None,
    *,
    wire_format: str = "openai",
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 6.0,
    fallback_on_404: bool = True,
    client: httpx.AsyncClient | None = None,
) -> Any:
    """Fetch the endpoint's model listing, raise on HTTP errors, and decode JSON."""
    result = await fetch_models_response(
        base_url,
        api_key,
        wire_format=wire_format,
        extra_headers=extra_headers,
        timeout=timeout,
        fallback_on_404=fallback_on_404,
        client=client,
    )
    result.response.raise_for_status()
    return result.response.json()


def is_model_listing_payload(data: Any) -> bool:
    """Return whether *data* is a JSON object with a list of model dicts under ``data`` or ``models``."""
    return isinstance(data, dict) and any(
        isinstance(data.get(key), list) and all(isinstance(item, dict) for item in data[key])
        for key in ("data", "models")
    )


def extract_model_entries(data: Any) -> list[dict[str, Any]] | None:
    """Return raw model objects from an OpenAI (``data``) or Gemini (``models``) body.

    Returns ``None`` when the response is not a JSON object or its model list is
    not a list of JSON objects.
    """
    if not isinstance(data, dict):
        return None
    listed = data.get("data") or data.get("models") or []
    if not isinstance(listed, list) or not all(isinstance(item, dict) for item in listed):
        return None
    return listed


def _non_empty_str(value: Any) -> str | None:
    """Return *value* stripped when it is a non-empty string, else None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def parse_model_listing(
    data: Any, *, prefer_root_display_name: bool = True
) -> list[DiscoveredModel]:
    """Parse OpenAI or Gemini model listing JSON into :class:`DiscoveredModel` items."""
    if not isinstance(data, Mapping):
        return []
    listed = data.get("data") or data.get("models")
    if not isinstance(listed, list):
        return []

    models: list[DiscoveredModel] = []
    for entry in listed:
        if not isinstance(entry, Mapping):
            continue
        raw_id = _non_empty_str(entry.get("id"))
        if raw_id is not None:
            api_id = raw_id
        else:
            raw_name = _non_empty_str(entry.get("name"))
            if raw_name is None:
                continue
            api_id = raw_name.removeprefix("models/").strip()
            if not api_id:
                continue
        if prefer_root_display_name:
            root = (
                _non_empty_str(entry.get("root"))
                or _non_empty_str(entry.get("displayName"))
                or _non_empty_str(entry.get("display_name"))
            )
            display = root if root is not None and root != api_id else api_id
        else:
            display = api_id
        models.append(DiscoveredModel(id=api_id, display_name=display))
    return models


def listed_model_ids(data: Any) -> list[str]:
    """Return discovered model IDs from an OpenAI or Gemini model-listing object."""
    return [model.id for model in parse_model_listing(data)]


CONTEXT_WINDOW_KEYS: tuple[str, ...] = ("max_model_len", "context_window", "max_tokens")


def _positive_int(value: Any) -> int | None:
    """Return *value* when it is a strict positive int (rejecting bools and strings)."""
    return value if type(value) is int and value > 0 else None


def model_listing_data(payload: Any) -> list[Any]:
    """Return the raw ``data`` list from an OpenAI-style model listing payload."""
    data = payload.get("data") if isinstance(payload, Mapping) else None
    return data if isinstance(data, list) else []


def select_model_entry(data: list[Any], model: str | None) -> dict[str, Any] | None:
    """Return the ``/v1/models`` entry matching *model*, or the sole entry when unambiguous."""
    entries = [entry for entry in data if isinstance(entry, dict)]
    if model is not None:
        match = next((entry for entry in entries if entry.get("id") == model), None)
        if match is not None:
            return match
    if len(data) == 1 and entries:
        return entries[0]
    return None


def extract_context_window(
    entry: Mapping[str, Any], *, keys: tuple[str, ...] = CONTEXT_WINDOW_KEYS
) -> tuple[int, str] | None:
    """Return ``(tokens, key_name)`` for the first positive int context field in *entry*."""
    for field_name in keys:
        window = _positive_int(entry.get(field_name))
        if window is not None:
            return window, field_name
    return None


def extract_tensorfold_context_length(payload: Any) -> int | None:
    """Return a positive ``context_length`` from a TensorFold ``/health`` payload."""
    if not isinstance(payload, Mapping):
        return None
    return _positive_int(payload.get("context_length"))
