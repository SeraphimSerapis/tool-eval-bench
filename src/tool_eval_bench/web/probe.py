"""Endpoint discovery and model probing for the web UI launcher."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from tool_eval_bench.adapters.wire_format import resolve_wire_format
from tool_eval_bench.application.reviewer import mask_credentials_in_adapter_logs, reviewer_origin
from tool_eval_bench.application.run_context import identify_backend
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.runner.review import (
    credential_values,
    path_credential_values,
    scrub,
    url_credential_values,
)
from tool_eval_bench.utils.headers import bearer_auth_headers
from tool_eval_bench.utils.model_discovery import fetch_models_json, parse_model_listing
from tool_eval_bench.utils.server_discovery import discover_local_server as _discover_async
from tool_eval_bench.utils.urls import ALLOWED_URL_SCHEMES, validate_http_url


@dataclass(frozen=True)
class TargetProbeConfig:
    """Configuration for probing a benchmark target endpoint."""

    base_url: str | None = None
    api_key: str | None = None
    wire_format: str = "auto"
    redact: bool = False


@dataclass(frozen=True)
class ReviewerProbeConfig:
    """Configuration for probing a reviewer endpoint (explicit URL, always redacted)."""

    base_url: str
    api_key: str | None = None
    wire_format: str = "auto"


ProbeConfig = TargetProbeConfig | ReviewerProbeConfig


def sanitize_default_base_url(raw_url: str | None, *, redact: bool = False) -> str:
    """Strip userinfo, query secrets, and fragments from a default/env base URL.

    When *redact* is True, returns ``""`` so the UI does not prefill a masked URL.
    """
    raw = (raw_url or "").strip()
    if not raw or redact:
        return ""
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES or not host:
        return ""
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path, "", ""))


def restore_env_base_url(submitted: str) -> str:
    """Swap the sanitized ``TOOL_EVAL_BASE_URL`` prefill back to the raw env URL.

    ``/api/schema`` prefills the launcher with ``sanitize_default_base_url()``,
    which drops userinfo and query credentials. A submitted URL equal to that
    prefill points at the same endpoint, so requests go to the raw env URL with
    its credentials intact; any other URL is returned unchanged.
    """
    env_url = (os.getenv("TOOL_EVAL_BASE_URL") or "").strip()
    if env_url and submitted and submitted == sanitize_default_base_url(env_url):
        return env_url
    return submitted


async def probe_endpoint_models(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    wire_format: str = "auto",
    redact: bool = False,
    reviewer: bool = False,
) -> dict[str, Any]:
    """Probe an endpoint for its models; ``reviewer`` probes a reviewer endpoint.

    A reviewer probe needs an explicit URL, never sends ``TOOL_EVAL_API_KEY``,
    masks the URL's and key's credentials in HTTPX and adapter logs while it
    runs, and answers with the redacted origin and a scrubbed error only.
    """
    if not reviewer:
        return await _probe_with_config(
            TargetProbeConfig(
                base_url=base_url,
                api_key=api_key,
                wire_format=wire_format,
                redact=redact,
            )
        )
    url = (base_url or "").strip()
    if not url:
        return {"reachable": False, "error": "Enter the reviewer's Base URL.", "models": []}
    return await _probe_with_config(
        ReviewerProbeConfig(base_url=url, api_key=api_key, wire_format=wire_format)
    )


async def _probe_with_config(config: ProbeConfig) -> dict[str, Any]:
    """Execute a target or reviewer probe described by a typed config variant."""
    if isinstance(config, TargetProbeConfig):
        return await _fetch_probe_result(config)

    url = config.base_url.strip()
    if not url:
        return {"reachable": False, "error": "Enter the reviewer's Base URL.", "models": []}
    try:
        validate_http_url(url, what="reviewer base_url")
    except ValueError:
        return {
            "reachable": False,
            "error": "The reviewer Base URL is not a valid http(s) URL.",
            "models": [],
        }
    undo = mask_credentials_in_adapter_logs(
        ReviewerSettings(model="(probe)", base_url=url, api_key=config.api_key),
        api_key=None,
        headers=None,
    )
    try:
        result = await _fetch_probe_result(
            ReviewerProbeConfig(
                base_url=url, api_key=config.api_key, wire_format=config.wire_format
            )
        )
    finally:
        undo()
    secrets = [
        *credential_values(config.api_key, None),
        *url_credential_values(url),
        *path_credential_values(url),
    ]
    result["base_url"] = reviewer_origin(url)
    result.pop("resolved_base_url", None)
    if isinstance(result.get("error"), str):
        result["error"] = scrub(result["error"], sorted(set(secrets), key=len, reverse=True))
    return result


async def _fetch_probe_result(config: ProbeConfig) -> dict[str, Any]:
    """Discover a local server or probe an explicit base_url for available models.

    With ``redact`` set the response never echoes the endpoint unmasked, so the
    browser cannot fill in a discovered URL; the user types it instead.
    ``ReviewerProbeConfig`` always probes an explicit URL, redacts responses,
    and never forwards ``TOOL_EVAL_API_KEY``.
    """
    if isinstance(config, ReviewerProbeConfig):
        is_reviewer = True
        redact = True
    else:
        is_reviewer = False
        redact = config.redact
    resolved_url = (config.base_url or "").strip()
    from_env = False
    if resolved_url and not is_reviewer:
        restored = restore_env_base_url(resolved_url)
        from_env = restored != resolved_url
        resolved_url = restored
    if not resolved_url:
        env_url = (os.getenv("TOOL_EVAL_BASE_URL") or "").strip()
        if env_url:
            resolved_url = env_url
            from_env = True
        else:
            discovered = await _discover_async()
            if discovered is None:
                return {
                    "reachable": False,
                    "error": "No inference server found on localhost. Enter a Base URL.",
                    "models": [],
                }
            resolved_url = discovered[0]

    shown_url = (
        redact_url(resolved_url)
        if redact
        else (sanitize_default_base_url(resolved_url) if from_env else resolved_url)
    )
    effective_key = (
        config.api_key or (None if is_reviewer else os.getenv("TOOL_EVAL_API_KEY")) or None
    )
    try:
        validate_http_url(resolved_url, what="base_url")
        resolved_format = resolve_wire_format(config.wire_format, resolved_url)
    except ValueError as exc:
        return {"reachable": False, "error": redact_urls(str(exc)), "models": []}

    from tool_eval_bench.utils import model_discovery as _model_discovery
    from tool_eval_bench.utils.engine_probe import ProbeOutcomeCache

    probe_cache: ProbeOutcomeCache | None = None
    try:
        # Preserve the full response (including Server headers) for backend
        # detection while keeping monkeypatches of fetch_models_json working.
        if fetch_models_json is _model_discovery.fetch_models_json:
            fetched = await _model_discovery.fetch_models_response(
                resolved_url,
                effective_key,
                wire_format=resolved_format,
                timeout=6.0,
            )
            fetched.response.raise_for_status()
            body = fetched.response.json()
            if resolved_format == "openai" and fetched.response.status_code == 200:
                probe_cache = ProbeOutcomeCache()
                probe_cache.seed_response(
                    fetched.endpoint,
                    fetched.response,
                    headers=bearer_auth_headers(effective_key),
                )
        else:
            body = await fetch_models_json(
                resolved_url,
                effective_key,
                wire_format=resolved_format,
                timeout=6.0,
            )
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "base_url": shown_url,
            # httpx quotes the full request URL, query credentials included.
            "error": redact_urls(str(exc)),
            "models": [],
        }

    # Label entries with the id, not the server's ``root`` name.
    # LoRA-style servers report the same root for the base model and
    # every adapter, which collapsed the picker into duplicate,
    # indistinguishable entries that could not be selected apart.
    models = [
        {"id": entry.id, "display_name": entry.display_name}
        for entry in parse_model_listing(body, prefer_root_display_name=False)
    ]

    detection = await identify_backend(
        None,
        base_url=resolved_url,
        api_key=effective_key,
        wire_format=resolved_format,
        probe=True,
        fallback="unknown",
        probe_cache=probe_cache,
    )
    result: dict[str, Any] = {
        "reachable": True,
        "base_url": shown_url,
        "backend": detection.backend,
        "server_name": detection.server_name,
        "wire_format": resolved_format,
        "models": models,
    }
    if not redact:
        result["resolved_base_url"] = shown_url
    return result
