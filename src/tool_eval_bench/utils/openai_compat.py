"""Small compatibility helpers for OpenAI-style request payloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_OUTPUT_TOKEN_CEILING_KEYS: frozenset[str] = frozenset(
    {"max_tokens", "max_completion_tokens", "maxOutputTokens"}
)


def strip_output_token_ceilings(extra_params: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a copy of *extra_params* without output-token ceilings.

    Keeps compact preflight, warm-up, and template probes bounded even when
    ``--max-tokens`` or ``--backend-kwargs`` sets a large per-turn ceiling.
    """
    if not extra_params:
        return None
    cleaned: dict[str, Any] = {}
    for key, value in extra_params.items():
        if key in _OUTPUT_TOKEN_CEILING_KEYS:
            continue
        if key == "generationConfig" and isinstance(value, Mapping):
            nested = {k: v for k, v in value.items() if k not in _OUTPUT_TOKEN_CEILING_KEYS}
            if nested:
                cleaned[key] = nested
            continue
        cleaned[key] = value
    return cleaned or None


def output_token_limit_reached(status_code: int, response_text: str) -> bool:
    """Return whether a valid request exhausted its output-token allowance.

    Some hosted reasoning endpoints report this as HTTP 400 instead of a
    successful response with ``finish_reason=length``. Reaching generation is
    sufficient evidence for availability checks and model warm-up.
    """
    if status_code not in (400, 422):
        return False
    text = response_text.lower()
    mentions_output_budget = any(
        marker in text for marker in ("max_tokens", "max_completion_tokens", "model output limit")
    )
    reports_exhaustion = any(
        marker in text
        for marker in ("limit was reached", "limit reached", "try again with higher max_")
    )
    return mentions_output_budget and reports_exhaustion


def max_tokens_retry_payload(
    payload: dict[str, Any], status_code: int, response_text: str
) -> dict[str, Any] | None:
    """Swap output-token keys when an endpoint explicitly requests the newer one."""
    text = response_text.lower()
    if (
        status_code not in (400, 422)
        or "max_tokens" not in payload
        or "max_tokens" not in text
        or "max_completion_tokens" not in text
        or not any(
            word in text for word in ("unsupported", "not supported", "unknown", "unrecognized")
        )
    ):
        return None
    retry = dict(payload)
    retry["max_completion_tokens"] = retry.pop("max_tokens")
    return retry


def completion_stream_error(chunk: dict[str, Any]) -> tuple[int, str] | None:
    """Translate an SSE error into failure facts, never a generated answer."""
    error = chunk.get("error")
    if error is None:
        return None
    if isinstance(error, dict):
        code = error.get("code")
        if isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599:
            status = code
        else:
            status = 400 if error.get("type") == "invalid_request_error" else 500
        message = str(error.get("message") or error)
    else:
        status, message = 500, str(error)
    return status, message[:200]


_SAMPLING_KEYS = ("temperature", "top_p", "top_k")
_SAMPLING_REJECTION_INDICATORS = (
    "unsupported",
    "not supported",
    "disallowed",
    "not allowed",
    "unknown",
    "unrecognized",
    "deprecated",
    "cannot be set",
    "conflict",
    "must be default",
    "only the default",
)


def sampling_retry_payload(
    payload: dict[str, Any], status_code: int, response_text: str
) -> dict[str, Any] | None:
    """Drop sampling knobs when an endpoint rejects them as unsupported or disallowed.

    Current Claude models return HTTP 400 for ``temperature``, ``top_p``, and
    ``top_k`` rather than ignoring them.  The benchmark's ``temperature=0``
    never guaranteed determinism there anyway, so the request is worth more
    without the field than the field is worth.
    """
    if status_code not in (400, 422):
        return None
    text = response_text.lower()
    present = [key for key in _SAMPLING_KEYS if key in payload]
    if (
        not present
        or not any(key in text for key in present)
        or not any(marker in text for marker in _SAMPLING_REJECTION_INDICATORS)
    ):
        return None
    return {k: v for k, v in payload.items() if k not in _SAMPLING_KEYS}
