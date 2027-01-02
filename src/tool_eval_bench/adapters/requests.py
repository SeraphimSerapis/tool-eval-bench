"""Minimal single-shot requests used by pre-flight checks and warm-up.

These run before the benchmark's adapter exists (and before any retry policy
applies), but they still have to speak whichever wire format the endpoint uses.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tool_eval_bench.adapters.anthropic import _apply_extra_params
from tool_eval_bench.adapters.gemini import _generation_config
from tool_eval_bench.adapters.wire_format import anthropic_messages_url, gemini_generate_url
from tool_eval_bench.domain.effort import normalize_openai_effort_payload
from tool_eval_bench.utils.headers import USER_AGENT, merge_headers, wire_format_headers
from tool_eval_bench.utils.urls import chat_completions_url

_WARMUP_SYSTEM = "You are a helpful assistant."
_WARMUP_USER = "Say hello."


def minimal_request(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    wire_format: str = "openai",
    temperature: float = 0.0,
    max_tokens: int = 1,
    extra_params: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    preserve_thinking: bool = False,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    """Build (url, payload, headers) for a trivial completion request.

    *headers* are the user's extra headers; they are applied last so they can
    override anything the wire format sets. Set *preserve_thinking* to keep
    disabled-thinking / effort knobs intact on Anthropic (used by per-cell
    matrix preflight and wire-payload resolution).
    """
    url, payload, format_headers = _minimal_request(
        base_url,
        model,
        api_key,
        wire_format=wire_format,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_params=extra_params,
        preserve_thinking=preserve_thinking,
    )
    return url, payload, merge_headers({"User-Agent": USER_AGENT}, format_headers, headers)


def _minimal_request(
    base_url: str,
    model: str,
    api_key: str | None,
    *,
    wire_format: str,
    temperature: float,
    max_tokens: int,
    extra_params: dict[str, Any] | None,
    preserve_thinking: bool = False,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    headers = wire_format_headers(wire_format, api_key, content_type="application/json")

    if wire_format == "gemini":
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": _WARMUP_SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": _WARMUP_USER}]}],
            "generationConfig": _generation_config(
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=None,
                extra_params=extra_params,
                model=model,
            ),
        }
        return gemini_generate_url(base_url, model), payload, headers

    if wire_format == "anthropic":
        payload = {
            "model": model,
            "system": _WARMUP_SYSTEM,
            "messages": [{"role": "user", "content": _WARMUP_USER}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if preserve_thinking:
            probe_params = dict(extra_params or {})
        else:
            # Generic availability and warm-up probes must not fail on thinking
            # knobs they do not need: disabled thinking is rejected by some
            # models, and extended thinking budgets require max_tokens > budget_tokens.
            probe_params = {
                k: v
                for k, v in (extra_params or {}).items()
                if k not in ("chat_template_kwargs", "thinking")
                and not (
                    k == "reasoning_effort"
                    and isinstance(v, str)
                    and v.strip().lower() in ("off", "none")
                )
            }
        _apply_extra_params(payload, headers, probe_params)
        thinking = payload.get("thinking")
        if isinstance(thinking, Mapping):
            thinking_type = str(thinking.get("type") or "").strip().lower()
            budget = thinking.get("budget_tokens")
            current_max = payload.get("max_tokens")
            if (
                thinking_type == "enabled"
                and isinstance(budget, int)
                and not isinstance(budget, bool)
                and budget > 0
                and isinstance(current_max, int)
                and not isinstance(current_max, bool)
                and current_max <= budget
            ):
                payload["max_tokens"] = budget + 1
        return anthropic_messages_url(base_url), payload, headers

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _WARMUP_SYSTEM},
            {"role": "user", "content": _WARMUP_USER},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra_params:
        payload.update(extra_params)
        normalize_openai_effort_payload(payload, base_url=base_url)
        if "max_completion_tokens" in extra_params:
            payload.pop("max_tokens", None)
    return chat_completions_url(base_url), payload, headers
