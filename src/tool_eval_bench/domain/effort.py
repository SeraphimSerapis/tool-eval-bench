"""Reasoning effort normalization and per-wire-format payload mapping.

Maps the CLI's ``--effort`` and ``--effort-target`` options onto the exact
request fields each endpoint accepts, without silent clamping or duplicate
reasoning fields.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from tool_eval_bench.domain.models import ThinkingDisabled, resolve_thinking_config

#: CLI/config choices accepted for ``--effort`` (``none`` canonicalizes to ``off``).
EFFORT_CHOICES: tuple[str, ...] = (
    "off",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

#: Canonical effort levels used after normalization, in dedupe keys, and in labels.
CANONICAL_EFFORT_LEVELS: tuple[str, ...] = (
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

#: Where to place ``--effort`` on OpenAI-compatible endpoints.
EFFORT_TARGETS: tuple[str, ...] = ("auto", "top-level", "chat-template")

#: Distinct Gemini 2.5 ``thinkingConfig.thinkingBudget`` token budgets.
#: Source: https://ai.google.dev/gemini-api/docs/thinking
GEMINI_2_5_THINKING_BUDGETS: dict[str, int] = {
    "off": 0,
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 24576,
    "max": 32768,
}

#: Gemini 3+/4+ ``thinkingConfig.thinkingLevel`` values (``off`` maps to ``thinkingBudget: 0``).
#: ``thinkingLevel`` and ``thinkingBudget`` are mutually exclusive in the Gemini API.
#: Source: https://ai.google.dev/gemini-api/docs/thinking
GEMINI_3_PLUS_THINKING_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")

#: Anthropic Messages API ``output_config.effort`` levels (``off`` maps to disabled thinking).
#: Source: https://platform.claude.com/docs/en/build-with-claude/effort
#: and https://platform.claude.com/docs/en/api/messages
ANTHROPIC_EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")

#: Hosted OpenAI API effort levels (``off`` maps to top-level ``"none"``; ``max`` is rejected).
OPENAI_HOSTED_EFFORT_LEVELS: tuple[str, ...] = ("off", "minimal", "low", "medium", "high", "xhigh")

_GEMINI_2_5_RE = re.compile(r"^gemini-2\.5(?:$|[-.])")
_GEMINI_3_PLUS_RE = re.compile(r"^gemini-[3-9]\d*(?:$|[-.])")
_HOSTED_OPENAI_HOSTS: frozenset[str] = frozenset({"api.openai.com"})


def normalize_effort(value: str) -> str:
    """Validate and canonicalize an effort level, mapping ``none`` to ``off``."""
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid effort value {value!r}; expected one of: {', '.join(EFFORT_CHOICES)}"
        )
    cleaned = value.strip().lower()
    if cleaned == "none":
        return "off"
    if cleaned not in CANONICAL_EFFORT_LEVELS:
        raise ValueError(
            f"Unsupported effort level {value!r}. Supported: {', '.join(EFFORT_CHOICES)}"
        )
    return cleaned


def normalize_effort_target(value: str | None) -> str:
    """Validate an ``--effort-target`` choice, defaulting None to ``auto``."""
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid --effort-target {value!r}; expected one of: {', '.join(EFFORT_TARGETS)}"
        )
    cleaned = value.strip().lower()
    if cleaned not in EFFORT_TARGETS:
        raise ValueError(
            f"Unsupported --effort-target {value!r}. Supported: {', '.join(EFFORT_TARGETS)}"
        )
    return cleaned


def is_hosted_openai_endpoint(*, backend: str | None = None, base_url: str = "") -> bool:
    """Return whether the target is OpenAI's hosted API."""
    if (backend or "").strip().lower() == "openai":
        return True
    host = (urlparse(base_url).hostname or "").lower() if base_url else ""
    return host in _HOSTED_OPENAI_HOSTS


def is_litellm_backend(*, backend: str | None = None) -> bool:
    """Return whether the target is a LiteLLM gateway."""
    return (backend or "").strip().lower() == "litellm"


def _bare_gemini_model(model: str) -> str:
    name = (model or "").strip().lstrip("/")
    for prefix in ("models/", "tunedModels/"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    return name.lower()


def gemini_thinking_config_for_effort(effort: str, *, model: str) -> dict[str, Any]:
    """Translate a canonical effort level to Gemini's ``generationConfig.thinkingConfig``.

    Per https://ai.google.dev/gemini-api/docs/thinking:
    - Gemini 2.5 (``gemini-2.5*``) uses ``thinkingBudget`` (token count).
    - Gemini 3+/4+ (``gemini-[3-9]*``) uses ``thinkingLevel``
      (``MINIMAL``, ``LOW``, ``MEDIUM``, ``HIGH``, ``XHIGH``), with
      ``thinkingBudget: 0`` to disable thinking; ``thinkingLevel`` and
      ``thinkingBudget`` are mutually exclusive and ``max`` is rejected.
    - Unrecognized or older model names (e.g. ``gemini-2.0*``) raise instead
      of guessing.
    """
    canonical = normalize_effort(effort)
    bare = _bare_gemini_model(model)
    if _GEMINI_2_5_RE.match(bare):
        return {"thinkingBudget": GEMINI_2_5_THINKING_BUDGETS[canonical]}
    if _GEMINI_3_PLUS_RE.match(bare):
        if canonical == "off":
            return {"thinkingBudget": 0}
        if canonical in GEMINI_3_PLUS_THINKING_LEVELS:
            return {"thinkingLevel": canonical.upper()}
        raise ValueError(
            f"Effort '{canonical}' is not supported for Gemini 3+/4+ model {model!r}. "
            "Supported levels: off, minimal, low, medium, high, xhigh."
        )
    raise ValueError(
        f"Cannot map --effort '{canonical}' for unrecognized Gemini model {model!r}. "
        "Native Gemini --effort supports gemini-2.5* (thinkingBudget: off, minimal, low, "
        "medium, high, xhigh, max) and gemini-[3-9]* (thinkingLevel: off, minimal, low, "
        "medium, high, xhigh). Pass --backend-kwargs '{\"thinkingConfig\": ...}' explicitly."
    )


def anthropic_effort_payload(effort: str) -> dict[str, Any]:
    """Translate a canonical effort level to Anthropic Messages API fields.

    Per https://platform.claude.com/docs/en/build-with-claude/effort and
    https://platform.claude.com/docs/en/api/messages:
    - ``off`` disables thinking via ``thinking: {"type": "disabled"}``.
    - ``low``, ``medium``, ``high``, ``xhigh``, ``max`` map to
      ``output_config: {"effort": "<level>"}``.
    - ``minimal`` is rejected rather than silently clamped.
    """
    canonical = normalize_effort(effort)
    if canonical == "off":
        return {"thinking": {"type": "disabled"}}
    if canonical in ANTHROPIC_EFFORT_LEVELS:
        return {"output_config": {"effort": canonical}}
    raise ValueError(
        f"Effort '{canonical}' is not supported on the Anthropic Messages API. "
        "Supported levels: off, low, medium, high, xhigh, max."
    )


def effort_extra_params(
    effort: str,
    *,
    wire_format: str = "openai",
    backend: str | None = None,
    base_url: str = "",
    model: str = "",
    effort_target: str = "auto",
) -> dict[str, Any]:
    """Build ``extra_params`` entries for ``--effort`` on a resolved endpoint.

    Validates model/wire compatibility up front so unsupported effort levels
    and targets fail before any request is sent. Never emits ``reasoning_effort``
    in both top-level and ``chat_template_kwargs``.
    """
    canonical = normalize_effort(effort)
    target = normalize_effort_target(effort_target)
    fmt = (wire_format or "openai").strip().lower()

    if fmt == "gemini":
        if target != "auto":
            raise ValueError(
                f"--effort-target '{target}' is only supported on OpenAI-compatible endpoints, "
                "not native Gemini."
            )
        # Validate model family and level now; GeminiAdapter translates reasoning_effort
        # before applying any explicit thinkingConfig override from --backend-kwargs.
        gemini_thinking_config_for_effort(canonical, model=model)
        return {"reasoning_effort": canonical}

    if fmt == "anthropic":
        if target != "auto":
            raise ValueError(
                f"--effort-target '{target}' is only supported on OpenAI-compatible endpoints, "
                "not native Anthropic."
            )
        # Validate level now; AnthropicAdapter translates reasoning_effort before
        # applying explicit thinking/output_config overrides from --backend-kwargs.
        anthropic_effort_payload(canonical)
        return {"reasoning_effort": canonical}

    # OpenAI-compatible wire format.
    if is_hosted_openai_endpoint(backend=backend, base_url=base_url):
        if target == "chat-template":
            raise ValueError(
                "--effort-target 'chat-template' is not supported on hosted OpenAI endpoints."
            )
        if canonical not in OPENAI_HOSTED_EFFORT_LEVELS:
            raise ValueError(
                f"Effort '{canonical}' is not supported on hosted OpenAI endpoints. "
                "Supported levels: off, minimal, low, medium, high, xhigh."
            )
        return {"reasoning_effort": "none" if canonical == "off" else canonical}

    if is_litellm_backend(backend=backend):
        if target == "chat-template":
            raise ValueError(
                "--effort-target 'chat-template' is not supported on LiteLLM endpoints."
            )
        return {"reasoning_effort": "none" if canonical == "off" else canonical}

    # Local OpenAI-compatible server (vLLM, SGLang, llama.cpp, TensorFold, TandemLLM, etc.).
    if target == "auto":
        if canonical == "off":
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return {"reasoning_effort": canonical}
    if target == "top-level":
        return {"reasoning_effort": "none" if canonical == "off" else canonical}
    # target == "chat-template": exact chat_template_kwargs.reasoning_effort string.
    # For off, sends "off" (templates expecting "none" can override via --backend-kwargs).
    return {"chat_template_kwargs": {"reasoning_effort": canonical}}


def normalize_openai_effort_payload(payload: dict[str, Any], *, base_url: str = "") -> None:
    """Defensively normalize raw top-level ``reasoning_effort: "off"`` in place.

    Direct Python API callers may pass ``{"reasoning_effort": "off"}`` without
    going through :func:`effort_extra_params`. On hosted OpenAI, translate to
    ``"none"``; elsewhere, translate to ``chat_template_kwargs.enable_thinking = False``
    so vLLM/SGLang do not reject ``"off"``.
    """
    raw = payload.get("reasoning_effort")
    if not isinstance(raw, str) or raw.strip().lower() != "off":
        return
    if is_hosted_openai_endpoint(base_url=base_url):
        payload["reasoning_effort"] = "none"
        return
    payload.pop("reasoning_effort", None)
    existing = payload.get("chat_template_kwargs")
    merged = dict(existing) if isinstance(existing, dict) else {}
    merged.setdefault("enable_thinking", False)
    payload["chat_template_kwargs"] = merged


def deep_merge_extra_params(
    base: Mapping[str, Any] | None,
    overlay: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a fresh dict with *overlay* deep-merged over *base*."""
    result: dict[str, Any] = copy.deepcopy(dict(base or {}))
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge_extra_params(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_effort_override_conflicts(
    base_with_effort: dict[str, Any],
    explicit_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge *explicit_kwargs* over *base_with_effort* without duplicate reasoning_effort.

    Ensures ``reasoning_effort`` never appears in both top-level and
    ``chat_template_kwargs`` (which crashes ``apply_chat_template()`` on
    vLLM/SGLang). Explicit ``--backend-kwargs`` always wins over ``--effort``.
    """
    explicit_top = "reasoning_effort" in explicit_kwargs
    explicit_ctk = explicit_kwargs.get("chat_template_kwargs")
    explicit_nested = isinstance(explicit_ctk, Mapping) and "reasoning_effort" in explicit_ctk
    if explicit_top and explicit_nested:
        raise ValueError(
            "backend_kwargs must not set reasoning_effort in both top-level and "
            "chat_template_kwargs."
        )
    merged = deep_merge_extra_params(base_with_effort, explicit_kwargs)
    if explicit_top:
        ctk = merged.get("chat_template_kwargs")
        if isinstance(ctk, dict) and "reasoning_effort" in ctk:
            ctk.pop("reasoning_effort", None)
            if not ctk:
                merged.pop("chat_template_kwargs", None)
    elif explicit_nested and "reasoning_effort" in merged:
        merged.pop("reasoning_effort", None)
    return merged


def build_extra_params(
    *,
    base_extra_params: Mapping[str, Any] | None = None,
    no_think: bool = False,
    effort: str | None = None,
    wire_format: str = "openai",
    backend: str | None = None,
    base_url: str = "",
    model: str = "",
    effort_target: str = "auto",
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    repeat_penalty: float | None = None,
    max_tokens: int | None = None,
    backend_kwargs_layers: Sequence[Mapping[str, Any] | None] = (),
) -> dict[str, Any]:
    """Assemble ``extra_params`` from thinking, effort, sampling, and backend-kwargs layers.

    Precedence:
    1. ``base_extra_params``
    2. ``no_think`` (``chat_template_kwargs.enable_thinking = False``)
    3. ``effort`` resolved for the endpoint wire format and target
    4. sampling & token-ceiling flags (``top_p``, ``top_k``, ``min_p``,
       ``repeat_penalty`` -> ``repetition_penalty``, ``max_tokens``)
    5. each mapping in ``backend_kwargs_layers`` in order, resolving
       ``reasoning_effort`` placement conflicts so explicit kwargs win.
    """
    extra: dict[str, Any] = copy.deepcopy(dict(base_extra_params or {}))
    if no_think:
        extra = deep_merge_extra_params(extra, {"chat_template_kwargs": {"enable_thinking": False}})
    if effort is not None:
        effort_overlay = effort_extra_params(
            effort,
            wire_format=wire_format,
            backend=backend,
            base_url=base_url,
            model=model,
            effort_target=effort_target,
        )
        extra = deep_merge_extra_params(extra, effort_overlay)
    for key, val in (
        ("top_p", top_p),
        ("top_k", top_k),
        ("min_p", min_p),
        ("repetition_penalty", repeat_penalty),
        ("max_tokens", max_tokens),
    ):
        if val is not None:
            extra[key] = val
    for layer in backend_kwargs_layers:
        if layer:
            extra = resolve_effort_override_conflicts(extra, layer)
    return extra


def extract_effort_label(extra_params: Mapping[str, Any] | None) -> str | None:
    """Return a display string for the configured reasoning effort, or None."""
    cfg = resolve_thinking_config(extra_params)
    if isinstance(cfg, ThinkingDisabled):
        return cfg.label
    return cfg.level
