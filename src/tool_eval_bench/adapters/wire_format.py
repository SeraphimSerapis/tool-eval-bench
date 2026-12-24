"""Which wire format an endpoint speaks, and how to work it out from a URL.

The benchmark speaks three request formats:

``openai``
    ``POST {base}/v1/chat/completions`` — vLLM, LiteLLM, llama.cpp, SGLang, and
    Google's own OpenAI compatibility layer.
``gemini``
    ``POST {base}/v1beta/models/{model}:generateContent`` — the native Gemini
    API described at https://ai.google.dev/api.
``anthropic``
    ``POST {base}/v1/messages`` — the Anthropic Messages API, and gateways that
    front other models with it (OpenCode Zen, LiteLLM, Bedrock Mantle).

Detection is by endpoint host and path.  Google serves the compatibility layer
under ``/v1beta/openai`` on the same host as the native API, and a gateway such
as OpenCode Zen serves ``/v1/chat/completions`` and ``/v1/messages`` side by
side, so the path is what separates them.  A base URL that names ``/messages``
is taken at its word; ``api.anthropic.com`` is native unless the path says
otherwise.  ``--format`` overrides the guess.
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlsplit, urlunsplit

# The base URL helpers live in utils so utils.model_discovery shares them; the
# names stay importable from here for the adapters and existing callers.
from tool_eval_bench.utils.urls import DEFAULT_GEMINI_API_VERSION as DEFAULT_GEMINI_API_VERSION
from tool_eval_bench.utils.urls import anthropic_base_url as anthropic_base_url
from tool_eval_bench.utils.urls import anthropic_models_url as anthropic_models_url
from tool_eval_bench.utils.urls import append_url_path
from tool_eval_bench.utils.urls import gemini_base_url as gemini_base_url
from tool_eval_bench.utils.urls import gemini_models_url as gemini_models_url

WireFormat = Literal["openai", "gemini", "anthropic"]

WIRE_FORMATS: tuple[str, ...] = ("auto", "openai", "gemini", "anthropic")

# Hosts that serve the native Gemini API.  The OpenAI compatibility layer lives
# on the same hosts under an /openai path segment.
_GEMINI_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com"})

# Hosts that serve the Messages API natively.  Anthropic also serves an OpenAI
# compatibility layer at ``/v1/chat/completions`` on the same host; naming that
# path in the base URL selects it.
_ANTHROPIC_HOSTS: frozenset[str] = frozenset({"api.anthropic.com"})


def detect_wire_format(base_url: str) -> WireFormat:
    """Infer the wire format an endpoint speaks from its URL."""
    try:
        parsed = urlparse(base_url)
    except ValueError:
        return "openai"
    host = (parsed.hostname or "").lower()
    segments = [seg for seg in parsed.path.split("/") if seg]
    if segments and segments[-1] == "messages":
        return "anthropic"
    if host in _ANTHROPIC_HOSTS:
        return "openai" if "chat" in segments else "anthropic"
    if host not in _GEMINI_HOSTS:
        return "openai"
    # ``…/v1beta/openai/v1`` is the OpenAI compatibility layer, not the native API.
    if "openai" in segments:
        return "openai"
    return "gemini"


def resolve_wire_format(requested: str | None, base_url: str) -> WireFormat:
    """Resolve an explicit ``--format`` choice, falling back to detection.

    Raises ValueError for an unknown format name.
    """
    choice = (requested or "auto").lower()
    if choice not in WIRE_FORMATS:
        raise ValueError(
            f"Unknown --format {requested!r}. Choose one of: {', '.join(WIRE_FORMATS)}"
        )
    if choice == "auto":
        return detect_wire_format(base_url)
    if choice == "gemini":
        return "gemini"
    return "anthropic" if choice == "anthropic" else "openai"


def gemini_model_path(model: str) -> str:
    """Return the ``models/{id}`` path form the native API expects."""
    name = model.strip().lstrip("/")
    if name.startswith("models/") or name.startswith("tunedModels/"):
        return name
    return f"models/{name}"


def gemini_generate_url(base_url: str, model: str, *, stream: bool = False) -> str:
    """Build the generateContent / streamGenerateContent URL for a model."""
    method = "streamGenerateContent" if stream else "generateContent"
    url = append_url_path(gemini_base_url(base_url), f"{gemini_model_path(model)}:{method}")
    if stream:
        parts = urlsplit(url)
        query = parse_qsl(parts.query, keep_blank_values=True)
        query.append(("alt", "sse"))
        url = urlunsplit(parts._replace(query=urlencode(query)))
    return url


def anthropic_messages_url(base_url: str) -> str:
    """Build the ``/v1/messages`` URL from a base URL."""
    return append_url_path(anthropic_base_url(base_url), "/messages")
