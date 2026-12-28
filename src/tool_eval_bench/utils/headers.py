"""Extra request headers a user attaches to every request, and how to parse them.

Gateways sometimes need a header the wire format does not define.  OpenCode Go,
for example, refuses a request without a stable per-conversation
``x-opencode-session`` and asks clients to identify themselves in
``User-Agent``.  Headers are static endpoint configuration, so they come in
through ``--header`` and ``TOOL_EVAL_<PROVIDER>_HEADERS`` and are attached at
adapter construction rather than per request.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping

from tool_eval_bench import __version__

#: Sent on every request unless a user header overrides it.  A benchmark that
#: shows up in a provider's logs as ``python-httpx`` is hard to tell apart from
#: everything else.
USER_AGENT = f"tool-eval-bench/{__version__}"

#: Separator between pairs in the environment form, where one variable has to
#: hold several headers.  A semicolon is not valid inside a header value.
ENV_PAIR_SEPARATOR = ";"

#: Canonical ``anthropic-version`` header value sent on Anthropic Messages API requests.
ANTHROPIC_API_VERSION = "2023-06-01"


def bearer_auth_headers(api_key: str | None) -> dict[str, str]:
    """Return a Bearer ``Authorization`` header mapping when *api_key* is truthy, else ``{}``."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def wire_format_headers(
    wire_format: str,
    api_key: str | None,
    *,
    content_type: str | None = None,
) -> dict[str, str]:
    """Return provider auth and version headers for *wire_format*.

    Includes ``Content-Type`` only when *content_type* is supplied.
    """
    headers: dict[str, str] = {}
    if content_type is not None:
        headers["Content-Type"] = content_type
    if wire_format == "gemini":
        if api_key:
            headers["x-goog-api-key"] = api_key
    elif wire_format == "anthropic":
        headers["anthropic-version"] = ANTHROPIC_API_VERSION
        if api_key:
            # Anthropic reads x-api-key; most Messages-compatible gateways read
            # one or the other, so send both.
            headers["x-api-key"] = api_key
            headers["Authorization"] = f"Bearer {api_key}"
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def parse_header_pair(value: str) -> tuple[str, str]:
    """Split one ``Name=Value`` or ``Name: Value`` spelling into a pair.

    Raises ValueError when the name is missing or contains whitespace, which
    is the usual symptom of a value that forgot its separator.
    """
    text = value.strip()
    sep = min(
        (i for i in (text.find("="), text.find(":")) if i >= 0),
        default=-1,
    )
    if sep <= 0:
        raise ValueError(f"Header {value!r} must be written as NAME=VALUE or NAME: VALUE")
    name, header_value = text[:sep].strip(), text[sep + 1 :].strip()
    if not name or any(ch.isspace() for ch in name):
        raise ValueError(f"Header {value!r} has an invalid name {name!r}")
    return name, header_value


def merge_headers(*layers: Mapping[str, str] | None) -> dict[str, str]:
    """Merge header mappings; a later layer overrides an earlier one.

    HTTP header names are case-insensitive, so ``user-agent`` replaces
    ``User-Agent`` rather than travelling next to it. httpx would otherwise
    send both. The overriding layer's spelling is kept.
    """
    merged: dict[str, str] = {}
    for layer in layers:
        for name, value in (layer or {}).items():
            lowered = name.lower()
            for existing in [key for key in merged if key.lower() == lowered]:
                del merged[existing]
            merged[name] = value
    return merged


def parse_header_pairs(values: Iterable[str] | None) -> dict[str, str]:
    """Parse repeated ``--header`` values into a mapping; later pairs win."""
    headers: dict[str, str] = {}
    for value in values or ():
        name, header_value = parse_header_pair(value)
        headers = merge_headers(headers, {name: header_value})
    return headers


def parse_header_env(value: str | None) -> dict[str, str]:
    """Parse the ``;``-separated environment form of several headers."""
    if not value or not value.strip():
        return {}
    return parse_header_pairs(part for part in value.split(ENV_PAIR_SEPARATOR) if part.strip())


def attach_session_id(
    headers: Mapping[str, str],
    session_header: str | None,
    conversation_id: str | None = None,
) -> dict[str, str]:
    """Return *headers* plus the session header carrying *conversation_id*.

    A missing id gets a fresh one: a single-shot request is its own
    conversation.  With no session header configured the headers pass through.
    """
    if not session_header:
        return dict(headers)
    return merge_headers(headers, {session_header: conversation_id or uuid.uuid4().hex})
