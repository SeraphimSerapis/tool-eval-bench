"""Redaction of server URLs written to shareable output.

Lives in the domain layer so storage, which may import nothing else, can apply
it to anything a caller hands a report writer.
"""

from __future__ import annotations

import re
from urllib.parse import SplitResult, urlsplit, urlunsplit

_CAMEL_OR_ACRONYM_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_KEY_SEP_RE = re.compile(r"[-_\s]+")

# Token-level matches avoid false positives on benchmark settings such as
# max_tokens, fill_tokens, token_efficiency, and tokenizer, while catching
# camelCase, acronym, kebab-case, and snake_case credential names.
_SENSITIVE_TOKENS = frozenset(
    {
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "credential",
        "credentials",
        "apikey",
        "apitoken",
        "accesstoken",
        "authtoken",
        "bearertoken",
    }
)
_SENSITIVE_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "authorization",
    "credential",
    "bearer",
    "cookie",
)
_SENSITIVE_KEY_PAIRS = frozenset(
    {
        ("api", "key"),
        ("access", "key"),
        ("private", "key"),
        ("signing", "key"),
    }
)


def is_sensitive_key(key: object) -> bool:
    """Whether a config, metadata, header, or request key names a credential."""
    if not isinstance(key, str):
        return False
    normalized = _KEY_SEP_RE.sub("_", _CAMEL_OR_ACRONYM_BOUNDARY.sub("_", key.strip())).lower()
    tokens = tuple(part for part in normalized.split("_") if part)
    if not tokens:
        return False
    if tokens == ("key",) or tokens[-1] == "token":
        return True
    if any(token in _SENSITIVE_TOKENS for token in tokens):
        return True
    if any(pair in _SENSITIVE_KEY_PAIRS for pair in zip(tokens, tokens[1:], strict=False)):
        return True
    return any(part in normalized for part in _SENSITIVE_SUBSTRINGS)


_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://")
_SCHEMELESS_AUTHORITY_RE = re.compile(
    r"^(?://|"
    r"[^/?#\s]+@|"
    r"(?:\[[^\]]*\]|[A-Za-z0-9._-]+):\d+(?:[/?#]|$)|"
    r"\[[^\]]*\](?:[/?#]|$))"
)


def _format_redacted_authority(port: int | None) -> str:
    return "***" if port is None else f"***:{port}"


def _safe_port(parsed: SplitResult) -> int | None:
    try:
        return parsed.port
    except ValueError:
        return None


def redact_url(url: str) -> str:
    """Mask the authority and remove query credentials from a persisted URL.

    e.g. http://192.168.10.5:8080 → http://***:8080

    Fails closed: an authority urllib cannot parse, such as an unclosed IPv6
    bracket, is withheld entirely rather than raising. Callers often redact
    inside an ``except`` handler, where a second exception would lose the first.
    """
    if not url:
        return ""
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
    except ValueError:
        scheme_match = _SCHEME_RE.match(url)
        return f"{scheme_match.group(1).lower()}://***" if scheme_match else "***"

    if hostname:
        redacted_netloc = _format_redacted_authority(_safe_port(parsed))
        return urlunsplit((parsed.scheme, redacted_netloc, parsed.path, "", ""))

    if "://" in url:
        scheme_match = _SCHEME_RE.match(url)
        if scheme_match is None:
            return "***"
        if parsed.netloc:
            return f"{scheme_match.group(1).lower()}://***"
        return urlunsplit((parsed.scheme, "", parsed.path, "", ""))

    if url.startswith("//"):
        if parsed.netloc:
            return "//***"
        return urlunsplit(("", "", parsed.path, "", ""))

    if _SCHEMELESS_AUTHORITY_RE.match(url):
        try:
            auth_parsed = urlsplit(f"//{url}")
            auth_host = auth_parsed.hostname
        except ValueError:
            return "***"
        if not auth_host:
            return "***"
        redacted_netloc = _format_redacted_authority(_safe_port(auth_parsed))
        return urlunsplit(("", redacted_netloc, auth_parsed.path, "", "")).removeprefix("//")

    return urlunsplit((parsed.scheme, "", parsed.path, "", ""))


# Stops at whitespace, quotes, backticks, angle brackets and commas, which is
# where URLs end in error messages and comma-joined lists.
_URL_IN_TEXT = re.compile(r"https?://[^\s'\"`<>,]+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".;:!?"
_OPENER = {")": "(", "]": "[", "}": "{"}


def _redact_match(match: re.Match[str]) -> str:
    # Prose punctuation and an unbalanced closing bracket belong to the
    # sentence, not the URL: "(see http://h/v1)." keeps its ")." outside.
    url, tail = match.group(), ""
    while url:
        last = url[-1]
        unbalanced = last in _OPENER and url.count(last) > url.count(_OPENER[last])
        if last not in _TRAILING_PUNCTUATION and not unbalanced:
            break
        url, tail = url[:-1], last + tail
    return redact_url(url) + tail


def redact_urls(text: str) -> str:
    """Apply :func:`redact_url` to every http(s) URL inside free text.

    For error messages, not model output: httpx's ``HTTPStatusError`` quotes the
    full request URL, userinfo and query included, and that message ends up in
    traces, reports and stored scores.

    A URL ends at the first comma so comma-joined URLs redact separately. The
    trade-off: a query or userinfo secret that itself contains a comma leaves
    everything after that comma in the text.
    """
    return _URL_IN_TEXT.sub(_redact_match, text)
