"""Shared URL helpers for OpenAI-compatible, native Gemini, and Anthropic endpoints."""

from __future__ import annotations

from collections.abc import Callable, Collection
from urllib.parse import urlparse, urlsplit, urlunsplit

from tool_eval_bench.domain.redaction import redact_url as redact_url
from tool_eval_bench.domain.redaction import redact_urls as redact_urls
from tool_eval_bench.utils.headers import ANTHROPIC_API_VERSION as ANTHROPIC_API_VERSION
from tool_eval_bench.utils.headers import bearer_auth_headers
from tool_eval_bench.utils.ids import build_config_fingerprint

# Only plain HTTP(S) makes sense for an inference endpoint.  Anything else
# (file://, gopher://, …) can only be an attempt to make the benchmark read
# something it shouldn't.
ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https"})


def validate_http_url(url: str, *, what: str = "URL") -> str:
    """Return ``url`` if it is a well-formed http(s) URL, else raise ValueError."""
    parsed = urlparse(url)
    if parsed.scheme not in ALLOWED_URL_SCHEMES:
        raise ValueError(
            f"{what} must use http or https, got "
            f"{parsed.scheme or 'no scheme'!r}: {redact_url(url)}"
        )
    if not parsed.hostname:
        raise ValueError(f"{what} is missing a host: {redact_url(url)}")
    return url


def strip_url_credentials(
    url: str,
    *,
    allowed_schemes: Collection[str] | None = ALLOWED_URL_SCHEMES,
    mask_hostless: bool = False,
) -> str | None:
    """Return *url* with userinfo, query, and fragment removed while keeping host and port.

    Scheme, host, port, and path survive (unlike :func:`redact_url`, which masks the
    authority for persisted records). Returns ``None`` when *url* cannot be parsed,
    uses a scheme outside *allowed_schemes* (when given), or has no host unless
    *mask_hostless* is True (in which case a schemed hostless URL returns
    ``"{scheme}://***"``).
    """
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if allowed_schemes is not None and scheme not in allowed_schemes:
        return None
    if not host:
        return f"{scheme}://***" if mask_hostless and scheme else None
    # urlsplit strips the brackets from an IPv6 literal; put them back or the
    # rebuilt netloc runs the address and the port together.
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit((scheme, netloc, parsed.path, "", ""))


def is_same_origin(a: str, b: str) -> bool:
    """Whether two URLs share scheme, host, and effective port.

    Used to decide whether an API key may travel with a request: a token issued
    for the inference endpoint must not be forwarded to an unrelated host just
    because the user passed a different ``--metrics-url``.
    """
    try:
        pa, pb = urlparse(a), urlparse(b)
    except ValueError:
        return False
    default_ports = {"http": 80, "https": 443}
    if not pa.hostname or not pb.hostname:
        return False
    try:
        port_a = pa.port or default_ports.get(pa.scheme)
        port_b = pb.port or default_ports.get(pb.scheme)
    except ValueError:  # malformed port
        return False
    return (pa.scheme, pa.hostname.lower(), port_a) == (pb.scheme, pb.hostname.lower(), port_b)


def append_url_path(base_url: str, path: str) -> str:
    """Append a path component without moving a URL's query string."""
    parts = urlsplit(base_url)
    base_path = parts.path.rstrip("/")
    endpoint_path = f"{base_path}/{path.lstrip('/')}" if base_path else f"/{path.lstrip('/')}"
    return urlunsplit(parts._replace(path=endpoint_path, fragment=""))


_OPENAI_ENDPOINT_SUFFIXES: tuple[str, ...] = (
    "/chat/completions",
    "/completions",
    "/models",
)


def _strip_openai_endpoint_suffix(path: str) -> str:
    """Strip at most one OpenAI endpoint suffix from a trimmed URL path."""
    for suffix in _OPENAI_ENDPOINT_SUFFIXES:
        if path.endswith(suffix):
            return path[: -len(suffix)]
    return path


def versioned_base_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    base_path = _strip_openai_endpoint_suffix(parts.path.rstrip("/"))
    if not base_path.endswith("/v1"):
        base_path = f"{base_path}/v1"
    return urlunsplit(parts._replace(path=base_path, fragment=""))


def _versioned_endpoint_url(base_url: str, path: str) -> str:
    return append_url_path(versioned_base_url(base_url), path)


def chat_completions_url(base_url: str) -> str:
    """Build the /v1/chat/completions URL from a base URL.

    Handles both ``http://host:port`` and ``http://host:port/v1`` forms.
    """
    return _versioned_endpoint_url(base_url, "/chat/completions")


def completions_url(base_url: str) -> str:
    """Build the /v1/completions URL from a base URL.

    Handles both ``http://host:port`` and ``http://host:port/v1`` forms.
    """
    return _versioned_endpoint_url(base_url, "/completions")


def native_completion_url(base_url: str) -> str:
    """Build llama.cpp's root-level /completion URL from a base URL.

    Strips any trailing ``/v1`` segment while preserving base path prefixes and
    query parameters.
    """
    return root_endpoint_url(base_url, "/completion")


def models_url(base_url: str) -> str:
    """Build the /v1/models URL from a base URL.

    Handles both ``http://host:port`` and ``http://host:port/v1`` forms.
    """
    return _versioned_endpoint_url(base_url, "/models")


def systemone_url(base_url: str) -> str:
    """Build the /v1/systemone URL that llama.cpp serves decision models on."""
    return _versioned_endpoint_url(base_url, "/systemone")


def root_url(base_url: str) -> str:
    """Strip a trailing OpenAI endpoint suffix and ``/v1`` from a base URL.

    Engine-identity endpoints, such as vLLM's ``/version`` and llama.cpp's
    ``/props`` and ``/health``, live at the server root, *not* under ``/v1``.
    Callers that naively append to ``base_url`` request ``/v1/props`` and get
    a 404 whenever the user passes the ``http://host:port/v1`` form, silently
    losing engine version metadata.
    """
    parts = urlsplit(base_url)
    path = _strip_openai_endpoint_suffix(parts.path.rstrip("/"))
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit(parts._replace(path=path, fragment=""))


def root_endpoint_url(base_url: str, path: str) -> str:
    """Build a root-level endpoint while preserving base URL query parameters."""
    return append_url_path(root_url(base_url), path)


def metrics_url(base_url: str) -> str:
    """Build the Prometheus /metrics URL from a base URL (not under /v1)."""
    return root_endpoint_url(base_url, "/metrics")


# Strata answers /metrics with JSON unless Accept names text/plain or
# OpenMetrics. prometheus_client (vLLM, SGLang, LiteLLM), llama.cpp, TensorFold
# and NInfer return 0.0.4 text whatever the request asks for. OpenMetrics and
# text/plain version=1.0.0 are left out because prometheus_client switches
# encoders for them. The */* fallback mirrors Prometheus's own scrape header,
# so a strict negotiator has no reason to answer 406.
PROMETHEUS_TEXT_ACCEPT = "text/plain; version=0.0.4, */*;q=0.1"


def metrics_request_target(
    base_url: str,
    explicit_metrics_url: str | None,
    api_key: str | None,
) -> tuple[str, dict[str, str]]:
    """Resolve the /metrics URL plus the headers to send with it.

    The headers always ask for Prometheus text, which is what every caller
    parses. ``--metrics-url`` exists because the metrics endpoint may live on a
    proxy or sidecar rather than behind the inference API.  That means it can
    point at a different host, and forwarding the inference endpoint's bearer
    token there would hand the credential to a third party.  The token is
    therefore attached only when the target is same-origin with ``base_url``.

    Raises ValueError for a non-http(s) or hostless ``--metrics-url``.
    """
    accept = {"Accept": PROMETHEUS_TEXT_ACCEPT}
    if explicit_metrics_url is None:
        return metrics_url(base_url), accept | bearer_auth_headers(api_key)
    validate_http_url(explicit_metrics_url, what="--metrics-url")
    if api_key and not is_same_origin(explicit_metrics_url, base_url):
        return explicit_metrics_url, accept
    return explicit_metrics_url, accept | bearer_auth_headers(api_key)


def canonical_endpoint_path(path: str, *, wire_format: str = "openai") -> str:
    """Reduce a base URL, or just its path, to the root its requests are built from.

    The OpenAI and Anthropic request builders treat ``…``, ``…/`` and ``…/v1``
    as one base (``versioned_base_url``, ``anthropic_base_url``). OpenAI also
    accepts pasted ``…/chat/completions``, ``…/completions``, and ``…/models``
    URLs, and Anthropic accepts ``…/v1/messages``, so those spellings collapse
    to the root form. A Gemini base keeps its version segment: there a bare
    host means ``v1beta``, so ``/v1`` is a different API.
    """
    trimmed = path.rstrip("/")
    if wire_format == "gemini":
        return trimmed
    if wire_format == "anthropic" and trimmed.endswith("/messages"):
        trimmed = trimmed[: -len("/messages")]
    elif wire_format == "openai":
        trimmed = _strip_openai_endpoint_suffix(trimmed)
    if trimmed.endswith("/v1"):
        trimmed = trimmed[: -len("/v1")]
    return trimmed


def endpoint_identity(url: str, *, wire_format: str = "openai") -> str:
    """Return an opaque, credential-independent endpoint identity.

    Every spelling of a base URL that sends requests to the same place gets the
    same identity; see :func:`canonical_endpoint_path`. ``wire_format`` defaults
    to the OpenAI format, which is what plugin, mode-run and judge endpoints speak.

    A root that still ends in ``/v1`` (from ``…/v1/v1``) is hashed with a
    trailing slash. The legacy hash kept ``/v1`` and stripped trailing slashes,
    so without the slash the root of ``…/v1/v1`` would hash exactly like the
    legacy identity of ``…/v1``, a different endpoint, and resume and the
    leaderboard would take one for the other. Every other root hashes as
    before, so its pre-canonical runs stay in its cohort. The wire format is
    not hashed, so a root can still equal the legacy identity of a run stored
    under another format at the same host and path, such as a Gemini ``…/v1``
    root and an OpenAI-format ``…/v1`` run.
    """

    def canonical(path: str) -> str:
        root = canonical_endpoint_path(path, wire_format=wire_format)
        if wire_format != "gemini" and root.endswith("/v1"):
            return f"{root}/"
        return root

    return _endpoint_hash(url, canonical)


def legacy_endpoint_identity(url: str) -> str:
    """Return the identity runs stored before endpoint paths were canonical.

    It kept ``/v1`` in the path, so it differs from :func:`endpoint_identity`
    only for a URL that names it.
    """
    return _endpoint_hash(url, lambda path: path.rstrip("/"))


def legacy_endpoint_identities(url: str, *, wire_format: str = "openai") -> frozenset[str]:
    """Every legacy identity a spelling of *url*'s endpoint could have been stored under.

    Resume accepts any of them, because a stored identity is an opaque hash that
    cannot be recomputed from the stored, redacted URL, and a run started as
    ``…/v1`` may be resumed as the bare host. A candidate counts only when it is
    itself a spelling of the same root: ``http://h/v1`` is not one of
    ``http://h/v1/v1``. A URL ending in ``/messages`` is detected as the
    Anthropic format whatever the host, so those candidates are checked under
    that format.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return frozenset({"endpoint:invalid"})
    root = canonical_endpoint_path(parts.path, wire_format=wire_format)
    candidates = [
        (root, wire_format),
        (f"{root}/v1", wire_format),
        (f"{root}/messages", "anthropic"),
        (f"{root}/v1/messages", "anthropic"),
    ]
    if wire_format == "openai":
        candidates.extend(
            (f"{root}{prefix}{suffix}", "openai")
            for prefix in ("", "/v1")
            for suffix in _OPENAI_ENDPOINT_SUFFIXES
        )
    return frozenset(
        legacy_endpoint_identity(urlunsplit(parts._replace(path=path)))
        for path, candidate_format in candidates
        if canonical_endpoint_path(path, wire_format=candidate_format) == root
    )


def _endpoint_hash(url: str, canonical_path: Callable[[str], str]) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "endpoint:invalid"
    if not parsed.hostname:
        return "endpoint:invalid"
    try:
        port = parsed.port
    except ValueError:
        port = None
    default_ports = {"http": 80, "https": 443}
    effective_port = port if port is not None else default_ports.get(parsed.scheme.lower())
    canonical = "|".join(
        (
            parsed.scheme.lower(),
            parsed.hostname.lower(),
            str(effective_port or ""),
            canonical_path(parsed.path) or "/",
        )
    )
    return f"endpoint:{build_config_fingerprint({'endpoint': canonical})}"


# Version segments the native Gemini API is served under; a base URL without
# one gets the default appended.
GEMINI_API_VERSIONS: tuple[str, ...] = ("v1beta", "v1alpha", "v1")
DEFAULT_GEMINI_API_VERSION = "v1beta"


def gemini_base_url(base_url: str) -> str:
    """Normalize a base URL to the versioned root of the native Gemini API.

    Accepts the bare host (``https://generativelanguage.googleapis.com``) as
    well as an already-versioned URL, and tolerates a trailing slash.
    """
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    segments = [seg for seg in path.split("/") if seg]
    if segments and segments[-1] in GEMINI_API_VERSIONS:
        return urlunsplit(parts._replace(path=path, fragment=""))
    path = f"{path}/{DEFAULT_GEMINI_API_VERSION}" if path else f"/{DEFAULT_GEMINI_API_VERSION}"
    return urlunsplit(parts._replace(path=path, fragment=""))


def gemini_models_url(base_url: str) -> str:
    """Build the model-listing URL for the native API."""
    return append_url_path(gemini_base_url(base_url), "/models")


def anthropic_base_url(base_url: str) -> str:
    """Normalize a base URL to the ``…/v1`` root of a Messages API endpoint.

    Accepts the bare host, ``…/v1``, and a full ``…/v1/messages`` URL, and
    tolerates a trailing slash, so a pasted endpoint works as-is.
    """
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if path.endswith("/messages"):
        path = path[: -len("/messages")]
    if not path.endswith("/v1"):
        path = f"{path}/v1"
    return urlunsplit(parts._replace(path=path, fragment=""))


def anthropic_models_url(base_url: str) -> str:
    """Build the model-listing URL; the Messages API lists under ``/v1/models``."""
    return append_url_path(anthropic_base_url(base_url), "/models")
