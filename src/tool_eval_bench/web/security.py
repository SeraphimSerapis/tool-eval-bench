"""Request gate for the local web UI.

The server holds credentials (``TOOL_EVAL_API_KEY`` from the environment or a
``.env``) and can start runs that spend them, so every request except static
assets must prove it came from someone who saw the startup link:

* ``GET /?token=...`` with the per-process token sets an ``HttpOnly``,
  ``SameSite=Strict`` session cookie and redirects to ``/``. Browsers never
  attach a ``SameSite=Strict`` cookie to a cross-site request, and a DNS
  rebinding page runs on the attacker's origin, which never received it.
* Scripts may send ``Authorization: Bearer <token>`` instead.
* Requests that change state must also come from this origin (when the
  browser says where it came from) and carry ``application/json``, which a
  cross-site form or ``text/plain`` fetch cannot send without a CORS
  preflight that this server never answers.
"""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
from collections.abc import Awaitable, Callable, Iterable, MutableMapping
from typing import Any
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders, QueryParams
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_PUBLIC_PREFIXES = ("/static/",)
DEFAULT_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_WILDCARD_HOSTS = frozenset({"*", "0.0.0.0", "::"})  # noqa: S104  # compared to --serve-host, never bound here
_CROSS_ORIGIN_FETCH_SITES = frozenset({"cross-site", "same-site"})

_LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>tool-eval-bench</title>
<link rel="stylesheet" href="/static/styles.css"></head>
<body><main class="signin"><div class="card">
<div class="brand-mark" aria-hidden="true">&gt;_</div>
<h1>Session link required</h1>
<p>Open the link that <code>tool-eval-bench serve</code> printed in your terminal.
It carries a token that changes every time the server starts. If you restarted
the server or opened an old link, copy the current session URL from the terminal.</p>
</div></main></body></html>
"""


# Nothing in the UI is inline or third-party, so the policy can forbid both.
# connect-src covers fetch and EventSource; img-src allows the data: URLs
# browsers use for form-control glyphs.
CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)

SECURITY_HEADERS = {
    "content-security-policy": CONTENT_SECURITY_POLICY,
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    # The sign-in URL carries the token; never leak it in a Referer.
    "referrer-policy": "no-referrer",
    "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    "cross-origin-opener-policy": "same-origin",
}


class SecurityHeaders:
    """Pure ASGI middleware adding the hardening headers to every response.

    API responses also get ``Cache-Control: no-store``: they carry traces and
    run details that should not linger in the browser cache.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_api = str(scope.get("path", "")).startswith("/api/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if is_api:
                    headers["cache-control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_headers)


def generate_token() -> str:
    """Return a fresh session token for one server process."""
    return secrets.token_urlsafe(32)


def cookie_name(token: str) -> str:
    """Name the session cookie after the token.

    Cookies are not scoped by port, so two servers on one host would otherwise
    overwrite each other's session.
    """
    return "teb_session_" + hashlib.sha256(token.encode()).hexdigest()[:12]


class SessionGate:
    """Pure ASGI middleware enforcing the token, host, origin, and content-type rules."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        token: str,
        allowed_hosts: Iterable[str] | None = None,
    ) -> None:
        if not token:
            raise ValueError("The web UI session token must not be empty")
        self.app = app
        self._token = token
        self._cookie = cookie_name(token)
        self._allowed_hosts = _normalize_allowed_hosts(allowed_hosts)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response = self._check(scope)
        if response is not None:
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _matches(self, candidate: str | None) -> bool:
        return bool(candidate) and secrets.compare_digest(
            str(candidate).encode(), self._token.encode()
        )

    def _authenticated(self, headers: Headers, cookies: dict[str, str]) -> bool:
        if self._matches(cookies.get(self._cookie)):
            return True
        scheme, _, credential = headers.get("authorization", "").partition(" ")
        return scheme.lower() == "bearer" and self._matches(credential.strip())

    def _allowed_host(self, headers: Headers) -> bool:
        values = headers.getlist("host")
        if len(values) != 1:
            return False
        return _valid_host_header(values[0], self._allowed_hosts)

    def _check(self, scope: Scope) -> Response | None:
        path: str = scope.get("path", "")
        headers = Headers(scope=scope)
        if path.startswith(_PUBLIC_PREFIXES):
            if not self._allowed_host(headers):
                return JSONResponse({"error": "Invalid Host header"}, status_code=403)
            return None
        method = str(scope.get("method", "GET")).upper()

        if path == "/" and method == "GET":
            offered = QueryParams(scope.get("query_string", b"").decode("latin-1")).get("token")
            if offered is not None:
                if not self._matches(offered):
                    return HTMLResponse(_LOGIN_PAGE, status_code=401)
                if not self._allowed_host(headers):
                    return JSONResponse({"error": "Invalid Host header"}, status_code=403)
                # Redirect so the token leaves the address bar and is not
                # re-sent by a reload.
                is_https = str(scope.get("scheme", "http")).lower() == "https"
                redirect = RedirectResponse("/", status_code=303)
                redirect.set_cookie(
                    self._cookie,
                    self._token,
                    httponly=True,
                    samesite="strict",
                    secure=is_https,
                    path="/",
                )
                return redirect

        if not self._authenticated(headers, _parse_cookies(headers)):
            if path == "/":
                return HTMLResponse(_LOGIN_PAGE, status_code=401)
            return JSONResponse(
                {"error": "Authentication required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        if not self._allowed_host(headers):
            return JSONResponse({"error": "Invalid Host header"}, status_code=403)

        # Cookies ignore ports, so another local app on a different port sends
        # Sec-Fetch-Site: same-site while still carrying the session cookie.
        fetch_site = headers.get("sec-fetch-site", "").strip().lower()
        if fetch_site in _CROSS_ORIGIN_FETCH_SITES and (
            method not in _SAFE_METHODS or path.startswith("/api/")
        ):
            return JSONResponse({"error": "Cross-origin request refused"}, status_code=403)

        if method in _SAFE_METHODS:
            return None
        origin = headers.get("origin")
        if origin is not None and not _same_origin(origin, scope, headers, self._allowed_hosts):
            return JSONResponse({"error": "Cross-origin request refused"}, status_code=403)
        content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            return JSONResponse(
                {"error": "Requests that change state must send application/json"},
                status_code=415,
            )
        return None


def _canonical_hostname(hostname: str) -> str | None:
    if not hostname or hostname in {".", ".."} or hostname.endswith(".."):
        return None
    if hostname.endswith("."):
        stripped = hostname[:-1]
        if not stripped:
            return None
        try:
            ipaddress.ip_address(stripped)
        except ValueError:
            return stripped.lower()
        return None
    return hostname.lower()


def _normalize_allowed_hosts(allowed_hosts: Iterable[str] | None) -> frozenset[str] | None:
    if allowed_hosts is None:
        return DEFAULT_ALLOWED_HOSTS
    raw_items = {h.strip().strip("[]").lower() for h in allowed_hosts if h and h.strip()}
    if raw_items & _WILDCARD_HOSTS:
        return None
    normalized = {canon for h in raw_items if (canon := _canonical_hostname(h)) is not None}
    return frozenset(normalized)


def _valid_host_header(host_header: str, allowed_hosts: frozenset[str] | None) -> bool:
    raw = host_header.strip()
    if not raw or any(ch.isspace() or ch in "/?#@\\" for ch in raw):
        return False
    try:
        parsed = urlsplit(f"http://{raw}")
    except ValueError:
        return False
    if parsed.path or parsed.query or parsed.fragment or parsed.username is not None:
        return False
    hostname = _canonical_hostname(parsed.hostname or "")
    if not hostname:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    return allowed_hosts is None or hostname in allowed_hosts


def _parse_cookies(headers: Headers) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for chunk in headers.get("cookie", "").split(";"):
        name, sep, value = chunk.strip().partition("=")
        if sep:
            cookies[name] = value
    return cookies


def _same_origin(
    origin: str,
    scope: Scope,
    headers: Headers,
    allowed_hosts: frozenset[str] | None = DEFAULT_ALLOWED_HOSTS,
) -> bool:
    """Whether ``origin`` names this server as the request reached it."""
    if origin == "null":
        return False
    host_values = headers.getlist("host")
    if len(host_values) != 1:
        return False
    host = host_values[0]
    if not _valid_host_header(host, allowed_hosts):
        return False
    try:
        parsed_origin = urlsplit(origin)
        parsed_host = urlsplit(f"http://{host.strip()}")
    except ValueError:
        return False
    if (
        parsed_origin.path
        or parsed_origin.query
        or parsed_origin.fragment
        or parsed_origin.username is not None
    ):
        return False
    scheme = str(scope.get("scheme", "http")).lower()
    if parsed_origin.scheme.lower() != scheme:
        return False
    try:
        origin_port = parsed_origin.port
        host_port = parsed_host.port
    except ValueError:
        return False
    default_port = 443 if scheme == "https" else 80
    origin_host = _canonical_hostname(parsed_origin.hostname or "")
    target_host = _canonical_hostname(parsed_host.hostname or "")
    if not origin_host or not target_host:
        return False
    return origin_host == target_host and (origin_port or default_port) == (
        host_port or default_port
    )
