"""Starlette ASGI application factory and static asset allowlist for the web UI."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Iterable
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from tool_eval_bench.application.leaderboard import (
    _sanitize_csv_cell as _sanitize_csv_cell,
)
from tool_eval_bench.application.leaderboard import (
    format_leaderboard_export as _format_export_payload,  # noqa: F401
)
from tool_eval_bench.web.live import LiveRunHub
from tool_eval_bench.web.routes import (
    _LEADERBOARD_WINDOW as _LEADERBOARD_WINDOW,
)
from tool_eval_bench.web.routes import (
    _MAX_DELETE_IDS as _MAX_DELETE_IDS,
)
from tool_eval_bench.web.routes import (
    ROUTES,
)
from tool_eval_bench.web.routes import (
    _build_comparison_payload as _build_comparison_payload,
)
from tool_eval_bench.web.security import SecurityHeaders, SessionGate

_STATIC_MIME_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "dom.js": "application/javascript; charset=utf-8",
    "state.js": "application/javascript; charset=utf-8",
    "components.js": "application/javascript; charset=utf-8",
    "runs_rail.js": "application/javascript; charset=utf-8",
    "inspector.js": "application/javascript; charset=utf-8",
    "leaderboard.js": "application/javascript; charset=utf-8",
    "compare.js": "application/javascript; charset=utf-8",
    "launcher.js": "application/javascript; charset=utf-8",
    "live.js": "application/javascript; charset=utf-8",
}


@contextlib.asynccontextmanager
async def _lifespan(app: Starlette) -> AsyncIterator[None]:
    hub: LiveRunHub = app.state.live_hub
    try:
        yield
    finally:
        tasks: list[asyncio.Task[Any]] = []
        for session in hub.active_sessions():
            task = session.task
            if task is not None and not task.done():
                if session.request_stop():
                    task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session in hub.active_sessions():
            hub.mark_interrupted(
                session.run_id, "server shutting down", persisted=session.persisted
            )


class _NonEventStreamGZipMiddleware:
    """Compress responses with gzip while bypassing SSE event streams."""

    def __init__(self, app: ASGIApp, minimum_size: int = 500) -> None:
        self.app = app
        self._gzip = GZipMiddleware(app, minimum_size=minimum_size)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope.get("path", "")
            accept = ""
            for key, value in scope.get("headers", ()):
                if key == b"accept":
                    accept = value.decode("latin-1").lower()
                    break
            if path.endswith("/events") or "text/event-stream" in accept:
                await self.app(scope, receive, send)
                return
        await self._gzip(scope, receive, send)


def build_starlette_app(
    *,
    token: str,
    output_dir: str | None = None,
    redact_url: bool = False,
    allowed_hosts: Iterable[str] | None = None,
) -> Starlette:
    """Construct the Starlette application serving static assets and JSON endpoints.

    Read-only endpoints are plain functions, which Starlette runs in a worker
    thread: their SQLite reads would otherwise stall the event loop that also
    drives web-launched benchmarks and skew their latency measurements.
    """
    app = Starlette(
        debug=False,
        routes=ROUTES,
        lifespan=_lifespan,
        # Outermost first: the gate's own 401 and 403 responses get the headers too.
        middleware=[
            Middleware(SecurityHeaders),
            Middleware(SessionGate, token=token, allowed_hosts=allowed_hosts),
            Middleware(_NonEventStreamGZipMiddleware, minimum_size=500),
        ],
    )
    app.state.output_dir = output_dir
    app.state.redact_url = redact_url
    app.state.live_hub = LiveRunHub()
    app.state.static_mime_types = _STATIC_MIME_TYPES
    app.state.leaderboard_window = _LEADERBOARD_WINDOW
    app.state.leaderboard_cache = {"lock": threading.Lock(), "key": None, "rows": None}
    return app
