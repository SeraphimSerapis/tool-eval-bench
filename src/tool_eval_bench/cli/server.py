"""Server discovery and detection helpers for the CLI.

Extracted from the monolithic ``cli/bench.py`` to separate the
network-touching detection code from scenario execution. All HTTP calls use
tight timeouts and are safe to call in environments without a running server.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from tool_eval_bench.cli.helpers import emit_event
from tool_eval_bench.utils.server_discovery import (
    DISCOVERY_PORTS as DISCOVERY_PORTS,
)
from tool_eval_bench.utils.server_discovery import (
    discover_local_server,
)
from tool_eval_bench.utils.urls import redact_url


async def _discover_async() -> tuple[str, str, str, int] | None:
    """Async probe loop for discover_server, preserving DISCOVERY_PORTS priority."""
    return await discover_local_server(
        ports=DISCOVERY_PORTS,
        client_factory=httpx.AsyncClient,
    )


def discover_server(
    *,
    headless: bool = False,
    console: Any = None,
    redact: bool = False,
) -> tuple[str, str] | None:
    """Probe localhost on common inference server ports.

    Returns ``(base_url, backend_hint)`` for the first port that answers
    ``GET /v1/models`` (or ``GET /models`` as fallback) with HTTP 200 and a
    JSON model list. Returns ``None`` if no server is found.

    The backend is identified from the server's response headers when
    possible, otherwise reported as an unidentified inference server.

    When *headless* is True, emits a JSONL event on stderr.
    Otherwise prints to console. *redact* (``--redact-url``) masks the host in
    the console line only: the JSONL event keeps the real URL because a
    consumer needs it to connect, as ``docs/artifacts.md`` documents.
    """
    result = asyncio.run(_discover_async())
    if result:
        base_url, backend, server_name, port = result
        if headless:
            emit_event(
                {
                    "event": "server_discovered",
                    "base_url": base_url,
                    "backend": backend,
                    "server_type": server_name,
                    "port": port,
                }
            )
        elif console:
            shown_url = redact_url(base_url) if redact else base_url
            console.print(
                f"  [bold green]✓[/] Auto-discovered [bold]{server_name}[/] at [cyan]{shown_url}[/]"
            )
        return base_url, backend
    return None
