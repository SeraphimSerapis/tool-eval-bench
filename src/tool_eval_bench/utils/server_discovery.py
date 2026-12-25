"""Local inference server discovery shared by CLI and web delivery layers.

All HTTP calls use tight timeouts and are safe to call when no server is
running. A listening port is not engine identity; unknown servers keep a
neutral label.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from tool_eval_bench.utils.metadata import backend_from_response

# Ports to scan on localhost. Order matters: first match wins.
DISCOVERY_PORTS: list[tuple[int, str, str]] = [
    # (port, backend_hint, human_label)
    (8000, "unknown", "inference server"),
    (8080, "unknown", "inference server"),  # vLLM, llama.cpp, or custom
    (8081, "unknown", "inference server"),  # common alt port
    (8082, "unknown", "inference server"),  # common alt port
    (30000, "unknown", "inference server"),
    (4000, "unknown", "inference server"),
    (3000, "unknown", "inference server"),
    (11434, "unknown", "inference server"),
    (5000, "unknown", "inference server"),
]


def detect_backend_from_response(resp: Any, port: int) -> tuple[str, str]:
    """Identify model ownership or headers; never infer an engine from its port."""
    return backend_from_response(resp) or ("unknown", "inference server")


def _is_model_listing(resp: httpx.Response) -> bool:
    """Whether a 200 body is a model list: a JSON object listing under ``data`` or ``models``.

    A dev server, dashboard, or proxy on a scanned port often answers any path
    with HTML or some other 200, and that is not an inference server.
    """
    try:
        body = resp.json()
    except ValueError:
        return False
    return isinstance(body, dict) and any(
        isinstance(body.get(key), list) for key in ("data", "models")
    )


async def _probe_port(client: httpx.AsyncClient, port: int) -> tuple[str, str, str, int] | None:
    """Probe one localhost port for an OpenAI-compatible model listing."""
    url = f"http://localhost:{port}"
    try:
        resp = await client.get(f"{url}/v1/models")
        if resp.status_code == 404:
            resp = await client.get(f"{url}/models")
        if resp.status_code == 200 and _is_model_listing(resp):
            backend, server_name = detect_backend_from_response(resp, port)
            return url, backend, server_name, port
    except httpx.HTTPError:
        # Refused, timed out, or not speaking HTTP at all: not a server.
        return None
    return None


async def discover_local_server(
    *,
    ports: Sequence[tuple[int, str, str]] | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> tuple[str, str, str, int] | None:
    """Probe localhost ports concurrently while preserving ``DISCOVERY_PORTS`` priority."""
    scan_ports = DISCOVERY_PORTS if ports is None else ports
    factory = httpx.AsyncClient if client_factory is None else client_factory
    async with factory(timeout=3.0) as client:
        tasks = [
            asyncio.create_task(_probe_port(client, port)) for port, _hint, _label in scan_ports
        ]
        try:
            for idx, task in enumerate(tasks):
                result = await task
                if result is not None:
                    rest = tasks[idx + 1 :]
                    for remaining in rest:
                        remaining.cancel()
                    if rest:
                        await asyncio.gather(*rest, return_exceptions=True)
                    return result
        finally:
            pending_tasks = [t for t in tasks if not t.done()]
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
    return None
