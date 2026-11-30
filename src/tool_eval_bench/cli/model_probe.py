"""Model discovery and inference-server readiness checks."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Mapping
from typing import Any, NoReturn

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.cli.helpers import emit_headless_error as _headless_error
from tool_eval_bench.domain.errors import (
    CONNECTION_FAILED,
    DETECTION_FAILED,
    HTTP_ERROR,
    INVALID_ARGUMENTS,
    INVALID_RESPONSE,
    NO_MODELS,
)
from tool_eval_bench.utils.model_discovery import (
    extract_model_entries,
    fetch_models_response,
    parse_model_listing,
)
from tool_eval_bench.utils.model_discovery import listed_model_ids as _listed_model_ids
from tool_eval_bench.utils.model_discovery import models_request as _models_request  # noqa: F401
from tool_eval_bench.utils.urls import redact_url as _redact_url
from tool_eval_bench.utils.urls import redact_urls as _redact_urls


def _emit_probe_event(payload: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload) + "\n")
    sys.stderr.flush()


def _fail_detect(
    console: Console,
    *,
    headless: bool,
    error_code: str,
    headless_msg: str,
    exit_code: int,
    heading: str | None = None,
    detail: str | None = None,
    shown_detail: str | None = None,
) -> NoReturn:
    if headless:
        _headless_error(error_code, headless_msg, exit_code=exit_code)
    if heading:
        console.print(f"[bold red]{escape(heading)}[/]")
    if detail:
        text = escape(shown_detail if shown_detail is not None else detail)
        console.print(f"\n[red]{text}[/]" if heading else f"[red]{text}[/]")
    sys.exit(exit_code)


def _detect_model(
    base_url: str,
    api_key: str | None,
    console: Console,
    *,
    display_url: str | None = None,
    headless: bool = False,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
    multiple_models_hint: str | None = None,
    show_body: bool = True,
) -> tuple[str, str]:
    """Query /v1/models and auto-select or let the user pick; returns ``(api_id, display_name)``."""
    import httpx

    show_url = display_url or base_url
    show_endpoint, _ = _models_request(show_url, None, wire_format)
    if not headless:
        console.print(f"[dim]  Querying {show_endpoint} …[/]", end=" ")

    async def _fetch() -> tuple[httpx.Response, bool]:
        result = await fetch_models_response(
            base_url, api_key, wire_format=wire_format, extra_headers=headers, timeout=10.0
        )
        return result.response, result.used_fallback

    try:
        resp, used_fallback = asyncio.run(_fetch())
        resp.raise_for_status()
    except httpx.ConnectError:
        msg = f"Could not connect to {show_url}. Is the server running?"
        _fail_detect(
            console,
            headless=headless,
            error_code=CONNECTION_FAILED,
            headless_msg=msg,
            exit_code=2,
            heading="✗ cannot connect",
            detail=msg,
        )
    except httpx.HTTPStatusError as exc:
        msg = f"Server returned {exc.response.status_code}. Check the URL and API key."
        _fail_detect(
            console,
            headless=headless,
            error_code=HTTP_ERROR,
            headless_msg=msg,
            exit_code=2,
            heading=f"✗ HTTP {exc.response.status_code}",
            detail=msg,
        )
    except Exception as exc:
        detail = _redact_urls(str(exc)) if show_url != base_url else str(exc)
        _fail_detect(
            console,
            headless=headless,
            error_code=DETECTION_FAILED,
            headless_msg=str(exc),
            exit_code=2,
            heading=f"✗ {detail}",
        )

    if used_fallback and not headless:
        console.print(
            "\n  [yellow]⚠ /v1/models returned 404, used /models fallback. Check your server configuration.[/]"
        )

    model_list: list[dict[str, Any]] | None = None
    problem: str | None = None
    try:
        data = resp.json()
    except ValueError:
        problem = "invalid JSON"
    else:
        if (model_list := extract_model_entries(data)) is None:
            problem = "a model list that is not a list of objects"

    if problem is not None:
        snippet = repr(resp.text[:200]) if show_body else "(withheld)"
        err = (
            f"Server returned {problem} from /v1/models (HTTP {resp.status_code}, "
            f"Content-Type: {resp.headers.get('Content-Type', 'unknown')}). Body snippet: {snippet}"
        )
        _fail_detect(
            console,
            headless=headless,
            error_code=INVALID_RESPONSE,
            headless_msg=err,
            exit_code=2,
            heading="✗ invalid response",
            detail=err,
            shown_detail=_redact_urls(err) if show_url != base_url else err,
        )

    models = [(m.id, m.display_name) for m in parse_model_listing({"data": model_list})]
    if not models:
        _fail_detect(
            console,
            headless=headless,
            error_code=NO_MODELS,
            headless_msg="The server returned an empty model list.",
            exit_code=3,
            heading="✗ no models found",
            detail="The server returned an empty model list.",
        )

    if len(models) == 1:
        api_id, display = models[0]
        if not headless:
            alias = f" [dim](alias: {api_id})[/]" if display != api_id else ""
            console.print(f"[bold green]✓[/] [bold]{display}[/]{alias}")
        return api_id, display

    if headless:
        if multiple_models_hint is not None:
            listed = ", ".join(m[0] for m in models)
            _headless_error(
                INVALID_ARGUMENTS,
                f"{show_url} serves {len(models)} models ({listed}); {multiple_models_hint}",
                exit_code=2,
            )
        api_id, display = models[0]
        _emit_probe_event(
            {
                "event": "model_auto_selected",
                "model": api_id,
                "display_name": display,
                "total_available": len(models),
                "available_models": [m[0] for m in models],
            }
        )
        return api_id, display

    console.print(f"[bold cyan]found {len(models)} models[/]\n")
    console.print("[bold]Available models:[/]")
    for i, (api_id, display) in enumerate(models, 1):
        alias = f" [dim](alias: {api_id})[/]" if display != api_id else ""
        console.print(f"  [bold cyan]{i}[/]) {display}{alias}")
    console.print()
    while True:
        try:
            idx = int(input(f"Select model [1-{len(models)}]: ").strip()) - 1
            if 0 <= idx < len(models):
                api_id, display = models[idx]
                console.print(f"\n[dim]  Selected:[/] [bold]{display}[/]\n")
                return api_id, display
        except (ValueError, EOFError):
            pass
        except KeyboardInterrupt:
            console.print("\n[bold red]Cancelled.[/]")
            sys.exit(1)
        console.print(f"[red]  Please enter a number between 1 and {len(models)}.[/]")


def probe_server_models(
    console: Console,
    base_url: str,
    api_key: str | None,
    *,
    display_url: str | None = None,
    headless: bool = False,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
) -> list[str]:
    """Verify the server's model listing and return discovered model IDs."""
    import httpx

    show_url = display_url or base_url

    async def _check() -> httpx.Response:
        res = await fetch_models_response(
            base_url,
            api_key,
            wire_format=wire_format,
            extra_headers=headers,
            timeout=10.0,
            fallback_on_404=False,
        )
        if not 300 <= res.response.status_code < 400:
            res.response.raise_for_status()
        return res.response

    try:
        resp = asyncio.run(_check())
    except Exception as exc:
        if headless:
            _emit_probe_event(
                {
                    "event": "probe_result",
                    "status": "failed",
                    "base_url": _redact_url(base_url),
                    "error": _redact_urls(str(exc)) or type(exc).__name__,
                }
            )
        else:
            detail = _redact_urls(str(exc)) if show_url != base_url else str(exc)
            console.print(
                f"[bold red]✗[/] Server at {escape(show_url)} is not ready: {escape(detail)}"
            )
        sys.exit(1)

    if 300 <= resp.status_code < 400:
        location = resp.headers.get("Location", "no Location header")
        _report_invalid_probe_response(
            console,
            f"Server at {base_url} answered the model listing with a redirect (HTTP {resp.status_code} to {location}).",
            base_url,
            show_url,
            headless=headless,
        )
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        ct = resp.headers.get("Content-Type", "unknown")
        _report_invalid_probe_response(
            console,
            f"Server at {base_url} answered the model listing with a body that is not a JSON object "
            f"(HTTP {resp.status_code}, Content-Type: {ct}). Body snippet: {resp.text[:200]!r}",
            base_url,
            show_url,
            headless=headless,
        )
    model_ids = _listed_model_ids(data)
    if headless:
        _emit_probe_event(
            {
                "event": "probe_result",
                "status": "ready",
                "base_url": _redact_url(base_url),
                "models": model_ids,
            }
        )
    else:
        console.print(f"[bold green]✓[/] Server at {escape(show_url)} is ready")
        if model_ids:
            console.print(f"  Models: {', '.join(escape(m) for m in model_ids)}")
    return model_ids


def _probe_server(
    console: Console,
    base_url: str,
    api_key: str | None,
    *,
    display_url: str | None = None,
    headless: bool = False,
    wire_format: str = "openai",
    headers: Mapping[str, str] | None = None,
) -> None:
    """Check if a server is reachable and responsive, then exit."""
    probe_server_models(
        console,
        base_url,
        api_key,
        display_url=display_url,
        headless=headless,
        wire_format=wire_format,
        headers=headers,
    )
    sys.exit(0)


def _report_invalid_probe_response(
    console: Console, message: str, base_url: str, show_url: str, *, headless: bool
) -> NoReturn:
    """Exit 2 with ``invalid_response`` for a model listing no wait will fix."""
    if headless:
        _emit_probe_event(
            {
                "event": "probe_result",
                "status": "failed",
                "base_url": _redact_url(base_url),
                "error_code": INVALID_RESPONSE,
                "error": _redact_urls(message),
            }
        )
    else:
        shown = _redact_urls(message) if show_url != base_url else message
        console.print("[bold red]✗ Invalid response[/]")
        console.print(f"[red]{escape(shown)}[/]")
    sys.exit(2)
