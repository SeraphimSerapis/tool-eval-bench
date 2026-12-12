"""Deterministic payload enrichment for mock tool handlers.

Adds realistic "noise" fields to mock responses — extra metadata, timestamps,
nested objects, and pagination markers that real APIs return. This tests whether
models can extract the relevant fields from noisy payloads.

All enrichment is deterministic (no randomness) so benchmarks stay reproducible.
Enrichment wraps *around* existing data — core fields stay identical so
evaluators continue to work unchanged.  A noise field is added only when the
scenario's payload does not already declare that key, so a fixture value is
never replaced or dropped.  Payload keys keep their original order, with the
noise fields appended after them.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import math
import re
from collections.abc import Iterator
from datetime import date, timedelta
from typing import Any

from tool_eval_bench.domain.tools import BENCHMARK_REFERENCE_DATE

_DEFAULT_NOISE_DATE = date.fromisoformat(BENCHMARK_REFERENCE_DATE)
_NOISE_REFERENCE_DATE: contextvars.ContextVar[date] = contextvars.ContextVar(
    "noise_reference_date", default=_DEFAULT_NOISE_DATE
)


@contextlib.contextmanager
def noise_reference_date(ref_date: str | date | None) -> Iterator[None]:
    """Bind the reference date used for synthetic timestamps in noise enrichment."""
    resolved = _DEFAULT_NOISE_DATE
    if isinstance(ref_date, date):
        resolved = ref_date
    elif isinstance(ref_date, str) and ref_date:
        try:
            resolved = date.fromisoformat(ref_date)
        except ValueError:
            resolved = _DEFAULT_NOISE_DATE
    token = _NOISE_REFERENCE_DATE.set(resolved)
    try:
        yield
    finally:
        _NOISE_REFERENCE_DATE.reset(token)


def _noise_date(offset_days: int = 0) -> str:
    """Return an ISO date relative to the active reference date."""
    try:
        return (_NOISE_REFERENCE_DATE.get() + timedelta(days=offset_days)).isoformat()
    except OverflowError:
        return (date.min if offset_days < 0 else date.max).isoformat()


def _noise_ym() -> str:
    """Return ``YYYY.MM`` for the active reference date."""
    d = _NOISE_REFERENCE_DATE.get()
    return f"{d.year:04d}.{d.month:02d}"


def _seed_from_payload(payload: dict[str, Any], salt: str = "") -> int:
    """Derive a deterministic integer seed from payload content.

    Produces different noise for different scenarios while remaining
    fully reproducible (same input → same noise).
    """
    # Use sorted string representation of payload + salt for stability
    key = f"{salt}:{sorted(payload.items())}"
    return int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest()[:8], 16)


def _seeded_id(prefix: str, seed: int) -> str:
    """Generate a deterministic hex ID from a seed."""
    return f"{prefix}{seed:08x}"


def _with_noise(payload: dict[str, Any], noise: dict[str, Any]) -> dict[str, Any]:
    """Append each noise field the payload does not already declare.

    Payload keys come first and in their original order, so the serialized
    result differs from the payload only by the appended fields.
    """
    return {**payload, **{key: value for key, value in noise.items() if key not in payload}}


def _with_results(
    payload: dict[str, Any], results: list[Any], noise: dict[str, Any]
) -> dict[str, Any]:
    """Rebuild a list-shaped response: ``results`` first, then the rest.

    Keeps every other top-level key the payload declared, ahead of the noise.
    """
    rest = {key: value for key, value in payload.items() if key != "results"}
    return _with_noise({"results": results, **rest}, noise)


def _as_number(value: Any, default: int | float = 0) -> int | float:
    """Return *value* when it is a finite real number (not a bool), otherwise *default*."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return default


def _optional_float(value: Any) -> float | None:
    """Parse a finite numeric value (excluding bools) to float, or return None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, str):
        try:
            parsed = float(value)
            return parsed if math.isfinite(parsed) else None
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Per-tool enrichment functions
# ---------------------------------------------------------------------------


def enrich_weather(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to weather responses."""
    seed = _seed_from_payload(payload, "weather")
    noise: dict[str, Any] = {
        "wind_speed_kmh": 14.2 + (seed % 20) / 10.0,
        "wind_direction": ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][seed % 8],
        "uv_index": max(1, seed % 6),
        "visibility_km": 9.8,
        "pressure_hpa": 1008 + seed % 20,
    }
    if "temperature" in payload:
        temp = _as_number(payload.get("temperature"), 0)
        noise["feels_like"] = temp - 2
        noise["dew_point"] = temp - 5
    noise.update(
        {
            "forecast_summary": "Conditions expected to remain similar for the next 6 hours.",
            "last_updated": f"{_noise_date()}T12:00:00Z",
            "data_source": "National Weather Service",
            "station_id": _seeded_id("WXSTN-", seed),
            "request_id": _seeded_id("req_wx_", seed),
        }
    )
    return _with_noise(payload, noise)


def enrich_search(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to web search responses."""
    seed = _seed_from_payload(payload, "search")
    raw_results = payload.get("results", [])
    results = raw_results if isinstance(raw_results, list) else []
    enriched_results = []
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            enriched_results.append(r)
            continue
        enriched_results.append(
            _with_noise(
                r,
                {
                    "url": f"https://example.com/result/{i + 1}",
                    "rank": i + 1,
                    "relevance_score": round(0.95 - i * 0.05, 2),
                    "published_date": _noise_date(-2),
                    "source_domain": "example.com",
                    "language": "en",
                },
            )
        )
    return _with_results(
        payload,
        enriched_results,
        {
            "total_results": 1200 + seed % 200,
            "page": 1,
            "per_page": 5,
            "query_time_ms": 30 + seed % 40,
            "source_engine": "web-index-v3",
            "cached": False,
            "safe_search": True,
            "related_queries": ["similar topic", "related question"],
            "request_id": _seeded_id("req_ws_", seed),
        },
    )


def enrich_file_search(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to file search responses."""
    raw_results = payload.get("results", [])
    results = raw_results if isinstance(raw_results, list) else []
    enriched_results = []
    for r in results:
        if not isinstance(r, dict):
            enriched_results.append(r)
            continue
        enriched_results.append(
            _with_noise(
                r,
                {
                    "size_bytes": 28_416,
                    "modified_at": f"{_noise_date(-5)}T09:22:11Z",
                    "created_at": f"{_noise_date(-38)}T14:00:00Z",
                    "owner": "system",
                    "path": f"/documents/{r.get('name', 'unknown')}",
                    "permissions": "read",
                    "content_type": "application/octet-stream",
                },
            )
        )
    return _with_results(
        payload,
        enriched_results,
        {
            "total_matches": len(results),
            "search_time_ms": 18,
            "index_version": f"idx-{_noise_ym()}",
            "request_id": "req_fs_3d4a8e2b",
        },
    )


def enrich_file_read(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to file read responses."""
    content = payload.get("content", "")
    return _with_noise(
        payload,
        {
            "encoding": "utf-8",
            "mime_type": "text/plain",
            "size_bytes": len(content.encode("utf-8")) if isinstance(content, str) else 0,
            "last_modified": f"{_noise_date(-5)}T09:22:11Z",
            "version": 3,
            "permissions": {"read": True, "write": False},
            "line_count": content.count("\n") + 1 if isinstance(content, str) else 0,
            "request_id": "req_rf_1b5c7d3e",
        },
    )


def enrich_email(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to email send responses."""
    today = _noise_date()
    return _with_noise(
        payload,
        {
            "timestamp": f"{today}T12:05:33Z",
            "thread_id": "thread_e9a1f4c2",
            "headers": {
                "X-Mailer": "tool-eval-bench/1.0",
                "Content-Type": "text/plain; charset=utf-8",
                "X-Priority": "3",
            },
            "delivery_status": "accepted",
            "queue_position": 0,
            "estimated_delivery": f"{today}T12:05:35Z",
            "request_id": "req_em_5f2a9c1d",
        },
    )


def enrich_calendar(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to calendar event responses."""
    today = _noise_date()
    return _with_noise(
        payload,
        {
            "calendar_id": "cal_primary",
            "created_at": f"{today}T12:00:00Z",
            "updated_at": f"{today}T12:00:00Z",
            "organizer": {"email": "user@company.com", "display_name": "Current User"},
            "reminders": {"use_default": True, "overrides": []},
            "conference_link": None,
            "visibility": "default",
            "color_id": "7",
            "recurrence": None,
            "request_id": "req_ce_4a1d8b3f",
        },
    )


_NON_ENGINEERING_ROLE_RE = re.compile(
    r"\b(?:cfo|ceo|cto|coo|finance|product|marketing|sales|hr|legal|operations|ops|admin|executive|security|partner|vendor|external)\b",
    re.IGNORECASE,
)


def enrich_contacts(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to contact lookup responses.

    A contact that already declares a ``role`` (e.g. ``manager``) keeps it as
    the canonical representation: stamping a generic ``title: "Team Member"``
    on top would contradict that role, so the noise layer only adds the title
    when the contact declares neither a role nor a title. Likewise, external
    contacts and non-engineering roles are not stamped with
    ``department: "Engineering"``.
    """
    raw_results = payload.get("results", [])
    results = raw_results if isinstance(raw_results, list) else []
    enriched_results = []
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            enriched_results.append(r)
            continue
        email = str(r.get("email", "")).strip().lower()
        role_text = f"{r.get('role', '')} {r.get('title', '')}".strip()
        is_external = "@" in email and not email.endswith(("@company.com", "@acme.io", "@firma.de"))
        noise_fields: dict[str, Any] = {
            "id": f"contact_{1000 + i}",
            "phone": "+1-555-0100",
            "last_contacted": f"{_noise_date(-2)}T15:30:00Z",
            "notes": "",
            "source": "directory",
        }
        if not is_external and not _NON_ENGINEERING_ROLE_RE.search(role_text):
            noise_fields["department"] = "Engineering"
        if not is_external and "role" not in r and "title" not in r:
            noise_fields["title"] = "Team Member"
        enriched_results.append(_with_noise(r, noise_fields))
    return _with_results(
        payload,
        enriched_results,
        {
            "total_contacts": len(results),
            "directory_version": _noise_ym(),
            "request_id": "req_ct_6e3b2a1c",
        },
    )


def enrich_stock(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to stock price responses."""
    raw_price = payload["price"] if "price" in payload else payload.get("price_usd")
    price = _as_number(raw_price, 0)
    # Derive previous close from the declared change when present so the
    # fixture's change/change_percent/previous_close fields stay coherent
    # (change = price - previous_close). Fall back to the historical
    # price - 1.23 offset for fixtures that don't declare a change field.
    change_val = _optional_float(payload.get("change"))
    previous_close = (
        round(price - change_val, 2) if change_val is not None else round(price - 1.23, 2)
    )
    return _with_noise(
        payload,
        {
            "timestamp": f"{_noise_date()}T16:00:00Z",
            "exchange": "NASDAQ",
            "volume": 52_314_800,
            "market_cap": "2.89T",
            "pe_ratio": 28.4,
            "day_high": round(price * 1.012, 2),
            "day_low": round(price * 0.988, 2),
            "week_52_high": round(price * 1.25, 2),
            "week_52_low": round(price * 0.72, 2),
            "previous_close": previous_close,
            "after_hours": None,
            "request_id": "req_sp_8c1d4e2a",
        },
    )


def enrich_translation(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to translation responses."""
    text = payload.get("translated", "")
    return _with_noise(
        payload,
        {
            "source_detected": "en",
            "confidence": 0.98,
            "alternatives": [],
            "word_count": len(text.split()) if isinstance(text, str) else 0,
            "character_count": len(text) if isinstance(text, str) else 0,
            "api_version": "v3.1",
            "model": "nmt-2026",
            "request_id": "req_tr_2b7a5d1e",
        },
    )


def enrich_code_execution(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to code execution responses."""
    return _with_noise(
        payload,
        {
            "execution_time_ms": 12,
            "memory_used_kb": 2048,
            "sandbox_id": "sandbox_f3a1c9d2",
            "runtime_version": "3.11.8",
            "cpu_time_ms": 8,
            "wall_time_ms": 14,
            "request_id": "req_rc_9d3f1a2c",
        },
    )


def enrich_reminder(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to reminder responses."""
    return _with_noise(
        payload,
        {
            "created_at": f"{_noise_date()}T12:00:00Z",
            "notification_channels": ["push", "email"],
            "repeat": None,
            "priority": "normal",
            "request_id": "req_rm_4c2a1d3b",
        },
    )


def enrich_generic_error(payload: dict[str, Any]) -> dict[str, Any]:
    """Add realistic metadata to error responses.

    A scenario that names its own ``error_code`` keeps it: a room race is
    ``ROOM_TAKEN``, not a generic request failure, and the code is what a model
    reads to decide whether retrying makes sense. Callers that genuinely mean
    an unavailable tool declare ``error_code="ERR_TOOL_UNAVAILABLE"`` explicitly.
    """
    seed = _seed_from_payload(payload, "error")
    code = str(payload.get("error_code") or "ERR_REQUEST_FAILED")
    enriched = _with_noise(
        payload,
        {
            "error_code": code,
            "timestamp": f"{_noise_date()}T12:00:00Z",
            "trace_id": _seeded_id("trace_", seed),
            "documentation_url": f"https://docs.example.com/errors/{code}",
            "request_id": _seeded_id("req_err_", seed),
        },
    )
    # A missing or empty code still gets the generic one, in the same position.
    enriched["error_code"] = code
    return enriched


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_ENRICHERS: dict[str, Any] = {
    "get_weather": enrich_weather,
    "web_search": enrich_search,
    "search_files": enrich_file_search,
    "read_file": enrich_file_read,
    "send_email": enrich_email,
    "create_calendar_event": enrich_calendar,
    "get_contacts": enrich_contacts,
    "get_stock_price": enrich_stock,
    "translate_text": enrich_translation,
    "run_code": enrich_code_execution,
    "set_reminder": enrich_reminder,
    "calculator": lambda p: p,  # calculator results are already minimal by design
}


def enrich_payload(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Apply deterministic payload enrichment for a given tool.

    Wraps the original payload with realistic extra fields.
    If the payload contains an "error" key, enriches it with error metadata instead.
    Unknown tools get the payload returned as-is.
    """
    if not isinstance(payload, dict):
        return payload

    if "error" in payload:
        return enrich_generic_error(payload)

    enricher = _ENRICHERS.get(tool_name)
    if enricher is not None:
        return enricher(payload)

    return payload
