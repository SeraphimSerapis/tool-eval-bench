"""Best-effort inference engine identification and declarative HTTP metadata probes."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any

import httpx

from tool_eval_bench.domain.engines import (
    FLARE,
    HALOGEN,
    LITELLM,
    LLAMACPP,
    METRICS_IDENTITY_ORDER,
    NINFER,
    RAPID_MLX,
    SGLANG,
    SPLASH,
    STRATA,
    TABBYAPI,
    TANDEMLLM,
    TENSORFOLD,
    VLLM,
    IdentitySource,
    engine_profile,
    engine_profile_by_declared_name,
)
from tool_eval_bench.utils.headers import bearer_auth_headers
from tool_eval_bench.utils.model_discovery import (
    extract_context_window,
    extract_tensorfold_context_length,
    model_listing_data,
    select_model_entry,
)
from tool_eval_bench.utils.prometheus import metric_series
from tool_eval_bench.utils.quantization import guess_quantization, llamacpp_quantization
from tool_eval_bench.utils.urls import metrics_request_target
from tool_eval_bench.utils.urls import models_url as _models_url
from tool_eval_bench.utils.urls import root_endpoint_url as _root_endpoint_url

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT: float = 5  # seconds — tight timeout for engine probes
# A host that accepts the connection and then never answers fails every probe
# by timeout, so it would otherwise cost _PROBE_TIMEOUT per rung. One timeout
# alone is not that: llama-server answers /metrics through its task queue,
# which waits behind a decode step, while /props and /models answer at once.
# Two in a row with no answer between them is.
_TIMEOUTS_BEFORE_UNREACHABLE = 2


class _ProbeCircuitState(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    OPEN = "open"


class _ProbeOutcomeKind(Enum):
    RESPONSE = "response"
    TIMED_OUT = "timed_out"
    UNREACHABLE = "unreachable"
    HTTP_FAILED = "http_failed"


@dataclass(frozen=True, slots=True)
class _ProbeOutcome:
    kind: _ProbeOutcomeKind
    response: httpx.Response | None = None


class ProbeOutcomeCache:
    """Loop-agnostic cache of probe outcomes and breaker state for one endpoint.

    Stores ``(url, Authorization)`` outcomes and circuit-breaker state without
    retaining an ``httpx.AsyncClient`` or asyncio primitive, so callers can
    share results across separate ``asyncio.run()`` calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._circuit = _ProbeCircuitState.HEALTHY
        self._consecutive_timeouts = 0
        self._outcomes: dict[tuple[str, str | None], _ProbeOutcome] = {}

    @property
    def circuit_state(self) -> _ProbeCircuitState:
        with self._lock:
            return self._circuit

    @property
    def unreachable(self) -> bool:
        with self._lock:
            return self._circuit is _ProbeCircuitState.OPEN

    def outcome(self, url: str, *, headers: Mapping[str, str]) -> _ProbeOutcome | None:
        key = (url, headers.get("Authorization"))
        with self._lock:
            return self._outcomes.get(key)

    def seed_response(
        self,
        url: str,
        response: httpx.Response,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Record an already-fetched HTTP response for reuse by later probes."""
        key = (url, headers.get("Authorization") if headers else None)
        with self._lock:
            self._outcomes[key] = _ProbeOutcome(_ProbeOutcomeKind.RESPONSE, response)
            if self._circuit is not _ProbeCircuitState.OPEN:
                self._consecutive_timeouts = 0
                self._circuit = _ProbeCircuitState.HEALTHY

    def _cached_or_open_outcome(self, key: tuple[str, str | None]) -> _ProbeOutcome | None:
        with self._lock:
            cached = self._outcomes.get(key)
            if cached is not None:
                return cached
            if self._circuit is _ProbeCircuitState.OPEN:
                return _ProbeOutcome(_ProbeOutcomeKind.UNREACHABLE)
            return None

    def _record_outcome(
        self, key: tuple[str, str | None], outcome: _ProbeOutcome
    ) -> tuple[bool, int]:
        with self._lock:
            self._outcomes[key] = outcome
            if self._circuit is _ProbeCircuitState.OPEN:
                return False, self._consecutive_timeouts
            if outcome.kind is _ProbeOutcomeKind.UNREACHABLE:
                self._circuit = _ProbeCircuitState.OPEN
                return False, self._consecutive_timeouts
            if outcome.kind is _ProbeOutcomeKind.TIMED_OUT:
                self._consecutive_timeouts += 1
                if self._consecutive_timeouts >= _TIMEOUTS_BEFORE_UNREACHABLE:
                    self._circuit = _ProbeCircuitState.OPEN
                    return True, self._consecutive_timeouts
                self._circuit = _ProbeCircuitState.DEGRADED
                return False, self._consecutive_timeouts
            if outcome.kind is _ProbeOutcomeKind.RESPONSE:
                self._consecutive_timeouts = 0
                self._circuit = _ProbeCircuitState.HEALTHY
            return False, self._consecutive_timeouts


class ProbeSession:
    """One connection pool shared across an endpoint's probes.

    Memoizes probe outcomes by ``(url, Authorization)`` so a keyless refusal
    never answers a keyed request, and latches the circuit breaker ``OPEN`` on
    connect failures or ``_TIMEOUTS_BEFORE_UNREACHABLE`` consecutive timeouts.
    """

    def __init__(
        self,
        client: Any,
        purpose: str = "metadata",
        *,
        timeout: float | None = None,
        log: logging.Logger | None = None,
        cache: ProbeOutcomeCache | None = None,
    ) -> None:
        self.client = client
        self.purpose = purpose
        self.timeout = _PROBE_TIMEOUT if timeout is None else timeout
        self.log = logger if log is None else log
        self._cache = ProbeOutcomeCache() if cache is None else cache

    @property
    def circuit_state(self) -> _ProbeCircuitState:
        return self._cache.circuit_state

    @property
    def unreachable(self) -> bool:
        return self._cache.unreachable

    def outcome(self, url: str, *, headers: Mapping[str, str]) -> _ProbeOutcome | None:
        return self._cache.outcome(url, headers=headers)

    def _cached_or_open_outcome(self, key: tuple[str, str | None]) -> _ProbeOutcome | None:
        return self._cache._cached_or_open_outcome(key)

    def _record_outcome(
        self, key: tuple[str, str | None], outcome: _ProbeOutcome
    ) -> tuple[bool, int]:
        return self._cache._record_outcome(key, outcome)


@asynccontextmanager
async def _probe_session(
    session: ProbeSession | None,
    purpose: str = "metadata",
    *,
    timeout: float | None = None,
    log: logging.Logger | None = None,
    cache: ProbeOutcomeCache | None = None,
) -> AsyncIterator[ProbeSession]:
    """Yield *session*, or open a short-lived one for a standalone probe."""
    if session is not None:
        yield session
        return
    effective_timeout = _PROBE_TIMEOUT if timeout is None else timeout
    async with httpx.AsyncClient(timeout=effective_timeout) as client:
        yield ProbeSession(client, purpose, timeout=effective_timeout, log=log, cache=cache)


async def _probe_get_outcome(
    session: ProbeSession, url: str, *, headers: dict[str, str], what: str
) -> _ProbeOutcome:
    """GET *url*, classifying failures into an explicit ``_ProbeOutcome``."""
    key = (url, headers.get("Authorization"))
    cached = session._cached_or_open_outcome(key)
    if cached is not None:
        return cached
    try:
        # httpx's timeout bounds each read, not the response: a server that
        # sends headers and then trickles its body would never trip it.
        async with asyncio.timeout(session.timeout):
            resp = await session.client.get(url, headers=headers)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        outcome = _ProbeOutcome(_ProbeOutcomeKind.UNREACHABLE)
        session.log.debug("%s probe failed, endpoint unreachable: %s", what, exc)
    # Before OSError, which the builtin TimeoutError subclasses.
    except (httpx.TimeoutException, TimeoutError) as exc:
        outcome = _ProbeOutcome(_ProbeOutcomeKind.TIMED_OUT)
        session.log.debug("%s probe timed out: %r", what, exc)
    except OSError as exc:
        outcome = _ProbeOutcome(_ProbeOutcomeKind.UNREACHABLE)
        session.log.debug("%s probe failed, endpoint unreachable: %s", what, exc)
    except httpx.HTTPError as exc:
        outcome = _ProbeOutcome(_ProbeOutcomeKind.HTTP_FAILED)
        session.log.debug("%s probe failed: %s", what, exc)
    else:
        outcome = _ProbeOutcome(_ProbeOutcomeKind.RESPONSE, resp)
    opened_by_timeout, timeout_count = session._record_outcome(key, outcome)
    if opened_by_timeout:
        # INFO, not WARNING: outside --json the CLI configures no logging,
        # so a warning would print as bare text in the middle of Rich output.
        session.log.info(
            "The server did not answer %d probes in a row within %s s; "
            "skipping the remaining %s probes",
            timeout_count,
            session.timeout,
            session.purpose,
        )
    return outcome


async def _probe_get(
    session: ProbeSession, url: str, *, headers: dict[str, str], what: str
) -> httpx.Response | None:
    """GET *url*, returning ``None`` rather than raising on any failure."""
    return (await _probe_get_outcome(session, url, headers=headers, what=what)).response


async def probe_json(
    session: ProbeSession, url: str, *, headers: dict[str, str], what: str
) -> dict[str, Any] | None:
    """GET *url* and return its body only when it is a 200 JSON object."""
    resp = await _probe_get(session, url, headers=headers, what=what)
    if resp is None or resp.status_code != 200:
        return None
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


def _positive_int(value: Any) -> int | None:
    """Return *value* when it is a real positive int; bools and strings do not count."""
    return value if type(value) is int and value > 0 else None


def _props_capacity(props: dict[str, Any]) -> dict[str, Any]:
    """Read the context window and slot count from a llama-server-shaped /props."""
    result: dict[str, Any] = {}
    settings = props.get("default_generation_settings")
    window = _positive_int(settings.get("n_ctx")) if isinstance(settings, dict) else None
    if window:
        result["max_model_len"] = window
    slots = _positive_int(props.get("total_slots"))
    if slots:
        result["slot_count"] = slots
    return result


# ---------------------------------------------------------------------------
# Engine identity extraction
# ---------------------------------------------------------------------------


def detect_backend_from_metrics(text: str) -> tuple[str, str] | None:
    """Identify the backend from its Prometheus ``/metrics`` namespace."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    for profile in METRICS_IDENTITY_ORDER:
        for prefix in profile.metrics_prefixes:
            if any(line.startswith(prefix) for line in lines):
                return profile.identity
    return None


# Endpoint-specific identity fields, as a key path into the JSON body. Every
# probed response is also checked for model ownership and its Server header.
_DECLARED_FIELDS: dict[str, tuple[IdentitySource, tuple[str, ...]]] = {
    "/health": ("service", ("service",)),
    "/.well-known/serviceinfo": ("software", ("software", "name")),
    "/props": ("build_info", ("build_info",)),
}


def _declared(source: IdentitySource, value: Any) -> tuple[str, str] | None:
    """Look up the server *value* names; see ``engine_profile_by_declared_name``."""
    profile = engine_profile_by_declared_name(source, value)
    return profile.identity if profile is not None else None


def backend_from_models(body: Any) -> tuple[str, str] | None:
    """Read a distinctive model owner without guessing from its model ID."""
    data = body.get("data") if isinstance(body, dict) else None
    if isinstance(data, list):
        for entry in data:
            if not isinstance(entry, dict):
                continue
            owner = _declared("owned_by", entry.get("owned_by"))
            if owner:
                return owner
            if isinstance(entry.get("flare"), dict):
                return FLARE.identity
    return None


def backend_from_response(resp: Any) -> tuple[str, str] | None:
    """Read declared model ownership or an identifying Server header."""
    try:
        owner = backend_from_models(resp.json())
    except (AttributeError, ValueError, RecursionError):
        owner = None
    return owner or _declared("server", resp.headers.get("server"))


def _endpoint_identity(path: str, resp: Any) -> tuple[str, str] | None:
    """Return the identity a 200 response from *path* declares, if any."""
    if resp is None or resp.status_code != 200:
        return None
    declared = backend_from_response(resp)
    if declared or path not in _DECLARED_FIELDS:
        return declared
    source, keys = _DECLARED_FIELDS[path]
    try:
        value: Any = resp.json()
    except (ValueError, RecursionError):
        return None
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return _declared(source, value)


async def _probe_declared_identity(
    base_url: str, api_key: str | None, *, session: ProbeSession
) -> tuple[str, str] | None:
    """Ask each endpoint where a server may name itself, in a fixed order."""
    for path in ("/v1/models", *_DECLARED_FIELDS):
        resp = await _probe_get(
            session,
            _root_endpoint_url(base_url, path),
            headers=bearer_auth_headers(api_key),
            what=f"identity {path}",
        )
        identity = _endpoint_identity(path, resp)
        if identity:
            return identity
    return None


# ---------------------------------------------------------------------------
# Declarative JSON engine probes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _JsonProbeStep:
    """One endpoint read and body extractor inside an engine metadata probe."""

    path: str
    what: str
    extract: Callable[[dict[str, Any]], dict[str, Any]]
    stop_if_key_present: str | None = None
    use_models_url: bool = False


@dataclass(frozen=True, slots=True)
class _DeclarativeEngineProbe:
    """Declarative JSON probe specification for one inference engine."""

    display_name: str
    steps: tuple[_JsonProbeStep, ...]
    require_match: bool = False


def _extract_vllm_version(body: dict[str, Any]) -> dict[str, Any]:
    version = body.get("version")
    if isinstance(version, str) and version.strip():
        return {"engine_version": version.strip()}
    return {}


def _extract_tensorfold_health(body: dict[str, Any]) -> dict[str, Any]:
    extracted: dict[str, Any] = {}
    window = extract_tensorfold_context_length(body)
    if window is not None:
        extracted["max_model_len"] = window
    streams = body.get("streams")
    slots = _positive_int(streams.get("max")) if isinstance(streams, dict) else None
    if slots:
        extracted["slot_count"] = slots
    return extracted


def _extract_strata_props(body: dict[str, Any]) -> dict[str, Any]:
    extracted: dict[str, Any] = {}
    build = body.get("build_info")
    parts = build.split(maxsplit=1) if isinstance(build, str) else []
    if len(parts) == 2 and parts[0].lower() == "strata":
        extracted["engine_version"] = parts[1].strip()
    extracted.update(_props_capacity(body))
    return extracted


def _extract_strata_health(body: dict[str, Any]) -> dict[str, Any]:
    window = _positive_int(body.get("max_context"))
    return {"max_model_len": window} if window else {}


def _extract_tabby_model(body: dict[str, Any]) -> dict[str, Any]:
    model_id = body.get("id")
    if isinstance(model_id, str) and model_id.strip():
        return {"server_model_id": model_id, "server_model_root": None}
    return {}


def _extract_tandem_health(body: dict[str, Any]) -> dict[str, Any]:
    version = body.get("version")
    if isinstance(version, str) and version.strip():
        return {"engine_version": version.strip()}
    return {}


def _extract_splash_status(body: dict[str, Any]) -> dict[str, Any]:
    frontend = body.get("frontend")
    slots = (
        _positive_int(frontend.get("preparation_capacity")) if isinstance(frontend, dict) else None
    )
    return {"slot_count": slots} if slots else {}


_ENGINE_PROBE_SPECS: dict[str, _DeclarativeEngineProbe] = {
    VLLM.key: _DeclarativeEngineProbe(
        display_name=VLLM.display_name,
        require_match=True,
        steps=(_JsonProbeStep("/version", "vLLM /version", _extract_vllm_version),),
    ),
    TENSORFOLD.key: _DeclarativeEngineProbe(
        display_name=TENSORFOLD.display_name,
        steps=(_JsonProbeStep("/health", "TensorFold /health", _extract_tensorfold_health),),
    ),
    STRATA.key: _DeclarativeEngineProbe(
        display_name=STRATA.display_name,
        steps=(
            _JsonProbeStep(
                "/props",
                "Strata /props",
                _extract_strata_props,
                stop_if_key_present="max_model_len",
            ),
            _JsonProbeStep("/health", "Strata /health", _extract_strata_health),
        ),
    ),
    TABBYAPI.key: _DeclarativeEngineProbe(
        display_name=TABBYAPI.display_name,
        steps=(
            _JsonProbeStep("/v1/model", "TabbyAPI /v1/model", _extract_tabby_model),
            _JsonProbeStep("/props", "TabbyAPI /props", _props_capacity),
        ),
    ),
    TANDEMLLM.key: _DeclarativeEngineProbe(
        display_name=TANDEMLLM.display_name,
        steps=(_JsonProbeStep("/health", "TandemLLM /health", _extract_tandem_health),),
    ),
    SPLASH.key: _DeclarativeEngineProbe(
        display_name=SPLASH.display_name,
        steps=(_JsonProbeStep("/status", "Splash /status", _extract_splash_status),),
    ),
}


async def _run_declarative_probe(
    spec: _DeclarativeEngineProbe,
    base_url: str,
    api_key: str | None,
    *,
    session: ProbeSession,
) -> dict[str, Any]:
    headers = bearer_auth_headers(api_key)
    extracted: dict[str, Any] = {}
    matched = False
    for step in spec.steps:
        url = (
            _models_url(base_url)
            if step.use_models_url
            else _root_endpoint_url(base_url, step.path)
        )
        body = await probe_json(session, url, headers=headers, what=step.what)
        if body is None:
            continue
        fields = step.extract(body)
        if fields:
            matched = True
            extracted.update(fields)
            if step.stop_if_key_present and step.stop_if_key_present in extracted:
                break
    if spec.require_match and not matched:
        return {}
    return {"engine_name": spec.display_name, **extracted}


async def _probe_models(
    base_url: str,
    api_key: str | None,
    *,
    model: str | None = None,
    session: ProbeSession | None = None,
    timeout: float | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Probe /v1/models for the metadata of *model*; see ``select_model_entry``."""
    probe: dict[str, Any] = {}
    async with _probe_session(session, timeout=timeout, log=log) as active:
        resp = await _probe_get(
            active, _models_url(base_url), headers=bearer_auth_headers(api_key), what="models"
        )
    if resp is None or resp.status_code != 200:
        return probe
    try:
        body = resp.json()
    except (ValueError, RecursionError) as exc:
        (log or logger).debug("models probe returned non-JSON: %s", exc)
        return probe
    identity = backend_from_response(resp)
    if identity:
        probe["engine_name"] = identity[1]
    data = model_listing_data(body)
    if data:
        first = data[0] if isinstance(data[0], dict) else {}
        entry = select_model_entry(data, model)
        first_owner = first.get("owned_by")
        entry_owner = entry.get("owned_by") if entry is not None else None
        if isinstance(first_owner, str) and first_owner.strip():
            probe["owned_by"] = first_owner
        elif isinstance(entry_owner, str) and entry_owner.strip():
            probe["owned_by"] = entry_owner
        else:
            probe["owned_by"] = first_owner
        if entry is not None:
            raw_id = entry.get("id")
            raw_root = entry.get("root")
            probe["server_model_id"] = raw_id if isinstance(raw_id, str) else None
            probe["server_model_root"] = raw_root if isinstance(raw_root, str) else None
            if (detected := extract_context_window(entry)) is not None:
                probe["max_model_len"] = detected[0]
    return probe


async def _probe_vllm_version(
    base_url: str,
    api_key: str | None,
    *,
    session: ProbeSession | None = None,
    timeout: float | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Probe /version (vLLM-specific endpoint)."""
    async with _probe_session(session, timeout=timeout, log=log) as active:
        return await _run_declarative_probe(
            _ENGINE_PROBE_SPECS[VLLM.key], base_url, api_key, session=active
        )


async def _probe_props(
    base_url: str,
    api_key: str | None = None,
    *,
    session: ProbeSession | None = None,
    timeout: float | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Read llama.cpp build, capacity and file type from ``/props``, then ``/health``."""
    async with _probe_session(session, timeout=timeout, log=log) as active:
        for path in ("/props", "/health"):
            resp = await _probe_get(
                active,
                _root_endpoint_url(base_url, path),
                headers=bearer_auth_headers(api_key),
                what=path,
            )
            if resp is None or resp.status_code != 200:
                continue
            try:
                body = resp.json()
            except (ValueError, RecursionError):
                continue
            if not isinstance(body, dict):
                continue
            identity = _endpoint_identity(path, resp) or _declared(
                "build_info", body.get("build_info")
            )
            if identity and identity != LLAMACPP.identity:
                continue
            raw_build = body.get("build_info")
            build_info = raw_build.strip() if isinstance(raw_build, str) else ""
            has_build = bool(build_info)
            has_build_number = type(body.get("build_number")) is int
            has_props = (
                isinstance(body.get("default_generation_settings"), dict)
                and type(body.get("total_slots")) is int
                and body["total_slots"] > 0
            )
            if identity != LLAMACPP.identity and not (has_build or has_build_number or has_props):
                continue
            result: dict[str, Any] = {"engine_name": LLAMACPP.display_name}
            if has_build:
                result["engine_version"] = build_info
            elif has_build_number:
                result["engine_version"] = f"b{body['build_number']}"
            result.update(_props_capacity(body))
            quantization = llamacpp_quantization(body.get("model_ftype"))
            if quantization:
                result["quantization"] = quantization
            return result
    return {}


async def probe_llamacpp_model_path(
    base_url: str,
    api_key: str | None = None,
    *,
    probe_cache: ProbeOutcomeCache | None = None,
    session: ProbeSession | None = None,
    timeout: float = 3.0,
) -> str | None:
    """Best-effort read of llama.cpp ``/props.model_path`` (the loaded GGUF)."""
    async with _probe_session(session, timeout=timeout, cache=probe_cache) as active:
        body = await probe_json(
            active,
            _root_endpoint_url(base_url, "/props"),
            headers=bearer_auth_headers(api_key),
            what="/props",
        )
    if body is None:
        return None
    path = body.get("model_path")
    if not path:
        settings = body.get("default_generation_settings")
        if isinstance(settings, dict):
            path = settings.get("model")
    return path if isinstance(path, str) and path else None


async def _probe_litellm(
    base_url: str,
    api_key: str | None,
    *,
    session: ProbeSession | None = None,
    timeout: float | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Detect LiteLLM from response headers or /health."""
    async with _probe_session(session, timeout=timeout, log=log) as active:
        resp = await _probe_get(
            active,
            _root_endpoint_url(base_url, "/health"),
            headers=bearer_auth_headers(api_key),
            what="LiteLLM /health",
        )
    if resp is None:
        return {}
    version = resp.headers.get("x-litellm-version")
    if isinstance(version, str) and version.strip():
        return {"engine_name": LITELLM.display_name, "engine_version": version.strip()}
    if resp.status_code != 200:
        return {}
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        return {}
    body_version = body.get("litellm_version") if isinstance(body, dict) else None
    if isinstance(body_version, str) and body_version.strip():
        return {"engine_name": LITELLM.display_name, "engine_version": body_version.strip()}
    return {}


async def _probe_flare(
    base_url: str,
    api_key: str | None,
    *,
    model: str | None = None,
    session: ProbeSession,
) -> dict[str, Any]:
    """Read Flare's concurrency limit from the memoized ``/v1/models`` card."""
    result: dict[str, Any] = {"engine_name": FLARE.display_name}
    body = await probe_json(
        session,
        _models_url(base_url),
        headers=bearer_auth_headers(api_key),
        what="Flare /v1/models",
    )
    entry = select_model_entry(model_listing_data(body), model)
    flare = entry.get("flare") if entry is not None else None
    slots = _positive_int(flare.get("max_concurrency")) if isinstance(flare, dict) else None
    if slots:
        result["slot_count"] = slots
    return result


async def _probe_rapid_mlx(
    base_url: str, api_key: str | None, *, session: ProbeSession
) -> dict[str, Any]:
    """Read Rapid-MLX's version from the ``rapid_mlx_build_info`` metric."""
    result: dict[str, Any] = {"engine_name": RAPID_MLX.display_name}
    url, headers = metrics_request_target(base_url, None, api_key)
    resp = await _probe_get(session, url, headers=headers, what="Rapid-MLX /metrics")
    if resp is not None and resp.status_code == 200:
        for labels, _ in metric_series(resp.text, "rapid_mlx_build_info"):
            if labels.get("version"):
                result["engine_version"] = labels["version"]
    return result


async def _identify_unlabelled(
    base_url: str, api_key: str | None, *, session: ProbeSession
) -> tuple[str | None, str | None]:
    """Choose the metadata probe for a server the caller did not label."""
    auth_headers = bearer_auth_headers(api_key)
    vllm_url = _root_endpoint_url(base_url, _ENGINE_PROBE_SPECS[VLLM.key].steps[0].path)
    health_url = _root_endpoint_url(base_url, "/health")
    # Only fan out once reachability is established (e.g. /v1/models responded),
    # keeping degraded single-timeout probes sequential for the breaker.
    if session.circuit_state is _ProbeCircuitState.HEALTHY:
        await asyncio.gather(
            _probe_get_outcome(session, vllm_url, headers=auth_headers, what="vLLM /version"),
            _probe_get_outcome(session, health_url, headers=auth_headers, what="LiteLLM /health"),
        )
    if await _probe_vllm_version(base_url, api_key, session=session):
        return VLLM.identity
    if await _probe_litellm(base_url, api_key, session=session):
        return LITELLM.identity
    for path in ("/v1/models", "/health"):
        resp = await _probe_get(
            session,
            _root_endpoint_url(base_url, path),
            headers=auth_headers,
            what=f"identity {path}",
        )
        identity = _endpoint_identity(path, resp)
        if identity:
            return identity
    if session.unreachable:
        return (None, None)
    remaining_paths = tuple(path for path in _DECLARED_FIELDS if path != "/health")
    if session.circuit_state is _ProbeCircuitState.HEALTHY:
        await asyncio.gather(
            *(
                _probe_get_outcome(
                    session,
                    _root_endpoint_url(base_url, path),
                    headers=auth_headers,
                    what=f"identity {path}",
                )
                for path in remaining_paths
            )
        )
    identity = await _probe_declared_identity(base_url, api_key, session=session)
    return identity if identity is not None else (None, None)


async def probe_backend_hint(
    base_url: str,
    api_key: str | None = None,
    *,
    timeout: float | None = None,
    log: logging.Logger | None = None,
    probe_cache: ProbeOutcomeCache | None = None,
) -> tuple[str, str] | None:
    """Best-effort identification of an arbitrary inference server."""
    async with _probe_session(
        None, "backend detection", timeout=timeout, log=log, cache=probe_cache
    ) as active:
        auth_headers = bearer_auth_headers(api_key)
        metrics_url, metrics_headers = metrics_request_target(base_url, None, api_key)
        vllm_url = _root_endpoint_url(base_url, _ENGINE_PROBE_SPECS[VLLM.key].steps[0].path)
        models_url = _root_endpoint_url(base_url, "/v1/models")

        cached_models = active.outcome(models_url, headers=auth_headers)
        if cached_models is not None and cached_models.kind is _ProbeOutcomeKind.RESPONSE:
            metrics_outcome, _ = await asyncio.gather(
                _probe_get_outcome(active, metrics_url, headers=metrics_headers, what="/metrics"),
                _probe_get_outcome(active, vllm_url, headers=auth_headers, what="vLLM /version"),
            )
            if (
                metrics_outcome.response is not None
                and metrics_outcome.response.status_code == 200
                and (hit := detect_backend_from_metrics(metrics_outcome.response.text))
            ):
                return hit
        else:
            metrics_resp = await _probe_get(
                active, metrics_url, headers=metrics_headers, what="/metrics"
            )
            if metrics_resp is not None and metrics_resp.status_code == 200:
                hit = detect_backend_from_metrics(metrics_resp.text)
                if hit:
                    return hit
            if active.unreachable:
                return None

        if await _probe_vllm_version(base_url, api_key, session=active):
            return VLLM.identity

        models_resp = await _probe_get(
            active, models_url, headers=auth_headers, what="identity /v1/models"
        )
        models_identity = _endpoint_identity("/v1/models", models_resp)
        if models_identity:
            return models_identity

        if active.unreachable:
            return None
        if active.circuit_state is _ProbeCircuitState.HEALTHY:
            await asyncio.gather(
                *(
                    _probe_get_outcome(
                        active,
                        _root_endpoint_url(base_url, path),
                        headers=auth_headers,
                        what=f"identity {path}",
                    )
                    for path in _DECLARED_FIELDS
                )
            )

        identity = await _probe_declared_identity(base_url, api_key, session=active)
        if identity:
            return identity

        if await _probe_props(base_url, api_key, session=active):
            return LLAMACPP.identity

    return None


async def _probe_engine(
    base_url: str,
    api_key: str | None,
    backend: str,
    *,
    model: str | None = None,
    timeout: float | None = None,
    log: logging.Logger | None = None,
    probe_cache: ProbeOutcomeCache | None = None,
) -> dict[str, Any]:
    """Run the engine probes for *backend* and merge results. Best-effort."""
    result: dict[str, Any] = {}
    profile = engine_profile(backend)

    if profile is not None and profile.hosted:
        return {"engine_name": profile.display_name}

    async with _probe_session(
        None, "engine metadata", timeout=timeout, log=log, cache=probe_cache
    ) as active:
        result.update(await _probe_models(base_url, api_key, model=model, session=active))

        identified_name: str | None = None
        key: str | None
        if str(result.get("owned_by", "")).lower() == TENSORFOLD.declared_name("owned_by"):
            key = TENSORFOLD.key
        elif profile is None:
            key, identified_name = await _identify_unlabelled(base_url, api_key, session=active)
        else:
            key = profile.key

        if key is not None and key in _ENGINE_PROBE_SPECS:
            result.update(
                await _run_declarative_probe(
                    _ENGINE_PROBE_SPECS[key], base_url, api_key, session=active
                )
            )
            if key == VLLM.key:
                vllm_url = _root_endpoint_url(base_url, _ENGINE_PROBE_SPECS[VLLM.key].steps[0].path)
                vllm_outcome = active.outcome(vllm_url, headers=bearer_auth_headers(api_key))
                if vllm_outcome is not None and vllm_outcome.kind is _ProbeOutcomeKind.RESPONSE:
                    result.setdefault("engine_name", VLLM.display_name)
        elif key == FLARE.key:
            result.update(await _probe_flare(base_url, api_key, model=model, session=active))
        elif key is None or key == LLAMACPP.key:
            # Unlabelled misses fall back to llama.cpp /props shape detection.
            props = await _probe_props(base_url, api_key, session=active)
            # A GGUF file type cannot tell UD-Q4_K_XL or Q4_K_L from Q4_K_M, so
            # it only fills in for a name that identifies no specific type.
            name = result.get("server_model_root") or result.get("server_model_id")
            if guess_quantization(name) not in (None, "GGUF"):
                props.pop("quantization", None)
            result.update(props)
        elif key == RAPID_MLX.key:
            result.update(await _probe_rapid_mlx(base_url, api_key, session=active))
        elif key == HALOGEN.key:
            result["engine_name"] = HALOGEN.display_name
        elif key == LITELLM.key:
            result.update(await _probe_litellm(base_url, api_key, session=active))
        elif key == SGLANG.key:
            result.setdefault("engine_name", SGLANG.display_name)
        elif key == NINFER.key:
            if result.get("owned_by") == "ninfer":
                result["engine_name"] = NINFER.display_name

        if identified_name:
            result.setdefault("engine_name", identified_name)

    if "quantization" not in result:
        model_root = result.get("server_model_root") or result.get("server_model_id")
        quant = guess_quantization(model_root)
        if quant:
            result["quantization"] = quant

    return result
