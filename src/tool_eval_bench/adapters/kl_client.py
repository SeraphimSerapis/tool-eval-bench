"""HTTP adapter implementing ``DistributionProbe`` for KL-drift logprob capture.

Supports three explicit routes without silent mid-turn chat fallbacks:
  1. ``openai_completions`` (``/v1/completions``)
  2. ``llamacpp_native`` (``/completion`` with ``post_sampling_probs=False``)
  3. ``openai_chat_turn_start`` (``/v1/chat/completions``, strictly ``chat_turn_start`` only)
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import httpx

from tool_eval_bench.adapters.http_retry import AsyncClientLifecycle
from tool_eval_bench.domain.engines import LLAMACPP, engine_profile
from tool_eval_bench.domain.kl_drift import (
    IDENTITY_MODE_RANK,
    LOGPROB_SENTINEL_CENSORED,
    POSITIVE_LOGPROB_TOLERANCE,
    CapturedDistribution,
    DriftCapability,
    DriftProbeSpec,
    IdentityMode,
    TokenDistribution,
    build_token_distribution,
    canonical_token_key,
    compute_prompt_sha256,
    logsumexp,
)
from tool_eval_bench.utils.headers import USER_AGENT, merge_headers
from tool_eval_bench.utils.urls import (
    chat_completions_url,
    completions_url,
    native_completion_url,
    redact_url,
    redact_urls,
    root_endpoint_url,
    validate_http_url,
)

logger = logging.getLogger(__name__)

DriftRoute = Literal["openai_completions", "llamacpp_native", "openai_chat_turn_start"]

_VALID_ROUTES: frozenset[str] = frozenset(
    {"openai_completions", "llamacpp_native", "openai_chat_turn_start"}
)

_DIFFUSE_PROBE_PROMPTS: tuple[str, ...] = (
    "In the quiet corner of the old library, the researcher opened a notebook about ",
    "When selecting a programming language for a new backend service, many teams compare ",
    "The color of the ceramic mug sitting beside the mechanical keyboard was ",
)

# Tolerance for comparing probabilities across K=1, K=5, K=k and T=1.0 vs T=0.5.
_RENORM_PROB_TOLERANCE = 0.02
_TEMP_PROB_TOLERANCE = 0.02
_RENORM_SUM_NEAR_ONE = 0.999


class DriftClientError(RuntimeError):
    """Base error for HTTP / protocol failures during KL drift probing."""


class DriftRouteError(DriftClientError):
    """Raised when a probe is incompatible with the selected route."""


class DriftProtocolError(DriftClientError):
    """Raised when a server returns missing, malformed, or invalid logprobs."""


def validate_neutral_sampling(extra_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate *extra_params* and reject any non-neutral sampler overrides.

    KL drift requires neutral, un-truncated, non-streaming single-token probes
    (``temperature=1.0, top_p=1.0, stream=False, max_tokens=1, echo=False``).
    """
    if not extra_params:
        return {}
    cleaned = dict(extra_params)

    def _reject(key: str, val: object, expected: str) -> None:
        raise ValueError(
            f"Conflicting sampler override {key}={val!r} is forbidden for KL drift "
            f"(requires {expected})"
        )

    for key, neutral in (
        ("temperature", 1.0),
        ("top_p", 1.0),
        ("repeat_penalty", 1.0),
        ("repetition_penalty", 1.0),
        ("presence_penalty", 0.0),
        ("frequency_penalty", 0.0),
    ):
        if key in cleaned and cleaned[key] is not None:
            val = cleaned[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                _reject(key, val, str(neutral))
            if not math.isclose(float(val), neutral, rel_tol=0.0, abs_tol=1e-9):
                _reject(key, val, str(neutral))

    for key, allowed in (
        ("top_k", (None, 0, -1)),
        ("min_p", (None, 0, 0.0)),
        ("typical_p", (None, 1, 1.0)),
        ("mirostat", (None, 0)),
        ("stream", (False,)),
        ("echo", (False,)),
        ("post_sampling_probs", (False,)),
        ("max_tokens", (1,)),
        ("max_completion_tokens", (1,)),
        ("n_predict", (1,)),
        ("n", (1,)),
    ):
        if key in cleaned:
            val = cleaned[key]
            if val not in allowed or (
                isinstance(val, bool) and not any(isinstance(a, bool) and a is val for a in allowed)
            ):
                _reject(key, val, str(allowed[0]))

    if cleaned.get("logit_bias"):
        _reject("logit_bias", cleaned["logit_bias"], "empty/unset")

    return cleaned


def _parse_token_bytes(raw: object) -> bytes | None:
    if isinstance(raw, bytes):
        return raw
    if isinstance(raw, list) and all(type(b) is int and 0 <= b <= 255 for b in raw):
        return bytes(raw)
    return None


def _parse_token_id(entry: Mapping[str, Any]) -> int | None:
    for key in ("id", "token_id"):
        val = entry.get(key)
        if type(val) is int and val >= 0:
            return val
    return None


def _parse_raw_entry_dict(entry: Mapping[str, Any], idx: int) -> dict[str, Any]:
    if "logprob" not in entry or entry["logprob"] is None:
        raise DriftProtocolError(f"Logprobs entry {idx} is missing numeric 'logprob'")
    raw_lp = entry["logprob"]
    if isinstance(raw_lp, bool) or not isinstance(raw_lp, (int, float)):
        raise DriftProtocolError(f"Logprobs entry {idx} has non-numeric logprob {raw_lp!r}")
    lp = float(raw_lp)
    if math.isnan(lp) or (math.isinf(lp) and lp > 0.0):
        raise DriftProtocolError(f"Logprobs entry {idx} has non-finite logprob {lp!r}")
    if lp > POSITIVE_LOGPROB_TOLERANCE:
        raise DriftProtocolError(
            f"Logprobs entry {idx} has positive logprob {lp} > {POSITIVE_LOGPROB_TOLERANCE} "
            "(apparent raw logits)"
        )

    tid = _parse_token_id(entry)
    tbytes = _parse_token_bytes(entry.get("bytes"))
    raw_tok = entry.get("token", entry.get("tok_str"))
    if raw_tok is not None and not isinstance(raw_tok, str):
        raise DriftProtocolError(f"Logprobs entry {idx} has non-string token {raw_tok!r}")
    ttext: str | None = raw_tok
    if tid is None and tbytes is None and ttext is None:
        raise DriftProtocolError(f"Logprobs entry {idx} has no token identifier")
    return {
        "logprob": lp,
        "token_id": tid,
        "token_bytes": tbytes,
        "token_text": ttext,
    }


def _select_uniform_identity_mode(entries: Sequence[Mapping[str, Any]]) -> IdentityMode:
    if all(e.get("token_id") is not None for e in entries):
        return "token_id"
    if all(e.get("token_bytes") is not None for e in entries):
        return "bytes"
    if all(e.get("token_text") is not None for e in entries):
        return "text_compat"
    raise DriftProtocolError("Inconsistent token identity fields within step alternatives")


def _entries_to_distribution(
    raw_entries: list[dict[str, Any]],
    *,
    k: int,
    sampled_token_hint: str | None = None,
    sampled_logprob_hint: float | None = None,
    forced_identity_mode: IdentityMode | None = None,
    certified_top_k: bool = True,
) -> TokenDistribution:
    if not raw_entries:
        raise DriftProtocolError("Server returned empty top_logprobs")

    # Determine the finest identity mode supported uniformly across raw entries,
    # never exceeding forced_identity_mode when special/colliding tokens drop bytes.
    inferred_mode = _select_uniform_identity_mode(raw_entries)
    mode = (
        forced_identity_mode
        if forced_identity_mode is not None
        and IDENTITY_MODE_RANK[forced_identity_mode] <= IDENTITY_MODE_RANK[inferred_mode]
        else inferred_mode
    )

    for entry in raw_entries:
        entry["key"] = canonical_token_key(
            identity_mode=mode,
            token_id=entry.get("token_id"),
            token_bytes=entry.get("token_bytes"),
            token_text=entry.get("token_text"),
        )
        # Keep index order as tie-breaker stability check
        entry["_is_sampled_extra"] = (
            sampled_token_hint is not None
            and sampled_logprob_hint is not None
            and entry.get("token_text") == sampled_token_hint
            and math.isclose(entry["logprob"], sampled_logprob_hint, rel_tol=0.0, abs_tol=1e-9)
        )

    # Handle K+1 sampled-token insertion cleanly: sort descending by logprob
    # (putting an appended out-of-top-K sampled token last on ties) and keep [:k].
    if len(raw_entries) > k:
        raw_entries = sorted(
            raw_entries,
            key=lambda e: (-e["logprob"], 1 if e["_is_sampled_extra"] else 0, e["key"]),
        )[:k]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for e in raw_entries:
        grouped.setdefault(e["key"], []).append(e)

    merged_duplicates = False
    clean_entries: list[dict[str, Any]] = []
    for key, group in grouped.items():
        first = group[0]
        if len(group) == 1:
            merged_lp = float(first["logprob"])
        else:
            merged_duplicates = True
            valid_lps = [
                float(item["logprob"])
                for item in group
                if float(item["logprob"]) > LOGPROB_SENTINEL_CENSORED
            ]
            merged_lp = logsumexp(valid_lps) if valid_lps else LOGPROB_SENTINEL_CENSORED
        clean_entries.append(
            {
                "key": key,
                "logprob": merged_lp,
                "token_id": first.get("token_id"),
                "token_bytes": first.get("token_bytes"),
                "token_text": first.get("token_text"),
            }
        )
    return build_token_distribution(
        clean_entries,
        requested_k=k,
        identity_mode=mode,
        certified_top_k=certified_top_k and not merged_duplicates,
    )


def _parse_openai_completions_response(
    body: Any,
    *,
    k: int,
    forced_identity_mode: IdentityMode | None = None,
    certified_top_k: bool = True,
) -> TokenDistribution:
    if not isinstance(body, Mapping):
        raise DriftProtocolError("Completions response body must be a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise DriftProtocolError("Completions response missing choices[0]")
    choice = choices[0]
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, Mapping):
        raise DriftProtocolError("Completions response returned null or missing logprobs")

    # Format A: OpenAI-style logprobs.content[0].top_logprobs (some newer servers)
    content = logprobs.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if not isinstance(first, Mapping):
            raise DriftProtocolError("Completions logprobs.content[0] must be an object")
        top_list = first.get("top_logprobs")
        if not isinstance(top_list, list) or not top_list:
            raise DriftProtocolError("Completions logprobs.content[0].top_logprobs is null/empty")
        entries = [
            _parse_raw_entry_dict(item, i)
            if isinstance(item, Mapping)
            else _raise_proto(f"top_logprobs[{i}] must be an object")
            for i, item in enumerate(top_list)
        ]
        return _entries_to_distribution(
            entries,
            k=k,
            sampled_token_hint=first.get("token") if isinstance(first.get("token"), str) else None,
            sampled_logprob_hint=(
                float(first["logprob"])
                if isinstance(first.get("logprob"), (int, float))
                and not isinstance(first.get("logprob"), bool)
                else None
            ),
            forced_identity_mode=forced_identity_mode,
            certified_top_k=certified_top_k,
        )

    # Format B: Classic OpenAI / vLLM /v1/completions logprobs.top_logprobs[0]
    top_logprobs = logprobs.get("top_logprobs")
    if not isinstance(top_logprobs, list) or not top_logprobs or top_logprobs[0] is None:
        raise DriftProtocolError("Completions response returned null or empty top_logprobs")
    step0 = top_logprobs[0]

    tokens_arr = logprobs.get("tokens")
    sampled_tok = (
        tokens_arr[0]
        if isinstance(tokens_arr, list) and tokens_arr and isinstance(tokens_arr[0], str)
        else None
    )
    tok_lps = logprobs.get("token_logprobs")
    sampled_lp = (
        float(tok_lps[0])
        if isinstance(tok_lps, list)
        and tok_lps
        and isinstance(tok_lps[0], (int, float))
        and not isinstance(tok_lps[0], bool)
        else None
    )

    entries = []
    if isinstance(step0, Mapping):
        if not step0:
            raise DriftProtocolError("Completions top_logprobs[0] mapping is empty")
        for idx, (tok_key, raw_val) in enumerate(step0.items()):
            if not isinstance(tok_key, str):
                raise DriftProtocolError(f"Non-string token key in top_logprobs[0]: {tok_key!r}")
            if isinstance(raw_val, Mapping):
                merged = dict(raw_val)
                merged.setdefault("token", tok_key)
                entries.append(_parse_raw_entry_dict(merged, idx))
            else:
                entries.append(_parse_raw_entry_dict({"token": tok_key, "logprob": raw_val}, idx))
    elif isinstance(step0, list):
        if not step0:
            raise DriftProtocolError("Completions top_logprobs[0] list is empty")
        for idx, item in enumerate(step0):
            if not isinstance(item, Mapping):
                raise DriftProtocolError(f"top_logprobs[0][{idx}] must be an object")
            entries.append(_parse_raw_entry_dict(item, idx))
    else:
        raise DriftProtocolError(
            f"Unexpected type for completions top_logprobs[0]: {type(step0).__name__}"
        )

    return _entries_to_distribution(
        entries,
        k=k,
        sampled_token_hint=sampled_tok,
        sampled_logprob_hint=sampled_lp,
        forced_identity_mode=forced_identity_mode,
        certified_top_k=certified_top_k,
    )


def _raise_proto(msg: str) -> Any:
    raise DriftProtocolError(msg)


def _parse_llamacpp_native_response(
    body: Any,
    *,
    k: int,
    forced_identity_mode: IdentityMode | None = None,
    certified_top_k: bool = True,
) -> TokenDistribution:
    if not isinstance(body, Mapping):
        raise DriftProtocolError("llama.cpp /completion response must be a JSON object")
    comp_probs = body.get("completion_probabilities")
    if not isinstance(comp_probs, list) or not comp_probs or not isinstance(comp_probs[0], Mapping):
        raise DriftProtocolError(
            "llama.cpp /completion response returned null or empty completion_probabilities"
        )
    step0 = comp_probs[0]
    raw_top = step0.get("top_logprobs")
    if raw_top is None:
        raw_top = step0.get("probs")
    if not isinstance(raw_top, list) or not raw_top:
        raise DriftProtocolError(
            "llama.cpp /completion completion_probabilities[0] missing top_logprobs/probs"
        )

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_top):
        if not isinstance(item, Mapping):
            raise DriftProtocolError(f"llama.cpp probability entry {idx} must be an object")
        if "logprob" in item and item["logprob"] is not None:
            entries.append(_parse_raw_entry_dict(item, idx))
        elif "prob" in item and item["prob"] is not None:
            raw_p = item["prob"]
            if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
                raise DriftProtocolError(f"llama.cpp entry {idx} has non-numeric prob {raw_p!r}")
            p = float(raw_p)
            if math.isnan(p) or p < 0.0:
                raise DriftProtocolError(f"llama.cpp entry {idx} has invalid prob {p!r}")
            lp = math.log(p) if p > 0.0 else -9999.0
            converted = dict(item)
            converted["logprob"] = lp
            entries.append(_parse_raw_entry_dict(converted, idx))
        else:
            raise DriftProtocolError(f"llama.cpp entry {idx} missing both 'logprob' and 'prob'")

    return _entries_to_distribution(
        entries,
        k=k,
        sampled_token_hint=step0.get("token") if isinstance(step0.get("token"), str) else None,
        sampled_logprob_hint=(
            float(step0["logprob"])
            if isinstance(step0.get("logprob"), (int, float))
            and not isinstance(step0.get("logprob"), bool)
            else None
        ),
        forced_identity_mode=forced_identity_mode,
        certified_top_k=certified_top_k,
    )


def _parse_openai_chat_response(
    body: Any,
    *,
    k: int,
    forced_identity_mode: IdentityMode | None = None,
    certified_top_k: bool = True,
) -> TokenDistribution:
    if not isinstance(body, Mapping):
        raise DriftProtocolError("Chat completions response must be a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise DriftProtocolError("Chat completions response missing choices[0]")
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, Mapping):
        raise DriftProtocolError("Chat completions response returned null or missing logprobs")
    content = logprobs.get("content")
    if not isinstance(content, list) or not content or not isinstance(content[0], Mapping):
        raise DriftProtocolError("Chat completions logprobs.content[0] is null or empty")
    step0 = content[0]
    top_list = step0.get("top_logprobs")
    if not isinstance(top_list, list) or not top_list:
        raise DriftProtocolError("Chat completions top_logprobs is null or empty")
    entries = [
        _parse_raw_entry_dict(item, i)
        if isinstance(item, Mapping)
        else _raise_proto(f"chat top_logprobs[{i}] must be an object")
        for i, item in enumerate(top_list)
    ]
    return _entries_to_distribution(
        entries,
        k=k,
        sampled_token_hint=step0.get("token") if isinstance(step0.get("token"), str) else None,
        sampled_logprob_hint=(
            float(step0["logprob"])
            if isinstance(step0.get("logprob"), (int, float))
            and not isinstance(step0.get("logprob"), bool)
            else None
        ),
        forced_identity_mode=forced_identity_mode,
        certified_top_k=certified_top_k,
    )


def _common_token_prob_shift(a: TokenDistribution, b: TokenDistribution) -> float:
    """Compare probabilities on keys of the smaller top-K against the larger top-K."""
    smaller, larger = (a, b) if len(a.alternatives) <= len(b.alternatives) else (b, a)
    larger_map = {alt.key: alt.prob for alt in larger.alternatives}
    return max(
        (abs(alt.prob - larger_map.get(alt.key, 0.0)) for alt in smaller.alternatives),
        default=0.0,
    )


def _distribution_prob_shift(a: TokenDistribution, b: TokenDistribution) -> float:
    a_map = {alt.key: alt.prob for alt in a.alternatives}
    b_map = {alt.key: alt.prob for alt in b.alternatives}
    keys = set(a_map) | set(b_map)
    return max((abs(a_map.get(key, 0.0) - b_map.get(key, 0.0)) for key in keys), default=0.0)


def _looks_like_token_id_rejection(status_code: int, body_text: str) -> bool:
    if status_code not in (400, 422):
        return False
    lowered = body_text.lower()
    if any(
        ctx in lowered
        for ctx in ("context length", "maximum context", "context window", "too many tokens")
    ):
        return False
    if "token_id" in lowered or "token id" in lowered:
        return True
    has_prompt_ref = "prompt" in lowered or "input" in lowered
    has_type_marker = any(
        marker in lowered
        for marker in ("string", "str", "type", "list", "array", "integer", "expected")
    )
    return has_prompt_ref and has_type_marker


def _is_endpoint_absent_status(status_code: int) -> bool:
    return status_code in (404, 405, 501)


LogprobsKind = Literal["raw", "processed", "unknown"]


class _TokenIdState(Enum):
    """Whether the endpoint accepts integer token-ID arrays as prompt input."""

    ENABLED = "enabled"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class _Unprobed:
    """No route has been probed or explicitly pinned yet."""


@dataclass(frozen=True, slots=True)
class _ActiveRoute:
    """An active (explicitly pinned or probed) route and its verified metadata."""

    route: DriftRoute
    identity_mode: IdentityMode | None
    certified_top_k: bool
    explicit: bool


@dataclass(frozen=True, slots=True)
class _Rejected:
    """The last capability probe failed and cleared stale route metadata."""

    reason: str
    explicit_route: DriftRoute | None = None


_ProbeState = _Unprobed | _ActiveRoute | _Rejected


@dataclass(frozen=True, slots=True)
class _ChatNotRun:
    """Chat turn-start preflight has not run yet."""


@dataclass(frozen=True, slots=True)
class _ChatVerified:
    """Chat turn-start preflight completed with resolved identity/certification."""

    identity_mode: IdentityMode
    certified_top_k: bool


@dataclass(frozen=True, slots=True)
class _ChatFailed:
    """Chat turn-start preflight failed with a redacted error message."""

    error: str


_ChatPreflightState = _ChatNotRun | _ChatVerified | _ChatFailed


@dataclass(frozen=True, slots=True)
class _InvariantCheckPassed:
    """Route invariant checks succeeded with raw_logprobs derived from logprobs_kind."""

    uniform_mode: IdentityMode
    certified_top_k: bool
    logprobs_kind: LogprobsKind
    max_top_k: int
    warnings: tuple[str, ...]

    @property
    def raw_logprobs(self) -> bool:
        return self.logprobs_kind == "raw"


@dataclass(frozen=True, slots=True)
class _InvariantCheckFailed:
    """Route invariant checks rejected the candidate route."""

    reason: str
    logprobs_kind: LogprobsKind
    max_top_k: int
    warnings: tuple[str, ...] = ()

    @property
    def raw_logprobs(self) -> bool:
        return self.logprobs_kind == "raw"


_InvariantCheckResult = _InvariantCheckPassed | _InvariantCheckFailed


@dataclass(frozen=True, slots=True)
class _SelectedCandidate:
    """First candidate route that returned a usable initial distribution."""

    route: DriftRoute
    probe: DriftProbeSpec
    dist: TokenDistribution


@dataclass(frozen=True, slots=True)
class _ProbeFailure:
    """Terminal failure recorded when no candidate route yielded a distribution."""

    route: DriftRoute
    reason: str


_CandidateSearchResult = _SelectedCandidate | _ProbeFailure


class HTTPDriftClient:
    """Async HTTP client implementing ``DistributionProbe`` for KL drift benchmarks."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        backend: str = "unknown",
        route: DriftRoute | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        headers: Mapping[str, str] | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> None:
        validate_http_url(base_url, what="base_url")
        if route is not None and route not in _VALID_ROUTES:
            raise ValueError(f"Unsupported KL drift route: {route!r}")
        self._base_url = base_url
        self._model = model
        self._api_key = api_key
        self._backend = backend
        self._timeout = timeout
        self._transport = transport
        self._extra_params = validate_neutral_sampling(extra_params)
        auth = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._headers = merge_headers(
            {"User-Agent": USER_AGENT, "Content-Type": "application/json"},
            auth,
            headers,
        )
        self._lifecycle = AsyncClientLifecycle(self._build_client, allow_reopen=False)
        self._probe_state: _ProbeState = (
            _ActiveRoute(route=route, identity_mode=None, certified_top_k=False, explicit=True)
            if route is not None
            else _Unprobed()
        )
        self._token_id_state: _TokenIdState = _TokenIdState.ENABLED
        self._chat_preflight_state: _ChatPreflightState = _ChatNotRun()
        self._tokenize_schema_idx: int | None = None

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            transport=self._transport,
        )

    def _get_client(self) -> httpx.AsyncClient:
        return self._lifecycle.get_client()

    async def __aenter__(self) -> HTTPDriftClient:
        await self._lifecycle.aenter()
        return self

    async def aclose(self) -> None:
        await self._lifecycle.aclose()

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _pinned_route(self) -> DriftRoute | None:
        state = self._probe_state
        if isinstance(state, _ActiveRoute) and state.explicit:
            return state.route
        if isinstance(state, _Rejected):
            return state.explicit_route
        return None

    async def _post_json(self, url: str, payload: dict[str, Any]) -> tuple[httpx.Response, float]:
        client = self._get_client()
        started = time.perf_counter()
        try:
            response = await client.post(url, json=payload, headers=self._headers)
        except httpx.HTTPError as exc:
            raise DriftClientError(redact_urls(str(exc))) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return response, elapsed_ms

    def _raise_for_status_redacted(self, response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300].strip()
            msg = redact_urls(f"{exc}: {detail}" if detail else str(exc))
            raise DriftClientError(msg) from exc

    def _candidate_routes(self) -> list[DriftRoute]:
        pinned = self._pinned_route()
        if pinned is not None:
            return [pinned]
        profile = engine_profile(self._backend)
        if profile is LLAMACPP:
            return ["llamacpp_native", "openai_completions", "openai_chat_turn_start"]
        if profile is not None and profile.hosted:
            return ["openai_completions", "openai_chat_turn_start"]
        return ["openai_completions", "llamacpp_native", "openai_chat_turn_start"]

    def _build_payload(
        self,
        route: DriftRoute,
        probe: DriftProbeSpec,
        *,
        k: int,
        temperature: float,
        prefix_ids: tuple[int, ...] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        non_sampler_extras = {
            key: val
            for key, val in self._extra_params.items()
            if key
            not in {
                "temperature",
                "top_p",
                "stream",
                "max_tokens",
                "max_completion_tokens",
                "n_predict",
                "echo",
                "post_sampling_probs",
                "n",
                "repeat_penalty",
                "repetition_penalty",
            }
        }
        if route == "openai_completions":
            prompt_value: str | list[int] = (
                list(prefix_ids)
                if prefix_ids is not None and self._token_id_state is _TokenIdState.ENABLED
                else probe.prompt_text
            )
            payload: dict[str, Any] = {
                **non_sampler_extras,
                "model": self._model,
                "prompt": prompt_value,
                "max_tokens": 1,
                "temperature": temperature,
                "top_p": 1.0,
                "stream": False,
                "echo": False,
                "logprobs": k,
            }
            return completions_url(self._base_url), payload

        if route == "llamacpp_native":
            native_prompt: str | list[int] = (
                list(prefix_ids)
                if prefix_ids is not None and self._token_id_state is _TokenIdState.ENABLED
                else probe.prompt_text
            )
            payload = {
                **non_sampler_extras,
                "prompt": native_prompt,
                "n_probs": k,
                "n_predict": 1,
                "temperature": temperature,
                "top_p": 1.0,
                "stream": False,
                "post_sampling_probs": False,
            }
            return native_completion_url(self._base_url), payload

        if probe.interface != "chat_turn_start":
            raise DriftRouteError(
                "openai_chat_turn_start is permitted only for probe.interface == 'chat_turn_start'; "
                f"refusing fallback for {probe.probe_id!r} ({probe.interface})"
            )
        messages = (
            [{"role": role, "content": content} for role, content in probe.messages]
            if probe.messages
            else [{"role": "user", "content": probe.prompt_text}]
        )
        payload = {
            **non_sampler_extras,
            "model": self._model,
            "messages": messages,
            "logprobs": True,
            "top_logprobs": k,
            "max_tokens": 1,
            "temperature": temperature,
            "top_p": 1.0,
            "stream": False,
        }
        return chat_completions_url(self._base_url), payload

    async def _request_step(
        self,
        route: DriftRoute,
        probe: DriftProbeSpec,
        *,
        k: int,
        temperature: float = 1.0,
        prefix_ids: tuple[int, ...] | None = None,
        forced_identity_mode: IdentityMode | None = None,
        certified_top_k: bool = True,
    ) -> tuple[TokenDistribution, float, bool]:
        use_prefix_ids = (
            prefix_ids is not None
            and self._token_id_state is _TokenIdState.ENABLED
            and route in ("openai_completions", "llamacpp_native")
        )
        url, payload = self._build_payload(
            route,
            probe,
            k=k,
            temperature=temperature,
            prefix_ids=prefix_ids if use_prefix_ids else None,
        )
        resp, elapsed_ms = await self._post_json(url, payload)

        # If token-ID array input was rejected with 400/422, degrade cleanly to prompt_text.
        if use_prefix_ids and _looks_like_token_id_rejection(resp.status_code, resp.text):
            self._token_id_state = _TokenIdState.DISABLED
            use_prefix_ids = False
            url, payload = self._build_payload(
                route, probe, k=k, temperature=temperature, prefix_ids=None
            )
            resp, elapsed_ms = await self._post_json(url, payload)

        if _is_endpoint_absent_status(resp.status_code):
            raise _EndpointAbsentError(
                f"Route {route} absent at {redact_url(url)} (HTTP {resp.status_code})"
            )
        self._raise_for_status_redacted(resp)

        try:
            body = resp.json()
        except ValueError as exc:
            raise DriftProtocolError(f"Non-JSON response from {redact_url(url)}: {exc}") from exc

        try:
            if route == "openai_completions":
                dist = _parse_openai_completions_response(
                    body,
                    k=k,
                    forced_identity_mode=forced_identity_mode,
                    certified_top_k=certified_top_k,
                )
            elif route == "llamacpp_native":
                dist = _parse_llamacpp_native_response(
                    body,
                    k=k,
                    forced_identity_mode=forced_identity_mode,
                    certified_top_k=certified_top_k,
                )
            else:
                dist = _parse_openai_chat_response(
                    body,
                    k=k,
                    forced_identity_mode=forced_identity_mode,
                    certified_top_k=certified_top_k,
                )
        except ValueError as exc:
            raise DriftProtocolError(str(exc)) from exc
        return dist, elapsed_ms, use_prefix_ids

    @staticmethod
    def _make_diffuse_probe(idx: int, route: DriftRoute) -> DriftProbeSpec:
        text = _DIFFUSE_PROBE_PROMPTS[idx % len(_DIFFUSE_PROBE_PROMPTS)]
        msgs: tuple[tuple[str, str], ...]
        iface: Literal["completions", "chat_turn_start"]
        if route == "openai_chat_turn_start":
            msgs = (("user", f"Complete this sentence naturally with one continuation: {text}"),)
            iface = "chat_turn_start"
        else:
            msgs = ()
            iface = "completions"
        sha = compute_prompt_sha256(
            probe_id=f"__capability_diffuse_{idx}",
            stratum="capability",
            template_style="plain",
            interface=iface,
            prompt_text=text,
            messages=msgs,
        )
        return DriftProbeSpec(
            probe_id=f"__capability_diffuse_{idx}",
            stratum="capability",
            template_style="plain",
            interface=iface,
            prompt_text=text,
            prompt_sha256=sha,
            messages=msgs,
        )

    def _reject_capability(self, route: DriftRoute, reason: str) -> DriftCapability:
        redacted = redact_urls(reason)
        prev_state = self._probe_state
        self._probe_state = _Rejected(reason=redacted, explicit_route=self._pinned_route())
        if route == "openai_chat_turn_start" or (
            isinstance(prev_state, _ActiveRoute) and prev_state.route == "openai_chat_turn_start"
        ):
            self._chat_preflight_state = _ChatFailed(error=redacted)
        return _rejected_capability(route, redacted)

    async def _select_candidate_route(
        self,
        routes: Sequence[DriftRoute],
        *,
        k: int,
        pinned_route: DriftRoute | None,
    ) -> _CandidateSearchResult:
        first_failure: _ProbeFailure | None = None
        last_absent: _ProbeFailure | None = None
        for route in routes:
            try:
                for idx in range(len(_DIFFUSE_PROBE_PROMPTS)):
                    probe = self._make_diffuse_probe(idx, route)
                    dist, _, _ = await self._request_step(route, probe, k=k, temperature=1.0)
                    candidate = _SelectedCandidate(route=route, probe=probe, dist=dist)
                    if dist.top1_prob < 0.98 or idx == len(_DIFFUSE_PROBE_PROMPTS) - 1:
                        return candidate
            except _EndpointAbsentError as exc:
                last_absent = _ProbeFailure(route=routes[0], reason=str(exc))
            except (DriftProtocolError, DriftClientError) as exc:
                failure = _ProbeFailure(route=route, reason=str(exc))
                if pinned_route is not None:
                    return failure
                if first_failure is None:
                    first_failure = failure
        return (
            first_failure
            or last_absent
            or _ProbeFailure(route=routes[0], reason="No supported logprobs endpoint found")
        )

    async def probe_capability(self, k: int = 20, *, probe_chat: bool = False) -> DriftCapability:
        """Verify logprobs support, detect top-K renormalization and processed logprobs."""
        if type(k) is not int or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}")

        routes = self._candidate_routes()
        pinned_route = self._pinned_route()
        selection = await self._select_candidate_route(routes, k=k, pinned_route=pinned_route)
        if isinstance(selection, _ProbeFailure):
            return self._reject_capability(selection.route, selection.reason)

        invariants = await self._verify_route_invariants(
            selection.route, selection.probe, selection.dist, k=k
        )
        if isinstance(invariants, _InvariantCheckFailed):
            return self._reject_capability(selection.route, invariants.reason)

        supports_chat = selection.route == "openai_chat_turn_start"
        if supports_chat:
            self._chat_preflight_state = _ChatVerified(
                identity_mode=invariants.uniform_mode,
                certified_top_k=invariants.certified_top_k,
            )
        elif probe_chat:
            supports_chat = await self._ensure_chat_preflight(k=k, raise_on_error=False)

        self._probe_state = _ActiveRoute(
            route=selection.route,
            identity_mode=invariants.uniform_mode,
            certified_top_k=invariants.certified_top_k,
            explicit=pinned_route is not None,
        )

        return DriftCapability(
            supported=True,
            route=selection.route,
            identity_mode=invariants.uniform_mode,
            certified_top_k=invariants.certified_top_k,
            supports_token_id_input=self._token_id_state is _TokenIdState.ENABLED
            and selection.route != "openai_chat_turn_start",
            supports_completions=(selection.route == "openai_completions"),
            supports_native_completion=(selection.route == "llamacpp_native"),
            supports_chat_turn_start=supports_chat,
            max_top_logprobs=invariants.max_top_k,
            raw_logprobs=invariants.raw_logprobs,
            logprobs_kind=invariants.logprobs_kind,
            warnings=invariants.warnings,
            rejection_reason=None,
        )

    async def _verify_route_invariants(
        self,
        route: DriftRoute,
        chosen_probe: DriftProbeSpec,
        first_dist: TokenDistribution,
        *,
        k: int,
    ) -> _InvariantCheckResult:
        # Reject endpoints that ignored k (returned fewer than min(k, 5) tokens while tail > 1%)
        if k >= 5 and len(first_dist.alternatives) < 5 and first_dist.tail_mass > 0.01:
            return _InvariantCheckFailed(
                reason=(
                    f"Server ignored requested k={k}: returned only "
                    f"{len(first_dist.alternatives)} token(s) with tail_mass={first_dist.tail_mass:.3f}"
                ),
                logprobs_kind="unknown",
                max_top_k=len(first_dist.alternatives),
            )

        try:
            d_1 = (
                first_dist
                if k == 1
                else (
                    await self._request_step(
                        route,
                        chosen_probe,
                        k=1,
                        temperature=1.0,
                        forced_identity_mode=first_dist.identity_mode,
                    )
                )[0]
            )
            d_5 = (
                first_dist
                if k == 5
                else (
                    await self._request_step(
                        route,
                        chosen_probe,
                        k=5,
                        temperature=1.0,
                        forced_identity_mode=first_dist.identity_mode,
                    )
                )[0]
            )
        except (DriftProtocolError, DriftClientError, _EndpointAbsentError) as exc:
            return _InvariantCheckFailed(
                reason=str(exc),
                logprobs_kind="unknown",
                max_top_k=k,
            )

        if d_1.head_mass >= _RENORM_SUM_NEAR_ONE and d_5.top1_prob < 0.98:
            return _InvariantCheckFailed(
                reason=(
                    "Server silently renormalizes top-K logprobs (k=1 probability collapsed to 1.0 "
                    f"while k=5 top1={d_5.top1_prob:.3f})"
                ),
                logprobs_kind="unknown",
                max_top_k=k,
            )
        if (
            _common_token_prob_shift(d_1, first_dist) > _RENORM_PROB_TOLERANCE
            or _common_token_prob_shift(d_5, first_dist) > _RENORM_PROB_TOLERANCE
            or abs(d_1.top1_prob - d_5.top1_prob) > _RENORM_PROB_TOLERANCE
        ):
            return _InvariantCheckFailed(
                reason=(
                    "Server silently renormalizes top-K logprobs "
                    "(token probabilities shifted across k=1, k=5, k)"
                ),
                logprobs_kind="unknown",
                max_top_k=k,
            )
        if len(first_dist.alternatives) > 5 and d_5.head_mass >= _RENORM_SUM_NEAR_ONE:
            top5_in_k = math.fsum(alt.prob for alt in first_dist.alternatives[:5])
            if top5_in_k < 0.98:
                return _InvariantCheckFailed(
                    reason=(
                        "Server silently renormalizes top-5 logprobs (sum at k=5 is ~1.0 despite "
                        f"top-5 mass {top5_in_k:.3f} at k={k})"
                    ),
                    logprobs_kind="unknown",
                    max_top_k=k,
                )

        k_temp = min(k, 5) if k >= 5 else 5
        ref_t1 = d_5 if k_temp == 5 else first_dist
        warnings: list[str] = []
        logprobs_kind: LogprobsKind = "raw"
        certified_top_k = first_dist.certified_top_k
        max_top_k = len(first_dist.alternatives) if not first_dist.certified_top_k else k
        if not first_dist.certified_top_k and first_dist.tail_mass > 1e-6:
            warnings.append(
                f"Server returned {len(first_dist.alternatives)} of {k} requested alternatives "
                "with non-zero tail mass; top-K certification disabled."
            )
        try:
            d_t05, _, _ = await self._request_step(
                route,
                chosen_probe,
                k=k_temp,
                temperature=0.5,
                forced_identity_mode=first_dist.identity_mode,
            )
            if _distribution_prob_shift(ref_t1, d_t05) > _TEMP_PROB_TOLERANCE:
                logprobs_kind = "processed"
                certified_top_k = False
                warnings.append(
                    "Server logprobs change between temperature=1.0 and temperature=0.5 "
                    "(processed/post-temperature logprobs detected); top-K certification disabled."
                )
        except (DriftProtocolError, DriftClientError, _EndpointAbsentError) as exc:
            certified_top_k = False
            logprobs_kind = "unknown"
            warnings.append(f"Temperature=0.5 raw-logprob probe failed ({exc}); top-K uncertified.")

        uniform_mode = first_dist.identity_mode
        if d_5.identity_mode != uniform_mode or d_1.identity_mode != uniform_mode:
            uniform_mode = "text_compat"
        return _InvariantCheckPassed(
            uniform_mode=uniform_mode,
            certified_top_k=certified_top_k,
            logprobs_kind=logprobs_kind,
            max_top_k=max_top_k,
            warnings=tuple(warnings),
        )

    async def _run_chat_preflight(self, *, k: int) -> _ChatVerified:
        chat_k = min(k, 5) if k > 5 else k
        try:
            chosen_probe = self._make_diffuse_probe(0, "openai_chat_turn_start")
            first_dist: TokenDistribution | None = None
            for idx in range(len(_DIFFUSE_PROBE_PROMPTS)):
                probe = self._make_diffuse_probe(idx, "openai_chat_turn_start")
                dist, _, _ = await self._request_step(
                    "openai_chat_turn_start", probe, k=chat_k, temperature=1.0
                )
                chosen_probe = probe
                first_dist = dist
                if dist.top1_prob < 0.98 or idx == len(_DIFFUSE_PROBE_PROMPTS) - 1:
                    break
            if first_dist is None:
                raise DriftProtocolError("Chat turn-start preflight returned no distribution")
            invariants = await self._verify_route_invariants(
                "openai_chat_turn_start", chosen_probe, first_dist, k=chat_k
            )
            if isinstance(invariants, _InvariantCheckPassed):
                verified = _ChatVerified(
                    identity_mode=invariants.uniform_mode,
                    certified_top_k=invariants.certified_top_k,
                )
            else:
                verified = _ChatVerified(
                    identity_mode=first_dist.identity_mode,
                    certified_top_k=False,
                )
                logger.warning(
                    "Chat turn-start preflight failed (%s); top-K uncertified", invariants.reason
                )
            self._chat_preflight_state = verified
            return verified
        except (DriftProtocolError, DriftClientError, _EndpointAbsentError) as exc:
            self._chat_preflight_state = _ChatFailed(error=redact_urls(str(exc)))
            raise

    async def _ensure_chat_preflight(self, *, k: int, raise_on_error: bool = False) -> bool:
        if isinstance(self._chat_preflight_state, _ChatVerified):
            return True
        if isinstance(self._chat_preflight_state, _ChatFailed) and not raise_on_error:
            return False
        try:
            await self._run_chat_preflight(k=k)
            return True
        except (DriftProtocolError, DriftClientError, _EndpointAbsentError):
            if raise_on_error:
                raise
            return False

    async def capture_distribution(
        self,
        probe: DriftProbeSpec,
        *,
        k: int,
        prefix_ids: tuple[int, ...] | None = None,
    ) -> CapturedDistribution:
        """Capture one validated top-K distribution for *probe* using strictly neutral sampling."""
        if type(k) is not int or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}")

        pinned = self._pinned_route()
        state = self._probe_state
        if probe.interface == "chat_turn_start":
            if pinned is not None and pinned != "openai_chat_turn_start":
                raise DriftRouteError(
                    f"Explicit route {pinned!r} cannot run chat_turn_start probes"
                )
            target_route: DriftRoute = "openai_chat_turn_start"
            if isinstance(state, _ActiveRoute) and state.route == "openai_chat_turn_start":
                forced_mode = state.identity_mode
                step_certified = state.certified_top_k
            else:
                chat_state = (
                    self._chat_preflight_state
                    if isinstance(self._chat_preflight_state, _ChatVerified)
                    else await self._run_chat_preflight(k=k)
                )
                forced_mode = chat_state.identity_mode
                step_certified = chat_state.certified_top_k
        else:
            if (
                isinstance(state, _ActiveRoute) and state.route == "openai_chat_turn_start"
            ) or pinned == "openai_chat_turn_start":
                raise DriftRouteError(
                    "Mid-turn completion probe cannot fall back to /v1/chat/completions"
                )
            if not isinstance(state, _ActiveRoute):
                cap = await self.probe_capability(k=k)
                if not cap.supported:
                    raise DriftProtocolError(
                        cap.rejection_reason or "Endpoint failed KL drift capability preflight"
                    )
                state = self._probe_state
                if not isinstance(state, _ActiveRoute) or state.route == "openai_chat_turn_start":
                    raise DriftRouteError(
                        "Mid-turn completion probe requires /v1/completions or /completion; "
                        "chat fallback is forbidden"
                    )
            target_route = state.route
            forced_mode = state.identity_mode
            step_certified = state.certified_top_k

        try:
            dist, elapsed_ms, used_prefix = await self._request_step(
                target_route,
                probe,
                k=k,
                temperature=1.0,
                prefix_ids=prefix_ids if target_route != "openai_chat_turn_start" else None,
                forced_identity_mode=forced_mode,
                certified_top_k=step_certified,
            )
        except _EndpointAbsentError as exc:
            raise DriftRouteError(str(exc)) from exc

        used_prefix_ids = prefix_ids if used_prefix else None
        return CapturedDistribution(
            distribution=dist,
            prefix_ids=used_prefix_ids,
            latency_ms=elapsed_ms,
            route_used=target_route,
        )

    async def tokenize(self, text: str) -> tuple[int, ...] | None:
        """Tokenize *text* via ``/tokenize`` if available, returning integer IDs or None."""
        url = root_endpoint_url(self._base_url, "/tokenize")
        schemas: tuple[dict[str, Any], dict[str, Any]] = (
            {"content": text, "add_special": True},
            {"model": self._model, "prompt": text},
        )
        if self._tokenize_schema_idx is not None:
            primary_idx = self._tokenize_schema_idx
        else:
            profile = engine_profile(self._backend)
            state = self._probe_state
            prefer_llamacpp = profile is LLAMACPP or (
                isinstance(state, _ActiveRoute) and state.route == "llamacpp_native"
            )
            primary_idx = 0 if prefer_llamacpp else 1
        attempt_order = (primary_idx, 1 - primary_idx)
        for attempt_pos, schema_idx in enumerate(attempt_order):
            try:
                resp, _ = await self._post_json(url, schemas[schema_idx])
            except DriftClientError:
                return None
            if _is_endpoint_absent_status(resp.status_code):
                return None
            if resp.status_code in (400, 422) and attempt_pos == 0:
                continue
            if resp.status_code != 200:
                if resp.status_code in (400, 422) and self._tokenize_schema_idx is not None:
                    self._tokenize_schema_idx = None
                return None
            try:
                data = resp.json()
            except ValueError:
                return None
            if not isinstance(data, Mapping):
                return None
            tokens = data.get("tokens")
            if isinstance(tokens, list) and all(type(t) is int and t >= 0 for t in tokens):
                self._tokenize_schema_idx = schema_idx
                return tuple(tokens)
            return None
        return None


class _EndpointAbsentError(Exception):
    """Internal signal that a candidate route returned 404/405/501."""


def _rejected_capability(route: DriftRoute, reason: str) -> DriftCapability:
    return DriftCapability(
        supported=False,
        route=route,
        identity_mode="text_compat",
        certified_top_k=False,
        raw_logprobs=False,
        logprobs_kind="unsupported",
        rejection_reason=redact_urls(reason),
    )
