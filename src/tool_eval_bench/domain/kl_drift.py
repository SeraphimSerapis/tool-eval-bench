"""Pure-domain token-distribution validation, repair, and KL lower-bound math.

Implements exact information-theoretic lower bounds on KL(P || Q) and JSD(P || Q)
from truncated top-K logprob observations without artificial epsilon floors or
heuristic tail imputation.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from tool_eval_bench.domain.redaction import redact_url

DRIFT_PACK_FORMAT_VERSION = 1
DRIFT_METRIC_VERSION = 1
DRIFT_PROBE_MANIFEST_VERSION = 1

LOGPROB_SENTINEL_CENSORED = -9999.0
POSITIVE_LOGPROB_TOLERANCE = 1e-4
SUM_OVERSHOOT_TOLERANCE = 1e-4
HIGH_TAIL_UNCERTAINTY_THRESHOLD = 0.15
NEAR_TIE_MARGIN = 0.02

# Guard strictly against IEEE 754 float64 ULP noise (~2.22e-16) on exact full
# supports like [0.1]*10 or [0.15, 0.35, 0.50], without flooring real masses.
_FLOAT64_SUM_ROUNDING_TOLERANCE = 1e-15
_MIN_SAFE_BOUND_EPS = 1e-12
_CENSORED_SAFE_BOUND_EPS = 1e-4
_UNDERFLOW_PROB_FLOOR = 5e-324

IdentityMode = Literal["token_id", "bytes", "text_compat"]
ProbeInterface = Literal["completions", "chat_turn_start"]
TemplateStyle = Literal["chatml", "glm", "plain"]
ComparisonScope = Literal["same_engine_drift", "cross_deployment_drift"]


class DistributionIntegrity(StrEnum):
    """Numerical integrity state of a validated top-K token distribution."""

    EXACT = "exact"
    SUM_ROUNDED = "sum_rounded"
    REPAIRED = "repaired"


IDENTITY_MODE_RANK: dict[IdentityMode, int] = {
    "token_id": 3,
    "bytes": 2,
    "text_compat": 1,
}


def canonical_token_key(
    *,
    identity_mode: IdentityMode,
    token_id: int | None = None,
    token_bytes: bytes | None = None,
    token_text: str | None = None,
) -> str:
    """Return the canonical token key for *identity_mode*."""
    if identity_mode == "token_id":
        if type(token_id) is not int or token_id < 0:
            raise ValueError(
                f"identity_mode='token_id' requires non-negative int token_id, got {token_id!r}"
            )
        return f"id:{token_id}"
    if identity_mode == "bytes":
        if token_bytes is None:
            raise ValueError("identity_mode='bytes' requires token_bytes")
        return f"bytes:{token_bytes.hex()}"
    if identity_mode == "text_compat":
        if token_text is None:
            raise ValueError("identity_mode='text_compat' requires token_text")
        return f"text:{token_text}"
    raise ValueError(f"Unsupported identity_mode: {identity_mode!r}")


@dataclass(frozen=True, slots=True)
class TokenAlternative:
    """One token alternative in a truncated top-K logprob distribution."""

    key: str
    logprob: float
    prob: float
    token_id: int | None = None
    token_text: str | None = None
    token_bytes: bytes | None = None


@dataclass(frozen=True, slots=True)
class TokenDistribution:
    """Validated and minimally repaired top-K next-token distribution."""

    alternatives: tuple[TokenAlternative, ...]
    requested_k: int
    identity_mode: IdentityMode
    certified_top_k: bool
    head_mass: float
    tail_mass: float
    min_head_prob: float
    top1_key: str
    top1_prob: float
    top1_margin: float
    censored_count: int = 0
    repaired: bool = False
    repair_magnitude: float = 0.0
    sum_rounded: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.repair_magnitude) or self.repair_magnitude < 0.0:
            raise ValueError(
                f"TokenDistribution.repair_magnitude must be finite and >= 0.0, got {self.repair_magnitude!r}"
            )
        if self.repaired and self.repair_magnitude <= 0.0:
            raise ValueError(
                f"TokenDistribution(repaired=True) requires repair_magnitude > 0.0, got {self.repair_magnitude!r}"
            )
        if not self.repaired and self.repair_magnitude > 0.0:
            raise ValueError(
                f"TokenDistribution(repaired=False) forbids repair_magnitude > 0.0, got {self.repair_magnitude!r}"
            )

    @property
    def integrity(self) -> DistributionIntegrity:
        """Canonical integrity state; ``REPAIRED`` takes precedence over ``SUM_ROUNDED``."""
        if self.repaired:
            return DistributionIntegrity.REPAIRED
        if self.sum_rounded:
            return DistributionIntegrity.SUM_ROUNDED
        return DistributionIntegrity.EXACT


def _tail_from_probs(probs: Sequence[float]) -> tuple[float, float]:
    """Compute ``(head_mass, tail_mass)`` without binary64 cancellation near 1.0."""
    desc = sorted(probs, reverse=True)
    residual = math.fsum([1.0 - desc[0], *(-p for p in desc[1:])])
    if residual > 0.0:
        return min(1.0, math.fsum(desc)), residual
    return 1.0, 0.0


def logsumexp(logprobs: Sequence[float]) -> float:
    """Compute ``log(sum(exp(lp)))`` without underflow or overflow."""
    m = max(logprobs)
    if math.isinf(m) and m < 0.0:
        return m
    total = math.fsum(math.exp(lp - m) for lp in logprobs)
    return min(0.0, m + math.log(total))


@dataclass(frozen=True, slots=True)
class CapturedDistribution:
    """Single probe capture returned by a ``DistributionProbe`` client."""

    distribution: TokenDistribution
    prefix_ids: tuple[int, ...] | None = None
    latency_ms: float = 0.0
    route_used: str = ""


@dataclass(frozen=True, slots=True)
class DriftProbeSpec:
    """One deterministic probe prefix or turn-start chat prompt."""

    probe_id: str
    stratum: str
    template_style: str
    interface: ProbeInterface
    prompt_text: str
    prompt_sha256: str
    messages: tuple[tuple[str, str], ...] = ()
    depth: int = 0
    description: str = ""


def _len_prefixed(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return f"{len(encoded)}:".encode("ascii") + encoded


def compute_prompt_sha256(
    *,
    probe_id: str,
    stratum: str,
    template_style: str,
    interface: str,
    prompt_text: str,
    messages: Sequence[tuple[str, str]] = (),
    depth: int = 0,
) -> str:
    """Return a deterministic SHA-256 digest over a probe's canonical inputs."""
    h = hashlib.sha256()
    h.update(b"kl_drift_prompt_v1\0")
    for field in (probe_id, stratum, template_style, interface, prompt_text, str(depth)):
        h.update(_len_prefixed(field))
    h.update(_len_prefixed(str(len(messages))))
    for role, content in messages:
        h.update(_len_prefixed(role))
        h.update(_len_prefixed(content))
    return h.hexdigest()


def compute_probe_manifest_sha256(probes: Sequence[DriftProbeSpec]) -> str:
    """Return a deterministic SHA-256 digest over an ordered probe manifest."""
    h = hashlib.sha256()
    h.update(f"kl_drift_manifest_v{DRIFT_PROBE_MANIFEST_VERSION}\0".encode("ascii"))
    h.update(_len_prefixed(str(len(probes))))
    for probe in probes:
        h.update(_len_prefixed(probe.probe_id))
        h.update(_len_prefixed(probe.stratum))
        h.update(_len_prefixed(probe.template_style))
        h.update(_len_prefixed(probe.interface))
        h.update(_len_prefixed(probe.prompt_sha256))
        h.update(_len_prefixed(str(probe.depth)))
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class DriftObservation:
    """Captured distribution (plus optional repeats) for one probe."""

    probe_id: str
    stratum: str
    template_style: str
    interface: ProbeInterface
    prompt_sha256: str
    distribution: TokenDistribution
    prefix_ids: tuple[int, ...] | None = None
    latency_ms: float = 0.0
    repeats: tuple[TokenDistribution, ...] = ()


@dataclass(frozen=True, slots=True)
class DriftDeploymentInfo:
    """Redacted serving-stack and tokenizer provenance for a drift pack."""

    model: str
    backend: str
    base_url: str
    engine_name: str | None = None
    engine_version: str | None = None
    quantization: str | None = None
    server_model_id: str | None = None
    server_model_root: str | None = None
    endpoint_identity: str | None = None
    vocabulary_sha256: str | None = None
    tokenizer_id: str | None = None
    route_used: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe, URL-redacted dictionary representation."""
        return {
            "model": self.model,
            "backend": self.backend,
            "base_url": redact_url(self.base_url),
            "engine_name": self.engine_name,
            "engine_version": self.engine_version,
            "quantization": self.quantization,
            "server_model_id": self.server_model_id,
            "server_model_root": self.server_model_root,
            "endpoint_identity": self.endpoint_identity,
            "vocabulary_sha256": self.vocabulary_sha256,
            "tokenizer_id": self.tokenizer_id,
            "route_used": self.route_used,
        }


@dataclass(frozen=True, slots=True)
class SupportedCapability:
    """Supported endpoint capability view extracted from :class:`DriftCapability`."""

    route: str
    identity_mode: IdentityMode
    certified_top_k: bool
    supports_token_id_input: bool = False
    supports_completions: bool = False
    supports_native_completion: bool = False
    supports_chat_turn_start: bool = False
    max_top_logprobs: int | None = None
    raw_logprobs: bool = True
    logprobs_kind: str = "raw"
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.raw_logprobs != (self.logprobs_kind == "raw"):
            raise ValueError(
                f"Inconsistent SupportedCapability: raw_logprobs={self.raw_logprobs!r} "
                f"does not match logprobs_kind={self.logprobs_kind!r}"
            )


@dataclass(frozen=True, slots=True)
class UnsupportedCapability:
    """Unsupported endpoint capability view extracted from :class:`DriftCapability`."""

    route: str
    rejection_reason: str | None = None
    warnings: tuple[str, ...] = ()


CapabilityOutcome = SupportedCapability | UnsupportedCapability


@dataclass(frozen=True, slots=True)
class DriftCapability:
    """Preflight capability probe result for a logprobs endpoint."""

    supported: bool
    route: str
    identity_mode: IdentityMode
    certified_top_k: bool
    supports_token_id_input: bool = False
    supports_completions: bool = False
    supports_native_completion: bool = False
    supports_chat_turn_start: bool = False
    max_top_logprobs: int | None = None
    raw_logprobs: bool = True
    logprobs_kind: str = "raw"
    warnings: tuple[str, ...] = ()
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        if self.supported and self.raw_logprobs != (self.logprobs_kind == "raw"):
            raise ValueError(
                f"Inconsistent DriftCapability: supported=True with raw_logprobs={self.raw_logprobs!r} "
                f"and logprobs_kind={self.logprobs_kind!r}"
            )

    @property
    def is_supported(self) -> bool:
        """Whether the endpoint supports KL-drift logprob capture."""
        return self.supported

    def as_outcome(self) -> CapabilityOutcome:
        """Return a typed :class:`SupportedCapability` or :class:`UnsupportedCapability` view."""
        if self.supported:
            return SupportedCapability(
                route=self.route,
                identity_mode=self.identity_mode,
                certified_top_k=self.certified_top_k,
                supports_token_id_input=self.supports_token_id_input,
                supports_completions=self.supports_completions,
                supports_native_completion=self.supports_native_completion,
                supports_chat_turn_start=self.supports_chat_turn_start,
                max_top_logprobs=self.max_top_logprobs,
                raw_logprobs=self.raw_logprobs,
                logprobs_kind=self.logprobs_kind,
                warnings=self.warnings,
            )
        return UnsupportedCapability(
            route=self.route,
            rejection_reason=self.rejection_reason,
            warnings=self.warnings,
        )


@dataclass(frozen=True, slots=True)
class DriftPack:
    """Versioned, checksum-verified reference or candidate distribution pack."""

    format_version: int
    metric_version: int
    probe_manifest_version: int
    probe_manifest_sha256: str
    created_at: str
    requested_k: int
    identity_mode: IdentityMode
    certified_top_k: bool
    deployment: DriftDeploymentInfo
    capability: DriftCapability
    probes: tuple[DriftProbeSpec, ...]
    observations: tuple[DriftObservation, ...]
    self_repeat_kl_mean: float | None = None
    self_repeat_pair_count: int = 0
    content_sha256: str = ""

    @property
    def is_sealed(self) -> bool:
        """Whether this pack carries a non-empty persisted content checksum."""
        return bool(self.content_sha256)

    @property
    def effective_content_sha256(self) -> str | None:
        """Return the content SHA-256 digest when sealed, otherwise ``None``."""
        return self.content_sha256 or None


@dataclass(frozen=True, slots=True)
class PositionDrift:
    """Exact KL/JSD lower bounds and companion metrics at one probe position."""

    probe_id: str
    stratum: str
    template_style: str
    interface: str
    kl_lb_nats: float
    jsd_lb_bits: float
    same_top1: bool
    near_tie: bool
    ref_top1_key: str
    cand_top1_key: str
    ref_top1_prob: float
    cand_top1_prob: float
    ref_top1_margin: float
    ref_winner_in_cand_topk: bool
    ref_winner_cand_rank: int | None
    delta_confidence: float
    delta_refwinner_low: float
    delta_refwinner_high: float
    ref_tail_mass: float
    cand_tail_mass: float
    ref_exclusive_mass: float
    cand_exclusive_mass: float
    shared_token_count: int
    numerically_uncertain: bool
    high_tail_uncertainty: bool
    common_k: int
    identity_mode: str


@dataclass(frozen=True, slots=True)
class StratumDriftSummary:
    """Aggregated drift metrics for one stratum or overall pool."""

    stratum: str
    count: int
    mean_kl_lb_nats: float
    p50_kl_lb_nats: float
    p95_kl_lb_nats: float
    p99_kl_lb_nats: float
    max_kl_lb_nats: float
    mean_jsd_lb_bits: float
    p50_jsd_lb_bits: float
    p95_jsd_lb_bits: float
    max_jsd_lb_bits: float
    top1_agreement_rate: float
    near_tie_rate: float
    ref_winner_in_cand_topk_rate: float
    high_tail_uncertainty_rate: float
    mean_ref_tail_mass: float
    mean_cand_tail_mass: float
    numerically_uncertain_count: int
    infinite_kl_count: int


@dataclass(frozen=True, slots=True)
class DriftComparison:
    """Full reference-vs-candidate KL drift report."""

    metric_version: int
    format_version: int
    probe_manifest_sha256: str
    comparison_scope: ComparisonScope
    ref_deployment: DriftDeploymentInfo
    cand_deployment: DriftDeploymentInfo
    common_k: int
    identity_mode: str
    total_positions: int
    positions: tuple[PositionDrift, ...]
    strata: tuple[StratumDriftSummary, ...]
    overall_weighted: StratumDriftSummary
    overall_macro: StratumDriftSummary
    ref_self_repeat_kl_mean: float | None = None
    cand_self_repeat_kl_mean: float | None = None
    warnings: tuple[str, ...] = ()


@runtime_checkable
class DistributionProbe(Protocol):
    """Port implemented by adapters that probe next-token logprobs."""

    async def probe_capability(self, k: int = 20) -> DriftCapability: ...

    async def capture_distribution(
        self,
        probe: DriftProbeSpec,
        *,
        k: int,
        prefix_ids: tuple[int, ...] | None = None,
    ) -> CapturedDistribution: ...

    async def tokenize(self, text: str) -> tuple[int, ...] | None: ...

    async def aclose(self) -> None: ...


TokenInput = TokenAlternative | tuple[str, float] | Mapping[str, object]


def _extract_raw_entry(
    item: TokenInput,
) -> tuple[str, float, int | None, str | None, bytes | None]:
    """Normalize an alternative input into ``(key, logprob, token_id, token_text, token_bytes)``."""
    if isinstance(item, TokenAlternative):
        return (item.key, float(item.logprob), item.token_id, item.token_text, item.token_bytes)
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError(f"Expected (key, logprob) tuple, got length {len(item)}")
        key, raw_lp = item
        if not isinstance(key, str) or key == "":
            raise ValueError(f"Token key must be a non-empty string, got {key!r}")
        return (key, _require_float_logprob(raw_lp), None, None, None)
    if isinstance(item, Mapping):
        lp = _require_float_logprob(item.get("logprob"))
        raw_key = item.get("key")
        raw_tid = item.get("token_id")
        tid = raw_tid if type(raw_tid) is int else None
        raw_text = item.get("token_text", item.get("token"))
        text = raw_text if isinstance(raw_text, str) else None
        raw_bytes = item.get("token_bytes")
        tbytes = raw_bytes if isinstance(raw_bytes, bytes) else None
        if isinstance(raw_key, str) and raw_key != "":
            key = raw_key
        elif text is not None:
            key = text
        elif tid is not None:
            key = f"id:{tid}"
        elif tbytes is not None:
            key = f"bytes:{tbytes.hex()}"
        else:
            raise ValueError(
                "Token alternative mapping must provide 'key', 'token', 'token_id', or 'token_bytes'"
            )
        return (key, lp, tid, text, tbytes)
    raise TypeError(f"Unsupported token alternative type: {type(item).__name__}")


def _require_float_logprob(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Logprob must be a real number, got {value!r}")
    return float(value)


def _compute_top1_margin(alternatives: Sequence[TokenAlternative], tail_mass: float) -> float:
    if len(alternatives) >= 2:
        return max(0.0, alternatives[0].prob - alternatives[1].prob)
    return max(0.0, alternatives[0].prob - tail_mass)


def build_token_distribution(
    entries: Sequence[TokenInput],
    *,
    requested_k: int | None = None,
    identity_mode: IdentityMode = "text_compat",
    certified_top_k: bool = True,
) -> TokenDistribution:
    """Validate and minimally repair raw top-K logprob alternatives.

    Rejects empty alternatives, NaN/+inf, logprobs > 1e-4, duplicate token keys
    within one step, and probability sums > 1.0 + 1e-4 (apparent raw logits).
    Censored entries (logprob <= -9999.0) are excluded from head mass and
    counted in ``censored_count``. Tiny positive logprobs (0 < lp <= 1e-4) and
    tiny probability sum overshoots (1.0 < s <= 1.0 + 1e-4) are minimally
    repaired and recorded in ``repaired`` / ``repair_magnitude``.
    """
    if identity_mode not in IDENTITY_MODE_RANK:
        raise ValueError(f"Invalid identity_mode: {identity_mode!r}")
    if not entries:
        raise ValueError("Token distribution alternatives must not be empty")

    seen_keys: set[str] = set()
    uncensored: list[tuple[str, float, int | None, str | None, bytes | None]] = []
    censored_count = 0
    repaired = False
    lp_repair_max = 0.0

    for entry in entries:
        key, lp, tid, text, tbytes = _extract_raw_entry(entry)
        if not isinstance(key, str) or key == "":
            raise ValueError(f"Token key must be a non-empty string, got {key!r}")
        if key in seen_keys:
            raise ValueError(f"Duplicate token key {key!r} within distribution step")
        seen_keys.add(key)

        if math.isnan(lp) or (math.isinf(lp) and lp > 0.0):
            raise ValueError(f"Non-finite logprob {lp!r} for token {key!r}")
        if lp > POSITIVE_LOGPROB_TOLERANCE:
            raise ValueError(
                f"Logprob {lp} for token {key!r} exceeds positive tolerance "
                f"{POSITIVE_LOGPROB_TOLERANCE} (apparent raw logits)"
            )
        if lp <= LOGPROB_SENTINEL_CENSORED:
            censored_count += 1
            continue

        if lp > 0.0:
            repaired = True
            lp_repair_max = max(lp_repair_max, lp)
            lp = 0.0
        uncensored.append((key, lp, tid, text, tbytes))

    if not uncensored:
        raise ValueError(
            "Token distribution has no uncensored head alternatives "
            f"(censored_count={censored_count})"
        )

    eff_requested_k = len(entries) if requested_k is None else requested_k
    if type(eff_requested_k) is not int or eff_requested_k <= 0:
        raise ValueError(f"requested_k must be a positive integer, got {eff_requested_k!r}")

    raw_probs = [math.exp(lp) for _, lp, _, _, _ in uncensored]
    raw_sum = math.fsum(raw_probs)
    desc_raw = sorted(raw_probs, reverse=True)
    raw_residual = math.fsum([1.0 - desc_raw[0], *(-p for p in desc_raw[1:])])
    if raw_sum > 1.0 + SUM_OVERSHOOT_TOLERANCE:
        raise ValueError(
            f"Probability sum {raw_sum:.6f} exceeds 1.0 + {SUM_OVERSHOOT_TOLERANCE} "
            "(apparent raw logits or renormalized/corrupt distribution)"
        )

    overshoot = 0.0
    sum_rounded = raw_residual < 0.0
    if raw_sum > 1.0:
        diff = -raw_residual
        scale = raw_sum
        norm_probs = [p / scale for p in raw_probs]
        norm_sum = math.fsum(norm_probs)
        if norm_sum > 1.0:
            norm_probs = [p / norm_sum for p in norm_probs]
        log_scale = math.log(scale)
        norm_lps = [min(0.0, lp - log_scale) for _, lp, _, _, _ in uncensored]
        if diff > _FLOAT64_SUM_ROUNDING_TOLERANCE:
            repaired = True
            overshoot = diff
    else:
        norm_probs = raw_probs
        norm_lps = [lp for _, lp, _, _, _ in uncensored]

    head_mass, tail_mass = _tail_from_probs(norm_probs)
    if tail_mass == 0.0 and raw_residual < 0.0:
        sum_rounded = True

    built = sorted(
        (
            TokenAlternative(
                key=key,
                logprob=lp,
                prob=prob,
                token_id=tid,
                token_text=text,
                token_bytes=tbytes,
            )
            for (key, _, tid, text, tbytes), lp, prob in zip(
                uncensored, norm_lps, norm_probs, strict=True
            )
        ),
        key=lambda alt: (-alt.prob, -alt.logprob, alt.key),
    )

    eff_certified = bool(certified_top_k and censored_count == 0)
    if len(built) < eff_requested_k and tail_mass > _FLOAT64_SUM_ROUNDING_TOLERANCE:
        eff_certified = False

    alternatives = tuple(built)
    top1 = alternatives[0]
    min_head_prob = alternatives[-1].prob
    margin = _compute_top1_margin(alternatives, tail_mass)
    repair_magnitude = float(lp_repair_max + overshoot) if repaired else 0.0

    return TokenDistribution(
        alternatives=alternatives,
        requested_k=eff_requested_k,
        identity_mode=identity_mode,
        certified_top_k=eff_certified,
        head_mass=head_mass,
        tail_mass=tail_mass,
        min_head_prob=min_head_prob,
        top1_key=top1.key,
        top1_prob=top1.prob,
        top1_margin=margin,
        censored_count=censored_count,
        repaired=repaired,
        repair_magnitude=repair_magnitude,
        sum_rounded=sum_rounded,
    )


def truncate_distribution(dist: TokenDistribution, k: int) -> TokenDistribution:
    """Align *dist* to top-*k* alternatives while preserving mass and repair provenance."""
    if type(k) is not int or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if len(dist.alternatives) <= k and dist.requested_k == k:
        return dist
    kept = dist.alternatives[:k]
    kept_probs = [alt.prob for alt in kept]
    head_mass, tail_mass = _tail_from_probs(kept_probs)
    sum_rounded = dist.sum_rounded or (math.fsum(kept_probs) > 1.0)
    eff_certified = bool(dist.certified_top_k and dist.censored_count == 0)
    if len(kept) < k and tail_mass > _FLOAT64_SUM_ROUNDING_TOLERANCE:
        eff_certified = False
    return TokenDistribution(
        alternatives=kept,
        requested_k=k,
        identity_mode=dist.identity_mode,
        certified_top_k=eff_certified,
        head_mass=head_mass,
        tail_mass=tail_mass,
        min_head_prob=kept[-1].prob,
        top1_key=kept[0].key,
        top1_prob=kept[0].prob,
        top1_margin=_compute_top1_margin(kept, tail_mass),
        censored_count=dist.censored_count,
        repaired=dist.repaired,
        repair_magnitude=dist.repair_magnitude,
        sum_rounded=sum_rounded,
    )


def _supports_identity_mode(dist: TokenDistribution, mode: IdentityMode) -> bool:
    if dist.identity_mode == mode:
        return True
    if mode == "token_id":
        return all(type(alt.token_id) is int and alt.token_id >= 0 for alt in dist.alternatives)
    if mode == "bytes":
        return all(alt.token_bytes is not None for alt in dist.alternatives)
    return all(alt.token_text is not None for alt in dist.alternatives)


def _rekey_distribution(dist: TokenDistribution, target_mode: IdentityMode) -> TokenDistribution:
    """Project *dist* onto *target_mode*, coarsening collisions by probability sum."""
    if dist.identity_mode == target_mode:
        return dist
    grouped: dict[str, list[TokenAlternative]] = {}
    for alt in dist.alternatives:
        key = canonical_token_key(
            identity_mode=target_mode,
            token_id=alt.token_id,
            token_bytes=alt.token_bytes,
            token_text=alt.token_text,
        )
        grouped.setdefault(key, []).append(alt)

    merged: list[TokenAlternative] = []
    for key, group in grouped.items():
        if len(group) == 1:
            alt = group[0]
            merged.append(
                TokenAlternative(
                    key=key,
                    logprob=alt.logprob,
                    prob=alt.prob,
                    token_id=alt.token_id,
                    token_text=alt.token_text,
                    token_bytes=alt.token_bytes,
                )
            )
        else:
            prob_sum = math.fsum(a.prob for a in group)
            lp = logsumexp([a.logprob for a in group])
            first = group[0]
            merged.append(
                TokenAlternative(
                    key=key,
                    logprob=lp,
                    prob=prob_sum,
                    token_id=first.token_id,
                    token_text=first.token_text,
                    token_bytes=first.token_bytes,
                )
            )
    merged.sort(key=lambda alt: (-alt.prob, -alt.logprob, alt.key))
    alts = tuple(merged)
    return TokenDistribution(
        alternatives=alts,
        requested_k=dist.requested_k,
        identity_mode=target_mode,
        certified_top_k=bool(
            dist.certified_top_k
            and target_mode == "token_id"
            and len(alts) == len(dist.alternatives)
        ),
        head_mass=dist.head_mass,
        tail_mass=dist.tail_mass,
        min_head_prob=alts[-1].prob,
        top1_key=alts[0].key,
        top1_prob=alts[0].prob,
        top1_margin=_compute_top1_margin(alts, dist.tail_mass),
        censored_count=dist.censored_count,
        repaired=dist.repaired,
        repair_magnitude=dist.repair_magnitude,
        sum_rounded=dist.sum_rounded,
    )


def align_distributions(
    ref: TokenDistribution,
    cand: TokenDistribution,
    *,
    common_k: int | None = None,
) -> tuple[TokenDistribution, TokenDistribution, IdentityMode, tuple[str, ...]]:
    """Align *ref* and *cand* to a common K and finest shared identity mode."""
    target_k = min(ref.requested_k, cand.requested_k) if common_k is None else common_k
    ref_k = truncate_distribution(ref, target_k)
    cand_k = truncate_distribution(cand, target_k)

    if ref_k.identity_mode == cand_k.identity_mode:
        return ref_k, cand_k, ref_k.identity_mode, ()

    shared_mode: IdentityMode | None = None
    for mode_lit in IDENTITY_MODE_RANK:
        if _supports_identity_mode(ref_k, mode_lit) and _supports_identity_mode(cand_k, mode_lit):
            shared_mode = mode_lit
            break
    if shared_mode is None:
        raise ValueError(
            f"Incompatible token identity modes: {ref_k.identity_mode!r} vs {cand_k.identity_mode!r}"
        )

    warnings: list[str] = []
    if shared_mode != ref_k.identity_mode or shared_mode != cand_k.identity_mode:
        warnings.append(
            f"Token identity downgraded from ({ref_k.identity_mode}, {cand_k.identity_mode}) "
            f"to shared mode {shared_mode}"
        )
    return (
        _rekey_distribution(ref_k, shared_mode),
        _rekey_distribution(cand_k, shared_mode),
        shared_mode,
        tuple(warnings),
    )


def binary_kl(p: float, q: float) -> float:
    """Exact Bernoulli KL divergence D_KL(Bern(p) || Bern(q)) in nats."""
    p = min(1.0, max(0.0, p))
    q = min(1.0, max(0.0, q))
    if p == q:
        return 0.0
    if p == 0.0:
        t1 = 0.0
    elif q == 0.0:
        return math.inf
    else:
        t1 = p * math.log(p / q)

    om_p = 1.0 - p
    om_q = 1.0 - q
    if om_p <= 0.0:
        t2 = 0.0
    elif om_q <= 0.0:
        return math.inf
    else:
        t2 = om_p * (math.log1p(-p) - math.log1p(-q))
    return max(0.0, t1 + t2)


def binary_jsd_bits(p: float, q: float) -> float:
    """Exact Bernoulli Jensen-Shannon divergence JSD(Bern(p) || Bern(q)) in bits."""
    p = min(1.0, max(0.0, p))
    q = min(1.0, max(0.0, q))
    if p == q:
        return 0.0
    m = 0.5 * (p + q)
    a1 = p * math.log(p / m) if p > 0.0 else 0.0
    a2 = (1.0 - p) * (math.log1p(-p) - math.log1p(-m)) if p < 1.0 else 0.0
    b1 = q * math.log(q / m) if q > 0.0 else 0.0
    b2 = (1.0 - q) * (math.log1p(-q) - math.log1p(-m)) if q < 1.0 else 0.0
    jsd_bits = 0.5 * (a1 + a2 + b1 + b2) / math.log(2.0)
    return min(1.0, max(0.0, jsd_bits))


def _safe_residual_epsilon(dist: TokenDistribution) -> float:
    if dist.censored_count > 0:
        base = _CENSORED_SAFE_BOUND_EPS
    elif dist.repaired:
        base = _MIN_SAFE_BOUND_EPS
    else:
        base = _FLOAT64_SUM_ROUNDING_TOLERANCE
    return min(1.0, max(dist.repair_magnitude, base))


def _waterfill_side(
    ref_probs: Sequence[float],
    target_probs: Sequence[float],
    r_ref: float,
    r_target: float,
    target_tail: float,
) -> tuple[list[float], float]:
    """Allocate up to *target_tail* from *r_target* onto *target_probs* to minimize partition KL/JSD."""
    if target_tail <= 0.0 or not ref_probs:
        return list(target_probs), r_target
    active = sorted(
        (i for i in range(len(ref_probs)) if ref_probs[i] > 0.0),
        key=lambda i: target_probs[i] / ref_probs[i],
    )
    if not active:
        return list(target_probs), r_target
    p_sum = 0.0
    q_sum = 0.0
    alpha = 0.0
    used_cnt = 0
    hit_eq = False
    for idx_pos, i in enumerate(active):
        p_sum += ref_probs[i]
        q_sum += target_probs[i]
        used_cnt = idx_pos + 1
        r_next = (
            target_probs[active[idx_pos + 1]] / ref_probs[active[idx_pos + 1]]
            if idx_pos + 1 < len(active)
            else float("inf")
        )
        alpha_cap = (target_tail + q_sum) / p_sum
        alpha_eq = ((r_target + q_sum) / (r_ref + p_sum)) if r_ref > 0.0 else alpha_cap
        hit_eq = alpha_eq <= alpha_cap
        cand = alpha_eq if hit_eq else alpha_cap
        if cand <= r_next:
            alpha = cand
            break
        alpha = cand

    updated = list(target_probs)
    delta_total = 0.0
    for i in active[:used_cnt]:
        delta = max(0.0, alpha * ref_probs[i] - target_probs[i])
        updated[i] = target_probs[i] + delta
        delta_total += delta
    if hit_eq and r_ref > 0.0:
        r_updated = alpha * r_ref
    else:
        r_updated = max(0.0, r_target - min(target_tail, delta_total))
    return updated, r_updated


def _relax_coarsened_partition(
    p_common: Sequence[float],
    q_common: Sequence[float],
    r_p: float,
    r_q: float,
    p_tail: float,
    q_tail: float,
) -> tuple[list[float], list[float], float, float]:
    """Minimize common+residual KL/JSD over hidden tail assignments on aliased surface keys."""
    pc, qc, rp, rq = list(p_common), list(q_common), r_p, r_q
    for _ in range(12):
        qc, rq = _waterfill_side(pc, q_common, rp, r_q, q_tail)
        pc, rp = _waterfill_side(qc, p_common, rq, r_p, p_tail)
    qc, rq = _waterfill_side(pc, q_common, rp, r_q, q_tail)
    return pc, qc, rp, rq


def _effective_tau(dist: TokenDistribution) -> float:
    if dist.min_head_prob > 0.0:
        return dist.min_head_prob
    if dist.tail_mass > 0.0 and dist.alternatives[-1].logprob > LOGPROB_SENTINEL_CENSORED:
        return _UNDERFLOW_PROB_FLOOR
    return 0.0


def compare_distributions(
    ref: TokenDistribution,
    cand: TokenDistribution,
    *,
    probe_id: str = "probe",
    stratum: str = "default",
    template_style: str = "plain",
    interface: str = "completions",
    common_k: int | None = None,
) -> PositionDrift:
    """Compute exact strengthened KL and JSD lower bounds plus companion metrics."""
    p_dist, q_dist, shared_mode, _ = align_distributions(ref, cand, common_k=common_k)

    p_map = {alt.key: alt for alt in p_dist.alternatives}
    q_map = {alt.key: alt for alt in q_dist.alternatives}
    q_ranks = {alt.key: idx for idx, alt in enumerate(q_dist.alternatives, start=1)}

    common_keys = [alt.key for alt in p_dist.alternatives if alt.key in q_map]
    a_alts = [alt for alt in p_dist.alternatives if alt.key not in q_map]
    b_alts = [alt for alt in q_dist.alternatives if alt.key not in p_map]

    r_p = min(1.0, math.fsum([alt.prob for alt in a_alts] + [p_dist.tail_mass]))
    r_q = min(1.0, math.fsum([alt.prob for alt in b_alts] + [q_dist.tail_mass]))

    numerically_uncertain = False
    # SUM_ROUNDED (unrepaired float32/float64 rounding overshoot) intentionally
    # regularizes rather than returning +inf so rounding noise never emits a false inf
    # (see test_tiny_sub_tolerance_tail_and_float32_overshoot_never_emit_false_inf).
    q_unrepaired_exact = (
        q_dist.integrity is DistributionIntegrity.EXACT and q_dist.censored_count == 0
    )

    p_common_orig = [p_map[key].prob for key in common_keys]
    q_common_orig = [q_map[key].prob for key in common_keys]
    if shared_mode != "token_id":
        p_common_eff, q_common_eff, rp_eff, rq_eff = _relax_coarsened_partition(
            p_common_orig,
            q_common_orig,
            r_p,
            r_q,
            p_dist.tail_mass,
            q_dist.tail_mass,
        )
    else:
        p_common_eff, q_common_eff, rp_eff, rq_eff = p_common_orig, q_common_orig, r_p, r_q

    # Common partition lower bound L_C
    head_kl_terms: list[float] = []
    for idx_c, key in enumerate(common_keys):
        pk = p_common_eff[idx_c]
        qk = q_common_eff[idx_c]
        if pk <= 0.0:
            continue
        if pk == p_common_orig[idx_c] and qk == q_common_orig[idx_c]:
            head_kl_terms.append(pk * (p_map[key].logprob - q_map[key].logprob))
        else:
            head_kl_terms.append(pk * (math.log(pk) - math.log(qk)))
    head_kl = math.fsum(head_kl_terms)

    if rp_eff == 0.0:
        res_kl = 0.0
    elif rq_eff > 0.0:
        res_kl = rp_eff * math.log(rp_eff / rq_eff)
    elif q_unrepaired_exact:
        res_kl = math.inf
    else:
        numerically_uncertain = True
        r_q_safe = _safe_residual_epsilon(q_dist)
        res_kl = rp_eff * math.log(rp_eff / r_q_safe)

    l_c = math.inf if math.isinf(res_kl) else max(0.0, head_kl + res_kl)

    # Common partition JSD lower bound
    jsd_c_terms: list[float] = []
    for pk, qk in zip(p_common_eff, q_common_eff, strict=True):
        mk = 0.5 * (pk + qk)
        if mk > 0.0:
            term = 0.0
            if pk > 0.0:
                term += 0.5 * pk * math.log(pk / mk)
            if qk > 0.0:
                term += 0.5 * qk * math.log(qk / mk)
            jsd_c_terms.append(term)
    m_r = 0.5 * (rp_eff + rq_eff)
    if m_r > 0.0:
        term = 0.0
        if rp_eff > 0.0:
            term += 0.5 * rp_eff * math.log(rp_eff / m_r)
        if rq_eff > 0.0:
            term += 0.5 * rq_eff * math.log(rq_eff / m_r)
        jsd_c_terms.append(term)
    jsd_c_bits = min(1.0, max(0.0, math.fsum(jsd_c_terms) / math.log(2.0)))

    # Prefix event bounds on A = S_P \ S_Q
    q_cert = q_dist.certified_top_k and q_dist.censored_count == 0 and shared_mode == "token_id"
    eps_q = q_dist.tail_mass
    if eps_q == 0.0 and not q_unrepaired_exact:
        eps_q_safe = _safe_residual_epsilon(q_dist)
        q_regularized = True
    else:
        eps_q_safe = eps_q
        q_regularized = False
    tau_q = _effective_tau(q_dist)

    l_a_max = 0.0
    jsd_a_max = 0.0
    a_prefix_probs: list[float] = []
    for j, alt in enumerate(a_alts, start=1):
        a_prefix_probs.append(alt.prob)
        a_j = min(1.0, math.fsum(a_prefix_probs))
        if q_cert and eps_q > 0.0:
            u_j = min(eps_q_safe, j * tau_q)
        else:
            u_j = eps_q_safe
        if q_regularized and a_j > 0.0 and eps_q == 0.0:
            numerically_uncertain = True
        q_ev = min(a_j, u_j)
        l_a = binary_kl(a_j, q_ev)
        if math.isinf(l_a):
            l_a_max = math.inf
        elif not math.isinf(l_a_max):
            l_a_max = max(l_a_max, l_a)
        jsd_a_max = max(jsd_a_max, binary_jsd_bits(a_j, q_ev))

    # Prefix event bounds on B = S_Q \ S_P
    p_cert = p_dist.certified_top_k and p_dist.censored_count == 0 and shared_mode == "token_id"
    eps_p = p_dist.tail_mass
    tau_p = _effective_tau(p_dist)
    q_safe_gap = _safe_residual_epsilon(q_dist) if not q_unrepaired_exact else 0.0

    l_b_max = 0.0
    jsd_b_max = 0.0
    b_prefix_probs: list[float] = []
    for j, alt in enumerate(b_alts, start=1):
        b_prefix_probs.append(alt.prob)
        b_j = min(1.0, math.fsum(b_prefix_probs))
        u_j = min(eps_p, j * tau_p) if p_cert else eps_p
        p_ev = min(b_j, u_j)
        if b_j >= 1.0 and not q_unrepaired_exact and p_ev < 1.0:
            numerically_uncertain = True
            b_j_eval = max(0.0, 1.0 - q_safe_gap)
            p_ev = min(b_j_eval, u_j)
        else:
            b_j_eval = b_j
        l_b = binary_kl(p_ev, b_j_eval)
        if math.isinf(l_b):
            l_b_max = math.inf
        elif not math.isinf(l_b_max):
            l_b_max = max(l_b_max, l_b)
        jsd_b_max = max(jsd_b_max, binary_jsd_bits(p_ev, b_j_eval))

    if math.isinf(l_c) or math.isinf(l_a_max) or math.isinf(l_b_max):
        kl_lb_nats = math.inf
    else:
        kl_lb_nats = max(0.0, l_c, l_a_max, l_b_max)
    jsd_lb_bits = min(1.0, max(0.0, jsd_c_bits, jsd_a_max, jsd_b_max))

    # Companion metrics
    ref_winner = p_dist.top1_key
    ref_winner_prob = p_dist.top1_prob
    cand_winner_alt = q_map.get(ref_winner)
    ref_winner_in_cand_topk = cand_winner_alt is not None
    ref_winner_cand_rank = q_ranks.get(ref_winner)

    if cand_winner_alt is not None:
        delta_refwinner_low = cand_winner_alt.prob - ref_winner_prob
        delta_refwinner_high = delta_refwinner_low
    else:
        if q_cert and eps_q > 0.0:
            u_winner = min(eps_q, tau_q)
        elif eps_q > 0.0 or q_unrepaired_exact:
            u_winner = eps_q
        else:
            numerically_uncertain = True
            u_winner = _safe_residual_epsilon(q_dist)
        delta_refwinner_low = -ref_winner_prob
        delta_refwinner_high = u_winner - ref_winner_prob

    ref_exclusive_mass = min(1.0, math.fsum(alt.prob for alt in a_alts))
    cand_exclusive_mass = min(1.0, math.fsum(alt.prob for alt in b_alts))

    return PositionDrift(
        probe_id=probe_id,
        stratum=stratum,
        template_style=template_style,
        interface=interface,
        kl_lb_nats=kl_lb_nats,
        jsd_lb_bits=jsd_lb_bits,
        same_top1=(p_dist.top1_key == q_dist.top1_key),
        near_tie=(p_dist.top1_margin < NEAR_TIE_MARGIN),
        ref_top1_key=p_dist.top1_key,
        cand_top1_key=q_dist.top1_key,
        ref_top1_prob=p_dist.top1_prob,
        cand_top1_prob=q_dist.top1_prob,
        ref_top1_margin=p_dist.top1_margin,
        ref_winner_in_cand_topk=ref_winner_in_cand_topk,
        ref_winner_cand_rank=ref_winner_cand_rank,
        delta_confidence=q_dist.top1_prob - p_dist.top1_prob,
        delta_refwinner_low=delta_refwinner_low,
        delta_refwinner_high=delta_refwinner_high,
        ref_tail_mass=p_dist.tail_mass,
        cand_tail_mass=q_dist.tail_mass,
        ref_exclusive_mass=ref_exclusive_mass,
        cand_exclusive_mass=cand_exclusive_mass,
        shared_token_count=len(common_keys),
        numerically_uncertain=numerically_uncertain,
        high_tail_uncertainty=(p_dist.tail_mass > HIGH_TAIL_UNCERTAINTY_THRESHOLD),
        common_k=p_dist.requested_k,
        identity_mode=shared_mode,
    )


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linearly interpolated quantile in [0.0, 1.0] on pre-sorted values (inf-safe)."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile must be in [0.0, 1.0], got {q!r}")
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    v_lo = sorted_values[lo]
    v_hi = sorted_values[hi]
    if lo == hi or v_lo == v_hi:
        return v_lo
    if math.isinf(v_hi) or math.isinf(v_lo):
        return math.inf
    return v_lo + (pos - lo) * (v_hi - v_lo)


def _mean_inf_safe(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot compute mean of an empty sequence")
    if any(math.isinf(v) for v in values):
        return math.inf
    return math.fsum(values) / len(values)


def summarize_stratum(stratum: str, positions: Sequence[PositionDrift]) -> StratumDriftSummary:
    """Summarize KL, JSD, and companion rates across *positions*."""
    if not positions:
        raise ValueError(f"Cannot summarize empty stratum {stratum!r}")
    n = len(positions)
    kls = sorted(pos.kl_lb_nats for pos in positions)
    jsds = sorted(pos.jsd_lb_bits for pos in positions)
    inf_count = sum(1 for v in kls if math.isinf(v))
    return StratumDriftSummary(
        stratum=stratum,
        count=n,
        mean_kl_lb_nats=_mean_inf_safe(kls),
        p50_kl_lb_nats=percentile(kls, 0.50),
        p95_kl_lb_nats=percentile(kls, 0.95),
        p99_kl_lb_nats=percentile(kls, 0.99),
        max_kl_lb_nats=kls[-1],
        mean_jsd_lb_bits=_mean_inf_safe(jsds),
        p50_jsd_lb_bits=percentile(jsds, 0.50),
        p95_jsd_lb_bits=percentile(jsds, 0.95),
        max_jsd_lb_bits=jsds[-1],
        top1_agreement_rate=sum(1 for p in positions if p.same_top1) / n,
        near_tie_rate=sum(1 for p in positions if p.near_tie) / n,
        ref_winner_in_cand_topk_rate=sum(1 for p in positions if p.ref_winner_in_cand_topk) / n,
        high_tail_uncertainty_rate=sum(1 for p in positions if p.high_tail_uncertainty) / n,
        mean_ref_tail_mass=math.fsum(p.ref_tail_mass for p in positions) / n,
        mean_cand_tail_mass=math.fsum(p.cand_tail_mass for p in positions) / n,
        numerically_uncertain_count=sum(1 for p in positions if p.numerically_uncertain),
        infinite_kl_count=inf_count,
    )


def summarize_drift(
    positions: Sequence[PositionDrift],
) -> tuple[tuple[StratumDriftSummary, ...], StratumDriftSummary, StratumDriftSummary]:
    """Compute per-stratum summaries plus weighted and macro overall summaries."""
    if not positions:
        raise ValueError("Cannot summarize empty position drift list")
    by_stratum: dict[str, list[PositionDrift]] = {}
    for pos in positions:
        by_stratum.setdefault(pos.stratum, []).append(pos)

    strata = tuple(summarize_stratum(name, items) for name, items in by_stratum.items())
    weighted = summarize_stratum("overall_weighted", positions)

    m = len(strata)
    macro = StratumDriftSummary(
        stratum="overall_macro",
        count=len(positions),
        mean_kl_lb_nats=_mean_inf_safe([s.mean_kl_lb_nats for s in strata]),
        p50_kl_lb_nats=_mean_inf_safe([s.p50_kl_lb_nats for s in strata]),
        p95_kl_lb_nats=_mean_inf_safe([s.p95_kl_lb_nats for s in strata]),
        p99_kl_lb_nats=_mean_inf_safe([s.p99_kl_lb_nats for s in strata]),
        max_kl_lb_nats=max(s.max_kl_lb_nats for s in strata),
        mean_jsd_lb_bits=math.fsum(s.mean_jsd_lb_bits for s in strata) / m,
        p50_jsd_lb_bits=math.fsum(s.p50_jsd_lb_bits for s in strata) / m,
        p95_jsd_lb_bits=math.fsum(s.p95_jsd_lb_bits for s in strata) / m,
        max_jsd_lb_bits=max(s.max_jsd_lb_bits for s in strata),
        top1_agreement_rate=math.fsum(s.top1_agreement_rate for s in strata) / m,
        near_tie_rate=math.fsum(s.near_tie_rate for s in strata) / m,
        ref_winner_in_cand_topk_rate=math.fsum(s.ref_winner_in_cand_topk_rate for s in strata) / m,
        high_tail_uncertainty_rate=math.fsum(s.high_tail_uncertainty_rate for s in strata) / m,
        mean_ref_tail_mass=math.fsum(s.mean_ref_tail_mass for s in strata) / m,
        mean_cand_tail_mass=math.fsum(s.mean_cand_tail_mass for s in strata) / m,
        numerically_uncertain_count=sum(s.numerically_uncertain_count for s in strata),
        infinite_kl_count=sum(s.infinite_kl_count for s in strata),
    )
    return strata, weighted, macro
