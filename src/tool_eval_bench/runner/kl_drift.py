"""Sequential KL drift capture and comparison runner.

Strictly depends only on ``domain``, ``runner``, and ``utils`` (never
``adapters``, ``storage``, ``application``, or ``cli``). The HTTP client is
injected via :class:`tool_eval_bench.domain.kl_drift.DistributionProbe`.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from enum import Enum

from tool_eval_bench.domain.engines import engine_profile, engine_profile_by_name
from tool_eval_bench.domain.kl_drift import (
    DRIFT_METRIC_VERSION,
    DRIFT_PACK_FORMAT_VERSION,
    DRIFT_PROBE_MANIFEST_VERSION,
    ComparisonScope,
    DistributionProbe,
    DriftComparison,
    DriftDeploymentInfo,
    DriftObservation,
    DriftPack,
    DriftProbeSpec,
    PositionDrift,
    TokenDistribution,
    compare_distributions,
    compute_probe_manifest_sha256,
    summarize_drift,
)
from tool_eval_bench.runner.kl_drift_fixtures import build_kl_drift_probes

ProgressCallback = Callable[[int, int, DriftObservation], Awaitable[None] | None]


class TokenizeMode(Enum):
    """State of prefix tokenization and token-ID replay during drift capture."""

    ENABLED = "enabled"
    UNAVAILABLE = "unavailable"
    IGNORED_BY_SERVER = "ignored_by_server"


class DriftCapabilityError(RuntimeError):
    """Raised when an endpoint fails KL drift capability or route preflight."""


class DriftAlignmentError(ValueError):
    """Raised when reference and candidate packs are incompatible for comparison."""


def _select_repeat_subset(probes: Sequence[DriftProbeSpec], subset_size: int) -> set[str]:
    """Select up to *subset_size* probe IDs spread across strata deterministically."""
    if subset_size <= 0 or not probes:
        return set()
    by_stratum: dict[str, list[str]] = {}
    for p in probes:
        by_stratum.setdefault(p.stratum, []).append(p.probe_id)
    selected: list[str] = []
    round_idx = 0
    while len(selected) < min(subset_size, len(probes)):
        added = False
        for ids in by_stratum.values():
            if round_idx < len(ids):
                selected.append(ids[round_idx])
                added = True
                if len(selected) >= subset_size:
                    break
        if not added:  # pragma: no cover
            break
        round_idx += 1
    return set(selected)


def _compute_self_repeat_kl(
    observations: Sequence[DriftObservation],
) -> tuple[float | None, int]:
    """Compute mean self-repeat KL lower bound without subtracting it from anything."""
    kls: list[float] = []
    for obs in observations:
        for rep in obs.repeats:
            drift = compare_distributions(
                obs.distribution,
                rep,
                probe_id=obs.probe_id,
                stratum=obs.stratum,
                template_style=obs.template_style,
                interface=obs.interface,
            )
            kls.append(drift.kl_lb_nats)
    if not kls:
        return None, 0
    if any(math.isinf(v) for v in kls):
        return math.inf, len(kls)
    return math.fsum(kls) / len(kls), len(kls)


async def run_drift_capture(
    probe_client: DistributionProbe,
    *,
    deployment: DriftDeploymentInfo,
    probes: Sequence[DriftProbeSpec] | None = None,
    k: int = 20,
    repeats: int = 1,
    repeat_subset_size: int = 6,
    reference_observations: Mapping[str, DriftObservation] | None = None,
    tokenize_prefixes: bool = True,
    on_progress: ProgressCallback | None = None,
) -> DriftPack:
    """Run capability preflight and capture sequential (concurrency=1) probe distributions."""
    if type(k) is not int or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")

    probe_tuple = tuple(probes) if probes is not None else build_kl_drift_probes()
    if not probe_tuple:
        raise ValueError("probes must not be empty")

    seen_ids: set[str] = set()
    for probe in probe_tuple:
        if probe.probe_id in seen_ids:
            raise ValueError(f"Duplicate probe_id in capture manifest: {probe.probe_id!r}")
        seen_ids.add(probe.probe_id)

    capability = await probe_client.probe_capability(k=k)
    if not capability.supported:
        raise DriftCapabilityError(
            capability.rejection_reason or "Endpoint failed KL drift capability preflight"
        )

    has_completion_probes = any(p.interface == "completions" for p in probe_tuple)
    if has_completion_probes and not (
        capability.supports_completions or capability.supports_native_completion
    ):
        raise DriftCapabilityError(
            "Endpoint does not support /v1/completions or /completion; "
            "mid-turn completion probes cannot fall back to /v1/chat/completions"
        )

    repeat_ids = _select_repeat_subset(probe_tuple, repeat_subset_size) if repeats > 1 else set()
    manifest_sha = compute_probe_manifest_sha256(probe_tuple)
    observations: list[DriftObservation] = []
    tokenize_mode = TokenizeMode.ENABLED if tokenize_prefixes else TokenizeMode.UNAVAILABLE

    total = len(probe_tuple)
    for idx, probe in enumerate(probe_tuple):
        ref_obs = reference_observations.get(probe.probe_id) if reference_observations else None
        prefix_ids = (
            ref_obs.prefix_ids
            if ref_obs is not None and tokenize_mode is TokenizeMode.ENABLED
            else None
        )

        if (
            prefix_ids is None
            and tokenize_mode is TokenizeMode.ENABLED
            and probe.interface == "completions"
            and capability.supports_token_id_input
        ):
            tok_ids = await probe_client.tokenize(probe.prompt_text)
            if tok_ids is None:
                tokenize_mode = TokenizeMode.UNAVAILABLE
            else:
                prefix_ids = tok_ids

        primary = await probe_client.capture_distribution(probe, k=k, prefix_ids=prefix_ids)
        used_prefix_ids = primary.prefix_ids
        if prefix_ids is not None and used_prefix_ids is None and probe.interface == "completions":
            tokenize_mode = TokenizeMode.IGNORED_BY_SERVER

        extra_repeats: list[TokenDistribution] = []
        if probe.probe_id in repeat_ids:
            for _ in range(repeats - 1):
                rep_sample = await probe_client.capture_distribution(
                    probe, k=k, prefix_ids=used_prefix_ids
                )
                extra_repeats.append(rep_sample.distribution)

        obs = DriftObservation(
            probe_id=probe.probe_id,
            stratum=probe.stratum,
            template_style=probe.template_style,
            interface=probe.interface,
            prompt_sha256=probe.prompt_sha256,
            distribution=primary.distribution,
            prefix_ids=used_prefix_ids,
            latency_ms=primary.latency_ms,
            repeats=tuple(extra_repeats),
        )
        observations.append(obs)
        if on_progress is not None:
            maybe = on_progress(idx + 1, total, obs)
            if maybe is not None:
                await maybe

    cap_warnings = list(capability.warnings)
    if tokenize_prefixes and tokenize_mode is TokenizeMode.UNAVAILABLE:
        cap_warnings.append(
            "Server /tokenize returned no prefix token IDs; fell back to text prompts."
        )
    elif tokenize_mode is TokenizeMode.IGNORED_BY_SERVER:
        cap_warnings.append(
            "Server ignored or rejected prefix_ids during capture; fell back to text prompts."
        )
    updated_capability = (
        replace(capability, warnings=tuple(cap_warnings))
        if len(cap_warnings) != len(capability.warnings)
        else capability
    )

    self_repeat_mean, self_repeat_pairs = _compute_self_repeat_kl(observations)
    updated_deployment = DriftDeploymentInfo(
        model=deployment.model,
        backend=deployment.backend,
        base_url=deployment.base_url,
        engine_name=deployment.engine_name,
        engine_version=deployment.engine_version,
        quantization=deployment.quantization,
        server_model_id=deployment.server_model_id,
        server_model_root=deployment.server_model_root,
        endpoint_identity=deployment.endpoint_identity,
        vocabulary_sha256=deployment.vocabulary_sha256,
        tokenizer_id=deployment.tokenizer_id,
        route_used=deployment.route_used or capability.route,
    )

    return DriftPack(
        format_version=DRIFT_PACK_FORMAT_VERSION,
        metric_version=DRIFT_METRIC_VERSION,
        probe_manifest_version=DRIFT_PROBE_MANIFEST_VERSION,
        probe_manifest_sha256=manifest_sha,
        created_at=datetime.now(timezone.utc).isoformat(),
        requested_k=k,
        identity_mode=capability.identity_mode,
        certified_top_k=capability.certified_top_k
        and all(obs.distribution.certified_top_k for obs in observations),
        deployment=updated_deployment,
        capability=updated_capability,
        probes=probe_tuple,
        observations=tuple(observations),
        self_repeat_kl_mean=self_repeat_mean,
        self_repeat_pair_count=self_repeat_pairs,
    )


def _canonical_engine_key(dep: DriftDeploymentInfo) -> str:
    if dep.engine_name:
        by_name = engine_profile_by_name(dep.engine_name)
        if by_name is not None:
            return by_name.key
        by_label = engine_profile(dep.engine_name)
        if by_label is not None:
            return by_label.key
        return dep.engine_name.strip().lower()
    if dep.backend:
        by_backend = engine_profile(dep.backend)
        if by_backend is not None:
            return by_backend.key
        return dep.backend.strip().lower()
    return "unknown"


def classify_comparison_scope(
    ref: DriftDeploymentInfo, cand: DriftDeploymentInfo
) -> ComparisonScope:
    """Classify drift comparison as ``same_engine_drift`` or ``cross_deployment_drift``."""
    ref_engine = _canonical_engine_key(ref)
    cand_engine = _canonical_engine_key(cand)
    if ref_engine in ("", "unknown") or cand_engine in ("", "unknown"):
        return "cross_deployment_drift"
    if ref_engine != cand_engine:
        return "cross_deployment_drift"
    if ref.engine_version and cand.engine_version and ref.engine_version != cand.engine_version:
        return "cross_deployment_drift"
    if ref.route_used and cand.route_used and ref.route_used != cand.route_used:
        return "cross_deployment_drift"
    return "same_engine_drift"


def run_drift_comparison(
    ref_pack: DriftPack,
    cand_pack: DriftPack,
) -> DriftComparison:
    """Compare aligned reference and candidate packs into exact KL/JSD drift metrics."""
    if ref_pack.format_version != DRIFT_PACK_FORMAT_VERSION:
        raise DriftAlignmentError(f"Unsupported reference format_version {ref_pack.format_version}")
    if cand_pack.format_version != DRIFT_PACK_FORMAT_VERSION:
        raise DriftAlignmentError(
            f"Unsupported candidate format_version {cand_pack.format_version}"
        )
    if ref_pack.metric_version != DRIFT_METRIC_VERSION:
        raise DriftAlignmentError(f"Unsupported reference metric_version {ref_pack.metric_version}")
    if cand_pack.metric_version != DRIFT_METRIC_VERSION:
        raise DriftAlignmentError(
            f"Unsupported candidate metric_version {cand_pack.metric_version}"
        )
    if ref_pack.probe_manifest_sha256 != cand_pack.probe_manifest_sha256:
        raise DriftAlignmentError(
            "Probe manifest SHA-256 mismatch between reference and candidate packs: "
            f"{ref_pack.probe_manifest_sha256} vs {cand_pack.probe_manifest_sha256}"
        )

    warnings: list[str] = []
    ref_vocab = ref_pack.deployment.vocabulary_sha256
    cand_vocab = cand_pack.deployment.vocabulary_sha256
    if ref_vocab is not None and cand_vocab is not None:
        if ref_vocab != cand_vocab:
            raise DriftAlignmentError(
                f"Vocabulary SHA-256 mismatch: reference {ref_vocab} vs candidate {cand_vocab}"
            )
    elif ref_vocab is not None or cand_vocab is not None:
        warnings.append(
            "vocabulary_sha256 is set on only one pack; tokenizer vocabulary match is unverified."
        )
    else:
        ref_tok = ref_pack.deployment.tokenizer_id
        cand_tok = cand_pack.deployment.tokenizer_id
        if ref_tok and cand_tok and ref_tok != cand_tok:
            warnings.append(
                f"Tokenizer ID differs between reference ({ref_tok}) and candidate ({cand_tok}) "
                "with no vocabulary_sha256 configured."
            )
        elif not ref_tok or not cand_tok:
            warnings.append(
                "vocabulary_sha256 and tokenizer_id are unset on both packs; shared token IDs are assumed unverified."
            )

    ref_by_id = {obs.probe_id: obs for obs in ref_pack.observations}
    cand_by_id = {obs.probe_id: obs for obs in cand_pack.observations}
    if set(ref_by_id) != set(cand_by_id):
        missing_cand = sorted(set(ref_by_id) - set(cand_by_id))
        missing_ref = sorted(set(cand_by_id) - set(ref_by_id))
        raise DriftAlignmentError(
            f"Probe ID set mismatch (missing in cand={missing_cand}, missing in ref={missing_ref})"
        )

    common_k = min(ref_pack.requested_k, cand_pack.requested_k)
    if ref_pack.requested_k != cand_pack.requested_k:
        warnings.append(
            f"Aligned requested_k from (ref={ref_pack.requested_k}, cand={cand_pack.requested_k}) "
            f"to common_k={common_k}."
        )

    positions: list[PositionDrift] = []
    prefix_mismatch_warned = False
    identity_modes_seen: set[str] = set()

    for probe in ref_pack.probes:
        ref_obs = ref_by_id[probe.probe_id]
        cand_obs = cand_by_id[probe.probe_id]
        if ref_obs.prompt_sha256 != cand_obs.prompt_sha256:
            raise DriftAlignmentError(
                f"prompt_sha256 mismatch on probe {probe.probe_id!r}: "
                f"{ref_obs.prompt_sha256} vs {cand_obs.prompt_sha256}"
            )
        if ref_obs.prefix_ids is not None and cand_obs.prefix_ids is not None:
            if ref_obs.prefix_ids != cand_obs.prefix_ids:
                raise DriftAlignmentError(f"prefix_ids mismatch on probe {probe.probe_id!r}")
        elif (ref_obs.prefix_ids is None) != (cand_obs.prefix_ids is None):
            if not prefix_mismatch_warned:
                warnings.append(
                    "prefix_ids present on only one pack; aligned via prompt_sha256 text."
                )
                prefix_mismatch_warned = True

        pos = compare_distributions(
            ref_obs.distribution,
            cand_obs.distribution,
            probe_id=probe.probe_id,
            stratum=probe.stratum,
            template_style=probe.template_style,
            interface=probe.interface,
            common_k=common_k,
        )
        identity_modes_seen.add(pos.identity_mode)
        positions.append(pos)

    if not positions:  # pragma: no cover
        raise DriftAlignmentError("No aligned positions to compare")

    if len(identity_modes_seen) == 1:
        comparison_identity_mode = next(iter(identity_modes_seen))
    else:
        comparison_identity_mode = ",".join(sorted(identity_modes_seen))
        warnings.append(f"Mixed token identity modes across interfaces: {comparison_identity_mode}")

    strata, weighted, macro = summarize_drift(positions)
    scope = classify_comparison_scope(ref_pack.deployment, cand_pack.deployment)

    return DriftComparison(
        metric_version=DRIFT_METRIC_VERSION,
        format_version=DRIFT_PACK_FORMAT_VERSION,
        probe_manifest_sha256=ref_pack.probe_manifest_sha256,
        comparison_scope=scope,
        ref_deployment=ref_pack.deployment,
        cand_deployment=cand_pack.deployment,
        common_k=common_k,
        identity_mode=comparison_identity_mode,
        total_positions=len(positions),
        positions=tuple(positions),
        strata=strata,
        overall_weighted=weighted,
        overall_macro=macro,
        ref_self_repeat_kl_mean=ref_pack.self_repeat_kl_mean,
        cand_self_repeat_kl_mean=cand_pack.self_repeat_kl_mean,
        warnings=tuple(warnings),
    )
