"""Application workflows for KL drift pack capture, live comparison, and offline diffing.

Composes ``adapters``, ``domain``, ``runner``, ``storage``, and ``utils`` while
keeping ``runner`` free of persistence/HTTP dependencies and preserving strict
write-then-persist ordering plus URL/secret redaction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tool_eval_bench.adapters.kl_client import (
    DriftRoute,
    HTTPDriftClient,
    validate_neutral_sampling,
)
from tool_eval_bench.application.mode_runs import FinalizedRun, ModeRun, finalize_mode_run
from tool_eval_bench.domain.kl_drift import (
    DriftComparison,
    DriftDeploymentInfo,
    DriftPack,
    DriftProbeSpec,
    PositionDrift,
    StratumDriftSummary,
)
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.redaction import is_sensitive_key, redact_url, redact_urls
from tool_eval_bench.runner.kl_drift import (
    ProgressCallback,
    run_drift_capture,
    run_drift_comparison,
)
from tool_eval_bench.runner.kl_drift_fixtures import build_kl_drift_probes
from tool_eval_bench.storage.kl_pack import load_drift_pack, save_drift_pack
from tool_eval_bench.storage.reports._common import _code_cell, _markdown_table_cell
from tool_eval_bench.storage.reports.mode import ModeReport
from tool_eval_bench.utils.metadata import collect_run_context
from tool_eval_bench.utils.urls import endpoint_identity


@dataclass(frozen=True, slots=True)
class DriftCaptureResult:
    """Result of capturing and saving a ``.kl.json.gz`` reference/candidate pack."""

    pack: DriftPack
    path: Path
    content_sha256: str


@dataclass(frozen=True, slots=True)
class DriftLiveResult:
    """Result of comparing a live server against a saved reference pack."""

    comparison: DriftComparison
    ref_pack: DriftPack
    cand_pack: DriftPack
    finalized: FinalizedRun
    cand_pack_path: Path | None = None


def _json_safe_float(value: float | None) -> tuple[float | None, bool]:
    if value is None:
        return None, False
    if math.isinf(value):
        return None, True
    return value, False


def _deployment_to_dict(dep: DriftDeploymentInfo) -> dict[str, Any]:
    return {
        "model": dep.model,
        "backend": dep.backend,
        "base_url": redact_url(dep.base_url),
        "engine_name": dep.engine_name,
        "engine_version": dep.engine_version,
        "quantization": dep.quantization,
        "server_model_id": dep.server_model_id,
        "server_model_root": dep.server_model_root,
        "endpoint_identity": dep.endpoint_identity,
        "vocabulary_sha256": dep.vocabulary_sha256,
        "tokenizer_id": dep.tokenizer_id,
        "route_used": dep.route_used,
    }


def _stratum_to_dict(summary: StratumDriftSummary) -> dict[str, Any]:
    mean_kl, mean_inf = _json_safe_float(summary.mean_kl_lb_nats)
    p50_kl, p50_inf = _json_safe_float(summary.p50_kl_lb_nats)
    p95_kl, p95_inf = _json_safe_float(summary.p95_kl_lb_nats)
    p99_kl, p99_inf = _json_safe_float(summary.p99_kl_lb_nats)
    max_kl, max_inf = _json_safe_float(summary.max_kl_lb_nats)
    return {
        "stratum": summary.stratum,
        "count": summary.count,
        "mean_kl_lb_nats": mean_kl,
        "mean_kl_lb_is_infinite": mean_inf,
        "p50_kl_lb_nats": p50_kl,
        "p50_kl_lb_is_infinite": p50_inf,
        "p95_kl_lb_nats": p95_kl,
        "p95_kl_lb_is_infinite": p95_inf,
        "p99_kl_lb_nats": p99_kl,
        "p99_kl_lb_is_infinite": p99_inf,
        "max_kl_lb_nats": max_kl,
        "max_kl_lb_is_infinite": max_inf,
        "mean_jsd_lb_bits": summary.mean_jsd_lb_bits,
        "p50_jsd_lb_bits": summary.p50_jsd_lb_bits,
        "p95_jsd_lb_bits": summary.p95_jsd_lb_bits,
        "max_jsd_lb_bits": summary.max_jsd_lb_bits,
        "top1_agreement_rate": summary.top1_agreement_rate,
        "near_tie_rate": summary.near_tie_rate,
        "ref_winner_in_cand_topk_rate": summary.ref_winner_in_cand_topk_rate,
        "high_tail_uncertainty_rate": summary.high_tail_uncertainty_rate,
        "mean_ref_tail_mass": summary.mean_ref_tail_mass,
        "mean_cand_tail_mass": summary.mean_cand_tail_mass,
        "numerically_uncertain_count": summary.numerically_uncertain_count,
        "infinite_kl_count": summary.infinite_kl_count,
    }


def _position_to_dict(pos: PositionDrift) -> dict[str, Any]:
    kl_val, kl_inf = _json_safe_float(pos.kl_lb_nats)
    return {
        "probe_id": pos.probe_id,
        "stratum": pos.stratum,
        "template_style": pos.template_style,
        "interface": pos.interface,
        "kl_lb_nats": kl_val,
        "kl_lb_is_infinite": kl_inf,
        "jsd_lb_bits": pos.jsd_lb_bits,
        "same_top1": pos.same_top1,
        "near_tie": pos.near_tie,
        "ref_top1_key": pos.ref_top1_key,
        "cand_top1_key": pos.cand_top1_key,
        "ref_top1_prob": pos.ref_top1_prob,
        "cand_top1_prob": pos.cand_top1_prob,
        "ref_top1_margin": pos.ref_top1_margin,
        "ref_winner_in_cand_topk": pos.ref_winner_in_cand_topk,
        "ref_winner_cand_rank": pos.ref_winner_cand_rank,
        "delta_confidence": pos.delta_confidence,
        "delta_refwinner_low": pos.delta_refwinner_low,
        "delta_refwinner_high": pos.delta_refwinner_high,
        "ref_tail_mass": pos.ref_tail_mass,
        "cand_tail_mass": pos.cand_tail_mass,
        "ref_exclusive_mass": pos.ref_exclusive_mass,
        "cand_exclusive_mass": pos.cand_exclusive_mass,
        "shared_token_count": pos.shared_token_count,
        "numerically_uncertain": pos.numerically_uncertain,
        "high_tail_uncertainty": pos.high_tail_uncertainty,
        "common_k": pos.common_k,
        "identity_mode": pos.identity_mode,
    }


def comparison_to_dict(comparison: DriftComparison) -> dict[str, Any]:
    """Convert a ``DriftComparison`` into a strict-JSON, URL-redacted dictionary."""
    ref_rep, ref_rep_inf = _json_safe_float(comparison.ref_self_repeat_kl_mean)
    cand_rep, cand_rep_inf = _json_safe_float(comparison.cand_self_repeat_kl_mean)
    return {
        "metric_version": comparison.metric_version,
        "format_version": comparison.format_version,
        "probe_manifest_sha256": comparison.probe_manifest_sha256,
        "comparison_scope": comparison.comparison_scope,
        "ref_deployment": _deployment_to_dict(comparison.ref_deployment),
        "cand_deployment": _deployment_to_dict(comparison.cand_deployment),
        "common_k": comparison.common_k,
        "identity_mode": comparison.identity_mode,
        "total_positions": comparison.total_positions,
        "overall_weighted": _stratum_to_dict(comparison.overall_weighted),
        "overall_macro": _stratum_to_dict(comparison.overall_macro),
        "strata": [_stratum_to_dict(s) for s in comparison.strata],
        "positions": [_position_to_dict(p) for p in comparison.positions],
        "ref_self_repeat_kl_mean": ref_rep,
        "ref_self_repeat_kl_is_infinite": ref_rep_inf,
        "cand_self_repeat_kl_mean": cand_rep,
        "cand_self_repeat_kl_is_infinite": cand_rep_inf,
        "warnings": [redact_urls(w) for w in comparison.warnings],
    }


def _sanitize_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Strip sensitive credential keys and redact URLs in values."""
    clean: dict[str, Any] = {}
    for key, val in mapping.items():
        if is_sensitive_key(key):
            continue
        if isinstance(val, str):
            clean[key] = redact_urls(val)
        elif isinstance(val, Mapping):
            clean[key] = _sanitize_mapping(val)
        else:
            clean[key] = val
    return clean


def _fmt_nats(val: float) -> str:
    return "inf" if math.isinf(val) else f"{val:.4f}"


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _fmt_opt_nats(val: float | None) -> str:
    if val is None:
        return "n/a (repeats=1)"
    return f"{_fmt_nats(val)} nats (baseline noise, not subtracted)"


def build_drift_mode_report(
    comparison: DriftComparison,
    *,
    label: str | None = None,
    ref_pack_sha256: str = "",
    cand_pack_sha256: str = "",
) -> ModeReport:
    """Build a URL-redacted ``ModeReport`` summarizing a live KL drift comparison."""
    ref_dep = comparison.ref_deployment
    cand_dep = comparison.cand_deployment

    header: list[str] = [
        f"- **Server**: `{redact_url(cand_dep.base_url)}`",
        f"- **Comparison Scope**: `{comparison.comparison_scope}`",
        (
            f"- **Reference**: `{ref_dep.model}` ({ref_dep.backend}"
            f"{', ' + ref_dep.engine_name if ref_dep.engine_name else ''}"
            f"{', ' + ref_dep.quantization if ref_dep.quantization else ''})"
        ),
        (
            f"- **Candidate**: `{cand_dep.model}` ({cand_dep.backend}"
            f"{', ' + cand_dep.engine_name if cand_dep.engine_name else ''}"
            f"{', ' + cand_dep.quantization if cand_dep.quantization else ''})"
        ),
        f"- **Common K / Identity**: `k={comparison.common_k}`, `{comparison.identity_mode}`",
        f"- **Probe Manifest SHA-256**: `{comparison.probe_manifest_sha256}`",
        f"- **Ref Self-Repeat KL**: {_fmt_opt_nats(comparison.ref_self_repeat_kl_mean)}",
        f"- **Cand Self-Repeat KL**: {_fmt_opt_nats(comparison.cand_self_repeat_kl_mean)}",
    ]
    if ref_pack_sha256:
        header.append(f"- **Reference Pack SHA-256**: `{ref_pack_sha256}`")
    if cand_pack_sha256:
        header.append(f"- **Candidate Pack SHA-256**: `{cand_pack_sha256}`")

    body: list[str] = [
        "## Overall Summary",
        "",
        "| Aggregation | n | p50 KL (nats) | p95 KL (nats) | p99 KL (nats) | Max KL (nats) | Mean JSD (bits) | Top-1 Agree | Near-Tie | Ref Win in K | High Tail Unc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in (comparison.overall_weighted, comparison.overall_macro):
        body.append(
            f"| {summary.stratum} | {summary.count} | {_fmt_nats(summary.p50_kl_lb_nats)} "
            f"| {_fmt_nats(summary.p95_kl_lb_nats)} | {_fmt_nats(summary.p99_kl_lb_nats)} "
            f"| {_fmt_nats(summary.max_kl_lb_nats)} | {summary.mean_jsd_lb_bits:.4f} "
            f"| {_fmt_pct(summary.top1_agreement_rate)} | {_fmt_pct(summary.near_tie_rate)} "
            f"| {_fmt_pct(summary.ref_winner_in_cand_topk_rate)} "
            f"| {_fmt_pct(summary.high_tail_uncertainty_rate)} |"
        )

    body.extend(
        [
            "",
            "## Stratum Breakdown",
            "",
            "| Stratum | n | p50 KL (nats) | p95 KL (nats) | Max KL (nats) | Mean JSD (bits) | Top-1 Agree | Ref Tail | Cand Tail | Inf | Uncertain |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for st in comparison.strata:
        body.append(
            f"| {st.stratum} | {st.count} | {_fmt_nats(st.p50_kl_lb_nats)} "
            f"| {_fmt_nats(st.p95_kl_lb_nats)} | {_fmt_nats(st.max_kl_lb_nats)} "
            f"| {st.mean_jsd_lb_bits:.4f} | {_fmt_pct(st.top1_agreement_rate)} "
            f"| {_fmt_pct(st.mean_ref_tail_mass)} | {_fmt_pct(st.mean_cand_tail_mass)} "
            f"| {st.infinite_kl_count} | {st.numerically_uncertain_count} |"
        )

    top_drifted = sorted(
        comparison.positions,
        key=lambda p: (0 if math.isinf(p.kl_lb_nats) else 1, -p.kl_lb_nats, p.probe_id),
    )[:10]
    body.extend(
        [
            "",
            "## Top Drifted Positions",
            "",
            "| Probe ID | Stratum | Style | KL LB (nats) | JSD LB (bits) | Same Top-1 | Ref Top-1 | Cand Top-1 |",
            "|---|---|---|---:|---:|---|---|---|",
        ]
    )
    for pos in top_drifted:
        body.append(
            f"| {_code_cell(pos.probe_id)} | {_markdown_table_cell(pos.stratum)} "
            f"| {_markdown_table_cell(pos.template_style)} | {_fmt_nats(pos.kl_lb_nats)} "
            f"| {pos.jsd_lb_bits:.4f} | {'yes' if pos.same_top1 else 'no'} "
            f"| {_code_cell(pos.ref_top1_key)} | {_code_cell(pos.cand_top1_key)} |"
        )

    if comparison.warnings:
        body.extend(["", "## Warnings", ""])
        for warning in comparison.warnings:
            body.append(f"- {redact_urls(warning)}")
    body.append("")

    return ModeReport(
        title="Token-Distribution KL Drift",
        display_name=cand_dep.model,
        mode="kl-drift",
        label=label,
        header=tuple(header),
        body=tuple(body),
    )


async def _build_deployment_info(
    *,
    model: str,
    backend: str,
    base_url: str,
    api_key: str | None,
    probe_engine: bool,
    run_context: RunContext | None,
    vocabulary_sha256: str | None = None,
    tokenizer_id: str | None = None,
) -> tuple[DriftDeploymentInfo, RunContext]:
    ctx = run_context
    if ctx is None:
        ctx = await collect_run_context(
            model=model,
            backend=backend,
            base_url=base_url,
            api_key=api_key,
            temperature=1.0,
            max_turns=1,
            scenario_selector="kl-drift",
            redact_url=True,
            probe_engine=probe_engine,
        )
    dep = DriftDeploymentInfo(
        model=model,
        backend=backend,
        base_url=redact_url(base_url),
        engine_name=ctx.engine_name,
        engine_version=ctx.engine_version,
        quantization=ctx.quantization,
        server_model_id=ctx.server_model_id,
        server_model_root=ctx.server_model_root,
        endpoint_identity=endpoint_identity(base_url),
        vocabulary_sha256=vocabulary_sha256,
        tokenizer_id=tokenizer_id,
    )
    return dep, ctx


async def capture_drift_pack(
    *,
    model: str,
    base_url: str,
    output_path: str | Path,
    backend: str = "unknown",
    api_key: str | None = None,
    k: int = 20,
    repeats: int = 1,
    repeat_subset_size: int = 6,
    depths: Sequence[int] = (0,),
    strata: Sequence[str] | None = None,
    template_styles: Sequence[str] | None = None,
    route: DriftRoute | None = None,
    timeout: float = 30.0,
    headers: Mapping[str, str] | None = None,
    extra_params: Mapping[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    probe_engine: bool = True,
    run_context: RunContext | None = None,
    vocabulary_sha256: str | None = None,
    tokenizer_id: str | None = None,
    reference_pack_path: str | Path | None = None,
    tokenize_prefixes: bool = True,
    on_progress: ProgressCallback | None = None,
) -> DriftCaptureResult:
    """Capture a reference or candidate KL drift pack and write ``.kl.json.gz``."""
    validate_neutral_sampling(extra_params)

    ref_pack: DriftPack | None = (
        load_drift_pack(reference_pack_path) if reference_pack_path is not None else None
    )
    dep, ctx = await _build_deployment_info(
        model=model,
        backend=backend,
        base_url=base_url,
        api_key=api_key,
        probe_engine=probe_engine and transport is None,
        run_context=run_context,
        vocabulary_sha256=vocabulary_sha256,
        tokenizer_id=tokenizer_id,
    )

    probes: tuple[DriftProbeSpec, ...] = (
        ref_pack.probes
        if ref_pack is not None
        else build_kl_drift_probes(
            depths=depths,
            strata=strata,
            template_styles=template_styles,
            max_context_tokens=ctx.max_model_len,
        )
    )
    ref_obs_map = (
        {obs.probe_id: obs for obs in ref_pack.observations} if ref_pack is not None else None
    )

    async with HTTPDriftClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        backend=backend,
        route=route,
        timeout=timeout,
        transport=transport,
        headers=headers,
        extra_params=extra_params,
    ) as client:
        pack = await run_drift_capture(
            client,
            deployment=dep,
            probes=probes,
            k=k,
            repeats=repeats,
            repeat_subset_size=repeat_subset_size,
            reference_observations=ref_obs_map,
            tokenize_prefixes=tokenize_prefixes,
            on_progress=on_progress,
        )

    target = Path(output_path)
    digest = save_drift_pack(target, pack)
    saved_pack = DriftPack(
        format_version=pack.format_version,
        metric_version=pack.metric_version,
        probe_manifest_version=pack.probe_manifest_version,
        probe_manifest_sha256=pack.probe_manifest_sha256,
        created_at=pack.created_at,
        requested_k=pack.requested_k,
        identity_mode=pack.identity_mode,
        certified_top_k=pack.certified_top_k,
        deployment=pack.deployment,
        capability=pack.capability,
        probes=pack.probes,
        observations=pack.observations,
        self_repeat_kl_mean=pack.self_repeat_kl_mean,
        self_repeat_pair_count=pack.self_repeat_pair_count,
        content_sha256=digest,
    )
    return DriftCaptureResult(pack=saved_pack, path=target, content_sha256=digest)


async def compare_live_drift(
    *,
    reference_pack_path: str | Path,
    model: str,
    base_url: str,
    backend: str = "unknown",
    api_key: str | None = None,
    k: int | None = None,
    repeats: int = 1,
    repeat_subset_size: int = 6,
    route: DriftRoute | None = None,
    timeout: float = 30.0,
    headers: Mapping[str, str] | None = None,
    extra_params: Mapping[str, Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    probe_engine: bool = True,
    output_dir: str | None = None,
    label: str | None = None,
    save_candidate_path: str | Path | None = None,
    run_context: RunContext | None = None,
    vocabulary_sha256: str | None = None,
    tokenizer_id: str | None = None,
    tokenize_prefixes: bool = True,
    on_progress: ProgressCallback | None = None,
) -> DriftLiveResult:
    """Compare a live endpoint against a saved reference pack and persist via ``finalize_mode_run``."""
    validate_neutral_sampling(extra_params)
    ref_pack = load_drift_pack(reference_pack_path)
    eff_k = ref_pack.requested_k if k is None else k

    dep, ctx = await _build_deployment_info(
        model=model,
        backend=backend,
        base_url=base_url,
        api_key=api_key,
        probe_engine=probe_engine and transport is None,
        run_context=run_context,
        vocabulary_sha256=vocabulary_sha256,
        tokenizer_id=tokenizer_id,
    )
    ref_obs_map = {obs.probe_id: obs for obs in ref_pack.observations}

    async with HTTPDriftClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        backend=backend,
        route=route,
        timeout=timeout,
        transport=transport,
        headers=headers,
        extra_params=extra_params,
    ) as client:
        cand_pack = await run_drift_capture(
            client,
            deployment=dep,
            probes=ref_pack.probes,
            k=eff_k,
            repeats=repeats,
            repeat_subset_size=repeat_subset_size,
            reference_observations=ref_obs_map,
            tokenize_prefixes=tokenize_prefixes,
            on_progress=on_progress,
        )

    cand_path: Path | None = None
    cand_sha = ""
    if save_candidate_path is not None:
        cand_path = Path(save_candidate_path)
        cand_sha = save_drift_pack(cand_path, cand_pack)
        cand_pack = DriftPack(
            format_version=cand_pack.format_version,
            metric_version=cand_pack.metric_version,
            probe_manifest_version=cand_pack.probe_manifest_version,
            probe_manifest_sha256=cand_pack.probe_manifest_sha256,
            created_at=cand_pack.created_at,
            requested_k=cand_pack.requested_k,
            identity_mode=cand_pack.identity_mode,
            certified_top_k=cand_pack.certified_top_k,
            deployment=cand_pack.deployment,
            capability=cand_pack.capability,
            probes=cand_pack.probes,
            observations=cand_pack.observations,
            self_repeat_kl_mean=cand_pack.self_repeat_kl_mean,
            self_repeat_pair_count=cand_pack.self_repeat_pair_count,
            content_sha256=cand_sha,
        )

    comparison = run_drift_comparison(ref_pack, cand_pack)
    report = build_drift_mode_report(
        comparison,
        label=label,
        ref_pack_sha256=ref_pack.content_sha256,
        cand_pack_sha256=cand_sha,
    )

    config: dict[str, Any] = _sanitize_mapping(
        {
            "model": model,
            "backend": backend,
            "base_url": base_url,
            "mode": "kl-drift",
            "requested_k": eff_k,
            "common_k": comparison.common_k,
            "repeats": repeats,
            "comparison_scope": comparison.comparison_scope,
            "probe_manifest_sha256": comparison.probe_manifest_sha256,
            "ref_pack_sha256": ref_pack.content_sha256,
            "ref_model": ref_pack.deployment.model,
            "ref_backend": ref_pack.deployment.backend,
            "ref_endpoint_identity": ref_pack.deployment.endpoint_identity,
        }
    )
    # Keep raw base_url for finalize_mode_run's with_config_fingerprint to compute
    # endpoint_identity before redacting config["base_url"].
    config["base_url"] = base_url

    scores = comparison_to_dict(comparison)
    run = ModeRun(
        run_type="kl-drift",
        config=config,
        scores=scores,
        status="completed",
    )
    finalized = finalize_mode_run(
        run,
        report,
        run_context=ctx,
        output_dir=output_dir,
    )
    return DriftLiveResult(
        comparison=comparison,
        ref_pack=ref_pack,
        cand_pack=cand_pack,
        finalized=finalized,
        cand_pack_path=cand_path,
    )


def diff_drift_packs(
    ref_path: str | Path,
    cand_path: str | Path,
) -> DriftComparison:
    """Strictly offline pack comparison: zero HTTP calls, zero SQLite writes."""
    ref_pack = load_drift_pack(ref_path)
    cand_pack = load_drift_pack(cand_path)
    return run_drift_comparison(ref_pack, cand_pack)
