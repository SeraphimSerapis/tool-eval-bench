"""Checksummed, deterministic gzip persistence for KL drift distribution packs."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.kl_drift import (
    DRIFT_METRIC_VERSION,
    DRIFT_PACK_FORMAT_VERSION,
    DRIFT_PROBE_MANIFEST_VERSION,
    IDENTITY_MODE_RANK,
    DriftCapability,
    DriftDeploymentInfo,
    DriftObservation,
    DriftPack,
    DriftProbeSpec,
    IdentityMode,
    ProbeInterface,
    TokenAlternative,
    TokenDistribution,
    build_token_distribution,
    compute_probe_manifest_sha256,
    compute_prompt_sha256,
)
from tool_eval_bench.domain.redaction import redact_url

MAX_PACK_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024


class DriftPackError(ValueError):
    """Raised when a KL drift pack fails I/O bounds, integrity, or schema checks."""


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_pack_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over uncompressed pack content excluding ``content_sha256``."""
    stripped = {k: v for k, v in payload.items() if k != "content_sha256"}
    return hashlib.sha256(_canonical_json_bytes(stripped)).hexdigest()


def _alt_to_dict(alt: TokenAlternative) -> dict[str, Any]:
    out: dict[str, Any] = {
        "key": alt.key,
        "logprob": alt.logprob,
        "prob": alt.prob,
    }
    if alt.token_id is not None:
        out["token_id"] = alt.token_id
    if alt.token_text is not None:
        out["token_text"] = alt.token_text
    if alt.token_bytes is not None:
        out["token_bytes_hex"] = alt.token_bytes.hex()
    return out


def _dist_to_dict(dist: TokenDistribution) -> dict[str, Any]:
    return {
        "alternatives": [_alt_to_dict(alt) for alt in dist.alternatives],
        "requested_k": dist.requested_k,
        "identity_mode": dist.identity_mode,
        "certified_top_k": dist.certified_top_k,
        "head_mass": dist.head_mass,
        "tail_mass": dist.tail_mass,
        "min_head_prob": dist.min_head_prob,
        "top1_key": dist.top1_key,
        "top1_prob": dist.top1_prob,
        "top1_margin": dist.top1_margin,
        "censored_count": dist.censored_count,
        "repaired": dist.repaired,
        "repair_magnitude": dist.repair_magnitude,
    }


def _probe_to_dict(probe: DriftProbeSpec) -> dict[str, Any]:
    return {
        "probe_id": probe.probe_id,
        "stratum": probe.stratum,
        "template_style": probe.template_style,
        "interface": probe.interface,
        "prompt_text": probe.prompt_text,
        "prompt_sha256": probe.prompt_sha256,
        "messages": [{"role": r, "content": c} for r, c in probe.messages],
        "depth": probe.depth,
        "description": probe.description,
    }


def _obs_to_dict(obs: DriftObservation) -> dict[str, Any]:
    out: dict[str, Any] = {
        "probe_id": obs.probe_id,
        "stratum": obs.stratum,
        "template_style": obs.template_style,
        "interface": obs.interface,
        "prompt_sha256": obs.prompt_sha256,
        "distribution": _dist_to_dict(obs.distribution),
        "latency_ms": obs.latency_ms,
        "repeats": [_dist_to_dict(rep) for rep in obs.repeats],
    }
    if obs.prefix_ids is not None:
        out["prefix_ids"] = list(obs.prefix_ids)
    return out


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


def _capability_to_dict(cap: DriftCapability) -> dict[str, Any]:
    return {
        "supported": cap.supported,
        "route": cap.route,
        "identity_mode": cap.identity_mode,
        "certified_top_k": cap.certified_top_k,
        "supports_token_id_input": cap.supports_token_id_input,
        "supports_completions": cap.supports_completions,
        "supports_native_completion": cap.supports_native_completion,
        "supports_chat_turn_start": cap.supports_chat_turn_start,
        "max_top_logprobs": cap.max_top_logprobs,
        "raw_logprobs": cap.raw_logprobs,
        "logprobs_kind": cap.logprobs_kind,
        "warnings": list(cap.warnings),
        "rejection_reason": cap.rejection_reason,
    }


def pack_to_payload(pack: DriftPack) -> dict[str, Any]:
    """Serialize *pack* to a JSON-safe, URL-redacted dictionary with fresh checksum."""
    repeat_val, repeat_is_inf = encode_kl_scalar(pack.self_repeat_kl_mean)
    payload: dict[str, Any] = {
        "format_version": pack.format_version,
        "metric_version": pack.metric_version,
        "probe_manifest_version": pack.probe_manifest_version,
        "probe_manifest_sha256": pack.probe_manifest_sha256,
        "created_at": pack.created_at,
        "requested_k": pack.requested_k,
        "identity_mode": pack.identity_mode,
        "certified_top_k": pack.certified_top_k,
        "deployment": _deployment_to_dict(pack.deployment),
        "capability": _capability_to_dict(pack.capability),
        "probes": [_probe_to_dict(p) for p in pack.probes],
        "observations": [_obs_to_dict(o) for o in pack.observations],
        "self_repeat_kl_mean": repeat_val,
        "self_repeat_kl_is_infinite": repeat_is_inf,
        "self_repeat_pair_count": pack.self_repeat_pair_count,
    }
    payload["content_sha256"] = compute_pack_sha256(payload)
    return payload


def save_drift_pack(path: str | Path, pack: DriftPack) -> str:
    """Write *pack* deterministically to *path* (gzip ``mtime=0``) and return its SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = pack_to_payload(pack)
    raw = _canonical_json_bytes(payload)
    if len(raw) > MAX_PACK_UNCOMPRESSED_BYTES:
        raise DriftPackError(
            f"Serialized drift pack ({len(raw)} bytes) exceeds {MAX_PACK_UNCOMPRESSED_BYTES} bytes"
        )
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    target.write_bytes(compressed)
    return str(payload["content_sha256"])


def _require_dict(value: object, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DriftPackError(f"Expected object for {what}, got {type(value).__name__}")
    return value


def _require_list(value: object, what: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise DriftPackError(f"Expected list for {what}, got {type(value).__name__}")
    return value


def _require_int(value: object, what: str) -> int:
    if type(value) is not int:
        raise DriftPackError(f"Expected int for {what}, got {value!r}")
    return value


def _require_bool(value: object, what: str) -> bool:
    if type(value) is not bool:
        raise DriftPackError(f"Expected bool for {what}, got {value!r}")
    return value


def _require_str(value: object, what: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and value == ""):
        raise DriftPackError(f"Expected string for {what}, got {value!r}")
    return value


def _require_finite_float(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DriftPackError(f"Expected finite float for {what}, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise DriftPackError(f"Non-finite value for {what}: {value!r}")
    return fval


def encode_kl_scalar(value: float | None) -> tuple[float | None, bool]:
    """Encode an optional KL scalar as a strict-JSON ``(value, is_infinite)`` pair."""
    if value is None:
        return None, False
    if value == math.inf:
        return None, True
    if not math.isfinite(value):
        raise ValueError(f"Expected finite KL float or +inf, got {value!r}")
    return value, False


def parse_kl_scalar(
    raw_val: object,
    is_inf: object,
    *,
    strict: bool = False,
    value_name: str = "kl",
    flag_name: str = "kl_is_infinite",
) -> float | None:
    """Parse a JSON ``(value, is_infinite)`` KL pair with consistent flag precedence.

    In strict mode (pack loading), requires ``is_inf`` to be a ``bool`` and
    rejects contradictory ``(non-None, is_inf=True)`` pairs with
    :class:`DriftPackError`. In non-strict mode (card/summary readers),
    ``is_inf is True`` always takes precedence over ``raw_val``, and non-finite
    or non-numeric values return ``None``.
    """
    if strict:
        inf_flag = _require_bool(is_inf, flag_name)
        if inf_flag:
            if raw_val is not None:
                raise DriftPackError(
                    f"Contradictory {value_name}: expected null when {flag_name} is true, "
                    f"got {raw_val!r}"
                )
            return math.inf
        if raw_val is None:
            return None
        return _require_finite_float(raw_val, value_name)

    if is_inf is True:
        return math.inf
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return None
    fval = float(raw_val)
    return fval if math.isfinite(fval) else None


def _parse_distribution(raw: object, what: str) -> TokenDistribution:
    data = _require_dict(raw, what)
    raw_alts = _require_list(data.get("alternatives"), f"{what}.alternatives")
    if not raw_alts:
        raise DriftPackError(f"{what}.alternatives must not be empty")

    requested_k = _require_int(data.get("requested_k"), f"{what}.requested_k")
    raw_mode = _require_str(data.get("identity_mode"), f"{what}.identity_mode")
    if raw_mode not in IDENTITY_MODE_RANK:
        raise DriftPackError(f"Invalid identity_mode in {what}: {raw_mode!r}")
    identity_mode: IdentityMode = raw_mode
    stored_cert = _require_bool(data.get("certified_top_k"), f"{what}.certified_top_k")
    stored_censored = _require_int(data.get("censored_count", 0), f"{what}.censored_count")
    if stored_censored < 0:
        raise DriftPackError(f"Negative censored_count in {what}: {stored_censored}")
    stored_repaired = _require_bool(data.get("repaired", False), f"{what}.repaired")
    stored_repair_mag = _require_finite_float(
        data.get("repair_magnitude", 0.0), f"{what}.repair_magnitude"
    )
    if stored_repair_mag < 0.0:
        raise DriftPackError(f"Negative repair_magnitude in {what}: {stored_repair_mag}")
    if not stored_repaired and stored_repair_mag > 0.0:
        raise DriftPackError(
            f"Contradictory repair metadata in {what}: repaired is false "
            f"but repair_magnitude is {stored_repair_mag}"
        )

    entries: list[dict[str, Any]] = []
    for idx, raw_alt in enumerate(raw_alts):
        alt = _require_dict(raw_alt, f"{what}.alternatives[{idx}]")
        key = _require_str(alt.get("key"), f"{what}.alternatives[{idx}].key")
        lp = _require_finite_float(alt.get("logprob"), f"{what}.alternatives[{idx}].logprob")
        tid_raw = alt.get("token_id")
        tid = (
            _require_int(tid_raw, f"{what}.alternatives[{idx}].token_id")
            if tid_raw is not None
            else None
        )
        text_raw = alt.get("token_text")
        ttext = (
            _require_str(text_raw, f"{what}.alternatives[{idx}].token_text", allow_empty=True)
            if text_raw is not None
            else None
        )
        hex_raw = alt.get("token_bytes_hex")
        tbytes: bytes | None = None
        if hex_raw is not None:
            hex_str = _require_str(
                hex_raw, f"{what}.alternatives[{idx}].token_bytes_hex", allow_empty=True
            )
            try:
                tbytes = bytes.fromhex(hex_str)
            except ValueError as exc:
                raise DriftPackError(
                    f"Invalid hex token_bytes_hex in {what}.alternatives[{idx}]"
                ) from exc
        entries.append(
            {
                "key": key,
                "logprob": lp,
                "token_id": tid,
                "token_text": ttext,
                "token_bytes": tbytes,
            }
        )

    try:
        dist = build_token_distribution(
            entries,
            requested_k=requested_k,
            identity_mode=identity_mode,
            certified_top_k=stored_cert,
        )
    except ValueError as exc:
        raise DriftPackError(f"Invalid distribution in {what}: {exc}") from exc

    total_censored = dist.censored_count + stored_censored
    eff_repaired = dist.repaired or stored_repaired
    eff_repair_mag = max(dist.repair_magnitude, stored_repair_mag)
    eff_cert = dist.certified_top_k and stored_cert and total_censored == 0
    if (
        total_censored == dist.censored_count
        and eff_repaired == dist.repaired
        and eff_repair_mag == dist.repair_magnitude
        and eff_cert == dist.certified_top_k
    ):
        return dist
    return TokenDistribution(
        alternatives=dist.alternatives,
        requested_k=dist.requested_k,
        identity_mode=dist.identity_mode,
        certified_top_k=eff_cert,
        head_mass=dist.head_mass,
        tail_mass=dist.tail_mass,
        min_head_prob=dist.min_head_prob,
        top1_key=dist.top1_key,
        top1_prob=dist.top1_prob,
        top1_margin=dist.top1_margin,
        censored_count=total_censored,
        repaired=eff_repaired,
        repair_magnitude=eff_repair_mag,
    )


def _parse_probe(raw: object, idx: int) -> DriftProbeSpec:
    what = f"probes[{idx}]"
    data = _require_dict(raw, what)
    probe_id = _require_str(data.get("probe_id"), f"{what}.probe_id")
    stratum = _require_str(data.get("stratum"), f"{what}.stratum")
    template_style = _require_str(data.get("template_style"), f"{what}.template_style")
    interface_raw = _require_str(data.get("interface"), f"{what}.interface")
    if interface_raw not in ("completions", "chat_turn_start"):
        raise DriftPackError(f"Invalid interface in {what}: {interface_raw!r}")
    interface: ProbeInterface = interface_raw  # type: ignore[assignment]
    prompt_text = _require_str(data.get("prompt_text"), f"{what}.prompt_text", allow_empty=True)
    prompt_sha256 = _require_str(data.get("prompt_sha256"), f"{what}.prompt_sha256")
    depth = _require_int(data.get("depth", 0), f"{what}.depth")
    if depth < 0:
        raise DriftPackError(f"Negative depth in {what}: {depth}")
    description = _require_str(data.get("description", ""), f"{what}.description", allow_empty=True)

    raw_msgs = _require_list(data.get("messages", []), f"{what}.messages")
    messages: list[tuple[str, str]] = []
    for m_idx, raw_msg in enumerate(raw_msgs):
        msg = _require_dict(raw_msg, f"{what}.messages[{m_idx}]")
        role = _require_str(msg.get("role"), f"{what}.messages[{m_idx}].role")
        content = _require_str(
            msg.get("content"), f"{what}.messages[{m_idx}].content", allow_empty=True
        )
        messages.append((role, content))
    msg_tuple = tuple(messages)

    expected_sha = compute_prompt_sha256(
        probe_id=probe_id,
        stratum=stratum,
        template_style=template_style,
        interface=interface,
        prompt_text=prompt_text,
        messages=msg_tuple,
        depth=depth,
    )
    if prompt_sha256 != expected_sha:
        raise DriftPackError(
            f"Prompt SHA-256 mismatch for {probe_id!r}: expected {expected_sha}, got {prompt_sha256}"
        )

    return DriftProbeSpec(
        probe_id=probe_id,
        stratum=stratum,
        template_style=template_style,
        interface=interface,
        prompt_text=prompt_text,
        prompt_sha256=prompt_sha256,
        messages=msg_tuple,
        depth=depth,
        description=description,
    )


def _read_bounded_gzip_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise DriftPackError(f"Drift pack file not found: {path}")
    chunks: list[bytes] = []
    total = 0
    try:
        with path.open("rb") as raw_fh:
            with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz:
                while True:
                    remaining = MAX_PACK_UNCOMPRESSED_BYTES - total
                    to_read = min(_READ_CHUNK_BYTES, remaining + 1)
                    chunk = gz.read(to_read)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_PACK_UNCOMPRESSED_BYTES:
                        raise DriftPackError(
                            f"Drift pack exceeds maximum uncompressed size "
                            f"({MAX_PACK_UNCOMPRESSED_BYTES} bytes)"
                        )
                    chunks.append(chunk)
    except DriftPackError:
        raise
    except (OSError, EOFError, zlib.error) as exc:
        raise DriftPackError(f"Corrupt or unreadable gzip drift pack {path}: {exc}") from exc

    try:
        raw_text = b"".join(chunks).decode("utf-8")
        parsed = json.loads(raw_text)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise DriftPackError(f"Corrupt JSON in drift pack {path}: {exc}") from exc

    return _require_dict(parsed, "pack root")


def _opt_str(data: Mapping[str, Any], key: str, what: str) -> str | None:
    val = data.get(key)
    return None if val is None else _require_str(val, f"{what}.{key}", allow_empty=True)


def _opt_int(data: Mapping[str, Any], key: str, what: str) -> int | None:
    val = data.get(key)
    return None if val is None else _require_int(val, f"{what}.{key}")


def load_drift_pack(path: str | Path) -> DriftPack:
    """Load, decompress (bounded <= 64 MiB), and strictly validate a ``.kl.json.gz`` pack."""
    payload = _read_bounded_gzip_json(Path(path))

    fmt_ver = _require_int(payload.get("format_version"), "format_version")
    if fmt_ver != DRIFT_PACK_FORMAT_VERSION:
        raise DriftPackError(
            f"Unsupported drift pack format_version {fmt_ver} "
            f"(expected {DRIFT_PACK_FORMAT_VERSION})"
        )
    metric_ver = _require_int(payload.get("metric_version"), "metric_version")
    if metric_ver != DRIFT_METRIC_VERSION:
        raise DriftPackError(
            f"Unsupported drift pack metric_version {metric_ver} (expected {DRIFT_METRIC_VERSION})"
        )
    manifest_ver = _require_int(payload.get("probe_manifest_version"), "probe_manifest_version")
    if manifest_ver != DRIFT_PROBE_MANIFEST_VERSION:
        raise DriftPackError(
            f"Unsupported probe_manifest_version {manifest_ver} "
            f"(expected {DRIFT_PROBE_MANIFEST_VERSION})"
        )

    stored_sha = _require_str(payload.get("content_sha256"), "content_sha256")
    try:
        actual_sha = compute_pack_sha256(payload)
    except (ValueError, TypeError, RecursionError) as exc:
        raise DriftPackError(f"Invalid JSON value while hashing drift pack {path}: {exc}") from exc
    if stored_sha != actual_sha:
        raise DriftPackError(
            f"Drift pack checksum mismatch: stored {stored_sha}, computed {actual_sha}"
        )

    requested_k = _require_int(payload.get("requested_k"), "requested_k")
    if requested_k <= 0:
        raise DriftPackError(f"requested_k must be positive, got {requested_k}")

    raw_mode = _require_str(payload.get("identity_mode"), "identity_mode")
    if raw_mode not in IDENTITY_MODE_RANK:
        raise DriftPackError(f"Invalid identity_mode: {raw_mode!r}")
    identity_mode: IdentityMode = raw_mode
    certified_top_k = _require_bool(payload.get("certified_top_k"), "certified_top_k")
    created_at = _require_str(payload.get("created_at"), "created_at")
    manifest_sha = _require_str(payload.get("probe_manifest_sha256"), "probe_manifest_sha256")

    dep_raw = _require_dict(payload.get("deployment"), "deployment")
    deployment = DriftDeploymentInfo(
        model=_require_str(dep_raw.get("model"), "deployment.model"),
        backend=_require_str(dep_raw.get("backend"), "deployment.backend"),
        base_url=redact_url(
            _require_str(dep_raw.get("base_url"), "deployment.base_url", allow_empty=True)
        ),
        engine_name=_opt_str(dep_raw, "engine_name", "deployment"),
        engine_version=_opt_str(dep_raw, "engine_version", "deployment"),
        quantization=_opt_str(dep_raw, "quantization", "deployment"),
        server_model_id=_opt_str(dep_raw, "server_model_id", "deployment"),
        server_model_root=_opt_str(dep_raw, "server_model_root", "deployment"),
        endpoint_identity=_opt_str(dep_raw, "endpoint_identity", "deployment"),
        vocabulary_sha256=_opt_str(dep_raw, "vocabulary_sha256", "deployment"),
        tokenizer_id=_opt_str(dep_raw, "tokenizer_id", "deployment"),
        route_used=_opt_str(dep_raw, "route_used", "deployment"),
    )

    cap_raw = _require_dict(payload.get("capability"), "capability")
    cap_mode_raw = _require_str(cap_raw.get("identity_mode"), "capability.identity_mode")
    if cap_mode_raw not in IDENTITY_MODE_RANK:
        raise DriftPackError(f"Invalid capability.identity_mode: {cap_mode_raw!r}")
    cap_mode: IdentityMode = cap_mode_raw
    raw_warnings = _require_list(cap_raw.get("warnings", []), "capability.warnings")
    capability = DriftCapability(
        supported=_require_bool(cap_raw.get("supported"), "capability.supported"),
        route=_require_str(cap_raw.get("route"), "capability.route"),
        identity_mode=cap_mode,
        certified_top_k=_require_bool(cap_raw.get("certified_top_k"), "capability.certified_top_k"),
        supports_token_id_input=_require_bool(
            cap_raw.get("supports_token_id_input", False), "capability.supports_token_id_input"
        ),
        supports_completions=_require_bool(
            cap_raw.get("supports_completions", False), "capability.supports_completions"
        ),
        supports_native_completion=_require_bool(
            cap_raw.get("supports_native_completion", False),
            "capability.supports_native_completion",
        ),
        supports_chat_turn_start=_require_bool(
            cap_raw.get("supports_chat_turn_start", False), "capability.supports_chat_turn_start"
        ),
        max_top_logprobs=_opt_int(cap_raw, "max_top_logprobs", "capability"),
        raw_logprobs=_require_bool(cap_raw.get("raw_logprobs", True), "capability.raw_logprobs"),
        logprobs_kind=_require_str(cap_raw.get("logprobs_kind", "raw"), "capability.logprobs_kind"),
        warnings=tuple(
            _require_str(w, f"capability.warnings[{i}]") for i, w in enumerate(raw_warnings)
        ),
        rejection_reason=_opt_str(cap_raw, "rejection_reason", "capability"),
    )

    raw_probes = _require_list(payload.get("probes"), "probes")
    if not raw_probes:
        raise DriftPackError("Drift pack probes list must not be empty")
    probes: list[DriftProbeSpec] = []
    probe_by_id: dict[str, DriftProbeSpec] = {}
    for idx, raw_probe in enumerate(raw_probes):
        probe = _parse_probe(raw_probe, idx)
        if probe.probe_id in probe_by_id:
            raise DriftPackError(f"Duplicate probe_id in probes: {probe.probe_id!r}")
        probe_by_id[probe.probe_id] = probe
        probes.append(probe)

    expected_manifest_sha = compute_probe_manifest_sha256(probes)
    if manifest_sha != expected_manifest_sha:
        raise DriftPackError(
            f"probe_manifest_sha256 mismatch: stored {manifest_sha}, computed {expected_manifest_sha}"
        )

    raw_obs = _require_list(payload.get("observations"), "observations")
    if not raw_obs:
        raise DriftPackError("Drift pack observations list must not be empty")
    observations: list[DriftObservation] = []
    seen_obs_ids: set[str] = set()
    for idx, raw_ob in enumerate(raw_obs):
        what = f"observations[{idx}]"
        ob = _require_dict(raw_ob, what)
        pid = _require_str(ob.get("probe_id"), f"{what}.probe_id")
        if pid in seen_obs_ids:
            raise DriftPackError(f"Duplicate observation probe_id: {pid!r}")
        seen_obs_ids.add(pid)
        probe_spec = probe_by_id.get(pid)
        if probe_spec is None:
            raise DriftPackError(f"Observation references unknown probe_id {pid!r}")

        stratum = _require_str(ob.get("stratum"), f"{what}.stratum")
        template_style = _require_str(ob.get("template_style"), f"{what}.template_style")
        iface_raw = _require_str(ob.get("interface"), f"{what}.interface")
        if iface_raw not in ("completions", "chat_turn_start"):
            raise DriftPackError(f"Invalid interface in {what}: {iface_raw!r}")
        iface: ProbeInterface = iface_raw  # type: ignore[assignment]
        prompt_sha = _require_str(ob.get("prompt_sha256"), f"{what}.prompt_sha256")
        if prompt_sha != probe_spec.prompt_sha256:
            raise DriftPackError(f"Observation {pid!r} prompt_sha256 does not match probe manifest")

        raw_prefix = ob.get("prefix_ids")
        prefix_ids: tuple[int, ...] | None = None
        if raw_prefix is not None:
            plist = _require_list(raw_prefix, f"{what}.prefix_ids")
            prefix_ids = tuple(
                _require_int(tok, f"{what}.prefix_ids[{i}]") for i, tok in enumerate(plist)
            )
        dist = _parse_distribution(ob.get("distribution"), f"{what}.distribution")
        latency_ms = _require_finite_float(ob.get("latency_ms", 0.0), f"{what}.latency_ms")
        raw_repeats = _require_list(ob.get("repeats", []), f"{what}.repeats")
        repeats = tuple(
            _parse_distribution(rep, f"{what}.repeats[{r_idx}]")
            for r_idx, rep in enumerate(raw_repeats)
        )
        observations.append(
            DriftObservation(
                probe_id=pid,
                stratum=stratum,
                template_style=template_style,
                interface=iface,
                prompt_sha256=prompt_sha,
                distribution=dist,
                prefix_ids=prefix_ids,
                latency_ms=latency_ms,
                repeats=repeats,
            )
        )

    if len(seen_obs_ids) != len(probe_by_id):
        missing = sorted(set(probe_by_id) - seen_obs_ids)
        raise DriftPackError(f"Drift pack is missing observations for probe(s): {missing}")

    repeat_mean = parse_kl_scalar(
        payload.get("self_repeat_kl_mean"),
        payload.get("self_repeat_kl_is_infinite", False),
        strict=True,
        value_name="self_repeat_kl_mean",
        flag_name="self_repeat_kl_is_infinite",
    )

    repeat_pair_count = _require_int(
        payload.get("self_repeat_pair_count", 0), "self_repeat_pair_count"
    )
    if repeat_pair_count < 0:
        raise DriftPackError(f"Negative self_repeat_pair_count: {repeat_pair_count}")

    return DriftPack(
        format_version=fmt_ver,
        metric_version=metric_ver,
        probe_manifest_version=manifest_ver,
        probe_manifest_sha256=manifest_sha,
        created_at=created_at,
        requested_k=requested_k,
        identity_mode=identity_mode,
        certified_top_k=certified_top_k,
        deployment=deployment,
        capability=capability,
        probes=tuple(probes),
        observations=tuple(observations),
        self_repeat_kl_mean=repeat_mean,
        self_repeat_pair_count=repeat_pair_count,
        content_sha256=stored_sha,
    )
