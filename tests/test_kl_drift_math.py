"""Adversarial unit tests for KL drift math, validation/repair, and pack storage."""

from __future__ import annotations

import gzip
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

from tool_eval_bench.domain.kl_drift import (
    DRIFT_METRIC_VERSION,
    DRIFT_PACK_FORMAT_VERSION,
    DRIFT_PROBE_MANIFEST_VERSION,
    HIGH_TAIL_UNCERTAINTY_THRESHOLD,
    LOGPROB_SENTINEL_CENSORED,
    NEAR_TIE_MARGIN,
    POSITIVE_LOGPROB_TOLERANCE,
    SUM_OVERSHOOT_TOLERANCE,
    DriftCapability,
    DriftDeploymentInfo,
    DriftObservation,
    DriftPack,
    DriftProbeSpec,
    TokenAlternative,
    binary_jsd_bits,
    binary_kl,
    build_token_distribution,
    canonical_token_key,
    compare_distributions,
    compute_probe_manifest_sha256,
    compute_prompt_sha256,
    percentile,
    summarize_drift,
    truncate_distribution,
)
from tool_eval_bench.storage.kl_pack import (
    MAX_PACK_UNCOMPRESSED_BYTES,
    DriftPackError,
    compute_pack_sha256,
    load_drift_pack,
    pack_to_payload,
    save_drift_pack,
)


class TestDistributionValidationAndRepair:
    @pytest.mark.parametrize(
        ("entries", "match"),
        [
            ([], "must not be empty"),
            ([("a", float("nan"))], "Non-finite"),
            ([("a", float("inf"))], "Non-finite"),
            ([("a", POSITIVE_LOGPROB_TOLERANCE + 1e-5)], "apparent raw logits"),
            ([("a", 2.5), ("b", -1.0)], "apparent raw logits"),
            ([("a", -0.5), ("a", -1.2)], "Duplicate token key"),
            ([("a", -9999.0), ("a", -0.5)], "Duplicate token key"),
            ([("a", LOGPROB_SENTINEL_CENSORED), ("b", float("-inf"))], "no uncensored"),
            ([("a", 0.0), ("b", 0.0)], "exceeds 1.0"),
            (
                [("a", math.log(0.6)), ("b", math.log(0.4 + SUM_OVERSHOOT_TOLERANCE + 5e-5))],
                "exceeds 1.0",
            ),
        ],
    )
    def test_rejects_invalid_and_raw_logit_inputs(
        self, entries: list[tuple[str, float]], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            build_token_distribution(entries)

    def test_repairs_tiny_positive_logprob_and_tiny_sum_overshoot(self) -> None:
        # Tiny positive logprob at exact tolerance boundary (exp(1e-4) > 1+1e-4 before clamping)
        d_pos = build_token_distribution([("a", POSITIVE_LOGPROB_TOLERANCE)])
        assert d_pos.repaired is True
        assert d_pos.repair_magnitude == pytest.approx(POSITIVE_LOGPROB_TOLERANCE)
        assert d_pos.alternatives[0].logprob == 0.0
        assert d_pos.alternatives[0].prob == 1.0
        assert d_pos.tail_mass == 0.0

        # Tiny sum overshoot within 1e-4
        overshoot = 6e-5
        d_sum = build_token_distribution(
            [("a", math.log(0.6)), ("b", math.log(0.4 + overshoot)), ("c", -800.0)]
        )
        assert d_sum.repaired is True
        assert d_sum.repair_magnitude == pytest.approx(overshoot, rel=1e-6)
        assert d_sum.head_mass == pytest.approx(1.0)
        assert d_sum.tail_mass == 0.0
        # Underflowing logprob -800.0 survived repair without math domain error
        assert d_sum.alternatives[-1].key == "c"
        assert d_sum.alternatives[-1].logprob < -799.0

    def test_censored_sentinel_excluded_from_head_and_disables_certification(self) -> None:
        d = build_token_distribution(
            [
                ("a", math.log(0.7)),
                ("b", math.log(0.2)),
                ("bad1", LOGPROB_SENTINEL_CENSORED),
                ("bad2", float("-inf")),
            ],
            requested_k=4,
            certified_top_k=True,
        )
        assert d.censored_count == 2
        assert len(d.alternatives) == 2
        assert d.head_mass == pytest.approx(0.9)
        assert d.tail_mass == pytest.approx(0.1)
        assert d.certified_top_k is False

    def test_exact_float64_sums_stay_unrepaired(self) -> None:
        for probs in ([0.15, 0.35, 0.50], [0.1] * 10):
            entries = [(f"t{i}", math.log(p)) for i, p in enumerate(probs)]
            d = build_token_distribution(entries)
            assert d.repaired is False
            assert 0.0 <= d.tail_mass <= 1e-15
            assert d.head_mass == pytest.approx(1.0, abs=1e-15)

    def test_canonical_token_key_variants(self) -> None:
        assert canonical_token_key(identity_mode="token_id", token_id=7) == "id:7"
        assert canonical_token_key(identity_mode="bytes", token_bytes=b"\xff\x00") == "bytes:ff00"
        assert canonical_token_key(identity_mode="text_compat", token_text=" hi") == "text: hi"  # noqa: S106
        with pytest.raises(ValueError):
            canonical_token_key(identity_mode="token_id", token_id=-1)
        with pytest.raises(ValueError):
            canonical_token_key(identity_mode="bytes", token_bytes=None)
        with pytest.raises(ValueError):
            canonical_token_key(identity_mode="text_compat", token_text=None)


class TestStrengthenedKLLowerBounds:
    def test_identical_distributions_yield_zero_kl_and_jsd(self) -> None:
        p = build_token_distribution([("a", math.log(0.6)), ("b", math.log(0.3))], requested_k=2)
        pos = compare_distributions(p, p)
        assert pos.kl_lb_nats == 0.0
        assert pos.jsd_lb_bits == 0.0
        assert pos.same_top1 is True
        assert pos.delta_confidence == 0.0
        assert pos.delta_refwinner_low == 0.0
        assert pos.delta_refwinner_high == 0.0
        assert pos.numerically_uncertain is False

    def test_99_1_disjoint_reversal_caught_by_prefix_bounds_when_lc_is_zero(self) -> None:
        p = build_token_distribution([("yes", math.log(0.99))], requested_k=1, certified_top_k=True)
        q = build_token_distribution([("no", math.log(0.99))], requested_k=1, certified_top_k=True)
        pos = compare_distributions(p, q)
        expected_kl = binary_kl(0.99, 0.01)
        expected_jsd = binary_jsd_bits(0.99, 0.01)
        assert pos.shared_token_count == 0
        assert pos.kl_lb_nats == pytest.approx(expected_kl, rel=1e-12)
        assert pos.kl_lb_nats > 4.5
        assert pos.jsd_lb_bits == pytest.approx(expected_jsd, rel=1e-12)
        assert 0.9 < pos.jsd_lb_bits <= 1.0
        assert pos.same_top1 is False
        assert pos.ref_winner_in_cand_topk is False
        assert pos.ref_winner_cand_rank is None
        # Interval must never fake 0 when missing: [-0.99, 0.01 - 0.99]
        assert pos.delta_refwinner_low == pytest.approx(-0.99)
        assert pos.delta_refwinner_high == pytest.approx(-0.98)

    def test_certified_prefix_bound_strictly_tighter_than_uncertified_and_never_summed(
        self,
    ) -> None:
        p = build_token_distribution(
            [
                TokenAlternative("id:1", math.log(0.40), 0.40, 1),
                TokenAlternative("id:2", math.log(0.30), 0.30, 2),
            ],
            requested_k=2,
            identity_mode="token_id",
            certified_top_k=True,
        )
        q_cert = build_token_distribution(
            [
                TokenAlternative("id:3", math.log(0.75), 0.75, 3),
                TokenAlternative("id:4", math.log(0.05), 0.05, 4),
            ],
            requested_k=2,
            identity_mode="token_id",
            certified_top_k=True,
        )
        q_uncert = build_token_distribution(
            [
                TokenAlternative("id:3", math.log(0.75), 0.75, 3),
                TokenAlternative("id:4", math.log(0.05), 0.05, 4),
            ],
            requested_k=2,
            identity_mode="token_id",
            certified_top_k=False,
        )

        pos_cert = compare_distributions(p, q_cert)
        pos_uncert = compare_distributions(p, q_uncert)

        # Certified: j=1 -> min(0.20, 0.05)=0.05; j=2 -> min(0.20, 0.10)=0.10
        expected_cert = max(
            binary_kl(0.40, 0.05),
            binary_kl(0.70, 0.10),
            binary_kl(0.30, 0.75),
            binary_kl(0.30, 0.80),
        )
        # Uncertified: j=1 -> 0.20; j=2 -> 0.20
        expected_uncert = max(binary_kl(0.40, 0.20), binary_kl(0.70, 0.20), binary_kl(0.30, 0.80))

        assert pos_cert.kl_lb_nats == pytest.approx(expected_cert, rel=1e-12)
        assert pos_uncert.kl_lb_nats == pytest.approx(expected_uncert, rel=1e-12)
        assert pos_cert.kl_lb_nats > pos_uncert.kl_lb_nats
        # Never sum L_C + L_A + L_B
        assert pos_cert.kl_lb_nats < expected_cert + expected_uncert

    def test_exact_inf_only_when_q_unrepaired_exact_support(self) -> None:
        p = build_token_distribution(
            [
                TokenAlternative("id:1", math.log(0.8), 0.8, 1),
                TokenAlternative("id:2", math.log(0.2), 0.2, 2),
            ],
            requested_k=2,
            identity_mode="token_id",
        )

        q_exact = build_token_distribution(
            [TokenAlternative("id:1", 0.0, 1.0, 1)],
            requested_k=1,
            identity_mode="token_id",
        )
        pos_inf = compare_distributions(p, q_exact)
        assert math.isinf(pos_inf.kl_lb_nats)
        assert pos_inf.numerically_uncertain is False
        assert 0.0 < pos_inf.jsd_lb_bits <= 1.0

        # Repaired Q (tiny positive lp clamped to 0.0) must NOT return inf
        q_repaired = build_token_distribution(
            [TokenAlternative("id:1", 5e-5, 1.0, 1)],
            requested_k=1,
            identity_mode="token_id",
        )
        pos_rep = compare_distributions(p, q_repaired)
        assert math.isfinite(pos_rep.kl_lb_nats)
        assert pos_rep.numerically_uncertain is True

        # Censored Q must NOT return inf
        q_censored = build_token_distribution(
            [
                TokenAlternative("id:1", 0.0, 1.0, 1),
                TokenAlternative("id:9", LOGPROB_SENTINEL_CENSORED, 0.0, 9),
            ],
            requested_k=2,
            identity_mode="token_id",
        )
        pos_cen = compare_distributions(p, q_censored)
        assert math.isfinite(pos_cen.kl_lb_nats)
        assert pos_cen.numerically_uncertain is True

    def test_no_artificial_1e12_floor_on_tiny_residual(self) -> None:
        p = build_token_distribution(
            [
                TokenAlternative("id:1", math.log(0.5), 0.5, 1),
                TokenAlternative("id:2", math.log(0.5), 0.5, 2),
            ],
            requested_k=2,
            identity_mode="token_id",
        )
        q = build_token_distribution(
            [
                TokenAlternative("id:1", math.log(0.5), 0.5, 1),
                TokenAlternative("id:3", math.log(0.5 - 1e-16), 0.5 - 1e-16, 3),
            ],
            requested_k=2,
            identity_mode="token_id",
        )
        pos = compare_distributions(p, q)
        # Uses actual IEEE-754 residual (~1.11e-16) rather than artificial 1e-12 floor (~13.47) or false inf
        assert math.isfinite(pos.kl_lb_nats)
        assert pos.kl_lb_nats > 17.5

    def test_lb_never_exceeds_true_full_vocab_kl_randomized(self) -> None:
        rng = random.Random(12345)
        vocab = [f"tok_{i}" for i in range(40)]
        for _ in range(40):
            p_logits = [rng.uniform(-4.0, 2.0) for _ in vocab]
            q_logits = [rng.uniform(-4.0, 2.0) for _ in vocab]
            p_z = math.fsum(math.exp(x) for x in p_logits)
            q_z = math.fsum(math.exp(x) for x in q_logits)
            p_probs = [math.exp(x) / p_z for x in p_logits]
            q_probs = [math.exp(x) / q_z for x in q_logits]

            true_kl = math.fsum(
                pp * math.log(pp / qp) for pp, qp in zip(p_probs, q_probs, strict=True)
            )
            true_jsd = math.fsum(
                0.5 * pp * math.log(pp / (0.5 * (pp + qp)))
                + 0.5 * qp * math.log(qp / (0.5 * (pp + qp)))
                for pp, qp in zip(p_probs, q_probs, strict=True)
            ) / math.log(2.0)

            p_top = sorted(zip(vocab, p_probs, strict=True), key=lambda x: -x[1])[:8]
            q_top = sorted(zip(vocab, q_probs, strict=True), key=lambda x: -x[1])[:8]
            p_dist = build_token_distribution(
                [(t, math.log(pr)) for t, pr in p_top], requested_k=8, certified_top_k=True
            )
            q_dist = build_token_distribution(
                [(t, math.log(pr)) for t, pr in q_top], requested_k=8, certified_top_k=True
            )
            pos = compare_distributions(p_dist, q_dist)
            assert pos.kl_lb_nats <= true_kl + 1e-9
            assert 0.0 <= pos.jsd_lb_bits <= min(1.0, true_jsd + 1e-9)

    def test_cross_identity_alignment_and_truncation(self) -> None:
        ref = build_token_distribution(
            [
                TokenAlternative("id:1", math.log(0.6), 0.6, 1, "yes", b"yes"),
                TokenAlternative("id:2", math.log(0.3), 0.3, 2, "no", b"no"),
                TokenAlternative("id:3", math.log(0.05), 0.05, 3, "maybe", b"maybe"),
            ],
            requested_k=3,
            identity_mode="token_id",
        )
        cand = build_token_distribution(
            [
                TokenAlternative("text:yes", math.log(0.55), 0.55, None, "yes"),
                TokenAlternative("text:no", math.log(0.35), 0.35, None, "no"),
            ],
            requested_k=2,
            identity_mode="text_compat",
        )
        pos = compare_distributions(ref, cand)
        assert pos.common_k == 2
        assert pos.identity_mode == "text_compat"
        assert pos.shared_token_count == 2
        assert pos.ref_tail_mass == pytest.approx(0.10)
        assert pos.cand_tail_mass == pytest.approx(0.10)

    def test_near_tie_high_tail_and_macro_vs_weighted_summary(self) -> None:
        # Stratum A: 1 near-tie, high tail uncertainty position
        p1 = build_token_distribution([("a", math.log(0.41)), ("b", math.log(0.40))], requested_k=2)
        q1 = build_token_distribution([("b", math.log(0.42)), ("a", math.log(0.39))], requested_k=2)
        assert p1.top1_margin < NEAR_TIE_MARGIN
        assert p1.tail_mass > HIGH_TAIL_UNCERTAINTY_THRESHOLD
        pos1 = compare_distributions(p1, q1, probe_id="p1", stratum="s_small")
        assert pos1.near_tie is True
        assert pos1.high_tail_uncertainty is True
        assert pos1.ref_winner_cand_rank == 2

        # Stratum B: 3 confident identical positions
        p2 = build_token_distribution([("x", math.log(0.95))], requested_k=1)
        pos2 = compare_distributions(p2, p2, probe_id="p2", stratum="s_large")
        pos3 = compare_distributions(p2, p2, probe_id="p3", stratum="s_large")
        pos4 = compare_distributions(p2, p2, probe_id="p4", stratum="s_large")

        strata, weighted, macro = summarize_drift([pos1, pos2, pos3, pos4])
        assert len(strata) == 2
        # Weighted p50/mean is pulled down by 3 zero-KL items; macro weights both strata equally.
        assert macro.mean_kl_lb_nats > weighted.mean_kl_lb_nats
        assert macro.top1_agreement_rate == pytest.approx(0.5)
        assert weighted.top1_agreement_rate == pytest.approx(0.75)
        assert percentile([0.0, math.inf], 0.5) == math.inf
        assert truncate_distribution(p1, 1).requested_k == 1


class TestDriftPackStorage:
    @staticmethod
    def _sample_pack() -> DriftPack:
        probe = DriftProbeSpec(
            probe_id="KL-PR-01",
            stratum="prose",
            template_style="plain",
            interface="completions",
            prompt_text="Hello ",
            prompt_sha256=compute_prompt_sha256(
                probe_id="KL-PR-01",
                stratum="prose",
                template_style="plain",
                interface="completions",
                prompt_text="Hello ",
            ),
        )
        dist = build_token_distribution(
            [TokenAlternative("id:10", math.log(0.8), 0.8, 10, "world", b"world")],
            requested_k=1,
            identity_mode="token_id",
            certified_top_k=True,
        )
        obs = DriftObservation(
            probe_id="KL-PR-01",
            stratum="prose",
            template_style="plain",
            interface="completions",
            prompt_sha256=probe.prompt_sha256,
            distribution=dist,
            prefix_ids=(1, 2, 3),
            latency_ms=4.2,
        )
        return DriftPack(
            format_version=DRIFT_PACK_FORMAT_VERSION,
            metric_version=DRIFT_METRIC_VERSION,
            probe_manifest_version=DRIFT_PROBE_MANIFEST_VERSION,
            probe_manifest_sha256=compute_probe_manifest_sha256([probe]),
            created_at="2026-12-13T18:00:00+00:00",
            requested_k=1,
            identity_mode="token_id",
            certified_top_k=True,
            deployment=DriftDeploymentInfo(
                model="qwen3-8b",
                backend="llamacpp",
                base_url="http://user:secret@localhost:8000/v1",
                route_used="llamacpp_native",
            ),
            capability=DriftCapability(
                supported=True,
                route="llamacpp_native",
                identity_mode="token_id",
                certified_top_k=True,
                supports_native_completion=True,
            ),
            probes=(probe,),
            observations=(obs,),
        )

    def test_deterministic_gzip_roundtrip_and_url_redaction(self, tmp_path: Path) -> None:
        pack = self._sample_pack()
        p1 = tmp_path / "a.kl.json.gz"
        p2 = tmp_path / "b.kl.json.gz"
        sha1 = save_drift_pack(p1, pack)
        sha2 = save_drift_pack(p2, pack)
        assert sha1 == sha2
        assert p1.read_bytes() == p2.read_bytes()

        loaded = load_drift_pack(p1)
        assert loaded.content_sha256 == sha1
        assert loaded.deployment.base_url == "http://***:8000/v1"
        assert "secret" not in loaded.deployment.base_url
        assert loaded.observations[0].prefix_ids == (1, 2, 3)

    def test_rejects_tampered_checksum_version_and_duplicates(self, tmp_path: Path) -> None:
        pack = self._sample_pack()
        payload = pack_to_payload(pack)

        # 1. Tampered payload with original checksum
        tampered = dict(payload)
        tampered["requested_k"] = 99
        tampered_path = tmp_path / "tampered.kl.json.gz"
        tampered_path.write_bytes(gzip.compress(json.dumps(tampered).encode("utf-8"), mtime=0))
        with pytest.raises(DriftPackError, match="checksum mismatch"):
            load_drift_pack(tampered_path)

        # 2. Unsupported format version (with recomputed checksum)
        bad_ver = dict(payload)
        bad_ver["format_version"] = 999
        bad_ver["content_sha256"] = compute_pack_sha256(bad_ver)
        bad_ver_path = tmp_path / "badver.kl.json.gz"
        bad_ver_path.write_bytes(gzip.compress(json.dumps(bad_ver).encode("utf-8"), mtime=0))
        with pytest.raises(DriftPackError, match="format_version"):
            load_drift_pack(bad_ver_path)

        # 3. Duplicate probe_id
        dup = dict(payload)
        dup["probes"] = [payload["probes"][0], payload["probes"][0]]
        dup["content_sha256"] = compute_pack_sha256(dup)
        dup_path = tmp_path / "dup.kl.json.gz"
        dup_path.write_bytes(gzip.compress(json.dumps(dup).encode("utf-8"), mtime=0))
        with pytest.raises(DriftPackError, match="Duplicate probe_id"):
            load_drift_pack(dup_path)

        # 4. Corrupt gzip
        corrupt_path = tmp_path / "corrupt.kl.json.gz"
        corrupt_path.write_bytes(b"not-a-gzip-stream")
        with pytest.raises(DriftPackError, match="Corrupt"):
            load_drift_pack(corrupt_path)

    def test_rejects_oversized_gzip_bomb_via_bounded_streaming(self, tmp_path: Path) -> None:
        bomb_path = tmp_path / "bomb.kl.json.gz"
        # 65 MiB of spaces compresses to ~65 KiB on disk
        oversized = b" " * (MAX_PACK_UNCOMPRESSED_BYTES + 1024 * 1024)
        bomb_path.write_bytes(gzip.compress(oversized, compresslevel=1, mtime=0))
        with pytest.raises(DriftPackError, match="maximum uncompressed size"):
            load_drift_pack(bomb_path)

    def test_preserves_repair_provenance_across_save_and_load(self, tmp_path: Path) -> None:
        base = self._sample_pack()
        repaired_dist = build_token_distribution(
            [("id:10", 5e-5)], requested_k=1, identity_mode="token_id"
        )
        obs = replace(base.observations[0], distribution=repaired_dist)
        pack = replace(base, observations=(obs,), certified_top_k=False)
        out = tmp_path / "rep.kl.json.gz"
        save_drift_pack(out, pack)
        loaded = load_drift_pack(out)
        assert loaded.observations[0].distribution.repaired is True
        assert loaded.observations[0].distribution.repair_magnitude == pytest.approx(5e-5)

    def test_pack_repeats_infinite_self_repeat_and_schema_errors(self, tmp_path: Path) -> None:
        base = self._sample_pack()
        rep_dist = build_token_distribution(
            [TokenAlternative("id:10", math.log(0.9), 0.9, 10, "world", b"world")],
            requested_k=1,
            identity_mode="token_id",
        )
        obs = replace(base.observations[0], repeats=(rep_dist,))
        pack = replace(
            base,
            observations=(obs,),
            self_repeat_kl_mean=math.inf,
            self_repeat_pair_count=1,
        )
        out = tmp_path / "inf_rep.kl.json.gz"
        save_drift_pack(out, pack)
        loaded = load_drift_pack(out)
        assert loaded.self_repeat_kl_mean == math.inf
        assert len(loaded.observations[0].repeats) == 1

        with pytest.raises(DriftPackError, match="not found"):
            load_drift_pack(tmp_path / "missing.kl.json.gz")

        bad_json = tmp_path / "bad_json.kl.json.gz"
        bad_json.write_bytes(gzip.compress(b"{not-json", mtime=0))
        with pytest.raises(DriftPackError, match="Corrupt JSON"):
            load_drift_pack(bad_json)

        payload = pack_to_payload(pack)
        for key, bad_val, match in (
            ("metric_version", 99, "metric_version"),
            ("probe_manifest_version", 99, "probe_manifest_version"),
            ("requested_k", 0, "requested_k"),
            ("identity_mode", "bogus", "identity_mode"),
            ("probes", [], "must not be empty"),
            ("observations", [], "must not be empty"),
            ("probe_manifest_sha256", "wrong", "probe_manifest_sha256"),
            ("self_repeat_pair_count", -1, "Negative self_repeat_pair_count"),
        ):
            mutated = dict(payload)
            mutated[key] = bad_val
            mutated["content_sha256"] = compute_pack_sha256(mutated)
            path = tmp_path / f"bad_{key}.kl.json.gz"
            path.write_bytes(gzip.compress(json.dumps(mutated).encode("utf-8"), mtime=0))
            with pytest.raises(DriftPackError, match=match):
                load_drift_pack(path)

        # Observation / probe / distribution nested schema rejections
        nested_cases = [
            (
                lambda p: p["probes"][0].__setitem__("depth", -1),
                "Negative depth",
            ),
            (
                lambda p: p["probes"][0].__setitem__("interface", "bad"),
                "Invalid interface",
            ),
            (
                lambda p: p["probes"][0].__setitem__("prompt_sha256", "bad"),
                "Prompt SHA-256 mismatch",
            ),
            (
                lambda p: p["observations"][0].__setitem__("probe_id", "UNKNOWN"),
                "unknown probe_id",
            ),
            (
                lambda p: p["observations"][0]["distribution"].__setitem__("censored_count", -1),
                "Negative censored_count",
            ),
            (
                lambda p: p["observations"][0]["distribution"].__setitem__(
                    "repair_magnitude", -1.0
                ),
                "Negative repair_magnitude",
            ),
            (
                lambda p: p["observations"][0]["distribution"]["alternatives"][0].__setitem__(
                    "token_bytes_hex", "zzzz"
                ),
                "Invalid hex",
            ),
        ]
        for idx, (mutator, match) in enumerate(nested_cases):
            mutated = json.loads(json.dumps(payload))
            mutator(mutated)
            mutated["content_sha256"] = compute_pack_sha256(mutated)
            path = tmp_path / f"nested_{idx}.kl.json.gz"
            path.write_bytes(gzip.compress(json.dumps(mutated).encode("utf-8"), mtime=0))
            with pytest.raises(DriftPackError, match=match):
                load_drift_pack(path)


class TestDomainEdgeCases:
    def test_binary_kl_mapping_inputs_coarsening_and_lb_infinity(self) -> None:
        assert binary_kl(0.0, 1.0) == math.inf
        assert binary_kl(1.0, 0.0) == math.inf
        assert binary_kl(0.0, 0.5) == pytest.approx(math.log(2.0))
        assert binary_jsd_bits(1.0, 0.0) == pytest.approx(1.0)

        d_map = build_token_distribution(
            [
                {"token_id": 1, "logprob": math.log(0.6)},
                {"token_bytes": b"xy", "logprob": math.log(0.4)},
            ],
            requested_k=2,
            identity_mode="text_compat",
        )
        assert len(d_map.alternatives) == 2

        with pytest.raises(ValueError):
            build_token_distribution([{"logprob": -0.5}])
        with pytest.raises(ValueError):
            build_token_distribution([("a", True)])
        with pytest.raises(ValueError):
            percentile([], 0.5)
        with pytest.raises(ValueError):
            percentile([1.0], 1.5)
        assert percentile([0.25], 0.5) == 0.25

        # Coarsening collision: two token IDs share the same token_text
        p_id = build_token_distribution(
            [
                TokenAlternative("id:1", math.log(0.5), 0.5, 1, "dup"),
                TokenAlternative("id:2", math.log(0.3), 0.3, 2, "dup"),
                TokenAlternative("id:3", math.log(0.2), 0.2, 3, "uniq"),
            ],
            requested_k=3,
            identity_mode="token_id",
        )
        q_txt = build_token_distribution(
            [
                TokenAlternative("text:dup", math.log(0.8), 0.8, None, "dup"),
                TokenAlternative("text:uniq", math.log(0.2), 0.2, None, "uniq"),
            ],
            requested_k=2,
            identity_mode="text_compat",
        )
        pos = compare_distributions(p_id, q_txt)
        assert pos.kl_lb_nats == pytest.approx(0.0, abs=1e-12)

        # Incompatible identity modes (token_id only vs text_compat only)
        p_id_only = build_token_distribution(
            [TokenAlternative("id:1", 0.0, 1.0, 1)], requested_k=1, identity_mode="token_id"
        )
        with pytest.raises(ValueError, match="Incompatible token identity modes"):
            compare_distributions(p_id_only, q_txt)

        # L_B direction: Q puts 1.0 on disjoint token -> inf if unrepaired, finite if repaired
        p_split = build_token_distribution(
            [("a", math.log(0.5)), ("b", math.log(0.5))], requested_k=2
        )
        q_disjoint = build_token_distribution([("z", 0.0)], requested_k=1)
        assert math.isinf(compare_distributions(p_split, q_disjoint).kl_lb_nats)
        q_disjoint_rep = build_token_distribution([("z", 5e-5)], requested_k=1)
        pos_rep = compare_distributions(p_split, q_disjoint_rep)
        assert math.isfinite(pos_rep.kl_lb_nats)
        assert pos_rep.numerically_uncertain is True

    def test_tiny_sub_tolerance_tail_and_float32_overshoot_never_emit_false_inf(self) -> None:
        # 21-token distribution where top-20 tail mass is ~4.4e-17 <= 1e-15 (must remain finite and <= true_kl)
        q0 = 1.0 - 8 * (2.0**-53)
        q_small = (1.0 - q0) / 20.0
        q_probs = [q0] + [q_small] * 20
        p_probs = [0.9, 0.01] + [0.09 / 19] * 19
        true_kl = math.fsum(pp * math.log(pp / qp) for pp, qp in zip(p_probs, q_probs, strict=True))
        p_dist = build_token_distribution(
            [
                TokenAlternative(f"id:{i}", math.log(pr), pr, i)
                for i, pr in sorted(enumerate(p_probs), key=lambda x: -x[1])[:20]
            ],
            requested_k=20,
            identity_mode="token_id",
        )
        q_dist = build_token_distribution(
            [
                TokenAlternative(f"id:{i}", math.log(pr), pr, i)
                for i, pr in sorted(enumerate(q_probs), key=lambda x: -x[1])[:20]
            ],
            requested_k=20,
            identity_mode="token_id",
        )
        assert q_dist.tail_mass > 0.0
        pos_sub_tol = compare_distributions(p_dist, q_dist)
        assert math.isfinite(pos_sub_tol.kl_lb_nats)
        assert pos_sub_tol.kl_lb_nats <= true_kl + 1e-9

        # GPU float32 softmax rounding: [0.0] + [-38.0]*19 overshoots 1.0 slightly within 1e-15
        q_f32 = build_token_distribution(
            [
                TokenAlternative(
                    f"id:{i}", 0.0 if i == 0 else -38.0, 1.0 if i == 0 else math.exp(-38.0), i
                )
                for i in range(20)
            ],
            requested_k=20,
            identity_mode="token_id",
        )
        # Candidate shares all 20 head IDs with non-zero unobserved tail (0.20), so b_alts=[] and r_q=0
        p_other = build_token_distribution(
            [
                TokenAlternative("id:0", math.log(0.75), 0.75, 0),
                *[
                    TokenAlternative(f"id:{i}", math.log(0.05 / 19), 0.05 / 19, i)
                    for i in range(1, 20)
                ],
            ],
            requested_k=20,
            identity_mode="token_id",
        )
        pos_f32 = compare_distributions(p_other, q_f32)
        assert math.isfinite(pos_f32.kl_lb_nats)

        # Even when overshoot normalizes to exact float64 sum 1.0 (lp=-39.0), sum_rounded=True avoids false inf
        q_f32_zero_tail = build_token_distribution(
            [
                TokenAlternative("id:0", 0.0, 1.0, 0),
                TokenAlternative("id:1", -39.0, math.exp(-39.0), 1),
            ],
            requested_k=2,
            identity_mode="token_id",
        )
        p_small = build_token_distribution(
            [
                TokenAlternative("id:0", math.log(0.8), 0.8, 0),
                TokenAlternative("id:1", math.log(0.1), 0.1, 1),
            ],
            requested_k=2,
            identity_mode="token_id",
        )
        pos_f32_zt = compare_distributions(p_small, q_f32_zero_tail)
        assert math.isfinite(pos_f32_zt.kl_lb_nats)
        assert pos_f32_zt.numerically_uncertain is True

    def test_coarsened_aliased_surface_keys_preserve_lower_bound(self) -> None:
        from tool_eval_bench.domain.kl_drift import _rekey_distribution

        # Exact counterexample: (id:1="x", id:2="y", id:3="x", id:4="z"), K=2
        vocab = [(1, "x"), (2, "y"), (3, "x"), (4, "z")]
        p_full = [0.45, 0.249, 0.251, 0.05]
        q_full = [0.45, 0.251, 0.249, 0.05]
        true_kl = math.fsum(pp * math.log(pp / qp) for pp, qp in zip(p_full, q_full, strict=True))

        p_ref = build_token_distribution(
            [
                TokenAlternative(f"id:{tid}", math.log(pr), pr, tid, txt)
                for (tid, txt), pr in zip(vocab, p_full, strict=True)
            ],
            requested_k=4,
            identity_mode="token_id",
        )
        q_cand = build_token_distribution(
            [
                TokenAlternative(f"text:{txt}", math.log(pr), pr, None, txt)
                for (_, txt), pr in zip(vocab[:2], q_full[:2], strict=True)
            ],
            requested_k=2,
            identity_mode="text_compat",
        )
        pos = compare_distributions(p_ref, q_cand)
        assert pos.kl_lb_nats <= true_kl + 1e-12

        # Underflowing logprobs in _rekey_distribution merge via exact logsumexp without domain collapse
        d_under = build_token_distribution(
            [
                TokenAlternative("id:1", -800.0, 0.0, 1, "dup"),
                TokenAlternative("id:2", -800.0, 0.0, 2, "dup"),
                TokenAlternative("id:3", 0.0, 1.0, 3, "top"),
            ],
            requested_k=3,
            identity_mode="token_id",
        )
        rekeyed = _rekey_distribution(d_under, "text_compat")
        dup_alt = next(a for a in rekeyed.alternatives if a.key == "text:dup")
        assert dup_alt.logprob == pytest.approx(-800.0 + math.log(2.0), rel=1e-9)

        # Randomized sharp logits under many-to-one aliasing
        rng = random.Random(77)
        surface = ["x", "y", "z", "x", "w", "y", "a", "b", "c", "d", "x", "y"]
        for _ in range(80):
            p_l = [rng.uniform(-40.0, 25.0) for _ in surface]
            q_l = [rng.uniform(-40.0, 25.0) for _ in surface]
            mp, mq = max(p_l), max(q_l)
            pe = [math.exp(x - mp) for x in p_l]
            qe = [math.exp(x - mq) for x in q_l]
            pz, qz = math.fsum(pe), math.fsum(qe)
            pv, qv = [x / pz for x in pe], [x / qz for x in qe]
            tkl = math.fsum(
                pp * math.log(pp / qp) for pp, qp in zip(pv, qv, strict=True) if pp > 0.0
            )
            p_top = sorted(range(len(pv)), key=lambda i: -pv[i])[:4]
            q_top = sorted(range(len(qv)), key=lambda i: -qv[i])[:4]
            pd = build_token_distribution(
                [
                    TokenAlternative(f"id:{i}", p_l[i] - mp - math.log(pz), pv[i], i, surface[i])
                    for i in p_top
                ],
                requested_k=4,
                identity_mode="token_id",
            )
            q_by_s: dict[str, list[float]] = {}
            for i in q_top:
                q_by_s.setdefault(surface[i], []).append(q_l[i] - mq - math.log(qz))
            from tool_eval_bench.domain.kl_drift import logsumexp

            qd = build_token_distribution(
                [
                    TokenAlternative(f"text:{s}", logsumexp(lps), math.exp(logsumexp(lps)), None, s)
                    for s, lps in q_by_s.items()
                ],
                requested_k=4,
                identity_mode="text_compat",
            )
            res = compare_distributions(pd, qd)
            assert res.kl_lb_nats <= tkl + 1e-9


def test_kl_scalar_helpers_and_contradictory_pack_rejections(tmp_path: Path) -> None:
    from tool_eval_bench.storage.kl_pack import encode_kl_scalar, parse_kl_scalar

    assert encode_kl_scalar(None) == (None, False)
    assert encode_kl_scalar(math.inf) == (None, True)
    assert encode_kl_scalar(0.25) == (0.25, False)
    for bad in (math.nan, -math.inf):
        with pytest.raises(ValueError, match="Expected finite KL float"):
            encode_kl_scalar(bad)

    assert parse_kl_scalar(0.25, True) == math.inf
    assert parse_kl_scalar(0.25, "false") == 0.25
    assert parse_kl_scalar(math.nan, False) is None
    assert parse_kl_scalar(True, False) is None
    assert parse_kl_scalar(None, False) is None
    assert parse_kl_scalar(None, True, strict=True) == math.inf
    assert parse_kl_scalar(None, False, strict=True) is None
    assert parse_kl_scalar(0.125, False, strict=True) == 0.125
    with pytest.raises(DriftPackError, match="Contradictory"):
        parse_kl_scalar(0.25, True, strict=True)
    with pytest.raises(DriftPackError, match="Expected bool"):
        parse_kl_scalar(0.25, "false", strict=True)

    payload = pack_to_payload(TestDriftPackStorage._sample_pack())
    contradictory_cases = [
        (
            lambda p: (
                p.__setitem__("self_repeat_kl_mean", 0.5),
                p.__setitem__("self_repeat_kl_is_infinite", True),
            ),
            "Contradictory self_repeat_kl_mean",
        ),
        (
            lambda p: (
                p["observations"][0]["distribution"].__setitem__("repaired", False),
                p["observations"][0]["distribution"].__setitem__("repair_magnitude", 0.01),
            ),
            "Contradictory repair metadata",
        ),
    ]
    for idx, (mutator, match) in enumerate(contradictory_cases):
        mutated = json.loads(json.dumps(payload))
        mutator(mutated)
        mutated["content_sha256"] = compute_pack_sha256(mutated)
        bad_path = tmp_path / f"contradictory_{idx}.kl.json.gz"
        bad_path.write_bytes(gzip.compress(json.dumps(mutated).encode("utf-8"), mtime=0))
        with pytest.raises(DriftPackError, match=match):
            load_drift_pack(bad_path)


def test_distribution_integrity_capability_and_pack_state_invariants() -> None:
    from tool_eval_bench.domain.kl_drift import (
        DistributionIntegrity,
        SupportedCapability,
        UnsupportedCapability,
    )

    exact = build_token_distribution(
        [("id:1", math.log(0.7))], requested_k=1, identity_mode="token_id"
    )
    assert exact.integrity is DistributionIntegrity.EXACT

    sum_rounded = replace(exact, sum_rounded=True)
    assert sum_rounded.integrity is DistributionIntegrity.SUM_ROUNDED

    repaired_and_rounded = replace(exact, repaired=True, repair_magnitude=1e-5, sum_rounded=True)
    assert repaired_and_rounded.integrity is DistributionIntegrity.REPAIRED

    for kwargs in (
        {"repaired": True, "repair_magnitude": 0.0},
        {"repaired": False, "repair_magnitude": 1e-6},
        {"repaired": False, "repair_magnitude": -1e-6},
        {"repaired": True, "repair_magnitude": math.nan},
    ):
        with pytest.raises(ValueError, match="repair_magnitude"):
            replace(exact, **kwargs)

    # SUM_ROUNDED Q intentionally regularizes rather than returning +inf
    p = build_token_distribution(
        [("id:1", math.log(0.7)), ("id:2", math.log(0.3))], requested_k=2, identity_mode="token_id"
    )
    q_sr = build_token_distribution([("id:1", 0.0)], requested_k=1, identity_mode="token_id")
    q_sr = replace(q_sr, sum_rounded=True)
    pos_sr = compare_distributions(p, q_sr)
    assert math.isfinite(pos_sr.kl_lb_nats) and pos_sr.numerically_uncertain is True

    sup_cap = DriftCapability(
        supported=True,
        route="openai_completions",
        identity_mode="token_id",
        certified_top_k=True,
        supports_completions=True,
        raw_logprobs=True,
        logprobs_kind="raw",
    )
    assert sup_cap.is_supported is True
    assert isinstance(sup_cap.as_outcome(), SupportedCapability)

    unsup_cap = DriftCapability(
        supported=False,
        route="openai_completions",
        identity_mode="text_compat",
        certified_top_k=False,
        raw_logprobs=False,
        logprobs_kind="unsupported",
        rejection_reason="no logprobs",
    )
    assert unsup_cap.is_supported is False
    assert unsup_cap.as_outcome() == UnsupportedCapability(
        route="openai_completions", rejection_reason="no logprobs"
    )

    with pytest.raises(ValueError, match="Inconsistent DriftCapability"):
        DriftCapability(
            supported=True,
            route="openai_completions",
            identity_mode="token_id",
            certified_top_k=False,
            raw_logprobs=True,
            logprobs_kind="processed",
        )
    with pytest.raises(ValueError, match="Inconsistent DriftCapability"):
        DriftCapability(
            supported=True,
            route="openai_completions",
            identity_mode="token_id",
            certified_top_k=False,
            raw_logprobs=False,
            logprobs_kind="raw",
        )
    with pytest.raises(ValueError, match="Inconsistent SupportedCapability"):
        SupportedCapability(
            route="openai_completions",
            identity_mode="token_id",
            certified_top_k=False,
            raw_logprobs=True,
            logprobs_kind="unknown",
        )

    unsealed = TestDriftPackStorage._sample_pack()
    assert unsealed.is_sealed is False and unsealed.effective_content_sha256 is None
    sealed = replace(unsealed, content_sha256="abc123")
    assert sealed.is_sealed is True and sealed.effective_content_sha256 == "abc123"


def test_deployment_to_dict_redacts_url_and_matches_pack_payload() -> None:
    dep = DriftDeploymentInfo(
        model="m-test",
        backend="vllm",
        base_url="https://user:secret@host.example:8000/v1?token=leak",
        engine_name="vllm",
        engine_version="0.8.0",
        quantization="fp8",
        server_model_id="org/m-test",
        server_model_root="/models/m-test",
        endpoint_identity="vllm@host.example",
        vocabulary_sha256="a" * 64,
        tokenizer_id="org/m-test",
        route_used="openai_completions",
    )
    serialized = dep.to_dict()
    assert serialized == {
        "model": "m-test",
        "backend": "vllm",
        "base_url": "https://***:8000/v1",
        "engine_name": "vllm",
        "engine_version": "0.8.0",
        "quantization": "fp8",
        "server_model_id": "org/m-test",
        "server_model_root": "/models/m-test",
        "endpoint_identity": "vllm@host.example",
        "vocabulary_sha256": "a" * 64,
        "tokenizer_id": "org/m-test",
        "route_used": "openai_completions",
    }
    pack = replace(TestDriftPackStorage._sample_pack(), deployment=dep)
    assert pack_to_payload(pack)["deployment"] == serialized

    empty_url_dep = DriftDeploymentInfo(model="m-empty", backend="vllm", base_url="")
    assert empty_url_dep.to_dict()["base_url"] == ""
