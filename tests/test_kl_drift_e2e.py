"""End-to-end tests for fixtures, sequential runner, persistence, offline diff, and CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from tool_eval_bench.application import run_queries
from tool_eval_bench.application.kl_drift import (
    capture_drift_pack,
    compare_live_drift,
    diff_drift_packs,
)
from tool_eval_bench.cli.drift import run_drift_cli, run_drift_diff_command
from tool_eval_bench.cli.headless import HeadlessConsole
from tool_eval_bench.domain.kl_drift import (
    DriftCapability,
    DriftDeploymentInfo,
    DriftProbeSpec,
    TokenAlternative,
    build_token_distribution,
)
from tool_eval_bench.runner.kl_drift import (
    DriftAlignmentError,
    DriftCapabilityError,
    TokenizeMode,
    run_drift_capture,
    run_drift_comparison,
)
from tool_eval_bench.runner.kl_drift_fixtures import (
    KL_DRIFT_STRATA,
    KL_DRIFT_TEMPLATE_STYLES,
    build_kl_drift_probes,
)
from tool_eval_bench.storage import db as _db
from tool_eval_bench.storage.kl_pack import load_drift_pack, save_drift_pack


def _make_deterministic_transport(
    *,
    quant_shift: float = 0.0,
    noise_flip: bool = False,
    k_cap: int = 20,
    use_native_llamacpp: bool = False,
    omit_completion_bytes: bool = False,
    supports_tokenize: bool = True,
    tracker: dict[str, Any] | None = None,
) -> httpx.MockTransport:
    """Deterministic MockTransport serving completions, native /completion, chat, and /tokenize."""
    call_counts: dict[str, int] = {}

    def _probs_for_key(seed_key: str, k: int) -> list[tuple[int, str, float]]:
        digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
        idx_num = call_counts.get(seed_key, 0)
        call_counts[seed_key] = idx_num + 1

        # Slight deterministic noise on repeats when noise_flip is enabled
        jitter = 0.008 if (noise_flip and idx_num % 2 == 1) else 0.0
        base = [
            0.55 - quant_shift - jitter,
            0.25 + quant_shift + jitter,
            0.10,
            0.05,
            0.02,
            0.01,
            0.005,
        ]
        # Ensure positive probabilities summing <= 1.0
        base = [max(1e-4, p) for p in base]
        offset = digest[0] % 5
        return [
            (200 + ((i + offset) % 20), f"tok_{(i + offset) % 20}", math.log(p))
            for i, p in enumerate(base[: min(k, k_cap)])
        ]

    def handler(request: httpx.Request) -> httpx.Response:
        if tracker is not None:
            tracker.setdefault("paths", []).append(request.url.path)

        path = request.url.path
        if path == "/tokenize" and supports_tokenize:
            body = json.loads(request.content)
            text = body.get("content") or body.get("prompt") or ""
            tok_ids = [1000 + (b % 250) for b in text.encode("utf-8")[:16]]
            return httpx.Response(200, json={"tokens": tok_ids})

        if path == "/completion" and use_native_llamacpp:
            body = json.loads(request.content)
            k = body["n_probs"]
            prompt_key = (
                ",".join(map(str, body["prompt"]))
                if isinstance(body["prompt"], list)
                else str(body["prompt"])
            )
            toks = _probs_for_key(prompt_key, k)
            return httpx.Response(
                200,
                json={
                    "content": toks[0][1],
                    "completion_probabilities": [
                        {
                            "id": toks[0][0],
                            "token": toks[0][1],
                            "logprob": toks[0][2],
                            "top_logprobs": [
                                {
                                    "id": tid,
                                    "token": txt,
                                    "bytes": list(txt.encode("utf-8")),
                                    "logprob": lp,
                                }
                                for tid, txt, lp in toks
                            ],
                        }
                    ],
                },
            )

        if path == "/v1/completions" and not use_native_llamacpp:
            body = json.loads(request.content)
            k = body["logprobs"]
            prompt_key = (
                ",".join(map(str, body["prompt"]))
                if isinstance(body["prompt"], list)
                else str(body["prompt"])
            )
            toks = _probs_for_key(prompt_key, k)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "text": toks[0][1],
                            "logprobs": {
                                "content": [
                                    {
                                        "token": toks[0][1],
                                        "logprob": toks[0][2],
                                        "top_logprobs": [
                                            {
                                                "token": txt,
                                                "logprob": lp,
                                                **(
                                                    {}
                                                    if omit_completion_bytes
                                                    else {"bytes": list(txt.encode("utf-8"))}
                                                ),
                                            }
                                            for _, txt, lp in toks
                                        ],
                                    }
                                ]
                            },
                        }
                    ]
                },
            )

        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            k = body["top_logprobs"]
            msg_key = json.dumps(body["messages"], sort_keys=True)
            toks = _probs_for_key(msg_key, k)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": toks[0][1]},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": toks[0][1],
                                        "logprob": toks[0][2],
                                        "top_logprobs": [
                                            {
                                                "token": txt,
                                                "logprob": lp,
                                                "bytes": list(txt.encode("utf-8")),
                                            }
                                            for _, txt, lp in toks
                                        ],
                                    }
                                ]
                            },
                        }
                    ]
                },
            )

        return httpx.Response(404)

    return httpx.MockTransport(handler)


class TestFixturesAndSequentialRunner:
    def test_curated_probe_suite_covers_all_strata_styles_and_depths(self) -> None:
        probes = build_kl_drift_probes()
        assert 36 <= len(probes) <= 42
        assert {p.stratum for p in probes} == set(KL_DRIFT_STRATA)
        assert {p.template_style for p in probes} == set(KL_DRIFT_TEMPLATE_STYLES)
        assert len({p.probe_id for p in probes}) == len(probes)

        deep = build_kl_drift_probes(depths=(0, 256), strata=("tool_select", "turn_start"))
        assert len(deep) == 24
        d0 = next(p for p in deep if p.probe_id == "KL-TS-01")
        d256 = next(p for p in deep if p.probe_id == "KL-TS-01@d256")
        assert d256.depth == 256
        assert len(d256.prompt_text) > len(d0.prompt_text) + 500
        assert d256.prompt_text.endswith(d0.prompt_text)

        # Must refuse silent shortening when depth exceeds context window
        with pytest.raises(ValueError, match="refusing silent shortening"):
            build_kl_drift_probes(depths=(4096,), max_context_tokens=4096)

    @pytest.mark.asyncio
    async def test_sequential_execution_and_repeatability_not_subtracted(self) -> None:
        probes = build_kl_drift_probes(strata=("prose", "turn_start"), template_styles=("plain",))
        in_flight = 0
        max_in_flight = 0
        call_num = 0

        class FakeProbe:
            async def probe_capability(self, k: int = 20) -> DriftCapability:
                return DriftCapability(
                    supported=True,
                    route="openai_completions",
                    identity_mode="text_compat",
                    certified_top_k=True,
                    supports_completions=True,
                    supports_chat_turn_start=True,
                )

            async def capture_distribution(
                self,
                probe: DriftProbeSpec,
                *,
                k: int,
                prefix_ids: tuple[int, ...] | None = None,
            ):
                nonlocal in_flight, max_in_flight, call_num
                from tool_eval_bench.domain.kl_drift import CapturedDistribution

                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                call_num += 1
                shift = 0.02 if call_num % 2 == 0 else 0.0
                dist = build_token_distribution(
                    [
                        TokenAlternative("text:a", math.log(0.70 - shift), 0.70 - shift, None, "a"),
                        TokenAlternative("text:b", math.log(0.20 + shift), 0.20 + shift, None, "b"),
                    ],
                    requested_k=k,
                    identity_mode="text_compat",
                )
                in_flight -= 1
                return CapturedDistribution(
                    distribution=dist, prefix_ids=prefix_ids, latency_ms=1.0
                )

            async def tokenize(self, text: str):
                return None

            async def aclose(self) -> None:
                return None

        dep = DriftDeploymentInfo(
            model="m", backend="vllm", base_url="http://***:8000", route_used="openai_completions"
        )
        ref_pack = await run_drift_capture(
            FakeProbe(), deployment=dep, probes=probes, k=5, repeats=3, repeat_subset_size=2
        )
        assert max_in_flight == 1
        assert ref_pack.self_repeat_pair_count == 4
        assert ref_pack.self_repeat_kl_mean is not None
        assert ref_pack.self_repeat_kl_mean > 0.0

        # Identical candidate vs reference has kl_lb_nats == 0.0 (never negative from subtracting repeat noise!)
        comp = run_drift_comparison(ref_pack, ref_pack)
        assert comp.ref_self_repeat_kl_mean == pytest.approx(ref_pack.self_repeat_kl_mean)
        assert all(pos.kl_lb_nats == 0.0 for pos in comp.positions)

    @pytest.mark.asyncio
    async def test_rejects_chat_only_endpoint_for_midturn_probes(self) -> None:
        class ChatOnlyProbe:
            async def probe_capability(self, k: int = 20) -> DriftCapability:
                return DriftCapability(
                    supported=True,
                    route="openai_chat_turn_start",
                    identity_mode="bytes",
                    certified_top_k=True,
                    supports_completions=False,
                    supports_native_completion=False,
                    supports_chat_turn_start=True,
                )

            async def capture_distribution(self, probe, *, k, prefix_ids=None):  # pragma: no cover
                raise AssertionError("should not be reached")

            async def tokenize(self, text: str):
                return None

            async def aclose(self) -> None:
                return None

        dep = DriftDeploymentInfo(model="m", backend="openai", base_url="http://***")
        with pytest.raises(DriftCapabilityError, match="cannot fall back"):
            await run_drift_capture(
                ChatOnlyProbe(),
                deployment=dep,
                probes=build_kl_drift_probes(strata=("tool_select",)),
            )


class TestDriftComparisonAlignment:
    @pytest.mark.asyncio
    async def test_alignment_checks_common_k_and_scope_labels(self, tmp_path: Path) -> None:
        probes = build_kl_drift_probes(
            strata=("tool_select", "turn_start"), template_styles=("plain",)
        )
        ref_dep = DriftDeploymentInfo(
            model="qwen3-8b-bf16",
            backend="llamacpp",
            base_url="http://***:8000",
            engine_name="llama.cpp",
            engine_version="b5000",
            quantization="BF16",
            vocabulary_sha256="vocab-abc",
            route_used="llamacpp_native",
        )
        cand_same = DriftDeploymentInfo(
            model="qwen3-8b-q4",
            backend="llamacpp",
            base_url="http://***:8001",
            engine_name="llama.cpp",
            engine_version="b5000",
            quantization="Q4_K_M",
            vocabulary_sha256="vocab-abc",
            route_used="llamacpp_native",
        )
        cand_cross = replace(
            cand_same, backend="vllm", engine_name="vLLM", route_used="openai_completions"
        )

        from tool_eval_bench.adapters.kl_client import HTTPDriftClient

        t_ref = _make_deterministic_transport(use_native_llamacpp=True)
        t_cand = _make_deterministic_transport(quant_shift=0.10, use_native_llamacpp=True)
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="qwen3-8b-bf16",
            backend="llamacpp",
            transport=t_ref,
        ) as c_ref:
            ref_pack = await run_drift_capture(c_ref, deployment=ref_dep, probes=probes, k=6)
        async with HTTPDriftClient(
            base_url="http://localhost:8001",
            model="qwen3-8b-q4",
            backend="llamacpp",
            transport=t_cand,
        ) as c_cand:
            cand_pack = await run_drift_capture(c_cand, deployment=cand_same, probes=probes, k=5)

        comp_same = run_drift_comparison(ref_pack, cand_pack)
        assert comp_same.comparison_scope == "same_engine_drift"
        assert comp_same.common_k == 5
        assert comp_same.overall_weighted.mean_kl_lb_nats > 0.0

        comp_cross = run_drift_comparison(ref_pack, replace(cand_pack, deployment=cand_cross))
        assert comp_cross.comparison_scope == "cross_deployment_drift"

        # Verify mismatch rejections
        with pytest.raises(DriftAlignmentError, match="format_version"):
            run_drift_comparison(ref_pack, replace(cand_pack, format_version=99))
        with pytest.raises(DriftAlignmentError, match="Probe manifest SHA-256"):
            run_drift_comparison(ref_pack, replace(cand_pack, probe_manifest_sha256="wrong"))
        with pytest.raises(DriftAlignmentError, match="Vocabulary SHA-256"):
            run_drift_comparison(
                ref_pack,
                replace(cand_pack, deployment=replace(cand_same, vocabulary_sha256="vocab-other")),
            )
        bad_prefix_obs = replace(cand_pack.observations[0], prefix_ids=(999, 999))
        with pytest.raises(DriftAlignmentError, match="prefix_ids mismatch"):
            run_drift_comparison(
                ref_pack,
                replace(cand_pack, observations=(bad_prefix_obs, *cand_pack.observations[1:])),
            )


class TestEndToEndApplicationAndCLI:
    @pytest.mark.asyncio
    async def test_capture_compare_live_persists_mode_run_and_redacts_secrets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        db_file = tmp_path / "data" / "benchmarks.sqlite"
        monkeypatch.setattr(_db, "_default_db_path", lambda: str(db_file))

        ref_path = tmp_path / "ref.kl.json.gz"
        t_ref = _make_deterministic_transport(use_native_llamacpp=False)
        cap_res = await capture_drift_pack(
            model="qwen3-8b-fp16",
            base_url="http://admin:refsecret@127.0.0.1:8000/v1?token=reftok",
            output_path=ref_path,
            backend="vllm",
            api_key="bearer-secret-ref",
            k=6,
            repeats=2,
            strata=("tool_select", "prose", "turn_start"),
            transport=t_ref,
        )
        assert ref_path.is_file()
        assert len(cap_res.pack.observations) == 18
        assert "refsecret" not in cap_res.pack.deployment.base_url
        assert "reftok" not in cap_res.pack.deployment.base_url

        t_cand = _make_deterministic_transport(quant_shift=0.12, noise_flip=True)
        cand_path = tmp_path / "cand.kl.json.gz"
        live_res = await compare_live_drift(
            reference_pack_path=ref_path,
            model="qwen3-8b-fp8",
            base_url="http://admin:candsecret@127.0.0.1:8001/v1?token=candtok",
            backend="vllm",
            api_key="bearer-secret-cand",
            repeats=2,
            transport=t_cand,
            output_dir=str(tmp_path / "runs"),
            label="fp8-check",
            save_candidate_path=cand_path,
        )
        assert live_res.finalized.report_path.is_file()
        report_text = live_res.finalized.report_path.read_text(encoding="utf-8")
        assert "Token-Distribution KL Drift" in report_text
        assert "candsecret" not in report_text
        assert "candtok" not in report_text
        assert "bearer-secret" not in report_text

        stored = run_queries.get_run(live_res.finalized.run_id)
        assert stored is not None
        assert stored["run_type"] == "kl-drift"
        assert stored["status"] == "completed"
        stored_blob = json.dumps(stored)
        assert "candsecret" not in stored_blob
        assert "candtok" not in stored_blob
        assert "bearer-secret" not in stored_blob

    def test_offline_diff_makes_zero_http_and_zero_sqlite_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        ref_path = tmp_path / "ref.kl.json.gz"
        cand_path = tmp_path / "cand.kl.json.gz"

        # Seed two valid packs via save_drift_pack
        probes = build_kl_drift_probes(strata=("tool_select", "prose"), template_styles=("plain",))
        p_dist = build_token_distribution(
            [("text:a", math.log(0.9)), ("text:b", math.log(0.05))],
            requested_k=2,
            identity_mode="text_compat",
        )
        q_dist = build_token_distribution(
            [("text:a", math.log(0.7)), ("text:b", math.log(0.2))],
            requested_k=2,
            identity_mode="text_compat",
        )
        cap = DriftCapability(
            supported=True,
            route="openai_completions",
            identity_mode="text_compat",
            certified_top_k=True,
            supports_completions=True,
        )
        from tool_eval_bench.domain.kl_drift import (
            DRIFT_METRIC_VERSION,
            DRIFT_PACK_FORMAT_VERSION,
            DRIFT_PROBE_MANIFEST_VERSION,
            DriftObservation,
            DriftPack,
            compute_probe_manifest_sha256,
        )

        manifest_sha = compute_probe_manifest_sha256(probes)
        ref_pack = DriftPack(
            format_version=DRIFT_PACK_FORMAT_VERSION,
            metric_version=DRIFT_METRIC_VERSION,
            probe_manifest_version=DRIFT_PROBE_MANIFEST_VERSION,
            probe_manifest_sha256=manifest_sha,
            created_at="2026-12-13T18:00:00+00:00",
            requested_k=2,
            identity_mode="text_compat",
            certified_top_k=True,
            deployment=DriftDeploymentInfo(
                model="m-ref",
                backend="vllm",
                base_url="http://***:8000",
                route_used="openai_completions",
            ),
            capability=cap,
            probes=probes,
            observations=tuple(
                DriftObservation(
                    probe_id=p.probe_id,
                    stratum=p.stratum,
                    template_style=p.template_style,
                    interface=p.interface,
                    prompt_sha256=p.prompt_sha256,
                    distribution=p_dist,
                )
                for p in probes
            ),
        )
        cand_pack = replace(
            ref_pack,
            deployment=DriftDeploymentInfo(
                model="m-cand",
                backend="vllm",
                base_url="http://***:8001",
                route_used="openai_completions",
            ),
            observations=tuple(replace(obs, distribution=q_dist) for obs in ref_pack.observations),
        )
        save_drift_pack(ref_path, ref_pack)
        save_drift_pack(cand_path, cand_pack)

        # Forbid any HTTP or SQLite calls during offline diff
        def fail_http(*_a: object, **_kw: object) -> Any:
            raise AssertionError("HTTP must not be called during offline diff")

        def fail_db(*_a: object, **_kw: object) -> Any:
            raise AssertionError("SQLite must not be touched during offline diff")

        monkeypatch.setattr(httpx, "AsyncClient", fail_http)
        monkeypatch.setattr(_db, "RunRepository", fail_db)

        comp = diff_drift_packs(ref_path, cand_path)
        assert comp.total_positions == len(probes)
        assert comp.overall_weighted.mean_kl_lb_nats > 0.0
        assert not (tmp_path / "data" / "benchmarks.sqlite").exists()

        # Test CLI diff command: Rich table + --json
        buf = StringIO()
        rich_console = Console(file=buf, width=160, force_terminal=False)
        args_rich = argparse.Namespace(drift_diff=[str(ref_path), str(cand_path)], json=False)
        run_drift_diff_command(args_rich, rich_console)
        rendered = buf.getvalue()
        assert "(nats)" in rendered
        assert "(bits)" in rendered
        assert "Overall (weighted)" in rendered
        assert "Overall (macro)" in rendered

        json_out = tmp_path / "diff.json"
        args_json = argparse.Namespace(
            drift_diff=[str(ref_path), str(cand_path)],
            json=True,
            json_file=str(json_out),
        )
        run_drift_cli(args_json, HeadlessConsole())
        parsed = json.loads(json_out.read_text(encoding="utf-8"))
        assert parsed["event"] == "drift_diff"
        assert parsed["comparison_scope"] == "same_engine_drift"
        assert parsed["total_positions"] == len(probes)

    def test_cli_capture_and_live_compare_json_and_rich(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.chdir(tmp_path)
        db_file = tmp_path / "data" / "benchmarks.sqlite"
        monkeypatch.setattr(_db, "_default_db_path", lambda: str(db_file))

        ref_path = tmp_path / "cli_ref.kl.json.gz"
        t_ref = _make_deterministic_transport(use_native_llamacpp=True)
        buf = StringIO()
        rich_console = Console(file=buf, width=140, force_terminal=False)

        cap_args = argparse.Namespace(
            model="qwen3-8b",
            base_url="http://localhost:8080",
            backend="llamacpp",
            drift_out=str(ref_path),
            drift_k=6,
            drift_strata="tool_select,turn_start",
            drift_styles="plain",
            drift_depths="0",
            json=False,
            no_probe_engine=True,
        )
        res_cap = run_drift_cli(cap_args, rich_console, transport=t_ref)
        assert ref_path.is_file()
        assert len(res_cap.pack.observations) == 4  # type: ignore[union-attr]
        assert "KL Drift Reference Pack Captured" in buf.getvalue()

        # Live compare via --json to stdout
        t_cand = _make_deterministic_transport(quant_shift=0.05, use_native_llamacpp=True)
        cmp_args = argparse.Namespace(
            model="qwen3-8b-q4",
            base_url="http://localhost:8081",
            backend="llamacpp",
            drift_ref=str(ref_path),
            drift_repeats=2,
            output_dir=str(tmp_path / "runs"),
            json=True,
            no_probe_engine=True,
        )
        run_drift_cli(cmp_args, HeadlessConsole(), transport=t_cand)
        captured = capsys.readouterr()
        stdout_payload = json.loads(captured.out)
        assert stdout_payload["event"] == "drift_compare"
        assert stdout_payload["comparison_scope"] == "same_engine_drift"
        assert "run_saved" in captured.err

        # Verify missing args exits cleanly with code 2
        with pytest.raises(SystemExit) as exc_info:
            run_drift_cli(argparse.Namespace(json=True), HeadlessConsole())
        assert exc_info.value.code == 2

        with pytest.raises(SystemExit) as exc_diff_info:
            run_drift_diff_command(argparse.Namespace(json=True), HeadlessConsole())
        assert exc_diff_info.value.code == 2

        with pytest.raises(SystemExit) as exc_bad_diff:
            run_drift_diff_command(
                argparse.Namespace(
                    drift_diff=[str(ref_path), str(tmp_path / "missing.kl.json.gz")], json=False
                ),
                rich_console,
            )
        assert exc_bad_diff.value.code == 1

    def test_fixtures_error_branches_and_chat_depth_without_system(self) -> None:
        from tool_eval_bench.runner.kl_drift_fixtures import default_manifest_sha256

        assert len(default_manifest_sha256()) == 64
        deep_tu = build_kl_drift_probes(
            depths=(128,), strata=("turn_start",), template_styles=("plain",)
        )
        assert any(p.probe_id == "KL-TU-06@d128" and p.messages[0][0] == "user" for p in deep_tu)

        with pytest.raises(ValueError, match="depths must not be empty"):
            build_kl_drift_probes(depths=())
        with pytest.raises(ValueError, match="non-negative integer"):
            build_kl_drift_probes(depths=(-1,))
        with pytest.raises(ValueError, match="Unknown KL drift strata"):
            build_kl_drift_probes(strata=("nope",))
        with pytest.raises(ValueError, match="Unknown template styles"):
            build_kl_drift_probes(template_styles=("nope",))

    @pytest.mark.asyncio
    async def test_runner_alignment_warnings_and_progress_callback(self) -> None:
        probes = build_kl_drift_probes(
            strata=("tool_select", "turn_start"), template_styles=("plain",)
        )
        seen_progress: list[tuple[int, int, str]] = []

        from tool_eval_bench.adapters.kl_client import HTTPDriftClient

        t_ref = _make_deterministic_transport(use_native_llamacpp=True, supports_tokenize=True)
        async with HTTPDriftClient(
            base_url="http://localhost:8000", model="m-ref", backend="llamacpp", transport=t_ref
        ) as c_ref:
            ref_pack = await run_drift_capture(
                c_ref,
                deployment=DriftDeploymentInfo(
                    model="m-ref",
                    backend="llamacpp",
                    base_url="http://***:8000",
                    engine_name="llama.cpp",
                    vocabulary_sha256="v1",
                    route_used="llamacpp_native",
                ),
                probes=probes,
                k=6,
                on_progress=lambda idx, tot, obs: seen_progress.append((idx, tot, obs.probe_id)),
            )
        assert len(seen_progress) == len(probes)

        t_cand = _make_deterministic_transport(
            use_native_llamacpp=False, omit_completion_bytes=True, supports_tokenize=False
        )
        async with HTTPDriftClient(
            base_url="http://localhost:8001", model="m-cand", backend="vllm", transport=t_cand
        ) as c_cand:
            cand_pack = await run_drift_capture(
                c_cand,
                deployment=DriftDeploymentInfo(
                    model="m-cand",
                    backend="vllm",
                    base_url="http://***:8001",
                    route_used="openai_completions",
                ),
                probes=probes,
                k=5,
            )

        comp = run_drift_comparison(ref_pack, cand_pack)
        assert comp.comparison_scope == "cross_deployment_drift"
        assert comp.common_k == 5
        assert any("vocabulary_sha256" in w for w in comp.warnings)
        assert any("prefix_ids" in w for w in comp.warnings)
        assert any("Mixed token identity" in w for w in comp.warnings)

        # Render Rich comparison with warnings + infinite KL row
        buf = StringIO()
        rich_console = Console(file=buf, width=160, force_terminal=False)
        inf_pos = replace(comp.positions[0], kl_lb_nats=math.inf)
        from tool_eval_bench.cli.drift import render_drift_comparison

        render_drift_comparison(
            rich_console,
            replace(
                comp,
                positions=(inf_pos, *comp.positions[1:]),
                overall_weighted=replace(comp.overall_weighted, max_kl_lb_nats=math.inf),
            ),
        )
        assert "inf" in buf.getvalue()
        assert "prefix_ids" in buf.getvalue()

        # Runner input & scope validation checks
        with pytest.raises(ValueError, match="positive integer"):
            await run_drift_capture(c_ref, deployment=ref_pack.deployment, probes=probes, k=0)
        with pytest.raises(ValueError, match="positive integer"):
            await run_drift_capture(c_ref, deployment=ref_pack.deployment, probes=probes, repeats=0)
        with pytest.raises(ValueError, match="must not be empty"):
            await run_drift_capture(c_ref, deployment=ref_pack.deployment, probes=())
        with pytest.raises(ValueError, match="Duplicate probe_id"):
            await run_drift_capture(
                c_ref, deployment=ref_pack.deployment, probes=(probes[0], probes[0])
            )

        from tool_eval_bench.runner.kl_drift import classify_comparison_scope

        assert (
            classify_comparison_scope(
                DriftDeploymentInfo(
                    model="m",
                    backend="llama_cpp",
                    base_url="http://***:1",
                    engine_version="1",
                    route_used="r",
                ),
                DriftDeploymentInfo(
                    model="m",
                    backend="llamacpp",
                    base_url="http://***:2",
                    engine_version="2",
                    route_used="r",
                ),
            )
            == "cross_deployment_drift"
        )
        assert (
            classify_comparison_scope(
                DriftDeploymentInfo(
                    model="m", backend="vllm", base_url="http://***:1", route_used="r1"
                ),
                DriftDeploymentInfo(
                    model="m", backend="vllm", base_url="http://***:2", route_used="r2"
                ),
            )
            == "cross_deployment_drift"
        )
        assert (
            classify_comparison_scope(
                DriftDeploymentInfo(model="m", backend="unknown", base_url="http://***:1"),
                DriftDeploymentInfo(model="m", backend="unknown", base_url="http://***:2"),
            )
            == "cross_deployment_drift"
        )

        # Probe ID, format_version, metric_version, and prompt_sha256 mismatches
        with pytest.raises(DriftAlignmentError, match="Probe ID set mismatch"):
            run_drift_comparison(
                ref_pack, replace(cand_pack, observations=cand_pack.observations[:-1])
            )
        with pytest.raises(DriftAlignmentError, match="format_version"):
            run_drift_comparison(replace(ref_pack, format_version=99), cand_pack)
        with pytest.raises(DriftAlignmentError, match="metric_version"):
            run_drift_comparison(replace(ref_pack, metric_version=99), cand_pack)
        with pytest.raises(DriftAlignmentError, match="metric_version"):
            run_drift_comparison(ref_pack, replace(cand_pack, metric_version=99))
        bad_sha_obs = replace(cand_pack.observations[0], prompt_sha256="badsha")
        with pytest.raises(DriftAlignmentError, match="prompt_sha256 mismatch"):
            run_drift_comparison(
                ref_pack,
                replace(cand_pack, observations=(bad_sha_obs, *cand_pack.observations[1:])),
            )

    def test_cli_capture_json_stdout_and_diff_json_stdout(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_p = tmp_path / "out.kl.json.gz"
        t_cap = _make_deterministic_transport(use_native_llamacpp=False)
        run_drift_cli(
            argparse.Namespace(
                model="m-cap",
                base_url="http://localhost:8000",
                backend="vllm",
                drift_out=str(out_p),
                drift_k=6,
                drift_strata="prose",
                drift_styles="plain",
                drift_depths=(0,),
                json=True,
                no_probe_engine=True,
            ),
            HeadlessConsole(),
            transport=t_cap,
        )
        cap_payload = json.loads(capsys.readouterr().out)
        assert cap_payload["event"] == "drift_capture"
        assert cap_payload["probe_count"] == 2

        run_drift_diff_command(
            argparse.Namespace(drift_diff=[str(out_p), str(out_p)], json=True),
            HeadlessConsole(),
        )
        diff_payload = json.loads(capsys.readouterr().out)
        assert diff_payload["event"] == "drift_diff"
        assert diff_payload["overall_weighted"]["max_kl_lb_nats"] == 0.0

        # Also exercise CLI list/int option parsers, capability warnings, and live error --json exit
        from tool_eval_bench.cli.drift import (
            _parse_int_tuple,
            _parse_str_tuple,
            render_drift_capture,
        )

        assert _parse_int_tuple(0) == (0,)
        assert _parse_int_tuple(["0", "128"]) == (0, 128)
        assert _parse_str_tuple(["prose"]) == ("prose",)
        assert _parse_str_tuple(42) == ("42",)
        with pytest.raises(ValueError):
            _parse_int_tuple({"bad": 1})

        cap_buf = StringIO()
        cap_console = Console(file=cap_buf, width=140, force_terminal=False)
        loaded_pack = load_drift_pack(out_p)
        from tool_eval_bench.application.kl_drift import DriftCaptureResult

        warn_pack = replace(
            loaded_pack,
            capability=replace(loaded_pack.capability, warnings=("processed logprobs warning",)),
        )
        render_drift_capture(
            cap_console, DriftCaptureResult(pack=warn_pack, path=out_p, content_sha256="abc123")
        )
        assert "processed logprobs warning" in cap_buf.getvalue()

        with pytest.raises(SystemExit) as live_err:
            run_drift_cli(
                argparse.Namespace(
                    model="m",
                    base_url="http://localhost:8000",
                    drift_ref=str(tmp_path / "missing_ref.kl.json.gz"),
                    json=True,
                    no_probe_engine=True,
                ),
                HeadlessConsole(),
                transport=t_cap,
            )
        assert live_err.value.code == 1
        assert "run_failed" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_rejected_prefix_ids_not_forged_and_warnings(tmp_path: Path) -> None:
    from tool_eval_bench.domain.kl_drift import CapturedDistribution, DriftCapability

    probes = build_kl_drift_probes(strata=("prose",), template_styles=("plain",))
    ref_dep = DriftDeploymentInfo(
        model="m-ref",
        backend="vllm",
        base_url="http://***:8000",
        route_used="openai_completions",
    )

    class _RefIdsProbe:
        async def probe_capability(self, k: int = 20) -> DriftCapability:
            return DriftCapability(
                supported=True,
                route="openai_completions",
                identity_mode="bytes",
                certified_top_k=True,
                supports_token_id_input=True,
                supports_completions=True,
            )

        async def tokenize(self, text: str) -> tuple[int, ...] | None:
            return (11, 22)

        async def capture_distribution(
            self, probe: Any, *, k: int, prefix_ids: tuple[int, ...] | None = None
        ) -> Any:
            dist = build_token_distribution(
                [TokenAlternative("bytes:61", 0.0, 1.0, None, "a", b"a")],
                requested_k=k,
                identity_mode="bytes",
            )
            return CapturedDistribution(distribution=dist, prefix_ids=prefix_ids, latency_ms=1.0)

        async def aclose(self) -> None:
            return None

    class _RejectIdsCandProbe(_RefIdsProbe):
        async def capture_distribution(
            self, probe: Any, *, k: int, prefix_ids: tuple[int, ...] | None = None
        ) -> Any:
            dist = build_token_distribution(
                [TokenAlternative("bytes:61", 0.0, 1.0, None, "a", b"a")],
                requested_k=k,
                identity_mode="bytes",
            )
            return CapturedDistribution(distribution=dist, prefix_ids=None, latency_ms=1.0)

    ref_pack = await run_drift_capture(
        _RefIdsProbe(),
        deployment=ref_dep,
        probes=probes,
        k=6,
    )
    cand_pack = await run_drift_capture(
        _RejectIdsCandProbe(),
        deployment=ref_dep,
        probes=probes,
        k=6,
        reference_observations={o.probe_id: o for o in ref_pack.observations},
    )
    assert all(obs.prefix_ids is None for obs in cand_pack.observations)
    comp = run_drift_comparison(ref_pack, cand_pack)
    assert any("aligned via prompt_sha256 text" in w for w in comp.warnings)
    assert any("tokenizer match is unverified" in w or "unset on both" in w for w in comp.warnings)


def test_cli_drift_compare_preserves_reference_k_and_sanitizes_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tool_eval_bench.cli.bench import _make_parser
    from tool_eval_bench.cli.parser import parse_cli_args

    monkeypatch.chdir(tmp_path)
    t_cap = _make_deterministic_transport(use_native_llamacpp=False)
    ref_path = tmp_path / "ref_k6.kl.json.gz"
    cap_k6 = run_drift_cli(
        argparse.Namespace(
            model="m-ref",
            base_url="http://localhost:8000",
            backend="vllm",
            drift_out=str(ref_path),
            drift_k=6,
            drift_strata="prose",
            drift_styles="plain",
            drift_depths=(0,),
            json=True,
            no_probe_engine=True,
        ),
        HeadlessConsole(),
        transport=t_cap,
    )
    capsys.readouterr()
    assert cap_k6.pack.requested_k == 6

    _, args_cmp = parse_cli_args(
        _make_parser,
        [
            "drift",
            "--baseline",
            str(ref_path),
            "--model",
            "hf.co/org/repo:Q4_K_M",
            "--base-url",
            "http://localhost:8000",
            "--strata",
            "prose",
            "--styles",
            "plain",
            "--json",
            "--no-probe-engine",
        ],
    )
    live_res = run_drift_cli(args_cmp, HeadlessConsole(), transport=t_cap)
    capsys.readouterr()
    assert live_res.comparison.common_k == 6

    _, args_col = parse_cli_args(
        _make_parser,
        [
            "drift",
            "capture",
            "--model",
            "hf.co/org/repo:Q4_K_M",
            "--base-url",
            "http://localhost:8000",
            "--strata",
            "prose",
            "--styles",
            "plain",
            "--json",
            "--no-probe-engine",
        ],
    )
    cap_res = run_drift_cli(args_col, HeadlessConsole(), transport=t_cap)
    assert ":" not in cap_res.path.name and cap_res.path.exists()


@pytest.mark.asyncio
async def test_tokenize_mode_downgrade_stops_sending_ref_prefix_ids_and_warns() -> None:
    from tool_eval_bench.domain.kl_drift import CapturedDistribution, DriftObservation

    probes = build_kl_drift_probes(strata=("prose",), template_styles=("plain",))
    assert len(probes) >= 2
    dep = DriftDeploymentInfo(
        model="m", backend="vllm", base_url="http://***:8000", route_used="openai_completions"
    )
    dist = build_token_distribution(
        [TokenAlternative("bytes:61", 0.0, 1.0, None, "a", b"a")],
        requested_k=4,
        identity_mode="bytes",
    )

    def _ref_obs(probe: DriftProbeSpec, ids: tuple[int, ...]) -> DriftObservation:
        return DriftObservation(
            probe_id=probe.probe_id,
            stratum=probe.stratum,
            template_style=probe.template_style,
            interface=probe.interface,
            prompt_sha256=probe.prompt_sha256,
            distribution=dist,
            prefix_ids=ids,
        )

    class _RecordingProbe:
        def __init__(self, *, tokenize_result: tuple[int, ...] | None, echo_ids: bool) -> None:
            self.tokenize_result = tokenize_result
            self.echo_ids = echo_ids
            self.tokenize_calls = 0
            self.received_prefix_ids: list[tuple[int, ...] | None] = []

        async def probe_capability(self, k: int = 20) -> DriftCapability:
            return DriftCapability(
                supported=True,
                route="openai_completions",
                identity_mode="bytes",
                certified_top_k=True,
                supports_token_id_input=True,
                supports_completions=True,
            )

        async def tokenize(self, text: str) -> tuple[int, ...] | None:
            self.tokenize_calls += 1
            return self.tokenize_result

        async def capture_distribution(
            self, probe: DriftProbeSpec, *, k: int, prefix_ids: tuple[int, ...] | None = None
        ) -> CapturedDistribution:
            self.received_prefix_ids.append(prefix_ids)
            return CapturedDistribution(
                distribution=dist,
                prefix_ids=prefix_ids if self.echo_ids else None,
                latency_ms=1.0,
            )

        async def aclose(self) -> None:
            return None

    # Mode values are stable public contract.
    assert {m.name for m in TokenizeMode} == {"ENABLED", "UNAVAILABLE", "IGNORED_BY_SERVER"}

    # IGNORED_BY_SERVER: probe 1 sends ref prefix_ids and server drops them;
    # probe 2 must NOT keep sending ref_obs.prefix_ids.
    refs_all = {p.probe_id: _ref_obs(p, (11, 22)) for p in probes}
    ignored_client = _RecordingProbe(tokenize_result=(99,), echo_ids=False)
    ignored_pack = await run_drift_capture(
        ignored_client,
        deployment=dep,
        probes=probes,
        k=4,
        reference_observations=refs_all,
    )
    assert ignored_client.received_prefix_ids == [(11, 22), *(None for _ in probes[1:])]
    assert ignored_client.tokenize_calls == 0
    assert any("ignored or rejected prefix_ids" in w for w in ignored_pack.capability.warnings)

    # UNAVAILABLE: probe 1 fails /tokenize; probe 2 has ref prefix_ids and must NOT send them.
    refs_later = {probes[1].probe_id: _ref_obs(probes[1], (33, 44))}
    unavail_client = _RecordingProbe(tokenize_result=None, echo_ids=True)
    unavail_pack = await run_drift_capture(
        unavail_client,
        deployment=dep,
        probes=probes,
        k=4,
        reference_observations=refs_later,
    )
    assert unavail_client.tokenize_calls == 1
    assert unavail_client.received_prefix_ids == [None for _ in probes]
    assert any(
        "/tokenize returned no prefix token IDs" in w for w in unavail_pack.capability.warnings
    )

    # Explicitly disabled tokenize_prefixes=False skips ref prefix_ids with no downgrade warning.
    disabled_client = _RecordingProbe(tokenize_result=(99,), echo_ids=True)
    disabled_pack = await run_drift_capture(
        disabled_client,
        deployment=dep,
        probes=probes,
        k=4,
        reference_observations=refs_all,
        tokenize_prefixes=False,
    )
    assert disabled_client.tokenize_calls == 0
    assert disabled_client.received_prefix_ids == [None for _ in probes]
    assert disabled_pack.capability.warnings == ()


def test_comparison_to_dict_rejects_nan_kl_scalar() -> None:
    from tool_eval_bench.application.kl_drift import comparison_to_dict
    from tool_eval_bench.domain.kl_drift import (
        DRIFT_METRIC_VERSION,
        DRIFT_PACK_FORMAT_VERSION,
        DriftComparison,
        StratumDriftSummary,
    )

    bad_stratum = StratumDriftSummary(
        stratum="prose",
        count=1,
        mean_kl_lb_nats=math.nan,
        p50_kl_lb_nats=0.0,
        p95_kl_lb_nats=0.0,
        p99_kl_lb_nats=0.0,
        max_kl_lb_nats=0.0,
        mean_jsd_lb_bits=0.0,
        p50_jsd_lb_bits=0.0,
        p95_jsd_lb_bits=0.0,
        max_jsd_lb_bits=0.0,
        top1_agreement_rate=1.0,
        near_tie_rate=0.0,
        ref_winner_in_cand_topk_rate=1.0,
        high_tail_uncertainty_rate=0.0,
        mean_ref_tail_mass=0.0,
        mean_cand_tail_mass=0.0,
        numerically_uncertain_count=0,
        infinite_kl_count=0,
    )
    dep = DriftDeploymentInfo(model="m", backend="vllm", base_url="http://***:8000")
    comp = DriftComparison(
        metric_version=DRIFT_METRIC_VERSION,
        format_version=DRIFT_PACK_FORMAT_VERSION,
        probe_manifest_sha256="0" * 64,
        comparison_scope="same_engine_drift",
        ref_deployment=dep,
        cand_deployment=dep,
        common_k=1,
        identity_mode="token_id",
        total_positions=1,
        overall_weighted=bad_stratum,
        overall_macro=bad_stratum,
        strata=(bad_stratum,),
        positions=(),
    )
    with pytest.raises(ValueError, match="Expected finite KL float"):
        comparison_to_dict(comp)


def test_drift_flag_with_ref_and_cand_routes_offline_without_server_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from tool_eval_bench.cli import dispatch, helpers, server, session_setup

    out_p = tmp_path / "pack.kl.json.gz"
    t_cap = _make_deterministic_transport(use_native_llamacpp=False)
    run_drift_cli(
        argparse.Namespace(
            model="m-cap",
            base_url="http://localhost:8000",
            backend="vllm",
            drift_out=str(out_p),
            drift_k=6,
            drift_strata="prose",
            drift_styles="plain",
            drift_depths=(0,),
            json=True,
            no_probe_engine=True,
        ),
        HeadlessConsole(),
        transport=t_cap,
    )
    capsys.readouterr()

    def _no_endpoint(*_a: object, **_kw: object) -> Any:
        raise AssertionError("Offline drift diff must not resolve or discover a server")

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(server, "discover_server", _no_endpoint)
    monkeypatch.setattr(session_setup, "_resolve_endpoint", _no_endpoint)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "--drift",
            "--drift-ref",
            str(out_p),
            "--drift-cand",
            str(out_p),
            "--json",
        ],
    )
    dispatch.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["event"] == "drift_diff"
    assert payload["overall_weighted"]["max_kl_lb_nats"] == 0.0


def test_comparison_and_pack_share_redacted_deployment_serialization() -> None:
    from tool_eval_bench.application.kl_drift import comparison_to_dict
    from tool_eval_bench.domain.kl_drift import (
        DRIFT_METRIC_VERSION,
        DRIFT_PACK_FORMAT_VERSION,
        DRIFT_PROBE_MANIFEST_VERSION,
        DriftComparison,
        DriftDeploymentInfo,
        DriftPack,
        StratumDriftSummary,
    )
    from tool_eval_bench.storage.kl_pack import pack_to_payload

    ref_dep = DriftDeploymentInfo(
        model="ref-m",
        backend="vllm",
        base_url="http://admin:pw@ref.local:8000/v1?key=1",
        engine_name="vllm",
        route_used="openai_completions",
    )
    cand_dep = DriftDeploymentInfo(
        model="cand-m",
        backend="sglang",
        base_url="http://tok@cand.local:9000/v1?secret=2",
        quantization="fp8",
    )
    stratum = StratumDriftSummary(
        stratum="overall",
        count=0,
        mean_kl_lb_nats=0.0,
        p50_kl_lb_nats=0.0,
        p95_kl_lb_nats=0.0,
        p99_kl_lb_nats=0.0,
        max_kl_lb_nats=0.0,
        mean_jsd_lb_bits=0.0,
        p50_jsd_lb_bits=0.0,
        p95_jsd_lb_bits=0.0,
        max_jsd_lb_bits=0.0,
        top1_agreement_rate=1.0,
        near_tie_rate=0.0,
        ref_winner_in_cand_topk_rate=1.0,
        high_tail_uncertainty_rate=0.0,
        mean_ref_tail_mass=0.0,
        mean_cand_tail_mass=0.0,
        numerically_uncertain_count=0,
        infinite_kl_count=0,
    )
    comparison = DriftComparison(
        metric_version=DRIFT_METRIC_VERSION,
        format_version=DRIFT_PACK_FORMAT_VERSION,
        probe_manifest_sha256="0" * 64,
        comparison_scope="cross_deployment_drift",
        ref_deployment=ref_dep,
        cand_deployment=cand_dep,
        common_k=5,
        identity_mode="token_id",
        total_positions=0,
        overall_weighted=stratum,
        overall_macro=stratum,
        strata=(stratum,),
        positions=(),
    )
    pack = DriftPack(
        format_version=DRIFT_PACK_FORMAT_VERSION,
        metric_version=DRIFT_METRIC_VERSION,
        probe_manifest_version=DRIFT_PROBE_MANIFEST_VERSION,
        probe_manifest_sha256="0" * 64,
        created_at="2026-01-01T00:00:00Z",
        requested_k=5,
        identity_mode="token_id",
        certified_top_k=True,
        deployment=ref_dep,
        capability=DriftCapability(
            supported=True,
            route="openai_completions",
            identity_mode="token_id",
            certified_top_k=True,
            supports_completions=True,
        ),
        probes=(),
        observations=(),
    )

    comp_dict = comparison_to_dict(comparison)
    pack_dict = pack_to_payload(pack)
    assert comp_dict["ref_deployment"] == ref_dep.to_dict()
    assert comp_dict["ref_deployment"] == pack_dict["deployment"]
    assert comp_dict["cand_deployment"] == cand_dep.to_dict()
    assert comp_dict["ref_deployment"]["base_url"] == "http://***:8000/v1"
    assert comp_dict["cand_deployment"]["base_url"] == "http://***:9000/v1"
