"""Deterministic MockTransport tests for URL helpers, HTTPDriftClient routes, and preflight."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters.kl_client import (
    DriftClientError,
    DriftProtocolError,
    DriftRouteError,
    HTTPDriftClient,
    LogprobsKind,
    _ActiveRoute,
    _ChatFailed,
    _ChatNotRun,
    _ChatVerified,
    _InvariantCheckFailed,
    _InvariantCheckPassed,
    _ProbeFailure,
    _Rejected,
    _SelectedCandidate,
    _TokenIdState,
    _Unprobed,
    validate_neutral_sampling,
)
from tool_eval_bench.domain.kl_drift import DriftProbeSpec, compute_prompt_sha256
from tool_eval_bench.utils.urls import completions_url, native_completion_url


def _probe(
    *,
    probe_id: str = "P1",
    interface: str = "completions",
    prompt_text: str = "Hello ",
    messages: tuple[tuple[str, str], ...] = (),
) -> DriftProbeSpec:
    return DriftProbeSpec(
        probe_id=probe_id,
        stratum="prose",
        template_style="plain",
        interface=interface,  # type: ignore[arg-type]
        prompt_text=prompt_text,
        prompt_sha256=compute_prompt_sha256(
            probe_id=probe_id,
            stratum="prose",
            template_style="plain",
            interface=interface,
            prompt_text=prompt_text,
            messages=messages,
        ),
        messages=messages,
    )


def _diffuse_tokens(
    k: int, *, base_probs: list[float] | None = None
) -> list[tuple[int, str, float]]:
    probs = base_probs or [0.40, 0.25, 0.15, 0.10, 0.05, 0.02, 0.01, 0.005]
    return [(100 + i, f"tok{i}", math.log(p)) for i, p in enumerate(probs[:k])]


class TestDriftUrlHelpersAndSamplingGuards:
    @pytest.mark.parametrize(
        ("base", "expected_comp", "expected_native"),
        [
            (
                "http://localhost:8000",
                "http://localhost:8000/v1/completions",
                "http://localhost:8000/completion",
            ),
            (
                "http://localhost:8000/v1",
                "http://localhost:8000/v1/completions",
                "http://localhost:8000/completion",
            ),
            (
                "https://proxy.example/inference/v1?api-version=2026-01&token=secret",
                "https://proxy.example/inference/v1/completions?api-version=2026-01&token=secret",
                "https://proxy.example/inference/completion?api-version=2026-01&token=secret",
            ),
        ],
    )
    def test_completions_and_native_completion_urls(
        self, base: str, expected_comp: str, expected_native: str
    ) -> None:
        assert completions_url(base) == expected_comp
        assert native_completion_url(base) == expected_native

    @pytest.mark.parametrize(
        "bad_params",
        [
            {"temperature": 0.0},
            {"temperature": 0.7},
            {"top_p": 0.9},
            {"top_k": 40},
            {"min_p": 0.05},
            {"repeat_penalty": 1.1},
            {"stream": True},
            {"echo": True},
            {"max_tokens": 8},
            {"n_predict": 4},
            {"post_sampling_probs": True},
            {"logit_bias": {"1": 2.0}},
        ],
    )
    def test_rejects_conflicting_sampler_overrides(self, bad_params: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="Conflicting sampler override"):
            validate_neutral_sampling(bad_params)
        with pytest.raises(ValueError, match="Conflicting sampler override"):
            HTTPDriftClient(
                base_url="http://localhost:8000",
                model="m",
                extra_params=bad_params,
            )

    def test_accepts_neutral_and_non_sampler_params(self) -> None:
        cleaned = validate_neutral_sampling(
            {
                "temperature": 1.0,
                "top_p": 1.0,
                "stream": False,
                "max_tokens": 1,
                "echo": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        assert cleaned["chat_template_kwargs"] == {"enable_thinking": False}


class TestHTTPDriftClientRoutes:
    @pytest.mark.asyncio
    async def test_openai_completions_token_id_fallback_and_k_plus_1_dedup(self) -> None:
        seen_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen_payloads.append(body)
            assert request.url.path == "/v1/completions"
            assert body["temperature"] in (1.0, 0.5)
            assert body["top_p"] == 1.0
            assert body["stream"] is False
            assert body["max_tokens"] == 1
            assert body["echo"] is False

            # Reject token-ID array on prompt first time
            if isinstance(body["prompt"], list):
                return httpx.Response(400, json={"error": {"message": "prompt must be a string"}})
            k = body["logprobs"]
            toks = _diffuse_tokens(min(k, 8))
            top_dict = {txt: lp for _, txt, lp in toks}
            # Inject an extra sampled tail token (K+1) on k=5 capture
            if k == 5 and "tail_sampled" not in top_dict:
                top_dict["tail_sampled"] = -12.0
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "text": "tail_sampled",
                            "logprobs": {
                                "tokens": ["tail_sampled"],
                                "token_logprobs": [-12.0],
                                "top_logprobs": [top_dict],
                            },
                        }
                    ]
                },
            )

        transport = httpx.MockTransport(handler)
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="qwen3-8b",
            backend="vllm",
            transport=transport,
        ) as client:
            cap = await client.probe_capability(k=5)
            assert cap.supported is True
            assert cap.route == "openai_completions"
            assert cap.identity_mode == "text_compat"
            assert cap.certified_top_k is True
            assert cap.raw_logprobs is True

            # Pass prefix_ids -> tries token-ID array, gets 400, falls back to text
            res1 = await client.capture_distribution(_probe(), k=5, prefix_ids=(1, 2, 3))
            assert len(res1.distribution.alternatives) == 5
            assert all(alt.key != "text:tail_sampled" for alt in res1.distribution.alternatives)
            assert res1.prefix_ids is None

            # Subsequent call should send prompt_text directly without retrying list
            res2 = await client.capture_distribution(_probe(), k=5, prefix_ids=(1, 2, 3))
            assert isinstance(seen_payloads[-1]["prompt"], str)
            assert len(res2.distribution.alternatives) == 5

    @pytest.mark.asyncio
    async def test_llamacpp_native_preserves_token_ids_and_neutral_params(self) -> None:
        seen: list[tuple[str, dict[str, Any]]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.append((request.url.path, body))
            if request.url.path == "/completion":
                assert body["post_sampling_probs"] is False
                assert body["n_predict"] == 1
                assert body["temperature"] in (1.0, 0.5)
                assert body["top_p"] == 1.0
                assert body["stream"] is False
                k = body["n_probs"]
                toks = _diffuse_tokens(min(k, 8))
                return httpx.Response(
                    200,
                    json={
                        "content": "tok0",
                        "completion_probabilities": [
                            {
                                "id": 100,
                                "token": "tok0",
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
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"tokens": [10, 20, 30]})
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        async with HTTPDriftClient(
            base_url="http://localhost:8080/v1",
            model="qwen3-8b",
            backend="llamacpp",
            transport=transport,
        ) as client:
            cap = await client.probe_capability(k=6)
            assert cap.supported is True
            assert cap.route == "llamacpp_native"
            assert cap.identity_mode == "token_id"
            assert cap.supports_native_completion is True

            toks = await client.tokenize("Hello ")
            assert toks == (10, 20, 30)

            captured = await client.capture_distribution(_probe(), k=6, prefix_ids=toks)
            assert captured.distribution.identity_mode == "token_id"
            assert captured.distribution.alternatives[0].key == "id:100"
            assert captured.distribution.alternatives[0].token_id == 100
            assert captured.distribution.alternatives[0].token_bytes == b"tok0"
            assert captured.prefix_ids == (10, 20, 30)
            assert any(path == "/completion" and p["prompt"] == [10, 20, 30] for path, p in seen)

    @pytest.mark.asyncio
    async def test_openai_chat_turn_start_never_used_for_midturn_completion(self) -> None:
        called_paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            called_paths.append(request.url.path)
            if request.url.path in ("/v1/completions", "/completion"):
                return httpx.Response(404)
            if request.url.path == "/v1/chat/completions":
                body = json.loads(request.content)
                assert body["logprobs"] is True
                k = body["top_logprobs"]
                toks = _diffuse_tokens(min(k, 8))
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "tok0"},
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "tok0",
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

        transport = httpx.MockTransport(handler)
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="gpt-test",
            backend="openai",
            transport=transport,
        ) as client:
            cap = await client.probe_capability(k=5)
            assert cap.supported is True
            assert cap.route == "openai_chat_turn_start"
            assert cap.identity_mode == "bytes"
            assert cap.supports_completions is False
            assert cap.supports_chat_turn_start is True

            # Turn-start probe works on /v1/chat/completions
            turn_probe = _probe(
                probe_id="TU1",
                interface="chat_turn_start",
                messages=(("user", "Say hi"),),
            )
            res = await client.capture_distribution(turn_probe, k=5)
            assert res.route_used == "openai_chat_turn_start"

            # Mid-turn completion probe MUST fail and NEVER hit /v1/chat/completions
            before = len(called_paths)
            with pytest.raises(DriftRouteError, match="cannot fall back"):
                await client.capture_distribution(_probe(interface="completions"), k=5)
            assert len(called_paths) == before


class TestCapabilityPreflightRejections:
    @pytest.mark.asyncio
    async def test_rejects_silent_topk_renormalization(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            k = body["logprobs"]
            raw_probs = [0.40, 0.25, 0.15, 0.10, 0.05, 0.02, 0.01, 0.005][:k]
            z = math.fsum(raw_probs)
            renorm = {f"tok{i}": math.log(p / z) for i, p in enumerate(raw_probs)}
            return httpx.Response(
                200,
                json={"choices": [{"logprobs": {"top_logprobs": [renorm]}}]},
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="renorm-model",
            transport=httpx.MockTransport(handler),
        ) as client:
            cap = await client.probe_capability(k=8)
            assert cap.supported is False
            assert cap.certified_top_k is False
            assert "renormalizes" in (cap.rejection_reason or "").lower()

    @pytest.mark.asyncio
    async def test_detects_processed_temperature_dependent_logprobs(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            k = body["logprobs"]
            temp = body["temperature"]
            logits = [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]
            scaled = [x / temp for x in logits]
            exps = [math.exp(x) for x in scaled]
            z = math.fsum(exps)
            probs = [e / z for e in exps][:k]
            top_dict = {f"tok{i}": math.log(p) for i, p in enumerate(probs)}
            return httpx.Response(
                200,
                json={"choices": [{"logprobs": {"top_logprobs": [top_dict]}}]},
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="proc-model",
            transport=httpx.MockTransport(handler),
        ) as client:
            cap = await client.probe_capability(k=6)
            assert cap.supported is True
            assert cap.raw_logprobs is False
            assert cap.logprobs_kind == "processed"
            assert cap.certified_top_k is False
            assert any("temperature" in w.lower() for w in cap.warnings)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response_json", "expected_fragment"),
        [
            ({"choices": [{"logprobs": None}]}, "null or missing logprobs"),
            ({"choices": [{"logprobs": {"top_logprobs": [{}]}}]}, "empty"),
            (
                {"choices": [{"logprobs": {"top_logprobs": [{"only": math.log(0.4)}]}}]},
                "ignored requested k",
            ),
            (
                {"choices": [{"logprobs": {"top_logprobs": [{"tok0": 4.2, "tok1": 1.1}]}}]},
                "positive logprob",
            ),
        ],
    )
    async def test_rejects_null_empty_ignored_and_raw_logit_responses(
        self, response_json: dict[str, Any], expected_fragment: str
    ) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=response_json)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="bad-model",
            transport=httpx.MockTransport(handler),
        ) as client:
            cap = await client.probe_capability(k=8)
            assert cap.supported is False
            assert expected_fragment in (cap.rejection_reason or "").lower()

    @pytest.mark.asyncio
    async def test_redacts_credentials_in_http_error_messages(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="upstream failed", request=request)

        async with HTTPDriftClient(
            base_url="http://user:supersecret@localhost:8000/v1?api_key=leak",
            model="m",
            transport=httpx.MockTransport(handler),
        ) as client:
            cap = await client.probe_capability(k=5)
            assert cap.supported is False
            assert "supersecret" not in (cap.rejection_reason or "")
            assert "leak" not in (cap.rejection_reason or "")

            with pytest.raises(DriftClientError) as exc_info:
                await client._request_step("openai_completions", _probe(), k=5)
            assert "supersecret" not in str(exc_info.value)
            assert "leak" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_protocol_errors_on_corrupt_json_and_missing_route(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>proxy</html>")

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(DriftProtocolError, match="Non-JSON"):
                await client._request_step("openai_completions", _probe(), k=5)

    @pytest.mark.asyncio
    async def test_format_variants_capped_k_top5_renorm_and_tokenize_fallback(self) -> None:
        # 1. top-5 renormalization while k=8 has mass < 0.98
        def renorm_top5_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            k = body["logprobs"]
            raw = [0.40, 0.25, 0.15, 0.08, 0.04, 0.03, 0.02, 0.01][:k]
            if k == 5:
                z = math.fsum(raw)
                raw = [p / z for p in raw]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "logprobs": {
                                "top_logprobs": [
                                    [
                                        {"token": f"t{i}", "logprob": math.log(p)}
                                        for i, p in enumerate(raw)
                                    ]
                                ]
                            }
                        }
                    ]
                },
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(renorm_top5_handler),
        ) as client:
            cap = await client.probe_capability(k=8)
            assert cap.supported is False
            assert "renormalizes" in (cap.rejection_reason or "").lower()

        # 2. Server caps top_logprobs at 5 when k=10 is requested, plus Format A & T=0.5 error fallback
        def capped_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/tokenize":
                body = json.loads(request.content)
                if "prompt" in body:
                    return httpx.Response(422, text="use content")
                return httpx.Response(200, json={"tokens": [7, 8, 9]})
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "t0",
                                            "logprob": math.log(0.4),
                                            "top_logprobs": [
                                                {
                                                    "token": f"t{i}",
                                                    "logprob": math.log(p),
                                                    "bytes": [97 + i],
                                                }
                                                for i, p in enumerate([0.4, 0.2, 0.1, 0.08, 0.05])
                                            ],
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                )
            body = json.loads(request.content)
            if body["temperature"] == 0.5:
                return httpx.Response(500, text="temp=0.5 unsupported")
            k = min(body["logprobs"], 5)
            toks = _diffuse_tokens(k)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "tok0",
                                        "logprob": toks[0][2],
                                        "top_logprobs": [
                                            {"token": txt, "logprob": lp} for _, txt, lp in toks
                                        ],
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(capped_handler),
        ) as client:
            cap = await client.probe_capability(k=10, probe_chat=True)
            assert cap.supported is True
            assert cap.certified_top_k is False
            assert cap.max_top_logprobs == 5
            assert cap.supports_chat_turn_start is True
            assert cap.logprobs_kind == "unknown"
            assert len(cap.warnings) >= 2
            assert await client.tokenize("abc") == (7, 8, 9)

        # 3. Direct capture_distribution auto-probes capability, and llamacpp 'probs' fallback
        def native_probs_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            k = body["n_probs"]
            probs = [0.4, 0.25, 0.15, 0.10, 0.05, 0.02][:k]
            return httpx.Response(
                200,
                json={
                    "completion_probabilities": [
                        {
                            "token": "tok0",
                            "probs": [
                                {"id": i, "token": f"tok{i}", "prob": p}
                                for i, p in enumerate(probs)
                            ],
                        }
                    ]
                },
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8080",
            model="m",
            backend="llamacpp",
            transport=httpx.MockTransport(native_probs_handler),
        ) as client:
            res = await client.capture_distribution(_probe(), k=6)
            assert res.route_used == "llamacpp_native"
            assert res.distribution.identity_mode == "token_id"

        # 4. All routes 404 -> unsupported capability
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
        ) as client:
            cap_missing = await client.probe_capability(k=5)
            assert cap_missing.supported is False
            assert await client.tokenize("abc") is None

        # 5. Constructor and request validation edge cases
        with pytest.raises(ValueError, match="Unsupported KL drift route"):
            HTTPDriftClient(base_url="http://localhost:8000", model="m", route="bad")  # type: ignore[arg-type]

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            route="openai_chat_turn_start",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        ) as chat_only:
            with pytest.raises(ValueError, match="positive integer"):
                await chat_only.probe_capability(k=0)
            with pytest.raises(ValueError, match="positive integer"):
                await chat_only.capture_distribution(_probe(), k=0)
            with pytest.raises(DriftRouteError, match="cannot fall back"):
                await chat_only.capture_distribution(_probe(interface="completions"), k=5)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("route", "body"),
        [
            ("openai_completions", []),
            ("openai_completions", {"choices": []}),
            ("openai_completions", {"choices": [{"logprobs": {"top_logprobs": [123]}}]}),
            ("openai_completions", {"choices": [{"logprobs": {"top_logprobs": [[]]}}]}),
            (
                "openai_completions",
                {"choices": [{"logprobs": {"top_logprobs": [{"a": {"logprob": None}}]}}]},
            ),
            (
                "openai_completions",
                {"choices": [{"logprobs": {"top_logprobs": [{"a": {"logprob": True}}]}}]},
            ),
            (
                "openai_completions",
                {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"logprob": -0.5}]}]}}]},
            ),
            ("llamacpp_native", []),
            ("llamacpp_native", {"completion_probabilities": []}),
            ("llamacpp_native", {"completion_probabilities": [{}]}),
            ("llamacpp_native", {"completion_probabilities": [{"probs": [{"prob": -0.1}]}]}),
            ("llamacpp_native", {"completion_probabilities": [{"probs": [{}]}]}),
            ("openai_chat_turn_start", []),
            ("openai_chat_turn_start", {"choices": []}),
            ("openai_chat_turn_start", {"choices": [{"logprobs": None}]}),
            ("openai_chat_turn_start", {"choices": [{"logprobs": {"content": []}}]}),
            (
                "openai_chat_turn_start",
                {"choices": [{"logprobs": {"content": [{"top_logprobs": []}]}}]},
            ),
        ],
    )
    async def test_rejects_malformed_route_payloads(self, route: str, body: Any) -> None:
        probe = (
            _probe(interface="chat_turn_start", messages=(("user", "hi"),))
            if route == "openai_chat_turn_start"
            else _probe()
        )
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            route=route,  # type: ignore[arg-type]
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=body)),
        ) as client:
            with pytest.raises(DriftProtocolError):
                await client._request_step(route, probe, k=5)  # type: ignore[arg-type]


class TestReviewRegressionsClient:
    @pytest.mark.asyncio
    async def test_bytes_null_special_token_duplicate_bpe_and_add_special_tokenize(self) -> None:
        from tool_eval_bench.adapters.kl_client import validate_neutral_sampling

        with pytest.raises(ValueError, match="repetition_penalty"):
            validate_neutral_sampling({"repetition_penalty": 1.15})

        tokenize_bodies: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if request.url.path == "/tokenize":
                tokenize_bodies.append(body)
                return httpx.Response(200, json={"tokens": [1, 2, 3]})
            if request.url.path == "/v1/completions":
                # HTTP 400 non-absent error on completions falls back when auto-routing
                return httpx.Response(400, json={"error": "not supported on completions"})
            if request.url.path == "/completion":
                k = body["n_probs"]
                toks = _diffuse_tokens(min(k, 8))
                return httpx.Response(
                    200,
                    json={
                        "content": toks[0][1],
                        "completion_probabilities": [
                            {
                                "id": 1,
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
            if request.url.path == "/v1/chat/completions":
                # Duplicate surface strings ("same") + special token with bytes=None (<|im_end|>)
                # and processed chat T=0.5 distribution
                k = body["top_logprobs"]
                is_t05 = body.get("temperature") == 0.5
                raw = [
                    {
                        "token": "same",
                        "bytes": list(b"same"),
                        "logprob": math.log(0.45 if is_t05 else 0.30),
                    },
                    {
                        "token": "same",
                        "bytes": list(b"same"),
                        "logprob": math.log(0.15 if is_t05 else 0.25),
                    },
                    {
                        "token": "<|im_end|>",
                        "bytes": None,
                        "logprob": math.log(0.20),
                    },
                    {"token": "d", "bytes": list(b"d"), "logprob": math.log(0.10)},
                    {"token": "e", "bytes": list(b"e"), "logprob": math.log(0.05)},
                ][:k]
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": raw[0]["token"]},
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": raw[0]["token"],
                                            "logprob": raw[0]["logprob"],
                                            "top_logprobs": raw,
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="qwen3",
            backend="llamacpp",
            transport=httpx.MockTransport(handler),
        ) as client:
            # First /tokenize sends add_special=True for llamacpp
            assert await client.tokenize("hello") == (1, 2, 3)
            assert tokenize_bodies[0].get("add_special") is True

            # Auto route fallback tries /completion and succeeds; chat route gets its own preflight
            chat_res = await client.capture_distribution(
                _probe(interface="chat_turn_start", messages=(("user", "hi"),)), k=5
            )
            assert chat_res.distribution.identity_mode == "text_compat"
            # Both T=0.5 shift and duplicate BPE merge disable chat top-K certification
            assert chat_res.distribution.certified_top_k is False
            merged_same = next(
                a for a in chat_res.distribution.alternatives if a.key == "text:same"
            )
            assert merged_same.prob == pytest.approx(0.55, rel=1e-9)

        # Explicit non-chat route rejects chat_turn_start cleanly instead of silently ignoring route
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="qwen3",
            route="openai_completions",
            transport=httpx.MockTransport(handler),
        ) as pinned_client:
            from tool_eval_bench.adapters.kl_client import DriftRouteError

            with pytest.raises(DriftRouteError, match="Explicit route"):
                await pinned_client.capture_distribution(
                    _probe(interface="chat_turn_start", messages=(("user", "hi"),)), k=5
                )

    @pytest.mark.asyncio
    async def test_context_length_400_does_not_disable_token_id_input(self) -> None:
        from tool_eval_bench.adapters.kl_client import _looks_like_token_id_rejection

        assert (
            _looks_like_token_id_rejection(
                400, "This model's maximum context length is 4096 tokens, prompt has 5000."
            )
            is False
        )
        assert (
            _looks_like_token_id_rejection(
                422, "Invalid type for prompt: expected string, got list of integers."
            )
            is True
        )

    @pytest.mark.asyncio
    async def test_chat_preflight_failure_does_not_latch_verified(self) -> None:
        chat_calls = 0
        chat_should_fail = True

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal chat_calls
            if request.url.path == "/v1/chat/completions":
                chat_calls += 1
                if chat_should_fail:
                    return httpx.Response(500, text="chat boom")
                body = json.loads(request.content)
                k = body["top_logprobs"]
                toks = _diffuse_tokens(min(k, 8))
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "tok0",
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
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(handler),
        ) as client:
            assert await client._ensure_chat_preflight(k=5, raise_on_error=False) is False
            calls_after_first = chat_calls
            assert calls_after_first == 1

            # Second non-raising call returns False without claiming verified or re-hitting.
            assert await client._ensure_chat_preflight(k=5, raise_on_error=False) is False
            assert chat_calls == calls_after_first

            # Raising call retries and propagates error instead of returning True.
            assert isinstance(client._chat_preflight_state, _ChatFailed)
            with pytest.raises(DriftClientError):
                await client._ensure_chat_preflight(k=5, raise_on_error=True)
            assert chat_calls == calls_after_first + 1
            with pytest.raises(DriftClientError):
                await client.capture_distribution(
                    _probe(interface="chat_turn_start", messages=(("user", "hi"),)), k=5
                )
            assert chat_calls == calls_after_first + 2

            # Once endpoint recovers, raising preflight retries, verifies, and caches success.
            chat_should_fail = False
            assert await client._ensure_chat_preflight(k=5, raise_on_error=True) is True
            assert isinstance(client._chat_preflight_state, _ChatVerified)
            calls_after_recover = chat_calls
            assert await client._ensure_chat_preflight(k=5, raise_on_error=False) is True
            assert chat_calls == calls_after_recover
            # capture_distribution reuses the verified chat preflight without re-probing.
            res = await client.capture_distribution(
                _probe(interface="chat_turn_start", messages=(("user", "hi"),)), k=5
            )
            assert res.route_used == "openai_chat_turn_start"
            assert chat_calls == calls_after_recover + 1

    @pytest.mark.asyncio
    async def test_concurrent_capture_distribution_preserves_per_request_prefix_ids(self) -> None:
        import asyncio

        a_started = asyncio.Event()
        release_a = asyncio.Event()

        def _completions_ok(k: int) -> httpx.Response:
            toks = _diffuse_tokens(min(k, 8))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "logprobs": {
                                "top_logprobs": [{txt: lp for _, txt, lp in toks}],
                            }
                        }
                    ]
                },
            )

        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            prompt = body["prompt"]
            k = body["logprobs"]
            if prompt == [1, 2, 3]:
                a_started.set()
                await release_a.wait()
                return _completions_ok(k)
            if prompt == [4, 5, 6]:
                return httpx.Response(400, json={"error": {"message": "prompt must be a string"}})
            return _completions_ok(k)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            route="openai_completions",
            transport=httpx.MockTransport(handler),
        ) as client:
            task_a = asyncio.create_task(
                client.capture_distribution(_probe(probe_id="A"), k=5, prefix_ids=(1, 2, 3))
            )
            await a_started.wait()
            res_b = await client.capture_distribution(
                _probe(probe_id="B"), k=5, prefix_ids=(4, 5, 6)
            )
            release_a.set()
            res_a = await task_a

        assert res_a.prefix_ids == (1, 2, 3)
        assert res_b.prefix_ids is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("explicit_route", "fail_mode"),
        [
            ("openai_completions", "http_500"),
            (None, "http_500"),
            (None, "all_404"),
            ("openai_completions", "renorm"),
        ],
    )
    async def test_failed_reprobe_clears_stale_route_metadata(
        self, explicit_route: str | None, fail_mode: str
    ) -> None:
        fail = False

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            k = body.get("logprobs", 5)
            if not fail:
                toks = _diffuse_tokens(min(k, 8))
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"logprobs": {"top_logprobs": [{t: lp for _, t, lp in toks}]}}]
                    },
                )
            if fail_mode == "http_500":
                return httpx.Response(500, text="server failed")
            if fail_mode == "all_404":
                return httpx.Response(404)
            raw_probs = [0.40, 0.25, 0.15, 0.10, 0.05, 0.02, 0.01, 0.005][:k]
            z = math.fsum(raw_probs)
            renorm = {f"tok{i}": math.log(p / z) for i, p in enumerate(raw_probs)}
            return httpx.Response(200, json={"choices": [{"logprobs": {"top_logprobs": [renorm]}}]})

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            route=explicit_route,  # type: ignore[arg-type]
            transport=httpx.MockTransport(handler),
        ) as client:
            assert isinstance(client._chat_preflight_state, _ChatNotRun)
            assert client._token_id_state is _TokenIdState.ENABLED
            if explicit_route is None:
                assert isinstance(client._probe_state, _Unprobed)
            else:
                assert client._probe_state == _ActiveRoute(
                    route="openai_completions",
                    identity_mode=None,
                    certified_top_k=False,
                    explicit=True,
                )

            ok_cap = await client.probe_capability(k=5)
            assert ok_cap.supported is True
            assert client._probe_state == _ActiveRoute(
                route="openai_completions",
                identity_mode="text_compat",
                certified_top_k=True,
                explicit=explicit_route is not None,
            )

            fail = True
            bad_cap = await client.probe_capability(k=5)
            assert bad_cap.supported is False
            assert isinstance(client._probe_state, _Rejected)
            assert client._probe_state.reason == bad_cap.rejection_reason
            assert client._probe_state.explicit_route == explicit_route
            if explicit_route is not None:
                assert client._candidate_routes() == [explicit_route]
                with pytest.raises(DriftRouteError, match="Explicit route"):
                    await client.capture_distribution(
                        _probe(interface="chat_turn_start", messages=(("user", "hi"),)), k=5
                    )

    @pytest.mark.asyncio
    async def test_failed_chat_reprobe_clears_verified_chat_state(self) -> None:
        fail = False

        def handler(request: httpx.Request) -> httpx.Response:
            if fail:
                return httpx.Response(500, text="chat down")
            body = json.loads(request.content)
            k = body["top_logprobs"]
            toks = _diffuse_tokens(min(k, 8))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "tok0",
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
                            }
                        }
                    ]
                },
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            route="openai_chat_turn_start",
            transport=httpx.MockTransport(handler),
        ) as client:
            ok_cap = await client.probe_capability(k=5)
            assert ok_cap.supported is True
            assert isinstance(client._probe_state, _ActiveRoute)
            assert isinstance(client._chat_preflight_state, _ChatVerified)

            fail = True
            bad_cap = await client.probe_capability(k=5)
            assert bad_cap.supported is False
            assert isinstance(client._probe_state, _Rejected)
            assert client._probe_state.explicit_route == "openai_chat_turn_start"
            assert isinstance(client._chat_preflight_state, _ChatFailed)
            assert client._chat_preflight_state.error == bad_cap.rejection_reason

    @pytest.mark.asyncio
    async def test_explicit_route_unverified_capture_and_token_id_state(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if isinstance(body["prompt"], list):
                return httpx.Response(400, json={"error": {"message": "prompt must be a string"}})
            k = body["logprobs"]
            toks = _diffuse_tokens(min(k, 8))
            return httpx.Response(
                200,
                json={"choices": [{"logprobs": {"top_logprobs": [{t: lp for _, t, lp in toks}]}}]},
            )

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            route="openai_completions",
            transport=httpx.MockTransport(handler),
        ) as client:
            assert client._probe_state == _ActiveRoute(
                route="openai_completions",
                identity_mode=None,
                certified_top_k=False,
                explicit=True,
            )
            assert client._token_id_state is _TokenIdState.ENABLED
            captured = await client.capture_distribution(_probe(), k=5, prefix_ids=(1, 2, 3))
            assert captured.distribution.certified_top_k is False
            assert captured.prefix_ids is None
            assert client._token_id_state is _TokenIdState.DISABLED

    @pytest.mark.parametrize(
        ("kind", "expected_raw"),
        [
            ("raw", True),
            ("processed", False),
            ("unknown", False),
        ],
    )
    def test_invariant_check_result_raw_logprobs_consistency(
        self, kind: LogprobsKind, expected_raw: bool
    ) -> None:
        passed = _InvariantCheckPassed(
            uniform_mode="token_id",
            certified_top_k=expected_raw,
            logprobs_kind=kind,
            max_top_k=5,
            warnings=(),
        )
        failed = _InvariantCheckFailed(
            reason="rejected",
            logprobs_kind=kind,
            max_top_k=5,
        )
        assert passed.raw_logprobs is expected_raw
        assert failed.raw_logprobs is expected_raw

    @pytest.mark.asyncio
    async def test_select_candidate_route_and_midturn_auto_probe_guards(self) -> None:
        comp_calls = 0

        def partial_fail_handler(request: httpx.Request) -> httpx.Response:
            nonlocal comp_calls
            if request.url.path == "/v1/completions":
                comp_calls += 1
                if comp_calls == 1:
                    # Peaked top1 >= 0.98 triggers a second diffuse prompt on the same route.
                    return httpx.Response(
                        200,
                        json={
                            "choices": [{"logprobs": {"top_logprobs": [{"tok0": math.log(0.99)}]}}]
                        },
                    )
                return httpx.Response(500, text="second diffuse prompt failed")
            if request.url.path == "/completion":
                body = json.loads(request.content)
                toks = _diffuse_tokens(min(body["n_probs"], 8))
                return httpx.Response(
                    200,
                    json={
                        "completion_probabilities": [
                            {
                                "id": 100,
                                "token": "tok0",
                                "logprob": toks[0][2],
                                "top_logprobs": [
                                    {"id": tid, "token": txt, "logprob": lp}
                                    for tid, txt, lp in toks
                                ],
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(partial_fail_handler),
        ) as client:
            selection = await client._select_candidate_route(
                ["openai_completions", "llamacpp_native"], k=5, pinned_route=None
            )
            assert isinstance(selection, _SelectedCandidate)
            assert selection.route == "llamacpp_native"
            assert comp_calls == 2

            # Pinned route returns _ProbeFailure immediately on non-absent failure.
            comp_calls = 0
            pinned_failure = await client._select_candidate_route(
                ["openai_completions", "llamacpp_native"],
                k=5,
                pinned_route="openai_completions",
            )
            assert isinstance(pinned_failure, _ProbeFailure)
            assert pinned_failure.route == "openai_completions"
            assert "second diffuse prompt failed" in pinned_failure.reason

        # Auto-probe selecting chat-only refuses mid-turn completions probe.
        def chat_only_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":
                body = json.loads(request.content)
                toks = _diffuse_tokens(min(body["top_logprobs"], 8))
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "tok0",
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
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(chat_only_handler),
        ) as chat_only_client:
            with pytest.raises(DriftRouteError, match="chat fallback is forbidden"):
                await chat_only_client.capture_distribution(_probe(interface="completions"), k=5)

        # Auto-probe failing all routes raises DriftProtocolError for mid-turn probe.
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
        ) as absent_client:
            with pytest.raises(DriftProtocolError, match="HTTP 404"):
                await absent_client.capture_distribution(_probe(interface="completions"), k=5)

        # Exhausting all diffuse prompts with peaked top1 still returns last candidate.
        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={"choices": [{"logprobs": {"top_logprobs": [{"tok0": math.log(0.99)}]}}]},
                )
            ),
        ) as peaked_client:
            peaked_sel = await peaked_client._select_candidate_route(
                ["openai_completions"], k=5, pinned_route="openai_completions"
            )
            assert isinstance(peaked_sel, _SelectedCandidate)
            assert peaked_sel.probe.probe_id == "__capability_diffuse_2"

    @pytest.mark.asyncio
    async def test_lifecycle_guards_double_enter_and_post_close(self) -> None:
        client = HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
        )
        # Lazy creation works before explicit close.
        assert client._get_client().is_closed is False
        # Double-enter while already open is rejected.
        with pytest.raises(RuntimeError, match="already open"):
            await client.__aenter__()

        await client.aclose()
        # Repeated aclose() is idempotent.
        await client.aclose()
        # Post-close access and re-entry are rejected because allow_reopen=False.
        with pytest.raises(RuntimeError, match="closed"):
            client._get_client()
        with pytest.raises(RuntimeError, match="closed"):
            await client.__aenter__()
        with pytest.raises(RuntimeError, match="closed"):
            await client.probe_capability(k=5)

    @pytest.mark.asyncio
    async def test_tokenize_caches_winning_schema_and_recovers_on_schema_change(self) -> None:
        # 1. After initial 422 fallback from prompt -> content, subsequent calls send 1 POST each.
        seen_bodies: list[dict[str, object]] = []
        accept_key = "content"

        def schema_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen_bodies.append(body)
            if accept_key in body:
                return httpx.Response(200, json={"tokens": [1, 2, 3]})
            return httpx.Response(422, text=f"require {accept_key}")

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(schema_handler),
        ) as client:
            assert await client.tokenize("first") == (1, 2, 3)
            assert len(seen_bodies) == 2  # prompt (422) -> content (200)
            assert "prompt" in seen_bodies[0] and "content" in seen_bodies[1]

            assert await client.tokenize("second") == (1, 2, 3)
            assert await client.tokenize("third") == (1, 2, 3)
            assert len(seen_bodies) == 4  # 1 POST per call using cached content schema
            assert all("content" in b for b in seen_bodies[2:])

            # 2. If server switches accepted schema mid-session, 400/422 falls back and refreshes cache.
            accept_key = "prompt"
            assert await client.tokenize("fourth") == (1, 2, 3)
            assert len(seen_bodies) == 6  # cached content (422) -> prompt (200)
            assert await client.tokenize("fifth") == (1, 2, 3)
            assert len(seen_bodies) == 7  # cached prompt (200)
            assert "prompt" in seen_bodies[-1]

        # 3. Absent (404), malformed JSON, non-mapping JSON, or invalid tokens return None on 1 POST.
        for resp in (
            httpx.Response(404, text="not found"),
            httpx.Response(200, json={"tokens": ["bad"]}),
            httpx.Response(200, text="not-json"),
            httpx.Response(200, json=[1, 2, 3]),
        ):
            posts = 0

            def single_handler(_req: httpx.Request, r: httpx.Response = resp) -> httpx.Response:
                nonlocal posts
                posts += 1
                return r

            async with HTTPDriftClient(
                base_url="http://localhost:8000",
                model="m",
                transport=httpx.MockTransport(single_handler),
            ) as absent_client:
                assert await absent_client.tokenize("hello") is None
                assert posts == 1

        # 4. Transport error (DriftClientError) returns None cleanly.
        def failing_handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=req)

        async with HTTPDriftClient(
            base_url="http://localhost:8000",
            model="m",
            transport=httpx.MockTransport(failing_handler),
        ) as err_client:
            assert await err_client.tokenize("hello") is None
