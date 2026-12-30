"""Unit tests for utils/metadata.py backend probing, prometheus, and model discovery."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import httpx
import pytest


def _mock_response(
    status_code: int = 200,
    json_data: Any | None = None,
    headers: dict | None = None,
    text: str = "",
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data if json_data is not None else {}
    resp.headers = headers or {}
    resp.text = text
    return resp


def _mock_async_client(responses: list[MagicMock]) -> MagicMock:
    client = MagicMock()
    client.get = AsyncMock(side_effect=responses)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.aclose = AsyncMock()
    return client


def _routed_client(routes: dict[str, MagicMock]) -> MagicMock:
    async def respond(url: str, **kwargs: Any) -> MagicMock:
        return routes.get(urlsplit(url).path, _mock_response(404))

    client = _mock_async_client([])
    client.get = AsyncMock(side_effect=respond)
    return client


@pytest.mark.asyncio
async def test_individual_probes() -> None:
    from tool_eval_bench.utils.engine_probe import (
        _probe_litellm,
        _probe_props,
        _probe_vllm_version,
    )
    from tool_eval_bench.utils.metadata import _probe_models

    # _probe_models: info, 404, connect error, api_key
    r_ok = _mock_response(
        200,
        {"data": [{"id": "qwen-7b", "root": "Qwen/Qwen2.5-7B-Instruct", "max_model_len": 32768}]},
    )
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=_mock_async_client([r_ok])
    ):
        assert await _probe_models("http://localhost:8000", None) == {
            "server_model_id": "qwen-7b",
            "server_model_root": "Qwen/Qwen2.5-7B-Instruct",
            "max_model_len": 32768,
            "owned_by": None,
        }
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(404)]),
    ):
        assert await _probe_models("http://localhost:8000", None) == {}
    err_c = _mock_async_client([])
    err_c.get = AsyncMock(side_effect=ConnectionError("refused"))
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=err_c):
        assert await _probe_models("http://localhost:8000", None) == {}
    auth_c = _mock_async_client([_mock_response(200, {"data": [{"id": "m"}]})])
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=auth_c):
        await _probe_models("http://localhost:8000", "secret-key")
    assert auth_c.get.call_args.kwargs["headers"]["Authorization"] == "Bearer secret-key"

    # _probe_vllm_version
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(200, {"version": "0.5.1"})]),
    ):
        assert await _probe_vllm_version("http://localhost:8000", None) == {
            "engine_name": "vLLM",
            "engine_version": "0.5.1",
        }
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(404)]),
    ):
        assert await _probe_vllm_version("http://localhost:8000", None) == {}

    # _probe_props (/props, /health fallback, failure)
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client(
            [_mock_response(200, {"build_info": "1234 (abc)", "total_slots": 1})]
        ),
    ):
        res = await _probe_props("http://localhost:8080")
        assert (
            res["engine_name"] == "llama.cpp"
            and res["engine_version"] == "1234 (abc)"
            and res["slot_count"] == 1
            and "gpu_count" not in res
        )
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client(
            [_mock_response(404), _mock_response(200, {"build_number": 999})]
        ),
    ):
        assert await _probe_props("http://localhost:8080") == {
            "engine_name": "llama.cpp",
            "engine_version": "b999",
        }
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(500), _mock_response(500)]),
    ):
        assert await _probe_props("http://localhost:8080") == {}

    # _probe_litellm
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client(
            [_mock_response(200, {"status": "healthy"}, {"x-litellm-version": "1.40.0"})]
        ),
    ):
        assert await _probe_litellm("http://localhost:4000", None) == {
            "engine_name": "LiteLLM",
            "engine_version": "1.40.0",
        }
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(200, {"litellm_version": "1.39.0"})]),
    ):
        assert await _probe_litellm("http://localhost:4000", None) == {
            "engine_name": "LiteLLM",
            "engine_version": "1.39.0",
        }
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(200, {"status": "ok"})]),
    ):
        assert await _probe_litellm("http://localhost:4000", None) == {}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("model-Q4_K_M.gguf", "Q4_K_M"),
        ("model-INT4-AutoRound", "INT4-AutoRound"),
        ("model-AutoRound", "AutoRound"),
        ("model-AWQ", "AWQ"),
        ("model-GPTQ", "GPTQ"),
        ("model-FP8", "FP8"),
        ("unknown-model", None),
        (None, None),
        ("", None),
        ("model-Q8_0-Q4_K_M.gguf", "Q4_K_M"),
        ("Qwen3-8B-Q4_0-GGUF", "Q4_0"),
        ("mistral-7b.Q5_1.gguf", "Q5_1"),
        ("model-IQ4_XS-00001-of-00002.gguf", "IQ4_XS"),
        ("model-iq3_xs", "IQ3_XS"),
        ("bitnet-TQ1_0.gguf", "TQ1_0"),
        ("model-Q1_0", "Q1_0"),
        ("llama-3-8b-Q4_0_4_4.gguf", "Q4_0_4_4"),
        ("llama-3-8b-Q4_0_8_8.gguf", "Q4_0_8_8"),
        ("model-Q4_0_4_4_X", "Q4_0_4_4"),
        ("gpt-oss-20b-MXFP4", "MXFP4"),
        ("gpt-oss-20b-MXFP4_MOE.gguf", "MXFP4"),
        ("Qwen3-30B-A3B-UD-Q4_K_XL.gguf", "Q4_K_XL"),
        ("model-UD-Q2_K_XL", "Q2_K_XL"),
        ("model-UD-Q5_K_XL", "Q5_K_XL"),
        ("model-UD-Q8_K_XL", "Q8_K_XL"),
        ("model-Q6_K_L.gguf", "Q6_K_L"),
        ("model-Q3_K_S", "Q3_K_S"),
        ("model-Q6_K.gguf", "Q6_K"),
        ("model.q5_k_m.gguf", "Q5_K_M"),
        ("mlx-community/Qwen3-8B-4bit", "MLX-4bit"),
        ("mlx-community/Qwen3-30B-A3B-4bit-DWQ", "MLX-4bit"),
        ("lmstudio-community/Qwen3-8B-MLX-8bit", "MLX-8bit"),
        ("mlx-community/Qwen3-8B-bf16", "BF16"),
        ("mlx-community/Qwen3-8B", None),
        ("unsloth/Llama-3.2-3B-Instruct-bnb-4bit", "BNB4"),
        ("unsloth/Llama-3.2-3B-Instruct-bnb-8bit", "BNB8"),
        ("local/Qwen3-8B-4bit", None),
        ("org/Qwen3-8B-4bit-MLX", "MLX-4bit"),
        ("mlx-community/1bitLLM-2B-bf16", "BF16"),
        ("mlx-community/Qwen3-8B-4bitNet", None),
        ("unsloth/Llama-3.2-3B-Instruct-bnb_4bit", "BNB4"),
        ("org/Llama-3.2-3B-4bit-bnb", "BNB4"),
        ("org/Airbnb-4bit-model", None),
        ("org/model-bnb-4bitnet", None),
        ("org/model-bnb-2bit", None),
        ("my-mlx-cache/Llama-3.2-3B-bnb-4bit", "BNB4"),
        ("sprint8-chat-bf16", "BF16"),
        ("Hint4-7B-FP16", "FP16"),
        ("RawQ-7B", None),
        ("POINT4-AutoRound", "AutoRound"),
        ("model-myautoround", None),
        ("model-autoround2", None),
        ("model-INT4X-AutoRound", "AutoRound"),
        ("Model-Q4_K_MYCUSTOM", None),
        ("Model-Q4_K_XL2", None),
        ("Model-Q4_K_XXS", None),
        ("Model-Q4_K_M_foo", "Q4_K_M"),
        ("Model-Q4_K_00001", "Q4_K"),
        ("Model-Q4_K_XL2-GGUF", "GGUF"),
    ],
)
def test_guess_quantization(name: str | None, expected: str | None) -> None:
    from tool_eval_bench.utils.quantization import guess_quantization

    assert guess_quantization(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "model-IQ4_K",
        "model-IQ4_KS",
        "model-IQ2_KL",
        "model-Q3_0",
        "model-Q6_0",
        "model-Q7_1",
        "model-IQ1_XXS",
        "model-IQ4_M",
        "model-Q4_0_9_9",
    ],
)
def test_unlabelled_or_ik_gguf_types(name: str) -> None:
    from tool_eval_bench.utils.quantization import guess_quantization

    assert guess_quantization(name) is None
    assert guess_quantization(f"{name}-GGUF") == "GGUF"


@pytest.mark.asyncio
async def test_probe_engine_variants() -> None:
    from tool_eval_bench.utils.metadata import _probe_engine

    # vllm, llamacpp, litellm, awq
    cases = [
        (
            "vllm",
            [
                _mock_response(
                    200,
                    {
                        "data": [
                            {
                                "id": "qwen-7b",
                                "root": "Qwen/Qwen2.5-7B-Instruct",
                                "max_model_len": 32768,
                            }
                        ]
                    },
                ),
                _mock_response(200, {"version": "0.5.1"}),
            ],
            {
                "engine_name": "vLLM",
                "engine_version": "0.5.1",
                "server_model_id": "qwen-7b",
                "max_model_len": 32768,
            },
            ("quantization",),
        ),
        (
            "llamacpp",
            [
                _mock_response(200, {"data": [{"id": "llama-model"}]}),
                _mock_response(200, {"build_info": "1234", "total_slots": 1}),
            ],
            {"engine_name": "llama.cpp", "server_model_id": "llama-model"},
            (),
        ),
        (
            "litellm",
            [
                _mock_response(200, {"data": [{"id": "gpt-4o"}]}),
                _mock_response(200, {"status": "healthy"}, {"x-litellm-version": "1.40.0"}),
            ],
            {"engine_name": "LiteLLM", "server_model_id": "gpt-4o"},
            (),
        ),
        (
            "vllm",
            [
                _mock_response(
                    200, {"data": [{"id": "qwen-7b-AWQ", "root": "Qwen/Qwen2.5-7B-AWQ"}]}
                ),
                _mock_response(200, {"version": "0.5.1"}),
            ],
            {"quantization": "AWQ"},
            (),
        ),
    ]
    for backend, resps, expected, absent in cases:
        with patch(
            "tool_eval_bench.utils.metadata.httpx.AsyncClient",
            return_value=_mock_async_client(resps),
        ):
            out = await _probe_engine("http://localhost:8000", None, backend)
        for k, v in expected.items():
            assert out[k] == v
        for k in absent:
            assert k not in out

    # unknown tries routes without duplicate fetches
    routed = _routed_client(
        {
            "/v1/models": _mock_response(200, {"data": [{"id": "fallback"}]}),
            "/props": _mock_response(200, {"build_number": 42}),
        }
    )
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=routed):
        unk = await _probe_engine("http://localhost:9999", None, "unknown")
    urls = [c.args[0] for c in routed.get.await_args_list]
    assert (
        unk["engine_name"] == "llama.cpp"
        and unk["engine_version"] == "b42"
        and unk["server_model_id"] == "fallback"
        and len(urls) == len(set(urls))
    )

    # ninfer owned_by hit/miss and sglang single request
    for owned_by, expects_name in [("ninfer", True), ("vllm", False)]:
        c = _mock_async_client([_mock_response(200, {"data": [{"id": "m", "owned_by": owned_by}]})])
        with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=c):
            res = await _probe_engine("http://localhost:8000", None, "ninfer")
        assert c.get.await_count == 1
        assert (
            (res.get("engine_name") == "NInfer" and res["owned_by"] == "ninfer")
            if expects_name
            else ("engine_name" not in res)
        )

    sg = _mock_async_client([_mock_response(200, {"data": [{"id": "sglang-model"}]})])
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=sg):
        sg_res = await _probe_engine("http://localhost:30000", None, "sglang")
    assert (
        sg_res["engine_name"] == "SGLang"
        and sg_res["server_model_id"] == "sglang-model"
        and sg.get.await_count == 1
    )

    # Hosted APIs make zero requests
    for backend, name in [
        ("gemini", "Google Gemini API"),
        ("openai", "OpenAI API"),
        ("anthropic", "Anthropic Messages API"),
    ]:
        c = _mock_async_client([])
        with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=c):
            assert await _probe_engine("https://api.example", "key", backend) == {
                "engine_name": name
            }
        assert c.get.await_count == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "# HELP vllm:num_requests_running n\n# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 3.0\n",
            ("vllm", "vLLM"),
        ),
        (
            "# HELP llamacpp:prompt_tokens_total p\nllamacpp:prompt_tokens_total 128\n",
            ("llamacpp", "llama.cpp"),
        ),
        ("sglang:num_running_reqs 1\n", ("sglang", "SGLang")),
        ("sglang_num_running_reqs 1\n", ("sglang", "SGLang")),
        ("some_other_metric 1\n", None),
        ("", None),
    ],
)
def test_detect_backend_from_metrics(text: str, expected: tuple[str, str] | None) -> None:
    from tool_eval_bench.utils.engine_probe import detect_backend_from_metrics

    assert detect_backend_from_metrics(text) == expected


@pytest.mark.asyncio
async def test_probe_backend_hint_and_root_paths() -> None:
    from tool_eval_bench.utils.engine_probe import _probe_props, _probe_vllm_version
    from tool_eval_bench.utils.metadata import probe_backend_hint

    # Metrics hit short-circuits
    mc = _mock_async_client([_mock_response(200, text="llamacpp:prompt_tokens_total 5\n")])
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=mc):
        assert await probe_backend_hint("http://192.0.2.10:8080") == ("llamacpp", "llama.cpp")
    assert mc.get.await_count == 1

    # /props fallback & empty
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_routed_client(
            {"/props": _mock_response(200, {"build_info": "1234", "total_slots": 1})}
        ),
    ):
        assert await probe_backend_hint("http://localhost:8080") == ("llamacpp", "llama.cpp")
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=_routed_client({})):
        assert await probe_backend_hint("http://localhost:9999") is None

    # /version precedence over /health and owned_by==ninfer
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client(
            [
                _mock_response(404),
                _mock_response(200, {"version": "0.11.0"}),
                _mock_response(200, {"status": "ok"}),
            ]
        ),
    ):
        assert await probe_backend_hint("http://localhost:8000") == ("vllm", "vLLM")

    order_c = _mock_async_client([])
    order_c.get = AsyncMock(
        side_effect=lambda url, **_kw: (
            _mock_response(200, {"version": "0.11.0"})
            if url.endswith("/version")
            else (
                _mock_response(404)
                if url.endswith("/metrics")
                else _mock_response(200, {"data": [{"id": "m", "owned_by": "ninfer"}]})
            )
        )
    )
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=order_c):
        assert await probe_backend_hint("http://localhost:8000") == ("vllm", "vLLM")
    assert [c.args[0] for c in order_c.get.await_args_list] == [
        "http://localhost:8000/metrics",
        "http://localhost:8000/version",
    ]

    # ninfer and sglang via owned_by
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client(
            [
                _mock_response(404),
                _mock_response(404),
                _mock_response(200, {"data": [{"id": "q", "owned_by": "ninfer"}]}),
                _mock_response(200, {"status": "ok"}),
            ]
        ),
    ):
        assert await probe_backend_hint("http://localhost:8000") == ("ninfer", "NInfer")
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client(
            [
                _mock_response(404),
                _mock_response(404),
                _mock_response(200, {"data": [{"id": "d", "owned_by": "sglang"}]}),
            ]
        ),
    ):
        assert await probe_backend_hint("http://localhost:8080") == ("sglang", "SGLang")

    # Root-level /props and /version strip /v1
    for base in ("http://host:8080", "http://host:8080/v1"):
        cp = _mock_async_client([_mock_response(200, {"build_info": "b10277", "total_slots": 2})])
        with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=cp):
            assert (await _probe_props(base))["engine_version"] == "b10277"
        assert cp.get.await_args.args[0] == "http://host:8080/props"
        cv = _mock_async_client([_mock_response(200, {"version": "0.11.0"})])
        with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=cv):
            assert (await _probe_vllm_version(base, None))["engine_version"] == "0.11.0"
        assert cv.get.await_args.args[0] == "http://host:8080/version"


@pytest.mark.asyncio
async def test_collect_run_context_and_legacy_metadata() -> None:
    from tool_eval_bench.domain.models import BenchmarkConfig
    from tool_eval_bench.utils.metadata import collect_run_context, collect_run_metadata

    with patch(
        "tool_eval_bench.utils.metadata._probe_engine",
        AsyncMock(
            return_value={"engine_name": "llama.cpp", "engine_version": "b10820", "slot_count": 3}
        ),
    ):
        ctx = await collect_run_context(
            model="m", backend="llamacpp", base_url="http://localhost:8080"
        )
    assert ctx.slot_count == 3 and ctx.gpu_count is None and ctx.to_dict()["slot_count"] == 3

    resps = [
        _mock_response(
            200,
            {
                "data": [
                    {"id": "qwen-7b", "root": "Qwen/Qwen2.5-7B-Instruct", "max_model_len": 32768}
                ]
            },
        ),
        _mock_response(200, {"version": "0.5.1"}),
    ]
    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=_mock_async_client(resps)
    ):
        full = await collect_run_context(
            model="qwen-7b",
            backend="vllm",
            base_url="http://localhost:8000",
            scenario_selector="all",
        )
    assert (
        full.model == "qwen-7b"
        and full.backend == "vllm"
        and full.server_model_id == "qwen-7b"
        and full.engine_name == "vLLM"
        and full.tool_version
        and full.hostname
    )

    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(200, {"data": [{"id": "m"}]})]),
    ):
        red = await collect_run_context(
            model="m",
            backend="vllm",
            base_url="http://192.168.1.10:8000",
            redact_url=True,
            probe_engine=True,
        )
    assert red.base_url == "http://***:8000"

    disabled_c = _mock_async_client([])
    with patch("tool_eval_bench.utils.metadata.httpx.AsyncClient", return_value=disabled_c):
        off = await collect_run_context(
            model="m", backend="vllm", base_url="http://localhost:8000", probe_engine=False
        )
    assert disabled_c.get.call_count == 0 and off.server_model_id is None

    with patch(
        "tool_eval_bench.utils.metadata.httpx.AsyncClient",
        return_value=_mock_async_client([_mock_response(200, {"data": [{"id": "legacy"}]})]),
    ):
        leg = await collect_run_metadata(
            BenchmarkConfig(model="legacy-model", backend="vllm", base_url="http://localhost:8000")
        )
    assert (
        leg["config"]["model"] == "legacy-model"
        and leg["backend_probe"]["server_model_id"] == "legacy"
    )


def test_prometheus_single_pass_parser_and_helpers() -> None:
    from tool_eval_bench.utils.prometheus import (
        metric_series,
        parse_labels,
        parse_prometheus_metrics,
        sum_metric_values,
    )

    text = (
        "# HELP vllm:kv_cache_usage_perc KV usage\n# TYPE vllm:kv_cache_usage_perc gauge\n"
        'vllm:kv_cache_usage_perc{engine="0",note="a{b}"} 0.25 1700000000\n'
        'vllm:kv_cache_usage_perc{engine="1"} 0.50\nvllm:kv_cache_usage_perc{engine="2"} NaN\n'
        'vllm:kv_cache_usage_perc{engine="3"} 1e400\nbad_line 10abc\nunclosed{a="x\n'
    )
    parsed = parse_prometheus_metrics(text)
    assert len(metric_series(parsed, "vllm:kv_cache_usage_perc")) == 2
    assert metric_series(parsed, "vllm:kv_cache_usage_perc")[0][0] == {
        "engine": "0",
        "note": "a{b}",
    }
    assert metric_series(text, "vllm:kv_cache_usage_perc")[0][1] == pytest.approx(0.25)
    assert metric_series(parsed, "missing") == []
    assert sum_metric_values(parsed, ("vllm:kv_cache_usage_perc",)) == pytest.approx(0.75)
    assert sum_metric_values(parsed, ("missing",)) is None
    assert parse_labels(None) == {} and parse_labels(r'a="x\"y", b="c\\d"') == {
        "a": 'x"y',
        "b": r"c\d",
    }
    # Single pass: an escaped backslash before "n" must not become a newline.
    assert parse_labels(r'path="C:\\new\\model",msg="a\nb"') == {
        "path": r"C:\new\model",
        "msg": "a\nb",
    }


@pytest.mark.asyncio
async def test_model_discovery_fetch_fallback_and_listing() -> None:
    from tool_eval_bench.utils.model_discovery import (
        DiscoveredModel,
        extract_model_entries,
        fetch_models_json,
        fetch_models_response,
        listed_model_ids,
        models_request,
        parse_model_listing,
    )

    anth_url, anth_headers = models_request("https://api.anthropic.com", "sk-ant", "anthropic")
    assert (
        anth_url == "https://api.anthropic.com/v1/models"
        and anth_headers["x-api-key"] == "sk-ant"
        and anth_headers["Authorization"] == "Bearer sk-ant"
    )
    gem_url, gem_headers = models_request(
        "https://generativelanguage.googleapis.com", "sk-gem", "gemini"
    )
    assert (
        gem_url == "https://generativelanguage.googleapis.com/v1beta/models"
        and gem_headers["x-goog-api-key"] == "sk-gem"
    )
    assert (
        models_request("https://generativelanguage.googleapis.com/v1", None, "gemini")[0]
        == "https://generativelanguage.googleapis.com/v1/models"
    )

    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(404, request=request)
        if request.url.path == "/v1beta/models":
            return httpx.Response(200, json={"models": [{"name": "models/g-1"}]}, request=request)
        return httpx.Response(
            200, json={"data": [{"id": "alias-1", "root": "Org/Model-One"}]}, request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await fetch_models_response("http://local:8000/v1", client=client)
        assert res.used_fallback is True and seen_paths == ["/v1/models", "/models"]
        data = await fetch_models_json("http://local:8000/v1", client=client)
        gem_data = await fetch_models_json(
            "https://generativelanguage.googleapis.com", wire_format="gemini", client=client
        )

    assert listed_model_ids(gem_data) == ["g-1"] and extract_model_entries(data) == [
        {"id": "alias-1", "root": "Org/Model-One"}
    ]
    assert parse_model_listing(data) == [
        DiscoveredModel(id="alias-1", display_name="Org/Model-One")
    ]
    assert parse_model_listing(data, prefer_root_display_name=False) == [
        DiscoveredModel(id="alias-1", display_name="alias-1")
    ]
    assert (
        parse_model_listing("not-a-dict") == []
        and parse_model_listing({"data": "bad"}) == []
        and parse_model_listing({"data": ["skip", {}]}) == []
    )
    assert (
        extract_model_entries("not-a-dict") is None
        and extract_model_entries({"data": ["not-a-dict"]}) is None
    )


@pytest.mark.asyncio
async def test_prometheus_quantization_and_engine_probe_adversarial_inputs() -> None:
    import time

    from tool_eval_bench.utils.engine_probe import (
        ProbeSession,
        _probe_models,
        backend_from_response,
        probe_json,
    )
    from tool_eval_bench.utils.prometheus import parse_labels, parse_prometheus_metrics
    from tool_eval_bench.utils.quantization import guess_quantization

    t0 = time.perf_counter()
    long_ident = "a" * 50000
    assert parse_labels(long_ident) == {}
    assert parse_prometheus_metrics(f"metric{{{long_ident}}} 1.0") == {"metric": [({}, 1.0)]}
    assert time.perf_counter() - t0 < 1.0

    for non_str in (123, ["Q4_K_M"], {"id": "Q4_K_M"}, True):
        assert guess_quantization(non_str) is None  # type: ignore[arg-type]

    deep = b"[" * 10000 + b"]" * 10000
    deep_resp = httpx.Response(200, content=deep, headers={"content-type": "application/json"})
    assert backend_from_response(deep_resp) is None

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": 123, "root": ["bad"], "max_model_len": "32768"}]},
                request=request,
            )
        return httpx.Response(
            200, content=deep, headers={"content-type": "application/json"}, request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sess = ProbeSession(client)
        probed = await _probe_models("http://localhost:8000", None, session=sess)
        assert probed["server_model_id"] is None
        assert probed["server_model_root"] is None
        assert "max_model_len" not in probed
        assert await probe_json(sess, "http://localhost:8000/deep", headers={}, what="deep") is None


def test_parse_model_listing_rejects_malformed_and_strips_valid() -> None:
    from tool_eval_bench.utils.model_discovery import DiscoveredModel, parse_model_listing

    payload = {
        "data": [
            {"id": True},
            {"id": 123},
            {"id": ["bad"]},
            {"id": {"nested": "bad"}},
            {"id": "   "},
            {"id": "  ", "name": "models/   "},
            {"name": True},
            {"name": 42},
            {"id": 999, "name": "  models/gemini-2.5  "},
            {
                "id": "  alias-1  ",
                "root": "  ",
                "displayName": True,
                "display_name": "  Friendly Name  ",
            },
            {
                "id": "alias-2",
                "root": ["bad"],
                "displayName": "  Display Two  ",
                "display_name": "ignored",
            },
            {
                "id": "alias-3",
                "root": {"bad": 1},
                "displayName": 7,
                "display_name": "   ",
            },
        ]
    }
    assert parse_model_listing(payload) == [
        DiscoveredModel(id="gemini-2.5", display_name="gemini-2.5"),
        DiscoveredModel(id="alias-1", display_name="Friendly Name"),
        DiscoveredModel(id="alias-2", display_name="Display Two"),
        DiscoveredModel(id="alias-3", display_name="alias-3"),
    ]
    assert parse_model_listing(payload, prefer_root_display_name=False) == [
        DiscoveredModel(id="gemini-2.5", display_name="gemini-2.5"),
        DiscoveredModel(id="alias-1", display_name="alias-1"),
        DiscoveredModel(id="alias-2", display_name="alias-2"),
        DiscoveredModel(id="alias-3", display_name="alias-3"),
    ]


def test_quantization_and_model_listing_hypothesis_invariants() -> None:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from tool_eval_bench.utils.model_discovery import parse_model_listing
    from tool_eval_bench.utils.quantization import guess_quantization

    @settings(max_examples=80, deadline=None)
    @given(name=st.text(max_size=200))
    def check_quantization(name: str) -> None:
        result = guess_quantization(name)
        assert result is None or (isinstance(result, str) and bool(result))

    scalars = st.none() | st.booleans() | st.integers() | st.text(max_size=30)
    entries = st.one_of(
        scalars,
        st.dictionaries(
            st.sampled_from(["id", "name", "root", "displayName", "display_name", "other"]),
            st.one_of(
                scalars,
                st.lists(scalars, max_size=2),
                st.dictionaries(st.text(max_size=4), scalars, max_size=2),
            ),
            max_size=5,
        ),
    )

    @settings(max_examples=80, deadline=None)
    @given(
        data=st.one_of(
            scalars,
            st.dictionaries(
                st.sampled_from(["data", "models", "other"]),
                st.one_of(scalars, st.lists(entries, max_size=5)),
                max_size=3,
            ),
        ),
        prefer_root=st.booleans(),
    )
    def check_listing(data: Any, prefer_root: bool) -> None:
        models = parse_model_listing(data, prefer_root_display_name=prefer_root)
        for model in models:
            assert isinstance(model.id, str) and model.id and model.id == model.id.strip()
            assert (
                isinstance(model.display_name, str)
                and model.display_name
                and model.display_name == model.display_name.strip()
            )

    check_quantization()
    check_listing()


def test_model_discovery_listing_and_context_window_helpers() -> None:
    from tool_eval_bench.utils.model_discovery import (
        extract_context_window,
        extract_tensorfold_context_length,
        model_listing_data,
        select_model_entry,
    )

    assert model_listing_data({"data": [{"id": "a"}]}) == [{"id": "a"}]
    assert model_listing_data({"data": "bad"}) == []
    assert model_listing_data(["not-a-dict"]) == []

    entries = [{"id": "m1"}, "junk", {"id": "m2", "context_window": 4096}]
    assert select_model_entry(entries, "m2") == entries[2]
    assert select_model_entry(entries, "missing") is None
    assert select_model_entry([{"id": "only"}], "other") == {"id": "only"}
    assert select_model_entry(["junk"], "other") is None

    assert extract_context_window(
        {"max_model_len": 8192, "context_window": 4096, "max_tokens": 2048}
    ) == (8192, "max_model_len")
    assert extract_context_window({"max_model_len": True, "context_window": 4096}) == (
        4096,
        "context_window",
    )
    assert extract_context_window({"context_window": 0, "max_tokens": 2048}) == (
        2048,
        "max_tokens",
    )
    assert (
        extract_context_window({"max_model_len": -1, "context_window": "8192", "max_tokens": False})
        is None
    )

    assert extract_tensorfold_context_length({"context_length": 16384}) == 16384
    assert extract_tensorfold_context_length({"context_length": True}) is None
    assert extract_tensorfold_context_length({"context_length": 0}) is None
    assert extract_tensorfold_context_length("bad") is None
