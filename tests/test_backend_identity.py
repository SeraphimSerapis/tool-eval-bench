"""Engine identity is not implied by a health response, port, or compatible metrics."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest

from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli.server import DISCOVERY_PORTS
from tool_eval_bench.utils import engine_probe, metadata
from tool_eval_bench.utils.server_discovery import detect_backend_from_response


@pytest.mark.parametrize("body", [{}, {"status": "ok"}, {"version": "0.16.2"}])
async def test_generic_props_and_health_do_not_identify_llamacpp(monkeypatch, body):
    real_client = httpx.AsyncClient

    def respond(request):
        if request.url.path in ("/props", "/health"):
            return httpx.Response(200, json=body)
        return httpx.Response(404)

    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    assert await metadata.probe_backend_hint("http://test") is None
    assert "engine_name" not in await metadata._probe_engine("http://test", None, "unknown")


@pytest.mark.parametrize(
    "path,body,headers",
    [
        ("/v1/models", {"data": [{"owned_by": "llamacpp"}]}, {}),
        ("/v1/models", {"data": []}, {"server": "llama.cpp"}),
        ("/props", {"build_info": "b11418-9871df591", "total_slots": 2}, {}),
        ("/props", {"default_generation_settings": {}, "total_slots": 2}, {}),
    ],
)
async def test_llamacpp_positive_identifiers(monkeypatch, path, body, headers):
    real_client = httpx.AsyncClient

    def respond(request):
        if request.url.path == path:
            return httpx.Response(200, json=body, headers=headers)
        return httpx.Response(404)

    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    assert await metadata.probe_backend_hint("http://test/v1") == ("llamacpp", "llama.cpp")
    info = await metadata._probe_engine("http://test/v1", None, "unknown")
    assert info["engine_name"] == "llama.cpp"


LLAMA_PROPS = {
    "build_info": "b11418-9871df591",
    "default_generation_settings": {"n_ctx": 8192},
    "total_slots": 2,
}


def _install(monkeypatch, respond):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )


async def test_real_llamacpp_is_identified_by_owner_and_reports_its_build(monkeypatch):
    def respond(request):
        body = {
            "/v1/models": {"data": [{"id": "m", "owned_by": "llamacpp"}]},
            "/props": LLAMA_PROPS,
            "/health": {"status": "ok"},
        }.get(request.url.path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    _install(monkeypatch, respond)
    assert await metadata.probe_backend_hint("http://test") == ("llamacpp", "llama.cpp")
    info = await metadata._probe_engine("http://test", None, "unknown")
    assert info["engine_name"] == "llama.cpp"
    assert info["engine_version"] == "b11418-9871df591"
    assert info["slot_count"] == 2


@pytest.mark.parametrize("api_key", ["test-key", None])
async def test_keyed_llamacpp_gets_the_key_only_when_one_is_given(monkeypatch, api_key):
    # llama-server --api-key protects everything except /health.
    seen: list[httpx.Request] = []

    def respond(request):
        seen.append(request)
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.headers.get("authorization") != "Bearer test-key":
            return httpx.Response(401)
        body = {"/v1/models": {"data": [{"id": "m"}]}, "/props": LLAMA_PROPS}.get(path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    _install(monkeypatch, respond)
    hint = await metadata.probe_backend_hint("http://test", api_key)
    info = await metadata._probe_engine("http://test", api_key, "llamacpp")

    if api_key:
        assert hint == ("llamacpp", "llama.cpp")
        assert info["engine_version"] == "b11418-9871df591"
        props = [r for r in seen if r.url.path == "/props"]
        assert props and all(r.headers["authorization"] == "Bearer test-key" for r in props)
    else:
        assert hint is None
        assert "engine_name" not in info
        assert all("authorization" not in r.headers for r in seen)


@pytest.mark.parametrize(
    ("props_extra", "headers", "is_llamacpp"),
    [
        # Another server named on the response: the llama shape is not trusted.
        ({}, {"server": "litellm"}, False),
        ({"build_info": "Strata 0.1.40.3"}, {}, False),
        # llama.cpp named, or nothing named: the shape decides.
        ({}, {"server": "llama.cpp"}, True),
        ({}, {}, True),
    ],
)
async def test_props_naming_another_server_is_not_llamacpp(
    monkeypatch, props_extra, headers, is_llamacpp
):
    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(200, json={**LLAMA_PROPS, **props_extra}, headers=headers)
        return httpx.Response(404)

    _install(monkeypatch, respond)
    info = await metadata._probe_engine("http://test", None, "llamacpp")
    assert (info.get("engine_name") == "llama.cpp") is is_llamacpp


async def test_server_header_on_props_is_a_declared_identity(monkeypatch):
    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(200, json=LLAMA_PROPS, headers={"server": "litellm"})
        return httpx.Response(404)

    _install(monkeypatch, respond)
    assert await metadata.probe_backend_hint("http://test") == ("litellm", "LiteLLM")


@pytest.mark.parametrize(
    ("path", "server", "hint"),
    [
        ("/health", "litellm", ("litellm", "LiteLLM")),
        ("/props", "vllm/0.6.3", ("vllm", "vLLM")),
    ],
)
async def test_unlabelled_engine_name_agrees_with_a_declared_only_hint(
    monkeypatch, path, server, hint
):
    # The Server header is the only evidence, so the vLLM and LiteLLM metadata
    # probes find nothing. The engine name must still match the hint.
    def respond(request):
        if request.url.path == path:
            return httpx.Response(200, json={"status": "ok"}, headers={"server": server})
        return httpx.Response(404)

    _install(monkeypatch, respond)
    assert await metadata.probe_backend_hint("http://test") == hint
    info = await metadata._probe_engine("http://test", None, "unknown")
    assert info == {"engine_name": hint[1]}


@pytest.mark.parametrize(
    ("path", "response", "expected"),
    [
        (
            "/version",
            httpx.Response(200, json={"version": "0.11.0"}),
            {"engine_name": "vLLM", "engine_version": "0.11.0"},
        ),
        (
            "/health",
            httpx.Response(200, json={}, headers={"x-litellm-version": "1.77.0"}),
            {"engine_name": "LiteLLM", "engine_version": "1.77.0"},
        ),
    ],
)
async def test_unlabelled_vllm_and_litellm_report_their_versions(
    monkeypatch, path, response, expected
):
    def respond(request):
        return response if request.url.path == path else httpx.Response(404)

    _install(monkeypatch, respond)
    assert await metadata._probe_engine("http://test", None, "unknown") == expected


async def test_owner_declared_first_wins_over_a_props_naming_strata(monkeypatch):
    # /v1/models is asked before /props. Its owner labels the server, but a
    # /props that names Strata is still not read as a llama.cpp build.
    def respond(request):
        body = {
            "/v1/models": {"data": [{"id": "m", "owned_by": "llamacpp"}]},
            "/props": {**LLAMA_PROPS, "build_info": "Strata 0.1.40.3"},
        }.get(request.url.path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    _install(monkeypatch, respond)
    assert await metadata.probe_backend_hint("http://test") == ("llamacpp", "llama.cpp")
    info = await metadata._probe_engine("http://test", None, "unknown")
    assert info["engine_name"] == "llama.cpp"
    assert "engine_version" not in info
    assert "slot_count" not in info


@pytest.mark.parametrize(
    ("backend", "engine_name"), [("strata", "Strata"), ("tabbyapi", "TabbyAPI")]
)
async def test_explicit_label_on_llamacpp_is_trusted(monkeypatch, backend, engine_name):
    def respond(request):
        body = {
            "/v1/models": {"data": [{"id": "m", "owned_by": "llamacpp"}]},
            "/props": LLAMA_PROPS,
        }.get(request.url.path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    _install(monkeypatch, respond)
    info = await metadata._probe_engine("http://test", None, backend)
    assert info["engine_name"] == engine_name
    assert info["max_model_len"] == 8192
    assert info["slot_count"] == 2
    assert "engine_version" not in info


async def test_explicit_llamacpp_label_on_versioned_strata_records_no_engine(monkeypatch):
    def respond(request):
        body = {
            "/v1/models": {"data": [{"id": "m"}]},
            "/props": {**LLAMA_PROPS, "build_info": "Strata 0.1.40.3"},
            "/health": {"status": "ok", "service": "strata"},
        }.get(request.url.path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    _install(monkeypatch, respond)
    info = await metadata._probe_engine("http://test", None, "llamacpp")
    assert "engine_name" not in info
    assert "engine_version" not in info
    assert "slot_count" not in info


@pytest.mark.parametrize("reverse", [False, True])
def test_halogen_identity_overrides_borrowed_metrics(reverse):
    # Halogen 0.16.2 documents both namespaces for llama-swap compatibility.
    lines = ["llamacpp:prompt_tokens_total 0", "halogen:requests_total 0"]
    if reverse:
        lines.reverse()
    assert engine_probe.detect_backend_from_metrics("\n".join(lines)) == (
        "halogen",
        "Halogen Flash",
    )
    assert engine_probe.detect_backend_from_metrics("# halogen:requests_total 0") is None


async def test_halogen_metrics_identify_backend_and_existing_adapter(monkeypatch):
    real_client = httpx.AsyncClient

    def respond(request):
        if request.url.path == "/metrics":
            return httpx.Response(
                200, text="llamacpp:prompt_tokens_total 0\nhalogen:requests_total 0\n"
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    assert await metadata.probe_backend_hint("http://test") == ("halogen", "Halogen Flash")
    context = await metadata.collect_run_context(
        model="m", backend="halogen", base_url="http://test"
    )
    assert context.engine_name == "Halogen Flash"
    assert context.engine_version is None
    service = BenchmarkService(repo=None, reporter=None)
    assert isinstance(service._adapter_for("halogen"), OpenAICompatibleAdapter)
    assert isinstance(service._adapter_for("unknown"), OpenAICompatibleAdapter)


@pytest.mark.parametrize("port", [p for p, _, _ in DISCOVERY_PORTS] + [9999])
@pytest.mark.parametrize("server", ["", "uvicorn", "ollama"])
def test_ports_and_unrelated_headers_do_not_identify_an_engine(port, server):
    response = httpx.Response(200, json={"data": []}, headers={"server": server})
    assert detect_backend_from_response(response, port) == ("unknown", "inference server")


async def test_public_api_defaults_to_unknown_without_changing_adapter(monkeypatch):
    from tool_eval_bench.api import run_benchmark
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

    run = AsyncMock(return_value={"scores": {}})
    monkeypatch.setattr(BenchmarkService, "run_benchmark", run)
    _install(monkeypatch, lambda request: httpx.Response(404))
    await run_benchmark(
        model="m", base_url="http://test", persist=False, scenarios=ALL_SCENARIOS[:1]
    )
    assert run.call_args.kwargs["backend"] == "unknown"
    assert run.call_args.kwargs["wire_format"] is None


# Strata's /metrics in the Prometheus text format, from serve/prometheus.py
# render() at Niko1221/Strata@fb58e0d for an idle server. Trimmed to fewer
# families and buckets; every kept line is verbatim and in upstream order.
STRATA_PROMETHEUS = """\
# HELP vllm:num_requests_running Requests reading their prompt or generating.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="Qwen3-8B"} 0
# HELP vllm:prompt_tokens_total Prompt tokens of the finished requests.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="Qwen3-8B"} 1200
# HELP vllm:spec_decode_num_accepted_tokens_total MTP draft tokens accepted.
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen3-8B"} 0
# HELP vllm:time_to_first_token_seconds Time to the first token.
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{model_name="Qwen3-8B",le="0.001"} 0
vllm:time_to_first_token_seconds_bucket{model_name="Qwen3-8B",le="+Inf"} 0
vllm:time_to_first_token_seconds_sum{model_name="Qwen3-8B"} 0.0
vllm:time_to_first_token_seconds_count{model_name="Qwen3-8B"} 0
# HELP strata:live_state 1 for what the engine is doing (live.state).
# TYPE strata:live_state gauge
strata:live_state{model_name="Qwen3-8B",state="unloaded"} 0
strata:live_state{model_name="Qwen3-8B",state="idle"} 1
strata:live_state{model_name="Qwen3-8B",state="reading"} 0
strata:live_state{model_name="Qwen3-8B",state="generating"} 0
# HELP strata:engine_max_context The engine's context (engine.max_context).
# TYPE strata:engine_max_context gauge
strata:engine_max_context{model_name="Qwen3-8B"} 32768
"""

# The default JSON /metrics, which Service.metrics() returns, compacted as
# Strata's _json() sends it.
STRATA_METRICS_JSON = {
    "engine": {"model": "Qwen3-8B", "max_context": 32768, "images": False},
    "live": {"state": "idle", "queued": 0},
    "requests": [],
    "totals": {"requests": 3, "prompt_tokens": 1200, "output_tokens": 300},
}


@pytest.mark.parametrize("reverse", [False, True])
def test_strata_prometheus_metrics_name_strata_not_vllm(reverse):
    # Strata exports vLLM's metric names so vLLM dashboards read it unchanged.
    lines = STRATA_PROMETHEUS.splitlines()
    if reverse:
        lines.reverse()
    assert engine_probe.detect_backend_from_metrics("\n".join(lines)) == ("strata", "Strata")


def test_vllm_metrics_without_a_strata_namespace_stay_vllm():
    vllm_only = "\n".join(line for line in STRATA_PROMETHEUS.splitlines() if "strata:" not in line)
    assert engine_probe.detect_backend_from_metrics(vllm_only) == ("vllm", "vLLM")
    assert engine_probe.detect_backend_from_metrics("# HELP strata:live_state x\n") is None


def test_strata_default_json_metrics_name_no_engine():
    text = httpx.Response(200, json=STRATA_METRICS_JSON).text
    assert engine_probe.detect_backend_from_metrics(text) is None


def _strata(*, prometheus: bool):
    """A Strata server: no /version, a declared /health service, versioned /props.

    With *prometheus*, /metrics serves the text format, as Strata does for
    ``Accept: text/plain`` or ``?format=prometheus``. Otherwise it applies
    Strata's own negotiation, which gives the probe's ``Accept: */*`` JSON.
    """

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/metrics":
            accept = request.headers.get("accept", "")
            negotiated = "text/plain" in accept or "openmetrics" in accept
            if prometheus or negotiated or "format=prometheus" in str(request.url.query):
                return httpx.Response(200, text=STRATA_PROMETHEUS)
            return httpx.Response(200, json=STRATA_METRICS_JSON)
        body = {
            "/v1/models": {"object": "list", "data": [{"id": "m", "object": "model"}]},
            "/health": {"status": "ok", "max_context": 32768, "service": "strata"},
            "/props": {
                "default_generation_settings": {"n_ctx": 32768, "params": {}},
                "total_slots": 2,
                "build_info": "Strata 0.1.40.3",
            },
        }.get(path)
        return httpx.Response(200, json=body) if body else httpx.Response(404)

    return respond


@pytest.mark.parametrize("prometheus", [False, True])
async def test_strata_is_identified_whichever_metrics_format_it_serves(monkeypatch, prometheus):
    _install(monkeypatch, _strata(prometheus=prometheus))

    hint = await metadata.probe_backend_hint("http://test")
    context = await metadata.collect_run_context(
        model="m", backend=hint[0] if hint else "unknown", base_url="http://test"
    )

    assert hint == ("strata", "Strata")
    assert context.engine_name == "Strata"
    assert context.engine_version == "0.1.40.3"
    assert context.max_model_len == 32768
    assert context.slot_count == 2


# TandemLLM 0.11.4 as it answers without a key: its own model first, then a relay
# backend under another owner, the same Server header on every response, and a
# /metrics that wants a bearer token. Trimmed to the fields the probes read.
TANDEMLLM_SERVER = {"server": "TandemLLM Python/3.11.16"}
TANDEMLLM_MODELS = {
    "object": "list",
    "data": [
        {"id": "TandemLLM", "object": "model", "owned_by": "tandemllm"},
        {"id": "deepseek-flash", "object": "model", "owned_by": "deepseek"},
    ],
}
TANDEMLLM_HEALTH = {"status": "ok", "model": "TandemLLM", "version": "0.11.4+exl3-6.0"}


def _tandemllm(models=TANDEMLLM_MODELS, headers=TANDEMLLM_SERVER):
    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/metrics":
            return httpx.Response(401, headers=headers)
        body = {"/v1/models": models, "/health": TANDEMLLM_HEALTH}.get(path)
        return httpx.Response(200 if body else 404, json=body or {}, headers=headers)

    return respond


async def test_tandemllm_is_identified_by_owner_and_reports_its_version(monkeypatch):
    _install(monkeypatch, _tandemllm())
    assert await metadata.probe_backend_hint("http://test/v1") == ("tandemllm", "TandemLLM")
    info = await metadata._probe_engine("http://test/v1", None, "unknown", model="TandemLLM")
    assert info["engine_name"] == "TandemLLM"
    assert info["engine_version"] == "0.11.4+exl3-6.0"
    assert info["server_model_id"] == "TandemLLM"


async def test_tandemllm_server_header_identifies_it_behind_a_relay_listed_first(monkeypatch):
    relay_first = {"data": list(reversed(TANDEMLLM_MODELS["data"]))}
    _install(monkeypatch, _tandemllm(models=relay_first))
    assert await metadata.probe_backend_hint("http://test") == ("tandemllm", "TandemLLM")
    info = await metadata._probe_engine("http://test", None, "unknown")
    assert info["engine_name"] == "TandemLLM"
    assert info["engine_version"] == "0.11.4+exl3-6.0"


async def test_explicit_tandemllm_label_is_trusted(monkeypatch):
    # A proxy that rewrites the owner and drops the Server header hides identity.
    anonymous = {"data": [{"id": "TandemLLM", "object": "model"}]}
    _install(monkeypatch, _tandemllm(models=anonymous, headers={}))
    assert await metadata.probe_backend_hint("http://test") is None
    info = await metadata._probe_engine("http://test", None, "tandemllm")
    assert info["engine_name"] == "TandemLLM"
    assert info["engine_version"] == "0.11.4+exl3-6.0"
    service = BenchmarkService(repo=None, reporter=None)
    assert isinstance(service._adapter_for("tandemllm"), OpenAICompatibleAdapter)


@pytest.mark.parametrize("server", ["Tandem", "TandemLLM-proxy", "uvicorn TandemLLM"])
def test_near_miss_server_headers_do_not_identify_tandemllm(server):
    response = httpx.Response(200, json={"data": []}, headers={"server": server})
    assert detect_backend_from_response(response, 8000) == ("unknown", "inference server")


async def test_vllm_metrics_server_without_version_endpoint_records_engine_name(monkeypatch):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text="vllm:num_requests_running 1\n")
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "glm-5.3",
                            "owned_by": "custom-proxy",
                            "max_model_len": 1048576,
                        },
                        {
                            "id": "glm53",
                            "owned_by": "custom-proxy",
                            "max_model_len": 1048576,
                        },
                    ]
                },
            )
        return httpx.Response(404)

    _install(monkeypatch, respond)
    hint = await metadata.probe_backend_hint("http://test")
    assert hint == ("vllm", "vLLM")
    ctx = await metadata.collect_run_context(
        model="glm-5.3", backend=hint[0], base_url="http://test"
    )
    assert ctx.engine_name == "vLLM"
    assert ctx.engine_version is None
    assert ctx.max_model_len == 1048576
    assert ctx.server_model_id == "glm-5.3"


# Rapid-MLX 1.1.0 as it answers without a key: every model owned by
# "rapid-mlx", uvicorn's Server header, a /health with no version of its own
# (latest_version is the update check, not the running build), and the
# rapid_mlx_ Prometheus namespace. Trimmed to the fields the probes read.
RAPID_MLX_MODELS = {
    "object": "list",
    "data": [
        {
            "id": "mlx-community/Qwen3.5-4B-MLX-4bit",
            "object": "model",
            "owned_by": "rapid-mlx",
            "max_model_len": 262144,
        },
        {"id": "qwen3.5-4b-4bit", "object": "model", "owned_by": "rapid-mlx"},
    ],
}
RAPID_MLX_HEALTH = {"latest_version": "1.2.3", "status": "healthy", "ready": True}
RAPID_MLX_METRICS = (
    "# HELP rapid_mlx_build_info Build info as constant 1.\n"
    "# TYPE rapid_mlx_build_info gauge\n"
    'rapid_mlx_build_info{version="1.1.0",model="mlx-community/Qwen3.5-4B-MLX-4bit"} 1\n'
    "rapid_mlx_model_loaded 1\n"
)


def _rapid_mlx(*, metrics=RAPID_MLX_METRICS, metrics_status=200, models=RAPID_MLX_MODELS):
    def respond(request: httpx.Request) -> httpx.Response:
        headers = {"server": "uvicorn"}
        path = request.url.path
        if path == "/metrics":
            return httpx.Response(metrics_status, text=metrics, headers=headers)
        body = {"/v1/models": models, "/health": RAPID_MLX_HEALTH}.get(path)
        return httpx.Response(200 if body else 404, json=body or {}, headers=headers)

    return respond


async def test_rapid_mlx_is_identified_by_metrics_and_reports_its_build(monkeypatch):
    _install(monkeypatch, _rapid_mlx())
    assert await metadata.probe_backend_hint("http://test/v1") == ("rapid-mlx", "Rapid-MLX")
    info = await metadata._probe_engine(
        "http://test/v1", None, "unknown", model="mlx-community/Qwen3.5-4B-MLX-4bit"
    )
    assert info["engine_name"] == "Rapid-MLX"
    assert info["engine_version"] == "1.1.0"
    assert info["max_model_len"] == 262144


async def test_rapid_mlx_version_survives_braces_in_the_model_label(monkeypatch):
    metrics = 'rapid_mlx_build_info{model="/models/{local}/qwen",version="1.1.0"} 1\n'
    _install(monkeypatch, _rapid_mlx(metrics=metrics))
    info = await metadata._probe_engine("http://test", None, "unknown")
    assert info["engine_version"] == "1.1.0"


async def test_rapid_mlx_owner_identifies_it_when_metrics_are_hidden(monkeypatch):
    _install(monkeypatch, _rapid_mlx(metrics_status=401))
    assert await metadata.probe_backend_hint("http://test") == ("rapid-mlx", "Rapid-MLX")
    info = await metadata._probe_engine("http://test", None, "unknown", model="qwen3.5-4b-4bit")
    assert info["engine_name"] == "Rapid-MLX"
    assert "engine_version" not in info


async def test_explicit_rapid_mlx_label_is_trusted(monkeypatch):
    anonymous = {"data": [{"id": "qwen3.5-4b-4bit", "object": "model"}]}
    _install(monkeypatch, _rapid_mlx(metrics_status=401, models=anonymous))
    assert await metadata.probe_backend_hint("http://test") is None
    info = await metadata._probe_engine("http://test", None, "rapid-mlx")
    assert info["engine_name"] == "Rapid-MLX"
    service = BenchmarkService(repo=None, reporter=None)
    assert isinstance(service._adapter_for("rapid-mlx"), OpenAICompatibleAdapter)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"version": None}, {}),
        ({"version": ""}, {}),
        ({"version": "   "}, {}),
        ({"version": 123}, {}),
        ({"version": True}, {}),
        ({"version": ["0.5.1"]}, {}),
        ({"version": "  0.5.1  "}, {"engine_name": "vLLM", "engine_version": "0.5.1"}),
    ],
)
async def test_probe_vllm_version_rejects_malformed_and_strips_valid(monkeypatch, body, expected):
    _install(
        monkeypatch,
        lambda req: (
            httpx.Response(200, json=body) if req.url.path == "/version" else httpx.Response(404)
        ),
    )
    assert await engine_probe._probe_vllm_version("http://test", None) == expected


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        ({"x-litellm-version": "   "}, {"status": "ok"}, {}),
        (
            {"x-litellm-version": "  1.40.0  "},
            {"litellm_version": "1.39.0"},
            {"engine_name": "LiteLLM", "engine_version": "1.40.0"},
        ),
        (
            {"x-litellm-version": ""},
            {"litellm_version": "  1.39.0  "},
            {"engine_name": "LiteLLM", "engine_version": "1.39.0"},
        ),
        ({}, {"litellm_version": None}, {}),
        ({}, {"litellm_version": ""}, {}),
        ({}, {"litellm_version": "   "}, {}),
        ({}, {"litellm_version": 140}, {}),
        ({}, {"litellm_version": True}, {}),
    ],
)
async def test_probe_litellm_strips_and_validates_versions(monkeypatch, headers, body, expected):
    _install(
        monkeypatch,
        lambda req: (
            httpx.Response(200, json=body, headers=headers)
            if req.url.path == "/health"
            else httpx.Response(404)
        ),
    )
    assert await engine_probe._probe_litellm("http://test", None) == expected


@pytest.mark.parametrize(
    ("props", "expected_version"),
    [
        ({"build_info": None, "build_number": 5000}, "b5000"),
        ({"build_info": "   ", "build_number": 5000}, "b5000"),
        ({"build_info": "  b42  ", "build_number": 5000}, "b42"),
        (
            {
                "build_info": None,
                "build_number": True,
                "default_generation_settings": {},
                "total_slots": 2,
            },
            None,
        ),
    ],
)
async def test_probe_props_handles_null_or_blank_build_info(monkeypatch, props, expected_version):
    _install(
        monkeypatch,
        lambda req: (
            httpx.Response(200, json=props) if req.url.path == "/props" else httpx.Response(404)
        ),
    )
    res = await engine_probe._probe_props("http://test")
    assert res["engine_name"] == "llama.cpp"
    assert res.get("engine_version") == expected_version


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            {
                "data": [
                    "bad",
                    {"id": "relay", "owned_by": "custom"},
                    {"id": "m", "owned_by": "ninfer"},
                ]
            },
            ("ninfer", "NInfer"),
        ),
        (
            {"data": [{"id": "relay"}, {"id": "m", "flare": {"max_concurrency": 4}}]},
            ("flare", "Flare"),
        ),
        ({"data": [None, 123, {"id": "relay", "owned_by": "unknown"}]}, None),
    ],
)
def test_backend_from_models_scans_all_dict_entries(body, expected):
    assert engine_probe.backend_from_models(body) == expected


@pytest.mark.parametrize(
    ("first_owner", "model", "entry_owner", "expected_owner"),
    [
        ("tensorfold", "target", "vllm", "tensorfold"),
        (None, "target", "ninfer", "ninfer"),
        ("", "target", "ninfer", "ninfer"),
        ("   ", "target", "ninfer", "ninfer"),
        (123, "target", "ninfer", "ninfer"),
        (None, "target", "", None),
        (None, "missing", "ninfer", None),
    ],
)
async def test_probe_models_owned_by_preserves_first_and_falls_back_to_entry(
    monkeypatch, first_owner, model, entry_owner, expected_owner
):
    from tool_eval_bench.utils.engine_probe import _probe_models

    payload = {
        "data": [
            {"id": "first", "owned_by": first_owner},
            {"id": "target", "owned_by": entry_owner},
        ]
    }
    _install(
        monkeypatch,
        lambda req: (
            httpx.Response(200, json=payload)
            if req.url.path == "/v1/models"
            else httpx.Response(404)
        ),
    )
    probed = await _probe_models("http://test", None, model=model)
    assert probed["owned_by"] == expected_owner


def test_engine_probe_hypothesis_invariants():
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from tool_eval_bench.utils.engine_probe import _extract_vllm_version

    json_scalars = st.none() | st.booleans() | st.integers() | st.text(max_size=30)
    json_values = st.recursive(
        json_scalars,
        lambda children: (
            st.lists(children, max_size=4)
            | st.dictionaries(st.text(max_size=12), children, max_size=4)
        ),
        max_leaves=10,
    )

    @settings(max_examples=80, deadline=None)
    @given(body=json_values)
    def check_backend_from_models(body):
        res = engine_probe.backend_from_models(body)
        if res is not None:
            assert isinstance(res, tuple) and len(res) == 2
            assert all(isinstance(part, str) and part for part in res)

    @settings(max_examples=80, deadline=None)
    @given(body=st.dictionaries(st.text(max_size=12), json_values, max_size=5))
    def check_vllm_version(body):
        res = _extract_vllm_version(body)
        if "engine_version" in res:
            ver = res["engine_version"]
            assert isinstance(ver, str) and ver == ver.strip() and bool(ver)

    check_backend_from_models()
    check_vllm_version()


@pytest.mark.parametrize(
    ("version_result", "expected_engine_name"),
    [
        (httpx.ReadTimeout("slow"), None),
        (httpx.RemoteProtocolError("bad response"), None),
        (httpx.ConnectError("refused"), None),
        (httpx.Response(404), "vLLM"),
    ],
    ids=["single-timeout-degraded", "http-protocol-error", "connect-error", "http-404-response"],
)
async def test_vllm_label_requires_response_not_just_non_open_circuit(
    monkeypatch, version_result, expected_engine_name
):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/version":
            if isinstance(version_result, Exception):
                raise version_result
            return version_result
        return httpx.Response(404)

    _install(monkeypatch, respond)
    info = await metadata._probe_engine("http://test", None, "vllm")
    assert info.get("engine_name") == expected_engine_name


async def test_vllm_label_omitted_when_models_connect_error_short_circuits_version(monkeypatch):
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _install(monkeypatch, respond)
    info = await metadata._probe_engine("http://test", None, "vllm")
    assert "engine_name" not in info


@pytest.mark.parametrize(
    ("first_body", "expected_paths", "expected_max_len"),
    [
        ({"max_model_len": 4096}, ["/first"], 4096),
        ({}, ["/first", "/second"], 8192),
    ],
    ids=["stops-after-step-populates-key", "continues-when-key-absent"],
)
async def test_run_declarative_probe_evaluates_stop_key_post_step(
    first_body, expected_paths, expected_max_len
):
    from tool_eval_bench.utils.engine_probe import (
        ProbeSession,
        _DeclarativeEngineProbe,
        _JsonProbeStep,
        _run_declarative_probe,
    )

    seen_paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/first":
            return httpx.Response(200, json=first_body)
        return httpx.Response(200, json={"max_model_len": 8192})

    spec = _DeclarativeEngineProbe(
        display_name="TestEngine",
        steps=(
            _JsonProbeStep(
                "/first",
                "first",
                lambda b: {"max_model_len": b["max_model_len"]} if "max_model_len" in b else {},
                stop_if_key_present="max_model_len",
            ),
            _JsonProbeStep("/second", "second", lambda b: {"max_model_len": b["max_model_len"]}),
        ),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await _run_declarative_probe(
            spec, "http://test", None, session=ProbeSession(client)
        )

    assert seen_paths == expected_paths
    assert result == {"engine_name": "TestEngine", "max_model_len": expected_max_len}


async def test_identify_unlabelled_returns_none_on_miss_before_props_fallback(monkeypatch):
    from tool_eval_bench.utils.engine_probe import ProbeSession, _identify_unlabelled

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(404))
    ) as client:
        assert await _identify_unlabelled("http://test", None, session=ProbeSession(client)) == (
            None,
            None,
        )

    # _probe_engine still falls back to llama.cpp /props shape detection on (None, None).
    _install(
        monkeypatch,
        lambda req: (
            httpx.Response(200, json=LLAMA_PROPS)
            if req.url.path == "/props"
            else httpx.Response(404)
        ),
    )
    info = await metadata._probe_engine("http://test", None, "unknown")
    assert info["engine_name"] == "llama.cpp"
    assert info["engine_version"] == "b11418-9871df591"
