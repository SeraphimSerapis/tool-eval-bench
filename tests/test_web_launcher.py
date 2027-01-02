"""Tests for the web UI schema, endpoint probe, launcher, stop, and resume endpoints."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import shutil
import socket
import subprocess
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

import tool_eval_bench.web as web
from tests.web_support import AUTH_HEADERS, TEST_TOKEN, web_client
from tool_eval_bench.application.reviewer import resolve_reviewer, reviewer_config
from tool_eval_bench.application.run_config import RunSettings, build_run_config
from tool_eval_bench.application.run_context import BackendDetection
from tool_eval_bench.application.run_queries import get_run
from tool_eval_bench.cli.server import DISCOVERY_PORTS
from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.web import create_app
from tool_eval_bench.web.launcher import (
    RunConflict,
    _integer,
    _number,
    _open_service_async,
    _resolve_launcher_scenarios,
    launch_web_run,
    resume_web_run,
    stop_web_run,
)
from tool_eval_bench.web.live import LiveRunHub, SessionPhase, _tail_stored_run
from tool_eval_bench.web.probe import probe_endpoint_models

_BASE_URL = "http://localhost:8000"
_LAUNCH = {
    "base_url": _BASE_URL,
    "model": "Qwen/Qwen3-8B",
    "backend": "vllm",
    "preset": "custom",
    "scenarios": ["TC-01", "TC-02"],
}
_PAIRED = {
    **_LAUNCH,
    "api_key": "main-key",
    "reviewer_base_url": "http://critic.test:8001",
    "reviewer_model": "critic",
    "reviewer_scope": "final",
    "reviewer_max_rounds": 2,
    "reviewer_temperature": 0.1,
}
_STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"


def _answer() -> ChatCompletionResult:
    return ChatCompletionResult(
        content="The weather in Berlin is 18C.",
        tool_calls=[],
        ttft_ms=15.0,
        prompt_tokens=100,
        completion_tokens=20,
    )


class _FakeAdapter:
    def __init__(self, release: asyncio.Event | None = None) -> None:
        self.release, self.calls = release, 0

    async def chat_completion(self, **_: Any) -> ChatCompletionResult:
        self.calls += 1
        if self.release is not None:
            await self.release.wait()
        return _answer()

    async def aclose(self) -> None:
        pass


class _StallAfterFirst(_FakeAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.stalled = asyncio.Event()

    async def chat_completion(self, **_: Any) -> ChatCompletionResult:
        self.calls += 1
        if self.calls > 1:
            self.stalled.set()
            await asyncio.Event().wait()
        return _answer()


class _ApprovingReviewer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        self.requests.append(kwargs)
        return ChatCompletionResult(content='{"verdict": "approve", "feedback": ""}')

    async def aclose(self) -> None:
        pass


def _use_adapter(monkeypatch: pytest.MonkeyPatch, adapter: Any) -> None:
    monkeypatch.setattr(
        "tool_eval_bench.application.service.BenchmarkService._adapter_for",
        lambda self, *a, **k: adapter,
    )


def _use_reviewer(monkeypatch: pytest.MonkeyPatch) -> _ApprovingReviewer:
    rev = _ApprovingReviewer()
    monkeypatch.setattr("tool_eval_bench.application.service.build_adapter", lambda *a, **k: rev)
    return rev


def _app(env: dict[str, str], **kw: Any) -> Any:
    return create_app(output_dir=env["output_dir"], token=TEST_TOKEN, **kw)


async def _await_session(app: Any, run_id: str) -> Any:
    sess = app.state.live_hub.get(run_id)
    assert sess is not None and sess.task is not None
    await sess.task
    return sess


@pytest.fixture()
def launcher_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    db_path = str(tmp_path / "benchmarks.sqlite")
    out_dir = str(tmp_path / "runs")
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    class _TempRepository(RunRepository):
        def __init__(self, db_path: str | None = None) -> None:
            super().__init__(db_path=db_path or temp_db)

    temp_db = db_path
    monkeypatch.setattr("tool_eval_bench.application.service.RunRepository", _TempRepository)
    monkeypatch.delenv("TOOL_EVAL_BASE_URL", raising=False)
    monkeypatch.delenv("TOOL_EVAL_API_KEY", raising=False)
    return {"db_path": db_path, "output_dir": out_dir}


def _store_run(db_path: str, run_id: str, *, status: str, **overrides: Any) -> None:
    scenarios = [s for s in ALL_SCENARIOS if s.id in {"TC-01", "TC-02"}]
    values: dict[str, Any] = {
        "model": "Qwen/Qwen3-8B",
        "backend": "vllm",
        "base_url": _BASE_URL,
        "temperature": 0.0,
        "timeout_seconds": 120.0,
        "max_turns": 8,
        "seed": None,
        "reference_date": None,
        "concurrency": 1,
        "error_rate": 0.0,
        "alpha": 0.7,
        "extra_params": None,
        "context_pressure_config": None,
        "weight_by_difficulty": False,
    }
    values.update(overrides)
    config = build_run_config(RunSettings(**values), scenarios=scenarios, metadata={})
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": run_id,
                "status": status,
                "run_type": "tool_eval",
                "model": values["model"],
                "config": config,
                "metadata": {},
                "scores": {"scenario_results": []},
            }
        )


@pytest.mark.asyncio
async def test_web_model_fallback_preserves_query_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.web.probe import probe_endpoint_models as probe_models

    requested: list[httpx.URL] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(request.url)
        return httpx.Response(
            404 if request.url.path == "/proxy/v1/models" else 200,
            request=request,
            json={"data": []},
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "tool_eval_bench.utils.model_discovery.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(respond)),
    )
    res = await probe_models(
        base_url="https://proxy.example/proxy/v1?tenant=research", wire_format="openai"
    )
    assert res["reachable"] is True and [(u.path, u.query) for u in requested[:2]] == [
        ("/proxy/v1/models", b"tenant=research"),
        ("/proxy/models", b"tenant=research"),
    ]


@pytest.mark.asyncio
async def test_web_probe_reuses_models_response_and_server_header_for_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.utils import metadata
    from tool_eval_bench.web.probe import probe_endpoint_models as probe_models

    requested: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen3-8b"}]},
                headers={"Server": "Splash"},
                request=request,
            )
        return httpx.Response(404, request=request)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "tool_eval_bench.utils.model_discovery.httpx.AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setattr(
        metadata.httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=httpx.MockTransport(respond)),
    )

    res = await probe_models(base_url="http://localhost:8000", wire_format="openai")
    assert res["reachable"] is True
    assert res["backend"] == "splash"
    assert res["server_name"] == "Splash"
    assert res["models"] == [{"id": "qwen3-8b", "display_name": "qwen3-8b"}]
    assert requested.count("/v1/models") == 1


@pytest.mark.asyncio
async def test_schema_probe_and_discovery_contracts(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = _app(launcher_env)

    async def _fake_fetch(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {
            "data": [
                {"id": "qwen3-8b", "root": "Qwen/Qwen3-8B-FP8"},
                {"id": "qwen3-8b:fast", "root": "Qwen/Qwen3-8B-FP8"},
                {"id": "llama3-70b"},
            ]
        }

    monkeypatch.setattr("tool_eval_bench.web.probe.fetch_models_json", _fake_fetch)
    async with web_client(app) as client:
        sd = (await client.get("/api/schema")).json()
        assert any(p["id"] == "short" and p["count"] == 15 for p in sd["presets"])
        assert any(p["id"] == "standard" and p["count"] == 69 for p in sd["presets"])
        assert (
            any(p["id"] == "hardmode" and p["count"] == 117 for p in sd["presets"])
            and len(sd["categories"]) == 16
        )

        pr = await client.post("/api/probe", json={"base_url": _BASE_URL})
        assert (
            pr.status_code == 200
            and pr.json()["reachable"] is True
            and pr.json()["resolved_base_url"] == _BASE_URL
        )
        assert pr.json()["models"] == [
            {"id": "qwen3-8b", "display_name": "qwen3-8b"},
            {"id": "qwen3-8b:fast", "display_name": "qwen3-8b:fast"},
            {"id": "llama3-70b", "display_name": "llama3-70b"},
        ]
        assert (await client.get("/api/probe")).status_code == 405

    secret_url = "http://gpu-7.internal.example:8000/v1?key=sk-leak"

    async def _fail_fetch(*_a: Any, **_k: Any) -> Any:
        raise httpx.ConnectError(f"Connection refused for url '{secret_url}/models'")

    monkeypatch.setattr("tool_eval_bench.web.probe.fetch_models_json", _fail_fetch)
    async with web_client(create_app(token=TEST_TOKEN, redact_url=True)) as client:
        resp = await client.post("/api/probe", json={"base_url": secret_url})
    body = resp.json()
    assert (
        body["reachable"] is False
        and "gpu-7.internal.example" not in resp.text
        and "sk-leak" not in resp.text
        and "resolved_base_url" not in body
    )

    probed_urls: list[str] = []

    async def fake_fetch(url: str, api_key: str | None = None, **_: Any) -> Any:
        probed_urls.append(url)
        return {"data": ["skip-me", {"id": ""}, {"id": "discovered-model"}]}

    monkeypatch.setattr("tool_eval_bench.web.probe.fetch_models_json", fake_fetch)
    monkeypatch.setenv("TOOL_EVAL_BASE_URL", "http://127.0.0.1:8123")
    env_res = await probe_endpoint_models(base_url=None)
    assert env_res["reachable"] is True and env_res["resolved_base_url"] == "http://127.0.0.1:8123"
    assert env_res["models"] == [{"id": "discovered-model", "display_name": "discovered-model"}]

    monkeypatch.delenv("TOOL_EVAL_BASE_URL", raising=False)

    async def fake_disc() -> tuple[str, str, str]:
        return ("http://127.0.0.1:8000", "vllm", "vLLM")

    monkeypatch.setattr("tool_eval_bench.web.probe._discover_async", fake_disc)
    assert (await probe_endpoint_models(base_url=None))[
        "resolved_base_url"
    ] == "http://127.0.0.1:8000"

    async def fake_none() -> None:
        return None

    monkeypatch.setattr("tool_eval_bench.web.probe._discover_async", fake_none)
    async with web_client(app) as client:
        ep = await client.post(
            "/api/probe", content=b"", headers={"Content-Type": "application/json"}
        )
    assert (
        ep.status_code == 200
        and ep.json()["reachable"] is False
        and "No inference server found" in ep.json()["error"]
    )

    # Reviewer probes never leak main env keys or URL tokens, and validate URLs
    monkeypatch.setenv("TOOL_EVAL_API_KEY", "main-env-key")
    seen_keys: list[str | None] = []

    async def rev_fetch(_u: str, api_key: str | None = None, **_: Any) -> Any:
        seen_keys.append(api_key)
        return {"data": [{"id": "critic"}]}

    monkeypatch.setattr("tool_eval_bench.web.probe.fetch_models_json", rev_fetch)
    found = await probe_endpoint_models(base_url="http://critic.test:8001", reviewer=True)
    missing = await probe_endpoint_models(base_url=None, reviewer=True)
    assert [m["id"] for m in found["models"]] == ["critic"] and "main-env-key" not in str(seen_keys)
    assert missing["reachable"] is False and "reviewer" in missing["error"]

    bad_url = "https://critic.example/route/PATHTOKEN88/v1?key=QUERYTOKEN88"

    async def fail_tok(base: str, api_key: str | None = None, **_: Any) -> Any:
        logging.getLogger("httpx").info("HTTP Request: GET %s/models", base)
        raise httpx.ConnectError(f"cannot reach {base}/models")

    monkeypatch.setattr("tool_eval_bench.web.probe.fetch_models_json", fail_tok)
    with caplog.at_level("INFO"):
        tok_res = await probe_endpoint_models(base_url=bad_url, reviewer=True)
    for tok in ("PATHTOKEN88", "QUERYTOKEN88"):
        assert tok not in caplog.text and tok not in str(tok_res)
    assert (
        tok_res["reachable"] is False
        and tok_res["base_url"] == "https://***"
        and not any(logging.getLogger("httpx").filters)
    )

    mal = await probe_endpoint_models(base_url="http://[::1", reviewer=True)
    assert mal == {
        "reachable": False,
        "error": "The reviewer Base URL is not a valid http(s) URL.",
        "models": [],
    }


@pytest.mark.asyncio
async def test_sanitized_env_prefill_dispatches_to_the_raw_env_url(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_env = "http://user:pw-SECRET@gpu.test:8000/v1?key=sk-QUERY"
    monkeypatch.setenv("TOOL_EVAL_BASE_URL", raw_env)
    probed: list[str] = []

    async def fetch(url: str, api_key: str | None = None, **_: Any) -> Any:
        probed.append(url)
        return {"data": [{"id": "m"}]}

    async def detect(*_a: Any, **_k: Any) -> Any:
        return BackendDetection(backend="vllm", server_name=None)

    monkeypatch.setattr("tool_eval_bench.web.probe.fetch_models_json", fetch)
    monkeypatch.setattr("tool_eval_bench.web.probe.identify_backend", detect)
    adapter_urls: list[str] = []

    def adapter_for(_self: Any, _backend: str, base_url: str = "", *_a: Any, **_k: Any) -> Any:
        adapter_urls.append(base_url)
        return _FakeAdapter()

    monkeypatch.setattr(
        "tool_eval_bench.application.service.BenchmarkService._adapter_for", adapter_for
    )
    app = _app(launcher_env)
    async with web_client(app) as client:
        prefill = (await client.get("/api/schema")).json()["defaults"]["base_url"]
        assert prefill == "http://gpu.test:8000/v1"
        probe = await client.post("/api/probe", json={"base_url": prefill})
        other = await client.post("/api/probe", json={"base_url": "http://gpu.test:8000/v2"})
        launch = await client.post("/api/runs", json={**_LAUNCH, "base_url": prefill})
        assert launch.status_code == 202
        await _await_session(app, launch.json()["run_id"])
    assert probed == [raw_env, "http://gpu.test:8000/v2"] and adapter_urls == [raw_env]
    assert probe.json()["base_url"] == prefill and "SECRET" not in probe.text
    assert other.json()["base_url"] == "http://gpu.test:8000/v2"


def test_launcher_static_js_wiring_guards() -> None:
    ljs = (_STATIC_DIR / "launcher.js").read_text(encoding="utf-8")
    lb_js = (_STATIC_DIR / "leaderboard.js").read_text(encoding="utf-8")
    rr_js = (_STATIC_DIR / "runs_rail.js").read_text(encoding="utf-8")

    assert "launch-model-select" in ljs and "probed-models-datalist" not in ljs
    assert 'numField("Seed", "launch-seed"' in ljs and "function readSeedField(" in ljs
    submit = ljs.split("async function submitLaunch(", maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
    assert "seed: seed.value" in submit and "runId" not in submit

    assert (
        "onchange: forgetReviewerKeyOnNewOrigin" in ljs
        and "oninput: bindReviewerKeyToOrigin" in ljs
    )
    eff = ljs.split("function effectiveReviewerOrigin(", maxsplit=1)[1].split("\n}\n", maxsplit=1)[
        0
    ]
    assert 'byId("launch-base-url")' in eff
    probe = ljs.split("async function probeReviewer(", maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
    assert "ownKey || (sameOrigin ? runKey" in probe
    assert 'wire_format: ownUrl ? undefined : byId("launch-wire-format")' in probe
    assert (
        "!models.some((m) => m.id === current)" in probe
        and "modelInput.value = models[0].id;" in probe
        and "is not listed here, now" in probe
    )
    assert "row.reviewer_model ? h(" in lb_js
    for fn in ("function bindReviewerKeyToOrigin(", "function forgetReviewerKeyOnNewOrigin("):
        assert (
            "effectiveReviewerOrigin()"
            in ljs.split(fn, maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
        )
    for fn in (
        "async function probeReviewer(",
        "function readReviewerFields(",
        "async function resumeInterruptedRun(",
    ):
        assert (
            "forgetReviewerKeyOnNewOrigin()"
            in ljs.split(fn, maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
        )

    assert all(
        tok in ljs
        for tok in (
            "function readNumericField(",
            "el.validity?.badInput",
            "Number.isFinite(num)",
            "Could not resume the run:",
        )
    )
    assert "gone.has(state.live.runId)" in rr_js and "resetLiveState()" in rr_js


@pytest.mark.asyncio
@pytest.mark.parametrize(("seed", "expected"), [(None, None), ("", None), (0, 0), (1234, 1234)])
async def test_launch_stores_the_requested_seed(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, seed: Any, expected: int | None
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    app = _app(launcher_env)
    payload = dict(_LAUNCH) if seed is None else {**_LAUNCH, "seed": seed}
    async with web_client(app) as client:
        resp = await client.post("/api/runs", json=payload)
        assert resp.status_code == 202
        run_id = resp.json()["run_id"]
        await _await_session(app, run_id)
    stored = await asyncio.to_thread(get_run, run_id, include_traces=False)
    assert stored is not None and stored["config"]["seed"] == expected


@pytest.mark.asyncio
async def test_launch_run_executes_and_persists_results(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    app = _app(launcher_env)
    async with web_client(app) as client:
        assert (await client.post("/api/runs", json={"model": "m"})).status_code == 400
        lr = await client.post("/api/runs", json={**_LAUNCH, "label": "web-smoke"})
        assert lr.status_code == 202
        started = lr.json()
        run_id = started["run_id"]
        assert started["total_scenarios"] == 2
        assert started["display_model"] == started["model"]
        await _await_session(app, run_id)
        rd = (await client.get(f"/api/runs/{run_id}")).json()
        assert (
            rd["status"] == "completed"
            and rd["label"] == "web-smoke"
            and len(rd["scores"]["scenario_results"]) == 2
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("temperature", None, None),
        ("temperature", "warm", "temperature must be a number"),
        ("temperature", -0.5, "temperature must be at least 0"),
        ("timeout_seconds", 0, "timeout_seconds must be greater than 0"),
        ("max_turns", 2.5, "max_turns must be a whole number"),
        ("concurrency", 0, "concurrency must be at least 1"),
        ("concurrency", 33, "concurrency must be at most 32"),
        ("concurrency", 32, None),
        ("seed", [1], "seed must be a number"),
        ("seed", 2.5, "seed must be a whole number"),
        ("temperature", "nan", "temperature must be finite"),
    ],
)
async def test_launch_rejects_malformed_numbers_with_400(
    launcher_env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
    message: str | None,
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    app = _app(launcher_env)
    async with web_client(app) as client:
        resp = await client.post("/api/runs", json={**_LAUNCH, field: value})
        if message is None:
            assert resp.status_code == 202
            await _await_session(app, resp.json()["run_id"])
        else:
            assert resp.status_code == 400 and message in resp.json()["error"]


def test_numeric_defaults_have_the_declared_types() -> None:
    assert type(_number({}, "temperature", 0)) is float
    assert type(_integer({}, "max_turns", 8, minimum=1)) is int
    assert _integer({"max_turns": ""}, "max_turns", 8) == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    [
        "system_prompt",
        "label",
        "api_key",
        "model",
        "backend",
        "wire_format",
        "base_url",
        "preset",
    ],
)
@pytest.mark.parametrize("bad_value", [123, ["foo"]])
async def test_launch_rejects_non_string_optional_text_fields(
    launcher_env: dict[str, str], field: str, bad_value: Any
) -> None:
    async with web_client(_app(launcher_env)) as client:
        resp = await client.post("/api/runs", json={**_LAUNCH, field: bad_value})
    assert resp.status_code == 400 and f"{field} must be a string" in resp.json()["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"hardmode": "false"}, "hardmode must be a boolean"),
        ({"hardmode": 1}, "hardmode must be a boolean"),
        ({"preset": "hardmode", "hardmode": "false"}, "hardmode must be a boolean"),
        ({"weight_by_difficulty": "false"}, "weight_by_difficulty must be a boolean"),
        ({"weight_by_difficulty": 1}, "weight_by_difficulty must be a boolean"),
        ({"categories": "A"}, "categories must be a list of strings"),
        ({"categories": ["A", 1]}, "categories must be a list of strings"),
        ({"scenarios": 123}, "scenarios must be a string or list of strings"),
        ({"scenarios": ["TC-01", 2]}, "scenarios must be a string or list of strings"),
    ],
)
async def test_launch_rejects_malformed_booleans_and_filters_with_400(
    launcher_env: dict[str, str], overrides: dict[str, Any], message: str
) -> None:
    async with web_client(_app(launcher_env)) as client:
        resp = await client.post("/api/runs", json={**_LAUNCH, **overrides})
    assert resp.status_code == 400 and message in resp.json()["error"]


@pytest.mark.asyncio
async def test_launch_accepts_valid_booleans_and_none_filters(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    app = _app(launcher_env)
    async with web_client(app) as client:
        resp = await client.post(
            "/api/runs",
            json={
                **_LAUNCH,
                "hardmode": True,
                "weight_by_difficulty": True,
                "categories": None,
            },
        )
        assert resp.status_code == 202
        run_id = resp.json()["run_id"]
        await _await_session(app, run_id)
    stored = await asyncio.to_thread(get_run, run_id, include_traces=False)
    assert stored is not None and stored["config"]["weight_by_difficulty"] is True
    assert _resolve_launcher_scenarios({"preset": "custom", "categories": [" p "]})[0]
    assert (
        len(
            _resolve_launcher_scenarios({"preset": "short", "hardmode": None, "scenarios": None})[0]
        )
        == 15
    )


@pytest.mark.asyncio
async def test_run_failure_reason_is_redacted(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("upstream refused http://gpu-7.internal.example:8000/v1?key=sk-leak")

    monkeypatch.setattr("tool_eval_bench.application.service.BenchmarkService._adapter_for", _boom)
    app = _app(launcher_env)
    async with web_client(app) as client:
        resp = await client.post("/api/runs", json=_LAUNCH)
        sess = await _await_session(app, resp.json()["run_id"])
    final = sess.history[-1]
    assert final["event"] == "run_interrupted" and "upstream refused" in final["reason"]
    assert "gpu-7.internal.example" not in final["reason"] and "sk-leak" not in final["reason"]


@pytest.mark.asyncio
async def test_stop_keeps_real_checkpoints_and_resume_replays_them(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stalling = _StallAfterFirst()
    _use_adapter(monkeypatch, stalling)
    app = _app(launcher_env)
    async with web_client(app) as client:
        run_id = (await client.post("/api/runs", json=_LAUNCH)).json()["run_id"]
        sess = app.state.live_hub.get(run_id)
        await asyncio.wait_for(stalling.stalled.wait(), timeout=5.0)
        assert any(e["event"] == "scenario_result" for e in sess.history)
        sr = await client.post(f"/api/runs/{run_id}/stop", json={})
        assert sr.status_code == 200 and sr.json()["status"] == "interrupted"
        with RunRepository(db_path=launcher_env["db_path"]) as repo:
            assert repo.get(run_id)["status"] == "interrupted" and [
                cp["scenario_id"] for cp in repo.get_checkpoints(run_id)
            ] == ["TC-01"]

        assert (await client.post(f"/api/runs/{run_id}/stop", json={})).status_code == 409
        assert (await client.post(f"/api/runs/{run_id}/resume", json={})).status_code == 400

        fast = _FakeAdapter()
        _use_adapter(monkeypatch, fast)
        rr = await client.post(f"/api/runs/{run_id}/resume", json={"base_url": _BASE_URL})
        assert (
            rr.status_code == 202
            and rr.json()["preserved_scenarios"] == 1
            and rr.json()["remaining_scenarios"] == 1
        )
        rs = app.state.live_hub.get(run_id)
        preserved = [e for e in rs.history if e.get("preserved")]
        assert [e["scenario_id"] for e in preserved] == ["TC-01"] and "raw_log" not in preserved[0][
            "result"
        ]
        assert (
            await client.post(f"/api/runs/{run_id}/resume", json={"base_url": _BASE_URL})
        ).status_code == 409

        await rs.task
        assert fast.calls == 1
        fr = (await client.get(f"/api/runs/{run_id}")).json()
        assert fr["status"] == "completed" and [
            r["scenario_id"] for r in fr["scores"]["scenario_results"]
        ] == ["TC-01", "TC-02"]
        assert (await client.post(f"/api/runs/{run_id}/stop", json={})).status_code == 409
        assert (
            await client.post(f"/api/runs/{run_id}/resume", json={"base_url": _BASE_URL})
        ).status_code == 409
        with RunRepository(db_path=launcher_env["db_path"]) as repo:
            assert repo.get(run_id)["status"] == "completed"


@pytest.mark.asyncio
async def test_stop_and_resume_process_ownership_and_endpoint_guards(
    launcher_env: dict[str, str],
) -> None:
    _store_run(launcher_env["db_path"], "cli-running", status="running")
    _store_run(launcher_env["db_path"], "cli-stopped", status="interrupted")
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        sr = await client.post("/api/runs/cli-running/stop", json={})
        assert sr.status_code == 409 and "another process" in sr.json()["error"]
        assert (await client.post("/api/runs/nope/stop", json={})).status_code == 404
        rr = await client.post("/api/runs/cli-running/resume", json={"base_url": _BASE_URL})
        assert rr.status_code == 409 and "tool-eval-bench resume cli-running" in rr.json()["error"]
        mv = await client.post(
            "/api/runs/cli-stopped/resume", json={"base_url": "http://other-host:9000"}
        )
        assert (
            mv.status_code == 400
            and "endpoint_id" in mv.json()["error"]
            and app.state.live_hub.get("cli-stopped") is None
        )
    with RunRepository(db_path=launcher_env["db_path"]) as repo:
        assert repo.get("cli-running")["status"] == "running"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        (
            {"context_pressure_config": {"ratio": 0.5, "fill_tokens_target": 4000}},
            "context_pressure",
        ),
        ({"decision_judge": {"set": "core", "checks": ["TC-89"], "model": "j"}}, "decision_judge"),
    ],
)
async def test_resume_refuses_conditions_only_the_cli_can_rebuild(
    launcher_env: dict[str, str], overrides: dict[str, Any], named: str
) -> None:
    _store_run(launcher_env["db_path"], "cli-special", status="interrupted", **overrides)
    async with web_client(create_app(token=TEST_TOKEN)) as client:
        resp = await client.post("/api/runs/cli-special/resume", json={"base_url": _BASE_URL})
    assert (
        resp.status_code == 400 and named in resp.json()["error"] and "CLI" in resp.json()["error"]
    )


@pytest.mark.asyncio
async def test_launch_with_a_reviewer_runs_and_stores_the_pair(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    reviewer = _use_reviewer(monkeypatch)
    app = _app(launcher_env)
    async with web_client(app) as client:
        resp = await client.post("/api/runs", json={**_PAIRED, "reviewer_api_key": "critic-key"})
        assert resp.status_code == 202, resp.text
        body = resp.json()
        sess = await _await_session(app, body["run_id"])
        assert sess.reviewer_model == "critic"
    assert body["reviewer_model"] == "critic"
    stored = await asyncio.to_thread(get_run, body["run_id"], include_traces=False)
    assert stored is not None and stored["status"] == "completed"
    blk = stored["config"]["reviewer"]
    assert (blk["model"], blk["scope"], blk["max_rounds"], blk["temperature"]) == (
        "critic",
        "final",
        2,
        0.1,
    )
    assert len(reviewer.requests) >= 2 and {r["api_key"] for r in reviewer.requests} == {
        "critic-key"
    }
    assert stored["scores"]["scenario_results"][0]["review"]["reviews"] >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviewer_url", "expected_key"),
    [("http://critic.test:8001", None), (f"{_BASE_URL}/v1", "main-key"), (None, "main-key")],
    ids=["other-origin", "same-origin", "same-server"],
)
async def test_the_run_key_reaches_a_web_reviewer_on_the_same_server_only(
    launcher_env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    reviewer_url: str | None,
    expected_key: str | None,
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    reviewer = _use_reviewer(monkeypatch)
    app = _app(launcher_env)
    async with web_client(app) as client:
        resp = await client.post("/api/runs", json={**_PAIRED, "reviewer_base_url": reviewer_url})
        assert resp.status_code == 202, resp.text
        await _await_session(app, resp.json()["run_id"])
    assert {r["api_key"] for r in reviewer.requests} == {expected_key}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"reviewer_modle": "critic"}, "Unknown reviewer field"),
        ({"reviewer_model": None, "reviewer_scope": "tools"}, "reviewer_model is required"),
        ({"reviewer_max_rounds": 0}, "reviewer_max_rounds"),
        ({"reviewer_scope": "everything"}, "scope"),
        ({"reviewer_base_url": "ftp://critic"}, "reviewer_base_url"),
    ],
)
async def test_launch_rejects_bad_reviewer_fields_with_400(
    launcher_env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    message: str,
) -> None:
    _use_adapter(monkeypatch, _FakeAdapter())
    app = _app(launcher_env)
    payload = {k: v for k, v in {**_PAIRED, **extra}.items() if v is not None}
    async with web_client(app) as client:
        resp = await client.post("/api/runs", json=payload)
    assert resp.status_code == 400 and message in resp.text and not app.state.live_hub._sessions


@pytest.mark.asyncio
async def test_resume_a_reviewed_run_and_stored_stream_metadata(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    block = reviewer_config(
        resolve_reviewer(
            ReviewerSettings(model="critic", base_url="http://critic.test:8001"),
            base_url=_BASE_URL,
            api_key=None,
            wire_format=None,
            extra_headers=None,
            session_header=None,
            temperature=0.0,
            timeout_seconds=120.0,
            seed=None,
            extra_params=None,
        )
    )
    _store_run(launcher_env["db_path"], "run-paired", status="interrupted", reviewer=block)
    _use_adapter(monkeypatch, _FakeAdapter())
    reviewer = _use_reviewer(monkeypatch)
    app = _app(launcher_env)
    async with web_client(app) as client:
        refused = await client.post("/api/runs/run-paired/resume", json={"base_url": _BASE_URL})
        resumed = await client.post(
            "/api/runs/run-paired/resume",
            json={
                "base_url": _BASE_URL,
                "reviewer_base_url": "http://critic.test:8001",
                "reviewer_api_key": "critic-key",
            },
        )
        assert resumed.status_code == 202, resumed.text
        await _await_session(app, "run-paired")
    assert (
        refused.status_code == 400
        and "reviewer" in refused.text
        and resumed.json()["reviewer_model"] == "critic"
    )
    assert {r["api_key"] for r in reviewer.requests} == {"critic-key"}
    stored = await asyncio.to_thread(get_run, "run-paired", include_traces=False)
    assert (
        stored is not None
        and stored["status"] == "completed"
        and stored["config"]["reviewer"]["model"] == "critic"
    )

    _store_run(
        launcher_env["db_path"],
        "run-stream",
        status="completed",
        reviewer={"model": "critic", "endpoint_id": "e", "scope": "turns"},
    )
    first = None
    async for frame in _tail_stored_run(
        "run-stream", poll_interval=0.01, heartbeat_seconds=10.0, idle_timeout=1.0, max_polls=1
    ):
        first = frame
        break
    assert first is not None and '"reviewer_model": "critic"' in first


@pytest.mark.asyncio
async def test_stop_web_run_races_and_idempotency(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = LiveRunHub()
    taskless = hub.register("taskless-done", model="m", backend="vllm", total=1)
    taskless.transition(SessionPhase.COMPLETED)
    with pytest.raises(RunConflict, match="is completed, not running"):
        await stop_web_run(hub, "taskless-done")

    raced = hub.register("race-complete", model="m", backend="vllm", total=1)
    started = asyncio.Event()

    async def _finish_on_cancel() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raced.transition(SessionPhase.COMPLETED)

    raced.task = asyncio.create_task(_finish_on_cancel())
    await started.wait()
    with pytest.raises(RunConflict, match="is completed, not running"):
        await stop_web_run(hub, "race-complete")

    clean_race = hub.register("race-done", model="qwen", backend="vllm", total=1)

    async def finish_cleanly() -> None:
        clean_race.transition(SessionPhase.COMPLETED)

    clean_race.task = asyncio.create_task(finish_cleanly())
    await clean_race.task
    with pytest.raises(RunConflict, match="completed"):
        await stop_web_run(hub, "race-done")

    no_hook = hub.register("cancel-no-hook", model="m", backend="vllm", total=1)
    started2 = asyncio.Event()

    async def _swallow_cancel() -> None:
        started2.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return

    no_hook.task = asyncio.create_task(_swallow_cancel())
    await started2.wait()
    assert await stop_web_run(hub, "cancel-no-hook") == {
        "run_id": "cancel-no-hook",
        "status": "interrupted",
    }
    assert no_hook.status == "interrupted"

    _use_adapter(monkeypatch, _StallAfterFirst())
    started_run = await launch_web_run(
        hub, {**_LAUNCH, "model": "qwen"}, output_dir=launcher_env["output_dir"]
    )
    rid = started_run["run_id"]
    assert await stop_web_run(hub, rid) == {"run_id": rid, "status": "interrupted"}
    assert hub.get(rid).status == "interrupted"
    with pytest.raises(RunConflict, match="interrupted"):
        await stop_web_run(hub, rid)

    # Concurrent stop cancels once and is idempotent.
    sess2 = hub.register("stop-twice", model="qwen", backend="vllm", total=1)
    s2, in_c, rel_c, cancels = asyncio.Event(), asyncio.Event(), asyncio.Event(), 0

    async def _cleanup_waiter() -> None:
        nonlocal cancels
        s2.set()
        while True:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancels += 1
                in_c.set()
                try:
                    await rel_c.wait()
                    return
                except asyncio.CancelledError:
                    cancels += 1
                    raise

    sess2.task = asyncio.create_task(_cleanup_waiter())
    await s2.wait()
    st1 = asyncio.create_task(stop_web_run(hub, "stop-twice"))
    await in_c.wait()
    assert sess2.phase is SessionPhase.STOPPING
    st2 = asyncio.create_task(stop_web_run(hub, "stop-twice"))
    await asyncio.sleep(0)
    rel_c.set()
    r1, r2 = await asyncio.gather(st1, st2)
    assert cancels == 1 and r1 == r2 == {"run_id": "stop-twice", "status": "interrupted"}
    with pytest.raises(RunConflict, match="interrupted"):
        await stop_web_run(hub, "stop-twice")


@pytest.mark.asyncio
async def test_resume_web_run_guards_and_prior_session_id_inheritance(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(launcher_env)
    with pytest.raises(ValueError, match="model is required"):
        await launch_web_run(
            LiveRunHub(), {"base_url": _BASE_URL}, output_dir=launcher_env["output_dir"]
        )
    resolved, _, _ = _resolve_launcher_scenarios({"preset": "custom", "scenarios": "TC-01, TC-02"})
    assert [sc.id for sc in resolved] == ["TC-01", "TC-02"]
    with pytest.raises(ValueError, match="No scenarios matched"):
        _resolve_launcher_scenarios({"preset": "custom", "categories": ["ZZ"]})

    _store_run(launcher_env["db_path"], "run-completed", status="completed")
    with RunRepository(db_path=launcher_env["db_path"]) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": "run-perf-interrupted",
                "status": "interrupted",
                "run_type": "perf",
                "model": "Qwen/Qwen3-8B",
                "config": {"model": "Qwen/Qwen3-8B", "backend": "vllm"},
                "metadata": {},
                "scores": {},
            }
        )
    _store_run(launcher_env["db_path"], "run-with-session", status="interrupted")
    with RunRepository(db_path=launcher_env["db_path"]) as repo:
        row = repo.get("run-with-session")
        assert row is not None
        row["metadata"]["session_id"] = "sess-inherited-42"
        repo.upsert_scenario_run(row)

    async with web_client(app) as client:
        assert (
            await client.post("/api/runs/does-not-exist/resume", json={"base_url": _BASE_URL})
        ).status_code == 404
        ni = await client.post("/api/runs/run-completed/resume", json={"base_url": _BASE_URL})
        assert (
            ni.status_code == 409 and "Only interrupted runs can be resumed" in ni.json()["error"]
        )
        nt = await client.post(
            "/api/runs/run-perf-interrupted/resume", json={"base_url": _BASE_URL}
        )
        assert nt.status_code == 400 and "Only tool_eval runs can be resumed" in nt.json()["error"]

    hub = LiveRunHub()
    live = hub.register("already-live", model="m", backend="vllm", total=1)
    live.task = asyncio.create_task(asyncio.Event().wait())
    try:
        with pytest.raises(RunConflict, match="already running"):
            await resume_web_run(hub, "already-live", {"base_url": _BASE_URL})
    finally:
        live.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await live.task

    _use_adapter(monkeypatch, _FakeAdapter())
    async with web_client(app) as client:
        resumed = await client.post(
            "/api/runs/run-with-session/resume", json={"base_url": _BASE_URL}
        )
        assert resumed.status_code == 202, resumed.text
        await _await_session(app, "run-with-session")
    stored = await asyncio.to_thread(get_run, "run-with-session", include_traces=False)
    assert (
        stored is not None
        and stored["status"] == "completed"
        and stored["session_id"] == "sess-inherited-42"
    )


@pytest.mark.asyncio
async def test_open_service_async_cancellation_and_late_completion_guards(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Cancel during __enter__ still closes context cleanly.
    entered, release, closed = threading.Event(), threading.Event(), False

    @contextlib.contextmanager
    def _slow_open(output_dir: str | None = None) -> Any:
        nonlocal closed
        entered.set()
        release.wait(timeout=5.0)
        try:
            yield object()
        finally:
            closed = True

    monkeypatch.setattr("tool_eval_bench.web.launcher.open_benchmark_service", _slow_open)
    t1 = asyncio.create_task(_consume_open())
    await asyncio.to_thread(entered.wait, 5.0)
    t1.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await t1
    assert closed is True

    # 2. Repeated cancellation while __exit__ is running does not abort close().
    exiting, rel_exit, closed2, entered_body = (
        threading.Event(),
        threading.Event(),
        False,
        asyncio.Event(),
    )

    @contextlib.contextmanager
    def _slow_exit(output_dir: str | None = None) -> Any:
        nonlocal closed2
        try:
            yield object()
        finally:
            exiting.set()
            rel_exit.wait(timeout=5.0)
            closed2 = True

    monkeypatch.setattr("tool_eval_bench.web.launcher.open_benchmark_service", _slow_exit)

    async def _hold() -> None:
        async with _open_service_async(None):
            entered_body.set()
            await asyncio.Event().wait()

    t2 = asyncio.create_task(_hold())
    await entered_body.wait()
    t2.cancel()
    await asyncio.to_thread(exiting.wait, 5.0)
    t2.cancel()
    await asyncio.sleep(0)
    t2.cancel()
    rel_exit.set()
    with pytest.raises(asyncio.CancelledError):
        await t2
    assert closed2 is True


async def _consume_open() -> None:
    async with _open_service_async(None):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_location", ["during_exit", "after_db_commit"])
async def test_execute_late_cancellation_marks_hub_complete_when_run_completed(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, cancel_location: str
) -> None:
    exit_started, release_exit, run_committed = (
        threading.Event(),
        threading.Event(),
        asyncio.Event(),
    )
    hub = LiveRunHub()
    payload = {
        "run_id": "",
        "status": "completed",
        "model": "Qwen/Qwen3-8B",
        "config": {"model": "Qwen/Qwen3-8B", "backend": "vllm"},
        "scores": {"final_score": 100, "rating": "★★★★★ Excellent", "scenario_results": []},
    }

    class _FakeService:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            payload["run_id"] = kwargs["resume_run_id"]
            if cancel_location == "after_db_commit":
                with RunRepository(db_path=launcher_env["db_path"]) as repo:
                    repo.upsert_scenario_run(payload)
                run_committed.set()
                await asyncio.Event().wait()
            return payload

    @contextlib.contextmanager
    def _cm(output_dir: str | None = None) -> Any:
        try:
            yield _FakeService()
        finally:
            if cancel_location == "during_exit":
                exit_started.set()
                release_exit.wait(timeout=5.0)

    monkeypatch.setattr("tool_eval_bench.web.launcher.open_benchmark_service", _cm)
    started = await launch_web_run(hub, _LAUNCH, output_dir=launcher_env["output_dir"])
    sess = hub.get(started["run_id"])
    assert sess is not None and sess.task is not None
    if cancel_location == "during_exit":
        await asyncio.to_thread(exit_started.wait, 5.0)
        sess.task.cancel()
        release_exit.set()
    else:
        await run_committed.wait()
        sess.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sess.task
    assert sess.status == "completed" and sess.history[-1]["event"] == "run_complete"


@pytest.mark.asyncio
async def test_delete_runs_hub_eviction_and_resume_mutual_exclusion(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "tool_eval_bench.storage.db._default_db_path", lambda: launcher_env["db_path"]
    )
    _use_adapter(monkeypatch, _FakeAdapter())
    app = _app(launcher_env)
    async with web_client(app) as client:
        rid = (await client.post("/api/runs", json={**_LAUNCH, "scenarios": ["TC-01"]})).json()[
            "run_id"
        ]
        await _await_session(app, rid)
        assert (await client.get(f"/api/runs/{rid}/events")).status_code == 200
        deleted = await client.post("/api/runs/delete", json={"run_ids": [rid]})
        assert deleted.status_code == 200 and deleted.json()["deleted"] == [rid]
        assert (
            app.state.live_hub.get(rid) is None
            and (await client.get(f"/api/runs/{rid}/events")).status_code == 404
        )

    hub_l = LiveRunHub()
    live_sess = hub_l.register("still-running", model="qwen", backend="vllm", total=1)
    live_sess.task = asyncio.create_task(asyncio.Event().wait())
    try:
        hub_l.forget("still-running")
        assert hub_l.get("still-running") is live_sess
    finally:
        live_sess.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await live_sess.task

    # Mutual exclusion between delete and resume
    _store_run(launcher_env["db_path"], "r-race", status="interrupted")
    hub = app.state.live_hub
    res_ent, res_rel = threading.Event(), threading.Event()
    orig_rs = __import__(
        "tool_eval_bench.application.run_queries", fromlist=["resume_state"]
    ).resume_state

    def _gated_rs(run_id: str) -> Any:
        res_ent.set()
        res_rel.wait(timeout=5.0)
        return orig_rs(run_id)

    monkeypatch.setattr("tool_eval_bench.web.launcher.resume_state", _gated_rs)
    async with web_client(app) as client:
        rt = asyncio.create_task(
            client.post("/api/runs/r-race/resume", json={"base_url": _BASE_URL})
        )
        await asyncio.to_thread(res_ent.wait, 5.0)
        assert (
            hub.is_resuming("r-race") is True
            and (await client.post("/api/runs/delete", json={"run_ids": ["r-race"]})).status_code
            == 409
        )
        res_rel.set()
        assert (await rt).status_code == 202
        await _await_session(app, "r-race")

    _store_run(launcher_env["db_path"], "r-del", status="interrupted")
    del_ent, del_rel = threading.Event(), threading.Event()
    orig_del = __import__(
        "tool_eval_bench.application.run_deletion", fromlist=["delete_runs"]
    ).delete_runs

    def _gated_del(run_ids: list[str], **kw: Any) -> Any:
        del_ent.set()
        del_rel.wait(timeout=5.0)
        return orig_del(run_ids, **kw)

    monkeypatch.setattr("tool_eval_bench.web.routes.delete_runs", _gated_del)
    async with web_client(app) as client:
        dt = asyncio.create_task(client.post("/api/runs/delete", json={"run_ids": ["r-del"]}))
        await asyncio.to_thread(del_ent.wait, 5.0)
        assert (
            hub.is_deleting("r-del") is True
            and (
                await client.post("/api/runs/r-del/resume", json={"base_url": _BASE_URL})
            ).status_code
            == 409
        )
        del_rel.set()
        assert (await dt).status_code == 200 and hub.is_deleting("r-del") is False


@pytest.mark.asyncio
async def test_concurrent_resume_requests_allow_only_one_and_preserve_label_and_session(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stalling = _StallAfterFirst()
    _use_adapter(monkeypatch, stalling)
    hub = LiveRunHub()
    started = await launch_web_run(
        hub, {**_LAUNCH, "label": "canary-label"}, output_dir=launcher_env["output_dir"]
    )
    rid = started["run_id"]
    await asyncio.wait_for(stalling.stalled.wait(), timeout=5.0)
    await stop_web_run(hub, rid)
    with RunRepository(db_path=launcher_env["db_path"]) as repo:
        assert repo.get(rid)["metadata"]["label"] == "canary-label"

    release = asyncio.Event()
    _use_adapter(monkeypatch, _FakeAdapter(release=release))
    outcomes = await asyncio.gather(
        resume_web_run(hub, rid, {"base_url": _BASE_URL}, output_dir=launcher_env["output_dir"]),
        resume_web_run(hub, rid, {"base_url": _BASE_URL}, output_dir=launcher_env["output_dir"]),
        return_exceptions=True,
    )
    assert (
        len([o for o in outcomes if isinstance(o, dict)]) == 1
        and len([o for o in outcomes if isinstance(o, RunConflict)]) == 1
    )
    release.set()
    await hub.get(rid).task
    with RunRepository(db_path=launcher_env["db_path"]) as repo:
        done = repo.get(rid)
        assert (
            done is not None
            and done["status"] == "completed"
            and done["metadata"]["label"] == "canary-label"
        )


@pytest.mark.asyncio
async def test_web_launcher_rejects_non_http_urls_unknown_backends_packs_and_presets(
    launcher_env: dict[str, str],
) -> None:
    hub = LiveRunHub()
    pr = await probe_endpoint_models(base_url="file:///etc/passwd")
    assert pr["reachable"] is False and "must use http or https" in pr["error"]
    with pytest.raises(ValueError, match="base_url must use http or https"):
        await launch_web_run(
            hub,
            {"base_url": "ftp://localhost:8000", "model": "qwen", "scenarios": ["TC-01"]},
            output_dir=launcher_env["output_dir"],
        )
    with pytest.raises(ValueError, match="Unsupported backend"):
        await launch_web_run(
            hub,
            {
                "base_url": _BASE_URL,
                "model": "qwen",
                "backend": "not-a-backend",
                "scenarios": ["TC-01"],
            },
            output_dir=launcher_env["output_dir"],
        )

    _store_run(
        launcher_env["db_path"],
        "interrupted-url-test",
        status="interrupted",
        base_url="http://***:8000",
    )
    with pytest.raises(ValueError, match="base_url must use http or https"):
        await resume_web_run(
            hub,
            "interrupted-url-test",
            {"base_url": "file:///tmp/socket"},
            output_dir=launcher_env["output_dir"],
        )

    for preset_arg, exp_len in (
        ({}, 15),
        ({"preset": ""}, 15),
        ({"preset": "standard"}, 69),
        ({"preset": "hardmode"}, 117),
        ({"preset": "hardmode_only"}, 48),
    ):
        scs, packs, held = _resolve_launcher_scenarios(preset_arg)
        assert len(scs) == exp_len and packs is None and held == frozenset()
    assert [
        s.id for s in _resolve_launcher_scenarios({"preset": "custom", "scenarios": ["TC-01"]})[0]
    ] == ["TC-01"]

    bad = [
        ({"scenario_pack": "/etc"}, "Held-out scenario packs are only supported from the CLI"),
        ({"scenario_pack": None}, "Held-out scenario packs are only supported from the CLI"),
        ({"pack_only": True}, "Held-out scenario packs are only supported from the CLI"),
        ({"pack_only": False}, "Held-out scenario packs are only supported from the CLI"),
        ({"preset": "everything"}, "Unsupported preset"),
        ({"preset": "   "}, "Unsupported preset"),
        ({"preset": 123}, "preset must be a string"),
    ]
    async with web_client(
        create_app(token=TEST_TOKEN, output_dir=launcher_env["output_dir"])
    ) as client:
        for extra, msg in bad:
            pl: dict[str, Any] = {
                "base_url": _BASE_URL,
                "model": "qwen",
                "backend": "vllm",
                **extra,
            }
            with pytest.raises(ValueError, match=msg):
                await launch_web_run(hub, pl, output_dir=launcher_env["output_dir"])
            resp = await client.post("/api/runs", headers=AUTH_HEADERS, json=pl)
            assert resp.status_code == 400 and msg in resp.json()["error"]


@pytest.mark.asyncio
async def test_pre_claim_failure_and_non_cancelled_base_exception_mark_session_cleanly(
    launcher_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FatalSignal(BaseException):
        pass

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("pre-claim error")

    def _fatal(*_a: Any, **_k: Any) -> Any:
        raise _FatalSignal("fatal base error")

    hub = LiveRunHub()
    monkeypatch.setattr("tool_eval_bench.application.service.BenchmarkService._adapter_for", _boom)
    s1 = hub.get(
        (await launch_web_run(hub, _LAUNCH, output_dir=launcher_env["output_dir"]))["run_id"]
    )
    assert s1 is not None and s1.task is not None
    await s1.task
    assert s1.status == "interrupted" and s1.history[-1]["persisted"] is False

    monkeypatch.setattr("tool_eval_bench.application.service.BenchmarkService._adapter_for", _fatal)
    s2 = hub.get(
        (await launch_web_run(hub, _LAUNCH, output_dir=launcher_env["output_dir"]))["run_id"]
    )
    assert s2 is not None and s2.task is not None
    with pytest.raises(_FatalSignal):
        await s2.task
    assert (
        s2.status == "interrupted"
        and s2.is_live is False
        and s2.history[-1]["event"] == "run_interrupted"
        and s2.history[-1]["persisted"] is False
    )


def test_live_js_state_machine_guards_via_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    state_url, live_url, launcher_url = (
        (_STATIC_DIR / f).as_uri() for f in ("state.js", "live.js", "launcher.js")
    )
    script = f"""
    function makeEl(tag) {{
      const el = {{
        tagName: tag.toUpperCase(), id: "", className: "", textContent: "", value: "", hidden: false, disabled: false,
        dataset: {{}}, attributes: {{}}, children: [], listeners: {{}}, validity: {{ badInput: false }},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); if (k === "disabled") this.disabled = true; }},
        removeAttribute(k) {{ Reflect.deleteProperty(this.attributes, k); if (k === "disabled") this.disabled = false; }},
        addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }},
        appendChild(c) {{ this.children.push(c); return c; }},
        replaceChildren(...nodes) {{ this.children = nodes.filter(Boolean); }},
        contains(target) {{
          if (target === this) return true;
          return this.children.some((c) => c?.contains?.(target));
        }},
        focus() {{ globalThis.document.activeElement = this; }},
      }};
      return el;
    }}
    const root = makeEl("div"), ws = makeEl("div"), badge = makeEl("span");
    ws.id = "live-workspace"; badge.id = "live-active-badge"; badge.hidden = true;
    root.appendChild(ws); root.appendChild(badge);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    const findByClass = (n, cls, acc = []) => {{
      if (String(n.className || "").split(/\\s+/).includes(cls)) acc.push(n);
      for (const c of n.children || []) findByClass(c, cls, acc);
      return acc;
    }};
    globalThis.Node = Object; globalThis.HTMLElement = Object; globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }}; globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{ createElement: makeEl, createElementNS: (_n, t) => makeEl(t), createTextNode: (t) => ({{ textContent: String(t), children: [] }}), getElementById: (id) => findById(root, id), querySelectorAll: () => [], activeElement: null, scrollingElement: {{ scrollTop: 0 }} }};
    class MockEventSource {{
      static OPEN = 1; static CLOSED = 2; static instances = [];
      constructor(url) {{ this.url = url; this.readyState = 1; this.listeners = {{}}; this.closed = false; MockEventSource.instances.push(this); }}
      addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }}
      emit(t, p) {{ for (const fn of this.listeners[t] || []) fn({{ data: JSON.stringify(p) }}); }}
      triggerError() {{ if (this.onerror) this.onerror(); }}
      triggerOpen() {{ if (this.onopen) this.onopen(); }}
      close() {{ this.closed = true; this.readyState = 2; }}
    }}
    const collectText = (n) => n ? (n.textContent || "") + (n.children || []).map(collectText).join("") : "";
    globalThis.EventSource = MockEventSource;
    const schemaData = {{ backends: ["vllm"], wire_formats: ["auto"], presets: [{{ id: "short", label: "Core 15" }}], categories: [{{ id: "A", label: "Cat A", count: 1 }}], defaults: {{ base_url: "http://localhost:8000", model: "qwen", backend: "vllm" }} }};
    let fetchImpl = async () => ({{ ok: false, status: 500, json: async () => ({{ error: "boom" }}) }});
    globalThis.fetch = (u, o) => fetchImpl(u, o);
    const {{ state }} = await import({json.dumps(state_url)});
    const live = await import({json.dumps(live_url)});
    const launcher = await import({json.dumps(launcher_url)});
    let refreshCount = 0;
    const navApi = {{ switchView() {{}}, openRun() {{}}, resumeRun: launcher.resumeInterruptedRun, refreshRuns() {{ refreshCount++; }} }};
    live.initLive(navApi); launcher.initLauncher(navApi);
    await launcher.openLiveRun("run-fail-schema");
    if (MockEventSource.instances.length !== 0 || state.live.runId !== null) throw new Error("W4.1 failed");
    const deferred = [];
    fetchImpl = async (u, o) => u === "/api/schema" ? ({{ ok: true, status: 200, json: async () => schemaData }}) : new Promise((resolve) => deferred.push({{ url: u, opts: o, resolve }}));
    await launcher.openLiveRun("run-1");
    if (MockEventSource.instances.length !== 1) throw new Error("Expected first EventSource");
    const es1 = MockEventSource.instances[0];
    es1.emit("scenario_start", {{ scenario_id: "TC-01", title: "One", category: "A", total: 2 }});
    es1.emit("scenario_start", {{ scenario_id: "TC-02", title: "Two", category: "A", total: 2 }});
    es1.emit("scenario_turn", {{ scenario_id: "TC-01", turn: 1, content: "t1-1" }});
    es1.emit("scenario_turn", {{ scenario_id: "TC-02", turn: 1, content: "t2-1" }});
    es1.emit("scenario_result", {{ scenario_id: "TC-01", result: {{ scenario_id: "TC-01", status: "pass", points: 2, summary: "initial" }} }});
    if (!state.live.activeScenarios.has("TC-02") || state.live.activeScenarios.has("TC-01")) throw new Error("W4.6 active mismatch");
    if (state.live.activeScenario?.scenario_id !== "TC-02" || state.live.turns.length !== 1) throw new Error("W4.6 drift");
    es1.emit("scenario_result", {{ scenario_id: "TC-01", result: {{ scenario_id: "TC-01", status: "pass", points: 2, summary: "audited" }} }});
    if (state.live.results.length !== 1 || state.live.results[0].summary !== "audited") throw new Error("W2.2a failed");
    const stopBtn = findById(root, "live-stop-btn");
    es1.emit("scenario_turn", {{ scenario_id: "TC-02", turn: 2, content: "t2-2" }});
    if (findById(root, "live-stop-btn") !== stopBtn) throw new Error("live-stop-btn recreated on turn update");
    stopBtn.focus();
    stopBtn.listeners.click[0]();
    if (
      stopBtn.attributes["aria-disabled"] !== "true" ||
      stopBtn.attributes["aria-busy"] !== "true" ||
      stopBtn.disabled
    ) {{
      throw new Error("W4.5 failed: expected aria-disabled/aria-busy without native disabled");
    }}
    // Duplicate click while aria-disabled="true" must not send a second /stop request.
    stopBtn.listeners.click[0]();
    if (deferred.filter((d) => d.url === "/api/runs/run-1/stop").length !== 1) {{
      throw new Error("Duplicate stop click bypassed re-entry guard");
    }}
    if (!findById(root, "launch-model").attributes["aria-label"]) throw new Error("launch-model missing aria-label");
    if (!findById(root, "launch-api-key").attributes["aria-describedby"]) throw new Error("field hint missing aria-describedby");
    await launcher.openLiveRun("run-2");
    const es2 = MockEventSource.instances[1];
    es1.emit("run_complete", {{}});
    if (state.live.runId !== "run-2" || state.live.runStatus !== "running") throw new Error("W4.7 failed");
    deferred.shift().resolve({{ ok: true, status: 200, json: async () => ({{ run_id: "run-1", status: "interrupted" }}) }});
    await Promise.resolve(); await Promise.resolve();
    if (state.live.runStatus !== "running" || state.live.runId !== "run-2") throw new Error("W4.5 failed: clobbered");
    es2.emit("stream_idle", {{ message: "idle" }});
    if (state.live.runStatus !== "disconnected" || !badge.hidden || findById(root, "live-stop-btn")) throw new Error("W4.4 failed");
    await launcher.openLiveRun("run-3");
    MockEventSource.instances[2].emit("run_interrupted", {{ reason: "failed", persisted: false }});
    if (state.live.runStatus !== "interrupted" || findById(root, "live-resume-btn")) throw new Error("W1.5a failed");
    await launcher.openLiveRun("run-4");
    MockEventSource.instances[3].emit("run_interrupted", {{ reason: "interrupted", persisted: true }});
    const r1 = launcher.resumeInterruptedRun("run-4"), r2 = launcher.resumeInterruptedRun("run-4");
    for (let i = 0; i < 8; i++) await Promise.resolve();
    const rc = deferred.filter((d) => d.url.includes("/resume"));
    if (rc.length !== 1) throw new Error("W4.2 failed: " + rc.length);
    rc[0].resolve({{ ok: true, status: 202, json: async () => ({{ run_id: "run-4", model: "qwen", total_scenarios: 1 }}) }});
    await Promise.all([r1, r2]);
    const es5 = MockEventSource.instances[4]; es5.readyState = MockEventSource.CLOSED; es5.triggerError();
    if (state.live.runStatus !== "disconnected") throw new Error("W4.4 CLOSED failed");
    const probeBtn = findById(root, "probe-server-btn");
    const probeFb = findById(root, "probe-feedback");
    const p1 = probeBtn.listeners.click[0]();
    if (probeBtn.disabled || probeBtn.attributes["aria-disabled"] !== "true" || probeBtn.attributes["aria-busy"] !== "true") {{
      throw new Error("W4.3 failed");
    }}
    const probeCountWhileBusy = deferred.filter((d) => d.url === "/api/probe").length;
    await probeBtn.listeners.click[0]();
    if (deferred.filter((d) => d.url === "/api/probe").length !== probeCountWhileBusy) {{
      throw new Error("W4.3 re-entry guard failed: second probe fired while probing");
    }}
    const baseInput = findById(root, "launch-base-url"); baseInput.value = "http://localhost:9000"; baseInput.listeners.input[0]();
    if (probeBtn.attributes["aria-disabled"] !== undefined || probeFb.className.includes("is-busy")) throw new Error("probe button stayed busy on URL edit");
    const p2 = probeBtn.listeners.click[0]();
    const pr = deferred.filter((d) => d.url === "/api/probe");
    pr[1].resolve({{ ok: true, status: 200, json: async () => ({{ reachable: true, server_name: "New", models: [{{ id: "new-m" }}] }}) }}); await p2;
    pr[0].resolve({{ ok: true, status: 200, json: async () => ({{ reachable: true, server_name: "Old", models: [{{ id: "old-m" }}] }}) }}); await p1;
    if (state.serverProbe.models[0]?.id !== "new-m") throw new Error("W4.3 stale probe overwrote");

    // Invalidate server probe without starting a new one: button must not deadlock.
    const p3 = probeBtn.listeners.click[0]();
    if (probeBtn.disabled || probeBtn.attributes["aria-disabled"] !== "true" || probeBtn.attributes["aria-busy"] !== "true" || !probeFb.className.includes("is-busy")) throw new Error("Expected server probe busy");
    baseInput.value = "http://localhost:9100"; baseInput.listeners.input[0]();
    if (probeBtn.attributes["aria-disabled"] !== undefined || probeFb.className.includes("is-busy")) throw new Error("Server probe deadlocked on URL edit");
    deferred.filter((d) => d.url === "/api/probe").at(-1).resolve({{ ok: true, status: 200, json: async () => ({{ reachable: true, server_name: "Stale", models: [{{ id: "stale-m" }}] }}) }});
    await p3;
    if (probeBtn.attributes["aria-disabled"] !== undefined || state.serverProbe.models[0]?.id !== "new-m") throw new Error("Stale invalidated probe broke state");

    // Reviewer probe invalidates on base URL edit when blank, and on reviewer URL edit when set.
    const revBtn = findById(root, "probe-reviewer-btn");
    const revInput = findById(root, "launch-reviewer-base-url");
    const revFb = findById(root, "reviewer-probe-feedback");
    revInput.value = "";
    const rp1 = revBtn.listeners.click[0]();
    if (revBtn.disabled || revBtn.attributes["aria-disabled"] !== "true" || revBtn.attributes["aria-busy"] !== "true" || !revFb.className.includes("is-busy")) throw new Error("Expected reviewer probe busy");
    baseInput.value = "http://localhost:9200"; baseInput.listeners.input[0]();
    if (revBtn.attributes["aria-disabled"] !== undefined || revFb.className.includes("is-busy")) throw new Error("Reviewer probe deadlocked on base URL edit");
    deferred.filter((d) => d.url === "/api/probe").at(-1).resolve({{ ok: true, status: 200, json: async () => ({{ reachable: true, models: [] }}) }});
    await rp1;
    revInput.value = "http://critic.test:8001";
    const rp2 = revBtn.listeners.click[0]();
    baseInput.value = "http://localhost:9300"; baseInput.listeners.input[0]();
    if (revBtn.attributes["aria-disabled"] !== "true" || revBtn.attributes["aria-busy"] !== "true") throw new Error("Expected separate reviewer probe to stay busy on base URL edit");
    revInput.value = "http://critic.test:8002"; revInput.listeners.input[0]();
    if (revBtn.attributes["aria-disabled"] !== undefined || revFb.className.includes("is-busy")) throw new Error("Reviewer probe deadlocked on reviewer URL edit");
    deferred.filter((d) => d.url === "/api/probe").at(-1).resolve({{ ok: true, status: 200, json: async () => ({{ reachable: true, models: [] }}) }});
    await rp2;

    // readModelField returns typed custom ID when select is empty and custom input is visible.
    const modelSelect = findById(root, "launch-model-select");
    const modelCustom = findById(root, "launch-model");
    const launchForm = findById(root, "launch-run-form");
    modelSelect.value = ""; modelCustom.hidden = false; modelCustom.value = "  custom/typed-id  ";
    const sub1 = launchForm.listeners.submit[0]({{ preventDefault() {{}} }});
    const runReq1 = deferred.filter((d) => d.url === "/api/runs").at(-1);
    if (!runReq1 || JSON.parse(runReq1.opts.body).model !== "custom/typed-id") throw new Error("readModelField missed custom ID");
    runReq1.resolve({{ ok: true, status: 202, json: async () => ({{ run_id: "run-custom", model: "custom/typed-id", total_scenarios: 1 }}) }});
    await sub1;
    const beforeHiddenCount = deferred.filter((d) => d.url === "/api/runs").length;
    modelSelect.value = ""; modelCustom.hidden = true; modelCustom.value = "hidden-stale-id";
    await launchForm.listeners.submit[0]({{ preventDefault() {{}} }});
    if (deferred.filter((d) => d.url === "/api/runs").length !== beforeHiddenCount) throw new Error("hidden custom input should not submit");

    // Reconnecting preserves error notes; stopLiveRun closes EventSource and ignores stale /stop after resume of same runId.
    await launcher.openLiveRun("run-same");
    const esA = MockEventSource.instances.at(-1);
    const stopFailP = findById(root, "live-stop-btn").listeners.click[0]();
    deferred.filter((d) => d.url === "/api/runs/run-same/stop").at(-1).resolve({{ ok: false, status: 500, json: async () => ({{ error: "stop failed" }}) }});
    await stopFailP;
    if (!state.live.errorMessage?.includes("stop failed")) throw new Error("Expected stop error note");
    esA.readyState = MockEventSource.OPEN; esA.triggerError();
    const paneText = collectText(findById(root, "live-observer-pane"));
    if (state.live.phase !== "reconnecting" || !state.live.errorMessage?.includes("stop failed") || !paneText.includes("stop failed") || paneText.includes("Connection lost")) {{
      throw new Error("reconnecting clobbered error note");
    }}
    esA.triggerOpen();
    if (state.live.phase === "reconnecting" || !state.live.errorMessage?.includes("stop failed")) throw new Error("onopen cleared error note");

    findById(root, "live-stop-btn").listeners.click[0]();
    const staleStopReq = deferred.filter((d) => d.url === "/api/runs/run-same/stop").at(-1);
    await launcher.openLiveRun("run-same");
    const esB = MockEventSource.instances.at(-1);
    if (!esA.closed || state.live.eventSource !== esB) throw new Error("Expected new EventSource on resume");
    staleStopReq.resolve({{ ok: true, status: 200, json: async () => ({{ run_id: "run-same", status: "interrupted" }}) }});
    for (let i = 0; i < 6; i++) await Promise.resolve();
    esA.emit("run_complete", {{}});
    if (state.live.runStatus !== "running" || state.live.eventSource !== esB || esB.closed) {{
      throw new Error("Stale /stop or SSE clobbered resumed stream of same runId");
    }}
    esB.readyState = MockEventSource.OPEN; esB.triggerError();
    if (state.live.phase !== "reconnecting" || !collectText(findById(root, "live-observer-pane")).includes("Connection lost, reconnecting")) {{
      throw new Error("Expected reconnect banner when errorMessage is null");
    }}
    const stopOkP = findById(root, "live-stop-btn").listeners.click[0]();
    deferred.filter((d) => d.url === "/api/runs/run-same/stop").at(-1).resolve({{ ok: true, status: 200, json: async () => ({{ run_id: "run-same", status: "interrupted" }}) }});
    await stopOkP;
    if (!esB.closed || state.live.eventSource !== null || state.live.phase === "reconnecting" || state.live.runStatus !== "interrupted") {{
      throw new Error("stopLiveRun failed to close EventSource and clear reconnecting phase");
    }}
    esB.readyState = MockEventSource.CLOSED; esB.triggerError();
    if (state.live.runStatus !== "interrupted") throw new Error("Trailing onerror overwrote interrupted status");

    // Finding #3: falsy sid events must never alias active scenarios, turns, or results.
    await launcher.openLiveRun("run-falsy");
    const esF = MockEventSource.instances.at(-1);
    esF.emit("scenario_start", {{ scenario_id: "TC-10", title: "Ten", category: "A", total: 2 }});
    esF.emit("scenario_start", {{ scenario_id: "", title: "Ghost", category: "A", total: 2 }});
    esF.emit("scenario_turn", {{ scenario_id: "", turn: 1, content: "ghost-turn" }});
    esF.emit("scenario_turn", {{ turn: 2, content: "missing-sid-turn" }});
    esF.emit("scenario_result", {{ scenario_id: "", result: {{ status: "fail", points: 0 }} }});
    esF.emit("scenario_result", {{ result: {{ status: "fail", points: 0 }} }});
    if (state.live.activeScenarios.size !== 1 || !state.live.activeScenarios.has("TC-10")) {{
      throw new Error("Falsy scenario_id polluted activeScenarios");
    }}
    if (state.live.activeScenarios.get("TC-10").turns.length !== 0 || state.live.turns.length !== 0) {{
      throw new Error("Falsy scenario_id polluted turns");
    }}
    if (state.live.results.length !== 0) throw new Error("Falsy scenario_id polluted results");

    // Finding #4: AbortController aborts invalidated server/reviewer probes and ignores AbortError.
    const abortP = probeBtn.listeners.click[0]();
    const abortReq = deferred.filter((d) => d.url === "/api/probe").at(-1);
    if (!abortReq.opts?.signal || abortReq.opts.signal.aborted || state.serverProbe.phase !== "probing") {{
      throw new Error("Expected active AbortSignal on server probe");
    }}
    baseInput.value = "http://localhost:9400"; baseInput.listeners.input[0]();
    if (!abortReq.opts.signal.aborted || state.serverProbe.phase !== "idle" || state.serverProbe.abortController !== null || probeBtn.attributes["aria-disabled"] !== undefined) {{
      throw new Error("Server probe invalidation did not abort and reset state");
    }}
    const abortErr = new Error("aborted"); abortErr.name = "AbortError";
    fetchImpl = async () => {{ throw abortErr; }};
    const abortIgnoreP = probeBtn.listeners.click[0]();
    await abortIgnoreP;
    if (probeFb.className.includes("is-error")) throw new Error("AbortError surfaced as probe error");
    fetchImpl = async (u, o) => u === "/api/schema" ? ({{ ok: true, status: 200, json: async () => schemaData }}) : new Promise((resolve) => deferred.push({{ url: u, opts: o, resolve }}));

    // Reviewer probe invalidates and aborts on reviewer key input/change and reviewer URL change.
    const revKeyInput = findById(root, "launch-reviewer-api-key");
    const fire = (el, type) => {{ for (const fn of el.listeners[type] || []) fn(); }};
    revKeyInput.value = "";
    for (const trigger of [
      () => fire(revKeyInput, "input"),
      () => fire(revKeyInput, "change"),
      () => {{ revInput.value = "http://critic.test:8003"; fire(revInput, "change"); }},
    ]) {{
      const rp = revBtn.listeners.click[0]();
      const rReq = deferred.filter((d) => d.url === "/api/probe").at(-1);
      trigger();
      if (!rReq.opts?.signal?.aborted || state.reviewerProbe.phase !== "idle" || revBtn.attributes["aria-disabled"] !== undefined) {{
        throw new Error("Reviewer probe did not abort/reset on field event");
      }}
      rReq.resolve({{ ok: true, status: 200, json: async () => ({{ reachable: true, models: [] }}) }});
      await rp;
    }}

    // Finding #8: reviewer key binding uses state.reviewerKeyBinding (not dataset) and blocks submit/resume on origin change.
    baseInput.value = "http://localhost:8000"; revInput.value = "";
    revKeyInput.value = "sk-critic-1"; revKeyInput.listeners.input[0]();
    if (state.reviewerKeyBinding.boundOrigin !== "http://localhost:8000" || revKeyInput.dataset.origin !== undefined) {{
      throw new Error("Expected reviewer key bound in state rather than dataset");
    }}
    baseInput.value = "http://other.test:9000"; baseInput.listeners.change[0]();
    if (revKeyInput.value !== "" || !state.reviewerKeyBinding.clearedNoticePending || revKeyInput.dataset.cleared !== undefined) {{
      throw new Error("Expected base URL change to clear reviewer key in state");
    }}
    const runsBeforeClear = deferred.filter((d) => d.url === "/api/runs").length;
    modelSelect.value = ""; modelCustom.hidden = false; modelCustom.value = "qwen-custom";
    await launchForm.listeners.submit[0]({{ preventDefault() {{}} }});
    if (deferred.filter((d) => d.url === "/api/runs").length !== runsBeforeClear) {{
      throw new Error("submitLaunch silently sent request after reviewer key cleared");
    }}
    if (findById(root, "launch-error-msg").hidden || state.reviewerKeyBinding.clearedNoticePending) {{
      throw new Error("Expected submitLaunch to show cleared-key error and consume pending flag");
    }}
    revKeyInput.value = "sk-critic-2"; revKeyInput.listeners.input[0]();
    baseInput.value = "http://third.test:9001"; baseInput.listeners.change[0]();
    const resumesBeforeClear = deferred.filter((d) => d.url.includes("/resume")).length;
    await launcher.resumeInterruptedRun("run-resume-guard");
    if (deferred.filter((d) => d.url.includes("/resume")).length !== resumesBeforeClear) {{
      throw new Error("resumeInterruptedRun silently sent request after reviewer key cleared");
    }}
    if (state.resumingRunId !== null || findById(root, "launch-error-msg").hidden) {{
      throw new Error("resumeInterruptedRun failed to reset state or show cleared-key error");
    }}

    // Finding #9: double-launch guard and liveNavSeq stale navigation fencing across awaits.
    const runsBeforeLaunch = deferred.filter((d) => d.url === "/api/runs").length;
    const launchA = launchForm.listeners.submit[0]({{ preventDefault() {{}} }});
    if (!state.launching) throw new Error("Expected state.launching true during submit");
    await launchForm.listeners.submit[0]({{ preventDefault() {{}} }});
    if (deferred.filter((d) => d.url === "/api/runs").length !== runsBeforeLaunch + 1) {{
      throw new Error("Double launch was not prevented");
    }}
    await launcher.openLiveRun("run-nav-winner");
    deferred.filter((d) => d.url === "/api/runs").at(-1).resolve({{ ok: true, status: 202, json: async () => ({{ run_id: "run-nav-stale", model: "m", total_scenarios: 1 }}) }});
    await launchA;
    if (state.live.runId !== "run-nav-winner" || state.launching) {{
      throw new Error("Stale launch completion hijacked live observer or leaked state.launching");
    }}
    const resumeStaleP = launcher.resumeInterruptedRun("run-res-stale");
    for (let i = 0; i < 6; i++) await Promise.resolve();
    const resumeStaleReq = deferred.filter((d) => d.url === "/api/runs/run-res-stale/resume").at(-1);
    await launcher.openLiveRun("run-nav-winner-2");
    resumeStaleReq.resolve({{ ok: true, status: 202, json: async () => ({{ run_id: "run-res-stale", model: "m", total_scenarios: 1 }}) }});
    await resumeStaleP;
    if (state.live.runId !== "run-nav-winner-2" || state.resumingRunId !== null) {{
      throw new Error("Stale resume completion hijacked live observer or leaked resumingRunId");
    }}
    // Stale openLiveRun awaiting schema must not hijack a newer openLiveRun.
    state.launcherSchema = null;
    state.liveViewInit.phase = "idle"; state.liveViewInit.promise = null;
    const schemaDeferred = [];
    fetchImpl = async (u, o) => u === "/api/schema" ? new Promise((resolve) => schemaDeferred.push(resolve)) : new Promise((resolve) => deferred.push({{ url: u, opts: o, resolve }}));
    const openOld = launcher.openLiveRun("run-open-old");
    const openNew = launcher.openLiveRun("run-open-new");
    schemaDeferred[0]({{ ok: true, status: 200, json: async () => schemaData }});
    await Promise.all([openOld, openNew]);
    if (state.live.runId !== "run-open-new" || state.liveViewInit.phase !== "ready") {{
      throw new Error("Stale openLiveRun hijacked live observer or left liveViewInit unready");
    }}

    // Live observer hero focus retention across action transitions (WCAG 2.2 SC 2.4.3).
    fetchImpl = async (u, o) => u === "/api/schema" ? ({{ ok: true, status: 200, json: async () => schemaData }}) : new Promise((resolve) => deferred.push({{ url: u, opts: o, resolve }}));
    await launcher.openLiveRun("run-focus-1");
    const focusStop1 = findById(root, "live-stop-btn");
    const focusHeading1 = findByClass(findById(root, "live-observer-pane"), "hero-name")[0];
    if (focusHeading1?.attributes?.tabindex !== "-1") {{
      throw new Error("Expected h2.hero-name to carry tabindex=-1 for fallback focus");
    }}
    focusStop1.focus();
    const focusStopP1 = focusStop1.listeners.click[0]();
    if (document.activeElement !== focusStop1 || focusStop1.attributes["aria-disabled"] !== "true") {{
      throw new Error("Stop button lost focus or aria-disabled while in flight");
    }}
    deferred.filter((d) => d.url === "/api/runs/run-focus-1/stop").at(-1).resolve({{ ok: true, status: 200, json: async () => ({{ run_id: "run-focus-1", status: "interrupted" }}) }});
    await focusStopP1;
    const focusResume1 = findById(root, "live-resume-btn");
    if (!focusResume1 || document.activeElement !== focusResume1) {{
      throw new Error("Focus did not transfer to #live-resume-btn after stop");
    }}

    // Clicking focused #live-resume-btn keeps aria-disabled, suppresses duplicate clicks, and moves focus to #live-stop-btn.
    const resumeBeforeCount = deferred.filter((d) => d.url === "/api/runs/run-focus-1/resume").length;
    const focusResP1 = focusResume1.listeners.click[0]();
    if (
      document.activeElement !== focusResume1 ||
      focusResume1.attributes["aria-disabled"] !== "true" ||
      focusResume1.attributes["aria-busy"] !== "true" ||
      focusResume1.disabled
    ) {{
      throw new Error("Resume button lost focus or aria-disabled/aria-busy while in flight");
    }}
    focusResume1.listeners.click[0]();
    for (let i = 0; i < 6; i++) await Promise.resolve();
    const resumeReqs = deferred.filter((d) => d.url === "/api/runs/run-focus-1/resume");
    if (resumeReqs.length !== resumeBeforeCount + 1) {{
      throw new Error("Duplicate resume click bypassed re-entry guard");
    }}
    // Also test shell rebuild focus transfer when resumed run returns a different run_id.
    resumeReqs.at(-1).resolve({{ ok: true, status: 202, json: async () => ({{ run_id: "run-focus-1b", model: "qwen", total_scenarios: 1 }}) }});
    await focusResP1;
    const focusStopAfterResume = findById(root, "live-stop-btn");
    if (!focusStopAfterResume || document.activeElement !== focusStopAfterResume) {{
      throw new Error("Focus did not transfer to #live-stop-btn after resume");
    }}

    // run_complete moves focus off #live-stop-btn onto #live-inspect-btn.
    MockEventSource.instances.at(-1).emit("run_complete", {{}});
    const focusInspect = findById(root, "live-inspect-btn");
    if (!focusInspect || document.activeElement !== focusInspect) {{
      throw new Error("Focus did not transfer to #live-inspect-btn on run_complete");
    }}

    // stream_error falls back to h2.hero-name when no hero actions remain.
    await launcher.openLiveRun("run-focus-err");
    findById(root, "live-stop-btn").focus();
    MockEventSource.instances.at(-1).emit("stream_error", {{ error: "stream broke" }});
    const errHeading = findByClass(findById(root, "live-observer-pane"), "hero-name")[0];
    if (!errHeading || document.activeElement !== errHeading) {{
      throw new Error("Focus did not fall back to h2.hero-name on stream_error");
    }}

    // Non-persisted run_interrupted falls back to h2.hero-name.
    await launcher.openLiveRun("run-focus-unpersisted");
    findById(root, "live-stop-btn").focus();
    MockEventSource.instances.at(-1).emit("run_interrupted", {{ reason: "failed", persisted: false }});
    const unpersistedHeading = findByClass(findById(root, "live-observer-pane"), "hero-name")[0];
    if (!unpersistedHeading || document.activeElement !== unpersistedHeading) {{
      throw new Error("Focus did not fall back to h2.hero-name on non-persisted run_interrupted");
    }}

    // Non-stealing: if user moves focus elsewhere before /stop finishes, leave focus where user placed it.
    await launcher.openLiveRun("run-focus-nosteal");
    const noStealStop = findById(root, "live-stop-btn");
    noStealStop.focus();
    const noStealP = noStealStop.listeners.click[0]();
    const otherInput = findById(root, "launch-base-url");
    otherInput.focus();
    deferred.filter((d) => d.url === "/api/runs/run-focus-nosteal/stop").at(-1).resolve({{ ok: true, status: 200, json: async () => ({{ run_id: "run-focus-nosteal", status: "interrupted" }}) }});
    await noStealP;
    if (document.activeElement !== otherInput) {{
      throw new Error("Hero action transition stole focus after user moved focus elsewhere");
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


def test_live_js_raf_batching_incremental_counts_and_launcher_legend_via_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    state_url, live_url, launcher_url = (
        (_STATIC_DIR / f).as_uri() for f in ("state.js", "live.js", "launcher.js")
    )
    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(), id: "", className: "", textContent: "", value: "", hidden: false, disabled: false,
        parentNode: null, dataset: {{}}, attributes: {{}}, children: [], listeners: {{}}, validity: {{ badInput: false }},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        get firstChild() {{ return this.children[0] || null; }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); if (k === "disabled") this.disabled = true; }},
        addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        insertBefore(node, ref) {{
          node.parentNode = this;
          const idx = ref ? this.children.indexOf(ref) : -1;
          if (idx >= 0) this.children.splice(idx, 0, node);
          else this.children.push(node);
          return node;
        }},
        remove() {{
          if (!this.parentNode) return;
          const idx = this.parentNode.children.indexOf(this);
          if (idx >= 0) this.parentNode.children.splice(idx, 1);
          this.parentNode = null;
        }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) this.appendChild(n);
        }},
        focus() {{}},
      }};
    }}
    const root = makeEl("div"), ws = makeEl("div"), badge = makeEl("span");
    ws.id = "live-workspace"; badge.id = "live-active-badge"; badge.hidden = true;
    root.appendChild(ws); root.appendChild(badge);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    const findByClass = (n, cls, acc = []) => {{
      if (String(n.className || "").split(/\\s+/).includes(cls)) acc.push(n);
      for (const c of n.children || []) findByClass(c, cls, acc);
      return acc;
    }};
    let nextRafId = 1;
    const rafQueue = new Map();
    const cancelledRafIds = [];
    globalThis.requestAnimationFrame = (cb) => {{ const id = nextRafId++; rafQueue.set(id, cb); return id; }};
    globalThis.cancelAnimationFrame = (id) => {{ cancelledRafIds.push(id); rafQueue.delete(id); }};
    const flushRaf = () => {{
      const batch = [...rafQueue.values()];
      rafQueue.clear();
      for (const cb of batch) cb();
    }};
    globalThis.Node = Object; globalThis.HTMLElement = Object; globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.document = {{ createElement: makeEl, createElementNS: (_n, t) => makeEl(t), createTextNode: (t) => ({{ textContent: String(t), children: [] }}), getElementById: (id) => findById(root, id), querySelectorAll: () => [], scrollingElement: {{ scrollTop: 0 }} }};
    class MockEventSource {{
      static OPEN = 1; static CLOSED = 2; static instances = [];
      constructor(url) {{ this.url = url; this.readyState = 1; this.listeners = {{}}; this.closed = false; MockEventSource.instances.push(this); }}
      addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }}
      emit(t, p) {{ for (const fn of this.listeners[t] || []) fn({{ data: JSON.stringify(p) }}); }}
      close() {{ this.closed = true; this.readyState = 2; }}
    }}
    globalThis.EventSource = MockEventSource;
    const schemaData = {{ backends: ["vllm"], wire_formats: ["auto"], presets: [{{ id: "short", label: "Core 15" }}], categories: [{{ id: "A", label: "Tool Selection", count: 2 }}, {{ id: "B", label: "Arguments", count: 1 }}, {{ id: "C", label: "", count: 3 }}, {{ id: "D", label: "Extra", count: null }}], defaults: {{ base_url: "http://localhost:8000", model: "qwen", backend: "vllm" }} }};
    globalThis.fetch = async (u) => u === "/api/schema" ? ({{ ok: true, status: 200, json: async () => schemaData }}) : ({{ ok: true, status: 200, json: async () => ({{ run_id: "run-raf", status: "interrupted" }}) }});
    const {{ state }} = await import({json.dumps(state_url)});
    const live = await import({json.dumps(live_url)});
    const launcher = await import({json.dumps(launcher_url)});
    const navApi = {{ switchView() {{}}, openRun() {{}}, resumeRun() {{}}, refreshRuns() {{}} }};
    live.initLive(navApi); launcher.initLauncher(navApi);
    await launcher.openLiveRun("run-raf");

    // Shared categoryLegend renders inside #custom-selection-fields.
    const customBox = findById(root, "custom-selection-fields");
    const legends = findByClass(customBox, "cat-legend");
    if (legends.length !== 1 || !legends[0].children.some((s) => s.children.some((c) => String(c.textContent).includes("Tool Selection")))) {{
      throw new Error("Expected shared categoryLegend inside #custom-selection-fields");
    }}

    // WCAG 2.5.3 Label in Name: every category checkbox aria-label starts with its visible chip text.
    const checkChips = findByClass(customBox, "check-chip");
    const expectedLabels = [
      ["A 2", "A 2 scenarios, Tool Selection"],
      ["B 1", "B 1 scenario, Arguments"],
      ["C 3", "C 3 scenarios"],
      ["D", "D, Extra"],
    ];
    if (checkChips.length !== expectedLabels.length) {{
      throw new Error("Expected " + expectedLabels.length + " category chips, got " + checkChips.length);
    }}
    for (let i = 0; i < checkChips.length; i += 1) {{
      const chipEl = checkChips[i];
      const cb = findByClass(chipEl, "launch-cat-cb")[0];
      const span = chipEl.children.find((c) => c.tagName === "SPAN");
      const box = span?.children[0];
      const boxSvg = box?.children[0];
      if (
        !box ||
        box.tagName !== "SPAN" ||
        box.className !== "check-chip-box" ||
        box.attributes?.["aria-hidden"] !== "true" ||
        !boxSvg ||
        boxSvg.tagName !== "SVG" ||
        boxSvg.attributes?.class !== "icon" ||
        boxSvg.attributes?.["aria-hidden"] !== "true" ||
        boxSvg.children[0]?.tagName !== "POLYLINE" ||
        boxSvg.children[0]?.attributes?.points !== "20 6 9 17 4 12"
      ) {{
        throw new Error(`Category chip ${{i}} missing aria-hidden .check-chip-box check SVG`);
      }}
      const visible = span.children.map((c) => c.textContent).filter(Boolean).join(" ");
      const aria = cb?.attributes?.["aria-label"] || "";
      const [expVisible, expAria] = expectedLabels[i];
      if (visible !== expVisible || !aria.startsWith(visible) || aria !== expAria) {{
        throw new Error(`Category chip ${{i}} mismatch: visible="${{visible}}", aria-label="${{aria}}"`);
      }}
    }}

    // Multiple high-frequency events coalesce into 1 rAF callback and keep resultIndex + counts accurate.
    const es = MockEventSource.instances[0];
    es.emit("scenario_start", {{ scenario_id: "TC-01", title: "One", category: "A", total: 2 }});
    es.emit("scenario_turn", {{ scenario_id: "TC-01", turn: 1, content: "t1" }});
    es.emit("scenario_result", {{ scenario_id: "TC-01", result: {{ scenario_id: "TC-01", status: "pass", points: 2, summary: "ok" }} }});
    if (rafQueue.size !== 1) throw new Error("Expected 1 coalesced rAF callback, got " + rafQueue.size);
    if (state.live.resultIndex.get("TC-01") !== 0 || state.live.counts.pass !== 1 || state.live.counts.fail !== 0) {{
      throw new Error("Incremental resultIndex/counts mismatch after pass insert");
    }}
    flushRaf();
    const firstRow = findByClass(root, "table")[0].children[1].children[0];
    // Updating TC-01 from pass -> fail updates counts incrementally and patches the row in place.
    es.emit("scenario_result", {{ scenario_id: "TC-01", result: {{ scenario_id: "TC-01", status: "fail", points: 0, summary: "audited fail" }} }});
    if (state.live.counts.pass !== 0 || state.live.counts.fail !== 1 || state.live.results.length !== 1) {{
      throw new Error("Incremental counts mismatch after pass->fail update");
    }}
    flushRaf();
    if (findByClass(root, "table")[0].children[1].children[0] !== firstRow) {{
      throw new Error("Expected result row DOM node to be patched in place");
    }}

    // Legacy flat compatibility aliases stay removed from state.
    for (const removed of [
      "liveStreamSeq", "liveRunId", "liveRunStatus", "liveModel", "liveReviewer", "liveTotal",
      "liveActiveScenario", "liveActiveScenarios", "liveTurns", "liveResults", "liveManaged",
      "livePersisted", "liveStoppingRunId", "liveReconnecting", "liveNote", "eventSource",
      "probedModels", "probeAttempted", "probeServerSeq", "probeReviewerSeq", "liveViewReady",
      "selectedRunId", "selectedRun", "selectRunSeq", "compareRuns", "compareLeftId",
      "compareRightId", "lastComparison", "compareRequestSeq", "leaderboardData",
      "leaderboardCohorts", "leaderboardCohort", "leaderboardQuery", "leaderboardRequestSeq",
      "selecting", "confirmingDelete", "deletingRuns", "deleteSelection",
    ]) {{
      if (removed in state) throw new Error("Removed legacy alias still present on state: " + removed);
    }}

    // Terminal finish() cancels any pending rAF and renders synchronously.
    es.emit("scenario_start", {{ scenario_id: "TC-04", title: "Four", category: "B", total: 3 }});
    if (rafQueue.size !== 1) throw new Error("Expected pending rAF before finish()");
    const pendingId = [...rafQueue.keys()][0];
    es.emit("run_complete", {{}});
    if (!cancelledRafIds.includes(pendingId) || rafQueue.size !== 0 || state.live.runStatus !== "completed") {{
      throw new Error("finish() did not cancel pending rAF synchronously");
    }}
    if (!findById(root, "live-inspect-btn")) throw new Error("finish() did not render inspect button synchronously");

    // stopLiveRun() also cancels any pending rAF and renders synchronously.
    await launcher.openLiveRun("run-raf-stop");
    const esStop = MockEventSource.instances[1];
    esStop.emit("scenario_start", {{ scenario_id: "TC-05", title: "Five", category: "A", total: 1 }});
    const stopRafId = [...rafQueue.keys()][0];
    await findById(root, "live-stop-btn").listeners.click[0]();
    if (!cancelledRafIds.includes(stopRafId) || rafQueue.size !== 0 || state.live.runStatus !== "interrupted") {{
      throw new Error("stopLiveRun() did not cancel pending rAF synchronously");
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


def test_app_js_switch_view_and_facade_via_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    app_url = (_STATIC_DIR / "app.js").as_uri()
    script = f"""
    function makeEl(tag, id = "") {{
      return {{
        tagName: tag.toUpperCase(), id, className: "", textContent: "", value: "", hidden: false, disabled: false,
        tabIndex: -1, dataset: {{}}, attributes: {{}}, children: [], listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); }},
        addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }},
        appendChild(c) {{ this.children.push(c); return c; }},
        replaceChildren(...nodes) {{ this.children = nodes.filter(Boolean); }},
        focus() {{}},
      }};
    }}
    const views = ["history", "live", "leaderboard", "compare"];
    const sections = Object.fromEntries(views.map((v) => {{
      const el = makeEl("section", `view-${{v}}`);
      el.hidden = v !== "history";
      return [el.id, el];
    }}));
    const tabs = views.map((v) => {{
      const t = makeEl("button");
      t.dataset.view = v;
      t.attributes["aria-selected"] = String(v === "history");
      return t;
    }});
    globalThis.Node = Object; globalThis.HTMLElement = Object; globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({{ runs: [], total: 0 }}) }});
    globalThis.document = {{
      readyState: "loading",
      createElement: makeEl,
      createElementNS: (_n, t) => makeEl(t),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      getElementById: (id) => sections[id] || null,
      querySelectorAll: (sel) => (sel === ".tab" ? tabs : []),
      addEventListener() {{}},
      scrollingElement: {{ scrollTop: 0 }},
    }};
    await import({json.dumps(app_url)});
    const wb = globalThis.window.webWorkbench;
    if (!wb || typeof wb.switchView !== "function") throw new Error("Missing webWorkbench facade");
    if (wb.switchView("unknown-view") !== false) throw new Error("Expected unknown switchView to return false");
    if (wb.state.activeView !== "history" || sections["view-history"].hidden) {{
      throw new Error("Unknown switchView hid active section or changed activeView");
    }}
    if (views.slice(1).some((v) => !sections[`view-${{v}}`].hidden)) {{
      throw new Error("Unknown switchView revealed another section");
    }}
    if (tabs[0].attributes["aria-selected"] !== "true") throw new Error("Unknown switchView mutated tabs");
    let threw = false;
    try {{ wb.state.activeView = "live"; }} catch {{ threw = true; }}
    if (!threw || wb.state.activeView !== "history") throw new Error("webWorkbench.state must be frozen");
    if (wb.switchView("live") !== true || wb.state.activeView !== "live" || sections["view-live"].hidden || !sections["view-history"].hidden) {{
      throw new Error("Valid switchView failed to switch sections");
    }}
    if (!Object.isFrozen(wb) || !Object.isFrozen(wb.state.live)) throw new Error("Facade or state slice not frozen");
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


def test_web_server_binding_fallback_and_display(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[dict[str, Any]] = []

    class _StubUvicorn:
        class Config:
            def __init__(self, app: Any, *, log_level: str) -> None:
                self.app, self.log_level = app, log_level

        class Server:
            def __init__(self, config: Any) -> None:
                self.config = config

            def run(self, sockets: list[socket.socket]) -> None:
                started.append(
                    {"port": sockets[0].getsockname()[1], "token": self.config.app.state.token}
                )

    def link_port(output: str) -> int:
        m = re.search(r"http://localhost:(\d+)/\?token=", output)
        assert m, output
        return int(m.group(1))

    monkeypatch.setattr(web, "_require_web_dependencies", lambda: (object(), _StubUvicorn))
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    try:
        busy = holder.getsockname()[1]
        with monkeypatch.context() as mp:
            mp.setattr(web, "DEFAULT_WEB_PORT", busy)
            c1 = Console(record=True, width=300)
            web.run_web_server(c1, host="127.0.0.1", port=None)
            out1 = c1.export_text()
            assert (
                busy < started[-1]["port"] < busy + 10
                and f"Port {busy} is busy, using {started[-1]['port']}." in out1
            )
            assert (
                link_port(out1) == started[-1]["port"] and f"token={started[-1]['token']}" in out1
            )

        started.clear()
        c_explicit = Console(record=True, width=300)
        with pytest.raises(SystemExit) as exc_info:
            web.run_web_server(c_explicit, host="127.0.0.1", port=busy)
        assert exc_info.value.code == 1 and started == []
        out_explicit = c_explicit.export_text()
        assert f"Could not listen on 127.0.0.1 port {busy}" in out_explicit
        assert "--serve-port 0" in out_explicit
        # The failure path must never print a sign-in link carrying the token.
        assert "token=" not in out_explicit
    finally:
        holder.close()

    with monkeypatch.context() as mp:
        mp.setattr(
            web, "_bind", lambda h, p: (_ for _ in ()).throw(OSError(98, "Address already in use"))
        )
        c_busy = Console(record=True, width=300)
        with pytest.raises(SystemExit):
            web.run_web_server(c_busy, host="127.0.0.1", port=None)
        assert (
            f"any port from {web.DEFAULT_WEB_PORT} to {web.DEFAULT_WEB_PORT + 9}"
            in c_busy.export_text()
            and started == []
        )

    c_zero = Console(record=True, width=300)
    web.run_web_server(c_zero, host="127.0.0.1", port=0)
    assert started[-1]["port"] > 0 and link_port(c_zero.export_text()) == started[-1]["port"]
    assert "is busy" not in c_zero.export_text() and "non-loopback" not in c_zero.export_text()

    real_bind = web.bind_web_socket
    with monkeypatch.context() as mp:
        mp.setattr(web, "bind_web_socket", lambda h, p: real_bind("127.0.0.1", 0))
        c_ext = Console(record=True, width=400)
        web.run_web_server(c_ext, host="192.0.2.10", port=9000)
        ext_out = c_ext.export_text()
        assert (
            "non-loopback address 192.0.2.10" in ext_out
            and "API keys" in ext_out
            and re.search(r"http://192\.0\.2\.10:\d+/\?token=", ext_out)
        )
        c_loc = Console(record=True, width=300)
        web.run_web_server(c_loc, host="LOCALHOST", port=0)
        assert "non-loopback" not in c_loc.export_text()

    for host, shown in (
        ("127.0.0.1", "localhost"),
        ("::1", "[::1]"),
        ("[::1]", "[::1]"),
        ("192.0.2.10", "192.0.2.10"),
    ):
        assert web._display_host(host) == shown
    assert not (
        set(range(web.DEFAULT_WEB_PORT, web.DEFAULT_WEB_PORT + 10))
        & {p for p, _, _ in DISCOVERY_PORTS}
    )
