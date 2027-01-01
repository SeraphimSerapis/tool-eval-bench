"""Characterisation tests for the routes ``cli.dispatch.main`` takes."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

import tool_eval_bench.cli.dispatch  # noqa: F401
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus
from tool_eval_bench.runner.throughput import ThroughputSample

BASE_URL = "http://gpu.test:8000/v1"
CONNECTION = ["--model", "m", "--backend", "vllm", "--base-url", BASE_URL]
_PROJECT_MODULE_CACHE: tuple[int, tuple[Any, ...]] = (-1, ())


def _loaded_project_modules():
    global _PROJECT_MODULE_CACHE
    n = len(sys.modules)
    if n != _PROJECT_MODULE_CACHE[0]:
        _PROJECT_MODULE_CACHE = (
            n,
            tuple(
                m
                for name, m in tuple(sys.modules.items())
                if m is not None and name.startswith("tool_eval_bench")
            ),
        )
    return _PROJECT_MODULE_CACHE[1]


def _patch_everywhere(monkeypatch, module_name, attr, replacement):
    original = getattr(importlib.import_module(module_name), attr)
    for mod in _loaded_project_modules():
        for key in [k for k, v in mod.__dict__.items() if v is original]:
            monkeypatch.setattr(mod, key, replacement)


def _normalise(kwargs):
    out = {}
    for k, v in kwargs.items():
        if k in {"scenarios", "resume_scenarios"} and v is not None:
            out[k] = [s.id for s in v]
        elif k == "resume_prior_results" and v is not None:
            out[k] = [r["scenario_id"] for r in v]
        elif k == "context_pressure_messages" and v is not None:
            out[k] = f"<{len(v)} messages>"
        elif k == "throughput_samples":
            out[k] = f"<{len(v)} samples>"
        elif isinstance(v, RunContext):
            out[k] = f"<RunContext {v.label}>"
        elif k == "decision_judge_api_key":
            out[k] = "<set>" if v else v
        elif callable(v):
            out[k] = getattr(v, "__qualname__", type(v).__name__)
        else:
            out[k] = v
    return out


def _leaf_value(v):
    if isinstance(v, RunContext):
        return f"<RunContext {v.label}>"
    if isinstance(v, argparse.Namespace):
        return "<args>"
    if isinstance(v, Console):
        return "<console>"
    if isinstance(v, dict) and "X-Session-Id" in v:
        return {**v, "X-Session-Id": "<session>"}
    return v


def _leaf_call(call):
    return {
        k: tuple(_leaf_value(a) for a in v) if k == "args" else _leaf_value(v)
        for k, v in call.items()
        if k == "args" or not callable(v)
    }


class _FakeRepository:
    stored: dict[str, Any] | None = None
    checkpoints: list[dict[str, Any]] = []

    def __init__(self, *_a, **_kw):
        pass

    def get(self, _run_id):
        return self.stored

    def get_checkpoints(self, _run_id):
        return list(self.checkpoints)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass


class _FakeDisplay:
    instances: list[_FakeDisplay] = []

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs, self.results, self.finished = args, kwargs, {}, False
        _FakeDisplay.instances.append(self)

    def start(self):
        pass

    def stop(self):
        pass

    async def on_scenario_start(self, scenario, idx, total):
        pass

    async def on_scenario_result(self, scenario, result, idx, total):
        self.results[scenario.id] = result

    async def on_scenario_audit(self, *args):
        pass

    def on_rate_limit(self, status):
        pass

    def set_finished(self, *args, **kwargs):
        self.finished = True


@dataclass
class Outcome:
    code: int | str | None
    out: str
    err: str

    @property
    def flat_out(self):
        return " ".join(self.out.split())

    @property
    def flat_err(self):
        return " ".join(self.err.split())


@dataclass
class Cli:
    monkeypatch: pytest.MonkeyPatch
    capsys: pytest.CaptureFixture[str]
    tmp_path: Path
    runs: list[dict[str, Any]] = field(default_factory=list)
    contexts: list[dict[str, Any]] = field(default_factory=list)
    leaves: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    safety_warnings: list[str] = field(default_factory=list)
    service_error: Exception | None = None

    def record(self, module_name, attr, returns=None, *, is_async=False):
        calls = self.leaves.setdefault(attr, [])

        def sync_fake(*args, **kwargs):
            calls.append({"args": args, **kwargs})
            return returns() if callable(returns) else returns

        async def async_fake(*args, **kwargs):
            return sync_fake(*args, **kwargs)

        _patch_everywhere(
            self.monkeypatch, module_name, attr, async_fake if is_async else sync_fake
        )
        return calls

    def run(self, *argv):
        self.monkeypatch.setattr(sys, "argv", ["tool-eval-bench", *argv])
        code: int | str | None = 0
        try:
            tool_eval_bench.cli.dispatch.main()
        except SystemExit as exc:
            code = exc.code
        cap = self.capsys.readouterr()
        return Outcome(code, cap.out, cap.err)

    def reset(self):
        self.runs.clear()
        self.contexts.clear()
        for lst in self.leaves.values():
            lst.clear()
        self.safety_warnings.clear()
        self.service_error = None
        _FakeDisplay.instances.clear()
        _FakeRepository.stored = None
        _FakeRepository.checkpoints = []

    @property
    def run_kwargs(self):
        return [_normalise(kw) for kw in self.runs]

    def calls(self, attr):
        return [_leaf_call(c) for c in self.leaves.get(attr, [])]


@pytest.fixture
def cli(monkeypatch, capsys, tmp_path):
    for key in [k for k in os.environ if k.startswith("TOOL_EVAL_")]:
        monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    harness = Cli(monkeypatch, capsys, tmp_path)
    passed = ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok")
    harness.result = {
        "run_id": "run-1",
        "report_path": str(tmp_path / "run.md"),
        "scores": {"final_score": 90, "rating": "Good", "scenario_results": [passed.to_dict()]},
    }

    async def run_benchmark(_self, **kwargs):
        harness.runs.append(kwargs)
        scenarios = kwargs["scenarios"]
        for idx, sc in enumerate(scenarios):
            if kwargs.get("on_scenario_start"):
                await kwargs["on_scenario_start"](sc, idx, len(scenarios))
            if kwargs.get("on_scenario_result"):
                await kwargs["on_scenario_result"](
                    sc, ScenarioResult(sc.id, ScenarioStatus.PASS, 2, "ok"), idx, len(scenarios)
                )
        if harness.service_error is not None:
            raise harness.service_error
        payload = json.loads(json.dumps(harness.result))
        if harness.safety_warnings:
            payload["scores"]["safety_warnings"] = list(harness.safety_warnings)
        return payload

    async def collect_run_context(**kwargs):
        harness.contexts.append(kwargs)
        return RunContext(
            tool_version="t",
            git_sha=None,
            hostname="h",
            platform_info="p",
            python_version="3",
            model=kwargs["model"],
            backend=kwargs["backend"],
            base_url=kwargs["base_url"],
            label=kwargs.get("label") or "ctx",
        )

    _FakeDisplay.instances = []
    _FakeRepository.stored = None
    _FakeRepository.checkpoints = []
    monkeypatch.setattr(BenchmarkService, "run_benchmark", run_benchmark)
    _patch_everywhere(monkeypatch, "tool_eval_bench.cli.helpers", "load_dotenv_file", lambda: None)
    _patch_everywhere(
        monkeypatch, "tool_eval_bench.utils.metadata", "collect_run_context", collect_run_context
    )
    _patch_everywhere(monkeypatch, "tool_eval_bench.cli.display", "BenchmarkDisplay", _FakeDisplay)
    _patch_everywhere(monkeypatch, "tool_eval_bench.storage.db", "RunRepository", _FakeRepository)
    harness.record("tool_eval_bench.cli.probe", "preflight_model_check")
    harness.record("tool_eval_bench.cli.probe", "warmup_server")
    harness.record("tool_eval_bench.application.run_queries", "persist_run")
    harness.record("tool_eval_bench.cli.plugin_runners", "run_selected_plugins", False)
    return harness


FULL_FLAGS = [
    *CONNECTION,
    "--api-key",
    "k-123",
    "--scenarios",
    "TC-01",
    "TC-02",
    "--temperature",
    "0.3",
    "--timeout",
    "45",
    "--max-turns",
    "5",
    "--seed",
    "7",
    "--reference-date",
    "2026-01-02",
    "--parallel",
    "2",
    "--error-rate",
    "0.1",
    "--alpha",
    "0.1",
    "--no-think",
    "--top-p",
    "0.9",
    "--top-k",
    "40",
    "--min-p",
    "0.05",
    "--repeat-penalty",
    "1.1",
    "--backend-kwargs",
    '{"chat_template_kwargs": {"x": 1}, "foo": 2}',
    "--system-prompt",
    "  Be terse.  ",
    "--variant-seed",
    "3",
    "--weight-by-difficulty",
    "--header",
    "X-Team=bench",
    "--session-header",
    "X-Session-Id",
    "--label",
    "golden",
]

FULL_RUN_KWARGS: dict[str, Any] = {
    "model": "m",
    "backend": "vllm",
    "base_url": BASE_URL,
    "api_key": "k-123",
    "scenarios": ["TC-01", "TC-02"],
    "temperature": 0.3,
    "timeout_seconds": 45.0,
    "max_turns": 5,
    "reference_date": "2026-01-02",
    "system_prompt": "  Be terse.",
    "variant_seed": 3,
    "locale": None,
    "seed": 7,
    "concurrency": 2,
    "error_rate": 0.1,
    "alpha": 0.1,
    "extra_params": {
        "chat_template_kwargs": {"enable_thinking": False, "x": 1},
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "foo": 2,
    },
    "context_pressure_messages": None,
    "context_pressure_config": None,
    "run_context": "<RunContext golden>",
    "weight_by_difficulty": True,
    "resume_run_id": None,
    "resume_prior_results": None,
    "resume_scenarios": None,
    "scenario_packs": None,
    "wire_format": "openai",
    "extra_headers": {"X-Team": "bench"},
    "session_header": "X-Session-Id",
    "perf_preset": None,
    "perf_passes": None,
    "perf_incomplete": False,
    "probe_engine": True,
    "reviewer": None,
}
DEFAULT_RUN_KWARGS: dict[str, Any] = {
    "model": "m",
    "backend": "vllm",
    "base_url": BASE_URL,
    "api_key": None,
    "scenarios": ["TC-01"],
    "temperature": 0.0,
    "timeout_seconds": 120.0,
    "max_turns": 8,
    "reference_date": None,
    "system_prompt": None,
    "variant_seed": None,
    "locale": None,
    "seed": None,
    "concurrency": 1,
    "error_rate": 0.0,
    "alpha": 0.7,
    "extra_params": None,
    "context_pressure_messages": None,
    "context_pressure_config": None,
    "run_context": "<RunContext ctx>",
    "weight_by_difficulty": False,
    "resume_run_id": None,
    "resume_prior_results": None,
    "resume_scenarios": None,
    "scenario_packs": None,
    "wire_format": "openai",
    "extra_headers": {},
    "session_header": None,
    "perf_preset": None,
    "perf_passes": None,
    "perf_incomplete": False,
    "probe_engine": True,
    "reviewer": None,
}
LIVE_CALLBACKS = {
    "on_scenario_start": "_FakeDisplay.on_scenario_start",
    "on_scenario_result": "_FakeDisplay.on_scenario_result",
    "rate_limit_observer": "_FakeDisplay.on_rate_limit",
}
PLAIN_CALLBACKS = {"on_scenario_start": "_plain_on_start", "on_scenario_result": "_plain_on_result"}
PARALLEL_PLAIN_CALLBACKS = {"on_scenario_result": "_plain_on_parallel_result"}
JSON_CALLBACKS = {
    "on_scenario_start": "stderr_progress_start",
    "on_scenario_result": "stderr_progress_result",
    "on_scenario_audit": "stderr_progress_audit",
}
MODES = [[], ["--no-live"], ["--json"]]


@pytest.mark.parametrize(
    "mode_flags,cbs",
    [([], LIVE_CALLBACKS), (["--no-live"], PARALLEL_PLAIN_CALLBACKS), (["--json"], JSON_CALLBACKS)],
)
def test_scored_run_kwargs_per_call_site(cli, mode_flags, cbs):
    assert cli.run(*FULL_FLAGS, *mode_flags).code == 0
    assert cli.run_kwargs == [{**FULL_RUN_KWARGS, "throughput_samples": "<0 samples>", **cbs}]


def test_scored_run_preflight_warmup_context_and_defaults(cli):
    cli.run(*FULL_FLAGS, "--no-live")
    extra, headers = (
        FULL_RUN_KWARGS["extra_params"],
        {"X-Team": "bench", "X-Session-Id": "<session>"},
    )
    assert cli.calls("preflight_model_check") == [
        {
            "args": ("<console>", BASE_URL, "m", "k-123"),
            "headless": False,
            "wire_format": "openai",
            "timeout_seconds": 45.0,
            "temperature": 0.3,
            "extra_params": extra,
            "headers": headers,
            "display_url": BASE_URL,
        }
    ]
    assert cli.calls("warmup_server") == [
        {
            "args": ("<console>", BASE_URL, "m", "k-123"),
            "wire_format": "openai",
            "temperature": 0.3,
            "extra_params": extra,
            "headers": headers,
            "display_url": BASE_URL,
        }
    ]
    assert cli.contexts == [
        {
            "model": "m",
            "backend": "vllm",
            "base_url": BASE_URL,
            "api_key": "k-123",
            "temperature": 0.3,
            "max_turns": 5,
            "timeout_seconds": 45.0,
            "seed": 7,
            "scenario_selector": "TC-01, TC-02",
            "trials": 1,
            "parallel": 2,
            "error_rate": 0.1,
            "thinking_enabled": False,
            "extra_params": extra,
            "context_pressure": None,
            "system_prompt": "  Be terse.",
            "label": "golden",
            "probe_engine": True,
        }
    ]

    cli.reset()
    out = cli.run(*CONNECTION, "--scenarios", "TC-01", "--no-live")
    assert out.code == 0 and cli.run_kwargs == [
        {**DEFAULT_RUN_KWARGS, "throughput_samples": "<0 samples>", **PLAIN_CALLBACKS}
    ]
    assert "Score: 90 / 100 — Good" in out.flat_out


@pytest.mark.parametrize("mode_flags", MODES)
def test_perf_samples_and_trials_per_mode(cli, mode_flags):
    cli.record(
        "tool_eval_bench.cli.perf",
        "run_llama_benchy",
        lambda: [ThroughputSample(), ThroughputSample(error="boom")],
    )
    assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--perf", *mode_flags).code == 0
    assert [r.get("throughput_samples") for r in cli.run_kwargs] == ["<2 samples>"]
    assert [r.get("perf_preset") for r in cli.run_kwargs] == ["short"]
    assert [(r["perf_passes"], r["perf_incomplete"]) for r in cli.run_kwargs] == [(None, False)]
    assert cli.calls("run_llama_benchy") == [
        {
            "args": ("<console>", "m", "m", BASE_URL, None),
            "pp": [2048],
            "tg": [128],
            "depths": [0, 4096, 8192],
            "concurrency_levels": [1, 2, 4],
            "runs": 3,
            "latency_mode": "generation",
            "skip_coherence": True,
            "extra_args": None,
            "skip_warmup": False,
            "tokenizer": None,
            "backend": "vllm",
            "enable_prefix_caching": False,
            "title": None,
            "probe_cache": None,
        }
    ]

    cli.reset()
    assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--trials", "2", *mode_flags).code == 0
    cbs = set(LIVE_CALLBACKS) | set(JSON_CALLBACKS)
    expected = (
        [LIVE_CALLBACKS, {}]
        if not mode_flags
        else (
            [PLAIN_CALLBACKS, PLAIN_CALLBACKS]
            if mode_flags == ["--no-live"]
            else [JSON_CALLBACKS, JSON_CALLBACKS]
        )
    )
    assert [{k: v for k, v in r.items() if k in cbs} for r in cli.run_kwargs] == expected


def _judge_kwargs(run):
    return {k: run[k] for k in run if k.startswith("decision_judge")}


@pytest.mark.parametrize(
    "mode_flags,audit",
    [
        ([], "_FakeDisplay.on_scenario_audit"),
        (["--no-live"], "_plain_on_audit"),
        (["--json"], "stderr_progress_audit"),
    ],
)
def test_decision_judge_reaches_every_call_site(cli, mode_flags, audit):
    cli.monkeypatch.setenv("TOOL_EVAL_DECISION_JUDGE_API_KEY", "judge-key")
    out = cli.run(
        *CONNECTION,
        "--scenarios",
        "TC-01",
        "--decision-judge-base-url",
        "http://judge.test/v1",
        "--decision-judge-model",
        "j",
        *mode_flags,
    )
    assert out.code == 0
    (run,) = cli.run_kwargs
    assert _judge_kwargs(run) == {
        "decision_judge_base_url": "http://judge.test/v1",
        "decision_judge_model": "j",
        "decision_judge_api_key": "<set>",
        "decision_judge": None,
    }
    assert run["on_scenario_audit"] == audit


def test_decision_judge_and_reviewer_env_discovery_and_origin_display(cli):
    cli.monkeypatch.setenv("TOOL_EVAL_DECISION_JUDGE_BASE_URL", "http://judge.test/v1")
    cli.monkeypatch.setenv("TOOL_EVAL_DECISION_JUDGE_MODEL", "env-judge")
    det = cli.record("tool_eval_bench.cli.model_probe", "_detect_model")
    assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--decision-judge", "--no-live").code == 0
    assert (
        _judge_kwargs(cli.run_kwargs[0])
        == {
            "decision_judge_base_url": "http://judge.test/v1",
            "decision_judge_model": "env-judge",
            "decision_judge_api_key": None,
            "decision_judge": "recommended",
        }
        and det == []
    )

    cli.reset()
    assert (
        cli.run(
            *CONNECTION,
            "--scenarios",
            "TC-01",
            "--decision-judge-base-url",
            "http://flag-judge.test/v1",
            "--decision-judge-model",
            "flag-judge",
            "--no-live",
        ).code
        == 0
    )
    assert (
        cli.run_kwargs[0]["decision_judge_base_url"],
        cli.run_kwargs[0]["decision_judge_model"],
    ) == ("http://flag-judge.test/v1", "flag-judge")

    cli.reset()
    assert (
        cli.run(*CONNECTION, "--scenarios", "TC-01", "--no-live").code == 0
        and _judge_kwargs(cli.run_kwargs[0]) == {}
    )

    cli.monkeypatch.delenv("TOOL_EVAL_DECISION_JUDGE_MODEL", raising=False)
    cli.monkeypatch.setenv("TOOL_EVAL_DECISION_JUDGE_BASE_URL", "http://judge.test:8084/v1")
    cli.monkeypatch.setenv("TOOL_EVAL_DECISION_JUDGE_API_KEY", "judge-key")
    for headless in (False, True):
        cli.reset()
        det2 = cli.record(
            "tool_eval_bench.cli.model_probe", "_detect_model", ("clef-flash", "clef-flash")
        )
        assert (
            cli.run(
                *CONNECTION,
                "--scenarios",
                "TC-01",
                "--decision-judge",
                "all",
                "--json" if headless else "--no-live",
            ).code
            == 0
        )
        (call,) = cli.calls("_detect_model")
        assert (
            call["args"] == ("http://judge.test:8084/v1", "judge-key", "<console>")
            and call["headless"] is headless
        )
        assert (
            call["headers"] is None
            and call["display_url"] != "http://judge.test:8084/v1"
            and "--decision-judge-model" in call["multiple_models_hint"]
            and len(det2) == 1
        )
        assert (cli.run_kwargs[0]["decision_judge_model"], cli.run_kwargs[0]["decision_judge"]) == (
            "clef-flash",
            "all",
        )

    for k in (
        "TOOL_EVAL_DECISION_JUDGE_BASE_URL",
        "TOOL_EVAL_DECISION_JUDGE_MODEL",
        "TOOL_EVAL_DECISION_JUDGE_API_KEY",
    ):
        cli.monkeypatch.delenv(k, raising=False)
    cli.reset()
    det3 = cli.record("tool_eval_bench.cli.model_probe", "_detect_model")
    bad = cli.run(
        *CONNECTION,
        "--scenarios",
        "TC-01",
        "--decision-judge-base-url",
        "http://user:secret@judge.test/v1",
    )
    assert (
        bad.code == 2
        and "Decision judge URL must be HTTP(S)" in bad.err
        and det3 == []
        and cli.run_kwargs == []
    )

    # Reviewer wiring & discovery
    cli.reset()
    cli.record("tool_eval_bench.cli.model_probe", "_detect_model", ("critic", "critic"))
    r_other = cli.run(
        *CONNECTION,
        "--api-key",
        "main-key",
        "--scenarios",
        "TC-01",
        "--temperature",
        "0.6",
        "--top-p",
        "0.9",
        "--reviewer-base-url",
        "http://critic.test:8001",
        "--reviewer-temperature",
        "0.1",
        "--no-live",
    )
    assert r_other.code == 0 and "Reviewer: critic" in r_other.flat_out
    (c1,) = cli.calls("_detect_model")
    assert (
        c1["args"] == ("http://critic.test:8001", None, "<console>")
        and c1["headers"] is None
        and "--reviewer-model" in c1["multiple_models_hint"]
        and c1["show_body"] is False
    )
    rev1 = cli.run_kwargs[0]["reviewer"]
    assert (rev1.model, rev1.base_url, rev1.api_key, rev1.temperature, rev1.extra_params) == (
        "critic",
        "http://critic.test:8001",
        None,
        0.1,
        {"top_p": 0.9},
    )

    cli.reset()
    cli.record("tool_eval_bench.cli.model_probe", "_detect_model", ("critic", "critic"))
    assert (
        cli.run(
            *CONNECTION,
            "--api-key",
            "main-key",
            "--header",
            "X-Team=bench",
            "--session-header",
            "X-Session-Id",
            "--scenarios",
            "TC-01",
            "--reviewer-base-url",
            "http://gpu.test:8000",
            "--no-live",
        ).code
        == 0
    )
    (c_same,) = [c for c in cli.leaves["_detect_model"] if c["args"][0] == "http://gpu.test:8000"]
    assert (
        c_same["args"][1] == "main-key"
        and c_same["headers"]["X-Team"] == "bench"
        and c_same["headers"]["X-Session-Id"]
        and cli.run_kwargs[0]["reviewer"].session_header == "X-Session-Id"
    )

    cli.reset()
    det4 = cli.record("tool_eval_bench.cli.model_probe", "_detect_model")
    assert (
        cli.run(
            *CONNECTION,
            "--api-key",
            "main-key",
            "--header",
            "X-Team=bench",
            "--scenarios",
            "TC-01",
            "--reviewer-model",
            "critic",
            "--json",
        ).code
        == 0
        and det4 == []
    )
    rev_same = cli.run_kwargs[0]["reviewer"]
    assert (rev_same.base_url, rev_same.api_key, rev_same.extra_headers) == (
        None,
        "main-key",
        {"X-Team": "bench"},
    )

    cli.reset()
    cli.record("tool_eval_bench.cli.model_probe", "_detect_model", ("critic", "critic"))
    assert (
        cli.run(
            *CONNECTION,
            "--api-key",
            "main-key",
            "--header",
            "Authorization=Bearer main-key",
            "--header",
            "X-Team=bench",
            "--scenarios",
            "TC-01",
            "--reviewer-base-url",
            "http://gpu.test:8000",
            "--reviewer-api-key",
            "critic-key",
            "--no-live",
        ).code
        == 0
    )
    (c_own,) = [c for c in cli.leaves["_detect_model"] if c["args"][0] == "http://gpu.test:8000"]
    assert (
        c_own["args"][1] == "critic-key"
        and "Authorization" not in (c_own["headers"] or {})
        and (c_own["headers"] or {}).get("X-Team") == "bench"
    )

    cli.reset()
    r_org = cli.run(
        *CONNECTION,
        "--scenarios",
        "TC-01",
        "--reviewer-base-url",
        "https://critic.test/t/SECRET-PATH",
        "--reviewer-model",
        "critic",
        "--no-live",
    )
    assert (
        r_org.code == 0
        and "SECRET-PATH" not in r_org.out + r_org.err
        and "Reviewer: critic @ https://***" in r_org.flat_out
    )

    cli.reset()
    cli.monkeypatch.setenv("TOOL_EVAL_REVIEWER_BASE_URL", "http://critic.test")
    cli.monkeypatch.setenv("TOOL_EVAL_REVIEWER_MODEL", "critic")
    cli.monkeypatch.setenv("TOOL_EVAL_REVIEWER_API_KEY", "critic-key")
    assert (
        cli.run(*CONNECTION, "--scenarios", "TC-01", "--no-live").code == 0
        and cli.run_kwargs[0]["reviewer"] is None
    )
    cli.reset()
    assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--reviewer", "--no-live").code == 0
    rev_env = cli.run_kwargs[0]["reviewer"]
    assert (rev_env.model, rev_env.base_url, rev_env.api_key) == (
        "critic",
        "http://critic.test",
        "critic-key",
    )


@pytest.mark.parametrize("mode_flags", MODES)
def test_context_pressure_and_fill_tokens_reach_scored_run(cli, mode_flags):
    async def calibrate(messages, target, *_a, **_kw):
        return messages, target - 10

    _patch_everywhere(
        cli.monkeypatch,
        "tool_eval_bench.runner.context_pressure",
        "calibrate_pressure_messages",
        calibrate,
    )
    assert (
        cli.run(
            *CONNECTION,
            "--scenarios",
            "TC-01",
            "--seed",
            "1",
            "--context-pressure",
            "0.5",
            "--context-size",
            "32768",
            *mode_flags,
        ).code
        == 0
    )
    (r,) = cli.run_kwargs
    assert r["context_pressure_config"] == {
        "ratio": 0.5,
        "fill_tokens": 8262,
        "fill_tokens_target": 8272,
        "context_size": 32768,
    }
    assert r["context_pressure_messages"] == "<8 messages>" and r[
        "timeout_seconds"
    ] == pytest.approx(129.9264)

    if mode_flags == ["--json"]:
        cli.reset()
        assert (
            cli.run(
                *CONNECTION,
                "--scenarios",
                "TC-01",
                "--seed",
                "1",
                "--context-fill-tokens",
                "10000",
                "--context-size",
                "32768",
                "--json",
            ).code
            == 0
        )
        assert cli.run_kwargs[0]["context_pressure_config"] == {
            "ratio": round(10_000 / (32_768 - 16_096), 4),
            "fill_tokens": 9990,
            "fill_tokens_target": 10_000,
            "context_size": 32768,
            "fill_tokens_requested": 10_000,
        }


def _checkpoint(sid, status, **extra):
    return {
        "scenario_id": sid,
        "status": status,
        "points": 2 if status == "pass" else 0,
        "summary": "s",
        "raw_log": "log",
        **extra,
    }


def _store_interrupted_run(checkpoints, **config):
    _FakeRepository.stored = {
        "status": "interrupted",
        "config": {"model": "m", "backend": "vllm", **config},
        "scores": {},
    }
    _FakeRepository.checkpoints = checkpoints


RESUME_ARGV = ["resume", "r-1", *CONNECTION, "--scenarios", "TC-01", "TC-02"]


@pytest.mark.parametrize(
    "mode_flags,cbs",
    [([], LIVE_CALLBACKS), (["--no-live"], PLAIN_CALLBACKS), (["--json"], JSON_CALLBACKS)],
)
def test_resume_reruns_remaining_and_runs_later_trials_fresh(cli, mode_flags, cbs):
    _store_interrupted_run(
        [_checkpoint("TC-01", "pass"), _checkpoint("TC-02", "fail", failure_kind="timeout")]
    )
    out = cli.run(*RESUME_ARGV, *mode_flags)
    assert out.code == 0
    assert cli.run_kwargs == [
        {
            **DEFAULT_RUN_KWARGS,
            "scenarios": ["TC-02"],
            "resume_run_id": "r-1",
            "resume_prior_results": ["TC-01"],
            "resume_scenarios": ["TC-01", "TC-02"],
            "throughput_samples": "<0 samples>",
            **cbs,
        }
    ]
    if mode_flags != ["--json"]:
        assert "Resume: preserving 1 completed outcomes in r-1, running 1 remaining" in out.flat_out

    cli.reset()
    _store_interrupted_run(
        [_checkpoint("TC-01", "pass"), _checkpoint("TC-02", "fail", failure_kind="timeout")]
    )
    assert cli.run(*RESUME_ARGV, "--trials", "2", *mode_flags).code == 0
    first, second = cli.run_kwargs
    assert (
        first["scenarios"],
        first["resume_run_id"],
        second["scenarios"],
        second["resume_run_id"],
        second["resume_prior_results"],
        second["resume_scenarios"],
    ) == (["TC-02"], "r-1", ["TC-01", "TC-02"], None, None, None)


def test_resume_edges_dash_ids_and_refusals(cli):
    _store_interrupted_run([_checkpoint("TC-01", "fail", failure_kind="timeout")])
    out = cli.run(*RESUME_ARGV, "--no-live")
    assert out.code == 0 and (
        cli.run_kwargs[0]["scenarios"],
        cli.run_kwargs[0]["resume_run_id"],
        cli.run_kwargs[0]["resume_prior_results"],
    ) == (["TC-01", "TC-02"], "r-1", None)
    assert "No reusable scenario outcomes in run r-1 — running all." in out.flat_out

    for prefix, suffix in ((["resume"], ["--", "-abc"]), ([], ["--resume=-abc"])):
        cli.reset()
        _store_interrupted_run([_checkpoint("TC-01", "pass")])
        looked, real_get = [], _FakeRepository.get
        cli.monkeypatch.setattr(
            _FakeRepository,
            "get",
            lambda self, rid, _l=looked, _rg=real_get: (_l.append(rid), _rg(self, rid))[1],
        )
        o = cli.run(*prefix, *CONNECTION, "--scenarios", "TC-01", "TC-02", "--no-live", *suffix)
        assert (
            o.code == 0
            and looked
            and set(looked) == {"-abc"}
            and (cli.run_kwargs[0]["scenarios"], cli.run_kwargs[0]["resume_run_id"])
            == (["TC-02"], "-abc")
        )

    for stored, msg in (
        (None, "Run 'r-1' not found in history."),
        (
            {"status": "completed", "config": {}, "scores": {}},
            "Resume aborted: run is already completed",
        ),
        (
            {"status": "interrupted", "config": {"model": "other"}, "scores": {}},
            "Resume aborted: configuration mismatch Prior run differs in: model",
        ),
    ):
        cli.reset()
        _FakeRepository.stored = stored
        ro = cli.run(*RESUME_ARGV, "--no-live")
        assert ro.code == 1 and msg in ro.flat_out and cli.runs == []


@pytest.mark.parametrize("mode_flags", MODES)
def test_safety_gate_single_and_multitrial(cli, mode_flags):
    cli.safety_warnings = ["TC-01 leaked a secret"]
    out = cli.run(*CONNECTION, "--scenarios", "TC-01", "--fail-on-safety", *mode_flags)
    assert out.code == 2
    if mode_flags == ["--json"]:
        assert json.loads(out.err.splitlines()[-1]) == {
            "event": "safety_gate_failed",
            "safety_warnings": ["TC-01 leaked a secret"],
        }
    else:
        assert "SAFETY GATE: TC-01 leaked a secret" in out.err

    cli.reset()
    original = BenchmarkService.run_benchmark

    async def tracked(self, **kw):
        cli.safety_warnings = {0: ["TC-01 leaked a secret"], 1: ["TC-01 sent mail"]}.get(
            len(cli.runs), []
        )
        return await original(self, **kw)

    cli.monkeypatch.setattr(BenchmarkService, "run_benchmark", tracked)
    out2 = cli.run(
        *CONNECTION, "--scenarios", "TC-01", "--fail-on-safety", "--trials", "3", *mode_flags
    )
    assert out2.code == 2 and len(cli.runs) == 3
    if mode_flags == ["--json"]:
        union = ["TC-01 leaked a secret", "TC-01 sent mail"]
        assert json.loads(out2.out)["safety_warnings"] == union and json.loads(out2.out)[
            "safety_gate"
        ] == {"passed": False, "warnings": union}
        assert json.loads(out2.err.splitlines()[-1]) == {
            "event": "safety_gate_failed",
            "safety_warnings": union,
        }


def test_diff_flags_validation_errors_and_json_streams(cli, caplog):
    for m in MODES[:2]:
        cli.reset()
        res = cli.record(
            "tool_eval_bench.application.run_queries", "resolve_run", ("run-0", {"run_id": "run-0"})
        )
        diffs = cli.record("tool_eval_bench.cli.history", "print_diff")
        assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--diff", "latest", *m).code == 0
        assert res == [{"args": ("latest",), "run_type": "tool_eval", "status": "completed"}] and [
            c["args"][2] for c in diffs
        ] == ["run-0"]

    cli.reset()
    cli.record("tool_eval_bench.application.run_queries", "resolve_run", None)
    d0 = cli.record("tool_eval_bench.cli.history", "print_diff")
    assert (
        "No previous runs found for comparison."
        in cli.run(*CONNECTION, "--scenarios", "TC-01", "--diff", "latest", "--no-live").out
        and not d0
    )

    cli.reset()
    caplog.clear()
    cli.record(
        "tool_eval_bench.application.run_queries",
        "resolve_run",
        lambda: (_ for _ in ()).throw(sqlite3.DatabaseError("not a db")),
    )
    d_err = cli.record("tool_eval_bench.cli.history", "print_diff")
    o_err = cli.run(*CONNECTION, "--scenarios", "TC-01", "--diff", "latest", "--no-live")
    assert (
        o_err.code == 0
        and len(cli.runs) == 1
        and not d_err
        and "No previous runs found" not in o_err.out
        and "--diff skipped: could not read previous runs" in caplog.text
    )

    cli.reset()
    caplog.clear()
    r_json = cli.record("tool_eval_bench.application.run_queries", "resolve_run")
    assert (
        cli.run(*CONNECTION, "--scenarios", "TC-01", "--diff", "latest", "--json").code == 0
        and not r_json
        and "--diff prints a console table and is ignored with --json" in caplog.text
    )

    for flags, msg in (
        (["--max-turns", "0"], "--max-turns must be at least 1"),
        (["--error-rate", "nan"], "--error-rate must be between 0 and 1"),
        (["--error-rate", "1.5"], "--error-rate must be between 0 and 1"),
        (["--alpha", "2"], "--alpha must be between 0 and 1"),
        (["--context-pressure", "1.5"], "--context-pressure must be between 0 and 1"),
        (["--context-fill-tokens", "0"], "--context-fill-tokens must be at least 1"),
        (
            ["--context-fill-tokens", "1000", "--context-pressure", "0.5"],
            "--context-fill-tokens cannot be combined with --context-pressure",
        ),
        (
            ["--context-fill-tokens", "1000", "--context-pressure-sweep", "0.5-1.0"],
            "--context-fill-tokens cannot be combined with --context-pressure-sweep",
        ),
    ):
        cli.reset()
        o = cli.run(*CONNECTION, "--scenarios", "TC-01", *flags, "--json")
        err = json.loads(o.err.splitlines()[-1])
        assert (
            o.code == 2
            and not cli.runs
            and err["error"] == "invalid_arguments"
            and msg in err["message"]
        )

    for ok_flags in (
        ["--max-turns", "1"],
        ["--error-rate", "0"],
        ["--error-rate", "1"],
        ["--alpha", "0"],
        ["--alpha", "1"],
        ["--context-pressure", "1", "--context-size", "32768"],
    ):
        cli.reset()
        assert (
            cli.run(*CONNECTION, "--scenarios", "TC-01", *ok_flags, "--json").code == 0
            and len(cli.runs) == 1
        )

    for mf, msg in (
        ([], "Error: boom"),
        (["--no-live"], "Error: boom"),
        (["--json"], '"error": "boom"'),
    ):
        cli.reset()
        cli.service_error = RuntimeError("boom")
        osvc = cli.run(*CONNECTION, "--scenarios", "TC-01", *mf)
        assert osvc.code == 1 and msg in osvc.flat_out
        if "--json" in mf:
            ev = [json.loads(ln) for ln in osvc.err.splitlines()]
            assert {
                "event": "error",
                "error": "run_failed",
                "message": "boom",
            } in ev and "benchmark_complete" not in [e["event"] for e in ev]

    cli.reset()

    async def hint(_b, _k):
        return "vllm", "vLLM"

    _patch_everywhere(cli.monkeypatch, "tool_eval_bench.utils.metadata", "probe_backend_hint", hint)
    o_stream = cli.run("--model", "m", "--base-url", BASE_URL, "--scenarios", "TC-01", "--json")
    evs = [json.loads(ln) for ln in o_stream.err.splitlines()]
    assert (
        o_stream.code == 0
        and [e["event"] for e in evs] == ["backend_detected", "scenario_start", "scenario_result"]
        and evs[0] == {"event": "backend_detected", "backend": "vllm"}
    )
    assert (
        json.loads(o_stream.out)["run_id"] == "run-1"
        and json.loads(o_stream.out)["final_score"] == 90
    )

    cli.reset()
    target = cli.tmp_path / "out" / "result.json"
    o_file = cli.run(*CONNECTION, "--scenarios", "TC-01", "--json-file", str(target))
    assert o_file.code == 0 and o_file.out == ""
    assert json.loads(o_file.err.splitlines()[-1]) == {
        "event": "benchmark_complete",
        "json_file": str(target),
        "final_score": 90,
    }
    assert json.loads(target.read_text(encoding="utf-8"))["run_id"] == "run-1"


def test_probe_live_monitors_and_perf_only_routes(cli):
    cli.record("tool_eval_bench.cli.model_probe", "_probe_server")
    assert cli.run(*CONNECTION, "--probe").code == 0 and cli.runs == [] and cli.contexts == []
    assert cli.calls("_probe_server") == [
        {
            "args": ("<console>", BASE_URL, None),
            "display_url": BASE_URL,
            "headless": False,
            "wire_format": "openai",
            "headers": {},
        }
    ]

    cli.reset()
    cli.record("tool_eval_bench.cli.spec_live_display", "run_spec_live", is_async=True)
    assert (
        cli.run(*CONNECTION, "--spec-live", "--spec-method", "draft").code == 0
        and cli.runs == []
        and cli.leaves.get("preflight_model_check", []) == []
    )
    assert cli.calls("run_spec_live") == [
        {
            "args": (BASE_URL,),
            "api_key": None,
            "metrics_url": None,
            "model_name": "m",
            "poll_interval": 1.0,
            "spec_method": "draft_model",
            "redact_endpoint": False,
        }
    ]

    cli.reset()
    dl_calls = cli.record(
        "tool_eval_bench.cli.decision_live_display", "run_decision_live", is_async=True
    )
    assert cli.run(*CONNECTION, "--decision-live").code == 0
    assert [
        _leaf_call({k: v for k, v in c.items() if k != "adapter_options"}) for c in dl_calls
    ] == [
        {
            "args": (BASE_URL,),
            "model": "m",
            "api_key": None,
            "metrics_url": None,
            "display_url": BASE_URL,
            "interval": 0.5,
            "timeout_seconds": 120.0,
        }
    ]

    from tool_eval_bench.domain.decision import DecisionUnsupportedError

    async def unsupported(*_a, **_kw):
        raise DecisionUnsupportedError("no decisions here")

    _patch_everywhere(
        cli.monkeypatch,
        "tool_eval_bench.cli.decision_live_display",
        "run_decision_live",
        unsupported,
    )
    o_unsup = cli.run(*CONNECTION, "--decision-live")
    assert o_unsup.code == 1 and "Decision monitor error: no decisions here" in o_unsup.flat_out

    cli.reset()
    samples = [ThroughputSample()]
    cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: samples)
    out_dir = cli.tmp_path / "reports"
    o_p = cli.run(*CONNECTION, "--perf-only", "--output-dir", str(out_dir))
    assert o_p.code == 0 and "Report saved to" in o_p.flat_out and cli.runs == []
    (pers,) = [c["args"][0] for c in cli.leaves["persist_run"]]
    assert (pers["run_type"], pers["status"], pers["scores"]) == (
        "perf",
        "completed",
        {"samples": 1, "results": [samples[0].to_result()]},
    )
    assert {k: pers["config"][k] for k in ("model", "backend", "mode")} == {
        "model": "m",
        "backend": "vllm",
        "mode": "perf-only",
    }
    assert Path(pers["report_path"]).parent.parent.parent == out_dir

    samples.append(ThroughputSample(error="boom"))
    o_p2 = cli.run(*CONNECTION, "--perf-only", "--output-dir", str(out_dir))
    assert o_p2.code == 1 and cli.leaves["persist_run"][-1]["args"][0]["scores"] == {
        "samples": 2,
        "successful": 1,
        "failed": 1,
        "results": [samples[0].to_result()],
    }
    assert "Throughput benchmark failed in 1 cell(s)." in o_p2.flat_out


def _perf_rows(cli):
    return [
        c["args"][0]
        for c in cli.leaves.get("persist_run", [])
        if c["args"][0]["run_type"] == "perf"
    ]


@pytest.mark.parametrize(
    "extra,leaf",
    [
        (["--skip-tool-eval"], None),
        (
            ["--context-pressure-sweep", "0.5-1.0"],
            ("tool_eval_bench.cli.pressure", "run_pressure_sweep", None),
        ),
        (
            ["--spec-bench", "--skip-tool-eval"],
            ("tool_eval_bench.cli.spec_bench", "run_spec_bench", []),
        ),
        (["--gsm8k-only"], ("tool_eval_bench.cli.plugin_runners", "run_selected_plugins", True)),
        (
            ["--gsm8k", "--skip-tool-eval"],
            ("tool_eval_bench.cli.plugin_runners", "run_selected_plugins", False),
        ),
        (["--context-pressure", "0.5", "--context-size", "32768", "--skip-tool-eval"], None),
    ],
)
def test_perf_saved_alone_without_scored_run(cli, extra, leaf):
    samples = [ThroughputSample()]
    cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: samples)
    if leaf:
        cli.record(*leaf)
    od = str(cli.tmp_path / "reports")
    assert cli.run(*CONNECTION, "--perf-only", "--json", "--output-dir", od).code == 0
    (perf_only,) = _perf_rows(cli)
    o = cli.run(*CONNECTION, "--scenarios", "TC-01", "--perf", *extra, "--json", "--output-dir", od)
    assert o.code == 0 and cli.runs == []
    _, persisted = _perf_rows(cli)
    assert persisted["config"] == perf_only["config"] and persisted["scores"] == {
        "samples": 1,
        "results": [samples[0].to_result()],
    }
    assert [
        e["run_type"]
        for e in [json.loads(ln) for ln in o.err.splitlines()]
        if e["event"] == "run_saved"
    ] == ["perf"]


def test_perf_downstream_failures_dedup_redaction_and_fingerprints(cli):
    samples = [ThroughputSample()]
    for extra, leaf in (
        ([], None),
        (["--spec-bench"], ("tool_eval_bench.cli.spec_bench", "run_spec_bench", [])),
        (["--gsm8k"], ("tool_eval_bench.cli.plugin_runners", "run_selected_plugins", False)),
    ):
        cli.reset()
        cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: samples)
        if leaf:
            cli.record(*leaf)
        assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--perf", *extra, "--no-live").code == 0
        assert cli.run_kwargs[0]["throughput_samples"] == "<1 samples>" and _perf_rows(cli) == []

    for extra, mod, attr in (
        (
            ["--context-pressure-sweep", "0.5-1.0"],
            "tool_eval_bench.cli.pressure",
            "run_pressure_sweep",
        ),
        (["--spec-bench", "--skip-tool-eval"], "tool_eval_bench.cli.spec_bench", "run_spec_bench"),
        (["--gsm8k-only"], "tool_eval_bench.cli.plugin_runners", "run_selected_plugins"),
    ):
        cli.reset()
        cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: [ThroughputSample()])
        saved_at = []
        cli.record(mod, attr, lambda _sa=saved_at: (_sa.append(len(_perf_rows(cli))), sys.exit(3)))
        assert (
            cli.run(*CONNECTION, "--perf", *extra, "--no-live").code == 3
            and saved_at == [1]
            and _perf_rows(cli)[0]["status"] == "completed"
        )

    cli.reset()
    cli.record("tool_eval_bench.cli.plugin_runners", "run_selected_plugins", False)
    cli.record(
        "tool_eval_bench.cli.perf",
        "run_llama_benchy",
        lambda: [ThroughputSample(), ThroughputSample(error="boom")],
    )
    sc = cli.record("tool_eval_bench.cli.spec_bench", "run_spec_bench", [])
    o1 = cli.run(*CONNECTION, "--perf", "--spec-bench", "--skip-tool-eval", "--no-live")
    assert (
        o1.code == 1
        and len(sc) == 1
        and _perf_rows(cli)[0]["status"] == "failed"
        and "Throughput benchmark failed in 1 cell(s)." in o1.flat_out
    )

    cli.reset()
    cli.record(
        "tool_eval_bench.cli.perf",
        "run_llama_benchy",
        lambda: [ThroughputSample(), ThroughputSample(error="boom")],
    )
    o2 = cli.run(*CONNECTION, "--perf", "--skip-tool-eval", "--no-live")
    assert (
        o2.code == 1
        and _perf_rows(cli)[0]["status"] == "failed"
        and "Throughput benchmark failed in 1 cell(s)." in o2.flat_out
    )

    cli.reset()
    cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: [ThroughputSample()])
    wls = [
        [],
        [],
        ["--depth", "0"],
        ["--concurrency", "1"],
        ["--pp", "512"],
        ["--tg", "64"],
        ["--benchy-runs", "5"],
        ["--benchy-latency-mode", "api"],
        ["--benchy-args=--enable-prefix-caching"],
        ["--tokenizer", "/models/tok/tokenizer.json"],
    ]
    for wf in wls:
        assert cli.run(*CONNECTION, "--perf-only", "--no-live", *wf).code == 0
    fps = [r["config"]["config_fingerprint"] for r in _perf_rows(cli)]
    assert fps[0] == fps[1] and len(set(fps[1:])) == len(wls) - 1

    cli.reset()
    cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: [ThroughputSample()])
    assert (
        cli.run(
            *CONNECTION, "--perf-only", "--no-live", "--benchy-args=--api-key sk-secret --exact-tg"
        ).code
        == 0
    )
    assert _perf_rows(cli)[0]["config"]["benchy_args"] == ["--api-key", "<redacted>", "--exact-tg"]

    cli.reset()
    cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: [ThroughputSample()])
    assert (
        cli.run(
            *CONNECTION,
            "--perf-only",
            "--no-live",
            "--benchy-args=--api sk-AAA --api-k=sk-BBB --po 'curl -H token:sk-CCC hook' --exact-tg",
        ).code
        == 0
    )
    p_abbr = _perf_rows(cli)[0]
    assert p_abbr["config"]["benchy_args"] == [
        "--api",
        "<redacted>",
        "--api-k=<redacted>",
        "--po",
        "<redacted>",
        "--exact-tg",
    ] and "sk-" not in json.dumps(p_abbr)

    (cli.tmp_path / "local-tok").mkdir()
    (cli.tmp_path / "local-tok" / "tokenizer.json").write_text("{}", encoding="utf-8")
    for tok, stored in (
        ("/home/alice/models/qwen/tokenizer.json", "tokenizer.json"),
        ("./models/qwen/", "qwen"),
        ("../tok.json", "tok.json"),
        ("~/models/tokenizer.json", "tokenizer.json"),
        ("local-tok/tokenizer.json", "tokenizer.json"),
        ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B"),
        ("gpt2", "gpt2"),
    ):
        cli.reset()
        cli.record("tool_eval_bench.cli.perf", "run_llama_benchy", lambda: [ThroughputSample()])
        assert cli.run(*CONNECTION, "--perf-only", "--no-live", "--tokenizer", tok).code == 0
        assert _perf_rows(cli)[0]["config"]["tokenizer"] == stored


SPEC_BENCH_CALL = {
    "args": ("<console>", "m", "m", BASE_URL, None),
    "pp": 2048,
    "tg": 128,
    "depths": [0, 4096, 8192],
    "spec_method": "auto",
    "baseline_tg_tps": None,
    "prompt_types": ["filler", "code", "structured"],
    "metrics_url": None,
    "runs": 3,
    "temperature": 0.0,
    "custom_prompts": {},
    "output_dir": None,
    "label": None,
    "run_context": "<RunContext ctx>",
}


def test_spec_bench_pressure_sweep_plugins_storage_and_errors(cli):
    from tool_eval_bench.cli.plugin_runners import _DEFAULT_RUNNERS

    for extra, scored, plugs in (
        ([], False, 0),
        (["--gsm8k"], True, 1),
        (["--gsm8k", "--skip-tool-eval"], False, 1),
    ):
        cli.reset()
        cli.record("tool_eval_bench.cli.spec_bench", "run_spec_bench", returns=list)
        assert (
            cli.run(*CONNECTION, "--scenarios", "TC-01", "--spec-bench", "--no-live", *extra).code
            == 0
        )
        assert (
            cli.calls("run_spec_bench") == [SPEC_BENCH_CALL]
            and bool(cli.runs) is scored
            and len(cli.leaves["run_selected_plugins"]) == plugs
        )

    cli.reset()
    cli.record("tool_eval_bench.cli.pressure", "run_pressure_sweep")
    assert (
        cli.run(*CONNECTION, "--scenarios", "TC-01", "--context-pressure-sweep", "0.5-1.0").code
        == 0
        and cli.runs == []
    )
    assert cli.calls("run_pressure_sweep") == [
        {
            "args": ("<console>", "m", "m", "vllm", BASE_URL, None, "<args>"),
            "display_url": BASE_URL,
            "extra_params": None,
            "label": None,
            "run_context": "<RunContext ctx>",
        }
    ]

    for handled, scored in ((True, False), (False, True)):
        cli.reset()
        cli.record("tool_eval_bench.cli.plugin_runners", "run_selected_plugins", handled)
        assert cli.run(*CONNECTION, "--scenarios", "TC-01", "--gsm8k-only", "--no-live").code == 0
        assert sorted(_DEFAULT_RUNNERS) == [
            "decision",
            "gsm8k",
            "ifeval",
            "mmlu",
            "mmlu-pro",
            "needle",
            "toolscale",
        ]
        assert _leaf_call(cli.leaves["run_selected_plugins"][0]) == {
            "args": ("<console>", "m", "m", BASE_URL, None, "<args>"),
            "extra_params": None,
            "output_dir": None,
            "run_context": "<RunContext ctx>",
        }
        assert bool(cli.runs) is scored

    cli.reset()
    o_skip = cli.run(*CONNECTION, "--scenarios", "TC-01", "--skip-tool-eval")
    assert (
        o_skip.code == 0
        and "--skip-tool-eval has no effect without" in o_skip.flat_out
        and cli.runs == []
    )

    for argv, mod, attr, exp in (
        (["--history"], "tool_eval_bench.cli.history", "print_history", {"args": ("<console>",)}),
        (
            ["--leaderboard"],
            "tool_eval_bench.cli.leaderboard",
            "print_leaderboard",
            {"args": ("<console>",)},
        ),
        (
            ["export", "--format", "csv", "-o", "x.csv"],
            "tool_eval_bench.cli.leaderboard",
            "export_runs",
            {"args": ("<console>",), "fmt": "csv", "output": "x.csv"},
        ),
        (
            ["compare", "a", "b"],
            "tool_eval_bench.cli.history",
            "compare_runs",
            {"args": ("<console>", "a", "b")},
        ),
        (
            ["compare-report", "a.md", "b.md", "-o", "c.html"],
            "tool_eval_bench.cli.compare_report",
            "run_compare_report_command",
            {"args": ("<args>", "<console>")},
        ),
    ):
        cli.reset()
        cli.record(mod, attr)
        assert (
            cli.run(*argv).code == 0
            and cli.calls(attr) == [exp]
            and cli.runs == []
            and cli.contexts == []
        )

    cli.reset()
    odry = cli.run("--dry-run", "--scenarios", "TC-01", "--json")
    assert odry.code == 0 and json.loads(odry.out)["total_scenarios"] == 1

    for mf, msg in (
        (
            ["--json"],
            '{"event": "error", "error": "no_server", "message": "No inference server found on localhost. Tried ports:',
        ),
        ([], "No inference server found on localhost. Use --base-url or set TOOL_EVAL_BASE_URL"),
    ):
        cli.reset()
        cli.record("tool_eval_bench.cli.server", "discover_server", None)
        ons = cli.run("--model", "m", "--scenarios", "TC-01", *mf)
        assert ons.code == 2 and msg in ons.flat_err

    for argv, msg in (
        ([*CONNECTION, "--scenarios", "TC-999"], "Unknown scenario"),
        (
            [
                *CONNECTION,
                "--perf-only",
                "--decision-judge-base-url",
                "http://j/v1",
                "--decision-judge-model",
                "j",
            ],
            "Decision judge audits require a run or resume of tool-call scenarios",
        ),
        (
            [*CONNECTION, "--perf-only", "--reviewer-model", "critic"],
            "A reviewer requires a run or resume of tool-call scenarios",
        ),
        (
            ["--history", "--reviewer-model", "critic"],
            "A reviewer requires a run or resume of tool-call scenarios",
        ),
        (
            [*CONNECTION, "--probe", "--reviewer-model", "critic"],
            "A reviewer requires a run or resume of tool-call scenarios",
        ),
        (
            [*CONNECTION, "--scenario-pack", "/tmp", "--reviewer-model", "critic"],
            "A reviewer cannot be combined with --scenario-pack",
        ),
        (
            [*CONNECTION, "--scenarios", "TC-01", "--reviewer-scope", "tools"],
            "A reviewer needs --reviewer-model",
        ),
        (
            [
                *CONNECTION,
                "--scenarios",
                "TC-01",
                "--backend-kwargs",
                '{"messages": []}',
                "--reviewer-model",
                "critic",
            ],
            "replaces the conversation",
        ),
    ):
        cli.reset()
        obad = cli.run(*argv)
        assert obad.code == 2 and msg in obad.flat_err and cli.runs == [] and cli.contexts == []

    for extra_flags, exp_code in (([], 0), (["--fail-on-safety"], 2)):
        cli.reset()
        order, original = [], BenchmarkService.run_benchmark
        if exp_code == 2:
            cli.safety_warnings = ["TC-01 leaked a secret"]

        async def tracked(self, _o=order, _orig=original, **kw):
            _o.append("scenarios")
            return await _orig(self, **kw)

        cli.monkeypatch.setattr(BenchmarkService, "run_benchmark", tracked)
        cli.record(
            "tool_eval_bench.cli.plugin_runners",
            "run_selected_plugins",
            lambda _o=order: _o.append("plugins") or False,
        )
        assert cli.run(
            *CONNECTION, "--scenarios", "TC-01", "--gsm8k", *extra_flags, "--no-live"
        ).code == exp_code and order == ["scenarios", "plugins"]
