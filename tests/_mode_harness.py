"""Shared fixtures and builders for CLI mode-run, golden, redaction, and JSON contract tests."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tool_eval_bench.cli.session_setup import _Target
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.plugin import BenchmarkResult
from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus

BASE_URL = "http://user:secret@gpu-box.internal:8000/v1"
LABEL = "golden | label"
SWEEP_FLAGS = (
    "--context-pressure-sweep",
    "0.5-0.9",
    "--sweep-steps",
    "3",
    "--context-size",
    "32768",
    "--scenarios",
    "TC-01",
    "TC-02",
    "--seed",
    "7",
)
_DATASET_IDENTITY = {"dataset_revision": "0123abcd", "items_sha256": "f00d" * 16}


def mode_context() -> RunContext:
    return RunContext(
        tool_version="0.0.0+golden",
        git_sha="abc1234",
        hostname="golden-host",
        platform_info="Linux-golden",
        python_version="3.13.0",
        model="m",
        backend="vllm",
        base_url="http://***:8000/v1",
        temperature=0.0,
        max_turns=8,
        timeout_seconds=120.0,
        seed=7,
        scenario_selector="TC-01,TC-02",
        parallel=1,
        label=LABEL,
        server_model_id="org/model",
        server_model_root="/models/org/model",
        engine_name="vLLM",
        engine_version="0.11.0",
        max_model_len=32_768,
        quantization="fp8",
        gpu_count=2,
        spec_decoding="eagle3",
        slot_count=4,
    )


def mode_args(out: Path, *flags: str) -> argparse.Namespace:
    from tool_eval_bench.cli.legacy_parser import _make_parser

    return _make_parser().parse_args([*flags, "--output-dir", str(out)])


def mode_target(args: argparse.Namespace, run_context: RunContext | None) -> _Target:
    return _Target(
        args=args,
        parser=argparse.ArgumentParser(),
        console=Console(record=True, width=200),
        model="m",
        display_name="Golden Model",
        backend="vllm",
        base_url=BASE_URL,
        display_url=BASE_URL,
        api_key=None,
        wire_format="openai",
        extra_params={},
        run_context=run_context,
    )


@pytest.fixture
def persisted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from tool_eval_bench.application import run_queries

    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", rows.append)
    return rows


@pytest.fixture
def offline_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.cli import plugin_datasets

    monkeypatch.setattr(plugin_datasets, "load_dataset_with_progress", lambda *a, **k: [object()])
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())


def scenario_result(sid: str, status: ScenarioStatus) -> ScenarioResult:
    return ScenarioResult(
        scenario_id=sid,
        status=status,
        points={"pass": 2, "partial": 1, "fail": 0}[status.value],
        summary=f"{sid} {status.value}",
        raw_log=f"trace for {sid}",
        tool_calls_made=["get_weather(Berlin)"],
        expected_behavior="call get_weather",
        duration_seconds=1.5,
        turn_count=2,
    )


def patch_sweep(monkeypatch: pytest.MonkeyPatch, *, fail_level: int | None = None) -> None:
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.runner import context_pressure, orchestrator

    async def calibrate(messages: Any, target: int, *args: Any, **kwargs: Any) -> Any:
        return messages, target

    levels = iter(range(10))

    class Summary:
        def __init__(self, results: list[ScenarioResult]) -> None:
            self.scenario_results = results

    async def run_all(adapter: Any, **kwargs: Any) -> Summary:
        level = next(levels)
        if level == fail_level:
            raise RuntimeError("level exploded")
        second = ScenarioStatus.PASS if level == 0 else ScenarioStatus.PARTIAL
        return Summary(
            [
                scenario_result("TC-01", ScenarioStatus.PASS),
                scenario_result("TC-02", second),
            ]
        )

    monkeypatch.setattr(context_pressure, "calibrate_pressure_messages", calibrate)
    monkeypatch.setattr(orchestrator, "run_all_scenarios", run_all)
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())


def spec_samples(source: str, runs: int) -> list[Any]:
    from tool_eval_bench.runner.speculative import SpecDecodeSample

    def sample(prompt: str, depth: int, rate: float) -> SpecDecodeSample:
        return SpecDecodeSample(
            pp_tokens=512,
            tg_tokens=128,
            depth=depth,
            ttft_ms=120.0,
            total_ms=1500.0,
            pp_tps=4000.0,
            tg_tps=90.0,
            acceptance_rate=rate,
            acceptance_length=2.5,
            draft_tokens_delta=300,
            accepted_tokens_delta=int(300 * rate),
            num_drafts_delta=100,
            acceptance_source=source,
            num_spec_tokens=3,
            per_step_accepted=[3, 2, 1],
            per_step_drafted=[3, 3, 3],
            spec_method="eagle3",
            prompt_type=prompt,
            runs=runs,
        )

    return [sample("filler", 0, 0.8), sample("code", 4096, 0.6)]


def throughput_samples(failed: bool) -> list[Any]:
    from tool_eval_bench.runner.throughput import ThroughputSample

    samples = [
        ThroughputSample(
            pp_tokens=512,
            tg_tokens=128,
            depth=0,
            concurrency=1,
            ttft_ms=100.0,
            total_ms=1400.0,
            pp_tps=5000.0,
            tg_tps=95.0,
            requested_pp=512,
            requested_depth=0,
        )
    ]
    if failed:
        samples.append(ThroughputSample(concurrency=4, error="HTTP 503", requested_pp=512))
    return samples


def plugin_result(name: str, details: dict[str, Any], **extra: Any) -> BenchmarkResult:
    return BenchmarkResult(
        name,
        66.7,
        "66.7%",
        "★★★ Adequate",
        details=details,
        duration_seconds=12.0,
        total_tokens=900,
        **extra,
    )


def patch_plugin(monkeypatch: pytest.MonkeyPatch, cls: type, result: BenchmarkResult) -> None:
    async def fake_run(self: Any, adapter: Any, **kwargs: Any) -> BenchmarkResult:
        return result

    monkeypatch.setattr(cls, "run", fake_run)


def patch_gsm8k(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[..., Any], tuple[str, ...]]:
    from tool_eval_bench.cli import plugin_accuracy
    from tool_eval_bench.plugins.gsm8k.plugin import GSM8KPlugin

    patch_plugin(
        monkeypatch,
        GSM8KPlugin,
        plugin_result(
            "gsm8k",
            {
                "total": 3,
                "correct": 2,
                "errors": 0,
                "answered": 3,
                "completion_rate": 100.0,
                "truncated": 1,
                "shuffle_seed": None,
                **_DATASET_IDENTITY,
            },
            item_results=[
                {"index": 0, "question": "q0", "correct": True, "extracted_answer": 1.0},
                {"index": 1, "question": "q1", "correct": True, "extracted_answer": 2.0},
                {
                    "index": 2,
                    "question": "q2",
                    "correct": False,
                    "extracted_answer": 9.0,
                    "ground_truth": 3.0,
                    "extraction_method": "hash",
                    "response": "work #### 9",
                },
            ],
        ),
    )
    return plugin_accuracy.run_gsm8k_benchmark, ("--gsm8k-only", "--gsm8k-limit", "3")


def _sample_cell(**overrides: Any):
    from tool_eval_bench.runner.throughput import ThroughputSample

    values: dict[str, Any] = {
        "pp_tokens": 2048,
        "tg_tokens": 128,
        "depth": 0,
        "concurrency": 1,
        "ttft_ms": 210.5,
        "total_ms": 1560.25,
        "pp_tps": 9729.2,
        "tg_tps": 94.81,
        "requested_pp": 2048,
        "calibration_confidence": "llama-benchy",
    }
    values.update(overrides)
    return ThroughputSample(**values)


OK_CELL = _sample_cell()
FAILED_CELL = _sample_cell(
    pp_tokens=0,
    tg_tokens=0,
    depth=0,
    concurrency=4,
    ttft_ms=0.0,
    total_ms=0.0,
    pp_tps=0.0,
    tg_tps=0.0,
    requested_pp=2048,
    calibration_confidence="",
    error="Server error '503' for url 'http://user:secret@gpu-box.internal:8000/v1'",
)
