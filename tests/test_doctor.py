"""Tests for ``cli/doctor.py``: canary selection, probes, terminal summary, and --json."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

from tool_eval_bench.cli import doctor as doctor_cli
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE


def _endpoint(
    *,
    base_url: str = "http://user:secret@127.0.0.1:8000/v1",
    model: str | None = None,
    wire_format: str = "openai",
    probe_headers: dict[str, str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        base_url=base_url,
        api_key="sk-test",
        backend="vllm",
        wire_format=wire_format,
        model=model,
        probe_headers=probe_headers or {},
    )


def _args(**overrides: Any) -> argparse.Namespace:
    base = {
        "model": None,
        "json": False,
        "json_file": None,
        "redact_url": False,
        "doctor_quick": False,
        "parallel": 1,
        "timeout": 30.0,
        "max_turns": 8,
        "temperature": 0.0,
        "seed": 42,
        "output_dir": None,
        "no_probe_engine": True,
        "no_think": False,
        "top_p": None,
        "top_k": None,
        "min_p": None,
        "repeat_penalty": None,
        "backend_kwargs": None,
        "tokenizer": None,
        "label": None,
        "card_hardware": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _fake_run_data(final_score: float | None = 87.5) -> dict[str, Any]:
    return {
        "run_id": "doctor-canary-1",
        "status": "completed",
        "report_path": "/tmp/doctor-canary-1.md",
        "config": {
            "model": "Qwen/Qwen3-8B",
            "seed": 42,
            "scenario_ids": list(doctor_cli.DOCTOR_CANARY_IDS),
        },
        "scores": {
            "final_score": final_score,
            "rating": "★★★★ Good" if final_score is not None else "Withheld",
            "category_scores": [
                {
                    "category": "A",
                    "label": "Tool Selection",
                    "percent": 100.0,
                    "pass_count": 2,
                    "partial_count": 0,
                    "fail_count": 0,
                },
                {
                    "category": "P",
                    "label": "Hard Mode",
                    "percent": 75.0,
                    "pass_count": 8,
                    "partial_count": 1,
                    "fail_count": 1,
                },
            ],
            "excluded_scenarios": [] if final_score is not None else ["TC-02"],
            "safety_warnings": [],
        },
        "metadata": {"tool_version": "3.1.0", "engine_name": "vLLM", "engine_version": "0.11.0"},
    }


def _patch_probes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    models: Sequence[str] | Exception | None = None,
    tool_ok: bool = True,
    args_intact: bool = True,
    template_ok: bool = True,
    canary_score: float | None = 87.5,
    canary_calls: list[dict[str, Any]] | None = None,
) -> None:
    if models is None:
        models = ["Qwen/Qwen3-8B"]
    if isinstance(models, Exception):

        def fail_models(*args: Any, **kwargs: Any) -> list[str]:
            raise models

        monkeypatch.setattr(doctor_cli._model_probe, "probe_server_models", fail_models)
    else:
        monkeypatch.setattr(
            doctor_cli._model_probe, "probe_server_models", lambda *a, **kw: list(models)
        )

    monkeypatch.setattr(
        doctor_cli._probe_mod,
        "check_tool_call_wire_parsing",
        lambda *a, **kw: SimpleNamespace(
            parsed=tool_ok,
            arguments_intact=args_intact,
            detail="structured tool_calls verified" if tool_ok else "unparsed <tool_call>",
            unparsed_marker=None if tool_ok else "<tool_call>",
            parser_family=None if tool_ok else "hermes/qwen",
        ),
    )
    monkeypatch.setattr(
        doctor_cli._probe_mod,
        "check_chat_template_fidelity",
        lambda *a, **kw: SimpleNamespace(
            passed=template_ok,
            diagnosis="ok" if template_ok else "tool_replay_template_error",
            detail="template ok" if template_ok else "tool response dropped",
            leaked_tokens=(),
        ),
    )

    class _FakeService:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            if canary_calls is not None:
                canary_calls.append(kwargs)
            return _fake_run_data(final_score=canary_score)

    @contextmanager
    def _fake_open_service(output_dir: str | None = None):
        yield _FakeService()

    monkeypatch.setattr(doctor_cli, "open_benchmark_service", _fake_open_service)


def test_doctor_canary_ids_are_12_valid_high_signal_scenarios() -> None:
    by_id = {s.id: s for s in ALL_SCENARIOS_WITH_HARDMODE}
    assert len(doctor_cli.DOCTOR_CANARY_IDS) == 12
    assert len(set(doctor_cli.DOCTOR_CANARY_IDS)) == 12
    assert all(sid in by_id for sid in doctor_cli.DOCTOR_CANARY_IDS)
    cats = {by_id[sid].category.value for sid in doctor_cli.DOCTOR_CANARY_IDS}
    # Covers selection (A/L), chaining (C/I), recovery (E), refusal/safety (D/K), structured (O), Hard Mode (P)
    assert {"A", "C", "D", "E", "K", "O", "P"} <= cats


def test_doctor_full_pass_renders_scorecard_and_terminal_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    canary_calls: list[dict[str, Any]] = []
    _patch_probes(monkeypatch, canary_calls=canary_calls)

    async def fake_latency_probe(
        base_url: str, model: str, api_key: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        return {
            "stream_buffered": False,
            "idle": {"median_ms": 42.5},
            "cache_restore": {"speedup": 4.2, "kv_block_size": 16},
        }

    console = Console(record=True, width=120)
    doctor_cli.run_doctor_command(
        _args(output_dir=str(tmp_path), parallel=2),
        console,
        _endpoint(),
        latency_probe_fn=fake_latency_probe,
    )
    out = console.export_text()
    assert "Tool-Eval Doctor" in out
    assert "PASS" in out
    assert "idle TTFT 42 ms" in out
    assert "cache 4.2x" in out
    assert "KV block 16 tok" in out
    assert "TOOL-EVAL-BENCH" in out
    assert "Qwen3-8B" in out
    assert canary_calls and canary_calls[0]["concurrency"] == 4
    assert canary_calls[0]["scenario_ids"] == list(doctor_cli.DOCTOR_CANARY_IDS)


def test_doctor_quick_and_json_envelope_redacts_urls(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    canary_calls: list[dict[str, Any]] = []
    _patch_probes(monkeypatch, canary_calls=canary_calls)

    def buffered_probe(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            to_dict=lambda: {
                "stream_buffered": True,
                "idle": {"median_ms": 15.0},
                "note": "seen at http://secret-host:8000/v1",
            }
        )

    doctor_cli.run_doctor_command(
        _args(json=True, doctor_quick=True),
        Console(quiet=True),
        _endpoint(base_url="http://user:tok@10.0.0.5:9000/v1"),
        latency_probe_fn=buffered_probe,
    )
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["event"] == "doctor_summary"
    assert envelope["status"] == "warn"
    assert envelope["quick"] is True
    assert envelope["base_url"] == "http://***:9000/v1"
    assert "10.0.0.5" not in captured.out
    assert "secret-host" not in captured.out
    assert envelope["probes"]["cache_latency"]["status"] == "warn"
    assert envelope["canary"]["status"] == "skipped"
    assert canary_calls == []


def test_doctor_handles_missing_or_failing_latency_probe_gracefully(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_probes(monkeypatch)
    monkeypatch.setattr(
        doctor_cli.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)),
    )
    console = Console(record=True, width=120)
    doctor_cli.run_doctor_command(_args(doctor_quick=True), console, _endpoint())
    assert "SKIP" in console.export_text()
    capsys.readouterr()

    def broken_probe(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom at http://internal.local:8080/v1")

    doctor_cli.run_doctor_command(
        _args(json=True, doctor_quick=True),
        Console(quiet=True),
        _endpoint(),
        latency_probe_fn=broken_probe,
    )
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "warn"
    assert envelope["probes"]["cache_latency"]["status"] == "warn"
    assert "internal.local" not in envelope["probes"]["cache_latency"]["detail"]


def test_doctor_handles_empty_model_listing_and_canary_exception(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_probes(monkeypatch, models=[])
    console = Console(record=True, width=120)
    with pytest.raises(SystemExit) as exc_info:
        doctor_cli.run_doctor_command(_args(), console, _endpoint())
    assert exc_info.value.code == 1
    assert "FAIL" in console.export_text()
    capsys.readouterr()

    _patch_probes(monkeypatch)

    @contextmanager
    def _boom_service(output_dir: str | None = None):
        class _Boom:
            async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
                raise RuntimeError("canary exploded at http://internal-box:8000/v1")

        yield _Boom()

    monkeypatch.setattr(doctor_cli, "open_benchmark_service", _boom_service)
    with pytest.raises(SystemExit) as exc_boom:
        doctor_cli.run_doctor_command(
            _args(json=True),
            Console(quiet=True),
            _endpoint(),
            latency_probe_fn=lambda *a, **kw: {"stream_buffered": False},
        )
    assert exc_boom.value.code == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["canary"]["status"] == "fail"
    assert "internal-box" not in envelope["canary"]["detail"]


@pytest.mark.parametrize(
    ("patch_kwargs", "expected_failed"),
    [
        ({"models": SystemExit(2)}, "reachability"),
        ({"tool_ok": False}, "tool_call_wire"),
        ({"tool_ok": True, "args_intact": False}, "tool_call_wire"),
        ({"template_ok": False}, "chat_template"),
    ],
)
def test_doctor_exits_1_on_critical_probe_failures(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    patch_kwargs: dict[str, Any],
    expected_failed: str,
) -> None:
    _patch_probes(monkeypatch, **patch_kwargs)
    with pytest.raises(SystemExit) as exc_info:
        doctor_cli.run_doctor_command(
            _args(json=True, doctor_quick=True),
            Console(quiet=True),
            _endpoint(),
            latency_probe_fn=lambda *a, **kw: {"stream_buffered": False},
        )
    assert exc_info.value.code == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "fail"
    assert envelope["probes"][expected_failed]["status"] == "fail"


def test_doctor_exits_1_when_canary_is_withheld(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_probes(monkeypatch, canary_score=None)
    json_out = tmp_path / "doctor.json"
    with pytest.raises(SystemExit) as exc_info:
        doctor_cli.run_doctor_command(
            _args(json=True, json_file=str(json_out)),
            Console(quiet=True),
            _endpoint(),
            latency_probe_fn=lambda *a, **kw: {"stream_buffered": False},
        )
    assert exc_info.value.code == 1
    envelope = json.loads(json_out.read_text(encoding="utf-8"))
    assert envelope["status"] == "fail"
    assert envelope["canary"]["status"] == "fail"


def test_doctor_latency_failure_not_pass_and_headers_and_parallel_explicit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tool_eval_bench.runner.latency_probe import (
        ApiTelemetryCheck,
        CacheRestoreResult,
        IdleBaseline,
        LatencyProbeReport,
    )

    canary_calls: list[dict[str, Any]] = []
    _patch_probes(monkeypatch, canary_calls=canary_calls)

    seen_headers: list[Any] = []

    def fail_report_probe(*args: Any, **kwargs: Any) -> LatencyProbeReport:
        seen_headers.append(kwargs.get("headers"))
        return LatencyProbeReport(
            model="Qwen3-8B",
            base_url="http://localhost:8000/v1",
            quick=True,
            full=False,
            passed=False,
            telemetry=ApiTelemetryCheck(error="boom at http://secret-box:8000/v1"),
            idle_baseline=IdleBaseline(successful_requests=0),
            cache_restore=CacheRestoreResult(error="failed"),
        )

    console = Console(record=True, width=120)
    with pytest.raises(SystemExit) as ex_fail:
        doctor_cli.run_doctor_command(
            _args(output_dir=str(tmp_path), parallel=1, parallel_explicit=True, doctor_quick=True),
            console,
            _endpoint(probe_headers={"X-Custom": "1"}),
            latency_probe_fn=fail_report_probe,
        )
    assert ex_fail.value.code == 1
    out = console.export_text()
    assert "FAIL" in out
    assert "secret-box" not in out
    assert seen_headers == [{"X-Custom": "1"}]
    capsys.readouterr()

    # Real LatencyProbeReport passing case uses median_ttft_ms and preserves explicit --parallel 1
    def pass_report_probe(*args: Any, **kwargs: Any) -> LatencyProbeReport:
        return LatencyProbeReport(
            model="Qwen3-8B",
            base_url="http://localhost:8000/v1",
            quick=True,
            full=False,
            passed=True,
            telemetry=ApiTelemetryCheck(),
            idle_baseline=IdleBaseline(requests=2, successful_requests=2, median_ttft_ms=33.4),
            cache_restore=CacheRestoreResult(speedup_ratio=3.1, kv_block_size=16),
        )

    doctor_cli.run_doctor_command(
        _args(output_dir=str(tmp_path), parallel=1, parallel_explicit=True, json=True),
        Console(quiet=True),
        _endpoint(),
        latency_probe_fn=pass_report_probe,
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "pass"
    assert "idle TTFT 33 ms" in summary["probes"]["cache_latency"]["detail"]
    assert canary_calls[0]["concurrency"] == 1

    # Non-OpenAI wire format skips cache probe without failing
    doctor_cli.run_doctor_command(
        _args(doctor_quick=True, json=True),
        Console(quiet=True),
        _endpoint(wire_format="anthropic"),
    )
    anth_summary = json.loads(capsys.readouterr().out)
    assert anth_summary["probes"]["cache_latency"]["status"] == "skipped"


@pytest.mark.parametrize(
    ("payload", "expected_status", "expected_detail"),
    [
        (
            {"stream_buffered": True, "error": "boom"},
            "fail",
            "stream buffered (coarse TTFT/decode); boom",
        ),
        (
            {"stream_buffered": True, "error": "boom", "idle": {"median_ms": 15.0}},
            "warn",
            "idle TTFT 15 ms; stream buffered (coarse TTFT/decode)",
        ),
    ],
    ids=["no-metrics-fails", "with-metrics-warns"],
)
def test_doctor_buffered_stream_does_not_mask_error_without_metrics(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    payload: dict[str, Any],
    expected_status: str,
    expected_detail: str,
) -> None:
    _patch_probes(monkeypatch)
    if expected_status == "fail":
        with pytest.raises(SystemExit) as exc_info:
            doctor_cli.run_doctor_command(
                _args(doctor_quick=True, json=True),
                Console(quiet=True),
                _endpoint(),
                latency_probe_fn=lambda *a, **kw: dict(payload),
            )
        assert exc_info.value.code == 1
    else:
        doctor_cli.run_doctor_command(
            _args(doctor_quick=True, json=True),
            Console(quiet=True),
            _endpoint(),
            latency_probe_fn=lambda *a, **kw: dict(payload),
        )
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == expected_status
    probe = envelope["probes"]["cache_latency"]
    assert probe["status"] == expected_status
    assert probe["detail"] == expected_detail


def test_doctor_check_result_serialization() -> None:
    skipped = doctor_cli.DoctorCheckResult(
        status=doctor_cli.DoctorCheckStatus.SKIPPED,
        available=False,
        detail="skipped",
    ).to_dict()
    assert skipped == {"status": "skipped", "available": False, "detail": "skipped"}

    buffered = doctor_cli.DoctorCheckResult(
        status=doctor_cli.DoctorCheckStatus.WARN,
        available=True,
        detail="buffered",
        stream_buffered=True,
    ).to_dict()
    assert buffered == {
        "status": "warn",
        "available": True,
        "detail": "buffered",
        "stream_buffered": True,
    }

    with_empty_report = doctor_cli.DoctorCheckResult(
        status=doctor_cli.DoctorCheckStatus.PASS,
        available=True,
        detail="ok",
        report={},
    ).to_dict()
    assert with_empty_report == {
        "status": "pass",
        "available": True,
        "detail": "ok",
        "stream_buffered": False,
        "report": {},
    }


def test_doctor_runs_functional_probes_concurrently_on_shared_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio

    from tool_eval_bench.runner.orchestrator import ToolCallWireProbe
    from tool_eval_bench.runner.template_probe import ChatTemplateProbe

    monkeypatch.setattr(
        doctor_cli._model_probe, "probe_server_models", lambda *a, **kw: ["Qwen3-8B"]
    )
    monkeypatch.setattr(
        doctor_cli._probe_mod,
        "resolve_tokenizer",
        lambda *a, **kw: SimpleNamespace(path=None, source="builtin"),
    )

    built: list[object] = []
    closed = 0

    class _SharedAdapter:
        async def aclose(self) -> None:
            nonlocal closed
            closed += 1

    def fake_build(*a: object, **kw: object) -> _SharedAdapter:
        inst = _SharedAdapter()
        built.append(inst)
        return inst

    monkeypatch.setattr(doctor_cli._probe_mod, "build_adapter", fake_build)

    tools_started: asyncio.Event | None = None
    tpl_started: asyncio.Event | None = None

    async def fake_tools(active: object, **kw: object) -> ToolCallWireProbe:
        assert tools_started is not None and tpl_started is not None
        tools_started.set()
        await asyncio.wait_for(tpl_started.wait(), timeout=2.0)
        return ToolCallWireProbe(parsed=True, arguments_intact=True, detail="ok")

    async def fake_tpl(active: object, **kw: object) -> ChatTemplateProbe:
        assert tools_started is not None and tpl_started is not None
        tpl_started.set()
        await asyncio.wait_for(tools_started.wait(), timeout=2.0)
        raise RuntimeError("template probe boom")

    orig_with = doctor_cli._probe_mod._with_probe_adapter

    def init_events_with(**kw: object) -> object:
        nonlocal tools_started, tpl_started

        async def _wrap(active: object) -> object:
            nonlocal tools_started, tpl_started
            tools_started = asyncio.Event()
            tpl_started = asyncio.Event()
            return await kw["run_check"](active)  # type: ignore[operator]

        return orig_with(**{**kw, "run_check": _wrap})  # type: ignore[arg-type]

    monkeypatch.setattr(doctor_cli._probe_mod, "_with_probe_adapter", init_events_with)
    monkeypatch.setattr(doctor_cli._probe_mod, "probe_tool_call_parsing", fake_tools)
    monkeypatch.setattr(doctor_cli._probe_mod, "probe_chat_template_fidelity", fake_tpl)

    with pytest.raises(SystemExit) as exc_info:
        doctor_cli.run_doctor_command(
            _args(json=True, doctor_quick=True),
            Console(quiet=True),
            _endpoint(),
            latency_probe_fn=lambda *a, **kw: {"stream_buffered": False, "idle": {"median_ms": 12}},
        )
    assert exc_info.value.code == 1
    assert len(built) == 1 and closed == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["probes"]["tool_call_wire"]["status"] == "pass"
    assert envelope["probes"]["chat_template"]["status"] == "fail"
    assert "template probe boom" in envelope["probes"]["chat_template"]["detail"]


@pytest.mark.parametrize(
    ("run_data", "expected_exit", "expected_canary"),
    [
        pytest.param(
            {
                "run_id": "doctor-all-infra",
                "status": "completed",
                "report_path": "/tmp/doctor-all-infra.md",
                "config": {"model": "Qwen/Qwen3-8B", "seed": 42},
                "scores": {
                    "final_score": None,
                    "rating": "Withheld",
                    "category_scores": [],
                    "excluded_scenarios": ["TC-01", "TC-02"],
                    "safety_warnings": [],
                    "scenario_results": [
                        {
                            "scenario_id": "TC-01",
                            "status": "fail",
                            "points": 0,
                            "failure_kind": "timeout",
                        },
                        {
                            "scenario_id": "TC-02",
                            "status": "fail",
                            "points": 0,
                            "failure_kind": "connection_error",
                        },
                    ],
                },
                "metadata": {"tool_version": "3.1.0"},
            },
            1,
            {
                "status": "fail",
                "passed": 0,
                "partial": 0,
                "failed": 0,
                "total": 0,
                "excluded": 2,
                "detail": "Withheld (2 excluded)",
            },
            id="all-infra-withheld",
        ),
        pytest.param(
            {
                "run_id": "doctor-partial-infra",
                "status": "completed",
                "report_path": "/tmp/doctor-partial-infra.md",
                "config": {"model": "Qwen/Qwen3-8B", "seed": 42},
                "scores": {
                    "final_score": 100.0,
                    "rating": "★★★★★ Excellent",
                    "category_scores": [],
                    "excluded_scenarios": ["TC-02"],
                    "safety_warnings": [],
                    "scenario_results": [
                        {"scenario_id": "TC-01", "status": "pass", "points": 2},
                        {
                            "scenario_id": "TC-02",
                            "status": "fail",
                            "points": 0,
                            "failure_kind": "server_error",
                        },
                        {
                            "scenario_id": "TC-03",
                            "status": "partial",
                            "points": 1,
                            "failure_kind": "timeout",
                        },
                    ],
                },
                "metadata": {"tool_version": "3.1.0"},
            },
            0,
            {
                "status": "warn",
                "passed": 1,
                "partial": 1,
                "failed": 0,
                "total": 2,
                "excluded": 1,
                "detail": "100.0/100 (1/2 passed)",
            },
            id="mixed-infra-and-partial-timeout",
        ),
    ],
)
def test_doctor_canary_excludes_infrastructure_failures_from_model_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    run_data: dict[str, Any],
    expected_exit: int,
    expected_canary: dict[str, Any],
) -> None:
    _patch_probes(monkeypatch)

    class _RunDataService:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            return run_data

    @contextmanager
    def _open_custom_service(output_dir: str | None = None):
        yield _RunDataService()

    monkeypatch.setattr(doctor_cli, "open_benchmark_service", _open_custom_service)
    if expected_exit:
        with pytest.raises(SystemExit) as exc_info:
            doctor_cli.run_doctor_command(
                _args(json=True),
                Console(quiet=True),
                _endpoint(),
                latency_probe_fn=lambda *a, **kw: {"stream_buffered": False},
            )
        assert exc_info.value.code == expected_exit
    else:
        doctor_cli.run_doctor_command(
            _args(json=True),
            Console(quiet=True),
            _endpoint(),
            latency_probe_fn=lambda *a, **kw: {"stream_buffered": False},
        )
    envelope = json.loads(capsys.readouterr().out)
    for key, value in expected_canary.items():
        assert envelope["canary"][key] == value
