"""Tests for context pressure budgeting, probing, calibration, and sweep execution."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from rich.console import Console

from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    Category,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioReportMetadata,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.runner.context_pressure import (
    MIN_FILL_TOKENS,
    RESERVED_FOR_OUTPUT,
    RESERVED_FOR_SCENARIO,
    TOKENS_PER_FILLER_CHUNK,
    CalibrationResult,
    ContextPressureConfig,
    KvCapacityInfo,
    PressureSizingMode,
    build_pressure_messages,
    calibrate_pressure_messages,
    calibrate_pressure_messages_result,
    compute_fill_budget,
    detect_context_size,
    detect_kv_capacity,
    prepare_context_pressure,
    reported_context_window,
    validate_pressure_fill,
    validate_sweep_budget,
)


def _unused_client_factory(**_kw: object) -> AsyncMock:
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _cp_mock_client(
    *,
    models_json: dict | None = None,
    metrics_text: str | None = None,
    metrics_status: int = 200,
    error: Exception | None = None,
) -> AsyncMock:
    inst = _unused_client_factory()
    if error is not None:
        inst.models = AsyncMock(side_effect=error)
        inst.metrics = AsyncMock(side_effect=error)
    else:
        resp = MagicMock(status_code=metrics_status)
        if models_json is not None:
            resp.json.return_value = models_json
        if metrics_text is not None:
            resp.text = metrics_text
        inst.models = AsyncMock(return_value=resp)
        inst.metrics = AsyncMock(return_value=resp)
    return inst


def _dummy_scenario() -> ScenarioDefinition:
    return ScenarioDefinition(
        id="TC-01",
        title="Test",
        category=Category.A,
        user_message="test",
        description="test",
        handle_tool_call=lambda s, c: {},
        evaluate=lambda s: ScenarioEvaluation(status=ScenarioStatus.PASS, points=2, summary="ok"),
    )


def _dummy_summary(*statuses: str) -> ModelScoreSummary:
    results = [
        ScenarioResult(
            scenario_id=f"TC-{i + 1:02d}",
            status=ScenarioStatus(st),
            points=2 if st == "pass" else (1 if st == "partial" else 0),
            summary="ok",
        )
        for i, st in enumerate(statuses)
    ]
    pts = sum(r.points for r in results)
    return ModelScoreSummary(
        scenario_results=results,
        total_points=pts,
        max_points=len(results) * 2,
        final_score=pts / (len(results) * 2) * 100,
        rating="test",
        category_scores=[],
        safety_warnings=[],
        total_tokens=0,
    )


def _sweep_args(
    tmp_path: Any,
    *,
    steps: int = 2,
    system_prompt: str | None = None,
    context_size: int | None = 32768,
) -> argparse.Namespace:
    return argparse.Namespace(
        context_pressure_sweep="0.5-1.0",
        sweep_steps=steps,
        scenarios=["TC-01"],
        short=False,
        categories=None,
        context_size=context_size,
        redact_url=False,
        seed=None,
        system_prompt=system_prompt,
        output_dir=str(tmp_path),
        timeout=60.0,
    )


def _run_ctx(engine_name: str | None, window: int | None, **extra: Any) -> RunContext:
    return RunContext(
        tool_version="1.2.3",
        git_sha="abc1234",
        hostname="bench-host",
        platform_info="linux",
        python_version="3.13",
        model="gemma4",
        backend="vllm",
        base_url="http://test/v1",
        engine_name=engine_name,
        max_model_len=window,
        **extra,
    )


def test_compute_fill_budget_and_summary_contracts() -> None:
    avail = 32768 - RESERVED_FOR_OUTPUT - RESERVED_FOR_SCENARIO
    chunk = 2048 + 20
    assert compute_fill_budget(32768, 0.75) == (int(avail * 0.75) // chunk) * chunk
    assert compute_fill_budget(32768, 0.0) == compute_fill_budget(32768, -0.5) == 0
    assert (
        compute_fill_budget(32768, 1.0)
        == compute_fill_budget(32768, 1.5)
        == (avail // chunk) * chunk
    )
    assert compute_fill_budget(4000, 0.75) == 0 and compute_fill_budget(131072, 0.75) > 80000

    f30, f35 = compute_fill_budget(260000, 0.30), compute_fill_budget(260000, 0.3538)
    assert f30 % chunk == 0 and f35 % chunk == 0 and f35 >= f30
    budgets = [compute_fill_budget(260000, i / 100) for i in range(100)]
    assert budgets == sorted(budgets)

    s = ContextPressureConfig(ratio=0.75, fill_tokens=20000, detected_context=32768).summary()
    assert "75%" in s and "20K" in s and "32K" in s
    assert "0%" in ContextPressureConfig(ratio=0.0, fill_tokens=0, detected_context=8192).summary()

    full_cfg = ContextPressureConfig(ratio=1.0, fill_tokens=16544, detected_context=35000)
    assert "available fill budget" in full_cfg.summary().lower()
    b = full_cfg.budget_breakdown(tool_tokens=5000)
    assert (b["fill_tokens"], b["tool_tokens"], b["output_tokens"]) == (
        16544,
        5000,
        RESERVED_FOR_OUTPUT,
    )
    assert b["scenario_budget_tokens"] == 35000 - 16544 - RESERVED_FOR_OUTPUT
    assert b["remaining_headroom_tokens"] == 35000 - 16544 - RESERVED_FOR_OUTPUT - 5000


def test_build_pressure_messages_contracts() -> None:
    assert (
        build_pressure_messages(
            ContextPressureConfig(ratio=0.0, fill_tokens=0, detected_context=32768)
        )
        == []
    )
    assert (
        build_pressure_messages(
            ContextPressureConfig(ratio=0.01, fill_tokens=30, detected_context=32768)
        )
        == []
    )
    assert (
        len(
            build_pressure_messages(
                ContextPressureConfig(ratio=0.1, fill_tokens=200, detected_context=32768)
            )
        )
        == 2
    )

    cfg = ContextPressureConfig(ratio=0.75, fill_tokens=10000, detected_context=32768)
    reported: list[int] = []
    msgs = build_pressure_messages(cfg, on_chunk=reported.append)
    assert (
        len(msgs) > 0 and len(msgs) % 2 == 0 and "background context" in msgs[0]["content"].lower()
    )
    assert all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs))
    users = [m["content"] for m in msgs if m["role"] == "user"]
    assert all(len(u) > 200 for u in users) and all(
        len(m["content"]) < 200 for m in msgs if m["role"] == "assistant"
    )
    assert (
        all(reported[i] > reported[i - 1] for i in range(1, len(reported)))
        and reported[-1] <= cfg.fill_tokens + 500
    )
    assert len(users) >= 3 and all(
        users[i][:200] != users[i - 1][:200] for i in range(2, len(users))
    )
    assert any(
        p in " ".join(users) for p in ("ref #", "ticket SRE-", "[v", "node ", "batch ", "[id:")
    )

    cfg5 = ContextPressureConfig(ratio=0.5, fill_tokens=5000, detected_context=32768)
    cfg8 = ContextPressureConfig(ratio=0.5, fill_tokens=8000, detected_context=32768)
    m_a, m_b = build_pressure_messages(cfg5), build_pressure_messages(cfg5)
    assert any(
        a["content"] != b["content"] for a, b in zip(m_a, m_b, strict=False) if a["role"] == "user"
    )
    s1, s2 = build_pressure_messages(cfg5, seed=42), build_pressure_messages(cfg5, seed=42)
    assert [m["content"] for m in s1] == [m["content"] for m in s2]
    assert any(
        a["content"] != b["content"]
        for a, b in zip(s1, build_pressure_messages(cfg5, seed=99), strict=False)
        if a["role"] == "user"
    )
    assert s1[0]["content"][:40] != build_pressure_messages(cfg8, seed=42)[0]["content"][:40]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "model", "payload", "err", "expected"),
    [
        (
            "http://localhost:8080",
            "test-model",
            {"data": [{"id": "test-model", "max_model_len": 32768, "root": "test-model"}]},
            None,
            32768,
        ),
        (
            "http://localhost:4000",
            "gpt-4o",
            {"data": [{"id": "gpt-4o", "context_window": 128000}]},
            None,
            128000,
        ),
        ("http://localhost:8080", "test-model", {"data": [{"id": "test-model"}]}, None, None),
        ("http://localhost:8080", "test-model", None, ConnectionError("refused"), None),
    ],
)
async def test_detect_context_size_variants(
    url: str, model: str, payload: dict | None, err: Exception | None, expected: int | None
) -> None:
    inst = _cp_mock_client(models_json=payload, error=err)
    with patch(
        "tool_eval_bench.runner.context_pressure.HTTPMeasurementClient",
        create=True,
        return_value=inst,
    ):
        assert await detect_context_size(url, model, client_factory=lambda **_kw: inst) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metrics_text", "status", "err", "metrics_url", "exp_cap", "exp_hybrid", "exp_blocks"),
    [
        (
            'vllm:cache_config_info{block_size="16",engine="0",num_gpu_blocks="7338",num_cpu_blocks="None"} 1.0\n',
            200,
            None,
            None,
            7338 * 16,
            False,
            (7338, 16),
        ),
        (
            'vllm:cache_config_info{num_gpu_blocks="5000",block_size="32",engine="0"} 1.0\n',
            200,
            None,
            None,
            5000 * 32,
            None,
            None,
        ),
        (
            'http_requests_total{handler="/v1/chat/completions"} 100.0\n',
            200,
            None,
            None,
            None,
            None,
            None,
        ),
        (None, 200, ConnectionError("refused"), None, None, None, None),
        (None, 404, None, None, None, None, None),
        (
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="4096",engine="0"} 1.0\n',
            200,
            None,
            "http://other-host:9090/metrics",
            4096 * 16,
            None,
            None,
        ),
        (
            'vllm:cache_config_info{block_size="16",engine="0",mamba_cache_mode="align",mamba_ssm_cache_dtype="float32",num_gpu_blocks="1997",num_cpu_blocks="None"} 1.0\n',
            200,
            None,
            None,
            1997 * 16,
            True,
            None,
        ),
        (
            'vllm:cache_config_info{block_size="16",engine="0",mamba_cache_mode="none",num_gpu_blocks="7338",num_cpu_blocks="None"} 1.0\n',
            200,
            None,
            None,
            7338 * 16,
            False,
            None,
        ),
    ],
)
async def test_detect_kv_capacity_variants(
    metrics_text: str | None,
    status: int,
    err: Exception | None,
    metrics_url: str | None,
    exp_cap: int | None,
    exp_hybrid: bool | None,
    exp_blocks: tuple[int, int] | None,
) -> None:
    inst = _cp_mock_client(metrics_text=metrics_text, metrics_status=status, error=err)
    with patch(
        "tool_eval_bench.runner.context_pressure.HTTPMeasurementClient",
        create=True,
        return_value=inst,
    ):
        res = await detect_kv_capacity(
            "http://localhost:8080", metrics_url=metrics_url, client_factory=lambda **_kw: inst
        )
    if exp_cap is None:
        assert res is None
    else:
        assert res is not None and res.capacity == exp_cap
        if exp_hybrid is not None:
            assert res.is_hybrid is exp_hybrid
        if exp_blocks is not None:
            assert (res.num_blocks, res.block_size) == exp_blocks
        if metrics_url:
            assert inst.metrics.call_args.kwargs["metrics_url"] == metrics_url


@pytest.mark.asyncio
async def test_prepare_context_pressure_contracts() -> None:
    def prep(**kw: Any) -> Any:
        return prepare_context_pressure(
            "http://localhost:8080", "test-model", None, client_factory=_unused_client_factory, **kw
        )

    cfg = await prep(ratio=0.75, context_size_override=32768)
    assert cfg.detected_context == 32768 and cfg.ratio == 0.75 and cfg.fill_tokens > 0

    with patch("tool_eval_bench.runner.context_pressure.detect_context_size", return_value=None):
        with pytest.raises(ValueError, match="auto-detect"):
            await prep(ratio=0.75)

    avail = 262_144 - RESERVED_FOR_OUTPUT - RESERVED_FOR_SCENARIO
    cfg_exact = await prep(ratio=0.0, context_size_override=262_144, fill_tokens=140_000)
    assert (
        cfg_exact.fill_tokens == cfg_exact.fill_tokens_requested == 140_000
        and cfg_exact.ratio == round(140_000 / avail, 4)
    )
    assert cfg_exact.summary().startswith("~137K tokens prefilled in 256K context")

    avail_128 = 131_072 - RESERVED_FOR_OUTPUT - RESERVED_FOR_SCENARIO
    with pytest.raises(ValueError, match=f"at most {avail_128:,} can be filled"):
        await prep(ratio=0.0, context_size_override=131_072, fill_tokens=avail_128 + 1)

    for det_ctx, kv_info, ratio, exp_ctx in (
        (
            262144,
            KvCapacityInfo(capacity=117408, num_blocks=7338, block_size=16, is_hybrid=False),
            0.9,
            117408,
        ),
        (
            32768,
            KvCapacityInfo(capacity=117408, num_blocks=7338, block_size=16, is_hybrid=False),
            0.75,
            32768,
        ),
        (
            262144,
            KvCapacityInfo(capacity=31952, num_blocks=1997, block_size=16, is_hybrid=True),
            1.0,
            262144,
        ),
        (262144, None, 0.9, 262144),
    ):
        with (
            patch(
                "tool_eval_bench.runner.context_pressure.detect_context_size", return_value=det_ctx
            ),
            patch(
                "tool_eval_bench.runner.context_pressure.detect_kv_capacity", return_value=kv_info
            ),
        ):
            out = await prep(ratio=ratio)
            assert out.detected_context == exp_ctx and out.fill_tokens == compute_fill_budget(
                exp_ctx, ratio
            )

    with patch("tool_eval_bench.runner.context_pressure.detect_kv_capacity") as mock_kv:
        assert (await prep(ratio=0.9, context_size_override=32768)).detected_context == 32768
        mock_kv.assert_not_called()


def test_orchestrator_initial_messages_pressure_integration() -> None:
    from tool_eval_bench.runner.orchestrator import _initial_messages

    assert [m["role"] for m in _initial_messages("What's the weather?")] == ["system", "user"]
    pressure = [
        {"role": "user", "content": "chunk_1"},
        {"role": "assistant", "content": "ack_1"},
        {"role": "user", "content": "chunk_2"},
        {"role": "assistant", "content": "ack_2"},
    ]
    msgs = _initial_messages("Real question", context_pressure_messages=pressure)
    assert [m["content"] for m in msgs[1:]] == [
        "chunk_1",
        "ack_1",
        "chunk_2",
        "ack_2",
        "Real question",
    ]
    msgs[1]["content"] = "edited"
    assert pressure[0]["content"] == "chunk_1"
    a, b = (
        _initial_messages("Question A", context_pressure_messages=pressure),
        _initial_messages("Question B", context_pressure_messages=pressure),
    )
    assert a[:-1] == b[:-1] and a[-1] != b[-1]


@pytest.mark.asyncio
async def test_calibrate_pressure_messages_contracts() -> None:
    def make_msgs(pairs: int = 3, content_len: int = 2000) -> list[dict]:
        return [
            m
            for _ in range(pairs)
            for m in (
                {"role": "user", "content": "x" * content_len},
                {"role": "assistant", "content": "Understood."},
            )
        ]

    def cal(msgs: Any, target: int, **kw: Any) -> Any:
        return calibrate_pressure_messages(
            msgs, target, "http://localhost", "model", client_factory=_unused_client_factory, **kw
        )

    assert await cal([], 1000) == ([], 0)
    assert (await cal(make_msgs(1), 0))[1] == 0

    with patch("tool_eval_bench.runner.context_pressure.count_messages_tokens", return_value=None):
        res, actual = await cal(make_msgs(2, 1000), 5000)
        assert len(res) == 4 and actual > 0
    with patch("tool_eval_bench.runner.context_pressure.count_messages_tokens", return_value=5050):
        m_tol = make_msgs(2, 1000)
        orig = m_tol[2]["content"]
        res, actual = await cal(m_tol, 5000)
        assert actual == 5050 and res[2]["content"] == orig
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens", side_effect=[6000, 5100]
    ):
        m_over = make_msgs(3, 2000)
        orig_len = len(m_over[-2]["content"])
        res, _ = await cal(m_over, 5000)
        assert len(res) == 6 and len(res[-2]["content"]) < orig_len
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens", side_effect=[5000, 200]
    ):
        res, _ = await cal(make_msgs(2, 2000), 100)
        assert (
            len(res) == 4
            and len(next(m for m in reversed(res) if m["role"] == "user")["content"]) == 100
        )
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens", side_effect=[5000, 7900]
    ):
        m_under = make_msgs(2, 1000)
        orig_under = len(m_under[2]["content"])
        res, _ = await cal(m_under, 8000)
        assert len(res) == 4 and len(res[2]["content"]) > orig_under
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        side_effect=[5000, 7900, 5000, 7900],
    ):
        ra, _ = await cal(make_msgs(2, 1000), 8000, seed=42)
        rb, _ = await cal(make_msgs(2, 1000), 8000, seed=42)
        assert ra[2]["content"] == rb[2]["content"]
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        side_effect=[5000, 7900, 5000, 7900],
    ):
        ua, _ = await cal(make_msgs(2, 1000), 8000)
        ub, _ = await cal(make_msgs(2, 1000), 8000)
        assert ua[2]["content"] != ub[2]["content"]


@pytest.mark.asyncio
async def test_run_scenario_delivers_pressure_messages() -> None:
    from scenario_replay import ScriptedAdapter

    from tool_eval_bench.domain.adapters import ChatCompletionResult
    from tool_eval_bench.runner.orchestrator import run_scenario

    adapter = ScriptedAdapter(
        [ChatCompletionResult(content="It's 22C in Berlin.")], snapshot_messages=True
    )
    pressure = [
        {"role": "user", "content": "Background filler " * 100},
        {"role": "assistant", "content": "Understood."},
    ]
    res = await run_scenario(
        adapter,
        model="test",
        base_url="http://localhost:8080",
        api_key=None,
        scenario=_dummy_scenario(),
        context_pressure_messages=pressure,
    )
    assert res.status == ScenarioStatus.PASS
    msgs = adapter.requests[0]["messages"]
    assert (
        [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
        and "Background filler" in msgs[1]["content"]
        and msgs[-1]["content"] == "test"
    )


def test_sweep_range_parsing_contracts() -> None:
    from tool_eval_bench.cli.bench import _parse_sweep_range

    assert (
        _parse_sweep_range("0.5-1.0") == (0.5, 1.0)
        and _parse_sweep_range("0.9-1.0") == (0.9, 1.0)
        and _parse_sweep_range("0.5-1.5") == (0.5, 1.0)
    )
    for bad, msg in (
        ("0.5", "Invalid sweep range"),
        ("0.5-0.5", "must be less than"),
        ("0.8-0.5", "must be less than"),
        ("abc-def", "must be numbers"),
    ):
        with pytest.raises(ValueError, match=msg):
            _parse_sweep_range(bad)
    s, e = _parse_sweep_range("0.9-1.0")
    levels = [round(s + i * (e - s) / 10, 4) for i in range(11)]
    assert (
        len(levels) == 11
        and levels[0] == 0.9
        and levels[-1] == 1.0
        and all(abs(levels[i] - levels[i - 1] - 0.01) < 0.001 for i in range(1, 11))
    )


class TestPressureSweepIntegration:
    def _run_sweep(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Any,
        *,
        system_prompt: str | None = None,
        run_context: Any = None,
        label: str | None = None,
    ) -> tuple[AsyncMock, list[dict[str, Any]]]:
        from tool_eval_bench.adapters import factory
        from tool_eval_bench.application import run_queries
        from tool_eval_bench.cli import pressure
        from tool_eval_bench.cli.pressure import run_pressure_sweep
        from tool_eval_bench.runner import context_pressure, orchestrator

        runner = AsyncMock(return_value=_dummy_summary("pass"))
        monkeypatch.setattr(orchestrator, "run_all_scenarios", runner)
        monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: AsyncMock())
        monkeypatch.setattr(
            context_pressure,
            "calibrate_pressure_messages",
            AsyncMock(side_effect=lambda msgs, *a, **k: (msgs, 0)),
        )
        persisted: list[dict[str, Any]] = []
        monkeypatch.setattr(pressure, "resolve_scenarios", lambda _a: [_dummy_scenario()])
        monkeypatch.setattr(run_queries, "persist_run", persisted.append)
        run_pressure_sweep(
            Console(file=io.StringIO(), force_terminal=False),
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path, system_prompt=system_prompt),
            label=label,
            run_context=run_context,
        )
        return runner, persisted

    def test_sweep_system_prompt_and_run_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner, persisted = self._run_sweep(monkeypatch, tmp_path, system_prompt="SWEEP-MARKER")
        assert runner.await_count == 2 and [
            c.kwargs.get("system_prompt") for c in runner.await_args_list
        ] == ["SWEEP-MARKER", "SWEEP-MARKER"]
        assert persisted[0]["config"]["system_prompt"] == "SWEEP-MARKER"

        _, no_sp = self._run_sweep(monkeypatch, tmp_path, system_prompt=None)
        assert "system_prompt" not in no_sp[0]["config"]

        ctx = _run_ctx(
            "vLLM",
            32768,
            engine_version="0.11.0",
            quantization="fp8",
            slot_count=4,
            thinking_enabled=False,
        )
        _, with_ctx = self._run_sweep(monkeypatch, tmp_path, run_context=ctx, label="nightly")
        md = with_ctx[0]["metadata"]
        assert (
            md["engine_name"],
            md["engine_version"],
            md["max_model_len"],
            md["quantization"],
            md["slot_count"],
            md["thinking_enabled"],
            md["label"],
        ) == ("vLLM", "0.11.0", 32768, "fp8", 4, False, "nightly")
        assert (
            with_ctx[0]["config"]["config_fingerprint"] != no_sp[0]["config"]["config_fingerprint"]
        )

    def test_sweep_adapter_lifecycle_closes_on_error_interrupt_and_non_closable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tool_eval_bench.adapters import factory
        from tool_eval_bench.application import run_queries
        from tool_eval_bench.cli import pressure
        from tool_eval_bench.runner import context_pressure, orchestrator

        monkeypatch.setattr(
            context_pressure,
            "calibrate_pressure_messages",
            AsyncMock(side_effect=lambda msgs, *a, **k: (msgs, 0)),
        )
        monkeypatch.setattr(pressure, "resolve_scenarios", lambda _a: [_dummy_scenario()])
        monkeypatch.setattr(run_queries, "persist_run", lambda _run: None)

        # Case 1: level raises a runtime error -> recorded as level error, adapter closed once.
        adapter_err = AsyncMock()
        monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: adapter_err)
        monkeypatch.setattr(
            orchestrator,
            "run_all_scenarios",
            AsyncMock(side_effect=[_dummy_summary("pass"), RuntimeError("level failed")]),
        )
        pressure.run_pressure_sweep(
            Console(file=io.StringIO(), force_terminal=False),
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path / "err", steps=2),
        )
        adapter_err.aclose.assert_awaited_once_with()

        # Case 2: KeyboardInterrupt mid-sweep -> finally block still closes adapter.
        adapter_int = AsyncMock()
        monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: adapter_int)
        monkeypatch.setattr(
            orchestrator,
            "run_all_scenarios",
            AsyncMock(side_effect=[_dummy_summary("pass"), KeyboardInterrupt()]),
        )
        pressure.run_pressure_sweep(
            Console(file=io.StringIO(), force_terminal=False),
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path / "int", steps=2),
        )
        adapter_int.aclose.assert_awaited_once_with()

        # Case 3: adapter without aclose() completes without AttributeError.
        monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())
        monkeypatch.setattr(
            orchestrator, "run_all_scenarios", AsyncMock(return_value=_dummy_summary("pass"))
        )
        pressure.run_pressure_sweep(
            Console(file=io.StringIO(), force_terminal=False),
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path / "obj", steps=2),
        )

    def test_public_budget_validation_helpers(self) -> None:
        min_sweep_ctx = RESERVED_FOR_OUTPUT + RESERVED_FOR_SCENARIO + TOKENS_PER_FILLER_CHUNK
        assert validate_sweep_budget(min_sweep_ctx, 1.0) == TOKENS_PER_FILLER_CHUNK
        with pytest.raises(ValueError, match="less than one 2,048-token filler chunk"):
            validate_sweep_budget(min_sweep_ctx - 1, 1.0)

        # Zero fill on requested pressure -> reserved-context error.
        zero_cfg = ContextPressureConfig(ratio=0.5, fill_tokens=0, detected_context=8192)
        with pytest.raises(ValueError, match="--context-pressure 0.5 gives no filler"):
            validate_pressure_fill(zero_cfg, ratio=0.5)

        # Sub-minimum positive fill -> minimum chunk size error.
        tiny_cfg = ContextPressureConfig(
            ratio=0.01, fill_tokens=MIN_FILL_TOKENS - 1, detected_context=32768
        )
        with pytest.raises(ValueError, match=f"minimum chunk size \\({MIN_FILL_TOKENS} tokens\\)"):
            validate_pressure_fill(tiny_cfg, ratio=0.01)

        # Zero ratio with zero fill is valid.
        validate_pressure_fill(
            ContextPressureConfig(ratio=0.0, fill_tokens=0, detected_context=8192), ratio=0.0
        )

    @patch("tool_eval_bench.cli.pressure.resolve_scenarios")
    def test_sweep_runs_all_and_early_stops(
        self,
        mock_resolve: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import asyncio

        from tool_eval_bench.adapters import factory
        from tool_eval_bench.cli import pressure
        from tool_eval_bench.cli.bench import _redact_url
        from tool_eval_bench.cli.pressure import run_pressure_sweep
        from tool_eval_bench.runner import context_pressure, orchestrator

        monkeypatch.chdir(tmp_path)
        mock_resolve.return_value = [_dummy_scenario()]
        monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: AsyncMock())
        monkeypatch.setattr(
            context_pressure,
            "calibrate_pressure_messages",
            AsyncMock(side_effect=lambda msgs, *a, **k: (msgs, 0)),
        )
        real_run = asyncio.run
        run_calls = 0

        def counting_run(coro: Any) -> Any:
            nonlocal run_calls
            run_calls += 1
            return real_run(coro)

        monkeypatch.setattr(pressure.asyncio, "run", counting_run)
        runner = AsyncMock(return_value=_dummy_summary("pass"))
        monkeypatch.setattr(orchestrator, "run_all_scenarios", runner)
        con = Console(file=io.StringIO(), force_terminal=False)
        run_pressure_sweep(
            con,
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path, steps=3),
        )
        assert run_calls == 1
        assert runner.await_count == 3

        run_calls = 0
        runner = AsyncMock(
            side_effect=[_dummy_summary("pass"), _dummy_summary("fail"), _dummy_summary("fail")]
        )
        monkeypatch.setattr(orchestrator, "run_all_scenarios", runner)
        run_pressure_sweep(
            con,
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path, steps=4),
        )
        assert run_calls == 1
        assert runner.await_count == 3

        redacted = _redact_url("http://192.168.10.5:8080")
        assert "192.168" not in redacted and "***" in redacted and "8080" in redacted

    def test_sweep_reuses_client_adapter_and_caches_failing_tokenize(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tool_eval_bench.adapters import factory
        from tool_eval_bench.application import run_queries
        from tool_eval_bench.cli import pressure
        from tool_eval_bench.runner import orchestrator

        client_opens = 0
        tokenize_calls = 0

        class _FailingTokenizeClient:
            def __init__(self, **_kwargs: Any) -> None:
                nonlocal client_opens
                client_opens += 1

            async def __aenter__(self) -> _FailingTokenizeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def tokenize(self, *, model: str, text: str) -> Any:
                nonlocal tokenize_calls
                tokenize_calls += 1
                raise httpx.ConnectError("no tokenize endpoint")

        adapter = AsyncMock()
        adapter_builds = 0

        def build_once(*_a: Any, **_k: Any) -> AsyncMock:
            nonlocal adapter_builds
            adapter_builds += 1
            return adapter

        runner = AsyncMock(return_value=_dummy_summary("pass"))
        persisted: list[dict[str, Any]] = []
        monkeypatch.setattr(pressure, "HTTPMeasurementClient", _FailingTokenizeClient)
        monkeypatch.setattr(factory, "build_adapter", build_once)
        monkeypatch.setattr(orchestrator, "run_all_scenarios", runner)
        monkeypatch.setattr(pressure, "resolve_scenarios", lambda _a: [_dummy_scenario()])
        monkeypatch.setattr(run_queries, "persist_run", persisted.append)

        pressure.run_pressure_sweep(
            Console(file=io.StringIO(), force_terminal=False),
            "test-model",
            "test-model",
            "vllm",
            "http://localhost:8080",
            None,
            _sweep_args(tmp_path, steps=3),
        )
        assert client_opens == 1
        assert adapter_builds == 1
        adapter.aclose.assert_awaited_once_with()
        assert tokenize_calls == 1
        assert runner.await_count == 3
        assert all(lv["fill_tokens_estimated"] for lv in persisted[0]["scores"]["level_results"])


@pytest.mark.asyncio
async def test_context_pressure_zero_available_and_negative_fill_tokens() -> None:
    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient

    exact_reserved = RESERVED_FOR_OUTPUT + RESERVED_FOR_SCENARIO
    cfg = await prepare_context_pressure(
        "http://localhost:8000",
        "m",
        None,
        0.5,
        context_size_override=exact_reserved,
        client_factory=HTTPMeasurementClient,
        fill_tokens=0,
    )
    assert cfg.ratio == 0.0 and cfg.fill_tokens == 0

    for ft, msg in ((-5, "non-negative"), (30, "at least 50")):
        with pytest.raises(ValueError, match=msg):
            await prepare_context_pressure(
                "http://localhost:8000",
                "m",
                None,
                0.5,
                context_size_override=32768,
                client_factory=HTTPMeasurementClient,
                fill_tokens=ft,
            )
    assert compute_fill_budget(32768, 0.0005) == 0


@pytest.mark.asyncio
async def test_calibrate_invokes_on_estimated_when_recount_fails_and_nonce_varies() -> None:
    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient

    cfg = ContextPressureConfig(ratio=0.5, context_size=8192, fill_tokens=100)
    msgs_a, msgs_b = build_pressure_messages(cfg), build_pressure_messages(cfg)
    assert msgs_a != msgs_b

    est_calls, calls = 0, 0

    async def fake_count(*_a: Any, **_k: Any) -> int | None:
        nonlocal calls
        calls += 1
        return 250 if calls == 1 else None

    with patch("tool_eval_bench.runner.context_pressure.count_messages_tokens", fake_count):
        await calibrate_pressure_messages(
            msgs_a,
            cfg.fill_tokens,
            "http://localhost:8000",
            "m",
            None,
            client_factory=HTTPMeasurementClient,
            on_estimated=lambda: globals() and None,
        )
        calls = 0

        def on_est() -> None:
            nonlocal est_calls
            est_calls += 1

        await calibrate_pressure_messages(
            msgs_a,
            cfg.fill_tokens,
            "http://localhost:8000",
            "m",
            None,
            client_factory=HTTPMeasurementClient,
            on_estimated=on_est,
        )
    assert est_calls == 1


def _run_pressure_timeout_case(
    monkeypatch: pytest.MonkeyPatch,
    calibration_offset: int,
    *extra: str,
    stored: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import sys

    from tool_eval_bench.application import service as service_mod
    from tool_eval_bench.cli import dispatch, helpers, plugin_runners, probe
    from tool_eval_bench.runner import context_pressure
    from tool_eval_bench.storage import db
    from tool_eval_bench.utils import metadata

    async def no_context(**_k: Any) -> None:
        return None

    async def calibrate(messages: Any, target: int, *_a: Any, **_k: Any) -> Any:
        return messages, target + calibration_offset

    class Repo:
        def get(self, run_id: str) -> dict[str, Any] | None:
            return stored

        def get_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
            return []

        def close(self) -> None:
            pass

    calls: list[dict[str, Any]] = []

    class Service:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {"run_id": "r", "scores": {"scenario_results": []}}

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(probe, "preflight_model_check", lambda *a, **k: None)
    monkeypatch.setattr(metadata, "collect_run_context", no_context)
    monkeypatch.setattr(plugin_runners, "run_selected_plugins", lambda *a, **k: False)
    monkeypatch.setattr(context_pressure, "calibrate_pressure_messages", calibrate)
    monkeypatch.setattr(db, "RunRepository", Repo)
    monkeypatch.setattr(service_mod, "BenchmarkService", lambda **_k: Service())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            *extra,
            "--model",
            "m",
            "--backend",
            "vllm",
            "--base-url",
            "http://localhost:8000",
            "--scenarios",
            "TC-01",
            "--context-pressure",
            "0.5",
            "--context-size",
            "32768",
            "--no-warmup",
            "--no-live",
        ],
    )
    dispatch.main()
    return calls[0]


def test_unseeded_runs_at_one_fill_target_get_one_timeout_and_resume_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _run_pressure_timeout_case(monkeypatch, 11)
    second = _run_pressure_timeout_case(monkeypatch, -7)
    assert (
        first["context_pressure_config"]["fill_tokens"]
        != second["context_pressure_config"]["fill_tokens"]
    )
    assert first["timeout_seconds"] > 60.0 and first["timeout_seconds"] == second["timeout_seconds"]

    stored = {
        "status": "interrupted",
        "config": {
            "model": "m",
            "backend": "vllm",
            "timeout_seconds": first["timeout_seconds"],
            "context_pressure": first["context_pressure_config"],
        },
        "scores": {},
    }
    resumed = _run_pressure_timeout_case(monkeypatch, -7, "resume", "r", stored=stored)
    assert (
        resumed["resume_run_id"] == "r" and resumed["timeout_seconds"] == first["timeout_seconds"]
    )


def test_pressure_sweep_reports_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli import pressure
    from tool_eval_bench.cli.pressure import run_pressure_sweep
    from tool_eval_bench.runner import orchestrator

    def row(sid: str, raw: str, status: str = "pass") -> dict[str, Any]:
        return {
            "scenario_id": sid,
            "status": status,
            "points": 2 if status == "pass" else 0,
            "summary": "trace-complete result",
            "expected_behavior": "call the expected tool",
            "tool_calls_made": ["get_weather(Berlin)"],
            "raw_log": raw,
        }

    t1, t2 = (
        "turn=1 assistant tool_call=get_weather\nturn=2 tool result=sunny",
        "assistant included ``` in content\nfinal answer delivered",
    )
    from tool_eval_bench.storage.reports.mode import write_mode_report
    from tool_eval_bench.storage.reports.pressure import pressure_sweep_report

    path = write_mode_report(
        tmp_path,
        "pressure-run",
        pressure_sweep_report(
            model="Display Model",
            backend="vllm",
            server="http://redacted:8000",
            context_size=32768,
            level_results=[
                {
                    "ratio": 0.5,
                    "fill_tokens": 16000,
                    "score_pct": 100.0,
                    "scenario_results": [row("TC-01", t1)],
                },
                {
                    "ratio": 0.75,
                    "fill_tokens": 24000,
                    "score_pct": 0.0,
                    "scenario_results": [row("TC-01", t2, "fail")],
                },
            ],
            breaking_point=0.5,
            first_degradation=0.75,
            label=None,
        ),
        None,
    )
    assert path == next(tmp_path.rglob("pressure-run.md"))
    md = path.read_text(encoding="utf-8")
    assert (
        all(
            s in md for s in ("## Level 1 — 50%", "## Level 2 — 75%", t1, t2, "get_weather(Berlin)")
        )
        and md.count("### TC-01") == 2
    )

    empty_md = write_mode_report(
        tmp_path,
        "pressure-empty",
        pressure_sweep_report(
            model="Display Model",
            backend="vllm",
            server="http://redacted:8000",
            context_size=32768,
            level_results=[],
            breaking_point=None,
            first_degradation=None,
            label=None,
        ),
        None,
    ).read_text(encoding="utf-8")
    assert (
        "- **Context Window**: 32,768 tokens" in empty_md
        and "tool-eval-bench" not in empty_md
        and "## Inference Engine" not in empty_md
        and "## Environment" not in empty_md
    )

    secret_url = "http://admin:s3cretP@ss@internal-llm.corp:8000/v1?api_key=sk-super-secret"
    held = write_mode_report(
        tmp_path,
        "pressure-held",
        pressure_sweep_report(
            model="m",
            backend="vllm",
            server=secret_url,
            context_size=8192,
            level_results=[
                {
                    "ratio": 0.5,
                    "fill_tokens": 4096,
                    "score_pct": 0.0,
                    "error": f"503 from {secret_url}/chat/completions",
                    "scenario_results": [
                        {
                            "scenario_id": "HOLD-99",
                            "status": "fail",
                            "points": 0,
                            "summary": "top-secret-pack-summary",
                            "expected_behavior": "top-secret-expected",
                            "tool_calls_made": ["secret_tool"],
                            "raw_log": "top-secret-raw-trace",
                        }
                    ],
                }
            ],
            breaking_point=0.5,
            first_degradation=0.5,
            label=None,
            scenario_metadata={
                "HOLD-99": ScenarioReportMetadata(
                    "Pack Title", Category.A, difficulty=4, held_out=True
                )
            },
        ),
        None,
    ).read_text(encoding="utf-8")
    assert "HOLD-99" in held and all(
        s not in held
        for s in (
            "s3cretP@ss",
            "sk-super-secret",
            "internal-llm.corp",
            "top-secret-pack-summary",
            "top-secret-expected",
            "secret_tool",
            "top-secret-raw-trace",
        )
    )

    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(
        orchestrator, "run_all_scenarios", AsyncMock(return_value=_dummy_summary("pass"))
    )
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: AsyncMock())
    monkeypatch.setattr(pressure, "resolve_scenarios", lambda _a: [_dummy_scenario()])
    monkeypatch.setattr(run_queries, "persist_run", persisted.append)
    from tool_eval_bench.runner import context_pressure

    monkeypatch.setattr(
        context_pressure,
        "calibrate_pressure_messages",
        AsyncMock(side_effect=lambda msgs, *a, **k: (msgs, 0)),
    )
    run_pressure_sweep(
        Console(file=io.StringIO(), force_terminal=False, width=200),
        "served-model",
        "served-model",
        "vllm",
        "http://test/v1",
        None,
        _sweep_args(tmp_path),
        run_context=_run_ctx("vLLM", 32768, engine_version="0.11.0", temperature=0.7),
    )
    r_md = Path(persisted[0]["report_path"]).read_text(encoding="utf-8")
    assert (
        all(
            s in r_md
            for s in (
                "- **tool-eval-bench**: `v1.2.3 abc1234`",
                "| Engine | vLLM 0.11.0 |",
                "| Max Model Length | 32,768 |",
                "| Host | `bench-host` |",
            )
        )
        and "| Temperature |" not in r_md
    )


@pytest.mark.asyncio
async def test_overshoot_trimming_distributes_across_all_user_chunks() -> None:
    target = 10_340
    initial = build_pressure_messages(ContextPressureConfig(fill_tokens=target), seed=1)
    initial_user_lens = [len(m["content"]) for m in initial if m["role"] == "user"]

    class _DenseClient:
        async def __aenter__(self) -> _DenseClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def tokenize(self, *, model: str, text: str) -> Any:
            resp = MagicMock(json=lambda: {"count": int(len(text) / 2.5)})
            return resp

    calibrated, final_tokens = await calibrate_pressure_messages(
        initial, target, "http://x", "test", None, client_factory=lambda **_k: _DenseClient()
    )  # type: ignore[arg-type,return-value]
    assert len(calibrated) == len(initial) and all(
        a < b
        for b, a in zip(
            initial_user_lens,
            [len(m["content"]) for m in calibrated if m["role"] == "user"],
            strict=True,
        )
    )
    assert abs(final_tokens - target) <= target * 0.08


def test_unseeded_pressure_filler_varies_under_frozen_clock_and_seeded_repeats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen_ns = 1_756_000_000_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: frozen_ns)
    monkeypatch.setattr(time, "time", lambda: frozen_ns / 1e9)
    cfg = ContextPressureConfig(ratio=0.5, fill_tokens=5000, detected_context=32768)
    first = [m["content"] for m in build_pressure_messages(cfg) if m["role"] == "user"]
    second = [m["content"] for m in build_pressure_messages(cfg) if m["role"] == "user"]
    assert sum(1 for a, b in zip(first, second, strict=False) if a != b) > 0
    assert [m["content"] for m in build_pressure_messages(cfg, seed=7) if m["role"] == "user"] == [
        m["content"] for m in build_pressure_messages(cfg, seed=7) if m["role"] == "user"
    ]


_LLAMACPP_MODELS_META = {
    "object": "list",
    "data": [
        {
            "id": "gemma4",
            "object": "model",
            "owned_by": "llamacpp",
            "meta": {"n_ctx": 81920, "n_ctx_train": 131072},
        }
    ],
}
_STRATA_MODELS = {
    "object": "list",
    "data": [
        {
            "id": "gemma4",
            "object": "model",
            "status": {"value": "loaded"},
            "meta": {"n_ctx": 65536},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }
    ],
}
_STRATA_HEALTH = {
    "status": "ok",
    "max_context": 65536,
    "model": "gemma4",
    "images": False,
    "api_key": False,
    "loaded": True,
    "service": "strata",
}
_STRATA_METRICS = '# HELP vllm:kv_cache_usage_perc share\nvllm:kv_cache_usage_perc{model_name="gemma4"} 0\nstrata:engine_max_context{model_name="gemma4"} 65536\n'


class _ReportedWindowClient:
    def __init__(
        self,
        models_body: dict[str, Any] | None = None,
        *,
        models_error: Exception | None = None,
        metrics_text: str | None = None,
    ) -> None:
        self.models_body = models_body if models_body is not None else _LLAMACPP_MODELS_META
        self.models_error = models_error
        self.metrics_text = metrics_text
        self.models_calls = 0

    async def __aenter__(self) -> _ReportedWindowClient:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def models(self) -> Any:
        self.models_calls += 1
        if self.models_error is not None:
            raise self.models_error
        return httpx.Response(
            200, json=self.models_body, request=httpx.Request("GET", "http://test/v1/models")
        )

    async def metrics(self, *, metrics_url: str | None = None) -> Any:
        return (
            httpx.Response(404)
            if self.metrics_text is None
            else httpx.Response(200, text=self.metrics_text)
        )

    def factory(self, **_kw: object) -> _ReportedWindowClient:
        return self


async def _probed_window_context(
    monkeypatch: pytest.MonkeyPatch, routes: dict[str, Any], *, backend: str = "unknown"
) -> Any:
    from tool_eval_bench.utils import metadata

    real_client = httpx.AsyncClient

    def respond(request: httpx.Request) -> httpx.Response:
        body = routes.get(request.url.path)
        if body is None:
            return httpx.Response(404)
        return body if isinstance(body, httpx.Response) else httpx.Response(200, json=body)

    with monkeypatch.context() as mp:
        mp.setattr(
            metadata.httpx,
            "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
        )
        return await metadata.collect_run_context(
            model="gemma4", backend=backend, base_url="http://test/v1"
        )


@pytest.mark.asyncio
async def test_llamacpp_and_strata_reported_window_and_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def prep(client: Any, **kw: Any) -> Any:
        return prepare_context_pressure(
            "http://test/v1", "gemma4", None, ratio=0.5, client_factory=client.factory, **kw
        )

    for total_slots, n_ctx in ((1, 32768), (4, 20480)):
        rc = await _probed_window_context(
            monkeypatch,
            {
                "/v1/models": _LLAMACPP_MODELS_META,
                "/props": {
                    "default_generation_settings": {"params": {"temperature": 1.0}, "n_ctx": n_ctx},
                    "total_slots": total_slots,
                    "build_info": "b11478",
                },
            },
        )
        assert rc.engine_name == "llama.cpp" and rc.slot_count == total_slots
        cfg = await prep(_ReportedWindowClient(), reported_context=reported_context_window(rc))
        assert cfg.detected_context == n_ctx and cfg.fill_tokens == compute_fill_budget(n_ctx, 0.5)

    for bad_n_ctx in (object(), 0, -1, True, "81920"):
        settings: dict[str, Any] = {"params": {"temperature": 1.0}}
        if type(bad_n_ctx) is not object:
            settings["n_ctx"] = bad_n_ctx
        rc = await _probed_window_context(
            monkeypatch,
            {
                "/v1/models": _LLAMACPP_MODELS_META,
                "/props": {"default_generation_settings": settings, "total_slots": 2},
            },
        )
        reported = reported_context_window(rc)
        assert rc.engine_name == "llama.cpp" and reported is None
        with pytest.raises(ValueError, match="--context-size"):
            await prep(_ReportedWindowClient(), reported_context=reported)

    client_unused = _ReportedWindowClient()
    assert (
        await prep(client_unused, context_size_override=8192, reported_context=81920)
    ).detected_context == 8192 and client_unused.models_calls == 0
    assert (
        await prep(
            _ReportedWindowClient({"data": [{"id": "gemma4", "max_model_len": 4096}]}),
            reported_context=81920,
        )
    ).detected_context == 4096
    assert (
        await prep(
            _ReportedWindowClient(models_error=httpx.ConnectError("refused")),
            reported_context=81920,
        )
    ).detected_context == 81920
    assert (
        await prep(
            _ReportedWindowClient(
                metrics_text='vllm:cache_config_info{block_size="16",num_gpu_blocks="1000"} 1.0\n'
            ),
            reported_context=81920,
        )
    ).detected_context == 16000
    assert (
        all(
            reported_context_window(_run_ctx(eng, 81920)) is None
            for eng in ("vLLM", "TabbyAPI", "TensorFold", None)
        )
        and reported_context_window(None) is None
    )

    for total_slots in (1, 4):
        rc_s = await _probed_window_context(
            monkeypatch,
            {
                "/v1/models": _STRATA_MODELS,
                "/props": {
                    "default_generation_settings": {"n_ctx": 65536, "params": {"temperature": 1.0}},
                    "total_slots": total_slots,
                    "model_alias": "gemma4",
                    "build_info": "Strata 0.1.40.4",
                },
                "/health": _STRATA_HEALTH,
            },
        )
        assert rc_s.engine_name == "Strata" and rc_s.max_model_len == 65536
        cfg_s = await prep(
            _ReportedWindowClient(_STRATA_MODELS, metrics_text=_STRATA_METRICS),
            reported_context=reported_context_window(rc_s),
        )
        assert cfg_s.detected_context == 65536 and cfg_s.fill_tokens == compute_fill_budget(
            65536, 0.5
        )

    rc_h = await _probed_window_context(
        monkeypatch,
        {
            "/v1/models": _STRATA_MODELS,
            "/props": httpx.Response(503, json={"error": {"message": "not running"}}),
            "/health": {**_STRATA_HEALTH, "max_context": 32768},
        },
        backend="strata",
    )
    assert (
        await prep(
            _ReportedWindowClient(_STRATA_MODELS), reported_context=reported_context_window(rc_h)
        )
    ).detected_context == 32768
    rc_zero = await _probed_window_context(
        monkeypatch,
        {"/v1/models": _STRATA_MODELS, "/health": {**_STRATA_HEALTH, "max_context": 0}},
        backend="strata",
    )
    assert rc_zero.engine_name == "Strata" and reported_context_window(rc_zero) is None
    with pytest.raises(ValueError, match="--context-size"):
        await prep(_ReportedWindowClient(_STRATA_MODELS), reported_context=None)


def test_llamacpp_reported_window_cli_and_sweep_wiring(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from tool_eval_bench.adapters import factory, measurement
    from tool_eval_bench.cli import dispatch, helpers, plugin_runners, probe
    from tool_eval_bench.cli.pressure import run_pressure_sweep
    from tool_eval_bench.runner import context_pressure, orchestrator
    from tool_eval_bench.utils import metadata

    seen: dict[str, Any] = {}

    async def fake_prepare(*_a: Any, **kw: Any) -> ContextPressureConfig:
        seen.update(kw)
        return ContextPressureConfig(
            ratio=0.1,
            fill_tokens=context_pressure.compute_fill_budget(81920, 0.1),
            detected_context=81920,
        )

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(probe, "preflight_model_check", lambda *a, **k: None)
    monkeypatch.setattr(
        metadata, "collect_run_context", AsyncMock(return_value=_run_ctx("llama.cpp", 81920))
    )
    monkeypatch.setattr(plugin_runners, "run_selected_plugins", lambda *a, **k: False)
    monkeypatch.setattr(context_pressure, "prepare_context_pressure", fake_prepare)
    monkeypatch.setattr(context_pressure, "build_pressure_messages", lambda *a, **k: [])
    monkeypatch.setattr(
        context_pressure,
        "calibrate_pressure_messages",
        AsyncMock(side_effect=lambda msgs, *a, **k: (msgs, 0)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "--model",
            "gemma4",
            "--base-url",
            "http://test/v1",
            "--context-pressure",
            "0.1",
            "--skip-tool-eval",
            "--no-warmup",
        ],
    )
    dispatch.main()
    assert seen["context_size_override"] is None and seen["reported_context"] == 81920

    monkeypatch.setattr(measurement, "HTTPMeasurementClient", _ReportedWindowClient().factory)
    monkeypatch.setattr(
        orchestrator, "run_all_scenarios", AsyncMock(return_value=_dummy_summary("pass"))
    )
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: AsyncMock())
    persisted: list[dict[str, Any]] = []
    out = io.StringIO()
    monkeypatch.setattr(
        context_pressure,
        "calibrate_pressure_messages",
        AsyncMock(side_effect=lambda msgs, *a, **k: (msgs, 0)),
    )
    monkeypatch.setattr(
        "tool_eval_bench.cli.pressure.resolve_scenarios", lambda _a: [_dummy_scenario()]
    )
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", persisted.append)
    run_pressure_sweep(
        Console(file=out, force_terminal=False, width=200),
        "gemma4",
        "gemma4",
        "llamacpp",
        "http://test/v1",
        None,
        _sweep_args(tmp_path, context_size=None),
        run_context=_run_ctx("llama.cpp", 81920),
    )
    assert "Context window: 81,920 tokens" in out.getvalue() and [
        item["run_type"] for item in persisted
    ] == ["context-pressure"]


def test_pressure_sizing_mode_clamping_and_unprepared_guard() -> None:
    unprepared = ContextPressureConfig()
    assert unprepared.sizing_mode is PressureSizingMode.UNPREPARED
    with pytest.raises(ValueError, match="unprepared"):
        unprepared.budget_breakdown()

    over = ContextPressureConfig(ratio=1.5, fill_tokens=100, detected_context=32768)
    assert over.sizing_mode is PressureSizingMode.RATIO and over.ratio == 1.0
    under = ContextPressureConfig(ratio=-0.5, fill_tokens=0, detected_context=32768)
    assert under.sizing_mode is PressureSizingMode.RATIO and under.ratio == 0.0

    fixed = ContextPressureConfig(
        ratio=0.4, fill_tokens=5000, detected_context=32768, fill_tokens_requested=5000
    )
    assert fixed.sizing_mode is PressureSizingMode.FIXED_TOKENS


@pytest.mark.asyncio
async def test_calibrate_pressure_result_non_mutating_and_skips_redundant_recount() -> None:
    async def cal_res(msgs: list[dict[str, Any]], target: int) -> CalibrationResult:
        return await calibrate_pressure_messages_result(
            msgs,
            target,
            "http://localhost",
            "model",
            client_factory=_unused_client_factory,
            seed=42,
        )

    # Untrimmable (user text already at minimum length): skip recount.
    min_msgs = [
        {"role": "user", "content": "x" * 100},
        {"role": "assistant", "content": "ok"},
    ]
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        new_callable=AsyncMock,
        return_value=5000,
    ) as mock_count:
        untrim = await cal_res(min_msgs, 1000)
    assert untrim == CalibrationResult(messages=min_msgs, token_count=5000, source="measured")
    assert mock_count.await_count == 1

    # Tiny overage where chars_to_remove truncates to 0: skip recount.
    tiny_msgs = [{"role": "user", "content": "x" * 10}]
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        new_callable=AsyncMock,
        return_value=103,
    ) as mock_count:
        zero_cut = await cal_res(tiny_msgs, 100)
    assert zero_cut == CalibrationResult(messages=tiny_msgs, token_count=103, source="measured")
    assert mock_count.await_count == 1

    # Trim recount fails: caller messages stay untouched and source is "estimated".
    trim_msgs = [
        {"role": "user", "content": "y" * 2000},
        {"role": "assistant", "content": "ok"},
    ]
    orig_trim = trim_msgs[0]["content"]
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        new_callable=AsyncMock,
        side_effect=[6000, None],
    ):
        trim_est = await cal_res(trim_msgs, 5000)
    assert trim_msgs[0]["content"] == orig_trim
    assert trim_est.source == "estimated" and trim_est.token_count == 5000
    assert len(trim_est.messages[0]["content"]) < len(orig_trim)

    # Extend with no user message: skip recount.
    asst_only = [{"role": "assistant", "content": "ok"}]
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        new_callable=AsyncMock,
        return_value=500,
    ) as mock_count:
        no_user = await cal_res(asst_only, 2000)
    assert no_user == CalibrationResult(messages=asst_only, token_count=500, source="measured")
    assert mock_count.await_count == 1

    # Extend recount fails: caller messages stay untouched and source is "estimated".
    ext_msgs = [{"role": "user", "content": "z" * 500}]
    orig_ext = ext_msgs[0]["content"]
    with patch(
        "tool_eval_bench.runner.context_pressure.count_messages_tokens",
        new_callable=AsyncMock,
        side_effect=[1000, None],
    ):
        ext_est = await cal_res(ext_msgs, 2000)
    assert ext_msgs[0]["content"] == orig_ext
    assert ext_est.source == "estimated" and ext_est.token_count == 2000
    assert len(ext_est.messages[0]["content"]) > len(orig_ext)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"count": 7}, 7),
        ({"count": 0}, 0),
        ({"tokens": [1, 2, 3]}, 3),
        ({"count": True}, None),
        ({"count": False}, None),
        ({"count": -1}, None),
        ({"tokens": "abc"}, None),
        ([1, 2, 3], None),
        (42, None),
    ],
)
async def test_count_tokens_parses_tokenize_responses_strictly(
    body: object, expected: int | None
) -> None:
    from tests.conftest import MeasurementTestClient
    from tool_eval_bench.runner.context_pressure import count_tokens

    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=body))
    result = await count_tokens(
        "hello",
        "http://localhost:8000",
        "m",
        client_factory=lambda **_kw: MeasurementTestClient(transport=transport),
    )
    assert result == expected


@pytest.mark.asyncio
async def test_prepare_context_pressure_shares_client_and_probes_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from tool_eval_bench.runner import context_pressure

    ctx_started = asyncio.Event()
    kv_started = asyncio.Event()
    seen_clients: list[Any] = []
    factory_calls = 0
    shared = _unused_client_factory()

    def tracking_factory(**_kw: object) -> AsyncMock:
        nonlocal factory_calls
        factory_calls += 1
        return shared

    async def fake_ctx(*_a: Any, client: Any = None, **_kw: Any) -> int:
        seen_clients.append(("ctx", client))
        ctx_started.set()
        await asyncio.wait_for(kv_started.wait(), timeout=5.0)
        return 65536

    async def fake_kv(*_a: Any, client: Any = None, **_kw: Any) -> KvCapacityInfo:
        seen_clients.append(("kv", client))
        kv_started.set()
        await asyncio.wait_for(ctx_started.wait(), timeout=5.0)
        return KvCapacityInfo(capacity=32768, num_blocks=2048, block_size=16, is_hybrid=False)

    monkeypatch.setattr(context_pressure, "detect_context_size", fake_ctx)
    monkeypatch.setattr(context_pressure, "detect_kv_capacity", fake_kv)

    cfg = await prepare_context_pressure(
        "http://localhost:8000", "m", None, ratio=0.5, client_factory=tracking_factory
    )
    assert cfg.detected_context == 32768
    assert factory_calls == 1
    assert seen_clients == [("ctx", shared), ("kv", shared)]


def test_detect_effective_context_size_and_session_setup_reuse_one_client_and_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from tool_eval_bench.adapters import measurement
    from tool_eval_bench.cli import helpers, session_setup
    from tool_eval_bench.runner import context_pressure

    created_clients: list[Any] = []

    class _TrackingClient:
        def __init__(self, **_kw: Any) -> None:
            created_clients.append(self)

        async def __aenter__(self) -> _TrackingClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(measurement, "HTTPMeasurementClient", _TrackingClient)
    monkeypatch.setattr(session_setup, "HTTPMeasurementClient", _TrackingClient)

    seen_detect: list[Any] = []

    async def fake_ctx(*_a: Any, client: Any = None, **_kw: Any) -> int:
        seen_detect.append(("ctx", client))
        return 65536

    async def fake_kv(*_a: Any, client: Any = None, **_kw: Any) -> KvCapacityInfo:
        seen_detect.append(("kv", client))
        return KvCapacityInfo(capacity=49152, num_blocks=3072, block_size=16, is_hybrid=False)

    monkeypatch.setattr(context_pressure, "detect_context_size", fake_ctx)
    monkeypatch.setattr(context_pressure, "detect_kv_capacity", fake_kv)

    real_run = asyncio.run
    run_calls = 0

    def count_run(coro: Any) -> Any:
        nonlocal run_calls
        run_calls += 1
        return real_run(coro)

    monkeypatch.setattr(asyncio, "run", count_run)
    args = argparse.Namespace(
        context_size=None,
        metrics_url=None,
        context_pressure=0.5,
        context_fill_tokens=None,
        json=True,
        seed=1,
        timeout=60.0,
    )
    resolved = helpers.detect_effective_context_size(
        Console(file=io.StringIO(), force_terminal=False),
        "http://localhost:8000",
        "m",
        None,
        args,
        missing_error="missing",
    )
    assert resolved == 49152
    assert run_calls == 1
    assert len(created_clients) == 1
    assert seen_detect == [("ctx", created_clients[0]), ("kv", created_clients[0])]

    created_clients.clear()
    run_calls = 0
    seen_setup: list[Any] = []

    async def fake_prepare(*_a: Any, client: Any = None, **_kw: Any) -> ContextPressureConfig:
        seen_setup.append(("prepare", client))
        return ContextPressureConfig(ratio=0.5, fill_tokens=4096, detected_context=65536)

    async def fake_calibrate(
        msgs: list[dict[str, Any]], _t: int, *_a: Any, client: Any = None, **_kw: Any
    ) -> tuple[list[dict[str, Any]], int]:
        seen_setup.append(("calibrate", client))
        return msgs, 4096

    monkeypatch.setattr(context_pressure, "prepare_context_pressure", fake_prepare)
    monkeypatch.setattr(context_pressure, "build_pressure_messages", lambda *a, **k: [])
    monkeypatch.setattr(context_pressure, "calibrate_pressure_messages", fake_calibrate)
    target = session_setup._Target(  # noqa: SLF001
        args=args,
        parser=argparse.ArgumentParser(),
        console=Console(file=io.StringIO(), force_terminal=False),
        model="m",
        display_name="m",
        backend="vllm",
        base_url="http://localhost:8000",
        display_url="http://localhost:8000",
        api_key=None,
        wire_format="openai",
        extra_params={},
        session_id="sess",
        run_context=None,
    )
    fill = session_setup._prepare_context_pressure(target)  # noqa: SLF001
    assert fill is not None
    assert run_calls == 1
    assert len(created_clients) == 1
    assert seen_setup == [("prepare", created_clients[0]), ("calibrate", created_clients[0])]


@pytest.mark.asyncio
async def test_calibrate_marks_tokenize_unavailable_after_recount_failure() -> None:
    from tool_eval_bench.runner import context_pressure

    state = [True]
    msgs = [{"role": "user", "content": "x" * 4000}, {"role": "assistant", "content": "ok"}]
    with patch.object(
        context_pressure, "count_messages_tokens", AsyncMock(side_effect=[100, None])
    ) as mock_count:
        res1 = await calibrate_pressure_messages_result(
            msgs,
            2000,
            "http://localhost:8000",
            "m",
            client_factory=_unused_client_factory,
            tokenize_available=state,
        )
        assert res1.source == "estimated"
        assert state == [False]
        res2 = await calibrate_pressure_messages_result(
            msgs,
            2000,
            "http://localhost:8000",
            "m",
            client_factory=_unused_client_factory,
            tokenize_available=state,
        )
        assert res2.source == "estimated"
        assert mock_count.await_count == 2
