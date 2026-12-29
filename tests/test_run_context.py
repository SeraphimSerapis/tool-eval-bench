"""Tests for RunContext, metadata collection, report rendering, and JSON repair."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading

import pytest

from tool_eval_bench import application as app_pkg
from tool_eval_bench.adapters.base import ChatCompletionResult, ProviderToolCall
from tool_eval_bench.application import decision_audit
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli.bench import _redact_url
from tool_eval_bench.cli.history import _extract_context_panel, _extract_context_summary
from tool_eval_bench.domain import decision as domain_decision
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RunContext,
    default_max_tokens,
)
from tool_eval_bench.domain.scenarios import (
    Category,
    CategoryScore,
    ModelScoreSummary,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.runner.orchestrator import _assistant_message, _repair_json_str
from tool_eval_bench.storage.reports._common import _render_run_context
from tool_eval_bench.storage.reports.scenario import write_scenario_report
from tool_eval_bench.utils import metadata as metadata_module
from tool_eval_bench.utils.metadata import collect_run_context
from tool_eval_bench.utils.quantization import guess_quantization
from tool_eval_bench.utils.urls import redact_url


def _ctx(**overrides) -> RunContext:
    defaults = dict(
        tool_version="1.4.0",
        git_sha="abc123",
        hostname="inference-01",
        platform_info="Linux-6.8.0",
        python_version="3.12.4",
        model="qwen3.6-27b",
        backend="vllm",
        base_url="http://***:8000",
        temperature=0.0,
        max_turns=8,
        timeout_seconds=60.0,
        scenario_selector="all (69)",
    )
    defaults.update(overrides)
    return RunContext(**defaults)


def test_run_context_defaults_serialization_and_positional_compat() -> None:
    minimal = RunContext(
        tool_version="1.4.0",
        git_sha=None,
        hostname="h",
        platform_info="p",
        python_version="3.12",
        model="m",
        backend="vllm",
        base_url="http://localhost",
    )
    assert minimal.temperature == 0.0 and minimal.max_turns == 8
    assert minimal.timeout_seconds == DEFAULT_REQUEST_TIMEOUT_SECONDS
    assert (minimal.trials, minimal.parallel, minimal.error_rate, minimal.thinking_enabled) == (
        1,
        1,
        0.0,
        True,
    )
    assert (minimal.seed, minimal.engine_name, minimal.label) == (None, None, None)

    min_dict = minimal.to_dict()
    for absent in ("git_sha", "engine_name", "server_model_id", "label"):
        assert absent not in min_dict
    assert (min_dict["tool_version"], min_dict["model"]) == ("1.4.0", "m")

    rich_ctx = RunContext(
        tool_version="1.4.0",
        git_sha="abc123",
        hostname="h",
        platform_info="p",
        python_version="3.12",
        model="m",
        backend="vllm",
        base_url="http://localhost",
        engine_name="vLLM",
        engine_version="0.8.5",
        max_model_len=65536,
        quantization="AWQ",
        slot_count=3,
        extra_params={"temperature": 0.6, "top_p": 0.9},
        label="aiden-sparkrun aiden-3.75-sparkrun toolargs no proxy 229a985",
    )
    parsed = json.loads(json.dumps(rich_ctx.to_dict()))
    assert parsed["engine_name"] == "vLLM" and parsed["engine_version"] == "0.8.5"
    assert (parsed["max_model_len"], parsed["quantization"], parsed["slot_count"]) == (
        65536,
        "AWQ",
        3,
    )
    assert parsed["extra_params"] == {"temperature": 0.6, "top_p": 0.9}
    assert parsed["label"] == "aiden-sparkrun aiden-3.75-sparkrun toolargs no proxy 229a985"

    # Positional compatibility after inserting slot_count
    pos = RunContext(
        "1.4.0",
        "abc123",
        "host",
        "Linux",
        "3.12",
        "model",
        "llamacpp",
        "http://localhost:8080",
        0.0,
        8,
        120.0,
        None,
        "all",
        1,
        1,
        0.0,
        True,
        None,
        None,
        None,
        None,
        None,
        "llama.cpp",
        "b10820",
        None,
        None,
        None,
        "mtp",
    )
    assert (pos.spec_decoding, pos.slot_count) == ("mtp", None)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://192.168.10.5:8080", "http://***:8080"),
        ("http://inference-01.local:8000/v1", "http://***:8000/v1"),
        ("", ""),
        ("not-a-url", "not-a-url"),
    ],
)
def test_redact_url_and_cli_delegation(raw_url: str, expected: str) -> None:
    assert redact_url(raw_url) == expected
    assert _redact_url("http://10.0.0.1:8000") == redact_url("http://10.0.0.1:8000")


@pytest.mark.parametrize(
    ("model_id", "expected_sub"),
    [
        ("Qwen/Qwen3-30B-A3B-AWQ", "AWQ"),
        ("TheBloke/Llama-2-70B-GPTQ", "GPTQ"),
        ("some-model-fp16", "FP16"),
        ("Intel/gemma-4-31B-it-int4-AutoRound", "INT4-AutoRound"),
        ("some-model-Q4_K_M.gguf", "Q4_K"),
        ("Qwen/Qwen3-30B-A3B", None),
        (None, None),
    ],
)
def test_guess_quantization(model_id: str | None, expected_sub: str | None) -> None:
    got = guess_quantization(model_id)
    if expected_sub is None:
        assert got is None
    else:
        assert got is not None and expected_sub in got


@pytest.mark.parametrize(
    ("overrides", "expected_subs", "forbidden_subs"),
    [
        (
            {},
            ("## Run Context", "| Seed | — |", "## Environment", "inference-01"),
            ("## Inference Engine", "Max Tokens"),
        ),
        (dict(temperature=0.6, seed=42), ("| Temperature | 0.6 |", "| Seed | 42 |"), ()),
        (
            dict(
                engine_name="vLLM", engine_version="0.8.5", max_model_len=65536, quantization="AWQ"
            ),
            ("## Inference Engine", "vLLM 0.8.5", "65,536", "AWQ"),
            (),
        ),
        (dict(engine_name="llama.cpp", slot_count=3), ("| Server Slots | 3 |",), ("GPU Count",)),
        (
            dict(server_model_root="Qwen/Qwen3.6-27B-Instruct"),
            ("Model (Root)", "Qwen/Qwen3.6-27B-Instruct"),
            (),
        ),
        (dict(server_model_root="qwen3.6-27b"), (), ("Model (Root)",)),
        (dict(context_pressure=0.8), ("Context Pressure", "80%"), ()),
        (dict(thinking_enabled=False), ("| Thinking | disabled |",), ()),
        (dict(max_tokens=16384), ("| Max Tokens | 16384 |",), ()),
        (dict(extra_params={"top_p": 0.9}), ("Extra Params", "top_p"), ()),
    ],
)
def test_render_run_context(
    overrides: dict, expected_subs: tuple[str, ...], forbidden_subs: tuple[str, ...]
) -> None:
    md = "\n".join(_render_run_context(_ctx(**overrides)))
    for sub in expected_subs:
        assert sub in md
    for sub in forbidden_subs:
        assert sub not in md


def test_history_context_extraction_and_markup_escaping() -> None:
    full = {
        "metadata": {
            "tool_version": "1.4.0",
            "backend": "vllm",
            "engine_name": "vLLM",
            "engine_version": "0.8.5",
            "quantization": "AWQ",
            "temperature": 0.6,
        },
        "config": {},
    }
    summary = _extract_context_summary(full)
    for token in ("v1.4.0", "vllm", "vLLM 0.8.5", "AWQ", "t=0.6"):
        assert token in summary

    assert "vllm" in _extract_context_summary({"metadata": {}, "config": {"backend": "vllm"}})
    assert _extract_context_summary({"config": {}}) == ""
    assert "t=" not in _extract_context_summary(
        {"metadata": {"temperature": 0.0, "tool_version": "1.4.0"}, "config": {}}
    )

    panel_run = {
        "metadata": {
            "tool_version": "1.4.0",
            "git_sha": "abc123",
            "engine_name": "vLLM",
            "engine_version": "0.8.5",
            "max_model_len": 65536,
            "quantization": "AWQ",
            "server_model_root": "Qwen/Qwen3.6-27B-Instruct",
            "model": "qwen3.6-27b",
            "temperature": 0.0,
            "hostname": "inference-01",
        },
        "config": {"model": "qwen3.6-27b"},
    }
    panel_text = "\n".join(_extract_context_panel(panel_run))
    for token in (
        "v1.4.0",
        "vLLM 0.8.5",
        "65,536",
        "AWQ",
        "Qwen/Qwen3.6-27B-Instruct",
        "inference-01",
    ):
        assert token in panel_text

    assert "  [dim]Server slots:[/] 3" in _extract_context_panel(
        {"metadata": {"engine_name": "llama.cpp", "slot_count": 3}, "config": {}}
    )
    assert _extract_context_panel({"metadata": {}, "config": {}}) == []

    forged = {"metadata": {"label": "[bold red]forged[/bold red]\nnext"}, "config": {}}
    assert _extract_context_summary(forged) == r"\[bold red]forged\[/bold red]\nnext"
    assert _extract_context_panel(forged) == [
        r"  [bold]Label:[/] \[bold red]forged\[/bold red]\nnext"
    ]


@pytest.mark.parametrize(
    ("raw", "expected_val"),
    [
        ('{"city": "London", "units": "celsius"}', {"city": "London", "units": "celsius"}),
        ("", {}),
        ("  ", {}),
        ('{"city": "San Francisco, CA", "date": "2026-04-22", "query": "weather for tom', None),
        ('{"city": "London"', {"city": "London"}),
        ('{"tags": ["urgent", "important"', None),
        ('{"key": "val", "nested": {"inner": [', None),
    ],
)
def test_repair_json_str_and_assistant_message(raw: str, expected_val: dict | None) -> None:
    repaired = _repair_json_str(raw)
    parsed = json.loads(repaired)
    assert isinstance(parsed, dict)
    if expected_val is not None:
        assert parsed == expected_val

    msg = _assistant_message(
        ChatCompletionResult(
            content="",
            tool_calls=[
                ProviderToolCall(id="tc_1", name="get_weather", arguments_str='{"city": "Paris')
            ],
        )
    )
    assert isinstance(json.loads(msg["tool_calls"][0]["function"]["arguments"]), dict)


def test_default_max_tokens_and_collect_run_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.domain.models import thinking_enabled_for
    from tool_eval_bench.storage.reports._common import _render_run_parameters

    assert default_max_tokens(None) == 16384
    assert default_max_tokens({"top_p": 0.9}) == 16384
    assert default_max_tokens({"chat_template_kwargs": {"enable_thinking": False}}) == 4096
    assert default_max_tokens({"chat_template_kwargs": {"thinking": False}}) == 4096
    assert default_max_tokens({"chat_template_kwargs": {"reasoning_effort": "off"}}) == 4096
    assert default_max_tokens({"chat_template_kwargs": {"reasoning_effort": "none"}}) == 4096
    assert default_max_tokens({"reasoning_effort": "off"}) == 4096
    assert default_max_tokens({"reasoning_effort": "none"}) == 4096
    assert default_max_tokens({"thinking": {"type": "disabled"}}) == 4096
    assert default_max_tokens({"thinkingConfig": {"thinkingBudget": 0}}) == 4096
    assert thinking_enabled_for({"chat_template_kwargs": {"reasoning_effort": "off"}}) is False
    assert thinking_enabled_for({"chat_template_kwargs": {"reasoning_effort": "high"}}) is True
    assert thinking_enabled_for({"reasoning_effort": "low"}) is True
    assert default_max_tokens({"reasoning_effort": "high"}) == 16384
    assert default_max_tokens({"max_tokens": 1024}) == 1024
    assert default_max_tokens({"max_completion_tokens": 32768}) == 32768

    effort_ctx = asyncio.run(
        collect_run_context(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000",
            probe_engine=False,
            extra_params={"reasoning_effort": "high"},
        )
    )
    rendered = "\n".join(_render_run_parameters(effort_ctx))
    assert "| Reasoning Effort | `high` |" in rendered

    async def _gather():
        labelled = await collect_run_context(
            model="m",
            backend="vllm",
            base_url="http://localhost",
            label="tonyd2wild tool hardening 646c55f",
            probe_engine=False,
        )
        no_think = await collect_run_context(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000",
            probe_engine=False,
            extra_params={"chat_template_kwargs": {"enable_thinking": False}},
            system_prompt="Be strict.",
        )
        default_ctx = await collect_run_context(
            model="m", backend="vllm", base_url="http://localhost:8000", probe_engine=False
        )
        return labelled, no_think, default_ctx

    labelled, no_think, default_ctx = asyncio.run(_gather())
    assert labelled.label == "tonyd2wild tool hardening 646c55f"
    assert no_think.max_tokens == 4096 and no_think.to_dict()["max_tokens"] == 4096
    assert (
        no_think.system_prompt == "Be strict."
        and no_think.to_dict()["system_prompt"] == "Be strict."
    )
    assert default_ctx.system_prompt is None and "system_prompt" not in default_ctx.to_dict()

    timeouts: list[object] = []

    def hanging_git(*args, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd="git", timeout=5)

    monkeypatch.setattr(metadata_module.subprocess, "check_output", hanging_git)
    assert metadata_module._git_sha() is None and timeouts == [5]  # noqa: SLF001

    main_thread = threading.current_thread().ident
    seen_threads: list[int | None] = []

    def fake_git_sha() -> str:
        seen_threads.append(threading.current_thread().ident)
        return "deadbeef"

    monkeypatch.setattr(metadata_module, "_git_sha", fake_git_sha)
    ctx = asyncio.run(
        collect_run_context(
            model="m", backend="vllm", base_url="http://localhost:8000", probe_engine=False
        )
    )
    assert ctx.git_sha == "deadbeef" and seen_threads and seen_threads[0] != main_thread


def test_scenario_report_blank_lines_and_lazy_exports(tmp_path) -> None:
    summary = ModelScoreSummary(
        scenario_results=[
            ScenarioResult(
                "TC-88",
                ScenarioStatus.PASS,
                2,
                "Passed",
                raw_log="trace",
                diagnostics={"reasoning_transport": "observed"},
            )
        ],
        category_scores=[CategoryScore(Category.P, "P Hard Mode", 2, 2, 100.0)],
        final_score=100,
        total_points=2,
        max_points=2,
        rating="★★★★★ Excellent",
        toolset_deltas={"TC-37 vs TC-01": -1},
    )
    md = write_scenario_report(tmp_path, "run-spacing", "test-model", summary).read_text(
        encoding="utf-8"
    )
    assert "# Tool-Call Benchmark — test-model\n\n- **Run ID**:" in md
    assert (
        "\n\n## Capability diagnostics\n\nThese observations do not change task-correctness points.\n\n- TC-88: reasoning_transport = observed"
        in md
    )
    assert (
        "\n\n## Paired toolset results\n\nCrowded-toolset points minus the matched control, on the 0 to 2 scale. "
        "A single trial is not a calibrated difficulty estimate.\n\n| Pair | Delta points |\n|---|---:|\n| TC-37 vs TC-01 | -1 |\n\n- **Tool Definition Overhead**:"
    ) in md

    assert app_pkg.BenchmarkService is BenchmarkService
    assert "BenchmarkService" in dir(app_pkg)
    with pytest.raises(AttributeError):
        _ = app_pkg.NonExistentSymbol  # type: ignore[attr-defined]
    assert (
        decision_audit.DECISION_JUDGE_SETS
        is domain_decision.DECISION_JUDGE_SETS
        == ("recommended", "all")
    )
    assert (
        decision_audit.DEFAULT_DECISION_JUDGE_SET
        is domain_decision.DEFAULT_DECISION_JUDGE_SET
        == "recommended"
    )


@pytest.mark.parametrize(
    ("extra_params", "enabled", "label"),
    [
        (None, True, None),
        ({"top_p": 0.9}, True, None),
        ({"reasoning_effort": "high"}, True, "high"),
        ({"reasoning_effort": "off"}, False, "off"),
        ({"reasoning_effort": "none"}, False, "none"),
        ({"chat_template_kwargs": {"enable_thinking": False}}, False, "off"),
        ({"chat_template_kwargs": {"thinking": False}}, False, "off"),
        (
            {"chat_template_kwargs": {"reasoning_effort": "off"}},
            False,
            "off (chat_template_kwargs)",
        ),
        (
            {"chat_template_kwargs": {"reasoning_effort": "none"}},
            False,
            "none (chat_template_kwargs)",
        ),
        (
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
            True,
            "high (chat_template_kwargs)",
        ),
        ({"thinking": False}, False, "off"),
        ({"thinking": {"type": "disabled"}}, False, "off"),
        ({"thinkingConfig": {"thinkingBudget": 0}}, False, "off"),
        ({"thinkingConfig": {"thinkingLevel": "HIGH"}}, True, "high"),
        ({"output_config": {"effort": "medium"}}, True, "medium"),
        (
            {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "high"},
            False,
            "off",
        ),
    ],
)
def test_thinking_config_and_extract_effort_label_agree(extra_params, enabled, label) -> None:
    from tool_eval_bench.domain.effort import extract_effort_label
    from tool_eval_bench.domain.models import (
        ThinkingDisabled,
        ThinkingEnabled,
        resolve_thinking_config,
        thinking_enabled_for,
    )

    cfg = resolve_thinking_config(extra_params)
    assert isinstance(cfg, ThinkingEnabled if enabled else ThinkingDisabled)
    assert thinking_enabled_for(extra_params) is enabled
    assert extract_effort_label(extra_params) == label


def test_loop_detection_and_reviewer_domain_invariants() -> None:
    from tool_eval_bench.domain.loop_detection import (
        LoopDetected,
        LoopDetectionResult,
        LoopKind,
        NoLoop,
    )
    from tool_eval_bench.domain.review import (
        InheritEndpoint,
        ReviewerSettings,
        SeparateEndpoint,
        review_applies,
    )

    assert NoLoop() == LoopDetectionResult(False)
    hit = LoopDetected(LoopKind.CHAR_RUN, detail="repeat")
    assert hit.detected is True and hit.kind is LoopKind.CHAR_RUN
    with pytest.raises(ValueError, match="forbids kind"):
        LoopDetectionResult(detected=False, kind=LoopKind.CHAR_RUN)
    with pytest.raises(ValueError, match="requires a kind"):
        LoopDetectionResult(detected=True, kind=None)
    with pytest.raises(ValueError, match="LoopDetectionResult.kind"):
        LoopDetectionResult(detected=True, kind="bogus")  # type: ignore[arg-type]

    same = ReviewerSettings(model="critic", api_key="secret")
    assert isinstance(same.endpoint, InheritEndpoint)
    sep = ReviewerSettings(
        model="critic",
        base_url="http://user:pass@critic.test:8001",
        api_key="rk",
        wire_format="openai",
    )
    assert isinstance(sep.endpoint, SeparateEndpoint)
    assert "user:pass" not in repr(sep.endpoint) and "rk" not in repr(sep.endpoint)
    with pytest.raises(ValueError, match="scope"):
        ReviewerSettings(model="critic", scope="all")
    with pytest.raises(ValueError, match="scope"):
        review_applies("all", has_tool_calls=True, has_answer=True)
