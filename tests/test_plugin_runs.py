"""Tests for pluggable benchmarks with mock adapters and preloaded items."""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tool_eval_bench.adapters.base import (
    BackendAdapter,
    ChatCompletionResult,
)
from tool_eval_bench.plugins._runner import (
    accuracy_interval_text,
    accuracy_result_details,
    wilson_interval,
)
from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem
from tool_eval_bench.plugins.gsm8k.plugin import GSM8KPlugin
from tool_eval_bench.plugins.ifeval.dataset import IFEvalItem
from tool_eval_bench.plugins.ifeval.plugin import IFEvalPlugin
from tool_eval_bench.plugins.mmlu.dataset import MMLUItem
from tool_eval_bench.plugins.mmlu.plugin import MMLUPlugin
from tool_eval_bench.plugins.mmlu_pro.dataset import MMLUProItem
from tool_eval_bench.plugins.mmlu_pro.plugin import MMLUProPlugin


class MockAdapter(BackendAdapter):
    """Simple mock adapter that returns pre-packaged model responses."""

    def __init__(self, response_content: str, *, fail_after: int | None = None) -> None:
        self.response_content = response_content
        self.fail_after = fail_after
        self.calls: list[dict] = []

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict] | list[Any],
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout_seconds: float = 60.0,
        api_key: str | None = None,
        base_url: str = "",
        extra_params: dict | None = None,
        stream: bool = False,
        response_format: dict | None = None,
        parallel_tool_calls: bool | None = True,
    ) -> ChatCompletionResult:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "tool_choice": tool_choice,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout_seconds": timeout_seconds,
                "api_key": api_key,
                "base_url": base_url,
                "extra_params": extra_params,
                "stream": stream,
                "response_format": response_format,
                "parallel_tool_calls": parallel_tool_calls,
            }
        )
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise TimeoutError("synthetic timeout")
        return ChatCompletionResult(
            content=self.response_content,
            tool_calls=[],
            raw_response={"choices": [{"message": {"content": self.response_content}}]},
            elapsed_ms=15.0,
        )


@pytest.mark.asyncio
async def test_gsm8k_plugin_run() -> None:
    """GSM8K evaluation: sequential and parallel loops."""
    items = [
        GSM8KItem(
            index=0,
            question="What is 2+2?",
            raw_answer="#### 4",
            ground_truth=4.0,
        ),
        GSM8KItem(
            index=1,
            question="What is 3+3?",
            raw_answer="#### 6",
            ground_truth=6.0,
        ),
    ]

    # Test sequential run (concurrency=1)
    adapter_seq = MockAdapter("The answer is 4. #### 4")
    plugin = GSM8KPlugin()
    result_seq = await plugin.run(
        adapter_seq,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items=items,
        concurrency=1,
    )
    assert result_seq.plugin_name == "gsm8k"
    # 1 out of 2 correct (both adapter calls return 4)
    assert result_seq.score == 50.0
    assert len(adapter_seq.calls) == 2

    # Test parallel run (concurrency=2)
    adapter_par = MockAdapter("The answer is 6. #### 6")
    result_par = await plugin.run(
        adapter_par,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items=items,
        concurrency=2,
    )
    assert result_par.plugin_name == "gsm8k"
    # 1 out of 2 correct (both adapter calls return 6)
    assert result_par.score == 50.0
    assert len(adapter_par.calls) == 2


@pytest.mark.asyncio
async def test_plugin_errors_use_total_denominator_and_mark_incomplete() -> None:
    """A partial request must not become a perfect answered-only score."""
    gsm_items = [
        GSM8KItem(0, "Q1", "#### 1", 1.0),
        GSM8KItem(1, "Q2", "#### 1", 1.0),
    ]
    gsm_result = await GSM8KPlugin().run(
        MockAdapter("#### 1", fail_after=1),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items=gsm_items,
        concurrency=1,
    )
    assert gsm_result.score == 50.0
    assert gsm_result.details["status"] == "incomplete"
    assert gsm_result.details["answered"] == 1

    mmlu_items = [
        MMLUItem(0, "Q1", "abstract_algebra", ["a", "b", "c", "d"], 0),
        MMLUItem(1, "Q2", "abstract_algebra", ["a", "b", "c", "d"], 0),
    ]
    mmlu_result = await MMLUPlugin().run(
        MockAdapter("A", fail_after=1),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items={"test": mmlu_items, "dev": []},
        n_shots=0,
        concurrency=1,
    )
    assert mmlu_result.score == 50.0
    assert mmlu_result.details["status"] == "incomplete"

    ifeval_items = [
        IFEvalItem(0, "P1", ["punctuation:no_comma"], [{}]),
        IFEvalItem(1, "P2", ["punctuation:no_comma"], [{}]),
    ]
    ifeval_result = await IFEvalPlugin().run(
        MockAdapter("No commas here.", fail_after=1),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items=ifeval_items,
        concurrency=1,
    )
    assert ifeval_result.score == 50.0
    assert ifeval_result.details["status"] == "incomplete"


# Bounds solved separately as the roots of (p - k/n)^2 = 1.96^2 * p(1 - p) / n, not read off the code.
@pytest.mark.parametrize(
    ("correct", "total", "expected"),
    [
        (14, 20, [48.1, 85.5]),
        (18, 20, [69.9, 97.2]),
        (0, 20, [0.0, 16.1]),
        (20, 20, [83.9, 100.0]),
        (1, 1, [20.7, 100.0]),
        (0, 0, None),
    ],
)
def test_accuracy_interval_is_additive_and_matches_hand_worked_bounds(
    correct: int, total: int, expected: list[float] | None
) -> None:
    plain = accuracy_result_details(correct=correct, total=total, errors=0)
    with_interval = accuracy_result_details(correct=correct, total=total, errors=0, interval=True)

    assert "accuracy_ci95" not in plain and accuracy_interval_text(plain) is None
    stored = with_interval.pop("accuracy_ci95", None)
    assert stored == expected
    assert with_interval == plain


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("plugin", "reply", "items", "key"),
    [
        (
            GSM8KPlugin(),
            "#### 1",
            [GSM8KItem(i, f"Q{i}", "#### 1", 1.0) for i in range(4)],
            "accuracy",
        ),
        (
            MMLUPlugin(),
            "A",
            {
                "test": [
                    MMLUItem(i, f"Q{i}", "anatomy", ["a", "b", "c", "d"], 0) for i in range(4)
                ],
                "dev": [],
            },
            "accuracy",
        ),
        (
            MMLUProPlugin(),
            "A",
            {
                "test": [
                    MMLUProItem(i, f"Q{i}", "math", ["a", "b", "c", "d"], 0) for i in range(4)
                ],
                "validation": [],
            },
            "accuracy",
        ),
        (
            IFEvalPlugin(),
            "No commas here.",
            # Two instructions per prompt: the interval counts 4 prompts, not 8 instructions.
            [IFEvalItem(i, f"P{i}", ["punctuation:no_comma"] * 2, [{}, {}]) for i in range(4)],
            "prompt_accuracy",
        ),
    ],
    ids=["gsm8k", "mmlu", "mmlu-pro", "ifeval"],
)
async def test_accuracy_interval_uses_the_score_denominator(
    plugin: Any, reply: str, items: Any, key: str
) -> None:
    result = await plugin.run(
        MockAdapter(reply, fail_after=2),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items=items,
        n_shots=0,
        concurrency=1,
    )

    # Two right and two errored: 2 of 4, as the score counts them. Over the two
    # answered questions it would read 34.2 to 100.
    assert (result.score, result.details["errors"]) == (50.0, 2)
    assert {k: v for k, v in result.details.items() if k.endswith("_ci95")} == {
        f"{key}_ci95": [15.0, 85.0]
    }

    lines = plugin.render_report_section(result)
    shown = [line for line in lines if "15.0% to 85.0%" in line]
    assert len(shown) == 1 and "95% interval" in shown[0].lower()

    # A result without the field, such as one built before it existed, renders as before.
    del result.details[f"{key}_ci95"]
    assert plugin.render_report_section(result) == [line for line in lines if line != shown[0]]


@pytest.mark.asyncio
async def test_plugins_forward_seed_and_reject_invalid_concurrency() -> None:
    items = [GSM8KItem(0, "Q", "#### 1", 1.0)]
    gsm_adapter = MockAdapter("#### 1")
    await GSM8KPlugin().run(
        gsm_adapter,
        model="m",
        base_url="http://localhost:8000",
        seed=17,
        _preloaded_items=items,
    )
    assert gsm_adapter.calls[0]["extra_params"] == {"seed": 17}

    mmlu_adapter = MockAdapter("A")
    await MMLUPlugin().run(
        mmlu_adapter,
        model="m",
        base_url="http://localhost:8000",
        seed=17,
        n_shots=0,
        _preloaded_items={"test": [MMLUItem(0, "Q", "anatomy", ["a"] * 4, 0)], "dev": []},
    )
    assert mmlu_adapter.calls[0]["extra_params"] == {"seed": 17}

    ifeval_adapter = MockAdapter("No commas")
    await IFEvalPlugin().run(
        ifeval_adapter,
        model="m",
        base_url="http://localhost:8000",
        seed=17,
        _preloaded_items=[IFEvalItem(0, "P", ["punctuation:no_comma"], [{}])],
    )
    assert ifeval_adapter.calls[0]["extra_params"] == {"seed": 17}

    with pytest.raises(ValueError, match="concurrency"):
        await GSM8KPlugin().run(
            MockAdapter("#### 1"),
            model="m",
            base_url="http://localhost:8000",
            concurrency=0,
            _preloaded_items=items,
        )
    with pytest.raises(ValueError, match="concurrency"):
        await MMLUPlugin().run(
            MockAdapter("A"),
            model="m",
            base_url="http://localhost:8000",
            concurrency=0,
            _preloaded_items={"test": [], "dev": []},
        )
    with pytest.raises(ValueError, match="concurrency"):
        await IFEvalPlugin().run(
            MockAdapter("No commas"),
            model="m",
            base_url="http://localhost:8000",
            concurrency=0,
            _preloaded_items=[],
        )


@pytest.mark.asyncio
async def test_mmlu_empty_preloaded_data_does_not_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin

    def fail_download(*args: Any, **kwargs: Any) -> list[MMLUItem]:
        raise AssertionError("empty preloaded MMLU should not download")

    monkeypatch.setattr(mmlu_plugin, "load_dataset", fail_download)
    # An empty selection fails rather than saving a 0/0 result.
    with pytest.raises(ValueError, match="no questions"):
        await MMLUPlugin().run(
            MockAdapter("A"),
            model="m",
            base_url="http://localhost:8000",
            _preloaded_items={"test": [], "dev": []},
        )


@pytest.mark.asyncio
async def test_mmlu_plugin_run() -> None:
    """MMLU evaluation: sequential and parallel loops."""
    choices = ["A", "B", "C", "D"]
    items = [
        MMLUItem(
            index=0,
            question="Q1",
            subject="abstract_algebra",
            choices=choices,
            answer=0,
        ),
        MMLUItem(
            index=1,
            question="Q2",
            subject="abstract_algebra",
            choices=choices,
            answer=1,
        ),
    ]

    # Test sequential run
    adapter_seq = MockAdapter("A")
    plugin = MMLUPlugin()
    result_seq = await plugin.run(
        adapter_seq,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items={"test": items, "dev": []},
        concurrency=1,
        n_shots=0,
    )
    assert result_seq.plugin_name == "mmlu"
    assert result_seq.score == 50.0  # index 0 matches A
    assert len(adapter_seq.calls) == 2

    # Test parallel run
    adapter_par = MockAdapter("B")
    result_par = await plugin.run(
        adapter_par,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items={"test": items, "dev": []},
        concurrency=2,
        n_shots=0,
    )
    assert result_par.plugin_name == "mmlu"
    assert result_par.score == 50.0
    assert len(adapter_par.calls) == 2


@pytest.mark.asyncio
async def test_mmlu_error_row_redaction_and_extra_category_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MMLU records redacted exception strings on errors/crashes and renders unknown categories."""
    from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin

    items = [
        MMLUItem(0, "Q0", "abstract_algebra", ["a", "b", "c", "d"], 0),
        MMLUItem(1, "Q1", "philosophy", ["a", "b", "c", "d"], 1),
    ]

    class _ErrorAndCrashAdapter:
        calls = 0

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("connect failed: https://user:secret@host.example/v1/chat")
            return ChatCompletionResult(content="B", finish_reason="stop")

    orig_eval = mmlu_plugin.evaluate_answer

    def crash_on_second(content: str, answer: int) -> Any:
        if answer == 1:
            raise RuntimeError("eval boom at https://tok:pw@internal.example/api")
        return orig_eval(content, answer)

    monkeypatch.setattr(mmlu_plugin, "evaluate_answer", crash_on_second)
    result = await MMLUPlugin().run(
        _ErrorAndCrashAdapter(),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items={"test": items, "dev": []},
        concurrency=1,
        n_shots=0,
    )

    assert result.details["errors"] == 2
    assert len(result.item_results) == 2
    for row in result.item_results:
        assert row["is_error"] is True
        assert "error" in row and row["error"]
        assert "secret" not in row["error"]
        assert "pw" not in row["error"]
        assert "***" in row["error"]

    result.details["categories"] = {
        "Zeta Custom": {"correct": 1, "total": 2, "accuracy": 50.0},
        "STEM": {"correct": 2, "total": 2, "accuracy": 100.0},
        "Alpha Custom": {"correct": 1, "total": 1, "accuracy": 100.0},
    }
    report_lines = MMLUPlugin().render_report_section(result)
    cat_rows = [
        line
        for line in report_lines
        if line.startswith("| ") and any(c in line for c in ("STEM", "Alpha Custom", "Zeta Custom"))
    ]
    assert cat_rows == [
        "| STEM | 2 | 2 | 100.0% |",
        "| Alpha Custom | 1 | 1 | 100.0% |",
        "| Zeta Custom | 1 | 2 | 50.0% |",
    ]


@pytest.mark.asyncio
async def test_mmlu_pro_plugin_run_and_empty_preloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MMLU-Pro evaluation runs sequentially/parallel with dataset variants and rejects empty pools."""
    from tool_eval_bench.plugins.mmlu_pro import plugin as mmlu_pro_plugin

    monkeypatch.setattr(
        mmlu_pro_plugin,
        "load_dataset",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not download")),
    )
    with pytest.raises(ValueError, match="no questions"):
        await MMLUProPlugin().run(
            MockAdapter("The answer is (A)."),
            model="m",
            base_url="http://localhost:8000",
            _preloaded_items={"test": [], "validation": []},
        )

    options = ["opt0", "opt1", "opt2", "opt3", "opt4", "opt5", "opt6", "opt7", "opt8", "opt9"]
    items = [
        MMLUProItem(0, "Q1", "math", options, 0),
        MMLUProItem(1, "Q2", "math", options, 8),
    ]
    val_items = [
        MMLUProItem(10, "V1", "math", options, 1, cot_content="A: Let's think. The answer is (B)."),
    ]

    adapter_seq = MockAdapter("Reasoning... The answer is (I).")
    result_seq = await MMLUProPlugin().run(
        adapter_seq,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items={"test": items, "validation": val_items},
        dataset="clean",
        concurrency=1,
        n_shots=1,
    )
    assert result_seq.plugin_name == "mmlu-pro"
    assert result_seq.score == 50.0
    assert result_seq.item_results[0]["subject"] == "math"
    assert result_seq.details["dataset"] == "clean"
    assert result_seq.details["dataset_repo"] == "adamallcock/mmlu-pro-clean"
    assert len(adapter_seq.calls) == 2
    assert len(adapter_seq.calls[0]["messages"]) == 4  # system + 1 shot pair + user question

    adapter_par = MockAdapter("The answer is (A).")
    result_par = await MMLUProPlugin().run(
        adapter_par,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items={"test": items, "validation": []},
        dataset="original",
        concurrency=2,
        n_shots=0,
    )
    assert result_par.plugin_name == "mmlu-pro"
    assert result_par.score == 50.0
    assert result_par.details["dataset"] == "original"
    assert len(adapter_par.calls) == 2


@pytest.mark.asyncio
async def test_ifeval_plugin_run() -> None:
    """IFEval evaluation: sequential and parallel loops."""
    items = [
        IFEvalItem(
            key=0,
            prompt="P1",
            instruction_id_list=["punctuation:no_comma"],
            kwargs=[{"comma_number": 0}],
        ),
        IFEvalItem(
            key=1,
            prompt="P2",
            instruction_id_list=["punctuation:no_comma"],
            kwargs=[{"comma_number": 0}],
        ),
    ]

    # Test sequential run
    adapter_seq = MockAdapter("Response without any commas.")
    plugin = IFEvalPlugin()
    result_seq = await plugin.run(
        adapter_seq,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items=items,
        concurrency=1,
    )
    assert result_seq.plugin_name == "ifeval"
    assert result_seq.score == 100.0  # both follow instructions
    assert len(adapter_seq.calls) == 2

    # Test parallel run
    adapter_par = MockAdapter("Response, with, commas.")
    result_par = await plugin.run(
        adapter_par,
        model="test-model",
        base_url="http://localhost:8000",
        _preloaded_items=items,
        concurrency=2,
    )
    assert result_par.plugin_name == "ifeval"
    assert result_par.score == 0.0  # both fail instructions
    assert len(adapter_par.calls) == 2


def test_plugin_runners_complete_cached_lifecycles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import argparse

    from rich.console import Console

    from tool_eval_bench.domain.plugin import BenchmarkResult
    from tool_eval_bench.plugins.gsm8k import dataset as gd
    from tool_eval_bench.plugins.ifeval import dataset as idata
    from tool_eval_bench.plugins.mmlu import dataset as md
    from tool_eval_bench.plugins.mmlu_pro import dataset as mpd

    cache = tmp_path / "cache"
    cache.write_text("cached", encoding="utf-8")
    monkeypatch.setattr(gd, "_find_cache_file", lambda: cache)
    monkeypatch.setattr(gd, "load_dataset", lambda **kw: [GSM8KItem(0, "q", "#### 1", 1)])
    monkeypatch.setattr(md, "_find_cache_file", lambda split="test": cache)
    monkeypatch.setattr(
        md,
        "load_dataset",
        lambda split="test", **kw: [MMLUItem(0, "q", "anatomy", ["a"] * 4, 0)],
    )
    monkeypatch.setattr(mpd, "_find_cache_file", lambda split="test", dataset="original": cache)
    monkeypatch.setattr(
        mpd,
        "load_dataset",
        lambda split="test", dataset="original", **kw: [
            MMLUProItem(0, "q", "math", ["a", "b", "c", "d"], 0)
        ],
    )
    monkeypatch.setattr(idata, "_find_cache_file", lambda: cache)
    monkeypatch.setattr(idata, "load_dataset", lambda **kw: [IFEvalItem(0, "p", ["x"], [{}])])

    async def gsm_run(self, adapter, *, on_progress=None, **kw):
        await on_progress(
            1, 3, {"correct": True, "question": "q", "extracted_answer": 1, "ground_truth": 1}
        )
        await on_progress(2, 3, {"correct": False, "question": "x" * 100})
        await on_progress(3, 3, {"is_error": True, "question": "bad"})
        return BenchmarkResult(
            "gsm8k",
            50,
            "50%",
            "Weak",
            details={
                "total": 3,
                "correct": 1,
                "errors": 1,
                "answered": 2,
                "completion_rate": 66.67,
                "accuracy_ci95": [6.1, 79.2],
            },
            duration_seconds=1,
            total_tokens=10,
        )

    async def mmlu_run(self, adapter, *, on_progress=None, **kw):
        await on_progress(
            1,
            3,
            {
                "correct": True,
                "subject": "anatomy",
                "question": "q",
                "extracted_answer": "A",
                "ground_truth": "A",
            },
        )
        await on_progress(2, 3, {"correct": False, "subject": "anatomy", "question": "x" * 100})
        await on_progress(3, 3, {"is_error": True, "subject": "anatomy", "question": "bad"})
        return BenchmarkResult(
            "mmlu",
            50,
            "50%",
            "Weak",
            details={
                "total": 3,
                "correct": 1,
                "errors": 1,
                "answered": 2,
                "completion_rate": 66.67,
                "categories": {"STEM": {"accuracy": 50.0}},
            },
            duration_seconds=1,
            total_tokens=10,
        )

    async def ifeval_run(self, adapter, *, on_progress=None, **kw):
        await on_progress(
            1,
            3,
            {"prompt_pass": True, "instructions_passed": 2, "instructions_total": 2, "prompt": "p"},
        )
        await on_progress(
            2,
            3,
            {
                "prompt_pass": False,
                "instructions_passed": 1,
                "instructions_total": 2,
                "prompt": "x" * 100,
            },
        )
        await on_progress(3, 3, {"is_error": True, "prompt": "bad"})
        return BenchmarkResult(
            "ifeval",
            50,
            "50%",
            "Weak",
            details={
                "total": 3,
                "prompts_passed": 1,
                "errors": 1,
                "answered": 2,
                "completion_rate": 66.67,
                "prompt_accuracy_ci95": [6.3, 79.3],
                "prompt_accuracy": 50.0,
                "instructions_passed": 3,
                "instructions_total": 4,
                "instruction_accuracy": 75.0,
            },
            duration_seconds=1,
            total_tokens=10,
        )

    async def mmlu_pro_run(self, adapter, *, on_progress=None, **kw):
        await on_progress(
            1,
            3,
            {
                "correct": True,
                "subject": "math",
                "question": "q",
                "extracted_answer": "A",
                "ground_truth": "A",
            },
        )
        await on_progress(2, 3, {"correct": False, "subject": "math", "question": "x" * 100})
        await on_progress(3, 3, {"is_error": True, "subject": "math", "question": "bad"})
        return BenchmarkResult(
            "mmlu-pro",
            50,
            "50%",
            "Weak",
            details={
                "total": 3,
                "correct": 1,
                "errors": 1,
                "answered": 2,
                "completion_rate": 66.67,
                "accuracy_ci95": [6.2, 79.1],
                "dataset": "clean",
                "dataset_repo": "adamallcock/mmlu-pro-clean",
                "categories": {"math": {"accuracy": 50.0}},
            },
            duration_seconds=1,
            total_tokens=10,
        )

    for cls, run in (
        (GSM8KPlugin, gsm_run),
        (MMLUPlugin, mmlu_run),
        (MMLUProPlugin, mmlu_pro_run),
        (IFEvalPlugin, ifeval_run),
    ):
        monkeypatch.setattr(cls, "run", run)
        monkeypatch.setattr(cls, "render_report_section", lambda self, result: ["report"])
    monkeypatch.setattr(
        "tool_eval_bench.application.mode_runs.with_config_fingerprint", lambda value, *_: value
    )
    persisted: list[dict] = []
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", persisted.append)
    args = argparse.Namespace(
        gsm8k_shots=1,
        gsm8k_limit=3,
        gsm8k_shuffle=True,
        mmlu_shots=1,
        mmlu_limit=3,
        mmlu_subjects="STEM",
        mmlu_pro_shots=1,
        mmlu_pro_limit=3,
        mmlu_pro_subjects="math",
        mmlu_pro_dataset="clean",
        ifeval_limit=3,
        seed=1,
        parallel=2,
        temperature=0.0,
        timeout=1.0,
    )
    from tool_eval_bench.cli import plugin_accuracy

    console = Console(record=True, width=180)

    plugin_accuracy.run_gsm8k_benchmark(
        console, "m", "Display", "url", None, args, output_dir=str(tmp_path)
    )
    plugin_accuracy.run_mmlu_benchmark(
        console, "m", "Display", "url", None, args, output_dir=str(tmp_path)
    )
    plugin_accuracy.run_mmlu_pro_benchmark(
        console, "m", "Display", "url", None, args, output_dir=str(tmp_path)
    )
    plugin_accuracy.run_ifeval_benchmark(
        console, "m", "Display", "url", None, args, output_dir=str(tmp_path)
    )

    assert [item["run_type"] for item in persisted] == ["gsm8k", "mmlu", "mmlu-pro", "ifeval"]
    output = console.export_text()
    assert "MMLU-Pro Accuracy:" in output
    assert "IFEval Prompt Accuracy" in output
    # The MMLU result above carries no interval, so its line must not show one.
    interval_lines = [line for line in output.splitlines() if "95% interval" in line]
    assert [line.split(":")[0].strip() for line in interval_lines] == [
        "GSM8K Accuracy",
        "MMLU-Pro Accuracy",
        "IFEval Prompt Accuracy",
    ]
    assert [line.split("interval ")[1].strip() for line in interval_lines] == [
        "6.1% to 79.2%",
        "6.2% to 79.1%",
        "6.3% to 79.3%",
    ]
    assert persisted[0]["scores"]["accuracy_ci95"] == [6.1, 79.2]
    assert output.count("counted in accuracy; 2/3 answered") == 4
    assert "excluded from accuracy" not in output
    assert all(item["scores"]["completion_rate"] == 66.67 for item in persisted)


@pytest.mark.asyncio
async def test_parallel_plugins_isolate_on_progress_errors_and_cancel_decision_unsupported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import asyncio
    import json
    import logging

    from tests.test_needle import _cases as _needle_cases
    from tests.test_toolscale import _catalog_data
    from tests.test_toolscale import _items as _ts_items
    from tool_eval_bench.domain.decision import DecisionUnsupportedError
    from tool_eval_bench.plugins.decision.plugin import _run_cases
    from tool_eval_bench.plugins.decision.typed_decisions import dataset_info
    from tool_eval_bench.plugins.needle.plugin import NeedlePlugin
    from tool_eval_bench.plugins.toolscale.catalog import parse_catalog
    from tool_eval_bench.plugins.toolscale.plugin import ToolscalePlugin

    async def failing_progress(*args: object, **kwargs: object) -> None:
        raise RuntimeError("progress ui boom at http://user:pw@host:8000/v1")

    async def cancelling_progress(*args: object, **kwargs: object) -> None:
        raise asyncio.CancelledError

    caplog.set_level(logging.WARNING)

    gsm_items = [
        GSM8KItem(index=0, question="2+2?", raw_answer="#### 4", ground_truth=4.0),
        GSM8KItem(index=1, question="3+3?", raw_answer="#### 6", ground_truth=6.0),
    ]
    gsm_res = await GSM8KPlugin().run(
        MockAdapter("#### 4"),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items=gsm_items,
        concurrency=2,
        on_progress=failing_progress,
    )
    assert len(gsm_res.item_results) == 2

    mmlu_items = [MMLUItem(0, "q", "anatomy", ["a", "b", "c", "d"], 0)]
    mmlu_res = await MMLUPlugin().run(
        MockAdapter("The answer is A."),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items={"test": mmlu_items, "dev": []},
        concurrency=2,
        on_progress=failing_progress,
    )
    assert len(mmlu_res.item_results) == 1

    ifeval_items = [IFEvalItem(0, "Write one sentence.", [], [])]
    ifeval_res = await IFEvalPlugin().run(
        MockAdapter("Hello."),
        model="m",
        base_url="http://localhost:8000",
        _preloaded_items=ifeval_items,
        concurrency=2,
        on_progress=failing_progress,
    )
    assert len(ifeval_res.item_results) == 1

    needle_res = await NeedlePlugin().run(
        MockAdapter("needle"),
        model="m",
        base_url="http://localhost:8000",
        cases=_needle_cases((0.5,)),
        concurrency=2,
        on_progress=failing_progress,
    )
    assert len(needle_res.item_results) == 1

    ts_catalog = parse_catalog(json.dumps(_catalog_data()).encode(), source="custom")
    ts_items = _ts_items(ts_catalog, counts=[1], cues=["literal"])[:1]
    ts_res = await ToolscalePlugin().run(
        MockAdapter("none"),
        model="m",
        base_url="http://localhost:8000",
        items=ts_items,
        catalog=ts_catalog,
        concurrency=2,
        on_progress=failing_progress,
    )
    assert len(ts_res.item_results) == 1

    assert "pw" not in caplog.text
    assert caplog.text.count("progress callback failed:") == 6

    with pytest.raises(asyncio.CancelledError):
        await GSM8KPlugin().run(
            MockAdapter("#### 4"),
            model="m",
            base_url="http://localhost:8000",
            _preloaded_items=gsm_items[:1],
            concurrency=2,
            on_progress=cancelling_progress,
        )

    # R7.7: DecisionUnsupportedError cancels remaining queued tasks immediately.
    from tests.test_decision_typed import _hand_case

    cases = [_hand_case(f"c{i}", "alpha") for i in range(12)]
    calls = 0

    async def aborting_decide(*args: object, **kwargs: object) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(0)
            raise DecisionUnsupportedError("not supported")
        await asyncio.Event().wait()

    with pytest.raises(DecisionUnsupportedError):
        await _run_cases(cases, dataset_info(), aborting_decide, concurrency=2, on_progress=None)
    # Remaining queued cases are cancelled immediately rather than draining all 12.
    assert calls <= 3


def test_plugin_lifecycle_makes_live_transient_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from io import StringIO

    from rich.console import Console

    from tool_eval_bench.cli.plugin_lifecycle import run_plugin_session
    from tool_eval_bench.cli.plugin_progress import PluginProgressDisplay

    displays: list[PluginProgressDisplay] = []
    orig_enter = PluginProgressDisplay.__enter__

    def track_enter(self: PluginProgressDisplay) -> PluginProgressDisplay:
        displays.append(self)
        return orig_enter(self)

    orig_transient: list[bool] = []
    buf = StringIO()
    console = Console(file=buf, width=120, no_color=True)

    async def failing_plugin(on_progress: Any) -> None:
        await on_progress(1, 3, {"correct": True, "question": "{braces}"})
        orig_transient.append(displays[-1]._live.transient)
        raise RuntimeError("abort mid run")

    monkeypatch.setattr(PluginProgressDisplay, "__enter__", track_enter)
    with pytest.raises(SystemExit):
        run_plugin_session(
            console,
            benchmark_name="GSM8K",
            adapter=object(),
            total=3,
            run_plugin=failing_plugin,
            format_progress=lambda d, c, info: ("stat", f"detail {d}"),
            format_finish=lambda r: (3, "done"),
        )

    assert orig_transient == [False]
    assert displays[-1]._live.transient is True


@pytest.mark.parametrize(
    ("successes", "total", "z", "expected"),
    [
        (math.nan, 10.0, 1.96, (0.0, 0.0)),
        (math.inf, 10.0, 1.96, (0.0, 0.0)),
        (-math.inf, 10.0, 1.96, (0.0, 0.0)),
        (5.0, math.nan, 1.96, (0.0, 0.0)),
        (5.0, math.inf, 1.96, (0.0, 0.0)),
        (5.0, -math.inf, 1.96, (0.0, 0.0)),
        (5.0, 10.0, math.nan, (0.0, 0.0)),
        (5.0, 10.0, math.inf, (0.0, 0.0)),
        (5.0, 10.0, -math.inf, (0.0, 0.0)),
        (5.0, 0.0, 1.96, (0.0, 0.0)),
        (5.0, -5.0, 1.96, (0.0, 0.0)),
        (5.0, 10.0, -1.96, (0.0, 0.0)),
        (-10.0, 10.0, 1.96, (0.0, 27.8)),
        (15.0, 10.0, 1.96, (72.2, 100.0)),
        (5.0, 1.0, 1e200, (0.0, 100.0)),
        (5.0, 10.0, 0.0, (50.0, 50.0)),
    ],
)
def test_wilson_interval_edge_cases(
    successes: float, total: float, z: float, expected: tuple[float, float]
) -> None:
    assert wilson_interval(successes, total, z) == expected


@given(
    successes=st.floats(allow_nan=True, allow_infinity=True),
    total=st.floats(allow_nan=True, allow_infinity=True),
    z=st.floats(allow_nan=True, allow_infinity=True),
)
@settings(max_examples=80, deadline=None)
def test_wilson_interval_properties(successes: float, total: float, z: float) -> None:
    lo, hi = wilson_interval(successes, total, z)
    assert math.isfinite(lo) and math.isfinite(hi)
    assert 0.0 <= lo <= hi <= 100.0
    if (
        not (math.isfinite(successes) and math.isfinite(total) and math.isfinite(z))
        or total <= 0
        or z < 0
    ):
        assert (lo, hi) == (0.0, 0.0)
    else:
        clamped = min(total, max(0.0, successes))
        assert (lo, hi) == wilson_interval(clamped, total, z)


def test_display_lifecycle_guards_and_mark_aborted() -> None:
    from io import StringIO

    from rich.console import Console

    from tool_eval_bench.cli.plugin_progress import (
        DisplayLifecycle,
        PluginProgressDisplay,
        ProgressTally,
        status_icon,
    )

    console = Console(file=StringIO(), width=120, no_color=True)
    display = PluginProgressDisplay(console, total=2)
    assert display.phase is DisplayLifecycle.IDLE
    with pytest.raises(RuntimeError, match="idle"):
        display.advance(1, 2, stats="s")
    with pytest.raises(RuntimeError, match="idle"):
        display.finish(completed=2, stats="s")

    with display:
        assert display.phase is DisplayLifecycle.ACTIVE
        with pytest.raises(RuntimeError, match="active"):
            display.__enter__()
        display.advance(1, 2, stats="s")
        display.finish(completed=2, stats="done")
        assert display.phase is DisplayLifecycle.FINISHED
        display.mark_aborted()
        assert display.phase is DisplayLifecycle.FINISHED and display._live.transient is False
        with pytest.raises(RuntimeError, match="finished"):
            display.advance(2, 2, stats="late")

    aborted = PluginProgressDisplay(console, total=1)
    with aborted:
        aborted.mark_aborted()
        assert aborted.phase is DisplayLifecycle.ABORTED
        assert aborted._live.transient is True
        with pytest.raises(RuntimeError, match="aborted"):
            aborted.finish(completed=1, stats="done")

    tally = ProgressTally()
    tally.record({"outcome": "error", "correct": True})
    tally.record({"outcome": "truncated", "correct": True})
    tally.record({"outcome": "correct", "is_error": True})
    assert (tally.correct, tally.wrong, tally.errors) == (1, 1, 1)
    assert status_icon({"outcome": "error", "correct": True}) == "[yellow]⚠[/]"
    assert (
        status_icon({"outcome": "truncated", "prompt_pass": True}, key="prompt_pass") == "[red]✗[/]"
    )
    assert status_icon({"outcome": "correct", "found": False}, key="found") == "[green]✓[/]"


def test_stratified_sample_balances_groups_deterministically() -> None:
    from tool_eval_bench.plugins._runner import stratified_sample

    items = [("b", 0), ("a", 1), ("b", 2), ("a", 3), ("c", 4), ("b", 5)]
    assert stratified_sample(items, lambda it: it[0], 0) == items
    assert stratified_sample(items, lambda it: it[0], 10) == items
    # Quotas for limit=4 on {a:2, b:3, c:1}: base {a:1, b:2, c:0}, remainders a=2, c=4, b=0 -> +c.
    assert stratified_sample(items, lambda it: it[0], 4) == [("b", 0), ("a", 1), ("b", 2), ("c", 4)]


@pytest.mark.asyncio
async def test_run_concurrent_items_bounded_pool_order_and_clamping() -> None:
    import asyncio

    from tool_eval_bench.plugins._runner import run_concurrent_items

    # Empty input returns immediately without invoking evaluate_item.
    called = False

    async def fail_if_called(idx: int, item: int) -> int:
        nonlocal called
        called = True
        return item

    assert (
        await run_concurrent_items(
            [], concurrency=4, plugin_name="test", evaluate_item=fail_if_called
        )
        == []
    )
    assert not called

    # Non-positive concurrency clamps to 1 worker instead of deadlocking.
    for bad_concurrency in (0, -3):
        in_flight = 0
        max_in_flight = 0

        async def eval_clamped(idx: int, item: int) -> int:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return item * 2

        out = await run_concurrent_items(
            [1, 2, 3],
            concurrency=bad_concurrency,
            plugin_name="test",
            evaluate_item=eval_clamped,
        )
        assert out == [2, 4, 6]
        assert max_in_flight == 1

    # Large sweep bounds live asyncio tasks to concurrency rather than N, while preserving order.
    baseline_tasks = len(asyncio.all_tasks())
    peak_tasks = baseline_tasks
    in_flight = 0
    max_in_flight = 0
    progress_events: list[tuple[int, int, dict[str, int]]] = []

    async def eval_large(idx: int, item: int) -> list[dict[str, int]]:
        nonlocal in_flight, max_in_flight, peak_tasks
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        peak_tasks = max(peak_tasks, len(asyncio.all_tasks()))
        # Yield selectively so items finish out of order.
        if item % 2 == 0:
            await asyncio.sleep(0)
        in_flight -= 1
        return [{"idx": idx, "val": item}]

    async def record_progress(done: int, total: int, info: dict[str, Any]) -> None:
        progress_events.append((done, total, info))

    results = await run_concurrent_items(
        list(range(500)),
        concurrency=4,
        plugin_name="test",
        evaluate_item=eval_large,
        on_progress=record_progress,
        progress_total=500,
        progress_items=lambda row: row,
    )
    assert [row[0]["val"] for row in results] == list(range(500))
    assert max_in_flight <= 4
    assert peak_tasks - baseline_tasks <= 4
    assert [done for done, _, _ in progress_events] == list(range(1, 501))
    assert all(total == 500 for _, total, _ in progress_events)


@pytest.mark.asyncio
async def test_run_concurrent_items_crash_fallback_abort_and_cancellation() -> None:
    import asyncio

    from tool_eval_bench.plugins._runner import run_concurrent_items

    # 1. Recoverable item crash uses on_crash fallback and skips on_progress for that item.
    progress_seen: list[int] = []

    async def eval_with_crash(idx: int, item: int) -> dict[str, Any]:
        if item == 1:
            raise ValueError("item boom")
        return {"item": item, "ok": True}

    async def on_prog(done: int, total: int, info: dict[str, Any]) -> None:
        progress_seen.append(info["item"])

    rows = await run_concurrent_items(
        [0, 1, 2],
        concurrency=2,
        plugin_name="test",
        evaluate_item=eval_with_crash,
        on_crash=lambda item, exc: {"item": item, "ok": False, "error": str(exc)},
        on_progress=on_prog,
    )
    assert rows == [
        {"item": 0, "ok": True},
        {"item": 1, "ok": False, "error": "item boom"},
        {"item": 2, "ok": True},
    ]
    assert sorted(progress_seen) == [0, 2]

    # 2. If progress_items raises after ordered[idx] is set, keep the evaluated row.
    fallback_called = False

    def unused_fallback(item: int, exc: Exception) -> dict[str, Any]:
        nonlocal fallback_called
        fallback_called = True
        return {"item": item, "ok": False}

    def broken_progress_items(row: dict[str, Any]) -> list[dict[str, Any]]:
        raise RuntimeError("bad progress_items")

    kept = await run_concurrent_items(
        [0],
        concurrency=1,
        plugin_name="test",
        evaluate_item=eval_with_crash,
        on_crash=unused_fallback,
        on_progress=on_prog,
        progress_items=broken_progress_items,
    )
    assert kept == [{"item": 0, "ok": True}]
    assert not fallback_called

    # 3. Exception raised inside on_crash itself aborts and cancels sibling workers.
    sibling_cancelled = asyncio.Event()
    sibling_started = asyncio.Event()

    async def eval_crash_and_block(idx: int, item: int) -> int:
        if idx == 0:
            await sibling_started.wait()
            raise ValueError("trigger on_crash")
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise
        return item

    def exploding_on_crash(item: int, exc: Exception) -> int:
        raise RuntimeError("on_crash exploded")

    with pytest.raises(RuntimeError, match="on_crash exploded"):
        await run_concurrent_items(
            [0, 1, 2],
            concurrency=2,
            plugin_name="test",
            evaluate_item=eval_crash_and_block,
            on_crash=exploding_on_crash,
        )
    assert sibling_cancelled.is_set()

    # 4. abort_exceptions records first_abort before cancelling sibling workers so sibling
    # CancelledError never masks it, and a sibling that swallows CancelledError exits early.
    class _CustomAbort(Exception):
        pass

    started = 0
    swallow_started = asyncio.Event()

    async def eval_abort_with_swallowing_sibling(idx: int, item: int) -> int:
        nonlocal started
        started += 1
        if idx == 0:
            await swallow_started.wait()
            raise _CustomAbort("primary abort")
        swallow_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Deliberately swallow cancellation once to verify the worker loop checks
            # first_abort before pulling another item from work_iter.
            return -1
        return item

    with pytest.raises(_CustomAbort, match="primary abort"):
        await run_concurrent_items(
            list(range(10)),
            concurrency=2,
            plugin_name="test",
            evaluate_item=eval_abort_with_swallowing_sibling,
            on_crash=lambda item, exc: -2,
            abort_exceptions=(_CustomAbort,),
        )
    assert started == 2

    # 5. Non-Exception BaseException aborts and cancels siblings even when on_crash is set.
    class _FatalSignal(BaseException):
        pass

    fatal_sibling_cancelled = asyncio.Event()
    fatal_sibling_started = asyncio.Event()

    async def eval_fatal(idx: int, item: int) -> int:
        if idx == 0:
            await fatal_sibling_started.wait()
            raise _FatalSignal("fatal")
        fatal_sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            fatal_sibling_cancelled.set()
            raise
        return item

    with pytest.raises(_FatalSignal, match="fatal"):
        await run_concurrent_items(
            [0, 1, 2],
            concurrency=2,
            plugin_name="test",
            evaluate_item=eval_fatal,
            on_crash=lambda item, exc: -1,
        )
    assert fatal_sibling_cancelled.is_set()

    # 6. External cancellation of run_concurrent_items cancels and drains active workers.
    workers_entered = asyncio.Event()
    entered_count = 0
    cleaned_up = 0

    async def eval_wait_forever(idx: int, item: int) -> int:
        nonlocal entered_count, cleaned_up
        entered_count += 1
        if entered_count == 2:
            workers_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            cleaned_up += 1
            raise
        return item

    outer = asyncio.create_task(
        run_concurrent_items(
            [0, 1, 2, 3],
            concurrency=2,
            plugin_name="test",
            evaluate_item=eval_wait_forever,
        )
    )
    await workers_entered.wait()
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer
    assert cleaned_up == 2


def test_raise_for_transport_error_outcomes() -> None:
    from tool_eval_bench.domain.plugin import TransportRejectedError, raise_for_transport_error

    ok = ChatCompletionResult(content="valid answer")
    assert raise_for_transport_error(ok) is ok

    long_error = "[server error 401] " + ("x" * 250)
    rejected = ChatCompletionResult(content=long_error, transport_error_status=401)
    with pytest.raises(TransportRejectedError) as exc_info:
        raise_for_transport_error(rejected)
    assert str(exc_info.value) == f"server rejected the request with HTTP 401: {long_error[:200]}"

    malformed = ChatCompletionResult(content="[malformed response]", malformed=True)
    with pytest.raises(TransportRejectedError, match="not valid JSON"):
        raise_for_transport_error(malformed)


@pytest.mark.asyncio
async def test_run_concurrent_items_reraises_cancelled_error_and_aborts_siblings() -> None:
    import asyncio

    from tool_eval_bench.plugins._runner import run_concurrent_items

    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()
    on_crash_called = False

    async def eval_item(idx: int, item: int) -> int:
        if idx == 0:
            await sibling_started.wait()
            raise asyncio.CancelledError("worker cancelled")
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise
        return item

    def record_crash(item: int, exc: Exception) -> int:
        nonlocal on_crash_called
        on_crash_called = True
        return -1

    with pytest.raises(asyncio.CancelledError, match="worker cancelled"):
        await run_concurrent_items(
            [0, 1, 2],
            concurrency=2,
            plugin_name="test",
            evaluate_item=eval_item,
            on_crash=record_crash,
        )
    assert sibling_cancelled.is_set()
    assert not on_crash_called
