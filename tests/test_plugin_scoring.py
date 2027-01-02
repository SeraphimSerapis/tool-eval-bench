"""Scoring contracts shared by the accuracy plugins (GSM8K, MMLU, IFEval, needle)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from rich.console import Console

from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.plugin import (
    BenchmarkPlugin,
    BenchmarkResult,
    ParsedThinkOutput,
    final_answer_text,
    parse_thinking,
    strip_thinking,
)
from tool_eval_bench.domain.plugin import (
    final_answer_text as plugin_answer_text,
)
from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem
from tool_eval_bench.plugins.gsm8k.evaluator import (
    evaluate_answer as gsm8k_eval,
)
from tool_eval_bench.plugins.gsm8k.evaluator import (
    extract_answer as gsm8k_extract,
)
from tool_eval_bench.plugins.gsm8k.plugin import GSM8KPlugin
from tool_eval_bench.plugins.gsm8k.plugin import _rating_for_accuracy as gsm8k_rate
from tool_eval_bench.plugins.ifeval.dataset import IFEvalItem
from tool_eval_bench.plugins.ifeval.plugin import IFEvalPlugin
from tool_eval_bench.plugins.ifeval.plugin import _rating_for_accuracy as ifeval_rate
from tool_eval_bench.plugins.mmlu.dataset import CATEGORIES, SUBJECT_CATEGORIES, MMLUItem
from tool_eval_bench.plugins.mmlu.evaluator import (
    evaluate_answer as mmlu_eval,
)
from tool_eval_bench.plugins.mmlu.evaluator import (
    extract_answer as mmlu_extract,
)
from tool_eval_bench.plugins.mmlu.plugin import (
    MMLUPlugin,
    resolve_subjects,
    select_items,
)
from tool_eval_bench.plugins.mmlu.plugin import (
    _rating_for_accuracy as mmlu_rate,
)
from tool_eval_bench.plugins.mmlu_pro.dataset import (
    CATEGORIES as MMLU_PRO_CATEGORIES,
)
from tool_eval_bench.plugins.mmlu_pro.dataset import (
    DATASET_REVISIONS as MMLU_PRO_REVISIONS,
)
from tool_eval_bench.plugins.mmlu_pro.dataset import (
    MMLUProItem,
)
from tool_eval_bench.plugins.mmlu_pro.evaluator import (
    evaluate_answer as mmlu_pro_eval,
)
from tool_eval_bench.plugins.mmlu_pro.evaluator import (
    extract_answer as mmlu_pro_extract,
)
from tool_eval_bench.plugins.mmlu_pro.plugin import (
    MMLUProPlugin,
    resolve_categories,
)
from tool_eval_bench.plugins.mmlu_pro.plugin import (
    _rating_for_accuracy as mmlu_pro_rate,
)
from tool_eval_bench.plugins.mmlu_pro.plugin import (
    select_items as mmlu_pro_select_items,
)
from tool_eval_bench.plugins.needle.haystack import build_cases
from tool_eval_bench.plugins.needle.plugin import NeedlePlugin

_G = lambda i=0, gt=42.0: GSM8KItem(i, f"q{i}", f"#### {int(gt)}", float(gt))  # noqa: E731
_M = lambda i=0, s="anatomy", a=0: MMLUItem(i, f"q{i}", s, ["w", "x", "y", "z"], a)  # noqa: E731
_MP = lambda i=0, c="biology", a=0, n=10: MMLUProItem(  # noqa: E731
    i, f"q{i}", c, [f"opt{j}" for j in range(n)], a
)
_IFEVAL_ITEMS = [
    IFEvalItem(1, "Write a haiku without commas.", ["punctuation:no_comma"], [{}]),
    IFEvalItem(
        2,
        "Answer in under 50 words.",
        ["length_constraints:number_words"],
        [{"num_words": 50, "relation": "less than"}],
    ),
]


def _http_adapter(handler: Any) -> OpenAICompatibleAdapter:
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return adapter


@pytest.fixture(
    params=[
        lambda r: httpx.Response(401, json={"error": {"message": "Invalid API key 401"}}),
        lambda r: httpx.Response(200, text="<html>proxy</html>"),
    ],
    ids=["rejected", "malformed"],
)
def failing_adapter(request):
    return _http_adapter(request.param)


class _FixedAdapter:
    def __init__(self, result: ChatCompletionResult) -> None:
        self.result = result

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        return self.result


def _mmlu_pool(counts: dict[str, int]) -> list[MMLUItem]:
    items: list[MMLUItem] = []
    for subj, n in counts.items():
        items.extend(_M(len(items), subj) for _ in range(n))
    return items


@pytest.mark.asyncio
async def test_failed_requests_are_errors_not_graded(failing_adapter):
    rg = await GSM8KPlugin().run(
        failing_adapter,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items=[GSM8KItem(0, "How many?", "#### 401", 401.0)],
    )
    assert (rg.details["errors"], rg.details["correct"], rg.details["status"]) == (
        1,
        0,
        "incomplete",
    )

    rm = await MMLUPlugin().run(
        failing_adapter,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items={"test": [_M(0, "anatomy")], "dev": []},
    )
    assert (rm.details["errors"], rm.details["correct"]) == (1, 0) and rm.item_results[0][
        "is_error"
    ] is True

    rmp = await MMLUProPlugin().run(
        failing_adapter,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items={"test": [_MP(0, "biology")], "validation": []},
    )
    assert (rmp.details["errors"], rmp.details["correct"]) == (1, 0) and rmp.item_results[0][
        "is_error"
    ] is True
    assert "**Server errors**: 1" in "\n".join(MMLUProPlugin().render_report_section(rmp))

    ri = await IFEvalPlugin().run(
        failing_adapter, model="m", base_url="http://x", _preloaded_items=_IFEVAL_ITEMS
    )
    assert (ri.details["errors"], ri.details["prompts_passed"]) == (2, 0)

    rn = await NeedlePlugin().run(
        failing_adapter, model="m", base_url="http://x", cases=build_cases([1024], [0.5], seed=1)
    )
    assert (rn.details["errors"], rn.details["retrieved"]) == (1, 0)


def test_final_answer_text_and_strip_thinking():
    assert plugin_answer_text is final_answer_text
    raw = ChatCompletionResult(content="<think>thought</think>\n42", finish_reason="stop")
    assert final_answer_text(raw) == "42" and raw.content == "<think>thought</think>\n42"

    for content, reasoning, reason, exp in [
        ("B", "A", "length", "B"),
        ("", "#### 4", "stop", "#### 4"),
        ("", "#### 4", None, "#### 4"),
        ("", "so far 12", "length", None),
        ("\n", "so far 12", "length", None),
        (" \n", "#### 4", "stop", "#### 4"),
        ("<think>#### 12</think>", None, "stop", "#### 12"),
        ("<think>#### 12</think>", None, "length", None),
        ("<think>plan</think>Result: <think>recheck</think>42", None, "stop", "Result: 42"),
        ("<think>part 1</think>  <think>#### 7</think>\n", None, "stop", "part 1\n#### 7"),
        ("<think>part 1</think>  <think>#### 7</think>\n", None, "length", None),
        ("<think>cut off mid-thought 42", None, "length", None),
        ("Answer: C\n<think>post-answer scratchpad", None, "length", "Answer: C"),
        ("<think>unfinished", "#### 4", "stop", "#### 4"),
        ("", "<think>inner</think>#### 8", "stop", "#### 8"),
        ("  [no content: MAX_TOKENS]", "partial thought", "length", None),
        (" \n[no content: refusal (cyber)]", None, "refusal", ""),
        ("\t[no content: empty]", "#### 9", "stop", "#### 9"),
        ("<think>ans</think>\n<think>unfinished", None, "stop", ""),
        ("<think>done</think><think>unfinished", None, "stop", ""),
        ("<think>done</think><think>unfinished", "#### 4", "stop", "#### 4"),
        ("<think>   </think>", "#### 4", "stop", "#### 4"),
        ("<think>ans</think>\n<think>unfinished", None, "length", None),
    ]:
        assert (
            final_answer_text(
                ChatCompletionResult(content=content, reasoning=reasoning, finish_reason=reason)
            )
            == exp
        )

    assert strip_thinking('<THINK mode="fast">step 1</THINK>Answer: B') == "Answer: B"
    assert strip_thinking("Answer: C\n<think>post") == "Answer: C"
    assert strip_thinking("<think>done</think>   ", fallback_to_thought=False) is None
    assert strip_thinking("<think>done</think>   ", fallback_to_thought=True) == "done"
    assert strip_thinking("<think>unfinished reasoning", fallback_to_thought=False) is None
    assert strip_thinking("<think>unfinished reasoning", fallback_to_thought=True) == ""
    assert (
        strip_thinking("<think>ans</think>\n<think>unfinished", fallback_to_thought=False) is None
    )
    assert strip_thinking("<think>ans</think>\n<think>unfinished", fallback_to_thought=True) == ""
    assert strip_thinking("<think>done</think><think>unfinished", fallback_to_thought=False) is None
    assert strip_thinking("<think>done</think><think>unfinished", fallback_to_thought=True) == ""
    assert strip_thinking("<think>  </think><think>unfinished", fallback_to_thought=True) == ""
    for literal in (
        "The answer is 42.",
        "<thinking>keep me</thinking> 42",
        "if a < think and b > 0: return 42",
    ):
        assert strip_thinking(literal) == literal
        assert (
            final_answer_text(ChatCompletionResult(content=literal, finish_reason="stop"))
            == literal
        )


@pytest.mark.asyncio
async def test_truncated_turns_and_empty_selection(monkeypatch):
    trunc_12 = _FixedAdapter(
        ChatCompletionResult(content="", reasoning="First, 12 apples, then", finish_reason="length")
    )
    rg = await GSM8KPlugin().run(
        trunc_12, model="m", base_url="http://x", n_shots=0, _preloaded_items=[_G(0, 12)]
    )
    assert (rg.details["correct"], rg.details["truncated"], rg.details["errors"]) == (0, 1, 0)
    assert (
        rg.item_results[0]["truncated"] is True
        and rg.item_results[0]["extraction_method"] == "truncated"
    )
    assert "**Truncated**: 1" in "\n".join(GSM8KPlugin().render_report_section(rg))

    trunc_a = _FixedAdapter(
        ChatCompletionResult(content="", reasoning="Option A looks", finish_reason="length")
    )
    rm = await MMLUPlugin().run(
        trunc_a,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items={"test": [_M(0, "anatomy")], "dev": []},
    )
    assert (rm.details["correct"], rm.details["truncated"]) == (0, 1) and rm.item_results[0][
        "truncated"
    ] is True
    assert "**Truncated**: 1" in "\n".join(MMLUPlugin().render_report_section(rm))

    rmp = await MMLUProPlugin().run(
        trunc_a,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items={"test": [_MP(0, "biology")], "validation": []},
    )
    assert (rmp.details["correct"], rmp.details["truncated"]) == (0, 1) and rmp.item_results[0][
        "truncated"
    ] is True
    assert "**Truncated**: 1" in "\n".join(MMLUProPlugin().render_report_section(rmp))

    trunc_i = _FixedAdapter(
        ChatCompletionResult(content="", reasoning="no commas here", finish_reason="length")
    )
    ri = await IFEvalPlugin().run(
        trunc_i, model="m", base_url="http://x", _preloaded_items=_IFEVAL_ITEMS
    )
    assert (
        ri.details["prompts_passed"],
        ri.details["truncated"],
        ri.details["instructions_passed"],
        ri.details["instructions_total"],
    ) == (0, 2, 0, 2)
    assert ri.details["constraint_types"]["punctuation:no_comma"]["passed"] == 0
    assert "**Truncated**: 2" in "\n".join(IFEvalPlugin().render_report_section(ri))

    ok = await GSM8KPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="", reasoning="#### 12", finish_reason="stop")),
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items=[_G(0, 12)],
    )
    assert (ok.details["correct"], ok.details["truncated"]) == (1, 0)

    with pytest.raises(ValueError, match="no questions"):
        await GSM8KPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="#### 1")),
            model="m",
            base_url="http://x",
            _preloaded_items=[],
        )
    with pytest.raises(ValueError, match="no prompts"):
        await IFEvalPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="ok")),
            model="m",
            base_url="http://x",
            _preloaded_items=[],
        )
    with pytest.raises(ValueError, match="no questions"):
        await MMLUPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="A")),
            model="m",
            base_url="http://x",
            subjects=["philosophy"],
            _preloaded_items={"test": [_M(0, "anatomy")], "dev": []},
        )
    with pytest.raises(ValueError, match="no questions"):
        await MMLUProPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="A")),
            model="m",
            base_url="http://x",
            subjects=["philosophy"],
            _preloaded_items={"test": [_MP(0, "biology")], "validation": []},
        )

    from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin
    from tool_eval_bench.plugins.mmlu_pro import plugin as mmlu_pro_plugin

    monkeypatch.setattr(
        mmlu_plugin, "load_dataset", lambda *a, **k: pytest.fail("unexpected download")
    )
    monkeypatch.setattr(
        mmlu_pro_plugin, "load_dataset", lambda *a, **k: pytest.fail("unexpected download")
    )
    with pytest.raises(ValueError, match="anatomyy"):
        await MMLUPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="A")),
            model="m",
            base_url="http://x",
            subjects=["anatomyy"],
        )
    with pytest.raises(ValueError, match="astrology"):
        await MMLUProPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="A")),
            model="m",
            base_url="http://x",
            subjects=["astrology"],
        )


@pytest.mark.asyncio
async def test_mmlu_resolve_subjects_and_select_items():
    stem = {s for s, cat in SUBJECT_CATEGORIES.items() if cat == "STEM"}
    assert resolve_subjects(["stem"]) == stem and resolve_subjects(["STEM"]) == stem
    assert resolve_subjects(["anatomy"]) == {"anatomy"} and resolve_subjects(["Anatomy"]) == {
        "anatomy"
    }
    with pytest.raises(ValueError) as exc:
        resolve_subjects(["anatomy", "astrology"])
    msg = str(exc.value)
    assert "astrology" in msg and "STEM" in msg and "anatomy" in msg.split("Subjects:")[1]

    counts = {"abstract_algebra": 100, "anatomy": 135, "astronomy": 152, "virology": 166}
    pool = _mmlu_pool(counts)
    selected = select_items(pool, None, 50)
    assert {s: sum(1 for it in selected if it.subject == s) for s in counts} == {
        "abstract_algebra": 9,
        "anatomy": 12,
        "astronomy": 14,
        "virology": 15,
    }
    assert len(selected) == 50 and [it.index for it in selected] == sorted(
        it.index for it in selected
    )
    assert [it.index for it in selected if it.subject == "anatomy"] == list(range(100, 112))
    assert [
        it.subject for it in select_items(_mmlu_pool({"anatomy": 1, "virology": 1}), None, 1)
    ] == ["anatomy"]
    assert select_items(pool, None, 37) == select_items(pool, None, 37)
    filt = select_items(pool, ["anatomy", "virology"], 10)
    assert {it.subject for it in filt} == {"anatomy", "virology"} and len(filt) == 10
    for lim in (0, 553, 1000):
        assert select_items(pool, None, lim) == pool

    res = await MMLUPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="A")),
        model="m",
        base_url="http://x",
        n_shots=0,
        limit=4,
        _preloaded_items={"test": _mmlu_pool({"anatomy": 4, "virology": 4}), "dev": []},
    )
    assert (res.details["total"], res.details["sampling"]) == (4, "stratified")
    assert {r["subject"] for r in res.item_results} == {"anatomy", "virology"}


@pytest.mark.asyncio
async def test_run_identity_and_pinned_revision(monkeypatch, tmp_path):
    from tool_eval_bench.plugins.gsm8k import dataset as gsm8k_dataset

    items = [_G(i, i) for i in range(20)]

    async def run_g(**kw):
        return await GSM8KPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="#### 0")),
            model="m",
            base_url="http://x",
            n_shots=0,
            limit=5,
            _preloaded_items=items,
            **kw,
        )

    first = await run_g(shuffle=True)
    seed = first.details["shuffle_seed"]
    assert isinstance(seed, int)
    replay = await run_g(shuffle=True, seed=seed)
    assert replay.details["items_sha256"] == first.details["items_sha256"]
    assert [r["index"] for r in replay.item_results] == [r["index"] for r in first.item_results]
    assert (await run_g(shuffle=True, seed=42)).details["shuffle_seed"] == 42
    assert (await run_g()).details["shuffle_seed"] is None

    a, b, c = await run_g(), await run_g(), await run_g(shuffle=True, seed=3)
    assert a.details["items_sha256"] == b.details["items_sha256"] != c.details["items_sha256"]

    test = [_M(0, "anatomy")]
    m_a = await MMLUPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="A")),
        model="m",
        base_url="http://x",
        n_shots=1,
        _preloaded_items={"test": test, "dev": [_M(100, "anatomy")]},
    )
    m_b = await MMLUPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="A")),
        model="m",
        base_url="http://x",
        n_shots=1,
        _preloaded_items={"test": test, "dev": [_M(101, "anatomy")]},
    )
    assert m_a.details["items_sha256"] != m_b.details["items_sha256"]

    monkeypatch.chdir(tmp_path)
    assert (await run_g()).details["dataset_revision"] == "unknown"
    monkeypatch.setattr(gsm8k_dataset, "_download_dataset", lambda **_kw: ([_G(0, 1)], "datasets"))
    gsm8k_dataset.load_dataset()
    assert gsm8k_dataset.dataset_revision() == gsm8k_dataset._REVISION


def _parse(tmp_path, *flags):
    from tool_eval_bench.cli.legacy_parser import _make_parser

    return _make_parser().parse_args([*flags, "--output-dir", str(tmp_path)])


def test_cli_validation_and_config_fingerprints(monkeypatch, tmp_path):
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli import plugin_accuracy, plugin_datasets

    monkeypatch.setattr(
        plugin_datasets,
        "load_dataset_with_progress",
        lambda *a, **k: pytest.fail("unexpected download"),
    )
    for bad_flag, expected in [("anatomy,anatomyy", "anatomyy"), (" , ", "at least one")]:
        con = Console(record=True, width=400)
        with pytest.raises(SystemExit) as exited:
            plugin_accuracy.run_mmlu_benchmark(
                con,
                "m",
                "M",
                "http://x/v1",
                None,
                _parse(tmp_path, "--mmlu-only", "--mmlu-subjects", bad_flag),
                output_dir=str(tmp_path),
            )
        assert exited.value.code == 1 and expected in con.export_text()

    async def fake_mmlu(self, adapter, **kwargs):
        return BenchmarkResult(
            "mmlu",
            100.0,
            "100%",
            "★★★★★ Excellent",
            details={"total": 1, "correct": 1, "errors": 0, "answered": 1},
        )

    async def fake_gsm8k(self, adapter, **kwargs):
        return BenchmarkResult(
            "gsm8k",
            100.0,
            "100%",
            "★★★★★ Excellent",
            details={"total": 1, "correct": 1, "errors": 0, "answered": 1, "shuffle_seed": None},
        )

    monkeypatch.setattr(
        plugin_datasets, "load_dataset_with_progress", lambda *a, **k: [_M(0, "anatomy")]
    )
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", persisted.append)

    monkeypatch.setattr(MMLUPlugin, "run", fake_mmlu)
    for flag in ("STEM", "stem, STEM"):
        plugin_accuracy.run_mmlu_benchmark(
            Console(record=True),
            "m",
            "M",
            "http://x/v1",
            None,
            _parse(tmp_path, "--mmlu-only", "--mmlu-subjects", flag),
            output_dir=str(tmp_path),
        )
    assert [r["config"]["subjects"] for r in persisted] == ["stem", "stem"]
    assert (
        persisted[0]["config"]["config_fingerprint"] == persisted[1]["config"]["config_fingerprint"]
    )

    persisted.clear()
    monkeypatch.setattr(GSM8KPlugin, "run", fake_gsm8k)
    args_g = _parse(tmp_path, "--gsm8k-only")
    for extra in (None, {"top_k": 20}):
        plugin_accuracy.run_gsm8k_benchmark(
            Console(record=True),
            "m",
            "M",
            "http://x/v1",
            None,
            args_g,
            extra_params=extra,
            output_dir=str(tmp_path),
        )
    assert [r["config"]["extra_params"] for r in persisted] == [None, {"top_k": 20}]
    assert (
        persisted[0]["config"]["config_fingerprint"] != persisted[1]["config"]["config_fingerprint"]
    )


@pytest.mark.asyncio
async def test_negative_params_unclosed_think_parallel_errors_and_redaction(monkeypatch):
    adapter = _FixedAdapter(
        ChatCompletionResult(
            content="<think>I think the answer is 12, A, K7QM-2XPD-9WLR", finish_reason="length"
        )
    )
    for plugin in (GSM8KPlugin(), MMLUPlugin(), MMLUProPlugin(), IFEvalPlugin()):
        with pytest.raises(ValueError, match="limit"):
            await plugin.run(adapter, model="m", base_url="http://x", limit=-1)
    for plugin in (GSM8KPlugin(), MMLUPlugin(), MMLUProPlugin()):
        with pytest.raises(ValueError, match="n_shots"):
            await plugin.run(adapter, model="m", base_url="http://x", n_shots=-1)
    with pytest.raises(ValueError, match="n_shots"):
        await MMLUProPlugin().run(adapter, model="m", base_url="http://x", n_shots=6)
    with pytest.raises(ValueError, match="Unknown MMLU-Pro dataset"):
        await MMLUProPlugin().run(adapter, model="m", base_url="http://x", dataset="bogus")

    assert (
        await GSM8KPlugin().run(
            adapter, model="m", base_url="http://x", n_shots=0, _preloaded_items=[_G(0, 12)]
        )
    ).details["truncated"] == 1
    assert (
        await MMLUPlugin().run(
            adapter,
            model="m",
            base_url="http://x",
            n_shots=0,
            _preloaded_items={"test": [_M(0, "anatomy")], "dev": []},
        )
    ).details["truncated"] == 1
    i_res = await IFEvalPlugin().run(
        adapter, model="m", base_url="http://x", _preloaded_items=[_IFEVAL_ITEMS[0]]
    )
    assert (i_res.details["prompts_passed"], i_res.details["truncated"]) == (0, 1)
    assert (
        await NeedlePlugin().run(
            adapter, model="m", base_url="http://x", cases=build_cases([1024], [0.5], seed=1)
        )
    ).details["retrieved"] == 0

    items = [_G(0, 2), _G(1, 4)]

    async def on_prog(done, total, row):
        if row["index"] == 1:
            raise RuntimeError("progress crash for http://user:pw@host:8000/v1")

    res = await GSM8KPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="#### 2", finish_reason="stop")),
        model="m",
        base_url="http://x",
        n_shots=0,
        concurrency=2,
        on_progress=on_prog,
        _preloaded_items=items,
    )
    assert (
        len(res.item_results),
        res.details["total"],
        res.details["correct"],
        res.details["errors"],
    ) == (2, 2, 1, 0)

    class _BoomAdapter:
        async def chat_completion(self, **kw):
            raise AssertionError("not reached")

    async def broken_eval(self, ad, *, item, **kw):
        if item.index == 1:
            raise RuntimeError("boom at http://user:pw@host:8000/v1")
        return {
            "index": item.index,
            "question": item.question,
            "correct": True,
            "ground_truth": item.ground_truth,
            "extracted_answer": 2.0,
            "extraction_method": "marker",
            "model_response": "#### 2",
            "tokens": 5,
        }

    monkeypatch.setattr(GSM8KPlugin, "_evaluate_one", broken_eval)
    crashed = await GSM8KPlugin().run(
        _BoomAdapter(),
        model="m",
        base_url="http://x",
        n_shots=0,
        concurrency=2,
        _preloaded_items=items,
    )
    assert (len(crashed.item_results), crashed.details["correct"], crashed.details["errors"]) == (
        2,
        1,
        1,
    )
    err = crashed.item_results[1]
    assert (
        err["is_error"] is True
        and "pw" not in err["error"]
        and "http://***:8000/v1" in err["error"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plugin_name", ["gsm8k", "mmlu", "mmlu-pro", "ifeval", "needle", "toolscale"]
)
async def test_cancelled_error_propagates_at_concurrency_2(plugin_name):
    from tool_eval_bench.plugins.toolscale.catalog import load_builtin_catalog
    from tool_eval_bench.plugins.toolscale.grid import build_items
    from tool_eval_bench.plugins.toolscale.plugin import ToolscalePlugin

    class _CancellingAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            self.calls += 1
            if self.calls == 2:
                raise asyncio.CancelledError("user cancelled")
            await asyncio.sleep(0)
            return ChatCompletionResult(content="#### 1", finish_reason="stop")

    ad = _CancellingAdapter()
    with pytest.raises(asyncio.CancelledError):
        if plugin_name == "gsm8k":
            await GSM8KPlugin().run(
                ad,
                model="m",
                base_url="http://x",
                n_shots=0,
                concurrency=2,
                _preloaded_items=[_G(0, 1), _G(1, 2)],
            )
        elif plugin_name == "mmlu":
            await MMLUPlugin().run(
                ad,
                model="m",
                base_url="http://x",
                n_shots=0,
                concurrency=2,
                _preloaded_items={"test": [_M(0, "anatomy"), _M(1, "anatomy")], "dev": []},
            )
        elif plugin_name == "mmlu-pro":
            await MMLUProPlugin().run(
                ad,
                model="m",
                base_url="http://x",
                n_shots=0,
                concurrency=2,
                _preloaded_items={
                    "test": [_MP(0, "biology"), _MP(1, "biology")],
                    "validation": [],
                },
            )
        elif plugin_name == "ifeval":
            await IFEvalPlugin().run(
                ad, model="m", base_url="http://x", concurrency=2, _preloaded_items=_IFEVAL_ITEMS
            )
        elif plugin_name == "needle":
            await NeedlePlugin().run(
                ad,
                model="m",
                base_url="http://x",
                concurrency=2,
                cases=build_cases([1024], [0.0, 1.0], seed=1),
            )
        else:
            cat = load_builtin_catalog()
            ts = build_items(cat, counts=[4], similarities=["distinct"], limit=2, trials=1, seed=1)
            await ToolscalePlugin().run(
                ad, model="m", base_url="http://x", concurrency=2, items=ts, catalog=cat
            )


@pytest.mark.asyncio
async def test_mmlu_builds_messages_lazily_inside_semaphore(monkeypatch):
    from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin

    orig = mmlu_plugin.build_messages
    built, first, release = 0, asyncio.Event(), asyncio.Event()

    def tracking_build(*a, **k):
        nonlocal built
        built += 1
        return orig(*a, **k)

    monkeypatch.setattr(mmlu_plugin, "build_messages", tracking_build)

    class _PausingAdapter:
        calls = 0

        async def chat_completion(self, **kw):
            self.calls += 1
            if self.calls == 1:
                first.set()
                await release.wait()
            return ChatCompletionResult(content="A", finish_reason="stop")

    task = asyncio.create_task(
        MMLUPlugin().run(
            _PausingAdapter(),
            model="m",
            base_url="http://x",
            n_shots=0,
            concurrency=1,
            _preloaded_items={"test": [_M(i, "anatomy") for i in range(3)], "dev": []},
        )
    )
    await first.wait()
    await asyncio.sleep(0)
    assert built == 1
    release.set()
    assert (await task).details["total"] == 3 and built == 3


def test_plugin_ratings_and_registry():
    from tool_eval_bench.plugins.registry import available_plugins, get_plugin

    for fn, cases in [
        (
            gsm8k_rate,
            [
                (100.0, "Excellent"),
                (90.0, "Excellent"),
                (89.9, "Good"),
                (75.0, "Good"),
                (74.9, "Adequate"),
                (65.0, "Adequate"),
                (45.0, "Weak"),
                (20.0, "Poor"),
                (0.0, "Poor"),
            ],
        ),
        (mmlu_rate, [(90.0, "Excellent"), (75.0, "Good"), (20.0, "Poor")]),
        (
            mmlu_pro_rate,
            [
                (85.0, "Excellent"),
                (70.0, "Good"),
                (55.0, "Adequate"),
                (40.0, "Weak"),
                (20.0, "Poor"),
            ],
        ),
        (ifeval_rate, [(90.0, "Excellent"), (20.0, "Poor")]),
    ]:
        for score, exp in cases:
            assert exp in fn(score)

    d = BenchmarkResult(
        "test",
        85.5,
        "85.5%",
        "★★★★ Good",
        {"correct": 171, "total": 200},
        [{"index": 0, "correct": True}],
        {"dataset": "test"},
        123.456,
        50000,
    ).to_dict()
    assert (
        d["plugin_name"],
        d["score"],
        d["rating"],
        d["duration_seconds"],
        d["total_tokens"],
    ) == ("test", 85.5, "★★★★ Good", 123.46, 50000)
    p = get_plugin("gsm8k")
    assert (
        isinstance(p, BenchmarkPlugin)
        and p.name == "gsm8k"
        and p.description
        and "gsm8k" in available_plugins()
    )
    mp = get_plugin("mmlu-pro")
    assert (
        isinstance(mp, BenchmarkPlugin)
        and mp.name == "mmlu-pro"
        and "10-choice" in mp.description
        and "mmlu-pro" in available_plugins()
    )
    with pytest.raises(KeyError, match="Unknown benchmark plugin"):
        get_plugin("nonexistent")


def _sample_report(plugin_name: str, passed: int, total: int):
    acc = passed / total * 100
    if plugin_name == "gsm8k":
        items = [
            {
                "index": i,
                "question": f"Q{i}?",
                "correct": i < passed,
                "ground_truth": float(i + 1),
                "extracted_answer": float(i + 1) if i < passed else None,
                "extraction_method": "marker" if i < passed else "none",
                "model_response": f"Resp {i}",
            }
            for i in range(total)
        ]
        return GSM8KPlugin(), BenchmarkResult(
            "gsm8k",
            acc,
            f"{acc:.1f}% ({passed}/{total})",
            gsm8k_rate(acc),
            {
                "correct": passed,
                "total": total,
                "accuracy": round(acc, 2),
                "n_shots": 8,
                "dataset_size": 1319,
            },
            items,
            {"dataset": "openai/gsm8k"},
            45.0,
            5000,
        )
    if plugin_name == "mmlu":
        items = [
            {
                "index": i,
                "subject": "abstract_algebra",
                "category": "STEM",
                "question": f"Z_{i + 2}?",
                "correct": i < passed,
                "ground_truth": "B" if i < passed else "C",
                "extracted_answer": "B" if i < passed else None,
                "extraction_method": "exact" if i < passed else "none",
                "model_response": "B" if i < passed else "...",
            }
            for i in range(total)
        ]
        return MMLUPlugin(), BenchmarkResult(
            "mmlu",
            acc,
            f"{acc:.1f}% ({passed}/{total})",
            mmlu_rate(acc),
            {
                "correct": passed,
                "total": total,
                "accuracy": round(acc, 2),
                "n_shots": 5,
                "dataset_size": 14042,
                "categories": {
                    "STEM": {"correct": passed, "total": total, "accuracy": round(acc, 1)}
                },
                "extraction_methods": {"exact": passed, "none": total - passed},
            },
            items,
            {"dataset": "cais/mmlu"},
            60.0,
            10000,
        )
    if plugin_name == "mmlu-pro":
        items = [
            {
                "question_id": i,
                "category": "biology",
                "question": f"Q{i}?",
                "correct": i < passed,
                "ground_truth": "I" if i < passed else "J",
                "extracted_answer": "I" if i < passed else None,
                "extraction_method": "answer_pattern" if i < passed else "none",
                "model_response": "The answer is (I)." if i < passed else "...",
            }
            for i in range(total)
        ]
        return MMLUProPlugin(), BenchmarkResult(
            "mmlu-pro",
            acc,
            f"{acc:.1f}% ({passed}/{total})",
            mmlu_pro_rate(acc),
            {
                "correct": passed,
                "total": total,
                "accuracy": round(acc, 2),
                "n_shots": 5,
                "dataset": "clean",
                "dataset_repo": "adamallcock/mmlu-pro-clean",
                "dataset_size": 10689,
                "categories": {
                    "biology": {"correct": passed, "total": total, "accuracy": round(acc, 1)}
                },
                "extraction_methods": {"answer_pattern": passed, "none": total - passed},
            },
            items,
            {"dataset": "adamallcock/mmlu-pro-clean", "dataset_variant": "clean"},
            60.0,
            10000,
        )
    items = [
        {
            "key": i,
            "prompt": f"Write {i + 10} words.",
            "prompt_pass": i < passed,
            "instructions_passed": int(i < passed),
            "instructions_total": 1,
            "instruction_details": [
                {
                    "id": "length_constraints:number_words",
                    "passed": i < passed,
                    "error": None if i < passed else "Short",
                }
            ],
            "model_response": "Long enough." if i < passed else "Short.",
        }
        for i in range(total)
    ]
    return IFEvalPlugin(), BenchmarkResult(
        "ifeval",
        acc,
        f"Prompt: {acc:.1f}%",
        ifeval_rate(acc),
        {
            "prompts_passed": passed,
            "total": total,
            "prompt_accuracy": round(acc, 2),
            "instruction_accuracy": round(acc, 2),
            "instructions_passed": passed,
            "instructions_total": total,
            "dataset_size": 541,
            "constraint_types": {
                "length_constraints:number_words": {
                    "passed": passed,
                    "total": total,
                    "accuracy": round(acc, 1),
                }
            },
        },
        items,
        {"dataset": "google/IFEval"},
        30.0,
        5000,
    )


@pytest.mark.parametrize("plugin_name", ["gsm8k", "mmlu", "mmlu-pro", "ifeval"])
def test_plugin_report_rendering(plugin_name):
    plugin, partial = _sample_report(plugin_name, 5, 10)
    txt = "\n".join(plugin.render_report_section(partial))
    assert (
        "50.0%" in txt
        and ("5,000" in txt or "10,000" in txt)
        and "Error Analysis" in txt
        and "Detailed Failure Samples" in txt
        and "**Model response:**" in txt
    )

    plugin, perfect = _sample_report(plugin_name, 10, 10)
    perf_txt = "\n".join(plugin.render_report_section(perfect))
    assert "Error Analysis" not in perf_txt and "Failed " not in perf_txt

    t25 = "\n".join(
        _sample_report(plugin_name, 0, 25)[0].render_report_section(
            _sample_report(plugin_name, 0, 25)[1]
        )
    )
    assert "25 total" in t25 and "| 24 |" in t25 and "<details>" not in t25

    t35 = "\n".join(
        _sample_report(plugin_name, 0, 35)[0].render_report_section(
            _sample_report(plugin_name, 0, 35)[1]
        )
    )
    assert "<details>" in t35 and "Show all 35 failures" in t35 and "</details>" in t35


@pytest.mark.asyncio
async def test_ifeval_error_and_crash_populate_instruction_details(monkeypatch):
    from tool_eval_bench.plugins.ifeval import evaluator as ifeval_eval
    from tool_eval_bench.plugins.ifeval import plugin as ifeval_mod

    orig_eval = ifeval_eval.evaluate_prompt
    items = [
        IFEvalItem(0, "P0", ["punctuation:no_comma"], [{}]),
        IFEvalItem(
            1,
            "P1",
            ["change_case:english_capital", "length_constraints:number_words"],
            [{}, {"num_words": 5, "relation": "at least"}],
        ),
        IFEvalItem(2, "P2", ["startend:quotation"], [{}]),
    ]

    class _Adapter:
        async def chat_completion(self, *, messages, **kw):
            p = messages[0]["content"]
            if p == "P0":
                return ChatCompletionResult(content="CLEAN NO COMMA", finish_reason="stop")
            if p == "P1":
                raise RuntimeError("transport failure")
            return ChatCompletionResult(content='"quoted"', finish_reason="stop")

    def boom_on_p2(content, iids, kw, prompt=""):
        if prompt == "P2":
            raise ValueError("crash")
        return orig_eval(content, iids, kw, prompt=prompt)

    monkeypatch.setattr(ifeval_mod, "evaluate_prompt", boom_on_p2)
    d = (
        await IFEvalPlugin().run(
            _Adapter(), model="m", base_url="http://x", concurrency=2, _preloaded_items=items
        )
    ).details
    assert d["errors"] == 2 and d["instructions_total"] == 4
    assert (
        sum(s["total"] for s in d["constraint_types"].values()) == 4
        and d["constraint_types"]["startend:quotation"]["total"] == 1
    )


@pytest.mark.parametrize(
    ("text", "expected_val", "expected_method"),
    [
        ("Some reasoning steps...\n#### 42", 42.0, "marker"),
        ("The profit is 70,000 dollars.\n#### 70,000", 70_000.0, "marker"),
        ("2% of 372520 is 7450.4\n#### 7450.4", 7450.4, "marker"),
        ("The loss was 5 dollars.\n#### -5", -5.0, "marker"),
        ("She makes $18 every day.\n#### 18", 18.0, "marker"),
        ("Step 1: 16 - 3 - 4 = 9\nStep 2: 9 * 2 = 18\n#### 18\n", 18.0, "marker"),
        ("The answer is 999, but actually\n#### 42", 42.0, "marker"),
        ("3 * 6 = 18\n#### 18\n\nQ: Tom has 40 apples...\nA: 40 + 2 = 42\n#### 42", 18.0, "marker"),
        ("After all the math, the answer is 18.", 18.0, "answer_pattern"),
        ("answer = 42", 42.0, "answer_pattern"),
        ("Final answer: 99", 99.0, "answer_pattern"),
        ("Therefore, the answer is $18.", 18.0, "answer_pattern"),
        (
            "Let me check if the answer is 12. No, recount: the answer is 15.",
            15.0,
            "answer_pattern",
        ),
        ("The answer is -10 degrees, a drop of 10 from 0.", -10.0, "answer_pattern"),
        ("First we get 100, then subtract 30, giving us 70", 70.0, "last_number"),
        ("She saves 25%.", 25.0, "last_number"),
        ("It took 15km", 15.0, "last_number"),
        ("Total per hour:\n- 18", 18.0, "last_number"),
        ("#### Step 1\n5*3=15\n#### 15\nHope this helps with 2 things", 15.0, "marker"),
        (r"Therefore we obtain \boxed{42}.", 42.0, "boxed"),
        (r"First \boxed{10}, wait actually \boxed{-1,250.5}", -1250.5, "boxed"),
        (r"Result: \boxed{\text{\$18}}", 18.0, "boxed"),
        ("#### **42**", 42.0, "marker"),
        ("#### 25%", 25.0, "marker"),
        ("The answer is $-18.", -18.0, "answer_pattern"),
        ("The answer is -$18.", -18.0, "answer_pattern"),
        ("Net balance: €1,250.50", 1250.5, "last_number"),
        (
            "<think>#### 999\nthe answer is 888</think>\nThe answer is **42**.",
            42.0,
            "answer_pattern",
        ),
        # Usual answer phrasings, with another number after the answer.
        ("The answer is: 18. I checked it 2 ways.", 18.0, "answer_pattern"),
        ("The final answer is 18 dollars for the 3 days.", 18.0, "answer_pattern"),
        ("The correct answer is 18, not 20.", 18.0, "answer_pattern"),
        ("The final answer is: **$18** (from step 2)", 18.0, "answer_pattern"),
        ("**The answer is:** 18 over 3 days", 18.0, "answer_pattern"),
        ("**Answer:** 18 eggs, 3 per day", 18.0, "answer_pattern"),
        ("**Final Answer**: 18\n\nLet me verify: 9*2=18, 20-2.", 18.0, "answer_pattern"),
        ("**Final Answer:**\n\n18 eggs over 3 days", 18.0, "answer_pattern"),
        ("The final answer is 12. Wait, the final answer is 15, not 9.", 15.0, "answer_pattern"),
        # The phrase introduces a calculation or a list, so its first number is not the answer.
        ("The answer is: 9 * 2 = 18", 18.0, "last_number"),
        ("**Answer:** 9 eggs * $2 = $18", 18.0, "last_number"),
        ("**Answer:**\n1. She has 9 eggs.\n2. She earns 18", 18.0, "last_number"),
        # Hardened edge cases: indented/bold numbered lists, long/parenthesized calculations,
        # newline answers with a period, same-line verification equations, and omitted "The".
        ("**Answer:**\n  1. She has 9 eggs.\n  2. She earns 18", 18.0, "last_number"),
        ("**Answer:**\n**1.** Step one has 9.\n**2.** Final total is 18.", 18.0, "last_number"),
        ("The answer is:\n  1) First step gives 9.\n  2) Total is 18.", 18.0, "last_number"),
        ("The answer is: " + "9 + " * 25 + "0 = 100", 100.0, "last_number"),
        ("The answer is: 9 * (2 + 1) = 27", 27.0, "last_number"),
        ("**Answer:**\n18. I checked it 2 ways.", 18.0, "answer_pattern"),
        ("The final answer is 18 (since 9 * 2 = 18) for 3 days.", 18.0, "answer_pattern"),
        ("**Answer:** 18, because 3 * 6 = 18, not 20.", 18.0, "answer_pattern"),
        ("Final answer is 18 dollars for the 3 days.", 18.0, "answer_pattern"),
        ("Correct answer is 18, not 20.", 18.0, "answer_pattern"),
        ("Her answer is 3 more than Bob's, so 18.", 18.0, "last_number"),
        # LaTeX digit grouping, on each of the four extraction paths.
        (r"The barn holds \boxed{70{,}000} bales.", 70_000.0, "boxed"),
        (r"\boxed{70\,000}", 70_000.0, "boxed"),
        (r"\boxed{70,\!000}", 70_000.0, "boxed"),
        (r"\boxed{\$1{,}234{,}567}", 1_234_567.0, "boxed"),
        (r"\boxed{-1{,}250.50}", -1250.5, "boxed"),
        (r"#### 70{,}000", 70_000.0, "marker"),
        (r"The answer is 70{,}000.", 70_000.0, "answer_pattern"),
        (r"So the barn holds 70{,}000 bales", 70_000.0, "last_number"),
        # An escaped dollar sign, and a boxed unit, with more numbers after them.
        ("#### \\$18\nThat covers all 7 days.", 18.0, "marker"),
        (r"#### $\$18$ over 7 days", 18.0, "marker"),
        (r"The answer is \$18, not 5.", 18.0, "answer_pattern"),
        (r"The answer is $\$18$, not 5.", 18.0, "answer_pattern"),
        (r"The answer is -\$18.", -18.0, "answer_pattern"),
        (r"\boxed{18 \text{ dollars}} over 7 days", 18.0, "boxed"),
        (r"\boxed{18\,\text{cm}} for each of the 7 shelves", 18.0, "boxed"),
        (r"\boxed{\textbf{18}}", 18.0, "boxed"),
        # Boxed assignments and equations resolve directly from their right-hand side.
        (r"\boxed{x = 18}", 18.0, "boxed"),
        (r"\boxed{3 + 4 = 7}", 7.0, "boxed"),
        # A fraction is its value.
        (r"\boxed{\frac{1}{2}}", 0.5, "boxed"),
        (r"\boxed{\frac{1}{-2}}", -0.5, "boxed"),
        (r"\boxed{\frac{-1}{-2}}", 0.5, "boxed"),
        (r"\boxed{\dfrac{1{,}000}{4}}", 250.0, "boxed"),
        (r"\boxed{1{,}000\frac{1}{2}}", 1000.5, "boxed"),
        (r"\boxed{-5\frac{1}{2}}", -5.5, "boxed"),
        (r"\boxed{5 \frac{1}{2}}", 5.5, "boxed"),
        (r"\boxed{£\frac{1}{2}} over 7", 0.5, "boxed"),
        (r"\boxed{-\$\frac{1}{2}} over 7", -0.5, "boxed"),
        ("#### 1/2", 0.5, "marker"),
        ("#### 5  1/2", 5.5, "marker"),
        ("#### 1,000 1/2", 1000.5, "marker"),
        ("#### 5 1/2 cups of the 9", 5.5, "marker"),
        (r"#### 5\frac{1}{2} cups of the 9", 5.5, "marker"),
        (r"#### \frac{1}{2} cups of the 9", 0.5, "marker"),
        (r"#### -\$\frac{1}{2}", -0.5, "marker"),
        ("The answer is 1/2.", 0.5, "answer_pattern"),
        (r"The answer is $\frac{3}{4}$.", 0.75, "answer_pattern"),
        (r"The answer is $5\frac{1}{2}$.", 5.5, "answer_pattern"),
        (r"Total is $5\frac{1}{2}$", 5.5, "last_number"),
        (r"Total is $-5\frac{1}{2}$", -5.5, "last_number"),
        (r"Total is 18, \frac{1}{2}", 0.5, "last_number"),
        # Not fractions or digit groups: these read as they did before.
        ("The answer is 18\n1/2 of them are red.", 18.0, "answer_pattern"),
        ("The answer is 12/25/2020", 12.0, "answer_pattern"),
        (r"#### \frac{3}{2} \times 12 = 18", 18.0, "last_number"),
        (r"#### 5\frac{1}{2} \times 2 = 11", 11.0, "last_number"),
        ("#### 18/day", 18.0, "marker"),
        (r"12\,34", 34.0, "last_number"),
        (r"Codes 70{,}0005", 5.0, "last_number"),
        (r"Codes 1234{,}567", 567.0, "last_number"),
        # Finite fraction parts whose quotient or sum overflows float stay unextracted.
        (r"\boxed{\frac{1" + "0" * 308 + r"}{0.1}}", None, "none"),
        ("#### 1" + "0" * 308 + "/0.1", None, "none"),
        (r"\boxed{1" + "0" * 308 + r" \frac{1" + "0" * 308 + r"}{1}}", None, "none"),
        ("I cannot solve this problem.", None, "none"),
        ("", None, "none"),
        ("   \n\n  ", None, "none"),
    ],
)
def test_gsm8k_extract_answer(text, expected_val, expected_method):
    val, method = gsm8k_extract(text)
    assert method == expected_method
    if expected_val is None:
        assert val is None
    else:
        assert val == pytest.approx(expected_val) and gsm8k_eval(text, expected_val).correct is True


@pytest.mark.parametrize(
    ("text", "other_numbers"),
    [
        (r"Of 9 bales, \boxed{70{,}000}", [0, 9, 70]),
        (r"Of 9 bales, 70{,}000", [0, 9, 70]),
        (r"Of 9 pies, \boxed{\frac{1}{2}}", [0, 1, 2, 9, 12]),
        (r"Of 9 pies, \boxed{1/2}", [0, 1, 2, 9, 12]),
        ("Of 9 pies.\n#### 1/2", [0, 1, 2, 9, 12]),
        ("Of 9 pies.\n#### 5 1/2", [0, 1, 2, 5, 9, 51]),
        ("Of 9 pies.\n#### 5  1/2", [0, 1, 2, 5, 9, 51]),
        ("Of 9 pies, the answer is 1/2.", [0, 1, 2, 9, 12]),
        (r"Of 9 pies, each gets \frac{1}{2}", [0, 1, 2, 9, 12]),
        (r"Of 9 pies, \boxed{\frac{5}{0}}", [0, 5, 9]),
        ("Of 9 pies.\n#### 5/0", [0, 9]),
        (r"Of 9 pies, \boxed{18 \text{ slices}} in 7 boxes", [7, 9]),
        ("Of 9 pies, \\boxed{1/" + "3" * 400 + "}", [0, 1, 3]),
        ("Of 9 pies, \\boxed{\\frac{1}{" + "3" * 400 + "}}", [0, 1, 3, 9]),
        (r"Of 9 pies, \boxed{\frac{1" + "0" * 308 + r"}{0.1}}", [0, 1, 9]),
        (r"Of 9 pies, \boxed{\frac{1}{-2}}", [0, 1, 2, -2, 9]),
        (r"Total is $-5\frac{1}{2}$", [0.5, 1, 2, 5, -5]),
        ("Of 9 pies, " + "3" * 400, [0, 3, 9]),
    ],
)
def test_gsm8k_never_credits_a_number_the_reply_did_not_answer(text, other_numbers):
    assert [n for n in other_numbers if gsm8k_eval(text, float(n)).correct] == []


def test_gsm8k_evaluate_answer_cases():
    for text, gt, ok, val, method in [
        ("#### 42", 42.0, True, 42.0, "marker"),
        ("#### 43", 42.0, False, 43.0, "marker"),
        ("#### 7450.4", 7450.4, True, 7450.4, "marker"),
        ("#### 7500", 7450.4, False, 7500.0, "marker"),
        ("#### 70,000", 70000.0, True, 70000.0, "marker"),
        ("#### 0", 0.0, True, 0.0, "marker"),
        ("#### -15", -15.0, True, -15.0, "marker"),
        ("#### \u221218", 18.0, False, -18.0, "marker"),
        ("The answer is $\u221218.", -18.0, True, -18.0, "answer_pattern"),
        ("Balance: \u221218", -18.0, True, -18.0, "last_number"),
        ("\\boxed{\u221218}", -18.0, True, -18.0, "boxed"),
        ("the answer is 42", 42.0, True, 42.0, "answer_pattern"),
        ("I don't know", 42.0, False, None, "none"),
        ("no number here", 99.0, False, None, "none"),
    ]:
        r = gsm8k_eval(text, gt)
        assert (r.correct, r.extracted_answer, r.extraction_method, r.ground_truth) == (
            ok,
            val,
            method,
            gt,
        )


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("B", ("B", "exact")),
        ("c", ("C", "exact")),
        ("A.", ("A", "exact")),
        ("(D)", ("D", "exact")),
        ("**B**", ("B", "exact")),
        ("**(D)**", ("D", "exact")),
        ("`A`", ("A", "exact")),
        ("<think>Maybe A or C? Answer: A</think>\nB", ("B", "exact")),
        ("The answer is B", ("B", "answer_pattern")),
        ("After analysis, the answer is: C", ("C", "answer_pattern")),
        ("Answer: D", ("D", "answer_pattern")),
        ("Answer: (A)", ("A", "answer_pattern")),
        ("Let me think step by step.\nThe answer is A.", ("A", "answer_pattern")),
        (
            "This is a complex problem. First, we need to consider X. Then, applying theorem Y, we get Z. Therefore, the answer is D.",
            ("D", "answer_pattern"),
        ),
        ("The options are A, B, C, and D. I choose D.", ("D", "answer_pattern")),
        ("Option A is plausible, but the answer is D.", ("D", "answer_pattern")),
        ("The answer is b.", ("B", "answer_pattern")),
        ("answer: c", ("C", "answer_pattern")),
        ("The answer is (d)", ("D", "answer_pattern")),
        (r"Hence \boxed{C}.", ("C", "answer_pattern")),
        (r"Hence \boxed{\text{(b)}}.", ("B", "answer_pattern")),
        ("The answer is **D**.", ("D", "answer_pattern")),
        ("**Answer:** **A**", ("A", "answer_pattern")),
        (
            "I think the best choice here is definitely B because of the reasons stated.",
            ("B", "first_letter"),
        ),
        ("I considered A, then B, before settling on D", ("D", "last_letter")),
        ("C. Vitamin D", ("C", "first_letter")),
        ("**B.** A fall in demand", ("B", "first_letter")),
        ("(D) Both A and B", ("D", "first_letter")),
        ("C. Vitamin D\n\nThe skin makes vitamin D in sunlight.", ("C", "first_letter")),
        ("B) looks right, but only D fits all cases", ("D", "last_letter")),
        ("A. Too low\nB. Too high\nThat leaves C", ("C", "last_letter")),
        ("A. Too low at first sight, so the answer is C", ("C", "answer_pattern")),
        ("(**D**) Both A and B", ("D", "first_letter")),
        ("(D). Both A and B", ("D", "first_letter")),
        ("A. C. S. Lewis", ("A", "first_letter")),
        ("C. Vitamin D\n\nTherefore, C.", ("C", "first_letter")),
        (
            "C. Vitamin D\n\nTherefore, A is wrong because vitamin A is not made in sunlight.",
            ("C", "first_letter"),
        ),
        ("B) *looks right*, but only D fits.", ("D", "last_letter")),
        ("A. Too low\n  B. Too high\n  C. Just right", ("C", "last_letter")),
        ("A. Too low\n- B. Too high\n- C. Just right", ("C", "last_letter")),
        (
            "A. Vitamin A is fat-soluble.\nB) is also fat-soluble.\nOnly C fits.",
            ("C", "last_letter"),
        ),
        ("A. Red, B. Blue, C. Green", ("C", "last_letter")),
        ("C. Vitamin D is wrong.\n\nTherefore, B.", ("B", "last_letter")),
        ("B. F. Skinner studied operant conditioning, so D.", ("D", "last_letter")),
        ("B. F. Skinner studied operant conditioning. (D)", ("D", "last_letter")),
        ("C.\n\nReasoning: B is too small.", ("C", "first_letter")),
        ("D\n\nA, B and C are all incorrect.", ("D", "first_letter")),
        ("**(B)**\nA and C ignore the second clause.", ("B", "first_letter")),
        ("C\n\nTherefore, B.", ("B", "last_letter")),
        ("A\nB\nC", ("C", "last_letter")),
        ("C.\r\n\r\nReasoning: B is too small.", ("C", "first_letter")),
        ("C\r\n\r\nTherefore, B.\r\n", ("B", "last_letter")),
        ("A\n- B\n- C", ("C", "last_letter")),
        ("A.\n* B.\n* C.", ("C", "last_letter")),
        ("A\n• B\n• C", ("C", "last_letter")),
        ("C.\n\nReasoning: B is too small.\n\nC.", ("C", "first_letter")),
        ("**(B)**.\nA and C ignore the second clause.", ("B", "first_letter")),
        ("(C))\n\nReasoning: B is too small.", ("B", "last_letter")),
        ("The answer is a prime number.", (None, "none")),
        ("I choose a different approach here.", (None, "none")),
        ("", (None, "none")),
        ("I'm not sure about this question", (None, "none")),
        ("   ", (None, "none")),
    ],
)
def test_mmlu_extract_answer(response, expected):
    assert mmlu_extract(response) == expected


def test_mmlu_extract_letter_evaluate_subjects_and_prompts():
    from tool_eval_bench.plugins.mmlu.prompts import build_messages

    for resp, letter in [
        ("The answer is clearly B.", "B"),
        ("The answer is definitely A", "A"),
        ("Answer: Definitely (C).", "C"),
        ("The answer is a prime number, so B.", "B"),
        ("I choose b", "B"),
    ]:
        assert mmlu_extract(resp)[0] == letter

    for resp, gt, ok, ext, gt_let in [
        ("B", 1, True, "B", "B"),
        ("A", 2, False, "A", "C"),
        ("I don't know", 0, False, None, "A"),
        *[("ABCD"[i], i, True, "ABCD"[i], "ABCD"[i]) for i in range(4)],
    ]:
        r = mmlu_eval(resp, gt)
        assert (r.correct, r.extracted_answer, r.ground_truth_letter) == (ok, ext, gt_let)

    for bad_gt in (-1, 4, True):
        with pytest.raises(ValueError, match="ground_truth"):
            mmlu_eval("A", bad_gt)

    for subj, ans, let, cat in [
        ("math", 2, "C", "Other"),
        ("abstract_algebra", 0, "A", "STEM"),
        ("unknown_subject", 0, "A", "Other"),
        ("virology", 3, "D", "Other"),
    ]:
        it = MMLUItem(0, "Q?", subj, ["a", "b", "c", "d"], ans)
        assert (it.answer_letter, it.category) == (let, cat)
    assert {"STEM", "Humanities", "Social Sciences", "Other"}.issubset(CATEGORIES) and len(
        SUBJECT_CATEGORIES
    ) == 57
    stem = [s for s, c in SUBJECT_CATEGORIES.items() if c == "STEM"]
    assert len(stem) == 19 and {"abstract_algebra", "machine_learning"}.issubset(stem)
    assert (
        SUBJECT_CATEGORIES["philosophy"] == "Humanities"
        and SUBJECT_CATEGORIES["sociology"] == "Social Sciences"
    )

    item = MMLUItem(0, "What is 2+2?", "elementary_mathematics", ["3", "4", "5", "6"], 1)
    assert (
        len(build_messages(item, n_shots=0)) == 2
        and len(build_messages(item, few_shot_examples=None, n_shots=5)) == 2
    )
    ml = MMLUItem(0, "Q?", "machine_learning", ["a", "b", "c", "d"], 0)
    exs = [
        MMLUItem(i, f"Ex {i}?", "machine_learning", ["x", "y", "z", "w"], i % 4) for i in range(5)
    ]
    msgs = build_messages(ml, few_shot_examples=exs, n_shots=3)
    assert (
        len(msgs) == 8
        and "Machine Learning" in msgs[0]["content"]
        and msgs[1]["role"] == "user"
        and msgs[2]["role"] == "assistant"
    )


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("I", ("I", "exact")),
        ("j", ("J", "exact")),
        ("(H)", ("H", "exact")),
        ("**J**", ("J", "exact")),
        ("<think>Maybe (A)? Answer: A</think>\nI", ("I", "exact")),
        ("<think>The answer is (G).</think>", ("G", "answer_pattern")),
        (r"Hence \boxed{J}.", ("J", "answer_pattern")),
        (r"Hence \boxed{\text{(h)}}.", ("H", "answer_pattern")),
        ("Answer: I will check step by step. The answer is (B).", ("B", "answer_pattern")),
        ("**Final answer:** **(E)**", ("E", "answer_pattern")),
        ("Option: *(j)*", ("J", "answer_pattern")),
        ("My choice is (F).", ("F", "answer_pattern")),
        ("The answer is I.", ("I", "answer_pattern")),
        ("The answer is i.", ("I", "answer_pattern")),
        ("I choose A over B.", ("A", "answer_pattern")),
        ("The answer is clearly B.", ("B", "first_letter")),
        ("The answer is a prime number.", (None, "none")),
        ("Answer: I cannot solve this.", (None, "none")),
        ("Answer: I'm not sure.", (None, "none")),
        ("Answer: A ball rolls down.", (None, "none")),
        ("I compute x=5.\nI.", ("I", "first_letter")),
        ("I think it might be wrong.", (None, "none")),
        ("So A is right? Wait, A cannot be.", (None, "none")),
        ("So the option is A.", ("A", "answer_pattern")),
        ("I'm picking **J**.", ("J", "first_letter")),
        ("I considered (A), then (G), before settling on (J).", ("J", "last_letter")),
        ("I considered A, then G, before settling on J", ("J", "last_letter")),
        ("(C) Vitamin D", ("C", "first_letter")),
        ("(J) Both (A) and (B)", ("J", "first_letter")),
        ("**H.** Hepatitis B", ("H", "first_letter")),
        ("(B) looks right, but only (D) fits", ("D", "last_letter")),
        ("(A) Too low\n(B) Too high\nThat leaves (F)", ("F", "last_letter")),
        ("(**H**) Hepatitis B", ("H", "first_letter")),
        ("(D). Both (A) and (B)", ("D", "first_letter")),
        ("(D) All of (A), (B), and (C)", ("D", "first_letter")),
        ("(C) Vitamin D\n\nSo I recalled sunlight makes vitamin D.", ("C", "first_letter")),
        (
            "(C) Vitamin D\n\nUnlike (A) Vitamin A and (B) Vitamin B, vitamin D is made in sunlight.",
            ("C", "first_letter"),
        ),
        ("(C) Vitamin D\n\nTherefore (C).", ("C", "first_letter")),
        ("B. J. K. Rowling", ("B", "first_letter")),
        ("I. First compute the derivative.\nII. Next plug in x=2.\nSo (C).", ("C", "first_letter")),
        ("I. First step.\nII. Second step.\nResult is 5.", (None, "none")),
        ("I. Introduction\nWe get 42, so (B).", ("B", "first_letter")),
        ("(A) Both (A) and (B) fail because A is false.\nTherefore (C).", ("C", "last_letter")),
        (
            "B. F. Skinner argued that operant conditioning explains this. (D)",
            ("D", "first_letter"),
        ),
        ("J. K. Rowling wrote this series, so (B).", ("B", "first_letter")),
        ("A. Red, B. Blue, C. Green", ("C", "last_letter")),
        ("J.\n\nReasoning: (B) is too small.", ("J", "first_letter")),
        ("H\n\nA, B and C are all incorrect.", ("H", "first_letter")),
        ("C\n\nTherefore (B).", ("B", "first_letter")),
        ("J.\r\n\r\nReasoning: (B) is too small.", ("J", "first_letter")),
        ("A\nB\nC", ("C", "first_letter")),
        ("A\n- B\n- C", ("C", "first_letter")),
        ("(A)\n- (B)\n- (C)", ("C", "last_letter")),
        ("I.\nFirst step.\nII.\nSecond step.\nResult is 5.", (None, "none")),
        ("I.\nFirst step.\nII.\nSecond step gives (C).", ("C", "first_letter")),
        ("I\nFirst step.\nII\nSecond step gives (C).", ("C", "first_letter")),
        ("C.\n\nReasoning: (B) is too small, so C works.\n\nC.", ("C", "first_letter")),
        ("Equation (A) gives x=5.\nTherefore, B", ("B", "first_letter")),
        ("Equation (A) gives x=5.\nTherefore, B or C", ("C", "last_letter")),
        ("Consider (A) first.\nNo letter on the final line.", ("A", "first_letter")),
        ("Consider (A) then (B).\nNo letter on the final line.", ("B", "last_letter")),
        ("", (None, "none")),
    ],
)
def test_mmlu_pro_extract_answer(response, expected):
    assert mmlu_pro_extract(response) == expected


@pytest.mark.asyncio
async def test_mmlu_pro_evaluate_resolve_select_prompts_and_run(monkeypatch, tmp_path):
    from tool_eval_bench.plugins.mmlu_pro import dataset as mp_dataset
    from tool_eval_bench.plugins.mmlu_pro import plugin as mp_plugin
    from tool_eval_bench.plugins.mmlu_pro.prompts import (
        _format_exemplar_answer,
        _format_question,
        build_messages,
    )

    assert mmlu_pro_extract("The answer is (H).", num_options=4) == (None, "none")
    assert mmlu_pro_extract("(H) Only valid if ten", num_options=4) == (None, "none")
    assert mmlu_pro_extract("(D) Both (A) and (B)", num_options=4) == ("D", "first_letter")
    assert mmlu_pro_extract("H\n\nReasoning: (B) is right.", num_options=4) == ("B", "first_letter")
    assert mmlu_pro_extract("C\n\nElement symbol:\nH\nNot (B).", num_options=4) == (
        "C",
        "first_letter",
    )
    assert mmlu_pro_extract("Consider (A) or (H).", num_options=4) == ("A", "first_letter")
    assert mmlu_pro_extract("Option A.", num_options=1) == ("A", "first_letter")
    assert mmlu_pro_extract("Option B.", num_options=4) == ("B", "first_letter")
    for bad_num in (0, 11, True):
        with pytest.raises(ValueError, match="num_options"):
            mmlu_pro_extract("A", num_options=bad_num)

    for idx in range(10):
        letter = "ABCDEFGHIJ"[idx]
        res = mmlu_pro_eval(f"The answer is ({letter}).", idx)
        assert res.correct is True and res.ground_truth_letter == letter
    assert mmlu_pro_eval("The answer is (H).", 1, num_options=4).correct is False
    for bad_gt in (-1, 4, True):
        with pytest.raises(ValueError, match="ground_truth"):
            mmlu_pro_eval("A", bad_gt, num_options=4)

    assert resolve_categories(["computer_science", " ", " MATH "]) == {"computer science", "math"}
    with pytest.raises(ValueError) as exc_info:
        resolve_categories(["biology", "astronomy"])
    assert "astronomy" in str(exc_info.value) and "computer science" in str(exc_info.value)

    pool = [
        *(_MP(i, "biology", i % 10) for i in range(4)),
        *(_MP(10 + i, "computer science", i % 10) for i in range(6)),
    ]
    selected = mmlu_pro_select_items(pool, None, 5)
    assert len(selected) == 5
    assert sum(1 for it in selected if it.category == "biology") == 2
    assert sum(1 for it in selected if it.category == "computer science") == 3
    assert mmlu_pro_select_items(pool, ["computer_science"], 2) == pool[4:6]
    assert mmlu_pro_select_items(pool, None, 0) == pool

    item = MMLUProItem(
        1,
        "What is 2+2?",
        "math",
        ["3", "4", "5", "6"],
        1,
        cot_content="A: 2+2=4. The answer is (B).",
    )
    assert _format_question(item) == "Question: What is 2+2?\nOptions:\n(A) 3\n(B) 4\n(C) 5\n(D) 6"
    assert _format_exemplar_answer(item) == "2+2=4. The answer is (B)."
    assert (
        _format_exemplar_answer(MMLUProItem(2, "Q?", "math", ["1", "2"], 0)) == "The answer is (A)."
    )
    msgs = build_messages(item, [item], n_shots=1)
    assert len(msgs) == 4 and "math" in msgs[0]["content"]
    assert msgs[2]["content"] == "2+2=4. The answer is (B)."

    # Verify plugin run records variant metadata, dataset_size before limit, default_max_tokens,
    # exemplar-sensitive items_sha256, lazy message construction, and report rendering.
    orig_build = mp_plugin.build_messages
    built = 0

    def counting_build(*a, **k):
        nonlocal built
        built += 1
        return orig_build(*a, **k)

    monkeypatch.setattr(mp_plugin, "build_messages", counting_build)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mp_dataset,
        "_download_dataset",
        lambda split="test", dataset="original", **k: ([_MP(0, "biology")], "datasets"),
    )
    mp_dataset.load_dataset("test", dataset="clean")

    class _RecordingAdapter:
        def __init__(self, content: str) -> None:
            self.content = content
            self.calls: list[dict[str, Any]] = []

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            self.calls.append(kwargs)
            return ChatCompletionResult(content=self.content, finish_reason="stop")

    adapter = _RecordingAdapter("The answer is (B).")
    no_think_adapter = _RecordingAdapter("The answer is (B).")
    test_pool = [_MP(0, "biology", 1, 4), _MP(1, "biology", 0, 4), _MP(2, "math", 1, 4)]
    val_a = [MMLUProItem(100, "V1?", "biology", ["x", "y"], 1, "A: Step. The answer is (B).")]
    val_b = [MMLUProItem(101, "V2?", "biology", ["x", "y"], 1, "A: Step. The answer is (B).")]

    res_a = await MMLUProPlugin().run(
        adapter,
        model="m",
        base_url="http://x",
        dataset="clean",
        n_shots=1,
        limit=1,
        seed=7,
        _preloaded_items={"test": test_pool, "validation": val_a},
    )
    res_b = await MMLUProPlugin().run(
        no_think_adapter,
        model="m",
        base_url="http://x",
        dataset="clean",
        n_shots=1,
        subjects=["biology"],
        limit=1,
        extra_params={"chat_template_kwargs": {"enable_thinking": False}},
        _preloaded_items={"test": test_pool, "validation": val_b},
    )
    assert built == 2
    assert adapter.calls[0]["max_tokens"] == 16384
    assert no_think_adapter.calls[0]["max_tokens"] == 4096
    assert adapter.calls[0]["extra_params"] == {"seed": 7}
    assert res_a.plugin_name == "mmlu-pro"
    assert res_a.metadata == {
        "dataset": "adamallcock/mmlu-pro-clean",
        "dataset_variant": "clean",
        "config": "default",
    }
    assert res_a.details["dataset"] == "clean"
    assert res_a.details["dataset_repo"] == "adamallcock/mmlu-pro-clean"
    assert res_a.details["dataset_size"] == 3
    assert res_a.details["sampling"] == "stratified"
    assert res_a.details["dataset_revision"] == MMLU_PRO_REVISIONS["clean"]
    assert res_a.details["items_sha256"] != res_b.details["items_sha256"]
    assert set(MMLU_PRO_CATEGORIES) == {
        "biology",
        "business",
        "chemistry",
        "computer science",
        "economics",
        "engineering",
        "health",
        "history",
        "law",
        "math",
        "other",
        "philosophy",
        "physics",
        "psychology",
    }
    report_txt = "\n".join(MMLUProPlugin().render_report_section(res_a))
    assert "## MMLU-Pro — 10-Choice Multitask Reasoning" in report_txt
    assert "**Dataset:** adamallcock/mmlu-pro-clean (clean)" in report_txt
    wrong_res = await MMLUProPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="The answer is (C).", finish_reason="stop")),
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items={"test": [_MP(0, "biology", 0, 4)], "validation": []},
    )
    assert "**Wrong answer**: 1" in "\n".join(MMLUProPlugin().render_report_section(wrong_res))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("####\u00a0\ufe6318\r\n", (-18.0, "marker")),
        ("Answer\uff1a\u2003\uff0d18", (-18.0, "answer_pattern")),
        ("####\u202f5\u00a01/2\r", (5.5, "marker")),
        ("The\u2002answer\u2007is\uff1a\u2009\u221212.5", (-12.5, "answer_pattern")),
        ("Answer\uff1a\r1.\u00a0Step\r2.\u00a018", (18.0, "last_number")),
        ("Range: 10\u201318", (18.0, "last_number")),
        ("Total\u201418", (18.0, "last_number")),
        (r"\boxed{\textbf{18}}", (18.0, "boxed")),
    ],
)
def test_gsm8k_unicode_and_crlf_normalization(text: str, expected: tuple[float, str]) -> None:
    assert gsm8k_extract(text) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("\u00a0B\u2009", ("B", "exact")),
        ("The\u00a0answer\u202fis\uff1a\uff08B\uff09\r\n", ("B", "answer_pattern")),
        ("C\uff0e\u2003Vitamin\u2002D", ("C", "first_letter")),
        ("\uff08D\uff09\u00a0Both A and B", ("D", "first_letter")),
        ("C\uff0e\rReasoning\uff1a\u2007B is wrong.\r", ("C", "first_letter")),
    ],
)
def test_mcq_unicode_and_crlf_invariance(response: str, expected: tuple[str | None, str]) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected
    assert mmlu_pro_extract(
        "I\uff0e\rFirst step\u00a0\rII\uff0e\u2002Second step\rResult is 5.", num_options=10
    ) == (None, "none")


def test_mmlu_and_mmlu_pro_avoid_backtracking_and_fuzz_scorers() -> None:
    import math
    import time

    from hypothesis import given, settings
    from hypothesis import strategies as st

    from tool_eval_bench.plugins.mmlu_pro.dataset import ANSWER_LETTERS

    hostile = "The answer is " + "*" * 5000 + "!"
    hostile_colon = "The answer is: " + "*" * 5000 + "!"
    hostile_option = "A. X\n" + " " * 2000 + "*" * 2000 + "!\n" + ", " * 1000
    hostile_roman = "I.\n" + "II.\n" * 1000 + " " * 2000 + "*" * 2000
    hostile_gsm_calc = "The answer is: " + "1 + " * 1500 + "!"
    hostile_gsm_boxed = r"\boxed{" + "{}" * 1500 + "a"
    hostile_gsm_digits = "#### " + "9" * 4000
    hostile_gsm_spaced = "1 " + "000 " * 2000 + "0000"

    t0 = time.perf_counter()
    assert mmlu_extract(hostile) == (None, "none")
    assert mmlu_extract(hostile_colon) == (None, "none")
    assert mmlu_pro_extract(hostile) == (None, "none")
    assert mmlu_pro_extract(hostile_colon) == (None, "none")
    assert mmlu_extract(hostile_option) == ("A", "first_letter")
    assert mmlu_pro_extract(hostile_option) == ("A", "first_letter")
    assert mmlu_pro_extract(hostile_roman) == (None, "none")
    assert gsm8k_extract(hostile_gsm_calc) == (1.0, "answer_pattern")
    assert gsm8k_extract(hostile_gsm_boxed) == (None, "none")
    assert gsm8k_extract(hostile_gsm_digits) == (None, "none")
    assert gsm8k_extract(hostile_gsm_spaced) == (0.0, "last_number")
    assert time.perf_counter() - t0 < 1.5

    @settings(max_examples=80, deadline=None)
    @given(st.text(max_size=500), st.integers(min_value=1, max_value=10))
    def check(text: str, num_options: int) -> None:
        g_val, g_method = gsm8k_extract(text)
        assert g_val is None or (isinstance(g_val, float) and math.isfinite(g_val))
        assert g_method in {"marker", "boxed", "answer_pattern", "last_number", "none"}

        m_val, m_method = mmlu_extract(text)
        assert m_val is None or (len(m_val) == 1 and m_val in "ABCD")
        assert m_method in {"exact", "answer_pattern", "first_letter", "last_letter", "none"}

        mp_val, mp_method = mmlu_pro_extract(text, num_options=num_options)
        assert mp_val is None or (len(mp_val) == 1 and mp_val in ANSWER_LETTERS[:num_options])
        assert mp_method in {"exact", "answer_pattern", "first_letter", "last_letter", "none"}

    check()


@pytest.mark.parametrize(
    ("row", "pass_key", "expected"),
    [
        ({"outcome": "correct", "is_error": True, "truncated": True}, "correct", "correct"),
        ({"outcome": "error", "correct": True, "truncated": True}, "correct", "error"),
        ({"outcome": "truncated", "correct": True}, "correct", "truncated"),
        ({"outcome": "wrong_neighbour", "correct": True}, "correct", "wrong"),
        ({"is_error": True, "truncated": True, "correct": True}, "correct", "error"),
        ({"truncated": True, "correct": True}, "correct", "truncated"),
        ({"prompt_pass": True}, "prompt_pass", "correct"),
        ({"found": True}, "found", "correct"),
        ({}, "correct", "wrong"),
    ],
)
def test_classify_item_outcome_prefers_canonical_outcome_and_legacy_priority(
    row: dict[str, Any], pass_key: str, expected: str
) -> None:
    from tool_eval_bench.plugins._runner import (
        ItemOutcome,
        classify_item_outcome,
        item_outcome_fields,
    )

    assert classify_item_outcome(row, pass_key=pass_key) is ItemOutcome(expected)
    fields = item_outcome_fields(ItemOutcome(expected), pass_key=pass_key)
    assert fields["outcome"] == expected
    assert sum((fields[pass_key], fields["is_error"], fields["truncated"])) == (
        0 if expected == "wrong" else 1
    )


def test_gsm8k_report_partitions_contradictory_outcome_without_double_counting() -> None:
    contradictory = {
        "index": 0,
        "question": "q",
        "outcome": "truncated",
        "correct": True,
        "is_error": True,
        "truncated": True,
        "ground_truth": 4.0,
        "extracted_answer": 5.0,
        "extraction_method": "marker",
        "model_response": "cut off",
    }
    res = BenchmarkResult(
        plugin_name="gsm8k",
        score=0.0,
        score_label="0.0% (0/1)",
        rating="★ Poor",
        details={"correct": 0, "total": 1, "errors": 0, "truncated": 1},
        item_results=[contradictory],
    )
    report = "\n".join(GSM8KPlugin().render_report_section(res))
    assert "**Truncated**: 1" in report
    assert "**Wrong answer**" not in report
    assert "**Server errors**" not in report


def test_orphan_closing_think_handling() -> None:
    assert strip_thinking("Step 1.\n</think>\n42") == "42"
    assert strip_thinking("Step 1.\n</THINK>\n<think>Step 2.</think>\n42") == "42"
    assert strip_thinking("Only reasoning\n</think>\n", fallback_to_thought=False) is None
    assert (
        strip_thinking("Only reasoning\n</think>\n", fallback_to_thought=True) == "Only reasoning\n"
    )
    assert strip_thinking("Step 1.\n</think>\n<think>unfinished", fallback_to_thought=False) is None
    assert strip_thinking("Step 1.\n</think>\n<think>unfinished", fallback_to_thought=True) == ""
    assert strip_thinking("   ", fallback_to_thought=False) == "   "
    assert (
        final_answer_text(
            ChatCompletionResult(content="Only reasoning\n</think>\n", finish_reason="stop")
        )
        == "Only reasoning\n"
    )
    assert (
        final_answer_text(
            ChatCompletionResult(content="Only reasoning\n</think>\n", finish_reason="length")
        )
        is None
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#### 18 + 2 = 20", (20.0, "last_number")),
        ("#### 18 - 2 = 16", (16.0, "last_number")),
        ("#### 18 * 2 = 36", (36.0, "last_number")),
        ("#### 18 × 2 = 36", (36.0, "last_number")),
        ("#### 18 ÷ 2 = 9", (9.0, "last_number")),
        ("#### 2 ^ 3 = 8", (8.0, "last_number")),
        ("#### 2^3 = 8", (8.0, "last_number")),
        (r"#### \frac{3}{2} × 12 = 18", (18.0, "last_number")),
        (r"#### \frac{3}{2} ÷ 3 = 0.5", (0.5, "last_number")),
        (r"#### \frac{1}{2}^2 = 0.25", (0.25, "last_number")),
        ("#### 18/2 = 9", (9.0, "last_number")),
        ("#### 18/day", (18.0, "marker")),
        ("#### 18 **dollars**", (18.0, "marker")),
        ("#### 1. Find the cost\n3 * 6 = 18\n#### 18", (18.0, "marker")),
        ("#### 1) Compute subtotal\nThe answer is 18.", (18.0, "answer_pattern")),
        ("#### **1.** Step one\nFinal total is 42.", (42.0, "last_number")),
        ("#### 1.5", (1.5, "marker")),
        ("#### 18.", (18.0, "marker")),
        (r"\boxed{\textbf{42}} over 3 days", (42.0, "boxed")),
        ("1/2", (0.5, "last_number")),
        ("The fraction is 1/2", (0.5, "last_number")),
        ("Total is 5 1/2", (5.5, "last_number")),
        ("Total is 5 100/200", (5.5, "last_number")),
        ("#### 5 100/200 cups of the 9", (5.5, "marker")),
        ("Date: 12/25/2020", (None, "none")),
        ("#### 10 20", (10.0, "marker")),
        (r"\boxed{10 20}", (20.0, "last_number")),
        ("Total is 10 2000", (2000.0, "last_number")),
        ("Total is 1234 567", (567.0, "last_number")),
        ("#### 70 000", (70000.0, "marker")),
        ("#### 18 000 dollars for 2 weeks", (18000.0, "marker")),
        ("The answer is 18 000.", (18000.0, "answer_pattern")),
        ("Total is 18 000.", (18000.0, "last_number")),
        ("Total is 1 234 567.5", (1234567.5, "last_number")),
        (r"\boxed{1 234 567.5}", (1234567.5, "boxed")),
    ],
)
def test_gsm8k_batch1a_regressions(text: str, expected: tuple[float | None, str]) -> None:
    assert gsm8k_extract(text) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Final answer: A prime number.", (None, "none")),
        ("The answer is A cat.", (None, "none")),
        ("The answer is **A ball rolls down.**", (None, "none")),
        ("Option: A better choice.", (None, "none")),
        ("A ball rolls down.", (None, "none")),
        ("I choose A over B.", ("A", "answer_pattern")),
        ("The answer is **A** because x=1.", ("A", "answer_pattern")),
        ("The answer is **A** matches the formula.", ("A", "answer_pattern")),
        ("The answer is A because x=1.", ("A", "answer_pattern")),
        ("The answer is A since x=1.", ("A", "answer_pattern")),
        ("Answer: A is correct.", ("A", "answer_pattern")),
        (r"Hence \boxed{A.}", ("A", "answer_pattern")),
        (r"Hence \boxed{\text{A.}}", ("A", "answer_pattern")),
        (r"Hence \boxed{(A).}", ("A", "answer_pattern")),
        (r"Hence \boxed{\textbf{C}}.", ("C", "answer_pattern")),
        ("Option: (A) is wrong. The answer is B.", ("B", "answer_pattern")),
        ("Option: (A) is wrong. Answer: C.", ("C", "answer_pattern")),
        ("Option: (A) is wrong. Final answer: D.", ("D", "answer_pattern")),
        ("Final answer: B. Wait, the answer is C.", ("C", "answer_pattern")),
        ("The answer is B. Wait, final answer: C.", ("C", "answer_pattern")),
        ("The answer is B. Wait, answer: C.", ("C", "answer_pattern")),
    ],
)
def test_mcq_batch1a_regressions(response: str, expected: tuple[str | None, str]) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is **I** because x=1.", ("I", "answer_pattern")),
        ("The answer is **I** matches the rule.", ("I", "answer_pattern")),
        ("The answer is I because x=1.", ("I", "answer_pattern")),
        ("The answer is I since x=1.", ("I", "answer_pattern")),
        ("I choose I over B.", ("I", "answer_pattern")),
        (r"Hence \boxed{I.}", ("I", "answer_pattern")),
        (r"Hence \boxed{\text{I.}}", ("I", "answer_pattern")),
        ("The answer is **I cannot solve this.**", (None, "none")),
    ],
)
def test_mmlu_pro_i_cue_and_boxed_period_regressions(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_pro_extract(response) == expected


def test_ifeval_and_needle_batch1a_regressions() -> None:
    from tool_eval_bench.plugins.ifeval.checkers import check_instruction
    from tool_eval_bench.plugins.needle.haystack import NeedleCase, grade_response

    assert check_instruction(
        "language:response_language", "This is a response in English.", {"language": "en-US"}
    )
    assert check_instruction("language:response_language", "Hello world", {"language": "en"})
    assert check_instruction(
        "language:response_language",
        "Esta es una respuesta en español para el proyecto.",
        {"language": "es-MX"},
    )
    assert not check_instruction(
        "language:response_language",
        "Esta es una respuesta en español para el proyecto.",
        {"language": "en"},
    )
    assert check_instruction(
        "language:response_language",
        "Ceci est une réponse en français pour le projet.",
        {"language": "fr-CA"},
    )
    assert not check_instruction(
        "language:response_language",
        "Ceci est une réponse en français pour le projet.",
        {"language": "en"},
    )
    assert not check_instruction(
        "language:response_language",
        "Das ist eine deutsche Antwort und die Aussage ist klar.",
        {"language": "en"},
    )
    assert not check_instruction(
        "language:response_language", "你好世界这是中文回复", {"language": "ja-JP"}
    )
    assert check_instruction(
        "language:response_language", "こんにちは世界これは日本語です", {"language": "ja-JP"}
    )

    assert not check_instruction(
        "detectable_format:constrained_response",
        "I am tired.",
        {"allowed_responses": ["red", "blue"]},
    )
    assert not check_instruction(
        "detectable_format:constrained_response",
        "I know.",
        {"allowed_responses": ["yes", "no"]},
    )
    assert check_instruction(
        "detectable_format:constrained_response",
        "I choose red.",
        {"allowed_responses": ["red", "blue"]},
    )

    assert not check_instruction(
        "detectable_content:postscript", "Visit app.s.com today.", {"postscript_marker": "P.S."}
    )
    assert not check_instruction(
        "detectable_content:postscript", "p.s.com", {"postscript_marker": "P.S."}
    )
    assert not check_instruction(
        "detectable_content:postscript", "Visit app.p.s.com", {"postscript_marker": "P.P.S"}
    )
    assert check_instruction(
        "detectable_content:postscript", "Main text. P.S. Call me.", {"postscript_marker": "P.S."}
    )
    assert check_instruction(
        "detectable_content:postscript", "**P.S.** Note", {"postscript_marker": "P.S."}
    )

    assert not check_instruction("detectable_format:json_format", '{"x": NaN}', {})
    assert not check_instruction("detectable_format:json_format", '{"x": Infinity}', {})
    assert not check_instruction("detectable_format:json_format", '{"x": -Infinity}', {})

    case = NeedleCase(
        context_tokens=1024,
        depth_percent=0.5,
        needle="n",
        question="q",
        answer="4821",
    )
    for bad in ("4821.5", "4821.0", "0.4821", ".4821", "-4821", "\u22124821"):
        assert grade_response(case, bad) is False
    for good in ("The answer is 4821.", "4,821 pallets"):
        assert grade_response(case, good) is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The answer is 1.5e3", (1500.0, "answer_pattern")),
        ("The answer is 2E-4", (0.0002, "answer_pattern")),
        ("The answer is .5", (0.5, "answer_pattern")),
        ("The answer is -.5", (-0.5, "answer_pattern")),
        ("The answer is +42", (42.0, "answer_pattern")),
        (r"The answer is \(42\)", (42.0, "answer_pattern")),
        (r"\boxed{1.5 \times 10^3}", (1500.0, "boxed")),
        (r"\boxed{1.5\times10^3}", (1500.0, "boxed")),
        (r"\boxed{1.5 \cdot 10^{3}}", (1500.0, "boxed")),
        (r"\boxed{1.5 × 10^{-2}}", (0.015, "boxed")),
        (r"\boxed{10^3}", (1000.0, "boxed")),
        (r"\boxed{x = 42} verified in 2 ways", (42.0, "boxed")),
        (r"\boxed{x = 3 + 4}", (4.0, "last_number")),
        (r"\boxed{42\text{ km/h}}", (42.0, "boxed")),
        (r"\boxed{\mathbf{\frac{3}{4}}}", (0.75, "boxed")),
        (r"\boxed{42%}", (42.0, "boxed")),
        ("#### 1: Calculate total\n#### 42", (42.0, "marker")),
        ("Answer: 1. First step. 2. Second step. Final: 42", (42.0, "last_number")),
        ("Answer: 1. First step.\n2. Second step.\nTotal: 42", (42.0, "last_number")),
        # Negative and regression guards
        ("Answer: 1.", (1.0, "answer_pattern")),
        ("Answer: 1.0", (1.0, "answer_pattern")),
        ("Answer: 1. 42 apples", (1.0, "answer_pattern")),
        ("version v.5", (None, "none")),
        ("model qwen2e3", (None, "none")),
        ("Date 12/25/2020", (None, "none")),
        ("Value 1e999999", (None, "none")),
        (r"\boxed{1 \times 10^{999999}}", (None, "none")),
        (r"\boxed{1e308 \times 10^2}", (None, "none")),
        (r"\boxed{42", (42.0, "last_number")),
    ],
)
def test_gsm8k_scientific_decimal_latex_and_guard_regressions(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is option B.", ("B", "answer_pattern")),
        ("Final answer: choice C.", ("C", "answer_pattern")),
        ("Answer: letter **D**", ("D", "answer_pattern")),
        ("I choose option B.", ("B", "answer_pattern")),
        ("Answer: option #C", ("C", "answer_pattern")),
        ("The answer is $B$.", ("B", "answer_pattern")),
        ("Final answer: $(B)$", ("B", "answer_pattern")),
        (r"The answer is \(B\).", ("B", "answer_pattern")),
        (r"Answer: \((C)\)", ("C", "answer_pattern")),
        (r"\boxed{(B) Paris}", ("B", "answer_pattern")),
        (r"\boxed{(B): Paris}", ("B", "answer_pattern")),
        (r"\boxed{B. Paris}", ("B", "answer_pattern")),
        (r"\boxed{C) Oxygen}", ("C", "answer_pattern")),
        (r"\boxed{Option C}", ("C", "answer_pattern")),
        (r"\boxed{\text{Option C}}", ("C", "answer_pattern")),
        (r"\boxed{\text{(B) Paris}}", ("B", "answer_pattern")),
        # Negative guards
        (r"\boxed{A ball rolls down}", (None, "none")),
        (r"\boxed{Item 2}", (None, "none")),
        (r"\boxed{C = 2}", (None, "none")),
        ("The answer is $C = 2$.", (None, "none")),
        ("Answer: option A ball rolls down", (None, "none")),
    ],
)
def test_mcq_qualifiers_latex_and_boxed_option_text_regressions(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


def test_gsm8k_iter_boxed_linear_time_and_nesting() -> None:
    import time

    from tool_eval_bench.plugins.gsm8k.evaluator import _iter_boxed

    # Exact nesting and unclosed-outer preservation
    assert _iter_boxed(r"\boxed{\boxed{42}}") == [r"\boxed{42}"]
    assert _iter_boxed(r"\boxed{unclosed \boxed{42}") == ["42"]
    assert _iter_boxed(r"\boxed{\frac{1}{2}} and \boxed{3}") == [r"\frac{1}{2}", "3"]
    assert _iter_boxed(r"plain text without boxed") == []
    assert _iter_boxed(r"\boxed{unclosed only") == []
    assert _iter_boxed(r"stray } before \boxed{7}") == ["7"]

    # Linear-time scaling on degenerate repeated unclosed \boxed{ tokens
    hostile = r"\boxed{" * 4000 + "42"
    t0 = time.perf_counter()
    val, method = gsm8k_extract(hostile)
    elapsed = time.perf_counter() - t0
    assert (val, method) == (42.0, "last_number")
    assert elapsed < 1.5, f"degenerate unclosed \\boxed{{ took {elapsed:.3f}s"


def test_gsm8k_strip_outer_boxed_boundaries() -> None:
    from tool_eval_bench.plugins.gsm8k.evaluator import _strip_outer_boxed

    assert _strip_outer_boxed("42") == "42"
    assert _strip_outer_boxed(r"\boxed{42") == r"\boxed{42"
    assert _strip_outer_boxed(r"\boxed{1} + \boxed{2}") == r"\boxed{1} + \boxed{2}"
    assert _strip_outer_boxed(r"\boxed{\boxed{1} + \boxed{2}}") == r"\boxed{1} + \boxed{2}"
    assert _strip_outer_boxed(r"\boxed{\boxed{42}}") == "42"
    assert _strip_outer_boxed(r"\boxed{42}}") == r"\boxed{42}}"
    assert _strip_outer_boxed(r"\boxed{}") == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\boxed{\boxed{42}}", (42.0, "boxed")),
        (r"\boxed{\boxed{ \boxed{42} }}", (42.0, "boxed")),
        (r"\boxed{x = \boxed{42}}", (42.0, "boxed")),
        (r"\boxed{\boxed{\text{42}}}", (42.0, "boxed")),
        (r"\boxed{1.5 \times 10^{3} kg}", (1500.0, "boxed")),
        (r"\boxed{1.5 \times 10^{3}\text{ kg}.}", (1500.0, "boxed")),
        (r"\boxed{10^{4} m/s}", (10000.0, "boxed")),
        ("The answer is $$ 42 $$", (42.0, "answer_pattern")),
        ("The answer is $ 42$", (42.0, "answer_pattern")),
        (r"The answer is \( 42 \)", (42.0, "answer_pattern")),
        (r"The answer is - \frac{3}{4}.", (-0.75, "answer_pattern")),
        (r"The answer is -$ \frac{3}{4}.", (-0.75, "answer_pattern")),
        (r"Therefore, - \frac{3}{4}", (-0.75, "last_number")),
        (r"\boxed{1} + \boxed{2}", (2.0, "boxed")),
        # Markdown bullets must not become negative numbers.
        ("Steps:\n- 18", (18.0, "last_number")),
    ],
)
def test_gsm8k_nested_boxed_units_math_open_and_signed_fractions(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("response", "expected_mmlu", "expected_pro"),
    [
        ("Therefore, A is correct.", ("A", "first_letter"), ("A", "first_letter")),
        ("Thus, **A** is right.", ("A", "first_letter"), ("A", "first_letter")),
        ("Clearly A fits best.", ("A", "first_letter"), ("A", "first_letter")),
        ("B. Wrong\nTherefore, A is correct.", ("A", "last_letter"), ("A", "first_letter")),
        ("B. Wrong\nSo A is right.", ("A", "last_letter"), ("A", "first_letter")),
        ("A. Keep\nSo B is right?", ("A", "first_letter"), ("A", "first_letter")),
        ("So A is right? Wait, A cannot be.", (None, "none"), (None, "none")),
        ("Therefore, A is rightly rejected.", (None, "none"), (None, "none")),
        ("Therefore, A is right — is that true?", (None, "none"), (None, "none")),
    ],
)
def test_mcq_ai_declarative_predicates_and_interrogative_guards(
    response: str,
    expected_mmlu: tuple[str | None, str],
    expected_pro: tuple[str | None, str],
) -> None:
    assert mmlu_extract(response) == expected_mmlu
    assert mmlu_pro_extract(response, num_options=10) == expected_pro


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Therefore, I is correct.", ("I", "first_letter")),
        ("Clearly I fits best.", ("I", "first_letter")),
        ("B. Wrong\nTherefore, I is true.", ("I", "first_letter")),
        ("So I is right? Wait, I cannot be.", (None, "none")),
    ],
)
def test_mcq_pro_option_i_declarative_predicates(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_pro_extract(response, num_options=10) == expected


def test_plugin_runner_shared_extra_params_and_completion_summary_fields() -> None:
    from types import MappingProxyType

    from tool_eval_bench.plugins._runner import (
        build_plugin_extra_params,
        completion_summary_fields,
    )

    caller_params = MappingProxyType({"top_p": 0.9, "seed": 99})
    merged = build_plugin_extra_params(seed=7, extra_params=caller_params)
    assert type(merged) is dict
    assert merged == {"seed": 99, "top_p": 0.9}
    assert build_plugin_extra_params(seed=7, extra_params=None) == {"seed": 7}
    assert build_plugin_extra_params() == {}

    ok = completion_summary_fields(total=10, errors=0)
    assert ok == {
        "total": 10,
        "answered": 10,
        "errors": 0,
        "completion_rate": 100.0,
        "status": "completed",
        "incomplete": False,
    }
    assert "truncated" not in ok

    partial = completion_summary_fields(total=8, errors=3)
    assert partial == {
        "total": 8,
        "answered": 5,
        "errors": 3,
        "completion_rate": 62.5,
        "status": "incomplete",
        "incomplete": True,
    }
    assert completion_summary_fields(total=0, errors=0)["completion_rate"] == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Boxed unit exponents (^2, ^{2}, ^3, ², ³, negative exponents, sci + unit exponent).
        (r"\boxed{42 \text{ km}^2}", (42.0, "boxed")),
        (r"\boxed{42 \text{ m/s}^2}", (42.0, "boxed")),
        (r"\boxed{42 \text{ ft}^{2}}", (42.0, "boxed")),
        (r"\boxed{42 \text{ m}^3}", (42.0, "boxed")),
        (r"\boxed{42 \text{ cm}^{3}}", (42.0, "boxed")),
        (r"\boxed{42 \text{ km}²}", (42.0, "boxed")),
        (r"\boxed{42 \text{ m}³}", (42.0, "boxed")),
        (r"\boxed{42 \text{ s}^{-1}}", (42.0, "boxed")),
        (r"\boxed{1.5 \times 10^{3} \text{ m/s}^2}", (1500.0, "boxed")),
        # Numeric exponent without a unit must not be stripped as a unit.
        (r"\boxed{2^3}", (3.0, "last_number")),
        # Double-negated, signed, and unbraced LaTeX fractions.
        (r"\boxed{-\frac{-1}{2}}", (0.5, "boxed")),
        (r"\boxed{-\frac{1}{-2}}", (0.5, "boxed")),
        (r"\boxed{-\frac{-1}{-2}}", (-0.5, "boxed")),
        (r"\boxed{+\frac{-1}{2}}", (-0.5, "boxed")),
        (r"\boxed{-\$\frac{-1}{2}}", (0.5, "boxed")),
        (r"\boxed{\frac12}", (0.5, "boxed")),
        (r"\boxed{\dfrac12}", (0.5, "boxed")),
        (r"\boxed{\tfrac34}", (0.75, "boxed")),
        (r"\boxed{\frac 1 2}", (0.5, "boxed")),
        (r"\boxed{\frac1{25}}", (0.04, "boxed")),
        (r"\boxed{\frac{12}5}", (2.4, "boxed")),
        (r"The answer is -\frac{-1}{2}.", (0.5, "answer_pattern")),
        (r"#### -\frac{1}{-2}", (0.5, "marker")),
        (r"The answer is \frac12.", (0.5, "answer_pattern")),
        (r"#### \frac12", (0.5, "marker")),
        (r"Total is 5\frac12", (5.5, "last_number")),
        (r"Of 9 pies, \boxed{\frac10}", (None, "none")),
        (r"\boxed{\frac123}", (None, "none")),
        # Unpunctuated prose equations after an explicit answer cue.
        ("The answer is 12 because 2 * 6 = 12. There are 2 baskets.", (12.0, "answer_pattern")),
        ("The answer is 12 since 2 * 6 = 12. There are 2 baskets.", (12.0, "answer_pattern")),
        (
            "The answer is 12 apples because 2 * 6 = 12. There are 2 baskets.",
            (12.0, "answer_pattern"),
        ),
        (
            "The answer is **12** because 2 * 6 = 12. There are 2 baskets.",
            (12.0, "answer_pattern"),
        ),
        ("The answer is 12 because x = 12. There are 2 baskets.", (12.0, "answer_pattern")),
        ("The answer is 12 from 2 * 6 = 12. There are 2 baskets.", (12.0, "answer_pattern")),
        ("The answer is 12 — 2 * 6 = 12. There are 2 baskets.", (12.0, "answer_pattern")),
        # Existing parenthesized/comma prose and same-line calculations remain intact.
        ("The final answer is 18 (since 9 * 2 = 18) for 3 days.", (18.0, "answer_pattern")),
        ("**Answer:** 18, because 3 * 6 = 18, not 20.", (18.0, "answer_pattern")),
        ("The answer is: 9 * 2 = 18", (18.0, "last_number")),
        ("**Answer:** 9 eggs * $2 = $18", (18.0, "last_number")),
        ("The answer is: 9 = 9", (9.0, "last_number")),
        ("The answer is: **9** * 2 = 18", (18.0, "last_number")),
    ],
)
def test_gsm8k_unit_exponents_fractions_and_prose_equations(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is **Option B**, not C.", ("B", "answer_pattern")),
        ("Final answer: **Choice B**, not D.", ("B", "answer_pattern")),
        ("The answer is *(Option B)*, not D.", ("B", "answer_pattern")),
        ("The answer is **Option (B)**, not D.", ("B", "answer_pattern")),
        ("The answer is **Option A** followed by prose.", ("A", "answer_pattern")),
        ("Answer: **Option B**, not C.", ("B", "answer_pattern")),
        ("I choose **Option B** over C.", ("B", "answer_pattern")),
        ("Choose **Choice B**, not D.", ("B", "answer_pattern")),
        ("The answer is **Letter B**, not C.", ("B", "answer_pattern")),
        ("The answer is __Option #B__, not C.", ("B", "answer_pattern")),
        ("The answer is `Option A` followed by prose.", ("A", "answer_pattern")),
        ("The answer is (Option A) followed by prose.", ("A", "answer_pattern")),
        ("The answer is **Option** **A** followed by prose.", ("A", "answer_pattern")),
        ("The answer is **Option b**.", ("B", "answer_pattern")),
        # Negative guards: indefinite-article prose must still fail closed.
        ("The answer is **Option A ball rolls down.**", (None, "none")),
        ("The answer is **Option** A ball rolls down.", (None, "none")),
        ("Answer: option A ball rolls down", (None, "none")),
    ],
)
def test_mcq_emphasized_option_qualifiers(response: str, expected: tuple[str | None, str]) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


def test_mcq_pro_emphasized_option_i_and_hostile_parens_linear_time() -> None:
    import time

    assert mmlu_pro_extract("The answer is **Option I** followed by prose.") == (
        "I",
        "answer_pattern",
    )
    assert mmlu_pro_extract("The answer is *(Option I)* followed by prose.") == (
        "I",
        "answer_pattern",
    )
    assert mmlu_pro_extract("The answer is **Option I cannot solve this.**") == (None, "none")
    assert mmlu_pro_extract("The answer is **Option H**.", num_options=4) == (None, "none")

    t0 = time.perf_counter()
    assert mmlu_extract("The answer is (" + "*" * 5000 + "!") == (None, "none")
    assert mmlu_pro_extract("The answer is (" + "*" * 5000 + "!") == (None, "none")
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Degree units in boxed answers and markers (with trailing distractor numbers).
        (r"68 + 4 = 72. \boxed{72°F} instead of 68.", (72.0, "boxed")),
        (r"100 - 28 = 72. \boxed{72^\circ\text{C}} instead of 28.", (72.0, "boxed")),
        (r"\boxed{72^{\circ}\text{F}} across 3 rooms.", (72.0, "boxed")),
        (r"\boxed{90^\circ} from 3 angles.", (90.0, "boxed")),
        (r"\boxed{37.5° C} over 2 days.", (37.5, "boxed")),
        (r"\boxed{-5\degree\text{C}} vs 10.", (-5.0, "boxed")),
        (r"\boxed{18°C/min} over 2 mins.", (18.0, "boxed")),
        (r"#### 72^\circ\text{C} over 3 days", (72.0, "marker")),
        # Hyphenated compound units.
        (r"\boxed{42 \text{ person-hours}} across 3 workers.", (42.0, "boxed")),
        (r"\boxed{42 \text{ kilowatt-hours}} over 2 days.", (42.0, "boxed")),
        (r"\boxed{15\,\text{kW-h}} in 3 cycles.", (15.0, "boxed")),
        (r"\boxed{20 \text{ man-hour-days}} for 4 teams.", (20.0, "boxed")),
        (r"\boxed{30 \text{ passenger-miles/hr}} for 2 trips.", (30.0, "boxed")),
        (r"#### 42 \text{ person-hours}", (42.0, "marker")),
        # LaTeX style and spacing commands in boxed answers, markers, and cues.
        (r"\boxed{\displaystyle 42} checked 2 ways.", (42.0, "boxed")),
        (r"\boxed{\textstyle \frac{3}{4}} of 8 pies.", (0.75, "boxed")),
        (r"\boxed{42 \quad \text{dollars}} over 3 days.", (42.0, "boxed")),
        (r"\boxed{42\qquad\text{km}} in 2 hours.", (42.0, "boxed")),
        (r"\boxed{\displaystyle\mathbf{\textbf{42}}} checked 2 ways.", (42.0, "boxed")),
        ("#### \\displaystyle 42\nChecked in 2 ways.", (42.0, "marker")),
        (r"The answer is $\displaystyle 42$. Checked in 2 ways.", (42.0, "answer_pattern")),
        # LaTeX font commands in #### markers and answer cues.
        ("#### \\mathbf{42}\nChecked in 2 ways.", (42.0, "marker")),
        ("#### \\textbf{42}\nChecked in 2 ways.", (42.0, "marker")),
        ("#### \\text{\\$18} over 7 days.", (18.0, "marker")),
        ("#### $\\mathrm{42}$ over 3 days.", (42.0, "marker")),
        ("#### $\\mathbf{\\frac{3}{4}}$ over 7 days.", (0.75, "marker")),
        (r"The answer is $\mathbf{42}$. Checked in 2 ways.", (42.0, "answer_pattern")),
        (r"The answer is \textbf{42} dollars for 3 days.", (42.0, "answer_pattern")),
        (r"The answer is \text{42} dollars for 3 days.", (42.0, "answer_pattern")),
        (r"The answer is $\mathrm{42}$ over 3 days.", (42.0, "answer_pattern")),
        (r"The answer is $-\mathbf{18}$ over 3 days.", (-18.0, "answer_pattern")),
        (r"The answer is $\mathbf{\frac{3}{4}}$ of 8 pies.", (0.75, "answer_pattern")),
        # Negative guards: arithmetic subtraction, exponents, calc lines, and unclosed font wrappers.
        (r"\boxed{10 - 3}", (3.0, "last_number")),
        (r"\boxed{10 a - b}", (10.0, "last_number")),
        (r"\boxed{2^3}", (3.0, "last_number")),
        (r"#### \mathbf{18} + 2 = 20", (20.0, "last_number")),
        (r"The answer is $\mathbf{9}$ * 2 = 18", (18.0, "last_number")),
        ("#### \\mathbf{1}. Find cost\n#### 42", (42.0, "marker")),
        (r"The answer is \mathbf{42", (42.0, "last_number")),
    ],
)
def test_gsm8k_degrees_hyphenated_units_and_latex_regressions(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)


def test_gsm8k_font_unwrapper_linear_time() -> None:
    import time

    nested = r"\text{" * 2000 + "42" + "}" * 2000
    t0 = time.perf_counter()
    assert gsm8k_extract(f"The answer is {nested}.") == (42.0, "answer_pattern")
    assert gsm8k_extract(r"\text{" * 2000 + "42") == (42.0, "last_number")
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Cue-wrapped emphasis on A before prose.
        ("**Answer: A** refers to the first option, not B.", ("A", "answer_pattern")),
        ("**The answer is A** matches the formula, unlike B.", ("A", "answer_pattern")),
        ("**Final answer: A** rather than B.", ("A", "answer_pattern")),
        ("*Answer: A* refers to the first option, not B.", ("A", "answer_pattern")),
        ("__The answer is A__ corresponds to option 1, not B.", ("A", "answer_pattern")),
        ("`Answer: A` describes the correct case, not B.", ("A", "answer_pattern")),
        ("**Answer: Option A** refers to the first option, not B.", ("A", "answer_pattern")),
        # Inline LaTeX font commands in answer cues.
        (r"The answer is $\mathbf{A}$ followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is $\textbf{C}$ rather than B.", ("C", "answer_pattern")),
        (r"The answer is $\text{A}$ followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is $\mathrm{D}$ rather than B.", ("D", "answer_pattern")),
        (r"The answer is $\mathbf{(B)}$ rather than C.", ("B", "answer_pattern")),
        (r"The answer is $(\mathbf{A})$ followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is \(\mathbf{A}\) followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is \[\text{B}\] rather than C.", ("B", "answer_pattern")),
        (r"The answer is $$\mathbf{C}$$ rather than B.", ("C", "answer_pattern")),
        (r"The answer is \mathbf{A} followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is \textbf{(b)} rather than C.", ("B", "answer_pattern")),
        (r"The answer is **$\mathbf{A}$** followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is $\text{Option A}$ followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is \textbf{Option B} followed by prose, not C.", ("B", "answer_pattern")),
        # Negated selection cues must not match stage 2 as high-confidence answers.
        ("A. Correct statement.\nDo not choose B because it is false.", ("A", "first_letter")),
        ("A. Correct statement.\nDon't select option B.", ("A", "first_letter")),
        ("A. Correct statement.\nDon’t pick (B).", ("A", "first_letter")),
        ("A. Correct statement.\nNever pick B.", ("A", "first_letter")),
        ("A. Correct statement.\nI cannot choose B.", ("A", "first_letter")),
        ("A. Correct statement.\nWe can't select B.", ("A", "first_letter")),
        ("A. Correct statement.\nI wouldn't pick B.", ("A", "first_letter")),
        ("A. Correct statement.\nYou shouldn't select B.", ("A", "first_letter")),
        ("A. Correct statement.\nWe must **not** choose B.", ("A", "first_letter")),
        ("A. Correct statement.\nDo not **choose** B.", ("A", "first_letter")),
        ("A. Correct statement.\nDo not\nchoose B.", ("A", "first_letter")),
        ("A. Correct statement.\nDon't ever select B.", ("A", "first_letter")),
        ("A. Correct statement.\nWe decided not to pick B.", ("A", "first_letter")),
        ("A. Correct statement.\nRather than choose B, verify carefully.", ("A", "first_letter")),
        ("A. Correct statement.\nWe deselect B immediately.", ("A", "first_letter")),
        ("A. Correct statement.\nThis is not option: B.", ("A", "first_letter")),
        ("Do not choose B; choose C.", ("C", "answer_pattern")),
        ("Never select B, pick D instead.", ("D", "answer_pattern")),
        # Negative guards: prose articles, invalid math, and lowercase math variables stay rejected.
        ("The answer is **A ball rolls down.**", (None, "none")),
        ("**Answer: A ball rolls down.**", (None, "none")),
        ("The answer is A **big** cat.", (None, "none")),
        (r"The answer is $\text{A ball rolls down}$.", (None, "none")),
        (r"The answer is $\text{C = 2}$.", (None, "none")),
        (r"The answer is $\mathbf{a}$.", (None, "none")),
        (r"The answer is $\text{Option A ball rolls down}$.", (None, "none")),
        ("The answer is **A**'s value.", (None, "none")),
        ("The answer is A_1.", (None, "none")),
    ],
)
def test_mcq_cue_emphasis_latex_and_negated_selection_regressions(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("**Answer: I** refers to the ninth option, not B.", ("I", "answer_pattern")),
        ("**The answer is I** matches the formula, unlike B.", ("I", "answer_pattern")),
        ("**Final answer: I** rather than B.", ("I", "answer_pattern")),
        ("__Answer: I__ describes the right choice, not B.", ("I", "answer_pattern")),
        (r"The answer is $\mathrm{I}$ followed by prose, not B.", ("I", "answer_pattern")),
        (r"The answer is \textbf{I} followed by prose, not B.", ("I", "answer_pattern")),
        (r"The answer is \textbf{Option I} followed by prose, not B.", ("I", "answer_pattern")),
        ("We can't choose B, so clearly I fits.", ("I", "last_letter")),
        ("Never pick (B). Only (I) works.", ("I", "last_letter")),
        ("**Answer: I cannot solve this.**", (None, "none")),
        (r"The answer is $\mathrm{i}$.", (None, "none")),
    ],
)
def test_mcq_pro_option_i_emphasis_latex_and_negated_selection(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_pro_extract(response) == expected


def test_mcq_negated_selection_guard_linear_time() -> None:
    import time

    hostile = "do not" + " " * 5000 + "choose B. " + "choose Z " * 2000
    t0 = time.perf_counter()
    assert mmlu_extract(hostile) == ("B", "first_letter")
    assert mmlu_pro_extract(hostile) == ("B", "first_letter")
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ParsedThinkOutput(visible="", closed_thoughts=(), has_unclosed_think=False)),
        (
            "plain answer",
            ParsedThinkOutput(visible="plain answer", closed_thoughts=(), has_unclosed_think=False),
        ),
        (
            "<THINK>a</THINK>42",
            ParsedThinkOutput(visible="42", closed_thoughts=("a",), has_unclosed_think=False),
        ),
        (
            '<Think attr="x">step 1</THINK>\n  42',
            ParsedThinkOutput(visible="42", closed_thoughts=("step 1",), has_unclosed_think=False),
        ),
        (
            '<think\nmode="deep">a\nb</think>c',
            ParsedThinkOutput(visible="c", closed_thoughts=("a\nb",), has_unclosed_think=False),
        ),
        (
            "  <think>first</think>\n  <think>second</think>  answer",
            ParsedThinkOutput(
                visible="answer",
                closed_thoughts=("first", "second"),
                has_unclosed_think=False,
            ),
        ),
        (
            "  A <think>mid</think>  B  ",
            ParsedThinkOutput(
                visible="  A   B  ", closed_thoughts=("mid",), has_unclosed_think=False
            ),
        ),
        (
            "<think>outer<think>inner</think>visible",
            ParsedThinkOutput(
                visible="visible",
                closed_thoughts=("outer<think>inner",),
                has_unclosed_think=False,
            ),
        ),
        (
            "prefill\n</think>\n42",
            ParsedThinkOutput(
                visible="42", closed_thoughts=("prefill\n",), has_unclosed_think=False
            ),
        ),
        (
            "prefill</think> <think>step2</think> 42",
            ParsedThinkOutput(
                visible="42", closed_thoughts=("prefill", "step2"), has_unclosed_think=False
            ),
        ),
        (
            "prefill</think> <think>unfinished",
            ParsedThinkOutput(visible="", closed_thoughts=("prefill",), has_unclosed_think=True),
        ),
        (
            "<think/>a</think>done",
            ParsedThinkOutput(
                visible="done", closed_thoughts=("<think/>a",), has_unclosed_think=False
            ),
        ),
        (
            "<think>a</think>  </think>  42",
            ParsedThinkOutput(
                visible="</think>  42", closed_thoughts=("a",), has_unclosed_think=False
            ),
        ),
        (
            "   <think>unclosed",
            ParsedThinkOutput(visible="   ", closed_thoughts=(), has_unclosed_think=True),
        ),
        (
            "A <think>mid</think> B <think>unclosed",
            ParsedThinkOutput(visible="A  B ", closed_thoughts=("mid",), has_unclosed_think=True),
        ),
        (
            "A <think>mid</think> B <think ",
            ParsedThinkOutput(
                visible="A  B <think ", closed_thoughts=("mid",), has_unclosed_think=False
            ),
        ),
        (
            "   <think foo",
            ParsedThinkOutput(
                visible="   <think foo", closed_thoughts=(), has_unclosed_think=False
            ),
        ),
        (
            "trailing <think",
            ParsedThinkOutput(
                visible="trailing <think", closed_thoughts=(), has_unclosed_think=False
            ),
        ),
        (
            "<think",
            ParsedThinkOutput(visible="<think", closed_thoughts=(), has_unclosed_think=False),
        ),
        (
            "<think>a</think><think",
            ParsedThinkOutput(visible="<think", closed_thoughts=("a",), has_unclosed_think=False),
        ),
        (
            "<thinking>keep</thinking> 42",
            ParsedThinkOutput(
                visible="<thinking>keep</thinking> 42",
                closed_thoughts=(),
                has_unclosed_think=False,
            ),
        ),
        (
            "<thinking>keep</thinking> <think>drop</think>42",
            ParsedThinkOutput(
                visible="<thinking>keep</thinking> 42",
                closed_thoughts=("drop",),
                has_unclosed_think=False,
            ),
        ),
        (
            "<think<think>drop</think>>after",
            ParsedThinkOutput(visible="", closed_thoughts=("drop",), has_unclosed_think=True),
        ),
        (
            "A<thi<think>x</think>nk>B",
            ParsedThinkOutput(visible="A", closed_thoughts=("x",), has_unclosed_think=True),
        ),
        (
            "<think foo </think> bar",
            ParsedThinkOutput(
                visible="bar", closed_thoughts=("<think foo ",), has_unclosed_think=False
            ),
        ),
        (
            "Let me <think about this\n</think>42",
            ParsedThinkOutput(
                visible="42",
                closed_thoughts=("Let me <think about this\n",),
                has_unclosed_think=False,
            ),
        ),
        (
            "Consider <think as a word.\n<think>real thought</think>42",
            ParsedThinkOutput(
                visible="Consider <think as a word.\n42",
                closed_thoughts=("real thought",),
                has_unclosed_think=False,
            ),
        ),
        (
            "thought</think><think",
            ParsedThinkOutput(
                visible="<think", closed_thoughts=("thought",), has_unclosed_think=False
            ),
        ),
        (
            "thought</think><think attr='x'>inner</think>42",
            ParsedThinkOutput(
                visible="42", closed_thoughts=("thought", "inner"), has_unclosed_think=False
            ),
        ),
        (
            "thought</think><think foo</think>42",
            ParsedThinkOutput(
                visible="<think foo</think>42",
                closed_thoughts=("thought",),
                has_unclosed_think=False,
            ),
        ),
        (
            "thought</think><thinking>keep</thinking>",
            ParsedThinkOutput(
                visible="<thinking>keep</thinking>",
                closed_thoughts=("thought",),
                has_unclosed_think=False,
            ),
        ),
        (
            "<think</think>42",
            ParsedThinkOutput(visible="42", closed_thoughts=("<think",), has_unclosed_think=False),
        ),
        (
            "İstanbul <THINK>düşünce 🧠</THINK>42",
            ParsedThinkOutput(
                visible="İstanbul 42",
                closed_thoughts=("düşünce 🧠",),
                has_unclosed_think=False,
            ),
        ),
        (
            "İstanbul </think> 答案",
            ParsedThinkOutput(
                visible="答案", closed_thoughts=("İstanbul ",), has_unclosed_think=False
            ),
        ),
        (
            "İstanbul <think>未完成",
            ParsedThinkOutput(visible="İstanbul ", closed_thoughts=(), has_unclosed_think=True),
        ),
    ],
)
def test_parse_thinking_edge_cases(text: str, expected: ParsedThinkOutput) -> None:
    assert parse_thinking(text) == expected


@pytest.mark.parametrize(
    ("payload", "expected_parsed", "expected_stripped", "expected_final"),
    [
        (
            "<think>" * 10_000,
            ParsedThinkOutput(visible="", closed_thoughts=(), has_unclosed_think=True),
            None,
            "",
        ),
        (
            "<think>done</think>" + "<think>" * 10_000,
            ParsedThinkOutput(visible="", closed_thoughts=("done",), has_unclosed_think=True),
            None,
            "",
        ),
        (
            "answer <think>done</think>" + "<think>" * 10_000,
            ParsedThinkOutput(
                visible="answer ", closed_thoughts=("done",), has_unclosed_think=True
            ),
            "answer",
            "answer",
        ),
        (
            "<think " * 10_000,
            ParsedThinkOutput(
                visible="<think " * 10_000, closed_thoughts=(), has_unclosed_think=False
            ),
            "<think " * 10_000,
            "<think " * 10_000,
        ),
        (
            "<think " * 10_000 + "</think>",
            ParsedThinkOutput(
                visible="", closed_thoughts=("<think " * 10_000,), has_unclosed_think=False
            ),
            None,
            "<think " * 10_000,
        ),
        (
            "<think " * 10_000 + ">",
            ParsedThinkOutput(
                visible="<think " * 9_999, closed_thoughts=(), has_unclosed_think=True
            ),
            ("<think " * 9_999).rstrip(),
            ("<think " * 9_999).rstrip(),
        ),
    ],
)
def test_parse_thinking_linear_time_adversarial(
    payload: str,
    expected_parsed: ParsedThinkOutput,
    expected_stripped: str | None,
    expected_final: str,
) -> None:
    import time

    t0 = time.perf_counter()
    assert parse_thinking(payload) == expected_parsed
    assert strip_thinking(payload) == expected_stripped
    assert (
        final_answer_text(ChatCompletionResult(content=payload, finish_reason="stop"))
        == expected_final
    )
    assert time.perf_counter() - t0 < 1.0


def test_strip_thinking_preserves_visible_after_unclosed_think_prefix_and_orphan_close() -> None:
    assert strip_thinking("Let me <think about this\n</think>42", fallback_to_thought=True) == "42"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Percentage and fraction "of" same-line calculations before "=".
        ("The answer is 25% of 80 = 20", (20.0, "last_number")),
        (r"The answer is 25\% of 80 = 20", (20.0, "last_number")),
        ("The answer is 25 percent of 80 = 20", (20.0, "last_number")),
        ("The answer is 1/4 of 80 = 20", (20.0, "last_number")),
        # Boxed answers after #### markers (including math delimiters and equations).
        (r"#### \boxed{42}" + "\nLater \\boxed{99}", (42.0, "marker")),
        (r"#### $\boxed{42}$" + "\nLater \\boxed{99}", (42.0, "marker")),
        (r"#### \boxed{x = 42}" + "\nLater \\boxed{99}", (42.0, "marker")),
        # Approximations and percent-unit tails inside \boxed{...}.
        (r"\boxed{x \approx 42}. Checked in 2 steps.", (42.0, "boxed")),
        (r"\boxed{x ≈ 42}. Checked in 2 steps.", (42.0, "boxed")),
        (r"\boxed{42\% \text{ of the total}} out of 100.", (42.0, "boxed")),
        # Escaped-space digit groups, ASCII * 10^N, and spaced fractions.
        (r"The answer is 70\ 000", (70000.0, "answer_pattern")),
        ("The answer is 1.5 * 10^3", (1500.0, "answer_pattern")),
        ("The answer is 1.5 * 10^{3}", (1500.0, "answer_pattern")),
        ("The answer is 3 / 4", (0.75, "answer_pattern")),
        ("The answer is 5 1 / 2", (5.5, "answer_pattern")),
        ("Total is 3 / 4", (0.75, "last_number")),
        ("Total is 5 1 / 2", (5.5, "last_number")),
        # Negative guards: prose "% of", chained slashes, zero denominator, markdown bold, arithmetic.
        ("Answer: 42% of the total.", (42.0, "answer_pattern")),
        ("Date: 12 / 25 / 2020", (None, "none")),
        ("Total: 42. Date: 12 / 25 / 2020", (42.0, "last_number")),
        ("10 / 0", (None, "none")),
        ("Choice A / 42", (42.0, "last_number")),
        ("The rate is 42 / hour", (42.0, "last_number")),
        ("The answer is **42**", (42.0, "answer_pattern")),
        ("The answer is 2 ** 10^3", (2.0, "answer_pattern")),
        (r"\boxed{25% of 80}", (80.0, "last_number")),
        (r"#### \boxed{10 - 3}", (3.0, "last_number")),
    ],
)
def test_gsm8k_of_equations_boxed_markers_and_notation_regressions(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Answer: 1. First step 2. Second step -> 42", (42.0, "last_number")),
        ("Answer:\n1. First step\nTotal is 42", (42.0, "last_number")),
        ("Step 2. Earlier note. Answer: 1. Final item.", (1.0, "answer_pattern")),
        ("Answer: 1. Only item without step two.", (1.0, "answer_pattern")),
        ("Answer: 2 + 3 = 5\nAnswer: 4 + 6 = 10", (10.0, "last_number")),
    ],
)
def test_gsm8k_strategy3_numbered_list_and_calc_parity(
    text: str, expected: tuple[float | None, str]
) -> None:
    assert gsm8k_extract(text) == expected


def test_gsm8k_strategy3_linear_time_adversarial() -> None:
    import time

    inline_list = "Answer: 1. a " * 4000 + "2. b"
    same_line_calcs = "Answer: 1 + 2 = 3\n" * 4000 + "42"
    t0 = time.perf_counter()
    assert gsm8k_extract(inline_list) == (2.0, "last_number")
    assert gsm8k_extract(same_line_calcs) == (42.0, "last_number")
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Rhetorical questions rejected on both final_answer_re and selection_re.
        ("Should I choose A? No, B is correct.", ("B", "last_letter")),
        ("Could I select C? Actually, D is the right option.", ("D", "last_letter")),
        ("Would I pick A? No, the answer is C.", ("C", "answer_pattern")),
        ("Should I choose A, or is B better.", ("B", "last_letter")),
        ("A. Correct statement.\nShould we choose B?", ("A", "first_letter")),
        ("A. Correct statement.\nShould we choose B.", ("A", "first_letter")),
        ("Should **I choose A**? No, B is correct.", ("B", "last_letter")),
        ("Should **I choose A**, or is B better.", ("B", "last_letter")),
        ("Option: A? Actually B is right.", ("B", "last_letter")),
        ("Final answer: A? No, B is right.", ("B", "last_letter")),
        ("Answer: A? No, B is right.", ("B", "last_letter")),
        ("The answer is A? No, B is right.", ("B", "last_letter")),
        # Declarative positive guards stay intact.
        ("I choose A.", ("A", "answer_pattern")),
        ("I should choose A.", ("A", "answer_pattern")),
        ("I choose A. Should I check B?", ("A", "answer_pattern")),
        ("Can I finalize? Final answer: A.", ("A", "answer_pattern")),
        # Lowercase cues with trailing punctuation or prose.
        ("Answer: b (the second one).", ("B", "answer_pattern")),
        ("Final answer: c, which matches.", ("C", "answer_pattern")),
        ("The correct answer is d. Here is why it works.", ("D", "answer_pattern")),
        ("Answer: a, which is correct.", ("A", "answer_pattern")),
        ("Answer: a because it fits.", ("A", "answer_pattern")),
        ("I choose a over b.", ("A", "answer_pattern")),
        # Fullwidth option letters.
        ("Answer: \uff22", ("B", "answer_pattern")),
        ("Answer: \uff43 (the third option).", ("C", "answer_pattern")),
        ("\uff08\uff21\uff09", ("A", "exact")),
        # Negative guards: articles, hyphenated tokens, possessives, slash abbreviations.
        ("Answer: a ball rolls down", (None, "none")),
        ("Answer: b-tree", (None, "none")),
        ("Answer: c's value", (None, "none")),
        ("Answer: b/c it works", (None, "none")),
        ("Answer: a-frame", (None, "none")),
    ],
)
def test_mcq_rhetorical_lowercase_and_fullwidth_regressions(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Answer: i cannot solve this", (None, "none")),
        ("I choose i over b.", ("I", "answer_pattern")),
        ("Answer: \uff2a", ("J", "answer_pattern")),
        ("\uff08\uff4a\uff09", ("J", "exact")),
    ],
)
def test_mcq_pro_lowercase_and_fullwidth_regressions(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_pro_extract(response) == expected


def test_mcq_interrogative_guard_linear_time() -> None:
    import time

    hostile_q = "choose A " * 2000 + "?"
    hostile_modal = "Should I choose A " * 2000 + "No, B is correct."
    t0 = time.perf_counter()
    assert mmlu_extract(hostile_q) == ("A", "first_letter")
    assert mmlu_extract(hostile_modal) == ("B", "first_letter")
    assert mmlu_pro_extract(hostile_q, num_options=4) == ("A", "first_letter")
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Nested LaTeX wrappers inside \boxed{...} with distractor D.
        (r"Reasoning... \boxed{\textbf{\text{B}}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\text{\mathbf{(B)}}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\mathbf{\text{Option B}}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\text{Option } \textbf{B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\boxed{B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{{\bf B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\displaystyle \boldsymbol{(b)}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{(B)\ 2^{10}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{B.\ \frac{1}{2}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\text{(Option B)}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{$B$}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\quad\text{B}}, not D.", ("B", "answer_pattern")),
        # Markdown bold and emphasis inside \boxed{...}.
        (r"\boxed{**B**}, not D.", ("B", "answer_pattern")),
        (r"\boxed{**(B)**}, not D.", ("B", "answer_pattern")),
        (r"\boxed{**Option B**}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\text{**B**}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{**B.** The right choice}, not D.", ("B", "answer_pattern")),
        (r"\boxed{**(B)** The right choice}, not D.", ("B", "answer_pattern")),
        (r"\boxed{*(B)*}, not D.", ("B", "answer_pattern")),
        # Equals answer cue separators.
        ("Answer = B, not D.", ("B", "answer_pattern")),
        ("Answer = (B), not D.", ("B", "answer_pattern")),
        ("Answer = **B**, not D.", ("B", "answer_pattern")),
        ("Answer = Option B, not D.", ("B", "answer_pattern")),
        ("Answer=B, not D.", ("B", "answer_pattern")),
        ("Final answer = B, not D.", ("B", "answer_pattern")),
        ("Final answer = (B), not D.", ("B", "answer_pattern")),
        ("**Final answer** = **B**, not D.", ("B", "answer_pattern")),
        ("**Answer = A** refers to the first option, not D.", ("A", "answer_pattern")),
        ("Option = B, not D.", ("B", "answer_pattern")),
        ("Answer \uff1d B, not D.", ("B", "answer_pattern")),
        # Negative guards: invalid boxed content, double-equals, articles, questions, unclosed braces.
        ("A. Correct statement.\nCheck if Answer == B.", ("A", "first_letter")),
        ("Answer = a ball rolls down.", (None, "none")),
        ("Answer = A? No, B is right.", ("B", "last_letter")),
        (r"\boxed{\text{A ball rolls down}}", (None, "none")),
        (r"\boxed{\text{C = 2}}", (None, "none")),
        (r"\boxed{\text{B}^{2}}. The answer is D.", ("D", "answer_pattern")),
        (r"\boxed{{A} + {B}}. The answer is D.", ("D", "answer_pattern")),
        (r"\boxed{**A** and **B**}. The answer is D.", ("D", "answer_pattern")),
        (r"\boxed{   }", (None, "none")),
        (r"\boxed{\text{B. The answer is D.", ("D", "answer_pattern")),
        (r"\boxed{", (None, "none")),
        (r"\boxed{B} \boxed{   }", ("B", "answer_pattern")),
        (r"\boxed{{B. The answer is D.", ("D", "answer_pattern")),
    ],
)
def test_mcq_nested_boxed_bold_and_equals_regressions(
    response: str, expected: tuple[str | None, str]
) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


def test_mcq_pro_nested_boxed_equals_and_linear_time() -> None:
    import time

    assert mmlu_pro_extract(r"\boxed{\textbf{\text{I}}}, not D.") == ("I", "answer_pattern")
    assert mmlu_pro_extract(r"\boxed{**J**}, not D.") == ("J", "answer_pattern")
    assert mmlu_pro_extract("Final answer = I, not D.") == ("I", "answer_pattern")
    assert mmlu_pro_extract(r"\boxed{H}", num_options=4) == (None, "none")

    t0 = time.perf_counter()
    assert mmlu_extract(r"\boxed{\text{" * 2000 + "B" + "}}" * 2000) == ("B", "answer_pattern")
    assert mmlu_extract(r"\boxed{" + "{" * 3000 + "B" + "}" * 3001) == ("B", "answer_pattern")
    assert mmlu_extract(r"\boxed{" + "*" * 10000 + "!}") == (None, "none")
    assert mmlu_pro_extract(r"\boxed{" * 3000 + "B") == ("B", "first_letter")
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Leading-slash rate units in boxed, prose, answer cues, and markers.
        (r"\boxed{$42/hour}", (42.0, "boxed")),
        (r"Worked 8 hours at $22/hour, raise to \boxed{$42/hour}.", (42.0, "boxed")),
        (r"\boxed{42/day}", (42.0, "boxed")),
        (r"\boxed{42/min}", (42.0, "boxed")),
        (r"\boxed{42 / hour}", (42.0, "boxed")),
        (r"\boxed{42\,\text{/hour}}", (42.0, "boxed")),
        (r"\boxed{42/person-hour}", (42.0, "boxed")),
        (r"\boxed{1.5 \times 10^{3}/day}", (1500.0, "boxed")),
        (r"\boxed{\frac{3}{4}/hour}", (0.75, "boxed")),
        ("She earns $42/hour.", (42.0, "last_number")),
        ("Worked 8 hours at $22/hour, now earns $42/hour.", (42.0, "last_number")),
        ("Rate is 18/day.", (18.0, "last_number")),
        (r"Rate is 1.5 \times 10^{3}/min.", (1500.0, "last_number")),
        ("Rate is 3/4/hour.", (0.75, "last_number")),
        ("The answer is $42/hour, not 22.", (42.0, "answer_pattern")),
        ("#### $42/hour", (42.0, "marker")),
        ("#### $42 / hour for 3 days", (42.0, "marker")),
        # Continued LaTeX fractions (\cfrac) across all four extraction paths.
        (r"\boxed{\cfrac{3}{4}}", (0.75, "boxed")),
        (r"\boxed{5\cfrac{1}{2}}", (5.5, "boxed")),
        (r"\boxed{-\cfrac{3}{4}}", (-0.75, "boxed")),
        (r"\boxed{\cfrac34}", (0.75, "boxed")),
        (r"#### \cfrac{3}{4}", (0.75, "marker")),
        (r"The answer is \cfrac{3}{4}.", (0.75, "answer_pattern")),
        (r"Total is \cfrac{3}{4}", (0.75, "last_number")),
        (r"Total is 5\cfrac{1}{2}", (5.5, "last_number")),
        # Negative guards: dates, zero denominators, and bare trailing slashes stay rejected.
        ("Date: 12/25/2020", (None, "none")),
        ("10/0", (None, "none")),
        ("42/", (None, "none")),
        (r"\boxed{42/}", (None, "none")),
        (r"Of 9 pies, \boxed{\cfrac{5}{0}}", (None, "none")),
    ],
)
def test_gsm8k_rate_units_and_cfrac_regressions(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Extra braces, legacy font switches, and style prefixes inside \boxed{...} with distractors.
        (r"\boxed{{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{{42}}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{ { 42 } } checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\mathbf{{42}}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{\mathbf{42}}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{\bf 42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{\bf42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{\rm 42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{\bfseries 42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{\displaystyle 42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\displaystyle {42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\displaystyle42} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{${42}$} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{$42$}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\({42}\)} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\[{42}\]} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{**{42}**} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{**42**}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed {42} checked in 2 ways.", (42.0, "boxed")),
        (r"{ignored} \boxed{42} checked in 2 ways.", (42.0, "boxed")),
        # LaTeX font and operator commands unified across GSM8K and MCQ.
        (r"\boxed{\mathsf{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\mathit{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\mathtt{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\textit{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\textrm{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\textnormal{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\operatorname{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\mbox{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\emph{42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\textbf {1,250}} checked in 2 ways.", (1250.0, "boxed")),
        (r"\boxed{\text{$42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\text{$\$42$}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{\mathit{-$42.50}} checked in 2 ways.", (-42.5, "boxed")),
        (r"\boxed{{-$42}} checked in 2 ways.", (-42.0, "boxed")),
        (r"\boxed{\mathbf{\mathsf{\textbf{1,250}}}} checked in 2 ways.", (1250.0, "boxed")),
        (r"\boxed{\mathbf{\frac{3}{4}}} of 8 pies.", (0.75, "boxed")),
        (r"\boxed{\mathsf{\cfrac{3}{4}}} of 8 pies.", (0.75, "boxed")),
        (r"\boxed{{\cfrac{3}{4}}} of 8 pies.", (0.75, "boxed")),
        (r"\boxed{\cfrac{\mathbf{3}}{\mathbf{4}}} of 8 pies.", (0.75, "boxed")),
        (r"\boxed{{\displaystyle \mathbf{-\$\cfrac{3}{4}}}} of 8 pies.", (-0.75, "boxed")),
        (r"\boxed{{42 \operatorname{km}}} in 2 hours.", (42.0, "boxed")),
        (r"\boxed{x = {42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{x = {\bf 42}} checked in 2 ways.", (42.0, "boxed")),
        (r"\boxed{{x = \mathsf{42}}} checked in 2 ways.", (42.0, "boxed")),
        # Markers and prose answer cues using the same unified LaTeX helpers.
        (r"#### \boxed{{42}}" + "\nLater \\boxed{99}", (42.0, "marker")),
        (r"#### ${\boxed{42}}$" + "\nLater \\boxed{99}", (42.0, "marker")),
        (r"#### \boxed {42}" + "\nLater \\boxed{99}", (42.0, "marker")),
        ("#### {\\bf 42}\nLater 99", (42.0, "marker")),
        ("#### \\mathsf{42}\nLater 99", (42.0, "marker")),
        (r"The answer is \operatorname{42}, not 99.", (42.0, "answer_pattern")),
        ("#### \\boxed foo\n42", (42.0, "last_number")),
        # Negative guards: dates, zero denominators, empty/malformed boxes, and ungrouped sums.
        (r"\boxed{\text{12/25/2020}}", (None, "none")),
        (r"\boxed{{12/25/2020}}", (None, "none")),
        (r"\boxed{\mathbf{\frac{5}{0}}}", (None, "none")),
        (r"\boxed{{\cfrac{5}{0}}}", (None, "none")),
        (r"\boxed{{}}", (None, "none")),
        (r"\boxed{\mathsf{}}", (None, "none")),
        (r"\boxed{{\bf }}", (None, "none")),
        (r"\boxed{\mathsf{42/}}", (None, "none")),
        (r"\boxed{{10} + {3}}", (3.0, "last_number")),
        (r"\boxed{{42}", (42.0, "last_number")),
        (r"\boxed{\text{42}", (42.0, "last_number")),
    ],
)
def test_gsm8k_shared_latex_boxed_wrappers_and_extra_braces(
    text: str, expected: tuple[float | None, str]
) -> None:
    import math

    actual_val, actual_method = gsm8k_extract(text)
    exp_val, exp_method = expected
    assert actual_method == exp_method
    if exp_val is None:
        assert actual_val is None
    else:
        assert actual_val is not None and math.isclose(actual_val, exp_val, rel_tol=1e-9)
        assert gsm8k_eval(text, exp_val).correct is True


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (r"\boxed{\operatorname{B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\mathsf{C}}, not D.", ("C", "answer_pattern")),
        (r"\boxed{\mathit{(B)}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{\textnormal{Option B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{{\bfseries B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{{B}}, not D.", ("B", "answer_pattern")),
        (r"\boxed{ { B } }, not D.", ("B", "answer_pattern")),
        (r"\boxed {B}, not D.", ("B", "answer_pattern")),
        (r"The answer is $\mathsf{A}$ followed by prose, not B.", ("A", "answer_pattern")),
        (r"The answer is $\boldsymbol{C}$ rather than B.", ("C", "answer_pattern")),
        (r"The answer is $\bm{B}$ rather than C.", ("B", "answer_pattern")),
        (r"\boxed{\operatorname{A ball rolls down}}", (None, "none")),
        (r"\boxed{\mathsf{C = 2}}", (None, "none")),
        (r"\boxed{{B}^{2}}. The answer is D.", ("D", "answer_pattern")),
        (r"The answer is $\mathsf{a}$.", (None, "none")),
    ],
)
def test_mcq_shared_latex_wrappers_parity(response: str, expected: tuple[str | None, str]) -> None:
    assert mmlu_extract(response) == expected
    assert mmlu_pro_extract(response, num_options=4) == expected


def test_mcq_and_gsm8k_share_latex_helpers_without_unread_boxed_re() -> None:
    from dataclasses import fields

    from tool_eval_bench.plugins import _latex, _mcq
    from tool_eval_bench.plugins.gsm8k import evaluator as gsm8k_evaluator

    assert "boxed_re" not in {f.name for f in fields(_mcq.MCQCuePatterns)}
    assert _mcq.iter_boxed is _latex.iter_boxed
    assert _mcq.unwrap_boxed_body is _latex.unwrap_boxed_body
    assert gsm8k_evaluator._iter_boxed is _latex.iter_boxed
    assert gsm8k_evaluator._unwrap_boxed_body is _latex.unwrap_boxed_body


def test_shared_latex_extraction_linear_time_adversarial() -> None:
    import time

    deep_braces_num = r"\boxed{" + "{" * 3000 + "42" + "}" * 3001
    deep_wrappers_num = r"\boxed{\mathbf{\mathsf{\text{" * 1000 + "42" + "}}}}" * 1000
    deep_wrappers_mcq = r"\boxed{\mathbf{\mathsf{\text{" * 1000 + "B" + "}}}}" * 1000
    deep_assign_num = r"\boxed{x = " + "{" * 3000 + "42" + "}" * 3001
    unclosed_spaced_boxed = r"\boxed" + " " * 10000 + "42"
    deep_dollars_num = r"\boxed{" + "$" * 3000 + "42" + "$" * 3000 + "}"
    deep_dollars_mcq = r"\boxed{" + "$" * 3000 + "B" + "$" * 3000 + "}"
    deep_dollars_none = r"\boxed{" + "$" * 3000 + "!" + "$" * 3000 + "}"

    t0 = time.perf_counter()
    assert gsm8k_extract(deep_braces_num) == (42.0, "boxed")
    assert gsm8k_extract(deep_wrappers_num) == (42.0, "boxed")
    assert gsm8k_extract(deep_assign_num) == (42.0, "boxed")
    assert gsm8k_extract(unclosed_spaced_boxed) == (42.0, "last_number")
    assert gsm8k_extract(deep_dollars_num) == (42.0, "boxed")
    assert mmlu_extract(deep_wrappers_mcq) == ("B", "answer_pattern")
    assert mmlu_pro_extract(deep_wrappers_mcq, num_options=4) == ("B", "answer_pattern")
    assert mmlu_extract(deep_dollars_mcq) == ("B", "first_letter")
    assert mmlu_pro_extract(deep_dollars_mcq, num_options=4) == ("B", "first_letter")
    assert mmlu_extract(deep_dollars_none) == (None, "none")
    assert mmlu_pro_extract(deep_dollars_none, num_options=4) == (None, "none")
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5, f"shared LaTeX extraction exceeded 1.5s budget: {elapsed:.3f}s"
