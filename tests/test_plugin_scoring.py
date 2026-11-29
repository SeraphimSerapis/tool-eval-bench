"""Scoring contracts shared by the accuracy plugins (GSM8K, MMLU, IFEval, needle).

These run the real plugins against small preloaded datasets.  The failed
request cases go through the real ``OpenAICompatibleAdapter`` over an
``httpx.MockTransport``, because the bug lived in how the adapter's soft
``[server error N]`` and ``[malformed response]`` results reached the graders.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.plugin import final_answer_text
from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem
from tool_eval_bench.plugins.gsm8k.plugin import GSM8KPlugin
from tool_eval_bench.plugins.ifeval.dataset import IFEvalItem
from tool_eval_bench.plugins.ifeval.plugin import IFEvalPlugin
from tool_eval_bench.plugins.mmlu.dataset import SUBJECT_CATEGORIES, MMLUItem
from tool_eval_bench.plugins.mmlu.plugin import MMLUPlugin, resolve_subjects, select_items
from tool_eval_bench.plugins.needle.haystack import build_cases
from tool_eval_bench.plugins.needle.plugin import NeedlePlugin

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rejecting_adapter() -> OpenAICompatibleAdapter:
    """A real adapter whose server answers every request with HTTP 401."""

    def always_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key 401"}})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(always_401))
    return adapter


def _malformed_adapter() -> OpenAICompatibleAdapter:
    """A real adapter whose server answers 200 with a body that is not JSON."""

    def proxy_page(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>proxy</html>")

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(proxy_page))
    return adapter


@pytest.fixture(params=[_rejecting_adapter, _malformed_adapter], ids=["rejected", "malformed"])
def failing_adapter(request: pytest.FixtureRequest) -> OpenAICompatibleAdapter:
    return request.param()


class _FixedAdapter:
    """Returns the same ``ChatCompletionResult`` for every request."""

    def __init__(self, result: ChatCompletionResult) -> None:
        self.result = result

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        return self.result


def _truncated(reasoning: str) -> ChatCompletionResult:
    """A turn the token budget cut off mid-reasoning, before any content."""
    return ChatCompletionResult(content="", reasoning=reasoning, finish_reason="length")


def _mmlu_item(index: int, subject: str, answer: int = 0) -> MMLUItem:
    return MMLUItem(index, f"q{index}", subject, ["w", "x", "y", "z"], answer)


def _mmlu_pool(counts: dict[str, int]) -> list[MMLUItem]:
    """Items grouped by subject, in the subject-sorted layout of ``cais/mmlu``."""
    items: list[MMLUItem] = []
    for subject, n in counts.items():
        items.extend(_mmlu_item(len(items), subject) for _ in range(n))
    return items


_IFEVAL_ITEMS = [
    IFEvalItem(1, "Write a haiku without commas.", ["punctuation:no_comma"], [{}]),
    IFEvalItem(
        2,
        "Answer in under 50 words.",
        ["length_constraints:number_words"],
        [{"num_words": 50, "relation": "less than"}],
    ),
]


# ---------------------------------------------------------------------------
# Rejected requests and malformed responses are errors, never graded answers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestFailedRequests:
    async def test_gsm8k(self, failing_adapter: OpenAICompatibleAdapter) -> None:
        # Ground truth 401 would match the "[server error 401]" text if graded.
        items = [GSM8KItem(0, "How many?", "#### 401", 401.0)]
        result = await GSM8KPlugin().run(
            failing_adapter, model="m", base_url="http://x", n_shots=0, _preloaded_items=items
        )
        assert result.details["errors"] == 1
        assert result.details["correct"] == 0
        assert result.details["status"] == "incomplete"

    async def test_mmlu(self, failing_adapter: OpenAICompatibleAdapter) -> None:
        items = [_mmlu_item(0, "anatomy")]
        result = await MMLUPlugin().run(
            failing_adapter,
            model="m",
            base_url="http://x",
            n_shots=0,
            _preloaded_items={"test": items, "dev": []},
        )
        assert result.details["errors"] == 1
        assert result.details["correct"] == 0
        assert result.item_results[0]["is_error"] is True

    async def test_ifeval(self, failing_adapter: OpenAICompatibleAdapter) -> None:
        # Both placeholder texts have no commas and are under 50 words, so
        # grading them would pass both prompts.
        result = await IFEvalPlugin().run(
            failing_adapter, model="m", base_url="http://x", _preloaded_items=_IFEVAL_ITEMS
        )
        assert result.details["errors"] == 2
        assert result.details["prompts_passed"] == 0

    async def test_needle(self, failing_adapter: OpenAICompatibleAdapter) -> None:
        cases = build_cases([1024], [0.5], seed=1)
        result = await NeedlePlugin().run(
            failing_adapter, model="m", base_url="http://x", cases=cases
        )
        assert result.details["errors"] == 1
        assert result.details["retrieved"] == 0


# ---------------------------------------------------------------------------
# Truncated turns
# ---------------------------------------------------------------------------


class TestFinalAnswerText:
    def test_content_wins(self) -> None:
        result = ChatCompletionResult(content="B", reasoning="A", finish_reason="length")
        assert final_answer_text(result) == "B"

    def test_reasoning_stands_in_when_generation_finished(self) -> None:
        result = ChatCompletionResult(content="", reasoning="#### 4", finish_reason="stop")
        assert final_answer_text(result) == "#### 4"

    def test_unknown_finish_reason_keeps_the_fallback(self) -> None:
        result = ChatCompletionResult(content="", reasoning="#### 4", finish_reason=None)
        assert final_answer_text(result) == "#### 4"

    def test_empty_content_cut_off_by_length_is_truncated(self) -> None:
        assert final_answer_text(_truncated("so far 12")) is None

    def test_whitespace_content_cut_off_by_length_is_truncated(self) -> None:
        result = ChatCompletionResult(content="\n", reasoning="so far 12", finish_reason="length")
        assert final_answer_text(result) is None

    def test_whitespace_content_falls_back_to_reasoning(self) -> None:
        result = ChatCompletionResult(content=" \n", reasoning="#### 4", finish_reason="stop")
        assert final_answer_text(result) == "#### 4"

    def test_strip_thinking_and_unclosed_truncation_cases(self) -> None:
        from tool_eval_bench.domain.plugin import strip_thinking
        from tool_eval_bench.plugins._thinking import plugin_answer_text

        assert plugin_answer_text is final_answer_text

        raw_closed = ChatCompletionResult(
            content="<think>thought</think>\n42", finish_reason="stop"
        )
        assert final_answer_text(raw_closed) == "42"
        assert raw_closed.content == "<think>thought</think>\n42"
        assert strip_thinking('<THINK mode="fast">step 1</THINK>Answer: B') == "Answer: B"
        assert strip_thinking("<think>done</think>   ", fallback_to_thought=False) is None
        assert (
            final_answer_text(
                ChatCompletionResult(content="<think>#### 12</think>", finish_reason="stop")
            )
            == "#### 12"
        )
        assert (
            final_answer_text(
                ChatCompletionResult(content="<think>#### 12</think>", finish_reason="length")
            )
            is None
        )

        # Multiple and inline <think> blocks
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="<think>plan</think>Result: <think>recheck</think>42",
                    finish_reason="stop",
                )
            )
            == "Result: 42"
        )
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="<think>part 1</think>  <think>#### 7</think>\n",
                    finish_reason="stop",
                )
            )
            == "part 1\n#### 7"
        )
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="<think>part 1</think>  <think>#### 7</think>\n",
                    finish_reason="length",
                )
            )
            is None
        )

        # Unclosed <think> truncation vs prefix preservation
        assert strip_thinking("<think>unfinished reasoning", fallback_to_thought=False) is None
        assert strip_thinking("<think>unfinished reasoning", fallback_to_thought=True) == ""
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="<think>cut off mid-thought 42", finish_reason="length"
                )
            )
            is None
        )
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="Answer: C\n<think>post-answer scratchpad", finish_reason="length"
                )
            )
            == "Answer: C"
        )

        # Fallback interaction when content has only <think>
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="<think>unfinished", reasoning="#### 4", finish_reason="stop"
                )
            )
            == "#### 4"
        )
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="", reasoning="<think>inner</think>#### 8", finish_reason="stop"
                )
            )
            == "#### 8"
        )

        # Literal prose and non-think tags remain untouched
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

    def test_no_content_sentinels_and_closed_then_unclosed_think(self) -> None:
        from tool_eval_bench.domain.plugin import strip_thinking

        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="[no content: MAX_TOKENS]",
                    reasoning="partial thought",
                    finish_reason="length",
                )
            )
            is None
        )
        assert (
            final_answer_text(
                ChatCompletionResult(
                    content="[no content: refusal (cyber)]",
                    finish_reason="refusal",
                )
            )
            == ""
        )

        mixed = "<think>ans</think>\n<think>unfinished"
        assert strip_thinking(mixed, fallback_to_thought=False) is None
        assert strip_thinking(mixed, fallback_to_thought=True) == "ans"
        assert strip_thinking("<think>  </think><think>unfinished", fallback_to_thought=True) == ""
        assert final_answer_text(ChatCompletionResult(content=mixed, finish_reason="stop")) == "ans"
        assert (
            final_answer_text(ChatCompletionResult(content=mixed, finish_reason="length")) is None
        )


@pytest.mark.asyncio
class TestTruncatedTurns:
    async def test_gsm8k_does_not_grade_unfinished_reasoning(self) -> None:
        # The stray "12" in the unfinished reasoning matches the ground truth.
        items = [GSM8KItem(0, "How many?", "#### 12", 12.0)]
        result = await GSM8KPlugin().run(
            _FixedAdapter(_truncated("First, 12 apples, then")),
            model="m",
            base_url="http://x",
            n_shots=0,
            _preloaded_items=items,
        )
        assert result.details["correct"] == 0
        assert result.details["truncated"] == 1
        assert result.details["errors"] == 0
        row = result.item_results[0]
        assert row["truncated"] is True
        assert row["extraction_method"] == "truncated"
        report = "\n".join(GSM8KPlugin().render_report_section(result))
        assert "**Truncated**: 1" in report

    async def test_mmlu_does_not_grade_unfinished_reasoning(self) -> None:
        items = [_mmlu_item(0, "anatomy", answer=0)]
        result = await MMLUPlugin().run(
            _FixedAdapter(_truncated("Option A looks")),
            model="m",
            base_url="http://x",
            n_shots=0,
            _preloaded_items={"test": items, "dev": []},
        )
        assert result.details["correct"] == 0
        assert result.details["truncated"] == 1
        assert result.item_results[0]["truncated"] is True
        report = "\n".join(MMLUPlugin().render_report_section(result))
        assert "**Truncated**: 1" in report

    async def test_ifeval_fails_every_instruction(self) -> None:
        result = await IFEvalPlugin().run(
            _FixedAdapter(_truncated("no commas here")),
            model="m",
            base_url="http://x",
            _preloaded_items=_IFEVAL_ITEMS,
        )
        assert result.details["prompts_passed"] == 0
        assert result.details["truncated"] == 2
        assert result.details["instructions_passed"] == 0
        assert result.details["instructions_total"] == 2
        assert result.details["constraint_types"]["punctuation:no_comma"]["passed"] == 0
        report = "\n".join(IFEvalPlugin().render_report_section(result))
        assert "**Truncated**: 2" in report

    async def test_finished_reasoning_is_still_graded(self) -> None:
        items = [GSM8KItem(0, "How many?", "#### 12", 12.0)]
        result = await GSM8KPlugin().run(
            _FixedAdapter(
                ChatCompletionResult(content="", reasoning="#### 12", finish_reason="stop")
            ),
            model="m",
            base_url="http://x",
            n_shots=0,
            _preloaded_items=items,
        )
        assert result.details["correct"] == 1
        assert result.details["truncated"] == 0


# ---------------------------------------------------------------------------
# Empty selections fail instead of saving 0/0
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestEmptySelection:
    async def test_gsm8k(self) -> None:
        with pytest.raises(ValueError, match="no questions"):
            await GSM8KPlugin().run(
                _FixedAdapter(ChatCompletionResult(content="#### 1")),
                model="m",
                base_url="http://x",
                _preloaded_items=[],
            )

    async def test_ifeval(self) -> None:
        with pytest.raises(ValueError, match="no prompts"):
            await IFEvalPlugin().run(
                _FixedAdapter(ChatCompletionResult(content="ok")),
                model="m",
                base_url="http://x",
                _preloaded_items=[],
            )

    async def test_mmlu_filter_matching_nothing(self) -> None:
        items = [_mmlu_item(0, "anatomy")]
        with pytest.raises(ValueError, match="no questions"):
            await MMLUPlugin().run(
                _FixedAdapter(ChatCompletionResult(content="A")),
                model="m",
                base_url="http://x",
                subjects=["philosophy"],
                _preloaded_items={"test": items, "dev": []},
            )

    async def test_mmlu_unknown_subject_fails_before_loading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin

        def fail_download(*args: Any, **kwargs: Any) -> list[MMLUItem]:
            raise AssertionError("an unknown subject must not trigger a download")

        monkeypatch.setattr(mmlu_plugin, "load_dataset", fail_download)
        with pytest.raises(ValueError, match="anatomyy"):
            await MMLUPlugin().run(
                _FixedAdapter(ChatCompletionResult(content="A")),
                model="m",
                base_url="http://x",
                subjects=["anatomyy"],
            )


# ---------------------------------------------------------------------------
# MMLU subject resolution and stratified sampling
# ---------------------------------------------------------------------------


class TestResolveSubjects:
    def test_category_matches_in_any_case(self) -> None:
        stem = {s for s, cat in SUBJECT_CATEGORIES.items() if cat == "STEM"}
        assert resolve_subjects(["stem"]) == stem
        assert resolve_subjects(["STEM"]) == stem

    def test_exact_subject(self) -> None:
        assert resolve_subjects(["anatomy"]) == {"anatomy"}

    def test_subject_matches_in_any_case(self) -> None:
        assert resolve_subjects(["Anatomy"]) == {"anatomy"}

    def test_unknown_name_lists_the_valid_choices(self) -> None:
        with pytest.raises(ValueError) as exc:
            resolve_subjects(["anatomy", "astrology"])
        message = str(exc.value)
        assert "astrology" in message
        assert "STEM" in message
        assert "anatomy" in message.split("Subjects:")[1]


class TestSelectItems:
    _COUNTS = {"abstract_algebra": 100, "anatomy": 135, "astronomy": 152, "virology": 166}

    def test_quotas_are_proportional_across_every_subject(self) -> None:
        pool = _mmlu_pool(self._COUNTS)
        selected = select_items(pool, None, 50)
        per_subject = {s: sum(1 for it in selected if it.subject == s) for s in self._COUNTS}
        # Exact shares of 50 over 553: 9.04, 12.21, 13.74, 15.01.
        assert per_subject == {
            "abstract_algebra": 9,
            "anatomy": 12,
            "astronomy": 14,
            "virology": 15,
        }
        assert len(selected) == 50

    def test_takes_the_first_items_of_each_subject_in_dataset_order(self) -> None:
        pool = _mmlu_pool(self._COUNTS)
        selected = select_items(pool, None, 50)
        assert [it.index for it in selected] == sorted(it.index for it in selected)
        anatomy = [it.index for it in selected if it.subject == "anatomy"]
        assert anatomy == list(range(100, 112))

    def test_remainder_ties_go_to_the_alphabetically_first_subject(self) -> None:
        pool = _mmlu_pool({"anatomy": 1, "virology": 1})
        assert [it.subject for it in select_items(pool, None, 1)] == ["anatomy"]

    def test_is_deterministic(self) -> None:
        pool = _mmlu_pool(self._COUNTS)
        assert select_items(pool, None, 37) == select_items(pool, None, 37)

    def test_filter_applies_before_the_limit(self) -> None:
        pool = _mmlu_pool(self._COUNTS)
        selected = select_items(pool, ["anatomy", "virology"], 10)
        assert {it.subject for it in selected} == {"anatomy", "virology"}
        assert len(selected) == 10

    @pytest.mark.parametrize("limit", [0, 553, 1000])
    def test_no_limit_or_a_limit_past_the_pool_keeps_everything(self, limit: int) -> None:
        pool = _mmlu_pool(self._COUNTS)
        assert select_items(pool, None, limit) == pool

    @pytest.mark.asyncio
    async def test_plugin_records_the_sampling(self) -> None:
        pool = _mmlu_pool({"anatomy": 4, "virology": 4})
        result = await MMLUPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="A")),
            model="m",
            base_url="http://x",
            n_shots=0,
            limit=4,
            _preloaded_items={"test": pool, "dev": []},
        )
        assert result.details["total"] == 4
        assert result.details["sampling"] == "stratified"
        assert {r["subject"] for r in result.item_results} == {"anatomy", "virology"}


# ---------------------------------------------------------------------------
# Run identity: shuffle seed, dataset revision, item hash
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIdentity:
    _ITEMS = [GSM8KItem(i, f"q{i}", f"#### {i}", float(i)) for i in range(20)]

    async def _run(self, **kwargs: Any) -> Any:
        return await GSM8KPlugin().run(
            _FixedAdapter(ChatCompletionResult(content="#### 0")),
            model="m",
            base_url="http://x",
            n_shots=0,
            limit=5,
            _preloaded_items=self._ITEMS,
            **kwargs,
        )

    async def test_unseeded_shuffle_records_the_seed_it_drew(self) -> None:
        first = await self._run(shuffle=True)
        seed = first.details["shuffle_seed"]
        assert isinstance(seed, int)
        # Replaying the recorded seed selects the same questions.
        replay = await self._run(shuffle=True, seed=seed)
        assert replay.details["items_sha256"] == first.details["items_sha256"]
        assert [r["index"] for r in replay.item_results] == [r["index"] for r in first.item_results]

    async def test_seeded_shuffle_records_the_given_seed(self) -> None:
        result = await self._run(shuffle=True, seed=42)
        assert result.details["shuffle_seed"] == 42

    async def test_unshuffled_run_has_no_shuffle_seed(self) -> None:
        result = await self._run()
        assert result.details["shuffle_seed"] is None

    async def test_item_hash_tracks_the_graded_items(self) -> None:
        a = await self._run()
        b = await self._run()
        c = await self._run(shuffle=True, seed=3)
        assert a.details["items_sha256"] == b.details["items_sha256"]
        assert a.details["items_sha256"] != c.details["items_sha256"]

    async def test_mmlu_item_hash_covers_the_few_shot_exemplars(self) -> None:
        test = [_mmlu_item(0, "anatomy")]

        async def run(dev: list[MMLUItem]) -> Any:
            return await MMLUPlugin().run(
                _FixedAdapter(ChatCompletionResult(content="A")),
                model="m",
                base_url="http://x",
                n_shots=1,
                _preloaded_items={"test": test, "dev": dev},
            )

        a = await run([_mmlu_item(100, "anatomy")])
        b = await run([_mmlu_item(101, "anatomy")])
        assert a.details["items_sha256"] != b.details["items_sha256"]

    async def test_preloaded_data_without_a_manifest_has_unknown_revision(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        monkeypatch.chdir(tmp_path)
        result = await self._run()
        assert result.details["dataset_revision"] == "unknown"


def test_fresh_download_records_the_pinned_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from tool_eval_bench.plugins.gsm8k import dataset as gsm8k_dataset

    monkeypatch.chdir(tmp_path)
    items = [GSM8KItem(0, "q0", "#### 1", 1.0)]
    monkeypatch.setattr(gsm8k_dataset, "_download_dataset", lambda **_kw: (items, "datasets"))
    gsm8k_dataset.load_dataset()
    assert gsm8k_dataset.dataset_revision() == gsm8k_dataset._REVISION


# ---------------------------------------------------------------------------
# CLI: config identity and up-front validation
# ---------------------------------------------------------------------------


def _parse(tmp_path: Any, *flags: str) -> Any:
    from tool_eval_bench.cli.legacy_parser import _make_parser

    return _make_parser().parse_args([*flags, "--output-dir", str(tmp_path)])


def test_cli_rejects_an_unknown_mmlu_subject_before_downloading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from rich.console import Console

    from tool_eval_bench.cli import plugin_runners

    def fail_download(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("an unknown subject must not trigger a download")

    monkeypatch.setattr(plugin_runners, "load_dataset_with_progress", fail_download)
    args = _parse(tmp_path, "--mmlu-only", "--mmlu-subjects", "anatomy,anatomyy")
    console = Console(record=True, width=400)
    with pytest.raises(SystemExit) as exited:
        plugin_runners._run_mmlu_benchmark(
            console, "m", "M", "http://x/v1", None, args, output_dir=str(tmp_path)
        )
    assert exited.value.code == 1
    assert "anatomyy" in console.export_text()


def test_cli_rejects_an_empty_mmlu_subject_list_before_downloading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from rich.console import Console

    from tool_eval_bench.cli import plugin_runners

    def fail_download(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("an empty subject list must not trigger a download")

    monkeypatch.setattr(plugin_runners, "load_dataset_with_progress", fail_download)
    args = _parse(tmp_path, "--mmlu-only", "--mmlu-subjects", " , ")
    console = Console(record=True, width=400)
    with pytest.raises(SystemExit) as exited:
        plugin_runners._run_mmlu_benchmark(
            console, "m", "M", "http://x/v1", None, args, output_dir=str(tmp_path)
        )
    assert exited.value.code == 1
    assert "at least one" in console.export_text()


def test_cli_normalises_mmlu_subjects_in_the_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from rich.console import Console

    from tool_eval_bench.adapters import factory
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli import plugin_runners
    from tool_eval_bench.domain.plugin import BenchmarkResult

    async def fake_run(self: Any, adapter: Any, **kwargs: Any) -> BenchmarkResult:
        details = {"total": 1, "correct": 1, "errors": 0, "answered": 1}
        return BenchmarkResult("mmlu", 100.0, "100%", "★★★★★ Excellent", details=details)

    monkeypatch.setattr(MMLUPlugin, "run", fake_run)
    pool = [_mmlu_item(0, "anatomy")]
    monkeypatch.setattr(plugin_runners, "load_dataset_with_progress", lambda *a, **k: pool)
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", persisted.append)

    for flag in ("STEM", "stem, STEM"):
        args = _parse(tmp_path, "--mmlu-only", "--mmlu-subjects", flag)
        plugin_runners._run_mmlu_benchmark(
            Console(record=True), "m", "M", "http://x/v1", None, args, output_dir=str(tmp_path)
        )

    configs = [row["config"] for row in persisted]
    assert [c["subjects"] for c in configs] == ["stem", "stem"]
    assert configs[0]["config_fingerprint"] == configs[1]["config_fingerprint"]


def test_cli_config_separates_runs_by_extra_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from rich.console import Console

    from tool_eval_bench.adapters import factory
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli import plugin_runners
    from tool_eval_bench.domain.plugin import BenchmarkResult

    async def fake_run(self: Any, adapter: Any, **kwargs: Any) -> BenchmarkResult:
        details = {"total": 1, "correct": 1, "errors": 0, "answered": 1, "shuffle_seed": None}
        return BenchmarkResult("gsm8k", 100.0, "100%", "★★★★★ Excellent", details=details)

    monkeypatch.setattr(GSM8KPlugin, "run", fake_run)
    monkeypatch.setattr(plugin_runners, "load_dataset_with_progress", lambda *a, **k: [object()])
    monkeypatch.setattr(factory, "build_adapter", lambda *a, **k: object())
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", persisted.append)

    args = _parse(tmp_path, "--gsm8k-only")
    for extra in (None, {"top_k": 20}):
        plugin_runners._run_gsm8k_benchmark(
            Console(record=True),
            "m",
            "M",
            "http://x/v1",
            None,
            args,
            extra_params=extra,
            output_dir=str(tmp_path),
        )

    configs = [row["config"] for row in persisted]
    assert [c["extra_params"] for c in configs] == [None, {"top_k": 20}]
    assert configs[0]["config_fingerprint"] != configs[1]["config_fingerprint"]


@pytest.mark.asyncio
async def test_plugins_reject_negative_params_and_handle_unclosed_think_truncation() -> None:
    adapter = _FixedAdapter(
        ChatCompletionResult(
            content="<think>I think the answer is 12, A, K7QM-2XPD-9WLR",
            finish_reason="length",
        )
    )
    for plugin in (GSM8KPlugin(), MMLUPlugin(), IFEvalPlugin()):
        with pytest.raises(ValueError, match="limit"):
            await plugin.run(adapter, model="m", base_url="http://x", limit=-1)
    for plugin in (GSM8KPlugin(), MMLUPlugin()):
        with pytest.raises(ValueError, match="n_shots"):
            await plugin.run(adapter, model="m", base_url="http://x", n_shots=-1)

    g_res = await GSM8KPlugin().run(
        adapter,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items=[GSM8KItem(0, "Q?", "#### 12", 12.0)],
    )
    assert g_res.details["correct"] == 0
    assert g_res.details["truncated"] == 1

    m_res = await MMLUPlugin().run(
        adapter,
        model="m",
        base_url="http://x",
        n_shots=0,
        _preloaded_items={"test": [_mmlu_item(0, "anatomy")], "dev": []},
    )
    assert m_res.details["correct"] == 0
    assert m_res.details["truncated"] == 1

    i_res = await IFEvalPlugin().run(
        adapter,
        model="m",
        base_url="http://x",
        _preloaded_items=[IFEvalItem(1, "No commas.", ["punctuation:no_comma"], [{}])],
    )
    assert i_res.details["prompts_passed"] == 0
    assert i_res.details["truncated"] == 1

    n_case = build_cases([1024], [0.5], seed=1)[0]
    n_res = await NeedlePlugin().run(adapter, model="m", base_url="http://x", cases=[n_case])
    assert n_res.details["retrieved"] == 0


@pytest.mark.asyncio
async def test_gsm8k_parallel_task_crash_records_error_item_instead_of_dropping() -> None:
    items = [
        GSM8KItem(0, "Q1?", "#### 2", 2.0),
        GSM8KItem(1, "Q2?", "#### 4", 4.0),
    ]

    async def on_progress(done: int, total: int, result: dict[str, Any]) -> None:
        if result["index"] == 1:
            raise RuntimeError("progress crash for http://user:pw@host:8000/v1")

    result = await GSM8KPlugin().run(
        _FixedAdapter(ChatCompletionResult(content="#### 2", finish_reason="stop")),
        model="m",
        base_url="http://x",
        n_shots=0,
        concurrency=2,
        on_progress=on_progress,
        _preloaded_items=items,
    )

    assert len(result.item_results) == 2
    assert result.details["total"] == 2
    assert result.details["correct"] == 1
    assert result.details["errors"] == 0

    class BoomAdapter(_FixedAdapter):
        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            raise AssertionError("not reached")

    async def broken_eval(self: GSM8KPlugin, adapter: Any, *, item: GSM8KItem, **kw: Any) -> Any:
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

    plugin = GSM8KPlugin()
    monkey_orig = GSM8KPlugin._evaluate_one
    try:
        GSM8KPlugin._evaluate_one = broken_eval  # type: ignore[method-assign]
        crashed = await plugin.run(
            BoomAdapter(ChatCompletionResult(content="ok")),
            model="m",
            base_url="http://x",
            n_shots=0,
            concurrency=2,
            _preloaded_items=items,
        )
    finally:
        GSM8KPlugin._evaluate_one = monkey_orig  # type: ignore[method-assign]

    assert len(crashed.item_results) == 2
    assert crashed.details["correct"] == 1
    assert crashed.details["errors"] == 1
    err_item = crashed.item_results[1]
    assert err_item["is_error"] is True
    assert "pw" not in err_item["error"]
    assert "http://***:8000/v1" in err_item["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("plugin_name", ["gsm8k", "mmlu", "ifeval", "needle", "toolscale"])
async def test_cancelled_error_propagates_at_concurrency_2(plugin_name: str) -> None:
    """asyncio.CancelledError must propagate out of run() instead of becoming an error row."""
    import asyncio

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

    adapter = _CancellingAdapter()
    with pytest.raises(asyncio.CancelledError):
        if plugin_name == "gsm8k":
            await GSM8KPlugin().run(
                adapter,
                model="m",
                base_url="http://x",
                n_shots=0,
                concurrency=2,
                _preloaded_items=[
                    GSM8KItem(0, "Q1?", "#### 1", 1.0),
                    GSM8KItem(1, "Q2?", "#### 2", 2.0),
                ],
            )
        elif plugin_name == "mmlu":
            await MMLUPlugin().run(
                adapter,
                model="m",
                base_url="http://x",
                n_shots=0,
                concurrency=2,
                _preloaded_items={
                    "test": [_mmlu_item(0, "anatomy"), _mmlu_item(1, "anatomy")],
                    "dev": [],
                },
            )
        elif plugin_name == "ifeval":
            await IFEvalPlugin().run(
                adapter,
                model="m",
                base_url="http://x",
                concurrency=2,
                _preloaded_items=_IFEVAL_ITEMS,
            )
        elif plugin_name == "needle":
            await NeedlePlugin().run(
                adapter,
                model="m",
                base_url="http://x",
                concurrency=2,
                cases=build_cases([1024], [0.0, 1.0], seed=1),
            )
        elif plugin_name == "toolscale":
            catalog = load_builtin_catalog()
            ts_items = build_items(
                catalog, counts=[4], similarities=["distinct"], limit=2, trials=1, seed=1
            )
            await ToolscalePlugin().run(
                adapter,
                model="m",
                base_url="http://x",
                concurrency=2,
                items=ts_items,
                catalog=catalog,
            )


@pytest.mark.asyncio
async def test_mmlu_builds_messages_lazily_inside_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MMLU must not materialize all prompts before acquiring a concurrency slot."""
    import asyncio

    from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin

    orig_build = mmlu_plugin.build_messages
    built_count = 0
    first_in_flight = asyncio.Event()
    release_first = asyncio.Event()

    def tracking_build(*args: Any, **kwargs: Any) -> Any:
        nonlocal built_count
        built_count += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(mmlu_plugin, "build_messages", tracking_build)

    class _PausingAdapter:
        def __init__(self) -> None:
            self.calls = 0

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            self.calls += 1
            if self.calls == 1:
                first_in_flight.set()
                await release_first.wait()
            return ChatCompletionResult(content="A", finish_reason="stop")

    items = [_mmlu_item(i, "anatomy") for i in range(3)]
    run_task = asyncio.create_task(
        MMLUPlugin().run(
            _PausingAdapter(),
            model="m",
            base_url="http://x",
            n_shots=0,
            concurrency=1,
            _preloaded_items={"test": items, "dev": []},
        )
    )
    await first_in_flight.wait()
    await asyncio.sleep(0)
    assert built_count == 1, f"expected 1 prompt built while slot 1 is busy, got {built_count}"
    release_first.set()
    result = await run_task
    assert result.details["total"] == 3
    assert built_count == 3
