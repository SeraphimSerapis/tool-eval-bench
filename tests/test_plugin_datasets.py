"""Shared dataset loading: cache hit, download, resume wording, and failure."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tool_eval_bench.cli.plugin_datasets import load_dataset_with_progress


def _console() -> tuple[Console, StringIO]:
    buffer = StringIO()
    return Console(file=buffer, width=200, no_color=True), buffer


def test_cache_hit_loads_without_downloading(tmp_path: Path) -> None:
    cache = tmp_path / "test.jsonl"
    cache.write_text("{}", encoding="utf-8")
    console, buffer = _console()
    calls: list[dict] = []

    def load(**kwargs):
        calls.append(kwargs)
        return ["a", "b", "c"]

    items = load_dataset_with_progress(
        console,
        name="GSM8K",
        noun="questions",
        cache_path=cache,
        load=load,
        cache_note="data/gsm8k/test.jsonl",
    )

    assert items == ["a", "b", "c"]
    assert calls == [{}], "a cache hit must not pass a progress callback"
    output = buffer.getvalue()
    assert "Loading GSM8K from cache" in output
    assert "3 questions" in output
    assert "Downloading" not in output


def test_download_reports_progress_and_cache_location(tmp_path: Path) -> None:
    console, buffer = _console()

    def load(on_progress=None):
        if on_progress:
            on_progress(50, 100)
        return ["x"] * 7

    items = load_dataset_with_progress(
        console,
        name="IFEval",
        noun="prompts",
        cache_path=tmp_path / "missing.jsonl",
        load=load,
        cache_note="data/ifeval/prompts.jsonl",
    )

    assert items is not None and len(items) == 7
    output = buffer.getvalue()
    assert "Downloaded" in output
    assert "7 prompts" in output
    assert "data/ifeval/prompts.jsonl" in output


def _capture_status(console: Console, sink: list[str]) -> None:
    """Record spinner text, which a non-terminal console never writes out."""
    original = console.status

    def status(message, **kwargs):
        sink.append(str(message))
        return original(message, **kwargs)

    console.status = status  # type: ignore[method-assign]


def test_a_partial_download_switches_the_wording_to_resuming(tmp_path: Path) -> None:
    partial = tmp_path / "test.partial.jsonl"
    partial.write_text("{}", encoding="utf-8")
    console, _ = _console()
    messages: list[str] = []
    _capture_status(console, messages)

    load_dataset_with_progress(
        console,
        name="MMLU",
        noun="questions",
        cache_path=tmp_path / "missing.jsonl",
        load=lambda **kw: ["y"],
        cache_note="data/mmlu/test.jsonl",
        partial_path=partial,
    )

    assert any("Resuming MMLU download" in m for m in messages)


def test_without_a_partial_file_the_wording_stays_downloading(tmp_path: Path) -> None:
    console, _ = _console()
    messages: list[str] = []
    _capture_status(console, messages)

    load_dataset_with_progress(
        console,
        name="MMLU",
        noun="questions",
        cache_path=tmp_path / "missing.jsonl",
        load=lambda **kw: ["y"],
        cache_note="data/mmlu/test.jsonl",
        partial_path=tmp_path / "absent.partial.jsonl",
    )

    assert any("Downloading MMLU dataset" in m for m in messages)
    assert not any("Resuming" in m for m in messages)


def test_failure_returns_none_and_explains_why(tmp_path: Path) -> None:
    console, buffer = _console()

    def load(on_progress=None):
        raise RuntimeError("429 Too Many Requests")

    items = load_dataset_with_progress(
        console,
        name="MMLU",
        noun="questions",
        cache_path=tmp_path / "missing.jsonl",
        load=load,
        cache_note="data/mmlu/test.jsonl",
        partial_path=tmp_path / "test.partial.jsonl",
    )

    assert items is None, "the caller relies on None to stop cleanly"
    output = buffer.getvalue()
    assert "Failed to download MMLU dataset" in output
    assert "429 Too Many Requests" in output
    assert "rate limiting" in output
    assert "Progress is saved" in output, "a resumable loader must say so"


def test_a_non_resumable_failure_omits_the_resume_hint(tmp_path: Path) -> None:
    console, buffer = _console()

    def load(on_progress=None):
        raise RuntimeError("boom")

    items = load_dataset_with_progress(
        console,
        name="GSM8K",
        noun="questions",
        cache_path=tmp_path / "missing.jsonl",
        load=load,
        cache_note="data/gsm8k/test.jsonl",
    )

    assert items is None
    output = buffer.getvalue()
    assert "Failed to download GSM8K dataset" in output
    assert "Progress is saved" not in output, "GSM8K downloads cannot resume"


def test_ifeval_and_mmlu_cache_roundtrip_and_download_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.plugins import hf_utils
    from tool_eval_bench.plugins.ifeval import dataset as ifeval
    from tool_eval_bench.plugins.mmlu import dataset as mmlu

    if_path = tmp_path / "if.jsonl"
    if_items = [ifeval.IFEvalItem(1, "p", ["id"], [{"x": 1}])]
    ifeval._save_to_cache(if_path, if_items)
    loaded_if = ifeval._load_from_cache(if_path)
    assert loaded_if == if_items
    assert ifeval._item_to_row(loaded_if[0])["key"] == 1
    assert (
        ifeval._rows_to_items(
            [{"key": "2", "prompt": "p2", "instruction_id_list": ["x"], "kwargs": [{}]}]
        )[0].key
        == 2
    )

    mm_path = tmp_path / "mm.jsonl"
    mm_items = [mmlu.MMLUItem(0, "q", "anatomy", ["a", "b", "c", "d"], 1)]
    mmlu._save_to_cache(mm_path, mm_items)
    loaded = mmlu._load_from_cache(mm_path)[0]
    assert loaded == mm_items[0]
    assert loaded.answer_letter == "B"
    assert loaded.category == "STEM"
    assert mmlu._item_to_row(loaded)["answer"] == 1
    assert mmlu.MMLUItem(1, "q", "unknown", ["a", "b", "c", "d"], 0).category == "Other"

    rows = [
        {
            "question": "q",
            "subject": "anatomy",
            "choices": ["a", "b", "c", "d"],
            "answer": "2",
        }
    ]

    def library_rows(dataset: str, *args: object, **kwargs: object) -> list[dict[str, object]]:
        if dataset == "google/IFEval":
            return [{"key": "2", "prompt": "p", "instruction_id_list": ["x"], "kwargs": [{}]}]
        return rows

    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", library_rows)
    assert mmlu._download_dataset()[0][0].answer == 2
    assert ifeval._download_dataset()[0][0].key == 2

    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_utils, "download_rows_paginated", lambda *args, **kwargs: rows)
    assert mmlu._download_dataset()[1] == "rest_api"


def test_ifeval_and_mmlu_load_dataset_uses_cache_or_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.plugins.ifeval import dataset as ifeval
    from tool_eval_bench.plugins.mmlu import dataset as mmlu

    if_cache = tmp_path / "ifeval" / "prompts.jsonl"
    monkeypatch.setattr(ifeval, "_CACHE_DIR", if_cache.parent)
    monkeypatch.setattr(ifeval, "_CACHE_FILE", if_cache)
    monkeypatch.setattr(ifeval, "_find_cache_file", lambda: if_cache)
    item = ifeval.IFEvalItem(1, "p", [], [])
    monkeypatch.setattr(ifeval, "_download_dataset", lambda **kwargs: ([item], "test"))
    assert ifeval.load_dataset(force_download=True) == [item]
    assert ifeval.load_dataset() == [item]

    mm_cache = tmp_path / "mmlu" / "test.jsonl"
    monkeypatch.setattr(mmlu, "_CACHE_DIR", mm_cache.parent)
    monkeypatch.setattr(mmlu, "_find_cache_file", lambda split="test": mm_cache)
    mm_item = mmlu.MMLUItem(0, "q", "anatomy", ["a", "b", "c", "d"], 0)
    monkeypatch.setattr(mmlu, "_download_dataset", lambda **kwargs: ([mm_item], "test"))
    assert mmlu.load_dataset(force_download=True) == [mm_item]
    assert mmlu.load_dataset() == [mm_item]


def test_load_dataset_with_progress_handles_corrupt_cache_and_gsm8k_passes_partial_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import argparse
    import json
    from io import StringIO

    from rich.console import Console

    from tool_eval_bench.cli import plugin_accuracy
    from tool_eval_bench.cli.plugin_datasets import load_dataset_with_progress

    # R6.2: corrupt cache JSONDecodeError is reported cleanly instead of crashing.
    cache = tmp_path / "broken.jsonl"
    cache.write_text('{"bad": ', encoding="utf-8")

    def bad_load(*_args: object, **_kwargs: object) -> list[object]:
        raise json.JSONDecodeError("Expecting value", '{"bad": ', 8)

    buf = StringIO()
    out = load_dataset_with_progress(
        Console(file=buf, width=120, no_color=True),
        name="GSM8K",
        noun="questions",
        cache_path=cache,
        load=bad_load,
        cache_note="data/gsm8k/test.jsonl",
    )
    assert out is None
    assert "Failed to load cached GSM8K dataset" in buf.getvalue()

    # R6.5: run_gsm8k_benchmark forwards partial_path for resume UI support.
    seen_kwargs: dict[str, object] = {}

    def fake_loader(*args: object, **kwargs: object) -> None:
        seen_kwargs.update(kwargs)
        return None

    from tool_eval_bench.plugins.gsm8k import dataset as gsm8k_dataset
    from tool_eval_bench.plugins.hf_utils import partial_cache_path

    args = argparse.Namespace(gsm8k_shots=0, gsm8k_limit=1, gsm8k_shuffle=False, parallel=1)
    with pytest.raises(SystemExit):
        plugin_accuracy.run_gsm8k_benchmark(
            Console(file=StringIO(), width=120),
            "m",
            "m",
            "http://localhost:8000",
            None,
            args,
            load_dataset_fn=fake_loader,
        )
    expected_cache = gsm8k_dataset._find_cache_file()
    assert seen_kwargs["cache_path"] == expected_cache
    assert seen_kwargs["partial_path"] == partial_cache_path(expected_cache)


# ---------------------------------------------------------------------------
# Offload downloads off the event loop (folded from test_plugin_dataset_offload.py)
# ---------------------------------------------------------------------------


class _OffloadStop(Exception):
    pass


class _OffloadUnusedAdapter:
    pass


def _instantiate_plugin(module: Any) -> Any:
    from tool_eval_bench.domain.plugin import BenchmarkPlugin

    for value in vars(module).values():
        if isinstance(value, type) and issubclass(value, BenchmarkPlugin):
            if value is not BenchmarkPlugin:
                return value()
    raise AssertionError(f"no plugin class in {module.__name__}")


def _offload_plugin_params():
    from tool_eval_bench.plugins.gsm8k import plugin as gsm8k_plugin
    from tool_eval_bench.plugins.ifeval import plugin as ifeval_plugin
    from tool_eval_bench.plugins.mmlu import plugin as mmlu_plugin
    from tool_eval_bench.plugins.mmlu_pro import plugin as mmlu_pro_plugin

    return [
        pytest.param(gsm8k_plugin, "gsm8k", id="gsm8k"),
        pytest.param(mmlu_plugin, "mmlu", id="mmlu"),
        pytest.param(mmlu_pro_plugin, "mmlu-pro", id="mmlu-pro"),
        pytest.param(ifeval_plugin, "ifeval", id="ifeval"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("module", "name"), _offload_plugin_params())
async def test_the_loader_runs_off_the_event_loop(
    module: Any, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    loader_threads: list[int] = []

    def record(*args: object, **kwargs: object) -> list:
        loader_threads.append(threading.get_ident())
        raise _OffloadStop

    monkeypatch.setattr(module, "load_dataset", record)
    plugin = _instantiate_plugin(module)
    with pytest.raises(_OffloadStop):
        await plugin.run(_OffloadUnusedAdapter(), model="m", base_url="http://localhost:1")

    assert loader_threads, "the loader was never called"
    assert loader_threads[0] != threading.get_ident(), (
        f"{name} loaded its dataset on the event loop's thread"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("module", "name"), _offload_plugin_params())
async def test_a_slow_download_does_not_stall_other_tasks(
    module: Any, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading

    loader_started = threading.Event()
    release_loader = threading.Event()
    ticker_ran_while_blocked = False
    loading_done = False

    def slow(*args: object, **kwargs: object) -> list:
        loader_started.set()
        if not release_loader.wait(timeout=2.0):
            raise AssertionError(f"{name} blocked the event loop; ticker never ran")
        raise _OffloadStop

    monkeypatch.setattr(module, "load_dataset", slow)
    plugin = _instantiate_plugin(module)

    async def loading() -> None:
        nonlocal loading_done
        try:
            with pytest.raises(_OffloadStop):
                await plugin.run(_OffloadUnusedAdapter(), model="m", base_url="http://localhost:1")
        finally:
            loading_done = True

    async def ticker() -> None:
        nonlocal ticker_ran_while_blocked
        while not loader_started.is_set() and not loading_done:
            await asyncio.sleep(0)
        if loader_started.is_set():
            ticker_ran_while_blocked = True
            release_loader.set()

    await asyncio.gather(loading(), ticker())
    assert ticker_ran_while_blocked, f"{name} blocked the event loop during dataset download"


# ---------------------------------------------------------------------------
# GSM8K dataset loader, cache, and prompts
# ---------------------------------------------------------------------------


def test_gsm8k_ground_truth_cache_and_prompts(tmp_path: Path) -> None:

    from tool_eval_bench.plugins.gsm8k.dataset import (
        GSM8KItem,
        _extract_ground_truth,
        _item_to_row,
        _load_from_cache,
        _save_to_cache,
    )
    from tool_eval_bench.plugins.gsm8k.prompts import (
        FEW_SHOT_EXAMPLES,
        SYSTEM_PROMPT,
        build_messages,
    )

    assert _extract_ground_truth("Some steps\n#### 18") == 18.0
    assert _extract_ground_truth("Work...\n#### 70,000") == 70_000.0
    assert _extract_ground_truth("Loss\n#### -5") == -5.0
    assert _extract_ground_truth("Result\n#### 3.14") == pytest.approx(3.14)
    for bad in ("No marker here", ""):
        with pytest.raises(ValueError, match="No #### pattern"):
            _extract_ground_truth(bad)

    items = [
        GSM8KItem(index=0, question="Q1?", raw_answer="A1\n#### 5", ground_truth=5.0),
        GSM8KItem(index=1, question="Q2?", raw_answer="A2\n#### 10", ground_truth=10.0),
        GSM8KItem(
            index=2, question="Q3 with émojis 🎉?", raw_answer="A3\n#### 42", ground_truth=42.0
        ),
    ]
    assert _item_to_row(items[0]) == {
        "index": 0,
        "question": "Q1?",
        "raw_answer": "A1\n#### 5",
        "ground_truth": 5.0,
    }
    cache_file = tmp_path / "test.jsonl"
    _save_to_cache(cache_file, items)
    assert len(cache_file.read_text(encoding="utf-8").strip().split("\n")) == 3
    loaded = _load_from_cache(cache_file)
    assert loaded == items and loaded[2].question == "Q3 with émojis 🎉?"

    sparse = tmp_path / "sparse.jsonl"
    sparse.write_text(
        '{"index":0,"question":"Q","raw_answer":"A\\n#### 1","ground_truth":1}\n\n'
        '{"index":1,"question":"Q2","raw_answer":"A\\n#### 2","ground_truth":2}\n\n',
        encoding="utf-8",
    )
    assert len(_load_from_cache(sparse)) == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert _load_from_cache(empty) == []

    assert "math" in SYSTEM_PROMPT.lower()
    assert len(FEW_SHOT_EXAMPLES) == 8 and all("####" in ex["answer"] for ex in FEW_SHOT_EXAMPLES)
    assert len(build_messages("What is 2+2?", n_shots=0)) == 2
    assert len(build_messages("Q?", n_shots=3)) == 8
    msgs_8 = build_messages("What is 2+2?", n_shots=8)
    assert len(msgs_8) == 18 and len(build_messages("Q?", n_shots=100)) == 18
    assert all(
        msgs_8[i]["role"] == "user" and msgs_8[i + 1]["role"] == "assistant"
        for i in range(1, 17, 2)
    )
    with pytest.raises(ValueError, match="n_shots"):
        build_messages("Q?", n_shots=-1)


def test_gsm8k_rest_download_and_load_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.plugins import hf_utils
    from tool_eval_bench.plugins.gsm8k import dataset as gsm

    items = gsm._rows_to_items(
        [{"question": "q", "answer": "work #### 1,200"}, {"question": "bad", "answer": "no marker"}]
    )
    assert len(items) == 1 and items[0].ground_truth == 1200.0

    cache = tmp_path / "gsm8k" / "test.jsonl"
    partial = tmp_path / "gsm8k" / "test.partial.jsonl"
    monkeypatch.setattr(gsm, "_CACHE_DIR", cache.parent)
    monkeypatch.setattr(gsm, "_CACHE_FILE", cache)
    monkeypatch.setattr(gsm, "_find_cache_file", lambda: cache)
    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", lambda *a, **k: None)
    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda dataset, config: {"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
    )
    monkeypatch.setattr(
        hf_utils,
        "_fetch_with_retry",
        lambda url, **kw: {
            "rows": [
                {"row_idx": 0, "row": {"question": "q", "answer": "work #### 2"}},
                {"row_idx": 1, "row": {"question": "bad", "answer": "none"}},
            ]
        },
    )

    progress: list[tuple[int, int]] = []
    downloaded, method = gsm._download_dataset(on_progress=lambda a, b: progress.append((a, b)))
    assert method == "rest_api" and len(downloaded) == 1 and downloaded[0].ground_truth == 2
    assert progress == [(2, 2)] and partial.exists()
    assert gsm.load_dataset(force_download=True)[0].ground_truth == 2
    assert not partial.exists() and gsm.load_dataset()[0].ground_truth == 2


def test_mmlu_pro_variants_options_cache_and_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.plugins import hf_utils
    from tool_eval_bench.plugins.mmlu_pro import dataset as mmlu_pro

    assert mmlu_pro.validate_dataset(" ORIGINAL ") == "original"
    assert mmlu_pro.validate_dataset("Clean") == "clean"
    assert mmlu_pro.dataset_repo("original") == "TIGER-Lab/MMLU-Pro"
    assert mmlu_pro.dataset_repo("clean") == "adamallcock/mmlu-pro-clean"
    with pytest.raises(ValueError, match="original, clean"):
        mmlu_pro.validate_dataset("other")

    assert mmlu_pro._find_cache_file("test", "original") == Path(
        "data/mmlu_pro/original/test.jsonl"
    )
    assert mmlu_pro._find_cache_file("validation", "clean") == Path(
        "data/mmlu_pro/clean/validation.jsonl"
    )
    assert mmlu_pro._partial_cache_file("test", "clean") == Path(
        "data/mmlu_pro/clean/test.partial.jsonl"
    )

    assert mmlu_pro._clean_options(["a", "b", "c", "N/A", "N/A"], 1) == ["a", "b", "c"]
    assert mmlu_pro._clean_options(["a", "b", "N/A", "N/A"], 2) == ["a", "b", "N/A"]
    for bad_opts, bad_idx in [([], 0), (["a", "b"], -1), (["a", "b"], 2), (["a"] * 11, 0)]:
        with pytest.raises(ValueError):
            mmlu_pro._clean_options(bad_opts, bad_idx)
    with pytest.raises(ValueError):
        mmlu_pro._clean_options(["a", "b"], True)

    cache_file = tmp_path / "clean" / "test.jsonl"
    item = mmlu_pro.MMLUProItem(
        question_id=42,
        question="Which one?",
        category="computer science",
        options=["a", "b", "c", "d", "e"],
        answer_index=4,
        cot_content="A: Step 1. The answer is (E).",
        src="mmlu",
    )
    assert item.answer_letter == "E"
    assert mmlu_pro._item_to_row(item)["answer_index"] == 4
    mmlu_pro._save_to_cache(cache_file, [item])
    loaded = mmlu_pro._load_from_cache(cache_file)
    assert loaded == [item]

    raw_rows = [
        {
            "question_id": 7,
            "question": "Q7?",
            "category": "Biology",
            "options": ["x", "y", "z", "N/A"],
            "answer": "C",
            "cot_content": None,
            "src": None,
        },
        {
            "question_id": 8,
            "question": "Q8?",
            "category": "math",
            "options": ["p", "q", "r"],
            "answer_index": 1,
            "answer": "B",
        },
    ]
    parsed = mmlu_pro._rows_to_items(raw_rows)
    assert parsed[0].category == "biology" and parsed[0].options == ["x", "y", "z"]
    assert parsed[0].answer_index == 2 and parsed[0].cot_content == ""
    assert parsed[1].answer_letter == "B"
    assert (
        mmlu_pro._rows_to_items(
            [{"question": "Q", "category": "math", "options": ["x", "y"], "answer": 1}]
        )[0].question_id
        == 0
    )
    assert (
        mmlu_pro._row_to_item(
            {
                "question_id": 1,
                "question": "Q",
                "category": "custom",
                "options": ["x", "y"],
                "answer": "1",
            }
        ).answer_index
        == 1
    )
    with pytest.raises(KeyError, match="question_id"):
        mmlu_pro._row_to_item(
            {"question": "Q", "category": "math", "options": ["x", "y"], "answer": "A"}
        )
    with pytest.raises(ValueError, match="answer_index"):
        mmlu_pro._row_to_item(
            {"question_id": 1, "question": "Q", "category": "math", "options": ["x", "y"]}
        )

    seen_calls: list[tuple[str, str, str, str | None]] = []

    def fake_lib(
        dataset: str, config: str, split: str, *, revision: str | None = None, **kw: Any
    ) -> list[dict[str, Any]]:
        seen_calls.append((dataset, config, split, revision))
        return raw_rows

    monkeypatch.setattr(mmlu_pro, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", fake_lib)
    dl_items, method = mmlu_pro._download_dataset("validation", dataset="clean")
    assert method == "datasets" and len(dl_items) == 2
    assert seen_calls == [
        (
            "adamallcock/mmlu-pro-clean",
            "default",
            "validation",
            mmlu_pro.DATASET_REVISIONS["clean"],
        )
    ]

    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", lambda *a, **kw: None)
    monkeypatch.setattr(hf_utils, "download_rows_paginated", lambda *a, **kw: raw_rows)
    assert mmlu_pro._download_dataset("test", dataset="original")[1] == "rest_api"

    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", fake_lib)
    loaded_clean = mmlu_pro.load_dataset("test", dataset="clean", force_download=True)
    assert len(loaded_clean) == 2
    assert mmlu_pro.dataset_revision("clean") == mmlu_pro.DATASET_REVISIONS["clean"]
    assert mmlu_pro.dataset_revision("original") == "unknown"
    # Second call hits cache without downloading.
    monkeypatch.setattr(
        mmlu_pro, "_download_dataset", lambda *a, **k: pytest.fail("unexpected download")
    )
    assert mmlu_pro.load_dataset("test", dataset="clean") == loaded_clean


def test_hf_utils_url_encoding_preserves_slash_and_escapes_delimiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.plugins import hf_utils

    seen_urls: list[str] = []

    def fake_fetch(url: str, **kwargs: object) -> dict[str, Any]:
        seen_urls.append(url)
        if "/info?" in url:
            return {"dataset_info": {"splits": {"train split&1?a#b": {"num_examples": 1}}}}
        return {"rows": [{"row": {"q": "ok"}}]}

    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)
    rows = hf_utils.download_rows_paginated(
        "openai/gsm8k", "cfg &? #1", "train split&1?a#b", page_size=1
    )
    assert rows == [{"q": "ok"}]
    assert seen_urls == [
        "https://datasets-server.huggingface.co/info?dataset=openai/gsm8k&config=cfg+%26%3F+%231",
        "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=cfg+%26%3F+%231&split=train+split%261%3Fa%23b&offset=0&length=1",
    ]


@pytest.mark.parametrize("payload", [b"[1, 2]", b'"text"', b"null", b"42"])
def test_fetch_with_retry_rejects_non_dict_json_without_retrying(
    monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    from tool_eval_bench.plugins import hf_utils

    attempts = 0
    slept: list[float] = []

    class _Resp:
        def read(self) -> bytes:
            return payload

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(url: str, timeout: int | None = None) -> _Resp:
        nonlocal attempts
        attempts += 1
        return _Resp()

    monkeypatch.setattr(hf_utils.time, "sleep", slept.append)
    monkeypatch.setattr(hf_utils.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ValueError, match="Expected JSON object"):
        hf_utils._fetch_with_retry("https://example.test/rows", max_retries=3)
    assert attempts == 1 and slept == []


def test_fetch_with_retry_decodes_utf8_and_retries_invalid_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.plugins import hf_utils

    bodies = [b'{"q": "\xff\xfe"}', '{"q": "café"}'.encode()]
    attempts = 0

    class _Resp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(url: str, timeout: int | None = None) -> _Resp:
        nonlocal attempts
        body = bodies[attempts]
        attempts += 1
        return _Resp(body)

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    monkeypatch.setattr(hf_utils.urllib.request, "urlopen", fake_urlopen)
    assert hf_utils._fetch_with_retry("https://example.test/rows", max_retries=3) == {"q": "café"}
    assert attempts == 2


@pytest.mark.parametrize("bad_page_size", [0, -1, True, False, 1.5, "10"])
def test_download_rows_paginated_rejects_invalid_page_size_before_network(
    monkeypatch: pytest.MonkeyPatch, bad_page_size: Any
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(
        hf_utils, "get_dataset_info", lambda *a, **k: pytest.fail("unexpected network call")
    )
    with pytest.raises(ValueError, match="page_size must be a positive integer"):
        hf_utils.download_rows_paginated("ds", "cfg", "test", page_size=bad_page_size)


@pytest.mark.parametrize(
    "bad_info",
    [
        [],
        {},
        {"dataset_info": "bad"},
        {"dataset_info": {"splits": "bad"}},
        {"dataset_info": {"splits": {"test": "bad"}}},
        {"dataset_info": {"splits": {"test": {"num_examples": True}}}},
        {"dataset_info": {"splits": {"test": {"num_examples": False}}}},
        {"dataset_info": {"splits": {"test": {"num_examples": -1}}}},
        {"dataset_info": {"splits": {"test": {"num_examples": "5"}}}},
        {"dataset_info": {"splits": {"test": {"num_examples": 1.5}}}},
        {"dataset_info": {"splits": {"test": {}}}},
    ],
)
def test_download_rows_paginated_rejects_malformed_dataset_info(
    monkeypatch: pytest.MonkeyPatch, bad_info: Any
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils, "get_dataset_info", lambda ds, cfg: bad_info)
    with pytest.raises(ValueError, match="Malformed dataset info"):
        hf_utils.download_rows_paginated("ds", "cfg", "test", page_size=10)


@pytest.mark.parametrize(
    ("bad_page", "expected_msg"),
    [
        (["not-a-dict"], "expected JSON object"),
        ({}, "expected 'rows' list"),
        ({"rows": None}, "expected 'rows' list"),
        ({"rows": "bad"}, "expected 'rows' list"),
        ({"rows": ["bad"]}, "Malformed HF row entry 0"),
        ({"rows": [{}]}, "Malformed HF row entry 0"),
        ({"rows": [{"row": ["not-a-dict"]}]}, "Malformed HF row entry 0"),
    ],
)
def test_download_rows_paginated_rejects_malformed_rows_payload(
    monkeypatch: pytest.MonkeyPatch, bad_page: Any, expected_msg: str
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
    )
    monkeypatch.setattr(hf_utils, "_fetch_with_retry", lambda url, **kw: bad_page)
    with pytest.raises(ValueError, match=expected_msg):
        hf_utils.download_rows_paginated("ds", "cfg", "test", page_size=2)


def test_download_rows_paginated_handles_zero_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 0}}}},
    )
    monkeypatch.setattr(
        hf_utils, "_fetch_with_retry", lambda *a, **k: pytest.fail("unexpected page fetch")
    )
    assert hf_utils.download_rows_paginated("ds", "cfg", "test", page_size=10) == []


def test_save_jsonl_items_is_atomic_on_replace_and_serialize_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.plugins import hf_utils

    cache = tmp_path / "cache.jsonl"
    hf_utils.save_jsonl_items(cache, [{"a": "héllo"}], lambda x: x)
    original = cache.read_text(encoding="utf-8")
    assert original == '{"a": "héllo"}\n'

    def fail_replace(src: str | Path, dst: str | Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(hf_utils.os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        hf_utils.save_jsonl_items(cache, [{"a": "corrupted"}], lambda x: x)
    assert cache.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [cache]

    def fail_second(item: dict[str, str]) -> dict[str, str]:
        if item["a"] == "bad":
            raise RuntimeError("serialize boom")
        return item

    with pytest.raises(RuntimeError, match="serialize boom"):
        hf_utils.save_jsonl_items(cache, [{"a": "ok"}, {"a": "bad"}], fail_second)
    assert cache.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    ("content", "line_no", "snippet"),
    [
        ('{"ok": 1}\n\n{bad json\n', 3, "Corrupt JSONL cache file"),
        ('{"ok": 1}\n[1, 2, 3]\n', 2, "expected JSON object, got list"),
        ('{"ok": 1}\n"str"\n', 2, "expected JSON object, got str"),
    ],
)
def test_load_jsonl_items_reports_path_line_and_recovery_hint(
    tmp_path: Path, content: str, line_no: int, snippet: str
) -> None:
    from tool_eval_bench.plugins import hf_utils

    cache = tmp_path / "broken.jsonl"
    cache.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        hf_utils.load_jsonl_items(cache, lambda row: row)
    msg = str(exc_info.value)
    assert str(cache) in msg
    assert f"line {line_no}" in msg
    assert snippet in msg
    assert "force_download=True" in msg
    assert "Delete the cache file" in msg


@pytest.mark.parametrize("kind", ["gsm8k", "mmlu", "ifeval"])
def test_dataset_loaders_place_partial_next_to_resolved_cache_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    from tool_eval_bench.plugins.gsm8k import dataset as gsm8k_ds
    from tool_eval_bench.plugins.ifeval import dataset as ifeval_ds
    from tool_eval_bench.plugins.mmlu import dataset as mmlu_ds

    stale_dir = tmp_path / "wrong_dir"
    resolved_dir = tmp_path / "resolved_dir"
    seen_partials: list[Path] = []

    def fake_download_hf(spec: Any, *, partial_path: Path, **kwargs: Any) -> tuple[list[Any], str]:
        seen_partials.append(partial_path)
        return [], "rest_api"

    if kind == "gsm8k":
        cache = resolved_dir / "test.jsonl"
        monkeypatch.setattr(gsm8k_ds, "download_hf_dataset", fake_download_hf)
        monkeypatch.setattr(gsm8k_ds, "_CACHE_DIR", stale_dir)
        monkeypatch.setattr(gsm8k_ds, "_find_cache_file", lambda: cache)
        gsm8k_ds.load_dataset(force_download=True)
    elif kind == "mmlu":
        cache = resolved_dir / "test.jsonl"
        monkeypatch.setattr(mmlu_ds, "download_hf_dataset", fake_download_hf)
        monkeypatch.setattr(mmlu_ds, "_CACHE_DIR", stale_dir)
        monkeypatch.setattr(mmlu_ds, "_find_cache_file", lambda split="test": cache)
        mmlu_ds.load_dataset("test", force_download=True)
    else:
        cache = resolved_dir / "prompts.jsonl"
        monkeypatch.setattr(ifeval_ds, "download_hf_dataset", fake_download_hf)
        monkeypatch.setattr(ifeval_ds, "_CACHE_DIR", stale_dir)
        monkeypatch.setattr(ifeval_ds, "_find_cache_file", lambda: cache)
        ifeval_ds.load_dataset(force_download=True)

    assert seen_partials == [cache.with_name(f"{cache.stem}.partial.jsonl")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("plugin_kind", "secondary_split"),
    [("mmlu", "dev"), ("mmlu_pro", "validation")],
)
async def test_mcq_plugins_load_test_and_exemplar_splits_concurrently(
    monkeypatch: pytest.MonkeyPatch, plugin_kind: str, secondary_split: str
) -> None:
    import threading
    from unittest.mock import AsyncMock

    if plugin_kind == "mmlu":
        from tool_eval_bench.plugins.mmlu import plugin as mod
        from tool_eval_bench.plugins.mmlu.dataset import MMLUItem

        sample = MMLUItem(0, "Q?", "anatomy", ["a", "b", "c", "d"], 0)
        plugin_inst: Any = mod.MMLUPlugin()
        extra_kw: dict[str, Any] = {}
    else:
        from tool_eval_bench.plugins.mmlu_pro import plugin as mod  # type: ignore[no-redef]
        from tool_eval_bench.plugins.mmlu_pro.dataset import MMLUProItem

        sample = MMLUProItem(0, "Q?", ["a", "b", "c", "d"], "A", 0, "math")
        plugin_inst = mod.MMLUProPlugin()
        extra_kw = {"dataset": "original"}

    barrier = threading.Barrier(2, timeout=5.0)
    seen_splits: list[str] = []
    lock = threading.Lock()

    def fake_load(split: str, **_kw: Any) -> list[Any]:
        with lock:
            seen_splits.append(split)
        if barrier is not None:
            barrier.wait()
        return [sample]

    monkeypatch.setattr(mod, "load_dataset", fake_load)
    monkeypatch.setattr(mod, "run_mcq_benchmark", AsyncMock(return_value="ok"))

    result = await plugin_inst.run(
        AsyncMock(),
        model="m",
        base_url="http://localhost:8000",
        n_shots=1,
        limit=1,
        **extra_kw,
    )
    assert result == "ok"
    assert set(seen_splits) == {"test", secondary_split}

    # With n_shots=0, only the test split is loaded.
    seen_splits.clear()
    barrier = None  # type: ignore[assignment]
    monkeypatch.setattr(
        mod,
        "load_dataset",
        lambda split, **_kw: (seen_splits.append(split), [sample])[1],
    )
    assert (
        await plugin_inst.run(
            AsyncMock(),
            model="m",
            base_url="http://localhost:8000",
            n_shots=0,
            limit=1,
            **extra_kw,
        )
        == "ok"
    )
    assert seen_splits == ["test"]
