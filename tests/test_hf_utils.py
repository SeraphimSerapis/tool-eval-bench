"""Tests for hf_utils — HuggingFace download utilities.

Covers:
- Partial cache file I/O (_count_lines, _append_rows_to_file, _read_rows_from_file)
- Resume logic in download_rows_paginated (via mocked network)
- load_via_datasets_lib import fallback
- load_via_datasets_lib with mock datasets library
- Progress callback firing
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# -- Partial cache helpers --


def test_count_lines_empty(tmp_path: Path) -> None:
    """Empty file returns 0."""
    from tool_eval_bench.plugins.hf_utils import _count_lines

    f = tmp_path / "empty.jsonl"
    f.write_text("", encoding="utf-8")
    assert _count_lines(f) == 0


def test_count_lines_with_data(tmp_path: Path) -> None:
    """Counts only non-empty lines."""
    from tool_eval_bench.plugins.hf_utils import _count_lines

    f = tmp_path / "data.jsonl"
    f.write_text('{"a":1}\n\n{"b":2}\n', encoding="utf-8")
    assert _count_lines(f) == 2


def test_append_and_read_rows(tmp_path: Path) -> None:
    """Append rows then read them back."""
    from tool_eval_bench.plugins.hf_utils import _append_rows_to_file, _read_rows_from_file

    f = tmp_path / "rows.jsonl"
    f.write_text("", encoding="utf-8")  # create empty

    _append_rows_to_file(f, [{"x": 1}, {"x": 2}])
    _append_rows_to_file(f, [{"x": 3}])

    rows = _read_rows_from_file(f)
    assert len(rows) == 3
    assert rows[0] == {"x": 1}
    assert rows[2] == {"x": 3}


def test_read_rows_skips_blank_lines(tmp_path: Path) -> None:
    """Blank lines in JSONL are silently skipped."""
    from tool_eval_bench.plugins.hf_utils import _read_rows_from_file

    f = tmp_path / "rows.jsonl"
    f.write_text('{"a":1}\n\n\n{"b":2}\n\n', encoding="utf-8")
    rows = _read_rows_from_file(f)
    assert len(rows) == 2


# -- load_via_datasets_lib --


def test_load_via_datasets_lib_import_error() -> None:
    """Returns None when datasets library is not installed."""
    from tool_eval_bench.plugins.hf_utils import load_via_datasets_lib

    # The library is not installed in test venv, so should return None
    result = load_via_datasets_lib("openai/gsm8k", "main", "test")
    assert result is None


def test_load_via_datasets_lib_with_mock() -> None:
    """When datasets is available, converts rows to dicts."""
    from tool_eval_bench.plugins.hf_utils import load_via_datasets_lib

    # Create a mock dataset
    mock_items = [
        {"question": "What is 2+2?", "answer": "#### 4"},
        {"question": "What is 3+3?", "answer": "#### 6"},
        {"question": "What is 1+1?", "answer": "#### 2"},
    ]

    mock_ds = MagicMock()
    mock_ds.__len__ = MagicMock(return_value=3)
    mock_ds.__iter__ = MagicMock(return_value=iter(mock_items))

    mock_load = MagicMock(return_value=mock_ds)

    with patch.dict("sys.modules", {"datasets": MagicMock(load_dataset=mock_load)}):
        progress_calls: list[tuple[int, int]] = []
        result = load_via_datasets_lib(
            "openai/gsm8k",
            "main",
            "test",
            on_progress=lambda d, t: progress_calls.append((d, t)),
        )

    assert result is not None
    assert len(result) == 3
    assert result[0]["question"] == "What is 2+2?"
    # Final progress should be (3, 3)
    assert progress_calls[-1] == (3, 3)


def test_load_via_datasets_lib_pins_the_revision() -> None:
    from tool_eval_bench.plugins.hf_utils import load_via_datasets_lib

    mock_ds = MagicMock()
    mock_ds.__len__ = MagicMock(return_value=0)
    mock_ds.__iter__ = MagicMock(return_value=iter([]))
    mock_load = MagicMock(return_value=mock_ds)

    with patch.dict("sys.modules", {"datasets": MagicMock(load_dataset=mock_load)}):
        load_via_datasets_lib("cais/mmlu", "all", "test", revision="abc123")

    assert mock_load.call_args.kwargs["revision"] == "abc123"


def test_load_via_datasets_lib_exception_returns_none() -> None:
    """If datasets.load_dataset raises, returns None (fallback to REST)."""
    from tool_eval_bench.plugins.hf_utils import load_via_datasets_lib

    mock_load = MagicMock(side_effect=RuntimeError("Connection failed"))

    with patch.dict("sys.modules", {"datasets": MagicMock(load_dataset=mock_load)}):
        result = load_via_datasets_lib("cais/mmlu", "all", "test")

    assert result is None


# -- download_rows_paginated (mocked network) --


def _mock_fetch_factory(pages: list[list[dict]], total: int):
    """Create a _fetch_with_retry mock that returns paginated results."""
    call_count = 0

    def mock_fetch(url, *, max_retries=5, on_retry=None):
        nonlocal call_count
        if "info?" in url:
            return {"dataset_info": {"splits": {"test": {"num_examples": total}}}}
        # Paginated rows request
        page_idx = min(call_count, len(pages) - 1)
        rows = [{"row_idx": i, "row": r} for i, r in enumerate(pages[page_idx])]
        call_count += 1
        return {"rows": rows}

    return mock_fetch


def test_download_rows_paginated_basic() -> None:
    """Downloads all rows in a single page."""
    from tool_eval_bench.plugins.hf_utils import download_rows_paginated

    mock = _mock_fetch_factory(
        pages=[[{"q": "a"}, {"q": "b"}, {"q": "c"}]],
        total=3,
    )

    with (
        patch("tool_eval_bench.plugins.hf_utils._fetch_with_retry", mock),
        patch(
            "tool_eval_bench.plugins.hf_utils.get_dataset_info",
            return_value={"dataset_info": {"splits": {"test": {"num_examples": 3}}}},
        ),
    ):
        rows = download_rows_paginated("ds", "cfg", "test", page_size=10)

    assert len(rows) == 3
    assert rows[0] == {"q": "a"}


def test_download_rows_paginated_with_partial_resume(tmp_path: Path) -> None:
    """Resume from partial cache file."""
    from tool_eval_bench.plugins.hf_utils import download_rows_paginated

    partial = tmp_path / "test.partial.jsonl"
    # Write 2 already-downloaded rows
    partial.write_text(
        json.dumps({"q": "a"}) + "\n" + json.dumps({"q": "b"}) + "\n", encoding="utf-8"
    )

    # Mock should only be called for the remaining 1 row
    mock = _mock_fetch_factory(
        pages=[[{"q": "c"}]],
        total=3,
    )

    with (
        patch("tool_eval_bench.plugins.hf_utils._fetch_with_retry", mock),
        patch(
            "tool_eval_bench.plugins.hf_utils.get_dataset_info",
            return_value={"dataset_info": {"splits": {"test": {"num_examples": 3}}}},
        ),
    ):
        rows = download_rows_paginated(
            "ds",
            "cfg",
            "test",
            page_size=10,
            partial_path=partial,
        )

    # Should have all 3 rows (2 from cache + 1 new)
    assert len(rows) == 3


def test_download_rows_paginated_complete_partial(tmp_path: Path) -> None:
    """When partial cache is already complete, returns without network calls."""
    from tool_eval_bench.plugins.hf_utils import download_rows_paginated

    partial = tmp_path / "test.partial.jsonl"
    partial.write_text(
        json.dumps({"q": "a"})
        + "\n"
        + json.dumps({"q": "b"})
        + "\n"
        + json.dumps({"q": "c"})
        + "\n",
        encoding="utf-8",
    )

    # The mock_fetch should NOT be called — partial cache is already complete

    with patch(
        "tool_eval_bench.plugins.hf_utils.get_dataset_info",
        return_value={"dataset_info": {"splits": {"test": {"num_examples": 3}}}},
    ):
        rows = download_rows_paginated(
            "ds",
            "cfg",
            "test",
            page_size=10,
            partial_path=partial,
        )

    assert len(rows) == 3


def test_download_rows_paginated_progress_callback() -> None:
    """Progress callback is called with correct counts."""
    from tool_eval_bench.plugins.hf_utils import download_rows_paginated

    mock = _mock_fetch_factory(
        pages=[[{"q": "a"}, {"q": "b"}]],
        total=2,
    )

    calls: list[tuple[int, int]] = []

    with (
        patch("tool_eval_bench.plugins.hf_utils._fetch_with_retry", mock),
        patch(
            "tool_eval_bench.plugins.hf_utils.get_dataset_info",
            return_value={"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
        ),
    ):
        download_rows_paginated(
            "ds",
            "cfg",
            "test",
            page_size=10,
            on_progress=lambda d, t: calls.append((d, t)),
        )

    assert (2, 2) in calls


# -- Dataset loader integration (datasets lib path) --


def test_gsm8k_rows_to_items() -> None:
    """GSM8K _rows_to_items converts raw dicts correctly."""
    from tool_eval_bench.plugins.gsm8k.dataset import _rows_to_items

    rows = [
        {"question": "What is 2+2?", "answer": "The answer is #### 4"},
        {"question": "What is 3+3?", "answer": "The answer is #### 6"},
    ]
    items = _rows_to_items(rows)
    assert len(items) == 2
    assert items[0].question == "What is 2+2?"
    assert items[0].ground_truth == 4.0
    assert items[1].ground_truth == 6.0


def test_gsm8k_rows_to_items_skips_bad_rows() -> None:
    """Rows without #### pattern are skipped."""
    from tool_eval_bench.plugins.gsm8k.dataset import _rows_to_items

    rows = [
        {"question": "Good", "answer": "#### 42"},
        {"question": "Bad", "answer": "no answer marker here"},
    ]
    items = _rows_to_items(rows)
    assert len(items) == 1


def test_mmlu_rows_to_items() -> None:
    """MMLU _rows_to_items converts raw dicts correctly."""
    from tool_eval_bench.plugins.mmlu.dataset import _rows_to_items

    rows = [
        {"question": "Q1", "subject": "physics", "choices": ["A", "B", "C", "D"], "answer": 2},
    ]
    items = _rows_to_items(rows)
    assert len(items) == 1
    assert items[0].question == "Q1"
    assert items[0].subject == "physics"
    assert items[0].answer == 2


def test_ifeval_rows_to_items() -> None:
    """IFEval _rows_to_items converts raw dicts correctly."""
    from tool_eval_bench.plugins.ifeval.dataset import _rows_to_items

    rows = [
        {
            "key": 42,
            "prompt": "Write a story",
            "instruction_id_list": ["length:min_words"],
            "kwargs": [{"min_words": 100}],
        },
    ]
    items = _rows_to_items(rows)
    assert len(items) == 1
    assert items[0].key == 42
    assert items[0].prompt == "Write a story"


# -- cache provenance --


def test_manifest_round_trips_a_pinned_revision(tmp_path: Path) -> None:
    from tool_eval_bench.plugins.hf_utils import read_cache_revision, write_cache_manifest

    cache = tmp_path / "test.jsonl"
    write_cache_manifest(
        cache, dataset="cais/mmlu", config="all", split="test", method="datasets", revision="abc"
    )
    assert (tmp_path / "test.manifest.json").exists()
    assert read_cache_revision(cache) == "abc"


def test_rest_download_records_an_unknown_revision(tmp_path: Path) -> None:
    # The Datasets Server REST API cannot select a revision.
    from tool_eval_bench.plugins.hf_utils import read_cache_revision, write_cache_manifest

    cache = tmp_path / "test.jsonl"
    write_cache_manifest(
        cache, dataset="cais/mmlu", config="all", split="test", method="rest_api", revision="abc"
    )
    assert (
        json.loads((tmp_path / "test.manifest.json").read_text(encoding="utf-8"))["revision"]
        is None
    )
    assert read_cache_revision(cache) == "unknown"


@pytest.mark.parametrize("manifest", [None, "not json", "[]", '{"revision": ""}'])
def test_missing_or_bad_manifest_reads_as_unknown(tmp_path: Path, manifest: str | None) -> None:
    from tool_eval_bench.plugins.hf_utils import read_cache_revision

    cache = tmp_path / "test.jsonl"
    if manifest is not None:
        (tmp_path / "test.manifest.json").write_text(manifest, encoding="utf-8")
    assert read_cache_revision(cache) == "unknown"


def test_items_sha256_depends_on_content_and_order() -> None:
    from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem
    from tool_eval_bench.plugins.hf_utils import items_sha256

    a = GSM8KItem(0, "q0", "#### 1", 1.0)
    b = GSM8KItem(1, "q1", "#### 2", 2.0)
    changed = GSM8KItem(1, "q1", "#### 3", 3.0)
    assert items_sha256([a, b]) == items_sha256([a, b])
    assert items_sha256([a, b]) != items_sha256([b, a])
    assert items_sha256([a, b]) != items_sha256([a, changed])


# -- Retry exhaustion, dataset info, and empty-page pagination --


def test_fetch_with_retry_exhaustion_reraises(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error
    from email.message import Message

    from tool_eval_bench.plugins import hf_utils

    slept: list[float] = []
    monkeypatch.setattr(hf_utils.time, "sleep", slept.append)

    def always_timeout(url: str, timeout: int | None = None) -> object:
        raise TimeoutError("connection timed out")

    monkeypatch.setattr(hf_utils.urllib.request, "urlopen", always_timeout)
    with pytest.raises(TimeoutError, match="connection timed out"):
        hf_utils._fetch_with_retry("https://example.test/rows", max_retries=2)
    assert slept == [hf_utils._INITIAL_BACKOFF_S]

    slept.clear()

    def always_503(url: str, timeout: int | None = None) -> object:
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", Message(), None)

    monkeypatch.setattr(hf_utils.urllib.request, "urlopen", always_503)
    with pytest.raises(urllib.error.HTTPError) as caught:
        hf_utils._fetch_with_retry("https://example.test/rows", max_retries=2)
    assert caught.value.code == 503
    assert slept == [hf_utils._INITIAL_BACKOFF_S]

    with pytest.raises(RuntimeError, match="after 0 attempts"):
        hf_utils._fetch_with_retry("https://example.test/rows", max_retries=0)


def test_get_dataset_info_fetches_info_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.plugins import hf_utils

    seen_urls: list[str] = []

    def fake_fetch(url: str, **kwargs: object) -> dict[str, object]:
        seen_urls.append(url)
        return {"dataset_info": {"splits": {"test": {"num_examples": 1319}}}}

    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)
    info = hf_utils.get_dataset_info("openai/gsm8k", "main")
    assert seen_urls == [
        "https://datasets-server.huggingface.co/info?dataset=openai/gsm8k&config=main"
    ]
    assert info["dataset_info"]["splits"]["test"]["num_examples"] == 1319


def test_download_rows_paginated_raises_on_empty_page_before_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    pages = [
        {"rows": [{"row_idx": 0, "row": {"q": "a"}}, {"row_idx": 1, "row": {"q": "b"}}]},
        {"rows": []},
    ]
    calls = 0

    def fake_fetch(url: str, *, on_retry: object = None) -> dict[str, object]:
        nonlocal calls
        page = pages[calls]
        calls += 1
        return page

    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 5}}}},
    )
    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)

    with pytest.raises(RuntimeError, match="empty page"):
        hf_utils.download_rows_paginated("ds", "cfg", "test", page_size=2)
    assert calls == 2


def test_partial_resume_truncates_incomplete_trailing_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    partial = tmp_path / "test.partial.jsonl"
    partial.write_text('{"q": "row0"}\n{"q": "trun', encoding="utf-8")

    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
    )
    seen_urls: list[str] = []

    def fake_fetch(url: str, *, on_retry: object = None) -> dict[str, object]:
        seen_urls.append(url)
        return {"rows": [{"row_idx": 1, "row": {"q": "row1"}}]}

    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)
    rows = hf_utils.download_rows_paginated("ds", "cfg", "test", page_size=1, partial_path=partial)
    assert rows == [{"q": "row0"}, {"q": "row1"}]
    assert len(seen_urls) == 1 and "offset=1&length=1" in seen_urls[0]


def test_fetch_with_retry_retries_incomplete_read_and_json_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.client

    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    attempts = 0

    class _FakeResp:
        def __init__(self, body: bytes, *, raise_incomplete: bool = False) -> None:
            self._body = body
            self._raise_incomplete = raise_incomplete

        def read(self) -> bytes:
            if self._raise_incomplete:
                raise http.client.IncompleteRead(b"{partial", expected=10)
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(url: str, timeout: int | None = None) -> _FakeResp:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _FakeResp(b"", raise_incomplete=True)
        if attempts == 2:
            return _FakeResp(b'{"broken": ')
        return _FakeResp(b'{"rows": [{"row": {"q": "ok"}}]}')

    monkeypatch.setattr(hf_utils.urllib.request, "urlopen", fake_urlopen)
    data = hf_utils._fetch_with_retry("https://example.test/rows", max_retries=4)
    assert data == {"rows": [{"row": {"q": "ok"}}]}
    assert attempts == 3


def test_download_rows_paginated_serializes_concurrent_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    partial = tmp_path / "shared.partial.jsonl"
    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
    )

    def fake_fetch(url: str, *, on_retry: object = None) -> dict[str, object]:
        if "offset=0" in url:
            return {"rows": [{"row_idx": 0, "row": {"q": "r0"}}]}
        return {"rows": [{"row_idx": 1, "row": {"q": "r1"}}]}

    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            hf_utils.download_rows_paginated, "ds", "cfg", "test", page_size=1, partial_path=partial
        )
        f2 = pool.submit(
            hf_utils.download_rows_paginated, "ds", "cfg", "test", page_size=1, partial_path=partial
        )
        r1 = f1.result()
        r2 = f2.result()
    assert r1 == [{"q": "r0"}, {"q": "r1"}]
    assert r2 == [{"q": "r0"}, {"q": "r1"}]


def test_load_hf_dataset_direct_spec_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import dataclass

    from tool_eval_bench.plugins import hf_utils

    @dataclass
    class _Row:
        val: int

    spec = hf_utils.HFDatasetSpec(
        label="Sample",
        dataset="org/sample",
        config="default",
        revision="rev1",
        default_split="test",
        item_to_row=lambda it: {"val": it.val},
        row_to_item=lambda row: _Row(val=row["val"]),
        rows_to_items=lambda rows: [_Row(val=int(r["val"])) for r in rows],
    )
    cache_path = tmp_path / "sample.jsonl"
    partial_path = tmp_path / "sample.partial.jsonl"
    partial_path.write_text("partial", encoding="utf-8")

    monkeypatch.setattr(hf_utils, "load_via_datasets_lib", lambda *a, **k: [{"val": "7"}])
    loaded = hf_utils.load_hf_dataset(
        spec, cache_path=cache_path, partial_path=partial_path, force_download=True
    )
    assert loaded == [_Row(val=7)]
    assert not partial_path.exists()
    assert hf_utils.read_cache_revision(cache_path) == "rev1"
    assert hf_utils.load_hf_dataset(spec, cache_path=cache_path, partial_path=partial_path) == [
        _Row(val=7)
    ]


# ---------------------------------------------------------------------------
# Retry ladder and Retry-After handling (folded from test_hf_retry.py)
# ---------------------------------------------------------------------------

_RETRY_URL = "https://datasets-server.huggingface.co/rows?dataset=test"


class _RetryBody:
    """Stands in for the file-like object `urlopen` returns."""

    def __init__(self, payload: dict[str, object]) -> None:
        import json

        self._raw = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _RetryBody:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _retry_http_error(code: int, *, retry_after: str | None = None):
    import urllib.error
    from email.message import Message

    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(_RETRY_URL, code, "boom", headers, None)


@pytest.fixture
def retry_urlopen(monkeypatch: pytest.MonkeyPatch):
    """Script `urlopen` outcomes in order and record every sleep."""
    from tool_eval_bench.plugins import hf_utils

    slept: list[float] = []
    monkeypatch.setattr(hf_utils.time, "sleep", slept.append)

    def script(outcomes: list[object]) -> list[float]:
        remaining = list(outcomes)

        def fake(url: str, timeout: int | None = None) -> object:
            outcome = remaining.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            assert isinstance(outcome, dict)
            return _RetryBody(outcome)

        monkeypatch.setattr(hf_utils.urllib.request, "urlopen", fake)
        return slept

    return script


def test_a_first_try_success_does_not_sleep(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([{"rows": []}])
    assert hf_utils._fetch_with_retry(_RETRY_URL) == {"rows": []}
    assert slept == []


def test_a_429_is_retried_and_then_succeeds(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([_retry_http_error(429), {"ok": True}])
    assert hf_utils._fetch_with_retry(_RETRY_URL) == {"ok": True}
    assert slept == [2.0]


def test_retry_after_overrides_the_backoff(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([_retry_http_error(429, retry_after="7"), {"ok": True}])
    hf_utils._fetch_with_retry(_RETRY_URL)
    assert slept == [7.0]


def test_backoff_doubles_and_is_capped(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([_retry_http_error(429)] * 4 + [{"ok": True}])
    hf_utils._fetch_with_retry(_RETRY_URL, max_retries=8)
    assert slept == [2.0, 4.0, 8.0, 16.0]
    assert max(slept) <= hf_utils._MAX_BACKOFF_S


def test_a_server_error_is_retried(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([_retry_http_error(503), {"ok": True}])
    assert hf_utils._fetch_with_retry(_RETRY_URL) == {"ok": True}
    assert slept == [2.0]


def test_a_client_error_is_not_retried(retry_urlopen) -> None:
    import urllib.error

    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([_retry_http_error(404)])
    with pytest.raises(urllib.error.HTTPError):
        hf_utils._fetch_with_retry(_RETRY_URL)
    assert slept == []


def test_a_network_error_is_retried(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    slept = retry_urlopen([TimeoutError("timed out"), {"ok": True}])
    assert hf_utils._fetch_with_retry(_RETRY_URL) == {"ok": True}
    assert slept == [2.0]


def test_exhausting_the_retries_raises_the_last_error(retry_urlopen) -> None:
    import urllib.error

    from tool_eval_bench.plugins import hf_utils

    retry_urlopen([_retry_http_error(429)] * 3)
    with pytest.raises(urllib.error.HTTPError) as caught:
        hf_utils._fetch_with_retry(_RETRY_URL, max_retries=3)
    assert caught.value.code == 429


def test_the_caller_is_told_about_every_retry(retry_urlopen) -> None:
    from tool_eval_bench.plugins import hf_utils

    retry_urlopen(
        [
            _retry_http_error(429, retry_after="3"),
            _retry_http_error(500),
            OSError("reset"),
            {"ok": True},
        ]
    )
    seen: list[tuple[int, int, float]] = []
    hf_utils._fetch_with_retry(_RETRY_URL, max_retries=6, on_retry=lambda *args: seen.append(args))
    assert [attempt for attempt, _, _ in seen] == [1, 2, 3]
    assert [wait for _, _, wait in seen] == [3.0, 4.0, 8.0]
    assert {total for _, total, _ in seen} == {6}


def test_retry_after_handles_floats_clamping_http_dates_and_bad_headers(retry_urlopen) -> None:
    import email.utils
    from datetime import datetime, timedelta, timezone

    from tool_eval_bench.plugins import hf_utils

    future = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=10), usegmt=True
    )
    slept = retry_urlopen(
        [
            _retry_http_error(429, retry_after="4.5"),
            _retry_http_error(429, retry_after="9999"),
            _retry_http_error(429, retry_after="not-a-date"),
            _retry_http_error(429, retry_after=future),
            {"ok": True},
        ]
    )
    assert hf_utils._fetch_with_retry(_RETRY_URL, max_retries=8) == {"ok": True}
    assert slept[0] == pytest.approx(4.5)
    assert slept[1] == hf_utils._MAX_BACKOFF_S
    assert slept[2] == 8.0
    assert 5.0 <= slept[3] <= 15.0


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Mon, 19 Oct 12345678901234567890 12:00:00 GMT", 7.5),  # OverflowError
        ("-5", 7.5),
        ("Sun, 01 Jan 2000 00:00:00 GMT", 0.0),
        ("Sun, 01 Jan 2000 00:00:00", 0.0),  # naive past HTTP-date
        ("NaN", 7.5),
        ("inf", 7.5),
        ("-inf", 7.5),
        ("   ", 7.5),
        (None, 7.5),
    ],
    ids=[
        "overflow-year",
        "negative",
        "past-gmt",
        "naive-past",
        "nan",
        "inf",
        "neg-inf",
        "whitespace",
        "none",
    ],
)
def test_parse_retry_after_edge_cases(header: str | None, expected: float) -> None:
    from tool_eval_bench.plugins import hf_utils

    assert hf_utils._parse_retry_after(header, 7.5) == expected


def test_parse_retry_after_accepts_future_naive_http_date() -> None:
    from datetime import datetime, timedelta, timezone

    from tool_eval_bench.plugins import hf_utils

    future_naive = (datetime.now(timezone.utc) + timedelta(seconds=12)).strftime(
        "%a, %d %b %Y %H:%M:%S"
    )
    wait = hf_utils._parse_retry_after(future_naive, 7.5)
    assert 5.0 <= wait <= 15.0


# -- Datasets load status, partial sidecar provenance, and atomic cache commit --


def test_load_via_datasets_lib_outcome_distinguishes_unavailable_and_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from tool_eval_bench.plugins.hf_utils import DatasetsLoadStatus, load_via_datasets_lib_outcome

    with caplog.at_level(logging.WARNING, logger="tool_eval_bench.plugins.hf_utils"):
        unavailable = load_via_datasets_lib_outcome("openai/gsm8k", "main", "test")
    assert unavailable.status is DatasetsLoadStatus.UNAVAILABLE
    assert unavailable.rows is None and unavailable.error is None
    assert caplog.records == []

    mock_load = MagicMock(side_effect=RuntimeError("boom"))
    with (
        caplog.at_level(logging.WARNING, logger="tool_eval_bench.plugins.hf_utils"),
        patch.dict("sys.modules", {"datasets": MagicMock(load_dataset=mock_load)}),
    ):
        failed = load_via_datasets_lib_outcome("openai/gsm8k", "main", "test")
    assert failed.status is DatasetsLoadStatus.FAILED
    assert failed.rows is None and failed.error == "boom"
    assert any("boom" in rec.message for rec in caplog.records)

    mock_ds = MagicMock()
    mock_ds.__len__ = MagicMock(return_value=1)
    mock_ds.__iter__ = MagicMock(return_value=iter([{"q": "ok"}]))
    with patch.dict(
        "sys.modules", {"datasets": MagicMock(load_dataset=MagicMock(return_value=mock_ds))}
    ):
        loaded = load_via_datasets_lib_outcome("openai/gsm8k", "main", "test")
    assert loaded.status is DatasetsLoadStatus.LOADED and loaded.rows == [{"q": "ok"}]


@pytest.mark.parametrize(
    "stale_meta",
    [
        json.dumps({"dataset": "other/ds", "config": "cfg", "split": "test", "revision": "rev1"}),
        json.dumps({"dataset": "ds", "config": "cfg", "split": "test", "revision": "old"}),
        "{corrupt",
    ],
    ids=["wrong-dataset", "wrong-revision", "corrupt-sidecar"],
)
def test_partial_sidecar_mismatch_discards_stale_partial_and_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale_meta: str
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    partial = tmp_path / "test.partial.jsonl"
    meta_path = hf_utils._partial_meta_path(partial)
    partial.write_text('{"q": "stale"}\n', encoding="utf-8")
    meta_path.write_text(stale_meta, encoding="utf-8")

    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
    )
    seen_urls: list[str] = []

    def fake_fetch(url: str, *, on_retry: object = None) -> dict[str, object]:
        seen_urls.append(url)
        return {"rows": [{"row_idx": 0, "row": {"q": "f0"}}, {"row_idx": 1, "row": {"q": "f1"}}]}

    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)
    rows = hf_utils.download_rows_paginated(
        "ds", "cfg", "test", revision="rev1", page_size=2, partial_path=partial
    )
    assert rows == [{"q": "f0"}, {"q": "f1"}]
    assert len(seen_urls) == 1 and "offset=0&length=2" in seen_urls[0]
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {
        "dataset": "ds",
        "config": "cfg",
        "split": "test",
        "revision": "rev1",
    }


def test_legacy_partial_without_sidecar_resumes_and_writes_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.plugins import hf_utils

    monkeypatch.setattr(hf_utils.time, "sleep", lambda _s: None)
    partial = tmp_path / "legacy.partial.jsonl"
    meta_path = hf_utils._partial_meta_path(partial)
    partial.write_text('{"q": "r0"}\n', encoding="utf-8")
    assert not meta_path.exists()

    monkeypatch.setattr(
        hf_utils,
        "get_dataset_info",
        lambda ds, cfg: {"dataset_info": {"splits": {"test": {"num_examples": 2}}}},
    )
    seen_urls: list[str] = []

    def fake_fetch(url: str, *, on_retry: object = None) -> dict[str, object]:
        seen_urls.append(url)
        return {"rows": [{"row_idx": 1, "row": {"q": "r1"}}]}

    monkeypatch.setattr(hf_utils, "_fetch_with_retry", fake_fetch)
    rows = hf_utils.download_rows_paginated(
        "ds", "cfg", "test", revision="rev2", page_size=1, partial_path=partial
    )
    assert rows == [{"q": "r0"}, {"q": "r1"}]
    assert len(seen_urls) == 1 and "offset=1&length=1" in seen_urls[0]
    assert json.loads(meta_path.read_text(encoding="utf-8"))["revision"] == "rev2"


def test_load_hf_dataset_rolls_back_cache_on_manifest_error_and_validates_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import dataclass

    from tool_eval_bench.plugins import hf_utils

    @dataclass
    class _Row:
        val: int

    spec = hf_utils.HFDatasetSpec(
        label="Sample",
        dataset="org/sample",
        config="default",
        revision="rev1",
        default_split="test",
        item_to_row=lambda it: {"val": it.val},
        row_to_item=lambda row: _Row(val=row["val"]),
        rows_to_items=lambda rows: [_Row(val=int(r["val"])) for r in rows],
    )
    cache_path = tmp_path / "sample.jsonl"
    partial_path = tmp_path / "sample.partial.jsonl"
    partial_meta = hf_utils._partial_meta_path(partial_path)
    partial_path.write_text('{"val": 1}\n', encoding="utf-8")
    partial_meta.write_text("{}", encoding="utf-8")

    # Manifest write failure must roll back the newly written cache file.
    def boom_manifest(*_a: object, **_k: object) -> None:
        raise OSError("manifest write failed")

    monkeypatch.setattr(hf_utils, "write_cache_manifest", boom_manifest)
    with pytest.raises(OSError, match="manifest write failed"):
        hf_utils.load_hf_dataset(
            spec,
            cache_path=cache_path,
            partial_path=partial_path,
            download_fn=lambda on_progress=None: ([_Row(val=9)], "datasets"),
        )
    assert not cache_path.exists()
    assert partial_path.exists() and partial_meta.exists()

    # Successful commit cleans up both partial_path and its metadata sidecar.
    monkeypatch.undo()
    loaded = hf_utils.load_hf_dataset(
        spec,
        cache_path=cache_path,
        partial_path=partial_path,
        download_fn=lambda on_progress=None: ([_Row(val=9)], "datasets"),
    )
    assert loaded == [_Row(val=9)]
    assert not partial_path.exists() and not partial_meta.exists()
    assert hf_utils.read_cache_provenance(cache_path) == hf_utils.CacheProvenance(
        dataset="org/sample",
        config="default",
        split="test",
        method="datasets",
        revision="rev1",
    )

    # Mismatched manifest provenance is rejected on cache read.
    wrong_spec = hf_utils.HFDatasetSpec(**{**spec.__dict__, "dataset": "other/sample"})
    with pytest.raises(ValueError, match="Cache provenance mismatch"):
        hf_utils.load_hf_dataset(wrong_spec, cache_path=cache_path, partial_path=partial_path)

    # Legacy unmanifested cache files still load normally.
    hf_utils._manifest_path(cache_path).unlink()
    assert hf_utils.load_hf_dataset(
        wrong_spec, cache_path=cache_path, partial_path=partial_path
    ) == [_Row(val=9)]


# -- Pooled httpx transport & bounded concurrent pagination --


def test_fetch_with_httpx_handles_retries_utf8_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from tool_eval_bench.plugins import hf_utils

    slept: list[float] = []
    monkeypatch.setattr(hf_utils.time, "sleep", slept.append)

    outcomes: list[object] = [
        httpx.Response(429, headers={"Retry-After": "3"}, text="rate limited"),
        httpx.Response(503, text="unavailable"),
        httpx.ConnectTimeout("timeout"),
        httpx.Response(200, content=b"\xff\xfe"),
        httpx.Response(200, content=b"{bad-json"),
        httpx.Response(200, json={"ok": True}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, httpx.Response)
        return outcome

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        token = hf_utils._ACTIVE_HTTP_CLIENT.set(client)
        try:
            seen_retries: list[tuple[int, int, float]] = []
            data = hf_utils._fetch_with_retry(
                _RETRY_URL, max_retries=8, on_retry=lambda *a: seen_retries.append(a)
            )
            assert data == {"ok": True}
            assert slept == [3.0, 4.0, 8.0, 16.0, 32.0]
            assert [a for a, _, _ in seen_retries] == [1, 2, 3, 4, 5]

            outcomes.append(httpx.Response(404, text="not found"))
            with pytest.raises(httpx.HTTPStatusError):
                hf_utils._fetch_with_retry(_RETRY_URL, max_retries=3)

            outcomes.append(httpx.Response(429, text="still limited"))
            outcomes.append(httpx.Response(429, text="still limited"))
            with pytest.raises(httpx.HTTPStatusError):
                hf_utils._fetch_with_retry(_RETRY_URL, max_retries=2)

            outcomes.append(httpx.Response(503, text="down"))
            outcomes.append(httpx.Response(503, text="down"))
            with pytest.raises(httpx.HTTPStatusError) as exc_5xx:
                hf_utils._fetch_with_retry(_RETRY_URL, max_retries=2)
            assert exc_5xx.value.response.status_code == 503

            with pytest.raises(RuntimeError, match="after 0 attempts"):
                hf_utils._fetch_with_retry(_RETRY_URL, max_retries=0)

            outcomes.append(httpx.Response(200, json=[1, 2, 3]))
            with pytest.raises(ValueError, match="Expected JSON object"):
                hf_utils._fetch_with_retry(_RETRY_URL, max_retries=2)
        finally:
            hf_utils._ACTIVE_HTTP_CLIENT.reset(token)

    real_client = httpx.Client
    outcomes.append(httpx.Response(200, json={"standalone": True}))
    monkeypatch.setattr(
        hf_utils.httpx,
        "Client",
        lambda *a, **kw: real_client(*a, **{**kw, "transport": httpx.MockTransport(handler)}),
    )
    assert hf_utils._fetch_with_retry(_RETRY_URL, max_retries=2) == {"standalone": True}

    with pytest.raises(ValueError, match="max_workers"):
        hf_utils.download_rows_paginated("ds", "cfg", "test", max_workers=0)
    with pytest.raises(ValueError, match="max_workers"):
        hf_utils.download_rows_paginated("ds", "cfg", "test", max_workers=False)


def test_download_rows_paginated_uses_pooled_httpx_concurrent_batches_and_no_fresh_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from urllib.parse import parse_qs, urlsplit

    import httpx

    from tool_eval_bench.plugins import hf_utils

    sleep_calls: list[float] = []
    monkeypatch.setattr(hf_utils.time, "sleep", sleep_calls.append)

    barrier = threading.Barrier(2, timeout=5.0)
    first_page_release = threading.Event()
    requested_offsets: list[int] = []
    lock = threading.Lock()
    clients_created = 0
    orig_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            return httpx.Response(
                200, json={"dataset_info": {"splits": {"test": {"num_examples": 5}}}}
            )
        offset = int(parse_qs(urlsplit(str(request.url)).query)["offset"][0])
        with lock:
            requested_offsets.append(offset)
        # First concurrent batch (offsets 0 and 2): prove both run concurrently
        # and make offset 2 finish before offset 0 to verify ascending-order persistence.
        if offset in (0, 2):
            barrier.wait()
            if offset == 0:
                assert first_page_release.wait(timeout=5.0)
            else:
                first_page_release.set()
        end = min(offset + 2, 5)
        rows = [{"row_idx": i, "row": {"i": i}} for i in range(offset, end)]
        return httpx.Response(200, json={"rows": rows})

    def tracking_client(*args: object, **kwargs: object) -> httpx.Client:
        nonlocal clients_created
        clients_created += 1
        return orig_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(hf_utils.httpx, "Client", tracking_client)
    monkeypatch.setattr(
        hf_utils,
        "_read_rows_from_file",
        lambda _p: (_ for _ in ()).throw(AssertionError("fresh download must not re-read partial")),
    )

    partial = tmp_path / "concurrent.partial.jsonl"
    rows = hf_utils.download_rows_paginated(
        "ds", "cfg", "test", page_size=2, max_workers=2, partial_path=partial
    )
    assert rows == [{"i": i} for i in range(5)]
    assert clients_created == 1
    assert sleep_calls == []
    assert sorted(requested_offsets) == [0, 2, 4]
    persisted = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    assert persisted == [{"i": i} for i in range(5)]


def test_download_rows_paginated_concurrent_stops_without_writing_past_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from urllib.parse import parse_qs, urlsplit

    import httpx

    from tool_eval_bench.plugins import hf_utils

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            return httpx.Response(
                200, json={"dataset_info": {"splits": {"test": {"num_examples": 6}}}}
            )
        offset = int(parse_qs(urlsplit(str(request.url)).query)["offset"][0])
        if offset == 0:
            return httpx.Response(200, json={"rows": [{"row": {"i": 0}}, {"row": {"i": 1}}]})
        if offset == 2:
            return httpx.Response(200, json={"rows": []})
        return httpx.Response(200, json={"rows": [{"row": {"i": 4}}, {"row": {"i": 5}}]})

    orig_client = httpx.Client
    monkeypatch.setattr(
        hf_utils.httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, transport=httpx.MockTransport(handler), **kw),
    )

    partial = tmp_path / "gap.partial.jsonl"
    with pytest.raises(RuntimeError, match="empty page at offset 2/6"):
        hf_utils.download_rows_paginated(
            "ds", "cfg", "test", page_size=2, max_workers=3, partial_path=partial
        )
    persisted = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    assert persisted == [{"i": 0}, {"i": 1}]


def test_download_rows_paginated_concurrent_handles_short_page_without_skipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from urllib.parse import parse_qs, urlsplit

    import httpx

    from tool_eval_bench.plugins import hf_utils

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            return httpx.Response(
                200, json={"dataset_info": {"splits": {"test": {"num_examples": 4}}}}
            )
        offset = int(parse_qs(urlsplit(str(request.url)).query)["offset"][0])
        if offset == 0:
            # Short page (1 row instead of page_size=2) shifts subsequent offsets.
            return httpx.Response(200, json={"rows": [{"row": {"i": 0}}]})
        if offset == 1:
            return httpx.Response(200, json={"rows": [{"row": {"i": 1}}, {"row": {"i": 2}}]})
        if offset == 3:
            return httpx.Response(200, json={"rows": [{"row": {"i": 3}}]})
        # Speculative offset=2 from batch 1 must be discarded and not persisted.
        return httpx.Response(200, json={"rows": [{"row": {"i": 99}}, {"row": {"i": 100}}]})

    orig_client = httpx.Client
    monkeypatch.setattr(
        hf_utils.httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, transport=httpx.MockTransport(handler), **kw),
    )

    partial = tmp_path / "short.partial.jsonl"
    rows = hf_utils.download_rows_paginated(
        "ds", "cfg", "test", page_size=2, max_workers=2, partial_path=partial
    )
    assert rows == [{"i": 0}, {"i": 1}, {"i": 2}, {"i": 3}]
    persisted = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    assert persisted == [{"i": 0}, {"i": 1}, {"i": 2}, {"i": 3}]


def test_download_rows_paginated_concurrent_short_page_cancels_futures_and_stops_at_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import Future, ThreadPoolExecutor
    from urllib.parse import parse_qs, urlsplit

    import httpx

    from tool_eval_bench.plugins import hf_utils

    cancelled_urls: list[str] = []
    orig_executor = ThreadPoolExecutor

    class _TrackingExecutor(orig_executor):
        def submit(self, fn, /, *args, **kwargs):
            future: Future[object] = super().submit(fn, *args, **kwargs)
            url = next((arg for arg in args if isinstance(arg, str) and "offset=" in arg), "")
            orig_cancel = future.cancel

            def tracked_cancel() -> bool:
                cancelled_urls.append(url)
                return orig_cancel()

            future.cancel = tracked_cancel  # type: ignore[method-assign]
            return future

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            return httpx.Response(
                200, json={"dataset_info": {"splits": {"test": {"num_examples": 6}}}}
            )
        offset = int(parse_qs(urlsplit(str(request.url)).query)["offset"][0])
        if offset == 0:
            # Mid-batch short page shifts all subsequent offsets and must cancel remaining futures.
            return httpx.Response(200, json={"rows": [{"row": {"i": 0}}]})
        if offset == 1:
            return httpx.Response(200, json={"rows": [{"row": {"i": 1}}, {"row": {"i": 2}}]})
        if offset == 3:
            return httpx.Response(200, json={"rows": [{"row": {"i": 3}}, {"row": {"i": 4}}]})
        if offset == 5:
            # Final short page reaches total=6 and must terminate cleanly without cancellation.
            return httpx.Response(200, json={"rows": [{"row": {"i": 5}}]})
        return httpx.Response(200, json={"rows": [{"row": {"i": 99}}, {"row": {"i": 100}}]})

    orig_client = httpx.Client
    monkeypatch.setattr(hf_utils, "ThreadPoolExecutor", _TrackingExecutor)
    monkeypatch.setattr(
        hf_utils.httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, transport=httpx.MockTransport(handler), **kw),
    )

    progress: list[tuple[int, int]] = []
    partial = tmp_path / "short-cancel.partial.jsonl"
    rows = hf_utils.download_rows_paginated(
        "ds",
        "cfg",
        "test",
        page_size=2,
        max_workers=3,
        partial_path=partial,
        on_progress=lambda done, total: progress.append((done, total)),
    )

    assert rows == [{"i": i} for i in range(6)]
    assert progress == [(1, 6), (3, 6), (5, 6), (6, 6)]
    assert len(cancelled_urls) == 2
    assert any("offset=2&" in url for url in cancelled_urls)
    assert any("offset=4&" in url for url in cancelled_urls)
    persisted = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    assert persisted == [{"i": i} for i in range(6)]
