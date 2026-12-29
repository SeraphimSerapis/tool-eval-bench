"""GSM8K dataset loader: download, cache, and parse from HuggingFace API."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tool_eval_bench.plugins.hf_utils import (
    HFDatasetSpec,
    OnDownloadProgress,
    download_hf_dataset,
    load_hf_dataset,
    load_jsonl_items,
    partial_cache_path,
    read_cache_revision,
    save_jsonl_items,
)

logger = logging.getLogger(__name__)

_DATASET = "openai/gsm8k"
_CONFIG = "main"
_SPLIT = "test"
_PAGE_SIZE = 100
_REVISION = "740312add88f781978c0658806c59bc2815b9866"

_CACHE_DIR = Path("data") / "gsm8k"
_CACHE_FILE = _CACHE_DIR / "test.jsonl"


@dataclass(slots=True)
class GSM8KItem:
    """A single GSM8K test question with ground-truth answer."""

    index: int
    question: str
    raw_answer: str
    ground_truth: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "question": self.question,
            "ground_truth": self.ground_truth,
        }


def _extract_ground_truth(raw_answer: str) -> float:
    """Extract the numeric answer from the ``#### N`` pattern."""
    match = re.search(r"####\s*([^\n]+)", raw_answer)
    if not match:
        raise ValueError(f"No #### pattern found in answer: {raw_answer[:100]!r}")
    num_str = match.group(1).strip().replace(",", "")
    return float(num_str)


def _find_cache_file() -> Path:
    """Resolve cache file path, searching from cwd upward for the project root."""
    cwd_path = Path.cwd() / _CACHE_FILE
    if cwd_path.exists():
        return cwd_path
    pkg_path = Path(__file__).resolve().parents[3] / _CACHE_FILE
    if pkg_path.exists():
        return pkg_path
    return cwd_path


def cache_paths() -> tuple[Path, Path]:
    """Return ``(cache_path, partial_path)`` for the GSM8K test split."""
    cache_path = _find_cache_file()
    return cache_path, partial_cache_path(cache_path)


def _rows_to_items(rows: list[dict[str, Any]]) -> list[GSM8KItem]:
    """Convert raw row dicts to GSM8KItem objects."""
    items: list[GSM8KItem] = []
    for i, row in enumerate(rows):
        try:
            gt = _extract_ground_truth(row["answer"])
            items.append(
                GSM8KItem(
                    index=i,
                    question=row["question"],
                    raw_answer=row["answer"],
                    ground_truth=gt,
                )
            )
        except (ValueError, KeyError) as exc:
            logger.warning("Skipping row %d: %s", i, exc)
    return items


def _item_to_row(item: GSM8KItem) -> dict[str, Any]:
    return {
        "index": item.index,
        "question": item.question,
        "raw_answer": item.raw_answer,
        "ground_truth": item.ground_truth,
    }


def _row_to_item(d: dict[str, Any]) -> GSM8KItem:
    return GSM8KItem(
        index=d["index"],
        question=d["question"],
        raw_answer=d["raw_answer"],
        ground_truth=d["ground_truth"],
    )


_SPEC = HFDatasetSpec(
    label="GSM8K",
    dataset=_DATASET,
    config=_CONFIG,
    revision=_REVISION,
    default_split=_SPLIT,
    item_to_row=_item_to_row,
    row_to_item=_row_to_item,
    rows_to_items=_rows_to_items,
    page_size=_PAGE_SIZE,
)


def _load_from_cache(path: Path) -> list[GSM8KItem]:
    """Read items from a JSONL cache file."""
    return load_jsonl_items(path, _row_to_item)


def _save_to_cache(path: Path, items: list[GSM8KItem]) -> None:
    """Write items to a JSONL cache file."""
    save_jsonl_items(path, items, _item_to_row)


def _download_dataset(
    *,
    cache_path: Path | None = None,
    on_progress: OnDownloadProgress | None = None,
) -> tuple[list[GSM8KItem], str]:
    """Download from HuggingFace via ``datasets`` lib first, REST API fallback."""
    resolved_cache = cache_path if cache_path is not None else _find_cache_file()
    return download_hf_dataset(
        _SPEC,
        partial_path=partial_cache_path(resolved_cache),
        on_progress=on_progress,
        rows_converter=_rows_to_items,
    )


def load_dataset(
    *,
    force_download: bool = False,
    on_progress: OnDownloadProgress | None = None,
) -> list[GSM8KItem]:
    """Load GSM8K test split, downloading from HuggingFace if not cached."""
    cache_path, partial_path = cache_paths()
    return load_hf_dataset(
        _SPEC,
        cache_path=cache_path,
        partial_path=partial_path,
        force_download=force_download,
        on_progress=on_progress,
        download_fn=lambda on_progress=None: _download_dataset(
            cache_path=cache_path, on_progress=on_progress
        ),
        load_fn=_load_from_cache,
        save_fn=_save_to_cache,
    )


def dataset_revision() -> str:
    """Revision behind the cached test split, or ``"unknown"`` when it was not pinned."""
    return read_cache_revision(_find_cache_file())
