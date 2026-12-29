"""MMLU-Pro dataset loader: download, cache, and parse from HuggingFace."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

ANSWER_LETTERS = "ABCDEFGHIJ"

DATASET_ORIGINAL = "original"
DATASET_CLEAN = "clean"
DATASET_VARIANTS: tuple[str, ...] = (DATASET_ORIGINAL, DATASET_CLEAN)
DEFAULT_DATASET = DATASET_ORIGINAL

DATASET_REPOS: dict[str, str] = {
    DATASET_ORIGINAL: "TIGER-Lab/MMLU-Pro",
    DATASET_CLEAN: "adamallcock/mmlu-pro-clean",
}
DATASET_REVISIONS: dict[str, str] = {
    DATASET_ORIGINAL: "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    DATASET_CLEAN: "6c9dccf25634824c0f3fe2027442e6309ae10a5c",
}
CATEGORIES: tuple[str, ...] = (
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
)
_CATEGORY_SET = frozenset(CATEGORIES)
_PAGE_SIZE = 100
_CACHE_DIR = Path("data") / "mmlu_pro"


def validate_dataset(dataset: str) -> str:
    """Normalize and validate an MMLU-Pro dataset variant name."""
    normalized = dataset.strip().lower()
    if normalized not in DATASET_VARIANTS:
        valid = ", ".join(DATASET_VARIANTS)
        raise ValueError(f"Unknown MMLU-Pro dataset variant {dataset!r}. Valid variants: {valid}.")
    return normalized


def dataset_repo(dataset: str = DEFAULT_DATASET) -> str:
    """Return the HuggingFace repository ID for *dataset*."""
    return DATASET_REPOS[validate_dataset(dataset)]


@dataclass(slots=True)
class MMLUProItem:
    """A single MMLU-Pro multiple-choice question."""

    question_id: int
    question: str
    category: str
    options: list[str]
    answer_index: int
    cot_content: str = ""
    src: str = ""

    @property
    def answer_letter(self) -> str:
        return ANSWER_LETTERS[self.answer_index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "category": self.category,
            "options": self.options,
            "answer_index": self.answer_index,
            "answer_letter": self.answer_letter,
            "cot_content": self.cot_content,
            "src": self.src,
        }


def _clean_options(raw_options: Sequence[str], answer_index: int) -> list[str]:
    """Convert raw options to strings, trim trailing ``"N/A"`` padding, and validate bounds."""
    if isinstance(answer_index, bool):
        raise ValueError(f"Invalid answer_index {answer_index!r}")
    options = [str(opt) for opt in raw_options]
    while options and options[-1] == "N/A" and len(options) - 1 > answer_index:
        options.pop()
    if not (0 <= answer_index < len(options) <= len(ANSWER_LETTERS)):
        raise ValueError(
            f"Invalid MMLU-Pro options/answer_index: answer_index={answer_index}, "
            f"len(options)={len(options)}"
        )
    return options


def _find_cache_file(split: str = "test", dataset: str = DEFAULT_DATASET) -> Path:
    return (
        _CACHE_DIR
        / validate_dataset(dataset)
        / ("test.jsonl" if split == "test" else "validation.jsonl")
    )


def _partial_cache_file(split: str = "test", dataset: str = DEFAULT_DATASET) -> Path:
    return partial_cache_path(_find_cache_file(split, dataset))


def cache_paths(split: str = "test", dataset: str = DEFAULT_DATASET) -> tuple[Path, Path]:
    """Return ``(cache_path, partial_path)`` for the requested MMLU-Pro split and variant."""
    cache_path = _find_cache_file(split, dataset)
    return cache_path, partial_cache_path(cache_path)


def _item_to_row(item: MMLUProItem) -> dict[str, Any]:
    return {
        "question_id": item.question_id,
        "question": item.question,
        "category": item.category,
        "options": item.options,
        "answer_index": item.answer_index,
        "cot_content": item.cot_content,
        "src": item.src,
    }


def _parse_answer_index(row: Mapping[str, Any]) -> int:
    raw_idx = row.get("answer_index")
    if raw_idx is not None and raw_idx != "" and not isinstance(raw_idx, bool):
        return int(raw_idx)
    raw_ans = row.get("answer")
    if isinstance(raw_ans, int) and not isinstance(raw_ans, bool):
        return raw_ans
    if isinstance(raw_ans, str):
        text = raw_ans.strip().upper()
        if len(text) == 1 and text in ANSWER_LETTERS:
            return ANSWER_LETTERS.index(text)
        if text.isdigit():
            return int(text)
    raise ValueError(f"MMLU-Pro row missing valid answer_index or answer: {row!r}")


def _parse_row(row: Mapping[str, Any], *, default_question_id: int | None = None) -> MMLUProItem:
    raw_qid = row.get("question_id")
    if raw_qid is not None and not isinstance(raw_qid, bool):
        question_id = int(raw_qid)
    elif default_question_id is not None:
        question_id = default_question_id
    else:
        raise KeyError("question_id")

    answer_index = _parse_answer_index(row)
    options = _clean_options(row["options"], answer_index)
    raw_cat = str(row["category"]).strip()
    lowered_cat = raw_cat.lower()
    category = lowered_cat if lowered_cat in _CATEGORY_SET else raw_cat
    return MMLUProItem(
        question_id=question_id,
        question=str(row["question"]),
        category=category,
        options=options,
        answer_index=answer_index,
        cot_content=str(row.get("cot_content") or ""),
        src=str(row.get("src") or ""),
    )


def _row_to_item(row: dict[str, Any]) -> MMLUProItem:
    return _parse_row(row)


def _rows_to_items(rows: list[dict[str, Any]]) -> list[MMLUProItem]:
    """Convert raw HuggingFace row dicts to validated ``MMLUProItem`` objects."""
    return [_parse_row(row, default_question_id=i) for i, row in enumerate(rows)]


def _spec_for(dataset: str = DEFAULT_DATASET) -> HFDatasetSpec[MMLUProItem]:
    variant = validate_dataset(dataset)
    return HFDatasetSpec(
        label=f"MMLU-Pro ({variant})",
        dataset=DATASET_REPOS[variant],
        config="default",
        revision=DATASET_REVISIONS[variant],
        default_split="test",
        item_to_row=_item_to_row,
        row_to_item=_row_to_item,
        rows_to_items=_rows_to_items,
        page_size=_PAGE_SIZE,
    )


def _save_to_cache(path: Path, items: list[MMLUProItem]) -> None:
    save_jsonl_items(path, items, _item_to_row)


def _load_from_cache(path: Path) -> list[MMLUProItem]:
    return load_jsonl_items(path, _row_to_item)


def _download_dataset(
    split: str = "test",
    dataset: str = DEFAULT_DATASET,
    on_progress: OnDownloadProgress | None = None,
) -> tuple[list[MMLUProItem], str]:
    """Download from HuggingFace via ``datasets`` lib first, REST API fallback."""
    variant = validate_dataset(dataset)
    return download_hf_dataset(
        _spec_for(variant),
        split=split,
        partial_path=_partial_cache_file(split, variant),
        on_progress=on_progress,
        rows_converter=_rows_to_items,
    )


def load_dataset(
    split: str = "test",
    *,
    dataset: str = DEFAULT_DATASET,
    force_download: bool = False,
    on_progress: OnDownloadProgress | None = None,
) -> list[MMLUProItem]:
    """Load MMLU-Pro items, downloading and caching if needed."""
    variant = validate_dataset(dataset)
    return load_hf_dataset(
        _spec_for(variant),
        cache_path=_find_cache_file(split, variant),
        partial_path=_partial_cache_file(split, variant),
        split=split,
        force_download=force_download,
        on_progress=on_progress,
        download_fn=lambda on_progress=None: _download_dataset(
            split=split, dataset=variant, on_progress=on_progress
        ),
        load_fn=_load_from_cache,
        save_fn=_save_to_cache,
    )


def dataset_revision(dataset: str = DEFAULT_DATASET) -> str:
    """Revision behind the cached test split, or ``"unknown"`` when it was not pinned."""
    variant = validate_dataset(dataset)
    return read_cache_revision(_find_cache_file("test", variant))
