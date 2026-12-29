"""MMLU dataset loader: download, cache, and parse from HuggingFace API."""

from __future__ import annotations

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

_DATASET = "cais/mmlu"
_CONFIG = "all"
_PAGE_SIZE = 100
_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"

_CACHE_DIR = Path("data") / "mmlu"
_CACHE_TEST = _CACHE_DIR / "test.jsonl"
_CACHE_DEV = _CACHE_DIR / "dev.jsonl"

# 57 MMLU subjects -> 4 categories
SUBJECT_CATEGORIES: dict[str, str] = {
    "abstract_algebra": "STEM",
    "anatomy": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}

CATEGORIES = sorted(set(SUBJECT_CATEGORIES.values()))


@dataclass(slots=True)
class MMLUItem:
    """A single MMLU question."""

    index: int
    question: str
    subject: str
    choices: list[str]
    answer: int

    @property
    def answer_letter(self) -> str:
        return "ABCD"[self.answer]

    @property
    def category(self) -> str:
        return SUBJECT_CATEGORIES.get(self.subject, "Other")

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "question": self.question,
            "subject": self.subject,
            "choices": self.choices,
            "answer": self.answer,
            "answer_letter": self.answer_letter,
        }


def _find_cache_file(split: str = "test") -> Path:
    return _CACHE_TEST if split == "test" else _CACHE_DEV


def cache_paths(split: str = "test") -> tuple[Path, Path]:
    """Return ``(cache_path, partial_path)`` for the requested MMLU split."""
    cache_path = _find_cache_file(split)
    return cache_path, partial_cache_path(cache_path)


def _item_to_row(item: MMLUItem) -> dict[str, Any]:
    return {
        "index": item.index,
        "question": item.question,
        "subject": item.subject,
        "choices": item.choices,
        "answer": item.answer,
    }


def _row_to_item(row: dict[str, Any]) -> MMLUItem:
    return MMLUItem(
        index=row["index"],
        question=row["question"],
        subject=row["subject"],
        choices=row["choices"],
        answer=row["answer"],
    )


def _rows_to_items(rows: list[dict[str, Any]]) -> list[MMLUItem]:
    """Convert raw row dicts to MMLUItem objects."""
    return [
        MMLUItem(
            index=i,
            question=row["question"],
            subject=row["subject"],
            choices=list(row["choices"]),
            answer=int(row["answer"]),
        )
        for i, row in enumerate(rows)
    ]


_SPEC = HFDatasetSpec(
    label="MMLU",
    dataset=_DATASET,
    config=_CONFIG,
    revision=_REVISION,
    default_split="test",
    item_to_row=_item_to_row,
    row_to_item=_row_to_item,
    rows_to_items=_rows_to_items,
    page_size=_PAGE_SIZE,
)


def _save_to_cache(path: Path, items: list[MMLUItem]) -> None:
    save_jsonl_items(path, items, _item_to_row)


def _load_from_cache(path: Path) -> list[MMLUItem]:
    return load_jsonl_items(path, _row_to_item)


def _download_dataset(
    split: str = "test",
    on_progress: OnDownloadProgress | None = None,
    *,
    cache_path: Path | None = None,
) -> tuple[list[MMLUItem], str]:
    """Download from HuggingFace via ``datasets`` lib first, REST API fallback."""
    resolved_cache = cache_path if cache_path is not None else _find_cache_file(split)
    return download_hf_dataset(
        _SPEC,
        split=split,
        partial_path=partial_cache_path(resolved_cache),
        on_progress=on_progress,
        rows_converter=_rows_to_items,
    )


def load_dataset(
    split: str = "test",
    *,
    force_download: bool = False,
    on_progress: OnDownloadProgress | None = None,
) -> list[MMLUItem]:
    """Load MMLU items, downloading and caching if needed."""
    cache_path, partial_path = cache_paths(split)
    return load_hf_dataset(
        _SPEC,
        cache_path=cache_path,
        partial_path=partial_path,
        split=split,
        force_download=force_download,
        on_progress=on_progress,
        download_fn=lambda on_progress=None: _download_dataset(
            split=split, on_progress=on_progress, cache_path=cache_path
        ),
        load_fn=_load_from_cache,
        save_fn=_save_to_cache,
    )


def dataset_revision() -> str:
    """Revision behind the cached test split, or ``"unknown"`` when it was not pinned."""
    return read_cache_revision(_find_cache_file("test"))
