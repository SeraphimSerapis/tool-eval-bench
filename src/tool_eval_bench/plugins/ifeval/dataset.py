"""IFEval dataset loader: download, cache, and parse from HuggingFace API."""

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

_DATASET = "google/IFEval"
_CONFIG = "default"
_SPLIT = "train"
_PAGE_SIZE = 100
_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"

_CACHE_DIR = Path("data") / "ifeval"
_CACHE_FILE = _CACHE_DIR / "prompts.jsonl"


@dataclass(slots=True)
class IFEvalItem:
    """A single IFEval prompt with its constraints."""

    key: int
    prompt: str
    instruction_id_list: list[str]
    kwargs: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "prompt": self.prompt,
            "instruction_id_list": self.instruction_id_list,
        }


def _find_cache_file() -> Path:
    return _CACHE_FILE


def cache_paths() -> tuple[Path, Path]:
    """Return ``(cache_path, partial_path)`` for the IFEval prompts split."""
    cache_path = _find_cache_file()
    return cache_path, partial_cache_path(cache_path)


def _item_to_row(item: IFEvalItem) -> dict[str, Any]:
    return {
        "key": item.key,
        "prompt": item.prompt,
        "instruction_id_list": item.instruction_id_list,
        "kwargs": item.kwargs,
    }


def _row_to_item(row: dict[str, Any]) -> IFEvalItem:
    return IFEvalItem(
        key=row["key"],
        prompt=row["prompt"],
        instruction_id_list=row["instruction_id_list"],
        kwargs=row["kwargs"],
    )


def _rows_to_items(rows: list[dict[str, Any]]) -> list[IFEvalItem]:
    """Convert raw row dicts to IFEvalItem objects."""
    return [
        IFEvalItem(
            key=int(row["key"]),
            prompt=row["prompt"],
            instruction_id_list=list(row["instruction_id_list"]),
            kwargs=list(row["kwargs"]),
        )
        for row in rows
    ]


_SPEC = HFDatasetSpec(
    label="IFEval",
    dataset=_DATASET,
    config=_CONFIG,
    revision=_REVISION,
    default_split=_SPLIT,
    item_to_row=_item_to_row,
    row_to_item=_row_to_item,
    rows_to_items=_rows_to_items,
    page_size=_PAGE_SIZE,
)


def _save_to_cache(path: Path, items: list[IFEvalItem]) -> None:
    save_jsonl_items(path, items, _item_to_row)


def _load_from_cache(path: Path) -> list[IFEvalItem]:
    return load_jsonl_items(path, _row_to_item)


def _download_dataset(
    on_progress: OnDownloadProgress | None = None,
    *,
    cache_path: Path | None = None,
) -> tuple[list[IFEvalItem], str]:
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
) -> list[IFEvalItem]:
    """Load IFEval items, downloading and caching if needed."""
    cache_path, partial_path = cache_paths()
    return load_hf_dataset(
        _SPEC,
        cache_path=cache_path,
        partial_path=partial_path,
        force_download=force_download,
        on_progress=on_progress,
        download_fn=lambda on_progress=None: _download_dataset(
            on_progress=on_progress, cache_path=cache_path
        ),
        load_fn=_load_from_cache,
        save_fn=_save_to_cache,
    )


def dataset_revision() -> str:
    """Revision behind the cached prompts, or ``"unknown"`` when it was not pinned."""
    return read_cache_revision(_find_cache_file())
