"""Shared HuggingFace Datasets Server API utilities.

Provides a resilient paginated downloader with retry/backoff for the
HuggingFace Datasets Server REST API.  Used by GSM8K, MMLU, and IFEval
dataset loaders.

Features:
- Exponential backoff on 429 (rate limit) and 5xx errors
- Retry-After header support
- Inter-page throttling to avoid triggering rate limits
- Resume support via partial cache files
"""

from __future__ import annotations

import dataclasses
import email.utils
import hashlib
import http.client
import json
import logging
import math
import os
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Generic, TypeVar

ItemT = TypeVar("ItemT")

logger = logging.getLogger(__name__)

_HF_API_BASE = "https://datasets-server.huggingface.co/rows"

# Retry configuration
_MAX_RETRIES = 5
_INITIAL_BACKOFF_S = 2.0
_MAX_BACKOFF_S = 60.0
_INTER_PAGE_DELAY_S = 0.15  # Throttle between pages to avoid 429

OnDownloadProgress = Callable[[int, int], None]
OnRetry = Callable[[int, int, float], None]  # (attempt, max_retries, wait_seconds)

_PARTIAL_LOCKS: dict[Path, threading.Lock] = {}
_PARTIAL_LOCKS_GUARD = threading.Lock()


def _get_partial_lock(partial_path: Path) -> threading.Lock:
    """Return a per-path lock serializing partial JSONL read/append resumes."""
    key = partial_path.resolve()
    with _PARTIAL_LOCKS_GUARD:
        lock = _PARTIAL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PARTIAL_LOCKS[key] = lock
        return lock


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 *content* to *path* using temp-file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _parse_retry_after(header_value: str | None, fallback: float) -> float:
    """Parse an HTTP ``Retry-After`` header (delta-seconds or HTTP-date)."""
    if not header_value:
        return fallback
    text = header_value.strip()
    if not text:
        return fallback
    try:
        seconds = float(text)
    except ValueError:
        try:
            target = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return fallback
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        seconds = (target - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds):
        return fallback
    return max(0.0, min(seconds, _MAX_BACKOFF_S))


def _fetch_with_retry(
    url: str,
    *,
    max_retries: int = _MAX_RETRIES,
    on_retry: OnRetry | None = None,
) -> dict[str, Any]:
    """Fetch a URL with exponential backoff on 429 and transient errors.

    Returns the parsed JSON response.
    """
    backoff = _INITIAL_BACKOFF_S
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
            return parsed
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                # Rate limited — check Retry-After header
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = _parse_retry_after(retry_after, backoff)

                if attempt < max_retries:
                    if on_retry:
                        on_retry(attempt, max_retries, wait)
                    logger.warning(
                        "HTTP 429 (rate limited) on attempt %d/%d — waiting %.1fs before retry",
                        attempt,
                        max_retries,
                        wait,
                    )
                    time.sleep(wait)
                    backoff = min(backoff * 2, _MAX_BACKOFF_S)
                    continue
                raise
            if exc.code >= 500 and attempt < max_retries:
                # Transient server error — retry
                if on_retry:
                    on_retry(attempt, max_retries, backoff)
                logger.warning(
                    "HTTP %d on attempt %d/%d — waiting %.1fs",
                    exc.code,
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, _MAX_BACKOFF_S)
                continue
            raise
        except (
            TimeoutError,
            OSError,
            http.client.IncompleteRead,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:
            if attempt < max_retries:
                if on_retry:
                    on_retry(attempt, max_retries, backoff)
                logger.warning(
                    "Network error on attempt %d/%d (%s) — waiting %.1fs",
                    attempt,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                backoff = min(backoff * 2, _MAX_BACKOFF_S)
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts")


def get_dataset_info(
    dataset: str,
    config: str,
) -> dict[str, Any]:
    """Fetch dataset info (splits, sizes) from HuggingFace."""
    params = urllib.parse.urlencode({"dataset": dataset, "config": config}, safe="/")
    url = f"https://datasets-server.huggingface.co/info?{params}"
    return _fetch_with_retry(url)


def _count_lines(path: Path) -> int:
    """Count non-empty lines in a JSONL file (for resume offset)."""
    count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _sanitize_partial_file(path: Path) -> None:
    """Truncate any incomplete or corrupt trailing line in a partial JSONL file."""
    raw = path.read_bytes()
    if not raw:
        return
    lines = raw.splitlines(keepends=True)
    keep = len(lines)
    while keep > 0:
        segment = lines[keep - 1]
        if not segment.strip():
            keep -= 1
            continue
        if segment.endswith((b"\n", b"\r")):
            try:
                json.loads(segment.decode("utf-8"))
                break
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
        keep -= 1
    if keep < len(lines):
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"".join(lines[:keep]))
                f.flush()
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise


def _append_rows_to_file(path: Path, rows: list[dict[str, Any]]) -> None:
    """Append rows as JSONL to a partial cache file."""
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _read_rows_from_file(path: Path) -> list[dict[str, Any]]:
    """Read all rows from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _partial_meta_path(partial_path: Path) -> Path:
    return partial_path.with_name(f"{partial_path.stem}.meta.json")


def _read_partial_meta(partial_path: Path) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(exists, parsed_dict_or_none)`` for the partial provenance sidecar."""
    meta_path = _partial_meta_path(partial_path)
    if not meta_path.exists():
        return False, None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True, None
    return True, raw if isinstance(raw, dict) else None


def _write_partial_meta(
    partial_path: Path,
    *,
    dataset: str,
    config: str,
    split: str,
    revision: str | None,
) -> None:
    meta = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "revision": revision,
    }
    atomic_write_text(_partial_meta_path(partial_path), json.dumps(meta, indent=2) + "\n")


def _download_rows_paginated_impl(
    dataset: str,
    config: str,
    split: str,
    *,
    revision: str | None = None,
    page_size: int = 100,
    partial_path: Path | None = None,
    on_progress: OnDownloadProgress | None = None,
    on_retry: OnRetry | None = None,
) -> list[dict[str, Any]]:
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError(f"page_size must be a positive integer, got {page_size!r}")
    info = get_dataset_info(dataset, config)
    dataset_info = info.get("dataset_info") if isinstance(info, dict) else None
    splits = dataset_info.get("splits") if isinstance(dataset_info, dict) else None
    split_info = splits.get(split) if isinstance(splits, dict) else None
    total = split_info.get("num_examples") if isinstance(split_info, dict) else None
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(
            f"Malformed dataset info for {dataset}/{config} split {split!r}: "
            f"expected non-negative integer num_examples, got {total!r}"
        )
    logger.info("%s/%s %s split has %d items", dataset, config, split, total)

    # Resume support: validate optional provenance sidecar before reusing partial rows
    offset = 0
    has_meta = False
    expected_provenance = (dataset, config, split, revision)
    if partial_path is not None:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        meta_exists, meta = _read_partial_meta(partial_path)
        if meta_exists:
            has_expected_keys = meta is not None and (
                {"dataset", "config", "split", "revision"} <= meta.keys()
            )
            matches = (
                has_expected_keys
                and meta is not None
                and (
                    (
                        meta.get("dataset"),
                        meta.get("config"),
                        meta.get("split"),
                        meta.get("revision"),
                    )
                    == expected_provenance
                )
            )
            if matches:
                has_meta = True
            else:
                logger.warning(
                    "Discarding stale partial cache %s: provenance mismatch (found %r, expected %r)",
                    partial_path,
                    meta,
                    {
                        "dataset": dataset,
                        "config": config,
                        "split": split,
                        "revision": revision,
                    },
                )
                partial_path.unlink(missing_ok=True)
                _partial_meta_path(partial_path).unlink(missing_ok=True)
        if partial_path.exists():
            _sanitize_partial_file(partial_path)
            offset = _count_lines(partial_path)
            if offset >= total:
                # Already complete — read and return
                logger.info("Partial cache is complete (%d/%d), reading", offset, total)
                return _read_rows_from_file(partial_path)
            if offset > 0:
                logger.info(
                    "Resuming download from row %d/%d (%.0f%%)",
                    offset,
                    total,
                    offset / total * 100,
                )
                if on_progress:
                    on_progress(offset, total)

    all_rows: list[dict[str, Any]] = []

    while offset < total:
        params = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": page_size,
            },
            safe="/",
        )
        url = f"{_HF_API_BASE}?{params}"
        data = _fetch_with_retry(url, on_retry=on_retry)

        if not isinstance(data, dict):
            raise ValueError(
                f"Malformed HF rows response at offset {offset}/{total} "
                f"for {dataset}/{config} {split}: expected JSON object, got {type(data).__name__}"
            )
        rows = data.get("rows")
        if rows is None or not isinstance(rows, list):
            raise ValueError(
                f"Malformed HF rows response at offset {offset}/{total} "
                f"for {dataset}/{config} {split}: expected 'rows' list, got {type(rows).__name__}"
            )
        if not rows:
            raise RuntimeError(
                f"HF datasets-server returned empty page at offset {offset}/{total} "
                f"for {dataset}/{config} {split}"
            )

        page_rows: list[dict[str, Any]] = []
        for idx, row_obj in enumerate(rows):
            if not isinstance(row_obj, dict) or not isinstance(row_obj.get("row"), dict):
                raise ValueError(
                    f"Malformed HF row entry {idx} at offset {offset}/{total} "
                    f"for {dataset}/{config} {split}: expected dict with dict 'row'"
                )
            page_rows.append(row_obj["row"])
        all_rows.extend(page_rows)

        # Incremental save if partial_path is set
        if partial_path is not None:
            _append_rows_to_file(partial_path, page_rows)
            if not has_meta:
                _write_partial_meta(
                    partial_path,
                    dataset=dataset,
                    config=config,
                    split=split,
                    revision=revision,
                )
                has_meta = True

        offset += len(rows)
        if on_progress:
            on_progress(offset, total)

        # Throttle between pages to stay under rate limits
        if offset < total:
            time.sleep(_INTER_PAGE_DELAY_S)

    # If we resumed, return all rows accumulated in the partial file
    if partial_path is not None and partial_path.exists():
        return _read_rows_from_file(partial_path)

    return all_rows


def download_rows_paginated(
    dataset: str,
    config: str,
    split: str,
    *,
    revision: str | None = None,
    page_size: int = 100,
    partial_path: Path | None = None,
    on_progress: OnDownloadProgress | None = None,
    on_retry: OnRetry | None = None,
) -> list[dict[str, Any]]:
    """Download all rows from a HuggingFace dataset split with pagination.

    Returns a list of row dicts (each is ``data["rows"][i]["row"]``).
    Handles rate limiting with exponential backoff and adds inter-page
    throttling to avoid triggering 429s.

    If ``partial_path`` is provided, rows are appended incrementally
    as each page is fetched.  On failure, the partial file persists and
    subsequent calls resume from where they left off — no re-downloading
    already-fetched pages.  When a provenance sidecar exists and disagrees
    with ``(dataset, config, split, revision)``, the stale partial file is
    discarded and the download restarts from offset 0.
    """
    if partial_path is not None:
        with _get_partial_lock(partial_path):
            return _download_rows_paginated_impl(
                dataset,
                config,
                split,
                revision=revision,
                page_size=page_size,
                partial_path=partial_path,
                on_progress=on_progress,
                on_retry=on_retry,
            )
    return _download_rows_paginated_impl(
        dataset,
        config,
        split,
        revision=revision,
        page_size=page_size,
        partial_path=None,
        on_progress=on_progress,
        on_retry=on_retry,
    )


class DatasetsLoadStatus(Enum):
    """Outcome of attempting to load a dataset via the optional ``datasets`` library."""

    LOADED = "loaded"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


@dataclasses.dataclass(frozen=True)
class DatasetsLoadOutcome:
    """Structured result from :func:`load_via_datasets_lib_outcome`."""

    status: DatasetsLoadStatus
    rows: list[dict[str, Any]] | None = None
    error: str | None = None


def load_via_datasets_lib_outcome(
    dataset: str,
    config: str,
    split: str,
    *,
    revision: str | None = None,
    on_progress: OnDownloadProgress | None = None,
) -> DatasetsLoadOutcome:
    """Attempt loading via ``datasets`` and distinguish import absence from runtime failure."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        return DatasetsLoadOutcome(status=DatasetsLoadStatus.UNAVAILABLE)

    logger.info(
        "Using 'datasets' library for %s/%s %s (fast path, no rate limits)",
        dataset,
        config,
        split,
    )

    try:
        ds = load_dataset(dataset, config, split=split, revision=revision, trust_remote_code=False)
    except Exception as exc:
        logger.warning(
            "datasets library failed for %s/%s %s: %s — falling back to REST API",
            dataset,
            config,
            split,
            exc,
        )
        return DatasetsLoadOutcome(status=DatasetsLoadStatus.FAILED, error=str(exc))

    total = len(ds)
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(ds):
        # datasets returns dict-like objects; convert to plain dict
        rows.append(dict(item))
        if on_progress and (i + 1) % 100 == 0:
            on_progress(i + 1, total)

    if on_progress:
        on_progress(total, total)

    return DatasetsLoadOutcome(status=DatasetsLoadStatus.LOADED, rows=rows)


def load_via_datasets_lib(
    dataset: str,
    config: str,
    split: str,
    *,
    revision: str | None = None,
    on_progress: OnDownloadProgress | None = None,
) -> list[dict[str, Any]] | None:
    """Try loading a dataset via the ``datasets`` library (fast path).

    Downloads directly from the HuggingFace git repo — no datasets-server
    API, no 429 rate limits.  Returns ``None`` if the ``datasets`` library
    is not installed or fails at runtime, letting the caller fall back to
    the REST API.

    *revision* pins the download to a commit of the dataset repository.

    Install with: ``pip install tool-eval-bench[hf]``
    """
    return load_via_datasets_lib_outcome(
        dataset,
        config,
        split,
        revision=revision,
        on_progress=on_progress,
    ).rows


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

#: Recorded when the revision behind a cached dataset is not known: a cache
#: written before manifests existed, or a REST download.  The Datasets Server
#: REST API serves only the repository's default branch and takes no revision.
UNKNOWN_REVISION = "unknown"


@dataclasses.dataclass(frozen=True)
class CacheProvenance:
    """Provenance metadata recorded beside a cached HuggingFace JSONL file."""

    dataset: str
    config: str
    split: str
    method: str
    revision: str | None


def _manifest_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.stem}.manifest.json")


def _read_manifest_dict(cache_path: Path) -> dict[str, Any] | None:
    try:
        manifest = json.loads(_manifest_path(cache_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def write_cache_manifest(
    cache_path: Path,
    *,
    dataset: str,
    config: str,
    split: str,
    method: str,
    revision: str | None,
) -> None:
    """Record where a freshly written cache file came from, beside the cache."""
    provenance = CacheProvenance(
        dataset=dataset,
        config=config,
        split=split,
        method=method,
        revision=revision if method == "datasets" else None,
    )
    atomic_write_text(
        _manifest_path(cache_path), json.dumps(dataclasses.asdict(provenance), indent=2) + "\n"
    )


def read_cache_provenance(cache_path: Path) -> CacheProvenance | None:
    """Return structured provenance from *cache_path*'s manifest, or ``None``."""
    manifest = _read_manifest_dict(cache_path)
    if manifest is None:
        return None
    dataset = manifest.get("dataset")
    config = manifest.get("config")
    split = manifest.get("split")
    if not (isinstance(dataset, str) and isinstance(config, str) and isinstance(split, str)):
        return None
    method = manifest.get("method")
    revision = manifest.get("revision")
    return CacheProvenance(
        dataset=dataset,
        config=config,
        split=split,
        method=method if isinstance(method, str) else "unknown",
        revision=revision if isinstance(revision, str) and revision else None,
    )


def read_cache_revision(cache_path: Path) -> str:
    """Return the pinned revision behind *cache_path*, or ``UNKNOWN_REVISION``."""
    manifest = _read_manifest_dict(cache_path)
    revision = manifest.get("revision") if manifest is not None else None
    return revision if isinstance(revision, str) and revision else UNKNOWN_REVISION


def items_sha256(items: Iterable[Any]) -> str:
    """Content hash of the evaluated items, in evaluation order.

    Two runs share this hash only when they graded the same questions with
    the same ground truth, whatever revision or sampling produced them.
    """
    payload = [dataclasses.asdict(item) for item in items]
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Generic dataset cache & loader
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HFDatasetSpec(Generic[ItemT]):
    """Declarative specification for a cached HuggingFace JSONL dataset."""

    label: str
    dataset: str
    config: str
    revision: str
    default_split: str
    item_to_row: Callable[[ItemT], dict[str, Any]]
    row_to_item: Callable[[dict[str, Any]], ItemT]
    rows_to_items: Callable[[list[dict[str, Any]]], list[ItemT]]
    page_size: int = 100


def save_jsonl_items(
    path: Path,
    items: Sequence[ItemT],
    serialize: Callable[[ItemT], dict[str, Any]],
) -> None:
    """Write dataset items atomically to a UTF-8 JSONL cache file."""
    content = "".join(json.dumps(serialize(item), ensure_ascii=False) + "\n" for item in items)
    atomic_write_text(path, content)


def load_jsonl_items(
    path: Path,
    deserialize: Callable[[dict[str, Any]], ItemT],
) -> list[ItemT]:
    """Read dataset items from a UTF-8 JSONL cache file."""
    items: list[ItemT] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt JSONL cache file {path} at line {line_no}: {exc}. "
                    "Delete the cache file or re-run with force_download=True."
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Corrupt JSONL cache file {path} at line {line_no}: "
                    f"expected JSON object, got {type(row).__name__}. "
                    "Delete the cache file or re-run with force_download=True."
                )
            items.append(deserialize(row))
    return items


def _validate_cache_manifest(
    cache_path: Path,
    *,
    dataset: str,
    config: str,
    split: str,
) -> None:
    provenance = read_cache_provenance(cache_path)
    if provenance is None:
        return
    if (provenance.dataset, provenance.config, provenance.split) != (dataset, config, split):
        raise ValueError(
            f"Cache provenance mismatch for {cache_path}: expected "
            f"({dataset!r}, {config!r}, {split!r}), found "
            f"({provenance.dataset!r}, {provenance.config!r}, {provenance.split!r}). "
            "Delete the cache file or re-run with force_download=True."
        )


def download_hf_dataset(
    spec: HFDatasetSpec[ItemT],
    *,
    split: str | None = None,
    partial_path: Path,
    on_progress: OnDownloadProgress | None = None,
    rows_converter: Callable[[list[dict[str, Any]]], list[ItemT]] | None = None,
) -> tuple[list[ItemT], str]:
    """Download from HuggingFace via ``datasets`` lib first, falling back to REST API."""
    target_split = split or spec.default_split
    converter = rows_converter or spec.rows_to_items
    rows = load_via_datasets_lib(
        spec.dataset,
        spec.config,
        target_split,
        revision=spec.revision,
        on_progress=on_progress,
    )
    if rows is not None:
        return converter(rows), "datasets"

    rows = download_rows_paginated(
        spec.dataset,
        spec.config,
        target_split,
        revision=spec.revision,
        page_size=spec.page_size,
        partial_path=partial_path,
        on_progress=on_progress,
    )
    return converter(rows), "rest_api"


def load_hf_dataset(
    spec: HFDatasetSpec[ItemT],
    *,
    cache_path: Path,
    partial_path: Path,
    split: str | None = None,
    force_download: bool = False,
    on_progress: OnDownloadProgress | None = None,
    download_fn: Callable[..., tuple[list[ItemT], str]] | None = None,
    load_fn: Callable[[Path], list[ItemT]] | None = None,
    save_fn: Callable[[Path, list[ItemT]], None] | None = None,
) -> list[ItemT]:
    """Load items from JSONL cache, or download, persist cache + manifest, and return."""
    target_split = split or spec.default_split
    if not force_download:
        with _get_partial_lock(cache_path):
            if cache_path.exists():
                _validate_cache_manifest(
                    cache_path,
                    dataset=spec.dataset,
                    config=spec.config,
                    split=target_split,
                )
                logger.info("Loading %s from cache: %s", spec.label, cache_path)
                return (
                    load_fn(cache_path)
                    if load_fn
                    else load_jsonl_items(cache_path, spec.row_to_item)
                )

    logger.info("Downloading %s from HuggingFace...", spec.label)
    if download_fn is not None:
        items, method = download_fn(on_progress=on_progress)
    else:
        items, method = download_hf_dataset(
            spec,
            split=target_split,
            partial_path=partial_path,
            on_progress=on_progress,
        )
    logger.info("Downloaded %d items via %s", len(items), method)

    with _get_partial_lock(cache_path):
        if save_fn is not None:
            save_fn(cache_path, items)
        else:
            save_jsonl_items(cache_path, items, spec.item_to_row)
        try:
            write_cache_manifest(
                cache_path,
                dataset=spec.dataset,
                config=spec.config,
                split=target_split,
                method=method,
                revision=spec.revision,
            )
        except BaseException:
            cache_path.unlink(missing_ok=True)
            raise
        partial_path.unlink(missing_ok=True)
        _partial_meta_path(partial_path).unlink(missing_ok=True)
    logger.info("Cached %d %s items to %s", len(items), spec.label, cache_path)
    return items
