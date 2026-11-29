"""Delete stored runs together with the Markdown reports they wrote.

A completed run is a SQLite row plus a report under ``<output-dir>/YYYY/MM/``,
so deleting a run removes both. The report path is read back from the
database, which this module does not trust with the filesystem: a file is
removed only when it has the shape the report writers produce,
``.../YYYY/MM/<run_id>[--<label>][<suffix>].md``. Anything else is kept and
reported, so a damaged or hand-edited row cannot delete an unrelated file.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Collection, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tool_eval_bench.application import run_queries
from tool_eval_bench.storage import db
from tool_eval_bench.storage.db import ActiveRunDeletionError

logger = logging.getLogger(__name__)

_YEAR = re.compile(r"\d{4}")
_MONTH = re.compile(r"\d{2}")

__all__ = [
    "ActiveRunDeletionError",
    "KeptReport",
    "RunDeletion",
    "delete_runs",
    "find_runs",
    "is_run_report",
]


@dataclass(frozen=True)
class KeptReport:
    """A report that belonged to a deleted run but was left on disk."""

    run_id: str
    path: str
    reason: str


@dataclass(frozen=True)
class RunDeletion:
    """What :func:`delete_runs` removed and what it left behind."""

    deleted: tuple[str, ...]
    missing: tuple[str, ...]
    reports_removed: tuple[str, ...]
    reports_kept: tuple[KeptReport, ...]


def find_runs(
    *,
    statuses: Collection[str] | None = None,
    before: str | None = None,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Every stored run matching all given filters, newest first, without scores.

    Each dict has ``run_id``, ``created_at``, ``status``, ``model``,
    ``run_type``, and ``label``. See ``RunRepository.list_summaries`` for the
    filter rules. Returns an empty list when no database exists, without
    creating one.
    """
    if not run_queries.database_exists():
        return []
    with closing(db.RunRepository()) as repo:
        return repo.list_summaries(statuses=statuses, before=before, model=model)


def _summary_sibling(path: Path) -> Path | None:
    if path.suffix != ".md" or path.stem.endswith("_summary"):
        return None
    return path.with_name(f"{path.stem}_summary.md")


def _resolve_report_path(raw_path: str, output_dir: Path | None) -> tuple[Path, bool]:
    """Resolve *raw_path* in cwd or against *output_dir* without dereferencing symlinks.

    Returns ``(resolved_path, used_output_dir)``.
    """
    raw = Path(raw_path)
    if raw.is_absolute() or output_dir is None or ".." in raw.parts:
        return raw, False
    candidates: list[tuple[Path, bool]] = [(raw, False), (output_dir / raw, True)]
    if len(raw.parts) >= 3 and _YEAR.fullmatch(raw.parts[-3]) and _MONTH.fullmatch(raw.parts[-2]):
        candidates.append((output_dir / raw.parts[-3] / raw.parts[-2] / raw.parts[-1], True))
    for cand, used_out in candidates:
        if cand.exists() or cand.is_symlink():
            return cand, used_out
        sibling = _summary_sibling(cand)
        if sibling is not None and (sibling.exists() or sibling.is_symlink()):
            return cand, used_out
    return raw, False


def delete_runs(
    run_ids: Sequence[str],
    *,
    allow_running: bool = True,
    output_dir: str | Path | None = None,
) -> RunDeletion:
    """Delete runs, their traces and checkpoints, and their Markdown reports.

    The database rows go in one transaction before any file is touched, so a
    report that cannot be removed never leaves a half-deleted run behind. A
    repeated id counts once. Returns an empty result, without creating a
    database, when none exists.

    When *allow_running* is false, raises :class:`ActiveRunDeletionError`
    without deleting any run if any target row currently has ``status = 'running'``.
    When *output_dir* is given, relative ``report_path`` entries that do not
    exist under the current working directory are also resolved relative to
    *output_dir*.
    """
    ids = list(dict.fromkeys(run_ids))
    if not ids:
        return RunDeletion((), (), (), ())
    if not run_queries.database_exists():
        return RunDeletion((), tuple(ids), (), ())
    with closing(db.RunRepository()) as repo:
        rows = repo.delete_runs(ids, allow_running=allow_running)

    out_dir = Path(output_dir) if output_dir is not None else None
    removed: list[str] = []
    kept: list[KeptReport] = []
    grouped: dict[str, tuple[Path, str, list[str]]] = {}

    for row in rows:
        if not row.report_path:
            continue
        if row.report_shared:
            kept.append(KeptReport(row.run_id, row.report_path, "another stored run uses it"))
            continue
        resolved_path, used_out = _resolve_report_path(row.report_path, out_dir)
        display_path = str(resolved_path) if used_out else row.report_path
        key = os.path.normpath(os.path.abspath(resolved_path))
        if key not in grouped:
            grouped[key] = (resolved_path, display_path, [row.run_id])
        else:
            grouped[key][2].append(row.run_id)

    for path, display_path, candidate_ids in grouped.values():
        if path.exists() or path.is_symlink():
            matching_ids = [cid for cid in candidate_ids if is_run_report(path, cid)]
            if not matching_ids:
                kept.append(
                    KeptReport(candidate_ids[0], display_path, "not a report this tool wrote")
                )
            else:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning("Could not delete report %s: %s", display_path, exc)
                    kept.append(KeptReport(matching_ids[0], display_path, exc.strerror or str(exc)))
                else:
                    removed.append(display_path)

        sibling = _summary_sibling(path)
        if sibling is not None and (sibling.exists() or sibling.is_symlink()):
            summary_matches = [cid for cid in candidate_ids if is_run_report(sibling, cid)]
            if summary_matches:
                try:
                    sibling.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning("Could not delete summary report %s: %s", sibling, exc)
                    kept.append(
                        KeptReport(summary_matches[0], str(sibling), exc.strerror or str(exc))
                    )
                else:
                    removed.append(str(sibling))

    found = {row.run_id for row in rows}
    return RunDeletion(
        deleted=tuple(row.run_id for row in rows),
        missing=tuple(run_id for run_id in ids if run_id not in found),
        reports_removed=tuple(removed),
        reports_kept=tuple(kept),
    )


def is_run_report(path: Path, run_id: str) -> bool:
    """Whether *path* is shaped like the Markdown report the writers name for *run_id*.

    Matches ``report_filename`` in ``storage.reports``: the file name is the
    run id followed by ``.md``, a ``--<label>`` slug, or a ``_<suffix>``, and
    it sits in a ``YYYY/MM`` folder. Symlinks, parent traversal segments,
    directories, and missing files do not match.
    """
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        return False
    if ".." in path.parts:
        return False
    name = path.name
    if path.suffix != ".md" or not name.startswith(run_id):
        return False
    rest = name[len(run_id) :]
    if rest != ".md" and not rest.startswith(("--", "_")):
        return False
    month, year = path.parent.name, path.parent.parent.name
    if not (_MONTH.fullmatch(month) and _YEAR.fullmatch(year)):
        return False
    if not (1 <= int(month) <= 12):
        return False
    if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
        return False
    return path.is_file()
