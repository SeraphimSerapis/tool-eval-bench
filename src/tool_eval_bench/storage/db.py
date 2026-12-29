"""SQLite persistence for benchmark runs."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, NamedTuple

from tool_eval_bench.domain.models import (
    RUN_STATUS_COMPLETED,
    RUN_STATUS_RUNNING,
)
from tool_eval_bench.domain.models import (
    VALID_RUN_STATUSES as VALID_RUN_STATUSES,
)
from tool_eval_bench.domain.models import (
    RunStatus as RunStatus,
)
from tool_eval_bench.storage._migrations import (
    SCHEMA_VERSION,
    add_column,
    build_leaderboard_summary,
    init_db,
    json_dumps,
    serialize_leaderboard_summary,
)

_SCHEMA_VERSION = SCHEMA_VERSION
_add_column = add_column
_json_dumps = json_dumps


def _validate_run_status(status: object, *, allow_completed: bool = True) -> str:
    """Validate *status* against ``VALID_RUN_STATUSES`` and return a plain ``str``."""
    value = status.value if isinstance(status, RunStatus) else status
    if not isinstance(value, str) or value not in VALID_RUN_STATUSES:
        allowed = ", ".join(sorted(VALID_RUN_STATUSES))
        raise ValueError(f"Invalid run status {status!r}; expected one of: {allowed}.")
    if not allow_completed and value == RUN_STATUS_COMPLETED:
        raise ValueError(
            "Cannot mark a run completed via mark_run_status; use upsert_scenario_run()."
        )
    return value


# Wait rather than fail when another process holds the write lock (concurrent
# runs against different endpoints share one database file).
_BUSY_TIMEOUT_MS = 10_000

# The journal-mode switch ignores the busy timeout, so it gets its own retry
# budget aligned with ``_BUSY_TIMEOUT_MS``.
_WAL_RETRY_DELAY_S = 0.02
_WAL_RETRY_ATTEMPTS = int((_BUSY_TIMEOUT_MS / 1000.0) / _WAL_RETRY_DELAY_S)


def _default_db_path() -> str:
    """Resolve default DB path relative to the current working directory.

    The database is stored under ``./data/`` in whichever directory the user
    invokes the CLI from — not relative to the installed package location
    (which would land inside ``.venv/``).
    """
    return str(Path.cwd() / "data" / "benchmarks.sqlite")


def _json_field(column: str, key: str) -> str:
    """SQL reading one top-level JSON key, NULL when the stored text is not valid JSON."""
    return f"json_extract(CASE WHEN json_valid({column}) THEN {column} END, '$.{key}')"


def _json_array_len(column: str, key: str) -> str:
    """SQL counting elements of a top-level JSON array, 0 when invalid or not an array."""
    guarded = f"CASE WHEN json_valid({column}) THEN {column} END"
    return f"CASE WHEN json_type({guarded}, '$.{key}') = 'array' THEN json_array_length({guarded}, '$.{key}') ELSE 0 END"


def _summary_or_scores(summary_sql: str, scores_sql: str) -> str:
    """Read compact summary fields when non-null, falling back to ``scores_json`` only when NULL.

    Uses ``CASE WHEN ... IS NOT NULL`` rather than ``COALESCE`` so withheld runs
    with ``"final_score": null`` inside ``leaderboard_summary_json`` never fall
    back to ``scores_json``.
    """
    return (
        f"CASE WHEN leaderboard_summary_json IS NOT NULL THEN {summary_sql} ELSE {scores_sql} END"
    )


def _safe_json_loads(raw: Any) -> dict[str, Any] | None:
    """Decode *raw* into a dict, returning None on malformed or non-object JSON."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


_invocation_session: ContextVar[str | None] = ContextVar(
    "tool_eval_bench_invocation_session", default=None
)


@contextmanager
def invocation_session(session_id: str | None) -> Iterator[None]:
    """Tag every run stored inside the block with *session_id*, unless it has one."""
    token = _invocation_session.set(normalize_session_id(session_id))
    try:
        yield
    finally:
        _invocation_session.reset(token)


def current_session_id() -> str | None:
    """The session id ``invocation_session`` set, or None outside one."""
    return _invocation_session.get()


def normalize_session_id(value: object) -> str | None:
    """Return a usable session id, or None for a missing, blank, or non-string one."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _utf8_safe(text: str) -> str:
    """Replace lone UTF-16 surrogates so SQLite UTF-8 binding never raises."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _split_traces(scores: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Return *scores* with per-scenario traces removed, plus the traces."""
    results = scores.get("scenario_results")
    if not isinstance(results, list):
        return scores, {}
    traces: dict[str, str] = {}
    stripped: list[Any] = []
    for result in results:
        if not isinstance(result, dict):
            stripped.append(result)
            continue
        scenario_id = result.get("scenario_id")
        raw_log = result.get("raw_log")
        if scenario_id and raw_log:
            traces[_utf8_safe(str(scenario_id))] = _utf8_safe(str(raw_log))
            result = {k: v for k, v in result.items() if k != "raw_log"}
        stripped.append(result)
    return {**scores, "scenario_results": stripped}, traces


def _merge_traces(scores: dict[str, Any] | None, traces: dict[str, str]) -> dict[str, Any] | None:
    """Put externalized traces back on their scenario results."""
    if not scores or not traces:
        return scores
    results = scores.get("scenario_results")
    if not isinstance(results, list):
        return scores
    merged = [
        {**r, "raw_log": traces.get(str(r.get("scenario_id")), r.get("raw_log", ""))}
        if isinstance(r, dict)
        else r
        for r in results
    ]
    return {**scores, "scenario_results": merged}


#: Shortest session prefix ``resolve_session_prefix`` accepts.
SESSION_PREFIX_MIN_LENGTH = 6

# SQLite limits bound parameters per statement (999 on older builds).
_SQLITE_IN_CHUNK_SIZE = 500


def _fetch_chunked_in(
    conn: sqlite3.Connection,
    sql_template: str,
    ids: Sequence[str],
) -> list[tuple[Any, ...]]:
    """Execute *sql_template* (containing ``{placeholders}``) in safe ``IN`` chunks."""
    rows: list[tuple[Any, ...]] = []
    for offset in range(0, len(ids), _SQLITE_IN_CHUNK_SIZE):
        chunk = ids[offset : offset + _SQLITE_IN_CHUNK_SIZE]
        placeholders = ", ".join("?" * len(chunk))
        rows.extend(conn.execute(sql_template.format(placeholders=placeholders), chunk).fetchall())
    return rows


def _build_equality_filters(
    model: str | None, run_type: str | None, status: str | None
) -> tuple[list[str], list[Any]]:
    conditions: list[str] = []
    params: list[Any] = []
    for column, value in (("model", model), ("run_type", run_type), ("status", status)):
        if value:
            conditions.append(f"{column} = ?")
            params.append(value)
    return conditions, params


def _append_trailing_model_filter(
    conditions: list[str], params: list[Any], model: str | None
) -> None:
    if not model:
        return
    # substr rather than LIKE: LIKE folds ASCII case and would need wildcards escaped.
    conditions.append("(model = ? OR substr(model, -length(?) - 1) = '/' || ?)")
    params.extend((model, model, model))


def _append_in_filter(
    conditions: list[str],
    params: list[Any],
    column: str,
    values: Collection[str] | None,
) -> None:
    if values is None:
        return
    ordered = sorted(set(values))
    conditions.append(f"{column} IN ({', '.join('?' * len(ordered))})")
    params.extend(ordered)


def _prefix_upper_bound(prefix: str) -> str | None:
    """Smallest UTF-8-encodable string strictly above every string with *prefix*."""
    chars = list(prefix)
    while chars:
        code = ord(chars[-1])
        if code < 0xD7FF:
            chars[-1] = chr(code + 1)
            return "".join(chars)
        if code < 0xE000:
            chars[-1] = chr(0xE000)
            return "".join(chars)
        if code < 0x10FFFF:
            chars[-1] = chr(code + 1)
            return "".join(chars)
        chars.pop()
    return None


_SELECT_RUNS = (
    "SELECT run_id, created_at, status, model, config_json, "
    "scores_json, metadata_json, run_type, report_path, session_id "
    "FROM scenario_runs"
)


class DeletedRunRow(NamedTuple):
    """A run ``RunRepository.delete_runs`` removed."""

    run_id: str
    report_path: str | None
    #: Another stored run still names the same report.
    report_shared: bool


class ActiveRunDeletionError(RuntimeError):
    """Raised when ``delete_runs(..., allow_running=False)`` hits active runs."""

    def __init__(self, run_ids: Sequence[str]) -> None:
        self.run_ids: tuple[str, ...] = tuple(run_ids)
        joined = ", ".join(self.run_ids)
        super().__init__(f"Cannot delete active running run(s): {joined}")


def _run_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
    """Map a ``_SELECT_RUNS`` row to the dict every read method returns."""
    return {
        "run_id": row[0],
        "created_at": row[1],
        "status": row[2],
        "model": row[3],
        "config": json.loads(row[4]),
        "scores": json.loads(row[5]) if row[5] else None,
        "metadata": json.loads(row[6]) if row[6] else {},
        "run_type": row[7],
        "report_path": row[8],
        "session_id": row[9],
    }


class RunRepository:
    """Handles SQLite persistence for scenario-based benchmark runs."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = Path(db_path or _default_db_path())
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            self.db_path, check_same_thread=False
        )
        self._write_lock = threading.RLock()
        self._writer_lock = threading.Lock()
        self._close_lock = threading.RLock()
        self._writer: ThreadPoolExecutor | None = None
        self._closed = False
        try:
            self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
            self._enable_wal()
            self._init_db()
        except BaseException:
            self._closed = True
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            raise

    def _require_conn(self) -> sqlite3.Connection:
        """Return the open SQLite connection or raise ``sqlite3.ProgrammingError``."""
        if self._closed or self._conn is None:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        return self._conn

    @contextmanager
    def _read_snapshot(self) -> Iterator[sqlite3.Connection]:
        """Hold one consistent WAL read snapshot across multiple SELECTs."""
        with self._write_lock:
            conn = self._require_conn()
            started = not conn.in_transaction
            if started:
                conn.execute("BEGIN")
            try:
                yield conn
            finally:
                if started and conn.in_transaction:
                    conn.rollback()

    def _enable_wal(self) -> None:
        """Switch to WAL, retrying while another process holds the lock."""
        conn = self._require_conn()
        for attempt in range(_WAL_RETRY_ATTEMPTS):
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == _WAL_RETRY_ATTEMPTS - 1:
                    raise
                time.sleep(_WAL_RETRY_DELAY_S)

    def close(self) -> None:
        """Close the underlying SQLite connection and any writer thread."""
        with self._close_lock:
            with self._writer_lock:
                self._closed = True
                writer = self._writer
                self._writer = None
            try:
                if writer is not None:
                    writer.shutdown(wait=True)
            finally:
                with self._write_lock:
                    conn = self._conn
                    self._conn = None
                    if conn is not None:
                        conn.close()

    def __enter__(self) -> RunRepository:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (sqlite3.Error, AttributeError):
            logging.getLogger(__name__).debug("Error closing DB connection in __del__")

    def _init_db(self) -> None:
        init_db(self._require_conn())

    def _prepare_run_row(
        self, run_data: dict[str, Any], *, status_override: str | None = None
    ) -> tuple[tuple[Any, ...], dict[str, str], object]:
        """Build the column tuple, externalized traces, and raw status for a run write."""
        raw_config = run_data.get("config")
        config_dict = raw_config if isinstance(raw_config, dict) else {}
        raw_scores = run_data.get("scores")
        scores_is_null = "scores" in run_data and raw_scores is None
        scores, traces = (
            ({}, {})
            if scores_is_null
            else _split_traces(raw_scores if isinstance(raw_scores, dict) else {})
        )
        raw_metadata = run_data.get("metadata")
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
        session_id = normalize_session_id(metadata.get("session_id")) or current_session_id()
        model_name = config_dict.get("model") or run_data.get("model") or "unknown"
        scores_json = None if scores_is_null else _json_dumps(scores)
        metadata_json = _json_dumps(raw_metadata if raw_metadata is not None else {})
        now = datetime.now(timezone.utc).isoformat()
        raw_status: object = (
            status_override
            if status_override is not None
            else run_data.get("status", RUN_STATUS_COMPLETED)
        )
        status_value = raw_status.value if isinstance(raw_status, RunStatus) else raw_status
        raw_report_path = run_data.get("report_path")
        report_path = (
            _utf8_safe(raw_report_path) if isinstance(raw_report_path, str) else raw_report_path
        )
        run_type = _utf8_safe(str(run_data.get("run_type", "tool_eval")))
        leaderboard_summary_json = (
            serialize_leaderboard_summary(scores)
            if not scores_is_null and run_type == "tool_eval"
            else None
        )
        row = (
            _utf8_safe(str(run_data["run_id"])),
            now,
            _utf8_safe(str(status_value)),
            _utf8_safe(str(model_name)),
            _json_dumps(config_dict),
            scores_json,
            metadata_json,
            run_type,
            report_path,
            _utf8_safe(session_id) if session_id is not None else None,
            leaderboard_summary_json,
        )
        return row, traces, status_value

    def upsert_scenario_run(self, run_data: dict[str, Any], *, force: bool = False) -> None:
        """Persist a scenario-based benchmark run.

        Guards an already-``completed`` row from being downgraded to a non-completed
        status unless ``force=True``. Explicit ``completed -> completed`` updates
        remain allowed. Always validates status against ``VALID_RUN_STATUSES``
        (after the ``already completed`` downgrade guard) and synchronizes
        ``scenario_traces`` even when ``scores`` is ``None`` or lacks
        ``scenario_results``.
        """
        row_values, traces, raw_status = self._prepare_run_row(run_data)
        run_id = row_values[0]
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if raw_status != RUN_STATUS_COMPLETED and not force:
                    existing = conn.execute(
                        "SELECT status FROM scenario_runs WHERE run_id=?",
                        (run_id,),
                    ).fetchone()
                    if existing is not None and existing[0] == RUN_STATUS_COMPLETED:
                        raise ValueError(
                            f"Run {run_id} is already completed and its results cannot be downgraded to {raw_status!r}."
                        )
                status = _validate_run_status(raw_status)
                row_values = (*row_values[:2], status, *row_values[3:])
                conn.execute(
                    """
                    INSERT INTO scenario_runs(
                        run_id, created_at, status, model, config_json,
                        scores_json, metadata_json, run_type, report_path, session_id,
                        leaderboard_summary_json
                    )
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id) DO UPDATE SET
                      created_at=excluded.created_at,
                      status=excluded.status,
                      model=excluded.model,
                      config_json=excluded.config_json,
                      scores_json=excluded.scores_json,
                      metadata_json=excluded.metadata_json,
                      run_type=excluded.run_type,
                      report_path=excluded.report_path,
                      session_id=COALESCE(excluded.session_id, scenario_runs.session_id),
                      leaderboard_summary_json=excluded.leaderboard_summary_json
                    """,
                    row_values,
                )
                conn.execute("DELETE FROM scenario_traces WHERE run_id=?", (run_id,))
                if traces:
                    conn.executemany(
                        """
                        INSERT INTO scenario_traces(run_id, scenario_id, raw_log)
                        VALUES(?,?,?)
                        ON CONFLICT(run_id, scenario_id) DO UPDATE SET raw_log=excluded.raw_log
                        """,
                        [(run_id, scenario_id, raw_log) for scenario_id, raw_log in traces.items()],
                    )
                if status == RUN_STATUS_COMPLETED:
                    conn.execute("DELETE FROM run_checkpoints WHERE run_id=?", (run_id,))

    def claim_run(self, run_data: dict[str, Any], *, allow_running: bool = False) -> None:
        """Atomically claim *run_id* in ``running`` state for execution or resume.

        When an existing non-completed row already carries persisted
        ``scores_json`` or ``report_path``, keep the entire existing artifact
        snapshot (``model``, ``config_json``, ``scores_json``,
        ``metadata_json``, ``run_type``, ``report_path``,
        ``leaderboard_summary_json``) together rather than producing a hybrid
        row pairing stale scores/report with new config or metadata.
        """
        row_values, _, raw_status = self._prepare_run_row(
            run_data, status_override=RunStatus.RUNNING
        )
        status = _validate_run_status(raw_status, allow_completed=False)
        row_values = (*row_values[:2], status, *row_values[3:])
        run_id = row_values[0]
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT status FROM scenario_runs WHERE run_id=?",
                    (run_id,),
                ).fetchone()
                if existing is not None:
                    existing_status = existing[0]
                    if existing_status == RUN_STATUS_COMPLETED:
                        raise ValueError(
                            f"Run {run_id} is already completed and its results are immutable."
                        )
                    if existing_status == RUN_STATUS_RUNNING and not allow_running:
                        raise ValueError(f"Run {run_id} is already running in another process.")
                conn.execute(
                    """
                    INSERT INTO scenario_runs(
                        run_id, created_at, status, model, config_json,
                        scores_json, metadata_json, run_type, report_path, session_id,
                        leaderboard_summary_json
                    )
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id) DO UPDATE SET
                      created_at=excluded.created_at,
                      status='running',
                      model=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.model
                        ELSE excluded.model
                      END,
                      config_json=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.config_json
                        ELSE excluded.config_json
                      END,
                      scores_json=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.scores_json
                        ELSE excluded.scores_json
                      END,
                      metadata_json=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.metadata_json
                        ELSE excluded.metadata_json
                      END,
                      run_type=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.run_type
                        ELSE excluded.run_type
                      END,
                      report_path=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.report_path
                        ELSE excluded.report_path
                      END,
                      session_id=COALESCE(excluded.session_id, scenario_runs.session_id),
                      leaderboard_summary_json=CASE
                        WHEN (
                          (scenario_runs.scores_json IS NOT NULL
                            AND scenario_runs.scores_json != ''
                            AND scenario_runs.scores_json != '{}')
                          OR scenario_runs.report_path IS NOT NULL
                        )
                        THEN scenario_runs.leaderboard_summary_json
                        ELSE excluded.leaderboard_summary_json
                      END
                    """,
                    row_values,
                )

    def mark_run_status(self, run_id: str, status: str) -> bool:
        """Update status of a non-completed run row; completed rows stay immutable.

        Returns ``True`` when a row is updated and ``False`` when the run does
        not exist or is already ``completed`` (immutable no-op). For missing or
        non-completed rows, *status* must be one of ``running``, ``interrupted``,
        or ``failed``; ``completed`` must go through ``upsert_scenario_run``.
        """
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT status FROM scenario_runs WHERE run_id=?",
                    (run_id,),
                ).fetchone()
                if existing is not None and existing[0] == RUN_STATUS_COMPLETED:
                    return False
                validated = _validate_run_status(status, allow_completed=False)
                if existing is None:
                    return False
                conn.execute(
                    "UPDATE scenario_runs SET status=? WHERE run_id=? AND status != ?",
                    (validated, run_id, RUN_STATUS_COMPLETED),
                )
                return True

    def checkpoint_scenario_result(self, run_id: str, result: dict[str, Any]) -> None:
        """Durably record one finished scenario mid-run."""
        scenario_id = result.get("scenario_id")
        if not scenario_id:
            return
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO run_checkpoints(run_id, scenario_id, created_at, result_json)
                    VALUES(?,?,?,?)
                    ON CONFLICT(run_id, scenario_id) DO UPDATE SET
                      created_at=excluded.created_at,
                      result_json=excluded.result_json
                    """,
                    (
                        run_id,
                        scenario_id,
                        datetime.now(timezone.utc).isoformat(),
                        _json_dumps(result),
                    ),
                )

    async def acheckpoint_scenario_result(self, run_id: str, result: dict[str, Any]) -> None:
        """Checkpoint a result without blocking the event loop."""
        loop = asyncio.get_running_loop()
        with self._writer_lock:
            if self._closed or self._conn is None:
                raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
            if self._writer is None:
                self._writer = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="run-repo-write"
                )
            future = loop.run_in_executor(
                self._writer, self.checkpoint_scenario_result, run_id, result
            )
        await future

    @staticmethod
    def _decode_checkpoints(run_id: str, rows: Sequence[tuple[Any, ...]]) -> List[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for (payload,) in rows:
            try:
                decoded = json.loads(payload)
            except (json.JSONDecodeError, TypeError, RecursionError):
                logging.getLogger(__name__).warning(
                    "Discarding corrupt checkpoint in run %s", run_id
                )
                continue
            if not isinstance(decoded, dict):
                logging.getLogger(__name__).warning(
                    "Discarding non-object checkpoint in run %s", run_id
                )
                continue
            results.append(decoded)
        return results

    def get_checkpoints(self, run_id: str) -> List[dict[str, Any]]:
        """Return checkpointed scenario results for a run, oldest first."""
        with self._read_snapshot() as conn:
            rows = conn.execute(
                "SELECT result_json FROM run_checkpoints WHERE run_id=? ORDER BY created_at",
                (run_id,),
            ).fetchall()
        return self._decode_checkpoints(run_id, rows)

    def clear_checkpoints(self, run_id: str) -> None:
        """Drop checkpoints once the run's final scores are persisted."""
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("DELETE FROM run_checkpoints WHERE run_id=?", (run_id,))

    def delete_runs(
        self,
        run_ids: Collection[str],
        *,
        allow_running: bool = True,
    ) -> List[DeletedRunRow]:
        """Delete runs with their traces and checkpoints, in one transaction."""
        unique_ids = list(dict.fromkeys(run_ids))
        if not unique_ids:
            return []
        removed: list[tuple[str, str | None]] = []
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if not allow_running:
                    running_rows = _fetch_chunked_in(
                        conn,
                        "SELECT run_id FROM scenario_runs WHERE run_id IN ({placeholders}) AND status = 'running'",
                        unique_ids,
                    )
                    running_set = {str(r[0]) for r in running_rows}
                    if running_set:
                        raise ActiveRunDeletionError(
                            [rid for rid in unique_ids if rid in running_set]
                        )
                for run_id in unique_ids:
                    row = conn.execute(
                        "SELECT report_path FROM scenario_runs WHERE run_id=?", (run_id,)
                    ).fetchone()
                    conn.execute("DELETE FROM scenario_runs WHERE run_id=?", (run_id,))
                    conn.execute("DELETE FROM scenario_traces WHERE run_id=?", (run_id,))
                    conn.execute("DELETE FROM run_checkpoints WHERE run_id=?", (run_id,))
                    if row is not None:
                        removed.append((run_id, row[0]))
                deleted: list[DeletedRunRow] = []
                for run_id, report_path in removed:
                    shared = bool(report_path) and (
                        conn.execute(
                            "SELECT 1 FROM scenario_runs WHERE report_path=? LIMIT 1",
                            (report_path,),
                        ).fetchone()
                        is not None
                    )
                    deleted.append(DeletedRunRow(run_id, report_path, shared))
        return deleted

    def get_traces(self, run_id: str) -> dict[str, str]:
        """Return externalized traces for a run, keyed by scenario ID."""
        with self._read_snapshot() as conn:
            rows = conn.execute(
                "SELECT scenario_id, raw_log FROM scenario_traces WHERE run_id=?",
                (run_id,),
            ).fetchall()
        return {scenario_id: raw_log for scenario_id, raw_log in rows}

    def get_scenario_trace(self, run_id: str, scenario_id: str) -> str | None:
        """Return the externalized raw trace for one scenario, or ``None`` if absent."""
        with self._read_snapshot() as conn:
            row = conn.execute(
                "SELECT raw_log FROM scenario_traces WHERE run_id=? AND scenario_id=?",
                (run_id, scenario_id),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def _get_in_snapshot(
        self, conn: sqlite3.Connection, run_id: str, *, include_traces: bool = True
    ) -> dict[str, Any] | None:
        row = conn.execute(_SELECT_RUNS + " WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            return None
        run = _run_from_row(row)
        if include_traces:
            trace_rows = conn.execute(
                "SELECT scenario_id, raw_log FROM scenario_traces WHERE run_id=?",
                (run_id,),
            ).fetchall()
            traces = {scenario_id: raw_log for scenario_id, raw_log in trace_rows}
            run["scores"] = _merge_traces(run["scores"], traces)
        return run

    def get(self, run_id: str, *, include_traces: bool = True) -> dict | None:
        """Retrieve a single run by ID, with traces rehydrated by default."""
        with self._read_snapshot() as conn:
            return self._get_in_snapshot(conn, run_id, include_traces=include_traces)

    def get_with_checkpoints(
        self, run_id: str, *, include_traces: bool = True
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        """Retrieve a run and its checkpoints from one consistent WAL read snapshot."""
        with self._read_snapshot() as conn:
            run = self._get_in_snapshot(conn, run_id, include_traces=include_traces)
            if run is None:
                return None
            rows = conn.execute(
                "SELECT result_json FROM run_checkpoints WHERE run_id=? ORDER BY created_at",
                (run_id,),
            ).fetchall()
            return run, self._decode_checkpoints(run_id, rows)

    def get_many(
        self,
        run_ids: Sequence[str],
        *,
        include_traces: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Retrieve multiple runs by ID on one connection, keyed by run ID."""
        unique_ids = list(dict.fromkeys(run_ids))
        if not unique_ids:
            return {}
        runs: dict[str, dict[str, Any]] = {}
        with self._read_snapshot() as conn:
            for row in _fetch_chunked_in(
                conn, f"{_SELECT_RUNS} WHERE run_id IN ({{placeholders}})", unique_ids
            ):
                runs[str(row[0])] = _run_from_row(row)
            if include_traces and runs:
                traces_by_run: dict[str, dict[str, str]] = {}
                for rid, scenario_id, raw_log in _fetch_chunked_in(
                    conn,
                    "SELECT run_id, scenario_id, raw_log FROM scenario_traces WHERE run_id IN ({placeholders})",
                    list(runs),
                ):
                    traces_by_run.setdefault(str(rid), {})[str(scenario_id)] = str(raw_log)
                for rid, traces in traces_by_run.items():
                    runs[rid]["scores"] = _merge_traces(runs[rid]["scores"], traces)
        return runs

    @staticmethod
    def _build_list_where(
        model: str | None = None,
        *,
        run_type: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> tuple[str, list[Any]]:
        conditions, params = _build_equality_filters(model, run_type, status)
        if search:
            needle = search.lower()
            searched = (
                "run_id",
                "model",
                _json_field("metadata_json", "label"),
                _json_field("metadata_json", "backend"),
                _json_field("config_json", "backend"),
            )
            conditions.append(
                "("
                + " OR ".join(f"instr(lower(coalesce({col}, '')), ?) > 0" for col in searched)
                + ")"
            )
            params.extend([needle] * len(searched))
        return (f" WHERE {' AND '.join(conditions)}" if conditions else ""), params

    def list(
        self,
        limit: int = 20,
        model: str | None = None,
        *,
        run_type: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> List[dict[str, Any]]:
        """List recent runs, optionally filtered by model, run type, status, and search text."""
        where, params = self._build_list_where(
            model, run_type=run_type, status=status, search=search
        )
        query = f"{_SELECT_RUNS}{where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._read_snapshot() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_run_from_row(r) for r in rows]

    def list_web_summaries(
        self,
        limit: int = 50,
        model: str | None = None,
        *,
        run_type: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> List[dict[str, Any]]:
        """Return compact run rows for ``GET /api/runs`` without loading tool_eval scenario arrays."""
        where, params = self._build_list_where(
            model, run_type=run_type, status=status, search=search
        )
        columns = ", ".join(
            (
                "run_id",
                "created_at",
                "status",
                "model",
                "run_type",
                _json_field("config_json", "model"),
                _json_field("config_json", "reviewer.model"),
                _json_field("config_json", "label"),
                _json_field("config_json", "backend"),
                _json_field("config_json", "scenario_count"),
                _json_field("metadata_json", "label"),
                _json_field("metadata_json", "backend"),
                _summary_or_scores(
                    _json_field("leaderboard_summary_json", "final_score"),
                    _json_field("scores_json", "final_score"),
                ),
                _summary_or_scores(
                    _json_field("leaderboard_summary_json", "rating"),
                    _json_field("scores_json", "rating"),
                ),
                _summary_or_scores(
                    _json_field("leaderboard_summary_json", "safety_warnings_count"),
                    _json_array_len("scores_json", "safety_warnings"),
                ),
                _summary_or_scores(
                    _json_field("leaderboard_summary_json", "scenario_results_count"),
                    _json_array_len("scores_json", "scenario_results"),
                ),
                "CASE WHEN COALESCE(run_type, 'tool_eval') != 'tool_eval' THEN scores_json ELSE NULL END",
                "CASE WHEN COALESCE(run_type, 'tool_eval') != 'tool_eval' THEN config_json ELSE NULL END",
            )
        )
        query = "SELECT " + columns + " FROM scenario_runs"  # noqa: S608 — static column expressions
        query += where + " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._read_snapshot() as conn:
            rows = conn.execute(query, params).fetchall()
        summaries: list[dict[str, Any]] = []
        for r in rows:
            summaries.append(
                {
                    "run_id": r[0],
                    "created_at": r[1],
                    "status": r[2],
                    "model": r[3] or r[5] or "unknown",
                    "reviewer_model": r[6],
                    "run_type": r[4],
                    "label": r[10] or r[7],
                    "backend": r[11] or r[8] or "unknown",
                    "scenario_count": r[9] if r[9] is not None else (r[15] or 0),
                    "final_score": r[12],
                    "rating": r[13],
                    "safety_warnings_count": int(r[14] or 0),
                    "scores": _safe_json_loads(r[16]),
                    "config": _safe_json_loads(r[17]),
                }
            )
        return summaries

    def list_leaderboard_summaries(self, limit: int = 500) -> List[dict[str, Any]]:
        """Return completed tool_eval rows with compact persisted leaderboard summaries.

        Reads ``leaderboard_summary_json`` instead of deserializing full
        ``scenario_results`` blobs, falling back lazily to ``scores_json`` if a
        row has a ``NULL`` summary.
        """
        query = (
            "SELECT run_id, created_at, status, model, config_json, metadata_json, "
            "run_type, leaderboard_summary_json, "
            "CASE WHEN leaderboard_summary_json IS NULL THEN scores_json ELSE NULL END "
            "FROM scenario_runs "
            "WHERE run_type = 'tool_eval' AND status = 'completed' "
            "ORDER BY created_at DESC LIMIT ?"
        )
        with self._read_snapshot() as conn:
            rows = conn.execute(query, (limit,)).fetchall()
        summaries: list[dict[str, Any]] = []
        for r in rows:
            summary_raw = r[7]
            if summary_raw is not None:
                scores: dict[str, Any] | None = json.loads(summary_raw)
            elif r[8]:
                scores = build_leaderboard_summary(json.loads(r[8]))
            else:
                scores = None
            summaries.append(
                {
                    "run_id": r[0],
                    "created_at": r[1],
                    "status": r[2],
                    "model": r[3],
                    "config": json.loads(r[4]),
                    "scores": scores,
                    "metadata": json.loads(r[5]) if r[5] else {},
                    "run_type": r[6],
                }
            )
        return summaries

    def leaderboard_freshness(
        self, limit: int = 500
    ) -> tuple[int, str | None, str | None, int, int | None]:
        """Covering-index fingerprint over the completed tool_eval window for cache validation."""
        with self._read_snapshot() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    MAX(created_at),
                    MIN(created_at),
                    COALESCE(SUM(rowid), 0),
                    MAX(rowid)
                FROM (
                    SELECT created_at, rowid
                    FROM scenario_runs
                    WHERE run_type = 'tool_eval' AND status = 'completed'
                    ORDER BY created_at DESC
                    LIMIT ?
                )
                """,
                (limit,),
            ).fetchone()
        return (int(row[0] or 0), row[1], row[2], int(row[3] or 0), row[4])

    def get_latest(
        self,
        model: str | None = None,
        *,
        run_type: str | None = None,
        status: str | None = None,
        include_traces: bool = True,
    ) -> dict | None:
        """Get the most recent run, optionally narrowed by model, run type, and status."""
        conditions, params = _build_equality_filters(model, run_type, status)
        query = "SELECT run_id FROM scenario_runs"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT 1"
        with self._read_snapshot() as conn:
            row = conn.execute(query, params).fetchone()
            return (
                self._get_in_snapshot(conn, str(row[0]), include_traces=include_traces)
                if row
                else None
            )

    def list_summaries(
        self,
        *,
        statuses: Collection[str] | None = None,
        before: str | None = None,
        model: str | None = None,
    ) -> List[dict[str, Any]]:
        """Return identifying fields of every matching run, newest first, without scores."""
        if statuses is not None and not statuses:
            return []
        label = _json_field("metadata_json", "label")
        conditions: list[str] = []
        params: list[Any] = []
        _append_in_filter(conditions, params, "status", statuses)
        if before:
            conditions.append("created_at < ?")
            params.append(before)
        _append_trailing_model_filter(conditions, params, model)
        query = "SELECT run_id, created_at, status, model, run_type, " + label
        query += " FROM scenario_runs"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC, rowid DESC"
        with self._read_snapshot() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "run_id": row[0],
                "created_at": row[1],
                "status": row[2],
                "model": row[3],
                "run_type": row[4],
                "label": row[5],
            }
            for row in rows
        ]

    def list_session(self, session_id: str) -> List[dict[str, Any]]:
        """Return every run tagged with *session_id*, oldest first, without traces."""
        with self._read_snapshot() as conn:
            rows = conn.execute(
                _SELECT_RUNS + " WHERE session_id = ? ORDER BY created_at, rowid",
                (session_id,),
            ).fetchall()
        return [_run_from_row(r) for r in rows]

    def list_session_summaries(
        self, session_id: str, *, exclude_run_id: str | None = None
    ) -> List[dict[str, Any]]:
        """Return lightweight sibling session rows without loading tool_eval blobs or config."""
        where = (
            " WHERE session_id = ? AND run_id != ?"
            if exclude_run_id is not None
            else " WHERE session_id = ?"
        )
        params: tuple[str, ...] = (
            (session_id, exclude_run_id) if exclude_run_id is not None else (session_id,)
        )
        final_score_sql = _summary_or_scores(
            _json_field("leaderboard_summary_json", "final_score"),
            _json_field("scores_json", "final_score"),
        )
        rating_sql = _summary_or_scores(
            _json_field("leaderboard_summary_json", "rating"),
            _json_field("scores_json", "rating"),
        )
        query = (
            "SELECT run_id, run_type, status, created_at, "  # noqa: S608 — static column expressions
            f"CASE WHEN COALESCE(run_type, 'tool_eval') = 'tool_eval' "
            f"THEN {final_score_sql} ELSE NULL END, "
            f"CASE WHEN COALESCE(run_type, 'tool_eval') = 'tool_eval' "
            f"THEN {rating_sql} ELSE NULL END, "
            "CASE WHEN COALESCE(run_type, 'tool_eval') != 'tool_eval' THEN scores_json ELSE NULL END "
            "FROM scenario_runs"
        )
        query += where + " ORDER BY created_at, rowid"
        with self._read_snapshot() as conn:
            rows = conn.execute(query, params).fetchall()
        summaries: list[dict[str, Any]] = []
        for r in rows:
            scores_raw = r[6]
            scores_obj: dict[str, Any] | None = None
            if scores_raw:
                try:
                    parsed = json.loads(scores_raw)
                except (json.JSONDecodeError, TypeError, RecursionError):
                    parsed = None
                if isinstance(parsed, dict):
                    scores_obj = parsed
            summaries.append(
                {
                    "run_id": r[0],
                    "run_type": r[1],
                    "status": r[2],
                    "created_at": r[3],
                    "final_score": r[4],
                    "rating": r[5],
                    "scores": scores_obj,
                }
            )
        return summaries

    def latest_session_id(
        self,
        *,
        model: str | None = None,
        run_types: Collection[str] | None = None,
        statuses: Collection[str] | None = None,
    ) -> str | None:
        """Return the session of the newest run that has one and matches every filter."""
        if (run_types is not None and not run_types) or (statuses is not None and not statuses):
            return None
        conditions = ["session_id IS NOT NULL"]
        params: list[Any] = []
        _append_trailing_model_filter(conditions, params, model)
        _append_in_filter(conditions, params, "run_type", run_types)
        _append_in_filter(conditions, params, "status", statuses)
        query = "SELECT session_id FROM scenario_runs"
        query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT 1"
        with self._read_snapshot() as conn:
            row = conn.execute(query, params).fetchone()
        return str(row[0]) if row else None

    def resolve_session_prefix(self, prefix: str) -> str | None:
        """Resolve a full session id or a unique prefix of it."""
        prefix = prefix.strip().lower()
        if not prefix or any(0xD800 <= ord(ch) <= 0xDFFF for ch in prefix):
            return None
        with self._read_snapshot() as conn:
            if conn.execute(
                "SELECT 1 FROM scenario_runs WHERE session_id = ? LIMIT 1", (prefix,)
            ).fetchone():
                return prefix
            if len(prefix) < SESSION_PREFIX_MIN_LENGTH:
                return None
            upper = _prefix_upper_bound(prefix)
            if upper is not None:
                rows = conn.execute(
                    "SELECT DISTINCT session_id FROM scenario_runs "
                    "WHERE session_id >= ? AND session_id < ? "
                    "ORDER BY session_id LIMIT 3",
                    (prefix, upper),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT DISTINCT session_id FROM scenario_runs "
                    "WHERE session_id >= ? "
                    "ORDER BY session_id LIMIT 3",
                    (prefix,),
                ).fetchall()
            matches = [str(row[0]) for row in rows]
        if len(matches) > 1:
            shown = ", ".join(matches[:2]) + (", ..." if len(matches) > 2 else "")
            raise ValueError(
                f"Session prefix '{prefix}' is ambiguous; it matches {shown}. Use more characters."
            )
        return matches[0] if matches else None

    def get_scenario_results(
        self, run_id: str, *, include_traces: bool = True
    ) -> List[dict[str, Any]] | None:
        """Extract per-scenario results from a stored run."""
        run = self.get(run_id, include_traces=include_traces)
        if not run or not run.get("scores"):
            return None
        return run["scores"].get("scenario_results", [])
