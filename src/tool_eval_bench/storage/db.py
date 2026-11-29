"""SQLite persistence for benchmark runs."""

from __future__ import annotations

import asyncio
import json
import logging
import math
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

_SCHEMA_VERSION = 6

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


# The CLI invocation's session id, for rows whose metadata carries none. A run
# whose RunContext could not be built stores no metadata, and would otherwise
# drop out of its session, so a bare ``card`` would pick the previous session.
# Unset outside a CLI invocation, so the Python API stores no session.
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


def _sanitize_for_json(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so stored JSON stays RFC 8259 valid.

    SQLite's ``json_valid()`` rejects ``NaN`` and ``Infinity`` tokens, which
    would silently blank out ``_json_field`` search predicates on the whole blob.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def _json_dumps(value: Any) -> str:
    """Serialize *value* as strict JSON without ``NaN`` or ``Infinity`` tokens."""
    try:
        return json.dumps(value, allow_nan=False)
    except ValueError:
        return json.dumps(_sanitize_for_json(value), allow_nan=False)


def _split_traces(scores: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Return *scores* with per-scenario traces removed, plus the traces.

    The caller's dict is left untouched — it is also handed to the report writer
    and returned to the CLI, both of which still expect full traces.
    """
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
            traces[str(scenario_id)] = str(raw_log)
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


def _add_column(conn: sqlite3.Connection, ddl: str) -> None:
    """Run an ``ADD COLUMN`` migration, tolerating a column that already exists.

    The migration runs under ``BEGIN IMMEDIATE``, so this should not trigger;
    it keeps a racing opener from aborting a run if the lock is ever bypassed.
    """
    try:
        conn.execute(ddl)
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc):
            raise


#: Shortest session prefix ``resolve_session_prefix`` accepts.  Session ids are
#: 32 hex characters, so six already leave 16 million possibilities.
SESSION_PREFIX_MIN_LENGTH = 6

# SQLite limits bound parameters per statement (999 on older builds).
_SQLITE_IN_CHUNK_SIZE = 500


def _prefix_upper_bound(prefix: str) -> str | None:
    """Smallest UTF-8-encodable string strictly above every string with *prefix*.

    Returns ``None`` when every character in *prefix* is the maximum Unicode
    scalar value (``U+10FFFF``), in which case ``session_id >= prefix`` alone
    is exact.
    """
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
    """Handles SQLite persistence for scenario-based benchmark runs.

    Keeps a single persistent connection for the repository's lifetime,
    avoiding per-operation connection overhead.  Call ``close()`` explicitly
    when done, or rely on ``__del__`` for cleanup.
    """

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = Path(db_path or _default_db_path())
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # ``check_same_thread=False`` lets ``acheckpoint_scenario_result`` run a
        # write on a worker thread instead of stalling the event loop.  That is
        # only safe while access stays serialised, which ``_write_lock`` and the
        # single-worker executor below guarantee.
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            self.db_path, check_same_thread=False
        )
        self._write_lock = threading.RLock()
        self._close_lock = threading.RLock()
        self._writer: ThreadPoolExecutor | None = None
        self._closed = False
        try:
            self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
            # WAL mode: crash-safe and allows concurrent reads during active runs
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
        """Switch to WAL, retrying while another process holds the lock.

        SQLite does not apply the busy handler to a journal-mode change, so
        several processes opening a new database at once get an immediate
        "database is locked" from all but one.  WAL persists once set, so this
        only matters on the first open.
        """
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
            with self._write_lock:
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

    def __enter__(self) -> "RunRepository":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # safety net
        try:
            self.close()
        except (sqlite3.Error, AttributeError):
            logging.getLogger(__name__).debug("Error closing DB connection in __del__")

    def _init_db(self) -> None:
        conn = self._require_conn()
        if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= _SCHEMA_VERSION:
            return
        with conn:
            # Take the write lock before reading the schema version, so two
            # processes opening an old database at once cannot both decide to
            # run the same ALTER TABLE.  The context manager commits.
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scenario_runs (
                  run_id TEXT PRIMARY KEY,
                  created_at TEXT NOT NULL,
                  status TEXT NOT NULL,
                  model TEXT NOT NULL,
                  config_json TEXT NOT NULL,
                  scores_json TEXT,
                  metadata_json TEXT,
                  run_type TEXT NOT NULL DEFAULT 'tool_eval',
                  report_path TEXT,
                  session_id TEXT
                )
                """
            )
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(scenario_runs)").fetchall()
            }
            if version < 1:
                if "run_type" not in columns:
                    _add_column(
                        conn,
                        "ALTER TABLE scenario_runs ADD COLUMN run_type TEXT NOT NULL DEFAULT 'tool_eval'",
                    )
                version = 1
            if version < 2:
                if "report_path" not in columns:
                    _add_column(conn, "ALTER TABLE scenario_runs ADD COLUMN report_path TEXT")
                version = 2
            if version < 3:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS run_checkpoints (
                      run_id TEXT NOT NULL,
                      scenario_id TEXT NOT NULL,
                      created_at TEXT NOT NULL,
                      result_json TEXT NOT NULL,
                      PRIMARY KEY (run_id, scenario_id)
                    )
                    """
                )
                version = 3
            if version < 4:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scenario_traces (
                      run_id TEXT NOT NULL,
                      scenario_id TEXT NOT NULL,
                      raw_log TEXT NOT NULL,
                      PRIMARY KEY (run_id, scenario_id)
                    )
                    """
                )
                version = 4
            if version < 5:
                # Groups every row one CLI invocation wrote, so ``card`` can
                # find them without guessing from timestamps. Older rows stay
                # NULL: they predate the grouping and cannot be reconstructed.
                if "session_id" not in columns:
                    _add_column(conn, "ALTER TABLE scenario_runs ADD COLUMN session_id TEXT")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scenario_runs_session_id "
                    "ON scenario_runs(session_id)"
                )
                version = 5
            if version < 6:
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scenario_runs_type_status_created "
                    "ON scenario_runs(run_type, status, created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scenario_runs_created_at "
                    "ON scenario_runs(created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_scenario_runs_report_path "
                    "ON scenario_runs(report_path) WHERE report_path IS NOT NULL"
                )
                version = 6
            if version != int(conn.execute("PRAGMA user_version").fetchone()[0]):
                conn.execute(f"PRAGMA user_version = {version}")

    def _prepare_run_row(
        self, run_data: dict[str, Any], *, status_override: str | None = None
    ) -> tuple[tuple[Any, ...], dict[str, str], bool, bool]:
        """Build the column tuple and externalized traces for a run write."""
        raw_config = run_data.get("config")
        config_dict = raw_config if isinstance(raw_config, dict) else {}
        raw_scores = run_data.get("scores")
        scores_is_null = "scores" in run_data and raw_scores is None
        has_scenario_results = isinstance(raw_scores, dict) and "scenario_results" in raw_scores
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
        status = (
            status_override if status_override is not None else run_data.get("status", "completed")
        )
        row = (
            run_data["run_id"],
            now,
            status,
            str(model_name),
            _json_dumps(config_dict),
            scores_json,
            metadata_json,
            run_data.get("run_type", "tool_eval"),
            run_data.get("report_path"),
            session_id,
        )
        return row, traces, scores_is_null, has_scenario_results

    def upsert_scenario_run(self, run_data: dict[str, Any]) -> None:
        """Persist a scenario-based benchmark run.

        Uses INSERT ... ON CONFLICT DO UPDATE so that resumed runs can update
        their original row.  New runs should generally produce unique IDs
        (microsecond timestamp + random nonce) so collisions don't occur.

        Traces are stored in ``scenario_traces`` rather than inside
        ``scores_json``: they dominate the blob (a 69-scenario run's traces run
        to megabytes) and every ``list()`` for ``history`` or ``leaderboard``
        would otherwise deserialize all of them just to read a score.

        ``session_id`` is read from ``run_data["metadata"]`` rather than passed
        separately: every persist path already stores ``RunContext.to_dict()``
        there, so each one is tagged without its own plumbing.  When the
        metadata has none, the enclosing ``invocation_session`` supplies it.  A
        blank id is stored as NULL.  A write with neither keeps the stored id,
        so resuming a CLI run through the Python API, which sets no session,
        does not drop the run out of its session.
        """
        row_values, traces, scores_is_null, has_scenario_results = self._prepare_run_row(run_data)
        run_id = row_values[0]
        status = row_values[2]
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO scenario_runs(
                        run_id, created_at, status, model, config_json,
                        scores_json, metadata_json, run_type, report_path, session_id
                    )
                    VALUES(?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id) DO UPDATE SET
                      created_at=excluded.created_at,
                      status=excluded.status,
                      model=excluded.model,
                      config_json=excluded.config_json,
                      scores_json=excluded.scores_json,
                      metadata_json=excluded.metadata_json,
                      run_type=excluded.run_type,
                      report_path=excluded.report_path,
                      session_id=COALESCE(excluded.session_id, scenario_runs.session_id)
                    """,
                    row_values,
                )
                if not scores_is_null and has_scenario_results:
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
                if status == "completed":
                    conn.execute("DELETE FROM run_checkpoints WHERE run_id=?", (run_id,))

    def claim_run(self, run_data: dict[str, Any], *, allow_running: bool = False) -> None:
        """Atomically claim *run_id* in ``running`` state for execution or resume.

        Guards status transitions under ``BEGIN IMMEDIATE`` so concurrent
        openers cannot claim the same row, refuses to overwrite ``completed``
        (or ``running`` unless *allow_running* is true), and preserves prior
        non-empty ``scores_json`` and ``report_path`` on resume.
        """
        run_id = str(run_data["run_id"])
        row_values, _, _, _ = self._prepare_run_row(run_data, status_override="running")
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT status, scores_json, report_path FROM scenario_runs WHERE run_id=?",
                    (run_id,),
                ).fetchone()
                if existing is not None:
                    existing_status = existing[0]
                    if existing_status == "completed":
                        raise ValueError(
                            f"Run {run_id} is already completed and its results are immutable."
                        )
                    if existing_status == "running" and not allow_running:
                        raise ValueError(f"Run {run_id} is already running in another process.")
                conn.execute(
                    """
                    INSERT INTO scenario_runs(
                        run_id, created_at, status, model, config_json,
                        scores_json, metadata_json, run_type, report_path, session_id
                    )
                    VALUES(?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id) DO UPDATE SET
                      created_at=excluded.created_at,
                      status='running',
                      model=excluded.model,
                      config_json=excluded.config_json,
                      scores_json=CASE
                        WHEN scenario_runs.scores_json IS NOT NULL
                          AND scenario_runs.scores_json != ''
                          AND scenario_runs.scores_json != '{}'
                        THEN scenario_runs.scores_json
                        ELSE excluded.scores_json
                      END,
                      metadata_json=excluded.metadata_json,
                      run_type=excluded.run_type,
                      report_path=COALESCE(scenario_runs.report_path, excluded.report_path),
                      session_id=COALESCE(excluded.session_id, scenario_runs.session_id)
                    """,
                    row_values,
                )

    def mark_run_status(self, run_id: str, status: str) -> None:
        """Update only the status of an existing run row.

        Used to flip a checkpointed run to ``interrupted`` without rewriting
        scores that were never computed. A committed ``completed`` row is
        immutable and is never reverted to ``interrupted``.
        """
        with self._write_lock:
            with self._require_conn() as conn:
                if status == "interrupted":
                    conn.execute(
                        "UPDATE scenario_runs SET status=? WHERE run_id=? AND status != 'completed'",
                        (status, run_id),
                    )
                else:
                    conn.execute(
                        "UPDATE scenario_runs SET status=? WHERE run_id=?", (status, run_id)
                    )

    def checkpoint_scenario_result(self, run_id: str, result: dict[str, Any]) -> None:
        """Durably record one finished scenario mid-run.

        Idempotent per (run_id, scenario_id) so a re-run of the same scenario
        within a trial overwrites rather than duplicates.
        """
        scenario_id = result.get("scenario_id")
        if not scenario_id:
            return
        # Held across the write because the async path runs this on a worker
        # thread while the main thread may also be using the connection.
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
        """Checkpoint a result without blocking the event loop.

        ``checkpoint_scenario_result`` is a synchronous INSERT that fsyncs.  At
        ``--parallel 1`` that is invisible, but with several scenarios in flight
        it stalls every pending HTTP request for the duration of the commit, and
        a contended write can hold the loop for the full busy timeout.  The work
        runs on one dedicated thread, so writes stay ordered.
        """
        loop = asyncio.get_running_loop()
        with self._write_lock:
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
                results.append(json.loads(payload))
            except json.JSONDecodeError:
                logging.getLogger(__name__).warning(
                    "Discarding corrupt checkpoint in run %s", run_id
                )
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
        """Delete runs with their traces and checkpoints, in one transaction.

        Returns one row per run that existed, in the order given. The tables
        have no foreign keys, so every table is cleared by hand; an id with no
        run row still loses any orphaned traces or checkpoints. ``report_shared``
        is true when a run that survives the delete stores the same report path,
        so the caller can leave that file in place.

        When *allow_running* is false, refuses with
        :class:`ActiveRunDeletionError` before modifying any row if any target
        run currently has ``status = 'running'``.
        """
        unique_ids = list(dict.fromkeys(run_ids))
        if not unique_ids:
            return []
        removed: list[tuple[str, str | None]] = []
        with self._write_lock:
            with self._require_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if not allow_running:
                    running_set: set[str] = set()
                    for offset in range(0, len(unique_ids), _SQLITE_IN_CHUNK_SIZE):
                        chunk = unique_ids[offset : offset + _SQLITE_IN_CHUNK_SIZE]
                        placeholders = ", ".join("?" * len(chunk))
                        query = "SELECT run_id FROM scenario_runs"
                        query += f" WHERE run_id IN ({placeholders}) AND status = 'running'"
                        running_rows = conn.execute(query, chunk).fetchall()
                        running_set.update(str(r[0]) for r in running_rows)
                    if running_set:
                        ordered_running = [rid for rid in unique_ids if rid in running_set]
                        raise ActiveRunDeletionError(ordered_running)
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
        """Retrieve a single run by ID, with traces rehydrated by default.

        Resume and comparison need the traces; pass ``include_traces=False`` to
        skip the second query when only scores are wanted.
        """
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
            for offset in range(0, len(unique_ids), _SQLITE_IN_CHUNK_SIZE):
                chunk = unique_ids[offset : offset + _SQLITE_IN_CHUNK_SIZE]
                placeholders = ", ".join("?" * len(chunk))
                query = f"{_SELECT_RUNS} WHERE run_id IN ({placeholders})"
                rows = conn.execute(query, chunk).fetchall()
                for row in rows:
                    runs[str(row[0])] = _run_from_row(row)
            if include_traces and runs:
                found_ids = list(runs)
                traces_by_run: dict[str, dict[str, str]] = {}
                for offset in range(0, len(found_ids), _SQLITE_IN_CHUNK_SIZE):
                    chunk = found_ids[offset : offset + _SQLITE_IN_CHUNK_SIZE]
                    placeholders = ", ".join("?" * len(chunk))
                    trace_query = "SELECT run_id, scenario_id, raw_log FROM scenario_traces"
                    trace_query += f" WHERE run_id IN ({placeholders})"
                    trace_rows = conn.execute(trace_query, chunk).fetchall()
                    for rid, scenario_id, raw_log in trace_rows:
                        traces_by_run.setdefault(str(rid), {})[str(scenario_id)] = str(raw_log)
                for rid, traces in traces_by_run.items():
                    runs[rid]["scores"] = _merge_traces(runs[rid]["scores"], traces)
        return runs

    def list(
        self,
        limit: int = 20,
        model: str | None = None,
        *,
        run_type: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> List[dict[str, Any]]:
        """List recent runs, optionally filtered by model, run type, status, and search text.

        ``search`` is a case-insensitive substring match on the run id, model,
        run label, and backend, applied before ``limit``.

        Scenario results come back without ``raw_log``; listing is used by
        ``history``, ``leaderboard``, and ``export``, none of which read traces.
        Use ``get()`` when a full run is needed.
        """
        query = _SELECT_RUNS
        conditions: list[str] = []
        params: list[str | int] = []
        for column, value in (("model", model), ("run_type", run_type), ("status", status)):
            if value:
                conditions.append(f"{column} = ?")
                params.append(value)
        if search:
            # instr() rather than LIKE, so % and _ in the search text match literally.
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
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._read_snapshot() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_run_from_row(r) for r in rows]

    def get_latest(
        self,
        model: str | None = None,
        *,
        run_type: str | None = None,
        status: str | None = None,
    ) -> dict | None:
        """Get the most recent run, optionally narrowed by model, run type, and status."""
        query = "SELECT run_id FROM scenario_runs"
        conditions: list[str] = []
        params: list[str] = []
        for column, value in (("model", model), ("run_type", run_type), ("status", status)):
            if value:
                conditions.append(f"{column} = ?")
                params.append(value)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT 1"
        with self._read_snapshot() as conn:
            row = conn.execute(query, params).fetchone()
            if not row:
                return None
            return self._get_in_snapshot(conn, str(row[0]))

    def list_summaries(
        self,
        *,
        statuses: Collection[str] | None = None,
        before: str | None = None,
        model: str | None = None,
    ) -> List[dict[str, Any]]:
        """Return identifying fields of every matching run, newest first, without scores.

        ``before`` is an ISO date or timestamp; a run matches when its stored
        UTC ``created_at`` sorts before it, so ``2026-10-01`` keeps that whole
        day.  ``model`` matches as in :meth:`latest_session_id`.  ``None`` skips
        a filter and an empty ``statuses`` matches nothing.  There is no limit:
        a bulk delete must see every match, not the newest page of them.
        """
        if statuses is not None and not statuses:
            return []
        label = _json_field("metadata_json", "label")
        query = "SELECT run_id, created_at, status, model, run_type, " + label
        query += " FROM scenario_runs WHERE 1=1"
        params: list[str] = []
        if statuses is not None:
            ordered = sorted(set(statuses))
            query += f" AND status IN ({', '.join('?' * len(ordered))})"
            params.extend(ordered)
        if before:
            query += " AND created_at < ?"
            params.append(before)
        if model:
            query += " AND (model = ? OR substr(model, -length(?) - 1) = '/' || ?)"
            params.extend((model, model, model))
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
        """Return every run tagged with *session_id*, oldest first, without traces.

        Each dict has the ``get()`` shape, ``session_id`` included.  Rows that
        share a timestamp keep insertion order, so a session's runs read in the
        order the invocation wrote them.
        """
        with self._read_snapshot() as conn:
            rows = conn.execute(
                _SELECT_RUNS + " WHERE session_id = ? ORDER BY created_at, rowid",
                (session_id,),
            ).fetchall()
        return [_run_from_row(r) for r in rows]

    def latest_session_id(
        self,
        *,
        model: str | None = None,
        run_types: Collection[str] | None = None,
        statuses: Collection[str] | None = None,
    ) -> str | None:
        """Return the session of the newest run that has one and matches every filter.

        A session qualifies when at least one of its rows matches all given
        filters; the newest such row decides which session wins.  ``model``
        matches the stored ``model`` column exactly, or as its trailing path
        segments: ``Qwen3-32B`` matches ``Qwen/Qwen3-32B`` and
        ``/models/Qwen3-32B`` but not ``MyQwen3-32B``.  Both comparisons are
        case-sensitive.  ``None`` skips a filter, and an empty collection
        matches nothing.  Rows written before schema v5 have no session id and
        are skipped.
        """
        if (run_types is not None and not run_types) or (statuses is not None and not statuses):
            return None
        query = "SELECT session_id FROM scenario_runs WHERE session_id IS NOT NULL"
        params: list[str] = []
        if model:
            # substr rather than LIKE: LIKE folds ASCII case and would need
            # its wildcards escaped in the model name.
            query += " AND (model = ? OR substr(model, -length(?) - 1) = '/' || ?)"
            params.extend((model, model, model))
        for column, values in (("run_type", run_types), ("status", statuses)):
            if values is not None:
                ordered = sorted(set(values))
                query += f" AND {column} IN ({', '.join('?' * len(ordered))})"
                params.extend(ordered)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT 1"
        with self._read_snapshot() as conn:
            row = conn.execute(query, params).fetchone()
        return str(row[0]) if row else None

    def resolve_session_prefix(self, prefix: str) -> str | None:
        """Resolve a full session id or a unique prefix of it.

        The input is stripped and lowercased first: the CLI's ids are lowercase
        hex, and a prefix copied from a terminal may carry spaces.  An exact id
        always resolves.  Otherwise the prefix needs at least
        ``SESSION_PREFIX_MIN_LENGTH`` characters, so a short typo cannot pick a
        session at random.  Returns ``None`` when nothing matches.

        Raises:
            ValueError: when the prefix matches more than one session.
        """
        prefix = prefix.strip().lower()
        if not prefix:
            return None
        with self._read_snapshot() as conn:
            if conn.execute(
                "SELECT 1 FROM scenario_runs WHERE session_id = ? LIMIT 1", (prefix,)
            ).fetchone():
                return prefix
            if len(prefix) < SESSION_PREFIX_MIN_LENGTH:
                return None
            # Bounded range seek on idx_scenario_runs_session_id avoids both
            # LIKE wildcard escaping and full-index substr() scans.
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
        """Extract per-scenario results from a stored run.

        Traces are rehydrated by default.  A 69-scenario run's traces come to
        megabytes, so callers that only read scores (the run diff, for one)
        should pass ``include_traces=False`` and skip both the second query and
        the merge that rebuilds every result dict.
        """
        run = self.get(run_id, include_traces=include_traces)
        if not run or not run.get("scores"):
            return None
        return run["scores"].get("scenario_results", [])
