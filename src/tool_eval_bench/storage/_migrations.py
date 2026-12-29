"""SQLite schema creation and forward-only migrations for RunRepository."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from tool_eval_bench.domain.models import RunStatus

SCHEMA_VERSION = 8
_STATUS_CHECK_SQL = ", ".join(f"'{status.value}'" for status in RunStatus)
_SCENARIO_RUNS_V8_COLUMNS = (
    "run_id",
    "created_at",
    "status",
    "model",
    "config_json",
    "metadata_json",
    "run_type",
    "report_path",
    "session_id",
    "leaderboard_summary_json",
    "scores_json",
)

_LEADERBOARD_SCORE_FIELDS = (
    "final_score",
    "rating",
    "total_points",
    "max_points",
    "completion_rate",
    "total_tokens",
    "token_efficiency",
    "median_turn_ms",
    "deployability",
)


def sanitize_for_json(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so stored JSON stays RFC 8259 valid."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    return value


def json_dumps(value: Any) -> str:
    """Serialize *value* as strict JSON without ``NaN`` or ``Infinity`` tokens."""
    try:
        return json.dumps(value, allow_nan=False)
    except ValueError:
        return json.dumps(sanitize_for_json(value), allow_nan=False)


def has_response_format_fallback(scenario_results: Any) -> bool:
    """Return whether any stored scenario result recorded a response_format fallback."""
    if not isinstance(scenario_results, Sequence) or isinstance(scenario_results, (str, bytes)):
        return False
    for result in scenario_results:
        if not isinstance(result, Mapping):
            continue
        diagnostics = result.get("diagnostics")
        if not isinstance(diagnostics, Mapping):
            continue
        if diagnostics.get("response_format_fallback"):
            return True
        rf_note = diagnostics.get("response_format")
        if isinstance(rf_note, str):
            lowered = rf_note.lower()
            if "fell back" in lowered or "fallback" in lowered or "downgrad" in lowered:
                return True
    return False


def build_leaderboard_summary(scores: Any) -> dict[str, Any] | None:
    """Project a full ``scores`` mapping into compact fields used by leaderboards."""
    if not isinstance(scores, Mapping):
        return None
    summary: dict[str, Any] = {}
    for key in _LEADERBOARD_SCORE_FIELDS:
        if key in scores:
            summary[key] = scores[key]
    if "excluded_scenarios" in scores:
        summary["excluded_scenarios"] = bool(scores["excluded_scenarios"])
    raw_categories = scores.get("category_scores")
    if isinstance(raw_categories, Sequence) and not isinstance(raw_categories, (str, bytes)):
        summary["category_scores"] = [
            {"category": cs["category"], "percent": cs.get("percent", 0)}
            for cs in raw_categories
            if isinstance(cs, Mapping) and "category" in cs
        ]
    raw_warnings = scores.get("safety_warnings")
    summary["safety_warnings_count"] = (
        len(raw_warnings)
        if isinstance(raw_warnings, Sequence) and not isinstance(raw_warnings, (str, bytes))
        else 0
    )
    raw_results = scores.get("scenario_results")
    if isinstance(raw_results, list):
        passes = 0
        partials = 0
        fails = 0
        distinct_ids: set[Any] = set()
        for result in raw_results:
            if not isinstance(result, Mapping):
                continue
            status = result.get("status")
            if status == "pass":
                passes += 1
            elif status == "partial":
                partials += 1
            elif status == "fail":
                fails += 1
            scenario_id = result.get("scenario_id")
            if scenario_id:
                distinct_ids.add(scenario_id)
        summary["passes"] = passes
        summary["partials"] = partials
        summary["fails"] = fails
        summary["completion_count"] = len(distinct_ids)
        summary["scenario_results_count"] = len(raw_results)
        summary["has_response_format_fallback"] = has_response_format_fallback(raw_results)
    else:
        summary["passes"] = 0
        summary["partials"] = 0
        summary["fails"] = 0
        summary["completion_count"] = None
        summary["scenario_results_count"] = 0
        summary["has_response_format_fallback"] = False
    return summary


def serialize_leaderboard_summary(scores: Any) -> str | None:
    """Serialize compact leaderboard summary JSON, or ``None`` if *scores* is not a mapping."""
    summary = build_leaderboard_summary(scores)
    return json_dumps(summary) if summary is not None else None


def add_column(conn: sqlite3.Connection, ddl: str) -> None:
    """Run an ``ADD COLUMN`` migration, tolerating a column that already exists.

    The migration runs under ``BEGIN IMMEDIATE``, so this should not trigger;
    it keeps a racing opener from aborting a run if the lock is ever bypassed.
    """
    try:
        conn.execute(ddl)
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc):
            raise


def _scenario_runs_table_sql(table_name: str, *, with_status_check: bool) -> str:
    """Return DDL for ``scenario_runs`` (or its v8 rebuild staging table)."""
    status_col = (
        f"status TEXT NOT NULL CHECK(status IN ({_STATUS_CHECK_SQL}))"
        if with_status_check
        else "status TEXT NOT NULL"
    )
    return f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
          run_id TEXT PRIMARY KEY,
          created_at TEXT NOT NULL,
          {status_col},
          model TEXT NOT NULL,
          config_json TEXT NOT NULL,
          metadata_json TEXT,
          run_type TEXT NOT NULL DEFAULT 'tool_eval',
          report_path TEXT,
          session_id TEXT,
          leaderboard_summary_json TEXT,
          scores_json TEXT
        )
    """


def _ensure_scenario_runs_indexes(conn: sqlite3.Connection) -> None:
    """Create all ``scenario_runs`` indexes idempotently."""
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scenario_runs_session_id ON scenario_runs(session_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scenario_runs_type_status_created "
        "ON scenario_runs(run_type, status, created_at DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scenario_runs_created_at ON scenario_runs(created_at DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scenario_runs_report_path "
        "ON scenario_runs(report_path) WHERE report_path IS NOT NULL"
    )


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize tables and apply pending schema migrations under write lock."""
    if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= SCHEMA_VERSION:
        return
    with conn:
        # Take the write lock before reading the schema version, so two
        # processes opening an old database at once cannot both decide to
        # run the same ALTER TABLE. The context manager commits.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(_scenario_runs_table_sql("scenario_runs", with_status_check=True))
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        columns = {row[1] for row in conn.execute("PRAGMA table_info(scenario_runs)").fetchall()}
        if version < 1:
            if "run_type" not in columns:
                add_column(
                    conn,
                    "ALTER TABLE scenario_runs ADD COLUMN run_type TEXT NOT NULL DEFAULT 'tool_eval'",
                )
            version = 1
        if version < 2:
            if "report_path" not in columns:
                add_column(conn, "ALTER TABLE scenario_runs ADD COLUMN report_path TEXT")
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
            # Groups every row one CLI invocation wrote, so ``card`` can find
            # them without guessing from timestamps.
            if "session_id" not in columns:
                add_column(conn, "ALTER TABLE scenario_runs ADD COLUMN session_id TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_scenario_runs_session_id "
                "ON scenario_runs(session_id)"
            )
            version = 5
        if version < 6:
            _ensure_scenario_runs_indexes(conn)
            version = 6
        if version < 7:
            if "leaderboard_summary_json" not in columns:
                add_column(
                    conn,
                    "ALTER TABLE scenario_runs ADD COLUMN leaderboard_summary_json TEXT",
                )
            rows = conn.execute(
                "SELECT run_id, scores_json FROM scenario_runs "
                "WHERE run_type = 'tool_eval' "
                "AND status = 'completed' "
                "AND scores_json IS NOT NULL "
                "AND leaderboard_summary_json IS NULL"
            ).fetchall()
            updates: list[tuple[str, str]] = []
            for run_id, scores_raw in rows:
                try:
                    parsed = json.loads(scores_raw)
                except (json.JSONDecodeError, TypeError, RecursionError):
                    continue
                summary_json = serialize_leaderboard_summary(parsed)
                if summary_json is not None:
                    updates.append((summary_json, str(run_id)))
            if updates:
                conn.executemany(
                    "UPDATE scenario_runs SET leaderboard_summary_json = ? WHERE run_id = ?",
                    updates,
                )
            version = 7
        if version < 8:
            # Place large scores_json blobs last so metadata and summary columns
            # stay ahead of SQLite overflow pages on list/query scans.
            ordered_columns = [
                row[1] for row in conn.execute("PRAGMA table_info(scenario_runs)").fetchall()
            ]
            if ordered_columns and ordered_columns[-1] != "scores_json":
                table_sql_row = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='scenario_runs'"
                ).fetchone()
                existing_sql = str(table_sql_row[0] or "") if table_sql_row else ""
                has_status_check = "CHECK" in existing_sql.upper()
                conn.execute("DROP TABLE IF EXISTS scenario_runs_v8")
                conn.execute(
                    _scenario_runs_table_sql("scenario_runs_v8", with_status_check=has_status_check)
                )
                col_list = ", ".join(_SCENARIO_RUNS_V8_COLUMNS)
                conn.execute(
                    f"INSERT INTO scenario_runs_v8(rowid, {col_list}) "  # noqa: S608 — static column list
                    f"SELECT rowid, {col_list} FROM scenario_runs"
                )
                conn.execute("DROP TABLE scenario_runs")
                conn.execute("ALTER TABLE scenario_runs_v8 RENAME TO scenario_runs")
                _ensure_scenario_runs_indexes(conn)
            version = 8
        if version != int(conn.execute("PRAGMA user_version").fetchone()[0]):
            conn.execute(f"PRAGMA user_version = {version}")
