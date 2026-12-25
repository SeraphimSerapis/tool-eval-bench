"""SQLite schema creation and forward-only migrations for RunRepository."""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 6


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


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize tables and apply pending schema migrations under write lock."""
    if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= SCHEMA_VERSION:
        return
    with conn:
        # Take the write lock before reading the schema version, so two
        # processes opening an old database at once cannot both decide to
        # run the same ALTER TABLE. The context manager commits.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scenario_runs (
              run_id TEXT PRIMARY KEY,
              created_at TEXT NOT NULL,
              status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'interrupted', 'failed')),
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
