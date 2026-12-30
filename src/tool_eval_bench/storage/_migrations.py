"""SQLite schema creation and forward-only migrations for RunRepository."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from tool_eval_bench.domain.mode_summaries import build_mode_summary
from tool_eval_bench.domain.models import RunStatus
from tool_eval_bench.domain.scenarios import has_response_format_fallback

SCHEMA_VERSION = 9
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

_LEVEL_TRACE_PREFIX = "level:"


def utf8_safe(text: str) -> str:
    """Replace lone UTF-16 surrogates so SQLite UTF-8 binding never raises."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _level_trace_key(level_idx: int, scenario_id: str) -> str:
    return f"{_LEVEL_TRACE_PREFIX}{level_idx}:{scenario_id}"


def split_traces(scores: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Return *scores* with top-level and context-pressure traces removed, plus the traces."""
    traces: dict[str, str] = {}
    updated: dict[str, Any] | None = None

    results = scores.get("scenario_results")
    if isinstance(results, list):
        stripped: list[Any] = []
        for result in results:
            if not isinstance(result, dict):
                stripped.append(result)
                continue
            scenario_id = result.get("scenario_id")
            raw_log = result.get("raw_log")
            if scenario_id and raw_log:
                traces[utf8_safe(str(scenario_id))] = utf8_safe(str(raw_log))
                result = {k: v for k, v in result.items() if k != "raw_log"}
            stripped.append(result)
        updated = {**scores, "scenario_results": stripped}

    levels = scores.get("level_results")
    if isinstance(levels, list):
        stripped_levels: list[Any] = []
        any_level_changed = False
        for level_idx, level in enumerate(levels):
            if not isinstance(level, dict):
                stripped_levels.append(level)
                continue
            level_results = level.get("scenario_results")
            if not isinstance(level_results, list):
                stripped_levels.append(level)
                continue
            stripped_level_results: list[Any] = []
            level_changed = False
            for result in level_results:
                if not isinstance(result, dict):
                    stripped_level_results.append(result)
                    continue
                scenario_id = result.get("scenario_id")
                raw_log = result.get("raw_log")
                if scenario_id and raw_log:
                    key = _level_trace_key(level_idx, utf8_safe(str(scenario_id)))
                    if key not in traces:
                        traces[key] = utf8_safe(str(raw_log))
                        result = {k: v for k, v in result.items() if k != "raw_log"}
                        level_changed = True
                stripped_level_results.append(result)
            if level_changed:
                any_level_changed = True
                stripped_levels.append({**level, "scenario_results": stripped_level_results})
            else:
                stripped_levels.append(level)
        if any_level_changed:
            updated = {
                **(updated if updated is not None else scores),
                "level_results": stripped_levels,
            }

    return (updated if updated is not None else scores), traces


def merge_traces(scores: dict[str, Any] | None, traces: dict[str, str]) -> dict[str, Any] | None:
    """Put externalized top-level and context-pressure traces back on their scenario results."""
    if not scores or not traces:
        return scores
    updated: dict[str, Any] | None = None

    results = scores.get("scenario_results")
    if isinstance(results, list):
        merged = [
            {**r, "raw_log": traces.get(str(r.get("scenario_id")), r.get("raw_log", ""))}
            if isinstance(r, dict)
            else r
            for r in results
        ]
        updated = {**scores, "scenario_results": merged}

    levels = scores.get("level_results")
    if isinstance(levels, list):
        merged_levels: list[Any] = []
        any_level_changed = False
        for level_idx, level in enumerate(levels):
            if not isinstance(level, dict):
                merged_levels.append(level)
                continue
            level_results = level.get("scenario_results")
            if not isinstance(level_results, list):
                merged_levels.append(level)
                continue
            merged_level_results: list[Any] = []
            level_changed = False
            for r in level_results:
                if isinstance(r, dict) and "raw_log" not in r:
                    sid = r.get("scenario_id")
                    key = _level_trace_key(level_idx, utf8_safe(str(sid))) if sid else ""
                    if key and key in traces:
                        merged_level_results.append({**r, "raw_log": traces[key]})
                        level_changed = True
                        continue
                merged_level_results.append(r)
            if level_changed:
                any_level_changed = True
                merged_levels.append({**level, "scenario_results": merged_level_results})
            else:
                merged_levels.append(level)
        if any_level_changed:
            updated = {
                **(updated if updated is not None else scores),
                "level_results": merged_levels,
            }

    return updated if updated is not None else scores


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


def build_run_summary(
    run_type: str, scores: Any, *, config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Project *scores* into compact summary fields for any run type.

    ``tool_eval`` delegates to :func:`build_leaderboard_summary`. Non-``tool_eval``
    modes keep only the tiny scalar/aggregated fields needed by web list and
    session sibling summaries so summary queries never read full ``scores_json``
    overflow blobs.
    """
    if not isinstance(scores, Mapping):
        return None
    if run_type == "tool_eval":
        return build_leaderboard_summary(scores)
    return build_mode_summary(run_type, scores, config=config)


def serialize_leaderboard_summary(scores: Any) -> str | None:
    """Serialize compact leaderboard summary JSON, or ``None`` if *scores* is not a mapping."""
    summary = build_leaderboard_summary(scores)
    return json_dumps(summary) if summary is not None else None


def serialize_run_summary(
    run_type: str, scores: Any, *, config: Mapping[str, Any] | None = None
) -> str | None:
    """Serialize compact run summary JSON for *run_type*, or ``None`` if *scores* is not a mapping."""
    summary = build_run_summary(run_type, scores, config=config)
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


def safe_json_loads(raw: Any) -> dict[str, Any] | None:
    """Decode *raw* into a dict, returning None on malformed or non-object JSON."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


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
        if version < 9:
            # Backfill compact summaries for non-tool_eval rows and externalize
            # nested context-pressure traces so summary queries never read
            # scores_json overflow pages.
            mode_rows = conn.execute(
                "SELECT run_id, run_type, config_json, scores_json FROM scenario_runs "
                "WHERE COALESCE(run_type, 'tool_eval') != 'tool_eval' "
                "AND scores_json IS NOT NULL "
                "AND leaderboard_summary_json IS NULL"
            ).fetchall()
            summary_only_updates: list[tuple[str, str]] = []
            summary_and_scores_updates: list[tuple[str, str, str]] = []
            trace_rows: list[tuple[str, str, str]] = []
            for run_id, row_type, config_raw, scores_raw in mode_rows:
                parsed_scores = safe_json_loads(scores_raw)
                if parsed_scores is None:
                    continue
                parsed_config = safe_json_loads(config_raw)
                summary_json = json_dumps(
                    build_mode_summary(str(row_type), parsed_scores, config=parsed_config)
                )
                stripped_scores, nested_traces = split_traces(parsed_scores)
                if nested_traces:
                    for scenario_key, raw_log in nested_traces.items():
                        trace_rows.append((str(run_id), scenario_key, raw_log))
                    summary_and_scores_updates.append(
                        (summary_json, json_dumps(stripped_scores), str(run_id))
                    )
                else:
                    summary_only_updates.append((summary_json, str(run_id)))
            if trace_rows:
                conn.executemany(
                    """
                    INSERT INTO scenario_traces(run_id, scenario_id, raw_log)
                    VALUES(?,?,?)
                    ON CONFLICT(run_id, scenario_id) DO UPDATE SET raw_log=excluded.raw_log
                    """,
                    trace_rows,
                )
            if summary_and_scores_updates:
                conn.executemany(
                    "UPDATE scenario_runs SET leaderboard_summary_json = ?, scores_json = ? "
                    "WHERE run_id = ?",
                    summary_and_scores_updates,
                )
            if summary_only_updates:
                conn.executemany(
                    "UPDATE scenario_runs SET leaderboard_summary_json = ? WHERE run_id = ?",
                    summary_only_updates,
                )
            version = 9
        if version != int(conn.execute("PRAGMA user_version").fetchone()[0]):
            conn.execute(f"PRAGMA user_version = {version}")
