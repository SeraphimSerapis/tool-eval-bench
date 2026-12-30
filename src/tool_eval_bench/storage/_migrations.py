"""SQLite schema creation and forward-only migrations for RunRepository."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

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

_ACCURACY_RUN_TYPES = frozenset({"gsm8k", "mmlu", "mmlu-pro", "ifeval"})
_ACCURACY_SCORE_FIELDS = (
    "correct",
    "prompts_passed",
    "total",
    "errors",
    "accuracy",
    "n_shots",
    "dataset_size",
    "dataset",
)
_KL_OVERALL_SUMMARY_FIELDS = (
    "top1_agreement_rate",
    "mean_kl_lb_nats",
    "mean_kl_lb_is_infinite",
    "p95_kl_lb_nats",
    "p95_kl_lb_is_infinite",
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


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _finite_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if math.isfinite(value) else None


def _nonempty_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _coerce_int(value: Any, default: int) -> int:
    if value is None or value == "" or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(value) else default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "" or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _mean_finite(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [num for row in rows if (num := _finite_number(row.get(key))) is not None]
    return fmean(values) if values else None


def _summarize_perf(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    raw_results = scores.get("results")
    if not isinstance(raw_results, list):
        return
    cells: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in raw_results:
        if not isinstance(row, Mapping):
            continue
        concurrency = max(_coerce_int(row.get("concurrency") or 1, 1), 1)
        depth = _coerce_int(row.get("requested_depth") or row.get("depth") or 0, 0)
        cells[(depth, concurrency)].append(row)
    if not cells:
        return
    keys = sorted(cells)
    single_keys = [key for key in keys if key[1] == 1] or keys
    best_depth, best_concurrency = min(single_keys, key=lambda key: key[0])
    cell_rows = cells[(best_depth, best_concurrency)]
    cold = [row for row in cell_rows if row.get("is_context_prefill")]
    warm = [row for row in cell_rows if not row.get("is_context_prefill")]
    decode_rows = warm or cold
    tg_total = fmean(_coerce_float(row.get("tg_tps")) for row in decode_rows)
    measured = all(_finite_number(row.get("tg_req_tps")) is not None for row in decode_rows)
    tg_request = (
        fmean(_coerce_float(row.get("tg_req_tps")) for row in decode_rows)
        if measured
        else tg_total / best_concurrency
    )
    summary["results"] = [
        {
            "depth": best_depth,
            "concurrency": best_concurrency,
            "tg_tps": tg_total,
            "tg_req_tps": tg_request,
        }
    ]


def _summarize_spec_bench(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    raw_results = scores.get("results")
    if not isinstance(raw_results, list):
        return
    rows = [row for row in raw_results if isinstance(row, Mapping)]
    effective = _mean_finite(rows, "effective_tg_tps") or _mean_finite(rows, "tg_tps")
    if effective is None:
        return
    compact_row: dict[str, Any] = {"effective_tg_tps": effective, "tg_tps": effective}
    acceptance = _mean_finite(rows, "acceptance_rate")
    if acceptance is not None:
        compact_row["acceptance_rate"] = acceptance
    speedup = _mean_finite(rows, "speedup_ratio")
    if speedup is not None:
        compact_row["speedup_ratio"] = speedup
    summary["results"] = [compact_row]


def _summarize_needle(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    raw_cells = scores.get("cells")
    cells = [c for c in raw_cells if isinstance(c, Mapping)] if isinstance(raw_cells, list) else []
    if cells:
        flagged = sum(bool(c.get("error")) for c in cells)
        errors = max(flagged, _finite_int(scores.get("errors")) or 0)
        total = len(cells)
        found = sum(bool(c.get("found")) and not c.get("error") for c in cells)
        if total - errors > 0:
            summary["total"] = total
            summary["retrieved"] = found
            summary["errors"] = errors
        else:
            # Preserve non-empty cells semantics: card_data.needle_summary returns
            # 0.0 (not NaN) when cells are present even if every cell errored.
            summary["cells"] = [
                {"context_tokens": 0, "depth_percent": 0.0, "found": False, "error": True}
            ]
            summary["errors"] = 1
        if "effective_context" in scores:
            summary["effective_context"] = scores["effective_context"]
        return
    for key in ("total", "retrieved", "errors", "accuracy", "effective_context"):
        if key in scores:
            summary[key] = scores[key]


def _summarize_matrix(scores: Mapping[str, Any], summary: dict[str, Any]) -> None:
    raw_cells = scores.get("cells")
    cells = [c for c in raw_cells if isinstance(c, Mapping)] if isinstance(raw_cells, list) else []
    if not cells:
        return
    highlights = scores.get("highlights")
    best_id = highlights.get("best_grade_cell_id") if isinstance(highlights, Mapping) else None
    best_cell = next((c for c in cells if c.get("cell_id") == best_id), None)
    best_score: float | None = None
    if best_cell is not None and isinstance(best_cell.get("metrics"), Mapping):
        best_score = _finite_number(best_cell["metrics"].get("final_score_mean"))
    if best_score is None:
        candidate_scores = [
            score
            for c in cells
            if isinstance(c.get("metrics"), Mapping)
            and (score := _finite_number(c["metrics"].get("final_score_mean"))) is not None
        ]
        if not candidate_scores:
            return
        best_score = max(candidate_scores)
    summary["cells"] = [{"cell_id": "best", "metrics": {"final_score_mean": best_score}}]
    summary["highlights"] = {"best_grade_cell_id": "best"}
    for key in ("completed_cells", "planned_cells"):
        if key in scores:
            summary[key] = scores[key]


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


def _build_mode_summary(
    run_type: str, scores: Mapping[str, Any], config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Build compact summary fields for a non-``tool_eval`` scores mapping."""
    summary: dict[str, Any] = {}
    for key in ("final_score", "rating"):
        if key in scores:
            summary[key] = scores[key]
    raw_warnings = scores.get("safety_warnings")
    if isinstance(raw_warnings, list) and raw_warnings:
        summary["safety_warnings_count"] = len(raw_warnings)
    raw_scenarios = scores.get("scenario_results")
    if isinstance(raw_scenarios, list) and raw_scenarios:
        summary["scenario_results_count"] = len(raw_scenarios)

    if run_type == "perf":
        _summarize_perf(scores, summary)
    elif run_type == "spec-bench":
        _summarize_spec_bench(scores, summary)
    elif run_type == "context-pressure":
        for key in ("breaking_point", "first_degradation"):
            if key in scores:
                summary[key] = scores[key]
    elif run_type == "needle":
        _summarize_needle(scores, summary)
    elif run_type == "kl-drift":
        overall = scores.get("overall_weighted")
        if isinstance(overall, Mapping):
            summary["overall_weighted"] = {
                key: overall[key] for key in _KL_OVERALL_SUMMARY_FIELDS if key in overall
            }
    elif run_type == "matrix":
        _summarize_matrix(scores, summary)
    elif run_type in _ACCURACY_RUN_TYPES:
        for key in _ACCURACY_SCORE_FIELDS:
            if key in scores:
                summary[key] = scores[key]
        if isinstance(config, Mapping):
            if _finite_int(scores.get("n_shots")) is None:
                cfg_shots = _finite_int(config.get("n_shots"))
                if cfg_shots is not None:
                    summary["n_shots"] = cfg_shots
            if run_type == "mmlu-pro" and _nonempty_str(scores.get("dataset")) is None:
                cfg_dataset = _nonempty_str(config.get("dataset"))
                if cfg_dataset is not None:
                    summary["dataset"] = cfg_dataset
    elif "accuracy" in scores:
        summary["accuracy"] = scores["accuracy"]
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
    return _build_mode_summary(run_type, scores, config=config)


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
                    _build_mode_summary(str(row_type), parsed_scores, config=parsed_config)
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
