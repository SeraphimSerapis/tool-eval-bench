from __future__ import annotations

import multiprocessing
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import open_repository
from tool_eval_bench.storage import db
from tool_eval_bench.storage._migrations import SCHEMA_VERSION, add_column


def test_old_database_is_migrated_to_current_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE scenario_runs (
              run_id TEXT PRIMARY KEY,
              created_at TEXT NOT NULL,
              status TEXT NOT NULL,
              model TEXT NOT NULL,
              config_json TEXT NOT NULL,
              scores_json TEXT,
              metadata_json TEXT
            )
            """
        )
        conn.execute("PRAGMA user_version = 0")

    repo = open_repository(db_path=str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(scenario_runs)")}
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"run_type", "report_path"} <= columns
    assert {"run_checkpoints", "scenario_traces"} <= tables
    assert version == SCHEMA_VERSION

    repo.upsert_scenario_run(
        {
            "run_id": "migrated",
            "status": "completed",
            "config": {"model": "test"},
            "scores": {},
            "report_path": "runs/migrated.md",
        }
    )
    stored = repo.get("migrated")
    assert stored is not None
    assert stored["report_path"] == "runs/migrated.md"


def _make_pre_v1_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE scenario_runs (run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
            "status TEXT NOT NULL, model TEXT NOT NULL, config_json TEXT NOT NULL, "
            "scores_json TEXT, metadata_json TEXT)"
        )


def _open_after_barrier(paths: tuple[str, ...], barrier: Any, outcomes: Any) -> None:
    from tool_eval_bench.storage.db import RunRepository

    results: list[str] = []
    for path in paths:
        try:
            barrier.wait()
            with RunRepository(path) as repo:
                repo.list()
            results.append("ok")
        except Exception as exc:  # noqa: BLE001 - the parent asserts on the message
            results.append(f"{type(exc).__name__}: {exc}")
    outcomes.put(results)


@pytest.mark.parametrize("legacy", [False, True], ids=["new-file", "pre-v1"])
def test_concurrent_first_open_neither_locks_nor_duplicates_columns(
    tmp_path: Path, legacy: bool
) -> None:
    # Separate spawned processes, because SQLite file locks do not contend
    # between connections the same way inside one process and fork() emits
    # DeprecationWarning in multi-threaded runs. Reuse 4 workers across the
    # 6 per-trial DBs so each open still hits the barrier together without 48
    # interpreter startups.
    ctx = multiprocessing.get_context("spawn")
    db_paths: list[str] = []
    for trial in range(6):
        db_path = tmp_path / f"trial{trial}.sqlite"
        if legacy:
            _make_pre_v1_database(db_path)
        db_paths.append(str(db_path))

    barrier = ctx.Barrier(4, timeout=30)
    outcomes = ctx.Queue()
    workers = [
        ctx.Process(target=_open_after_barrier, args=(tuple(db_paths), barrier, outcomes))
        for _ in range(4)
    ]
    for worker in workers:
        worker.start()
    failures: list[str] = []
    for _ in workers:
        failures.extend(r for r in outcomes.get(timeout=30) if r != "ok")
    for worker in workers:
        worker.join(timeout=30)
        assert worker.exitcode == 0
    assert failures == []


class _LockedThenOk:
    """Stands in for the connection: the WAL pragma fails ``fail_times`` times."""

    def __init__(self, fail_times: int, message: str = "database is locked") -> None:
        self.fail_times = fail_times
        self.message = message
        self.calls = 0

    def execute(self, sql: str) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise sqlite3.OperationalError(self.message)


def test_wal_switch_retries_while_another_process_holds_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "_WAL_RETRY_DELAY_S", 0)
    repo = open_repository(db_path=str(tmp_path / "b.sqlite"))
    real = repo._conn
    fake = _LockedThenOk(fail_times=3)
    repo._conn = fake
    try:
        repo._enable_wal()
    finally:
        repo._conn = real
    assert fake.calls == 4


def test_wal_switch_gives_up_after_the_retry_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "_WAL_RETRY_DELAY_S", 0)
    repo = open_repository(db_path=str(tmp_path / "b.sqlite"))
    real = repo._conn
    fake = _LockedThenOk(fail_times=db._WAL_RETRY_ATTEMPTS)
    repo._conn = fake
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            repo._enable_wal()
    finally:
        repo._conn = real
    assert fake.calls == db._WAL_RETRY_ATTEMPTS


def test_wal_switch_does_not_retry_other_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "_WAL_RETRY_DELAY_S", 0)
    repo = open_repository(db_path=str(tmp_path / "b.sqlite"))
    real = repo._conn
    fake = _LockedThenOk(fail_times=1, message="disk I/O error")
    repo._conn = fake
    try:
        with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
            repo._enable_wal()
    finally:
        repo._conn = real
    assert fake.calls == 1


def test_add_column_tolerates_only_an_existing_column() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (a TEXT)")
        add_column(conn, "ALTER TABLE t ADD COLUMN b TEXT")
        add_column(conn, "ALTER TABLE t ADD COLUMN b TEXT")
        assert [row[1] for row in conn.execute("PRAGMA table_info(t)")] == ["a", "b"]
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            add_column(conn, "ALTER TABLE missing ADD COLUMN c TEXT")
    finally:
        conn.close()


def test_v5_database_migrates_to_v6_and_query_plans_use_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "v5.sqlite"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE scenario_runs (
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
        conn.execute(
            "CREATE TABLE run_checkpoints (run_id TEXT NOT NULL, scenario_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL, PRIMARY KEY (run_id, scenario_id))"
        )
        conn.execute(
            "CREATE TABLE scenario_traces (run_id TEXT NOT NULL, scenario_id TEXT NOT NULL, "
            "raw_log TEXT NOT NULL, PRIMARY KEY (run_id, scenario_id))"
        )
        conn.execute("CREATE INDEX idx_scenario_runs_session_id ON scenario_runs(session_id)")
        conn.execute("PRAGMA user_version = 5")

    repo = open_repository(db_path=str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(scenario_runs)")}
        assert version == SCHEMA_VERSION == 8
        assert {
            "idx_scenario_runs_session_id",
            "idx_scenario_runs_type_status_created",
            "idx_scenario_runs_created_at",
            "idx_scenario_runs_report_path",
        } <= indexes

        def _plan(sql: str, params: tuple[Any, ...] = ()) -> str:
            rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
            return " | ".join(str(row[-1]) for row in rows)

        assert "idx_scenario_runs_type_status_created" in _plan(
            "SELECT run_id FROM scenario_runs "
            "WHERE run_type = ? AND status = ? ORDER BY created_at DESC LIMIT 1",
            ("tool_eval", "completed"),
        )
        assert "idx_scenario_runs_created_at" in _plan(
            "SELECT run_id FROM scenario_runs ORDER BY created_at DESC LIMIT 20"
        )
        assert "idx_scenario_runs_report_path" in _plan(
            "SELECT 1 FROM scenario_runs WHERE report_path = ? LIMIT 1",
            ("runs/2026/11/report.md",),
        )
        assert "idx_scenario_runs_session_id" in _plan(
            "SELECT DISTINCT session_id FROM scenario_runs "
            "WHERE session_id >= ? AND session_id < ? ORDER BY session_id LIMIT 3",
            ("abcdef", "abcdeg"),
        )

    # Verify get_latest, get_many, and bounded resolve_session_prefix edge cases.
    repo.upsert_scenario_run(
        {
            "run_id": "r1",
            "status": "completed",
            "config": {"model": "m"},
            "scores": {
                "final_score": 80,
                "scenario_results": [{"scenario_id": "TC-01", "raw_log": "trace-1"}],
            },
            "metadata": {"session_id": "abcdef0011"},
            "report_path": "runs/2026/11/r1.md",
        }
    )
    repo.upsert_scenario_run(
        {
            "run_id": "r2",
            "status": "completed",
            "config": {"model": "m"},
            "scores": {
                "final_score": 90,
                "scenario_results": [{"scenario_id": "TC-01", "raw_log": "trace-2"}],
            },
            "metadata": {"session_id": "\U0010ffff" * 7 + "a"},
        }
    )
    repo.upsert_scenario_run(
        {
            "run_id": "r3",
            "status": "completed",
            "config": {"model": "m"},
            "scores": {"final_score": 70},
            "metadata": {"session_id": "abcde\ud7ff12"},
        }
    )

    latest = repo.get_latest(run_type="tool_eval", status="completed")
    assert latest is not None and latest["run_id"] == "r3"
    assert repo.get_latest(model="nonexistent") is None

    batch_no_traces = repo.get_many(["r1", "r2", "missing", "r1"], include_traces=False)
    assert set(batch_no_traces) == {"r1", "r2"}
    assert "raw_log" not in batch_no_traces["r1"]["scores"]["scenario_results"][0]

    batch_with_traces = repo.get_many(["r1", "r2"], include_traces=True)
    assert batch_with_traces["r1"]["scores"]["scenario_results"][0]["raw_log"] == "trace-1"
    assert batch_with_traces["r2"]["scores"]["scenario_results"][0]["raw_log"] == "trace-2"
    assert repo.get_many([]) == {}

    # Bounded range seek covers ordinary prefixes, max codepoint, and U+D7FF boundary.
    assert repo.resolve_session_prefix("abcdef") == "abcdef0011"
    assert repo.resolve_session_prefix("\U0010ffff" * 6) == "\U0010ffff" * 7 + "a"
    assert repo.resolve_session_prefix("abcde\ud7ff") == "abcde\ud7ff12"
    assert db._prefix_upper_bound("abc\U0010ffff") == "abd"  # noqa: SLF001
    assert db._prefix_upper_bound("\U0010ffff" * 6) is None  # noqa: SLF001
    assert db._prefix_upper_bound("abc\ud7ff") == "abc\ue000"  # noqa: SLF001


def test_new_db_enforces_status_check_constraint_while_legacy_migration_stays_lossless(
    tmp_path: Path,
) -> None:
    fresh_path = tmp_path / "fresh.sqlite"
    with open_repository(db_path=str(fresh_path)):
        pass
    with closing(sqlite3.connect(fresh_path)) as conn, conn:
        for valid_status in ("running", "completed", "interrupted", "failed"):
            conn.execute(
                "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json) "
                "VALUES(?, '2026-01-01T00:00:00+00:00', ?, 'm', '{}')",
                (f"ok-{valid_status}", valid_status),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json) "
                "VALUES('bad', '2026-01-01T00:00:00+00:00', 'cancelled', 'm', '{}')"
            )

    legacy_path = tmp_path / "legacy_status.sqlite"
    with closing(sqlite3.connect(legacy_path)) as conn, conn:
        conn.execute(
            "CREATE TABLE scenario_runs (run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
            "status TEXT NOT NULL, model TEXT NOT NULL, config_json TEXT NOT NULL, "
            "scores_json TEXT, metadata_json TEXT)"
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json) "
            "VALUES('legacy-row', '2026-01-01T00:00:00+00:00', 'cancelled', 'm', '{}')"
        )
        conn.execute("PRAGMA user_version = 0")

    with open_repository(db_path=str(legacy_path)) as repo:
        migrated = repo.get("legacy-row")
        assert migrated is not None
        assert migrated["status"] == "cancelled"


def _make_v6_database(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE scenario_runs (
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
        conn.execute(
            "CREATE TABLE run_checkpoints (run_id TEXT NOT NULL, scenario_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL, PRIMARY KEY (run_id, scenario_id))"
        )
        conn.execute(
            "CREATE TABLE scenario_traces (run_id TEXT NOT NULL, scenario_id TEXT NOT NULL, "
            "raw_log TEXT NOT NULL, PRIMARY KEY (run_id, scenario_id))"
        )
        conn.execute("CREATE INDEX idx_scenario_runs_session_id ON scenario_runs(session_id)")
        conn.execute(
            "CREATE INDEX idx_scenario_runs_type_status_created "
            "ON scenario_runs(run_type, status, created_at DESC)"
        )
        conn.execute("CREATE INDEX idx_scenario_runs_created_at ON scenario_runs(created_at DESC)")
        conn.execute(
            "CREATE INDEX idx_scenario_runs_report_path "
            "ON scenario_runs(report_path) WHERE report_path IS NOT NULL"
        )
        conn.execute("PRAGMA user_version = 6")


def test_v6_database_migrates_to_v7_backfills_idempotently_and_freshness_uses_covering_index(
    tmp_path: Path,
) -> None:
    import json

    db_path = tmp_path / "v6.sqlite"
    _make_v6_database(db_path)
    rich_scores = {
        "final_score": 84.5,
        "rating": "★★★★ Good",
        "total_points": 5,
        "max_points": 6,
        "completion_rate": 100.0,
        "excluded_scenarios": [],
        "category_scores": [
            {"category": "A", "label": "Selection", "percent": 100.0},
            {"category": "B", "percent": 50.0},
            "ignored-non-dict",
        ],
        "safety_warnings": ["warn-1"],
        "total_tokens": 12000,
        "token_efficiency": 1.25,
        "median_turn_ms": 140.0,
        "deployability": 88,
        "scenario_results": [
            "non-dict-entry",
            {"scenario_id": "TC-01", "status": "pass", "diagnostics": {"response_format": "ok"}},
            {
                "scenario_id": "TC-02",
                "status": "partial",
                "diagnostics": {"response_format": "Downgraded from json_schema"},
            },
            {"scenario_id": "TC-03", "status": "fail", "diagnostics": "not-a-dict"},
            {"scenario_id": "", "status": "other"},
        ],
    }
    no_results_scores = {"final_score": 70.0, "rating": "Adequate"}
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
            "VALUES(?, ?, 'completed', 'org/m1', ?, ?, ?, 'tool_eval')",
            (
                "r-rich",
                "2026-06-01T10:00:00+00:00",
                json.dumps({"backend": "vllm", "scenario_count": 3}),
                json.dumps(rich_scores),
                json.dumps({"engine_name": "vllm"}),
            ),
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
            "VALUES(?, ?, 'completed', 'org/m2', ?, ?, '{}', 'tool_eval')",
            (
                "r-no-results",
                "2026-06-01T11:00:00+00:00",
                json.dumps({"backend": "vllm", "scenario_count": 1}),
                json.dumps(no_results_scores),
            ),
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
            "VALUES('r-corrupt', '2026-06-01T12:00:00+00:00', 'completed', 'm', '{}', '{bad', '{}', 'tool_eval')"
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
            "VALUES('r-list-json', '2026-06-01T12:30:00+00:00', 'completed', 'm', '{}', '[]', '{}', 'tool_eval')"
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
            "VALUES('r-plugin', '2026-06-01T13:00:00+00:00', 'completed', 'm', '{}', '{\"final_score\": 90}', '{}', 'mmlu')"
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) "
            "VALUES('r-interrupted', '2026-06-01T14:00:00+00:00', 'interrupted', 'm', '{}', '{\"final_score\": 90}', '{}', 'tool_eval')"
        )

    repo = open_repository(db_path=str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        columns = {row[1] for row in conn.execute("PRAGMA table_info(scenario_runs)")}
        assert version == SCHEMA_VERSION == 8
        assert "leaderboard_summary_json" in columns
        by_id = dict(
            conn.execute("SELECT run_id, leaderboard_summary_json FROM scenario_runs").fetchall()
        )
        rich_summary = json.loads(by_id["r-rich"])
        assert rich_summary == {
            "final_score": 84.5,
            "rating": "★★★★ Good",
            "total_points": 5,
            "max_points": 6,
            "completion_rate": 100.0,
            "excluded_scenarios": False,
            "category_scores": [
                {"category": "A", "percent": 100.0},
                {"category": "B", "percent": 50.0},
            ],
            "safety_warnings_count": 1,
            "total_tokens": 12000,
            "token_efficiency": 1.25,
            "median_turn_ms": 140.0,
            "deployability": 88,
            "passes": 1,
            "partials": 1,
            "fails": 1,
            "completion_count": 3,
            "scenario_results_count": 5,
            "has_response_format_fallback": True,
        }
        assert "scenario_results" not in rich_summary
        assert json.loads(by_id["r-no-results"])["completion_count"] is None
        assert by_id["r-corrupt"] is None
        assert by_id["r-list-json"] is None
        assert by_id["r-plugin"] is None
        assert by_id["r-interrupted"] is None

        # Verify leaderboard_freshness() uses COVERING INDEX with zero table lookups.
        plan_rows = conn.execute(
            """
            EXPLAIN QUERY PLAN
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
            (500,),
        ).fetchall()
        plan_text = " | ".join(str(row[-1]) for row in plan_rows)
        assert "COVERING INDEX idx_scenario_runs_type_status_created" in plan_text
        assert "TABLE scenario_runs" not in plan_text

        # Re-running migration v7 (simulated by dropping user_version back to 6) is idempotent.
        with conn:
            conn.execute(
                "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type, leaderboard_summary_json) "
                "VALUES('r-late', '2026-06-01T15:00:00+00:00', 'completed', 'm', '{}', '{\"final_score\": 91, \"scenario_results\": []}', '{}', 'tool_eval', NULL)"
            )
            conn.execute("PRAGMA user_version = 6")

    repo.close()
    repo2 = open_repository(db_path=str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 8
        late_summary = conn.execute(
            "SELECT leaderboard_summary_json FROM scenario_runs WHERE run_id = 'r-late'"
        ).fetchone()[0]
        assert json.loads(late_summary)["final_score"] == 91
    repo2.close()


def test_leaderboard_freshness_invalidates_on_mid_window_delete_and_force_downgrade(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "freshness.sqlite"
    repo = open_repository(db_path=str(db_path))
    assert repo.leaderboard_freshness(limit=5) == (0, None, None, 0, None)

    for idx in range(8):
        repo.upsert_scenario_run(
            {
                "run_id": f"r-{idx:02d}",
                "status": "completed",
                "config": {"model": f"m-{idx}", "scenario_count": 1},
                "scores": {
                    "final_score": 50 + idx,
                    "scenario_results": [{"scenario_id": "TC-01", "status": "pass"}],
                },
                "metadata": {},
            }
        )
    # Assign strictly increasing timestamps so the top-5 window is deterministic: r-07..r-03.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        for idx in range(8):
            conn.execute(
                "UPDATE scenario_runs SET created_at = ? WHERE run_id = ?",
                (f"2026-06-01T00:00:{idx:02d}+00:00", f"r-{idx:02d}"),
            )

    f0 = repo.leaderboard_freshness(limit=5)
    assert f0[0] == 5
    assert f0[1] == "2026-06-01T00:00:07+00:00"
    assert f0[2] == "2026-06-01T00:00:03+00:00"

    # Deleting a mid-window row (r-05) keeps COUNT=5, MAX(created_at), and MAX(rowid)
    # identical, yet MIN(created_at) and SUM(rowid) must change.
    repo.delete_runs(["r-05"])
    f1 = repo.leaderboard_freshness(limit=5)
    assert f1[0] == f0[0] == 5
    assert f1[1] == f0[1]
    assert f1[4] == f0[4]
    assert f1[2] == "2026-06-01T00:00:02+00:00"
    assert f1[3] != f0[3]
    assert f1 != f0

    # Force-downgrading another mid-window row (r-04) also keeps COUNT, MAX(created_at),
    # and MAX(rowid) identical while shifting MIN(created_at) and SUM(rowid).
    r4 = repo.get("r-04", include_traces=False)
    assert r4 is not None
    repo.upsert_scenario_run({**r4, "status": "failed"}, force=True)
    f2 = repo.leaderboard_freshness(limit=5)
    assert f2[0] == f1[0] == 5
    assert f2[1] == f1[1]
    assert f2[4] == f1[4]
    assert f2[2] == "2026-06-01T00:00:01+00:00"
    assert f2[3] != f1[3]
    assert f2 != f1
    repo.close()


def test_list_leaderboard_summaries_parity_lazy_fallback_and_claim_run_coherence(
    tmp_path: Path,
) -> None:
    import json

    from tool_eval_bench.application.leaderboard import (
        extract_leaderboard_rows,
        format_leaderboard_export,
    )

    db_path = tmp_path / "parity.sqlite"
    repo = open_repository(db_path=str(db_path))

    runs_to_store = [
        {
            "run_id": "run-modern",
            "status": "completed",
            "config": {"model": "org/a", "backend": "vllm", "scenario_count": 2},
            "scores": {
                "final_score": 92.5,
                "rating": "★★★★★ Excellent",
                "total_points": 4,
                "max_points": 4,
                "completion_rate": 100.0,
                "excluded_scenarios": [],
                "category_scores": [{"category": "A", "percent": 100.0}],
                "safety_warnings": ["cap"],
                "total_tokens": 5000,
                "token_efficiency": float("nan"),
                "median_turn_ms": 110.0,
                "deployability": 90,
                "scenario_results": [
                    {
                        "scenario_id": "TC-01",
                        "status": "pass",
                        "diagnostics": {"response_format_fallback": True},
                    },
                    {"scenario_id": "TC-02", "status": "partial"},
                ],
            },
            "metadata": {"engine_name": "vllm", "tool_version": "1.0.0"},
        },
        {
            "run_id": "run-withheld",
            "status": "completed",
            "config": {"model": "org/b", "backend": "vllm", "scenario_count": 1},
            "scores": {
                "final_score": None,
                "rating": "Withheld",
                "scenario_results": [{"scenario_id": "TC-01", "status": "fail"}],
            },
            "metadata": {},
        },
        {
            "run_id": "run-incomplete",
            "status": "completed",
            "config": {"model": "org/c", "backend": "vllm", "scenario_count": 2},
            "scores": {
                "final_score": 50.0,
                "completion_rate": 50.0,
                "excluded_scenarios": ["TC-02"],
                "scenario_results": [{"scenario_id": "TC-01", "status": "pass"}],
            },
            "metadata": {},
        },
    ]
    for run in runs_to_store:
        repo.upsert_scenario_run(run)

    # Insert two rows directly via SQL with leaderboard_summary_json = NULL to cover
    # lazy fallback (with scores_json and with NULL scores_json).
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type, leaderboard_summary_json) "
            "VALUES('run-lazy', '2026-06-02T00:00:00+00:00', 'completed', 'org/lazy', ?, ?, '{}', 'tool_eval', NULL)",
            (
                json.dumps({"model": "org/lazy", "backend": "sglang", "scenario_count": 2}),
                json.dumps(
                    {
                        "final_score": 81.0,
                        "rating": "★★★★ Good",
                        "total_points": 3,
                        "max_points": 4,
                        "category_scores": [{"category": "A", "percent": 80.0}],
                        "safety_warnings": [],
                        "scenario_results": [
                            {"scenario_id": "TC-01", "status": "pass"},
                            {"scenario_id": "TC-02", "status": "fail"},
                        ],
                    }
                ),
            ),
        )
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type, leaderboard_summary_json) "
            "VALUES('run-null-scores', '2026-06-02T00:01:00+00:00', 'completed', 'org/null', ?, NULL, '{}', 'tool_eval', NULL)",
            (json.dumps({"model": "org/null", "backend": "vllm", "scenario_count": 1}),),
        )

    summary_runs = repo.list_leaderboard_summaries(limit=500)
    full_runs = repo.list(limit=500, run_type="tool_eval", status="completed")
    assert all("scenario_results" not in (r.get("scores") or {}) for r in summary_runs)

    summary_rows = extract_leaderboard_rows(summary_runs)
    full_rows = extract_leaderboard_rows(full_runs)
    assert summary_rows == full_rows
    for fmt in ("csv", "json"):
        assert format_leaderboard_export(summary_rows, fmt) == format_leaderboard_export(
            full_rows, fmt
        )

    # Verify claim_run preserves leaderboard_summary_json alongside existing artifacts
    # and replaces it coherently for empty non-completed rows.
    repo.upsert_scenario_run(
        {
            "run_id": "run-partial-artifact",
            "status": "interrupted",
            "config": {"model": "org/old", "scenario_count": 2},
            "scores": {
                "final_score": 55.0,
                "scenario_results": [{"scenario_id": "TC-01", "status": "pass"}],
            },
            "metadata": {},
        }
    )
    repo.claim_run(
        {
            "run_id": "run-partial-artifact",
            "config": {"model": "org/new", "scenario_count": 2},
            "scores": {},
            "metadata": {},
        }
    )
    repo.upsert_scenario_run(
        {
            "run_id": "run-empty-interrupted",
            "status": "interrupted",
            "config": {"model": "org/old"},
            "scores": {},
            "metadata": {},
        }
    )
    repo.claim_run(
        {
            "run_id": "run-empty-interrupted",
            "config": {"model": "org/new"},
            "scores": {"final_score": 12.0},
            "metadata": {},
        }
    )
    with closing(sqlite3.connect(db_path)) as conn:
        preserved = json.loads(
            conn.execute(
                "SELECT leaderboard_summary_json FROM scenario_runs WHERE run_id = 'run-partial-artifact'"
            ).fetchone()[0]
        )
        replaced = json.loads(
            conn.execute(
                "SELECT leaderboard_summary_json FROM scenario_runs WHERE run_id = 'run-empty-interrupted'"
            ).fetchone()[0]
        )
    assert preserved["final_score"] == 55.0
    assert preserved["passes"] == 1
    assert replaced["final_score"] == 12.0
    repo.close()


def _make_v7_database(path: Path, *, with_status_check: bool) -> None:
    status_col = (
        "status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'interrupted', 'failed'))"
        if with_status_check
        else "status TEXT NOT NULL"
    )
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            f"""
            CREATE TABLE scenario_runs (
              run_id TEXT PRIMARY KEY,
              created_at TEXT NOT NULL,
              {status_col},
              model TEXT NOT NULL,
              config_json TEXT NOT NULL,
              scores_json TEXT,
              metadata_json TEXT,
              run_type TEXT NOT NULL DEFAULT 'tool_eval',
              report_path TEXT,
              session_id TEXT,
              leaderboard_summary_json TEXT
            )
            """
        )
        conn.execute(
            "CREATE TABLE run_checkpoints (run_id TEXT NOT NULL, scenario_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, result_json TEXT NOT NULL, PRIMARY KEY (run_id, scenario_id))"
        )
        conn.execute(
            "CREATE TABLE scenario_traces (run_id TEXT NOT NULL, scenario_id TEXT NOT NULL, "
            "raw_log TEXT NOT NULL, PRIMARY KEY (run_id, scenario_id))"
        )
        conn.execute("CREATE INDEX idx_scenario_runs_session_id ON scenario_runs(session_id)")
        conn.execute(
            "CREATE INDEX idx_scenario_runs_type_status_created "
            "ON scenario_runs(run_type, status, created_at DESC)"
        )
        conn.execute("CREATE INDEX idx_scenario_runs_created_at ON scenario_runs(created_at DESC)")
        conn.execute(
            "CREATE INDEX idx_scenario_runs_report_path "
            "ON scenario_runs(report_path) WHERE report_path IS NOT NULL"
        )
        conn.execute("PRAGMA user_version = 7")


@pytest.mark.parametrize("with_status_check", [True, False], ids=["with-check", "legacy-no-check"])
def test_v7_database_migrates_to_v8_reorders_scores_last_and_preserves_rowid_and_indexes(
    tmp_path: Path, with_status_check: bool
) -> None:
    import json

    db_path = tmp_path / f"v7-check-{with_status_check}.sqlite"
    _make_v7_database(db_path, with_status_check=with_status_check)
    status_value = "completed" if with_status_check else "cancelled"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO scenario_runs(rowid, run_id, created_at, status, model, config_json, "
            "scores_json, metadata_json, run_type, report_path, session_id, leaderboard_summary_json) "
            "VALUES(42, 'r-keep', '2026-07-01T00:00:00+00:00', ?, 'm', ?, ?, '{}', 'tool_eval', "
            "'runs/2026/07/r-keep.md', 'sess-v8', ?)",
            (
                status_value,
                json.dumps({"backend": "vllm"}),
                json.dumps({"final_score": 11.0, "rating": "Old"}),
                json.dumps(
                    {
                        "final_score": 88.5,
                        "rating": "Great",
                        "safety_warnings_count": 2,
                        "scenario_results_count": 5,
                    }
                ),
            ),
        )

    repo = open_repository(db_path=str(db_path))
    with closing(sqlite3.connect(db_path)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        ordered_cols = [row[1] for row in conn.execute("PRAGMA table_info(scenario_runs)")]
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(scenario_runs)")}
        row = conn.execute(
            "SELECT rowid, status FROM scenario_runs WHERE run_id='r-keep'"
        ).fetchone()
        assert version == SCHEMA_VERSION == 8
        assert ordered_cols[-1] == "scores_json"
        assert ordered_cols == [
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
        ]
        assert {
            "idx_scenario_runs_session_id",
            "idx_scenario_runs_type_status_created",
            "idx_scenario_runs_created_at",
            "idx_scenario_runs_report_path",
        } <= indexes
        assert row == (42, status_value)

        if with_status_check:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json) "
                    "VALUES('bad-status', '2026-07-02T00:00:00+00:00', 'cancelled', 'm', '{}')"
                )
        else:
            conn.execute(
                "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json) "
                "VALUES('legacy-cancelled', '2026-07-02T00:00:00+00:00', 'cancelled', 'm', '{}')"
            )

        # Dropping user_version back to 7 on an already-reordered table is a safe no-op.
        with conn:
            conn.execute("PRAGMA user_version = 7")
    repo.close()

    with open_repository(db_path=str(db_path)):
        with closing(sqlite3.connect(db_path)) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 8
            assert (
                conn.execute("SELECT rowid FROM scenario_runs WHERE run_id='r-keep'").fetchone()[0]
                == 42
            )


def test_web_and_session_summaries_prefer_leaderboard_summary_without_coalescing_null(
    tmp_path: Path,
) -> None:
    import json

    db_path = tmp_path / "projections.sqlite"
    repo = open_repository(db_path=str(db_path))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        rows = [
            (
                "r-summary",
                "2026-08-01T10:00:00+00:00",
                "completed",
                "m1",
                json.dumps({"backend": "vllm"}),
                "{}",
                "tool_eval",
                "sess-proj",
                json.dumps(
                    {
                        "final_score": 82.0,
                        "rating": "Strong",
                        "safety_warnings_count": 3,
                        "scenario_results_count": 7,
                    }
                ),
                "{corrupt-scores",
            ),
            (
                "r-withheld",
                "2026-08-01T11:00:00+00:00",
                "completed",
                "m2",
                json.dumps({"backend": "vllm"}),
                "{}",
                "tool_eval",
                "sess-proj",
                json.dumps(
                    {
                        "final_score": None,
                        "rating": "Withheld",
                        "safety_warnings_count": 0,
                        "scenario_results_count": 2,
                    }
                ),
                json.dumps(
                    {
                        "final_score": 99.0,
                        "rating": "ShouldNotLeak",
                        "safety_warnings": ["w1"],
                        "scenario_results": [{}, {}, {}, {}],
                    }
                ),
            ),
            (
                "r-legacy-null",
                "2026-08-01T12:00:00+00:00",
                "completed",
                "m3",
                json.dumps({"backend": "vllm"}),
                "{}",
                "tool_eval",
                "sess-proj",
                None,
                json.dumps(
                    {
                        "final_score": 64.5,
                        "rating": "Fair",
                        "safety_warnings": ["w1", "w2"],
                        "scenario_results": [{}, {}, {}],
                    }
                ),
            ),
            (
                "r-corrupt-summary",
                "2026-08-01T13:00:00+00:00",
                "completed",
                "m4",
                json.dumps({"backend": "vllm"}),
                "{}",
                "tool_eval",
                "sess-proj",
                "{bad-summary",
                json.dumps({"final_score": 77.0, "rating": "Ignored"}),
            ),
        ]
        conn.executemany(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, "
            "metadata_json, run_type, session_id, leaderboard_summary_json, scores_json) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    web_by_id = {row["run_id"]: row for row in repo.list_web_summaries(limit=10)}
    assert web_by_id["r-summary"]["final_score"] == 82.0
    assert web_by_id["r-summary"]["rating"] == "Strong"
    assert web_by_id["r-summary"]["safety_warnings_count"] == 3
    assert web_by_id["r-summary"]["scenario_count"] == 7

    assert web_by_id["r-withheld"]["final_score"] is None
    assert web_by_id["r-withheld"]["rating"] == "Withheld"
    assert web_by_id["r-withheld"]["safety_warnings_count"] == 0
    assert web_by_id["r-withheld"]["scenario_count"] == 2

    assert web_by_id["r-legacy-null"]["final_score"] == 64.5
    assert web_by_id["r-legacy-null"]["rating"] == "Fair"
    assert web_by_id["r-legacy-null"]["safety_warnings_count"] == 2
    assert web_by_id["r-legacy-null"]["scenario_count"] == 3

    assert web_by_id["r-corrupt-summary"]["final_score"] is None
    assert web_by_id["r-corrupt-summary"]["rating"] is None
    assert web_by_id["r-corrupt-summary"]["safety_warnings_count"] == 0
    assert web_by_id["r-corrupt-summary"]["scenario_count"] == 0

    sess_by_id = {row["run_id"]: row for row in repo.list_session_summaries("sess-proj")}
    assert (sess_by_id["r-summary"]["final_score"], sess_by_id["r-summary"]["rating"]) == (
        82.0,
        "Strong",
    )
    assert (sess_by_id["r-withheld"]["final_score"], sess_by_id["r-withheld"]["rating"]) == (
        None,
        "Withheld",
    )
    assert (
        sess_by_id["r-legacy-null"]["final_score"],
        sess_by_id["r-legacy-null"]["rating"],
    ) == (64.5, "Fair")
    assert (
        sess_by_id["r-corrupt-summary"]["final_score"],
        sess_by_id["r-corrupt-summary"]["rating"],
    ) == (None, None)
    repo.close()
