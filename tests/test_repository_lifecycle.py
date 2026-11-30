"""The CLI history paths must not leak their SQLite connection.

`RunRepository` holds a connection for its lifetime.  Three `cli/history.py`
entry points used to construct one and rely on `__del__`, which is
non-deterministic and, under WAL, can strand `-wal` and `-shm` files.  These
tests pin the close to the code path rather than to garbage collection.
"""

from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from tests.conftest import open_repository
from tool_eval_bench.cli import history


def _console() -> Console:
    """A console that renders and discards, without leaking a file handle."""
    return Console(file=StringIO(), width=100)


def test_print_history_closes_the_repository_when_there_are_no_runs() -> None:
    repo = MagicMock()
    repo.list.return_value = []

    with patch("tool_eval_bench.storage.db.RunRepository", return_value=repo):
        history.print_history(_console())

    repo.close.assert_called_once()


def test_print_diff_closes_the_repository_when_the_run_is_missing() -> None:
    repo = MagicMock()
    repo.get_latest.return_value = None

    with patch("tool_eval_bench.storage.db.RunRepository", return_value=repo):
        history.print_diff(_console(), [], "latest")

    repo.close.assert_called_once()


def test_compare_runs_closes_the_repository_when_it_exits_on_a_missing_run() -> None:
    """`compare_runs` calls `sys.exit(1)` here, which used to skip the close."""
    repo = MagicMock()
    repo.get.return_value = None
    repo.get_latest.return_value = None

    with patch("tool_eval_bench.storage.db.RunRepository", return_value=repo):
        with pytest.raises(SystemExit):
            history.compare_runs(_console(), "missing-a", "missing-b")

    repo.close.assert_called_once()


def test_init_closes_connection_when_wal_setup_fails(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    from tool_eval_bench.storage import db as db_mod

    closed = {"count": 0}
    real_connect = sqlite3.connect

    class SpyConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, *args, **kwargs):
            return self._inner.execute(*args, **kwargs)

        def close(self) -> None:
            closed["count"] += 1
            self._inner.close()

    created: list[SpyConnection] = []

    def spy_connect(path, **kwargs):
        spy = SpyConnection(real_connect(path, **kwargs))
        created.append(spy)
        return spy

    monkeypatch.setattr(db_mod.sqlite3, "connect", spy_connect)
    monkeypatch.setattr(
        db_mod.RunRepository,
        "_enable_wal",
        lambda self: (_ for _ in ()).throw(sqlite3.OperationalError("wal locked")),
    )

    with pytest.raises(sqlite3.OperationalError, match="wal locked"):
        db_mod.RunRepository(str(tmp_path / "fail.sqlite"))

    assert created and closed["count"] >= 1
    with pytest.raises(sqlite3.ProgrammingError):
        created[0]._inner.execute("SELECT 1")


def test_close_still_closes_connection_when_writer_shutdown_fails(tmp_path) -> None:
    import sqlite3

    from tool_eval_bench.storage.db import RunRepository

    repo = RunRepository(str(tmp_path / "writer-fail.sqlite"))
    conn = repo._conn
    assert conn is not None
    failing_writer = MagicMock()
    failing_writer.shutdown.side_effect = RuntimeError("shutdown failed")
    repo._writer = failing_writer

    with pytest.raises(RuntimeError, match="shutdown failed"):
        repo.close()

    assert repo._writer is None
    assert repo._conn is None
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        repo.get("missing")


def test_persist_run_closes_repository_on_exit(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    from tool_eval_bench.application import run_queries
    from tool_eval_bench.storage.db import RunRepository

    opened: list[tuple[RunRepository, sqlite3.Connection | None]] = []

    def make_repo() -> RunRepository:
        repo = RunRepository(str(tmp_path / "persist.sqlite"))
        opened.append((repo, repo._conn))
        return repo

    monkeypatch.setattr(run_queries, "_repository", make_repo)

    run_queries.persist_run(
        {"run_id": "r-close", "status": "completed", "config": {"model": "m"}, "scores": {}}
    )

    assert len(opened) == 1
    repo, conn = opened[0]
    assert repo._conn is None
    assert conn is not None
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_context_manager_closes_connection_on_exit(tmp_path) -> None:
    import sqlite3

    from tool_eval_bench.storage.db import RunRepository

    db_path = tmp_path / "ctx.sqlite"
    with RunRepository(str(db_path)) as repo:
        assert db_path.exists()
        conn = repo._conn

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


class TestRunRepositoryExtended:
    def test_get_nonexistent(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        assert repo.get("no_such_id") is None
        repo.close()

    def test_get_latest_empty(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        assert repo.get_latest() is None
        repo.close()

    def test_get_latest_with_data(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        repo.upsert_scenario_run(
            {"run_id": "r1", "config": {"model": "m"}, "scores": {}, "metadata": {}}
        )
        latest = repo.get_latest()
        assert latest is not None and latest["run_id"] == "r1"
        repo.close()

    def test_get_latest_filtered_by_model(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        repo.upsert_scenario_run(
            {"run_id": "r1", "config": {"model": "a"}, "scores": {}, "metadata": {}}
        )
        repo.upsert_scenario_run(
            {"run_id": "r2", "config": {"model": "b"}, "scores": {}, "metadata": {}}
        )
        assert repo.get_latest(model="a")["run_id"] == "r1"
        assert repo.get_latest(model="c") is None
        repo.close()

    def test_get_scenario_results(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        repo.upsert_scenario_run(
            {
                "run_id": "r1",
                "config": {"model": "m"},
                "scores": {"scenario_results": [{"id": "TC-01", "status": "pass"}]},
                "metadata": {},
            }
        )
        results = repo.get_scenario_results("r1")
        assert results is not None and len(results) == 1
        repo.close()

    def test_get_scenario_results_missing(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        assert repo.get_scenario_results("missing") is None
        repo.close()

    def test_get_scenario_results_no_scores(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        repo.upsert_scenario_run({"run_id": "r1", "config": {"model": "m"}, "metadata": {}})
        assert repo.get_scenario_results("r1") is None
        repo.close()

    def test_upsert_updates_existing(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        repo.upsert_scenario_run(
            {"run_id": "r1", "config": {"model": "m"}, "scores": {"v": 1}, "metadata": {}}
        )
        repo.upsert_scenario_run(
            {"run_id": "r1", "config": {"model": "m"}, "scores": {"v": 2}, "metadata": {}}
        )
        assert repo.get("r1")["scores"]["v"] == 2
        repo.close()

    def test_list_filter_by_model(self, tmp_path):
        repo = open_repository(db_path=str(tmp_path / "test.sqlite"))
        repo.upsert_scenario_run(
            {"run_id": "r1", "config": {"model": "a"}, "scores": {}, "metadata": {}}
        )
        repo.upsert_scenario_run(
            {"run_id": "r2", "config": {"model": "b"}, "scores": {}, "metadata": {}}
        )
        assert len(repo.list(model="a")) == 1
        repo.close()

    def test_del_safety_net(self, tmp_path, recwarn: pytest.WarningsRecorder) -> None:
        import gc
        import sqlite3

        from tool_eval_bench.storage.db import RunRepository

        def open_unclosed() -> sqlite3.Connection:
            repo = RunRepository(str(tmp_path / "test.sqlite"))
            return repo._conn

        conn = open_unclosed()
        gc.collect()
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

        bad_path = tmp_path / "dir.sqlite"
        bad_path.mkdir()
        with pytest.raises(sqlite3.OperationalError):
            RunRepository(str(bad_path))
        gc.collect()
        assert [
            w for w in recwarn if issubclass(w.category, pytest.PytestUnraisableExceptionWarning)
        ] == []


def test_wal_retry_budget_matches_busy_timeout() -> None:
    from tool_eval_bench.storage import db as db_mod

    assert db_mod._WAL_RETRY_ATTEMPTS * db_mod._WAL_RETRY_DELAY_S == pytest.approx(
        db_mod._BUSY_TIMEOUT_MS / 1000.0
    )


def test_operations_after_close_fail_fast_with_programming_error(tmp_path) -> None:
    import sqlite3

    from tool_eval_bench.storage.db import RunRepository

    repo = RunRepository(str(tmp_path / "closed.sqlite"))
    repo.close()

    with pytest.raises(sqlite3.ProgrammingError):
        repo.upsert_scenario_run({"run_id": "r1", "config": {}, "scores": {}})
    with pytest.raises(sqlite3.ProgrammingError):
        repo.checkpoint_scenario_result("r1", {"scenario_id": "TC-01"})


def test_completed_run_status_cannot_be_downgraded_via_mark_or_upsert(tmp_path) -> None:
    repo = open_repository(db_path=str(tmp_path / "immutable.sqlite"))
    try:
        repo.upsert_scenario_run(
            {
                "run_id": "done-1",
                "status": "completed",
                "config": {"model": "m"},
                "scores": {
                    "final_score": 90,
                    "scenario_results": [
                        {"scenario_id": "TC-01", "status": "pass", "raw_log": "trace-keep"}
                    ],
                },
                "metadata": {},
            }
        )
        for bad_status in ("interrupted", "failed", "running", "cancelled"):
            repo.mark_run_status("done-1", bad_status)
            assert repo.get("done-1", include_traces=False)["status"] == "completed"

            with pytest.raises(ValueError, match="already completed"):
                repo.upsert_scenario_run(
                    {
                        "run_id": "done-1",
                        "status": bad_status,
                        "config": {"model": "m"},
                        "scores": {"final_score": 0, "scenario_results": []},
                        "metadata": {},
                    }
                )
            preserved = repo.get("done-1", include_traces=True)
            assert preserved["status"] == "completed"
            assert preserved["scores"]["scenario_results"][0]["raw_log"] == "trace-keep"

        # Explicit completed -> completed and force=True remain supported.
        repo.upsert_scenario_run(
            {
                "run_id": "done-1",
                "status": "completed",
                "config": {"model": "m"},
                "scores": {"final_score": 95, "scenario_results": []},
                "metadata": {},
            }
        )
        assert repo.get("done-1", include_traces=False)["scores"]["final_score"] == 95
        repo.upsert_scenario_run(
            {
                "run_id": "done-1",
                "status": "failed",
                "config": {"model": "m"},
                "scores": {"final_score": 0, "scenario_results": []},
                "metadata": {},
            },
            force=True,
        )
        assert repo.get("done-1", include_traces=False)["status"] == "failed"
    finally:
        repo.close()
