"""Checkpointing, crash recovery, async offload, and trace externalization."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.conftest import open_repository
from tool_eval_bench.application import run_queries
from tool_eval_bench.application import service as service_module
from tool_eval_bench.application.resume import prior_results_for_resume
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli.dispatch import _resume_result_requires_rerun
from tool_eval_bench.domain.models import (
    RUN_STATUS_COMPLETED,
    RUN_STATUS_INTERRUPTED,
    RUN_STATUS_RUNNING,
)
from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.runner.orchestrator import score_results
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.storage.reports import MarkdownReporter


@pytest.fixture
def repo(tmp_path: Path):
    r = open_repository(db_path=str(tmp_path / "bench.sqlite"))
    yield r
    r.close()


def _scenario(sid: str = "TC-01") -> ScenarioDefinition:
    return ScenarioDefinition(
        id=sid,
        title=sid,
        category=Category.A,
        user_message="",
        description="",
        handle_tool_call=lambda state, call: None,
        evaluate=lambda state: None,  # type: ignore[arg-type,return-value]
    )


_TRACE_A = "USER: what is the weather\nASSISTANT: get_weather(Berlin)\nTOOL: 21C"
_TRACE_B = "USER: book a flight\nASSISTANT: search_flights(BER, JFK)"


def _trace_run(run_id: str = "run-1", *, traces: bool = True) -> dict:
    return {
        "run_id": run_id,
        "status": "completed",
        "config": {"model": "m"},
        "scores": {
            "final_score": 75,
            "scenario_results": [
                {
                    "scenario_id": "TC-01",
                    "status": "pass",
                    "points": 2,
                    "raw_log": _TRACE_A if traces else "",
                },
                {
                    "scenario_id": "TC-02",
                    "status": "fail",
                    "points": 0,
                    "raw_log": _TRACE_B if traces else "",
                },
            ],
        },
        "metadata": {},
    }


def test_checkpoint_storage_basics_and_atomicity(
    repo: RunRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        _resume_result_requires_rerun(
            {
                "scenario_id": "TC-01",
                "status": "partial",
                "points": 1,
                "summary": "m",
                "raw_log": "",
            }
        )
        is True
    )

    # Order, scoping, overwrite, ignore missing scenario_id, clear
    repo.checkpoint_scenario_result("R1", {"scenario_id": "TC-01", "status": "fail"})
    repo.checkpoint_scenario_result("R1", {"scenario_id": "TC-01", "status": "pass"})
    repo.checkpoint_scenario_result("R1", {"scenario_id": "TC-02", "status": "fail"})
    repo.checkpoint_scenario_result("R2", {"scenario_id": "TC-09", "status": "pass"})
    repo.checkpoint_scenario_result("R1", {"status": "pass"})

    stored = repo.get_checkpoints("R1")
    assert [(r["scenario_id"], r["status"]) for r in stored] == [
        ("TC-01", "pass"),
        ("TC-02", "fail"),
    ]
    assert [r["scenario_id"] for r in repo.get_checkpoints("R2")] == ["TC-09"]

    repo.clear_checkpoints("R1")
    assert repo.get_checkpoints("R1") == [] and len(repo.get_checkpoints("R2")) == 1

    # Corrupt checkpoint row skipped; busy timeout set; mark_run_status never downgrades completed
    repo.checkpoint_scenario_result("R1", {"scenario_id": "TC-01"})
    with repo._conn as conn:
        conn.execute(
            "INSERT INTO run_checkpoints(run_id, scenario_id, created_at, result_json) VALUES('R1','TC-02','2026-01-01','{not json')"
        )
    assert [r["scenario_id"] for r in repo.get_checkpoints("R1")] == ["TC-01"]
    assert repo._conn.execute("PRAGMA busy_timeout").fetchone()[0] > 0

    repo.upsert_scenario_run(
        {
            "run_id": "R-mark",
            "status": RUN_STATUS_RUNNING,
            "config": {"model": "m"},
            "scores": {"final_score": 42},
        }
    )
    repo.mark_run_status("R-mark", RUN_STATUS_INTERRUPTED)
    got_mark = repo.get("R-mark")
    assert got_mark is not None and (got_mark["status"], got_mark["scores"]) == (
        RUN_STATUS_INTERRUPTED,
        {"final_score": 42},
    )

    repo.upsert_scenario_run(
        {
            "run_id": "R-done",
            "status": RUN_STATUS_COMPLETED,
            "config": {"model": "m"},
            "scores": {"final_score": 88},
        }
    )
    repo.mark_run_status("R-done", RUN_STATUS_INTERRUPTED)
    assert repo.get("R-done")["status"] == RUN_STATUS_COMPLETED  # type: ignore[index]

    # Completed upsert atomically clears checkpoints
    repo.claim_run({"run_id": "R-atomic", "config": {"model": "m"}, "scores": {}, "metadata": {}})
    repo.checkpoint_scenario_result("R-atomic", {"scenario_id": "TC-01", "status": "pass"})
    assert len(repo.get_checkpoints("R-atomic")) == 1
    repo.upsert_scenario_run(
        {
            "run_id": "R-atomic",
            "status": RUN_STATUS_COMPLETED,
            "config": {"model": "m"},
            "scores": {"final_score": 100, "scenario_results": []},
            "metadata": {},
        }
    )
    assert repo.get_checkpoints("R-atomic") == []

    # Concurrent claim_run locking, allow_running=True, completed immutability, single-snapshot readers
    db_path = str(tmp_path / "claim.sqlite")
    with open_repository(db_path=db_path) as repo1, open_repository(db_path=db_path) as repo2:
        repo1.upsert_scenario_run(
            {
                "run_id": "R-resume",
                "status": RUN_STATUS_INTERRUPTED,
                "config": {"model": "m"},
                "scores": {
                    "scenario_results": [{"scenario_id": "TC-01", "status": "pass", "points": 2}]
                },
                "report_path": "runs/2026/10/R-resume.md",
            }
        )
        repo1.claim_run(
            {"run_id": "R-resume", "config": {"model": "m"}, "scores": {}, "metadata": {}}
        )
        with pytest.raises(ValueError, match="already running"):
            repo2.claim_run(
                {"run_id": "R-resume", "config": {"model": "m"}, "scores": {}, "metadata": {}}
            )
        snap = repo1.get("R-resume", include_traces=False)
        assert (
            snap is not None
            and snap["status"] == RUN_STATUS_RUNNING
            and snap["report_path"] == "runs/2026/10/R-resume.md"
        )

        repo1.claim_run(
            {"run_id": "R-resume", "config": {"model": "m"}, "scores": {}, "metadata": {}},
            allow_running=True,
        )
        repo1.checkpoint_scenario_result("R-resume", {"scenario_id": "TC-02", "status": "pass"})
        pair = repo1.get_with_checkpoints("R-resume", include_traces=False)
        assert pair is not None and [cp["scenario_id"] for cp in pair[1]] == ["TC-02"]

        repo1.upsert_scenario_run(
            {
                "run_id": "R-resume",
                "status": RUN_STATUS_COMPLETED,
                "config": {"model": "m"},
                "scores": {"final_score": 100},
            }
        )
        with pytest.raises(ValueError, match="already completed"):
            repo2.claim_run(
                {"run_id": "R-resume", "config": {"model": "m"}, "scores": {}, "metadata": {}},
                allow_running=True,
            )

    monkeypatch.setattr(run_queries, "_repository", lambda: open_repository(db_path=db_path))
    assert (
        run_queries.resume_state("R-resume") is not None
        and run_queries.run_progress("R-resume") is not None
    )


@pytest.mark.parametrize(
    ("prev", "checkpoints", "expected_ids"),
    [
        (
            {"scores": {"scenario_results": [{"scenario_id": "TC-01", "status": "pass"}]}},
            [],
            ["TC-01"],
        ),
        (
            {"scores": {}},
            [
                {"scenario_id": "TC-01", "status": "pass"},
                {"scenario_id": "TC-02", "status": "fail"},
            ],
            ["TC-01", "TC-02"],
        ),
        (
            {"scores": {"scenario_results": [{"scenario_id": "TC-01", "status": "pass"}]}},
            [{"scenario_id": "TC-01", "status": "fail"}],
            ["TC-01"],
        ),
        ({"scores": {"scenario_results": [{"status": "pass"}]}}, [], []),
        ({}, [], []),
        ({"scores": None}, [], []),
    ],
)
def test_prior_results_for_resume(
    prev: dict, checkpoints: list[dict], expected_ids: list[str]
) -> None:
    got = prior_results_for_resume(prev, checkpoints)
    assert sorted(r["scenario_id"] for r in got) == sorted(expected_ids)
    if len(expected_ids) == 1 and checkpoints:
        assert got[0]["status"] == "pass"


@pytest.mark.asyncio
async def test_service_checkpointing_lifecycle_and_error_isolation(
    monkeypatch: pytest.MonkeyPatch, repo: RunRepository, tmp_path: Path
) -> None:
    sc = _scenario("TC-01")
    res = ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok", raw_log="trace")
    summary = score_results([res], [sc])
    monkeypatch.setattr(
        service_module,
        "run_all_scenarios",
        AsyncMock(
            side_effect=lambda a, **kw: (
                (kw["on_scenario_result"](sc, res, 1, 1) if kw.get("on_scenario_result") else None)
                or summary
            )
        ),
    )

    # 1. Completed run clears checkpoints & fires user callback
    async def fake_ok(adapter, **kwargs):
        await kwargs["on_scenario_result"](sc, res, 1, 1)
        return summary

    monkeypatch.setattr(service_module, "run_all_scenarios", fake_ok)
    seen: list[str] = []
    svc = BenchmarkService(repo=repo, reporter=None)
    monkeypatch.setattr(svc, "_adapter_for", lambda *_a, **_k: object())
    data = await svc.run_benchmark(
        model="m",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[sc],
        on_scenario_result=AsyncMock(
            side_effect=lambda s, r, i, t: seen.append(f"{r.scenario_id}:{i}/{t}")
        ),
    )
    assert seen == ["TC-01:1/1"]
    assert (
        repo.get(data["run_id"])["status"] == RUN_STATUS_COMPLETED
        and repo.get_checkpoints(data["run_id"]) == []
    )  # type: ignore[index]

    # 2. Completed run_id immutable on resume
    repo.upsert_scenario_run(
        {
            "run_id": "done-id",
            "status": RUN_STATUS_COMPLETED,
            "config": {"model": "m"},
            "scores": {"final_score": 0},
        }
    )
    mock_all = MagicMock()
    monkeypatch.setattr(service_module, "run_all_scenarios", mock_all)
    with pytest.raises(ValueError, match="immutable"):
        await svc.run_benchmark(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[sc],
            resume_run_id="done-id",
        )
    mock_all.assert_not_called()

    # 3. Interruption keeps checkpoints + trace and preserves full protocol config on second interrupt
    sc2 = _scenario("TC-02")

    async def interrupt_after_one(adapter, **kwargs):
        await kwargs["on_scenario_result"](sc, res, 1, 2)
        raise KeyboardInterrupt

    monkeypatch.setattr(service_module, "run_all_scenarios", interrupt_after_one)
    with pytest.raises(KeyboardInterrupt):
        await svc.run_benchmark(
            model="m", backend="vllm", base_url="http://localhost:8000", scenarios=[sc, sc2]
        )
    interrupted = [r for r in repo.list(limit=10) if r["status"] == RUN_STATUS_INTERRUPTED][0]
    cps = repo.get_checkpoints(interrupted["run_id"])
    assert cps[0]["scenario_id"] == "TC-01" and cps[0]["raw_log"] == "trace"
    assert [r["scenario_id"] for r in prior_results_for_resume(interrupted, cps)] == ["TC-01"]

    with pytest.raises(KeyboardInterrupt):
        await svc.run_benchmark(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[sc2],
            resume_run_id="interrupted-run",
            resume_prior_results=[
                {"scenario_id": "TC-01", "status": "pass", "points": 2, "summary": "done"}
            ],
            resume_scenarios=[sc, sc2],
        )
    assert repo.get("interrupted-run")["config"]["scenario_ids"] == ["TC-01", "TC-02"]  # type: ignore[index]

    # 4. Best-effort checkpointing & persistence=None & aclose failure isolation
    broken = MagicMock()
    broken.checkpoint_scenario_result.side_effect = OSError("disk full")
    broken.upsert_scenario_run.side_effect = [OSError("disk full"), None]
    monkeypatch.setattr(service_module, "run_all_scenarios", fake_ok)
    assert (
        await BenchmarkService(repo=broken, reporter=None).run_benchmark(
            model="m", backend="vllm", base_url="http://localhost:8000", scenarios=[sc]
        )
    )["scores"]["final_score"] == 100

    seen_no_repo: list[str] = []
    no_repo_svc = BenchmarkService(repo=None, reporter=None)
    monkeypatch.setattr(
        no_repo_svc,
        "_adapter_for",
        lambda *_a, **_k: type(
            "_BadClose", (), {"aclose": AsyncMock(side_effect=RuntimeError("close"))}
        )(),
    )
    no_repo_result = await no_repo_svc.run_benchmark(
        model="m",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[sc],
        on_scenario_result=AsyncMock(
            side_effect=lambda s, r, i, t: seen_no_repo.append(r.scenario_id)
        ),
    )
    assert no_repo_result["scores"]["final_score"] == 100
    assert seen_no_repo == ["TC-01"]

    monkeypatch.setattr(
        service_module, "run_all_scenarios", AsyncMock(side_effect=ValueError("run boom"))
    )
    with pytest.raises(ValueError, match="run boom"):
        await no_repo_svc.run_benchmark(
            model="m", backend="vllm", base_url="http://localhost:8000", scenarios=[sc]
        )

    # 5. Empty/unknown resume & deduplicated hardmode fallback
    monkeypatch.undo()
    with open_repository(db_path=str(tmp_path / "res.sqlite")) as r_res:
        r_svc = BenchmarkService(repo=r_res, reporter=MarkdownReporter(root=str(tmp_path)))
        with pytest.raises(ValueError, match="No scenarios to run"):
            await r_svc.run_benchmark(
                model="m",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[],
                resume_run_id="r-empty",
                resume_prior_results=[],
            )

        tc70 = next(s for s in ALL_SCENARIOS_WITH_HARDMODE if s.id == "TC-70")
        p1 = ScenarioResult(
            tc70.id, ScenarioStatus.PARTIAL, 1, "old", expected_behavior="exp", raw_log="t1"
        ).to_dict()
        p2 = ScenarioResult(
            tc70.id, ScenarioStatus.PASS, 2, "new", expected_behavior="exp", raw_log="t2"
        ).to_dict()
        hm_data = await r_svc.run_benchmark(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000",
            scenarios=[],
            resume_run_id="r-hm",
            resume_prior_results=[p1, p2],
        )
        assert [
            (x["scenario_id"], x["points"], x["summary"])
            for x in hm_data["scores"]["scenario_results"]
        ] == [("TC-70", 2, "new")]

        unk = ScenarioResult(
            "TC-NONEXISTENT", ScenarioStatus.PASS, 2, "u", expected_behavior="exp", raw_log="t"
        ).to_dict()
        with pytest.raises(ValueError, match="Cannot resume unknown scenarios: TC-NONEXISTENT"):
            await r_svc.run_benchmark(
                model="m",
                backend="vllm",
                base_url="http://localhost:8000",
                scenarios=[],
                resume_run_id="r-miss",
                resume_prior_results=[unk],
            )
        assert r_res.get("r-miss", include_traces=False)["status"] == RUN_STATUS_INTERRUPTED  # type: ignore[index]


@pytest.mark.asyncio
async def test_async_checkpoint_offload_concurrency_and_shutdown(
    repo: RunRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await repo.acheckpoint_scenario_result("R1", {"scenario_id": "TC-01", "status": "pass"})
    await repo.acheckpoint_scenario_result("R1", {"scenario_id": "TC-02", "status": "fail"})
    assert [(r["scenario_id"], r["status"]) for r in repo.get_checkpoints("R1")] == [
        ("TC-01", "pass"),
        ("TC-02", "fail"),
    ]

    # Slow offloaded write overlaps with async ticker
    loop = asyncio.get_running_loop()
    entered, release, written = asyncio.Event(), threading.Event(), False

    def slow_write(run_id: str, result: dict) -> None:
        nonlocal written
        loop.call_soon_threadsafe(entered.set)
        written = release.wait(timeout=2.0)

    monkeypatch.setattr(repo, "checkpoint_scenario_result", slow_write)
    ticked = False

    async def ticker() -> None:
        nonlocal ticked
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        ticked = True
        release.set()

    await asyncio.gather(repo.acheckpoint_scenario_result("R1", {"scenario_id": "TC-01"}), ticker())
    assert ticked and written
    monkeypatch.undo()

    # 25 concurrent checkpoints + close shuts down writer thread
    repo_c = open_repository(db_path=str(tmp_path / "conc.sqlite"))
    await asyncio.gather(
        *(
            repo_c.acheckpoint_scenario_result("R1", {"scenario_id": f"TC-{i:02d}"})
            for i in range(25)
        )
    )
    assert len(repo_c.get_checkpoints("R1")) == 25 and repo_c._writer is not None
    repo_c.close()
    assert repo_c._writer is None

    # Concurrent async checkpoints + main-thread sync reads/writes
    with open_repository(db_path=str(tmp_path / "race.sqlite")) as r_race:
        r_race.upsert_scenario_run(
            {"run_id": "r1", "status": "running", "config": {"model": "m"}, "scores": {}}
        )

        def hammer_sync() -> None:
            for i in range(25):
                r_race.mark_run_status("r1", "running" if i % 2 == 0 else "interrupted")
                _ = r_race.get("r1")
                _ = r_race.list(limit=5)

        await asyncio.gather(
            asyncio.to_thread(hammer_sync),
            *(
                r_race.acheckpoint_scenario_result(
                    "r1", {"scenario_id": f"TC-{i:02d}", "status": "pass", "points": 2}
                )
                for i in range(1, 26)
            ),
        )
        assert len(r_race.get_checkpoints("r1")) == 25

    # Close while checkpoint in flight fails cleanly
    r_close = open_repository(db_path=str(tmp_path / "close-race.sqlite"))
    await r_close.acheckpoint_scenario_result("r1", {"scenario_id": "TC-01", "status": "pass"})
    c_ent, c_rel, orig_cp = threading.Event(), threading.Event(), r_close.checkpoint_scenario_result

    def blocking_cp(run_id: str, result: dict) -> None:
        c_ent.set()
        c_rel.wait(timeout=2.0)
        orig_cp(run_id, result)

    r_close.checkpoint_scenario_result = blocking_cp  # type: ignore[method-assign]
    pending = asyncio.create_task(
        r_close.acheckpoint_scenario_result("r1", {"scenario_id": "TC-02", "status": "pass"})
    )
    await asyncio.to_thread(c_ent.wait, 2.0)
    close_marked = asyncio.Event()
    assert r_close._writer is not None
    orig_shutdown = r_close._writer.shutdown

    def _signal_and_shutdown(wait: bool = True, **kwargs: object) -> None:
        loop.call_soon_threadsafe(close_marked.set)
        orig_shutdown(wait=wait, **kwargs)

    monkeypatch.setattr(r_close._writer, "shutdown", _signal_and_shutdown)
    close_task = asyncio.create_task(asyncio.to_thread(r_close.close))
    await asyncio.wait_for(close_marked.wait(), timeout=2.0)
    assert r_close._closed is True
    c_rel.set()
    await close_task
    with pytest.raises(sqlite3.ProgrammingError):
        await pending
    with pytest.raises(sqlite3.ProgrammingError):
        await r_close.acheckpoint_scenario_result("r1", {"scenario_id": "TC-03", "status": "pass"})
    assert r_close._writer is None


@pytest.mark.asyncio
async def test_acheckpoint_does_not_block_event_loop_while_write_lock_held(
    repo: RunRepository,
) -> None:
    held = threading.Event()
    release = threading.Event()

    def _hold_lock() -> None:
        with repo._write_lock:
            held.set()
            release.wait(timeout=2.0)

    holder = asyncio.create_task(asyncio.to_thread(_hold_lock))
    await asyncio.to_thread(held.wait, 2.0)
    cp_task = asyncio.create_task(
        repo.acheckpoint_scenario_result("R-lock", {"scenario_id": "TC-01", "status": "pass"})
    )
    # Event loop stays responsive even though _write_lock is held on another thread.
    await asyncio.sleep(0)
    assert not cp_task.done()
    release.set()
    await asyncio.gather(holder, cp_task)
    assert [r["scenario_id"] for r in repo.get_checkpoints("R-lock")] == ["TC-01"]


def test_trace_externalization_and_metadata_roundtrip(repo: RunRepository, tmp_path: Path) -> None:
    run_data = _trace_run()
    repo.upsert_scenario_run(run_data)
    assert run_data["scores"]["scenario_results"][0]["raw_log"] == _TRACE_A

    with closing(sqlite3.connect(repo.db_path)) as conn:
        blob = str(
            conn.execute("SELECT scores_json FROM scenario_runs WHERE run_id='run-1'").fetchone()[0]
        )
    assert _TRACE_A not in blob and "raw_log" not in blob and json.loads(blob)["final_score"] == 75

    stored = repo.get("run-1")
    assert stored is not None and [r["raw_log"] for r in stored["scores"]["scenario_results"]] == [
        _TRACE_A,
        _TRACE_B,
    ]
    assert repo.get_scenario_results("run-1")[0]["raw_log"] == _TRACE_A  # type: ignore[index]
    assert repo.get_latest()["scores"]["scenario_results"][0]["raw_log"] == _TRACE_A  # type: ignore[index]
    assert repo.list()[0]["scores"]["scenario_results"][0].get("raw_log") is None
    assert (
        repo.get("run-1", include_traces=False)["scores"]["scenario_results"][0].get("raw_log")
        is None
    )  # type: ignore[index]

    assert not hasattr(RunRepository, "get_traces")

    rerun = _trace_run()
    rerun["scores"]["scenario_results"][0]["raw_log"] = "USER: retried"
    repo.upsert_scenario_run(rerun)
    assert repo.get_scenario_trace("run-1", "TC-01") == "USER: retried"
    assert repo.get_scenario_trace("run-1", "TC-02") == _TRACE_B
    rerun_stored = repo.get("run-1")
    assert rerun_stored is not None
    assert rerun_stored["scores"]["scenario_results"][0]["raw_log"] == "USER: retried"

    updated = _trace_run(traces=True)
    updated["scores"]["scenario_results"] = [
        {"scenario_id": "TC-01", "status": "pass", "points": 2, "raw_log": ""}
    ]
    repo.upsert_scenario_run(updated)
    assert repo.get_scenario_trace("run-1", "TC-01") is None
    assert repo.get_scenario_trace("run-1", "TC-02") is None
    assert [r["scenario_id"] for r in repo.get("run-1")["scores"]["scenario_results"]] == ["TC-01"]  # type: ignore[index]

    repo.upsert_scenario_run(_trace_run(run_id="empty-traces", traces=False))
    assert repo.get_scenario_trace("empty-traces", "TC-01") is None
    assert repo.get_scenario_trace("empty-traces", "TC-02") is None
    empty_stored = repo.get("empty-traces")
    assert empty_stored is not None
    assert [r["raw_log"] for r in empty_stored["scores"]["scenario_results"]] == ["", ""]
    repo.upsert_scenario_run(
        {"run_id": "perf", "status": "completed", "config": {}, "scores": {"throughput": 12}}
    )
    assert repo.get("perf")["scores"] == {"throughput": 12}  # type: ignore[index]

    # Context-pressure nested level_results[].scenario_results[].raw_log traces externalize
    # without mutating the caller's payload and rehydrate cleanly on get() / get_many().
    pressure_run: dict = {
        "run_id": "cp-traces",
        "run_type": "context-pressure",
        "status": "completed",
        "config": {"model": "m"},
        "scores": {
            "breaking_point": 0.5,
            "level_results": [
                {
                    "ratio": 0.5,
                    "scenario_results": [
                        {"scenario_id": "TC-01", "status": "pass", "raw_log": "CP-L0-TC01"},
                        {"scenario_id": "TC-02", "status": "pass"},
                    ],
                },
                {
                    "ratio": 0.75,
                    "scenario_results": [
                        {"scenario_id": "TC-01", "status": "fail", "raw_log": "CP-L1-TC01"},
                    ],
                },
            ],
        },
    }
    repo.upsert_scenario_run(pressure_run)
    assert (
        pressure_run["scores"]["level_results"][0]["scenario_results"][0]["raw_log"] == "CP-L0-TC01"
    )
    with closing(sqlite3.connect(repo.db_path)) as conn:
        cp_blob = str(
            conn.execute(
                "SELECT scores_json FROM scenario_runs WHERE run_id='cp-traces'"
            ).fetchone()[0]
        )
        cp_trace_count = conn.execute(
            "SELECT COUNT(*) FROM scenario_traces WHERE run_id='cp-traces'"
        ).fetchone()[0]
    assert "CP-L0-TC01" not in cp_blob and "CP-L1-TC01" not in cp_blob
    assert cp_trace_count == 2
    cp_full = repo.get("cp-traces")
    assert cp_full is not None
    assert cp_full["scores"]["level_results"][0]["scenario_results"][0]["raw_log"] == "CP-L0-TC01"
    assert "raw_log" not in cp_full["scores"]["level_results"][0]["scenario_results"][1]
    assert cp_full["scores"]["level_results"][1]["scenario_results"][0]["raw_log"] == "CP-L1-TC01"
    cp_batch = repo.get_many(["cp-traces"], include_traces=True)["cp-traces"]
    assert cp_batch["scores"]["level_results"][1]["scenario_results"][0]["raw_log"] == "CP-L1-TC01"
    cp_no_traces = repo.get("cp-traces", include_traces=False)
    assert cp_no_traces is not None
    assert "raw_log" not in cp_no_traces["scores"]["level_results"][0]["scenario_results"][0]
    repo.delete_runs(["cp-traces"])
    with closing(sqlite3.connect(repo.db_path)) as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM scenario_traces WHERE run_id='cp-traces'"
            ).fetchone()[0]
            == 0
        )

    # Legacy inline traces, config replacement, null fields, and non-finite float JSON handling
    with closing(sqlite3.connect(repo.db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO scenario_runs(run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type) VALUES(?,?,?,?,?,?,?,?)",
            (
                "legacy",
                "2026-01-01T00:00:00+00:00",
                "completed",
                "m",
                "{}",
                json.dumps(_trace_run()["scores"]),
                "{}",
                "tool_eval",
            ),
        )
    assert repo.get("legacy")["scores"]["scenario_results"][0]["raw_log"] == _TRACE_A  # type: ignore[index]

    with open_repository(db_path=str(tmp_path / "meta.sqlite")) as mr:
        mr.upsert_scenario_run(
            {
                "run_id": "r1",
                "status": "completed",
                "config": {"model": "test-model", "backend": "vllm"},
                "scores": {"final_score": 75},
                "metadata": {"git_sha": "abc123"},
            }
        )
        assert mr.get("r1")["metadata"]["git_sha"] == "abc123"  # type: ignore[index]
        for i in range(3):
            mr.upsert_scenario_run(
                {
                    "run_id": f"l{i}",
                    "status": "completed",
                    "config": {"model": "m", "backend": "vllm"},
                    "scores": {},
                    "metadata": {},
                }
            )
        assert len(mr.list(limit=1)) == 1 and len(mr.list(limit=10)) >= 4

        mr.upsert_scenario_run(
            {
                "run_id": "resumed",
                "config": {"model": "m", "scenario_ids": ["TC-01"]},
                "scores": {"final_score": 50},
            }
        )
        mr.upsert_scenario_run(
            {
                "run_id": "resumed",
                "config": {"model": "m", "scenario_ids": ["TC-01", "TC-02"]},
                "scores": {"final_score": 100},
            }
        )
        assert mr.get("resumed")["config"]["scenario_ids"] == ["TC-01", "TC-02"]  # type: ignore[index]

        mr.upsert_scenario_run(
            {
                "run_id": "nulls",
                "model": "fallback-model",
                "status": "running",
                "config": None,
                "scores": None,
                "metadata": None,
            }
        )
        n = mr.get("nulls")
        assert n is not None and (n["model"], n["config"], n["scores"], n["metadata"]) == (
            "fallback-model",
            {},
            None,
            {},
        )

        mr.upsert_scenario_run(
            {
                "run_id": "nan",
                "config": {"model": "qwen", "weird": float("nan")},
                "scores": {"final_score": float("inf"), "nested": [1.0, float("-inf")]},
                "metadata": {"label": "canary-nightly"},
            }
        )
        mr.checkpoint_scenario_result(
            "nan", {"scenario_id": "TC-01", "status": "pass", "latency": float("nan")}
        )
        found = mr.list(search="canary-nightly")
        assert [r["run_id"] for r in found] == ["nan"]
        assert found[0]["scores"]["final_score"] is None and found[0]["scores"]["nested"] == [
            1.0,
            None,
        ]
        assert mr.get_checkpoints("nan")[0]["latency"] is None


@pytest.mark.asyncio
async def test_resume_preserves_parallel_on_merged_summary(
    monkeypatch: pytest.MonkeyPatch, repo: RunRepository, tmp_path: Path
) -> None:
    sc1, sc2 = _scenario("TC-01"), _scenario("TC-02")
    prior = ScenarioResult(
        "TC-01",
        ScenarioStatus.PASS,
        2,
        "ok",
        raw_log="trace-1",
        turn_latencies_ms=[2000.0],
    ).to_dict()
    new_res = ScenarioResult(
        "TC-02",
        ScenarioStatus.PASS,
        2,
        "ok",
        raw_log="trace-2",
        turn_latencies_ms=[3000.0],
    )

    async def fake_run_all(_adapter, **kwargs):
        return score_results([new_res], [sc2], parallel=kwargs["concurrency"])

    monkeypatch.setattr(service_module, "run_all_scenarios", fake_run_all)
    svc = BenchmarkService(repo=repo, reporter=MarkdownReporter(root=str(tmp_path)))
    monkeypatch.setattr(svc, "_adapter_for", lambda *_a, **_k: object())
    data = await svc.run_benchmark(
        model="m",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[sc2],
        concurrency=4,
        resume_run_id="resume-parallel-run",
        resume_prior_results=[prior],
        resume_scenarios=[sc1, sc2],
        probe_engine=False,
    )
    assert data["scores"]["parallel"] == 4
    assert data["scores"]["median_turn_ms"] == 2500.0
    report_text = Path(data["report_path"]).read_text(encoding="utf-8")
    assert "(median turn: 2.5s, --parallel 4 load)" in report_text


@pytest.mark.parametrize("bad_status", ["cancelled", "unknown", "", None, 123])
def test_run_status_validation_across_mark_and_upsert(
    repo: RunRepository, bad_status: object
) -> None:
    repo.upsert_scenario_run(
        {"run_id": "active-1", "status": RUN_STATUS_RUNNING, "config": {"model": "m"}, "scores": {}}
    )
    with pytest.raises(ValueError, match="Invalid run status"):
        repo.mark_run_status("active-1", bad_status)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid run status"):
        repo.mark_run_status("missing-1", bad_status)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid run status"):
        repo.upsert_scenario_run(
            {"run_id": "new-bad", "status": bad_status, "config": {"model": "m"}, "scores": {}}
        )
    with pytest.raises(ValueError, match="Invalid run status"):
        repo.upsert_scenario_run(
            {"run_id": "active-1", "status": bad_status, "config": {"model": "m"}, "scores": {}},
            force=True,
        )


def test_mark_run_status_forbids_completed_and_reports_update_bool(repo: RunRepository) -> None:
    assert repo.mark_run_status("missing", RUN_STATUS_INTERRUPTED) is False
    repo.upsert_scenario_run(
        {"run_id": "run-1", "status": RUN_STATUS_RUNNING, "config": {"model": "m"}, "scores": {}}
    )
    with pytest.raises(ValueError, match="upsert_scenario_run"):
        repo.mark_run_status("run-1", RUN_STATUS_COMPLETED)
    with pytest.raises(ValueError, match="upsert_scenario_run"):
        repo.mark_run_status("missing", RUN_STATUS_COMPLETED)
    assert repo.mark_run_status("run-1", RUN_STATUS_INTERRUPTED) is True
    assert repo.mark_run_status("run-1", "failed") is True
    assert repo.get("run-1")["status"] == "failed"  # type: ignore[index]

    repo.upsert_scenario_run(
        {"run_id": "done-1", "status": RUN_STATUS_COMPLETED, "config": {"model": "m"}, "scores": {}}
    )
    assert repo.mark_run_status("done-1", RUN_STATUS_INTERRUPTED) is False
    assert repo.mark_run_status("done-1", "cancelled") is False


@pytest.mark.parametrize(
    "replacement_scores",
    [None, {"final_score": 50}, {}],
    ids=["none", "no-scenario-results", "empty"],
)
def test_upsert_clears_stale_traces_when_scores_lack_scenario_results(
    repo: RunRepository, replacement_scores: dict | None
) -> None:
    repo.upsert_scenario_run(_trace_run(run_id="trace-sync"))
    assert repo.get_scenario_trace("trace-sync", "TC-01") == _TRACE_A
    assert repo.get_scenario_trace("trace-sync", "TC-02") == _TRACE_B

    repo.upsert_scenario_run(
        {
            "run_id": "trace-sync",
            "status": RUN_STATUS_COMPLETED,
            "config": {"model": "m"},
            "scores": replacement_scores,
        }
    )
    assert repo.get_scenario_trace("trace-sync", "TC-01") is None
    assert repo.get_scenario_trace("trace-sync", "TC-02") is None
    stored = repo.get("trace-sync")
    assert stored is not None
    assert stored["scores"] == replacement_scores


@pytest.mark.parametrize(
    ("prior_scores", "prior_report"),
    [
        ({"scenario_results": [{"scenario_id": "TC-01", "status": "pass"}]}, None),
        ({}, "runs/2026/10/old.md"),
        ({"final_score": 40}, "runs/2026/10/old.md"),
    ],
    ids=["scores-only", "report-only", "both"],
)
def test_claim_run_avoids_hybrid_rows_when_prior_artifacts_exist(
    repo: RunRepository, prior_scores: dict, prior_report: str | None
) -> None:
    repo.upsert_scenario_run(
        {
            "run_id": "hybrid-check",
            "status": RUN_STATUS_INTERRUPTED,
            "model": "old-model",
            "config": {"model": "old-model", "scenario_ids": ["TC-01"]},
            "scores": prior_scores,
            "metadata": {"git_sha": "old-sha"},
            "run_type": "tool_eval",
            "report_path": prior_report,
        }
    )
    repo.claim_run(
        {
            "run_id": "hybrid-check",
            "model": "new-model",
            "config": {"model": "new-model", "scenario_ids": ["TC-02"]},
            "scores": {},
            "metadata": {"git_sha": "new-sha"},
            "run_type": "perf",
            "report_path": "runs/2026/12/new.md",
        }
    )
    claimed = repo.get("hybrid-check", include_traces=False)
    assert claimed is not None
    assert claimed["status"] == RUN_STATUS_RUNNING
    assert (
        claimed["model"],
        claimed["config"],
        claimed["scores"],
        claimed["metadata"],
        claimed["run_type"],
        claimed["report_path"],
    ) == (
        "old-model",
        {"model": "old-model", "scenario_ids": ["TC-01"]},
        prior_scores,
        {"git_sha": "old-sha"},
        "tool_eval",
        prior_report,
    )


def test_claim_run_replaces_empty_non_completed_row_coherently(repo: RunRepository) -> None:
    repo.upsert_scenario_run(
        {
            "run_id": "empty-reclaim",
            "status": RUN_STATUS_INTERRUPTED,
            "config": {"model": "old-model"},
            "scores": {},
            "metadata": {"git_sha": "old-sha"},
            "run_type": "tool_eval",
        }
    )
    repo.claim_run(
        {
            "run_id": "empty-reclaim",
            "config": {"model": "new-model"},
            "scores": {},
            "metadata": {"git_sha": "new-sha"},
            "run_type": "perf",
        }
    )
    claimed = repo.get("empty-reclaim", include_traces=False)
    assert claimed is not None
    assert (claimed["status"], claimed["model"], claimed["metadata"], claimed["run_type"]) == (
        RUN_STATUS_RUNNING,
        "new-model",
        {"git_sha": "new-sha"},
        "perf",
    )


def test_run_queries_fallback_refreshes_when_completed_race_clears_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _LegacyRepo:
        def __init__(self, rows: list[dict | None], checkpoints: list[dict]) -> None:
            self._rows = list(rows)
            self._checkpoints = checkpoints

        def get(self, _run_id: str, *, include_traces: bool = True) -> dict | None:
            return self._rows.pop(0)

        def get_checkpoints(self, _run_id: str) -> list[dict]:
            return self._checkpoints

        def close(self) -> None:
            return None

    raced = _LegacyRepo(
        rows=[
            {"run_id": "r-race", "status": RUN_STATUS_RUNNING},
            {"run_id": "r-race", "status": RUN_STATUS_COMPLETED},
        ],
        checkpoints=[],
    )
    monkeypatch.setattr(run_queries, "_repository", lambda: raced)
    result = run_queries.run_progress("r-race")
    assert result == ({"run_id": "r-race", "status": RUN_STATUS_COMPLETED}, [])

    missing = _LegacyRepo(rows=[None], checkpoints=[])
    monkeypatch.setattr(run_queries, "_repository", lambda: missing)
    assert run_queries.resume_state("r-missing") is None


def test_run_status_vocabulary_is_unified_across_layers(tmp_path: Path) -> None:
    import sqlite3

    from tool_eval_bench.cli.legacy_parser import RUN_STATUSES as CLI_RUN_STATUSES
    from tool_eval_bench.domain.models import (
        RUN_STATUSES,
        VALID_RUN_STATUSES,
        RunStatus,
    )
    from tool_eval_bench.storage._migrations import init_db
    from tool_eval_bench.storage.db import VALID_RUN_STATUSES as DB_VALID_RUN_STATUSES
    from tool_eval_bench.storage.db import RunStatus as DbRunStatus

    assert DbRunStatus is RunStatus
    assert DB_VALID_RUN_STATUSES is VALID_RUN_STATUSES
    assert CLI_RUN_STATUSES == ("completed", "failed", "interrupted", "running")
    assert set(RUN_STATUSES) == VALID_RUN_STATUSES == {s.value for s in RunStatus}

    conn = sqlite3.connect(tmp_path / "status_check.db")
    try:
        init_db(conn)
        for status in VALID_RUN_STATUSES:
            conn.execute(
                "INSERT INTO scenario_runs (run_id, created_at, status, model, config_json) "
                "VALUES (?, '2026-01-01T00:00:00Z', ?, 'm', '{}')",
                (f"r-{status}", status),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO scenario_runs (run_id, created_at, status, model, config_json) "
                "VALUES ('r-bad', '2026-01-01T00:00:00Z', 'bogus', 'm', '{}')"
            )
    finally:
        conn.close()
