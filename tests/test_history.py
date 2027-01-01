"""Tests for CLI history sub-commands: print_history, print_diff, compare_runs."""

from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from tool_eval_bench.cli.history import _print_mcnemar, compare_runs, print_diff, print_history
from tool_eval_bench.cli.retest_diffs import resolve_discordant_scenarios_for_diff
from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus
from tool_eval_bench.storage.db import RunRepository

_P, _H, _F = ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL


def _repo_mock(
    runs: list[dict] | None = None, *, get_map: dict[str, dict] | None = None, get_side_effect=None
) -> MagicMock:
    repo = MagicMock()
    runs = runs or []
    repo.list.return_value = runs
    repo.get_latest.return_value = runs[0] if runs else None
    if get_side_effect is not None:
        repo.get.side_effect = get_side_effect
    elif get_map is not None:
        repo.get.side_effect = lambda rid: get_map.get(rid)
    return repo


def _con() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, width=200, no_color=True), buf


def _sc_run(
    rid: str,
    results: list[tuple[str, str, int]],
    *,
    model: str = "m",
    score: int | None = None,
    meta: dict | None = None,
    cfg: dict | None = None,
) -> dict:
    sc: dict = {
        "scenario_results": [
            {"scenario_id": s, "status": st, "points": pts} for s, st, pts in results
        ]
    }
    if score is not None:
        sc["final_score"] = score
    d: dict = {"run_id": rid, "config": cfg or {"model": model}, "scores": sc}
    if meta is not None:
        d["metadata"] = meta
    return d


def _sr(
    sid: str, st: ScenarioStatus = _P, pts: int = 2, summary: str = "pass", **kw
) -> ScenarioResult:
    return ScenarioResult(scenario_id=sid, status=st, points=pts, summary=summary, **kw)


def test_print_history_empty_runs_markup_and_created_at() -> None:
    c, b = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=_repo_mock([])) as m:
        print_history(c)
        m.return_value.list.assert_called_once_with(limit=15)
    assert "No previous runs found" in b.getvalue()

    runs = [
        {
            "run_id": "2026-04-20T12-00-00Z_abc123",
            "model": "qwen3-35b",
            "scores": {"final_score": 85, "rating": "★★★★ Good"},
            "created_at": "2026-04-20T12:00:00.123456+00:00",
        },
        {
            "run_id": "2026-04-19T10-00-00Z_def456",
            "model": "llama3-70b",
            "scores": {"final_score": 72, "rating": "★★★ Adequate"},
            "created_at": "2026-04-19T10:00:00",
        },
    ]
    c2, b2 = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=_repo_mock(runs)) as m2:
        print_history(c2)
        m2.return_value.list.assert_called_once_with(limit=15)
    out = b2.getvalue()
    assert all(x in out for x in ("qwen3-35b", "llama3-70b", "85", "72", "2026-04-20T12:00:00"))

    mk_runs = [
        {
            "run_id": "r1",
            "status": "completed",
            "model": "mistral[/INST]-gguf",
            "scores": {"final_score": 50},
            "metadata": {"quantization": "[q4_k_m]", "engine_name": "eng[/b]"},
            "created_at": "2026-04-20T12:00:00",
        },
        {
            "run_id": "r2",
            "status": "completed",
            "model": "org/model[q4_k_m]",
            "scores": {"final_score": 40},
            "created_at": "2026-04-20T12:00:00",
        },
    ]
    c3, b3 = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=_repo_mock(mk_runs)):
        print_history(c3)
    assert all(
        x in b3.getvalue()
        for x in ("mistral[/INST]-gguf", "org/model[q4_k_m]", "[q4_k_m]", "eng[/b]")
    )


@pytest.mark.parametrize(
    ("run_type", "resumable"),
    [
        ("tool_eval", True),
        (None, True),
        ("context-pressure", False),
        ("perf", False),
        ("spec-bench", False),
    ],
)
def test_only_scored_runs_are_labelled_resumable(run_type: str | None, resumable: bool) -> None:
    run: dict = {
        "run_id": "r1",
        "status": "failed",
        "model": "m",
        "scores": {},
        "created_at": "2026-04-20T12:00:00",
    }
    if run_type is not None:
        run["run_type"] = run_type
    c, b = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=_repo_mock([run])):
        print_history(c)
    assert "failed" in b.getvalue() and ("resumable" in b.getvalue()) is resumable


def test_print_diff_latest_missing_deltas_markup_and_redaction() -> None:
    prev = [_sc_run("2026-04-19T10-00-00Z_abc123", [("TC-01", "pass", 2), ("TC-02", "fail", 0)])]
    c, _ = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=_repo_mock(prev)) as mr:
        print_diff(c, [_sr("TC-01"), _sr("TC-02", _P, 2, "improved")], "latest")
        mr.return_value.get_scenario_results.assert_called_once_with(
            "2026-04-19T10-00-00Z_abc123", include_traces=False
        )

    for setup_fn, run_id, cur, expected in [
        (lambda: _repo_mock([]), "latest", [_sr("TC-01")], ("No previous runs found",)),
        (_repo_mock, "nonexistent_id", [_sr("TC-01")], ("not found",)),
        (
            lambda: _repo_mock([_sc_run("r1", [("TC-01", "fail", 0)])]),
            "r1",
            [_sr("TC-01")],
            ("improved", "Points:", "0 → 2", "+2"),
        ),
        (
            lambda: _repo_mock([_sc_run("r1", [("TC-01", "fail", 0), ("TC-02", "pass", 2)])]),
            "r1",
            [_sr("TC-01", summary="said [/TOOL_CALLS]"), _sr("TC-02", summary="[red]x")],
            ("said [/TOOL_CALLS]", "[red]x"),
        ),
        (
            lambda: _repo_mock([_sc_run("r1", [("TC-01", "pass", 2)])]),
            "r1",
            [_sr("TC-01", _F, 0, "fail")],
            ("regressed",),
        ),
        (
            lambda: _repo_mock([_sc_run("r1", [("TC-01", "partial", 1)])]),
            "r1",
            [_sr("TC-01", _H, 1, "partial")],
            ("=",),
        ),
        (
            lambda: _repo_mock([_sc_run("r1", [("TC-01", "pass", 2)])]),
            "r1",
            [_sr("TC-01"), _sr("TC-99", _P, 2, "new scenario")],
            ("new scenario", "Points: 2 → 2 (0)"),
        ),
    ]:
        co, bo = _con()
        repo = setup_fn()
        if stored := repo.list.return_value:
            repo.get_scenario_results.return_value = stored[0]["scores"]["scenario_results"]
        if run_id == "nonexistent_id":
            repo.get_scenario_results.return_value = None
        with patch("tool_eval_bench.storage.db.RunRepository", return_value=repo):
            print_diff(co, cur, run_id)
        assert all(tok in bo.getvalue() for tok in expected)

    ho_prev = [_sc_run("hist-ho", [("HO-01", "fail", 0), ("TC-01", "fail", 0)])]
    ch, bh = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=_repo_mock(ho_prev)):
        print_diff(
            ch,
            [
                _sr("HO-01", summary="SECRET_HOLD_OUT_ANSWER"),
                _sr("TC-01", summary="public_summary_ok"),
            ],
            "hist-ho",
            held_out_ids=frozenset({"HO-01"}),
        )
    assert (
        "HO-01" in bh.getvalue()
        and "held out" in bh.getvalue()
        and "SECRET_HOLD_OUT" not in bh.getvalue()
        and "public_summary_ok" in bh.getvalue()
    )


@pytest.mark.parametrize("failure_kind", ["timeout", "connection_error", "server_error"])
@pytest.mark.parametrize("side", ["prev", "current", "both"])
def test_print_diff_excludes_infrastructure_failures(failure_kind: str, side: str) -> None:
    prev_tc01: dict = {
        "scenario_id": "TC-01",
        "status": "pass",
        "points": 2,
        "duration_seconds": 1.0,
    }
    cur_tc01 = _sr("TC-01", _P, 2, "ok", duration_seconds=1.2)
    if side in ("prev", "both"):
        prev_tc01 = {
            "scenario_id": "TC-01",
            "status": "fail",
            "points": 0,
            "duration_seconds": 1.0,
            "failure_kind": failure_kind,
        }
    if side in ("current", "both"):
        cur_tc01 = _sr("TC-01", _F, 0, "", duration_seconds=1.2, failure_kind=failure_kind)

    prev_rows = [
        prev_tc01,
        {"scenario_id": "TC-02", "status": "pass", "points": 2, "duration_seconds": 0.5},
        {"scenario_id": "TC-REMOVED", "status": "pass", "points": 2, "duration_seconds": 0.5},
        {"scenario_id": "HO-01", "status": "pass", "points": 2, "held_out": True},
    ]
    repo = _repo_mock([_sc_run("r-infra", [])])
    repo.get_scenario_results.return_value = prev_rows
    c, b = _con()
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=repo):
        print_diff(
            c,
            [
                cur_tc01,
                _sr("TC-02", _P, 2, "unchanged", duration_seconds=0.6),
                _sr("HO-01", _F, 0, "SECRET_HO_DETAIL", failure_kind=failure_kind),
            ],
            "r-infra",
            held_out_ids=frozenset({"HO-01"}),
        )
    out = b.getvalue()
    assert "⚠ infra" in out
    assert "❌ 0" not in out
    assert "skip" in out
    assert "infrastructure failure excluded" in out
    assert "⚠ 2 excluded" in out
    assert "↑ 0 improved" in out and "↓ 0 regressed" in out and "= 1 unchanged" in out
    assert "Points: 2 → 2 (0)" in out
    assert "TC-REMOVED" not in out
    assert "HO-01" in out and "held out" in out and "SECRET_HO_DETAIL" not in out


def test_compare_runs_resolution_deltas_missing_and_warnings() -> None:
    ra = _sc_run(
        "run_a_id", [("TC-01", "pass", 2), ("TC-02", "fail", 0)], model="model-a", score=70
    )
    rb = _sc_run(
        "run_b_id", [("TC-01", "pass", 2), ("TC-02", "pass", 2)], model="model-b", score=85
    )
    c, b = _con()
    with patch(
        "tool_eval_bench.storage.db.RunRepository",
        return_value=_repo_mock(get_map={"run_a_id": ra, "run_b_id": rb}),
    ) as mr:
        compare_runs(c, "run_a_id", "run_b_id")
        mr.return_value.get.assert_any_call("run_a_id")
        mr.return_value.get.assert_any_call("run_b_id")
    assert all(tok in b.getvalue() for tok in ("model-a", "model-b", "70", "85", "McNemar"))

    for get_vals, pair, expected_msg in [
        ({"run_b_id": rb}, ("missing_a", "run_b_id"), "not found in database."),
        (
            [{"run_id": "run_a_id", "config": {}, "scores": {}}, None],
            ("run_a_id", "missing_b"),
            "not found in database.",
        ),
        ({}, ("latest", "run_b_id"), "No runs found in database."),
    ]:
        repo = (
            _repo_mock(get_side_effect=get_vals)
            if isinstance(get_vals, list)
            else _repo_mock(get_map=get_vals)
        )
        ce, be = _con()
        with (
            patch("tool_eval_bench.storage.db.RunRepository", return_value=repo),
            patch("sys.exit", side_effect=SystemExit) as me,
        ):
            with pytest.raises(SystemExit):
                compare_runs(ce, *pair)
            me.assert_called_once_with(1)
        assert expected_msg in be.getvalue()

    latest = _sc_run("latest_run_id", [("TC-01", "pass", 2)], model="model-latest", score=90)
    for a_id, b_id, existing in [
        ("latest", "run_b_id", "run_b_id"),
        ("run_a_id", "latest", "run_a_id"),
    ]:
        repo = _repo_mock(
            [latest], get_map={existing: {"run_id": existing, "config": {}, "scores": {}}}
        )
        cl, _ = _con()
        with (
            patch("tool_eval_bench.storage.db.RunRepository", return_value=repo),
            patch("sys.exit"),
        ):
            compare_runs(cl, a_id, b_id)
        repo.get_latest.assert_called()

    for r_a, r_b, tokens in [
        (
            {"run_id": "a", "config": {}, "scores": {"scenario_results": []}},
            {"run_id": "b", "config": {}, "scores": {"final_score": 50}},
            ("no scenario results",),
        ),
        (
            _sc_run("a", [("TC-01", "pass", 2)]),
            _sc_run("b", [("TC-99", "fail", 0)]),
            ("removed in B",),
        ),
        (_sc_run("a", [("TC-01", "fail", 0)]), _sc_run("b", [("TC-99", "pass", 2)]), ("new in B",)),
        (
            _sc_run("a", [("TC-01", "fail", 0)], score=60),
            _sc_run("b", [("TC-01", "pass", 2)], score=90),
            ("Score:", "60 → 90", "Points:", "0 → 2"),
        ),
    ]:
        cx, bx = _con()
        with patch(
            "tool_eval_bench.storage.db.RunRepository",
            return_value=_repo_mock(get_map={"a": r_a, "b": r_b}),
        ):
            compare_runs(cx, "a", "b")
        assert all(tok in bx.getvalue() for tok in tokens)

    wr_a = _sc_run(
        "run_a_rubric",
        [("TC-01", "pass", 2), ("TC-02", "fail", 0)],
        score=50,
        cfg={
            "model": "model-a",
            "backend": "vllm",
            "config_fingerprint": "fp-a",
            "temperature": 0.0,
        },
        meta={
            "eval_rubric_version": "1",
            "locale_version": "2",
            "noise_version": "1",
            "git_sha": "abc1234-dirty",
            "engine_name": "vllm",
        },
    )
    wr_b = _sc_run(
        "run_b_rubric",
        [("TC-01", "pass", 2), ("TC-02", "pass", 2)],
        score=100,
        cfg={
            "model": "model-b",
            "backend": "vllm",
            "config_fingerprint": "fp-b",
            "temperature": 0.5,
        },
        meta={
            "eval_rubric_version": "2",
            "locale_version": "2",
            "noise_version": "1",
            "engine_name": "vllm",
        },
    )
    cw, bw = _con()
    with patch(
        "tool_eval_bench.storage.db.RunRepository",
        return_value=_repo_mock(get_map={"run_a_rubric": wr_a, "run_b_rubric": wr_b}),
    ):
        compare_runs(cw, "run_a_rubric", "run_b_rubric")
    wo = bw.getvalue()
    assert wo.count("temperature (0.0 vs 0.5)") == 1 and "Comparability warnings:" in wo
    assert (
        "Eval rubric version mismatch (1 vs 2)" in wo
        and "Run A: Run from dirty git working tree (abc1234-dirty)" in wo
    )

    d_a = _sc_run(
        "r-a",
        [("TC-01", "fail", 0)],
        meta={"eval_rubric_version": "1", "locale_version": "2", "noise_version": "1"},
    )
    d_b = _sc_run(
        "r-b",
        [("TC-01", "pass", 2)],
        meta={"eval_rubric_version": "2", "locale_version": "2", "noise_version": "1"},
    )
    with patch(
        "tool_eval_bench.storage.db.RunRepository",
        return_value=_repo_mock(get_map={"r-a": d_a, "r-b": d_b}),
    ):
        _, _, _, _, paired = resolve_discordant_scenarios_for_diff("r-a", "r-b")
    assert "Eval rubric version mismatch (1 vs 2)" in paired["comparability_warnings"]


@pytest.mark.parametrize(
    ("map_a", "map_b", "ids", "expected"),
    [
        (
            {"TC-01": {"status": "pass"}, "TC-02": {"status": "fail"}},
            {"TC-01": {"status": "pass"}, "TC-02": {"status": "fail"}},
            ["TC-01", "TC-02"],
            ("no discordant pairs", "identical"),
        ),
        (
            {f"TC-{i:02d}": {"status": "fail"} for i in range(1, 11)},
            {f"TC-{i:02d}": {"status": "pass"} for i in range(1, 11)},
            [f"TC-{i:02d}" for i in range(1, 11)],
            ("significant", "B is statistically better"),
        ),
        (
            {
                "TC-01": {"status": "fail"},
                "TC-02": {"status": "fail"},
                "TC-03": {"status": "pass"},
                "TC-04": {"status": "pass"},
            },
            {
                "TC-01": {"status": "pass"},
                "TC-02": {"status": "pass"},
                "TC-03": {"status": "fail"},
                "TC-04": {"status": "fail"},
            },
            ["TC-01", "TC-02", "TC-03", "TC-04"],
            ("not significant", "p=1.0000"),
        ),
        (
            {"TC-01": {"status": "partial"}},
            {"TC-01": {"status": "pass"}},
            ["TC-01"],
            ("Discordant pairs: 1",),
        ),
        (
            {"TC-01": {"status": "pass"}},
            {"TC-01": {"status": "pass"}, "TC-99": {"status": "fail"}},
            ["TC-01", "TC-99"],
            ("no discordant pairs",),
        ),
        (
            {f"TC-{i:02d}": {"status": "pass"} for i in range(1, 11)},
            {f"TC-{i:02d}": {"status": "fail"} for i in range(1, 11)},
            [f"TC-{i:02d}" for i in range(1, 11)],
            ("A is statistically better",),
        ),
    ],
)
def test_mcnemar_significance_cases(
    map_a: dict, map_b: dict, ids: list[str], expected: tuple[str, ...]
) -> None:
    c, b = _con()
    _print_mcnemar(c, map_a, map_b, ids)
    assert all(tok in b.getvalue() for tok in expected)


def test_cli_history_diff_and_compare_tolerate_null_points(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)
    with RunRepository(db_path=db_path) as repo:
        for rid, pts in (("hist-a", None), ("hist-b", 2)):
            repo.upsert_scenario_run(
                {
                    "run_id": rid,
                    "run_type": "tool_eval",
                    "status": "completed",
                    "config": {"model": rid, "backend": "vllm", "base_url": "http://***:8000"},
                    "metadata": {"model": rid},
                    "scores": {
                        "final_score": 0 if pts is None else 100,
                        "scenario_results": [
                            {
                                "scenario_id": "TC-01",
                                "status": "fail" if pts is None else "pass",
                                "points": pts,
                                "duration_seconds": None,
                            }
                        ],
                    },
                }
            )
    c, b = _con()
    compare_runs(c, "hist-a", "hist-b")
    print_diff(c, [_sr("TC-01", duration_seconds=1.2)], "hist-a")
    assert "0" in b.getvalue() and "2" in b.getvalue()


def test_repository_handles_lone_surrogates_and_deep_or_non_dict_checkpoints(
    tmp_path,
) -> None:
    db_path = str(tmp_path / "surrogate.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": "run-surrogate",
                "run_type": "tool_eval",
                "status": "completed",
                "model": "model-\ud800",
                "config": {"model": "model-\ud800"},
                "scores": {
                    "final_score": 100,
                    "scenario_results": [
                        {
                            "scenario_id": "TC-01",
                            "status": "pass",
                            "points": 2,
                            "raw_log": "trace with \ud800 surrogate",
                        }
                    ],
                },
            }
        )
        loaded = repo.get("run-surrogate")
        assert loaded is not None
        assert loaded["model"] == "model-?"
        assert loaded["scores"]["scenario_results"][0]["raw_log"] == "trace with ? surrogate"
        assert repo.resolve_session_prefix("abcdef\ud800") is None
        assert repo.resolve_session_prefix("\ud800abcdef") is None

        conn = repo._require_conn()  # noqa: SLF001
        conn.execute(
            "INSERT INTO run_checkpoints(run_id, scenario_id, created_at, result_json) VALUES (?,?,?,?)",
            ("cp-run", "s1", "2026-01-01", "[" * 10000 + "]" * 10000),
        )
        conn.execute(
            "INSERT INTO run_checkpoints(run_id, scenario_id, created_at, result_json) VALUES (?,?,?,?)",
            ("cp-run", "s2", "2026-01-02", "null"),
        )
        conn.commit()
        assert repo.get_checkpoints("cp-run") == []
