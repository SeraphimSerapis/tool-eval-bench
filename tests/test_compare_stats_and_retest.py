"""Tests for paired 3-tier statistical comparison and discordant re-testing."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rich.console import Console

from tests.web_support import TEST_TOKEN, web_client
from tool_eval_bench.application.comparison import (
    build_run_comparison,
    compute_paired_comparison,
    exact_two_sided_sign_p_value,
    extract_result_maps,
    is_infrastructure_failure_dict,
    paired_bootstrap_ci95,
)
from tool_eval_bench.application.leaderboard import compute_mcnemar_stats, format_leaderboard_export
from tool_eval_bench.cli.dispatch import main
from tool_eval_bench.cli.history import compare_runs
from tool_eval_bench.cli.retest_diffs import _render_retest_summary, run_retest_diffs_command
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.web import create_app

SECRET_PACK_TITLE = "Audit confidential payroll ledger"
SECRET_PACK_PROMPT = "Locate duplicate wire transfer WIRE-9981 and flag it"
SECRET_PACK_SUMMARY = "Confidential summary for WIRE-9981"
SECRET_PACK_TRACE = "CONFIDENTIAL TRACE WIRE-9981"


def _write_pack(root, *ids):
    root.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        content = (
            f"id: {sid}\ntitle: {SECRET_PACK_TITLE}\ncategory: A\ndifficulty: 3\n"
            f"user_message: {SECRET_PACK_PROMPT}\nexpected_tool_calls: []\ntool_responses: {{}}\n"
        )
        (root / f"{sid.lower()}.yaml").write_text(content, encoding="utf-8")
    return root


def _row(
    sid,
    *,
    points,
    status=None,
    failure_kind=None,
    summary="ok",
    raw_log="trace",
    duration_seconds=1.0,
):
    st = status or ("pass" if points == 2 else ("partial" if points == 1 else "fail"))
    out = {
        "scenario_id": sid,
        "status": st,
        "points": points,
        "summary": summary,
        "raw_log": raw_log,
        "duration_seconds": duration_seconds,
    }
    if failure_kind is not None:
        out["failure_kind"] = failure_kind
    return out


def _stored_run(
    run_id,
    results,
    *,
    model="qwen3-32b",
    backend="vllm",
    fingerprint="fp-shared",
    config_extra=None,
):
    pts = sum(int(r.get("points") or 0) for r in results)
    max_pts = max(2 * len(results), 1)
    score = round((pts / max_pts) * 100)
    cfg = {
        "model": model,
        "backend": backend,
        "temperature": 0.0,
        "max_turns": 8,
        "scenario_count": len(results),
        "config_fingerprint": fingerprint,
        **(config_extra or {}),
    }
    return {
        "run_id": run_id,
        "status": "completed",
        "run_type": "tool_eval",
        "model": model,
        "config": cfg,
        "metadata": {
            "model": model,
            "backend": backend,
            "tool_version": "2.8.0",
            "git_sha": "abc1234",
        },
        "scores": {
            "final_score": score,
            "rating": "Good",
            "total_points": pts,
            "max_points": max_pts,
            "completion_rate": 100,
            "total_tokens": 1000,
            "category_scores": [{"category": "A", "label": "Selection", "percent": score}],
            "scenario_results": results,
        },
    }


def _seed_db(tmp_path, monkeypatch, runs):
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        for run in runs:
            repo.upsert_scenario_run(run)

    class _SeededRepo(RunRepository):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("db_path", db_path)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository", lambda: _SeededRepo()
    )
    monkeypatch.setattr("tool_eval_bench.application.service.RunRepository", _SeededRepo)
    return db_path


def _run_main(monkeypatch, argv, *, capture_console=True):
    buf = StringIO()
    if capture_console:
        with patch(
            "tool_eval_bench.cli.dispatch.Console",
            return_value=Console(file=buf, width=140, no_color=True),
        ):
            monkeypatch.setattr("sys.argv", argv)
            main()
    else:
        monkeypatch.setattr("sys.argv", argv)
        main()
    return buf.getvalue()


def _retest_args(
    compare,
    *,
    trials=5,
    base_url=None,
    base_url_a=None,
    base_url_b=None,
    redact_url=True,
    tmp_path=None,
):
    return argparse.Namespace(
        compare=compare,
        trials=trials,
        base_url=base_url,
        base_url_a=base_url_a,
        base_url_b=base_url_b,
        api_key=None,
        api_key_a=None,
        api_key_b=None,
        backend=None,
        scenario_pack=None,
        redact_url=redact_url,
        output_dir=str(tmp_path / "runs") if tmp_path else ".",
        json=False,
    )


class TestMcNemarAndPairedComparison:
    def test_mcnemar_and_infra_predicate(self):
        map_a = {
            "TC-01": _row("TC-01", points=2),
            "TC-02": _row("TC-02", points=0, failure_kind="timeout"),
            "TC-03": _row("TC-03", points=2),
            "TC-04": _row("TC-04", points=0, failure_kind="wrong_tool"),
        }
        map_b = {
            "TC-01": _row("TC-01", points=0, failure_kind="server_error"),
            "TC-02": _row("TC-02", points=2),
            "TC-03": _row("TC-03", points=2),
            "TC-04": _row("TC-04", points=2),
        }
        stats = compute_mcnemar_stats(map_a, map_b, ["TC-01", "TC-02", "TC-03", "TC-04", "TC-04"])
        assert set(stats) == {
            "discordant_pairs",
            "a_only_pass",
            "b_only_pass",
            "chi2",
            "p_value",
            "significant",
            "direction",
        }
        assert (stats["discordant_pairs"], stats["a_only_pass"], stats["b_only_pass"]) == (1, 0, 1)
        for kind, status, expected in (
            ("timeout", "fail", True),
            ("connection_error", "fail", True),
            ("server_error", "fail", True),
            ("timeout", "partial", False),
            ("wrong_tool", "fail", False),
            ("empty_turn", "fail", False),
            (None, "fail", False),
        ):
            assert (
                is_infrastructure_failure_dict(
                    _row(
                        "TC-01",
                        points=1 if status == "partial" else 0,
                        status=status,
                        failure_kind=kind,
                    )
                )
                is expected
            )

    def test_partial_credit_bootstrap_all_verdicts_and_opposite_direction(self):
        ids6 = [f"TC-0{i}" for i in range(1, 7)]
        p_imp = compute_paired_comparison(
            {s: _row(s, points=0, status="fail") for s in ids6},
            {s: _row(s, points=1, status="partial") for s in ids6},
            ids6,
            seed=0,
        )
        assert (
            p_imp["shared_count"],
            p_imp["infra_excluded_ids"],
            p_imp["discordant_scenario_ids"],
            p_imp["improved_ids"],
            p_imp["regressed_ids"],
            p_imp["mcnemar"]["discordant_pairs"],
            p_imp["verdict"],
        ) == (6, [], ids6, ids6, [], 0, "significant_improvement")
        assert (
            p_imp["mean_pct_delta"],
            p_imp["ci95_low_pct"],
            p_imp["ci95_high_pct"],
            p_imp["sign_p_value"],
        ) == pytest.approx((50.0, 50.0, 50.0, 0.03125))

        res_a = [
            _row("TC-01", points=0),
            _row("TC-02", points=2),
            _row("TC-03", points=1),
            _row("TC-04", points=2),
            _row("TC-05", points=0, failure_kind="connection_error"),
            _row("TC-06", points=2),
        ]
        res_b = [
            _row("TC-01", points=2),
            _row("TC-02", points=1),
            _row("TC-03", points=2),
            _row("TC-04", points=2),
            _row("TC-05", points=2),
            _row("TC-07", points=2),
        ]
        ma, mb, all_ids = extract_result_maps(res_a, res_b)
        b1, b2 = (
            compute_paired_comparison(ma, mb, all_ids, seed=7),
            compute_paired_comparison(ma, mb, all_ids, seed=7),
        )
        assert b1 == b2 and (
            b1["shared_count"],
            b1["infra_excluded_ids"],
            b1["discordant_scenario_ids"],
            b1["improved_ids"],
            b1["regressed_ids"],
            b1["verdict"],
        ) == (
            4,
            ["TC-05"],
            ["TC-01", "TC-02", "TC-03"],
            ["TC-01", "TC-03"],
            ["TC-02"],
            "inconclusive_noise",
        )
        assert (
            b1["mean_pct_delta"] == pytest.approx(25.0)
            and b1["ci95_low_pct"] < b1["mean_pct_delta"] < b1["ci95_high_pct"]
        )

        no_shared = compute_paired_comparison(
            {"TC-01": _row("TC-01", points=0, failure_kind="timeout")},
            {"TC-01": _row("TC-01", points=2)},
            ["TC-01"],
        )
        assert (no_shared["verdict"], no_shared["mean_pct_delta"], no_shared["sign_p_value"]) == (
            "no_shared_scenarios",
            0.0,
            1.0,
        )
        ident = compute_paired_comparison(
            {"TC-01": _row("TC-01", points=2)}, {"TC-01": _row("TC-01", points=2)}, ["TC-01"]
        )
        assert ident["verdict"] == "identical" and ident["discordant_scenario_ids"] == []
        reg = compute_paired_comparison(
            {s: _row(s, points=2) for s in ids6}, {s: _row(s, points=1) for s in ids6}, ids6
        )
        assert reg["verdict"] == "significant_regression" and reg[
            "mean_pct_delta"
        ] == pytest.approx(-50.0)
        st_diff = compute_paired_comparison(
            {"TC-01": _row("TC-01", points=0, status="fail")},
            {"TC-01": _row("TC-01", points=0, status="partial")},
            ["TC-01"],
        )
        assert (
            st_diff["discordant_scenario_ids"] == ["TC-01"]
            and st_diff["verdict"] == "inconclusive_noise"
        )
        assert exact_two_sided_sign_p_value(2, 2) == 1.0 and exact_two_sided_sign_p_value(
            1, 7
        ) == exact_two_sided_sign_p_value(7, 1)

        ids100 = [f"TC-{i:03d}" for i in range(1, 101)]
        oa = {s: _row(s, points=0 if i < 61 else 2) for i, s in enumerate(ids100)}
        ob = {s: _row(s, points=1 if i < 61 else 0) for i, s in enumerate(ids100)}
        for left, right, n_imp, n_reg, delta in ((oa, ob, 61, 39, -8.5), (ob, oa, 39, 61, 8.5)):
            p = compute_paired_comparison(left, right, ids100, seed=0)
            assert (len(p["improved_ids"]), len(p["regressed_ids"]), p["verdict"]) == (
                n_imp,
                n_reg,
                "inconclusive_noise",
            )
            assert p["sign_p_value"] < 0.05 and p["mean_pct_delta"] == pytest.approx(delta)


class TestCompareRunsCli:
    def test_compare_runs_output_redaction_and_verdict_variants(self, tmp_path, monkeypatch):
        ra = _stored_run(
            "run_alpha",
            [
                _row("TC-01", points=0),
                _row("TC-02", points=2),
                _row("TC-03", points=0, failure_kind="timeout"),
            ],
        )
        rb = _stored_run(
            "run_beta", [_row("TC-01", points=2), _row("TC-02", points=2), _row("TC-03", points=2)]
        )
        _seed_db(tmp_path, monkeypatch, [ra, rb])
        con = Console(file=StringIO(), width=140, no_color=True)
        compare_runs(con, "run_alpha", "run_beta")
        out = con.file.getvalue()
        for needle in (
            "⚠ infra",
            "⚠ 1 excluded",
            "Paired quality delta: +50.00 pts, 95% CI [",
            "3-tier exact sign test: p=1.0000",
            "Excluded infrastructure failures: 1 pair skipped: TC-03",
            "Discordant scenario IDs: 1 total: TC-01",
            "Inconclusive difference",
            "tool-eval-bench compare run_alpha run_beta --retest-diffs --trials 5",
            "tool-eval-bench run --scenarios-from-diff run_alpha run_beta --trials 5",
            "McNemar's test:",
        ):
            assert needle in out
        tc03_line = next(ln for ln in out.splitlines() if "TC-03" in ln and "skip" in ln)
        assert "⚠ infra" in tc03_line and "❌ 0" not in tc03_line

        pack_meta = [
            {
                "name": "priv",
                "scenario_count": 1,
                "scenario_ids": ["HO-01"],
                "content_hash": "deadbeef12345678",
            }
        ]
        ho_a = _stored_run(
            "ho_a",
            [_row("HO-01", points=0, summary=SECRET_PACK_SUMMARY, raw_log=SECRET_PACK_TRACE)],
            config_extra={"scenario_packs": pack_meta},
        )
        ho_b = _stored_run(
            "ho_b",
            [_row("HO-01", points=2, summary=SECRET_PACK_SUMMARY, raw_log=SECRET_PACK_TRACE)],
            config_extra={"scenario_packs": pack_meta},
        )
        _seed_db(tmp_path, monkeypatch, [ho_a, ho_b])
        ho_con = Console(file=StringIO(), width=140, no_color=True)
        compare_runs(ho_con, "ho_a", "ho_b")
        ho_out = ho_con.file.getvalue()
        assert (
            "HO-01" in ho_out
            and SECRET_PACK_TITLE not in ho_out
            and SECRET_PACK_SUMMARY not in ho_out
            and SECRET_PACK_TRACE not in ho_out
        )

        for pts_a, pts_b, fk, snippet in (
            ([2, 2], [2, 2], None, "Identical outcomes across all shared scenarios."),
            ([0] * 6, [2] * 6, None, "Statistically significant improvement"),
            ([2] * 6, [0] * 6, None, "Statistically significant regression"),
            ([0, 0], [2, 2], "server_error", "No shared non-infrastructure scenarios to compare."),
        ):
            _seed_db(
                tmp_path,
                monkeypatch,
                [
                    _stored_run(
                        "ra",
                        [
                            _row(f"TC-0{i + 1}", points=p, failure_kind=fk)
                            for i, p in enumerate(pts_a)
                        ],
                    ),
                    _stored_run(
                        "rb", [_row(f"TC-0{i + 1}", points=p) for i, p in enumerate(pts_b)]
                    ),
                ],
            )
            vc = Console(file=StringIO(), width=140, no_color=True)
            compare_runs(vc, "ra", "rb")
            assert snippet in vc.file.getvalue() and "single-run variance" not in vc.file.getvalue()

    def test_compare_runs_rounds_p_values_once_and_skips_non_object_rows(
        self, tmp_path, monkeypatch
    ):
        from tool_eval_bench.application import comparison

        real_mcnemar = comparison.compute_mcnemar_stats
        monkeypatch.setattr(
            comparison,
            "compute_mcnemar_stats",
            lambda *a: {**real_mcnemar(*a), "p_value": 0.4239502},
        )
        monkeypatch.setattr(comparison, "exact_two_sided_sign_p_value", lambda *_a: 0.4239502)
        ra = _stored_run("ra", [_row("TC-01", points=0), _row("TC-02", points=2)])
        rb = _stored_run("rb", [_row("TC-01", points=2), _row("TC-02", points=0)])
        rb["scores"]["scenario_results"] += ["TC-02", None]
        _seed_db(tmp_path, monkeypatch, [ra, rb])
        con = Console(file=StringIO(), width=140, no_color=True)
        compare_runs(con, "ra", "rb")
        out = con.file.getvalue()
        assert "sign test: p=0.4240" in out and "(p=0.4240)" in out and "0.4239" not in out
        rounded = build_run_comparison(ra, rb, bootstrap_samples=0)
        assert rounded["mcnemar"]["p_value"] == rounded["paired_stats"]["sign_p_value"] == 0.42395


class TestCompareRetestDiffsCli:
    def test_retest_diffs_trials_endpoints_zero_diffs_and_held_out(self, tmp_path, monkeypatch):
        run_a = _stored_run(
            "base_run",
            [_row("TC-01", points=2), _row("TC-04", points=0), _row("TC-70", points=1)],
            model="model-alpha",
            backend="vllm",
            config_extra={
                "temperature": 0.2,
                "max_turns": 6,
                "weight_by_difficulty": True,
                "system_prompt": "Be concise.",
                "scenario_variants": {"TC-01": {"locale": "de-DE", "seed": 99}},
            },
        )
        run_b = _stored_run(
            "cand_run",
            [_row("TC-01", points=2), _row("TC-04", points=2), _row("TC-70", points=2)],
            model="model-beta",
            backend="sglang",
            config_extra={
                "temperature": 0.4,
                "max_turns": 10,
                "locale": "fr-FR",
                "variant_seed": 12,
            },
        )
        _seed_db(tmp_path, monkeypatch, [run_a, run_b])
        recorded = []

        async def _fake_bench(_self, **kw):
            recorded.append(kw)
            is_b = kw["model"] == "model-beta"
            return _stored_run(
                f"trial_{len(recorded)}",
                [_row("TC-04", points=2 if is_b else 0), _row("TC-70", points=2 if is_b else 1)],
                model=kw["model"],
            )

        monkeypatch.setattr(
            "tool_eval_bench.application.service.BenchmarkService.run_benchmark", _fake_bench
        )
        out = _run_main(
            monkeypatch,
            [
                "tool-eval-bench",
                "compare",
                "base_run",
                "cand_run",
                "--retest-diffs",
                "--base-url-a",
                "http://host-a.local:8000",
                "--base-url-b",
                "http://host-b.local:8001",
                "--api-key-a",
                "key-a",
                "--api-key-b",
                "key-b",
            ],
        )
        assert len(recorded) == 10
        for c in recorded[:5]:
            assert (
                [s.id for s in c["scenarios"]],
                c["model"],
                c["backend"],
                c["base_url"],
                c["api_key"],
                c["max_turns"],
                c["locale"],
                c["variant_seed"],
                c["weight_by_difficulty"],
                c["system_prompt"],
            ) == (
                ["TC-04", "TC-70"],
                "model-alpha",
                "vllm",
                "http://host-a.local:8000",
                "key-a",
                6,
                "de-DE",
                99,
                True,
                "Be concise.",
            )
            assert c["temperature"] == pytest.approx(0.2)
        for c in recorded[5:]:
            assert (
                [s.id for s in c["scenarios"]],
                c["model"],
                c["backend"],
                c["base_url"],
                c["api_key"],
                c["max_turns"],
                c["locale"],
                c["variant_seed"],
                c["weight_by_difficulty"],
                c["system_prompt"],
            ) == (
                ["TC-04", "TC-70"],
                "model-beta",
                "sglang",
                "http://host-b.local:8001",
                "key-b",
                10,
                "fr-FR",
                12,
                False,
                None,
            )
            assert c["temperature"] == pytest.approx(0.4)
        assert all(
            s in out
            for s in (
                "Paired Discordant Re-Test Summary (k=5)",
                "TC-04",
                "TC-70",
                "0.00/2 (no / no)",
                "2.00/2 (yes / yes)",
                "Confirmed improvement",
            )
        )

        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("same_a", [_row("TC-01", points=2)]),
                _stored_run("same_b", [_row("TC-01", points=2)]),
            ],
        )
        called = False

        async def _unexpected(*_a, **_kw):
            nonlocal called
            called = True
            return {}

        monkeypatch.setattr(
            "tool_eval_bench.application.service.BenchmarkService.run_benchmark", _unexpected
        )
        assert (
            "have no discordant scenarios to re-test"
            in _run_main(
                monkeypatch, ["tool-eval-bench", "--compare", "same_a", "same_b", "--retest-diffs"]
            )
            and not called
        )

        pack_dir = _write_pack(tmp_path / "held_out_pack", "HO-77")
        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run(
                    "ho_a",
                    [
                        _row(
                            "HO-77",
                            points=0,
                            summary=SECRET_PACK_SUMMARY,
                            raw_log=SECRET_PACK_TRACE,
                        )
                    ],
                ),
                _stored_run(
                    "ho_b",
                    [
                        _row(
                            "HO-77",
                            points=2,
                            summary=SECRET_PACK_SUMMARY,
                            raw_log=SECRET_PACK_TRACE,
                        )
                    ],
                ),
            ],
        )
        err_buf = StringIO()
        with patch(
            "tool_eval_bench.cli.dispatch.Console",
            return_value=Console(file=err_buf, width=140, no_color=True),
        ):
            monkeypatch.setattr(
                "sys.argv",
                ["tool-eval-bench", "compare", "ho_a", "ho_b", "--retest-diffs", "--trials", "2"],
            )
            with pytest.raises(SystemExit) as exc:
                main()
        assert exc.value.code == 2 and "--scenario-pack" in err_buf.getvalue()

        async def _pack_run(_self, **kw):
            assert [s.id for s in kw["scenarios"]] == ["HO-77"] and kw["scenario_packs"] is not None
            return _stored_run(
                "ho_trial",
                [_row("HO-77", points=1, summary=SECRET_PACK_SUMMARY, raw_log=SECRET_PACK_TRACE)],
            )

        monkeypatch.setattr(
            "tool_eval_bench.application.service.BenchmarkService.run_benchmark", _pack_run
        )
        ok_out = _run_main(
            monkeypatch,
            [
                "tool-eval-bench",
                "compare",
                "ho_a",
                "ho_b",
                "--retest-diffs",
                "--trials",
                "2",
                "--scenario-pack",
                str(pack_dir),
            ],
        )
        assert (
            "HO-77" in ok_out
            and "Converged" in ok_out
            and SECRET_PACK_TITLE not in ok_out
            and SECRET_PACK_SUMMARY not in ok_out
            and SECRET_PACK_TRACE not in ok_out
        )

    @pytest.mark.parametrize(
        "argv",
        [
            ["tool-eval-bench", "compare", "a", "b", "--report", "--retest-diffs"],
            ["tool-eval-bench", "compare", "a", "b", "--base-url-a", "http://localhost:8000"],
            ["tool-eval-bench", "--compare", "a", "b", "--report", "--retest-diffs"],
            ["tool-eval-bench", "--base-url-b", "http://localhost:8000", "--dry-run"],
            ["tool-eval-bench", "compare", "a", "b", "--retest-diffs", "--trials", "0"],
            ["tool-eval-bench", "compare", "a", "b", "--retest-diffs", "--base-url", "ftp://bad"],
            ["tool-eval-bench", "compare", "missing_a", "b", "--retest-diffs"],
        ],
    )
    def test_retest_diffs_rejects_invalid_arguments_with_exit_2(self, tmp_path, monkeypatch, argv):
        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("a", [_row("TC-01", points=0)]),
                _stored_run("b", [_row("TC-01", points=2)]),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            _run_main(monkeypatch, argv)
        assert exc.value.code == 2

    def test_retest_diffs_outcomes_validation_repo_closing_and_opposite_direction(
        self, tmp_path, monkeypatch
    ):
        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("ra", [_row("TC-01", points=2)]),
                _stored_run("rb", [_row("TC-01", points=0)]),
            ],
        )
        con = Console(file=StringIO(), width=140, no_color=True)
        with pytest.raises(SystemExit) as eb:
            run_retest_diffs_command(
                argparse.Namespace(compare=["ra", "rb"], trials=True, json=False), con
            )
        assert eb.value.code == 2

        ok_args = _retest_args(
            ["ra", "rb"],
            trials=5,
            base_url_a="http://localhost:8001",
            base_url_b="http://localhost:8002",
            tmp_path=tmp_path,
        )
        seq = iter([0, 2, 0, 2, 1, 2, 0, 2, 0, 2])
        for fn, expected in (
            (
                lambda _s, **kw: _stored_run(
                    "t", [_row("TC-01", points=2 if kw["base_url"].endswith("8001") else 0)]
                ),
                "Confirmed regression",
            ),
            (
                lambda _s, **_kw: _stored_run(
                    "t_inf", [_row("TC-01", points=0, failure_kind="timeout")]
                ),
                "No gradable discordant scenarios",
            ),
            (
                lambda _s, **_kw: _stored_run("t_nsy", [_row("TC-01", points=next(seq))]),
                "Inconclusive across trials",
            ),
        ):

            async def _runner(self, _f=fn, **kw):
                return _f(self, **kw)

            monkeypatch.setattr(
                "tool_eval_bench.application.service.BenchmarkService.run_benchmark", _runner
            )
            c = Console(file=StringIO(), width=140, no_color=True)
            run_retest_diffs_command(ok_args, c)
            assert expected in c.file.getvalue()

        _seed_db(tmp_path, monkeypatch, [])
        with pytest.raises(SystemExit) as el:
            run_retest_diffs_command(
                argparse.Namespace(compare=["latest", "b"], trials=1, json=False), con
            )
        assert el.value.code == 2

        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("empty_r", []),
                _stored_run("bad_b", [_row("TC-01", points=2)], backend="not-a-backend"),
                _stored_run("good_r", [_row("TC-01", points=0)]),
            ],
        )
        for bad_ns in (
            argparse.Namespace(compare=["empty_r", "good_r"], trials=1, json=False),
            _retest_args(["good_r", "bad_b"], trials=1, base_url="http://localhost:8000"),
        ):
            with pytest.raises(SystemExit) as ex:
                run_retest_diffs_command(bad_ns, con)
            assert ex.value.code == 2

        db_path = _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("close_a", [_row("TC-01", points=0)]),
                _stored_run("close_b", [_row("TC-01", points=2)]),
            ],
        )
        opened = []

        class _TrackingRepo(RunRepository):
            def __init__(self, *args, **kwargs):
                self.closed = False
                kwargs.setdefault("db_path", db_path)
                super().__init__(*args, **kwargs)
                opened.append(self)

            def close(self):
                self.closed = True
                super().close()

        monkeypatch.setattr("tool_eval_bench.application.service.RunRepository", _TrackingRepo)

        async def _ok_trial(_self, **_kw):
            return _stored_run("t_ok", [_row("TC-01", points=2)])

        monkeypatch.setattr(
            "tool_eval_bench.application.service.BenchmarkService.run_benchmark", _ok_trial
        )
        cargs = _retest_args(
            ["close_a", "close_b"],
            trials=1,
            base_url="http://localhost:8000",
            redact_url=False,
            tmp_path=tmp_path,
        )
        run_retest_diffs_command(cargs, Console(file=StringIO(), width=140, no_color=True))
        assert len(opened) == 1 and opened[0].closed is True

        async def _boom_trial(_self, **_kw):
            raise RuntimeError("endpoint dropped connection")

        monkeypatch.setattr(
            "tool_eval_bench.application.service.BenchmarkService.run_benchmark", _boom_trial
        )
        with pytest.raises(SystemExit) as eboom:
            run_retest_diffs_command(cargs, Console(file=StringIO(), width=140, no_color=True))
        assert eboom.value.code == 1 and len(opened) == 2 and opened[1].closed is True

        ids = [f"TC-{i:03d}" for i in range(1, 101)]
        ra_opp = _stored_run(
            "opp_a", [_row(s, points=0 if i < 61 else 2) for i, s in enumerate(ids)]
        )
        rb_opp = _stored_run(
            "opp_b", [_row(s, points=1 if i < 61 else 0) for i, s in enumerate(ids)]
        )
        opp_c = Console(file=StringIO(), width=140, no_color=True)
        _render_retest_summary(
            opp_c,
            run_a=ra_opp,
            run_b=rb_opp,
            discordant_ids=ids,
            trial_runs_a=[ra_opp],
            trial_runs_b=[rb_opp],
            trials=1,
        )
        assert "Inconclusive across trials" in opp_c.file.getvalue()


class TestRunScenariosFromDiffCli:
    def test_from_diff_dry_run_zero_diffs_and_invalid_inputs(self, tmp_path, monkeypatch, capsys):
        ra = _stored_run(
            "diff_a",
            [
                _row("TC-01", points=2),
                _row("TC-05", points=0),
                _row("TC-70", points=1),
                _row("TC-09", points=0, failure_kind="timeout"),
            ],
        )
        rb = _stored_run(
            "diff_b",
            [
                _row("TC-01", points=2),
                _row("TC-05", points=1),
                _row("TC-70", points=2),
                _row("TC-09", points=2),
            ],
        )
        _seed_db(tmp_path, monkeypatch, [ra, rb])
        with pytest.raises(SystemExit) as exc0:
            _run_main(
                monkeypatch,
                [
                    "tool-eval-bench",
                    "run",
                    "--scenarios-from-diff",
                    "diff_a",
                    "diff_b",
                    "--dry-run",
                    "--json",
                ],
                capture_console=False,
            )
        assert exc0.value.code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["total_scenarios"] == 2 and [s["id"] for s in payload["scenarios"]] == [
            "TC-05",
            "TC-70",
        ]

        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("eq_a", [_row("TC-01", points=2)]),
                _stored_run("eq_b", [_row("TC-01", points=2)]),
            ],
        )
        with pytest.raises(SystemExit) as exj:
            _run_main(
                monkeypatch,
                ["tool-eval-bench", "run", "--scenarios-from-diff", "eq_a", "eq_b", "--json"],
                capture_console=False,
            )
        assert exj.value.code == 0
        jdata = json.loads(capsys.readouterr().out)
        assert (jdata["event"], jdata["discordant_scenario_ids"], jdata["verdict"]) == (
            "no_discordant_scenarios",
            [],
            "identical",
        )

        jout = tmp_path / "zero_diff.json"
        with pytest.raises(SystemExit) as exjf:
            _run_main(
                monkeypatch,
                [
                    "tool-eval-bench",
                    "run",
                    "--scenarios-from-diff",
                    "eq_a",
                    "eq_b",
                    "--json-file",
                    str(jout),
                ],
                capture_console=False,
            )
        assert (
            exjf.value.code == 0
            and json.loads(jout.read_text(encoding="utf-8"))["event"] == "no_discordant_scenarios"
        )

        buf = StringIO()
        with patch(
            "tool_eval_bench.cli.dispatch.Console",
            return_value=Console(file=buf, width=140, no_color=True),
        ):
            monkeypatch.setattr(
                "sys.argv", ["tool-eval-bench", "run", "--scenarios-from-diff", "eq_a", "eq_b"]
            )
            with pytest.raises(SystemExit) as exh:
                main()
        assert exh.value.code == 0 and "0 discordant scenarios" in buf.getvalue()

        _seed_db(
            tmp_path,
            monkeypatch,
            [
                _stored_run("d1", [_row("TC-01", points=0)]),
                _stored_run("d2", [_row("TC-01", points=2)]),
            ],
        )
        for bad_argv in (
            [
                "tool-eval-bench",
                "run",
                "--scenarios-from-diff",
                "missing_1",
                "missing_2",
                "--dry-run",
            ],
            [
                "tool-eval-bench",
                "run",
                "--scenarios-from-diff",
                "d1",
                "d2",
                "--scenarios",
                "TC-01",
                "--dry-run",
            ],
            ["tool-eval-bench", "--scenarios-from-diff", "d1", "d2", "--resume", "d1"],
        ):
            with pytest.raises(SystemExit) as ex2:
                _run_main(monkeypatch, bad_argv, capture_console=False)
            assert ex2.value.code == 2


class TestWebCompareAndComparisonExports:
    @pytest.mark.asyncio
    async def test_api_compare_paired_stats_redaction_and_dom_safety(self, tmp_path, monkeypatch):
        pack_meta = [
            {
                "name": "secret-pack",
                "scenario_count": 1,
                "scenario_ids": ["PACK-01"],
                "content_hash": "abcdef1234567890",
            }
        ]
        left = _stored_run(
            "web_left",
            [
                _row("TC-01", points=0),
                _row("TC-02", points=0, failure_kind="timeout"),
                _row("PACK-01", points=1, summary=SECRET_PACK_SUMMARY, raw_log=SECRET_PACK_TRACE),
            ],
            config_extra={"scenario_packs": pack_meta},
        )
        right = _stored_run(
            "web_right",
            [
                _row("TC-01", points=1),
                _row("TC-02", points=2),
                _row("PACK-01", points=2, summary=SECRET_PACK_SUMMARY, raw_log=SECRET_PACK_TRACE),
            ],
            config_extra={"scenario_packs": pack_meta},
        )
        _seed_db(tmp_path, monkeypatch, [left, right])

        async with web_client(create_app(token=TEST_TOKEN)) as client:
            resp = await client.get(
                "/api/compare", params={"left": "web_left", "right": "web_right"}
            )
            assert (
                resp.status_code == 200
                and SECRET_PACK_SUMMARY not in resp.text
                and SECRET_PACK_TRACE not in resp.text
            )
            data = resp.json()
            by_id = {d["scenario_id"]: d for d in data["deltas"]}
            assert (
                by_id["PACK-01"]["title"],
                by_id["PACK-01"]["a"]["raw_log"],
                by_id["PACK-01"]["b"]["raw_log"],
            ) == ("held out", "held out", "held out")
            paired = data["paired_stats"]
            assert "mcnemar" in data and (
                paired["shared_count"],
                paired["infra_excluded_ids"],
                paired["discordant_scenario_ids"],
                paired["improved_ids"],
                paired["regressed_ids"],
                paired["verdict"],
            ) == (
                2,
                ["TC-02"],
                ["TC-01", "PACK-01"],
                ["TC-01", "PACK-01"],
                [],
                "inconclusive_noise",
            )
            assert paired["mean_pct_delta"] == pytest.approx(50.0)

        js_src = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "tool_eval_bench"
            / "web"
            / "static"
            / "compare.js"
        ).read_text(encoding="utf-8")
        assert all(bad not in js_src for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML"))
        assert all(
            req in js_src
            for req in (
                "paired_stats",
                "ci95_low_pct",
                "discordant_scenario_ids",
                "--scenarios ",
                ".catch(() => {})",
            )
        )

    def test_build_run_comparison_and_leaderboard_export_formats(self):
        ra = _stored_run(
            "ra",
            [
                _row("TC-01", points=0, status="fail"),
                _row("TC-02", points=2, status="pass"),
                _row("TC-03", points=1, status="partial"),
            ],
        )
        rb = _stored_run(
            "rb",
            [
                _row("TC-01", points=2, status="pass"),
                _row("TC-02", points=0, status="fail", failure_kind="timeout"),
                _row("TC-03", points=1, status="partial"),
            ],
        )
        ra["metadata"]["eval_rubric_version"], rb["metadata"]["eval_rubric_version"] = "1", "2"
        cmp_data = build_run_comparison(ra, rb, bootstrap_samples=0)
        assert (
            cmp_data["summary"]["improved"],
            cmp_data["summary"]["regressed"],
            cmp_data["summary"]["unchanged"],
            cmp_data["summary"]["excluded"],
            cmp_data["summary"]["total_points_a"],
            cmp_data["summary"]["total_points_b"],
            cmp_data["summary"]["total_delta"],
        ) == (1, 0, 1, 1, 1, 3, 2)
        by_id = {d["scenario_id"]: d for d in cmp_data["deltas"]}
        assert by_id["TC-02"]["outcome"] == "excluded" and by_id["TC-02"]["points_delta"] is None
        assert any("Eval rubric version mismatch" in w for w in cmp_data["comparability_warnings"])

        from tool_eval_bench.application.comparison import DeltaOutcome

        ra_ext = _stored_run(
            "ra_ext",
            [
                _row("TC-01", points=2, status="pass"),
                _row("TC-02", points=2, status="pass"),
                _row("TC-03", points=True, status="pass"),  # type: ignore[arg-type]
            ],
        )
        rb_ext = _stored_run(
            "rb_ext",
            [
                _row("TC-01", points=0, status="fail"),
                _row("TC-03", points=0, status="fail"),
                _row("TC-04", points=2, status="pass"),
            ],
        )
        ext = build_run_comparison(ra_ext, rb_ext, bootstrap_samples=0)
        ext_by_id = {d["scenario_id"]: d for d in ext["deltas"]}
        assert ext_by_id["TC-01"]["outcome"] == DeltaOutcome.REGRESSED
        assert ext_by_id["TC-02"]["outcome"] == DeltaOutcome.REMOVED
        assert ext_by_id["TC-03"]["outcome"] == DeltaOutcome.UNCHANGED
        assert ext_by_id["TC-04"]["outcome"] == DeltaOutcome.ADDED
        assert (
            ext["summary"]["total_points_a"],
            ext["summary"]["total_points_b"],
            ext["summary"]["total_delta"],
        ) == (2, 0, -2)

        rows = [
            {
                "cohort_rank": 1,
                "model": "=CMD()",
                "run_id": "r1",
                "date": "2026-07-04",
                "final_score": 90,
                "rating": "Great",
                "total_points": 90,
                "max_points": 100,
                "passes": 45,
                "partials": 0,
                "fails": 5,
                "scenario_count": 50,
                "backend": "vllm",
                "total_tokens": 1200,
                "num_runs": 1,
                "cohort_label": "default [abc]",
                "cohort_fingerprint": "abc",
                "max_model_len": 0,
                "temperature": 0.0,
                "cat_scores": {"Safety": 95},
            }
        ]
        csv_body, csv_ct, csv_name = format_leaderboard_export(rows, "csv")
        assert csv_ct == "text/csv; charset=utf-8" and csv_name == "tool-eval-leaderboard.csv"
        parsed = list(csv.DictReader(io.StringIO(csv_body)))
        assert parsed[0]["model"] == "'=CMD()" and parsed[0]["max_model_len"] == "0"
        json_body, json_ct, _ = format_leaderboard_export(rows, "json")
        assert json_ct == "application/json; charset=utf-8" and json.loads(json_body)[0][
            "categories"
        ] == {"Safety": 95}
        with pytest.raises(ValueError, match="Unsupported"):
            format_leaderboard_export(rows, "xml")


@pytest.mark.parametrize(("regressed", "improved"), [(-1, 0), (0, -1), (-5, -3)])
def test_exact_two_sided_sign_p_value_rejects_negative_counts(
    regressed: int, improved: int
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        exact_two_sided_sign_p_value(regressed, improved)


def test_exact_two_sided_sign_p_value_edge_and_large_n() -> None:
    assert exact_two_sided_sign_p_value(0, 0) == 1.0
    assert exact_two_sided_sign_p_value(600, 600) == 1.0
    extreme = exact_two_sided_sign_p_value(0, 1200)
    assert math.isfinite(extreme) and 0.0 <= extreme < 1e-300
    p_lo = exact_two_sided_sign_p_value(550, 650)
    p_hi = exact_two_sided_sign_p_value(650, 550)
    assert p_lo == p_hi and 0.0 < p_lo < 1.0


@given(st.integers(0, 80), st.integers(0, 80))
@settings(max_examples=80, deadline=None)
def test_exact_two_sided_sign_p_value_properties(regressed: int, improved: int) -> None:
    p = exact_two_sided_sign_p_value(regressed, improved)
    assert math.isfinite(p) and 0.0 <= p <= 1.0
    assert p == exact_two_sided_sign_p_value(improved, regressed)
    if regressed == improved:
        assert p == 1.0


@pytest.mark.parametrize(
    ("pct_deltas", "mean_pct_delta"),
    [
        ([0.0, 50.0], math.nan),
        ([0.0, 50.0], math.inf),
        ([0.0, 50.0], -math.inf),
        ([0.0, math.nan], 0.0),
        ([0.0, math.inf], 0.0),
        ([0.0, -math.inf], 0.0),
    ],
)
def test_paired_bootstrap_ci95_non_finite_returns_zero_pair(
    pct_deltas: list[float], mean_pct_delta: float
) -> None:
    assert paired_bootstrap_ci95(
        pct_deltas, mean_pct_delta=mean_pct_delta, bootstrap_samples=100, seed=0
    ) == (0.0, 0.0)


@given(
    pct_deltas=st.lists(
        st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False), min_size=1, max_size=25
    ),
    bootstrap_samples=st.integers(1, 80),
    seed=st.integers(0, 1000),
)
@settings(max_examples=80, deadline=None)
def test_paired_bootstrap_ci95_properties(
    pct_deltas: list[float], bootstrap_samples: int, seed: int
) -> None:
    mean_delta = sum(pct_deltas) / len(pct_deltas)
    lo, hi = paired_bootstrap_ci95(
        pct_deltas, mean_pct_delta=mean_delta, bootstrap_samples=bootstrap_samples, seed=seed
    )
    assert (lo, hi) == paired_bootstrap_ci95(
        pct_deltas, mean_pct_delta=mean_delta, bootstrap_samples=bootstrap_samples, seed=seed
    )
    assert math.isfinite(lo) and math.isfinite(hi)
    low_bound, high_bound = min(pct_deltas), max(pct_deltas)
    tol = max(1e-9, max(abs(low_bound), abs(high_bound)) * 1e-9)
    assert low_bound - tol <= lo <= hi <= high_bound + tol
