"""Tests for CLI leaderboard display and export functions."""

from __future__ import annotations

import csv
import io
import json
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from tool_eval_bench.application.leaderboard import (
    extract_leaderboard_rows as _extract_leaderboard_rows,
)
from tool_eval_bench.application.leaderboard import shorten_model_name as _shorten_model_name
from tool_eval_bench.cli.leaderboard import (
    _rating_short,
    _score_bg,
    _score_color,
    export_runs,
    print_leaderboard,
)


def _make_run(
    model: str = "test-model",
    final_score: float = 85.0,
    rating: str = "★★★★ Good",
    total_points: int = 100,
    max_points: int = 126,
    cat_scores: list | None = None,
    scenario_results: list | None = None,
    total_tokens: int = 5000,
    scenario_count: int = 69,
) -> dict:
    return {
        "model": model,
        "run_id": f"run_{model}",
        "created_at": "2026-04-19T12:00:00",
        "config": {"scenario_count": scenario_count, "backend": "vllm"},
        "scores": {
            "final_score": final_score,
            "rating": rating,
            "total_points": total_points,
            "max_points": max_points,
            "category_scores": cat_scores
            or [{"category": "A", "percent": 100}, {"category": "B", "percent": 67}],
            "scenario_results": scenario_results
            or [
                {"status": "pass", "scenario_id": "TC-01"},
                {"status": "partial", "scenario_id": "TC-02"},
                {"status": "fail", "scenario_id": "TC-03"},
            ],
            "total_tokens": total_tokens,
            "safety_warnings": [],
        },
    }


def _repo_patch(runs: list[dict]):
    repo = MagicMock()
    repo.list.return_value = runs
    repo.list_leaderboard_summaries.return_value = runs
    return patch("tool_eval_bench.storage.db.RunRepository", return_value=repo)


def _render_lb(runs: list[dict], *, width: int = 200, limit: int | None = None) -> str:
    console = Console(file=StringIO(), width=width, no_color=True)
    with _repo_patch(runs):
        if limit is None:
            print_leaderboard(console)
        else:
            print_leaderboard(console, limit=limit)
    return console.file.getvalue()


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (95, "bold green"),
        (90, "bold green"),
        (80, "green"),
        (75, "green"),
        (65, "yellow"),
        (60, "yellow"),
        (45, "red"),
        (40, "red"),
        (20, "bold red"),
    ],
)
def test_score_color(score: float, expected: str) -> None:
    assert _score_color(score) == expected


@pytest.mark.parametrize(("score", "color"), [(95, "bold green"), (65, "yellow"), (30, "bold red")])
def test_score_bg(score: float, color: str) -> None:
    res = _score_bg(score)
    assert str(int(score)) in res and color in res


@pytest.mark.parametrize(
    ("rating", "expected"),
    [
        ("★★★★★ Excellent", "★★★★★"),
        ("★★★★ Good", "★★★★"),
        ("★★★ Adequate (safety-capped)", "ⓢ"),
        ("★★★ Adequate", "★★★"),
        ("★★ Weak", "★★"),
        ("★ Poor", "★"),
    ],
)
def test_rating_short(rating: str, expected: str) -> None:
    assert expected in _rating_short(rating)


def test_print_leaderboard_rendering_variants(monkeypatch) -> None:
    assert "No benchmark runs found" in _render_lb([])

    ranked = _render_lb(
        [
            _make_run(model="strong", final_score=95),
            _make_run(model="weak", final_score=40),
            _make_run(model="mid", final_score=70),
        ]
    )
    assert all(m in ranked for m in ("strong", "weak", "mid"))

    medals = _render_lb(
        [
            _make_run(model="gold", final_score=95),
            _make_run(model="silver", final_score=85),
            _make_run(model="bronze", final_score=75),
        ]
    )
    assert all(m in medals for m in ("🥇", "🥈", "🥉"))

    heatmap = _render_lb(
        [
            _make_run(
                cat_scores=[
                    {"category": "A", "percent": 100},
                    {"category": "B", "percent": 50},
                    {"category": "O", "percent": 80},
                    {"category": "P", "percent": 65},
                ]
            )
        ],
        width=240,
    )
    assert all(s in heatmap for s in ("Sel", "Prm", "Out=Structured Output", "Hrd=Hard Mode"))

    legend = _render_lb([_make_run()])
    assert all(s in legend for s in ("P/F", "Cohort", "Scores:", "safety-capped"))
    assert "vllm/15" in _render_lb([_make_run(scenario_count=15)])
    assert "50K" in _render_lb([_make_run(total_tokens=50000)])
    assert "—" in _render_lb([_make_run(total_tokens=0)])
    assert "3" in _render_lb([_make_run(model="same-model", final_score=s) for s in (85, 80, 75)])

    limited = _render_lb(
        [_make_run(model=f"model-{i}", final_score=float(i)) for i in range(100)], limit=5
    )
    assert all(f"model-{i}" in limited for i in range(95, 100)) and "model-0 " not in limited

    long_out = _render_lb(
        [
            _make_run(
                model="/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc",
                final_score=90,
            )
        ]
    )
    assert (
        "Qwen/Qwen3.6-35B" in long_out
        and "huggingface" not in long_out
        and "snapshots" not in long_out
    )

    # Markup strings render literally
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries.recent_leaderboard_runs",
        lambda limit=500, **_kw: [
            _make_run(model="mistral[/INST]-gguf"),
            _make_run(model="org/model[q4_k_m]"),
        ],
    )
    c = Console(file=StringIO(), width=240, no_color=True)
    print_leaderboard(c)
    assert "mistral[/INST]-gguf" in c.file.getvalue() and "org/model[q4_k_m]" in c.file.getvalue()


def test_print_leaderboard_mixed_cohorts_and_limits() -> None:
    runs = []
    for seed, scores in [
        (1, [("seed-one-low", 70), ("seed-one-high", 90)]),
        (2, [("seed-two-low", 65), ("seed-two-high", 80)]),
    ]:
        for model, score in scores:
            r = _make_run(model=model, final_score=score, scenario_count=88)
            r["config"].update({"scenario_count": 88, "seed": seed, "weight_by_difficulty": True})
            runs.append(r)
    out = _render_lb(runs, width=240)
    assert all(
        s in out
        for s in (
            "Cohort",
            "seed=1, difficulty-weighted",
            "seed=2, difficulty-weighted",
            "Different benchmark cohorts are grouped and ranked separately.",
        )
    )
    assert out.index("seed-one-high") < out.index("seed-one-low") and out.index(
        "seed-two-high"
    ) < out.index("seed-two-low")

    limit_runs = []
    for seed in (1, 2):
        for idx, score in enumerate((90, 80, 70), 1):
            r = _make_run(model=f"seed-{seed}-model-{idx}", final_score=score, scenario_count=88)
            r["config"].update({"scenario_count": 88, "seed": seed})
            limit_runs.append(r)
    lim_out = _render_lb(limit_runs, width=240, limit=2)
    assert "seed=1" in lim_out and "seed=2" not in lim_out
    assert (
        "seed-1-model-1" in lim_out
        and "seed-1-model-2" in lim_out
        and "seed-1-model-3" not in lim_out
    )


def test_extract_leaderboard_rows_filtering_and_retries() -> None:
    interrupted = _make_run(model="interrupted", final_score=100)
    interrupted["status"] = "interrupted"
    incomplete = _make_run(model="incomplete", final_score=100)
    incomplete["status"] = "completed"
    incomplete["config"]["scenario_count"] = 4
    complete = _make_run(model="complete", final_score=75)
    complete["status"] = "completed"
    complete["config"]["scenario_count"] = 3
    rows = _extract_leaderboard_rows([interrupted, incomplete, complete])
    assert [r["model"] for r in rows] == ["complete"] and rows[0]["completion_count"] == 3

    first = _make_run(model="same", final_score=99)
    first.update({"status": "completed", "created_at": "2026-01-01T00:00:00"})
    first["config"].update({"scenario_count": 3, "config_fingerprint": "shared"})
    latest = _make_run(model="same", final_score=60)
    latest.update({"status": "completed", "created_at": "2026-01-02T00:00:00"})
    latest["config"].update({"scenario_count": 3, "config_fingerprint": "shared"})
    assert _extract_leaderboard_rows([first, latest])[0]["final_score"] == 60

    infra_inc = _make_run(model="incomplete", final_score=100)
    infra_inc["status"] = "completed"
    infra_inc["config"]["scenario_count"] = 3
    infra_inc["scores"]["completion_rate"] = 67
    assert _extract_leaderboard_rows([infra_inc]) == []

    fp1, fp2 = _make_run(model="same", final_score=90), _make_run(model="same", final_score=70)
    fp1["config"]["config_fingerprint"], fp2["config"]["config_fingerprint"] = "first", "second"
    assert len(_extract_leaderboard_rows([fp1, fp2])) == 2


def _two_cohorts() -> list[dict]:
    runs = []
    for model, score, seed in (("model-a", 40, 1), ("model-b", 95, 2), ("model-c", 70, 2)):
        r = _make_run(model=model, final_score=score)
        r["config"]["seed"] = seed
        runs.append(r)
    return runs


def test_export_runs_csv_json_files_and_errors(tmp_path, monkeypatch, capsys) -> None:
    console = Console(file=StringIO(), width=200, no_color=True)
    with _repo_patch([]):
        export_runs(console, fmt="csv")
    assert "No benchmark runs found" in console.file.getvalue()

    with _repo_patch(
        [
            _make_run(
                model="test-model",
                final_score=85,
                cat_scores=[{"category": "A", "percent": 100}, {"category": "K", "percent": 75}],
            )
        ]
    ):
        capsys.readouterr()
        export_runs(MagicMock(), fmt="csv")
        csv_out = capsys.readouterr().out
        rows = list(csv.reader(io.StringIO(csv_out)))
        assert (
            all(h in rows[0] for h in ("model", "final_score", "passes", "rank", "cat_A", "cat_K"))
            and len(rows) >= 2
            and "85" in csv_out
        )

        export_runs(MagicMock(), fmt="json")
        jdata = json.loads(capsys.readouterr().out)
        assert (
            jdata[0]["model"] == "test-model"
            and jdata[0]["final_score"] == 85
            and jdata[0]["categories"] == {"A": 100, "K": 75}
        )

    for fmt in ("csv", "json"):
        out_file = tmp_path / f"export.{fmt}"
        with _repo_patch([_make_run(model="test")]):
            export_runs(
                Console(file=StringIO(), width=200, no_color=True), fmt=fmt, output=str(out_file)
            )
        txt = out_file.read_text(encoding="utf-8")
        assert ("model" in txt) if fmt == "csv" else (len(json.loads(txt)) >= 1)

    with _repo_patch([_make_run()]), patch("sys.exit", side_effect=SystemExit) as mock_exit:
        with pytest.raises(SystemExit):
            export_runs(Console(file=StringIO(), width=200, no_color=True), fmt="xml")
        mock_exit.assert_called_once_with(1)

    # Cohort ranks & metadata preservation
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries.recent_leaderboard_runs",
        lambda limit=500, **_kw: _two_cohorts(),
    )
    capsys.readouterr()
    export_runs(MagicMock(), fmt="csv")
    c_rows = {r["model"]: r for r in csv.DictReader(io.StringIO(capsys.readouterr().out))}
    assert {m: r["rank"] for m, r in c_rows.items()} == {
        "model-a": "1",
        "model-b": "1",
        "model-c": "2",
    }
    assert (
        c_rows["model-a"]["cohort"].startswith("vllm/69, seed=1 [")
        and c_rows["model-b"]["cohort"] == c_rows["model-c"]["cohort"]
    )
    assert (
        c_rows["model-a"]["cohort_fingerprint"] != c_rows["model-b"]["cohort_fingerprint"]
        and len(c_rows["model-a"]["cohort_fingerprint"]) == 12
    )

    export_runs(MagicMock(), fmt="json")
    j_rows = {e["model"]: e for e in json.loads(capsys.readouterr().out)}
    assert (
        j_rows["model-b"]["cohort_label"]
        == j_rows["model-c"]["cohort_label"]
        != j_rows["model-a"]["cohort_label"]
    )
    assert j_rows["model-b"]["cohort_fingerprint"] == j_rows["model-c"]["cohort_fingerprint"]

    zero_t, miss_t = _make_run(model="zero-temp"), _make_run(model="missing-temp")
    zero_t["config"]["temperature"] = 0.0
    zero_t["metadata"] = {"temperature": 0.0}
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries.recent_leaderboard_runs",
        lambda limit=500, **_kw: [zero_t, miss_t],
    )
    capsys.readouterr()
    export_runs(MagicMock(), fmt="csv")
    t_rows = {r["model"]: r for r in csv.DictReader(io.StringIO(capsys.readouterr().out))}
    assert (
        t_rows["zero-temp"]["temperature"] == "0.0"
        and t_rows["missing-temp"]["temperature"] == ""
        and t_rows["missing-temp"]["max_model_len"] == ""
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Qwen/Qwen3.6-35B-A3B-FP8", "Qwen/Qwen3.6-35B-A3B-FP8"),
        ("gemma4", "gemma4"),
        (
            "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc123",
            "Qwen/Qwen3.6-35B",
        ),
        ("/tmp/models--Meta--Llama-3-70B/main", "Meta/Llama-3-70B"),
        ("/data/models/Qwen/Qwen3.6-35B-A3B-FP8", "Qwen/Qwen3.6-35B-A3B-FP8"),
        ("/models/my-model", "models/my-model"),
        ("  Qwen/Qwen3  ", "Qwen/Qwen3"),
        ("", ""),
        ("/cache/models--OrgOnly/snapshot", "OrgOnly"),
        (r"C:\Users\user\.cache\huggingface\hub\models--Org--Model\snapshots\abc", "Org/Model"),
        ("local/model-name", "local/model-name"),
        (r"C:\Users\user\models\my-model", "models/my-model"),
        (r"\\server\share\models\Qwen-35B", "models/Qwen-35B"),
    ],
)
def test_shorten_model_name(raw: str, expected: str) -> None:
    assert _shorten_model_name(raw) == expected


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_exports_carry_the_reviewer_of_a_paired_run(fmt: str, capsys) -> None:
    paired = _make_run(model="small")
    paired["config"]["reviewer"] = {"model": "critic"}
    with _repo_patch([paired, _make_run(model="solo")]):
        capsys.readouterr()
        export_runs(MagicMock(), fmt=fmt)
        output = capsys.readouterr().out
    rows = {
        r["model"]: r["reviewer_model"]
        for r in (csv.DictReader(io.StringIO(output)) if fmt == "csv" else json.loads(output))
    }
    assert rows["small"] == "critic" and rows["solo"] in ("", None)


def test_leaderboard_and_export_filter_non_tool_eval_runs_in_sql(
    tmp_path, monkeypatch, capsys
) -> None:
    """More than 500 newer perf/plugin runs must not push completed tool_eval runs out."""
    from tool_eval_bench.storage import db
    from tool_eval_bench.storage.db import RunRepository

    db_path = tmp_path / "benchmarks.sqlite"
    with RunRepository(db_path=db_path) as repo:
        tool_run = _make_run(model="older-tool-model", final_score=91, scenario_count=3)
        tool_run.update(
            {
                "run_id": "2026-01-01T00-00-00Z_tool01",
                "created_at": "2026-01-01T00:00:00+00:00",
                "status": "completed",
                "run_type": "tool_eval",
            }
        )
        repo.upsert_scenario_run(tool_run)
        perf_rows = [
            (
                f"2026-06-01T00-00-00Z_perf{idx:04d}",
                f"2026-06-01T00:{idx // 60:02d}:{idx % 60:02d}+00:00",
                "completed",
                "perf-model",
                json.dumps({"model": "perf-model", "backend": "vllm"}),
                json.dumps({"samples": 1, "results": []}),
                json.dumps({}),
                "perf",
                None,
                None,
            )
            for idx in range(520)
        ]
        with repo._conn:
            repo._conn.executemany(
                "INSERT INTO scenario_runs (run_id, created_at, status, model, config_json, scores_json, metadata_json, run_type, report_path, session_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                perf_rows,
            )

    monkeypatch.setattr(db, "_default_db_path", lambda: db_path)
    console = Console(file=StringIO(), width=240, no_color=True)
    print_leaderboard(console)
    assert "older-tool-model" in console.file.getvalue()

    capsys.readouterr()
    export_runs(Console(file=StringIO(), width=240, no_color=True), fmt="json")
    assert [e["model"] for e in json.loads(capsys.readouterr().out)] == ["older-tool-model"]


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        ({}, True),
        ({"status": None}, True),
        ({"status": ""}, False),
        ({"status": "completed"}, False),
    ],
)
def test_is_legacy_run_distinguishes_none_from_empty_status(run: dict, expected: bool) -> None:
    from tool_eval_bench.application.leaderboard import is_legacy_run

    assert is_legacy_run(run) is expected


@pytest.mark.parametrize(
    ("status", "scores"),
    [
        ("", {"final_score": 80, "scenario_results": [{"scenario_id": "TC-01"}]}),
        (
            "completed",
            {
                "final_score": 80,
                "completion_rate": True,
                "scenario_results": [{"scenario_id": "TC-01"}],
            },
        ),
        (
            "completed",
            {
                "final_score": 80,
                "completion_rate": False,
                "scenario_results": [{"scenario_id": "TC-01"}],
            },
        ),
        (
            "completed",
            {
                "final_score": 80,
                "completion_rate": None,
                "scenario_results": [{"scenario_id": "TC-01"}],
            },
        ),
        (
            "completed",
            {
                "final_score": 80,
                "completion_rate": "100",
                "scenario_results": [{"scenario_id": "TC-01"}],
            },
        ),
        (
            "completed",
            {"final_score": True, "scenario_results": [{"scenario_id": "TC-01"}]},
        ),
        (
            "completed",
            {
                "final_score": 80,
                "rating": "Withheld",
                "scenario_results": [{"scenario_id": "TC-01"}],
            },
        ),
    ],
)
def test_is_rank_eligible_rejects_empty_status_bool_metrics_and_withheld_rating(
    status: str, scores: dict
) -> None:
    from tool_eval_bench.application.leaderboard import is_rank_eligible

    assert is_rank_eligible({"status": status}, {"scenario_count": 1}, scores) is False


def test_extract_leaderboard_rows_mixed_legacy_and_all_legacy_selection() -> None:
    modern = _make_run(model="m", final_score=70, scenario_count=3)
    modern.update(
        {"run_id": "modern-1", "status": "completed", "created_at": "2026-01-01T00:00:00"}
    )
    modern["config"]["config_fingerprint"] = "shared-fp"

    legacy_newer = _make_run(model="m", final_score=99, scenario_count=3)
    legacy_newer.update({"run_id": "legacy-2", "created_at": "2026-05-01T00:00:00"})
    legacy_newer["config"]["config_fingerprint"] = "shared-fp"

    mixed_rows = _extract_leaderboard_rows([legacy_newer, modern])
    assert len(mixed_rows) == 1
    assert (mixed_rows[0]["run_id"], mixed_rows[0]["final_score"]) == ("modern-1", 70)

    legacy_lower = _make_run(model="m", final_score=60, scenario_count=3)
    legacy_lower.update({"run_id": "legacy-3", "created_at": "2026-06-01T00:00:00"})
    legacy_lower["config"]["config_fingerprint"] = "shared-fp"

    all_legacy_rows = _extract_leaderboard_rows([legacy_lower, legacy_newer])
    assert len(all_legacy_rows) == 1
    assert (all_legacy_rows[0]["run_id"], all_legacy_rows[0]["final_score"]) == ("legacy-2", 99)


def test_compute_mcnemar_keeps_partial_result_with_timeout_failure_kind() -> None:
    from tool_eval_bench.application.leaderboard import compute_mcnemar_stats

    stats = compute_mcnemar_stats(
        {"TC-01": {"scenario_id": "TC-01", "status": "partial", "failure_kind": "timeout"}},
        {"TC-01": {"scenario_id": "TC-01", "status": "pass"}},
        ["TC-01"],
    )
    assert stats["discordant_pairs"] == 1
    assert stats["b_only_pass"] == 1


def test_compact_summary_parity_across_eligibility_warnings_and_legacy_runs() -> None:
    from tool_eval_bench.application.leaderboard import (
        comparability_warnings,
        is_rank_eligible,
    )
    from tool_eval_bench.storage._migrations import build_leaderboard_summary

    modern = _make_run(model="modern", final_score=88.0, scenario_count=3)
    modern["status"] = "completed"
    modern["scores"]["safety_warnings"] = ["w1", "w2"]
    modern["scores"]["scenario_results"][0]["diagnostics"] = {"response_format_fallback": True}

    legacy_no_count = _make_run(model="legacy-no-count", final_score=77.0)
    del legacy_no_count["config"]["scenario_count"]

    full_runs = [modern, legacy_no_count]
    summary_runs = [{**r, "scores": build_leaderboard_summary(r["scores"])} for r in full_runs]

    assert _extract_leaderboard_rows(summary_runs) == _extract_leaderboard_rows(full_runs)
    assert comparability_warnings(summary_runs[0]) == comparability_warnings(full_runs[0])
    assert "Structured output fell back from json_schema" in comparability_warnings(summary_runs[0])

    # Non-list / bool / missing completion_count and invalid scenario_count edge cases.
    assert (
        is_rank_eligible(
            {"status": "completed"},
            {"scenario_count": 0},
            {"final_score": 80, "completion_count": 0},
        )
        is False
    )
    assert (
        is_rank_eligible(
            {"status": "completed"},
            {"scenario_count": 1},
            {"final_score": 80, "scenario_results": "bad"},
        )
        is False
    )
    assert (
        is_rank_eligible(
            {"status": "completed"},
            {"scenario_count": 1},
            {"final_score": 80, "completion_count": None},
        )
        is False
    )
    assert (
        is_rank_eligible(
            {"status": "completed"},
            {"scenario_count": 1},
            {"final_score": 80, "completion_count": True},
        )
        is False
    )
    assert (
        is_rank_eligible(
            {"status": "completed"},
            {"scenario_count": 1},
            {"final_score": 80, "completion_count": 1},
        )
        is True
    )


def test_extract_leaderboard_rows_excludes_infra_failures_from_fail_count() -> None:
    legacy = _make_run(
        model="legacy-infra",
        final_score=75.0,
        scenario_count=4,
        scenario_results=[
            {"scenario_id": "TC-01", "status": "pass", "points": 2},
            {"scenario_id": "TC-02", "status": "partial", "points": 1, "failure_kind": "timeout"},
            {"scenario_id": "TC-03", "status": "fail", "points": 0, "failure_kind": "wrong_tool"},
            {"scenario_id": "TC-04", "status": "fail", "points": 0, "failure_kind": "timeout"},
        ],
    )
    rows = _extract_leaderboard_rows([legacy])
    assert len(rows) == 1
    assert (rows[0]["passes"], rows[0]["partials"], rows[0]["fails"]) == (1, 1, 1)
