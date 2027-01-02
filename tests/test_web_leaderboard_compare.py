"""Tests for the web UI leaderboard, CSV/JSON export, and head-to-head comparison routes."""

from __future__ import annotations

import csv
import io
from typing import Any

import pytest

from tests.web_support import TEST_TOKEN, web_client
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.web import create_app


def _make_completed_run(
    run_id: str,
    *,
    model: str,
    final_score: int,
    backend: str = "vllm",
    fingerprint: str = "fp-standard-15",
    results: list[dict[str, Any]] | None = None,
    include_pack: bool = False,
) -> dict[str, Any]:
    scenario_results = results or [
        {
            "scenario_id": "TC-01",
            "status": "pass",
            "points": 2,
            "summary": "Passed TC-01",
            "raw_log": f"trace for {model} TC-01",
            "duration_seconds": 1.0,
        },
        {
            "scenario_id": "TC-02",
            "status": "pass" if final_score >= 80 else "fail",
            "points": 2 if final_score >= 80 else 0,
            "summary": "Result TC-02",
            "raw_log": f"trace for {model} TC-02",
            "duration_seconds": 1.5,
        },
    ]
    packs: list[dict[str, Any]] = []
    if include_pack:
        scenario_results = [
            *scenario_results,
            {
                "scenario_id": "PACK-01",
                "status": "pass",
                "points": 2,
                "summary": "Private held-out summary",
                "raw_log": "PRIVATE HELD OUT TRACE",
                "duration_seconds": 2.0,
            },
        ]
        packs.append(
            {
                "name": "secret-pack",
                "scenario_count": 1,
                "scenario_ids": ["PACK-01"],
                "content_hash": "1234567890abcdef",
            }
        )

    return {
        "run_id": run_id,
        "status": "completed",
        "run_type": "tool_eval",
        "config": {
            "model": model,
            "backend": backend,
            "scenario_count": len(scenario_results),
            "config_fingerprint": fingerprint,
            "scenario_packs": packs or None,
        },
        "metadata": {
            "model": model,
            "backend": backend,
            "tool_version": "2.8.0",
            "git_sha": "abc1234",
            "engine_name": "vLLM",
            "quantization": "fp8",
        },
        "scores": {
            "final_score": final_score,
            "rating": "★★★★ Good" if final_score >= 75 else "★★ Weak",
            "total_points": sum(r["points"] for r in scenario_results),
            "max_points": 2 * len(scenario_results),
            "completion_rate": 100,
            "total_tokens": 4000,
            "category_scores": [
                {"category": "A", "label": "Tool Selection", "percent": final_score},
            ],
            "scenario_results": scenario_results,
        },
    }


@pytest.fixture()
def leaderboard_db(tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T100000Z_qwen",
                model="/models/models--Qwen--Qwen3-32B/snapshots/123",
                final_score=92,
                fingerprint="fp-qwen",
            )
        )
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T110000Z_llama",
                model="meta-llama/Llama-3.3-70B",
                final_score=50,
                fingerprint="fp-llama",
            )
        )
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T120000Z_pack",
                model="google/gemini-2.5-pro",
                final_score=95,
                fingerprint="fp-gemini-pack",
                include_pack=True,
            )
        )
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    return db_path


@pytest.mark.asyncio
async def test_leaderboard_groups_cohorts_and_filters(leaderboard_db: str) -> None:
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get("/api/leaderboard")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["rows"]) == 3
        assert len(data["cohorts"]) == 2  # standard 2-scenario cohort + held-out pack cohort
        assert data["categories"] == ["A"]

        models = {r["display_model"]: r for r in data["rows"]}
        assert "Qwen/Qwen3-32B" in models
        assert models["Qwen/Qwen3-32B"]["cohort_rank"] == 1
        assert models["meta-llama/Llama-3.3-70B"]["cohort_rank"] == 2

        # Filter by search query
        q_resp = await client.get("/api/leaderboard", params={"q": "Qwen3-32B"})
        assert q_resp.status_code == 200
        assert len(q_resp.json()["rows"]) == 1

        # Filter by cohort fingerprint
        cohort_fp = models["Qwen/Qwen3-32B"]["cohort_fingerprint"]
        c_resp = await client.get("/api/leaderboard", params={"cohort": cohort_fp})
        assert c_resp.status_code == 200
        assert len(c_resp.json()["rows"]) == 2


@pytest.mark.asyncio
async def test_export_endpoint_serves_csv_and_json(leaderboard_db: str) -> None:
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        json_resp = await client.get("/api/export", params={"format": "json"})
        assert json_resp.status_code == 200
        assert "application/json" in json_resp.headers["content-type"]
        exported = json_resp.json()
        assert len(exported) == 3

        csv_resp = await client.get("/api/export", params={"format": "csv"})
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        assert len(rows) == 3
        assert "cat_A" in rows[0]

        bad_resp = await client.get("/api/export", params={"format": "xml"})
        assert bad_resp.status_code == 400


@pytest.mark.asyncio
async def test_compare_endpoint_computes_deltas_mcnemar_and_redacts_held_out(
    leaderboard_db: str,
) -> None:
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get(
            "/api/compare",
            params={
                "left": "20261014T110000Z_llama",
                "right": "20261014T120000Z_pack",
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["config_mismatch"] is True
        assert any("scenario_count" in d for d in payload["config_diffs"])
        assert payload["summary"]["improved"] == 1
        assert payload["summary"]["unchanged"] == 1
        assert payload["mcnemar"]["discordant_pairs"] == 1
        assert payload["mcnemar"]["b_only_pass"] == 1

        deltas = {d["scenario_id"]: d for d in payload["deltas"]}
        assert "scenario_results" not in payload["run_a"]["scores"]
        assert "scenario_results" not in payload["run_b"]["scores"]
        assert deltas["TC-02"]["outcome"] == "improved"
        assert deltas["TC-02"]["points_delta"] == 2
        assert deltas["PACK-01"]["outcome"] == "added"
        assert deltas["PACK-01"]["title"] == "held out"
        assert deltas["PACK-01"]["b"]["raw_log"] == "held out"
        assert "PRIVATE HELD OUT TRACE" not in resp.text

        no_traces = await client.get(
            "/api/compare",
            params={
                "left": "20261014T110000Z_llama",
                "right": "20261014T120000Z_pack",
                "include_traces": "0",
            },
        )
        assert no_traces.status_code == 200
        nt_deltas = {d["scenario_id"]: d for d in no_traces.json()["deltas"]}
        assert "raw_log" not in nt_deltas["TC-02"]["a"]
        assert "raw_log" not in nt_deltas["TC-02"]["b"]

        # Missing params -> 400, unknown run -> 404
        assert (await client.get("/api/compare", params={"left": "only-one"})).status_code == 400
        assert (
            await client.get(
                "/api/compare", params={"left": "unknown", "right": "20261014T100000Z_qwen"}
            )
        ).status_code == 404
        assert (
            await client.get(
                "/api/compare", params={"left": "20261014T100000Z_qwen", "right": "unknown"}
            )
        ).status_code == 404


@pytest.mark.asyncio
async def test_leaderboard_and_export_filter_before_window_so_non_tool_runs_do_not_evict_scores(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T090000Z_target",
                model="Qwen/Qwen3-32B",
                final_score=91,
                fingerprint="fp-target",
            )
        )
        # Insert more newer non-eligible rows (perf, plugin, interrupted) than the window.
        for idx in range(4):
            repo.upsert_scenario_run(
                {
                    "run_id": f"20261014T10000{idx}Z_perf{idx}",
                    "status": "completed",
                    "run_type": "perf",
                    "model": "Qwen/Qwen3-32B",
                    "config": {"model": "Qwen/Qwen3-32B", "backend": "vllm"},
                    "metadata": {},
                    "scores": {"samples": 2, "results": []},
                }
            )
        for idx in range(3):
            repo.upsert_scenario_run(
                {
                    "run_id": f"20261014T11000{idx}Z_gsm{idx}",
                    "status": "completed",
                    "run_type": "gsm8k",
                    "model": "Qwen/Qwen3-32B",
                    "config": {"model": "Qwen/Qwen3-32B", "backend": "vllm"},
                    "metadata": {},
                    "scores": {"accuracy": 85.0},
                }
            )
        for idx in range(3):
            interrupted = _make_completed_run(
                f"20261014T12000{idx}Z_int{idx}",
                model="Qwen/Qwen3-32B",
                final_score=0,
                fingerprint="fp-target",
            )
            interrupted["status"] = "interrupted"
            repo.upsert_scenario_run(interrupted)

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    monkeypatch.setattr("tool_eval_bench.web.app._LEADERBOARD_WINDOW", 5)

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        lb = await client.get("/api/leaderboard")
        assert lb.status_code == 200
        assert [r["run_id"] for r in lb.json()["rows"]] == ["20261014T090000Z_target"]

        exp_json = await client.get("/api/export", params={"format": "json"})
        assert exp_json.status_code == 200
        assert [r["run_id"] for r in exp_json.json()] == ["20261014T090000Z_target"]

        exp_csv = await client.get("/api/export", params={"format": "csv"})
        assert exp_csv.status_code == 200
        csv_rows = list(csv.DictReader(io.StringIO(exp_csv.text)))
        assert [r["run_id"] for r in csv_rows] == ["20261014T090000Z_target"]


@pytest.mark.asyncio
async def test_compare_surfaces_comparability_warnings_when_rubric_locale_dirty_or_incomplete(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    db_path = str(tmp_path / "benchmarks.sqlite")
    run_a = _make_completed_run(
        "20261014T100000Z_a",
        model="Qwen/Qwen3-8B",
        final_score=100,
        fingerprint="fp-shared",
    )
    run_a["metadata"].update(
        {
            "eval_rubric_version": "rubric-v1",
            "locale_version": "en-v1",
            "git_sha": "abc1234-dirty",
        }
    )

    run_b = _make_completed_run(
        "20261014T110000Z_b",
        model="Qwen/Qwen3-8B",
        final_score=50,
        fingerprint="fp-shared",
    )
    run_b["status"] = "interrupted"
    run_b["scores"]["completion_rate"] = 50.0
    run_b["metadata"].update(
        {
            "eval_rubric_version": "rubric-v2",
            "locale_version": "de-v2",
            "git_sha": "def5678",
        }
    )

    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(run_a)
        repo.upsert_scenario_run(run_b)

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get(
            "/api/compare",
            params={"left": "20261014T100000Z_a", "right": "20261014T110000Z_b"},
        )
        assert resp.status_code == 200
        warnings = resp.json()["paired_stats"]["comparability_warnings"]

    assert any("dirty git working tree" in w for w in warnings), warnings
    assert any("Incomplete run" in w for w in warnings), warnings
    assert any("Eval rubric version mismatch" in w for w in warnings), warnings
    assert any("Locale version mismatch" in w for w in warnings), warnings

    compare_js = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tool_eval_bench"
        / "web"
        / "static"
        / "compare.js"
    ).read_text(encoding="utf-8")
    assert "comparability_warnings" in compare_js


@pytest.mark.asyncio
async def test_leaderboard_invalid_limit_and_backend_filter(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T100000Z_vllm",
                model="Qwen/Qwen3-8B",
                final_score=90,
                backend="vllm",
                fingerprint="fp-vllm",
            )
        )
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T110000Z_sglang",
                model="Qwen/Qwen3-8B",
                final_score=85,
                backend="sglang",
                fingerprint="fp-sglang",
            )
        )
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        assert (await client.get("/api/leaderboard", params={"limit": "nope"})).status_code == 400
        sg = await client.get("/api/leaderboard", params={"backend": "SGLANG"})
        assert sg.status_code == 200
        assert [r["run_id"] for r in sg.json()["rows"]] == ["20261014T110000Z_sglang"]


@pytest.mark.asyncio
async def test_compare_rejects_non_scenario_runs_and_handles_removed_and_regressed_deltas(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T100000Z_left",
                model="Qwen/Qwen3-8B",
                final_score=100,
                fingerprint="fp-left",
                results=[
                    {
                        "scenario_id": "TC-01",
                        "status": "pass",
                        "points": 2,
                        "duration_seconds": 1.0,
                    },
                    {
                        "scenario_id": "TC-02",
                        "status": "pass",
                        "points": 2,
                        "duration_seconds": 1.0,
                    },
                ],
            )
        )
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T110000Z_right",
                model="Qwen/Qwen3-8B",
                final_score=0,
                fingerprint="fp-right",
                results=[
                    {
                        "scenario_id": "TC-01",
                        "status": "fail",
                        "points": 0,
                        "duration_seconds": 1.5,
                    },
                ],
            )
        )
        repo.upsert_scenario_run(
            {
                "run_id": "20261014T120000Z_perf",
                "status": "completed",
                "run_type": "perf",
                "model": "Qwen/Qwen3-8B",
                "config": {"model": "Qwen/Qwen3-8B", "backend": "vllm"},
                "metadata": {},
                "scores": {"samples": 1, "results": []},
            }
        )
        # Same standard config keys but different fingerprints -> generic diff fallback.
        repo.upsert_scenario_run(
            _make_completed_run(
                "20261014T130000Z_fp_only",
                model="Qwen/Qwen3-8B",
                final_score=100,
                fingerprint="fp-other",
                results=[
                    {
                        "scenario_id": "TC-01",
                        "status": "pass",
                        "points": 2,
                        "duration_seconds": 1.0,
                    },
                    {
                        "scenario_id": "TC-02",
                        "status": "pass",
                        "points": 2,
                        "duration_seconds": 1.0,
                    },
                ],
            )
        )
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        non_sc = await client.get(
            "/api/compare",
            params={"left": "20261014T100000Z_left", "right": "20261014T120000Z_perf"},
        )
        assert non_sc.status_code == 400
        assert "scenario results" in non_sc.json()["error"]

        one_sided = await client.get(
            "/api/compare",
            params={"left": "20261014T100000Z_left", "right": "20261014T110000Z_right"},
        )
        assert one_sided.status_code == 200
        payload = one_sided.json()
        assert payload["summary"]["regressed"] == 1
        by_id = {d["scenario_id"]: d for d in payload["deltas"]}
        assert by_id["TC-01"]["outcome"] == "regressed"
        assert by_id["TC-01"]["points_delta"] == -2
        assert by_id["TC-02"]["outcome"] == "removed"
        assert by_id["TC-02"]["b"] is None

        fp_only = await client.get(
            "/api/compare",
            params={"left": "20261014T100000Z_left", "right": "20261014T130000Z_fp_only"},
        )
        assert fp_only.status_code == 200
        assert fp_only.json()["config_diffs"] == ["config fingerprints differ"]


@pytest.mark.asyncio
async def test_web_compare_handles_null_points_without_500(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    out_dir = str(tmp_path / "runs")
    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)

    with RunRepository(db_path=db_path) as repo:
        for idx, pts in (("run-a", None), ("run-b", 2)):
            repo.upsert_scenario_run(
                {
                    "run_id": idx,
                    "run_type": "tool_eval",
                    "status": "completed",
                    "config": {"model": idx, "backend": "vllm", "base_url": "http://***:8000"},
                    "metadata": {"model": idx},
                    "scores": {
                        "final_score": 0 if pts is None else 100,
                        "scenario_results": [
                            {
                                "scenario_id": "TC-01",
                                "status": "fail" if pts is None else "pass",
                                "points": pts,
                            }
                        ],
                    },
                }
            )

    app = create_app(output_dir=out_dir, token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get("/api/compare", params={"left": "run-a", "right": "run-b"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["total_points_a"] == 0
        assert body["summary"]["total_points_b"] == 2
        assert body["summary"]["total_delta"] == 2


@pytest.mark.asyncio
async def test_csv_export_neutralizes_formula_injection_in_web_and_cli_without_touching_numbers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from tests.web_support import AUTH_HEADERS
    from tool_eval_bench.application.leaderboard import _sanitize_csv_cell
    from tool_eval_bench.cli import leaderboard

    db_path = str(tmp_path / "benchmarks.sqlite")
    out_dir_runs = str(tmp_path / "runs")
    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)

    # Unit-level boundary check on helper behavior for numbers, booleans, empty, and prefixes.
    assert _sanitize_csv_cell("=1+1") == "'=1+1"
    assert _sanitize_csv_cell("+SUM(A1:A2)") == "'+SUM(A1:A2)"
    assert _sanitize_csv_cell("-2+3") == "'-2+3"
    assert _sanitize_csv_cell("@IMP") == "'@IMP"
    assert _sanitize_csv_cell("\ttabbed") == "'\ttabbed"
    assert _sanitize_csv_cell("\rcr") == "'\rcr"
    assert _sanitize_csv_cell("\n=1+1") == "'\n=1+1"
    assert _sanitize_csv_cell(" =1+1") == "' =1+1"
    assert _sanitize_csv_cell("  +SUM(A1:A2)") == "'  +SUM(A1:A2)"
    assert _sanitize_csv_cell(" \t-2+3") == "' \t-2+3"
    assert _sanitize_csv_cell("\u00a0=1+1") == "'\u00a0=1+1"
    assert _sanitize_csv_cell(" safe") == " safe"
    assert _sanitize_csv_cell("safe-model") == "safe-model"
    assert _sanitize_csv_cell("") == ""
    assert _sanitize_csv_cell(-42) == -42
    assert _sanitize_csv_cell(-0.25) == -0.25

    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            {
                "run_id": "csv-formula-run",
                "run_type": "tool_eval",
                "status": "completed",
                "config": {
                    "model": "=CMD|' /C calc'!A0",
                    "backend": "@gateway",
                    "base_url": "http://***:8000",
                    "scenario_count": 1,
                    "temperature": 0.0,
                },
                "metadata": {
                    "model": "=CMD|' /C calc'!A0",
                    "engine_name": "+vLLM",
                    "engine_version": "-0.8.5",
                    "quantization": "\tAWQ",
                    "server_model_root": "\r/models/qwen",
                    "tool_version": "0.1.0",
                    "max_model_len": 32768,
                    "temperature": 0.0,
                },
                "scores": {
                    "final_score": 85,
                    "rating": "★★★★ Good",
                    "total_points": 17,
                    "max_points": 20,
                    "total_tokens": 1024,
                    "scenario_results": [{"scenario_id": "TC-01", "status": "pass", "points": 2}],
                    "category_scores": [{"category": "A", "percent": 85.0}],
                },
            }
        )
        repo.upsert_scenario_run(
            {
                "run_id": "csv-ws-formula-run",
                "run_type": "tool_eval",
                "status": "completed",
                "config": {
                    "model": "ws-model",
                    "backend": "vllm",
                    "base_url": "http://***:8000",
                    "scenario_count": 1,
                    "temperature": 0.0,
                },
                "metadata": {
                    "model": "ws-model",
                    "engine_name": "vLLM",
                    "engine_version": "\n=1+1",
                    "server_model_root": " =1+1",
                    "temperature": 0.0,
                },
                "scores": {
                    "final_score": 80,
                    "rating": "★★★★ Good",
                    "total_points": 16,
                    "max_points": 20,
                    "total_tokens": 512,
                    "scenario_results": [{"scenario_id": "TC-01", "status": "pass", "points": 2}],
                    "category_scores": [{"category": "A", "percent": 80.0}],
                },
            }
        )
        repo.upsert_scenario_run(
            {
                "run_id": "csv-clean-run",
                "run_type": "tool_eval",
                "status": "completed",
                "config": {
                    "model": "qwen2.5-7b",
                    "backend": "vllm",
                    "base_url": "http://***:8000",
                    "scenario_count": 1,
                    "temperature": 0.2,
                },
                "metadata": {
                    "model": "qwen2.5-7b",
                    "engine_name": "vLLM",
                    "engine_version": "0.8.5",
                    "quantization": "FP8",
                    "server_model_root": "/models/qwen2.5-7b",
                    "temperature": 0.2,
                },
                "scores": {
                    "final_score": 90,
                    "rating": "★★★★★ Excellent",
                    "total_points": 18,
                    "max_points": 20,
                    "total_tokens": 900,
                    "scenario_results": [{"scenario_id": "TC-01", "status": "pass", "points": 2}],
                    "category_scores": [{"category": "A", "percent": 90.0}],
                },
            }
        )

    # 1. Web CSV and JSON export.
    app = create_app(token=TEST_TOKEN, output_dir=out_dir_runs)
    async with web_client(app) as client:
        csv_resp = await client.get("/api/export?format=csv", headers=AUTH_HEADERS)
        assert csv_resp.status_code == 200
        web_rows = {r["run_id"]: r for r in csv.DictReader(io.StringIO(csv_resp.text))}

        json_resp = await client.get("/api/export?format=json", headers=AUTH_HEADERS)
        assert json_resp.status_code == 200
        json_rows = {r["run_id"]: r for r in json_resp.json()}

    formula_row = web_rows["csv-formula-run"]
    assert formula_row["model"].startswith("'=CMD")
    assert formula_row["backend"] == "'@gateway"
    assert formula_row["cohort"].startswith("'@gateway/1")
    assert formula_row["engine_name"] == "'+vLLM"
    assert formula_row["engine_version"] == "'-0.8.5"
    assert formula_row["quantization"] == "'\tAWQ"
    assert formula_row["server_model_root"] == "'\r/models/qwen"
    assert formula_row["final_score"] == "85"
    assert formula_row["temperature"] == "0.0"

    clean_row = web_rows["csv-clean-run"]
    assert clean_row["model"] == "qwen2.5-7b"
    assert clean_row["engine_name"] == "vLLM"
    assert clean_row["final_score"] == "90"
    assert clean_row["temperature"] == "0.2"
    ws_row = web_rows["csv-ws-formula-run"]
    assert ws_row["engine_version"].startswith("'\n=1+1")
    assert ws_row["server_model_root"].startswith("' =1+1")

    # JSON export preserves raw strings without spreadsheet quoting.
    assert json_rows["csv-formula-run"]["model"] == "=CMD|' /C calc'!A0"

    # 2. CLI CSV export + bracketed output path escaping.
    out_dir = tmp_path / "dir[bold]"
    out_dir.mkdir(parents=True)
    out_csv = out_dir / "export[1].csv"
    cli_buf = io.StringIO()
    cli_console = Console(file=cli_buf, width=140, no_color=True)
    leaderboard.export_runs(cli_console, fmt="csv", output=str(out_csv))
    cli_out = cli_buf.getvalue().replace("\n", "")
    assert "dir[bold]" in cli_out
    assert "export[1].csv" in cli_out

    raw_csv = out_csv.read_bytes()
    assert b"\r\r\n" not in raw_csv
    assert b'"\'\n=1+1"' in raw_csv

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        cli_rows = {r["run_id"]: r for r in csv.DictReader(fh)}
    assert cli_rows["csv-formula-run"]["model"].startswith("'=CMD")
    assert cli_rows["csv-formula-run"]["engine_name"] == "'+vLLM"
    assert cli_rows["csv-formula-run"]["engine_version"] == "'-0.8.5"
    assert cli_rows["csv-formula-run"]["quantization"] == "'\tAWQ"
    assert cli_rows["csv-clean-run"]["model"] == "qwen2.5-7b"
    assert cli_rows["csv-clean-run"]["final_score"] == "90"
    assert cli_rows["csv-ws-formula-run"]["engine_version"].startswith("'\n=1+1")
    assert cli_rows["csv-ws-formula-run"]["server_model_root"].startswith("' =1+1")


def test_compare_and_leaderboard_js_state_guards_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    state_url = (static_dir / "state.js").as_uri()
    compare_url = (static_dir / "compare.js").as_uri()
    lb_url = (static_dir / "leaderboard.js").as_uri()

    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ this.children.push(c); return c; }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) this.children.push(n);
        }},
      }};
    }}
    const root = makeEl("div");
    const cmpWs = makeEl("div"); cmpWs.id = "compare-workspace";
    const lbWs = makeEl("div"); lbWs.id = "leaderboard-workspace";
    root.appendChild(cmpWs);
    root.appendChild(lbWs);
    function findById(node, id) {{
      if (node.id === id) return node;
      for (const c of node.children || []) {{
        const f = findById(c, id);
        if (f) return f;
      }}
      return null;
    }}
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      createElement: makeEl,
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      getElementById: (id) => findById(root, id),
      querySelectorAll: () => [],
      scrollingElement: {{ scrollTop: 0 }},
    }};

    const deferred = [];
    globalThis.fetch = (url) => new Promise((resolve) => deferred.push({{ url, resolve }}));

    const {{ state }} = await import({json.dumps(state_url)});
    const cmp = await import({json.dumps(compare_url)});
    const lb = await import({json.dumps(lb_url)});

    // W6.1 + W6.2: stale compare fetch ignored; fallback <option> added for ID outside 200-run window; empty clears stale state.
    state.launcherSchema = {{ categories: [{{ id: "A", label: "Cat A" }}] }};
    state.compare.leftId = "outside-old-run";
    state.compare.rightId = "r-new";
    const flush = async () => {{
      for (let i = 0; i < 8; i++) await Promise.resolve();
    }};
    const c1 = cmp.loadCompareView();
    const c2 = cmp.loadCompareView();
    const runReqs = deferred.filter((d) => d.url.startsWith("/api/runs?"));
    runReqs[1].resolve({{
      ok: true, status: 200,
      json: async () => ({{ runs: [{{ run_id: "r-new", model: "qwen", status: "completed", scenario_count: 1, created_at: "2026-10-14T10:00:00Z" }}] }})
    }});
    await flush();
    const cmpReqs = deferred.filter((d) => d.url.startsWith("/api/compare?"));
    cmpReqs[0].resolve({{
      ok: true, status: 200,
      json: async () => ({{
        run_a: {{ run_id: "outside-old-run", model: "old-qwen", final_score: 80 }},
        run_b: {{ run_id: "r-new", model: "qwen", final_score: 90 }},
        summary: {{ improved: 1, regressed: 0, unchanged: 0, total_points_a: 2, total_points_b: 4, total_delta: 2, score_a: 80, score_b: 90, score_delta: 10 }},
        mcnemar: {{ discordant_pairs: 1, significant: false, p_value: 0.5, chi2: 0.4, a_only_pass: 0, b_only_pass: 1 }},
        paired_stats: {{ verdict: "inconclusive_noise", shared_count: 1, mean_pct_delta: 10, ci95_low_pct: -5, ci95_high_pct: 25, sign_p_value: 1 }},
        deltas: [],
      }})
    }});
    await c2;
    // Now resolve stale first /api/runs response.
    runReqs[0].resolve({{
      ok: true, status: 200,
      json: async () => ({{ runs: [{{ run_id: "stale-run", model: "stale", status: "completed", scenario_count: 1 }}] }})
    }});
    await c1;
    if (state.compare.runs[0]?.run_id !== "r-new") throw new Error("W6.1 failed: stale compare runs overwrote newer");
    const leftSel = findById(root, "cmp-left-select");
    if (!leftSel || !leftSel.children.some((o) => o.value === "outside-old-run")) {{
      throw new Error("W6.2 failed: missing fallback option for ID outside 200-run window");
    }}
    // Empty tool runs clears stale comparison and IDs.
    const c3 = cmp.loadCompareView();
    deferred.pop().resolve({{ ok: true, status: 200, json: async () => ({{ runs: [] }}) }});
    await c3;
    if (state.compare.leftId !== "" || state.compare.rightId !== "" || state.compare.payload !== null || state.compare.phase !== "idle") {{
      throw new Error("W6.2 failed: stale compare IDs/comparison not cleared on empty");
    }}

    // W7.1 + W7.2: leaderboard error preserves #lb-cohort-select and #lb-search-input; stale fetch dropped.
    const l1 = lb.loadLeaderboardView();
    const l2 = lb.loadLeaderboardView();
    const lbReqs = deferred.filter((d) => d.url.startsWith("/api/leaderboard?"));
    lbReqs[1].resolve({{ ok: false, status: 500, json: async () => ({{ error: "DB busy" }}) }});
    await l2;
    const cohortSel = findById(root, "lb-cohort-select");
    const searchInp = findById(root, "lb-search-input");
    if (!cohortSel || !searchInp || !findById(root, "lb-results")) {{
      throw new Error("W7.2 failed: error wiped leaderboard controls");
    }}
    lbReqs[0].resolve({{ ok: true, status: 200, json: async () => ({{ rows: [{{ run_id: "stale", model: "stale", cohort_rank: 1, cohort_fingerprint: "fp", cohort_label: "lbl", passes: 1, partials: 0, fails: 0 }}], cohorts: [], categories: [] }}) }});
    await l1;
    if (!findById(root, "lb-results").children.length || findById(root, "lb-results").children[0].className !== "empty") {{
      throw new Error("W7.1 failed: stale leaderboard response overwrote newer error");
    }}

    // Multi-cohort tables must each get fresh <abbr> header nodes (not moved to the last table).
    lb.renderLeaderboardView(
      {{
        rows: [
          {{ run_id: "r1", model: "m1", display_model: "m1", cohort_rank: 1, cohort_fingerprint: "c1", cohort_label: "Cohort 1", passes: 1, partials: 0, fails: 0, cat_scores: {{ A: 100 }} }},
          {{ run_id: "r2", model: "m2", display_model: "m2", cohort_rank: 1, cohort_fingerprint: "c2", cohort_label: "Cohort 2", passes: 1, partials: 0, fails: 0, cat_scores: {{ A: 80 }} }},
        ],
        cohorts: [
          {{ cohort_fingerprint: "c1", cohort_label: "Cohort 1", count: 1 }},
          {{ cohort_fingerprint: "c2", cohort_label: "Cohort 2", count: 1 }},
        ],
        categories: ["A"],
      }},
      {{ categories: [{{ id: "A", label: "Tool Selection" }}] }}
    );
    const collectTags = (node, tag, acc = []) => {{
      if (node.tagName === tag) acc.push(node);
      for (const c of node.children || []) collectTags(c, tag, acc);
      return acc;
    }};
    const abbrs = collectTags(findById(root, "lb-results"), "ABBR");
    if (abbrs.length !== 2 || abbrs[0] === abbrs[1]) {{
      throw new Error("Multi-cohort header bug: expected 2 distinct ABBR nodes, got " + abbrs.length);
    }}

    // Client-side cohort filtering performs 0 extra /api/leaderboard requests.
    state.leaderboard.phase = "ready";
    state.leaderboard.error = null;
    state.leaderboard.data = {{
      rows: [
        {{ run_id: "r1", model: "m1", display_model: "m1", cohort_rank: 1, cohort_fingerprint: "c1", cohort_label: "Cohort 1", passes: 1, partials: 0, fails: 0, cat_scores: {{ A: 100 }} }},
        {{ run_id: "r2", model: "m2", display_model: "m2", cohort_rank: 1, cohort_fingerprint: "c2", cohort_label: "Cohort 2", passes: 1, partials: 0, fails: 0, cat_scores: {{ A: 80 }} }},
      ],
      cohorts: [
        {{ cohort_fingerprint: "c1", cohort_label: "Cohort 1", count: 1 }},
        {{ cohort_fingerprint: "c2", cohort_label: "Cohort 2", count: 1 }},
      ],
      categories: ["A"],
    }};
    const reqsBefore = deferred.length;
    findById(root, "lb-cohort-select").listeners.change[0]({{ target: {{ value: "c1" }} }});
    if (deferred.length !== reqsBefore) {{
      throw new Error("Expected 0 extra fetches on cohort change");
    }}
    if (collectTags(findById(root, "lb-results"), "TR").length !== 2) {{
      throw new Error("Expected 1 header row + 1 filtered row");
    }}

    // Compare dropdown/swap reuses cached state.compare.runs without refetching /api/runs.
    state.compare.runs = [
      {{ run_id: "cmp1", model: "m1", status: "completed", scenario_count: 1 }},
      {{ run_id: "cmp2", model: "m2", status: "completed", scenario_count: 1 }},
    ];
    state.compare.leftId = "cmp1";
    state.compare.rightId = "cmp2";
    const beforeSwap = deferred.length;
    const swapLoad = cmp.loadCompareView({{ refreshRuns: false }});
    const newReqs = deferred.slice(beforeSwap);
    if (newReqs.some((d) => d.url.startsWith("/api/runs?"))) {{
      throw new Error("Expected no /api/runs refetch when refreshRuns=false");
    }}
    newReqs[0].resolve({{ ok: true, status: 200, json: async () => ({{ run_a: {{ run_id: "cmp1", model: "m1" }}, run_b: {{ run_id: "cmp2", model: "m2" }}, summary: {{ improved: 0, regressed: 0, unchanged: 1, total_points_a: 2, total_points_b: 2, total_delta: 0 }}, mcnemar: {{ discordant_pairs: 0 }}, paired_stats: {{ verdict: "identical" }}, deltas: [] }}) }});
    await swapLoad;

    const collectText = (node) => {{
      let out = node.textContent || "";
      for (const c of node.children || []) out += " " + collectText(c);
      return out;
    }};

    // Finding #11: default picker avoids self-compare; loading clears stale payload; pair change resets filter & expanded; same-run pick skips /api/compare; run-list refresh failure shows banner over cached runs.
    state.compare.runs = [
      {{ run_id: "cmp1", model: "m1", status: "completed", scenario_count: 1 }},
      {{ run_id: "cmp2", model: "m2", status: "completed", scenario_count: 1 }},
    ];
    state.compare.leftId = "cmp2";
    state.compare.rightId = "";
    const defStart = deferred.length;
    const defLoad = cmp.loadCompareView({{ refreshRuns: false }});
    if (state.compare.leftId !== "cmp2" || state.compare.rightId !== "cmp1") {{
      throw new Error("Finding #11 failed: default picker caused self-compare");
    }}
    if (state.compare.phase !== "loading" || state.compare.payload !== null || !collectText(cmpWs).includes("Loading comparison")) {{
      throw new Error("Finding #11 failed: loading phase did not clear stale payload");
    }}
    deferred[defStart].resolve({{ ok: true, status: 200, json: async () => ({{ run_a: {{ run_id: "cmp2", model: "m2" }}, run_b: {{ run_id: "cmp1", model: "m1" }}, summary: {{ improved: 0, regressed: 0, unchanged: 1, total_points_a: 2, total_points_b: 2, total_delta: 0 }}, mcnemar: {{ discordant_pairs: 0 }}, paired_stats: {{ verdict: "identical" }}, deltas: [] }}) }});
    await defLoad;

    state.compareFilter = "regressed";
    state.expandedCompareScenarios.add("TC-01");
    state.compare.leftId = "cmp1";
    state.compare.rightId = "cmp1";
    const beforeSelf = deferred.length;
    await cmp.loadCompareView({{ refreshRuns: false }});
    if (
      deferred.length !== beforeSelf ||
      state.compare.phase !== "idle" ||
      state.compare.payload !== null ||
      state.compareFilter !== "all" ||
      state.expandedCompareScenarios.size !== 0 ||
      !collectText(cmpWs).includes("Choose two different runs to compare.")
    ) {{
      throw new Error("Finding #11 failed: self-compare guard or pair-change reset failed");
    }}

    state.compare.leftId = "cmp1";
    state.compare.rightId = "cmp2";
    const beforeErrRefresh = deferred.length;
    const errRefreshLoad = cmp.loadCompareView({{ refreshRuns: true }});
    deferred[beforeErrRefresh].resolve({{ ok: false, status: 500, json: async () => ({{ error: "DB offline" }}) }});
    await flush();
    deferred[beforeErrRefresh + 1].resolve({{ ok: true, status: 200, json: async () => ({{ run_a: {{ run_id: "cmp1", model: "m1" }}, run_b: {{ run_id: "cmp2", model: "m2" }}, summary: {{ improved: 0, regressed: 0, unchanged: 1, total_points_a: 2, total_points_b: 2, total_delta: 0 }}, mcnemar: {{ discordant_pairs: 0 }}, paired_stats: {{ verdict: "identical" }}, deltas: [] }}) }});
    await errRefreshLoad;
    if (
      state.compare.phase !== "ready" ||
      state.compare.error !== "DB offline" ||
      !collectText(cmpWs).includes("Could not refresh runs list: DB offline")
    ) {{
      throw new Error("Finding #11 failed: run-list refresh error banner missing over cached runs");
    }}

    // Finding #15: error clears stale cohorts; debounced search does not refetch in error or loading phases.
    const scheduledTimers = [];
    const origSetTimeout = globalThis.setTimeout;
    const origClearTimeout = globalThis.clearTimeout;
    globalThis.setTimeout = (fn) => {{
      scheduledTimers.push(fn);
      return scheduledTimers.length;
    }};
    globalThis.clearTimeout = () => {{}};
    try {{
      state.leaderboard.data = null;
      state.leaderboard.cohorts = [{{ cohort_fingerprint: "stale-c", cohort_label: "Stale", count: 1 }}];
      const beforeLbErr = deferred.length;
      const lbErrLoad = lb.loadLeaderboardView();
      deferred[beforeLbErr].resolve({{ ok: false, status: 500, json: async () => ({{ error: "LB down" }}) }});
      await lbErrLoad;
      if (state.leaderboard.phase !== "error" || state.leaderboard.cohorts.length !== 0) {{
        throw new Error("Finding #15 failed: stale cohorts not cleared on error");
      }}
      const inputEl = findById(root, "lb-search-input");
      const reqsAtError = deferred.length;
      inputEl.listeners.input[0]({{ target: {{ value: "qwen" }} }});
      scheduledTimers.pop()();
      if (deferred.length !== reqsAtError) {{
        throw new Error("Finding #15 failed: debounced search refetched during error phase");
      }}
      const lbLoading = lb.loadLeaderboardView();
      const reqsWhileLoading = deferred.length;
      inputEl.listeners.input[0]({{ target: {{ value: "llama" }} }});
      scheduledTimers.pop()();
      if (state.leaderboard.phase !== "loading" || deferred.length !== reqsWhileLoading) {{
        throw new Error("Finding #15 failed: debounced search refetched during loading phase");
      }}
      deferred[reqsWhileLoading - 1].resolve({{
        ok: true, status: 200,
        json: async () => ({{ rows: [], cohorts: [{{ cohort_fingerprint: "fresh-c", cohort_label: "Fresh", count: 0 }}], categories: [] }})
      }});
      await lbLoading;
      if (state.leaderboard.phase !== "ready" || state.leaderboard.cohorts[0]?.cohort_fingerprint !== "fresh-c") {{
        throw new Error("Finding #15 failed: leaderboard did not recover to ready state");
      }}
    }} finally {{
      globalThis.setTimeout = origSetTimeout;
      globalThis.clearTimeout = origClearTimeout;
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_compare_excludes_infrastructure_failures_from_summary_and_deltas(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        repo.upsert_scenario_run(
            _make_completed_run(
                "cmp-infra-a",
                model="Qwen/Qwen3-8B",
                final_score=50,
                fingerprint="fp-infra",
                results=[
                    {"scenario_id": "TC-01", "status": "fail", "points": 0},
                    {
                        "scenario_id": "TC-02",
                        "status": "fail",
                        "points": 0,
                        "failure_kind": "timeout",
                    },
                    {"scenario_id": "TC-03", "status": "pass", "points": 2},
                ],
            )
        )
        repo.upsert_scenario_run(
            _make_completed_run(
                "cmp-infra-b",
                model="Qwen/Qwen3-8B",
                final_score=100,
                fingerprint="fp-infra",
                results=[
                    {"scenario_id": "TC-01", "status": "pass", "points": 2},
                    {"scenario_id": "TC-02", "status": "pass", "points": 2},
                    {"scenario_id": "TC-03", "status": "pass", "points": 2},
                ],
            )
        )
    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        resp = await client.get(
            "/api/compare", params={"left": "cmp-infra-a", "right": "cmp-infra-b"}
        )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["summary"]["improved"] == 1
    assert payload["summary"]["regressed"] == 0
    assert payload["summary"]["unchanged"] == 1
    assert payload["summary"]["excluded"] == 1
    assert payload["paired_stats"]["shared_count"] == 2
    assert payload["paired_stats"]["infra_excluded_ids"] == ["TC-02"]
    assert payload["mcnemar"]["discordant_pairs"] == 1
    by_id = {d["scenario_id"]: d for d in payload["deltas"]}
    assert by_id["TC-02"]["outcome"] == "excluded"
    assert by_id["TC-02"]["points_delta"] is None
    assert by_id["TC-02"]["duration_delta"] is None


def test_leaderboard_a11y_button_and_compare_lazy_trace_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    state_url = (static_dir / "state.js").as_uri()
    compare_url = (static_dir / "compare.js").as_uri()
    lb_url = (static_dir / "leaderboard.js").as_uri()

    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        get nextSibling() {{
          if (!this.parentNode) return null;
          const idx = this.parentNode.children.indexOf(this);
          return idx >= 0 ? this.parentNode.children[idx + 1] || null : null;
        }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        insertBefore(node, ref) {{
          node.parentNode = this;
          const idx = ref ? this.children.indexOf(ref) : -1;
          if (idx >= 0) this.children.splice(idx, 0, node);
          else this.children.push(node);
          return node;
        }},
        remove() {{
          if (!this.parentNode) return;
          const idx = this.parentNode.children.indexOf(this);
          if (idx >= 0) this.parentNode.children.splice(idx, 1);
          this.parentNode = null;
        }},
        replaceChildren(...nodes) {{
          this.children = [];
          for (const n of nodes) if (n) this.appendChild(n);
        }},
        contains(target) {{
          if (target === this) return true;
          return this.children.some((c) => c.contains?.(target));
        }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        focus() {{ focusCalls.push(this.dataset?.runId || this.id || this.tagName); }},
      }};
    }}
    function matchesSel(el, sel) {{
      if (sel.includes(" ")) {{
        const [parentSel, childSel] = sel.split(" ", 2);
        return matchesSel(el, parentSel) && queryAll(el, childSel).length > 0;
      }}
      if (sel.startsWith(".")) return String(el.className || "").split(/\\s+/).includes(sel.slice(1));
      const m = sel.match(/^\\[data-([a-z-]+)="([^"]+)"\\]$/);
      if (m) {{
        const key = m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        return el.dataset?.[key] === m[2];
      }}
      return false;
    }}
    function queryAll(node, sel, acc = []) {{
      if (sel.includes(" ")) {{
        const [pSel, cSel] = sel.split(" ", 2);
        for (const p of queryAll(node, pSel)) queryAll(p, cSel, acc);
        return acc;
      }}
      for (const c of node.children || []) {{
        if (matchesSel(c, sel)) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    const focusCalls = [];
    const root = makeEl("div");
    const cmpWs = makeEl("div"); cmpWs.id = "compare-workspace";
    const lbWs = makeEl("div"); lbWs.id = "leaderboard-workspace";
    root.appendChild(cmpWs);
    root.appendChild(lbWs);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      createElement: makeEl,
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t), children: [] }}),
      getElementById: (id) => findById(root, id),
      querySelectorAll: () => [],
      activeElement: null,
      scrollingElement: {{ scrollTop: 0 }},
    }};

    const calls = [];
    globalThis.fetch = async (url) => {{
      calls.push(url);
      if (url.startsWith("/api/compare?")) {{
        return {{
          ok: true, status: 200,
          json: async () => ({{
            run_a: {{ run_id: "run-a", model: "org/alpha", final_score: 50 }},
            run_b: {{ run_id: "run-b", model: "org/beta", final_score: 100 }},
            summary: {{ improved: 1, regressed: 0, unchanged: 0, total_points_a: 0, total_points_b: 2, total_delta: 2, score_a: 50, score_b: 100, score_delta: 50 }},
            mcnemar: {{ discordant_pairs: 1, significant: false, p_value: 1, chi2: 0, a_only_pass: 0, b_only_pass: 1 }},
            paired_stats: {{ verdict: "inconclusive_noise", shared_count: 1, mean_pct_delta: 100, ci95_low_pct: 100, ci95_high_pct: 100, sign_p_value: 1 }},
            deltas: [
              {{ scenario_id: "TC-01", title: "One", outcome: "improved", points_delta: 2, duration_delta: 0.1, a: {{ status: "fail", points: 0 }}, b: {{ status: "pass", points: 2 }} }},
              {{ scenario_id: "TC-ONLY-B", title: "Only B", outcome: "unchanged", points_delta: null, duration_delta: null, a: null, b: {{ status: "fail", points: 0 }} }},
              {{ scenario_id: "PACK-01", title: "held out", outcome: "unchanged", points_delta: 0, duration_delta: 0, a: {{ status: "pass", points: 2, held_out: true }}, b: {{ status: "pass", points: 2, held_out: true }} }},
            ],
          }}),
        }};
      }}
      if (url === "/api/runs/run-a/scenarios/TC-01/trace") {{
        return {{ ok: true, status: 200, json: async () => ({{ run_id: "run-a", scenario_id: "TC-01", raw_log: "TRACE-A", held_out: false }}) }};
      }}
      if (url === "/api/runs/run-b/scenarios/TC-01/trace") {{
        return {{ ok: true, status: 200, json: async () => ({{ run_id: "run-b", scenario_id: "TC-01", raw_log: "TRACE-B", held_out: false }}) }};
      }}
      if (url === "/api/runs/run-b/scenarios/TC-ONLY-B/trace") {{
        return {{ ok: false, status: 502, json: async () => ({{ error: "trace boom" }}) }};
      }}
      throw new Error("Unexpected url " + url);
    }};

    const {{ state }} = await import({json.dumps(state_url)});
    const lb = await import({json.dumps(lb_url)});
    const cmp = await import({json.dumps(compare_url)});

    const opened = [];
    lb.initLeaderboard({{ openRun: (id) => opened.push(id) }});
    const lbData = {{
      rows: [
        {{ run_id: "r1", model: "Qwen/Qwen3-8B", reviewer_model: "critic-7b", cohort_rank: 1, cohort_fingerprint: "c1", cohort_label: "Cohort 1", passes: 1, partials: 0, fails: 0, cat_scores: {{ A: 90 }} }},
        {{ run_id: "r2", model: "Llama-3", cohort_rank: 2, cohort_fingerprint: "c1", cohort_label: "Cohort 1", passes: 0, partials: 1, fails: 0, cat_scores: {{ A: 50 }} }},
        {{ run_id: "r3", model: "hf/meta/Llama-3.1", cohort_rank: 3, cohort_fingerprint: "c1", cohort_label: "Cohort 1", passes: 0, partials: 0, fails: 1, cat_scores: {{ A: 0 }} }},
      ],
      cohorts: [{{ cohort_fingerprint: "c1", cohort_label: "Cohort 1", count: 3 }}],
      categories: ["A"],
    }};
    const schema = {{ categories: [{{ id: "A", label: "Tool Selection" }}] }};
    lb.renderLeaderboardView(lbData, schema);
    const lbRows = queryAll(findById(root, "lb-results"), ".lb-row");
    if (lbRows.length !== 3) throw new Error("Expected 3 lb rows");
    if (lbRows[0].attributes.tabindex !== undefined || lbRows[0].listeners.keydown) {{
      throw new Error("lb-row must not carry tabindex or keydown");
    }}
    if (lbRows[0].dataset.runId !== undefined) {{
      throw new Error("dataset.runId must live on the button, not tr");
    }}
    const btn1 = lbRows[0].querySelector(".lb-model-btn");
    const btn2 = lbRows[1].querySelector(".lb-model-btn");
    const btn3 = lbRows[2].querySelector(".lb-model-btn");
    if (!btn1 || btn1.attributes.type !== "button" || btn1.dataset.runId !== "r1") {{
      throw new Error("Expected accessible button with dataset.runId=r1");
    }}
    // WCAG 2.5.3 Label in Name: accessible name starts with space-separated visible .org and .name text.
    for (const [btn, expected] of [
      [btn1, "Qwen Qwen3-8B, open run with reviewer critic-7b"],
      [btn2, "Llama-3, open run"],
      [btn3, "meta Llama-3.1, open run"],
    ]) {{
      const visible = btn.children.map((c) => c.textContent).filter(Boolean).join(" ");
      const aria = btn.attributes["aria-label"] || "";
      if (!aria.startsWith(visible)) {{
        throw new Error(`Label in Name mismatch: visible="${{visible}}", aria-label="${{aria}}"`);
      }}
      if (aria !== expected) {{
        throw new Error(`Unexpected aria-label: got "${{aria}}", expected "${{expected}}"`);
      }}
    }}
    // Clicking inside button ignores tr.onclick; clicking non-button cell opens run.
    lbRows[0].listeners.click[0]({{ target: {{ closest: (s) => (s === "button" ? btn1 : null) }} }});
    if (opened.length !== 0) throw new Error("tr.onclick should ignore clicks inside button");
    lbRows[0].listeners.click[0]({{ target: {{ closest: () => null }} }});
    if (opened.join(",") !== "r1") throw new Error("tr.onclick should open run on cell click");
    btn1.listeners.click[0]();
    if (opened.join(",") !== "r1,r1") throw new Error("button onclick should open run");

    // preserveFocus restores focus to the runId button across re-render.
    globalThis.document.activeElement = btn1;
    lb.renderLeaderboardView(lbData, schema);
    if (focusCalls.at(-1) !== "r1") {{
      throw new Error("preserveFocus did not restore focus to r1 button");
    }}
    if (!queryAll(findById(root, "lb-results"), ".cat-legend").length) {{
      throw new Error("Expected shared cat-legend in leaderboard");
    }}

    // Compare requests include_traces=0 and patches row DOM in place with lazy trace fetch + cache.
    state.compare.runs = [
      {{ run_id: "run-a", model: "org/alpha", status: "completed", scenario_count: 2 }},
      {{ run_id: "run-b", model: "org/beta", status: "completed", scenario_count: 2 }},
    ];
    state.compare.leftId = "run-a";
    state.compare.rightId = "run-b";
    await cmp.loadCompareView({{ refreshRuns: false }});
    if (!calls[0].includes("include_traces=0")) {{
      throw new Error("Compare must request include_traces=0, got " + calls[0]);
    }}
    const headBefore = cmpWs.querySelector(".page-head");
    const cmpRow = cmpWs.querySelector('[data-scenario-id="TC-01"]');
    cmpRow.querySelector(".disclosure").listeners.click[0]();
    for (let i = 0; i < 16; i++) await Promise.resolve();
    if (cmpWs.querySelector(".page-head") !== headBefore) {{
      throw new Error("Expanding compare row rebuilt workspace instead of patching row");
    }}
    const preA = cmpWs.querySelector('[data-detail-for="TC-01"] [data-trace-side="a"]');
    const preB = cmpWs.querySelector('[data-detail-for="TC-01"] [data-trace-side="b"]');
    if (preA.textContent !== "TRACE-A" || preA.attributes["aria-busy"] !== undefined) {{
      throw new Error("Compare side A trace not patched cleanly");
    }}
    if (preB.textContent !== "TRACE-B" || preB.attributes["aria-busy"] !== undefined) {{
      throw new Error("Compare side B trace not patched cleanly");
    }}
    if (
      preA.attributes["role"] !== "group" ||
      preA.attributes["tabindex"] !== "0" ||
      preA.attributes["aria-label"] !== "Baseline A trace for TC-01" ||
      preB.attributes["role"] !== "group" ||
      preB.attributes["tabindex"] !== "0" ||
      preB.attributes["aria-label"] !== "Candidate B trace for TC-01"
    ) {{
      throw new Error("Compare trace <pre> elements missing role=group, tabindex=0, or aria-label");
    }}
    const traceFetches = calls.filter((u) => u.endsWith("/trace")).length;
    cmpRow.querySelector(".disclosure").listeners.click[0]();
    cmpRow.querySelector(".disclosure").listeners.click[0]();
    if (calls.filter((u) => u.endsWith("/trace")).length !== traceFetches || traceFetches !== 2) {{
      throw new Error("Compare re-expand should hit trace cache");
    }}

    // Missing side A preserves fallback text without fetching, and side B error clears aria-busy.
    const onlyBRow = cmpWs.querySelector('[data-scenario-id="TC-ONLY-B"]');
    onlyBRow.querySelector(".disclosure").listeners.click[0]();
    const onlyBPreA = cmpWs.querySelector('[data-detail-for="TC-ONLY-B"] [data-trace-side="a"]');
    const onlyBPreB = cmpWs.querySelector('[data-detail-for="TC-ONLY-B"] [data-trace-side="b"]');
    if (onlyBPreA.textContent !== "Not present in run A" || onlyBPreA.attributes["aria-busy"] !== undefined) {{
      throw new Error("Compare missing side A fallback broken");
    }}
    if (onlyBPreB.attributes["aria-busy"] !== "true") {{
      throw new Error("Compare side B should set aria-busy while fetching");
    }}
    for (let i = 0; i < 16; i++) await Promise.resolve();
    if (
      onlyBPreB.attributes["aria-busy"] !== undefined ||
      !onlyBPreB.textContent.includes("Could not load trace: trace boom")
    ) {{
      throw new Error("Compare error transition failed to clear aria-busy or render error copy");
    }}
    if (calls.some((u) => u.includes("run-a/scenarios/TC-ONLY-B"))) {{
      throw new Error("Compare must not fetch trace for missing run A entry");
    }}

    const packRow = cmpWs.querySelector('[data-scenario-id="PACK-01"]');
    packRow.querySelector(".disclosure").listeners.click[0]();
    if (cmpWs.querySelector('[data-detail-for="PACK-01"] [data-trace-side="a"]').textContent !== "held out") {{
      throw new Error("Compare held-out row should display held out");
    }}
    if (calls.some((u) => u.includes("PACK-01"))) {{
      throw new Error("Compare held-out row must not fetch trace");
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_leaderboard_cache_hits_and_invalidates_on_write(
    leaderboard_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.application import run_queries

    calls: list[list[dict[str, Any]]] = []
    orig_recent = run_queries.recent_leaderboard_runs

    def _counting_recent(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        result = orig_recent(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr("tool_eval_bench.web.routes.recent_leaderboard_runs", _counting_recent)
    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        assert (await client.get("/api/leaderboard")).status_code == 200
        assert len(calls) == 1
        assert calls[0] and all(
            "scenario_results" not in (run.get("scores") or {}) for run in calls[0]
        )
        assert (await client.get("/api/leaderboard", params={"q": "Qwen"})).status_code == 200
        assert (await client.get("/api/export", params={"format": "csv"})).status_code == 200
        assert len(calls) == 1

        with RunRepository(db_path=leaderboard_db) as repo:
            repo.upsert_scenario_run(
                _make_completed_run(
                    "20261014T130000Z_new",
                    model="mistral/Mistral-7B",
                    final_score=77,
                    fingerprint="fp-new",
                )
            )
        refreshed = await client.get("/api/leaderboard")
        assert refreshed.status_code == 200
        assert len(calls) == 2
        assert len(refreshed.json()["rows"]) == 4

        # With total completed runs (5) > leaderboard_window (3), deleting or
        # force-downgrading a mid-window row must still invalidate the cache.
        app.state.leaderboard_window = 3
        with RunRepository(db_path=leaderboard_db) as repo:
            repo.upsert_scenario_run(
                _make_completed_run(
                    "20261014T140000Z_newest",
                    model="meta/Llama-4-8B",
                    final_score=88,
                    fingerprint="fp-newest",
                )
            )
        windowed = await client.get("/api/leaderboard")
        assert windowed.status_code == 200
        assert len(calls) == 3
        assert (await client.get("/api/leaderboard")).status_code == 200
        assert len(calls) == 3

        # Delete the mid-window run (2nd newest: 20261014T130000Z_new).
        with RunRepository(db_path=leaderboard_db) as repo:
            repo.delete_runs(["20261014T130000Z_new"])
        after_delete = await client.get("/api/leaderboard")
        assert after_delete.status_code == 200
        assert len(calls) == 4
        assert all(r["run_id"] != "20261014T130000Z_new" for r in after_delete.json()["rows"])

        # Force-downgrade a mid-window run (20261014T120000Z_b) to failed.
        mid_id = after_delete.json()["rows"][1]["run_id"]
        with RunRepository(db_path=leaderboard_db) as repo:
            mid_run = repo.get(mid_id, include_traces=False)
            assert mid_run is not None
            repo.upsert_scenario_run({**mid_run, "status": "failed"}, force=True)
        after_downgrade = await client.get("/api/leaderboard")
        assert after_downgrade.status_code == 200
        assert len(calls) == 5
        assert all(r["run_id"] != mid_id for r in after_downgrade.json()["rows"])

        # Uncached path (leaderboard_cache disabled) still uses recent_leaderboard_runs.
        app.state.leaderboard_cache = None
        uncached = await client.get("/api/leaderboard")
        assert uncached.status_code == 200
        assert len(calls) == 6
        assert len(uncached.json()["rows"]) == len(after_downgrade.json()["rows"])


def test_compare_and_leaderboard_filter_status_announcements_via_node() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    state_url = (static_dir / "state.js").as_uri()
    compare_url = (static_dir / "compare.js").as_uri()
    lb_url = (static_dir / "leaderboard.js").as_uri()

    script = f"""
    const timers = [];
    let nextTimerId = 1;
    globalThis.setTimeout = (fn, delay = 0) => {{
      const entry = {{ id: nextTimerId++, fn, delay, cleared: false }};
      timers.push(entry);
      return entry.id;
    }};
    globalThis.clearTimeout = (id) => {{
      const entry = timers.find((t) => t.id === id);
      if (entry) entry.cleared = true;
    }};
    function flushTimers() {{
      while (true) {{
        const pending = timers.filter((t) => !t.cleared);
        if (!pending.length) break;
        pending.sort((a, b) => a.delay - b.delay || a.id - b.id);
        const next = pending[0];
        next.cleared = true;
        next.fn();
      }}
    }}
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        getAttribute(k) {{ return this.attributes[k] ?? null; }},
        addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{ this.children = []; for (const n of nodes) if (n) this.appendChild(n); }},
        contains(target) {{ return target === this || this.children.some((c) => c.contains?.(target)); }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        closest() {{ return null; }},
        focus() {{}},
      }};
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (sel.startsWith(".") && String(c.className || "").split(/\\s+/).includes(sel.slice(1))) acc.push(c);
        else if (c.tagName === sel.toUpperCase()) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    const root = makeEl("div");
    const srStatus = makeEl("div"); srStatus.id = "sr-status";
    const srAlert = makeEl("div"); srAlert.id = "sr-alert";
    const cmpWs = makeEl("div"); cmpWs.id = "compare-workspace";
    const lbWs = makeEl("div"); lbWs.id = "leaderboard-workspace";
    root.appendChild(srStatus);
    root.appendChild(srAlert);
    root.appendChild(cmpWs);
    root.appendChild(lbWs);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};
    globalThis.requestAnimationFrame = () => {{}};
    globalThis.document = {{
      activeElement: null,
      getElementById: (id) => findById(root, id),
      createElement: (tag) => makeEl(tag),
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t) }}),
    }};

    const {{ state }} = await import({json.dumps(state_url)});
    const {{ renderCompareView }} = await import({json.dumps(compare_url)});
    const {{ renderLeaderboardView }} = await import({json.dumps(lb_url)});

    // 1. Compare view initial render stays silent; clicking filter pills announces counts & empty state.
    const toolRuns = [
      {{ run_id: "r1", model: "a/m1", run_type: "tool_eval", final_score: 90, created_at: "2026-01-01T00:00:00Z" }},
      {{ run_id: "r2", model: "b/m2", run_type: "tool_eval", final_score: 80, created_at: "2026-01-02T00:00:00Z" }},
    ];
    state.compare.leftId = "r1";
    state.compare.rightId = "r2";
    state.compare.phase = "ready";
    state.compare.payload = {{
      left: {{ run_id: "r1", model: "a/m1", final_score: 90, passed: 2, partial: 0, failed: 0 }},
      right: {{ run_id: "r2", model: "b/m2", final_score: 50, passed: 1, partial: 0, failed: 1 }},
      summary: {{ improved: 0, regressed: 1, unchanged: 1, excluded: 0 }},
      mcnemar: {{ discordant_pairs: 1, p_value: 1.0, significant: false }},
      deltas: [
        {{ scenario_id: "TC-01", title: "One", outcome: "unchanged", left_status: "pass", right_status: "pass", points_delta: 0 }},
        {{ scenario_id: "TC-02", title: "Two", outcome: "regressed", left_status: "pass", right_status: "fail", points_delta: -2 }},
      ],
    }};
    renderCompareView(toolRuns);
    flushTimers();
    if (srStatus.textContent !== "") throw new Error("initial compare render must stay silent");
    const cmpBtns = queryAll(cmpWs, "button");
    const regBtn = cmpBtns.find((b) => String(b.textContent || "").includes("Regressed") || b.children.some((c) => c.textContent === "Regressed"));
    const impBtn = cmpBtns.find((b) => String(b.textContent || "").includes("Improved") || b.children.some((c) => c.textContent === "Improved"));
    if (!regBtn || !impBtn) throw new Error("missing compare filter pills");
    regBtn.listeners.click[0]();
    flushTimers();
    if (srStatus.textContent !== "Showing 1 of 2 scenario deltas for Regressed") {{
      throw new Error(`unexpected compare regressed status: ${{srStatus.textContent}}`);
    }}
    const impBtn2 = queryAll(cmpWs, "button").find((b) => b.children.some((c) => c.textContent === "Improved"));
    impBtn2.listeners.click[0]();
    flushTimers();
    if (srStatus.textContent !== "No scenario deltas match Improved") {{
      throw new Error(`unexpected compare improved status: ${{srStatus.textContent}}`);
    }}

    // 2. Leaderboard initial render stays silent; cohort select and search input announce counts & empty state.
    srStatus.textContent = "";
    const lbData = {{
      rows: [
        {{ run_id: "r1", model: "acme/alpha", display_model: "acme/alpha", cohort_fingerprint: "c1", cohort_label: "Cohort 1", cohort_rank: 1, final_score: 92, passes: 2, partials: 0, fails: 0, cat_scores: {{}}, total_tokens: 100, run_count: 1 }},
        {{ run_id: "r2", model: "acme/beta", display_model: "acme/beta", cohort_fingerprint: "c2", cohort_label: "Cohort 2", cohort_rank: 1, final_score: 85, passes: 2, partials: 0, fails: 0, cat_scores: {{}}, total_tokens: 120, run_count: 1 }},
      ],
      cohorts: [
        {{ cohort_fingerprint: "c1", cohort_label: "Cohort 1", count: 1 }},
        {{ cohort_fingerprint: "c2", cohort_label: "Cohort 2", count: 1 }},
      ],
      categories: [],
    }};
    state.leaderboard.phase = "ready";
    state.leaderboard.data = lbData;
    state.leaderboard.cohorts = lbData.cohorts;
    renderLeaderboardView(lbData, null);
    flushTimers();
    if (srStatus.textContent !== "") throw new Error("initial leaderboard render must stay silent");

    const cohortSel = findById(lbWs, "lb-cohort-select");
    cohortSel.value = "c1";
    cohortSel.listeners.change[0]({{ target: cohortSel }});
    flushTimers();
    if (srStatus.textContent !== "Showing 1 model across 1 cohort") {{
      throw new Error(`unexpected leaderboard cohort status: ${{srStatus.textContent}}`);
    }}

    const searchInput = findById(lbWs, "lb-search-input");
    searchInput.value = "no-such-model";
    searchInput.listeners.input[0]({{ target: searchInput }});
    flushTimers();
    if (srStatus.textContent !== "No matching models") {{
      throw new Error(`unexpected leaderboard empty search status: ${{srStatus.textContent}}`);
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_leaderboard_and_compare_emit_and_render_display_model_without_raw_paths(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    hf_a = "/home/user/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B/snapshots/abc123"
    win_b = r"C:\Users\user\models\my-model"
    hf_rev = "/home/user/.cache/huggingface/hub/models--Org--Critic/snapshots/deadbeef"
    db_path = str(tmp_path / "benchmarks.sqlite")
    with RunRepository(db_path=db_path) as repo:
        run_a = _make_completed_run(
            "20261014T130000Z_hf", model=hf_a, final_score=90, fingerprint="fp-disp"
        )
        run_a["config"]["reviewer"] = {"model": hf_rev}
        run_b = _make_completed_run(
            "20261014T130100Z_win", model=win_b, final_score=70, fingerprint="fp-disp"
        )
        repo.upsert_scenario_run(run_a)
        repo.upsert_scenario_run(run_b)

    monkeypatch.setattr(
        "tool_eval_bench.application.run_queries._repository",
        lambda: RunRepository(db_path=db_path),
    )

    app = create_app(token=TEST_TOKEN)
    async with web_client(app) as client:
        lb_payload = (await client.get("/api/leaderboard")).json()
        lb_by_id = {r["run_id"]: r for r in lb_payload["rows"]}
        assert lb_by_id["20261014T130000Z_hf"]["display_model"] == "Qwen/Qwen3.6-35B"
        assert lb_by_id["20261014T130000Z_hf"]["display_reviewer_model"] == "Org/Critic"
        assert lb_by_id["20261014T130100Z_win"]["display_model"] == "models/my-model"

        cmp_payload = (
            await client.get(
                "/api/compare",
                params={"left": "20261014T130000Z_hf", "right": "20261014T130100Z_win"},
            )
        ).json()
        assert cmp_payload["run_a"]["display_model"] == "Qwen/Qwen3.6-35B"
        assert cmp_payload["run_a"]["display_reviewer_model"] == "Org/Critic"
        assert cmp_payload["run_b"]["display_model"] == "models/my-model"

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    static_dir = Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "web" / "static"
    state_url = (static_dir / "state.js").as_uri()
    lb_url = (static_dir / "leaderboard.js").as_uri()
    cmp_url = (static_dir / "compare.js").as_uri()

    script = f"""
    function makeEl(tag) {{
      return {{
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        value: "",
        hidden: false,
        disabled: false,
        parentNode: null,
        dataset: {{}},
        attributes: {{}},
        children: [],
        listeners: {{}},
        style: {{ setProperty(k, v) {{ this[k] = v; }} }},
        setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") this.id = String(v); }},
        removeAttribute(k) {{ delete this.attributes[k]; }},
        getAttribute(k) {{ return this.attributes[k] ?? null; }},
        addEventListener(t, fn) {{ (this.listeners[t] ||= []).push(fn); }},
        appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }},
        replaceChildren(...nodes) {{ this.children = []; for (const n of nodes) if (n) this.appendChild(n); }},
        contains(target) {{ return target === this || this.children.some((c) => c.contains?.(target)); }},
        querySelector(sel) {{ return queryAll(this, sel)[0] || null; }},
        querySelectorAll(sel) {{ return queryAll(this, sel); }},
        closest() {{ return null; }},
        focus() {{}},
      }};
    }}
    function queryAll(node, sel, acc = []) {{
      for (const c of node.children || []) {{
        if (sel.startsWith(".") && String(c.className || "").split(/\\s+/).includes(sel.slice(1))) acc.push(c);
        else if (c.tagName === sel.toUpperCase()) acc.push(c);
        queryAll(c, sel, acc);
      }}
      return acc;
    }}
    function collectText(node) {{
      if (!node) return "";
      if (!node.children || !node.children.length) return node.textContent || "";
      return [node.textContent || "", ...node.children.map(collectText)].join(" ").replace(/\\s+/g, " ").trim();
    }}

    const root = makeEl("div");
    const lbWs = makeEl("div"); lbWs.id = "leaderboard-workspace";
    const cmpWs = makeEl("div"); cmpWs.id = "compare-workspace";
    root.appendChild(lbWs);
    root.appendChild(cmpWs);
    const findById = (n, id) => n.id === id ? n : (n.children || []).reduce((a, c) => a || findById(c, id), null);
    globalThis.Node = Object;
    globalThis.HTMLElement = Object;
    globalThis.CSS = {{ escape: (s) => s }};
    globalThis.document = {{
      activeElement: null,
      scrollingElement: {{ scrollTop: 0 }},
      getElementById: (id) => findById(root, id),
      createElement: (tag) => makeEl(tag),
      createElementNS: (_ns, tag) => makeEl(tag),
      createTextNode: (t) => ({{ textContent: String(t) }}),
    }};

    const {{ state }} = await import({json.dumps(state_url)});
    const {{ renderLeaderboardView }} = await import({json.dumps(lb_url)});
    const {{ renderCompareView }} = await import({json.dumps(cmp_url)});

    const lbPayload = {json.dumps(lb_payload)};
    renderLeaderboardView(lbPayload, null);
    const lbText = collectText(lbWs);
    if (!lbText.includes("Qwen3.6-35B") || !lbText.includes("Org/Critic") || !lbText.includes("my-model")) {{
      throw new Error(`Leaderboard missing readable display_model text: "${{lbText}}"`);
    }}
    if (lbText.includes("abc123") || lbText.includes("deadbeef") || lbText.includes("C:\\\\Users")) {{
      throw new Error(`Leaderboard leaked raw snapshot/Windows path: "${{lbText}}"`);
    }}
    const hfBtn = queryAll(lbWs, ".lb-model-btn").find((b) => b.dataset.runId === "20261014T130000Z_hf");
    if (hfBtn.attributes.title !== {json.dumps(hf_a)}) throw new Error("Leaderboard tooltip lost raw model");

    const cmpPayload = {json.dumps(cmp_payload)};
    cmpPayload.deltas.push({{
      scenario_id: "TC-99",
      title: "Timed out scenario",
      outcome: "excluded",
      points_delta: null,
      duration_delta: null,
      a: {{ scenario_id: "TC-99", status: "fail", points: 0, failure_kind: "timeout", is_infrastructure_failure: true }},
      b: {{ scenario_id: "TC-99", status: "pass", points: 2, is_infrastructure_failure: false }},
    }});
    state.compare.phase = "ready";
    state.compare.leftId = "20261014T130000Z_hf";
    state.compare.rightId = "20261014T130100Z_win";
    state.compare.payload = cmpPayload;
    state.expandedCompareScenarios.add("TC-01");
    renderCompareView([cmpPayload.run_a, cmpPayload.run_b]);
    function collectUiText(node) {{
      if (!node || String(node.className || "").split(/\\s+/).includes("trace")) return "";
      if (!node.children || !node.children.length) return node.textContent || "";
      return [node.textContent || "", ...node.children.map(collectUiText)].join(" ").replace(/\\s+/g, " ").trim();
    }}
    const cmpText = collectUiText(cmpWs);
    if (!cmpText.includes("Qwen3.6-35B") || !cmpText.includes("my-model") || !cmpText.includes("Org/Critic")) {{
      throw new Error(`Compare missing readable display_model text: "${{cmpText}}"`);
    }}
    if (cmpText.includes("abc123") || cmpText.includes("deadbeef") || cmpText.includes("C:\\\\Users")) {{
      throw new Error(`Compare leaked raw snapshot/Windows path: "${{cmpText}}"`);
    }}
    if (!cmpText.includes("–/2") || !queryAll(cmpWs, ".chip-excluded").length) {{
      throw new Error(`Compare did not render excluded infra side with –/2 and chip-excluded: "${{cmpText}}"`);
    }}
    """
    proc = subprocess.run(  # noqa: S603
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
