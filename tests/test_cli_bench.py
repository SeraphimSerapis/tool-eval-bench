"""Unit tests for CLI helpers, scenario resolution, and plugin runner edge cases."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

from tool_eval_bench.domain.scenarios import Category


def _resolve_args(**kwargs) -> argparse.Namespace:
    defaults = {
        "short": False,
        "scenarios": None,
        "categories": None,
        "hardmode": False,
        "hardmode_only": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_resolve_scenarios_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.cli import dispatch, helpers, model_probe, server
    from tool_eval_bench.cli.bench import _make_parser, _resolve_scenarios
    from tool_eval_bench.cli.commands import resolve_all_scenarios_for_ids
    from tool_eval_bench.cli.parser import parse_cli_args
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS, HARDMODE_SCENARIOS, SCENARIOS

    base = _resolve_scenarios(_resolve_args())
    assert len(base) == len(ALL_SCENARIOS) and all(s.category != Category.P for s in base)
    assert len(_resolve_scenarios(_resolve_args(short=True))) == len(SCENARIOS)

    hm_all = _resolve_scenarios(_resolve_args(hardmode=True))
    assert len(hm_all) == len(ALL_SCENARIOS) + len(HARDMODE_SCENARIOS) and any(
        s.category == Category.P for s in hm_all
    )
    assert len(_resolve_scenarios(_resolve_args(short=True, hardmode=True))) == len(
        SCENARIOS
    ) + len(HARDMODE_SCENARIOS)

    assert len(_resolve_scenarios(_resolve_args(categories=["A", "K"]))) > 0 and all(
        s.category in {Category.A, Category.K}
        for s in _resolve_scenarios(_resolve_args(categories=["A", "K"]))
    )
    assert all(
        s.category == Category.A for s in _resolve_scenarios(_resolve_args(categories=["a"]))
    )
    assert [
        s.id
        for s in _resolve_scenarios(_resolve_args(scenarios=["TC-01", "TC-02"], categories=["K"]))
    ] == ["TC-01", "TC-02"]

    exp_hm = _resolve_scenarios(_resolve_args(scenarios=["TC-85", "TC-88"]))
    assert [s.id for s in exp_hm] == ["TC-85", "TC-88"] and all(
        s.category == Category.P for s in exp_hm
    )
    assert [s.id for s in _resolve_scenarios(_resolve_args(short=True, scenarios=["TC-70"]))] == [
        "TC-70"
    ]

    with pytest.raises(ValueError, match=r"Unknown scenarios: NOPE-99"):
        _resolve_scenarios(_resolve_args(scenarios=["TC-01", "NOPE-99"]))
    with pytest.raises(ValueError, match=r"Unknown scenarios: TC-01"):
        _resolve_scenarios(_resolve_args(hardmode_only=True, scenarios=["TC-01"]))

    hm_only_p = _resolve_scenarios(_resolve_args(hardmode_only=True, categories=["P"]))
    assert hm_only_p and all(s.category == Category.P for s in hm_only_p)
    assert len(_resolve_scenarios(_resolve_args(hardmode_only=True, categories=["A"]))) == 0

    for ids, exp_ids, exp_cat in [
        (["TC-01", "TC-02"], ["TC-01", "TC-02"], None),
        (["TC-01", "UNKNOWN-99"], ["TC-01"], None),
        (["TC-70", "TC-84"], ["TC-70", "TC-84"], Category.P),
        ([], [], None),
    ]:
        res = resolve_all_scenarios_for_ids(ids)
        assert [s.id for s in res] == exp_ids and (
            exp_cat is None or all(s.category == exp_cat for s in res)
        )

    for argv in (["--scenarios", "TC-85"], ["run", "--scenarios", "TC-85"]):
        assert parse_cli_args(_make_parser, argv)[1].scenarios == ["TC-85"]

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(
        model_probe, "_detect_model", lambda *a, **kw: pytest.fail("model discovery should not run")
    )
    monkeypatch.setattr(
        server, "discover_server", lambda *a, **kw: pytest.fail("server discovery should not run")
    )
    monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "--scenarios", "NOPE-99"])
    with pytest.raises(SystemExit) as exc_info:
        dispatch.main()
    assert exc_info.value.code == 2


def test_cli_parsing_json_and_trial_aggregation(tmp_path: Path, capsys) -> None:
    from statistics import mean

    from tool_eval_bench.cli.bench import (
        _aggregate_trials,
        _emit_json_output,
        _parse_int_list,
        _parse_sweep_range,
    )
    from tool_eval_bench.cli.run_io import bootstrap_ci, median
    from tool_eval_bench.domain.scenarios import (
        CategoryScore,
        ModelScoreSummary,
        ScenarioResult,
        ScenarioStatus,
    )
    from tool_eval_bench.utils.fingerprint import with_config_fingerprint

    for raw, exp in [
        ("1,2,3", [1, 2, 3]),
        ("10 20 30", [10, 20, 30]),
        ("1, 2 3", [1, 2, 3]),
        ("", []),
        ("  1 ,  2  ", [1, 2]),
    ]:
        assert _parse_int_list(raw) == exp
    with pytest.raises(ValueError):
        _parse_int_list("1,abc,3")

    assert _parse_sweep_range("0.5-1.0") == (0.5, 1.0) and _parse_sweep_range("0.5-1.5") == (
        0.5,
        1.0,
    )
    for bad_range in ("0.5", "abc-def", "0.8-0.8", "0.9-0.5"):
        with pytest.raises(ValueError):
            _parse_sweep_range(bad_range)

    cfg = {"model": "test", "backend": "vllm"}
    fp = with_config_fingerprint(cfg)
    assert (
        fp["model"] == "test"
        and fp["backend"] == "vllm"
        and fp["config_fingerprint"] == with_config_fingerprint(cfg)["config_fingerprint"]
    )

    out_file = tmp_path / "nested" / "dir" / "result.json"
    _emit_json_output({"final_score": 87, "model": "test"}, json_file=str(out_file))
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["final_score"] == 87 and parsed["model"] == "test"
    _emit_json_output({"final_score": 75})
    assert json.loads(capsys.readouterr().out)["final_score"] == 75

    assert bootstrap_ci([85.0]) == (85.0, 85.0) and bootstrap_ci([90.0] * 4) == (90.0, 90.0)
    vals = [80.0, 85.0, 90.0, 82.0, 88.0]
    lo, hi = bootstrap_ci(vals)
    assert lo <= mean(vals) <= hi and bootstrap_ci([70.0, 80.0, 90.0]) == bootstrap_ci(
        [70.0, 80.0, 90.0]
    )
    assert (lambda r1, r2: (r1[1] - r1[0]) < (r2[1] - r2[0]))(
        bootstrap_ci([89.0, 90.0, 91.0, 90.0, 90.0]), bootstrap_ci([60.0, 80.0, 100.0, 70.0, 90.0])
    )
    assert (
        median([1.0, 3.0, 5.0]) == 3.0
        and median([1.0, 2.0, 3.0, 4.0]) == 2.5
        and median([42.0]) == 42.0
    )

    def mk(res_pairs: list[tuple[str, int]]) -> ModelScoreSummary:
        return ModelScoreSummary(
            final_score=50.0,
            total_points=sum(p for _, p in res_pairs),
            max_points=6,
            rating="★★",
            scenario_results=[
                ScenarioResult(
                    scenario_id=s,
                    status=ScenarioStatus.PASS if p == 2 else ScenarioStatus.FAIL,
                    points=p,
                    summary="",
                )
                for s, p in res_pairs
            ],
            category_scores=[
                CategoryScore(
                    category=Category.A,
                    label="A",
                    earned=sum(p for _, p in res_pairs),
                    max_points=6,
                    percent=50.0,
                )
            ],
        )

    agg = _aggregate_trials(
        [mk([("SC-A", 2), ("SC-B", 2), ("SC-C", 0)]), mk([("SC-A", 2), ("SC-B", 0), ("SC-C", 0)])]
    )
    assert (
        agg["per_scenario"]["SC-A"]["pass_at_k"] is True
        and agg["per_scenario"]["SC-A"]["pass_hat_k"] is True
    )
    assert (
        agg["per_scenario"]["SC-B"]["pass_at_k"] is True
        and agg["per_scenario"]["SC-B"]["pass_hat_k"] is False
    )
    assert (
        agg["per_scenario"]["SC-C"]["pass_at_k"] is False
        and agg["per_scenario"]["SC-C"]["pass_hat_k"] is False
    )
    assert (
        agg["pass_at_k"] == round(200 / 3, 1)
        and agg["pass_hat_k"] == round(100 / 3, 1)
        and agg["reliability_gap"] == round(agg["pass_at_k"] - agg["pass_hat_k"], 1)
    )


def test_plugin_runner_edge_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.cli import (
        plugin_accuracy,
        plugin_datasets,
        plugin_needle,
        plugin_toolscale,
    )
    from tool_eval_bench.plugins.toolscale import catalog as ts_catalog
    from tool_eval_bench.plugins.toolscale import grid as ts_grid
    from tool_eval_bench.plugins.toolscale.plugin import ToolscalePlugin
    from tool_eval_bench.runner import context_pressure

    # 1. MMLU, MMLU-Pro, & IFEval dataset load failure exits
    args_m = argparse.Namespace(
        mmlu_shots=5,
        mmlu_limit=10,
        mmlu_subjects=None,
        seed=None,
        parallel=1,
        temperature=0.0,
        timeout=10.0,
        format=None,
    )
    monkeypatch.setattr(plugin_datasets, "load_dataset_with_progress", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e1:
        plugin_accuracy.run_mmlu_benchmark(
            Console(record=True), "m", "m", "http://h/v1", None, args_m
        )
    assert e1.value.code == 1
    calls = iter([[{"subject": "math"}], None])
    monkeypatch.setattr(plugin_datasets, "load_dataset_with_progress", lambda *a, **k: next(calls))
    with pytest.raises(SystemExit) as e2:
        plugin_accuracy.run_mmlu_benchmark(
            Console(record=True), "m", "m", "http://h/v1", None, args_m
        )
    assert e2.value.code == 1
    args_mp = argparse.Namespace(
        mmlu_pro_shots=5,
        mmlu_pro_limit=10,
        mmlu_pro_subjects=None,
        mmlu_pro_dataset="original",
        seed=None,
        parallel=1,
        temperature=0.0,
        timeout=10.0,
        format=None,
    )
    monkeypatch.setattr(plugin_datasets, "load_dataset_with_progress", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e_mp1:
        plugin_accuracy.run_mmlu_pro_benchmark(
            Console(record=True), "m", "m", "http://h/v1", None, args_mp
        )
    assert e_mp1.value.code == 1
    calls_mp = iter([[SimpleNamespace(category="math")], None])
    monkeypatch.setattr(
        plugin_datasets, "load_dataset_with_progress", lambda *a, **k: next(calls_mp)
    )
    with pytest.raises(SystemExit) as e_mp2:
        plugin_accuracy.run_mmlu_pro_benchmark(
            Console(record=True), "m", "m", "http://h/v1", None, args_mp
        )
    assert e_mp2.value.code == 1
    monkeypatch.setattr(plugin_datasets, "load_dataset_with_progress", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e3:
        plugin_accuracy.run_ifeval_benchmark(
            Console(record=True),
            "m",
            "m",
            "http://h/v1",
            None,
            argparse.Namespace(
                ifeval_limit=5, seed=None, parallel=1, temperature=0.0, timeout=10.0, format=None
            ),
        )
    assert e3.value.code == 1

    # 2. Needle KV cache cap
    async def fake_ctx(*_a: Any, **_kw: Any) -> int:
        return 131_072

    async def fake_kv(*_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(capacity=32_768, is_hybrid=False)

    monkeypatch.setattr(context_pressure, "detect_context_size", fake_ctx)
    monkeypatch.setattr(context_pressure, "detect_kv_capacity", fake_kv)
    n_con = Console(record=True, width=160)
    assert (
        plugin_needle.resolve_needle_context_size(
            n_con, "http://h/v1", "m", None, argparse.Namespace(context_size=None, metrics_url=None)
        )
        == 32_768
    )
    assert "KV cache capacity (32,768 tokens) < max_model_len (131,072)" in n_con.export_text()

    # 3. Toolscale custom catalog lint warning & adapter cleanup
    closed: list[bool] = []

    class _FakeAdapter:
        async def aclose(self) -> None:
            closed.append(True)

    items = [
        SimpleNamespace(
            count=4,
            similarity="near",
            cue="literal",
            density="sparse",
            descriptions=d,
            target_rank=0,
        )
        for d in ("terse", "bare")
    ]

    async def fake_ts_run(self: Any, adapter: Any, *, on_progress: Any, **_kw: Any) -> Any:
        await on_progress(
            1,
            2,
            {
                "count": 4,
                "similarity": "near",
                "cue": "literal",
                "density": "sparse",
                "descriptions": "terse",
                "correct": True,
                "outcome": "correct",
            },
        )
        return SimpleNamespace(
            score=100.0,
            rating="★★★★★ Excellent",
            duration_seconds=1.0,
            total_tokens=42,
            details={
                "total": 2,
                "grid_items": 2,
                "grid_called": 2,
                "grid_correct": 2,
                "grid_errors": 0,
                "accuracy": 100.0,
                "accuracy_when_called": 100.0,
                "call_rate": 100.0,
                "errors": 0,
                "counts": [4],
                "similarities": ["near"],
                "cues": ["literal"],
                "densities": ["sparse"],
                "descriptions": ["terse", "bare"],
                "cells": [
                    {
                        "count": 4,
                        "similarity": "near",
                        "cue": "literal",
                        "density": "sparse",
                        "descriptions": "terse",
                        "accuracy_when_called": 100.0,
                        "call_rate": 100.0,
                    }
                ],
                "by_descriptions": {
                    "terse": {"accuracy_when_called": 100.0, "call_rate": 100.0},
                    "bare": {"accuracy_when_called": 50.0, "call_rate": 100.0},
                },
                "control": {"literal": {"accuracy": 100.0, "correct": 1, "items": 1}},
            },
        )

    monkeypatch.setattr(
        ts_catalog,
        "load_catalog_file",
        lambda _p: SimpleNamespace(
            is_custom=True, version="custom", source="file", sha256="deadbeef"
        ),
    )
    monkeypatch.setattr(ts_catalog, "lint_catalog", lambda _c: ["duplicate name"])
    monkeypatch.setattr(ts_grid, "build_items", lambda *_a, **_kw: items)
    monkeypatch.setattr(factory, "build_adapter", lambda *_a, **_kw: _FakeAdapter())
    monkeypatch.setattr(ToolscalePlugin, "run", fake_ts_run)
    monkeypatch.setattr(ToolscalePlugin, "render_report_section", lambda self, res: ["report"])
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", lambda _r: None)
    ts_con = Console(record=True, width=160)
    plugin_toolscale.run_toolscale_benchmark(
        ts_con,
        "m",
        "m",
        "http://h/v1",
        None,
        argparse.Namespace(
            seed=0,
            trials=1,
            toolscale_catalog=str(tmp_path / "custom.yaml"),
            toolscale_limit=1,
            toolscale_counts="4",
            toolscale_similarity="near",
            toolscale_cues="literal",
            toolscale_fillers="sparse",
            toolscale_descriptions="terse,bare",
            parallel=1,
            temperature=0.0,
            timeout=10.0,
            format=None,
            label=None,
        ),
        output_dir=str(tmp_path),
    )
    ts_out = ts_con.export_text()
    assert (
        "1 catalog lint finding(s)" in ts_out
        and "Description effects compare against clean descriptions" in ts_out
        and closed == [True]
    )


@pytest.mark.parametrize(
    ("files", "exported", "expected"),
    [
        ({"work/nested/.env": "current", "install/.env": "legacy"}, None, "current"),
        ({"work/.env": "parent", "install/.env": "legacy"}, None, "parent"),
        ({"install/.env": "legacy"}, None, "legacy"),
        ({".env": "shared-parent"}, None, "shared-parent"),
        ({"work/nested/.env": "current", "install/.env": "legacy"}, "exported", "exported"),
        ({"work/nested/.env": "", "install/.env": "legacy"}, None, "None"),
        ({}, None, "None"),
    ],
    ids=["cwd", "cwd-parent", "legacy", "shared-parent", "exported", "empty", "missing"],
)
def test_dotenv_discovery_from_installed_module(
    tmp_path: Path, files: dict[str, str], exported: str | None, expected: str
) -> None:
    from tool_eval_bench.cli import helpers

    install, work = tmp_path / "install", tmp_path / "work" / "nested"
    install.mkdir()
    work.mkdir(parents=True)
    var = "TOOL_EVAL_DOTENV_TEST_VALUE"
    for rel, val in files.items():
        (tmp_path / rel).write_text(f"{var}={val}\n" if val else "", encoding="utf-8")
    shutil.copyfile(helpers.__file__, install / "dotenv_helper.py")
    script = install / "probe.py"
    script.write_text(
        f"import os\nfrom dotenv_helper import load_dotenv_file\nload_dotenv_file()\nprint(os.getenv({var!r}))\n",
        encoding="utf-8",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TOOL_EVAL_") and k != "PYTHON_DOTENV_DISABLED"
    }
    env["PYTHONPATH"] = str(Path(helpers.__file__).resolve().parents[2])
    if exported is not None:
        env[var] = exported
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        cwd=work,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert proc.stdout.strip() == expected


def test_load_dotenv_parsing_and_mmlu_subject_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.cli import helpers, plugin_accuracy

    (tmp_path / ".env").write_text(
        '# comment\nTOOL_EVAL_PLAIN=abc # comment\nTOOL_EVAL_DOUBLE="line1\\nline2 # not a comment \\"ok\\""\n'
        "TOOL_EVAL_SINGLE='keep # literal \\'ok\\''\nexport TOOL_EVAL_HEADERS=Authorization=Bearer a=b\nTOOL_EVAL_PRESET=from-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOOL_EVAL_PRESET", "already-set")
    for k in (
        "TOOL_EVAL_PLAIN",
        "TOOL_EVAL_DOUBLE",
        "TOOL_EVAL_SINGLE",
        "TOOL_EVAL_HEADERS",
        "TOOL_EVAL_ENV_FILE",
        "PYTHON_DOTENV_DISABLED",
    ):
        monkeypatch.delenv(k, raising=False)
    helpers.load_dotenv_file()
    assert (
        os.environ["TOOL_EVAL_PLAIN"] == "abc"
        and os.environ["TOOL_EVAL_DOUBLE"] == 'line1\nline2 # not a comment "ok"'
    )
    assert (
        os.environ["TOOL_EVAL_SINGLE"] == "keep # literal 'ok'"
        and os.environ["TOOL_EVAL_HEADERS"] == "Authorization=Bearer a=b"
    )
    assert os.environ["TOOL_EVAL_PRESET"] == "already-set"

    monkeypatch.delenv("TOOL_EVAL_PLAIN")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    helpers.load_dotenv_file()
    assert "TOOL_EVAL_PLAIN" not in os.environ

    for subjects in ("", "no_such_subject_xyz"):
        con = Console(record=True, width=120)
        with pytest.raises(SystemExit) as exited:
            plugin_accuracy.run_mmlu_benchmark(
                con,
                "m",
                "m",
                "http://localhost:8000",
                None,
                argparse.Namespace(mmlu_shots=0, mmlu_limit=1, mmlu_subjects=subjects, parallel=1),
            )
        assert exited.value.code == 1 and "MMLU error:" in con.export_text()

        con_pro = Console(record=True, width=120)
        with pytest.raises(SystemExit) as exited_pro:
            plugin_accuracy.run_mmlu_pro_benchmark(
                con_pro,
                "m",
                "m",
                "http://localhost:8000",
                None,
                argparse.Namespace(
                    mmlu_pro_shots=0,
                    mmlu_pro_limit=1,
                    mmlu_pro_subjects=subjects,
                    mmlu_pro_dataset="original",
                    parallel=1,
                ),
            )
        assert exited_pro.value.code == 1 and "MMLU-Pro error:" in con_pro.export_text()

    con_bad_ds = Console(record=True, width=120)
    with pytest.raises(SystemExit) as exited_ds:
        plugin_accuracy.run_mmlu_pro_benchmark(
            con_bad_ds,
            "m",
            "m",
            "http://localhost:8000",
            None,
            argparse.Namespace(
                mmlu_pro_shots=0,
                mmlu_pro_limit=1,
                mmlu_pro_subjects=None,
                mmlu_pro_dataset="bogus",
                parallel=1,
            ),
        )
    assert exited_ds.value.code == 1 and "MMLU-Pro error:" in con_bad_ds.export_text()


def test_dotenv_explicit_env_file_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from tool_eval_bench.cli import helpers

    cwd = tmp_path / "scratch"
    other = tmp_path / "other"
    cwd.mkdir()
    other.mkdir()
    (cwd / ".env").write_text("TOOL_EVAL_ENV_OVERRIDE_TEST=from-cwd\n", encoding="utf-8")
    custom = other / "custom.env"
    custom.write_text(
        "TOOL_EVAL_ENV_OVERRIDE_TEST=from-explicit\nTOOL_EVAL_ENV_PRESET=from-explicit\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("TOOL_EVAL_ENV_PRESET", "already-exported")
    monkeypatch.setenv("TOOL_EVAL_ENV_FILE", str(custom))
    monkeypatch.delenv("TOOL_EVAL_ENV_OVERRIDE_TEST", raising=False)
    try:
        helpers.load_dotenv_file()
        assert os.environ["TOOL_EVAL_ENV_OVERRIDE_TEST"] == "from-explicit"
        assert os.environ["TOOL_EVAL_ENV_PRESET"] == "already-exported"

        # Kill switch still disables loading even with TOOL_EVAL_ENV_FILE set.
        os.environ.pop("TOOL_EVAL_ENV_OVERRIDE_TEST", None)
        monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
        helpers.load_dotenv_file()
        assert "TOOL_EVAL_ENV_OVERRIDE_TEST" not in os.environ
        monkeypatch.delenv("PYTHON_DOTENV_DISABLED")

        # Missing file or directory warns and does NOT fall back to cwd/.env.
        for bad_path in (tmp_path / "missing.env", other):
            caplog.clear()
            monkeypatch.setenv("TOOL_EVAL_ENV_FILE", str(bad_path))
            with caplog.at_level("WARNING", logger=helpers.__name__):
                helpers.load_dotenv_file()
            assert "TOOL_EVAL_ENV_OVERRIDE_TEST" not in os.environ
            assert "TOOL_EVAL_ENV_FILE=" in caplog.text

        # Blank/whitespace TOOL_EVAL_ENV_FILE behaves as unset and discovers cwd/.env.
        monkeypatch.setenv("TOOL_EVAL_ENV_FILE", "   ")
        helpers.load_dotenv_file()
        assert os.environ["TOOL_EVAL_ENV_OVERRIDE_TEST"] == "from-cwd"
    finally:
        os.environ.pop("TOOL_EVAL_ENV_OVERRIDE_TEST", None)


def test_dotenv_linked_worktree_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tool_eval_bench.cli import helpers

    primary = tmp_path / "primary"
    wt_gitdir = primary / ".git" / "worktrees" / "wt"
    wt = tmp_path / "wt"
    wt_mod = wt / "src" / "tool_eval_bench" / "cli"
    scratch = tmp_path / "scratch"
    for d in (wt_gitdir, wt_mod, scratch):
        d.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    (wt / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    (primary / ".env").write_text("TOOL_EVAL_WT_TEST=from-primary\n", encoding="utf-8")

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("TOOL_EVAL_ENV_FILE", raising=False)
    monkeypatch.delenv("TOOL_EVAL_WT_TEST", raising=False)
    monkeypatch.chdir(scratch)
    monkeypatch.setattr(helpers, "__file__", str(wt_mod / "helpers.py"))
    try:
        # Scratch cwd + module inside linked worktree falls back to primary/.env.
        helpers.load_dotenv_file()
        assert os.environ["TOOL_EVAL_WT_TEST"] == "from-primary"

        # Relative gitdir pointer also resolves to primary/.env.
        (wt / ".git").write_text("gitdir: ../primary/.git/worktrees/wt\n", encoding="utf-8")
        os.environ.pop("TOOL_EVAL_WT_TEST", None)
        helpers.load_dotenv_file()
        assert os.environ["TOOL_EVAL_WT_TEST"] == "from-primary"

        # Worktree's own .env wins over primary/.env.
        (wt / ".env").write_text("TOOL_EVAL_WT_TEST=from-worktree\n", encoding="utf-8")
        os.environ.pop("TOOL_EVAL_WT_TEST", None)
        helpers.load_dotenv_file()
        assert os.environ["TOOL_EVAL_WT_TEST"] == "from-worktree"
        (wt / ".env").unlink()

        # Primary without .env returns cleanly without setting anything.
        (primary / ".env").unlink()
        os.environ.pop("TOOL_EVAL_WT_TEST", None)
        helpers.load_dotenv_file()
        assert "TOOL_EVAL_WT_TEST" not in os.environ

        # An inner regular repo (.git directory) inside a worktree does not escape to the outer primary.
        (primary / ".env").write_text("TOOL_EVAL_WT_TEST=from-primary\n", encoding="utf-8")
        inner_repo = wt / "nested_clone"
        (inner_repo / ".git").mkdir(parents=True)
        inner_mod = inner_repo / "src" / "cli"
        inner_mod.mkdir(parents=True)
        monkeypatch.setattr(helpers, "__file__", str(inner_mod / "helpers.py"))
        helpers.load_dotenv_file()
        assert "TOOL_EVAL_WT_TEST" not in os.environ
    finally:
        os.environ.pop("TOOL_EVAL_WT_TEST", None)

    # Standalone subprocess from scratch cwd with module inside the linked worktree.
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "src" / "tool_eval_bench" / "cli" / "helpers.py",
        wt_mod / "dotenv_helper.py",
    )
    script = wt_mod / "probe.py"
    script.write_text(
        "import os\nfrom dotenv_helper import load_dotenv_file\nload_dotenv_file()\n"
        "print(os.getenv('TOOL_EVAL_WT_TEST'))\n",
        encoding="utf-8",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TOOL_EVAL_") and k != "PYTHON_DOTENV_DISABLED"
    }
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        cwd=scratch,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert proc.stdout.strip() == "from-primary"


@pytest.mark.parametrize(
    ("git_content", "commondir_content", "bare"),
    [
        ("not-a-gitdir", None, False),
        ("gitdir:   ", None, False),
        ("gitdir: {gitdir}", None, False),
        ("gitdir: {gitdir}", "   \n", False),
        ("gitdir: {gitdir}", "../..\n", True),
    ],
    ids=["bad-header", "empty-gitdir", "submodule-no-commondir", "empty-commondir", "bare-repo"],
)
def test_dotenv_worktree_ignores_non_worktree_git_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_content: str,
    commondir_content: str | None,
    bare: bool,
) -> None:
    from tool_eval_bench.cli import helpers

    root = tmp_path / "primary"
    git_root = root / ("bare.git" if bare else ".git")
    gitdir = git_root / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    if commondir_content is not None:
        (gitdir / "commondir").write_text(commondir_content, encoding="utf-8")
    (root / ".env").write_text("TOOL_EVAL_WT_BAD=should-not-load\n", encoding="utf-8")

    wt = tmp_path / "wt"
    wt_mod = wt / "src"
    scratch = tmp_path / "scratch"
    wt_mod.mkdir(parents=True)
    scratch.mkdir()
    (wt / ".git").write_text(git_content.format(gitdir=gitdir), encoding="utf-8")

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("TOOL_EVAL_ENV_FILE", raising=False)
    monkeypatch.delenv("TOOL_EVAL_WT_BAD", raising=False)
    monkeypatch.chdir(scratch)
    monkeypatch.setattr(helpers, "__file__", str(wt_mod / "helpers.py"))
    try:
        helpers.load_dotenv_file()
        assert "TOOL_EVAL_WT_BAD" not in os.environ
    finally:
        os.environ.pop("TOOL_EVAL_WT_BAD", None)


def test_dotenv_worktree_ignores_unreadable_git_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.cli import helpers

    wt = tmp_path / "wt"
    wt.mkdir()
    git_file = wt / ".git"
    git_file.write_text("gitdir: /nonexistent\n", encoding="utf-8")
    orig_read_text = Path.read_text

    def fail_git_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == git_file:
            raise OSError("permission denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_git_read)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("TOOL_EVAL_ENV_FILE", raising=False)
    monkeypatch.delenv("TOOL_EVAL_WT_OSERR", raising=False)
    monkeypatch.chdir(wt)
    monkeypatch.setattr(helpers, "__file__", str(wt / "helpers.py"))
    try:
        helpers.load_dotenv_file()
        assert "TOOL_EVAL_WT_OSERR" not in os.environ
    finally:
        os.environ.pop("TOOL_EVAL_WT_OSERR", None)
