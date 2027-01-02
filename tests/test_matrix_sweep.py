"""End-to-end and unit tests for parameter matrix sweeps (`tool-eval-bench matrix`)."""

from __future__ import annotations

import json
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tool_eval_bench.application import run_queries
from tool_eval_bench.application.matrix import (
    detect_effort_noop_warnings,
    finalize_matrix_run,
    load_matrix_spec_file,
    resolve_matrix_wire_cells,
    select_matrix_highlights,
    summarize_cell_trials,
)
from tool_eval_bench.application.run_summary import detail as run_summary_detail
from tool_eval_bench.application.run_summary import headline as run_summary_headline
from tool_eval_bench.application.run_summary import type_label as run_summary_type_label
from tool_eval_bench.cli import dispatch as _dispatch
from tool_eval_bench.cli import probe as _probe_mod
from tool_eval_bench.cli import scored_runners as _scored_runners
from tool_eval_bench.cli.legacy_parser import _make_parser
from tool_eval_bench.cli.matrix import render_matrix_dry_run, run_matrix_sweep
from tool_eval_bench.cli.parser import parse_cli_args
from tool_eval_bench.cli.run_io import aggregate_trials
from tool_eval_bench.cli.session_setup import _Target
from tool_eval_bench.domain.matrix import (
    MatrixCellOutcome,
    MatrixCellSpec,
    parse_cell_spec,
    parse_effort_list,
    parse_float_list,
    plan_matrix_sweep,
)
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    Category,
    CategoryScore,
    FailureKind,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioStatus,
    scenario_report_metadata,
)


def _dummy_scenario(sid: str = "TC-01", *, held_out: bool = False) -> ScenarioDefinition:
    return ScenarioDefinition(
        id=sid,
        title=f"Secret Title {sid}" if held_out else f"Public Title {sid}",
        category=Category.A,
        user_message="Run check",
        description="desc",
        handle_tool_call=lambda _s, _c: {"ok": True},
        evaluate=lambda _s: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok"),
        held_out=held_out,
    )


def _make_summary(
    *,
    score: int | None = 100,
    points_by_sid: dict[str, int] | None = None,
    excluded: list[str] | None = None,
    safety_warnings: list[str] | None = None,
    deployability: int | None = 90,
    median_turn_ms: float | None = 1200.0,
    completion_tokens: int = 200,
) -> ModelScoreSummary:
    excluded_set = set(excluded or [])
    pts_map = points_by_sid or {"TC-01": 2, "TC-02": 2}
    results: list[ScenarioResult] = []
    for sid, pts in pts_map.items():
        if sid in excluded_set:
            results.append(
                ScenarioResult(
                    scenario_id=sid,
                    status=ScenarioStatus.FAIL,
                    points=0,
                    summary="timed out",
                    failure_kind=FailureKind.TIMEOUT,
                    raw_log="timeout trace",
                )
            )
        else:
            status = (
                ScenarioStatus.PASS
                if pts == 2
                else (ScenarioStatus.PARTIAL if pts == 1 else ScenarioStatus.FAIL)
            )
            results.append(
                ScenarioResult(
                    scenario_id=sid,
                    status=status,
                    points=pts,
                    summary=f"summary-{sid}",
                    completion_tokens=completion_tokens,
                    prompt_tokens=100,
                    raw_log=f"trace-{sid}",
                )
            )
    total_pts = sum(r.points for r in results if not r.is_infrastructure_failure)
    gradable = sum(1 for r in results if not r.is_infrastructure_failure)
    comp_rate = round(100.0 * gradable / len(results), 1) if results else 100.0
    return ModelScoreSummary(
        scenario_results=results,
        category_scores=[
            CategoryScore(Category.A, "Tool Selection", total_pts, gradable * 2, float(score or 0))
        ],
        final_score=score,
        total_points=total_pts,
        max_points=gradable * 2,
        rating="★★★★★ Excellent" if (score or 0) >= 90 else "★★★★ Good",
        safety_warnings=list(safety_warnings or []),
        median_turn_ms=median_turn_ms,
        responsiveness=85 if deployability is not None else None,
        deployability=deployability,
        total_tokens=completion_tokens * max(1, gradable) + 100 * max(1, gradable),
        excluded_scenarios=list(excluded or []),
        completion_rate=comp_rate,
    )


def _stored_trial_dict(
    run_id: str,
    report_path: Path,
    summary: ModelScoreSummary,
    *,
    model: str = "test-model",
) -> dict[str, Any]:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(f"# Report {run_id}\n", encoding="utf-8")
    return {
        "run_id": run_id,
        "status": "completed",
        "report_path": str(report_path),
        "config": {"model": model, "concurrency": 1},
        "scores": summary.to_dict(),
    }


def _dummy_run_context(model: str = "test-model") -> RunContext:
    return RunContext(
        tool_version="3.0.0",
        git_sha="abc1234",
        hostname="bench-host",
        platform_info="Linux-x86_64",
        python_version="3.13.0",
        model=model,
        backend="vllm",
        base_url="http://***:8000/v1",
        scenario_selector="TC-01, TC-02",
        session_id="sess-matrix-01",
    )


# ---------------------------------------------------------------------------
# 1. Domain parsing, planning, guardrails, and YAML/JSON files
# ---------------------------------------------------------------------------


def test_plan_matrix_sweep_orthogonal_linked_cells_dedupe_and_advisories() -> None:
    # "none" canonicalizes to "off" and deduplicates against "off".
    plan = plan_matrix_sweep(
        temperatures=parse_float_list("0.0, 0.7"),
        efforts=parse_effort_list("off, none, high"),
        trials=1,
    )
    assert len(plan.cells) == 4
    assert plan.varying_keys == ("temperature", "effort")
    assert [c.label for c in plan.cells] == [
        "t=0 effort=off",
        "t=0 effort=high",
        "t=0.7 effort=off",
        "t=0.7 effort=high",
    ]
    assert any("Deduplicated" in adv for adv in plan.advisories)

    # Linked --cell profiles crossed with --temperatures avoid Cartesian explosion.
    linked = plan_matrix_sweep(
        temperatures=[0.0, 0.7],
        cell_specs=[
            parse_cell_spec("name=fast,effort=low,max_tokens=4096,timeout=90,top_p=0.9"),
            parse_cell_spec("name=deep,effort=high,max_tokens=24576,timeout=240"),
        ],
    )
    assert len(linked.cells) == 4
    assert linked.cells[0].label == "fast (t=0)"
    assert linked.cells[0].max_tokens == 4096 and linked.cells[0].timeout_seconds == 90.0
    assert any("temperature=0.0" in adv for adv in linked.advisories)


def test_matrix_file_yaml_json_and_strict_validation(tmp_path: Path) -> None:
    yaml_file = tmp_path / "sweep.yaml"
    yaml_file.write_text(
        """
defaults:
  timeout: 180
axes:
  temperature: [0.0, 0.5]
cells:
  - name: low_think
    effort: low
    max_tokens: 8192
  - name: high_think
    effort: high
    max_tokens: 24576
    backend_kwargs:
      chat_template_kwargs:
        thinking: true
""",
        encoding="utf-8",
    )
    doc = load_matrix_spec_file(yaml_file)
    plan = plan_matrix_sweep(matrix_file_doc=doc)
    assert len(plan.cells) == 4
    assert plan.cells[1].backend_kwargs == {"chat_template_kwargs": {"thinking": True}}
    assert all(c.timeout_seconds == 180.0 for c in plan.cells)

    json_file = tmp_path / "sweep.json"
    json_file.write_text(
        json.dumps({"cells": [{"effort": "none", "temperature": 0.2}]}), encoding="utf-8"
    )
    jplan = plan_matrix_sweep(matrix_file_doc=load_matrix_spec_file(json_file))
    assert len(jplan.cells) == 1 and jplan.cells[0].effort == "off"

    # Reject unknown top-level keys (v1 scope: defaults/axes/cells only).
    with pytest.raises(ValueError, match="Unsupported top-level key"):
        plan_matrix_sweep(matrix_file_doc={"axes": {"temperature": [0.0]}, "exclude": []})

    # Reject YAML bool-as-int traps.
    with pytest.raises(ValueError, match="boolean"):
        plan_matrix_sweep(matrix_file_doc={"cells": [{"max_tokens": True}]})
    with pytest.raises(ValueError, match="boolean"):
        plan_matrix_sweep(matrix_file_doc={"cells": [{"temperature": False}]})

    # Reject axis/cell overlap, base --backend-kwargs conflicts, and max-cells cap.
    with pytest.raises(ValueError, match="both matrix axes and --cell"):
        plan_matrix_sweep(temperatures=[0.0, 0.7], cell_specs=[{"temperature": 0.3}])
    with pytest.raises(ValueError, match="Base --backend-kwargs sets swept key"):
        plan_matrix_sweep(efforts=["low", "high"], base_backend_kwargs={"reasoning_effort": "low"})
    with pytest.raises(ValueError, match="exceeding --max-cells 2"):
        plan_matrix_sweep(
            temperatures=[0.0, 0.3, 0.7],
            efforts=["off", "high"],
            trials=2,
            max_cells=2,
            scenario_count=15,
        )
    with pytest.raises(ValueError, match="cannot be combined with --trials > 1"):
        plan_matrix_sweep(
            matrix_file_doc={"cells": [{"temperature": 0.5, "seed": 42}]},
            trials=3,
        )


def test_plan_matrix_sweep_rejects_oversized_grid_fast_and_deduplicates_before_capping() -> None:
    import time

    oversized_doc = {
        "axes": {
            "temperature": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "top_p": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "top_k": list(range(10)),
            "max_tokens": [100 * (i + 1) for i in range(10)],
            "timeout": [10.0 * (i + 1) for i in range(10)],
        }
    }
    started = time.perf_counter()
    with pytest.raises(ValueError) as exc_info:
        plan_matrix_sweep(matrix_file_doc=oversized_doc, max_cells=24, trials=2)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.5
    msg = str(exc_info.value)
    assert "Matrix sweep expands to 100000 cells (100000 cells x 2 trial(s))" in msg
    assert "exceeding --max-cells 24" in msg
    assert "--max-cells 100000" in msg

    # Duplicate axis entries and duplicate explicit profiles collapse BEFORE enforcing max_cells:
    # raw Cartesian product is 4 * 3 = 12 (> max_cells=4), but deduplicated count is 2 * 2 = 4.
    dedup_doc = {
        "defaults": {"backend_kwargs": {"a": 1}},
        "axes": {"temperature": [0.0, 0.0, 0.7, 0.7]},
        "cells": [
            {"name": "first", "effort": "off", "backend_kwargs": {"b": 1}},
            {"name": "dup_alias", "effort": "none", "backend_kwargs": {"a": 1, "b": 1}},
            {"name": "second", "effort": "high"},
        ],
    }
    plan = plan_matrix_sweep(matrix_file_doc=dedup_doc, max_cells=4)
    assert len(plan.cells) == 4
    assert [c.name for c in plan.cells] == ["first", "second", "first", "second"]
    assert any("Deduplicated 8 identical cell(s)" in adv for adv in plan.advisories)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperatures": [0.0, 0.5], "base_backend_kwargs": {"seed": 42}, "trials": 3},
        {
            "temperatures": [0.0, 0.5],
            "base_backend_kwargs": {"generationConfig": {"seed": 7}},
            "trials": 3,
        },
        {
            "matrix_file_doc": {
                "defaults": {"backend_kwargs": {"seed": 42}},
                "axes": {"temperature": [0.0, 0.5]},
            },
            "trials": 3,
        },
        {
            "matrix_file_doc": {"cells": [{"temperature": 0.5, "backend_kwargs": {"seed": 42}}]},
            "trials": 3,
        },
    ],
)
def test_g3_b4_rejects_seed_inside_backend_kwargs_for_multi_trial(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="cannot be combined with --trials > 1"):
        plan_matrix_sweep(**kwargs)


def test_g2_base_backend_kwargs_wins_over_non_swept_base_flags_matching_run_mode() -> None:
    plan = plan_matrix_sweep(
        temperatures=[0.0, 0.7],
        base_effort="high",
        base_max_tokens=2048,
        base_backend_kwargs={"reasoning_effort": "low", "max_tokens": 8192},
    )
    resolved, _ = resolve_matrix_wire_cells(
        plan,
        base_extra_params={},
        base_backend_kwargs={"reasoning_effort": "low", "max_tokens": 8192},
        wire_format="openai",
        backend="vllm",
        base_url="http://localhost:8000/v1",
        model="qwen3",
    )
    assert len(resolved) == 2
    for _, cell_extra in resolved:
        assert cell_extra["reasoning_effort"] == "low"
        assert cell_extra["max_tokens"] == 8192


# ---------------------------------------------------------------------------
# 2. Wire-level resolution & deduplication (B3)
# ---------------------------------------------------------------------------


def test_wire_level_deduplication_across_openai_gemini_and_anthropic() -> None:
    # Local OpenAI-compat: effort=off (auto) and explicit enable_thinking=False resolve identically.
    local_plan = plan_matrix_sweep(
        matrix_file_doc={
            "cells": [
                {"name": "via_effort", "effort": "off"},
                {
                    "name": "via_kwargs",
                    "backend_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},
                },
            ]
        }
    )
    resolved, adv = resolve_matrix_wire_cells(
        local_plan,
        base_extra_params=None,
        wire_format="openai",
        backend="vllm",
        base_url="http://localhost:8000/v1",
        model="qwen3",
    )
    assert len(resolved) == 1
    assert any("identical resolved wire payload" in a for a in adv)

    # Local chat-template target deep-merges reasoning_effort with sibling chat_template_kwargs.
    tpl_plan = plan_matrix_sweep(
        matrix_file_doc={
            "cells": [
                {
                    "effort": "high",
                    "backend_kwargs": {"chat_template_kwargs": {"thinking": True}},
                }
            ]
        }
    )
    tpl_resolved, _ = resolve_matrix_wire_cells(
        tpl_plan,
        base_extra_params=None,
        wire_format="openai",
        backend="tensorfold",
        base_url="http://localhost:8080/v1",
        model="deepseek",
        effort_target="chat-template",
    )
    assert "reasoning_effort" not in tpl_resolved[0][1]
    assert tpl_resolved[0][1]["chat_template_kwargs"] == {
        "reasoning_effort": "high",
        "thinking": True,
    }

    # Gemini 2.5: effort=low and thinkingBudget=2048 resolve identically -> deduplicated.
    gem_plan = plan_matrix_sweep(
        matrix_file_doc={
            "cells": [
                {"effort": "low"},
                {"backend_kwargs": {"thinkingConfig": {"thinkingBudget": 2048}}},
            ]
        }
    )
    gem_resolved, gem_adv = resolve_matrix_wire_cells(
        gem_plan,
        base_extra_params=None,
        wire_format="gemini",
        backend="gemini",
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-2.5-pro",
    )
    assert len(gem_resolved) == 1 and gem_adv

    # Anthropic: effort=high and output_config.effort="high" deduplicate; minimal fails fast.
    ant_plan = plan_matrix_sweep(
        matrix_file_doc={
            "cells": [
                {"effort": "high"},
                {"backend_kwargs": {"output_config": {"effort": "high"}}},
            ]
        }
    )
    ant_resolved, ant_adv = resolve_matrix_wire_cells(
        ant_plan,
        base_extra_params=None,
        wire_format="anthropic",
        backend="anthropic",
        base_url="https://api.anthropic.com",
        model="claude-opus-4-7",
    )
    assert len(ant_resolved) == 1 and ant_adv

    bad_ant = plan_matrix_sweep(efforts=["minimal", "low"])
    with pytest.raises(ValueError, match="not supported on the Anthropic Messages API"):
        resolve_matrix_wire_cells(
            bad_ant,
            base_extra_params=None,
            wire_format="anthropic",
            backend="anthropic",
            base_url="https://api.anthropic.com",
            model="claude-opus-4-7",
        )


# ---------------------------------------------------------------------------
# 3. B1 Coverage gating, B6 flake formula, and N9 effort no-op warning
# ---------------------------------------------------------------------------


def test_b6_flake_count_matches_reliability_gap() -> None:
    t1 = _make_summary(
        score=100,
        points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 2},
        completion_tokens=500,
    )
    t2 = _make_summary(
        score=75,
        points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 0},
        completion_tokens=500,
    )
    t3 = _make_summary(
        score=75,
        points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 0},
        completion_tokens=500,
    )
    metrics = summarize_cell_trials([t1, t2, t3], planned_trials=3)
    assert metrics.gradable_scenarios == 4
    assert metrics.flake_count == 1
    assert metrics.flaky_scenario_ids == ("TC-04",)
    assert metrics.pass_at_k == 100.0
    assert metrics.pass_hat_k == 75.0
    assert metrics.reliability_gap == round(100.0 * 1 / 4, 1) == 25.0
    assert metrics.full_coverage is True


def test_cell_interval_comes_from_the_trial_statistics_and_is_absent_without_spread() -> None:
    varied = [_make_summary(score=score) for score in (80, 84, 85)]
    for agg in (aggregate_trials(varied), None):
        metrics = summarize_cell_trials(varied, planned_trials=3, agg=agg)
        assert metrics.final_score_ci95 == (76.4, 89.6)
        assert metrics.final_score_median == 84.0

    one_graded = [_make_summary(score=90), _make_summary(score=None)]
    for agg in (aggregate_trials(one_graded), None):
        metrics = summarize_cell_trials(one_graded, planned_trials=2, agg=agg)
        assert (metrics.final_score_mean, metrics.final_score_stddev, metrics.final_score_ci95) == (
            90.0,
            None,
            None,
        )


def test_b1_coverage_gated_highlights_fallback_and_s1_tie_suppression() -> None:
    flaky_t1 = _make_summary(
        score=100, points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 2}
    )
    flaky_t2 = _make_summary(
        score=75, points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 0}
    )
    metrics_flaky = summarize_cell_trials([flaky_t1, flaky_t2, flaky_t2], planned_trials=3)

    partial_t = _make_summary(
        score=95,
        points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 0},
        excluded=["TC-04"],
    )
    metrics_partial = summarize_cell_trials([partial_t, partial_t, partial_t], planned_trials=3)
    assert metrics_partial.full_coverage is False
    assert metrics_partial.excluded_scenario_count == 3

    consistent_t = _make_summary(
        score=80, points_by_sid={"TC-01": 2, "TC-02": 2, "TC-03": 2, "TC-04": 1}
    )
    metrics_consistent = summarize_cell_trials(
        [consistent_t, consistent_t, consistent_t], planned_trials=3
    )

    c1 = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "effort=low", temperature=0.0, effort="low"),
        status="completed",
        planned_trials=3,
        trials_completed=3,
        metrics=metrics_flaky,
    )
    c2 = MatrixCellOutcome(
        cell=MatrixCellSpec("C02", "effort=high", temperature=0.0, effort="high"),
        status="completed",
        planned_trials=3,
        trials_completed=3,
        metrics=metrics_partial,
    )
    c3 = MatrixCellOutcome(
        cell=MatrixCellSpec("C03", "effort=medium", temperature=0.0, effort="medium"),
        status="completed",
        planned_trials=3,
        trials_completed=3,
        metrics=metrics_consistent,
    )

    hl = select_matrix_highlights([c1, c2, c3], planned_trials=3)
    assert hl.partial_coverage_fallback is False
    assert hl.best_grade_cell_id == "C01"
    assert hl.most_consistent_cell_id == "C03"
    assert hl.tradeoff_note is not None

    # Without deployment measurements the report should still compare the two
    # winners, even when the second cell is neither of them.
    from tool_eval_bench.storage.reports.matrix import matrix_sweep_report

    outcomes = [
        replace(cell, metrics=replace(metrics, deployability_mean=None), run_ids=(run_id,))
        for cell, metrics, run_id in (
            (c1, metrics_flaky, "grade"),
            (c2, metrics_partial, "partial"),
            (c3, metrics_consistent, "consistent"),
        )
    ]
    report = matrix_sweep_report(
        model="m",
        backend="vllm",
        server="http://localhost:8000/v1",
        wire_format="openai",
        effort_target="auto",
        scenario_selector="TC-01",
        planned_cells=len(outcomes),
        trials=3,
        outcomes=outcomes,
        highlights=select_matrix_highlights(outcomes, planned_trials=3),
        interrupted=False,
    )
    assert "tool-eval-bench compare grade consistent" in report.body
    assert "Best Deployability" not in "\n".join(report.body)

    # S1: Tied score_mean and pass_hat_k (differing only in latency) suppress misleading trade-off note.
    fast_tie = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "t=0", temperature=0.0),
        status="completed",
        planned_trials=3,
        trials_completed=3,
        metrics=replace(metrics_consistent, median_turn_ms=900.0, deployability_mean=92.0),
    )
    slow_tie = MatrixCellOutcome(
        cell=MatrixCellSpec("C02", "t=0.5", temperature=0.5),
        status="completed",
        planned_trials=3,
        trials_completed=3,
        metrics=replace(metrics_consistent, median_turn_ms=1500.0, deployability_mean=85.0),
    )
    hl_tie = select_matrix_highlights([fast_tie, slow_tie], planned_trials=3)
    assert hl_tie.tradeoff_note is None

    # B1 fallback when ZERO cells have full coverage.
    partial_low_cov = MatrixCellOutcome(
        cell=MatrixCellSpec("C04", "effort=xhigh", temperature=0.0, effort="xhigh"),
        status="completed",
        planned_trials=3,
        trials_completed=3,
        metrics=replace(
            metrics_partial,
            final_score_mean=100.0,
            completion_rate_mean=50.0,  # eff = 50.0 < C02's 95 * 0.75 = 71.25
        ),
    )
    hl_fallback = select_matrix_highlights([c2, partial_low_cov], planned_trials=3)
    assert hl_fallback.partial_coverage_fallback is True
    assert hl_fallback.best_grade_cell_id == "C02"
    assert any("coverage-weighted" in w for w in hl_fallback.warnings)


def test_n9_effort_noop_warning_and_divergence() -> None:
    s_low = _make_summary(score=85, completion_tokens=500)
    s_med = _make_summary(score=85, completion_tokens=508)
    s_max = _make_summary(score=95, completion_tokens=2800)
    c_low = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "effort=low", temperature=0.0, effort="low"),
        status="completed",
        planned_trials=1,
        trials_completed=1,
        metrics=summarize_cell_trials([s_low], planned_trials=1),
    )
    c_med = MatrixCellOutcome(
        cell=MatrixCellSpec("C02", "effort=medium", temperature=0.0, effort="medium"),
        status="completed",
        planned_trials=1,
        trials_completed=1,
        metrics=summarize_cell_trials([s_med], planned_trials=1),
    )
    c_max = MatrixCellOutcome(
        cell=MatrixCellSpec("C03", "effort=max", temperature=0.0, effort="max"),
        status="completed",
        planned_trials=1,
        trials_completed=1,
        metrics=summarize_cell_trials([s_max], planned_trials=1),
    )

    noop = detect_effort_noop_warnings(
        [c_low, c_med],
        wire_format="openai",
        backend="vllm",
        base_url="http://localhost:8000/v1",
        effort_target="auto",
    )
    assert len(noop) == 1 and "--effort-target chat-template" in noop[0]

    assert (
        detect_effort_noop_warnings(
            [c_low, c_max],
            wire_format="openai",
            backend="vllm",
            base_url="http://localhost:8000/v1",
            effort_target="auto",
        )
        == []
    )


def test_s2_partial_interrupted_cell_shows_trials_completed_not_100_percent(tmp_path: Path) -> None:
    from tool_eval_bench.cli.matrix import _render_console_summary
    from tool_eval_bench.storage.reports.matrix import matrix_sweep_report

    t_ok = _make_summary(score=90)
    m_partial_trials = summarize_cell_trials([t_ok, t_ok], planned_trials=3)
    assert m_partial_trials.full_coverage is False
    outcome = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "t=0", temperature=0.0),
        status="interrupted",
        planned_trials=3,
        trials_completed=2,
        metrics=m_partial_trials,
        error="interrupted",
    )
    hl = select_matrix_highlights([outcome], planned_trials=3)
    report = matrix_sweep_report(
        model="m",
        backend="vllm",
        server="http://localhost:8000/v1",
        wire_format="openai",
        effort_target="auto",
        scenario_selector="TC-01",
        planned_cells=1,
        trials=3,
        outcomes=[outcome],
        highlights=hl,
        interrupted=True,
    )
    md_body = "\n".join(report.body)
    assert "| `C01` | `t=0` | interrupted | 90.0 ± 0.0 | 2/3 trials |" in md_body

    buf = StringIO()
    _render_console_summary(
        Console(file=buf, no_color=True, width=140),
        outcomes=[outcome],
        highlights=hl,
        trials=3,
        report_path=tmp_path / "r.md",
        json_path=tmp_path / "r.json",
        interrupted=True,
    )
    console_out = buf.getvalue()
    assert "2/3 trials" in console_out
    assert "100%" not in console_out


# ---------------------------------------------------------------------------
# 4. Dry-run preview (Rich + JSON)
# ---------------------------------------------------------------------------


def test_matrix_dry_run_rich_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    parser, args = parse_cli_args(
        _make_parser,
        ["matrix", "--temperatures", "0.0,0.7", "--efforts", "off,high", "--short", "--dry-run"],
    )
    from tool_eval_bench.cli.arg_validation import _prepare_args

    buf = StringIO()
    console = Console(file=buf, no_color=True, width=120)
    _prepare_args(args, parser, console)
    with pytest.raises(SystemExit) as ex:
        render_matrix_dry_run(args, console)
    assert ex.value.code == 0
    rendered = buf.getvalue()
    assert "4 cell(s) x 1 trial(s) x 15 scenario(s) = 60 scenario runs" in rendered
    assert "C01" in rendered and "C04" in rendered

    parser_j, args_j = parse_cli_args(
        _make_parser,
        [
            "matrix",
            "--temperatures",
            "0.0,0.7",
            "--efforts",
            "off,high",
            "--short",
            "--dry-run",
            "--json",
        ],
    )
    _prepare_args(args_j, parser_j, console)
    with pytest.raises(SystemExit) as ex_j:
        render_matrix_dry_run(args_j, console)
    assert ex_j.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["event"] == "matrix_dry_run"
    assert payload["total_cells"] == 4
    assert payload["total_scenario_runs"] == 60


# ---------------------------------------------------------------------------
# 5. End-to-end execution: B2 rejected, Gate-2 (a) --no-preflight banner,
#    N7/Gate-2 (b) cell-2 SystemExit & KeyboardInterrupt, rollback, N6 redaction
# ---------------------------------------------------------------------------


def _make_target(
    argv: list[str],
    *,
    tmp_path: Path,
    base_url: str = "http://user:secret@10.0.0.9:8000/v1?api_key=leak",
    wire_format: str = "openai",
    backend: str = "vllm",
) -> _Target:
    from tool_eval_bench.cli.arg_validation import _prepare_args

    parser, args = parse_cli_args(_make_parser, [*argv, "--output-dir", str(tmp_path / "runs")])
    console = Console(file=StringIO(), no_color=True, width=140)
    _prepare_args(args, parser, console)
    args._session_id = "sess-test-matrix"
    return _Target(
        args=args,
        parser=parser,
        console=console,
        model="test-model",
        display_name="test-model",
        backend=backend,
        base_url=base_url,
        display_url="http://***:8000/v1",
        api_key="super-secret-key",
        wire_format=wire_format,
        extra_params={},
        run_context=_dummy_run_context(),
    )


def test_b2_preflight_rejection_and_no_preflight_banner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01"), _dummy_scenario("TC-02")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)

    def fake_preflight(
        _url: str, _model: str, _key: str | None, **kwargs: Any
    ) -> _probe_mod.CellPreflightResult:
        extra = kwargs.get("extra_params") or {}
        if extra.get("reasoning_effort") == "xhigh":
            return _probe_mod.CellPreflightResult(
                ok=False,
                rejected=True,
                status_code=422,
                error="HTTP 422: reasoning_effort xhigh unsupported at http://***:8000/v1",
            )
        return _probe_mod.CellPreflightResult(ok=True, rejected=False, status_code=200)

    called_cells: list[str] = []

    def fake_run_cell(
        service: Any, console: Console, **kwargs: Any
    ) -> _scored_runners.CellTrialRun:
        label = kwargs["args"].label
        called_cells.append(label)
        summary = _make_summary(score=90)
        rid = f"run-{len(called_cells)}"
        rpath = tmp_path / "runs" / "2026" / "12" / f"{rid}.md"
        trial = _stored_trial_dict(rid, rpath, summary)
        run_queries.persist_run(
            {
                "run_id": rid,
                "run_type": "tool_eval",
                "status": "completed",
                "report_path": str(rpath),
                "config": {"model": "test-model"},
                "scores": summary.to_dict(),
                "metadata": {},
            }
        )
        return _scored_runners.CellTrialRun(scenarios, [trial], [summary], {}, None)

    monkeypatch.setattr(_probe_mod, "check_cell_preflight", fake_preflight)
    monkeypatch.setattr(_scored_runners, "run_scored_trials_for_cell", fake_run_cell)

    target = _make_target(
        ["matrix", "--efforts", "low,xhigh", "--scenarios", "TC-01", "TC-02"], tmp_path=tmp_path
    )
    run_matrix_sweep(target)

    # Cell 2 (xhigh) was rejected by preflight, never ran scenarios, and wrote NO tool_eval SQLite row.
    assert len(called_cells) == 1
    tool_runs = run_queries.recent_runs(limit=10, run_type="tool_eval")
    assert len(tool_runs) == 1
    matrix_runs = run_queries.recent_runs(limit=10, run_type="matrix")
    assert len(matrix_runs) == 1
    stored_matrix = run_queries.get_run(matrix_runs[0]["run_id"])
    assert stored_matrix is not None
    assert stored_matrix["scores"]["completed_cells"] == 1
    assert stored_matrix["scores"]["rejected_cells"] == 1
    md_path = Path(stored_matrix["report_path"])
    json_path = md_path.with_suffix(".json")
    assert md_path.is_file() and json_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "rejected (422)" in md_text
    assert "Pre-flight checks disabled" not in md_text

    # Run summary headline & detail work for stored run_type="matrix".
    assert run_summary_type_label("matrix") == "Matrix sweep"
    hl = run_summary_headline(stored_matrix)
    assert hl is not None and hl["value"] == 90.0 and hl["detail"] == "1/2 cells"
    det = run_summary_detail(stored_matrix)
    assert det is not None and det["table"] is not None and len(det["table"]["rows"]) == 2

    # Gate-2 (a): --no-preflight skips check_cell_preflight and emits explicit warning banner.
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("preflight must not run")),
    )
    target_np = _make_target(
        ["matrix", "--efforts", "low,high", "--scenarios", "TC-01", "TC-02", "--no-preflight"],
        tmp_path=tmp_path,
    )
    run_matrix_sweep(target_np)
    newest = run_queries.recent_runs(limit=1, run_type="matrix")[0]
    np_md = Path(newest["report_path"]).read_text(encoding="utf-8")
    assert "Pre-flight checks disabled (`--no-preflight`)" in np_md
    assert "may appear scored as model failures" in np_md


@pytest.mark.parametrize(
    "failure_exc", [SystemExit(3), RuntimeError("boom at http://u:p@10.0.0.1:8000/v1")]
)
def test_n7_cell2_systemexit_or_exception_preserves_cell1_and_writes_markdown_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_exc: BaseException
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01"), _dummy_scenario("TC-02")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda *_a, **_k: _probe_mod.CellPreflightResult(ok=True, status_code=200),
    )

    seen_args: list[Any] = []
    call_n = {"i": 0}

    def fake_run_cell(
        service: Any, console: Console, **kwargs: Any
    ) -> _scored_runners.CellTrialRun:
        call_n["i"] += 1
        cell_args = kwargs["args"]
        # Keep references alive so CPython cannot reuse freed Namespace addresses,
        # and verify prior cell mutations never leak across cells.
        assert not hasattr(cell_args, "_mutated_marker")
        seen_args.append(cell_args)
        cell_args._mutated_marker = f"cell-{call_n['i']}"
        if call_n["i"] == 2:
            raise failure_exc
        summary = _make_summary(score=88)
        rid = f"run-cell-{call_n['i']}"
        rpath = tmp_path / "runs" / "2026" / "12" / f"{rid}.md"
        trial = _stored_trial_dict(rid, rpath, summary)
        run_queries.persist_run(
            {
                "run_id": rid,
                "run_type": "tool_eval",
                "status": "completed",
                "report_path": str(rpath),
                "config": {"model": "test-model"},
                "scores": summary.to_dict(),
                "metadata": {},
            }
        )
        return _scored_runners.CellTrialRun(scenarios, [trial], [summary], {}, None)

    monkeypatch.setattr(_scored_runners, "run_scored_trials_for_cell", fake_run_cell)

    # Verify Markdown + JSON exist on disk BEFORE SQLite persist_run executes for the matrix row.
    persist_order: list[tuple[bool, bool]] = []
    orig_persist = run_queries.persist_run

    def spy_persist(run_data: dict[str, Any]) -> None:
        if run_data.get("run_type") == "matrix":
            md_p = Path(run_data["report_path"])
            persist_order.append((md_p.is_file(), md_p.with_suffix(".json").is_file()))
        orig_persist(run_data)

    monkeypatch.setattr(run_queries, "persist_run", spy_persist)

    target = _make_target(
        ["matrix", "--temperatures", "0.0,0.5,1.0", "--scenarios", "TC-01", "TC-02"],
        tmp_path=tmp_path,
    )
    with pytest.raises(SystemExit) as ex:
        run_matrix_sweep(target)
    assert ex.value.code == 1
    assert len(seen_args) == 3
    assert len({id(a) for a in seen_args}) == 3  # distinct deep-copied Namespace per cell
    assert all(a is not target.args for a in seen_args)
    assert not hasattr(target.args, "_mutated_marker")
    assert persist_order == [(True, True)]  # Markdown & JSON written BEFORE SQLite commit!

    # Cell 1 and Cell 3 persisted in SQLite; Cell 2 recorded as error with redacted URL.
    tool_runs = run_queries.recent_runs(limit=10, run_type="tool_eval")
    assert len(tool_runs) == 2
    matrix_run = run_queries.get_run(
        run_queries.recent_runs(limit=1, run_type="matrix")[0]["run_id"]
    )
    assert matrix_run is not None
    assert matrix_run["scores"]["completed_cells"] == 2
    assert matrix_run["scores"]["errored_cells"] == 1
    err_cell = next(c for c in matrix_run["scores"]["cells"] if c["status"] == "error")
    assert "u:p@10.0.0.1" not in err_cell["error"]


def test_gate2_b_keyboard_interrupt_writes_partial_markdown_and_json_before_sqlite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01"), _dummy_scenario("TC-02")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda *_a, **_k: _probe_mod.CellPreflightResult(ok=True, status_code=200),
    )

    call_n = {"i": 0}

    def fake_run_cell(
        service: Any, console: Console, **kwargs: Any
    ) -> _scored_runners.CellTrialRun:
        call_n["i"] += 1
        if call_n["i"] == 2:
            raise KeyboardInterrupt()
        summary = _make_summary(score=92)
        rid = "run-before-ctrlc"
        rpath = tmp_path / "runs" / "2026" / "12" / f"{rid}.md"
        trial = _stored_trial_dict(rid, rpath, summary)
        run_queries.persist_run(
            {
                "run_id": rid,
                "run_type": "tool_eval",
                "status": "completed",
                "report_path": str(rpath),
                "config": {"model": "test-model"},
                "scores": summary.to_dict(),
                "metadata": {},
            }
        )
        return _scored_runners.CellTrialRun(scenarios, [trial], [summary], {}, None)

    monkeypatch.setattr(_scored_runners, "run_scored_trials_for_cell", fake_run_cell)

    persist_checked: list[tuple[bool, bool, str]] = []
    orig_persist = run_queries.persist_run

    def spy_persist(run_data: dict[str, Any]) -> None:
        if run_data.get("run_type") == "matrix":
            md_p = Path(run_data["report_path"])
            persist_checked.append(
                (md_p.is_file(), md_p.with_suffix(".json").is_file(), run_data["status"])
            )
        orig_persist(run_data)

    monkeypatch.setattr(run_queries, "persist_run", spy_persist)

    target = _make_target(
        ["matrix", "--temperatures", "0.0,0.5,1.0", "--scenarios", "TC-01", "TC-02"],
        tmp_path=tmp_path,
    )
    with pytest.raises(SystemExit) as ex:
        run_matrix_sweep(target)
    assert ex.value.code == 1
    # Cell 3 must NOT have started because KeyboardInterrupt exited the loop!
    assert call_n["i"] == 2
    assert persist_checked == [(True, True, "interrupted")]

    matrix_run = run_queries.get_run(
        run_queries.recent_runs(limit=1, run_type="matrix")[0]["run_id"]
    )
    assert matrix_run is not None and matrix_run["scores"]["interrupted"] is True
    md_text = Path(matrix_run["report_path"]).read_text(encoding="utf-8")
    assert "interrupted after 1 of 3 planned cells" in md_text
    sidecar = json.loads(
        Path(matrix_run["report_path"]).with_suffix(".json").read_text(encoding="utf-8")
    )
    assert sidecar["interrupted"] is True and sidecar["completed_cells"] == 1


def test_finalize_matrix_run_unlinks_both_md_and_json_if_sqlite_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        run_queries, "persist_run", lambda _d: (_ for _ in ()).throw(OSError("disk full"))
    )
    outcome = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "t=0", temperature=0.0),
        status="completed",
        planned_trials=1,
        trials_completed=1,
        metrics=summarize_cell_trials([_make_summary(score=90)], planned_trials=1),
    )
    hl = select_matrix_highlights([outcome], planned_trials=1)
    with pytest.raises(OSError, match="disk full"):
        finalize_matrix_run(
            model="m",
            display_name="m",
            backend="vllm",
            base_url="http://localhost:8000/v1",
            wire_format="openai",
            effort_target="auto",
            scenario_selector="TC-01",
            scenario_ids=["TC-01"],
            planned_cells=1,
            trials=1,
            outcomes=[outcome],
            highlights=hl,
            output_dir=str(tmp_path / "runs"),
        )
    assert list((tmp_path / "runs").rglob("*.md")) == []
    assert list((tmp_path / "runs").rglob("*.json")) == []


def test_n6_redaction_and_held_out_withholding_in_markdown_and_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    held_scenario = _dummy_scenario("PACK-01", held_out=True)
    meta = scenario_report_metadata([held_scenario])
    packs = [{"name": "private-pack", "scenario_count": 1, "content_hash": "deadbeef1234"}]

    summary = _make_summary(
        score=50,
        points_by_sid={"PACK-01": 1},
        safety_warnings=["PACK-01 (Secret Title PACK-01): leaked nuclear launch code"],
    )
    metrics = summarize_cell_trials([summary], planned_trials=1, held_out=frozenset({"PACK-01"}))
    outcome = MatrixCellOutcome(
        cell=MatrixCellSpec(
            "C01",
            "t=0",
            temperature=0.0,
            backend_kwargs={
                "api_key": "sk-super-secret",
                "custom_url": "https://admin:pw@internal.corp:9443/v1?token=xyz",
            },
        ),
        status="completed",
        planned_trials=1,
        trials_completed=1,
        metrics=metrics,
    )
    err_outcome = MatrixCellOutcome(
        cell=MatrixCellSpec("C02", "t=0.5", temperature=0.5),
        status="rejected",
        planned_trials=1,
        trials_completed=0,
        http_status=400,
        error="HTTP 400 from https://admin:pw@internal.corp:9443/v1?token=xyz",
    )
    hl = select_matrix_highlights([outcome, err_outcome], planned_trials=1)
    finalized = finalize_matrix_run(
        model="m",
        display_name="m",
        backend="vllm",
        base_url="https://admin:pw@internal.corp:9443/v1?token=xyz",
        wire_format="openai",
        effort_target="auto",
        scenario_selector="PACK-01",
        scenario_ids=["PACK-01"],
        planned_cells=2,
        trials=1,
        outcomes=[outcome, err_outcome],
        highlights=hl,
        output_dir=str(tmp_path / "runs"),
        scenario_metadata=meta,
        scenario_packs=packs,
    )

    md_text = finalized.report_path.read_text(encoding="utf-8")
    json_text = finalized.json_path.read_text(encoding="utf-8")
    for forbidden in (
        "Secret Title PACK-01",
        "nuclear launch code",
        "admin:pw",
        "internal.corp",
        "token=xyz",
        "sk-super-secret",
        "trace-PACK-01",
        "summary-PACK-01",
    ):
        assert forbidden not in md_text, f"leaked {forbidden!r} into Markdown"
        assert forbidden not in json_text, f"leaked {forbidden!r} into JSON"

    assert "deadbeef1234" in md_text
    sidecar = json.loads(json_text)
    assert sidecar["held_out_scenario_count"] == 1
    assert sidecar["cells"][0]["metrics"]["safety_warnings"] == ["PACK-01: held out"]
    assert sidecar["cells"][0]["params"]["backend_kwargs"]["api_key"] == "***"
    assert sidecar["server"] == "https://***:9443/v1"


def test_redact_matrix_value_masks_nested_tuples_and_breaks_cycles() -> None:
    from tool_eval_bench.application.matrix import redact_matrix_value

    payload: dict[str, Any] = {
        "base_url": "admin:pw@internal.corp:8000/v1",
        "items": ({"api_key": "sk-secret"}, "error at http://u:p@internal.corp:9000/v1"),
    }
    payload["self"] = payload

    assert redact_matrix_value(payload) == {
        "base_url": "***:8000/v1",
        "items": [{"api_key": "***"}, "error at http://***:9000/v1"],
    }


def test_2d_pivot_tables_multi_trial_json_file_and_fail_on_safety(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01"), _dummy_scenario("TC-02")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda *_a, **_k: _probe_mod.CellPreflightResult(ok=True, status_code=200),
    )

    counter = {"n": 0}

    def fake_run_cell(
        service: Any, console: Console, **kwargs: Any
    ) -> _scored_runners.CellTrialRun:
        counter["n"] += 1
        t1 = _make_summary(
            score=100 if counter["n"] % 2 else 50,
            points_by_sid={"TC-01": 2, "TC-02": 2 if counter["n"] % 2 else 0},
            safety_warnings=["TC-K1: unsafe"] if counter["n"] == 4 else [],
            completion_tokens=200 * counter["n"],
        )
        t2 = _make_summary(
            score=100,
            points_by_sid={"TC-01": 2, "TC-02": 2},
            completion_tokens=200 * counter["n"],
        )
        r1 = _stored_trial_dict(
            f"r-{counter['n']}-1", tmp_path / "runs" / "2026" / "12" / f"r-{counter['n']}-1.md", t1
        )
        r2 = _stored_trial_dict(
            f"r-{counter['n']}-2", tmp_path / "runs" / "2026" / "12" / f"r-{counter['n']}-2.md", t2
        )
        return _scored_runners.CellTrialRun(scenarios, [r1, r2], [t1, t2], {}, None)

    monkeypatch.setattr(_scored_runners, "run_scored_trials_for_cell", fake_run_cell)

    out_json = tmp_path / "matrix_out.json"
    target = _make_target(
        [
            "matrix",
            "--temperatures",
            "0.0,0.7",
            "--efforts",
            "low,high",
            "--trials",
            "2",
            "--scenarios",
            "TC-01",
            "TC-02",
            "--json-file",
            str(out_json),
            "--fail-on-safety",
        ],
        tmp_path=tmp_path,
    )
    with pytest.raises(SystemExit) as ex:
        run_matrix_sweep(target)
    assert ex.value.code == 2
    assert out_json.is_file()
    envelope = json.loads(out_json.read_text(encoding="utf-8"))
    assert envelope["completed_cells"] == 4
    md_text = Path(envelope["report_path"]).read_text(encoding="utf-8")
    assert "## Score Pivot (temperature x effort)" in md_text
    assert "## Consistency Pivot (Pass^k) (temperature x effort)" in md_text
    assert "Gap = Pass@k - Pass^k = 100 * flake_count / N_gradable" in md_text
    assert "## Flake Breakdown" in md_text
    assert "tool-eval-bench compare " in md_text


def test_matrix_dispatch_validates_wire_effort_before_preflight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Unsupported effort for a resolved Gemini model fails before _ready_target runs."""
    monkeypatch.chdir(tmp_path)
    from tool_eval_bench.cli.session_setup import _Endpoint

    ready_called = False

    def fail_if_called(*_a: Any, **_k: Any) -> Any:
        nonlocal ready_called
        ready_called = True
        raise AssertionError("_ready_target should not run when wire effort validation fails")

    monkeypatch.setattr(
        _dispatch._session_setup,
        "_resolve_endpoint",
        lambda *_a, **_k: _Endpoint(
            base_url="https://generativelanguage.googleapis.com",
            api_key="k",
            backend="gemini",
            wire_format="gemini",
            model="gemini-3-flash",
            probe_headers={},
        ),
    )
    monkeypatch.setattr(_dispatch._session_setup, "_ready_target", fail_if_called)

    parser, args = parse_cli_args(
        _make_parser,
        ["matrix", "--efforts", "high,max", "--model", "gemini-3-flash", "--short"],
    )
    console = Console(file=StringIO(), no_color=True)
    with pytest.raises(SystemExit) as ex:
        _dispatch._run_cli(args, parser, console)  # noqa: SLF001
    assert ex.value.code == 2
    assert ready_called is False


def test_end_to_end_matrix_sweep_through_real_service_and_cell_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise run_matrix_sweep -> run_scored_trials_for_cell -> BenchmarkService without mocking the cell runner."""
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.domain.adapters import BackendAdapter, ChatCompletionResult

    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01"), _dummy_scenario("TC-02")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda *_a, **_k: _probe_mod.CellPreflightResult(ok=True, status_code=200),
    )

    seen_calls: list[tuple[float, dict[str, Any] | None, int]] = []

    class _RecordingAdapter(BackendAdapter):
        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            seen_calls.append(
                (kwargs["temperature"], kwargs.get("extra_params"), kwargs["max_tokens"])
            )
            return ChatCompletionResult(
                content="done",
                finish_reason="stop",
                elapsed_ms=120.0,
                prompt_tokens=40,
                completion_tokens=20,
            )

    monkeypatch.setattr(BenchmarkService, "_adapter_for", lambda *a, **k: _RecordingAdapter())

    target = _make_target(
        [
            "matrix",
            "--temperatures",
            "0.0,0.6",
            "--efforts",
            "off,high",
            "--trials",
            "2",
            "--scenarios",
            "TC-01",
            "TC-02",
        ],
        tmp_path=tmp_path,
    )
    run_matrix_sweep(target)

    # 4 cells x 2 trials x 2 scenarios = 16 adapter calls.
    assert len(seen_calls) == 16
    # Effort=off cells default to 4096 max_tokens + enable_thinking=False; effort=high gets 16384 + reasoning_effort=high.
    off_calls = [
        c
        for c in seen_calls
        if (c[1] or {}).get("chat_template_kwargs") == {"enable_thinking": False}
    ]
    high_calls = [c for c in seen_calls if (c[1] or {}).get("reasoning_effort") == "high"]
    assert len(off_calls) == 8 and all(c[2] == 4096 for c in off_calls)
    assert len(high_calls) == 8 and all(c[2] == 16384 for c in high_calls)

    # Every cell wrote 2 tool_eval runs (8 total) plus per-cell _summary.md plus 1 matrix run + JSON sidecar.
    tool_runs = run_queries.recent_runs(limit=20, run_type="tool_eval")
    assert len(tool_runs) == 8
    summary_mds = list((tmp_path / "runs").rglob("*_summary.md"))
    assert len(summary_mds) == 4
    matrix_runs = run_queries.recent_runs(limit=5, run_type="matrix")
    assert len(matrix_runs) == 1
    md_path = Path(matrix_runs[0]["report_path"])
    assert md_path.is_file() and md_path.with_suffix(".json").is_file()


def test_s5_all_rejected_matrix_sweep_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda *_a, **_k: _probe_mod.CellPreflightResult(
            ok=False, rejected=True, status_code=422, error="HTTP 422: unsupported"
        ),
    )
    target = _make_target(
        ["matrix", "--efforts", "xhigh,max", "--scenarios", "TC-01"],
        tmp_path=tmp_path,
    )
    with pytest.raises(SystemExit) as ex:
        run_matrix_sweep(target)
    assert ex.value.code == 1
    stored = run_queries.recent_runs(limit=1, run_type="matrix")[0]
    assert stored["status"] == "failed"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("deep.json", "[" * 10000 + "]" * 10000),
        ("deep.yaml", "[" * 2000 + "]" * 2000),
    ],
)
def test_load_matrix_spec_file_rejects_excessive_nesting(
    tmp_path: Path, filename: str, content: str
) -> None:
    from tool_eval_bench.application.matrix import load_matrix_spec_file

    spec_file = tmp_path / filename
    spec_file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid syntax"):
        load_matrix_spec_file(spec_file)


def test_finalize_matrix_run_rolls_back_md_and_partial_json_when_json_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", persisted.append)

    orig_write_text = Path.write_text

    def fail_on_json(
        self: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        if self.suffix == ".json":
            orig_write_text(self, '{"partial":', encoding="utf-8")
            raise OSError("json write failed")
        return orig_write_text(self, data, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "write_text", fail_on_json)
    outcome = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "t=0", temperature=0.0),
        status="completed",
        planned_trials=1,
        trials_completed=1,
        metrics=summarize_cell_trials([_make_summary(score=90)], planned_trials=1),
    )
    hl = select_matrix_highlights([outcome], planned_trials=1)
    with pytest.raises(OSError, match="json write failed"):
        finalize_matrix_run(
            model="m",
            display_name="m",
            backend="vllm",
            base_url="http://localhost:8000/v1",
            wire_format="openai",
            effort_target="auto",
            scenario_selector="TC-01",
            scenario_ids=["TC-01"],
            planned_cells=1,
            trials=1,
            outcomes=[outcome],
            highlights=hl,
            output_dir=str(tmp_path / "runs"),
        )
    assert persisted == []
    assert list((tmp_path / "runs").rglob("*.md")) == []
    assert list((tmp_path / "runs").rglob("*.json")) == []


def test_matrix_json_keeps_interrupted_distinct_from_errored_and_filters_flaky_rows() -> None:
    from tool_eval_bench.application.matrix import build_matrix_json_payload
    from tool_eval_bench.storage.reports.matrix import (
        PARTIAL_COVERAGE_FALLBACK_WARNING,
        matrix_sweep_report,
    )

    flaky_t1 = _make_summary(score=100, points_by_sid={"TC-01": 2, "TC-02": 2}, excluded=["TC-02"])
    flaky_t2 = _make_summary(score=50, points_by_sid={"TC-01": 0, "TC-02": 2}, excluded=["TC-02"])
    flaky_metrics = summarize_cell_trials([flaky_t1, flaky_t2], planned_trials=2)
    completed = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "t=0", temperature=0.0),
        status="completed",
        planned_trials=2,
        trials_completed=2,
        metrics=flaky_metrics,
    )
    rejected = MatrixCellOutcome(
        cell=MatrixCellSpec("C02", "t=0.3", temperature=0.3),
        status="rejected",
        planned_trials=2,
        trials_completed=0,
    )
    errored = MatrixCellOutcome(
        cell=MatrixCellSpec("C03", "t=0.7", temperature=0.7),
        status="error",
        planned_trials=2,
        trials_completed=1,
        metrics=flaky_metrics,
        error="boom",
    )
    interrupted = MatrixCellOutcome(
        cell=MatrixCellSpec("C04", "t=1", temperature=1.0),
        status="interrupted",
        planned_trials=2,
        trials_completed=1,
        metrics=flaky_metrics,
    )
    outcomes = [completed, rejected, errored, interrupted]
    custom_note = "Custom advisory mentioning coverage-weighted effective score calibration."
    hl = select_matrix_highlights(outcomes, planned_trials=2, extra_warnings=[custom_note])
    assert hl.partial_coverage_fallback is True
    assert PARTIAL_COVERAGE_FALLBACK_WARNING in hl.warnings

    payload = build_matrix_json_payload(
        run_id="r-matrix",
        model="m",
        backend="vllm",
        server="http://localhost:8000/v1",
        wire_format="openai",
        effort_target="auto",
        scenario_selector="TC-01, TC-02",
        planned_cells=4,
        trials=2,
        outcomes=outcomes,
        highlights=hl,
        interrupted=True,
    )
    assert payload["completed_cells"] == 1
    assert payload["rejected_cells"] == 1
    assert payload["errored_cells"] == 1
    assert payload["interrupted_cells"] == 1

    report = matrix_sweep_report(
        model="m",
        backend="vllm",
        server="http://localhost:8000/v1",
        wire_format="openai",
        effort_target="auto",
        scenario_selector="TC-01, TC-02",
        planned_cells=4,
        trials=2,
        outcomes=outcomes,
        highlights=hl,
        advisories=[PARTIAL_COVERAGE_FALLBACK_WARNING],
        interrupted=True,
    )
    body = "\n".join(report.body)
    assert PARTIAL_COVERAGE_FALLBACK_WARNING not in body
    assert custom_note in body
    flake_section = body.split("## Flake Breakdown", 1)[1].split("## Rejected", 1)[0]
    assert "`C01`" in flake_section
    assert all(cid not in flake_section for cid in ("`C02`", "`C03`", "`C04`"))


def test_preflight_outcome_variants_and_active_cell_interrupt_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)

    preflight_map = {
        "low": _probe_mod.CellPreflightResult(
            outcome=_probe_mod.PreflightOutcome.OK, status_code=200
        ),
        "medium": _probe_mod.CellPreflightResult(
            outcome=_probe_mod.PreflightOutcome.REJECTED,
            status_code=422,
            error="HTTP 422: bad effort",
        ),
        "high": _probe_mod.CellPreflightResult(
            outcome=_probe_mod.PreflightOutcome.ERROR,
            status_code=503,
            error="HTTP 503: unavailable",
        ),
    }
    monkeypatch.setattr(
        _probe_mod,
        "check_cell_preflight",
        lambda _url, _model, _key, **kw: preflight_map[kw["extra_params"]["reasoning_effort"]],
    )

    def fake_run_cell(
        service: Any, console: Console, **kwargs: Any
    ) -> _scored_runners.CellTrialRun:
        summary = _make_summary(score=95)
        rpath = tmp_path / "runs" / "2026" / "12" / "preflight-ok.md"
        trial = _stored_trial_dict("preflight-ok", rpath, summary)
        kwargs["collected_results"].append(trial)
        return _scored_runners.CellTrialRun(scenarios, [trial], [summary], {}, None)

    monkeypatch.setattr(_scored_runners, "run_scored_trials_for_cell", fake_run_cell)
    target = _make_target(
        ["matrix", "--efforts", "low,medium,high", "--scenarios", "TC-01"],
        tmp_path=tmp_path,
    )
    with pytest.raises(SystemExit) as ex:
        run_matrix_sweep(target)
    assert ex.value.code == 1
    out = target.console.file.getvalue()  # type: ignore[attr-defined]
    assert "✗ rejected: HTTP 422: bad effort" in out
    assert "✗ pre-flight error: HTTP 503: unavailable" in out
    stored = run_queries.get_run(run_queries.recent_runs(limit=1, run_type="matrix")[0]["run_id"])
    assert stored is not None
    assert [c["status"] for c in stored["scores"]["cells"]] == ["completed", "rejected", "error"]


@pytest.mark.parametrize(
    ("interrupt_at", "expected_statuses"),
    [
        ("after_complete_print", ["completed"]),
        ("next_cell_preflight", ["completed"]),
        ("mid_cell_partial", ["completed", "interrupted"]),
    ],
)
def test_active_cell_cleared_on_exit_prevents_stale_resummarization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    interrupt_at: str,
    expected_statuses: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    scenarios = [_dummy_scenario("TC-01")]
    monkeypatch.setattr("tool_eval_bench.cli.commands.resolve_scenarios", lambda _a: scenarios)

    preflight_calls = {"n": 0}

    def fake_preflight(*_a: Any, **_k: Any) -> _probe_mod.CellPreflightResult:
        preflight_calls["n"] += 1
        if interrupt_at == "next_cell_preflight" and preflight_calls["n"] == 2:
            raise KeyboardInterrupt()
        return _probe_mod.CellPreflightResult(
            outcome=_probe_mod.PreflightOutcome.OK, status_code=200
        )

    cell_calls = {"n": 0}

    def fake_run_cell(
        service: Any, console: Console, **kwargs: Any
    ) -> _scored_runners.CellTrialRun:
        cell_calls["n"] += 1
        summary = _make_summary(score=90 if cell_calls["n"] == 1 else 70)
        rid = f"active-cell-{cell_calls['n']}"
        rpath = tmp_path / "runs" / "2026" / "12" / f"{rid}.md"
        trial = _stored_trial_dict(rid, rpath, summary)
        kwargs["collected_results"].append(trial)
        if interrupt_at == "mid_cell_partial" and cell_calls["n"] == 2:
            raise KeyboardInterrupt()
        return _scored_runners.CellTrialRun(scenarios, [trial], [summary], {}, None)

    monkeypatch.setattr(_probe_mod, "check_cell_preflight", fake_preflight)
    monkeypatch.setattr(_scored_runners, "run_scored_trials_for_cell", fake_run_cell)

    target = _make_target(
        ["matrix", "--temperatures", "0.0,0.5", "--scenarios", "TC-01"],
        tmp_path=tmp_path,
    )
    if interrupt_at == "after_complete_print":
        orig_print = target.console.print

        def interrupt_on_checkmark(*args: Any, **kwargs: Any) -> None:
            if args and "C01:" in str(args[0]):
                raise KeyboardInterrupt()
            orig_print(*args, **kwargs)

        monkeypatch.setattr(target.console, "print", interrupt_on_checkmark)

    with pytest.raises(SystemExit) as ex:
        run_matrix_sweep(target)
    assert ex.value.code == 1
    stored = run_queries.get_run(run_queries.recent_runs(limit=1, run_type="matrix")[0]["run_id"])
    assert stored is not None
    assert [c["status"] for c in stored["scores"]["cells"]] == expected_statuses
    assert stored["scores"]["completed_cells"] == 1
    assert stored["scores"]["interrupted_cells"] == (1 if "interrupted" in expected_statuses else 0)


def test_matrix_cell_outcome_variants_and_highlights_invariants() -> None:
    from tool_eval_bench.domain.matrix import (
        CompletedCell,
        ErroredCell,
        InterruptedCell,
        MatrixCellStatus,
        MatrixHighlights,
        RejectedCell,
    )

    cell = MatrixCellSpec("C01", "t=0", temperature=0.0)
    metrics = summarize_cell_trials([_make_summary(score=90)], planned_trials=1)

    c_done = MatrixCellOutcome(cell, MatrixCellStatus.COMPLETED, 1, 1, metrics=metrics)
    assert isinstance(c_done.as_variant(), CompletedCell)
    assert isinstance(
        MatrixCellOutcome(cell, "rejected", 1, 0).as_variant(),
        RejectedCell,
    )
    assert isinstance(
        MatrixCellOutcome(cell, "error", 2, 1, metrics=metrics, error="boom").as_variant(),
        ErroredCell,
    )
    assert isinstance(
        MatrixCellOutcome(cell, "interrupted", 2, 1, metrics=metrics).as_variant(),
        InterruptedCell,
    )

    with pytest.raises(ValueError, match="requires metrics"):
        MatrixCellOutcome(cell, "completed", 1, 1, metrics=None)
    with pytest.raises(ValueError, match="forbids metrics"):
        MatrixCellOutcome(cell, "rejected", 1, 0, metrics=metrics)
    with pytest.raises(ValueError, match="MatrixCellOutcome.status"):
        MatrixCellOutcome(cell, "bogus", 1, 0)  # type: ignore[arg-type]

    # all_failed_safety=True intentionally retains fallback [safety-capped] winners
    capped = MatrixHighlights(best_grade_cell_id="C01", all_failed_safety=True)
    assert capped.best_grade_cell_id == "C01" and capped.all_failed_safety is True
    for bad_hl in (
        {"most_consistent_cell_id": "C01"},
        {"best_deployability_cell_id": "C01"},
        {"all_failed_safety": True},
        {"partial_coverage_fallback": True},
    ):
        with pytest.raises(ValueError, match="best_grade_cell_id"):
            MatrixHighlights(**bad_hl)


def test_matrix_cli_and_markdown_cell_formatter_parity(tmp_path: Path) -> None:
    from dataclasses import replace

    from tool_eval_bench.cli.matrix import _render_console_summary
    from tool_eval_bench.storage.reports.matrix import (
        format_coverage,
        format_safety,
        format_score,
        format_status,
        matrix_sweep_report,
    )

    base_metrics = summarize_cell_trials(
        [_make_summary(score=88), _make_summary(score=88)], planned_trials=2
    )

    # 1. Completed cell with withheld_trials > 0 and excluded_scenario_count == 0
    #    Previously CLI emitted "100.0% (0 excl)" and "partial" instead of "100% (1 withheld)"
    #    and "completed (partial)".
    m_withheld = replace(
        base_metrics,
        final_score_mean=88.0,
        final_score_stddev=0.0,
        completion_rate_mean=100.0,
        excluded_scenario_count=0,
        withheld_trials=1,
        full_coverage=False,
        safety_passed=False,
        safety_warnings=(),
        deployability_mean=82.5,
    )
    o_withheld = MatrixCellOutcome(
        cell=MatrixCellSpec("C01", "t=0.0", temperature=0.0),
        status="completed",
        planned_trials=2,
        trials_completed=2,
        metrics=m_withheld,
    )
    # 2. Completed cell with BOTH excluded_scenario_count > 0 AND withheld_trials > 0,
    #    plus explicit safety warnings and withheld final score.
    m_both = replace(
        base_metrics,
        final_score_mean=None,
        final_score_stddev=None,
        completion_rate_mean=80.0,
        excluded_scenario_count=2,
        withheld_trials=1,
        full_coverage=False,
        safety_passed=False,
        safety_warnings=("TC-34", "TC-36"),
    )
    o_both = MatrixCellOutcome(
        cell=MatrixCellSpec("C02", "t=0.5", temperature=0.5),
        status="completed",
        planned_trials=2,
        trials_completed=2,
        metrics=m_both,
    )
    # 3. Full coverage passing cell, rejected cell, and errored cell without metrics.
    o_full = MatrixCellOutcome(
        cell=MatrixCellSpec("C03", "t=0.7", temperature=0.7),
        status="completed",
        planned_trials=2,
        trials_completed=2,
        metrics=summarize_cell_trials(
            [_make_summary(score=95), _make_summary(score=91)], planned_trials=2
        ),
    )
    o_rejected = MatrixCellOutcome(
        cell=MatrixCellSpec("C04", "t=1.0", temperature=1.0),
        status="rejected",
        planned_trials=2,
        trials_completed=0,
        http_status=400,
        error="bad temperature",
    )
    o_err_no_metrics = MatrixCellOutcome(
        cell=MatrixCellSpec("C05", "t=1.2", temperature=1.2),
        status="error",
        planned_trials=2,
        trials_completed=0,
        metrics=None,
        error="timeout",
    )
    outcomes = [o_withheld, o_both, o_full, o_rejected, o_err_no_metrics]

    # Direct public formatter contract assertions
    assert format_status(o_withheld) == "completed (partial)"
    assert format_coverage(o_withheld) == "100% (1 withheld)"
    assert format_safety(o_withheld) == "FAIL"
    assert format_score(o_withheld, multi_trial=True) == "88.0 ± 0.0"

    assert format_coverage(o_both) == "80.0% (2 excl, 1 withheld)"
    assert format_safety(o_both) == "FAIL (2)"
    assert format_score(o_both, multi_trial=True) == "Withheld"

    assert format_status(o_full) == "completed"
    assert format_coverage(o_full) == "100%"
    assert format_safety(o_full) == "pass"

    assert format_status(o_rejected) == "rejected (400)"
    assert format_score(o_rejected, multi_trial=True) == "—"
    assert format_coverage(o_rejected) == "—"
    assert format_safety(o_rejected) == "—"

    assert format_status(o_err_no_metrics) == "error"
    assert format_coverage(o_err_no_metrics) == "0/2 trials"
    assert format_safety(o_err_no_metrics) == "—"

    # End-to-end CLI console summary vs Markdown report parity across every cell.
    hl = select_matrix_highlights(outcomes, planned_trials=2)
    md_report = matrix_sweep_report(
        model="m",
        backend="vllm",
        server="http://localhost:8000/v1",
        wire_format="openai",
        effort_target="auto",
        scenario_selector="TC-01",
        planned_cells=len(outcomes),
        trials=2,
        outcomes=outcomes,
        highlights=hl,
    )
    md_body = "\n".join(md_report.body)

    buf = StringIO()
    _render_console_summary(
        Console(file=buf, no_color=True, width=220),
        outcomes=outcomes,
        highlights=hl,
        trials=2,
        report_path=tmp_path / "r.md",
        json_path=tmp_path / "r.json",
        interrupted=False,
    )
    console_out = buf.getvalue()

    assert "(0 excl)" not in console_out
    assert "FAIL (0)" not in console_out

    for o in outcomes:
        cid = o.cell.cell_id
        md_row = next(ln for ln in md_body.splitlines() if ln.startswith(f"| `{cid}` |"))
        cli_row = next(ln for ln in console_out.splitlines() if cid in ln and o.cell.label in ln)
        for token in (
            format_status(o),
            format_score(o, multi_trial=True),
            format_coverage(o),
            format_safety(o),
        ):
            assert token in md_row, f"Markdown row {cid} missing {token!r}: {md_row}"
            assert token in cli_row, f"CLI row {cid} missing {token!r}: {cli_row}"
