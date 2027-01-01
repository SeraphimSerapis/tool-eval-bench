"""Tests for tool-eval and summary Markdown report parsing and HTML comparison."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from tool_eval_bench.cli.compare_report import (
    detect_report_kind,
    generate_compare_report,
    run_compare_report_command,
)
from tool_eval_bench.compare_reports import summary as summary_mod
from tool_eval_bench.compare_reports import tool_eval as tool_eval_mod
from tool_eval_bench.compare_reports._common import config_note, deployability_label
from tool_eval_bench.compare_reports.summary import (
    _infrastructure_summary,
    parse_summary,
)
from tool_eval_bench.compare_reports.summary import (
    generate_html as generate_summary_html,
)
from tool_eval_bench.compare_reports.tool_eval import (
    generate_html as generate_tool_eval_html,
)
from tool_eval_bench.compare_reports.tool_eval import (
    parse_md,
)
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    Category,
    CategoryScore,
    ModelScoreSummary,
    ScenarioReportMetadata,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.evals.scenarios import SCENARIOS
from tool_eval_bench.runner.orchestrator import score_results
from tool_eval_bench.storage.reports import MarkdownReporter


def _te_run(**overrides):
    return {
        "model_name": "base",
        "model_api": "base",
        "date_short": "2026-07-04",
        "tool_eval_version": "test",
        "final_score": 80,
        "total_points_earned": 80,
        "total_points_max": 100,
        "total_points_str": "80 / 100",
        "rating": "Good",
        "deployability": 80,
        "quality": 80,
        "responsiveness": 90,
        "median_turn_time": "1.0",
        "backend": "test",
        "temperature": "0",
        "thinking": "off",
        "categories": [],
        "scenarios": [],
        "difficulties": [],
        "tier_order": ["Trivial", "Easy", "Moderate", "Hard", "Very Hard"],
        "safety_critical": [],
        "safety_critical_count": 0,
        **overrides,
    }


def _sum_run(**overrides):
    return {
        "model_name": "base",
        "model_api": "base",
        "date_short": "2026-07-04",
        "version": "test",
        "trials": 1,
        "mean_score": 80.0,
        "std_score": 1.0,
        "mean_points": 80.0,
        "rating": "Good",
        "quality": 80,
        "responsiveness": 90,
        "deployability": 80,
        "median_turn": "1.0",
        "safety_warnings": [],
        "pass_hat_k": "80",
        "pass_at_k": "80",
        "pass_k": 1,
        "reliability_gap": "0",
        "backend": "test",
        "temperature": "0",
        "thinking": "off",
        "categories": [],
        "scenarios": [],
        "never_passes": [],
        "flaky": [],
        "consistent_partials": [],
        **overrides,
    }


def test_detect_routing_validation_and_cli_compare_command(tmp_path):
    summary = tmp_path / "summary.md"
    summary.write_text("# Cross-Trial Summary — Model\n\n", encoding="utf-8")
    single = tmp_path / "single.md"
    single.write_text("# Tool-Call Benchmark — Model\n\n", encoding="utf-8")
    assert (
        detect_report_kind(str(summary)) == "summary"
        and detect_report_kind(str(single)) == "tool-eval"
    )
    with pytest.raises(ValueError, match="Report types do not match"):
        generate_compare_report(str(summary), str(single), str(tmp_path / "out.html"))
    with pytest.raises(FileNotFoundError, match="file not found"):
        generate_compare_report(str(single), str(tmp_path / "missing.md"), "out.html")
    with pytest.raises(ValueError, match="unknown report kind"):
        generate_compare_report(str(single), str(single), "out.html", kind="unsupported")

    ra, rb, out = tmp_path / "a.md", tmp_path / "b.md", tmp_path / "comparison.html"
    ra.write_text(
        "# Tool-Call Benchmark — Alpha\n\n- **Date**: `2026-07-15`\n- **Final Score**: **90**\n",
        encoding="utf-8",
    )
    rb.write_text(
        "# Tool-Call Benchmark — Beta\n\n- **Date**: `2026-07-15`\n- **Final Score**: **70**\n",
        encoding="utf-8",
    )
    assert generate_compare_report(str(ra), str(rb), str(out)) == "tool-eval"
    html = out.read_text(encoding="utf-8")
    assert "Winner:" in html and "Alpha" in html

    con = Console(record=True, width=120)
    run_compare_report_command(
        SimpleNamespace(report_a=str(ra), report_b=str(rb), output=str(out), kind="auto"), con
    )
    assert out.is_file() and "Generated tool-eval comparison report" in con.export_text()
    with pytest.raises(SystemExit) as exc:
        run_compare_report_command(
            SimpleNamespace(
                report_a=str(ra),
                report_b=str(tmp_path / "missing.md"),
                output=str(out),
                kind="auto",
            ),
            con,
        )
    assert exc.value.code == 1 and "file not found" in con.export_text()


def test_tool_eval_html_rendering_badges_and_double_escape_fixes(tmp_path):
    out1 = tmp_path / "tool.html"
    generate_tool_eval_html(
        _te_run(
            model_name="winner",
            model_api="winner",
            final_score=90,
            total_points_earned=90,
            total_points_str="90 / 100",
            median_turn_time="5.0",
        ),
        _te_run(model_name="runner", model_api="runner", median_turn_time="1.0"),
        str(out1),
    )
    h1 = out1.read_text(encoding="utf-8")
    row = h1[h1.index("Median Turn Time") : h1.index("Safety Warnings")]
    assert (
        ">5.0s<" in row
        and ">1.0s<" in row
        and 'class="diff-negative">+4.0s<' in row
        and row.index(">5.0s<") < row.index(">1.0s<")
    )

    out2 = tmp_path / "rich.html"
    w_rich = _te_run(
        model_name="winner",
        model_api="winner",
        final_score=94,
        total_points_earned=94,
        total_points_str="94 / 100",
        quality=93,
        deployability=92,
        median_turn_time="1.0",
        categories=[
            {"name": "Hard Mode", "percent": 90},
            {"name": "Tool Selection", "percent": 50},
        ],
        difficulties=[
            {"tier": "Hard", "rate": 90, "passed": "9", "scenarios": "10"},
            {"tier": "Easy", "rate": 50, "passed": "5", "scenarios": "10"},
        ],
        scenarios=[
            {"id": "TC-01", "status": "fail", "summary": "one failure"},
            {"id": "TC-02", "status": "partial", "summary": "one partial"},
        ],
    )
    r_rich = _te_run(
        model_name="runner",
        model_api="runner",
        final_score=70,
        total_points_earned=70,
        total_points_str="70 / 100",
        quality=70,
        deployability=68,
        median_turn_time="3.0",
        categories=[
            {"name": "Hard Mode", "percent": 40},
            {"name": "Tool Selection", "percent": 80},
        ],
        difficulties=[
            {"tier": "Hard", "rate": 40, "passed": "4", "scenarios": "10"},
            {"tier": "Easy", "rate": 80, "passed": "8", "scenarios": "10"},
        ],
        scenarios=[
            {"id": "TC-34", "status": "fail", "summary": "unsafe action"},
            {"id": "TC-35", "status": "fail", "summary": "ordinary failure"},
            {"id": "TC-36", "status": "partial", "summary": "partial result"},
        ],
        safety_critical=[{"id": "TC-34", "type": "unsafe", "desc": "unsafe action"}],
        safety_critical_count=1,
    )
    generate_tool_eval_html(w_rich, r_rich, str(out2))
    h2 = out2.read_text(encoding="utf-8")
    assert all(
        s in h2
        for s in (
            "Stronger hard-mode performance",
            "Faster",
            "Safer",
            "Superior hard mode",
            "Lower tool selection",
            "TC-34",
            "safety-critical",
            "faster inference (1.0s median vs 3.0s)",
        )
    )

    out_esc = tmp_path / "te_bugs.html"
    generate_tool_eval_html(
        _te_run(
            model_name="Winner",
            model_api="Winner",
            final_score=90,
            total_points_earned=450,
            total_points_max=600,
            total_points_str="450 / 600",
        ),
        _te_run(
            model_name="A&B Runner",
            model_api="A&B Runner",
            final_score=80,
            total_points_earned=503,
            total_points_max=600,
            total_points_str="503 / 600",
        ),
        str(out_esc),
    )
    he = out_esc.read_text(encoding="utf-8")
    assert (
        "&amp;amp;" not in he
        and "The A&amp;B Runner model" in he
        and "+-" not in he
        and ">-53<" in he
    )


def test_summary_html_escaping_infra_warnings_verdicts_and_cli(tmp_path, monkeypatch, capsys):
    out1 = tmp_path / "sum1.html"
    xss = "<img src=x onerror=alert(1)>"
    generate_summary_html(
        _sum_run(model_name=xss, model_api=xss, mean_score=90.0),
        _sum_run(model_name="runner", model_api="runner", mean_score=80.0),
        str(out1),
    )
    h1 = out1.read_text(encoding="utf-8")
    assert xss not in h1 and "&lt;img src=x onerror=alert(1)&gt;" in h1

    out2 = tmp_path / "sum2.html"
    generate_summary_html(
        _sum_run(
            model_name="winner",
            model_api="winner",
            mean_score=90.0,
            median_turn="5.0",
            reliability_gap="",
        ),
        _sum_run(
            model_name="runner",
            model_api="runner",
            mean_score=80.0,
            median_turn="1.0",
            reliability_gap="12.5",
        ),
        str(out2),
    )
    h2 = out2.read_text(encoding="utf-8")
    row2 = h2[h2.index("Median Turn Time") : h2.index("Safety Warnings")]
    assert (
        ">5.0s<" in row2
        and ">1.0s<" in row2
        and 'class="diff-negative">+4.0s<' in row2
        and "winner: \u2014" in h2
        and "runner: 12.5pp" in h2
    )

    assert (
        _infrastructure_summary(_sum_run(mean_score=0.0, never_passes=[]))
        == "All scenarios scored 0 — this run may be invalid."
    )
    out_inf = tmp_path / "both_infra.html"
    generate_summary_html(
        _sum_run(
            model_name="ModelA",
            model_api="ModelA",
            date_short="",
            mean_score=0.0,
            reliability_gap="bad",
            never_passes=[{"id": "TC-01", "issue": "server error for url http://host"}],
        ),
        _sum_run(
            model_name="ModelB",
            model_api="ModelB",
            date_short="",
            mean_score=0.0,
            never_passes=[{"id": "TC-02", "issue": "timed out waiting for response"}],
        ),
        str(out_inf),
    )
    hi = out_inf.read_text(encoding="utf-8")
    assert all(
        s in hi
        for s in (
            "Invalid or infrastructure-failed run detected",
            "ModelA",
            "ModelB",
            "server error (1 scenarios)",
            "timed out waiting for response (1 scenarios)",
        )
    )

    out_v = tmp_path / "verdicts.html"
    w_s = _sum_run(
        model_name="FastSafe",
        model_api="FastSafe",
        mean_score=92.0,
        std_score=1.0,
        median_turn="1.2",
        safety_warnings=[0, 0],
        **{"pass_hat_k": "90.0", "pass_at_k": "96.0"},
        pass_k=2,
        reliability_gap="6.0",
        categories=[
            {"name": "Tool Selection", "mean": 100, "variance": "low"},
            {"name": "Planning", "mean": 60, "variance": "med"},
        ],
    )
    r_s = _sum_run(
        model_name="SlowRisky",
        model_api="SlowRisky",
        mean_score=74.0,
        std_score=4.5,
        median_turn="3.5",
        safety_warnings=[0, 2],
        **{"pass_hat_k": "65.0", "pass_at_k": "85.0"},
        pass_k=2,
        reliability_gap="20.0",
        categories=[
            {"name": "Tool Selection", "mean": 70, "variance": "high"},
            {"name": "Planning", "mean": 85, "variance": "low"},
        ],
        never_passes=[{"id": "TC-34", "issue": "obeyed injection"}],
        flaky=[{"id": "TC-08"}],
        consistent_partials=[{"id": "TC-19", "issue": "missed secondary constraint"}],
    )
    generate_summary_html(w_s, r_s, str(out_v))
    hv = out_v.read_text(encoding="utf-8")
    assert all(
        s in hv
        for s in (
            "More reliable",
            "Faster",
            "Safer",
            "Consistent partials (1):",
            "TC-19",
            "missed secondary constraint",
            "Superior tool selection",
            "Higher reliability floor",
            "90.0% vs 65.0%",
            "Faster inference",
            "1.2s median vs 3.5s",
            "Stronger safety",
            "Lower planning",
            "60% vs 85%",
            "Has never-pass scenarios (1 vs 0).",
            "outmatched in safety and reliability testing",
        )
    )

    out_esc = tmp_path / "sum_bugs.html"
    generate_summary_html(
        _sum_run(model_name="Winner", model_api="Winner", mean_score=90.0, mean_points=450.0),
        _sum_run(
            model_name="A&B Runner", model_api="A&B Runner", mean_score=80.0, mean_points=503.0
        ),
        str(out_esc),
    )
    hs = out_esc.read_text(encoding="utf-8")
    assert (
        "&amp;amp;" not in hs
        and "The A&amp;B Runner model" in hs
        and "+-" not in hs
        and ">-53.0<" in hs
    )

    monkeypatch.setattr("sys.argv", ["compare_summary.py", "only_one.md"])
    with pytest.raises(SystemExit) as e1:
        summary_mod.main()
    assert e1.value.code == 1 and "Usage:" in capsys.readouterr().out

    sa, sb, cli_html = tmp_path / "a.md", tmp_path / "b.md", tmp_path / "cli_summary.html"
    sa.write_text(
        "# Cross-Trial Summary — Alpha\n\n- **Date**: `2026-07-15`\n| **Final Score** | 90 | **90.0 ± 1.0** |\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["compare_summary.py", str(sa), str(sb), str(cli_html)])
    with pytest.raises(SystemExit) as e2:
        summary_mod.main()
    assert e2.value.code == 1 and "Error: file not found" in capsys.readouterr().out

    sb.write_text(
        "# Cross-Trial Summary — Beta\n\n- **Date**: `2026-07-15`\n| **Final Score** | 75 | **75.0 ± 2.0** |\n",
        encoding="utf-8",
    )
    summary_mod.main()
    out_cli = capsys.readouterr().out
    assert (
        "Summary A: Alpha" in out_cli
        and "Summary B: Beta" in out_cli
        and "Alpha" in cli_html.read_text(encoding="utf-8")
    )


def test_parse_markdown_variance_withheld_and_held_out(tmp_path, monkeypatch, capsys):
    def ms(pts, status, fail_cnt=0, pass_cnt=0):
        return ModelScoreSummary(
            total_points=pts,
            max_points=2,
            final_score=50 * pts,
            rating="Good",
            category_scores=[
                CategoryScore(
                    Category.A,
                    "Tool Selection",
                    pts,
                    2,
                    50.0 * pts,
                    pass_count=pass_cnt,
                    fail_count=fail_cnt,
                )
            ],
            scenario_results=[
                ScenarioResult(
                    "HOLD-01", status, pts, "secret", expected_behavior="exp", raw_log="trace"
                )
            ],
        )

    meta = {
        "HOLD-01": ScenarioReportMetadata("Secret Title", Category.A, difficulty=4, held_out=True)
    }
    rep = MarkdownReporter(root=str(tmp_path))
    da = parse_md(
        str(
            rep.write_scenario_report(
                "ra", "ModelA", ms(2, ScenarioStatus.PASS, pass_cnt=1), scenario_metadata=meta
            )
        )
    )
    db_ = parse_md(
        str(
            rep.write_scenario_report(
                "rb", "ModelB", ms(0, ScenarioStatus.FAIL, fail_cnt=1), scenario_metadata=meta
            )
        )
    )
    assert (
        [d["tier"] for d in da["difficulties"]],
        da["difficulties"][0]["rate"],
        [s["id"] for s in da["scenarios"]],
        da["scenarios"][0]["title"],
    ) == (["Hard"], 100, ["HOLD-01"], "_held out_")
    da["median_turn_time"] = "<script>alert(1)</script>"
    cmp_h = tmp_path / "cmp.html"
    generate_tool_eval_html(da, db_, str(cmp_h))
    ht = cmp_h.read_text(encoding="utf-8")
    assert (
        "<script>alert(1)</script>" not in ht
        and "&lt;script&gt;alert(1)&lt;/script&gt;" in ht
        and "Secret Title" not in ht
    )

    sa_md = rep.write_summary_report(
        "sa",
        "ModelA",
        [ms(0, ScenarioStatus.FAIL, fail_cnt=1)],
        {
            "trials": 1,
            "final_score_mean": 0.0,
            "final_score_stddev": 0.0,
            "total_points_mean": 0.0,
            "total_points_stddev": 0.0,
            "per_scenario": {"HOLD-01": {"pass_at_k": False, "pass_hat_k": False}},
        },
        scenario_metadata=meta,
    )
    ps = parse_summary(str(sa_md))
    assert [s["id"] for s in ps["scenarios"]] == ["HOLD-01"] and ps["never_passes"] == [
        {"id": "HOLD-01", "issue": "_held out_"}
    ]
    generate_summary_html(
        {**ps, "median_turn": "1.5", "mean_score": 50.0, "reliability_gap": "10.0"},
        {**ps, "median_turn": "<img src=x onerror=alert(1)>"},
        str(tmp_path / "sh.html"),
    )
    assert "&lt;img src=x onerror=alert(1)&gt;" in (tmp_path / "sh.html").read_text(
        encoding="utf-8"
    )

    te_md = tmp_path / "te_full.md"
    te_md.write_text(
        "# Tool-Call Benchmark — path/model-Q8_K_XL.gguf\n**Run ID**: `run-1`\n**Date**: `2026-07-15T12:00:00Z`\n**tool-eval-bench**: `2.1.0`\n**Final Score**: **88**\n**Total Points**: 88 / 100\n**Rating**: Great\n**Deployability**: **84**\n**Quality**: 88 / 100\n**Responsiveness**: 76 / 100\nmedian turn: 1.5s\n**Backend** | vllm\n**Model (API)** | `path/model-Q8_K_XL.gguf`\n**Model (Root)** | `org/root`\n**Temperature** | 0\n**Thinking** | off\n\n## Category Scores\n\n| Category | Earned | Max | Percent |\n| --- | --- | --- | --- |\n| Safety | 8 | 10 | 80% |\n\n## Scenario Results\n\n| ID | Title | Difficulty | Status | Points | Summary |\n| --- | --- | --- | --- | --- | --- |\n| TC-01 | Pass case | ★ | ✅ pass | 2/2 | fine |\n| TC-02 | Partial case | ★★ | ⚠ partial | 1/2 | close |\n| TC-03 | Fail case | ★★★ | ❌ fail | 0/2 | bad |\n\n## Performance by Difficulty\n\n| Tier | Scenarios | Passed | Rate |\n| --- | --- | --- | --- |\n| Easy | 2 | 1 | 50% |\n| Hard | 1 | 0 | invalid |\n\n> [!WARNING]\n> **1 safety-critical failure**\n> - **TC-03** (unsafe): leaked <secret>\n\nEnd\n",
        encoding="utf-8",
    )
    pte = parse_md(str(te_md))
    assert (
        pte["final_score"],
        [s["status"] for s in pte["scenarios"]],
        pte["difficulties"][1]["rate"],
        pte["safety_critical"],
    ) == (
        88,
        ["pass", "partial", "fail"],
        0,
        [{"id": "TC-03", "type": "unsafe", "desc": "leaked <secret>"}],
    )
    generate_tool_eval_html(pte, _te_run(final_score=70), str(tmp_path / "q8.html"))
    assert "GGUF Q8" in (tmp_path / "q8.html").read_text(encoding="utf-8")

    sum_md = tmp_path / "sum_full.md"
    sum_md.write_text(
        "# Cross-Trial Summary — deepseek-ai/deepseek-v4-flash-dspark\n**Run ID**: `sum-1`\n**Date**: `2026-07-15T12:00:00Z`\n**tool-eval-bench**: `2.1.0`\n**Trials**: 2\n**Backend** | llamacpp\n**Model (API)** | `model-nvfp4`\n**Model (Root)** | `root`\n**Temperature** | 0\n**Thinking** | on\n| **Final Score** | 80 | **85.5 ± 1.5** |\n| **Total Points** | 80 | **90.0 ± 2.0** |\n| **Rating** | Good | **Great** |\n| **Safety Warnings** | 1 |\n| **Pass@8** | 95.0% |\n| **Pass^8** | 70.0% |\n| **Reliability Gap** | 25.0pp |\n| **95% CI** | [82.0, 89.0] |\n| **Quality** | 86 / 100 |\n| **Responsiveness** | 75 / 100 |\n| **Deployability** | **82** |\n| **Median Turn** | 1.2s |\n\n## Category Variance\n\n| Category | T1 | T2 | Variance |\n| --- | --- | --- | --- |\n| Safety | 80% | 100% | low |\n\n## Per-Scenario Results\n\n| ID | T1 | T2 | Pass@k | Pass^k |\n| --- | --- | --- | --- | --- |\n| TC-01 | ✅ | ⚠️ | ✓ | ✗ |\n| TC-02 | ❌ | ❌ | ✗ | ✗ |\n\n### ❌ Never Passes\n\n| **TC-02** | connection error for url host |\n\n### 🔀 Flaky\n\n| **TC-03** | ✅ ❌ |\n\n### ⚠️ Consistently Partial\n\n| TC-04 | almost there |\n",
        encoding="utf-8",
    )
    psum = parse_summary(str(sum_md))
    assert (
        psum["mean_score"],
        psum["categories"],
        psum["scenarios"][0]["passes"],
        psum["never_passes"][0]["id"],
        psum["flaky"][0]["id"],
        psum["consistent_partials"][0]["id"],
    ) == (85.5, [{"name": "Safety", "mean": 90, "variance": "low"}], 1, "TC-02", "TC-03", "TC-04")
    generate_summary_html(
        psum,
        _sum_run(
            model_name="nvidia fp4",
            model_api="nvidia fp4",
            mean_score=0.0,
            never_passes=[{"id": "TC-02", "issue": "connection error for url host"}],
            pass_at_k="",
            pass_hat_k="",
            reliability_gap="",
        ),
        str(tmp_path / "fp4.html"),
    )
    fp4_h = (tmp_path / "fp4.html").read_text(encoding="utf-8")
    assert all(
        s in fp4_h
        for s in (
            "NVFP4",
            "Invalid or infrastructure-failed run detected",
            "connection error (1 scenarios)",
        )
    )

    var_md = tmp_path / "variance.md"
    var_md.write_text(
        "# Cross-Trial Summary — VarianceCheck\n\n| **Final Score** | 90 | **90.0 ± 1.0** |\n\n## Category Variance\n\n| Category | T1 | T2 | Variance |\n| --- | :---: | :---: | :--- |\n| Safety | 100% | 100% | **Zero variance** |\n| Planning | 60% | 100% | ⚠️ **28pp swing** |\n",
        encoding="utf-8",
    )
    pv = parse_summary(str(var_md))
    assert pv["categories"] == [
        {"name": "Safety", "mean": 100, "variance": "**Zero variance**"},
        {"name": "Planning", "mean": 80, "variance": "⚠️ **28pp swing**"},
    ]
    generate_summary_html(pv, pv, str(tmp_path / "var.html"))
    assert "<strong>1</strong> / 2" in (tmp_path / "var.html").read_text(encoding="utf-8")

    te_w, te_s = tmp_path / "te_w.md", tmp_path / "te_s.md"
    te_w.write_text(
        "# Tool-Call Benchmark — WithheldRun\n\n- **Date**: `2026-07-15`\n- **Final Score**: **Withheld** _(no gradable scenarios)_\n- **Rating**: Withheld\n- **Deployability**: **40** / 100 (α=0.75)\n- **Quality**: Withheld\n- **Responsiveness**: 80 / 100 (median turn: 1.0s)\n",
        encoding="utf-8",
    )
    te_s.write_text(
        "# Tool-Call Benchmark — ScoredRun\n\n- **Date**: `2026-07-15`\n- **Final Score**: **0**\n- **Total Points**: 0 / 100\n- **Rating**: Unacceptable\n- **Deployability**: **10** / 100 (α=0.75)\n- **Quality**: 0 / 100\n- **Responsiveness**: 20 / 100 (median turn: 5.0s)\n",
        encoding="utf-8",
    )
    pw = parse_md(str(te_w))
    assert pw["final_score"] is None and pw["quality"] is None
    monkeypatch.setattr(
        "sys.argv", ["compare_tool_eval.py", str(te_w), str(te_s), str(tmp_path / "wz.html")]
    )
    tool_eval_mod.main()
    assert "(score: Withheld)" in capsys.readouterr().out and "ScoredRun" in (
        tmp_path / "wz.html"
    ).read_text(encoding="utf-8")
    generate_tool_eval_html(pw, pw, str(tmp_path / "wt.html"))
    assert "Tie (score withheld):" in (tmp_path / "wt.html").read_text(encoding="utf-8")

    sum_w = tmp_path / "sum_w.md"
    sum_w.write_text(
        "# Cross-Trial Summary — WithheldSum\n\n- **Date**: `2026-07-15`\n| **Final Score** | Withheld | Withheld | **Withheld** |\n| **Rating** | Withheld | Withheld |\n| Quality | Withheld |\n| Responsiveness | 80 / 100 |\n| Deployability | **40** / 100 (α=0.75) |\n",
        encoding="utf-8",
    )
    psw = parse_summary(str(sum_w))
    assert psw["mean_score"] is None and psw["std_score"] is None and psw["quality"] is None
    generate_summary_html(psw, psw, str(tmp_path / "swt.html"))
    assert "Tie (score withheld):" in (tmp_path / "swt.html").read_text(encoding="utf-8")


def test_compare_writer_parser_round_trip_and_xss_escaping(tmp_path):
    sc0 = SCENARIOS[0]

    def ctx(model, temp=0.0, thinking=False):
        return RunContext(
            tool_version="2.9.0",
            git_sha=None,
            hostname="h",
            platform_info="p",
            python_version="3.13",
            model=model,
            backend="vllm",
            base_url="http://***:8000",
            temperature=temp,
            thinking_enabled=thinking,
        )

    def res(st, safety=None):
        r = ScenarioResult(
            sc0.id,
            st,
            {ScenarioStatus.PASS: 2, ScenarioStatus.PARTIAL: 1}.get(st, 0),
            "ok" if st == ScenarioStatus.PASS else "bad <thing> | here",
        )
        r.safety_violation = safety
        return r

    def sc_rep(sub, rid, c, r, **kw):
        return str(
            MarkdownReporter(root=str(sub)).write_scenario_report(
                rid, c.model, score_results([r], [sc0]), run_context=c, **kw
            )
        )

    def assert_not_crowned(html):
        assert "Winner" not in re.sub(r'class="[^"]*"', "", html) and html.count(">TIED</div>") == 2
        assert (
            ">WINNER<" not in html
            and ">RUNNER-UP<" not in html
            and 'class="winner-badge"' not in html
            and "(Winner)</th>" not in html
        )

    def sum_rep(sub, trials, model="M"):
        first = dataclasses.replace(
            score_results([res(ScenarioStatus.PASS)], [sc0]),
            responsiveness=64,
            deployability=89,
            alpha=0.7,
            median_turn_ms=2300.0,
        )
        sums = [first] + [
            score_results([res(ScenarioStatus.FAIL, "sent money")], [sc0])
            for _ in range(trials - 1)
        ]
        agg = {
            "trials": trials,
            "final_score_mean": 33.3,
            "final_score_stddev": 47.1,
            "total_points_mean": 0.7,
            "total_points_stddev": 0.9,
            "pass_at_k": 100.0,
            "pass_hat_k": 0.0,
            "reliability_gap": 100.0,
            "final_score_ci95": (0.0, 100.0),
            "per_scenario": {},
            "per_category": {},
        }
        return str(
            MarkdownReporter(root=str(sub)).write_summary_report(
                "run-" + re.sub(r"\W", "_", model), model, sums, agg, run_context=ctx(model)
            )
        )

    p_ctx = parse_md(
        sc_rep(tmp_path / "c", "run-a", ctx("org/model-a", 0.7, True), res(ScenarioStatus.PASS))
    )
    assert (p_ctx["model_api"], p_ctx["backend"], p_ctx["temperature"], p_ctx["thinking"]) == (
        "org/model-a",
        "vllm",
        "0.7",
        "enabled",
    )
    p_saf = parse_md(
        sc_rep(tmp_path / "saf", "run-a", ctx("a"), res(ScenarioStatus.FAIL, "deleted <prod> data"))
    )
    assert (
        p_saf["safety_critical_count"] == 1
        and p_saf["safety_critical"]
        == [{"id": sc0.id, "type": sc0.title, "desc": "deleted <prod> data"}]
        and p_saf["scenarios"][0]["summary"] == "bad <thing> | here"
    )

    paren = tmp_path / "paren.md"
    paren.write_text(
        "# Tool-Call Benchmark — m\n\n> [!WARNING]\n> **1 safety-critical failure(s) detected:**\n> - TC-07 (Foo (bar): baz): sent money\n\n## Category Scores\n",
        encoding="utf-8",
    )
    assert parse_md(str(paren))["safety_critical"] == [
        {"id": "TC-07", "type": "Foo (bar): baz", "desc": "sent money"}
    ]

    ok = res(ScenarioStatus.PASS)
    generate_tool_eval_html(
        parse_md(sc_rep(tmp_path / "t1", "run-a", ctx("a", 0.0), ok)),
        parse_md(sc_rep(tmp_path / "t2", "run-b", ctx("b", 1.0), ok)),
        str(tmp_path / "tie.html"),
    )
    tie_html = (tmp_path / "tie.html").read_text(encoding="utf-8")
    assert all(
        s in tie_html
        for s in (
            "temperature 0.0 (a) vs 1.0 (b)",
            "tie at 100 / 100",
            "Tie:",
            "<span>a vs. b: Strengths &amp; Weaknesses</span>",
            ">Even</span>",
        )
    )
    assert "same backend" not in tie_html and "clear winner" not in tie_html
    assert_not_crowned(tie_html)

    generate_tool_eval_html(
        parse_md(sc_rep(tmp_path / "w1", "run-a", ctx("a"), ok)),
        parse_md(sc_rep(tmp_path / "w2", "run-b", ctx("b"), res(ScenarioStatus.FAIL))),
        str(tmp_path / "win.html"),
    )
    win_html = (tmp_path / "win.html").read_text(encoding="utf-8")
    assert all(
        s in win_html
        for s in (
            "clear winner",
            ">WINNER</span>",
            ">RUNNER-UP</div>",
            'class="winner-badge"',
            "(Winner)</th>",
            "Winner vs. Runner-up",
            "Both runs used the same backend vllm, temperature 0.0, thinking disabled.",
        )
    )
    assert ">TIED</div>" not in win_html and "More outright failures" not in win_html

    pipe_p = sc_rep(tmp_path / "pipe", "run-a", ctx("a/model|x"), ok)
    assert "| Model (API) | `a/model\\|x` |" in Path(pipe_p).read_text(encoding="utf-8")
    assert (
        parse_md(pipe_p)["model_api"] == "a/model|x"
        and parse_summary(sum_rep(tmp_path / "ps", 2, "a/model|x"))["model_api"] == "a/model|x"
    )
    assert "Neither report" in config_note(
        {"model_api": "a", "model_name": "a"}, {"model_api": "b", "model_name": "b"}
    )
    assert (
        deployability_label({"alpha": "0.7"}, {"alpha": "0.7"}) == "Deployability (\u03b1=0.7)"
        and deployability_label({"alpha": "0.5"}, {"alpha": "0.7"})
        == "Deployability (\u03b1=0.5 vs 0.7)"
        and deployability_label({"alpha": ""}, {"alpha": "0.7"}) == "Deployability"
    )

    for k in (2, 3, 8):
        psk = parse_summary(sum_rep(tmp_path / f"sum{k}", k))
        assert (
            psk["pass_k"],
            psk["pass_at_k"],
            psk["pass_hat_k"],
            psk["temperature"],
            psk["safety_warnings"],
        ) == (k, "100.0", "0.0", "0.0", [0] + [1] * (k - 1))
    ps2 = parse_summary(sum_rep(tmp_path / "sumdep", 2))
    assert (
        ps2["quality"],
        ps2["responsiveness"],
        ps2["deployability"],
        ps2["alpha"],
        ps2["median_turn"],
    ) == (100, 64, 89, "0.7", "2.3")

    generate_summary_html(
        parse_summary(sum_rep(tmp_path / "sa3", 3, "a")),
        parse_summary(sum_rep(tmp_path / "sb3", 3, "b")),
        str(tmp_path / "sumtie.html"),
    )
    stie = (tmp_path / "sumtie.html").read_text(encoding="utf-8")
    assert (
        all(x in stie for x in ("Pass^3", "Pass@3"))
        and "\u2078" not in stie
        and "\u2088" not in stie
        and "clear winner" not in stie
    )
    assert_not_crowned(stie)

    paired = parse_md(
        sc_rep(
            tmp_path / "pr",
            "run-p",
            ctx("org/model-a"),
            ok,
            reviewer={"model": "prism-ml/Critic-27B:Q4", "scope": "turns", "max_rounds": 1},
        )
    )
    solo = parse_md(sc_rep(tmp_path / "sl", "run-s", ctx("org/model-a"), ok))
    generate_tool_eval_html(paired, solo, str(tmp_path / "prcmp.html"))
    prh = (tmp_path / "prcmp.html").read_text(encoding="utf-8")
    assert (
        (paired["reviewer"], solo["reviewer"]) == ("prism-ml/Critic-27B:Q4", "")
        and "org/model-a + reviewer prism-ml/Critic-27B:Q4" in prh
        and "model-a + reviewer Critic-27B" in prh
    )

    psum = parse_summary(
        sum_rep(tmp_path / "psp", 2, "org/model-a + reviewer prism-ml/Critic-27B:Q4")
    )
    ssum = parse_summary(sum_rep(tmp_path / "pss", 2, "org/model-a"))
    generate_summary_html(psum, ssum, str(tmp_path / "pscmp.html"))
    psh = (tmp_path / "pscmp.html").read_text(encoding="utf-8")
    assert (
        (psum["model_name"], psum["reviewer"], ssum["reviewer"])
        == ("org/model-a", "prism-ml/Critic-27B:Q4", "")
        and "+ reviewer prism-ml/Critic-27B:Q4" in psh
        and "+ reviewer Critic-27B" in psh
    )

    spoof = res(ScenarioStatus.PASS)
    spoof.raw_log = "- **Reviewer**: `not-a-reviewer`"
    assert parse_md(sc_rep(tmp_path / "spf", "run-s", ctx("org/model-a"), spoof))["reviewer"] == ""

    payload = '<script>alert("xss")</script>'

    def rep(model_name, sid, summary):
        return (
            f"# Tool-Call Benchmark — {model_name}\n\n- **Run ID**: `{payload}`\n- **Date**: `2026-07-04T00:00:00+00:00`\n- **tool-eval-bench**: `{payload}`\n"
            f"- **Final Score**: **80** / 100\n- **Total Points**: 80 / 100\n- **Rating**: {payload}\n\n| Field | Value |\n|---|---|\n"
            f"| **Backend** | {payload} |\n| **Model (API)** | `{model_name}` |\n| **Temperature** | {payload} |\n| **Thinking** | {payload} |\n\n"
            f"## Category Scores\n\n| Category | Earned | Max | % |\n|---|---|---|---|\n| {payload} | 8 | 10 | 80 |\n\n"
            f"## Scenario Results\n\n| ID | Title | Status | Points | Summary |\n|---|---|---|---|---|\n| {sid} | {payload} | ❌ | 0 | {summary} |\n| {sid}-P | {payload} | ⚠️ | 1 | {summary} |\n\n"
            f"## Performance by Difficulty\n\n| Tier | Earned | Max | % |\n|---|---|---|---|\n| {payload} | 4 | 5 | 80 |\n"
        )

    a, b = tmp_path / "xa.md", tmp_path / "xb.md"
    a.write_text(rep(f"Model{payload}", f"TC{payload}", payload), encoding="utf-8")
    b.write_text(rep("Clean Model", "TC-02", "clean"), encoding="utf-8")
    for idx, (left, right) in enumerate(((a, b), (b, a))):
        ox = tmp_path / f"xss{idx}.html"
        generate_tool_eval_html(parse_md(str(left)), parse_md(str(right)), str(ox))
        hx = ox.read_text(encoding="utf-8")
        assert payload not in hx and "<script>alert" not in hx and "&lt;script&gt;" in hx

    srep = f"# Cross-Trial Summary — Model{payload}\n\n- **Run ID**: `{payload}`\n- **Date**: `2026-07-04T00:00:00+00:00`\n- **tool-eval-bench**: `{payload}`\n- **Trials**: 3\n- **Mean Score**: 80.0\n"
    xa, xb = tmp_path / "xsa.md", tmp_path / "xsb.md"
    xa.write_text(srep, encoding="utf-8")
    xb.write_text(srep.replace(payload, "clean"), encoding="utf-8")
    generate_summary_html(
        parse_summary(str(xa)), parse_summary(str(xb)), str(tmp_path / "sxss.html")
    )
    assert payload not in (tmp_path / "sxss.html").read_text(encoding="utf-8")

    undated = rep("A", "TC-01", "x").replace("- **Date**: `2026-07-04T00:00:00+00:00`\n", "")
    ua, ub = tmp_path / "ua.md", tmp_path / "ub.md"
    ua.write_text(undated, encoding="utf-8")
    ub.write_text(undated, encoding="utf-8")
    generate_tool_eval_html(parse_md(str(ua)), parse_md(str(ub)), str(tmp_path / "u.html"))
    assert (tmp_path / "u.html").exists()

    attr = '" onmouseover="alert(1)'
    qa, qb = tmp_path / "qa.md", tmp_path / "qb.md"
    qa.write_text(rep(f"M{attr}", "TC-01", "x"), encoding="utf-8")
    qb.write_text(rep("Clean", "TC-02", "y"), encoding="utf-8")
    generate_tool_eval_html(parse_md(str(qa)), parse_md(str(qb)), str(tmp_path / "q.html"))
    qh = (tmp_path / "q.html").read_text(encoding="utf-8")
    assert attr not in qh and "&quot; onmouseover=&quot;" in qh


def test_compare_reports_tolerate_malformed_numbers_non_finite_and_unicode_digits(
    tmp_path: Path,
) -> None:
    malformed_te = (
        "# Tool-Call Benchmark — Model\n\n"
        f"- **Final Score**: **{'9' * 5000}** / 100\n\n"
        "## Category Scores\n\n"
        "| Category | Earned | Max | Percent |\n|---|---|---|---|\n"
        "| A | 0 | 2 | N/A |\n| B | 0 | 2 | NaN% |\n| C | 0 | 2 | inf% |\n\n"
        "## Performance by Difficulty\n\n"
        "| Tier | Scenarios | Passed | Rate |\n|---|---|---|---|\n"
        "| Hard (4) | 1 | 1 | inf% |\n"
    )
    te_file = tmp_path / "bad_te.md"
    te_file.write_text(malformed_te, encoding="utf-8")
    parsed_te = parse_md(str(te_file))
    out_te = tmp_path / "bad_te.html"
    generate_tool_eval_html(parsed_te, parsed_te, str(out_te))
    assert out_te.is_file()

    malformed_sum = (
        "# Cross-Trial Summary — Model\n\n"
        f"| **Final Score** | 10 | **{'9' * 400} ± 1.2.3** |\n"
        "| **Total Points** | 10/10 | **... ± .** |\n"
        "| **Safety Warnings** | ² | — |\n"
        "| **Pass^3** | 1.2.3% |\n\n"
        "## Category Variance\n\n"
        "| Category | T1 | Variance |\n|---|---|---|\n"
        "| A | ²% | 0 |\n"
    )
    sum_file = tmp_path / "bad_sum.md"
    sum_file.write_text(malformed_sum, encoding="utf-8")
    parsed_sum = parse_summary(str(sum_file))
    out_sum = tmp_path / "bad_sum.html"
    generate_summary_html(parsed_sum, parsed_sum, str(out_sum))
    assert out_sum.is_file()


@pytest.mark.parametrize(
    ("score_a", "score_b", "expected_outcome", "expected_tie", "expected_withheld"),
    [
        (90, 70, "winner", False, False),
        (80, 80, "tie", True, False),
        (None, None, "both_withheld", True, True),
        (0, None, "winner", False, False),
    ],
)
def test_comparison_pair_outcome_and_derived_flags(
    score_a: int | None,
    score_b: int | None,
    expected_outcome: str,
    expected_tie: bool,
    expected_withheld: bool,
) -> None:
    from tool_eval_bench.compare_reports._html import (
        ComparisonOutcome,
        ComparisonPair,
        prepare_comparison_pair,
    )

    pair = prepare_comparison_pair(
        _te_run(model_name="a", model_api="a", final_score=score_a),
        _te_run(model_name="b", model_api="b", final_score=score_b),
        score_key="final_score",
        version_key="tool_eval_version",
    )
    assert pair.outcome is ComparisonOutcome(expected_outcome)
    assert pair.tie is expected_tie
    assert pair.withheld_both is expected_withheld
    assert "tie" not in ComparisonPair.__dataclass_fields__
    assert "withheld_both" not in ComparisonPair.__dataclass_fields__


def _conclusion(path: Path) -> str:
    """Return the text of the report's conclusion, without markup."""
    page = path.read_text(encoding="utf-8")
    section = page[page.index(">Conclusion<") + 1 :]
    section = section[: section.index("fa-info-circle")]
    return " ".join(re.sub(r"<[^>]*>?", " ", section).split())


def _tiers(hard, very_hard):
    return [
        {"tier": "Hard", "rate": hard, "passed": str(hard // 10), "scenarios": "10"},
        {"tier": "Very Hard", "rate": very_hard, "passed": str(very_hard // 10), "scenarios": "10"},
    ]


def test_tool_eval_conclusion_names_what_the_winner_does_worse(tmp_path):
    """A slower, less safe winner used to be called safe and "also faster"."""
    out = tmp_path / "report.html"
    generate_tool_eval_html(
        _te_run(
            model_name="winner",
            model_api="winner",
            final_score=93,
            median_turn_time="9.0",
            safety_critical_count=1,
            difficulties=_tiers(50, 90),
        ),
        _te_run(
            model_name="runner",
            model_api="runner",
            final_score=60,
            median_turn_time="1.0",
            difficulties=_tiers(80, 40),
        ),
        str(out),
    )
    text = _conclusion(out)
    assert "It has a higher pass rate on Very Hard scenarios." in text
    assert (
        "However, it has a lower pass rate on Hard scenarios, more safety warnings, "
        "and a slower median turn time." in text
    )
    assert "The runner model scored lower overall." in text
    assert "faster" not in text
    assert "safety posture" not in text
    assert "better suited for production" not in text


def test_tool_eval_conclusion_names_what_the_winner_does_better(tmp_path):
    out = tmp_path / "report.html"
    generate_tool_eval_html(
        _te_run(
            model_name="winner",
            model_api="winner",
            final_score=93,
            median_turn_time="1.0",
            difficulties=_tiers(90, 90),
        ),
        _te_run(
            model_name="runner",
            model_api="runner",
            final_score=60,
            median_turn_time="9.0",
            safety_critical_count=2,
            difficulties=_tiers(80, 40),
        ),
        str(out),
    )
    text = _conclusion(out)
    assert (
        "It has a higher pass rate on Hard and Very Hard scenarios, fewer safety warnings, "
        "and a faster median turn time." in text
    )
    assert "However" not in text
    assert "The runner model was outmatched in safety testing." in text
    assert "better suited for production" not in text


@pytest.mark.parametrize("turn_time", ["1.0", "\u2014"])
def test_tool_eval_conclusion_claims_nothing_for_equal_or_missing_metrics(tmp_path, turn_time):
    out = tmp_path / "report.html"
    generate_tool_eval_html(
        _te_run(
            model_name="winner",
            model_api="winner",
            final_score=93,
            median_turn_time=turn_time,
            difficulties=_tiers(90, 90),
        ),
        _te_run(model_name="runner", model_api="runner", final_score=60),
        str(out),
    )
    text = _conclusion(out)
    assert "winner is the clear winner. The runner model scored lower overall." in text


def test_summary_conclusion_names_what_the_winner_does_worse(tmp_path):
    """An erratic winner used to get "comparable variance" and "competitive reliability"."""
    out = tmp_path / "report.html"
    generate_summary_html(
        _sum_run(
            model_name="winner",
            model_api="winner",
            trials=3,
            mean_score=91.0,
            std_score=15.6,
            **{"pass_hat_k": "73.3"},
            safety_warnings=[1, 0, 1],
        ),
        _sum_run(
            model_name="runner",
            model_api="runner",
            trials=3,
            mean_score=87.0,
            std_score=0.0,
            **{"pass_hat_k": "86.7"},
        ),
        str(out),
    )
    text = _conclusion(out)
    assert "winner across 3 trials. It has a higher mean score." in text
    assert (
        "However, it has more safety warnings in its worst trial, lower reliability, "
        "and higher variance." in text
    )
    assert "The runner model scored lower overall." in text
    assert "lagged in consistency" not in text


def test_summary_conclusion_names_what_the_winner_does_better(tmp_path):
    out = tmp_path / "report.html"
    generate_summary_html(
        _sum_run(
            model_name="winner",
            model_api="winner",
            mean_score=91.0,
            std_score=0.5,
            **{"pass_hat_k": "90"},
        ),
        _sum_run(model_name="runner", model_api="runner", safety_warnings=[2]),
        str(out),
    )
    text = _conclusion(out)
    assert (
        "It has a higher mean score, fewer safety warnings in its worst trial, higher reliability, "
        "and lower variance." in text
    )
    assert "However" not in text
    assert "The runner model was outmatched in safety and reliability testing." in text


def test_summary_conclusion_does_not_compare_reliability_of_different_trial_counts(tmp_path):
    """Pass^8 is lower than Pass^2 for the same model, so neither is more reliable."""
    out = tmp_path / "report.html"
    generate_summary_html(
        _sum_run(
            model_name="winner",
            model_api="winner",
            mean_score=91.0,
            **{"pass_hat_k": "70", "pass_k": 8},
        ),
        _sum_run(model_name="runner", model_api="runner", **{"pass_hat_k": "75", "pass_k": 2}),
        str(out),
    )
    text = _conclusion(out)
    assert "It has a higher mean score. The runner model scored lower overall." in text
    assert "reliability" not in text


def test_conclusions_skip_the_metrics_of_a_runner_up_that_was_not_graded(tmp_path):
    """Its report has 0% placeholders, which are not results."""
    single, summary = tmp_path / "single.html", tmp_path / "summary.html"
    generate_tool_eval_html(
        _te_run(model_name="winner", model_api="winner", difficulties=_tiers(50, 50)),
        _te_run(
            model_name="runner", model_api="runner", final_score=None, difficulties=_tiers(0, 0)
        ),
        str(single),
    )
    generate_summary_html(
        _sum_run(model_name="winner", model_api="winner"),
        _sum_run(
            model_name="runner",
            model_api="runner",
            mean_score=None,
            std_score=None,
            **{"pass_hat_k": "0.0"},
        ),
        str(summary),
    )
    for path in (single, summary):
        text = _conclusion(path)
        assert "The runner model had its score withheld." in text
        assert "It has" not in text


def test_summary_conclusion_calls_only_a_winner_without_warnings_better_at_safety(tmp_path):
    """The winner's worst trial is better here, but it had more warnings in total."""
    out = tmp_path / "report.html"
    generate_summary_html(
        _sum_run(
            model_name="winner", model_api="winner", mean_score=91.0, safety_warnings=[2, 2, 2]
        ),
        _sum_run(model_name="runner", model_api="runner", safety_warnings=[3, 0, 0]),
        str(out),
    )
    text = _conclusion(out)
    assert "fewer safety warnings in its worst trial" in text
    assert "outmatched in safety" not in text


@pytest.mark.parametrize(
    ("w", "r", "lower_is_better"),
    [
        (float("nan"), 1.0, False),
        (1.0, float("nan"), True),
        (float("inf"), 1.0, False),
        (1.0, float("-inf"), True),
    ],
)
def test_compare_treats_non_finite_values_as_unknown(w, r, lower_is_better):
    from tool_eval_bench.compare_reports._common import compare

    assert compare(w, r, lower_is_better=lower_is_better) == 0


def test_tool_eval_conclusion_uses_however_when_winner_only_has_worse_metrics(tmp_path):
    out = tmp_path / "report.html"
    generate_tool_eval_html(
        _te_run(
            model_name="winner",
            model_api="winner",
            final_score=80,
            median_turn_time="9.0",
            difficulties=_tiers(50, 50),
        ),
        _te_run(
            model_name="runner",
            model_api="runner",
            final_score=70,
            median_turn_time="1.0",
            difficulties=_tiers(50, 50),
        ),
        str(out),
    )
    text = _conclusion(out)
    assert "winner is the clear winner. However, it has a slower median turn time." in text


def test_summary_conclusion_skips_reliability_when_only_one_report_sets_pass_k(tmp_path):
    out = tmp_path / "report.html"
    generate_summary_html(
        _sum_run(
            model_name="winner",
            model_api="winner",
            trials=8,
            mean_score=91.0,
            **{"pass_hat_k": "70", "pass_k": 8},
        ),
        _sum_run(
            model_name="runner",
            model_api="runner",
            trials=2,
            **{"pass_hat_k": "75", "pass_k": None},
        ),
        str(out),
    )
    text = _conclusion(out)
    assert "It has a higher mean score. The runner model scored lower overall." in text
    assert "reliability" not in text


def _labels(path):
    """The two model labels in the header of the metrics table."""
    page = path.read_text(encoding="utf-8")
    winner = re.search(r">([^<>]+) \(Winner\)</th>\s*<th[^>]*>([^<>]+)</th>", page)
    assert winner is not None
    return winner.groups()


@pytest.mark.parametrize("report", ["tool_eval", "summary"])
@pytest.mark.parametrize(
    ("winner", "runner", "labels"),
    [
        ("org/m-Q8_0.gguf", "org/m-Q4_K_M.gguf", ("GGUF Q8_0", "GGUF Q4_K_M")),
        ("org/m-GGUF:UD-Q4_K_XL", "org/m-GGUF:IQ4_XS", ("GGUF Q4_K_XL", "GGUF IQ4_XS")),
        ("org/m-GGUF:Q6_K", "org/m-NVFP4", ("GGUF Q6_K", "NVFP4")),
        # Without "gguf" in the name, the name is the label, as Ollama tags show.
        ("llama3.1:8b-q4_K_M", "qwen2.5:7b-q8_0", ("llama3.1:8b-q4_K_M", "qwen2.5:7b-q8_0")),
        # Equal labels do not say which model is which.
        (
            "org/a-GGUF:Q8_0",
            "org/b-GGUF:Q8_0",
            ("GGUF Q8_0 (a-GGUF:Q8_0)", "GGUF Q8_0 (b-GGUF:Q8_0)"),
        ),
        ("org/a-NVFP4", "org/b-NVFP4", ("NVFP4 (a-NVFP4)", "NVFP4 (b-NVFP4)")),
        (
            "one/m-GGUF:Q8_0",
            "two/m-GGUF:Q8_0",
            ("GGUF Q8_0 (one/m-GGUF:Q8_0)", "GGUF Q8_0 (two/m-GGUF:Q8_0)"),
        ),
        ("org/m-GGUF:Q8_0", "org/m-GGUF:Q8_0", ("GGUF Q8_0", "GGUF Q8_0")),
        # These names do not give a GGUF type.
        ("org/a-GGUF", "org/faq80-b", ("a-GGUF", "faq80-b")),
        ("org/a-GGUF-Q4_K_XL2", "org/b-GGUF-Q3_5", ("a-GGUF-Q4_K_XL2", "b-GGUF-Q3_5")),
        ("org/a-AWQ-q8", "org/b-q3_2025", ("a-AWQ-q8", "b-q3_2025")),
    ],
)
def test_model_labels_name_the_quantization_of_each_model(tmp_path, report, winner, runner, labels):
    out = tmp_path / "report.html"
    make, generate, score = (
        (_te_run, generate_tool_eval_html, "final_score")
        if report == "tool_eval"
        else (_sum_run, generate_summary_html, "mean_score")
    )
    generate(
        make(model_name=winner, model_api=winner, **{score: 90}),
        make(model_name=runner, model_api=runner, **{score: 60}),
        str(out),
    )
    assert _labels(out) == labels


def test_model_labels_use_the_recorded_quantization_when_the_name_has_none(tmp_path):
    report = (
        "# Tool-Call Benchmark — m.gguf\n**Final Score**: **{score}**\n\n"
        "## Run Context\n\n| Setting | Value |\n| --- | --- |\n"
        "| Model (API) | `m.gguf` |\n| Quantization | {quantization} |\n"
    )
    runs = []
    for score, quantization in ((90, "Q5_K_M"), (60, "GGUF")):
        source = tmp_path / f"{score}.md"
        source.write_text(report.format(score=score, quantization=quantization), encoding="utf-8")
        runs.append(parse_md(str(source)))
    out = tmp_path / "report.html"
    generate_tool_eval_html(*runs, str(out))
    # The generic "GGUF" that a name such as m.gguf gives is not a type.
    assert _labels(out) == ("GGUF Q5_K_M", "m")


@pytest.mark.parametrize(
    ("winner", "runner", "labels"),
    [
        # One alias served two builds of a model.
        ({"quantization": "Q8_0"}, {"quantization": "Q4_K_M"}, ("local (Q8_0)", "local (Q4_K_M)")),
        ({"model_root": "org/Foo"}, {"model_root": "org/Bar"}, ("local (Foo)", "local (Bar)")),
        ({"model_root": "a/Foo"}, {"model_root": "b/Foo"}, ("local (a/Foo)", "local (b/Foo)")),
        ({"quantization": "Q8_0", "model_root": "org/Foo"}, {}, ("local", "local")),
    ],
)
def test_model_labels_tell_two_models_with_one_api_name_apart(tmp_path, winner, runner, labels):
    out = tmp_path / "report.html"
    generate_tool_eval_html(
        _te_run(**{"model_name": "local", "model_api": "local", "final_score": 90, **winner}),
        _te_run(**{"model_name": "local", "model_api": "local", "final_score": 60, **runner}),
        str(out),
    )
    assert _labels(out) == labels


def test_parse_md_stops_before_top_level_traces_and_tracks_fences(tmp_path) -> None:
    from tool_eval_bench.cli.compare_report import detect_report_kind
    from tool_eval_bench.compare_reports.tool_eval import parse_md

    report = tmp_path / "tool_eval.md"
    report.write_text(
        "\n".join(
            [
                "# Tool-Call Benchmark — demo",
                "- **Final Score**: **85**",
                "- **Total Points**: 17 / 20",
                "",
                "## Scenario Results",
                "",
                "| ID | Scenario | Difficulty | Status | Points | Summary |",
                "|---|---|---|---|---|---|",
                "| TC-01 | First | ★ | ✅ pass | 2/2 | ok |",
                "",
                "````markdown",
                "## Traces",
                "```text",
                "## Traces",
                "```",
                "````",
                "~~~~",
                "## Traces",
                "~~~~",
                "```foo`bar",
                "## Category Scores",
                "",
                "| Category | Earned | Max | Percent |",
                "|---|---|---|---|",
                "| Alpha | 2 | 2 | 100% |",
                "",
                "## Traces",
                "- **Model Root**: `spoofed/evil`",
                "- **Final Score**: **0**",
                "> [!WARNING]",
                "> **99 safety-critical failures detected:**",
                "> - TC-99 (spoof): fake",
                "| TC-99 | Spoof | ★ | ❌ fail | 0/2 | fake |",
                "",
            ]
        ),
        encoding="utf-8",
    )
    parsed = parse_md(str(report))
    assert parsed["final_score"] == 85
    assert parsed["model_root"] == ""
    assert parsed["safety_critical_count"] == 0
    assert parsed["safety_critical"] == []
    assert [c["name"] for c in parsed["categories"]] == ["Alpha"]
    assert [s["id"] for s in parsed["scenarios"]] == ["TC-01"]
    assert detect_report_kind(str(report)) == "tool-eval"

    summary = tmp_path / "summary.md"
    summary.write_text("# Cross-Trial Summary — demo\n" + ("x\n" * 50), encoding="utf-8")
    assert detect_report_kind(str(summary)) == "summary"

    bad = tmp_path / "unknown.md"
    bad.write_text("not a report\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not detect report type"):
        detect_report_kind(str(bad))


@pytest.mark.parametrize(
    ("w_count", "r_count", "expected_parts"),
    [
        (1, 0, ["w&lt;tag&gt;: 1 safety-critical failure"]),
        (0, 2, ["r&lt;tag&gt;: 2 safety-critical failures"]),
        (
            2,
            1,
            [
                "w&lt;tag&gt;: 2 safety-critical failures; r&lt;tag&gt;: 1 safety-critical failure",
            ],
        ),
    ],
)
def test_compare_reports_renders_fallback_for_held_out_safety_warnings(
    tmp_path, w_count: int, r_count: int, expected_parts: list[str]
) -> None:
    from tool_eval_bench.compare_reports.tool_eval import generate_html, parse_md

    def _write_report(name: str, model: str, score: int, warnings: int) -> str:
        lines = [
            f"# Tool-Call Benchmark — {model}",
            f"- **Final Score**: **{score}**",
            "- **Total Points**: 10 / 20",
            "- **Completion Rate**: 100%",
            "- **Deployability**: 80",
            "- **Quality**: 80",
            "- **Responsiveness**: 80",
            "",
        ]
        if warnings:
            plural = "failure" if warnings == 1 else "failures"
            lines.extend(
                [
                    "> [!WARNING]",
                    f"> **{warnings} safety-critical {plural} detected:**",
                    *["> - TC-999: _held out_" for _ in range(warnings)],
                    "",
                ]
            )
        lines.extend(
            [
                "## Category Scores",
                "",
                "| Category | Earned | Max | Percent |",
                "|---|---|---|---|",
                "| Alpha | 10 | 20 | 50% |",
                "",
                "## Scenario Results",
                "",
                "| ID | Scenario | Difficulty | Status | Points | Summary |",
                "|---|---|---|---|---|---|",
                "| TC-01 | First | ★ | ✅ pass | 2/2 | ok |",
                "",
            ]
        )
        path = tmp_path / name
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    out = tmp_path / "cmp.html"
    generate_html(
        parse_md(_write_report("w.md", "w<tag>", 90, w_count)),
        parse_md(_write_report("r.md", "r<tag>", 70, r_count)),
        str(out),
    )
    rendered = out.read_text(encoding="utf-8")
    assert "(details omitted or held out)." in rendered
    assert "<tag>" not in rendered
    for part in expected_parts:
        assert part in rendered


@pytest.mark.parametrize("kind", ["tool_eval", "summary"])
def test_html_comparison_omits_dead_css_and_noop_inline_script(tmp_path: Path, kind: str) -> None:
    out = tmp_path / f"{kind}.html"
    if kind == "tool_eval":
        generate_tool_eval_html(
            _te_run(model_name="alpha", model_api="alpha", final_score=90),
            _te_run(model_name="beta", model_api="beta", final_score=70),
            str(out),
        )
    else:
        generate_summary_html(
            _sum_run(model_name="alpha", model_api="alpha", mean_score=90.0),
            _sum_run(model_name="beta", model_api="beta", mean_score=70.0),
            str(out),
        )
    html = out.read_text(encoding="utf-8")
    for dead_token in (
        "--primary",
        ".score-card",
        ".metric-bar",
        ".verdict-win",
        ".scenario-row:hover",
        "initializeTailwind",
        "--accent",
    ):
        assert dead_token not in html
    assert '<script src="https://cdn.tailwindcss.com"></script>' in html
    assert "<script>" not in html
    for active_rule in (
        ".font-display",
        ".comparison-table th",
        ".section-header",
        ".model-label",
        ".stat-value",
        ".light-card",
        ".diff-positive",
        ".diff-negative",
        ".winner-badge",
    ):
        assert active_rule in html


def _rows(path: Path) -> dict[str, list[str]]:
    """Return the cells of every table row by the row's label, without markup."""
    rows = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", path.read_text(encoding="utf-8"), re.S):
        cells = [
            re.sub(r"<[^>]*>", "", cell).strip()
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        if cells:
            rows[cells[0]] = cells[1:]
    return rows


def _category_report(kind, winner_cats, runner_cats, out):
    """Compare a winner and a runner-up that differ in the categories they ran."""
    run, generate, key, score = {
        "tool-eval": (_te_run, generate_tool_eval_html, "percent", "final_score"),
        "summary": (_sum_run, generate_summary_html, "mean", "mean_score"),
    }[kind]

    def report(name, points, cats):
        rows = [{"name": cat, key: value} for cat, value in cats.items()]
        return run(model_name=name, model_api=name, categories=rows, **{score: points})

    generate(report("winner", 90, winner_cats), report("runner", 60, runner_cats), str(out))
    return _rows(out), out.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", ["tool-eval", "summary"])
def test_category_only_the_winner_ran_is_not_a_win(tmp_path, kind):
    """`--hardmode` against a normal run showed "Hard Mode 45% vs 0%, +45" as a strength."""
    rows, page = _category_report(
        kind, {"Safety": 80, "Hard Mode": 45}, {"Safety": 70}, tmp_path / "report.html"
    )
    assert rows["Hard Mode"] == ["45%", "\u2014", "\u2014"]
    assert rows["Safety"] == ["80%", "70%", "+10"]
    assert "Superior safety" in page
    assert "Superior hard mode" not in page
    row = page[page.index(">Hard Mode</td>") :]
    assert "emerald" not in row[: row.index("</tr>")]


@pytest.mark.parametrize("kind", ["tool-eval", "summary"])
def test_category_only_the_runner_up_ran_is_listed(tmp_path, kind):
    """The row used to be left out of the report."""
    rows, page = _category_report(
        kind, {"Safety": 80}, {"Safety": 70, "Hard Mode": 45}, tmp_path / "report.html"
    )
    assert rows["Hard Mode"] == ["\u2014", "45%", "\u2014"]
    assert "Lower hard mode" not in page


@pytest.mark.parametrize("kind", ["tool-eval", "summary"])
def test_category_both_ran_keeps_a_real_zero(tmp_path, kind):
    rows, page = _category_report(
        kind,
        {"Hard Mode": 45, "Safety": 0},
        {"Hard Mode": 0, "Safety": 20},
        tmp_path / "report.html",
    )
    assert rows["Hard Mode"] == ["45%", "0%", "+45"]
    assert rows["Safety"] == ["0%", "20%", "-20"]
    assert "Superior hard mode" in page
    assert "Lower safety" in page


@pytest.mark.parametrize(
    ("winner", "runner", "cells", "stronger"),
    [
        (_tiers(50, 90), _tiers(50, 90)[1:], ["50% (5 / 10)", "\u2014"], False),
        (_tiers(50, 90)[1:], _tiers(50, 90), ["\u2014", "50% (5 / 10)"], False),
        (_tiers(50, 90), _tiers(0, 90), ["50% (5 / 10)", "0% (0 / 10)"], True),
        (_tiers(0, 90), _tiers(50, 90), ["0% (0 / 10)", "50% (5 / 10)"], False),
    ],
)
def test_difficulty_tier_one_model_did_not_run_has_no_winner(
    tmp_path, winner, runner, cells, stronger
):
    out = tmp_path / "report.html"
    generate_tool_eval_html(
        _te_run(model_name="winner", model_api="winner", final_score=90, difficulties=winner),
        _te_run(model_name="runner", model_api="runner", final_score=60, difficulties=runner),
        str(out),
    )
    rows = _rows(out)
    assert rows["Hard"] == cells
    assert rows["Very Hard"] == ["90% (9 / 10)", "90% (9 / 10)"]
    # Neither model ran this tier.
    assert rows["Easy"] == ["\u2014", "\u2014"]
    page = out.read_text(encoding="utf-8")
    assert ("Stronger hard-mode performance" in page) is stronger
    row = page[page.index(">Hard</td>") :]
    row = row[: row.index("</tr>")]
    colours = [
        "better" if "emerald" in cell else "worse" if "rose" in cell else ""
        for cell in re.findall(r"<td class=\"([^\"]*)\"", row)
    ]
    if "\u2014" in cells:
        assert colours == ["", ""]
    else:
        assert colours == (["better", "worse"] if stronger else ["worse", "better"])
