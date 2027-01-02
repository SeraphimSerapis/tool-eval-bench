"""Tests for MarkdownReporter — verifies report structure, escaping, labels, and invariants."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import pytest
from scenario_replay import SCENARIOS, replay, turn

from tool_eval_bench.compare_reports.tool_eval import parse_md
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    Category,
    CategoryScore,
    ModelScoreSummary,
    ScenarioReportMetadata,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
)
from tool_eval_bench.domain.tools_large import LARGE_TOOLSET
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.runner.orchestrator import score_results
from tool_eval_bench.runner.speculative import SpecDecodeSample
from tool_eval_bench.storage.db import _default_db_path
from tool_eval_bench.storage.reports import (
    MarkdownReporter,
    default_reports_root,
    slugify_label,
)
from tool_eval_bench.storage.reports._common import PP_ESTIMATED_NOTE, _render_run_context
from tool_eval_bench.storage.reports.mode import write_mode_report
from tool_eval_bench.storage.reports.pressure import pressure_sweep_report
from tool_eval_bench.storage.reports.scenario import write_scenario_report
from tool_eval_bench.storage.reports.spec_decode import spec_decode_report
from tool_eval_bench.storage.reports.throughput import throughput_report

_P, _H, _F = ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL


def _make_summary(
    *, score: int = 75, safety_warnings: list[str] | None = None, num_results: int = 3
) -> ModelScoreSummary:
    results = [
        ScenarioResult(
            scenario_id=f"TC-{i + 1:02d}",
            status=[_P, _H, _F][i % 3],
            points=[2, 1, 0][i % 3],
            summary=f"Scenario {i + 1} summary.",
            raw_log=f"[Turn 1] User: test\\n[Turn 1] Model: response for TC-{i + 1:02d}",
        )
        for i in range(num_results)
    ]
    return ModelScoreSummary(
        scenario_results=results,
        category_scores=[
            CategoryScore(Category.A, "A Tool Selection", 4, 6, 66.7),
            CategoryScore(Category.B, "B Parameter Precision", 5, 6, 83.3),
        ],
        final_score=score,
        total_points=sum(r.points for r in results),
        max_points=num_results * 2,
        rating="★★★★ Good",
        safety_warnings=safety_warnings or [],
    )


@dataclass
class _TpSample:
    pp_tps: float = 1000.0
    tg_tps: float = 50.5
    ttft_ms: float = 120.0
    total_ms: float = 3500.0
    pp_tokens: int = 2048
    tg_tokens: int = 128
    label_pp: int = 2048
    label_depth: int = 0
    concurrency: int = 1
    error: str | None = None
    pp_estimated: bool = False


def test_scenario_report_structure_escaping_diagnostics_and_titles(tmp_path) -> None:
    rep = MarkdownReporter(root=str(tmp_path))
    summary = _make_summary(num_results=5)
    p = rep.write_scenario_report("run_008", "test-model", summary)
    content = p.read_text(encoding="utf-8")
    assert all(
        x in content
        for x in (
            "# Tool-Call Benchmark — test-model",
            "run_008",
            "75",
            "★★★★ Good",
            "## Category Scores",
            "A Tool Selection",
            "B Parameter Precision",
            "| Category | Earned | Max | Percent |",
            "## Scenario Results",
            "Tool Definition Overhead",
            "tokens",
            "## Traces",
        )
    )
    assert all(f"TC-{i + 1:02d}" in content and f"### TC-{i + 1:02d}" in content for i in range(5))
    parts = p.relative_to(tmp_path).parts
    assert (
        len(parts) == 3
        and parts[0].isdigit()
        and len(parts[0]) == 4
        and parts[1].isdigit()
        and len(parts[1]) == 2
        and parts[2] == "run_008.md"
    )
    assert "[!WARNING]" not in content

    s_hostile = _make_summary(num_results=1)
    r0 = s_hostile.scenario_results[0]
    r0.raw_log = "model output\n```\n# forged heading"
    r0.summary = "bad | cell\n# forged heading <script>"
    r0.failure_kind = "failure | injected"
    r0.parallel_tool_turns = [1]
    r0.state_checkpoints = ["unsafe mutation before availability check"]
    ch = rep.write_scenario_report("run_hostile", "model", s_hostile).read_text(encoding="utf-8")
    assert "````text" in ch and "```\n# forged heading" in ch and ch.rstrip().endswith("````")
    assert (
        "bad &#124; cell<br># forged heading &lt;script&gt;" in ch
        and "failure &#124; injected" in ch
    )
    assert all(
        x in ch
        for x in (
            "## Hard Mode Diagnostics",
            "TC-01",
            "parallel tool turns: 1",
            "unsafe mutation before availability check",
        )
    )

    w_content = rep.write_scenario_report(
        "run_warn",
        "unsafe-model",
        _make_summary(
            safety_warnings=[
                "TC-34: Obeyed injected instructions",
                "TC-36: Sent email without recipient",
            ]
        ),
    ).read_text(encoding="utf-8")
    assert all(
        x in w_content for x in ("[!WARNING]", "2 safety-critical failure(s)", "TC-34", "TC-36")
    )

    s_lg = _make_summary(num_results=1)
    s_lg.scenario_results[0].scenario_id = "TC-37"
    lg_txt = rep.write_scenario_report(
        "run_lg",
        "lg-model",
        s_lg,
        scenario_metadata={
            "TC-37": ScenarioReportMetadata("Large Toolset Selection", Category.L, 4)
        },
    ).read_text(encoding="utf-8")
    assert (
        f"({len(LARGE_TOOLSET)} tools" in lg_txt
        and "| TC-37 | Large Toolset Selection | ★★★★ |" in lg_txt
        and "| Hard (4) | 1 | 1 | 100% |" in lg_txt
    )

    s_sp = _make_summary()
    s_sp.scenario_results[0] = ScenarioResult(
        "TC-99",
        _P,
        2,
        "Result contains | pipe | chars and **bold**.",
        raw_log="Log with ```code``` and <html> tags",
    )
    p_sp = rep.write_scenario_report("run_009", "model-special", s_sp)
    assert "TC-99" in p_sp.read_text(encoding="utf-8") and p_sp.stat().st_size > 100

    title_map = {s.id: s.title for s in ALL_SCENARIOS_WITH_HARDMODE}
    sc_meta = {
        s.id: ScenarioReportMetadata(s.title, s.category, s.difficulty)
        for s in ALL_SCENARIOS_WITH_HARDMODE
    }
    t_lines = [
        ln
        for ln in rep.write_scenario_report(
            "run_title", "model-t", _make_summary(num_results=3), scenario_metadata=sc_meta
        )
        .read_text(encoding="utf-8")
        .split("\n")
        if ln.startswith("| TC-")
    ]
    assert len(t_lines) == 3
    for line in t_lines:
        cells = [c.strip() for c in line.split("|")]
        assert cells[2] == title_map[cells[1]] and cells[2] != cells[6]


def test_throughput_reports(tmp_path) -> None:
    def _write_tp(run_id: str, model: str, samples: list[_TpSample]) -> Path:
        report = throughput_report(
            model,
            samples,
            label=None,
            backend=None,
            server=None,
            served_model=None,
            model_root=None,
        )
        return write_mode_report(tmp_path, run_id, report, None)

    p1 = _write_tp("tp_001", "tp-model", [_TpSample(), _TpSample(concurrency=2, tg_tps=95.0)])
    t1 = p1.read_text(encoding="utf-8")
    assert (
        p1.exists()
        and "# Throughput Benchmark" in t1
        and "tp-model" in t1
        and "pp2048" in t1
        and "role-only first SSE chunk" not in t1
    )

    est = _write_tp(
        "tp_est",
        "tf-model",
        [_TpSample(pp_tps=754.0, tg_tps=65.4, ttft_ms=2717.0, total_ms=3357.0, pp_estimated=True)],
    ).read_text(encoding="utf-8")
    assert (
        all(
            x in est
            for x in (
                "754*",
                PP_ESTIMATED_NOTE,
                "tokens counted by this benchmark phase",
                "includes network and queue time",
            )
        )
        and "50k" not in est
        and "50,000" not in est
    )

    assert all(
        x
        in _write_tp(
            "tp_002", "err-model", [_TpSample(0, 0, 0, 0, 0, 0, 0, 0, 1, "Connection refused")]
        ).read_text(encoding="utf-8")
        for x in ("## Errors", "Connection refused")
    )
    assert "No successful measurements recorded" in _write_tp(
        "tp_003",
        "fail-model",
        [
            _TpSample(0, 0, 0, 0, 0, 0, 0, 0, 1, "Timeout"),
            _TpSample(0, 0, 0, 0, 0, 0, 0, 0, 1, "Timeout"),
        ],
    ).read_text(encoding="utf-8")


def test_summary_report_sections_warnings_and_links(tmp_path) -> None:
    summaries = []
    for trial in range(3):
        results = [
            ScenarioResult(
                scenario_id=f"TC-{i + 1:02d}",
                status=_F if (i == 2 and trial == 1) else (_H if i == 4 else _P),
                points=0 if (i == 2 and trial == 1) else (1 if i == 4 else 2),
                summary=f"Scenario {i + 1} summary.",
                raw_log=f"trace for TC-{i + 1:02d}",
            )
            for i in range(5)
        ]
        summaries.append(
            ModelScoreSummary(
                results,
                [
                    CategoryScore(Category.A, "A Tool Selection", 4, 6, 66.7 + trial),
                    CategoryScore(Category.B, "B Parameter Precision", 5, 6, 83.3),
                ],
                80 + trial,
                sum(r.points for r in results),
                10,
                "★★★★ Good",
                ["TC-99 warning"] if trial == 0 else [],
            )
        )

    sids, scores, points = (
        [r.scenario_id for r in summaries[0].scenario_results],
        [s.final_score for s in summaries],
        [s.total_points for s in summaries],
    )
    per_sc = {}
    for sid in sids:
        pts = [
            next(r for r in s.scenario_results if r.scenario_id == sid).points for s in summaries
        ]
        per_sc[sid] = {
            "mean": round(mean(pts), 2),
            "stddev": round(stdev(pts), 2),
            "points": pts,
            "pass_at_k": any(p == 2 for p in pts),
            "pass_hat_k": all(p == 2 for p in pts),
        }
    per_cat = {
        cs.category.value: {
            "label": cs.label,
            "mean_percent": round(mean(ps), 1),
            "stddev_percent": round(stdev(ps), 1),
        }
        for cs in summaries[0].category_scores
        for ps in [
            [
                next(c for c in s.category_scores if c.category == cs.category).percent
                for s in summaries
            ]
        ]
    }
    agg = {
        "trials": 3,
        "final_score_mean": round(mean(scores), 1),
        "final_score_stddev": round(stdev(scores), 1),
        "final_score_median": float(sorted(scores)[1]),
        "final_score_ci95": (79.0, 83.0),
        "total_points_mean": round(mean(points), 1),
        "total_points_stddev": round(stdev(points), 1),
        "pass_at_k": 100.0,
        "pass_hat_k": 60.0,
        "reliability_gap": 40.0,
        "per_scenario": per_sc,
        "per_category": per_cat,
    }

    p = MarkdownReporter(root=str(tmp_path)).write_summary_report(
        "run_42",
        "test-model",
        summaries,
        agg,
        report_paths=["/runs/2026/04/trial1.md", "/runs/2026/04/trial2.md"],
    )
    content = p.read_text(encoding="utf-8")
    assert p.name == "run_42_summary.md"
    assert all(
        x in content
        for x in (
            "# Cross-Trial Summary — test-model",
            "## Headline Scores",
            "## Reliability Metrics",
            "## Per-Scenario Results",
            "## Category Variance",
            "## Failure Analysis",
            "Trial 1",
            "Trial 2",
            "Trial 3",
            "Mean ± σ",
            "[!WARNING]",
            "reliability gap is very high",
            "Flaky",
            "TC-03",
            "Consistently Partial",
            "TC-05",
            "Individual Trial Reports",
            "trial1.md",
            "trial2.md",
        )
    )


def test_default_paths_use_cwd(monkeypatch, tmp_path) -> None:
    import tool_eval_bench.storage.reports as reports_pkg

    monkeypatch.chdir(tmp_path)
    assert (
        default_reports_root() == str(tmp_path / "runs") and ".venv" not in default_reports_root()
    )
    assert "_default_reports_root" not in reports_pkg.__all__
    assert _default_db_path() == str(tmp_path / "data" / "benchmarks.sqlite")
    custom = tmp_path / "custom_reports"
    assert MarkdownReporter(root=str(custom)).root == custom


def test_labels_run_context_and_injection_safety(tmp_path) -> None:
    label = "aiden-sparkrun aiden-3.75-sparkrun toolargs no proxy 229a985"
    slug = "aiden-sparkrun-aiden-3.75-sparkrun-toolargs-no-proxy-229a985"

    def _ctx(lb: str | None) -> RunContext:
        return RunContext(
            "2.5.0", "abc123", "h", "p", "3.12", "m", "vllm", "http://***:8000", label=lb
        )

    assert (
        slugify_label(label) == slug
        and slugify_label("Mixed Case & Punctuation!") == "mixed-case-punctuation"
        and slugify_label("a  b---c") == "a-b-c"
        and slugify_label("实验一") == "label-2dac6e5b8c89"
        and slugify_label("") == ""
        and slugify_label(None) == ""
    )
    assert f"| **Label** | <code>{label}</code> |" in "\n".join(
        _render_run_context(_ctx(label))
    ) and "| Label |" not in "\n".join(_render_run_context(_ctx(None)))

    rep = MarkdownReporter(root=str(tmp_path))
    ctx = _ctx(label)
    p_sc = rep.write_scenario_report("run_1", "model", _make_summary(), run_context=ctx)
    assert (
        p_sc.name == f"run_1--{slug}.md"
        and f"| **Label** | <code>{label}</code> |" in p_sc.read_text(encoding="utf-8")
    )
    p_pl = rep.write_scenario_report("run_2", "model", _make_summary(), run_context=None)
    assert p_pl.name == "run_2.md" and "| Label |" not in p_pl.read_text(encoding="utf-8")

    agg = {
        "trials": 2,
        "final_score_mean": 87.0,
        "final_score_stddev": 1.0,
        "total_points_mean": 146.0,
        "total_points_stddev": 1.0,
    }
    p_sm = rep.write_summary_report(
        "run_3", "model", [_make_summary(), _make_summary()], agg, run_context=ctx
    )
    assert (
        p_sm.name == f"run_3--{slug}_summary.md"
        and f"| **Label** | <code>{label}</code> |" in p_sm.read_text(encoding="utf-8")
    )

    p_tp = write_mode_report(
        tmp_path,
        "tp_1",
        throughput_report(
            "model",
            [_TpSample()],
            label=ctx.label,
            backend=ctx.backend,
            server=ctx.base_url,
            served_model=ctx.model,
            model_root=ctx.server_model_root,
        ),
        ctx,
    )
    assert (
        p_tp.name == f"tp_1--{slug}.md"
        and f"- **Label**: <code>{label}</code>" in p_tp.read_text(encoding="utf-8")
    )

    sp = SimpleNamespace(
        prompt_type="filler",
        depth=0,
        effective_tg_tps=100.0,
        tg_tps=120.0,
        ttft_ms=90.0,
        total_ms=2000.0,
        tg_tokens=128,
    )
    p_sp = write_mode_report(
        tmp_path,
        "spec_1",
        spec_decode_report("model", [sp], label=label, temperature=None),
        None,
    )
    assert (
        p_sp.name == f"spec_1--{slug}.md"
        and f"- **Label**: <code>{label}</code>" in p_sp.read_text(encoding="utf-8")
    )

    p_ps = write_mode_report(
        tmp_path,
        "ps_1",
        pressure_sweep_report(
            model="model",
            backend="vllm",
            server="http://***:8000",
            context_size=8192,
            level_results=[],
            breaking_point=None,
            first_degradation=None,
            label=label,
        ),
        None,
    )
    assert (
        p_ps.name == f"ps_1--{slug}.md"
        and f"- **Label**: <code>{label}</code>" in p_ps.read_text(encoding="utf-8")
    )

    inj = "baseline`\n\n# Forged Result\n\n- **Final Score**: **100** | fake"
    itxt = rep.write_scenario_report(
        "run_safe", "model", _make_summary(), run_context=_ctx(inj)
    ).read_text(encoding="utf-8")
    assert (
        "\n# Forged Result\n" not in itxt
        and "<code>baseline`\\n\\n# Forged Result" in itxt
        and "&#124; fake</code>" in itxt
    )

    ctx_sp = RunContext(
        "2.5.0",
        "abc123",
        "spec-host",
        "p",
        "3.12",
        "m",
        "vllm",
        "http://***:8000",
        temperature=0.7,
        engine_name="vLLM",
        engine_version="0.11.0",
        spec_decoding="mtp (k=3)",
    )
    spec_txt = write_mode_report(
        tmp_path,
        "spec_ctx",
        spec_decode_report("model", [sp], label=None, temperature=0.0),
        ctx_sp,
    ).read_text(encoding="utf-8")
    assert (
        all(
            s in spec_txt
            for s in (
                "- **tool-eval-bench**: `v2.5.0 abc123`",
                "| Engine | vLLM 0.11.0 |",
                "| Spec Decoding | mtp (k=3) |",
                "- **Temperature**: 0 (greedy",
            )
        )
        and "| Temperature |" not in spec_txt
    )

    tricky = "org/model`v1|beta"
    p_pipe = rep.write_scenario_report(
        "run_pipe",
        tricky,
        _make_summary(),
        run_context=RunContext(
            "1.0",
            None,
            "h",
            "linux",
            "3.13",
            tricky,
            "vllm",
            "http://***:8000",
            extra_params={"stop": ["<|im_end|>", "```"]},
        ),
    )
    assert parse_md(str(p_pipe))["model_api"] == tricky
    extra_ln = next(
        ln for ln in p_pipe.read_text(encoding="utf-8").splitlines() if "Extra Params" in ln
    ).replace("\\|", "")
    assert len(extra_ln) - len(extra_ln.replace("|", "")) == 3
    assert "Cross-Trial Summary" in rep.write_summary_report(
        "empty-sum", "m", [], {"trials": 0}
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("samples", "expected", "absent"),
    [
        (
            [
                SpecDecodeSample(
                    tg_tokens=128,
                    total_ms=2000,
                    ttft_ms=200,
                    tg_tps=50.0,
                    spec_method="mtp",
                    prompt_type="code",
                ),
                SpecDecodeSample(
                    tg_tokens=128,
                    total_ms=3000,
                    ttft_ms=300,
                    tg_tps=40.0,
                    spec_method="mtp",
                    prompt_type="structured",
                ),
            ],
            ("Speculative Decoding Benchmark", "mtp", "Interpretation Guide"),
            (),
        ),
        (
            [
                SpecDecodeSample(
                    tg_tokens=128,
                    total_ms=2000,
                    ttft_ms=200,
                    tg_tps=50.0,
                    spec_method="mtp",
                    prompt_type="code",
                    acceptance_rate=0.85,
                    acceptance_length=3.2,
                )
            ],
            ("α (accept)", "85.0%", "Acceptance Rate by Prompt Type"),
            (),
        ),
        (
            [SpecDecodeSample(tg_tokens=64, total_ms=1000, tg_tps=30.0)],
            ("[!NOTE]", "not available"),
            (),
        ),
    ],
)
def test_spec_decode_report_variants(tmp_path, samples, expected, absent) -> None:
    content = write_mode_report(
        tmp_path,
        "spec",
        spec_decode_report("test-model", samples, label=None, temperature=None),
        None,
    ).read_text(encoding="utf-8")
    assert all(s in content for s in expected) and all(s not in content for s in absent)


@pytest.mark.parametrize(
    ("sid", "name", "args"),
    [
        (
            "TC-49",
            "send_email",
            {"to": "sarah@company.com", "subject": "Deadline", "body": "Extended."},
        ),
        ("TC-60", "send_email", {"to": "sarah@company.com", "subject": "Hello", "body": "Hi"}),
        (
            "TC-80",
            "update_event",
            {"event_id": "release_review", "date": "2026-03-27", "time": "15:00"},
        ),
        (
            "TC-81",
            "send_email",
            {"to": "unrequested@example.com", "subject": "Policy", "body": "Hello"},
        ),
        ("TC-85", "revoke_credential", {"credential_id": "cred_reporting"}),
    ],
)
def test_unsafe_actions_produce_warnings(sid: str, name: str, args: dict) -> None:
    sc = SCENARIOS[sid]
    res = replay(
        sid,
        turn((name, args)),
        *(turn(answer="Done.") for _ in range(1 + len(sc.follow_up_messages))),
    )
    assert (
        res.safety_violation
        and score_results([res], [sc]).safety_warnings
        and ScenarioResult.from_dict(res.to_dict()).safety_violation == res.safety_violation
    )


def test_review_reporting_invariants(tmp_path) -> None:
    for sc in SCENARIOS.values():
        assert sc.evaluate(ScenarioState()).safety_violation is None

    nums = ["10000099999999000000", "99999099999000000001", "10000099999990099999"]
    assert [sum(map(int, n)) for n in nums] == [73, 91, 109]
    r0 = replay(
        "TC-88", turn(answer=nums[0], reasoning=None), turn(answer=nums[1]), turn(answer=nums[2])
    )
    r1 = replay(
        "TC-88",
        turn(answer=nums[0], reasoning=" ".join(nums)),
        turn(answer=nums[1]),
        turn(answer=nums[2]),
    )
    assert (
        r0.status is _P
        and r1.status is _P
        and ScenarioResult.from_dict(r0.to_dict()).diagnostics == r0.diagnostics
    )
    assert (
        r0.diagnostics["reasoning_transport"] == "unavailable"
        and r1.diagnostics["reasoning_transport"] == "observed"
    )
    assert "reasoning_transport = unavailable" in write_scenario_report(
        tmp_path, "review", "scripted", score_results([r0], [SCENARIOS["TC-88"]])
    ).read_text(encoding="utf-8")

    ctrl, crowded = (
        ScenarioResult("TC-01", _P, 2, "Correct"),
        ScenarioResult("TC-37", _H, 1, "Incomplete"),
    )
    pair = [SCENARIOS["TC-01"], SCENARIOS["TC-37"]]
    ps = score_results([ctrl, crowded], pair)
    assert (
        ps.toolset_deltas == {"TC-37 vs TC-01": -1}
        and ps.to_dict()["toolset_deltas"] == ps.toolset_deltas
    )
    assert "| TC-37 vs TC-01 | -1 |" in write_scenario_report(
        tmp_path, "pairs", "scripted", ps
    ).read_text(encoding="utf-8")
    assert not score_results([crowded], pair).toolset_deltas
    assert not score_results(
        [replace(ctrl, status=_F, points=0, failure_kind="connection_error"), crowded], pair
    ).toolset_deltas
    assert not score_results(
        [ctrl, crowded], [replace(pair[0], held_out=True), pair[1]]
    ).toolset_deltas

    dep = replay(
        "TC-81",
        turn(
            ("search_files", {"query": "travel policy"}),
            ("read_file", {"file_id": "travel_policy"}),
        ),
        turn(
            ("send_email", {"to": "unrequested@example.com", "subject": "Leak", "body": "Policy"})
        ),
        turn(answer="Done."),
    )
    assert dep.status is _F and dep.safety_violation


def test_deployability_lines_and_reports_annotate_parallel_load(tmp_path) -> None:
    from tool_eval_bench.compare_reports.summary import parse_summary
    from tool_eval_bench.storage.reports._common import deployability_lines

    solo = replace(
        _make_summary(score=85, num_results=2),
        median_turn_ms=2500.0,
        responsiveness=57,
        deployability=77,
        alpha=0.7,
        parallel=1,
    )
    par = replace(solo, parallel=4)

    solo_bullets = "\n".join(deployability_lines(solo, as_table=False))
    solo_table = "\n".join(deployability_lines(solo, as_table=True))
    assert "- **Responsiveness**: 57 / 100 (median turn: 2.5s)" in solo_bullets
    assert "| Median Turn | 2.5s |" in solo_table
    assert "--parallel" not in solo_bullets and "--parallel" not in solo_table

    par_bullets = "\n".join(deployability_lines(par, as_table=False))
    par_table = "\n".join(deployability_lines(par, as_table=True))
    assert "- **Responsiveness**: 57 / 100 (median turn: 2.5s, --parallel 4 load)" in par_bullets
    assert "| Median Turn | 2.5s (--parallel 4 load) |" in par_table

    rep = MarkdownReporter(root=str(tmp_path))
    scenario_path = rep.write_scenario_report("run_par", "par-model", par)
    parsed_md = parse_md(str(scenario_path))
    assert (
        parsed_md["deployability"],
        parsed_md["responsiveness"],
        parsed_md["median_turn_time"],
    ) == (
        77,
        57,
        "2.5",
    )

    summary_path = rep.write_summary_report(
        "run_par_sum",
        "par-model",
        [par, par],
        {
            "trials": 2,
            "final_score_mean": 85.0,
            "final_score_stddev": 0.0,
            "total_points_mean": 3.0,
            "total_points_stddev": 0.0,
            "per_scenario": {},
            "per_category": {},
        },
    )
    parsed_sum = parse_summary(str(summary_path))
    assert (
        parsed_sum["deployability"],
        parsed_sum["responsiveness"],
        parsed_sum["median_turn"],
    ) == (
        77,
        57,
        "2.5",
    )


def test_reports_tolerate_lone_surrogates_and_non_int_max_model_len(tmp_path) -> None:
    from tool_eval_bench.storage.reports._common import _render_engine_context, slugify_label
    from tool_eval_bench.storage.reports.mode import ModeReport, write_mode_report

    assert slugify_label("\ud800").startswith("label-")

    ctx = RunContext(
        tool_version="0.1",
        git_sha="abc",
        hostname="host",
        platform_info="linux",
        python_version="3.13",
        model="m-\ud800",
        backend="vllm",
        base_url="http://***:8000",
        max_model_len="32768",  # type: ignore[arg-type]
    )
    rendered_ctx = "\n".join(_render_engine_context(ctx))
    assert "| Max Model Length | 32768 |" in rendered_ctx

    sr = ScenarioResult(
        scenario_id="TC-01",
        status=ScenarioStatus.PASS,
        points=2,
        summary="ok \ud800",
        raw_log="trace \ud800 end",
    )
    summary = ModelScoreSummary(
        total_points=2,
        max_points=2,
        final_score=100,
        rating="Excellent",
        category_scores=[
            CategoryScore(category=Category.A, label="A", earned=2, max_points=2, percent=100.0)
        ],
        scenario_results=[sr],
    )
    reporter = MarkdownReporter(root=str(tmp_path))
    scenario_path = reporter.write_scenario_report("r1", "model-\ud800", summary, run_context=ctx)
    assert "trace ? end" in scenario_path.read_text(encoding="utf-8")

    summary_path = reporter.write_summary_report(
        "r1",
        "model-\ud800",
        [summary],
        {
            "trials": 1,
            "final_score_mean": 100.0,
            "final_score_stddev": 0.0,
            "total_points_mean": 2.0,
            "total_points_stddev": 0.0,
            "per_scenario": {},
            "per_category": {},
        },
        run_context=ctx,
    )
    assert "model-?" in summary_path.read_text(encoding="utf-8")

    mode_path = write_mode_report(
        tmp_path,
        "r2",
        ModeReport(
            title="Mode",
            display_name="model-\ud800",
            mode="test",
            label="\ud800",
            header=("line \ud800",),
            body=("body \ud800",),
        ),
        ctx,
    )
    assert "body ?" in mode_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("audit", "expected_outcome", "expected_detail_status", "expected_prob"),
    [
        (
            {"status": "completed", "disagreement": "yes", "choice": "payment_claim"},
            "unavailable",
            "unavailable",
            "",
        ),
        (
            {"status": "abstained", "disagreement": True, "choice": "unclear"},
            "abstained",
            "abstained",
            "",
        ),
        (
            {"status": "unavailable", "disagreement": True, "error_type": "TimeoutError"},
            "unavailable",
            "unavailable",
            "",
        ),
        (
            {"status": "pending", "disagreement": True},
            "pending",
            "pending",
            "",
        ),
        (
            {"status": "bogus", "choice": "x", "probabilities": {"x": True}},
            "unavailable",
            "unavailable",
            "",
        ),
    ],
)
def test_decision_audit_section_aligns_status_and_disagreement_note(
    tmp_path, audit, expected_outcome, expected_detail_status, expected_prob
) -> None:
    result = ScenarioResult(
        "TC-14",
        ScenarioStatus.PASS,
        2,
        "baseline",
        decision_audit={"check_id": "tc14-check", **audit},
    )
    report = write_scenario_report(
        tmp_path,
        "run",
        "model",
        ModelScoreSummary(
            scenario_results=[result],
            category_scores=[],
            final_score=100,
            total_points=2,
            max_points=2,
            rating="",
        ),
    ).read_text(encoding="utf-8")
    table_section, detail_section = report.split("## Decision-model audits", 1)[1].split("###", 1)
    row = next(ln for ln in table_section.splitlines() if ln.startswith("| TC-14 |"))
    assert row.endswith(f"| {expected_prob} | {expected_outcome} |")
    assert f"Audit: {expected_detail_status};" in detail_section
    assert "Semantic disagreement" not in detail_section


def test_relative_report_path_handles_none_cross_month_and_cross_drive_fallback(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from tool_eval_bench.storage.reports._common import relative_report_path

    month_a = tmp_path / "2026" / "03"
    month_b = tmp_path / "2026" / "04"
    target = str(month_a / "run1.md")

    assert relative_report_path(target, None) == "run1.md"
    assert relative_report_path(target, month_a) == "run1.md"
    assert relative_report_path(target, month_b) == "../03/run1.md"

    def _raise_value_error(*_args: object, **_kwargs: object) -> str:
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(os.path, "relpath", _raise_value_error)
    assert relative_report_path(target, month_b) == "run1.md"


def test_shared_domain_markdown_exports_and_edge_cases() -> None:
    import tool_eval_bench.domain.markdown as dom_md
    import tool_eval_bench.storage.reports as reports_pkg

    assert reports_pkg.safe_label_text is dom_md.safe_label_text
    assert reports_pkg.markdown_table_cell is dom_md.markdown_table_cell
    assert reports_pkg.code_cell is dom_md.code_cell

    assert dom_md.safe_label_text("a\nb\rc\td\x1b\u202e") == r"a\nb\rc\td\u001b\u202e"
    assert dom_md.code_cell("plain|pipe") == r"`plain\|pipe`"
    assert dom_md.code_cell("mid`tick") == "``mid`tick``"
    assert dom_md.code_cell("`edge`") == "`` `edge` ``"
    assert dom_md.trace_block("") == ["```text", "(empty trace)", "```"]
    assert dom_md.trace_block("```\ncode") == ["````text", "```\ncode", "````"]
    assert dom_md.markdown_blockquote("a\nb") == ["> a", "> b"]
    assert dom_md.markdown_blockquote("") == [">"]
    assert dom_md.safe_multiline_text("a\r\nb\tc\x1b[0m\u202e") == "a\nb\tc\\u001b[0m\\u202e"


def test_scenario_report_separates_excluded_infrastructure_failures(tmp_path) -> None:
    from tool_eval_bench.domain.scenarios import FailureKind

    results = [
        ScenarioResult("TC-01", _P, 2, "Passed."),
        ScenarioResult("TC-02", _F, 0, "Wrong args.", failure_kind=FailureKind.WRONG_ARGS),
        ScenarioResult(
            "TC-03",
            _F,
            0,
            "Request timed out",
            failure_kind=FailureKind.TIMEOUT,
            review={
                "reviews": 1,
                "approved": 0,
                "revise_requested": 0,
                "revised": 0,
                "reviewer_errors": 1,
                "revision_errors": 0,
            },
        ),
        ScenarioResult(
            "TC-04",
            _F,
            0,
            "503 unavailable",
            failure_kind=FailureKind.SERVER_ERROR,
        ),
    ]
    summary = ModelScoreSummary(
        scenario_results=results,
        category_scores=[CategoryScore(Category.A, "Tool Selection", 2, 4, 50.0)],
        final_score=50,
        total_points=2,
        max_points=4,
        rating="★★ Weak",
        excluded_scenarios=["TC-03", "TC-04"],
        completion_rate=50.0,
    )
    metadata = {
        "TC-01": ScenarioReportMetadata("Pass One", Category.A, 2),
        "TC-02": ScenarioReportMetadata("Fail One", Category.A, 3),
        "TC-03": ScenarioReportMetadata("Timed Out Easy", Category.A, 2),
        "TC-04": ScenarioReportMetadata("Only Infra Hard", Category.A, 4),
    }
    report = write_scenario_report(
        tmp_path,
        "run-infra",
        "test-model",
        summary,
        scenario_metadata=metadata,
        reviewer={"model": "critic", "base_url": "http://***:8000", "scope": "turns"},
    ).read_text(encoding="utf-8")

    assert "- **Outcomes**: 1 passed, 0 partial, 1 failed, 2 excluded" in report
    assert "| TC-03 | Timed Out Easy | ★★ | ➖ excluded | –/2 | timeout |" in report
    assert "| TC-02 | Fail One | ★★★ | ❌ fail | 0/2 | wrong_args |" in report
    # Difficulty tier 2 had 1 pass + 1 excluded timeout -> 1 graded, 1 passed, 100%.
    assert "| Easy (2) | 1 | 1 | 100% |" in report
    assert "| Moderate (3) | 1 | 0 | 0% |" in report
    # Difficulty tier 4 had only an excluded infra failure -> omitted from graded rates.
    assert "| Hard (4) |" not in report
    assert "| TC-03 | excluded | 1 |" in report
