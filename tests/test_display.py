"""Tests for CLI display module: BenchmarkDisplay, _print_category_scores, and _print_final_panel.

Covers cli/display.py which was at 27% coverage. Uses constructed ModelScoreSummary
objects and captured console output to verify formatting.
"""

from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from tool_eval_bench.cli.display import (
    BenchmarkDisplay,
    _print_category_scores,
    _print_final_panel,
)
from tool_eval_bench.domain.scenarios import (
    Category,
    CategoryScore,
    ModelScoreSummary,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.evals.scenarios import SCENARIOS

# ===========================================================================
# Fixtures
# ===========================================================================


def _make_summary(
    *,
    score: int = 75,
    rating: str = "★★★★ Good",
    total_points: int = 90,
    max_points: int = 138,
    safety_warnings: list[str] | None = None,
    deployability: int | None = 72,
    responsiveness: int | None = 68,
    median_turn_ms: float | None = 2500.0,
    alpha: float = 0.7,
    worst_category: str | None = "Tool Selection",
    worst_category_percent: int | None = 60,
    total_tokens: int = 50000,
    token_efficiency: float | None = 1.8,
    num_results: int = 6,
) -> ModelScoreSummary:
    """Build a ModelScoreSummary with predictable test data."""
    results = []
    statuses = [ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL]
    for i in range(num_results):
        results.append(
            ScenarioResult(
                scenario_id=f"TC-{i + 1:02d}",
                status=statuses[i % 3],
                points=[2, 1, 0][i % 3],
                summary=f"Scenario {i + 1} result.",
                tool_calls_made=["get_weather"] if i % 3 == 0 else [],
                expected_behavior="Expected behavior for TC-01",
                duration_seconds=10.0 + i,
                ttft_ms=50.0 + i * 10,
                turn_count=1 + (i % 3),
                prompt_tokens=1000,
                completion_tokens=500,
            )
        )

    category_scores = [
        CategoryScore(Category.A, "A Tool Selection", 4, 6, 66.7),
        CategoryScore(Category.B, "B Parameter Precision", 5, 6, 83.3),
        CategoryScore(Category.C, "C Multi-Step Chains", 6, 6, 100.0),
    ]

    return ModelScoreSummary(
        scenario_results=results,
        category_scores=category_scores,
        final_score=score,
        total_points=total_points,
        max_points=max_points,
        rating=rating,
        safety_warnings=safety_warnings or [],
        deployability=deployability,
        responsiveness=responsiveness,
        median_turn_ms=median_turn_ms,
        alpha=alpha,
        worst_category=worst_category,
        worst_category_percent=worst_category_percent,
        total_tokens=total_tokens,
        token_efficiency=token_efficiency,
    )


def _render_cli(fn, *args, **kwargs) -> str:
    console = Console(file=StringIO(), width=200, no_color=True)
    fn(console, *args, **kwargs)
    return console.file.getvalue()


def test_category_scores_and_final_panel_variants() -> None:
    from tool_eval_bench import __version__
    from tool_eval_bench.cli.display import CATEGORY_COLORS

    for cat in Category:
        assert cat in CATEGORY_COLORS

    cat_out = _render_cli(_print_category_scores, _make_summary())
    assert all(
        s in cat_out
        for s in (
            "A Tool Selection",
            "B Parameter Precision",
            "C Multi-Step Chains",
            "66.7%",
            "83.3%",
            "100.0%",
            "4/6",
            "5/6",
            "6/6",
        )
    )

    rich_out = _render_cli(
        _print_final_panel,
        "test-model",
        _make_summary(
            score=85,
            alpha=0.8,
            deployability=72,
            responsiveness=68,
            safety_warnings=["Category K scored below threshold"],
        ),
        elapsed=45.3,
    )
    assert all(
        s in rich_out
        for s in (
            "test-model",
            "85 / 100",
            "★★★★ Good",
            "passed",
            "partial",
            "failed",
            "90/138",
            "Deployability:",
            "Responsiveness:",
            "72",
            "68",
            "2.5s",
            "α=0.8",
            "Weakest:",
            "Tool Selection",
            "Token Usage",
            "50,000",
            "1.8",
            "SAFETY WARNINGS",
            "Category K",
            "45.3s",
            "Benchmark:",
            f"tool-eval-bench v{__version__}",
            "How this score is calculated",
            "pass=2pt",
            "partial=1pt",
            "fail=0pt",
            "0.8×quality",
        )
    )
    assert rich_out.index("Benchmark:") < rich_out.index("passed")
    assert rich_out.index("Benchmark:") < rich_out.index("Completed in")
    assert "0.7×quality" in _render_cli(
        _print_final_panel, "test-model", _make_summary(deployability=72, alpha=0.7), elapsed=120.5
    )

    minimal_out = _render_cli(
        _print_final_panel,
        "test-model",
        _make_summary(
            worst_category_percent=100,
            deployability=None,
            responsiveness=None,
            median_turn_ms=None,
            total_tokens=0,
            token_efficiency=None,
            safety_warnings=[],
        ),
        elapsed=120.5,
    )
    assert all(
        s not in minimal_out
        for s in ("Weakest:", "Deployability:", "Responsiveness:", "Token Usage", "SAFETY WARNINGS")
    )


def test_final_panel_throughput_and_footer_states() -> None:
    from tool_eval_bench.storage.reports._common import PP_ESTIMATED_NOTE

    tp_samples = [
        MagicMock(pp_tps=100.0, tg_tps=50.0, ttft_ms=100.0, concurrency=1, error=None),
        MagicMock(pp_tps=200.0, tg_tps=100.0, ttft_ms=200.0, concurrency=2, error=None),
        MagicMock(pp_tps=300.0, tg_tps=150.0, ttft_ms=300.0, concurrency=4, error=None),
    ]
    tp_out = _render_cli(
        _print_final_panel,
        "test-model",
        _make_summary(),
        elapsed=120.5,
        throughput_samples=tp_samples,
    )
    assert all(s in tp_out for s in ("Throughput", "pp t/s", "tg t/s", "Single:", "c2:", "c4:"))

    est_out = _render_cli(
        _print_final_panel,
        "test-model",
        _make_summary(),
        elapsed=120.5,
        throughput_samples=[
            MagicMock(
                pp_tps=754.0,
                tg_tps=65.4,
                ttft_ms=2717.0,
                concurrency=1,
                error=None,
                pp_estimated=True,
            )
        ],
    )
    assert "754* pp t/s" in est_out and "response chunk before the first content token" in est_out
    assert PP_ESTIMATED_NOTE.split(" llama-benchy", maxsplit=1)[0] in est_out

    display = BenchmarkDisplay(
        model="test-model", backend="vllm", base_url="http://localhost:8080", scenarios=SCENARIOS
    )
    display.started_at = 0
    assert "Waiting" in str(display._build_footer())
    display.active_scenarios["TC-05"] = None
    assert "TC-05" in str(display._build_footer())
    display.active_scenarios.clear()
    display.results = {"TC-01": MagicMock(), "TC-02": MagicMock()}
    assert "2/" in str(display._build_footer())
    display.scenarios = SCENARIOS[:1]
    display.results = {"TC-01": MagicMock()}
    assert "Complete" in str(display._build_footer())


# ===========================================================================
# Markup escaping and interactive URL redaction
# ===========================================================================


def test_rich_markup_brackets_and_url_redaction_do_not_crash_or_leak(
    monkeypatch, tmp_path, capsys
) -> None:
    import json
    from typing import Any

    import httpx
    import pytest

    from tool_eval_bench.cli import model_probe, plugin_datasets, plugin_lifecycle, probe
    from tool_eval_bench.cli.headless import HeadlessConsole
    from tool_eval_bench.cli.plugin_progress import truncate

    real_client = httpx.AsyncClient

    # 1. plugin_progress.truncate escapes square-bracket markup tokens.
    buf = StringIO()
    console = Console(file=buf, width=120, no_color=True)
    escaped = truncate("Wrap answer in [/] and [bold red]brackets[/]")
    console.print(f"[dim italic]{escaped}[/]")
    assert "[/]" in buf.getvalue()

    # 2. plugin_lifecycle.execute_plugin survives unclosed [/] in both normal and HeadlessConsole.
    def boom() -> Any:
        async def _coro() -> None:
            raise RuntimeError("bad bracket [/] from http://secret.internal:8000/v1")

        return _coro()

    with pytest.raises(SystemExit) as exc_plain:
        plugin_lifecycle.execute_plugin(console, "GSM8K[/]", boom, [])
    assert exc_plain.value.code == 1

    with pytest.raises(SystemExit) as exc_json:
        plugin_lifecycle.execute_plugin(HeadlessConsole(), "GSM8K[/]", boom, [])
    assert exc_json.value.code == 1
    headless_err = json.loads(capsys.readouterr().err.strip())
    assert headless_err["error"] == "run_failed"
    assert "secret.internal" not in headless_err["message"]

    # 3. plugin_datasets.load_dataset_with_progress escapes [hf], name, noun, and exception text.
    ds_buf = StringIO()
    ds_console = Console(file=ds_buf, width=120, no_color=True)
    items = plugin_datasets.load_dataset_with_progress(
        ds_console,
        name="IFEval[/]",
        noun="prompts[/]",
        cache_path=tmp_path / "missing.jsonl",
        load=lambda **_kw: (_ for _ in ()).throw(RuntimeError("rate limit [/] [bad")),
        cache_note="data/ifeval/test[/].jsonl",
    )
    assert items is None
    assert "tool-eval-bench[hf]" in ds_buf.getvalue()
    assert "rate limit [/]" in ds_buf.getvalue()

    # 4. probe.preflight_model_check redacts secret URL in 500 body when display_url is masked.
    def mock_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500, text="upstream http://secret-upstream.internal:8000/v1 failed [/] [bad"
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(mock_500), **kw),
    )
    probe_buf = StringIO()
    probe_console = Console(file=probe_buf, width=120, no_color=True)
    with pytest.raises(SystemExit) as probe_exc:
        probe.preflight_model_check(
            probe_console,
            "http://secret.internal:8000",
            "model[/]",
            None,
            display_url="http://***:8000",
        )
    assert probe_exc.value.code == 3
    assert "[/]" in probe_buf.getvalue()
    assert "secret-upstream.internal" not in probe_buf.getvalue()

    # 5. model_probe._detect_model redacts URL in non-JSON body when display_url is masked.
    def mock_html(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="login at http://sso.secret.internal:8443/auth [/]",
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(mock_html), **kw),
    )
    mp_buf = StringIO()
    mp_console = Console(file=mp_buf, width=160, no_color=True)
    with pytest.raises(SystemExit) as mp_exc:
        model_probe._detect_model(
            "http://secret.internal:8000",
            None,
            mp_console,
            display_url="http://***:8000",
        )
    assert mp_exc.value.code == 2
    assert "sso.secret.internal" not in mp_buf.getvalue()


@pytest.mark.asyncio
async def test_display_and_final_report_escape_dynamic_markup_and_preserve_title_padding() -> None:
    from dataclasses import replace

    from tool_eval_bench.domain.models import RunContext
    from tool_eval_bench.domain.scenarios import CapabilityScore, FailureKind
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

    tc01 = next(s for s in ALL_SCENARIOS if s.id == "TC-01")
    tc02 = next(s for s in ALL_SCENARIOS if s.id == "TC-02")
    sc_bracket = replace(tc01, title="Short [/] Title")
    sc_plain = replace(tc02, title="Plain Title")

    res_pass = ScenarioResult(
        scenario_id=sc_bracket.id,
        status=ScenarioStatus.PASS,
        points=2,
        summary="Passed with [/] and [bad token",
        duration_seconds=1.1,
    )
    res_plain = ScenarioResult(
        scenario_id=sc_plain.id,
        status=ScenarioStatus.PASS,
        points=2,
        summary="Plain summary",
        duration_seconds=1.1,
    )
    res_fail = ScenarioResult(
        scenario_id="TC-03[/]",
        status=ScenarioStatus.FAIL,
        points=0,
        summary="Failed [/] [bad output",
        tool_calls_made=["lookup([/])", "run([bad)"],
        expected_behavior="Call safe_tool([/]) [bad",
        duration_seconds=2.3,
    )
    res_infra = ScenarioResult(
        scenario_id="TC-04",
        status=ScenarioStatus.FAIL,
        points=0,
        summary="",
        note="Request timed out [/] [bad",
        failure_kind=FailureKind.TIMEOUT,
        duration_seconds=120.0,
    )

    summary = ModelScoreSummary(
        scenario_results=[res_pass, res_fail, res_infra],
        category_scores=[
            CategoryScore(
                category=Category.A,
                label="Direct [/] [bad",
                earned=2,
                max_points=4,
                percent=50.0,
                pass_count=1,
                fail_count=1,
            )
        ],
        capability_scores=[
            CapabilityScore(
                capability="policy",
                label="Policy [/] [bad",
                earned=2,
                max_points=4,
                percent=50.0,
                scenario_ids=["TC-01[/]", "TC-03[bad"],
            )
        ],
        final_score=50,
        total_points=2,
        max_points=4,
        rating="★★★ Adequate [/]",
        excluded_scenarios=["TC-04[/]"],
        completion_rate=66.7,
        worst_category="Direct [/] [bad",
        worst_category_percent=50,
        safety_warnings=["TC-03: leaked [/] [bad"],
    )
    run_ctx = RunContext(
        tool_version="0.1.0",
        git_sha=None,
        hostname="host",
        platform_info="linux",
        python_version="3.13",
        model="qwen[/][bad",
        backend="vllm[/]",
        base_url="http://***:8000/[/]",
        timeout_seconds=120.0,
        server_model_root="/models/[bad]/qwen[/]",
        engine_name="vLLM[/]",
        engine_version="0.8[bad",
        quantization="AWQ[/][bad",
    )

    buf = StringIO()
    console = Console(file=buf, width=160, no_color=True)
    disp = BenchmarkDisplay(
        model="qwen[/][bad",
        backend="vllm[/]",
        base_url="http://***:8000/[/]",
        scenarios=[sc_bracket, sc_plain],
        run_context=run_ctx,
    )
    disp.console = console

    # Alignment check: padding before escape keeps identical status column offset.
    line_bracket_buf = StringIO()
    line_plain_buf = StringIO()
    Console(file=line_bracket_buf, width=200, no_color=True).print(
        disp._format_result_line(sc_bracket, res_pass)
    )
    Console(file=line_plain_buf, width=200, no_color=True).print(
        disp._format_result_line(sc_plain, res_plain)
    )
    assert line_bracket_buf.getvalue().index("PASS") == line_plain_buf.getvalue().index("PASS")

    disp.start()
    await disp.on_scenario_start(sc_bracket, 0, 2)
    footer = disp._build_footer()
    assert "Short [/] Title" in footer.plain
    await disp.on_scenario_result(sc_bracket, res_pass, 0, 2)
    await disp.on_scenario_result(sc_plain, res_infra, 1, 2)
    disp.set_finished(summary)

    rendered = buf.getvalue()
    assert "qwen[/][bad" in rendered
    assert "vLLM[/] 0.8[bad" in rendered
    assert "AWQ[/][bad" in rendered
    assert "/models/[bad]/qwen[/]" in rendered
    assert "TC-03: leaked [/] [bad" in rendered


def test_plugin_lifecycle_and_spec_bench_redact_urls_on_interactive_console_and_escape_paths(
    monkeypatch, tmp_path
) -> None:
    from typing import Any
    from unittest.mock import AsyncMock

    import httpx
    import pytest

    from tool_eval_bench.cli import plugin_lifecycle, spec_bench
    from tool_eval_bench.runner.speculative import SpecDecodeSample

    db_path = str(tmp_path / "benchmarks.sqlite")
    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)

    # 1. Interactive Console in plugin_lifecycle redacts URLs and escapes benchmark_name / paths.
    plain_buf = StringIO()
    plain_console = Console(file=plain_buf, width=140, no_color=True)

    def fail_coro() -> Any:
        async def _inner() -> None:
            raise httpx.ConnectError(
                "failed connecting to http://secret-plugin.internal:8000/v1?key=sk-plugin [/] [bad"
            )

        return _inner()

    with pytest.raises(SystemExit) as exc_info:
        plugin_lifecycle.execute_plugin(plain_console, "GSM8K[/]", fail_coro, [])
    assert exc_info.value.code == 1
    out = plain_buf.getvalue()
    assert "GSM8K[/] error:" in out
    assert "secret-plugin.internal" not in out
    assert "sk-plugin" not in out
    assert "[/]" in out

    empty_buf = StringIO()
    empty_console = Console(file=empty_buf, width=140, no_color=True)
    assert plugin_lifecycle.execute_plugin(empty_console, "MMLU[/][bad", AsyncMock(), []) is None
    assert "No MMLU[/][bad results." in empty_buf.getvalue()

    fake_res = MagicMock(score=87.5, rating="★★★★ Good", details={"correct": 7, "total": 8})
    out_dir = tmp_path / "plugin[bold]out"
    fin_buf = StringIO()
    fin_console = Console(file=fin_buf, width=160, no_color=True)
    plugin_lifecycle.finalize_plugin_run(
        fin_console,
        mode="gsm8k",
        title="GSM8K",
        display_name="Qwen[/]",
        result=fake_res,
        config={"model": "qwen", "backend": "vllm", "base_url": "http://***:8000"},
        report_metrics=["- **Accuracy**: 87.5%"],
        report_lines=["ok"],
        output_dir=str(out_dir),
        label=None,
        run_context=None,
    )
    assert "plugin[bold]out" in fin_buf.getvalue().replace("\n", "")

    # 2. Interactive Console in spec_bench redacts URLs on exception and escapes prompt_type / paths.
    async def fail_spec(*_a: Any, **_kw: Any) -> list[SpecDecodeSample]:
        raise httpx.ConnectError(
            "spec failed at http://secret-spec.internal:8090/v1?api_key=sk-spec-secret [/] [bad"
        )

    monkeypatch.setattr("tool_eval_bench.runner.speculative.run_spec_bench", fail_spec)
    spec_err_buf = StringIO()
    spec_err_console = Console(file=spec_err_buf, width=160, no_color=True)
    with pytest.raises(SystemExit) as spec_exc:
        spec_bench.run_spec_bench(
            spec_err_console,
            "qwen",
            "Qwen[/]",
            "http://secret-spec.internal:8090",
            None,
            pp=128,
            tg=64,
            depths=[0],
            output_dir=str(tmp_path / "spec_err"),
        )
    assert spec_exc.value.code == 1
    spec_err_text = spec_err_buf.getvalue()
    assert "secret-spec.internal" not in spec_err_text
    assert "sk-spec-secret" not in spec_err_text
    assert "[/]" in spec_err_text

    async def ok_spec(*_a: Any, on_sample: Any = None, **_kw: Any) -> list[SpecDecodeSample]:
        s_ok = SpecDecodeSample(
            pp_tokens=128,
            tg_tokens=64,
            depth=0,
            ttft_ms=12.0,
            total_ms=500.0,
            pp_tps=900.0,
            tg_tps=120.0,
            acceptance_rate=0.75,
            acceptance_length=3.2,
            draft_tokens_delta=80,
            accepted_tokens_delta=60,
            num_drafts_delta=20,
            acceptance_source="response",
            prompt_type="code[/]",
        )
        s_err = SpecDecodeSample(
            depth=0,
            prompt_type="bad[p]",
            error="cell error from http://cell-secret.internal:8000/v1 [/]",
        )
        if on_sample is not None:
            await on_sample(s_ok, 0, 2)
            await on_sample(s_err, 1, 2)
        return [s_ok, s_err]

    monkeypatch.setattr("tool_eval_bench.runner.speculative.run_spec_bench", ok_spec)
    spec_ok_dir = tmp_path / "spec[bold]dir"
    spec_ok_buf = StringIO()
    spec_ok_console = Console(file=spec_ok_buf, width=160, no_color=True)
    samples = spec_bench.run_spec_bench(
        spec_ok_console,
        "qwen",
        "Qwen[/]",
        "http://localhost:8000",
        None,
        pp=128,
        tg=64,
        depths=[0],
        prompt_types=["code[/]", "bad[p]"],
        output_dir=str(spec_ok_dir),
    )
    assert len(samples) == 2
    spec_ok_text = spec_ok_buf.getvalue()
    assert "code[/]" in spec_ok_text
    assert "spec[bold]dir" in spec_ok_text.replace("\n", "")
    assert "cell-secret.internal" not in spec_ok_text


@pytest.mark.asyncio
async def test_benchmark_display_parallel_active_and_context_cleanup() -> None:
    display = BenchmarkDisplay(
        model="m",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=SCENARIOS[:3],
    )
    display.console = Console(file=StringIO(), width=120, no_color=True)

    with pytest.raises(RuntimeError, match="mid-run"):
        with display:
            await display.on_scenario_start(SCENARIOS[0], 1, 3)
            await display.on_scenario_start(SCENARIOS[1], 2, 3)
            assert (
                f"2 active: {SCENARIOS[0].id}, {SCENARIOS[1].id}" in display._build_footer().plain
            )
            await display.on_scenario_result(
                SCENARIOS[0],
                ScenarioResult(
                    scenario_id=SCENARIOS[0].id,
                    status=ScenarioStatus.PASS,
                    points=2,
                    summary="ok",
                ),
                1,
                3,
            )
            assert SCENARIOS[1].id in display._build_footer().plain
            assert "Waiting" not in display._build_footer().plain
            display.active_audits["TC-02"] = "TC-02 Audit · judge"
            raise RuntimeError("mid-run")

    assert display._live is None
    assert display.active_audits == {}
    assert display.active_scenarios == {}


def test_plugin_progress_escapes_braces_and_renders_synchronously() -> None:
    from tool_eval_bench.cli.plugin_progress import PluginProgressDisplay, truncate

    clipped = truncate('{"key": "val"} [bold]tag[/]')
    assert "{{" in clipped and "}}" in clipped

    buf = StringIO()
    console = Console(file=buf, width=120, no_color=True)
    with PluginProgressDisplay(console, total=2) as progress_ui:
        assert progress_ui._live._refresh_thread is None
        progress_ui.advance(1, 2, stats="  ✓ 1", detail=f"  [dim]{clipped}[/]")
        console.print(progress_ui._live.renderable)
        progress_ui.finish(completed=2, stats="  ✓ 2")
    rendered = buf.getvalue()
    assert '{"key": "val"}' in rendered
    assert "Complete" in rendered


# ---------------------------------------------------------------------------
# Infrastructure timeout formatting, advice, and bounds
# ---------------------------------------------------------------------------


def _timeout_res(
    *,
    kind: str | None = "timeout",
    status: ScenarioStatus = ScenarioStatus.FAIL,
    summary: str = "",
    latencies: list[float] | None = None,
    points: int = 0,
) -> ScenarioResult:
    return ScenarioResult(
        scenario_id="TC-88",
        status=status,
        points=points,
        summary=summary,
        failure_kind=kind,
        duration_seconds=271.3,
        ttft_ms=490.2,
        turn_count=1,
        turn_latencies_ms=latencies if latencies is not None else [151199.4],
    )


def test_infrastructure_result_line_formatting() -> None:
    from tool_eval_bench.domain.scenarios import FailureKind
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE

    scenario = next(s for s in ALL_SCENARIOS_WITH_HARDMODE if s.id == "TC-88")
    display = BenchmarkDisplay("m", "vllm", "http://x", scenarios=[scenario])

    def line(res: ScenarioResult) -> str:
        c = Console(record=True, width=200)
        c.print(display._format_result_line(scenario, res))
        return c.export_text()

    for kind, label in (
        (FailureKind.TIMEOUT, "TIMEOUT"),
        (FailureKind.CONNECTION_ERROR, "NO CONN"),
        (FailureKind.SERVER_ERROR, "SERVER"),
    ):
        txt = line(_timeout_res(kind=kind))
        assert (
            label in txt
            and "FAIL" not in txt
            and "0/2" not in txt
            and "–/2" in txt
            and "excluded from scoring" in txt
        )

    fail_txt = line(
        _timeout_res(
            kind=FailureKind.MISSING_STEP, summary="Returned extra text.", latencies=[286.5]
        )
    )
    assert "FAIL" in fail_txt and "0/2" in fail_txt and "Returned extra text." in fail_txt
    pass_txt = line(
        _timeout_res(kind=None, status=ScenarioStatus.PASS, points=2, summary="Did the thing.")
    )
    assert "PASS" in pass_txt and "2/2" in pass_txt


@pytest.mark.parametrize(
    ("result", "redact_held_out", "expected_tokens", "forbidden_tokens"),
    [
        pytest.param(
            _timeout_res(kind="timeout"),
            False,
            ("TIMEOUT", "(–/2)", "excluded from scoring (request timed out)"),
            ("FAIL", "(0/2)"),
            id="timeout",
        ),
        pytest.param(
            _timeout_res(kind="connection_error"),
            False,
            ("NO CONN", "(–/2)", "excluded from scoring (connection failed)"),
            ("FAIL", "(0/2)"),
            id="connection-error",
        ),
        pytest.param(
            _timeout_res(kind="server_error"),
            False,
            ("SERVER", "(–/2)", "excluded from scoring (server error)"),
            ("FAIL", "(0/2)"),
            id="server-error",
        ),
        pytest.param(
            _timeout_res(kind="timeout", summary="SECRET_HELD_OUT_INFRA"),
            True,
            ("TIMEOUT", "(–/2)", "held out"),
            ("FAIL", "(0/2)", "SECRET_HELD_OUT_INFRA"),
            id="held-out-infra",
        ),
        pytest.param(
            _timeout_res(kind=None, status=ScenarioStatus.PASS, points=2, summary="ok"),
            False,
            ("PASS", "(2/2)", "ok"),
            ("(–/2)",),
            id="normal-pass",
        ),
        pytest.param(
            _timeout_res(kind="missing_step", status=ScenarioStatus.FAIL, points=0, summary="bad"),
            False,
            ("FAIL", "(0/2)", "bad"),
            ("(–/2)",),
            id="normal-fail",
        ),
    ],
)
def test_plain_verdict_formats_infrastructure_failures_and_edge_cases(
    result: ScenarioResult,
    redact_held_out: bool,
    expected_tokens: tuple[str, ...],
    forbidden_tokens: tuple[str, ...],
) -> None:
    from types import SimpleNamespace

    from tool_eval_bench.cli.scored_runners import _plain_verdict

    rendered = _plain_verdict(result, redact_held_out=redact_held_out)
    for token in expected_tokens:
        assert token in rendered
    for token in forbidden_tokens:
        assert token not in rendered

    fallback_infra = SimpleNamespace(
        status=ScenarioStatus.FAIL,
        points=0,
        summary="",
        failure_kind="unknown_infra_kind",
        is_infrastructure_failure=True,
        turn_budget_exceeded=False,
    )
    fallback_out = _plain_verdict(fallback_infra)  # type: ignore[arg-type]
    assert "INFRA" in fallback_out and "(–/2)" in fallback_out
    assert "excluded from scoring (infrastructure failure)" in fallback_out

    unknown_status = SimpleNamespace(
        status="mystery",
        points=0,
        summary="odd",
        failure_kind=None,
        is_infrastructure_failure=False,
        turn_budget_exceeded=False,
    )
    unknown_out = _plain_verdict(unknown_status)  # type: ignore[arg-type]
    assert unknown_out.startswith("?  (0/2)") and "odd" in unknown_out


def test_infrastructure_note_and_timeout_advice() -> None:
    from tool_eval_bench.cli.timeout_advice import (
        infrastructure_note,
        suggested_timeout,
        timeout_advice,
    )
    from tool_eval_bench.domain.scenarios import FailureKind, ModelScoreSummary

    def summary(results: list[ScenarioResult]) -> ModelScoreSummary:
        return ModelScoreSummary(
            scenario_results=results,
            category_scores=[],
            final_score=0,
            total_points=0,
            max_points=0,
            rating="★ Poor",
            excluded_scenarios=[r.scenario_id for r in results if r.is_infrastructure_failure],
        )

    assert infrastructure_note(_timeout_res()) == "excluded from scoring (request timed out)"
    assert infrastructure_note(_timeout_res(summary="Server said no.")) == "Server said no."
    assert "excluded from scoring" in infrastructure_note(_timeout_res(kind="something_new"))

    assert (
        timeout_advice(
            summary([_timeout_res(kind=None, status=ScenarioStatus.PASS, points=2, summary="ok")]),
            timeout_seconds=120,
        )
        == []
    )
    assert (
        timeout_advice(
            summary([_timeout_res(kind=FailureKind.CONNECTION_ERROR)]), timeout_seconds=120
        )
        == []
    )

    one = " ".join(timeout_advice(summary([_timeout_res()]), timeout_seconds=120))
    for substr in (
        "151s",
        "currently 120",
        "--timeout 420",
        "--no-think",
        "max_tokens",
        "Every turn is streamed",
        "gap between tokens",
    ):
        assert substr in one

    assert "higher --timeout" in " ".join(
        timeout_advice(summary([_timeout_res()]), timeout_seconds=None)
    )
    no_lat = " ".join(timeout_advice(summary([_timeout_res(latencies=[])]), timeout_seconds=120))
    assert no_lat and "--timeout" in no_lat
    assert "2 scenario(s) timed out" in " ".join(
        timeout_advice(summary([_timeout_res(), _timeout_res()]), timeout_seconds=120)
    )

    assert suggested_timeout(151_199, 120) >= 151 * 2
    assert suggested_timeout(151_199, 120) % 60 == 0
    assert suggested_timeout(1_000, 600) >= 600


@pytest.mark.asyncio
@pytest.mark.parametrize("redact", [True, False])
async def test_live_display_withholds_held_out_titles_and_summaries(redact: bool) -> None:
    from dataclasses import replace

    held = replace(SCENARIOS[0], title="SECRET_TITLE_XYZ", held_out=True)
    display = BenchmarkDisplay("m", "vllm", "http://x", scenarios=[held], redact_held_out=redact)
    display.console = Console(record=True, width=200)
    await display.on_scenario_start(held, 0, 1)
    footer = display._build_footer().plain
    await display.on_scenario_result(
        held, ScenarioResult(held.id, ScenarioStatus.FAIL, 0, "SECRET_SUMMARY_ABC"), 0, 1
    )
    shown = footer + display.console.export_text()
    display.stop()
    for secret in ("SECRET_TITLE_XYZ", "SECRET_SUMMARY_ABC"):
        assert (secret in shown) is not redact
    assert ("held out" in shown) is redact and held.id in shown


def test_final_panel_annotates_parallel_load() -> None:
    from dataclasses import replace

    solo = _make_summary(median_turn_ms=2500.0)
    solo_out = _render_cli(_print_final_panel, "test-model", solo, elapsed=12.0)
    assert "(median turn: 2.5s)" in solo_out
    assert "--parallel" not in solo_out

    par_out = _render_cli(_print_final_panel, "test-model", replace(solo, parallel=4), elapsed=12.0)
    assert "(median turn: 2.5s, --parallel 4 load)" in par_out


@pytest.mark.asyncio
async def test_display_phase_concurrent_audits_and_footer_guards() -> None:
    from tool_eval_bench.cli.display import DisplayPhase

    display = BenchmarkDisplay(
        model="m",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[],
    )
    display.console = Console(file=StringIO(), width=120, no_color=True)
    assert display._phase is DisplayPhase.IDLE
    assert "Complete" not in display._build_footer().plain

    # Dirty transient state is cleared on start().
    display.active_scenarios["STALE"] = None
    display.active_audits["STALE"] = "STALE Audit · judge"
    display._audit_heading_printed = True
    display._warned_unparsed_tool_call = True
    display.rate_limit = MagicMock(retries=3, pacing_seconds=1.0, total_wait_seconds=4.0)

    display.scenarios = SCENARIOS[:2]
    with display:
        assert display._phase is DisplayPhase.RUNNING
        assert display.active_scenarios == {} and display.active_audits == {}
        assert display._audit_heading_printed is False
        assert display._warned_unparsed_tool_call is False
        assert display.rate_limit is None

        audit_res_1 = ScenarioResult(
            SCENARIOS[0].id,
            ScenarioStatus.PASS,
            2,
            "ok",
            decision_audit={"model": "judge", "status": "pending", "request_started": True},
        )
        audit_res_2 = ScenarioResult(
            SCENARIOS[1].id,
            ScenarioStatus.PASS,
            2,
            "ok",
            decision_audit={"model": "judge", "status": "pending", "request_started": True},
        )
        await display.on_scenario_audit(SCENARIOS[0], audit_res_1, "started")
        await display.on_scenario_audit(SCENARIOS[1], audit_res_2, "started")
        assert set(display.active_audits) == {SCENARIOS[0].id, SCENARIOS[1].id}
        assert (
            f"2 audits active: {SCENARIOS[0].id}, {SCENARIOS[1].id}"
            in display._build_footer().plain
        )
        assert "Complete" not in display._build_footer().plain

        audit_res_1.decision_audit = {
            "model": "judge",
            "status": "completed",
            "request_started": True,
            "choice": "ok",
            "probabilities": {"ok": 0.9},
            "disagreement": False,
        }
        await display.on_scenario_audit(SCENARIOS[0], audit_res_1, "completed")
        assert list(display.active_audits) == [SCENARIOS[1].id]
        assert SCENARIOS[1].id in display._build_footer().plain

        # Even if results match total, live audit prevents Complete footer.
        display.results = {SCENARIOS[0].id: audit_res_1, SCENARIOS[1].id: audit_res_2}
        assert "Complete" not in display._build_footer().plain

        display.set_finished(_make_summary(num_results=2))
        assert display._phase is DisplayPhase.FINISHED

    # __exit__ calling stop() must preserve FINISHED; plain stop() transitions RUNNING -> STOPPED.
    assert display._phase is DisplayPhase.FINISHED
    display.start()
    assert display._phase is DisplayPhase.RUNNING
    display.stop()
    assert display._phase is DisplayPhase.STOPPED


@pytest.mark.parametrize(
    ("audit", "expected"),
    [
        ({"status": "completed", "disagreement": False}, "agrees"),
        ({"status": "completed", "disagreement": True}, "disagrees"),
        ({"status": "abstained"}, "abstained"),
        ({"status": "unavailable"}, "unavailable"),
        ({"status": "completed"}, "unavailable"),
        ({"status": "completed", "disagreement": None}, "unavailable"),
        ({"status": "completed", "disagreement": "true"}, "unavailable"),
        ({"status": "completed", "disagreement": 1}, "unavailable"),
        ({"status": "pending", "disagreement": False}, "unavailable"),
        ({"disagreement": False}, "unavailable"),
    ],
)
def test_audit_verdict_requires_completed_bool_disagreement(
    audit: dict[str, object], expected: str
) -> None:
    from tool_eval_bench.cli.display import _audit_verdict

    assert _audit_verdict(audit) == expected


def test_graded_outcome_counts_and_final_panel_separate_excluded_infra_failures() -> None:
    from tool_eval_bench.domain.scenarios import (
        FailureKind,
        GradedOutcomeCounts,
        count_graded_outcomes,
    )

    results = [
        ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok"),
        ScenarioResult(
            "TC-02",
            ScenarioStatus.PARTIAL,
            1,
            "partial before timeout",
            failure_kind=FailureKind.TIMEOUT,
        ),
        ScenarioResult(
            "TC-03",
            ScenarioStatus.FAIL,
            0,
            "wrong tool",
            failure_kind=FailureKind.WRONG_TOOL,
        ),
        ScenarioResult(
            "TC-04",
            ScenarioStatus.FAIL,
            0,
            "timed out",
            failure_kind=FailureKind.TIMEOUT,
        ),
        ScenarioResult(
            "TC-05",
            ScenarioStatus.FAIL,
            0,
            "502 bad gateway",
            failure_kind=FailureKind.SERVER_ERROR,
        ),
    ]
    assert count_graded_outcomes(results) == GradedOutcomeCounts(
        passed=1, partial=1, failed=1, excluded=2
    )
    assert count_graded_outcomes(results).graded == 3
    assert count_graded_outcomes(results).total == 5
    # Dict-level counting matches ScenarioResult counting and ignores non-mapping items.
    dict_items = [*(r.to_dict() for r in results), "bad-entry", {"status": "unknown"}]
    assert count_graded_outcomes(dict_items) == GradedOutcomeCounts(
        passed=1, partial=1, failed=1, excluded=2
    )

    summary = ModelScoreSummary(
        scenario_results=results,
        category_scores=[CategoryScore(Category.A, "A Tool Selection", 3, 6, 50.0)],
        final_score=50,
        total_points=3,
        max_points=6,
        rating="★★ Weak",
        excluded_scenarios=["TC-04", "TC-05"],
        completion_rate=60.0,
    )
    out = _render_cli(_print_final_panel, "test-model", summary, elapsed=12.0)
    assert "1 passed" in out
    assert "1 partial" in out
    assert "1 failed" in out
    assert "3 failed" not in out
    assert "2 excluded" in out

    # All-infrastructure-failure run reports 0 failed and N excluded, not N failed.
    all_infra = ModelScoreSummary(
        scenario_results=[
            ScenarioResult(
                "TC-01",
                ScenarioStatus.FAIL,
                0,
                "connection refused",
                failure_kind=FailureKind.CONNECTION_ERROR,
            ),
        ],
        category_scores=[],
        final_score=None,
        total_points=0,
        max_points=0,
        rating="Withheld",
        excluded_scenarios=["TC-01"],
        completion_rate=0.0,
    )
    withheld_out = _render_cli(_print_final_panel, "test-model", all_infra, elapsed=5.0)
    assert "0 failed" in withheld_out
    assert "1 excluded" in withheld_out
    assert "1 failed" not in withheld_out
