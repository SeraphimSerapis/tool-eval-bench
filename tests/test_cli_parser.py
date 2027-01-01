"""Tests for the subcommand-to-legacy compatibility parser."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console

from tests.conftest import utf8_subprocess_env
from tool_eval_bench.cli.bench import _make_parser
from tool_eval_bench.cli.parser import KNOWN_COMMANDS, parse_cli_args, translate_argv
from tool_eval_bench.cli.plugin_lifecycle import finalize_plugin_run as _finalize_plugin_run
from tool_eval_bench.cli.plugin_runners import run_selected_plugins
from tool_eval_bench.schema import COMMANDS_SCHEMA, get_schema


@pytest.mark.parametrize(
    "subcmd,legacy",
    [
        (["run", "--short", "--model", "m"], ["--short", "--model", "m"]),
        (["probe", "--base-url", "http://host"], ["--probe", "--base-url", "http://host"]),
        (["bench", "--perf-only"], ["--perf-only"]),
        (["spec-live", "--spec-live-interval", "2"], ["--spec-live", "--spec-live-interval", "2"]),
        (["history"], ["--history"]),
        (["leaderboard"], ["--leaderboard"]),
        (["resume", "run-123", "--json"], ["--resume=run-123", "--json"]),
        (["serve", "--serve-port", "9090"], ["--serve", "--serve-port", "9090"]),
    ],
)
def test_simple_subcommands_and_translation(subcmd, legacy):
    assert translate_argv(subcmd) == legacy


def test_parser_translation_plugins_compare_export_schema_and_flags(capsys):
    assert translate_argv(["--short", "--model", "m"]) == ["--short", "--model", "m"]
    assert translate_argv(["compare-report", "a.md", "b.md", "-o", "out.html"]) == [
        "compare-report",
        "a.md",
        "b.md",
        "-o",
        "out.html",
    ]
    assert translate_argv(["resume", "--json", "--", "run-9"]) == ["--resume=run-9", "--json"]

    for argv, flag, shots, limit in (
        (["plugin", "gsm8k", "--shots", "3", "--limit", "20"], "gsm8k_only", 3, 20),
        (["plugin", "mmlu", "--shots", "2", "--limit", "10"], "mmlu_only", 2, 10),
        (["plugin", "mmlu-pro", "--shots", "3", "--limit", "10"], "mmlu_pro_only", 3, 10),
        (["plugin", "ifeval", "--limit", "5"], "ifeval_only", None, 5),
    ):
        a = parse_cli_args(_make_parser, argv)[1]
        assert (
            getattr(a, flag) is True and getattr(a, f"{flag.removesuffix('_only')}_limit") == limit
        )
        if shots is not None:
            assert getattr(a, f"{flag.removesuffix('_only')}_shots") == shots

    mpro = parse_cli_args(
        _make_parser,
        [
            "plugin",
            "mmlu-pro",
            "--dataset",
            "clean",
            "--shots",
            "3",
            "--limit",
            "10",
            "--subjects",
            "math,computer science",
        ],
    )[1]
    assert (
        mpro.mmlu_pro_only,
        mpro.mmlu_pro_dataset,
        mpro.mmlu_pro_shots,
        mpro.mmlu_pro_limit,
        mpro.mmlu_pro_subjects,
    ) == (True, "clean", 3, 10, "math,computer science")
    assert parse_cli_args(_make_parser, ["plugin", "mmlu-pro"])[1].mmlu_pro_dataset == "original"

    pa = parse_cli_args(
        _make_parser,
        ["plugin", "gsm8k", "--limit", "5", "--model", "m", "--json", "--parallel", "2"],
    )[1]
    assert (pa.gsm8k_only, pa.gsm8k_limit, pa.model, pa.json, pa.parallel) == (
        True,
        5,
        "m",
        True,
        2,
    )

    tok = parse_cli_args(
        _make_parser, ["bench", "--perf-only", "--tokenizer", "/models/tokenizer.json"]
    )[1]
    assert (tok.perf_only, tok.tokenizer) == (True, "/models/tokenizer.json")
    for argv, dest in (
        (["bench", "--perf"], "perf"),
        (["bench", "--perf-only"], "perf_only"),
        (["spec-live"], "spec_live"),
    ):
        assert getattr(parse_cli_args(_make_parser, argv)[1], dest) is True

    assert parse_cli_args(_make_parser, ["compare", "run-a", "run-b"])[1].compare == [
        "run-a",
        "run-b",
    ]
    ca = parse_cli_args(
        _make_parser,
        ["compare", "--report", "a.md", "b.md", "--output", "out.html", "--kind", "summary"],
    )[1]
    assert (ca.command, ca.report_a, ca.report_b, ca.output, ca.kind) == (
        "compare-report",
        "a.md",
        "b.md",
        "out.html",
        "summary",
    )
    ea = parse_cli_args(_make_parser, ["export", "--format", "csv", "--output", "runs.csv"])[1]
    assert (ea.export, ea.export_output) == ("csv", "runs.csv")

    for noop in ("--llm-judge", "--experimental-async", "--perf-legacy", "--perf-legacy-only"):
        with pytest.raises(SystemExit):
            parse_cli_args(_make_parser, [noop])

    for argv, b_f, o_f in (
        (["--decision-bench"], True, False),
        (["--decision-bench-only"], False, True),
        (["bench", "--decision-bench"], True, False),
    ):
        da = parse_cli_args(_make_parser, argv)[1]
        assert (
            (da.decision_bench, da.decision_bench_only) == (b_f, o_f)
            and not hasattr(da, "decision")
            and not hasattr(da, "decision_only")
        )

    for fl, msg in (
        ("--decision", "ambiguous option: --decision could match"),
        ("--decision-only", "unrecognized arguments: --decision-only"),
    ):
        with pytest.raises(SystemExit) as ex:
            parse_cli_args(_make_parser, [fl])
        assert ex.value.code == 2 and msg in capsys.readouterr().err

    sch = get_schema()
    assert (
        sch["schema_version"] == "16"
        and sch["commands"] is COMMANDS_SCHEMA
        and set(COMMANDS_SCHEMA) == KNOWN_COMMANDS
    )

    pr = parse_cli_args(
        _make_parser,
        [
            "probe",
            "--check-tools",
            "--check-template",
            "--tokenizer",
            "/models/tokenizer.json",
            "--base-url",
            "http://host:8000",
        ],
    )[1]
    assert (pr.probe, pr.check_tools, pr.check_template, pr.tokenizer, pr.base_url) == (
        True,
        True,
        True,
        "/models/tokenizer.json",
        "http://host:8000",
    )

    assert (
        parse_cli_args(_make_parser, ["run", "--label", "tonyd2wild tool hardening 646c55f"])[
            1
        ].label
        == "tonyd2wild tool hardening 646c55f"
    )
    assert parse_cli_args(_make_parser, ["run"])[1].label is None
    assert (
        parse_cli_args(_make_parser, ["plugin", "gsm8k", "--label", "my tag"])[1].label == "my tag"
    )


def test_plugin_lifecycle_help_subprocess_finalization_and_serve_port(
    monkeypatch, capsys, tmp_path
):
    from tool_eval_bench.cli import dispatch, helpers
    from tool_eval_bench.cli.legacy_parser import _make_parser as make_flat_parser
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.cli.parser import _command_help
    from tool_eval_bench.domain.models import RunContext
    from tool_eval_bench.domain.scenarios import Category

    calls = []
    args1 = parse_cli_args(_make_parser, ["--gsm8k", "--ifeval"])[1]
    stopped1 = run_selected_plugins(
        Console(),
        "model",
        "display",
        "http://server",
        None,
        args1,
        runners={
            n: (lambda _n=n: lambda *_a, **_kw: calls.append(_n))()
            for n in ("gsm8k", "mmlu", "ifeval")
        },
        extra_params=None,
        output_dir=None,
        run_context=None,
    )
    assert (calls, stopped1) == (["gsm8k", "ifeval"], False)

    calls.clear()
    args2 = parse_cli_args(_make_parser, ["plugin", "mmlu", "--limit", "1"])[1]
    stopped2 = run_selected_plugins(
        Console(),
        "model",
        "display",
        "http://server",
        None,
        args2,
        runners={n: (lambda *_a, **_kw: calls.append("mmlu")) for n in ("gsm8k", "mmlu", "ifeval")},
        extra_params=None,
        output_dir=None,
        run_context=None,
    )
    assert (calls, stopped2) == (["mmlu"], True)

    for cmd, inc, exc in (
        ("run", "--short", "--perf-only"),
        ("probe", "--base-url", "--short"),
        ("bench", "--perf-only", "--dry-run"),
        ("matrix", "--temperatures", "--perf-only"),
        ("spec-live", "--metrics-url", "--short"),
        ("plugin", "--shots", "--perf-only"),
        ("compare", "--report", "--perf-only"),
        ("history", "List recent runs", "--base-url"),
        ("leaderboard", "model leaderboard", "--base-url"),
        ("export", "--format", "--base-url"),
        ("resume", "run_id", "--perf-only"),
        ("serve", "--serve-port", "--short"),
    ):
        ht = _command_help(cmd).format_help()
        # Three sampling flags (--effort/--effort-target/--max-tokens) brought `bench` help to 288 lines (vs 500+ flat).
        assert inc in ht and exc not in ht and len(ht.splitlines()) < 300

    for cmd, flags in (
        ("run", ["--fail-on-safety", "--scenario-pack", "--pack-only"]),
        ("probe", ["--check-tools", "--check-template", "--tokenizer"]),
        ("bench", ["--fail-on-safety", "--scenario-pack", "--pack-only", "--tokenizer"]),
        ("resume", ["--fail-on-safety", "--scenario-pack", "--pack-only"]),
    ):
        t = _command_help(cmd).format_help()
        assert all(f in t for f in flags)
    assert "--fail-on-safety" not in _command_help("plugin").format_help()
    assert f"Letters A–P map to the {len(list(Category))} benchmark categories" in " ".join(
        make_flat_parser().format_help().split()
    )

    v = subprocess.run(
        [sys.executable, "-m", "tool_eval_bench.cli.bench", "--version"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=utf8_subprocess_env(),
    )  # noqa: S603
    assert v.returncode == 0 and v.stdout.startswith("tool-eval-bench ")

    sub_dry = subprocess.run(
        [
            sys.executable,
            "-m",
            "tool_eval_bench.cli.bench",
            "run",
            "--dry-run",
            "--short",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=utf8_subprocess_env(),
    )  # noqa: S603
    payload = json.loads(sub_dry.stdout)
    assert payload["total_scenarios"] == 15
    with monkeypatch.context() as mp:
        mp.setattr(helpers, "load_dotenv_file", lambda: None)
        mp.setattr(sys, "argv", ["tool-eval-bench", "--dry-run", "--short", "--json"])
        with pytest.raises(SystemExit) as ex:
            dispatch.main()
        assert ex.value.code == 0 and json.loads(capsys.readouterr().out) == payload

    persisted = []
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", persisted.append)
    monkeypatch.setattr(
        "tool_eval_bench.application.mode_runs.with_config_fingerprint",
        lambda c, *_: {**c, "config_fingerprint": "fingerprint"},
    )
    res_ns = SimpleNamespace(score=75.0, rating="Good", details={"total": 4, "correct": 3})
    for mode, title, metrics in (
        ("gsm8k", "GSM8K", ["- **Accuracy**: **75.0%**"]),
        ("mmlu", "MMLU", ["- **Accuracy**: **75.0%**"]),
        ("mmlu-pro", "MMLU-Pro", ["- **Accuracy**: **75.0%**"]),
        (
            "ifeval",
            "IFEval",
            ["- **Prompt Accuracy**: **75.0%**", "- **Instruction Accuracy**: **80.0%**"],
        ),
    ):
        persisted.clear()
        con = Console(record=True, width=400)
        rid = _finalize_plugin_run(
            con,
            mode=mode,
            title=title,
            display_name="Display Model",
            result=res_ns,
            config={"model": "model", "mode": mode},
            report_metrics=metrics,
            report_lines=["plugin-specific report"],
            output_dir=str(tmp_path),
            label=None,
            run_context=None,
        )
        reps = list(tmp_path.rglob(f"{rid}.md"))
        assert len(reps) == 1 and f"Report saved to {reps[0]}" in con.export_text()
        txt = reps[0].read_text(encoding="utf-8")
        assert (
            f"# {title} Benchmark — Display Model" in txt
            and all(m in txt for m in metrics)
            and "plugin-specific report" in txt
        )
        assert (
            persisted[0]["run_type"],
            persisted[0]["run_id"],
            persisted[0]["config"]["config_fingerprint"],
            persisted[0]["scores"]["accuracy"],
        ) == (mode, rid, "fingerprint", 75.0)

    persisted.clear()
    label = "aiden-sparkrun aiden-3.75-sparkrun toolargs no proxy 229a985"
    slug = "aiden-sparkrun-aiden-3.75-sparkrun-toolargs-no-proxy-229a985"
    ctx = RunContext(
        tool_version="2.5.0",
        git_sha="abc123",
        hostname="h",
        platform_info="p",
        python_version="3.12",
        model="model",
        backend="vllm",
        base_url="http://***:8000",
        label=label,
    )
    rid_l = _finalize_plugin_run(
        Console(record=True),
        mode="gsm8k",
        title="GSM8K",
        display_name="Display Model",
        result=res_ns,
        config={"model": "model", "mode": "gsm8k"},
        report_metrics=["- **Accuracy**: **75.0%**"],
        report_lines=["plugin-specific report"],
        output_dir=str(tmp_path),
        label=label,
        run_context=ctx,
    )
    reps_l = list(tmp_path.rglob(f"{rid_l}--{slug}.md"))
    assert (
        len(reps_l) == 1
        and f"- **Label**: <code>{label}</code>" in reps_l[0].read_text(encoding="utf-8")
        and persisted[0]["metadata"]["label"] == label
    )

    for bad_p in ("-1", "70000", "http"):
        with pytest.raises(SystemExit):
            make_parser().parse_args(["--serve", "--serve-port", bad_p])
    assert make_parser().parse_args(["--serve", "--serve-port", "65535"]).serve_port == 65535
    assert (
        make_parser().parse_args(["--serve"]).serve_port is None
        and make_parser().parse_args(["--serve", "--serve-port", "0"]).serve_port == 0
    )


def test_subcommand_positionals_dash_ids_per_plugin_and_compare_validation(capsys):
    for argv, exp in (
        (["resume", "--json", "run-9"], {"resume": "run-9", "json": True}),
        (["resume", "run-9", "--json"], {"resume": "run-9", "json": True}),
        (["resume", "--label", "r-1", "r-1"], {"resume": "r-1", "label": "r-1"}),
        (["resume", "--label", "lab", "r-2"], {"resume": "r-2", "label": "lab"}),
        (["resume", "--header", "A=1", "run-9"], {"resume": "run-9", "header": ["A=1"]}),
        (["resume", "--", "run-9"], {"resume": "run-9", "json": False}),
        (["resume", "--json", "--", "run-9"], {"resume": "run-9", "json": True}),
        (
            ["plugin", "--base-url", "http://x", "gsm8k", "--limit", "5"],
            {"gsm8k_only": True, "base_url": "http://x", "gsm8k_limit": 5},
        ),
        (
            ["plugin", "--limit", "5", "--model", "m", "mmlu"],
            {"mmlu_only": True, "model": "m", "mmlu_limit": 5},
        ),
    ):
        a = parse_cli_args(_make_parser, argv)[1]
        assert all(getattr(a, k) == v for k, v in exp.items())

    for argv in (["resume", "--", "-abc"], ["resume", "--json", "--", "-abc"], ["--resume=-abc"]):
        assert parse_cli_args(_make_parser, argv)[1].resume == "-abc"
    with pytest.raises(SystemExit) as e_dash:
        parse_cli_args(_make_parser, ["resume", "-abc"])
    assert e_dash.value.code == 2 and "run_id" in capsys.readouterr().err

    for argv, exp_d in (
        (["delete", "--", "-abc"], ["-abc"]),
        (["delete", "--yes", "--", "-abc", "run-2"], ["-abc", "run-2"]),
        (["delete", "--yes", "--", "-abc", "-xyz"], ["-abc", "-xyz"]),
        (["--delete=-abc", "--delete=-xyz", "--yes"], ["-abc", "-xyz"]),
    ):
        da = parse_cli_args(_make_parser, argv)[1]
        assert da.delete == exp_d and da.yes is ("--yes" in argv)

    for argv, missing in (
        (["resume", "--json"], "run_id"),
        (["resume", "--label", "only-a-label"], "run_id"),
        (["plugin", "--base-url", "http://x"], "benchmark"),
    ):
        with pytest.raises(SystemExit) as e_m:
            parse_cli_args(_make_parser, argv)
        assert (
            e_m.value.code == 2
            and f"the following arguments are required: {missing}" in capsys.readouterr().err
        )

    for argv, msg in (
        (["plugin", "ifeval", "--shots", "2"], "--shots is not supported by the IFEval plugin"),
        (["plugin", "needle", "--shots", "2"], "--shots is not supported by the needle plugin"),
        (["plugin", "decision", "--shots", "2"], "--shots is not supported by the decision plugin"),
        (
            ["plugin", "toolscale", "--shots", "2"],
            "--shots is not supported by the toolscale plugin",
        ),
        (
            ["plugin", "needle", "--limit", "5"],
            "--limit is not supported by the needle plugin; use --lengths/--depths",
        ),
        (["plugin", "decision", "--limit", "5"], "--limit is not supported by the decision plugin"),
        (["plugin", "mmlu", "--shuffle"], "--shuffle is only supported by the GSM8K plugin"),
        (
            ["plugin", "mmlu-pro", "--shuffle"],
            "--shuffle is only supported by the GSM8K plugin",
        ),
        (
            ["plugin", "gsm8k", "--subjects", "stem"],
            "--subjects is only supported by the MMLU and MMLU-Pro plugins",
        ),
        (
            ["plugin", "gsm8k", "--dataset", "clean"],
            "--dataset is only supported by the mmlu-pro plugin",
        ),
        (
            ["plugin", "mmlu", "--dataset", "clean"],
            "--dataset is only supported by the mmlu-pro plugin",
        ),
        (
            ["--mmlu-pro-dataset", "invalid"],
            "invalid choice: 'invalid'",
        ),
        (
            ["plugin", "mmlu-pro", "--dataset", "invalid"],
            "invalid choice: 'invalid'",
        ),
        (["plugin", "gsm8k", "--depths", "3"], "--depths is only supported by the needle plugin"),
        (["plugin", "mmlu", "--lengths", "4"], "--lengths is only supported by the needle plugin"),
        (
            ["plugin", "gsm8k", "--counts", "4,8"],
            "--counts is only supported by the toolscale plugin",
        ),
        (
            ["plugin", "ifeval", "--catalog", "cat.yaml"],
            "--catalog is only supported by the toolscale plugin",
        ),
        (
            ["compare", "a", "b", "--report", "--retest-diffs", "-o", "out.html"],
            "--retest-diffs cannot be combined with --report",
        ),
        (["compare", "a", "b", "--output", "out.html"], "--output requires --report"),
        (["compare", "a", "b", "--kind", "summary"], "--kind requires --report"),
        (["compare", "a", "b", "--report"], "--output is required with --report"),
        (["compare", "a", "b", "--trials", "3"], "--trials requires --retest-diffs"),
        (["compare", "a", "b", "--base-url", "http://x"], "--base-url requires --retest-diffs"),
        (["compare", "a", "b", "--redact-url"], "--redact-url requires --retest-diffs"),
    ):
        with pytest.raises(SystemExit) as e_p:
            parse_cli_args(_make_parser, argv)
        assert e_p.value.code == 2 and msg in capsys.readouterr().err

    assert translate_argv(
        [
            "compare",
            "run-a",
            "run-b",
            "--retest-diffs",
            "--trials",
            "3",
            "--base-url",
            "http://shared/v1",
            "--base-url-a",
            "http://a/v1",
            "--base-url-b",
            "http://b/v1",
            "--api-key",
            "k-shared",
            "--api-key-a",
            "k-a",
            "--api-key-b",
            "k-b",
            "--backend",
            "vllm",
            "--scenario-pack",
            "pack1",
            "--scenario-pack",
            "pack2",
            "--output-dir",
            "out_runs",
            "--redact-url",
        ]
    ) == [
        "--compare",
        "run-a",
        "run-b",
        "--retest-diffs",
        "--trials=3",
        "--base-url=http://shared/v1",
        "--base-url-a=http://a/v1",
        "--base-url-b=http://b/v1",
        "--api-key=k-shared",
        "--api-key-a=k-a",
        "--api-key-b=k-b",
        "--backend=vllm",
        "--scenario-pack=pack1",
        "--scenario-pack=pack2",
        "--output-dir=out_runs",
        "--redact-url",
    ]


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--trials", "0"],
        ["--trials", "-1"],
        ["--timeout", "0"],
        ["--timeout", "-1"],
        ["--timeout", "nan"],
        ["--timeout", "inf"],
        ["--temperature", "-0.1"],
        ["--temperature", "nan"],
        ["--temperature", "inf"],
        ["--top-p", "0"],
        ["--top-p", "1.2"],
        ["--top-p", "nan"],
        ["--top-p", "inf"],
        ["--min-p", "-0.1"],
        ["--min-p", "1.1"],
        ["--min-p", "nan"],
        ["--min-p", "inf"],
        ["--repeat-penalty", "0"],
        ["--repeat-penalty", "nan"],
        ["--repeat-penalty", "inf"],
        ["--baseline-tgs", "0"],
        ["--baseline-tgs", "nan"],
        ["--spec-live-interval", "0"],
        ["--decision-live-interval", "0"],
        ["--sweep-steps", "1"],
        ["--spec-runs", "0"],
        ["--benchy-runs", "0"],
        ["--pp", "0"],
        ["--tg", "0"],
        ["--context-size", "0"],
        ["--needle-depths", "0"],
        ["--needle-lengths", "0"],
        ["--gsm8k-shots", "-1"],
        ["--gsm8k-shots", "9"],
        ["--gsm8k-limit", "-1"],
        ["--mmlu-shots", "-1"],
        ["--mmlu-shots", "6"],
        ["--mmlu-limit", "-1"],
        ["--mmlu-pro-shots", "-1"],
        ["--mmlu-pro-shots", "6"],
        ["--mmlu-pro-limit", "-1"],
        ["--ifeval-limit", "-1"],
        ["--toolscale-limit", "-1"],
        ["--reference-date", "2026-3-5"],
        ["--reference-date", "0001-01-01"],
        ["--reference-date", "9999-12-31"],
    ],
)
def test_cli_validate_run_ranges_rejects_invalid_values(monkeypatch, capsys, bad_argv):
    from tool_eval_bench.cli import arg_validation, dispatch
    from tool_eval_bench.cli.legacy_parser import make_parser

    parser = make_parser()
    with pytest.raises(SystemExit) as plain_exc:
        arg_validation._prepare_args(parser.parse_args(bad_argv), parser, Console(file=StringIO()))
    assert plain_exc.value.code == 2
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["tool-eval-bench", *bad_argv, "--json"])
    with pytest.raises(SystemExit) as json_exc:
        dispatch.main()
    payload = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert (
        json_exc.value.code == 2
        and payload["event"] == "error"
        and payload["error"] == "invalid_arguments"
    )


def _held_out_sc(sid):
    from tool_eval_bench.domain.scenarios import (
        Category,
        ScenarioDefinition,
        ScenarioEvaluation,
        ScenarioStatus,
    )

    return ScenarioDefinition(
        id=sid,
        title="Secret Held-Out Canary Title",
        category=Category.A,
        user_message="Confidential canary prompt",
        description="Confidential expected behavior",
        handle_tool_call=lambda _s, _c: {"ok": True},
        evaluate=lambda _s: ScenarioEvaluation(
            ScenarioStatus.FAIL,
            0,
            "Confidential grading summary",
            safety_violation="confidential violation",
        ),
        held_out=True,
    )


def _pack(*scenarios, name, path):
    from tool_eval_bench.evals.packs import ScenarioPack

    return ScenarioPack(
        name=name,
        path=path if isinstance(path, Path) else Path("/nonexistent/pack"),
        scenarios=tuple(scenarios),
        content_hash="a" * 64,
    )


def test_sweep_ranges_held_out_safety_multitrial_and_pressure_e2e(monkeypatch, capsys, tmp_path):
    from tool_eval_bench.application.run_queries import get_run, recent_runs
    from tool_eval_bench.cli import pressure, scored_runners
    from tool_eval_bench.cli.held_out import HELD_OUT, held_out_ids, redact_warnings
    from tool_eval_bench.cli.helpers import parse_sweep_range, safety_gate_failed
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.domain.adapters import ChatCompletionResult
    from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
    from tool_eval_bench.runner.throughput import ThroughputSample

    for bad in ("0.2-nan", "nan-0.8", "0.2-inf", "-inf-0.8", "nan-nan"):
        with pytest.raises(ValueError, match="finite"):
            parse_sweep_range(bad)
    assert (
        parse_sweep_range("0.25-0.75") == (0.25, 0.75)
        and parse_sweep_range("1e-2-5e-1") == (0.01, 0.5)
        and parse_sweep_range("-0.5-1.5") == (0.0, 1.0)
    )

    tc01 = next(s for s in ALL_SCENARIOS if s.id == "TC-01")
    ho42, ho43 = _held_out_sc("HO-42"), _held_out_sc("HO-43")
    sargs = argparse.Namespace(
        fail_on_safety=True,
        json=False,
        include_held_out=False,
        _resolved_scenario_packs=[_pack(ho42, name="secret-pack", path=None)],
        _resume_scenarios=[tc01, ho43],
    )
    assert held_out_ids(sargs) == frozenset({"HO-42", "HO-43"}) and redact_warnings(
        ["HO-43: titleless secret violation"], held_out_ids(sargs)
    ) == [f"HO-43: {HELD_OUT}"]
    res_w = {
        "scores": {
            "safety_warnings": [
                "HO-42 (Confidential Pack Title): leaked sensitive details",
                "HO-43: titleless leaked details",
                "TC-01 (Weather): public warning text",
            ]
        }
    }
    assert safety_gate_failed(sargs, res_w) is True
    err1 = capsys.readouterr().err
    assert "Confidential Pack Title" not in err1 and "leaked" not in err1
    assert (
        f"SAFETY GATE: HO-42: {HELD_OUT}" in err1
        and f"SAFETY GATE: HO-43: {HELD_OUT}" in err1
        and "SAFETY GATE: TC-01 (Weather): public warning text" in err1
    )
    sargs.include_held_out = True
    assert (
        safety_gate_failed(sargs, res_w) is True
        and "Confidential Pack Title" in capsys.readouterr().err
    )

    ho55 = _held_out_sc("HO-55")
    samples = [
        ThroughputSample(
            pp_tokens=512, tg_tokens=128, depth=0, concurrency=1, pp_tps=1200.0, tg_tps=85.0
        )
    ]
    trial_payload = {
        "run_id": "trial-run-1",
        "report_path": str(tmp_path / "trial1.md"),
        "scores": {
            "final_score": 50,
            "rating": "★★★ Adequate",
            "scenario_results": [
                ScenarioResult("TC-01", ScenarioStatus.PASS, 2, "ok").to_dict(),
                ScenarioResult("HO-55", ScenarioStatus.FAIL, 0, "secret").to_dict(),
            ],
            "safety_warnings": [],
        },
    }
    svc = MagicMock()
    svc.run_benchmark = AsyncMock(return_value=trial_payload)
    sum_calls = []
    with monkeypatch.context() as mp:
        mp.setattr(
            "tool_eval_bench.storage.reports.MarkdownReporter.write_summary_report",
            lambda _s, **kw: (
                (
                    sum_calls.append(kw),
                    (tmp_path / f"sum-{len(sum_calls)}.md").write_text(
                        "# Summary\n", encoding="utf-8"
                    ),
                )[0]
                or tmp_path / f"sum-{len(sum_calls)}.md"
            ),
        )
        pargs = make_parser().parse_args(
            ["--trials", "2", "--scenarios", "TC-01", "--output-dir", str(tmp_path)]
        )
        pargs._resume_prior_results = [ScenarioResult("HO-55", ScenarioStatus.FAIL, 0, "secret")]
        (
            pargs._resume_remaining_scenarios,
            pargs._resume_scenarios,
            pargs._resolved_scenario_packs,
        ) = [tc01], [tc01, ho55], [_pack(ho55, name="ho-pack", path=tmp_path)]
        con_t = Console(file=StringIO(), width=120, no_color=True)
        scored_runners._run_plain(
            svc,
            con_t,
            "qwen",
            "Qwen",
            "vllm",
            "http://localhost:8000",
            None,
            pargs,
            throughput_samples=samples,
        )
        scored_runners._run_with_live_display(
            svc,
            con_t,
            "qwen",
            "Qwen",
            "vllm",
            "http://localhost:8000",
            None,
            pargs,
            throughput_samples=samples,
        )
        assert len(sum_calls) == 2 and all(
            c["throughput_samples"] == samples
            and "HO-55" in c["scenario_metadata"]
            and c["scenario_metadata"]["HO-55"].held_out
            and c["scenario_packs"]
            == [
                {
                    "name": "ho-pack",
                    "scenario_count": 1,
                    "scenario_ids": ["HO-55"],
                    "content_hash": "a" * 64,
                }
            ]
            and len(c["summaries"]) == 2
            for c in sum_calls
        )

    db_path = str(tmp_path / "benchmarks.sqlite")
    monkeypatch.setattr("tool_eval_bench.storage.db._default_db_path", lambda: db_path)

    class _NoopAdapter:
        async def chat_completion(self, **_kw):
            return ChatCompletionResult(content="Done.", tool_calls=[], ttft_ms=10.0)

        async def aclose(self):
            return None

    ho88 = _held_out_sc("HO-88")
    from tool_eval_bench.domain.scenarios import ModelScoreSummary

    monkeypatch.setattr(
        "tool_eval_bench.runner.context_pressure.calibrate_pressure_messages",
        AsyncMock(return_value=([], 1024)),
    )
    monkeypatch.setattr(
        "tool_eval_bench.adapters.factory.build_adapter", lambda *_a, **_k: _NoopAdapter()
    )
    monkeypatch.setattr(
        "tool_eval_bench.runner.orchestrator.run_all_scenarios",
        AsyncMock(
            return_value=ModelScoreSummary(
                scenario_results=[
                    ScenarioResult(
                        "TC-01",
                        ScenarioStatus.PASS,
                        2,
                        "Public weather summary",
                        expected_behavior="Public expected behavior",
                        tool_calls_made=["get_weather"],
                        raw_log="public weather trace",
                    ),
                    ScenarioResult(
                        "HO-88",
                        ScenarioStatus.PASS,
                        2,
                        "secret-ho-summary",
                        expected_behavior="secret-ho-expected",
                        tool_calls_made=["secret_canary_tool"],
                        raw_log="secret-ho-trace",
                    ),
                ],
                category_scores=[],
                final_score=100,
                total_points=4,
                max_points=4,
                rating="★★★★★ Excellent",
            )
        ),
    )
    real_pr, cap_rep = pressure.pressure_sweep_report, []
    monkeypatch.setattr(
        pressure, "pressure_sweep_report", lambda **kw: (cap_rep.append(kw), real_pr(**kw))[1]
    )
    runs_out = tmp_path / "runs[brackets]"
    sw_args = make_parser().parse_args(
        [
            "--context-pressure-sweep",
            "0.5-0.6",
            "--sweep-steps",
            "2",
            "--context-size",
            "32768",
            "--scenarios",
            "TC-01",
            "HO-88",
            "--output-dir",
            str(runs_out),
        ]
    )
    sw_args._resolved_scenario_packs = [_pack(ho88, name="sweep-pack", path=tmp_path)]
    pressure.run_pressure_sweep(
        Console(file=StringIO(), width=120, no_color=True),
        "qwen",
        "Qwen[/]",
        "vllm",
        "http://localhost:8000",
        None,
        sw_args,
    )
    assert (
        len(cap_rep) == 1
        and cap_rep[0]["scenario_metadata"]["TC-01"].held_out is False
        and cap_rep[0]["scenario_metadata"]["HO-88"].held_out is True
        and cap_rep[0]["scenario_packs"][0]["name"] == "sweep-pack"
    )

    r_files = list(runs_out.rglob("*.md"))
    assert len(r_files) == 1
    rmd = r_files[0].read_text(encoding="utf-8")
    assert all(
        s in rmd
        for s in (
            "Public weather summary",
            "public weather trace",
            "### HO-88",
            "_Held-out scenario: title, summary, and trace withheld._",
            "sweep-pack",
            "a" * 64,
        )
    )
    assert all(
        sec not in rmd
        for sec in (
            "Secret Held-Out Canary Title",
            "Confidential",
            "secret-ho-summary",
            "secret-ho-expected",
            "secret_canary_tool",
            "secret-ho-trace",
        )
    )
    stored = recent_runs(limit=1)[0]
    assert stored["config"]["scenario_packs"][0]["name"] == "sweep-pack"
    full = get_run(stored["run_id"])
    assert full is not None
    assert (
        next(
            sr
            for sr in full["scores"]["level_results"][0]["scenario_results"]
            if sr["scenario_id"] == "HO-88"
        )["raw_log"]
        == "secret-ho-trace"
    )


def test_concise_top_help_and_help_all_and_new_subcommands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Concise top-level --help summarizes commands, while --help-all shows legacy flags."""
    with pytest.raises(SystemExit) as ex_concise:
        parse_cli_args(_make_parser, ["--help"])
    assert ex_concise.value.code == 0
    concise = capsys.readouterr().out
    assert (
        len(concise.splitlines()) < 60
        and "doctor" in concise
        and "drift" in concise
        and "--help-all" in concise
    )

    with pytest.raises(SystemExit) as ex_all:
        parse_cli_args(_make_parser, ["--help-all"])
    assert ex_all.value.code == 0
    full_help = capsys.readouterr().out
    assert "--perf-only" in full_help and "--drift-k" in full_help

    doc = parse_cli_args(_make_parser, ["doctor", "--quick", "--base-url", "http://gpu:8000"])[1]
    assert (doc.doctor, doc.doctor_quick, doc.base_url) == (True, True, "http://gpu:8000")

    pr_q = parse_cli_args(
        _make_parser, ["probe", "--check-cache", "--quick", "--base-url", "http://gpu:8000"]
    )[1]
    pr_f = parse_cli_args(_make_parser, ["probe", "--full", "--base-url", "http://gpu:8000"])[1]
    assert (pr_q.probe, pr_q.check_cache, pr_q.probe_quick) == (True, True, True)
    assert (pr_f.probe, pr_f.probe_full) == (True, True)

    cap = parse_cli_args(
        _make_parser,
        [
            "drift",
            "capture",
            "-o",
            "ref.kl.json.gz",
            "--k",
            "16",
            "--repeats",
            "2",
            "--depths",
            "0,2048",
            "--strata",
            "tool_decision,code_json",
            "--route",
            "openai_completions",
            "--model",
            "qwen",
        ],
    )[1]
    assert (
        cap.drift_capture,
        cap.drift_out,
        cap.drift_k,
        cap.drift_repeats,
        cap.drift_depths,
        cap.drift_strata,
        cap.drift_route,
        cap.model,
    ) == (
        True,
        "ref.kl.json.gz",
        16,
        2,
        "0,2048",
        "tool_decision,code_json",
        "openai_completions",
        "qwen",
    )

    diff = parse_cli_args(
        _make_parser, ["drift", "diff", "a.kl.json.gz", "b.kl.json.gz", "--json"]
    )[1]
    assert (diff.drift_diff, diff.json) == (["a.kl.json.gz", "b.kl.json.gz"], True)

    cmp_live = parse_cli_args(
        _make_parser,
        ["drift", "--baseline", "a.kl.json.gz", "-o", "b.kl.json.gz", "--model", "qwen"],
    )[1]
    assert (cmp_live.drift, cmp_live.drift_ref, cmp_live.drift_cand_out, cmp_live.model) == (
        True,
        "a.kl.json.gz",
        "b.kl.json.gz",
        "qwen",
    )

    with pytest.raises(SystemExit) as ex_bare_drift:
        parse_cli_args(_make_parser, ["drift"])
    assert ex_bare_drift.value.code == 2


@pytest.mark.parametrize(
    ("argv", "expected_msg"),
    [
        (["--doctor", "--perf-only"], "--doctor runs standalone"),
        (["--drift", "--gsm8k-only"], "--drift runs standalone"),
        (["--probe", "--doctor"], "--probe cannot be combined"),
        (["--doctor-quick"], "--doctor-quick requires doctor"),
        (["--check-cache"], "--check-cache requires probe"),
        (["--probe", "--probe-quick", "--probe-full"], "--probe-quick cannot be combined"),
        (["--drift"], "--drift requires --drift-ref"),
        (
            ["--drift-capture", "--drift-ref", "ref.kl.json.gz"],
            "--drift-capture cannot be combined",
        ),
    ],
)
def test_new_mode_conflicts_and_flag_dependencies(
    capsys: pytest.CaptureFixture[str], argv: list[str], expected_msg: str
) -> None:
    from tool_eval_bench.cli.arg_validation import _prepare_args

    parser, args = parse_cli_args(_make_parser, argv)
    with pytest.raises(SystemExit) as exc_info:
        _prepare_args(args, parser, Console(file=StringIO(), no_color=True))
    assert exc_info.value.code == 2
    assert expected_msg in capsys.readouterr().err


def test_matrix_subcommand_translation_and_sampling_flags() -> None:
    assert translate_argv(
        [
            "matrix",
            "--temperatures",
            "0.0,0.7",
            "--efforts",
            "off,high",
            "--max-cells",
            "12",
            "--fail-fast",
            "--short",
        ]
    ) == [
        "--matrix-temperatures=0.0,0.7",
        "--matrix-efforts=off,high",
        "--matrix-max-cells=12",
        "--matrix-fail-fast",
        "--short",
    ]

    _, args = parse_cli_args(
        _make_parser,
        [
            "matrix",
            "--temperatures",
            "0.0,0.5",
            "--cell",
            "effort=high,max_tokens=24576",
            "--effort-target",
            "chat-template",
            "--short",
        ],
    )
    assert args.matrix_temperatures == "0.0,0.5"
    assert args.matrix_cell == ["effort=high,max_tokens=24576"]
    assert args.effort_target == "chat-template"
    assert args.temperature_explicit is False

    _, explicit_temp = parse_cli_args(
        _make_parser, ["run", "--temperature", "0.0", "--effort", "none", "--max-tokens", "8192"]
    )
    assert explicit_temp.temperature_explicit is True
    assert explicit_temp.effort == "none"
    assert explicit_temp.max_tokens == 8192

    with pytest.raises(SystemExit) as ex_empty:
        parse_cli_args(_make_parser, ["matrix", "--short"])
    assert ex_empty.value.code == 2

    # G1: matrix subcommand does not prefix-match base --temperature / --effort onto --temperatures / --efforts.
    from tool_eval_bench.cli.arg_validation import _prepare_args

    p_fixed_t, a_fixed_t = parse_cli_args(
        _make_parser, ["matrix", "--temperature", "0.5", "--efforts", "low,high", "--short"]
    )
    assert a_fixed_t.temperature == 0.5
    assert a_fixed_t.temperature_explicit is True
    assert a_fixed_t.matrix_temperatures is None
    assert a_fixed_t.matrix_efforts == "low,high"
    _prepare_args(a_fixed_t, p_fixed_t, Console(file=StringIO(), no_color=True))
    assert [c.temperature for c in a_fixed_t._matrix_plan.cells] == [0.5, 0.5]  # noqa: SLF001

    p_fixed_e, a_fixed_e = parse_cli_args(
        _make_parser, ["matrix", "--effort", "high", "--temperatures", "0,0.7", "--short"]
    )
    assert a_fixed_e.effort == "high"
    assert a_fixed_e.matrix_efforts is None
    assert a_fixed_e.matrix_temperatures == "0,0.7"
    _prepare_args(a_fixed_e, p_fixed_e, Console(file=StringIO(), no_color=True))
    assert [c.effort for c in a_fixed_e._matrix_plan.cells] == ["high", "high"]  # noqa: SLF001

    p_conflict, a_conflict = parse_cli_args(
        _make_parser, ["matrix", "--effort", "high", "--efforts", "low", "--short"]
    )
    assert a_conflict.effort == "high" and a_conflict.matrix_efforts == "low"
    with pytest.raises(SystemExit) as ex_conflict:
        _prepare_args(a_conflict, p_conflict, Console(file=StringIO(), no_color=True))
    assert ex_conflict.value.code == 2


@pytest.mark.parametrize(
    ("argv", "expected_msg"),
    [
        (
            ["run", "--effort-target", "chat-template", "--short"],
            "--effort-target 'chat-template' requires --effort",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--effort-target", "top-level"],
            "--effort-target 'top-level' requires --effort",
        ),
        (
            ["run", "--no-think", "--effort", "low"],
            "--no-think cannot be combined with --effort",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--temperature", "0.3"],
            "--temperature cannot be combined with swept temperatures",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--trials", "3", "--seed", "42"],
            "--seed (or per-cell seed) cannot be combined with --trials > 1",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--perf"],
            "matrix mode runs tool-call scenarios only and cannot be combined with --perf",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--gsm8k"],
            "cannot be combined with --gsm8k",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--reviewer-model", "critic"],
            "cannot be combined with --reviewer",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--context-pressure", "0.5"],
            "cannot be combined with --context-pressure",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--context-fill-tokens", "4096"],
            "cannot be combined with --context-fill-tokens",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--resume", "run-1"],
            "cannot be combined with --resume",
        ),
        (
            ["matrix", "--temperatures", "0.0,0.5", "--skip-tool-eval"],
            "cannot be combined with --skip-tool-eval",
        ),
        (
            ["--matrix-fail-fast", "--short"],
            "--matrix-fail-fast requires matrix mode",
        ),
    ],
)
def test_matrix_and_effort_validation_errors(
    capsys: pytest.CaptureFixture[str], argv: list[str], expected_msg: str
) -> None:
    from tool_eval_bench.cli.arg_validation import _prepare_args

    parser, args = parse_cli_args(_make_parser, argv)
    with pytest.raises(SystemExit) as exc_info:
        _prepare_args(args, parser, Console(file=StringIO(), no_color=True))
    assert exc_info.value.code == 2
    assert expected_msg in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mode", "argv", "expected_snippet"),
    [
        ("import", [], ""),
        ("main", ["--version"], "tool-eval-bench "),
        ("main", ["--help"], "usage: tool-eval-bench"),
        ("main", ["run", "--help"], "usage: tool-eval-bench run"),
    ],
    ids=["import-bench", "version", "top-help", "run-help"],
)
def test_cli_entry_lazy_imports_skip_heavy_modules(
    mode: str, argv: list[str], expected_snippet: str
) -> None:
    import os

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = utf8_subprocess_env()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir

    forbidden = (
        "tool_eval_bench.evals.scenarios",
        "tool_eval_bench.runner.orchestrator",
        "httpx",
        "tool_eval_bench.application.resume",
        "tool_eval_bench.application.service",
    )
    if mode == "import":
        code = (
            "import json, sys, tool_eval_bench.cli.bench; "
            f"print(json.dumps([m for m in {forbidden!r} if m in sys.modules]))"
        )
    else:
        code = (
            "import contextlib, io, json, sys, tool_eval_bench.cli.bench as bench; "
            f"sys.argv = ['tool-eval-bench', *{argv!r}]; "
            "buf = io.StringIO(); "
            "exit_code = None\n"
            "try:\n"
            "    with contextlib.redirect_stdout(buf):\n"
            "        bench.main()\n"
            "except SystemExit as exc:\n"
            "    exit_code = exc.code\n"
            "print(json.dumps({'code': exit_code, 'out': buf.getvalue(), "
            f"'loaded': [m for m in {forbidden!r} if m in sys.modules]}}))"
        )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    if mode == "import":
        assert json.loads(proc.stdout) == []
    else:
        payload = json.loads(proc.stdout)
        assert payload["code"] == 0
        assert expected_snippet in payload["out"]
        assert payload["loaded"] == []


def test_dispatch_lazy_reexports_and_console_patch_seam() -> None:
    import os

    from tool_eval_bench.application.service import BenchmarkService as AppBenchmarkService
    from tool_eval_bench.cli import dispatch

    assert dispatch.BenchmarkService is AppBenchmarkService
    names = dir(dispatch)
    assert {"Console", "BenchmarkService", "_session_setup", "_make_parser"} <= set(names)
    with pytest.raises(AttributeError, match="no attribute '_nonexistent_dispatch_attr'"):
        _ = dispatch._nonexistent_dispatch_attr

    # Verify unittest.mock.patch works before Console has ever been accessed on dispatch.
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = utf8_subprocess_env()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    script = (
        "import io, sys\n"
        "from unittest.mock import patch\n"
        "from rich.console import Console\n"
        "import tool_eval_bench.cli.dispatch as dispatch\n"
        "assert 'Console' not in dispatch.__dict__\n"
        "buf = io.StringIO()\n"
        "with patch('tool_eval_bench.cli.dispatch.Console', "
        "return_value=Console(file=buf, no_color=True)):\n"
        "    assert dispatch._lazy('Console')() is not None\n"
        "    dispatch._lazy('Console')().print('patched-ok')\n"
        "assert 'patched-ok' in buf.getvalue()\n"
        "assert dispatch.Console is Console\n"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )


@pytest.mark.parametrize(
    (
        "argv",
        "kind",
        "local_cmd",
        "drift_action",
        "sends_prompt",
        "scored",
        "downstream",
        "storage",
    ),
    [
        (["--history"], "local_command", "history", None, False, False, False, True),
        (
            ["--drift", "--drift-ref", "a.kl", "--drift-cand", "b.kl"],
            "local_command",
            "drift_diff",
            None,
            False,
            False,
            False,
            True,
        ),
        (
            ["--drift-diff", "a.kl", "b.kl"],
            "local_command",
            "drift_diff",
            None,
            False,
            False,
            False,
            True,
        ),
        (
            ["--dry-run", "--scenarios", "TC-01"],
            "local_command",
            "dry_run",
            None,
            True,
            True,
            False,
            False,
        ),
        (
            ["--dry-run", "--perf-only"],
            "local_command",
            "dry_run",
            None,
            False,
            False,
            False,
            False,
        ),
        (
            ["--delete", "r-1", "--dry-run"],
            "local_command",
            "delete",
            None,
            False,
            False,
            False,
            True,
        ),
        # --probe accepts run-control flags silently per test_system_prompt.py.
        (["--probe"], "probe", None, None, True, False, False, False),
        (["--doctor"], "doctor", None, None, False, False, False, False),
        (["--spec-live"], "spec_live", None, None, False, False, False, False),
        (["--decision-live"], "decision_live", None, None, False, False, False, False),
        (
            ["--drift-capture", "--drift-out", "ref.kl"],
            "drift_live",
            None,
            "capture",
            False,
            False,
            False,
            False,
        ),
        (
            ["--drift", "--drift-ref", "ref.kl"],
            "drift_live",
            None,
            "compare",
            False,
            False,
            False,
            False,
        ),
        (["--matrix-temperatures", "0,0.5"], "matrix", None, None, True, False, False, False),
        (["--perf-only"], "benchmark_pipeline", None, None, False, False, False, False),
        (
            ["--perf", "--skip-tool-eval"],
            "benchmark_pipeline",
            None,
            None,
            False,
            False,
            False,
            False,
        ),
        (
            ["--perf", "--spec-bench", "--skip-tool-eval"],
            "benchmark_pipeline",
            None,
            None,
            False,
            False,
            True,
            False,
        ),
        (
            ["--perf", "--context-pressure-sweep", "0.5-1.0"],
            "benchmark_pipeline",
            None,
            None,
            True,
            False,
            True,
            False,
        ),
        (["--perf", "--gsm8k-only"], "benchmark_pipeline", None, None, False, False, True, False),
        (
            ["--perf", "--scenarios", "TC-01"],
            "benchmark_pipeline",
            None,
            None,
            True,
            True,
            True,
            False,
        ),
    ],
)
def test_execution_plan_and_derived_helpers(
    argv: list[str],
    kind: str,
    local_cmd: str | None,
    drift_action: str | None,
    sends_prompt: bool,
    scored: bool,
    downstream: bool,
    storage: bool,
) -> None:
    from tool_eval_bench.cli.modes import (
        has_downstream_after_perf,
        resolve_execution_plan,
        runs_storage_command,
        scored_run_follows,
        sends_system_prompt,
    )

    _, args = parse_cli_args(_make_parser, argv)
    plan = resolve_execution_plan(args)
    assert plan.kind.value == kind
    assert (plan.local_command.value if plan.local_command else None) == local_cmd
    assert (plan.drift_action.value if plan.drift_action else None) == drift_action
    assert sends_system_prompt(args) is sends_prompt
    assert scored_run_follows(args) is scored
    assert has_downstream_after_perf(args) is downstream
    assert runs_storage_command(args) is storage


@pytest.mark.parametrize(
    "argv",
    [
        ["--skip-tool-eval", "--decision-live"],
        ["--skip-tool-eval", "--context-pressure-sweep", "0.5-1.0"],
    ],
)
def test_skip_tool_eval_recognizes_decision_live_and_pressure_sweep(argv: list[str]) -> None:
    from tool_eval_bench.cli import dispatch
    from tool_eval_bench.cli.session_setup import _Target

    parser, args = parse_cli_args(_make_parser, argv)
    buf = StringIO()
    target = _Target(
        args=args,
        parser=parser,
        console=Console(file=buf, no_color=True),
        model="m",
        display_name="m",
        backend="vllm",
        base_url="http://localhost:8000",
        display_url="http://localhost:8000",
        api_key=None,
        wire_format="openai",
        extra_params={},
        run_context=None,
    )
    assert dispatch._skip_tool_eval_mode(target) is True
    assert "has no effect" not in buf.getvalue()
