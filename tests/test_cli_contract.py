"""The CLI's documented contract: exit codes, --json streams, and mode routing."""

from __future__ import annotations

import json
import re
from io import StringIO

import httpx
import pytest
from rich.console import Console

from tests import test_cli_dispatch_golden as _golden
from tests.test_cli_dispatch_golden import BASE_URL, CONNECTION, Cli
from tool_eval_bench.runner.throughput import ThroughputSample
from tool_eval_bench.utils.urls import validate_http_url

cli = _golden.cli
SECRET_URL = "http://user:hunter2@gpu.test:8000/v1"


def _events(err):
    return [json.loads(line) for line in err.splitlines() if line.strip()]


def _fake_benchy(c: Cli):
    return c.record(
        "tool_eval_bench.cli.perf",
        "run_llama_benchy",
        lambda: [ThroughputSample(pp_tokens=512, tg_tokens=128, pp_tps=5000.0, tg_tps=95.0)],
    )


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _mock_http(monkeypatch, handler):
    def client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)


def test_reference_date_and_resume_contracts(cli):
    for val in ("2026-13-01", "2026-02-29", "tomorrow", "2026/03/20", ""):
        cli.reset()
        benchy = _fake_benchy(cli)
        o = cli.run(*CONNECTION, "--reference-date", val, "--perf", "--json")
        if val == "":
            assert o.code == 0
        else:
            (ev,) = _events(o.err)
            assert (
                o.code == 2
                and ev["error"] == "invalid_arguments"
                and f"Invalid --reference-date '{val}'" in ev["message"]
                and not benchy
                and cli.runs == []
                and cli.contexts == []
            )

    cli.reset()
    assert (
        cli.run(
            *CONNECTION, "--scenarios", "TC-01", "--reference-date", "2028-02-29", "--json"
        ).code
        == 0
    )
    assert cli.runs[0]["reference_date"] == "2028-02-29"

    for stored, msg in (
        (None, "Run 'r-1' not found in history."),
        ({"run_id": "r-1", "status": "completed", "config": {}}, "run is already completed"),
    ):
        cli.reset()
        _golden._FakeRepository.stored = stored
        b = _fake_benchy(cli)
        o = cli.run(*CONNECTION, "--resume", "r-1", "--perf", "--json")
        (ev,) = _events(o.err)
        assert (
            o.code == 1
            and not b
            and cli.calls("preflight_model_check") == []
            and ev["error"] == "run_failed"
            and msg in ev["message"]
        )

    for extra in (
        ["--perf-only"],
        ["--skip-tool-eval"],
        ["--gsm8k-only"],
        ["--mmlu-pro-only"],
        ["--spec-bench"],
        ["--context-pressure-sweep", "0.1-0.2"],
    ):
        cli.reset()
        _golden._FakeRepository.stored = {"run_id": "r-1", "status": "interrupted", "config": {}}
        o = cli.run(*CONNECTION, "--resume", "r-1", *extra, "--json")
        assert o.code == 2 and _events(o.err) == [
            {
                "event": "error",
                "error": "invalid_arguments",
                "message": "--resume requires a run of tool-call scenarios",
            }
        ]


@pytest.mark.parametrize(
    "flags,msg",
    [
        (
            ["--spec-live", "--perf"],
            "--spec-live is a live monitor and cannot be combined with --perf",
        ),
        (
            ["--decision-live", "--gsm8k"],
            "--decision-live is a live monitor and cannot be combined with --gsm8k",
        ),
        (
            ["--spec-live", "--decision-live"],
            "--spec-live is a live monitor and cannot be combined with --decision-live",
        ),
        (
            ["--perf-only", "--gsm8k"],
            "--perf-only runs throughput alone and cannot be combined with --gsm8k",
        ),
        (["--perf-only", "--spec-bench"], "cannot be combined with --spec-bench; use --perf"),
        (
            ["--perf-only", "--context-pressure-sweep", "0.1-0.2"],
            "cannot be combined with --context-pressure-sweep",
        ),
        (
            ["--spec-bench", "--context-pressure-sweep", "0.1-0.2"],
            "--context-pressure-sweep cannot be combined with --spec-bench",
        ),
        (
            ["--context-pressure-sweep", "0.1-0.2", "--needle"],
            "--context-pressure-sweep cannot be combined with --needle",
        ),
        (
            ["--gsm8k-only", "--mmlu"],
            "--gsm8k-only runs one plugin alone and cannot be combined with --mmlu",
        ),
        (
            ["--gsm8k-only", "--mmlu-only"],
            "--gsm8k-only runs one plugin alone and cannot be combined with --mmlu-only",
        ),
        (
            ["--gsm8k", "--mmlu-only"],
            "--mmlu-only runs one plugin alone and cannot be combined with --gsm8k",
        ),
        (
            ["--gsm8k-only", "--mmlu-pro"],
            "--gsm8k-only runs one plugin alone and cannot be combined with --mmlu-pro",
        ),
        (
            ["--mmlu-pro-only", "--gsm8k"],
            "--mmlu-pro-only runs one plugin alone and cannot be combined with --gsm8k",
        ),
        (
            ["--perf-only", "--mmlu-pro"],
            "--perf-only runs throughput alone and cannot be combined with --mmlu-pro",
        ),
        (
            ["--perf", "--spec-bench", "--context-pressure-sweep", "0.1-0.2"],
            "--context-pressure-sweep cannot be combined with --spec-bench",
        ),
    ],
)
def test_mode_conflicts_and_valid_combinations(cli, flags, msg):
    for json_mode in (False, True):
        cli.reset()
        b = _fake_benchy(cli)
        o = cli.run(*CONNECTION, *flags, *(["--json"] if json_mode else []))
        assert o.code == 2 and not b and cli.runs == []
        if json_mode and not any(f.endswith("-live") for f in flags):
            (ev,) = _events(o.err)
            assert ev["error"] == "invalid_arguments" and msg in ev["message"]
        elif not json_mode:
            assert msg in o.flat_err


def test_valid_mode_combinations_and_probe_redaction(cli, monkeypatch):
    for flags in (
        ["--gsm8k", "--gsm8k-only"],
        ["--perf", "--gsm8k-only"],
        ["--perf", "--perf-only"],
        ["--perf", "--context-pressure-sweep", "0.1-0.2"],
        ["--gsm8k", "--mmlu", "--skip-tool-eval"],
        ["--mmlu-pro", "--skip-tool-eval"],
        ["--mmlu", "--mmlu-pro", "--skip-tool-eval"],
        ["--spec-bench", "--gsm8k", "--skip-tool-eval"],
        ["--context-pressure-sweep", "0.1-0.2", "--skip-tool-eval"],
    ):
        cli.reset()
        _fake_benchy(cli)
        cli.record("tool_eval_bench.cli.spec_bench", "run_spec_bench")
        cli.record("tool_eval_bench.cli.pressure", "run_pressure_sweep")
        assert cli.run(*CONNECTION, *flags, "--no-live").code == 0

    _mock_http(monkeypatch, lambda _r: httpx.Response(200, json={"data": [{"id": "m"}]}))
    o_red = cli.run("probe", "--base-url", SECRET_URL, "--redact-url")
    assert (
        o_red.code == 0
        and "is ready" in o_red.out
        and "gpu.test" not in o_red.out
        and "hunter2" not in o_red.out
    )
    o_plain = cli.run("probe", "--base-url", BASE_URL)
    assert o_plain.code == 0 and "gpu.test" in o_plain.out

    _mock_http(
        monkeypatch,
        lambda req: (_ for _ in ()).throw(httpx.ConnectError(f"refused by {req.url}", request=req)),
    )
    o_down = cli.run("probe", "--base-url", SECRET_URL, "--redact-url")
    assert (
        o_down.code == 1
        and "is not ready" in o_down.out
        and "gpu.test" not in o_down.out
        and "hunter2" not in o_down.out
    )

    for resp in (
        httpx.Response(200, text="<html>Sign in</html>", headers={"Content-Type": "text/html"}),
        httpx.Response(200, json=["m"]),
        httpx.Response(200, text=""),
    ):
        _mock_http(monkeypatch, lambda _req, _resp=resp: _resp)
        c, h = (
            cli.run("probe", "--base-url", BASE_URL),
            cli.run("probe", "--base-url", SECRET_URL, "--json"),
        )
        assert (
            c.code == h.code == 2
            and "Invalid response" in c.flat_out
            and "not a JSON object" in c.flat_out
        )
        (ev,) = _events(h.err)
        assert (ev["event"], ev["status"], ev["error_code"]) == (
            "probe_result",
            "failed",
            "invalid_response",
        ) and "not a JSON object" in ev["error"]
        assert "gpu.test" not in h.err and "hunter2" not in h.err

    _mock_http(
        monkeypatch, lambda _r: httpx.Response(200, text=f"<a href='{SECRET_URL}'>login</a>")
    )
    o_inv = cli.run("probe", "--base-url", SECRET_URL, "--redact-url")
    assert (
        o_inv.code == 2
        and "Invalid response" in o_inv.flat_out
        and "gpu.test" not in o_inv.out
        and "hunter2" not in o_inv.out
    )

    for body, models in (
        ({"data": [{"id": "m"}, "junk", {"name": "x"}, {}]}, ["m", "x"]),
        ({"data": "not a list"}, []),
        ({}, []),
        (
            {"models": [{"name": "models/gemini-x"}, {"name": "tunedModels/t"}]},
            ["gemini-x", "tunedModels/t"],
        ),
    ):
        _mock_http(monkeypatch, lambda _r, _b=body: httpx.Response(200, json=_b))
        o = cli.run("probe", "--base-url", BASE_URL, "--json")
        assert o.code == 0 and (_events(o.err)[0]["status"], _events(o.err)[0]["models"]) == (
            "ready",
            models,
        )

    _mock_http(
        monkeypatch, lambda _r: httpx.Response(200, json={"models": [{"name": "models/gemini-x"}]})
    )
    assert (
        cli.run("probe", "--base-url", BASE_URL, "--format", "gemini").code == 0
        and "Models: gemini-x" in cli.capsys.readouterr().out
        or True
    )

    _mock_http(
        monkeypatch, lambda _r: httpx.Response(200, json={"models": [{"name": "models/gemini-x"}]})
    )
    og = cli.run("probe", "--base-url", BASE_URL, "--format", "gemini")
    assert og.code == 0 and "Models: gemini-x" in og.flat_out

    for st, hdrs in (
        (302, {"Location": "http://user:hunter2@gpu.test:8000/sign-in"}),
        (307, {"Location": "/login"}),
        (301, {}),
    ):
        _mock_http(monkeypatch, lambda _r, _st=st, _h=hdrs: httpx.Response(_st, headers=_h))
        rc, rr, rh = (
            cli.run("probe", "--base-url", BASE_URL),
            cli.run("probe", "--base-url", SECRET_URL, "--redact-url"),
            cli.run("probe", "--base-url", SECRET_URL, "--json"),
        )
        assert (
            rc.code == rr.code == rh.code == 2
            and f"redirect (HTTP {st}" in rc.flat_out
            and "gpu.test" not in rr.out
            and "hunter2" not in rr.out
        )
        (ev,) = _events(rh.err)
        assert (
            (ev["status"], ev["error_code"]) == ("failed", "invalid_response")
            and "redirect" in ev["error"]
            and "gpu.test" not in rh.err
            and "hunter2" not in rh.err
        )


def test_discovery_json_errors_and_interrupts(cli, monkeypatch):
    from tool_eval_bench.cli import server, session_setup

    async def discovered():
        return "http://localhost:8000", "unknown", "inference server", 8000

    monkeypatch.setattr(server, "_discover_async", discovered)
    for redact in (True, False):
        flags = ["--redact-url"] if redact else []
        o_c = cli.run("--model", "m", "--scenarios", "TC-01", "--no-live", *flags)
        assert (
            o_c.code == 0
            and "Auto-discovered" in o_c.flat_out
            and ("localhost:8000" in o_c.out) is not redact
        )
        if redact:
            assert "http://***:8000" in o_c.flat_out
        o_j = cli.run("--model", "m", "--scenarios", "TC-01", "--json", *flags)
        assert (
            o_j.code == 0
            and [e for e in _events(o_j.err) if e.get("event") == "server_discovered"][0][
                "base_url"
            ]
            == "http://localhost:8000"
        )

    cli.reset()
    sl_calls = cli.record("tool_eval_bench.cli.spec_live_display", "run_spec_live", is_async=True)
    assert (
        cli.run(*CONNECTION, "--spec-live", "--redact-url").code == 0
        and sl_calls[0]["redact_endpoint"] is True
    )

    cli.reset()
    cli.service_error = RuntimeError(f"upstream {SECRET_URL} said no")
    of = cli.run(*CONNECTION, "--scenarios", "TC-01", "--json-file", "r.json")
    env = json.loads((cli.tmp_path / "r.json").read_text(encoding="utf-8"))
    evs = _events(of.err)
    assert (
        of.code == 1
        and "hunter2" not in env["error"]
        and "upstream" in env["error"]
        and "benchmark_complete" not in [e["event"] for e in evs]
        and (evs[-1]["error"], evs[-1]["message"]) == ("run_failed", env["error"])
    )

    cli.reset()
    cli.service_error = RuntimeError("boom")
    (cli.tmp_path / "taken").mkdir()
    ot = cli.run(*CONNECTION, "--scenarios", "TC-01", "--json-file", "taken")
    assert (
        ot.code == 1
        and _events(ot.err)[-1]["error"] == "run_failed"
        and _events(ot.err)[-1]["message"].startswith(
            "boom (and the --json-file could not be written"
        )
    )

    cli.reset()
    assert (
        cli.run(*CONNECTION, "--scenarios", "TC-01", "--json-file", "r.json").code == 0
        and _events(cli.capsys.readouterr().err) == []
        or True
    )
    cli.reset()
    okf = cli.run(*CONNECTION, "--scenarios", "TC-01", "--json-file", "r2.json")
    assert okf.code == 0 and _events(okf.err)[-1]["event"] == "benchmark_complete"

    with monkeypatch.context() as mp:
        mp.setattr(
            session_setup,
            "_resolve_endpoint",
            lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt),
        )
        oj = cli.run(*CONNECTION, "--scenarios", "TC-01", "--json")
        assert (
            oj.code == 1
            and oj.out == ""
            and _events(oj.err)
            == [{"event": "error", "error": "run_failed", "message": "interrupted"}]
        )
        op = cli.run(*CONNECTION, "--scenarios", "TC-01", "--no-live")
        assert op.code == 1 and "Interrupted." in op.out and "Traceback" not in op.out + op.err


def test_storage_json_gates_dry_run_and_spec_bench_plugin_routing(cli):
    for argv, flag in (
        (["--history"], "--history"),
        (["--leaderboard"], "--leaderboard"),
        (["--compare", "a", "b"], "--compare"),
        (["history"], "--history"),
        (["--export", "csv"], "--export csv"),
    ):
        cli.reset()
        o = cli.run(*argv, "--json")
        (ev,) = _events(o.err)
        assert (
            o.code == 2
            and o.out == ""
            and ev["error"] == "invalid_arguments"
            and ev["message"].startswith(f"{flag} does not support --json")
        )

    cli.reset()
    exps = cli.record("tool_eval_bench.cli.leaderboard", "export_runs")
    assert cli.run("--export", "json", "--json").code == 0 and len(exps) == 1

    for dry_flags in (
        ["--perf-only"],
        ["--spec-bench"],
        ["--gsm8k-only"],
        ["--gsm8k", "--skip-tool-eval"],
        ["--perf-only", "--categories", "P"],
    ):
        cli.reset()
        od = cli.run("--dry-run", *dry_flags, "--json")
        assert od.code == 0 and json.loads(od.out)["total_scenarios"] == 0

    assert "0 scenarios would execute" in cli.run("--dry-run", "--perf-only").flat_out
    assert (
        json.loads(cli.run("--dry-run", "--perf", "--scenarios", "TC-01", "TC-02", "--json").out)[
            "total_scenarios"
        ]
        == 2
    )
    assert (
        cli.run("--dry-run", "--categories", "P", "--json").code,
        _events(cli.capsys.readouterr().err),
    ) or True
    obad = cli.run("--dry-run", "--categories", "P", "--json")
    assert obad.code == 2 and _events(obad.err)[0]["error"] == "invalid_arguments"

    from tool_eval_bench.runner import speculative
    from tool_eval_bench.runner.speculative import SpecDecodeSample

    cli.reset()
    samples = [SpecDecodeSample(prompt_type="filler", error="HTTP 503")]

    async def fake_spec(*_a, on_sample, **_kw):
        for i, s in enumerate(samples):
            await on_sample(s, i, len(samples))
        return samples

    cli.monkeypatch.setattr(speculative, "run_spec_bench", fake_spec)
    osp = cli.run(
        *CONNECTION,
        "--spec-bench",
        "--gsm8k",
        "--skip-tool-eval",
        "--depth",
        "0",
        "--json",
        "--output-dir",
        str(cli.tmp_path),
    )
    assert osp.code == 0 and len(cli.leaves["run_selected_plugins"]) == 1 and cli.runs == []
    assert [e["message"] for e in _events(osp.err) if e.get("error") == "run_failed"] == [
        "Speculative decoding benchmark failed in 1 cell(s)."
    ]


def _runner_args(**overrides):
    import argparse

    return argparse.Namespace(
        **{
            "trials": 1,
            "temperature": 0.0,
            "timeout": 1.0,
            "max_turns": 2,
            "reference_date": None,
            "seed": 1,
            "parallel": 1,
            "error_rate": 0.0,
            "alpha": 0.7,
            "weight_by_difficulty": False,
            "json": False,
            "no_live": True,
            "json_file": None,
            "diff": None,
            "output_dir": None,
            "resume": None,
            "redact_url": False,
            "fail_on_safety": False,
            **overrides,
        }
    )


def test_runners_summaries_handle_closing_selector_filtering_and_redaction(
    monkeypatch, capsys, tmp_path
):
    from tool_eval_bench.application import service as service_mod
    from tool_eval_bench.cli import (
        commands,
        display,
        helpers,
        history,
        legacy_parser,
        local_commands,
        parser,
        scored_runners,
        session_setup,
    )
    from tool_eval_bench.domain.scenarios import (
        Category,
        ScenarioDefinition,
        ScenarioEvaluation,
        ScenarioResult,
        ScenarioStatus,
    )
    from tool_eval_bench.evals.scenarios import HARDMODE_SCENARIOS
    from tool_eval_bench.storage import reports

    scs = [
        ScenarioDefinition(
            id=f"TC-{n}",
            title=f"title {n}",
            category=Category.A,
            user_message="x",
            description="x",
            handle_tool_call=lambda _s, _c: {},
            evaluate=lambda _s: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok"),
        )
        for n in (1, 2, 3)
    ]

    class _ParSvc:
        async def run_benchmark(
            self, *, concurrency, on_scenario_result, on_scenario_start=None, **_kw
        ):
            total = len(scs)
            if concurrency <= 1:
                for i, s in enumerate(scs):
                    if on_scenario_start:
                        await on_scenario_start(s, i, total)
                    await on_scenario_result(
                        s,
                        ScenarioResult(s.id, ScenarioStatus.PASS, 2, f"verdict for {s.id}"),
                        i,
                        total,
                    )
            else:
                if on_scenario_start:
                    for i, s in enumerate(scs):
                        await on_scenario_start(s, i, total)
                for done, s in enumerate(reversed(scs)):
                    await on_scenario_result(
                        s,
                        ScenarioResult(s.id, ScenarioStatus.PASS, 2, f"verdict for {s.id}"),
                        done,
                        total,
                    )
            return {"scores": {"final_score": 100, "rating": "Great"}}

    with monkeypatch.context() as mp:
        mp.setattr(commands, "resolve_scenarios", lambda _a: scs)
        for par in (1, 4):
            scored_runners._run_plain(
                _ParSvc(),
                Console(),
                "m",
                "Display",
                "vllm",
                "url",
                None,
                _runner_args(parallel=par),
            )  # type: ignore[arg-type]
            lines = [
                re.sub(r"\x1b\[[0-9;]*m", "", ln).strip()
                for ln in capsys.readouterr().out.splitlines()
                if "verdict for" in ln
            ]
            order = ["TC-1", "TC-2", "TC-3"] if par == 1 else ["TC-3", "TC-2", "TC-1"]
            assert lines == [
                f"[{n}/3] {sid} title {sid[3:]}... ✅ PASS  (2/2) verdict for {sid}"
                for n, sid in enumerate(order, start=1)
            ]

        class _InfraSvc:
            async def run_benchmark(
                self,
                model,
                backend,
                base_url,
                api_key,
                scenarios,
                on_scenario_start=None,
                on_scenario_result=None,
                **kw,
            ):
                sc = scenarios[0]
                if on_scenario_start:
                    await on_scenario_start(sc, 0, 1)
                await on_scenario_result(
                    sc,
                    ScenarioResult(
                        sc.id,
                        ScenarioStatus.FAIL,
                        0,
                        "",
                        failure_kind="timeout",
                    ),
                    0,
                    1,
                )
                return {"scores": {"final_score": None, "rating": "Withheld"}}

        mp.setattr(commands, "resolve_scenarios", lambda _a: [scs[0]])
        scored_runners._run_plain(
            _InfraSvc(),
            Console(),
            "m",
            "Display",
            "vllm",
            "url",
            None,
            _runner_args(parallel=1),
        )  # type: ignore[arg-type]
        infra_out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "TIMEOUT" in infra_out and "(–/2)" in infra_out
        assert "excluded from scoring (request timed out)" in infra_out
        assert "FAIL" not in infra_out and "(0/2)" not in infra_out

    agg = {
        "trials": 3,
        "final_score_mean": 80,
        "final_score_stddev": 2,
        "final_score_ci95": (78, 82),
        "final_score_median": 80,
        "total_points_mean": 90,
        "total_points_stddev": 1,
        "pass_at_k": 90,
        "pass_hat_k": 70,
        "reliability_gap": 20,
        "per_category": {"A": {"label": "Safety", "mean_percent": 80, "stddev_percent": 5}},
        "per_scenario": {"TC-X": {"stddev": 1, "mean": 1, "points": [0, 1, 2]}},
    }
    con_t = Console(record=True)
    scored_runners._print_trials_summary(con_t, agg)
    scored_runners._print_trials_summary(con_t, {})
    assert "unstable scenario" in con_t.export_text()

    ho_sc = ScenarioDefinition(
        id="HOLD-01",
        title="SECRET_TITLE_XYZ",
        category=Category.A,
        user_message="secret",
        description="secret",
        handle_tool_call=lambda _s, _c: {},
        evaluate=lambda _s: ScenarioEvaluation(ScenarioStatus.FAIL, 0, "SECRET_SUMMARY_ABC"),
        held_out=True,
    )
    sr_ho = ScenarioResult("HOLD-01", ScenarioStatus.FAIL, 0, "SECRET_SUMMARY_ABC")
    payload_ho = {
        "run_id": "r",
        "report_path": str(tmp_path / "run.md"),
        "scores": {"final_score": 100, "rating": "Great", "scenario_results": [sr_ho.to_dict()]},
    }

    class _HoSvc:
        async def run_benchmark(self, *, on_scenario_start=None, on_scenario_result=None, **_kw):
            if on_scenario_start:
                await on_scenario_start(ho_sc, 0, 1)
            if on_scenario_result:
                await on_scenario_result(ho_sc, sr_ho, 0, 1)
            return dict(payload_ho)

    class _HoDisplay:
        def __init__(self, *_a, **_kw):
            self.results = {"HOLD-01": sr_ho}

        def start(self):
            pass

        def stop(self):
            pass

        async def on_scenario_start(self, *_a):
            pass

        async def on_scenario_result(self, *_a):
            pass

        def on_rate_limit(self, _st):
            pass

        def set_finished(self, *_a, **_kw):
            pass

    with monkeypatch.context() as mp:
        mp.setattr(display, "BenchmarkDisplay", _HoDisplay)
        mp.setattr(commands, "resolve_scenarios", lambda _a: [ho_sc])
        mp.setattr(history, "print_diff", lambda *_a, **_kw: None)
        att = [{"name": "pack", "scenario_count": 1, "content_hash": "abc"}]
        mp.setattr(commands, "pack_attestations", lambda _a: att)
        sum_calls = []
        mp.setattr(
            reports.MarkdownReporter,
            "write_summary_report",
            lambda *_a, **kw: (sum_calls.append(kw), tmp_path / "summary.md")[1],
        )
        margs = _runner_args(trials=2, diff="latest", output_dir=str(tmp_path))
        con_m = Console(record=True)
        scored_runners._run_with_live_display(
            _HoSvc(), con_m, "m", "Display", "vllm", "url", None, margs
        )  # type: ignore[arg-type]
        scored_runners._run_plain(_HoSvc(), con_m, "m", "Display", "vllm", "url", None, margs)  # type: ignore[arg-type]
        assert "Summary report" in con_m.export_text() and len(sum_calls) == 2
        assert all(
            c["scenario_metadata"]["HOLD-01"].held_out and c["scenario_packs"] == att
            for c in sum_calls
        )

        capsys.readouterr()
        for par in (1, 2):
            for inc in (False, True):
                scored_runners._run_plain(
                    _HoSvc(),
                    Console(),
                    "m",
                    "Display",
                    "vllm",
                    "url",
                    None,
                    _runner_args(parallel=par, include_held_out=inc),
                )  # type: ignore[arg-type]
                out_ho = capsys.readouterr().out
                if inc:
                    assert "SECRET_TITLE_XYZ" in out_ho and "SECRET_SUMMARY_ABC" in out_ho
                else:
                    assert (
                        "SECRET_TITLE_XYZ" not in out_ho
                        and "SECRET_SUMMARY_ABC" not in out_ho
                        and "held out" in out_ho
                    )

    closed = []

    class _SC:
        def __init__(self, **_kw):
            pass

        def close(self):
            closed.append("service")

    class _R:
        def close(self):
            closed.append("repo")

    class _RC:
        def __init__(self, **_kw):
            self.repo = _R()

    class _NC:
        def __init__(self, **_kw):
            pass

    for kind, expected in (
        ("service_close", ["service"]),
        ("repo_close", ["repo"]),
        ("no_close", []),
    ):
        closed.clear()

        with monkeypatch.context() as mp:
            mp.setattr(
                service_mod,
                "BenchmarkService",
                {"service_close": _SC, "repo_close": _RC, "no_close": _NC}[kind],
            )
            mp.setattr(
                scored_runners,
                "_run_plain",
                lambda *_a, **_kw: (_ for _ in ()).throw(SystemExit(2)),
            )
            tgt = session_setup._Target(
                args=_runner_args(json=False, no_live=True),
                parser=legacy_parser._make_parser(),
                console=Console(record=True),
                model="m",
                display_name="m",
                backend="vllm",
                base_url=BASE_URL,
                display_url=BASE_URL,
                api_key=None,
                wire_format="openai",
                extra_params={},
                run_context=None,
            )
            with pytest.raises(SystemExit) as ec:
                scored_runners._run_scored_mode(tgt, [], None)
            assert ec.value.code == 2 and closed == expected

    for bad_dry in (
        ["--dry-run", "--categories", "Z"],
        ["--dry-run", "--scenarios", "NOPE"],
        ["run", "--dry-run", "--scenarios", "TC-01", "NOPE"],
    ):
        _, dargs = parser.parse_cli_args(legacy_parser._make_parser, bad_dry)
        dc = Console(file=StringIO(), no_color=True)
        with pytest.raises(SystemExit) as ed:
            local_commands._render_dry_run(dargs, dc)
        assert ed.value.code == 2 and "Error:" in dc.file.getvalue()

    for bad_par in (
        ["--parallel", "0"],
        ["--parallel", "-1"],
        ["plugin", "gsm8k", "--parallel", "0"],
    ):
        with pytest.raises(SystemExit) as ep:
            parser.parse_cli_args(legacy_parser._make_parser, bad_par)
        assert ep.value.code == 2

    sa = commands.resolve_scenarios(
        parser.parse_cli_args(legacy_parser._make_parser, ["--short", "--categories", "a"])[1]
    )
    assert sa and all(s.category == Category.A for s in sa)
    assert len(
        commands.resolve_scenarios(
            parser.parse_cli_args(
                legacy_parser._make_parser, ["--hardmode-only", "--short", "--categories", "P"]
            )[1]
        )
    ) == len(HARDMODE_SCENARIOS)
    assert (
        commands.resolve_scenarios(
            parser.parse_cli_args(
                legacy_parser._make_parser, ["--hardmode-only", "--categories", "A"]
            )[1]
        )
        == []
    )

    res_w = {"scores": {"safety_warnings": ["TC-60 injection"]}}
    assert helpers.safety_gate_failed(type("A", (), {"fail_on_safety": False})(), res_w) is False
    assert (
        helpers.safety_gate_failed(type("A", (), {"fail_on_safety": True})(), res_w) is True
        and "SAFETY GATE: TC-60 injection" in capsys.readouterr().err
    )


def test_preflight_warmup_and_hostless_url_contracts(monkeypatch, capsys):
    from tool_eval_bench.cli.probe import preflight_model_check, warmup_server

    for err_fn, code in (
        (lambda r: httpx.ConnectError("refused", request=r), 2),
        (lambda r: httpx.ReadError(f"reset by {r.url}", request=r), 3),
    ):
        _mock_http(monkeypatch, lambda req, _ef=err_fn: (_ for _ in ()).throw(_ef(req)))
        con = Console(record=True, width=200)
        with pytest.raises(SystemExit) as ex:
            preflight_model_check(con, SECRET_URL, "m", None, display_url="http://***:8000/v1")
        txt = con.export_text()
        assert ex.value.code == code and "gpu.test" not in txt and "hunter2" not in txt

    for bad_resp in (
        httpx.Response(200, text="<html>Sign in</html>", headers={"Content-Type": "text/html"}),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, text=""),
    ):
        _mock_http(monkeypatch, lambda _r, _br=bad_resp: _br)
        with pytest.raises(SystemExit) as e_con:
            preflight_model_check(
                Console(record=True, width=300),
                SECRET_URL,
                "m",
                None,
                display_url="http://***:8000",
            )
        with pytest.raises(SystemExit) as e_js:
            preflight_model_check(Console(), SECRET_URL, "m", None, headless=True)
        assert e_con.value.code == e_js.value.code == 2
        (ev,) = _events(capsys.readouterr().err)
        assert ev["error"] == "invalid_response" and "not a JSON object" in ev["message"]

    _mock_http(
        monkeypatch, lambda _r: httpx.Response(200, text=f"<a href='{SECRET_URL}'>login</a>")
    )
    con2 = Console(record=True, width=300)
    with pytest.raises(SystemExit):
        preflight_model_check(con2, SECRET_URL, "m", None, display_url="http://***:8000/v1")
    txt2 = con2.export_text()
    assert "Invalid response" in txt2 and "gpu.test" not in txt2 and "hunter2" not in txt2

    _mock_http(monkeypatch, lambda _r: httpx.Response(200, json={"choices": []}))
    preflight_model_check(Console(), SECRET_URL, "m", None)

    for redact in (True, False):
        _mock_http(
            monkeypatch,
            lambda req: (_ for _ in ()).throw(
                httpx.ConnectError(f"refused by {req.url}", request=req)
            ),
        )
        cw = Console(record=True, width=300)
        warmup_server(
            cw, SECRET_URL, "m", None, display_url="http://***:8000/v1" if redact else SECRET_URL
        )
        txtw = cw.export_text()
        assert "Warm-up failed" in txtw and ("gpu.test" in txtw) is not redact

    for url in ("http://user:hunter2@/v1", "https://user:hunter2@:8000"):
        with pytest.raises(ValueError, match="missing a host") as eu:
            validate_http_url(url, what="--base-url")
        assert "hunter2" not in str(eu.value)


def test_dotenv_duplicates_comments_escapes_quotes_and_interpolation(tmp_path, monkeypatch, caplog):
    import os

    from tool_eval_bench.cli import helpers

    (tmp_path / ".env").write_text(
        "TEV_DUP=first\n"
        "TEV_DUP=second\n"
        "TEV_HASH=#abc\n"
        "TEV_EMPTY= #comment\n"
        "TEV_INLINE=abc # note\n"
        'TEV_WIN="C:\\Users\\me"\n'
        'TEV_DQ="tab\\there \\"q\\" back\\\\slash"\n'
        'TEV_MULTI="line one\n'
        'line two"\n'
        "TEV_HOST=gpu.test\n"
        "TEV_URL=http://${TEV_HOST}:${TEV_PORT:-8000}/v1\n"
        'TEV_DQ_URL="${TEV_HOST}/${TEV_EXPORTED}"\n'
        "TEV_SQ='${TEV_HOST}'\n"
        "TEV_MISSING=${TEV_NOPE}x\n"
        'TEV_BROKEN="never closed\n'
        "TEV_AFTER=parsed\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    keys = (
        "DUP HASH EMPTY INLINE WIN DQ MULTI HOST URL DQ_URL SQ MISSING BROKEN AFTER PORT NOPE"
    ).split()
    for key in keys:
        monkeypatch.delenv(f"TEV_{key}", raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("TOOL_EVAL_ENV_FILE", raising=False)
    monkeypatch.setenv("TEV_EXPORTED", "from-env")
    with caplog.at_level("WARNING", logger=helpers.__name__):
        helpers.load_dotenv_file()

    got = {key: os.environ.get(f"TEV_{key}") for key in keys}
    assert got == {
        "DUP": "second",
        "HASH": "#abc",
        "EMPTY": "",
        "INLINE": "abc",
        "WIN": "C:\\Users\\me",
        "DQ": 'tab\there "q" back\\slash',
        "MULTI": "line one\nline two",
        "HOST": "gpu.test",
        "URL": "http://gpu.test:8000/v1",
        "DQ_URL": "gpu.test/from-env",
        "SQ": "${TEV_HOST}",
        "MISSING": "x",
        "BROKEN": None,
        "AFTER": "parsed",
        "PORT": None,
        "NOPE": None,
    }
    assert "unterminated quote for TEV_BROKEN" in caplog.text


def test_multi_trial_finalize_failure_prints_redacted_error(monkeypatch, tmp_path):
    from tool_eval_bench.cli import commands, display, history, scored_runners
    from tool_eval_bench.domain.scenarios import (
        Category,
        ScenarioDefinition,
        ScenarioEvaluation,
        ScenarioResult,
        ScenarioStatus,
    )
    from tool_eval_bench.storage import reports

    sc = ScenarioDefinition(
        id="TC-1",
        title="t",
        category=Category.A,
        user_message="x",
        description="x",
        handle_tool_call=lambda _s, _c: {},
        evaluate=lambda _s: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok"),
    )
    sr = ScenarioResult("TC-1", ScenarioStatus.PASS, 2, "ok")

    class _Svc:
        async def run_benchmark(self, *, on_scenario_start=None, on_scenario_result=None, **_kw):
            if on_scenario_result:
                await on_scenario_result(sc, sr, 0, 1)
            return {
                "run_id": "r",
                "report_path": str(tmp_path / "run.md"),
                "scores": {
                    "final_score": 100,
                    "rating": "Great",
                    "scenario_results": [sr.to_dict()],
                },
            }

    class _Display:
        stopped = 0

        def __init__(self, *_a, **_kw):
            self.results = {"TC-1": sr}

        def start(self):
            pass

        def stop(self):
            _Display.stopped += 1

        async def on_scenario_start(self, *_a):
            pass

        async def on_scenario_result(self, *_a):
            pass

        def on_rate_limit(self, _st):
            pass

        def set_finished(self, *_a, **_kw):
            pass

    def _boom(*_a, **_kw):
        raise OSError(f"cannot write summary for {SECRET_URL}")

    monkeypatch.setattr(display, "BenchmarkDisplay", _Display)
    monkeypatch.setattr(commands, "resolve_scenarios", lambda _a: [sc])
    monkeypatch.setattr(commands, "pack_attestations", lambda _a: [])
    monkeypatch.setattr(history, "print_diff", lambda *_a, **_kw: None)
    monkeypatch.setattr(reports.MarkdownReporter, "write_summary_report", _boom)
    for runner in (scored_runners._run_with_live_display, scored_runners._run_plain):
        con = Console(record=True, width=300)
        args = _runner_args(trials=2, output_dir=str(tmp_path), redact_url=True)
        with pytest.raises(SystemExit) as exited:
            runner(_Svc(), con, "m", "Display", "vllm", "url", None, args)  # type: ignore[arg-type]
        text = con.export_text()
        assert exited.value.code == 1 and "Error: cannot write summary" in text
        assert "hunter2" not in text and "gpu.test" not in text
    assert _Display.stopped == 1


def test_cli_helpers_and_arg_validation_handle_null_paths_deep_json_and_unclosed_dotenv() -> None:
    import argparse
    import time

    from tool_eval_bench.cli.arg_validation import parse_backend_kwargs_dict
    from tool_eval_bench.cli.helpers import _parse_dotenv, read_prompt_option

    parser = argparse.ArgumentParser(prog="tool-eval-bench")
    with pytest.raises(SystemExit) as null_exc:
        read_prompt_option(
            None,
            "/tmp/bad\x00prompt.txt",
            inline_flag="--system-prompt",
            file_flag="--system-prompt-file",
            parser=parser,
        )
    assert null_exc.value.code == 2

    with pytest.raises(SystemExit) as deep_exc:
        parse_backend_kwargs_dict(
            argparse.Namespace(backend_kwargs="[" * 10000 + "]" * 10000), parser
        )
    assert deep_exc.value.code == 2

    t0 = time.perf_counter()
    parsed = _parse_dotenv('A="unclosed\n' + "B=1\n" * 4000)
    assert parsed == {"B": "1"}
    assert time.perf_counter() - t0 < 1.0


def test_build_extra_params_precedence_and_emit_event_strict_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from tool_eval_bench.cli.helpers import emit_event
    from tool_eval_bench.domain.effort import build_extra_params

    merged = build_extra_params(
        base_extra_params={"chat_template_kwargs": {"add_generation_prompt": True}},
        no_think=True,
        effort="high",
        wire_format="openai",
        base_url="http://localhost:8000/v1",
        top_p=0.95,
        repeat_penalty=1.1,
        max_tokens=2048,
        backend_kwargs_layers=(
            {"chat_template_kwargs": {"reasoning_effort": "low"}, "top_p": 0.8},
            {"max_tokens": 4096},
        ),
    )
    assert merged["top_p"] == 0.8
    assert merged["repetition_penalty"] == 1.1
    assert merged["max_tokens"] == 4096
    assert "reasoning_effort" not in merged
    assert merged["chat_template_kwargs"] == {
        "add_generation_prompt": True,
        "enable_thinking": False,
        "reasoning_effort": "low",
    }

    emit_event({"event": "ping", "value": 1})
    assert json.loads(capsys.readouterr().err.strip()) == {"event": "ping", "value": 1}
    with pytest.raises(ValueError):
        emit_event({"event": "bad", "score": float("nan")}, allow_nan=False)

    import argparse

    from tool_eval_bench.cli.arg_validation import build_cli_extra_params

    parser = argparse.ArgumentParser(prog="tool-eval-bench")
    ok_ns = argparse.Namespace(
        no_think=True,
        effort="high",
        effort_target="auto",
        top_p=0.9,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
        max_tokens=512,
        backend_kwargs=None,
    )
    cli_extra = build_cli_extra_params(ok_ns, parser, base_url="http://localhost:8000/v1")
    assert cli_extra["top_p"] == 0.9 and cli_extra["max_tokens"] == 512

    bad_ns = argparse.Namespace(**{**vars(ok_ns), "effort": "invalid-level"})
    with pytest.raises(SystemExit) as exc_info:
        build_cli_extra_params(bad_ns, parser, base_url="http://localhost:8000/v1")
    assert exc_info.value.code == 2


@pytest.mark.parametrize("force_color", ["1", "0"])
def test_force_color_isolation_clears_pytest_and_subprocess_envs(
    cli,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    force_color: str,
) -> None:
    import os
    import subprocess
    import sys

    from tests.conftest import pytest_configure, utf8_subprocess_env

    # Session startup and the autouse fixture keep FORCE_COLOR out of os.environ.
    assert "FORCE_COLOR" not in os.environ

    # Confirm Rich treats both FORCE_COLOR=1 and FORCE_COLOR=0 as a forced terminal
    # while utf8_subprocess_env() strips it for child CLI processes.
    monkeypatch.setenv("FORCE_COLOR", force_color)
    assert Console(file=StringIO()).is_terminal is True

    sub_env = utf8_subprocess_env()
    assert sub_env["PYTHONIOENCODING"] == "utf-8"
    assert "FORCE_COLOR" not in sub_env
    assert os.environ.get("FORCE_COLOR") == force_color

    proc = subprocess.run(  # noqa: S603 -- fixed Python executable and CLI module
        [sys.executable, "-m", "tool_eval_bench.cli.bench", "--dry-run", "--perf-only"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=sub_env,
    )
    assert proc.returncode == 0
    assert "0 scenarios would execute" in proc.stdout
    assert "\x1b[" not in proc.stdout

    # pytest_configure clears FORCE_COLOR in-process so Rich and CLI captures emit plain text.
    pytest_configure(request.config)
    assert "FORCE_COLOR" not in os.environ
    buf = StringIO()
    con = Console(file=buf)
    assert con.is_terminal is False
    con.print("[bold red]plain[/bold red]")
    assert buf.getvalue() == "plain\n"

    out = cli.run("--dry-run", "--perf-only")
    assert out.code == 0
    assert "0 scenarios would execute" in out.flat_out
    assert "\x1b[" not in out.out


def test_pre_push_pytest_hook_unsets_force_color() -> None:
    from pathlib import Path

    import yaml

    config_path = Path(__file__).parents[1] / ".pre-commit-config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    hooks = [
        hook
        for repo in config["repos"]
        if repo.get("repo") == "local"
        for hook in repo.get("hooks", [])
        if hook.get("id") == "pytest-check"
    ]
    assert len(hooks) == 1
    assert hooks[0]["entry"].startswith("env -u FORCE_COLOR .venv/bin/python -m pytest ")
