"""``--perf-preset``: grid resolution, flag precedence, the long preset's two passes."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tests._mode_harness import mode_args, mode_context, mode_target
from tests.conftest import open_repository
from tests.test_e2e import SmokeMockAdapter
from tool_eval_bench.application import run_queries
from tool_eval_bench.application import service as service_module
from tool_eval_bench.application.run_config import build_run_config
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli import dispatch, helpers, perf, perf_mode, session_setup, spec_bench
from tool_eval_bench.cli.headless import HeadlessConsole
from tool_eval_bench.cli.history import print_history
from tool_eval_bench.cli.leaderboard import export_runs
from tool_eval_bench.cli.legacy_parser import _make_parser
from tool_eval_bench.cli.perf import PerfPassFailed, _BenchyProgressTracker, run_llama_benchy
from tool_eval_bench.cli.scored_run import ScoredRun
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.runner import llama_benchy
from tool_eval_bench.runner.perf_presets import (
    CHAT_TEMPLATE_HEADROOM,
    PerfPass,
    depth0_speeds,
    estimate_pass_seconds,
    failed_cell_count,
    format_duration,
    plan_perf,
)
from tool_eval_bench.runner.throughput import ThroughputSample
from tool_eval_bench.storage.reports._common import benchy_tokens_label
from tool_eval_bench.utils.fingerprint import with_config_fingerprint

LONG_DEPTHS = (16384, 32768, 65536, 131072)


def test_plan_perf_presets_and_window_fit() -> None:
    short = plan_perf("short")
    assert (short.pp, short.tg, short.runs) == (2048, 128, 3) and short.passes == (
        PerfPass((0, 4096, 8192), (1, 2, 4)),
    )
    assert (short.depths, short.concurrency) == ([0, 4096, 8192], [1, 2, 4]) and plan_perf(
        "short", context_window=4096
    ).depths == [0, 4096, 8192]

    lp = plan_perf("long")
    assert lp.passes == (
        PerfPass((0,), (1, 2, 4)),
        PerfPass(LONG_DEPTHS, (1,), prefix_caching=True),
    )
    assert (lp.depths, lp.concurrency, lp.dropped_depths) == ([0, *LONG_DEPTHS], [1, 2, 4], ())

    for preset in ("short", "long"):
        ov = plan_perf(preset, pp=512, tg=64, runs=5, depths=[0, 2048], concurrency=[1, 8])
        assert (ov.pp, ov.tg, ov.runs, ov.depths, ov.concurrency, ov.stored_preset) == (
            512,
            64,
            5,
            [0, 2048],
            [1, 8],
            "custom",
        )

    for overrides in [
        {},
        {"pp": 2048, "tg": 128, "depths": [0, 4096, 8192], "concurrency": [1, 2, 4]},
        {"runs": 1},
        {"context_window": 2000},
    ]:
        assert plan_perf("short", **overrides).stored_preset == "short"
    for preset, overrides in [
        ("short", {"pp": 512}),
        ("short", {"depths": [0]}),
        ("long", {"concurrency": [1]}),
    ]:
        assert plan_perf(preset, **overrides).stored_preset == "custom"
    assert plan_perf("long", context_window=40000).stored_preset == "long"

    no_c1 = plan_perf("long", concurrency=[2, 4])
    assert no_c1.passes[0] == PerfPass((0,), (2, 4)) and no_c1.passes[1].depths == (0, *LONG_DEPTHS)

    w65k = plan_perf("long", context_window=65536)
    assert (w65k.passes[1].depths, w65k.dropped_depths, w65k.context_window) == (
        (16384, 32768),
        (65536, 131072),
        65536,
    )

    for slack, kept in [(0, True), (-1, False)]:
        assert (
            32768
            in plan_perf(
                "long",
                depths=[32768],
                context_window=32768 + 2048 + 128 + CHAT_TEMPLATE_HEADROOM + slack,
            ).depths
        ) is kept

    w8k = plan_perf("long", context_window=8192)
    assert (w8k.passes, w8k.dropped_depths, w8k.request_fits) == (
        (PerfPass((0,), (1, 2, 4)),),
        LONG_DEPTHS,
        True,
    )

    for conc in (None, [2, 4]):
        ovf = plan_perf("long", concurrency=conc, context_window=2000)
        assert (
            ovf.passes[0].depths == (0,)
            and 0 not in ovf.dropped_depths
            and ovf.dropped_depths == LONG_DEPTHS
            and ovf.request_fits is False
        )

    for win, fits in [(None, True), (2048 + 128 + 256, True), (2431, False)]:
        assert plan_perf("short", context_window=win).request_fits is fits

    ran = plan_perf("long").first_passes(1)
    assert (ran.passes, ran.depths, ran.concurrency) == (
        (PerfPass((0,), (1, 2, 4)),),
        [0],
        [1, 2, 4],
    )
    with pytest.raises(ValueError, match="Unknown perf preset"):
        plan_perf("medium")


def _sample(**fields: Any) -> ThroughputSample:
    values: dict[str, Any] = {
        "pp_tokens": 2048,
        "tg_tokens": 128,
        "depth": 0,
        "concurrency": 1,
        "ttft_ms": 500.0,
        "total_ms": 3000.0,
        "pp_tps": 4000.0,
        "tg_tps": 50.0,
        "requested_pp": 2048,
        "calibration_confidence": "llama-benchy",
    }
    values.update(fields)
    return ThroughputSample(**values)


def _command(**kwargs: Any) -> list[str]:
    head, tail = llama_benchy._build_command_parts("http://host:8000", "m", **kwargs)
    return [*head, *tail]


@pytest.fixture
def benchy_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_benchy, "_find_llama_benchy", lambda: "llama-benchy")


def _entry(concurrency: int, tg_req: float) -> dict[str, Any]:
    return {
        "concurrency": concurrency,
        "context_size": 0,
        "prompt_size": 2048,
        "response_size": 128,
        "pp_throughput": {"mean": 4000.0},
        "tg_throughput": {"mean": 90.0},
        "pp_req_throughput": {"mean": 2000.0},
        "tg_req_throughput": {"mean": tg_req},
        "e2e_ttft": {"mean": 500.0},
    }


def test_estimate_benchy_commands_and_failures(
    monkeypatch: pytest.MonkeyPatch, benchy_on_path: None
) -> None:
    assert depth0_speeds(
        [
            _sample(concurrency=2, pp_tps=9000.0),
            _sample(error="HTTP 500"),
            _sample(depth=4096, pp_tps=1.0),
            _sample(pp_tps=4000.0, tg_tps=50.0),
        ]
    ) == (4000.0, 50.0)
    assert depth0_speeds([_sample(concurrency=2)]) is None
    assert estimate_pass_seconds(
        PerfPass((0, 8000), (1,), prefix_caching=True),
        pp=2000,
        tg=100,
        runs=3,
        pp_tps=1000,
        tg_tps=50,
    ) == pytest.approx((4 + 14) * 4)
    assert estimate_pass_seconds(
        PerfPass((8000,), (1,)), pp=2000, tg=100, runs=1, pp_tps=1000, tg_tps=50
    ) == pytest.approx(12 * 2)
    assert (
        estimate_pass_seconds(
            PerfPass((0, 4096), (1, 2)), pp=512, tg=128, runs=2, pp_tps=0.0, tg_tps=50.0
        )
        == 0.0
    )
    assert (
        estimate_pass_seconds(
            PerfPass((0, 4096), (1, 2)), pp=512, tg=128, runs=2, pp_tps=500.0, tg_tps=0.0
        )
        == 0.0
    )
    for sec, txt in [(0.2, "1 s"), (45, "45 s"), (600, "10 min"), (7200, "2.0 h")]:
        assert format_duration(sec) == txt

    cmd = _command(enable_prefix_caching=True)
    assert (
        cmd.count("--enable-prefix-caching") == 1
        and "cache_prompt=true" in cmd
        and "--enable-prefix-caching" not in _command()
    )
    assert (
        _command(enable_prefix_caching=True, extra_args=["--enable-prefix-caching"]).count(
            "--enable-prefix-caching"
        )
        == 1
    )

    conc_s = llama_benchy._parse_benchmark_entry(_entry(4, 25.0))
    assert (conc_s.tg_tps, conc_s.tg_req_tps, conc_s.to_result()["tg_req_tps"]) == (
        90.0,
        25.0,
        25.0,
    )
    for c_lvl, tgr in [(1, 45.0), (4, 0.0)]:
        om = llama_benchy._parse_benchmark_entry(_entry(c_lvl, tgr))
        assert om.tg_req_tps is None and "tg_req_tps" not in om.to_result()

    monkeypatch.setattr(llama_benchy, "is_available", lambda: True)
    monkeypatch.setattr(perf, "_resolve_benchy_tokenizer", lambda *_a, **_kw: None)
    for err, intr, txt in [
        (RuntimeError("HTTP 400"), False, "llama-benchy error"),
        (KeyboardInterrupt(), True, "Interrupted."),
        (OSError("killed"), False, "Error: killed"),
        (RuntimeError("bad [/] value [bold]x"), False, "bad [/] value [bold]x"),
    ]:

        async def _stop(*_a: Any, _e=err, **_kw: Any) -> None:
            raise _e

        monkeypatch.setattr(llama_benchy, "run_llama_benchy", _stop)
        con = Console(record=True, width=200)
        with pytest.raises(PerfPassFailed) as failed:
            perf.run_llama_benchy(
                con, "m", "M", "url", None, pp=[1], tg=[1], depths=[0], concurrency_levels=[1]
            )
        assert failed.value.interrupted is intr
        con.print(failed.value.markup)
        assert txt in con.export_text()

    assert (
        failed_cell_count(
            [
                _sample(depth=16384, is_context_prefill=True, error="HTTP 500"),
                _sample(depth=16384, error="HTTP 500"),
                _sample(depth=32768, is_context_prefill=True),
                _sample(depth=32768, error="HTTP 500"),
                _sample(depth=0, concurrency=2),
            ]
        )
        == 2
    )
    assert failed_cell_count([]) == 0
    assert (
        benchy_tokens_label(_sample(depth=16384, requested_depth=16384, is_context_prefill=True))
        == "16384+128"
        and benchy_tokens_label(_sample(depth=16384, requested_depth=16384)) == "2048+128"
    )

    parsed = _make_parser().parse_args(["--perf"])
    assert (
        parsed.perf_preset == "short"
        and (parsed.pp, parsed.tg, parsed.depth, parsed.concurrency, parsed.benchy_runs)
        == (None,) * 5
    )


def test_unknown_preset_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _make_parser().parse_args(["--perf", "--perf-preset", "huge"])
    assert "invalid choice" in capsys.readouterr().err


def _target(flags: list[str], tmp_path: Path, run_context: RunContext | None = None) -> Any:
    return session_setup._Target(
        args=_make_parser().parse_args([*flags, "--output-dir", str(tmp_path)]),
        parser=argparse.ArgumentParser(),
        console=Console(record=True, width=200),
        model="m",
        display_name="Model",
        backend="vllm",
        base_url="http://bench.test/v1",
        display_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        extra_params={},
        run_context=run_context,
    )


class _Benchy:
    def __init__(
        self,
        *,
        fail_first_pass: bool = False,
        raise_on_call: int | None = None,
        interrupted: bool = False,
        cached_rows: bool = False,
        fail_depth_pass: bool = False,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        (
            self.fail_first_pass,
            self.raise_on_call,
            self.interrupted,
            self.cached_rows,
            self.fail_depth_pass,
        ) = fail_first_pass, raise_on_call, interrupted, cached_rows, fail_depth_pass

    def __call__(self, *_a: Any, **kwargs: Any) -> list[ThroughputSample]:
        self.calls.append(kwargs)
        if len(self.calls) == self.raise_on_call:
            raise PerfPassFailed(
                "\n[bold red]Interrupted.[/]"
                if self.interrupted
                else "llama-benchy error: HTTP 400 from http://secret.test/v1",
                interrupted=self.interrupted,
            )
        failing = (self.fail_first_pass and len(self.calls) == 1) or (
            self.fail_depth_pass and len(self.calls) == 2
        )
        error = "HTTP 503" if failing else None
        phases = [True, False] if self.cached_rows and kwargs["enable_prefix_caching"] else [False]
        return [
            _sample(depth=d, concurrency=lvl, requested_depth=d, error=error, is_context_prefill=p)
            for d in kwargs["depths"]
            for lvl in kwargs["concurrency_levels"]
            for p in phases
        ]


@pytest.fixture(autouse=True)
def tokenizer_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    lookups: list[str | None] = []
    monkeypatch.setattr(
        perf,
        "_resolve_benchy_tokenizer",
        lambda *a, **_kw: (lookups.append(a[-1]), "/tokenizers/m")[1],
    )
    return lookups


@pytest.fixture
def persisted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(run_queries, "persist_run", rows.append)
    return rows


def _context(max_model_len: int) -> RunContext:
    return RunContext(
        "0.0.0",
        None,
        "host",
        "Linux",
        "3.13.0",
        "m",
        "vllm",
        "http://bench.test/v1",
        max_model_len=max_model_len,
    )


def test_long_short_and_failure_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],
    tokenizer_lookups: list[str | None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    b_long = _Benchy()
    monkeypatch.setattr(perf, "run_llama_benchy", b_long)
    t_long = _target(["--perf-only", "--perf-preset", "long"], tmp_path / "l1", _context(40000))
    samples, finished = perf_mode._run_throughput_mode(t_long)
    assert finished is True and [
        (c["depths"], c["concurrency_levels"], c["enable_prefix_caching"]) for c in b_long.calls
    ] == [([0], [1, 2, 4], False), ([16384, 32768], [1], True)]
    assert [(s.depth, s.concurrency) for s in samples] == [
        (0, 1),
        (0, 2),
        (0, 4),
        (16384, 1),
        (32768, 1),
    ]
    row = persisted.pop()
    assert (
        row["config"]["perf_preset"] == "long"
        and row["config"]["depths"] == [0, 16384, 32768]
        and len(row["scores"]["results"]) == 5
    )
    out_long = t_long.console.export_text()
    assert (
        "Skipping depths 65,536 and 131,072 in the depth pass" in out_long
        and "Depth pass estimate: at least" in out_long
    )
    assert tokenizer_lookups == [None] and [c["tokenizer"] for c in b_long.calls] == [
        "/tokenizers/m",
        "/tokenizers/m",
    ]

    b_unk = _Benchy()
    monkeypatch.setattr(perf, "run_llama_benchy", b_unk)
    t_unk = _target(["--perf", "--perf-preset", "long"], tmp_path / "l2")
    perf_mode._run_throughput_mode(t_unk)
    assert (
        b_unk.calls[1]["depths"] == list(LONG_DEPTHS)
        and "context window is unknown" in t_unk.console.export_text()
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy())
    t_small = _target(["--perf", "--perf-preset", "long"], tmp_path / "l3", _context(2000))
    perf_mode._run_throughput_mode(t_small)
    out_small = t_small.console.export_text()
    assert (
        "does not fit the 2,000-token context window, so even depth-0" in out_small
        and "Skipping depth 0" not in out_small
    )

    b_short = _Benchy()
    monkeypatch.setattr(perf, "run_llama_benchy", b_short)
    tokenizer_lookups.clear()
    perf_mode._run_throughput_mode(
        _target(
            [
                "--perf",
                "--pp",
                "512",
                "--depth",
                "0,1024",
                "--concurrency",
                "2",
                "--benchy-runs",
                "1",
            ],
            tmp_path / "s1",
        )
    )
    (sc_call,) = b_short.calls
    assert (
        sc_call["pp"],
        sc_call["tg"],
        sc_call["depths"],
        sc_call["concurrency_levels"],
        sc_call["runs"],
        sc_call["enable_prefix_caching"],
        sc_call["tokenizer"],
    ) == ([512], [128], [0, 1024], [2], 1, False, None) and tokenizer_lookups == []

    b_f1 = _Benchy(fail_first_pass=True)
    monkeypatch.setattr(perf, "run_llama_benchy", b_f1)
    t_f1 = _target(["--perf", "--perf-preset", "long"], tmp_path / "f1")
    s_f1, _ = perf_mode._run_throughput_mode(t_f1)
    assert (
        len(b_f1.calls) == 1
        and all(s.error for s in s_f1)
        and "Skipping the depth pass" in t_f1.console.export_text()
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(fail_first_pass=True))
    with pytest.raises(SystemExit) as ex_f1:
        perf_mode._run_throughput_mode(
            _target(["--perf-only", "--perf-preset", "long"], tmp_path / "f2")
        )
    r_f1 = persisted.pop()
    assert (
        ex_f1.value.code == 1
        and "passes" not in r_f1["config"]
        and (r_f1["config"]["depths"], r_f1["config"]["concurrency"]) == ([0], [1, 2, 4])
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=2))
    t_dp_only = _target(
        ["--perf-only", "--perf-preset", "long", "--depth", "16384,32768"], tmp_path / "dp1"
    )
    with pytest.raises(SystemExit) as ex_dp:
        perf_mode._run_throughput_mode(t_dp_only)
    r_dp = persisted.pop()
    assert (
        ex_dp.value.code == 1
        and r_dp["status"] == "failed"
        and r_dp["scores"]["incomplete"] is True
        and len(r_dp["config"]["passes"]) == 2
    )
    assert {k: r_dp["scores"][k] for k in ("samples", "successful", "failed")} == {
        "samples": 5,
        "successful": 3,
        "failed": 2,
    }
    out_dp = t_dp_only.console.export_text()
    assert "Pass 2 stopped" in out_dp and "counting its 2 cell(s) as failed" in out_dp

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=2))
    s_dp, fin_dp = perf_mode._run_throughput_mode(
        _target(["--perf", "--perf-preset", "long", "--depth", "16384"], tmp_path / "dp2")
    )
    assert (
        fin_dp is False
        and persisted == []
        and [(s.depth, s.concurrency, bool(s.error)) for s in s_dp]
        == [(0, 1, False), (0, 2, False), (0, 4, False), (16384, 1, True)]
    )
    assert "secret.test" not in (s_dp[-1].error or "") and (s_dp[-1].error or "").startswith(
        "pp2048 tg128 @ d16384 c1: not measured"
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=2))
    t_hd = dataclasses.replace(
        _target(["--perf", "--perf-preset", "long", "--depth", "16384"], tmp_path / "hd"),
        console=HeadlessConsole(),
    )
    with caplog.at_level(logging.WARNING, logger=dispatch.logger.name):
        perf_mode._run_throughput_mode(t_hd)
    msgs = [r.getMessage() for r in caplog.records]
    stopped = next(m for m in msgs if "Pass 2 stopped" in m)
    assert (
        "HTTP 400" in stopped
        and "[" not in stopped
        and any("Throughput: 1 cell(s) failed, the sweep is incomplete" in m for m in msgs)
        and t_hd.args._perf_incomplete is True
        and t_hd.args._perf_preset == "custom"
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=2, interrupted=True))
    t_int = _target(["--perf", "--perf-preset", "long", "--depth", "16384"], tmp_path / "i1")
    with pytest.raises(SystemExit) as ex_int:
        perf_mode._run_throughput_mode(t_int)
    assert ex_int.value.code == 1
    saved = persisted.pop()
    assert saved["scores"]["incomplete"] is True
    out_int = t_int.console.export_text()
    assert out_int.count("Interrupted.") == 1 and "The tool-call scenarios were not run." in out_int

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=2, interrupted=True))
    t_int_only = _target(
        ["--perf-only", "--perf-preset", "long", "--depth", "16384"], tmp_path / "i2"
    )
    with pytest.raises(SystemExit):
        perf_mode._run_throughput_mode(t_int_only)
    persisted.pop()
    out_io = t_int_only.console.export_text()
    assert "The finished throughput passes are saved." in out_io and "scenarios" not in out_io

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=1))
    t_fp1 = _target(["--perf-only", "--perf-preset", "long"], tmp_path / "fp1")
    with pytest.raises(SystemExit) as ex_fp1:
        perf_mode._run_throughput_mode(t_fp1)
    assert ex_fp1.value.code == 1 and persisted == [] and "HTTP 400" in t_fp1.console.export_text()

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=1))
    t_fp2 = _target(["--perf", "--perf-preset", "long"], tmp_path / "fp2")
    s_fp2, fin_fp2 = perf_mode._run_throughput_mode(t_fp2)
    assert (
        fin_fp2 is False
        and persisted == []
        and t_fp2.args._perf_incomplete is True
        and len(s_fp2) == 3
        and all(s.error for s in s_fp2)
    )
    out_fp2 = t_fp2.console.export_text()
    assert "Throughput pass stopped" in out_fp2 and "The scored run records this" in out_fp2

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=1, interrupted=True))
    with pytest.raises(SystemExit) as ex_fp3:
        perf_mode._run_throughput_mode(
            _target(["--perf", "--perf-preset", "long"], tmp_path / "fp3")
        )
    assert ex_fp3.value.code == 1 and persisted == []

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy())
    perf_mode._run_throughput_mode(
        _target(["--perf-only", "--perf-preset", "long", "--depth", "16384"], tmp_path / "cust")
    )
    r_cust = persisted.pop()
    assert (
        r_cust["config"]["perf_preset"] == "custom"
        and r_cust["status"] == "completed"
        and "incomplete" not in r_cust["scores"]
        and "failed" not in r_cust["scores"]
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(cached_rows=True, fail_depth_pass=True))
    t_cc = _target(
        ["--perf-only", "--perf-preset", "long", "--depth", "16384,32768,65536"], tmp_path / "cc1"
    )
    with pytest.raises(SystemExit):
        perf_mode._run_throughput_mode(t_cc)
    r_cc = persisted.pop()
    assert {k: r_cc["scores"][k] for k in ("samples", "successful", "failed")} == {
        "samples": 9,
        "successful": 3,
        "failed": 3,
    } and r_cc["status"] == "failed"
    assert (
        "incomplete" not in r_cc["scores"]
        and "Throughput benchmark failed in 3 cell(s)." in t_cc.console.export_text()
    )

    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(cached_rows=True, fail_depth_pass=True))
    t_cc2 = _target(["--perf", "--perf-preset", "long", "--depth", "16384,32768"], tmp_path / "cc2")
    assert (
        perf_mode._run_throughput_mode(t_cc2)[1] is False
        and "Throughput: 2 cell(s) failed. The scored run records this"
        in t_cc2.console.export_text()
        and t_cc2.args._perf_incomplete is False
    )


def _stored_fingerprint(flags: list[str], tmp_path: Path) -> tuple[dict[str, Any], str]:
    config = perf_mode._throughput_config(_target(flags, tmp_path))
    return config, with_config_fingerprint({k: v for k, v in config.items() if k != "perf_preset"})[
        "config_fingerprint"
    ]


def test_fingerprints_spec_bench_and_scored_perf_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    default, default_fp = _stored_fingerprint(["--perf-only"], tmp_path / "fp_a")
    explicit, explicit_fp = _stored_fingerprint(
        [
            "--perf-only",
            "--pp",
            "2048",
            "--tg",
            "128",
            "--depth",
            "0,4096,8192",
            "--concurrency",
            "1,2,4",
            "--benchy-runs",
            "3",
        ],
        tmp_path / "fp_b",
    )
    assert (
        default == explicit
        and default_fp == explicit_fp
        and "passes" not in default
        and default_fp
        != _stored_fingerprint(["--perf-only", "--perf-preset", "long"], tmp_path / "fp_c")[1]
    )

    captured: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    monkeypatch.setattr(
        spec_bench,
        "run_spec_bench",
        lambda *_a, **kw: (captured.update(kw), (_ for _ in ()).throw(_Stop()))[1],
    )
    with pytest.raises(_Stop):
        dispatch._run_spec_bench_mode(
            _target(["--spec-bench", "--perf-preset", "long"], tmp_path / "sb")
        )
    assert (captured["pp"], captured["tg"], captured["depths"]) == (2048, 128, [0, 4096, 8192])

    req_perf = ScoredRun.from_args(
        _make_parser().parse_args(["--perf", "--perf-preset", "long"]),
        model="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        scenarios=[],
        extra_params=None,
        scenario_packs=None,
    )
    req_nop = ScoredRun.from_args(
        _make_parser().parse_args(["--perf-preset", "long"]),
        model="m",
        backend="vllm",
        base_url="http://bench.test/v1",
        api_key=None,
        wire_format="openai",
        scenarios=[],
        extra_params=None,
        scenario_packs=None,
    )
    assert (
        req_perf.service_kwargs()["perf_preset"] == "long"
        and req_nop.perf_preset is None
        and "perf_preset"
        not in build_run_config(req_perf.run_settings(), scenarios=[], metadata={})
    )

    for pflags, stored, passes in [
        ([], "short", 0),
        (["--perf-preset", "long"], "long", 2),
        (["--perf-preset", "long", "--depth", "16384"], "custom", 2),
    ]:
        r = _scored_perf_row(monkeypatch, tmp_path / f"sc_{stored}", _Benchy(), pflags)
        capsys.readouterr()
        assert (
            r["config"]["perf_preset"] == stored
            and len(r["config"].get("perf_passes") or []) == passes
        )
        assert (
            r["scores"]["throughput"]["samples"] > 0
            and r["scores"]["throughput"]["failed"] == 0
            and "incomplete" not in r["scores"]["throughput"]
        )

    clean = _scored_perf_row(monkeypatch, tmp_path / "clean", _Benchy(), [])
    capsys.readouterr()
    failed = _scored_perf_row(
        monkeypatch,
        tmp_path / "failed",
        _Benchy(raise_on_call=2),
        ["--perf-preset", "long", "--depth", "16384,32768"],
    )
    out = " ".join(capsys.readouterr().out.split())
    assert (
        "Pass 2 stopped" in out
        and "2 cell(s) failed, the sweep is incomplete. The scored run records this" in out
    )
    assert (
        failed["scores"]["throughput"]["failed"],
        failed["scores"]["throughput"]["incomplete"],
    ) == (2, True) and len(failed["scores"]["throughput"]["results"]) == 3
    assert (
        failed["status"] == clean["status"] == "completed"
        and failed["config"]["config_fingerprint"] == clean["config"]["config_fingerprint"]
    )

    _scored_perf_row(
        monkeypatch,
        tmp_path / "js",
        _Benchy(raise_on_call=2),
        ["--perf-preset", "long", "--depth", "16384", "--json"],
    )
    cap = capsys.readouterr()
    json.loads(cap.out)
    assert any(
        "Pass 2 stopped" in ev.get("message", "")
        for ev in (json.loads(ln) for ln in cap.err.splitlines() if ln.startswith("{"))
        if ev.get("event") == "log"
    )


async def _no_metadata(*_args: Any) -> dict[str, Any]:
    return {}


def _scored_perf_row(
    monkeypatch: pytest.MonkeyPatch, run_dir: Path, benchy: _Benchy, flags: list[str]
) -> dict[str, Any]:
    for key in [k for k in os.environ if k.startswith("TOOL_EVAL_")]:
        monkeypatch.delenv(key)
    run_dir.mkdir(exist_ok=True)
    monkeypatch.chdir(run_dir)
    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(perf, "run_llama_benchy", benchy)
    monkeypatch.setattr(session_setup, "_build_run_context", lambda *a, **k: None)
    monkeypatch.setattr(service_module, "_collect_metadata_safe", _no_metadata)
    monkeypatch.setattr(BenchmarkService, "_adapter_for", lambda *_a, **_k: SmokeMockAdapter())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "--base-url",
            "http://localhost:9999",
            "--model",
            "perf-model",
            "--backend",
            "vllm",
            "--scenarios",
            "TC-01",
            "--perf",
            *flags,
            "--no-preflight",
            "--no-warmup",
            "--no-probe-engine",
            "--no-live",
            "--output-dir",
            str(run_dir / "runs"),
        ],
    )
    dispatch.main()
    (row,) = open_repository(db_path=str(run_dir / "data" / "benchmarks.sqlite")).list()
    return row


def test_failed_cell_count_preserves_distinct_label_pp_when_pp_tokens_zero() -> None:
    samples = [
        _sample(pp_tokens=0, requested_pp=512, error="failed"),
        _sample(pp_tokens=0, requested_pp=1024, error="failed"),
        _sample(pp_tokens=2048, requested_pp=0, depth=4096, error="failed"),
        _sample(pp_tokens=2048, requested_pp=2048, depth=4096, error="failed"),
    ]
    assert failed_cell_count(samples) == 3


def test_stored_perf_only_results_read_back_through_history_and_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def cell(**ov: Any) -> ThroughputSample:
        v: dict[str, Any] = {
            "pp_tokens": 2048,
            "tg_tokens": 128,
            "depth": 4096,
            "concurrency": 1,
            "ttft_ms": 480.25,
            "total_ms": 1830.5,
            "pp_tps": 4264.4,
            "tg_tps": 94.81,
            "requested_pp": 2048,
            "requested_depth": 4096,
            "calibration_confidence": "llama-benchy",
            "pp_estimated": True,
        }
        v.update(ov)
        return ThroughputSample(**v)

    assert cell(token_timestamps=[0.0, 0.5], draft_n=3).to_result() == {
        "requested_pp": 2048,
        "requested_depth": 4096,
        "pp_tokens": 2048,
        "tg_tokens": 128,
        "depth": 4096,
        "concurrency": 1,
        "ttft_ms": 480.25,
        "total_ms": 1830.5,
        "pp_tps": 4264.4,
        "tg_tps": 94.81,
        "pp_estimated": True,
        "calibration_confidence": "llama-benchy",
    }

    monkeypatch.chdir(tmp_path)
    ok = [cell(), cell(concurrency=4, pp_tps=9100.0, tg_tps=310.2, pp_estimated=False)]
    failed = ThroughputSample(
        concurrency=8,
        requested_pp=2048,
        error="Server error '503' for url 'http://user:secret@gpu-box.internal:8000/v1'",
    )
    monkeypatch.setattr(perf, "run_llama_benchy", lambda *a, **k: [ok[0], failed, ok[1]])
    with pytest.raises(SystemExit):
        perf_mode._run_throughput_mode(
            mode_target(mode_args(tmp_path / "runs", "--perf-only"), mode_context())
        )

    [listed] = run_queries.recent_runs()
    stored = run_queries.get_run(listed["run_id"])
    assert stored is not None
    sc = stored["scores"]
    assert (
        sc == listed["scores"]
        and (sc["samples"], sc["successful"], sc["failed"]) == (3, 2, 1)
        and sc["results"] == [s.to_result() for s in ok]
    )
    assert (
        sc["results"][0]["tg_tps"] == 94.81
        and sc["results"][0]["pp_estimated"] is True
        and "secret" not in json.dumps(stored)
        and all(r["concurrency"] != 8 for r in sc["results"])
    )

    console = Console(record=True, width=200)
    print_history(console)
    assert listed["run_id"] in console.export_text()
    capsys.readouterr()
    export_runs(Console(record=True), fmt="json")
    assert json.loads(capsys.readouterr().out) == []


def _benchy_sample(**overrides: object) -> Any:
    v: dict[str, Any] = {
        "pp_tokens": 100,
        "tg_tokens": 20,
        "depth": 1024,
        "concurrency": 2,
        "ttft_ms": 5.0,
        "total_ms": 100.0,
        "pp_tps": 1000.0,
        "tg_tps": 200.0,
        "requested_pp": 100,
        "requested_depth": 1024,
        "calibration_confidence": "heuristic",
    }
    v.update(overrides)
    return ThroughputSample(**v)


def test_llama_benchy_cli_success_and_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llama_benchy, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        run_llama_benchy(
            Console(), "m", "d", "url", None, pp=[1], tg=[1], depths=[0], concurrency_levels=[1]
        )

    ok, failed = (
        _benchy_sample(calibration_confidence="llama-benchy"),
        _benchy_sample(error="failed"),
    )

    async def fake_run(*args: object, on_progress=None, **kwargs: object):
        if on_progress is not None:
            on_progress(
                {
                    "type": "request_start",
                    "request_id": 1,
                    "prompt_size": 100,
                    "response_size": 20,
                    "context_size": 0,
                    "concurrency": 1,
                    "run_index": 1,
                }
            )
            on_progress({"type": "request_end", "request_id": 1})
            on_progress({"type": "bench_complete"})
        return llama_benchy.LlamaBenchyResult(version="1.2.3", latency_ms=2.0, samples=[ok, failed])

    monkeypatch.setattr(llama_benchy, "is_available", lambda: True)
    monkeypatch.setattr(llama_benchy, "run_llama_benchy", fake_run)
    console = Console(record=True, width=140)
    res = run_llama_benchy(
        console,
        "m",
        "Display",
        "url",
        None,
        pp=[100],
        tg=[20],
        depths=[0],
        concurrency_levels=[1],
        runs=1,
    )
    out = console.export_text()
    assert (
        res == [ok, failed]
        and all(x in out for x in ("llama-benchy 1.2.3", "Incomplete", "failed"))
        and "\u2713 Complete" not in out
    )


def test_benchy_progress_tracker_counts_measurement_runs() -> None:
    tracker = _BenchyProgressTracker()
    for rid in (10, 11, 12, 13):
        tracker.handle(
            {
                "type": "request_start",
                "request_id": rid,
                "prompt_size": 2048,
                "response_size": 128,
                "context_size": 0,
                "concurrency": 4,
                "run_index": 0,
            }
        )
        assert tracker.completed_runs == 0
        tracker.handle({"type": "request_end", "request_id": rid})
    assert tracker.completed_runs == 1 and "c4" in tracker.current_test

    for rid in (20, 21):
        tracker.handle(
            {
                "type": "request_start",
                "request_id": rid,
                "prompt_size": 2048,
                "response_size": 128,
                "context_size": 4096,
                "concurrency": 2,
                "run_index": 1,
            }
        )
        tracker.handle({"type": "request_end", "request_id": rid})
    assert tracker.completed_runs == 2

    big, rid = _BenchyProgressTracker(), 0
    for depth in (0, 4096, 8192):
        for conc in (1, 2, 4):
            for run_idx in (0, 1, 2):
                for _ in range(conc):
                    rid += 1
                    big.handle(
                        {
                            "type": "request_start",
                            "request_id": rid,
                            "prompt_size": 2048,
                            "response_size": 128,
                            "context_size": depth,
                            "concurrency": conc,
                            "run_index": run_idx,
                        }
                    )
                    big.handle({"type": "request_end", "request_id": rid})
    assert big.completed_runs == 27 and rid == 63

    legacy = _BenchyProgressTracker()
    legacy.handle({"type": "request_end"})
    legacy.handle({"type": "request_end"})
    assert legacy.completed_runs == 2


@pytest.mark.usefixtures("no_dns")
def test_llama_benchy_cli_progress_never_exceeds_total_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rich.progress as rich_progress

    depths, concurrency_levels, runs = [0, 4096], [1, 2, 4], 2
    total_runs, expected_ends = (
        len(depths) * len(concurrency_levels) * runs,
        len(depths) * runs * sum(concurrency_levels),
    )
    completed_values: list[float] = []
    real_update = rich_progress.Progress.update
    monkeypatch.setattr(
        rich_progress.Progress,
        "update",
        lambda self, tid, *a, **kw: (
            completed_values.append(float(kw["completed"])) if "completed" in kw else None,
            real_update(self, tid, *a, **kw),
        )[1],
    )
    ok = _benchy_sample(calibration_confidence="llama-benchy", depth=0, concurrency=1)
    after_first_c4: list[float] = []
    http_ends = {"n": 0}

    async def fake_run(*args: object, on_progress=None, **kwargs: object):
        assert on_progress is not None
        for rid in (1, 2, 3, 4):
            on_progress(
                {
                    "type": "request_start",
                    "request_id": rid,
                    "prompt_size": 2048,
                    "response_size": 128,
                    "context_size": 0,
                    "concurrency": 4,
                    "run_index": 0,
                }
            )
            on_progress({"type": "request_end", "request_id": rid})
        after_first_c4.append(completed_values[-1])
        rid = 4
        for depth in depths:
            for conc in concurrency_levels:
                for run_idx in range(runs):
                    if depth == 0 and conc == 4 and run_idx == 0:
                        continue
                    for _ in range(conc):
                        rid += 1
                        on_progress(
                            {
                                "type": "request_start",
                                "request_id": rid,
                                "prompt_size": 2048,
                                "response_size": 128,
                                "context_size": depth,
                                "concurrency": conc,
                                "run_index": run_idx,
                            }
                        )
                        on_progress({"type": "request_end", "request_id": rid})
        on_progress({"type": "bench_complete", "status": "ok"})
        http_ends["n"] = rid
        return llama_benchy.LlamaBenchyResult(version="0.4.0", latency_ms=1.0, samples=[ok])

    monkeypatch.setattr(llama_benchy, "is_available", lambda: True)
    monkeypatch.setattr(llama_benchy, "run_llama_benchy", fake_run)
    res = run_llama_benchy(
        Console(record=True, width=140),
        "Laguna-S-2.1",
        "Laguna-S-2.1",
        "http://test/v1",
        None,
        pp=[2048],
        tg=[128],
        depths=depths,
        concurrency_levels=concurrency_levels,
        runs=runs,
        tokenizer="fake/tokenizer",
    )
    assert res == [ok] and http_ends["n"] == expected_ends > total_runs and after_first_c4 == [1.0]
    assert (
        completed_values
        and max(completed_values) <= total_runs
        and completed_values[-1] == total_runs
    )


def test_benchy_progress_tracker_mixed_uncorrelated_and_bad_request_ids() -> None:
    tracker = _BenchyProgressTracker()
    tracker.handle({"type": "request_end"})
    assert tracker.completed_runs == 1

    # A correlated completion must add to (not overwrite) prior uncorrelated completions.
    tracker.handle(
        {
            "type": "request_start",
            "request_id": 7,
            "prompt_size": 512,
            "response_size": 64,
            "context_size": 0,
            "concurrency": 1,
            "run_index": 0,
        }
    )
    tracker.handle({"type": "request_end", "request_id": 7})
    assert tracker.completed_runs == 2

    # Numeric string request IDs correlate cleanly.
    tracker.handle(
        {
            "type": "request_start",
            "request_id": " 9 ",
            "prompt_size": 512,
            "response_size": 64,
            "context_size": 0,
            "concurrency": 1,
            "run_index": 1,
        }
    )
    tracker.handle({"type": "request_end", "request_id": 9})
    assert tracker.completed_runs == 3

    # Booleans, floats, and non-numeric strings are ignored cleanly on start
    # and treated as uncorrelated on end without crashing.
    for bad_id in (True, False, "not-an-int", 1.5):
        tracker.handle(
            {
                "type": "request_start",
                "request_id": bad_id,
                "prompt_size": 512,
                "response_size": 64,
                "context_size": 0,
                "concurrency": True,
                "run_index": 2,
            }
        )
    before_bad_ends = tracker.completed_runs
    tracker.handle({"type": "request_end", "request_id": True})
    tracker.handle({"type": "request_end", "request_id": "bad"})
    assert tracker.completed_runs == before_bad_ends + 2

    # Non-intable request_id on end does not collide with previously tracked int IDs.
    tracker.handle(
        {
            "type": "request_start",
            "request_id": 1,
            "prompt_size": 512,
            "response_size": 64,
            "context_size": 0,
            "concurrency": 1,
            "run_index": 3,
        }
    )
    tracker.handle({"type": "request_end", "request_id": True})
    assert tracker.completed_runs == before_bad_ends + 3
    tracker.handle({"type": "request_end", "request_id": 1})
    assert tracker.completed_runs == before_bad_ends + 4


@pytest.mark.parametrize(
    ("benchy_kwargs", "expected_outcome", "expected_incomplete", "expected_interrupted"),
    [
        ({}, session_setup.SweepOutcome.COMPLETE, False, False),
        ({"fail_first_pass": True}, session_setup.SweepOutcome.DEGRADED, True, False),
        ({"raise_on_call": 2}, session_setup.SweepOutcome.DEGRADED, True, False),
        (
            {"raise_on_call": 2, "interrupted": True},
            session_setup.SweepOutcome.INTERRUPTED,
            True,
            True,
        ),
    ],
)
def test_run_perf_plan_returns_explicit_sweep_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    benchy_kwargs: dict[str, Any],
    expected_outcome: session_setup.SweepOutcome,
    expected_incomplete: bool,
    expected_interrupted: bool,
) -> None:
    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(**benchy_kwargs))
    target = _target(["--perf", "--perf-preset", "long", "--depth", "16384"], tmp_path)
    sweep = perf_mode._run_perf_plan(target, perf_mode._perf_plan(target))
    assert sweep.outcome is expected_outcome
    assert sweep.incomplete is expected_incomplete
    assert sweep.interrupted is expected_interrupted


@pytest.mark.parametrize(
    ("flags", "should_degrade"),
    [
        (["--perf-only"], False),
        (["--perf", "--skip-tool-eval"], False),
        (["--perf", "--skip-tool-eval", "--spec-bench"], True),
        (["--perf", "--skip-tool-eval", "--context-pressure-sweep", "0.5"], True),
        (["--perf", "--skip-tool-eval", "--gsm8k"], True),
    ],
)
def test_run_perf_plan_first_pass_failure_uses_has_downstream_after_perf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    flags: list[str],
    should_degrade: bool,
) -> None:
    monkeypatch.setattr(perf, "run_llama_benchy", _Benchy(raise_on_call=1))
    target = _target([*flags, "--perf-preset", "long", "--depth", "16384"], tmp_path)
    if should_degrade:
        sweep = perf_mode._run_perf_plan(target, perf_mode._perf_plan(target))
        assert sweep.outcome is session_setup.SweepOutcome.DEGRADED
        assert all(s.error for s in sweep.samples)
    else:
        with pytest.raises(SystemExit) as ex:
            perf_mode._run_perf_plan(target, perf_mode._perf_plan(target))
        assert ex.value.code == 1


def test_run_perf_plan_forwards_api_key_and_probe_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.utils.engine_probe import ProbeOutcomeCache

    cache = ProbeOutcomeCache()
    seen_tok: list[dict[str, Any]] = []

    def fake_resolve(*_a: Any, **kw: Any) -> str:
        seen_tok.append(kw)
        return "/tokenizers/m"

    benchy = _Benchy()
    monkeypatch.setattr(perf, "_resolve_benchy_tokenizer", fake_resolve)
    monkeypatch.setattr(perf, "run_llama_benchy", benchy)

    target = _target(["--perf", "--perf-preset", "long", "--depth", "16384"], tmp_path)
    target = session_setup._Target(
        **{**target.__dict__, "api_key": "secret-k", "probe_cache": cache}
    )
    perf_mode._run_perf_plan(target, perf_mode._perf_plan(target))

    assert seen_tok == [{"api_key": "secret-k", "probe_cache": cache}]
    assert len(benchy.calls) == 2
    assert all(call["probe_cache"] is cache for call in benchy.calls)
