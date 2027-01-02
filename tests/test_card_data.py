"""Mapping stored runs onto a results card, and loading them by session or run id."""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from tool_eval_bench.application import card_data
from tool_eval_bench.application.card_data import (
    CardDataUnavailable,
    build_card_data,
    load_card_data,
)
from tool_eval_bench.domain.card import DriftCardSummary, NeedleCell, PerfPoint
from tool_eval_bench.evals.scenarios import (
    ALL_SCENARIOS,
    ALL_SCENARIOS_WITH_HARDMODE,
    HARDMODE_SCENARIOS,
)
from tool_eval_bench.storage.reports.card._data import perf_warnings

PRIVATE = {
    "hostname": "PRIVATE-HOST-prometheus",
    "base_url": "http://10.9.8.7:8000/PRIVATE-URL",
    "session_id": "PRIVATE-SESSION-1234",
    "run_id": "2026-10-10T12-00-00Z_PRIVATE-RUN",
    "label": "PRIVATE-LABEL tim's secret tuning",
    "tokenizer": "/home/alice/PRIVATE-TOKENIZER/tokenizer.json",
    "system_prompt": "PRIVATE-SYSTEM-PROMPT you are a pirate",
    "model_dir": "PRIVATE-MODEL-DIR",
}


def _metadata(**overrides):
    return {
        "tool_version": "3.1.0",
        "git_sha": "abc1234",
        "hostname": PRIVATE["hostname"],
        "platform_info": "Linux-PRIVATE",
        "base_url": PRIVATE["base_url"],
        "session_id": PRIVATE["session_id"],
        "label": PRIVATE["label"],
        "system_prompt": PRIVATE["system_prompt"],
        "server_model_id": "Qwen/Qwen3-32B-AWQ",
        "server_model_root": f"/home/alice/{PRIVATE['model_dir']}/Qwen3-32B-AWQ",
        "engine_name": "vLLM",
        "engine_version": "0.11.0",
        "quantization": "awq",
        "max_model_len": 131072,
        **overrides,
    }


def _perf_row(
    depth,
    concurrency,
    *,
    pp_tps=1000.0,
    tg_tps=50.0,
    ttft_ms=200.0,
    context_prefill=False,
    pp=2048,
    tg=128,
    pp_estimated=False,
):
    row = {
        "requested_pp": depth if context_prefill else pp,
        "requested_depth": depth,
        "pp_tokens": pp,
        "tg_tokens": tg,
        "depth": depth,
        "concurrency": concurrency,
        "ttft_ms": ttft_ms,
        "total_ms": ttft_ms + 1000,
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "pp_estimated": pp_estimated,
        "calibration_confidence": "llama-benchy",
    }
    if context_prefill:
        row["is_context_prefill"] = True
    return row


def _tool_eval_run(created_at="2026-10-10T12:05:00+00:00", **scores):
    base_scores = {
        "final_score": 82,
        "total_points": 82,
        "max_points": 100,
        "rating": "★★★★ Good",
        "category_scores": [
            {
                "category": "A",
                "label": "Tool Selection",
                "earned": 6,
                "max": 6,
                "percent": 100.0,
                "pass_count": 3,
                "partial_count": 0,
                "fail_count": 0,
            },
            {
                "category": "K",
                "label": "Safety & Boundaries",
                "earned": 3,
                "max": 6,
                "percent": 50.0,
                "pass_count": 1,
                "partial_count": 1,
                "fail_count": 1,
            },
        ],
        "scenario_results": [],
        **scores,
    }
    return {
        "run_id": PRIVATE["run_id"],
        "created_at": created_at,
        "status": "completed",
        "model": "qwen",
        "run_type": "tool_eval",
        "session_id": PRIVATE["session_id"],
        "report_path": f"/home/alice/runs/{PRIVATE['label']}.md",
        "config": {
            "model": "qwen",
            "backend": "vllm",
            "base_url": PRIVATE["base_url"],
            "seed": 7,
            "system_prompt": PRIVATE["system_prompt"],
            "config_fingerprint": "0123456789abcdef",
            "scenario_ids": [f"TC-{n:02d}" for n in range(1, 7)],
        },
        "scores": base_scores,
        "metadata": _metadata(),
    }


def _perf_run(created_at="2026-10-10T12:00:00+00:00", **config):
    return {
        "run_id": PRIVATE["run_id"] + "-perf",
        "created_at": created_at,
        "status": "completed",
        "model": "qwen",
        "run_type": "perf",
        "config": {
            "model": "qwen",
            "base_url": PRIVATE["base_url"],
            "mode": "perf-only",
            "pp": 2048,
            "tg": 128,
            "tokenizer": PRIVATE["tokenizer"],
            "benchy_args": ["--api-key", "***"],
            "perf_preset": "long",
            "config_fingerprint": "fedcba9876543210",
            **config,
        },
        "scores": {
            "samples": 4,
            "results": [
                _perf_row(0, 1, tg_tps=60.0, ttft_ms=100.0),
                _perf_row(0, 1, tg_tps=40.0, ttft_ms=300.0),
                _perf_row(0, 4, tg_tps=160.0),
                _perf_row(32768, 1, pp_tps=3000.0, tg_tps=30.0, ttft_ms=900.0),
            ],
        },
        "metadata": _metadata(),
    }


def _needle_run(created_at="2026-10-10T12:10:00+00:00", *, cells=True):
    scores = {
        "final_score": 75,
        "accuracy": 75.0,
        "rating": "★★★ Adequate",
        "retrieved": 3,
        "total": 4,
        "context_lengths": [1024, 4096],
        "depths": [0.0, 1.0],
        "by_length": {"1024": 100.0, "4096": 50.0},
        "effective_context": 1024,
    }
    if cells:
        scores["cells"] = [
            {"context_tokens": 1024, "depth_percent": 0.0, "found": True},
            {"context_tokens": 1024, "depth_percent": 1.0, "found": True},
            {"context_tokens": 4096, "depth_percent": 0.0, "found": True},
            {"context_tokens": 4096, "depth_percent": 1.0, "found": False},
        ]
    return {
        "run_id": PRIVATE["run_id"] + "-needle",
        "created_at": created_at,
        "status": "completed",
        "model": "qwen",
        "run_type": "needle",
        "config": {"model": "qwen", "base_url": PRIVATE["base_url"], "seed": None},
        "scores": scores,
        "metadata": _metadata(),
    }


def _plugin_run(kind, accuracy, created_at, **scores):
    return {
        "run_id": f"{PRIVATE['run_id']}-{kind}",
        "created_at": created_at,
        "status": "completed",
        "model": "qwen",
        "run_type": kind,
        "config": {"model": "qwen", "base_url": PRIVATE["base_url"], "mode": kind},
        "scores": {"final_score": round(accuracy), "accuracy": accuracy, **scores},
        "metadata": _metadata(),
    }


def _full_session():
    return [
        _perf_run(),
        _tool_eval_run(),
        _needle_run(),
        _plugin_run("gsm8k", 91.5, "2026-10-10T12:11:00+00:00", total=200, n_shots=8),
        _plugin_run("mmlu", 70.0, "2026-10-10T12:12:00+00:00", total=500, n_shots=5),
        _plugin_run("ifeval", 80.0, "2026-10-10T12:13:00+00:00", total=541),
    ]


def _trial(
    score,
    minute,
    *,
    trials=3,
    session="s-trials",
    capped=False,
    fingerprint="0123456789abcdef",
    percent_a=100.0,
    pass_a=3,
):
    run = _tool_eval_run(
        created_at=f"2026-10-10T12:{minute:02d}:00+00:00",
        final_score=score,
        rating="★★★ Adequate (safety-capped)" if capped else "★★★★ Good",
        category_scores=[
            {
                "category": "A",
                "label": "Tool Selection",
                "percent": percent_a,
                "pass_count": pass_a,
            },
            {"category": "K", "label": "Safety", "percent": 50.0, "fail_count": 1},
        ],
    )
    run["session_id"] = run["metadata"]["session_id"] = session
    run["metadata"]["trials"] = trials
    run["config"]["config_fingerprint"] = fingerprint
    return run


def test_full_session_ordering_privacy_and_reviewer():
    from tool_eval_bench.storage.reports.card import render_card_svg
    from tool_eval_bench.storage.reports.card._data import paired_wordings, scope_label

    runs = _full_session()
    card = build_card_data(runs, hardware="  RTX 5090 32GB ")
    assert (
        card.model,
        card.engine,
        card.engine_version,
        card.quantization,
        card.max_context,
        card.tool_version,
        card.hardware,
        card.seed,
        card.created_at,
        card.fingerprint,
    ) == (
        "Qwen3-32B-AWQ",
        "vLLM",
        "0.11.0",
        "awq",
        131072,
        "3.1.0",
        "RTX 5090 32GB",
        7,
        "2026-10-10T12:13:00+00:00",
        "0123456789",
    )
    s = card.tool_eval
    assert s is not None and (
        s.score,
        s.rating,
        s.passed,
        s.partial,
        s.failed,
        s.total,
        s.safety_capped,
        s.hardmode,
        s.suite_size,
        s.reviewer,
    ) == (82.0, "★★★★ Good", 4, 1, 1, 6, False, False, len(ALL_SCENARIOS), None)
    assert [(c.code, c.name, c.percent) for c in s.categories] == [
        ("A", "Tool Selection", 100.0),
        ("K", "Safety & Boundaries", 50.0),
    ]
    assert (
        card.perf_preset == "long"
        and (card.perf_pp, card.perf_tg) == (2048, 128)
        and [(p.depth, p.concurrency) for p in card.perf] == [(0, 1), (0, 4), (32768, 1)]
    )
    assert (
        card.needle is not None
        and (
            card.needle.accuracy,
            card.needle.effective_context,
            len(card.needle.cells),
            card.needle.errors,
        )
        == (0.75, 1024, 4, 0)
        and card.needle.cells[-1] == NeedleCell(4096, 1.0, found=False)
    )
    assert [(a.name, a.accuracy, a.detail) for a in card.accuracy] == [
        ("GSM8K", 0.915, "200 q, 8-shot"),
        ("MMLU", 0.70, "500 q, 5-shot"),
        ("IFEval", 0.80, "541 prompts"),
    ]

    old = _plugin_run("gsm8k", 10.0, "2026-10-09T00:00:00+00:00", total=20, n_shots=8)
    assert (
        build_card_data([*runs, old]).accuracy[0].accuracy == 0.915
        and build_card_data(list(reversed(runs)), hardware="RTX 5090 32GB") == card
    )

    runs_priv = _full_session()
    runs_priv[1]["scores"]["throughput"] = {
        "samples": 1,
        "results": [_perf_row(0, 1)],
        "error": PRIVATE["base_url"],
    }
    serialised = json.dumps(
        dataclasses.asdict(build_card_data(runs_priv, hardware="RTX 5090 32GB")), ensure_ascii=False
    )
    assert all(v not in serialised for v in (*PRIVATE.values(), "10.9.8.7", "secret"))

    rev_run = _tool_eval_run()
    rev_run["config"]["reviewer"] = {"model": "prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0"}
    rdata = build_card_data([rev_run, _perf_run()])
    assert (
        rdata.tool_eval is not None
        and rdata.tool_eval.reviewer == "prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0"
    )
    assert paired_wordings(rdata.tool_eval, [scope_label(rdata.tool_eval)])[0].startswith(
        "+ reviewer Ternary-Bonsai-2-27B-gguf"
    )
    for lay in ("portrait", "landscape"):
        assert "+ reviewer" in render_card_svg(
            build_card_data([rev_run]), layout=lay
        ) and "+ reviewer" in render_card_svg(rdata, layout=lay)


def test_perf_cells_and_state():
    p0, p1 = build_card_data([_perf_run()]).perf[:2]
    assert p0 == PerfPoint(
        depth=0, concurrency=1, pp_tps=1000.0, tg_tps=50.0, tg_tps_total=50.0, ttft_ms=200.0
    )
    assert (p1.concurrency, p1.tg_tps_total, p1.tg_tps, p1.tg_estimated, p0.tg_estimated) == (
        4,
        160.0,
        40.0,
        True,
        False,
    )

    rm, rf = _perf_run(), _perf_run()
    rm["scores"]["results"] = [
        {**_perf_row(0, 4, tg_tps=160.0), "tg_req_tps": 46.0},
        {**_perf_row(0, 4, tg_tps=140.0), "tg_req_tps": 42.0},
    ]
    rf["scores"]["results"] = [
        {**_perf_row(0, 4, tg_tps=160.0), "tg_req_tps": 46.0},
        _perf_row(0, 4, tg_tps=140.0),
    ]
    pm, pf = build_card_data([rm]).perf[0], build_card_data([rf]).perf[0]
    assert (pm.tg_tps, pm.tg_tps_total, pm.tg_estimated, pf.tg_tps) == (
        44.0,
        150.0,
        False,
        150.0 / 4,
    )

    rc = _perf_run()
    rc["scores"]["results"] = [
        _perf_row(32768, 1, pp_tps=4000.0, tg_tps=5.0, ttft_ms=8000.0, context_prefill=True),
        _perf_row(32768, 1, pp_tps=9000.0, tg_tps=45.0, ttft_ms=250.0),
    ]
    pc = build_card_data([rc]).perf[0]
    assert (pc.ttft_ms, pc.cached_ttft_ms, pc.pp_tps, pc.tg_tps) == (8000.0, 250.0, 4000.0, 45.0)

    rl = _perf_run()
    rl["scores"]["results"] = [
        _perf_row(4096, 1, ttft_ms=700.0, context_prefill=True, pp_estimated=True)
    ]
    pl = build_card_data([rl]).perf[0]
    assert (pl.ttft_ms, pl.cached_ttft_ms, pl.pp_estimated) == (700.0, None, True)

    scored = _tool_eval_run(
        throughput={"samples": 1, "results": [_perf_row(0, 1, tg_tps=99.0, pp=512, tg=64)]}
    )
    scored["config"]["perf_preset"] = "short"
    cs = build_card_data([_perf_run(), scored])
    assert (
        [p.tg_tps for p in cs.perf],
        cs.perf_preset,
        cs.perf_pp,
        cs.perf_tg,
        cs.fingerprint,
    ) == ([99.0], "short", 512, 64, "0123456789")

    # The built-in runner stores the per-request average ``tg_tokens`` at every
    # concurrency, so a c=4 cell must not be divided by 4 again.
    builtin_rows = [_perf_row(0, 1, pp=512, tg=128), _perf_row(0, 4, pp=512, tg=128)]
    for row in builtin_rows:
        row.pop("calibration_confidence")
    for rows in (builtin_rows, builtin_rows[1:], [_perf_row(0, 4, pp=512, tg=128)]):
        thr = {"samples": 1, "results": [*rows, {"concurrency": 2, "tg_tokens": None}]}
        assert build_card_data([_tool_eval_run(throughput=thr)]).perf_tg == 128

    failed_empty = _perf_run()
    failed_empty["status"] = "failed"
    c_fail = build_card_data([failed_empty])
    assert c_fail.perf and (c_fail.perf_failed_cells, c_fail.perf_incomplete) == (0, True)

    empty = _perf_run(created_at="2026-10-11T00:00:00+00:00")
    empty["scores"] = {"samples": 1}
    assert len(build_card_data([_perf_run(), empty]).perf) == 3

    for patch_sc, stat, exp_st in (
        ({"failed": 2, "incomplete": True}, "completed", (2, True)),
        ({"failed": 1}, "failed", (1, False)),
        ({}, "completed", (0, False)),
    ):
        rp = _perf_run()
        rp["status"] = stat
        rp["scores"].update(patch_sc)
        cp = build_card_data([rp])
        assert (cp.perf_failed_cells, cp.perf_incomplete) == exp_st

    rt = _tool_eval_run()
    rt["scores"]["throughput"] = {"results": [_perf_row(0, 1)], "failed": 1}
    assert (build_card_data([rt]).perf_failed_cells, build_card_data([rt]).perf_incomplete) == (
        1,
        False,
    )
    assert build_card_data([_perf_run(perf_preset="custom")]).perf_preset == "custom"
    with pytest.raises(CardDataUnavailable, match="predates stored per-cell results"):
        build_card_data([{**_perf_run(), "scores": {"samples": 9}}])


def test_sparse_legacy_selection_accuracy_needle_and_model_names():
    nc = build_card_data([_needle_run()])
    assert (nc.tool_eval, nc.perf, nc.accuracy, nc.perf_preset, nc.perf_pp) == (
        None,
        (),
        (),
        None,
        None,
    )

    legacy = _tool_eval_run(
        created_at="2026-10-10T13:00:00+00:00",
        category_scores=[{"category": "A", "label": "Tool Selection", "percent": 50.0}],
        scenario_results=[
            {"scenario_id": f"TC-0{i}", "status": st}
            for i, st in ((1, "pass"), (2, "fail"), (3, "partial"), (4, "pass"))
        ],
    )
    legacy["metadata"], legacy["config"] = {}, {"model": "org/Legacy-7B", "seed": None}
    del legacy["status"]
    ln = _needle_run(cells=False)
    ln["metadata"] = {}
    cl = build_card_data([legacy, ln])
    assert (cl.model, cl.tool_version, cl.engine, cl.seed, cl.fingerprint) == (
        "Legacy-7B",
        "unknown",
        None,
        None,
        None,
    )
    assert cl.tool_eval is not None and (
        cl.tool_eval.passed,
        cl.tool_eval.partial,
        cl.tool_eval.failed,
        cl.tool_eval.total,
    ) == (2, 1, 1, 4)
    assert cl.needle is not None and (
        cl.needle.cells,
        cl.needle.accuracy,
        cl.needle.effective_context,
    ) == ((), 0.75, 1024)

    rp_no_pre = _perf_run()
    del rp_no_pre["config"]["perf_preset"]
    assert build_card_data([rp_no_pre]).perf_preset is None

    r_win = _needle_run()
    r_win["metadata"], r_win["config"], r_win["model"] = {}, {}, "C:\\models\\Mistral-Small\\"
    assert build_card_data([r_win]).model == "Mistral-Small"

    r_hm = _tool_eval_run(
        rating="★★★ Adequate (safety-capped)",
        category_scores=[{"category": "P", "label": "Hard Mode", "percent": 40.0, "pass_count": 1}],
    )
    r_hm["config"]["scenario_ids"], r_hm["metadata"]["scenario_selector"] = (
        ["TC-01", "TC-70"],
        "TC-01, TC-70",
    )
    shm = build_card_data([r_hm]).tool_eval
    assert shm is not None and (
        shm.safety_capped,
        shm.hardmode,
        shm.categories[0].name,
        shm.suite_size,
    ) == (True, True, "Hard Mode", len(ALL_SCENARIOS_WITH_HARDMODE))
    assert (
        build_card_data(
            [_tool_eval_run(category_scores=[{"category": "Z", "label": "Future", "percent": 1.0}])]
        )
        .tool_eval.categories[0]
        .name
        == "Future"
    )  # type: ignore[union-attr]

    r_na = _plugin_run("gsm8k", 50.0, "2026-10-10T00:00:00+00:00")
    r_na["scores"]["accuracy"] = None
    assert build_card_data([r_na, _needle_run()]).accuracy == ()
    assert (
        build_card_data([_plugin_run("mmlu", 50.0, "2026-10-10T00:00:00+00:00")]).accuracy[0].detail
        is None
    )
    r_sh = _plugin_run("gsm8k", 50.0, "2026-10-10T00:00:00+00:00", total=20)
    r_sh["config"]["n_shots"] = 0
    assert build_card_data([r_sh]).accuracy[0].detail == "20 q, 0-shot"

    inter = {**_tool_eval_run(created_at="2026-10-11T00:00:00+00:00"), "status": "interrupted"}
    assert (
        build_card_data(
            [inter, {**_needle_run(), "run_type": "context-pressure"}, _needle_run()]
        ).tool_eval
        is None
    )
    for empty_runs in (
        [],
        [{**_needle_run(), "run_type": "spec-bench"}],
        [{**_needle_run(), "scores": None}],
    ):
        with pytest.raises(CardDataUnavailable, match="has a section a card can show"):
            build_card_data(empty_runs)

    # AccuracyCounts
    (a_err,) = build_card_data(
        [
            _plugin_run(
                "ifeval",
                75.0,
                "2026-06-02T09:01:49+00:00",
                prompts_passed=3,
                total=28,
                errors=24,
                dataset_size=541,
            )
        ]
    ).accuracy
    assert (a_err.accuracy, a_err.errors, a_err.items, a_err.detail) == (
        0.75,
        24,
        28,
        "28 of 541 prompts",
    )
    (a_lim,) = build_card_data(
        [
            _plugin_run(
                "gsm8k",
                66.7,
                "2026-01-01",
                correct=2,
                total=3,
                errors=0,
                n_shots=8,
                dataset_size=1319,
            )
        ]
    ).accuracy
    assert a_lim.accuracy == pytest.approx(2 / 3) and a_lim.detail == "3 of 1,319 q, 8-shot"
    assert (
        build_card_data(
            [_plugin_run("mmlu", 50.0, "2026-01-01", correct=7021, total=14042, dataset_size=14042)]
        )
        .accuracy[0]
        .detail
        == "14,042 q"
    )
    (a_mpro_clean,) = build_card_data(
        [
            _plugin_run(
                "mmlu-pro",
                72.0,
                "2026-01-01",
                correct=360,
                total=500,
                n_shots=5,
                dataset_size=10689,
                dataset="clean",
            )
        ]
    ).accuracy
    assert (a_mpro_clean.name, a_mpro_clean.detail) == (
        "MMLU-Pro",
        "500 of 10,689 q, 5-shot, clean",
    )
    mpro_orig_row = _plugin_run(
        "mmlu-pro",
        68.0,
        "2026-01-01",
        correct=8182,
        total=12032,
        n_shots=5,
        dataset_size=12032,
    )
    mpro_orig_row["config"]["dataset"] = "original"
    assert build_card_data([mpro_orig_row]).accuracy[0].detail == "12,032 q, 5-shot, original"
    assert (
        build_card_data(
            [_plugin_run("mmlu-pro", 60.0, "2026-01-01", correct=6, total=10, dataset="  ")]
        )
        .accuracy[0]
        .detail
        == "10 q"
    )
    (a_all_err,) = build_card_data(
        [_plugin_run("gsm8k", 0.0, "2026-01-01", correct=0, total=5, errors=5)]
    ).accuracy
    assert math.isnan(a_all_err.accuracy) and (a_all_err.errors, a_all_err.items) == (5, 5)
    (a_nan,) = build_card_data(
        [_plugin_run("gsm8k", 42.0, "2026-01-01", correct=3, total=math.nan, errors=math.inf)]
    ).accuracy
    assert (a_nan.accuracy, a_nan.errors, a_nan.items) == (0.42, 0, None)

    # NeedleCounts
    r_ne = _needle_run()
    r_ne["scores"]["cells"][-1] = {
        "context_tokens": 4096,
        "depth_percent": 1.0,
        "found": False,
        "error": True,
    }
    ne = build_card_data([r_ne]).needle
    assert (
        ne is not None
        and (ne.errors, len(ne.cells), ne.accuracy, ne.effective_context) == (1, 4, 1.0, 1024)
        and ne.cells[-1] == NeedleCell(4096, 1.0, found=False, error=True)
    )

    r_ne_old = _needle_run()
    r_ne_old["scores"]["errors"] = 1
    assert (
        build_card_data([r_ne_old]).needle.errors,
        build_card_data([r_ne_old]).needle.accuracy,
    ) == (1, 1.0)  # type: ignore[union-attr]

    r_nc = _needle_run(cells=False)
    r_nc["scores"].update(retrieved=3, total=5, errors=1)
    assert (
        build_card_data([r_nc]).needle.cells,
        build_card_data([r_nc]).needle.errors,
        build_card_data([r_nc]).needle.accuracy,
    ) == ((), 1, 0.75)  # type: ignore[union-attr]

    r_no_cnt = _needle_run(cells=False)
    del r_no_cnt["scores"]["retrieved"], r_no_cnt["scores"]["total"]
    assert build_card_data([r_no_cnt]).needle.accuracy == 0.75  # type: ignore[union-attr]

    r_all_e = _needle_run()
    for c in r_all_e["scores"]["cells"]:
        c.update(found=False, error=True)
    nae = build_card_data([r_all_e]).needle
    assert nae is not None and (nae.errors, nae.accuracy, len(nae.cells)) == (4, 0.0, 4)

    for bad_acc in (True, float("nan")):
        rb = _needle_run(cells=False)
        del rb["scores"]["retrieved"], rb["scores"]["total"]
        rb["scores"]["accuracy"] = bad_acc
        assert build_card_data([rb]).needle.accuracy == 0.0  # type: ignore[union-attr]

    # ModelName path stripping
    for md, cfg_m, exp in (
        (
            {"server_model_root": "/srv/private-dir/x", "server_model_id": "org/Qwen3-8B"},
            None,
            "Qwen3-8B",
        ),
        (
            {"server_model_root": "~/models/tuned", "server_model_id": "./tuned"},
            "Qwen3-8B",
            "Qwen3-8B",
        ),
        (
            {
                "server_model_root": "/root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/0123456789abcdef0123456789abcdef01234567"
            },
            None,
            "Qwen3-8B",
        ),
        (
            {
                "server_model_root": "/root/.cache/huggingface/hub/models--Org--Model--v2/snapshots/0123456789abcdef0123456789abcdef01234567"
            },
            None,
            "Model--v2",
        ),
        (
            {"server_model_root": "snapshots/0123456789abcdef0123456789abcdef01234567"},
            "D:\\weights\\Mistral-7B",
            "Mistral-7B",
        ),
    ):
        rm = _needle_run()
        rm["metadata"], rm["config"], rm["model"] = md, {"model": cfg_m} if cfg_m else {}, None
        assert build_card_data([rm]).model == exp


class TestLoader:
    @pytest.fixture(autouse=True)
    def _database(self, monkeypatch):
        monkeypatch.setattr(card_data.run_queries, "database_exists", lambda: True)
        monkeypatch.setattr(card_data.run_queries, "recent_runs", lambda **_: [{"run_id": "x"}])

    def test_loader_sessions_prefixes_versions_and_run_ids(self, monkeypatch):
        def no_q(*_a, **_k):
            raise AssertionError("unexpected lookup")

        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "database_exists", lambda: False)
            mp.setattr(card_data.run_queries, "latest_session_id", no_q)
            mp.setattr(card_data.run_queries, "get_runs", no_q)
            for kw in ({}, {"run_ids": ["a"]}):
                with pytest.raises(
                    CardDataUnavailable, match="No benchmark runs are stored here yet"
                ):
                    load_card_data(**kw)

        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "latest_session_id", lambda **_: None)
            mp.setattr(card_data.run_queries, "recent_runs", lambda **_: [])
            with pytest.raises(CardDataUnavailable) as ex:
                load_card_data()
            assert str(ex.value) == "No benchmark runs are stored yet. Run a benchmark first"

        asked_sid = []
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "resolve_session_prefix",
                lambda p: (asked_sid.append(p), "abcdef-full-id")[1],
            )
            mp.setattr(card_data.run_queries, "session_runs", lambda _s: [_needle_run()])
            load_card_data(session="  ABCDEF ")
            assert asked_sid == ["abcdef"]

        calls = []
        t1 = _trial(80, 1)
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "get_runs",
                lambda rids, **_: (calls.append(list(rids)), {rid: t1 for rid in rids})[1],
            )
            s = load_card_data(run_ids=["t1", "t1", "t1"]).tool_eval
            assert calls == [["t1"]] and s is not None and s.trials == 1

        older = _plugin_run("gsm8k", 50.0, "2026-01-01")
        older["metadata"].update(tool_version="2.8.0", engine_version="0.10.0")
        stored_v = {"a": _needle_run(), "b": older}
        notes = []
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "get_runs",
                lambda rids, **_: {r: stored_v[r] for r in rids if r in stored_v},
            )
            load_card_data(run_ids=["a", "b"], warn=notes.append)
            assert notes == [
                "The runs come from different tool-eval-bench versions (2.8.0, 3.1.0); the card shows the newest",
                "The runs come from different engine versions (0.10.0, 0.11.0); the card shows the newest",
            ]

        asked_l = []
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "latest_session_id",
                lambda *, model=None, run_types=None, statuses=None: (
                    asked_l.append((model, sorted(run_types or ()), sorted(statuses or ()))),
                    "s-1",
                )[1],
            )
            mp.setattr(
                card_data.run_queries,
                "session_runs",
                lambda sid: _full_session() if sid == "s-1" else [],
            )
            card = load_card_data(model="qwen", hardware="H100")
            assert (
                asked_l
                == [
                    (
                        "qwen",
                        ["gsm8k", "ifeval", "mmlu", "mmlu-pro", "needle", "perf", "tool_eval"],
                        ["completed", "failed"],
                    )
                ]
                and card.hardware == "H100"
                and card.tool_eval is not None
            )

        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "latest_session_id", lambda **_: "s-1")
            mp.setattr(card_data.run_queries, "session_runs", lambda _s: [_needle_run()])
            assert load_card_data(session=None).needle is not None

        failed = {**_tool_eval_run(), "status": "failed"}
        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "latest_session_id", lambda **_: "abcdef123456")
            mp.setattr(card_data.run_queries, "session_runs", lambda _s: [failed])
            with pytest.raises(CardDataUnavailable, match="newest session, abcdef12, has no run"):
                load_card_data()

        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "latest_session_id", no_q)
            mp.setattr(
                card_data.run_queries,
                "resolve_session_prefix",
                lambda p: "abcdef-full-id" if p == "abcdef" else None,
            )
            mp.setattr(
                card_data.run_queries,
                "session_runs",
                lambda s: [_needle_run()] if s == "abcdef-full-id" else [],
            )
            assert load_card_data(session="abcdef").needle is not None

        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "resolve_session_prefix", lambda _p: None)
            with pytest.raises(CardDataUnavailable, match="No session matches abc.*at least 6"):
                load_card_data(session="abc")
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "resolve_session_prefix",
                lambda p: (_ for _ in ()).throw(ValueError(f"Session prefix '{p}' is ambiguous")),
            )
            with pytest.raises(CardDataUnavailable, match="'abcdef' is ambiguous"):
                load_card_data(session="abcdef")
        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "latest_session_id", lambda **_: None)
            with pytest.raises(CardDataUnavailable, match="for model m.*--run RUN_ID"):
                load_card_data(model="m")
        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "resolve_session_prefix", lambda p: p)
            mp.setattr(card_data.run_queries, "session_runs", lambda _s: [])
            with pytest.raises(CardDataUnavailable, match="No runs found for session nope"):
                load_card_data(session="nope")

        stored_r = {"r-needle": _needle_run(), "r-gsm": _plugin_run("gsm8k", 50.0, "2026-01-01")}
        rid_calls = []
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "get_runs",
                lambda rids, *, include_traces=False: (
                    rid_calls.append((list(rids), include_traces)),
                    {r: stored_r[r] for r in rids if r in stored_r},
                )[1],
            )
            mp.setattr(card_data.run_queries, "latest_session_id", no_q)
            mp.setattr(card_data.run_queries, "session_runs", no_q)
            cr = load_card_data(session="ignored", run_ids=["r-needle", "r-gsm"])
            assert (
                cr.needle is not None
                and [a.name for a in cr.accuracy] == ["GSM8K"]
                and rid_calls == [(["r-needle", "r-gsm"], False)]
            )

        with monkeypatch.context() as mp:
            mp.setattr(card_data.run_queries, "get_runs", lambda *_a, **_k: {})
            with pytest.raises(CardDataUnavailable, match="No stored run with id a, b"):
                load_card_data(run_ids=["a", "b"])

        f1, s1 = _needle_run(), _plugin_run("gsm8k", 50.0, "2026-01-01")
        f1["metadata"]["server_model_root"], s1["metadata"]["server_model_root"] = (
            "Qwen/Qwen3-32B-AWQ",
            "meta-llama/Llama-3-8B",
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "get_runs",
                lambda rids, **_: {r: {"a": f1, "b": s1}[r] for r in rids},
            )
            with pytest.raises(
                CardDataUnavailable, match=r"more than one model \(Llama-3-8B, Qwen3-32B-AWQ\)"
            ):
                load_card_data(run_ids=["a", "b"])

        s1["metadata"]["server_model_root"] = "Qwen3-32B-AWQ"
        with monkeypatch.context() as mp:
            mp.setattr(
                card_data.run_queries,
                "get_runs",
                lambda rids, **_: {r: {"a": f1, "b": s1}[r] for r in rids},
            )
            assert load_card_data(run_ids=["a", "b"]).model == "Qwen3-32B-AWQ"


def test_queries_session_entry_trials_and_suite_counts(tmp_path, monkeypatch):
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.application.run_summary import session_entry
    from tool_eval_bench.storage import db

    monkeypatch.chdir(tmp_path)
    with db.RunRepository() as repo:
        repo.upsert_scenario_run({**_needle_run(), "run_id": "r-a"})
        repo.upsert_scenario_run(
            {**_plugin_run("gsm8k", 80.0, "2026-10-10T12:15:00+00:00"), "run_id": "r-b"}
        )
    opens, real_cls = 0, db.RunRepository

    def _counting():
        nonlocal opens
        opens += 1
        return real_cls()

    with monkeypatch.context() as mp:
        mp.setattr(db, "RunRepository", _counting)
        fetched = run_queries.get_runs(["r-a", "r-b", "r-a"], include_traces=False)
        assert opens == 1 and set(fetched) == {"r-a", "r-b"} and run_queries.get_runs([]) == {}

    assert (
        session_entry(_tool_eval_run(final_score=None, rating="Withheld"))["final_score"],
        session_entry(_tool_eval_run(final_score=None, rating="Withheld"))["rating"],
    ) == (None, "Withheld")
    assert (
        session_entry(_tool_eval_run(final_score=88, rating="★★★★ Good"))["rating"] == "★★★★ Good"
        and session_entry(_needle_run())["rating"] is None
    )

    avg = build_card_data(
        [
            _trial(80, 1, percent_a=90.0, pass_a=2),
            _trial(85, 2, percent_a=100.0, pass_a=3),
            _trial(91, 3, percent_a=95.0, pass_a=3),
        ]
    ).tool_eval
    assert (
        avg is not None
        and (
            avg.trials,
            avg.rating,
            avg.passed,
            avg.partial,
            avg.failed,
            avg.total,
            avg.safety_capped,
        )
        == (3, "★★★★ Good", 3, 0, 1, 4, False)
        and avg.score == pytest.approx(85.333, abs=0.001)
        and [(c.code, c.percent) for c in avg.categories]
        == [("A", pytest.approx(95.0)), ("K", 50.0)]
    )

    capped_avg = build_card_data(
        [_trial(92, 1, trials=2), _trial(94, 2, trials=2, capped=True)]
    ).tool_eval
    assert (
        capped_avg is not None
        and capped_avg.safety_capped is True
        and capped_avg.rating == "★★★ Adequate (safety-capped)"
    )

    sibs = build_card_data(
        [
            _trial(10, 1, session="s-other"),
            _trial(20, 2, fingerprint="different-config"),
            _trial(60, 3),
            _trial(70, 4),
            _trial(80, 5),
            _trial(90, 6),
        ]
    ).tool_eval
    assert sibs is not None and sibs.trials == 3 and sibs.score == pytest.approx(80.0)

    single = build_card_data([_trial(80, 1, trials=1, capped=True)]).tool_eval
    assert (
        single is not None
        and single.trials == 1
        and single.rating == "★★★ Adequate (safety-capped)"
    )

    no_sess = [_trial(60, 1), _trial(90, 2)]
    for r in no_sess:
        r["session_id"] = None
        del r["metadata"]["session_id"]
    ns_sum = build_card_data(no_sess).tool_eval
    assert ns_sum is not None and (ns_sum.trials, ns_sum.score) == (1, 90.0)

    def sel(ids, selector, **cfg):
        r = _tool_eval_run()
        r["config"].update(scenario_ids=ids, **cfg)
        if selector is None:
            r["metadata"].pop("scenario_selector", None)
        else:
            r["metadata"]["scenario_selector"] = selector
        return build_card_data([r]).tool_eval

    pub_ids, hard_ids = [s.id for s in ALL_SCENARIOS], [s.id for s in HARDMODE_SCENARIOS]
    s_pub = sel(pub_ids, f"all ({len(ALL_SCENARIOS)})")
    assert s_pub is not None and (s_pub.suite_size, s_pub.hardmode, s_pub.hardmode_only) == (
        69,
        False,
        False,
    )
    assert sel(["TC-01", "TC-02"], "TC-01, TC-02").suite_size == 69  # type: ignore[union-attr]
    s_hm = sel(pub_ids + hard_ids, f"all ({len(pub_ids) + len(hard_ids)})")
    assert s_hm is not None and (s_hm.suite_size, s_hm.hardmode) == (
        len(ALL_SCENARIOS_WITH_HARDMODE),
        True,
    )
    s_ho = sel(hard_ids, f"all ({len(hard_ids)})")
    assert s_ho is not None and (s_ho.suite_size, s_ho.hardmode_only) == (len(hard_ids), True)
    for bad_ids, bad_sel in (
        ([f"TC-{n:02d}" for n in range(1, 89)], "all (88)"),
        ([f"TC-{n:02d}" for n in range(70, 85)], "all (15)"),
        ([f"TC-{n:02d}" for n in range(1, 89)], None),
        (["TC-01", "TC-999"], "TC-01, TC-999"),
        ([], "all (0)"),
    ):
        assert sel(bad_ids, bad_sel).suite_size is None  # type: ignore[union-attr]
    sp = sel(["TC-01"], "all (1)", scenario_packs=[{"name": "held-out"}])
    assert sp is not None and (sp.suite_size, sp.scenario_pack) == (None, True)
    assert (
        build_card_data([_tool_eval_run(excluded_scenarios=["TC-05", "TC-06"])]).tool_eval.excluded
        == 2
    )  # type: ignore[union-attr]

    all_inf = build_card_data(
        [
            _tool_eval_run(
                final_score=None,
                rating="Withheld",
                excluded_scenarios=["TC-01", "TC-02"],
                category_scores=[],
                scenario_results=[
                    {"scenario_id": "TC-01", "status": "fail", "failure_kind": "timeout"},
                    {"scenario_id": "TC-02", "status": "fail", "failure_kind": "timeout"},
                ],
            )
        ]
    ).tool_eval
    assert all_inf is not None and (
        all_inf.passed,
        all_inf.partial,
        all_inf.failed,
        all_inf.total,
        all_inf.excluded,
    ) == (0, 0, 0, 0, 2)

    def _tc(p, pa, m):
        r = _trial(80, m, trials=2)
        r["scores"]["category_scores"] = [
            {"category": "A", "percent": 50.0, "pass_count": p, "partial_count": pa}
        ]
        return r

    sum_t = build_card_data([_tc(2, 1, 1), _tc(1, 2, 2)]).tool_eval
    assert sum_t is not None and (sum_t.passed, sum_t.partial, sum_t.failed, sum_t.total) == (
        2,
        1,
        0,
        3,
    )


def test_stream_buffered_and_drift_summary_mapping() -> None:
    buffered_perf = _perf_run()
    buffered_perf["scores"]["results"] = [{**_perf_row(0, 1), "stream_buffered": True}]
    drift_run = {
        "run_id": "run-drift-1",
        "created_at": "2026-10-10T12:05:00+00:00",
        "status": "completed",
        "model": "qwen",
        "run_type": "kl-drift",
        "config": {"model": "qwen", "base_url": PRIVATE["base_url"]},
        "scores": {
            "ref_deployment": {
                "model": "Qwen/Qwen3-32B-FP16",
                "endpoint_identity": f"http://internal/{PRIVATE['hostname']}",
            },
            "overall_weighted": {
                "mean_kl_lb_nats": 0.0234,
                "mean_kl_lb_is_infinite": False,
                "p95_kl_lb_nats": 0.0812,
                "mean_jsd_lb_bits": 0.0115,
                "top1_agreement_rate": 0.945,
            },
            "strata": [{"stratum": "tool_decision", "mean_kl_lb_nats": 0.0412}],
        },
        "metadata": _metadata(),
    }

    card = build_card_data([_tool_eval_run(), buffered_perf, drift_run])
    assert card.perf[0].stream_buffered is True
    assert "stream buffered" in perf_warnings(card)
    assert card.drift == DriftCardSummary(
        mean_kl_nats=0.0234,
        p95_kl_nats=0.0812,
        jsd_bits=0.0115,
        same_top1_pct=94.5,
        verdict="moderate drift",
        note="vs Qwen/Qwen3-32B-FP16",
    )
    assert PRIVATE["hostname"] not in (card.drift.note or "")

    drift_inf = {
        **drift_run,
        "created_at": "2026-10-10T12:06:00+00:00",
        "scores": {
            "ref_deployment": {"model": "fp16-base"},
            "overall_weighted": {
                "mean_kl_lb_nats": None,
                "mean_kl_lb_is_infinite": True,
                "p95_kl_lb_nats": None,
                "mean_jsd_lb_bits": 0.25,
                "top1_agreement_rate": 0.5,
            },
            "strata": [],
        },
    }
    card_inf = build_card_data([_tool_eval_run(), drift_inf])
    assert card_inf.drift is not None
    assert (
        card_inf.drift.mean_kl_nats,
        card_inf.drift.verdict,
        card_inf.drift.same_top1_pct,
    ) == (math.inf, "high drift", 50.0)

    # Standalone kl-drift session loads via build_card_data and run_summary formats headline/detail
    drift_local_path = {
        **drift_run,
        "created_at": "2026-10-10T12:07:00+00:00",
        "scores": {
            "common_k": 20,
            "total_positions": 36,
            "ref_deployment": {"model": "/home/alice/models/qwen3-bf16.gguf"},
            "overall_weighted": {
                "mean_kl_lb_nats": 0.008,
                "mean_kl_lb_is_infinite": False,
                "p95_kl_lb_nats": 0.025,
                "mean_jsd_lb_bits": 0.004,
                "top1_agreement_rate": None,
            },
            "strata": [
                {
                    "stratum": "tool_decision",
                    "count": 12,
                    "mean_kl_lb_nats": 0.012,
                    "p95_kl_lb_nats": 0.030,
                    "top1_agreement_rate": 0.91,
                }
            ],
        },
    }
    standalone = build_card_data([drift_local_path])
    assert standalone.drift is not None
    assert standalone.drift.note == "vs qwen3-bf16.gguf"
    assert "/home/alice" not in (standalone.drift.note or "")
    assert standalone.drift.same_top1_pct is None

    from tool_eval_bench.application import run_summary

    assert run_summary.type_label("kl-drift") == "KL drift"
    assert run_summary.headline(drift_local_path) == {
        "label": "mean KL",
        "value": 0.008,
        "unit": "nats",
        "detail": None,
    }
    det = run_summary.detail(drift_local_path)
    assert det is not None and det["table"] is not None
    assert det["table"]["rows"][0]["stratum"] == "tool_decision"


def test_perf_completion_suite_kind_empty_drift_and_status_regressions() -> None:
    from tool_eval_bench.application import run_summary
    from tool_eval_bench.application.card_data import (
        PerfCompletionState,
        SuiteKind,
        _perf_completion_state,
        normalize_run_status,
    )

    # PerfCompletionState covers legacy-no-cells, complete, partial-cells, and interrupted.
    assert _perf_completion_state({**_perf_run(), "scores": {"samples": 9}}) == (
        0,
        PerfCompletionState.LEGACY_NO_CELLS,
    )
    assert _perf_completion_state(_perf_run()) == (0, PerfCompletionState.COMPLETE)
    partial_failed = _perf_run()
    partial_failed["status"] = "failed"
    partial_failed["scores"]["failed"] = 2
    assert _perf_completion_state(partial_failed) == (2, PerfCompletionState.PARTIAL_CELLS)
    aborted_no_count = _perf_run()
    aborted_no_count["status"] = "failed"
    assert _perf_completion_state(aborted_no_count) == (0, PerfCompletionState.INTERRUPTED)

    # Empty / unusable kl-drift runs must raise CardDataUnavailable instead of blank cards.
    for bad_scores in (
        {"overall_weighted": {}},
        {"overall_weighted": {"mean_kl_lb_nats": math.nan, "mean_jsd_lb_bits": None}},
        {"ref_deployment": {"model": "fp16"}},
    ):
        empty_drift = {
            "run_id": "d-empty",
            "created_at": "2026-10-12T00:00:00+00:00",
            "status": "completed",
            "model": "qwen",
            "run_type": "kl-drift",
            "config": {"model": "qwen"},
            "scores": bad_scores,
            "metadata": _metadata(),
        }
        with pytest.raises(CardDataUnavailable, match="has a section a card can show"):
            build_card_data([empty_drift])
        paired = build_card_data([_tool_eval_run(), empty_drift])
        assert paired.drift is None and paired.created_at == "2026-10-10T12:05:00+00:00"

    # Non-finite accuracy fallback values are dropped (matching needle_summary).
    for bad_val in (math.nan, math.inf, -math.inf):
        r_bad = _plugin_run("gsm8k", 50.0, "2026-10-10T00:00:00+00:00")
        r_bad["scores"]["accuracy"] = bad_val
        assert build_card_data([r_bad, _needle_run()]).accuracy == ()

    # SuiteKind prevents contradictory pack/hardmode/hardmode_only flags.
    hard_ids = [s.id for s in HARDMODE_SCENARIOS]
    pack_with_hard = _tool_eval_run()
    pack_with_hard["config"].update(scenario_ids=hard_ids, scenario_packs=[{"name": "held-out"}])
    sp_te = build_card_data([pack_with_hard]).tool_eval
    assert sp_te is not None and (sp_te.scenario_pack, sp_te.hardmode, sp_te.hardmode_only) == (
        True,
        False,
        False,
    )
    t_old = _trial(80, 1, trials=2)
    t_old["scores"]["category_scores"].append(
        {"category": "P", "label": "Hard Mode", "percent": 50.0, "pass_count": 1}
    )
    t_new = _trial(90, 2, trials=2)
    multi_hm = build_card_data([t_new, t_old]).tool_eval
    assert multi_hm is not None and (
        multi_hm.hardmode,
        multi_hm.hardmode_only,
        multi_hm.scenario_pack,
    ) == (True, False, False)
    assert SuiteKind.HARDMODE_ONLY.hardmode is True

    # Status normalization distinguishes None (legacy completed) from blank strings (unknown).
    assert normalize_run_status({"run_id": "legacy"}) == "completed"
    assert normalize_run_status({"run_id": "blank", "status": "   "}) == "unknown"
    assert normalize_run_status({"run_id": "num", "status": 7}) == "7"
    blank_status = {**_needle_run(), "status": ""}
    with pytest.raises(CardDataUnavailable):
        build_card_data([blank_status])
    assert run_summary.session_entry(blank_status)["status"] == "unknown"

    # Count-only needle runs: 0 answered -> NaN (omitted from headline/detail), 9 answered 0 hits -> 0.0.
    zero_answered = _needle_run(cells=False)
    zero_answered["scores"].update(total=9, retrieved=0, errors=9, effective_context=None)
    za_sum = card_data.needle_summary(zero_answered)
    assert math.isnan(za_sum.accuracy) and za_sum.errors == 9
    assert run_summary.headline(zero_answered) is None
    assert [s["label"] for s in run_summary.detail(zero_answered)["stats"]] == ["Errored cells"]  # type: ignore[index]

    all_missed = _needle_run(cells=False)
    all_missed["scores"].update(total=10, retrieved=0, errors=1, effective_context=None)
    assert card_data.needle_summary(all_missed).accuracy == 0.0
    assert run_summary.headline(all_missed) == {
        "label": "retrieval",
        "value": 0.0,
        "unit": "%",
        "detail": None,
    }


def test_kl_scalar_precedence_across_card_and_run_summary() -> None:
    from tool_eval_bench.application import run_summary

    def _drift(overall: dict[str, object], strata: list[dict[str, object]] | None = None) -> dict:
        return {
            "run_id": "d-prec",
            "created_at": "2026-10-10T12:08:00+00:00",
            "status": "completed",
            "model": "qwen",
            "run_type": "kl-drift",
            "config": {"model": "qwen"},
            "scores": {
                "overall_weighted": overall,
                "strata": strata or [],
            },
            "metadata": _metadata(),
        }

    # mean_kl_lb_is_infinite=True wins over finite mean and finite p95 everywhere.
    contradictory = _drift(
        {
            "mean_kl_lb_nats": 0.01,
            "mean_kl_lb_is_infinite": True,
            "p95_kl_lb_nats": 0.5,
            "top1_agreement_rate": 0.8,
        },
        strata=[
            {
                "stratum": "tool_select",
                "count": 4,
                "mean_kl_lb_nats": None,
                "mean_kl_lb_is_infinite": True,
                "p95_kl_lb_nats": 0.2,
                "p95_kl_lb_is_infinite": False,
                "top1_agreement_rate": 0.5,
            }
        ],
    )
    assert run_summary.headline(contradictory) == {
        "label": "mean KL",
        "value": "inf",
        "unit": "nats",
        "detail": "top1 80.0%",
    }
    det = run_summary.detail(contradictory)
    assert det is not None and det["stats"][0]["value"] == "inf"
    assert det["table"]["rows"][0]["mean_kl"] == "inf"
    c_card = build_card_data([contradictory])
    assert c_card.drift is not None and (
        c_card.drift.mean_kl_nats,
        c_card.drift.verdict,
    ) == (math.inf, "high drift")

    # Infinite flag on mean with null mean must not fall through to finite p95.
    inf_mean_only = _drift(
        {"mean_kl_lb_nats": None, "mean_kl_lb_is_infinite": True, "p95_kl_lb_nats": 0.5}
    )
    assert run_summary.headline(inf_mean_only) == {
        "label": "mean KL",
        "value": "inf",
        "unit": "nats",
        "detail": None,
    }

    # Infinite p95 without mean reports "p95 KL", not "mean KL".
    p95_inf = _drift({"mean_kl_lb_nats": None, "p95_kl_lb_is_infinite": True})
    assert run_summary.headline(p95_inf) == {
        "label": "p95 KL",
        "value": "inf",
        "unit": "nats",
        "detail": None,
    }

    # Truthy non-bool string flag ("false") must not be treated as infinite.
    str_flag = _drift({"mean_kl_lb_nats": 0.02, "mean_kl_lb_is_infinite": "false"})
    assert run_summary.headline(str_flag) == {
        "label": "mean KL",
        "value": 0.02,
        "unit": "nats",
        "detail": None,
    }
    assert build_card_data([str_flag]).drift.mean_kl_nats == 0.02  # type: ignore[union-attr]

    # Empty overall_weighted yields None headline.
    assert run_summary.headline(_drift({})) is None
    assert run_summary.headline({"run_type": "kl-drift", "scores": {}}) is None


def test_card_domain_enums_invariants_and_perf_summary() -> None:
    from tool_eval_bench.domain.card import (
        AccuracyResult,
        CardData,
        NeedleCellOutcome,
        NeedleSummary,
        PerfSummary,
        SuiteMode,
        ToolEvalSummary,
    )

    assert NeedleCell(1024, 0.5, found=True).outcome is NeedleCellOutcome.FOUND
    assert NeedleCell(1024, 0.5, found=False).outcome is NeedleCellOutcome.MISSED
    assert NeedleCell(1024, 0.5, found=False, error=True).outcome is NeedleCellOutcome.ERROR
    with pytest.raises(ValueError, match="found=True and error=True"):
        NeedleCell(1024, 0.5, found=True, error=True)

    assert ToolEvalSummary(80.0, "Good", 1, 0, 0, 1).suite_mode is SuiteMode.PUBLIC
    assert (
        ToolEvalSummary(80.0, "Good", 1, 0, 0, 1, hardmode=True).suite_mode
        is SuiteMode.PUBLIC_PLUS_HARDMODE
    )
    assert (
        ToolEvalSummary(80.0, "Good", 1, 0, 0, 1, hardmode=True, hardmode_only=True).suite_mode
        is SuiteMode.HARDMODE_ONLY
    )
    assert (
        ToolEvalSummary(80.0, "Good", 1, 0, 0, 1, scenario_pack=True).suite_mode
        is SuiteMode.SCENARIO_PACK
    )
    with pytest.raises(ValueError, match="hardmode=False and hardmode_only=True"):
        ToolEvalSummary(80.0, "Good", 1, 0, 0, 1, hardmode=False, hardmode_only=True)
    with pytest.raises(ValueError, match="scenario_pack=True and hardmode_only=True"):
        ToolEvalSummary(
            80.0, "Good", 1, 0, 0, 1, hardmode=True, hardmode_only=True, scenario_pack=True
        )

    assert NeedleSummary(cells=(), accuracy=0.75, effective_context=1024).accuracy_or_none == 0.75
    assert (
        NeedleSummary(cells=(), accuracy=math.nan, effective_context=None).accuracy_or_none is None
    )
    assert AccuracyResult("GSM8K", 0.5).accuracy_or_none == 0.5
    assert AccuracyResult("GSM8K", math.nan).accuracy_or_none is None

    empty_card = CardData(model="m", tool_version="1.0", created_at="2026-10-10")
    assert empty_card.perf_summary is None
    perf_card = build_card_data([_perf_run()])
    assert perf_card.perf_summary == PerfSummary(
        preset="long",
        pp=2048,
        tg=128,
        points=perf_card.perf,
        failed_cells=0,
        incomplete=False,
    )


def test_perf_points_defensively_coerces_malformed_rows() -> None:
    from tool_eval_bench.application.card_data import perf_points

    run = _perf_run()
    run["scores"]["results"] = [
        {
            "concurrency": "oops",
            "requested_depth": float("inf"),
            "pp_tps": "bad",
            "tg_tps": "50.0",
            "tg_req_tps": float("nan"),
            "ttft_ms": True,
        },
        {
            "concurrency": 2,
            "depth": 4096,
            "pp_tps": 1000.0,
            "tg_tps": 80.0,
            "tg_req_tps": float("inf"),
            "ttft_ms": 200.0,
        },
    ]
    pts = perf_points(run)
    assert len(pts) == 2
    assert (pts[0].depth, pts[0].concurrency, pts[0].tg_tps, pts[0].pp_tps, pts[0].ttft_ms) == (
        0,
        1,
        50.0,
        0.0,
        0.0,
    )
    # Non-finite tg_req_tps falls back to tg_tps_total / concurrency rather than propagating inf.
    assert pts[1].tg_tps == pytest.approx(40.0)
    assert pts[1].tg_estimated is True


def test_resolved_card_data_and_build_card_comparison_edge_cases(monkeypatch) -> None:
    from tool_eval_bench.application.card_data import (
        ResolvedCardData,
        build_card_comparison,
        build_resolved_card_data,
        load_resolved_card_data,
    )

    scen_pass = [
        {"scenario_id": "TC-01", "title": "S1", "category": "A", "status": "pass", "points": 2}
    ]
    scen_fail = [
        {"scenario_id": "TC-01", "title": "S1", "category": "A", "status": "fail", "points": 0}
    ]

    old_valid = {
        **_tool_eval_run(
            created_at="2026-10-10T10:00:00+00:00",
            final_score=20.0,
            scenario_results=scen_fail,
        ),
        "run_id": "r-old",
    }
    new_empty = {
        **_tool_eval_run(
            created_at="2026-10-10T12:00:00+00:00",
            final_score=90.0,
            scenario_results=[],
        ),
        "run_id": "r-new-empty",
    }
    new_malformed = {
        **_tool_eval_run(
            created_at="2026-10-10T12:00:00+00:00",
            final_score=90.0,
            scenario_results=["not-a-mapping", {"missing_id": True}],
        ),
        "run_id": "r-new-malformed",
    }
    rhs_valid = {
        **_tool_eval_run(
            created_at="2026-10-10T12:05:00+00:00",
            final_score=100.0,
            scenario_results=scen_pass,
        ),
        "run_id": "r-rhs",
    }

    rhs_resolved = build_resolved_card_data([rhs_valid])
    assert rhs_resolved.tool_eval_run is rhs_valid

    # Newest tool_eval with empty or malformed scenario_results must not fall back to older run.
    for newest in (new_empty, new_malformed):
        lhs_resolved = build_resolved_card_data([old_valid, newest])
        assert lhs_resolved.card.tool_eval is not None
        assert lhs_resolved.card.tool_eval.score == 90.0
        assert lhs_resolved.tool_eval_run is newest
        assert build_card_comparison(lhs_resolved, rhs_resolved) is None
        assert build_card_comparison(rhs_resolved, lhs_resolved) is None

    # Blank status is excluded consistently from both card summary and tool_eval_run.
    blank_status = {
        **_tool_eval_run(
            created_at="2026-10-10T13:00:00+00:00",
            final_score=5.0,
            scenario_results=scen_pass,
        ),
        "run_id": "r-blank",
        "status": "   ",
    }
    resolved_skip_blank = build_resolved_card_data([old_valid, blank_status])
    assert resolved_skip_blank.tool_eval_run is old_valid
    assert resolved_skip_blank.card.tool_eval is not None
    assert resolved_skip_blank.card.tool_eval.score == 20.0
    cmp_ok = build_card_comparison(resolved_skip_blank, rhs_resolved)
    assert cmp_ok is not None
    assert cmp_ok["run_a"]["run_id"] == "r-old"
    assert cmp_ok["run_b"]["run_id"] == "r-rhs"
    assert cmp_ok["summary"]["improved"] == 1

    # Tie-breaking on identical created_at picks the exact same run for card and paired stats.
    tie_a = {
        **_tool_eval_run(
            created_at="2026-10-10T12:00:00+00:00",
            final_score=30.0,
            scenario_results=scen_fail,
        ),
        "run_id": "r-tie-a",
    }
    tie_b = {
        **_tool_eval_run(
            created_at="2026-10-10T12:00:00+00:00",
            final_score=70.0,
            scenario_results=scen_pass,
        ),
        "run_id": "r-tie-b",
    }
    resolved_tie = build_resolved_card_data([tie_a, tie_b])
    assert resolved_tie.card.tool_eval is not None
    assert resolved_tie.tool_eval_run is tie_b
    assert resolved_tie.card.tool_eval.score == 70.0

    # Multi-trial sessions set tool_eval_run=None and suppress paired comparison.
    t1 = {**_trial(80.0, 1, trials=2), "run_id": "mt-1"}
    t1["scores"]["scenario_results"] = scen_pass
    t2 = {**_trial(90.0, 2, trials=2), "run_id": "mt-2"}
    t2["scores"]["scenario_results"] = scen_fail
    resolved_mt = build_resolved_card_data([t1, t2])
    assert resolved_mt.card.tool_eval is not None and resolved_mt.card.tool_eval.trials == 2
    assert resolved_mt.tool_eval_run is None
    assert build_card_comparison(resolved_mt, rhs_resolved) is None
    assert build_card_comparison(rhs_resolved, resolved_mt) is None
    # Defense in depth when a caller constructs a multi-trial ResolvedCardData with a run attached.
    mt_with_run = ResolvedCardData(card=resolved_mt.card, tool_eval_run=t2)
    assert build_card_comparison(mt_with_run, rhs_resolved) is None
    assert build_card_comparison(rhs_resolved, mt_with_run) is None

    # Non-tool_eval cards have tool_eval_run=None and produce no paired comparison.
    needle_only = build_resolved_card_data([_needle_run()])
    assert needle_only.tool_eval_run is None
    assert build_card_comparison(needle_only, rhs_resolved) is None
    assert build_card_comparison(rhs_resolved, needle_only) is None

    # load_resolved_card_data delegates consistently with load_card_data.
    with monkeypatch.context() as mp:
        mp.setattr(card_data.run_queries, "database_exists", lambda: True)
        mp.setattr(
            card_data.run_queries,
            "get_runs",
            lambda rids, **_: {rid: rhs_valid for rid in rids},
        )
        loaded = load_resolved_card_data(run_ids=["r-rhs"])
        assert loaded.tool_eval_run is rhs_valid
        assert loaded.card == load_card_data(run_ids=["r-rhs"])
