"""Gap tests for application/resume.py validation errors and prior-result merging."""

from __future__ import annotations

from typing import Any

import pytest

from tool_eval_bench.application.resume import (
    ResumeRejected,
    plan_stored_resume,
    prior_results_for_resume,
)
from tool_eval_bench.application.run_config import RunSettings, build_run_config
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

_URL = "http://localhost:8000"


def _stored_run(**overrides: Any) -> dict[str, Any]:
    scenarios = [s for s in ALL_SCENARIOS if s.id in {"TC-01", "TC-02"}]
    values: dict[str, Any] = {
        "model": "m",
        "backend": "vllm",
        "base_url": _URL,
        "temperature": 0.0,
        "timeout_seconds": 120.0,
        "max_turns": 8,
        "seed": None,
        "reference_date": None,
        "concurrency": 1,
        "error_rate": 0.0,
        "alpha": 0.7,
        "extra_params": None,
        "context_pressure_config": None,
        "weight_by_difficulty": False,
    }
    values.update(overrides)
    return {
        "status": "interrupted",
        "run_type": "tool_eval",
        "config": build_run_config(RunSettings(**values), scenarios=scenarios, metadata={}),
    }


def test_plan_rejects_non_tool_eval_run_type() -> None:
    run = _stored_run()
    run["run_type"] = "perf"
    with pytest.raises(ResumeRejected, match="Only tool_eval runs"):
        plan_stored_resume(run, [], base_url=_URL)


def test_plan_rejects_non_dict_config() -> None:
    run = {"status": "interrupted", "run_type": "tool_eval", "config": ["bad"]}
    with pytest.raises(ResumeRejected, match="malformed"):
        plan_stored_resume(run, [], base_url=_URL)


def test_plan_rejects_invalid_wire_format() -> None:
    with pytest.raises(ResumeRejected, match="Unknown --format"):
        plan_stored_resume(_stored_run(), [], base_url=_URL, wire_format="bogus")


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("temperature", True),
        ("temperature", "not-a-float"),
        ("temperature", float("inf")),
        ("timeout_seconds", float("-inf")),
        ("error_rate", None),
        ("alpha", "bad"),
        ("max_turns", True),
        ("max_turns", "eight"),
        ("concurrency", None),
        ("concurrency", False),
    ],
)
def test_plan_rejects_invalid_numeric_config_fields(key: str, bad_value: Any) -> None:
    run = _stored_run()
    run["config"] = {**run["config"], key: bad_value}
    with pytest.raises(ResumeRejected, match=key):
        plan_stored_resume(run, [], base_url=_URL)


def test_plan_rejects_stored_reviewer_missing_model() -> None:
    run = _stored_run()
    run["config"] = {**run["config"], "reviewer": {"scope": "turns"}}
    with pytest.raises(ResumeRejected, match="no model"):
        plan_stored_resume(run, [], base_url=_URL)


def test_plan_rejects_unrebuildable_stored_reviewer() -> None:
    run = _stored_run()
    run["config"] = {
        **run["config"],
        "reviewer": {"model": "critic", "scope": "invalid_scope", "max_rounds": 1},
    }
    with pytest.raises(ResumeRejected, match="cannot be rebuilt"):
        plan_stored_resume(run, [], base_url=_URL)


def test_prior_results_for_resume_prefers_final_scores_over_checkpoints() -> None:
    prev_run = {
        "scores": {
            "scenario_results": [
                {"scenario_id": "TC-01", "status": "pass", "points": 2, "source": "final"},
                {"status": "fail"},  # missing scenario_id -> skipped
            ]
        }
    }
    checkpoints = [
        {"scenario_id": "TC-01", "status": "fail", "points": 0, "source": "checkpoint"},
        {"scenario_id": "TC-02", "status": "partial", "points": 1, "source": "checkpoint"},
    ]
    merged = {r["scenario_id"]: r for r in prior_results_for_resume(prev_run, checkpoints)}
    assert merged["TC-01"]["source"] == "final"
    assert merged["TC-02"]["source"] == "checkpoint"

    # Without checkpoints, only scored results with scenario_id are returned.
    assert [r["scenario_id"] for r in prior_results_for_resume(prev_run, [])] == ["TC-01"]


@pytest.mark.parametrize("run_type", ["perf", "spec-bench", "context-pressure"])
def test_cli_load_resumable_rejects_non_tool_eval_runs(
    monkeypatch: pytest.MonkeyPatch, run_type: str
) -> None:
    import argparse
    import io
    import json

    from rich.console import Console

    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli.headless import HeadlessConsole
    from tool_eval_bench.cli.resume_mode import _load_resumable

    monkeypatch.setattr(
        run_queries,
        "resume_state",
        lambda _rid: ({"run_id": "m-1", "status": "failed", "run_type": run_type}, []),
    )
    args = argparse.Namespace(resume="m-1")
    out = io.StringIO()
    with pytest.raises(SystemExit) as exc_info:
        _load_resumable(args, Console(file=out, width=200))
    assert exc_info.value.code == 1
    assert "only tool_eval runs can be resumed" in out.getvalue()

    err = io.StringIO()
    monkeypatch.setattr("sys.stderr", err)
    with pytest.raises(SystemExit) as exc_json:
        _load_resumable(args, HeadlessConsole())
    assert exc_json.value.code == 1
    event = json.loads(err.getvalue().splitlines()[-1])
    assert event["error"] == "run_failed"
    assert "only tool_eval runs can be resumed" in event["message"]


@pytest.mark.parametrize(("status", "expected_allow"), [("interrupted", False), ("running", True)])
def test_cli_plan_resume_sets_allow_running_claim_by_prior_status(
    monkeypatch: pytest.MonkeyPatch, status: str, expected_allow: bool
) -> None:
    import io

    from rich.console import Console

    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.cli.resume_mode import _plan_resume
    from tool_eval_bench.cli.session_setup import _Target

    stored = _stored_run()
    stored["status"] = status
    monkeypatch.setattr(run_queries, "resume_state", lambda _rid: (stored, []))

    args = make_parser().parse_args(
        ["--model", "m", "--backend", "vllm", "--base-url", _URL, "--scenarios", "TC-01", "TC-02"]
    )
    args.resume = "r-status"
    target = _Target(
        args=args,
        parser=make_parser(),
        console=Console(file=io.StringIO(), width=200),
        model="m",
        display_name="m",
        backend="vllm",
        base_url=_URL,
        display_url=_URL,
        api_key=None,
        wire_format="openai",
        extra_params={},
        run_context=None,
    )
    plan = _plan_resume(target, None)
    assert target.resume_plan is plan
    assert plan.run_id == "r-status"
    assert plan.allow_running_claim is expected_allow
    assert args._resume_allow_running_claim is expected_allow
    assert args._resume_planned is True


# ---------------------------------------------------------------------------
# Absorbed from test_stored_resume.py
# ---------------------------------------------------------------------------


def _stored_plan_run(**overrides: Any) -> dict[str, Any]:
    scenarios = [s for s in ALL_SCENARIOS if s.id in {"TC-01", "TC-02", "TC-03"}]
    values: dict[str, Any] = {
        "model": "m",
        "backend": "vllm",
        "base_url": _URL,
        "temperature": 0.0,
        "timeout_seconds": 120.0,
        "max_turns": 8,
        "seed": 7,
        "reference_date": "2026-01-15",
        "concurrency": 1,
        "error_rate": 0.0,
        "alpha": 0.7,
        "extra_params": {"top_p": 0.9},
        "context_pressure_config": None,
        "weight_by_difficulty": False,
    }
    values.update(overrides)
    return {
        "status": "interrupted",
        "config": build_run_config(RunSettings(**values), scenarios=scenarios, metadata={}),
    }


def _stored_plan_result(sid: str, **overrides: Any) -> dict[str, Any]:
    return {
        "scenario_id": sid,
        "status": "fail",
        "points": 0,
        "summary": "s",
        "raw_log": "trace",
        **overrides,
    }


def _stored_plan_reviewed(reviewer_url: str | None) -> dict[str, Any]:
    from tool_eval_bench.application.reviewer import resolve_reviewer, reviewer_config
    from tool_eval_bench.domain.review import ReviewerSettings

    block = reviewer_config(
        resolve_reviewer(
            ReviewerSettings(model="critic", base_url=reviewer_url, scope="tools", max_rounds=2),
            base_url=_URL,
            api_key=None,
            wire_format=None,
            extra_headers=None,
            session_header=None,
            temperature=0.0,
            timeout_seconds=120.0,
            seed=7,
            extra_params={"top_p": 0.9},
        )
    )
    return _stored_plan_run(reviewer=block)


def test_plan_keeps_model_outcomes_and_reruns_infrastructure_failures() -> None:
    checkpoints = [
        _stored_plan_result("TC-01", status="pass", points=2),
        _stored_plan_result("TC-02", failure_kind="timeout"),
    ]
    plan = plan_stored_resume(_stored_plan_run(), checkpoints, base_url=_URL)
    assert [r["scenario_id"] for r in plan.reusable] == ["TC-01"]
    assert [s.id for s in plan.remaining] == ["TC-02", "TC-03"]
    assert [s.id for s in plan.scenarios] == ["TC-01", "TC-02", "TC-03"]
    assert plan.settings.seed == 7
    assert plan.settings.reference_date == "2026-01-15"
    assert plan.settings.extra_params == {"top_p": 0.9}


def test_plan_rejects_a_different_endpoint() -> None:
    with pytest.raises(ResumeRejected, match="endpoint_id"):
        plan_stored_resume(_stored_plan_run(), [], base_url="http://elsewhere:9000")


def test_plan_accepts_another_spelling_of_the_same_endpoint() -> None:
    plan = plan_stored_resume(_stored_plan_run(), [], base_url=f"{_URL}/v1/")
    assert len(plan.remaining) == 3


def test_plan_rejects_runs_without_a_scenario_list() -> None:
    with pytest.raises(ResumeRejected, match="scenario list"):
        plan_stored_resume({"status": "interrupted", "config": {"model": "m"}}, [], base_url=_URL)


def test_plan_rejects_held_out_pack_scenarios() -> None:
    run = _stored_plan_run()
    run["config"]["scenario_ids"] = ["TC-01", "PACK-01"]
    with pytest.raises(ResumeRejected, match="--scenario-pack"):
        plan_stored_resume(run, [], base_url=_URL)


def test_plan_rebuilds_a_reviewer_on_the_benchmarked_server() -> None:
    plan = plan_stored_resume(_stored_plan_reviewed(None), [], base_url=_URL)

    assert plan.reviewer is not None
    assert (plan.reviewer.model, plan.reviewer.scope, plan.reviewer.max_rounds) == (
        "critic",
        "tools",
        2,
    )
    assert plan.reviewer.base_url is None and plan.reviewer.api_key is None
    assert plan.settings.reviewer is not None


def test_plan_rebuilds_a_reviewer_elsewhere_from_its_url() -> None:
    plan = plan_stored_resume(
        _stored_plan_reviewed("http://critic.test:8001"),
        [],
        base_url=_URL,
        reviewer_base_url="http://critic.test:8001/v1",
    )

    assert plan.reviewer is not None
    assert plan.reviewer.base_url == "http://critic.test:8001/v1"


@pytest.mark.parametrize("reviewer_url", [None, "http://other.test:8001"])
def test_plan_rejects_a_reviewer_at_another_endpoint(reviewer_url: str | None) -> None:
    with pytest.raises(ResumeRejected, match="reviewer endpoint_id"):
        plan_stored_resume(
            _stored_plan_reviewed("http://critic.test:8001"),
            [],
            base_url=_URL,
            reviewer_base_url=reviewer_url,
        )


def test_plan_keeps_a_solo_run_solo() -> None:
    assert plan_stored_resume(_stored_plan_run(), [], base_url=_URL).reviewer is None


def test_result_requires_rerun_for_corrupt_checkpoints() -> None:
    from tool_eval_bench.application.resume import result_requires_rerun

    assert result_requires_rerun({}) is True
    assert result_requires_rerun(_stored_plan_result("  ")) is True
    assert result_requires_rerun({**_stored_plan_result("TC-01"), "scenario_id": 123}) is True
    assert result_requires_rerun(_stored_plan_result("TC-01", raw_log=" ")) is True
    assert result_requires_rerun(_stored_plan_result("TC-01", status="weird")) is True
    assert result_requires_rerun(_stored_plan_result("TC-01", status="pass", points=True)) is True
    assert (
        result_requires_rerun(
            _stored_plan_result("TC-01", status="partial", points=1, failure_kind="timeout")
        )
        is False
    )
    assert result_requires_rerun(_stored_plan_result("TC-01", failure_kind="timeout")) is True
    assert result_requires_rerun(_stored_plan_result("TC-01")) is False


@pytest.mark.parametrize(
    ("status", "expected_error"),
    [
        ("interrupted", None),
        ("running", None),
        ("completed", "already completed"),
        ("failed", "cannot be resumed"),
        ("", "cannot be resumed"),
        (None, "cannot be resumed"),
        ("bogus", "cannot be resumed"),
    ],
)
def test_plan_requires_explicit_resumable_status(
    status: str | None, expected_error: str | None
) -> None:
    run = _stored_plan_run()
    run["status"] = status
    if expected_error is None:
        plan = plan_stored_resume(run, [], base_url=_URL)
        assert [s.id for s in plan.remaining] == ["TC-01", "TC-02", "TC-03"]
    else:
        with pytest.raises(ResumeRejected, match=expected_error):
            plan_stored_resume(run, [], base_url=_URL)


def test_stored_resume_guards_corrupt_numbers() -> None:
    for key, value in (("temperature", float("nan")), ("max_turns", None)):
        bad = _stored_plan_run()
        bad["config"] = {**bad["config"], key: value}
        with pytest.raises(ResumeRejected, match=key):
            plan_stored_resume(bad, [], base_url=_URL)


# ---------------------------------------------------------------------------
# Absorbed from test_resume_context_pressure.py
# ---------------------------------------------------------------------------

_PRESSURE_CONTEXT = 32_768


def _pressure_dict(
    ratio: float, context_size: int = _PRESSURE_CONTEXT, fill_tokens: int = 15_190
) -> dict:
    from tool_eval_bench.runner.context_pressure import compute_fill_budget

    return {
        "ratio": ratio,
        "fill_tokens": fill_tokens,
        "fill_tokens_target": compute_fill_budget(context_size, ratio),
        "context_size": context_size,
    }


def _pressure_half() -> dict:
    return _pressure_dict(0.5)


def _pressure_mismatches(previous: dict[str, Any], current: dict[str, Any] | None) -> list[str]:
    from tool_eval_bench.cli.dispatch import _resume_config_mismatches
    from tool_eval_bench.cli.legacy_parser import _make_parser

    return _resume_config_mismatches(
        previous,
        model="m",
        backend="vllm",
        base_url="http://localhost:8000",
        scenarios=[],
        args=_make_parser().parse_args([]),
        extra_params=None,
        scenario_packs=None,
        context_pressure=current,
    )


def _fixed_fill(fill: int, context_size: int = _PRESSURE_CONTEXT, ratio: float = 0.5) -> dict:
    return {
        "ratio": ratio,
        "fill_tokens": fill + 7,
        "fill_tokens_target": fill,
        "fill_tokens_requested": fill,
        "context_size": context_size,
    }


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (_pressure_dict(0.5), _pressure_dict(0.6), "context_pressure ratio (was 0.5, now 0.6)"),
        ({}, _pressure_dict(0.5), "context_pressure (was off, now 0.5)"),
        (_pressure_dict(0.5), None, "context_pressure (was 0.5, now off)"),
        (
            _pressure_dict(0.5),
            _pressure_dict(0.5, context_size=65_536),
            "context_pressure fill",
        ),
        (
            {**_pressure_dict(0.5), "fill_tokens_requested": None},
            {**_pressure_dict(0.8), "fill_tokens_requested": None},
            "context_pressure ratio (was 0.5, now 0.8)",
        ),
    ],
    ids=[
        "ratio-differs",
        "added",
        "removed",
        "context-size-changes-fill",
        "null-fill-tokens-ratio-differs",
    ],
)
def test_resume_refuses_a_pressure_change(
    previous: dict[str, Any], current: dict[str, Any] | None, expected: str
) -> None:
    mismatches = _pressure_mismatches({"context_pressure": previous} if previous else {}, current)
    assert len(mismatches) == 1
    assert expected in mismatches[0]


def test_resume_accepts_the_same_pressure_after_a_server_restart() -> None:
    from tool_eval_bench.runner.context_pressure import compute_fill_budget

    half = _pressure_half()
    drifted = _PRESSURE_CONTEXT - 64
    assert compute_fill_budget(drifted, 0.5) == half["fill_tokens_target"]
    restarted = _pressure_dict(0.5, context_size=drifted, fill_tokens=15_201)
    assert _pressure_mismatches({"context_pressure": half}, restarted) == []


def test_resume_accepts_a_run_without_pressure() -> None:
    assert _pressure_mismatches({"model": "m"}, None) == []


def test_resume_compares_only_the_ratio_for_a_run_without_a_fill_target() -> None:
    legacy = {"ratio": 0.5, "fill_tokens": 14_000, "context_size": 16_384}
    assert _pressure_mismatches({"context_pressure": legacy}, _pressure_dict(0.5)) == []
    assert _pressure_mismatches({"context_pressure": legacy}, _pressure_dict(0.7)) == [
        "context_pressure ratio (was 0.5, now 0.7)"
    ]


def _resume_cli_with_stored(
    monkeypatch: pytest.MonkeyPatch, stored_config: dict[str, Any], *flags: str
) -> list[dict[str, Any]]:
    import sys

    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.cli import dispatch, helpers, plugin_runners, probe
    from tool_eval_bench.runner import context_pressure
    from tool_eval_bench.storage import db
    from tool_eval_bench.utils import metadata

    async def no_context(**kwargs: Any) -> None:
        return None

    async def calibrate(messages: Any, target: int, *args: Any, **kwargs: Any) -> Any:
        return messages, target

    stored = {"status": "interrupted", "config": stored_config, "scores": {}}

    class Repo:
        def get(self, run_id: str) -> dict[str, Any]:
            return stored

        def get_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
            return []

        def close(self) -> None:
            pass

    calls: list[dict[str, Any]] = []

    class Service:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {"run_id": "r", "scores": {"scenario_results": []}}

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(probe, "preflight_model_check", lambda *a, **k: None)
    monkeypatch.setattr(metadata, "collect_run_context", no_context)
    monkeypatch.setattr(plugin_runners, "run_selected_plugins", lambda *a, **k: False)
    monkeypatch.setattr(context_pressure, "calibrate_pressure_messages", calibrate)
    monkeypatch.setattr(db, "RunRepository", Repo)
    monkeypatch.setattr(service_module, "BenchmarkService", lambda **kwargs: Service())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool-eval-bench",
            "resume",
            "r",
            "--model",
            "m",
            "--backend",
            "vllm",
            "--base-url",
            "http://localhost:8000",
            "--scenarios",
            "TC-01",
            "--no-warmup",
            "--no-live",
            *flags,
        ],
    )
    dispatch.main()
    return calls


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (
            ("--context-pressure", "0.6", "--context-size", str(_PRESSURE_CONTEXT)),
            "ratio (was 0.5, now 0.6)",
        ),
        ((), "context_pressure (was 0.5, now off)"),
    ],
    ids=["ratio-differs", "removed"],
)
def test_cli_resume_refuses_a_pressure_change(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    named: str,
) -> None:
    cfg = {
        "model": "m",
        "backend": "vllm",
        "timeout_seconds": 600.0,
        "context_pressure": _pressure_half(),
    }
    with pytest.raises(SystemExit) as exited:
        _resume_cli_with_stored(monkeypatch, cfg, "--timeout", "600", *flags)

    assert exited.value.code == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "configuration mismatch" in out
    assert named in out


def test_cli_resume_continues_under_the_same_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = {
        "model": "m",
        "backend": "vllm",
        "timeout_seconds": 600.0,
        "context_pressure": _pressure_half(),
    }
    calls = _resume_cli_with_stored(
        monkeypatch,
        cfg,
        "--timeout",
        "600",
        "--context-pressure",
        "0.5",
        "--context-size",
        str(_PRESSURE_CONTEXT),
    )
    assert calls[0]["resume_run_id"] == "r"
    assert calls[0]["context_pressure_config"]["ratio"] == 0.5


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (
            _fixed_fill(10_000),
            _fixed_fill(12_000),
            "context_pressure fill (was 10,000 tokens, now 12,000 tokens)",
        ),
        (
            _pressure_half(),
            _fixed_fill(10_000),
            "context_pressure fill (was 0.5, now 10,000 tokens)",
        ),
        ({}, _fixed_fill(10_000), "context_pressure (was off, now 10,000 tokens)"),
    ],
    ids=["count-differs", "ratio-to-count", "added"],
)
def test_resume_refuses_a_fixed_fill_change(
    previous: dict[str, Any], current: dict[str, Any], expected: str
) -> None:
    assert _pressure_mismatches({"context_pressure": previous} if previous else {}, current) == [
        expected
    ]


def test_resume_accepts_a_fixed_fill_on_a_different_window() -> None:
    restarted = _fixed_fill(10_000, context_size=_PRESSURE_CONTEXT * 2, ratio=0.25)
    assert _pressure_mismatches({"context_pressure": _fixed_fill(10_000)}, restarted) == []


# ---------------------------------------------------------------------------
# Absorbed from test_resume_scenario_packs.py
# ---------------------------------------------------------------------------

_PACK_FREE = {"model": "m", "backend": "vllm"}


def test_resume_refuses_adding_a_pack_to_a_pack_free_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    from test_scenario_packs import _write_pack

    pack = _write_pack(tmp_path / "pack", "HO-1")
    with pytest.raises(SystemExit) as exited:
        _resume_cli_with_stored(monkeypatch, _PACK_FREE, "--scenario-pack", str(pack))

    assert exited.value.code == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "configuration mismatch" in out
    assert "scenario_packs" in out


def test_resume_continues_a_pack_free_run_without_a_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _resume_cli_with_stored(monkeypatch, _PACK_FREE)
    assert calls[0]["resume_run_id"] == "r"
    assert calls[0]["scenario_packs"] is None


def test_resume_continues_a_pack_run_with_the_same_pack(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from test_scenario_packs import _write_pack

    from tool_eval_bench.evals.packs import load_scenario_pack

    pack = _write_pack(tmp_path / "pack", "HO-1")
    attested = {**_PACK_FREE, "scenario_packs": [load_scenario_pack(pack).to_dict()]}
    calls = _resume_cli_with_stored(monkeypatch, attested, "--scenario-pack", str(pack))
    assert calls[0]["scenario_packs"] == attested["scenario_packs"]
