"""Golden artifacts for every non-scored run mode: the stored row and the report.

Each case drives a mode through its dispatch-level entry point with only the
network faked, then pins two things byte for byte: the run_data handed to
``run_queries.persist_run`` (config with its fingerprint, metadata, scores, key
order) and the Markdown report.  The random run ID and the wall-clock date are
the only values normalised.

The expected values live in ``tests/golden/mode_runs/<case>.json``.  To
regenerate after a deliberate, changelogged change, run::

    TOOL_EVAL_REGEN_GOLDENS=1 pytest tests/test_mode_run_golden.py

Without the variable a missing or different golden fails the test.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

from tests._mode_harness import (
    _DATASET_IDENTITY,
    BASE_URL,
    LABEL,
    SWEEP_FLAGS,
    persisted,  # noqa: F401
)
from tests._mode_harness import (
    mode_args as _args,
)
from tests._mode_harness import (
    mode_context as _context,
)
from tests._mode_harness import (
    mode_target as _target,
)
from tests._mode_harness import (
    offline_datasets as _offline_datasets,  # noqa: F401
)
from tests._mode_harness import (
    patch_gsm8k as _gsm8k,
)
from tests._mode_harness import (
    patch_plugin as _patch_plugin,
)
from tests._mode_harness import (
    patch_sweep as _patch_sweep,
)
from tests._mode_harness import (
    plugin_result as _result,
)
from tests._mode_harness import (
    spec_samples as _spec_samples,
)
from tests._mode_harness import (
    throughput_samples as _throughput_samples,
)

GOLDEN_DIR = Path(__file__).parent / "golden" / "mode_runs"
REGEN = os.environ.get("TOOL_EVAL_REGEN_GOLDENS") == "1"


@pytest.fixture(autouse=True)
def _pin_tool_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fingerprint includes the package version, which moves with every commit."""
    import tool_eval_bench

    monkeypatch.setattr(tool_eval_bench, "__version__", "0.0.0+golden")


def _normalise(row: dict[str, Any], out: Path) -> dict[str, Any]:
    run_id = row["run_id"]
    report_path = Path(row["report_path"])
    report = report_path.read_text(encoding="utf-8")
    report = report.replace(run_id, "<RUN_ID>")
    report = re.sub(r"^- \*\*Date\*\*: `[^`]+`$", "- **Date**: `<DATE>`", report, flags=re.M)
    relative = report_path.relative_to(out).as_posix().replace(run_id, "<RUN_ID>")
    relative = re.sub(r"^\d{4}/\d{2}/", "<YYYY>/<MM>/", relative)
    stored = json.loads(json.dumps(row).replace(run_id, "<RUN_ID>"))
    stored["report_path"] = relative
    return {"run_data": stored, "report": report}


def _check(name: str, actual: dict[str, Any]) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    text = json.dumps(actual, indent=2, ensure_ascii=False) + "\n"
    if REGEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    assert path.exists(), f"missing golden {path}; regenerate with TOOL_EVAL_REGEN_GOLDENS=1"
    expected = json.loads(path.read_text(encoding="utf-8"))
    assert actual["run_data"] == expected["run_data"]
    # Key order is part of the stored JSON, so compare it as well as values.
    assert json.dumps(actual["run_data"]) == json.dumps(expected["run_data"])
    assert actual["report"] == expected["report"]


def _one_row(rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    assert len(rows) == 1
    return _normalise(rows[0], out)


def _contexts() -> list[Any]:
    return [pytest.param(True, id="context"), pytest.param(False, id="no-context")]


# -- context-pressure sweep ---------------------------------------------------------


@pytest.mark.parametrize("with_context", _contexts())
@pytest.mark.parametrize(
    ("name", "flags", "fail_level"),
    [
        ("sweep_default", (), None),
        ("sweep_prompt_label", ("--system-prompt", "Be terse.", "--label", LABEL), None),
        ("sweep_level_error", (), 1),
    ],
)
def test_pressure_sweep(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],  # noqa: F811
    name: str,
    flags: tuple[str, ...],
    fail_level: int | None,
    with_context: bool,
) -> None:
    from tool_eval_bench.cli.dispatch import _run_pressure_sweep_mode

    _patch_sweep(monkeypatch, fail_level=fail_level)
    args = _args(tmp_path, *SWEEP_FLAGS, *flags)

    assert _run_pressure_sweep_mode(_target(args, _context() if with_context else None))

    suffix = "" if with_context else "_no_context"
    _check(name + suffix, _one_row(persisted, tmp_path))


# -- spec-bench ---------------------------------------------------------------------


@pytest.mark.parametrize("with_context", _contexts())
@pytest.mark.parametrize(
    ("name", "source", "runs", "flags"),
    [
        ("spec_response", "response", 1, ()),
        ("spec_prometheus_runs_label", "prometheus", 3, ("--spec-runs", "3", "--label", LABEL)),
    ],
)
def test_spec_bench(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],  # noqa: F811
    name: str,
    source: str,
    runs: int,
    flags: tuple[str, ...],
    with_context: bool,
) -> None:
    from tool_eval_bench.cli.dispatch import _run_spec_bench_mode
    from tool_eval_bench.runner import speculative

    samples = _spec_samples(source, runs)

    async def fake_run(*args: Any, on_sample: Callable[..., Any], **kwargs: Any) -> list[Any]:
        for index, sample in enumerate(samples):
            await on_sample(sample, index, len(samples))
        return samples

    monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
    args = _args(
        tmp_path, "--spec-bench", "--depth", "0,4096", "--spec-prompts", "filler,code", *flags
    )

    assert _run_spec_bench_mode(_target(args, _context() if with_context else None))

    suffix = "" if with_context else "_no_context"
    _check(name + suffix, _one_row(persisted, tmp_path))


# -- throughput (--perf-only) -------------------------------------------------------


@pytest.mark.parametrize("with_context", _contexts())
@pytest.mark.parametrize("failed", [False, True], ids=["ok", "failed-cell"])
def test_throughput(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],  # noqa: F811
    failed: bool,
    with_context: bool,
) -> None:
    from tool_eval_bench.cli import perf, perf_mode

    monkeypatch.setattr(perf, "run_llama_benchy", lambda *a, **k: _throughput_samples(failed))
    args = _args(tmp_path, "--perf-only", "--label", LABEL)
    target = _target(args, _context() if with_context else None)

    if failed:
        with pytest.raises(SystemExit) as exited:
            perf_mode._run_throughput_mode(target)
        assert exited.value.code == 1
    else:
        assert perf_mode._run_throughput_mode(target)[1] is True

    name = "throughput_failed_cell" if failed else "throughput_ok"
    suffix = "" if with_context else "_no_context"
    _check(name + suffix, _one_row(persisted, tmp_path))


# -- dataset plugins ----------------------------------------------------------------


def _mmlu(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[..., Any], tuple[str, ...]]:
    from tool_eval_bench.cli import plugin_accuracy
    from tool_eval_bench.plugins.mmlu.plugin import MMLUPlugin

    _patch_plugin(
        monkeypatch,
        MMLUPlugin,
        _result(
            "mmlu",
            {
                "total": 3,
                "correct": 2,
                "errors": 0,
                "answered": 3,
                "completion_rate": 100.0,
                "categories": {"STEM": {"correct": 2, "total": 3, "accuracy": 66.7}},
                "sampling": "stratified",
                **_DATASET_IDENTITY,
            },
        ),
    )
    return plugin_accuracy.run_mmlu_benchmark, ("--mmlu-only", "--mmlu-limit", "3")


def _ifeval(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[..., Any], tuple[str, ...]]:
    from tool_eval_bench.cli import plugin_accuracy
    from tool_eval_bench.plugins.ifeval.plugin import IFEvalPlugin

    _patch_plugin(
        monkeypatch,
        IFEvalPlugin,
        _result(
            "ifeval",
            {
                "total": 3,
                "prompts_passed": 2,
                "errors": 0,
                "answered": 3,
                "completion_rate": 100.0,
                "prompt_accuracy": 66.7,
                "instructions_passed": 5,
                "instructions_total": 6,
                "instruction_accuracy": 83.3,
                **_DATASET_IDENTITY,
            },
        ),
    )
    return plugin_accuracy.run_ifeval_benchmark, ("--ifeval-only", "--ifeval-limit", "3")


def _needle(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[..., Any], tuple[str, ...]]:
    from tool_eval_bench.cli import plugin_needle
    from tool_eval_bench.plugins.needle.plugin import NeedlePlugin

    _patch_plugin(
        monkeypatch,
        NeedlePlugin,
        _result(
            "needle",
            {
                "total": 2,
                "retrieved": 1,
                "errors": 0,
                "answered": 2,
                "completion_rate": 100.0,
                "accuracy": 50.0,
                "context_size": 8192,
                "context_lengths": [1024, 5120],
                "depths": [0.0, 1.0],
                "effective_context": 1024,
            },
            item_results=[
                {"context_tokens": 1024, "depth_percent": 0.0, "found": True},
                {
                    "context_tokens": 5120,
                    "depth_percent": 1.0,
                    "found": False,
                    "cell_id": "5120@100%",
                    "expected": "MAGIC-42",
                    "model_response": "I could not find it | sorry",
                },
            ],
        ),
    )
    flags = ("--needle-only", "--context-size", "8192", "--needle-lengths", "2")
    return plugin_needle.run_needle_benchmark, (*flags, "--needle-depths", "2")


def _decision(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[..., Any], tuple[str, ...]]:
    from test_decision_typed import FakeTypedBackend

    import tool_eval_bench.adapters.factory as factory
    from tool_eval_bench.cli import plugin_decision
    from tool_eval_bench.plugins.decision import plugin as decision_plugin
    from tool_eval_bench.plugins.decision import typed_decisions

    cases = typed_decisions.load_cases()[:3]
    monkeypatch.setattr(typed_decisions, "load_cases", lambda *a, **k: cases)
    monkeypatch.setattr(factory, "build_decision_adapter", lambda **_kw: FakeTypedBackend(cases))
    # The duration is wall-clock; pin it so the report and row are reproducible.
    ticks = iter([100.0, 112.0])
    monkeypatch.setattr(decision_plugin, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    return plugin_decision.run_decision_benchmark, ("--decision-bench-only",)


PLUGINS = {
    "gsm8k": _gsm8k,
    "mmlu": _mmlu,
    "ifeval": _ifeval,
    "needle": _needle,
    "decision": _decision,
}


@pytest.mark.usefixtures("_offline_datasets")
@pytest.mark.parametrize("with_context", _contexts())
@pytest.mark.parametrize("plugin", list(PLUGINS))
def test_plugin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],  # noqa: F811
    plugin: str,
    with_context: bool,
) -> None:
    runner, flags = PLUGINS[plugin](monkeypatch)
    args = _args(tmp_path, *flags, "--seed", "7", "--label", LABEL)

    runner(
        Console(record=True, width=200),
        "m",
        "Golden Model",
        BASE_URL,
        None,
        args,
        extra_params=None,
        output_dir=str(tmp_path),
        run_context=_context() if with_context else None,
    )

    suffix = "" if with_context else "_no_context"
    _check(f"plugin_{plugin}{suffix}", _one_row(persisted, tmp_path))


def test_every_golden_file_has_a_case() -> None:
    """A renamed case must not leave a stale golden behind."""
    expected = (
        {
            f"{base}{suffix}"
            for base in ("sweep_default", "sweep_prompt_label", "sweep_level_error")
            for suffix in ("", "_no_context")
        }
        | {
            f"{base}{suffix}"
            for base in ("spec_response", "spec_prometheus_runs_label")
            for suffix in ("", "_no_context")
        }
        | {
            f"{base}{suffix}"
            for base in ("throughput_ok", "throughput_failed_cell")
            for suffix in ("", "_no_context")
        }
        | {f"plugin_{name}{suffix}" for name in PLUGINS for suffix in ("", "_no_context")}
    )
    assert {path.stem for path in GOLDEN_DIR.glob("*.json")} == expected
