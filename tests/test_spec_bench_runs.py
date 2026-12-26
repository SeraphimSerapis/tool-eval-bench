"""spec-bench repetition, steps/s, temperature, and user prompt files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.test_spec_per_request_metrics import DETAILED, _cli_output
from tool_eval_bench.cli.spec_bench import load_spec_prompt_file
from tool_eval_bench.runner import speculative
from tool_eval_bench.runner.speculative import (
    SpecDecodeInfo,
    SpecDecodeSample,
    parse_per_request_spec_metrics,
    pool_spec_samples,
)
from tool_eval_bench.runner.throughput import ThroughputSample
from tool_eval_bench.storage.reports.mode import write_mode_report
from tool_eval_bench.storage.reports.spec_decode import spec_decode_report

# ---------------------------------------------------------------------------
# pool_spec_samples
# ---------------------------------------------------------------------------


def _run(
    tg: int,
    total_ms: float,
    drafted: int,
    accepted: int,
    steps: int,
    *,
    ttft: float = 100.0,
    error: str | None = None,
) -> SpecDecodeSample:
    sample = SpecDecodeSample(
        pp_tokens=50,
        tg_tokens=tg,
        total_ms=total_ms,
        ttft_ms=ttft,
        tg_tps=40.0,
        draft_tokens_delta=drafted,
        accepted_tokens_delta=accepted,
        num_drafts_delta=steps,
        acceptance_source="response",
        num_spec_tokens=4,
        prompt_type="code",
        spec_method="mtp",
        baseline_tg_tps=30.0,
        error=error,
    )
    if drafted:
        sample.acceptance_rate = accepted / drafted
        sample.acceptance_length = 1.0 + accepted / steps
    return sample


def test_pooling_weights_by_tokens_not_by_run() -> None:
    long = _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25)  # α 0.8
    short = _run(tg=20, total_ms=300, drafted=20, accepted=4, steps=5)  # α 0.2
    pooled = pool_spec_samples([long, short])
    assert pooled.runs == 2
    assert pooled.acceptance_rate == pytest.approx(84 / 120)  # not (0.8 + 0.2) / 2
    assert pooled.acceptance_length == pytest.approx(1.0 + 84 / 30)
    assert pooled.acceptance_rate_range == (pytest.approx(0.2), pytest.approx(0.8))
    # Extensive fields are per-run means, so ratios read as pooled values.
    assert pooled.tg_tokens == 60
    assert pooled.total_ms == 700.0
    # Each run's first token arrived at TTFT: (99 + 19) tokens over (1.0 + 0.2) s.
    assert pooled.effective_tg_tps == pytest.approx(118 / 1.2)
    assert pooled.verify_steps_per_s == pytest.approx(30 / 1.2)
    assert pooled.draft_window == pytest.approx(120 / 30)
    assert (pooled.prompt_type, pooled.spec_method, pooled.baseline_tg_tps) == (
        "code",
        "mtp",
        30.0,
    )
    assert pooled.acceptance_source == "response"


def _stepless(drafted: int, accepted: int) -> SpecDecodeSample:
    """A timings run whose step count was refused because of cross-traffic."""
    sample = _run(tg=100, total_ms=1100, drafted=drafted, accepted=accepted, steps=1)
    sample.num_drafts_delta = None
    sample.acceptance_length = None
    return sample


def test_pooled_tau_and_window_use_only_runs_with_steps() -> None:
    stepped = _run(tg=100, total_ms=1100, drafted=100, accepted=60, steps=30)
    pooled = pool_spec_samples([stepped, _stepless(drafted=200, accepted=150)])
    assert pooled.acceptance_rate == pytest.approx(210 / 300)  # α still pools every run
    assert pooled.acceptance_length == pytest.approx(1.0 + 60 / 30)  # not 1 + 210 / 30
    assert pooled.draft_window == pytest.approx(100 / 30)  # not 150 / 30


def test_pooled_tau_is_unknown_when_no_run_has_steps() -> None:
    pooled = pool_spec_samples([_stepless(100, 60), _stepless(200, 150)])
    assert pooled.acceptance_rate == pytest.approx(210 / 300)
    assert pooled.acceptance_length is None
    assert pooled.draft_window is None
    assert pooled.verify_steps_per_s is None


def test_pooled_window_is_unknown_when_the_stepped_runs_drafted_nothing() -> None:
    idle = _run(tg=100, total_ms=1100, drafted=0, accepted=0, steps=4)
    pooled = pool_spec_samples([idle, _stepless(200, 150)])
    assert pooled.acceptance_length == 1.0
    assert pooled.draft_window is None


def test_pooling_drops_failed_runs_and_keeps_a_lone_failure() -> None:
    ok = _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25)
    failed = _run(tg=0, total_ms=0, drafted=0, accepted=0, steps=0, error="boom")
    survivor = pool_spec_samples([failed, ok])
    assert (survivor.runs, survivor.failed_runs) == (1, 1)
    assert survivor.effective_tg_tps == ok.effective_tg_tps
    assert ok.failed_runs == 0, "pooling must not mutate the measured run"
    lone_failed = pool_spec_samples([failed])
    assert lone_failed is not failed
    assert lone_failed.error == "boom"
    assert (lone_failed.runs, lone_failed.failed_runs) == (1, 1)
    assert pool_spec_samples([ok]) is ok


def test_pooling_counts_failed_runs_inside_a_surviving_cell() -> None:
    a = _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25)
    b = _run(tg=100, total_ms=1100, drafted=100, accepted=60, steps=25)
    failed = _run(tg=0, total_ms=0, drafted=0, accepted=0, steps=0, error="boom")

    pooled = pool_spec_samples([a, failed, b])

    assert (pooled.runs, pooled.failed_runs) == (2, 1)
    assert pooled.to_result()["failed_runs"] == 1
    assert pool_spec_samples([a, b]).failed_runs == 0


def test_report_names_cells_that_averaged_fewer_runs(tmp_path: Path) -> None:
    from tool_eval_bench.storage.reports.spec_decode import spec_decode_report

    clean = _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25)
    short = pool_spec_samples(
        [
            _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25),
            _run(tg=0, total_ms=0, drafted=0, accepted=0, steps=0, error="boom"),
            _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25),
        ]
    )
    short.depth = 4096

    text = "\n".join(spec_decode_report("m", [short], label=None, temperature=0.0).header)
    assert "Some runs failed in 1 cell(s)" in text
    assert "code @ d4096 (2 of 3 runs)" in text

    clean_text = "\n".join(spec_decode_report("m", [clean], label=None, temperature=0.0).header)
    assert "Some runs failed" not in clean_text


def test_pooling_concatenates_step_arrays_only_when_every_run_has_them() -> None:
    a = _run(tg=80, total_ms=1100, drafted=84, accepted=67, steps=12)
    b = _run(tg=80, total_ms=1100, drafted=84, accepted=67, steps=12)
    for s in (a, b):
        parsed = parse_per_request_spec_metrics(DETAILED)
        assert parsed is not None
        s.per_step_accepted = parsed.per_step_accepted
        s.per_step_drafted = parsed.per_step_drafted
    pooled = pool_spec_samples([a, b])
    assert pooled.per_step_accepted == DETAILED["per_step_accepted"] * 2
    assert pooled.per_position_acceptance == pytest.approx(a.per_position_acceptance)

    b.per_step_accepted = b.per_step_drafted = None
    assert pool_spec_samples([a, b]).per_step_accepted is None


def test_pooling_without_counters_still_pools_throughput() -> None:
    a = SpecDecodeSample(tg_tokens=100, total_ms=1100, ttft_ms=100, prompt_type="filler")
    b = SpecDecodeSample(tg_tokens=100, total_ms=900, ttft_ms=100, prompt_type="filler")
    pooled = pool_spec_samples([a, b])
    assert pooled.acceptance_rate is None
    assert pooled.acceptance_rate_range is None
    assert pooled.verify_steps_per_s is None
    assert pooled.effective_tg_tps == pytest.approx(99 / 0.9)


def test_verify_steps_per_s_needs_steps_and_time() -> None:
    assert SpecDecodeSample(num_drafts_delta=30, total_ms=1300, ttft_ms=300).verify_steps_per_s == (
        pytest.approx(30.0)
    )
    assert SpecDecodeSample(num_drafts_delta=0, total_ms=1000).verify_steps_per_s is None
    assert SpecDecodeSample(num_drafts_delta=30, total_ms=0).verify_steps_per_s is None


# ---------------------------------------------------------------------------
# run_spec_bench: runs and temperature and custom prompts
# ---------------------------------------------------------------------------


class _Client:
    async def __aenter__(self) -> _Client:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


@pytest.mark.asyncio
async def test_sweep_repeats_each_cell_and_pools(monkeypatch: pytest.MonkeyPatch) -> None:
    async def calibrate(*args: object, **kwargs: object) -> speculative.TokenizerConfig:
        return speculative.TokenizerConfig()

    async def detect(*args: object, **kwargs: object) -> SpecDecodeInfo:
        return SpecDecodeInfo(has_prometheus=True)

    calls: list[tuple[str, float]] = []

    async def measure(
        *args: object, prompt_type: str = "filler", temperature: float = 0.0, **kwargs: object
    ) -> SpecDecodeSample:
        calls.append((prompt_type, temperature))
        return _run(tg=100, total_ms=1100, drafted=100, accepted=50 + 10 * len(calls), steps=25)

    monkeypatch.setattr(speculative, "calibrate", calibrate)
    monkeypatch.setattr(speculative, "detect_spec_decoding", detect)
    monkeypatch.setattr(speculative, "measure_spec_single", measure)
    seen: list[int] = []

    async def on_sample(sample: SpecDecodeSample, idx: int, total: int) -> None:
        seen.append(sample.runs)

    samples = await speculative.run_spec_bench(
        "url",
        "m",
        client_factory=lambda **kwargs: _Client(),
        prompt_types=["filler", "code"],
        runs=3,
        temperature=0.7,
        on_sample=on_sample,
    )
    assert [c[0] for c in calls] == ["filler"] * 3 + ["code"] * 3
    assert all(c[1] == 0.7 for c in calls)
    assert len(samples) == 2 and seen == [3, 3]
    assert samples[0].acceptance_rate_range == (pytest.approx(0.6), pytest.approx(0.8))


@pytest.mark.asyncio
async def test_custom_prompt_is_sent_fixed_and_temperature_reaches_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    async def stream(
        client, base_url, model, messages, tg, api_key, tok_cfg=None, temperature=0.0
    ) -> ThroughputSample:
        captured["messages"] = messages
        captured["temperature"] = temperature
        return ThroughputSample(pp_tokens=12, tg_tokens=4, total_ms=100, ttft_ms=10)

    monkeypatch.setattr(speculative, "_stream_one", stream)
    sample = await speculative.measure_spec_single(
        None,  # type: ignore[arg-type]
        "url",
        "m",
        depth=4096,
        prompt_type="custom#1",
        temperature=0.5,
        custom_prompts={"custom#1": "Translate this to German: good morning"},
    )
    assert captured["temperature"] == 0.5
    assert captured["messages"][-1]["content"] == "Translate this to German: good morning"  # type: ignore[index]
    assert sample.depth == 4096 and sample.prompt_type == "custom#1"


# ---------------------------------------------------------------------------
# load_spec_prompt_file
# ---------------------------------------------------------------------------


def test_prompt_file_plain_lines_json_lines_and_comments(tmp_path: Path) -> None:
    path = tmp_path / "prompts.txt"
    path.write_text(
        "# my workload\n"
        "Summarise the following meeting notes.\n"
        "\n"
        + json.dumps({"prompt": "line one\nline two", "label": "multiline"})
        + "\n"
        + json.dumps({"prompt": "unlabelled json"})
        + "\n",
        encoding="utf-8",
    )
    prompts = load_spec_prompt_file(str(path))
    assert prompts == {
        "custom#1": "Summarise the following meeting notes.",
        "multiline": "line one\nline two",
        "custom#3": "unlabelled json",
    }
    assert load_spec_prompt_file(None) == {}


@pytest.mark.parametrize(
    "body, message",
    [
        ("{not json\n", "invalid JSON line"),
        ('{"label": "x"}\n', "needs a string 'prompt'"),
        ('{"prompt": "a", "label": "dup"}\n{"prompt": "b", "label": "dup"}\n', "duplicate"),
        ("# only a comment\n", "no prompts found"),
    ],
)
def test_prompt_file_rejects_bad_input(tmp_path: Path, body: str, message: str) -> None:
    path = tmp_path / "bad.txt"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_spec_prompt_file(str(path))


# ---------------------------------------------------------------------------
# CLI summary and report
# ---------------------------------------------------------------------------


def _pooled() -> SpecDecodeSample:
    pooled = pool_spec_samples(
        [
            _run(tg=100, total_ms=1100, drafted=100, accepted=80, steps=25),
            _run(tg=100, total_ms=1100, drafted=100, accepted=60, steps=25),
        ]
    )
    pooled.baseline_tg_tps = None
    return pooled


def test_cli_shows_run_count_range_steps_and_speedup_ceiling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = _cli_output(monkeypatch, tmp_path, [_pooled()])
    assert "×2" in output
    assert "α=70.0%" in output and "(60–80)" in output
    assert "Steps/s" in output and "25.0" in output
    assert "Speedup ceiling: 4.0–4.0x" in output


def test_cli_omits_ceiling_when_a_baseline_was_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sample = _pooled()
    sample.baseline_tg_tps = 50.0
    output = _cli_output(monkeypatch, tmp_path, [sample])
    assert "Speedup ceiling" not in output
    assert "1.98x" in output  # 99 t/s after the first token, over 50


def test_report_lists_runs_temperature_range_and_steps(tmp_path: Path) -> None:
    text = write_mode_report(
        tmp_path,
        "run",
        spec_decode_report("m", [_pooled()], label=None, temperature=0.0),
        None,
    ).read_text(encoding="utf-8")
    assert "- **Runs per cell**: 2" in text
    assert "- **Temperature**: 0 (greedy: a ceiling for sampled workloads)" in text
    assert "| 70.0% (60–80) |" in text
    assert "| Steps/s |" in text and "| 25.0 |" in text
    assert "- **Steps/s**" in text

    sampled = write_mode_report(
        tmp_path,
        "run2",
        spec_decode_report(
            "m",
            [_run(tg=1, total_ms=1, drafted=1, accepted=1, steps=1)],
            label=None,
            temperature=0.7,
        ),
        None,
    ).read_text(encoding="utf-8")
    assert "- **Temperature**: 0.7\n" in sampled
    assert "Runs per cell" not in sampled


def _report(tmp_path: Path, sample: SpecDecodeSample) -> str:
    path = write_mode_report(
        tmp_path,
        "util",
        spec_decode_report("m", [sample], label=None, temperature=0.0),
        None,
    )
    return path.read_text(encoding="utf-8")


def test_report_utilization_is_100_percent_when_every_draft_is_accepted(tmp_path: Path) -> None:
    # k=4 and every drafted token accepted: τ = 5, because τ counts the bonus token.
    text = _report(tmp_path, _run(tg=500, total_ms=2100, drafted=400, accepted=400, steps=100))
    assert "| Window Utilization | 100% |" in text
    assert "[!WARNING]" not in text


def test_report_low_utilization_counts_accepted_drafts_only(tmp_path: Path) -> None:
    # k=4, α=20%: 0.8 drafts accepted per step, not τ = 1.8.
    text = _report(tmp_path, _run(tg=180, total_ms=2100, drafted=400, accepted=80, steps=100))
    assert "| Window Utilization | 20% |" in text
    assert "Only 0.8 of 4 drafted positions are accepted" in text
    assert "reducing `num_speculative_tokens` to ~2" in text


def test_report_never_suggests_reducing_a_window_of_two_to_two(tmp_path: Path) -> None:
    text = _report(tmp_path, _run(tg=120, total_ms=2100, drafted=200, accepted=20, steps=100))
    assert "| Window Utilization | 10% |" in text
    assert "num_speculative_tokens" not in text


def test_report_omits_missing_waste_and_clamps_utilization_bar(tmp_path: Path) -> None:
    from types import SimpleNamespace

    # Over-1.0 acceptance rate with missing waste_ratio must render cleanly and clamp the bar.
    sample = SimpleNamespace(
        spec_method="mtp",
        runs=1,
        prompt_type="code",
        depth=0,
        effective_tg_tps=100.0,
        tg_tps=80.0,
        acceptance_rate=1.5,
        acceptance_rate_range=None,
        waste_ratio=None,
        acceptance_length=2.5,
        draft_window=4.0,
        draft_tps=None,
        speedup_ratio=1.25,
        ttft_ms=20.0,
        total_ms=200.0,
        tg_tokens=64,
    )
    text = _report(tmp_path, sample)  # type: ignore[arg-type]
    assert "| Avg Waste | — |" in text
    assert "█" * 40 in text


# ---------------------------------------------------------------------------
# dispatch wiring
# ---------------------------------------------------------------------------


def _dispatch_spec_bench(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> dict:
    import sys

    from tool_eval_bench.cli import dispatch, helpers, plugin_runners, probe, spec_bench
    from tool_eval_bench.utils import metadata

    async def context(**kwargs):
        return None

    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(probe, "preflight_model_check", lambda *a, **k: None)
    monkeypatch.setattr(probe, "warmup_server", lambda *a, **k: None)
    monkeypatch.setattr(metadata, "collect_run_context", context)
    monkeypatch.setattr(plugin_runners, "run_selected_plugins", lambda *a, **k: False)
    kwargs: dict = {}
    monkeypatch.setattr(spec_bench, "run_spec_bench", lambda *a, **k: kwargs.update(k) or [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["tool-eval-bench", "--model", "m", "--base-url", "url", "--spec-bench", "--no-warmup"]
        + argv,
    )
    dispatch.main()
    return kwargs


def test_dispatch_passes_the_run_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spec-bench runs store the deployment like every other run type."""
    from tool_eval_bench.cli import session_setup

    run_context = object()
    monkeypatch.setattr(session_setup, "_build_run_context", lambda *a, **k: run_context)

    assert _dispatch_spec_bench(monkeypatch, [])["run_context"] is run_context


def test_dispatch_passes_runs_temperature_and_file_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "p.txt"
    path.write_text("one\ntwo\n", encoding="utf-8")
    kwargs = _dispatch_spec_bench(
        monkeypatch,
        ["--spec-runs", "5", "--temperature", "0.4", "--spec-prompt-file", str(path)],
    )
    assert kwargs["runs"] == 5
    assert kwargs["temperature"] == 0.4
    assert kwargs["custom_prompts"] == {"custom#1": "one", "custom#2": "two"}
    # No explicit selection: the file's prompts run after the built-in types.
    assert kwargs["prompt_types"] == ["filler", "code", "structured", "custom#1", "custom#2"]


def test_dispatch_explicit_selection_limits_file_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "p.txt"
    path.write_text("one\ntwo\n", encoding="utf-8")
    kwargs = _dispatch_spec_bench(
        monkeypatch, ["--spec-prompts", "code,custom#2", "--spec-prompt-file", str(path)]
    )
    assert kwargs["prompt_types"] == ["code", "custom#2"]
    defaults = _dispatch_spec_bench(monkeypatch, [])
    assert defaults["runs"] == 3 and defaults["custom_prompts"] == {}


@pytest.mark.usefixtures("no_dns")
def test_spec_bench_cli_renders_metrics_and_persists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rich.console import Console

    import tool_eval_bench.runner.speculative as speculative
    from tool_eval_bench.application import mode_runs, run_queries
    from tool_eval_bench.cli.spec_bench import run_spec_bench as run_spec_bench_cli
    from tool_eval_bench.runner.speculative import SpecDecodeSample

    rich_sample = SpecDecodeSample(
        pp_tokens=100,
        tg_tokens=20,
        depth=1024,
        ttft_ms=10,
        total_ms=110,
        tg_tps=180,
        acceptance_rate=0.7,
        acceptance_length=3.5,
        draft_tokens_delta=40,
        accepted_tokens_delta=28,
        num_drafts_delta=5,
        baseline_tg_tps=100,
        prompt_type="code",
    )
    low_sample = SpecDecodeSample(
        tg_tokens=10,
        total_ms=200,
        acceptance_rate=0.2,
        draft_tokens_delta=10,
        accepted_tokens_delta=2,
        num_drafts_delta=2,
        baseline_tg_tps=100,
        prompt_type="filler",
    )
    failed = SpecDecodeSample(error="failed", prompt_type="structured")

    async def fake_run(*args: object, on_sample=None, **kwargs: object):
        for idx, sample in enumerate((rich_sample, low_sample, failed)):
            await on_sample(sample, idx, 3)
        return [rich_sample, low_sample, failed]

    report_path = tmp_path / "spec.md"
    report_kwargs: list[dict] = []

    def fake_report(root: object, run_id: object, report: object, run_context: object) -> object:
        report_kwargs.append({"run_context": run_context})
        return report_path

    class _RunContext:
        def to_dict(self) -> dict:
            return {"context": self}

    monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
    monkeypatch.setattr(mode_runs, "write_mode_report", fake_report)
    monkeypatch.setattr(
        mode_runs,
        "with_config_fingerprint",
        lambda config, *_: {**config, "config_fingerprint": "fp"},
    )
    persisted: list[dict] = []
    monkeypatch.setattr(run_queries, "persist_run", persisted.append)
    console = Console(record=True, width=160)
    run_context = _RunContext()

    result = run_spec_bench_cli(
        console,
        "model",
        "Display",
        "http://test/v1",
        None,
        pp=100,
        tg=20,
        depths=[1024],
        baseline_tg_tps=100,
        output_dir=str(tmp_path),
        run_context=run_context,
    )

    output = console.export_text()
    assert result == [rich_sample, low_sample, failed]
    assert "Speculative Decoding Results" in output
    assert "Highest acceptance" in output
    assert "Consider reducing" in output
    assert "failed" in output
    assert persisted[0]["config"]["config_fingerprint"] == "fp"
    assert persisted[0]["metadata"] == {"context": run_context}
    assert report_kwargs[0]["run_context"] is run_context


# ---------------------------------------------------------------------------
# Spec-bench score storage, cohorts, aliases, hashing, and partial failures
# ---------------------------------------------------------------------------


def _run_spec_bench_dispatch(
    monkeypatch: pytest.MonkeyPatch, out: Path, samples: list[object], *extra: str
) -> tuple[bool, int | None]:
    from tests._mode_harness import mode_args, mode_context, mode_target
    from tool_eval_bench.cli.dispatch import _run_spec_bench_mode

    async def fake_run(*args: object, on_sample, **kwargs: object):
        for idx, sample in enumerate(samples):
            await on_sample(sample, idx, len(samples))
        return samples

    monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
    args = mode_args(
        out, "--spec-bench", "--depth", "0,4096", "--spec-prompts", "filler,code", *extra
    )
    try:
        return _run_spec_bench_mode(mode_target(args, mode_context())), None
    except SystemExit as exc:
        return True, int(exc.code or 0)


def _spec_fingerprint(**overrides: object) -> str:
    from tool_eval_bench.cli.spec_bench import _spec_bench_config
    from tool_eval_bench.utils.fingerprint import with_config_fingerprint

    params: dict[str, object] = {
        "spec_method": "auto",
        "runs": 3,
        "temperature": 0.0,
        "pp": 2048,
        "tg": 128,
        "depths": [0],
        "prompt_types": ["filler"],
        "baseline_tg_tps": None,
        "custom_prompts": None,
    }
    params.update(overrides)
    return str(
        with_config_fingerprint(_spec_bench_config("m", "http://h:1/v1", **params), {})[
            "config_fingerprint"
        ]
    )  # type: ignore[arg-type]


def test_stored_spec_bench_results_read_back_and_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dataclasses import replace

    from rich.console import Console

    from tests._mode_harness import spec_samples
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli.history import print_history
    from tool_eval_bench.cli.leaderboard import export_runs

    monkeypatch.chdir(tmp_path)
    ok = spec_samples("response", 1)
    failed = SpecDecodeSample(
        depth=4096,
        prompt_type="structured",
        error="Server error '503' for url 'http://user:secret@gpu-box.internal:8000/v1'",
    )
    assert _run_spec_bench_dispatch(monkeypatch, tmp_path / "runs", [ok[0], failed, ok[1]]) == (
        True,
        1,
    )
    [listed] = run_queries.recent_runs()
    stored = run_queries.get_run(listed["run_id"])
    assert stored is not None and stored["status"] == "failed"
    scores = stored["scores"]
    assert scores == listed["scores"] and (
        scores["samples"],
        scores["failed"],
        scores["failed_runs"],
    ) == (2, 1, 0)
    assert scores["results"] == [s.to_result() for s in ok]
    assert "secret" not in json.dumps(stored) and "structured" not in json.dumps(scores)

    console = Console(record=True, width=200)
    print_history(console)
    assert listed["run_id"] in console.export_text()
    capsys.readouterr()
    export_runs(Console(record=True), fmt="json")
    assert json.loads(capsys.readouterr().out) == []

    # Every cell failing fails after storing; combined mode continues; partial cell fails stay completed
    db2 = tmp_path / "allfail"
    db2.mkdir()
    monkeypatch.chdir(db2)
    f0, f4k = (
        SpecDecodeSample(depth=0, prompt_type="filler", error="[server error 500] boom"),
        SpecDecodeSample(depth=4096, prompt_type="filler", error="[server error 500] boom"),
    )
    assert _run_spec_bench_dispatch(monkeypatch, db2 / "runs", [f0, f4k]) == (True, 1)
    assert run_queries.recent_runs()[0]["scores"] == {
        "samples": 0,
        "failed": 2,
        "failed_runs": 0,
        "results": [],
    }
    [rep_allfail] = (db2 / "runs").rglob("*.md")
    text_af = rep_allfail.read_text(encoding="utf-8")
    assert (
        "2 of 2 cell(s) failed on every run" in text_af
        and "No successful samples recorded." in text_af
    )

    db3 = tmp_path / "combined"
    db3.mkdir()
    monkeypatch.chdir(db3)
    assert _run_spec_bench_dispatch(monkeypatch, db3 / "runs", [f0], "--perf") == (False, None)
    assert run_queries.recent_runs()[0]["status"] == "failed"

    db4 = tmp_path / "alias"
    db4.mkdir()
    monkeypatch.chdir(db4)
    _run_spec_bench_dispatch(monkeypatch, db4 / "runs", ok, "--spec-method", "nextn")
    s_alias = run_queries.get_run(run_queries.recent_runs()[0]["run_id"])
    assert s_alias is not None and s_alias["config"]["method"] == "mtp"

    db5 = tmp_path / "partial"
    db5.mkdir()
    monkeypatch.chdir(db5)
    assert _run_spec_bench_dispatch(
        monkeypatch, db5 / "runs", [ok[0], replace(ok[1], runs=2, failed_runs=1)]
    ) == (True, None)
    p_row = run_queries.recent_runs()[0]
    assert p_row["status"] == "completed" and p_row["scores"]["failed_runs"] == 1
    assert [r["failed_runs"] for r in p_row["scores"]["results"]] == [0, 1]
    [p_rep] = (db5 / "runs").rglob("*.md")
    assert "Some runs failed in 1 cell(s)" in p_rep.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("hint", "canonical"),
    [
        ("draft", "draft_model"),
        ("standalone", "draft_model"),
        ("nextn", "mtp"),
        ("eagle3", "eagle3"),
        ("auto", None),
    ],
)
def test_spec_method_aliases_and_detection(hint: str, canonical: str | None) -> None:
    import asyncio

    from tool_eval_bench.runner.spec_detection import (
        canonical_spec_method_hint,
        detect_spec_decoding,
    )

    assert canonical_spec_method_hint(hint) == canonical

    class NoMetrics:
        async def metrics(self, metrics_url: str | None = None):
            raise RuntimeError("no /metrics")

    assert (
        asyncio.run(
            detect_spec_decoding(NoMetrics(), "http://x/v1", backend_hint="standalone")
        ).method
        == "draft_model"
    )  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change",
    [
        {"pp": 512},
        {"tg": 1024},
        {"depths": [65536]},
        {"prompt_types": ["code"]},
        {"baseline_tg_tps": 30.0},
        {"prompt_types": ["mine"], "custom_prompts": {"mine": "Translate this"}},
    ],
)
def test_spec_bench_cohorts_and_prompt_hashing(change: dict[str, object]) -> None:
    from tool_eval_bench.cli.spec_bench import _spec_bench_config

    assert _spec_fingerprint(**change) != _spec_fingerprint()
    assert (
        _spec_fingerprint(spec_method="draft")
        == _spec_fingerprint(spec_method="standalone")
        == _spec_fingerprint(spec_method="draft_model")
    )
    assert _spec_fingerprint(depths=[0, 4096]) == _spec_fingerprint(depths=[4096, 0])
    assert _spec_fingerprint(prompt_types=["filler", "code"]) == _spec_fingerprint(
        prompt_types=["code", "filler"]
    )

    cfg1 = _spec_bench_config(
        "m",
        "http://h:1/v1",
        spec_method="auto",
        runs=1,
        temperature=0.0,
        pp=2048,
        tg=128,
        depths=[0],
        prompt_types=["mine"],
        baseline_tg_tps=None,
        custom_prompts={"mine": "Translate this", "unused": "x"},
    )
    cfg2 = _spec_bench_config(
        "m",
        "http://h:1/v1",
        spec_method="auto",
        runs=1,
        temperature=0.0,
        pp=2048,
        tg=128,
        depths=[0],
        prompt_types=["mine"],
        baseline_tg_tps=None,
        custom_prompts={"mine": "two", "unused": "x"},
    )
    assert "Translate this" not in json.dumps(cfg1)
    assert cfg1["custom_prompts_sha256"] != cfg2["custom_prompts_sha256"]


def test_spec_bench_direct_interrupted_and_to_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rich.console import Console

    from tests._mode_harness import spec_samples
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.cli import spec_bench as cli_spec

    def direct(sub: str, fake_run, **kw: object):
        d = tmp_path / sub
        d.mkdir()
        monkeypatch.chdir(d)
        monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
        c = Console(record=True, width=200)
        try:
            cli_spec.run_spec_bench(
                c,
                "m",
                "m",
                "http://h:1/v1",
                None,
                pp=16,
                tg=16,
                depths=[0, 4096],
                output_dir=str(d / "runs"),
                **kw,
            )  # type: ignore[arg-type]
        except SystemExit as exc:
            return c, int(exc.code or 0), d
        return c, None, d

    async def empty_run(*a: object, **kw: object):
        return []

    c_alias, _, _ = direct("alias", empty_run, spec_method="nextn")
    assert "method=mtp" in c_alias.export_text() and "method=nextn" not in c_alias.export_text()

    finished = spec_samples("response", 1)[0]
    for idx, raised in enumerate((KeyboardInterrupt(), RuntimeError("boom"))):

        async def mid_fail(*a: object, on_sample, _err=raised, **kw: object):
            await on_sample(finished, 0, 2)
            raise _err

        _, code, d = direct(f"mid{idx}", mid_fail)
        assert code == 1
        [listed] = run_queries.recent_runs()
        assert (
            listed["status"] == "failed"
            and listed["scores"]["samples"] == 1
            and listed["scores"]["failed"] == 5
        )
        [rep] = (d / "runs").rglob("*.md")
        assert "The run stopped before every cell ran." in rep.read_text(encoding="utf-8")

    async def early_fail(*a: object, **kw: object):
        raise RuntimeError("connection refused")

    _, code0, _ = direct("early", early_fail)
    assert code0 == 1 and run_queries.recent_runs() == []

    res = SpecDecodeSample(
        tg_tokens=100,
        ttft_ms=100.0,
        total_ms=1100.0,
        acceptance_rate=0.5,
        baseline_tg_tps=50.0,
        per_step_accepted=[2, 0],
        per_step_drafted=[2, 2],
        runs=2,
        acceptance_rate_range=(0.4, 0.6),
    ).to_result()
    assert (
        res["effective_tg_tps"],
        res["speedup_ratio"],
        res["waste_ratio"],
        res["per_position_acceptance"],
        res["acceptance_rate_range"],
    ) == (99.0, 1.98, 0.5, [0.5, 0.5], [0.4, 0.6])
    assert all(k not in res for k in ("per_step_accepted", "per_step_drafted", "error"))

    unmeasured = SpecDecodeSample(tg_tokens=10, total_ms=1000.0).to_result()
    assert unmeasured["effective_tg_tps"] == 10.0
    assert all(
        unmeasured[k] is None
        for k in (
            "acceptance_rate",
            "acceptance_rate_range",
            "goodput",
            "speedup_ratio",
            "draft_window",
            "draft_tps",
            "waste_ratio",
            "verify_steps_per_s",
            "per_position_acceptance",
        )
    )


def test_load_spec_prompt_file_rejects_deeply_nested_json_line(tmp_path: Path) -> None:
    path = tmp_path / "deep.jsonl"
    path.write_text("{" * 10000 + "}" * 10000, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON line"):
        load_spec_prompt_file(str(path))


def test_pool_spec_samples_guards_provenance_step_shapes_and_unbiased_rates() -> None:
    # Mixed provenance picks lowest-trust source and refuses to merge per_step_* arrays.
    resp = _run(tg=80, total_ms=1100, drafted=84, accepted=67, steps=12)
    resp.per_step_accepted = [1] * 12
    resp.per_step_drafted = [7] * 12
    prom = _run(tg=80, total_ms=1100, drafted=84, accepted=42, steps=12)
    prom.acceptance_source = "prometheus"
    prom.per_step_accepted = [1] * 12
    prom.per_step_drafted = [7] * 12
    mixed_src = pool_spec_samples([resp, prom])
    assert mixed_src.acceptance_source == "prometheus"
    assert mixed_src.per_step_accepted is None and mixed_src.per_step_drafted is None

    # Mixed steps_cover_first_token refuses to pool incompatible step counts.
    covers = _run(tg=80, total_ms=1100, drafted=80, accepted=40, steps=10)
    covers.steps_cover_first_token = True
    after_ttft = _run(tg=80, total_ms=1100, drafted=80, accepted=40, steps=10)
    after_ttft.steps_cover_first_token = False
    mixed_steps = pool_spec_samples([covers, after_ttft])
    assert mixed_steps.num_drafts_delta is None and mixed_steps.acceptance_length is None
    assert mixed_steps.acceptance_rate == pytest.approx(0.5)

    # Unbiased goodput/draft_tps when one run lacks counters and has a much longer duration.
    countered = _run(tg=100, total_ms=1100, ttft=100, drafted=100, accepted=80, steps=20)
    no_counters = SpecDecodeSample(
        pp_tokens=50, tg_tokens=100, total_ms=5100, ttft_ms=100, tg_tps=20.0
    )
    partial_pool = pool_spec_samples([countered, no_counters])
    assert partial_pool.goodput == pytest.approx(80.0)
    assert partial_pool.draft_tps == pytest.approx(100.0)
    assert partial_pool.verify_steps_per_s == pytest.approx(20.0)
    assert partial_pool.effective_tg_tps == pytest.approx(99 / 3.0)

    # Asymmetric missing accepted_tokens_delta is excluded from paired acceptance_rate.
    asym = SpecDecodeSample(
        pp_tokens=50, tg_tokens=100, total_ms=1100, ttft_ms=100, draft_tokens_delta=100
    )
    asym_pool = pool_spec_samples([countered, asym])
    assert asym_pool.acceptance_rate == pytest.approx(0.8)
    assert asym_pool.acceptance_length == pytest.approx(5.0)

    # Zero-step run paired with a stepless run clears num_drafts_delta instead of reporting 0.
    zero_step = _run(tg=100, total_ms=1100, drafted=0, accepted=0, steps=0)
    zero_step.acceptance_length = None
    zero_pool = pool_spec_samples([zero_step, _stepless(100, 50)])
    assert zero_pool.num_drafts_delta is None and zero_pool.acceptance_length is None
    assert pool_spec_samples([asym, no_counters]).acceptance_rate is None
    assert pool_spec_samples([asym, no_counters]).draft_tokens_delta == 100
