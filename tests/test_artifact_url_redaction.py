"""A credentialed base URL never reaches a report under runs/ or a stored row.

Reports and SQLite rows are shareable artifacts, so every URL in them is
redacted whatever ``--redact-url`` says; that flag only governs the console.
Each mode runs with the credentialed URL as both ``base_url`` and
``display_url``, which is what dispatch passes without ``--redact-url``.  The
failing-endpoint cases drive a real adapter against a 503, because httpx's
``HTTPStatusError`` message quotes the full request URL and that message is
what ends up in traces and error fields.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

from tests._mode_harness import (
    SWEEP_FLAGS,
    persisted,  # noqa: F401  (fixture)
)
from tests._mode_harness import (
    mode_args as _args,
)
from tests._mode_harness import (
    mode_context as _context,
)
from tests._mode_harness import (
    offline_datasets as _offline_datasets,  # noqa: F401  (fixture)
)
from tests._mode_harness import (
    patch_gsm8k as _gsm8k,
)
from tests._mode_harness import (
    patch_sweep as _patch_sweep,
)
from tests._mode_harness import (
    spec_samples as _spec_samples,
)
from tests._mode_harness import (
    throughput_samples as _throughput_samples,
)
from tests.conftest import open_repository
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.utils.urls import redact_url, redact_urls

SECRET_URL = "http://user:hunter2@leaky-host.internal:8000/v1?api_key=sk-leak"
SECRETS = ("hunter2", "sk-leak", "leaky-host")
REDACTED = "http://***:8000/v1"


def _assert_redacted(*texts: str) -> None:
    for text in texts:
        for secret in SECRETS:
            assert secret not in text


def _row_and_report(rows: list[dict[str, Any]]) -> tuple[str, str]:
    assert len(rows) == 1
    row = rows[0]
    return json.dumps(row), Path(row["report_path"]).read_text(encoding="utf-8")


def _real_context() -> RunContext:
    # collect_run_context always stores the redacted form.
    return dataclasses.replace(_context(), base_url=redact_url(SECRET_URL))


def _target(args: argparse.Namespace, run_context: RunContext | None) -> Any:
    from tool_eval_bench.cli.dispatch import _Target

    return _Target(
        args=args,
        parser=argparse.ArgumentParser(),
        console=Console(record=True, width=200),
        model="m",
        display_name="Leak Model",
        backend="vllm",
        base_url=SECRET_URL,
        display_url=SECRET_URL,
        api_key=None,
        wire_format="openai",
        extra_params={},
        run_context=run_context,
    )


def _failing_adapter(*_args: Any, **_kwargs: Any) -> Any:
    from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter

    adapter = OpenAICompatibleAdapter(max_retries=0)
    adapter._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(503, text="down"))
    )
    return adapter


def test_redact_urls_masks_every_url_in_text() -> None:
    text = (
        "503 for url 'http://user:hunter2@leaky-host.internal:8000/v1/chat/completions"
        "?api_key=sk-leak' and https://a.example/x."
    )

    redacted = redact_urls(text)

    assert redacted == "503 for url 'http://***:8000/v1/chat/completions' and https://***/x."


def test_redact_urls_leaves_text_without_urls_alone() -> None:
    assert redact_urls("Connection refused (user:pw@host)") == "Connection refused (user:pw@host)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("HTTP://user:pw@h.internal/v1 and HTTPS://h/x", "http://***/v1 and https://***/x"),
        ("http://a:1@h1/x,http://b:2@h2/y", "http://***/x,http://***/y"),
        ("(http://u:p@h/v1?k=x)", "(http://***/v1)"),
        ("see http://u:p@h/v1; then http://u:p@h/v2.", "see http://***/v1; then http://***/v2."),
        ("at `http://u:p@h:8000/v1`", "at `http://***:8000/v1`"),
        # A balanced bracket belongs to the URL, an unbalanced one to the prose.
        ("(http://u:p@[::1]:8000/v1)", "(http://***:8000/v1)"),
        ("http://h/wiki/A_(b)", "http://***/wiki/A_(b)"),
        ("http://u:p@h/wiki/A_(b)))", "http://***/wiki/A_(b)))"),
        ("http://u:p@h/x(a))[b]]).;)]", "http://***/x(a))[b]]).;)]"),
        ("{http://u:p@h/a{b}c}}.;!?", "{http://***/a{b}c}}.;!?"),
    ],
    ids=[
        "uppercase-scheme",
        "comma-joined",
        "parenthesised",
        "prose",
        "backticks",
        "ipv6",
        "parens",
        "trailing-extra-parens",
        "interleaved-brackets",
        "braces-and-punctuation",
    ],
)
def test_redact_urls_finds_the_url_boundary(text: str, expected: str) -> None:
    assert redact_urls(text) == expected


@pytest.mark.parametrize("suffix_char", [")", "]", "}", "."])
def test_redact_urls_strips_long_trailing_runs_in_linear_time(suffix_char: str) -> None:
    import time

    suffix = suffix_char * 50_000
    text = f"HTTP error for http://user:secret@example.com/path{suffix}"
    started = time.perf_counter()
    redacted = redact_urls(text)
    elapsed = time.perf_counter() - started

    assert redacted == f"HTTP error for http://***/path{suffix}"
    assert elapsed < 1.5


@pytest.mark.parametrize(
    "url",
    ["http://[::1/x", "http://user:hunter2@[::1/v1?api_key=sk-leak"],
    ids=["bare", "credentialed"],
)
def test_redaction_fails_closed_on_an_unparsable_authority(url: str) -> None:
    assert redact_url(url) == "http://***"
    assert redact_urls(f"boom at '{url}'") == "boom at 'http://***'"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://host.internal:99999/v1", "http://***/v1"),
        ("host.internal:99999/v1", "***/v1"),
        ("user:pw@[::1/v1", "***"),
        ("user:pw@:8080/v1", "***"),
        ("user:pw@10.0.0.5:8080/v1?api_key=sk-leak", "***:8080/v1"),
        ("///v1?api_key=sk-leak", "/v1"),
    ],
    ids=[
        "bad-port",
        "schemeless-bad-port",
        "schemeless-unclosed-ipv6",
        "no-host",
        "credentialed",
        "empty-network-path",
    ],
)
def test_redaction_fails_closed_on_out_of_range_ports_and_schemeless_authorities(
    url: str, expected: str
) -> None:
    redacted = redact_url(url)
    assert redacted == expected
    assert not any(secret in redacted for secret in ("pw", "host.internal", "10.0.0.5", "sk-"))


def test_headless_error_events_never_carry_the_credentialed_url(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tool_eval_bench.cli.helpers import emit_headless_error

    with pytest.raises(SystemExit) as exited:
        emit_headless_error("CONNECTION_FAILED", f"Could not connect to {SECRET_URL}.", exit_code=2)

    assert exited.value.code == 2
    event = json.loads(capsys.readouterr().err)
    assert event["message"] == f"Could not connect to {REDACTED}."


@pytest.mark.parametrize("ready", [True, False], ids=["ready", "failed"])
def test_probe_result_events_never_carry_the_credentialed_url(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], ready: bool
) -> None:
    from tool_eval_bench.cli import model_probe

    def run(coro: Any) -> Any:
        coro.close()
        if ready:
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        request = httpx.Request("GET", f"{SECRET_URL}/models")
        return httpx.Response(401, request=request).raise_for_status()

    monkeypatch.setattr(model_probe.asyncio, "run", run)

    with pytest.raises(SystemExit) as exited:
        model_probe._probe_server(Console(record=True), SECRET_URL, None, headless=True)

    assert exited.value.code == (0 if ready else 1)
    err = capsys.readouterr().err
    event = json.loads(err)
    assert event["base_url"] == redact_url(SECRET_URL)
    if not ready:
        assert "401" in event["error"]
    _assert_redacted(err)


@pytest.mark.asyncio
async def test_adapter_status_errors_do_not_quote_the_request_url() -> None:
    adapter = _failing_adapter()

    with pytest.raises(httpx.HTTPStatusError) as raised:
        await adapter.chat_completion(
            model="m", messages=[{"role": "user", "content": "hi"}], base_url=SECRET_URL
        )
    await adapter.aclose()

    assert raised.value.response.status_code == 503
    assert REDACTED in str(raised.value)
    _assert_redacted(str(raised.value))


@pytest.mark.asyncio
async def test_throughput_sample_errors_do_not_quote_the_request_url() -> None:
    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
    from tool_eval_bench.runner.throughput import _stream_one

    transport = httpx.MockTransport(lambda request: httpx.Response(503, text="down"))
    async with HTTPMeasurementClient(
        base_url=SECRET_URL, timeout=5.0, transport=transport
    ) as client:
        sample = await _stream_one(client, "m", [{"role": "user", "content": "hi"}], 8, None)

    assert sample.error is not None
    assert REDACTED in sample.error
    _assert_redacted(sample.error)


@pytest.mark.asyncio
async def test_non_stream_completion_status_errors_do_not_quote_the_request_url() -> None:
    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient

    transport = httpx.MockTransport(lambda request: httpx.Response(503, json={"e": "down"}))
    async with HTTPMeasurementClient(
        base_url=SECRET_URL, timeout=5.0, transport=transport
    ) as client:
        response = await client.completion({"model": "m"})

    # Everything but raise_for_status is the httpx response unchanged.
    assert response.status_code == 503
    assert response.json() == {"e": "down"}
    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()
    assert raised.value.response.status_code == 503
    assert REDACTED in str(raised.value)
    _assert_redacted(str(raised.value))


def test_report_writers_redact_the_server_url_they_are_given(tmp_path: Path) -> None:
    from tool_eval_bench.storage.reports.mode import write_mode_report
    from tool_eval_bench.storage.reports.pressure import pressure_sweep_report
    from tool_eval_bench.storage.reports.throughput import throughput_report

    path = write_mode_report(
        tmp_path,
        "r",
        pressure_sweep_report(
            model="m",
            backend="vllm",
            server=SECRET_URL,
            context_size=1024,
            level_results=[],
            breaking_point=None,
            first_degradation=None,
            label=None,
        ),
        None,
    )
    report = throughput_report(
        "m", [], label=None, backend="vllm", server=SECRET_URL, served_model="m", model_root=None
    )

    sweep = path.read_text(encoding="utf-8")
    assert f"- **Server**: {REDACTED}\n" in sweep
    assert f"- **Server**: {REDACTED}" in report.header
    _assert_redacted(sweep, "\n".join(report.header))


# -- modes -----------------------------------------------------------------------------


def _sweep(monkeypatch: pytest.MonkeyPatch, out: Path, ctx: RunContext | None) -> None:
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.cli.dispatch import _run_pressure_sweep_mode
    from tool_eval_bench.runner import orchestrator

    real_run_all = orchestrator.run_all_scenarios
    _patch_sweep(monkeypatch)
    # Real scenarios against a failing endpoint, so each trace carries the adapter error.
    monkeypatch.setattr(orchestrator, "run_all_scenarios", real_run_all)
    monkeypatch.setattr(factory, "build_adapter", _failing_adapter)
    _run_pressure_sweep_mode(_target(_args(out, *SWEEP_FLAGS), ctx))


def _sweep_level_error(monkeypatch: pytest.MonkeyPatch, out: Path, ctx: RunContext | None) -> None:
    from tool_eval_bench.cli.dispatch import _run_pressure_sweep_mode
    from tool_eval_bench.runner import orchestrator

    _patch_sweep(monkeypatch)

    async def explode(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"Server error '503' for url '{SECRET_URL}/chat/completions'")

    monkeypatch.setattr(orchestrator, "run_all_scenarios", explode)
    _run_pressure_sweep_mode(_target(_args(out, *SWEEP_FLAGS), ctx))


def _spec(monkeypatch: pytest.MonkeyPatch, out: Path, ctx: RunContext | None) -> None:
    from tool_eval_bench.cli.dispatch import _run_spec_bench_mode
    from tool_eval_bench.runner import speculative

    samples = _spec_samples("response", 1)

    async def fake_run(*args: Any, on_sample: Callable[..., Any], **kwargs: Any) -> list[Any]:
        for index, sample in enumerate(samples):
            await on_sample(sample, index, len(samples))
        return samples

    monkeypatch.setattr(speculative, "run_spec_bench", fake_run)
    args = _args(out, "--spec-bench", "--depth", "0,4096", "--spec-prompts", "filler,code")
    _run_spec_bench_mode(_target(args, ctx))


def _throughput(monkeypatch: pytest.MonkeyPatch, out: Path, ctx: RunContext | None) -> None:
    from tool_eval_bench.cli import perf, perf_mode

    monkeypatch.setattr(perf, "run_llama_benchy", lambda *a, **k: _throughput_samples(False))
    perf_mode._run_throughput_mode(_target(_args(out, "--perf-only"), ctx))


def _plugin(monkeypatch: pytest.MonkeyPatch, out: Path, ctx: RunContext | None) -> None:
    runner, flags = _gsm8k(monkeypatch)
    runner(
        Console(record=True, width=200),
        "m",
        "Leak Model",
        SECRET_URL,
        None,
        _args(out, *flags),
        extra_params=None,
        output_dir=str(out),
        run_context=ctx,
    )


def _plugin_failing_endpoint(
    monkeypatch: pytest.MonkeyPatch, out: Path, ctx: RunContext | None
) -> None:
    from tool_eval_bench.adapters import factory
    from tool_eval_bench.cli import plugin_accuracy, plugin_datasets
    from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem

    item = GSM8KItem(index=0, question="1 + 1?", raw_answer="#### 2", ground_truth=2.0)
    monkeypatch.setattr(plugin_datasets, "load_dataset_with_progress", lambda *a, **k: [item])
    monkeypatch.setattr(factory, "build_adapter", _failing_adapter)
    plugin_accuracy.run_gsm8k_benchmark(
        Console(record=True, width=200),
        "m",
        "Leak Model",
        SECRET_URL,
        None,
        _args(out, "--gsm8k-only", "--gsm8k-limit", "1", "--gsm8k-shots", "0"),
        extra_params=None,
        output_dir=str(out),
        run_context=ctx,
    )


@pytest.mark.usefixtures("_offline_datasets")
@pytest.mark.parametrize("with_context", [True, False], ids=["context", "no-context"])
@pytest.mark.parametrize(
    ("mode", "evidence"),
    [
        (_sweep, ("503", REDACTED)),
        (_sweep_level_error, ("503", REDACTED)),
        (_spec, ()),
        (_throughput, ()),
        (_plugin, ()),
        # GSM8K keeps only the error count, not the message.
        (_plugin_failing_endpoint, ('"errors": 1',)),
    ],
    ids=[
        "sweep",
        "sweep-level-error",
        "spec-bench",
        "throughput",
        "plugin",
        "plugin-failing-endpoint",
    ],
)
def test_mode_artifacts_never_carry_the_credentialed_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],  # noqa: F811
    mode: Callable[[pytest.MonkeyPatch, Path, RunContext | None], None],
    evidence: tuple[str, ...],
    with_context: bool,
) -> None:
    mode(monkeypatch, tmp_path, _real_context() if with_context else None)

    row, report = _row_and_report(persisted)

    _assert_redacted(row, report)
    # The failure was recorded, just without the URL's secrets.
    for expected in evidence:
        assert expected in row


@pytest.mark.parametrize("mode", [_sweep, _throughput], ids=["sweep", "throughput"])
@pytest.mark.usefixtures("_offline_datasets")
def test_server_header_shows_the_redacted_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    persisted: list[dict[str, Any]],  # noqa: F811
    mode: Callable[[pytest.MonkeyPatch, Path, RunContext | None], None],
) -> None:
    mode(monkeypatch, tmp_path, None)

    _, report = _row_and_report(persisted)

    assert f"- **Server**: {REDACTED}\n" in report


# -- scored run ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scored_run_artifacts_never_carry_the_credentialed_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
    from tool_eval_bench.storage.reports import MarkdownReporter

    with open_repository(db_path=str(tmp_path / "bench.sqlite")) as repo:
        service = BenchmarkService(repo=repo, reporter=MarkdownReporter(root=str(tmp_path)))
        monkeypatch.setattr(service, "_adapter_for", _failing_adapter)

        run_data = await service.run_benchmark(
            model="m",
            backend="vllm",
            base_url=SECRET_URL,
            scenarios=[s for s in ALL_SCENARIOS if s.id == "TC-01"],
            run_context=_real_context(),
        )

        stored = repo.get(run_data["run_id"])

    row = json.dumps(stored)
    report = Path(run_data["report_path"]).read_text(encoding="utf-8")
    _assert_redacted(row, report)
    assert "503" in row
    assert REDACTED in row


# -- headless --json -------------------------------------------------------------------


def test_headless_json_error_envelope_never_carries_the_credentialed_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tool_eval_bench.cli import scored_runners

    class Service:
        async def run_benchmark(self, **kwargs: Any) -> dict[str, Any]:
            # A status error raised outside the adapters, so nothing upstream redacted it.
            request = httpx.Request("POST", f"{SECRET_URL}/chat/completions")
            httpx.Response(503, request=request).raise_for_status()
            raise AssertionError("unreachable")

    json_file = tmp_path / "result.json"
    args = _args(tmp_path, "--json", "--json-file", str(json_file), "--scenarios", "TC-01")

    with pytest.raises(SystemExit) as exited:
        scored_runners._run_json(Service(), "m", "vllm", SECRET_URL, None, args)  # type: ignore[arg-type]

    assert exited.value.code == 1
    envelope = json_file.read_text(encoding="utf-8")
    assert "503" in envelope
    assert REDACTED in envelope
    _assert_redacted(envelope, capsys.readouterr().out)


def test_throughput_report_redacts_sample_error_urls() -> None:
    from types import SimpleNamespace

    from tool_eval_bench.storage.reports.throughput import throughput_report

    secret_base = "http://admin:hunter2@leaky-host.internal:8000/v1"
    bad_sample = SimpleNamespace(
        error=f"HTTP 502 at {secret_base}/chat/completions?api_key=sk-leak"
    )
    rep = throughput_report(
        "m",
        [bad_sample],
        label=None,
        backend="vllm",
        server=SECRET_URL,
        served_model="m",
        model_root=None,
    )
    text = "\n".join([*rep.header, *rep.body])
    _assert_redacted(text)
    assert f"{REDACTED}/chat/completions" in text


@pytest.mark.asyncio
async def test_service_probe_error_metadata_redacts_credentialed_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.application import service as service_module
    from tool_eval_bench.application.service import BenchmarkService
    from tool_eval_bench.domain.scenarios import ScenarioResult, ScenarioStatus
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
    from tool_eval_bench.runner.orchestrator import score_results
    from tool_eval_bench.utils import metadata as meta_mod

    async def boom(_cfg: Any) -> dict[str, Any]:
        req = httpx.Request("GET", f"{SECRET_URL}")
        httpx.Response(503, request=req).raise_for_status()
        raise AssertionError("unreachable")

    scenario = next(s for s in ALL_SCENARIOS if s.id == "TC-01")
    summary = score_results(
        [ScenarioResult(scenario.id, ScenarioStatus.PASS, 2, "ok", raw_log="trace")],
        [scenario],
    )

    async def fake_run(adapter: Any, **kwargs: Any) -> Any:
        return summary

    monkeypatch.setattr(meta_mod, "collect_run_metadata", boom)
    monkeypatch.setattr(service_module, "run_all_scenarios", fake_run)

    with open_repository(db_path=str(tmp_path / "bench.sqlite")) as repo:
        svc = BenchmarkService(repo=repo, reporter=None)
        monkeypatch.setattr(svc, "_adapter_for", lambda *_a, **_k: object())
        run_data = await svc.run_benchmark(
            model="m",
            backend="vllm",
            base_url=SECRET_URL,
            scenarios=[scenario],
            probe_engine=True,
            run_context=None,
        )

    err = run_data["metadata"]["error"]
    _assert_redacted(err)
    assert REDACTED in err


def test_redact_run_withholds_held_out_scenarios_inside_context_pressure_levels() -> None:
    from tool_eval_bench.cli.held_out import HELD_OUT, redact_run

    run = {
        "run_id": "sweep-1",
        "scores": {
            "level_results": [
                {
                    "ratio": 0.5,
                    "scenario_results": [
                        {
                            "scenario_id": "HO-01",
                            "status": "fail",
                            "points": 0,
                            "summary": "secret prompt trace",
                            "raw_log": "secret raw log",
                            "expected_behavior": "secret expectation",
                            "tool_calls_made": [{"name": "secret_tool"}],
                            "safety_violation": "HO-01 leaked secret token",
                        },
                        {
                            "scenario_id": "TC-01",
                            "status": "pass",
                            "points": 2,
                            "summary": "public scenario",
                            "raw_log": "public log",
                        },
                    ],
                }
            ]
        },
    }

    redacted = redact_run(run, frozenset({"HO-01"}))
    ho, pub = redacted["scores"]["level_results"][0]["scenario_results"]
    assert ho["summary"] == HELD_OUT
    assert ho["raw_log"] == HELD_OUT
    assert ho["expected_behavior"] == HELD_OUT
    assert ho["tool_calls_made"] == []
    assert ho["safety_violation"] == HELD_OUT
    assert ho["held_out"] is True
    assert pub["summary"] == "public scenario"
    assert pub["raw_log"] == "public log"
    # Original run dictionary must remain intact for SQLite storage.
    assert run["scores"]["level_results"][0]["scenario_results"][0]["raw_log"] == "secret raw log"


# ---------------------------------------------------------------------------
# Metadata redaction, metrics credential scoping & URL origin guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persisted_metadata_and_url_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    import tool_eval_bench.utils.metadata as metadata_module
    from tool_eval_bench.domain.models import BenchmarkConfig
    from tool_eval_bench.utils.fingerprint import with_config_fingerprint
    from tool_eval_bench.utils.urls import endpoint_identity, redact_url

    async def no_probe(*_a: object, **_k: object) -> dict:
        return {}

    monkeypatch.setattr(metadata_module, "_probe_models", no_probe)
    m1 = await metadata_module.collect_run_metadata(
        BenchmarkConfig(
            model="m", backend="vllm", base_url="http://10.1.2.3:8080/v1", api_key="sk-secret"
        )
    )
    assert "10.1.2.3" not in str(m1) and m1["config"]["base_url"] == "http://***:8080/v1"

    m2 = await metadata_module.collect_run_metadata(
        BenchmarkConfig(
            model="m", backend="vllm", base_url="https://user:hunter2@endpoint.internal/v1"
        )
    )
    assert "hunter2" not in str(m2) and "endpoint.internal" not in str(m2)

    assert redact_url("https://user:pw@host.internal:8443/v1") == "https://***:8443/v1"
    red_q = redact_url("https://user:pw@host.internal:8443/v1?token=secret#private")
    assert red_q == "https://***:8443/v1" and "secret" not in red_q

    ep1 = endpoint_identity("https://user:one@host.internal/v1?token=one")
    assert ep1 == endpoint_identity("https://user:two@host.internal:443/v1?token=two")
    assert ep1 != endpoint_identity("https://other.internal/v1") and "host.internal" not in ep1

    orig = {"base_url": "https://user:secret@one.internal:8443/v1?token=leak", "model": "m"}
    c1 = with_config_fingerprint(orig)
    c2 = with_config_fingerprint(
        {"base_url": "https://other:new@one.internal:8443/v1?token=fresh", "model": "m"}
    )
    c3 = with_config_fingerprint(
        {"base_url": "https://user:secret@two.internal:8443/v1", "model": "m"}
    )
    assert (
        c1["base_url"] == "https://***:8443/v1"
        and "secret" not in str(c1)
        and "one.internal" not in str(c1)
    )
    assert (
        orig["base_url"].endswith("token=leak")
        and c1["config_fingerprint"] == c2["config_fingerprint"] != c3["config_fingerprint"]
    )


def test_metrics_credential_scoping_and_url_origin_guards() -> None:
    from tool_eval_bench.utils.urls import is_same_origin, metrics_request_target, validate_http_url

    prom = {"Accept": "text/plain; version=0.0.4, */*;q=0.1"}
    assert metrics_request_target("http://host:8000/v1", None, "sk-secret") == (
        "http://host:8000/metrics",
        {**prom, "Authorization": "Bearer sk-secret"},
    )
    assert metrics_request_target(
        "http://host:8000/v1", "http://host:8000/proxy/metrics", "sk-secret"
    )[1] == {**prom, "Authorization": "Bearer sk-secret"}
    assert metrics_request_target(
        "http://host:8000/v1", "http://someone-else.example/metrics", "sk-secret"
    ) == ("http://someone-else.example/metrics", prom)
    assert (
        metrics_request_target("http://host:8000/v1", "http://host:9090/metrics", "sk-secret")[1]
        == prom
    )
    assert metrics_request_target("https://host/v1", "http://host/metrics", "sk-secret")[1] == prom
    assert metrics_request_target("http://host:8000/v1", "http://other/metrics", None)[1] == prom

    for bad in ("file:///etc/passwd", "gopher://host/", "/relative/metrics", "notaurl"):
        with pytest.raises(ValueError, match="--metrics-url"):
            metrics_request_target("http://host:8000/v1", bad, None)

    for a, b in (
        ("http://host/x", "http://host:80/y"),
        ("https://host/x", "https://HOST:443/y"),
        ("http://host:8000/v1", "http://host:8000/metrics"),
    ):
        assert is_same_origin(a, b)
    for a, b in (
        ("http://host/x", "https://host/x"),
        ("http://a/x", "http://b/x"),
        ("http://host:1/x", "http://host:2/x"),
        ("notaurl", "http://host/x"),
    ):
        assert not is_same_origin(a, b)

    assert validate_http_url("https://host:8443/v1") == "https://host:8443/v1"
    with pytest.raises(ValueError) as excinfo:
        validate_http_url("ftp://secret.internal/x", what="--metrics-url")
    assert "secret.internal" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("raw_url", "kwargs", "expected"),
    [
        (
            "https://user:s3cret@api.example.com:8443/v1?api_key=sk-q#frag",
            {},
            "https://api.example.com:8443/v1",
        ),
        ("HTTP://token@[::1]:8000/v1?k=v", {}, "http://[::1]:8000/v1"),
        ("https://[::1]/v1", {}, "https://[::1]/v1"),
        ("ftp://user:pw@api.example.com/v1", {}, None),
        (
            "ftp://user:pw@api.example.com/v1",
            {"allowed_schemes": None},
            "ftp://api.example.com/v1",
        ),
        ("http://token@/v1", {}, None),
        ("http://token@/v1", {"mask_hostless": True}, "http://***"),
        ("/relative/path", {"allowed_schemes": None, "mask_hostless": True}, None),
        ("http://user:pw@host:notaport/v1", {"allowed_schemes": None, "mask_hostless": True}, None),
        ("http://secret@[::1", {}, None),
    ],
)
def test_strip_url_credentials(raw_url: str, kwargs: dict[str, Any], expected: str | None) -> None:
    from tool_eval_bench.utils.urls import strip_url_credentials

    result = strip_url_credentials(raw_url, **kwargs)
    assert result == expected
    if result is not None:
        for secret in ("s3cret", "sk-q", "token", "pw", "secret"):
            assert secret not in result


def test_redact_value_traverses_tuples_handles_cycles_and_enforces_mode() -> None:
    from tool_eval_bench.domain.redaction import redact_value

    payload = {
        "base_url": "user:pw@internal.host:8000/v1?api_key=sk-query",
        "server": "10.0.0.9:8080",
        "api_key": "sk-drop-or-mask",
        "nested": (
            {"client_secret": "shh", "max_tokens": 512},
            f"failed at {SECRET_URL}",
        ),
    }

    dropped = redact_value(payload, sensitive_mode="drop")
    assert dropped == {
        "base_url": "***:8000/v1",
        "server": "***:8080",
        "nested": [{"max_tokens": 512}, f"failed at {REDACTED}"],
    }

    masked = redact_value(payload, sensitive_mode="mask")
    assert masked == {
        "base_url": "***:8000/v1",
        "server": "***:8080",
        "api_key": "***",
        "nested": [{"client_secret": "***", "max_tokens": 512}, f"failed at {REDACTED}"],
    }

    # Tuple <-> list cycle terminates without RecursionError.
    cyclic_list: list[Any] = []
    cyclic_tuple = (cyclic_list, "http://u:p@host.internal:9000/v1")
    cyclic_list.append(cyclic_tuple)
    assert redact_value(cyclic_tuple, sensitive_mode="drop") == [[], "http://***:9000/v1"]

    # Deep nesting avoids recursion limits.
    deep: dict[str, Any] = {}
    cursor = deep
    for _ in range(1500):
        nxt: dict[str, Any] = {}
        cursor["child"] = nxt
        cursor = nxt
    cursor["token"] = "sk-deep"
    assert isinstance(redact_value(deep, sensitive_mode="drop"), dict)

    with pytest.raises(ValueError, match="sensitive_mode"):
        redact_value({}, sensitive_mode="invalid")  # type: ignore[arg-type]


def test_redact_held_out_warnings_redacts_held_out_and_urls() -> None:
    from tool_eval_bench.cli.held_out import redact_warnings
    from tool_eval_bench.domain.redaction import HELD_OUT, redact_held_out_warnings

    warnings = [
        f"HO-01 (Secret Title): leaked {SECRET_URL}",
        f"HO-02: detail {SECRET_URL}",
        f"TC-01: timeout calling {SECRET_URL}",
    ]
    expected = [
        f"HO-01: {HELD_OUT}",
        f"HO-02: {HELD_OUT}",
        f"TC-01: timeout calling {REDACTED}",
    ]
    assert redact_held_out_warnings(warnings, frozenset({"HO-01", "HO-02"})) == expected
    assert redact_warnings(warnings, frozenset({"HO-01", "HO-02"})) == expected
    assert redact_held_out_warnings([f"TC-01: {SECRET_URL}"], frozenset()) == [f"TC-01: {REDACTED}"]


def test_doctor_latency_probe_report_drops_credential_keys_and_redacts_urls() -> None:
    from tool_eval_bench.cli.doctor import _summarize_latency_probe

    nested_cycle: dict[str, Any] = {"ok": True}
    nested_cycle["self"] = nested_cycle
    raw = {
        "passed": True,
        "api_key": "sk-top-level",
        "base_url": "user:pw@private-box:8000/v1",
        "headers": {"Authorization": "Bearer sk-hdr", "X-Trace": "ok"},
        "details": ({"client_secret": "shh"}, f"probe hit {SECRET_URL}"),
        "nested": nested_cycle,
    }

    summary = _summarize_latency_probe(raw)
    serialized = json.dumps(summary)
    assert "sk-top-level" not in serialized
    assert "sk-hdr" not in serialized
    assert "shh" not in serialized
    assert "private-box" not in serialized
    _assert_redacted(serialized)
    assert summary["report"] == {
        "passed": True,
        "base_url": "***:8000/v1",
        "headers": {"X-Trace": "ok"},
        "details": [{}, f"probe hit {REDACTED}"],
        "nested": {"ok": True},
    }
