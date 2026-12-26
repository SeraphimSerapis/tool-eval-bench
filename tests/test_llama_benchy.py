"""Tests for llama-benchy integration module."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from tool_eval_bench.runner.llama_benchy import (
    _build_command_parts,
    _failure_hint,
    _invalid_sample_error,
    _parse_benchmark_entry,
    _redact_command,
    _stat_mean,
    parse_json_output,
    run_llama_benchy,
)
from tool_eval_bench.storage.reports._common import append_benchy_throughput_rows

pytestmark = pytest.mark.integration


def _command(base_url: str, model: str, **kwargs: Any) -> list[str]:
    head, tail = _build_command_parts(base_url, model, **kwargs)
    return [*head, *tail]


# ---------------------------------------------------------------------------
# Fixtures — minimal llama-benchy JSON output
# ---------------------------------------------------------------------------

SAMPLE_BENCHMARK_ENTRY = {
    "concurrency": 1,
    "context_size": 0,
    "prompt_size": 2048,
    "response_size": 32,
    "is_context_prefill_phase": False,
    "pp_throughput": {"mean": 987.1, "std": 1.1, "values": [986.0, 988.2]},
    "pp_req_throughput": {"mean": 987.1, "std": 1.1, "values": [986.0, 988.2]},
    "tg_throughput": {"mean": 50.0, "std": 0.03, "values": [50.0, 49.9]},
    "tg_req_throughput": {"mean": 50.0, "std": 0.03, "values": [50.0, 49.9]},
    "peak_throughput": {"mean": 51.6, "std": 0.01, "values": [51.6, 51.6]},
    "peak_req_throughput": {"mean": 51.6, "std": 0.01, "values": [51.6, 51.6]},
    "ttfr": {"mean": 2076.0, "std": 2.3, "values": [2078.3, 2073.8]},
    "est_ppt": {"mean": 2074.8, "std": 2.3, "values": [2077.0, 2072.5]},
    "e2e_ttft": {"mean": 2076.0, "std": 2.3, "values": [2078.3, 2073.8]},
}

SAMPLE_CONCURRENT_ENTRY = {
    "concurrency": 2,
    "context_size": 4096,
    "prompt_size": 2048,
    "response_size": 32,
    "is_context_prefill_phase": False,
    "pp_throughput": {"mean": 1968.5, "std": 2.6, "values": [1965.9, 1971.1]},
    "pp_req_throughput": {"mean": 986.7, "std": 2.0, "values": [988.2, 983.6]},
    "tg_throughput": {"mean": 98.7, "std": 0.4, "values": [98.3, 99.1]},
    "tg_req_throughput": {"mean": 49.9, "std": 0.02, "values": [49.9, 49.9]},
    "peak_throughput": {"mean": 101.9, "std": 0.4, "values": [101.5, 102.3]},
    "peak_req_throughput": {"mean": 51.6, "std": 0.02, "values": [51.6, 51.5]},
    "ttfr": {"mean": 2077.0, "std": 4.2, "values": [2073.7, 2083.3]},
    "est_ppt": {"mean": 2075.7, "std": 4.2, "values": [2072.4, 2082.1]},
    "e2e_ttft": {"mean": 2077.0, "std": 4.2, "values": [2073.7, 2083.3]},
}

SAMPLE_CTX_PREFILL_ENTRY = {
    "concurrency": 1,
    "context_size": 4096,
    "prompt_size": 4096,
    "response_size": 32,
    "is_context_prefill_phase": True,
    "pp_throughput": {"mean": 1500.0, "std": 5.0, "values": [1495.0, 1505.0]},
    "pp_req_throughput": {"mean": 1500.0, "std": 5.0, "values": [1495.0, 1505.0]},
    "tg_throughput": {"mean": 48.0, "std": 0.5, "values": [47.5, 48.5]},
    "tg_req_throughput": {"mean": 48.0, "std": 0.5, "values": [47.5, 48.5]},
    "peak_throughput": {"mean": 50.0, "std": 0.1, "values": [49.9, 50.1]},
    "peak_req_throughput": {"mean": 50.0, "std": 0.1, "values": [49.9, 50.1]},
    "ttfr": {"mean": 2740.0, "std": 3.0, "values": [2737.0, 2743.0]},
    "est_ppt": {"mean": 2738.0, "std": 3.0, "values": [2735.0, 2741.0]},
    "e2e_ttft": {"mean": 2740.0, "std": 3.0, "values": [2737.0, 2743.0]},
}

SAMPLE_JSON_OUTPUT = {
    "version": "0.3.5",
    "timestamp": "2026-04-18 00:00:00Z",
    "latency_mode": "generation",
    "latency_ms": 1.27,
    "model": "test-model",
    "prefix_caching_enabled": False,
    "max_concurrency": 2,
    "benchmarks": [
        SAMPLE_BENCHMARK_ENTRY,
        SAMPLE_CONCURRENT_ENTRY,
    ],
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestStatMean:
    def test_extracts_mean(self):
        assert _stat_mean({"mean": 42.5, "std": 1.0}) == 42.5

    def test_missing_mean(self):
        assert _stat_mean({}) == 0.0

    def test_non_dict(self):
        assert _stat_mean(None) == 0.0

    def test_non_finite_and_invalid_strings(self):
        assert _stat_mean({"mean": None}) == 0.0
        assert _stat_mean({"mean": "nan"}) == 0.0
        assert _stat_mean({"mean": "inf"}) == 0.0
        assert _stat_mean({"mean": "not-a-number"}) == 0.0


class TestParseBenchmarkEntry:
    def test_single_stream(self):
        sample = _parse_benchmark_entry(SAMPLE_BENCHMARK_ENTRY)
        assert sample.concurrency == 1
        assert sample.depth == 0
        assert sample.pp_tokens == 2048
        assert sample.tg_tokens == 32
        assert sample.pp_tps == pytest.approx(987.1, rel=0.01)
        assert sample.tg_tps == pytest.approx(50.0, rel=0.01)
        assert sample.ttft_ms == pytest.approx(2076.0, rel=0.01)
        assert sample.calibration_confidence == "llama-benchy"
        assert sample.error is None

    def test_concurrent(self):
        sample = _parse_benchmark_entry(SAMPLE_CONCURRENT_ENTRY)
        assert sample.concurrency == 2
        assert sample.depth == 4096
        # Concurrent uses total throughput
        assert sample.pp_tps == pytest.approx(1968.5, rel=0.01)
        assert sample.tg_tps == pytest.approx(98.7, rel=0.01)

    def test_context_prefill(self):
        sample = _parse_benchmark_entry(SAMPLE_CTX_PREFILL_ENTRY)
        assert sample.depth == 4096
        # When is_context_prefill_phase=True, requested_pp should be depth
        assert sample.requested_pp == 4096

    def test_total_ms_calculated(self):
        sample = _parse_benchmark_entry(SAMPLE_BENCHMARK_ENTRY)
        # total_ms = est_ppt_ms + (tg_tokens / tg_req_tps * 1000)
        assert sample.total_ms > 0
        assert sample.total_ms > sample.ttft_ms  # total > ttft


class TestParseJsonOutput:
    def test_parses_all_fields(self):
        result = parse_json_output(SAMPLE_JSON_OUTPUT)
        assert result.version == "0.3.5"
        assert result.model == "test-model"
        assert result.latency_mode == "generation"
        assert result.latency_ms == pytest.approx(1.27)
        assert len(result.samples) == 2

    def test_samples_are_throughput_samples(self):
        result = parse_json_output(SAMPLE_JSON_OUTPUT)
        for s in result.samples:
            assert hasattr(s, "pp_tps")
            assert hasattr(s, "tg_tps")
            assert hasattr(s, "ttft_ms")
            assert s.calibration_confidence == "llama-benchy"

    def test_empty_benchmarks(self):
        result = parse_json_output({"benchmarks": []})
        assert result.samples == []

    def test_preserves_raw_json(self):
        result = parse_json_output(SAMPLE_JSON_OUTPUT)
        assert result.raw_json == SAMPLE_JSON_OUTPUT


class TestBuildCommand:
    def test_basic_command(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
        )
        assert "llama-benchy" in cmd
        assert "--base-url" in cmd
        assert "http://localhost:8888/v1" in cmd
        assert "--model" in cmd
        assert "test-model" in cmd
        assert "--format" in cmd
        assert "json" in cmd
        assert "--no-cache" in cmd
        # coherence check is enabled by default (skip-coherence NOT in cmd)
        assert "--skip-coherence" not in cmd
        # adapt-prompt is always disabled (tool-eval-bench does its own calibration)
        assert "--no-adapt-prompt" in cmd
        # Structured progress events on stdout (llama-benchy >=0.4.0)
        assert "--emit-progress" in cmd
        assert cmd[cmd.index("--emit-progress") + 1] == "-"

    @pytest.mark.parametrize(
        ("extra_args", "expected_flag", "expected_value"),
        [
            (None, "--api-key", "sk-wrapper-key"),
            (["--api-key", "sk-explicit-key"], "--api-key", "sk-explicit-key"),
            (["--api-key=sk-user"], "--api-key=sk-user", None),
        ],
    )
    async def test_api_key_forwarding_and_extra_args_precedence(
        self,
        monkeypatch: pytest.MonkeyPatch,
        extra_args: list[str] | None,
        expected_flag: str,
        expected_value: str | None,
    ) -> None:
        """run_llama_benchy forwards --api-key and respects explicit extra_args overrides."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        output_file_ref = _capture_output_file(monkeypatch)
        captured_cmd: list[str] = []

        async def mock_create(*args: object, **_kwargs: object) -> _MockProcess:
            captured_cmd.extend(str(a) for a in args)
            return _MockProcess(
                output_file=output_file_ref[0],
                write_json=SAMPLE_JSON_OUTPUT,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        await run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            api_key="sk-wrapper-key",
            extra_args=extra_args,
        )

        if expected_value is None:
            assert "--api-key" not in captured_cmd
            assert expected_flag in captured_cmd
        else:
            assert captured_cmd.count("--api-key") == 1
            key_index = captured_cmd.index("--api-key")
            assert captured_cmd[key_index + 1] == expected_value

    def test_redacts_api_key_from_logged_command(self):
        command = [
            "llama-benchy",
            "--api-key",
            "sk-test-secret",
            "--api-key=sk-second-secret",
        ]
        rendered = _redact_command(command)
        assert "sk-test-secret" not in rendered
        assert "sk-second-secret" not in rendered
        assert rendered.count("<redacted>") == 2

    def test_multiple_pp_tg_depths(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            pp=[1024, 2048],
            tg=[32, 64],
            depths=[0, 4096],
            concurrency_levels=[1, 2, 4],
        )
        # llama-benchy uses space-separated values: --pp 1024 2048
        pp_idx = cmd.index("--pp")
        assert cmd[pp_idx + 1] == "1024"
        assert cmd[pp_idx + 2] == "2048"

        tg_idx = cmd.index("--tg")
        assert cmd[tg_idx + 1] == "32"
        assert cmd[tg_idx + 2] == "64"

        depth_idx = cmd.index("--depth")
        assert cmd[depth_idx + 1] == "0"
        assert cmd[depth_idx + 2] == "4096"

        conc_idx = cmd.index("--concurrency")
        assert cmd[conc_idx + 1] == "1"
        assert cmd[conc_idx + 2] == "2"
        assert cmd[conc_idx + 3] == "4"

        # Each flag appears only ONCE (not repeated per value)
        assert cmd.count("--pp") == 1
        assert cmd.count("--tg") == 1
        assert cmd.count("--depth") == 1
        assert cmd.count("--concurrency") == 1

    def test_url_normalisation(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        # URL without /v1 should get /v1 appended
        cmd = _command("http://localhost:8888", "test-model")
        url_idx = cmd.index("--base-url") + 1
        assert cmd[url_idx] == "http://localhost:8888/v1"

    def test_uvx_fallback(self, monkeypatch):
        def mock_which(name):
            if name == "uvx":
                return "/usr/bin/uvx"
            return None

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            mock_which,
        )
        cmd = _command("http://localhost:8888/v1", "test-model")
        assert cmd[0] == "uvx"
        assert cmd[1] == "llama-benchy"

    def test_raises_when_not_available(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: None,
        )
        with pytest.raises(RuntimeError, match="llama-benchy is not available"):
            _command("http://localhost:8888/v1", "test-model")

    def test_extra_args(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            extra_args=["--no-warmup"],
        )
        assert "--no-warmup" in cmd

    def test_emit_progress_not_duplicated_when_in_extra_args(self, monkeypatch):
        """Respect a user-supplied --emit-progress instead of adding a second one."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            extra_args=["--emit-progress", "/tmp/progress.jsonl"],
        )
        assert cmd.count("--emit-progress") == 1
        assert cmd[cmd.index("--emit-progress") + 1] == "/tmp/progress.jsonl"

    def test_url_with_trailing_slash(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command("http://localhost:8888/v1/", "test-model")
        url_idx = cmd.index("--base-url") + 1
        # Trailing slash should be stripped, /v1 kept
        assert cmd[url_idx] == "http://localhost:8888/v1"

    def test_no_cache_disabled(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            no_cache=False,
        )
        assert "--no-cache" not in cmd

    def test_skip_coherence_flag_explicit(self, monkeypatch):
        """--skip-coherence should only appear when explicitly requested."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            skip_coherence=True,
        )
        assert "--skip-coherence" in cmd

    def test_coherence_enabled_by_default(self, monkeypatch):
        """Coherence check should run by default (--skip-coherence absent)."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
        )
        assert "--skip-coherence" not in cmd

    def test_output_file_passed(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            output_file="/tmp/results.json",
        )
        assert "--save-result" in cmd
        idx = cmd.index("--save-result") + 1
        assert cmd[idx] == "/tmp/results.json"

    def test_tokenizer_passed_when_differs(self, monkeypatch):
        """--tokenizer should be passed when it differs from --model."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "Qwen3.6-35B",
            tokenizer="Qwen/Qwen3.6-35B-A3B-FP8",
        )
        assert "--tokenizer" in cmd
        idx = cmd.index("--tokenizer") + 1
        assert cmd[idx] == "Qwen/Qwen3.6-35B-A3B-FP8"

    def test_tokenizer_omitted_when_same_as_model(self, monkeypatch):
        """--tokenizer should NOT be passed when it matches --model."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "Qwen/Qwen3.6-35B-A3B-FP8",
            tokenizer="Qwen/Qwen3.6-35B-A3B-FP8",
        )
        assert "--tokenizer" not in cmd

    def test_tokenizer_omitted_when_none(self, monkeypatch):
        """--tokenizer should NOT be passed when tokenizer is None."""
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            tokenizer=None,
        )
        assert "--tokenizer" not in cmd


class TestIsAvailable:
    def test_available_via_direct_binary(self, monkeypatch):
        from tool_eval_bench.runner.llama_benchy import is_available

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        assert is_available() is True

    def test_available_via_uvx(self, monkeypatch):
        from tool_eval_bench.runner.llama_benchy import is_available

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/uvx" if name == "uvx" else None,
        )
        assert is_available() is True

    def test_not_available(self, monkeypatch):
        from tool_eval_bench.runner.llama_benchy import is_available

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: None,
        )
        assert is_available() is False


class TestParserEdgeCases:
    """Edge cases in _parse_benchmark_entry that could cause crashes."""

    def test_zero_tg_req_throughput_no_division_error(self):
        """Zero tg_req_throughput should not cause ZeroDivisionError."""
        entry = {
            "concurrency": 1,
            "context_size": 0,
            "prompt_size": 512,
            "response_size": 16,
            "is_context_prefill_phase": False,
            "pp_throughput": {"mean": 500.0},
            "pp_req_throughput": {"mean": 500.0},
            "tg_throughput": {"mean": 0.0},
            "tg_req_throughput": {"mean": 0.0},
            "peak_throughput": {"mean": 0.0},
            "peak_req_throughput": {"mean": 0.0},
            "ttfr": {"mean": 100.0},
            "est_ppt": {"mean": 100.0},
            "e2e_ttft": {"mean": 100.0},
        }
        sample = _parse_benchmark_entry(entry)
        # Should not crash — gen_time_ms guard handles zero tg_req_tps
        assert sample.tg_tps == 0.0
        assert sample.total_ms == pytest.approx(100.0)  # est_ppt + 0

    def test_minimal_entry_missing_optional_fields(self):
        """Entries with only required fields should parse without errors."""
        entry = {
            "concurrency": 1,
            "prompt_size": 128,
            "response_size": 8,
        }
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_tokens == 128
        assert sample.tg_tokens == 8
        assert sample.concurrency == 1
        assert sample.depth == 0
        assert sample.pp_tps == 0.0
        assert sample.tg_tps == 0.0

    def test_empty_stat_objects(self):
        """Stat objects that are empty dicts should yield 0.0."""
        entry = {
            "concurrency": 1,
            "context_size": 0,
            "prompt_size": 256,
            "response_size": 32,
            "pp_throughput": {},
            "pp_req_throughput": {},
            "tg_throughput": {},
            "tg_req_throughput": {},
            "ttfr": {},
            "est_ppt": {},
            "e2e_ttft": {},
        }
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_tps == 0.0
        assert sample.tg_tps == 0.0
        assert sample.ttft_ms == 0.0

    def test_single_stream_uses_req_throughput(self):
        """For concurrency=1, per-request throughput should be used."""
        entry = {
            "concurrency": 1,
            "context_size": 0,
            "prompt_size": 2048,
            "response_size": 32,
            "pp_throughput": {"mean": 1000.0},
            "pp_req_throughput": {"mean": 999.0},
            "tg_throughput": {"mean": 55.0},
            "tg_req_throughput": {"mean": 54.0},
            "ttfr": {"mean": 100.0},
            "est_ppt": {"mean": 100.0},
            "e2e_ttft": {"mean": 100.0},
        }
        sample = _parse_benchmark_entry(entry)
        # Single stream: should prefer pp_req over pp_total
        assert sample.pp_tps == pytest.approx(999.0)
        assert sample.tg_tps == pytest.approx(54.0)

    def test_concurrent_uses_total_throughput(self):
        """For concurrency>1, total throughput should be used."""
        entry = {
            "concurrency": 4,
            "context_size": 0,
            "prompt_size": 2048,
            "response_size": 32,
            "pp_throughput": {"mean": 4000.0},
            "pp_req_throughput": {"mean": 1000.0},
            "tg_throughput": {"mean": 200.0},
            "tg_req_throughput": {"mean": 50.0},
            "ttfr": {"mean": 500.0},
            "est_ppt": {"mean": 500.0},
            "e2e_ttft": {"mean": 500.0},
        }
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_tps == pytest.approx(4000.0)
        assert sample.tg_tps == pytest.approx(200.0)

    def test_parse_json_missing_top_level_fields(self):
        """parse_json_output should handle missing optional top-level fields."""
        result = parse_json_output({})
        assert result.version == ""
        assert result.model == ""
        assert result.samples == []
        assert result.latency_ms == 0.0


class _MockStream:
    """Async iterable standing in for subprocess stdout/stderr pipes."""

    def __init__(self, lines: list[str | bytes] | None = None) -> None:
        self._lines: list[str | bytes] = list(lines or [])
        self._idx = 0

    def __aiter__(self) -> _MockStream:
        return self

    async def __anext__(self) -> bytes:
        if self._idx >= len(self._lines):
            raise StopAsyncIteration
        line = self._lines[self._idx]
        self._idx += 1
        return line if isinstance(line, bytes) else line.encode("utf-8")


class _MockProcess:
    """Minimal asyncio subprocess mock with separate stdout/stderr streams."""

    def __init__(
        self,
        *,
        stderr_lines: list[str | bytes] | None = None,
        stdout_lines: list[str | bytes] | None = None,
        returncode: int = 0,
        output_file: str | None = None,
        write_json: dict | None = None,
    ) -> None:
        self.stdout = _MockStream(stdout_lines)
        self.stderr = _MockStream(stderr_lines)
        self._returncode = returncode
        self._output_file = output_file
        self._write_json = write_json
        # Mirrors asyncio.subprocess.Process: None until the child is reaped.
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    async def wait(self) -> int:
        if self._write_json is not None and self._output_file:
            Path(self._output_file).write_text(json.dumps(self._write_json), encoding="utf-8")
        self.returncode = self._returncode
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def _capture_output_file(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Wrap ``_build_command_parts`` so tests can learn the temp ``--save-result`` path."""
    from tool_eval_bench.runner.llama_benchy import _build_command_parts

    output_file_ref: list[str] = []
    original_build = _build_command_parts

    def mock_build(*args: object, **kwargs: object) -> tuple[list[str], list[str]]:
        head, tail = original_build(*args, **kwargs)
        if "--save-result" in tail:
            output_file_ref.append(tail[tail.index("--save-result") + 1])
        return head, tail

    monkeypatch.setattr("tool_eval_bench.runner.llama_benchy._build_command_parts", mock_build)
    return output_file_ref


class TestRunLlamaBenchy:
    """Tests for the async subprocess runner using mocked subprocess."""

    async def test_forwards_api_key_without_logging_it(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The CLI key reaches llama-benchy argv but is redacted from logs."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        output_file_ref = _capture_output_file(monkeypatch)
        captured_args: tuple[object, ...] = ()
        captured_env: dict[str, str] = {}

        async def mock_create_subprocess_exec(*args: object, **kwargs: object) -> _MockProcess:
            nonlocal captured_args
            captured_args = args
            captured_env.update(kwargs.get("env", {}))
            return _MockProcess(
                output_file=output_file_ref[0],
                write_json=SAMPLE_JSON_OUTPUT,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create_subprocess_exec,
        )
        caplog.set_level(logging.INFO, logger="tool_eval_bench.runner.llama_benchy")

        await run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            api_key="sk-test-secret",
        )

        key_index = captured_args.index("--api-key")
        assert captured_args[key_index + 1] == "sk-test-secret"
        assert "sk-test-secret" not in caplog.text
        assert "--api-key" in caplog.text
        assert "<redacted>" in caplog.text
        assert "OPENAI_API_KEY" not in captured_env

    async def test_happy_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Successful run should parse JSON output and return results."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        captured_lines: list[str] = []
        output_file_ref = _capture_output_file(monkeypatch)

        async def mock_create_subprocess_exec(*args: object, **kwargs: object) -> _MockProcess:
            assert output_file_ref, "output file should be set by _build_command_parts"
            return _MockProcess(
                stderr_lines=["Running benchmark...\n", "Done\n"],
                output_file=output_file_ref[0],
                write_json=SAMPLE_JSON_OUTPUT,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create_subprocess_exec,
        )

        result = await run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            on_output=lambda line: captured_lines.append(line),
        )

        assert result.version == "0.3.5"
        assert result.model == "test-model"
        assert len(result.samples) == 2
        assert len(captured_lines) == 2
        assert "Running benchmark..." in captured_lines[0]

    async def test_nonzero_exit_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Non-zero exit code should raise RuntimeError."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(returncode=1)

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="exited with code 1"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_empty_output_file_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Empty output file should raise RuntimeError."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(returncode=0)

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="did not produce JSON output"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_empty_benchmarks_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A successful subprocess with no benchmark samples is still a failure."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        output_file_ref = _capture_output_file(monkeypatch)

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                output_file=output_file_ref[0],
                write_json={"benchmarks": []},
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="no benchmark samples"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_null_metrics_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Benchmark rows with no usable throughput must not render as zeros."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        output_file_ref = _capture_output_file(monkeypatch)
        null_metrics_entry = {
            "concurrency": 1,
            "context_size": 0,
            "prompt_size": 128,
            "response_size": 32,
            "pp_throughput": None,
            "tg_throughput": None,
            "pp_req_throughput": None,
            "tg_req_throughput": None,
        }

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                output_file=output_file_ref[0],
                write_json={"benchmarks": [null_metrics_entry]},
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="no usable throughput metrics"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_content_first_zero_prefill_does_not_pass_throughput_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        output_file_ref = _capture_output_file(monkeypatch)
        entry = {
            "concurrency": 1,
            "context_size": 0,
            "prompt_size": 2048,
            "response_size": 1,
            "pp_throughput": None,
            "pp_req_throughput": None,
            "tg_throughput": None,
            "tg_req_throughput": None,
            "ttfr": {"mean": 30.0},
            "est_ppt": {"mean": 0.0},
            "e2e_ttft": {"mean": 30.0},
        }

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(output_file=output_file_ref[0], write_json={"benchmarks": [entry]})

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="no usable throughput metrics"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_partial_null_metrics_preserve_request_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One successful cell must not hide a failed cell in the same matrix."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        output_file_ref = _capture_output_file(monkeypatch)
        failed_entry = {
            "concurrency": 2,
            "context_size": 161792,
            "prompt_size": 2048,
            "response_size": 512,
            "pp_throughput": None,
            "tg_throughput": None,
            "pp_req_throughput": None,
            "tg_req_throughput": None,
            "e2e_ttft": None,
            "est_ppt": None,
        }
        unstarted_entry = {**failed_entry, "concurrency": 3}
        progress_events = [
            {
                "type": "request_start",
                "request_id": 7,
                "prompt_size": 2048,
                "response_size": 512,
                "context_size": 161792,
                "concurrency": 2,
                "run_index": 0,
            },
            {
                "type": "request_end",
                "request_id": 7,
                "total_tokens": 0,
                "prompt_tokens": 0,
                "decode_seconds": 0.0,
                "error": "Cannot connect to host after backend exited",
            },
            {"type": "bench_complete", "status": "ok"},
        ]

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stdout_lines=[f"{json.dumps(event)}\n" for event in progress_events],
                output_file=output_file_ref[0],
                write_json={
                    "benchmarks": [SAMPLE_BENCHMARK_ENTRY, failed_entry, unstarted_entry],
                },
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        result = await run_llama_benchy("http://localhost:8888/v1", "test-model")

        assert result.samples[0].error is None
        assert result.samples[1].error == (
            "pp2048 tg512 @ d161792 c2: Cannot connect to host after backend exited"
        )
        assert result.samples[2].error == (
            "pp2048 tg512 @ d161792 c3: no usable throughput metrics"
        )

    async def test_boolean_total_tokens_in_progress_event_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """bool is an int subclass in Python and must not count as 1 generated token."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )
        output_file_ref = _capture_output_file(monkeypatch)
        progress_events = [
            {
                "type": "request_start",
                "request_id": 1,
                "prompt_size": 2048,
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {
                "type": "request_end",
                "request_id": 1,
                "total_tokens": True,
            },
            {"type": "bench_complete", "status": "ok"},
        ]

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stdout_lines=[f"{json.dumps(event)}\n" for event in progress_events],
                output_file=output_file_ref[0],
                write_json={"benchmarks": [SAMPLE_BENCHMARK_ENTRY]},
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        result = await run_llama_benchy("http://localhost:8888/v1", "test-model")
        assert result.samples[0].tg_tokens == 32

    async def test_on_output_receives_stderr_lines(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """on_output callback should receive every stderr line."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        expected_lines = [
            "Warming up...\n",
            "pp2048 tg32 @ d0: 987 pp/s, 50 tg/s\n",
            "pp2048 tg32 @ d4096 c2: 1968 pp/s, 99 tg/s\n",
            "Complete!\n",
        ]
        output_file_ref = _capture_output_file(monkeypatch)

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stderr_lines=expected_lines,
                output_file=output_file_ref[0],
                write_json=SAMPLE_JSON_OUTPUT,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        captured: list[str] = []
        await run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            on_output=lambda line: captured.append(line),
        )

        assert len(captured) == 4
        assert "Warming up" in captured[0]
        assert "Complete" in captured[3]

    async def test_on_progress_receives_jsonl_events(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """on_progress should parse JSONL events from stdout."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        progress_lines = [
            json.dumps(
                {
                    "type": "request_start",
                    "prompt_size": 2048,
                    "response_size": 32,
                    "context_size": 0,
                    "concurrency": 1,
                    "run_index": 1,
                }
            )
            + "\n",
            "not-json\n",
            json.dumps({"type": "request_end"}) + "\n",
            json.dumps({"type": "bench_complete"}) + "\n",
        ]
        output_file_ref = _capture_output_file(monkeypatch)

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stdout_lines=progress_lines,
                stderr_lines=["status\n"],
                output_file=output_file_ref[0],
                write_json=SAMPLE_JSON_OUTPUT,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        events: list[dict] = []
        await run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            on_progress=lambda event: events.append(event),
        )

        assert [e["type"] for e in events] == [
            "request_start",
            "request_end",
            "bench_complete",
        ]
        assert events[0]["prompt_size"] == 2048

    async def test_noisy_lines_suppressed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """PyTorch/HF Hub warnings should be filtered from on_output."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        noisy_lines = [
            "llama-benchy (0.3.5)\n",
            "PyTorch was not found. Models won't be available and only tokenizers\n",
            "Warning: You are sending unauthenticated requests to the HF Hub.\n",
            "Running test: pp=2048, tg=128\n",
            "Done\n",
        ]
        output_file_ref = _capture_output_file(monkeypatch)

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stderr_lines=noisy_lines,
                output_file=output_file_ref[0],
                write_json=SAMPLE_JSON_OUTPUT,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        captured: list[str] = []
        await run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            on_output=lambda line: captured.append(line),
        )

        # 2 of 5 lines are noisy — 3 should pass through
        assert len(captured) == 3
        assert any("llama-benchy" in c for c in captured)
        assert any("Running test" in c for c in captured)
        assert not any("PyTorch" in c for c in captured)
        assert not any("unauthenticated" in c for c in captured)

    async def test_subprocess_env_suppresses_warnings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Subprocess should receive env vars that suppress HF warnings."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        captured_env: dict[str, str] = {}

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            captured_env.update(kwargs.get("env", {}))
            return _MockProcess(returncode=1)

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

        assert captured_env.get("PYTHONUNBUFFERED") == "1"
        assert captured_env.get("TRANSFORMERS_NO_ADVISORY_WARNINGS") == "1"
        assert captured_env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1"
        assert captured_env.get("HF_HUB_OFFLINE") == "1"
        assert captured_env.get("TRANSFORMERS_OFFLINE") == "1"

    async def test_oom_detected_sigkill(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SIGKILL (-9) should be detected as OOM with a clear message."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(returncode=-9)

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="out of memory"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_oom_detected_exit_137(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Exit code 137 (128 + SIGKILL) should also be detected as OOM."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(returncode=137)

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="out of memory"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_oom_detected_memory_error_in_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MemoryError in subprocess stderr should be detected as OOM."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stderr_lines=[
                    b"Traceback (most recent call last):\n",
                    b"MemoryError\n",
                ],
                returncode=1,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="out of memory"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_offline_tokenizer_failure_guidance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Empty HF cache + offline mode should raise tokenizer guidance, not a raw traceback."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stderr_lines=[
                    b"Error loading tokenizer 'test-model': (lightweight tokenizer error: ...)\n",
                    b"Falling back to 'gpt2' tokenizer as approximation.\n",
                    b"Traceback (most recent call last):\n",
                    b"OSError: We couldn't connect to 'https://huggingface.co' to load the "
                    b"files, and couldn't find them in the cached files.\n",
                ],
                returncode=1,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="could not load a tokenizer") as exc_info:
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

        message = str(exc_info.value)
        assert "--tokenizer" in message
        assert "perf-legacy" not in message

    async def test_non_oom_exit_preserves_original_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-OOM failures should still report the exit code and output."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(stderr_lines=[b"Some error occurred\n"], returncode=2)

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="exited with code 2"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")

    async def test_oom_detected_cannot_allocate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """'Cannot allocate memory' in stderr should be detected as OOM."""
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(
                stderr_lines=[b"OSError: [Errno 12] Cannot allocate memory\n"],
                returncode=1,
            )

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec",
            mock_create,
        )

        with pytest.raises(RuntimeError, match="out of memory"):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")


# ---------------------------------------------------------------------------
# Display logic tests: Weakest category
# ---------------------------------------------------------------------------


class TestWeakestCategoryDisplay:
    """Tests for the 'Weakest' category logic in the final panel."""

    def _make_summary(self, *, worst_pct: int | None = None, worst_cat: str | None = None):
        """Build a minimal ModelScoreSummary for display testing."""
        from tool_eval_bench.domain.scenarios import (
            ModelScoreSummary,
            ScenarioResult,
            ScenarioStatus,
        )

        return ModelScoreSummary(
            scenario_results=[
                ScenarioResult(
                    scenario_id="TC-01",
                    status=ScenarioStatus.PASS,
                    points=2,
                    summary="ok",
                ),
            ],
            category_scores=[],
            final_score=100,
            total_points=2,
            max_points=2,
            rating="★★★★★ Excellent",
            worst_category=worst_cat,
            worst_category_percent=worst_pct,
        )

    def test_weakest_hidden_at_100_percent(self):
        """'Weakest' line should NOT appear when worst category is 100%."""
        from io import StringIO

        from rich.console import Console

        from tool_eval_bench.cli.display import _print_final_panel

        summary = self._make_summary(worst_pct=100, worst_cat="A Tool Selection (100%)")
        buf = StringIO()
        console = Console(file=buf, force_terminal=True, width=120)
        _print_final_panel(console, "test-model", summary, elapsed=1.0)
        output = buf.getvalue()
        assert "Weakest" not in output

    def test_weakest_shown_below_100_percent(self):
        """'Weakest' line should appear when worst category is below 100%."""
        from io import StringIO

        from rich.console import Console

        from tool_eval_bench.cli.display import _print_final_panel

        summary = self._make_summary(worst_pct=75, worst_cat="B Parameter Precision (75%)")
        buf = StringIO()
        console = Console(file=buf, force_terminal=True, width=120)
        _print_final_panel(console, "test-model", summary, elapsed=1.0)
        output = buf.getvalue()
        assert "Weakest" in output
        assert "Parameter Precision" in output

    def test_weakest_hidden_when_none(self):
        """'Weakest' line should NOT appear when worst_category is None."""
        from io import StringIO

        from rich.console import Console

        from tool_eval_bench.cli.display import _print_final_panel

        summary = self._make_summary(worst_pct=None, worst_cat=None)
        buf = StringIO()
        console = Console(file=buf, force_terminal=True, width=120)
        _print_final_panel(console, "test-model", summary, elapsed=1.0)
        output = buf.getvalue()
        assert "Weakest" not in output


# ---------------------------------------------------------------------------
# Progress bar output parsing tests
# ---------------------------------------------------------------------------


class TestProgressBarParsing:
    """Test that llama-benchy output lines are correctly classified for progress tracking."""

    def test_running_test_line_detected(self):
        """'Running test:' lines should be recognised as test-start markers."""
        line = "Running test: pp=2048, tg=128, depth=0, concurrency=1"
        assert line.startswith("Running test:")
        desc = line.replace("Running test: ", "")
        assert desc == "pp=2048, tg=128, depth=0, concurrency=1"

    def test_run_progress_line_detected(self):
        """'Run X/Y' lines should match the run-progress regex."""
        import re

        for line in [
            "  Run 1/3 (batch size 1)...",
            "Run 2/5 (batch size 4)...",
            "    Run 10/10 (batch size 8)...",
        ]:
            assert re.match(r"\s*Run \d+/\d+", line), f"Should match: {line!r}"

    def test_non_run_lines_dont_match(self):
        """Non-run lines should NOT match the run regex."""
        import re

        for line in [
            "Warming up...",
            "Running test: pp=2048",
            "llama-benchy (0.3.5)",
            "Average latency (generation): 55.78 ms",
        ]:
            assert not re.match(r"\s*Run \d+/\d+", line), f"Should NOT match: {line!r}"

    def test_total_runs_calculation(self):
        """Total runs = pp × tg × depths × concurrency × runs_per_test."""
        pp = [2048]
        tg = [128]
        depths = [0, 4096, 8192]
        concurrency = [1, 2, 4]
        runs = 3

        total = len(pp) * len(tg) * len(depths) * len(concurrency) * runs
        assert total == 27  # 1 × 1 × 3 × 3 × 3

    def test_total_runs_multiple_pp_tg(self):
        """Multiple pp/tg values multiply the total."""
        pp = [1024, 2048]
        tg = [64, 128]
        depths = [0]
        concurrency = [1]
        runs = 3

        total = len(pp) * len(tg) * len(depths) * len(concurrency) * runs
        assert total == 12  # 2 × 2 × 1 × 1 × 3

    def test_warmup_line_detected(self):
        """Warmup lines should be identified but not 'warmup complete' lines."""
        warmup = "Warming up..."
        warmup_done = "Warmup (User only) complete. Delta: 9 tokens"

        assert "Warming up" in warmup and "complete" not in warmup.lower()
        assert "complete" in warmup_done.lower()

    def test_latency_line_detected(self):
        """Measuring latency line should be identified."""
        line = "Measuring latency using mode: generation..."
        assert "Measuring latency" in line


# ---------------------------------------------------------------------------
# CLI flag registration tests
# ---------------------------------------------------------------------------


class TestCLIFlags:
    """Verify that CLI flags are registered correctly after the refactoring."""

    @staticmethod
    def _get_help_text() -> str:
        """Get the CLI --help output by invoking main() with --help."""
        from io import StringIO
        from unittest.mock import patch

        from tool_eval_bench.cli.bench import main

        buf = StringIO()
        with (
            patch("sys.argv", ["tool-eval-bench", "--help-all"]),
            patch("sys.stdout", buf),
            pytest.raises(SystemExit),
        ):
            main()
        return buf.getvalue()

    def test_perf_flags_exist(self):
        """--perf and --perf-only should be accepted in CLI help."""
        help_text = self._get_help_text()
        assert "--perf " in help_text
        assert "--perf-only" in help_text

    def test_perf_legacy_flags_removed(self):
        """Removed legacy throughput flags should not appear in CLI help."""
        help_text = self._get_help_text()
        assert "--perf-legacy " not in help_text
        assert "--perf-legacy-only" not in help_text

    def test_benchy_tuning_flags_registered(self):
        """--benchy-runs, --benchy-latency-mode, --benchy-args should exist."""
        help_text = self._get_help_text()
        assert "--benchy-runs" in help_text
        assert "--benchy-latency-mode" in help_text
        assert "--benchy-args" in help_text

    def test_no_perf_benchy_flag(self):
        """--perf-benchy should NOT exist (removed in v1.2.0)."""
        help_text = self._get_help_text()
        assert "--perf-benchy" not in help_text

    def test_skip_coherence_flag_registered(self):
        """--skip-coherence should exist in CLI help."""
        help_text = self._get_help_text()
        assert "--skip-coherence" in help_text


class TestSglangReturnTokenIds:
    """SGLang 400s a streaming request that carries ``return_token_ids``.

    See sgl-project/sglang#30917: the field went from ignored-unknown to
    recognized-but-rejected-under-streaming, and llama-benchy sends it on every
    generation request.
    """

    @pytest.fixture(autouse=True)
    def _on_path(self, monkeypatch):
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

    def test_sglang_disables_return_token_ids(self):
        cmd = _command("http://localhost:8888/v1", "test-model", backend="sglang")
        assert cmd[cmd.index("--extra-body") + 1] == "return_token_ids=false"

    def test_backend_label_case_is_ignored(self):
        cmd = _command("http://localhost:8888/v1", "test-model", backend="SGLang")
        assert "--extra-body" in cmd

    def test_other_backends_keep_token_ids(self):
        for backend in ("vllm", "llamacpp", None):
            cmd = _command("http://localhost:8888/v1", "test-model", backend=backend)
            assert "--extra-body" not in cmd, backend

    def test_explicit_pass_through_wins(self):
        cmd = _command(
            "http://localhost:8888/v1",
            "test-model",
            backend="sglang",
            extra_args=["--extra-body", "return_token_ids=true"],
        )
        assert cmd.count("--extra-body") == 1
        assert cmd[cmd.index("--extra-body") + 1] == "return_token_ids=true"


class TestFailureHint:
    def test_quotes_the_server_error(self):
        hint = _failure_hint(["Warmup complete.", 'HTTP 400: {"error": "no streaming token_ids"}'])
        assert 'HTTP 400: {"error": "no streaming token_ids"}' in hint

    def test_deduplicates_repeated_errors(self):
        hint = _failure_hint(["HTTP 400: bad", "HTTP 400: bad", "HTTP 400: bad"])
        assert hint.count("HTTP 400: bad") == 1

    def test_falls_back_when_no_http_error_was_seen(self):
        hint = _failure_hint(["Measuring latency using mode: generation..."])
        assert "Check endpoint authentication" in hint


class TestInvalidSampleError:
    def test_redacts_urls_quoted_in_request_errors(self):
        from tool_eval_bench.runner.throughput import ThroughputSample

        error = _invalid_sample_error(
            ThroughputSample(pp_tokens=2048, tg_tokens=512),
            ["401 for url 'http://user:hunter2@gpu-box.internal:8000/v1?api_key=sk-leak'"],
        )

        assert error is not None
        assert "for url 'http://***:8000/v1'" in error
        for secret in ("hunter2", "sk-leak", "gpu-box"):
            assert secret not in error


class TestRoleChunkGuard:
    """Guard against llama-benchy's role-only-first-chunk est_ppt collapse.

    OpenAI-faithful servers (TensorFold, oMLX, mlx-serve) emit a choices chunk
    with delta {"role": "assistant"} before prefill has run. llama-benchy
    <0.4.2 counted it as the first response, so est_ppt measured the socket
    round-trip and pp_throughput inflated by orders of magnitude. The parser
    rewrites a single-stream row only when est_ppt is that round-trip and
    e2e_ttft is an order of magnitude longer, and the replacement rate uses
    the tokens the row labels.
    """

    @staticmethod
    def _entry(
        pp_tps,
        est_ppt,
        e2e_ttft,
        *,
        concurrency=1,
        depth=0,
        pp_size=2048,
        is_ctx_prefill=False,
        pp_req_tps=None,
        ttfr=None,
    ):
        if pp_req_tps is None:
            pp_req_tps = pp_tps
        return {
            "concurrency": concurrency,
            "context_size": depth,
            "prompt_size": pp_size,
            "response_size": 32,
            "is_context_prefill_phase": is_ctx_prefill,
            "pp_throughput": {"mean": pp_tps},
            "pp_req_throughput": {"mean": pp_req_tps},
            "tg_throughput": {"mean": 50.0},
            "tg_req_throughput": {"mean": 50.0},
            "ttfr": {"mean": est_ppt + 2.0 if ttfr is None else ttfr},
            "est_ppt": {"mean": est_ppt},
            "e2e_ttft": {"mean": e2e_ttft},
        }

    def test_tensorfold_shape_is_rewritten_and_marked(self):
        # The live TensorFold shape (depth 0): 2048 tokens claimed at
        # 847,691 t/s from a 2.4 ms est_ppt, first token after 2,717 ms.
        sample = _parse_benchmark_entry(self._entry(847_691.0, 2.4, 2_717.0))
        assert sample.pp_estimated is True
        assert sample.label_pp == 2048
        assert sample.pp_tps == pytest.approx(2048 / 2.717, rel=1e-6)
        # total_ms is TTFT plus generation, which keeps it at or above the
        # honest TTFT. Generation spans the 31 tokens after the first.
        assert sample.ttft_ms == pytest.approx(2_717.0)
        assert sample.total_ms == pytest.approx(2_717.0 + 31 / 50.0 * 1000)

    def test_short_prompt_role_chunk_is_rewritten(self):
        # 64 tokens over a 2.4 ms est_ppt is about 27k t/s, under any 50k
        # cutoff, and still the round-trip signature.
        claimed = 64 / 0.0024
        sample = _parse_benchmark_entry(self._entry(claimed, 2.4, 2_717.0, pp_size=64))
        assert sample.pp_estimated is True
        assert sample.label_pp == 64
        assert sample.pp_tps == pytest.approx(64 / 2.717, rel=1e-6)

    def test_role_chunk_band_up_to_a_few_milliseconds_is_rewritten(self):
        # The reported round-trip band is about 2–6 ms, not only the 2.4 ms
        # live sample.
        sample = _parse_benchmark_entry(self._entry(2048 / 0.006, 6.0, 2_717.0))
        assert sample.pp_estimated is True
        assert sample.pp_tps == pytest.approx(2048 / 2.717, rel=1e-6)

    def test_honest_vllm_row_untouched(self):
        sample = _parse_benchmark_entry(self._entry(987.1, 2074.8, 2076.0))
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(987.1)

    def test_honest_fast_prefill_row_untouched(self):
        # A genuinely fast engine (10k t/s) whose est_ppt matches e2e_ttft.
        sample = _parse_benchmark_entry(self._entry(10_000.0, 204.8, 206.0))
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(10_000.0)

    def test_fast_prefill_with_queue_delay_untouched(self):
        # 2048 tokens, est_ppt 40 ms (about 51,200 t/s), e2e_ttft 100 ms.
        # The prefill itself is real; the extra e2e time is queue, not a
        # role chunk. A 50k cutoff plus "est_ppt < half of e2e" would rewrite it.
        claimed = 2048 / 0.040
        sample = _parse_benchmark_entry(self._entry(claimed, 40.0, 100.0))
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(claimed)

    def test_fast_prefill_tens_of_ms_stays_measured_when_e2e_is_much_larger(self):
        # est_ppt is a real prefill (tens of milliseconds). A large e2e_ttft
        # does not make the role-chunk signature, even when the ratio exceeds
        # an order of magnitude.
        claimed = 2048 / 0.040
        sample = _parse_benchmark_entry(self._entry(claimed, 40.0, 2_000.0))
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(claimed)

    def test_few_milliseconds_without_an_order_of_magnitude_stays_measured(self):
        # est_ppt is round-trip scale, but e2e_ttft / est_ppt is under 10×.
        # That is not the inflated shape, so the claimed rate stays.
        claimed = 2048 / 0.0024
        sample = _parse_benchmark_entry(self._entry(claimed, 2.4, 20.0))
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(claimed)

    def test_concurrent_rows_not_rewritten(self):
        # concurrency > 1 pp_throughput is the batch formula: total prompt
        # tokens / (max(first_token_ts) - min(start_ts)). first_token_ts is
        # the first content chunk, so the role-only chunk does not enter it.
        # pp_req_throughput is still tokens/est_ppt and can be inflated; the
        # sample displays the batch total.
        sample = _parse_benchmark_entry(
            self._entry(1_500.0, 2.2, 2_700.0, concurrency=2, pp_req_tps=900_000.0)
        )
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(1_500.0)

    def test_ctx_prefill_phase_counts_depth_only(self):
        # is_context_prefill_phase: llama-benchy counts context_size (the
        # depth). The row is labeled pp{depth}. prompt_size is not added.
        sample = _parse_benchmark_entry(
            self._entry(700_000.0, 2.0, 2_740.0, depth=4096, pp_size=2048, is_ctx_prefill=True)
        )
        assert sample.pp_estimated is True
        assert sample.label_pp == 4096
        assert sample.pp_tps == pytest.approx(4096 / 2.740, rel=1e-6)

    def test_depth_row_rate_counts_prompt_plus_depth(self):
        # A non-context row is labeled pp{prompt_size} @ d{depth}, but the
        # request prefilled prompt + depth (llama-benchy's own numerator is
        # expected_pp + expected_ctx). The rewritten rate divides by both.
        sample = _parse_benchmark_entry(
            self._entry(800_000.0, 2.5, 2_500.0, depth=4096, pp_size=512)
        )
        assert sample.pp_estimated is True
        assert sample.label_pp == 512
        assert sample.depth == 4096
        assert sample.pp_tps == pytest.approx((512 + 4096) / 2.5, rel=1e-6)

    def test_empty_labeled_prompt_is_not_rewritten(self):
        sample = _parse_benchmark_entry(self._entry(800_000.0, 2.4, 2_717.0, pp_size=0))
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(800_000.0)

    def test_deep_depth_role_chunk_above_fixed_ceiling_is_rewritten(self):
        # Live mlx-serve escape (run 2cdf03f8): at depth 16384 the server
        # tokenizes the whole input before flushing the role chunk, so est_ppt
        # was 10.87 ms — above a fixed 10 ms ceiling — and the row published
        # 1,697,429 t/s while e2e_ttft was 12,079 ms. The bound must scale
        # with the input size, not stay a constant round-trip.
        claimed = 1_697_429.0
        sample = _parse_benchmark_entry(
            self._entry(claimed, 10.87, 12_079.0, depth=16384, pp_size=1024)
        )
        assert sample.pp_estimated is True
        # The request prefilled 1024 + 16384 tokens in 12.079 s.
        assert sample.pp_tps == pytest.approx((1024 + 16384) / 12.079, rel=1e-6)

    def test_zero_est_ppt_row_is_estimated_from_e2e_ttft(self):
        # Live mlx-serve degenerate shape (same run): ttfr at or under the
        # measured latency zeroes est_ppt, benchy drops the sample, and the
        # row published 0 t/s while e2e_ttft showed a 3.1 s prefill.
        sample = _parse_benchmark_entry(self._entry(0.0, 0.0, 3_092.0, depth=1024, pp_size=1024))
        assert sample.pp_estimated is True
        assert sample.pp_tps == pytest.approx((1024 + 1024) / 3.092, rel=1e-6)
        assert sample.total_ms > 0

    def test_zero_est_ppt_without_early_response_stays_unmeasured(self):
        entry = self._entry(0.0, 0.0, 30.0, pp_size=2048, ttfr=30.0)
        entry["tg_throughput"] = {"mean": 0.0}
        entry["tg_req_throughput"] = {"mean": 0.0}
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_estimated is False
        assert sample.pp_tps == 0.0
        assert not (sample.pp_tps > 0 or sample.tg_tps > 0)

    def test_zero_est_ppt_without_ttfr_stays_unmeasured(self):
        entry = self._entry(0.0, 0.0, 3_092.0, depth=1024, pp_size=1024)
        entry["ttfr"] = None
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_estimated is False
        assert sample.pp_tps == 0.0

    def test_short_honest_prefill_with_queue_delay_stays_measured(self):
        entry = self._entry(51_200.0, 5.0, 50.0, pp_size=256, ttfr=50.0)
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(51_200.0)

    def test_context_phase_cap_uses_depth_not_configured_prompt(self):
        entry = self._entry(70_000.0, 58.5, 585.0, depth=4096, pp_size=8192, is_ctx_prefill=True)
        sample = _parse_benchmark_entry(entry)
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(70_000.0)

        standard = self._entry(210_000.0, 58.5, 585.0, depth=4096, pp_size=8192)
        standard_sample = _parse_benchmark_entry(standard)
        assert standard_sample.pp_estimated is True
        assert standard_sample.pp_tps == pytest.approx((4096 + 8192) / 0.585, rel=1e-6)

    def test_prefix_cached_inference_uses_prompt_only(self):
        entry = self._entry(800_000.0, 2.4, 5_127.0, depth=8192, pp_size=1024)
        context = self._entry(
            800_000.0, 2.4, 5_127.0, depth=8192, pp_size=1024, is_ctx_prefill=True
        )
        result = parse_json_output({"prefix_caching_enabled": True, "benchmarks": [entry, context]})
        sample = result.samples[0]
        assert sample.pp_estimated is True
        assert sample.pp_tps == pytest.approx(1024 / 5.127, rel=1e-6)
        assert result.samples[1].pp_tps == pytest.approx(8192 / 5.127, rel=1e-6)

    def test_rewritten_depth_row_divides_by_prompt_plus_depth(self):
        # Live TensorFold row (run 626169d8): pp1024 @ d8192 rewrote to 200 t/s
        # = 1024/5.127 s, crediting a 9,216-token prefill with only its prompt.
        # The honest rate is (1024 + 8192) / 5.127 s = 1,798 t/s — what the
        # same request measures when run as --depth 0 --pp 9216.
        sample = _parse_benchmark_entry(
            self._entry(9216 / 0.0024, 2.4, 5_127.0, depth=8192, pp_size=1024)
        )
        assert sample.pp_estimated is True
        assert sample.pp_tps == pytest.approx((1024 + 8192) / 5.127, rel=1e-6)

    def test_honest_deep_prefill_with_slow_tokenizer_untouched(self):
        # A real prefill whose est_ppt includes tokenizer work at depth:
        # est_ppt 40 ms over 17,408 input tokens is honest preprocessing,
        # and e2e_ttft 100 ms is queue — ratio 2.5, nowhere near 10x.
        claimed = 2048 / 0.040
        sample = _parse_benchmark_entry(
            self._entry(claimed, 40.0, 100.0, depth=16384, pp_size=2048)
        )
        assert sample.pp_estimated is False
        assert sample.pp_tps == pytest.approx(claimed)


# ---------------------------------------------------------------------------
# Request-level outcomes from the progress stream
# ---------------------------------------------------------------------------


def _cell_entry(
    *,
    concurrency: int = 2,
    depth: int = 0,
    pp: int = 64,
    tg: int = 32,
    ctx: bool = False,
    tg_req: float = 50.0,
    e2e_ttft: float = 200.0,
) -> dict:
    return {
        "concurrency": concurrency,
        "context_size": depth,
        "prompt_size": pp,
        "response_size": tg,
        "is_context_prefill_phase": ctx,
        "pp_throughput": {"mean": 320.0},
        "pp_req_throughput": {"mean": 320.0},
        "tg_throughput": {"mean": tg_req * concurrency},
        "tg_req_throughput": {"mean": tg_req},
        "ttfr": {"mean": e2e_ttft},
        "est_ppt": {"mean": e2e_ttft - 5},
        "e2e_ttft": {"mean": e2e_ttft},
    }


def _request(
    request_id: int,
    *,
    concurrency: int = 2,
    depth: int = 0,
    pp: int = 64,
    tg: int = 32,
    total_tokens: int = 32,
    error: str = "",
) -> list[dict]:
    """The request_start/request_end pair llama-benchy 0.4 emits for one request."""
    return [
        {
            "type": "request_start",
            "request_id": request_id,
            "prompt_size": pp,
            "response_size": tg,
            "context_size": depth,
            "concurrency": concurrency,
            "run_index": 0,
        },
        {
            "type": "request_end",
            "request_id": request_id,
            "total_tokens": total_tokens,
            "prompt_tokens": pp,
            "decode_seconds": 0.1,
            "error": error,
        },
    ]


async def _run_with_events(
    monkeypatch: pytest.MonkeyPatch,
    benchmarks: list[dict],
    events: list[object],
    *,
    prefix_caching: bool = False,
):
    from tool_eval_bench.runner.llama_benchy import run_llama_benchy

    monkeypatch.setattr(
        "tool_eval_bench.runner.llama_benchy.shutil.which",
        lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
    )
    output_file_ref = _capture_output_file(monkeypatch)

    async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
        return _MockProcess(
            stdout_lines=[f"{json.dumps(event)}\n" for event in events],
            output_file=output_file_ref[0],
            write_json={"prefix_caching_enabled": prefix_caching, "benchmarks": benchmarks},
        )

    monkeypatch.setattr(
        "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec", mock_create
    )
    return await run_llama_benchy("http://localhost:8888/v1", "test-model")


class TestPartiallyFailedCells:
    """llama-benchy computes a cell from the requests that survived."""

    async def test_one_failed_request_in_a_c2_cell_fails_the_cell(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry()],
            [
                *_request(1),
                *_request(
                    2,
                    total_tokens=0,
                    error="HTTP 500: boom for url 'http://user:pw@gpu-box.internal:8000/v1'",
                ),
            ],
        )

        (sample,) = result.samples
        assert sample.tg_tps > 0, "the survivor's metrics are still parsed"
        assert sample.error == (
            "pp64 tg32 @ d0 c2: 1 request(s) failed: HTTP 500: boom for url 'http://***:8000/v1'"
        )

    async def test_a_cell_whose_requests_all_succeeded_stays_clean(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = await _run_with_events(monkeypatch, [_cell_entry()], [*_request(1), *_request(2)])

        assert result.samples[0].error is None

    async def test_a_failure_flags_only_its_own_cell(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry(concurrency=1), _cell_entry(concurrency=2)],
            [
                *_request(1, concurrency=1, error="HTTP 429: slow down"),
                *_request(2, concurrency=2),
                *_request(3, concurrency=2),
            ],
        )

        assert [sample.error is not None for sample in result.samples] == [True, False]

    async def test_prefix_caching_failure_flags_both_phase_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Progress events carry no phase, and both rows share one cell key, so
        # a failure in either phase flags both. This pins that deliberate choice.
        cell = {"concurrency": 1, "depth": 4096, "pp": 4096}
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry(**cell, ctx=True), _cell_entry(**cell)],
            [*_request(1, **cell, error="HTTP 503: busy"), *_request(2, **cell)],
            prefix_caching=True,
        )

        errors = [sample.error for sample in result.samples]
        assert errors[0] is not None and errors[0].startswith("ctx pp4096 tg32 @ d4096 c1:")
        assert errors[1] is not None and errors[1].startswith("pp4096 tg32 @ d4096 c1:")

    async def test_json_lines_that_are_not_objects_are_not_events(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry()],
            [123, ["HTTP 500"], "boom", None, *_request(1), *_request(2)],
        )

        (sample,) = result.samples
        assert sample.error is None
        assert sample.tg_tps > 0

    def test_long_request_errors_are_truncated(self) -> None:
        from tool_eval_bench.runner.throughput import ThroughputSample

        error = _invalid_sample_error(
            ThroughputSample(pp_tokens=64, tg_tokens=32, tg_tps=10.0),
            ["HTTP 422: " + "E" * 100_000],
        )

        assert error is not None
        assert len(error) < 400
        assert error.endswith("…")

    def test_an_all_zero_cell_keeps_its_message(self) -> None:
        from tool_eval_bench.runner.throughput import ThroughputSample

        sample = ThroughputSample(pp_tokens=64, tg_tokens=32)

        assert _invalid_sample_error(sample, []) == (
            "pp64 tg32 @ d0 c1: no usable throughput metrics"
        )
        assert (
            _invalid_sample_error(sample, ["HTTP 400: bad"]) == "pp64 tg32 @ d0 c1: HTTP 400: bad"
        )


class TestObservedOutputTokens:
    """``response_size`` is the configured tg; early EOS generates fewer tokens."""

    async def test_total_and_tokens_use_the_observed_mean(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry(tg_req=20.0, e2e_ttft=100.0)],
            [*_request(1, total_tokens=4), *_request(2, total_tokens=6)],
        )

        (sample,) = result.samples
        assert sample.tg_tokens == 32, "the configured tg stays the cell key and label"
        assert sample.observed_tg_tokens == pytest.approx(5.0)
        # llama-benchy's rate covers the tokens after the first: 4 of a mean 5.
        assert sample.total_ms == pytest.approx(100.0 + 4 / 20.0 * 1000)
        assert sample.to_result()["observed_tg_tokens"] == pytest.approx(5.0)
        md: list[str] = []
        append_benchy_throughput_rows(md, [sample])
        assert md[0].startswith("| pp64 tg32 @ d0 c2 |")
        assert md[0].endswith("| 64+5 |")

    async def test_failed_requests_do_not_count_toward_the_mean(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry()],
            [*_request(1, total_tokens=8), *_request(2, total_tokens=0, error="HTTP 500: x")],
        )

        assert result.samples[0].observed_tg_tokens == pytest.approx(8.0)

    async def test_without_progress_events_the_configured_tg_is_used(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = await _run_with_events(monkeypatch, [_cell_entry(tg_req=20.0, e2e_ttft=100.0)], [])

        (sample,) = result.samples
        assert sample.observed_tg_tokens is None
        assert sample.total_ms == pytest.approx(100.0 + 31 / 20.0 * 1000)
        assert "observed_tg_tokens" not in sample.to_result()
        md: list[str] = []
        append_benchy_throughput_rows(md, [sample])
        assert md[0].endswith("| 64+32 |")


class TestTotalMs:
    """Total (ms) sits on the TTFT column's base: e2e_ttft plus generation."""

    def test_concurrent_row_with_a_pre_content_chunk_is_not_below_ttft(self) -> None:
        # llama-benchy 0.4.0 at c2 against a server that flushes a role chunk
        # before a 500 ms prefill: est_ppt measures the chunk, not prefill.
        entry = {
            **_cell_entry(concurrency=2, tg=16, tg_req=96.0, e2e_ttft=506.4),
            "ttfr": {"mean": 2.0},
            "est_ppt": {"mean": 1.5},
        }

        sample = _parse_benchmark_entry(entry)

        assert sample.total_ms == pytest.approx(506.4 + 15 / 96.0 * 1000)

    def test_zero_est_ppt_still_gives_a_total(self) -> None:
        # est_ppt is clamped to 0 when the latency probe is slower than ttfr.
        entry = {**_cell_entry(tg=16, tg_req=95.0, e2e_ttft=400.0), "est_ppt": {"mean": 0.0}}

        assert _parse_benchmark_entry(entry).total_ms == pytest.approx(400.0 + 15 / 95.0 * 1000)

    def test_no_first_token_means_no_total(self) -> None:
        entry = {**_cell_entry(), "e2e_ttft": None, "tg_req_throughput": None}

        assert _parse_benchmark_entry(entry).total_ms == 0

    @pytest.mark.parametrize("observed", [1.0, 0.0])
    def test_a_single_token_adds_no_generation_time(self, observed: float) -> None:
        entry = _cell_entry(tg_req=20.0, e2e_ttft=100.0)

        sample = _parse_benchmark_entry(entry, observed_tg_tokens=observed)

        assert sample.total_ms == pytest.approx(100.0)


class TestContextPrefillRows:
    def test_rows_are_distinguishable_when_pp_equals_depth(self) -> None:
        cell = {"concurrency": 1, "depth": 4096, "pp": 4096}
        parsed = parse_json_output(
            {
                "prefix_caching_enabled": True,
                "benchmarks": [_cell_entry(**cell, ctx=True), _cell_entry(**cell)],
            }
        )

        md: list[str] = []
        append_benchy_throughput_rows(md, parsed.samples)

        assert [row.split("|")[1].strip() for row in md] == [
            "ctx pp4096 tg32 @ d4096",
            "pp4096 tg32 @ d4096",
        ]
        assert [s.to_result().get("is_context_prefill") for s in parsed.samples] == [True, None]


class TestPrefixCachingCachePrompt:
    """``--no-cache`` sends ``cache_prompt: false``, which defeats llama.cpp's prefix reuse."""

    @pytest.fixture(autouse=True)
    def _benchy_on_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

    @staticmethod
    def _extra_bodies(cmd: list[str]) -> list[str]:
        return [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--extra-body"]

    def test_prefix_caching_turns_cache_prompt_back_on(self) -> None:
        cmd = _command("http://h/v1", "m", extra_args=["--enable-prefix-caching"])

        assert "--no-cache" in cmd, "the per-request prompt suffix stays"
        assert self._extra_bodies(cmd) == ["cache_prompt=true"]

    def test_without_prefix_caching_nothing_is_added(self) -> None:
        assert self._extra_bodies(_command("http://h/v1", "m")) == []

    def test_a_user_cache_prompt_value_wins(self) -> None:
        cmd = _command(
            "http://h/v1",
            "m",
            extra_args=["--enable-prefix-caching", "--extra-body", "cache_prompt=false"],
        )

        assert self._extra_bodies(cmd) == ["cache_prompt=false"]

    def test_not_needed_when_no_cache_is_off(self) -> None:
        cmd = _command("http://h/v1", "m", no_cache=False, extra_args=["--enable-prefix-caching"])

        assert self._extra_bodies(cmd) == []


class TestLongOutputLines:
    async def test_pipes_accept_lines_over_asyncios_default_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A real child process printing a 100 KB error line does not abort the run."""
        import sys
        import textwrap

        from tool_eval_bench.runner import llama_benchy

        fake = tmp_path / "fake_benchy.py"
        fake.write_text(
            textwrap.dedent(
                """
                import json, sys
                out = sys.argv[sys.argv.index("--save-result") + 1]
                sys.stderr.write("HTTP 422: " + "E" * 100_000 + "\\n")
                sys.stderr.flush()
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump({"benchmarks": [{"concurrency": 1, "context_size": 0,
                        "prompt_size": 64, "response_size": 8,
                        "pp_throughput": {"mean": 100.0}, "tg_throughput": {"mean": 50.0},
                        "e2e_ttft": {"mean": 10.0}, "ttfr": {"mean": 10.0},
                        "est_ppt": {"mean": 9.0}}]}, fh)
                """
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(llama_benchy, "_find_llama_benchy", lambda: f"{sys.executable} {fake}")

        result = await llama_benchy.run_llama_benchy("http://127.0.0.1:1/v1", "m")

        assert result.samples[0].tg_tps == 50.0

    async def test_a_reader_failure_kills_the_child(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tool_eval_bench.runner.llama_benchy import run_llama_benchy

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.shutil.which",
            lambda name: "/usr/bin/llama-benchy" if name == "llama-benchy" else None,
        )

        class _BrokenStream(_MockStream):
            async def __anext__(self) -> bytes:
                raise ValueError("Separator is found, but chunk is longer than limit")

        proc = _MockProcess()
        proc.stdout = _BrokenStream()

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            return proc

        monkeypatch.setattr(
            "tool_eval_bench.runner.llama_benchy.asyncio.create_subprocess_exec", mock_create
        )

        with pytest.raises(ValueError):
            await run_llama_benchy("http://localhost:8888/v1", "test-model")
        assert proc.terminated
        assert not proc.killed
        assert proc.returncode is not None, "the terminated child is reaped"


class TestBenchyRegressions:
    def test_flag_prefixes_and_skip_warmup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("tool_eval_bench.runner.llama_benchy._find_llama_benchy", lambda: "lb")
        cmd = _command(
            "http://h/v1",
            "m",
            skip_warmup=True,
            enable_prefix_caching=True,
            extra_args=[
                "--enable-prefix-caching=true",
                "--emit-progress=false",
            ],
        )
        assert "--no-warmup" in cmd
        assert "--enable-prefix-caching" not in cmd
        assert "--emit-progress" not in cmd
        assert "--enable-prefix-caching" in _command("http://h/v1", "m", enable_prefix_caching=True)

    async def test_stdout_error_survives_stderr_burst_and_orphan_request_end(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tool_eval_bench.runner import llama_benchy

        monkeypatch.setattr(llama_benchy, "_find_llama_benchy", lambda: "lb")
        captured = _capture_output_file(monkeypatch)
        payload = {
            "benchmarks": [
                {
                    "concurrency": 1,
                    "context_size": 0,
                    "prompt_size": 64,
                    "response_size": 8,
                    "pp_throughput": {"mean": 0.0},
                    "tg_throughput": {"mean": 0.0},
                }
            ]
        }
        orphan_end = json.dumps(
            {
                "type": "request_end",
                "prompt_size": 64,
                "response_size": 8,
                "context_size": 0,
                "concurrency": 1,
                "error": "orphan 422",
            }
        )
        proc = _MockProcess(
            stdout_lines=["", "HTTP 422: unprocessable", orphan_end],
            stderr_lines=[f"stderr noise {i}" for i in range(250)],
            returncode=0,
            write_json=payload,
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            proc._output_file = captured[-1]
            return proc

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create)
        with pytest.raises(RuntimeError, match="HTTP 422: unprocessable"):
            await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "m")

        # Partial run with None stderr + orphan request_end attaches cell error to failed cell
        partial_payload = {
            "benchmarks": [
                {
                    "concurrency": 1,
                    "context_size": 0,
                    "prompt_size": 64,
                    "response_size": 8,
                    "pp_throughput": {"mean": 0.0},
                    "tg_throughput": {"mean": 0.0},
                },
                {
                    "concurrency": 1,
                    "context_size": 0,
                    "prompt_size": 128,
                    "response_size": 8,
                    "pp_throughput": {"mean": 100.0},
                    "tg_throughput": {"mean": 50.0},
                },
            ]
        }
        proc2 = _MockProcess(returncode=0, write_json=partial_payload)
        proc2.stderr = None  # type: ignore[assignment]
        proc2.stdout = _MockStream([orphan_end, ""])

        async def mock_create2(*args: object, **kwargs: object) -> _MockProcess:
            proc2._output_file = captured[-1]
            return proc2

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create2)
        res = await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "m")
        assert res.samples[0].error == "pp64 tg8 @ d0 c1: orphan 422"

        proc3 = _MockProcess(
            returncode=0,
            write_json={
                "benchmarks": [
                    {
                        "concurrency": 1,
                        "context_size": 0,
                        "prompt_size": 64,
                        "response_size": 8,
                        "pp_throughput": {"mean": 100.0},
                        "tg_throughput": {"mean": 50.0},
                    }
                ]
            },
        )
        proc3.stderr = None  # type: ignore[assignment]
        proc3.stdout = None  # type: ignore[assignment]

        async def mock_create3(*args: object, **kwargs: object) -> _MockProcess:
            proc3._output_file = captured[-1]
            return proc3

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create3)
        res3 = await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "m")
        assert len(res3.samples) == 1

    async def test_sibling_cancel_killpg_and_temp_cleanup_on_wait_cancel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio
        import os

        from tool_eval_bench.runner import llama_benchy

        monkeypatch.setattr(llama_benchy, "_find_llama_benchy", lambda: "lb")
        captured = _capture_output_file(monkeypatch)
        sibling_cancelled = False

        class _SlowStream:
            def __aiter__(self) -> _SlowStream:
                return self

            async def __anext__(self) -> bytes:
                nonlocal sibling_cancelled
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    sibling_cancelled = True
                    raise
                raise StopAsyncIteration

        class _FailStream:
            def __aiter__(self) -> _FailStream:
                return self

            async def __anext__(self) -> bytes:
                await asyncio.sleep(0)
                raise ValueError("reader exploded")

        import signal

        killpg_calls: list[tuple[int, int]] = []
        monkeypatch.setattr(
            llama_benchy.os,
            "killpg",
            lambda pid, sig: (
                killpg_calls.append((pid, sig)),
                (_ for _ in ()).throw(OSError("perm")),
            ),
            raising=False,
        )
        seen_kwargs: dict[str, object] = {}

        class _GroupProc(_MockProcess):
            pid = 4242

            async def wait(self) -> int:
                raise asyncio.CancelledError

        proc = _GroupProc()
        proc.stdout = _SlowStream()  # type: ignore[assignment]
        proc.stderr = _FailStream()  # type: ignore[assignment]

        async def mock_create(*args: object, **kwargs: object) -> _GroupProc:
            seen_kwargs.update(kwargs)
            return proc

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create)
        with pytest.raises(asyncio.CancelledError):
            await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "m")

        assert sibling_cancelled
        if os.name == "posix":
            assert seen_kwargs.get("start_new_session") is True
            assert killpg_calls == [
                (4242, signal.SIGTERM),
                (4242, llama_benchy._SIGKILL),
            ]
        assert proc.terminated
        assert proc.killed
        assert not Path(captured[-1]).exists()

        # Also cover ProcessLookupError and unlink failure tolerance
        class _GoneProc(_MockProcess):
            def terminate(self) -> None:
                raise ProcessLookupError

            def kill(self) -> None:
                raise ProcessLookupError

        proc_gone = _GoneProc()
        proc_gone.stderr = _FailStream()  # type: ignore[assignment]
        monkeypatch.setattr(
            llama_benchy.Path,
            "unlink",
            lambda self, missing_ok=False: (_ for _ in ()).throw(PermissionError("busy")),
        )

        async def mock_create_gone(*args: object, **kwargs: object) -> _GoneProc:
            return proc_gone

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create_gone)
        with pytest.raises(ValueError, match="reader exploded"):
            await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "m")

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (0, 0),
            (42, 42),
            (-7, -7),
            ("0", 0),
            (" 42 ", 42),
            ("-7", -7),
            (True, None),
            (False, None),
            (1.5, None),
            ("abc", None),
            ("", None),
            ("-", None),
            ("--1", None),
            ("1_000", None),
            ("١", None),
            (None, None),
        ],
    )
    def test_coerce_int_strict_rules(self, raw: object, expected: int | None) -> None:
        from tool_eval_bench.runner.llama_benchy import _coerce_int

        assert _coerce_int(raw) == expected

    @pytest.mark.parametrize(
        ("event", "expected"),
        [
            ({"prompt_size": "64", "response_size": 32}, (64, 32, 0, 1)),
            ({"prompt_size": 64, "response_size": "x", "concurrency": 1}, None),
            ({"prompt_size": True, "response_size": 32}, None),
            ({"prompt_size": -1, "response_size": 32}, None),
            ({"prompt_size": 64, "response_size": 32, "concurrency": 0}, None),
        ],
    )
    def test_progress_cell_key_validation(
        self, event: dict[str, object], expected: tuple[int, int, int, int] | None
    ) -> None:
        from tool_eval_bench.runner.llama_benchy import _progress_cell_key

        assert _progress_cell_key(event) == expected

    def test_parse_json_output_skips_observed_lookup_for_invalid_cell_key(self) -> None:
        entry = {
            **_cell_entry(concurrency=1, pp=64, tg=32),
            "prompt_size": True,
        }
        result = parse_json_output(
            {"benchmarks": [entry]},
            observed_tg_tokens={(1, 32, 0, 1): 9.0},
        )
        assert result.samples[0].observed_tg_tokens is None

    async def test_malformed_progress_events_do_not_abort_stream_or_hijack_requests(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tool_eval_bench.runner import llama_benchy

        monkeypatch.setattr(llama_benchy, "_find_llama_benchy", lambda: "lb")
        captured = _capture_output_file(monkeypatch)
        events = [
            {
                "type": "request_start",
                "request_id": "abc",
                "prompt_size": 64,
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {
                "type": "request_start",
                "request_id": False,
                "prompt_size": 64,
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {
                "type": "request_start",
                "request_id": 3,
                "prompt_size": "x",
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {
                "type": "request_start",
                "request_id": 0,
                "prompt_size": 64,
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {
                "type": "request_start",
                "request_id": 1,
                "prompt_size": 64,
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {
                "type": "request_start",
                "request_id": "2",
                "prompt_size": 64,
                "response_size": 32,
                "context_size": 0,
                "concurrency": 1,
            },
            {"type": "request_end", "request_id": True, "error": "hijack attempt"},
            {"type": "request_end", "request_id": 0, "total_tokens": 10},
            {"type": "request_end", "request_id": 1, "total_tokens": 12},
            {"type": "request_end", "request_id": 2, "total_tokens": 14},
        ]
        stderr_out: list[str] = []
        proc = _MockProcess(
            stdout_lines=[f"{json.dumps(event)}\n" for event in events],
            stderr_lines=["line-1\n", "line-2\n"],
            returncode=0,
            write_json={"benchmarks": [_cell_entry(concurrency=1, pp=64, tg=32)]},
        )

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            proc._output_file = captured[-1]
            return proc

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create)
        result = await llama_benchy.run_llama_benchy(
            "http://localhost:8888/v1",
            "test-model",
            on_output=stderr_out.append,
        )

        assert stderr_out == ["line-1", "line-2"]
        (sample,) = result.samples
        assert sample.error is None
        assert sample.observed_tg_tokens == pytest.approx(12.0)

    async def test_request_end_partial_or_invalid_fallback_coordinates_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        benchmarks = [
            _cell_entry(concurrency=1, pp=0, tg=0),
            _cell_entry(concurrency=1, pp=0, tg=32),
            _cell_entry(concurrency=1, pp=64, tg=32),
        ]
        bad_fallbacks = [
            {"type": "request_end", "concurrency": 1, "error": "concurrency only"},
            {
                "type": "request_end",
                "context_size": 0,
                "concurrency": 1,
                "error": "context and concurrency only",
            },
            {
                "type": "request_end",
                "prompt_size": "x",
                "response_size": 32,
                "concurrency": 1,
                "error": "bad prompt",
            },
            {
                "type": "request_end",
                "prompt_size": 64,
                "response_size": 32,
                "concurrency": True,
                "error": "bool concurrency",
            },
        ]
        result = await _run_with_events(monkeypatch, benchmarks, bad_fallbacks)
        assert [sample.error for sample in result.samples] == [None, None, None]

    @pytest.mark.parametrize(
        ("error_value", "expected_fragment"),
        [
            (True, "True"),
            (500, "500"),
            ({"code": 500, "msg": "boom"}, "boom"),
            (["timeout"], "timeout"),
        ],
    )
    async def test_request_end_truthy_non_string_error_skips_total_tokens(
        self,
        monkeypatch: pytest.MonkeyPatch,
        error_value: object,
        expected_fragment: str,
    ) -> None:
        result = await _run_with_events(
            monkeypatch,
            [_cell_entry(concurrency=1, pp=64, tg=32)],
            [
                {
                    "type": "request_start",
                    "request_id": 1,
                    "prompt_size": 64,
                    "response_size": 32,
                    "context_size": 0,
                    "concurrency": 1,
                },
                {
                    "type": "request_end",
                    "request_id": 1,
                    "error": error_value,
                    "total_tokens": 9,
                },
            ],
        )

        (sample,) = result.samples
        assert sample.error is not None
        assert expected_fragment in sample.error
        assert sample.observed_tg_tokens is None

    async def test_progress_stream_tracker_unclosed_and_duplicate_starts(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from tool_eval_bench.runner.llama_benchy import _ProgressStreamTracker, _stream_benchy_pipes

        tracker = _ProgressStreamTracker()
        start_a = {
            "type": "request_start",
            "request_id": 10,
            "prompt_size": 64,
            "response_size": 32,
            "context_size": 0,
            "concurrency": 1,
        }
        start_dup = {**start_a, "prompt_size": 128}
        proc = _MockProcess(
            stdout_lines=[
                json.dumps(start_a),
                json.dumps(start_dup),
                json.dumps({"type": "request_end", "request_id": 10, "total_tokens": 11}),
                json.dumps({**start_a, "request_id": 11}),
            ]
        )

        with caplog.at_level(logging.WARNING, logger="tool_eval_bench.runner.llama_benchy"):
            _, _, cell_errors, cell_tokens = await _stream_benchy_pipes(
                proc,  # type: ignore[arg-type]
                None,
                None,
                tracker=tracker,
            )

        assert cell_errors == {}
        assert cell_tokens == {(64, 32, 0, 1): [11]}
        assert tracker.duplicate_starts == [(10, (128, 32, 0, 1))]
        assert tracker.unclosed_count == 1
        assert tracker.unclosed_requests == {11: (64, 32, 0, 1)}
        assert "Duplicate request_start for request_id=10" in caplog.text
        assert "ended with 1 unclosed request(s): [11]" in caplog.text

    async def test_single_command_build_and_subprocess_phases(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from tool_eval_bench.runner import llama_benchy

        calls = 0

        def flaky_find() -> str:
            nonlocal calls
            calls += 1
            return "/opt/first/llama-benchy" if calls == 1 else "/opt/second/llama-benchy"

        monkeypatch.setattr(llama_benchy, "_find_llama_benchy", flaky_find)
        captured_ref = _capture_output_file(monkeypatch)
        spawned_cmd: list[str] = []

        async def mock_create(*args: object, **kwargs: object) -> _MockProcess:
            spawned_cmd.extend(str(a) for a in args)
            return _MockProcess(
                output_file=captured_ref[-1],
                write_json={"benchmarks": [SAMPLE_BENCHMARK_ENTRY]},
            )

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_create)

        with caplog.at_level(logging.DEBUG, logger="tool_eval_bench.runner.llama_benchy"):
            await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "test-model")

        assert calls == 1
        assert spawned_cmd[0] == "/opt/first/llama-benchy"
        assert "Running llama-benchy: /opt/first/llama-benchy" in caplog.text
        phases = [
            rec.getMessage()
            for rec in caplog.records
            if rec.getMessage().startswith("llama-benchy subprocess phase:")
        ]
        assert phases == [
            "llama-benchy subprocess phase: created",
            "llama-benchy subprocess phase: running",
            "llama-benchy subprocess phase: exited (rc=0)",
        ]

        # Non-zero exit logs created -> running -> failed.
        caplog.clear()

        async def mock_fail(*args: object, **kwargs: object) -> _MockProcess:
            return _MockProcess(returncode=2, stderr_lines=["boom"])

        monkeypatch.setattr(llama_benchy.asyncio, "create_subprocess_exec", mock_fail)
        with (
            caplog.at_level(logging.DEBUG, logger="tool_eval_bench.runner.llama_benchy"),
            pytest.raises(RuntimeError, match="exited with code 2"),
        ):
            await llama_benchy.run_llama_benchy("http://localhost:8888/v1", "test-model")

        fail_phases = [
            rec.getMessage()
            for rec in caplog.records
            if rec.getMessage().startswith("llama-benchy subprocess phase:")
        ]
        assert fail_phases == [
            "llama-benchy subprocess phase: created",
            "llama-benchy subprocess phase: running",
            "llama-benchy subprocess phase: failed (rc=2)",
        ]

    async def test_terminate_proc_graceful_group_escalation_and_shielded_cancel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio
        import signal

        from tool_eval_bench.runner import llama_benchy

        # 1. Successful os.killpg(SIGTERM) returns cleanly without escalating.
        pg_signals: list[tuple[int, int]] = []
        monkeypatch.setattr(
            llama_benchy.os,
            "killpg",
            lambda pid, sig: pg_signals.append((pid, sig)),
            raising=False,
        )

        class _PgProc(_MockProcess):
            pid = 5151

        pg_proc = _PgProc()
        await llama_benchy._terminate_proc(pg_proc)  # type: ignore[arg-type]
        assert pg_signals == [(5151, signal.SIGTERM)]
        assert not pg_proc.killed

        # 2. Timeout past grace_seconds escalates to SIGKILL and waits for exit.
        killed_evt = asyncio.Event()

        class _StubbornProc(_MockProcess):
            async def wait(self) -> int:
                await killed_evt.wait()
                self.returncode = -9
                return -9

            def kill(self) -> None:
                self.killed = True
                killed_evt.set()

        stubborn = _StubbornProc()
        await llama_benchy._terminate_proc(stubborn, grace_seconds=0.0)  # type: ignore[arg-type]
        assert stubborn.terminated
        assert stubborn.killed
        assert stubborn.returncode == -9

        # 3. Repeated cancellation during shielded wait still reaps the child.
        release_evt = asyncio.Event()
        entered_wait = asyncio.Event()

        class _SlowReapProc(_MockProcess):
            async def wait(self) -> int:
                entered_wait.set()
                await release_evt.wait()
                self.returncode = -9
                return -9

        slow_reap = _SlowReapProc()
        task = asyncio.create_task(
            llama_benchy._terminate_proc(slow_reap, grace_seconds=10.0)  # type: ignore[arg-type]
        )
        await entered_wait.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert slow_reap.killed
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release_evt.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert slow_reap.returncode == -9

        # 4. Cancellation after returncode is already populated skips SIGKILL.
        class _AlreadyExitedDuringWait(_MockProcess):
            async def wait(self) -> int:
                self.returncode = 0
                raise asyncio.CancelledError

        already = _AlreadyExitedDuringWait()
        with pytest.raises(asyncio.CancelledError):
            await llama_benchy._terminate_proc(already, grace_seconds=10.0)  # type: ignore[arg-type]
        assert already.terminated
        assert not already.killed

    @pytest.mark.parametrize(
        ("returncode", "stderr", "expect_substr", "forbid_substr"),
        [
            (-9, ['HTTP 500: {"error": "busy"}'], "out of memory", "exited with code"),
            (-15, ["MemoryError"], "terminated by signal 15", "out of memory"),
            (
                1,
                ['HTTP 500: {"error": {"message": "CUDA out of memory"}}'],
                "exited with code 1",
                "HuggingFace transformers",
            ),
            (
                1,
                ['{"error": "Killed"}'],
                "exited with code 1",
                "HuggingFace transformers",
            ),
            (
                1,
                ["{malformed json Killed}"],
                "out of memory",
                "exited with code",
            ),
            (
                1,
                ['HTTP 500: {"error": "bad"}', "MemoryError"],
                "out of memory",
                "exited with code",
            ),
        ],
    )
    def test_classify_benchy_failure_signal_and_http_payload_rules(
        self,
        returncode: int,
        stderr: list[str],
        expect_substr: str,
        forbid_substr: str,
    ) -> None:
        from tool_eval_bench.runner.llama_benchy import _classify_benchy_failure

        message = str(_classify_benchy_failure(returncode, stderr, []))
        assert expect_substr in message
        assert forbid_substr not in message

    async def test_all_samples_flagged_with_errors_logs_warning_and_returns_samples(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="tool_eval_bench.runner.llama_benchy"):
            result = await _run_with_events(
                monkeypatch,
                [_cell_entry(concurrency=1, pp=64, tg=32)],
                [*_request(1, concurrency=1, error="HTTP 503: busy")],
            )

        assert len(result.samples) == 1
        assert result.samples[0].error is not None
        assert "finished with errors on all 1 sample(s)" in caplog.text
