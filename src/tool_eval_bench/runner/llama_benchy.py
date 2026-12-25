"""Integration with llama-benchy for external performance benchmarking.

llama-benchy (https://github.com/eugr/llama-benchy) provides llama-bench style
pp/tg measurement for any OpenAI-compatible endpoint.  This module invokes it
as an external subprocess — either via ``uvx`` (zero-install) or via a locally
installed ``llama-benchy`` binary — and parses the JSON output into our
:class:`ThroughputSample` dataclass so results feed into the same display,
reports, and SQLite persistence as the built-in throughput benchmark.

Usage from the CLI::

    tool-eval-bench --perf          # run llama-benchy then scenarios
    tool-eval-bench --perf-only     # run llama-benchy only

The module never imports llama-benchy at the Python level; it communicates
exclusively through JSON I/O, keeping it a soft/optional dependency.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from tool_eval_bench.runner.throughput import ThroughputSample
from tool_eval_bench.utils.urls import redact_urls, versioned_base_url

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class LlamaBenchyResult:
    """Parsed results from a llama-benchy JSON report."""

    version: str = ""
    timestamp: str = ""
    latency_mode: str = ""
    latency_ms: float = 0.0
    model: str = ""
    samples: list[ThroughputSample] = field(default_factory=list)
    raw_json: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------


def _find_llama_benchy() -> str | None:
    """Find the llama-benchy executable.

    Preference order:
      1. ``llama-benchy`` on PATH (pip/pipx/uv install)
      2. ``uvx`` available (zero-install via PyPI)

    Returns the command prefix as a string, or None if unavailable.
    """
    if shutil.which("llama-benchy"):
        return "llama-benchy"
    if shutil.which("uvx"):
        return "uvx llama-benchy"
    return None


def is_available() -> bool:
    """Check whether llama-benchy can be invoked."""
    return _find_llama_benchy() is not None


def _strip_url_credentials(url: str) -> str:
    """Return *url* with userinfo, query, and fragment removed.

    A base URL carries credentials by two routes that ``--api-key`` redaction
    does not cover: ``https://user:password@host`` and a query parameter such
    as ``?api_key=…``. Both are dropped.

    Scheme, host, port, and path survive, because the reason to log the command
    at all is to show which server was addressed. That is a deliberate contrast
    with :func:`~tool_eval_bench.utils.urls.redact_url`, which masks the whole
    authority for URLs that get *persisted* into run records.
    """
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        # A malformed authority (bad port, unbalanced brackets). Withhold the
        # whole value rather than guess which part was the credential.
        return "<unparsable-url>"
    if not host:
        return f"{parsed.scheme.lower()}://***" if parsed.scheme else "<unparsable-url>"
    # urlsplit strips the brackets from an IPv6 literal; put them back or the
    # rebuilt netloc runs the address and the port together.
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path, "", ""))


def _redact_argument(arg: str) -> str:
    """Strip credentials from an argument that is, or carries, an http(s) URL."""
    if arg.lower().startswith(("http://", "https://")):
        return _strip_url_credentials(arg)
    flag, separator, value = arg.partition("=")
    if separator and value.lower().startswith(("http://", "https://")):
        return f"{flag}={_strip_url_credentials(value)}"
    return arg


# Options whose value is withheld from logs and stored configs: the endpoint key,
# and a shell command that can carry anything and does not affect measurement.
_WITHHELD_OPTIONS = ("--api-key", "--post-run-cmd")
# llama-benchy parses with argparse's default allow_abbrev, so any unambiguous
# prefix works: ``--ap`` is ``--api-key`` (``--a`` also matches
# ``--adapt-prompt``) and ``--po`` is ``--post-run-cmd`` (``--p`` also matches
# ``--pp``). Four characters is the shortest unambiguous prefix of either.
_MIN_ABBREVIATION = 4


def _withheld_option(flag: str) -> bool:
    """Whether *flag* is, or abbreviates, an option whose value is withheld."""
    return len(flag) >= _MIN_ABBREVIATION and any(
        option.startswith(flag) for option in _WITHHELD_OPTIONS
    )


def redact_arguments(cmd: list[str]) -> list[str]:
    """Return *cmd* with endpoint credentials replaced or stripped.

    Covers the channels an endpoint credential can travel by: an ``--api-key``
    value, under any abbreviation llama-benchy accepts, and anything embedded
    in a URL argument. The ``--post-run-cmd`` value is withheld the same way.
    A withheld option immediately followed by another ``--*`` option is left
    as a dangling flag instead of swallowing the next option name.
    """
    redacted: list[str] = []
    index = 0
    while index < len(cmd):
        arg = cmd[index]
        flag, separator, _ = arg.partition("=")
        if arg.startswith("--") and _withheld_option(flag):
            if separator:
                redacted.append(f"{flag}=<redacted>")
            else:
                redacted.append(arg)
                if index + 1 < len(cmd) and not cmd[index + 1].startswith("--"):
                    redacted.append("<redacted>")
                    index += 1
        else:
            redacted.append(_redact_argument(arg))
        index += 1

    return redacted


def _redact_command(cmd: list[str]) -> str:
    """Render a command for logging without exposing credentials."""
    return shlex.join(redact_arguments(cmd))


# ---------------------------------------------------------------------------
# Build command
# ---------------------------------------------------------------------------


def _extra_args_set_return_token_ids(extra_args: list[str] | None) -> bool:
    """Report whether pass-through args already decide ``return_token_ids``.

    ``--benchy-args`` is the escape hatch for exactly this kind of payload
    tweak, so a value set there wins over the SGLang default below.
    """
    return any("return_token_ids" in arg for arg in extra_args or ())


def _has_flag(extra_args: Sequence[str] | None, flag: str) -> bool:
    """Return whether *extra_args* already passes *flag* as ``--flag`` or ``--flag=…``."""
    return bool(extra_args and any(arg == flag or arg.startswith(f"{flag}=") for arg in extra_args))


def _needs_cache_prompt(extra_args: list[str] | None, enable_prefix_caching: bool = False) -> bool:
    """Report whether ``--enable-prefix-caching`` needs ``cache_prompt=true`` added.

    ``--no-cache`` makes llama-benchy send ``cache_prompt: false``, and
    llama.cpp then re-prefills the whole prompt on the follow-up request that
    is supposed to reuse the cached prefix. A ``cache_prompt`` value the user
    already passed wins. The mode is on when the caller asks for it or when
    ``--benchy-args`` passes the flag.
    """
    args = extra_args or ()
    enabled = enable_prefix_caching or _has_flag(args, "--enable-prefix-caching")
    return enabled and not any("cache_prompt" in arg for arg in args)


# asyncio's default StreamReader limit is 64 KiB per line. llama-benchy prints
# a failed request's whole error body on one line, so a long validation error
# would abort the run and lose every finished cell.
_PIPE_LINE_LIMIT = 16 * 1024 * 1024


def _failure_hint(output_lines: list[str]) -> str:
    """Summarise why every benchmark request failed, from llama-benchy's output."""
    errors = [line for line in output_lines if line.startswith("HTTP ")]
    if not errors:
        return "Check endpoint authentication and llama-benchy output."
    # One shared cause per run, so the distinct set is short; cap it anyway.
    unique = list(dict.fromkeys(errors))[:3]
    detail = "\n".join(f"  {line}" for line in unique)
    return f"The server answered with:\n{detail}"


def _build_command_parts(
    base_url: str,
    model: str,
    *,
    tokenizer: str | None = None,
    pp: list[int] | None = None,
    tg: list[int] | None = None,
    depths: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    runs: int = 3,
    latency_mode: str = "generation",
    no_cache: bool = True,
    skip_coherence: bool = False,
    skip_warmup: bool = False,
    backend: str | None = None,
    output_file: str | None = None,
    extra_args: list[str] | None = None,
    enable_prefix_caching: bool = False,
) -> tuple[list[str], list[str]]:
    """Build the unauthenticated head and tail parts of a llama-benchy command.

    Returns ``(head, tail)`` split right after ``["--model", model]`` so
    subprocesses can insert ``--api-key`` while log construction never accepts
    any credential parameter.
    """
    prefix = _find_llama_benchy()
    if prefix is None:
        raise RuntimeError(
            "llama-benchy is not available. Install it via:\n"
            "  pip install llama-benchy\n"
            "  # or ensure 'uvx' is on PATH for zero-install usage"
        )

    # Normalise base URL — llama-benchy wants the base WITHOUT /v1
    url = versioned_base_url(base_url)
    # Split prefix into parts (handles "uvx llama-benchy")
    head = [*prefix.split(), "--base-url", url, "--model", model]

    tail: list[str] = []

    # Tokenizer: when the API model name is an alias (e.g. "Qwen3.6-35B")
    # but the real HF model ID is different (e.g. "Qwen/Qwen3.6-35B-A3B-FP8"),
    # pass --tokenizer so llama-benchy can find the HF tokenizer.
    if tokenizer and tokenizer != model:
        tail.extend(["--tokenizer", tokenizer])

    # Prompt / generation sizes
    # llama-benchy uses nargs='+' (space-separated values after the flag),
    # e.g. --pp 1024 2048   NOT  --pp 1024 --pp 2048
    tail.extend(["--pp", *(str(v) for v in (pp or [2048]))])
    tail.extend(["--tg", *(str(v) for v in (tg or [128]))])
    tail.extend(["--depth", *(str(v) for v in (depths or [0]))])
    tail.extend(["--concurrency", *(str(v) for v in (concurrency_levels or [1]))])

    tail.extend(["--runs", str(runs)])
    tail.extend(["--latency-mode", latency_mode])

    if no_cache:
        tail.append("--no-cache")
    if skip_coherence:
        tail.append("--skip-coherence")
    if skip_warmup:
        tail.append("--no-warmup")

    # Always disable adapt-prompt: tool-eval-bench has its own tokenizer
    # calibration, and llama-benchy's adapt-prompt forces extra warmup probes
    # that add latency without benefit.  Also reduces the tokenizer's role
    # to prompt construction only, where the gpt2 fallback is acceptable.
    tail.append("--no-adapt-prompt")

    # SGLang answers a streaming request that carries ``return_token_ids`` with
    # a 400 (sgl-project/sglang#30917 turned the field from ignored-unknown into
    # recognized-but-unsupported-under-streaming).  llama-benchy sends it on
    # every generation request, so without this every sample comes back empty.
    # ``--extra-body`` is merged into the payload after the defaults, so this
    # switches the field off; llama-benchy then counts tokens from the stream's
    # ``usage`` block, which SGLang does send.
    if (backend or "").lower() == "sglang" and not _extra_args_set_return_token_ids(extra_args):
        tail.extend(["--extra-body", "return_token_ids=false"])

    # ``--no-cache`` stays on for its per-request prompt suffix, which stops
    # one run reusing another's prompt. It also sends ``cache_prompt: false``,
    # which would stop llama.cpp reusing the prefix that
    # ``--enable-prefix-caching`` measures. ``--extra-body`` is appended and
    # merged after that default, so this turns the cache back on for both
    # phases. vLLM and SGLang ignore the field.
    if no_cache and _needs_cache_prompt(extra_args, enable_prefix_caching):
        tail.extend(["--extra-body", "cache_prompt=true"])
    # A flag repeated through --benchy-args is harmless to llama-benchy's
    # store_true, but one copy keeps the logged command readable.
    if enable_prefix_caching and not _has_flag(extra_args, "--enable-prefix-caching"):
        tail.append("--enable-prefix-caching")

    # JSON output
    tail.extend(["--format", "json"])
    if output_file:
        tail.extend(["--save-result", output_file])

    # Structured progress events (JSONL on stdout).  Requires llama-benchy >=0.4.0,
    # which is the current minimum.  If the user already specified --emit-progress
    # in extra_args, respect their choice.
    if not _has_flag(extra_args, "--emit-progress"):
        tail.extend(["--emit-progress", "-"])

    # Pass-through extra args
    if extra_args:
        tail.extend(extra_args)

    return head, tail


def _build_command(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    tokenizer: str | None = None,
    pp: list[int] | None = None,
    tg: list[int] | None = None,
    depths: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    runs: int = 3,
    latency_mode: str = "generation",
    no_cache: bool = True,
    skip_coherence: bool = False,
    skip_warmup: bool = False,
    backend: str | None = None,
    output_file: str | None = None,
    extra_args: list[str] | None = None,
    enable_prefix_caching: bool = False,
) -> list[str]:
    """Build the llama-benchy command line.

    ``enable_prefix_caching`` turns on llama-benchy's ``--enable-prefix-caching``
    mode; see :func:`_parse_benchmark_entry` for the two rows it produces.
    Returns the full argument list suitable for ``asyncio.create_subprocess_exec``.
    """
    head, tail = _build_command_parts(
        base_url,
        model,
        tokenizer=tokenizer,
        pp=pp,
        tg=tg,
        depths=depths,
        concurrency_levels=concurrency_levels,
        runs=runs,
        latency_mode=latency_mode,
        no_cache=no_cache,
        skip_coherence=skip_coherence,
        skip_warmup=skip_warmup,
        backend=backend,
        output_file=output_file,
        extra_args=extra_args,
        enable_prefix_caching=enable_prefix_caching,
    )

    # llama-benchy 0.4.x only reads endpoint credentials from --api-key.
    # Respect an explicit pass-through value so existing --benchy-args
    # workarounds do not produce duplicate options.
    if api_key and not _has_flag(extra_args, "--api-key"):
        return [*head, "--api-key", api_key, *tail]
    return [*head, *tail]


# ---------------------------------------------------------------------------
# Parse JSON output → ThroughputSample
# ---------------------------------------------------------------------------

# llama-benchy <0.4.2 (eugr/llama-benchy#33) stamps first_response_ts on any
# choices chunk. A role-only chunk can arrive before prefill, so est_ppt
# measures time to that chunk instead of the first content token. ttfr records
# the first response and e2e_ttft records the first content or reasoning token.
# Equal timings mean the response was content-first, even if latency clamped
# est_ppt to zero.
#
# The priming chunk's residual grows with depth on servers that tokenize
# before flushing it. The live mlx-serve row took 10.87 ms at depth 16384
# and escaped a fixed 10 ms ceiling. Bound this residual using the tokens
# the current phase prefilled.
_ROLE_CHUNK_PREPROCESS_MS_PER_TOKEN = 0.005
_ROLE_CHUNK_MAX_EST_PPT_MS = 10.0  # the floor of the bound, for depth-0 rows
# A pre-content chunk can also arrive after real prefill. Keep the cap and
# ratio so its mere presence does not force a rewrite.
_ROLE_CHUNK_MIN_E2E_RATIO = 10.0


def _role_chunk_prefill_inflated(
    concurrency: int,
    ttfr_ms: float,
    est_ppt_ms: float,
    e2e_ttft_ms: float,
    *,
    prefill_tokens: int = 0,
    pp_tps: float = 0.0,
) -> bool:
    """Return whether a single-stream row has the role-chunk timing signature.

    Concurrent ``pp_throughput`` is llama-benchy's batch formula: total prompt
    tokens divided by ``max(first_token_ts) - min(start_ts)``. ``first_token_ts``
    is the first content or reasoning chunk, so the role-only chunk does not
    enter it. ``pp_req_throughput`` can still be inflated; the sample displays
    the batch total for concurrency above 1 and leaves that row alone.

    A zero est_ppt is estimated only when the first response preceded the
    first content token. A content-first response can also have zero est_ppt
    when the latency probe exceeds ttfr.
    """
    if concurrency != 1 or not 0 < ttfr_ms < e2e_ttft_ms:
        return False
    if est_ppt_ms <= 0:
        return pp_tps <= 0
    cap = max(
        _ROLE_CHUNK_MAX_EST_PPT_MS,
        prefill_tokens * _ROLE_CHUNK_PREPROCESS_MS_PER_TOKEN,
    )
    if est_ppt_ms >= cap:
        return False
    return (e2e_ttft_ms / est_ppt_ms) >= _ROLE_CHUNK_MIN_E2E_RATIO


def _labeled_prefill_tokens(
    is_ctx_prefill: bool,
    depth: int,
    pp_tokens: int,
    *,
    prefix_caching_enabled: bool = False,
) -> int:
    """Return the token count this row's prefill rate should be divided by.

    llama-benchy defines ``context_size`` as the prefix, ``prompt_size`` as the
    prompt, and ``is_context_prefill_phase`` as the context-load step. That
    step's numerator is the depth (``ctx_pp @ d{context_size}``); this tool
    labels it ``pp{depth}``. Every other row is labeled ``pp{prompt_size}``.

    Match llama-benchy's numerator for each phase: depth for context load,
    prompt for its prefix-cached follow-up, and depth plus prompt for a
    standard run. ``--enable-prefix-caching`` is accepted through
    ``--benchy-args``; :func:`_build_command` then re-enables ``cache_prompt``
    so the follow-up really reuses the prefix despite ``--no-cache``.
    """
    if is_ctx_prefill:
        return depth
    if prefix_caching_enabled and depth > 0:
        return pp_tokens
    return depth + pp_tokens


def _parse_benchmark_entry(
    entry: dict[str, Any],
    *,
    prefix_caching_enabled: bool = False,
    observed_tg_tokens: float | None = None,
) -> ThroughputSample:
    """Convert a single llama-benchy benchmark entry to a ThroughputSample.

    ``observed_tg_tokens`` is the mean output length the progress stream
    reported for this cell. llama-benchy's ``response_size`` is the configured
    ``tg``, which is only an upper bound when the model stops early.

    What each row's ``ttft_ms`` means (llama-benchy 0.4.0, ``runner.py``):

    * Standard row, any depth without prefix caching and depth 0 always: one
      request, system message of ``depth`` corpus tokens plus a ``pp``-token
      user prompt. Cold: every run, the warm-up included, draws a fresh random
      corpus offset (``prompts.py`` ``generate``), so no run shares a prefix
      with another and the server's prefix cache cannot flatter it.
    * ``is_context_prefill`` row, ``--enable-prefix-caching`` at depth > 0:
      the context-load request, the same fresh ``depth``-token system message
      with a one-character user message. Its TTFT is the cold prefill of
      ``depth`` tokens. Map it to a cold TTFT at that depth.
    * The inference row that follows it: the same system message with the
      ``pp``-token prompt, sent once the context load finished. On a server
      that caches prefixes, its TTFT is ``pp`` new tokens on a cached
      ``depth``-token prefix, the cost a growing agent conversation pays each
      turn. Map it to the cached-prefix TTFT. Its ``tg_tps`` is decode at
      ``depth + pp`` context. If the server does not cache, this row prefills
      everything again and its TTFT approaches the cold one, which is itself
      the finding.
    """
    concurrency = entry.get("concurrency", 1)
    depth = entry.get("context_size", 0)
    pp_tokens = entry.get("prompt_size", 0)
    tg_tokens = entry.get("response_size", 0)
    is_ctx_prefill = bool(entry.get("is_context_prefill_phase", False))

    # Extract mean values from stat objects
    pp_tps = _stat_mean(entry.get("pp_throughput", {}))
    tg_tps = _stat_mean(entry.get("tg_throughput", {}))
    pp_req_tps = _stat_mean(entry.get("pp_req_throughput", {}))
    tg_req_tps = _stat_mean(entry.get("tg_req_throughput", {}))

    ttfr_ms = _stat_mean(entry.get("ttfr", {}))
    est_ppt_ms = _stat_mean(entry.get("est_ppt", {}))
    e2e_ttft_ms = _stat_mean(entry.get("e2e_ttft", {}))

    pp_estimated = False
    prefill_tokens = _labeled_prefill_tokens(
        is_ctx_prefill, depth, pp_tokens, prefix_caching_enabled=prefix_caching_enabled
    )
    if _role_chunk_prefill_inflated(
        concurrency,
        ttfr_ms,
        est_ppt_ms,
        e2e_ttft_ms,
        prefill_tokens=prefill_tokens,
        pp_tps=pp_tps,
    ):
        if prefill_tokens > 0:
            honest_pp_tps = prefill_tokens / (e2e_ttft_ms / 1000.0)
            pp_tps = honest_pp_tps
            pp_req_tps = honest_pp_tps
            pp_estimated = True

    # Concurrent rows display the batch total, which is what llama-benchy's
    # table shows. Single-stream req and total are the same value.
    if concurrency > 1:
        display_pp = pp_tps
        display_tg = tg_tps
    else:
        display_pp = pp_req_tps if pp_req_tps > 0 else pp_tps
        display_tg = tg_req_tps if tg_req_tps > 0 else tg_tps

    # Total request time on the same base as the TTFT column: time to the
    # first content token plus the per-request generation time. est_ppt is
    # latency-subtracted and can count a pre-content chunk, so a Total built
    # on it could fall below TTFT or to zero. llama-benchy's per-request rate
    # counts the tokens after the first over the time after the first, so the
    # decode window holds one token fewer than were generated.
    generated = observed_tg_tokens if observed_tg_tokens is not None else tg_tokens
    gen_time_ms = (max(generated - 1, 0) / tg_req_tps * 1000) if tg_req_tps > 0 else 0
    total_ms = e2e_ttft_ms + gen_time_ms if e2e_ttft_ms > 0 else 0

    # If this is a context prefill phase, override pp label
    req_pp = depth if is_ctx_prefill else pp_tokens

    return ThroughputSample(
        pp_tokens=pp_tokens,
        tg_tokens=tg_tokens,
        depth=depth,
        concurrency=concurrency,
        ttft_ms=e2e_ttft_ms,
        total_ms=total_ms,
        pp_tps=display_pp,
        tg_tps=display_tg,
        requested_pp=req_pp,
        requested_depth=depth,
        calibration_confidence="llama-benchy",
        pp_estimated=pp_estimated,
        observed_tg_tokens=observed_tg_tokens,
        is_context_prefill=is_ctx_prefill,
        tg_req_tps=tg_req_tps if concurrency > 1 and tg_req_tps > 0 else None,
    )


def _stat_mean(stat: dict[str, Any]) -> float:
    """Extract the mean value from a llama-benchy stat object."""
    if isinstance(stat, dict):
        raw = stat.get("mean")
        if raw is not None:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return 0.0
            if math.isfinite(value):
                return value
    return 0.0


def _sample_cell_key(sample: ThroughputSample) -> tuple[int, int, int, int]:
    """Return the matrix coordinates shared by results and progress events."""
    return (sample.pp_tokens, sample.tg_tokens, sample.depth, sample.concurrency)


_CELL_COORD_RULES = (
    ("prompt_size", 0, 0),
    ("response_size", 0, 0),
    ("context_size", 0, 0),
    ("concurrency", 1, 1),
)


def _coerce_int(value: Any) -> int | None:
    """Return *value* as an ``int`` when it is an exact integer or integer string.

    Booleans are rejected because ``bool`` subclasses ``int``.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        digits = stripped[1:] if stripped.startswith("-") else stripped
        if digits.isascii() and digits.isdigit():
            return int(stripped)
    return None


def _progress_cell_key(event: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Return the matrix coordinates of a progress event or a benchmark entry.

    Both use llama-benchy's configured ``prompt_size``, ``response_size``,
    ``context_size``, and ``concurrency``. Returns ``None`` when any present
    coordinate fails strict integer coercion or falls below its minimum bound.
    """
    coords: list[int] = []
    for field_name, default, min_value in _CELL_COORD_RULES:
        if field_name in event:
            value = _coerce_int(event[field_name])
            if value is None or value < min_value:
                return None
            coords.append(value)
        else:
            coords.append(default)
    return (coords[0], coords[1], coords[2], coords[3])


# One request error can echo a whole request body. The text lands in the
# console, the report, and the run_failed message, so keep each one short.
_MAX_ERROR_CHARS = 300


def _short_error(error: str) -> str:
    error = redact_urls(error)
    if len(error) <= _MAX_ERROR_CHARS:
        return error
    return error[:_MAX_ERROR_CHARS] + "…"


def _invalid_sample_error(sample: ThroughputSample, errors: list[str]) -> str | None:
    """Describe a cell that cannot be published as a clean measurement.

    A cell is invalid when every metric is zero or when any of its requests
    failed. llama-benchy drops failed requests and computes the cell from the
    survivors, so a c2 cell that lost one request would report one request's
    throughput as the batch total, and a c1 cell would average fewer runs than
    requested.

    Progress events carry no phase, and llama-benchy gives the context-load
    and inference rows of an ``--enable-prefix-caching`` cell the same
    coordinates. A failure in either phase therefore flags both rows. That is
    deliberate: telling them apart would mean inferring the phase from request
    order.
    """
    all_zero = not any(
        value > 0 for value in (sample.pp_tps, sample.tg_tps, sample.ttft_ms, sample.total_ms)
    )
    if not errors and not all_zero:
        return None
    # The error is llama-benchy's own text and may quote the request URL; it
    # lands in the report and the stored scores.
    detail = "; ".join(dict.fromkeys(map(_short_error, errors)))
    phase = "ctx " if sample.is_context_prefill else ""
    label = (
        f"{phase}pp{sample.label_pp} tg{sample.tg_tokens} @ d{sample.label_depth} "
        f"c{sample.concurrency}"
    )
    if all_zero:
        return f"{label}: {detail or 'no usable throughput metrics'}"
    return f"{label}: {len(errors)} request(s) failed: {detail}"


def parse_json_output(
    data: dict[str, Any],
    *,
    observed_tg_tokens: Mapping[tuple[int, int, int, int], float] | None = None,
) -> LlamaBenchyResult:
    """Parse a complete llama-benchy JSON output into a LlamaBenchyResult.

    ``observed_tg_tokens`` maps a cell's ``(pp, tg, depth, concurrency)`` to
    the mean output length its progress events reported.
    """
    result = LlamaBenchyResult(
        version=data.get("version", ""),
        timestamp=data.get("timestamp", ""),
        latency_mode=data.get("latency_mode", ""),
        latency_ms=data.get("latency_ms", 0.0),
        model=data.get("model", ""),
        raw_json=data,
    )

    prefix_caching_enabled = data.get("prefix_caching_enabled") is True
    observed = observed_tg_tokens or {}
    for entry in data.get("benchmarks", []):
        cell_key = _progress_cell_key(entry)
        sample = _parse_benchmark_entry(
            entry,
            prefix_caching_enabled=prefix_caching_enabled,
            observed_tg_tokens=None if cell_key is None else observed.get(cell_key),
        )
        result.samples.append(sample)

    return result


# ---------------------------------------------------------------------------
# Run llama-benchy
# ---------------------------------------------------------------------------


_BENCHY_NOISE = (
    "PyTorch was not found",
    "Models won't be available",
    "unauthenticated requests to the HF Hub",
)
_OOM_MARKERS = (
    "MemoryError",
    "Killed",
    "out of memory",
    "Cannot allocate memory",
)
_OOM_ERROR_MESSAGE = (
    "llama-benchy was killed — likely out of memory (OOM).\n"
    "This can happen when the HuggingFace transformers library "
    "loads tokenizer data for large models, consuming excessive "
    "RAM in the subprocess."
)
_HTTP_FAILURE_RE = re.compile(r"\bHTTP(?:/\d(?:\.\d)?)?\s+[45]\d\d\b")
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)
_TERMINATE_GRACE_SECONDS = 2.0


class _SubprocessPhase(Enum):
    """Lifecycle states for a managed llama-benchy subprocess."""

    CREATED = "created"
    RUNNING = "running"
    EXITED = "exited"
    FAILED = "failed"


class _ProgressStreamTracker:
    """Tracks per-request lifecycle and cell outcomes from progress JSONL events.

    Progress events carry no phase field, so requests stay correlated strictly
    by the shared ``(prompt_size, response_size, context_size, concurrency)``
    cell key.
    """

    def __init__(self) -> None:
        self.request_cells: dict[int, tuple[int, int, int, int]] = {}
        self.cell_errors: dict[tuple[int, int, int, int], list[str]] = {}
        self.cell_tokens: dict[tuple[int, int, int, int], list[int]] = {}
        self.duplicate_starts: list[tuple[int, tuple[int, int, int, int]]] = []

    @property
    def unclosed_requests(self) -> dict[int, tuple[int, int, int, int]]:
        """Copy of request IDs that started without a matching ``request_end``."""
        return dict(self.request_cells)

    @property
    def unclosed_count(self) -> int:
        """Number of started requests that have not yet ended."""
        return len(self.request_cells)

    def handle_event(self, event: dict[str, Any]) -> None:
        """Process one parsed JSONL progress event dict."""
        event_type = event.get("type")
        request_id = _coerce_int(event.get("request_id"))
        if event_type == "request_start" and request_id is not None:
            cell = _progress_cell_key(event)
            if cell is not None:
                if request_id in self.request_cells:
                    logger.warning(
                        "Duplicate request_start for request_id=%d (existing=%s, ignored=%s)",
                        request_id,
                        self.request_cells[request_id],
                        cell,
                    )
                    self.duplicate_starts.append((request_id, cell))
                else:
                    self.request_cells[request_id] = cell
        elif event_type == "request_end":
            cell = self.request_cells.pop(request_id, None) if request_id is not None else None
            if cell is None and ("prompt_size" in event or "response_size" in event):
                cell = _progress_cell_key(event)
            if cell is not None:
                error = event.get("error")
                if error:
                    self.cell_errors.setdefault(cell, []).append(str(error))
                else:
                    total_tokens = event.get("total_tokens")
                    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
                        self.cell_tokens.setdefault(cell, []).append(total_tokens)


async def _stream_benchy_pipes(
    proc: asyncio.subprocess.Process,
    on_output: Callable[[str], None] | None,
    on_progress: Callable[[dict[str, Any]], None] | None,
    *,
    tracker: _ProgressStreamTracker | None = None,
) -> tuple[
    list[str],
    list[str],
    dict[tuple[int, int, int, int], list[str]],
    dict[tuple[int, int, int, int], list[int]],
]:
    """Drain stdout progress JSONL and stderr logs concurrently until EOF."""
    stderr, stdout = proc.stderr, proc.stdout
    stderr_lines: list[str] = []
    stdout_lines: list[str] = []
    progress_tracker = tracker if tracker is not None else _ProgressStreamTracker()

    async def _read_stderr() -> None:
        if stderr is None:
            return
        async for raw_line in stderr:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            stderr_lines.append(line)
            if on_output and not any(s in line for s in _BENCHY_NOISE):
                on_output(line)

    async def _read_stdout() -> None:
        if stdout is None:
            return
        async for raw_line in stdout:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                event = None
            if not isinstance(event, dict):
                if line:
                    stdout_lines.append(line)
                continue
            progress_tracker.handle_event(event)
            if on_progress:
                on_progress(event)

    stderr_task = asyncio.create_task(_read_stderr())
    stdout_task = asyncio.create_task(_read_stdout())
    try:
        await asyncio.gather(stderr_task, stdout_task)
    finally:
        for task in (stderr_task, stdout_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(stderr_task, stdout_task, return_exceptions=True)

    if progress_tracker.unclosed_count:
        logger.warning(
            "llama-benchy progress stream ended with %d unclosed request(s): %s",
            progress_tracker.unclosed_count,
            sorted(progress_tracker.unclosed_requests),
        )

    return stderr_lines, stdout_lines, progress_tracker.cell_errors, progress_tracker.cell_tokens


def _is_http_error_payload(line: str) -> bool:
    """Return whether *line* looks like a backend HTTP or JSON error payload."""
    if _HTTP_FAILURE_RE.search(line):
        return True
    stripped = line.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            return isinstance(json.loads(stripped), dict)
        except json.JSONDecodeError:
            return False
    return False


def _classify_benchy_failure(
    returncode: int, stderr_lines: list[str], stdout_lines: list[str]
) -> RuntimeError:
    """Build a diagnostic RuntimeError for a non-zero llama-benchy exit."""
    if returncode in (-9, 137):
        return RuntimeError(_OOM_ERROR_MESSAGE)
    if returncode < 0:
        output_text = "\n".join([*stderr_lines[-20:], *stdout_lines[-20:]])
        return RuntimeError(f"llama-benchy was terminated by signal {-returncode}:\n{output_text}")

    tail = stderr_lines[-30:] + stdout_lines[-30:]
    # Backend HTTP/JSON error bodies can quote strings like "out of memory" or
    # "Killed" even when llama-benchy itself exited cleanly with an HTTP failure.
    non_http_tail = [line for line in tail if not _is_http_error_payload(line)]
    if any(marker in line for line in non_http_tail for marker in _OOM_MARKERS):
        return RuntimeError(_OOM_ERROR_MESSAGE)

    is_offline_tokenizer = any(
        "couldn't find them in the cached files" in line or "Error loading tokenizer" in line
        for line in tail
    )
    if is_offline_tokenizer:
        from tool_eval_bench.utils.tokenizers import format_candidates, iter_cached_repos

        cached = format_candidates(sorted(iter_cached_repos()))
        cache_hint = (
            f"\nTokenizers found in your HuggingFace cache:\n{cached}\n"
            "Pass one of these with --tokenizer if it matches the served model.\n"
            if cached
            else ""
        )
        return RuntimeError(
            "llama-benchy could not load a tokenizer.\n"
            "llama-benchy needs a tokenizer to construct prompts, and this "
            "host is running in offline mode with no tokenizer in the "
            "HuggingFace cache.\n"
            f"{cache_hint}"
            "Fixes:\n"
            "  - Pass --tokenizer /path/to/tokenizer.json (or a directory "
            "containing tokenizer.json) to use a local tokenizer.\n"
            "  - Or fetch just the tokenizer once with network access:\n"
            '      hf download <org>/<model> --include "tokenizer*" "*config.json"'
        )

    output_text = "\n".join([*stderr_lines[-20:], *stdout_lines[-20:]])
    return RuntimeError(f"llama-benchy exited with code {returncode}:\n{output_text}")


def _send_signal(proc: asyncio.subprocess.Process, sig: int, *, graceful: bool) -> None:
    """Signal *proc* (and its process group on POSIX), tolerating exited children."""
    try:
        pid = getattr(proc, "pid", None)
        if os.name == "posix" and isinstance(pid, int):
            try:
                os.killpg(pid, sig)
                return
            except OSError:
                pass
        if graceful:
            proc.terminate()
        else:
            proc.kill()
    except ProcessLookupError:
        pass


async def _terminate_proc(
    proc: asyncio.subprocess.Process | None,
    *,
    grace_seconds: float = _TERMINATE_GRACE_SECONDS,
) -> None:
    """Terminate any lingering subprocess (and its process group on POSIX).

    Sends SIGTERM first and waits up to *grace_seconds* before escalating to
    SIGKILL, shielding ``proc.wait()`` against repeated cancellations so cleanup
    completes cleanly.
    """
    if proc is None or proc.returncode is not None:
        return

    wait_task = asyncio.ensure_future(proc.wait())
    cancelled: asyncio.CancelledError | None = None
    _send_signal(proc, signal.SIGTERM, graceful=True)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_seconds
    escalated = False

    while not wait_task.done():
        if not escalated:
            remaining = max(0.0, deadline - loop.time())
            try:
                await asyncio.wait_for(asyncio.shield(wait_task), timeout=remaining)
            except (TimeoutError, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError):
                    cancelled = exc
                if proc.returncode is None:
                    _send_signal(proc, _SIGKILL, graceful=False)
                escalated = True
        else:
            try:
                await asyncio.shield(wait_task)
            except asyncio.CancelledError as exc:
                cancelled = exc

    if cancelled is not None:
        raise cancelled
    await wait_task


async def run_llama_benchy(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    tokenizer: str | None = None,
    pp: list[int] | None = None,
    tg: list[int] | None = None,
    depths: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    runs: int = 3,
    latency_mode: str = "generation",
    no_cache: bool = True,
    skip_coherence: bool = False,
    skip_warmup: bool = False,
    backend: str | None = None,
    extra_args: list[str] | None = None,
    on_output: Callable[[str], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    enable_prefix_caching: bool = False,
) -> LlamaBenchyResult:
    """Run llama-benchy as a subprocess and parse the results.

    Parameters
    ----------
    on_output : callable, optional
        Called with each line of stderr (regular llama-benchy output) for
        real-time display.  Signature: ``(line: str) -> None``
    on_progress : callable, optional
        Called with each structured progress event (JSONL) from llama-benchy's
        ``--emit-progress`` stream.  Each event is a dict with a ``"type"`` key
        (e.g. ``"request_start"``, ``"request_end"``, ``"bench_complete"``).
        Signature: ``(event: dict[str, Any]) -> None``

    Returns
    -------
    LlamaBenchyResult
        Parsed results with ThroughputSample objects.

    Raises
    ------
    RuntimeError
        If llama-benchy is not available or the subprocess fails.
    FileNotFoundError
        If llama-benchy is not installed and uvx is not available.
    """
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="wb") as f:
        output_file = f.name

    phase = _SubprocessPhase.CREATED
    logger.debug("llama-benchy subprocess phase: %s", phase.value)
    proc: asyncio.subprocess.Process | None = None
    try:
        # Build the credential-free command parts once so the spawned argv and
        # logged argv cannot diverge if PATH changes, while keeping api_key out
        # of the builder feeding logger.info.
        head, tail = _build_command_parts(
            base_url,
            model,
            tokenizer=tokenizer,
            pp=pp,
            tg=tg,
            depths=depths,
            concurrency_levels=concurrency_levels,
            runs=runs,
            latency_mode=latency_mode,
            no_cache=no_cache,
            skip_coherence=skip_coherence,
            skip_warmup=skip_warmup,
            backend=backend,
            output_file=output_file,
            extra_args=extra_args,
            enable_prefix_caching=enable_prefix_caching,
        )
        if api_key and not _has_flag(extra_args, "--api-key"):
            cmd = [*head, "--api-key", api_key, *tail]
            log_cmd = [*head, "--api-key", "<redacted>", *tail]
        else:
            cmd = [*head, *tail]
            log_cmd = [*head, *tail]

        logger.info("Running llama-benchy: %s", _redact_command(log_cmd))

        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            limit=_PIPE_LINE_LIMIT,
            start_new_session=(os.name == "posix"),
        )
        phase = _SubprocessPhase.RUNNING
        logger.debug("llama-benchy subprocess phase: %s", phase.value)

        tracker = _ProgressStreamTracker()
        stderr_lines, stdout_lines, cell_errors, cell_tokens = await _stream_benchy_pipes(
            proc, on_output, on_progress, tracker=tracker
        )
        returncode = await proc.wait()
        if returncode != 0:
            phase = _SubprocessPhase.FAILED
            logger.debug("llama-benchy subprocess phase: %s (rc=%s)", phase.value, returncode)
            raise _classify_benchy_failure(returncode, stderr_lines, stdout_lines)
        phase = _SubprocessPhase.EXITED
        logger.debug("llama-benchy subprocess phase: %s (rc=%s)", phase.value, returncode)

        output_path = Path(output_file)
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(
                "llama-benchy did not produce JSON output. "
                "Check that the server is running and reachable."
            )

        raw_data = json.loads(output_path.read_text(encoding="utf-8"))
        observed_tg_tokens = {
            cell: sum(tokens) / len(tokens) for cell, tokens in cell_tokens.items() if tokens
        }
        result = parse_json_output(raw_data, observed_tg_tokens=observed_tg_tokens)
        for sample in result.samples:
            sample.error = _invalid_sample_error(
                sample,
                cell_errors.get(_sample_cell_key(sample), []),
            )
        if not result.samples:
            raise RuntimeError(
                "llama-benchy produced no benchmark samples. "
                "Check endpoint authentication and llama-benchy output."
            )
        if not any(sample.pp_tps > 0 or sample.tg_tps > 0 for sample in result.samples):
            raise RuntimeError(
                "llama-benchy produced no usable throughput metrics — "
                "every benchmark request failed.\n"
                f"{_failure_hint(stdout_lines + stderr_lines)}"
            )
        if all(sample.error for sample in result.samples):
            logger.warning(
                "llama-benchy finished with errors on all %d sample(s); returning "
                "flagged samples for caller reporting.",
                len(result.samples),
            )
        return result

    except BaseException:
        if phase not in (_SubprocessPhase.FAILED, _SubprocessPhase.EXITED):
            phase = _SubprocessPhase.FAILED
            logger.debug("llama-benchy subprocess phase: %s", phase.value)
        raise

    finally:
        try:
            await _terminate_proc(proc)
        finally:
            try:
                Path(output_file).unlink(missing_ok=True)
            except Exception:
                logger.debug("Failed to clean up temp file %s", output_file)
