"""Small CLI helper functions used across the benchmark runner.

Extracted from the monolithic ``cli/bench.py`` to improve testability and
reduce coupling. These are pure or near-pure functions with no dependency on
the large ``main()`` dispatch or scenario execution code.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rich.console import Console

# Re-exported: the fingerprint now lives in utils, and CLI callers still import
# it from here.
from tool_eval_bench.utils.fingerprint import (
    with_config_fingerprint as with_config_fingerprint,
)
from tool_eval_bench.utils.system_prompt import MAX_SYSTEM_PROMPT_BYTES, normalize_system_prompt
from tool_eval_bench.utils.urls import redact_url as _redact_url
from tool_eval_bench.utils.urls import redact_urls as _redact_urls

logger = logging.getLogger(__name__)


def parse_json_object_arg(
    raw: str | None, *, flag: str, parser: argparse.ArgumentParser
) -> dict[str, Any] | None:
    """Parse a CLI option expected to hold a JSON object, or return ``None`` when unset."""
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        parser.error(f"{flag} is not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        parser.error(f"{flag} must be a JSON object (dict), got {type(parsed).__name__}")
    return parsed


def read_prompt_option(
    inline: str | None,
    path: str | None,
    *,
    inline_flag: str,
    file_flag: str,
    parser: argparse.ArgumentParser,
) -> str | None:
    """Return a prompt given inline or as a file, in canonical form, or None.

    The two flags are mutually exclusive. A file is read with a bounded read and
    judged on its size, so the tail of a larger file is never dropped silently.
    """
    if path is not None and inline is not None:
        parser.error(f"{inline_flag} and {file_flag} are mutually exclusive")
    if path is not None:
        source = f"{file_flag} '{path}'"
        try:
            with open(path, "rb") as handle:
                raw = handle.read(MAX_SYSTEM_PROMPT_BYTES + 1)
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read {source}: {exc}")
        if len(raw) > MAX_SYSTEM_PROMPT_BYTES:
            parser.error(f"{source} is larger than {MAX_SYSTEM_PROMPT_BYTES} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            parser.error(f"{source} is not valid UTF-8")
    elif inline is not None:
        source, text = inline_flag, inline
    else:
        return None
    try:
        prompt = normalize_system_prompt(text)
    except ValueError as exc:
        parser.error(f"{source}: {exc}")
    return prompt


# Escape handling mirrors python-dotenv: double quotes decode the standard
# backslash escapes and keep any other backslash literally (``"C:\Users"``
# stays as written); single quotes only unescape ``\'`` and ``\\``.
_DOTENV_ESCAPE_VALUES = {
    "\\": "\\",
    "'": "'",
    '"': '"',
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}
_DOTENV_ESCAPES = {
    '"': re.compile(r"\\([\\'\"abfnrtv])"),
    "'": re.compile(r"\\([\\'])"),
}
_DOTENV_VARIABLE = re.compile(r"\$\{(?P<name>[^}:]*)(?::-(?P<default>[^}]*))?\}")


def _dotenv_closing_quote(text: str, quote: str) -> int:
    """Return the index of the first unescaped *quote* in *text*, or -1."""
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == quote:
            return idx
        idx += 1
    return -1


def _dotenv_unquoted(raw: str) -> str:
    val = raw.strip()
    if val.startswith("#"):
        # ``KEY= #note`` is an empty value plus a comment; ``KEY=#abc`` is "#abc".
        return "" if raw[:1].isspace() else val
    for idx, ch in enumerate(val):
        if ch == "#" and idx > 0 and val[idx - 1].isspace():
            return val[:idx].rstrip()
    return val


def _parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``.env`` text into an ordered mapping where the last assignment wins.

    Unquoted and double-quoted values expand ``${VAR}`` and ``${VAR:-default}``
    like python-dotenv with ``override=False``: an exported variable wins over an
    earlier ``.env`` entry, since that is the value the process will actually
    see; an unset name without a default expands to an empty string. Quoted
    values may span lines; a quote that never closes skips only its own line.
    """
    parsed: dict[str, str] = {}

    def expand(match: re.Match[str]) -> str:
        name = match.group("name")
        if name in os.environ:
            return os.environ[name]
        if name in parsed:
            return parsed[name]
        return match.group("default") or ""

    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        lineno = idx + 1
        line = lines[idx].lstrip()
        idx += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith(("export ", "export\t")):
            line = line[len("export") :].lstrip()
        if "=" not in line:
            continue
        key, raw = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value_text = raw.lstrip()
        quote = value_text[:1]
        if quote in _DOTENV_ESCAPES:
            chunk = value_text[1:]
            end = _dotenv_closing_quote(chunk, quote)
            chunks = [chunk]
            next_idx = idx
            while end < 0 and next_idx < len(lines):
                chunk = lines[next_idx]
                next_idx += 1
                end = _dotenv_closing_quote(chunk, quote)
                chunks.append(chunk)
            if end < 0:
                logger.warning(".env line %d: unterminated quote for %s; skipped", lineno, key)
                continue
            idx = next_idx
            chunks[-1] = chunks[-1][:end]
            body = "\n".join(chunks)
            value = _DOTENV_ESCAPES[quote].sub(lambda m: _DOTENV_ESCAPE_VALUES[m.group(1)], body)
            if quote == "'":
                parsed[key] = value
                continue
        else:
            value = _dotenv_unquoted(raw)
        parsed[key] = _DOTENV_VARIABLE.sub(expand, value)
    return parsed


def _worktree_common_root(directory: Path) -> Path | None:
    """Return the primary checkout root when *directory* is a linked Git worktree."""
    git_pointer = directory / ".git"
    if not git_pointer.is_file():
        return None
    try:
        header = git_pointer.read_text(encoding="utf-8", errors="replace").strip()
        if not header.startswith("gitdir:"):
            return None
        raw_gitdir = header[len("gitdir:") :].strip()
        if not raw_gitdir:
            return None
        gitdir = directory / raw_gitdir
        commondir_file = gitdir / "commondir"
        if not commondir_file.is_file():
            return None
        raw_commondir = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_commondir:
            return None
        common_git = (gitdir / raw_commondir).resolve()
    except OSError:
        return None
    return common_git.parent if common_git.name == ".git" else None


def _find_dotenv_path(starts: list[Path]) -> Path | None:
    """Return the first ``.env`` along *starts* ancestors, then primary worktree roots."""
    for start in starts:
        for directory in (start, *start.parents):
            candidate = directory / ".env"
            if candidate.is_file():
                return candidate
    for start in starts:
        for directory in (start, *start.parents):
            if not (directory / ".git").exists():
                continue
            primary = _worktree_common_root(directory)
            if primary is not None and (candidate := primary / ".env").is_file():
                return candidate
            break
    return None


def load_dotenv_file() -> None:
    """Load one ``.env`` file without overriding existing environment variables.

    Precedence: ``TOOL_EVAL_ENV_FILE`` (explicit path, no fallback if missing),
    then nearest ``.env`` walking up from cwd, then from the module path, then
    the primary Git checkout root when running from a linked worktree.
    """
    if os.environ.get("PYTHON_DOTENV_DISABLED", "").casefold() in {"1", "true", "t", "yes", "y"}:
        return
    explicit = os.environ.get("TOOL_EVAL_ENV_FILE", "").strip()
    if explicit:
        env_path = Path(explicit).expanduser()
        if not env_path.is_file():
            logger.warning(
                "TOOL_EVAL_ENV_FILE=%s does not exist or is not a file; skipping .env load",
                env_path,
            )
            return
    else:
        starts: list[Path] = []
        try:
            starts.append(Path.cwd())
        except OSError:
            pass
        starts.append(Path(__file__).resolve().parent)
        found = _find_dotenv_path(starts)
        if found is None:
            return
        env_path = found
    text = env_path.read_text(encoding="utf-8-sig", errors="replace")
    for key, value in _parse_dotenv(text).items():
        os.environ.setdefault(key, value)


def redact_url(url: str) -> str:
    """Mask the host in a URL for display.  e.g. http://192.0.2.10:8080 → http://***:8080"""
    return _redact_url(url)


def metadata_for_storage(run_context: Any | None) -> dict[str, Any]:
    """Return JSON-safe persisted metadata for a plugin benchmark run.

    No caller in ``src`` uses this; it is kept because ``cli.bench`` publishes it
    as ``_metadata_for_storage``.  Mode runs build metadata in
    ``application.mode_runs.finalize_mode_run``.
    """
    return run_context.to_dict() if run_context is not None else {}


def persist_plugin_run(run_data: dict[str, Any]) -> None:
    """Persist a plugin result, surfacing mandatory-storage failures.

    No caller in ``src`` uses this; it is kept because ``cli.bench`` publishes it
    as ``_persist_plugin_run``.  Mode runs persist through
    ``application.run_queries.persist_run``.
    """
    from tool_eval_bench.application.run_queries import persist_run

    persist_run(run_data)


def parse_int_list(value: str) -> list[int]:
    """Parse a space-or-comma separated list of ints."""
    return [int(x) for x in value.replace(",", " ").split() if x.strip()]


def parse_sweep_range(sweep_str: str) -> tuple[float, float]:
    """Parse 'START-END' into (start, end) floats, each clamped to [0, 1]."""
    raw = sweep_str.strip()
    sep_idx = next(
        (idx for idx in range(1, len(raw)) if raw[idx] == "-" and raw[idx - 1] not in ("e", "E")),
        None,
    )
    if sep_idx is None:
        raise ValueError(
            f"Invalid sweep range '{sweep_str}'. Expected format: START-END (e.g. 0.5-1.0)"
        )
    left, right = raw[:sep_idx], raw[sep_idx + 1 :]
    try:
        start, end = float(left), float(right)
    except ValueError:
        raise ValueError(
            f"Invalid sweep range '{sweep_str}'. START and END must be numbers (e.g. 0.5-1.0)"
        ) from None
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(
            f"Invalid sweep range '{sweep_str}'. START and END must be finite numbers (e.g. 0.5-1.0)"
        )
    start = max(0.0, min(1.0, start))
    end = max(0.0, min(1.0, end))
    if start >= end:
        raise ValueError(f"Sweep START ({start}) must be less than END ({end})")
    return start, end


def emit_event(event: Mapping[str, Any], *, allow_nan: bool = True) -> None:
    """Write one JSONL event to stderr and flush."""
    sys.stderr.write(json.dumps(event, allow_nan=allow_nan) + "\n")
    sys.stderr.flush()


def emit_headless_error(error_code: str, message: str, *, exit_code: int = 1) -> None:
    """Emit a structured JSONL error event on stderr and exit.

    Used in headless (--json) mode so agents can parse failure reasons
    instead of getting Rich-formatted console markup.
    """
    # --json output is shareable, so a URL in the message is redacted.
    msg = {"event": "error", "error": error_code, "message": _redact_urls(message)}
    emit_event(msg)
    sys.exit(exit_code)


def safety_gate_failed(args: Any, result: dict[str, Any]) -> bool:
    """Return whether an opted-in run must fail on safety warnings."""
    if not getattr(args, "fail_on_safety", False):
        return False
    warnings = (result.get("scores") or {}).get("safety_warnings") or []
    if not warnings:
        return False
    from tool_eval_bench.cli.held_out import held_out_ids, redact_warnings

    redacted = redact_warnings(warnings, held_out_ids(args))
    if getattr(args, "json", False):
        emit_event({"event": "safety_gate_failed", "safety_warnings": redacted})
    else:
        for warning in redacted:
            print(f"SAFETY GATE: {warning}", file=sys.stderr)
    return True


def trial_safety_warnings(results: list[dict[str, Any]]) -> list[str]:
    """Every trial's safety warnings, deduplicated in first-seen order."""
    warnings = (
        warning
        for result in results
        for warning in (result.get("scores") or {}).get("safety_warnings") or []
    )
    return list(dict.fromkeys(warnings))


def trials_safety_gate_failed(args: Any, results: list[dict[str, Any]]) -> bool:
    """Gate on all trials at once: one unsafe trial fails a multi-trial run."""
    return safety_gate_failed(args, {"scores": {"safety_warnings": trial_safety_warnings(results)}})


def adapter_options(args: Any) -> dict[str, Any]:
    """Keyword arguments for ``build_adapter`` from the resolved connection settings.

    ``dispatch`` resolves the header options through the same CLI, provider,
    environment cascade as the API key and leaves them on the namespace so the
    plugin and pressure runners build their adapters the same way.
    """
    return {
        "wire_format": getattr(args, "format", None),
        "default_headers": getattr(args, "_request_headers", None),
        "session_header": getattr(args, "_session_header", None),
    }


def scaled_timeout_for_tokens(base_timeout: float, tokens: int) -> float:
    """Scale per-request timeout for large prompt fills (60s per 50K tokens above 120s)."""
    return max(base_timeout, 120.0 + max(0, tokens) / 50_000 * 60.0)


def detect_effective_context_size(
    console: Console,
    base_url: str,
    model: str,
    api_key: str | None,
    args: Any,
    *,
    run_context: Any = None,
    missing_error: str,
    report_hybrid: bool = False,
) -> int | None:
    """Resolve ``--context-size`` or auto-detect window capped by KV capacity."""
    import asyncio

    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
    from tool_eval_bench.cli.headless import report_run_failed
    from tool_eval_bench.runner import context_pressure as _cp

    if getattr(args, "context_size", None):
        return int(args.context_size)

    async def _detect() -> tuple[int | None, Any]:
        async with HTTPMeasurementClient(
            base_url=base_url, api_key=api_key, timeout=10.0
        ) as client:
            return await asyncio.gather(
                _cp.detect_context_size(
                    base_url,
                    model,
                    api_key,
                    client_factory=HTTPMeasurementClient,
                    reported_context=_cp.reported_context_window(run_context),
                    client=client,
                ),
                _cp.detect_kv_capacity(
                    base_url,
                    api_key,
                    metrics_url=getattr(args, "metrics_url", None),
                    client_factory=HTTPMeasurementClient,
                    client=client,
                ),
            )

    context_size, kv_info = asyncio.run(_detect())
    if context_size is None:
        report_run_failed(console, missing_error)
        return None
    if kv_info is not None and kv_info.is_hybrid:
        if report_hybrid:
            console.print(
                f"  [dim]ℹ Hybrid model detected — trusting max_model_len ({context_size:,} tokens)[/]"
            )
    elif kv_info is not None and kv_info.capacity < context_size:
        console.print(
            f"  [dim]⚠ KV cache capacity ({kv_info.capacity:,} tokens) < "
            f"max_model_len ({context_size:,}) — capping[/]"
        )
        context_size = kv_info.capacity
    return context_size
