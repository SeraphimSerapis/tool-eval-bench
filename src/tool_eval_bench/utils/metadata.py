"""Run metadata collection for benchmark context (issue #6).

Builds a RunContext with three tiers of metadata:
  1. Local environment (always available)
  2. CLI parameters (passed in by caller)
  3. Inference engine probe (best-effort, HTTP calls with tight timeouts)
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import socket
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import httpx

from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    BenchmarkConfig,
    RunContext,
    default_max_tokens,
)
from tool_eval_bench.domain.rubric import (
    EVAL_RUBRIC_VERSION,
    LOCALE_VERSION,
    NOISE_VERSION,
)
from tool_eval_bench.utils import engine_probe as _engine_probe

# Compatibility aliases for callers and tests that import these names from
# here. They are plain aliases: patching one on this module does not change
# what ``engine_probe`` or ``quantization`` call internally, so patch those
# modules instead. Only ``httpx`` is shared state, being the module object.
from tool_eval_bench.utils.engine_probe import (
    ProbeOutcomeCache,
    _declared,
    backend_from_models,
    backend_from_response,
    detect_backend_from_metrics,
)
from tool_eval_bench.utils.quantization import (
    _LLAMACPP_FTYPES,
    _guess_quantization,
    _llamacpp_quantization,
)
from tool_eval_bench.utils.urls import redact_url as _redact

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT = 5  # seconds — tight timeout for engine probes

__all__ = [
    "ProbeOutcomeCache",
    "_GIT_REPOSITORY_ENV_VARS",
    "_LLAMACPP_FTYPES",
    "_PROBE_TIMEOUT",
    "_ProbeSession",
    "_declared",
    "_git_env_without_repository",
    "_git_sha",
    "_guess_quantization",
    "_is_project_checkout",
    "_llamacpp_quantization",
    "_probe_engine",
    "_probe_get",
    "_probe_litellm",
    "_probe_models",
    "_probe_props",
    "_probe_vllm_version",
    "backend_from_models",
    "backend_from_response",
    "collect_run_context",
    "collect_run_metadata",
    "detect_backend_from_metrics",
    "httpx",
    "probe_backend_hint",
]

# Git exports repository-local variables while hooks run. Those variables
# override both the subprocess working directory and ``git -C``, so inheriting
# them can make a nested ``git init`` mutate this checkout or make provenance
# resolve against the hook's repository instead of the installed package.
_GIT_REPOSITORY_ENV_VARS = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
)


def _git_env_without_repository() -> dict[str, str]:
    """Return the process environment without an inherited Git repository."""
    env = os.environ.copy()
    for name in _GIT_REPOSITORY_ENV_VARS:
        env.pop(name, None)
    return env


def _git_sha() -> str | None:
    """Return the commit of *this package's* checkout, or None.

    Anchored to this file's directory so running inside another repo's CWD or
    installing into a foreign project's venv never borrows an unrelated SHA.
    """
    package_root = Path(__file__).resolve().parent.parent
    # <checkout>/src/tool_eval_bench -> <checkout>
    source_root = package_root.parent.parent

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.check_output(  # noqa: S603 — args are module constants
                ["git", "-C", str(package_root), *args],
                stderr=subprocess.DEVNULL,
                env=_git_env_without_repository(),
                timeout=5,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        return out.decode().strip()

    if _git("rev-parse", "--is-inside-work-tree") != "true":
        logger.debug("Package at %s is not a git checkout", package_root)
        return None
    toplevel = _git("rev-parse", "--show-toplevel")
    if not toplevel or not _is_project_checkout(Path(toplevel), source_root):
        logger.debug("Package at %s is not tracked by its own checkout", package_root)
        return None
    sha = _git("rev-parse", "--short", "HEAD")
    if not sha:
        return None
    if _git("status", "--porcelain"):
        return f"{sha}-dirty"
    return sha


def _is_project_checkout(toplevel: Path, source_root: Path) -> bool:
    """Return whether *toplevel* is *source_root* and holds this project's pyproject."""
    try:
        if not os.path.samefile(toplevel, source_root):
            return False
        project = tomllib.loads((source_root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False
    table = project.get("project")
    return isinstance(table, dict) and table.get("name") == "tool-eval-bench"


def _tool_version() -> str:
    from tool_eval_bench import __version__

    return __version__


class _ProbeSession(_engine_probe._ProbeSession):
    """Compat wrapper binding ``metadata._PROBE_TIMEOUT`` and ``metadata.logger``."""

    def __init__(
        self,
        client: Any,
        purpose: str = "metadata",
        *,
        timeout: float | None = None,
        log: logging.Logger | None = None,
        cache: ProbeOutcomeCache | None = None,
    ) -> None:
        super().__init__(
            client,
            purpose,
            timeout=_PROBE_TIMEOUT if timeout is None else timeout,
            log=logger if log is None else log,
            cache=cache,
        )


async def _probe_get(
    session: _engine_probe._ProbeSession, url: str, *, headers: dict[str, str], what: str
) -> httpx.Response | None:
    return await _engine_probe._probe_get(session, url, headers=headers, what=what)


async def _probe_models(
    base_url: str,
    api_key: str | None,
    *,
    model: str | None = None,
    session: _engine_probe._ProbeSession | None = None,
) -> dict[str, Any]:
    return await _engine_probe._probe_models(
        base_url,
        api_key,
        model=model,
        session=session,
        timeout=_PROBE_TIMEOUT,
        log=logger,
    )


async def _probe_vllm_version(
    base_url: str,
    api_key: str | None,
    *,
    session: _engine_probe._ProbeSession | None = None,
) -> dict[str, Any]:
    return await _engine_probe._probe_vllm_version(
        base_url, api_key, session=session, timeout=_PROBE_TIMEOUT, log=logger
    )


async def _probe_props(
    base_url: str,
    api_key: str | None = None,
    *,
    session: _engine_probe._ProbeSession | None = None,
) -> dict[str, Any]:
    return await _engine_probe._probe_props(
        base_url, api_key, session=session, timeout=_PROBE_TIMEOUT, log=logger
    )


async def _probe_litellm(
    base_url: str,
    api_key: str | None,
    *,
    session: _engine_probe._ProbeSession | None = None,
) -> dict[str, Any]:
    return await _engine_probe._probe_litellm(
        base_url, api_key, session=session, timeout=_PROBE_TIMEOUT, log=logger
    )


async def probe_backend_hint(
    base_url: str,
    api_key: str | None = None,
    *,
    probe_cache: ProbeOutcomeCache | None = None,
) -> tuple[str, str] | None:
    return await _engine_probe.probe_backend_hint(
        base_url, api_key, timeout=_PROBE_TIMEOUT, log=logger, probe_cache=probe_cache
    )


async def _probe_engine(
    base_url: str,
    api_key: str | None,
    backend: str,
    *,
    model: str | None = None,
    probe_cache: ProbeOutcomeCache | None = None,
) -> dict[str, Any]:
    return await _engine_probe._probe_engine(
        base_url,
        api_key,
        backend,
        model=model,
        timeout=_PROBE_TIMEOUT,
        log=logger,
        probe_cache=probe_cache,
    )


async def collect_run_context(
    *,
    model: str,
    backend: str,
    base_url: str,
    api_key: str | None = None,
    # Tier 2 — CLI parameters (caller fills these)
    temperature: float = 0.0,
    max_turns: int = 8,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    seed: int | None = None,
    scenario_selector: str = "all",
    trials: int = 1,
    parallel: int = 1,
    error_rate: float = 0.0,
    thinking_enabled: bool = True,
    extra_params: dict[str, Any] | None = None,
    context_pressure: float | None = None,
    system_prompt: str | None = None,
    label: str | None = None,
    redact_url: bool = True,
    probe_engine: bool = True,
    probe_cache: ProbeOutcomeCache | None = None,
) -> RunContext:
    """Build a RunContext by combining local env, CLI params, and engine probes."""
    display_url = _redact(base_url) if redact_url else base_url

    async def _run_engine_probe() -> dict[str, Any]:
        if not probe_engine:
            return {}
        try:
            return await _probe_engine(
                base_url, api_key, backend, model=model, probe_cache=probe_cache
            )
        except Exception as exc:
            logger.warning("Engine probe failed: %s", exc)
            return {}

    engine_info, git_sha = await asyncio.gather(
        _run_engine_probe(),
        asyncio.to_thread(_git_sha),
    )

    return RunContext(
        # Tier 1
        tool_version=_tool_version(),
        git_sha=git_sha,
        hostname=socket.gethostname(),
        platform_info=platform.platform(),
        python_version=platform.python_version(),
        # Tier 2
        model=model,
        backend=backend,
        base_url=display_url,
        temperature=temperature,
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        seed=seed,
        scenario_selector=scenario_selector,
        trials=trials,
        parallel=parallel,
        error_rate=error_rate,
        thinking_enabled=thinking_enabled,
        max_tokens=default_max_tokens(extra_params),
        extra_params=extra_params,
        context_pressure=context_pressure,
        system_prompt=system_prompt,
        label=label,
        # Tier 3
        server_model_id=engine_info.get("server_model_id"),
        server_model_root=engine_info.get("server_model_root"),
        engine_name=engine_info.get("engine_name"),
        engine_version=engine_info.get("engine_version"),
        max_model_len=engine_info.get("max_model_len"),
        quantization=engine_info.get("quantization"),
        gpu_count=engine_info.get("gpu_count"),
        slot_count=engine_info.get("slot_count"),
        spec_decoding=engine_info.get("spec_decoding"),
        # Rubric provenance versions
        eval_rubric_version=EVAL_RUBRIC_VERSION,
        locale_version=LOCALE_VERSION,
        noise_version=NOISE_VERSION,
    )


async def collect_run_metadata(config: BenchmarkConfig) -> dict[str, Any]:
    """Collect run metadata (legacy interface).

    New code should use collect_run_context() instead.
    """
    return {
        "git_sha": await asyncio.to_thread(_git_sha),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "config": {
            "model": config.model,
            "backend": config.backend,
            "base_url": _redact(config.base_url),
        },
        "backend_probe": await _probe_models(config.base_url, config.api_key, model=config.model),
    }
