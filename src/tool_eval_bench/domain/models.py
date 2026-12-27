"""Core configuration model for benchmark runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, TypedDict

# Single source of truth for the per-request timeout default.  60s was too tight
# for reasoning-heavy scenarios on modest hardware, which surfaced as timeouts
# scored as model failures.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120.0

# Per-turn generation ceiling. On OpenAI-compatible reasoning endpoints the
# thinking tokens count against max_tokens, and DeepSeek V4.1 Flash lost three
# scenarios to turns where roughly 4,500 tokens of reasoning hit the old 4096
# cap before any answer. Thinking gets four times the room; --no-think keeps
# the tighter cap so a rambling model cannot pad its turn. An explicit
# ``max_tokens`` in --backend-kwargs still wins in the adapter.
MAX_TOKENS_THINKING = 16384
MAX_TOKENS_NO_THINK = 4096


@dataclass(frozen=True, slots=True)
class ThinkingDisabled:
    """Thinking/reasoning is explicitly disabled in request ``extra_params``."""

    label: str = "off"


@dataclass(frozen=True, slots=True)
class ThinkingEnabled:
    """Thinking/reasoning is enabled, with an optional explicit effort label."""

    level: str | None = None


ThinkingConfig = ThinkingDisabled | ThinkingEnabled


def resolve_thinking_config(extra_params: Mapping[str, Any] | None) -> ThinkingConfig:
    """Resolve canonical thinking/effort state from request ``extra_params``.

    Explicit off/none/disabled settings always take precedence so
    :func:`thinking_enabled_for` and ``domain.effort.extract_effort_label``
    stay consistent. Nested ``chat_template_kwargs.reasoning_effort`` strings
    keep their ``(chat_template_kwargs)`` suffix in the resolved label.
    """
    params = extra_params or {}
    kwargs = params.get("chat_template_kwargs")
    if isinstance(kwargs, Mapping):
        if kwargs.get("enable_thinking") is False or kwargs.get("thinking") is False:
            return ThinkingDisabled()
        tpl_effort = kwargs.get("reasoning_effort")
        if isinstance(tpl_effort, str) and tpl_effort.strip().lower() in ("off", "none"):
            return ThinkingDisabled(label=f"{tpl_effort.strip().lower()} (chat_template_kwargs)")
    top_effort = params.get("reasoning_effort")
    if isinstance(top_effort, str) and top_effort.strip().lower() in ("off", "none"):
        return ThinkingDisabled(label=top_effort.strip().lower())
    thinking = params.get("thinking")
    if thinking is False:
        return ThinkingDisabled()
    if (
        isinstance(thinking, Mapping)
        and str(thinking.get("type", "")).strip().lower() == "disabled"
    ):
        return ThinkingDisabled()
    thinking_cfg = params.get("thinkingConfig")
    if (
        isinstance(thinking_cfg, Mapping)
        and not isinstance(thinking_cfg.get("thinkingBudget"), bool)
        and thinking_cfg.get("thinkingBudget") == 0
    ):
        return ThinkingDisabled()

    if isinstance(top_effort, str) and top_effort.strip():
        return ThinkingEnabled(level=top_effort.strip().lower())
    if isinstance(kwargs, Mapping):
        nested = kwargs.get("reasoning_effort")
        if isinstance(nested, str) and nested.strip():
            return ThinkingEnabled(level=f"{nested.strip().lower()} (chat_template_kwargs)")
    out_cfg = params.get("output_config")
    if isinstance(out_cfg, Mapping):
        effort = out_cfg.get("effort")
        if isinstance(effort, str) and effort.strip():
            return ThinkingEnabled(level=effort.strip().lower())
    if isinstance(thinking_cfg, Mapping):
        level = thinking_cfg.get("thinkingLevel")
        if isinstance(level, str) and level.strip():
            return ThinkingEnabled(level=level.strip().lower())
    return ThinkingEnabled(level=None)


def thinking_enabled_for(extra_params: Mapping[str, Any] | None) -> bool:
    """Whether the request asks the model to think, from the run's extra params."""
    return isinstance(resolve_thinking_config(extra_params), ThinkingEnabled)


def default_max_tokens(extra_params: Mapping[str, Any] | None) -> int:
    """The per-turn ceiling a run sends unless --backend-kwargs overrides it."""
    explicit = (extra_params or {}).get("max_tokens") or (extra_params or {}).get(
        "max_completion_tokens"
    )
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
        return explicit
    return MAX_TOKENS_THINKING if thinking_enabled_for(extra_params) else MAX_TOKENS_NO_THINK


# A run's lifecycle vocabulary.  Storage persists these, the service writes
# them, and the CLI reads them to tell a resumable run from a broken one, so
# they belong to no single layer.
RUN_STATUS_RUNNING = "running"
RUN_STATUS_INTERRUPTED = "interrupted"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_FAILED = "failed"


class RunStatus(StrEnum):
    """Persisted lifecycle statuses allowed in ``scenario_runs.status``."""

    RUNNING = RUN_STATUS_RUNNING
    COMPLETED = RUN_STATUS_COMPLETED
    INTERRUPTED = RUN_STATUS_INTERRUPTED
    FAILED = RUN_STATUS_FAILED


VALID_RUN_STATUSES: frozenset[str] = frozenset(status.value for status in RunStatus)
# Alphabetical order matches the persisted CLI schema snapshot and web UI filter.
RUN_STATUSES: tuple[str, ...] = tuple(sorted(VALID_RUN_STATUSES))


@dataclass(slots=True)
class BenchmarkConfig:
    """Server connection and run configuration."""

    model: str
    backend: str
    base_url: str
    api_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("api_key", None)  # never persist credentials
        return d


@dataclass(slots=True)
class RunContext:
    """Full execution context for a benchmark run (issue #6).

    Three tiers of metadata:
      Tier 1 — Always available (local environment)
      Tier 2 — CLI parameters (explicit user choices)
      Tier 3 — Inference engine probe (best-effort, may be None)
    """

    # -- Tier 1: local environment (always available) --
    tool_version: str
    git_sha: str | None
    hostname: str
    platform_info: str
    python_version: str

    # -- Tier 2: CLI parameters --
    model: str
    backend: str
    base_url: str  # redacted for reports
    temperature: float = 0.0
    max_turns: int = 8
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    seed: int | None = None
    scenario_selector: str = "all"  # "all (69)" / "short (15)" / "TC-01,TC-07"
    trials: int = 1
    parallel: int = 1
    error_rate: float = 0.0
    thinking_enabled: bool = True
    extra_params: dict[str, Any] | None = None
    context_pressure: float | None = None
    # Free-form user-supplied annotation recorded on every artifact a run
    # generates (issued via --label). Deliberately not part of any
    # config fingerprint: a label never makes identical runs incomparable.
    label: str | None = None

    # -- Tier 3: inference engine (best-effort) --
    server_model_id: str | None = None
    server_model_root: str | None = None
    engine_name: str | None = None  # "vLLM" / "llama.cpp" / "LiteLLM"
    engine_version: str | None = None  # e.g. "0.8.5"
    max_model_len: int | None = None
    quantization: str | None = None
    gpu_count: int | None = None
    spec_decoding: str | None = None
    slot_count: int | None = None
    # The per-turn generation ceiling the run sent. Reports print it so a run
    # made under the old fixed 4096 is not compared silently with one that had
    # four times the room to think.
    max_tokens: int | None = None
    # Custom system prompt replacing the built-in one (--system-prompt).
    # Part of the config fingerprint via the persisted run config. Kept last:
    # positional RunContext construction (tests, callers) predates this field.
    system_prompt: str | None = None
    # Opaque id shared by every run one CLI invocation stores, so ``card`` can
    # group perf, plugin, and scored rows. Never part of a fingerprint and
    # never rendered in shareable reports. Last for the same positional
    # construction reason as ``system_prompt``.
    session_id: str | None = None
    # Explicit rubric, locale, and noise versions recorded on new runs so
    # leaderboard cohorts stay stable across unrelated commits while splitting
    # whenever scoring semantics change. Kept last to preserve positional
    # RunContext construction.
    eval_rubric_version: str | None = None
    locale_version: str | None = None
    noise_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict for metadata_json storage."""
        d = asdict(self)
        # Strip None values to keep the blob compact
        return {k: v for k, v in d.items() if v is not None}


class ChatMessage(TypedDict, total=False):
    """Structured representation of a message in a conversation loop."""

    role: str
    content: str | None
    tool_calls: list[dict[str, Any]] | None
    tool_call_id: str | None
    name: str | None
    # OpenAI-compatible reasoning extension replayed for DeepSeek turns using tools.
    reasoning_content: str | None
    # Provider-specific message metadata (for example Gemini thought
    # signatures carried in ``extra_content``).
    extra_content: dict[str, Any] | None
