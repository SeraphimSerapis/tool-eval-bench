"""Pluggable benchmark abstraction.

Defines the ``BenchmarkPlugin`` protocol and ``BenchmarkResult`` container
that all benchmark modules (tool-eval, gsm8k, future MMLU, HumanEval, …)
implement.  Shared infrastructure (adapter, storage, reporting) stays in
the existing layers; each plugin owns its own orchestration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from tool_eval_bench.domain.adapters import (
    BackendAdapter,
    ChatCompletionResult,
    MalformedPayload,
    TransportRejection,
    classify_completion_result,
    is_visible_no_content_placeholder,
)
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS

# ---------------------------------------------------------------------------
# Universal result container
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkResult:
    """Universal result container returned by every benchmark plugin.

    Fields
    ------
    plugin_name : str
        Short identifier, e.g. ``"tool-eval"``, ``"gsm8k"``.
    score : float
        Normalised 0–100 score (accuracy %, weighted score, etc.).
    score_label : str
        Human-friendly score string, e.g. ``"78 / 100"`` or ``"82.3 % accuracy"``.
    rating : str
        Star/letter rating derived from *score*.
    details : dict
        Plugin-specific breakdown (category scores, per-topic stats, …).
    item_results : list[dict]
        Per-item results — one entry per question / scenario.
    metadata : dict
        Run metadata (dataset version, few-shot config, …).
    duration_seconds : float
        Wall-clock time for the entire plugin run.
    total_tokens : int
        Aggregate prompt + completion tokens consumed.
    """

    plugin_name: str
    score: float
    score_label: str
    rating: str
    details: dict[str, Any] = field(default_factory=dict)
    item_results: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON / SQLite storage."""
        return {
            "plugin_name": self.plugin_name,
            "score": round(self.score, 2),
            "score_label": self.score_label,
            "rating": self.rating,
            "details": self.details,
            "item_results": self.item_results,
            "metadata": self.metadata,
            "duration_seconds": round(self.duration_seconds, 2),
            "total_tokens": self.total_tokens,
        }


# ---------------------------------------------------------------------------
# Progress callback type
# ---------------------------------------------------------------------------

OnPluginProgress = Callable[[int, int, dict[str, Any]], Awaitable[None]]
"""``(current, total, item_info)`` — called after each item completes."""


# ---------------------------------------------------------------------------
# Adapter result guard
# ---------------------------------------------------------------------------


class TransportRejectedError(RuntimeError):
    """The server rejected the request or sent an unreadable body, so there is no model answer."""


def raise_for_transport_error(result: ChatCompletionResult) -> ChatCompletionResult:
    """Return *result*, or raise when the adapter degraded a failure to a soft result.

    Adapters report a non-retryable HTTP rejection (401, 404, a 400 context
    overflow) as ``content="[server error N] ..."`` with
    ``transport_error_status`` set rather than raising, and a body that is not
    valid JSON as ``content="[malformed response]"`` with ``malformed`` set.
    Grading that text would score the placeholder as an answer, so plugins
    call this inside the ``try`` that already turns request exceptions into
    error rows.
    """
    outcome = classify_completion_result(result)
    if isinstance(outcome, TransportRejection):
        raise TransportRejectedError(
            f"server rejected the request with HTTP {outcome.status}: {outcome.content[:200]}"
        )
    if isinstance(outcome, MalformedPayload):
        raise TransportRejectedError("server returned a response body that is not valid JSON")
    return result


@dataclass(frozen=True, slots=True)
class ParsedThinkOutput:
    """Result of splitting inline ``<think>`` blocks from model text."""

    visible: str
    closed_thoughts: tuple[str, ...]
    has_unclosed_think: bool


# Fold ASCII A-Z only so every index in the folded string matches ``text`` 1:1
# (str.lower() expands characters like U+0130 'İ' -> 'i\u0307', shifting slices).
_ASCII_LOWER_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)
_OPEN_THINK_PREFIX = "<think"
_CLOSE_THINK_TAG = "</think>"


def _join_thoughts(thoughts: tuple[str, ...]) -> str:
    return "\n".join(t for t in thoughts if t.strip())


def _skip_whitespace(text: str, pos: int) -> int:
    text_len = len(text)
    while pos < text_len and text[pos].isspace():
        pos += 1
    return pos


def _match_open_think_at(text: str, lower: str, start: int) -> int | None:
    """Return the index past an opening ``<think...>`` tag at *start*, or ``None``."""
    if not lower.startswith(_OPEN_THINK_PREFIX, start):
        return None
    after = start + len(_OPEN_THINK_PREFIX)
    if after >= len(text):
        return None
    next_ch = text[after]
    if next_ch == ">":
        return after + 1
    if next_ch.isspace():
        gt = text.find(">", after + 1)
        return gt + 1 if gt != -1 else None
    return None


def _find_open_think(
    text: str,
    lower: str,
    start: int,
    *,
    stop_before: int | None = None,
) -> tuple[int, int] | None:
    """Find the first ``<think...>`` tag at or after *start* in linear time.

    When *stop_before* is set, only opening tags whose ``<`` precedes
    *stop_before* are considered.
    """
    text_len = len(text)
    end = None if stop_before is None else stop_before + len(_OPEN_THINK_PREFIX) - 1
    search_from = start
    while True:
        open_idx = lower.find(_OPEN_THINK_PREFIX, search_from, end)
        if open_idx == -1:
            return None
        after = open_idx + len(_OPEN_THINK_PREFIX)
        if after >= text_len:
            return None
        next_ch = text[after]
        if next_ch == ">":
            return (open_idx, after + 1)
        if next_ch.isspace():
            gt = text.find(">", after + 1)
            if gt == -1:
                return None
            return (open_idx, gt + 1)
        search_from = after


def parse_thinking(text: str) -> ParsedThinkOutput:
    """Split *text* into visible content, closed ``<think>`` blocks, and unclosed status.

    Uses ASCII-only case folding and forward ``str.find`` scans so adversarial
    inputs with thousands of unclosed ``<think>`` or ``<think `` prefixes stay
    strictly O(N) while preserving 1:1 slice indices across expanding Unicode
    characters such as ``İ``.
    """
    lower = text.translate(_ASCII_LOWER_TABLE)
    if _OPEN_THINK_PREFIX not in lower and _CLOSE_THINK_TAG not in lower:
        return ParsedThinkOutput(visible=text, closed_thoughts=(), has_unclosed_think=False)

    thoughts: list[str] = []
    pos = 0

    first_close = lower.find(_CLOSE_THINK_TAG)
    has_close = first_close != -1
    if has_close:
        # Chat templates may prefill an opening <think> tag so the model output
        # starts with reasoning terminated by an orphan closing </think>.
        if _find_open_think(text, lower, 0, stop_before=first_close) is None:
            thoughts.append(text[:first_close])
            pos = _skip_whitespace(text, first_close + len(_CLOSE_THINK_TAG))

        # Consume leading closed <think>...</think> blocks together with their
        # surrounding whitespace so visible text starts cleanly.
        while pos < len(text):
            ws_end = _skip_whitespace(text, pos)
            open_end = _match_open_think_at(text, lower, ws_end)
            if open_end is None:
                break
            close_idx = lower.find(_CLOSE_THINK_TAG, open_end)
            if close_idx == -1:
                has_close = False
                break
            thoughts.append(text[open_end:close_idx])
            pos = _skip_whitespace(text, close_idx + len(_CLOSE_THINK_TAG))

    visible_parts: list[str] = []
    cursor = pos
    if has_close:
        search_from = pos
        while True:
            open_span = _find_open_think(text, lower, search_from)
            if open_span is None:
                break
            open_start, open_end = open_span
            close_idx = lower.find(_CLOSE_THINK_TAG, open_end)
            if close_idx == -1:
                break
            visible_parts.append(text[cursor:open_start])
            thoughts.append(text[open_end:close_idx])
            cursor = close_idx + len(_CLOSE_THINK_TAG)
            search_from = cursor

    if cursor == pos:
        cleaned = text[pos:]
        unclosed = _find_open_think(text, lower, pos)
        unclosed_rel = None if unclosed is None else unclosed[0] - pos
    else:
        visible_parts.append(text[cursor:])
        cleaned = "".join(visible_parts)
        cleaned_lower = cleaned.translate(_ASCII_LOWER_TABLE)
        unclosed = _find_open_think(cleaned, cleaned_lower, 0)
        unclosed_rel = None if unclosed is None else unclosed[0]

    if unclosed_rel is not None:
        return ParsedThinkOutput(
            visible=cleaned[:unclosed_rel],
            closed_thoughts=tuple(thoughts),
            has_unclosed_think=True,
        )
    return ParsedThinkOutput(
        visible=cleaned,
        closed_thoughts=tuple(thoughts),
        has_unclosed_think=False,
    )


def strip_thinking(text: str, *, fallback_to_thought: bool = False) -> str | None:
    """Strip inline ``<think>...</think>`` blocks from *text*.

    Some OpenAI-compatible servers leave reasoning traces inline inside
    ``content`` wrapped in ``<think>...</think>`` tags instead of populating a
    separate ``reasoning_content`` field.  Closed blocks are removed so format
    checkers and answer extractors see only the visible answer.

    When *text* contains an unclosed ``<think>`` tag, any non-whitespace prefix
    before it is returned; otherwise an unclosed ``<think>`` returns ``None``
    when ``fallback_to_thought`` is ``False`` and ``""`` when ``True``, never
    the unfinished scratchpad or earlier closed ``<think>`` blocks.  When only
    closed ``<think>...</think>`` blocks are present with no visible text
    outside them, ``fallback_to_thought`` controls whether the completed thought
    text stands in or ``None`` is returned.
    """
    parsed = parse_thinking(text)
    if not parsed.closed_thoughts and not parsed.has_unclosed_think:
        return parsed.visible
    if parsed.visible.strip():
        return parsed.visible.rstrip() if parsed.has_unclosed_think else parsed.visible
    if parsed.has_unclosed_think:
        return None if not fallback_to_thought else ""
    if not fallback_to_thought:
        return None
    return _join_thoughts(parsed.closed_thoughts)


def final_answer_text(result: ChatCompletionResult) -> str | None:
    """Return the text to grade, or ``None`` when the token budget truncated the turn.

    Inline ``<think>...</think>`` blocks are stripped from ``content`` without
    mutating *result*.  Visible non-whitespace text outside ``<think>`` always
    wins, even when ``finish_reason == "length"``.  When no visible text remains
    outside ``<think>``:

    - ``finish_reason == "length"`` returns ``None`` so callers record the item
      as truncated rather than grading unfinished reasoning.
    - An unclosed ``<think>`` block returns ``""`` when generation stopped
      without a separate ``reasoning`` fallback, never the half-written tail or
      earlier closed ``<think>`` blocks.
    - Otherwise completed inline ``<think>...</think>`` text or
      ``result.reasoning`` stands in for models that place their final answer in
      reasoning and stop normally.
    """
    finished = result.finish_reason != "length"
    has_visible_content = bool(
        result.content
        and result.content.strip()
        and not is_visible_no_content_placeholder(result.content)
    )
    if has_visible_content:
        parsed = parse_thinking(result.content)
        if parsed.visible.strip():
            return parsed.visible.rstrip() if parsed.has_unclosed_think else parsed.visible
        if not finished:
            return None
        if not parsed.has_unclosed_think:
            from_thought = _join_thoughts(parsed.closed_thoughts)
            if from_thought:
                return from_thought

    if not finished:
        return None
    if result.reasoning and result.reasoning.strip():
        return strip_thinking(result.reasoning, fallback_to_thought=True) or ""
    return ""


# ---------------------------------------------------------------------------
# Plugin interface
# ---------------------------------------------------------------------------


class BenchmarkPlugin(ABC):
    """Interface that every pluggable benchmark module must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in CLI flags and storage, e.g. ``"gsm8k"``."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """One-line human-readable description for ``--help``."""
        ...

    @abstractmethod
    async def run(
        self,
        adapter: BackendAdapter,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        seed: int | None = None,
        extra_params: dict[str, Any] | None = None,
        on_progress: OnPluginProgress | None = None,
        **kwargs: Any,
    ) -> BenchmarkResult:
        """Execute the benchmark and return a result."""
        ...

    @abstractmethod
    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Return Markdown lines for inclusion in a run report."""
        ...
