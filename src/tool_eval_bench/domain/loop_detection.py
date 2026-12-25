"""Detect degenerate repetition loops in model output and reasoning.

When a model gets trapped in a repetition cycle (repeating a sentence or
emitting a long run of identical characters/whitespace until ``max_tokens``),
reporting ``reasoning_truncated`` misleads operators into raising token limits.
This stdlib-only module identifies those loops deterministically while avoiding
false positives on structured JSON, Markdown tables, code blocks, and long
valid reasoning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

NGRAM_SIZE = 20
NGRAM_REPEAT_THRESHOLD = 3
# Multi-word phrases with at least this many unique tokens cannot match simple
# numeric matrices or repeated table cells, so overlapping starts count.
_DIVERSE_NGRAM_UNIQUE_TOKENS = 3

CHAR_RUN_THRESHOLD = 120
RULE_CHAR_RUN_THRESHOLD = 200
SHORT_PATTERN_REPEAT_THRESHOLD = 40

# Characters commonly used for Markdown horizontal rules, table dividers, and
# ASCII section banners in code blocks.
_RULE_CHARS: frozenset[str] = frozenset("-=_~*")
_TABLE_RULE_CHARS: frozenset[str] = frozenset("-=_~*|: ")

_SINGLE_CHAR_RUN_RE = re.compile(rf"(.)\1{{{CHAR_RUN_THRESHOLD - 1},}}", re.DOTALL)
_SHORT_PATTERN_RE = re.compile(rf"(.{{2,4}})\1{{{SHORT_PATTERN_REPEAT_THRESHOLD - 1},}}", re.DOTALL)


class LoopKind(StrEnum):
    """Kind of degenerate repetition loop detected in generated text."""

    NGRAM_REPETITION = "ngram_repetition"
    CHAR_RUN = "char_run"


_VALID_LOOP_KINDS: frozenset[str] = frozenset(kind.value for kind in LoopKind)


class _GramState(NamedTuple):
    """Running occurrence count and end word index for an observed n-gram."""

    occurrences: int
    last_end: int


@dataclass(frozen=True)
class LoopDetectionResult:
    """Outcome of checking text for a degenerate repetition loop."""

    detected: bool
    kind: LoopKind | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if not self.detected and self.kind is not None:
            raise ValueError(f"LoopDetectionResult(detected=False) forbids kind={self.kind!r}")
        if self.detected and self.kind is None:
            raise ValueError("LoopDetectionResult(detected=True) requires a kind")
        if self.kind is not None and self.kind not in _VALID_LOOP_KINDS:
            raise ValueError(
                f"LoopDetectionResult.kind must be one of {sorted(_VALID_LOOP_KINDS)}, got {self.kind!r}"
            )


def NoLoop(detail: str = "") -> LoopDetectionResult:
    """Construct a negative :class:`LoopDetectionResult` preserving exact dataclass equality."""
    return LoopDetectionResult(detected=False, detail=detail)


def LoopDetected(kind: LoopKind, detail: str = "") -> LoopDetectionResult:
    """Construct a positive :class:`LoopDetectionResult` with a required :class:`LoopKind`."""
    return LoopDetectionResult(detected=True, kind=kind, detail=detail)


def _detect_ngram_repetition(text: str) -> LoopDetectionResult | None:
    """Detect any 20-word whitespace-tokenized n-gram repeated >= 3 times."""
    words = text.split()
    if len(words) < NGRAM_SIZE + NGRAM_REPEAT_THRESHOLD - 1:
        return None

    has_alnum = [any(ch.isalnum() for ch in word) for word in words]
    window_alnum = sum(has_alnum[:NGRAM_SIZE])

    seen: dict[tuple[str, ...], _GramState] = {}
    limit = len(words) - NGRAM_SIZE + 1

    for idx in range(limit):
        if idx > 0:
            if has_alnum[idx - 1]:
                window_alnum -= 1
            if has_alnum[idx + NGRAM_SIZE - 1]:
                window_alnum += 1
        if window_alnum == 0:
            # Skip pure-punctuation spans such as wide Markdown table separators.
            continue

        gram = tuple(words[idx : idx + NGRAM_SIZE])
        entry = seen.get(gram)
        if entry is None:
            seen[gram] = _GramState(occurrences=1, last_end=idx + NGRAM_SIZE)
            continue

        occurrences, last_end = entry.occurrences, entry.last_end
        # Low-diversity spans (e.g. "0 0 0..." or "| N/A | N/A |...") require
        # non-overlapping occurrences so matrices and tables do not false-positive.
        if len(set(gram)) < _DIVERSE_NGRAM_UNIQUE_TOKENS and idx < last_end:
            continue

        occurrences += 1
        if occurrences >= NGRAM_REPEAT_THRESHOLD:
            excerpt = " ".join(gram[:6])
            return LoopDetected(
                LoopKind.NGRAM_REPETITION,
                detail=(
                    f"{NGRAM_SIZE}-word sequence repeated {occurrences}+ times "
                    f'(starting with "{excerpt}...")'
                ),
            )
        seen[gram] = _GramState(occurrences=occurrences, last_end=idx + NGRAM_SIZE)

    return None


def _detect_char_run(text: str) -> LoopDetectionResult | None:
    """Detect degenerate identical-character runs or short repeating char patterns."""
    if len(text) < SHORT_PATTERN_REPEAT_THRESHOLD * 2:
        return None

    for match in _SINGLE_CHAR_RUN_RE.finditer(text):
        ch = match.group(1)
        run_len = match.end() - match.start()
        threshold = RULE_CHAR_RUN_THRESHOLD if ch in _RULE_CHARS else CHAR_RUN_THRESHOLD
        if run_len >= threshold:
            return LoopDetected(
                LoopKind.CHAR_RUN,
                detail=f"Character {ch!r} repeated {run_len} times consecutively",
            )

    for match in _SHORT_PATTERN_RE.finditer(text):
        unit = match.group(1)
        if len(set(unit)) == 1:
            # Single-character runs are governed by the 120/200 thresholds above.
            continue
        matched_len = match.end() - match.start()
        if all(ch in _TABLE_RULE_CHARS for ch in unit) and matched_len < RULE_CHAR_RUN_THRESHOLD:
            continue
        repeats = matched_len // len(unit)
        return LoopDetected(
            LoopKind.CHAR_RUN,
            detail=f"Pattern {unit!r} repeated {repeats} times consecutively",
        )

    return None


def detect_degenerate_loop(text: str | None) -> LoopDetectionResult:
    """Return whether ``text`` contains a degenerate repetition loop.

    Checks for:
      1. Any 20-word n-gram repeated at least 3 times (``kind=LoopKind.NGRAM_REPETITION``).
      2. A degenerate run of identical characters (>= 120 for ordinary/whitespace
         characters, >= 200 for rule/table border characters) or a 2-4 character
         pattern repeated >= 40 times consecutively (``kind=LoopKind.CHAR_RUN``).
    """
    if not text:
        return NoLoop()

    ngram_hit = _detect_ngram_repetition(text)
    if ngram_hit is not None:
        return ngram_hit

    char_hit = _detect_char_run(text)
    if char_hit is not None:
        return char_hit

    return NoLoop()


def detect_script_collapse(
    text: str,
    *,
    min_alpha: int = 16,
    threshold: float = 0.05,
) -> tuple[bool, float]:
    """Detect script collapse when non-ASCII alphabetic characters exceed *threshold*.

    Non-alphabetic characters (punctuation, smart quotes, emojis, digits) are
    excluded from both counts so typographic symbols do not trigger false alarms.
    Returns ``(collapsed, non_ascii_alpha_ratio)``.
    """
    if not text:
        return False, 0.0

    alpha_count = 0
    non_ascii_alpha = 0
    for ch in text:
        if ch.isalpha():
            alpha_count += 1
            if not ch.isascii():
                non_ascii_alpha += 1

    if alpha_count == 0:
        return False, 0.0

    ratio = non_ascii_alpha / alpha_count
    collapsed = alpha_count >= min_alpha and ratio >= threshold
    return collapsed, ratio
