"""MMLU answer evaluator — extract and compare multiple-choice answers."""

from __future__ import annotations

from tool_eval_bench.plugins._mcq import (
    MCQEvalResult,
    build_cue_patterns,
    build_opening_patterns,
    build_standalone_letter_re,
    evaluate_mcq_answer,
    extract_mcq_answer,
)

_VALID_LETTERS = "ABCD"

_CUE_PATTERNS = build_cue_patterns("A-D", _VALID_LETTERS)
_STANDALONE_LETTER_RE = build_standalone_letter_re(_VALID_LETTERS)
_OPENING_PATTERNS = build_opening_patterns("A-D")

MMLUEvalResult = MCQEvalResult


def _fallback_answer(text: str, _valid_letters: str) -> tuple[str | None, str]:
    # Without an explicit cue, use the last standalone answer letter. A
    # first-letter fallback incorrectly returns A for option lists such as
    # "A, B, C, D ... final choice D". Preserve the historical method name
    # for the common single-candidate case.
    candidates = list(_STANDALONE_LETTER_RE.finditer(text))
    if candidates:
        method = "first_letter" if len(candidates) == 1 else "last_letter"
        return candidates[-1].group(0).upper(), method
    return None, "none"


def extract_answer(response: str) -> tuple[str | None, str]:
    """Extract a multiple-choice letter from a model response.

    Returns ``(letter, method)`` where *letter* is A/B/C/D or ``None``,
    and *method* describes how it was found.
    """
    return extract_mcq_answer(
        response,
        cue_patterns=_CUE_PATTERNS,
        opening_patterns=_OPENING_PATTERNS,
        valid_letters=_VALID_LETTERS,
        fallback=_fallback_answer,
    )


def evaluate_answer(response: str, ground_truth: int) -> MMLUEvalResult:
    """Evaluate a model response against the ground truth.

    Parameters
    ----------
    response
        The model's raw text response.
    ground_truth
        The correct answer index (0=A, 1=B, 2=C, 3=D).
    """
    return evaluate_mcq_answer(
        response,
        ground_truth,
        valid_letters=_VALID_LETTERS,
        extract_fn=extract_answer,
    )
