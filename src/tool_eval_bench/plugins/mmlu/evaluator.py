"""MMLU answer evaluator — extract and compare multiple-choice answers."""

from __future__ import annotations

from dataclasses import dataclass

from tool_eval_bench.plugins._mcq import (
    build_cue_patterns,
    build_opening_patterns,
    build_standalone_letter_re,
    extract_cue_answer,
    normalize_mcq_text,
    opening_option_letter,
)

_VALID_LETTERS = "ABCD"
_VALID_SET = set(_VALID_LETTERS)

_CUE_PATTERNS = build_cue_patterns("A-D", _VALID_LETTERS)
_STANDALONE_LETTER_RE = build_standalone_letter_re(_VALID_LETTERS)
_OPENING_PATTERNS = build_opening_patterns("A-D")


@dataclass(slots=True)
class MMLUEvalResult:
    """Result of evaluating a single MMLU question."""

    correct: bool
    extracted_answer: str | None  # "A", "B", "C", or "D"
    ground_truth_letter: str  # "A", "B", "C", or "D"
    ground_truth_index: int  # 0-3
    extraction_method: str  # "exact", "answer_pattern", "first_letter", "none"


def extract_answer(response: str) -> tuple[str | None, str]:
    """Extract a multiple-choice letter from a model response.

    Returns ``(letter, method)`` where *letter* is A/B/C/D or ``None``,
    and *method* describes how it was found.
    """
    text = normalize_mcq_text(response)
    if not text:
        return None, "none"

    # 1. Exact single letter (possibly with period/parenthesis/markdown emphasis)
    cleaned = text.strip(".*_`()")
    if cleaned.upper() in _VALID_SET and len(cleaned) == 1:
        return cleaned.upper(), "exact"

    # 2. Prefer LaTeX \boxed{A} or explicit final-answer/selection cues.
    cue = extract_cue_answer(text, patterns=_CUE_PATTERNS, valid_set=_VALID_SET)
    if cue is not None:
        return cue, "answer_pattern"

    # 3. The response opens with one option, letter and text.  The text can hold
    # letters of its own ("C. Vitamin D", "D. Both A and B"), so the label wins.
    option = opening_option_letter(
        text,
        patterns=_OPENING_PATTERNS,
        valid_letters=_VALID_LETTERS,
        valid_set=_VALID_SET,
    )
    if option is not None:
        return option, "first_letter"

    # 4. Without an explicit cue, use the last standalone answer letter.  A
    # first-letter fallback incorrectly returns A for option lists such as
    # "A, B, C, D ... final choice D".  Preserve the historical method name
    # for the common single-candidate case.
    candidates = list(_STANDALONE_LETTER_RE.finditer(text))
    if candidates:
        method = "first_letter" if len(candidates) == 1 else "last_letter"
        return candidates[-1].group(0).upper(), method

    return None, "none"


def evaluate_answer(response: str, ground_truth: int) -> MMLUEvalResult:
    """Evaluate a model response against the ground truth.

    Parameters
    ----------
    response
        The model's raw text response.
    ground_truth
        The correct answer index (0=A, 1=B, 2=C, 3=D).
    """
    if isinstance(ground_truth, bool) or ground_truth not in (0, 1, 2, 3):
        raise ValueError(f"ground_truth must be 0..3, got {ground_truth!r}")
    gt_letter = "ABCD"[ground_truth]
    extracted, method = extract_answer(response)

    return MMLUEvalResult(
        correct=extracted == gt_letter,
        extracted_answer=extracted,
        ground_truth_letter=gt_letter,
        ground_truth_index=ground_truth,
        extraction_method=method,
    )
