"""MMLU-Pro answer evaluator: extract and compare A-J multiple-choice answers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tool_eval_bench.plugins._mcq import (
    build_cue_patterns,
    build_opening_patterns,
    build_standalone_letter_re,
    extract_cue_answer,
    normalize_mcq_text,
    opening_option_letter,
)
from tool_eval_bench.plugins.mmlu_pro.dataset import ANSWER_LETTERS

_CUE_PATTERNS = build_cue_patterns("A-J", ANSWER_LETTERS)
_OPENING_PATTERNS = build_opening_patterns("A-J")


def _validate_num_options(num_options: int) -> str:
    if isinstance(num_options, bool) or not (1 <= num_options <= len(ANSWER_LETTERS)):
        raise ValueError(f"num_options must be 1..{len(ANSWER_LETTERS)}, got {num_options!r}")
    return ANSWER_LETTERS[:num_options]


@dataclass(slots=True)
class MMLUProEvalResult:
    """Result of evaluating a single MMLU-Pro question."""

    correct: bool
    extracted_answer: str | None
    ground_truth_letter: str
    ground_truth_index: int
    extraction_method: str


def extract_answer(response: str, *, num_options: int = 10) -> tuple[str | None, str]:
    """Extract a multiple-choice letter (A-J) from a model response.

    Returns ``(letter, method)`` where *letter* is in ``ANSWER_LETTERS[:num_options]``
    or ``None``.
    """
    valid_letters = _validate_num_options(num_options)
    valid_set = set(valid_letters)

    text = normalize_mcq_text(response)
    if not text:
        return None, "none"

    # 1. Exact single letter (with optional punctuation, parens, or emphasis).
    cleaned = text.strip(".*_`()")
    if len(cleaned) == 1 and cleaned.upper() in valid_set:
        return cleaned.upper(), "exact"

    # 2. High-confidence answer cues (explicit final-answer cues beat Option: mentions,
    # and the final cue wins when multiple high-confidence cues appear).
    cue = extract_cue_answer(text, patterns=_CUE_PATTERNS, valid_set=valid_set)
    if cue is not None:
        return cue, "answer_pattern"

    # 3. The response opens with one option, letter and text. The text can hold
    # letters of its own ("C. Vitamin D", "D. Both A and B"), so the label wins.
    option = opening_option_letter(
        text,
        patterns=_OPENING_PATTERNS,
        valid_letters=valid_letters,
        valid_set=valid_set,
        check_roman_ii=True,
    )
    if option is not None:
        return option, "first_letter"

    # 4. Fallback restricted to valid letters: check parenthesized (A)-(J)
    # first, then standalone uppercase tokens on the final non-empty line.
    paren_matches = list(re.finditer(rf"\(([{valid_letters}])\)", text))
    if paren_matches:
        method = "first_letter" if len(paren_matches) == 1 else "last_letter"
        return paren_matches[-1].group(1), method

    last_line = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    if last_line:
        candidates = list(build_standalone_letter_re(valid_letters).finditer(last_line))
        if candidates:
            method = "first_letter" if len(candidates) == 1 else "last_letter"
            return candidates[-1].group(0), method

    return None, "none"


def evaluate_answer(
    response: str,
    ground_truth: int,
    *,
    num_options: int = 10,
) -> MMLUProEvalResult:
    """Evaluate a model response against a 0-based ground-truth option index."""
    valid_letters = _validate_num_options(num_options)
    if isinstance(ground_truth, bool) or not (0 <= ground_truth < num_options):
        raise ValueError(f"ground_truth must be 0..{num_options - 1}, got {ground_truth!r}")

    gt_letter = valid_letters[ground_truth]
    extracted, method = extract_answer(response, num_options=num_options)
    return MMLUProEvalResult(
        correct=extracted == gt_letter,
        extracted_answer=extracted,
        ground_truth_letter=gt_letter,
        ground_truth_index=ground_truth,
        extraction_method=method,
    )
