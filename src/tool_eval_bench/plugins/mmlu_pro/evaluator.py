"""MMLU-Pro answer evaluator: extract and compare A-J multiple-choice answers."""

from __future__ import annotations

import re

from tool_eval_bench.plugins._mcq import (
    MCQEvalResult,
    build_cue_patterns,
    build_opening_patterns,
    build_standalone_letter_re,
    evaluate_mcq_answer,
    extract_mcq_answer,
)
from tool_eval_bench.plugins.mmlu_pro.dataset import ANSWER_LETTERS

_CUE_PATTERNS = build_cue_patterns("A-J", ANSWER_LETTERS)
_OPENING_PATTERNS = build_opening_patterns("A-J")

MMLUProEvalResult = MCQEvalResult


def _validate_num_options(num_options: int) -> str:
    if isinstance(num_options, bool) or not (1 <= num_options <= len(ANSWER_LETTERS)):
        raise ValueError(f"num_options must be 1..{len(ANSWER_LETTERS)}, got {num_options!r}")
    return ANSWER_LETTERS[:num_options]


def _fallback_answer(text: str, valid_letters: str) -> tuple[str | None, str]:
    # Fallback restricted to valid letters: check parenthesized (A)-(J) on the
    # final non-empty line first, then standalone uppercase tokens on that line,
    # and fall back to whole-text parenthesized mentions only when the final
    # line has no valid option letter.
    paren_re = re.compile(rf"\(([{valid_letters}])\)")
    all_paren_matches = list(paren_re.finditer(text))
    last_line = text.splitlines()[-1].strip()

    last_line_parens = list(paren_re.finditer(last_line))
    if last_line_parens:
        method = "first_letter" if len(all_paren_matches) == 1 else "last_letter"
        return last_line_parens[-1].group(1), method

    candidates = list(build_standalone_letter_re(valid_letters).finditer(last_line))
    if candidates:
        method = "first_letter" if len(candidates) == 1 else "last_letter"
        return candidates[-1].group(0), method

    if all_paren_matches:
        method = "first_letter" if len(all_paren_matches) == 1 else "last_letter"
        return all_paren_matches[-1].group(1), method

    return None, "none"


def extract_answer(response: str, *, num_options: int = 10) -> tuple[str | None, str]:
    """Extract a multiple-choice letter (A-J) from a model response.

    Returns ``(letter, method)`` where *letter* is in ``ANSWER_LETTERS[:num_options]``
    or ``None``.
    """
    valid_letters = _validate_num_options(num_options)
    return extract_mcq_answer(
        response,
        cue_patterns=_CUE_PATTERNS,
        opening_patterns=_OPENING_PATTERNS,
        valid_letters=valid_letters,
        check_roman_ii=True,
        fallback=_fallback_answer,
    )


def evaluate_answer(
    response: str,
    ground_truth: int,
    *,
    num_options: int = 10,
) -> MMLUProEvalResult:
    """Evaluate a model response against a 0-based ground-truth option index."""
    valid_letters = _validate_num_options(num_options)
    return evaluate_mcq_answer(
        response,
        ground_truth,
        valid_letters=valid_letters,
        extract_fn=lambda resp: extract_answer(resp, num_options=num_options),
    )
