"""MMLU-Pro answer evaluator: extract and compare A-J multiple-choice answers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tool_eval_bench.domain.plugin import strip_thinking
from tool_eval_bench.plugins.mmlu_pro.dataset import ANSWER_LETTERS

_EMPH = r"[*_`]*+"

# Cue words match case-insensitively, while bare letters require uppercase A-J
# (lowercase matches only inside parentheses or at end of line). Guard bare "I"
# and "A" against contractions and prose continuation where noted.
_BARE_LETTER_PROSE_SAFE = (
    rf"{_EMPH}(?:"
    rf"\({_EMPH}([A-Ja-j]){_EMPH}\)"
    rf"|([AI])\b(?![\'’][A-Za-z]|{_EMPH}[ \t]+[A-Za-z])"
    rf"|([B-HJ])\b(?![\'’][A-Za-z])"
    rf"|([a-j])(?={_EMPH}\s*+[.)]?\s*+$)"
    rf")"
)
_BARE_LETTER = (
    rf"{_EMPH}(?:"
    rf"\({_EMPH}([A-Ja-j]){_EMPH}\)"
    rf"|([I])\b(?![\'’][A-Za-z]|{_EMPH}[ \t]+[A-Za-z])"
    rf"|([A-HJ])\b(?![\'’][A-Za-z])"
    rf"|([a-j])(?={_EMPH}\s*+[.)]?\s*+$)"
    rf")"
)

_BOXED_RE = re.compile(
    r"\\boxed\{\s*(?:\\(?:text|mathrm|mathbf|textbf)\{\s*)?\(?([A-Ja-j])\)?\s*\}?\s*\}"
)
_PAREN_CUE_RE = re.compile(
    rf"(?i:(?:(?:final\s+)?answer|(?:option|choice|letter)){_EMPH}\s*+(?:is{_EMPH}\s*+:?|:))"
    rf"{_EMPH}\s*+{_EMPH}\({_EMPH}([A-Ja-j]){_EMPH}\)"
)
_FINAL_ANSWER_RE = re.compile(
    rf"(?i:final\s+answer|i\s+(?:choose|select|pick)){_EMPH}\s*+(?i:is|:)?{_EMPH}\s*+{_BARE_LETTER}"
)
_ANSWER_IS_RE = re.compile(rf"(?i:(?:the\s+)?answer\s+is){_EMPH}\s*+:?{_EMPH}\s*+{_BARE_LETTER}")
_ANSWER_COLON_RE = re.compile(rf"(?i:answer){_EMPH}\s*+:{_EMPH}\s*+{_BARE_LETTER_PROSE_SAFE}")
_SELECTION_RE = re.compile(
    rf"(?i:(?:choose|select|pick)\s+|(?:option|choice|letter){_EMPH}\s*+(?:is|:){_EMPH}\s*+){_BARE_LETTER}"
)

# A line that repeats an option as the prompt lists it, "B. A higher price". A
# lower-case word after the label is prose about that option ("B) seems wrong").
_OPTION_LINE_RE = re.compile(
    rf"^{_EMPH}(?:\(([A-J])\)|([A-J]){_EMPH}[.)]){_EMPH}[ \t]+(?![a-z])\S", re.MULTILINE
)


def _validate_num_options(num_options: int) -> str:
    if isinstance(num_options, bool) or not (1 <= num_options <= len(ANSWER_LETTERS)):
        raise ValueError(f"num_options must be 1..{len(ANSWER_LETTERS)}, got {num_options!r}")
    return ANSWER_LETTERS[:num_options]


def _cue_letter(match: re.Match[str]) -> str:
    return next((g.upper() for g in match.groups() if g is not None), "")


def _last_valid_match(
    pattern: re.Pattern[str],
    text: str,
    valid_set: set[str],
) -> str | None:
    matches = [letter for m in pattern.finditer(text) if (letter := _cue_letter(m)) in valid_set]
    return matches[-1] if matches else None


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

    text = (strip_thinking(response, fallback_to_thought=True) or "").strip()
    if not text:
        return None, "none"

    # 1. Exact single letter (with optional punctuation, parens, or emphasis).
    cleaned = text.strip(".*_`()")
    if len(cleaned) == 1 and cleaned.upper() in valid_set:
        return cleaned.upper(), "exact"

    # 2. High-confidence answer cues (last match wins). Parenthesized cues run
    # before bare-letter cues so "Answer: I will check... The answer is (B)"
    # picks B rather than I.
    for pattern in (
        _BOXED_RE,
        _PAREN_CUE_RE,
        _FINAL_ANSWER_RE,
        _ANSWER_IS_RE,
        _ANSWER_COLON_RE,
        _SELECTION_RE,
    ):
        found = _last_valid_match(pattern, text, valid_set)
        if found is not None:
            return found, "answer_pattern"

    # 3. The response opens with one option, letter and text. The text can hold
    # letters of its own ("C. Vitamin D", "D. Both A and B"), so the label wins.
    options = list(_OPTION_LINE_RE.finditer(text))
    if len(options) == 1 and options[0].start() == 0:
        letter = _cue_letter(options[0])
        if letter in valid_set:
            return letter, "first_letter"

    # 4. Fallback restricted to valid letters: check parenthesized (A)-(J)
    # first, then standalone uppercase tokens on the final non-empty line.
    paren_matches = list(re.finditer(rf"\(([{valid_letters}])\)", text))
    if paren_matches:
        method = "first_letter" if len(paren_matches) == 1 else "last_letter"
        return paren_matches[-1].group(1), method

    last_line = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    if last_line:
        ai_letters = "".join(c for c in ("A", "I") if c in valid_set)
        other_letters = "".join(c for c in valid_letters if c not in ("A", "I"))
        parts: list[str] = []
        if ai_letters:
            parts.append(rf"[{ai_letters}]\b(?![\'’][A-Za-z]|{_EMPH}[ \t]+[A-Za-z])")
        if other_letters:
            parts.append(rf"[{other_letters}]\b")
        standalone_re = re.compile(rf"\b(?:{'|'.join(parts)})")
        candidates = list(standalone_re.finditer(last_line))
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
