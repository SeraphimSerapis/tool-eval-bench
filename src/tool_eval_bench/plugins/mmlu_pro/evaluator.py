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

# A line that repeats an option as the prompt lists it, "(C) Vitamin D",
# "**H.** Hepatitis B", "(**H**) ...", or "(D). ...". A lower-case word after
# the label (even emphasized) is prose about that option.
_OPTION_LINE_RE = re.compile(
    rf"^{_EMPH}(?:\({_EMPH}([A-J]){_EMPH}\)\.?|([A-J]){_EMPH}[.)]){_EMPH}[ \t]++{_EMPH}(?![a-z])\S"
)
_OTHER_OPTION_LINE_RE = re.compile(
    rf"^[ \t]*+(?:[-*•+][ \t]++)?{_EMPH}(?:\({_EMPH}[A-J]{_EMPH}\)\.?|[A-J]{_EMPH}[.)]){_EMPH}[ \t]++\S",
    re.MULTILINE,
)
# A first line that holds only the label ("C", "C.", "**(C)**"), with the
# explanation below it.  Another label-only line naming a different valid
# option means the reply lists labels.
_LABEL_LINE_RE = re.compile(
    rf"^{_EMPH}(?:\({_EMPH}([A-J]){_EMPH}\){_EMPH}\.?|([A-J]){_EMPH}[.)]?){_EMPH}[ \t]*+\r?\n"
)
_OTHER_LABEL_LINE_RE = re.compile(
    rf"^[ \t]*+(?:[-*•+][ \t]++)?{_EMPH}"
    rf"(?:\({_EMPH}([A-J]){_EMPH}\){_EMPH}\.?|([A-J]){_EMPH}[.)]?){_EMPH}[ \t]*+\r?$",
    re.MULTILINE,
)
# Roman-numeral outline continuation ("I. First...\nII. Next..." or
# "I.\nFirst...\nII.\nNext...") so step I is not mistaken for option I.
_ROMAN_II_RE = re.compile(
    rf"^[ \t]*+(?:[-*•+][ \t]++)?{_EMPH}II{_EMPH}(?:[.)][ \t]++\S|[.)]?{_EMPH}[ \t]*+\r?$)",
    re.MULTILINE,
)
_INLINE_OPTION_LIST_RE = re.compile(rf"[,;/|][ \t]++{_EMPH}[A-J]{_EMPH}[.)][ \t]++\S")
_CONCLUSION_CUE_RE = re.compile(
    rf"(?i:\b(?:therefore|thus|hence|so|clearly|only|leaving)\b[,:]?[ \t]++)"
    rf"{_EMPH}(?:\({_EMPH}([A-J]){_EMPH}\)"
    rf"|([A-J])(?={_EMPH}(?:[.!?]?[ \t]*+(?:\r?\n|$)|(?i:[ \t]++(?:is[ \t]++(?:correct|right|true)|fits\b)))))"
)
_INITIAL_PAIR_RE = re.compile(rf"^{_EMPH}[A-J]\.[ \t]++[A-Z]\.(?:[ \t]|$)")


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


def _opening_option_letter(text: str, valid_letters: str, valid_set: set[str]) -> str | None:
    """Return the option letter when *text* opens with one repeated option."""
    match = _OPTION_LINE_RE.match(text) or _LABEL_LINE_RE.match(text)
    if match is None:
        return None
    letter = _cue_letter(match)
    if letter not in valid_set:
        return None
    first_line, _, rest = text.partition("\n")
    if rest:
        if _OTHER_OPTION_LINE_RE.search(rest):
            return None
        if any(
            (other := _cue_letter(m)) in valid_set and other != letter
            for m in _OTHER_LABEL_LINE_RE.finditer(rest)
        ):
            return None
        if letter == "I" and _ROMAN_II_RE.search(rest):
            return None
    if _INLINE_OPTION_LIST_RE.search(first_line[match.end() :]):
        return None
    for cm in _CONCLUSION_CUE_RE.finditer(text):
        c_letter = _cue_letter(cm)
        if c_letter in valid_set and c_letter != letter:
            return None
    if _INITIAL_PAIR_RE.match(text) and re.search(rf"\(([{valid_letters}])\)", text[match.end() :]):
        return None
    return letter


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
    option = _opening_option_letter(text, valid_letters, valid_set)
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
