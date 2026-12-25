"""Shared multiple-choice text normalization and opening-option detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tool_eval_bench.domain.plugin import strip_thinking

EMPH = r"[*_`]*+"

_MCQ_TRANS = str.maketrans(
    {
        "\u00a0": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2007": " ",
        "\u2009": " ",
        "\u202f": " ",
        "\uff08": "(",
        "\uff09": ")",
        "\uff1a": ":",
        "\uff0e": ".",
    }
)

# Roman-numeral outline continuation ("I. First...\nII. Next..." or
# "I.\nFirst...\nII.\nNext...") so step I is not mistaken for option I.
ROMAN_II_RE = re.compile(
    rf"^[ \t]*+(?:[-*•+][ \t]++)?{EMPH}II{EMPH}(?:[.)][ \t]++\S|[.)]?{EMPH}[ \t]*+\r?$)",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class MCQCuePatterns:
    """Compiled regexes for explicit MCQ answer cues and boxed answers."""

    boxed_re: re.Pattern[str]
    final_answer_re: re.Pattern[str]
    answer_is_re: re.Pattern[str]
    answer_colon_re: re.Pattern[str]
    selection_re: re.Pattern[str]


def _bare_letter_pattern(letter_class: str, valid_letters: str) -> str:
    """Build a cue-target pattern guarding bare ``A`` and ``I`` against prose continuation.

    Allows explicit option comparisons such as ``I choose A over B.`` while
    rejecting indefinite-article and pronoun prose such as ``Answer: A ball
    rolls down`` or ``Answer: I cannot solve this``.
    """
    lc = letter_class.lower()
    other_letters = "".join(ch for ch in valid_letters if ch not in ("A", "I"))
    parts = [rf"\({EMPH}([{letter_class}{lc}]){EMPH}\)"]
    if "A" in valid_letters:
        parts.append(
            rf"(A)\b(?![\'’][A-Za-z]|{EMPH}[ \t]+"
            rf"(?!(?i:over)[ \t]+{EMPH}\(?[{letter_class}]\)?(?![A-Za-z]))[A-Za-z])"
        )
    if "I" in valid_letters:
        parts.append(rf"(I)\b(?![\'’][A-Za-z]|{EMPH}[ \t]+[A-Za-z])")
    if other_letters:
        parts.append(rf"([{other_letters}])\b(?![\'’][A-Za-z])")
    parts.append(rf"([{lc}])(?={EMPH}\s*+[.)]?\s*+$)")
    return rf"{EMPH}(?:{'|'.join(parts)})"


def build_cue_patterns(letter_class: str, valid_letters: str) -> MCQCuePatterns:
    """Compile shared MCQ answer-cue regexes for a range like ``'A-D'`` or ``'A-J'``."""
    lc = letter_class.lower()
    letter = _bare_letter_pattern(letter_class, valid_letters)
    return MCQCuePatterns(
        boxed_re=re.compile(
            rf"\\boxed\{{\s*(?:\\(?:text|mathrm|mathbf|textbf)\{{\s*)?\(?([{letter_class}{lc}])\)?\s*\}}?\s*\}}"
        ),
        final_answer_re=re.compile(
            rf"(?i:final\s+answer|i\s+(?:choose|select|pick)){EMPH}\s*+(?i:is|:)?{EMPH}\s*+{letter}"
        ),
        answer_is_re=re.compile(rf"(?i:(?:the\s+)?answer\s+is){EMPH}\s*+:?{EMPH}\s*+{letter}"),
        answer_colon_re=re.compile(rf"(?i:answer){EMPH}\s*+:{EMPH}\s*+{letter}"),
        selection_re=re.compile(
            rf"(?i:(?:choose|select|pick)\s+|(?:option|choice|letter){EMPH}\s*+(?:is{EMPH}\s*+:?|:){EMPH}\s*+){letter}"
        ),
    )


def build_standalone_letter_re(valid_letters: str) -> re.Pattern[str]:
    """Compile a standalone-letter fallback regex guarding bare ``A`` and ``I`` prose."""
    ai_letters = "".join(ch for ch in ("A", "I") if ch in valid_letters)
    other_letters = "".join(ch for ch in valid_letters if ch not in ("A", "I"))
    parts: list[str] = []
    if ai_letters:
        parts.append(rf"[{ai_letters}]\b(?![\'’][A-Za-z]|{EMPH}[ \t]+[A-Za-z])")
    if other_letters:
        parts.append(rf"[{other_letters}]\b")
    return re.compile(rf"\b(?:{'|'.join(parts)})")


def _last_valid_match(
    pattern: re.Pattern[str],
    text: str,
    valid_set: set[str],
) -> tuple[re.Match[str], str] | None:
    matches = [
        (m, letter) for m in pattern.finditer(text) if (letter := cue_letter(m)) in valid_set
    ]
    return matches[-1] if matches else None


def extract_cue_answer(
    text: str,
    *,
    patterns: MCQCuePatterns,
    valid_set: set[str],
) -> str | None:
    """Return the highest-priority explicit MCQ answer cue in *text*, or ``None``.

    ``\\boxed{...}`` wins first, then explicit final-answer cues (``Final
    answer:``, ``I choose/select/pick``, ``The answer is``, ``Answer:``), where
    the latest cue in *text* wins over earlier ones. Lower-confidence selection
    cues (``Option:``, ``Choice:``, ``Letter:``, bare ``choose/select/pick``)
    run only when no explicit final-answer cue matches.
    """
    boxed = _last_valid_match(patterns.boxed_re, text, valid_set)
    if boxed is not None:
        return boxed[1]

    best_final: tuple[int, int, str] | None = None
    for tiebreak, pattern in enumerate(
        (patterns.answer_colon_re, patterns.answer_is_re, patterns.final_answer_re)
    ):
        found = _last_valid_match(pattern, text, valid_set)
        if found is None:
            continue
        candidate = (found[0].end(), tiebreak, found[1])
        if best_final is None or candidate > best_final:
            best_final = candidate
    if best_final is not None:
        return best_final[2]

    selected = _last_valid_match(patterns.selection_re, text, valid_set)
    return selected[1] if selected is not None else None


@dataclass(frozen=True, slots=True)
class OpeningOptionPatterns:
    """Compiled regexes for detecting a response that opens with one option."""

    option_line_re: re.Pattern[str]
    label_line_re: re.Pattern[str]
    other_option_line_re: re.Pattern[str]
    other_label_line_re: re.Pattern[str]
    inline_option_list_re: re.Pattern[str]
    conclusion_cue_re: re.Pattern[str]
    initial_pair_re: re.Pattern[str]


def normalize_mcq_text(response: str) -> str:
    """Strip thinking tags and normalize line endings, spaces, and fullwidth punctuation."""
    text = strip_thinking(response, fallback_to_thought=True) or ""
    return text.replace("\r\n", "\n").replace("\r", "\n").translate(_MCQ_TRANS).strip()


def build_opening_patterns(letter_class: str) -> OpeningOptionPatterns:
    """Compile opening-option regexes for a character-class range like ``'A-D'``."""
    return OpeningOptionPatterns(
        # A line repeating an option as the prompt lists it ("B. A higher price",
        # "(D) Both A and B", "(**D**) ...", "(D). ..."). A lower-case word after
        # the label (even emphasized) is prose about that option.
        option_line_re=re.compile(
            rf"^{EMPH}(?:\({EMPH}([{letter_class}]){EMPH}\)\.?|([{letter_class}]){EMPH}[.)])"
            rf"{EMPH}[ \t]++{EMPH}(?![a-z])\S"
        ),
        # A first line holding only the label ("C", "C.", "**(C)**"), with the
        # explanation below it.
        label_line_re=re.compile(
            rf"^{EMPH}(?:\({EMPH}([{letter_class}]){EMPH}\){EMPH}\.?|([{letter_class}]){EMPH}[.)]?)"
            rf"{EMPH}[ \t]*+\r?\n"
        ),
        # Broader detector for subsequent option lines (indented, bulleted, or followed
        # by lower-case prose) so multi-option lists or eliminations fall through.
        other_option_line_re=re.compile(
            rf"^[ \t]*+(?:[-*•+][ \t]++)?{EMPH}"
            rf"(?:\({EMPH}[{letter_class}]{EMPH}\)\.?|[{letter_class}]{EMPH}[.)]){EMPH}[ \t]++\S",
            re.MULTILINE,
        ),
        # Another label-only line naming a different valid option means the reply lists labels.
        other_label_line_re=re.compile(
            rf"^[ \t]*+(?:[-*•+][ \t]++)?{EMPH}"
            rf"(?:\({EMPH}([{letter_class}]){EMPH}\){EMPH}\.?|([{letter_class}]){EMPH}[.)]?)"
            rf"{EMPH}[ \t]*+\r?$",
            re.MULTILINE,
        ),
        # Inline option list on the opening line, e.g. "A. Red, B. Blue, C. Green".
        inline_option_list_re=re.compile(
            rf"[,;/|][ \t]++{EMPH}[{letter_class}]{EMPH}[.)][ \t]++\S"
        ),
        # Concluding transition pointing to another option letter, e.g. "Therefore, B."
        # or "so (C).". Bare letters require end-of-line or "is correct/right/true" /
        # "fits" so "Therefore, A is wrong" does not override the opening choice.
        conclusion_cue_re=re.compile(
            rf"(?i:\b(?:therefore|thus|hence|so|clearly|only|leaving)\b[,:]?[ \t]++)"
            rf"{EMPH}(?:\({EMPH}([{letter_class}]){EMPH}\)"
            rf"|([{letter_class}])(?={EMPH}(?:[.!?]?[ \t]*+(?:\r?\n|$)"
            rf"|(?i:[ \t]++(?:is[ \t]++(?:correct|right|true)|fits\b)))))"
        ),
        # Bare name initials at the start of prose ("B. F. Skinner ...").
        initial_pair_re=re.compile(rf"^{EMPH}[{letter_class}]\.[ \t]++[A-Z]\.(?:[ \t]|$)"),
    )


def cue_letter(match: re.Match[str]) -> str:
    """Return the first non-None captured group uppercased, or empty string."""
    return next((group.upper() for group in match.groups() if group is not None), "")


def opening_option_letter(
    text: str,
    *,
    patterns: OpeningOptionPatterns,
    valid_letters: str,
    valid_set: set[str],
    check_roman_ii: bool = False,
) -> str | None:
    """Return the option letter when *text* opens with one repeated option."""
    match = patterns.option_line_re.match(text) or patterns.label_line_re.match(text)
    if match is None:
        return None
    letter = cue_letter(match)
    if letter not in valid_set:
        return None
    first_line, _, rest = text.partition("\n")
    if rest:
        if patterns.other_option_line_re.search(rest):
            return None
        if any(
            (other := cue_letter(m)) in valid_set and other != letter
            for m in patterns.other_label_line_re.finditer(rest)
        ):
            return None
        if check_roman_ii and letter == "I" and ROMAN_II_RE.search(rest):
            return None
    if patterns.inline_option_list_re.search(first_line[match.end() :]):
        return None
    for cm in patterns.conclusion_cue_re.finditer(text):
        c_letter = cue_letter(cm)
        if c_letter in valid_set and c_letter != letter:
            return None
    if patterns.initial_pair_re.match(text) and re.search(
        rf"\(([{valid_letters}])\)", text[match.end() :]
    ):
        return None
    return letter
