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
