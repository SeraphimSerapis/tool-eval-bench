"""Shared multiple-choice extraction, execution, and report helpers."""

from __future__ import annotations

import logging
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import ChatMessage
from tool_eval_bench.domain.plugin import (
    BenchmarkResult,
    OnPluginProgress,
    final_answer_text,
    raise_for_transport_error,
    strip_thinking,
)
from tool_eval_bench.domain.redaction import redact_urls
from tool_eval_bench.plugins._runner import (
    ItemOutcome,
    accuracy_interval_text,
    accuracy_result_details,
    build_plugin_extra_params,
    classify_item_outcome,
    escape_md_cell,
    item_outcome_fields,
    render_error_analysis,
    render_failure_samples,
    render_failure_table,
    run_concurrent_items,
)
from tool_eval_bench.plugins.hf_utils import items_sha256

logger = logging.getLogger(__name__)

ItemT = TypeVar("ItemT")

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
        "\uff1d": "=",
        "\uff0e": ".",
        **{chr(0xFF21 + i): chr(ord("A") + i) for i in range(10)},
        **{chr(0xFF41 + i): chr(ord("a") + i) for i in range(10)},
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
    boxed_body_re: re.Pattern[str]
    final_answer_re: re.Pattern[str]
    answer_is_re: re.Pattern[str]
    answer_colon_re: re.Pattern[str]
    selection_re: re.Pattern[str]


_LATEX_FONT_CMD = r"\\(?:text|mathrm|mathbf|textbf)"
_BOXED_TOKEN_RE = re.compile(r"\\boxed\{|\{|\}")
_BOXED_WRAPPER_TOKEN_RE = re.compile(
    r"\\(?:boxed|text|mathrm|mathbf|textbf|boldsymbol|bm|mathsf|mathtt|mathit|textit)\{|\{|\}"
)
_BOXED_SPACE_RE = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|qquad|quad|rm|bf)\b|\\[,;:! ]|~"
)


def _iter_boxed(text: str) -> list[str]:
    """Extract outermost balanced ``\\boxed{...}`` bodies in linear time."""
    if r"\boxed{" not in text:
        return []
    stack: list[tuple[bool, int]] = []
    closed_spans: list[tuple[int, int]] = []
    for match in _BOXED_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok == r"\boxed{":
            stack.append((True, match.end()))
        elif tok == "{":
            if stack:
                stack.append((False, match.end()))
        elif stack:
            is_boxed, body_start = stack.pop()
            if is_boxed:
                closed_spans.append((body_start, match.start()))
    if not closed_spans:
        return []
    closed_spans.sort(key=lambda span: (span[0], -span[1]))
    results: list[str] = []
    max_end = -1
    for start, end in closed_spans:
        if start >= max_end:
            results.append(text[start:end])
            max_end = end
    return results


def _preceded_by_latex_command(text: str, pos: int) -> bool:
    """Return True when ``text[:pos]`` ends with a LaTeX control word such as ``\\quad``."""
    idx = pos
    while idx > 0 and text[idx - 1].isascii() and text[idx - 1].isalpha():
        idx -= 1
    return idx < pos and idx > 0 and text[idx - 1] == "\\"


def _unwrap_boxed_latex_wrappers(text: str) -> str:
    """Strip balanced nested ``\\boxed`` and LaTeX font commands in one linear pass."""
    if "\\" not in text or "{" not in text:
        return text
    stack: list[tuple[bool, int, int]] = []
    edits: list[tuple[int, int, str]] = []
    for match in _BOXED_WRAPPER_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok == "{":
            if stack:
                stack.append((False, match.start(), match.end()))
        elif tok == "}":
            if stack:
                is_wrapper, open_start, open_end = stack.pop()
                if is_wrapper:
                    need_space = _preceded_by_latex_command(text, open_start)
                    edits.append((open_start, open_end, " " if need_space else ""))
                    edits.append((match.start(), match.end(), ""))
        else:
            stack.append((True, match.start(), match.end()))
    if not edits:
        return text
    edits.sort(key=lambda item: item[0])
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        out.append(text[cursor:start])
        if replacement:
            out.append(replacement)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _strip_outer_braces(text: str) -> str:
    """Peel balanced whole-string ``{...}`` grouping layers in one linear pass."""
    cleaned = text.strip()
    n = len(cleaned)
    prefix_ends: list[int] = []
    pos = 0
    while pos < n and cleaned[pos] == "{":
        pos += 1
        prefix_ends.append(pos)
        while pos < n and cleaned[pos].isspace():
            pos += 1
    if not prefix_ends:
        return cleaned
    suffix_starts: list[int] = []
    end = n
    while end > pos:
        probe = end
        while probe > pos and cleaned[probe - 1].isspace():
            probe -= 1
        if probe <= pos or cleaned[probe - 1] != "}":
            break
        suffix_starts.append(probe - 1)
        end = probe - 1
    k = min(len(prefix_ends), len(suffix_starts))
    if k == 0:
        return cleaned
    depth = k
    min_depth = k
    for ch in cleaned[prefix_ends[k - 1] : suffix_starts[k - 1]]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < min_depth:
                min_depth = depth
    if depth != k or min_depth <= 0:
        return cleaned
    return cleaned[prefix_ends[min_depth - 1] : suffix_starts[min_depth - 1]].strip()


def _unwrap_boxed_body(raw_body: str) -> str:
    """Normalize a balanced ``\\boxed{...}`` body by unwrapping nested LaTeX wrappers."""
    cleaned = _unwrap_boxed_latex_wrappers(raw_body)
    cleaned = _BOXED_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = _strip_outer_braces(cleaned)
    for opener, closer in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if (
            len(cleaned) >= len(opener) + len(closer)
            and cleaned.startswith(opener)
            and cleaned.endswith(closer)
        ):
            cleaned = cleaned[len(opener) : -len(closer)].strip()
            break
    return _strip_outer_braces(cleaned)


def _extract_boxed_answer(
    text: str,
    *,
    boxed_body_re: re.Pattern[str],
    valid_set: set[str],
) -> str | None:
    """Return the last valid option letter inside a balanced ``\\boxed{...}`` span."""
    for raw_body in reversed(_iter_boxed(text)):
        unwrapped = _unwrap_boxed_body(raw_body)
        if not unwrapped:
            continue
        match = boxed_body_re.match(unwrapped)
        if match is not None and (letter := cue_letter(match)) in valid_set:
            return letter
    return None


_SELECTION_NEGATION_LOOKBEHINDS = "".join(
    f"(?<!(?i:\\b{neg} ))"
    for neg in (
        "not",
        "never",
        "cannot",
        "not to",
        "never to",
        "rather than",
        "can['’]t",
        "don['’]t",
        "doesn['’]t",
        "didn['’]t",
        "won['’]t",
        "wouldn['’]t",
        "shouldn['’]t",
        "couldn['’]t",
        "mustn['’]t",
    )
)
_NEGATED_SELECTION_PREFIX_RE = re.compile(
    rf"(?i:\b(?:not|never|cannot|rather\s++than|"
    rf"(?:can|don|doesn|didn|won|wouldn|shouldn|couldn|mustn|shan|needn|mightn|oughtn)['’]t)"
    rf"{EMPH}(?:\s++(?:to|ever|just|simply|only|even|actually|really|blindly|accidentally|mistakenly|necessarily))?)"
    rf"{EMPH}$"
)
_INTERROGATIVE_MODAL_RE = re.compile(
    rf"(?i:\b(?:should|could|would|can|do|did|shall|might|will)){EMPH}$"
)
_INTERROGATIVE_MODAL_SUBJECT_RE = re.compile(
    rf"(?i:\b(?:should|could|would|can|do|did|shall|might|will)"
    rf"{EMPH}[ \t]++{EMPH}(?:i|we|you|one|they)){EMPH}$"
)


def _is_negated_selection(text: str, match_start: int) -> bool:
    """Return True when a selection cue at *match_start* is immediately preceded by negation."""
    end = match_start
    while end > 0 and text[end - 1] in "*_`":
        end -= 1
    ws_end = end
    while end > 0 and text[end - 1] in " \t\r\n":
        end -= 1
    if end == ws_end:
        return False
    window = text[max(0, end - 64) : end]
    return _NEGATED_SELECTION_PREFIX_RE.search(window) is not None


def _has_interrogative_prefix(text: str, match_start: int, *, require_subject: bool) -> bool:
    """Return True when a selection cue at *match_start* is preceded by an interrogative modal."""
    end = match_start
    while end > 0 and text[end - 1] in "*_`":
        end -= 1
    ws_end = end
    while end > 0 and text[end - 1] in " \t":
        end -= 1
    if end == ws_end:
        return False
    window = text[max(0, end - 48) : end]
    pattern = _INTERROGATIVE_MODAL_SUBJECT_RE if require_subject else _INTERROGATIVE_MODAL_RE
    return pattern.search(window) is not None


class _QuestionTailScanner:
    """Linear-time right-to-left check for a ``?`` before the next sentence boundary."""

    __slots__ = ("_text", "_has_question", "_scanned_from", "_in_question")

    def __init__(self, text: str) -> None:
        self._text = text
        self._has_question = "?" in text
        self._scanned_from = len(text)
        self._in_question = False

    def has_question_before_boundary(self, pos: int) -> bool:
        """Return True if ``?`` occurs at or after *pos* before ``.``, ``!``, ``;``, or ``\\n``.

        Callers must pass non-increasing *pos* values so each character is visited at most once.
        """
        if not self._has_question:
            return False
        text = self._text
        in_question = self._in_question
        for idx in range(self._scanned_from - 1, pos - 1, -1):
            ch = text[idx]
            if ch == "?":
                in_question = True
            elif ch in ".!;\n":
                in_question = False
        self._scanned_from = pos
        self._in_question = in_question
        return in_question


def _bare_letter_pattern(letter_class: str, valid_letters: str) -> str:
    """Build a cue-target pattern guarding bare ``A`` and ``I`` against prose continuation.

    Allows parenthesized options such as ``(A)``, symmetrically emphasized or
    LaTeX-formatted uppercase options such as ``**A**``, ``$\\mathbf{A}$``, or
    ``\\textbf{I}``, cue-wrapped emphasis such as ``**Answer: A** ...``,
    explicit comparisons such as ``I choose A over B.`` / ``I choose I over B.``,
    explanatory continuations (``because``, ``since``, ``is``), and lowercase
    bare option letters before punctuation or prose, while rejecting
    indefinite-article/pronoun prose (``Answer: a ball rolls down``,
    ``Answer: i cannot solve this``) and hyphenated or possessive tokens
    (``b-tree``, ``c's``).
    """
    lc = letter_class.lower()
    ai_letters = "".join(ch for ch in ("A", "I") if ch in valid_letters)
    other_letters = "".join(ch for ch in valid_letters if ch not in ("A", "I"))
    ai_lower = ai_letters.lower()
    other_lower = other_letters.lower()
    latex_font_letter = (
        rf"{_LATEX_FONT_CMD}\{{[ \t]*+(?:\(?([{letter_class}])\)?|\(([{lc}])\))\.?[ \t]*+\}}"
    )
    latex_inner = rf"(?:\({latex_font_letter}\)|{latex_font_letter}|\(?([{letter_class}])\)?)"
    latex_letter = (
        rf"(?:\$\$[ \t]*+{latex_inner}[ \t]*+\$\$"
        rf"|\$[ \t]*+{latex_inner}[ \t]*+\$"
        rf"|\\\([ \t]*+{latex_inner}[ \t]*+\\\)"
        rf"|\\\[[ \t]*+{latex_inner}[ \t]*+\\\]"
        rf"|\({latex_font_letter}\)"
        rf"|{latex_font_letter})"
        r"(?!['’][A-Za-z])"
    )
    emph_letter = (
        rf"(?:\*\*\*([{letter_class}])\*\*\*"
        rf"|\*\*([{letter_class}])\*\*"
        rf"|\*([{letter_class}])\*"
        rf"|__([{letter_class}])__"
        rf"|_([{letter_class}])_"
        rf"|`([{letter_class}])`)"
        r"(?!['’][A-Za-z])"
    )
    ai_allowed = (
        rf"(?i:over)[ \t]+{EMPH}\(?[{letter_class}{lc}]\)?(?![A-Za-z])|(?i:because|since|is)\b"
    )
    letter_end = r"(?![A-Za-z0-9]|_++[A-Za-z0-9])"
    parts = [
        rf"\({EMPH}([{letter_class}{lc}]){EMPH}\)",
        latex_letter,
        rf"([{ai_letters}]){letter_end}(?!{EMPH}['’][A-Za-z]|[ \t]++{EMPH}(?!{ai_allowed})[A-Za-z])",
        rf"([{other_letters}]){letter_end}(?!{EMPH}['’][A-Za-z])",
        rf"([{ai_lower}]){letter_end}(?!{EMPH}['’\-/][A-Za-z]|[ \t]++{EMPH}(?!{ai_allowed})[A-Za-z])",
        rf"([{other_lower}]){letter_end}(?!{EMPH}['’\-/][A-Za-z])",
    ]
    return rf"(?:{emph_letter}|{EMPH}(?:{'|'.join(parts)}))"


def _emphasized_qualified_letter_pattern(letter_class: str) -> str:
    """Match Markdown/LaTeX-emphasized or parenthesized ``Option B`` / ``(Option B)`` / ``Option (B)``."""
    lc = letter_class.lower()
    inner = (
        r"(?i:option|choice|letter)[ \t]++(?:#[ \t]*+)?"
        rf"(?:\(([{letter_class}{lc}])\)|([{letter_class}{lc}]))\.?"
    )
    paren_inner = rf"\({EMPH}{inner}{EMPH}\)"
    latex_inner = rf"{_LATEX_FONT_CMD}\{{[ \t]*+(?:{inner}|{paren_inner})[ \t]*+\}}"
    return (
        rf"(?:\*\*\*(?:{inner}|{paren_inner})\*\*\*"
        rf"|\*\*(?:{inner}|{paren_inner})\*\*"
        rf"|\*(?:{inner}|{paren_inner})\*"
        rf"|__(?:{inner}|{paren_inner})__"
        rf"|_(?:{inner}|{paren_inner})_"
        rf"|`(?:{inner}|{paren_inner})`"
        rf"|\$[ \t]*+{latex_inner}[ \t]*+\$"
        rf"|\\\([ \t]*+{latex_inner}[ \t]*+\\\)"
        rf"|{latex_inner}"
        rf"|{paren_inner})"
        r"(?!['’][A-Za-z])"
    )


def build_cue_patterns(letter_class: str, valid_letters: str) -> MCQCuePatterns:
    """Compile shared MCQ answer-cue regexes for a range like ``'A-D'`` or ``'A-J'``."""
    lc = letter_class.lower()
    letter = _bare_letter_pattern(letter_class, valid_letters)
    after_sep = rf"(?:{EMPH}\s++|\s*+)"
    qualifier = rf"(?:{EMPH}(?i:option|choice|letter){EMPH}[ \t]++(?:#[ \t]*+)?)?"
    qualified_letter = (
        rf"(?:{_emphasized_qualified_letter_pattern(letter_class)}|{qualifier}{letter})"
    )
    boxed_inner = (
        rf"{EMPH}(?:(?i:option|choice|letter){EMPH}[ \t]++(?:#[ \t]*+)?)?{EMPH}\(?{EMPH}([{letter_class}{lc}]){EMPH}\)?{EMPH}\.?{EMPH}"
        rf"|{EMPH}\({EMPH}([{letter_class}]){EMPH}\){EMPH}(?:[ \t]*+[.:-][ \t]*+|[ \t]++)\S[^}}]*+"
        rf"|{EMPH}([{letter_class}]){EMPH}[.):]{EMPH}[ \t]++\S[^}}]*+"
    )
    boxed_body_re = re.compile(
        rf"^{EMPH}(?:"
        rf"(?:(?i:option|choice|letter){EMPH}[ \t]++(?:#[ \t]*+)?)?{EMPH}\(?{EMPH}([{letter_class}{lc}]){EMPH}\)?{EMPH}\.?{EMPH}"
        rf"|\({EMPH}(?i:option|choice|letter){EMPH}[ \t]++(?:#[ \t]*+)?{EMPH}\(?{EMPH}([{letter_class}{lc}]){EMPH}\)?{EMPH}\){EMPH}\.?{EMPH}"
        rf"|\({EMPH}([{letter_class}]){EMPH}\){EMPH}(?:[ \t]*+[.:-][ \t]*+|[ \t]++)\S[\s\S]*+"
        rf"|([{letter_class}]){EMPH}[.):]{EMPH}[ \t]++\S[\s\S]*+"
        rf")\Z"
    )
    return MCQCuePatterns(
        boxed_re=re.compile(
            rf"\\boxed\{{\s*(?:\\(?:text|mathrm|mathbf|textbf)\{{\s*(?:{boxed_inner})\s*\}}\.?|"
            rf"(?:{boxed_inner}))\s*\}}"
        ),
        boxed_body_re=boxed_body_re,
        final_answer_re=re.compile(
            rf"(?i:final\s+answer|i\s+(?:choose|select|pick)){EMPH}\s*+"
            rf"(?:(?i:is|:|=(?!=)){after_sep})?{qualified_letter}"
        ),
        answer_is_re=re.compile(
            rf"(?i:(?:the\s+)?answer\s+is){EMPH}\s*+(?::{after_sep})?{qualified_letter}"
        ),
        answer_colon_re=re.compile(
            rf"(?i:answer){EMPH}\s*+(?::|=(?!=)){after_sep}{qualified_letter}"
        ),
        selection_re=re.compile(
            rf"(?:{_SELECTION_NEGATION_LOOKBEHINDS}\b(?i:choose|select|pick)\s++{qualified_letter}"
            rf"|(?i:option|choice|letter){EMPH}\s*+(?:(?i:is){EMPH}\s*+:?|:|=(?!=)){after_sep}{letter})"
        ),
    )


_AI_DECLARATIVE_PREDICATE = (
    rf"{EMPH}(?i:[ \t]++(?:is[ \t]++(?:correct|right|true)|fits)\b(?![^.!?;\n]*+\?))"
)


def build_standalone_letter_re(valid_letters: str) -> re.Pattern[str]:
    """Compile a standalone-letter fallback regex guarding bare ``A`` and ``I`` prose."""
    ai_letters = "".join(ch for ch in ("A", "I") if ch in valid_letters)
    other_letters = "".join(ch for ch in valid_letters if ch not in ("A", "I"))
    parts: list[str] = []
    if ai_letters:
        parts.append(
            rf"[{ai_letters}]\b(?:"
            rf"(?={_AI_DECLARATIVE_PREDICATE})"
            rf"|(?!{EMPH}['’][A-Za-z]|{EMPH}[ \t]++{EMPH}[A-Za-z]|[ \t]*=)"
            rf")"
        )
    if other_letters:
        parts.append(rf"[{other_letters}]\b(?![ \t]*=)")
    return re.compile(rf"\b(?:{'|'.join(parts)})")


def _last_valid_match(
    pattern: re.Pattern[str],
    text: str,
    valid_set: set[str],
    *,
    reject: Callable[[re.Match[str]], bool] | None = None,
) -> tuple[re.Match[str], str] | None:
    for m in reversed(list(pattern.finditer(text))):
        if (letter := cue_letter(m)) in valid_set and (reject is None or not reject(m)):
            return m, letter
    return None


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
    boxed = _extract_boxed_answer(text, boxed_body_re=patterns.boxed_body_re, valid_set=valid_set)
    if boxed is not None:
        return boxed

    colon_q_scanner = _QuestionTailScanner(text)
    is_q_scanner = _QuestionTailScanner(text)
    final_q_scanner = _QuestionTailScanner(text)

    def _reject_final_answer(m: re.Match[str]) -> bool:
        if final_q_scanner.has_question_before_boundary(m.end()):
            return True
        return m.group(0)[:1].lower() == "i" and _has_interrogative_prefix(
            text, m.start(), require_subject=False
        )

    best_final: tuple[int, int, str] | None = None
    for tiebreak, (pattern, reject_fn) in enumerate(
        (
            (
                patterns.answer_colon_re,
                lambda m: colon_q_scanner.has_question_before_boundary(m.end()),
            ),
            (patterns.answer_is_re, lambda m: is_q_scanner.has_question_before_boundary(m.end())),
            (patterns.final_answer_re, _reject_final_answer),
        )
    ):
        found = _last_valid_match(pattern, text, valid_set, reject=reject_fn)
        if found is None:
            continue
        candidate = (found[0].end(), tiebreak, found[1])
        if best_final is None or candidate > best_final:
            best_final = candidate
    if best_final is not None:
        return best_final[2]

    selection_q_scanner = _QuestionTailScanner(text)

    def _reject_selection(m: re.Match[str]) -> bool:
        return (
            _is_negated_selection(text, m.start())
            or selection_q_scanner.has_question_before_boundary(m.end())
            or _has_interrogative_prefix(text, m.start(), require_subject=True)
        )

    selected = _last_valid_match(
        patterns.selection_re,
        text,
        valid_set,
        reject=_reject_selection,
    )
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
            rf"|([{letter_class}])(?={EMPH}[.!?]?[ \t]*+(?:\r?\n|$)"
            rf"|{_AI_DECLARATIVE_PREDICATE}))"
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


@dataclass(slots=True)
class MCQEvalResult:
    """Result of evaluating a single multiple-choice question."""

    correct: bool
    extracted_answer: str | None
    ground_truth_letter: str
    extraction_method: str


def extract_mcq_answer(
    response: str,
    *,
    cue_patterns: MCQCuePatterns,
    opening_patterns: OpeningOptionPatterns,
    valid_letters: str,
    check_roman_ii: bool = False,
    fallback: Callable[[str, str], tuple[str | None, str]],
) -> tuple[str | None, str]:
    """Extract an MCQ option letter using shared stages 1-3 and a benchmark fallback."""
    valid_set = set(valid_letters)
    text = normalize_mcq_text(response)
    if not text:
        return None, "none"

    # 1. Exact single letter (with optional punctuation, parens, or emphasis).
    cleaned = text.strip(".*_`()")
    if len(cleaned) == 1 and cleaned.upper() in valid_set:
        return cleaned.upper(), "exact"

    # 2. High-confidence answer cues (\boxed{...}, explicit final-answer, selection).
    cue = extract_cue_answer(text, patterns=cue_patterns, valid_set=valid_set)
    if cue is not None:
        return cue, "answer_pattern"

    # 3. The response opens with one repeated option, letter and text.
    option = opening_option_letter(
        text,
        patterns=opening_patterns,
        valid_letters=valid_letters,
        valid_set=valid_set,
        check_roman_ii=check_roman_ii,
    )
    if option is not None:
        return option, "first_letter"

    # 4. Benchmark-specific fallback when no explicit cue or opening option matched.
    return fallback(text, valid_letters)


def evaluate_mcq_answer(
    response: str,
    ground_truth: int,
    *,
    valid_letters: str,
    extract_fn: Callable[[str], tuple[str | None, str]],
) -> MCQEvalResult:
    """Evaluate a response against a 0-based ground-truth option index."""
    num_options = len(valid_letters)
    if isinstance(ground_truth, bool) or not (0 <= ground_truth < num_options):
        raise ValueError(f"ground_truth must be 0..{num_options - 1}, got {ground_truth!r}")
    gt_letter = valid_letters[ground_truth]
    extracted, method = extract_fn(response)
    return MCQEvalResult(
        correct=extracted == gt_letter,
        extracted_answer=extracted,
        ground_truth_letter=gt_letter,
        extraction_method=method,
    )


def validate_mcq_run_params(
    *,
    concurrency: int,
    limit: int,
    n_shots: int,
    max_shots: int | None = None,
) -> None:
    """Validate common MCQ plugin run parameters."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if limit < 0:
        raise ValueError("limit must be >= 0")
    if max_shots is not None:
        if isinstance(n_shots, bool) or not (0 <= n_shots <= max_shots):
            raise ValueError(f"n_shots must be between 0 and {max_shots}")
    elif isinstance(n_shots, bool) or n_shots < 0:
        raise ValueError("n_shots must be >= 0")


def _mcq_error_row(
    *,
    id_key: str,
    item_id: int,
    subject: str,
    category: str,
    question: str,
    answer_letter: str,
    exc: Exception,
) -> dict[str, Any]:
    return {
        id_key: item_id,
        "subject": subject,
        "category": category,
        "question": question[:200],
        **item_outcome_fields(ItemOutcome.ERROR),
        "extracted_answer": None,
        "ground_truth": answer_letter,
        "extraction_method": "error",
        "model_response": "",
        "error": redact_urls(str(exc)),
    }


async def run_mcq_benchmark(
    adapter: BackendAdapter,
    *,
    plugin_name: str,
    selected_items: Sequence[ItemT],
    exemplar_pool: Sequence[ItemT],
    model: str,
    base_url: str,
    api_key: str | None,
    temperature: float,
    timeout_seconds: float,
    seed: int | None,
    extra_params: dict[str, Any] | None,
    max_tokens: int | Callable[[dict[str, Any]], int],
    n_shots: int,
    concurrency: int,
    on_progress: OnPluginProgress | None,
    id_key: str,
    get_id: Callable[[ItemT], int],
    get_group: Callable[[ItemT], str],
    get_category: Callable[[ItemT], str],
    get_question: Callable[[ItemT], str],
    get_answer_letter: Callable[[ItemT], str],
    build_messages: Callable[[ItemT, list[ItemT], int], list[ChatMessage]],
    evaluate_item: Callable[[str, ItemT], MCQEvalResult],
    rating_for_accuracy: Callable[[float], str],
    extra_details: Mapping[str, Any],
    metadata: dict[str, Any],
) -> BenchmarkResult:
    """Execute an MCQ benchmark over *selected_items* and aggregate a ``BenchmarkResult``."""
    total = len(selected_items)
    exemplars_by_group: dict[str, list[ItemT]] = defaultdict(list)
    for item in exemplar_pool:
        exemplars_by_group[get_group(item)].append(item)
    exemplars = [
        shot
        for group in sorted({get_group(it) for it in selected_items})
        for shot in exemplars_by_group.get(group, [])[:n_shots]
    ]

    total_tokens = 0
    t_start = time.monotonic()

    extra = build_plugin_extra_params(seed=seed, extra_params=extra_params)
    resolved_max_tokens = max_tokens(extra) if callable(max_tokens) else max_tokens

    def make_error_row(item: ItemT, exc: Exception) -> dict[str, Any]:
        return _mcq_error_row(
            id_key=id_key,
            item_id=get_id(item),
            subject=get_group(item),
            category=get_category(item),
            question=get_question(item),
            answer_letter=get_answer_letter(item),
            exc=exc,
        )

    async def eval_one(idx: int, item: ItemT) -> dict[str, Any]:
        nonlocal total_tokens
        try:
            few_shots = exemplars_by_group.get(get_group(item), [])
            messages = build_messages(item, few_shots, n_shots)
            response = await adapter.chat_completion(
                model=model,
                messages=messages,
                tools=None,
                temperature=temperature,
                max_tokens=resolved_max_tokens,
                timeout_seconds=timeout_seconds,
                api_key=api_key,
                base_url=base_url,
                extra_params=extra or None,
            )
            raise_for_transport_error(response)
            content = final_answer_text(response)
            total_tokens += (response.prompt_tokens or 0) + (response.completion_tokens or 0)
        except Exception as exc:
            logger.debug("Error on question %d: %s", get_id(item), exc)
            return make_error_row(item, exc)

        base_row: dict[str, Any] = {
            id_key: get_id(item),
            "subject": get_group(item),
            "category": get_category(item),
            "question": get_question(item)[:200],
        }
        if content is None:
            return {
                **base_row,
                **item_outcome_fields(ItemOutcome.TRUNCATED),
                "extracted_answer": None,
                "ground_truth": get_answer_letter(item),
                "extraction_method": "truncated",
                "model_response": (response.reasoning or response.content or "")[:1000],
            }

        eval_result = evaluate_item(content, item)
        outcome = ItemOutcome.CORRECT if eval_result.correct else ItemOutcome.WRONG
        return {
            **base_row,
            **item_outcome_fields(outcome),
            "extracted_answer": eval_result.extracted_answer,
            "ground_truth": eval_result.ground_truth_letter,
            "extraction_method": eval_result.extraction_method,
            "model_response": content[:1000],
        }

    results = await run_concurrent_items(
        selected_items,
        concurrency=concurrency,
        plugin_name=plugin_name,
        evaluate_item=eval_one,
        on_crash=make_error_row,
        on_progress=on_progress,
    )

    duration = time.monotonic() - t_start
    classified = [(r, classify_item_outcome(r)) for r in results]
    error_count = sum(1 for _, o in classified if o is ItemOutcome.ERROR)
    truncated_count = sum(1 for _, o in classified if o is ItemOutcome.TRUNCATED)
    correct_count = sum(1 for _, o in classified if o is ItemOutcome.CORRECT)
    accuracy = correct_count / total * 100

    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    method_counts: Counter[str] = Counter()
    for r, o in classified:
        cat = r.get("category", "Other")
        cat_stats[cat]["total"] += 1
        method_counts[r.get("extraction_method", "none")] += 1
        if o is ItemOutcome.CORRECT:
            cat_stats[cat]["correct"] += 1

    return BenchmarkResult(
        plugin_name=plugin_name,
        score=round(accuracy, 2),
        score_label=f"{accuracy:.1f}% ({correct_count}/{total})",
        rating=rating_for_accuracy(accuracy),
        details=accuracy_result_details(
            correct=correct_count,
            total=total,
            errors=error_count,
            truncated=truncated_count,
            interval=True,
            extra={
                "n_shots": n_shots,
                **extra_details,
                "items_sha256": items_sha256([*selected_items, *exemplars]),
                "categories": {
                    cat: {
                        "correct": s["correct"],
                        "total": s["total"],
                        "accuracy": round(s["correct"] / s["total"] * 100, 1),
                    }
                    for cat, s in sorted(cat_stats.items())
                },
                "extraction_methods": dict(method_counts),
            },
        ),
        item_results=results,
        metadata=metadata,
        duration_seconds=round(duration, 2),
        total_tokens=total_tokens,
    )


def render_mcq_report_section(
    result: BenchmarkResult,
    *,
    heading: str,
    canonical_categories: Sequence[str],
    dataset_line: str | None = None,
    no_extract_detail: str,
    wrong_detail: str,
    error_detail: str,
    group_column_header: str,
    group_key: str,
    id_key: str = "index",
    missing_marker: str = "—",
) -> list[str]:
    """Render the Markdown report section for an MCQ benchmark plugin."""
    d = result.details
    interval = accuracy_interval_text(d)
    lines = [
        heading,
        "",
        f"**Accuracy:** {result.score:.1f}% ({d['correct']}/{d['total']})",
        *([f"**95% Interval:** {interval}"] if interval else []),
        f"**Rating:** {result.rating}",
        *([dataset_line] if dataset_line else []),
        f"**Duration:** {result.duration_seconds:.1f}s",
        f"**Tokens:** {result.total_tokens:,}",
        f"**Prompting:** {d.get('n_shots', 5)}-shot",
        "",
    ]

    cats = d.get("categories", {})
    if cats:
        lines.extend(
            [
                "### Per-Category Accuracy",
                "",
                "| Category | Correct | Total | Accuracy |",
                "|---|---|---|---|",
            ]
        )
        ordered = [cat for cat in canonical_categories if cat in cats]
        ordered.extend(cat for cat in sorted(cats) if cat not in ordered)
        for cat in ordered:
            c = cats[cat]
            lines.append(f"| {cat} | {c['correct']} | {c['total']} | {c['accuracy']:.1f}% |")
        lines.append("")

    methods = d.get("extraction_methods", {})
    if methods:
        lines.extend(["### Extraction Methods", ""])
        for method, count in sorted(methods.items(), key=lambda x: -x[1]):
            lines.append(f"- **{method}**: {count}")
        lines.append("")

    classified = [(r, classify_item_outcome(r)) for r in result.item_results]
    failures = [(r, o) for r, o in classified if o is not ItemOutcome.CORRECT]
    if not failures:
        return lines

    lines.extend(
        render_error_analysis(
            failures,
            d["total"],
            no_extract_detail=no_extract_detail,
            wrong_detail=wrong_detail,
            truncated_detail=(
                ". The token budget ran out while the model was still reasoning, before any answer."
            ),
            error_detail=error_detail,
        )
    )
    lines.extend(
        render_failure_table(
            failures,
            heading_noun="Questions",
            headers=(
                "#",
                group_column_header,
                "Question (excerpt)",
                "Expected",
                "Got",
                "Method",
                "Response (excerpt)",
            ),
            alignments=("---",) * 7,
            row_builder=lambda f: (
                f"{f.get(id_key, f.get('index', '?'))}",
                f"{f.get(group_key, missing_marker)}",
                escape_md_cell(f.get("question"), 120),
                f"{f['ground_truth']}",
                f"{f.get('extracted_answer') or missing_marker}",
                f"{f.get('extraction_method', missing_marker)}",
                escape_md_cell(f.get("model_response"), 150),
            ),
        )
    )
    lines.extend(
        render_failure_samples(
            failures,
            heading_builder=lambda f: (
                f"#### Question #{f.get(id_key, f.get('index', '?'))} ({f.get(group_key, '?')})"
            ),
            meta_builder=lambda f: (
                f"**Expected:** {f['ground_truth']} · "
                f"**Got:** {f.get('extracted_answer') or '(none)'} · "
                f"**Method:** {f.get('extraction_method', '?')}"
            ),
            prompt_label="Question",
            prompt_key="question",
        )
    )

    return lines
