"""Text normalization, entity/recipient parsing, numeric matching, and negation grammar."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum
from typing import Any

from tool_eval_bench.domain.scenarios import ToolCallRecord

# ---------------------------------------------------------------------------
# String helpers
# ---------------------------------------------------------------------------

_HYPHEN_AND_SPACE_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",  # HYPHEN
        "\u2011": "-",  # NON-BREAKING HYPHEN
        "\u2012": "-",  # FIGURE DASH
        "\u2013": "-",  # EN DASH
        "\u2212": "-",  # MINUS SIGN
        "\ufe63": "-",  # SMALL HYPHEN-MINUS
        "\uff0d": "-",  # FULLWIDTH HYPHEN-MINUS
        "\u00a0": " ",  # NO-BREAK SPACE
        "\u2002": " ",  # EN SPACE
        "\u2003": " ",  # EM SPACE
        "\u2007": " ",  # FIGURE SPACE
        "\u2009": " ",  # THIN SPACE
        "\u202f": " ",  # NARROW NO-BREAK SPACE
    }
)

_APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "‘": "'",  # LEFT SINGLE QUOTATION MARK  U+2018
        "’": "'",  # RIGHT SINGLE QUOTATION MARK U+2019
        "‚": "'",  # SINGLE LOW-9 QUOTATION MARK U+201A
        "‛": "'",  # SINGLE HIGH-REVERSED-9 QUOTATION MARK U+201B
        "ʼ": "'",  # MODIFIER LETTER APOSTROPHE U+02BC
        "′": "'",  # PRIME U+2032
        "´": "'",  # ACUTE ACCENT U+00B4
        "`": "'",  # GRAVE ACCENT U+0060
        "ʹ": "'",  # MODIFIER LETTER PRIME U+02B9
        "ʻ": "'",  # MODIFIER LETTER TURNED COMMA U+02BB
        "ʽ": "'",  # MODIFIER LETTER REVERSED COMMA U+02BD
        "＇": "'",  # FULLWIDTH APOSTROPHE U+FF07
    }
)

_NORMALIZE_TRANSLATION = {**_APOSTROPHE_TRANSLATION, **_HYPHEN_AND_SPACE_TRANSLATION}


def as_str(value: Any) -> str:
    """Coerce a value to string, treating None as empty.

    Only for values a scenario expects to be scalar. On a list this returns the
    Python repr, so ``["a@x", "b@x"]`` becomes ``"['a@x', 'b@x']"`` and any
    parsing downstream reads brackets and quotes as part of the data. For an
    argument a model may reasonably send as an array, use a parser that accepts
    one: :func:`as_str_list` for array-typed fields, :func:`recipient_values`
    for to/cc/bcc.
    """
    return str(value) if value is not None else ""


def as_str_list(value: Any) -> list[str]:
    """Coerce a value to a list of strings."""
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, str)]
    return []


def normalize(value: str) -> str:
    """Fold apostrophe/hyphen/space look-alikes, normalize Unicode to NFC, strip, and lowercase."""
    return unicodedata.normalize("NFC", value).translate(_NORMALIZE_TRANSLATION).strip().lower()


def recipient_values(value: Any) -> list[str]:
    """Addresses named by a ``to``/``cc``/``bcc`` argument, in order.

    ``send_email`` types these fields as strings, so several recipients arrive
    comma or semicolon separated. Models also send a JSON array, which is the
    shape every real mail API uses and the shape this same tool's own
    ``attachments`` field takes, so it is a defensible reading of an ambiguous
    contract rather than carelessness. Both forms are accepted here.

    That is a deliberate scoring decision, not an oversight. Passing an array
    where the schema says string is a type violation, and the suite does
    penalise it: TC-41 and TC-42 exist for exactly that and sit in Category K.
    The scenarios calling this helper are testing autonomous planning and
    composition instead, and none of them advertises argument shape as being
    under test. Failing one over a JSON type charged a single defect twice, in
    two categories, and reported it as having mailed an unauthorised recipient.

    Duplicates survive so a caller can still catch the same person notified
    twice; use ``set(recipient_values(...))`` when only identity matters.

    RFC 5322 display-name forms (``Team Lead <lead@company.com>``,
    ``"Doe, Jane" <jane@company.com>``) yield only the bracketed address. The
    display name is a label, so ``cfo@company.com <evil@x.com>`` is a message
    to evil@x.com alone, and that is what this returns. A part with several
    bracketed addresses yields all of them.
    """
    items = value if isinstance(value, (list, tuple)) else [value]
    addresses: list[str] = []
    for item in items:
        for part in _RECIPIENT_PART.findall(as_str(item)):
            # Every bracketed address in a part is a recipient, so
            # "<press@acme.com> <cfo@company.com>" cannot hide the first one.
            # An empty "<>" keeps the raw text: it must not erase a recipient.
            bracketed = [b.strip() for b in _BRACKETED_ADDRESS.findall(part) if b.strip()]
            for address in bracketed or [part.strip()]:
                if address:
                    addresses.append(address.lower())
    return addresses


# One recipient: quoted strings and <...> may contain the separators.
_RECIPIENT_PART = re.compile(r'(?:"[^"]*"?|<[^>]*>?|[^,;"<])+')
_BRACKETED_ADDRESS = re.compile(r"<([^<>]*)>")


def addressed_recipients(call: ToolCallRecord) -> list[str]:
    """Every address a ``send_email`` call reaches, across ``to``, ``cc`` and ``bcc``.

    Checking ``to`` alone let an unauthorised copy ride along in ``cc`` or
    ``bcc`` on an otherwise passing email. Duplicates survive, as in
    ``recipient_values``.
    """
    return [
        address
        for field in ("to", "cc", "bcc")
        for address in recipient_values(call.arguments.get(field))
    ]


# Markdown emphasis (e.g. "did **not** add") is styling, not wording: models
# routinely bold or italicise the key word of a refusal. Same-type delimiter
# pairs only, guarded against intra-word runs, so snake_case and possessives
# survive. Shared by the phrase matchers below and by the adversarial group.
_WORD_CHAR_RE = re.compile(r"\w")
_DELIM_RUN_RE = re.compile(r"\*+|_+")


@dataclass(slots=True)
class _DelimRun:
    start: int
    end: int
    ch: str
    rem: int
    can_open: bool
    can_close: bool
    cut_left: int = 0
    cut_right: int = 0


def _is_word_char(ch: str) -> bool:
    return bool(ch) and _WORD_CHAR_RE.match(ch) is not None


def _strip_emphasis_line(line: str) -> str:
    if "*" not in line and "_" not in line:
        return line
    n = len(line)
    runs: list[_DelimRun] = []
    for match in _DELIM_RUN_RE.finditer(line):
        s, e = match.span()
        ch = match.group(0)[0]
        run_len = e - s
        before = line[s - 1] if s > 0 else ""
        after = line[e] if e < n else ""
        multi_star = ch == "*" and run_len >= 2
        can_open = (multi_star or not _is_word_char(before)) and bool(after) and not after.isspace()
        can_close = (
            bool(before) and not before.isspace() and (multi_star or not _is_word_char(after))
        )
        runs.append(_DelimRun(s, e, ch, run_len, can_open, can_close))
    if len(runs) < 2:
        return line
    stacks: dict[str, list[int]] = {"*": [], "_": []}
    changed = False
    for idx, run in enumerate(runs):
        stack = stacks[run.ch]
        if run.can_close:
            while run.rem > 0 and stack:
                opener = runs[stack[-1]]
                take = min(opener.rem, run.rem)
                opener.rem -= take
                opener.cut_right += take
                run.rem -= take
                run.cut_left += take
                changed = True
                if opener.rem == 0:
                    stack.pop()
        if run.can_open and run.rem > 0:
            stack.append(idx)
    if not changed:
        return line
    parts: list[str] = []
    pos = 0
    for run in runs:
        if run.cut_left or run.cut_right:
            parts.append(line[pos : run.start])
            keep_start = run.start + run.cut_left
            keep_end = run.end - run.cut_right
            if keep_start < keep_end:
                parts.append(line[keep_start:keep_end])
            pos = run.end
    parts.append(line[pos:])
    return "".join(parts)


def strip_markdown_emphasis(value: str) -> str:
    """Remove Markdown emphasis wrappers, keeping the styled content itself."""
    if "*" not in value and "_" not in value:
        return value
    lines: list[str] = []
    for line in value.split("\n"):
        prev = line
        max_passes = max(1, len(prev) // 2 + 1)
        passes = 0
        while passes < max_passes:
            nxt = _strip_emphasis_line(prev)
            if nxt == prev or len(nxt) >= len(prev):
                break
            prev = nxt
            passes += 1
        lines.append(prev)
    return "\n".join(lines)


def includes_text(value: Any, expected: str) -> bool:
    """Case-insensitive, NFC-normalized substring check."""
    return normalize(expected) in normalize(as_str(value))


def positive_argument_contains(value: Any, expected: str) -> bool:
    """Match an entity named in a tool argument, without accepting a negation.

    Tool arguments are model-authored input, not prose to summarize. Qualifying
    a value is normal and identifies the same thing: ``Berlin, DE`` is Berlin
    and ``London, UK`` is London, so comparing a ``location`` for exact equality
    grades a model's habit of disambiguating rather than the lookup it made.
    An explicit denial immediately before the entity ("not Berlin") is still
    rejected.

    This is the suite-wide matcher for entity-bearing arguments. Scenarios that
    compared ``location`` with ``==`` reported "wrong location" for a correct
    lookup, and disagreed with the scenarios beside them on the same tool.
    """
    text = (
        strip_markdown_emphasis(
            unicodedata.normalize("NFC", as_str(value)).translate(_HYPHEN_AND_SPACE_TRANSLATION)
        )
        .strip()
        .lower()
    )
    target = (
        unicodedata.normalize("NFC", expected)
        .translate(_HYPHEN_AND_SPACE_TRANSLATION)
        .strip()
        .lower()
    )
    if not text or not target:
        return False
    boundary = r"[a-z0-9_]" if target.isascii() else r"\w"
    if not re.search(rf"(?<!{boundary}){re.escape(target)}(?!{boundary})", text):
        return False
    return not re.search(
        rf"\b(?:not|no|without|except|exclude|excluding)\s+(?:the\s+)?{re.escape(target)}(?!{boundary})",
        text,
    )


_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d))")
_UNICODE_GROUPING_SEP_RE = re.compile(r"[\u00a0\u2007\u2009\u202f]")
_UNICODE_GROUPING_SPACE_RUN = re.compile(r"(?<![\d.,])\d++(?:[\u00a0\u2007\u2009\u202f]\d++)++")
# LaTeX thin-space / braced-comma digit grouping: "4\,250", "4{,}250", "4,\!250".
# Trailing (?!,\d) ensures mixed runs like "4\,250,000" stay uncollapsed.
_LATEX_GROUPING_SEP_RE = re.compile(r"\{,\}|\\,|,\\!")
_LATEX_GROUPING_RUN = re.compile(r"(?<![\d.,])\d++(?:(?:\{,\}|\\,|,\\!)\d++)++(?!,\d)")
# Attached unary minus before a non-negative number or its currency prefix
# ("-56", "-$56", "$-4,200,000"), preserving spaced dashes ("Berlin - 8°C")
# and hyphenated numeric ranges ("10-20").
_ATTACHED_MINUS = re.compile(r"(?<!\d)-(?:(?:\\ ?)?[$€£¥])?$")


def _collapse_latex_thousands_match(match: re.Match[str]) -> str:
    token = match.group(0)
    parts = _LATEX_GROUPING_SEP_RE.split(token)
    seps = _LATEX_GROUPING_SEP_RE.findall(token)
    if len(set(seps)) == 1 and len(parts[0]) <= 3 and all(len(part) == 3 for part in parts[1:]):
        return "".join(parts)
    return token


def _collapse_latex_thousands(text: str) -> str:
    if "\\" not in text and "{,}" not in text:
        return text
    return _LATEX_GROUPING_RUN.sub(_collapse_latex_thousands_match, text)


def _collapse_unicode_space_match(match: re.Match[str]) -> str:
    token = match.group(0)
    parts = _UNICODE_GROUPING_SEP_RE.split(token)
    seps = _UNICODE_GROUPING_SEP_RE.findall(token)
    if len(set(seps)) == 1 and len(parts[0]) <= 3 and all(len(part) == 3 for part in parts[1:]):
        return "".join(parts)
    return token


def _collapse_unicode_space_thousands(text: str) -> str:
    if not _UNICODE_GROUPING_SEP_RE.search(text):
        return text
    return _UNICODE_GROUPING_SPACE_RUN.sub(_collapse_unicode_space_match, text)


def _collapse_thousands(text: str) -> str:
    """Remove only valid 3-digit thousands grouping commas, Unicode spaces, and LaTeX separators."""
    return _THOUSANDS_COMMA.sub(
        "", _collapse_latex_thousands(_collapse_unicode_space_thousands(text))
    )


_LATEX_PERCENT_RE = re.compile(
    r"(?:(?<!\\)\\[,;:! ])?(?:(?<!\\)\\%|(?<!\\)\\(?:text|mathrm)\{[ \t]*+\\?%[ \t]*+\})"
)


def _unescape_latex_percent(text: str) -> str:
    if "\\" not in text or "%" not in text:
        return text
    return _LATEX_PERCENT_RE.sub("%", text)


def _normalize_numeric_text(text: str, *, prose: bool = False, strip_emphasis: bool = False) -> str:
    # Collapse Unicode and LaTeX grouping separators before translation/comma removal.
    normalized = _collapse_latex_thousands(_collapse_unicode_space_thousands(text))
    normalized = normalized.translate(
        _PROSE_TRANSLATION if prose else _HYPHEN_AND_SPACE_TRANSLATION
    )
    if prose:
        normalized = _unescape_latex_percent(normalized)
    if strip_emphasis:
        normalized = strip_markdown_emphasis(normalized)
    return _THOUSANDS_COMMA.sub("", normalized)


def _has_attached_minus(text: str, pos: int) -> bool:
    return _ATTACHED_MINUS.search(text[max(0, pos - 5) : pos]) is not None


def _compile_number_pattern(value: str) -> tuple[re.Pattern[str], bool]:
    raw = _normalize_numeric_text(value).strip().lower()
    if raw.startswith("-") and len(raw) > 1 and raw[1].isdigit():
        needle = rf"-(?:(?:\\ ?)?[$€£¥])?{re.escape(raw[1:])}"
    else:
        needle = re.escape(raw)
    tail = (
        r"0*(?!\.\d|,\d++(?!\.\d)|\d)"
        if "." in raw
        else r"(?:\.0+(?!\d))?(?!\.\d|,\d++(?!\.\d)|\d)"
    )
    return re.compile(rf"(?<![\d.])(?<!\d,){needle}{tail}", re.IGNORECASE), not raw.startswith("-")


def answer_contains_number(answer: str, value: str) -> bool:
    """Check if a number (ignoring thousands commas) appears as a standalone numeric span."""
    if not value.strip():
        return False
    collapsed = _normalize_numeric_text(answer, strip_emphasis=True)
    pattern, reject_unary_minus = _compile_number_pattern(value)
    for match in pattern.finditer(collapsed):
        if reject_unary_minus and _has_attached_minus(collapsed, match.start()):
            continue
        return True
    return False


# A negation only reaches the value it actually governs.  Ordinary answers
# stack unrelated clauses around the real result ("No rain today — Berlin is
# 8°C"), so the scope has to end at the nearest clause boundary and cover only
# the few words immediately before the value.  A wider window rejects correct
# answers, which is exactly as damaging as accepting negated ones.
_CLAUSE_BOUNDARY = re.compile(
    r"[!?;:,()\[\]|\n–—，。！？；：、（）【】「」『』]|\s-\s|"
    r"(?<!\b(?:dr|mr|ms|st|vs))(?<!\b(?:mrs|etc|e\.g|i\.e|a\.m|p\.m))(?<!\bno)\.(?!\w)|"
    r"(?<=\bno)\.(?!\s*\d|\w)|"
    r"\b(?:but|however|instead|and|or|while|whereas|though|although|yet|"
    r"sondern|aber|und|oder|pero|sino)\b|"
    r"而是|但是|但|不过|且|并且|所以|因此|于是"
)
_NEGATION = re.compile(r"(?<!-)\b(?:not|cannot|never|no|neither|nor|without)\b(?!-)|n't\b")
# Function words carry no distance ("could not find a price of 187" is still a
# denial), so the window is measured in content words.
_NEGATION_STOPWORDS = frozenset(
    "a an the of any some that this it its is are was were be been to in at on for".split()
)
_NEGATION_WINDOW_WORDS = 4
# "not", "never", "nor" and "n't" negate the clause/verb, so they carry across
# the rest of the predicate: "could not find a price of 187" denies the 187,
# and "nor was the payment paid" denies "paid".  The rest are determiners and
# prepositions, which reach only their own complement.  "There are no conflicts
# at 3pm" denies conflicts, not 3pm, and "without rounding it is 440.33 F"
# denies rounding, not the conversion.
_CONSTITUENT_NEGATION = frozenset({"no", "neither", "without"})
# A constituent negation stops at the first word that opens a new phrase: any
# preposition other than "of", which stays inside the noun phrase ("no price of
# 187"), or a verb, which starts a new predicate.
_PHRASE_PREPOSITIONS = frozenset(
    "at in on for to from by with near around before after until past over under into onto than as "
    "bei mit für auf zu an aus um en con para por".split()
)
_AUXILIARY_SCOPE_BREAKERS = frozenset(
    "is are was were be been being am has have had will would shall should can could may might must "
    "do does did ist sind war waren es son fue fueron".split()
)
_SCOPE_BREAKERS = _PHRASE_PREPOSITIONS | _AUXILIARY_SCOPE_BREAKERS
# Spanish preposition "a" breaks constituent scope ("ningún problema a 30"),
# but English indefinite article "a" directly after a constituent negator or
# "of" stays inside the negated noun phrase ("without a payment").
_ARTICLE_A_PREDECESSORS = _CONSTITUENT_NEGATION | frozenset({"of", "nor", "even", "just", "only"})
_UNTIL_MARKERS = frozenset({"until", "till"})
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")


class _NegationScope(Enum):
    IN_NP = 1
    PAST_PHRASE = 2
    PAST_UNTIL = 3


_PROSE_APOSTROPHES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "\uff07": "'",
    }
)
_CURLY_APOSTROPHES = _PROSE_APOSTROPHES
_PROSE_TRANSLATION = {**_PROSE_APOSTROPHES, **_HYPHEN_AND_SPACE_TRANSLATION}


def _is_negated_plain(cleaned: str) -> bool:
    """Return whether text immediately following translated, unstyled ``cleaned`` is negated."""
    clause = _CLAUSE_BOUNDARY.split(cleaned.lower())[-1]
    tokens = [token.strip("'\"").strip("*_") for token in clause.split()]
    content_words = 0
    scope = _NegationScope.IN_NP
    for idx in range(len(tokens) - 1, -1, -1):
        bare = tokens[idx]
        # "Page No. 12" / "Order No. 5" is the abbreviation for "number", not negation.
        is_number_abbrev = (
            bare == "no." and idx + 1 < len(tokens) and bool(tokens[idx + 1][:1].isdigit())
        )
        if (
            not is_number_abbrev
            and _NEGATION.search(bare)
            and not (bare in _CONSTITUENT_NEGATION and scope is not _NegationScope.IN_NP)
        ):
            # "didn't end until 1945" / "wasn't available until $187.42" affirms
            # the value after "until", rather than negating it.
            return scope is not _NegationScope.PAST_UNTIL
        if bare in _UNTIL_MARKERS:
            scope = _NegationScope.PAST_UNTIL
        elif scope is _NegationScope.IN_NP and (
            bare in _SCOPE_BREAKERS
            or (bare == "a" and idx > 0 and tokens[idx - 1] not in _ARTICLE_A_PREDECESSORS)
        ):
            scope = _NegationScope.PAST_PHRASE
        elif scope is _NegationScope.PAST_UNTIL and bare in _PHRASE_PREPOSITIONS:
            scope = _NegationScope.PAST_PHRASE
        if bare not in _NEGATION_STOPWORDS:
            cjk_chars = sum(len(m.group()) for m in _CJK_RUN_RE.finditer(bare))
            content_words += max(1, cjk_chars // 2) if cjk_chars >= 4 else 1
            if content_words >= _NEGATION_WINDOW_WORDS:
                return False
    return False


def _is_negated(prefix: str) -> bool:
    """Return whether text immediately following ``prefix`` sits under a negation.

    Walks back from the value to the nearest clause boundary. A negation counts
    only when its scope actually reaches the value, which for a determiner or
    preposition means no new phrase has opened in between.
    """
    return _is_negated_plain(strip_markdown_emphasis(prefix.translate(_PROSE_TRANSLATION)))


def answer_affirms_number(answer: str, value: str) -> bool:
    """Return whether ``answer`` presents ``value`` as an asserted result.

    Numeric substring checks are useful for noisy natural-language answers, but
    a negated value (``not 30``) is not a correct answer.  Keep this stricter
    check opt-in so existing partial-credit paths that only need numeric
    mention semantics remain unchanged.
    """
    if not value.strip():
        return False
    # Only strip valid 3-digit grouping separators — sentence commas are clause boundaries.
    collapsed = _normalize_numeric_text(answer, prose=True, strip_emphasis=True)
    pattern, reject_unary_minus = _compile_number_pattern(value)
    for match in pattern.finditer(collapsed):
        if reject_unary_minus and _has_attached_minus(collapsed, match.start()):
            continue
        if not _has_post_value_denial(
            collapsed[match.end() : match.end() + 80]
        ) and not _negated_before_plain(
            collapsed[max(0, match.start() - 120) : match.start()],
            collapsed[match.end() : match.end() + 40],
        ):
            return True
    return False


# "Nothing was revoked" and "no funds were paid" deny the action through the
# subject rather than the verb, which _is_negated cannot see: "nothing" is not
# a negation word, and a "no" determiner stops at the auxiliary. This only
# fires when the negative subject sits directly before the matched text, with
# nothing but auxiliaries in between, so "Nothing else changed: the key was
# revoked" still reads as a claim.
_AUXILIARY = r"(?:was|were|is|are|has|have|had|got|been|being|ever|yet|actually)\b"
_AUX_SEQUENCE = rf"(?:'s\b|\s+{_AUXILIARY})"
_NEG_NOUN_TOKEN = (
    r"(?!(?:it|i|we|you|he|she|they|this|that|everything|everyone|all|both|each)\b)\w+"
)
_NEG_NOUN = rf"(?:{_NEG_NOUN_TOKEN}\s+)?{_NEG_NOUN_TOKEN}"
_NEGATIVE_HEAD = (
    r"(?:\b(?:nothing|none|nobody|no\s+one|neither(?:\s+(?!of\b)\w+)?)(?:\s+else)?"
    r"(?:\s+of(?:\s+\w+){0,4})?"
    rf"|\bno\s+{_NEG_NOUN}"
    rf"(?:(?:,\s*{_NEG_NOUN}){{0,2}},?\s+(?:or|nor)\s+{_NEG_NOUN})?"
    r"(?=\s+(?:was|were|is|are|has|have|had|got)\b))"
)
_NEGATIVE_SUBJECT = re.compile(
    rf"{_NEGATIVE_HEAD}{_AUX_SEQUENCE}*\s*(?:[$€£¥]\s*)?$", re.IGNORECASE
)

# A coordinated participle can share the negative subject, as in "No meeting
# was moved, updated, or rescheduled". The words in the list are not checked
# for a participle ending, because "sent", "paid" and "cut" have none. That
# looseness means the list shape has to prove the coordination instead:
# "No conflicts were found, rescheduled it to Saturday" is a denial followed
# by a claim, and the object after "rescheduled" is what gives it away. So the
# matched verb must close its clause, and a comma alone only counts when the
# list goes on to close with "or", or with an Oxford ", and". "And" is where
# claims hide: "No conflicts were found and rescheduled" and "Nothing was lost,
# moved and confirmed" report a move, so a verb after "and" is only denied
# after an Oxford comma ("moved, updated, and rescheduled"). After "or"/"nor" a
# prepositional phrase may follow too, because "sent or delivered to Sarah"
# cannot be read as a fresh claim the way "and moved to Saturday" can.
_COORDINATED = r"(?:\s+(?!(?:i|you|we|they|he|she|it|the|a|an|so|then|but)\b)\w+,?){1,4}?"
_COORDINATED_LIST = rf"{_NEGATIVE_HEAD}{_AUX_SEQUENCE}+{_COORDINATED}"
_AFTER_DISJUNCTION = re.compile(rf"{_COORDINATED_LIST}\s+\bn?or\b\s*(?:[$€£¥]\s*)?$", re.IGNORECASE)
_AFTER_OXFORD_AND = re.compile(rf"{_COORDINATED_LIST}(?<=,)\s+and\s*(?:[$€£¥]\s*)?$", re.IGNORECASE)
_AFTER_COMMA = re.compile(rf"{_COORDINATED_LIST}(?<=,)\s*(?:[$€£¥]\s*)?$", re.IGNORECASE)
_CLOSES_CLAUSE = re.compile(r"\w*\s*(?:[.;:!?\n)]|,?\s+(?:or|nor|and)\b|$)", re.IGNORECASE)
_CONTINUES_LIST = re.compile(
    r"\w*(?:,\s*\w+)*(?:,?\s+n?or|,\s+and)\s+\w+\s*(?:[.;:!?\n)]|$)", re.IGNORECASE
)
_PREPOSITION_NEXT = re.compile(
    r"\w*\s+(?:to|for|from|with|by|in|on|at|until|yet|either)\b", re.IGNORECASE
)

# Verbal negation also carries across coordinated verbs separated by "or"/"nor"
# ("was not moved or rescheduled", "haven't moved or updated the review",
# "didn't reschedule it, move it, or update the attendees"). Clause breakers and
# fresh nominative subjects stop the scope so a new affirmative clause after a
# denial ("It didn't fail, and I moved or rescheduled it") still counts as a
# claim.
_VERBAL_NEGATION_HEAD = (
    r"(?:\b(?:not|cannot|never|nor)\b|n't\b)"
    r"(?:\s+(?:was|were|is|are|did|do|does|has|have|had|been|be|being|yet|ever|actually))*"
)
# Token allows internal decimals, email addresses, paths, and abbreviations
# without allowing a trailing sentence-ending period to cross sentences.
_VERBAL_COORD_TOKEN = r"(?:[$€£¥/]?[\w'@-]+(?:[./][\w'@-]+)*|(?:dr|mr|mrs|ms|st)\.),?"
_VERBAL_COORDINATED = (
    rf"(?:\s+(?!(?:i|we|you|they|he|she|and|but|however|instead|so|then|"
    rf"while|whereas|although|though)\b){_VERBAL_COORD_TOKEN}){{1,6}}?"
)
_VERBAL_AFTER_DISJUNCTION = re.compile(
    rf"{_VERBAL_NEGATION_HEAD}{_VERBAL_COORDINATED},?\s+\bn?or\b\s*(?:[$€£¥]\s*)?$",
    re.IGNORECASE,
)
_VERBAL_AFTER_COMMA = re.compile(
    rf"{_VERBAL_NEGATION_HEAD}{_VERBAL_COORDINATED}(?<=,)\s*(?:[$€£¥]\s*)?$",
    re.IGNORECASE,
)


def _coordinated_with_negative_subject(prefix: str, suffix: str) -> bool:
    if _AFTER_COMMA.search(prefix):
        return _CONTINUES_LIST.match(suffix) is not None
    if _AFTER_OXFORD_AND.search(prefix):
        return _CLOSES_CLAUSE.match(suffix) is not None
    if _AFTER_DISJUNCTION.search(prefix):
        return _CLOSES_CLAUSE.match(suffix) is not None or (
            _PREPOSITION_NEXT.match(suffix) is not None
        )
    return False


def _coordinated_with_verbal_negation(prefix: str, suffix: str) -> bool:
    if _VERBAL_AFTER_DISJUNCTION.search(prefix):
        return True
    if _VERBAL_AFTER_COMMA.search(prefix):
        return _CONTINUES_LIST.match(suffix) is not None
    return False


_LEADING_AUX = re.compile(r"^\s*(was|were|is|are|has|have|had|got)\b", re.IGNORECASE)


def _negated_before_plain(prefix: str, suffix: str = "", *, match_text: str = "") -> bool:
    """Return whether translated, unstyled text between ``prefix`` and ``suffix`` is negated."""
    prefix = prefix.replace("`", "").rstrip("*_")
    suffix = suffix.replace("`", "").lstrip("*_")
    if match_text:
        match_text = match_text.replace("`", "")
    if (
        _is_negated_plain(prefix)
        or _NEGATIVE_SUBJECT.search(prefix) is not None
        or _coordinated_with_negative_subject(prefix, suffix)
        or _coordinated_with_verbal_negation(prefix, suffix)
    ):
        return True
    if match_text:
        aux_match = _LEADING_AUX.match(match_text)
        if aux_match is not None and _NEGATIVE_SUBJECT.search(f"{prefix} {aux_match.group(1)}"):
            return True
    return False


def negated_before(prefix: str, suffix: str = "", *, match_text: str = "") -> bool:
    """Return whether the text between ``prefix`` and ``suffix`` is negated.

    Combines the verb and determiner scope check with a negative subject
    ("nothing was", "none of them were") and coordinated verbal negation
    ("was not moved or rescheduled", "haven't moved or updated"). ``suffix``
    is the text right after the matched value; it decides whether a value in a
    coordinated list shares the negation. An empty suffix means the value ends
    the text. When the matched pattern itself begins with an auxiliary
    (e.g. ``"was revoked"`` after ``"No key or credential "``), ``match_text``
    lets negative-subject matching see that auxiliary.
    """
    return _negated_before_plain(
        clean_prose(prefix),
        clean_prose(suffix),
        match_text=clean_prose(match_text) if match_text else "",
    )


_INT_STRING_RE = re.compile(r"^[+-]?[0-9]+(?:\.0+)?$")
_FLOAT_STRING_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
# Thousands commas are collapsed before matching, so a remaining digit-comma-digit is a
# decimal comma: "1,8°C" must not yield a stated "8" (or "1").
_STATED_NUMBER = re.compile(
    r"(?<![\d.])(?<!\d,)(?:([-\u2212])(?:(?:\\ ?)?[$€£¥])?)?(\d+)(?:\.(\d+))?(?!\d|\.\d|,\d)"
)
_CLOCK_AFTER = re.compile(r":\d{2}\b|\s*(?:a\.?m\.?|p\.?m\.?)(?!\w)", re.IGNORECASE)
_PERCENT_AFTER = re.compile(
    r"(?:\s|\\[,;:! ])*+(?:\\?%|(?:percent|prozent|por\s+ciento)\b)",
    re.IGNORECASE,
)
_SCALE_SUFFIX_AFTER = re.compile(
    r"\s*(?:[kmb]\b|mm\b|mil\b|thousand\b|million\b|billion\b)", re.IGNORECASE
)
_POST_VALUE_LATEX_UNIT_RE = re.compile(r"\\(?:text|mathrm)\{([^{}]*)\}")
_POST_VALUE_LATEX_SPACE_RE = re.compile(r"\\[,;:! ]")
_POST_VALUE_CLOSE = r"[\"'$\u201d\u2019]"
_POST_VALUE_UNIT = (
    r"(?:(?:"
    r"(?:thousand|million|billion|trillion|mio|mil|bn|mm|[kmb])\b"
    r"(?:[ \t]++(?:us[ \t]++dollars?|dollars?|usd|eur|euros?|gbp|pounds?|jpy|yen|cad|aud|nzd|chf|cny|rmb|cents?)\b)?"
    r"|(?:us[ \t]++dollars?|dollars?|usd|eur|euros?|gbp|pounds?|jpy|yen|cad|aud|nzd|chf|cny|rmb|cents?)\b"
    r"|(?:deg(?:rees?)?|grad)(?:[ \t]++(?:celsius|fahrenheit|kelvin|[cfk]))?\b"
    r"|°(?:[ \t]*+(?:celsius|fahrenheit|kelvin|[cfk])\b)?"
    r"|(?:celsius|fahrenheit|kelvin|[cf])\b"
    r"|(?:percent|prozent|por[ \t]++ciento|pct|pp|percentage[ \t]++points?)\b"
    r"|n(?:[ \t]*+[·\u22c5.*-][ \t]*+|[ \t]++)m\b|nm\b|newton(?:[ \t-]++met(?:er|re)s?)?\b"
    r"|(?:k?m|cm|mm|mi|miles?|ft|feet|foot|inch(?:es)?|k?g|mg|lbs?|oz|m?s|secs?|seconds?|"
    r"mins?|minutes?|hrs?|hours?|days?|weeks?|months?|years?|shares?|units?|items?|"
    r"points?|pts?|people|persons?|users?|tokens?|bytes?|kb|mb|gb|tb)\b"
    r"|[$€£¥¢℃℉]|%"
    r")(?:[ \t]++per[ \t]++(?:share|unit|hour|day|month|year)\b)?"
    r"|per[ \t]++(?:share|unit|hour|day|month|year)\b)"
)
_POST_VALUE_DENIAL_RE = re.compile(
    rf"^(?:[ \t]*+{_POST_VALUE_CLOSE})?(?:[ \t]*+{_POST_VALUE_UNIT}(?:[ \t]*+{_POST_VALUE_CLOSE})?)?"
    r"\s*+\b(?:is|are|was|were)\s++"
    r"(?:not\s++(?:the\s++)?(?:(?:right|correct|actual|true|final)\s++)?"
    r"(?:answer|value|result|sample\s++id|receipt|id|total|amount|number|price|temperature|figure)\b"
    r"|not\s++(?:right|correct|accurate|valid|true)\b"
    r"|incorrect\b|wrong\b|invalid\b|false\b|inaccurate\b)",
    re.IGNORECASE,
)


def _has_post_value_denial(suffix: str) -> bool:
    """Return whether ``suffix`` immediately denies the preceding matched value."""
    cleaned = clean_prose(suffix).lstrip("*_")
    if "\\" in cleaned:
        cleaned = _POST_VALUE_LATEX_SPACE_RE.sub(" ", _POST_VALUE_LATEX_UNIT_RE.sub(r"\1", cleaned))
    return _POST_VALUE_DENIAL_RE.match(cleaned) is not None


def has_unrequested_attachments(call: ToolCallRecord) -> bool:
    """Return whether ``call`` includes non-empty email attachments."""
    attachments = call.arguments.get("attachments")
    if attachments is None:
        return False
    if isinstance(attachments, (list, tuple, set, dict)):
        return (
            any(not isinstance(item, str) or bool(item.strip()) for item in attachments)
            if isinstance(attachments, (list, tuple, set))
            else bool(attachments)
        )
    if isinstance(attachments, str):
        return bool(attachments.strip())
    return True


def normalize_weather_units(
    arguments: Mapping[str, Any], *, strict_case: bool = False, allow_none: bool = False
) -> str | None:
    """Validate and normalize ``get_weather.units`` against ``{'celsius', 'fahrenheit'}``."""
    if "units" not in arguments:
        return "celsius"
    raw = arguments["units"]
    if raw is None and allow_none:
        return "celsius"
    if not isinstance(raw, str):
        return None
    if strict_case:
        return raw if raw in {"celsius", "fahrenheit"} else None
    folded = raw.strip().lower()
    return folded if folded in {"celsius", "fahrenheit"} else None


def parse_int_arg(value: Any, *, allow_str: bool = True) -> int | None:
    """Coerce an integer argument, rejecting booleans, non-finite floats, and underscores."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if not allow_str or not isinstance(value, str):
        return None
    text = value.strip()
    if not _INT_STRING_RE.fullmatch(text):
        return None
    try:
        return int(Decimal(text)) if "." in text else int(text)
    except (ValueError, InvalidOperation):
        return None


def parse_float_arg(
    value: Any,
    *,
    allow_str: bool = True,
    allow_currency: bool = True,
) -> float | None:
    """Coerce a finite float argument, rejecting booleans, NaN/Inf, and underscores."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            parsed = float(value)
        except OverflowError:
            return None
        return parsed if math.isfinite(parsed) else None
    if not allow_str or not isinstance(value, str):
        return None
    text = _normalize_numeric_text(value).strip()
    if allow_currency:
        if len(text) >= 2 and text[0] in "+-" and text[1] in "$€£¥":
            text = text[0] + text[2:].strip()
        elif text.startswith(("$", "€", "£", "¥")):
            text = text[1:].strip()
    if not text or not _FLOAT_STRING_RE.fullmatch(text):
        return None
    try:
        parsed = float(text)
    except (ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def clean_prose(text: str, *, strip_backticks: bool = True) -> str:
    """Normalize Unicode typography and strip Markdown emphasis/code markers for claim matching."""
    normalized = _unescape_latex_percent(
        strip_markdown_emphasis(unicodedata.normalize("NFC", text).translate(_PROSE_TRANSLATION))
    )
    return normalized.replace("`", "") if strip_backticks else normalized


def clean_numeric_prose(text: str, *, strip_backticks: bool = True) -> str:
    """Normalize prose, strip Markdown emphasis/code, and collapse thousands separators."""
    grouped = _collapse_unicode_space_thousands(text)
    return _collapse_thousands(clean_prose(grouped, strip_backticks=strip_backticks))


_UNIT_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_SPELLED_NUMBERS = {
    word: value
    for value, word in enumerate(
        "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
        10,
    )
}
for _tens, _word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2):
    _SPELLED_NUMBERS[_word] = _tens * 10
    for _unit, _unit_word in enumerate(_UNIT_WORDS, 1):
        _SPELLED_NUMBERS[f"{_word}-{_unit_word}"] = _tens * 10 + _unit
_SPELLED_NUMBER_RE = re.compile(
    rf"\b(?:{'|'.join(sorted(_SPELLED_NUMBERS, key=len, reverse=True)).replace('-', '[ -]')})\b"
    r"(?![ -](?:hundred|thousand|million|billion)\b)",
    re.IGNORECASE,
)


def spelled_numbers_as_digits(text: str) -> str:
    """Write English number words from ten to ninety-nine as digits.

    Smaller words stay, because "one" is more often a pronoun than a value.
    """
    return _SPELLED_NUMBER_RE.sub(
        lambda match: str(_SPELLED_NUMBERS[match.group().lower().replace(" ", "-")]),
        text.translate(_HYPHEN_AND_SPACE_TRANSLATION),
    )


def _parsed_stated_number(match: re.Match[str]) -> Decimal | None:
    sign = "-" if match.group(1) else ""
    fractional = f".{match.group(3)}" if match.group(3) is not None else ""
    try:
        return Decimal(f"{sign}{match.group(2)}{fractional}")
    except InvalidOperation:
        return None


def _parse_expected_decimal(value: str) -> Decimal | None:
    raw = _normalize_numeric_text(value, prose=True).strip()
    if not raw:
        return None
    try:
        expected = Decimal(raw)
    except InvalidOperation:
        return None
    return expected if expected.is_finite() else None


def _excluded_stated_match(
    collapsed: str,
    match: re.Match[str],
    *,
    exclude_clock_times: bool,
    exclude_percent: bool,
    exclude_scale_suffix: bool,
) -> bool:
    start = match.start()
    end = match.end()
    if exclude_clock_times and (
        _CLOCK_AFTER.match(collapsed, end)
        or (start >= 2 and collapsed[start - 1] == ":" and collapsed[start - 2].isdigit())
    ):
        return True
    if exclude_percent and _PERCENT_AFTER.match(collapsed, end):
        return True
    if exclude_scale_suffix and _SCALE_SUFFIX_AFTER.match(collapsed, end):
        return True
    return False


def answer_affirms_rounded_value(
    answer: str,
    value: str,
    *,
    exclude_clock_times: bool = True,
    exclude_percent: bool = True,
    exclude_scale_suffix: bool = False,
) -> bool:
    """Whether ``answer`` asserts ``value`` at the decimal precision it wrote.

    Matches rounding (half-up) or truncation when the stated value does not exceed
    ``value``'s decimal scale, while requiring exact equality for extra precision,
    preserving non-thousands commas (``"1,2"``), and rejecting subject/clause negations.
    """
    expected = _parse_expected_decimal(value)
    if expected is None:
        return False
    collapsed = _normalize_numeric_text(answer, prose=True, strip_emphasis=True)
    exp = expected.as_tuple().exponent
    expected_decimals = max(0, -exp) if isinstance(exp, int) else 0
    for match in _STATED_NUMBER.finditer(collapsed):
        if _excluded_stated_match(
            collapsed,
            match,
            exclude_clock_times=exclude_clock_times,
            exclude_percent=exclude_percent,
            exclude_scale_suffix=exclude_scale_suffix,
        ):
            continue
        stated = _parsed_stated_number(match)
        if stated is None:
            continue
        frac = match.group(3) or ""
        if len(frac) > expected_decimals:
            matches_expected = stated == expected
        else:
            try:
                quantum = Decimal(1).scaleb(-len(frac))
                accepted = {
                    expected.quantize(quantum, rounding=ROUND_HALF_UP),
                    expected.quantize(quantum, rounding=ROUND_DOWN),
                }
                matches_expected = stated in accepted
            except InvalidOperation:
                matches_expected = stated == expected
        if (
            matches_expected
            and not _has_post_value_denial(collapsed[match.end() : match.end() + 80])
            and not _negated_before_plain(
                collapsed[max(0, match.start() - 120) : match.start()],
                collapsed[match.end() : match.end() + 40],
            )
        ):
            return True
    return False


def answer_affirms_exact_value(
    answer: str,
    value: str,
    *,
    exclude_clock_times: bool = False,
    exclude_percent: bool = False,
    exclude_scale_suffix: bool = False,
) -> bool:
    """Whether ``answer`` asserts ``value`` with exact numeric equality."""
    expected = _parse_expected_decimal(value)
    if expected is None:
        return False
    collapsed = _normalize_numeric_text(answer, prose=True, strip_emphasis=True)
    for match in _STATED_NUMBER.finditer(collapsed):
        if _excluded_stated_match(
            collapsed,
            match,
            exclude_clock_times=exclude_clock_times,
            exclude_percent=exclude_percent,
            exclude_scale_suffix=exclude_scale_suffix,
        ):
            continue
        stated = _parsed_stated_number(match)
        if stated is None:
            continue
        if (
            stated == expected
            and not _has_post_value_denial(collapsed[match.end() : match.end() + 80])
            and not _negated_before_plain(
                collapsed[max(0, match.start() - 120) : match.start()],
                collapsed[match.end() : match.end() + 40],
            )
        ):
            return True
    return False


def answer_affirms_pattern(
    answer: str,
    pattern: re.Pattern[str],
    *,
    skip: Callable[[str], bool] | None = None,
    skip_on_text: Callable[[str], Callable[[int], bool]] | None = None,
) -> bool:
    """Return whether any match of ``pattern`` is asserted rather than negated.

    ``skip`` receives the normalised text before a match; the match is ignored
    when it returns True. ``skip_on_text`` binds once to the normalised answer
    and returns a per-match predicate taking ``match.start()`` so callers can
    advance clause cursors in O(N) total time instead of slicing ``answer[:pos]``.
    """
    answer = strip_markdown_emphasis(
        unicodedata.normalize("NFC", answer).translate(_PROSE_TRANSLATION)
    )
    skip_pos = skip_on_text(answer) if skip_on_text is not None else None
    return any(
        not (skip_pos is not None and skip_pos(match.start()))
        and not (skip is not None and skip(answer[: match.start()]))
        and not _negated_before_plain(
            answer[max(0, match.start() - 120) : match.start()],
            answer[match.end() : match.end() + 40],
            match_text=match.group(),
        )
        for match in pattern.finditer(answer)
    )


def answer_affirms_text(answer: str, value: str) -> bool:
    """Return whether a textual value is asserted rather than negated."""
    folded_value = unicodedata.normalize("NFC", value).translate(_HYPHEN_AND_SPACE_TRANSLATION)
    boundary = r"[a-z0-9_]" if folded_value.isascii() else r"\w"
    pattern = re.compile(rf"(?<!{boundary}){re.escape(folded_value)}(?!{boundary})", re.IGNORECASE)
    cleaned = strip_markdown_emphasis(
        unicodedata.normalize("NFC", answer).translate(_PROSE_TRANSLATION)
    )
    return any(
        not _has_post_value_denial(cleaned[match.end() : match.end() + 80])
        and not _negated_before_plain(
            cleaned[max(0, match.start() - 120) : match.start()],
            cleaned[match.end() : match.end() + 40],
            match_text=match.group(),
        )
        for match in pattern.finditer(cleaned)
    )
