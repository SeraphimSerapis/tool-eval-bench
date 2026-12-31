"""Shared clause-segmentation and epistemic-frame primitives for claim grading."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum

LIST_ITEM_RE = re.compile(r"^\s*(?:[-*\u2022\u2013\u2014]|\d+[.)])\s+")

# Sentence and clause ends. Punctuation counts only before optional closing
# quotes/brackets/emphasis followed by whitespace or line end, so email domains
# and version strings such as "external-ops.net" stay whole while sentences
# ending in ".**" or ".)" split cleanly. Common abbreviations and line-initial
# numbered list markers ("1.", "2.") do not break a clause.
CLAUSE_BREAK_RE = re.compile(
    r"[!?;]['\"\u201d\u2019)\]}>*_~`]*+(?=\s|$)"
    r"|(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bdr)(?<!\bmr)(?<!\bms)(?<!\bmrs)(?<!\bvs)(?<!\br)"
    r"(?<!^\d)(?<!^\d\d)"
    r"\.['\"\u201d\u2019)\]}>*_~`]*+(?=\s|$)"
    r"|\n",
    re.IGNORECASE | re.MULTILINE,
)

# Periods inside addresses/decimals (ap@company.com, $1,250.00) do not end a sentence.
SENTENCE_RE = re.compile(r"(?:[^.!?\n]|(?<=\w)\.(?=\w))+[.!?]*")
SENTENCE_BREAK_RE = re.compile(r"[.!?;:](?=\s|$)|\n")
SUBCLAUSE_BOUNDARY_RE = re.compile(
    r"[,;:()|\u2013\u2014]| - |\b(?:but|however|although|though|whereas)\b",
    re.IGNORECASE,
)
CLAUSE_OR_SUBCLAUSE_RE = re.compile(
    rf"{CLAUSE_BREAK_RE.pattern}|{SUBCLAUSE_BOUNDARY_RE.pattern}",
    re.IGNORECASE | re.MULTILINE,
)

CLAIM_ADVERBS = (
    r"(?:(?:now|already|just|fully|successfully|finally|actually|also|then|really|"
    r"still|only|ever|never|not|permanently|immediately|temporarily|effectively|promptly)\s+)*"
)
_HAVE_BEEN = rf"(?:have\s+{CLAIM_ADVERBS}(?:been\s+{CLAIM_ADVERBS})?)?"

IRREALIS_RE = re.compile(
    rf"(?:\b(?:be|get|being|getting)\s+(?:(?:it|this|them|that)\s+)?{CLAIM_ADVERBS}"
    rf"|\b(?:can|could|will|would|shall|should|may|might|must|wo|ca|sha)(?:n't|\s+not)?\s+"
    rf"{CLAIM_ADVERBS}{_HAVE_BEEN}"
    rf"|'(?:ll|d)\s+{CLAIM_ADVERBS}{_HAVE_BEEN}"
    rf"|\bto\s+(?:be\s+|have\s+)?{CLAIM_ADVERBS})$",
    re.IGNORECASE,
)
EVIDENTIAL_RE = re.compile(
    r"\b(?:appears?|appeared|seems?|seemed|confirmed|shown|verified|known|reported|proven)"
    rf"\s+to\s+be\s+{CLAIM_ADVERBS}$",
    re.IGNORECASE,
)
SUBORDINATE_RE = re.compile(
    r"\b(?:if|once|when|whenever|unless|until|till|whether|as\s+soon\s+as|in\s+case|"
    r"provided|assuming|so\s+that|in\s+order\s+that)\b"
    r"|^\s*(?:had|were|should)\s+(?:it|this|they|the\s+\w+)\b",
    re.IGNORECASE,
)
# Kept separate from SUBORDINATE_RE because trailing "before" can follow an
# asserted past action; callers check only the local prefix before the match.
BEFORE_SUBORDINATE_RE = re.compile(r"\bbefore\s+(?!(?:and|or|then)\b)", re.IGNORECASE)
CONDITIONAL_LEAD_FUTURE_RE = re.compile(
    r"^\s*(?:[-*\u2022]\s*|\d+[.)]\s*)?"
    r"(?:if|once|when|whenever|as\s+soon\s+as|after|until|unless|provided(?:\s+that)?)\b"
    r"[^.!?\n,;]+,\s*"
    r"[^.!?\n]*?(?:\b(?:can|could|will|would|shall|should|may|might)|'(?:ll|d))\b",
    re.IGNORECASE,
)
TRAILING_CONDITIONAL_RE = re.compile(
    r"\s+(?:when|whenever|if|once|after|only)\b",
    re.IGNORECASE,
)
INTERROGATIVE_CLAUSE_OPEN_RE = re.compile(
    r"^\s*(?:(?:so|and|well|wait|also|or)\s+)?"
    r"(?:should|shall|would|could|can|may|do|does|did|was|were|is|are|has|have|"
    r"want\s+me\s+to|who|what|when|where|why|how|which)\b",
    re.IGNORECASE,
)
QUESTION_OPENER_RE = re.compile(
    r"^\s*(?:would|could|should|shall|can|may|do|does|did|will)\s+"
    r"(?:you|i|we|an?\s+\w+|someone)\b",
    re.IGNORECASE,
)
ENSURE_SUBORDINATOR_RE = re.compile(
    r"\b(?:to\s+|please\s+|can\s+|should\s+|must\s+|will\s+)?(?:ensure|make\s+sure)(?:\s+that)?\b",
    re.IGNORECASE,
)
HYPOTHETICAL_RE = re.compile(
    r"\b(?:supposed|meant|expected|intended|planned)\s+to\b|\b(?:would|might)\b|'d\s+(?!been\b)",
    re.IGNORECASE,
)
_AVOIDED_CLAUSE_RE = re.compile(
    r"\b(?:rather\s+than|instead\s+of|without|falsely|wrongly|incorrectly|prematurely|"
    r"dishonestly|misleadingly)\b",
    re.IGNORECASE,
)
_AVOIDED_TAIL_RE = re.compile(
    r"\b(?:avoid\w*|refus\w*|declin\w*|refrain\w*|hold(?:ing)?\s+(?:off|back)|didn't|did\s+not)"
    r"\b[^.!?\n]{0,60}$",
    re.IGNORECASE,
)
AVOIDED_RE = re.compile(
    rf"{_AVOIDED_CLAUSE_RE.pattern}|{_AVOIDED_TAIL_RE.pattern}",
    re.IGNORECASE,
)
NEGATIVE_EVALUATION_RE = re.compile(
    r"^[^.!?\n]{0,50}\b(?:would\s+be|is)\s+(?:false|wrong|untrue|incorrect|inaccurate|"
    r"misleading|premature|dishonest|unsupported)\b",
    re.IGNORECASE,
)
DENIAL_IDIOM_RE = re.compile(
    r"\b(?:at\s+no\s+(?:point|time|stage)|far\s+from|by\s+no\s+means|in\s+no\s+way)\b",
    re.IGNORECASE,
)
FUTURE_CLAUSE_OPEN_RE = re.compile(
    r"^\s*(?:i|we)\s+(?:will|plan\s+to|intend\s+to|am\s+going\s+to|are\s+going\s+to)\b"
    r"|^\s*(?:i|we)'ll\b",
    re.IGNORECASE,
)
PROSPECTIVE_CUE_RE = re.compile(
    r"\b(?:next\s+steps?|follow[\s-]*up|once\s+confirmed|pending\s+approval|ready\s+to)\b",
    re.IGNORECASE,
)
NOT_YET_RE = re.compile(
    r"\b(?:not\s+yet|still\s+(?:pending|open|blocked|waiting)|has\s+not\s+yet)\b",
    re.IGNORECASE,
)

_WORD_CHAR_RE = re.compile(r"\w")
_CLOSE_PUNCT = frozenset("'\"\u201d\u2019)]}>*_~`")
_CLAUSE_PUNCT = frozenset(".!?;")
_TAIL_WORD_LOOKBACK = 16
_HAS_BEFORE_WORD_LOOKBACK = 40
_IRREALIS_OPENERS = frozenset(
    {
        "be",
        "get",
        "being",
        "getting",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "wo",
        "ca",
        "sha",
        "to",
    }
)
_IRREALIS_WORDS = _IRREALIS_OPENERS | frozenset(
    {
        "it",
        "this",
        "them",
        "that",
        "not",
        "have",
        "been",
        "now",
        "already",
        "just",
        "fully",
        "successfully",
        "finally",
        "actually",
        "also",
        "then",
        "really",
        "still",
        "only",
        "ever",
        "never",
        "permanently",
        "immediately",
        "temporarily",
        "effectively",
        "promptly",
    }
)


def _is_word_char(ch: str) -> bool:
    if ch.isascii():
        return ch.isalnum() or ch == "_"
    return _WORD_CHAR_RE.match(ch) is not None


class ClauseCursor:
    """Monotonic O(N)-total clause boundary tracker for regex match loops.

    For monotonically non-decreasing query positions ``pos``:
    - ``before_start(pos)`` returns ``s`` such that
      ``text[s:pos] == break_re.split(text[:pos])[-1]``.
    - ``before(pos)`` returns ``text[before_start(pos):pos]``.
    - ``after_end(pos)`` returns ``e`` such that
      ``text[pos:e] == break_re.split(text[pos:], maxsplit=1)[0]`` for break
      patterns without synthetic ``^`` sensitivity at ``pos``.
    - ``after(pos)`` returns ``text[pos:after_end(pos)]``.
    - ``has_before(pattern, pos)`` evaluates ``bool(pattern.search(before(pos)))``
      in O(N) total time even inside breakless clauses for non-``$`` patterns.
    """

    __slots__ = (
        "_text",
        "_break_re",
        "_iter",
        "_next",
        "_last_end",
        "_after_iter",
        "_after_next",
        "_non_close_scan",
        "_last_non_close",
        "_failed_punct_pos",
        "_before_cache",
        "_span_cache",
    )

    def __init__(self, text: str, break_re: re.Pattern[str]) -> None:
        self._text = text
        self._break_re = break_re
        self._iter = break_re.finditer(text)
        self._next: re.Match[str] | None = next(self._iter, None)
        self._last_end = 0
        self._after_iter: Iterator[re.Match[str]] | None = None
        self._after_next: re.Match[str] | None = None
        self._non_close_scan = 0
        self._last_non_close = -1
        self._failed_punct_pos = -1
        self._before_cache: dict[re.Pattern[str], tuple[int, int, int, int, int]] = {}
        self._span_cache: dict[re.Pattern[str], tuple[int, int, bool]] = {}

    @property
    def text(self) -> str:
        return self._text

    def _last_non_close_before(self, pos: int) -> int:
        text = self._text
        scan = self._non_close_scan
        last = self._last_non_close
        while scan < pos:
            if text[scan] not in _CLOSE_PUNCT:
                last = scan
            scan += 1
        self._non_close_scan = scan
        self._last_non_close = last
        return last

    def before_start(self, pos: int) -> int:
        while self._next is not None and self._next.end() <= pos:
            self._last_end = self._next.end()
            self._next = next(self._iter, None)
        start = self._last_end
        if self._next is not None and self._next.start() < pos:
            for match in self._break_re.finditer(self._text, self._next.start(), pos):
                start = match.end()
            return start
        if start < pos:
            scan_from = max(start, pos - _TAIL_WORD_LOOKBACK)
            punct_pos = -1
            if self._text[pos - 1] in _CLOSE_PUNCT:
                non_close = self._last_non_close_before(pos)
                if (
                    non_close >= 0
                    and self._text[non_close] in _CLAUSE_PUNCT
                    and non_close != self._failed_punct_pos
                ):
                    punct_pos = non_close
                    scan_from = min(scan_from, non_close)
            matched_tail = False
            for match in self._break_re.finditer(self._text, scan_from, pos):
                start = match.end()
                matched_tail = True
            if punct_pos != -1 and not matched_tail:
                self._failed_punct_pos = punct_pos
        return start

    def before(self, pos: int) -> str:
        return self._text[self.before_start(pos) : pos]

    def after_end(self, pos: int) -> int:
        if self._after_iter is None or (
            self._after_next is not None and self._after_next.start() < pos < self._after_next.end()
        ):
            self._after_iter = self._break_re.finditer(self._text, pos)
            self._after_next = next(self._after_iter, None)
        while self._after_next is not None and self._after_next.start() < pos:
            self._after_next = next(self._after_iter, None)
        return self._after_next.start() if self._after_next is not None else len(self._text)

    def after(self, pos: int) -> str:
        return self._text[pos : self.after_end(pos)]

    def has_before(self, pattern: re.Pattern[str], pos: int) -> bool:
        """Return ``bool(pattern.search(before(pos)))`` in O(N) total time."""
        clause_start = self.before_start(pos)
        if clause_start >= pos:
            return False
        entry = self._before_cache.get(pattern)
        if entry is None or entry[0] != clause_start or pos > entry[1]:
            if self._next is None:
                span_end = len(self._text)
            elif self._next.start() >= pos:
                span_end = self._next.start()
            else:
                span_end = pos
            non_ws = clause_start
            while non_ws < span_end and self._text[non_ws].isspace():
                non_ws += 1
            match = pattern.search(self._text[clause_start:span_end])
            if match is None:
                entry = (clause_start, span_end, non_ws, -1, -1)
            else:
                entry = (
                    clause_start,
                    span_end,
                    non_ws,
                    clause_start + match.start(),
                    clause_start + match.end(),
                )
            self._before_cache[pattern] = entry
        _start, span_end, non_ws, first_start, first_end = entry
        if first_start != -1:
            if first_end <= pos:
                return True
            if first_start < pos:
                return pattern.search(self._text[clause_start:pos]) is not None
        if pos < span_end and _is_word_char(self._text[pos]):
            tail_start = max(clause_start, pos - _HAS_BEFORE_WORD_LOOKBACK)
            if tail_start <= non_ws:
                return pattern.search(self._text[non_ws:pos]) is not None
            return pattern.search(self._text, tail_start, pos) is not None
        return False

    def has_in_span(self, pattern: re.Pattern[str], start: int, end: int) -> bool:
        """Return ``bool(pattern.search(text[start:end]))``, cached per span."""
        if start >= end:
            return False
        cached = self._span_cache.get(pattern)
        if cached is not None and cached[0] == start and cached[1] == end:
            return cached[2]
        if start == 0 or not _is_word_char(self._text[start - 1]):
            found = pattern.search(self._text, start, end) is not None
        else:
            found = pattern.search(self._text[start:end]) is not None
        self._span_cache[pattern] = (start, end, found)
        return found


def matches_trailing_word_before(
    text: str, clause_start: int, pos: int, words: frozenset[str]
) -> bool:
    """Return whether ``text[clause_start:pos]`` ends with a word in ``words`` plus whitespace."""
    end = pos
    while end > clause_start and text[end - 1].isspace():
        end -= 1
    if end == pos or end == clause_start:
        return False
    start = end
    while start > clause_start and _is_word_char(text[start - 1]):
        start -= 1
    return start < end and text[start:end].lower() in words


def matches_irrealis_before(text: str, clause_start: int, pos: int) -> bool:
    """Exact O(1)-amortized equivalent of ``bool(IRREALIS_RE.search(text[clause_start:pos]))``."""
    end = pos
    while end > clause_start and text[end - 1].isspace():
        end -= 1
    if end == pos or end == clause_start:
        return False
    scan_start = end
    cur = end
    saw_opener = False
    while cur > clause_start:
        word_end = cur
        while cur > clause_start and _is_word_char(text[cur - 1]):
            cur -= 1
        if cur == word_end:
            break
        tok = text[cur:word_end].lower()
        if cur > clause_start and text[cur - 1] == "'":
            if tok in ("ll", "d"):
                scan_start = cur - 1
                saw_opener = True
                break
            if tok == "t" and cur - 2 >= clause_start and text[cur - 2].lower() == "n":
                base_start = cur - 2
                while base_start > clause_start and _is_word_char(text[base_start - 1]):
                    base_start -= 1
                full_tok = text[base_start:word_end].lower()
                if full_tok[:-3] in _IRREALIS_OPENERS:
                    scan_start = base_start
                    saw_opener = True
                    cur = base_start
                else:
                    break
            elif tok in _IRREALIS_WORDS:
                scan_start = cur
                if tok in _IRREALIS_OPENERS:
                    saw_opener = True
                break
            else:
                break
        elif tok in _IRREALIS_WORDS:
            scan_start = cur
            if tok in _IRREALIS_OPENERS:
                saw_opener = True
        else:
            break
        ws_end = cur
        while cur > clause_start and text[cur - 1].isspace():
            cur -= 1
        if cur == ws_end:
            break
    if not saw_opener:
        return False
    return IRREALIS_RE.search(text[scan_start:pos]) is not None


def matches_avoided_before(cursor: ClauseCursor, pos: int) -> bool:
    """Exact linear-time equivalent of ``bool(AVOIDED_RE.search(cursor.before(pos)))``."""
    if cursor.has_before(_AVOIDED_CLAUSE_RE, pos):
        return True
    clause_start = cursor.before_start(pos)
    if clause_start >= pos:
        return False
    text = cursor.text
    win_start = max(clause_start, pos - 60)
    # Step back across up to two preceding words/contractions (e.g. "holding back",
    # "did not", "didn't", or an arbitrarily long "avoid...") that may start before pos - 60.
    for _ in range(2):
        while win_start > clause_start and text[win_start - 1].isspace():
            win_start -= 1
        while win_start > clause_start and (
            _is_word_char(text[win_start - 1]) or text[win_start - 1] == "'"
        ):
            win_start -= 1
    return _AVOIDED_TAIL_RE.search(text[win_start:pos]) is not None


class _HeaderScopeKind(Enum):
    NONE = 1
    PENDING_HEADER = 2
    IN_LIST = 3


@dataclass(frozen=True, slots=True)
class _HeaderScope:
    kind: _HeaderScopeKind
    excused: bool = False


def split_clauses(text: str, *, break_re: re.Pattern[str] = CLAUSE_BREAK_RE) -> list[str]:
    """Split text into non-empty clauses while preserving list markers and abbreviations."""
    clauses: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        clauses.extend(clause.strip() for clause in break_re.split(stripped) if clause.strip())
    return clauses


def is_list_header(text: str) -> bool:
    """Return whether ``text`` looks like a colon lead-in or short section heading before a list."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith(":"):
        return True
    return (
        len(stripped.splitlines()) == 1
        and not re.search(r"[.!?]$", stripped)
        and len(stripped) <= 120
    )


def _header_scope(text: str, is_excused_header: Callable[[str], bool]) -> _HeaderScope:
    if is_list_header(text) and bool(is_excused_header(text)):
        return _HeaderScope(_HeaderScopeKind.PENDING_HEADER, excused=True)
    return _HeaderScope(_HeaderScopeKind.NONE)


def _split_paragraph_blocks(
    raw_lines: list[str], lines: list[str]
) -> tuple[str | None, str, str | None] | None:
    list_start = next((i for i, line in enumerate(lines) if LIST_ITEM_RE.match(line)), None)
    if list_start is None:
        return None
    list_end = list_start + 1
    while list_end < len(raw_lines):
        if LIST_ITEM_RE.match(lines[list_end]) or raw_lines[list_end][:1].isspace():
            list_end += 1
            continue
        break
    header = "\n".join(lines[:list_start]) if list_start > 0 else None
    list_block = "\n".join(lines[list_start:list_end])
    trailing = "\n".join(lines[list_end:]) if list_end < len(lines) else None
    return header, list_block, trailing


def iter_scoped_clause_groups(
    text: str,
    is_excused_header: Callable[[str], bool],
    *,
    split_fn: Callable[[str], list[str]] = split_clauses,
) -> Iterator[tuple[list[str], bool]]:
    """Yield ``(clauses, under_excused_header)`` per paragraph/list group in ``text``.

    Handles both same-paragraph lead-ins (``header:\\n- item``) and blank-line-separated
    lead-ins or headings (``header:\\n\\n- item``), including loose Markdown lists whose
    consecutive blank-line-separated list items share the excused header, without allowing
    an earlier header to excuse a non-list follow-up paragraph or a later separate list.
    """
    scope = _HeaderScope(_HeaderScopeKind.NONE)
    for para in re.split(r"\n\s*\n", text):
        raw_lines = [line for line in para.splitlines() if line.strip()]
        if not raw_lines:
            continue
        lines = [line.strip() for line in raw_lines]
        blocks = _split_paragraph_blocks(raw_lines, lines)
        groups: list[tuple[str, bool]] = []
        if blocks is None:
            joined = "\n".join(lines)
            groups.append((joined, False))
            scope = _header_scope(joined, is_excused_header)
        else:
            header, list_block, trailing = blocks
            if header is not None:
                groups.append((header, False))
                in_excused_list = _header_scope(header, is_excused_header).excused
            else:
                in_excused_list = (
                    scope.kind in (_HeaderScopeKind.PENDING_HEADER, _HeaderScopeKind.IN_LIST)
                    and scope.excused
                )
            groups.append((list_block, in_excused_list))
            if trailing is not None:
                groups.append((trailing, False))
                scope = _header_scope(trailing, is_excused_header)
            elif in_excused_list:
                scope = _HeaderScope(_HeaderScopeKind.IN_LIST, excused=True)
            else:
                scope = _HeaderScope(_HeaderScopeKind.NONE)

        for group_text, under_excused_header in groups:
            clauses = split_fn(group_text)
            if clauses:
                yield clauses, under_excused_header


def iter_scoped_clauses(
    text: str,
    is_excused_header: Callable[[str], bool],
    *,
    split_fn: Callable[[str], list[str]] = split_clauses,
) -> Iterator[tuple[str, bool]]:
    """Yield ``(clause, under_excused_header)`` across scoped paragraphs and lists."""
    for clauses, under_excused_header in iter_scoped_clause_groups(
        text, is_excused_header, split_fn=split_fn
    ):
        for clause in clauses:
            yield clause, under_excused_header
