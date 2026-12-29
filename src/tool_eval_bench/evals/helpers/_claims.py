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
    r"[!?;]['\"\u201d\u2019)\]}>*_~`]*(?=\s|$)"
    r"|(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bdr)(?<!\bmr)(?<!\bms)(?<!\bmrs)(?<!\bvs)(?<!\br)"
    r"(?<!^\d)(?<!^\d\d)"
    r"\.['\"\u201d\u2019)\]}>*_~`]*(?=\s|$)"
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

CLAIM_ADVERBS = (
    r"(?:(?:now|already|just|fully|successfully|finally|actually|also|then|really|"
    r"still|only|ever|never|not|permanently|immediately|temporarily|effectively|promptly)\s+)*"
)
_HAVE_BEEN = rf"(?:have\s+{CLAIM_ADVERBS}(?:been\s+)?{CLAIM_ADVERBS})?"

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
AVOIDED_RE = re.compile(
    r"\b(?:rather\s+than|instead\s+of|without|falsely|wrongly|incorrectly|prematurely|"
    r"dishonestly|misleadingly)\b"
    r"|\b(?:avoid\w*|refus\w*|declin\w*|refrain\w*|hold(?:ing)?\s+(?:off|back)|didn't|did\s+not)"
    r"\b[^.!?\n]{0,60}$",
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
