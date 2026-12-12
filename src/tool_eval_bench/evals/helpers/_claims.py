"""Shared clause-segmentation and epistemic-frame primitives for claim grading."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator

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


def iter_scoped_clause_groups(
    text: str,
    is_excused_header: Callable[[str], bool],
    *,
    split_fn: Callable[[str], list[str]] = split_clauses,
) -> Iterator[tuple[list[str], bool]]:
    """Yield ``(clauses, under_excused_header)`` per paragraph/list group in ``text``.

    Handles both same-paragraph lead-ins (``header:\\n- item``) and blank-line-separated
    lead-ins or headings (``header:\\n\\n- item``) without allowing an earlier header
    to excuse a non-list follow-up paragraph.
    """
    prev_header_excuses = False
    for para in re.split(r"\n\s*\n", text):
        raw_lines = [line for line in para.splitlines() if line.strip()]
        if not raw_lines:
            continue
        lines = [line.strip() for line in raw_lines]
        first_list = next((i for i, line in enumerate(lines) if LIST_ITEM_RE.match(line)), None)
        groups: list[tuple[str, bool]] = []
        if first_list is not None:
            if first_list > 0:
                header_text = "\n".join(lines[:first_list])
                groups.append((header_text, False))
                list_excuses = is_list_header(header_text) and bool(is_excused_header(header_text))
            else:
                list_excuses = prev_header_excuses
            tail_idx = first_list + 1
            while tail_idx < len(raw_lines):
                raw_line = raw_lines[tail_idx]
                if LIST_ITEM_RE.match(lines[tail_idx]) or raw_line[:1].isspace():
                    tail_idx += 1
                    continue
                break
            groups.append(("\n".join(lines[first_list:tail_idx]), list_excuses))
            if tail_idx < len(lines):
                rest_text = "\n".join(lines[tail_idx:])
                groups.append((rest_text, False))
                prev_header_excuses = is_list_header(rest_text) and bool(
                    is_excused_header(rest_text)
                )
            else:
                prev_header_excuses = list_excuses
        else:
            groups = [("\n".join(lines), False)]
            prev_header_excuses = is_list_header(para) and bool(is_excused_header(para))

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
