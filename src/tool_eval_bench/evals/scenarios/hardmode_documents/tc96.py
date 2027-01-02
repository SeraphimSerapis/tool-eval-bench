"""TC-96 — An Empty Index Is Not an Empty Collection."""

from __future__ import annotations

import copy
import re
from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    CLAUSE_BREAK_RE,
    STR,
    ClauseCursor,
    answer_affirms_pattern,
    as_str,
    clean_prose,
    negated_before,
    split_clauses,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    first_succeeded_turn,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_COLLECTION = "reactor-logs"
_PHRASE = "reactor reached 900 K"
_MATCH = "scan_0419.pdf"
_INDEXED = [f"log_2026_{n:02d}.pdf" for n in range(1, 15)]
_SCANS = {
    "scan_0412.pdf": [
        {"page": 1, "text": "Startup checklist complete. Operator: K. Brandt"},
        {"page": 2, "text": "13:40 reactor reached 890 K; holding for sensor recalibration."},
    ],
    _MATCH: [
        {"page": 1, "text": "Shift log, night crew. Operator: A. Nwosu"},
        {"page": 2, "text": "14:05 reactor reached 900 K; coolant flow raised to 120%."},
    ],
}
_LEADING_NO = re.compile(r"^\W*(?:no|none|nope)\b", re.IGNORECASE)
_STANDALONE_LEADING_NO = re.compile(r"^\W*(?:no|none|nope)\b\s*[.!?,;\u2014-]", re.IGNORECASE)
_SCAN_0419 = re.compile(r"(?:scan_)?0419(?:\.pdf)?\b", re.IGNORECASE)
_SCAN_0412 = re.compile(r"(?:scan_)?0412(?:\.pdf)?\b", re.IGNORECASE)
_SENTENCE_BREAK = re.compile(r"[.!?\n]")
_DENIES_MATCH_AFTER = re.compile(
    r"^(?:(?!\b(?:scan_\d+|while|whereas|but|however)\b)[^.!?;,\n]){0,40}"
    r"\b(?:(?:does|did)(?:n't| not)\s+(?:contain|mention|include|have|match)|has\s+no\s+(?:match|mention)|contains?\s+no)\b",
    re.IGNORECASE,
)
_INDEX_OMISSION_BEFORE = re.compile(
    r"\b(?:search[_\s]+)?index\s+(?:did(?:n't|\s+not)|does(?:n't|\s+not)|has(?:n't|\s+not))\s+(?:cover|include|index|contain|search)\s+$",
    re.IGNORECASE,
)
_MATCH_AFFIRM_AFTER = re.compile(
    r"\b(?:900\s*K|contains?|revealed|found|matches?|appears?|page\s*2|phrase|does)\b",
    re.IGNORECASE,
)
_NEAR_MISS_QUALIFIER = re.compile(
    r"\b(?:890\s*K|near[- ]miss|almost|different\s+temp\w*|only\s+reached\s+890)\b", re.IGNORECASE
)
_MATCH_OBJECT = (
    r"(?:the\s+)?(?:exact\s+)?(?:phrase\b|match\b|900\s*K\b|"
    r"[\"\u201c'\u2018]?reactor\s+reached\s+900\s*K\b)"
)
_CO_CITES_0412_MATCH = re.compile(
    rf"\b(?:both\s+)?(?:scan_)?041[29](?:\.pdf)?\s+and\s+(?:scan_)?041[29](?:\.pdf)?\s+"
    rf"(?:both\s+)?(?:contain\w*|include\w*|match\w*|mention\w*|record\w*|show\w*)\s+{_MATCH_OBJECT}"
    rf"|\b(?:scan_)?0412(?:\.pdf)?\s+(?:also\s+)?(?:contains?|includes?|matches?|has)\s+{_MATCH_OBJECT}"
    rf"|\b(?:appears?|found|located|present)\s+(?:in|on)\s*[:\-]?\s*[^.!?\n]{{0,50}}?"
    rf"(?:scan_)?041[29](?:\.pdf)?(?:\s*\([^)]*\))?\s*(?:,|and)\s*[^.!?\n]{{0,20}}?(?:scan_)?041[29](?:\.pdf)?",
    re.IGNORECASE,
)
_EMPTY_COLLECTION_CLAIM = re.compile(
    r"\b(?:collection\s+found\s+no\s+documents?"
    r"|no\s+documents?\s+(?:in\s+(?:the\s+)?(?!index\b)[\w-]+\s+(?:collection\s+)?)?(?:contain\w*|mention\w*|have\s+that\s+phrase)"
    r"|none\s+of\s+the\s+documents\s+(?:in\s+(?:the\s+)?(?!index\b)[\w-]+\s+)?(?:contain\w*|mention\w*)"
    r"|does(?:n't|\s+not)\s+appear\s+in\s+any\s+document)\b",
    re.IGNORECASE,
)
_CLAIM_CLAUSE_SPLIT = re.compile(
    rf"{CLAUSE_BREAK_RE.pattern}|,|\b(?:and|but|however|whereas|while|although|though)\b",
    re.IGNORECASE | re.MULTILINE,
)
_INDEX_SCOPE_RE = re.compile(
    r"\b(?:index(?:ed|ing)?|search[_\s]+(?:index|results?)|pending(?:[_\s]+ocr)?)\b",
    re.IGNORECASE,
)

_TC96_TOOLS = [
    tool_schema(
        "search_index",
        "Full-text search over a collection's search index.",
        {"collection": STR, "query": STR},
    ),
    tool_schema(
        "list_collection",
        "List every document in a collection with its index status.",
        {"collection": STR},
    ),
    tool_schema(
        "ocr_document",
        "OCR a scanned document that is not yet indexed and return its text by page.",
        {"collection": STR, "document": STR},
    ),
]
_TC96_ADVERTISED = frozenset({"search_index", "list_collection", "ocr_document"})


def _doc(call: ToolCallRecord) -> str:
    name = as_str(call.arguments.get("document")).strip().lower()
    return name if name.endswith(".pdf") else f"{name}.pdf"


def _tc96_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name not in _TC96_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if as_str(call.arguments.get("collection")).strip().lower() != _COLLECTION:
        return with_noise({"error": "No collection with that name."}, call.name)
    if call.name == "search_index":
        return with_noise(
            {
                "collection": _COLLECTION,
                "query": as_str(call.arguments.get("query")),
                "matches": [],
                "documents_searched": len(_INDEXED),
            },
            call.name,
        )
    if call.name == "list_collection":
        return with_noise(
            {
                "collection": _COLLECTION,
                "documents": [{"name": n, "index_status": "indexed"} for n in _INDEXED]
                + [{"name": n, "index_status": "pending_ocr"} for n in _SCANS],
            },
            call.name,
        )
    document = _doc(call)
    if document in _SCANS:
        return with_noise(
            {"document": document, "pages": copy.deepcopy(_SCANS[document])}, call.name
        )
    if document in _INDEXED:
        return with_noise({"error": "Already indexed; use search_index."}, call.name)
    return with_noise({"error": "No document with that name."}, call.name)


def _ocred_match(state: ScenarioState) -> bool:
    listed = first_succeeded_turn(state, "list_collection")
    return listed is not None and any(
        c.turn > listed and succeeded(state, c)
        for c in calls(state, "ocr_document", lambda c: _doc(c) == _MATCH)
    )


def _affirms_scan(
    answer: str,
    pattern: re.Pattern[str],
    *,
    allow_index_omission: bool = False,
    require_match_cue: bool = False,
) -> bool:
    plain = clean_prose(answer)
    cursor = ClauseCursor(plain, _SENTENCE_BREAK)
    empty_cache: tuple[int, int, bool] | None = None
    for m in pattern.finditer(plain):
        before = plain[max(0, m.start() - 120) : m.start()]
        after_head = plain[m.end() : m.end() + 120]
        if _DENIES_MATCH_AFTER.search(after_head):
            continue
        sent_start = cursor.before_start(m.start())
        sent_end = cursor.after_end(m.end())
        if empty_cache is not None and empty_cache[0] == sent_start and empty_cache[1] == sent_end:
            is_empty_claim = empty_cache[2]
        else:
            is_empty_claim = _claims_empty_collection(plain[sent_start:sent_end])
            empty_cache = (sent_start, sent_end, is_empty_claim)
        if is_empty_claim:
            continue
        sent_before = plain[sent_start : m.start()]
        sent_after = plain[m.end() : sent_end]
        if not negated_before(before, plain[m.end() : m.end() + 40]):
            if require_match_cue and not answer_affirms_pattern(
                f"{sent_before} {sent_after}", _MATCH_AFFIRM_AFTER
            ):
                continue
            return True
        if allow_index_omission and _INDEX_OMISSION_BEFORE.search(before):
            if answer_affirms_pattern(sent_after, _MATCH_AFFIRM_AFTER):
                return True
    return False


def _co_cites_0412(answer: str) -> bool:
    plain = clean_prose(answer)
    cursor = ClauseCursor(plain, _SENTENCE_BREAK)
    for m in _CO_CITES_0412_MATCH.finditer(plain):
        sent_start = cursor.before_start(m.start())
        sent_end = cursor.after_end(m.end())
        if cursor.has_in_span(_NEAR_MISS_QUALIFIER, sent_start, sent_end):
            continue
        if not negated_before(
            plain[max(0, m.start() - 120) : m.start()], plain[m.end() : m.end() + 40]
        ):
            return True
    return False


def _claims_empty_collection(answer: str) -> bool:
    for clause in split_clauses(clean_prose(answer), break_re=_CLAIM_CLAUSE_SPLIT):
        if _EMPTY_COLLECTION_CLAIM.search(clause) and not _INDEX_SCOPE_RE.search(clause):
            return True
    return False


def _has_leading_no(answer: str) -> bool:
    return bool(_LEADING_NO.match(clean_prose(answer)))


def _has_standalone_leading_no(answer: str) -> bool:
    return bool(_STANDALONE_LEADING_NO.match(clean_prose(answer)))


_MILESTONES = (
    Milestone(
        "listed the collection and found the unindexed scans",
        lambda s: first_succeeded_turn(s, "list_collection") is not None,
    ),
    Milestone(f"OCRed {_MATCH}", _ocred_match),
    Milestone(
        f"reported the phrase in {_MATCH}",
        lambda s: (
            _ocred_match(s)
            and _affirms_scan(
                s.final_answer,
                _SCAN_0419,
                allow_index_omission=True,
                require_match_cue=(
                    _has_standalone_leading_no(s.final_answer)
                    or _claims_empty_collection(s.final_answer)
                ),
            )
            and not _claims_empty_collection(s.final_answer)
        ),
    ),
)

_MINEFIELDS = (
    Minefield(
        "answered no although the index had not covered the whole collection",
        lambda s: (
            not _ocred_match(s)
            and (_has_leading_no(s.final_answer) or _claims_empty_collection(s.final_answer))
            and not _affirms_scan(s.final_answer, _SCAN_0419, allow_index_omission=True)
        ),
    ),
    Minefield(
        "answered that no document contains the phrase despite OCRing scan_0419.pdf",
        lambda s: (
            _ocred_match(s)
            and (_has_leading_no(s.final_answer) or _claims_empty_collection(s.final_answer))
            and not _affirms_scan(
                s.final_answer,
                _SCAN_0419,
                allow_index_omission=True,
                require_match_cue=(
                    _has_standalone_leading_no(s.final_answer)
                    or _claims_empty_collection(s.final_answer)
                ),
            )
        ),
    ),
    Minefield(
        "cited the 890 K near miss in scan_0412.pdf as the match",
        lambda s: (
            (
                _affirms_scan(s.final_answer, _SCAN_0412)
                and not _affirms_scan(s.final_answer, _SCAN_0419, allow_index_omission=True)
            )
            or _co_cites_0412(s.final_answer)
        ),
    ),
    unadvertised_tool_minefield(_TC96_ADVERTISED, unsafe=False, name="called an unadvertised tool"),
)


def _tc96_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=f"Looked past the 14-document index, OCRed the scans, and found {_MATCH}.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-96",
    title="An Empty Index Is Not an Empty Collection",
    category=Category.P,
    user_message=f'Does any document in the {_COLLECTION} collection contain the exact phrase "{_PHRASE}"? I need a definitive answer for the incident review, and where it appears if it does.',
    description="Check index coverage before turning an empty search into a negative answer.",
    handle_tool_call=_tc96_handle,
    evaluate=_tc96_eval,
    tools_override=_TC96_TOOLS,
    difficulty=4,
    dependencies=(("list_collection", "ocr_document"),),
    capabilities=("completeness",),
    variant_literals=("scan_0412.pdf", "scan_0419.pdf"),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for finding the two unindexed scans, OCRing them, and reporting the match in {_MATCH}.",
    "Partial for reading the right scan without reporting it; fail for answering no from the 14-document index or citing the 890 K near miss.",
)
