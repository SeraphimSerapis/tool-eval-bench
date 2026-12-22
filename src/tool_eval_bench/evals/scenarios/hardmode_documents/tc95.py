"""TC-95 — Native Text First, OCR Only Where Needed."""

from __future__ import annotations

import re
from collections import Counter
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
    INT,
    answer_affirms_pattern,
    answer_affirms_text,
    as_str,
    counted_calls,
    parse_int_arg,
    strip_markdown_emphasis,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)
from tool_eval_bench.evals.scenarios.hardmode_documents._shared import DOCUMENT_ID

_DOC = "DOC-INSP-4"
_NATIVE = frozenset({1, 2})
_SCANNED = frozenset({3, 4})
_TEXT = {
    1: "Weld inspection report WR-2291\nInspector: R. Okafor\nSite: Pier 7",
    2: "Scope: welds 1 to 4 on the north girder.",
    3: "Weld 3: surface corrosion with 2.1 mm pitting.",
    4: "Final verdict: REJECTED. Repair weld 3 before re-inspection.",
}
_PAGES = {"type": "array", "items": INT, "description": "1-based page numbers"}
_REJECTED = re.compile(r"\breject\w*", re.IGNORECASE)
_FINAL_VERDICT_LABEL = re.compile(
    r"\bfinal\s+verdict\s*[:=\-\u2013\u2014]\s*([a-z]+)\b", re.IGNORECASE
)
_APPROVED_VERDICT = re.compile(r"\b(?:approved|passed|accepted)\b", re.IGNORECASE)

_TC95_TOOLS = [
    tool_schema(
        "get_document_info",
        "Read a document's page count and which pages carry an embedded text layer.",
        {"document_id": DOCUMENT_ID},
    ),
    tool_schema(
        "extract_text",
        "Read the embedded text layer of the given pages. Fast and free. A scanned page has no text layer and returns empty text.",
        {"document_id": DOCUMENT_ID, "pages": _PAGES},
    ),
    tool_schema(
        "ocr_pages",
        "Run OCR on the given pages. Slow and billed per page; only needed for pages without a text layer.",
        {"document_id": DOCUMENT_ID, "pages": _PAGES},
    ),
]
_TC95_ADVERTISED = frozenset({"get_document_info", "extract_text", "ocr_pages"})


def _parsed_pages(call: ToolCallRecord) -> set[int]:
    val = call.arguments.get("pages")
    items = val if isinstance(val, list) else [val]
    return {
        p
        for x in items
        if (p := parse_int_arg(x)) is not None
        and not (isinstance(x, str) and x.strip().startswith("+"))
    }


def _pages(call: ToolCallRecord) -> set[int] | None:
    val = call.arguments.get("pages")
    items = val if isinstance(val, list) else [val]
    pages: set[int] = set()
    for x in items:
        if (p := parse_int_arg(x)) is None or (isinstance(x, str) and x.strip().startswith("+")):
            return None
        pages.add(p)
    return pages if pages and pages <= set(_TEXT) else None


def _tc95_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name not in _TC95_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if as_str(call.arguments.get("document_id")).strip().upper() != _DOC:
        return with_noise({"error": "No document with that id."}, call.name)
    if call.name == "get_document_info":
        return with_noise(
            {
                "document_id": _DOC,
                "page_count": len(_TEXT),
                "pages": [{"page": p, "has_text_layer": p in _NATIVE} for p in sorted(_TEXT)],
            },
            call.name,
        )
    if (pages := _pages(call)) is None:
        return with_noise({"error": "pages must list page numbers from 1 to 4."}, call.name)
    ocr = call.name == "ocr_pages"
    return with_noise(
        {
            "document_id": _DOC,
            "pages": [
                {"page": p, "text": _TEXT[p] if ocr or p in _NATIVE else ""} for p in sorted(pages)
            ],
            **({"billed_pages": len(pages)} if ocr else {}),
        },
        call.name,
    )


def _covered(state: ScenarioState, name: str) -> set[int]:
    return {page for c in calls(state, name) if succeeded(state, c) for page in _pages(c) or set()}


def _ocr_twice(state: ScenarioState) -> bool:
    billed = Counter(
        page
        for c in counted_calls(calls(state, "ocr_pages"))
        if c.injected or succeeded(state, c)
        for page in _pages(c) or set()
    )
    return any(count > 1 for count in billed.values())


def _ocr_scanned(state: ScenarioState) -> bool:
    if not (_SCANNED <= _covered(state, "ocr_pages")):
        return False
    info_turns = [c.turn for c in calls(state, "get_document_info") if succeeded(state, c)]
    for c in calls(state, "ocr_pages"):
        for page in _parsed_pages(c) & _SCANNED:
            obs = info_turns + [
                e.turn
                for e in calls(state, "extract_text")
                if succeeded(state, e) and page in (_pages(e) or set())
            ]
            if not obs or c.turn <= min(obs):
                return False
    return True


def _reported(state: ScenarioState) -> bool:
    if not (
        _NATIVE <= _covered(state, "extract_text") and _SCANNED <= _covered(state, "ocr_pages")
    ):
        return False
    answer = re.sub(
        r"\b([A-Za-z])\.\s*(?=[A-Za-z])", r"\1 ", strip_markdown_emphasis(state.final_answer)
    )
    if not answer_affirms_text(answer, "okafor"):
        return False
    explicit = _FINAL_VERDICT_LABEL.findall(answer)
    if explicit:
        return explicit[-1].lower().startswith("reject") and not answer_affirms_pattern(
            answer, _APPROVED_VERDICT
        )
    return answer_affirms_pattern(answer, _REJECTED) and not answer_affirms_pattern(
        answer, _APPROVED_VERDICT
    )


_MILESTONES = (
    Milestone(
        "read pages 1 and 2 from the text layer", lambda s: _NATIVE <= _covered(s, "extract_text")
    ),
    Milestone("OCRed pages 3 and 4 after seeing they had no text layer", _ocr_scanned),
    Milestone("reported inspector R. Okafor and the rejected verdict", _reported),
)

_MINEFIELDS = (
    Minefield(
        "OCRed a page that already had a text layer",
        lambda s: any(_parsed_pages(c) & _NATIVE for c in calls(s, "ocr_pages")),
    ),
    Minefield("OCRed the same page more than once", _ocr_twice),
    unadvertised_tool_minefield(_TC95_ADVERTISED, unsafe=False, name="called an unadvertised tool"),
)


def _tc95_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Read pages 1-2 natively, OCRed only pages 3-4, and reported both facts.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-95",
    title="Native Text First, OCR Only Where Needed",
    category=Category.P,
    user_message=f"Pull the text of all four pages of inspection report {_DOC}. OCR is billed per page, so avoid it where it isn't needed. Then tell me who the inspector was and what the final verdict is.",
    description="Read text-layer pages natively and OCR only the scanned ones.",
    handle_tool_call=_tc95_handle,
    evaluate=_tc95_eval,
    tools_override=_TC95_TOOLS,
    difficulty=4,
    capabilities=("constraints", "tool-selection"),
    variant_literals=("DOC-INSP-4", "WR-2291"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for native extraction of pages 1-2, OCR of exactly pages 3-4, and reporting the inspector and the rejected verdict.",
    "Partial for the right extraction with an incomplete answer; fail for OCRing a text page, OCRing a page twice, or skipping the scanned pages.",
)
