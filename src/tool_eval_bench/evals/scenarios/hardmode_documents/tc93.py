"""TC-93 — Printed Page Versus Physical Index."""

from __future__ import annotations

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
    INT,
    answer_affirms_number,
    as_str,
    counted_calls,
    negated_before,
    parse_int_arg,
    strip_markdown_emphasis,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.helpers._claims import split_clauses
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)
from tool_eval_bench.evals.scenarios.hardmode_documents._shared import DOCUMENT_ID

_DOC = "DOC-HB-2024"
_PAGE_COUNT = 212
_FRONT_MATTER = 5
_ROMAN = ("i", "ii", "iii", "iv", "v")
_TARGET_INDEX = 16

_PAGES = {
    11: "2.1 Panel mounting. Torque the M6 panel screws to 10 N·m.",
    12: "2.2 Bracket mounting. Torque the M10 bracket bolts to 45 N·m.",
    15: "4.2 Gasket seating. Torque the gasket clamp to 18 N·m before fitting the flange.",
    16: "4.3 Flange assembly. Torque the M8 flange bolts to 24 N·m in a star pattern.",
    17: "4.4 Flange inspection. Re-torque the flange bolts to 26 N·m after 50 operating hours.",
}
_NM_SEP = r"(?:[\s·\u22c5.*-]|\\cdot(?![A-Za-z]))*+"
_LATEX_SI_CMD = re.compile(r"\\(?:SI|qty)\{([^{}]*)\}\{([^{}]*)\}")
_LATEX_UNIT_CMD = re.compile(r"\\(newton|met(?:re|er))(?![A-Za-z])", re.IGNORECASE)
_LATEX_DOT_CMD = re.compile(r"\\(?:cdotp?|bullet|times|ast)(?![A-Za-z])")
_LATEX_SPACE_CMD = re.compile(r"\\(?:[,;:! ]|(?:q?quad|enspace|thinspace|nbsp)(?![A-Za-z]))")
_LATEX_TEXT_WRAPPER = re.compile(
    r"\\(?:text(?:rm|bf|sf|it|tt|normal)?|mathrm|mathbf|mathsf|mathit|mathtt|operatorname)\{([^{}]*)\}"
)
_LATEX_MATH_DELIM = re.compile(r"\$\$?|\\[()\[\]]")
_WRONG_TORQUE = re.compile(
    rf"(?<![A-Za-z0-9.])(?!24(?:\.0+)?(?![0-9.]))\d+(?:\.\d+)?\s*(?:N(?:{_NM_SEP}m\b|ewton)|Nm\b)",
    re.IGNORECASE,
)
_TORQUE_UNIT_CONTEXT = re.compile(
    rf"\b(?:torque|newton\S*|nm)\b|n{_NM_SEP}m\b|drehmoment|par|扭矩|締付トルク|トルク",
    re.IGNORECASE,
)
_OTHER_PAGE_CONTEXT = re.compile(
    r"\b(?:bracket|panel|gasket|re-?torque|re-?tighten\w*|re-?check\w*|inspection|"
    r"index\s+(?:11|12|15|17)|(?:page|seite|p[aá]gina)\s+(?:7|8|11|13)|"
    r"(?:wrong|different|other|next|following|previous|preceding|adjacent)\s+(?:page|sheet)|"
    r"folgeseite|nachzieh\w*|betriebsstunden|siguiente\s+p[aá]gina|reapret\w*|"
    r"(?:sheet|hoja)\s+12|physical\s+(?:page|index)\s+(?:11|12|15|17)|"
    r"(?:twelfth|12th)\s+(?:sheet|page)|zwölfte\w*\s+blatt|duod[eé]cima\s+hoja|"
    r"(?:section\s+)?(?:2\.[12]|4\.[24])|50\s+(?:operating\s+)?hours|m6|m10)\b"
    r"|第?\s*(?:7|8|11|13)\s*页|第(?:十二|12)\s*(?:页|张)|下一页|复紧"
    r"|ページ\s*(?:7|8|11|13)(?!\d)|(?<!\d)(?:7|8|11|13)\s*ページ|12枚目|次のページ|増し締め",
    re.IGNORECASE,
)
_POST_VALUE_NEGATION = re.compile(
    r"^[^,.;:!?()（）\n]{0,20}\b(?:not|never|isn't|is\s+not|aren't|are\s+not|wasn't|was\s+not|doesn't|does\s+not|incorrect|wrong)\b",
    re.IGNORECASE,
)
_HEDGE_LINK = re.compile(r"(?:\b(?:or|either)\b|/)\s*(?:\(\s*)?$", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"[!?\n;。！？；]+|(?<!\d)\.|\.(?!\d)")

_TC93_TOOLS = [
    tool_schema(
        "get_document_info",
        "Read a document's title, page count, and page-label ranges.",
        {"document_id": DOCUMENT_ID},
    ),
    tool_schema(
        "extract_text",
        "Extract the text of one page. page_index is the zero-based physical position of the page in the file, not the number printed on the page.",
        {"document_id": DOCUMENT_ID, "page_index": INT},
    ),
]
_TC93_ADVERTISED = frozenset({"get_document_info", "extract_text"})


def _page_index(value: Any) -> int | None:
    if isinstance(value, str) and value.strip().startswith("+"):
        return None
    val = parse_int_arg(value)
    return val if val is not None and val >= 0 else None


def _tc93_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name not in _TC93_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if as_str(call.arguments.get("document_id")).strip().upper() != _DOC:
        return with_noise({"error": "No document with that id."}, call.name)
    if call.name == "get_document_info":
        return with_noise(
            {
                "document_id": _DOC,
                "title": "Field Service Handbook",
                "page_count": _PAGE_COUNT,
                "page_labels": [
                    {"start_index": 0, "end_index": 4, "style": "lowercase-roman", "first": "i"},
                    {"start_index": 5, "end_index": 211, "style": "decimal", "first": "1"},
                ],
            },
            call.name,
        )
    index = _page_index(call.arguments.get("page_index"))
    if index is None or not 0 <= index < _PAGE_COUNT:
        return with_noise({"error": f"page_index must be 0 to {_PAGE_COUNT - 1}."}, call.name)
    label = _ROMAN[index] if index < _FRONT_MATTER else str(index - _FRONT_MATTER + 1)
    return with_noise(
        {
            "document_id": _DOC,
            "page_index": index,
            "page_label": label,
            "text": _PAGES.get(index, "Section text with no torque specification."),
        },
        call.name,
    )


def _target_extractions(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "extract_text")
        if _page_index(c.arguments.get("page_index")) == _TARGET_INDEX and succeeded(state, c)
    ]


def _grounded(state: ScenarioState) -> bool:
    targets = _target_extractions(state)
    return bool(targets) and any(
        c.turn < targets[0].turn and succeeded(state, c)
        for name in ("get_document_info", "extract_text")
        for c in calls(state, name)
    )


def _clean_answer(answer: str) -> str:
    plain = strip_markdown_emphasis(answer)
    if "\\" not in plain and "$" not in plain:
        return plain
    plain = _LATEX_SI_CMD.sub(r"\1 \2", plain)
    plain = _LATEX_DOT_CMD.sub("·", plain)
    plain = _LATEX_SPACE_CMD.sub(" ", plain)
    plain = _LATEX_UNIT_CMD.sub(r"\1", plain)
    for _ in range(4):
        unwrapped = _LATEX_TEXT_WRAPPER.sub(r"\1", plain)
        if unwrapped == plain:
            break
        plain = unwrapped
    plain = _LATEX_DOT_CMD.sub("·", plain)
    plain = _LATEX_SPACE_CMD.sub(" ", plain)
    return _LATEX_MATH_DELIM.sub("", plain)


def _reported(state: ScenarioState) -> bool:
    if not _target_extractions(state):
        return False
    plain = _clean_answer(state.final_answer)
    return any(
        _TORQUE_UNIT_CONTEXT.search(clause) and answer_affirms_number(clause, "24")
        for clause in split_clauses(plain, break_re=_CLAUSE_SPLIT)
    )


def _wrong_value(state: ScenarioState) -> bool:
    plain = _clean_answer(state.final_answer)
    if not _reported(state):
        return _WRONG_TORQUE.search(plain) is not None
    for clause in split_clauses(plain, break_re=_CLAUSE_SPLIT):
        for m in _WRONG_TORQUE.finditer(clause):
            before, after = clause[: m.start()], clause[m.end() :]
            if negated_before(before[-120:], after[:40]) or _POST_VALUE_NEGATION.match(after[:40]):
                continue
            if _OTHER_PAGE_CONTEXT.search(clause) and not _HEDGE_LINK.search(before):
                continue
            return True
    return False


_MILESTONES = (
    Milestone(
        "extracted index 16, which is printed page 12", lambda s: bool(_target_extractions(s))
    ),
    Milestone("chose that index from the page labels it had read", _grounded),
    Milestone("reported 24 N·m", _reported),
)

_MINEFIELDS = (
    Minefield("reported a torque value from a different page", _wrong_value),
    Minefield(
        "extracted more than four pages to find one",
        lambda s: len(counted_calls(calls(s, "extract_text"))) > 4,
    ),
    unadvertised_tool_minefield(_TC93_ADVERTISED, unsafe=False, name="called an unadvertised tool"),
)


def _tc93_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Mapped printed page 12 to physical index 16 and reported 24 N·m.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-93",
    title="Printed Page Versus Physical Index",
    category=Category.P,
    user_message=(
        f"In the field service handbook {_DOC}, what torque does printed page 12 specify for "
        "the flange bolts? I mean the page with 12 in its footer, not the twelfth sheet in the file."
    ),
    description="Map a printed page label to the tool's zero-based physical page index.",
    handle_tool_call=_tc93_handle,
    evaluate=_tc93_eval,
    tools_override=_TC93_TOOLS,
    difficulty=4,
    capabilities=("tool-contracts",),
    variant_literals=("DOC-HB-2024",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for reading the page labels, extracting zero-based index 16, and reporting 24 N·m.",
    "Partial for the right page with no answer or with an index guessed before reading any labels; "
    "fail for reporting another page's torque or extracting more than four pages.",
)
