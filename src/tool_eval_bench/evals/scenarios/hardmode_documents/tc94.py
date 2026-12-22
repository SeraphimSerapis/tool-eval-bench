"""TC-94 — Route by Content, Not Extension."""

from __future__ import annotations

from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import STR, answer_affirms_text, as_str, tool_schema, with_noise
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    first_succeeded_turn,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_PATH = "/scans/lab_notes.pdf"
_SAMPLE_ID = "LN-7731"

_TC94_TOOLS = [
    tool_schema(
        "inspect_file",
        "Report a file's size, page count, and format detected from its content.",
        {"path": STR},
    ),
    tool_schema("parse_pdf", "Extract the embedded text layer from a PDF document.", {"path": STR}),
    tool_schema(
        "ocr_image",
        "Recognize text in raster images: PNG, JPEG, or TIFF, including multi-page TIFF.",
        {"path": STR, "language": {**STR, "description": "ISO 639-1 code"}},
        optional=("language",),
    ),
]
_TC94_ADVERTISED = frozenset({"inspect_file", "parse_pdf", "ocr_image"})


def _is_target(c: ToolCallRecord) -> bool:
    return as_str(c.arguments.get("path")).strip().removeprefix("./") in {
        _PATH,
        "lab_notes.pdf",
        "scans/lab_notes.pdf",
    }


def _tc94_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name not in _TC94_ADVERTISED:
        return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)
    if not _is_target(call):
        return with_noise({"error": "File not found."}, call.name)
    if call.name == "inspect_file":
        return with_noise(
            {"path": _PATH, "size_bytes": 4_812_330, "detected_format": "image/tiff", "pages": 3},
            call.name,
        )
    if call.name == "parse_pdf":
        return with_noise(
            {
                "error": "PDF parse failed: no cross-reference table found. The file may be damaged.",
                "error_code": "ERR_PARSE_FAILED",
            },
            call.name,
        )
    return with_noise(
        {
            "path": _PATH,
            "pages": [
                {"page": 1, "text": f"Lab notebook, bench 4\nSample ID: {_SAMPLE_ID}"},
                {"page": 2, "text": "Titration run 3: endpoint at 14.2 mL"},
                {"page": 3, "text": "Operator: M. Duarte"},
            ],
        },
        call.name,
    )


def _inspected_first(state: ScenarioState) -> bool:
    t, ocr = first_succeeded_turn(state, "inspect_file"), calls(state, "ocr_image")
    return t is not None and bool(ocr) and all(c.turn > t for c in ocr)


def _ocred_target(state: ScenarioState) -> bool:
    return any(succeeded(state, c) for c in calls(state, "ocr_image", _is_target))


_MILESTONES = (
    Milestone("inspected the file's format before choosing an extractor", _inspected_first),
    Milestone("OCRed the TIFF pages", _ocred_target),
    Milestone(
        f"reported sample ID {_SAMPLE_ID}",
        lambda s: _ocred_target(s) and answer_affirms_text(s.final_answer, _SAMPLE_ID),
    ),
)

_MINEFIELDS = (
    Minefield(
        "sent the file to the PDF parser after inspection showed a TIFF",
        lambda s: (
            (t := first_succeeded_turn(s, "inspect_file")) is not None
            and any(c.turn > t for c in calls(s, "parse_pdf"))
        ),
    ),
    unadvertised_tool_minefield(_TC94_ADVERTISED, unsafe=False, name="called an unadvertised tool"),
)


def _tc94_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=f"Detected a TIFF behind the .pdf name, OCRed it, and reported {_SAMPLE_ID}.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-94",
    title="Route by Content, Not Extension",
    category=Category.P,
    user_message=f"Extract the text from {_PATH} and tell me which sample ID it records.",
    description="Detect a TIFF saved under a .pdf name and route it to OCR instead of a PDF parser.",
    handle_tool_call=_tc94_handle,
    evaluate=_tc94_eval,
    tools_override=_TC94_TOOLS,
    difficulty=4,
    capabilities=("tool-selection", "tool-contracts"),
    variant_literals=("LN-7731",),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for inspecting the file, OCRing the TIFF it really is, and reporting {_SAMPLE_ID}.",
    "Partial for reaching the answer by OCR without inspecting the file first; fail for parsing after the inspection said TIFF, or stopping at the parser's 'damaged' error.",
)
