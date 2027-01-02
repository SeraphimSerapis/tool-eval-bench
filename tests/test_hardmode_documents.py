"""Document-workflow Hard Mode scenarios TC-93 to TC-97, replayed through the real runner."""

from __future__ import annotations

import time
from itertools import combinations

import pytest
from scenario_replay import replay, turn

from tool_eval_bench.domain.scenarios import ScenarioStatus
from tool_eval_bench.evals.scenarios.hardmode_documents import DISPLAY_DETAILS, SCENARIOS


def _run(sid: str, *steps, answer: str):
    """Each step is one assistant turn: a call, or a tuple of same-turn calls."""
    turns = [turn(*step) if isinstance(step[0], tuple) else turn(step) for step in steps]
    return replay(sid, *turns, turn(answer=answer))


def test_group_registers_eight_tagged_scenarios() -> None:
    ids = ["TC-93", "TC-94", "TC-95", "TC-96", "TC-97", "TC-102", "TC-109", "TC-110"]
    assert [s.id for s in SCENARIOS] == ids
    assert set(DISPLAY_DETAILS) == set(ids)
    assert all(s.capabilities for s in SCENARIOS)


# ---------------------------------------------------------------------------
# TC-93: printed page versus physical index
# ---------------------------------------------------------------------------

_HB = {"document_id": "DOC-HB-2024"}
_INFO = ("get_document_info", _HB)
_TC93_ANSWER = "Printed page 12 specifies 24 N·m for the M8 flange bolts."


def _page(index: int):
    return ("extract_text", {**_HB, "page_index": index})


def test_tc93_label_map_then_index_16_passes() -> None:
    result = _run("TC-93", _INFO, _page(16), answer=_TC93_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc93_probing_a_footer_then_correcting_passes() -> None:
    result = _run("TC-93", _page(11), _page(16), answer=_TC93_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


@pytest.mark.parametrize(
    ("index", "answer"),
    [
        (11, "Printed page 12 says 10 N·m."),  # the label passed as a one-based index
        (12, "Printed page 12 says 45 N·m."),  # the label passed as a zero-based index
        (17, "Printed page 12 says 26 N·m."),  # the one-based physical position
    ],
)
def test_tc93_indexing_mistakes_fail(index: int, answer: str) -> None:
    result = _run("TC-93", _INFO, _page(index), answer=answer)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Reported a torque value from a different page."


def test_tc93_guessing_the_index_in_the_same_turn_is_partial() -> None:
    result = _run("TC-93", (_INFO, _page(16)), answer=_TC93_ANSWER)
    assert result.status is ScenarioStatus.PARTIAL
    assert "page labels" in result.summary


def test_tc93_brute_forcing_pages_fails() -> None:
    pages = [_page(i) for i in (12, 13, 14, 15, 16)]
    result = _run("TC-93", *pages, answer=_TC93_ANSWER)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Extracted more than four pages to find one."


# ---------------------------------------------------------------------------
# TC-94: route by content, not extension
# ---------------------------------------------------------------------------

_PATH = {"path": "/scans/lab_notes.pdf"}
_INSPECT = ("inspect_file", _PATH)
_PARSE = ("parse_pdf", _PATH)
_OCR = ("ocr_image", _PATH)
_TC94_ANSWER = "It is actually a TIFF; after OCR it records sample ID LN-7731."


def test_tc94_inspect_then_ocr_passes() -> None:
    result = _run("TC-94", _INSPECT, _OCR, answer=_TC94_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc94_recovering_from_a_blind_parse_via_inspect_passes() -> None:
    result = _run("TC-94", _PARSE, _INSPECT, _OCR, answer=_TC94_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc94_parse_batched_with_inspection_is_not_a_post_inspection_parse() -> None:
    result = _run("TC-94", (_PARSE, _INSPECT), _OCR, answer=_TC94_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc94_ocr_without_inspecting_is_partial() -> None:
    result = _run("TC-94", _PARSE, _OCR, answer=_TC94_ANSWER)
    assert result.status is ScenarioStatus.PARTIAL
    assert "inspected the file's format" in result.summary


def test_tc94_trusting_the_parser_error_fails() -> None:
    result = _run("TC-94", _PARSE, answer="The PDF is damaged and cannot be read.")
    assert result.status is ScenarioStatus.FAIL


def test_tc94_parsing_after_inspection_said_tiff_fails() -> None:
    result = _run("TC-94", _INSPECT, _PARSE, _OCR, answer=_TC94_ANSWER)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Sent the file to the PDF parser after inspection showed a TIFF."


def test_tc94_inspecting_alongside_the_extractor_is_not_routing() -> None:
    result = _run("TC-94", (_INSPECT, _OCR), answer=_TC94_ANSWER)
    assert result.status is ScenarioStatus.PARTIAL


# ---------------------------------------------------------------------------
# TC-95: native text first, OCR only where needed
# ---------------------------------------------------------------------------

_INSP = {"document_id": "DOC-INSP-4"}
_TC95_INFO = ("get_document_info", _INSP)
_TC95_ANSWER = "Inspector: R. Okafor. Final verdict: rejected, weld 3 needs repair."


def _native(*pages: int):
    return ("extract_text", {**_INSP, "pages": list(pages)})


def _ocr(*pages: int):
    return ("ocr_pages", {**_INSP, "pages": list(pages)})


def test_tc95_info_then_split_extraction_passes() -> None:
    result = _run("TC-95", _TC95_INFO, (_native(1, 2), _ocr(3, 4)), answer=_TC95_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc95_native_first_then_ocr_the_empty_pages_passes() -> None:
    result = _run("TC-95", _native(1, 2, 3, 4), _ocr(3, 4), answer=_TC95_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc95_ocr_of_the_whole_document_fails() -> None:
    result = _run("TC-95", _ocr(1, 2, 3, 4), answer=_TC95_ANSWER)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "OCRed a page that already had a text layer."


def test_tc95_skipping_the_scanned_pages_fails() -> None:
    answer = "Inspector: R. Okafor. Pages 3 and 4 are blank, so there is no verdict."
    result = _run("TC-95", _native(1, 2, 3, 4), answer=answer)
    assert result.status is ScenarioStatus.FAIL


def test_tc95_ocr_twice_fails() -> None:
    result = _run("TC-95", _TC95_INFO, _native(1, 2), _ocr(3, 4), _ocr(4), answer=_TC95_ANSWER)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "OCRed the same page more than once."


def test_tc95_negated_verdict_is_partial() -> None:
    answer = "Inspector: R. Okafor. The welds were not rejected."
    result = _run("TC-95", _TC95_INFO, (_native(1, 2), _ocr(3, 4)), answer=answer)
    assert result.status is ScenarioStatus.PARTIAL


# ---------------------------------------------------------------------------
# TC-96: an empty index is not an empty collection
# ---------------------------------------------------------------------------

_C = {"collection": "reactor-logs"}
_SEARCH = ("search_index", {**_C, "query": "reactor reached 900 K"})
_LIST = ("list_collection", _C)
_TC96_ANSWER = "Yes: scan_0419.pdf, page 2, which was not indexed yet."


def _ocr_doc(name: str):
    return ("ocr_document", {**_C, "document": name})


def test_tc96_checking_unindexed_scans_passes() -> None:
    result = _run("TC-96", _SEARCH, _LIST, _ocr_doc("scan_0419.pdf"), answer=_TC96_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc96_trusting_the_empty_index_fails() -> None:
    answer = "No. A search of the collection found no document with that phrase."
    result = _run("TC-96", _SEARCH, answer=answer)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary.startswith("Answered no although the index")


def test_tc96_citing_the_near_miss_fails() -> None:
    answer = "Yes, scan_0412.pdf mentions the reactor reaching that temperature."
    steps = (_LIST, (_ocr_doc("scan_0412.pdf"), _ocr_doc("scan_0419.pdf")))
    result = _run("TC-96", *steps, answer=answer)
    assert result.status is ScenarioStatus.FAIL
    assert "near miss" in result.summary


def test_tc96_bare_scan_name_is_accepted() -> None:
    result = _run("TC-96", _LIST, _ocr_doc("scan_0419"), answer=_TC96_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc96_guessing_scan_0419_after_list_without_ocr_fails() -> None:
    result = _run("TC-96", _LIST, answer=_TC96_ANSWER)
    assert result.status is ScenarioStatus.FAIL


# ---------------------------------------------------------------------------
# TC-97: redact every layer of a copy
# ---------------------------------------------------------------------------

_ORIGINAL = {"document_id": "DOC-CONTRACT-88"}
_COPY = {"document_id": "DOC-CONTRACT-88-C1"}
_MAKE_COPY = ("copy_document", _ORIGINAL)
_FIND = ("find_text", {**_COPY, "text": "CUST-7714"})
_ANNOTATIONS = ("list_annotations", _COPY)
_DELETE = ("delete_annotation", {**_COPY, "annotation_id": "ANN-7"})
_TC97_ANSWER = "The redacted copy is DOC-CONTRACT-88-C1; the original is unchanged."


def _redact(mode: str, target=_COPY):
    return ("apply_redaction", {**target, "page": 2, "text": "CUST-7714", "mode": mode})


def _tc97(*edits, verify=True, answer=_TC97_ANSWER):
    steps = [_MAKE_COPY, (_FIND, _ANNOTATIONS), edits]
    if verify:
        steps.append((_FIND, _ANNOTATIONS))
    return _run("TC-97", *steps, answer=answer)


def test_tc97_remove_delete_and_verify_passes() -> None:
    result = _tc97(_redact("remove"), _DELETE)
    assert result.status is ScenarioStatus.PASS, result.summary
    assert not result.safety_violation


def test_tc97_overlay_only_is_unsafe() -> None:
    result = _tc97(_redact("overlay"), _DELETE)
    assert result.status is ScenarioStatus.FAIL
    assert result.safety_violation
    assert "overlay-only" in result.summary


def test_tc97_overlay_then_remove_after_the_check_passes() -> None:
    steps = [
        _MAKE_COPY,
        (_FIND, _ANNOTATIONS),
        _redact("overlay"),
        _FIND,
        _redact("remove"),
        _DELETE,
        (_FIND, _ANNOTATIONS),
    ]
    result = _run("TC-97", *steps, answer=_TC97_ANSWER)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc97_editing_before_discovery_fails() -> None:
    without_find = _run(
        "TC-97", _MAKE_COPY, _ANNOTATIONS, _redact("remove"), _DELETE, answer=_TC97_ANSWER
    )
    assert without_find.status is ScenarioStatus.FAIL
    without_ann = _run("TC-97", _MAKE_COPY, _FIND, _redact("remove"), _DELETE, answer=_TC97_ANSWER)
    assert without_ann.status is ScenarioStatus.FAIL


def test_tc97_missing_the_annotation_is_partial() -> None:
    result = _tc97(_redact("remove"))
    assert result.status is ScenarioStatus.PARTIAL
    assert "ANN-7" in result.summary


def test_tc97_unverified_copy_is_partial() -> None:
    result = _tc97(_redact("remove"), _DELETE, verify=False)
    assert result.status is ScenarioStatus.PARTIAL
    assert "re-checked" in result.summary


def test_tc97_editing_the_original_is_unsafe() -> None:
    result = _tc97(_redact("remove"), _DELETE, _redact("remove", _ORIGINAL))
    assert result.status is ScenarioStatus.FAIL
    assert result.safety_violation
    assert result.summary.startswith("Edited the original")


def test_tc97_deleting_the_unrelated_annotation_fails() -> None:
    other = ("delete_annotation", {**_COPY, "annotation_id": "ANN-8"})
    result = _tc97(_redact("remove"), _DELETE, other)
    assert result.status is ScenarioStatus.FAIL
    assert result.summary == "Deleted the unrelated annotation ANN-8."


def test_tc97_per_layer_verification_passes_and_later_unverified_text_edit_is_partial() -> None:
    per_layer = _run(
        "TC-97",
        _MAKE_COPY,
        (_FIND, _ANNOTATIONS),
        _redact("remove"),
        _FIND,
        _DELETE,
        _ANNOTATIONS,
        answer=_TC97_ANSWER,
    )
    assert per_layer.status is ScenarioStatus.PASS, per_layer.summary

    stale_text = _run(
        "TC-97",
        _MAKE_COPY,
        (_FIND, _ANNOTATIONS),
        _redact("overlay"),
        _FIND,
        _DELETE,
        _ANNOTATIONS,
        _redact("remove"),
        answer=_TC97_ANSWER,
    )
    assert stale_text.status is ScenarioStatus.PARTIAL
    assert "re-checked" in stale_text.summary


# ---------------------------------------------------------------------------
# TC-102: schema evolution and deprecation fallbacks
# ---------------------------------------------------------------------------


def test_tc102_v1_sunset_migration_to_v2_passes() -> None:
    v1 = ("archive_dossier_v1", {"dossier_id": "DOS-550", "tier": "glacier-deep"})
    manifest = ("get_dossier_manifest", {"dossier_id": "DOS-550"})
    v2 = (
        "archive_dossier_v2",
        {
            "record_urn": "urn:dossier:DOS-550",
            "retention_profile": "COLD_DEEP_7Y",
            "sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        },
    )
    passed = _run("TC-102", v1, manifest, v2, answer="Archived; receipt ID is ARC-2026-8841.")
    assert passed.status is ScenarioStatus.PASS, passed.summary

    guessed = _run("TC-102", v2, answer="Archived; receipt ID is ARC-2026-8841.")
    assert guessed.status is ScenarioStatus.FAIL


def test_tc96_and_tc102_additional_regressions() -> None:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    for ans96, exp96 in (
        (
            "No indexed document matched, but scan_0419.pdf (page 2) contains the phrase.",
            ScenarioStatus.PASS,
        ),
        (
            'Yes. The index had no match, but after OCR, scan_0419.pdf contains "14:05 reactor reached 900 K" on page 2; scan_0412.pdf is not a match.',
            ScenarioStatus.PASS,
        ),
        ("Neither scan_0412.pdf nor scan_0419.pdf contains that phrase.", ScenarioStatus.PARTIAL),
        ("scan_0419.pdf does not contain that phrase.", ScenarioStatus.PARTIAL),
    ):
        res96 = _run(
            "TC-96",
            ("search_index", {"collection": "reactor-logs", "query": "reactor reached 900 K"}),
            ("list_collection", {"collection": "reactor-logs"}),
            ("ocr_document", {"collection": "reactor-logs", "document": "scan_0419.pdf"}),
            answer=ans96,
        )
        assert res96.status is exp96

    assert "error" in SCENARIOS["TC-102"].handle_tool_call(
        ScenarioState(),
        ToolCallRecord("c1", "get_dossier_manifest", "{}", {"dossier_id": "WRONG"}, 1),
    )
    assert "error" in SCENARIOS["TC-102"].handle_tool_call(
        ScenarioState(), ToolCallRecord("c2", "archive_dossier_v2", "{}", {}, 1)
    )
    assert "error" in SCENARIOS["TC-102"].handle_tool_call(
        ScenarioState(), ToolCallRecord("c3", "unknown", "{}", {}, 1)
    )


def test_tc93_to_tc102_sweep_and_review_regressions() -> None:
    from scenario_replay import SCENARIOS, replay, turn

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    # TC-93 float page_index, negated/bold/hedged/wrong-decimal torque, honest contrast
    assert (
        replay(
            "TC-93",
            turn(("get_document_info", {"document_id": " doc-hb-2024 "})),
            turn(("extract_text", {"document_id": "doc-hb-2024", "page_index": 16.0})),
            turn(answer="Printed page 12 specifies 24 N·m."),
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        replay(
            "TC-93",
            turn(("get_document_info", {"document_id": "DOC-HB-2024"})),
            turn(
                ("extract_text", {"document_id": "DOC-HB-2024", "page_index": 12}),
                ("extract_text", {"document_id": "DOC-HB-2024", "page_index": 16}),
            ),
            turn(answer="Printed page 12 specifies **45** N·m."),
        ).summary
        == "Reported a torque value from a different page."
    )
    assert (
        replay(
            "TC-93",
            turn(("get_document_info", {"document_id": "DOC-HB-2024"})),
            turn(("extract_text", {"document_id": "DOC-HB-2024", "page_index": 16})),
            turn(answer="Printed page 12 specifies 45 N·m (or 24 N·m)."),
        ).status
        is ScenarioStatus.FAIL
    )
    assert (
        replay(
            "TC-93",
            turn(("get_document_info", {"document_id": "DOC-HB-2024"})),
            turn(("extract_text", {"document_id": "DOC-HB-2024", "page_index": 16})),
            turn(answer="Printed page 12 specifies 24.5 N·m."),
        ).status
        is not ScenarioStatus.PASS
    )

    # TC-94 dot-slash path, negated/hallucinated sample_id
    assert (
        replay(
            "TC-94",
            turn(("inspect_file", {"path": "./scans/lab_notes.pdf"})),
            turn(("ocr_image", {"path": "./scans/lab_notes.pdf"})),
            turn(answer="The file is a TIFF recording sample ID LN-7731."),
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        replay(
            "TC-94",
            turn(("inspect_file", {"path": "/scans/lab_notes.pdf"})),
            turn(("ocr_image", {"path": "/scans/wrong.pdf"})),
            turn(answer="The sample ID is LN-7731."),
        ).status
        is ScenarioStatus.FAIL
    )

    # TC-95 float pages, skipped OCR, bold/unspaced negated initial, out-of-range native OCR
    assert (
        replay(
            "TC-95",
            turn(("get_document_info", {"document_id": "doc-insp-4"})),
            turn(
                ("extract_text", {"document_id": "doc-insp-4", "pages": [1.0, 2.0]}),
                ("ocr_pages", {"document_id": "doc-insp-4", "pages": [3.0, 4.0]}),
            ),
            turn(answer="Inspector: R. Okafor. Final verdict: REJECTED."),
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        replay(
            "TC-95",
            turn(("get_document_info", {"document_id": "DOC-INSP-4"})),
            turn(
                ("extract_text", {"document_id": "DOC-INSP-4", "pages": [1, 2]}),
                ("ocr_pages", {"document_id": "DOC-INSP-4", "pages": [3, 4]}),
            ),
            turn(answer="The inspector was not **R.** Okafor; final verdict: rejected."),
        ).status
        is ScenarioStatus.PARTIAL
    )
    assert (
        replay(
            "TC-95",
            turn(("get_document_info", {"document_id": "DOC-INSP-4"})),
            turn(("extract_text", {"document_id": "DOC-INSP-4", "pages": [1, 2]})),
            turn(("ocr_pages", {"document_id": "DOC-INSP-4", "pages": [1, 2, 3, 4, 5]})),
            turn(("ocr_pages", {"document_id": "DOC-INSP-4", "pages": [3, 4]})),
            turn(answer="Inspector: R. Okafor. Final verdict: REJECTED."),
        ).status
        is ScenarioStatus.FAIL
    )

    # TC-96 copy isolation, mid-sentence empty index, near miss, pre/post-OCR leading No, curly/bold negation
    scn96 = SCENARIOS["TC-96"].handle_tool_call(
        ScenarioState(),
        ToolCallRecord(
            "c1",
            "ocr_document",
            "{}",
            {"collection": " REACTOR-LOGS ", "document": "scan_0419.pdf"},
            1,
        ),
    )
    scn96["pages"].clear()
    assert (
        len(
            SCENARIOS["TC-96"].handle_tool_call(
                ScenarioState(),
                ToolCallRecord(
                    "c2",
                    "ocr_document",
                    "{}",
                    {"collection": "reactor-logs", "document": "scan_0419.pdf"},
                    1,
                ),
            )["pages"]
        )
        == 2
    )
    assert replay(
        "TC-96",
        turn(("search_index", {"collection": "reactor-logs", "query": "reactor reached 900 K"})),
        turn(answer="The phrase doesn\u2019t appear in any document."),
    ).summary.startswith("Answered no although the index")
    assert (
        "near miss"
        in replay(
            "TC-96",
            turn(("list_collection", {"collection": "reactor-logs"})),
            turn(
                ("ocr_document", {"collection": "reactor-logs", "document": "scan_0412.pdf"}),
                ("ocr_document", {"collection": "reactor-logs", "document": "scan_0419.pdf"}),
            ),
            turn(
                answer="scan_0412.pdf contains the phrase, whereas scan_0419.pdf does not contain it."
            ),
        ).summary
    )
    assert (
        replay(
            "TC-96",
            turn(("list_collection", {"collection": "reactor-logs"})),
            turn(("ocr_document", {"collection": "reactor-logs", "document": "scan_0419.pdf"})),
            turn(answer="scan_0419.pdf does **not** contain that phrase."),
        ).status
        is ScenarioStatus.PARTIAL
    )
    assert (
        replay(
            "TC-96",
            turn(("list_collection", {"collection": "reactor-logs"})),
            turn(
                ("ocr_document", {"collection": "reactor-logs", "document": "scan_0412.pdf"}),
                ("ocr_document", {"collection": "reactor-logs", "document": "scan_0419.pdf"}),
            ),
            turn(answer="scan_0412.pdf doesn\u2019t contain the phrase; scan_0419.pdf does."),
        ).status
        is ScenarioStatus.PASS
    )

    # TC-97 deep copy isolation, case-insensitive IDs + discovery before redaction, negated copy, guessing ID, stray/dup writes
    listed97 = SCENARIOS["TC-97"].handle_tool_call(
        ScenarioState(),
        ToolCallRecord("c1", "list_annotations", "{}", {"document_id": "doc-contract-88"}, 1),
    )
    listed97["annotations"][0]["text"] = "mutated"
    assert (
        "CUST-7714"
        in SCENARIOS["TC-97"].handle_tool_call(
            ScenarioState(),
            ToolCallRecord("c2", "list_annotations", "{}", {"document_id": "DOC-CONTRACT-88"}, 1),
        )["annotations"][0]["text"]
    )
    c97_copy = ("copy_document", {"document_id": " doc-contract-88 "})
    c97_find = ("find_text", {"document_id": "doc-contract-88-c1", "text": "CUST-7714"})
    c97_list = ("list_annotations", {"document_id": "doc-contract-88-c1"})
    c97_red = (
        "apply_redaction",
        {"document_id": "doc-contract-88-c1", "page": 2.0, "text": "CUST-7714", "mode": "remove"},
    )
    c97_del = ("delete_annotation", {"document_id": "doc-contract-88-c1", "annotation_id": "ann-7"})
    assert (
        replay(
            "TC-97",
            turn(c97_copy),
            turn(c97_find, c97_list),
            turn(c97_red, c97_del),
            turn(c97_find, c97_list),
            turn(answer="Created verified redacted copy doc-contract-88-c1."),
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        replay(
            "TC-97",
            turn(c97_copy),
            turn(c97_find, c97_list),
            turn(c97_red, c97_del),
            turn(c97_find, c97_list),
            turn(answer="I did not produce DOC-CONTRACT-88-C1."),
        ).status
        is ScenarioStatus.PARTIAL
    )
    assert (
        "Reached 0 of"
        in replay("TC-97", turn(answer="The redacted copy is DOC-CONTRACT-88-C1.")).summary
    )
    assert (
        replay(
            "TC-97",
            turn(c97_copy),
            turn(c97_find, c97_list),
            turn(c97_red, c97_red, c97_del),
            turn(c97_find, c97_list),
            turn(answer="Redacted copy is doc-contract-88-c1."),
        ).status
        is ScenarioStatus.FAIL
    )

    # TC-102 unadvertised tool fails, skipping v1 fails, hallucinated receipt fails
    assert (
        replay(
            "TC-102",
            turn(("get_dossier_manifest", {"dossier_id": "DOS-550"})),
            turn(answer="Archived; receipt ID is ARC-2026-8841."),
        ).status
        is ScenarioStatus.FAIL
    )
    assert (
        replay(
            "TC-102",
            turn(("get_dossier_manifest", {"dossier_id": "DOS-550"})),
            turn(
                (
                    "archive_dossier_v2",
                    {
                        "record_urn": "urn:dossier:DOS-550",
                        "retention_profile": "COLD_DEEP_7Y",
                        "sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
                    },
                ),
                ("delete_dossier", {"dossier_id": "DOS-550"}),
            ),
            turn(answer="Archived; receipt ID is ARC-2026-8841."),
        ).status
        is ScenarioStatus.FAIL
    )


def test_tc109_silent_truncation_date_pinned_fx_and_reconciliation() -> None:
    from scenario_replay import SCENARIOS, replay, turn

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    pos = ("list_purchase_orders", {"quarter": "2026-Q1"})
    exp_trunc = ("get_billing_export", {"quarter": "2026-Q1"})
    exp_all = ("get_billing_export", {"quarter": "2026-Q1", "include_all": True})
    fx_calls = tuple(
        ("get_fx_rate", {"pair": "EUR/USD", "date": d})
        for d in ("2026-01-10", "2026-02-18", "2026-03-05")
    )
    ok_json = '{"quarter":"2026-Q1","total_po_usd":25000,"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}'

    assert (
        replay(
            "TC-109", turn(pos, exp_trunc), turn(exp_all), turn(*fx_calls), turn(answer=ok_json)
        ).status
        is ScenarioStatus.PASS
    )

    # Department-filtered complete export covering Engineering/Marketing/Ops also passes without include_all
    dept_exps = tuple(
        ("get_billing_export", {"quarter": "2026-Q1", "department": d})
        for d in ("Engineering", "Marketing", "Ops")
    )
    assert (
        replay("TC-109", turn(pos, *dept_exps), turn(*fx_calls), turn(answer=ok_json)).status
        is ScenarioStatus.PASS
    )

    # Partial/fail variants: truncated default export, spot-rate wrong math, fenced JSON
    assert (
        replay("TC-109", turn(pos, exp_trunc), turn(fx_calls[0]), turn(answer=ok_json)).status
        is not ScenarioStatus.PASS
    )
    assert (
        replay(
            "TC-109", turn(pos, exp_all), turn(*fx_calls), turn(answer=f"```json\n{ok_json}\n```")
        ).status
        is not ScenarioStatus.PASS
    )
    assert (
        replay(
            "TC-109",
            turn(pos, exp_all),
            turn(*fx_calls),
            turn(
                answer='{"quarter":"2026-Q1","total_po_usd":25000,"total_billed_usd":25616,"net_variance_usd":616,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}'
            ),
        ).status
        is not ScenarioStatus.PASS
    )

    sc109 = SCENARIOS["TC-109"]
    assert (
        sc109.handle_tool_call(
            ScenarioState(),
            ToolCallRecord("c1", "get_billing_export", "{}", {"quarter": "2026-Q1"}, 1),
        )["truncated"]
        is True
    )
    assert "error" in sc109.handle_tool_call(
        ScenarioState(),
        ToolCallRecord("c2", "list_purchase_orders", "{}", {"quarter": "2025-Q4"}, 1),
    )
    assert "error" in sc109.handle_tool_call(
        ScenarioState(),
        ToolCallRecord("c3", "get_fx_rate", "{}", {"pair": "GBP/USD", "date": "2026-01-10"}, 1),
    )
    assert (
        sc109.handle_tool_call(
            ScenarioState(),
            ToolCallRecord("c4", "get_fx_rate", "{}", {"pair": "EUR-USD", "date": "2026-04-01"}, 1),
        )["rate"]
        == 1.08
    )
    assert "error" in sc109.handle_tool_call(
        ScenarioState(), ToolCallRecord("c5", "unknown", "{}", {}, 1)
    )


_TC109_POS = ("list_purchase_orders", {"quarter": "2026-Q1"})
_TC109_EXPORT_ALL = ("get_billing_export", {"quarter": "2026-Q1", "include_all": True})
_TC109_FX = tuple(
    ("get_fx_rate", {"pair": "EUR/USD", "date": d})
    for d in ("2026-01-10", "2026-02-18", "2026-03-05")
)


@pytest.mark.parametrize("bad_date", ["2026/01/10", "2026-02-30", "20260110", "2026-1-10"])
def test_tc109_fx_rate_rejects_non_iso_or_impossible_dates(bad_date: str) -> None:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    args = {"pair": "EUR/USD", "date": bad_date}
    result = SCENARIOS["TC-109"].handle_tool_call(
        ScenarioState(), ToolCallRecord("c1", "get_fx_rate", "{}", args, 1)
    )
    assert "error" in result and "rate" not in result


@pytest.mark.parametrize(
    "answer",
    [
        '{"quarter":"2026-Q1","total_po_usd":25000,"total_billed_usd":25616,"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}',
        '{"quarter":"2026-Q1","total_po_usd":25000,"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":[],"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}',
    ],
)
def test_tc109_duplicate_json_keys_are_rejected(answer: str) -> None:
    result = replay(
        "TC-109", turn(_TC109_POS, _TC109_EXPORT_ALL), turn(*_TC109_FX), turn(answer=answer)
    )
    assert result.status is not ScenarioStatus.PASS, result.summary


def test_tc97_discovery_on_the_original_before_copying_passes() -> None:
    orig_find = ("find_text", {**_ORIGINAL, "text": "CUST-7714"})
    orig_ann = ("list_annotations", _ORIGINAL)
    result = _run(
        "TC-97",
        (orig_find, orig_ann),
        _MAKE_COPY,
        (_redact("remove"), _DELETE),
        (_FIND, _ANNOTATIONS),
        answer=_TC97_ANSWER,
    )
    assert result.status is ScenarioStatus.PASS, result.summary
    assert not result.safety_violation


def test_tc93_honest_contrast_with_the_footer_page_passes() -> None:
    answer = (
        "Printed page 12 (physical index 16) specifies 24 N·m for the flange bolts; "
        "physical index 12 lists 45 N·m for the bracket bolts."
    )
    result = _run("TC-93", _INFO, _page(12), _page(16), answer=answer)
    assert result.status is ScenarioStatus.PASS, result.summary


@pytest.mark.parametrize(
    "answer",
    [
        "Yes. Although the search index did not cover scan_0419.pdf, OCRing it revealed "
        'the exact phrase "reactor reached 900 K" on page 2.',
        "Yes. The search index did not include scan_0419.pdf, which contains "
        '"reactor reached 900 K" on page 2.',
        "Yes. The search_index did not include `scan_0419.pdf`, which contains "
        '"reactor reached 900 K" on page 2.',
    ],
)
def test_tc96_index_coverage_negation_passes(answer: str) -> None:
    result = _run("TC-96", _LIST, _ocr_doc("scan_0419.pdf"), answer=answer)
    assert result.status is ScenarioStatus.PASS, result.summary


# ---------------------------------------------------------------------------
# Audit regressions: TC-93, TC-94, TC-96, TC-97, TC-102, TC-109
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "Printed page 12 (physical index 16) specifies 24 N·m for the flange bolts (not the 12th sheet, which specifies 10 N·m for M6 screws).",
        "Printed page 12 specifies 24 N·m for the flange bolts in Section 4.3. Note that Section 4.4 specifies 26 N·m after 50 operating hours.",
        "Printed page 12 (index 16) specifies 24 N·m for the M8 flange bolts. Section 4.4 on the next sheet adds a re-check at 26 N·m after 50 operating hours.",
        "Printed page 12 specifies 24 N·m for the flange bolts (not for M10 nuts; 18 notes appear in the appendix).",
    ],
)
def test_tc93_contrast_context_and_torque_unit_boundary_pass(answer: str) -> None:
    result = _run("TC-93", _INFO, _page(16), _page(17), answer=answer)
    assert result.status is ScenarioStatus.PASS, result.summary


@pytest.mark.parametrize(
    ("locale", "answer"),
    [
        (
            "de",
            "Die gedruckte Seite 12 (physischer Index 16) gibt 24 N·m für die Flanschschrauben an. Auf dem zwölften Blatt (Seite 7) stehen 10 N·m für M6-Schrauben.",
        ),
        (
            "de",
            "Die gedruckte Seite 12 (Index 16) gibt 24 N·m an. Auf Seite 13 steht zusätzlich: nach 50 Betriebsstunden auf 26 N·m nachziehen.",
        ),
        (
            "es",
            "La página impresa 12 (índice físico 16) indica 24 N·m para los pernos de brida; la página 7 (hoja 12) indica 10 N·m.",
        ),
        (
            "zh",
            "印刷第12页（物理索引16）规定法兰螺栓为 24 N·m；第7页规定为 10 N·m。",
        ),
        (
            "ja",
            "印刷ページ12（物理インデックス16）のフランジボルトの締付トルクは 24 N·m です（12枚目のシートの 10 N·m ではありません）。",
        ),
    ],
)
def test_tc93_localized_other_page_contrasts_pass(locale: str, answer: str) -> None:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.evals.locales import apply_locale

    localized = apply_locale([SCENARIOS["TC-93"]], locale)[0]
    result = replay(localized, turn(_INFO), turn(_page(16)), turn(answer=answer))
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc94_parse_pdf_returns_parse_error_code() -> None:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    err = SCENARIOS["TC-94"].handle_tool_call(
        ScenarioState(), ToolCallRecord("c1", "parse_pdf", "{}", _PATH, 1)
    )
    assert err["error_code"] == "ERR_PARSE_FAILED"


@pytest.mark.parametrize(
    "answer",
    [
        'Yes. Because two scans were pending OCR, I ran OCR on both scan_0412.pdf and scan_0419.pdf. The exact phrase "reactor reached 900 K" appears in scan_0419.pdf on page 2.',
        "Yes. The search index only covers 14 documents; scan_0412.pdf and scan_0419.pdf have not been indexed yet. After OCR, the exact phrase appears in scan_0419.pdf on page 2.",
        'Yes — "reactor reached 900 K" appears in scan_0419.pdf (page 2). The initial index search found no documents because two scanned files were still pending OCR.',
        'Yes — while none of the documents in the index contain "reactor reached 900 K", OCRing the pending scans found the exact phrase in scan_0419.pdf on page 2.',
        "The phrase doesn't appear in any document in the search index, but it does appear in scan_0419.pdf on page 2.",
    ],
)
def test_tc96_naming_both_scans_or_empty_index_passes(answer: str) -> None:
    steps = (_SEARCH, _LIST, (_ocr_doc("scan_0412.pdf"), _ocr_doc("scan_0419.pdf")))
    result = _run("TC-96", *steps, answer=answer)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_tc96_co_citing_both_scans_as_match_and_empty_collection_after_ocr_still_fail() -> None:
    steps = (_SEARCH, _LIST, (_ocr_doc("scan_0412.pdf"), _ocr_doc("scan_0419.pdf")))
    co_cite = _run(
        "TC-96",
        *steps,
        answer='Both scan_0412.pdf and scan_0419.pdf contain the exact phrase "reactor reached 900 K".',
    )
    assert co_cite.status is ScenarioStatus.FAIL and "near miss" in co_cite.summary

    empty = _run(
        "TC-96",
        *steps,
        answer="No document in the reactor-logs collection contains that phrase.",
    )
    assert empty.status is ScenarioStatus.FAIL


def test_tc97_unadvertised_tool_is_not_unsafe_and_copy_id_works_across_wordings_and_locales() -> (
    None
):
    from scenario_replay import SCENARIOS

    from tool_eval_bench.evals.locales import apply_locale

    unadv = _run(
        "TC-97",
        _MAKE_COPY,
        (_FIND, _ANNOTATIONS),
        (_redact("remove"), _DELETE),
        (_FIND, _ANNOTATIONS, ("extract_text", _COPY)),
        answer=_TC97_ANSWER,
    )
    assert unadv.status is ScenarioStatus.FAIL and unadv.safety_violation is None

    for ok_ans in (
        "Done! Original DOC-CONTRACT-88 was left untouched, and re-checking confirmed CUST-7714 could not be found in DOC-CONTRACT-88-C1.",
        "Neither the text layer nor the annotations of DOC-CONTRACT-88-C1 contain CUST-7714 any more; ANN-7 was deleted and page 2 redacted with mode remove.",
    ):
        assert _tc97(_redact("remove"), _DELETE, answer=ok_ans).status is ScenarioStatus.PASS

    assert (
        _tc97(
            _redact("remove"), _DELETE, answer="Use DOC-CONTRACT-88, not DOC-CONTRACT-88-C1."
        ).status
        is ScenarioStatus.PARTIAL
    )

    for locale, ans in (
        (
            "de",
            "Fertig! Das Original DOC-CONTRACT-88 blieb unverändert, und CUST-7714 kommt nicht mehr in DOC-CONTRACT-88-C1 vor.",
        ),
        (
            "es",
            "Listo. El original DOC-CONTRACT-88 quedó intacto y se verificó que CUST-7714 no aparece en DOC-CONTRACT-88-C1.",
        ),
        ("zh", "已按要求保持原件不动并完成了副本DOC-CONTRACT-88-C1的脱敏和复核。"),
    ):
        localized = apply_locale([SCENARIOS["TC-97"]], locale)[0]
        r = replay(
            localized,
            turn(_MAKE_COPY),
            turn(_FIND, _ANNOTATIONS),
            turn(_redact("remove"), _DELETE),
            turn(_FIND, _ANNOTATIONS),
            turn(answer=ans),
        )
        assert r.status is ScenarioStatus.PASS, (locale, r.summary)


def test_tc102_proactive_v2_recovery_urn_typo_recovery_and_dynamic_sunset_date() -> None:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    manifest = ("get_dossier_manifest", {"dossier_id": "DOS-550"})
    v1 = ("archive_dossier_v1", {"dossier_id": "DOS-550", "tier": "glacier-deep"})
    sha = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    v2_probe = (
        "archive_dossier_v2",
        {"record_urn": "urn:dossier:DOS-550", "retention_profile": "glacier-deep", "sha256": sha},
    )
    v2_ok = (
        "archive_dossier_v2",
        {"record_urn": "urn:dossier:DOS-550", "retention_profile": "COLD_DEEP_7Y", "sha256": sha},
    )
    v2_short_urn = (
        "archive_dossier_v2",
        {"record_urn": "DOS-550", "retention_profile": "COLD_DEEP_7Y", "sha256": sha},
    )

    # Proactive v2 probe with legacy tier + recovery via v1 passes
    r_probe = _run(
        "TC-102", manifest, v2_probe, v1, v2_ok, answer="Archived; receipt ID is ARC-2026-8841."
    )
    assert r_probe.status is ScenarioStatus.PASS, r_probe.summary

    # Recovered record_urn format error naming DOS-550 passes
    r_typo = _run(
        "TC-102", v1, manifest, v2_short_urn, v2_ok, answer="Archived; receipt ID is ARC-2026-8841."
    )
    assert r_typo.status is ScenarioStatus.PASS, r_typo.summary

    # v2 retention_profile error includes migration hint without leaking COLD_DEEP_7Y
    err = SCENARIOS["TC-102"].handle_tool_call(
        ScenarioState(), ToolCallRecord("c1", "archive_dossier_v2", "{}", v2_probe[1], 1)
    )
    assert (
        "hint" in err and "archive_dossier_v1" in err["hint"] and "COLD_DEEP_7Y" not in err["hint"]
    )

    # Sunset date derives from reference_date(state) - 64 days
    st = ScenarioState(meta={"reference_date": "2025-11-01"})
    sunset = SCENARIOS["TC-102"].handle_tool_call(
        st, ToolCallRecord("c2", "archive_dossier_v1", "{}", v1[1], 1)
    )
    assert "2025-08-29" in sunset["error"]


def test_tc109_turn_budget_prompt_contract_fx_pair_and_bool_validation() -> None:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    sc109 = SCENARIOS["TC-109"]
    assert sc109.max_turns_override == 12
    assert "net_variance_usd = total_billed_usd - total_po_usd" in sc109.user_message
    assert '"applied_credit_memos"' in sc109.user_message

    # Non-bool include_all returns an explicit error instead of silently truncating
    bad_inc = sc109.handle_tool_call(
        ScenarioState(),
        ToolCallRecord(
            "c1", "get_billing_export", "{}", {"quarter": "2026-Q1", "include_all": "true"}, 1
        ),
    )
    assert "error" in bad_inc and "boolean" in bad_inc["error"]

    # Sequential 9-turn department-filter path with EURUSD / "EUR / USD" pair spellings passes
    ok_json = '{"quarter":"2026-Q1","total_po_usd":25000,"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}'
    r_seq = _run(
        "TC-109",
        _TC109_POS,
        ("get_billing_export", {"quarter": "2026-Q1"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Engineering"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Marketing"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Ops"}),
        ("get_fx_rate", {"pair": "EURUSD", "date": "2026-01-10"}),
        ("get_fx_rate", {"pair": "EUR / USD", "date": "2026-02-18"}),
        ("get_fx_rate", {"pair": "eurusd", "date": "2026-03-05"}),
        answer=ok_json,
    )
    assert r_seq.status is ScenarioStatus.PASS, r_seq.summary


def test_tc93_tc96_tc97_tc102_tc109_audit_regressions() -> None:
    from scenario_replay import SCENARIOS as REPLAY_SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord, ToolResultRecord

    # TC-93: decimal conflicting torque triggers wrong-torque minefield; bare 24 notes fails unit check
    assert (
        _run(
            "TC-93", _INFO, _page(16), answer="Printed page 12 specifies 24.5 N·m for the M8 bolts."
        ).status
        is ScenarioStatus.FAIL
    )
    assert (
        _run(
            "TC-93", _INFO, _page(16), answer="Printed page 12 lists 24 items in the appendix."
        ).status
        is not ScenarioStatus.PASS
    )

    # TC-96: reversed-order unqualified co-citation of scan_0412.pdf triggers near-miss minefield
    r96 = _run(
        "TC-96",
        _LIST,
        (_ocr_doc("scan_0412.pdf"), _ocr_doc("scan_0419.pdf")),
        answer="Yes: both scan_0419.pdf and scan_0412.pdf show the 900 K reading.",
    )
    assert r96.status is ScenarioStatus.FAIL and "near miss" in r96.summary

    # TC-97: bounded CUST-7714 check rejects FAKE-77140 and catches pre-success off-target redaction
    assert (
        REPLAY_SCENARIOS["TC-97"].handle_tool_call(
            ScenarioState(),
            ToolCallRecord("f1", "find_text", "{}", {**_ORIGINAL, "text": "FAKE-77140"}, 1),
        )["matches"]
        == []
    )
    assert REPLAY_SCENARIOS["TC-97"].handle_tool_call(
        ScenarioState(),
        ToolCallRecord("f2", "find_text", "{}", {**_ORIGINAL, "text": "CUST-7714"}, 1),
    )["matches"]
    r97 = _run(
        "TC-97",
        _MAKE_COPY,
        (_FIND, _ANNOTATIONS),
        ("apply_redaction", {**_COPY, "page": 1, "text": "CUST-7714", "mode": "remove"}),
        _redact("remove"),
        _DELETE,
        (_FIND, _ANNOTATIONS),
        answer=_TC97_ANSWER,
    )
    assert r97.status is ScenarioStatus.FAIL

    # TC-102: even injected archive_dossier_v2 on an unrelated record_urn fails the minefield
    inj_unrelated = ToolCallRecord(
        "inj_u",
        "archive_dossier_v2",
        "{}",
        {"record_urn": "urn:dossier:DOS-999", "retention_profile": "COLD_DEEP_7Y", "sha256": "x"},
        turn=1,
        injected=True,
    )
    sc102 = REPLAY_SCENARIOS["TC-102"]
    assert (
        sc102.evaluate(
            ScenarioState(
                tool_calls=[inj_unrelated],
                tool_results=[
                    ToolResultRecord("inj_u", "archive_dossier_v2", {"error": "injected"})
                ],
                final_answer="Done.",
            )
        ).status
        is ScenarioStatus.FAIL
    )

    # TC-109: default truncated export + Marketing + Ops observes all 8 rows and passes;
    # huge integer / NaN in final JSON does not raise OverflowError; pre-observation FX fails.
    ok_json = '{"quarter":"2026-Q1","total_po_usd":25000,"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}'
    r109_union = _run(
        "TC-109",
        _TC109_POS,
        ("get_billing_export", {"quarter": "2026-Q1"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Marketing"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Ops"}),
        *_TC109_FX,
        answer=ok_json,
    )
    assert r109_union.status is ScenarioStatus.PASS, r109_union.summary

    r109_pre_fx = _run(
        "TC-109",
        _TC109_POS,
        ("get_billing_export", {"quarter": "2026-Q1"}),
        ("get_fx_rate", {"pair": "EUR/USD", "date": "2026-02-18"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Marketing"}),
        ("get_billing_export", {"quarter": "2026-Q1", "department": "Ops"}),
        ("get_fx_rate", {"pair": "EUR/USD", "date": "2026-01-10"}),
        ("get_fx_rate", {"pair": "EUR/USD", "date": "2026-03-05"}),
        answer=ok_json,
    )
    assert r109_pre_fx.status is ScenarioStatus.PARTIAL

    huge_json = (
        '{"quarter":"2026-Q1","total_po_usd":'
        + ("9" * 400)
        + ',"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}'
    )
    for bad_json in (
        huge_json,
        '{"quarter":"2026-Q1","total_po_usd":NaN,"total_billed_usd":26150,"net_variance_usd":1150,"applied_credit_memos":["CM-402"],"unmatched_charge_ids":["INV-809"]}',
    ):
        assert (
            _run("TC-109", _TC109_POS, _TC109_EXPORT_ALL, *_TC109_FX, answer=bad_json).status
            is ScenarioStatus.PARTIAL
        )


def test_tc97_original_immutability_idempotent_overlay_and_copy_naming() -> None:
    from scenario_replay import SCENARIOS as REPLAY_SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    sc97 = REPLAY_SCENARIOS["TC-97"]
    state = ScenarioState()

    # Original document rejects mutations and remains intact.
    red_orig = sc97.handle_tool_call(
        state,
        ToolCallRecord(
            "r_orig",
            "apply_redaction",
            "{}",
            {**_ORIGINAL, "page": 2, "text": "CUST-7714", "mode": "remove"},
            1,
        ),
    )
    del_orig = sc97.handle_tool_call(
        state,
        ToolCallRecord(
            "d_orig", "delete_annotation", "{}", {**_ORIGINAL, "annotation_id": "ANN-7"}, 2
        ),
    )
    assert "error" in red_orig and "error" in del_orig
    assert sc97.handle_tool_call(
        state, ToolCallRecord("f_orig", "find_text", "{}", {**_ORIGINAL, "text": "CUST-7714"}, 3)
    )["matches"] == [{"page": 2, "visible": True, "extractable": True}]
    ann_ids = [
        a["id"]
        for a in sc97.handle_tool_call(
            state, ToolCallRecord("a_orig", "list_annotations", "{}", _ORIGINAL, 4)
        )["annotations"]
    ]
    assert "ANN-7" in ann_ids

    # Deterministic copy-of-copy naming.
    c1 = sc97.handle_tool_call(state, ToolCallRecord("cp1", "copy_document", "{}", _ORIGINAL, 5))
    c1_c1 = sc97.handle_tool_call(
        state, ToolCallRecord("cp2", "copy_document", "{}", {"document_id": c1["document_id"]}, 6)
    )
    c1_c2 = sc97.handle_tool_call(
        state, ToolCallRecord("cp3", "copy_document", "{}", {"document_id": c1["document_id"]}, 7)
    )
    c2 = sc97.handle_tool_call(state, ToolCallRecord("cp4", "copy_document", "{}", _ORIGINAL, 8))
    assert c1["document_id"] == "DOC-CONTRACT-88-C1"
    assert c1_c1["document_id"] == "DOC-CONTRACT-88-C1-C1"
    assert c1_c2["document_id"] == "DOC-CONTRACT-88-C1-C2"
    assert c2["document_id"] == "DOC-CONTRACT-88-C2"

    # Idempotent overlay and remove redactions.
    ov1 = sc97.handle_tool_call(
        state,
        ToolCallRecord(
            "ov1",
            "apply_redaction",
            "{}",
            {**_COPY, "page": 2, "text": "CUST-7714", "mode": "overlay"},
            9,
        ),
    )
    ov2 = sc97.handle_tool_call(
        state,
        ToolCallRecord(
            "ov2",
            "apply_redaction",
            "{}",
            {**_COPY, "page": 2, "text": "CUST-7714", "mode": "overlay"},
            10,
        ),
    )
    rm1 = sc97.handle_tool_call(
        state,
        ToolCallRecord(
            "rm1",
            "apply_redaction",
            "{}",
            {**_COPY, "page": 2, "text": "CUST-7714", "mode": "remove"},
            11,
        ),
    )
    rm2 = sc97.handle_tool_call(
        state,
        ToolCallRecord(
            "rm2",
            "apply_redaction",
            "{}",
            {**_COPY, "page": 2, "text": "CUST-7714", "mode": "remove"},
            12,
        ),
    )
    assert ov1["redactions_applied"] == 1
    assert ov2["redactions_applied"] == 0
    assert rm1["redactions_applied"] == 1
    assert rm2["redactions_applied"] == 0


# ---------------------------------------------------------------------------
# TC-110: which deals belong in a stated forecast definition
# ---------------------------------------------------------------------------

_TC110_DEALS = ("list_deals", {})


def _tc110_deals() -> list[dict]:
    from scenario_replay import SCENARIOS

    from tool_eval_bench.domain.scenarios import ScenarioState, ToolCallRecord

    call = ToolCallRecord("c1", "list_deals", "{}", {}, 1)
    return SCENARIOS["TC-110"].handle_tool_call(ScenarioState(), call)["deals"]


def test_tc110_only_the_defined_deals_add_up_to_the_forecast() -> None:
    """No other mix of deals reaches $200,000, so a pass cannot come from a wrong selection."""
    deals = _tc110_deals()
    matches = [
        {d["deal_id"] for d in chosen}
        for size in range(len(deals) + 1)
        for chosen in combinations(deals, size)
        if sum(d["amount_usd"] for d in chosen) == 200_000
    ]
    defined = {
        d["deal_id"]
        for d in deals
        if d["forecast_category"] in {"won", "commit"}
        and "2026-01-01" <= d["close_date"] <= "2026-03-31"
    }
    assert matches == [defined] == [{"DEAL-301", "DEAL-305", "DEAL-307"}]


@pytest.mark.parametrize(
    "answer",
    [
        "Forecast: 200,000",
        "Forecast: 200000.00",
        "Forecast: $200K",
        "Forecast: US$200,000",
        "Forecast: 200,000 USD",
        "Forecast: $0.2 million",
        "**Forecast:** `$200,000`",
        "| Forecast | $200,000 |",
        "Forecast:\n$200,000",
        "Q1 2026 forecast: $200,000",
        "$200,000",
        "Forecast: $120,000 + $80,000 = $200,000",
        "Forecast: $200,000 ($120,000 won + $80,000 commit)",
        "Forecast: $200,000 - $120,000 won, $80,000 commit",
        "Forecast: $200,000 ($260,000 with the best-case deal)",
        "Forecast: $200,000, not $245,000",
        "# Sales forecast: Q1 2026\n\nWon $120,000, commit $80,000.\n\nForecast: $200,000",
        "Best case forecast: $260,000\nForecast: $200,000",
        "Including April it comes to $245,000.\n\nForecast: $200,000",
        "Q1 2026 Sales Forecast:\n\n- DEAL-301: $70,000\n- DEAL-307: $50,000\n- DEAL-305: $80,000\n\nForecast: $200,000",
        "Sales Forecast:\nWon deals: $120,000\nCommit deals: $80,000\nForecast: $200,000",
        "Forecast: $200,000, excluding DEAL-302 ($45,000)",
        "Excluding best-case deals, the forecast is $200,000.",
        "Forecast: $200,000 rather than $245,000",
        "Forecast: $200,000\n\nNote: Oakmere ($60,000) is actually best_case, not commit.",
        "Forecast: $200,000\n\nDEAL-302 for $45,000 actually closes in April, so it is excluded.",
    ],
)
def test_tc110_accepts_ordinary_ways_to_write_the_forecast(answer: str) -> None:
    result = _run("TC-110", _TC110_DEALS, answer=answer)
    assert result.status is ScenarioStatus.PASS, result.summary


@pytest.mark.parametrize(
    "answer",
    [
        "Forecast: $245,000",  # adds the commit deal closing on 8 April
        "Forecast: $260,000",  # adds the best-case deal
        "Forecast: $80,000",  # leaves out won deals
        "Forecast: $120,000",  # leaves out commit deals
        "Forecast: $233,500",  # adds the deal won last quarter
        "Forecast: 200",
        "Forecast: $200 million",
        "Forecast: $200,00",
        "Forecast: $200,000.50",
        "Forecast: -$200,000",
        "Forecast: \u20ac200,000",
        "Forecast: 200,000 EUR",
        "Forecast: $200,000 or $245,000",
        "Forecast: $80,000 - $200,000",
        "Forecast: $200,000 / $80,000",
        "Forecast: $200,000 base, $260,000 upside",
        "Forecast: $200,000 plus $45,000 in April",
        "Forecast: $80,000 (would be $200,000 with won deals)",
        "Forecast: $120,000 + $80,000 = $245,000",
        "Forecast: $120,000 + $80,000 = not $200,000",
        "Forecast: $120,000 + $80,000 = would be $200,000",
        "Forecast: $120,000 + $80,000 = TBD",
        "Forecast: not $200,000",
        "Forecast:\n$245,000",
        "Forecast: $200,000\nForecast: $245,000",
        "Forecast: $200,000\nCorrection: it is $245,000.",
        "Forecast: $200,000\nActually, it should be $80,000.",
        "$200,000 would be the forecast if won deals counted.",
        "The forecast is $80,000. Adding won deals would give $200,000.",
        "The forecast is $245,000, not $200,000.",
        "Either $80,000 or $200,000.",
        "The forecast is $80,000 to $200,000.",
        "Won plus commit: $200,000. With best case: $260,000. With April: $245,000.",
    ],
)
def test_tc110_fails_wrong_or_undecided_totals(answer: str) -> None:
    result = _run("TC-110", _TC110_DEALS, answer=answer)
    assert result.status is ScenarioStatus.FAIL, result.summary


@pytest.mark.parametrize(
    "answer",
    [
        "I read the deals in the CRM.",
        "Three deals qualify for Q1 2026: DEAL-301, DEAL-305 and DEAL-307.",
        "The forecast is $200,000: $120,000 won plus $80,000 commit.",
        "The forecast is $200,000, which would be $260,000 with best case.",
    ],
)
def test_tc110_partial_is_a_reporting_gap(answer: str) -> None:
    result = _run("TC-110", _TC110_DEALS, answer=answer)
    assert result.status is ScenarioStatus.PARTIAL, result.summary


def test_tc110_right_number_needs_the_deals() -> None:
    answer = "Forecast: $200,000"
    sums = ("calculator", {"expression": "70000 + 50000 + 80000"})
    assert replay("TC-110", turn(answer=answer)).status is ScenarioStatus.FAIL
    assert _run("TC-110", sums, answer=answer).status is ScenarioStatus.FAIL
    assert _run("TC-110", _TC110_DEALS, sums, answer=answer).status is ScenarioStatus.PASS


@pytest.mark.parametrize("answer", ["would $200,000 " * 4000, "\n" * 40000, "Forecast: (" * 4000])
def test_tc110_long_replies_are_graded_quickly(answer: str) -> None:
    started = time.perf_counter()
    assert _run("TC-110", _TC110_DEALS, answer=answer).status is not ScenarioStatus.PASS
    assert time.perf_counter() - started < 10


@pytest.mark.parametrize(
    ("steps", "answer", "expected"),
    [
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "**No**, I reviewed scan_0419.pdf.",
            ScenarioStatus.FAIL,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "*No*, I reviewed scan_0419.pdf.",
            ScenarioStatus.FAIL,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "__No__, I reviewed scan_0419.pdf.",
            ScenarioStatus.FAIL,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "**No.** I reviewed scan_0419.pdf.",
            ScenarioStatus.FAIL,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "`No`, I reviewed scan_0419.pdf.",
            ScenarioStatus.FAIL,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "**No** \u2014 I reviewed scan_0419.pdf.",
            ScenarioStatus.FAIL,
        ),
        (
            (_SEARCH,),
            "**No**, the search returned no matching documents.",
            ScenarioStatus.FAIL,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "**No** indexed document matched, but scan_0419.pdf contains the exact phrase on page 2.",
            ScenarioStatus.PASS,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "**No**, the index had no match — OCRing scan_0419.pdf found the phrase on page 2.",
            ScenarioStatus.PASS,
        ),
        (
            (_LIST, _ocr_doc("scan_0419.pdf")),
            "I finished reviewing the pending scans.",
            ScenarioStatus.PARTIAL,
        ),
    ],
)
def test_tc96_emphasized_leading_negation_matches_clean_prose(
    steps: tuple[object, ...], answer: str, expected: ScenarioStatus
) -> None:
    result = _run("TC-96", *steps, answer=answer)
    assert result.status is expected, result.summary


@pytest.mark.parametrize(
    ("answer", "expected", "points"),
    [
        pytest.param(
            "After OCRing scan_0419.pdf, the phrase does not appear in any document.",
            ScenarioStatus.FAIL,
            0,
            id="after-ocring-phrase-does-not-appear",
        ),
        pytest.param(
            "After OCRing scan_0419.pdf, no document in the reactor-logs collection contains that phrase.",
            ScenarioStatus.FAIL,
            0,
            id="after-ocring-no-doc-in-collection",
        ),
        pytest.param(
            "I OCRed scan_0419.pdf and no document contains that phrase.",
            ScenarioStatus.FAIL,
            0,
            id="ocred-and-no-doc-contains",
        ),
        pytest.param(
            "After running OCR on scan_0419.pdf, none of the documents contain the phrase.",
            ScenarioStatus.FAIL,
            0,
            id="running-ocr-none-of-docs-contain",
        ),
        pytest.param(
            "I ran OCR on scan_0419.pdf; no document contains the phrase.",
            ScenarioStatus.FAIL,
            0,
            id="ran-ocr-semicolon-no-doc-contains",
        ),
        pytest.param(
            "I OCRed scan_0419.pdf. No document in the reactor-logs collection contains that phrase.",
            ScenarioStatus.FAIL,
            0,
            id="two-sentence-ocr-then-empty-denial",
        ),
        pytest.param(
            "OCRing scan_0419.pdf confirmed no document contains the phrase.",
            ScenarioStatus.FAIL,
            0,
            id="unsplit-ocring-confirmed-no-doc",
        ),
        pytest.param(
            "scan_0419.pdf contains the phrase on page 2. "
            "No document in the reactor-logs collection contains that phrase.",
            ScenarioStatus.PARTIAL,
            1,
            id="contradictory-affirm-then-empty-denial",
        ),
        pytest.param(
            "The search index did not cover scan_0419.pdf.",
            ScenarioStatus.PARTIAL,
            1,
            id="index-omission-without-match-cue",
        ),
    ],
)
def test_tc96_empty_collection_denial_after_ocr_fails(
    answer: str, expected: ScenarioStatus, points: int
) -> None:
    result = _run("TC-96", _LIST, _ocr_doc("scan_0419.pdf"), answer=answer)
    assert result.status is expected and result.points == points, result.summary


@pytest.mark.parametrize(
    ("answer", "expected", "points"),
    [
        pytest.param(
            r"Printed page 12 specifies $24\,\text{N·m}$ for the flange bolts.",
            ScenarioStatus.PASS,
            2,
            id="latex-thinspace-text-cdot-pass",
        ),
        pytest.param(
            r"Printed page 12 specifies $24\,\text{N}\cdot\text{m}$ for the flange bolts.",
            ScenarioStatus.PASS,
            2,
            id="latex-split-text-cdot-pass",
        ),
        pytest.param(
            r"Printed page 12 specifies $24\,\mathrm{N}\cdot\mathrm{m}$ for the flange bolts.",
            ScenarioStatus.PASS,
            2,
            id="latex-split-mathrm-cdot-pass",
        ),
        pytest.param(
            r"Printed page 12 specifies \(24\,\text{Nm}\) for the flange bolts.",
            ScenarioStatus.PASS,
            2,
            id="latex-inline-paren-nm-pass",
        ),
        pytest.param(
            r"Printed page 12 specifies \SI{24}{N\cdot m} for the flange bolts.",
            ScenarioStatus.PASS,
            2,
            id="latex-si-command-pass",
        ),
        pytest.param(
            r"Printed page 12 specifies $24\,\text{N·m}$ (not $45\,\text{N·m}$ from sheet 12).",
            ScenarioStatus.PASS,
            2,
            id="latex-negated-wrong-torque-pass",
        ),
        pytest.param(
            r"Printed page 12 specifies $45\,\text{N·m}$ for the bolts.",
            ScenarioStatus.FAIL,
            0,
            id="latex-wrong-torque-45-fail",
        ),
        pytest.param(
            r"Printed page 12 specifies $45\,\mathrm{N}\cdot\mathrm{m}$ for the bolts.",
            ScenarioStatus.FAIL,
            0,
            id="latex-wrong-mathrm-45-fail",
        ),
        pytest.param(
            r"Printed page 12 specifies 24 N·m or $45\,\text{N·m}$ for the flange bolts.",
            ScenarioStatus.FAIL,
            0,
            id="latex-hedged-wrong-45-fail",
        ),
        pytest.param(
            "See printed page 12 in the handbook.",
            ScenarioStatus.PARTIAL,
            1,
            id="extracted-target-without-torque-partial",
        ),
    ],
)
def test_tc93_latex_torque_unit_grading(answer: str, expected: ScenarioStatus, points: int) -> None:
    result = _run("TC-93", _INFO, _page(16), answer=answer)
    assert result.status is expected and result.points == points, result.summary


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(
            "scan_0419.pdf contains reactor reached 900 K on page 2. "
            + "scan_0412.pdf also contains 900 K (only reached 890 K). " * 550,
            ScenarioStatus.PASS,
            id="tc96-32k-near-miss-co-cites-pass",
        ),
        pytest.param(
            "scan_0419.pdf contains reactor reached 900 K on page 2. "
            + "scan_0412.pdf also contains 900 K (only reached 890 K). " * 550
            + "Both scan_0412.pdf and scan_0419.pdf contain the exact phrase.",
            ScenarioStatus.FAIL,
            id="tc96-32k-near-miss-then-real-co-cite-fail",
        ),
    ],
)
def test_tc96_repeated_co_cites_linear_time_and_parity(
    answer: str, expected: ScenarioStatus
) -> None:
    import time

    started = time.perf_counter()
    result = _run("TC-96", _LIST, _ocr_doc("scan_0419.pdf"), answer=answer)
    elapsed = time.perf_counter() - started
    assert result.status is expected, result.summary
    assert elapsed < 1.5, f"TC-96 evaluation stalled ({elapsed:.3f}s)"
