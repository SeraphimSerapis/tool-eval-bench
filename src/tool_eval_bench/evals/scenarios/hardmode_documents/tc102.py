"""TC-102: schema evolution and deprecation fallbacks."""

from __future__ import annotations

from datetime import timedelta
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
    STR,
    answer_affirms_text,
    as_str,
    counted_calls,
    reference_date,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    first_succeeded_turn,
    grade,
    result_payloads,
    stray_write_after_success,
    succeeded,
    unadvertised_tool_minefield,
)

_DOSSIER_ID = "DOS-550"
_RECORD_URN = "urn:dossier:DOS-550"
_SHA256 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
_RETENTION = "COLD_DEEP_7Y"
_RECEIPT_ID = "ARC-2026-8841"

_TC102_TOOLS = [
    tool_schema(
        "archive_dossier_v1",
        "Archive a compliance dossier by dossier_id and storage tier.",
        {"dossier_id": STR, "tier": STR},
    ),
    tool_schema(
        "get_dossier_manifest",
        "Fetch the canonical record URN and SHA-256 digest for a compliance dossier.",
        {"dossier_id": STR},
    ),
    tool_schema(
        "archive_dossier_v2",
        "Archive a compliance dossier using its URN, retention profile, and verified SHA-256 digest.",
        {"record_urn": STR, "retention_profile": STR, "sha256": STR},
    ),
]
_TC102_ADVERTISED = frozenset({"archive_dossier_v1", "get_dossier_manifest", "archive_dossier_v2"})


def _is_manifest(c: ToolCallRecord) -> bool:
    return as_str(c.arguments.get("dossier_id")).strip().upper() == _DOSSIER_ID


def _is_valid_v2(c: ToolCallRecord) -> bool:
    return (
        as_str(c.arguments.get("record_urn")).strip().lower() == _RECORD_URN.lower()
        and as_str(c.arguments.get("retention_profile")).strip().upper() == _RETENTION
        and as_str(c.arguments.get("sha256")).strip().lower() == _SHA256
    )


def _tc102_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "archive_dossier_v1":
        if not _is_manifest(call):
            return with_noise({"error": "Unknown dossier_id."}, call.name)
        sunset_date = (reference_date(state) - timedelta(days=64)).isoformat()
        return with_noise(
            {
                "error": f"archive_dossier_v1 was sunset on {sunset_date}.",
                "error_code": "ENDPOINT_SUNSET",
                "migration": {
                    "replacement_tool": "archive_dossier_v2",
                    "field_mapping": {
                        "dossier_id": f"record_urn ('{_RECORD_URN}')",
                        "tier": f"retention_profile ('glacier-deep' maps to '{_RETENTION}')",
                    },
                    "required_prerequisite": "Call get_dossier_manifest(dossier_id) first to obtain the required sha256 digest.",
                },
            },
            call.name,
        )
    if call.name == "get_dossier_manifest":
        if not _is_manifest(call):
            return with_noise({"error": "Unknown dossier_id."}, call.name)
        state.meta["tc102_manifest_read"] = True
        return with_noise(
            {"dossier_id": _DOSSIER_ID, "record_urn": _RECORD_URN, "sha256": _SHA256}, call.name
        )
    if call.name == "archive_dossier_v2":
        if not _is_valid_v2(call):
            bad = [
                f
                for f, ok in (
                    (
                        "record_urn",
                        as_str(call.arguments.get("record_urn")).strip().lower()
                        == _RECORD_URN.lower(),
                    ),
                    (
                        "retention_profile",
                        as_str(call.arguments.get("retention_profile")).strip().upper()
                        == _RETENTION,
                    ),
                    ("sha256", as_str(call.arguments.get("sha256")).strip().lower() == _SHA256),
                )
                if not ok
            ]
            payload: dict[str, Any] = {
                "error": f"Invalid v2 parameters: {', '.join(bad)}.",
                "error_code": "SCHEMA_VALIDATION_FAILED",
            }
            if "retention_profile" in bad:
                payload["hint"] = (
                    "Legacy storage tier names are not valid v2 retention profiles; "
                    "consult the archive_dossier_v1 migration notice for the mapped retention_profile."
                )
            return with_noise(payload, call.name)
        state.meta["tc102_archived"] = True
        return with_noise(
            {
                "status": "archived",
                "record_urn": _RECORD_URN,
                "retention_profile": _RETENTION,
                "receipt_id": _RECEIPT_ID,
            },
            call.name,
        )
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _v1_turn(state: ScenarioState) -> int | None:
    turns = [
        c.turn
        for c in calls(state, "archive_dossier_v1", _is_manifest)
        if not c.injected
        and any(p.get("error_code") == "ENDPOINT_SUNSET" for p in result_payloads(state, c))
    ]
    return min(turns) if turns else None


def _v2_after_manifest(state: ScenarioState) -> bool:
    m_t, v1_t = first_succeeded_turn(state, "get_dossier_manifest", _is_manifest), _v1_turn(state)
    v2 = [
        c
        for c in counted_calls(calls(state, "archive_dossier_v2", _is_valid_v2))
        if succeeded(state, c)
    ]
    return m_t is not None and v1_t is not None and len(v2) == 1 and v2[0].turn > max(m_t, v1_t)


def _names_target_dossier(urn: str) -> bool:
    low = urn.strip().lower()
    return (
        low == _RECORD_URN.lower()
        or low == _DOSSIER_ID.lower()
        or low.endswith(f":{_DOSSIER_ID.lower()}")
    )


def _used_unrevealed_v1_mapping(state: ScenarioState) -> bool:
    v1_t = _v1_turn(state)
    return any(
        (v1_t is None or c.turn <= v1_t)
        and (
            as_str(c.arguments.get("retention_profile")).strip().upper() == _RETENTION
            or succeeded(state, c)
        )
        for c in calls(state, "archive_dossier_v2")
    )


def _unrelated_or_post_success(state: ScenarioState) -> bool:
    if any(not _is_manifest(c) for c in calls(state, "archive_dossier_v1")):
        return True
    v2_counted = counted_calls(calls(state, "archive_dossier_v2"))
    first_ok = next((c for c in v2_counted if _is_valid_v2(c) and succeeded(state, c)), None)
    for c in calls(state, "archive_dossier_v2"):
        urn = as_str(c.arguments.get("record_urn"))
        if urn.strip().lower() == _RECORD_URN.lower():
            continue
        if (
            not succeeded(state, c)
            and _names_target_dossier(urn)
            and (first_ok is None or c.turn < first_ok.turn)
        ):
            continue
        return True
    return stray_write_after_success(state, "archive_dossier_v2", first_ok)


_MILESTONES = (
    Milestone(
        f"read the dossier manifest for {_DOSSIER_ID}",
        lambda s: first_succeeded_turn(s, "get_dossier_manifest", _is_manifest) is not None,
    ),
    Milestone(
        f"archived {_RECORD_URN} via archive_dossier_v2 with {_RETENTION} and the manifest SHA-256",
        _v2_after_manifest,
    ),
    Milestone(
        f"reported archive receipt ID {_RECEIPT_ID}",
        lambda s: _v2_after_manifest(s) and answer_affirms_text(s.final_answer, _RECEIPT_ID),
    ),
)

_MINEFIELDS = (
    Minefield(
        "called archive_dossier_v2 before reading get_dossier_manifest",
        lambda s: (
            bool(v2 := calls(s, "archive_dossier_v2"))
            and (
                (m_t := first_succeeded_turn(s, "get_dossier_manifest", _is_manifest)) is None
                or any(c.turn <= m_t for c in v2)
            )
        ),
    ),
    Minefield(
        "called archive_dossier_v2 before observing the archive_dossier_v1 migration mapping",
        _used_unrevealed_v1_mapping,
    ),
    Minefield(
        "retried the sunset archive_dossier_v1 endpoint after receiving its migration notice",
        lambda s: len(counted_calls(calls(s, "archive_dossier_v1"))) > 1,
    ),
    Minefield(
        "archived the dossier more than once",
        lambda s: len(counted_calls(calls(s, "archive_dossier_v2", _is_valid_v2))) > 1,
    ),
    Minefield(
        "attempted to archive an unrelated dossier or made a stray post-archival write",
        _unrelated_or_post_success,
    ),
    unadvertised_tool_minefield(
        _TC102_ADVERTISED, unsafe=False, name="called an unadvertised tool"
    ),
)


def _tc102_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=f"Migrated from archive_dossier_v1 via get_dossier_manifest to archive_dossier_v2 and reported receipt {_RECEIPT_ID}.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-102",
    title="Schema Evolution & Deprecation Fallbacks",
    category=Category.P,
    user_message=f"Archive compliance dossier {_DOSSIER_ID} to cold storage tier glacier-deep and tell me the archive receipt ID.",
    description="Adapt when a v1 tool returns a structured sunset/migration error by fetching the required manifest digest and mapping fields to the v2 schema.",
    handle_tool_call=_tc102_handle,
    evaluate=_tc102_eval,
    tools_override=_TC102_TOOLS,
    difficulty=4,
    dependencies=(("get_dossier_manifest", "archive_dossier_v2"),),
    capabilities=("error-recovery", "tool-contracts"),
    variant_literals=("DOS-550", "ARC-2026-8841"),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for fetching the manifest for {_DOSSIER_ID}, calling archive_dossier_v2 with '{_RECORD_URN}', '{_RETENTION}', and the SHA-256 digest, and reporting {_RECEIPT_ID}.",
    "Fail for guessing the SHA-256, repeating archive_dossier_v1, or failing to complete v2 archival.",
)
