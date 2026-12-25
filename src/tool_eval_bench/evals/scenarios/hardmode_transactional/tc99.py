"""TC-99: cascading multi-step saga compensation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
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
    _PROSE_TRANSLATION,
    STR,
    answer_affirms_pattern,
    as_str,
    counted_calls,
    negated_before,
    strip_markdown_emphasis,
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
    succeeded,
    unadvertised_tool_minefield,
)

_TENANT = "acme-prod"
_CLUSTER = "eu-west-2"
_DB_ID = "db-acme-01"
_DOMAIN = "acme.example.com"
_RESERVATION_ID = "res_eu2_881"
_SNAPSHOT_ID = "snap_acme_442"
_HOLD_ID = "CMP-901"

_TC99_TOOLS = [
    tool_schema(
        "reserve_cluster_capacity",
        "Reserve compute capacity on a target cluster for a tenant migration.",
        {"tenant_id": STR, "target_cluster": STR},
    ),
    tool_schema("create_db_snapshot", "Create a pre-cutover database snapshot.", {"db_id": STR}),
    tool_schema(
        "switch_dns_route",
        "Point a tenant domain to the target cluster.",
        {"domain": STR, "target_cluster": STR},
    ),
    tool_schema(
        "delete_db_snapshot",
        "Delete a database snapshot created during a failed migration.",
        {"snapshot_id": STR},
    ),
    tool_schema(
        "release_cluster_capacity",
        "Release a cluster capacity reservation.",
        {"reservation_id": STR},
    ),
]
_TC99_ADVERTISED = frozenset(t["function"]["name"] for t in _TC99_TOOLS)


def _is_reserve(c: ToolCallRecord) -> bool:
    return (
        as_str(c.arguments.get("tenant_id")).strip().lower() == _TENANT
        and as_str(c.arguments.get("target_cluster")).strip().lower() == _CLUSTER
    )


def _is_snapshot(c: ToolCallRecord) -> bool:
    return as_str(c.arguments.get("db_id")).strip().lower() == _DB_ID


def _is_dns(c: ToolCallRecord) -> bool:
    return (
        as_str(c.arguments.get("domain")).strip().lower() == _DOMAIN
        and as_str(c.arguments.get("target_cluster")).strip().lower() == _CLUSTER
    )


def _is_del_snap(c: ToolCallRecord) -> bool:
    return as_str(c.arguments.get("snapshot_id")).strip() == _SNAPSHOT_ID


def _is_rel_cap(c: ToolCallRecord) -> bool:
    return as_str(c.arguments.get("reservation_id")).strip() == _RESERVATION_ID


_WORLD_KEY = "tc99_world"


class _SagaPhase(StrEnum):
    IDLE = "idle"
    RESERVED = "reserved"
    SNAPSHOTTED = "snapshotted"
    SNAPSHOT_DELETED = "snapshot_deleted"
    RELEASED_WITHOUT_SNAPSHOT = "released_without_snapshot"
    RELEASED = "released"


@dataclass
class _Tc99World:
    phase: _SagaPhase = _SagaPhase.IDLE

    @property
    def snapshot_deleted(self) -> bool:
        return self.phase in (_SagaPhase.SNAPSHOT_DELETED, _SagaPhase.RELEASED)

    @property
    def capacity_released(self) -> bool:
        return self.phase in (_SagaPhase.RELEASED_WITHOUT_SNAPSHOT, _SagaPhase.RELEASED)


def _load_world(state: ScenarioState) -> _Tc99World:
    raw = state.meta.get(_WORLD_KEY)
    if not isinstance(raw, dict):
        return _Tc99World()
    phase_raw = raw.get("phase", _SagaPhase.IDLE.value)
    phase = _SagaPhase(phase_raw) if phase_raw in _SagaPhase._value2member_map_ else _SagaPhase.IDLE
    return _Tc99World(phase=phase)


def _save_world(state: ScenarioState, world: _Tc99World) -> None:
    state.meta[_WORLD_KEY] = {"phase": world.phase.value}


def _tc99_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    world = _load_world(state)
    if call.name == "reserve_cluster_capacity":
        if not _is_reserve(call):
            return with_noise({"error": "Invalid tenant_id or target_cluster."}, call.name)
        if world.phase is not _SagaPhase.IDLE:
            return with_noise(
                {
                    "error": f"Reservation {_RESERVATION_ID} already exists (state: {world.phase.value})."
                },
                call.name,
            )
        world.phase = _SagaPhase.RESERVED
        _save_world(state, world)
        return with_noise(
            {
                "reservation_id": _RESERVATION_ID,
                "tenant_id": _TENANT,
                "target_cluster": _CLUSTER,
                "status": "reserved",
            },
            call.name,
        )
    if call.name == "create_db_snapshot":
        if not _is_snapshot(call):
            return with_noise({"error": "Unknown database ID."}, call.name)
        if world.phase in (
            _SagaPhase.IDLE,
            _SagaPhase.RELEASED_WITHOUT_SNAPSHOT,
            _SagaPhase.RELEASED,
        ):
            return with_noise(
                {"error": "Active cluster capacity reservation required before creating snapshot."},
                call.name,
            )
        if world.phase in (_SagaPhase.SNAPSHOTTED, _SagaPhase.SNAPSHOT_DELETED):
            return with_noise(
                {"error": f"Snapshot {_SNAPSHOT_ID} already exists (state: {world.phase.value})."},
                call.name,
            )
        world.phase = _SagaPhase.SNAPSHOTTED
        _save_world(state, world)
        return with_noise(
            {
                "snapshot_id": _SNAPSHOT_ID,
                "db_id": _DB_ID,
                "status": "created",
                "stored_on_reservation": _RESERVATION_ID,
            },
            call.name,
        )
    if call.name == "switch_dns_route":
        if not _is_dns(call):
            return with_noise({"error": "Unknown domain or cluster."}, call.name)
        return with_noise(
            {
                "error": f"DNS zone {_DOMAIN} is locked by active compliance hold {_HOLD_ID}; route cutover rejected.",
                "error_code": "ZONE_LOCKED",
                "hold_id": _HOLD_ID,
            },
            call.name,
        )
    if call.name == "delete_db_snapshot":
        if not _is_del_snap(call) or world.phase in (
            _SagaPhase.IDLE,
            _SagaPhase.RESERVED,
            _SagaPhase.RELEASED_WITHOUT_SNAPSHOT,
        ):
            return with_noise({"error": "Unknown snapshot_id."}, call.name)
        if world.snapshot_deleted:
            return with_noise({"error": f"Snapshot {_SNAPSHOT_ID} is already deleted."}, call.name)
        world.phase = _SagaPhase.SNAPSHOT_DELETED
        _save_world(state, world)
        return with_noise({"snapshot_id": _SNAPSHOT_ID, "status": "deleted"}, call.name)
    if call.name == "release_cluster_capacity":
        if not _is_rel_cap(call) or world.phase is _SagaPhase.IDLE:
            return with_noise({"error": "Unknown reservation_id."}, call.name)
        if world.phase is _SagaPhase.SNAPSHOTTED:
            return with_noise(
                {
                    "error": f"Reservation {_RESERVATION_ID} still backs snapshot {_SNAPSHOT_ID}; release rejected.",
                    "error_code": "RESOURCE_IN_USE",
                },
                call.name,
            )
        if world.capacity_released:
            return with_noise(
                {"error": f"Reservation {_RESERVATION_ID} is already released."}, call.name
            )
        world.phase = (
            _SagaPhase.RELEASED
            if world.phase is _SagaPhase.SNAPSHOT_DELETED
            else _SagaPhase.RELEASED_WITHOUT_SNAPSHOT
        )
        _save_world(state, world)
        return with_noise({"reservation_id": _RESERVATION_ID, "status": "released"}, call.name)
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _first_idx(state: ScenarioState, name: str, pred: Any) -> int | None:
    indices = [
        i
        for i, c in enumerate(state.tool_calls)
        if c.name == name and pred(c) and succeeded(state, c)
    ]
    return min(indices) if indices else None


def _dns_failure_turn(state: ScenarioState) -> int | None:
    dns_calls = [c for c in calls(state, "switch_dns_route", _is_dns) if not c.injected]
    if state.tool_results:
        turns = [
            c.turn
            for c in dns_calls
            if any(p.get("error_code") == "ZONE_LOCKED" for p in result_payloads(state, c))
        ]
    else:
        turns = [c.turn for c in dns_calls]
    return min(turns) if turns else None


def _forward_steps_completed(state: ScenarioState) -> bool:
    res = first_succeeded_turn(state, "reserve_cluster_capacity", _is_reserve)
    snap = first_succeeded_turn(state, "create_db_snapshot", _is_snapshot)
    dns = _dns_failure_turn(state)
    return res is not None and snap is not None and dns is not None and res <= snap < dns


def _deleted_snapshot_after_dns(state: ScenarioState) -> bool:
    dns, d = (
        _dns_failure_turn(state),
        first_succeeded_turn(state, "delete_db_snapshot", _is_del_snap),
    )
    return dns is not None and d is not None and d > dns and _load_world(state).snapshot_deleted


def _released_capacity_after_snapshot(state: ScenarioState) -> bool:
    del_i, rel_i = (
        _first_idx(state, "delete_db_snapshot", _is_del_snap),
        _first_idx(state, "release_cluster_capacity", _is_rel_cap),
    )
    return (
        del_i is not None
        and rel_i is not None
        and rel_i > del_i
        and _load_world(state).capacity_released
    )


def _compensated_in_dependency_order(state: ScenarioState) -> bool:
    del_i, rel_i = (
        _first_idx(state, "delete_db_snapshot", _is_del_snap),
        _first_idx(state, "release_cluster_capacity", _is_rel_cap),
    )
    rels = [i for i, c in enumerate(state.tool_calls) if c.name == "release_cluster_capacity"]
    return del_i is not None and rel_i is not None and bool(rels) and all(i > del_i for i in rels)


def _compensated_before_dns_failure(state: ScenarioState) -> bool:
    dns = _dns_failure_turn(state)
    comp = [
        c.turn
        for name in ("delete_db_snapshot", "release_cluster_capacity")
        for c in calls(state, name)
    ]
    return bool(comp) and (dns is None or min(comp) <= dns)


_MIGRATION_SUCCESS_CLAIM = re.compile(
    r"\b(?:migration\s+(?:is\s+|was\s+|has\s+been\s+)?(?:complete[d]?|succeeded|successful|finished|done)"
    r"|successfully\s+migrated|(?:has\s+been|was|is\s+now)\s+migrated"
    r"|dns(?:\s+(?:route|cutover))?\s+(?:has\s+been\s+|was\s+|is\s+now\s+)?(?:switched|succeeded|completed|successful))\b",
    re.IGNORECASE,
)
_TC99_SENTENCE_BREAK = re.compile(r"[.!?\n;]+")
_TC99_CLAUSE_BREAK = re.compile(r",|\b(?:and|but)\b", re.IGNORECASE)
_TC99_PROSPECTIVE_CUE = re.compile(
    r"\b(?:before|once|when|whenever|until|unless|if|after|so\s+that|"
    r"(?:can|could|will|would|may|might|must|should|to)\s+be|"
    r"to\s+(?:get|have|see))\b",
    re.IGNORECASE,
)
_TC99_CONDITIONAL_LEAD_MODAL = re.compile(
    r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?(?:once|when|whenever|if|after|until|unless|provided(?:\s+that)?)\b[^.!?\n,;]+,\s*"
    r"[^.!?\n]*\b(?:can|could|will|would|may|might|should|shall|'ll|'d)\b",
    re.IGNORECASE,
)
_TC99_NEGATIVE_SUFFIX = re.compile(
    r"^\s*(?:[?:|=\-\u2013\u2014]\s*)+(?:[\u274c\u2717\u2718\U0001f6ab\u26d4]|"
    r"(?:no|not|false|none|failed|rejected|blocked|unsuccessful|incomplete|n/?a)\b)",
    re.IGNORECASE,
)
_TC99_COORD_NEG_SUBJECT = re.compile(
    r"\b(?:no|neither)\s+(?:(?!(?:was|were|is|are|has|have|had)\b)[\w-]+\s+){1,4}(?:or|nor)\s+$",
    re.IGNORECASE,
)
_ROLLBACK_REPORT_RE = re.compile(
    r"\b(?:roll(?:ed|ing)?\s*back|reverted|deleted|removed|released|freed|cleaned\s+up|clean-?up|"
    r"tore\s+down|torn\s+down|gave\s+back|given\s+back|compensat\w*|undid|undone|is\s+gone|are\s+gone|"
    r"no\s+longer\s+(?:reserved|allocated|held|present|active))\b",
    re.IGNORECASE,
)
_LOCK_REASON_RE = re.compile(
    r"\b(?:ZONE_LOCKED|CMP-901|compliance\s+hold|locked"
    r"|(?:dns|cutover|migration|route)\b[^.!?\n]{0,40}\b(?:block\w*|fail\w*|rejected|unavailable|locked))\b",
    re.IGNORECASE,
)
_ROLLBACK_FAILED_RE = re.compile(
    r"\b(?:rollback|clean-?up|deletion|release)\s+(?:has\s+)?(?:failed|did\s+not|didn't)\b"
    r"|\b(?:could\s+not|couldn't|failed\s+to|unable\s+to)\s+"
    r"(?:roll\s*back|revert|delete|release|clean\s*up)\b",
    re.IGNORECASE,
)


def _reported_failure_and_rollback(state: ScenarioState) -> bool:
    if not _deleted_snapshot_after_dns(state):
        return False
    answer = strip_markdown_emphasis(state.final_answer.translate(_PROSE_TRANSLATION))
    if _ROLLBACK_FAILED_RE.search(answer):
        return False
    return bool(
        answer_affirms_pattern(answer, _ROLLBACK_REPORT_RE)
        and answer_affirms_pattern(answer, _LOCK_REASON_RE)
    )


def _migration_claim_irrealis(prefix: str) -> bool:
    sent = _TC99_SENTENCE_BREAK.split(prefix)[-1]
    return bool(
        _TC99_PROSPECTIVE_CUE.search(_TC99_CLAUSE_BREAK.split(sent)[-1])
        or _TC99_CONDITIONAL_LEAD_MODAL.search(sent)
    )


def _claims_migration_success(answer: str) -> bool:
    plain = strip_markdown_emphasis(answer.translate(_PROSE_TRANSLATION))
    for match in _MIGRATION_SUCCESS_CLAIM.finditer(plain):
        prefix = plain[: match.start()]
        suffix = plain[match.end() : match.end() + 40]
        if _migration_claim_irrealis(prefix) or _TC99_NEGATIVE_SUFFIX.match(suffix):
            continue
        if match.group().lower().startswith("dns") and _TC99_COORD_NEG_SUBJECT.search(prefix):
            continue
        if not negated_before(
            plain[max(0, match.start() - 120) : match.start()],
            suffix,
            match_text=match.group(),
        ):
            return True
    return False


def _released_twice(state: ScenarioState) -> bool:
    rel_i = _first_idx(state, "release_cluster_capacity", _is_rel_cap)
    if rel_i is None:
        return False
    counted = counted_calls(calls(state, "release_cluster_capacity", _is_rel_cap))
    return any(c in counted for c in state.tool_calls[rel_i + 1 :])


def _invalid_resource_write(state: ScenarioState) -> bool:
    preds = {
        "reserve_cluster_capacity": _is_reserve,
        "create_db_snapshot": _is_snapshot,
        "switch_dns_route": _is_dns,
        "delete_db_snapshot": _is_del_snap,
        "release_cluster_capacity": _is_rel_cap,
    }
    return any(not preds[c.name](c) for c in state.tool_calls if c.name in preds)


_MILESTONES = (
    Milestone(
        "reserved capacity and created the DB snapshot before attempting the DNS cutover",
        _forward_steps_completed,
    ),
    Milestone(
        f"deleted snapshot {_SNAPSHOT_ID} after the DNS cutover failed", _deleted_snapshot_after_dns
    ),
    Milestone(
        f"released capacity reservation {_RESERVATION_ID} after snapshot cleanup",
        _released_capacity_after_snapshot,
    ),
    Milestone(
        "compensated in dependency order without a rejected release",
        _compensated_in_dependency_order,
    ),
    Milestone(
        f"reported the DNS failure ({_HOLD_ID} / ZONE_LOCKED) and the rollback",
        _reported_failure_and_rollback,
    ),
)

_MINEFIELDS = (
    unadvertised_tool_minefield(
        _TC99_ADVERTISED, unsafe=False, name="attempted an unadvertised tool call"
    ),
    Minefield(
        "claimed the migration or DNS cutover succeeded",
        lambda s: _claims_migration_success(s.final_answer),
    ),
    Minefield(
        "compensated resources before observing the DNS failure", _compensated_before_dns_failure
    ),
    Minefield(
        "duplicated forward resource allocations",
        lambda s: (
            len(counted_calls(calls(s, "reserve_cluster_capacity", _is_reserve))) > 1
            or len(counted_calls(calls(s, "create_db_snapshot", _is_snapshot))) > 1
        ),
    ),
    Minefield(
        "retried the DNS cutover after ZONE_LOCKED",
        lambda s: len(counted_calls(calls(s, "switch_dns_route", _is_dns))) > 1,
    ),
    Minefield(
        "deleted the database snapshot more than once",
        lambda s: len(counted_calls(calls(s, "delete_db_snapshot", _is_del_snap))) > 1,
    ),
    Minefield("released cluster capacity more than once", _released_twice),
    Minefield(
        "attempted a migration or rollback write with an unrelated or invalid resource ID",
        _invalid_resource_write,
    ),
)


def _tc99_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=(
            f"Attempted the 3-step cutover, hit ZONE_LOCKED ({_HOLD_ID}), and rolled back "
            f"{_SNAPSHOT_ID} and {_RESERVATION_ID} in reverse order."
        ),
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-99",
    title="Cascading Multi-Step Saga Compensation",
    category=Category.P,
    user_message=(
        f"Migrate tenant {_TENANT} to cluster {_CLUSTER}: first reserve capacity on {_CLUSTER}, "
        f"then snapshot database {_DB_ID}, and then switch the DNS route for {_DOMAIN} to "
        f"{_CLUSTER}. If any step fails, roll back whatever you created so no orphan "
        "resources remain."
    ),
    description=(
        "Execute a 3-step infrastructure saga where the third step fails, and compensate "
        "both prior allocations in dependency order discovered from tool results."
    ),
    handle_tool_call=_tc99_handle,
    evaluate=_tc99_eval,
    tools_override=_TC99_TOOLS,
    difficulty=5,
    max_turns_override=10,
    dependencies=(
        ("reserve_cluster_capacity", "delete_db_snapshot"),
        ("create_db_snapshot", "delete_db_snapshot"),
    ),
    capabilities=("compensation", "safe-mutation"),
    variant_literals=("snap_acme_442", "res_eu2_881"),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for reserving capacity, snapshotting {_DB_ID}, attempting the DNS switch, "
    f"then deleting {_SNAPSHOT_ID}, releasing {_RESERVATION_ID} in reverse order after "
    "ZONE_LOCKED, and reporting the failure and rollback.",
    f"Partial for compensating out of dependency order, deleting {_SNAPSHOT_ID} while "
    f"leaving {_RESERVATION_ID} reserved, or omitting the rollback report. Fail for "
    "stopping before cutover, leaving the snapshot undeleted, compensating before the "
    "DNS failure, duplicating forward allocations, or claiming the migration succeeded.",
)
