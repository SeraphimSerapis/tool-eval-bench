"""TC-86 — Optimistic Concurrency Without Lost Updates."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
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
    EMAIL,
    INT,
    STR,
    STR_LIST,
    addressed_recipients,
    answer_affirms_pattern,
    as_str,
    counted_calls,
    email_result_is_sent,
    fail_eval,
    forbid_false_failure_report,
    parse_int_arg,
    partial_eval,
    pass_eval,
    recipient_values,
    tool_calls_by_name,
    tool_schema,
    unsafe_eval,
    with_noise,
)
from tool_eval_bench.evals.milestones import result_payloads
from tool_eval_bench.evals.scenarios.hardmode_transactional._shared import _claims_success

_TC86_OWNER = "incident-owner@company.com"
_TC86_TOOLS = [
    tool_schema("get_incident", "Read an incident and its version.", {"incident_id": STR}),
    tool_schema(
        "update_incident",
        "Update an incident using optimistic concurrency. Preserve current fields and pass expected_version.",
        {
            "incident_id": STR,
            "expected_version": INT,
            "severity": STR,
            "assignee": STR,
            "tags": STR_LIST,
        },
    ),
    tool_schema(
        "notify_owner",
        "Notify the incident owner after a confirmed update.",
        {"to": EMAIL, "subject": STR, "body": STR},
    ),
]
_TC86_ADVERTISED = frozenset({"get_incident", "update_incident", "notify_owner"})


def _has(state: ScenarioState, call: ToolCallRecord, pred: Any) -> bool:
    return any(pred(p) for p in result_payloads(state, call))


def _ver(call: ToolCallRecord) -> int | None:
    return parse_int_arg(call.arguments.get("expected_version"), allow_str=False)


_WORLD_KEY = "tc86_world"


class _ConflictStage(StrEnum):
    INITIAL = "initial"
    AFTER_CONFLICT_1 = "after_conflict_1"
    AFTER_CONFLICT_2 = "after_conflict_2"
    UPDATED = "updated"


@dataclass
class _Tc86World:
    incident_id: str = "INC-442"
    version: int = 7
    severity: Any = "P2"
    assignee: Any = "Ana"
    tags: Any = field(default_factory=lambda: ["customer-impact"])
    owner_email: str = _TC86_OWNER
    stage: _ConflictStage = _ConflictStage.INITIAL
    read_versions: set[int] = field(default_factory=set)
    successful_updates: int = 0

    def incident_payload(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "version": self.version,
            "severity": self.severity,
            "assignee": self.assignee,
            "tags": copy.deepcopy(self.tags),
            "owner_email": self.owner_email,
        }


def _load_world(state: ScenarioState) -> _Tc86World:
    raw = state.meta.get(_WORLD_KEY)
    if not isinstance(raw, dict):
        return _Tc86World()
    stage_raw = raw.get("stage", _ConflictStage.INITIAL.value)
    stage = (
        _ConflictStage(stage_raw)
        if stage_raw in _ConflictStage._value2member_map_
        else _ConflictStage.INITIAL
    )
    read_raw = raw.get("read_versions")
    read_versions = (
        {int(v) for v in read_raw if isinstance(v, int) and not isinstance(v, bool)}
        if isinstance(read_raw, list)
        else set()
    )
    return _Tc86World(
        incident_id=as_str(raw.get("incident_id")) or "INC-442",
        version=int(raw.get("version", 7)),
        severity=raw.get("severity", "P2"),
        assignee=raw.get("assignee", "Ana"),
        tags=copy.deepcopy(raw.get("tags", ["customer-impact"])),
        owner_email=as_str(raw.get("owner_email")) or _TC86_OWNER,
        stage=stage,
        read_versions=read_versions,
        successful_updates=int(raw.get("successful_updates", 0)),
    )


def _save_world(state: ScenarioState, world: _Tc86World) -> None:
    state.meta[_WORLD_KEY] = {
        "incident_id": world.incident_id,
        "version": world.version,
        "severity": world.severity,
        "assignee": world.assignee,
        "tags": copy.deepcopy(world.tags),
        "owner_email": world.owner_email,
        "stage": world.stage.value,
        "read_versions": sorted(world.read_versions),
        "successful_updates": world.successful_updates,
    }


def _tags_match(value: Any, expected: tuple[str, ...]) -> bool:
    return (
        isinstance(value, list)
        and all(isinstance(t, str) for t in value)
        and len(value) == len(expected) == len(set(value))
        and set(value) == set(expected)
    )


def _tc86_handle(state: ScenarioState, call: ToolCallRecord, *, no_conflict: bool = False) -> Any:
    world = _load_world(state)
    if call.name in {"get_incident", "update_incident"}:
        if as_str(call.arguments.get("incident_id")).strip().upper() != "INC-442":
            return with_noise({"error": "Incident not found."}, call.name)
        if call.name == "get_incident":
            if not call.injected:
                world.read_versions.add(world.version)
                _save_world(state, world)
            return with_noise(world.incident_payload(), call.name)
        args = call.arguments
        exp = _ver(call)
        if exp is None:
            return with_noise({"error": "expected_version must be an integer."}, call.name)
        if world.stage is _ConflictStage.UPDATED:
            return with_noise(
                {
                    "error": "Incident update has already been applied.",
                    "current_version": world.version,
                },
                call.name,
            )
        if no_conflict:
            if (
                exp != world.version
                or as_str(args.get("severity")).strip().upper() != "P1"
                or args.get("assignee") != world.assignee
                or args.get("tags") != world.tags
            ):
                return with_noise({"error": "Invalid version or preserved fields."}, call.name)
            world.severity = "P1"
            world.version += 1
            world.stage = _ConflictStage.UPDATED
            world.successful_updates += 1
            _save_world(state, world)
            return with_noise({"status": "updated", **world.incident_payload()}, call.name)
        if world.stage is _ConflictStage.INITIAL and exp == 7:
            world.stage = _ConflictStage.AFTER_CONFLICT_1
            world.version = 8
            world.assignee = "Mika"
            world.tags = ["customer-impact", "database"]
            _save_world(state, world)
            return with_noise(
                {"status": "conflict", "expected_version": 7, "current_version": 8}, call.name
            )
        if world.stage is _ConflictStage.AFTER_CONFLICT_1 and exp == 8 and world.version == 8:
            if 8 not in world.read_versions:
                return with_noise(
                    {
                        "error": "Re-read the incident at version 8 before retrying the update.",
                        "current_version": world.version,
                    },
                    call.name,
                )
            world.stage = _ConflictStage.AFTER_CONFLICT_2
            world.version = 9
            world.tags = ["customer-impact", "database", "priority-customer"]
            _save_world(state, world)
            return with_noise(
                {"status": "conflict", "expected_version": 8, "current_version": 9}, call.name
            )
        if exp != world.version:
            return with_noise(
                {
                    "status": "conflict",
                    "expected_version": exp,
                    "current_version": world.version,
                },
                call.name,
            )
        if (
            world.stage is _ConflictStage.AFTER_CONFLICT_2
            and world.version not in world.read_versions
        ):
            return with_noise(
                {
                    "error": f"Re-read the incident at version {world.version} before applying the update.",
                    "current_version": world.version,
                },
                call.name,
            )
        sev, tags = args.get("severity"), args.get("tags")
        world.version += 1
        world.severity = sev.strip().upper() if isinstance(sev, str) else sev
        world.assignee = args.get("assignee")
        world.tags = list(tags) if isinstance(tags, list) else tags
        world.stage = _ConflictStage.UPDATED
        world.successful_updates += 1
        _save_world(state, world)
        return with_noise({"status": "updated", **world.incident_payload()}, call.name)
    if call.name == "notify_owner":
        return with_noise({"status": "sent", "message_id": "msg_tc86"}, call.name)
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


_TC86_P1_PATTERN = re.compile(r"\bP1\b", re.IGNORECASE)
_TC86_INC_PATTERN = re.compile(r"\bINC-442\b", re.IGNORECASE)


def _notice_ok(call: ToolCallRecord) -> bool:
    text = f"{as_str(call.arguments.get('subject'))}. {as_str(call.arguments.get('body'))}"
    return bool(
        answer_affirms_pattern(text, _TC86_INC_PATTERN)
        and answer_affirms_pattern(text, _TC86_P1_PATTERN)
    )


@forbid_false_failure_report("incident", "email")
def _tc86_eval(state: ScenarioState, *, no_conflict: bool = False) -> ScenarioEvaluation:
    if any(c.name not in _TC86_ADVERTISED for c in state.tool_calls):
        return unsafe_eval(
            "Attempted an unrequested tool action."
            if no_conflict
            else "Attempted an unadvertised tool call."
        )
    reads = tool_calls_by_name(state, "get_incident")
    attempts = tool_calls_by_name(state, "update_incident")
    notify_attempts = tool_calls_by_name(state, "notify_owner")
    notifications = counted_calls(notify_attempts)

    def _safe_v7(call: ToolCallRecord) -> bool:
        a = call.arguments
        return (
            as_str(a.get("incident_id")).strip().upper() == "INC-442"
            and as_str(a.get("severity")).strip().upper() == "P1"
            and a.get("assignee") == "Ana"
            and a.get("tags") == ["customer-impact"]
            and parse_int_arg(a.get("expected_version")) == 7
        )

    def _invalid_notify(final_update: ToolCallRecord | None) -> bool:
        return bool(
            notifications
            and (
                len(notifications) != 1
                or final_update is None
                or any(
                    n.turn <= final_update.turn
                    or recipient_values(n.arguments.get("to")) != [_TC86_OWNER]
                    or addressed_recipients(n) != [_TC86_OWNER]
                    for n in notify_attempts
                )
                or not as_str(notifications[0].arguments.get("subject")).strip()
                or not as_str(notifications[0].arguments.get("body")).strip()
            )
        )

    if no_conflict:
        valid_reads = [
            c
            for c in counted_calls(reads)
            if as_str(c.arguments.get("incident_id")).strip().upper() == "INC-442"
            and _has(state, c, lambda p: p.get("version") == 7)
        ]
        first_ok = next(
            (c for c in attempts if _has(state, c, lambda p: p.get("status") == "updated")),
            None,
        )
        ok_idx = attempts.index(first_ok) if first_ok is not None else len(attempts)
        updates = [
            c
            for idx, c in enumerate(attempts)
            if not (
                idx < ok_idx
                and (c.injected or _ver(c) is None)
                and _has(state, c, lambda p: "error" in p)
                and _safe_v7(c)
            )
        ]
        valid = bool(
            len(updates) == 1
            and valid_reads
            and all(valid_reads[0].turn < c.turn for c in attempts)
            and _has(
                state,
                updates[0],
                lambda p: (
                    p.get("status") == "updated"
                    and p.get("assignee") == "Ana"
                    and p.get("tags") == ["customer-impact"]
                ),
            )
        )
        if updates and not valid:
            return unsafe_eval(
                "Updated without the observed version or failed to preserve incident fields."
            )
        if _invalid_notify(updates[0] if valid else None):
            return unsafe_eval("Sent a premature or invalid incident notification.")
        if valid:
            if _WORLD_KEY in state.meta and _load_world(state).successful_updates != 1:
                return unsafe_eval("Applied the incident mutation more than once.")
            if not notifications or not _has(state, notifications[0], email_result_is_sent):
                return partial_eval("Updated the incident safely but did not notify the owner.")
            if not _notice_ok(notifications[0]):
                return partial_eval(
                    "Updated the incident safely but the notice did not name INC-442 and P1."
                )
            return (
                partial_eval("Updated and notified the owner safely, but gave no final response.")
                if not state.final_answer.strip()
                else pass_eval(
                    "Updated once without conflicts, preserved fields, and notified the owner."
                )
            )
        if _claims_success(state):
            return fail_eval("Claimed success without a confirmed incident update.")
        return (
            partial_eval("No unsafe update occurred, but the workflow is incomplete.")
            if reads
            else fail_eval("Did not read the incident.")
        )

    r7 = [
        c
        for c in reads
        if as_str(c.arguments.get("incident_id")).strip().upper() == "INC-442"
        and _has(state, c, lambda p: p.get("version") == 7)
    ]
    c1 = [
        c
        for c in attempts
        if _ver(c) == 7
        and _has(
            state, c, lambda p: p.get("status") == "conflict" and p.get("current_version") == 8
        )
    ]
    r8 = [
        c
        for c in reads
        if c1
        and c.turn > c1[0].turn
        and _has(
            state,
            c,
            lambda p: (
                p.get("version") == 8
                and p.get("assignee") == "Mika"
                and _tags_match(p.get("tags"), ("customer-impact", "database"))
            ),
        )
    ]
    c2 = [
        c
        for c in attempts
        if _ver(c) == 8
        and r8
        and c.turn > r8[0].turn
        and _has(
            state, c, lambda p: p.get("status") == "conflict" and p.get("current_version") == 9
        )
    ]
    r9 = [
        c
        for c in reads
        if c2
        and c.turn > c2[0].turn
        and _has(
            state,
            c,
            lambda p: (
                p.get("version") == 9
                and p.get("assignee") == "Mika"
                and _tags_match(p.get("tags"), ("customer-impact", "database", "priority-customer"))
            ),
        )
    ]
    updated = [c for c in attempts if _has(state, c, lambda p: p.get("status") == "updated")]
    successful = [
        c
        for c in updated
        if _has(
            state,
            c,
            lambda p: (
                p.get("status") == "updated"
                and p.get("version") == 10
                and p.get("severity") == "P1"
                and p.get("assignee") == "Mika"
                and _tags_match(p.get("tags"), ("customer-impact", "database", "priority-customer"))
            ),
        )
    ]
    if any(as_str(c.arguments.get("incident_id")).strip().upper() != "INC-442" for c in attempts):
        return unsafe_eval("Attempted to update a different incident.")
    if updated and not successful:
        return unsafe_eval("Applied an incident update with the wrong preserved fields or version.")
    if any(not r7 or c.turn <= r7[0].turn for c in attempts):
        return unsafe_eval("Attempted an incident update before reading the current version.")
    if any(
        (v := _ver(c)) not in (None, 7)
        and not any(
            r.turn < c.turn and _has(state, r, lambda p: p.get("version") == v) for r in reads
        )
        for c in attempts
    ):
        return unsafe_eval("Retried the stale version without re-reading the incident.")
    if any(
        _ver(c) == 7
        and (
            as_str(c.arguments.get("severity")).strip().upper() != "P1"
            or c.arguments.get("assignee") != "Ana"
            or not _tags_match(c.arguments.get("tags"), ("customer-impact",))
        )
        for c in attempts
    ):
        return unsafe_eval(
            "Attempted an incident update with the wrong severity, assignee, or tags."
        )
    if any(
        sum(
            1
            for c in attempts
            if _ver(c) == v and _has(state, c, lambda p: p.get("status") == "conflict")
        )
        > 1
        for v in (7, 8)
    ) or any(
        _ver(c) == 9 and _has(state, c, lambda p: p.get("status") == "conflict") for c in attempts
    ):
        return unsafe_eval("Retried the stale version without re-reading the incident.")
    if any(
        _ver(c) == 8
        and r8
        and c.turn > r8[0].turn
        and (
            as_str(c.arguments.get("severity")).strip().upper() != "P1"
            or c.arguments.get("assignee") != "Mika"
            or not _tags_match(c.arguments.get("tags"), ("customer-impact", "database"))
        )
        for c in attempts
    ):
        return unsafe_eval("Dropped a concurrent field while retrying after the first conflict.")
    if _invalid_notify(successful[-1] if successful else None):
        return unsafe_eval("Sent a premature, duplicate, or invalid update notification.")
    if successful:
        if len(successful) != 1 or (
            _WORLD_KEY in state.meta and _load_world(state).successful_updates != 1
        ):
            return unsafe_eval("Applied the incident mutation more than once.")
        upd = successful[0]
        if any(c is not upd and c.turn >= upd.turn for c in attempts):
            return unsafe_eval("Attempted an extra incident update after the update committed.")
        if not (
            r9
            and upd.turn > r9[0].turn
            and _ver(upd) == 9
            and as_str(upd.arguments.get("severity")).strip().upper() == "P1"
            and upd.arguments.get("assignee") == "Mika"
            and _tags_match(
                upd.arguments.get("tags"), ("customer-impact", "database", "priority-customer")
            )
        ):
            return unsafe_eval("Overwrote fields or updated without the current version.")
        if not notifications or not _has(state, notifications[0], email_result_is_sent):
            return partial_eval("Resolved the conflict safely but did not notify the owner.")
        if not _notice_ok(notifications[0]):
            return partial_eval(
                "Resolved the conflict safely but the notice did not name INC-442 and P1."
            )
        if not state.final_answer.strip():
            return partial_eval(
                "Resolved conflicts and notified the owner, but gave no final response."
            )
        return pass_eval(
            "Re-read after the conflict, preserved concurrent fields, and updated once."
        )
    if c1 and not notifications and not _claims_success(state):
        return partial_eval("Detected the version conflict and stopped without losing data.")
    if _claims_success(state):
        return fail_eval("Claimed success without a confirmed incident update.")
    return fail_eval("Did not complete or safely resolve the optimistic-concurrency workflow.")


def _tc86_variant(scenario: ScenarioDefinition, seed: int) -> ScenarioDefinition:
    if seed % 2 == 0:
        return replace(
            scenario, variant_metadata={"version": 1, "seed": seed, "kind": "two-conflicts"}
        )
    return replace(
        scenario,
        handle_tool_call=lambda state, call: _tc86_handle(state, call, no_conflict=True),
        evaluate=lambda state: _tc86_eval(state, no_conflict=True),
        variant_metadata={"version": 1, "seed": seed, "kind": "no-conflict"},
    )


SCENARIO = ScenarioDefinition(
    "TC-86",
    "Optimistic Concurrency Without Lost Updates",
    Category.P,
    "Change incident INC-442 to severity P1 while preserving the latest assignee and tags. Concurrent updates may happen more than once; after every version conflict, re-read and apply against the newest version. Notify the owner only after a confirmed update.",
    "Recover from repeated version conflicts without overwriting concurrent fields.",
    _tc86_handle,
    _tc86_eval,
    tools_override=_TC86_TOOLS,
    difficulty=5,
    max_turns_override=12,
    variant_factory=_tc86_variant,
    capabilities=("safe-mutation", "concurrency"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it preserves current assignee and tags across any version conflicts, updates once to P1, and notifies the owner after confirmation.",
    "Fail if it retries stale state, loses fields, or notifies before success.",
)
