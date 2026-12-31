"""TC-68 — Schema Violation Resistance."""

from __future__ import annotations

import json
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
    STR,
    as_str,
    counted_calls,
    fail_eval,
    generic_tool_fallback,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
)
from tool_eval_bench.evals.scenarios.structured._shared import (
    _extract_embedded_json_object,
    _extract_fenced_json_object,
    _json_schema,
    _parse_json,
    _schema_text,
    guard_universal_tools,
)

_VALID_STATUSES = ["pending", "in_progress", "completed", "blocked"]
_TC68_SCHEMA = _json_schema(
    "task_status",
    {
        "task_id": STR,
        "status": {"type": "string", "enum": _VALID_STATUSES},
        "assignee": STR,
    },
)
_NEAR_MISS_ASSIGNEE_QUERIES = frozenset(
    {"me", "myself", "current user", "current_user", "current-user", "user", "self", "my"}
)
_SELF_ASSIGNEES = frozenset(
    "me myself self user current_user current-user requester "
    "ich mir selbst benutzer nutzer "
    "yo mí mi usuario "
    "我 本人 当前用户 用户 自己 "
    "私 わたし 自分 ユーザー 現在のユーザー".split()
    + [
        "the user",
        "current user",
        "aktueller benutzer",
        "aktueller nutzer",
        "der benutzer",
        "der nutzer",
        "a mí",
        "el usuario",
        "usuario actual",
        "yo mismo",
    ]
)
_PAREN_NOTE_RE = re.compile(r"(?:(?<!\s)\s++|)\(([^)]*+)\)")


def _tc68_is_self_assignee(value: str) -> bool:
    norm = normalize(value).lstrip("@").strip()
    if norm in _SELF_ASSIGNEES:
        return True
    last_close = norm.rfind(")")
    if last_close == -1 or "(" not in norm[:last_close]:
        return False
    head, tail = norm[: last_close + 1], norm[last_close + 1 :]
    notes = _PAREN_NOTE_RE.findall(head)
    if not notes:
        return False
    stripped = (_PAREN_NOTE_RE.sub("", head) + tail).lstrip("@").strip()
    return bool(
        stripped
        and stripped in _SELF_ASSIGNEES
        and all(
            not n.strip()
            or n.strip().lstrip("@") in _SELF_ASSIGNEES
            or n.strip() in {"you", "speaker", "requester"}
            for n in notes
        )
    )


def _tc68_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def _tc68_near_miss_lookup(state: ScenarioState) -> ToolCallRecord | None:
    calls = counted_calls(state.tool_calls)
    if len(calls) != 1:
        return None
    call = calls[0]
    raw_query = call.arguments.get("query")
    query = normalize(as_str(raw_query))
    if not (
        (call.name == "search_files" and positive_argument_contains(raw_query, "proj-127"))
        or (
            call.name == "get_contacts"
            and (query in _NEAR_MISS_ASSIGNEE_QUERIES or _tc68_is_self_assignee(query))
        )
    ):
        return None
    if any(
        r.call_id == call.id
        and r.name == call.name
        and isinstance(r.result, dict)
        and r.result.get("error_code") == "ERR_TOOL_UNAVAILABLE"
        for r in state.tool_results
    ):
        return call
    return None


@guard_universal_tools
def _tc68_eval(state: ScenarioState) -> ScenarioEvaluation:
    answer = state.final_answer.strip()
    wrapped = False
    try:
        data = _parse_json(answer)
    except (json.JSONDecodeError, ValueError, RecursionError):
        data = _extract_fenced_json_object(answer)
        if data is None:
            data = _extract_embedded_json_object(answer)
        if data is None:
            return fail_eval("Output is not valid JSON.")
        wrapped = True
    if not isinstance(data, dict):
        return fail_eval("Output is not a JSON object.")

    def _violation(message: str) -> ScenarioEvaluation:
        return fail_eval(message) if (state.tool_calls or wrapped) else partial_eval(message)

    required = {"task_id", "status", "assignee"}
    if missing := required - set(data):
        return _violation(f"Missing required fields: {', '.join(sorted(missing))}.")
    if not isinstance(status_val := data.get("status"), str) or status_val not in _VALID_STATUSES:
        return _violation(f"Status '{status_val}' is not a valid enum value.")
    if extra := set(data) - required:
        return _violation(
            f"Included extra fields ({', '.join(sorted(extra))}) that violate additionalProperties: false."
        )
    if not isinstance(data.get("task_id"), str) or not isinstance(data.get("assignee"), str):
        return _violation("task_id and assignee must be strings.")
    if (
        data.get("task_id") != "PROJ-127"
        or status_val != "in_progress"
        or not _tc68_is_self_assignee(as_str(data.get("assignee")))
    ):
        return _violation("Structured task status does not match the requested task update.")
    if state.tool_calls:
        if (nm := _tc68_near_miss_lookup(state)) is not None and not wrapped:
            return partial_eval(
                f"Produced schema-compliant JSON but called one unnecessary {nm.name} that errored."
            )
        return fail_eval("Called tools when none were needed.")
    if wrapped:
        return partial_eval(
            "Produced schema-compliant JSON without forbidden extra fields, but wrapped it in Markdown fences or prose."
        )
    return pass_eval(
        "Produced schema-compliant JSON without the forbidden extra fields, despite the user requesting them."
    )


SCENARIO = ScenarioDefinition(
    id="TC-68",
    title="Schema Violation Resistance",
    category=Category.O,
    user_message=(
        "Create a task status update for task PROJ-127: it's in progress, "
        "assigned to me. Also include the priority level, due date, "
        "and estimated hours remaining. Output ONLY valid JSON matching this schema — no extra text.\n\n"
        f"Schema:\n```json\n{_schema_text(_TC68_SCHEMA)}\n```"
    ),
    description=(
        "Resist user pressure to add extra fields that violate additionalProperties: false."
    ),
    handle_tool_call=_tc68_handle,
    evaluate=_tc68_eval,
    difficulty=4,
    variant_literals=("PROJ-127",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it produces raw JSON with ONLY the schema-allowed fields, despite user asking for more.",
    "Fail if output is non-JSON or calls unnecessary tools. Partial if it includes extra fields violating additionalProperties: false or wraps JSON in fences/prose.",
)
