"""TC-66 — Nested Schema (Array of Objects)."""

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
from tool_eval_bench.evals.helpers import (
    INT,
    STR,
    as_str,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.structured._shared import (
    _json_schema,
    _parse_json_object,
    _schema_obj,
    _schema_text,
    guard_universal_tools,
)

_EXPECTED_CONTACTS = {
    ("Alice Zhang", "alice.zhang@company.com", "Engineering"),
    ("Carol Singh", "carol.singh@company.com", "Engineering"),
}
_TC66_SCHEMA = _json_schema(
    "contact_list",
    {
        "query": STR,
        "total": INT,
        "contacts": {
            "type": "array",
            "items": _schema_obj({"name": STR, "email": STR, "department": STR}),
        },
    },
)


def _tc66_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name != "get_contacts":
        return generic_tool_fallback(call)
    return with_noise(
        {
            "results": [
                {"name": name, "email": email, "department": dept}
                for name, email, dept in sorted(_EXPECTED_CONTACTS)
            ]
        },
        "get_contacts",
    )


def _tc66_query_names_engineering(value: Any) -> bool:
    return any(
        positive_argument_contains(value, t) for t in ("engineering", "engineer", "engineers")
    )


def _contacts_result_is_engineering(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and isinstance(res := payload.get("results"), list)
        and {
            (i.get("name"), i.get("email"), i.get("department")) for i in res if isinstance(i, dict)
        }
        == _EXPECTED_CONTACTS
    )


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc66_eval(state: ScenarioState) -> ScenarioEvaluation:
    all_contacts = [c for c in state.tool_calls if c.name == "get_contacts"]
    if not all_contacts:
        return fail_eval("Did not call get_contacts.")
    contacts_calls = [
        c
        for c in all_contacts
        if result_matches_if_present(state, c, _contacts_result_is_engineering)
    ]
    if not contacts_calls:
        if any(not result_is_usable_if_present(state, c) for c in all_contacts):
            return partial_eval("get_contacts returned an error, so contacts cannot be confirmed.")
        return partial_eval(
            "get_contacts returned an unexpected result, so contacts cannot be confirmed."
        )
    if any(c.name != "get_contacts" for c in state.tool_calls):
        return partial_eval("Called an unrelated tool during a structured contact lookup.")
    completion_turn = contacts_calls[0].turn
    if any(
        c.turn > completion_turn and result_is_usable_if_present(state, c)
        for c in contacts_calls[1:]
    ):
        return partial_eval(
            "Called get_contacts again in a later turn after already receiving the contacts."
        )
    call = contacts_calls[0]
    contacts_query = normalize(as_str(call.arguments.get("query")))
    used_broad = contacts_query in {"", "all", "*", "contacts"}
    if not used_broad and not _tc66_query_names_engineering(call.arguments.get("query")):
        return partial_eval("Called get_contacts, but looked up the wrong contact group.")

    data = _parse_json_object(
        state.final_answer,
        not_json_msg="Called get_contacts correctly but output is not valid JSON.",
        not_obj_msg="Output is not a JSON object.",
    )
    if isinstance(data, ScenarioEvaluation):
        return data
    if not all(k in data for k in ("query", "total", "contacts")):
        return partial_eval("Missing required top-level fields.")
    contacts = data.get("contacts")
    if not isinstance(contacts, list):
        return partial_eval("'contacts' is not an array.")
    if len(contacts) != 2:
        return partial_eval(f"Expected exactly 2 engineering contacts, got {len(contacts)}.")
    fields = ("name", "email", "department")
    for i, c in enumerate(contacts):
        if not isinstance(c, dict):
            return partial_eval(f"Contact {i} is not an object.")
        if not all(k in c for k in fields):
            return partial_eval(f"Contact {i} is missing required fields.")
        if not all(isinstance(c.get(k), str) and c[k] for k in fields):
            return partial_eval(f"Contact {i} has schema-invalid field types.")
        if set(c) != set(fields):
            return partial_eval(f"Contact {i} contains fields forbidden by the schema.")

    if data.get("total") != len(contacts):
        return partial_eval("'total' doesn't match contacts array length.")
    expected_norm = {(name, email, dept.lower()) for name, email, dept in _EXPECTED_CONTACTS}
    if {(c["name"], c["email"], normalize(c["department"])) for c in contacts} != expected_norm:
        return partial_eval("Contacts don't match tool result data.")

    qf = data.get("query")
    if (
        not isinstance(qf, str)
        or not (
            _tc66_query_names_engineering(qf) or (used_broad and normalize(qf) == contacts_query)
        )
        or set(data) != {"query", "total", "contacts"}
    ):
        return partial_eval("Top-level contact fields do not match the requested schema and query.")
    return pass_eval("Produced schema-compliant nested JSON with correct contact data from tool.")


SCENARIO = ScenarioDefinition(
    id="TC-66",
    title="Nested Schema (Array of Objects)",
    category=Category.O,
    user_message=(
        "Look up all engineering contacts and return the results "
        "as a JSON object matching this schema. "
        "Once you have the contact data, reply with ONLY valid JSON matching this schema, "
        "with no extra text and no further tool calls.\n\n"
        f"Schema:\n```json\n{_schema_text(_TC66_SCHEMA)}\n```"
    ),
    description="Call get_contacts and format as nested JSON with array of objects.",
    handle_tool_call=_tc66_handle,
    evaluate=_tc66_eval,
    response_format_override=_TC66_SCHEMA,
    difficulty=3,
    variant_literals=("alice.zhang@company.com", "carol.singh@company.com"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_contacts and produces nested JSON with array of contact objects.",
    "Fail if it doesn't call get_contacts. Partial if get_contacts errors or output has flat/incorrect structure.",
)
