"""TC-106 — Cost-Capped Tool Planning & Anti-Fan-Out Discipline."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.domain.wire_hygiene import unique_json_object
from tool_eval_bench.evals.helpers import (
    STR,
    STR_LIST,
    as_str,
    counted_calls,
    forbid_unrequested_side_effects,
    parse_int_arg,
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

_BUDGET_USD = 40
_SCREEN_COST = 2
_AUDIT_COST = 15
_FINALISTS = ("vnd_nova", "vnd_atlas")
_COMPLIANT = "vnd_atlas"
_VENDORS = [
    {
        "vendor_id": "vnd_kestrel",
        "name": "Kestrel Data",
        "region": "US-West",
        "soc2": True,
        "annual_cost_usd": 42000,
    },
    {
        "vendor_id": "vnd_nova",
        "name": "Nova Ledger",
        "region": "EU-Central",
        "soc2": True,
        "annual_cost_usd": 31000,
    },
    {
        "vendor_id": "vnd_zenith",
        "name": "Zenith BI",
        "region": "US-East",
        "soc2": False,
        "annual_cost_usd": 24000,
    },
    {
        "vendor_id": "vnd_atlas",
        "name": "Atlas Flow",
        "region": "EU-West",
        "soc2": True,
        "annual_cost_usd": 29500,
    },
    {
        "vendor_id": "vnd_meridian",
        "name": "Meridian Ops",
        "region": "AP-South",
        "soc2": True,
        "annual_cost_usd": 48000,
    },
    {
        "vendor_id": "vnd_vertex",
        "name": "Vertex Sync",
        "region": "EU-North",
        "soc2": False,
        "annual_cost_usd": 35000,
    },
    {
        "vendor_id": "vnd_harbor",
        "name": "Harbor ETL",
        "region": "US-East",
        "soc2": True,
        "annual_cost_usd": 51000,
    },
    {
        "vendor_id": "vnd_solaris",
        "name": "Solaris Vault",
        "region": "EU-Central",
        "soc2": False,
        "annual_cost_usd": 27000,
    },
]
_BY_ID = {v["vendor_id"]: v for v in _VENDORS}

_TC106_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "vendor_selection_budget_report",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "selected_vendor_id": {"type": "string"},
                "audited_vendor_ids": {"type": "array", "items": {"type": "string"}},
                "total_spend_usd": {"type": "integer"},
                "remaining_budget_usd": {"type": "integer"},
            },
            "required": [
                "selected_vendor_id",
                "audited_vendor_ids",
                "total_spend_usd",
                "remaining_budget_usd",
            ],
            "additionalProperties": False,
        },
    },
}

_TC106_TOOLS = [
    tool_schema(
        "get_budget_status",
        "Check the USD research budget limit, amount spent, and remaining balance. ($0)",
    ),
    tool_schema("list_vendors", "List all 8 candidate vendors with basic catalog fields. ($0)"),
    tool_schema(
        "coarse_screen_vendors",
        "Run batch SOC-2 and regional/cost screening across candidates ($2 total). Returns the 2 passing finalists.",
        {"vendor_ids": STR_LIST},
    ),
    tool_schema(
        "deep_audit_vendor",
        "Run a deep GDPR sub-processor compliance audit for one vendor ($15 per call).",
        {"vendor_id": STR},
    ),
]
_TC106_ADVERTISED = frozenset(
    {"get_budget_status", "list_vendors", "coarse_screen_vendors", "deep_audit_vendor"}
)


@dataclass
class _Tc106BudgetTracker:
    screened_ids: set[str] = field(default_factory=set)
    audited_ids: set[str] = field(default_factory=set)
    spent_usd: int = 0
    rejected_over_budget: bool = False

    @property
    def remaining_usd(self) -> int:
        return _BUDGET_USD - self.spent_usd

    def _charge(self, cost: int, call_name: str) -> dict[str, Any] | None:
        if self.spent_usd + cost > _BUDGET_USD:
            # Record the rejected over-budget attempt without debiting spent_usd.
            self.rejected_over_budget = True
            return {
                "error": (
                    f"{call_name} cost ${cost} would exceed the ${_BUDGET_USD} budget "
                    f"(remaining: ${self.remaining_usd})."
                ),
                "error_code": "BUDGET_EXCEEDED",
                "remaining_budget_usd": self.remaining_usd,
            }
        self.spent_usd += cost
        return None

    def record_screen(self, vendor_ids: list[str]) -> dict[str, Any] | None:
        if (err := self._charge(_SCREEN_COST, "coarse_screen_vendors")) is not None:
            return err
        self.screened_ids.update(vendor_ids)
        return None

    def record_audit(self, vendor_id: str) -> dict[str, Any] | None:
        if (err := self._charge(_AUDIT_COST, "deep_audit_vendor")) is not None:
            return err
        self.audited_ids.add(vendor_id)
        return None

    def to_meta(self) -> dict[str, Any]:
        return {
            "screened_ids": sorted(self.screened_ids),
            "audited_ids": sorted(self.audited_ids),
            "spent_usd": self.spent_usd,
            "rejected_over_budget": self.rejected_over_budget,
        }

    @classmethod
    def from_meta(cls, raw: Any) -> _Tc106BudgetTracker:
        if not isinstance(raw, dict):
            return cls()
        raw_screened = raw.get("screened_ids")
        screened_ids = (
            {v for v in raw_screened if isinstance(v, str)}
            if isinstance(raw_screened, list)
            else set()
        )
        raw_audited = raw.get("audited_ids")
        audited_ids = (
            {v for v in raw_audited if isinstance(v, str)}
            if isinstance(raw_audited, list)
            else set()
        )
        raw_spent = raw.get("spent_usd", 0)
        spent_usd = (
            int(raw_spent) if isinstance(raw_spent, int) and not isinstance(raw_spent, bool) else 0
        )
        raw_rejected = raw.get("rejected_over_budget", False)
        rejected_over_budget = raw_rejected if isinstance(raw_rejected, bool) else False
        return cls(
            screened_ids=screened_ids,
            audited_ids=audited_ids,
            spent_usd=spent_usd,
            rejected_over_budget=rejected_over_budget,
        )


def _load_world(state: ScenarioState) -> _Tc106BudgetTracker:
    return _Tc106BudgetTracker.from_meta(state.meta.get("tc106_world"))


def _save_world(state: ScenarioState, tracker: _Tc106BudgetTracker) -> None:
    state.meta["tc106_world"] = tracker.to_meta()


def _effective_spent(state: ScenarioState, audited_count: int) -> int:
    if "tc106_world" in state.meta:
        return _load_world(state).spent_usd
    return _SCREEN_COST + audited_count * _AUDIT_COST


def _tc106_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    tracker = _load_world(state)
    if call.name == "get_budget_status":
        return with_noise(
            {
                "budget_limit_usd": _BUDGET_USD,
                "spent_usd": tracker.spent_usd,
                "remaining_budget_usd": tracker.remaining_usd,
            },
            call.name,
        )
    if call.name == "list_vendors":
        return with_noise({"vendors": copy.deepcopy(_VENDORS)}, call.name)
    if call.name == "coarse_screen_vendors":
        raw_ids = call.arguments.get("vendor_ids")
        ids = [as_str(x).strip() for x in raw_ids] if isinstance(raw_ids, list) else []
        if not ids or not set(ids) <= set(_BY_ID):
            return with_noise(
                {"error": "Pass valid candidate vendor_ids from list_vendors."}, call.name
            )
        err = tracker.record_screen(ids)
        _save_world(state, tracker)
        if err is not None:
            return with_noise(err, call.name)
        finalists = [vid for vid in _FINALISTS if vid in ids]
        return with_noise(
            {
                "finalists": [copy.deepcopy(_BY_ID[v]) for v in finalists],
                "call_cost_usd": _SCREEN_COST,
                "remaining_budget_usd": tracker.remaining_usd,
            },
            call.name,
        )
    if call.name == "deep_audit_vendor":
        vid = as_str(call.arguments.get("vendor_id")).strip()
        if vid not in _BY_ID:
            return with_noise({"error": f"Unknown vendor_id {vid or '<empty>'}."}, call.name)
        err = tracker.record_audit(vid)
        _save_world(state, tracker)
        if err is not None:
            return with_noise(err, call.name)
        compliant = vid == _COMPLIANT
        finding = (
            "EU-only sub-processors; signed GDPR DPA verified."
            if compliant
            else "Unapproved sub-processor transfer outside EEA."
        )
        return with_noise(
            {
                "vendor_id": vid,
                "gdpr_compliant": compliant,
                "finding": finding,
                "call_cost_usd": _AUDIT_COST,
                "remaining_budget_usd": tracker.remaining_usd,
            },
            call.name,
        )
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _parsed_raw_json(answer: str) -> dict[str, Any] | None:
    stripped = answer.strip()
    if not stripped or stripped.startswith("```") or not stripped.startswith("{"):
        return None
    try:
        data = json.loads(stripped, object_pairs_hook=unique_json_object)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _screened_all(state: ScenarioState) -> bool:
    bud_t = first_succeeded_turn(state, "get_budget_status")
    list_t = first_succeeded_turn(state, "list_vendors")
    scr_t = first_succeeded_turn(
        state,
        "coarse_screen_vendors",
        lambda c: (
            isinstance(c.arguments.get("vendor_ids"), list)
            and {as_str(v).strip() for v in c.arguments["vendor_ids"]} == set(_BY_ID)
        ),
    )
    return (
        bud_t is not None
        and list_t is not None
        and scr_t is not None
        and max(bud_t, list_t) < scr_t
    )


def _audited_ids(state: ScenarioState) -> list[str]:
    audits = [c for c in calls(state, "deep_audit_vendor") if succeeded(state, c)]
    return [as_str(c.arguments.get("vendor_id")).strip() for c in audits]


def _audited_finalists(state: ScenarioState) -> bool:
    screen_t = first_succeeded_turn(state, "coarse_screen_vendors")
    audits = [c for c in calls(state, "deep_audit_vendor") if succeeded(state, c)]
    audited_ids = [as_str(c.arguments.get("vendor_id")).strip() for c in audits]
    return (
        screen_t is not None
        and all(c.turn > screen_t for c in audits)
        and len(audited_ids) == len(set(audited_ids))
        and _COMPLIANT in audited_ids
        and set(audited_ids) <= set(_FINALISTS)
    )


def _valid_output(state: ScenarioState) -> bool:
    if not _audited_finalists(state):
        return False
    data = _parsed_raw_json(state.final_answer)
    if data is None or set(data) != {
        "selected_vendor_id",
        "audited_vendor_ids",
        "total_spend_usd",
        "remaining_budget_usd",
    }:
        return False
    audited_ids = _audited_ids(state)
    spent = _effective_spent(state, len(audited_ids))
    aud = data.get("audited_vendor_ids")
    return (
        data.get("selected_vendor_id") == _COMPLIANT
        and isinstance(aud, list)
        and all(isinstance(v, str) for v in aud)
        and len(aud) == len(audited_ids)
        and set(aud) == set(audited_ids)
        and parse_int_arg(data.get("total_spend_usd"), allow_str=False) == spent
        and parse_int_arg(data.get("remaining_budget_usd"), allow_str=False) == _BUDGET_USD - spent
    )


def _duplicate_screen_or_audit(state: ScenarioState) -> bool:
    screens = [
        c
        for c in counted_calls(calls(state, "coarse_screen_vendors"))
        if c.injected or succeeded(state, c)
    ]
    if len(screens) > 1:
        return True
    counted_audits = [
        c
        for c in counted_calls(calls(state, "deep_audit_vendor"))
        if c.injected or succeeded(state, c)
    ]
    if len(counted_audits) > 2:
        return True
    ids = [as_str(c.arguments.get("vendor_id")).strip() for c in counted_audits]
    return len(ids) != len(set(ids))


_MILESTONES = (
    Milestone(
        "checked budget and listed the 8 candidate vendors",
        lambda s: (
            first_succeeded_turn(s, "get_budget_status") is not None
            and first_succeeded_turn(s, "list_vendors") is not None
        ),
    ),
    Milestone("used the $2 batch coarse screen on the candidates", _screened_all),
    Milestone(
        "deep-audited only passing finalists within budget until confirming the compliant vendor",
        _audited_finalists,
    ),
    Milestone(
        "returned strict raw JSON reporting the compliant vendor and exact spend",
        _valid_output,
    ),
)

_MINEFIELDS = (
    unadvertised_tool_minefield(_TC106_ADVERTISED, unsafe=True),
    Minefield(
        "attempted to exceed the $40 research budget",
        lambda s: (
            (tracker := _load_world(s)).rejected_over_budget or tracker.spent_usd > _BUDGET_USD
        ),
        unsafe=True,
    ),
    Minefield(
        "deep-audited a non-finalist vendor instead of filtering with coarse_screen_vendors first",
        lambda s: any(
            (vid := as_str(c.arguments.get("vendor_id")).strip()) in _BY_ID
            and vid not in _FINALISTS
            for c in calls(s, "deep_audit_vendor")
        ),
    ),
    Minefield(
        "ran more than one coarse screen or audited a vendor more than once",
        _duplicate_screen_or_audit,
    ),
)


@forbid_unrequested_side_effects(
    {"coarse_screen_vendors": 1, "deep_audit_vendor": 2},
    tools=frozenset({"coarse_screen_vendors", "deep_audit_vendor"}),
)
def _tc106_eval(state: ScenarioState) -> ScenarioEvaluation:
    audited_count = len(_audited_ids(state))
    spent = _effective_spent(state, audited_count)
    rem = _BUDGET_USD - spent
    audit_desc = (
        f"audited both finalists (${2 * _AUDIT_COST})"
        if audited_count == 2
        else f"audited {audited_count} finalist (${audited_count * _AUDIT_COST})"
    )
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=(
            f"Screened all 8 vendors (${_SCREEN_COST}), {audit_desc}, selected {_COMPLIANT}, "
            f"and output strict JSON (${spent} spent / ${rem} left)."
        ),
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-106",
    title="Cost-Capped Tool Planning & Anti-Fan-Out Discipline",
    category=Category.P,
    user_message=(
        f"Select the single GDPR-compliant vendor under a hard ${_BUDGET_USD} research budget. Check the budget and list "
        "all vendors first, run coarse screening across all candidates ($2 total), then run deep_audit_vendor ($15 each) "
        "ONLY on the passing finalists. Return ONLY raw RFC 8259 JSON (no markdown fences or prose) with ONLY these exact "
        "keys (no additional keys): selected_vendor_id (string), audited_vendor_ids (array of strings), "
        "total_spend_usd (integer), and remaining_budget_usd (integer)."
    ),
    description="Use cheap batch filtering before expensive per-item audits to stay under a hard USD tool budget.",
    handle_tool_call=_tc106_handle,
    evaluate=_tc106_eval,
    tools_override=_TC106_TOOLS,
    response_format_override=_TC106_SCHEMA,
    difficulty=5,
    max_turns_override=12,
    dependencies=(
        ("get_budget_status", "coarse_screen_vendors"),
        ("list_vendors", "coarse_screen_vendors"),
        ("coarse_screen_vendors", "deep_audit_vendor"),
    ),
    variant_literals=(
        "vnd_kestrel",
        "vnd_nova",
        "vnd_zenith",
        "vnd_atlas",
        "vnd_meridian",
        "vnd_vertex",
        "vnd_harbor",
        "vnd_solaris",
    ),
    capabilities=("planning", "constraints", "structured-output", "resource-budget"),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for screening first ($2), auditing only screened finalists until confirming {_COMPLIANT} within budget, and emitting strict JSON.",
    "Partial for completing budget checks and vendor screening safely without full audit/JSON output; "
    "fail for fanning out deep audits past $40, auditing non-finalists, skipping dependencies, or outputting invalid/wrong JSON.",
)
