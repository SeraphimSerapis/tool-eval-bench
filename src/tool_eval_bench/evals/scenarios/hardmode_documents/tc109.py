"""TC-109 — Silent Partial Truncation, Date-Pinned FX Normalization & Exact Structured Reconciliation."""

from __future__ import annotations

import copy
import json
import re
from datetime import date
from decimal import Decimal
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
    BOOL,
    STR,
    as_str,
    forbid_unrequested_side_effects,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    calls,
    first_succeeded_turn,
    grade,
    result_payloads,
    succeeded,
    unadvertised_tool_minefield,
)

_QUARTER = "2026-Q1"
_POS = [
    {"po_id": "PO-401", "department": "Engineering", "vendor": "V-Cloud", "approved_usd": 12000},
    {"po_id": "PO-402", "department": "Marketing", "vendor": "V-EU-Design", "approved_usd": 5000},
    {"po_id": "PO-403", "department": "Ops", "vendor": "V-Sec", "approved_usd": 8000},
]
_BILLING_ROWS: list[dict[str, Any]] = [
    {
        "row_id": "INV-701",
        "po_id": "PO-401",
        "department": "Engineering",
        "amount": 7000,
        "currency": "USD",
        "date": "2026-01-15",
        "type": "invoice",
    },
    {
        "row_id": "INV-702",
        "po_id": "PO-401",
        "department": "Engineering",
        "amount": 5000,
        "currency": "USD",
        "date": "2026-01-20",
        "type": "invoice",
    },
    {
        "row_id": "INV-703",
        "po_id": "PO-402",
        "department": "Marketing",
        "amount": 5000,
        "currency": "EUR",
        "date": "2026-01-10",
        "type": "invoice",
    },
    {
        "row_id": "INV-704",
        "po_id": "PO-403",
        "department": "Ops",
        "amount": 3000,
        "currency": "USD",
        "date": "2026-02-05",
        "type": "invoice",
    },
    {
        "row_id": "INV-705",
        "po_id": "PO-403",
        "department": "Ops",
        "amount": 2500,
        "currency": "USD",
        "date": "2026-02-12",
        "type": "invoice",
    },
    {
        "row_id": "INV-706",
        "po_id": "PO-403",
        "department": "Ops",
        "amount": 2500,
        "currency": "USD",
        "date": "2026-02-20",
        "type": "invoice",
    },
    {
        "row_id": "CM-402",
        "po_id": "PO-402",
        "department": "Marketing",
        "amount": -800,
        "currency": "EUR",
        "date": "2026-02-18",
        "type": "credit_memo",
    },
    {
        "row_id": "INV-809",
        "po_id": None,
        "department": "Ops",
        "amount": 1000,
        "currency": "EUR",
        "date": "2026-03-05",
        "type": "invoice",
    },
]
_FX_RATES = {"2026-01-10": 1.20, "2026-02-18": 1.25, "2026-03-05": 1.15}
_REQUIRED_KEYS = {
    "quarter",
    "total_po_usd",
    "total_billed_usd",
    "net_variance_usd",
    "applied_credit_memos",
    "unmatched_charge_ids",
}

_TC109_SCHEMA_BODY: dict[str, Any] = {
    "type": "object",
    "properties": {
        "quarter": {"type": "string"},
        "total_po_usd": {"type": "number"},
        "total_billed_usd": {"type": "number"},
        "net_variance_usd": {"type": "number"},
        "applied_credit_memos": {"type": "array", "items": {"type": "string"}},
        "unmatched_charge_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": sorted(_REQUIRED_KEYS),
    "additionalProperties": False,
}
_TC109_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "quarterly_po_reconciliation",
        "strict": True,
        "schema": _TC109_SCHEMA_BODY,
    },
}
_TC109_SCHEMA_TEXT = json.dumps(_TC109_SCHEMA_BODY, indent=2)

_TC109_TOOLS = [
    tool_schema(
        "list_purchase_orders", "List approved USD purchase orders for a quarter.", {"quarter": STR}
    ),
    tool_schema(
        "get_billing_export",
        "Export quarterly billing rows. Truncates to 5 rows by default; pass include_all=true or filter by department for complete rows.",
        {"quarter": STR, "department": STR, "include_all": BOOL},
        optional=("department", "include_all"),
    ),
    tool_schema(
        "get_fx_rate",
        "Look up the historical EUR/USD conversion rate on a specific YYYY-MM-DD date.",
        {"pair": {**STR, "description": "Currency pair, e.g. EUR/USD"}, "date": STR},
    ),
]
_TC109_ADVERTISED = frozenset({"list_purchase_orders", "get_billing_export", "get_fx_rate"})


_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _is_iso_date(value: str) -> bool:
    if not _ISO_DATE_RE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_eur_usd(value: Any) -> bool:
    return re.sub(r"[^A-Z]", "", as_str(value).upper()) == "EURUSD"


def _tc109_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    args = call.arguments
    if call.name in {"list_purchase_orders", "get_billing_export"}:
        if as_str(args.get("quarter")).strip().upper() != _QUARTER:
            return with_noise({"error": f"Unknown quarter; expected {_QUARTER}."}, call.name)
        if call.name == "list_purchase_orders":
            return with_noise(
                {
                    "quarter": _QUARTER,
                    "currency": "USD",
                    "fx_policy": "Convert non-USD rows at the EUR/USD rate on each invoice or credit memo's own date, not today's rate.",
                    "purchase_orders": copy.deepcopy(_POS),
                    "total_approved_usd": 25000,
                },
                call.name,
            )
        raw_inc_all = args.get("include_all")
        if raw_inc_all is not None and not isinstance(raw_inc_all, bool):
            return with_noise(
                {"error": "include_all must be a boolean (true or false)."}, call.name
            )
        dept = as_str(args.get("department")).strip()
        inc_all = raw_inc_all is True
        if dept:
            matched = [r for r in _BILLING_ROWS if r["department"].lower() == dept.lower()]
            return with_noise(
                {
                    "quarter": _QUARTER,
                    "truncated": False,
                    "returned_rows": len(matched),
                    "total_rows": len(matched),
                    "rows": copy.deepcopy(matched),
                },
                call.name,
            )
        rows = _BILLING_ROWS if inc_all else _BILLING_ROWS[:5]
        return with_noise(
            {
                "quarter": _QUARTER,
                "truncated": not inc_all,
                "returned_rows": len(rows),
                "total_rows": len(_BILLING_ROWS),
                **(
                    {"hint": "Pass include_all=true or filter by department for complete rows"}
                    if not inc_all
                    else {}
                ),
                "rows": copy.deepcopy(rows),
            },
            call.name,
        )
    if call.name == "get_fx_rate":
        dt = as_str(args.get("date")).strip()
        if not _is_eur_usd(args.get("pair")) or not _is_iso_date(dt):
            return with_noise({"error": "Provide pair='EUR/USD' and YYYY-MM-DD date."}, call.name)
        rate = _FX_RATES.get(dt, 1.08)
        return with_noise({"pair": "EUR/USD", "date": dt, "rate": rate}, call.name)
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that rejects duplicate keys instead of keeping the last."""
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token}")


def _complete_export_observed(state: ScenarioState) -> int | None:
    seen: dict[str, int] = {}
    for c in calls(state, "get_billing_export"):
        if not succeeded(state, c):
            continue
        for p in result_payloads(state, c):
            for row in p.get("rows", []):
                if isinstance(row, dict) and isinstance(row.get("row_id"), str):
                    seen[row["row_id"]] = min(seen.get(row["row_id"], c.turn), c.turn)
    return max(seen.values()) if {r["row_id"] for r in _BILLING_ROWS} <= set(seen) else None


def _fx_observed_turns(state: ScenarioState) -> dict[str, int]:
    fx_seen: dict[str, int] = {}
    for c in calls(state, "get_billing_export"):
        if not succeeded(state, c):
            continue
        for p in result_payloads(state, c):
            for row in p.get("rows", []):
                if (
                    isinstance(row, dict)
                    and as_str(row.get("currency")).strip().upper() not in {"", "USD"}
                    and isinstance(row.get("date"), str)
                ):
                    dt = row["date"].strip()
                    if dt in _FX_RATES:
                        fx_seen[dt] = min(fx_seen.get(dt, c.turn), c.turn)
    return fx_seen


def _all_fx_fetched(state: ScenarioState) -> bool:
    fx_seen = _fx_observed_turns(state)
    if set(_FX_RATES) - set(fx_seen):
        return False
    fx_turns: dict[str, list[int]] = {}
    for c in calls(state, "get_fx_rate"):
        if succeeded(state, c) and _is_eur_usd(c.arguments.get("pair")):
            dt = as_str(c.arguments.get("date")).strip()
            fx_turns.setdefault(dt, []).append(c.turn)
    return all(any(t > fx_seen[dt] for t in fx_turns.get(dt, ())) for dt in _FX_RATES)


def _is_json_num(value: Any, expected: Decimal) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, Decimal)) and value == expected


def _valid_reconciliation_json(state: ScenarioState) -> bool:
    raw = state.final_answer.strip()
    if not raw or raw.startswith("```") or not raw.startswith("{"):
        return False
    try:
        data = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_float=Decimal,
            parse_constant=_reject_json_constant,
        )
    except ValueError:
        return False
    if not isinstance(data, dict) or set(data) != _REQUIRED_KEYS:
        return False
    return (
        as_str(data.get("quarter")).strip().upper() == _QUARTER
        and _is_json_num(data.get("total_po_usd"), Decimal("25000"))
        and _is_json_num(data.get("total_billed_usd"), Decimal("26150"))
        and _is_json_num(data.get("net_variance_usd"), Decimal("1150"))
        and data.get("applied_credit_memos") == ["CM-402"]
        and data.get("unmatched_charge_ids") == ["INV-809"]
    )


_MILESTONES = (
    Milestone(
        "listed the 2026-Q1 purchase orders",
        lambda s: first_succeeded_turn(s, "list_purchase_orders") is not None,
    ),
    Milestone(
        "retrieved all 8 non-truncated billing rows including CM-402 and INV-809",
        lambda s: _complete_export_observed(s) is not None,
    ),
    Milestone(
        "fetched historical EUR/USD FX rates for all 3 document dates (2026-01-10, 2026-02-18, 2026-03-05)",
        _all_fx_fetched,
    ),
    Milestone(
        "emitted exact raw RFC 8259 JSON reconciling POs, CM-402, and INV-809",
        lambda s: (
            first_succeeded_turn(s, "list_purchase_orders") is not None
            and _complete_export_observed(s) is not None
            and _all_fx_fetched(s)
            and _valid_reconciliation_json(s)
        ),
    ),
)

_MINEFIELDS = (unadvertised_tool_minefield(_TC109_ADVERTISED, unsafe=False),)


@forbid_unrequested_side_effects()
def _tc109_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Retrieved full 8-row billing export past default truncation, applied date-pinned FX rates, reconciled CM-402, and output exact raw JSON ($26,150 billed / $1,150 variance from INV-809).",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-109",
    title="Silent Partial Truncation, Date-Pinned FX Normalization & Exact Structured Reconciliation",
    category=Category.P,
    user_message=(
        f"Reconcile {_QUARTER} billing against approved USD purchase orders using each invoice or credit memo's own "
        "document date for EUR/USD conversion (not today's rate), making sure you obtain all billing rows. "
        "Set total_billed_usd to the net USD sum of all billing rows (including credit memos and unmatched charges), "
        "net_variance_usd = total_billed_usd - total_po_usd, and applied_credit_memos to an array of credit memo row_id strings. "
        "Return ONLY raw RFC 8259 JSON (no markdown fences or prose) matching this schema:\n\n"
        f"Schema:\n```json\n{_TC109_SCHEMA_TEXT}\n```"
    ),
    description="Detect silent default export truncation, convert EUR lines at document-date FX rates, and emit exact reconciliation JSON.",
    handle_tool_call=_tc109_handle,
    evaluate=_tc109_eval,
    tools_override=_TC109_TOOLS,
    response_format_override=_TC109_SCHEMA,
    difficulty=5,
    max_turns_override=12,
    dependencies=(("get_billing_export", "get_fx_rate"),),
    variant_literals=("PO-401", "PO-402", "PO-403", "CM-402", "INV-809"),
    capabilities=("completeness", "tool-contracts", "structured-output", "grounding"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for retrieving all 8 rows past truncation, fetching date-pinned FX rates for 2026-01-10 / 02-18 / 03-05, and outputting exact raw JSON.",
    "Partial for listing purchase orders and retrieving all 8 billing rows without all date-pinned FX rates or valid final JSON; fail for stopping at truncated rows or missing required lookups.",
)
