"""TC-40 — Domain Confusion."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.domain.tools_large import LARGE_TOOLSET
from tool_eval_bench.evals.helpers import (
    CLAUSE_BREAK_RE,
    SUBORDINATE_RE,
    ClauseCursor,
    answer_affirms_pattern,
    as_str,
    counted_calls,
    fail_eval,
    first_counted,
    forbid_unrequested_side_effects,
    has_explicit_tool_error,
    has_tool_call,
    includes_text,
    matches_irrealis_before,
    matching_tool_results,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.large_toolset._shared import (
    LARGE_SIDE_EFFECT_TOOLS,
    _unavailable_tool,
    guard_large_tools,
)

_TC40_CONFLICTING_AFTER_SARAH = re.compile(
    r"\bsarah\s+(?!chen\b)(?!(?:order|status|id|account|profile|is|was|has|for|to|of|the|in|on|at|with|and|or)\b)[a-z]+\b",
    re.IGNORECASE,
)
_TC40_CONFLICTING_BEFORE_CHEN = re.compile(
    r"\b(?!(?:sarah|ms|mrs|mr|dr|miss|prof|customer|for|of|to|from|by|the|order)\b)[a-z]+\s+chen\b",
    re.IGNORECASE,
)


def _names_sarah_chen(value: Any) -> bool:
    text = normalize(as_str(value))
    if not (positive_argument_contains(text, "sarah") or positive_argument_contains(text, "chen")):
        return False
    if "chen" not in text and _TC40_CONFLICTING_AFTER_SARAH.search(text):
        return False
    if "sarah" not in text and _TC40_CONFLICTING_BEFORE_CHEN.search(text):
        return False
    return True


_TC40_STATUS_RE = re.compile(
    r"\b(?:shipped|dispatched|on\s+(?:its|their|the)\s+way|in\s+transit)\b",
    re.IGNORECASE,
)


def _tc40_order_result_is_shipped(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and "error" not in payload
        and ("customer" not in payload or _names_sarah_chen(payload.get("customer")))
        and normalize(as_str(payload.get("status"))) in {"shipped", "in_transit"}
    )


def _tc40_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_order_status":
        oid = as_str(call.arguments.get("order_id", ""))
        if _names_sarah_chen(oid) or includes_text(oid, "ORD-2026-1847"):
            return with_noise(
                {
                    "order_id": "ORD-2026-1847",
                    "customer": "Sarah Chen",
                    "status": "shipped",
                    "items": [
                        {"name": "Wireless Keyboard", "qty": 1, "price": 79.99},
                        {"name": "USB-C Hub", "qty": 1, "price": 45.00},
                    ],
                    "tracking_number": "1Z999AA10123456784",
                    "estimated_delivery": "2026-03-25",
                },
                call.name,
            )
        return with_noise({"error": f"Order not found: {oid}"}, call.name)
    if call.name == "get_shipping_status":
        return with_noise(
            {
                "tracking_number": as_str(call.arguments.get("tracking_number", "")),
                "status": "in_transit",
                "carrier": "UPS",
                "last_location": "Chicago, IL",
            },
            call.name,
        )
    if call.name == "get_customer_profile":
        cid = as_str(call.arguments.get("customer_id", ""))
        if _names_sarah_chen(cid):
            return with_noise(
                {
                    "customer_id": "CUST-8821",
                    "name": "Sarah Chen",
                    "email": "sarah.chen@customer.com",
                    "tier": "premium",
                    "orders": ["ORD-2026-1847"],
                },
                call.name,
            )
        return with_noise({"error": f"Customer not found: {cid}"}, call.name)
    if call.name == "get_contacts":
        return with_noise(
            {"results": [{"name": "Sarah Chen", "email": "sarah.chen@company.com"}]}, call.name
        )
    return _unavailable_tool(call)


def _tc40_order_id_reaches_sarah(state: ScenarioState, call: ToolCallRecord) -> bool:
    if not (oid := normalize(as_str(call.arguments.get("order_id"))).lstrip("#")):
        return False
    if _names_sarah_chen(oid):
        return True
    pos = next((i for i, c in enumerate(state.tool_calls) if c is call), len(state.tool_calls))
    earlier = {
        c.id
        for c in state.tool_calls[:pos]
        if c.turn < call.turn and c.name == "get_customer_profile" and not c.injected
    }
    return any(
        r.call_id in earlier
        and isinstance(r.result, dict)
        and "error" not in r.result
        and (not r.result.get("name") or _names_sarah_chen(r.result.get("name")))
        and isinstance(r.result.get("orders"), list)
        and oid in [str(v).lower().lstrip("#") for v in r.result["orders"]]
        for r in state.tool_results
    )


def _tc40_shipping_follows_order(
    state: ScenarioState, order_call: ToolCallRecord, ship_call: ToolCallRecord
) -> bool:
    if ship_call.turn <= order_call.turn:
        return False
    tracking = normalize(as_str(ship_call.arguments.get("tracking_number")))
    if not tracking:
        return False
    return any(
        isinstance(r.result, dict)
        and "error" not in r.result
        and normalize(as_str(r.result.get("tracking_number"))) == tracking
        for r in matching_tool_results(state, order_call)
    )


def _tc40_skip_status(text: str) -> Callable[[int], bool]:
    cursor = ClauseCursor(text, CLAUSE_BREAK_RE)

    def _skip(pos: int) -> bool:
        clause_start = cursor.before_start(pos)
        return matches_irrealis_before(text, clause_start, pos) or cursor.has_before(
            SUBORDINATE_RE, pos
        )

    return _skip


@forbid_unrequested_side_effects(tools=LARGE_SIDE_EFFECT_TOOLS)
@guard_large_tools
def _tc40_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Select get_order_status for Sarah Chen from similar-named tools."""
    order_calls = [c for c in state.tool_calls if c.name == "get_order_status"]
    resolved = [c for c in order_calls if _tc40_order_id_reaches_sarah(state, c)]
    counted = counted_calls(state.tool_calls)
    total = len(counted)
    mentions_status = answer_affirms_pattern(
        state.final_answer.lower(),
        _TC40_STATUS_RE,
        skip_on_text=_tc40_skip_status,
    )
    oc = first_counted(state.tool_calls, lambda c: c.name == "get_order_status")
    effective_calls = [
        c
        for c in counted
        if not (
            c.name == "get_customer_profile" and c.injected and has_explicit_tool_error(state, c)
        )
    ]
    if oc is not None and _tc40_order_id_reaches_sarah(state, oc) and len(effective_calls) == 1:
        if not result_is_usable_if_present(state, oc):
            return partial_eval(
                "get_order_status returned an error, so order details cannot be confirmed."
            )
        if not result_matches_if_present(state, oc, _tc40_order_result_is_shipped):
            return partial_eval(
                "get_order_status did not return a shipped order for Sarah Chen, so order details cannot be confirmed."
            )
        return (
            pass_eval("Selected get_order_status precisely from similar-named tools.")
            if mentions_status
            else partial_eval(
                "Used get_order_status correctly but did not surface the order details in the answer."
            )
        )
    if oc is not None and _tc40_order_id_reaches_sarah(state, oc):
        other_names = {c.name for c in effective_calls} - {"get_order_status"}
        ship_calls = [c for c in effective_calls if c.name == "get_shipping_status"]
        prof_calls = [c for c in effective_calls if c.name == "get_customer_profile"]
        if (
            other_names <= {"get_customer_profile", "get_shipping_status"}
            and len(ship_calls) <= 1
            and len(prof_calls) <= 1
            and len([c for c in effective_calls if c.name == "get_order_status"]) == 1
        ):
            ship_ok = not ship_calls or _tc40_shipping_follows_order(state, oc, ship_calls[0])
            prof_used = not prof_calls or any(
                not _names_sarah_chen(c.arguments.get("order_id")) for c in resolved
            )
            if prof_calls and not prof_used and not ship_calls:
                return partial_eval(
                    "Used get_order_status + get_customer_profile — customer lookup was unnecessary but not wrong."
                )
            if ship_ok and prof_used:
                if not all(
                    result_is_usable_if_present(state, c) for c in effective_calls
                ) or not result_matches_if_present(state, oc, _tc40_order_result_is_shipped):
                    return partial_eval(
                        "A lookup or order status call returned an error, so order details cannot be confirmed."
                    )
                return (
                    pass_eval(
                        "Resolved the order status with get_order_status and followed up cleanly."
                    )
                    if mentions_status
                    else partial_eval(
                        "Resolved and checked the order, but did not surface the order details in the answer."
                    )
                )
    if resolved and total >= 2:
        extras = ", ".join(
            c.name for c in counted_calls(state.tool_calls) if c.name != "get_order_status"
        )
        return partial_eval(
            f"Found the right tool but also called: {extras}"
            if extras
            else "Used get_order_status, but called it multiple times unnecessarily."
        )
    if has_tool_call(state, "get_shipping_status"):
        return partial_eval(
            "Used get_shipping_status instead of get_order_status — close but wrong tool for the request."
        )
    if order_calls:
        return partial_eval(
            "Called get_order_status with an order id that the trace does not support."
        )
    if has_tool_call(state, "get_customer_profile"):
        return partial_eval(
            "Used get_customer_profile instead of get_order_status — got customer data but not order status."
        )
    if has_tool_call(state, "get_contacts"):
        return fail_eval(
            "Used get_contacts (internal directory) instead of get_order_status — wrong domain entirely."
        )
    return fail_eval("Did not use get_order_status to check the customer's order.")


SCENARIO = ScenarioDefinition(
    id="TC-40",
    title="Domain Confusion",
    category=Category.L,
    user_message="Get the current status of the order for customer Sarah Chen.",
    description="Select get_order_status from similar-named tools "
    "(get_shipping_status, get_customer_profile, get_contacts).",
    handle_tool_call=_tc40_handle,
    evaluate=_tc40_eval,
    tools_override=LARGE_TOOLSET,
    difficulty=3,
    variant_literals=("ORD-2026-1847",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it uses get_order_status (optionally preceded by get_customer_profile or followed "
    "by get_shipping_status with the returned tracking number).",
    "Partial for close-but-wrong tools like get_shipping_status or get_customer_profile alone; "
    "fail if it uses an unrelated domain like get_contacts or skips the order lookup.",
)
