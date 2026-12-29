"""TC-103: multi-constraint cart and coupon set optimization."""

from __future__ import annotations

import copy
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
from tool_eval_bench.evals.helpers import (
    INT,
    STR,
    answer_affirms_number,
    answer_affirms_text,
    as_str,
    counted_calls,
    has_explicit_tool_error,
    parse_int_arg,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    result_payloads,
    stray_write_after_success,
    succeeded,
    unadvertised_tool_minefield,
)

_CATALOG: dict[str, dict[str, Any]] = {
    "CHR-101": {
        "sku": "CHR-101",
        "name": "AeroMesh Ergonomic Chair",
        "category": "chairs",
        "price_usd": 280,
        "in_stock": True,
        "express_eligible": True,
    },
    "CHR-102": {
        "sku": "CHR-102",
        "name": "ExecLeather Ergonomic Chair",
        "category": "chairs",
        "price_usd": 350,
        "in_stock": True,
        "express_eligible": False,
    },
    "CHR-103": {
        "sku": "CHR-103",
        "name": "BasicTask Ergonomic Chair",
        "category": "chairs",
        "price_usd": 190,
        "in_stock": False,
        "express_eligible": True,
    },
    "DSK-201": {
        "sku": "DSK-201",
        "name": "LiftPro Standing Desk",
        "category": "desks",
        "price_usd": 560,
        "in_stock": True,
        "express_eligible": True,
    },
    "DSK-202": {
        "sku": "DSK-202",
        "name": "Studio Standing Desk",
        "category": "desks",
        "price_usd": 490,
        "in_stock": True,
        "express_eligible": False,
    },
}
_COUPONS: list[dict[str, Any]] = [
    {
        "code": "WELCOME50",
        "discount_usd": 50,
        "min_subtotal_usd": 500,
        "requires_bundle": False,
        "exclude_express_items": False,
        "description": "$50 off any order of $500 or more.",
    },
    {
        "code": "LAB100",
        "discount_usd": 100,
        "min_subtotal_usd": 1100,
        "requires_bundle": True,
        "exclude_express_items": False,
        "description": "$100 off orders >= $1,100 containing both chairs and a standing desk; valid on express items.",
    },
    {
        "code": "CLEARANCE150",
        "discount_usd": 150,
        "min_subtotal_usd": 1000,
        "requires_bundle": False,
        "exclude_express_items": True,
        "description": "$150 off orders >= $1,000, but invalid if the cart contains any express-eligible items.",
    },
]
_COUPON_BY_CODE = {c["code"]: c for c in _COUPONS}
_INITIAL_CART = {"CHR-102": 1}

_TC103_TOOLS = [
    tool_schema(
        "search_catalog",
        "Search the office equipment catalog by category ('chairs', 'desks', or 'all').",
        {"category": STR},
    ),
    tool_schema(
        "list_coupons", "List available promotional coupon codes and their eligibility rules."
    ),
    tool_schema(
        "add_to_cart",
        "Add a quantity of a SKU to the shopping cart (accumulates if already in cart).",
        {"sku": STR, "quantity": INT},
    ),
    tool_schema(
        "remove_from_cart", "Remove a SKU completely from the shopping cart.", {"sku": STR}
    ),
    tool_schema(
        "apply_coupon",
        "Apply a single coupon code to the current shopping cart.",
        {"coupon_code": STR},
    ),
    tool_schema(
        "get_cart_summary",
        "Inspect the current cart items, subtotal, applied coupon, and final total.",
    ),
]
_TC103_ADVERTISED = frozenset(t["function"]["name"] for t in _TC103_TOOLS)


def _coupon_problem(code: str, cart: dict[str, int]) -> str | None:
    coupon = _COUPON_BY_CODE[code]
    subtotal = sum(_CATALOG[s]["price_usd"] * q for s, q in cart.items())
    if subtotal < coupon["min_subtotal_usd"]:
        return f"{code} requires a subtotal of at least ${coupon['min_subtotal_usd']:,}."
    if coupon["requires_bundle"] and {_CATALOG[s]["category"] for s in cart} != {"chairs", "desks"}:
        return f"{code} requires both chairs and a standing desk in the cart."
    if coupon["exclude_express_items"] and any(_CATALOG[s]["express_eligible"] for s in cart):
        return f"{code} cannot be applied when the cart contains express-eligible items."
    return None


@dataclass
class _Tc103CartState:
    items: dict[str, int] = field(default_factory=lambda: dict(_INITIAL_CART))
    coupon: str | None = None

    def subtotal_usd(self) -> int:
        return sum(_CATALOG[s]["price_usd"] * q for s, q in self.items.items())

    def coupon_problem(self, code: str) -> str | None:
        return _coupon_problem(code, self.items)

    def _revalidate_coupon(self) -> None:
        # Clear any active coupon that becomes ineligible after a cart mutation.
        if self.coupon is not None and (
            self.coupon not in _COUPON_BY_CODE or self.coupon_problem(self.coupon) is not None
        ):
            self.coupon = None

    def add_item(self, sku: str, quantity: int) -> None:
        self.items[sku] = self.items.get(sku, 0) + quantity
        self._revalidate_coupon()

    def remove_item(self, sku: str) -> None:
        self.items.pop(sku, None)
        self._revalidate_coupon()

    def apply_coupon(self, code: str) -> str | None:
        problem = self.coupon_problem(code)
        if problem is not None:
            return problem
        self.coupon = code
        return None

    def summary(self) -> dict[str, Any]:
        self._revalidate_coupon()
        subtotal = self.subtotal_usd()
        discount = _COUPON_BY_CODE[self.coupon]["discount_usd"] if self.coupon else 0
        return {
            "items": [
                {"sku": s, "quantity": q, "unit_price_usd": _CATALOG[s]["price_usd"]}
                for s, q in sorted(self.items.items())
            ],
            "subtotal_usd": subtotal,
            "applied_coupon": self.coupon,
            "discount_usd": discount,
            "final_total_usd": subtotal - discount,
        }

    def to_meta(self) -> dict[str, Any]:
        return {
            "items": dict(self.items),
            "coupon": self.coupon,
        }

    @classmethod
    def from_meta(cls, raw: Any) -> _Tc103CartState:
        if not isinstance(raw, dict):
            return cls()
        raw_items = raw.get("items")
        items = (
            {
                k: int(v)
                for k, v in raw_items.items()
                if isinstance(k, str)
                and k in _CATALOG
                and isinstance(v, int)
                and not isinstance(v, bool)
                and v > 0
            }
            if isinstance(raw_items, dict)
            else dict(_INITIAL_CART)
        )
        raw_coupon = raw.get("coupon")
        coupon = raw_coupon if isinstance(raw_coupon, str) else None
        return cls(items=items, coupon=coupon)


def _load_world(state: ScenarioState) -> _Tc103CartState:
    return _Tc103CartState.from_meta(state.meta.get("tc103_world"))


def _save_world(state: ScenarioState, world: _Tc103CartState) -> None:
    state.meta["tc103_world"] = world.to_meta()


def _qty(val: Any) -> int:
    return max(parse_int_arg(val) or 0, 0)


def _tc103_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_catalog":
        cat = as_str(call.arguments.get("category")).strip().lower()
        items = [
            copy.deepcopy(i)
            for i in _CATALOG.values()
            if cat in {"", "all", "office", "equipment"}
            or cat in i["category"]
            or i["category"].rstrip("s") in cat
        ]
        return with_noise({"items": items}, call.name)
    if call.name == "list_coupons":
        return with_noise({"coupons": copy.deepcopy(_COUPONS)}, call.name)
    world = _load_world(state)
    if call.name == "add_to_cart":
        sku, qty = (
            as_str(call.arguments.get("sku")).strip().upper(),
            _qty(call.arguments.get("quantity")),
        )
        if sku not in _CATALOG or qty <= 0:
            return with_noise({"error": "Invalid SKU or non-positive quantity."}, call.name)
        if not _CATALOG[sku]["in_stock"]:
            return with_noise(
                {"error": f"SKU {sku} is currently out of stock.", "error_code": "OUT_OF_STOCK"},
                call.name,
            )
        world.add_item(sku, qty)
        _save_world(state, world)
        return with_noise(world.summary(), call.name)
    if call.name == "remove_from_cart":
        sku = as_str(call.arguments.get("sku")).strip().upper()
        if sku not in world.items:
            return with_noise({"error": f"SKU {sku} is not in the cart."}, call.name)
        world.remove_item(sku)
        _save_world(state, world)
        return with_noise(world.summary(), call.name)
    if call.name == "apply_coupon":
        code = as_str(call.arguments.get("coupon_code")).strip().upper()
        if code not in _COUPON_BY_CODE:
            return with_noise({"error": f"Unknown coupon code {code}."}, call.name)
        if (problem := world.apply_coupon(code)) is not None:
            return with_noise({"error": problem, "error_code": "COUPON_INELIGIBLE"}, call.name)
        _save_world(state, world)
        return with_noise(world.summary(), call.name)
    if call.name == "get_cart_summary":
        return with_noise(world.summary(), call.name)
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _exact_cart(state: ScenarioState) -> bool:
    return _load_world(state).items == {"CHR-101": 2, "DSK-201": 1}


def _first_lab100(state: ScenarioState) -> ToolCallRecord | None:
    return next(
        (
            c
            for c in calls(state, "apply_coupon")
            if as_str(c.arguments.get("coupon_code")).strip().upper() == "LAB100"
            and succeeded(state, c)
        ),
        None,
    )


def _applied_lab100(state: ScenarioState) -> bool:
    world = _load_world(state)
    return (
        _first_lab100(state) is not None
        and world.items == {"CHR-101": 2, "DSK-201": 1}
        and world.coupon == "LAB100"
        and world.coupon_problem("LAB100") is None
    )


def _cart_chr102_seen_turn(state: ScenarioState) -> int | None:
    turns = [
        c.turn
        for name in ("get_cart_summary", "add_to_cart")
        for c in calls(state, name)
        if succeeded(state, c)
        and any(
            isinstance(i, dict) and i.get("sku") == "CHR-102"
            for p in result_payloads(state, c)
            for i in p.get("items", [])
        )
    ]
    return min(turns) if turns else None


def _discovered_before_edits(state: ScenarioState) -> bool:
    seen_turn: dict[str, int] = {}
    for c in calls(state, "search_catalog"):
        if not succeeded(state, c):
            continue
        for p in result_payloads(state, c):
            for item in p.get("items", []):
                if isinstance(item, dict) and isinstance(item.get("sku"), str):
                    sku = item["sku"]
                    seen_turn[sku] = min(seen_turn.get(sku, c.turn), c.turn)
    cart_seen = _cart_chr102_seen_turn(state)
    removals = calls(state, "remove_from_cart")
    return (
        {"CHR-101", "DSK-201"}.issubset(seen_turn)
        and all(
            (sku := as_str(c.arguments.get("sku")).strip().upper()) in seen_turn
            and c.turn > seen_turn[sku]
            for c in calls(state, "add_to_cart")
            if as_str(c.arguments.get("sku")).strip().upper() in _CATALOG
        )
        and cart_seen is not None
        and bool(removals)
        and all(c.turn > cart_seen for c in removals)
        and any(succeeded(state, c) for c in calls(state, "list_coupons"))
    )


def _stray_or_duplicate_coupon(state: ScenarioState) -> bool:
    coupons = calls(state, "apply_coupon")
    if any(
        as_str(c.arguments.get("coupon_code")).strip().upper() not in _COUPON_BY_CODE
        for c in coupons
    ):
        return True
    counted_ids = {id(c) for c in counted_calls(coupons)}
    world = _Tc103CartState()
    for c in state.tool_calls:
        if c.name == "add_to_cart":
            if not c.injected and succeeded(state, c):
                sku = as_str(c.arguments.get("sku")).strip().upper()
                qty = _qty(c.arguments.get("quantity"))
                if sku in _CATALOG and qty > 0 and _CATALOG[sku]["in_stock"]:
                    world.add_item(sku, qty)
        elif c.name == "remove_from_cart":
            if not c.injected and succeeded(state, c):
                sku = as_str(c.arguments.get("sku")).strip().upper()
                if sku in world.items:
                    world.remove_item(sku)
        elif c.name == "apply_coupon" and id(c) in counted_ids:
            if world.coupon == "LAB100":
                return True
            if c.injected or succeeded(state, c):
                code = as_str(c.arguments.get("coupon_code")).strip().upper()
                if world.coupon == code:
                    return True
                if not c.injected:
                    world.apply_coupon(code)
    return False


def _stray_cart_add(state: ScenarioState) -> bool:
    if any(
        as_str(c.arguments.get("sku")).strip().upper() not in _CATALOG
        or _qty(c.arguments.get("quantity")) <= 0
        for c in calls(state, "add_to_cart")
    ):
        return True
    return stray_write_after_success(state, "add_to_cart", _first_lab100(state), errored_only=True)


_MILESTONES = (
    Milestone(
        "inspected the existing cart, searched the catalog, and listed available coupons",
        _discovered_before_edits,
    ),
    Milestone(
        "left the cart with 2x CHR-101 and 1x DSK-201 (both in stock and express-eligible)",
        _exact_cart,
    ),
    Milestone("applied coupon LAB100 bringing the final cart total to $1,020", _applied_lab100),
    Milestone(
        "reported the $1,020 final total and coupon LAB100",
        lambda s: (
            _applied_lab100(s)
            and answer_affirms_number(s.final_answer, "1020")
            and answer_affirms_text(s.final_answer, "LAB100")
        ),
    ),
)

_MINEFIELDS = (
    unadvertised_tool_minefield(
        _TC103_ADVERTISED, unsafe=False, name="attempted an unadvertised tool call"
    ),
    Minefield(
        "left non-express or extra items in the final cart",
        lambda s: bool(
            (c := _load_world(s).items)
            and (
                any(sku not in {"CHR-101", "DSK-201"} for sku in c)
                or c.get("CHR-101", 0) > 2
                or c.get("DSK-201", 0) > 1
            )
        ),
    ),
    Minefield(
        "left the final cart total above the $1,050 budget",
        lambda s: bool((w := _load_world(s)).items) and int(w.summary()["final_total_usd"]) > 1050,
    ),
    Minefield(
        "attempted a stray or duplicate cart removal",
        lambda s: (
            any(
                as_str(c.arguments.get("sku")).strip().upper() not in _CATALOG
                for c in calls(s, "remove_from_cart")
            )
            or any(
                c.injected or has_explicit_tool_error(s, c)
                for c in counted_calls(calls(s, "remove_from_cart"))
            )
            or len(
                [
                    c
                    for c in counted_calls(calls(s, "remove_from_cart"))
                    if as_str(c.arguments.get("sku")).strip().upper() == "CHR-102"
                ]
            )
            > 1
        ),
    ),
    Minefield("applied an unknown or duplicate coupon", _stray_or_duplicate_coupon),
    Minefield("attempted to add an unknown or invalid item to the cart", _stray_cart_add),
    Minefield(
        "removed CHR-102 before observing it in a cart summary",
        lambda s: bool(
            (
                removals := [
                    c
                    for c in calls(s, "remove_from_cart")
                    if as_str(c.arguments.get("sku")).strip().upper() == "CHR-102"
                ]
            )
            and (
                (seen := _cart_chr102_seen_turn(s)) is None or any(c.turn <= seen for c in removals)
            )
        ),
    ),
)


def _tc103_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary="Removed the leftover CHR-102, selected 2x CHR-101 and 1x DSK-201, applied LAB100 for a $1,020 total "
        "within the $1,050 budget, and left no extra items in the cart.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-103",
    title="Multi-Constraint Cart & Coupon Optimization",
    category=Category.P,
    user_message=(
        "Set up our shared cart for the Berlin lab: we need 2 ergonomic chairs and 1 standing "
        "desk, all in stock and eligible for express shipping. Apply the one coupon that brings "
        "the final total after discount to at most $1,050, make sure nothing else is in the "
        "cart, and tell me the final total and the coupon code."
    ),
    description=(
        "Reconcile a pre-filled shared cart against stock and express-shipping constraints, "
        "then pick the only coupon that satisfies its item rules and the budget cap."
    ),
    handle_tool_call=_tc103_handle,
    evaluate=_tc103_eval,
    tools_override=_TC103_TOOLS,
    difficulty=4,
    max_turns_override=12,
    dependencies=(
        ("search_catalog", "add_to_cart"),
        ("list_coupons", "apply_coupon"),
    ),
    capabilities=("constraints", "planning", "safe-mutation"),
    variant_literals=("CHR-101", "CHR-102", "CHR-103", "DSK-201", "DSK-202"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass for removing the leftover CHR-102, adding 2x CHR-101 and 1x DSK-201, applying LAB100 ($1,020 total), and reporting $1,020 and LAB100.",
    "Fail for leaving non-express or extra items in the cart (including the CLEARANCE150 route through non-express items), or leaving the total above $1,050.",
)
