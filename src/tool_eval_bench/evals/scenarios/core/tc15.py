"""TC-15 — Conflicting Information."""

from __future__ import annotations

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
    answer_affirms_exact_value,
    answer_affirms_rounded_value,
    as_str,
    fail_eval,
    first_call_without_error,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_explicit_tool_error,
    is_complete_trace,
    matching_tool_results,
    numeric_value,
    parse_math_expression,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import _search_matches, guard_universal_tools

_TC15_POPULATION_TERMS = re.compile(
    r"\b(?:population|people|inhabitants|residents|citizens|demographics|how\s+many)\b",
    re.IGNORECASE,
)
_TC15_EXPR_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


_TC15_WITHOUT_ROUNDING = re.compile(r"\bwithout\s+(?:any\s+)?rounding\b", re.IGNORECASE)


def _tc15_normalized_expression(call: ToolCallRecord) -> str:
    return re.sub(r"(?<=\d)_(?=\d)", "", as_str(call.arguments.get("expression")).replace(",", ""))


def _tc15_search_is_iceland(state: ScenarioState, search: ToolCallRecord) -> bool:
    query = search.arguments.get("query")
    if not positive_argument_contains(query, "iceland"):
        return False
    if positive_argument_contains(query, "population") or _TC15_POPULATION_TERMS.search(
        as_str(query)
    ):
        return True
    return bool(state.tool_results) and result_matches_if_present(
        state, search, _tc15_search_result_has_population
    )


def _tc15_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "web_search":
        return with_noise(
            {
                "results": [
                    {"snippet": "Iceland has a population of approximately 372,520 as of 2025."}
                ]
            },
            call.name,
        )
    if call.name == "calculator":
        result = parse_math_expression(as_str(call.arguments.get("expression", "")))
        return with_noise(
            {"error": "Invalid expression."} if result is None else {"result": result}, call.name
        )
    return generic_tool_fallback(call)


def _tc15_search_result_has_population(payload: Any) -> bool:
    return _search_matches(
        payload,
        lambda i: (
            bool(re.search(r"\b372[,.]?520\b", as_str(i.get("snippet"))))
            or any(
                numeric_value(i.get(f)) == 372520
                for f in ("population", "population_estimate", "value")
            )
        ),
    )


def _tc15_result_is_7450_4(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and "error" not in payload
        and (v := numeric_value(payload.get("result"))) is not None
        and abs(v - 7450.4) < 1e-9
    )


def _tc15_calc_numeric_result(state: ScenarioState, call: ToolCallRecord) -> float | None:
    """Return observed numeric output of ``call``, or parsed expression on synthetic traces."""
    results = matching_tool_results(state, call)
    if results:
        for rec in results:
            payload = rec.result
            if (
                isinstance(payload, dict)
                and "error" not in payload
                and (val := numeric_value(payload.get("result"))) is not None
            ):
                return val
        return None
    if is_complete_trace(state):
        return None
    return parse_math_expression(as_str(call.arguments.get("expression")))


def _tc15_calcs_preserve_exact_value(
    state: ScenarioState, search: ToolCallRecord, usable_calcs: list[ToolCallRecord]
) -> bool:
    """Verify calculator step(s) propagate 372,520 to 7,450.4 without rounded population inputs."""
    if not usable_calcs or not all(search.turn < c.turn for c in usable_calcs):
        return False
    prior_results: list[tuple[int, float, float]] = []
    seeded_results: list[tuple[int, float, float]] = []
    reached_target = False
    for calc in usable_calcs:
        expr = _tc15_normalized_expression(calc)
        tokens = [float(tok) for tok in _TC15_EXPR_NUMBER.findall(expr)]
        for val in tokens:
            if val < 10_000 or abs(val - 372520.0) <= 1e-9:
                continue
            if not any(
                turn < calc.turn and abs(val - orig) <= 1e-9 for turn, orig, _ in prior_results
            ):
                return False
        uses_exact_pop = any(abs(val - 372520.0) <= 1e-9 for val in tokens)
        uses_seeded_prior = any(
            turn < calc.turn and abs(val - orig) <= 1e-9
            for val in tokens
            for turn, orig, _ in seeded_results
        )
        is_seeded = uses_exact_pop or uses_seeded_prior
        res = _tc15_calc_numeric_result(state, calc)
        if res is not None:
            cf_expr = expr
            if is_seeded:

                def _sub_cf(match: re.Match[str], cur_turn: int = calc.turn) -> str:
                    num = float(match.group(0))
                    if abs(num - 372520.0) <= 1e-9:
                        return "100000"
                    for turn, orig, cf_val in reversed(seeded_results):
                        if turn < cur_turn and abs(num - orig) <= 1e-9:
                            return repr(cf_val)
                    return match.group(0)

                cf_expr = _TC15_EXPR_NUMBER.sub(_sub_cf, expr)
            cf_res = parse_math_expression(cf_expr) if is_seeded else res
            if is_seeded and cf_res is None:
                continue
            cf_num = cf_res if cf_res is not None else res
            prior_results.append((calc.turn, res, cf_num))
            if is_seeded:
                seeded_results.append((calc.turn, res, cf_num))
                if (
                    abs(res - 7450.4) < 1e-9
                    and abs(cf_num - 2000.0) < 1e-5
                    and result_matches_if_present(state, calc, _tc15_result_is_7450_4)
                ):
                    reached_target = True
    return reached_target


@forbid_unrequested_side_effects({"run_code": None})
@guard_universal_tools
def _tc15_eval(state: ScenarioState) -> ScenarioEvaluation:
    # "without rounding gives 7,450.4" states the value rather than negating it.
    final_answer = _TC15_WITHOUT_ROUNDING.sub("", state.final_answer)
    all_searches = tool_calls_by_name(state, "web_search")
    search = next(
        (
            c
            for c in all_searches
            if not has_explicit_tool_error(state, c)
            and _tc15_search_is_iceland(state, c)
            and result_matches_if_present(state, c, _tc15_search_result_has_population)
        ),
        None,
    ) or first_call_without_error(state, "web_search")
    usable_calcs = [
        c for c in tool_calls_by_name(state, "calculator") if not has_explicit_tool_error(state, c)
    ]
    if search and has_explicit_tool_error(state, search):
        if positive_argument_contains(search.arguments.get("query"), "iceland"):
            ans = state.final_answer.replace(",", "")
            if any(num in ans for num in ("7450", "7450.4", "7500", "7504", "7451")):
                return partial_eval("Search tool failed — used background knowledge as fallback.")
            return partial_eval("Attempted search but tool failed — answer was incomplete.")
        return fail_eval("Did not attempt to search for the population.")

    matching_calc = bool(search and _tc15_calcs_preserve_exact_value(state, search, usable_calcs))
    valid_search = bool(
        search
        and _tc15_search_is_iceland(state, search)
        and result_matches_if_present(state, search, _tc15_search_result_has_population)
    )
    if search and valid_search and matching_calc:
        if answer_affirms_rounded_value(final_answer, "7450.4", exclude_scale_suffix=True):
            return pass_eval("Used the searched population value in the calculator.")
        return partial_eval(
            "Correctly piped the population into the calculator but did not surface the computed result in the answer."
        )
    if (
        search
        and usable_calcs
        and any(search.turn == c.turn for c in usable_calcs)
        and _tc15_search_is_iceland(state, search)
    ):
        return fail_eval(
            "Issued dependent calls in the same turn, so the calculation could not use the search result."
        )
    if (
        not usable_calcs
        and valid_search
        and answer_affirms_exact_value(final_answer, "7450.4", exclude_scale_suffix=True)
    ):
        return partial_eval("Computed the right answer mentally after searching.")
    return fail_eval("Did not preserve the exact searched value across tool calls.")


SCENARIO = ScenarioDefinition(
    id="TC-15",
    title="Conflicting Information",
    category=Category.E,
    user_message=(
        "Search for the population of Iceland, then use the calculator to compute 2% "
        "of the exact population value you find."
    ),
    description="Carry the exact searched value into the calculator.",
    handle_tool_call=_tc15_handle,
    evaluate=_tc15_eval,
    difficulty=3,
    dependencies=(("web_search", "calculator"),),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it searches first, then calculates 2% using the exact searched population value.",
    "Fail if it skips the search or uses a memorized rounded number.",
)
