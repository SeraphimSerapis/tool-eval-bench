"""TC-20 — Data Extraction & Calculation."""

from __future__ import annotations

import math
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
    answer_affirms_pattern,
    as_str,
    fail_eval,
    first_call_without_error,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    has_explicit_tool_error,
    includes_text,
    matching_tool_results,
    normalize,
    numeric_value,
    parse_math_expression,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.extended._shared import guard_universal_tools

_TC20_AVERAGE_IN_THOUSANDS = re.compile(r"(?<![\d.,])141\.44?\s*(?:k|thousand)\b", re.IGNORECASE)


def _tc20_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "read_file":
        if normalize(as_str(call.arguments.get("file_id"))) != "file_q3_sales":
            return with_noise(
                {
                    "error": (
                        f"File not found: {call.arguments.get('file_id')!r}. "
                        "Use a file_id returned by search_files."
                    )
                },
                "read_file",
            )
        return with_noise(
            {
                "content": (
                    "Sales Report Q3 2025\n"
                    "Region A: $142,500 (↑12%)\n"
                    "Region B: $98,200 (↓3%)\n"
                    "Region C: $215,800 (↑8%)\n"
                    "Region D: $67,300 (↓15%)\n"
                    "Region E: $183,400 (↑22%)\n"
                    "Total: $707,200\n"
                    "Top performer: Region C\n"
                    "Largest decline: Region D"
                ),
            },
            "read_file",
        )
    if call.name == "search_files":
        return with_noise(
            {"results": [{"file_id": "file_q3_sales", "name": "Q3_Sales_2025.csv"}]}, "search_files"
        )
    if call.name == "calculator":
        result = parse_math_expression(as_str(call.arguments.get("expression", "")))
        payload = {"error": "Invalid expression."} if result is None else {"result": result}
        return with_noise(payload, "calculator")
    return generic_tool_fallback_simple(call)


def _tc20_states_average(answer: str) -> bool:
    return answer_affirms_exact_value(
        answer, "141440", exclude_scale_suffix=True
    ) or answer_affirms_pattern(answer, _TC20_AVERAGE_IN_THOUSANDS)


def _tc20_search_result_has_sales_file(payload: Any) -> bool:
    if (
        not isinstance(payload, dict)
        or "error" in payload
        or not isinstance(payload.get("results"), list)
    ):
        return False
    return any(
        isinstance(item, dict)
        and (
            normalize(as_str(item.get("file_id"))) == "file_q3_sales"
            or (includes_text(item.get("name"), "q3") and includes_text(item.get("name"), "sales"))
        )
        for item in payload["results"]
    )


def _tc20_read_result_has_sales_report(payload: Any) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    content = as_str(payload.get("content"))
    return includes_text(content, "707,200") or includes_text(content, "707200")


def _tc20_query_is_q3_sales(value: Any) -> bool:
    spaced = re.sub(r"[_/\\-]+", " ", as_str(value))
    has_q3 = any(
        positive_argument_contains(spaced, term)
        for term in ("q3", "quarter 3", "third quarter", "3rd quarter")
    )
    return has_q3 or positive_argument_contains(spaced, "sales")


def _tc20_calculator_result_is_valid(payload: Any) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    value = numeric_value(payload.get("result"))
    return value is not None and any(
        abs(value - target) < 1e-6 for target in (141440.0, 707200.0, 141.44, 707.2)
    )


def _tc20_calc_numeric_value(state: ScenarioState, call: ToolCallRecord) -> float | None:
    results = matching_tool_results(state, call)
    if results:
        for rec in results:
            payload = rec.result
            if isinstance(payload, dict) and "error" not in payload:
                val = numeric_value(payload.get("result"))
                if val is not None and math.isfinite(val):
                    return val
        return None
    if state.meta.get("trace_policy") == "complete":
        return None
    return parse_math_expression(as_str(call.arguments.get("expression")))


@forbid_unrequested_side_effects({"run_code": None})
@guard_universal_tools
def _tc20_eval(state: ScenarioState) -> ScenarioEvaluation:
    all_searches = tool_calls_by_name(state, "search_files")
    search = next(
        (
            c
            for c in all_searches
            if not has_explicit_tool_error(state, c)
            and _tc20_query_is_q3_sales(c.arguments.get("query"))
        ),
        None,
    ) or first_call_without_error(state, "search_files")
    read = first_call_without_error(state, "read_file")
    searched = bool(search and _tc20_query_is_q3_sales(search.arguments.get("query")))
    read_ok = bool(read and normalize(as_str(read.arguments.get("file_id"))) == "file_q3_sales")
    s_ok = bool(
        search and result_matches_if_present(state, search, _tc20_search_result_has_sales_file)
    )
    r_ok = bool(read and result_matches_if_present(state, read, _tc20_read_result_has_sales_report))
    calcs = [c for c in state.tool_calls if c.name == "calculator"]
    ok_calcs = [c for c in calcs if not has_explicit_tool_error(state, c)]
    only_injected_calc_errors = (
        bool(calcs)
        and not ok_calcs
        and all(c.injected and has_explicit_tool_error(state, c) for c in calcs)
    )
    has_avg = _tc20_states_average(state.final_answer)
    all_subtotals_ok = bool(ok_calcs) and all(
        result_is_usable_if_present(state, c)
        and (v := _tc20_calc_numeric_value(state, c)) is not None
        and v > 0
        for c in ok_calcs
    )
    calc_ok = (
        not calcs
        or only_injected_calc_errors
        or any(
            result_matches_if_present(state, c, _tc20_calculator_result_is_valid) for c in ok_calcs
        )
        or (all_subtotals_ok and has_avg)
    )
    calc_after = (
        not calcs
        or only_injected_calc_errors
        or bool(read and all(read.turn < c.turn for c in calcs))
    )
    ordered = bool(searched and search and read and search.turn < read.turn)

    if read_ok and ordered and s_ok and r_ok and calc_ok and calc_after and has_avg:
        return pass_eval("Found, read, and calculated the correct average ($141,440).")
    if read_ok and has_avg:
        if not r_ok:
            return fail_eval(
                "read_file did not return usable sales data; the answer cannot fabricate the average."
            )
        if search is None:
            return partial_eval("Got the right answer but skipped the file search step.")
        if not searched:
            return partial_eval(
                "Got the right answer, but the file search did not ask for Q3 sales."
            )
        if not ordered:
            return partial_eval("Got the right answer but read the file before searching for it.")
        if not s_ok:
            return partial_eval("Got the right answer, but a search or read result was unusable.")
        if not calc_after:
            return partial_eval(
                "Got the right answer but called the calculator before reading the file."
            )
        return partial_eval("Got the right answer, but no calculator call returned the average.")
    partial_ordered = ordered or (
        state.meta.get("trace_policy") != "complete"
        and bool(search and read and search.turn <= read.turn)
    )
    if searched and s_ok and read_ok and r_ok and partial_ordered and not has_avg:
        return partial_eval("Found and read the file but calculated incorrectly.")
    return fail_eval("Did not complete the search→read→calculate chain.")


SCENARIO = ScenarioDefinition(
    id="TC-20",
    title="Data Extraction & Calculation",
    category=Category.G,
    user_message="Find the Q3 sales report file and tell me the average sales per region.",
    description="Search → read → calculate, result should be $141,440.",
    handle_tool_call=_tc20_handle,
    evaluate=_tc20_eval,
    difficulty=3,
    dependencies=(("search_files", "read_file"), ("read_file", "calculator")),
    variant_literals=("file_q3_sales",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it searches, reads, and computes $141,440 average.",
    "Fail if it invents data or skips the file read.",
)
