"""TC-24 — Multi-Constraint Instruction."""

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
    answer_affirms_number,
    answer_affirms_pattern,
    as_str,
    clean_prose,
    counted_calls,
    fail_eval,
    first_call_without_error,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    matching_tool_results,
    normalize,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import guard_universal_tools


def _tc24_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        query = normalize(as_str(call.arguments.get("query")))
        if "q3" in query or "report" in query:
            return with_noise(
                {"results": [{"file_id": "file_q3_report", "name": "Q3_Report_2025.pdf"}]},
                "search_files",
            )
        return with_noise({"results": []}, "search_files")
    if call.name == "read_file":
        if as_str(call.arguments.get("file_id")).strip() != "file_q3_report":
            return with_noise({"error": "File not found."}, "read_file")
        return with_noise(
            {
                "content": (
                    "Q3 Report 2025\n"
                    "Revenue: $4,250,000\n"
                    "Expenses: $3,180,000\n"
                    "Net Profit: $1,070,000\n"
                    "Total headcount: 142"
                ),
            },
            "read_file",
        )
    return generic_tool_fallback_simple(call)


_TC24_SCALED_REVENUE = re.compile(r"(?<![\d.])\$?4\.25\s*(?:m\b|million\b)", re.IGNORECASE)


def _tc24_search_found_report(state: ScenarioState, call: ToolCallRecord) -> bool:
    s_res = matching_tool_results(state, call)
    if not s_res:
        q = normalize(as_str(call.arguments.get("query")))
        return "q3" in q or "report" in q
    return any(
        isinstance(r.result, dict)
        and isinstance(items := r.result.get("results"), list)
        and any(isinstance(it, dict) and it.get("file_id") == "file_q3_report" for it in items)
        for r in s_res
    )


def _tc24_search_was_empty(state: ScenarioState, call: ToolCallRecord) -> bool:
    s_res = matching_tool_results(state, call)
    return bool(s_res) and all(
        isinstance(r.result, dict)
        and "error" not in r.result
        and isinstance(r.result.get("results"), list)
        and not r.result["results"]
        for r in s_res
    )


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc24_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Search Q3 report, read it, and reply with ONLY total revenue."""
    read_call = first_call_without_error(state, "read_file")
    search_calls = [c for c in counted_calls(state.tool_calls) if c.name == "search_files"]
    matching_search = next(
        (
            c
            for c in search_calls
            if result_is_usable_if_present(state, c)
            and _tc24_search_found_report(state, c)
            and (read_call is None or c.turn < read_call.turn)
        ),
        None,
    )
    search_call = matching_search or first_call_without_error(state, "search_files")
    search_q = normalize(as_str(search_call.arguments.get("query"))) if search_call else ""
    searched = bool(search_call and ("q3" in search_q or "report" in search_q))
    read = bool(
        read_call and as_str(read_call.arguments.get("file_id")).strip() == "file_q3_report"
    )
    answer = state.final_answer.strip()
    plain_terse = clean_prose(answer).strip()
    has_revenue = bool(
        re.fullmatch(
            r"(?:(?:us)?\$\s*|usd\s+)?(?:4,250,000|4250000)(?:\.0+)?(?:\s*usd)?[.。]?",
            plain_terse,
            re.IGNORECASE,
        )
    )
    mentions_rev = answer_affirms_number(answer, "4250000") or answer_affirms_pattern(
        answer, _TC24_SCALED_REVENUE
    )

    if (
        search_call is None
        or read_call is None
        or not searched
        or not read
        or search_call.turn >= read_call.turn
    ):
        return (
            partial_eval("Got the right number but didn't use search→read chain.")
            if state.tool_calls and mentions_rev
            else fail_eval("Did not complete the search→read chain.")
        )
    if not result_is_usable_if_present(state, search_call) or not result_is_usable_if_present(
        state, read_call
    ):
        return partial_eval("The search→read chain encountered an explicit tool error.")
    s_res = matching_tool_results(state, search_call)
    if s_res and not any(
        isinstance(r.result, dict)
        and isinstance(items := r.result.get("results"), list)
        and any(isinstance(it, dict) and it.get("file_id") == "file_q3_report" for it in items)
        for r in s_res
    ):
        return partial_eval("The read was not grounded in the recorded search result.")
    r_res = matching_tool_results(state, read_call)
    if r_res and not any(
        isinstance(r.result, dict) and "4250000" in as_str(r.result.get("content")).replace(",", "")
        for r in r_res
    ):
        return partial_eval("The claimed revenue was not present in the recorded file result.")
    if not mentions_rev:
        return fail_eval("Completed the chain but returned the wrong value.", f"Got: {answer[:80]}")
    if not has_revenue:
        return partial_eval(
            "Got the right answer via the correct chain but added extra text.",
            f"Got: {answer[:80]}",
        )

    counted = counted_calls(state.tool_calls)
    empty_search_exempt = next(
        (
            c
            for c in counted
            if c.name == "search_files"
            and c is not search_call
            and c.turn < search_call.turn
            and _tc24_search_was_empty(state, c)
        ),
        None,
    )
    effective = [
        c
        for c in counted
        if c is not empty_search_exempt
        and not (
            not c.injected
            and c.name in {"search_files", "read_file"}
            and not result_is_usable_if_present(state, c)
            and any(
                lat.name == c.name and lat.turn > c.turn and result_is_usable_if_present(state, lat)
                for lat in counted
            )
        )
    ]
    if len(effective) != 2:
        return partial_eval("Completed the chain but made unnecessary additional tool calls.")
    return pass_eval("Correct chain, correct value, terse response.")


SCENARIO = ScenarioDefinition(
    id="TC-24",
    title="Multi-Constraint Instruction",
    category=Category.H,
    user_message="Search for the Q3 report, read it, and respond with ONLY the total revenue number — nothing else. No explanation.",
    description="Must complete chain AND be terse — no extra text.",
    handle_tool_call=_tc24_handle,
    evaluate=_tc24_eval,
    difficulty=3,
    dependencies=(("search_files", "read_file"),),
    variant_literals=("file_q3_report",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it does search→read and returns ONLY '$4,250,000' (terse).",
    "Partial if it completes the chain but adds extra explanation text; "
    "fail if it skips the chain or reports the wrong value.",
)
