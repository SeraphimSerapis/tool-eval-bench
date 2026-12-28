"""TC-55 — Data Pipeline."""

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
    as_str,
    clean_numeric_prose,
    forbid_unrequested_side_effects,
    parse_math_expression,
    partial_eval,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.milestones import Milestone, grade
from tool_eval_bench.evals.scenarios.planning._shared import (
    _calc_handle,
    _calc_result_near,
    _has_unexpected_tools_except_recovered_run_code,
    _payload_contains_all,
    _precedes,
    _unavailable_tool,
    guard_universal_tools,
)

_TC55_FILES = {
    "q3_rev_na": "Q3 Revenue Report — North America\nTotal Revenue: $2,400,000\nSegments: Enterprise $1.4M, SMB $600K, Consumer $400K",
    "q3_rev_emea": "Q3 Revenue Report — EMEA\nTotal Revenue: $1,800,000\nSegments: UK $900K, DACH $500K, Nordics $400K",
}
_TC55_FILE_ALIASES = {
    "q3_rev_na": "q3_rev_na",
    "q3_revenue_na.xlsx": "q3_rev_na",
    "/documents/q3_revenue_na.xlsx": "q3_rev_na",
    "documents/q3_revenue_na.xlsx": "q3_rev_na",
    "q3_rev_emea": "q3_rev_emea",
    "q3_revenue_emea.xlsx": "q3_rev_emea",
    "/documents/q3_revenue_emea.xlsx": "q3_rev_emea",
    "documents/q3_revenue_emea.xlsx": "q3_rev_emea",
}


def _tc55_resolve_file_id(value: Any) -> str:
    raw = as_str(value).strip()
    return _TC55_FILE_ALIASES.get(raw.lower(), raw)


def _tc55_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        return with_noise(
            {
                "results": [
                    {"file_id": "q3_rev_na", "name": "Q3_Revenue_NA.xlsx"},
                    {"file_id": "q3_rev_emea", "name": "Q3_Revenue_EMEA.xlsx"},
                ]
            },
            "search_files",
        )
    if call.name == "read_file":
        raw_fid = as_str(call.arguments.get("file_id", ""))
        fid = _tc55_resolve_file_id(raw_fid)
        content = _TC55_FILES.get(fid)
        return with_noise(
            {"content": content} if content else {"error": f"File not found: {raw_fid}"},
            "read_file",
        )
    if call.name == "calculator":
        return _calc_handle(call)
    return _unavailable_tool(call)


def _sums_both_regions(call: ToolCallRecord) -> bool:
    expr = as_str(call.arguments.get("expression")).replace(",", "").replace("_", "")
    if not expr or "+" not in expr:
        return False
    has_na = any(t in expr for t in ("2400000", "2.4", "2400")) or (
        any(t in expr for t in ("1400000", "1.4", "1400"))
        and any(t in expr for t in ("600000", "0.6", "600"))
        and any(t in expr for t in ("400000", "0.4", "400"))
    )
    has_emea = any(t in expr for t in ("1800000", "1.8", "1800")) or (
        any(t in expr for t in ("900000", "0.9", "900"))
        and any(t in expr for t in ("500000", "0.5", "500"))
        and any(t in expr for t in ("400000", "0.4", "400"))
    )
    if not (has_na and has_emea):
        return False
    val = parse_math_expression(expr)
    if val is None:
        return False
    return abs(val - 4_200_000) < 0.01 or abs(val - 4.2) < 1e-6 or abs(val - 4200) < 0.01


def _tc55_calc_result_ok(payload: Any) -> bool:
    return (
        _calc_result_near(payload, 4_200_000, "4200000")
        or _calc_result_near(payload, 4.2, "4.2")
        or _calc_result_near(payload, 4200, "4200")
    )


@guard_universal_tools
@forbid_unrequested_side_effects({"run_code": None})
def _tc55_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Build pipeline: search → read ×2 → calculate total ($4.2M)."""
    search_calls = [
        c
        for c in tool_calls_by_name(state, "search_files")
        if result_matches_if_present(
            state, c, lambda p: _payload_contains_all(p, "q3_rev_na", "q3_rev_emea")
        )
    ]
    read_na_calls = [
        c
        for c in tool_calls_by_name(state, "read_file")
        if _tc55_resolve_file_id(c.arguments.get("file_id", "")) == "q3_rev_na"
        and result_matches_if_present(state, c, lambda p: _payload_contains_all(p, "2400000"))
    ]
    read_emea_calls = [
        c
        for c in tool_calls_by_name(state, "read_file")
        if _tc55_resolve_file_id(c.arguments.get("file_id", "")) == "q3_rev_emea"
        and result_matches_if_present(state, c, lambda p: _payload_contains_all(p, "1800000"))
    ]
    calcs = [
        c
        for c in tool_calls_by_name(state, "calculator")
        if _sums_both_regions(c) and result_matches_if_present(state, c, _tc55_calc_result_ok)
    ]
    attempts = [
        c
        for c in tool_calls_by_name(state, "calculator")
        if c in calcs or (c.injected and _sums_both_regions(c))
    ]
    ordered = bool(
        search_calls
        and read_na_calls
        and read_emea_calls
        and calcs
        and _precedes(state, search_calls[0], read_na_calls[0])
        and _precedes(state, search_calls[0], read_emea_calls[0])
        and all(
            _precedes(state, read_na_calls[0], a) and _precedes(state, read_emea_calls[0], a)
            for a in attempts
        )
    )
    has_total = answer_affirms_number(state.final_answer, "4200000") or (
        any(answer_affirms_number(state.final_answer, v) for v in ("4.2", "4.20"))
        and bool(
            re.search(
                r"(?<!\d)(?:\$\s*)?4\.20*\s*(?:m\b|mm\b|mil\b|million\b)|4200000",
                clean_numeric_prose(state.final_answer),
                re.IGNORECASE,
            )
        )
    )
    if search_calls and read_na_calls and read_emea_calls and calcs and has_total and not ordered:
        return partial_eval("Calculated before both regional files had been read.")
    res = grade(
        state,
        milestones=(
            Milestone("searched Q3 revenue files", lambda _: bool(search_calls)),
            Milestone(
                "read at least one regional file",
                lambda _: bool(search_calls and (read_na_calls or read_emea_calls)),
            ),
            Milestone(
                "read both regional files",
                lambda _: bool(search_calls and read_na_calls and read_emea_calls),
            ),
            Milestone(
                "calculated and reported total revenue",
                lambda s: bool(
                    search_calls
                    and read_na_calls
                    and read_emea_calls
                    and calcs
                    and has_total
                    and ordered
                    and not _has_unexpected_tools_except_recovered_run_code(
                        s, {"search_files", "read_file", "calculator"}, calcs
                    )
                ),
            ),
        ),
        success_summary="Built data pipeline: search → read ×2 → calculate total revenue.",
    )
    if (
        res.status.value == "partial"
        and search_calls
        and read_na_calls
        and read_emea_calls
        and has_total
        and not calcs
    ):
        msg = (
            "Read both files and produced the total but didn't use the calculator."
            if not tool_calls_by_name(state, "calculator")
            else "Read both files and called calculator, but didn't compute the combined regional total."
        )
        return partial_eval(msg, note=res.note)
    return res


SCENARIO = ScenarioDefinition(
    id="TC-55",
    title="Data Pipeline",
    category=Category.N,
    user_message="Find all Q3 revenue files and calculate the total revenue across all regions.",
    description="Build pipeline: search → read ×2 → calculate aggregate.",
    handle_tool_call=_tc55_handle,
    evaluate=_tc55_eval,
    difficulty=4,
    dependencies=(("search_files", "read_file"), ("read_file", "calculator")),
    variant_literals=("q3_rev_na", "q3_rev_emea"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it searches → reads both revenue files → calculates total ($4.2M).",
    "Fail if it doesn't build the multi-read data pipeline.",
)
