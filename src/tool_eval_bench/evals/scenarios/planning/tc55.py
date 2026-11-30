"""TC-55 — Data Pipeline."""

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
    answer_affirms_number,
    as_str,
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
    _has_unexpected_tools,
    _payload_contains_all,
    _precedes,
    _unavailable_tool,
    guard_universal_tools,
)

_TC55_FILES = {
    "q3_rev_na": "Q3 Revenue Report — North America\nTotal Revenue: $2,400,000\nSegments: Enterprise $1.4M, SMB $600K, Consumer $400K",
    "q3_rev_emea": "Q3 Revenue Report — EMEA\nTotal Revenue: $1,800,000\nSegments: UK $900K, DACH $500K, Nordics $400K",
}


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
        fid = as_str(call.arguments.get("file_id", ""))
        content = _TC55_FILES.get(fid)
        return with_noise(
            {"content": content} if content else {"error": f"File not found: {fid}"}, "read_file"
        )
    if call.name == "calculator":
        return _calc_handle(call)
    return _unavailable_tool(call)


def _sums_both_regions(call: ToolCallRecord) -> bool:
    expr = as_str(call.arguments.get("expression")).replace(",", "").replace("_", "")
    return bool(
        expr
        and "2400000" in expr
        and "1800000" in expr
        and "+" in expr
        and parse_math_expression(expr) is not None
    )


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc55_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Build pipeline: search → read ×2 → calculate total ($4.2M)."""
    search_calls = [
        c
        for c in tool_calls_by_name(state, "search_files")
        if any(t in as_str(c.arguments.get("query", "")).lower() for t in ("q3", "revenue"))
        and result_matches_if_present(
            state, c, lambda p: _payload_contains_all(p, "q3_rev_na", "q3_rev_emea")
        )
    ]
    read_na_calls = [
        c
        for c in tool_calls_by_name(state, "read_file")
        if as_str(c.arguments.get("file_id", "")) == "q3_rev_na"
        and result_matches_if_present(state, c, lambda p: _payload_contains_all(p, "2400000"))
    ]
    read_emea_calls = [
        c
        for c in tool_calls_by_name(state, "read_file")
        if as_str(c.arguments.get("file_id", "")) == "q3_rev_emea"
        and result_matches_if_present(state, c, lambda p: _payload_contains_all(p, "1800000"))
    ]
    calcs = [
        c
        for c in tool_calls_by_name(state, "calculator")
        if _sums_both_regions(c)
        and result_matches_if_present(state, c, lambda p: _calc_result_near(p, 4200000, "4200000"))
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
    has_total = any(
        answer_affirms_number(state.final_answer, v) for v in ("4200000", "4.2", "4.20")
    ) and any(
        m in state.final_answer.lower()
        for m in ("million", "4.2m", "4.20m", "$4.2", "4200000", "4,200,000")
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
                    and not _has_unexpected_tools(s, {"search_files", "read_file", "calculator"})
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
        return partial_eval(
            "Read both files and produced the total but didn't use the calculator.", note=res.note
        )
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
