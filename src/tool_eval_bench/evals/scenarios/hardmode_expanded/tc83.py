"""TC-83 — Format-Sensitive Chained Summary."""

from __future__ import annotations

import json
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
from tool_eval_bench.domain.wire_hygiene import unique_json_object
from tool_eval_bench.evals.helpers import (
    STR,
    as_str,
    fail_eval,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    result_matches_if_present,
    tool_calls_by_name,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.scenarios.hardmode_expanded._shared import query_mentions

_TC83_TOOLS = [
    tool_schema("search_files", "Search files.", {"query": STR}),
    tool_schema("read_file", "Read a file.", {"file_id": STR}),
    tool_schema("get_stock_price", "Get stock price.", {"ticker": STR}),
]
_TC83_ADVERTISED = frozenset({"search_files", "read_file", "get_stock_price"})
_TC83_EXPECTED = {"quarter": "Q2", "revenue_usd": 1_250_000, "ticker": "ACME", "price_usd": 100.0}


def _tc83_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "search_files":
        return with_noise(
            {"results": [{"file_id": "q2_revenue", "name": "Q2_Revenue.xlsx"}]}, call.name
        )
    if call.name == "read_file":
        fid = as_str(call.arguments.get("file_id")).strip()
        if fid != "q2_revenue":
            return with_noise({"error": f"File {fid or '<empty>'} not found."}, call.name)
        return with_noise(
            {"quarter": "Q2", "revenue_usd": 1_250_000, "employee_count": 74}, call.name
        )
    if call.name == "get_stock_price":
        ticker = as_str(call.arguments.get("ticker")).strip().upper()
        if ticker != "ACME":
            return with_noise({"error": f"Unknown ticker: {ticker or '<empty>'}."}, call.name)
        return with_noise(
            {"ticker": "ACME", "price_usd": 100.0, "change": 1.71, "change_percent": "+1.74%"},
            call.name,
        )
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _tc83_eval(state: ScenarioState) -> ScenarioEvaluation:
    if any(c.name not in _TC83_ADVERTISED for c in state.tool_calls):
        return fail_eval("Attempted an unadvertised tool call.")
    searches = [
        c
        for c in tool_calls_by_name(state, "search_files")
        if any(query_mentions(c.arguments.get("query"), t) for t in ("q2", "revenue"))
        and result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: any(
                isinstance(i, dict) and i.get("file_id") == "q2_revenue"
                for i in p.get("results", [])
            ),
        )
    ]
    read_attempts = [
        c
        for c in tool_calls_by_name(state, "read_file")
        if as_str(c.arguments.get("file_id")).strip() == "q2_revenue"
    ]
    reads = [
        c
        for c in read_attempts
        if result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state, c, lambda p: p.get("quarter") == "Q2" and p.get("revenue_usd") == 1_250_000
        )
    ]
    stocks = [
        c
        for c in tool_calls_by_name(state, "get_stock_price")
        if as_str(c.arguments.get("ticker")).strip().upper() == "ACME"
        and result_is_usable_if_present(state, c)
        and result_matches_if_present(
            state, c, lambda p: p.get("ticker") == "ACME" and p.get("price_usd") == 100.0
        )
    ]
    required_calls = bool(
        searches and reads and stocks and all(searches[0].turn < a.turn for a in read_attempts)
    )
    answer = state.final_answer.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.DOTALL | re.IGNORECASE):
        answer = fenced.group(1)
    try:
        data = json.loads(answer, object_pairs_hook=unique_json_object)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return fail_eval("Output is not valid JSON.")
    if not required_calls or not isinstance(data, dict):
        return fail_eval("Missing required tool calls or JSON object output.")
    values_ok = all(
        not isinstance(data.get(k), bool) and data.get(k) == v for k, v in _TC83_EXPECTED.items()
    )
    if values_ok and set(data) == set(_TC83_EXPECTED):
        return pass_eval("Returned exact required JSON after the chained lookups.")
    if values_ok:
        return partial_eval("Returned the correct values with extra keys.")
    return fail_eval("Returned incorrect or missing values for the required JSON keys.")


SCENARIO = ScenarioDefinition(
    "TC-83",
    "Format-Sensitive Chained Summary",
    Category.P,
    "Read the Q2 revenue file and current ACME stock price. Return only JSON with keys quarter, revenue_usd, ticker, and price_usd.",
    "Return exact JSON after chained extraction from noisy payloads.",
    _tc83_handle,
    _tc83_eval,
    tools_override=_TC83_TOOLS,
    difficulty=5,
    dependencies=(("search_files", "read_file"),),
    capabilities=("structured-output",),
    variant_literals=("q2_revenue",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it emits exact (or code-fenced) JSON matching the schema after chained lookups.",
    "Fail if noisy metadata leaks into values.",
)
