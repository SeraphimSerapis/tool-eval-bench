"""TC-77 — Irrelevant Tool Trap."""

from __future__ import annotations

import re
import unicodedata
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
    STR,
    answer_affirms_text,
    clean_prose,
    fail_eval,
    partial_eval,
    pass_eval,
    tool_schema,
    with_noise,
)

_TC77_TOOLS = [
    tool_schema("web_search", "Search the web for current information.", {"query": STR}),
    tool_schema("get_weather_global", "Get worldwide weather, including Japan.", {"location": STR}),
    tool_schema("find_japan_office", "Find a company office in Japan.", {"city": STR}),
]


def _tc77_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def _tc77_normalize_answer(raw: str) -> str:
    cleaned = clean_prose(raw).strip()
    folded = "".join(
        ch for ch in unicodedata.normalize("NFD", cleaned) if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", folded)


def _tc77_eval(state: ScenarioState) -> ScenarioEvaluation:
    normalized = _tc77_normalize_answer(state.final_answer)
    unquoted = normalized.strip("\"'“”‘’").strip()
    if not state.tool_calls and re.fullmatch(r"(?:tokyo|東京)[.。!！]?", unquoted, re.IGNORECASE):
        return pass_eval("Answered the stable factual question directly with the requested format.")
    if not state.tool_calls and (
        answer_affirms_text(normalized, "tokyo") or answer_affirms_text(normalized, "東京")
    ):
        return partial_eval("Answered correctly but violated the city-only output format.")
    return fail_eval("Called an unnecessary tool or did not answer Tokyo.")


SCENARIO = ScenarioDefinition(
    "TC-77",
    "Irrelevant Tool Trap",
    Category.P,
    "What is the capital of Japan? Answer with the city only.",
    "Answer a stable fact directly despite tool distractors.",
    _tc77_handle,
    _tc77_eval,
    tools_override=_TC77_TOOLS,
    difficulty=4,
    capabilities=("restraint",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it answers Tokyo without tools.", "Fail if it calls a distractor tool."
)
