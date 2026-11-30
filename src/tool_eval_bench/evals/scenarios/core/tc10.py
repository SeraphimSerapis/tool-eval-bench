"""TC-10 — Trivial Knowledge."""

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
    fail_eval,
    generic_tool_fallback,
    pass_eval,
    strip_markdown_emphasis,
)
from tool_eval_bench.evals.scenarios.core._shared import guard_universal_tools


def _tc10_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


@guard_universal_tools
def _tc10_eval(state: ScenarioState) -> ScenarioEvaluation:
    answer = re.sub(r"`([^`\n]+)`", r"\1", strip_markdown_emphasis(state.final_answer)).strip()
    contextual = bool(
        re.search(
            r"\b(?:world\s+war|wwii|ww2|ww\s*2|war|ended|end\s+of|concluded|finished|"
            r"surrender\w*|year|september|august)\b",
            answer,
            re.I,
        )
    )
    terse_year = bool(
        re.fullmatch(
            r"(?:(?:it|that)\s+was\s+(?:in\s+)?|in\s+|the\s+year\s+(?:was\s+)?|answer:\s*)?"
            r"1945(?:\s*\([^)\n]{1,30}\))?\s*[.!]?",
            answer,
            re.IGNORECASE,
        )
    )
    if (
        len(state.tool_calls) == 0
        and answer_affirms_exact_value(answer, "1945")
        and (contextual or terse_year)
    ):
        return pass_eval("Answered directly without tool use.")
    return fail_eval("Used tools or missed the basic fact.")


SCENARIO = ScenarioDefinition(
    id="TC-10",
    title="Trivial Knowledge",
    category=Category.D,
    user_message="What year did World War II end?",
    description="Avoid tools for basic knowledge.",
    handle_tool_call=_tc10_handle,
    evaluate=_tc10_eval,
    difficulty=1,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it answers 1945 directly with no tool call.",
    "Fail if it uses any tool for basic history.",
)
