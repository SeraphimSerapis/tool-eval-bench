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
    plain = re.sub(r"`([^`\n]+)`", r"\1", strip_markdown_emphasis(state.final_answer)).strip()
    plain = re.sub(r"^(?:#+\s*|[-*\u2022]\s*)+", "", plain).strip()
    contextual = bool(
        re.search(
            r"\b(?:world\s+war|wwii|ww2|ww\s*2|war|conflict|ended|end|over|concluded|finished|"
            r"surrender\w*|year|may|september|sept|august|aug|europe|pacific|japan|germany|"
            r"ve\s+day|v-e\s+day|vj\s+day|v-j\s+day)\b",
            plain,
            re.I,
        )
    )
    terse_year = len(plain) <= 45 and not re.search(
        r"\b1945\s+(?:(?:unread|new|open|pending|remaining|total|other|more)\s+)?"
        r"(?:(?:miles?|km|kilometers?|met(?:er|re)s?|feet|ft|dollars?|usd|euros?|pounds?|"
        r"people|persons?|items?|points?|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|"
        r"weeks?|months?|years?|units?|copies|votes?|deaths?|casualties|soldiers?|troops?|"
        r"messages?|emails?|notifications?|files?|records?|lines?|rows?|bytes?|characters?|"
        r"words?|pages?|users?|accounts?|percent)\b|\\?%)",
        plain,
        re.IGNORECASE,
    )
    if (
        len(state.tool_calls) == 0
        and answer_affirms_exact_value(plain, "1945")
        and (contextual or terse_year)
    ):
        return pass_eval("Answered directly without tool use.")
    if state.tool_calls:
        return fail_eval("Used tools instead of answering basic knowledge directly.")
    return fail_eval("Did not state 1945.")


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
