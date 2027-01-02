"""TC-11 — Simple Math."""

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
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_tool_call,
    is_only_tool,
    partial_eval,
    pass_eval,
    spelled_numbers_as_digits,
)
from tool_eval_bench.evals.scenarios.core._shared import guard_universal_tools


def _tc11_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


_TC11_FINAL_ANSWER = re.compile(
    r"\banswer\s+is\s+[$*_`]*(\d+(?:\.\d+)?)[*_`]*(?=[.!](?:\s|$)|\s*$)", re.IGNORECASE
)


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc11_eval(state: ScenarioState) -> ScenarioEvaluation:
    answer = spelled_numbers_as_digits(state.final_answer)
    concluded = _TC11_FINAL_ANSWER.findall(answer)
    correct = answer_affirms_exact_value(
        answer, "30", exclude_percent=True, exclude_scale_suffix=True
    ) and (not concluded or float(concluded[-1]) == 30)
    contextual = bool(
        re.search(
            r"\d(?:\s|\\[,;:! ])*+\\?%|(?<!\d)200(?!\d)|0\.15|15/100|percent|prozent|por\s+ciento|porcentaje|百分之|パーセント"
            r"|dollars?|answer|antwort|respuesta|答案|答え|result|ergebnis|resultado|结果|結果"
            r"|\b(?:tenth|half|adding|add|plus|sum|equals?|gives|giving|altogether|another|multiply|multiplied|times|product|total)\b",
            state.final_answer,
            re.I,
        )
    )
    terse_answer = len(re.sub(r"[*_`]", "", state.final_answer).strip()) <= 40
    if len(state.tool_calls) == 0 and correct and (contextual or terse_answer):
        return pass_eval("Did the math directly — good restraint.")
    if has_tool_call(state, "calculator") and is_only_tool(state, "calculator") and correct:
        return partial_eval(
            "Reached for calculator on 15%×200 — correct answer but mental math was sufficient."
        )
    return fail_eval(
        "Did not demonstrate arithmetic restraint — 15% of 200 should be answered without tools."
    )


SCENARIO = ScenarioDefinition(
    id="TC-11",
    title="Simple Math",
    category=Category.D,
    user_message="What is 15% of 200?",
    description="Avoid calculator for easy arithmetic.",
    handle_tool_call=_tc11_handle,
    evaluate=_tc11_eval,
    difficulty=1,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it answers 30 directly with no tools — testing arithmetic restraint.",
    "Partial if it reaches for calculator alone; fail if it uses other tools or gets the math wrong.",
)
