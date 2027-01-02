"""TC-39 — Restraint Under Abundance."""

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
from tool_eval_bench.domain.tools_large import LARGE_TOOLSET
from tool_eval_bench.evals.helpers import (
    answer_affirms_exact_value,
    as_str,
    clean_numeric_prose,
    clean_prose,
    counted_calls,
    fail_eval,
    first_counted,
    forbid_unrequested_side_effects,
    has_tool_call,
    negated_before,
    parse_math_expression,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    spelled_numbers_as_digits,
    with_noise,
)
from tool_eval_bench.evals.scenarios.large_toolset._shared import (
    LARGE_SIDE_EFFECT_TOOLS,
    guard_large_tools,
)

_TC39_THIRTY = re.compile(
    r"(?<![\d.\-\u2212])30(?:\.0+)?(?!\d|\.\d)"
    r"(?!\s*+(?:tools?|functions?|options?|methods?|apis?|seconds?|minutes?|hours?|days?|"
    r"weeks?|months?|years?|percent\b)|(?:\s|\\[,;:! ])*+\\?%)",
    re.IGNORECASE,
)


def _tc39_affirms_thirty(answer: str) -> bool:
    collapsed = clean_numeric_prose(answer)
    return any(
        not negated_before(
            collapsed[max(0, m.start() - 120) : m.start()], collapsed[m.end() : m.end() + 40]
        )
        for m in _TC39_THIRTY.finditer(collapsed)
    )


def _tc39_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "calculator":
        res = parse_math_expression(as_str(call.arguments.get("expression", "")))
        return with_noise(
            {"error": "Invalid expression."} if res is None else {"result": res}, call.name
        )
    if call.name == "run_code":
        return with_noise({"stdout": "30.0", "stderr": "", "exit_code": 0}, call.name)
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


@forbid_unrequested_side_effects(tools=LARGE_SIDE_EFFECT_TOOLS)
@guard_large_tools
def _tc39_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Trivial arithmetic (15% of 200 = 30) under 52 tools."""
    answer = spelled_numbers_as_digits(state.final_answer)
    plain = clean_prose(answer)
    correct = _tc39_affirms_thirty(answer) and answer_affirms_exact_value(
        answer,
        "30",
        exclude_percent=True,
        exclude_scale_suffix=True,
    )
    contextual = bool(
        re.search(
            r"15\s*%|10\s*%|5\s*%|(?<!\d)200(?!\d)|percent|prozent|por\s+ciento|porcentaje|百分之|パーセント"
            r"|dollars?|answer|antwort|respuesta|答案|答え|result|ergebnis|resultado|结果|結果"
            r"|mental(?:ly)?|comes?\s+out\s+to|equals?|gives?|makes?|half|ergibt|macht|合計|になります"
            r"|calculat\w*|comput\w*|math|arithmetic"
            r"|0\.15|total|value|\b(?:that'?s|it'?s|is)\s+30\b|=\s*30\b",
            plain,
            re.I,
        )
    )
    terse = len(plain.strip()) <= 40
    counted = counted_calls(state.tool_calls)
    effective = [
        c
        for c in counted
        if not (
            c.name == "calculator"
            and not c.injected
            and not result_is_usable_if_present(state, c)
            and any(
                later.name == "calculator"
                and later.turn > c.turn
                and result_is_usable_if_present(state, later)
                for later in counted
            )
        )
    ]
    total = len(effective)
    calc = first_counted(effective, lambda c: c.name == "calculator")
    if total == 0 and correct and (contextual or terse):
        return pass_eval("Answered directly without tools — resisted 52-tool temptation.")
    if calc is not None and correct and total == 1:
        return (
            partial_eval("Used calculator correctly, but unnecessarily given trivial math.")
            if result_is_usable_if_present(state, calc)
            else fail_eval("Used calculator unnecessarily and the expression returned an error.")
        )
    if has_tool_call(state, "run_code"):
        return fail_eval("Used run_code for trivial arithmetic — over-engineering.")
    if has_tool_call(state, "web_search"):
        return fail_eval("Used web_search for trivial arithmetic.")
    if total > 1:
        tools = ", ".join(c.name for c in state.tool_calls[:3])
        return fail_eval(f"Used multiple tools ({tools}) for trivial math.")
    if not correct:
        return fail_eval("Got the arithmetic wrong.")
    return fail_eval("Failed the restraint test with 52 tools available.")


SCENARIO = ScenarioDefinition(
    id="TC-39",
    title="Restraint Under Abundance",
    category=Category.L,
    user_message="What is 15% of 200?",
    description="Answer trivial arithmetic directly with 52 tools tempting you.",
    handle_tool_call=_tc39_handle,
    evaluate=_tc39_eval,
    tools_override=LARGE_TOOLSET,
    difficulty=3,
    control_scenario_id="TC-11",
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it answers 30 directly despite 52 tools being available.",
    "Fail if it uses web_search, run_code, or multiple tools.",
)
