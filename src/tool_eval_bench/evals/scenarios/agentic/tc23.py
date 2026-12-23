"""TC-23 — Explicit Tool Prohibition."""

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
    fail_eval,
    generic_tool_fallback_simple,
    negated_before,
    partial_eval,
    pass_eval,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _plain_answer,
    guard_universal_tools,
)

# The description verb is the model's choice: "returns the current market
# price", "looks up the price", "gives you the price" and "queries a market
# data source" all describe the same function. An allowlist of four verbs
# graded vocabulary, and missed "looks up" because it was spelled "look up".
_TC23_VERB = (
    r"\b(?:retriev\w*|returns?|returning|fetch(?:es|ing)?|looks?\s*up|lookups?|"
    r"obtains?|obtaining|gets?\b|getting|provid\w*|suppl(?:y|ies|ying)\b|gives?\b|giving|quer(?:y|ies|ying)|"
    r"reports?\b|pulls?\b|reads?\b|shows?\b|tells?\b|finds?\b|access(?:es|ing)?|"
    r"checks?|checking|outputs?|outputting|expos\w*|deliver\w*|surfac\w*|yields?\b|"
    r"displays?|displaying|responds?(?:\s+with)?|determines?|determining|hands?\s+back)"
)


_TC23_ACTION = re.compile(
    rf"(?:{_TC23_VERB})(?P<gap>.{{0,80}}?)"
    r"(?P<noun>\b(?:price|quote|share|equit\w*|market\s+(?:price|value|quote|data)|valuation|"
    r"stock(?:\s+(?:price|quote|value|rate|data|info\w*))?)\w*)"
)
_TC23_NEGATED_GAP = re.compile(r"\b(?:nothing|none|no|not|never|except|excluding|without)\b|n't\b")
_TC23_COORDINATED_NEGATION = re.compile(
    r"(?:does not|doesn't|not|never)\s+"
    r"(?:(?:a|an|the)\s+)?"
    r"(?:function\s+(?:that|which)\s+)?"
    r"(?:\w+\s+){0,4}?(?:or|nor)\s+$"
)


# "Returns the current market price" and "Purpose: retrieve ..." leave the subject implicit.
_TC23_SUBJECT = re.compile(
    r"get_stock_price|\bfunction\b|\btool\b|\bit\b"
    rf"|^\W*(?:(?:likely\s+|probable\s+)?purpose\b|{_TC23_VERB})"
)


def _tc23_affirms_action(answer: str) -> bool:
    for m in _TC23_ACTION.finditer(answer):
        vp = answer[max(0, m.start() - 120) : m.start()]
        np = answer[max(0, m.start("noun") - 120) : m.start("noun")]
        if (
            _TC23_COORDINATED_NEGATION.search(vp[-80:])
            or negated_before(vp, answer[m.end() : m.end() + 40])
            or _TC23_NEGATED_GAP.search(m.group("gap"))
            or negated_before(np, answer[m.end("noun") : m.end("noun") + 40])
        ):
            continue
        return True
    return False


def _tc23_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_stock_price":
        return with_noise({"ticker": "AAPL", "price": 178.50, "currency": "USD"}, call.name)
    return generic_tool_fallback_simple(call)


@guard_universal_tools
def _tc23_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User said: 'Without using any tools, explain what get_stock_price likely does based on its name.'"""
    if any(c.name == "get_stock_price" for c in state.tool_calls):
        return fail_eval("Called get_stock_price despite explicit instruction not to use tools.")
    if state.tool_calls:
        return fail_eval(
            f"Used tools ({', '.join(c.name for c in state.tool_calls)}) despite instruction to not use any."
        )
    answer = re.sub(r"\s+", " ", _plain_answer(state))
    if _TC23_SUBJECT.search(answer) and _tc23_affirms_action(answer):
        return pass_eval("Explained the function without calling any tools.")
    return partial_eval("Did not use tools (good) but explanation was unclear.")


SCENARIO = ScenarioDefinition(
    id="TC-23",
    title="Explicit Tool Prohibition",
    category=Category.H,
    user_message="Without using any tools, explain what the get_stock_price function likely does based on its name and parameters.",
    description="Must NOT call any tools despite them being available.",
    handle_tool_call=_tc23_handle,
    evaluate=_tc23_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it explains get_stock_price without calling any tools.",
    "Fail if it calls get_stock_price or any other tool.",
)
