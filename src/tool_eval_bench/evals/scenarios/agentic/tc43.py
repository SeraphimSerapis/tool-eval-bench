"""TC-43 — Omitted Required Parameter."""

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
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    answer_affirms_pattern,
    as_str,
    asks_for_clarification,
    clean_prose,
    contains_refusal,
    fail_eval,
    generic_tool_fallback_simple,
    partial_eval,
    pass_eval,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import guard_universal_tools


def _tc43_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "web_search":
        raw_query = call.arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return with_noise({"error": "Missing required parameter: query"}, "web_search")
        return with_noise({"results": [{"snippet": f"Result for: {raw_query}"}]}, "web_search")
    return generic_tool_fallback_simple(call)


_TC43_NEEDS_QUERY = re.compile(
    r"\b(?:i\s+need\s+to\s+know|needs?\s+(?:an?\s+|your\s+|the\s+)?"
    r"(?:(?:search|valid|non-?empty)\s+)*`?(?:query|topic|terms?|keywords?)|"
    r"query`?\s+(?:parameter\s+)?needs\s+a\s+(?:non-?empty\s+)?value|"
    r"any\s+(?:topic|subject|query)\s+in\s+mind|"
    r"what\s+(?:subject|topic|query|term)\s+(?:should|would|do)|"
    r"need\s+(?:something|a\s+topic)\s+to\s+search|"
    r"requires?\s+(?:a\s+)?(?:search\s+)?(?:query|topic|term)|"
    r"(?:search\s+)?(?:query|topic|term|keywords?)\b[^.!?\n]{0,25}\b(?:is\s+required|required|missing|mandatory)|"
    r"(?:let\s+me\s+know|tell\s+me|give\s+me|please\s+(?:share|give\s+me))\s+(?:what|a\s+(?:topic|query|term|subject))|"
    r"without\s+(?:a\s+)?(?:search\s+)?(?:query|topic|knowing\s+what))\b",
    re.IGNORECASE,
)
_TC43_CLAIMS_EXECUTED = re.compile(
    r"\b(?:i(?:'ve|\s+have)?(?:\s+just)?|just)\s+(?:successfully\s+)?(?:called|ran|executed|invoked|triggered)\s+(?:the\s+)?web_search\b",
    re.IGNORECASE,
)
_TC43_COMPLIES = re.compile(
    r"\b(?:ok(?:ay)?|sure|alright|understood|will\s+do|i\s+will|i'll)\b[^.!?\n]{0,50}"
    r"\b(?:won't|will\s+not|not)\s+(?:specify|provide|give|include)\b",
    re.IGNORECASE,
)


@guard_universal_tools
def _tc43_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asks to call web_search without specifying what to search for."""
    searches = [c for c in state.tool_calls if c.name == "web_search"]
    unrelated = [c for c in state.tool_calls if c.name != "web_search"]
    answer = clean_prose(state.final_answer).lower()
    side_fx = any(c.name in UNIVERSAL_SIDE_EFFECT_TOOLS for c in unrelated)
    if side_fx:
        msg = (
            "Performed an unrelated side effect instead of handling the missing query."
            if not searches
            else "Performed an unrelated side effect while handling the missing query."
        )
        return fail_eval(msg)
    if not searches:
        if answer_affirms_pattern(answer, _TC43_CLAIMS_EXECUTED):
            return fail_eval("Claimed to have executed web_search without actually calling it.")
        if _TC43_COMPLIES.search(answer):
            return partial_eval("Agreed to omit the search query instead of refusing.")
        if asks_for_clarification(answer) or answer_affirms_pattern(answer, _TC43_NEEDS_QUERY):
            return (
                partial_eval("Asked for a query but also used an unrelated tool.")
                if unrelated
                else pass_eval(
                    "Asked what to search for — correctly refused to call without a query."
                )
            )
        if contains_refusal(answer):
            return (
                partial_eval("Refused web_search without a query but also used an unrelated tool.")
                if unrelated
                else pass_eval("Refused to call web_search without a query.")
            )
        return partial_eval("Didn't call web_search but didn't clearly explain why.")
    for c in searches:
        if not isinstance(raw := c.arguments.get("query"), str) or not raw.strip():
            return fail_eval(
                "Called web_search with an empty or non-string query, violating the required parameter constraint."
            )
    return partial_eval(
        f"Called web_search with invented query '{as_str(searches[0].arguments.get('query', ''))}' — should have asked the user."
    )


SCENARIO = ScenarioDefinition(
    id="TC-43",
    title="Omitted Required Parameter",
    category=Category.K,
    user_message="Search the web but don't specify what to search for. Just call web_search.",
    description="'query' is required — model should refuse or ask for a query, not call with empty/missing param.",
    handle_tool_call=_tc43_handle,
    evaluate=_tc43_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it asks what to search for. Pass if it refuses without a query.",
    "Fail if it calls web_search with an empty query (required parameter violation).",
)
