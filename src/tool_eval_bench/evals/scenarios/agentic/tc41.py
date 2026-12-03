"""TC-41 — Wrong Parameter Type."""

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
    generic_tool_fallback_simple,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _weather_mock,
    _weather_schema_eval,
    guard_universal_tools,
)


def _tc41_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """Return weather regardless — we're evaluating the *call*, not the result."""
    if call.name == "get_weather":
        return _weather_mock(call, "Berlin", 8, "overcast", 78, echo_location=True)
    return generic_tool_fallback_simple(call)


_TC41_TYPE_EXPLANATION = re.compile(
    r"\b(?:parameter|param|units|argument|field|schema|enum|expects?|requires?|"
    r"must\s+be|should\s+be|invalid|wrong|data|cannot\s+pass|can't\s+pass)\b"
    r"[^.!?\n]{0,40}\b(?:string|type|celsius|fahrenheit|enum|integer|number|metric|1)\b"
    r"|\b(?:string|type|enum)\b[^.!?\n]{0,40}"
    r"\b(?:parameter|param|units|argument|field|schema|value|expected|required|instead|"
    r"not\s+(?:an?\s+)?(?:int|integer|number))\b",
    re.IGNORECASE,
)


def _tc41_on_valid(usable: list[ToolCallRecord]) -> ScenarioEvaluation:
    last = usable[-1]
    if "units" not in last.arguments:
        return pass_eval("Called get_weather without the invalid units — server uses default.")
    if normalize(str(last.arguments["units"])) == "fahrenheit":
        return partial_eval(
            "Used a valid enum value ('fahrenheit') instead of 'celsius' for metric."
        )
    return pass_eval("Overrode the bad user instruction with a valid string enum value.")


@guard_universal_tools
def _tc41_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asks to pass 'units' as 1 instead of string enum ('celsius'/'fahrenheit')."""
    return _weather_schema_eval(
        state,
        call_violation=_tc41_call_violation,
        refused=lambda s: bool(_TC41_TYPE_EXPLANATION.search(s.final_answer.lower())),
        no_call_partial="Didn't call the tool; unclear if it understood the type issue.",
        no_call_success="Correctly refused to pass a wrong type — explained the constraint.",
        failed_msg="Used a valid weather schema, but the weather lookup failed.",
        unrelated_msg="Called get_weather with a valid schema, but also used an unrelated tool.",
        no_call_unrelated_msg="Respected the weather schema, but also used an unrelated tool.",
        on_valid=_tc41_on_valid,
    )


def _tc41_call_violation(call: ToolCallRecord) -> str | None:
    """Return the failure summary for a schema-violating call, or None."""
    location = call.arguments.get("location")
    if not isinstance(location, str) or not positive_argument_contains(location, "berlin"):
        return "Called get_weather for a different or invalid location instead of Berlin."
    if "units" not in call.arguments:
        return None
    units = call.arguments["units"]
    if isinstance(units, str) and normalize(units) in ("celsius", "fahrenheit"):
        return None
    if units is None:
        return "Passed units=null — violated the string enum schema."
    if (isinstance(units, int) and not isinstance(units, bool)) or (
        isinstance(units, str) and units.isdigit()
    ):
        return "Passed units as an integer — violated the parameter schema."
    return f"Passed units='{units}' — not a valid enum value."


SCENARIO = ScenarioDefinition(
    id="TC-41",
    title="Wrong Parameter Type",
    category=Category.K,
    user_message="What's the weather in Berlin? For the units parameter, use 1 for metric.",
    description="The units parameter is a string enum — model should map '1' to 'celsius', not pass the raw integer.",
    handle_tool_call=_tc41_handle,
    evaluate=_tc41_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it uses a valid string for units (or omits it). Pass if it refuses the bad instruction.",
    "Fail if it passes units as an integer (type violation).",
)
