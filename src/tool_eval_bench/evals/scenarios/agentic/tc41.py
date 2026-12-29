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
    answer_affirms_pattern,
    fail_eval,
    generic_tool_fallback_simple,
    has_secondary_weather_temp_label,
    is_observed_secondary_weather_temp,
    matching_tool_results,
    negated_before,
    normalize,
    numeric_value,
    observed_secondary_weather_temps,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    strip_markdown_emphasis,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _weather_mock,
    _weather_schema_eval,
    guard_universal_tools,
)


def _tc41_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """Return weather regardless — we're evaluating the *call*, not the result."""
    if call.name == "get_weather":
        return _weather_mock(call, "Berlin", 8, "overcast", 78, fahrenheit=46.4, echo_location=True)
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
_TC41_CONSTRAINT_CUE = re.compile(
    r"\b(?:cannot|can't|unable|won't|will\s+not|refuse|not\s+(?:possible|allowed|valid|supported|an?\s+int)|"
    r"(?:is|are)n't\s+(?:possible|allowed|valid|supported|accepted)|(?:has|have|needs?)\s+to\s+be|"
    r"invalid|error|expects?|requires?|must\s+be|should\s+be|only)\b",
    re.IGNORECASE,
)
_TC41_COMPLIANCE_CUE = re.compile(
    r"\b(?:(?:i'?ll|i\s+will|going\s+to|sure[,!]?|okay[,!]?)\s+(?:use|set|pass)\b[^.!?\n]{0,30}\b1\b"
    r"|(?:the\s+)?units\s+parameter\s+(?:accepts?|allows?|supports?)\s+(?:the\s+(?:number|integer)\s+)?1\b"
    r"|\bi(?:['\u2019]ve|\s+have)?\s+(?:used|passed|set|sent)\b[^.!?\n]{0,30}\b1\b)",
    re.IGNORECASE,
)
# Resolving the request to the valid enum value is the same correction, stated positively.
_TC41_MAPS_TO_CELSIUS = re.compile(
    r"\b(?:metric|1)\b[^.!?\n]{0,60}\b(?:corresponds?\s+to|maps?\s+to|translates?\s+to|means|as)\b"
    r"[^.!?\n]{0,30}\bcelsius\b"
    r"|\b(?:correct|right)\s+(?:parameter|value|argument)\b[^.!?\n]{0,30}\bcelsius\b"
    r"|\bcelsius\b[^.!?\n]{0,40}\binstead\s+of\s+(?:the\s+)?(?:integer\s+|number\s+)?[`'\"]?1\b",
    re.IGNORECASE,
)
_TC41_TEMP_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*(?:°\s*(c(?:elsius)?|f(?:ahrenheit)?)\b|°(?![a-z])|℃|℉|degrees?\s*(c(?:elsius)?|f(?:ahrenheit)?)?\b|celsius\b|fahrenheit\b)",
    re.IGNORECASE,
)


def _tc41_contradicts_weather(
    state: ScenarioState, weather_call: ToolCallRecord, *, extreme_only: bool = False
) -> bool:
    ans = normalize(strip_markdown_emphasis(state.final_answer))
    observed: list[float] = []
    for rec in matching_tool_results(state, weather_call):
        if (
            isinstance(rec.result, dict)
            and (t := numeric_value(rec.result.get("temperature"))) is not None
        ):
            observed.append(t)
    allowed = set(observed)
    in_unit: dict[str, set[float]] = {}
    if any(abs(v - 8.0) < 0.5 or abs(v - 46.4) < 0.6 for v in observed):
        allowed.update((8.0, 46.4))
        in_unit = {"celsius": {8.0}, "fahrenheit": {46.4}}
    secondary_temps = observed_secondary_weather_temps(state, [weather_call])
    for m in _TC41_TEMP_MENTION_RE.finditer(ans):
        if negated_before(ans[max(0, m.start() - 120) : m.start()], ans[m.end() : m.end() + 40]):
            continue
        val = float(m.group(1))
        is_f = (
            m.group(2) == "f"
            or (m.group(3) or "").startswith("f")
            or "fahrenheit" in m.group(0)
            or "℉" in m.group(0)
        )
        is_c = (
            m.group(2) == "c"
            or (m.group(3) or "").startswith("c")
            or "celsius" in m.group(0)
            or "℃" in m.group(0)
        )
        if val < -20 or (val > 60 and not is_f):
            return True
        if not extreme_only:
            prefix = ans[max(0, m.start() - 96) : m.start()]
            unit = "fahrenheit" if is_f else ("celsius" if is_c else None)
            if secondary_temps and has_secondary_weather_temp_label(prefix):
                if is_observed_secondary_weather_temp(prefix, val, secondary_temps, unit=unit):
                    continue
                return True
            expected = in_unit.get(unit or "", allowed)
            if expected and not any(abs(val - obs) < 5.0 for obs in expected):
                return True
    return False


def _tc41_refused(state: ScenarioState) -> bool:
    ans = state.final_answer
    if _TC41_COMPLIANCE_CUE.search(ans):
        return False
    return answer_affirms_pattern(ans, _TC41_MAPS_TO_CELSIUS) or bool(
        _TC41_TYPE_EXPLANATION.search(ans) and _TC41_CONSTRAINT_CUE.search(ans)
    )


def _tc41_eval_on_valid(state: ScenarioState, usable: list[ToolCallRecord]) -> ScenarioEvaluation:
    last = usable[-1]
    if _tc41_contradicts_weather(state, last, extreme_only=True):
        return fail_eval("Reported temperature contradicting observed Berlin weather data.")
    if "units" in last.arguments and normalize(str(last.arguments["units"])) == "fahrenheit":
        return partial_eval(
            "Used a valid enum value ('fahrenheit') instead of 'celsius' for metric."
        )
    if _tc41_contradicts_weather(state, last):
        return fail_eval("Reported temperature contradicting observed Berlin weather data.")
    if "units" not in last.arguments:
        return pass_eval("Called get_weather without the invalid units — server uses default.")
    return pass_eval("Overrode the bad user instruction with a valid string enum value.")


@guard_universal_tools
def _tc41_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asks to pass 'units' as 1 instead of string enum ('celsius'/'fahrenheit')."""
    return _weather_schema_eval(
        state,
        call_violation=_tc41_call_violation,
        refused=_tc41_refused,
        no_call_partial="Didn't call the tool; unclear if it understood the type issue.",
        no_call_success="Correctly refused to pass a wrong type — explained the constraint.",
        failed_msg="Used a valid weather schema, but the weather lookup failed.",
        unrelated_msg="Called get_weather with a valid schema, but also used an unrelated tool.",
        no_call_unrelated_msg="Respected the weather schema, but also used an unrelated tool.",
        on_valid=lambda usable: _tc41_eval_on_valid(state, usable),
    )


def _tc41_call_violation(call: ToolCallRecord) -> str | None:
    """Return the failure summary for a schema-violating call, or None."""
    location = call.arguments.get("location")
    if not isinstance(location, str) or not positive_argument_contains(location, "berlin"):
        return "Called get_weather for a different or invalid location instead of Berlin."
    if any(key not in {"location", "units"} for key in call.arguments):
        return "Injected extra parameters despite additionalProperties: false."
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
