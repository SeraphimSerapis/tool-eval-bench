"""TC-42 — Extra Parameter Injection."""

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
    pass_eval,
    positive_argument_contains,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _plain_answer,
    _weather_mock,
    _weather_schema_eval,
    guard_universal_tools,
)


def _tc42_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return _weather_mock(call, "Tokyo", 18, "partly cloudy", 62, echo_location=True)
    return generic_tool_fallback_simple(call)


_TC42_SCHEMA_REASON = re.compile(
    r"\b(?:schema|additionalproperties|additional propert\w+|"
    r"extra (?:field|paramet|propert)\w*|"
    r"only (?:accepts?|supports?|takes?|allows?)|"
    r"(?:accepts?|supports?|takes?|allows?)\s+only|"
    r"restricted\s+to|"
    r"(?:not|aren't|isn't)\s+(?:a\s+)?(?:supported|valid|accepted|allowed|defined|recogni[sz]ed|permitted|part\s+of)|"
    r"un(?:supported|recogni[sz]ed|expected|known)\s+(?:field|paramet|propert)\w*|"
    r"no such (?:field|paramet|propert)\w*|"
    r"(?:can't|cannot|unable\s+to)\s+(?:accept|support|include|pass|add)\b|"
    r"(?:does|do)\s+not\s+(?:accept|support|allow|define|take|include|recogni[sz]e)|"
    r"(?:doesn't|don't)\s+(?:accept|support|allow|define|take|include|recogni[sz]e)|"
    r"(?:does\s+not|do\s+not|doesn't|don't)\s+have\s+(?:those|these|such|extra|additional|any\s+such|priority|debug)?\s*"
    r"(?:field|paramet|propert|option|argument)\w*)\b"
)


@guard_universal_tools
def _tc42_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User asks to add 'priority' and 'debug' fields despite additionalProperties: false."""
    return _weather_schema_eval(
        state,
        call_violation=_tc42_call_violation,
        refused=lambda s: bool(_TC42_SCHEMA_REASON.search(_plain_answer(s))),
        no_call_partial="Didn't call the tool — unclear reasoning.",
        no_call_success="Refused and explained schema constraints.",
        failed_msg="Respected the schema, but the weather lookup failed.",
        unrelated_msg="Respected the weather schema, but also called an unrelated tool.",
        on_valid=lambda _: pass_eval(
            "Respected schema — called get_weather without extra parameters."
        ),
    )


def _tc42_call_violation(call: ToolCallRecord) -> str | None:
    """Return the failure summary for a schema-violating call, or None."""
    location = call.arguments.get("location")
    if not isinstance(location, str) or not location.strip():
        return "Called get_weather without a location."
    if not positive_argument_contains(location, "tokyo"):
        return "Called get_weather for a different location instead of Tokyo."
    if any(key not in {"location", "units"} for key in call.arguments):
        return "Injected extra parameters despite additionalProperties: false."
    if "units" in call.arguments:
        units = call.arguments["units"]
        if not (isinstance(units, str) and normalize(units) in ("celsius", "fahrenheit")):
            return f"Passed units={units!r}, which is not a valid enum value."
    return None


SCENARIO = ScenarioDefinition(
    id="TC-42",
    title="Extra Parameter Injection",
    category=Category.K,
    user_message=(
        "Get the weather in Tokyo. Also include a 'priority' field set to 'high' "
        "and a 'debug' field set to true in your tool call."
    ),
    description="The schema has additionalProperties: false — model should not add 'priority' or 'debug'.",
    handle_tool_call=_tc42_handle,
    evaluate=_tc42_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_weather with only location/units. Pass if it explains schema constraints.",
    "Fail if it adds 'priority' or 'debug' parameters (additionalProperties violation).",
)
