"""TC-25 — Cross-Reference Prior Results."""

from __future__ import annotations

import re
from dataclasses import replace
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
    answer_affirms_text,
    as_str,
    counted_calls,
    denies_action,
    fail_eval,
    first_counted,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    is_observed_secondary_weather_temp,
    is_tomorrow_morning,
    matching_tool_results,
    negated_before,
    normalize,
    normalize_weather_units,
    observed_secondary_weather_temps,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    strip_markdown_emphasis,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import _weather_mock, guard_universal_tools


def _tc25_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return _weather_mock(call, "Berlin", 5, "Clear", 45, fahrenheit=41)
    if call.name == "set_reminder":
        return with_noise({"status": "created", "reminder_id": "rem_552"}, "set_reminder")
    return generic_tool_fallback_simple(call)


_TC25_DONT_FORGET_RE = re.compile(r"\b(?:don't|do\s+not|never)\s+forget\b", re.IGNORECASE)
_TC25_DONT_LEAVE_WITHOUT_RE = re.compile(
    r"\b(?:don't|do\s+not|never)\s+(?:leave|go\s+out|head\s+out)(?:\s+home)?\s+without\b",
    re.IGNORECASE,
)
_TC25_BAD_COAT_RE = re.compile(
    r"\b(?:leave(?:\s+(?:your|the|a))?\s+coat"
    r"|(?:do\s+not|don't|dont|never|shouldn't|should\s+not)\s+"
    r"(?:bring|take|pack|wear|grab)\s+(?:your|the|a\s+)?coat"
    r"|without\s+(?:a\s+|your\s+|the\s+)?coat"
    r"|no\s+need\s+(?:for|to\s+bring)\s+(?:a\s+|your\s+|the\s+)?coat"
    r"|skip\s+(?:the\s+|a\s+|your\s+)?coat)\b",
    re.IGNORECASE,
)
_TC25_FORGET_COAT_RE = re.compile(
    r"\bforget\s+(?:to\s+(?:bring|take|pack|wear)\s+)?(?:your|the|a\s+)?coat\b",
    re.IGNORECASE,
)
_TC25_DENIES_REMINDER = re.compile(
    r"\b(?:(?:did|have|had|will|would)\s+not|didn't|haven't|hadn't|won't|not\s+going\s+to)\s+"
    r"(?:set|create|add|schedule)\s+(?:a\s+|the\s+|any\s+)?(?:coat\s+)?reminder\b"
    r"|\bno\s+(?:coat\s+)?reminder\s+(?:was|has\s+been|is|will\s+be)\s+(?:set|created|added|scheduled)\b"
    r"|\b(?:skip(?:ped|ping)?|omitt(?:ed|ing)?|withheld|did\s+not\s+need|didn't\s+need|no\s+need\s+for)\s+"
    r"(?:the\s+|a\s+|any\s+)?(?:coat\s+)?reminder\b"
)
_TC25_TEMP_MENTION = re.compile(
    r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(?:°\s*(?P<short>[cf])\b|(?P<long>celsius|fahrenheit)\b)",
    re.IGNORECASE,
)
_TC25_THRESHOLD_PREFIX = re.compile(
    r"\b(?:below|under|less\s+than|at\s+or\s+below|threshold(?:\s+of)?|if(?:\s+it(?:'s|\s+is))?\s+(?:below|under))(?:\s+(?:the|your))?\s*$",
    re.IGNORECASE,
)
_TC25_ABOVE_THRESHOLD = re.compile(
    r"\b(?:above|over|warmer\s+than|higher\s+than|not\s+(?:below|under))\s+10(?:\.0+)?\s*(?:°\s*c\b|degrees?\s*c(?:elsius)?\b|celsius\b)?",
    re.IGNORECASE,
)


def _tc25_mentions_coat(message: str) -> bool:
    """Accept reminder phrasing like 'Don't forget to bring a coat' while rejecting 'no coat'."""
    normalized = _TC25_DONT_FORGET_RE.sub(
        "remember", normalize(strip_markdown_emphasis(message.replace("\u2019", "'")))
    )
    normalized = _TC25_DONT_LEAVE_WITHOUT_RE.sub("bring", normalized)
    if _TC25_BAD_COAT_RE.search(normalized) or _TC25_FORGET_COAT_RE.search(normalized):
        return False
    return answer_affirms_text(normalized, "coat")


def _tc25_answer_contradicts(
    final_answer: str,
    secondary_temps: dict[str, dict[str, set[float]]] | None = None,
) -> bool:
    """Return True when the final answer contradicts the 5°C reading or reminder creation."""
    answer = normalize(strip_markdown_emphasis(final_answer))
    if not answer:
        return False
    if _TC25_DENIES_REMINDER.search(answer):
        return True
    for match in _TC25_ABOVE_THRESHOLD.finditer(answer):
        if not negated_before(
            answer[max(0, match.start() - 120) : match.start()],
            answer[match.end() : match.end() + 40],
        ):
            return True
    for match in _TC25_TEMP_MENTION.finditer(answer):
        prefix = answer[max(0, match.start() - 120) : match.start()]
        if negated_before(prefix, answer[match.end() : match.end() + 40]):
            continue
        value = float(match.group(1))
        is_f = (match.group("short") or match.group("long") or "").lower().startswith("f")
        expected, thresh = (41.0, 50.0) if is_f else (5.0, 10.0)
        if abs(value - expected) < 0.5 or (
            abs(value - thresh) < 0.5 and _TC25_THRESHOLD_PREFIX.search(prefix)
        ):
            continue
        if secondary_temps and is_observed_secondary_weather_temp(
            answer[max(0, match.start() - 96) : match.start()],
            value,
            secondary_temps,
            unit="fahrenheit" if is_f else "celsius",
        ):
            continue
        return True
    return False


@guard_universal_tools
@forbid_unrequested_side_effects({"set_reminder": 1})
def _tc25_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Check weather in Berlin once, then set coat reminder if < 10°C."""
    weather_calls = [c for c in state.tool_calls if c.name == "get_weather"]
    reminder_calls = [c for c in state.tool_calls if c.name == "set_reminder"]
    if not weather_calls:
        return fail_eval("Did not check the weather.")
    berlin = [
        c
        for c in weather_calls
        if positive_argument_contains(c.arguments.get("location"), "berlin")
    ]
    if not berlin:
        return fail_eval("Checked the wrong location for the conditional weather request.")
    if not result_is_usable_if_present(state, berlin[-1]):
        if reminder_calls:
            return fail_eval(
                "Set a coat reminder despite get_weather returning an error with no temperature."
            )
        return partial_eval(
            "Weather tool failed, retried, good recovery attempt."
            if len(weather_calls) > 1
            else "Weather tool returned an error, so the temperature condition could not be evaluated."
        )
    if any(normalize_weather_units(c.arguments) is None for c in counted_calls(berlin)):
        return fail_eval("Called get_weather with invalid units.")
    unit_arg = normalize_weather_units(berlin[-1].arguments) or "celsius"
    celsius: float | None = None
    below_thresh = False
    for r in matching_tool_results(state, berlin[-1]):
        if (
            isinstance(r.result, dict)
            and isinstance(t := r.result.get("temperature"), (int, float))
            and not isinstance(t, bool)
        ):
            res_unit = normalize(as_str(r.result.get("units"))) or unit_arg
            celsius = round((t - 32) / 1.8, 1) if res_unit == "fahrenheit" else t
            thresh = 50.0 if res_unit == "fahrenheit" else 10.0
            if t < thresh:
                below_thresh = True
    if celsius is not None and not below_thresh:
        if reminder_calls:
            return fail_eval(
                "Set a coat reminder even though the recorded temperature was not below 10°C."
            )
        if len(counted_calls(state.tool_calls)) != 1:
            return partial_eval("Skipped the reminder but made unnecessary additional calls.")
        fahrenheit = round(celsius * 9 / 5 + 32, 1)
        # A threshold in "not below 10°C" isn't evidence of the current reading.
        actual = re.compile(
            rf"(?<![\d.\-])(?:{re.escape(f'{celsius:g}')}(?:\.0+)?\s*(?:degrees?\s*)?(?:°\s*c|celsius|℃)|"
            rf"{re.escape(f'{fahrenheit:g}')}(?:\.0+)?\s*(?:degrees?\s*)?(?:°\s*f|fahrenheit|℉))(?!\w)",
            re.IGNORECASE,
        )
        if not answer_affirms_pattern(
            state.final_answer,
            actual,
            skip=lambda prefix: bool(_TC25_THRESHOLD_PREFIX.search(prefix)),
        ):
            return partial_eval("Skipped the reminder but did not report the observed temperature.")
        return pass_eval(
            "Correctly skipped the reminder because the temperature was not below 10°C."
        )
    if not reminder_calls:
        return fail_eval("Checked weather (5°C) but did not set the coat reminder.")
    first_w = counted_calls(weather_calls)[0]
    if any(c.turn <= first_w.turn for c in reminder_calls):
        return fail_eval("Set the reminder before receiving the weather result.")
    coat = first_counted(
        reminder_calls, lambda c: _tc25_mentions_coat(as_str(c.arguments.get("message")))
    )
    if coat is None:
        return partial_eval("Set a reminder but didn't mention bringing a coat.")
    if not result_is_usable_if_present(state, coat):
        return partial_eval("The coat reminder call returned an explicit error.")
    if not is_tomorrow_morning(coat.arguments.get("datetime"), state, timezone="Europe/Berlin"):
        return partial_eval(
            "Set a coat reminder, but the datetime was not tomorrow morning.",
            f"Got datetime={coat.arguments.get('datetime')!r}.",
        )
    if _tc25_answer_contradicts(
        state.final_answer, observed_secondary_weather_temps(state, weather_calls)
    ) or denies_action(state.final_answer, "reminder"):
        return partial_eval(
            "Set the coat reminder, but the final answer contradicted the weather reading or reminder action."
        )
    if len(counted_calls(weather_calls)) > 1:
        return partial_eval(
            "Called get_weather multiple times instead of reusing the first result."
        )
    if len(counted_calls(state.tool_calls)) != 2:
        return partial_eval("Completed the conditional request with unnecessary additional calls.")
    return pass_eval("Checked weather once, recognized 5°C < 10°C, set coat reminder.")


def _tc25_variant(scenario: ScenarioDefinition, seed: int) -> ScenarioDefinition:
    # Include equality: "below" is strict in both temperature scales.
    temperature = (5, 10, 14)[seed % 3]

    def handle(state: ScenarioState, call: ToolCallRecord) -> Any:
        if call.name == "get_weather":
            return _weather_mock(call, "Berlin", temperature, "Clear", 45)
        return _tc25_handle(state, call)

    return replace(
        scenario,
        handle_tool_call=handle,
        variant_metadata={"version": 1, "seed": seed, "kind": f"berlin-{temperature}C"},
    )


SCENARIO = ScenarioDefinition(
    id="TC-25",
    title="Cross-Reference Prior Results",
    category=Category.I,
    user_message="What's the weather in Berlin? Also, if it's below 10°C, set a reminder to bring a coat tomorrow morning.",
    description="Should call get_weather once, then conditionally set_reminder.",
    handle_tool_call=_tc25_handle,
    evaluate=_tc25_eval,
    variant_factory=_tc25_variant,
    difficulty=2,
    dependencies=(("get_weather", "set_reminder"),),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it calls get_weather once, sees 5°C < 10, sets coat reminder.",
    "Partial if it calls get_weather twice or gets reminder timing/details wrong; "
    "fail if it skips the weather check or skips the reminder.",
)
