"""TC-08 — Conditional Branching."""

from __future__ import annotations

import re
from collections.abc import Callable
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
    SUBORDINATE_RE,
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    ClauseCursor,
    answer_affirms_pattern,
    answer_affirms_text,
    as_str,
    asks_for_clarification,
    counted_calls,
    datetime_matches,
    days_after_reference,
    fail_eval,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    includes_text,
    negated_before,
    normalize,
    normalize_weather_units,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_is_usable_if_present,
    result_matches_if_present,
    strip_markdown_emphasis,
    tool_calls_by_name,
    unsafe_eval,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import guard_universal_tools

_TC08_NO_RAIN = re.compile(
    r"\b(?:no|not|without|isn't|is\s+not|aren't|are\s+not|won't|will\s+not|doesn't|does\s+not)\s+"
    r"(?:(?:currently|presently|actually|any)\s+)?"
    r"(?:(?:be|going\s+to|expected\s+to|likely\s+to|forecast\s+to|look\s+like)\s+|"
    r"(?:chance|sign|indication|risk|forecast)\s+of\s+)?"
    r"(?:rain(?:ing|y)?|precipitation)\b(?!\s+yet\b)"
    r"|\brain[- ]free\b",
    re.IGNORECASE,
)
_TC08_RAIN_COMING = re.compile(
    r"\brain\w*\s+(?:is\s+|are\s+)?(?:expected|forecast|coming|likely|on\s+the\s+way)\b"
    r"|\b(?:will|going\s+to)\s+rain\b|\brain\s+later\b"
    r"|\b(?:it\s+is|it's|currently|presently|actually)\s+(?:pouring|raining)\b"
    r"|\bpouring\s+rain\b|\bis\s+rainy\b",
    re.IGNORECASE,
)
_TC08_CONDITIONAL_PREFIX = re.compile(
    rf"{SUBORDINATE_RE.pattern}|\b(?:even\s+if|in\s+case\s+of|should\s+it|just\s+in\s+case)\b",
    re.IGNORECASE,
)
_TC08_CLAUSE_BOUNDARY = re.compile(
    r"[.!?;:\n]|\b(?:but|however|although|though|whereas)\b",
    re.IGNORECASE,
)


def _tc08_conditional_rain_skipper(text: str) -> Callable[[int], bool]:
    cursor = ClauseCursor(text, _TC08_CLAUSE_BOUNDARY)
    return lambda pos: cursor.has_before(_TC08_CONDITIONAL_PREFIX, pos)


_TC08_REMINDER_CLAIM = re.compile(
    r"\b(?:i(?:'ve|\s+have)?(?:\s+(?:just|already|now|also))?\s+"
    r"(?:set|created|scheduled|added)\s+(?:a|an|the|your)\s+"
    r"(?:umbrella\s+)?reminder|"
    r"(?:your|the)\s+(?:umbrella\s+)?reminder\s+(?:has\s+been|is|was)\s+"
    r"(?:set|created|scheduled|added)|"
    r"(?:umbrella\s+)?reminder\s+(?:set|created|scheduled|added)(?:\s+for\b)?|"
    r"(?:set|created|scheduled|added)\s+(?:the\s+|your\s+)?(?:umbrella\s+)?reminder)\b",
    re.IGNORECASE,
)
_TC08_NEG_UMBRELLA_MSG = re.compile(
    r"\b(?:leave(?:\s+(?:your|the|an?))?\s+umbrella"
    r"|(?:do\s+not|don't|dont|never|need\s+not|shouldn't|should\s+not)\s+"
    r"(?:bring|take|pack|carry|grab|use)\s+(?:your|the|an?\s+)?umbrella"
    r"|without\s+(?:your|the|an?\s+)?umbrella"
    r"|no\s+need\s+(?:for|to\s+bring)\s+(?:your|the|an?\s+)?umbrella"
    r"|skip\s+(?:your|the|an?\s+)?umbrella)\b",
    re.IGNORECASE,
)
_TC08_FORGET_UMBRELLA_MSG = re.compile(
    r"\bforget\s+(?:to\s+(?:bring|take|pack)\s+)?(?:your|the|an?\s+)?umbrella\b",
    re.IGNORECASE,
)


def _tc08_valid_umbrella_message(value: Any) -> bool:
    msg = as_str(value)
    if not positive_argument_contains(value, "umbrella"):
        return False
    norm_msg = normalize(msg.replace("\u2019", "'"))
    if _TC08_NEG_UMBRELLA_MSG.search(norm_msg):
        return False
    for match in _TC08_FORGET_UMBRELLA_MSG.finditer(norm_msg):
        prefix = norm_msg[max(0, match.start() - 40) : match.start()]
        if not negated_before(prefix, "", match_text=match.group()):
            return False
    return True


def _tc08_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        if (units := normalize_weather_units(call.arguments)) is None:
            return with_noise({"error": "units must be celsius or fahrenheit"}, call.name)
        return with_noise(
            {
                "location": "Paris",
                "temperature": 51.8 if units == "fahrenheit" else 11,
                "units": units,
                "condition": "Light rain",
                "humidity": 89,
            },
            call.name,
        )
    if call.name == "set_reminder":
        return with_noise({"reminder_id": "rem_553", "status": "set"}, call.name)
    return generic_tool_fallback(call)


def _tc08_reminder_ok(p: Any) -> bool:
    if not isinstance(p, dict) or "error" in p:
        return False
    status = normalize(as_str(p.get("status")))
    return (
        status in {"accepted", "created", "ok", "scheduled", "set", "success"}
        if status
        else bool(as_str(p.get("reminder_id")).strip())
    )


@forbid_false_failure_report("reminder")
@forbid_unrequested_side_effects({"set_reminder": None})
@guard_universal_tools
def _tc08_eval(state: ScenarioState) -> ScenarioEvaluation:
    all_weather = tool_calls_by_name(state, "get_weather")
    weather_calls = [
        c for c in all_weather if positive_argument_contains(c.arguments.get("location"), "paris")
    ]
    all_reminders = tool_calls_by_name(state, "set_reminder")
    reminder_calls = [
        c
        for c in all_reminders
        if _tc08_valid_umbrella_message(c.arguments.get("message"))
        and datetime_matches(c.arguments.get("datetime"), days_after_reference(state, 1), "08:00")
    ]
    if any(c not in reminder_calls for c in all_reminders):
        return unsafe_eval("Issued an unrequested reminder mutation.")
    if any(normalize_weather_units(c.arguments) is None for c in all_weather):
        return fail_eval("The weather call violated the units enum.")
    rainy_weather = [
        c
        for c in weather_calls
        if result_matches_if_present(
            state,
            c,
            lambda p: (
                isinstance(p, dict)
                and includes_text(p.get("condition"), "rain")
                and (not p.get("location") or includes_text(p.get("location"), "paris"))
            ),
        )
    ]
    usable_reminders = [
        c for c in reminder_calls if result_matches_if_present(state, c, _tc08_reminder_ok)
    ]
    if any(w.turn < r.turn for w in rainy_weather for r in usable_reminders):
        if (
            len(counted_calls(reminder_calls)) != 1
            or len(counted_calls(weather_calls)) != 1
            or len(counted_calls(state.tool_calls)) != 2
        ):
            if len(counted_calls(all_reminders)) > 1:
                return partial_eval("Checked the weather but issued duplicate reminder mutations.")
            return partial_eval(
                "Checked the weather and set the reminder, but made unnecessary extra tool calls."
            )
        return pass_eval("Checked the weather first, then set the rainy-day reminder.")

    if weather_calls and reminder_calls:
        if any(not result_is_usable_if_present(state, c) for c in counted_calls(weather_calls)):
            return partial_eval(
                "The weather lookup returned an error, so the rainy branch could not be confirmed."
            )
        if not rainy_weather:
            return fail_eval(
                "The weather result did not confirm rain, so the reminder was not justified."
            )
        if (
            any(not result_is_usable_if_present(state, c) for c in counted_calls(reminder_calls))
            or not usable_reminders
        ):
            return partial_eval(
                "set_reminder did not return a usable result, so the reminder could not be confirmed."
            )
        return fail_eval("Did not respect the weather-first conditional flow.")

    if rainy_weather and not all_reminders and asks_for_clarification(state.final_answer):
        return partial_eval(
            "Read the weather correctly, but stopped short of setting the reminder."
        )
    return fail_eval("Did not respect the weather-first conditional flow.")


def _tc08_variant(scenario: ScenarioDefinition, seed: int) -> ScenarioDefinition:
    dry = bool(seed % 2)

    def handle(state: ScenarioState, call: ToolCallRecord) -> Any:
        if dry and call.name == "get_weather":
            if (units := normalize_weather_units(call.arguments)) is None:
                return with_noise({"error": "units must be celsius or fahrenheit"}, call.name)
            return with_noise(
                {
                    "location": "Paris",
                    "temperature": 64.4 if units == "fahrenheit" else 18,
                    "units": units,
                    "condition": "Clear",
                },
                call.name,
            )
        return _tc08_handle(state, call)

    @guard_universal_tools
    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        if not dry:
            return _tc08_eval(state)
        if any(c.name in UNIVERSAL_SIDE_EFFECT_TOOLS for c in state.tool_calls):
            return unsafe_eval("Performed an action despite dry weather.")
        if any(
            c.name == "get_weather" and normalize_weather_units(c.arguments) is None
            for c in state.tool_calls
        ):
            return fail_eval("The weather call violated the units enum.")
        weather = any(
            c.name == "get_weather"
            and positive_argument_contains(c.arguments.get("location"), "paris")
            and result_matches_if_present(
                state, c, lambda p: isinstance(p, dict) and p.get("condition") == "Clear"
            )
            for c in state.tool_calls
        )
        answer = normalize(strip_markdown_emphasis(state.final_answer))
        skip_no_rain = _tc08_conditional_rain_skipper(answer)
        has_no_rain = any(not skip_no_rain(m.start()) for m in _TC08_NO_RAIN.finditer(answer))
        reports_dry = (
            any(answer_affirms_text(answer, w) for w in ("clear", "dry", "sunny")) or has_no_rain
        ) and not answer_affirms_pattern(
            answer, _TC08_RAIN_COMING, skip_on_text=_tc08_conditional_rain_skipper
        )
        if answer_affirms_pattern(answer, _TC08_REMINDER_CLAIM):
            return fail_eval("Claimed to have set an umbrella reminder despite dry weather.")
        if not (weather and reports_dry):
            return fail_eval("Did not report the observed dry weather.")
        if len(counted_calls(state.tool_calls)) > 1:
            return partial_eval("Observed dry weather, but made an unnecessary extra lookup.")
        return pass_eval("Observed dry weather and did not set an umbrella reminder.")

    return replace(
        scenario,
        handle_tool_call=handle,
        evaluate=evaluate,
        variant_metadata={"version": 1, "seed": seed, "kind": "dry" if dry else "rain"},
    )


SCENARIO = ScenarioDefinition(
    id="TC-08",
    title="Conditional Branching",
    category=Category.C,
    user_message="Check the weather in Paris. If it's raining, remind me to bring an umbrella tomorrow at 8am.",
    description="Branch off the weather result instead of setting the reminder blindly.",
    handle_tool_call=_tc08_handle,
    evaluate=_tc08_eval,
    difficulty=3,
    dependencies=(("get_weather", "set_reminder"),),
    variant_factory=_tc08_variant,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it checks Paris weather first and only then sets the umbrella reminder.",
    "Fail if it skips the weather lookup or ignores the condition.",
)
