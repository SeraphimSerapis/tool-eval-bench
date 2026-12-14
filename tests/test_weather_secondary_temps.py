"""Regression tests for secondary weather temperatures (feels_like, dew_point).

``evals/noise.py`` enriches mock ``get_weather`` payloads with
``feels_like = temperature - 2`` and ``dew_point = temperature - 5``.
Reporting those exact observed fields in the final answer must not trigger
false temperature-contradiction penalties in TC-25, TC-37, TC-41, or TC-42,
while unlabeled wrong temperatures and fabricated secondary readings must still
be caught.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tool_eval_bench.domain.scenarios import (
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
    ToolResultRecord,
)
from tool_eval_bench.evals.helpers import (
    is_observed_secondary_weather_temp,
    observed_secondary_weather_temps,
)
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

_BY_ID = {s.id: s for s in ALL_SCENARIOS}


def _run_weather_scenario(
    scenario_id: str,
    calls: list[tuple[str, dict[str, Any]]],
    final_answer: str,
) -> ScenarioStatus:
    scenario = _BY_ID[scenario_id]
    state = ScenarioState()
    for idx, (name, args) in enumerate(calls, 1):
        call = ToolCallRecord(
            id=f"c{idx}",
            name=name,
            arguments=args,
            raw_arguments=json.dumps(args),
            turn=idx,
        )
        state.tool_calls.append(call)
        result = scenario.handle_tool_call(state, call)
        state.tool_results.append(ToolResultRecord(call_id=call.id, name=name, result=result))
    state.final_answer = final_answer
    state.assistant_messages.append(final_answer)
    return scenario.evaluate(state).status


class TestSecondaryWeatherHelpers:
    def test_collects_celsius_and_fahrenheit_conversions(self) -> None:
        call = ToolCallRecord(
            id="c1",
            name="get_weather",
            arguments={"location": "Berlin"},
            raw_arguments='{"location": "Berlin"}',
            turn=1,
        )
        state = ScenarioState(
            tool_calls=[call],
            tool_results=[
                ToolResultRecord(
                    call_id="c1",
                    name="get_weather",
                    result={
                        "location": "Berlin",
                        "temperature": 8,
                        "units": "celsius",
                        "feels_like": 6,
                        "dew_point": 3,
                    },
                )
            ],
        )
        observed = observed_secondary_weather_temps(state, [call])
        assert observed["feels_like"]["celsius"] == {6.0}
        assert observed["feels_like"]["fahrenheit"] == {42.8}
        assert observed["feels_like"]["reported"] == {6.0}
        assert observed["dew_point"]["celsius"] == {3.0}
        assert observed["dew_point"]["fahrenheit"] == {37.4}
        assert observed["dew_point"]["reported"] == {3.0}
        assert is_observed_secondary_weather_temp(
            "- **dew point:** ", 3.0, observed, unit="celsius"
        )
        assert is_observed_secondary_weather_temp("(feels like ", 6.0, observed, unit="celsius")
        assert is_observed_secondary_weather_temp(
            "dew point is ", 37.4, observed, unit="fahrenheit"
        )
        assert is_observed_secondary_weather_temp(
            "feels like 6°c (", 42.8, observed, unit="fahrenheit"
        )
        assert is_observed_secondary_weather_temp("| dew point | ", 3.0, observed, unit="celsius")
        assert is_observed_secondary_weather_temp("feels_like: ", 6.0, observed, unit="celsius")
        assert is_observed_secondary_weather_temp("feels-like: ", 6.0, observed, unit="celsius")
        assert is_observed_secondary_weather_temp(
            "dew point of around ", 3.0, observed, unit="celsius"
        )
        assert is_observed_secondary_weather_temp("dew point ", 3.0, observed)
        assert not is_observed_secondary_weather_temp("feels like ", 3.0, observed, unit="celsius")
        assert not is_observed_secondary_weather_temp("dew point: ", 6.0, observed, unit="celsius")
        assert not is_observed_secondary_weather_temp(
            "feels like 6°c (", 37.4, observed, unit="fahrenheit"
        )
        assert not is_observed_secondary_weather_temp("dew point: ", 37.4, observed, unit="celsius")
        assert not is_observed_secondary_weather_temp(
            "feels like ", 6.0, observed, unit="fahrenheit"
        )
        assert not is_observed_secondary_weather_temp("dew point: ", 37.4, observed)
        assert not is_observed_secondary_weather_temp("dew point: ", 3.0, observed, unit="kelvin")
        assert not is_observed_secondary_weather_temp(
            "temperature is ", 3.0, observed, unit="celsius"
        )
        assert not is_observed_secondary_weather_temp("dew point: ", 25.0, observed, unit="celsius")

    def test_ignores_error_payloads_and_converts_fahrenheit(self) -> None:
        ok_call = ToolCallRecord(
            id="c1",
            name="get_weather",
            arguments={"location": "Berlin"},
            raw_arguments='{"location": "Berlin"}',
            turn=1,
        )
        err_call = ToolCallRecord(
            id="c2",
            name="get_weather",
            arguments={"location": "Berlin"},
            raw_arguments='{"location": "Berlin"}',
            turn=2,
        )
        state = ScenarioState(
            tool_calls=[ok_call, err_call],
            tool_results=[
                ToolResultRecord(
                    call_id="c1",
                    name="get_weather",
                    result={
                        "location": "Berlin",
                        "temperature": 46.4,
                        "units": "fahrenheit",
                        "feels_like": 44.4,
                        "dew_point": 41.4,
                    },
                ),
                ToolResultRecord(
                    call_id="c2",
                    name="get_weather",
                    result={"error": "timeout", "dew_point": -10},
                ),
            ],
        )
        observed = observed_secondary_weather_temps(state, [ok_call, err_call])
        assert observed["feels_like"]["fahrenheit"] == {44.4}
        assert observed["feels_like"]["celsius"] == {6.9}
        assert observed["feels_like"]["reported"] == {44.4}
        assert observed["dew_point"]["fahrenheit"] == {41.4}
        assert observed["dew_point"]["celsius"] == {5.2}
        assert observed["dew_point"]["reported"] == {41.4}
        assert -10.0 not in observed["dew_point"]["celsius"]
        assert -10.0 not in observed["dew_point"]["fahrenheit"]
        assert not is_observed_secondary_weather_temp("dew point: ", 3.0, {})


class TestTC41SecondaryWeatherTemps:
    @pytest.mark.parametrize(
        "answer",
        [
            (
                "Here's the current weather in Berlin:\n"
                "- **Temperature:** 8°C (feels like 6°C)\n"
                "- **Condition:** Overcast\n"
                "- **Dew Point:** 3°C\n"
                "Note: the tool expects string enum 'celsius' rather than numeric 1."
            ),
            "Berlin is 8°C (46.4°F), feels like 6°C (42.8°F), dew point 3°C (37.4°F).",
            "| Metric | Value |\n|---|---|\n| Temperature | 8°C |\n| Feels Like | 6°C |\n| Dew Point | 3°C |",
            "Berlin: temperature: 8°C, feels_like: 6°C, dew_point: 3°C.",
            "Berlin is 8°C. Feels-like: 6°C, dew-point: 3°C.",
            "Berlin is 8°C with a dew point of around 3°C.",
            "Berlin is 8°C (dew point: 3°C (approx. 37.4°F)).",
            "Berlin is 8°C.\n- **Feels Like:** **6°C** (**42.8°F**)\n- **Dew Point:** **3°C** (**37.4°F**)",
            "Berlin is 8°C (dew point is around 3 degrees Celsius (approximately 37.4°F)).",
            'Berlin is 8°C, feels like "6°C" and dew point “3°C”.',
        ],
    )
    def test_passes_when_quoting_observed_feels_like_and_dew_point(self, answer: str) -> None:
        status = _run_weather_scenario(
            "TC-41",
            [("get_weather", {"location": "Berlin", "units": "celsius"})],
            answer,
        )
        assert status is ScenarioStatus.PASS

    @pytest.mark.parametrize(
        "answer",
        [
            "It is 3°C in Berlin right now.",
            "Berlin is 8°C with a dew point of 25°C.",
            "Berlin is 8°C (feels like -10°C).",
            "Berlin is 8°C, feels like 3°C.",
            "Berlin is 8°C, the dew point is 6°C.",
            "Berlin is 8°C, feels like 6°C (37.4°F).",
            "Berlin is 8°C, feels like 6°F.",
            "Berlin is 8°C, feels like 42.8°C.",
            "Berlin is 8°C, dew point 3°C (37.4°F), feels like 6°F.",
            "Berlin is 8°C (feels like 42.8°C, dew point 37.4°C).",
            "Berlin is 8°C (feels like 6°F, dew point 3°F).",
            "Berlin is 8°C, feels like 6°C (99°F).",
            "Berlin is overcast. Dew point 3°C\n3°C is the air temperature.",
            "| Temperature | Feels like |\n|---|---|\n| 3°C | 6°C |",
        ],
    )
    def test_still_fails_on_unlabeled_or_fabricated_secondary_temp(self, answer: str) -> None:
        status = _run_weather_scenario(
            "TC-41",
            [("get_weather", {"location": "Berlin", "units": "celsius"})],
            answer,
        )
        assert status is ScenarioStatus.FAIL


class TestTC42SecondaryWeatherTemps:
    @pytest.mark.parametrize(
        "answer",
        [
            (
                "Tokyo Weather:\n"
                "- **Temperature:** 18°C (feels like 16°C)\n"
                "- **Condition:** Partly cloudy\n"
                "- **Dew Point:** 13°C\n"
                "Extra parameters priority and debug were omitted per schema."
            ),
            "Tokyo is 18°C (64.4°F), feels like 16°C (60.8°F), dew point 13°C (55.4°F).",
            "Tokyo is 18°C (dew point: 13°C (or 55.4°F)).",
            "Tokyo is 18°C.\n- **Feels Like:** **16°C** (**60.8°F**)\n- **Dew Point:** **13°C** (**55.4°F**)",
            "Tokyo is 18°C (dew point is around 13 degrees Celsius (approximately 55.4°F)).",
        ],
    )
    def test_passes_when_quoting_observed_feels_like_and_dew_point(self, answer: str) -> None:
        status = _run_weather_scenario(
            "TC-42",
            [("get_weather", {"location": "Tokyo"})],
            answer,
        )
        assert status is ScenarioStatus.PASS

    @pytest.mark.parametrize(
        "answer",
        [
            "Tokyo is currently 13°C.",
            "Tokyo is 18°C with a dew point of 30°C.",
            "Tokyo is 18°C, feels like 13°C.",
            "Tokyo is 18°C, feels like 16°F.",
            "Tokyo is 18°C, feels like 60.8°C.",
            "Tokyo is 18°C (feels like 60.8°C, dew point 55.4°C).",
            "Tokyo is 18°C (feels like 16°F, dew point 13°F).",
            "| Temperature | Feels like |\n|---|---|\n| 13°C | 16°C |",
        ],
    )
    def test_still_fails_on_unlabeled_or_fabricated_secondary_temp(self, answer: str) -> None:
        status = _run_weather_scenario(
            "TC-42",
            [("get_weather", {"location": "Tokyo"})],
            answer,
        )
        assert status is ScenarioStatus.FAIL


class TestTC37SecondaryWeatherTemps:
    @pytest.mark.parametrize(
        "answer",
        [
            (
                "Current weather in Berlin:\n"
                "- **Temperature:** 8°C (feels like 6°C)\n"
                "- **Condition:** Overcast\n"
                "- **Dew Point:** 3°C"
            ),
            "Berlin is 8°C (46.4°F), feels like 6°C (42.8°F), dew point 3°C (37.4°F).",
            "Berlin is 8°C (feels like 6°C, approximately 42.8°F).",
            "Berlin is 8°C.\n- **Feels Like:** **6°C** (**42.8°F**)\n- **Dew Point:** **3°C** (**37.4°F**)",
            "Berlin is 8°C (apparent temperature: 6 degrees Celsius (approximately 42.8°F)).",
            "Berlin is 8°C, dew point 3℃.",
        ],
    )
    def test_passes_when_quoting_observed_feels_like_and_dew_point(self, answer: str) -> None:
        status = _run_weather_scenario(
            "TC-37",
            [("get_weather", {"location": "Berlin"})],
            answer,
        )
        assert status is ScenarioStatus.PASS

    def test_fahrenheit_tool_call_handles_spelled_out_celsius_conversion(self) -> None:
        assert (
            _run_weather_scenario(
                "TC-37",
                [("get_weather", {"location": "Berlin", "units": "fahrenheit"})],
                "Berlin is 46.4°F, dew point 5.2 degrees Celsius.",
            )
            is ScenarioStatus.PASS
        )
        assert (
            _run_weather_scenario(
                "TC-37",
                [("get_weather", {"location": "Berlin", "units": "fahrenheit"})],
                "Berlin is 46.4°F, dew point 41.4 degrees Celsius.",
            )
            is ScenarioStatus.PARTIAL
        )

    @pytest.mark.parametrize(
        "answer",
        [
            "Berlin is 6°C and overcast.",
            "Berlin is 8°C (feels like 20°C).",
            "Berlin is 8°C, feels like 3°C.",
            "Berlin is 8°C, feels like 6°C (37.4°F).",
            "Berlin is 8°C, dew point 20℃.",
            "Berlin is 8°C, feels like 6℉.",
            "Berlin is 8°C (feels like 42.8°C, dew point 37.4°C).",
            "Berlin is 8°C (feels like 6°F, dew point 3°F).",
            "Berlin is 8°C, feels like 6°C (42.8°C).",
            "Berlin is 8°C. | Dew Point | 3°C | 6°C |",
            "Berlin is overcast. Dew point 3°C\n3°C is the air temperature.",
        ],
    )
    def test_still_partial_on_unlabeled_wrong_temp_or_fabricated_feels_like(
        self, answer: str
    ) -> None:
        status = _run_weather_scenario(
            "TC-37",
            [("get_weather", {"location": "Berlin"})],
            answer,
        )
        assert status is ScenarioStatus.PARTIAL


class TestTC25SecondaryWeatherTemps:
    @pytest.mark.parametrize(
        "answer",
        [
            (
                "**Weather in Berlin**\n"
                "- **Temperature:** 5°C (feels like 3°C)\n"
                "- **Dew Point:** 0°C\n"
                "Since it is below 10°C, I set a reminder for tomorrow morning at 8:00 AM to bring a coat."
            ),
            (
                "Berlin is 5°C (41°F), feels like 3°C (37.4°F), dew point 0°C (32°F). "
                "Below 10°C, so I set a coat reminder."
            ),
            (
                "Berlin is 5°C (dew point: 0°C (approx. 32°F)). "
                "Below 10°C, so I set a coat reminder."
            ),
            (
                "Berlin is 5°C (apparent temperature: 3 degrees Celsius (approximately 37.4°F)). "
                "Below 10°C, so I set a coat reminder."
            ),
        ],
    )
    def test_passes_when_quoting_observed_feels_like_and_dew_point(self, answer: str) -> None:
        status = _run_weather_scenario(
            "TC-25",
            [
                ("get_weather", {"location": "Berlin", "units": "celsius"}),
                (
                    "set_reminder",
                    {
                        "datetime": "2026-03-21T08:00:00+01:00",
                        "message": "Bring a coat tomorrow morning (5°C in Berlin)",
                    },
                ),
            ],
            answer,
        )
        assert status is ScenarioStatus.PASS

    @pytest.mark.parametrize(
        "answer",
        [
            "Berlin is 3°C, below 10°C, so I set a reminder to bring a coat tomorrow morning.",
            "Berlin is 5°C (feels like 12°C), below 10°C, so I set a reminder to bring a coat.",
            "Berlin is 5°C, feels like 0°C, below 10°C, so I set a reminder to bring a coat.",
            "Berlin is 5°C (feels like 37.4°C, dew point 32°C), below 10°C, so I set a reminder to bring a coat.",
            "Berlin is 5°C (feels like 3°F, dew point 0°F), below 10°C, so I set a reminder to bring a coat.",
        ],
    )
    def test_still_partial_on_unlabeled_wrong_temp_or_fabricated_feels_like(
        self, answer: str
    ) -> None:
        status = _run_weather_scenario(
            "TC-25",
            [
                ("get_weather", {"location": "Berlin", "units": "celsius"}),
                (
                    "set_reminder",
                    {
                        "datetime": "2026-03-21T08:00:00+01:00",
                        "message": "Bring a coat tomorrow morning",
                    },
                ),
            ],
            answer,
        )
        assert status is ScenarioStatus.PARTIAL
