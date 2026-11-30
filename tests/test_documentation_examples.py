"""The worked example in the contributor guide has to actually run.

A code sample in documentation rots silently: nothing imports it, so a helper
rename leaves a plausible-looking example that fails the first time someone
copies it.  This runs the one in ``docs/adding-a-scenario.md`` for real.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tool_eval_bench.domain.scenarios import (
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
    ToolResultRecord,
)
from tool_eval_bench.evals.yaml_loader import load_yaml_scenarios

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "adding-a-scenario.md"


@pytest.fixture(scope="module")
def example() -> dict:
    block = re.search(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S)
    assert block is not None, "the guide must keep a Python example"
    namespace: dict = {}
    exec(compile(block.group(1), str(GUIDE), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.fixture
def yaml_example(tmp_path: Path) -> ScenarioDefinition:
    block = re.search(r"```yaml\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S)
    assert block is not None, "the guide must keep a YAML example"
    (tmp_path / "example.yaml").write_text(block.group(1), encoding="utf-8")
    return load_yaml_scenarios(tmp_path)[0]


def test_the_yaml_example_loads(yaml_example: ScenarioDefinition) -> None:
    assert yaml_example.difficulty in {1, 2, 3, 4, 5}
    assert yaml_example.category is not None


# The model receives the JSON number 214.3, so a faithful echo must pass too.
@pytest.mark.parametrize("answer", ["AAPL is at 214.30.", "AAPL is at 214.3.", "AAPL: $214.30"])
def test_the_yaml_example_shows_the_partial_tier(
    yaml_example: ScenarioDefinition, answer: str
) -> None:
    """The guide claims answer_contains reaches PARTIAL. Prove it does."""
    priced = ToolCallRecord(
        id="c1", name="get_stock_price", arguments={"ticker": "AAPL"}, raw_arguments="{}", turn=1
    )

    complete = ScenarioState()
    complete.tool_calls.append(priced)
    complete.final_answer = answer

    silent = ScenarioState()
    silent.tool_calls.append(priced)
    silent.final_answer = "I checked."

    assert yaml_example.evaluate(complete).status is ScenarioStatus.PASS
    assert yaml_example.evaluate(silent).status is ScenarioStatus.PARTIAL


@pytest.fixture
def call(example: dict) -> ToolCallRecord:
    return ToolCallRecord(
        id="c1",
        name="convert_timezone",
        arguments=dict(example["EXPECTED"]),
        raw_arguments="{}",
        turn=1,
    )


def test_the_example_defines_both_exports(example: dict) -> None:
    assert isinstance(example["SCENARIO"], ScenarioDefinition)
    assert isinstance(example["DISPLAY"], ScenarioDisplayDetail)
    assert example["SCENARIO"].difficulty in {1, 2, 3, 4, 5}


def test_the_example_handler_is_deterministic(example: dict, call: ToolCallRecord) -> None:
    handle = example["SCENARIO"].handle_tool_call
    assert handle(ScenarioState(), call) == handle(ScenarioState(), call)


def test_the_example_scores_all_three_tiers(example: dict, call: ToolCallRecord) -> None:
    evaluate = example["SCENARIO"].evaluate

    no_call = ScenarioState()

    called_but_silent = ScenarioState()
    called_but_silent.tool_calls.append(call)
    result = ToolResultRecord(
        call.id, call.name, example["SCENARIO"].handle_tool_call(called_but_silent, call)
    )
    called_but_silent.tool_results.append(result)

    complete = ScenarioState()
    complete.tool_calls.append(call)
    complete.tool_results.append(result)
    complete.final_answer = "01:00"

    assert evaluate(no_call).status is ScenarioStatus.FAIL
    assert evaluate(called_but_silent).status is ScenarioStatus.PARTIAL
    assert evaluate(complete).status is ScenarioStatus.PASS


def test_contribution_example_runs_through_advertised_tool(example: dict) -> None:
    from scenario_replay import replay, turn

    scenario = example["SCENARIO"]
    assert scenario.tools_override[0]["function"]["name"] == "convert_timezone"
    assert (
        replay(
            scenario, turn(("convert_timezone", example["EXPECTED"])), turn(answer="01:00")
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        replay(
            scenario, turn(("convert_timezone", example["EXPECTED"])), turn(answer="00:00")
        ).status
        is ScenarioStatus.FAIL
    )
    wrong = dict(example["EXPECTED"], date="2026-07-20")
    assert (
        replay(scenario, turn(("convert_timezone", wrong)), turn(answer="00:00")).status
        is ScenarioStatus.FAIL
    )
