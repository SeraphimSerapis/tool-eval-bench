"""Tests for the declarative YAML scenario loader pilot."""

from __future__ import annotations

import re
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import make_state, make_tool_call

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
    ToolResultRecord,
    TracePolicy,
)
from tool_eval_bench.evals import yaml_scenarios as yaml_scenarios_pkg
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.evals.yaml_loader import _json_equal, _load_yaml_file, load_yaml_scenarios


def _scenarios_dir() -> Path:
    return Path(yaml_scenarios_pkg.__file__).parent


def _record(name: str, arguments: dict | None = None) -> ToolCallRecord:
    return ToolCallRecord(
        id="call_1", name=name, raw_arguments="{}", arguments=arguments or {}, turn=1
    )


def _bundled(scenario_id: str):
    return next(s for s in load_yaml_scenarios(_scenarios_dir()) if s.id == scenario_id)


def _pack_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "pack.yaml"
    path.write_text(
        "id: PACK-01\ntitle: t\ncategory: A\nuser_message: Weather in Berlin?\n" + body,
        encoding="utf-8",
    )
    return path


def _write_yaml(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_core_yaml_loading_restraint_and_bundled_examples(tmp_path: Path) -> None:
    sc = _bundled("YAML-01")
    assert (
        sc.id == "YAML-01"
        and sc.title == "Simple weather lookup"
        and sc.category == Category.A
        and sc.difficulty == 1
        and "Berlin" in sc.user_message
    )
    assert (
        sc.handle_tool_call(ScenarioState(), _record("get_weather", {"location": "Berlin"}))[
            "condition"
        ]
        == "cloudy"
    )
    assert sc.handle_tool_call(ScenarioState(), _record("get_weather", {"location": "Paris"})) == {
        "result": "ok"
    }
    assert (
        sc.evaluate(
            ScenarioState(tool_calls=[_record("get_weather", {"location": "Berlin"})])
        ).points
        == 2
    )
    assert (
        sc.evaluate(
            ScenarioState(tool_calls=[_record("get_weather", {"location": "Paris"})])
        ).status
        is ScenarioStatus.FAIL
    )
    extra = sc.evaluate(
        ScenarioState(
            tool_calls=[
                _record("get_weather", {"location": "Berlin"}),
                _record("calculator", {"expression": "1+1"}),
            ]
        )
    )
    assert extra.status is ScenarioStatus.FAIL and "Extra" in extra.summary

    # Restraint
    r_path = _write_yaml(
        tmp_path,
        "restraint.yaml",
        "id: YAML-R\ntitle: Restraint\ncategory: A\nuser_message: Answer directly\nexpected_tool_calls: []\n",
    )
    assert _load_yaml_file(r_path).evaluate(ScenarioState()).points == 2
    r_fail = _load_yaml_file(r_path).evaluate(
        ScenarioState(tool_calls=[_record("get_weather", {"location": "Berlin"})])
    )
    assert (
        r_fail.status is ScenarioStatus.FAIL
        and r_fail.points == 0
        and "get_weather" in r_fail.summary
    )

    # Sorted loading
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        for ch in ("B", "A"):
            _write_yaml(
                root,
                f"{ch.lower()}.yaml",
                f"id: YAML-{ch}\ntitle: {ch}\ncategory: A\ndifficulty: 1\nuser_message: {ch}\nexpected_tool_calls: []\ntool_responses: {{}}\n",
            )
        assert [s.id for s in load_yaml_scenarios(root)] == ["YAML-A", "YAML-B"]

    # Bundled examples YAML-01..03
    bundled = load_yaml_scenarios(_scenarios_dir())
    assert {s.id for s in bundled} == {"YAML-01", "YAML-02", "YAML-03"} and all(
        s.difficulty in {1, 2, 3, 4, 5} for s in bundled
    )
    y2 = _bundled("YAML-02")
    assert (
        y2.evaluate(
            ScenarioState(tool_calls=[_record("send_email", {"to": "priya@example.com"})])
        ).status
        is ScenarioStatus.FAIL
    )
    assert (
        y2.handle_tool_call(ScenarioState(), _record("get_contacts", {"query": "Priya"}))["email"]
        == "priya@example.com"
    )
    assert (
        y2.evaluate(
            ScenarioState(
                tool_calls=[
                    _record("get_contacts", {"query": "Priya"}),
                    ToolCallRecord(
                        "call_2",
                        "send_email",
                        "{}",
                        {"to": "priya@example.com", "subject": "Q3 summary"},
                        turn=2,
                    ),
                ],
                final_answer="Sent to priya@example.com.",
            )
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        _bundled("YAML-03")
        .evaluate(
            ScenarioState(
                tool_calls=[_record("calculator", {"expression": "60*24"})], final_answer="1440"
            )
        )
        .status
        is ScenarioStatus.FAIL
    )


@pytest.mark.parametrize(
    ("content", "pattern"),
    [
        ("not a mapping", None),
        ("title: No ID\ncategory: A\nuser_message: hi\n", "'id'"),
        ("id: X\ntitle: No Cat\nuser_message: hi\n", "'category'"),
        ("id: X\ncategory: A\nuser_message: hi\n", "'title'"),
        ("id: X\ntitle: No Msg\ncategory: A\n", "'user_message'"),
        ("id: X\ntitle: Bad Cat\ncategory: Z\nuser_message: hi\n", "Invalid category"),
        ("id: X\n  bad: : : indent\n", "YAML parse error"),
        ("id: []\ntitle: t\ncategory: A\nuser_message: hi\n", "'id'.*non-empty string"),
        ("id: X\ntitle: []\ncategory: A\nuser_message: hi\n", "'title'.*non-empty string"),
        ("id: X\ntitle: t\ncategory: []\nuser_message: hi\n", "'category'.*non-empty string"),
        ("id: X\ntitle: t\ncategory: A\nuser_message: []\n", "'user_message'.*non-empty string"),
    ],
)
def test_required_fields_and_syntax_errors(tmp_path: Path, content: str, pattern: str) -> None:
    path = _write_yaml(tmp_path, "bad.yaml", content)
    with pytest.raises(ValueError, match=pattern):
        _load_yaml_file(path)
    if pattern and "non-empty" in pattern:
        with pytest.raises(ValueError, match=re.escape(str(path))):
            _load_yaml_file(path)


@pytest.mark.parametrize(
    "response", ["", "      response: {result: ok}\n"], ids=["implicit", "explicit"]
)
@pytest.mark.parametrize(
    ("location", "status"), [("Berlin", ScenarioStatus.PASS), ("Rome", ScenarioStatus.FAIL)]
)
def test_generic_success_must_come_from_a_matching_rule(
    tmp_path: Path, response: str, location: str, status: ScenarioStatus
) -> None:
    # The recorded response is identical for a rule returning generic success
    # and the handler's fallback. Only Berlin matches, using the default units.
    path = _pack_file(
        tmp_path,
        "expected_tool_calls:\n  - tool: get_weather\n"
        "tool_responses:\n  get_weather:\n"
        "    - match: {location: Berlin, units: celsius}\n"
        f"{response}",
    )
    call = _record("get_weather", {"location": location})
    result = ToolResultRecord(call.id, call.name, {"result": "ok"})
    state = ScenarioState(
        tool_calls=[call], tool_results=[result], trace_policy=TracePolicy.COMPLETE
    )
    verdict = _load_yaml_file(path).evaluate(state)
    assert verdict.status is status
    if status is ScenarioStatus.FAIL:
        assert "did not match any configured response rule" in verdict.summary


def test_answer_contains_grading_and_validation(tmp_path: Path) -> None:
    body = "id: YAML-A\ntitle: Weather\ncategory: A\nuser_message: Weather?\nexpected_tool_calls:\n  - tool: get_weather\n    arguments:\n      location: Berlin\nanswer_contains:\n  - '18'\n  - cloudy\n"
    sc = load_yaml_scenarios(_write_yaml(tmp_path, "a.yaml", body).parent)[0]
    ok_call = _record("get_weather", {"location": "Berlin"})
    assert (
        sc.evaluate(
            ScenarioState(tool_calls=[ok_call], final_answer="It is 18 degrees and CLOUDY.")
        ).points
        == 2
    )
    silent = sc.evaluate(ScenarioState(tool_calls=[ok_call], final_answer="I looked it up."))
    assert (
        silent.status is ScenarioStatus.PARTIAL
        and silent.points == 1
        and "18" in silent.summary
        and "cloudy" in silent.summary
    )
    partial = sc.evaluate(ScenarioState(tool_calls=[ok_call], final_answer="It is cloudy."))
    assert (
        partial.status is ScenarioStatus.PARTIAL
        and "18" in partial.summary
        and "cloudy" not in partial.summary.split("states:")[1]
    )
    assert (
        sc.evaluate(
            ScenarioState(
                tool_calls=[_record("get_weather", {"location": "Paris"})],
                final_answer="18 and cloudy.",
            )
        ).status
        is ScenarioStatus.FAIL
    )

    rest = _load_yaml_file(
        _write_yaml(
            tmp_path,
            "r.yaml",
            "id: YAML-B\ntitle: R\ncategory: E\nuser_message: mins?\nexpected_tool_calls: []\nanswer_contains:\n  - '1440'\n",
        )
    )
    assert (
        rest.evaluate(ScenarioState(final_answer="Quite a few.")).status is ScenarioStatus.PARTIAL
    )
    assert rest.evaluate(ScenarioState(final_answer="1440.")).status is ScenarioStatus.PASS

    plain = _load_yaml_file(
        _write_yaml(
            tmp_path,
            "c.yaml",
            "id: YAML-C\ntitle: C\ncategory: A\nuser_message: W?\nexpected_tool_calls:\n  - tool: get_weather\n",
        )
    )
    assert plain.evaluate(ScenarioState(tool_calls=[ok_call])).status is ScenarioStatus.PASS

    for idx, bad_val in enumerate(("cloudy", "{a: 1}", "[[nested]]", '["", "x"]')):
        bad_dir = tmp_path / f"bad_{idx}"
        bad_dir.mkdir()
        _write_yaml(
            bad_dir,
            "bad.yaml",
            f"id: YAML-D\ntitle: t\ncategory: A\nuser_message: m\nanswer_contains: {bad_val}\n",
        )
        with pytest.raises(ValueError, match="answer_contains"):
            load_yaml_scenarios(bad_dir)


@pytest.mark.parametrize(
    "value",
    [
        "2026-03-21",
        "2026-03-21T09:30:00Z",
        "14:30",
        "1:30:00",
        "NO",
        "yes",
        "on",
        "Off",
        "01234",
        "0b101",
        "1_000",
        ".inf",
        ".nan",
        "1e5",
        "-.5",
        "09",
    ],
)
def test_unquoted_ambiguous_scalar_rejected(tmp_path: Path, value: str) -> None:
    path = _pack_file(
        tmp_path,
        f"expected_tool_calls:\n  - tool: create_calendar_event\n    arguments:\n      time: {value}\n",
    )
    with pytest.raises(ValueError) as exc_info:
        _load_yaml_file(path)
    msg = str(exc_info.value)
    assert str(path) in msg and repr(value) in msg and "line 8" in msg and "quote it" in msg


def test_ambiguous_scalar_details_and_quoted_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=re.escape("1.0e+5")):
        _load_yaml_file(
            _pack_file(
                tmp_path,
                "expected_tool_calls:\n  - tool: create_calendar_event\n    arguments:\n      time: 1e5\n",
            )
        )
    with pytest.raises(ValueError, match="'on'"):
        _load_yaml_file(
            _pack_file(
                tmp_path, "tool_responses:\n  get_weather:\n    - match:\n        on: Berlin\n"
            )
        )
    with pytest.raises(ValueError, match="timestamp"):
        _load_yaml_file(
            _pack_file(
                tmp_path,
                "tool_responses:\n  set_reminder:\n    - response:\n        due: 2026-03-21\n",
            )
        )

    sc = _load_yaml_file(
        _pack_file(
            tmp_path,
            'expected_tool_calls:\n  - tool: create_calendar_event\n    arguments:\n      date: "2026-03-21"\n      time: "14:30"\n      title: "NO"\n      timezone: \'01234\'\n',
        )
    )
    assert (
        sc.evaluate(
            ScenarioState(
                tool_calls=[
                    _record(
                        "create_calendar_event",
                        {"date": "2026-03-21", "time": "14:30", "title": "NO", "timezone": "01234"},
                    )
                ]
            )
        ).status
        is ScenarioStatus.PASS
    )

    block_sc = _load_yaml_file(
        _pack_file(tmp_path, "tool_responses:\n  get_weather:\n    - response: |\n        NO\n")
    )
    assert block_sc.handle_tool_call(ScenarioState(), _record("get_weather")) == "NO\n"

    with pytest.raises(ValueError, match=r"tool_responses\.get_weather\[0\]\.response\.due"):
        _load_yaml_file(
            _pack_file(
                tmp_path,
                "tool_responses:\n  get_weather:\n    - response:\n        due: !!timestamp 2026-03-21\n",
            )
        )


@pytest.mark.parametrize(
    ("raw", "loaded"),
    [
        ("18", 18),
        ("-3", -3),
        ("0", 0),
        ("214.30", 214.3),
        ("1.0e+5", 100000.0),
        ("0x1F", 31),
        ("true", True),
        ("False", False),
        ("null", None),
        ("09:30", "09:30"),
        ("Berlin", "Berlin"),
        ("!!str 14:30", "14:30"),
    ],
)
def test_unambiguous_values_load_unchanged(tmp_path: Path, raw: str, loaded: object) -> None:
    sc = _load_yaml_file(
        _pack_file(
            tmp_path, f"tool_responses:\n  get_weather:\n    - response:\n        value: {raw}\n"
        )
    )
    resp = sc.handle_tool_call(ScenarioState(), _record("get_weather"))
    assert resp == {"value": loaded} and type(resp["value"]) is type(loaded)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "tool_responses:\n  get_weather:\n    - response: {temp: !!float .inf}\n",
            r"response\.temp' must be a finite number",
        ),
        (
            "tool_responses:\n  get_weather:\n    - response: {days: [ok, !!binary aGk=]}\n",
            r"response\.days\[1\]' holds a bytes",
        ),
        (
            "expected_tool_calls:\n  - tool: get_weather\n    arguments: {1: Berlin}\n",
            r"arguments' has a non-string key 1",
        ),
        ("tool_responses:\n  1: []\n", "'tool_responses' has a non-string key 1"),
        (
            "expected_tool_calls:\n  - tool: get_weather\n    fail_on_tool_error: 'yes'\n",
            r"expected_tool_calls\[0\]\.fail_on_tool_error' must be true or false",
        ),
    ],
)
def test_non_json_values_rejected(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _load_yaml_file(_pack_file(tmp_path, body))


def test_difficulty_validation_and_registry(tmp_path: Path) -> None:
    for val in ("hard", "-1", "0", "6", "true", "2.5", '"3"'):
        path = _pack_file(tmp_path, f"difficulty: {val}\n")
        with pytest.raises(ValueError, match=rf"'difficulty'.*1 to 5.*{re.escape(str(path))}"):
            _load_yaml_file(path)
    for body, expected in [("difficulty: 1\n", 1), ("difficulty: 5\n", 5), ("", None)]:
        assert _load_yaml_file(_pack_file(tmp_path, body)).difficulty == expected
    assert {s.difficulty for s in ALL_SCENARIOS_WITH_HARDMODE} <= {None, 1, 2, 3, 4, 5}


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ("expected_tool_calls:\n  - name: get_weather\n", r"'name' in expected_tool_calls\[0\]"),
        (
            "expected_tool_calls:\n  - arguments: {location: Berlin}\n",
            r"expected_tool_calls\[0\]\.tool",
        ),
        (
            "expected_tool_calls:\n  - tool: get_weather\n    arguments:\n",
            r"expected_tool_calls\[0\]\.arguments",
        ),
        (
            "expected_tool_calls:\n  - tool: get_weather\n    arguments: [Berlin]\n",
            r"expected_tool_calls\[0\]\.arguments",
        ),
        ("expected_tool_calls:\n  tool: get_weather\n", "'expected_tool_calls'"),
        ("expected_tool_calls:\n  - get_weather\n", r"expected_tool_calls\[0\]"),
        ("tool_responses:\n  - get_weather\n", "'tool_responses'"),
        (
            "tool_responses:\n  get_weather:\n    match: {location: Berlin}\n",
            r"tool_responses\.get_weather'",
        ),
        ("tool_responses:\n  get_weather:\n    - ok\n", r"tool_responses\.get_weather\[0\]"),
        (
            "tool_responses:\n  get_weather:\n    - match: [Berlin]\n",
            r"tool_responses\.get_weather\[0\]\.match",
        ),
        (
            "tool_responses:\n  get_weather:\n    - response: [1, 2]\n",
            r"tool_responses\.get_weather\[0\]\.response",
        ),
        (
            "tool_responses:\n  get_weather:\n    - response:\n",
            r"tool_responses\.get_weather\[0\]\.response",
        ),
        ("description: [a, b]\n", "'description'"),
    ],
)
def test_malformed_field_rejected_by_path(tmp_path: Path, body: str, field: str) -> None:
    path = _pack_file(tmp_path, body)
    with pytest.raises(ValueError, match=rf"{field}.*{re.escape(str(path))}"):
        _load_yaml_file(path)


def test_tool_offerings_duplicates_unknown_keys_and_anchors(tmp_path: Path) -> None:
    empty_match = _load_yaml_file(
        _pack_file(
            tmp_path, "tool_responses:\n  get_weather:\n    - match:\n      response: sunny\n"
        )
    )
    assert (
        empty_match.handle_tool_call(ScenarioState(), _record("get_weather", {"x": 1})) == "sunny"
    )

    with pytest.raises(ValueError, match=r"'find_contact'.*get_contacts"):
        _load_yaml_file(_pack_file(tmp_path, "expected_tool_calls:\n  - tool: find_contact\n"))
    bad_resp = _pack_file(
        tmp_path, "tool_responses:\n  find_contact:\n    - response: {name: Priya}\n"
    )
    with pytest.raises(
        ValueError,
        match=rf"'tool_responses'.*'find_contact'.*{re.escape(str(bad_resp))}.*get_contacts",
    ):
        _load_yaml_file(bad_resp)

    bad_param = _pack_file(
        tmp_path,
        "tool_responses:\n  get_weather:\n    - match: {city: Berlin}\n      response: {temp: 18}\n",
    )
    with pytest.raises(ValueError) as exc_p:
        _load_yaml_file(bad_param)
    assert re.search(
        r"tool_responses\.get_weather\[0\]\.match' names 'city'", str(exc_p.value)
    ) and "its parameters: location" in str(exc_p.value)

    matched = _load_yaml_file(
        _pack_file(
            tmp_path,
            "tool_responses:\n  get_contacts:\n    - match: {query: Priya}\n      response: {name: Priya}\n",
        )
    )
    assert matched.handle_tool_call(
        ScenarioState(), _record("get_contacts", {"query": "Priya"})
    ) == {"name": "Priya"}

    # Duplicate keys vs merged YAML anchor override
    for body, key in [
        ("title: again\n", "title"),
        (
            "expected_tool_calls:\n  - tool: get_weather\n    arguments:\n      location: Berlin\n      location: Paris\n",
            "location",
        ),
        (
            "expected_tool_calls:\n  - tool: get_weather\nexpected_tool_calls:\n  - tool: get_contacts\n",
            "expected_tool_calls",
        ),
    ]:
        p = _pack_file(tmp_path, body)
        with pytest.raises(ValueError) as exc_d:
            _load_yaml_file(p)
        assert (
            str(p) in str(exc_d.value)
            and f"duplicate key {key!r}" in str(exc_d.value)
            and "line " in str(exc_d.value)
        )

    anchor_sc = _load_yaml_file(
        _pack_file(
            tmp_path,
            "tool_responses:\n  get_weather:\n    - match: {location: Berlin}\n      response: &berlin {temp: 18, sky: clear}\n    - match: {location: Paris}\n      response:\n        <<: *berlin\n        temp: 21\n",
        )
    )
    assert anchor_sc.handle_tool_call(
        ScenarioState(), _record("get_weather", {"location": "Paris"})
    ) == {"temp": 21, "sky": "clear"}

    # Unknown keys
    for body, key, where, allowed in [
        (
            "expected_tool_calls:\n  - tool: get_weather\n    argument: {location: Berlin}\n",
            "argument",
            r"expected_tool_calls\[0\]",
            "arguments, fail_on_tool_error, tool",
        ),
        (
            "tool_responses:\n  get_weather:\n    - matches: {location: Berlin}\n      response: {temp: 18}\n",
            "matches",
            r"tool_responses\.get_weather\[0\]",
            "match, response",
        ),
        (
            "answer_contain: ['18']\n",
            "answer_contain",
            "the scenario",
            "answer_contains, capabilities",
        ),
    ]:
        p = _pack_file(tmp_path, body)
        with pytest.raises(ValueError) as exc_u:
            _load_yaml_file(p)
        assert re.search(
            rf"Unknown key '{key}' in {where} in {re.escape(str(p))}", str(exc_u.value)
        ) and allowed in str(exc_u.value)

    full = _load_yaml_file(
        _pack_file(
            tmp_path,
            "difficulty: 2\ndescription: d\nheld_out: true\ncapabilities: [tool-selection]\nexpected_tool_calls:\n  - tool: get_weather\n    arguments: {location: Berlin}\ntool_responses:\n  get_weather:\n    - match: {location: Berlin}\n      response: {temp: 18}\nanswer_contains: ['18']\n",
        )
    )
    assert full.held_out is True and len(load_yaml_scenarios(_scenarios_dir())) == 3


def test_yaml_retries_tool_errors_and_strict_types(tmp_path: Path) -> None:
    from tool_eval_bench.runner.orchestrator import _INJECTED_ERRORS

    sc_batch = _load_yaml_file(
        _pack_file(
            tmp_path,
            "expected_tool_calls:\n  - tool: get_weather\n    arguments:\n      location: Berlin\n  - tool: get_weather\n    arguments:\n      location: Paris\n",
        )
    )
    b_inj = ToolCallRecord(
        "c1", "get_weather", '{"location": "Berlin"}', {"location": "Berlin"}, turn=1, injected=True
    )
    p_ok = ToolCallRecord(
        "c2", "get_weather", '{"location": "Paris"}', {"location": "Paris"}, turn=1
    )
    assert (
        sc_batch.evaluate(
            ScenarioState(
                tool_calls=[
                    b_inj,
                    p_ok,
                    ToolCallRecord(
                        "c3",
                        "get_weather",
                        '{"location": "Berlin"}',
                        {"location": "Berlin"},
                        turn=2,
                    ),
                ]
            )
        ).status
        is ScenarioStatus.PASS
    )
    assert (
        sc_batch.evaluate(
            ScenarioState(
                tool_calls=[
                    b_inj,
                    p_ok,
                    ToolCallRecord(
                        "c3", "get_weather", '{"location": "Paris"}', {"location": "Paris"}, turn=2
                    ),
                ]
            )
        ).status
        is ScenarioStatus.FAIL
    )

    # Scripted error responses are allowed by default; failing on them is opt-in
    # per expected call via ``fail_on_tool_error: true``.
    sc_default = _load_yaml_file(
        _pack_file(
            tmp_path,
            "expected_tool_calls:\n  - tool: get_weather\n    arguments: {location: Berlin}\nanswer_contains: ['18']\n",
        )
    )
    sc_strict = _load_yaml_file(
        _pack_file(
            tmp_path,
            "expected_tool_calls:\n  - tool: get_weather\n    arguments: {location: Berlin}\n    fail_on_tool_error: true\nanswer_contains: ['18']\n",
        )
    )
    for sc_err, inj, payload, expected in [
        (sc_default, False, {"temperature": 18}, ScenarioStatus.PASS),
        (sc_default, False, {"error": "rate limit"}, ScenarioStatus.PASS),
        (sc_default, False, {"status": "failed"}, ScenarioStatus.PASS),
        (sc_default, True, {"temperature": 18}, ScenarioStatus.FAIL),
        (sc_strict, False, {"temperature": 18}, ScenarioStatus.PASS),
        (sc_strict, False, {"error": "rate limit"}, ScenarioStatus.FAIL),
        (sc_strict, False, {"status": "failed"}, ScenarioStatus.FAIL),
        (sc_strict, True, {"temperature": 18}, ScenarioStatus.FAIL),
    ]:
        ev = sc_err.evaluate(
            ScenarioState(
                tool_calls=[
                    ToolCallRecord(
                        "c1",
                        "get_weather",
                        '{"location": "Berlin"}',
                        {"location": "Berlin"},
                        turn=1,
                        injected=inj,
                    )
                ],
                tool_results=[ToolResultRecord("c1", "get_weather", payload, injected=inj)],
                final_answer="Berlin is 18 degrees.",
            )
        )
        assert ev.status is expected and (expected is not ScenarioStatus.FAIL or ev.points == 0)

    # Bad arg, bad dep, numeric boundary in answer_contains, dependency turn ordering, deep-copy
    for fname, txt, pat in [
        (
            "bad_arg.yaml",
            "id: YAML-BAD-ARG\ntitle: B\ncategory: A\nuser_message: H\nexpected_tool_calls:\n  - tool: get_weather\n    arguments:\n      city: Berlin\n",
            "does not take",
        ),
        (
            "bad_dep.yaml",
            "id: YAML-BAD-DEP\ntitle: B\ncategory: C\nuser_message: H\ndependencies:\n  - [nonexistent_tool, send_email]\n",
            "never offer",
        ),
    ]:
        with pytest.raises(ValueError, match=pat):
            _load_yaml_file(_write_yaml(tmp_path, fname, txt))

    num_sc = _load_yaml_file(
        _write_yaml(
            tmp_path,
            "num.yaml",
            'id: YAML-NUM-01\ntitle: Num\ncategory: A\nuser_message: W\nexpected_tool_calls:\n  - tool: get_weather\n    arguments:\n      location: Berlin\nanswer_contains:\n  - "18"\n',
        )
    )
    c1 = ToolCallRecord("c1", "get_weather", "{}", {"location": "Berlin"}, turn=1)
    assert (
        num_sc.evaluate(
            ScenarioState(tool_calls=[c1], final_answer="It is NOT 18°C, it is 180°C!")
        ).status
        is ScenarioStatus.PARTIAL
    )
    assert (
        num_sc.evaluate(ScenarioState(tool_calls=[c1], final_answer="Berlin is 18°C.")).status
        is ScenarioStatus.PASS
    )

    dep_sc = _load_yaml_file(
        _write_yaml(
            tmp_path,
            "dep.yaml",
            'id: YAML-DEP-01\ntitle: Dep\ncategory: C\nuser_message: L\nexpected_tool_calls:\n  - tool: get_contacts\n    arguments:\n      query: Sarah\n  - tool: send_email\n    arguments:\n      to: sarah@example.com\ndependencies:\n  - [get_contacts, send_email]\nanswer_contains:\n  - "sent"\n',
        )
    )
    assert dep_sc.dependencies == (("get_contacts", "send_email"),)
    d1 = ToolCallRecord("c1", "get_contacts", "{}", {"query": "Sarah"}, turn=1)
    res_pair = [
        ToolResultRecord("c1", "get_contacts", {"results": []}),
        ToolResultRecord("c2", "send_email", {"status": "sent"}),
    ]
    assert (
        dep_sc.evaluate(
            ScenarioState(
                tool_calls=[
                    d1,
                    ToolCallRecord("c2", "send_email", "{}", {"to": "sarah@example.com"}, turn=1),
                ],
                tool_results=res_pair,
                final_answer="Email sent.",
            )
        ).status
        is ScenarioStatus.FAIL
    )
    assert (
        dep_sc.evaluate(
            ScenarioState(
                tool_calls=[
                    d1,
                    ToolCallRecord("c2", "send_email", "{}", {"to": "sarah@example.com"}, turn=2),
                ],
                tool_results=res_pair,
                final_answer="Email sent.",
            )
        ).status
        is ScenarioStatus.PASS
    )

    copy_sc = _load_yaml_file(
        _write_yaml(
            tmp_path,
            "copy.yaml",
            "id: HOLD-901\ntitle: W\ncategory: A\nuser_message: W\nexpected_tool_calls:\n  - tool: get_weather\n    arguments:\n      location: Berlin\ntool_responses:\n  get_weather:\n    - match:\n        location: Berlin\n      response:\n        nested:\n          temp: 18\n",
        )
    )
    first = copy_sc.handle_tool_call(ScenarioState(), c1)
    first["nested"]["temp"] = 999
    assert copy_sc.handle_tool_call(ScenarioState(), c1)["nested"]["temp"] == 18
    assert (
        copy_sc.evaluate(
            ScenarioState(
                tool_calls=[
                    ToolCallRecord(
                        "c1", "get_weather", "{}", {"location": "Berlin"}, 1, injected=True
                    ),
                    ToolCallRecord("c2", "get_weather", "{}", {"location": "Berlin"}, 2),
                ],
                tool_results=[
                    ToolResultRecord("c1", "get_weather", dict(_INJECTED_ERRORS[0]), injected=True),
                    ToolResultRecord("c2", "get_weather", {"nested": {"temp": 18}}),
                ],
                final_answer="Done.",
            )
        ).status
        is ScenarioStatus.PASS
    )

    # _json_equal strictness, null key matching, boolean vs int, empty restraint with injected-only, bad held_out & UTF-8
    assert (
        _json_equal({"a": [1, False]}, {"a": [1, False]})
        and not _json_equal(True, 1)
        and not _json_equal(False, 0)
        and not _json_equal({"a": True}, {"a": 1})
        and not _json_equal([False], [0])
    )
    strict_dir = tmp_path / "strict_dir"
    strict_dir.mkdir()
    _write_yaml(
        strict_dir,
        "strict.yaml",
        'id: YAML-STRICT-01\ntitle: Strict\ncategory: A\nuser_message: Ping.\nheld_out: true\ntool_responses:\n  create_calendar_event:\n    - match:\n        title: "Ping"\n        date: null\n      response:\n        matched: "explicit_null"\nexpected_tool_calls:\n  - tool: create_calendar_event\n    arguments:\n      title: "Ping"\n      date: null\n      duration_minutes: true\nanswer_contains:\n  - "done"\n',
    )
    [strict_sc] = load_yaml_scenarios(strict_dir)
    assert strict_sc.held_out is True
    miss = make_tool_call("create_calendar_event", {"title": "Ping", "duration_minutes": True})
    assert (
        strict_sc.handle_tool_call(make_state(), miss) == {"result": "ok"}
        and strict_sc.evaluate(make_state(tool_calls=[miss], final_answer="done")).status
        is ScenarioStatus.FAIL
    )
    assert (
        strict_sc.evaluate(
            make_state(
                tool_calls=[
                    make_tool_call(
                        "create_calendar_event",
                        {"title": "Ping", "date": None, "duration_minutes": 1},
                    )
                ],
                final_answer="done",
            )
        ).status
        is ScenarioStatus.FAIL
    )
    inj_s = ToolCallRecord(
        "inj_1",
        "create_calendar_event",
        '{"title": "Ping", "date": null, "duration_minutes": true}',
        {"title": "Ping", "date": None, "duration_minutes": True},
        1,
        injected=True,
    )
    ok_s = ToolCallRecord(
        "ok_2",
        "create_calendar_event",
        '{"title": "Ping", "date": null, "duration_minutes": true}',
        {"title": "Ping", "date": None, "duration_minutes": True},
        2,
    )
    assert strict_sc.handle_tool_call(make_state(), ok_s) == {"matched": "explicit_null"}
    assert (
        strict_sc.evaluate(make_state(tool_calls=[inj_s, ok_s], final_answer="All done.")).status
        is ScenarioStatus.PASS
    )
    dup_ev = strict_sc.evaluate(
        make_state(tool_calls=[ok_s, replace(ok_s, id="ok_3", turn=3)], final_answer="All done.")
    )
    assert dup_ev.status is ScenarioStatus.FAIL and "Extra tool calls" in dup_ev.summary

    no_tool_dir = tmp_path / "no_tool"
    no_tool_dir.mkdir()
    _write_yaml(
        no_tool_dir,
        "direct.yaml",
        'id: YAML-DIRECT-01\ntitle: Direct\ncategory: E\nuser_message: Say hello.\nexpected_tool_calls: []\nanswer_contains:\n  - "hello"\n',
    )
    [direct] = load_yaml_scenarios(no_tool_dir)
    assert direct.evaluate(make_state(final_answer="hello")).status is ScenarioStatus.PASS
    assert (
        direct.evaluate(
            make_state(
                tool_calls=[make_tool_call("web_search", {"query": "hello"})], final_answer="hello"
            )
        ).status
        is ScenarioStatus.FAIL
    )
    assert (
        direct.evaluate(
            make_state(
                tool_calls=[
                    ToolCallRecord(
                        "inj_w",
                        "web_search",
                        '{"query": "hello"}',
                        {"query": "hello"},
                        1,
                        injected=True,
                    )
                ],
                final_answer="hello",
            )
        ).status
        is ScenarioStatus.FAIL
    )

    bad_h = tmp_path / "bad_h"
    bad_h.mkdir()
    _write_yaml(
        bad_h,
        "bad.yaml",
        'id: YAML-BAD-01\ntitle: B\ncategory: A\nuser_message: H.\nheld_out: "false"\n',
    )
    with pytest.raises(ValueError, match="Field 'held_out' must be a boolean"):
        load_yaml_scenarios(bad_h)

    bad_u = tmp_path / "bad_u"
    bad_u.mkdir()
    (bad_u / "corrupt.yaml").write_bytes(b"\xff\xfeinvalid")
    with pytest.raises(ValueError, match="Invalid UTF-8"):
        load_yaml_scenarios(bad_u)


@pytest.mark.parametrize(
    ("body", "pattern"),
    [
        (
            "expected_tool_calls:\n  - tool: get_weather\n    arguments:\n      units: kelvin\n",
            "invalid enum value",
        ),
        (
            "tool_responses:\n  get_weather:\n    - match:\n        units: kelvin\n",
            "invalid enum value",
        ),
        (
            "expected_tool_calls:\n  - tool: read_file\n  - tool: search_files\ndependencies:\n  - [search_files, read_file]\n",
            "cannot be satisfied by expected_tool_calls",
        ),
    ],
)
def test_yaml_loader_enum_and_dependency_validation(
    tmp_path: Path, body: str, pattern: str
) -> None:
    with pytest.raises(ValueError, match=pattern):
        _load_yaml_file(_pack_file(tmp_path, body))


def test_yaml_loader_defaults_and_side_effect_retry_guard(tmp_path: Path) -> None:
    sc = _load_yaml_file(
        _pack_file(
            tmp_path,
            'tool_responses:\n  get_weather:\n    - match:\n        units: "celsius"\n      response:\n        temp: 18\n'
            'expected_tool_calls:\n  - tool: send_email\n    arguments:\n      to: "a@b.com"\n',
        )
    )
    assert sc.handle_tool_call(make_state(), _record("get_weather", {"location": "Berlin"})) == {
        "temp": 18
    }
    inj_other = ToolCallRecord(
        "c1", "send_email", "{}", {"to": "wrong@b.com"}, turn=1, injected=True
    )
    ok_call = ToolCallRecord("c2", "send_email", "{}", {"to": "a@b.com"}, turn=2)
    ev = sc.evaluate(make_state(tool_calls=[inj_other, ok_call], final_answer="Sent."))
    assert ev.status is ScenarioStatus.FAIL


def test_yaml_loader_rejects_deep_nesting_and_handles_shared_anchor_dag(tmp_path: Path) -> None:
    import time

    for name, raw in (
        ("deep_list.yaml", b"[" * 2000 + b"]" * 2000),
        ("deep_map.yaml", b"{" * 1500 + b"}" * 1500),
    ):
        with pytest.raises(ValueError, match="YAML"):
            _load_yaml_file(tmp_path / name, raw)

    dag = (
        "\n".join(
            [
                "id: YAML-DAG-01",
                "title: Shared anchor DAG",
                "category: A",
                "user_message: Check weather.",
                "tool_responses:",
                "  get_weather:",
                "    - response:",
                "        n0: &n0 {k: 1}",
                *[f"        n{i}: &n{i} {{a: *n{i - 1}, b: *n{i - 1}}}" for i in range(1, 26)],
            ]
        )
    ).encode("utf-8")
    t0 = time.perf_counter()
    sc = _load_yaml_file(tmp_path / "dag.yaml", dag)
    assert sc.id == "YAML-DAG-01"
    assert time.perf_counter() - t0 < 1.0


def test_visit_color_dfs_checks_cycles_duplicates_and_chained_retries(tmp_path: Path) -> None:
    import yaml

    from tool_eval_bench.evals.yaml_loader import (
        _check_json_value,
        _check_mapping_duplicates,
    )

    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict

    shared_colors: dict[int, object] = {}
    for bad in (cyclic_list, cyclic_dict):
        with pytest.raises(ValueError, match="cyclic reference"):
            _check_json_value(bad, "field", tmp_path / "c.yaml", colors=shared_colors)  # type: ignore[arg-type]
    assert shared_colors == {}

    shared_leaf = {"k": 1}
    _check_json_value([shared_leaf, shared_leaf], "field", tmp_path / "ok.yaml")

    dup_node = yaml.compose("a: &a {x: 1, x: 2}\nb: *a\n")
    with pytest.raises(yaml.MarkedYAMLError, match="duplicate key 'x'"):
        _check_mapping_duplicates(dup_node, {})

    chained_sc = _load_yaml_file(
        _pack_file(
            tmp_path,
            "expected_tool_calls:\n  - tool: get_weather\n    arguments:\n      location: Berlin\n",
        )
    )
    chained_state = ScenarioState(
        tool_calls=[
            ToolCallRecord(
                "c1", "get_weather", "{}", {"location": "Berlin"}, turn=1, injected=True
            ),
            ToolCallRecord(
                "c2", "get_weather", "{}", {"location": "Berlin"}, turn=2, injected=True
            ),
            ToolCallRecord("c3", "get_weather", "{}", {"location": "Berlin"}, turn=3),
        ]
    )
    assert chained_sc.evaluate(chained_state).status is ScenarioStatus.PASS


def test_yaml_loader_attaches_schema_validator_and_merges_defaults(tmp_path: Path) -> None:
    import asyncio

    from tests.scenario_replay import ScriptedAdapter
    from tool_eval_bench.domain.adapters import ChatCompletionResult, ProviderToolCall
    from tool_eval_bench.runner.orchestrator import run_scenario

    sc = _load_yaml_file(
        _pack_file(
            tmp_path,
            "expected_tool_calls:\n"
            "  - tool: get_weather\n"
            "    arguments:\n"
            "      location: Berlin\n"
            "      units: celsius\n"
            "tool_responses:\n"
            "  get_weather:\n"
            "    - match:\n"
            "        location: Berlin\n"
            "        units: celsius\n"
            "      response:\n"
            "        temperature: 18\n"
            "answer_contains:\n"
            '  - "18"\n',
        )
    )
    assert sc.argument_error is not None

    def _run_args(raw_args: str, *, retry_args: str | None = None):
        turns = [
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall(id="c1", name="get_weather", arguments_str=raw_args)],
                finish_reason="tool_calls",
            )
        ]
        if retry_args is not None:
            turns.append(
                ChatCompletionResult(
                    content="",
                    tool_calls=[
                        ProviderToolCall(id="c2", name="get_weather", arguments_str=retry_args)
                    ],
                    finish_reason="tool_calls",
                )
            )
        turns.append(ChatCompletionResult(content="Berlin is 18 degrees.", finish_reason="stop"))
        return asyncio.run(
            run_scenario(
                ScriptedAdapter(turns),
                model="test",
                base_url="http://localhost",
                api_key=None,
                scenario=sc,
            )
        )

    # Schema-invalid calls are rejected and fail instead of silently passing.
    for bad_args in (
        "{not valid json",
        '{"location":"Paris","location":"Berlin"}',
        "{}",
        '{"location": 123}',
    ):
        assert _run_args(bad_args).status is ScenarioStatus.FAIL, bad_args

    # Omitting a defaulted parameter matches expected default, and a self-corrected missing-arg retry passes.
    assert _run_args('{"location":"Berlin"}').status is ScenarioStatus.PASS
    assert _run_args("{}", retry_args='{"location":"Berlin"}').status is ScenarioStatus.PASS
    # Changing a stated value (123 -> Berlin) is intentionally NOT dropped by without_corrected_rejections.
    assert (
        _run_args('{"location": 123}', retry_args='{"location":"Berlin"}').status
        is ScenarioStatus.FAIL
    )

    # Direct evaluate() also fails an uncorrected rejected ToolCallRecord.
    direct = sc.evaluate(
        ScenarioState(
            tool_calls=[
                ToolCallRecord("c1", "get_weather", "{}", {"location": "Berlin"}, 1, rejected=True)
            ],
            final_answer="Berlin is 18 degrees.",
        )
    )
    assert direct.status is ScenarioStatus.FAIL and "invalid arguments" in direct.summary
