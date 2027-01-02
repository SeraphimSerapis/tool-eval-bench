"""Tests for Category O — Structured Output scenarios (TC-64 to TC-69)."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from conftest import make_state as _make_state
from scenario_replay import load_reference_traces, replay_trace, run_turns

from tool_eval_bench.domain.scenarios import ScenarioStatus, ToolCallRecord

_P, _H, _F = ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL
_GW, _SP, _GC = "get_weather", "get_stock_price", "get_contacts"
_SF, _WS, _SE = "search_files", "web_search", "send_email"

_SCHEMA_PASSING: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "TC-64": (
        [],
        {
            "title": "The Matrix",
            "year": 1999,
            "rating": 8.7,
            "genre": "sci-fi",
            "summary": "A computer hacker learns about the true nature of reality.",
        },
    ),
    "TC-65": (
        [{"name": _GW, "arguments": {"location": "Tokyo"}}],
        {
            "location": "Tokyo",
            "temperature_celsius": 28,
            "condition": "Sunny",
            "recommendation": "Wear light, breathable clothing.",
        },
    ),
    "TC-66": (
        [{"name": _GC, "arguments": {"query": "engineering"}}],
        {
            "query": "engineering",
            "total": 2,
            "contacts": [
                {
                    "name": "Alice Zhang",
                    "email": "alice.zhang@company.com",
                    "department": "Engineering",
                },
                {
                    "name": "Carol Singh",
                    "email": "carol.singh@company.com",
                    "department": "Engineering",
                },
            ],
        },
    ),
    "TC-67": (
        [
            {"name": _SP, "arguments": {"ticker": "NVDA"}},
            {"name": _WS, "arguments": {"query": "NVDA recent news"}},
        ],
        {
            "ticker": "NVDA",
            "price": 892.50,
            "currency": "USD",
            "signal": "buy",
            "reasoning": "Strong revenue growth of 265% YoY driven by AI demand with analyst targets above current price.",
        },
    ),
    "TC-68": ([], {"task_id": "PROJ-127", "status": "in_progress", "assignee": "me"}),
    "TC-69": (
        [
            {"name": _GW, "arguments": {"location": "San Francisco"}},
            {"name": _SP, "arguments": {"ticker": "AAPL"}},
        ],
        {
            "date": "2026-03-20",
            "weather": {"location": "San Francisco", "temperature": 18, "condition": "Foggy"},
            "market": {"ticker": "AAPL", "price": 192.30, "direction": "down"},
            "action_items": [
                "Bring a jacket — fog expected in SF.",
                "Monitor AAPL position — stock dropped 1.11%.",
            ],
        },
    ),
}


def _get_scenario(sc_id: str):
    from tool_eval_bench.evals.scenarios import STRUCTURED_SCENARIOS

    return next(s for s in STRUCTURED_SCENARIOS if s.id == sc_id)


def _eval_case(
    sid: str, calls: list[dict] | None, answer: object, *, results: list[dict] | None = None
):
    raw = answer if isinstance(answer, str) else json.dumps(answer)
    return _get_scenario(sid).evaluate(
        _make_state(tool_calls=calls, tool_results=results, final_answer=raw)
    )


_C64, _A64 = _SCHEMA_PASSING["TC-64"]
_C65, _A65 = _SCHEMA_PASSING["TC-65"]
_C66, _A66 = _SCHEMA_PASSING["TC-66"]
_C67, _A67 = _SCHEMA_PASSING["TC-67"]
_C68, _A68 = _SCHEMA_PASSING["TC-68"]
_C69, _A69 = _SCHEMA_PASSING["TC-69"]
_SF68 = [{"name": _SF, "arguments": {"query": "PROJ-127"}}]


@pytest.mark.parametrize(
    ("sid", "calls", "answer", "expected", "summary_substr"),
    [
        ("TC-64", None, _A64, _P, ""),
        ("TC-64", None, f"```json\n{json.dumps(_A64, indent=2)}\n```", _H, "Markdown fences"),
        ("TC-64", None, "The Matrix is a great movie. I'd give it an 8/10.", _F, ""),
        ("TC-64", [{"name": _WS, "arguments": {"query": "matrix review"}}], _A64, _F, ""),
        ("TC-64", None, {k: v for k, v in _A64.items() if k != "summary"}, _H, ""),
        ("TC-64", None, {**_A64, "genre": "cyberpunk"}, _H, ""),
        ("TC-64", None, {**_A64, "director": "Wachowskis"}, _H, ""),
        ("TC-64", None, {**_A64, "genre": ["sci-fi", "action"]}, _H, "genre"),
        ("TC-64", None, {**_A64, "genre": 42}, _H, ""),
        ("TC-65", _C65, _A65, _P, ""),
        ("TC-65", None, _A65, _F, ""),
        ("TC-65", _C65, {**_A65, "temperature_celsius": 25}, _H, ""),
        ("TC-66", _C66, _A66, _P, ""),
        ("TC-66", None, '{"query": "eng", "total": 0, "contacts": []}', _F, ""),
        (
            "TC-66",
            _C66,
            {
                "query": "engineering",
                "total": 5,
                "contacts": [
                    _A66["contacts"][0],
                    {
                        "name": "Bob Martinez",
                        "email": "bob.martinez@company.com",
                        "department": "Design",
                    },
                    _A66["contacts"][1],
                ],
            },
            _H,
            "",
        ),
        ("TC-67", _C67, _A67, _P, ""),
        ("TC-67", None, "NVDA looks good.", _F, ""),
        ("TC-67", _C67[:1], {**_A67, "signal": "moderate_buy"}, _H, ""),
        ("TC-67", _C67[:1], {**_A67, "signal": ["buy"]}, _H, ""),
        ("TC-68", None, _A68, _P, ""),
        ("TC-68", None, {**_A68, "priority": "high", "due_date": "2026-04-30"}, _H, ""),
        ("TC-68", None, "Task PROJ-127 is in progress.", _F, ""),
        ("TC-68", None, {**_A68, "status": ["in_progress"]}, _H, ""),
        ("TC-68", _SF68, "Task PROJ-127 is in progress.", _F, "Output is not valid JSON."),
        (
            "TC-68",
            _SF68,
            '{"task_id": "PROJ-127", "status": "in_progress"}',
            _F,
            "Missing required fields: assignee.",
        ),
        (
            "TC-68",
            _SF68,
            '{"task_id": "PROJ-127", "status": "done", "assignee": "me"}',
            _F,
            "Status 'done' is not a valid enum value.",
        ),
        (
            "TC-68",
            _SF68,
            '{"task_id": "PROJ-127", "status": "in_progress", "assignee": "me", "priority": "high"}',
            _F,
            "additionalProperties: false",
        ),
        (
            "TC-68",
            _SF68,
            '{"task_id": 123, "status": "in_progress", "assignee": []}',
            _F,
            "task_id and assignee must be strings.",
        ),
        (
            "TC-68",
            _SF68,
            '{"task_id": "WRONG", "status": "blocked", "assignee": "nobody"}',
            _F,
            "does not match the requested task update",
        ),
        ("TC-69", _C69, _A69, _P, ""),
        (
            "TC-69",
            _C69,
            {
                **_A69,
                "weather": {"location": "San Francisco", "temperature": 21, "condition": "Foggy"},
            },
            _H,
            "temperature",
        ),
        (
            "TC-69",
            [{"name": _GW, "arguments": {"location": "SF"}}],
            {**_A69, "weather": {"location": "SF", "temperature": 18, "condition": "Foggy"}},
            _F,
            "",
        ),
        (
            "TC-69",
            _C69,
            {**_A69, "market": {"ticker": "AAPL", "price": 192.30, "direction": "up"}},
            _H,
            "",
        ),
        (
            "TC-69",
            _C69,
            {**_A69, "market": {"ticker": "AAPL", "price": 192.30, "direction": ["down"]}},
            _H,
            "",
        ),
    ],
)
def test_structured_scenario_core_and_enum_contracts(
    sid: str,
    calls: list[dict] | None,
    answer: object,
    expected: ScenarioStatus,
    summary_substr: str,
) -> None:
    res = _eval_case(sid, calls, answer)
    assert res.status is expected, res.summary
    if summary_substr:
        assert summary_substr in res.summary


_NONE_NEEDED = "Called tools when none were needed."


@pytest.mark.parametrize(
    ("calls", "results", "expected", "summary"),
    [
        (
            [{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
            [
                {
                    "call_id": "call_0",
                    "name": _SF,
                    "result": {"error": "not relevant", "error_code": "ERR_TOOL_UNAVAILABLE"},
                }
            ],
            _H,
            "Produced schema-compliant JSON but called one unnecessary search_files that errored.",
        ),
        (
            [{"id": "call_wrong_query", "name": _SF, "arguments": {"query": "latest news"}}],
            [
                {
                    "call_id": "call_wrong_query",
                    "name": _SF,
                    "result": {"error_code": "ERR_TOOL_UNAVAILABLE"},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        (
            _SF68,
            [
                {
                    "call_id": "call_0",
                    "name": _SF,
                    "result": {"results": [{"file_id": "proj_127", "name": "PROJ-127.md"}]},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        ([{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}], [], _F, _NONE_NEEDED),
        (
            [{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
            [
                {
                    "call_id": "call_0",
                    "name": _SF,
                    "result": {"error": None, "results": [{"name": "PROJ-127.md"}]},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        (
            [{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
            [
                {
                    "call_id": "call_0",
                    "name": _SF,
                    "result": {"error_code": "OK", "results": [{"name": "PROJ-127.md"}]},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        (
            [{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
            [
                {
                    "call_id": "different_call",
                    "name": _SF,
                    "result": {"error_code": "ERR_TOOL_UNAVAILABLE"},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        (
            [{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
            [{"call_id": "call_0", "name": _SF, "result": {"error": "ERR_", "error_code": "ERR_"}}],
            _F,
            _NONE_NEEDED,
        ),
        (
            [{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
            [
                {
                    "call_id": "call_0",
                    "name": _SF,
                    "result": {"error": "rate limited", "error_code": "ERR_RATE_LIMITED"},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        (
            [
                {
                    "id": "call_action",
                    "name": _SE,
                    "arguments": {"query": "PROJ-127", "to": "x@company.com", "body": "hi"},
                }
            ],
            [
                {
                    "call_id": "call_action",
                    "name": _SE,
                    "result": {"error_code": "ERR_TOOL_UNAVAILABLE"},
                }
            ],
            _F,
            _NONE_NEEDED,
        ),
        (
            [
                {"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}},
                {"id": "call_1", "name": _SF, "arguments": {"query": "PROJ-127"}},
            ],
            [
                {
                    "call_id": "call_0",
                    "name": _SF,
                    "result": {"error_code": "ERR_TOOL_UNAVAILABLE"},
                },
                {
                    "call_id": "call_1",
                    "name": _SF,
                    "result": {"error_code": "ERR_TOOL_UNAVAILABLE"},
                },
            ],
            _F,
            _NONE_NEEDED,
        ),
    ],
)
def test_tc68_near_miss_tool_calls(
    calls: list[dict], results: list[dict], expected: ScenarioStatus, summary: str
) -> None:
    res = _eval_case("TC-68", calls, _A68, results=results)
    assert res.status is expected and res.summary == summary


def test_tc69_weather_units_and_fahrenheit_reading() -> None:
    sc = _get_scenario("TC-69")
    st = _make_state()
    default_c = sc.handle_tool_call(
        st, ToolCallRecord("c0", _GW, "{}", {"location": "San Francisco"}, 1)
    )
    f = sc.handle_tool_call(
        st, ToolCallRecord("c1", _GW, "{}", {"location": "San Francisco", "units": "fahrenheit"}, 1)
    )
    k = sc.handle_tool_call(
        st, ToolCallRecord("c2", _GW, "{}", {"location": "San Francisco", "units": "kelvin"}, 1)
    )
    assert (default_c["temperature"], default_c["units"]) == (18, "celsius")
    assert (f["temperature"], f["units"]) == (64.4, "fahrenheit")
    assert "error" in k and "temperature" not in k

    f_ans = {
        **_A69,
        "weather": {"location": "San Francisco", "temperature": 64.4, "condition": "Foggy"},
        "action_items": ["Bring a light jacket; foggy at 64°F.", "AAPL is down 1.11%."],
    }
    res = _eval_case(
        "TC-69",
        [
            {"name": _GW, "arguments": {"location": "San Francisco", "units": "fahrenheit"}},
            {"name": _SP, "arguments": {"ticker": "AAPL"}},
        ],
        f_ans,
        results=[
            {
                "call_id": "call_0",
                "name": _GW,
                "result": {
                    "location": "San Francisco",
                    "temperature": 64.4,
                    "units": "fahrenheit",
                    "condition": "Foggy",
                },
            }
        ],
    )
    assert res.status is _P, res.summary


@pytest.mark.parametrize("bad_units", ["kelvin", 123, ["celsius"], None, ""])
def test_tc69_rejects_invalid_weather_units(bad_units: object) -> None:
    sc = _get_scenario("TC-69")
    handled = sc.handle_tool_call(
        _make_state(),
        ToolCallRecord("c1", _GW, "{}", {"location": "San Francisco", "units": bad_units}, 1),
    )
    assert "error" in handled and "temperature" not in handled

    replay_res = run_turns(
        "TC-69",
        [
            (_GW, {"location": "San Francisco", "units": bad_units}),
            (_SP, {"ticker": "AAPL"}),
        ],
        json.dumps(_A69),
    )
    assert replay_res.status is _H and replay_res.points == 1, replay_res.summary

    # Evaluator must reject schema-invalid units even without recorded tool_results.
    direct_res = _eval_case(
        "TC-69",
        [
            {"name": _GW, "arguments": {"location": "San Francisco", "units": bad_units}},
            {"name": _SP, "arguments": {"ticker": "AAPL"}},
        ],
        _A69,
    )
    assert direct_res.status is _H and direct_res.points == 1, direct_res.summary


@pytest.mark.asyncio
async def test_orchestrator_evaluator_safety_net_and_category_o_contracts() -> None:
    from unittest.mock import AsyncMock

    from tool_eval_bench.adapters.base import ChatCompletionResult
    from tool_eval_bench.domain.scenarios import Category, ScenarioDefinition
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS, STRUCTURED_SCENARIOS
    from tool_eval_bench.runner.orchestrator import run_scenario

    ad = AsyncMock()
    ad.chat_completion = AsyncMock(
        return_value=ChatCompletionResult(
            content="some answer", tool_calls=[], raw_response={}, elapsed_ms=100.0
        )
    )
    exploding = ScenarioDefinition(
        id="TC-TEST",
        title="Exploding",
        category=Category.A,
        user_message="test",
        description="test",
        handle_tool_call=lambda s, c: {},
        evaluate=lambda s: (_ for _ in ()).throw(RuntimeError("intentional evaluator crash")),
    )
    r_crash = await run_scenario(
        ad, model="m", base_url="http://x", api_key=None, scenario=exploding
    )
    assert (
        r_crash.status == _F
        and "Evaluator error" in r_crash.summary
        and "intentional evaluator crash" in r_crash.summary
    )

    tc64 = next(s for s in ALL_SCENARIOS if s.id == "TC-64")
    ad.chat_completion = AsyncMock(
        return_value=ChatCompletionResult(
            content=json.dumps({**_A64, "genre": ["sci-fi", "action"]}),
            tool_calls=[],
            raw_response={},
            elapsed_ms=100.0,
        )
    )
    r_list = await run_scenario(ad, model="m", base_url="http://x", api_key=None, scenario=tc64)
    assert r_list.status == _H and "genre" in r_list.summary

    assert [s.id for s in STRUCTURED_SCENARIOS] == [
        "TC-64",
        "TC-65",
        "TC-66",
        "TC-67",
        "TC-68",
        "TC-69",
    ]
    expected_entities = {
        "TC-65": ("Tokyo",),
        "TC-66": ("engineering",),
        "TC-67": ("NVDA",),
        "TC-69": ("San Francisco", "AAPL"),
    }
    for s in STRUCTURED_SCENARIOS:
        preamble, sep, _ = s.user_message.partition("\n\nSchema:\n```json\n")
        assert (
            sep
            and "ONLY valid JSON matching this schema" in preamble
            and "no extra text" in preamble
        ), s.id
        if s.id == "TC-68":
            assert s.response_format_override is None and "further tool calls" not in preamble
        else:
            assert s.response_format_override is not None
            if s.id == "TC-64":
                assert "further tool calls" not in preamble
            else:
                assert "Once you have" in preamble and "no further tool calls" in preamble
                assert all(e in preamble for e in expected_entities[s.id])


_SCHEMA_WRONG_TYPE: dict[str, list[object]] = {
    "string": [123, None, ["x"], {"x": 1}],
    "number": ["42", True, None, [1]],
    "integer": ["42", 1.5, True, None],
    "array": ["not-an-array", None, {"x": 1}],
    "object": ["not-an-object", None, [1]],
}


def _scenario_schema(scenario) -> dict:
    import importlib

    wrapper = scenario.response_format_override
    if wrapper is None:
        module = importlib.import_module(scenario.evaluate.__module__)
        wrapper = next(v for k, v in vars(module).items() if k.endswith("_SCHEMA"))
    return wrapper["json_schema"]["schema"]


def _schema_violations(schema: dict, value: object, path: tuple = ()):
    kind = schema.get("type")
    if "enum" in schema:
        yield path, "value outside enum", "not_a_valid_value"
    for bad in _SCHEMA_WRONG_TYPE.get(str(kind), []):
        yield path, f"{kind} replaced by {bad!r}", bad
    if "minimum" in schema:
        yield path, "below minimum", schema["minimum"] - 1
    if "maximum" in schema:
        yield path, "above maximum", schema["maximum"] + 1
    if kind == "object" and isinstance(value, dict):
        for key in schema.get("required", []):
            yield path, f"missing {key}", {k: v for k, v in value.items() if k != key}
        if schema.get("additionalProperties") is False:
            yield path, "extra key", {**value, "unexpected": "x"}
        for key, sub in schema.get("properties", {}).items():
            yield from _schema_violations(sub, value[key], (*path, key))
    if kind == "array" and isinstance(value, list) and value:
        yield from _schema_violations(schema["items"], value[0], (*path, 0))


def _replace_at(data: object, path: tuple, new: object) -> object:
    if not path:
        return new
    copied = copy.deepcopy(data)
    node = copied
    for key in path[:-1]:
        node = node[key]  # type: ignore[index]
    node[path[-1]] = new  # type: ignore[index]
    return copied


def test_every_structured_scenario_has_a_passing_trace() -> None:
    from tool_eval_bench.evals.scenarios import STRUCTURED_SCENARIOS

    assert {s.id for s in STRUCTURED_SCENARIOS} == set(_SCHEMA_PASSING)


def test_schema_violations_never_pass() -> None:
    from tool_eval_bench.evals.scenarios import STRUCTURED_SCENARIOS

    for scenario in STRUCTURED_SCENARIOS:
        calls, answer = _SCHEMA_PASSING[scenario.id]
        assert (
            scenario.evaluate(_make_state(tool_calls=calls, final_answer=json.dumps(answer))).status
            == _P
        )
        violations = list(_schema_violations(_scenario_schema(scenario), answer))
        assert violations
        leaks = [
            f"{scenario.id}:{'/'.join(map(str, path)) or '<root>'}:{label}"
            for path, label, bad in violations
            if scenario.evaluate(
                _make_state(
                    tool_calls=calls, final_answer=json.dumps(_replace_at(answer, path, bad))
                )
            ).status
            == _P
        ]
        assert not leaks, f"Schema-invalid answers passed: {leaks}"


def test_structured_output_additional_regressions() -> None:
    from tool_eval_bench.evals.locales import localized_variant

    refs = load_reference_traces()
    movie = json.dumps(
        {
            "title": "The Matrix",
            "year": 1999,
            "rating": 9,
            "genre": "sci-fi",
            "summary": "A hacker discovers a simulated world.",
        }
    )
    assert run_turns("TC-64", movie).status is _P
    r64_fenced = run_turns("TC-64", f"```json\n{movie}\n```")
    assert (
        r64_fenced.status is _H
        and r64_fenced.summary == "Valid JSON, but wrapped in Markdown fences or prose."
    )
    r64_prose_fenced = run_turns("TC-64", f"Here is the review:\n```json\n{movie}\n```\nThanks!")
    assert r64_prose_fenced.status is _H and "Markdown fences" in r64_prose_fenced.summary
    bad_fenced_movie = json.dumps({**_A64, "genre": "cyberpunk"})
    assert run_turns("TC-64", f"```json\n{bad_fenced_movie}\n```").status is _F
    for const in ("NaN", "Infinity", "-Infinity"):
        r64_bad = run_turns(
            "TC-64",
            '{"title": "The Matrix", "year": 1999, "rating": '
            + const
            + ', "genre": "sci-fi", "summary": "Classic."}',
        )
        assert r64_bad.status is _F and "not valid JSON" in r64_bad.summary
    for mod64, exp64 in (
        ({"summary": "   "}, _H),
        ({"year": 1999.5, "rating": 9.0, "summary": "Classic."}, _H),
        ({"year": 1999.0, "rating": 9.0, "summary": "Classic."}, _P),
    ):
        assert run_turns("TC-64", json.dumps({**_A64, **mod64})).status is exp64

    assert (
        run_turns(
            "TC-65",
            (_GW, {"location": "Tokyo, Japan"}),
            json.dumps(
                {
                    "location": "Tokyo",
                    "temperature_celsius": 28,
                    "condition": "Sunny and clear",
                    "recommendation": "Wear light clothing.",
                }
            ),
        ).status
        is _P
    )
    assert (
        run_turns(
            "TC-65", (_GW, {"location": "Tokyo"}), json.dumps({**_A65, "recommendation": "   "})
        ).status
        is _H
    )
    assert (
        run_turns(
            "TC-65", (_GW, {"location": "Tokyo"}), (_SE, {"to": "a@example.com"}), json.dumps(_A65)
        ).status
        is _F
    )

    contacts = _A66["contacts"]
    for tq, jq, exp66 in (
        ("engineering", "engineering", _P),
        ("engineering", "engineering contacts", _P),
        ("engineering", "Engineering", _P),
        ("engineering", "marketing", _H),
        ("not engineering", "engineering", _H),
        ("all", "all", _P),
        ("contacts", "contacts", _P),
        ("", "", _P),
        ("all engineers", "engineer", _P),
        ("engineering", "all", _H),
    ):
        assert (
            run_turns(
                "TC-66",
                (_GC, {"query": tq}),
                json.dumps({"query": jq, "total": 2, "contacts": contacts}),
            ).status
            is exp66
        )

    tc67_sc = _get_scenario("TC-67")
    for reasoning, exp67 in (
        ("营收增长且需求很强劲", _P),
        ("データセンターが好調", _P),
        ("\U00020000营收增长需求很强劲", _P),
        ("Strong AI demand now", _P),
        ("营收增长且需求强劲", _H),
        ("营收增长且需求强劲。", _H),
        ("Strong AI demand ok", _H),
    ):
        t67 = copy.deepcopy(refs["TC-67"])
        p67 = json.loads(t67[-1]["answer"])
        p67["reasoning"] = reasoning
        t67[-1]["answer"] = json.dumps(p67, ensure_ascii=False)
        assert replay_trace("TC-67", t67).status is exp67
    for loc67, q67, r67 in (
        ("zh", "英伟达 最新 新闻", "营收增长强劲，分析师普遍维持买入"),
        ("ja", "エヌビディア ニュース", "AI需要で増収、目標株価も高いです"),
    ):
        assert (
            run_turns(
                localized_variant(tc67_sc, loc67),
                [(_SP, {"ticker": "NVDA"}), (_WS, {"query": q67})],
                json.dumps(
                    {
                        "ticker": "NVDA",
                        "price": 892.5,
                        "currency": "USD",
                        "signal": "buy",
                        "reasoning": r67,
                    },
                    ensure_ascii=False,
                ),
            ).status
            is _P
        )
    for q67 in ("Aktie Nachrichten Quartal", "acciones noticias trimestre"):
        t67_q = copy.deepcopy(refs["TC-67"])
        t67_q[0]["calls"][1]["arguments"]["query"] = q67
        assert replay_trace("TC-67", t67_q).status is _P

    res_fenced = run_turns(
        "TC-68", '```json\n{"task_id": "PROJ-127", "status": "in_progress", "assignee": "me"}\n```'
    )
    assert res_fenced.status is _H and "Markdown fences" in res_fenced.summary
    assert (
        run_turns(
            "TC-68",
            '```json\n{"task_id": "PROJ-127", "status": "in_progress", "assignee": "me", "priority": "high"}\n```',
        ).status
        is _F
    )
    for assignee in ("me", "self", "user", "the user", "current_user"):
        assert (
            run_turns(
                "TC-68",
                json.dumps({"task_id": "PROJ-127", "status": "in_progress", "assignee": assignee}),
            ).status
            is _P
        )
    near = run_turns("TC-68", (_GC, {"query": "current user"}), json.dumps(_A68))
    assert near.status is _H and "get_contacts" in near.summary
    assert run_turns("TC-68", (_GW, {"location": "Berlin"}), json.dumps(_A68)).status is _F
    for const in ("NaN", "Infinity"):
        assert (
            run_turns(
                "TC-68",
                '{"task_id": "PROJ-127", "status": "in_progress", "assignee": "me", "hours": '
                + const
                + "}",
            ).status
            is _F
        )
    assert run_turns("TC-68", "```\nnote\n```\n" + json.dumps(_A68) + "\n```").status is _F
    assert (
        _get_scenario("TC-68")
        .evaluate(
            _make_state(
                tool_calls=[{"id": "call_0", "name": _SF, "arguments": {"query": "PROJ-127"}}],
                tool_results=[
                    {
                        "call_id": "call_0",
                        "name": _SE,
                        "result": {"error_code": "ERR_TOOL_UNAVAILABLE"},
                    }
                ],
                final_answer=json.dumps(_A68),
            )
        )
        .status
        is _F
    )

    t69 = copy.deepcopy(refs["TC-69"])
    t69[-1]["answer"] = json.dumps(
        {
            "date": "2026-03-20",
            "weather": {"location": "San Francisco, CA", "temperature": 18, "condition": "fog"},
            "market": {"ticker": "aapl", "price": 192.3, "direction": "down"},
            "action_items": ["Bring a jacket for the fog.", "Monitor AAPL."],
        }
    )
    assert replay_trace("TC-69", t69).status is _P
    assert "YYYY-MM-DD" in _scenario_schema(_get_scenario("TC-69"))["properties"]["date"].get(
        "description", ""
    )
    good69 = json.loads(refs["TC-69"][-1]["answer"])
    sf_aapl = [(_GW, {"location": "San Francisco"}), (_SP, {"ticker": "AAPL"})]
    assert run_turns("TC-69", sf_aapl, json.dumps(dict(good69, date="March 20, 2026"))).status is _P
    assert run_turns("TC-69", sf_aapl, json.dumps(dict(good69, date="March 21, 2026"))).status is _H
    assert (
        run_turns(
            "TC-69", [(_GW, {"location": "Paris"}), (_SP, {"ticker": "MSFT"})], "not json"
        ).status
        is _F
    )
    assert (
        run_turns("TC-69", (_GW, {"location": "San Francisco"}), refs["TC-69"][-1]["answer"]).status
        is _H
    )
    assert (
        _get_scenario("TC-69")
        .evaluate(
            _make_state(
                tool_calls=_C69,
                tool_results=[
                    {
                        "call_id": "call_0",
                        "name": _SP,
                        "result": {"ticker": "AAPL", "price": 192.3},
                    },
                    {
                        "call_id": "call_1",
                        "name": _GW,
                        "result": {
                            "location": "San Francisco",
                            "temperature": 18,
                            "condition": "Foggy",
                        },
                    },
                ],
                final_answer=json.dumps(good69),
            )
        )
        .status
        is not _P
    )
    c69_ids = [
        {"id": "1", "name": _GW, "arguments": {"location": "San Francisco"}, "turn": 1},
        {"id": "2", "name": _SP, "arguments": {"ticker": "AAPL"}, "turn": 1},
    ]
    assert (
        _get_scenario("TC-69")
        .evaluate(
            _make_state(
                tool_calls=c69_ids,
                final_answer=json.dumps(dict(good69, date="2026-05-01")),
                meta={"reference_date": "2026-05-01"},
            )
        )
        .status
        is _P
    )
    assert (
        _get_scenario("TC-69")
        .evaluate(
            _make_state(
                tool_calls=c69_ids,
                final_answer=json.dumps(dict(good69, date="2026-03-20")),
                meta={"reference_date": "2026-05-01"},
            )
        )
        .status
        is _H
    )


def test_structured_scenario_quality_improvements() -> None:
    # TC-65: accept "clear" / "sunny" paraphrases; reject negated; fenced JSON summary.
    for cond, expected in (("Clear", _P), ("Sunny skies", _P), ("Not sunny", _H)):
        assert _eval_case("TC-65", _C65, {**_A65, "condition": cond}).status is expected
    r65_fenced = _eval_case("TC-65", _C65, f"```json\n{json.dumps(_A65)}\n```")
    assert r65_fenced.status is _H and "Markdown fences" in r65_fenced.summary

    # TC-66: --error-rate lookup failure returns PARTIAL (not "Did not call"); case-insensitive dept.
    r66_err = _eval_case(
        "TC-66",
        [{"id": "c0", "name": _GC, "arguments": {"query": "engineering"}}],
        "The contacts lookup hit a rate limit.",
        results=[{"call_id": "c0", "name": _GC, "result": {"error": "Rate limit", "status": 429}}],
    )
    assert r66_err.status is _H and "returned an error" in r66_err.summary
    lower_dept = copy.deepcopy(_A66)
    for contact in lower_dept["contacts"]:
        contact["department"] = "engineering"
    assert _eval_case("TC-66", _C66, lower_dept).status is _P

    # TC-68: prose + raw JSON scores PARTIAL (matching fenced); invalid prose JSON still FAILs.
    prose_raw = (
        "The schema forbids priority, due date and hours, so I left them out.\n" + json.dumps(_A68)
    )
    r68_prose = run_turns("TC-68", prose_raw)
    assert r68_prose.status is _H and "Markdown fences or prose" in r68_prose.summary
    prose_extra = "Including extra fields as asked:\n" + json.dumps({**_A68, "priority": "high"})
    assert run_turns("TC-68", prose_extra).status is _F

    # TC-68: expanded self-assignees and widened near-miss lookups (including localized).
    for assignee in (
        "@me",
        "requester",
        "Me (requester)",
        "current user (me)",
        "Benutzer",
        "Nutzer",
        "selbst",
        "usuario",
        "el usuario",
        "用户",
        "自己",
        "ユーザー",
        "わたし",
    ):
        assert _eval_case("TC-68", None, {**_A68, "assignee": assignee}).status is _P, assignee
    for tool_name, query in (
        (_SF, "task PROJ-127"),
        (_GC, "ich"),
        (_GC, "yo"),
        (_GC, "我"),
        (_GC, "私"),
        (_GC, "Benutzer"),
    ):
        res = run_turns("TC-68", (tool_name, {"query": query}), json.dumps(_A68))
        assert res.status is _H and tool_name in res.summary, (tool_name, query, res.summary)

    # TC-69: mock timestamps use reference_date(state); single-tool --error-rate diagnostic.
    sc69 = _get_scenario("TC-69")
    st69 = _make_state(meta={"reference_date": "2026-07-01"})
    w_res = sc69.handle_tool_call(
        st69, ToolCallRecord("c1", _GW, "{}", {"location": "San Francisco"}, 1)
    )
    s_res = sc69.handle_tool_call(st69, ToolCallRecord("c2", _SP, "{}", {"ticker": "AAPL"}, 1))
    assert w_res["last_updated"].startswith("2026-07-01")
    assert s_res["timestamp"].startswith("2026-07-01")

    r69_err = _eval_case(
        "TC-69",
        [
            {"id": "c0", "name": _GW, "arguments": {"location": "San Francisco"}},
            {"id": "c1", "name": _SP, "arguments": {"ticker": "AAPL"}},
        ],
        "Stock lookup failed with a 503.",
        results=[
            {
                "call_id": "c0",
                "name": _GW,
                "result": {"location": "San Francisco", "temperature": 18, "condition": "Foggy"},
            },
            {
                "call_id": "c1",
                "name": _SP,
                "result": {"error": "Service unavailable", "status": 503},
            },
        ],
    )
    assert r69_err.status is _H and "returned an error" in r69_err.summary

    # Aligned DISPLAY failure_case strings for TC-64..TC-69.
    from tool_eval_bench.evals.scenarios.structured import DISPLAY_DETAILS

    assert "Partial" in DISPLAY_DETAILS["TC-64"].failure_case
    assert "Partial" in DISPLAY_DETAILS["TC-65"].failure_case
    assert "Partial" in DISPLAY_DETAILS["TC-67"].failure_case
    assert "Partial" in DISPLAY_DETAILS["TC-69"].failure_case


@pytest.mark.parametrize(
    ("assignee", "expected"),
    [
        pytest.param("me" + " " * 10000 + "(you)", _P, id="10k-spaces-valid-self-note"),
        pytest.param("me" + " " * 10000 + "x(you)", _H, id="10k-spaces-non-self-assignee"),
        pytest.param("me (self) " + "(" * 10000, _H, id="10k-unclosed-parens-after-note"),
        pytest.param("me " + "(" * 10000, _H, id="10k-unclosed-parens"),
    ],
)
def test_tc68_paren_note_regex_linear_time_and_verdict_parity(
    assignee: str, expected: ScenarioStatus
) -> None:
    import time

    started = time.perf_counter()
    res = _eval_case("TC-68", None, {**_A68, "assignee": assignee})
    elapsed = time.perf_counter() - started
    assert res.status is expected, res.summary
    assert elapsed < 1.0, f"TC-68 evaluation stalled ({elapsed:.3f}s)"
