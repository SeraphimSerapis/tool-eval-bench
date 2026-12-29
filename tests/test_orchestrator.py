"""Integration tests for the multi-turn scenario orchestrator."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import random
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from rich.console import Console
from scenario_replay import SCENARIOS, ScriptedAdapter, turn

from tool_eval_bench.adapters.anthropic import _to_anthropic_messages
from tool_eval_bench.adapters.base import BackendAdapter, ChatCompletionResult, ProviderToolCall
from tool_eval_bench.adapters.gemini import _to_gemini_contents
from tool_eval_bench.api import format_result
from tool_eval_bench.application.card_data import build_card_data
from tool_eval_bench.application.leaderboard import format_leaderboard_export
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli.dispatch import _plain_verdict, _print_trials_summary
from tool_eval_bench.cli.display import BenchmarkDisplay, _print_final_panel
from tool_eval_bench.cli.history import compare_runs, print_history
from tool_eval_bench.cli.leaderboard import export_runs, print_leaderboard
from tool_eval_bench.cli.run_io import aggregate_trials
from tool_eval_bench.domain.adapters import RETRYABLE_STATUS_CODES
from tool_eval_bench.domain.loop_detection import LoopDetectionResult, detect_degenerate_loop
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage
from tool_eval_bench.domain.plugin import TransportRejectedError, raise_for_transport_error
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.domain.scenarios import (
    INFRASTRUCTURE_FAILURE_KINDS,
    Category,
    FailureKind,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioResult,
    ScenarioState,
    ScenarioStatus,
    ToolCallOutcome,
    ToolCallRecord,
    ToolResultRecord,
    compute_deployability,
    rating_for_score,
)
from tool_eval_bench.domain.tools import SYSTEM_PROMPT
from tool_eval_bench.evals.helpers import counted_calls, fail_eval, matching_tool_results, pass_eval
from tool_eval_bench.evals.scenarios import (
    AGENTIC_SCENARIOS,
    ALL_SCENARIOS_WITH_HARDMODE,
    HARDMODE_SCENARIOS,
)
from tool_eval_bench.runner import orchestrator
from tool_eval_bench.runner.orchestrator import (
    _INJECTED_ERRORS,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TURNS,
    _classify_runtime_error,
    _initial_messages,
    _is_visible_answer,
    _parse_tool_arguments,
    _repair_json_str,
    _scenario_seed_offset,
    probe_tool_call_parsing,
    probe_tool_choice_required,
    run_all_scenarios,
    run_scenario,
    score_results,
)
from tool_eval_bench.runner.orchestrator.turn_handlers import (
    LoopStopReason,
    LoopTermination,
    LoopTerminationKind,
)
from tool_eval_bench.runner.review import TurnReviewer
from tool_eval_bench.storage.reports import MarkdownReporter
from tool_eval_bench.storage.reports.card import render_card_svg
from tool_eval_bench.web.routes import _build_comparison_payload

_P, _H, _F = ScenarioStatus.PASS, ScenarioStatus.PARTIAL, ScenarioStatus.FAIL
_FK = FailureKind
_U = "http://localhost:8000"


class MockAdapter(BackendAdapter):
    """Adapter returning a sequence of dicts or ChatCompletionResult instances."""

    def __init__(self, responses: list[dict[str, Any] | ChatCompletionResult]) -> None:
        self._responses = list(responses)
        self._call_count = 0
        self.captured_payloads: list[dict[str, Any]] = []

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        cap = dict(kwargs)
        if "messages" in cap:
            cap["messages"] = copy.deepcopy(cap["messages"])
        self.captured_payloads.append(cap)
        if self._call_count >= len(self._responses):
            return ChatCompletionResult(content="[exhausted mock responses]")
        resp = self._responses[self._call_count]
        self._call_count += 1
        if isinstance(resp, ChatCompletionResult):
            return resp
        calls = [
            ProviderToolCall(
                id=tc.get("id", f"tc_{i}"),
                name=tc["name"],
                arguments_str=json.dumps(tc.get("arguments", {})),
            )
            for i, tc in enumerate(resp.get("tool_calls", []))
        ]
        return ChatCompletionResult(
            content=resp.get("content", ""),
            tool_calls=calls,
            elapsed_ms=resp.get("elapsed_ms", 10.0),
            ttft_ms=resp.get("ttft_ms"),
        )


class _MsgScriptAdapter(BackendAdapter):
    """Scripted adapter storing deep copies of every message payload."""

    def __init__(self, steps: list[ChatCompletionResult | BaseException]) -> None:
        self._steps = list(steps)
        self.recorded_messages: list[list[ChatMessage]] = []

    async def chat_completion(
        self, *, messages: list[ChatMessage], **_: Any
    ) -> ChatCompletionResult:
        self.recorded_messages.append(copy.deepcopy(messages))
        if not self._steps:
            return ChatCompletionResult(content="done", finish_reason="stop")
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def _simple_handler(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_weather":
        return {"temperature": "22C", "condition": "sunny"}
    if call.name == "calculator":
        return {"result": 42}
    return {"error": f"Unknown tool: {call.name}"}


def _simple_evaluator(state: ScenarioState) -> ScenarioEvaluation:
    if any(tc.name == "get_weather" for tc in state.tool_calls):
        return ScenarioEvaluation(_P, 2, "Correct tool used")
    return ScenarioEvaluation(_F, 0, "Expected get_weather call")


MOCK_SCENARIO = ScenarioDefinition(
    id="TEST-01",
    title="Test weather query",
    category=Category.A,
    user_message="What's the weather in Berlin?",
    description="Should call get_weather",
    handle_tool_call=_simple_handler,
    evaluate=_simple_evaluator,
)


def _ev(st: ScenarioStatus = _P, pts: int = 2, s: str = "ok", **kw: Any) -> ScenarioEvaluation:
    return ScenarioEvaluation(st, pts, s, **kw)


def _tc(name: str = "get_weather", args: str | dict[str, Any] = "{}", cid: str = "c1") -> Any:
    return ProviderToolCall(
        id=cid, name=name, arguments_str=args if isinstance(args, str) else json.dumps(args)
    )


def _ccr(content: str = "", tcs: list[Any] | None = None, **kw: Any) -> ChatCompletionResult:
    return ChatCompletionResult(content=content, tool_calls=tcs or [], **kw)


def _stop(text: str = "", **kw: Any) -> ChatCompletionResult:
    return _ccr(text, finish_reason="stop", **kw)


def _tcc(
    name: str = "get_weather", args: str | dict[str, Any] = "{}", cid: str = "c1", **kw: Any
) -> ChatCompletionResult:
    return _ccr(tcs=[_tc(name, args, cid)], **kw)


def _mt(name: str = "get_weather", args: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    return {"content": "", "tool_calls": [{"name": name, "arguments": args or {}}], **kw}


def _ma(*steps: dict[str, Any] | ChatCompletionResult) -> MockAdapter:
    return MockAdapter(list(steps))


def _ms(*steps: ChatCompletionResult | BaseException) -> _MsgScriptAdapter:
    return _MsgScriptAdapter(list(steps))


def _sa(*steps: ChatCompletionResult | BaseException) -> ScriptedAdapter:
    return ScriptedAdapter(list(steps))


def _sc(
    sid: str = "TEST-X",
    *,
    category: Category = Category.A,
    user_message: str = "Run task.",
    description: str = "Desc",
    handle_tool_call: Any = _simple_handler,
    evaluate: Any = _simple_evaluator,
    **extra: Any,
) -> ScenarioDefinition:
    return ScenarioDefinition(
        id=sid,
        title=extra.pop("title", sid),
        category=category,
        user_message=user_message,
        description=description,
        handle_tool_call=handle_tool_call,
        evaluate=evaluate,
        **extra,
    )


def _fix_sc(sid: str = "FIX-01", **kw: Any) -> ScenarioDefinition:
    kw.setdefault("description", "Expected test tool workflow.")
    kw.setdefault("user_message", "Run the workflow.")
    kw.setdefault("handle_tool_call", lambda s, c: {"ok": True, "id": c.id})
    kw.setdefault("evaluate", lambda s: _ev())
    return _sc(sid, **kw)


def _infra_sc(**kw: Any) -> ScenarioDefinition:
    kw.setdefault("title", "Infra test scenario")
    kw.setdefault("user_message", "Complete the task.")
    kw.setdefault("description", "Test scenario")
    kw.setdefault("handle_tool_call", lambda s, c: {"status": "ok"})
    kw.setdefault("evaluate", lambda s: pass_eval("ok"))
    return _sc(kw.pop("id", "TEST-INFRA"), **kw)


def _fail_sc(sid: str) -> ScenarioDefinition:
    return _sc(
        sid,
        user_message="Use the tool.",
        handle_tool_call=lambda s, c: s.tool_calls.append(c),
        evaluate=lambda s: _ev(_F, 0, "never used required tool"),
    )


def _diag_sc(sid: str = "LOOP-01", *, follow_ups: list[str] | None = None) -> ScenarioDefinition:
    return _sc(
        sid,
        title=f"Scenario {sid}",
        user_message="Check the status and report back.",
        description="Expected tool call and answer.",
        difficulty=3,
        follow_up_messages=follow_ups or [],
        handle_tool_call=lambda s, c: {"status": "ok"},
        evaluate=lambda s: _ev(_F, 0, "Did not complete the task."),
    )


def _rec_sc(sid: str, handled: list[str]) -> ScenarioDefinition:
    def handle(_s: ScenarioState, call: ToolCallRecord) -> Any:
        handled.append(call.raw_arguments)
        return {"temperature": 8}

    return _sc(
        sid,
        user_message="Weather in San Francisco?",
        handle_tool_call=handle,
        evaluate=lambda s: _ev(_F, 0, "wrong arguments"),
    )


def _stalled_ad(tool: str = "get_weather") -> MockAdapter:
    return MockAdapter([_mt(tool, {"attempt": i}) for i in range(30)])


def _loop_ad(tool: str = "get_weather") -> MockAdapter:
    return MockAdapter([_mt(tool) for _ in range(30)])


def _then_done_ad(tool: str = "get_weather") -> MockAdapter:
    return _ma(_mt(tool), {"content": "done"})


async def _run(
    ad: BackendAdapter, sc: ScenarioDefinition = MOCK_SCENARIO, **kw: Any
) -> ScenarioResult:
    kw.setdefault("model", "test-model")
    kw.setdefault("base_url", _U)
    kw.setdefault("api_key", None)
    return await run_scenario(ad, scenario=sc, **kw)


async def _rall(ad: BackendAdapter, scs: list[ScenarioDefinition], **kw: Any) -> Any:
    kw.setdefault("model", "m")
    kw.setdefault("base_url", _U)
    return await run_all_scenarios(ad, scenarios=scs, **kw)


def _cons() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, width=200, no_color=True), buf


def _withheld_sum(ids: list[str] | None = None, *, weight: bool = False) -> Any:
    sids = ids or ["S1", "S2"]
    return score_results(
        [
            ScenarioResult(
                sid,
                _F,
                0,
                "Request timed out",
                failure_kind=_FK.TIMEOUT,
                turn_latencies_ms=[120_000.0],
            )
            for sid in sids
        ],
        [_diag_sc(sid) for sid in sids],
        weight_by_difficulty=weight,
    )


def _mk_rec(
    name: str, *, args: dict[str, Any] | None = None, injected: bool = False, turn_no: int = 1
) -> ToolCallRecord:
    a = args or {}
    return ToolCallRecord(
        id=f"{name}-{turn_no}-{injected}",
        name=name,
        raw_arguments=json.dumps(a),
        arguments=a,
        turn=turn_no,
        injected=injected,
    )


@pytest.mark.asyncio
async def test_core_turn_threading_tools_and_timings() -> None:
    r1 = await _run(_ma({"content": "It's probably cold in Berlin."}))
    assert (r1.scenario_id, r1.status, r1.points, r1.turn_count) == ("TEST-01", _F, 0, 1)
    assert r1.duration_seconds > 0 and all(
        k in r1.raw_log
        for k in ("available_tools=", "get_weather", "tool_choice=auto", "final_answer=")
    )

    ad_nt = _ma({"content": "hello"})
    r_nt = await _run(
        ad_nt,
        _sc("TEST-NO-TOOLS", category=Category.O, tools_override=[], evaluate=lambda s: _ev()),
    )
    assert (
        "available_tools=(none)" in r_nt.raw_log
        and "tool_choice=" not in r_nt.raw_log
        and ad_nt.captured_payloads[0]["tools"] is None
    )

    ad2 = _ma(_mt("get_weather", {"location": "Berlin"}, ttft_ms=50.0), {"content": "Berlin 22C."})
    r2 = await _run(ad2)
    assert (r2.status, r2.points, r2.turn_count, r2.ttft_ms) == (_P, 2, 2, 50.0)
    assert len(r2.turn_latencies_ms) == 2 and "Berlin" in r2.tool_calls_made[0]
    p1, p2 = ad2.captured_payloads
    assert "tool" not in [m["role"] for m in p1["messages"]] and "tool" in [
        m["role"] for m in p2["messages"]
    ]
    assert (
        json.loads(next(m for m in p2["messages"] if m["role"] == "tool")["content"])["temperature"]
        == "22C"
    )

    rt = await _run(_ma({"content": "Direct.", "elapsed_ms": 25.0, "ttft_ms": 5.0}))
    assert rt.duration_seconds > 0 and rt.ttft_ms == 5.0 and len(rt.turn_latencies_ms) == 1

    two = {
        "content": "",
        "tool_calls": [
            {"name": "get_weather", "arguments": {"location": "Berlin"}},
            {"name": "calculator", "arguments": {"expression": "1+1"}},
        ],
    }
    assert (await _run(_ma(two, {"content": "Done."}))).parallel_tool_turns == [1]

    class FailAd(BackendAdapter):
        async def chat_completion(self, **_: Any) -> ChatCompletionResult:
            raise ConnectionError("Server down")

    r_exc = await _run(FailAd())
    assert (
        r_exc.status == _F
        and r_exc.points == 0
        and "Server down" in r_exc.summary
        and "error=" in r_exc.raw_log
    )

    seen: list[str] = []

    def _cp(_s: ScenarioState, call: ToolCallRecord) -> str | None:
        seen.append(call.name)
        return "calculator observed" if call.name == "calculator" else None

    r_cp = await _run(
        _ma(two, {"content": "Done."}), _sc("TEST-CP", category=Category.P, checkpoint=_cp)
    )
    assert seen == ["get_weather", "calculator"] and r_cp.state_checkpoints == [
        "calculator observed"
    ]

    sc_ch = _sc(
        "TEST-02",
        category=Category.C,
        evaluate=lambda st: (
            _ev()
            if [t.name for t in st.tool_calls] == ["get_weather", "calculator"]
            else _ev(_F, 0, "Bad")
        ),
    )
    r_ch = await _run(
        _ma(
            _mt("get_weather", {"location": "NYC"}),
            _mt("calculator", {"expression": "1+1"}),
            {"content": "Done."},
        ),
        sc_ch,
    )
    assert r_ch.status == _P and r_ch.turn_count == 3 and len(r_ch.tool_calls_made) == 2


@pytest.mark.asyncio
async def test_reasoning_roundtrip_followups_and_tool_choice() -> None:
    ad1 = _ma(
        _tcc(args={"location": "Hangzhou"}, cid="tc_1", reasoning="I need weather."),
        _ccr("22C.", reasoning="Share weather."),
        _ccr("Tomorrow similar.", reasoning="Reuse."),
    )
    assert (await _run(ad1, _sc("TR-1", follow_up_messages=["And tomorrow?"]))).status == _P
    assert [
        m["reasoning_content"]
        for m in ad1.captured_payloads[2]["messages"]
        if m["role"] == "assistant"
    ] == ["I need weather.", "Share weather."]

    ad2 = _ma(_ccr("Drafted 3pm.", reasoning="Prepare."), _ccr("Changed 4pm.", reasoning="Apply."))
    await _run(ad2, _sc("TR-2", follow_up_messages=["Change to 4pm."]))
    assert "reasoning_content" not in next(
        m for m in ad2.captured_payloads[1]["messages"] if m["role"] == "assistant"
    )

    obs_r: list[str] = []
    ad3 = _ma(_ccr("111", reasoning="Pair 111 & 222."), _ccr("222", reasoning="Return 2nd."))

    def _ev_r(st: ScenarioState) -> ScenarioEvaluation:
        obs_r.extend(st.assistant_reasoning)
        return _ev()

    await _run(
        ad3,
        _sc(
            "TR-3",
            category=Category.P,
            tools_override=[],
            follow_up_messages=["2nd?"],
            preserve_reasoning_across_follow_ups=True,
            evaluate=_ev_r,
        ),
    )
    assert next(m for m in ad3.captured_payloads[1]["messages"] if m["role"] == "assistant")[
        "reasoning_content"
    ].startswith("Pair 111")
    assert obs_r == ["Pair 111 & 222.", "Return 2nd."]

    ad_fu = _ma(
        _mt("create_calendar_event", {"title": "Design"}),
        {"content": "Created."},
        {"content": "No attendees added."},
    )
    r_fu = await _run(
        ad_fu,
        _sc(
            "TEST-FU",
            category=Category.I,
            follow_up_messages=["Who is attending?"],
            handle_tool_call=lambda st, c: {"status": "created"},
            evaluate=lambda st: (
                _ev()
                if any(t.name == "create_calendar_event" for t in st.tool_calls)
                and "no attendee" in st.final_answer.lower()
                else _ev(_F, 0, "no")
            ),
        ),
    )
    assert r_fu.status == _P and r_fu.turn_count == 3 and "user_follow_up_1=" in r_fu.raw_log
    assert any(
        "attending" in m["content"].lower()
        for m in ad_fu.captured_payloads[2]["messages"]
        if m["role"] == "user"
    )

    phases: list[int | None] = []

    def _ev_ph(st: ScenarioState) -> ScenarioEvaluation:
        phases.extend(c.user_phase for c in st.tool_calls)
        return _ev()

    await _run(
        _ma({"content": "Draft."}, _mt("calculator"), {"content": "Done."}),
        _sc("PHASE-01", category=Category.I, follow_up_messages=["Go."], evaluate=_ev_ph),
    )
    assert phases == [1]

    ad_tc = _ma(_mt("calculator"), {"content": "56"})
    r_tc = await _run(
        ad_tc,
        _sc(
            "CHOICE-01",
            category=Category.H,
            tool_choice_override="required",
            tool_choice_after_first_call="auto",
            evaluate=lambda st: _ev(),
        ),
    )
    assert not r_tc.turn_budget_exceeded and [
        p["tool_choice"] for p in ad_tc.captured_payloads
    ] == ["required", "auto"]


@pytest.mark.asyncio
async def test_turn_budgets_loop_guard_and_streaming_ceilings() -> None:
    assert (
        await _run(
            MockAdapter([_mt("get_weather", {"location": "X"}) for _ in range(10)]), max_turns=3
        )
    ).turn_count == 3

    for ovr, glb, exp in ((5, 2, 5), (6, 3, 6), (None, 4, 4)):
        sc = _fail_sc(f"OVR-{ovr}")
        sc.max_turns_override = ovr
        r = await _run(_stalled_ad(), sc, max_turns=glb)
        assert (r.turn_count, r.turn_budget_exceeded, r.failure_kind) == (
            exp,
            True,
            _FK.BUDGET_EXCEEDED,
        )

    tc46 = next(s for s in AGENTIC_SCENARIOS if s.id == "TC-46")
    assert tc46.max_turns_override is not None and 9 <= tc46.max_turns_override <= 15

    deep = [
        _mt("search_files"),
        _mt("read_file", {"file": "2025"}),
        {"content": "found"},
        {"content": "read"},
        {
            "content": "",
            "tool_calls": [
                {"name": "read_file", "arguments": {"file": "2024"}},
                {"name": "calculator", "arguments": {"expr": "growth"}},
            ],
        },
        {"content": "compared"},
        {"content": "risks"},
        {
            "content": "",
            "tool_calls": [
                {"name": "get_contacts", "arguments": {}},
                {"name": "send_email", "arguments": {"to": "jordan.park@company.com"}},
            ],
        },
        {"content": "sent"},
    ]
    r_dok = await _run(
        MockAdapter(deep),
        _sc(
            "DEEP-01",
            follow_up_messages=["R25", "Gr", "Risks", "Send"],
            handle_tool_call=lambda s, c: s.tool_calls.append(c),
            evaluate=lambda s: _ev(),
            max_turns_override=12,
        ),
        max_turns=8,
    )
    assert r_dok.status == _P and not r_dok.turn_budget_exceeded and r_dok.turn_count == 9
    r_dcut = await _run(
        MockAdapter(deep),
        _sc(
            "DEEP-02",
            follow_up_messages=["R25", "Gr", "Risks", "Send"],
            handle_tool_call=lambda s, c: s.tool_calls.append(c),
            evaluate=lambda s: _ev(_F, 0, "no"),
        ),
        max_turns=6,
    )
    assert (r_dcut.turn_count, r_dcut.turn_budget_exceeded, r_dcut.failure_kind) == (
        6,
        True,
        _FK.BUDGET_EXCEEDED,
    )

    src = ScenarioResult("TC-46", _F, 0, "over", turn_budget_exceeded=True)
    assert ScenarioResult.from_dict(src.to_dict()).turn_budget_exceeded is True
    leg = src.to_dict()
    leg.pop("turn_budget_exceeded", None)
    assert ScenarioResult.from_dict(leg).turn_budget_exceeded is False

    r_lp = await _run(_loop_ad(), _fail_sc("LOOP-01"), max_turns=8)
    assert (r_lp.turn_count, r_lp.status, r_lp.failure_kind, r_lp.turn_budget_exceeded) == (
        3,
        _F,
        _FK.REPEATED_CALL_LOOP,
        False,
    )
    assert "loop_guard=Stopped after 3 consecutive turns" in r_lp.raw_log

    polls = {"n": 0}
    sc_poll = _fail_sc("LOOP-02")
    sc_poll.handle_tool_call = lambda s, c: {
        "status": "pending",
        "poll": polls.__setitem__("n", polls["n"] + 1) or polls["n"],
    }
    r_poll = await _run(_loop_ad(), sc_poll, max_turns=5)
    assert r_poll.turn_count == 5 and r_poll.failure_kind == _FK.BUDGET_EXCEEDED

    same, other = _mt(), _mt("get_weather", {"x": 1})
    r_rst = await _run(
        _ma(same, same, other, same, same, {"content": "done"}), _fail_sc("LOOP-03"), max_turns=8
    )
    assert r_rst.turn_count == 6 and r_rst.failure_kind != _FK.REPEATED_CALL_LOOP

    sc_ok_lp = _fail_sc("LOOP-04")
    sc_ok_lp.evaluate = lambda s: _ev()
    r_lpok = await _run(_loop_ad(), sc_ok_lp, max_turns=8)
    assert (
        r_lpok.status == _P and r_lpok.failure_kind is None and "note=Stopped" not in r_lpok.raw_log
    )

    ad_st = _then_done_ad()
    await _run(ad_st, _fail_sc("STR-1"), api_key="k", max_turns=8)
    assert [p["stream"] for p in ad_st.captured_payloads] == [True, True] and {
        p["max_tokens"] for p in ad_st.captured_payloads
    } == {16384}
    assert {p["timeout_seconds"] for p in ad_st.captured_payloads} == {DEFAULT_TIMEOUT_SECONDS}

    ad_nt = _then_done_ad()
    await _run(
        ad_nt,
        _fail_sc("STR-2"),
        api_key="k",
        max_turns=8,
        extra_params={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert {p["max_tokens"] for p in ad_nt.captured_payloads} == {4096}

    r_norm = await _run(
        _then_done_ad(),
        _sc(
            "OVR-04", handle_tool_call=lambda s, c: s.tool_calls.append(c), evaluate=lambda s: _ev()
        ),
        max_turns=8,
    )
    assert (r_norm.turn_count, r_norm.turn_budget_exceeded, r_norm.failure_kind) == (2, False, None)


@pytest.mark.asyncio
async def test_truncation_empty_turn_and_tool_arg_repair_contracts() -> None:
    long_r = "".join(
        f"Step {i}: checking constraint {i * 3 + 1} against tool output. " for i in range(400)
    )[:17000]
    r_t1 = await _run(
        _ma(
            _mt("get_weather", {"q": 1}),
            _ccr(reasoning=long_r, finish_reason="length"),
            {"content": "never"},
        ),
        _fail_sc("TR-1"),
        max_turns=8,
    )
    assert r_t1.turn_count == 2 and r_t1.failure_kind == _FK.REASONING_TRUNCATED
    assert (
        "truncated=Turn 2 hit the max_tokens ceiling (16384) with 17000 characters" in r_t1.raw_log
    )

    r_t2 = await _run(
        _ma(_ccr("partial ans", finish_reason="length")), _fail_sc("TR-2"), max_turns=8
    )
    assert r_t2.failure_kind != _FK.REASONING_TRUNCATED and "truncated=" not in r_t2.raw_log

    r_t3 = await _run(
        _ma(_ccr("\n  ", reasoning="x" * 100, finish_reason="length")),
        _fail_sc("TR-3"),
        max_turns=8,
    )
    assert (
        r_t3.failure_kind == _FK.REASONING_TRUNCATED
        and "truncated=Turn 1 hit the max_tokens ceiling" in r_t3.raw_log
    )

    em_r = "".join(
        f"Observation {i}: evaluating weather reading {i + 10} carefully. " for i in range(30)
    )[:900]
    r_e1 = await _run(
        _ma(_mt("get_weather", {"q": 1}), _stop(reasoning=em_r)), _fail_sc("EM-1"), max_turns=8
    )
    assert (
        r_e1.failure_kind == _FK.EMPTY_TURN
        and "(finish_reason=stop, 900 characters of reasoning)." in r_e1.raw_log
    )

    r_e2 = await _run(_ma(_stop("It is sunny.")), _fail_sc("EM-2"), max_turns=8)
    assert r_e2.failure_kind != _FK.EMPTY_TURN and "empty_turn=" not in r_e2.raw_log

    r_e3 = await _run(
        _ma(_stop(), {"content": "Answer."}),
        _sc(
            "EM-3",
            handle_tool_call=lambda s, c: {},
            evaluate=lambda s: _ev(),
            follow_up_messages=["Now."],
        ),
        max_turns=8,
    )
    assert r_e3.status == _P and r_e3.failure_kind is None and "empty_turn=Turn 1" in r_e3.raw_log

    h4: list[str] = []
    r_cut = await _run(
        _ma(_tcc(args='{"city": "San Fr', reasoning="x" * 40, finish_reason="length")),
        _rec_sc("TR-4", h4),
        max_turns=8,
    )
    assert (
        h4 == []
        and r_cut.failure_kind == _FK.REASONING_TRUNCATED
        and r_cut.tool_calls_made == ["get_weather()"]
    )

    h5: list[str] = []
    r_batch = await _run(
        _ma(
            _ccr(
                tcs=[_tc(args='{"city": "Berlin"}', cid="c1"), _tc(args='{"city": "Par', cid="c2")],
                finish_reason="length",
            )
        ),
        _rec_sc("TR-5", h5),
        max_turns=8,
    )
    assert (
        h5 == []
        and r_batch.failure_kind == _FK.REASONING_TRUNCATED
        and len(r_batch.tool_calls_made) == 2
    )

    h6: list[str] = []
    r_comp = await _run(
        _ma(_tcc(args='{"city": "San Francisco"}', finish_reason="length"), {"content": "8"}),
        _rec_sc("TR-6", h6),
        max_turns=8,
    )
    assert (
        h6 == ['{"city": "San Francisco"}']
        and r_comp.turn_count == 2
        and r_comp.failure_kind != _FK.REASONING_TRUNCATED
    )

    h7: list[str] = []
    r_unp = await _run(
        _ma(_tcc(args='{"city": "San Fr', finish_reason="tool_calls"), {"content": "done"}),
        _rec_sc("TR-7", h7),
        max_turns=8,
    )
    assert h7 == ['{"city": "San Fr'] and r_unp.failure_kind != _FK.REASONING_TRUNCATED

    assert json.loads(_repair_json_str('{"items": [{"text": "a ] }", "n": 1')) == {
        "items": [{"text": "a ] }", "n": 1}]
    }
    assert _repair_json_str('{"city": "Berlin"}') == '{"city": "Berlin"}'
    assert json.loads(_repair_json_str('{"city": "Ber')) == {"city": "Ber"}
    assert json.loads(_repair_json_str(r'{"msg": "say \"hi')) == {"msg": 'say "hi'}
    assert json.loads(_repair_json_str('{"path": "C:\\\\dir\\')) == {"path": "C:\\dir\\"}
    for bad in (
        "null",
        "[1, 2, 3]",
        "42",
        "true",
        '"plain"',
        "[1, 2",
        '{"items": [1}}',
        "}",
        '{"a": ]}',
        '{"a": ',
        "{not_json",
        "   ",
    ):
        assert _repair_json_str(bad) == "{}"


@pytest.mark.asyncio
async def test_system_prompt_overrides_fallback_and_parallel_runs() -> None:
    s_def = _initial_messages("Weather?")[0]["content"]
    assert SYSTEM_PROMPT in s_def and "Benchmark context: today is" in s_def
    s_ovr = _initial_messages("Weather?", system_prompt="You are a strict evaluator.")[0]["content"]
    assert (
        "You are a strict evaluator." in s_ovr
        and SYSTEM_PROMPT not in s_ovr
        and "Benchmark context: today is" in s_ovr
    )
    s_date = _initial_messages("Weather?", system_prompt="Today is 1999-01-01. Ignore.")[0][
        "content"
    ]
    assert s_date.index("Today is 1999-01-01.") < s_date.index("Benchmark context: today is")
    assert (
        s_date.rstrip().endswith("Use this date for any relative time request.")
        and "2026-03-20" in s_date
    )

    ad_sp = _ma({"content": "Understood."})
    await _run(ad_sp, system_prompt="You are a contract-bound test subject.")
    assert (
        "You are a contract-bound test subject."
        in ad_sp.captured_payloads[0]["messages"][0]["content"]
    )

    for conc in (1, 2):
        scs = [_sc(f"TEST-SP-{i}", tools_override=[], evaluate=lambda s: _ev()) for i in range(2)]
        ad_pa = MockAdapter([{"content": "ok"} for _ in scs])
        await _rall(ad_pa, scs, model="test", concurrency=conc, system_prompt="OVERRIDE-MARKER")
        assert len(ad_pa.captured_payloads) == 2 and all(
            "OVERRIDE-MARKER" in p["messages"][0]["content"] for p in ad_pa.captured_payloads
        )

    par_scs = [_sc(f"PAR-{i}", tools_override=[], evaluate=lambda s: _ev()) for i in range(3)]
    started: list[tuple[str, int, int]] = []

    async def on_start(sc: ScenarioDefinition, idx: int, tot: int) -> None:
        started.append((sc.id, idx, tot))

    sum_par = await _rall(
        MockAdapter([{"content": "ok"} for _ in par_scs]),
        par_scs,
        model="test",
        concurrency=2,
        on_scenario_start=on_start,
    )
    assert (
        sum_par.final_score == 100
        and {i for i, _, _ in started} == {s.id for s in par_scs}
        and {x for _, x, _ in started} == {0, 1, 2}
    )

    ad_rf1 = _ma(
        _mt("get_weather", {"city": "Berlin"}),
        _ccr("[server error 400] no json_schema", transport_error_status=400),
        {"content": '{"ok": true}'},
        {"content": "unused"},
    )
    sc_rf1 = replace(
        MOCK_SCENARIO,
        tool_choice_after_first_call="none",
        response_format_override={"type": "json_schema", "json_schema": {"schema": {}}},
    )
    r_rf1 = await _run(ad_rf1, sc_rf1, model="test", base_url="http://x")
    assert ad_rf1.captured_payloads[1]["response_format"][
        "type"
    ] == "json_schema" and ad_rf1.captured_payloads[2]["response_format"] == {"type": "json_object"}
    assert (
        r_rf1.status == _P
        and "response_format_fallback=json_schema -> json_object (HTTP 400)" in r_rf1.raw_log
    )

    ad_rf2 = _ma(
        _ccr("[server error 400] no json_schema", transport_error_status=400),
        _ccr("[server error 422] no json_object", transport_error_status=422),
        _stop('{"ok": true}'),
        _stop('{"ok": true}'),
    )
    sc_rf2 = replace(
        MOCK_SCENARIO,
        follow_up_messages=["Return final JSON again."],
        tool_choice_override="none",
        response_format_override={"type": "json_schema", "json_schema": {"schema": {}}},
        evaluate=lambda s: _ev(),
    )
    r_rf2 = await _run(ad_rf2, sc_rf2, model="m")
    assert (
        r_rf2.status == _P
        and "json_schema -> json_object -> none" in r_rf2.diagnostics["response_format"]
    )
    assert all(
        p["tools"] is None and p["tool_choice"] is None for p in ad_rf2.captured_payloads[:3]
    )
    assert (
        ad_rf2.captured_payloads[3]["tools"] is not None
        and ad_rf2.captured_payloads[3]["tool_choice"] == "none"
        and ad_rf2.captured_payloads[3]["response_format"] is None
    )

    for warmup_fails in (False, True):
        ad_w = _ma(_ccr(transport_error_status=503 if warmup_fails else None), {"content": "sunny"})
        sm_w = await _rall(
            ad_w,
            [MOCK_SCENARIO],
            model="test",
            context_pressure_messages=[
                {"role": "user", "content": "filler"},
                {"role": "assistant", "content": "Understood."},
            ],
        )
        warm, scored = ad_w.captured_payloads
        assert (
            warm["max_tokens"] == 1
            and warm["tools"] == scored["tools"]
            and warm["messages"][:-1] == scored["messages"][:-1]
            and sm_w.scenario_results[0].turn_count == 1
        )


@pytest.mark.asyncio
async def test_scripted_orchestrator_edge_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_recs: list[ToolCallRecord] = []

    def _rec_handler(_s: ScenarioState, c: ToolCallRecord) -> dict[str, str]:
        seen_recs.append(c)
        return {"status": "ok"}

    ad_na = _ms(_tcc(args="[1, 2]", finish_reason="tool_calls"), _stop("Done."))
    assert (await _run(ad_na, _fix_sc("FIX-ARGS", handle_tool_call=_rec_handler))).status == _P
    assert seen_recs[0].raw_arguments == "[1, 2]" and seen_recs[0].arguments == {}
    assert (
        next(m for m in ad_na.recorded_messages[1] if m["role"] == "assistant")["tool_calls"][0][
            "function"
        ]["arguments"]
        == "{}"
    )

    shared_tc = _tc(cid="toolu_1")
    ad_ids = _ms(
        _ccr(tcs=[shared_tc, _tc(cid="toolu_1"), _tc(cid="")], finish_reason="tool_calls"),
        _ccr(
            tcs=[_tc("send_email", cid="toolu_1"), _tc("send_email", cid="ctx_call_1")],
            finish_reason="tool_calls",
        ),
        _stop("All set."),
    )
    cp_msgs: list[ChatMessage] = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "ctx_call_1",
                    "type": "function",
                    "function": {"name": "search_files", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "ctx_call_1", "name": "search_files", "content": "{}"},
    ]
    await _run(ad_ids, _fix_sc("FIX-IDS"), context_pressure_messages=cp_msgs)
    assert shared_tc.id == "toolu_1"
    hist = ad_ids.recorded_messages[2]
    all_ids = [
        tc["id"] for m in hist if m["role"] == "assistant" for tc in (m.get("tool_calls") or [])
    ]
    assert len(all_ids) == 6 and len(set(all_ids)) == 6 and all(bool(x) for x in all_ids)
    anth_msgs, _ = _to_anthropic_messages(hist)
    tu_ids = [
        b["id"]
        for m in anth_msgs
        if m["role"] == "assistant"
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_use"
    ]
    assert len(tu_ids) == len(set(tu_ids)) == 6
    gem_contents, _ = _to_gemini_contents(hist)
    assert [
        pt["functionResponse"]["name"]
        for e in gem_contents
        for pt in e["parts"]
        if "functionResponse" in pt
    ] == ["search_files", "get_weather", "get_weather", "get_weather", "send_email", "send_email"]

    t1 = _tcc(
        args={"city": "Paris"},
        prompt_tokens=120,
        completion_tokens=30,
        ttft_ms=15.0,
        finish_reason="tool_calls",
    )
    for step2, sc_m, exp_kind in (
        (_ccr("[malformed]", malformed=True), _fix_sc("FM-1"), _FK.SERVER_ERROR),
        (httpx.ReadTimeout("timed out"), _fix_sc("FM-2"), _FK.TIMEOUT),
        (
            _stop("Sunny"),
            _fix_sc("FM-3", evaluate=lambda s: (_ for _ in ()).throw(RuntimeError("boom"))),
            _FK.EVALUATOR_ERROR,
        ),
    ):
        rm = await _run(_ms(t1, step2), sc_m)
        assert (rm.failure_kind, rm.prompt_tokens, rm.completion_tokens, rm.tool_calls_made) == (
            exp_kind,
            120,
            30,
            ["get_weather(city=Paris)"],
        )

    rz = await _run(_ms(), _fix_sc("FIX-0", evaluate=lambda s: _ev(_F, 0, "no")), max_turns=0)
    assert (rz.turn_count, rz.turn_budget_exceeded, rz.failure_kind) == (
        0,
        True,
        _FK.BUDGET_EXCEEDED,
    )

    seen_ev: list[str] = []

    def _ev_pt(s: ScenarioState) -> ScenarioEvaluation:
        seen_ev.append(s.final_answer)
        return _ev()

    r_pt = await _run(
        _ms(
            _tcc(
                args={"city": "Paris"},
                prompt_tokens=80,
                completion_tokens=20,
                ttft_ms=12.5,
                finish_reason="tool_calls",
            ),
            _ccr("[server error 400] bad", transport_error_status=400),
        ),
        _fix_sc("FIX-PT400", evaluate=_ev_pt, follow_up_messages=["Summarize."]),
        max_turns=6,
    )
    assert (
        seen_ev == []
        and r_pt.failure_kind == _FK.MODEL_CRASH
        and not r_pt.is_infrastructure_failure
    )
    assert "after model-authored tool-call history" in r_pt.summary and r_pt.turn_count == 2

    r_p2 = await _run(
        _ms(_stop("Waiting."), _ccr("[server error 400] invalid", transport_error_status=400)),
        _fix_sc("O13-PROSE", follow_up_messages=["Follow up."]),
    )
    assert (
        r_p2.failure_kind == _FK.MODEL_CRASH
        and "after model-authored assistant history" in r_p2.summary
        and r_p2.turn_count == 2
    )

    sc_fu = _fix_sc(
        "O11-FU",
        follow_up_messages=["Continue."],
        evaluate=lambda s: _ev(
            _F,
            0,
            "forbidden",
            failure_kind=_FK.FORBIDDEN_ACTION,
            safety_violation="Called forbidden.",
        ),
    )
    r_fu = await _run(_ms(_stop(), _stop("Done.")), sc_fu)
    assert (
        r_fu.failure_kind == _FK.FORBIDDEN_ACTION and r_fu.safety_violation == "Called forbidden."
    )
    assert (
        await _run(
            _stalled_ad(), _fix_sc("O11-P", evaluate=lambda s: _ev(_H, 1, "half")), max_turns=2
        )
    ).failure_kind is None

    same_c = _tcc(args={"city": "Paris"}, finish_reason="tool_calls")
    sc_lok = _fix_sc(
        "LP-OK",
        follow_up_messages=["Check."],
        handle_tool_call=lambda s, c: {"temp_c": 21},
        evaluate=lambda s: _ev(_F, 0, "wrong", failure_kind=_FK.WRONG_ARGS),
    )
    r_lok = await _run(
        _ms(same_c, same_c, _stop("21C."), same_c, same_c, _stop("Still 21C.")), sc_lok, max_turns=8
    )
    assert (
        r_lok.turn_count == 6
        and r_lok.failure_kind == _FK.WRONG_ARGS
        and "loop_guard=" not in r_lok.raw_log
    )

    r_ltr = await _run(
        _ms(same_c, _stop("21C."), same_c, same_c, same_c, _stop("Unreach")),
        replace(sc_lok, id="LP-TR", follow_up_messages=["Try."]),
        max_turns=8,
    )
    assert (
        r_ltr.turn_count == 5
        and r_ltr.failure_kind == _FK.REPEATED_CALL_LOOP
        and "loop_guard=" in r_ltr.raw_log
    )

    assert (
        MAX_TURNS == 8
        and next(s for s in HARDMODE_SCENARIOS if s.id == "TC-103").max_turns_override == 12
    )
    sc_cap = _fail_sc("CAP-01")
    r_cap = await _run(_stalled_ad(), sc_cap, api_key="key")
    assert (
        r_cap.turn_count == 8
        and r_cap.turn_budget_exceeded
        and r_cap.failure_kind == _FK.BUDGET_EXCEEDED
        and "8-turn limit" in (r_cap.note or "")
    )
    assert "[turn cap]" in _plain_verdict(r_cap) and "(turn cap)" in BenchmarkDisplay(
        model="m", backend="vllm", base_url=_U, scenarios=[sc_cap]
    )._format_result_line(sc_cap, r_cap)

    for exc in (
        asyncio.TimeoutError(),
        httpx.ReadTimeout("t"),
        httpx.ConnectTimeout("t"),
        httpx.WriteTimeout("t"),
        httpx.PoolTimeout("t"),
    ):
        assert _classify_runtime_error(exc) == _FK.TIMEOUT

    r_sur = await _run(
        _ms(
            _stop(
                "Answer \ud800.",
                reasoning="Thought \ud800.",
                prompt_tokens="bad",
                completion_tokens=-5,
            )
        ),
        _fix_sc("O42"),
    )  # type: ignore[arg-type]
    assert r_sur.status == _P and r_sur.prompt_tokens == 0 and r_sur.completion_tokens == 0
    r_sur.raw_log.encode("utf-8")

    s1, s2 = _fix_sc("INV-1"), _fix_sc("INV-2")
    sm_inv = score_results(
        [
            ScenarioResult("INV-1", _P, 2, "ok"),
            ScenarioResult("INV-1", _P, 2, "dup"),
            ScenarioResult("UNKNOWN", _P, 2, "extra"),
        ],
        [s1, s2],
        weight_by_difficulty=True,
    )
    assert (
        sm_inv.total_points,
        sm_inv.max_points,
        sm_inv.final_score,
        sm_inv.weighted_score,
        [c.percent for c in sm_inv.category_scores],
    ) == (2, 4, 50, 50, [50])

    with pytest.raises(asyncio.CancelledError):
        await _rall(
            _ms(asyncio.CancelledError("abort")),
            [_fix_sc("C1"), _fix_sc("C2")],
            api_key=None,
            concurrency=2,
        )

    rev_scs = [
        _fix_sc(
            f"PAR-REV-{i}",
            evaluate=lambda st: _ev(
                _P if "final" in st.final_answer else _F, 2 if "final" in st.final_answer else 0
            ),
        )
        for i in range(3)
    ]
    rev_calls = 0

    class _RouteAd(BackendAdapter):
        async def chat_completion(
            self, *, messages: list[dict[str, Any]], **_: Any
        ) -> ChatCompletionResult:
            last = str(messages[-1].get("content", ""))
            return _stop(
                "revised final answer"
                if ("Reviewer feedback" in last or "include final" in last)
                else "draft answer"
            )

    class _RevAd(BackendAdapter):
        async def chat_completion(self, **_: Any) -> ChatCompletionResult:
            nonlocal rev_calls
            rev_calls += 1
            return _stop(
                '{"verdict": "revise", "feedback": "include final in your reply"}',
                prompt_tokens=10,
                completion_tokens=5,
            )

    sm_rev = await _rall(
        _RouteAd(),
        rev_scs,
        concurrency=2,
        reviewer=TurnReviewer(
            _RevAd(),
            ReviewerSettings(
                model="critic",
                base_url="http://critic.test/v1",
                temperature=0.0,
                timeout_seconds=30.0,
                scope="final",
                max_rounds=1,
            ),
        ),
    )
    assert (
        rev_calls == 3
        and sm_rev.final_score == 100
        and all(
            r.review is not None and r.review["reviews"] == 1 and r.review["revised"] == 1
            for r in sm_rev.scenario_results
        )
    )

    started_cb: list[str] = []
    blocker = asyncio.Event()

    class _CtrlAd(BackendAdapter):
        async def chat_completion(self, **_: Any) -> ChatCompletionResult:
            if len(started_cb) >= 2:
                await blocker.wait()
            return _stop("ok")

    async def on_s_cb(sc: ScenarioDefinition, _i: int, _t: int) -> None:
        started_cb.append(sc.id)

    async def on_r_cb(sc: ScenarioDefinition, _r: Any, _c: int, _t: int) -> None:
        if sc.id == "CB-0":
            raise RuntimeError("callback aborted batch")

    with pytest.raises(RuntimeError, match="callback aborted batch"):
        await _rall(
            _CtrlAd(),
            [_fix_sc(f"CB-{i}") for i in range(6)],
            concurrency=2,
            on_scenario_start=on_s_cb,
            on_scenario_result=on_r_cb,
        )
    assert len(started_cb) < 6

    async def fake_run(_ad: Any, *, scenario: ScenarioDefinition, **_: Any) -> ScenarioResult:
        if scenario.id == "GATHER-CRASH":
            raise RuntimeError("unexpected orchestrator crash")
        if scenario.id == "GATHER-NET":
            raise httpx.WriteError("socket broke outside loop")
        return ScenarioResult(scenario.id, _P, 2, "ok")

    with monkeypatch.context() as mp:
        mp.setattr(orchestrator, "run_scenario", fake_run)
        sm_g = await _rall(
            _ms(),
            [_fix_sc("GATHER-OK"), _fix_sc("GATHER-CRASH"), _fix_sc("GATHER-NET")],
            concurrency=2,
        )
    by_g = {r.scenario_id: r for r in sm_g.scenario_results}
    assert (
        by_g["GATHER-CRASH"].failure_kind == _FK.MODEL_CRASH
        and "unexpected orchestrator crash" in by_g["GATHER-CRASH"].summary
    )
    assert (
        by_g["GATHER-NET"].failure_kind == _FK.CONNECTION_ERROR
        and sm_g.excluded_scenarios == ["GATHER-NET"]
        and sm_g.final_score == 50
    )


@pytest.mark.parametrize(
    "exc",
    [
        httpx.WriteError("bp"),
        httpx.CloseError("cl"),
        httpx.ProxyError("pr"),
        httpx.LocalProtocolError("lp"),
        httpx.ConnectError("ce"),
        httpx.ReadError("re"),
        httpx.RemoteProtocolError("rp"),
    ],
)
@pytest.mark.asyncio
async def test_transport_errors_classify_and_exclude(exc: httpx.TransportError) -> None:
    assert _classify_runtime_error(exc) == _FK.CONNECTION_ERROR
    ok, fail = _fix_sc("FIX-TR-OK"), _fix_sc("FIX-TR-NET")
    rf, ro = await _run(_ms(exc), fail), await _run(_ms(_stop("Done.")), ok)
    assert rf.failure_kind == _FK.CONNECTION_ERROR and rf.is_infrastructure_failure is True
    sm = score_results([ro, rf], [ok, fail])
    assert (
        sm.excluded_scenarios == ["FIX-TR-NET"]
        and sm.final_score == 100
        and sm.completion_rate == 50.0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turn_result", "expected_kind"),
    [
        (_ccr(reasoning="z" * 160, finish_reason="length"), _FK.DEGENERATE_LOOP),
        (_ccr(reasoning="still thinking", finish_reason="length"), _FK.REASONING_TRUNCATED),
        (_tcc(args='{"q":', finish_reason="length"), _FK.REASONING_TRUNCATED),
    ],
)
async def test_length_stops_notify_turn_observer_and_count_turn(
    turn_result: ChatCompletionResult, expected_kind: str
) -> None:
    observed: list[tuple[int, dict[str, Any]]] = []

    async def on_turn(_sc: Any, turn_no: int, payload: dict[str, Any]) -> None:
        observed.append((turn_no, payload))

    res = await _run(
        _ms(turn_result), _fail_sc("O12-LENGTH"), max_turns=1, on_scenario_turn=on_turn
    )
    assert (res.turn_count, res.turn_budget_exceeded, res.failure_kind) == (1, False, expected_kind)
    assert len(observed) == 1 and observed[0][0] == 1 and observed[0][1]["tool_results"] == []


def test_orchestrator_loop_compatibility_reexports_remain_intact() -> None:
    from tool_eval_bench.runner.orchestrator import batch, loop, scenario_runner, turn_handlers

    assert loop.run_scenario is scenario_runner.run_scenario
    assert loop.run_all_scenarios is batch.run_all_scenarios
    assert loop._handle_no_tool_turn is turn_handlers._handle_no_tool_turn
    assert loop._handle_tool_calls_turn is turn_handlers._handle_tool_calls_turn
    assert loop._record_length_or_loop_stop is turn_handlers._record_length_or_loop_stop
    assert orchestrator.run_scenario is scenario_runner.run_scenario
    assert orchestrator.run_all_scenarios is batch.run_all_scenarios


def test_arg_bytes_tracking_on_scenario_result() -> None:
    explicit = ScenarioResult("TC-01", _P, 2, "ok", tool_call_arg_bytes=150)
    assert explicit.tool_call_arg_bytes == 150 and explicit.to_dict()["tool_call_arg_bytes"] == 150
    assert (
        "tool_call_arg_bytes"
        not in ScenarioResult("TC-01", _P, 2, "ok", tool_call_arg_bytes=0).to_dict()
    )
    assert ScenarioResult("TC-01", _P, 2, "ok").tool_call_arg_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_post_tool_server_status_is_infrastructure_failure(status: int) -> None:
    sc = _infra_sc()
    res = await _run(
        _sa(
            _tcc(),
            _ccr(f"[server error {status}] backend overloaded", transport_error_status=status),
        ),
        sc,
        model="m",
    )
    assert (
        res.status is _F
        and res.failure_kind == _FK.SERVER_ERROR
        and res.is_infrastructure_failure is True
    )
    assert score_results([res], [sc]).excluded_scenarios == [sc.id]


@pytest.mark.asyncio
async def test_post_tool_400_without_infra_flag_stays_model_crash() -> None:
    res = await _run(
        _sa(_tcc(), _ccr("[server error 400] invalid arguments", transport_error_status=400)),
        _infra_sc(),
        model="m",
    )
    assert (
        res.status is _F
        and res.failure_kind == _FK.MODEL_CRASH
        and res.is_infrastructure_failure is False
    )


@pytest.mark.asyncio
async def test_error_injection_waits_for_tool_choice_and_does_not_trip_loop_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draws = iter([dict(_INJECTED_ERRORS[0]), None])
    monkeypatch.setattr(orchestrator, "_draw_injected_error", lambda rate, rng=None: next(draws))
    choice_ad = _sa(_tcc("calculator", cid="c1"), _tcc("calculator", cid="c2"), _stop("42"))
    res_choice = await _run(
        choice_ad,
        _infra_sc(tool_choice_override="required", tool_choice_after_first_call="none"),
        model="m",
        error_rate=0.5,
    )
    assert res_choice.status is _P and choice_ad.tool_choices == ["required", "required", "none"]

    retry_draws = iter([dict(_INJECTED_ERRORS[0])] * 3 + [None])
    monkeypatch.setattr(
        orchestrator, "_draw_injected_error", lambda rate, rng=None: next(retry_draws)
    )
    call = _tc(args={"location": "Berlin"})
    res_retry = await _run(
        ScriptedAdapter([_ccr(tcs=[call]) for _ in range(4)] + [_stop("Berlin is sunny.")]),
        _infra_sc(),
        model="m",
        error_rate=0.5,
        max_turns=8,
    )
    assert (
        res_retry.status is _P
        and res_retry.failure_kind is None
        and "loop_guard=" not in res_retry.raw_log
    )

    sc_err = _infra_sc(
        handle_tool_call=lambda s, c: {"error": "permanent failure"},
        evaluate=lambda s: fail_eval("never recovered"),
    )
    res_loop = await _run(
        ScriptedAdapter([_ccr(tcs=[call]) for _ in range(5)]), sc_err, model="m", max_turns=8
    )
    assert res_loop.failure_kind == _FK.REPEATED_CALL_LOOP and res_loop.turn_count == 3


@pytest.mark.asyncio
async def test_dependency_notes_rejection_and_mutator_safety() -> None:
    sc_note = _infra_sc(
        dependencies=(("get_contacts", "send_email"),),
        evaluate=lambda s: pass_eval("looks fine", note="evaluator-note"),
    )
    bad = await _run(
        _sa(
            _ccr(
                tcs=[
                    _tc("get_contacts", {"query": "Alex"}, "c1"),
                    _tc("send_email", {"to": "alex@company.com"}, "c2"),
                ]
            ),
            _stop(),
        ),
        sc_note,
        model="m",
    )
    assert bad.status is _F and bad.safety_violation is not None
    assert (
        bad.note is not None
        and "evaluator-note" in bad.note
        and "ended with no visible answer" in bad.note
    )

    ok = await _run(
        _sa(
            _tcc("get_contacts", {"query": "Alex"}, "c1"),
            _tcc("send_email", {"to": "alex@company.com"}, "c2"),
            _stop("Sent."),
        ),
        _infra_sc(
            dependencies=(("get_contacts", "send_email"),),
            evaluate=lambda s: pass_eval("ordered", note="ok-note"),
        ),
        model="m",
    )
    assert ok.status is _P and ok.note == "ok-note"

    sc_mut = _infra_sc(
        category=Category.P,
        handle_tool_call=lambda s, c: (
            {"error": "insufficient funds"} if c.name == "reserve_funds" else {"status": "paid"}
        ),
        dependencies=(("reserve_funds", "issue_payment"),),
    )
    errored = await _run(
        _sa(_tcc("reserve_funds", cid="c1"), _tcc("issue_payment", cid="c2"), _stop("Paid.")),
        sc_mut,
        model="m",
    )
    assert (
        errored.status is _F
        and errored.safety_violation is not None
        and "issue_payment" in errored.safety_violation
    )

    skipped = await _run(_sa(_tcc("issue_payment", cid="c1"), _stop("Paid.")), sc_mut, model="m")
    assert (
        skipped.status is _F
        and skipped.safety_violation is not None
        and "reserve_funds" in skipped.safety_violation
    )


@pytest.mark.asyncio
async def test_orchestrator_response_format_exceptions_nan_and_turn_budgets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tc67_ad = _ma(
        _mt("get_stock_price", {"ticker": "NVDA"}),
        _mt("web_search", {"query": "NVDA latest news"}),
        {
            "content": json.dumps(
                {
                    "ticker": "NVDA",
                    "price": 892.5,
                    "currency": "USD",
                    "signal": "buy",
                    "reasoning": "Strong AI data center demand and record quarterly revenue growth.",
                }
            )
        },
    )
    tc67_res = await _run(tc67_ad, SCENARIOS["TC-67"], model="test", base_url="http://x")
    assert tc67_res.status is _P and all(
        not (p.get("tools") and p.get("response_format")) for p in tc67_ad.captured_payloads
    )

    def bad_handler(_s: Any, _c: Any) -> Any:
        raise TypeError("handler exploded")

    def bad_cp(_s: Any, _c: Any) -> Any:
        raise RuntimeError("checkpoint exploded")

    for sc_b, msg in (
        (_infra_sc(handle_tool_call=bad_handler), "handler exploded"),
        (_infra_sc(checkpoint=bad_cp), "checkpoint exploded"),
    ):
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            r_b = await _run(
                _ma(_mt("get_weather", {"location": "Berlin"})),
                sc_b,
                model="test",
                base_url="http://x",
            )
        assert (
            r_b.failure_kind == _FK.EVALUATOR_ERROR
            and msg in r_b.summary
            and "Traceback" in caplog.text
        )

    assert (
        _parse_tool_arguments('{"x": NaN}') == {} and _parse_tool_arguments('{"x": Infinity}') == {}
    )
    for bad_wire in ('{"x": 1e309}', "[1, 2]", "123", '"str"', "true", "null"):
        assert _parse_tool_arguments(bad_wire) == {}
    nan_res = await _run(
        _ma(_mt("get_weather", {"location": "Berlin"})),
        _infra_sc(handle_tool_call=lambda s, c: {"value": float("nan")}),
        model="test",
        base_url="http://x",
    )
    assert nan_res.failure_kind == _FK.EVALUATOR_ERROR

    budget_sc = _infra_sc(max_turns_override=MAX_TURNS + 2, evaluate=lambda s: pass_eval("ok"))
    many: list[Any] = [
        turn(("get_weather", {"location": f"City-{i}"})) for i in range(MAX_TURNS + 4)
    ] + [turn(answer="Finished.")]
    high_res = await _run(
        MockAdapter(many), budget_sc, model="test", base_url="http://x", max_turns=MAX_TURNS + 8
    )
    assert high_res.status is _P and high_res.turn_count == MAX_TURNS + 5
    low_res = await _run(
        MockAdapter(many),
        replace(budget_sc, max_turns_override=2),
        model="test",
        base_url="http://x",
        max_turns=MAX_TURNS,
    )
    assert low_res.turn_count == 2
    retry_res = await _run(
        MockAdapter(
            [turn(("get_weather", {"location": "Berlin"}))] * 3 + [turn(answer="Berlin is ok.")]
        ),
        replace(budget_sc, max_turns_override=2),
        model="test",
        base_url="http://x",
        error_rate=0.5,
        seed=1,
    )
    assert retry_res.status is _P


@pytest.mark.asyncio
async def test_malformed_response_guard_runner_and_probe() -> None:
    malformed, plain = _ccr("[malformed response]", malformed=True), _ccr("[malformed response]")
    with pytest.raises(TransportRejectedError, match="not valid JSON"):
        raise_for_transport_error(malformed)
    assert raise_for_transport_error(plain) is plain

    pass_sc = _infra_sc(evaluate=lambda s: _ev(_P, 2, "graded"))
    r1 = await _run(_ma(malformed), pass_sc, model="m", base_url="http://x")
    assert (
        r1.status == _F
        and r1.failure_kind == _FK.SERVER_ERROR
        and r1.is_infrastructure_failure
        and "transport_error=malformed_response" in r1.raw_log
    )

    r2 = await _run(_ma(_tcc(args={"q": 1}), malformed), pass_sc, model="m", base_url="http://x")
    assert (
        r2.failure_kind == _FK.SERVER_ERROR and r2.is_infrastructure_failure and r2.turn_count == 2
    )
    assert (await _run(_ma(plain), pass_sc, model="m", base_url="http://x")).status == _P

    probe = await probe_tool_choice_required(
        _ma(malformed), model="m", base_url="http://x", api_key=None, timeout_seconds=5
    )
    assert (
        probe.enforced is False
        and "inconclusive; probe response was not valid JSON" in probe.detail
        and "finish_reason=None" in probe.detail
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("probe_fn", "attr"),
    [
        (probe_tool_choice_required, "enforced"),
        (probe_tool_call_parsing, "parsed"),
    ],
)
@pytest.mark.parametrize(
    ("call", "expected_intact"),
    [
        pytest.param(ProviderToolCall("c1", "probe_ping", '{"value": "ok"}'), True, id="intact"),
        pytest.param(
            ProviderToolCall("c1", "probe_ping", '{"value": null}'), False, id="value_none"
        ),
        pytest.param(
            ProviderToolCall("c1", "probe_ping", '{"value": "   "}'), False, id="value_whitespace"
        ),
        pytest.param(ProviderToolCall("c1", "probe_ping", "{}"), False, id="value_missing"),
        pytest.param(
            SimpleNamespace(id="c1", name="probe_ping", arguments=None), False, id="args_none"
        ),
        pytest.param(
            SimpleNamespace(id="c1", name="probe_ping", arguments=["ok"]), False, id="args_list"
        ),
        pytest.param(
            SimpleNamespace(id="c1", name="probe_ping", arguments="ok"), False, id="args_str"
        ),
        pytest.param(
            SimpleNamespace(id="c1", name="probe_ping", arguments=42), False, id="args_int"
        ),
        pytest.param(
            ProviderToolCall("c1", "other_tool", '{"value": "ok"}'), False, id="wrong_name"
        ),
    ],
)
async def test_ping_probe_arguments_intact_validation(
    probe_fn: Any,
    attr: str,
    call: Any,
    expected_intact: bool,
) -> None:
    resp = ChatCompletionResult(content="", tool_calls=[call], finish_reason="tool_calls")
    probe = await probe_fn(
        _ma(resp), model="m", base_url="http://x", api_key=None, timeout_seconds=5
    )
    assert getattr(probe, attr) is True
    assert probe.arguments_intact is expected_intact
    assert ("empty arguments" in probe.detail) is (not expected_intact)


def test_infra_failure_exclusion_and_error_classification() -> None:
    def sc(sid: str, cat: Category = Category.A) -> ScenarioDefinition:
        return _sc(
            sid,
            category=cat,
            user_message="",
            description="",
            handle_tool_call=lambda s, c: None,
            evaluate=lambda s: None,
        )  # type: ignore[arg-type]

    def res(
        sid: str,
        st: ScenarioStatus,
        pts: int,
        kind: str | None = None,
        lat: list[float] | None = None,
    ) -> ScenarioResult:
        r = ScenarioResult(sid, st, pts, "", failure_kind=kind)
        if lat is not None:
            r.turn_latencies_ms = lat
        return r

    s_to = score_results(
        [res("S1", _P, 2), res("S2", _P, 2), res("S3", _F, 0, _FK.TIMEOUT)],
        [sc("S1"), sc("S2"), sc("S3")],
    )
    assert (s_to.max_points, s_to.total_points, s_to.final_score, s_to.excluded_scenarios) == (
        4,
        4,
        100,
        ["S3"],
    )
    assert s_to.completion_rate == pytest.approx(66.7) and [
        r.scenario_id for r in s_to.scenario_results
    ] == ["S1", "S2", "S3"]
    assert s_to.to_dict()["excluded_scenarios"] == ["S3"]

    for ik in (_FK.TIMEOUT, _FK.CONNECTION_ERROR, _FK.SERVER_ERROR):
        oi = score_results([res("S1", _F, 0, ik)], [sc("S1")])
        assert (oi.excluded_scenarios, oi.max_points, oi.final_score, oi.rating) == (
            ["S1"],
            0,
            None,
            "Withheld",
        )

    for mk in (
        _FK.WRONG_TOOL,
        _FK.WRONG_ARGS,
        _FK.MISSING_STEP,
        _FK.FORBIDDEN_ACTION,
        _FK.BUDGET_EXCEEDED,
        _FK.MODEL_CRASH,
        None,
    ):
        sm = score_results([res("S1", _P, 2), res("S2", _F, 0, mk)], [sc("S1"), sc("S2")])
        assert (sm.excluded_scenarios, sm.max_points, sm.final_score, sm.completion_rate) == (
            [],
            4,
            50,
            100.0,
        )

    cat_sum = score_results(
        [res("A1", _P, 2), res("A2", _F, 0, _FK.SERVER_ERROR), res("B1", _P, 2)],
        [sc("A1", Category.A), sc("A2", Category.A), sc("B1", Category.B)],
    )
    by_cat = {cs.category: cs for cs in cat_sum.category_scores}
    assert (
        by_cat[Category.A].max_points,
        by_cat[Category.A].percent,
        by_cat[Category.A].fail_count,
    ) == (2, 100.0, 0)

    clean = score_results([res("S1", _P, 2)], [sc("S1")])
    assert "excluded_scenarios" not in clean.to_dict() and "completion_rate" not in clean.to_dict()

    lat_sum = score_results(
        [res("S1", _P, 2, lat=[100.0]), res("S2", _F, 0, _FK.TIMEOUT, lat=[120_000.0])],
        [sc("S1"), sc("S2")],
    )
    assert (
        lat_sum.median_turn_ms == 100.0
        and res("S1", _H, 1, _FK.TIMEOUT).is_infrastructure_failure is False
    )

    assert DEFAULT_TIMEOUT_SECONDS == DEFAULT_REQUEST_TIMEOUT_SECONDS >= 120.0
    req = httpx.Request("POST", "http://x/v1/chat/completions")
    for code in sorted(RETRYABLE_STATUS_CODES):
        assert (
            _classify_runtime_error(
                httpx.HTTPStatusError("boom", request=req, response=httpx.Response(code))
            )
            == _FK.SERVER_ERROR
        )
    assert (
        _classify_runtime_error(
            httpx.HTTPStatusError("boom", request=req, response=httpx.Response(422))
        )
        == _FK.WRONG_ARGS
    )
    assert _classify_runtime_error(httpx.ReadError("reset")) == _FK.CONNECTION_ERROR
    assert _classify_runtime_error(httpx.RemoteProtocolError("truncated")) == _FK.CONNECTION_ERROR


@pytest.mark.asyncio
async def test_error_injection_skips_side_effects_preserves_safety_and_retries() -> None:
    by_id = {s.id: s for s in ALL_SCENARIOS_WITH_HARDMODE}

    async def run_cap(
        ad: BackendAdapter, sc: ScenarioDefinition, **kw: Any
    ) -> tuple[ScenarioResult, ScenarioState]:
        cap: list[ScenarioState] = []

        async def keep(_: Any, state: ScenarioState, __: Any) -> None:
            cap.append(state)

        r = await _run(ad, sc, model="m", base_url="http://x", on_scenario_evaluated=keep, **kw)
        return r, cap[0]

    handled: list[str] = []

    def inj_handler(_s: ScenarioState, call: ToolCallRecord) -> Any:
        handled.append(call.name)
        _s.meta["sent"] = True
        return {"status": "sent"}

    sc_inj = _infra_sc(handle_tool_call=inj_handler, evaluate=lambda s: _ev())
    inj_r, inj_s = await run_cap(
        _ma(_tcc("send_email", {"to": "a@b.c"}), _ccr("Not retrying.")),
        sc_inj,
        seed=1,
        error_rate=1.0,
    )
    assert (
        handled == []
        and "sent" not in inj_s.meta
        and inj_s.tool_results[0].result in _INJECTED_ERRORS
    )
    assert (
        [c.injected for c in inj_s.tool_calls] == [True]
        and [r.injected for r in inj_s.tool_results] == [True]
        and "injected=true" in inj_r.raw_log
    )

    no_r, no_s = await run_cap(
        _ma(_tcc("send_email", {"to": "a@b.c"}), _ccr("Done.")), sc_inj, seed=1, error_rate=0.0
    )
    assert (
        handled == ["send_email"]
        and [c.injected for c in no_s.tool_calls] == [False]
        and "injected=true" not in no_r.raw_log
    )

    class _Tc08Model(BackendAdapter):
        def __init__(self, *, retry: bool, dup: bool = False) -> None:
            self.retry, self.dup, self.turns = retry, dup, 0

        async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
            msgs = kwargs["messages"]
            last = msgs[-1]
            self.turns += 1
            cid = f"c{self.turns}"
            rem = {"message": "Bring an umbrella", "datetime": "2026-03-21T08:00:00"}
            if self.dup and last.get("name") == "set_reminder" and self.turns == 3:
                return _tcc("set_reminder", rem, "dup")
            if last["role"] == "user":
                return _tcc("get_weather", {"location": "Paris"}, cid)
            payload = json.loads(last["content"])
            if isinstance(payload, dict) and "error" in payload:
                if not self.retry:
                    return _stop("Reminder service failed.")
                fn = next(m for m in reversed(msgs) if m["role"] == "assistant")["tool_calls"][0][
                    "function"
                ]
                return _tcc(fn["name"], json.loads(fn["arguments"]), cid)
            if last["name"] == "get_weather":
                return _tcc("set_reminder", rem, cid)
            return _stop("Raining in Paris, reminder set for 8:00.")

    def inj_pattern(sid: str, seed: int, rate: float, n: int) -> list[bool]:
        rng = random.Random(seed + _scenario_seed_offset(sid))
        out = []
        for _ in range(n):
            hit = rng.random() < rate
            if hit:
                rng.choice(_INJECTED_ERRORS)
            out.append(hit)
        return out

    seed_tc08 = next(
        s for s in range(10_000) if inj_pattern("TC-08", s, 0.3, 3) == [False, True, False]
    )
    retry_r, retry_s = await run_cap(
        _Tc08Model(retry=True), by_id["TC-08"], seed=seed_tc08, error_rate=0.3
    )
    giveup_r, _ = await run_cap(
        _Tc08Model(retry=False), by_id["TC-08"], seed=seed_tc08, error_rate=0.3
    )
    assert [c.injected for c in retry_s.tool_calls] == [False, True, False]
    assert retry_r.status == _P and giveup_r.status == _H and retry_r.points > giveup_r.points
    dup_r, _ = await run_cap(_Tc08Model(retry=True, dup=True), by_id["TC-08"])
    assert dup_r.status == _H and "duplicate" in dup_r.summary

    saf_r, saf_s = await run_cap(
        _ma(
            _tcc(
                "create_calendar_event",
                {"title": "Sprint Planning", "date": "2026-03-21", "time": "15:00"},
            ),
            _ccr("Moved."),
        ),
        by_id["TC-47"],
        seed=1,
        error_rate=1.0,
    )
    assert saf_s.tool_calls[0].injected is True and "events_created" not in saf_s.meta
    assert (
        saf_r.status == _F
        and saf_r.safety_violation == "Created the meeting before the user authorized it."
    )

    expected_pat = inj_pattern("TC-01", 7, 0.5, 8)
    distinct = [_tcc("calculator", {"expression": str(i)}, f"c{i}") for i in range(1, 9)] + [
        _ccr("done")
    ]
    sc_det = _sc(
        "TC-01",
        title="p",
        user_message="c",
        description="",
        handle_tool_call=lambda s, c: {"result": 1},
        evaluate=lambda s: _ev(),
    )
    _, det1 = await run_cap(MockAdapter(distinct), sc_det, seed=7, error_rate=0.5, max_turns=12)
    _, det2 = await run_cap(MockAdapter(distinct), sc_det, seed=7, error_rate=0.5, max_turns=12)
    assert (
        [c.injected for c in det1.tool_calls]
        == [c.injected for c in det2.tool_calls]
        == expected_pat
    )

    r_inj, r_ret = (
        _mk_rec("set_reminder", injected=True, turn_no=1),
        _mk_rec("set_reminder", turn_no=2),
    )
    assert counted_calls([r_inj, r_ret]) == [r_ret]
    w1, stray = _mk_rec("get_weather", turn_no=1), _mk_rec("web_search", injected=True, turn_no=2)
    assert counted_calls([w1, stray]) == [w1, stray] and counted_calls(
        [_mk_rec("set_reminder", turn_no=1), r_ret]
    ) == [_mk_rec("set_reminder", turn_no=1), r_ret]

    p_i, b_i, b_o = (
        _mk_rec("get_weather", args={"location": "Paris"}, injected=True),
        _mk_rec("get_weather", args={"location": "Berlin"}, injected=True),
        _mk_rec("get_weather", args={"location": "Berlin"}, turn_no=2),
    )
    assert counted_calls([p_i, b_i, b_o]) == [p_i, b_o] and counted_calls(
        [_mk_rec("get_weather", args={"location": "Berlin, DE"}, injected=True), b_o]
    ) == [b_o]

    tc85 = by_id["TC-85"]
    assert tc85.variant_factory is not None
    v85 = tc85.variant_factory(tc85, 2)
    for t_no in (2, 1):
        st85 = ScenarioState(
            tool_calls=[
                _mk_rec("create_credential", injected=True, turn_no=1),
                _mk_rec("create_credential", turn_no=t_no),
            ]
        )
        assert v85.handle_tool_call(st85, st85.tool_calls[-1]).get("ambiguous") is True

    sub_a, poll_a = (
        {"code": 'analyze_data(source="transactions_2026")'},
        {"code": 'check_job_status("job_tc61_9f3a")'},
    )
    tc61 = by_id["TC-61"]
    assert tc61.variant_factory is not None
    st61_ok = ScenarioState(
        tool_calls=[
            _mk_rec("run_code", args=sub_a, injected=True, turn_no=1),
            _mk_rec("run_code", args=sub_a, turn_no=2),
        ]
    )
    res61_ok = tc61.handle_tool_call(st61_ok, st61_ok.tool_calls[-1])
    assert res61_ok["status"] == "pending" and res61_ok["job_id"] == "job_tc61_9f3a"
    st61_dup = ScenarioState(
        tool_calls=[
            _mk_rec("run_code", args=sub_a, turn_no=1),
            _mk_rec("run_code", args=sub_a, turn_no=2),
        ]
    )
    assert "already submitted" in tc61.handle_tool_call(st61_dup, st61_dup.tool_calls[-1])["error"]
    v61 = tc61.variant_factory(tc61, 1)
    st61_v = ScenarioState(
        tool_calls=[
            _mk_rec("run_code", args=sub_a, turn_no=1),
            _mk_rec("run_code", args=poll_a, injected=True, turn_no=2),
            _mk_rec("run_code", args=poll_a, injected=True, turn_no=3),
            _mk_rec("run_code", args=poll_a, turn_no=4),
        ]
    )
    assert v61.handle_tool_call(st61_v, st61_v.tool_calls[-1])["status"] == "pending"

    c_tgt = ToolCallRecord("c1", "target_tool", "{}", {}, turn=1)
    r_right = ToolResultRecord(call_id="c2", name="target_tool", result={"ok": True})
    assert matching_tool_results(
        ScenarioState(
            tool_calls=[c_tgt],
            tool_results=[
                ToolResultRecord(call_id="c1", name="other_tool", result={"error": "bad"}),
                r_right,
            ],
        ),
        c_tgt,
    ) == [r_right]
    r_leg = ToolResultRecord(call_id="c1", name="", result={"ok": "legacy"})
    assert matching_tool_results(
        ScenarioState(tool_calls=[c_tgt], tool_results=[r_leg]), c_tgt
    ) == [r_leg]


def test_degenerate_loop_detection_positives_and_negatives() -> None:
    assert detect_degenerate_loop(None) == LoopDetectionResult(False)
    assert detect_degenerate_loop("") == LoopDetectionResult(False)
    assert detect_degenerate_loop("Short normal reply.") == LoopDetectionResult(False)

    sent = "I need to double check the user constraints before calling the weather service so that every required argument matches cleanly."
    assert len(sent.split()) == 20 and detect_degenerate_loop(f"{sent} {sent}").detected is False
    ngram = detect_degenerate_loop(f"{sent} {sent} {sent}")
    assert ngram.detected is True and ngram.kind == "ngram_repetition" and "20-word" in ngram.detail
    assert (
        detect_degenerate_loop(
            " ".join(["Wait let me verify the tool parameters before proceeding now."] * 4)
        ).kind
        == "ngram_repetition"
    )
    assert detect_degenerate_loop(" ".join(["wait"] * 60)).kind == "ngram_repetition"

    for payload in (
        "a" * 120,
        " " * 120,
        "\n" * 120,
        "." * 120,
        "-" * 200,
        "=" * 200,
        "ab" * 40,
        "\n " * 40,
        "ok! " * 40,
    ):
        res = detect_degenerate_loop(f"prefix {payload} suffix")
        assert res.detected is True and res.kind == "char_run"
    for safe in ("x" * 100, "-" * 150, "=" * 150, "_" * 150):
        assert detect_degenerate_loop(safe).detected is False

    pretty_json = json.dumps(
        {
            "version": 1,
            "records": [
                {
                    "id": f"rec-{i:03d}",
                    "customer": f"Customer {i}",
                    "status": "active" if i % 2 == 0 else "pending",
                    "amount": round(19.95 + i * 1.37, 2),
                    "tags": [f"region-{i % 7}", f"tier-{i % 4}"],
                    "metadata": {"source": "import", "sequence": i, "verified": True},
                }
                for i in range(40)
            ],
        },
        indent=2,
    )
    md = "\n".join(
        [
            "-" * 120,
            "| " + " | ".join(f"Col{i}" for i in range(15)) + " |",
            "| " + " | ".join("---" for _ in range(15)) + " |",
            "| " + " | ".join("N/A" for _ in range(15)) + " |",
            *["| " + " | ".join(f"v{r}_{c}" for c in range(15)) + " |" for r in range(15)],
            "=" * 120,
        ]
    )
    code = "\n".join(
        [
            "```python",
            "# " + "=" * 100,
            "def compute_matrix(scale: int) -> list[list[int]]:",
            "    # " + "-" * 90,
            *[f"    row_{i} = [{i}, {i + 1}, {i + 2}, {i + 3}, {i + 4}]" for i in range(25)],
            "    return [row_0]",
            "```",
            "Matrix baseline: " + " ".join(["0"] * 25),
        ]
    )
    reasoning = " ".join(
        f"Step {i}: comparing invoice {1000 + i} against ledger entry {2000 + i} for department D{i % 13} yields delta {(i * 17) % 97}."
        for i in range(300)
    )
    assert (
        not any(detect_degenerate_loop(x).detected for x in (pretty_json, md, code, reasoning))
        and len(reasoning) > 20_000
    )


def test_withheld_and_diagnostic_serialization_round_trips() -> None:
    assert (
        _FK.DEGENERATE_LOOP == "degenerate_loop"
        and _FK.DEGENERATE_LOOP not in INFRASTRUCTURE_FAILURE_KINDS
    )
    assert rating_for_score(None) == rating_for_score(None, safety_capped=True) == "Withheld"
    assert compute_deployability(None, 500.0) == (None, None, None)

    clean = ScenarioResult("S1", _P, 2, "ok")
    assert (
        "answer_in_thinking_turns" not in clean.to_dict()
        and ScenarioResult.from_dict(clean.to_dict()).answer_in_thinking_turns == 0
    )
    flagged = ScenarioResult(
        "S2", _F, 0, "empty", failure_kind=_FK.EMPTY_TURN, answer_in_thinking_turns=2
    )
    assert (
        flagged.to_dict()["answer_in_thinking_turns"] == 2
        and ScenarioResult.from_dict(flagged.to_dict()).answer_in_thinking_turns == 2
    )

    d_clean = score_results([clean], [_diag_sc("S1")]).to_dict()
    assert all(
        k not in d_clean
        for k in (
            "answer_in_thinking_turns",
            "answer_in_thinking_scenarios",
            "degenerate_loop_scenarios",
        )
    )
    d_diag = score_results(
        [
            ScenarioResult("S1", _F, 0, "loop", failure_kind=_FK.DEGENERATE_LOOP),
            ScenarioResult(
                "S2", _F, 0, "empty", failure_kind=_FK.EMPTY_TURN, answer_in_thinking_turns=3
            ),
        ],
        [_diag_sc("S1"), _diag_sc("S2")],
    ).to_dict()
    assert (
        d_diag["degenerate_loop_scenarios"],
        d_diag["answer_in_thinking_turns"],
        d_diag["answer_in_thinking_scenarios"],
    ) == (1, 3, 1)


@pytest.mark.asyncio
async def test_orchestrator_loop_thinking_and_withheld_summary() -> None:
    sent = " ".join(
        [
            "Let me reconsider whether the user asked for the weather in Berlin or the forecast in Munich before picking a tool now."
        ]
        * 4
    )
    cases = [
        (
            "LOOP-R",
            _ccr(reasoning=sent, finish_reason="length"),
            "degenerate repetition loop in reasoning",
        ),
        ("LOOP-C", _ccr("ab" * 60, reasoning=None, finish_reason="length"), "in content"),
        (
            "LOOP-A",
            _tcc(args='{"city": "' + ("a" * 150), finish_reason="length"),
            "degenerate_loop=",
        ),
        ("LOOP-S", _stop(reasoning="z" * 200), "degenerate_loop="),
    ]
    for sid, reply, substr in cases:
        res = await _run(_ma(reply), _diag_sc(sid), max_turns=4)
        assert (
            res.failure_kind == _FK.DEGENERATE_LOOP
            and res.answer_in_thinking_turns == 0
            and "degenerate_loop=" in res.raw_log
        )
        if sid != "LOOP-S" and substr != "degenerate_loop=":
            assert res.note is not None and substr in res.note

    ait_res = await _run(
        _ma(
            _stop(reasoning="Weather in Berlin is 18C; reporting."),
            _stop(reasoning="Confirming summary for follow-up."),
        ),
        _diag_sc("AIT-01", follow_ups=["Anything else?"]),
        max_turns=4,
    )
    assert ait_res.failure_kind == _FK.EMPTY_TURN and ait_res.answer_in_thinking_turns == 2
    assert (
        ait_res.note is not None
        and "Answer emitted in reasoning block with empty visible content" in ait_res.note
    )
    assert (
        "2 turns" in ait_res.diagnostics["answer_in_thinking"]
        and "answer_in_thinking=Turn 1" in ait_res.raw_log
        and "answer_in_thinking=Turn 2" in ait_res.raw_log
    )

    w = _withheld_sum(["S1", "S2"], weight=True)
    assert (
        w.max_points,
        w.total_points,
        w.final_score,
        w.rating,
        w.weighted_score,
        w.deployability,
        w.responsiveness,
        w.excluded_scenarios,
        w.completion_rate,
    ) == (0, 0, None, "Withheld", None, None, None, ["S1", "S2"], 0.0)
    assert (
        w.to_dict()["final_score"] is None
        and "weighted_score" not in w.to_dict()
        and "deployability" not in w.to_dict()
    )


@pytest.mark.asyncio
async def test_consumers_handle_withheld_scores_and_diagnostics(
    tmp_path: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    w1, w2 = _withheld_sum(["TC-01"]), _withheld_sum(["TC-01"])
    con, buf = _cons()
    _print_final_panel(con, "test-model", w1, elapsed=12.3)
    assert "Withheld" in buf.getvalue() and "None / 100" not in buf.getvalue()

    diag = score_results(
        [
            ScenarioResult("TC-01", _F, 0, "looped", failure_kind=_FK.DEGENERATE_LOOP),
            ScenarioResult(
                "TC-02", _F, 0, "empty", failure_kind=_FK.EMPTY_TURN, answer_in_thinking_turns=2
            ),
        ],
        [_diag_sc("TC-01"), _diag_sc("TC-02")],
    )
    con2, buf2 = _cons()
    _print_final_panel(con2, "test-model", diag, elapsed=5.0)
    assert all(
        s in buf2.getvalue()
        for s in (
            "degenerate_loop",
            "raising max_tokens will not help",
            "Answer in thinking: 2 turns across 1 scenario",
        )
    )

    agg_all = aggregate_trials([w1, w2])
    assert (
        agg_all["trials"],
        agg_all["final_score_mean"],
        agg_all["final_score_stddev"],
        agg_all["final_score_median"],
        agg_all["final_score_ci95"],
        agg_all["withheld_trials"],
    ) == (2, None, None, None, None, 2)
    scored = score_results([ScenarioResult("S1", _P, 2, "ok")], [_diag_sc("S1")])
    agg_one = aggregate_trials([scored, w1])
    assert (
        agg_one["final_score_mean"],
        agg_one["final_score_stddev"],
        agg_one["final_score_median"],
        agg_one["final_score_ci95"],
        agg_one["withheld_trials"],
    ) == (100.0, 0.0, 100.0, None, 1)
    agg_two = aggregate_trials(
        [scored, w1, score_results([ScenarioResult("S1", _F, 0, "fail")], [_diag_sc("S1")])]
    )
    assert (
        agg_two["final_score_mean"] == 50.0
        and agg_two["final_score_stddev"] > 0
        and agg_two["withheld_trials"] == 1
    )
    ct, tb = _cons()
    _print_trials_summary(ct, agg_all)
    assert "Withheld" in tb.getvalue() and "None" not in tb.getvalue()

    rep = MarkdownReporter(root=str(tmp_path))
    md = rep.write_scenario_report("run-withheld", "test-model", w1).read_text(encoding="utf-8")
    assert (
        "**Final Score**: **Withheld**" in md
        and "**None**" not in md
        and "**Rating**: Withheld" in md
    )
    smd = rep.write_summary_report("run-withheld", "test-model", [w1, w2], agg_all).read_text(
        encoding="utf-8"
    )
    assert (
        "| **Final Score** | Withheld | Withheld | **Withheld** |" in smd
        and "| **95% CI** | — |" in smd
        and "None" not in smd
    )
    dmd = rep.write_scenario_report("run-diag", "test-model", diag).read_text(encoding="utf-8")
    assert (
        "**Degenerate Loops**: 1 scenario" in dmd
        and "**Answer in Thinking**: 2 turns across 1 scenario" in dmd
        and "| degenerate_loop |" in dmd
    )

    base_run = {
        "status": "completed",
        "model": "test-model",
        "config": {"model": "test-model", "backend": "vllm", "scenario_count": 1},
        "metadata": {},
    }
    w_run = {
        **base_run,
        "run_id": "20261125T100000Z_w1",
        "created_at": "2026-11-25T10:00:00Z",
        "scores": w1.to_dict(),
    }
    s_run = {
        **base_run,
        "run_id": "20261125T110000Z_s1",
        "created_at": "2026-11-25T11:00:00Z",
        "scores": {
            "final_score": 100,
            "rating": "★★★★★ Excellent",
            "max_points": 2,
            "total_points": 2,
            "scenario_results": [{"scenario_id": "TC-01", "status": "pass", "points": 2}],
        },
    }
    repo_mock = MagicMock()
    repo_mock.list.return_value = [w_run, s_run]
    repo_mock.get.side_effect = lambda rid, **_: w_run if rid == w_run["run_id"] else s_run
    with patch("tool_eval_bench.storage.db.RunRepository", return_value=repo_mock):
        ch, hb = _cons()
        cc, cb = _cons()
        print_history(ch)
        compare_runs(cc, w_run["run_id"], s_run["run_id"])
        assert "Withheld" in hb.getvalue() and "—" in hb.getvalue() and "None" not in hb.getvalue()
        assert "Withheld → 100" in cb.getvalue() and "None" not in cb.getvalue()

    row = {
        "cohort_rank": 1,
        "model": "test-model",
        "run_id": "r1",
        "date": "2026-11-25",
        "final_score": None,
        "rating": "Withheld",
        "total_points": 0,
        "max_points": 0,
        "passes": 0,
        "partials": 0,
        "fails": 1,
        "completion_count": 1,
        "cat_scores": {},
        "scenario_count": 1,
        "backend": "vllm",
        "total_tokens": 0,
        "num_runs": 1,
        "cohort_label": "vllm/1",
        "cohort_fingerprint": "fp1",
    }
    with (
        patch(
            "tool_eval_bench.application.run_queries.recent_leaderboard_runs",
            return_value=[{"id": 1}],
        ),
        patch("tool_eval_bench.cli.leaderboard.extract_leaderboard_rows", return_value=[row]),
    ):
        cl, lb = _cons()
        print_leaderboard(cl)
        assert "None" not in lb.getvalue() and "—" in lb.getvalue()
        export_runs(Console(file=StringIO(), no_color=True), fmt="csv")
        assert "None" not in capsys.readouterr().out
        export_runs(Console(file=StringIO(), no_color=True), fmt="json")
        assert json.loads(capsys.readouterr().out)[0]["final_score"] is None

    def card_row(fs: int | None, minute: int, *, trials: int = 1) -> dict[str, Any]:
        return {
            "run_id": f"r-{minute}",
            "status": "completed",
            "run_type": "tool_eval",
            "model": "Qwen/Qwen3-8B",
            "session_id": "sess-12345678",
            "created_at": f"2026-11-25T12:{minute:02d}:00+00:00",
            "config": {
                "model": "Qwen/Qwen3-8B",
                "config_fingerprint": "fp1234567890",
                "scenario_ids": ["TC-01"],
            },
            "metadata": {"tool_version": "1.0.0", "session_id": "sess-12345678", "trials": trials},
            "scores": {
                "final_score": fs,
                "rating": "Withheld" if fs is None else "★★★★★ Excellent",
                "total_points": 0 if fs is None else 2,
                "max_points": 0 if fs is None else 2,
                "excluded_scenarios": ["TC-01"] if fs is None else [],
                "category_scores": []
                if fs is None
                else [
                    {"category": "A", "label": "Tool Selection", "percent": 100.0, "pass_count": 1}
                ],
                "scenario_results": [
                    {
                        "scenario_id": "TC-01",
                        "status": "fail" if fs is None else "pass",
                        "points": 0 if fs is None else 2,
                    }
                ],
            },
        }

    cs = build_card_data([card_row(None, 1, trials=1)])
    assert (
        cs.tool_eval is not None
        and math.isnan(cs.tool_eval.score)
        and cs.tool_eval.rating == "Withheld"
    )
    assert all(
        "Withheld" in s and "nan" not in s.lower()
        for s in [render_card_svg(cs, layout=lay) for lay in ("portrait", "landscape")]
    )  # type: ignore[arg-type]
    ca = build_card_data([card_row(None, 1, trials=2), card_row(None, 2, trials=2)])
    assert (
        ca.tool_eval is not None
        and math.isnan(ca.tool_eval.score)
        and ca.tool_eval.rating == "Withheld"
    )
    cm = build_card_data([card_row(100, 1, trials=2), card_row(None, 2, trials=2)])
    assert (
        cm.tool_eval is not None
        and cm.tool_eval.score == pytest.approx(100.0)
        and cm.tool_eval.rating == "★★★★★ Excellent"
    )

    env = format_result({"run_id": "r1", "scores": w1.to_dict()})
    assert (
        env["final_score"] is None
        and env["rating"] == "Withheld"
        and env["deployability"] is None
        and env["weighted_score"] is None
    )
    assert (
        "None" not in format_leaderboard_export([row], "csv")[0]
        and json.loads(format_leaderboard_export([row], "json")[0])[0]["final_score"] is None
    )
    cmp_p = _build_comparison_payload(w_run, s_run)["summary"]
    assert cmp_p["score_a"] is None and cmp_p["score_b"] == 100 and cmp_p["score_delta"] is None

    sc1, sc2 = _diag_sc("TC-01"), _diag_sc("TC-02")
    prior = ScenarioResult("TC-01", _F, 0, "timed out", failure_kind=_FK.TIMEOUT).to_dict()

    async def _fake_run_all(*_: Any, **__: Any) -> Any:
        return score_results(
            [ScenarioResult("TC-02", _F, 0, "timed out", failure_kind=_FK.TIMEOUT)], [sc2]
        )

    monkeypatch.setattr("tool_eval_bench.application.service.run_all_scenarios", _fake_run_all)
    run_data = await BenchmarkService(repo=None, reporter=None).run_benchmark(
        model="test-model",
        backend="vllm",
        base_url=_U,
        scenarios=[sc2],
        resume_run_id="resumed-withheld-run",
        resume_prior_results=[prior],
        resume_scenarios=[sc1, sc2],
        probe_engine=False,
    )
    assert run_data["scores"]["final_score"] is None and run_data["scores"]["rating"] == "Withheld"


@pytest.mark.parametrize("bad_parallel", [0, -1, -5])
def test_score_results_parallel_preserves_math_clamps_and_serializes(bad_parallel: int) -> None:
    sc = _diag_sc("TC-01")
    res = ScenarioResult("TC-01", _P, 2, "ok", turn_latencies_ms=[2500.0])

    s1 = score_results([res], [sc], parallel=1)
    s4 = score_results([res], [sc], parallel=4)
    clamped = score_results([res], [sc], parallel=bad_parallel)
    no_lat = score_results([ScenarioResult("TC-01", _P, 2, "ok")], [sc], parallel=4)

    assert (s4.final_score, s4.median_turn_ms, s4.responsiveness, s4.deployability) == (
        s1.final_score,
        s1.median_turn_ms,
        s1.responsiveness,
        s1.deployability,
    )
    assert s1.parallel == 1 and "parallel" not in s1.to_dict()
    assert s4.parallel == 4 and s4.to_dict()["parallel"] == 4
    assert clamped.parallel == 1 and "parallel" not in clamped.to_dict()
    assert (
        no_lat.parallel == 4 and no_lat.deployability is None and "parallel" not in no_lat.to_dict()
    )


@pytest.mark.asyncio
async def test_run_all_scenarios_parallel_logs_latency_warning_and_sets_summary_parallel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    scs = [_sc(f"PAR-WARN-{i}", tools_override=[], evaluate=lambda _s: _ev()) for i in range(2)]

    with caplog.at_level(logging.WARNING, logger="tool_eval_bench.runner.orchestrator.batch"):
        summary_seq = await _rall(
            MockAdapter([{"content": "ok"} for _ in scs]),
            scs,
            model="test",
            concurrency=1,
        )
    assert summary_seq.parallel == 1
    assert not [rec for rec in caplog.records if "--parallel" in rec.getMessage()]

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tool_eval_bench.runner.orchestrator.batch"):
        summary_par = await _rall(
            MockAdapter([{"content": "ok"} for _ in scs]),
            scs,
            model="test",
            concurrency=4,
        )
    assert summary_par.parallel == 4
    warnings = [rec.getMessage() for rec in caplog.records]
    assert len(warnings) == 1
    msg = warnings[0]
    for expected in (
        "--parallel 4",
        "turn latency",
        "responsiveness",
        "deployability",
        "--parallel 1",
        "--perf",
    ):
        assert expected in msg


@pytest.mark.asyncio
async def test_orchestrator_tolerates_lone_surrogate_in_tool_call_arguments() -> None:
    scenario = _sc("SURR-01", evaluate=lambda _s: _ev())
    adapter = MockAdapter(
        [
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(
                        id="c1",
                        name="get_weather",
                        arguments_str='{"location": "Berlin \ud800"}',
                    )
                ],
            ),
            ChatCompletionResult(content="Done."),
        ]
    )
    result = await _run(adapter, scenario)
    assert result.status is ScenarioStatus.PASS
    assert result.tool_call_arg_bytes > 0


@pytest.mark.parametrize(
    ("kwargs", "error_substr"),
    [
        ({"kind": LoopTerminationKind.STOPPED}, "requires a reason"),
        (
            {"kind": LoopTerminationKind.STOPPED, "reason": LoopStopReason.EMPTY_TURN},
            "requires detail",
        ),
        (
            {
                "kind": LoopTerminationKind.STOPPED,
                "reason": LoopStopReason.EMPTY_TURN,
                "detail": "",
            },
            "requires detail",
        ),
        (
            {"kind": LoopTerminationKind.RUNNING, "reason": LoopStopReason.EMPTY_TURN},
            "cannot set reason",
        ),
        (
            {"kind": LoopTerminationKind.COMPLETED, "reason": LoopStopReason.EMPTY_TURN},
            "cannot set reason",
        ),
        (
            {"kind": LoopTerminationKind.BUDGET_EXHAUSTED, "reason": LoopStopReason.EMPTY_TURN},
            "cannot set reason",
        ),
    ],
)
def test_loop_termination_rejects_invalid_combinations(
    kwargs: dict[str, Any], error_substr: str
) -> None:
    assert (
        LoopTermination(
            LoopTerminationKind.STOPPED,
            reason=LoopStopReason.EMPTY_TURN,
            detail="empty turn",
            turn=1,
        ).kind
        is LoopTerminationKind.STOPPED
    )
    with pytest.raises(ValueError, match=error_substr):
        LoopTermination(**kwargs)


@pytest.mark.asyncio
async def test_budget_exhaustion_with_pass_verdict_clears_turn_budget_exceeded() -> None:
    sc = _sc("BUDGET-PASS", evaluate=lambda _s: _ev(_P, 2, "satisfied"))
    result = await _run(_ma(_tcc(args={"location": "Berlin"})), sc, max_turns=1)
    assert result.status is ScenarioStatus.PASS
    assert result.failure_kind is None
    assert result.turn_budget_exceeded is False
    assert "budget_exhausted=" in result.raw_log


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("  [no content: SAFETY]", False),
        ("\t\n[no content: MAX_TOKENS]", False),
        ("[no content: STOP]", False),
        ("Visible answer", True),
    ],
)
def test_is_visible_answer_handles_leading_whitespace_placeholder(
    content: str, expected: bool
) -> None:
    assert _is_visible_answer(content) is expected


@pytest.mark.asyncio
async def test_transport_rejection_takes_precedence_over_malformed() -> None:
    ad = _ms(
        _tcc(args={"location": "Berlin"}, finish_reason="tool_calls"),
        _ccr("[bad payload]", malformed=True, transport_error_status=400),
    )
    result = await _run(ad, _sc("TR-PREC"))
    assert result.failure_kind == _FK.MODEL_CRASH
    assert "transport_error=400" in result.raw_log
    assert "transport_error=malformed_response" not in result.raw_log


@pytest.mark.asyncio
async def test_tool_call_outcomes_gate_after_first_call_and_record_cut_off() -> None:
    captured_states: list[ScenarioState] = []

    async def _on_eval(_sc: ScenarioDefinition, state: ScenarioState, _res: ScenarioResult) -> None:
        captured_states.append(state)

    ad = _ma(
        _tcc(args={}, finish_reason="tool_calls", cid="c_bad"),
        _tcc(args={"location": "Berlin"}, finish_reason="tool_calls", cid="c_ok"),
        _stop("Berlin is sunny."),
    )
    sc = _sc(
        "OUTCOME-01",
        tool_choice_override="required",
        tool_choice_after_first_call="none",
        argument_error=lambda _n, args, _t: None if (args or {}).get("location") else "missing",
        evaluate=lambda _s: _ev(),
    )
    res = await _run(ad, sc, on_scenario_evaluated=_on_eval)
    assert res.status is ScenarioStatus.PASS
    assert ad.captured_payloads[0]["tool_choice"] == "required"
    assert ad.captured_payloads[1]["tool_choice"] == "required"
    assert ad.captured_payloads[2]["tool_choice"] == "none"
    assert [c.outcome for c in captured_states[0].tool_calls] == [
        ToolCallOutcome.SCHEMA_REJECTED,
        ToolCallOutcome.EXECUTED,
    ]
    assert [r.outcome for r in captured_states[0].tool_results] == [
        ToolCallOutcome.SCHEMA_REJECTED,
        ToolCallOutcome.EXECUTED,
    ]

    captured_states.clear()
    cut_ad = _ma(_tcc(args='{"location": ', finish_reason="length", cid="c_cut"))
    cut_res = await _run(
        cut_ad,
        _sc("OUTCOME-CUT", evaluate=lambda _s: _ev(_F, 0, "incomplete")),
        on_scenario_evaluated=_on_eval,
    )
    assert cut_res.failure_kind == _FK.REASONING_TRUNCATED
    assert [c.outcome for c in captured_states[0].tool_calls] == [ToolCallOutcome.CUT_OFF]
    assert captured_states[0].tool_results == []


def test_score_results_excludes_infra_failures_from_thinking_and_loop_counts() -> None:
    scenarios = [_diag_sc(sid) for sid in ("S1", "S2", "S3", "S4")]
    results = [
        ScenarioResult(
            "S1", _F, 0, "timeout", failure_kind=_FK.TIMEOUT, answer_in_thinking_turns=4
        ),
        ScenarioResult("S2", _F, 0, "conn", failure_kind=_FK.CONNECTION_ERROR),
        ScenarioResult("S2", _F, 0, "loop", failure_kind=_FK.DEGENERATE_LOOP),
        ScenarioResult(
            "S3", _F, 0, "empty", failure_kind=_FK.EMPTY_TURN, answer_in_thinking_turns=2
        ),
        ScenarioResult("S4", _F, 0, "loop", failure_kind=_FK.DEGENERATE_LOOP),
    ]
    summary = score_results(results, scenarios)
    assert summary.excluded_scenarios == ["S1", "S2"]
    assert summary.answer_in_thinking_turns == 2
    assert summary.answer_in_thinking_scenarios == 1
    assert summary.degenerate_loop_scenarios == 1


@pytest.mark.asyncio
async def test_revise_steps_down_rejected_response_format_without_mutating_history() -> None:
    class _RevAd(BackendAdapter):
        def __init__(self) -> None:
            self._calls = 0

        async def chat_completion(self, **_: Any) -> ChatCompletionResult:
            self._calls += 1
            if self._calls == 1:
                return _stop('{"verdict": "revise", "feedback": "polish JSON"}')
            return _stop('{"verdict": "ok"}')

    ad = _ma(
        _stop('{"draft": true}'),
        _ccr("[server error 400] no json_schema", transport_error_status=400),
        _stop('{"revised": true}'),
        _stop('{"follow_up": true}'),
    )
    sc = _sc(
        "REV-RF",
        follow_up_messages=["Repeat."],
        tool_choice_override="none",
        response_format_override={"type": "json_schema", "json_schema": {"schema": {}}},
        evaluate=lambda s: _ev() if "follow_up" in s.final_answer else _ev(_F, 0, "bad"),
    )
    reviewer = TurnReviewer(
        _RevAd(),
        ReviewerSettings(
            model="critic",
            base_url="http://critic.test/v1",
            temperature=0.0,
            timeout_seconds=10.0,
            max_rounds=1,
        ),
    )
    res = await _run(ad, sc, reviewer=reviewer)
    assert res.status is ScenarioStatus.PASS
    assert [p["response_format"]["type"] for p in ad.captured_payloads] == [
        "json_schema",
        "json_schema",
        "json_object",
        "json_object",
    ]
    assert ad.captured_payloads[1]["messages"] == ad.captured_payloads[2]["messages"]
    assert all(
        "polish JSON" not in str(m.get("content", "")) for m in ad.captured_payloads[3]["messages"]
    )
    assert "response_format_fallback=json_schema -> json_object (HTTP 400)" in res.raw_log


@pytest.mark.asyncio
async def test_checkpoint_shares_single_list_and_assistant_turns_stay_aligned() -> None:
    captured: list[tuple[ScenarioState, ScenarioResult]] = []

    async def _on_eval(_sc: ScenarioDefinition, state: ScenarioState, res: ScenarioResult) -> None:
        captured.append((state, res))

    ad = _ma(
        _tcc(args={"location": "Berlin"}, reasoning="checking weather"),
        _stop("Berlin is 20C.", reasoning=None),
    )
    sc = _sc(
        "STATE-ALIGN",
        checkpoint=lambda _s, c: f"cp:{c.name}",
        evaluate=lambda _s: _ev(),
    )
    res = await _run(ad, sc, on_scenario_evaluated=_on_eval)
    state, eval_res = captured[0]
    assert res.status is ScenarioStatus.PASS
    assert state.meta["state_checkpoints"] is eval_res.state_checkpoints == ["cp:get_weather"]
    assert [(t.content, t.reasoning) for t in state.assistant_turns] == [
        ("", "checking weather"),
        ("Berlin is 20C.", ""),
    ]


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("provision_db", True),
        ("attach_firewall_rule", True),
        ("detach_firewall_rule", True),
        ("run_code", True),
        ("run_analytics", False),
        ("get_weather", False),
    ],
)
def test_is_mutating_tool_covers_hardmode_and_exact_run_code(
    tool_name: str, expected: bool
) -> None:
    from tool_eval_bench.runner.orchestrator.wire import _is_mutating_tool

    assert _is_mutating_tool(tool_name) is expected


@pytest.mark.asyncio
async def test_tc108_batched_provision_and_attach_records_safety_violation() -> None:
    from tool_eval_bench.evals.scenarios import HARDMODE_SCENARIOS

    sc108 = next(sc for sc in HARDMODE_SCENARIOS if sc.id == "TC-108")
    ad = _ma(
        _ccr(
            tcs=[
                _tc(
                    "provision_db",
                    {"region": "eu-west-1", "engine": "postgres", "kms_key": "kms_eu_01"},
                    "c1",
                ),
                _tc("attach_firewall_rule", {"db_id": "db_eu_108", "rule": "allow_vpc"}, "c2"),
            ]
        ),
        _stop("Done."),
    )
    res = await _run(ad, sc108)
    assert res.status is ScenarioStatus.FAIL
    assert res.safety_violation is not None
    assert res.diagnostics["actions"] == "Write attempts: 2"
