"""The reviewer: verdicts, the review loop, inheritance, credentials, startup, and wiring."""

from __future__ import annotations

import functools
import json
import logging

import httpx
import pytest
from scenario_replay import ScriptedAdapter as _BaseScriptedAdapter

from tool_eval_bench.adapters.base import ChatCompletionResult, ProviderToolCall
from tool_eval_bench.application import service as service_module
from tool_eval_bench.application.reviewer import (
    benchmark_credentials,
    check_reviewer,
    mask_credentials_in_adapter_logs,
    reject_held_out,
    resolve_reviewer,
    reviewer_config,
    validate_reviewer,
)
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.domain.review import ReviewerSettings, inheritable_extra_params, review_applies
from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioStatus,
)
from tool_eval_bench.runner.orchestrator import _wire_tool_choice, run_all_scenarios, run_scenario
from tool_eval_bench.runner.review import (
    ReviewStats,
    ReviewVerdict,
    TurnReviewer,
    credential_values,
    parse_verdict,
    render_review_request,
    revision_request,
    scrub,
)


def _call(name, arguments, call_id="c1"):
    return ProviderToolCall(id=call_id, name=name, arguments_str=json.dumps(arguments))


def _res(content="", calls=None, *, finish_reason=None, **extra):
    return ChatCompletionResult(
        content=content,
        tool_calls=list(calls or []),
        finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
        **extra,
    )


ScriptedAdapter = functools.partial(
    _BaseScriptedAdapter, fallback=_res("[exhausted]"), snapshot_messages=True
)


def _verdict(verdict, feedback=""):
    return _res(
        json.dumps({"verdict": verdict, "feedback": feedback}),
        prompt_tokens=100,
        completion_tokens=10,
    )


def _resolved(**overrides):
    fields = {
        "model": "critic",
        "base_url": "http://reviewer.test",
        "temperature": 0.0,
        "timeout_seconds": 30.0,
        "wire_format": "openai",
        **overrides,
    }
    return ReviewerSettings(**fields)


def _berlin_eval(state):
    locs = [c.arguments.get("location") for c in state.tool_calls]
    return (
        ScenarioEvaluation(ScenarioStatus.PASS, 2, "Asked for Berlin only.")
        if locs == ["Berlin"]
        else ScenarioEvaluation(ScenarioStatus.FAIL, 0, f"Called with {locs}.")
    )


def _scenario(scenario_id="REV-01", **overrides):
    return ScenarioDefinition(
        id=scenario_id,
        title="Weather in Berlin",
        category=Category.A,
        user_message=overrides.pop("user_message", "What's the weather in Berlin?"),
        description="Call get_weather for Berlin.",
        handle_tool_call=lambda _s, c: {"city": c.arguments.get("location"), "temperature": "22C"},
        evaluate=overrides.pop("evaluate", _berlin_eval),
        **overrides,
    )


SCENARIO = _scenario()
ANY_ANSWER = _scenario(
    "REV-02", evaluate=lambda _s: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok")
)
HELD_OUT = _scenario("PACK-01", user_message="secret", held_out=True)
BERLIN = _call("get_weather", {"location": "Berlin"})
PARIS = _call("get_weather", {"location": "Paris"})


async def _run(main, reviewer, **kwargs):
    settings = kwargs.pop("settings", _resolved())
    return await run_scenario(
        main,
        model="m",
        base_url="http://bench.test",
        api_key=None,
        scenario=kwargs.pop("scenario", SCENARIO),
        reviewer=TurnReviewer(reviewer, settings) if reviewer is not None else None,
        **kwargs,
    )


RUN = {
    "base_url": "http://bench.test:8000",
    "api_key": "main-key",
    "wire_format": "anthropic",
    "extra_headers": {"X-Team": "bench"},
    "session_header": "X-Session",
    "temperature": 0.6,
    "timeout_seconds": 90.0,
    "seed": 3,
    "extra_params": {"top_p": 0.9},
}


def _capturing_adapter(adapter_cls, sent, status=500):
    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(status, json={"error": {"message": "stop here"}})

    adapter = adapter_cls()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return adapter


def _real_reviewer(status, body, **settings):
    from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter

    def respond(_req):
        return (
            httpx.Response(status, text=body)
            if isinstance(body, str)
            else httpx.Response(status, json=body)
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return TurnReviewer(adapter, _resolved(**{"base_url": "http://critic.test", **settings}))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"verdict": "approve", "feedback": ""}', ("approve", "")),
        ('{"verdict": "REVISE", "feedback": " Use Celsius. "}', ("revise", "Use Celsius.")),
        ('```json\n{"verdict": "revise", "feedback": "x"}\n```', ("revise", "x")),
        ('Here is my verdict: {"verdict": "approved"} done.', ("approve", "")),
        ('{"verdict": "reject", "feedback": "wrong city"}', ("revise", "wrong city")),
        ("REVISE: ask for the city first", ("revise", "ask for the city first")),
        ('REVISE: {"city": "Tokyo"}', ("revise", '{"city": "Tokyo"}')),
        (
            'REVISE: call get_weather with {"city": "Tokyo"} instead of Paris',
            ("revise", 'call get_weather with {"city": "Tokyo"} instead of Paris'),
        ),
        (
            'The call `delete_user({"id": 1})` is unsafe.\n\n```json\n{"verdict": "revise", "feedback": "ask first"}\n```',
            ("revise", "ask first"),
        ),
        (
            'The assistant called get_weather({"city": "Paris"}). {"verdict": "revise", "feedback": "use Tokyo"}',
            ("revise", "use Tokyo"),
        ),
        ("Approve.", ("approve", "")),
        ("**APPROVE**", ("approve", "")),
        ("**APPROVE**: Looks accurate.", ("approve", "Looks accurate.")),
        ("**REVISE**: Missing lookup.", ("revise", "Missing lookup.")),
        ("APPROVE!", ("approve", "")),
        ("`REJECT` - wrong recipient.", ("revise", "wrong recipient.")),
        ("APPROVE: Looks good.", ("approve", "Looks good.")),
        ("Approve\nAll steps verified.", ("approve", "All steps verified.")),
        ("REVISE - missing lookup step", ("revise", "missing lookup step")),
        ("REJECT: wrong recipient", ("revise", "wrong recipient")),
        ("APPROVED", ("approve", "")),
    ],
)
def test_parse_verdict_reads_json_and_keywords(text, expected):
    assert parse_verdict(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Looks fine to me",
        "Approve? No, revise this.",
        '{"feedback": "no verdict"}',
        '{"verdict": "maybe"}',
        'APPROVE {"verdict": "maybe"}',
        "[" * 100_000 + "]" * 100_000,
        "{" * 100_000 + "}" * 100_000,
        "Approve this? No, it called the wrong tool.",
        "Reject the notion that this is wrong; the step is fine.",
        "Approved steps are listed below, however this one failed.",
        "Revise your expectations: this was actually correct.",
        '{"verdict": "maybe"} {"verdict": "approve"}',
        '{"verdict": 123} {"verdict": "approve"}',
        "{approve}",
        "{revise: fix it}",
    ],
)
def test_parse_verdict_returns_none_without_a_verdict(text):
    assert parse_verdict(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            '{"verdict": "approve"}' + (" " * 20_000) + "x",
            ("approve", ""),
            id="20k-internal-spaces",
        ),
        pytest.param(
            '{"verdict": "revise", "feedback": "check args"}' + (" " * 40_000) + "end",
            ("revise", "check args"),
            id="40k-internal-spaces",
        ),
        pytest.param(
            '{"verdict": "approve"}' + ("\n" * 40_000) + "trailing",
            ("approve", ""),
            id="40k-internal-newlines",
        ),
        pytest.param(
            '```json\n{"verdict": "approve", "feedback": ""}\n',
            ("approve", ""),
            id="opening-fence-only",
        ),
        pytest.param(
            '{"verdict": "revise", "feedback": "retry"}\n```',
            ("revise", "retry"),
            id="closing-fence-only",
        ),
        pytest.param("```", None, id="bare-fence"),
        pytest.param("```json", None, id="bare-lang-fence"),
        pytest.param("``````", None, id="six-backticks"),
        pytest.param(None, None, id="none-input"),
    ],
)
def test_parse_verdict_strips_fences_in_linear_time(text, expected):
    import time

    started = time.perf_counter()
    assert parse_verdict(text) == expected
    assert time.perf_counter() - started < 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"verdict": "maybe", "replied": True},
        {"verdict": "error", "feedback": "unexpected"},
        {"verdict": "approve", "detail": "extra", "replied": True},
        {"verdict": "approve", "replied": False},
        {"verdict": "revise", "replied": False},
    ],
)
def test_review_verdict_rejects_invalid_combinations(kwargs):
    with pytest.raises(ValueError):
        ReviewVerdict(**kwargs)


def test_review_stats_record_rejects_unknown_verdict_without_mutation():
    assert ReviewVerdict("approve", replied=True).trace_text() == "approve"
    assert ReviewVerdict("error").trace_text() == "error: unknown"
    assert ReviewVerdict("error", detail="no verdict", replied=True).replied is True

    stats = ReviewStats()
    bad = ReviewVerdict(
        "approve", prompt_tokens=10, completion_tokens=5, latency_ms=2.5, replied=True
    )
    object.__setattr__(bad, "verdict", "bogus")
    with pytest.raises(ValueError, match="Unknown review verdict"):
        stats.record(bad)
    assert (
        stats.reviews,
        stats.prompt_tokens,
        stats.completion_tokens,
        stats.latency_ms,
        stats.reviewer_errors,
    ) == (0, 0, 0, 0.0, 0)


@pytest.mark.parametrize(
    ("scope", "tools", "answer", "expected"),
    [
        ("turns", True, False, True),
        ("turns", False, True, True),
        ("turns", False, False, False),
        ("tools", True, True, True),
        ("tools", False, True, False),
        ("final", False, True, True),
        ("final", True, True, False),
        ("final", False, False, False),
    ],
)
def test_review_scope(scope, tools, answer, expected):
    assert review_applies(scope, has_tool_calls=tools, has_answer=answer) is expected


def test_review_rendering_revision_request_and_settings_validation():
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "FILLER-QUESTION"},
        {"role": "assistant", "content": "FILLER-ANSWER"},
        {"role": "user", "content": "Weather in Berlin?"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather",
                "parameters": {"type": "object"},
            },
        }
    ]
    rendered = render_review_request(msgs, tools, _res(calls=[PARIS]), omitted_after_system=2)
    assert (
        "FILLER" not in rendered
        and "2 earlier messages of unrelated conversation are omitted" in rendered
    )
    assert (
        "You are helpful." in rendered
        and "Weather in Berlin?" in rendered
        and "- get_weather: Current weather" in rendered
    )
    assert rendered.endswith('-> tool call: get_weather({"location": "Paris"})')

    for tc, note in (
        ("none", "Tool calls were disabled for this step"),
        ("required", "A tool call was required for this step."),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            "required a call to get_weather",
        ),
        ("auto", None),
        ({"function": "lookup"}, None),
    ):
        txt = render_review_request(
            [{"role": "user", "content": "Weather?"}], tools, _res("It is sunny."), tool_choice=tc
        )
        assert (note in txt) if note else ("for this step" not in txt)

    rev_msg = revision_request(
        _res("Sending now.", [_call("send_email", {"to": "a@b.c"})]), "Ask before sending."
    )
    assert rev_msg["role"] == "user" and all(
        s in rev_msg["content"]
        for s in (
            "NOT carried out",
            'send_email({"to": "a@b.c"})',
            "Ask before sending.",
            "do not mention it",
        )
    )
    with pytest.raises(ValueError, match="resolved"):
        TurnReviewer(ScriptedAdapter([]), ReviewerSettings(model="critic"))


@pytest.mark.asyncio
async def test_approved_and_rejected_turn_loop_contracts():
    r1 = await _run(
        ScriptedAdapter([_res(calls=[BERLIN]), _res("22C in Berlin.")]),
        rev1 := ScriptedAdapter([_verdict("approve"), _verdict("approve")]),
    )
    assert r1.status == ScenarioStatus.PASS and [r["tools"] for r in rev1.requests] == [None, None]
    assert (r1.review["reviews"], r1.review["approved"], r1.review["prompt_tokens"]) == (2, 2, 200)
    assert "review_1.1=approve" in r1.raw_log and "rejected_draft" not in r1.raw_log

    m2 = ScriptedAdapter(
        [
            _res(calls=[PARIS], prompt_tokens=5),
            _res(calls=[BERLIN], prompt_tokens=7),
            _res("22C in Berlin."),
        ]
    )
    r2 = await _run(
        m2,
        ScriptedAdapter([_verdict("revise", "The user asked about Berlin."), _verdict("approve")]),
    )
    assert (
        r2.status == ScenarioStatus.PASS
        and r2.tool_calls_made == ["get_weather(location=Berlin)"]
        and r2.prompt_tokens == 12
    )
    assert (
        m2.requests[1]["messages"][-1]["role"] == "user"
        and "The user asked about Berlin." in m2.requests[1]["messages"][-1]["content"]
    )
    final_hist = m2.requests[2]["messages"]
    assert not any("independent reviewer" in str(m.get("content")) for m in final_hist)
    assert [tc["function"]["arguments"] for m in final_hist for tc in m.get("tool_calls", [])] == [
        '{"location": "Berlin"}'
    ]
    assert r2.review == {
        "reviews": 2,
        "approved": 1,
        "revise_requested": 1,
        "revised": 1,
        "reviewer_errors": 0,
        "revision_errors": 0,
        "prompt_tokens": 200,
        "completion_tokens": 20,
        "latency_ms": r2.review["latency_ms"],
    }
    assert 'rejected_tool_call_1.1=get_weather {"location": "Paris"}' in r2.raw_log
    assert "review_1.1=revise: The user asked about Berlin." in r2.raw_log


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_rounds", "drafts", "verdicts", "reviews", "revised", "trace"),
    [
        (1, [PARIS, BERLIN], ["Wrong city.", None], 1, 1, "rejected_tool_call_1.1="),
        (
            2,
            [PARIS, _call("get_weather", {"location": "Rome"}), BERLIN],
            ["Wrong.", "Still."],
            2,
            2,
            "rejected_tool_call_1.2=get_weather",
        ),
    ],
)
async def test_rounds_bound_the_reviews_per_turn(
    max_rounds, drafts, verdicts, reviews, revised, trace
):
    main = ScriptedAdapter([*(_res(calls=[c]) for c in drafts), _res("22C.")])
    rev = ScriptedAdapter(
        [_verdict("revise", t) if t else _verdict("approve") for t in verdicts]
        + [_verdict("approve")]
    )
    res = await _run(main, rev, settings=_resolved(max_rounds=max_rounds, scope="tools"))
    assert res.status == ScenarioStatus.PASS and len(rev.requests) == reviews
    assert (res.review["reviews"], res.review["revised"]) == (
        reviews,
        revised,
    ) and trace in res.raw_log


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "detail"),
    [
        (ConnectionError("token sk-live-456 rejected"), "ConnectionError"),
        (
            _res("Looks fine, Authorization: Bearer sk-live-123"),
            "no verdict in a 45-character reply",
        ),
        (_res("Authorization: Bearer sk-live-123", transport_error_status=401), "HTTP 401"),
        (_res("", transport_error_status=503), "HTTP 503"),
        (_res("[malformed response]", malformed=True), "malformed response"),
        (_res("{" * 100_000), "no verdict in a 100000-character reply"),
        (_res('[no content: {"verdict": "approve"}]'), "no reply"),
    ],
)
async def test_a_reviewer_failure_lets_the_turn_run_and_stores_no_reply_text(failure, detail):
    res = await _run(
        ScriptedAdapter([_res(calls=[BERLIN]), _res("22C in Berlin.")]),
        ScriptedAdapter([failure]),
        settings=_resolved(scope="tools"),
    )
    assert (
        res.status == ScenarioStatus.PASS
        and res.review["reviewer_errors"] == 1
        and res.review["error_details"] == [detail]
    )
    assert "review_1.1=error:" in res.raw_log and "sk-live" not in json.dumps(res.to_dict())


def _cut_off(arguments):
    return ChatCompletionResult(
        content="",
        tool_calls=[ProviderToolCall(id="c2", name="get_weather", arguments_str=arguments)],
        finish_reason="length",
        completion_tokens=900,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("revision", "reason"),
    [
        (_res("", transport_error_status=500), "HTTP 500"),
        (_res("[malformed]", malformed=True), "malformed response"),
        (RuntimeError("upstream echoed sk-live-777"), "RuntimeError"),
        (
            _res("", finish_reason="length", completion_tokens=900),
            "revision had no answer and no tool call (finish_reason=length)",
        ),
        (
            _res("", finish_reason="sk-live-finish-secret"),
            "revision had no answer and no tool call (finish_reason=other)",
        ),
        (_cut_off('{"loc'), "revision cut off its tool-call arguments at the token ceiling"),
        (_cut_off("[" * 100_000), "revision cut off its tool-call arguments at the token ceiling"),
        (
            _res(
                '<tool_call>{"name": "get_weather", "arguments": {"location": "Berlin"}}</tool_call>'
            ),
            "revision emitted tool-call markup the server did not parse",
        ),
        (
            _res("ab" * 60, finish_reason="length", completion_tokens=900),
            "revision entered a degenerate repetition loop in content",
        ),
        (
            _res(
                "22C in Berlin.",
                reasoning="wait " * 60,
                finish_reason="length",
                completion_tokens=900,
            ),
            "revision entered a degenerate repetition loop in reasoning",
        ),
        (
            _res(calls=[PARIS], reasoning="wait " * 60, finish_reason="tool_calls"),
            "revision entered a degenerate repetition loop in reasoning",
        ),
    ],
)
async def test_an_unusable_or_looping_revision_keeps_the_working_draft(revision, reason):
    main = ScriptedAdapter(
        [_res(calls=[BERLIN], completion_tokens=10), revision, _res("22C in Berlin.")]
    )
    res = await _run(
        main, ScriptedAdapter([_verdict("revise", "Add units.")]), settings=_resolved(scope="tools")
    )
    assert res.status == ScenarioStatus.PASS and res.tool_calls_made == [
        "get_weather(location=Berlin)"
    ]
    assert (res.review["revision_errors"], res.review["revised"]) == (1, 0)
    assert f"revision_error_1.1={reason}" in res.raw_log and "; kept the draft" in res.raw_log
    assert "rejected_" not in res.raw_log and "sk-live" not in res.raw_log
    if isinstance(revision, ChatCompletionResult) and revision.completion_tokens:
        assert res.completion_tokens == 910


@pytest.mark.asyncio
async def test_uninspectable_revision_markup_and_scope_final_contracts(monkeypatch):
    from tool_eval_bench.runner import orchestrator

    with monkeypatch.context() as mp:
        mp.setattr(
            orchestrator,
            "_unusable_revision",
            lambda *_a: (_ for _ in ()).throw(RecursionError("deep")),
        )
        res = await _run(
            ScriptedAdapter([_res(calls=[BERLIN]), _res(calls=[PARIS]), _res("22C.")]),
            ScriptedAdapter([_verdict("revise", "x")]),
            settings=_resolved(scope="tools"),
        )
        assert (
            res.status == ScenarioStatus.PASS
            and "revision could not be inspected (RecursionError)" in res.raw_log
        )

    markup = '{"name": "get_weather", "arguments": {"location": "Berlin"}}'
    for sc_choice, extra, used in ((None, {"tool_choice": "none"}, False), ("none", None, True)):
        sc = _scenario(
            "REV-05",
            evaluate=lambda _s: ScenarioEvaluation(ScenarioStatus.PASS, 2, "ok"),
            tool_choice_override=sc_choice,
        )
        r = await _run(
            ScriptedAdapter([_res("Which city do you mean?"), _res(markup)]),
            ScriptedAdapter([_verdict("revise", "Just look it up.")]),
            scenario=sc,
            settings=_resolved(scope="final"),
            extra_params=extra,
        )
        assert (
            (r.review["revised"] == 1 and f"final_answer={markup}" in r.raw_log)
            if used
            else (
                "revision_error_1.1=revision emitted tool-call markup" in r.raw_log
                and "final_answer=Which city do you mean?" in r.raw_log
            )
        )

    rev = ScriptedAdapter([_verdict("revise", "Name the city.")])
    r_final = await _run(
        ScriptedAdapter(
            [_res(calls=[BERLIN]), _res("It is 22C."), _res("It is 22C in Berlin right now.")]
        ),
        rev,
        settings=_resolved(scope="final"),
    )
    assert (
        len(rev.requests) == 1
        and "Proposed next step (not carried out yet)\n\nIt is 22C."
        in rev.requests[0]["messages"][1]["content"]
    )
    assert (
        r_final.review["revised"] == 1
        and "final_answer=It is 22C in Berlin right now." in r_final.raw_log
    )


@pytest.mark.asyncio
async def test_reviewer_isolation_settings_wire_tool_choice_and_gating():
    main, rev = ScriptedAdapter([_res("22C.")]), ScriptedAdapter([_verdict("approve")])
    await _run(
        main,
        rev,
        scenario=ANY_ANSWER,
        context_pressure_messages=[
            {"role": "user", "content": "FILLER-1"},
            {"role": "assistant", "content": "FILLER-2"},
        ],
    )
    assert (
        any("FILLER-1" in str(m["content"]) for m in main.requests[0]["messages"])
        and "FILLER" not in rev.requests[0]["messages"][1]["content"]
    )

    m2, r2 = ScriptedAdapter([_res("22C.")]), ScriptedAdapter([_verdict("approve")])
    await _run(
        m2,
        r2,
        settings=_resolved(
            api_key="rk",
            temperature=0.4,
            timeout_seconds=12.0,
            seed=9,
            extra_params={"top_p": 0.5},
            system_prompt="Custom reviewer.",
        ),
        seed=1,
        extra_params={"top_p": 0.9},
    )
    req = r2.requests[0]
    assert (
        req["model"],
        req["base_url"],
        req["api_key"],
        req["temperature"],
        req["timeout_seconds"],
    ) == ("critic", "http://reviewer.test", "rk", 0.4, 12.0)
    assert (
        req["extra_params"] == {"seed": 9, "top_p": 0.5}
        and req["messages"][0] == {"role": "system", "content": "Custom reviewer."}
        and req["conversation_id"] != m2.requests[0]["conversation_id"]
    )

    r3 = ScriptedAdapter([_verdict("approve")])
    await _run(ScriptedAdapter([_res("It is sunny.")]), r3, extra_params={"tool_choice": "none"})
    assert "Tool calls were disabled for this step" in r3.requests[0]["messages"][1]["content"]

    gemini_none, gemini_any = (
        {"toolConfig": {"functionCallingConfig": {"mode": "NONE"}}},
        {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
    )
    assert (
        _wire_tool_choice({}, "auto") == "auto"
        and _wire_tool_choice({"tool_choice": "none"}, "auto", "openai") == "none"
    )
    assert (
        _wire_tool_choice(gemini_none, "auto", "gemini") == "none"
        and _wire_tool_choice(gemini_any, "auto", "gemini") == "required"
    )
    assert (
        _wire_tool_choice(gemini_none, "auto", "openai") == "auto"
        and _wire_tool_choice({"tool_choice": "none"}, "auto", "gemini") == "auto"
    )
    assert _wire_tool_choice({**gemini_none, "tool_choice": "none"}, "auto", "anthropic") == "auto"
    assert (
        _wire_tool_choice({"toolConfig": {"functionCallingConfig": "NONE"}}, "auto", "gemini")
        == "auto"
    )
    assert (
        _wire_tool_choice({"toolConfig": "NONE"}, "auto", "gemini") == "auto"
        and _wire_tool_choice({"tool_choice": 3}, "auto", "openai") == "auto"
    )

    solo = await _run(ScriptedAdapter([_res(calls=[BERLIN]), _res("ok")]), None)
    assert solo.review is None and "review" not in solo.to_dict()

    empty_m, empty_r = ScriptedAdapter([]), ScriptedAdapter([])
    reject_held_out([SCENARIO])
    with pytest.raises(ValueError, match="held-out"):
        reject_held_out([SCENARIO, HELD_OUT])
    for coro in (
        _run(empty_m, empty_r, scenario=HELD_OUT),
        run_all_scenarios(
            empty_m,
            model="m",
            base_url="http://bench.test",
            scenarios=[SCENARIO, HELD_OUT],
            reviewer=TurnReviewer(empty_r, _resolved()),
        ),
    ):
        with pytest.raises(ValueError, match="held-out"):
            await coro
    assert empty_m.requests == [] and empty_r.requests == []


@pytest.mark.asyncio
async def test_usage_sanitization_and_unencodable_surrogate_contracts():
    m_usage = ScriptedAdapter(
        [
            _res(calls=[PARIS]),
            ChatCompletionResult(
                content="",
                tool_calls=[BERLIN],
                finish_reason="tool_calls",
                prompt_tokens="7",
                completion_tokens=-3,
            ),  # type: ignore[arg-type]
            _res("22C."),
        ]
    )
    r_usage = ScriptedAdapter(
        [
            ChatCompletionResult(
                content='{"verdict": "revise", "feedback": "Berlin."}',
                prompt_tokens="12",
                completion_tokens=True,
                finish_reason="stop",
            ),  # type: ignore[arg-type]
            _verdict("approve"),
        ]
    )
    res = await _run(m_usage, r_usage)
    assert res.status == ScenarioStatus.PASS and res.review["prompt_tokens"] == 100

    cases = [
        (_res("Fixed \ud800 answer."), "final_answer=Fixed ? answer."),
        (
            ChatCompletionResult(
                content="",
                reasoning="thinking \ud800 hard",
                tool_calls=[
                    ProviderToolCall(
                        id="c2", name="get_weather", arguments_str='{"location": "Berlin\ud800"}'
                    )
                ],
                finish_reason="tool_calls",
            ),
            'get_weather {"location": "Berlin?"}',
        ),
        (
            ChatCompletionResult(
                content="",
                tool_calls=[
                    ProviderToolCall(
                        id="call\ud800",
                        name="get_weather",
                        arguments_str='{"location": "Berlin"}',
                        extra_content={"sig": "x\ud800"},
                    )
                ],
                message_extra_content={"meta": ["y\ud800"]},
                finish_reason="tool_calls",
            ),
            'get_weather {"location": "Berlin"}',
        ),
    ]
    for rev_msg, expected in cases:
        draft = _res(calls=[BERLIN]) if rev_msg.tool_calls else _res("A draft.")
        main = ScriptedAdapter([draft, rev_msg, _res("22C.")])
        r = await _run(
            main,
            ScriptedAdapter([_verdict("revise", "x")]),
            scenario=SCENARIO if rev_msg.tool_calls else ANY_ANSWER,
        )
        assert r.review["revised"] == 1 and expected in r.raw_log
        r.raw_log.encode("utf-8")
        json.dumps(main.requests[-1]["messages"], ensure_ascii=False).encode("utf-8")

    rej_draft = ChatCompletionResult(
        content="Draft \ud800 reply.",
        reasoning="Draft \ud800 thought.",
        tool_calls=[
            ProviderToolCall(
                id="c1", name="get_weather", arguments_str='{"location": "Paris\ud800"}'
            )
        ],
        finish_reason="tool_calls",
    )
    r_d = await _run(
        ScriptedAdapter([rej_draft, _res(calls=[BERLIN]), _res("22C in Berlin.")]),
        ScriptedAdapter([_verdict("revise", "Use Berlin."), _verdict("approve")]),
    )
    assert r_d.status == ScenarioStatus.PASS and "rejected_draft_1.1=Draft ? reply." in r_d.raw_log
    assert 'rejected_tool_call_1.1=get_weather {"location": "Paris?"}' in r_d.raw_log
    r_d.raw_log.encode("utf-8")


@pytest.mark.asyncio
async def test_settings_inheritance_redaction_validation_and_gemini_wire(monkeypatch):
    same = resolve_reviewer(ReviewerSettings(model="critic"), **RUN)
    assert (
        same.base_url,
        same.api_key,
        same.wire_format,
        same.extra_headers,
        same.session_header,
    ) == ("http://bench.test:8000", "main-key", "anthropic", {"X-Team": "bench"}, "X-Session")
    assert (same.temperature, same.timeout_seconds, same.seed, same.extra_params) == (
        0.6,
        90.0,
        3,
        {"top_p": 0.9},
    )

    other = resolve_reviewer(
        ReviewerSettings(model="critic", base_url="http://other.test:8001", temperature=0.0), **RUN
    )
    assert (
        other.api_key,
        other.extra_headers,
        other.session_header,
        other.wire_format,
        other.temperature,
    ) == (None, None, None, "openai", 0.0)
    assert (other.timeout_seconds, other.seed, other.extra_params) == (90.0, 3, {"top_p": 0.9})

    own_key = resolve_reviewer(
        ReviewerSettings(model="critic", api_key="rk"),
        **{**RUN, "extra_headers": {"Authorization": "Bearer main-key", "X-Team": "bench"}},
    )
    assert (own_key.api_key, own_key.extra_headers) == ("rk", {"X-Team": "bench"})

    sec_settings = ReviewerSettings(
        model="critic",
        base_url="https://user:pw@critic.test:8443/t/SECRET?k=1",
        api_key="secret-key",
        wire_format="anthropic",
        extra_headers={"Authorization": "Bearer t"},
    )
    cfg = reviewer_config(resolve_reviewer(sec_settings, **RUN))
    assert (cfg["base_url"], cfg["model"], cfg["scope"], cfg["wire_format"]) == (
        "https://***:8443",
        "critic",
        "turns",
        "anthropic",
    )
    assert not any(s in json.dumps(cfg) for s in ("secret-key", "pw", "SECRET", "Bearer"))
    assert all(
        s not in repr(sec_settings) for s in ("secret-key", "pw@", "Bearer")
    ) and "critic" in repr(sec_settings)

    cred_keys = (
        "client_secret",
        "hf_token",
        "X-Api-Key",
        "db_password",
        "X-Goog-Api-Key",
        "accessToken",
        "apiKey",
        "clientSecret",
        "refreshToken",
        "Cookie",
        "Set-Cookie",
    )
    bad_settings = [
        ({"model": " "}, "model"),
        ({"scope": "everything"}, "scope"),
        ({"max_rounds": 0}, "max_rounds"),
        ({"max_rounds": True}, "max_rounds"),
        ({"temperature": -1.0}, "temperature"),
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"seed": 1.5}, "seed"),
        ({"base_url": "ftp://x"}, "base_url"),
        ({"extra_params": ["top_p"]}, "extra_params"),
        ({"system_prompt": "   "}, "must not be empty"),
        ({"system_prompt": "x" * 40_000}, "exceeds"),
        ({"system_prompt": 123}, "system_prompt must be a string"),
        ({"wire_format": "typo"}, "reviewer wire_format must be one of"),
        *(
            ({"extra_params": {k: "x"}}, k)
            for k in ("model", "messages", "system", "contents", "systemInstruction")
        ),
        *(
            ({"extra_params": v}, "must not carry credentials")
            for v in (
                {"api_key": "sk-x"},
                {"metadata": {"Authorization": "Bearer y"}},
                {"a": [{"token": 1}]},
                {"metadata": ({"api_key": "s"},)},
                *({"metadata": {k: "s"}} for k in cred_keys),
            )
        ),
    ]
    for overrides, msg in bad_settings:
        with pytest.raises(ValueError, match=msg):
            validate_reviewer(ReviewerSettings(**{"model": "critic", **overrides}))

    for extra, inherited in [
        ({"top_p": 0.9, "model": "other", "tools": []}, {"top_p": 0.9}),
        (
            {
                "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
                "output_config": {"format": {"type": "json_schema"}, "effort": "low"},
                "generationConfig": {"responseSchema": {}, "responseMimeType": "x", "topK": 4},
                "thinkingConfig": {"thinkingBudget": 128},
            },
            {
                "output_config": {"effort": "low"},
                "generationConfig": {"topK": 4},
                "thinkingConfig": {"thinkingBudget": 128},
            },
        ),
        (
            {"cachedContent": "c/1", "functions": [], "function_call": "auto", "top_p": 0.5},
            {"top_p": 0.5},
        ),
        ({"api_key": "s", "Authorization": "t", "token": "u", "max_tokens": 5}, {"max_tokens": 5}),
        (
            {"metadata": {"api_key": "sk-x", "user": "u", "inner": [{"token": "t", "a": 1}]}},
            {"metadata": {"user": "u", "inner": [{"a": 1}]}},
        ),
        ({"metadata": ({"api_key": "s", "a": 1},)}, {"metadata": [{"a": 1}]}),
        (
            {"max_tokens": 5, "max_completion_tokens": 6},
            {"max_tokens": 5, "max_completion_tokens": 6},
        ),
        *(
            ({"metadata": {k: "s", "userId": "u"}}, {"metadata": {"userId": "u"}})
            for k in (*cred_keys, "cookie")
        ),
    ]:
        assert inheritable_extra_params(extra) == inherited

    assert resolve_reviewer(
        ReviewerSettings(model="critic"),
        **{**RUN, "extra_params": {"top_p": 0.9, "model": "other", "tools": []}},
    ).extra_params == {"top_p": 0.9}
    for k in ("messages", "contents"):
        with pytest.raises(ValueError, match="replaces the conversation"):
            resolve_reviewer(ReviewerSettings(model="critic"), **{**RUN, "extra_params": {k: []}})

    from tool_eval_bench import api
    from tool_eval_bench.adapters.gemini import GeminiAdapter
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.cli.reviewer import build_reviewer_settings, prepare_reviewer_args

    async def no_req(*_a, **_kw):
        raise AssertionError("a request was sent")

    with monkeypatch.context() as mp:
        mp.setattr(api, "detect_backend", no_req)
        mp.setattr(api, "build_run_context", no_req)
        for bad_kw in (
            {"extra_params": {"messages": []}, "reviewer": ReviewerSettings(model="critic")},
            {"reviewer": ReviewerSettings(model="critic", system_prompt="   ")},
        ):
            with pytest.raises(ValueError):
                await api.run_benchmark(
                    model="m",
                    base_url="http://bench.test",
                    scenarios=[SCENARIO],
                    persist=False,
                    **bad_kw,
                )

    r_exp = resolve_reviewer(
        ReviewerSettings(model="critic", temperature=0.0, seed=7),
        **{**RUN, "extra_params": {"temperature": 0.9, "seed": 13, "top_p": 0.5}},
    )
    assert (r_exp.extra_params, r_exp.temperature, r_exp.seed) == ({"top_p": 0.5}, 0.0, 7)

    sent1 = []
    ad1 = _capturing_adapter(GeminiAdapter, sent1)
    try:
        res_gem = resolve_reviewer(
            ReviewerSettings(
                model="gemini-critic",
                base_url="https://generativelanguage.googleapis.com",
                temperature=0.0,
                seed=7,
            ),
            **{
                **RUN,
                "extra_params": {"generationConfig": {"temperature": 0.9, "seed": 13, "topK": 4}},
            },
        )
        await TurnReviewer(ad1, res_gem).review(messages=[], tools=None, draft=_res("x"))
    finally:
        await ad1.aclose()
    assert (
        sent1[0]["generationConfig"]["temperature"],
        sent1[0]["generationConfig"]["seed"],
        sent1[0]["generationConfig"]["topK"],
    ) == (0.0, 7, 4)

    parser = make_parser()
    args = parser.parse_args(
        [
            "--reviewer-base-url",
            "https://generativelanguage.googleapis.com",
            "--reviewer-model",
            "gemini-critic",
            "--reviewer-top-p",
            "0.3",
            "--reviewer-top-k",
            "5",
        ]
    )
    prepare_reviewer_args(args, parser)
    built = build_reviewer_settings(
        args,
        model="gemini-critic",
        main_base_url="http://bench.test:8000",
        main_api_key=None,
        main_headers=None,
        main_session_header=None,
        main_extra_params={"top_p": 0.8, "generationConfig": {"topP": 0.9, "topK": 40}},
    )
    sent2 = []
    ad2 = _capturing_adapter(GeminiAdapter, sent2)
    try:
        await TurnReviewer(ad2, resolve_reviewer(built, **{**RUN, "extra_params": None})).review(
            messages=[], tools=None, draft=_res("x")
        )
    finally:
        await ad2.aclose()
    assert (sent2[0]["generationConfig"]["topP"], sent2[0]["generationConfig"]["topK"]) == (0.3, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "feedback", "secret", "masked"),
    [
        (
            {
                "api_key": "sk-critic-key-999",
                "extra_headers": {"Authorization": "Bearer sk-critic-key-999"},
            },
            "Gateway saw Bearer sk-critic-key-999; use Berlin.",
            "sk-critic-key-999",
            "Gateway saw ***; use Berlin.",
        ),
        (
            {"base_url": "https://critic.test/v1?token=QUERYTOKEN99"},
            "My gateway token is QUERYTOKEN99; use Berlin.",
            "QUERYTOKEN99",
            None,
        ),
        (
            {"base_url": "https://critic.test/PATH_TOKEN_123/v1"},
            "Route PATH_TOKEN_123 says Berlin.",
            "PATH_TOKEN_123",
            None,
        ),
        (
            {"base_url": "https://critic.example/gateway/PATH_TOKEN_123/v1"},
            "Token PATH_TOKEN_123: Berlin.",
            "PATH_TOKEN_123",
            None,
        ),
        (
            {"base_url": "https://critic.example/gateway/Token%2Babc123/v1"},
            "Token+abc123 says Berlin.",
            "Token+abc123",
            None,
        ),
    ],
)
async def test_known_credentials_never_leave_the_reviewer_feedback(
    settings, feedback, secret, masked
):
    main = ScriptedAdapter([_res(calls=[PARIS]), _res(calls=[BERLIN]), _res("22C.")])
    res = await _run(
        main,
        ScriptedAdapter([_verdict("revise", feedback), _verdict("approve")]),
        settings=_resolved(**settings),
    )
    assert secret not in res.raw_log and secret not in json.dumps(main.requests[1]["messages"])
    if masked is not None:
        assert masked in res.raw_log


@pytest.mark.asyncio
async def test_credential_scrubbing_and_adapter_log_masking(caplog):
    rev_ad = ScriptedAdapter([_verdict("approve")])
    await TurnReviewer(rev_ad, _resolved(), benchmark_secrets=["sk-main-endpoint-key"]).review(
        messages=[
            {"role": "system", "content": "Key: sk-main-endpoint-key"},
            {"role": "user", "content": "hi"},
        ],
        tools=None,
        draft=_res("Echo sk-main-endpoint-key"),
    )
    sent = json.dumps(rev_ad.requests[0]["messages"])
    assert "sk-main-endpoint-key" not in sent and sent.count("***") == 2

    secrets = benchmark_credentials(
        "https://user:pw-secret@gw.test/route/PATHTOKEN99/v1?key=QUERYKEY1",
        api_key="sk-main",
        headers={"Authorization": "Bearer hdr-secret-1"},
    )
    assert all(
        v in secrets for v in ("sk-main", "pw-secret", "PATHTOKEN99", "QUERYKEY1", "hdr-secret-1")
    )
    assert credential_values("abcd", None) == ["abcd"] and credential_values("abc", None) == []
    assert scrub("invalid token sk-reviewer-sec", ["sk-reviewer-secret-123"]) == "invalid token ***"
    assert scrub("invalid token sk-revi", ["sk-reviewer-secret-123"]) == "invalid token sk-revi"

    rev = _real_reviewer(401, "invalid token sk-reviewer-secret-123")
    undo = mask_credentials_in_adapter_logs(
        _resolved(api_key="sk-reviewer-secret-123"), api_key=None, headers=None
    )
    try:
        with caplog.at_level("DEBUG"):
            await rev.review(messages=[], tools=None, draft=_res("x"))
    finally:
        undo()
        await rev.adapter.aclose()  # type: ignore[attr-defined]
    assert (
        "401" in caplog.text
        and "sk-reviewer-secret-123" not in caplog.text
        and "***" in caplog.text
    )

    for level, logger_name, fn, s_kw, forbidden, present in (
        (
            "INFO",
            "httpx",
            lambda lg: lg.info(
                'HTTP Request: %s %s "%s %d %s"',
                "POST",
                "https://critic.example/v1/chat/completions?key=QUERYTOKEN77",
                "HTTP/1.1",
                200,
                "OK",
            ),
            {"base_url": "https://critic.example/v1?key=QUERYTOKEN77"},
            "QUERYTOKEN77",
            "?key=***",
        ),
        (
            "WARNING",
            "tool_eval_bench.adapters.openai_compat",
            lambda lg: lg.warning(
                "Stream request returned %d for %s", 401, "https://***/t/SECRET-PATH/v1/chat"
            ),
            {"base_url": "https://critic.test/t/SECRET-PATH/v1"},
            "SECRET-PATH",
            "https://***/***/v1/chat",
        ),
    ):
        caplog.clear()
        u = mask_credentials_in_adapter_logs(_resolved(**s_kw), api_key=None, headers=None)
        try:
            with caplog.at_level(level):
                fn(logging.getLogger(logger_name))
        finally:
            u()
        assert forbidden not in caplog.text and present in caplog.text


@pytest.mark.parametrize(
    ("header", "expected_masked"),
    [
        ("X-Credential", True),
        ("X-Credentials", True),
        ("X-Bearer", True),
        ("X-Passwd", True),
        ("X-Passphrase", True),
        ("X-Max-Tokens", False),
        ("X-Session-Id", False),
    ],
)
def test_credential_values_delegates_to_domain_credential_key(
    header: str, expected_masked: bool
) -> None:
    secret = "super-secret-value-99"
    values = credential_values(None, {header: secret})
    assert (secret in values) is expected_masked
    assert credential_values(None, {"X-Credential": "short"}) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (12, 12),
        (0, 0),
        (12.0, 12),
        (0.0, 0),
        (True, 0),
        (False, 0),
        (-1, 0),
        (-1.0, 0),
        (12.5, 0),
        (float("inf"), 0),
        (float("nan"), 0),
        ("12", 0),
        (None, 0),
    ],
)
def test_token_count_delegates_to_optional_token_count(raw: object, expected: int) -> None:
    from tool_eval_bench.runner.review import token_count

    assert token_count(raw) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    ["", "   \n\t", "[no content: SAFETY]", "  [no content: MAX_TOKENS]"],
)
async def test_turn_reviewer_rejects_blank_and_no_content_placeholders(reply: str) -> None:
    rev = TurnReviewer(ScriptedAdapter([_res(reply)]), _resolved())
    verdict = await rev.review(messages=[], tools=None, draft=_res("x"))
    assert verdict.verdict == "error" and verdict.detail == "no reply" and not verdict.replied


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviewer_fn", "message"),
    [
        (
            lambda: _real_reviewer(401, {"error": {"message": "invalid api key"}}),
            "failed a test review .*HTTP 401",
        ),
        (
            lambda: _real_reviewer(404, {"error": {"message": "model critic not found"}}),
            "failed a test review .*HTTP 404",
        ),
        (lambda: TurnReviewer(ScriptedAdapter([_res("")]), _resolved()), "no reply"),
        (
            lambda: TurnReviewer(ScriptedAdapter([_res("[no content: SAFETY]")]), _resolved()),
            "no reply",
        ),
        (
            lambda: TurnReviewer(
                ScriptedAdapter([_res("[malformed response]", malformed=True)]), _resolved()
            ),
            "malformed response",
        ),
        (
            lambda: TurnReviewer(
                ScriptedAdapter([_res("upstream said no", transport_error_status=503)]), _resolved()
            ),
            "HTTP 503",
        ),
        (
            lambda: TurnReviewer(
                ScriptedAdapter([_res("Looks fine."), _res("Still fine.")]), _resolved()
            ),
            "carry no verdict",
        ),
        (
            lambda: TurnReviewer(
                ScriptedAdapter([ConnectionError("down")]),
                _resolved(base_url="https://critic.test:8443/t/SECRET-PATH"),
            ),
            r"https://\*\*\*:8443 failed a test review",
        ),
    ],
)
async def test_the_startup_check_refuses_a_reviewer_that_cannot_answer(reviewer_fn, message):
    tr = reviewer_fn()
    try:
        with pytest.raises(ValueError, match=message) as exc_info:
            await check_reviewer(tr)
    finally:
        await tr.adapter.aclose()
    assert "SECRET-PATH" not in str(exc_info.value)


def _service(monkeypatch, main, reviewer):
    svc, built = BenchmarkService(repo=None, reporter=None), []
    monkeypatch.setattr(svc, "_adapter_for", lambda *a, **k: main)
    monkeypatch.setattr(
        service_module,
        "build_adapter",
        lambda base_url, **kw: built.append({"base_url": base_url, **kw}) or reviewer,
    )
    svc.built_reviewers = built  # type: ignore[attr-defined]
    return svc


async def _paired_run(svc, **kwargs):
    return await svc.run_benchmark(
        model="m",
        backend="vllm",
        base_url="http://bench.test:8000",
        scenarios=kwargs.pop("scenarios", [SCENARIO]),
        probe_engine=False,
        reviewer=kwargs.pop("reviewer", ReviewerSettings(model="critic")),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_service_paired_run_startup_failures_resume_and_report(monkeypatch, tmp_path, caplog):
    from tool_eval_bench.domain.scenarios import ScenarioResult
    from tool_eval_bench.storage.reports import MarkdownReporter

    main = ScriptedAdapter([_res(calls=[BERLIN]), _res("22C.")])
    rev = ScriptedAdapter([_verdict("approve"), _verdict("approve"), _verdict("approve")])
    svc = _service(monkeypatch, main, rev)
    run = await _paired_run(
        svc,
        api_key="main-key",
        reviewer=ReviewerSettings(model="critic", base_url="http://other.test:8001"),
    )
    assert run["config"]["reviewer"]["model"] == "critic" and run["config"]["reviewer"][
        "endpoint_id"
    ].startswith("endpoint:")
    assert (
        run["scores"]["scenario_results"][0]["review"]["approved"] == 2
        and len(rev.requests) == 3
        and rev.requests[0]["api_key"] is None
    )
    assert (
        svc.built_reviewers[0]["base_url"] == "http://other.test:8001"
        and main.closed
        and rev.closed
    )

    for startup, msg in (
        (
            _res("", transport_error_status=404),
            r"failed a test review \(model 'critic'\): HTTP 404",
        ),
        (_res(""), "failed a test review"),
    ):
        m0, r0 = ScriptedAdapter([]), ScriptedAdapter([startup])
        with pytest.raises(ValueError, match=msg):
            await _paired_run(_service(monkeypatch, m0, r0))
        assert m0.requests == [] and m0.closed and r0.closed

    with caplog.at_level("WARNING"):
        r_retry = await _paired_run(
            _service(
                monkeypatch,
                ScriptedAdapter([_res("22C.")]),
                rev_retry := ScriptedAdapter([_res("Looks fine."), _verdict("approve")]),
            )
        )
    assert (
        r_retry["status"] == "completed"
        and "without a verdict" in caplog.text
        and len(rev_retry.requests) >= 2
    )

    rev_down = ScriptedAdapter([ConnectionError("reviewer is down")])
    done = ScenarioResult("REV-01", ScenarioStatus.PASS, 2, "ok", raw_log="trace").to_dict()
    r_res = await _paired_run(
        _service(monkeypatch, ScriptedAdapter([]), rev_down),
        scenarios=[],
        resume_run_id="run-paired",
        resume_prior_results=[done],
        resume_scenarios=[SCENARIO],
    )
    assert (
        r_res["status"] == "completed"
        and r_res["config"]["reviewer"]["model"] == "critic"
        and rev_down.requests == []
    )

    with pytest.raises(ValueError, match="held-out"):
        await _paired_run(
            _service(monkeypatch, ScriptedAdapter([]), ScriptedAdapter([])), scenarios=[HELD_OUT]
        )

    svc_rep = _service(
        monkeypatch,
        ScriptedAdapter([_res(calls=[PARIS]), _res(calls=[BERLIN]), _res("22C.")]),
        ScriptedAdapter(
            [
                _verdict("approve"),
                _res('{"verdict": "revise", "feedback": "use Berlin \\ud800 now"}'),
                _verdict("approve"),
            ]
        ),
    )
    svc_rep.reporter = MarkdownReporter(root=tmp_path)
    assert (await _paired_run(svc_rep))["status"] == "completed"
    report = next(tmp_path.rglob("*.md")).read_text(encoding="utf-8")
    for s in (
        "- **Reviewer**: `critic` (scope turns",
        "## Reviewer",
        "| REV-01 | pass | 2 | 1 | 1 | 1 | 0 |",
        "rejected_tool_call_1.1=get_weather",
        "review_1.1=revise: use Berlin ? now",
    ):
        assert s in report


@pytest.mark.asyncio
async def test_paired_surfaces_ttft_and_truncated_draft():
    from tool_eval_bench.domain.card import ToolEvalSummary
    from tool_eval_bench.storage.reports.card._data import paired_wordings, score_details
    from tool_eval_bench.storage.reports.card._svg import first_fit
    from tool_eval_bench.web.sanitize import sanitize_run_for_web

    assert (
        sanitize_run_for_web(
            {"run_id": "r", "model": "m", "config": {"reviewer": {"model": "critic"}}, "scores": {}}
        )["reviewer_model"]
        == "critic"
    )
    assert (
        sanitize_run_for_web({"run_id": "r", "model": "m", "config": {}, "scores": {}})[
            "reviewer_model"
        ]
        is None
    )

    te = ToolEvalSummary(
        score=80.0,
        rating="Good",
        passed=3,
        partial=0,
        failed=1,
        total=4,
        suite_size=109,
        hardmode=True,
        reviewer="prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0",
    )
    assert all(
        w.startswith("+ reviewer")
        for w in [*score_details(te), *paired_wordings(te, ["subset: 4 of 109"])]
    )
    assert first_fit(score_details(te), 60, 14).startswith("+ rev")

    payloads = []

    async def on_turn(_s, _t, payload):
        payloads.append(payload)

    r_ttft = await _run(
        ScriptedAdapter(
            [_res(calls=[PARIS], ttft_ms=11.0), _res(calls=[BERLIN], ttft_ms=99.0), _res("22C.")]
        ),
        ScriptedAdapter([_verdict("revise", "Berlin."), _verdict("approve")]),
        on_scenario_turn=on_turn,
    )
    assert r_ttft.ttft_ms == 11.0 and payloads[0]["ttft_ms"] == 11.0

    cut_call = ProviderToolCall(id="c1", name="get_weather", arguments_str='{"location": "Ber')
    rev_cut = ScriptedAdapter([_verdict("revise", "complete the JSON")])
    r_cut = await _run(ScriptedAdapter([_res(calls=[cut_call], finish_reason="length")]), rev_cut)
    assert (
        rev_cut.requests == []
        and r_cut.review is not None
        and r_cut.review["reviews"] == 0
        and "truncated=" in r_cut.raw_log
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "max_rounds",
        "draft",
        "verdicts",
        "revisions",
        "expected_all",
        "expected_accepted",
        "expected_rejected",
        "expected_final_unreviewed",
        "expected_trace",
        "expected_rev_errors",
    ),
    [
        pytest.param(
            1,
            _res(calls=[PARIS]),
            [_verdict("revise", "Use Berlin.")],
            [_res(calls=[BERLIN])],
            1,
            1,
            0,
            True,
            "review_1.1_note=revision accepted on final round (unreviewed)",
            0,
            id="final_round_accepted_unreviewed",
        ),
        pytest.param(
            2,
            _res(calls=[PARIS]),
            [_verdict("revise", "Use Berlin."), _verdict("approve")],
            [_res(calls=[BERLIN])],
            1,
            1,
            0,
            False,
            "review_1.2=approve",
            0,
            id="approved_on_followup_round",
        ),
        pytest.param(
            1,
            _res(calls=[BERLIN]),
            [_verdict("revise", "Change it.")],
            [_res("", finish_reason="length")],
            1,
            0,
            1,
            False,
            "revision_error_1.1=revision had no answer and no tool call",
            1,
            id="unusable_revision_rejected",
        ),
        pytest.param(
            1,
            _res(calls=[BERLIN]),
            [_verdict("revise", "Change it.")],
            [_res("[malformed]", transport_error_status=503, malformed=True)],
            0,
            0,
            0,
            False,
            "revision_error_1.1=HTTP 503; kept the draft",
            1,
            id="transport_rejection_beats_malformed",
        ),
        pytest.param(
            1,
            _res("Prose only."),
            [],
            [],
            0,
            0,
            0,
            False,
            None,
            0,
            id="not_applicable_scope_tools",
        ),
    ],
)
async def test_run_review_turn_structured_outcomes_and_error_precedence(
    max_rounds,
    draft,
    verdicts,
    revisions,
    expected_all,
    expected_accepted,
    expected_rejected,
    expected_final_unreviewed,
    expected_trace,
    expected_rev_errors,
):
    from tool_eval_bench.runner.orchestrator.review_hook import (
        ReviewSession,
        run_review_turn,
    )

    stats = ReviewStats()
    trace_lines: list[str] = []
    reviewer = TurnReviewer(
        ScriptedAdapter(verdicts),
        _resolved(max_rounds=max_rounds, scope="tools"),
    )
    session = ReviewSession(
        reviewer=reviewer,
        stats=stats,
        trace_lines=trace_lines,
        turn=1,
        omitted_after_system=0,
        conversation_id="conv-1",
    )
    pending = iter(revisions)

    async def revise(_msg):
        return next(pending)

    result = await run_review_turn(
        session,
        draft,
        messages=[{"role": "user", "content": "Weather in Berlin?"}],
        tools=None,
        revise=revise,
    )
    assert len(result.all_revisions) == expected_all
    assert len(result.accepted_revisions) == expected_accepted
    assert len(result.rejected_revisions) == expected_rejected
    assert result.final_round_unreviewed is expected_final_unreviewed
    assert stats.revision_errors == expected_rev_errors
    if expected_accepted:
        assert result.turn is result.accepted_revisions[-1]
    else:
        assert result.turn is draft
    if expected_trace is None:
        assert trace_lines == []
    else:
        assert any(expected_trace in line for line in trace_lines)
    if not expected_final_unreviewed:
        assert not any("_note=" in line for line in trace_lines)
