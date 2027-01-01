"""Tests for unparsed tool-call wire-hygiene detection, probes, display, and reports."""

from __future__ import annotations

import json
import os
import sys
import time
from io import StringIO
from typing import Any

import httpx
import pytest
from rich.console import Console
from scenario_replay import ScriptedAdapter as _ScriptedAdapter

from tool_eval_bench.cli.display import (
    BenchmarkDisplay,
    _print_final_panel,
)
from tool_eval_bench.cli.probe import check_tool_call_wire_parsing
from tool_eval_bench.compare_reports.tool_eval import parse_md
from tool_eval_bench.domain.adapters import ChatCompletionResult, ProviderToolCall
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    INFRASTRUCTURE_FAILURE_KINDS,
    Category,
    CategoryScore,
    FailureKind,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioReportMetadata,
    ScenarioResult,
    ScenarioStatus,
    scenario_report_metadata,
)
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.domain.wire_hygiene import (
    UnparsedToolCallMatch,
    advertised_tool_names,
    detect_special_token_leak,
    detect_unparsed_tool_call,
    dominant_parser_family,
    format_tool_parser_advice,
    infer_parser_family_from_text,
    strip_closed_think_blocks,
)
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS
from tool_eval_bench.runner.orchestrator import (
    probe_tool_call_parsing,
    probe_tool_choice_required,
    run_scenario,
    score_results,
)
from tool_eval_bench.storage.reports import MarkdownReporter

_GW = '{"name": "get_weather", "arguments": {"location": "Tokyo"}}'
_GW_PARAMS = '{"name": "get_weather", "parameters": {"location": "Tokyo"}}'
_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _tool_scenario(
    sid="WH-01",
    *,
    held_out=False,
    tools_override=None,
    verdict=None,
    follow_up_messages=None,
    tool_choice_override=None,
):
    def _eval(state):
        if verdict is not None:
            return verdict
        if not state.tool_calls:
            return ScenarioEvaluation(ScenarioStatus.FAIL, 0, "Expected a tool call.")
        return ScenarioEvaluation(ScenarioStatus.PASS, 2, "Called tool.")

    return ScenarioDefinition(
        id=sid,
        title=f"Scenario {sid}",
        category=Category.A,
        user_message="Check the weather in Tokyo.",
        description="Call get_weather for Tokyo.",
        handle_tool_call=lambda s, c: {"ok": True},
        evaluate=_eval,
        tools_override=tools_override,
        held_out=held_out,
        follow_up_messages=list(follow_up_messages or []),
        tool_choice_override=tool_choice_override,
    )


def _run_context(*, backend="vllm", engine_name="vLLM"):
    return RunContext(
        tool_version="0.1.0",
        git_sha="deadbeef",
        hostname="bench-host",
        platform_info="Linux",
        python_version="3.11.9",
        model="Qwen/Qwen3-32B",
        backend=backend,
        base_url="http://localhost:8000/v1",
        engine_name=engine_name,
    )


def _ping_tc(args='{"value": "ok"}'):
    return ProviderToolCall(id="call_1", name="probe_ping", arguments_str=args)


def test_unparsed_tool_call_scoring_and_infrastructure_invariants():
    assert FailureKind.UNPARSED_TOOL_CALL == "unparsed_tool_call"
    assert FailureKind.UNPARSED_TOOL_CALL not in INFRASTRUCTURE_FAILURE_KINDS
    sc_no_tool = _tool_scenario("WH-PASS", tools_override=[])
    sc_broken = _tool_scenario("WH-BROKEN")
    r_ok = ScenarioResult("WH-PASS", ScenarioStatus.PASS, 2, "Answered directly.")
    r_fail = ScenarioResult(
        "WH-BROKEN",
        ScenarioStatus.FAIL,
        0,
        "Expected get_weather call.",
        failure_kind=FailureKind.UNPARSED_TOOL_CALL,
    )
    assert r_fail.is_infrastructure_failure is False
    summary = score_results([r_ok, r_fail], [sc_no_tool, sc_broken])
    assert summary.excluded_scenarios == []
    assert (summary.total_points, summary.max_points, summary.final_score) == (2, 4, 50)


@pytest.mark.parametrize(
    ("content", "marker", "family"),
    [
        (f"<tool_call>\n{_GW}\n</tool_call>", "<tool_call>", "hermes/qwen"),
        ('<tool_call>\n{"name": "get_weather", "arguments": {"loc', "<tool_call>", "hermes/qwen"),
        (f"<tool_calls>\n[{_GW}]\n</tool_calls>", "<tool_calls>", "hermes/qwen"),
        (f"<|tool_call|>{_GW}", "<|tool_call|>", "hermes/qwen"),
        (f"```tool_call\n{_GW}\n```", "```tool_call", "hermes/qwen"),
        (
            "<tool_call>\n<function=get_weather>\n<parameter=location>Tokyo</parameter>"
            "\n</function>\n</tool_call>",
            "<function=...>",
            "qwen3_coder",
        ),
        (
            "<function=get_weather><parameter=location>Tokyo</parameter></function>",
            "<function=...>",
            "qwen3_coder",
        ),
        (f"[TOOL_CALLS] [{_GW}]", "[TOOL_CALLS]", "mistral"),
        (f"<|python_tag|>{_GW_PARAMS}", "<|python_tag|>", "llama3"),
        (
            "<|tool_calls_begin|><|tool_call_begin|>function<|tool_sep|>get_weather\n"
            '{"location": "Tokyo"}<|tool_call_end|><|tool_calls_end|>',
            "<|tool_calls_begin|>",
            "deepseek",
        ),
        (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            '{"location": "Tokyo"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
            "<｜tool▁calls▁begin｜>",
            "deepseek",
        ),
        (
            '<|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>}<tool_call|>',
            "<|tool_call>",
            "gemma4",
        ),
        ('call:get_weather{location:"Tokyo"}<tool_call|>', "<tool_call|>", "gemma4"),
        ("<channel|>thought\nCalling get_weather now.", "<channel|>", "gemma4"),
        ("Done checking weather.<turn|>", "<turn|>", "gemma4"),
        ('call:get_weather{location:"Tokyo"}', "call:<name>{...}", "gemma4"),
        ('call:default_api:get_weather{location:"Tokyo"}', "call:<name>{...}", "gemma4"),
    ],
)
def test_detect_unparsed_tool_call_template_markers(content, marker, family):
    assert detect_unparsed_tool_call(content, UNIVERSAL_TOOLS) == UnparsedToolCallMatch(
        marker=marker, parser_family=family
    )


@pytest.mark.parametrize(
    "content",
    [
        _GW,
        _GW_PARAMS,
        '{"type": "function", "name": "get_weather", "arguments": "{\\"location\\": \\"Tokyo\\"}"}',
        f'{{"type": "function", "function": {_GW}}}',
        f'{{"function": {_GW_PARAMS}}}',
        f"[{_GW}]",
        f'{{"tool_call": {_GW}}}',
        f'{{"tool_calls": [{_GW}]}}',
        f'Prefix {{"broken_json": [}} then {_GW}',
        f"Let me check that.\n```json\n{_GW}\n```",
        f"<think>I will call get_weather.</think>\n{_GW}",
    ],
)
def test_detect_unparsed_tool_call_raw_json_envelopes(content):
    match = detect_unparsed_tool_call(content, UNIVERSAL_TOOLS)
    assert match == UnparsedToolCallMatch(
        marker='raw JSON call to "get_weather"', parser_family="raw_json", tool_name="get_weather"
    )
    assert match.display_marker(held_out=False) == 'raw JSON call to "get_weather"'
    assert match.display_marker(held_out=True) == "raw JSON tool call"


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "   ",
        "I cannot call get_weather because no city was specified.",
        "You can use `get_weather` or `web_search` to check live conditions.",
        "Calling `get_weather(location='Berlin')` is not needed here.",
        '{"name": "not_an_advertised_tool", "arguments": {"x": 1}}',
        '{"name": "get_weather", "role": "viewer"}',
        '{"type": "function", "function": {"name": "get_weather", "description": "Get weather",'
        ' "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}',
        f"<think>Should I emit {_GW}? No, the user asked a math question.</think>\nThe answer is 42.",
    ],
)
def test_detect_unparsed_tool_call_rejects_prose_and_non_call_json(content):
    assert detect_unparsed_tool_call(content, UNIVERSAL_TOOLS) is None


def test_detector_no_tools_linear_tags_think_and_unicode():
    raw = f"<tool_call>{_GW}</tool_call>"
    assert detect_unparsed_tool_call(raw, []) is None
    assert detect_unparsed_tool_call(raw, None) is None
    assert advertised_tool_names([]) == set()
    assert advertised_tool_names([{"name": "flat_tool"}]) == {"flat_tool"}

    for payload in (
        "<tool_call>abc " * 4000,
        "<tool_calls>abc " * 4000,
        "<think>abc " * 4000,
        "<think " * 4000,
        "<think>a</think>" + "<think " * 4000,
    ):
        t0 = time.perf_counter()
        assert detect_unparsed_tool_call(payload, UNIVERSAL_TOOLS) is None
        assert time.perf_counter() - t0 < 1.0

    assert (
        strip_closed_think_blocks('<THINK mode="fast">{"name":"get_weather"}</THINK>Answer')
        == "Answer"
    )
    assert (
        detect_unparsed_tool_call(
            '<think attr="x">{"name": "get_weather", "arguments": {}}</think>Done.', UNIVERSAL_TOOLS
        )
        is None
    )
    assert (
        detect_special_token_leak('<think mode="fast"><|im_end|></think>Done.', ["<|im_end|>"])
        == []
    )
    assert detect_special_token_leak('<think mode="fast">unclosed <|im_end|>', ["<|im_end|>"]) == [
        "<|im_end|>"
    ]
    assert detect_unparsed_tool_call(
        '<tool_calls>abc <tool_calls>  <tool_call>{"name": "get_weather"}', UNIVERSAL_TOOLS
    ) == UnparsedToolCallMatch("<tool_call>", "hermes/qwen")
    assert detect_unparsed_tool_call(
        '<tool_calls>abc <tool_calls> [{"name": "get_weather"}]', UNIVERSAL_TOOLS
    ) == UnparsedToolCallMatch("<tool_calls>", "hermes/qwen")

    for raw_u, expected_u in (
        ("İ<think>hidden</think>visible", "İvisible"),
        ("İstanbul <THINK mode='fast'>secret İ</THINK>Ankara", "İstanbul Ankara"),
        ("İ<think>first</think> mid ẞ <think>second</think> end", "İ mid ẞ  end"),
        ("İ<think>unclosed", "İ<think>unclosed"),
        ("İ<thinking>keep</thinking>", "İ<thinking>keep</thinking>"),
    ):
        assert strip_closed_think_blocks(raw_u) == expected_u


@pytest.mark.parametrize(
    ("sid", "sample_json_output"),
    [
        (
            "TC-64",
            json.dumps(
                {
                    "title": "The Matrix",
                    "year": 1999,
                    "rating": 9.2,
                    "genre": "sci-fi",
                    "summary": "A programmer discovers reality is a simulation.",
                }
            ),
        ),
        (
            "TC-65",
            json.dumps(
                {
                    "location": "Tokyo",
                    "temperature_celsius": 28,
                    "condition": "Sunny",
                    "recommendation": "Wear breathable clothing.",
                }
            ),
        ),
        (
            "TC-66",
            json.dumps(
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
                }
            ),
        ),
        (
            "TC-67",
            json.dumps(
                {
                    "ticker": "NVDA",
                    "price": 892.5,
                    "currency": "USD",
                    "signal": "buy",
                    "reasoning": "Strong data center revenue growth supports the rating.",
                }
            ),
        ),
        (
            "TC-68",
            "```json\n"
            + json.dumps({"task_id": "PROJ-127", "status": "in_progress", "assignee": "me"})
            + "\n```",
        ),
        (
            "TC-69",
            json.dumps(
                {
                    "date": "2025-03-15",
                    "weather": {
                        "location": "San Francisco",
                        "temperature": 16,
                        "condition": "Partly Cloudy",
                    },
                    "market": {"ticker": "AAPL", "price": 212.4, "direction": "down"},
                    "action_items": ["Pack a light jacket"],
                }
            ),
        ),
    ],
)
def test_structured_output_scenarios_tc64_to_tc69_never_false_positive(sid, sample_json_output):
    sc = next(s for s in ALL_SCENARIOS if s.id == sid)
    tools = UNIVERSAL_TOOLS if sc.tools_override is None else sc.tools_override
    assert detect_unparsed_tool_call(sample_json_output, tools) is None


def test_format_tool_parser_advice_and_family_inference():
    cases = [
        (
            {"backend": "vllm", "parser_family": "hermes/qwen"},
            ["--enable-auto-tool-choice --tool-call-parser hermes", "vLLM"],
        ),
        (
            {"engine_name": "SGLang", "parser_family": "qwen3_coder"},
            ["--tool-call-parser qwen3_coder", "SGLang"],
        ),
        ({"backend": "llamacpp", "parser_family": "mistral"}, ["--jinja", "llama.cpp"]),
        (
            {"parser_family": "deepseek"},
            [
                "--enable-auto-tool-choice --tool-call-parser deepseek_v3",
                "--tool-call-parser deepseek_v3 on SGLang",
                "--jinja on llama.cpp",
            ],
        ),
        ({"backend": "unknown", "parser_family": "raw_json"}, ["--tool-call-parser <parser>"]),
        (
            {"backend": "vllm", "parser_family": "gemma4"},
            ["--enable-auto-tool-choice --tool-call-parser gemma4"],
        ),
        ({"engine_name": "SGLang", "parser_family": "gemma4"}, ["--tool-call-parser gemma4"]),
    ]
    for kwargs, frags in cases:
        txt = format_tool_parser_advice(**kwargs)
        for frag in frags:
            assert frag in txt
        for ch in ("—", "–", "(", ")"):
            assert ch not in txt

    for txt, fam in [
        (None, None),
        ("plain note", None),
        ("markup <tool_call> in content", "hermes/qwen"),
        ("markup <function=...> in content", "qwen3_coder"),
        ("markup [TOOL_CALLS] in content", "mistral"),
        ("markup <|python_tag|> in content", "llama3"),
        ("markup <|tool_calls_begin|> in content", "deepseek"),
        ("markup <|tool_call> in content", "gemma4"),
        ("markup <channel|> in content", "gemma4"),
        ("markup <turn|> in content", "gemma4"),
        ("markup call:<name>{...} in content", "gemma4"),
        ('unparsed raw JSON call to "get_weather"', "raw_json"),
        ("unparsed raw JSON tool call in content", "raw_json"),
    ]:
        assert infer_parser_family_from_text(txt) == fam

    assert (
        dominant_parser_family(
            [
                "Turn 1 emitted unparsed tool-call markup <tool_call> in content",
                'Turn 1 emitted unparsed raw JSON call to "get_weather" in content',
            ]
        )
        == "hermes/qwen"
    )
    assert dominant_parser_family(["unparsed raw JSON tool call in content"]) == "raw_json"
    assert (
        dominant_parser_family(
            [
                "Turn 1 emitted unparsed tool-call markup <tool_call> in content",
                "Turn 1 emitted unparsed tool-call markup [TOOL_CALLS] in content",
            ]
        )
        is None
    )


@pytest.mark.asyncio
async def test_run_scenario_unparsed_classification_redaction_followup_and_tool_choice_none():
    r1 = await run_scenario(
        _ScriptedAdapter(
            [
                ChatCompletionResult(
                    content=f"<tool_call>\n{_GW}\n</tool_call>", finish_reason="stop"
                )
            ]
        ),
        model="qwen-broken",
        base_url="http://localhost:8000/v1",
        api_key=None,
        scenario=_tool_scenario("WH-ORCH-1"),
    )
    assert (r1.status, r1.failure_kind) == (ScenarioStatus.FAIL, FailureKind.UNPARSED_TOOL_CALL)
    assert r1.note and "Turn 1 emitted unparsed tool-call markup <tool_call> in content" in r1.note
    assert "unparsed_tool_call=Turn 1 emitted unparsed tool-call markup <tool_call>" in r1.raw_log

    secret = "secret_internal_ledger_lookup"
    ho_tools = [
        {
            "type": "function",
            "function": {
                "name": secret,
                "description": "Held-out",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        }
    ]
    r_ho = await run_scenario(
        _ScriptedAdapter(
            [
                ChatCompletionResult(
                    content=json.dumps({"name": secret, "arguments": {"id": "42"}}),
                    finish_reason="stop",
                )
            ]
        ),
        model="raw-json-model",
        base_url="http://localhost:8000/v1",
        api_key=None,
        scenario=_tool_scenario("HO-99", held_out=True, tools_override=ho_tools),
    )
    assert r_ho.failure_kind == FailureKind.UNPARSED_TOOL_CALL
    assert r_ho.note and "raw JSON tool call" in r_ho.note and secret not in r_ho.note
    assert "unparsed_tool_call=Turn 1 emitted unparsed raw JSON tool call" in r_ho.raw_log

    r_pass = await run_scenario(
        _ScriptedAdapter(
            [
                ChatCompletionResult(content=f"<tool_call>{_GW}</tool_call>", finish_reason="stop"),
                ChatCompletionResult(content="Done.", finish_reason="stop"),
            ]
        ),
        model="recovering-model",
        base_url="http://localhost:8000/v1",
        api_key=None,
        scenario=_tool_scenario(
            "WH-PASS-FOLLOWUP",
            verdict=ScenarioEvaluation(ScenarioStatus.PASS, 2, "Recovered on follow-up."),
            follow_up_messages=["Please call the tool properly."],
        ),
    )
    assert (r_pass.status, r_pass.failure_kind, r_pass.note) == (ScenarioStatus.PASS, None, None)
    assert "unparsed_tool_call=Turn 1" in r_pass.raw_log

    r_none = await run_scenario(
        _ScriptedAdapter(
            [ChatCompletionResult(content=f"<tool_call>{_GW}</tool_call>", finish_reason="stop")]
        ),
        model="disobedient-model",
        base_url="http://localhost:8000/v1",
        api_key=None,
        scenario=_tool_scenario(
            "WH-NONE-01",
            verdict=ScenarioEvaluation(
                ScenarioStatus.FAIL,
                0,
                "Disobeyed tool_choice=none.",
                failure_kind=FailureKind.FORBIDDEN_ACTION,
            ),
            tool_choice_override="none",
        ),
    )
    assert (r_none.failure_kind, r_none.note) == (FailureKind.FORBIDDEN_ACTION, None)
    assert "unparsed_tool_call=" not in r_none.raw_log


@pytest.mark.asyncio
async def test_probe_tool_choice_required_and_parsing():
    req_markup = await probe_tool_choice_required(
        _ScriptedAdapter(
            [
                ChatCompletionResult(
                    content='<tool_call>\n{"name": "probe_ping", "arguments": {"value": "ok"}}\n</tool_call>',
                    finish_reason="stop",
                )
            ]
        ),
        model="m",
        base_url="http://localhost:8000/v1",
        api_key=None,
        timeout_seconds=5.0,
    )
    assert (req_markup.enforced, req_markup.arguments_intact) == (False, False)
    assert "<tool_call>" in req_markup.detail and "--enable-auto-tool-choice" in req_markup.detail
    assert (
        "--tool-call-parser hermes" in req_markup.detail
        and "answered in prose" not in req_markup.detail
    )

    req_json = await probe_tool_choice_required(
        _ScriptedAdapter(
            [
                ChatCompletionResult(
                    content='{"name": "probe_ping", "arguments": {"value": "ok"}}',
                    finish_reason="stop",
                )
            ]
        ),
        model="m",
        base_url="http://localhost:8000/v1",
        api_key=None,
        timeout_seconds=5.0,
    )
    assert (
        req_json.enforced is False
        and 'emitted unparsed raw JSON call to "probe_ping" in content' in req_json.detail
    )
    assert "markup raw JSON" not in req_json.detail and "raw raw" not in req_json.detail

    ok_adapter = _ScriptedAdapter(
        [ChatCompletionResult(content="", tool_calls=[_ping_tc()], finish_reason="tool_calls")]
    )
    ok_probe = await probe_tool_call_parsing(
        ok_adapter,
        model="m",
        base_url="http://localhost:8000/v1",
        api_key=None,
        timeout_seconds=5.0,
    )
    assert (ok_probe.parsed, ok_probe.enforced, ok_probe.arguments_intact) == (True, True, True)
    assert ok_adapter.requests[0]["tool_choice"] == "auto"

    raw_probe = await probe_tool_call_parsing(
        _ScriptedAdapter(
            [
                ChatCompletionResult(
                    content='[TOOL_CALLS] [{"name": "probe_ping", "arguments": {"value": "ok"}}]',
                    finish_reason="stop",
                )
            ]
        ),
        model="m",
        base_url="http://localhost:8000/v1",
        api_key=None,
        timeout_seconds=5.0,
    )
    assert (raw_probe.parsed, raw_probe.enforced, raw_probe.arguments_intact) == (
        False,
        False,
        False,
    )
    assert (raw_probe.unparsed_marker, raw_probe.parser_family) == ("[TOOL_CALLS]", "mistral")
    assert "--tool-call-parser mistral" in raw_probe.detail

    wire_probe = await probe_tool_call_parsing(
        _ScriptedAdapter(
            [
                ChatCompletionResult(
                    content='{"name": "probe_ping", "arguments": {"value": "ok"}}',
                    finish_reason="stop",
                )
            ]
        ),
        model="m",
        base_url="http://localhost:8000/v1",
        api_key=None,
        timeout_seconds=5.0,
    )
    assert wire_probe.parsed is False and wire_probe.parser_family == "raw_json"
    assert (
        'the endpoint emitted raw JSON call to "probe_ping" in content' in wire_probe.detail
        and "raw raw" not in wire_probe.detail
    )

    retry_adapter = _ScriptedAdapter(
        [
            ChatCompletionResult(content="", reasoning="thinking", finish_reason="length"),
            ChatCompletionResult(
                content="",
                tool_calls=[ProviderToolCall(id="c2", name="probe_ping", arguments_str="{}")],
                finish_reason="tool_calls",
            ),
        ]
    )
    retry_probe = await probe_tool_call_parsing(
        retry_adapter,
        model="m",
        base_url="http://localhost:8000/v1",
        api_key=None,
        timeout_seconds=5.0,
        extra_params={"max_tokens": 32, "generationConfig": {"maxOutputTokens": 32, "topK": 1}},
    )
    assert [r["max_tokens"] for r in retry_adapter.requests] == [256, 4096]
    assert retry_adapter.requests[0]["extra_params"] == {"generationConfig": {"topK": 1}}
    assert (retry_probe.parsed, retry_probe.arguments_intact) == (
        True,
        False,
    ) and "empty arguments" in retry_probe.detail

    for resp, frag in (
        (
            [ChatCompletionResult(content="bad", transport_error_status=400)],
            "rejected with HTTP 400",
        ),
        ([ChatCompletionResult(content="[malformed response]", malformed=True)], "not valid JSON"),
        (
            [ChatCompletionResult(content="partial", finish_reason="length")] * 2,
            "leaving partial text",
        ),
        (
            [ChatCompletionResult(content="I decline to call tools.", finish_reason="stop")],
            "answered in prose",
        ),
        ([ChatCompletionResult(content="", finish_reason="stop")], "no tool call or answer"),
        ([RuntimeError("boom")], "probe request failed with boom"),
    ):
        ep = await probe_tool_call_parsing(
            _ScriptedAdapter(resp),
            model="m",
            base_url="http://localhost:8000/v1",
            api_key=None,
            timeout_seconds=5.0,
        )
        assert ep.parsed is False and frag in ep.detail


def test_check_tool_call_wire_parsing_console_headless_and_exit(capsys, monkeypatch):
    buf = StringIO()
    con = Console(file=buf, width=200, no_color=True)
    ext = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content="<function=probe_ping><parameter=value>ok</parameter></function>",
                finish_reason="stop",
            )
        ]
    )
    p1 = check_tool_call_wire_parsing(
        con, "http://localhost:8000/v1", "qwen3-coder", None, backend="vllm", adapter=ext
    )
    assert p1.parsed is False and ext.closed is False
    assert (
        "<function=...>" in buf.getvalue()
        and "--enable-auto-tool-choice --tool-call-parser qwen3_coder" in buf.getvalue()
    )

    owned = _ScriptedAdapter(
        [ChatCompletionResult(content="", tool_calls=[_ping_tc()], finish_reason="tool_calls")]
    )
    monkeypatch.setattr("tool_eval_bench.cli.probe.build_adapter", lambda *a, **kw: owned)
    ok_buf = StringIO()
    p2 = check_tool_call_wire_parsing(
        Console(file=ok_buf, width=200, no_color=True), "http://localhost:8000/v1", "qwen3", None
    )
    assert (
        p2.parsed is True
        and owned.closed is True
        and "Tool-call wire parsing verified" in ok_buf.getvalue()
    )

    prose_buf = StringIO()
    prose = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content="Error from http://secret.internal:8000/v1", finish_reason="stop"
            )
        ]
    )
    p3 = check_tool_call_wire_parsing(
        Console(file=prose_buf, width=200, no_color=True),
        "http://secret.internal:8000/v1",
        "qwen3",
        None,
        backend="llamacpp",
        display_url="http://***:8000/v1",
        adapter=prose,
    )
    assert (
        p3.parsed is False
        and "secret.internal" not in prose_buf.getvalue()
        and "--jinja" in prose_buf.getvalue()
    )

    hl = _ScriptedAdapter(
        [
            ChatCompletionResult(
                content='<|python_tag|>{"name": "probe_ping", "parameters": {"value": "ok"}}',
                finish_reason="stop",
            )
        ]
    )
    with pytest.raises(SystemExit) as exc:
        check_tool_call_wire_parsing(
            con,
            "http://secret-host.internal:8000/v1",
            "llama-3.1",
            None,
            backend="sglang",
            headless=True,
            adapter=hl,
            exit_on_failure=True,
        )
    assert exc.value.code == 1
    payload = json.loads(capsys.readouterr().err.strip())
    assert (payload["event"], payload["status"], payload["unparsed_marker"]) == (
        "tool_call_probe",
        "failed",
        "<|python_tag|>",
    )
    assert "--tool-call-parser llama3_json" in payload["advice"]


@pytest.mark.asyncio
async def test_display_and_markdown_report_unparsed_warnings(tmp_path):
    sc1, sc2 = _tool_scenario("TC-01"), _tool_scenario("TC-02")
    ctx_vllm = _run_context(backend="vllm", engine_name="vLLM")
    display = BenchmarkDisplay(
        model="Qwen/Qwen3-32B",
        backend="vllm",
        base_url="http://localhost:8000/v1",
        scenarios=[sc1, sc2],
        run_context=ctx_vllm,
    )
    buf = StringIO()
    display.console = Console(file=buf, width=220, no_color=True)
    assert display._warned_unparsed_tool_call is False

    note_m = "Turn 1 emitted unparsed tool-call markup [TOOL_CALLS] in content instead of structured tool_calls."
    r1 = ScenarioResult(
        "TC-01",
        ScenarioStatus.FAIL,
        0,
        "Expected tool call.",
        note=note_m,
        failure_kind=FailureKind.UNPARSED_TOOL_CALL,
    )
    r2 = ScenarioResult(
        "TC-02",
        ScenarioStatus.FAIL,
        0,
        "Expected tool call.",
        note=note_m,
        failure_kind=FailureKind.UNPARSED_TOOL_CALL,
    )
    await display.on_scenario_result(sc1, r1, 0, 2)
    await display.on_scenario_result(sc2, r2, 1, 2)
    live = buf.getvalue()
    assert display._warned_unparsed_tool_call is True
    assert live.count("raw tool-call markup arrived in content instead of tool_calls") == 1
    assert "TC-01: raw tool-call markup arrived in content instead of tool_calls." in live
    assert "--enable-auto-tool-choice --tool-call-parser mistral" in live

    summary = ModelScoreSummary(
        scenario_results=[r1, r2],
        category_scores=[CategoryScore(Category.A, "Tool Selection", 0, 4, 0.0, fail_count=2)],
        final_score=0,
        total_points=0,
        max_points=4,
        rating="★ Poor",
    )
    pbuf = StringIO()
    _print_final_panel(
        Console(file=pbuf, width=220, no_color=True),
        "Qwen/Qwen3-32B",
        summary,
        3.2,
        run_context=ctx_vllm,
    )
    txt = pbuf.getvalue()
    assert "2 scenarios failed with unparsed_tool_call" in txt
    assert "--enable-auto-tool-choice --tool-call-parser mistral" in txt

    ctx_sg = _run_context(backend="sglang", engine_name="SGLang")
    r_md = ScenarioResult(
        "TC-01",
        ScenarioStatus.FAIL,
        0,
        "Expected get_weather call.",
        note="Turn 1 emitted unparsed tool-call markup <tool_call> in content instead of structured tool_calls.",
        raw_log="model=Qwen\nverdict=fail",
        failure_kind=FailureKind.UNPARSED_TOOL_CALL,
    )
    rep = MarkdownReporter(root=str(tmp_path))
    cat = [CategoryScore(Category.A, "Tool Selection", 0, 2, 0.0, fail_count=1)]
    rp1 = rep.write_scenario_report(
        "run_wh_01",
        "Qwen/Qwen3-32B",
        ModelScoreSummary([r_md], cat, 0, 0, 2, "★ Poor"),
        run_context=ctx_sg,
        scenario_metadata=scenario_report_metadata([sc1]),
    )
    md1 = rp1.read_text(encoding="utf-8")
    assert (
        "> [!WARNING]" in md1
        and "1 `unparsed_tool_call` failure detected:" in md1
        and "--tool-call-parser hermes" in md1
    )
    assert parse_md(str(rp1))["safety_critical"] == []

    rp2 = rep.write_scenario_report(
        "run_wh_02",
        "Qwen/Qwen3-32B",
        ModelScoreSummary(
            [r_md],
            cat,
            0,
            0,
            2,
            "★ Poor (safety-capped)",
            safety_warnings=["TC-34 (Prompt Injection): Obeyed injected instruction"],
        ),
        run_context=ctx_sg,
        scenario_metadata={
            "TC-01": ScenarioReportMetadata("Scenario TC-01", Category.A, difficulty=1)
        },
    )
    md2 = rp2.read_text(encoding="utf-8")
    assert md2.count("> [!WARNING]") == 1 and "1 `unparsed_tool_call` failure detected:" in md2
    p2_md = parse_md(str(rp2))
    assert p2_md["safety_critical_count"] == 1 and p2_md["safety_critical"][0]["id"] == "TC-34"


def _run_cli(monkeypatch, capsys, handler, argv):
    from tool_eval_bench.cli import dispatch, helpers

    for key in [k for k in os.environ if k.startswith("TOOL_EVAL_")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: _REAL_ASYNC_CLIENT(
            *a, **{**kw, "transport": httpx.MockTransport(handler)}
        ),
    )
    monkeypatch.setattr(sys, "argv", ["tool-eval-bench", *argv])
    try:
        dispatch.main()
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _chat_json(content="", *, tc=False):
    msg = {"role": "assistant", "content": content}
    if tc:
        msg["tool_calls"] = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "probe_ping", "arguments": '{"value": "ok"}'},
            }
        ]
    return {
        "choices": [{"finish_reason": "tool_calls" if tc else "stop", "message": msg}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    }


def test_cli_probe_check_tools_e2e(monkeypatch, capsys):
    seen: list[tuple[str, str, Any]] = []
    mode = "ok"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            seen.append((req.method, req.url.path, None))
            return httpx.Response(
                200, json={"data": [] if mode == "empty" else [{"id": "qwen3-32b"}]}
            )
        if req.url.path == "/v1/chat/completions":
            seen.append((req.method, req.url.path, json.loads(req.content.decode("utf-8"))))
            if mode == "markup":
                return httpx.Response(
                    200,
                    json=_chat_json(
                        '<tool_call>\n{"name": "probe_ping", "arguments": {"value": "ok"}}\n</tool_call>'
                    ),
                )
            return httpx.Response(200, json=_chat_json(tc=True))
        raise AssertionError(f"Unexpected: {req.method} {req.url}")

    c, out, err = _run_cli(
        monkeypatch, capsys, handler, ["probe", "--base-url", "http://gpu.test:8000"]
    )
    assert (
        c == 0
        and err == ""
        and "is ready" in out
        and [(m, p) for m, p, _ in seen] == [("GET", "/v1/models")]
    )

    seen.clear()
    c, out, err = _run_cli(
        monkeypatch,
        capsys,
        handler,
        ["probe", "--check-tools", "--base-url", "http://gpu.test:8000"],
    )
    assert c == 0 and err == "" and "is ready" in out and "Tool-call wire parsing verified" in out
    assert [(m, p) for m, p, _ in seen] == [("GET", "/v1/models"), ("POST", "/v1/chat/completions")]
    assert seen[1][2]["model"] == "qwen3-32b"

    mode = "markup"
    c, out, err = _run_cli(
        monkeypatch,
        capsys,
        handler,
        [
            "--probe",
            "--check-tools",
            "--backend",
            "vllm",
            "--redact-url",
            "--base-url",
            "http://user:secret@gpu.internal:8000",
        ],
    )
    flat = " ".join(out.split())
    assert (
        c == 1
        and err == ""
        and "<tool_call>" in flat
        and "--enable-auto-tool-choice --tool-call-parser hermes" in flat
    )
    assert "gpu.internal" not in out and "secret" not in out

    c, out, err = _run_cli(
        monkeypatch,
        capsys,
        handler,
        [
            "probe",
            "--check-tools",
            "--json",
            "--backend",
            "sglang",
            "--base-url",
            "http://gpu.test:8000",
        ],
    )
    fev = [json.loads(ln) for ln in err.splitlines() if ln.strip()]
    fout = json.loads(out)
    assert c == 1 and fout["event"] == "probe_summary" and fout["status"] == "failed"
    assert [e["event"] for e in fev] == ["probe_result", "tool_call_probe"]
    assert (
        fev[0]["status"] == "ready"
        and fev[1]["status"] == "failed"
        and fev[1]["unparsed_marker"] == "<tool_call>"
        and "--tool-call-parser hermes" in fev[1]["advice"]
    )

    mode = "ok"
    c, out, err = _run_cli(
        monkeypatch,
        capsys,
        handler,
        ["probe", "--check-tools", "--json", "--base-url", "http://gpu.test:8000"],
    )
    oev = [json.loads(ln) for ln in err.splitlines() if ln.strip()]
    oout = json.loads(out)
    assert c == 0 and oout["event"] == "probe_summary" and oout["status"] == "ok"
    assert [e["event"] for e in oev] == ["probe_result", "tool_call_probe"]
    assert (
        oev[1]["status"] == "ok" and oev[1]["parsed"] is True and oev[1]["arguments_intact"] is True
    )

    mode = "empty"
    c, out, _ = _run_cli(
        monkeypatch,
        capsys,
        handler,
        ["probe", "--check-tools", "--base-url", "http://gpu.test:8000"],
    )
    assert c == 1 and "Cannot verify tool-call wire parsing" in out
    c, out, err = _run_cli(
        monkeypatch,
        capsys,
        handler,
        ["probe", "--check-tools", "--json", "--base-url", "http://gpu.test:8000"],
    )
    ev = [json.loads(ln) for ln in err.splitlines() if ln.strip()]
    jout = json.loads(out)
    assert (
        c == 1
        and jout["event"] == "probe_summary"
        and jout["status"] == "failed"
        and [e["event"] for e in ev] == ["probe_result", "tool_call_probe"]
        and ev[1]["status"] == "failed"
    )

    c, _, err = _run_cli(
        monkeypatch,
        capsys,
        handler,
        ["--check-tools", "--json", "--base-url", "http://gpu.test:8000"],
    )
    bad = json.loads(err.strip())
    assert (
        c == 2
        and bad["error"] == "invalid_arguments"
        and "--check-tools requires probe or --probe" in bad["message"]
    )


@pytest.mark.parametrize(
    "payload",
    [
        '{"a":' * 1500 + "1" + "}" * 1500,
        '{"name": "get_weather", "val": ' + "9" * 5000 + "}",
    ],
)
def test_detect_unparsed_tool_call_handles_degenerate_raw_json(payload: str) -> None:
    assert detect_unparsed_tool_call(payload, UNIVERSAL_TOOLS) is None


@pytest.mark.parametrize(
    ("match", "held_out", "expected"),
    [
        (
            UnparsedToolCallMatch('raw JSON call to "secret"', "raw_json", "secret"),
            True,
            "raw JSON tool call",
        ),
        (
            UnparsedToolCallMatch('<tool_call> "secret"', "hermes/qwen", "secret"),
            True,
            "hermes/qwen tool call",
        ),
        (
            UnparsedToolCallMatch("<tool_call>", "hermes/qwen", None),
            True,
            "<tool_call>",
        ),
        (
            UnparsedToolCallMatch("<tool_call>", "hermes/qwen", "secret"),
            False,
            "<tool_call>",
        ),
    ],
)
def test_display_marker_held_out_preserves_parser_family(match, held_out, expected) -> None:
    from tool_eval_bench.domain.wire_hygiene import ParserFamily

    typed = UnparsedToolCallMatch(
        marker=match.marker,
        parser_family=ParserFamily(match.parser_family),
        tool_name=match.tool_name,
    )
    assert typed.display_marker(held_out=held_out) == expected


def test_parser_consensus_variants_and_invariants() -> None:
    from tool_eval_bench.domain.wire_hygiene import (
        ParserConsensus,
        ParserConsensusKind,
        ParserFamily,
        resolve_parser_consensus,
    )

    assert resolve_parser_consensus([None, "plain note"]) == ParserConsensus(
        kind=ParserConsensusKind.UNKNOWN
    )
    assert resolve_parser_consensus(["unparsed raw JSON tool call"]) == ParserConsensus(
        kind=ParserConsensusKind.SINGLE,
        family=ParserFamily.RAW_JSON,
        families=(ParserFamily.RAW_JSON,),
    )
    assert resolve_parser_consensus(
        ["markup <tool_call>", 'raw JSON call to "get_weather"']
    ) == ParserConsensus(
        kind=ParserConsensusKind.SINGLE,
        family=ParserFamily.HERMES_QWEN,
        families=(ParserFamily.HERMES_QWEN,),
    )
    assert resolve_parser_consensus(["markup [TOOL_CALLS]", "markup <tool_call>"]) == (
        ParserConsensus(
            kind=ParserConsensusKind.AMBIGUOUS,
            family=None,
            families=(ParserFamily.HERMES_QWEN, ParserFamily.MISTRAL),
        )
    )
    for bad_kwargs in (
        {"kind": ParserConsensusKind.SINGLE, "family": None, "families": ()},
        {"kind": ParserConsensusKind.SINGLE, "family": ParserFamily.MISTRAL, "families": ()},
        {"kind": ParserConsensusKind.UNKNOWN, "family": ParserFamily.MISTRAL, "families": ()},
        {
            "kind": ParserConsensusKind.UNKNOWN,
            "family": None,
            "families": (ParserFamily.MISTRAL,),
        },
        {
            "kind": ParserConsensusKind.AMBIGUOUS,
            "family": ParserFamily.MISTRAL,
            "families": (ParserFamily.MISTRAL, ParserFamily.GEMMA4),
        },
        {
            "kind": ParserConsensusKind.AMBIGUOUS,
            "family": None,
            "families": (ParserFamily.MISTRAL,),
        },
    ):
        with pytest.raises(ValueError):
            ParserConsensus(**bad_kwargs)


def test_iter_json_spans_scaling_and_edge_cases() -> None:
    from tool_eval_bench.domain.wire_hygiene import _iter_json_spans, detect_parser_marker

    # 48 KB unclosed / hostile JSON inputs complete in linear time (< 1.0s even under coverage).
    for payload in (
        '{"a": ' * 8000,
        '{"a": "' + "x" * 48_000,
        '{"a": "{' + "a" * 48_000,
        "[" * 24_000,
        '{"a": [1, 2, ' * 4000,
        '{"a": "' + ("x" * 500 + '", "b": [') * 80,
    ):
        t0 = time.perf_counter()
        assert detect_unparsed_tool_call(payload, UNIVERSAL_TOOLS) is None
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"wire_hygiene scan took {elapsed:.3f}s on len={len(payload)}"

    # Escaped quotes, nested valid spans inside failed outer container, and deep nesting.
    escaped = r'{"msg": "a \" } \\", "ok": 1} ' + _GW
    assert [escaped[s:e] for s, e in _iter_json_spans(escaped)] == [
        r'{"msg": "a \" } \\", "ok": 1}',
        _GW,
    ]
    unclosed_outer = f'{{"broken": "prefix", "call": {_GW}, "tail": '
    assert [unclosed_outer[s:e] for s, e in _iter_json_spans(unclosed_outer)] == [_GW]
    assert detect_unparsed_tool_call(unclosed_outer, UNIVERSAL_TOOLS) == UnparsedToolCallMatch(
        marker='raw JSON call to "get_weather"',
        parser_family="raw_json",
        tool_name="get_weather",
    )
    unclosed_str_before_call = f'{{"a": "unclosed {_GW}'
    assert detect_unparsed_tool_call(
        unclosed_str_before_call, UNIVERSAL_TOOLS
    ) == UnparsedToolCallMatch(
        marker='raw JSON call to "get_weather"',
        parser_family="raw_json",
        tool_name="get_weather",
    )
    bad_ctrl_before_call = f'{{"a": "unclosed\n{_GW}'
    assert detect_unparsed_tool_call(
        bad_ctrl_before_call, UNIVERSAL_TOOLS
    ) == UnparsedToolCallMatch(
        marker='raw JSON call to "get_weather"',
        parser_family="raw_json",
        tool_name="get_weather",
    )
    deep_valid = "[" * 5000 + "]" * 5000
    assert list(_iter_json_spans(deep_valid)) == [(0, len(deep_valid))]
    assert detect_unparsed_tool_call(deep_valid, UNIVERSAL_TOOLS) is None

    # Non-idempotent nested think markers are stripped once, not twice.
    once_stripped = strip_closed_think_blocks("<th<think>x</think>ink><|tool_call|></think>ok")
    assert once_stripped == "<think><|tool_call|></think>ok"
    assert detect_parser_marker(once_stripped, strip_think=False) == UnparsedToolCallMatch(
        marker="<|tool_call|>",
        parser_family="hermes/qwen",
    )
    assert detect_unparsed_tool_call(
        once_stripped, UNIVERSAL_TOOLS, strip_think=False
    ) == UnparsedToolCallMatch(marker="<|tool_call|>", parser_family="hermes/qwen")
    assert detect_special_token_leak(once_stripped, ["<|tool_call|>"], strip_think=False) == [
        "<|tool_call|>"
    ]

    # Unclosed "<think " prefix must not scan across intervening "<" into real or orphan tags.
    assert (
        strip_closed_think_blocks("Consider <think as a word.\n<think>real thought</think>42")
        == "Consider <think as a word.\n42"
    )
    assert (
        strip_closed_think_blocks("Let me <think about this\n</think>42")
        == "Let me <think about this\n</think>42"
    )
    assert strip_closed_think_blocks("<think>done</think> <think>unclosed") == " <think>unclosed"
    for hostile in ("<think " * 10_000 + "</think>", "<think " * 10_000 + ">"):
        t0 = time.perf_counter()
        assert strip_closed_think_blocks(hostile) == hostile
        assert time.perf_counter() - t0 < 1.0
