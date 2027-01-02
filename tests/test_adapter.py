"""Tests for the OpenAI-compatible adapter layer.

TEST-01: Tests SSE streaming, _normalize_tool_calls, _parse_response,
connection reuse, and error handling — all using deterministic mocks
without needing a real server.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters.anthropic import AnthropicAdapter
from tool_eval_bench.adapters.gemini import GeminiAdapter
from tool_eval_bench.adapters.http_retry import PreEventLines
from tool_eval_bench.adapters.openai_compat import (
    OpenAICompatibleAdapter,
    _normalize_tool_calls,
    _repair_streamed_tool_args,
)
from tool_eval_bench.adapters.systemone import SystemOneAdapter
from tool_eval_bench.domain.adapters import BackendAdapter, ChatCompletionResult
from tool_eval_bench.domain.decision import YesNoQuestion
from tool_eval_bench.runner.orchestrator import _assistant_message
from tool_eval_bench.utils.sse import MAX_PRE_EVENT_CHARS

# ---------------------------------------------------------------------------
# _normalize_tool_calls — unit tests
# ---------------------------------------------------------------------------


def _oa_adapter(handler_or_transport: Any, **kwargs: Any) -> OpenAICompatibleAdapter:
    ad = OpenAICompatibleAdapter(**kwargs)
    transport = (
        handler_or_transport
        if isinstance(handler_or_transport, httpx.BaseTransport)
        else httpx.MockTransport(handler_or_transport)
    )
    ad._client = httpx.AsyncClient(transport=transport)
    return ad


def _sse_lines(*events: str, done: bool = True) -> str:
    lines = [f"data: {ev}\n\n" for ev in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines)


def _mock_stream_transport(sse_body: str, status: int = 200) -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda _req: httpx.Response(
            status, content=sse_body.encode(), headers={"content-type": "text/event-stream"}
        )
    )


def _tool_call_chunk(
    *, index: int | None = 0, call_id: str | None = None, name: str = "", arguments: str = ""
) -> str:
    delta: dict = {"function": {"name": name, "arguments": arguments}}
    if index is not None:
        delta["index"] = index
    if call_id is not None:
        delta["id"] = call_id
    return json.dumps({"choices": [{"delta": {"tool_calls": [delta]}}]})


def _finish_chunk(reason: str) -> str:
    return json.dumps({"choices": [{"delta": {}, "finish_reason": reason}]})


async def _stream(body: str, *, model: str = "m"):
    ad = _oa_adapter(_mock_stream_transport(body))
    try:
        return await ad.chat_completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            stream=True,
        )
    finally:
        await ad.aclose()


def test_normalize_and_parse_response_contracts() -> None:
    sig = {"google": {"thought_signature": "sig-a"}}
    c1 = _normalize_tool_calls(
        [
            {
                "id": "call_1",
                "function": {"name": "get_weather", "arguments": '{"location": "Berlin"}'},
            }
        ]
    )[0]
    assert (c1.id, c1.name, c1.arguments_str, c1.arguments) == (
        "call_1",
        "get_weather",
        '{"location": "Berlin"}',
        {"location": "Berlin"},
    )
    c2 = _normalize_tool_calls(
        [{"id": "call_2", "function": {"name": "calculator", "arguments": {"expression": "2+2"}}}]
    )[0]
    assert isinstance(c2.arguments_str, str) and json.loads(c2.arguments_str) == {
        "expression": "2+2"
    }
    c3 = _normalize_tool_calls([{"function": {}}])[0]
    assert (c3.id, c3.name, c3.arguments_str) == ("tool_call_1", "unknown_tool", "{}")
    assert [
        r.name
        for r in _normalize_tool_calls(
            [
                {"id": f"c{i}", "function": {"name": n, "arguments": "{}"}}
                for i, n in enumerate(("a", "b", "c"))
            ]
        )
    ] == ["a", "b", "c"]
    c4 = _normalize_tool_calls([{"id": "c1", "function": None}])[0]
    assert (c4.name, c4.arguments_str) == ("unknown_tool", "{}")
    assert (
        _normalize_tool_calls(
            [
                {
                    "id": "call_1",
                    "extra_content": sig,
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ]
        )[0].extra_content
        == sig
    )

    r_txt = OpenAICompatibleAdapter._parse_response(
        {
            "choices": [
                {
                    "message": {"content": "Hello, world!", "role": "assistant"},
                    "finish_reason": "stop",
                }
            ]
        },
        42.0,
    )
    assert (
        r_txt.content,
        r_txt.tool_calls,
        r_txt.elapsed_ms,
        r_txt.reasoning,
        r_txt.finish_reason,
    ) == ("Hello, world!", [], 42.0, None, "stop")

    r_tc = OpenAICompatibleAdapter._parse_response(
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": "Hangzhou.",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "extra_content": sig,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location":"NYC"}',
                                },
                            }
                        ],
                    }
                }
            ]
        },
        10.0,
    )
    assert r_tc.tool_calls[0].name == "get_weather"
    rebuilt = _assistant_message(r_tc)
    assert (
        rebuilt["tool_calls"][0]["extra_content"] == sig
        and rebuilt["reasoning_content"] == "Hangzhou."
    )

    r_parts = OpenAICompatibleAdapter._parse_response(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "Hello "},
                            {"type": "text", "text": "world!"},
                        ]
                    }
                }
            ]
        },
        5.0,
    )
    assert "Hello" in r_parts.content and "world!" in r_parts.content

    rebuilt_final = _assistant_message(
        OpenAICompatibleAdapter._parse_response(
            {"choices": [{"message": {"content": "Answer", "reasoning_content": "Share."}}]}, 1.0
        )
    )
    assert "reasoning_content" not in rebuilt_final and "tool_calls" not in rebuilt_final

    rebuilt_not_rs = _assistant_message(
        OpenAICompatibleAdapter._parse_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Answer",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "function": {"name": "get_weather", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ]
            },
            1.0,
        )
    )
    assert "reasoning_content" not in rebuilt_not_rs

    for empty_p in ({}, {"choices": []}):
        r_e = OpenAICompatibleAdapter._parse_response(empty_p, 1.0)
        assert r_e.content == "" and r_e.tool_calls == [] and r_e.finish_reason is None
    r_null_u = OpenAICompatibleAdapter._parse_response(
        {"choices": [{"message": {"content": "ok"}}], "usage": None}, 1.0
    )
    assert (r_null_u.content, r_null_u.prompt_tokens, r_null_u.completion_tokens) == (
        "ok",
        None,
        None,
    )


@pytest.mark.asyncio
async def test_openai_non_stream_headers_payloads_retries_and_lifecycle(
    caplog, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench.adapters import http_retry

    # Basic non-stream + auth/no-auth + tools + response_format + extra_params + explicit max_completion_tokens
    def h_basic(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        assert b["model"] == "test-model" and b["temperature"] == 0.0
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Mock response", "role": "assistant"}}]}
        )

    ad = _oa_adapter(h_basic)
    res = await ad.chat_completion(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        base_url="http://localhost:8000",
    )
    assert res.content == "Mock response" and res.elapsed_ms > 0
    await ad.aclose()

    for api_key, exp_auth in (("test-key-123", "Bearer test-key-123"), (None, None)):

        def h_auth(req: httpx.Request, exp=exp_auth) -> httpx.Response:
            if exp:
                assert req.headers["Authorization"] == exp
            else:
                assert "Authorization" not in req.headers
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        ad_a = _oa_adapter(h_auth)
        await ad_a.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            api_key=api_key,
        )
        await ad_a.aclose()

    def h_opts(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        assert (
            len(b["tools"]) == 1 and b["tool_choice"] == "auto" and b["parallel_tool_calls"] is True
        )
        assert (
            b["response_format"] == {"type": "json_object"}
            and b["seed"] == 42
            and b["top_p"] == 0.9
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    ad_o = _oa_adapter(h_opts)
    await ad_o.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        tools=[{"type": "function", "function": {"name": "t"}}],
        response_format={"type": "json_object"},
        extra_params={"seed": 42, "top_p": 0.9},
    )
    await ad_o.aclose()

    def h_explicit_mct(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        assert b["max_completion_tokens"] == 77 and "max_tokens" not in b
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    ad_mct = _oa_adapter(h_explicit_mct)
    await ad_mct.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        extra_params={"max_completion_tokens": 77},
    )
    await ad_mct.aclose()

    # Client reuse & recreation after close
    ad_life = OpenAICompatibleAdapter()
    assert ad_life._client is None
    c1 = ad_life._get_client()
    assert ad_life._get_client() is c1
    await ad_life.aclose()
    assert ad_life._client is None and ad_life._get_client() is not c1
    await ad_life.aclose()

    # Error paths: 500 raises, 422 graceful, grammar 400 marked infrastructure
    ad_500 = _oa_adapter(lambda _r: httpx.Response(500, json={"error": "Internal Server Error"}))
    with pytest.raises(httpx.HTTPStatusError):
        await ad_500.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
        )
    await ad_500.aclose()

    ad_422 = _oa_adapter(lambda _r: httpx.Response(422, json={"error": "Unprocessable"}))
    r422 = await ad_422.chat_completion(
        model="m", messages=[{"role": "user", "content": "hi"}], base_url="http://localhost:8000"
    )
    assert "[server error 422]" in r422.content and r422.tool_calls == [] and r422.elapsed_ms > 0
    await ad_422.aclose()

    ad_gram = _oa_adapter(
        lambda _r: httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": "Failed to initialize samplers: failed to parse grammar",
                    "type": "invalid_request_error",
                }
            },
        )
    )
    rg = await ad_gram.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "json"}],
        base_url="http://localhost:8080",
        response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
    )
    assert rg.transport_error_status == 400 and rg.transport_error_is_infrastructure
    await ad_gram.aclose()

    # max_tokens -> max_completion_tokens caching across repeated calls and transient 503 retry
    bodies_cache: list[dict] = []

    def h_cache(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        bodies_cache.append(b)
        if "max_tokens" in b:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    ad_cache = _oa_adapter(h_cache)
    for _ in range(2):
        assert (
            await ad_cache.chat_completion(
                model="new-token-field-model",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=123,
                base_url="http://localhost:8000",
            )
        ).content == "ok"
    assert (
        len(bodies_cache) == 3
        and bodies_cache[0]["max_tokens"] == 123
        and [b["max_completion_tokens"] for b in bodies_cache[1:]] == [123, 123]
    )
    assert all("max_tokens" not in b for b in bodies_cache[1:])
    await ad_cache.aclose()

    bodies_503: list[dict] = []

    def h_503(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        bodies_503.append(b)
        if len(bodies_503) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        if len(bodies_503) == 2:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *a: 0.0)
    ad_503 = _oa_adapter(h_503, max_retries=1)
    assert (
        await ad_503.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=88,
            base_url="http://localhost:8000",
        )
    ).content == "ok"
    assert (
        len(bodies_503) == 3
        and "max_tokens" in bodies_503[0]
        and all(
            b.get("max_completion_tokens") == 88 and "max_tokens" not in b for b in bodies_503[1:]
        )
    )
    await ad_503.aclose()

    # Rejected response_format logs DEBUG before WARNING (both stream modes)
    for stream_flag in (False, True):
        caplog.clear()
        ad_rf = _oa_adapter(
            lambda _r: httpx.Response(
                400, json={"error": {"message": "response_format unavailable"}}
            )
        )
        with caplog.at_level("DEBUG", logger="tool_eval_bench.adapters.openai_compat"):
            for rf in ({"type": "json_object"}, None):
                assert (
                    await ad_rf.chat_completion(
                        model="m",
                        messages=[{"role": "user", "content": "hi"}],
                        base_url="http://localhost:8000",
                        stream=stream_flag,
                        response_format=rf,
                    )
                ).transport_error_status == 400
        await ad_rf.aclose()
        assert [r.levelname for r in caplog.records if "returned 400" in r.getMessage()] == [
            "DEBUG",
            "WARNING",
        ]


@pytest.mark.asyncio
async def test_openai_sse_streaming_parsing_nulls_repair_and_errors(caplog) -> None:
    # Basic content + reasoning + ttft + empty reasoning + usage
    r_basic = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"content": "Hello"}}]}),
            json.dumps({"choices": [{"delta": {"content": " world"}}]}),
            json.dumps({"choices": [{"delta": {"content": "!"}}]}),
        )
    )
    assert (
        r_basic.content == "Hello world!"
        and r_basic.tool_calls == []
        and r_basic.ttft_ms is not None
        and r_basic.ttft_ms > 0
    )

    r_len = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"reasoning_content": "thinking"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}),
        )
    )
    assert (r_len.content, r_len.reasoning, r_len.finish_reason) == ("", "thinking", "length")

    r_rc = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"reasoning_content": "Let me think..."}}]}),
            json.dumps({"choices": [{"delta": {"content": "The answer is 42"}}]}),
        )
    )
    assert (
        r_rc.content == "The answer is 42"
        and r_rc.reasoning == "Let me think..."
        and r_rc.ttft_ms is not None
    )

    r_ronly = await _stream(
        _sse_lines(json.dumps({"choices": [{"delta": {"reasoning": "Thinking..."}}]}))
    )
    assert (
        r_ronly.content == "" and r_ronly.reasoning == "Thinking..." and r_ronly.ttft_ms is not None
    )

    r_rempty = await _stream(_sse_lines(json.dumps({"choices": [{"delta": {"reasoning": ""}}]})))
    assert r_rempty.reasoning is None and r_rempty.ttft_ms is None

    r_usage = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
            json.dumps({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}),
        )
    )
    assert (r_usage.prompt_tokens, r_usage.completion_tokens) == (10, 5)

    # Streamed tool call + reasoning history + Gemini indexless parallel calls + multi-index calls
    r_tc = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"reasoning_content": "Look up Hangzhou."}}]}),
            _tool_call_chunk(index=0, call_id="tc_1", name="get_weather", arguments='{"loc'),
            _tool_call_chunk(index=0, arguments='ation": "NYC"}'),
        )
    )
    rb_tc = _assistant_message(r_tc)
    assert (
        r_tc.tool_calls[0].id == "tc_1"
        and r_tc.tool_calls[0].arguments_str == '{"location": "NYC"}'
        and rb_tc["reasoning_content"] == "Look up Hangzhou."
    )

    r_multi = await _stream(
        _sse_lines(
            _tool_call_chunk(index=0, call_id="tc_a", name="func_a", arguments="{}"),
            _tool_call_chunk(index=1, call_id="tc_b", name="func_b", arguments="{}"),
        )
    )
    assert [(c.id, c.name) for c in r_multi.tool_calls] == [("tc_a", "func_a"), ("tc_b", "func_b")]

    gem_chunks = [
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "tc_a",
                                    "extra_content": {"google": {"thought_signature": "sig-a"}},
                                    "function": {"name": "func_a", "arguments": '{"x":'},
                                },
                                {
                                    "id": "tc_b",
                                    "function": {"name": "func_b", "arguments": '{"y":'},
                                },
                            ]
                        }
                    }
                ]
            }
        ),
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"id": "tc_a", "function": {"arguments": "1}"}},
                                {"id": "tc_b", "function": {"arguments": "2}"}},
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    r_gem = await _stream(_sse_lines(*gem_chunks), model="gemini-3-flash")
    assert [(tc.id, tc.name, tc.arguments) for tc in r_gem.tool_calls] == [
        ("tc_a", "func_a", {"x": 1}),
        ("tc_b", "func_b", {"y": 2}),
    ]
    assert r_gem.tool_calls[0].extra_content == {"google": {"thought_signature": "sig-a"}}

    # Stream options default vs caller override
    req_bodies: list[dict] = []

    def h_sopt(req: httpx.Request) -> httpx.Response:
        req_bodies.append(json.loads(req.content))
        return httpx.Response(
            200,
            content=_sse_lines(
                json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
                json.dumps({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}),
            ).encode(),
            headers={"content-type": "text/event-stream"},
        )

    ad_sopt = _oa_adapter(h_sopt)
    r_def = await ad_sopt.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )
    assert req_bodies[0]["stream_options"] == {"include_usage": True} and (
        r_def.prompt_tokens,
        r_def.completion_tokens,
    ) == (2, 1)
    explicit_opts = {"include_usage": False, "custom_option": "preserve"}
    await ad_sopt.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        extra_params={"stream_options": explicit_opts},
        stream=True,
    )
    assert req_bodies[1]["stream_options"] == explicit_opts and explicit_opts == {
        "include_usage": False,
        "custom_option": "preserve",
    }
    await ad_sopt.aclose()

    # SGLang nulls, malformed JSON, empty choices, data: without space, SSE edge fields
    for bad_sse, exp_c, exp_name in (
        (
            _sse_lines("not valid json", json.dumps({"choices": [{"delta": {"content": "ok"}}]})),
            "ok",
            None,
        ),
        (
            _sse_lines(
                json.dumps({"choices": []}),
                json.dumps({"choices": [{"delta": {"content": "data"}}]}),
            ),
            "data",
            None,
        ),
        (
            _sse_lines(
                json.dumps({"choices": None}),
                json.dumps({"choices": [{"delta": None}]}),
                json.dumps({"choices": [{"delta": {"content": None, "tool_calls": None}}]}),
                json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
            ),
            "ok",
            None,
        ),
        ('data:{"choices":[{"delta":{"content":"ok"}}]}\n\ndata:[DONE]\n\n', "ok", None),
        (
            'event: ping\n\n: keep-alive\n\ndata: 5\n\ndata: "text"\n\n'
            + _sse_lines(json.dumps({"choices": [{"delta": {"content": "ok"}}]})),
            "ok",
            None,
        ),
        (
            _sse_lines(
                json.dumps({"choices": [{"delta": {"tool_calls": None}}]}),
                _tool_call_chunk(
                    index=0, call_id="tc_1", name="get_weather", arguments='{"location": "Berlin"}'
                ),
            ),
            "",
            "get_weather",
        ),
        (
            _sse_lines(
                json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [{"index": 0, "id": "tc_1", "function": None}]
                                }
                            }
                        ]
                    }
                ),
                _tool_call_chunk(index=0, name="search", arguments='{"q": "test"}'),
            ),
            "",
            "search",
        ),
    ):
        rs = await _stream(bad_sse)
        assert rs.content == exp_c
        if exp_name:
            assert rs.tool_calls[0].name == exp_name and rs.tool_calls[0].id == "tc_1"
        else:
            assert rs.tool_calls == []

    # Truncated tool args repair on stream + _repair_streamed_tool_args unit checks + length stop doesn't repair
    r_mb = await _stream(
        _sse_lines(
            _tool_call_chunk(
                index=0, call_id="tc_1", name="get_weather", arguments='{"location": "NYC"'
            )
        )
    )
    assert r_mb.tool_calls[0].arguments == {"location": "NYC"}
    r_uq = await _stream(
        _sse_lines(
            _tool_call_chunk(index=0, call_id="tc_1", name="search", arguments='{"query": "test')
        )
    )
    assert r_uq.tool_calls[0].arguments == {"query": "test"}

    from tool_eval_bench.adapters.openai_compat import _repair_streamed_tool_args

    assert (
        _repair_streamed_tool_args('{"a": 1}') == '{"a": 1}'
        and _repair_streamed_tool_args("") == "{}"
        and _repair_streamed_tool_args("  ") == "{}"
    )
    assert json.loads(_repair_streamed_tool_args('{"key": "value"')) == {"key": "value"}
    assert json.loads(_repair_streamed_tool_args('{"outer": {"inner": 1')) == {
        "outer": {"inner": 1}
    }
    assert json.loads(_repair_streamed_tool_args('{"items": [{"text": "a ] }", "n": 1')) == {
        "items": [{"text": "a ] }", "n": 1}]
    }

    r_lstop = await _stream(
        _sse_lines(
            _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city": "San Fr'),
            _finish_chunk("length"),
        )
    )
    assert r_lstop.finish_reason == "length" and r_lstop.tool_calls[0].arguments == {}
    r_tcstop = await _stream(
        _sse_lines(
            _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city": "Paris"'),
            _finish_chunk("tool_calls"),
        )
    )
    assert r_tcstop.tool_calls[0].arguments == {"city": "Paris"}

    # Stream errors: 5xx raises, 422 graceful, grammar 400 infra, max_tokens retry, JSON 200 fallback, HTML redaction
    ad_s500 = _oa_adapter(_mock_stream_transport("", status=500))
    with pytest.raises(httpx.HTTPStatusError):
        await ad_s500.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            stream=True,
        )
    await ad_s500.aclose()

    ad_s422 = _oa_adapter(_mock_stream_transport("", status=422))
    rs422 = await ad_s422.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )
    assert "[server error 422]" in rs422.content and not rs422.transport_error_is_infrastructure
    await ad_s422.aclose()

    ad_sg = _oa_adapter(
        _mock_stream_transport(
            json.dumps(
                {
                    "error": {
                        "code": 400,
                        "message": "FAILED TO INITIALIZE SAMPLERS: failed to parse grammar",
                    }
                }
            ),
            status=400,
        )
    )
    rsg = await ad_sg.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "json"}],
        base_url="http://localhost:8080",
        stream=True,
    )
    assert rsg.transport_error_status == 400 and rsg.transport_error_is_infrastructure
    await ad_sg.aclose()

    sbodies: list[dict] = []

    def h_smct(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        sbodies.append(b)
        if "max_tokens" in b:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens; use max_completion_tokens instead"
                    }
                },
            )
        return httpx.Response(
            200,
            content=_sse_lines(json.dumps({"choices": [{"delta": {"content": "ok"}}]})),
            headers={"content-type": "text/event-stream"},
        )

    ad_smct = _oa_adapter(h_smct)
    assert (
        await ad_smct.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=55,
            base_url="http://localhost:8000",
            stream=True,
        )
    ).content == "ok"
    assert sbodies[1]["max_completion_tokens"] == 55 and "max_tokens" not in sbodies[1]
    await ad_smct.aclose()

    ad_j200 = _oa_adapter(
        lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "non-streamed"}}]})
    )
    rj200 = await ad_j200.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )
    assert rj200.content == "non-streamed" and rj200.ttft_ms is None
    await ad_j200.aclose()

    # llama.cpp SSE error: field & Ollama index=0 splitting / routing / ID merging
    frag_chunk = _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city":')
    r_err1 = await _stream(
        f'data: {frag_chunk}\n\nerror: {{"code":500,"message":"Failed to decode the batch","type":"server_error"}}\n\n'
    )
    assert (
        r_err1.transport_error_status == 500
        and r_err1.transport_error_is_infrastructure
        and r_err1.tool_calls == []
    )
    r_err2 = await _stream(
        'error: {"code":400,"message":"request exceeds the context size","type":"exceed_context_size_error"}\n\n'
    )
    assert r_err2.transport_error_status == 400 and r_err2.transport_error_is_infrastructure
    r_err3 = await _stream("error: backend crashed\n\n")
    assert r_err3.transport_error_status == 500 and "backend crashed" in r_err3.content

    assert [
        (c.id, c.arguments)
        for c in (
            await _stream(
                _sse_lines(
                    _tool_call_chunk(
                        call_id="call_a", name="get_weather", arguments='{"city": "Paris"}'
                    ),
                    _tool_call_chunk(
                        call_id="call_b", name="get_weather", arguments='{"city": "Berlin"}'
                    ),
                    _finish_chunk("tool_calls"),
                )
            )
        ).tool_calls
    ] == [("call_a", {"city": "Paris"}), ("call_b", {"city": "Berlin"})]
    r_sp = await _stream(
        _sse_lines(
            _tool_call_chunk(call_id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
            _tool_call_chunk(call_id="call_b", arguments='{"city": "Berlin"}'),
        )
    )
    assert [c.id for c in r_sp.tool_calls] == ["call_a", "call_b"] and r_sp.tool_calls[
        1
    ].arguments == {"city": "Berlin"}
    assert (
        await _stream(
            _sse_lines(
                _tool_call_chunk(call_id="call_a", name="get_weather", arguments='{"city": '),
                _tool_call_chunk(arguments='"Paris"'),
                _tool_call_chunk(arguments="}"),
            )
        )
    ).tool_calls[0].arguments == {"city": "Paris"}
    assert (
        await _stream(
            _sse_lines(
                _tool_call_chunk(call_id="frag_1", name="get_weather", arguments='{"city": '),
                _tool_call_chunk(call_id="frag_2", arguments='"Paris"}'),
            )
        )
    ).tool_calls[0].arguments == {"city": "Paris"}
    assert [
        (c.id, c.arguments_str)
        for c in (
            await _stream(
                _sse_lines(
                    _tool_call_chunk(call_id="a", name="get_weather", arguments='{"city": "Paris"'),
                    _tool_call_chunk(
                        call_id="b", name="get_weather", arguments='{"city": "Berlin"}'
                    ),
                    _tool_call_chunk(call_id="a", arguments="}"),
                )
            )
        ).tool_calls
    ] == [("a", '{"city": "Paris"}'), ("b", '{"city": "Berlin"}')]
    assert [
        (c.id, c.arguments)
        for c in (
            await _stream(
                _sse_lines(
                    _tool_call_chunk(call_id="a", name="get_weather"),
                    _tool_call_chunk(arguments='{"city": "Paris"}'),
                    _tool_call_chunk(call_id="b", name="get_weather"),
                    _tool_call_chunk(arguments='{"city": "Berlin"}'),
                    _tool_call_chunk(index=1, call_id="c", name="get_weather"),
                    _tool_call_chunk(index=1, arguments='{"city": "Rome"}'),
                )
            )
        ).tool_calls
    ] == [("a", {"city": "Paris"}), ("b", {"city": "Berlin"}), ("c", {"city": "Rome"})]
    assert (
        len(
            (
                await _stream(
                    _sse_lines(
                        _tool_call_chunk(
                            call_id="x1", name="get_weather", arguments='{"city": "Paris"}'
                        ),
                        json.dumps(
                            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x2"}]}}]}
                        ),
                    )
                )
            ).tool_calls
        )
        == 1
    )

    ad_html = _oa_adapter(lambda _r: httpx.Response(200, text="<html>proxy</html>"))
    with caplog.at_level("WARNING", logger="tool_eval_bench.adapters.openai_compat"):
        r_html = await ad_html.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://user:S3CR3T@10.1.2.3:8000",
        )
    await ad_html.aclose()
    assert (
        r_html.content == "[malformed response]"
        and "Malformed JSON" in caplog.text
        and "S3CR3T" not in caplog.text
    )


class _ByteChunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def test_openai_normalize_tool_calls_and_parse_response_null_safety() -> None:
    calls = _normalize_tool_calls(
        [
            "not-a-dict",  # type: ignore[list-item]
            {"id": None, "function": None, "extra_content": "bad"},
            {"id": "", "function": {"name": None, "arguments": None}},
            {"id": "c3", "function": {"name": "calc", "arguments": [1, 2]}},
        ]
    )
    assert len(calls) == 3
    assert calls[0].id == "tool_call_2"
    assert calls[0].name == "unknown_tool"
    assert calls[0].arguments_str == "{}"
    assert calls[0].extra_content is None
    assert calls[1].id == "tool_call_3"
    assert calls[1].arguments_str == "{}"
    assert calls[2].arguments_str == "[1, 2]"
    assert calls[2].arguments == {}

    assert _repair_streamed_tool_args("[1, 2") == "[1, 2"

    for payload in (
        {"choices": None, "usage": "bad"},
        {"choices": [None]},
        {"choices": [{"message": None}]},
    ):
        parsed = OpenAICompatibleAdapter._parse_response(payload, 1.0)
        assert parsed.content == ""
        assert parsed.tool_calls == []

    err_parsed = OpenAICompatibleAdapter._parse_response(
        {"error": {"message": "Backend overloaded", "code": 503}},
        2.0,
    )
    assert err_parsed.transport_error_status == 503
    assert err_parsed.transport_error_is_infrastructure is True


@pytest.mark.asyncio
async def test_openai_stream_multiline_sse_crlf_and_non_dict_json() -> None:
    sse_bytes = (
        b"data: {broken\r\n"
        b"\r\n"
        b"data: {\r\n"
        b": keepalive\r\n"
        b'data:   "choices": [\r\n'
        b'data:     {"delta": {"content": "Hel", "tool_calls": ["skip"]}}\r\n'
        b"data:   ]\r\n"
        b"data: }\r\n\r\n"
        b"data: {\r\n"
        b'data:   "choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}],\r\n'
        b'data:   "usage": {"prompt_tokens": 9, "completion_tokens": 2}\r\n'
        b"data: }"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-mode") == "json-list":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=b"[1, 2, 3]",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ByteChunks([sse_bytes]),
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        ok = await adapter.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            stream=True,
        )
        assert ok.content == "Hello"
        assert ok.prompt_tokens == 9
        assert ok.completion_tokens == 2
        assert ok.finish_reason == "stop"

        bad_adapter = OpenAICompatibleAdapter(default_headers={"x-mode": "json-list"})
        bad_adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            malformed = await bad_adapter.chat_completion(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                base_url="http://localhost:8000",
                stream=True,
            )
            assert malformed.malformed is True
        finally:
            await bad_adapter.aclose()
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_systemone_handles_null_input_tokens() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"answers": {"go": {"noul": 0.9}}, "usage": {"input_tokens": None}},
        )

    adapter = SystemOneAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        res = await adapter.decide(
            model="m",
            state="ready",
            questions={"go": YesNoQuestion(instructions="Proceed?")},
            base_url="http://localhost:8000",
        )
        assert res.answers["go"].probability_yes == pytest.approx(0.9)  # type: ignore[union-attr]
        assert res.input_tokens == 0
    finally:
        await adapter.aclose()


# ---------------------------------------------------------------------------
# Bug 5: RateLimitCoordinator _next_slot reset & early-wakeup handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rate_limit_coordinator_resets_next_slot_on_new_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new 429 resets _next_slot to _pause_until so abandoned slots cause no phantom wait."""
    import asyncio
    from types import SimpleNamespace

    from tool_eval_bench.adapters import http_retry
    from tool_eval_bench.adapters.http_retry import RateLimitCoordinator

    now = 1_000.0
    gate = asyncio.Event()
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        sleeps.append(delay)
        if not gate.is_set():
            await gate.wait()
        else:
            now += max(0.0, delay)
        await real_sleep(0)

    monkeypatch.setattr(http_retry, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(http_retry, "asyncio", SimpleNamespace(Lock=asyncio.Lock, sleep=fake_sleep))

    coord = RateLimitCoordinator(step_seconds=1.0, max_interval_seconds=10.0)
    await coord.on_rate_limited(0.5)  # pause_until=1000.5, min_interval=1.0

    # Four concurrent waiters push _next_slot out to 1004.5 under generation 1.
    waiters = [asyncio.create_task(coord.acquire()) for _ in range(4)]
    while len(sleeps) < 4:
        await real_sleep(0)
    assert coord._next_slot == pytest.approx(1004.5)  # noqa: SLF001

    # A second 429 arrives with a 2.0s pause (pause_until=1002.0).
    # _next_slot MUST reset to 1002.0 instead of staying at 1004.5!
    await coord.on_rate_limited(2.0)
    assert coord._pause_until == pytest.approx(1002.0)  # noqa: SLF001
    assert coord._next_slot == pytest.approx(1002.0)  # noqa: SLF001

    # Advance virtual clock to the new pause start (1002.0) — BEFORE the old
    # abandoned 1004.5 slot! Under generation 2 (min_interval=2.0), the 4
    # waiters must claim 1002.0, 1004.0, 1006.0, 1008.0 (wait 0, 2, 2, 2s),
    # NOT 1004.5+ (which would have added a 2.5s phantom wait to waiter 0).
    now = 1002.0
    gate.set()
    await asyncio.gather(*waiters)
    assert sleeps[4:] == pytest.approx([2.0, 2.0, 2.0])


@pytest.mark.asyncio
async def test_rate_limit_coordinator_early_wakeup_finishes_same_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Waking slightly before start under the same generation sleeps start - now directly."""
    import asyncio
    from types import SimpleNamespace

    from tool_eval_bench.adapters import http_retry
    from tool_eval_bench.adapters.http_retry import RateLimitCoordinator

    # Sequence of monotonic timestamps:
    # 1. on_rate_limited(0.0): now=100.0 -> pause_until=100.0, next_slot=100.0, min_interval=1.0
    # 2. First acquire: reserve at 100.0 -> start=100.0, next_slot=101.0; lock re-check at 100.0 -> ok
    # 3. Second acquire: reserve at 100.0 -> start=101.0, next_slot=102.0, delay=1.0
    #    after first sleep: lock check reads 100.75 (< start=101.0, >= pause_until=100.0)
    #    sleeps remaining 0.25 WITHOUT touching _next_slot!
    #    after second sleep: lock check reads 101.0 -> returns!
    timestamps = iter([100.0, 100.0, 100.0, 100.0, 100.75, 101.0])
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(http_retry, "time", SimpleNamespace(monotonic=lambda: next(timestamps)))
    monkeypatch.setattr(http_retry, "asyncio", SimpleNamespace(Lock=asyncio.Lock, sleep=fake_sleep))

    coord = RateLimitCoordinator(step_seconds=1.0, max_interval_seconds=10.0)
    await coord.on_rate_limited(0.0)
    await coord.acquire()
    await coord.acquire()

    assert sleeps == pytest.approx([1.0, 0.25])
    # Must NOT have reserved a third phantom slot (would have been 103.0).
    assert coord._next_slot == pytest.approx(102.0)  # noqa: SLF001


# ---------------------------------------------------------------------------
# Bug 8: httpx connection pool sizing via max_concurrency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_concurrency", "expected_max", "expected_keepalive"),
    [
        (None, 20, 10),
        (1, 20, 10),
        (16, 20, 16),
        (32, 36, 32),
    ],
)
async def test_retrying_adapter_pool_limits_scale_with_max_concurrency(
    max_concurrency: int | None,
    expected_max: int,
    expected_keepalive: int,
) -> None:
    from tool_eval_bench.adapters.factory import build_adapter

    adapter = build_adapter("http://localhost:8000/v1", max_concurrency=max_concurrency)
    assert isinstance(adapter, OpenAICompatibleAdapter)
    client = adapter._get_client()  # noqa: SLF001
    pool = client._transport._pool  # type: ignore[attr-defined]  # noqa: SLF001
    assert pool._max_connections == expected_max  # noqa: SLF001
    assert pool._max_keepalive_connections == expected_keepalive  # noqa: SLF001
    await adapter.aclose()


@pytest.mark.asyncio
async def test_benchmark_service_passes_concurrency_to_adapter_pool() -> None:
    from tool_eval_bench.application.service import BenchmarkService

    service = BenchmarkService(repo=None, reporter=None)
    adapter = service._adapter_for("vllm", "http://localhost:8000/v1", max_concurrency=40)  # noqa: SLF001
    assert isinstance(adapter, OpenAICompatibleAdapter)
    client = adapter._get_client()  # noqa: SLF001
    pool = client._transport._pool  # type: ignore[attr-defined]  # noqa: SLF001
    assert pool._max_connections == 44  # noqa: SLF001
    assert pool._max_keepalive_connections == 40  # noqa: SLF001
    await adapter.aclose()


# ---------------------------------------------------------------------------
# Gap tests: adapters/requests.py and _repair_streamed_tool_args edge cases
# ---------------------------------------------------------------------------


def test_minimal_request_gemini_and_openai_max_completion_tokens() -> None:
    from tool_eval_bench.adapters.requests import minimal_request

    url, payload, headers = minimal_request(
        "https://generativelanguage.googleapis.com",
        "gemini-2.5-flash",
        "goog-key",
        wire_format="gemini",
        max_tokens=8,
        extra_params={"top_p": 0.9},
        headers={"X-Custom": "1"},
    )
    assert url.endswith("/v1beta/models/gemini-2.5-flash:generateContent")
    assert payload["generationConfig"]["maxOutputTokens"] == 8
    assert payload["generationConfig"]["topP"] == 0.9
    assert headers["x-goog-api-key"] == "goog-key"
    assert headers["X-Custom"] == "1"

    oa_url, oa_payload, oa_headers = minimal_request(
        "http://localhost:8000/v1",
        "o3-mini",
        "oa-key",
        wire_format="openai",
        max_tokens=4,
        extra_params={"max_completion_tokens": 32},
    )
    assert oa_url.endswith("/v1/chat/completions")
    assert oa_payload["max_completion_tokens"] == 32
    assert "max_tokens" not in oa_payload
    assert oa_headers["Authorization"] == "Bearer oa-key"


def test_repair_streamed_tool_args_edge_cases() -> None:
    # Trailing unfinished backslash escape inside an unterminated string.
    repaired_bs = _repair_streamed_tool_args('{"path": "C:\\\\dir\\')
    assert json.loads(repaired_bs) == {"path": "C:\\dir\\"}

    # Escaped quote inside an unterminated string stays properly escaped.
    repaired_quote = _repair_streamed_tool_args('{"msg": "say \\"hi')
    assert json.loads(repaired_quote) == {"msg": 'say "hi'}

    # Mismatched closing delimiter cannot be repaired -> returned unchanged.
    assert _repair_streamed_tool_args('{"a": [1}') == '{"a": [1}'

    # Unrepairable incomplete key/value -> returned unchanged.
    assert _repair_streamed_tool_args('{"a": ') == '{"a": '


@pytest.mark.asyncio
async def test_sse_buffer_recovers_solo_dict_after_comma_bracket_or_colon() -> None:
    from tool_eval_bench.adapters.http_retry import SseDataBuffer

    # A truncated frame followed by an unindented standalone object, with no
    # blank line between events, yields the new frame instead of dropping it,
    # including prefixes ending in ``:``, ``[`` or ``,``.
    for broken_prefix in ('{"a": 1,', '{"a": [', '{"a":', '{"items": [1,', '{"a": "x"', "{broken"):
        buf = SseDataBuffer()
        assert buf.push_data(broken_prefix) is None
        recovered = buf.push_data('{"choices": [{"delta": {"content": "ok"}}]}')
        assert recovered == {"choices": [{"delta": {"content": "ok"}}]}

    # Malformed indented buffer before comma also recovers an indented solo dict.
    buf_comma = SseDataBuffer()
    assert buf_comma.push_data('{"a": 1,') is None
    assert buf_comma.push_data('  {"ok": 1}') == {"ok": 1}


def test_sse_buffer_assembles_multiline_json_without_dropping_enclosing_object() -> None:
    from tool_eval_bench.utils.sse import SseDataBuffer

    # Pretty-printed continuations are indented, which keeps them in the frame.
    buf = SseDataBuffer()
    frames = ["{", '  "a": 1,', '  "b":', '    {"c": 2}', "}"]
    results = [buf.push_data(line) for line in frames]
    assert results[:-1] == [None, None, None, None]
    assert results[-1] == {"a": 1, "b": {"c": 2}}

    buf_arr = SseDataBuffer()
    arr_frames = ["{", '  "items": [1,', '    {"c": 2}', "  ]", "}"]
    arr_results = [buf_arr.push_data(line) for line in arr_frames]
    assert arr_results[:-1] == [None, None, None, None]
    assert arr_results[-1] == {"items": [1, {"c": 2}]}


@pytest.mark.parametrize(
    "broken_lines",
    [
        pytest.param(['{"a": 1}}:'], id="unmatched-brace-colon"),
        pytest.param(['{"a": 1], "b": ['], id="mismatched-bracket-array-open"),
        pytest.param(['{"a": 1], "b": [1,'], id="mismatched-bracket-array-comma"),
        pytest.param(['{"a": 1]', '  "b": ['], id="multiline-broken-then-array-open"),
    ],
)
def test_sse_buffer_recovers_indented_solo_dict_after_struct_broken_prefix(
    broken_lines: list[str],
) -> None:
    from tool_eval_bench.utils.sse import FrameStatus, SseDataBuffer

    buf = SseDataBuffer()
    for line in broken_lines:
        assert buf.feed_result(line).status is FrameStatus.PENDING
    # Non-dict indented noise after a broken prefix still stays pending.
    assert buf.feed_result('  "ignored": 1,').status is FrameStatus.PENDING
    # An indented standalone JSON object frame must recover immediately instead of being swallowed.
    recovered = buf.feed_result('  {"choices": [{"delta": {"content": "ok"}}]}')
    assert recovered.status is FrameStatus.PARSED
    assert recovered.payload == {"choices": [{"delta": {"content": "ok"}}]}
    # Buffer is cleanly reset so subsequent normal frames parse directly.
    following = buf.feed_result('{"choices": [{"finish_reason": "stop"}]}')
    assert following.status is FrameStatus.PARSED
    assert following.payload == {"choices": [{"finish_reason": "stop"}]}


@pytest.mark.asyncio
async def test_stream_parallel_calls_sharing_call_id_at_distinct_indices() -> None:
    """Distinct tool-call indices sharing one call_id must not merge into one slot."""
    stream_body = _sse_lines(
        _tool_call_chunk(index=0, call_id="call_1", name="get_weather", arguments='{"city": '),
        _tool_call_chunk(index=1, call_id="call_1", name="calculator", arguments='{"expr": '),
        _tool_call_chunk(index=0, call_id="call_1", arguments='"Paris"}'),
        _tool_call_chunk(index=1, call_id="call_1", arguments='"1+1"}'),
        _finish_chunk("tool_calls"),
    )
    streamed = await _stream(stream_body)
    non_streamed = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Paris"}',
                                },
                            },
                            {
                                "id": "call_1",
                                "function": {"name": "calculator", "arguments": '{"expr": "1+1"}'},
                            },
                        ],
                    },
                }
            ]
        },
        1.0,
    )

    assert (
        [(c.id, c.name, c.arguments) for c in streamed.tool_calls]
        == [(c.id, c.name, c.arguments) for c in non_streamed.tool_calls]
        == [
            ("call_1", "get_weather", {"city": "Paris"}),
            ("call_1", "calculator", {"expr": "1+1"}),
        ]
    )


@pytest.mark.parametrize(
    ("raw", "fallback", "reject_non_finite", "expected"),
    [
        ("", None, False, "{}"),
        ('{"a": 1', None, False, '{"a": 1}'),
        ('{"a": [1}', None, False, '{"a": [1}'),
        ('{"a": [1}', "{}", False, "{}"),
        ("[1, 2", None, False, "[1, 2"),
        ("[1, 2", "{}", False, "{}"),
        ('{"x": NaN}', "{}", True, "{}"),
        ('{"x": NaN}', None, False, '{"x": NaN}'),
        # Pathological nesting must hit the RecursionError guard, not crash the turn.
        pytest.param('{"a": ' + "[" * 100_000, "{}", False, "{}", id="deep-truncated"),
        pytest.param(
            '{"a": ' + "[" * 100_000 + "]" * 100_000 + "}", "{}", False, "{}", id="deep-complete"
        ),
    ],
)
def test_repair_json_object_modes(
    raw: str, fallback: str | None, reject_non_finite: bool, expected: str
) -> None:
    from tool_eval_bench.utils.json_repair import repair_json_object

    assert (
        repair_json_object(raw, fallback=fallback, reject_non_finite=reject_non_finite) == expected
    )


@pytest.mark.asyncio
async def test_openai_stream_retry_closes_first_stream_and_acquires_plus_extra_params_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    # A4.1a: stream retry exits async with before acquire() & second stream;
    # non-stream retry also calls acquire().
    events_log: list[str] = []
    seen_bodies: list[dict] = []

    class _SeqStreamResp:
        def __init__(self, status: int, lines: list[str], body: bytes) -> None:
            self.status_code = status
            self.headers = {"content-type": "text/event-stream"}
            self._lines = lines
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
                raise httpx.HTTPStatusError(
                    "bad",
                    request=req,
                    response=httpx.Response(self.status_code, content=self._body),
                )

        async def aread(self) -> bytes:
            return self._body

        async def aiter_lines(self):
            for line in self._lines:
                yield line

    class _SeqStreamClient:
        def __init__(self) -> None:
            self.calls = 0

        async def post(self, url: str, **kwargs):
            self.calls += 1
            seen_bodies.append(dict(kwargs["json"]))
            if self.calls == 1:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                        }
                    },
                    request=httpx.Request("POST", url),
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "nonstream-ok"}}]},
                request=httpx.Request("POST", url),
            )

        def stream(self, method: str, url: str, **kwargs):
            self.calls += 1
            call_num = self.calls
            seen_bodies.append(dict(kwargs["json"]))
            events_log.append(f"open:{call_num}")

            class _Ctx:
                async def __aenter__(self):
                    if call_num == 1:
                        return _SeqStreamResp(
                            400,
                            [],
                            b'{"error":{"message":"Unsupported parameter: max_tokens; use max_completion_tokens instead"}}',
                        )
                    return _SeqStreamResp(
                        200,
                        ['data: {"choices":[{"delta":{"content":"stream-ok"}}]}', "data: [DONE]"],
                        b"",
                    )

                async def __aexit__(self, *args) -> None:
                    events_log.append(f"close:{call_num}")

            return _Ctx()

        async def aclose(self) -> None:
            return None

    adapter = OpenAICompatibleAdapter()
    seq_client = _SeqStreamClient()
    monkeypatch.setattr(adapter, "_get_client", lambda: seq_client)
    orig_acquire = adapter._rate_limits.acquire  # noqa: SLF001
    acquire_calls = 0

    async def tracked_acquire() -> int:
        nonlocal acquire_calls
        acquire_calls += 1
        events_log.append(f"acquire:{acquire_calls}")
        return await orig_acquire()

    monkeypatch.setattr(adapter._rate_limits, "acquire", tracked_acquire)  # noqa: SLF001

    stream_res = await adapter.chat_completion(
        model="m-stream",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        max_tokens=33,
        stream=True,
    )
    assert stream_res.content == "stream-ok"
    assert events_log == ["acquire:1", "open:1", "close:1", "acquire:2", "open:2", "close:2"]

    # A4.1b: cached endpoint translates extra_params["max_tokens"] too.
    cached_client = _SeqStreamClient()
    cached_client.calls = 1
    monkeypatch.setattr(adapter, "_get_client", lambda: cached_client)
    res_extra = await adapter.chat_completion(
        model="m-stream",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        extra_params={"max_tokens": 99},
    )
    assert res_extra.content == "nonstream-ok"
    assert seen_bodies[-1]["max_completion_tokens"] == 99
    assert "max_tokens" not in seen_bodies[-1]

    # Non-stream retry calls acquire() before retrying max_tokens.
    nonstream_adapter = OpenAICompatibleAdapter()
    ns_client = _SeqStreamClient()
    monkeypatch.setattr(nonstream_adapter, "_get_client", lambda: ns_client)
    ns_acquires = 0
    ns_orig = nonstream_adapter._rate_limits.acquire  # noqa: SLF001

    async def ns_acquire() -> int:
        nonlocal ns_acquires
        ns_acquires += 1
        return await ns_orig()

    monkeypatch.setattr(nonstream_adapter._rate_limits, "acquire", ns_acquire)  # noqa: SLF001
    ns_res = await nonstream_adapter.chat_completion(
        model="m-ns",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
    )
    assert ns_res.content == "nonstream-ok"
    assert ns_acquires == 2

    # A4.3: _parse_response checks completion_stream_error even when choices is non-empty.
    err_with_choices = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
        {
            "choices": [{"message": {"content": "partial"}}],
            "error": {"message": "bad input", "type": "invalid_request_error"},
        },
        1.0,
    )
    assert err_with_choices.transport_error_status == 400
    assert "bad input" in err_with_choices.content

    # A2.2: retries fetch fresh client after aclose() for both OpenAI & SystemOne.
    from tool_eval_bench.adapters import http_retry

    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *a, **k: 0.0)
    attempts = 0
    oa_retry = OpenAICompatibleAdapter(max_retries=1)

    def handler_503(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "recovered"}}]})

    c1 = httpx.AsyncClient(transport=httpx.MockTransport(handler_503))
    c2 = httpx.AsyncClient(transport=httpx.MockTransport(handler_503))
    oa_retry._client = c1  # noqa: SLF001

    def get_client_oa() -> httpx.AsyncClient:
        if oa_retry._client is None or oa_retry._client.is_closed:  # noqa: SLF001
            oa_retry._client = c2  # noqa: SLF001
        return oa_retry._client  # noqa: SLF001

    monkeypatch.setattr(oa_retry, "_get_client", get_client_oa)
    orig_backoff = http_retry._backoff_delay

    def close_on_retry(*args):
        asyncio.get_running_loop().create_task(oa_retry.aclose())
        return orig_backoff(*args)

    monkeypatch.setattr(http_retry, "_backoff_delay", close_on_retry)
    recovered = await oa_retry.chat_completion(
        model="m", messages=[{"role": "user", "content": "hi"}], base_url="http://localhost:8000"
    )
    assert recovered.content == "recovered"
    await oa_retry.aclose()

    sys_attempts = 0

    def sys_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sys_attempts
        sys_attempts += 1
        if sys_attempts == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(
            200, json={"answers": {"go": {"noul": 0.8}}, "usage": {"input_tokens": 5}}
        )

    sys_adapter = SystemOneAdapter(max_retries=1)
    s1 = httpx.AsyncClient(transport=httpx.MockTransport(sys_handler))
    s2 = httpx.AsyncClient(transport=httpx.MockTransport(sys_handler))
    sys_adapter._client = s1  # noqa: SLF001

    def get_client_sys() -> httpx.AsyncClient:
        if sys_adapter._client is None or sys_adapter._client.is_closed:  # noqa: SLF001
            sys_adapter._client = s2  # noqa: SLF001
        return sys_adapter._client  # noqa: SLF001

    monkeypatch.setattr(sys_adapter, "_get_client", get_client_sys)
    monkeypatch.setattr(
        http_retry,
        "_backoff_delay",
        lambda *a: (asyncio.get_running_loop().create_task(sys_adapter.aclose()), 0.0)[1],
    )
    dec_res = await sys_adapter.decide(
        model="m",
        state="ready",
        questions={"go": YesNoQuestion(instructions="Proceed?")},
        base_url="http://localhost:8000",
    )
    assert dec_res.answers["go"].probability_yes == pytest.approx(0.8)  # type: ignore[union-attr]
    await sys_adapter.aclose()


@pytest.mark.asyncio
async def test_openai_stream_tool_call_edge_cases_a44() -> None:
    # A4.4a + A4.4b: out-of-order index with known numeric id routes to original slot without dup.
    body_known_id = _sse_lines(
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": 101,
                                    "function": {"name": "get_weather", "arguments": '{"city":'},
                                }
                            ]
                        }
                    }
                ]
            }
        ),
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": 101, "function": {"arguments": '"Paris"}'}}
                            ]
                        }
                    }
                ]
            }
        ),
        _finish_chunk("tool_calls"),
    )
    res_known = await _stream(body_known_id)
    assert len(res_known.tool_calls) == 1
    assert res_known.tool_calls[0].id == "101"
    assert res_known.tool_calls[0].arguments == {"city": "Paris"}

    # A4.4c + A4.4d: synthetic tool_call_1 splits when explicit id+name arrive; missing name -> unknown_tool.
    body_split_and_default = _sse_lines(
        _tool_call_chunk(index=0, call_id=None, name="", arguments='{"a": 1}'),
        _tool_call_chunk(index=0, call_id="c2", name="second_fn", arguments='{"b": 2}'),
        _finish_chunk("tool_calls"),
    )
    res_split = await _stream(body_split_and_default)
    assert [(c.id, c.name, c.arguments) for c in res_split.tool_calls] == [
        ("tool_call_1", "unknown_tool", {"a": 1}),
        ("c2", "second_fn", {"b": 2}),
    ]

    # A4.4e: abruptly truncated stream (finish_reason=None and no [DONE]) skips repair.
    abrupt_body = _sse_lines(
        _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city": "Par'),
        done=False,
    )
    res_abrupt = await _stream(abrupt_body)
    assert res_abrupt.finish_reason is None
    assert res_abrupt.tool_calls[0].arguments_str == '{"city": "Par'
    assert res_abrupt.tool_calls[0].arguments == {}


# ---------------------------------------------------------------------------
# Malformed & non-JSON HTTP/SSE handling across adapters
# ---------------------------------------------------------------------------

_MALFORMED_STREAMS = [
    (
        OpenAICompatibleAdapter,
        "http://x:8000",
        b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n',
        b"data: [DONE]\n\n",
    ),
    (
        AnthropicAdapter,
        "https://opencode.ai/zen/go/v1/messages",
        b"event: content_block_delta\n"
        b'data: {"type": "content_block_delta", "index": 0,'
        b' "delta": {"type": "text_delta", "text": "hi"}}\n\n',
        b'event: message_stop\ndata: {"type": "message_stop"}\n\n',
    ),
    (
        GeminiAdapter,
        "https://generativelanguage.googleapis.com/v1beta",
        b'data: {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}\n\n',
        b'data: {"candidates": []}\n\n',
    ),
]

_MALFORMED_JSON_BODIES = [
    (OpenAICompatibleAdapter, "http://x:8000", {"choices": [{"message": {"content": "hi"}}]}),
    (
        AnthropicAdapter,
        "https://opencode.ai/zen/go/v1/messages",
        {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"},
    ),
    (
        GeminiAdapter,
        "https://generativelanguage.googleapis.com/v1beta",
        {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]},
    ),
]


async def _raw_chat(
    adapter_type: type[BackendAdapter],
    base_url: str,
    *,
    content: bytes | None = None,
    text: str | None = None,
    json_body: object = None,
    headers: dict[str, str] | None = None,
    stream: bool = False,
) -> ChatCompletionResult:
    def respond(request: httpx.Request) -> httpx.Response:
        if json_body is not None:
            return httpx.Response(200, json=json_body, headers=headers)
        if text is not None:
            return httpx.Response(200, text=text, headers=headers)
        return httpx.Response(200, content=content or b"", headers=headers)

    adapter: Any = adapter_type()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    result: ChatCompletionResult = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url=base_url,
        api_key="k",
        stream=stream,
    )
    await adapter.aclose()
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize(("adapter_type", "base_url", "body"), _MALFORMED_JSON_BODIES)
async def test_non_json_and_non_object_bodies_are_flagged_malformed(
    adapter_type: type[BackendAdapter], base_url: str, body: dict[str, Any]
) -> None:
    html = await _raw_chat(adapter_type, base_url, text="<html>proxy</html>", stream=False)
    assert html.content == "[malformed response]" and html.malformed is True
    assert html.transport_error_status is None

    for ctype in ("application/json", "text/event-stream"):
        for stream in (True, False):
            non_obj = await _raw_chat(
                adapter_type,
                base_url,
                content=b'"hi"',
                headers={"content-type": ctype},
                stream=stream,
            )
            assert non_obj.content == "[malformed response]" and non_obj.malformed is True

    for indent in (None, 2):
        whole_json = await _raw_chat(
            adapter_type,
            base_url,
            content=json.dumps(body, indent=indent).encode(),
            headers={"content-type": "text/event-stream"},
            stream=True,
        )
        assert whole_json.content == "hi" and whole_json.malformed is False

    oversized = await _raw_chat(
        adapter_type,
        base_url,
        content=json.dumps({**body, "padding": "x" * MAX_PRE_EVENT_CHARS}, indent=2).encode(),
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    assert oversized.content == "[malformed response]" and oversized.malformed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("adapter_type", "base_url", "sse", "empty"), _MALFORMED_STREAMS)
async def test_streamed_sse_malformed_and_valid_edge_cases(
    adapter_type: type[BackendAdapter], base_url: str, sse: bytes, empty: bytes
) -> None:
    for ctype in ("text/html", "text/event-stream"):
        bad = await _raw_chat(
            adapter_type,
            base_url,
            content=b"<html>\n<body>proxy</body>\n</html>",
            headers={"content-type": ctype},
            stream=True,
        )
        assert bad.content == "[malformed response]" and bad.malformed is True

    for hdrs in (None, {"content-type": "text/plain"}):
        ok_plain = await _raw_chat(adapter_type, base_url, content=sse, headers=hdrs, stream=True)
        assert ok_plain.content == "hi" and ok_plain.malformed is False

    ok_empty = await _raw_chat(
        adapter_type,
        base_url,
        content=empty,
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    assert ok_empty.content == "" and ok_empty.malformed is False

    for empty_body in (b"", b"\n\n", b": keep-alive\n\n: keep-alive\n\n"):
        flagged = await _raw_chat(
            adapter_type,
            base_url,
            content=empty_body,
            headers={"content-type": "text/event-stream"},
            stream=True,
        )
        assert flagged.content == "[malformed response]" and flagged.malformed is True

    for junk_chars in (20, MAX_PRE_EVENT_CHARS + 1):
        junk = b"x" * junk_chars + b"\n"
        res_junk = await _raw_chat(
            adapter_type,
            base_url,
            content=junk + sse,
            headers={"content-type": "text/event-stream"},
            stream=True,
        )
        assert res_junk.content == "hi" and res_junk.malformed is False


def test_pre_event_lines_stop_at_the_limit() -> None:
    lines = PreEventLines(limit=10)
    lines.add("123456789")
    assert not lines.overflowed and lines.json() == 123456789
    lines.add("")
    assert lines.overflowed and lines.json() is None


@pytest.mark.asyncio
async def test_gemini_json_array_chunks_merge_and_report_errors() -> None:
    chunks = [
        {"candidates": [{"content": {"parts": [{"text": "h"}]}}]},
        {
            "candidates": [
                {
                    "content": {"parts": [{"functionCall": {"name": "f", "args": {"x": 1}}}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
        },
        {"candidates": [{"content": {"parts": [{"text": "i"}]}}]},
    ]
    for ctype in ("application/json", "text/event-stream"):
        for stream in (True, False):
            res = await _raw_chat(
                GeminiAdapter,
                "https://generativelanguage.googleapis.com/v1beta",
                content=json.dumps(chunks).encode(),
                headers={"content-type": ctype},
                stream=stream,
            )
            assert res.malformed is False and res.content == "hi"
            assert [(c.name, json.loads(c.arguments_str)) for c in res.tool_calls] == [
                ("f", {"x": 1})
            ]
            assert (res.prompt_tokens, res.completion_tokens) == (3, 2)
            assert res.finish_reason == "stop"

    err_res = await _raw_chat(
        GeminiAdapter,
        "https://generativelanguage.googleapis.com/v1beta",
        json_body=[chunks[0], {"error": {"code": 503, "message": "overloaded"}}],
        stream=True,
    )
    assert err_res.transport_error_status == 503
    assert err_res.content == "[server error 503] overloaded"


# ---------------------------------------------------------------------------
# Retry / backoff behaviour on transient HTTP failures & timeouts
# ---------------------------------------------------------------------------


def test_retry_after_and_backoff_bounds() -> None:
    from tool_eval_bench.adapters.http_retry import _backoff_delay, _retry_after_seconds

    valid = httpx.Response(429, headers={"Retry-After": "1.5"})
    assert _retry_after_seconds(valid) == 1.5 and _backoff_delay(0, valid) == 1.5
    for bad in ("-1", "9999", "abc"):
        r = httpx.Response(429, headers={"Retry-After": bad})
        assert _retry_after_seconds(r) is None and 0.0 <= _backoff_delay(0, r) <= 0.5
    assert 0.0 <= _backoff_delay(0) <= 0.5
    assert 0.0 <= _backoff_delay(1) <= 1.0
    assert 0.0 <= _backoff_delay(20) <= 8.0


@pytest.mark.asyncio
async def test_transient_retry_rate_limit_client_error_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from conftest import disable_rate_limit_pacing

    monkeypatch.setattr("tool_eval_bench.adapters.http_retry._backoff_delay", lambda *a, **k: 0.0)
    monkeypatch.setattr(
        "tool_eval_bench.adapters.http_retry._rate_limit_delay", lambda *a, **k: 0.0
    )

    attempts_503 = {"n": 0}

    def retry_then_ok(_req: httpx.Request) -> httpx.Response:
        attempts_503["n"] += 1
        if attempts_503["n"] < 3:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "hi", "role": "assistant"}}]}
        )

    a1 = OpenAICompatibleAdapter()
    a1._client = httpx.AsyncClient(transport=httpx.MockTransport(retry_then_ok))
    assert (
        await a1.chat_completion(model="m", messages=[], base_url="http://x", tools=None)
    ).content == "hi"
    assert attempts_503["n"] == 3
    await a1.aclose()

    attempts_fail = {"n": 0}

    def always_503(_req: httpx.Request) -> httpx.Response:
        attempts_fail["n"] += 1
        return httpx.Response(503, text="overloaded")

    a2 = OpenAICompatibleAdapter()
    a2._client = httpx.AsyncClient(transport=httpx.MockTransport(always_503))
    with pytest.raises(httpx.HTTPStatusError):
        await a2.chat_completion(model="m", messages=[], base_url="http://x", tools=None)
    assert attempts_fail["n"] == 3
    await a2.aclose()

    a3 = OpenAICompatibleAdapter()
    a3._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(429, text="slow down"))
    )
    disable_rate_limit_pacing(a3)
    with pytest.raises(httpx.HTTPStatusError):
        await a3.chat_completion(model="m", messages=[], base_url="http://x", tools=None)
    await a3.aclose()

    a4 = OpenAICompatibleAdapter()
    a4._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(422, text="bad"))
    )
    assert (
        "[server error 422]"
        in (
            await a4.chat_completion(model="m", messages=[], base_url="http://x", tools=None)
        ).content
    )
    await a4.aclose()

    attempts_to = {"n": 0}

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        attempts_to["n"] += 1
        raise httpx.ReadTimeout("too slow", request=request)

    a5 = OpenAICompatibleAdapter()
    a5._client = httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(httpx.ReadTimeout):
        await a5.chat_completion(model="m", messages=[], base_url="http://x", tools=None)
    assert attempts_to["n"] == 1
    await a5.aclose()


# ---------------------------------------------------------------------------
# User request headers, per-conversation session IDs, & --provider env resolution
# ---------------------------------------------------------------------------


def test_header_parsing_merging_and_factory_options() -> None:
    from tool_eval_bench.adapters.factory import build_adapter
    from tool_eval_bench.adapters.requests import minimal_request
    from tool_eval_bench.cli.helpers import adapter_options
    from tool_eval_bench.cli.model_probe import _models_request
    from tool_eval_bench.utils.headers import (
        USER_AGENT,
        attach_session_id,
        merge_headers,
        parse_header_env,
        parse_header_pair,
        parse_header_pairs,
    )

    for raw, exp in (
        ("User-Agent=my-agent/1.0", ("User-Agent", "my-agent/1.0")),
        ("X-Trace: abc=def", ("X-Trace", "abc=def")),
        ("  X-Pad =  padded  ", ("X-Pad", "padded")),
        ("X-Empty=", ("X-Empty", "")),
    ):
        assert parse_header_pair(raw) == exp
    for bad in ("no-separator", "=value", "Bad Name=1", ": x"):
        with pytest.raises(ValueError):
            parse_header_pair(bad)

    assert (
        parse_header_pairs(["A=1", "B=2", "A=3"]) == {"A": "3", "B": "2"}
        and parse_header_pairs(None) == {}
    )
    assert parse_header_pairs(["User-Agent=a", "X=1", "user-agent=b"]) == {
        "X": "1",
        "user-agent": "b",
    }
    assert parse_header_env("A=1; B: two ;") == {"A": "1", "B": "two"}
    assert parse_header_env(None) == parse_header_env("   ") == {}
    assert merge_headers(
        {"User-Agent": "default", "Authorization": "Bearer k", "X-Keep": "1"},
        None,
        {"user-agent": "mine", "AUTHORIZATION": "Bearer other"},
    ) == {"X-Keep": "1", "user-agent": "mine", "AUTHORIZATION": "Bearer other"}
    assert attach_session_id({"X-S": "stale"}, "x-s", "conv") == {"x-s": "conv"}
    assert attach_session_id({"A": "1"}, None) == {"A": "1"}
    assert attach_session_id({"A": "1"}, "x-s", "conv") == {"A": "1", "x-s": "conv"}
    minted = attach_session_id({}, "x-s")["x-s"]
    assert len(minted) == 32 and attach_session_id({}, "x-s")["x-s"] != minted

    ad = build_adapter("http://x/v1", default_headers={"A": "1"}, session_header="x-s")
    assert isinstance(ad, OpenAICompatibleAdapter)
    assert ad._request_headers({}, "conv") == {"User-Agent": USER_AGENT, "A": "1", "x-s": "conv"}  # noqa: SLF001

    class _Args:
        format = "anthropic"
        _request_headers = {"A": "1"}
        _session_header = "x-s"

    assert adapter_options(_Args()) == {
        "wire_format": "anthropic",
        "default_headers": {"A": "1"},
        "session_header": "x-s",
    }
    assert adapter_options(object()) == {
        "wire_format": None,
        "default_headers": None,
        "session_header": None,
    }

    _, _, h1 = minimal_request(
        "http://x", "m", "k", headers={"Authorization": "Bearer other", "X-A": "1"}
    )
    assert (h1["Authorization"], h1["X-A"], h1["User-Agent"]) == ("Bearer other", "1", USER_AGENT)
    _, _, h2 = minimal_request(
        "http://x", "m", "k", headers={"authorization": "Bearer other", "user-agent": "me"}
    )
    assert sorted(k for k in h2 if k.lower() in ("authorization", "user-agent")) == [
        "authorization",
        "user-agent",
    ]
    assert (h2["authorization"], h2["user-agent"]) == ("Bearer other", "me")
    _, mh = _models_request("http://x", "k", "openai", {"authorization": "Bearer o"})
    assert {k: v for k, v in mh.items() if k.lower() == "authorization"} == {
        "authorization": "Bearer o"
    }


@pytest.mark.asyncio
async def test_adapters_send_user_headers_case_insensitive_overrides_and_session_ids() -> None:
    from scenario_replay import ScriptedAdapter

    from tool_eval_bench.evals.scenarios import SCENARIOS
    from tool_eval_bench.runner.orchestrator import run_scenario
    from tool_eval_bench.utils.headers import USER_AGENT

    oai_ok = {"choices": [{"message": {"content": "ok"}}]}
    gem_ok = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
    ant_ok = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

    async def cap(ad: BackendAdapter, resp: dict[str, Any], **kw: Any) -> httpx.Request:
        seen: list[httpx.Request] = []
        ad._client = httpx.AsyncClient(  # type: ignore[attr-defined]  # noqa: SLF001
            transport=httpx.MockTransport(
                lambda req: (seen.append(req), httpx.Response(200, json=resp))[1]
            )
        )
        await ad.chat_completion(
            model="m", messages=[{"role": "user", "content": "hi"}], api_key="k", **kw
        )
        await ad.aclose()
        return seen[0]

    for cls, resp, url in (
        (OpenAICompatibleAdapter, oai_ok, "http://x/v1"),
        (GeminiAdapter, gem_ok, "https://generativelanguage.googleapis.com"),
        (AnthropicAdapter, ant_ok, "https://opencode.ai/zen/go/v1/messages"),
    ):
        r = await cap(
            cls(
                default_headers={"X-Extra": "1", "User-Agent": "mine/2"},
                session_header="x-opencode-session",
            ),
            resp,
            base_url=url,
            conversation_id="conv-1",
        )
        assert (r.headers["x-extra"], r.headers["x-opencode-session"], r.headers["user-agent"]) == (
            "1",
            "conv-1",
            "mine/2",
        )

    assert (await cap(OpenAICompatibleAdapter(), oai_ok, base_url="http://x/v1")).headers[
        "user-agent"
    ] == USER_AGENT
    assert (
        "x-opencode-session"
        not in (
            await cap(
                OpenAICompatibleAdapter(), oai_ok, base_url="http://x/v1", conversation_id="c"
            )
        ).headers
    )

    s_ad = OpenAICompatibleAdapter(session_header="x-s")
    s1 = (await cap(s_ad, oai_ok, base_url="http://x/v1")).headers["x-s"]
    s2 = (await cap(s_ad, oai_ok, base_url="http://x/v1")).headers["x-s"]
    assert s1 != s2

    for cls, resp, url in (
        (OpenAICompatibleAdapter, oai_ok, "http://x/v1"),
        (AnthropicAdapter, ant_ok, "https://api.anthropic.com"),
    ):
        for hdr in ("user-agent", "authorization"):
            r_ovr = await cap(cls(default_headers={hdr: "from-user"}), resp, base_url=url)
            assert r_ovr.headers.get_list(hdr) == ["from-user"]

    r_ant = await cap(
        AnthropicAdapter(default_headers={"anthropic-version": "2099-01-01"}),
        ant_ok,
        base_url="https://api.anthropic.com",
    )
    assert r_ant.headers["anthropic-version"] == "2099-01-01"

    r_body = await cap(
        OpenAICompatibleAdapter(default_headers={"X-A": "1"}, session_header="x-s"),
        oai_ok,
        base_url="http://x/v1",
        conversation_id="c",
    )
    body = json.loads(r_body.content)
    assert "X-A" not in body and "x-s" not in body

    tc01 = next(s for s in SCENARIOS if s.id == "TC-01")
    seen_cids: list[str | None] = []
    for run_idx in range(2):
        scripted = ScriptedAdapter(
            [ChatCompletionResult(content="", tool_calls=[], raw_response={})],
            fallback=ChatCompletionResult(content="done", raw_response={}),
        )
        await run_scenario(
            scripted,
            model="m",
            base_url="http://x",
            api_key=None,
            scenario=tc01,
            max_turns=3 if run_idx == 0 else 1,
        )
        cids = [req.get("conversation_id") for req in scripted.requests]
        assert (
            cids and all(isinstance(c, str) and len(c) == 32 for c in cids) and len(set(cids)) == 1
        )
        seen_cids.append(cids[0])
    assert seen_cids[0] != seen_cids[1]


def test_provider_env_resolution_and_cli_probe_header_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from tool_eval_bench.cli import dispatch, helpers, model_probe
    from tool_eval_bench.cli.provider_env import provider_env_prefix, resolve_provider

    assert resolve_provider(None, {"TOOL_EVAL_GEMINI_BASE_URL": "x"}) is None
    assert resolve_provider("", {"TOOL_EVAL_GEMINI_BASE_URL": "x"}) is None

    gem = resolve_provider(
        "Gemini",
        {
            "TOOL_EVAL_GEMINI_BASE_URL": "https://generativelanguage.googleapis.com ",
            "TOOL_EVAL_GEMINI_API_KEY": "k",
            "TOOL_EVAL_GEMINI_MODEL": "gemini-2.5-pro",
            "TOOL_EVAL_BASE_URL": "http://localhost:8000",
            "TOOL_EVAL_API_KEY": "other",
        },
    )
    assert gem is not None and (gem.base_url, gem.api_key, gem.model, gem.backend_label) == (
        "https://generativelanguage.googleapis.com",
        "k",
        "gemini-2.5-pro",
        "gemini",
    )

    cust = resolve_provider("vllm-a", {"TOOL_EVAL_VLLM_A_BASE_URL": "http://a:8000"})
    assert cust is not None and (cust.base_url, cust.api_key, cust.model, cust.backend_label) == (
        "http://a:8000",
        None,
        None,
        None,
    )

    oai = resolve_provider(
        "openai",
        {
            "TOOL_EVAL_OPENAI_BASE_URL": "https://api.openai.com",
            "TOOL_EVAL_OPENAI_API_KEY": "   ",
            "TOOL_EVAL_OPENAI_MODEL": "",
        },
    )
    assert oai is not None and oai.api_key is None and oai.model is None
    with pytest.raises(ValueError, match="TOOL_EVAL_ANTHROPIC_BASE_URL is not set"):
        resolve_provider("anthropic", {"TOOL_EVAL_ANTHROPIC_API_KEY": "k"})

    for name, prefix in (
        ("gemini", "TOOL_EVAL_GEMINI_"),
        ("llama.cpp", "TOOL_EVAL_LLAMA_CPP_"),
        ("vllm-b2", "TOOL_EVAL_VLLM_B2_"),
    ):
        assert provider_env_prefix(name) == prefix
    for bad in ("1abc", "a b", "", "x/y", "-lead"):
        with pytest.raises(ValueError, match="Invalid provider name"):
            provider_env_prefix(bad)

    zen = resolve_provider(
        "zen",
        {
            "TOOL_EVAL_ZEN_BASE_URL": "https://opencode.ai/zen/go/v1/messages",
            "TOOL_EVAL_ZEN_HEADERS": "User-Agent=my-agent/1.0; X-Trace: abc",
            "TOOL_EVAL_ZEN_SESSION_HEADER": "x-opencode-session",
        },
    )
    assert (
        zen is not None
        and zen.headers == {"User-Agent": "my-agent/1.0", "X-Trace": "abc"}
        and zen.session_header == "x-opencode-session"
    )

    def probe_cli(*argv: str) -> dict[str, object]:
        seen: dict[str, object] = {}
        monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
        monkeypatch.setattr(
            model_probe,
            "_probe_server",
            lambda c, base_url, api_key, display_url=None, headless=False, wire_format="openai", headers=None: (
                seen.update({"base_url": base_url, "api_key": api_key, "headers": headers})
            ),
        )
        monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "--probe", *argv])
        dispatch.main()
        return seen

    with monkeypatch.context() as mp:
        mp.setenv("TOOL_EVAL_BASE_URL", "http://generic:8000")
        mp.setenv("TOOL_EVAL_API_KEY", "generic-key")
        mp.setenv("TOOL_EVAL_OPENAI_BASE_URL", "https://api.openai.com")
        mp.setenv("TOOL_EVAL_OPENAI_API_KEY", "openai-key")
        s1 = probe_cli("--provider", "openai")
        assert (s1["base_url"], s1["api_key"]) == ("https://api.openai.com", "openai-key")

    with monkeypatch.context() as mp:
        mp.setenv("TOOL_EVAL_PROVIDER", "anthropic")
        mp.setenv("TOOL_EVAL_ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
        mp.setenv("TOOL_EVAL_ANTHROPIC_API_KEY", "anthropic-key")
        s2 = probe_cli("--api-key", "flag-key")
        assert (s2["base_url"], s2["api_key"]) == ("https://api.anthropic.com/v1", "flag-key")

    with monkeypatch.context() as mp:
        mp.setenv("TOOL_EVAL_API_KEY", "generic-key")
        mp.setenv("TOOL_EVAL_LOCAL_BASE_URL", "http://gpu-box:8080")
        s3 = probe_cli("--provider", "local")
        assert (s3["base_url"], s3["api_key"]) == ("http://gpu-box:8080", None)

    monkeypatch.delenv("TOOL_EVAL_NOPE_BASE_URL", raising=False)
    monkeypatch.setattr(helpers, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "--probe", "--provider", "nope"])
    with pytest.raises(SystemExit) as e_nope:
        dispatch.main()
    assert e_nope.value.code == 2

    with monkeypatch.context() as mp:
        mp.setenv("TOOL_EVAL_ZEN_BASE_URL", "https://opencode.ai/zen/go/v1/messages")
        mp.setenv("TOOL_EVAL_ZEN_HEADERS", "User-Agent=env-agent;X-Env=1")
        mp.setenv("TOOL_EVAL_ZEN_SESSION_HEADER", "x-opencode-session")
        s4 = probe_cli("--provider", "zen", "--header", "User-Agent=flag-agent")
        hdrs4 = s4["headers"]
        assert (
            isinstance(hdrs4, dict)
            and hdrs4["User-Agent"] == "flag-agent"
            and hdrs4["X-Env"] == "1"
            and len(hdrs4["x-opencode-session"]) == 32
        )

    with monkeypatch.context() as mp:
        mp.setenv("TOOL_EVAL_ZEN_BASE_URL", "https://opencode.ai/zen/go/v1/messages")
        mp.setenv("TOOL_EVAL_ZEN_HEADERS", "User-Agent=env-agent")
        mp.delenv("TOOL_EVAL_ZEN_SESSION_HEADER", raising=False)
        assert probe_cli("--provider", "zen", "--header", "user-agent=flag-agent")["headers"] == {
            "user-agent": "flag-agent"
        }

    with monkeypatch.context() as mp:
        mp.setenv("TOOL_EVAL_BASE_URL", "http://gpu-box:8080")
        mp.setenv("TOOL_EVAL_HEADERS", "X-Generic=yes")
        mp.delenv("TOOL_EVAL_SESSION_HEADER", raising=False)
        s5 = probe_cli("--session-header", "x-session")
        assert (
            isinstance(s5["headers"], dict)
            and s5["headers"]["X-Generic"] == "yes"
            and "x-session" in s5["headers"]
        )

    monkeypatch.setenv("TOOL_EVAL_BASE_URL", "http://gpu-box:8080")
    monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "--probe", "--header", "no-separator"])
    with pytest.raises(SystemExit) as e_hdr:
        dispatch.main()
    assert e_hdr.value.code == 2


# ---------------------------------------------------------------------------
# Cached and reasoning token extraction across adapters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_cached_and_reasoning_tokens_stream_and_non_stream() -> None:
    default_res = ChatCompletionResult(content="ok")
    assert default_res.cached_tokens is None and default_res.reasoning_tokens is None

    # Non-stream: prompt_tokens_details.cached_tokens + completion_tokens_details.reasoning_tokens
    r_full = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
        {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 96},
                "prompt_cache_hit_tokens": 12,
                "completion_tokens_details": {"reasoning_tokens": 18},
            },
        },
        5.0,
    )
    assert (r_full.cached_tokens, r_full.reasoning_tokens) == (96, 18)

    # Non-stream: prompt_cache_hit_tokens fallback + zero cached_tokens preserved
    r_fallback = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
        {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": None},
                "prompt_cache_hit_tokens": 0,
            },
        },
        5.0,
    )
    assert (r_fallback.cached_tokens, r_fallback.reasoning_tokens) == (0, None)

    # Non-stream: bool and non-int values ignored cleanly
    for bad_cached, bad_reason in (
        (True, False),
        ("96", 18.5),
        (-1, {"n": 3}),
    ):
        r_bad = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens_details": {"cached_tokens": bad_cached},
                    "prompt_cache_hit_tokens": bad_cached,
                    "completion_tokens_details": {"reasoning_tokens": bad_reason},
                },
            },
            1.0,
        )
        assert r_bad.cached_tokens is None and r_bad.reasoning_tokens is None

    # Stream: split usage chunks merge cleanly + prompt_cache_hit_tokens fallback
    r_stream = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"content": "hi"}}]}),
            json.dumps(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 80,
                        "prompt_tokens_details": {"cached_tokens": 64},
                    },
                }
            ),
            json.dumps(
                {
                    "choices": [],
                    "usage": {
                        "completion_tokens": 12,
                        "completion_tokens_details": {"reasoning_tokens": 7},
                    },
                }
            ),
        )
    )
    assert (
        r_stream.prompt_tokens,
        r_stream.completion_tokens,
        r_stream.cached_tokens,
        r_stream.reasoning_tokens,
    ) == (80, 12, 64, 7)

    r_stream_bad = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"content": "hi"}}]}),
            json.dumps(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens_details": "bad",
                        "prompt_cache_hit_tokens": True,
                        "completion_tokens_details": {"reasoning_tokens": "5"},
                    },
                }
            ),
        )
    )
    assert r_stream_bad.cached_tokens is None and r_stream_bad.reasoning_tokens is None


@pytest.mark.asyncio
async def test_gemini_and_anthropic_cached_and_reasoning_tokens() -> None:
    gem_ns = GeminiAdapter._parse_response(  # noqa: SLF001
        {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 11,
                "cachedContentTokenCount": 64,
            },
        },
        1.0,
    )
    assert (gem_ns.cached_tokens, gem_ns.reasoning_tokens) == (64, 11)

    gem_stream = await _raw_chat(
        GeminiAdapter,
        "https://generativelanguage.googleapis.com/v1beta",
        content=(
            b'data: {"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}\n\n'
            b'data: {"usageMetadata":{"promptTokenCount":90,"candidatesTokenCount":2,"thoughtsTokenCount":9,"cachedContentTokenCount":48}}\n\n'
            b"data: [DONE]\n\n"
        ),
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    assert (gem_stream.cached_tokens, gem_stream.reasoning_tokens) == (48, 9)

    gem_bad = GeminiAdapter._parse_response(  # noqa: SLF001
        {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"cachedContentTokenCount": True, "thoughtsTokenCount": "7"},
        },
        1.0,
    )
    assert gem_bad.cached_tokens is None and gem_bad.reasoning_tokens is None

    ant_ns = AnthropicAdapter._parse_response(  # noqa: SLF001
        {
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 50, "output_tokens": 4, "cache_read_input_tokens": 32},
        },
        1.0,
    )
    assert ant_ns.prompt_tokens == 82
    assert ant_ns.cached_tokens == 32 and ant_ns.reasoning_tokens is None

    ant_stream = await _raw_chat(
        AnthropicAdapter,
        "https://api.anthropic.com",
        content=(
            b'data: {"type":"message_start","message":{"usage":{"input_tokens":50,"cache_read_input_tokens":40}}}\n\n'
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":0,"cache_read_input_tokens":0,"output_tokens":3}}\n\n'
            b'data: {"type":"message_stop"}\n\n'
        ),
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    assert ant_stream.prompt_tokens == 90 and ant_stream.completion_tokens == 3
    assert ant_stream.cached_tokens == 40 and ant_stream.reasoning_tokens is None

    ant_bad = AnthropicAdapter._parse_response(  # noqa: SLF001
        {
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": False},
        },
        1.0,
    )
    assert ant_bad.prompt_tokens == 5 and ant_bad.cached_tokens is None


@pytest.mark.parametrize(
    ("effort", "target", "backend", "base_url", "expected"),
    [
        (
            "off",
            "auto",
            "vllm",
            "http://localhost:8000/v1",
            {"chat_template_kwargs": {"enable_thinking": False}},
        ),
        (
            "none",
            "auto",
            "vllm",
            "http://localhost:8000/v1",
            {"chat_template_kwargs": {"enable_thinking": False}},
        ),
        ("high", "auto", "vllm", "http://localhost:8000/v1", {"reasoning_effort": "high"}),
        ("off", "top-level", "vllm", "http://localhost:8000/v1", {"reasoning_effort": "none"}),
        ("max", "top-level", "vllm", "http://localhost:8000/v1", {"reasoning_effort": "max"}),
        (
            "off",
            "chat-template",
            "vllm",
            "http://localhost:8000/v1",
            {"chat_template_kwargs": {"reasoning_effort": "off"}},
        ),
        (
            "high",
            "chat-template",
            "vllm",
            "http://localhost:8000/v1",
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
        ),
        ("off", "auto", "openai", "https://api.openai.com/v1", {"reasoning_effort": "none"}),
        ("xhigh", "auto", "openai", "https://api.openai.com/v1", {"reasoning_effort": "xhigh"}),
        ("off", "auto", "litellm", "http://litellm:4000/v1", {"reasoning_effort": "none"}),
        ("max", "auto", "litellm", "http://litellm:4000/v1", {"reasoning_effort": "max"}),
    ],
)
def test_openai_effort_extra_params_mapping(
    effort: str,
    target: str,
    backend: str,
    base_url: str,
    expected: dict[str, Any],
) -> None:
    from tool_eval_bench.domain.effort import effort_extra_params

    assert (
        effort_extra_params(
            effort,
            wire_format="openai",
            backend=backend,
            base_url=base_url,
            effort_target=target,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"effort": "max", "backend": "openai", "base_url": "https://api.openai.com/v1"},
            "not supported on hosted OpenAI",
        ),
        (
            {
                "effort": "high",
                "backend": "openai",
                "base_url": "https://api.openai.com/v1",
                "effort_target": "chat-template",
            },
            "chat-template",
        ),
        (
            {
                "effort": "high",
                "backend": "litellm",
                "base_url": "http://litellm:4000/v1",
                "effort_target": "chat-template",
            },
            "chat-template",
        ),
        (
            {
                "effort": "high",
                "wire_format": "gemini",
                "model": "gemini-3-flash",
                "effort_target": "top-level",
            },
            "only supported on OpenAI-compatible",
        ),
        (
            {
                "effort": "high",
                "wire_format": "anthropic",
                "effort_target": "chat-template",
            },
            "only supported on OpenAI-compatible",
        ),
    ],
)
def test_effort_extra_params_rejects_invalid_combinations(
    kwargs: dict[str, Any], match: str
) -> None:
    from tool_eval_bench.domain.effort import effort_extra_params

    with pytest.raises(ValueError, match=match):
        effort_extra_params(**kwargs)


@pytest.mark.asyncio
async def test_openai_adapter_normalizes_raw_off_effort_without_mutating_caller() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    caller_extra: dict[str, Any] = {"reasoning_effort": "off"}
    try:
        await adapter.chat_completion(
            model="local-m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000/v1",
            extra_params=caller_extra,
        )
        await adapter.chat_completion(
            model="gpt-5",
            messages=[{"role": "user", "content": "hi"}],
            base_url="https://api.openai.com/v1",
            extra_params=caller_extra,
        )
    finally:
        await adapter.aclose()

    assert caller_extra == {"reasoning_effort": "off"}
    assert "reasoning_effort" not in seen[0]
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[1]["reasoning_effort"] == "none"


def test_probe_strips_output_token_ceilings_and_cell_preflight(monkeypatch) -> None:
    from io import StringIO

    from rich.console import Console

    from tool_eval_bench.cli import probe as probe_mod

    sent_payloads: list[dict[str, Any]] = []

    def make_client_factory(status_code: int, body: dict[str, Any] | str):
        class _FakeClient:
            def __init__(self, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: Any) -> None:
                pass

            async def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]):
                sent_payloads.append(dict(json))
                if isinstance(body, str):
                    return httpx.Response(
                        status_code, text=body, headers={"Content-Type": "text/plain"}
                    )
                return httpx.Response(status_code, json=body)

        return _FakeClient

    console = Console(file=StringIO(), no_color=True)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        make_client_factory(200, {"choices": [{"message": {"content": "hi"}}]}),
    )
    # N8: preflight_model_check strips max_tokens/max_completion_tokens so probe stays 1-token.
    probe_mod.preflight_model_check(
        console,
        "http://localhost:8000/v1",
        "m",
        None,
        extra_params={"max_tokens": 32768, "reasoning_effort": "high"},
    )
    assert sent_payloads[-1]["max_tokens"] == 1
    assert sent_payloads[-1]["reasoning_effort"] == "high"

    # B2: check_cell_preflight returns ok=True on 200 and strips max_completion_tokens.
    ok_res = probe_mod.check_cell_preflight(
        "http://localhost:8000/v1",
        "m",
        None,
        extra_params={"max_completion_tokens": 24576, "reasoning_effort": "high"},
    )
    assert ok_res.ok is True and ok_res.rejected is False
    assert sent_payloads[-1]["max_tokens"] == 1

    # B2: HTTP 422 marks cell rejected=True without raising SystemExit.
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        make_client_factory(422, {"error": "reasoning_effort 'xhigh' not allowed"}),
    )
    rej = probe_mod.check_cell_preflight(
        "http://localhost:8000/v1",
        "m",
        None,
        extra_params={"reasoning_effort": "xhigh"},
    )
    assert rej.ok is False and rej.rejected is True and rej.status_code == 422
    assert rej.error is not None and "422" in rej.error

    # B2: HTTP 503 marks ok=False, rejected=False (server error, not config rejection).
    monkeypatch.setattr(httpx, "AsyncClient", make_client_factory(503, {"error": "overloaded"}))
    err = probe_mod.check_cell_preflight("http://localhost:8000/v1", "m", None)
    assert err.ok is False and err.rejected is False and err.status_code == 503

    # B2: HTTP 400 output-token exhaustion counts as reachable/accepted.
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        make_client_factory(400, "max_tokens limit was reached, try again with higher max_tokens"),
    )
    ok_exhaust = probe_mod.check_cell_preflight("http://localhost:8000/v1", "m", None)
    assert ok_exhaust.ok is True and ok_exhaust.rejected is False


@pytest.mark.parametrize("index", ["", "abc", [], {}, float("inf"), None])
async def test_streams_with_unusable_indices_still_yield_the_tool_call(index) -> None:
    def chunk(delta: dict[str, Any]) -> str:
        return json.dumps({"choices": [{"delta": {"tool_calls": [{"index": index, **delta}]}}]})

    openai = await _stream(
        _sse_lines(
            chunk({"id": "c1", "function": {"name": "get_weather", "arguments": '{"location"'}}),
            chunk({"function": {"arguments": ': "Berlin"}'}}),
            _finish_chunk("tool_calls"),
        )
    )
    anthropic = await _raw_chat(
        AnthropicAdapter,
        "https://api.anthropic.com",
        text=_sse_lines(
            *(
                json.dumps({"index": index, **event})
                for event in (
                    {"type": "content_block_start", "content_block": {"type": "text", "text": 7}},
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Checking."},
                    },
                    {"type": "content_block_stop"},
                    {
                        "type": "content_block_start",
                        "content_block": {"type": "tool_use", "id": "c1", "name": "get_weather"},
                    },
                    {
                        "type": "content_block_delta",
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": '{"location": "Berlin"}',
                        },
                    },
                    {"type": "content_block_stop"},
                )
            )
        ),
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    assert anthropic.content == "Checking."
    for result in (openai, anthropic):
        assert [(c.name, c.arguments) for c in result.tool_calls] == [
            ("get_weather", {"location": "Berlin"})
        ]


@pytest.mark.parametrize(
    ("reported", "expected"),
    [(12, 12), (12.0, 12), (12.5, None), (-1, None), ("12", None), (True, None), ([], None)],
)
@pytest.mark.parametrize("stream", [False, True])
async def test_token_counts_are_whole_numbers_or_none(reported, expected, stream) -> None:
    openai_usage = {"prompt_tokens": reported, "completion_tokens": reported}
    anthropic_usage = {"input_tokens": reported, "output_tokens": reported}
    gemini = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
        "usageMetadata": {"promptTokenCount": reported, "candidatesTokenCount": reported},
    }
    cases: list[tuple[type[BackendAdapter], str, dict[str, Any], dict[str, Any]]] = [
        (
            OpenAICompatibleAdapter,
            "http://localhost:8000",
            {"choices": [{"message": {"content": "ok"}}], "usage": openai_usage},
            {"choices": [{"delta": {"content": "ok"}}], "usage": openai_usage},
        ),
        (
            AnthropicAdapter,
            "https://api.anthropic.com",
            {"content": [{"type": "text", "text": "ok"}], "usage": anthropic_usage},
            {"type": "message_start", "message": {"usage": anthropic_usage}},
        ),
        (GeminiAdapter, "https://generativelanguage.googleapis.com", gemini, gemini),
    ]
    for adapter_type, base_url, body, event in cases:
        if stream:
            result = await _raw_chat(
                adapter_type,
                base_url,
                text=_sse_lines(json.dumps(event)),
                headers={"content-type": "text/event-stream"},
                stream=True,
            )
        else:
            result = await _raw_chat(adapter_type, base_url, json_body=body)
        assert (result.prompt_tokens, result.completion_tokens) == (expected, expected)


async def test_parallel_calls_without_ids_or_indices_in_one_delta_stay_separate() -> None:
    calls = [
        {"function": {"name": "get_weather", "arguments": '{"location": "Berlin"}'}},
        {"function": {"name": "get_stock_price", "arguments": '{"ticker": "AAPL"}'}},
    ]
    result = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"tool_calls": calls}}]}),
            _finish_chunk("tool_calls"),
        )
    )
    assert [(c.name, c.arguments) for c in result.tool_calls] == [
        ("get_weather", {"location": "Berlin"}),
        ("get_stock_price", {"ticker": "AAPL"}),
    ]
    assert len({c.id for c in result.tool_calls}) == 2


def test_openai_content_parts_with_null_text_are_skipped() -> None:
    parts = [
        {"type": "text", "text": None},
        {"type": "text"},
        {"type": "text", "text": "Berlin is 8°C."},
    ]
    result = OpenAICompatibleAdapter._parse_response(
        {"choices": [{"message": {"content": parts}}]}, 1.0
    )
    assert result.content == "Berlin is 8°C."


async def test_anthropic_stream_keeps_duplicate_argument_keys_for_strict_validation() -> None:
    raw = '{"to": "a@example.com", "to": "b@example.com"}'
    result = await _raw_chat(
        AnthropicAdapter,
        "https://api.anthropic.com",
        text=_sse_lines(
            json.dumps(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "c1", "name": "send_email"},
                }
            ),
            json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": raw},
                }
            ),
            json.dumps({"type": "content_block_stop", "index": 0}),
        ),
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    assert result.tool_calls[0].arguments_str == raw


@pytest.mark.parametrize("adapter_cls", [OpenAICompatibleAdapter, AnthropicAdapter, GeminiAdapter])
@pytest.mark.parametrize(
    "raw_body",
    [
        b"\xff\xfe\xfd",
        b"[" * 10000 + b"]" * 10000,
    ],
)
async def test_stream_non_sse_fallback_degrades_on_invalid_bytes_and_deep_json(
    adapter_cls: type[OpenAICompatibleAdapter | AnthropicAdapter | GeminiAdapter],
    raw_body: bytes,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=raw_body, headers={"content-type": "application/json"}, request=request
        )

    adapter = adapter_cls(max_retries=0)
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    try:
        result = await adapter.chat_completion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            stream=True,
        )
    finally:
        await adapter.aclose()
    assert result.malformed is True


def test_sse_and_adapter_helpers_survive_deep_json_and_bad_ipv6_url() -> None:
    from tool_eval_bench.adapters.anthropic import (
        _parse_arguments,
        _parse_streamed_input_json,
        _RawArgs,
        _resolve_tool_args,
        _StreamingArgs,
    )
    from tool_eval_bench.adapters.gemini import _to_gemini_contents, _tool_result_response
    from tool_eval_bench.adapters.openai_compat import _has_complete_object_json
    from tool_eval_bench.adapters.wire_format import detect_wire_format
    from tool_eval_bench.utils.sse import PreEventLines, SseDataBuffer, parse_sse_error_field

    deep = "[" * 10000 + "]" * 10000
    assert parse_sse_error_field(deep) == deep
    pel = PreEventLines()
    pel.add(deep)
    assert pel.json() is None
    buf = SseDataBuffer()
    assert buf.push_data(deep) is None
    assert buf.push_data("{") is None
    assert buf.push_data(deep) is None

    assert _has_complete_object_json(deep) is False
    assert _has_complete_object_json("[1, 2]") is False
    assert _has_complete_object_json("42") is False
    assert _has_complete_object_json('{"ok": true}') is True
    assert _parse_arguments(deep) == {}
    assert _parse_streamed_input_json(deep) == _RawArgs(raw=deep)
    assert _resolve_tool_args(_StreamingArgs(fragments=[deep])) == _RawArgs(raw=deep)
    assert _tool_result_response(deep) == {"result": deep}
    contents, _ = _to_gemini_contents(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": deep}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": deep},
        ]
    )
    assert contents[0]["parts"][0]["functionCall"]["args"] == {}
    assert detect_wire_format("http://[invalid") == "openai"


def test_fuzz_json_repair_and_sse_never_crash() -> None:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from tool_eval_bench.utils.json_repair import repair_json_object
    from tool_eval_bench.utils.sse import SseDataBuffer, parse_sse_error_field

    @settings(max_examples=50, deadline=None)
    @given(st.text(max_size=500))
    def check(text: str) -> None:
        repair_json_object(text)
        parse_sse_error_field(text)
        SseDataBuffer().push_data(text)

    check()


def _tc_event(
    *,
    index: int | None = 0,
    call_id: str | None = None,
    name: str = "",
    arguments: str = "",
) -> dict[str, Any]:
    delta: dict[str, Any] = {"function": {"name": name, "arguments": arguments}}
    if index is not None:
        delta["index"] = index
    if call_id is not None:
        delta["id"] = call_id
    return {"choices": [{"delta": {"tool_calls": [delta]}}]}


def test_openai_stream_accumulator_synthetic_collision_bijection_and_non_object_args() -> None:
    from tool_eval_bench.adapters.openai_compat import _IdOrigin, _OpenAIStreamAccumulator

    # Real explicit ID colliding with synthetic "tool_call_1" splits instead of merging.
    acc = _OpenAIStreamAccumulator()
    acc.consume(_tc_event(index=0, call_id=None, name="", arguments='{"a": 1}'), 0.0)
    assert acc.tool_calls_map[0].id == "tool_call_1"
    assert acc.tool_calls_map[0].id_origin is _IdOrigin.SYNTHETIC
    assert acc.tool_call_indices_by_id == {}

    acc.consume(
        _tc_event(index=0, call_id="tool_call_1", name="real_fn", arguments='{"b": 2}'), 0.0
    )
    assert acc.tool_call_indices_by_id == {"tool_call_1": 1}
    assert acc.tool_calls_map[0].id_origin is _IdOrigin.SYNTHETIC
    assert acc.tool_calls_map[1].id_origin is _IdOrigin.EXPLICIT
    res = acc.finalize(1.0, saw_done=True)
    assert [(c.id, c.name, c.arguments) for c in res.tool_calls] == [
        ("tool_call_1", "unknown_tool", {"a": 1}),
        ("tool_call_1", "real_fn", {"b": 2}),
    ]

    # Unnamed continuation carrying explicit "tool_call_1" promotes the synthetic slot.
    acc_promo = _OpenAIStreamAccumulator()
    acc_promo.consume(_tc_event(index=0, call_id=None, name="fn_a", arguments='{"a": '), 0.0)
    acc_promo.consume(_tc_event(index=0, call_id="tool_call_1", arguments="1}"), 0.0)
    assert acc_promo.tool_calls_map[0].id_origin is _IdOrigin.EXPLICIT
    assert acc_promo.tool_call_indices_by_id == {"tool_call_1": 0}
    res_promo = acc_promo.finalize(1.0, saw_done=True)
    assert [(c.id, c.name, c.arguments) for c in res_promo.tool_calls] == [
        ("tool_call_1", "fn_a", {"a": 1})
    ]

    # Explicit "tool_call_1" at slot 1 routes away from synthetic "tool_call_1" at slot 0,
    # and renaming slot 1 must not bind the synthetic slot into tool_call_indices_by_id.
    acc_route = _OpenAIStreamAccumulator()
    acc_route.consume(_tc_event(index=0, call_id=None, name="syn_fn", arguments='{"s": 0}'), 0.0)
    acc_route.consume(
        _tc_event(index=1, call_id="tool_call_1", name="exp_fn", arguments='{"e": '), 0.0
    )
    acc_route.consume(_tc_event(index=0, call_id="tool_call_1", arguments="1}"), 0.0)
    assert acc_route.tool_calls_map[0].arguments == '{"s": 0}'
    assert acc_route.tool_calls_map[1].arguments == '{"e": 1}'
    # Rename explicit slot 1 while synthetic slot 0 still holds id="tool_call_1".
    acc_route.consume(_tc_event(index=1, call_id="renamed_1", arguments=""), 0.0)
    assert acc_route.tool_call_indices_by_id == {"renamed_1": 1}

    # Explicit ID rename removes stale key; repeated same explicit ID is a no-op.
    acc_rename = _OpenAIStreamAccumulator()
    acc_rename.consume(_tc_event(index=0, call_id="frag_1", name="fn", arguments='{"k": '), 0.0)
    acc_rename.consume(_tc_event(index=0, call_id="frag_1", arguments='"v'), 0.0)
    assert acc_rename.tool_call_indices_by_id == {"frag_1": 0}
    acc_rename.consume(_tc_event(index=0, call_id="frag_2", arguments='"}'), 0.0)
    assert acc_rename.tool_call_indices_by_id == {"frag_2": 0}

    # Parallel duplicate explicit IDs keep lookup accurate across primary and secondary renames.
    acc_dup = _OpenAIStreamAccumulator()
    acc_dup.consume(_tc_event(index=0, call_id="dup", name="f0", arguments='{"a": '), 0.0)
    acc_dup.consume(_tc_event(index=1, call_id="dup", name="f1", arguments='{"b": '), 0.0)
    assert acc_dup.tool_call_indices_by_id == {"dup": 0}
    # Renaming the primary slot transfers "dup" lookup to slot 1.
    acc_dup.consume(_tc_event(index=0, call_id="dup_0", arguments="1}"), 0.0)
    assert acc_dup.tool_call_indices_by_id == {"dup": 1, "dup_0": 0}
    # Renaming a non-primary duplicate leaves the primary mapping intact.
    acc_dup.consume(_tc_event(index=2, call_id="dup", name="f2", arguments='{"c": '), 0.0)
    acc_dup.consume(_tc_event(index=2, call_id="dup_2", arguments="3}"), 0.0)
    assert acc_dup.tool_call_indices_by_id == {"dup": 1, "dup_0": 0, "dup_2": 2}


@pytest.mark.parametrize("non_object_args", ["[1, 2]", "42"])
def test_openai_stream_accumulator_non_object_json_does_not_split(non_object_args: str) -> None:
    from tool_eval_bench.adapters.openai_compat import _OpenAIStreamAccumulator

    # Occupied explicit slot with complete non-object JSON stays open for unnamed fragments.
    acc = _OpenAIStreamAccumulator()
    acc.consume(_tc_event(index=0, call_id="c1", name="fn", arguments=non_object_args), 0.0)
    acc.consume(_tc_event(index=0, call_id="c2", arguments="tail"), 0.0)
    assert list(acc.tool_calls_map) == [0]
    assert acc.tool_calls_map[0].id == "c2"
    assert acc.tool_calls_map[0].arguments == f"{non_object_args}tail"
    assert acc.tool_call_indices_by_id == {"c2": 0}

    # Distinct index sharing call_id with non-object prior arguments routes back to prior_idx.
    acc_cross = _OpenAIStreamAccumulator()
    acc_cross.consume(_tc_event(index=0, call_id="c1", name="fn", arguments=non_object_args), 0.0)
    acc_cross.consume(_tc_event(index=1, call_id="c1", arguments="more"), 0.0)
    assert list(acc_cross.tool_calls_map) == [0]
    assert acc_cross.tool_calls_map[0].arguments == f"{non_object_args}more"


def test_openai_stream_accumulator_phase_guards_post_error_and_post_finalize() -> None:
    from tool_eval_bench.adapters.openai_compat import _OpenAIStreamAccumulator, _StreamPhase

    acc_err = _OpenAIStreamAccumulator()
    assert acc_err._phase is _StreamPhase.STREAMING  # noqa: SLF001
    err = acc_err.consume({"error": {"message": "boom", "type": "invalid_request_error"}}, 0.0)
    assert err is not None and err.transport_error_status == 400
    assert acc_err._phase is _StreamPhase.FAILED  # noqa: SLF001
    assert acc_err.consume({"choices": [{"delta": {"content": "late"}}]}, 0.0) is None
    assert acc_err.content_parts == []
    assert acc_err.tool_calls_map == {}

    acc_done = _OpenAIStreamAccumulator()
    acc_done.consume({"choices": [{"delta": {"content": "ok"}}]}, 0.0)
    result = acc_done.finalize(1.0, saw_done=True)
    assert result.content == "ok"
    assert acc_done._phase is _StreamPhase.FINALIZED  # noqa: SLF001
    assert acc_done.consume({"choices": [{"delta": {"content": "after"}}]}, 0.0) is None
    assert acc_done.content_parts == ["ok"]


@pytest.mark.asyncio
async def test_openai_parameter_fallback_never_mutates_caller_payload() -> None:
    url = "http://localhost:8000/v1/chat/completions"
    non_stream_seen: list[dict[str, Any]] = []

    def ns_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        non_stream_seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    caller_ns = {"model": "m-ns", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42}
    snapshot_ns = dict(caller_ns)
    async with httpx.AsyncClient(transport=httpx.MockTransport(ns_handler)) as client:
        res_ns = await adapter._non_stream_request(client, url, caller_ns, {})  # noqa: SLF001
    assert res_ns.content == "ok"
    assert caller_ns == snapshot_ns
    assert "max_tokens" in non_stream_seen[0]
    assert non_stream_seen[1]["max_completion_tokens"] == 42
    assert "max_tokens" not in non_stream_seen[1]
    assert adapter._retry_with_max_completion_tokens(caller_ns, url, 400, "unrelated") is None  # noqa: SLF001
    retry_copy = adapter._retry_with_max_completion_tokens(  # noqa: SLF001
        caller_ns,
        url,
        400,
        "Unsupported parameter: max_tokens. Use max_completion_tokens instead.",
    )
    assert retry_copy is not None and retry_copy is not caller_ns
    assert caller_ns["max_tokens"] == 42 and "max_completion_tokens" not in caller_ns
    assert retry_copy["max_completion_tokens"] == 42 and "max_tokens" not in retry_copy

    stream_seen: list[dict[str, Any]] = []

    def stream_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        stream_seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        return httpx.Response(
            200,
            content=_sse_lines(json.dumps({"choices": [{"delta": {"content": "ok"}}]})).encode(),
            headers={"content-type": "text/event-stream"},
        )

    caller_s = {
        "model": "m-s",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 17,
        "stream": True,
    }
    snapshot_s = dict(caller_s)
    async with httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)) as client:
        res_s = await adapter._stream_request(client, url, caller_s, {})  # noqa: SLF001
    assert res_s.content == "ok"
    assert caller_s == snapshot_s
    assert "max_tokens" in stream_seen[0]
    assert stream_seen[1]["max_completion_tokens"] == 17
    assert "max_tokens" not in stream_seen[1]


def test_wave1_utils_sse_scanstate_and_sampling_retry_contracts() -> None:
    from tool_eval_bench.utils.json_repair import repair_json_object
    from tool_eval_bench.utils.openai_compat import sampling_retry_payload
    from tool_eval_bench.utils.prometheus import parse_prometheus_metrics
    from tool_eval_bench.utils.sse import (
        FrameResult,
        FrameStatus,
        PreEventLines,
        PreEventOutcome,
        PreEventStatus,
        SseDataBuffer,
    )

    # PreEventLines.outcome(), read-only overflowed property, and _chars reset on overflow.
    lines = PreEventLines(limit=10)
    assert lines.outcome() == PreEventOutcome(PreEventStatus.EMPTY)
    assert lines.overflowed is False
    with pytest.raises(AttributeError):
        lines.overflowed = True  # type: ignore[misc]
    lines.add("not-json")
    assert lines.outcome() == PreEventOutcome(PreEventStatus.INVALID)
    assert lines.json() is None

    parsed_lines = PreEventLines(limit=20)
    parsed_lines.add('{"ok": 1}')
    assert parsed_lines.outcome() == PreEventOutcome(PreEventStatus.PARSED, {"ok": 1})
    null_lines = PreEventLines(limit=20)
    null_lines.add("null")
    assert null_lines.outcome() == PreEventOutcome(PreEventStatus.PARSED, None)
    assert null_lines.json() is None

    ov_lines = PreEventLines(limit=10)
    ov_lines.add("123456789")
    assert ov_lines.overflowed is False
    ov_lines.add("")
    assert ov_lines.overflowed is True
    assert ov_lines._chars == 0  # noqa: SLF001
    assert ov_lines.outcome() == PreEventOutcome(PreEventStatus.OVERFLOWED)
    ov_lines.add('{"ignored": true}')
    assert ov_lines._chars == 0  # noqa: SLF001
    assert ov_lines.outcome() == PreEventOutcome(PreEventStatus.OVERFLOWED)

    # SseDataBuffer.feed_result() exact-limit + 1 newline overflow on IDLE -> BUFFERING & flush().
    overflow_buf = SseDataBuffer(limit=5)
    assert overflow_buf.feed_result('{"a":') == FrameResult(FrameStatus.DROPPED_OVERFLOW)
    assert overflow_buf.flush() == FrameResult(FrameStatus.PENDING)

    fit_buf = SseDataBuffer(limit=6)
    assert fit_buf.feed_result('{"a":') == FrameResult(FrameStatus.PENDING)
    assert fit_buf.flush() == FrameResult(FrameStatus.DROPPED_OVERFLOW)
    assert fit_buf.flush() == FrameResult(FrameStatus.PENDING)

    buf_ov = SseDataBuffer(limit=10)
    assert buf_ov.feed_result('{"a":') == FrameResult(FrameStatus.PENDING)
    assert buf_ov.feed_result(' "hello"') == FrameResult(FrameStatus.DROPPED_OVERFLOW)
    assert buf_ov.feed_result('{"ok": 1}') == FrameResult(FrameStatus.PARSED, {"ok": 1})

    # ScanState string/escape edge cases in json_repair and prometheus.
    assert json.loads(repair_json_object('{"msg": "a } b", "k": "v\\')) == {
        "msg": "a } b",
        "k": "v\\",
    }
    assert json.loads(repair_json_object('{"msg": "escaped \\" } brace')) == {
        "msg": 'escaped " } brace'
    }
    assert json.loads(repair_json_object('{"msg": "even \\\\')) == {"msg": "even \\"}

    prom_text = (
        'http_requests_total{path="/a}b",note="say \\"hi\\" }",esc="a\\\\nb\\n",'
        'dir="C:\\\\"} 7\n'
        'broken_metric{label="unclosed\\ \n'
    )
    metrics = parse_prometheus_metrics(prom_text)
    assert metrics == {
        "http_requests_total": [
            (
                {"path": "/a}b", "note": 'say "hi" }', "esc": "a\\nb\n", "dir": "C:\\"},
                7.0,
            )
        ]
    }

    # sampling_retry_payload rejects range errors and preserves caller dict on valid rejection.
    payload = {"model": "claude", "temperature": 0.5, "max_tokens": 100}
    for msg in (
        "temperature must be >= 0",
        "temperature must be between 0 and 1",
        "temperature out of range",
        "invalid temperature value",
    ):
        assert sampling_retry_payload(payload, 400, msg) is None
    retried = sampling_retry_payload(payload, 400, "Unsupported parameter: temperature")
    assert retried == {"model": "claude", "max_tokens": 100}
    assert payload == {"model": "claude", "temperature": 0.5, "max_tokens": 100}
    assert sampling_retry_payload(payload, 400, "temperature must be default") == {
        "model": "claude",
        "max_tokens": 100,
    }


def test_openai_structured_parts_and_extended_json_repair() -> None:
    from tool_eval_bench.adapters.openai_compat import _OpenAIStreamAccumulator
    from tool_eval_bench.utils.json_repair import repair_json_object

    # Structured list content/reasoning parts in streaming preserve whitespace-only tokens
    # and ignore empty/non-text parts without triggering TTFT.
    acc = _OpenAIStreamAccumulator()
    acc.consume({"choices": [{"delta": {"content": [{"type": "text", "text": None}]}}]}, 0.0)
    acc.consume(
        {"choices": [{"delta": {"reasoning": [{"type": "redacted_thinking", "data": "x"}]}}]},
        0.0,
    )
    assert acc.ttft_ms is None
    acc.consume(
        {
            "choices": [
                {
                    "delta": {
                        "reasoning": [
                            {"type": "thinking", "thinking": "step"},
                            {"type": "reasoning_text", "text": " "},
                            {"type": "summary_text", "text": "one"},
                        ],
                        "content": [{"type": "text", "text": "Hi"}],
                    }
                }
            ]
        },
        0.0,
    )
    acc.consume({"choices": [{"delta": {"content": [{"type": "text", "text": " "}]}}]}, 0.0)
    acc.consume({"choices": [{"delta": {"content": [{"type": "text", "text": "there"}]}}]}, 0.0)
    streamed = acc.finalize(10.0, saw_done=True)
    assert streamed.content == "Hi there"
    assert streamed.reasoning == "step one"
    assert streamed.ttft_ms is not None

    parsed_reasoning = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
        {
            "choices": [
                {
                    "message": {
                        "content": "ok",
                        "reasoning": [
                            {"type": "thinking", "thinking": "a"},
                            {"type": "text", "text": "b"},
                            {"type": "redacted_thinking", "data": "secret"},
                        ],
                    }
                }
            ]
        },
        1.0,
    )
    assert parsed_reasoning.reasoning == "ab"
    parsed_empty_reasoning = OpenAICompatibleAdapter._parse_response(  # noqa: SLF001
        {
            "choices": [
                {
                    "message": {
                        "content": "ok",
                        "reasoning": [{"type": "redacted_thinking", "data": "secret"}],
                    }
                }
            ]
        },
        1.0,
    )
    assert parsed_empty_reasoning.reasoning is None

    # Extended truncated JSON repairs.
    for raw, expected in [
        ('{"a": 1,', {"a": 1}),
        ('{"a": [1, 2,', {"a": [1, 2]}),
        ('{"a": 1, "b"', {"a": 1}),
        ('{"a": 1, "b":', {"a": 1}),
        ('{"a": 1, "b": {"c":', {"a": 1, "b": {}}),
        ('{"a": "hi\\u', {"a": "hi"}),
        ('{"a": "hi\\u00', {"a": "hi"}),
        ('{"a": "hi\\\\\\u0', {"a": "hi\\"}),
        ('{"a": "hi\\\\u00', {"a": "hi\\u00"}),
        ('{"a": "hi\\u0041', {"a": "hiA"}),
        ('{"a": 1, "k\\u0', {"a": 1}),
        ('{"a": 1, "b": tru', {"a": 1}),
        ('{"a": 1, "b": fals', {"a": 1}),
        ('{"a": 1, "b": nul', {"a": 1}),
        ('{"a": 1, "b": 1.', {"a": 1}),
        ('{"a": 1, "b": 1e', {"a": 1}),
        ('{"a": 1, "b": 1.5e-', {"a": 1}),
        ('{"a": 1, "b": -', {"a": 1}),
        ('{"a": [1, tru', {"a": [1]}),
        ('{"a": [nul', {"a": []}),
    ]:
        assert json.loads(repair_json_object(raw, fallback="{}")) == expected, raw
    # Non-truncated malformed objects stay rejected.
    assert repair_json_object('{"a": 1,}', fallback="{}") == "{}"


@pytest.mark.asyncio
async def test_openai_stream_empty_preamble_and_unindexed_call_separation() -> None:
    from tool_eval_bench.adapters.openai_compat import _IdOrigin, _OpenAIStreamAccumulator

    # 1. Empty synthetic preamble at an explicit index promotes in place without phantom unknown_tool.
    indexed_preamble = await _stream(
        _sse_lines(
            json.dumps(
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "type": "function"}]}}]}
            ),
            _tool_call_chunk(
                index=0, call_id="call_1", name="get_weather", arguments='{"city": "Berlin"}'
            ),
            _finish_chunk("tool_calls"),
        )
    )
    assert [(c.id, c.name, c.arguments) for c in indexed_preamble.tool_calls] == [
        ("call_1", "get_weather", {"city": "Berlin"})
    ]

    # 2. Unindexed empty synthetic preamble also promotes in place when explicit id+name arrive.
    unindexed_preamble = _OpenAIStreamAccumulator()
    unindexed_preamble.consume(
        {"choices": [{"delta": {"tool_calls": [{"type": "function"}]}}]}, 0.0
    )
    unindexed_preamble.consume(
        _tc_event(index=None, call_id="call_u1", name="get_weather", arguments='{"city": "Rome"}'),
        0.0,
    )
    assert unindexed_preamble.tool_calls_map[0].id_origin is _IdOrigin.EXPLICIT
    assert unindexed_preamble.tool_call_indices_by_id == {"call_u1": 0}
    res_unindexed_preamble = unindexed_preamble.finalize(1.0, saw_done=True)
    assert [(c.id, c.name, c.arguments) for c in res_unindexed_preamble.tool_calls] == [
        ("call_u1", "get_weather", {"city": "Rome"})
    ]

    # 3. Unindexed empty ID-bearing preamble reuses its slot for the subsequent named chunk and
    #    never spawns a phantom call on an empty trailing delta.
    id_preamble = _OpenAIStreamAccumulator()
    id_preamble.consume(_tc_event(index=None, call_id="call_pre", name="", arguments=""), 0.0)
    id_preamble.consume(
        _tc_event(index=None, call_id="call_pre", name="lookup", arguments='{"q": '), 0.0
    )
    id_preamble.consume(_tc_event(index=None, call_id="call_pre", arguments='"cats"}'), 0.0)
    id_preamble.consume(_tc_event(index=None, call_id="call_pre", name="", arguments=""), 0.0)
    res_id_preamble = id_preamble.finalize(1.0, saw_done=True)
    assert [(c.id, c.name, c.arguments) for c in res_id_preamble.tool_calls] == [
        ("call_pre", "lookup", {"q": "cats"})
    ]

    # 4. Unindexed duplicate call_id across separate SSE chunks splits calls while preserving
    #    primary setdefault ID mapping and supporting fragmented continuations.
    dup_acc = _OpenAIStreamAccumulator()
    dup_acc.consume(_tc_event(index=None, call_id="dup", name="first", arguments='{"a": 1}'), 0.0)
    dup_acc.consume(
        _tc_event(index=None, call_id="other", name="middle", arguments='{"x": 0}'), 0.0
    )
    dup_acc.consume(_tc_event(index=None, call_id="dup", name="second", arguments='{"b": '), 0.0)
    dup_acc.consume(_tc_event(index=None, call_id="dup", arguments="2}"), 0.0)
    assert dup_acc.tool_call_indices_by_id == {"dup": 0, "other": 1}
    res_dup = dup_acc.finalize(1.0, saw_done=True)
    assert [(c.id, c.name, c.arguments) for c in res_dup.tool_calls] == [
        ("dup", "first", {"a": 1}),
        ("other", "middle", {"x": 0}),
        ("dup", "second", {"b": 2}),
    ]

    # Unindexed duplicate call_id splits unnamed arguments after a complete JSON object,
    # while non-object JSON stays open for unnamed continuations.
    dup_unnamed = _OpenAIStreamAccumulator()
    dup_unnamed.consume(_tc_event(index=None, call_id="dup", name="f1", arguments='{"a": 1}'), 0.0)
    dup_unnamed.consume(_tc_event(index=None, call_id="dup", arguments='{"b": 2}'), 0.0)
    assert [
        (c.id, c.name, c.arguments) for c in dup_unnamed.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("dup", "f1", {"a": 1}),
        ("dup", "unknown_tool", {"b": 2}),
    ]

    dup_non_obj = _OpenAIStreamAccumulator()
    dup_non_obj.consume(_tc_event(index=None, call_id="c1", name="fn", arguments="[1, 2]"), 0.0)
    dup_non_obj.consume(_tc_event(index=None, call_id="c1", arguments="tail"), 0.0)
    assert list(dup_non_obj.tool_calls_map) == [0]
    assert dup_non_obj.tool_calls_map[0].arguments == "[1, 2]tail"

    # 5. Unindexed sequential no-id calls across separate SSE chunks stay separate instead of
    #    overwriting slot.name or merging '{"a":1}{"b":2}'; populated synthetic slot followed by
    #    explicit id+name also allocates a fresh slot.
    seq_stream = await _stream(
        _sse_lines(
            json.dumps({"choices": [{"delta": {"tool_calls": [{"type": "function"}]}}]}),
            json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"function": {"name": "get_weather", "arguments": '{"a": 1}'}}
                                ]
                            }
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"function": {"name": "get_stock", "arguments": '{"b": '}}
                                ]
                            }
                        }
                    ]
                }
            ),
            json.dumps(
                {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "2}"}}]}}]}
            ),
            json.dumps(
                {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": '{"c": 3}'}}]}}]}
            ),
            json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "id": "call_explicit",
                                        "function": {"name": "final_fn", "arguments": '{"d": 4}'},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ),
            _finish_chunk("tool_calls"),
        )
    )
    assert [(c.id, c.name, c.arguments) for c in seq_stream.tool_calls] == [
        ("tool_call_1", "get_weather", {"a": 1}),
        ("tool_call_2", "get_stock", {"b": 2}),
        ("tool_call_3", "unknown_tool", {"c": 3}),
        ("call_explicit", "final_fn", {"d": 4}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected_content", "expected_finish", "expected_reasoning"),
    [
        pytest.param(
            {
                "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
            "[no content: SAFETY]",
            "safety",
            None,
            id="stop-with-safety-block",
        ),
        pytest.param(
            {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}},
            "[no content: SAFETY]",
            "safety",
            None,
            id="empty-candidates-with-safety-block",
        ),
        pytest.param(
            {"candidates": [{"content": {"parts": []}, "finishReason": "stop"}]},
            "",
            "stop",
            None,
            id="lowercase-stop",
        ),
        pytest.param(
            {
                "candidates": [{"content": {"parts": []}, "finishReason": "stop"}],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
            "[no content: SAFETY]",
            "safety",
            None,
            id="lowercase-stop-with-safety-block",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "thinking", "thought": True}]},
                        "finishReason": "STOP",
                    }
                ],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
            "",
            "stop",
            "thinking",
            id="thought-only-with-stop-and-safety-block",
        ),
        pytest.param(
            {
                "candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
            "[no content: MAX_TOKENS]",
            "length",
            None,
            id="max-tokens-with-safety-block",
        ),
        pytest.param(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "allowed"}]}, "finishReason": "STOP"}
                ],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
            "allowed",
            "stop",
            None,
            id="text-present-ignores-block",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"functionCall": {"name": "lookup", "args": {}}}]},
                        "finishReason": "STOP",
                    }
                ],
                "promptFeedback": {"blockReason": "SAFETY"},
            },
            "",
            "stop",
            None,
            id="tool-call-present-ignores-block",
        ),
        pytest.param(
            {"candidates": [], "promptFeedback": {"blockReason": 7}},
            "[no content: 7]",
            "7",
            None,
            id="non-string-block-reason",
        ),
        pytest.param(
            {"candidates": [{"content": {"parts": []}, "finishReason": 42}]},
            "[no content: 42]",
            "42",
            None,
            id="non-string-finish-reason",
        ),
        pytest.param(
            {"candidates": []},
            "",
            None,
            None,
            id="empty-candidates-no-feedback",
        ),
    ],
)
async def test_gemini_stream_and_non_stream_block_reason_parity(
    payload: dict[str, Any],
    expected_content: str,
    expected_finish: str | None,
    expected_reasoning: str | None,
) -> None:
    non_stream = await _raw_chat(
        GeminiAdapter,
        "https://generativelanguage.googleapis.com",
        json_body=payload,
        stream=False,
    )
    streamed = await _raw_chat(
        GeminiAdapter,
        "https://generativelanguage.googleapis.com",
        text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
        stream=True,
    )
    fallback = GeminiAdapter()._parse_unstreamed(payload, 1.0)  # noqa: SLF001
    assert fallback is not None

    expected = (expected_content, expected_finish, expected_reasoning)
    assert (non_stream.content, non_stream.finish_reason, non_stream.reasoning) == expected
    assert (streamed.content, streamed.finish_reason, streamed.reasoning) == expected
    assert (fallback.content, fallback.finish_reason, fallback.reasoning) == expected
    assert non_stream.raw_response == payload


def test_openai_tool_call_slot_uses_list_backed_argument_buffer() -> None:
    from tool_eval_bench.adapters.openai_compat import _OpenAIStreamAccumulator

    acc = _OpenAIStreamAccumulator()
    acc.consume(_tc_event(index=0, call_id="c1", name="echo", arguments='{"text": "'), 0.0)
    for ch in ("h", "e", "l", "l", "o"):
        acc.consume(_tc_event(index=0, arguments=ch), 0.0)
    acc.consume(_tc_event(index=0, arguments='"}'), 0.0)

    slot = acc.tool_calls_map[0]
    assert slot.has_arguments is True
    assert slot._arg_parts == ['{"text": "', "h", "e", "l", "l", "o", '"}']  # noqa: SLF001
    res = acc.finalize(1.0, saw_done=True)
    assert [(c.id, c.name, c.arguments) for c in res.tool_calls] == [
        ("c1", "echo", {"text": "hello"})
    ]


def test_openai_stream_reused_index_splits_new_calls_and_merges_same_name_continuations() -> None:
    from tool_eval_bench.adapters.openai_compat import _OpenAIStreamAccumulator

    # 1. Reused index with same id and different tool names splits into two calls.
    diff_name = _OpenAIStreamAccumulator()
    diff_name.consume(_tc_event(index=0, call_id="c1", name="first", arguments='{"a": 1}'), 0.0)
    diff_name.consume(_tc_event(index=0, call_id="c1", name="second", arguments='{"b": 2}'), 0.0)
    assert [
        (c.id, c.name, c.arguments) for c in diff_name.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("c1", "first", {"a": 1}),
        ("c1", "second", {"b": 2}),
    ]

    # 2. Reused index with omitted id and different tool names splits into two calls.
    no_id = _OpenAIStreamAccumulator()
    no_id.consume(_tc_event(index=0, call_id=None, name="first", arguments='{"a": 1}'), 0.0)
    no_id.consume(_tc_event(index=0, call_id=None, name="second", arguments='{"b": 2}'), 0.0)
    assert [(c.name, c.arguments) for c in no_id.finalize(1.0, saw_done=True).tool_calls] == [
        ("first", {"a": 1}),
        ("second", {"b": 2}),
    ]

    # 3. Reused index with same tool name after complete JSON object (incl. {}) splits.
    same_name_complete = _OpenAIStreamAccumulator()
    same_name_complete.consume(_tc_event(index=0, call_id="c1", name="ping", arguments="{}"), 0.0)
    same_name_complete.consume(_tc_event(index=0, call_id="c1", name="ping", arguments="{}"), 0.0)
    assert [
        (c.id, c.name, c.arguments)
        for c in same_name_complete.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("c1", "ping", {}),
        ("c1", "ping", {}),
    ]

    # 4. Case E: repeated same tool name over incomplete JSON merges into one call.
    same_name_cont = _OpenAIStreamAccumulator()
    same_name_cont.consume(
        _tc_event(index=0, call_id="c1", name="get_weather", arguments='{"city": '), 0.0
    )
    same_name_cont.consume(
        _tc_event(index=0, call_id="c1", name="get_weather", arguments='"Berlin"}'), 0.0
    )
    assert [
        (c.id, c.name, c.arguments) for c in same_name_cont.finalize(1.0, saw_done=True).tool_calls
    ] == [("c1", "get_weather", {"city": "Berlin"})]

    # 5. Empty preamble promotes in place; empty delta is ignored.
    preamble = _OpenAIStreamAccumulator()
    preamble.consume(_tc_event(index=0, call_id="c1", name="", arguments=""), 0.0)
    preamble.consume(_tc_event(index=0, call_id="c1", name="get_weather", arguments="{}"), 0.0)
    preamble.consume(_tc_event(index=0, call_id="c1", name="", arguments=""), 0.0)
    assert [
        (c.id, c.name, c.arguments) for c in preamble.finalize(1.0, saw_done=True).tool_calls
    ] == [("c1", "get_weather", {})]

    # 6. Unnamed second call after complete JSON object splits cleanly.
    unnamed = _OpenAIStreamAccumulator()
    unnamed.consume(_tc_event(index=0, call_id="c1", name="f1", arguments='{"a": 1}'), 0.0)
    unnamed.consume(_tc_event(index=0, call_id="c1", arguments='{"b": 2}'), 0.0)
    assert [
        (c.id, c.name, c.arguments) for c in unnamed.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("c1", "f1", {"a": 1}),
        ("c1", "unknown_tool", {"b": 2}),
    ]

    # 7. Case G: revisiting an already-complete call_id from another index allocates a new slot.
    revisit = _OpenAIStreamAccumulator()
    revisit.consume(_tc_event(index=0, call_id="c1", name="f0", arguments='{"a": 1}'), 0.0)
    revisit.consume(_tc_event(index=1, call_id="c2", name="f1", arguments='{"b": 2}'), 0.0)
    revisit.consume(_tc_event(index=1, call_id="c1", name="f2", arguments='{"c": 3}'), 0.0)
    assert [
        (c.id, c.name, c.arguments) for c in revisit.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("c1", "f0", {"a": 1}),
        ("c2", "f1", {"b": 2}),
        ("c1", "f2", {"c": 3}),
    ]

    # 8. Unseen explicit index colliding with an already-occupied slot splits on name/completion.
    collide = _OpenAIStreamAccumulator()
    collide.consume(_tc_event(index=None, call_id="u1", name="f0", arguments='{"a": 1}'), 0.0)
    collide.consume(_tc_event(index=0, call_id=None, name="f1", arguments='{"b": 2}'), 0.0)
    assert [(c.name, c.arguments) for c in collide.finalize(1.0, saw_done=True).tool_calls] == [
        ("f0", {"a": 1}),
        ("f1", {"b": 2}),
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"s":"\\uD83D', {"s": ""}),
        ('{"s":"\\uD83D\\', {"s": ""}),
        ('{"s":"\\uD83D\\u', {"s": ""}),
        ('{"s":"\\uD83D\\uDE', {"s": ""}),
        ('{"s":"\\\\\\uD83D', {"s": "\\"}),
        ('{"s":"\\\\uD83D', {"s": "\\uD83D"}),
        ('{"s":"\\uD800', {"s": ""}),
        ('{"s":"\\uDBFF', {"s": ""}),
        ('{"s":"\\uD7FF', {"s": "\ud7ff"}),
        ('{"s":"\\uE000', {"s": "\ue000"}),
        ('{"s":"\\uD83D\\uDE00', {"s": "\U0001f600"}),
        ('{"s":"\\uD83D\\uDE00\\uD83D', {"s": "\U0001f600"}),
        ('{"s":"\\uD83D\\uD83D', {"s": ""}),
    ],
)
def test_repair_json_object_strips_trailing_unpaired_high_surrogates(
    raw: str, expected: dict[str, str]
) -> None:
    from tool_eval_bench.utils.json_repair import repair_json_object

    repaired = repair_json_object(raw)
    parsed = json.loads(repaired)
    assert parsed == expected
    # Must round-trip cleanly through strict UTF-8 / ensure_ascii=False sinks.
    json.dumps(parsed, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize(
    ("raw", "fallback", "expected"),
    [
        pytest.param('{"a', "{}", "{}", id="short-unclosed-string"),
        pytest.param('{"a":1,"k\\"1":', "{}", '{"a":1}', id="escaped-quote-in-dangling-key"),
        pytest.param('{"a":1,"k\\\\\\"1":', "{}", '{"a":1}', id="triple-backslash-quote-key"),
        pytest.param('{\\"', "{}", "{}", id="unmatched-escaped-quote"),
        pytest.param('{"a":1, :', "{}", "{}", id="colon-without-preceding-string"),
        pytest.param('{"a":"foo"t', "{}", "{}", id="literal-glued-to-quote-not-trimmed"),
        pytest.param("t", "{}", "{}", id="index-zero-literal-not-trimmed"),
        pytest.param('{"a":1,"b":cat', "{}", "{}", id="non-literal-ending-in-t-not-trimmed"),
        pytest.param('{"a":1,"b":tr', "{}", '{"a":1}', id="truncated-true"),
        pytest.param('{"a":1,"b":fa', "{}", '{"a":1}', id="truncated-false"),
        pytest.param('{"a":1,"b":nu', "{}", '{"a":1}', id="truncated-null"),
        pytest.param('{"a":1,"b":-', "{}", '{"a":1}', id="truncated-minus"),
        pytest.param('{"a":1,"b":1e+', "{}", '{"a":1}', id="truncated-exponent"),
        pytest.param('{"a":1,"b":1.', "{}", '{"a":1}', id="truncated-decimal"),
        pytest.param('{"a":1,"dangling"', "{}", '{"a":1}', id="dangling-bare-key"),
        pytest.param('{1: "val"', "{}", "{}", id="trailing-string-value-after-colon"),
    ],
)
def test_repair_json_object_tail_trimming_edge_cases(
    raw: str, fallback: str, expected: str
) -> None:
    from tool_eval_bench.utils.json_repair import repair_json_object

    assert repair_json_object(raw, fallback=fallback) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param('{"a":"' + "\\uD800" * 8_000, '{"a":""}', id="8k-trailing-surrogates"),
        pytest.param('{"a":1' + ',"k":' * 8_000, '{"a":1}', id="8k-dangling-colon-keys"),
        pytest.param('{"a":1' + ',"k"' * 8_000, '{"a":1}', id="8k-dangling-bare-keys"),
        pytest.param('{"a":1,' + " t," * 8_000, '{"a":1}', id="8k-truncated-literals"),
        pytest.param(
            '{"a":1,"' + '\\"' * 8_000 + '":',
            '{"a":1}',
            id="8k-escaped-quotes-in-dangling-key",
        ),
    ],
)
def test_repair_json_object_tail_trimming_linear_time(raw: str, expected: str) -> None:
    import time

    from tool_eval_bench.utils.json_repair import repair_json_object

    started = time.perf_counter()
    assert repair_json_object(raw) == expected
    elapsed = time.perf_counter() - started
    assert elapsed < 1.5, f"repair_json_object stalled ({elapsed:.3f}s)"


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (['{"a": "x{y}z"}'], True),
        (['{"a": "b\\', '\\"}'], True),
        (['{"a": "b\\', '"}"', "}"], True),
        (["  \t\r\n", '{"ok": 1}', " \n"], True),
        (["{bad}"], False),
        (['{"a": 1,}'], False),
        (['{"a": 1}{"b": 2}'], False),
        (["[1, 2]"], False),
        (["42"], False),
        (["\x0b{}"], False),
        (["{}\u00a0"], False),
        (['{"a":' * 10000 + "1" + "}" * 10000], False),
    ],
)
def test_tool_call_slot_incremental_object_state_edge_cases(
    chunks: list[str], expected: bool
) -> None:
    from tool_eval_bench.adapters.openai_compat import _IdOrigin, _ToolCallSlot

    slot = _ToolCallSlot(id="c1", id_origin=_IdOrigin.EXPLICIT, name="fn")
    for chunk in chunks:
        slot.append_arguments(chunk)
    assert slot.has_complete_object_json is expected
    # Second read stays consistent and never flips state.
    assert slot.has_complete_object_json is expected


def test_openai_stream_accumulator_parses_tool_arguments_once_per_completed_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tool_eval_bench.adapters.openai_compat as oai

    calls = 0
    orig = oai._has_complete_object_json

    def counting(raw: str) -> bool:
        nonlocal calls
        calls += 1
        return orig(raw)

    monkeypatch.setattr(oai, "_has_complete_object_json", counting)

    # Indexed 2000-chunk stream + reused-index split: _has_complete_object_json runs once per closed slot.
    acc = oai._OpenAIStreamAccumulator()
    acc.consume(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "f", "arguments": '{"txt": "'},
                            }
                        ]
                    }
                }
            ]
        },
        0.0,
    )
    for _ in range(2000):
        acc.consume(
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "a"}}]}}
                ]
            },
            0.0,
        )
    acc.consume(
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}}]},
        0.0,
    )
    acc.consume(
        {
            "choices": [
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"b": 2}'}}]}}
            ]
        },
        0.0,
    )
    result = acc.finalize(1.0, saw_done=True)
    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].arguments == {"txt": "a" * 2000}
    assert result.tool_calls[1].arguments == {"b": 2}
    assert calls == 1

    # Unindexed 500-chunk stream + split: also verifies once.
    calls = 0
    acc_u = oai._OpenAIStreamAccumulator()
    acc_u.consume(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"id": "u1", "function": {"name": "f", "arguments": '{"k": "'}}
                        ]
                    }
                }
            ]
        },
        0.0,
    )
    for _ in range(500):
        acc_u.consume(
            {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "x"}}]}}]},
            0.0,
        )
    acc_u.consume(
        {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": '"}'}}]}}]},
        0.0,
    )
    acc_u.consume(
        {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": '{"z": 9}'}}]}}]},
        0.0,
    )
    res_u = acc_u.finalize(1.0, saw_done=True)
    assert len(res_u.tool_calls) == 2
    assert res_u.tool_calls[0].arguments == {"k": "x" * 500}
    assert res_u.tool_calls[1].arguments == {"z": 9}
    assert calls == 1


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (
            ["{", '  "msg": "a } ] \\" b",', '  "esc": "trail\\\\",', '  "ok": 1', "}"],
            {"msg": 'a } ] " b', "esc": "trail\\", "ok": 1},
        ),
        (['{"a": 1,', '  {"ok": 2}'], {"ok": 2}),
        (['{"a": "unterminated', '  {"ok": 3}'], {"ok": 3}),
        (["{", '  "items": [1,', '    {"c": 2}', "  ]", "}"], {"items": [1, {"c": 2}]}),
        (["{", '  "nested":', '    {"c": 3}', "}"], {"nested": {"c": 3}}),
    ],
)
def test_sse_data_buffer_incremental_structure_parity(
    lines: list[str], expected: dict[str, object]
) -> None:
    from tool_eval_bench.utils.sse import SseDataBuffer

    buf = SseDataBuffer()
    emitted = [buf.push_data(line) for line in lines]
    assert emitted[:-1] == [None] * (len(lines) - 1)
    assert emitted[-1] == expected


def test_sse_data_buffer_parses_multiline_frame_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import tool_eval_bench.utils.sse as sse_mod

    loads_calls = 0
    orig_loads = sse_mod.json.loads

    def counting_loads(s: str, *args: object, **kwargs: object) -> object:
        nonlocal loads_calls
        loads_calls += 1
        return orig_loads(s, *args, **kwargs)

    monkeypatch.setattr(sse_mod.json, "loads", counting_loads)
    buf = sse_mod.SseDataBuffer()
    assert buf.push_data("{") is None
    assert buf.push_data('  "items": [') is None
    for idx in range(500):
        comma = "," if idx < 499 else ""
        assert buf.push_data(f'    "item_{idx}"{comma}') is None
    assert buf.push_data("  ]") is None
    parsed = buf.push_data("}")
    assert isinstance(parsed, dict) and len(parsed["items"]) == 500
    # Once on the opening "{" (IDLE fast path) and once when top-level "}" closes the frame.
    assert loads_calls == 2


def test_centralized_wire_format_headers_bearer_and_anthropic_version_identity() -> None:
    from tool_eval_bench.adapters import anthropic as anthropic_mod
    from tool_eval_bench.runner.latency_probe import _completion_headers
    from tool_eval_bench.utils import headers as headers_mod
    from tool_eval_bench.utils import urls as urls_mod

    assert anthropic_mod.ANTHROPIC_VERSION is headers_mod.ANTHROPIC_API_VERSION
    assert urls_mod.ANTHROPIC_API_VERSION is headers_mod.ANTHROPIC_API_VERSION

    assert headers_mod.bearer_auth_headers(None) == {}
    assert headers_mod.bearer_auth_headers("") == {}
    assert headers_mod.bearer_auth_headers("tok") == {"Authorization": "Bearer tok"}

    assert headers_mod.wire_format_headers("gemini", "gkey") == {"x-goog-api-key": "gkey"}
    assert headers_mod.wire_format_headers("gemini", None, content_type="application/json") == {
        "Content-Type": "application/json"
    }
    assert headers_mod.wire_format_headers("anthropic", None) == {
        "anthropic-version": headers_mod.ANTHROPIC_API_VERSION
    }
    assert headers_mod.wire_format_headers(
        "anthropic", "akey", content_type="application/json"
    ) == {
        "Content-Type": "application/json",
        "anthropic-version": headers_mod.ANTHROPIC_API_VERSION,
        "x-api-key": "akey",
        "Authorization": "Bearer akey",
    }
    assert headers_mod.wire_format_headers("openai", "okey", content_type="application/json") == {
        "Content-Type": "application/json",
        "Authorization": "Bearer okey",
    }

    assert _completion_headers("k1", None) is None
    assert _completion_headers("k1", {"authorization": "Custom override", "X-Test": "1"}) == {
        "Content-Type": "application/json",
        "authorization": "Custom override",
        "X-Test": "1",
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"x": 1e309}', "{}"),
        ('{"x": -1e309}', "{}"),
        ('{"x": 1e309', "{}"),
        ('{"x": [1e309]}', "{}"),
        ('{"x": NaN}', "{}"),
        ('{"x": Infinity}', "{}"),
        ('{"x": 1.5}', '{"x": 1.5}'),
    ],
)
def test_repair_json_object_rejects_non_finite_floats_when_requested(
    raw: str, expected: str
) -> None:
    from tool_eval_bench.utils.json_repair import parse_finite_json_object, repair_json_object

    assert repair_json_object(raw, fallback="{}", reject_non_finite=True) == expected
    parsed = parse_finite_json_object(raw)
    assert parsed == ({} if expected == "{}" else {"x": 1.5})


def test_parse_finite_json_object_handles_preparsed_dicts_and_invalid_types() -> None:
    from tool_eval_bench.utils.json_repair import (
        _reject_non_finite_constant,
        parse_finite_json_object,
        reject_non_finite_constant,
    )

    assert _reject_non_finite_constant is reject_non_finite_constant
    assert parse_finite_json_object({"x": float("inf")}) == {}
    assert parse_finite_json_object({"x": float("-inf")}) == {}
    assert parse_finite_json_object({"x": float("nan")}) == {}
    assert parse_finite_json_object({"x": [1, float("inf")]}) == {}
    assert parse_finite_json_object({"x": object()}) == {}
    assert parse_finite_json_object({"x": 42}) == {"x": 42}
    assert parse_finite_json_object("[1, 2]") == {}
    assert parse_finite_json_object(123) == {}
    assert parse_finite_json_object(None) == {}


def test_openai_stream_empty_dict_arguments_and_shifted_index_continuation() -> None:
    from tool_eval_bench.adapters.openai_compat import _OpenAIStreamAccumulator

    # 1. Reused index with dict {} arguments splits into two complete calls.
    dict_split = _OpenAIStreamAccumulator()
    dict_split.consume(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "c1", "function": {"name": "ping", "arguments": {}}},
                        ]
                    }
                }
            ]
        },
        0.0,
    )
    dict_split.consume(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "c2", "function": {"arguments": {}}},
                        ]
                    }
                }
            ]
        },
        0.0,
    )
    assert [
        (c.id, c.name, c.arguments_str) for c in dict_split.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("c1", "ping", "{}"),
        ("c2", "unknown_tool", "{}"),
    ]

    # 2. Truncated finish_reason="length" preserves dict {} instead of dropping to "".
    trunc_dict = _OpenAIStreamAccumulator()
    trunc_dict.consume(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "c1", "function": {"name": "ping", "arguments": {}}},
                        ]
                    },
                }
            ]
        },
        0.0,
    )
    trunc_res = trunc_dict.finalize(1.0, saw_done=False)
    assert [(c.id, c.name, c.arguments_str) for c in trunc_res.tool_calls] == [("c1", "ping", "{}")]

    # 3. Shifted-index continuation with reused call_id attaches to latest explicit slot.
    shifted = _OpenAIStreamAccumulator()
    shifted.consume(_tc_event(index=0, call_id="dup", name="first", arguments='{"a": 1}'), 0.0)
    shifted.consume(_tc_event(index=0, call_id="dup", name="second", arguments='{"b": '), 0.0)
    shifted.consume(_tc_event(index=1, call_id="dup", arguments="2}"), 0.0)
    assert [
        (c.id, c.name, c.arguments) for c in shifted.finalize(1.0, saw_done=True).tool_calls
    ] == [
        ("dup", "first", {"a": 1}),
        ("dup", "second", {"b": 2}),
    ]


def test_removed_adapter_compatibility_reexports_stay_absent() -> None:
    import importlib

    absent = (
        ("tool_eval_bench.adapters.openai_compat", "DEFAULT_MAX_RATE_LIMIT_RETRIES"),
        ("tool_eval_bench.adapters.openai_compat", "DEFAULT_MAX_RETRIES"),
        ("tool_eval_bench.adapters.openai_compat", "RateLimitCoordinator"),
        ("tool_eval_bench.adapters.openai_compat", "RateLimitStatus"),
        ("tool_eval_bench.adapters.openai_compat", "_backoff_delay"),
        ("tool_eval_bench.adapters.openai_compat", "_rate_limit_delay"),
        ("tool_eval_bench.adapters.openai_compat", "_retry_after_seconds"),
        ("tool_eval_bench.adapters.wire_format", "DEFAULT_GEMINI_API_VERSION"),
        ("tool_eval_bench.adapters.wire_format", "anthropic_models_url"),
        ("tool_eval_bench.adapters.wire_format", "gemini_models_url"),
        ("tool_eval_bench.adapters.http_retry", "MAX_PRE_EVENT_CHARS"),
        ("tool_eval_bench.adapters.http_retry", "_SseRetryRequired"),
        ("tool_eval_bench.adapters.anthropic", "_SamplingRetry"),
        ("tool_eval_bench.adapters.openai_compat", "_ParameterFallbackRetry"),
    )
    for module_name, attr in absent:
        mod = importlib.import_module(module_name)
        assert not hasattr(mod, attr), f"{module_name}.{attr} should stay removed"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_max_tokens_fallback_retries_once_on_repeated_4xx(stream: bool) -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        return httpx.Response(400, json={"error": {"message": "prompt rejected"}})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    try:
        res = await adapter.chat_completion(
            model="o-test",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000/v1",
            max_tokens=33,
            stream=stream,
        )
        assert res.transport_error_status == 400
        assert "prompt rejected" in res.content
        assert len(seen) == 2
        assert seen[0]["max_tokens"] == 33 and "max_completion_tokens" not in seen[0]
        assert seen[1]["max_completion_tokens"] == 33 and "max_tokens" not in seen[1]

        # Cached endpoint sends max_completion_tokens directly without invoking fallback.
        res2 = await adapter.chat_completion(
            model="o-test",
            messages=[{"role": "user", "content": "hi again"}],
            base_url="http://localhost:8000/v1",
            max_tokens=33,
            stream=stream,
        )
        assert res2.transport_error_status == 400
        assert len(seen) == 3
        assert seen[2]["max_completion_tokens"] == 33 and "max_tokens" not in seen[2]
    finally:
        await adapter.aclose()


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        ({"error": None}, None),
        ({"choices": []}, None),
        ({"error": "plain failure"}, (500, "plain failure")),
        ({"error": {"code": 400, "message": "bad req"}}, (400, "bad req")),
        ({"error": {"code": 401, "message": "unauthorized"}}, (401, "unauthorized")),
        ({"error": {"code": 422, "message": "unprocessable"}}, (422, "unprocessable")),
        ({"error": {"code": 429, "message": "rate limit"}}, (429, "rate limit")),
        ({"error": {"code": 503, "message": "unavailable"}}, (503, "unavailable")),
        (
            {"error": {"code": "context_length_exceeded", "message": "too long"}},
            (500, "too long"),
        ),
        (
            {
                "error": {
                    "code": "context_length_exceeded",
                    "type": "invalid_request_error",
                    "message": "too long",
                }
            },
            (400, "too long"),
        ),
        ({"error": {"code": True, "message": "bool true"}}, (500, "bool true")),
        ({"error": {"code": False, "message": "bool false"}}, (500, "bool false")),
        ({"error": {"code": 0, "message": "zero"}}, (500, "zero")),
        ({"error": {"code": 200, "message": "ok code"}}, (500, "ok code")),
        ({"error": {"code": 999, "message": "out of range"}}, (500, "out of range")),
        (
            {"error": {"code": 200, "type": "invalid_request_error", "message": "fallback 400"}},
            (400, "fallback 400"),
        ),
    ],
)
def test_completion_stream_error_preserves_http_status_codes(
    chunk: dict[str, object], expected: tuple[int, str] | None
) -> None:
    from tool_eval_bench.utils.openai_compat import completion_stream_error

    assert completion_stream_error(chunk) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected_infra"),
    [
        (400, False),
        (429, True),
    ],
)
async def test_openai_stream_http200_sse_error_preserves_status_and_infra_flag(
    code: int, expected_infra: bool
) -> None:
    payload = json.dumps({"error": {"code": code, "message": f"stream err {code}"}})
    sse_body = f"data: {payload}\n\n".encode()
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(  # noqa: SLF001
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=sse_body, headers={"content-type": "text/event-stream"}
            )
        )
    )
    try:
        res = await adapter.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000/v1",
            stream=True,
        )
        assert res.transport_error_status == code
        assert res.transport_error_is_infrastructure is expected_infra
        assert f"[server error {code}]" in res.content
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_adapter_sampling_and_chained_max_tokens_fallback_caching(
    stream: bool,
) -> None:
    def _ok_response(text: str) -> httpx.Response:
        if stream:
            return httpx.Response(
                200,
                content=_sse_lines(json.dumps({"choices": [{"delta": {"content": text}}]})),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    # 1. Standalone temperature 400 recovers in 2 attempts and caches the endpoint.
    standalone_seen: list[dict[str, object]] = []

    def standalone_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        standalone_seen.append(body)
        if any(k in body for k in ("temperature", "top_p", "top_k")):
            return httpx.Response(
                400,
                json={"error": {"message": "temperature only the default (1) is supported"}},
            )
        return _ok_response("ok-standalone")

    ad1 = OpenAICompatibleAdapter()
    ad1._client = httpx.AsyncClient(transport=httpx.MockTransport(standalone_handler))  # noqa: SLF001
    try:
        r1 = await ad1.chat_completion(
            model="proxy-temp",
            messages=[{"role": "user", "content": "t1"}],
            base_url="http://localhost:8000/v1",
            extra_params={"top_p": 0.9, "top_k": 40},
            stream=stream,
        )
        assert r1.content == "ok-standalone"
        assert len(standalone_seen) == 2
        assert "temperature" in standalone_seen[0]
        assert not any(k in standalone_seen[1] for k in ("temperature", "top_p", "top_k"))

        r2 = await ad1.chat_completion(
            model="proxy-temp",
            messages=[{"role": "user", "content": "t2"}],
            base_url="http://localhost:8000/v1",
            extra_params={"top_p": 0.9},
            stream=stream,
        )
        assert r2.content == "ok-standalone"
        assert len(standalone_seen) == 3
        assert not any(k in standalone_seen[2] for k in ("temperature", "top_p", "top_k"))
    finally:
        await ad1.aclose()

    # 2. Chained max_tokens -> temperature 400 recovers in 3 attempts and caches both.
    chained_seen: list[dict[str, object]] = []

    def chained_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        chained_seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens."
                    }
                },
            )
        if "temperature" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "temperature must be default (1)"}},
            )
        return _ok_response("ok-chained")

    ad2 = OpenAICompatibleAdapter()
    ad2._client = httpx.AsyncClient(transport=httpx.MockTransport(chained_handler))  # noqa: SLF001
    try:
        rc1 = await ad2.chat_completion(
            model="o3-test",
            messages=[{"role": "user", "content": "c1"}],
            base_url="http://localhost:8000/v1",
            max_tokens=77,
            stream=stream,
        )
        assert rc1.content == "ok-chained"
        assert len(chained_seen) == 3
        assert "max_tokens" in chained_seen[0] and "temperature" in chained_seen[0]
        assert "max_completion_tokens" in chained_seen[1] and "temperature" in chained_seen[1]
        assert "max_completion_tokens" in chained_seen[2] and "temperature" not in chained_seen[2]

        # Subsequent turn sends max_completion_tokens without temperature on the first try.
        rc2 = await ad2.chat_completion(
            model="o3-test",
            messages=[{"role": "user", "content": "c2"}],
            base_url="http://localhost:8000/v1",
            max_tokens=77,
            stream=stream,
        )
        assert rc2.content == "ok-chained"
        assert len(chained_seen) == 4
        assert "max_completion_tokens" in chained_seen[3] and "temperature" not in chained_seen[3]
    finally:
        await ad2.aclose()
