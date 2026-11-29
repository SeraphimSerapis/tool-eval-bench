"""Tests for the OpenAI-compatible adapter layer.

TEST-01: Tests SSE streaming, _normalize_tool_calls, _parse_response,
connection reuse, and error handling — all using deterministic mocks
without needing a real server.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from tool_eval_bench.adapters.openai_compat import (
    OpenAICompatibleAdapter,
    _normalize_tool_calls,
    _repair_streamed_tool_args,
)
from tool_eval_bench.adapters.systemone import SystemOneAdapter
from tool_eval_bench.domain.decision import YesNoQuestion
from tool_eval_bench.runner.orchestrator import _assistant_message

# ---------------------------------------------------------------------------
# _normalize_tool_calls — unit tests
# ---------------------------------------------------------------------------


class TestNormalizeToolCalls:
    def test_none_returns_empty(self) -> None:
        assert _normalize_tool_calls(None) == []

    def test_empty_list_returns_empty(self) -> None:
        assert _normalize_tool_calls([]) == []

    def test_basic_tool_call(self) -> None:
        raw = [
            {
                "id": "call_1",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "Berlin"}',
                },
            }
        ]
        result = _normalize_tool_calls(raw)
        assert len(result) == 1
        assert result[0].id == "call_1"
        assert result[0].name == "get_weather"
        assert result[0].arguments_str == '{"location": "Berlin"}'
        assert result[0].arguments == {"location": "Berlin"}

    def test_dict_arguments_serialized(self) -> None:
        """When arguments is a dict (not a string), it should be JSON-serialized."""
        raw = [
            {
                "id": "call_2",
                "function": {
                    "name": "calculator",
                    "arguments": {"expression": "2+2"},
                },
            }
        ]
        result = _normalize_tool_calls(raw)
        assert isinstance(result[0].arguments_str, str)
        parsed = json.loads(result[0].arguments_str)
        assert parsed == {"expression": "2+2"}

    def test_missing_fields_have_defaults(self) -> None:
        """Missing id → auto-generated, missing name → 'unknown_tool'."""
        raw = [{"function": {}}]
        result = _normalize_tool_calls(raw)
        assert result[0].id == "tool_call_1"
        assert result[0].name == "unknown_tool"
        assert result[0].arguments_str == "{}"

    def test_multiple_tool_calls(self) -> None:
        raw = [
            {"id": "c1", "function": {"name": "a", "arguments": "{}"}},
            {"id": "c2", "function": {"name": "b", "arguments": "{}"}},
            {"id": "c3", "function": {"name": "c", "arguments": "{}"}},
        ]
        result = _normalize_tool_calls(raw)
        assert len(result) == 3
        assert [r.name for r in result] == ["a", "b", "c"]

    def test_null_function_field(self) -> None:
        """function=null should be treated as empty, not crash. (GH-12 hardening)"""
        raw = [{"id": "c1", "function": None}]
        result = _normalize_tool_calls(raw)
        assert len(result) == 1
        assert result[0].name == "unknown_tool"
        assert result[0].arguments_str == "{}"

    def test_preserves_provider_extra_content(self) -> None:
        signature = {"google": {"thought_signature": "sig-a"}}
        raw = [
            {
                "id": "call_1",
                "extra_content": signature,
                "function": {"name": "get_weather", "arguments": "{}"},
            }
        ]
        result = _normalize_tool_calls(raw)
        assert result[0].extra_content == signature


# ---------------------------------------------------------------------------
# _parse_response — unit tests
# ---------------------------------------------------------------------------


class TestParseResponse:
    def test_basic_text_response(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "content": "Hello, world!",
                        "role": "assistant",
                    }
                }
            ]
        }
        result = OpenAICompatibleAdapter._parse_response(data, 42.0)
        assert result.content == "Hello, world!"
        assert result.tool_calls == []
        assert result.elapsed_ms == 42.0
        assert result.reasoning is None

    def test_tool_call_response(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location":"NYC"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        result = OpenAICompatibleAdapter._parse_response(data, 10.0)
        assert result.content == ""
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "get_weather"

    def test_preserves_gemini_signature_when_rebuilding_assistant_message(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "extra_content": {"google": {"thought_signature": "sig-a"}},
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        }
        result = OpenAICompatibleAdapter._parse_response(data, 10.0)
        rebuilt = _assistant_message(result)
        assert rebuilt["tool_calls"][0]["extra_content"] == {
            "google": {"thought_signature": "sig-a"}
        }

    def test_list_content_joined(self) -> None:
        """Some providers return content as a list of parts."""
        data = {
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
        }
        result = OpenAICompatibleAdapter._parse_response(data, 5.0)
        assert "Hello" in result.content
        assert "world!" in result.content

    def test_reasoning_content(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "content": "Answer",
                        "reasoning_content": "I thought about it",
                    }
                }
            ]
        }
        result = OpenAICompatibleAdapter._parse_response(data, 1.0)
        assert result.reasoning == "I thought about it"

    def test_preserves_reasoning_content_in_tool_history(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": "I need to look up the weather.",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location":"Hangzhou"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        result = OpenAICompatibleAdapter._parse_response(data, 1.0)

        rebuilt = _assistant_message(result)

        assert rebuilt["reasoning_content"] == "I need to look up the weather."

    def test_does_not_replay_reasoning_content_on_final_answer(self) -> None:
        data = {
            "choices": [
                {
                    "message": {
                        "content": "Answer",
                        "reasoning_content": "Share the weather result.",
                    }
                }
            ]
        }
        result = OpenAICompatibleAdapter._parse_response(data, 1.0)

        rebuilt = _assistant_message(result)

        assert "reasoning_content" not in rebuilt
        assert "tool_calls" not in rebuilt

    def test_does_not_add_reasoning_when_absent(self) -> None:
        data = {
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
        }
        result = OpenAICompatibleAdapter._parse_response(data, 1.0)

        rebuilt = _assistant_message(result)

        assert "reasoning_content" not in rebuilt

    def test_empty_choices(self) -> None:
        """Missing choices gracefully returns empty content."""
        result = OpenAICompatibleAdapter._parse_response({}, 1.0)
        assert result.content == ""
        assert result.tool_calls == []

    def test_malformed_choices(self) -> None:
        data = {"choices": []}
        result = OpenAICompatibleAdapter._parse_response(data, 1.0)
        assert result.content == ""

    def test_null_usage_field(self) -> None:
        """usage=null should not crash token extraction. (GH-12 hardening)"""
        data = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": None,
        }
        result = OpenAICompatibleAdapter._parse_response(data, 1.0)
        assert result.content == "ok"
        assert result.prompt_tokens is None
        assert result.completion_tokens is None


# ---------------------------------------------------------------------------
# Adapter — non-stream request via mock transport
# ---------------------------------------------------------------------------


def _mock_non_stream_response(request: httpx.Request) -> httpx.Response:
    """Mock transport handler that returns a valid chat completion."""
    body = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["temperature"] == 0.0

    response_data = {
        "choices": [
            {
                "message": {
                    "content": "Mock response",
                    "role": "assistant",
                }
            }
        ]
    }
    return httpx.Response(200, json=response_data)


def _mock_error_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": "Internal Server Error"})


@pytest.mark.asyncio
async def test_non_stream_request() -> None:
    """Adapter sends correct payload and parses the response."""
    adapter = OpenAICompatibleAdapter()
    transport = httpx.MockTransport(_mock_non_stream_response)
    adapter._client = httpx.AsyncClient(transport=transport)

    result = await adapter.chat_completion(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        base_url="http://localhost:8000",
    )

    assert result.content == "Mock response"
    assert result.elapsed_ms > 0
    await adapter.aclose()


@pytest.mark.asyncio
async def test_error_response_raises() -> None:
    """HTTP 500 should raise an exception."""
    adapter = OpenAICompatibleAdapter()
    transport = httpx.MockTransport(_mock_error_response)
    adapter._client = httpx.AsyncClient(transport=transport)

    with pytest.raises(httpx.HTTPStatusError):
        await adapter.chat_completion(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
            base_url="http://localhost:8000",
        )
    await adapter.aclose()


@pytest.mark.asyncio
async def test_api_key_sent_in_header() -> None:
    """When api_key is provided, Authorization header must be present."""

    def check_auth(request: httpx.Request) -> httpx.Response:
        assert "Authorization" in request.headers
        assert request.headers["Authorization"] == "Bearer test-key-123"
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(check_auth))

    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        api_key="test-key-123",
    )
    await adapter.aclose()


@pytest.mark.asyncio
async def test_no_auth_header_without_key() -> None:
    """Without api_key, no Authorization header should be sent."""

    def check_no_auth(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(check_no_auth))

    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
    )
    await adapter.aclose()


@pytest.mark.asyncio
async def test_tools_included_in_payload() -> None:
    """When tools are provided, payload must include tools, tool_choice, parallel_tool_calls."""

    def check_tools(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "tools" in body
        assert body["tool_choice"] == "auto"
        assert body["parallel_tool_calls"] is True
        assert len(body["tools"]) == 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(check_tools))

    tools = [{"type": "function", "function": {"name": "test_tool"}}]
    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        tools=tools,
    )
    await adapter.aclose()


# ---------------------------------------------------------------------------
# Connection reuse
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_reused() -> None:
    """The internal client should be lazily created and reused."""
    adapter = OpenAICompatibleAdapter()
    assert adapter._client is None

    c1 = adapter._get_client()
    c2 = adapter._get_client()
    assert c1 is c2  # same instance

    await adapter.aclose()
    assert adapter._client is None

    # After close, a new client is created
    c3 = adapter._get_client()
    assert c3 is not c1
    await adapter.aclose()


# ---------------------------------------------------------------------------
# 4xx graceful error handling
# ---------------------------------------------------------------------------


def _mock_4xx_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(422, json={"error": "Unprocessable Entity"})


@pytest.mark.asyncio
async def test_4xx_returns_graceful_result() -> None:
    """HTTP 4xx should be handled gracefully, returning a ChatCompletionResult."""
    adapter = OpenAICompatibleAdapter()
    transport = httpx.MockTransport(_mock_4xx_response)
    adapter._client = httpx.AsyncClient(transport=transport)

    result = await adapter.chat_completion(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        base_url="http://localhost:8000",
    )

    assert "[server error 422]" in result.content
    assert result.tool_calls == []
    assert result.elapsed_ms > 0
    await adapter.aclose()


@pytest.mark.asyncio
async def test_sampler_initialization_4xx_is_marked_as_infrastructure() -> None:
    """llama.cpp can reject generated grammars before inference starts."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": "Failed to initialize samplers: failed to parse grammar",
                    "type": "invalid_request_error",
                }
            },
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "return JSON"}],
        base_url="http://localhost:8080",
        response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
    )

    assert result.transport_error_status == 400
    assert result.transport_error_is_infrastructure
    await adapter.aclose()


# ---------------------------------------------------------------------------
# response_format and extra_params
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_response_format_included_in_payload() -> None:
    """When response_format is provided, it must appear in the payload."""

    def check_format(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "response_format" in body
        assert body["response_format"]["type"] == "json_object"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(check_format))

    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        response_format={"type": "json_object"},
    )
    await adapter.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_rejected_response_format_is_not_a_warning(caplog, stream: bool) -> None:
    """The orchestrator retries a rejected response_format, so it must not warn."""

    def reject(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "response_format unavailable"}})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(reject))
    with caplog.at_level("DEBUG", logger="tool_eval_bench.adapters.openai_compat"):
        for response_format in ({"type": "json_object"}, None):
            result = await adapter.chat_completion(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                base_url="http://localhost:8000",
                stream=stream,
                response_format=response_format,
            )
            assert result.transport_error_status == 400
    await adapter.aclose()

    levels = [r.levelname for r in caplog.records if "returned 400" in r.getMessage()]
    assert levels == ["DEBUG", "WARNING"]


@pytest.mark.asyncio
async def test_retries_with_max_completion_tokens_and_caches_capability() -> None:
    bodies: list[dict] = []

    def reject_legacy_field(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(reject_legacy_field))

    for _ in range(2):
        result = await adapter.chat_completion(
            model="new-token-field-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=123,
            base_url="http://localhost:8000",
        )
        assert result.content == "ok"

    assert len(bodies) == 3
    assert bodies[0]["max_tokens"] == 123
    assert "max_completion_tokens" not in bodies[0]
    assert [body["max_completion_tokens"] for body in bodies[1:]] == [123, 123]
    assert all("max_tokens" not in body for body in bodies[1:])
    await adapter.aclose()


@pytest.mark.asyncio
async def test_transient_retry_keeps_negotiated_token_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.adapters import http_retry

    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        if len(bodies) == 2:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *args: 0.0)
    adapter = OpenAICompatibleAdapter(max_retries=1)
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=88,
        base_url="http://localhost:8000",
    )

    assert result.content == "ok"
    assert len(bodies) == 3
    assert "max_tokens" in bodies[0]
    assert all(body.get("max_completion_tokens") == 88 for body in bodies[1:])
    assert all("max_tokens" not in body for body in bodies[1:])
    await adapter.aclose()


@pytest.mark.asyncio
async def test_extra_params_merged_into_payload() -> None:
    """Extra params should be merged into the request payload."""

    def check_extra(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["seed"] == 42
        assert body["top_p"] == 0.9
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(check_extra))

    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        extra_params={"seed": 42, "top_p": 0.9},
    )
    await adapter.aclose()


@pytest.mark.asyncio
async def test_explicit_max_completion_tokens_suppresses_legacy_default() -> None:
    def check_extra(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["max_completion_tokens"] == 77
        assert "max_tokens" not in body
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(check_extra))
    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        extra_params={"max_completion_tokens": 77},
    )
    await adapter.aclose()


# ---------------------------------------------------------------------------
# SSE streaming tests
# ---------------------------------------------------------------------------


def _sse_lines(*events: str, done: bool = True) -> str:
    """Build an SSE response body from a list of JSON-encodable event strings."""
    lines = []
    for ev in events:
        lines.append(f"data: {ev}\n\n")
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines)


def _mock_stream_transport(sse_body: str, status: int = 200):
    """Create a mock transport that returns an SSE stream."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            content=sse_body.encode(),
            headers={"content-type": "text/event-stream"},
        )

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_stream_basic_content() -> None:
    """Streaming should accumulate content from multiple chunks."""
    chunks = [
        json.dumps({"choices": [{"delta": {"content": "Hello"}}]}),
        json.dumps({"choices": [{"delta": {"content": " world"}}]}),
        json.dumps({"choices": [{"delta": {"content": "!"}}]}),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "Hello world!"
    assert result.tool_calls == []
    assert result.elapsed_ms > 0
    assert result.ttft_ms is not None
    assert result.ttft_ms > 0
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_captures_finish_reason() -> None:
    """A turn the ceiling cut short reports finish_reason=length."""
    chunks = [
        json.dumps({"choices": [{"delta": {"reasoning_content": "thinking"}}]}),
        json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}),
    ]
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(_sse_lines(*chunks)))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == ""
    assert result.reasoning == "thinking"
    assert result.finish_reason == "length"
    await adapter.aclose()


def test_non_stream_parse_captures_finish_reason() -> None:
    result = OpenAICompatibleAdapter._parse_response(
        {"choices": [{"message": {"content": "56"}, "finish_reason": "stop"}]}, elapsed_ms=1.0
    )
    assert result.finish_reason == "stop"
    assert OpenAICompatibleAdapter._parse_response({"choices": []}, 1.0).finish_reason is None


@pytest.mark.asyncio
async def test_stream_tool_calls() -> None:
    """Streaming should accumulate tool calls from delta chunks."""
    chunks = [
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_1",
                                    "function": {"name": "get_weather", "arguments": '{"loc'},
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
                                {"index": 0, "function": {"arguments": 'ation": "NYC"}'}}
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments_str == '{"location": "NYC"}'
    assert result.tool_calls[0].id == "tc_1"
    assert result.ttft_ms is not None
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_reasoning_content() -> None:
    """Streaming should capture reasoning_content from deltas."""
    chunks = [
        json.dumps({"choices": [{"delta": {"reasoning_content": "Let me think..."}}]}),
        json.dumps({"choices": [{"delta": {"content": "The answer is 42"}}]}),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "The answer is 42"
    assert result.reasoning == "Let me think..."
    assert result.ttft_ms is not None
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_reasoning_only_starts_ttft() -> None:
    """A reasoning-only stream still has a first generated token."""
    body = _sse_lines(
        json.dumps({"choices": [{"delta": {"reasoning": "Thinking..."}}]}),
    )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == ""
    assert result.reasoning == "Thinking..."
    assert result.ttft_ms is not None
    await adapter.aclose()


@pytest.mark.asyncio
async def test_empty_reasoning_does_not_start_ttft() -> None:
    """Empty reasoning metadata is not generated output."""
    body = _sse_lines(json.dumps({"choices": [{"delta": {"reasoning": ""}}]}))

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.reasoning is None
    assert result.ttft_ms is None
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_preserves_reasoning_content_in_tool_history() -> None:
    """Streamed first-turn tool calls must still round-trip reasoning_content."""
    chunks = [
        json.dumps({"choices": [{"delta": {"reasoning_content": "Look up Hangzhou."}}]}),
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_1",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"location":"Hangzhou"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    rebuilt = _assistant_message(result)

    assert result.reasoning == "Look up Hangzhou."
    assert rebuilt["reasoning_content"] == "Look up Hangzhou."
    assert rebuilt["tool_calls"][0]["function"]["name"] == "get_weather"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_usage_extraction() -> None:
    """Streaming should extract token usage from the final chunk."""
    chunks = [
        json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
        json.dumps({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_requests_usage_by_default() -> None:
    """Streaming asks compatible servers to include the final usage chunk."""
    request_bodies: list[dict] = []
    body = _sse_lines(
        json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
        json.dumps({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=body.encode(),
            headers={"content-type": "text/event-stream"},
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert request_bodies[0]["stream_options"] == {"include_usage": True}
    assert result.prompt_tokens == 2
    assert result.completion_tokens == 1
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_preserves_explicit_stream_options() -> None:
    """Caller-supplied stream options take precedence over defaults."""
    stream_options = {"include_usage": False, "custom_option": "preserve"}
    request_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=_sse_lines(
                json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
            ).encode(),
            headers={"content-type": "text/event-stream"},
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        extra_params={"stream_options": stream_options},
        stream=True,
    )

    assert request_bodies[0]["stream_options"] == stream_options
    assert stream_options == {"include_usage": False, "custom_option": "preserve"}
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_malformed_json_skipped() -> None:
    """Malformed JSON chunks in a stream should be silently skipped."""
    body = _sse_lines(
        "not valid json",
        json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
    )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "ok"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_empty_choices_skipped() -> None:
    """Chunks with empty choices should be skipped."""
    body = _sse_lines(
        json.dumps({"choices": []}),
        json.dumps({"choices": [{"delta": {"content": "data"}}]}),
    )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "data"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_5xx_raises() -> None:
    """HTTP 500 on a stream should raise HTTPStatusError."""
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport("", status=500))

    with pytest.raises(httpx.HTTPStatusError):
        await adapter.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            stream=True,
        )
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_retries_with_max_completion_tokens() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "max_tokens" in body:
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

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=55,
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "ok"
    assert len(bodies) == 2
    assert bodies[1]["max_completion_tokens"] == 55
    assert "max_tokens" not in bodies[1]
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_4xx_returns_graceful_result() -> None:
    """HTTP 4xx on a stream should be handled gracefully."""
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport("", status=422))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert "[server error 422]" in result.content
    assert result.tool_calls == []
    assert not result.transport_error_is_infrastructure
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_sampler_initialization_4xx_is_marked_as_infrastructure() -> None:
    """Streaming and non-streaming requests classify the same llama.cpp error."""
    body = json.dumps(
        {
            "error": {
                "code": 400,
                "message": "FAILED TO INITIALIZE SAMPLERS: failed to parse grammar",
                "type": "invalid_request_error",
            }
        }
    )
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body, status=400))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "return JSON"}],
        base_url="http://localhost:8080",
        stream=True,
    )

    assert result.transport_error_status == 400
    assert result.transport_error_is_infrastructure
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_multiple_tool_calls() -> None:
    """Streaming should handle multiple concurrent tool calls via index."""
    chunks = [
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_a",
                                    "function": {"name": "func_a", "arguments": "{}"},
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
                                {
                                    "index": 1,
                                    "id": "tc_b",
                                    "function": {"name": "func_b", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].name == "func_a"
    assert result.tool_calls[0].id == "tc_a"
    assert result.tool_calls[1].name == "func_b"
    assert result.tool_calls[1].id == "tc_b"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_parallel_tool_calls_without_indices() -> None:
    """Gemini identifies parallel calls by id and omits numeric indices."""
    chunks = [
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "id": "tc_a",
                                    "extra_content": {"google": {"thought_signature": "sig-a"}},
                                    "function": {
                                        "name": "func_a",
                                        "arguments": '{"x":',
                                    },
                                },
                                {
                                    "id": "tc_b",
                                    "function": {
                                        "name": "func_b",
                                        "arguments": '{"y":',
                                    },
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
                                {
                                    "id": "tc_a",
                                    "function": {"arguments": "1}"},
                                },
                                {
                                    "id": "tc_b",
                                    "function": {"arguments": "2}"},
                                },
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(_sse_lines(*chunks)))

    result = await adapter.chat_completion(
        model="gemini-3-flash",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert [(tc.id, tc.name, tc.arguments) for tc in result.tool_calls] == [
        ("tc_a", "func_a", {"x": 1}),
        ("tc_b", "func_b", {"y": 2}),
    ]
    assert result.tool_calls[0].extra_content == {"google": {"thought_signature": "sig-a"}}
    await adapter.aclose()


# ---------------------------------------------------------------------------
# Regression tests for issue #12: null values in SSE delta chunks (SGLang)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_null_choices_skipped() -> None:
    """Chunks with choices=null (SGLang) should be skipped, not crash. (GH-12)"""
    chunks = [
        json.dumps({"choices": None}),
        json.dumps({"choices": [{"delta": {"content": "hello"}}]}),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "hello"
    assert result.tool_calls == []
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_null_delta_skipped() -> None:
    """Chunks with delta=null (SGLang) should be skipped, not crash. (GH-12)"""
    chunks = [
        json.dumps({"choices": [{"delta": None}]}),
        json.dumps({"choices": [{"delta": {"content": "world"}}]}),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "world"
    assert result.tool_calls == []
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_null_tool_calls_skipped() -> None:
    """Chunks with tool_calls=null (SGLang) should be skipped, not crash. (GH-12)"""
    chunks = [
        json.dumps({"choices": [{"delta": {"tool_calls": None}}]}),
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_1",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"location": "Berlin"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].id == "tc_1"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_all_nulls_sglang_style() -> None:
    """Full SGLang-style stream: null choices, null delta, null tool_calls mixed. (GH-12)"""
    chunks = [
        json.dumps({"choices": None}),
        json.dumps({"choices": [{"delta": None}]}),
        json.dumps({"choices": [{"delta": {"content": None, "tool_calls": None}}]}),
        json.dumps({"choices": [{"delta": {"content": "ok"}}]}),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "ok"
    assert result.tool_calls == []
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_null_function_in_tool_call_delta() -> None:
    """Tool call delta with function=null should not crash. (GH-12 hardening)"""
    chunks = [
        json.dumps(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tc_1", "function": None}]}}]}
        ),
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "name": "search",
                                        "arguments": '{"q": "test"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "search"
    assert result.tool_calls[0].id == "tc_1"
    await adapter.aclose()


# ---------------------------------------------------------------------------
# Stream-interval > 1: truncated tool-call arguments (GH-18)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_truncated_tool_args_missing_brace() -> None:
    """Tool-call arguments with missing closing brace should be repaired (GH-18).

    When --stream-interval > 1, vLLM may batch tokens such that the closing
    brace of a tool-call's JSON arguments is missing from the final stream
    chunk.  The adapter should repair the truncated JSON.
    """
    chunks = [
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_1",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"location": "NYC"',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"
    # The missing closing brace should have been repaired
    assert result.tool_calls[0].arguments_str == '{"location": "NYC"}'
    assert result.tool_calls[0].arguments == {"location": "NYC"}
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_truncated_tool_args_unbalanced_quotes() -> None:
    """Tool-call arguments with unbalanced quotes should be repaired (GH-18)."""
    chunks = [
        json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc_1",
                                    "function": {
                                        "name": "search",
                                        "arguments": '{"query": "test',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ),
    ]
    body = _sse_lines(*chunks)

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))

    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "search"
    # Repair should close the quote and brace
    parsed = json.loads(result.tool_calls[0].arguments_str)
    assert parsed == {"query": "test"}
    await adapter.aclose()


def test_repair_streamed_tool_args_valid_json() -> None:
    """Already-valid JSON should be returned unchanged."""
    from tool_eval_bench.adapters.openai_compat import _repair_streamed_tool_args

    assert _repair_streamed_tool_args('{"a": 1}') == '{"a": 1}'
    assert _repair_streamed_tool_args("") == "{}"
    assert _repair_streamed_tool_args("  ") == "{}"


def test_repair_streamed_tool_args_missing_brace() -> None:
    """Missing closing brace should be repaired."""
    from tool_eval_bench.adapters.openai_compat import _repair_streamed_tool_args

    result = _repair_streamed_tool_args('{"key": "value"')
    assert json.loads(result) == {"key": "value"}


def test_repair_streamed_tool_args_nested() -> None:
    """Nested JSON with missing braces should be repaired."""
    from tool_eval_bench.adapters.openai_compat import _repair_streamed_tool_args

    result = _repair_streamed_tool_args('{"outer": {"inner": 1')
    assert json.loads(result) == {"outer": {"inner": 1}}


def test_repair_streamed_tool_args_tracks_nested_arrays_and_string_punctuation() -> None:
    """Only structural delimiters outside strings should affect repair."""
    from tool_eval_bench.adapters.openai_compat import _repair_streamed_tool_args

    result = _repair_streamed_tool_args('{"items": [{"text": "a ] }", "n": 1')
    assert json.loads(result) == {"items": [{"text": "a ] }", "n": 1}]}


@pytest.mark.asyncio
async def test_stream_json_200_is_parsed_when_endpoint_ignores_stream() -> None:
    """A valid JSON 200 must not become an empty streamed completion."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "non-streamed"}}]},
        )

    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "non-streamed"
    assert result.tool_calls == []
    assert result.ttft_ms is None
    await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_accepts_sse_data_without_space() -> None:
    """The optional space after the SSE ``data:`` field is not required."""
    body = 'data:{"choices":[{"delta":{"content":"ok"}}]}\n\ndata:[DONE]\n\n'
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))
    result = await adapter.chat_completion(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://localhost:8000",
        stream=True,
    )

    assert result.content == "ok"
    await adapter.aclose()


# ---------------------------------------------------------------------------
# Stream edge cases from non-OpenAI servers
# ---------------------------------------------------------------------------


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


async def _stream(body: str):
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(transport=_mock_stream_transport(body))
    try:
        return await adapter.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://localhost:8000",
            stream=True,
        )
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_stream_llamacpp_error_field_is_a_transport_error() -> None:
    """llama-server before ggml-org/llama.cpp#16109 sends ``error:``, not ``data:``."""
    partial = _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city":')
    body = (
        f"data: {partial}\n\n"
        'error: {"code":500,"message":"Failed to decode the batch","type":"server_error"}\n\n'
    )

    result = await _stream(body)

    assert result.transport_error_status == 500
    assert result.transport_error_is_infrastructure is True
    assert "Failed to decode the batch" in result.content
    assert result.tool_calls == []


@pytest.mark.asyncio
async def test_stream_llamacpp_context_overflow_stays_infrastructure() -> None:
    """The payload's integer ``code`` is not trusted: llama.cpp gives a context
    overflow code 400, and grading that as the model's answer would be wrong."""
    body = (
        'error: {"code":400,"message":"request exceeds the context size",'
        '"type":"exceed_context_size_error"}\n\n'
    )

    result = await _stream(body)

    assert result.transport_error_status == 500
    assert result.transport_error_is_infrastructure is True


@pytest.mark.asyncio
async def test_stream_error_field_that_is_not_json_is_still_an_error() -> None:
    result = await _stream("error: backend crashed\n\n")

    assert result.transport_error_status == 500
    assert "backend crashed" in result.content


@pytest.mark.asyncio
async def test_stream_other_sse_fields_and_non_object_data_are_ignored() -> None:
    body = 'event: ping\n\n: keep-alive\n\ndata: 5\n\ndata: "text"\n\n' + _sse_lines(
        json.dumps({"choices": [{"delta": {"content": "ok"}}]})
    )

    result = await _stream(body)

    assert result.content == "ok"
    assert result.transport_error_status is None


@pytest.mark.asyncio
async def test_stream_length_stop_keeps_truncated_tool_args_malformed() -> None:
    """A ``length`` stop is real truncation; repairing it would invent a valid call."""
    body = _sse_lines(
        _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city": "San Fr'),
        _finish_chunk("length"),
    )

    result = await _stream(body)

    assert result.finish_reason == "length"
    assert result.tool_calls[0].arguments_str == '{"city": "San Fr'
    assert result.tool_calls[0].arguments == {}


@pytest.mark.asyncio
async def test_stream_tool_calls_stop_still_repairs_missing_brace() -> None:
    """GH-18 repair still applies when the stream finished normally."""
    body = _sse_lines(
        _tool_call_chunk(call_id="c1", name="get_weather", arguments='{"city": "Paris"'),
        _finish_chunk("tool_calls"),
    )

    result = await _stream(body)

    assert result.tool_calls[0].arguments == {"city": "Paris"}


@pytest.mark.asyncio
async def test_stream_parallel_calls_sharing_index_zero_stay_separate() -> None:
    """Ollama's legacy parser tags every parallel call ``index: 0`` (ollama#15497)."""
    body = _sse_lines(
        _tool_call_chunk(call_id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
        _tool_call_chunk(call_id="call_b", name="get_weather", arguments='{"city": "Berlin"}'),
        _finish_chunk("tool_calls"),
    )

    result = await _stream(body)

    assert [(c.id, c.arguments) for c in result.tool_calls] == [
        ("call_a", {"city": "Paris"}),
        ("call_b", {"city": "Berlin"}),
    ]


@pytest.mark.asyncio
async def test_stream_new_id_after_complete_args_splits_without_a_name() -> None:
    body = _sse_lines(
        _tool_call_chunk(call_id="call_a", name="get_weather", arguments='{"city": "Paris"}'),
        _tool_call_chunk(call_id="call_b", arguments='{"city": "Berlin"}'),
    )

    result = await _stream(body)

    assert [c.id for c in result.tool_calls] == ["call_a", "call_b"]
    assert result.tool_calls[1].arguments == {"city": "Berlin"}


@pytest.mark.asyncio
async def test_stream_fragments_without_id_keep_merging() -> None:
    body = _sse_lines(
        _tool_call_chunk(call_id="call_a", name="get_weather", arguments='{"city": '),
        _tool_call_chunk(arguments='"Paris"'),
        _tool_call_chunk(arguments="}"),
    )

    result = await _stream(body)

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].arguments == {"city": "Paris"}


@pytest.mark.asyncio
async def test_stream_fresh_id_on_each_fragment_of_one_call_keeps_merging() -> None:
    """Without a name and with the slot's arguments incomplete, a new id is a fragment."""
    body = _sse_lines(
        _tool_call_chunk(call_id="frag_1", name="get_weather", arguments='{"city": '),
        _tool_call_chunk(call_id="frag_2", arguments='"Paris"}'),
    )

    result = await _stream(body)

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].arguments == {"city": "Paris"}


@pytest.mark.asyncio
async def test_stream_known_id_at_a_shared_index_routes_back_to_its_call() -> None:
    body = _sse_lines(
        _tool_call_chunk(call_id="a", name="get_weather", arguments='{"city": "Paris"'),
        _tool_call_chunk(call_id="b", name="get_weather", arguments='{"city": "Berlin"}'),
        _tool_call_chunk(call_id="a", arguments="}"),
    )

    result = await _stream(body)

    assert [(c.id, c.arguments_str) for c in result.tool_calls] == [
        ("a", '{"city": "Paris"}'),
        ("b", '{"city": "Berlin"}'),
    ]


@pytest.mark.asyncio
async def test_stream_id_less_continuations_follow_the_split_call() -> None:
    """After a split, later deltas for that index belong to the newest call,
    including when the server moves on to an explicit index the split took."""
    body = _sse_lines(
        _tool_call_chunk(call_id="a", name="get_weather"),
        _tool_call_chunk(arguments='{"city": "Paris"}'),
        _tool_call_chunk(call_id="b", name="get_weather"),
        _tool_call_chunk(arguments='{"city": "Berlin"}'),
        _tool_call_chunk(index=1, call_id="c", name="get_weather"),
        _tool_call_chunk(index=1, arguments='{"city": "Rome"}'),
    )

    result = await _stream(body)

    assert [(c.id, c.arguments) for c in result.tool_calls] == [
        ("a", {"city": "Paris"}),
        ("b", {"city": "Berlin"}),
        ("c", {"city": "Rome"}),
    ]


@pytest.mark.asyncio
async def test_stream_id_only_delta_after_complete_args_opens_no_call() -> None:
    body = _sse_lines(
        _tool_call_chunk(call_id="x1", name="get_weather", arguments='{"city": "Paris"}'),
        json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x2"}]}}]}),
    )

    result = await _stream(body)

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].arguments == {"city": "Paris"}


@pytest.mark.asyncio
async def test_malformed_json_warning_redacts_the_url(caplog) -> None:
    adapter = OpenAICompatibleAdapter()
    adapter._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>proxy</html>"))
    )

    with caplog.at_level("WARNING", logger="tool_eval_bench.adapters.openai_compat"):
        result = await adapter.chat_completion(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            base_url="http://user:S3CR3T@10.1.2.3:8000",
        )
    await adapter.aclose()

    assert result.content == "[malformed response]"
    assert "Malformed JSON" in caplog.text
    assert "S3CR3T" not in caplog.text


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
    assert err_parsed.transport_error_status == 500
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

    for broken_prefix in ('{"a": 1,', '{"a": [', '{"a":', '{"items": [1,'):
        buf = SseDataBuffer()
        assert buf.push_data(broken_prefix) is None
        recovered = buf.push_data('{"choices": [{"delta": {"content": "ok"}}]}')
        assert recovered == {"choices": [{"delta": {"content": "ok"}}]}

    # Malformed indented buffer before comma also recovers an indented solo dict.
    buf_comma = SseDataBuffer()
    assert buf_comma.push_data('{"a": 1,') is None
    assert buf_comma.push_data('  {"ok": 1}') == {"ok": 1}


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
