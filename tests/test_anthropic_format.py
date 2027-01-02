"""Anthropic Messages wire format: detection, adapter selection, and translation."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters import http_retry
from tool_eval_bench.adapters.anthropic import (
    AnthropicAdapter,
    _AnthropicStreamAccumulator,
    _apply_extra_params,
    _BlockState,
    _ParsedArgs,
    _RawArgs,
    _RedactedThinkingBlock,
    _StreamingArgs,
    _TextBlock,
    _ThinkingBlock,
    _to_anthropic_messages,
    _to_anthropic_tools,
    _to_output_format,
    _to_tool_choice,
    _ToolUseBlock,
    _UnknownBlock,
)
from tool_eval_bench.adapters.factory import build_adapter
from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
from tool_eval_bench.adapters.requests import minimal_request
from tool_eval_bench.adapters.wire_format import (
    anthropic_messages_url,
    detect_wire_format,
    resolve_wire_format,
)
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.cli.model_probe import _models_request
from tool_eval_bench.domain.adapters import ChatCompletionResult
from tool_eval_bench.domain.scenarios import (
    Category,
    FailureKind,
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioStatus,
)
from tool_eval_bench.runner.orchestrator import _assistant_message, run_scenario
from tool_eval_bench.utils.headers import USER_AGENT
from tool_eval_bench.utils.openai_compat import sampling_retry_payload
from tool_eval_bench.utils.urls import anthropic_models_url

ANTHROPIC_URL = "https://api.anthropic.com"
ZEN_URL = "https://opencode.ai/zen/go/v1/messages"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
    {"type": "function", "function": {"name": "ping", "parameters": {}}},
]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (ANTHROPIC_URL, "anthropic"),
        (f"{ANTHROPIC_URL}/v1", "anthropic"),
        (f"{ANTHROPIC_URL}/v1/chat/completions", "openai"),
        (ZEN_URL, "anthropic"),
        ("http://litellm:4000/v1/messages/", "anthropic"),
        ("https://opencode.ai/zen/v1", "openai"),
    ],
)
def test_detect_wire_format(url: str, expected: str) -> None:
    assert detect_wire_format(url) == expected


@pytest.mark.parametrize(
    "base_url",
    [
        "https://opencode.ai/zen/go",
        "https://opencode.ai/zen/go/",
        "https://opencode.ai/zen/go/v1",
        "https://opencode.ai/zen/go/v1/",
        ZEN_URL,
    ],
)
def test_anthropic_urls_and_format_resolution(base_url: str) -> None:
    assert anthropic_messages_url(base_url) == ZEN_URL


def test_urls_adapter_selection_and_model_listing() -> None:
    assert resolve_wire_format("anthropic", "https://opencode.ai/zen/go") == "anthropic"
    assert resolve_wire_format("openai", ANTHROPIC_URL) == "openai"
    assert (
        anthropic_models_url(ZEN_URL) == "https://opencode.ai/zen/go/v1/models"
        and anthropic_models_url(ANTHROPIC_URL) == f"{ANTHROPIC_URL}/v1/models"
    )
    q = "https://opencode.ai/zen/go/v1?tenant=research"
    assert (
        anthropic_messages_url(q) == "https://opencode.ai/zen/go/v1/messages?tenant=research"
        and anthropic_models_url(q) == "https://opencode.ai/zen/go/v1/models?tenant=research"
    )

    assert isinstance(build_adapter(ZEN_URL), AnthropicAdapter) and isinstance(
        build_adapter("http://localhost:8000/v1", wire_format="anthropic"), AnthropicAdapter
    )
    assert isinstance(build_adapter(ANTHROPIC_URL, wire_format="openai"), OpenAICompatibleAdapter)
    assert isinstance(
        BenchmarkService(repo=None, reporter=None)._adapter_for("anthropic", ZEN_URL),
        AnthropicAdapter,
    )  # noqa: SLF001

    assert _models_request(ZEN_URL, "k", "anthropic") == (
        "https://opencode.ai/zen/go/v1/models",
        {
            "User-Agent": USER_AGENT,
            "anthropic-version": "2023-06-01",
            "x-api-key": "k",
            "Authorization": "Bearer k",
        },
    )
    g_url, g_hdr = _models_request("https://generativelanguage.googleapis.com", "k", "gemini")
    assert g_url.endswith("/v1beta/models") and g_hdr == {
        "User-Agent": USER_AGENT,
        "x-goog-api-key": "k",
    }
    assert _models_request("http://localhost:8000/v1", None, "openai") == (
        "http://localhost:8000/v1/models",
        {"User-Agent": USER_AGENT},
    )
    assert (
        _models_request("https://proxy.example/inference/v1?tenant=research", None, "openai")[0]
        == "https://proxy.example/inference/v1/models?tenant=research"
    )


@pytest.mark.parametrize(
    ("raw_messages", "expected_messages", "expected_system"),
    [
        (
            [
                {"role": "system", "content": "One."},
                {"role": "system", "content": "Two."},
                {"role": "user", "content": "Hi"},
            ],
            [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "One.\n\nTwo.",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "Looking that up.",
                    "tool_calls": [
                        {
                            "id": "toolu_1",
                            "function": {"name": "get_weather", "arguments": '{"city": "Berlin"}'},
                        }
                    ],
                }
            ],
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Looking that up."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "get_weather",
                            "input": {"city": "Berlin"},
                        },
                    ],
                }
            ],
            None,
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "t", "function": {"name": "f", "arguments": "{oops"}}],
                }
            ],
            [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}],
                }
            ],
            None,
        ),
        (
            [
                {"role": "tool", "tool_call_id": "a", "name": "f", "content": '{"ok": true}'},
                {"role": "tool", "tool_call_id": "b", "name": "g", "content": "plain"},
                {"role": "user", "content": "Thanks"},
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "a", "content": '{"ok": true}'},
                        {"type": "tool_result", "tool_use_id": "b", "content": "plain"},
                        {"type": "text", "text": "Thanks"},
                    ],
                }
            ],
            None,
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "Done.",
                    "extra_content": {
                        "anthropic": {
                            "thinking_blocks": [
                                {"type": "thinking", "thinking": "", "signature": "sig=="}
                            ]
                        }
                    },
                    "tool_calls": [{"id": "t", "function": {"name": "f", "arguments": "{}"}}],
                }
            ],
            [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "", "signature": "sig=="},
                        {"type": "text", "text": "Done."},
                        {"type": "tool_use", "id": "t", "name": "f", "input": {}},
                    ],
                }
            ],
            None,
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "Hi",
                    "extra_content": {"google": {"thoughtSignature": "x"}},
                }
            ],
            [{"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}],
            None,
        ),
    ],
)
def test_message_translation(
    raw_messages: list[dict[str, Any]],
    expected_messages: list[dict[str, Any]],
    expected_system: str | None,
) -> None:
    messages, system = _to_anthropic_messages(raw_messages)
    assert system == expected_system and messages == expected_messages


def test_tool_schema_output_format_and_extra_params() -> None:
    converted = _to_anthropic_tools(TOOLS)
    assert converted is not None and converted[0] == {
        "name": "get_weather",
        "description": "Weather lookup",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
    assert (
        converted[1]["input_schema"] == {"type": "object", "properties": {}}
        and _to_anthropic_tools(None) is None
        and _to_anthropic_tools([]) is None
    )

    for ch, exp in [
        ("auto", {"type": "auto"}),
        ("none", {"type": "none"}),
        ("required", {"type": "any"}),
        ("any", {"type": "any"}),
        (None, None),
    ]:
        assert _to_tool_choice(ch, True) == exp
    assert _to_tool_choice({"type": "function", "function": {"name": "f"}}, True) == {
        "type": "tool",
        "name": "f",
    }
    assert _to_tool_choice("auto", False) == {"type": "auto", "disable_parallel_tool_use": True}
    assert _to_tool_choice(None, False) == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    } and _to_tool_choice("none", False) == {"type": "none"}

    fmt = _to_output_format(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "review",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "rating": {"type": "number", "minimum": 0, "maximum": 10},
                        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                    },
                    "required": ["rating"],
                    "additionalProperties": False,
                },
            },
        }
    )
    assert fmt == {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {
                "rating": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["rating"],
            "additionalProperties": False,
        },
    }
    assert _to_output_format({"type": "json_object"}) is None and _to_output_format(None) is None

    p1: dict[str, Any] = {}
    _apply_extra_params(p1, {}, {"top_p": 0.9, "stop": "END", "max_tokens": 12})
    assert p1 == {"top_p": 0.9, "stop_sequences": ["END"], "max_tokens": 12}

    p2: dict[str, Any] = {}
    _apply_extra_params(
        p2, {}, {"top_p": "0.9", "top_k": "40", "stop": "HALT", "stop_sequences": "DONE"}
    )
    assert p2 == {"top_p": "0.9", "top_k": "40", "stop_sequences": ["DONE"]}

    p3: dict[str, Any] = {}
    _apply_extra_params(p3, {}, {"stop": ["A", "B"]})
    assert p3["stop_sequences"] == ["A", "B"]

    p4: dict[str, Any] = {}
    _apply_extra_params(p4, {}, {"chat_template_kwargs": {"enable_thinking": False}})
    assert p4 == {"thinking": {"type": "disabled"}}

    p5: dict[str, Any] = {"output_config": {"format": {"type": "json_schema"}}}
    h5: dict[str, str] = {}
    _apply_extra_params(
        p5,
        h5,
        {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "betas": ["fast-mode-2026-02-01"],
            "unknown": 1,
        },
    )
    assert p5["thinking"] == {"type": "adaptive"} and p5["output_config"] == {
        "format": {"type": "json_schema"},
        "effort": "low",
    }
    assert "unknown" not in p5 and h5["anthropic-beta"] == "fast-mode-2026-02-01"

    base_p = {"model": "m", "temperature": 0.0, "top_p": 0.9}
    assert sampling_retry_payload(base_p, 400, "temperature is not supported") == {"model": "m"}
    assert (
        sampling_retry_payload(base_p, 400, "unrelated error") is None
        and sampling_retry_payload({"model": "m"}, 400, "temperature") is None
        and sampling_retry_payload(base_p, 500, "temperature") is None
    )

    url, req_p, req_h = minimal_request(
        ZEN_URL,
        "claude-opus-5",
        "secret",
        wire_format="anthropic",
        max_tokens=4,
        extra_params={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 1},
    )
    assert url == ZEN_URL and req_p == {
        "model": "claude-opus-5",
        "system": "You are a helpful assistant.",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 4,
        "temperature": 0.0,
        "top_k": 1,
    }
    assert (req_h["x-api-key"], req_h["anthropic-version"], req_h["User-Agent"]) == (
        "secret",
        "2023-06-01",
        USER_AGENT,
    )


def test_response_parsing_variants() -> None:
    text = AnthropicAdapter._parse_response(
        {
            "content": [{"type": "text", "text": "Hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 7, "output_tokens": 3},
        },
        12.0,
    )  # noqa: SLF001
    assert (
        text.content,
        text.finish_reason,
        text.prompt_tokens,
        text.completion_tokens,
        text.message_extra_content,
    ) == ("Hello", "stop", 7, 3, None)

    thinking = {"type": "thinking", "thinking": "Let me check.", "signature": "sig=="}
    tu = AnthropicAdapter._parse_response(
        {
            "content": [
                thinking,
                {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"x": 1}},
            ],
            "stop_reason": "tool_use",
        },
        1.0,
    )  # noqa: SLF001
    assert (tu.content, tu.reasoning, tu.finish_reason) == ("", "Let me check.", "tool_calls")
    assert [(c.id, c.name, c.arguments) for c in tu.tool_calls] == [
        ("toolu_1", "f", {"x": 1})
    ] and tu.message_extra_content == {"anthropic": {"thinking_blocks": [thinking]}}

    redacted = {"type": "redacted_thinking", "data": "opaque"}
    rt = AnthropicAdapter._parse_response(
        {
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig=="},
                redacted,
                {"type": "tool_use", "id": "t", "name": "f", "input": {}},
            ],
            "stop_reason": "tool_use",
        },
        1.0,
    )  # noqa: SLF001
    replayed, _ = _to_anthropic_messages([_assistant_message(rt)])
    assert replayed[0]["content"][:2] == [
        {"type": "thinking", "thinking": "", "signature": "sig=="},
        redacted,
    ]

    refusal = AnthropicAdapter._parse_response(
        {
            "content": [],
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "cyber"},
        },
        1.0,
    )  # noqa: SLF001
    assert (refusal.content, refusal.finish_reason) == ("[no content: refusal (cyber)]", "refusal")
    assert (
        AnthropicAdapter._parse_response(
            {"content": [{"type": "text", "text": "partial"}], "stop_reason": "max_tokens"}, 1.0
        ).finish_reason
        == "length"
    )  # noqa: SLF001
    err = AnthropicAdapter._parse_response(
        {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}, 3.0
    )  # noqa: SLF001
    assert (err.transport_error_status, err.transport_error_is_infrastructure) == (529, True)


class _StreamResponse:
    def __init__(self, lines: list[str], *, json_bytes: bytes | None = None) -> None:
        self._lines, self._json_bytes = lines, json_bytes
        self.headers = {
            "content-type": "application/json" if json_bytes is not None else "text/event-stream"
        }

    def raise_for_status(self) -> None:
        return None

    async def aread(self) -> bytes:
        assert self._json_bytes is not None
        return self._json_bytes

    async def aiter_lines(self):
        if self._json_bytes is not None:
            raise AssertionError("ordinary JSON must not be iterated as SSE")
            yield ""
        for line in self._lines:
            yield line


def _events(*events: dict[str, Any]) -> list[str]:
    return [
        item for ev in events for item in (f"event: {ev['type']}", f"data: {json.dumps(ev)}", "")
    ]


def _cbs(idx: int, blk: dict[str, Any]) -> dict[str, Any]:
    return {"type": "content_block_start", "index": idx, "content_block": blk}


def _cbd(idx: int, delta: dict[str, Any]) -> dict[str, Any]:
    return {"type": "content_block_delta", "index": idx, "delta": delta}


def _stream(lines: list[str], *, json_bytes: bytes | None = None) -> ChatCompletionResult:
    class _Client:
        def stream(self, method: str, url: str, **kwargs: Any):
            class _Ctx:
                async def __aenter__(self):
                    return _StreamResponse(lines, json_bytes=json_bytes)

                async def __aexit__(self, *args: object) -> None:
                    return None

            return _Ctx()

    return asyncio.run(AnthropicAdapter()._stream_request(_Client(), "http://x", {}, {}))  # type: ignore[arg-type]  # noqa: SLF001


def test_stream_parsing_variants() -> None:
    acc = _stream(
        _events(
            {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
            {"type": "ping"},
            _cbs(0, {"type": "text", "text": ""}),
            _cbd(0, {"type": "text_delta", "text": "Hel"}),
            _cbd(0, {"type": "text_delta", "text": "lo"}),
            {"type": "content_block_stop", "index": 0},
            _cbs(1, {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}),
            _cbd(1, {"type": "input_json_delta", "partial_json": '{"ci'}),
            _cbd(1, {"type": "input_json_delta", "partial_json": 'ty": "Berlin"}'}),
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 4},
            },
            {"type": "message_stop"},
        )
    )
    assert (acc.content, acc.finish_reason, acc.prompt_tokens, acc.completion_tokens) == (
        "Hello",
        "tool_calls",
        9,
        4,
    )
    assert [(c.id, c.name, c.arguments) for c in acc.tool_calls] == [
        ("toolu_1", "f", {"city": "Berlin"})
    ] and acc.ttft_ms is not None

    think = _stream(
        _events(
            _cbs(0, {"type": "thinking", "thinking": ""}),
            _cbd(0, {"type": "thinking_delta", "thinking": "hmm"}),
            _cbd(0, {"type": "signature_delta", "signature": "sig=="}),
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
        )
    )
    assert (think.content, think.reasoning) == ("", "hmm") and think.ttft_ms is not None
    assert think.message_extra_content == {
        "anthropic": {
            "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": "sig=="}]
        }
    }

    cut = _stream(
        _events(
            _cbs(0, {"type": "tool_use", "id": "t", "name": "f", "input": {}}),
            _cbd(0, {"type": "input_json_delta", "partial_json": '{"x": 1}'}),
        )
    )
    assert cut.tool_calls[0].arguments == {"x": 1}

    err = _stream(
        _events(
            _cbd(0, {"type": "text_delta", "text": "partial"}),
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        )
    )
    assert (err.transport_error_status, err.transport_error_is_infrastructure, err.tool_calls) == (
        529,
        True,
        [],
    ) and "overloaded_error" in err.content

    assert (
        _stream(
            [
                "data: not-json",
                ": keepalive",
                'data:{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}',
            ]
        ).content
        == "ok"
    )
    assert (
        _stream(
            [], json_bytes=b'{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}'
        ).content
        == "ok"
    )

    null_sse = _stream(
        [
            'data: {"type":"message_start","message":{"usage":{"input_tokens":42}}}',
            "data: {",
            "data:   ",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":null}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":null}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}',
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":null,"signature":null}}',
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":null}}',
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"plan"}}',
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":null}}',
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"sig"}}',
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"old","name":"old","input":{}}}',
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"stale\\":1}"}}',
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}',
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"!"}}',
            'data: {"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"t3","name":"lookup","input":{"k":"v"}}}',
            'data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":""}}',
            'data: {"type":"content_block_stop","index":3}',
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":0,"output_tokens":7}}',
            "data: [DONE]",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"AFTER"}}',
        ]
    )
    assert (
        null_sse.content,
        null_sse.reasoning,
        null_sse.prompt_tokens,
        null_sse.completion_tokens,
    ) == ("Hi!", "plan", 42, 7)
    assert [(c.id, c.name, c.arguments) for c in null_sse.tool_calls] == [
        ("t3", "lookup", {"k": "v"})
    ]
    assert null_sse.message_extra_content == {
        "anthropic": {
            "thinking_blocks": [{"type": "thinking", "thinking": "plan", "signature": "sig"}]
        }
    }


@pytest.mark.parametrize(
    ("start_input", "expected"),
    [(None, {}), ({"k": "v"}, {"k": "v"}), ("absent", {})],
    ids=["null-input", "start-input-kept", "missing-input"],
)
def test_whitespace_only_streamed_tool_input_keeps_a_dict(
    start_input: dict[str, Any] | str | None, expected: dict[str, Any]
) -> None:
    block: dict[str, Any] = {"type": "tool_use", "id": "t", "name": "f"}
    if start_input != "absent":
        block["input"] = start_input
    acc = _stream(
        _events(
            _cbs(0, block),
            _cbd(0, {"type": "input_json_delta", "partial_json": "  "}),
            _cbd(0, {"type": "input_json_delta", "partial_json": "\n"}),
            {"type": "content_block_stop", "index": 0},
        )
    )
    assert [(c.id, c.name, c.arguments) for c in acc.tool_calls] == [("t", "f", expected)]


@pytest.mark.parametrize(
    ("error", "status", "infrastructure"),
    [
        ({"type": "rate_limit_error", "message": "per-minute limit"}, 429, True),
        ({"type": "api_error", "message": "boom"}, 500, True),
        ({"type": "invalid_request_error", "message": "bad"}, 400, False),
        ("gateway exploded", 500, True),
    ],
)
def test_stream_error_event_status_classification(
    error: object, status: int, infrastructure: bool
) -> None:
    res = _stream(_events({"type": "error", "error": error}))
    assert (res.transport_error_status, res.transport_error_is_infrastructure) == (
        status,
        infrastructure,
    )


@pytest.mark.parametrize(
    "delta",
    [
        {"type": "text_delta", "text": ""},
        {"type": "thinking_delta", "thinking": ""},
        {"type": "input_json_delta", "partial_json": ""},
        {"type": "signature_delta", "signature": "sig=="},
    ],
)
def test_anthropic_empty_deltas_and_non_empty_ttft(delta: dict[str, Any]) -> None:
    res = _stream(
        _events(
            _cbs(0, {"type": "text", "text": ""}),
            _cbd(0, delta),
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        )
    )
    assert (res.ttft_ms, res.content, res.reasoning) == (None, "", None)
    stamped = _stream(
        _events(
            _cbs(0, {"type": "text", "text": ""}),
            _cbd(0, {"type": "text_delta", "text": ""}),
            _cbd(0, {"type": "text_delta", "text": "Hi"}),
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        )
    )
    assert stamped.ttft_ms is not None and stamped.content == "Hi"


@pytest.mark.parametrize(
    ("content_block", "expected_content", "expected_reasoning", "expect_ttft"),
    [
        pytest.param(
            {"type": "text", "text": "Hello world"},
            "Hello world",
            None,
            True,
            id="populated-text-start",
        ),
        pytest.param(
            {"type": "thinking", "thinking": "Let me reason"},
            "",
            "Let me reason",
            True,
            id="populated-thinking-start",
        ),
        pytest.param(
            {"type": "text", "text": ""},
            "",
            None,
            False,
            id="empty-text-start",
        ),
        pytest.param(
            {"type": "thinking", "thinking": "", "signature": "sig=="},
            "",
            None,
            False,
            id="empty-thinking-with-signature-start",
        ),
    ],
)
def test_anthropic_populated_start_blocks_stamp_ttft(
    content_block: dict[str, Any],
    expected_content: str,
    expected_reasoning: str | None,
    expect_ttft: bool,
) -> None:
    res = _stream(
        _events(
            _cbs(0, content_block),
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        )
    )
    assert (res.content, res.reasoning) == (expected_content, expected_reasoning)
    assert (res.ttft_ms is not None) is expect_ttft


def test_anthropic_populated_start_block_preserves_earliest_ttft_over_later_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tool_eval_bench.adapters import anthropic as anthropic_mod

    ticks = iter([10.0, 10.025, 10.150, 10.200])
    monkeypatch.setattr(anthropic_mod.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(http_retry.time, "perf_counter", lambda: next(ticks))

    res = _stream(
        _events(
            _cbs(0, {"type": "text", "text": "Hello"}),
            _cbd(0, {"type": "text_delta", "text": " world"}),
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        )
    )
    assert res.content == "Hello world"
    assert res.ttft_ms == pytest.approx(25.0)


@pytest.mark.asyncio
async def test_anthropic_end_to_end_request_building_retries_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run_req(
        handler, *, tools=TOOLS, messages=None, **kwargs: Any
    ) -> tuple[ChatCompletionResult, list[httpx.Request]]:
        seen: list[httpx.Request] = []
        adapter = AnthropicAdapter()
        adapter._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: (seen.append(r), handler(r, len(seen)))[1])
        )  # noqa: SLF001
        try:
            res = await adapter.chat_completion(
                model="claude-opus-5",
                messages=messages
                or [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Weather in Berlin?"},
                ],
                tools=tools,
                base_url=ZEN_URL,
                api_key="secret",
                **kwargs,
            )
            return res, seen
        finally:
            await adapter.aclose()

    res1, seen1 = await run_req(
        lambda r, n: httpx.Response(
            200, json={"content": [{"type": "text", "text": "Sunny"}], "stop_reason": "end_turn"}
        ),
        parallel_tool_calls=False,
    )
    req, body = seen1[0], json.loads(seen1[0].content)
    assert res1.content == "Sunny" and str(req.url) == ZEN_URL
    assert (
        req.headers["x-api-key"],
        req.headers["authorization"],
        req.headers["anthropic-version"],
    ) == ("secret", "Bearer secret", "2023-06-01")
    assert (
        body["system"] == "Be brief."
        and body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
        and body["temperature"] == 0.0
        and "stream" not in body
    )

    fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"count": {"type": "integer", "minimum": 1}},
                "required": ["count"],
            },
        },
    }
    _, seen_fmt = await run_req(
        lambda r, n: httpx.Response(
            200,
            json={"content": [{"type": "text", "text": '{"ok": true}'}], "stop_reason": "end_turn"},
        ),
        response_format=fmt,
        extra_params={"output_config": {"effort": "low"}},
    )
    assert json.loads(seen_fmt[0].content)["output_config"] == {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
        },
        "effort": "low",
    }

    soft, seen_soft = await run_req(
        lambda r, n: httpx.Response(400, json={"error": {"message": "bad history"}})
    )
    assert (len(seen_soft), soft.transport_error_status) == (
        1,
        400,
    ) and "bad history" in soft.content

    seen_cache: list[dict[str, Any]] = []

    def cache_handler(request: httpx.Request) -> httpx.Response:
        b = json.loads(request.content)
        seen_cache.append(b)
        if any(k in b for k in ("temperature", "top_p", "top_k")):
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "temperature is not supported",
                    },
                },
            )
        return httpx.Response(
            200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )

    cached_ad = AnthropicAdapter()
    cached_ad._client = httpx.AsyncClient(transport=httpx.MockTransport(cache_handler))  # noqa: SLF001
    try:
        for _ in range(2):
            assert (
                await cached_ad.chat_completion(
                    model="claude-opus-5",
                    messages=[{"role": "user", "content": "hi"}],
                    base_url=ZEN_URL,
                    extra_params={"top_p": 0.9, "top_k": 20},
                )
            ).content == "ok"
    finally:
        await cached_ad.aclose()
    assert (
        len(seen_cache) == 3
        and "temperature" in seen_cache[0]
        and all(not ({"temperature", "top_p", "top_k"} & b.keys()) for b in seen_cache[1:])
    )

    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *args: 0.0)
    ok_retry, seen_retry = await run_req(
        lambda r, n: (
            httpx.Response(529, json={"error": {"type": "overloaded_error"}})
            if n == 1
            else httpx.Response(
                200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
            )
        )
    )
    assert (ok_retry.content, len(seen_retry)) == ("ok", 2)


@pytest.mark.asyncio
async def test_anthropic_streaming_signatures_errors_and_client_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *args: 0.0)
    ev0 = {"type": "message_start", "message": {"usage": {"input_tokens": 12}}}
    events = [
        _cbs(0, {"type": "thinking", "thinking": ""}),
        _cbd(0, {"type": "thinking_delta", "thinking": "plan"}),
        _cbd(0, {"type": "signature_delta", "signature": "sig-A-"}),
        _cbd(0, {"type": "signature_delta", "signature": "sig-B"}),
        {"type": "content_block_stop", "index": 0},
        _cbs(
            1,
            {
                "type": "tool_use",
                "id": "toolu_pre",
                "name": "get_weather",
                "input": {"city": "Tokyo"},
            },
        ),
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 8},
        },
    ]
    pretty = "\r\n".join(f"data: {ln}" for ln in json.dumps(ev0, indent=2).splitlines())
    sig_sse = (
        f"{pretty}\r\n\r\n"
        + "\r\n\r\n".join(f"data: {json.dumps(ev)}" for ev in events)
        + "\r\n\r\n"
    )
    refusal_sse = "\n\n".join(
        f"data: {json.dumps(ev)}"
        for ev in [
            {"type": "message_start", "message": {"usage": {"input_tokens": 4}}},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "refusal", "stop_details": {"category": "cyber"}},
                "usage": {"output_tokens": 0},
            },
        ]
    )
    trunc_sse = "\n\n".join(
        f"data: {json.dumps(ev)}"
        for ev in [
            _cbs(0, {"type": "tool_use", "id": "toolu_cut", "name": "get_weather", "input": {}}),
            _cbd(0, {"type": "input_json_delta", "partial_json": '{"city": "San Fr'}),
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "max_tokens"},
                "usage": {"output_tokens": 20},
            },
        ]
    )
    orphan_sse = "\n".join(
        _events(
            _cbd(0, {"type": "thinking_delta", "thinking": "thought"}),
            _cbd(1, {"type": "input_json_delta", "partial_json": "[1, 2]"}),
            {"type": "content_block_stop", "index": 1},
            _cbd(2, {"type": "text_delta", "text": "answer"}),
            _cbd(2, {"type": "unknown_delta", "x": 1}),
        )
    )

    def sse_resp(txt: str) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=txt)

    def handler(req: httpx.Request) -> httpx.Response:
        m = req.headers.get("x-mode", "normal")
        if m == "normal":
            return sse_resp(sig_sse)
        if m == "refusal":
            return sse_resp(refusal_sse)
        if m == "truncated":
            return sse_resp(trunc_sse)
        if m == "400":
            return httpx.Response(400, json={"error": {"message": "bad prompt"}})
        if m == "sampling":
            if "temperature" in json.loads(req.content):
                return httpx.Response(
                    400, json={"error": {"message": "temperature is not supported"}}
                )
            return sse_resp(
                "\n".join(
                    _events(
                        _cbd(0, {"type": "text_delta", "text": "retried"}),
                        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                    )
                )
            )
        if m == "500":
            return httpx.Response(500, text="internal server error")
        if m == "non-dict-json":
            return httpx.Response(
                200, headers={"content-type": "application/json"}, content=b"[1, 2]"
            )
        if m == "empty-sse":
            return sse_resp(": keepalive\n\n")
        if m == "json-labeled-sse":
            return sse_resp(
                '{"content": [{"type": "text", "text": "plain-json"}], "stop_reason": "end_turn"}'
            )
        return sse_resp(orphan_sse)

    async def call_mode(mode: str, *, scenario: ScenarioDefinition | None = None):
        adapter = AnthropicAdapter(max_retries=1, default_headers={"x-mode": mode})
        adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
        try:
            if scenario is not None:
                return await run_scenario(
                    adapter, model="claude", base_url=ANTHROPIC_URL, api_key="k", scenario=scenario
                )
            return await adapter.chat_completion(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                base_url=ZEN_URL,
                stream=True,
            )
        finally:
            await adapter.aclose()

    normal = await call_mode("normal")
    assert (
        normal.tool_calls[0].arguments == {"city": "Tokyo"}
        and normal.message_extra_content["anthropic"]["thinking_blocks"][0]["signature"]
        == "sig-A-sig-B"
    )  # type: ignore[index]
    assert (await call_mode("refusal")).content == "[no content: refusal (cyber)]"
    trunc_sc = ScenarioDefinition(
        id="FIX-ANTH-TRUNC",
        title="Truncation regression",
        description="Expected test tool workflow.",
        category=Category.A,
        user_message="Run.",
        handle_tool_call=lambda s, c: {"ok": True},
        evaluate=lambda s: ScenarioEvaluation(ScenarioStatus.FAIL, 0, "wrong"),
    )
    assert (
        await call_mode("truncated", scenario=trunc_sc)
    ).failure_kind == FailureKind.REASONING_TRUNCATED
    assert (await call_mode("400")).transport_error_status == 400 and (
        await call_mode("sampling")
    ).content == "retried"
    with pytest.raises(httpx.HTTPStatusError):
        await call_mode("500")
    assert (await call_mode("non-dict-json")).malformed and (await call_mode("empty-sse")).malformed
    j_sse = await call_mode("json-labeled-sse")
    assert j_sse.content == "plain-json" and j_sse.malformed is False
    orphan = await call_mode("orphan")
    assert (orphan.reasoning, orphan.content, orphan.tool_calls[0].arguments_str) == (
        "thought",
        "answer",
        "[1, 2]",
    )

    events_log: list[str] = []

    class _RetryResp:
        def __init__(self, status: int, lines: list[str], body: bytes) -> None:
            self.status_code, self.headers, self._lines, self._body = (
                status,
                {"content-type": "text/event-stream"},
                lines,
                body,
            )

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    "bad",
                    request=httpx.Request("POST", ZEN_URL),
                    response=httpx.Response(self.status_code, content=self._body),
                )

        async def aread(self) -> bytes:
            return self._body

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _RetryClient:
        def __init__(self) -> None:
            self.calls = 0

        async def post(self, url: str, **_: Any):
            self.calls += 1
            if self.calls == 1:
                return httpx.Response(
                    400,
                    json={"error": {"message": "temperature is not supported"}},
                    request=httpx.Request("POST", url),
                )
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "ns-ok"}], "stop_reason": "end_turn"},
                request=httpx.Request("POST", url),
            )

        def stream(self, method: str, url: str, **_: Any):
            self.calls += 1
            n = self.calls
            events_log.append(f"open:{n}")

            class _Ctx:
                async def __aenter__(self):
                    if n == 1:
                        return _RetryResp(
                            400, [], b'{"error":{"message":"temperature is not supported"}}'
                        )
                    return _RetryResp(
                        200,
                        _events(
                            _cbd(0, {"type": "text_delta", "text": "stream-ok"}),
                            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                        ),
                        b"",
                    )

                async def __aexit__(self, *_: Any) -> None:
                    events_log.append(f"close:{n}")

            return _Ctx()

    for sm in (True, False):
        a = AnthropicAdapter()
        monkeypatch.setattr(a, "_get_client", lambda: _RetryClient())
        orig = a._rate_limits.acquire  # noqa: SLF001
        acq_n = 0

        async def tracked(_sm: bool = sm, _orig: Any = orig):
            nonlocal acq_n
            acq_n += 1
            if _sm:
                events_log.append(f"acquire:{acq_n}")
            return await _orig()

        monkeypatch.setattr(a._rate_limits, "acquire", tracked)  # noqa: SLF001
        r = await a.chat_completion(
            model="claude",
            messages=[{"role": "user", "content": "hi"}],
            base_url=ZEN_URL,
            stream=sm,
        )
        assert r.content == ("stream-ok" if sm else "ns-ok") and acq_n == 2
    assert events_log == ["acquire:1", "open:1", "close:1", "acquire:2", "open:2", "close:2"]

    reopen, tries = AnthropicAdapter(max_retries=1), {"n": 0}

    def h503(_r: httpx.Request) -> httpx.Response:
        tries["n"] += 1
        return (
            httpx.Response(503, json={"error": {"type": "overloaded_error"}})
            if tries["n"] == 1
            else httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "reopened"}], "stop_reason": "end_turn"},
            )
        )

    c1, c2 = (
        httpx.AsyncClient(transport=httpx.MockTransport(h503)),
        httpx.AsyncClient(transport=httpx.MockTransport(h503)),
    )
    reopen._client = c1  # noqa: SLF001
    monkeypatch.setattr(
        reopen,
        "_get_client",
        lambda: (
            (
                setattr(reopen, "_client", c2)
                if (reopen._client is None or reopen._client.is_closed)
                else None
            )
            or reopen._client
        ),
    )  # noqa: SLF001
    monkeypatch.setattr(
        http_retry,
        "_backoff_delay",
        lambda *a: (asyncio.get_running_loop().create_task(reopen.aclose()), 0.0)[1],
    )
    assert (
        await reopen.chat_completion(
            model="claude", messages=[{"role": "user", "content": "hi"}], base_url=ZEN_URL
        )
    ).content == "reopened"
    await reopen.aclose()


@pytest.mark.parametrize(
    ("effort", "expected_key", "expected_val"),
    [
        ("off", "thinking", {"type": "disabled"}),
        ("none", "thinking", {"type": "disabled"}),
        ("low", "output_config", {"effort": "low"}),
        ("medium", "output_config", {"effort": "medium"}),
        ("high", "output_config", {"effort": "high"}),
        ("xhigh", "output_config", {"effort": "xhigh"}),
        ("max", "output_config", {"effort": "max"}),
    ],
)
def test_anthropic_effort_wire_mapping(
    effort: str, expected_key: str, expected_val: dict[str, Any]
) -> None:
    payload: dict[str, Any] = {}
    _apply_extra_params(payload, {}, {"reasoning_effort": effort})
    assert payload[expected_key] == expected_val


def test_anthropic_effort_rejects_minimal_and_preserves_output_format(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tool_eval_bench.domain.effort import anthropic_effort_payload, effort_extra_params

    # CLI/matrix validation fails fast without silently clamping.
    with pytest.raises(ValueError, match="not supported on the Anthropic Messages API"):
        anthropic_effort_payload("minimal")
    with pytest.raises(ValueError, match="not supported on the Anthropic Messages API"):
        effort_extra_params("minimal", wire_format="anthropic")

    # Raw unvalidated reasoning_effort in adapter extra_params logs and drops instead of crashing mid-run.
    raw_payload: dict[str, Any] = {}
    with caplog.at_level("WARNING", logger="tool_eval_bench.adapters.anthropic"):
        _apply_extra_params(raw_payload, {}, {"reasoning_effort": "minimal"})
    assert raw_payload == {}
    assert "Dropping reasoning_effort=" in caplog.text

    # Merges output_config.effort alongside existing output_config.format without clobbering.
    payload: dict[str, Any] = {"output_config": {"format": {"type": "json_schema", "schema": {}}}}
    _apply_extra_params(payload, {}, {"reasoning_effort": "xhigh"})
    assert payload["output_config"] == {
        "format": {"type": "json_schema", "schema": {}},
        "effort": "xhigh",
    }

    # Explicit output_config from --backend-kwargs wins over translated reasoning_effort.
    override_payload: dict[str, Any] = {}
    _apply_extra_params(
        override_payload,
        {},
        {"reasoning_effort": "high", "output_config": {"effort": "low"}},
    )
    assert override_payload["output_config"] == {"effort": "low"}

    # Generic minimal_request strips reasoning_effort="off"; preserve_thinking=True retains it.
    _, generic_p, _ = minimal_request(
        ANTHROPIC_URL,
        "claude-opus-4-7",
        "key",
        wire_format="anthropic",
        extra_params={"reasoning_effort": "off"},
    )
    assert "thinking" not in generic_p

    _, cell_p, _ = minimal_request(
        ANTHROPIC_URL,
        "claude-opus-4-7",
        "key",
        wire_format="anthropic",
        extra_params={"reasoning_effort": "off"},
        preserve_thinking=True,
    )
    assert cell_p["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_anthropic_adapter_wire_payload_with_effort_and_schema() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(
            200, json={"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )

    adapter = AnthropicAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    try:
        await adapter.chat_completion(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "hi"}],
            base_url=ANTHROPIC_URL,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "schema": {"type": "object", "properties": {"a": {"type": "string"}}}
                },
            },
            extra_params={"reasoning_effort": "max"},
        )
    finally:
        await adapter.aclose()

    assert seen[0]["output_config"]["effort"] == "max"
    assert seen[0]["output_config"]["format"]["type"] == "json_schema"


def test_stream_unindexed_block_after_sparse_index_and_orphan_delta() -> None:
    res = _stream(
        _events(
            _cbs(1, {"type": "text", "text": "first"}),
            {"type": "content_block_start", "content_block": {"type": "text", "text": "second"}},
            _cbd(4, {"type": "text_delta", "text": "orphan"}),
            {"type": "content_block_start", "content_block": {"type": "text", "text": "third"}},
        )
    )
    assert res.content == "firstsecondorphanthird"


def test_stream_post_stop_input_json_delta_ignored_and_reopen_allowed() -> None:
    res = _stream(
        _events(
            _cbs(0, {"type": "tool_use", "id": "t0", "name": "f", "input": {}}),
            _cbd(0, {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'}),
            {"type": "content_block_stop", "index": 0},
            _cbd(0, {"type": "input_json_delta", "partial_json": "{corrupt"}),
            {"type": "content_block_stop", "index": 2},
            _cbd(2, {"type": "input_json_delta", "partial_json": '{"ghost": 1}'}),
            _cbs(2, {"type": "tool_use", "id": "t2", "name": "g", "input": {}}),
            _cbd(2, {"type": "input_json_delta", "partial_json": '{"ok": true}'}),
            {"type": "content_block_stop", "index": 2},
        )
    )
    assert [(c.id, c.name, c.arguments) for c in res.tool_calls] == [
        ("t0", "f", {"city": "Paris"}),
        ("t2", "g", {"ok": True}),
    ]


def test_stream_strips_server_and_stale_raw_arguments() -> None:
    res = _stream(
        _events(
            _cbs(
                0,
                {
                    "type": "tool_use",
                    "id": "t0",
                    "name": "f",
                    "input": {"a": 1},
                    "_raw_arguments": "forged",
                },
            ),
            {"type": "content_block_stop", "index": 0},
        )
    )
    assert [(c.id, c.arguments_str) for c in res.tool_calls] == [("t0", '{"a": 1}')]


def test_stream_ignores_mismatched_and_non_string_delta_types() -> None:
    acc = _AnthropicStreamAccumulator(url="http://x")
    acc.consume(_cbs(0, {"type": "text", "text": "hi"}), 0.0)
    acc.consume(_cbs(1, {"type": "tool_use", "id": "t1", "name": "f", "input": {}}), 0.0)
    acc.consume(_cbs(2, {"type": "thinking", "thinking": "plan"}), 0.0)
    acc.consume(_cbs(3, {"text": ""}), 0.0)

    # Mismatched deltas must not mutate incompatible blocks.
    acc.consume(_cbd(0, {"type": "input_json_delta", "partial_json": '{"bad": 1}'}), 0.0)
    acc.consume(_cbd(0, {"type": "thinking_delta", "thinking": "bad"}), 0.0)
    acc.consume(_cbd(0, {"type": "signature_delta", "signature": "bad"}), 0.0)
    acc.consume(_cbd(1, {"type": "text_delta", "text": "bad"}), 0.0)
    acc.consume(_cbd(1, {"type": "signature_delta", "signature": "bad"}), 0.0)
    acc.consume(_cbd(2, {"type": "text_delta", "text": "bad"}), 0.0)
    acc.consume(_cbd(2, {"type": "input_json_delta", "partial_json": '{"bad": 1}'}), 0.0)
    # Non-string delta type is ignored safely.
    acc.consume(_cbd(0, {"type": None, "text": "ignored"}), 0.0)
    # Block with missing type still accepts text_delta.
    acc.consume(_cbd(3, {"type": "text_delta", "text": "ok"}), 0.0)

    res = acc.finalize(1.0, saw_done=True)
    assert res.content == "hi"
    assert res.reasoning == "plan"
    assert [(c.id, c.arguments) for c in res.tool_calls] == [("t1", {})]
    assert "signature" not in res.message_extra_content["anthropic"]["thinking_blocks"][0]  # type: ignore[index]


def test_stream_post_error_consume_is_noop() -> None:
    acc = _AnthropicStreamAccumulator(url="http://x")
    acc.consume(_cbs(0, {"type": "text", "text": "before"}), 0.0)
    err = acc.consume(
        {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}, 0.0
    )
    assert err is not None and err.transport_error_status == 529

    assert acc.consume(_cbd(0, {"type": "text_delta", "text": "after"}), 0.0) is None
    assert (
        acc.consume(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 99},
            },
            0.0,
        )
        is None
    )
    assert (
        acc.consume({"type": "error", "error": {"type": "api_error", "message": "second"}}, 0.0)
        is None
    )
    assert isinstance(acc.blocks[0], _TextBlock) and acc.blocks[0].text == "before"
    assert acc.usage == {}
    assert acc.finish_reason is None


def test_stream_block_adt_transitions_args_and_replayable_fields() -> None:
    acc = _AnthropicStreamAccumulator(url="http://x")
    # Non-dict content_block becomes _UnknownBlock; unknown orphan delta is ignored.
    acc.consume({"type": "content_block_start", "index": 0, "content_block": "bad"}, 0.0)
    assert isinstance(acc.blocks[0], _UnknownBlock)
    acc.consume(_cbd(9, {"type": "unknown_delta", "text": "skip"}), 0.0)
    assert 9 not in acc.blocks

    # Text block: open -> delta -> stop -> ignore post-stop delta -> reopen via start.
    acc.consume(_cbs(1, {"type": "text", "text": "a"}), 0.0)
    assert isinstance(acc.blocks[1], _TextBlock) and acc.blocks[1].state is _BlockState.OPEN
    acc.consume(_cbd(1, {"type": "text_delta", "text": "b"}), 0.0)
    acc.consume({"type": "content_block_stop", "index": 1}, 0.0)
    assert acc.blocks[1].state is _BlockState.STOPPED
    acc.consume(_cbd(1, {"type": "text_delta", "text": "ignored"}), 0.0)
    assert acc.blocks[1].text == "ab"
    acc.consume(_cbs(1, {"type": "text", "text": "fresh"}), 0.0)
    assert isinstance(acc.blocks[1], _TextBlock) and acc.blocks[1].state is _BlockState.OPEN
    assert acc.blocks[1].text == "fresh"

    # Thinking with extra replayable fields + signature preserved verbatim.
    thinking_start = {
        "type": "thinking",
        "thinking": "step1",
        "cache_control": {"type": "ephemeral"},
    }
    acc.consume(_cbs(2, thinking_start), 0.0)
    acc.consume(_cbd(2, {"type": "thinking_delta", "thinking": "-step2"}), 0.0)
    acc.consume(_cbd(2, {"type": "signature_delta", "signature": "sig-1"}), 0.0)
    assert isinstance(acc.blocks[2], _ThinkingBlock)
    acc.consume({"type": "content_block_stop", "index": 2}, 0.0)
    acc.consume(_cbd(2, {"type": "thinking_delta", "thinking": "-late"}), 0.0)
    acc.consume(_cbd(2, {"type": "signature_delta", "signature": "-late"}), 0.0)
    assert (acc.blocks[2].thinking, acc.blocks[2].signature) == ("step1-step2", "sig-1")

    # Redacted thinking preserves all fields verbatim.
    redacted_start = {
        "type": "redacted_thinking",
        "data": "opaque==",
        "cache_control": {"type": "ephemeral"},
    }
    acc.consume(_cbs(3, redacted_start), 0.0)
    assert isinstance(acc.blocks[3], _RedactedThinkingBlock)
    acc.consume({"type": "content_block_stop", "index": 3}, 0.0)

    # Tool-use args ADT: _StreamingArgs -> _ParsedArgs (valid dict) or _RawArgs (malformed/non-dict).
    acc.consume(_cbs(4, {"type": "tool_use", "id": "t_ok", "name": "f", "input": {}}), 0.0)
    assert isinstance(acc.blocks[4], _ToolUseBlock) and isinstance(
        acc.blocks[4].args, _StreamingArgs
    )
    acc.consume(_cbd(4, {"type": "input_json_delta", "partial_json": '{"k": 1}'}), 0.0)
    acc.consume({"type": "content_block_stop", "index": 4}, 0.0)
    assert acc.blocks[4].state is _BlockState.STOPPED
    assert acc.blocks[4].args == _ParsedArgs(data={"k": 1})

    acc.consume(_cbs(5, {"type": "tool_use", "id": "t_bad", "name": "g", "input": {}}), 0.0)
    acc.consume(_cbd(5, {"type": "input_json_delta", "partial_json": "{broken"}), 0.0)
    acc.consume({"type": "content_block_stop", "index": 5}, 0.0)
    assert isinstance(acc.blocks[5], _ToolUseBlock) and acc.blocks[5].args == _RawArgs(
        raw="{broken"
    )

    acc.consume(_cbs(6, {"type": "tool_use", "id": "t_list", "name": "h", "input": {}}), 0.0)
    acc.consume(_cbd(6, {"type": "input_json_delta", "partial_json": "[1, 2]"}), 0.0)
    acc.consume({"type": "content_block_stop", "index": 6}, 0.0)
    assert isinstance(acc.blocks[6], _ToolUseBlock) and acc.blocks[6].args == _RawArgs(raw="[1, 2]")

    # Signature-only thinking block (empty thinking text) still replays without adding empty reasoning.
    acc.consume(_cbs(7, {"type": "thinking", "thinking": "", "signature": "sig-only"}), 0.0)
    acc.consume({"type": "content_block_stop", "index": 7}, 0.0)

    # Mutating original input dicts must not corrupt accumulated state.
    thinking_start["cache_control"] = {"type": "mutated"}
    redacted_start["data"] = "mutated"

    res = acc.finalize(1.0, saw_done=True)
    assert res.content == "fresh"
    assert res.reasoning == "step1-step2"
    assert [(c.id, c.arguments_str) for c in res.tool_calls] == [
        ("t_ok", '{"k": 1}'),
        ("t_bad", "{broken"),
        ("t_list", "[1, 2]"),
    ]
    assert res.message_extra_content == {
        "anthropic": {
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "step1-step2",
                    "signature": "sig-1",
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "redacted_thinking",
                    "data": "opaque==",
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "sig-only",
                },
            ]
        }
    }
    assert all(b.state is _BlockState.STOPPED for b in acc.blocks.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_sampling_range_error_does_not_fallback_and_retry_keeps_caller_payload_immutable(
    stream: bool,
) -> None:
    def make_sse(text: str) -> httpx.Response:
        body = "\n".join(
            _events(
                _cbd(0, {"type": "text_delta", "text": text}),
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            )
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    seen_range: list[dict[str, Any]] = []

    def range_handler(req: httpx.Request) -> httpx.Response:
        seen_range.append(json.loads(req.content))
        return httpx.Response(400, json={"error": {"message": "temperature must be >= 0"}})

    adapter = AnthropicAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(range_handler))  # noqa: SLF001
    try:
        caller_payload: dict[str, Any] = {
            "model": "claude-opus-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "temperature": -1.0,
            "top_p": 0.9,
        }
        snapshot = dict(caller_payload)
        req_fn = adapter._stream_request if stream else adapter._non_stream_request  # noqa: SLF001
        res = await req_fn(adapter._client, ZEN_URL, caller_payload, {})  # noqa: SLF001
        assert res.transport_error_status == 400
        assert len(seen_range) == 1
        assert not adapter._sampling_rejected_endpoints  # noqa: SLF001
        assert caller_payload == snapshot
    finally:
        await adapter.aclose()

    seen_reject: list[dict[str, Any]] = []

    def reject_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_reject.append(body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "temperature is not supported"}})
        if stream:
            return make_sse("ok-without-sampling")
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok-without-sampling"}],
                "stop_reason": "end_turn",
            },
        )

    adapter2 = AnthropicAdapter()
    adapter2._client = httpx.AsyncClient(transport=httpx.MockTransport(reject_handler))  # noqa: SLF001
    try:
        caller_payload2: dict[str, Any] = {
            "model": "claude-opus-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 0.9,
        }
        snapshot2 = dict(caller_payload2)
        req_fn2 = adapter2._stream_request if stream else adapter2._non_stream_request  # noqa: SLF001
        res2 = await req_fn2(adapter2._client, ZEN_URL, caller_payload2, {})  # noqa: SLF001
        assert res2.content == "ok-without-sampling"
        assert len(seen_reject) == 2
        assert "temperature" in seen_reject[0]
        assert not ({"temperature", "top_p"} & seen_reject[1].keys())
        assert caller_payload2 == snapshot2
        assert (ZEN_URL, "claude-opus-5") in adapter2._sampling_rejected_endpoints  # noqa: SLF001
    finally:
        await adapter2.aclose()


@pytest.mark.asyncio
async def test_transient_retry_after_sampling_fallback_keeps_sampling_stripped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *args: 0.0)
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if len(seen) == 1:
            return httpx.Response(400, json={"error": {"message": "temperature is not supported"}})
        if len(seen) == 2:
            return httpx.Response(503, json={"error": {"type": "overloaded_error"}})
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "recovered"}], "stop_reason": "end_turn"},
        )

    adapter = AnthropicAdapter(max_retries=1)
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    try:
        res = await adapter.chat_completion(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "hi"}],
            base_url=ZEN_URL,
            extra_params={"top_p": 0.9},
        )
        assert res.content == "recovered"
        assert len(seen) == 3
        assert "temperature" in seen[0] and "top_p" in seen[0]
        assert not ({"temperature", "top_p", "top_k"} & seen[1].keys())
        assert not ({"temperature", "top_p", "top_k"} & seen[2].keys())
    finally:
        await adapter.aclose()


def test_openai_endpoint_suffix_normalization() -> None:
    from tool_eval_bench.utils.urls import (
        canonical_endpoint_path,
        chat_completions_url,
        completions_url,
        endpoint_identity,
        legacy_endpoint_identities,
        legacy_endpoint_identity,
        models_url,
        root_url,
        versioned_base_url,
    )

    anth_openai = f"{ANTHROPIC_URL}/v1/chat/completions"
    assert versioned_base_url(anth_openai) == f"{ANTHROPIC_URL}/v1"
    assert chat_completions_url(anth_openai) == f"{ANTHROPIC_URL}/v1/chat/completions"
    assert completions_url(anth_openai) == f"{ANTHROPIC_URL}/v1/completions"
    assert models_url(anth_openai) == f"{ANTHROPIC_URL}/v1/models"
    assert root_url(anth_openai) == ANTHROPIC_URL
    assert canonical_endpoint_path("/v1/chat/completions", wire_format="openai") == ""
    assert canonical_endpoint_path("/v1/completions", wire_format="openai") == ""
    assert canonical_endpoint_path("/v1/models", wire_format="openai") == ""
    assert canonical_endpoint_path("/v1/models", wire_format="gemini") == "/v1/models"
    assert versioned_base_url("https://proxy.example/chat/completions?k=1") == (
        "https://proxy.example/v1?k=1"
    )
    assert root_url("https://proxy.example/inference/v1/models?k=1") == (
        "https://proxy.example/inference?k=1"
    )
    assert endpoint_identity(anth_openai, wire_format="openai") == endpoint_identity(
        f"{ANTHROPIC_URL}/v1", wire_format="openai"
    )
    assert legacy_endpoint_identity(anth_openai) in legacy_endpoint_identities(
        f"{ANTHROPIC_URL}/v1", wire_format="openai"
    )
    assert legacy_endpoint_identity(f"{ANTHROPIC_URL}/v1") in legacy_endpoint_identities(
        anth_openai, wire_format="openai"
    )
    assert legacy_endpoint_identity("http://h/v1") not in legacy_endpoint_identities(
        "http://h/v1/v1/chat/completions", wire_format="openai"
    )
    assert legacy_endpoint_identity("http://h/v1") != endpoint_identity(
        "http://h/v1/v1/chat/completions", wire_format="openai"
    )


@pytest.mark.parametrize(
    "prop_name",
    ["pattern", "minimum", "maximum", "maxItems", "minLength", "uniqueItems"],
)
def test_strip_unsupported_format_keys_preserves_user_property_names(prop_name: str) -> None:
    from tool_eval_bench.adapters.anthropic import _strip_unsupported_format_keys

    schema = {
        "type": "object",
        "required": [prop_name],
        "properties": {
            prop_name: {"type": "string", "minLength": 1, "pattern": "^[a-z]+$"},
        },
    }
    assert _strip_unsupported_format_keys(schema) == {
        "type": "object",
        "required": [prop_name],
        "properties": {prop_name: {"type": "string"}},
    }


def test_strip_unsupported_format_keys_handles_schema_maps_dependencies_and_data_keys() -> None:
    from tool_eval_bench.adapters.anthropic import _strip_unsupported_format_keys

    schema = {
        "type": "object",
        "minimum": 0,
        "$defs": {"minimum": {"type": "number", "maximum": 10}},
        "definitions": {"pattern": {"type": "string", "maxLength": 5}},
        "patternProperties": {"uniqueItems": {"type": "array", "minItems": 1}},
        "dependentSchemas": {
            "maxItems": {"properties": {"count": {"type": "integer", "multipleOf": 2}}}
        },
        "dependencies": {
            "pattern": ["minimum"],
            "maximum": {"type": "object", "required": ["pattern"], "exclusiveMinimum": 0},
        },
        "properties": {
            "mode": {"enum": [{"pattern": "raw", "minimum": 1}]},
            "tag": {"const": {"maximum": 5}},
            "fallback": {"default": {"minLength": 3}},
            "samples": {"examples": [{"uniqueItems": True}]},
        },
        "anyOf": [{"type": "object", "maxItems": 4}, {"type": "null"}],
    }
    assert _strip_unsupported_format_keys(schema) == {
        "type": "object",
        "$defs": {"minimum": {"type": "number"}},
        "definitions": {"pattern": {"type": "string"}},
        "patternProperties": {"uniqueItems": {"type": "array"}},
        "dependentSchemas": {"maxItems": {"properties": {"count": {"type": "integer"}}}},
        "dependencies": {
            "pattern": ["minimum"],
            "maximum": {"type": "object", "required": ["pattern"]},
        },
        "properties": {
            "mode": {"enum": [{"pattern": "raw", "minimum": 1}]},
            "tag": {"const": {"maximum": 5}},
            "fallback": {"default": {"minLength": 3}},
            "samples": {"examples": [{"uniqueItems": True}]},
        },
        "anyOf": [{"type": "object"}, {"type": "null"}],
    }


def test_anthropic_stream_accumulator_joins_list_backed_deltas() -> None:
    acc = _AnthropicStreamAccumulator(url="http://x")
    acc.consume(_cbs(0, {"type": "text", "text": "pre:"}), 0.0)
    for part in ("a", "b", "c"):
        acc.consume(_cbd(0, {"type": "text_delta", "text": part}), 0.0)
    acc.consume(_cbs(1, {"type": "thinking", "thinking": "t0:", "signature": "s0:"}), 0.0)
    for part in ("1", "2", "3"):
        acc.consume(_cbd(1, {"type": "thinking_delta", "thinking": part}), 0.0)
        acc.consume(_cbd(1, {"type": "signature_delta", "signature": part}), 0.0)
    # Implicit block without content_block_start
    acc.consume(_cbd(2, {"type": "text_delta", "text": "tail"}), 0.0)

    text_block = acc.blocks[0]
    thinking_block = acc.blocks[1]
    assert isinstance(text_block, _TextBlock)
    assert isinstance(thinking_block, _ThinkingBlock)
    assert text_block._text_parts == ["pre:", "a", "b", "c"]  # noqa: SLF001
    assert thinking_block._thinking_parts == ["t0:", "1", "2", "3"]  # noqa: SLF001
    assert thinking_block._signature_parts == ["s0:", "1", "2", "3"]  # noqa: SLF001
    result = acc.finalize(1.0, saw_done=True)
    assert result.content == "pre:abctail"
    assert result.reasoning == "t0:123"
    assert result.message_extra_content == {
        "anthropic": {
            "thinking_blocks": [{"type": "thinking", "thinking": "t0:123", "signature": "s0:123"}]
        }
    }


@pytest.mark.parametrize(
    "raw_args",
    [
        '{"x": 1e309}',
        '{"x": -1e309}',
        '{"x": 1e309',
        '{"x": [1e309]}',
        '{"x": NaN}',
        '{"x": Infinity}',
        {"x": float("inf")},
    ],
)
def test_anthropic_rejects_non_finite_tool_arguments_on_replay_and_stream(raw_args: Any) -> None:
    from tool_eval_bench.adapters.anthropic import _parse_streamed_input_json, _RawArgs

    if isinstance(raw_args, str):
        assert isinstance(_parse_streamed_input_json(raw_args), _RawArgs)

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": raw_args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "ok"},
    ]
    converted, _ = _to_anthropic_messages(messages)  # type: ignore[arg-type]
    assert converted[1]["content"][0]["input"] == {}
    req = httpx.Request("POST", ANTHROPIC_URL, json={"messages": converted})
    assert json.loads(req.content)["messages"][1]["content"][0]["input"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_sampling_fallback_retries_once_and_caches_rejected_endpoint(stream: bool) -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "temperature is not supported"}})
        return httpx.Response(400, json={"error": {"message": "invalid prompt"}})

    adapter = AnthropicAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    try:
        res = await adapter.chat_completion(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "hi"}],
            base_url=ZEN_URL,
            extra_params={"top_p": 0.9},
            stream=stream,
        )
        assert res.transport_error_status == 400
        assert "invalid prompt" in res.content
        assert len(seen) == 2
        assert "temperature" in seen[0] and "top_p" in seen[0]
        assert not ({"temperature", "top_p", "top_k"} & seen[1].keys())

        # Subsequent call against the cached rejected endpoint skips sampling knobs up front.
        res2 = await adapter.chat_completion(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "hi again"}],
            base_url=ZEN_URL,
            extra_params={"top_p": 0.9},
            stream=stream,
        )
        assert res2.transport_error_status == 400
        assert len(seen) == 3
        assert not ({"temperature", "top_p", "top_k"} & seen[2].keys())
    finally:
        await adapter.aclose()


@pytest.mark.parametrize(
    ("extra_params", "max_tokens", "preserve_thinking", "expected_thinking", "expected_max_tokens"),
    [
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 1},
            1,
            False,
            None,
            1,
            id="generic-probe-strips-enabled-thinking",
        ),
        pytest.param(
            {"thinking": {"type": "adaptive"}},
            1,
            False,
            None,
            1,
            id="generic-probe-strips-adaptive-thinking",
        ),
        pytest.param(
            {"thinking": {"type": "disabled"}},
            4,
            False,
            None,
            4,
            id="generic-probe-strips-disabled-thinking",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
            1,
            True,
            {"type": "enabled", "budget_tokens": 2048},
            2049,
            id="cell-probe-raises-max-tokens-above-budget",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
            2048,
            True,
            {"type": "enabled", "budget_tokens": 2048},
            2049,
            id="cell-probe-raises-when-max-tokens-equals-budget",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
            4096,
            True,
            {"type": "enabled", "budget_tokens": 2048},
            4096,
            id="cell-probe-keeps-larger-max-tokens",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 2048}, "max_tokens": 512},
            1,
            True,
            {"type": "enabled", "budget_tokens": 2048},
            2049,
            id="cell-probe-raises-small-extra-max-tokens",
        ),
        pytest.param(
            {"thinking": {"type": "adaptive"}},
            1,
            True,
            {"type": "adaptive"},
            1,
            id="cell-probe-keeps-adaptive-with-min-tokens",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": True}},
            1,
            True,
            {"type": "enabled", "budget_tokens": True},
            1,
            id="cell-probe-ignores-bool-budget",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 0}},
            1,
            True,
            {"type": "enabled", "budget_tokens": 0},
            1,
            id="cell-probe-ignores-nonpositive-budget",
        ),
    ],
)
def test_anthropic_minimal_request_thinking_budget_and_adaptive(
    extra_params: dict[str, Any],
    max_tokens: int,
    preserve_thinking: bool,
    expected_thinking: dict[str, Any] | None,
    expected_max_tokens: int,
) -> None:
    _, payload, _ = minimal_request(
        ANTHROPIC_URL,
        "claude-sonnet-4-6",
        "key",
        wire_format="anthropic",
        max_tokens=max_tokens,
        extra_params=extra_params,
        preserve_thinking=preserve_thinking,
    )
    assert payload.get("thinking") == expected_thinking
    assert payload["max_tokens"] == expected_max_tokens
    if "top_k" in extra_params:
        assert payload["top_k"] == extra_params["top_k"]


@pytest.mark.parametrize(
    ("usage", "expected_prompt", "expected_cached"),
    [
        pytest.param(
            {
                "input_tokens": 25,
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 2000,
                "output_tokens": 40,
            },
            2125,
            2000,
            id="all-input-buckets",
        ),
        pytest.param(
            {"cache_creation_input_tokens": 120, "output_tokens": 5},
            120,
            None,
            id="cache-creation-only",
        ),
        pytest.param(
            {"cache_read_input_tokens": 200, "output_tokens": 5},
            200,
            200,
            id="cache-read-only",
        ),
        pytest.param(
            {
                "input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 1,
            },
            0,
            0,
            id="explicit-zeros",
        ),
        pytest.param({}, None, None, id="absent-usage"),
    ],
)
def test_anthropic_prompt_tokens_include_cached_input_non_streaming(
    usage: dict[str, Any],
    expected_prompt: int | None,
    expected_cached: int | None,
) -> None:
    res = AnthropicAdapter._parse_response(  # noqa: SLF001
        {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": usage},
        1.0,
    )
    assert res.prompt_tokens == expected_prompt
    assert res.cached_tokens == expected_cached


def test_anthropic_stream_preserves_cache_creation_tokens_and_sums_prompt_tokens() -> None:
    acc = _AnthropicStreamAccumulator(url="http://x")
    acc.consume(
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 25,
                    "cache_creation_input_tokens": 100,
                    "cache_read_input_tokens": 2000,
                }
            },
        },
        0.0,
    )
    acc.consume(_cbs(0, {"type": "text", "text": "hi"}), 0.0)
    acc.consume(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 12,
            },
        },
        0.0,
    )
    assert acc.usage["cache_creation_input_tokens"] == 100
    res = acc.finalize(1.0, saw_done=True)
    assert (res.prompt_tokens, res.cached_tokens, res.completion_tokens) == (2125, 2000, 12)

    # A positive cache_creation_input_tokens delta still updates the running total.
    updated = _stream(
        _events(
            {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 25, "cache_creation_input_tokens": 100}},
            },
            _cbs(0, {"type": "text", "text": "ok"}),
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"cache_creation_input_tokens": 150, "output_tokens": 5},
            },
        )
    )
    assert (updated.prompt_tokens, updated.cached_tokens, updated.completion_tokens) == (
        175,
        None,
        5,
    )
