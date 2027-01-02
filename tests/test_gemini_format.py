"""Native Gemini wire format: detection, adapter selection, and translation."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from tool_eval_bench.adapters import http_retry
from tool_eval_bench.adapters.factory import build_adapter
from tool_eval_bench.adapters.gemini import (
    GeminiAdapter,
    _Chunks,
    _generation_config,
    _to_gemini_contents,
    _to_gemini_schema,
    _to_gemini_tools,
    _to_tool_config,
)
from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
from tool_eval_bench.adapters.requests import minimal_request
from tool_eval_bench.adapters.wire_format import (
    detect_wire_format,
    gemini_generate_url,
    resolve_wire_format,
)
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.runner.orchestrator import _assistant_message
from tool_eval_bench.utils.urls import gemini_models_url

NATIVE_URL = "https://generativelanguage.googleapis.com"
COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/v1"


def _cand(*parts: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
    cand: dict[str, Any] = {"content": {"parts": list(parts)}}
    if finish is not None:
        cand["finishReason"] = finish
    return {"candidates": [cand], **extra}


def _fc_part(
    name: str,
    args: Any = None,
    *,
    call_id: str | None = None,
    sig: str | None = None,
) -> dict[str, Any]:
    fc: dict[str, Any] = {"name": name, "args": {} if args is None else args}
    if call_id is not None:
        fc["id"] = call_id
    part: dict[str, Any] = {"functionCall": fc}
    if sig is not None:
        part["thoughtSignature"] = sig
    return part


def _assistant_call(
    name: str,
    arguments: str,
    call_id: str = "c",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tc: dict[str, Any] = {"id": call_id, "function": {"name": name, "arguments": arguments}}
    if extra is not None:
        tc["extra_content"] = extra
    return {"role": "assistant", "tool_calls": [tc]}


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (NATIVE_URL, "gemini"),
        (f"{NATIVE_URL}/v1beta", "gemini"),
        (COMPAT_URL, "openai"),
        ("http://localhost:8000/v1", "openai"),
        ("", "openai"),
    ],
)
def test_detect_wire_format(url: str, expected: str) -> None:
    assert detect_wire_format(url) == expected


def test_resolve_wire_format_and_urls() -> None:
    assert resolve_wire_format("gemini", "http://localhost:8000/v1") == "gemini"
    assert resolve_wire_format("openai", NATIVE_URL) == "openai"
    assert resolve_wire_format("auto", NATIVE_URL) == "gemini"
    assert resolve_wire_format(None, NATIVE_URL) == "gemini"
    with pytest.raises(ValueError, match="Unknown --format"):
        resolve_wire_format("cohere", NATIVE_URL)

    gen = gemini_generate_url
    assert gen(NATIVE_URL, "gemini-3-flash") == (
        f"{NATIVE_URL}/v1beta/models/gemini-3-flash:generateContent"
    )
    assert gen(f"{NATIVE_URL}/v1alpha", "m").startswith(f"{NATIVE_URL}/v1alpha/models/m:")
    assert gen(f"{NATIVE_URL}/", "m") == f"{NATIVE_URL}/v1beta/models/m:generateContent"
    assert "models/models/" not in gen(NATIVE_URL, "models/gemini-3-flash")
    assert gen(NATIVE_URL, "m", stream=True).endswith(":streamGenerateContent?alt=sse")
    assert gemini_models_url(NATIVE_URL) == f"{NATIVE_URL}/v1beta/models"

    keyed = f"{NATIVE_URL}?key=secret"
    assert gen(keyed, "m") == f"{NATIVE_URL}/v1beta/models/m:generateContent?key=secret"
    assert gen(keyed, "m", stream=True) == (
        f"{NATIVE_URL}/v1beta/models/m:streamGenerateContent?key=secret&alt=sse"
    )
    assert gemini_models_url(keyed) == f"{NATIVE_URL}/v1beta/models?key=secret"


def test_adapter_selection() -> None:
    assert isinstance(build_adapter(NATIVE_URL), GeminiAdapter)
    assert isinstance(build_adapter(COMPAT_URL), OpenAICompatibleAdapter)
    assert isinstance(build_adapter(COMPAT_URL, wire_format="gemini"), GeminiAdapter)
    assert isinstance(build_adapter(NATIVE_URL, wire_format="openai"), OpenAICompatibleAdapter)

    service = BenchmarkService(repo=None, reporter=None)
    assert isinstance(service._adapter_for("gemini", NATIVE_URL), GeminiAdapter)  # noqa: SLF001
    assert isinstance(service._adapter_for("vllm", NATIVE_URL), GeminiAdapter)  # noqa: SLF001
    with pytest.raises(ValueError, match="gemini"):
        service._adapter_for("not-a-backend")  # noqa: SLF001


@pytest.mark.parametrize(
    ("messages", "expected_contents", "expected_system"),
    [
        (
            [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}],
            [{"role": "user", "parts": [{"text": "Hi"}]}],
            {"parts": [{"text": "Be terse."}]},
        ),
        (
            [{"role": "system", "content": "One."}, {"role": "system", "content": "Two."}],
            [],
            {"parts": [{"text": "One.\n\nTwo."}]},
        ),
        (
            [{"role": "assistant", "content": "Sure"}],
            [{"role": "model", "parts": [{"text": "Sure"}]}],
            None,
        ),
        (
            [{**_assistant_call("get_weather", '{"city": "Berlin"}', "call_1"), "content": ""}],
            [
                {
                    "role": "model",
                    "parts": [_fc_part("get_weather", {"city": "Berlin"}, call_id="call_1")],
                }
            ],
            None,
        ),
        (
            [_assistant_call("f", "{oops")],
            [{"role": "model", "parts": [_fc_part("f", call_id="c")]}],
            None,
        ),
        (
            [_assistant_call("f", "{}", extra={"thoughtSignature": "sig-abc"})],
            [{"role": "model", "parts": [_fc_part("f", call_id="c", sig="sig-abc")]}],
            None,
        ),
        (
            [_assistant_call("f", "{}", extra={"google": {"thought_signature": "sig-xyz"}})],
            [{"role": "model", "parts": [_fc_part("f", call_id="c", sig="sig-xyz")]}],
            None,
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "extra_content": {"gemini": {"thought_signature": "sig-empty-turn"}},
                }
            ],
            [{"role": "model", "parts": [{"text": "", "thoughtSignature": "sig-empty-turn"}]}],
            None,
        ),
        (
            [
                _assistant_call("get_weather", "{}", "c1"),
                {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 12}'},
            ],
            [
                {"role": "model", "parts": [_fc_part("get_weather", call_id="c1")]},
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "c1",
                                "name": "get_weather",
                                "response": {"temp": 12},
                            }
                        }
                    ],
                },
            ],
            None,
        ),
        (
            [{"role": "tool", "name": "f", "tool_call_id": "c", "content": "plain text"}],
            [
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "c",
                                "name": "f",
                                "response": {"result": "plain text"},
                            }
                        }
                    ],
                }
            ],
            None,
        ),
    ],
)
def test_message_translation(
    messages: list[dict[str, Any]],
    expected_contents: list[dict[str, Any]],
    expected_system: dict[str, Any] | None,
) -> None:
    contents, system = _to_gemini_contents(messages)
    assert system == expected_system
    assert contents == expected_contents


def test_parallel_tool_results_and_shared_signature() -> None:
    merged, _ = _to_gemini_contents(
        [
            {"role": "tool", "name": "a", "tool_call_id": "c1", "content": "{}"},
            {"role": "tool", "name": "b", "tool_call_id": "c2", "content": "{}"},
        ]
    )
    assert len(merged) == 1
    assert len(merged[0]["parts"]) == 2

    parallel_contents, _ = _to_gemini_contents(
        [
            {
                "role": "assistant",
                "content": "",
                "extra_content": {"thoughtSignature": "sig-shared"},
                "tool_calls": [
                    {"id": "c1", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "function": {"name": "b", "arguments": "{}"}},
                ],
            }
        ]
    )
    parts = parallel_contents[0]["parts"]
    assert parts[0].get("thoughtSignature") == "sig-shared"
    assert "thoughtSignature" not in parts[1]


def test_tool_schema_and_tool_config_translation() -> None:
    def make_tool(parameters: dict[str, Any] | None) -> dict[str, Any]:
        fn: dict[str, Any] = {"name": "get_weather", "description": "Weather"}
        if parameters is not None:
            fn["parameters"] = parameters
        return {"type": "function", "function": fn}

    tools = _to_gemini_tools(
        [make_tool({"type": "object", "properties": {"city": {"type": "string"}}})]
    )
    assert tools is not None
    decl = tools[0]["functionDeclarations"][0]
    assert decl["name"] == "get_weather"
    assert decl["parameters"]["type"] == "OBJECT"
    assert decl["parameters"]["properties"]["city"]["type"] == "STRING"

    empty_tools = _to_gemini_tools([make_tool({"type": "object", "properties": {}})])
    assert empty_tools is not None
    assert "parameters" not in empty_tools[0]["functionDeclarations"][0]
    assert _to_gemini_tools([]) is None
    assert _to_gemini_tools(None) is None

    converted = _to_gemini_schema(
        {
            "$schema": "https://json-schema.org/draft-07/schema#",
            "type": "object",
            "additionalProperties": False,
            "properties": {"n": {"type": "integer", "default": 1, "description": "count"}},
            "required": ["n"],
        }
    )
    assert "$schema" not in converted
    assert "additionalProperties" not in converted
    assert "default" not in converted["properties"]["n"]
    assert converted["properties"]["n"]["description"] == "count"
    assert converted["required"] == ["n"]
    arr = _to_gemini_schema(
        {"type": "array", "items": {"type": "string", "additionalProperties": True}}
    )
    assert arr["items"] == {"type": "STRING"}

    for choice, mode in [("auto", "AUTO"), ("none", "NONE"), ("required", "ANY"), ("any", "ANY")]:
        assert _to_tool_config(choice) == {"functionCallingConfig": {"mode": mode}}
    assert _to_tool_config({"type": "function", "function": {"name": "get_weather"}}) == {
        "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}
    }


@pytest.mark.parametrize(
    ("raw_schema", "expected"),
    [
        ({"type": ["string", "null"]}, {"type": "STRING", "nullable": True}),
        ({"type": ["null", "integer"]}, {"type": "INTEGER", "nullable": True}),
        (
            {"type": ["string", "null"], "nullable": False, "description": "city"},
            {"type": "STRING", "nullable": True, "description": "city"},
        ),
        ({"type": ["string", "integer"]}, {"anyOf": [{"type": "STRING"}, {"type": "INTEGER"}]}),
        (
            {"type": ["string", "integer", "null"]},
            {"anyOf": [{"type": "STRING"}, {"type": "INTEGER"}], "nullable": True},
        ),
        ({"type": ["null"]}, {"nullable": True}),
    ],
)
def test_to_gemini_schema_handles_nullable_and_union_type_lists(
    raw_schema: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert _to_gemini_schema(raw_schema) == expected


def test_generation_config_and_minimal_request() -> None:
    assert _generation_config(
        temperature=0.0, max_tokens=256, response_format=None, extra_params=None
    ) == {"temperature": 0.0, "maxOutputTokens": 256}

    aliased = _generation_config(
        temperature=0.0,
        max_tokens=1024,
        response_format=None,
        extra_params={
            "top_p": 0.9,
            "top_k": 40,
            "stop": "END",
            "max_completion_tokens": 256,
            "guided_json": {"a": 1},
        },
    )
    assert (
        aliased["topP"],
        aliased["topK"],
        aliased["stopSequences"],
        aliased["maxOutputTokens"],
    ) == (0.9, 40, ["END"], 256)
    assert "guided_json" not in aliased

    no_think = _generation_config(
        temperature=0.0,
        max_tokens=256,
        response_format=None,
        extra_params={"chat_template_kwargs": {"enable_thinking": False}},
    )
    think_on = _generation_config(
        temperature=0.0,
        max_tokens=256,
        response_format=None,
        extra_params={"chat_template_kwargs": {"enable_thinking": True}},
    )
    assert no_think["thinkingConfig"] == {"thinkingBudget": 0}
    assert "thinkingConfig" not in think_on

    json_cfg = _generation_config(
        temperature=0.0,
        max_tokens=16,
        response_format={
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object", "properties": {}}},
        },
        extra_params=None,
    )
    assert json_cfg["responseMimeType"] == "application/json"
    assert json_cfg["responseSchema"]["type"] == "OBJECT"

    url, payload, headers = minimal_request(
        NATIVE_URL,
        "gemini-2.5-flash",
        None,
        wire_format="gemini",
        extra_params={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert ":generateContent" in url
    assert "x-goog-api-key" not in headers
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert payload["contents"][0]["parts"][0]["text"] == "Say hello."


@pytest.mark.parametrize(
    ("raw", "checks"),
    [
        (
            _cand(
                {"text": "Hello"},
                finish="STOP",
                usageMetadata={"promptTokenCount": 11, "candidatesTokenCount": 2},
            ),
            dict(content="Hello", prompt_tokens=11, completion_tokens=2, finish_reason="stop"),
        ),
        (
            _cand({"text": "thinking…", "thought": True}, {"text": "Answer"}),
            dict(content="Answer", reasoning="thinking…"),
        ),
        (
            {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}},
            dict(content="[no content: SAFETY]", finish_reason="safety"),
        ),
        (
            _cand(finish="STOP", promptFeedback={"blockReason": "SAFETY"}),
            dict(content="[no content: SAFETY]", finish_reason="safety"),
        ),
        (
            _cand(finish="stop"),
            dict(content="", finish_reason="stop"),
        ),
        (
            _cand(finish="MAX_TOKENS"),
            dict(content="[no content: MAX_TOKENS]", finish_reason="length"),
        ),
        (_cand({"text": "ok"}, finish="SAFETY"), dict(finish_reason="safety")),
        (
            {"error": {"code": 503, "message": "Service unavailable"}},
            dict(transport_error_status=503, transport_error_is_infrastructure=True),
        ),
        (
            _cand({"text": "partial"}, error={"code": 503, "message": "overloaded"}),
            dict(transport_error_status=503),
        ),
    ],
)
def test_response_parsing(raw: dict[str, Any], checks: dict[str, Any]) -> None:
    res = GeminiAdapter._parse_response(raw, elapsed_ms=1.0)  # noqa: SLF001
    for attr, val in checks.items():
        assert getattr(res, attr) == val


def test_response_parsing_function_calls_ids_and_usage() -> None:
    sig_res = GeminiAdapter._parse_response(  # noqa: SLF001
        _cand(_fc_part("get_weather", {"city": "NYC"}, sig="sig")), elapsed_ms=1.0
    )
    call = sig_res.tool_calls[0]
    assert call.name == "get_weather"
    assert json.loads(call.arguments_str) == {"city": "NYC"}
    assert call.extra_content == {"thoughtSignature": "sig"}

    ids_res = GeminiAdapter._parse_response(  # noqa: SLF001
        _cand(_fc_part("a"), _fc_part("b")), elapsed_ms=1.0
    )
    assert [c.id for c in ids_res.tool_calls] == ["tool_call_1", "tool_call_2"]

    for usage, expected in [
        ({"promptTokenCount": 1, "candidatesTokenCount": 5, "thoughtsTokenCount": 7}, 12),
        ({"promptTokenCount": 1, "thoughtsTokenCount": 7}, 7),
        ({"promptTokenCount": 1, "candidatesTokenCount": 5}, 5),
        ({"promptTokenCount": 1}, None),
    ]:
        parsed = GeminiAdapter._parse_response(  # noqa: SLF001
            _cand({"text": "ok"}, usageMetadata=usage), elapsed_ms=1.0
        )
        assert parsed.completion_tokens == expected


class _StreamResponse:
    def __init__(self, lines: list[str], *, json_bytes: bytes | None = None) -> None:
        self._lines = lines
        self._json_bytes = json_bytes
        self.headers = {"content-type": "application/json"} if json_bytes is not None else {}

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


def _stream_run(lines: list[str], *, json_bytes: bytes | None = None):
    class _Client:
        def stream(self, method: str, url: str, **kwargs: Any):
            class _Ctx:
                async def __aenter__(self):
                    return _StreamResponse(lines, json_bytes=json_bytes)

                async def __aexit__(self, *args: object) -> None:
                    return None

            return _Ctx()

    return asyncio.run(GeminiAdapter()._stream_request(_Client(), "http://x", {}, {}))  # type: ignore[arg-type]  # noqa: SLF001


def _sse_data(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj)}"


def test_stream_parsing_variants() -> None:
    multi = _stream_run(
        [
            _sse_data(_cand({"text": "Hel"})),
            _sse_data(_cand({"text": "lo"})),
            _sse_data(_cand(_fc_part("f", {"x": 1}))),
            _sse_data({"usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}}),
            "data: [DONE]",
        ]
    )
    assert (multi.content, [c.name for c in multi.tool_calls], multi.prompt_tokens) == (
        "Hello",
        ["f"],
        7,
    )
    assert multi.completion_tokens == 3
    assert multi.ttft_ms is not None

    thought = _stream_run([_sse_data(_cand({"text": "thinking", "thought": True})), "data: [DONE]"])
    assert (thought.content, thought.reasoning) == ("", "thinking")
    assert thought.ttft_ms is not None

    ok_line = _sse_data(_cand({"text": "ok"}))
    assert _stream_run(["data: not-json", ": keepalive", ok_line]).content == "ok"
    assert _stream_run(["data: 5", ok_line]).content == "ok"
    assert (
        _stream_run(
            ['data:{"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}', "data:[DONE]"]
        ).content
        == "ok"
    )
    assert _stream_run([], json_bytes=json.dumps(_cand({"text": "ok"})).encode()).content == "ok"

    thinking_usage = _stream_run(
        [
            _sse_data(
                _cand(
                    {"text": "hi"},
                    usageMetadata={
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 5,
                        "thoughtsTokenCount": 200,
                        "totalTokenCount": 215,
                    },
                )
            )
        ]
    )
    assert (thinking_usage.prompt_tokens, thinking_usage.completion_tokens) == (10, 205)

    err_drop = _stream_run(
        [
            _sse_data(_cand({"text": "par"}, _fc_part("f"))),
            _sse_data(
                {
                    "error": {
                        "code": 503,
                        "message": "The model is overloaded.",
                        "status": "UNAVAILABLE",
                    }
                }
            ),
        ]
    )
    assert (
        err_drop.transport_error_status,
        err_drop.transport_error_is_infrastructure,
        err_drop.tool_calls,
    ) == (503, True, [])
    assert err_drop.content == "[server error 503] The model is overloaded."


@pytest.mark.parametrize(
    ("error", "status", "infrastructure"),
    [
        ({"code": 429, "message": "quota"}, 429, True),
        ({"code": 400, "message": "bad request"}, 400, False),
        ({"code": "UNAVAILABLE", "message": "x"}, 500, True),
        ("backend crashed", 500, True),
    ],
)
def test_stream_error_chunk_status_classification(
    error: object, status: int, infrastructure: bool
) -> None:
    res = _stream_run([_sse_data({"error": error})])
    assert (res.transport_error_status, res.transport_error_is_infrastructure) == (
        status,
        infrastructure,
    )


@pytest.mark.asyncio
async def test_gemini_http_transports_signatures_retries_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _call(handler, *, max_retries: int = 0, stream: bool = True):
        adapter = GeminiAdapter(max_retries=max_retries)
        adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
        try:
            return await adapter.chat_completion(
                model="gemini-3-pro",
                messages=[{"role": "user", "content": "hi"}],
                base_url=NATIVE_URL,
                stream=stream,
            )
        finally:
            await adapter.aclose()

    def _sse_resp(text: str | bytes) -> httpx.Response:
        kw = {"content": text} if isinstance(text, bytes) else {"text": text}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, **kw)

    # 1. CRLF multi-line SSE thoughtSignature round-trip + SAFETY block
    pretty = "\r\n".join(
        f"data: {ln}" for ln in json.dumps(_cand({"text": "Hello"}), indent=2).splitlines()
    )
    final_sig = json.dumps(
        _cand({"text": "", "thoughtSignature": "sig-final-chunk"}, finish="STOP")
    )
    res = await _call(lambda _r: _sse_resp(f"{pretty}\r\n\r\ndata: {final_sig}\r\n\r\n".encode()))
    assert res.content == "Hello"
    assert res.message_extra_content == {"thoughtSignature": "sig-final-chunk"}
    contents, _ = _to_gemini_contents([{"role": "user", "content": "hi"}, _assistant_message(res)])
    assert contents[1]["parts"] == [{"text": "Hello", "thoughtSignature": "sig-final-chunk"}]

    blocked = await _call(
        lambda _r: _sse_resp(f"{_sse_data({'promptFeedback': {'blockReason': 'SAFETY'}})}\n\n")
    )
    assert blocked.content == "[no content: SAFETY]"

    # 2. 4xx graceful error, 5xx retries & exhaustion
    err400 = await _call(
        lambda _r: httpx.Response(400, text='{"error": {"message": "invalid tool schema"}}')
    )
    assert err400.transport_error_status == 400
    assert "invalid tool schema" in err400.content
    assert err400.tool_calls == []

    monkeypatch.setattr(http_retry, "_backoff_delay", lambda *args: 0.0)
    tries = {"n": 0}
    with pytest.raises(httpx.HTTPStatusError):
        await _call(
            lambda _r: (
                tries.__setitem__("n", tries["n"] + 1),
                httpx.Response(503, text="unavailable"),
            )[1],
            max_retries=1,
        )
    assert tries["n"] == 2

    # 3. Modes: SSE call signature, JSON array, error JSON array, bad JSON, comment-only SSE
    sse_call = (
        _sse_data(
            _cand(
                {"text": "Checking...", "thought": True},
                _fc_part("get_weather", {"city": "Berlin"}, call_id="call_sig_1", sig="sig-call-1"),
                finish="STOP",
            )
        )
        + "\n\ndata: [DONE]\n\n"
    )
    responses = {
        "sse": _sse_resp(sse_call),
        "json-array": httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json=[
                _cand({"text": "Hel"}),
                _cand({"text": "lo", "thoughtSignature": "sig-arr"}, finish="STOP"),
            ],
        ),
        "error-array": httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json=[_cand({"text": "partial"}), {"error": {"code": 503, "message": "overloaded"}}],
        ),
        "bad-json": httpx.Response(
            200, headers={"content-type": "application/json"}, content=b"42"
        ),
        "empty-sse": _sse_resp(": comment only\n\n"),
    }
    mode_results = {m: await _call(lambda r, m=m: responses[m]) for m in responses}
    assert mode_results["sse"].reasoning == "Checking..."
    assert mode_results["sse"].tool_calls[0].extra_content == {"thoughtSignature": "sig-call-1"}
    assert mode_results["json-array"].content == "Hello"
    assert mode_results["json-array"].message_extra_content == {"thoughtSignature": "sig-arr"}
    assert mode_results["error-array"].transport_error_status == 503
    assert "overloaded" in mode_results["error-array"].content
    assert mode_results["bad-json"].malformed
    assert mode_results["empty-sse"].malformed

    # 4. Usage merge with null promptTokenCount, string JSON args, tail after [DONE]
    merge_sse = "\n\n".join(
        [
            "data: {",
            "data:   ",
            _sse_data(
                _cand(
                    _fc_part("lookup", '{"city": "Tokyo"}', sig="sig-1"),
                    usageMetadata={"promptTokenCount": 14},
                )
            ),
            _sse_data(
                _cand(
                    {"text": "Done"},
                    finish="STOP",
                    usageMetadata={"promptTokenCount": None, "candidatesTokenCount": 6},
                )
            ),
            "data: [DONE]",
            _sse_data(_cand({"text": "TAIL"})),
        ]
    )
    merged = await _call(lambda _r: _sse_resp(merge_sse))
    assert (merged.content, merged.prompt_tokens, merged.completion_tokens) == ("Done", 14, 6)
    assert merged.tool_calls[0].arguments == {"city": "Tokyo"}
    assert merged.tool_calls[0].extra_content == {"thoughtSignature": "sig-1"}

    # 5. Client closed during retry reopens cleanly
    gem_retry = GeminiAdapter(max_retries=1)
    n = {"i": 0}

    def retry_handler(_r: httpx.Request) -> httpx.Response:
        n["i"] += 1
        return (
            httpx.Response(503, json={"error": {"code": 503, "message": "busy"}})
            if n["i"] == 1
            else httpx.Response(200, json=_cand({"text": "ok"}, finish="STOP"))
        )

    c1, c2 = (
        httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)),
        httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)),
    )
    gem_retry._client = c1  # noqa: SLF001

    def _reopen_client():
        if gem_retry._client is None or gem_retry._client.is_closed:  # noqa: SLF001
            gem_retry._client = c2  # noqa: SLF001
        return gem_retry._client  # noqa: SLF001

    monkeypatch.setattr(gem_retry, "_get_client", _reopen_client)
    monkeypatch.setattr(
        http_retry,
        "_backoff_delay",
        lambda *a: (asyncio.get_running_loop().create_task(gem_retry.aclose()), 0.0)[1],
    )
    recovered = await gem_retry.chat_completion(
        model="gemini-2.5-flash", messages=[{"role": "user", "content": "hi"}], base_url=NATIVE_URL
    )
    assert recovered.content == "ok"
    await gem_retry.aclose()


@pytest.mark.parametrize(
    ("model", "effort", "expected_thinking_cfg"),
    [
        ("gemini-2.5-flash", "off", {"thinkingBudget": 0}),
        ("gemini-2.5-flash", "none", {"thinkingBudget": 0}),
        ("gemini-2.5-flash", "minimal", {"thinkingBudget": 1024}),
        ("gemini-2.5-flash", "low", {"thinkingBudget": 2048}),
        ("gemini-2.5-pro", "medium", {"thinkingBudget": 8192}),
        ("gemini-2.5-pro", "high", {"thinkingBudget": 16384}),
        ("gemini-2.5-pro", "xhigh", {"thinkingBudget": 24576}),
        ("gemini-2.5-pro", "max", {"thinkingBudget": 32768}),
        ("gemini-3-flash", "off", {"thinkingBudget": 0}),
        ("gemini-3-flash", "minimal", {"thinkingLevel": "MINIMAL"}),
        ("gemini-3-flash", "low", {"thinkingLevel": "LOW"}),
        ("gemini-3-pro", "medium", {"thinkingLevel": "MEDIUM"}),
        ("gemini-3.5-pro", "high", {"thinkingLevel": "HIGH"}),
        ("models/gemini-4-pro", "xhigh", {"thinkingLevel": "XHIGH"}),
    ],
)
def test_gemini_effort_wire_mapping(
    model: str, effort: str, expected_thinking_cfg: dict[str, Any]
) -> None:
    cfg = _generation_config(
        temperature=0.0,
        max_tokens=1024,
        response_format=None,
        extra_params={"reasoning_effort": effort},
        model=model,
    )
    assert cfg["thinkingConfig"] == expected_thinking_cfg

    _, probe_payload, _ = minimal_request(
        NATIVE_URL,
        model,
        None,
        wire_format="gemini",
        extra_params={"reasoning_effort": effort},
    )
    assert probe_payload["generationConfig"]["thinkingConfig"] == expected_thinking_cfg


@pytest.mark.parametrize(
    ("model", "effort", "match"),
    [
        ("gemini-3-flash", "max", "not supported for Gemini 3\\+/4\\+"),
        ("gemini-2.0-flash", "high", "unrecognized Gemini model"),
        ("gemini-flash-latest", "low", "unrecognized Gemini model"),
        ("custom-proxy-model", "low", "thinkingConfig"),
        ("", "low", "unrecognized Gemini model"),
    ],
)
def test_gemini_effort_rejects_unsupported_level_or_unrecognized_model(
    model: str, effort: str, match: str, caplog: pytest.LogCaptureFixture
) -> None:
    from tool_eval_bench.domain.effort import (
        effort_extra_params,
        gemini_thinking_config_for_effort,
    )

    # CLI/matrix validation fails fast without guessing.
    with pytest.raises(ValueError, match=match):
        gemini_thinking_config_for_effort(effort, model=model)
    with pytest.raises(ValueError, match=match):
        effort_extra_params(effort, wire_format="gemini", model=model)

    # Raw unvalidated reasoning_effort in adapter extra_params logs and drops instead of crashing mid-run.
    with caplog.at_level("WARNING", logger="tool_eval_bench.adapters.gemini"):
        cfg = _generation_config(
            temperature=0.0,
            max_tokens=1024,
            response_format=None,
            extra_params={"reasoning_effort": effort},
            model=model,
        )
    assert "thinkingConfig" not in cfg
    assert "Dropping reasoning_effort=" in caplog.text


@pytest.mark.asyncio
async def test_gemini_adapter_wire_payload_effort_and_explicit_override() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content))
        return httpx.Response(200, json=_cand({"text": "ok"}, finish="STOP"))

    adapter = GeminiAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    try:
        await adapter.chat_completion(
            model="gemini-3-flash",
            messages=[{"role": "user", "content": "hi"}],
            base_url=NATIVE_URL,
            extra_params={"reasoning_effort": "xhigh"},
        )
        # Explicit thinkingConfig overrides reasoning_effort without merging thinkingLevel + thinkingBudget.
        await adapter.chat_completion(
            model="gemini-3-flash",
            messages=[{"role": "user", "content": "hi"}],
            base_url=NATIVE_URL,
            extra_params={
                "reasoning_effort": "high",
                "thinkingConfig": {"thinkingBudget": 4096},
            },
        )
    finally:
        await adapter.aclose()

    assert seen_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "XHIGH"}
    assert seen_payloads[1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 4096}


def test_chunks_result_does_not_mutate_tool_calls_in_place() -> None:
    chunks = _Chunks()
    chunks.add(_cand(_fc_part("first"), _fc_part("second", call_id="explicit_2")))

    first = chunks.result(elapsed_ms=1.0)
    second = chunks.result(elapsed_ms=2.0)

    assert [c.id for c in first.tool_calls] == ["tool_call_1", "explicit_2"]
    assert [c.id for c in second.tool_calls] == ["tool_call_1", "explicit_2"]
    assert chunks.tool_calls[0].id == ""
    assert chunks.tool_calls[1].id == "explicit_2"
    assert first.tool_calls[0] is not chunks.tool_calls[0]


@pytest.mark.parametrize(
    ("chunk_list", "expected_content", "expected_finish", "expected_reasoning"),
    [
        (
            [
                {"promptFeedback": {"blockReason": "SAFETY"}},
                _cand(finish="STOP"),
            ],
            "[no content: SAFETY]",
            "safety",
            None,
        ),
        (
            [
                {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
            ],
            "[no content: PROHIBITED_CONTENT]",
            "prohibited_content",
            None,
        ),
        (
            [
                {"promptFeedback": {"blockReason": "SAFETY"}},
                _cand({"text": "allowed"}, finish="STOP"),
            ],
            "allowed",
            "stop",
            None,
        ),
        (
            [
                {"promptFeedback": {"blockReason": "SAFETY"}},
                _cand({"text": "thinking", "thought": True}, finish="STOP"),
            ],
            "",
            "stop",
            "thinking",
        ),
        (
            [
                {"promptFeedback": {"blockReason": "SAFETY"}},
                _cand(_fc_part("lookup"), finish="STOP"),
            ],
            "",
            "stop",
            None,
        ),
        (
            [
                {"promptFeedback": {"blockReason": "SAFETY"}},
                _cand(finish="MAX_TOKENS"),
            ],
            "[no content: MAX_TOKENS]",
            "length",
            None,
        ),
        (
            [_cand(finish="STOP")],
            "",
            "stop",
            None,
        ),
    ],
)
def test_chunks_block_reason_precedence(
    chunk_list: list[dict[str, Any]],
    expected_content: str,
    expected_finish: str | None,
    expected_reasoning: str | None,
) -> None:
    chunks = _Chunks()
    for chunk in chunk_list:
        chunks.add(chunk)

    res = chunks.result(elapsed_ms=1.0)
    assert res.content == expected_content
    assert res.finish_reason == expected_finish
    assert res.reasoning == expected_reasoning


def test_chunks_consume_ignores_chunks_after_error() -> None:
    chunks = _Chunks()
    assert chunks.consume(_cand({"text": "prefix"}), started=0.0) is None
    err = chunks.consume({"error": {"code": 503, "message": "overloaded"}}, started=0.0)
    assert err is not None
    assert err.transport_error_status == 503
    assert chunks._terminated is True  # noqa: SLF001

    assert (
        chunks.consume(
            _cand(
                {"text": "late"},
                _fc_part("should_not_appear"),
                finish="STOP",
                usageMetadata={"promptTokenCount": 99},
            ),
            started=0.0,
        )
        is None
    )
    assert chunks.texts == ["prefix"]
    assert chunks.tool_calls == []
    assert chunks.raw_finish_reason is None
    assert chunks.usage == {}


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
def test_gemini_rejects_non_finite_tool_arguments_and_tool_results(raw_args: Any) -> None:
    from tool_eval_bench.adapters.gemini import _tool_result_response

    if isinstance(raw_args, str):
        assert _tool_result_response(raw_args) == {"result": raw_args}

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": raw_args},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "calc",
            "content": raw_args if isinstance(raw_args, str) else '{"x": 1e309}',
        },
    ]
    contents, _ = _to_gemini_contents(messages)  # type: ignore[arg-type]
    assert contents[1]["parts"][0]["functionCall"]["args"] == {}
    req = httpx.Request("POST", NATIVE_URL, json={"contents": contents})
    reloaded = json.loads(req.content)
    assert reloaded["contents"][1]["parts"][0]["functionCall"]["args"] == {}
    assert isinstance(
        reloaded["contents"][2]["parts"][0]["functionResponse"]["response"]["result"], str
    )


@pytest.mark.parametrize(
    ("raw_schema", "expected"),
    [
        pytest.param({"type": "null"}, {"nullable": True}, id="string-null-type"),
        pytest.param({"type": " NULL "}, {"nullable": True}, id="padded-null-type"),
        pytest.param({"type": "   "}, {}, id="blank-string-type-dropped"),
        pytest.param(
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"type": "STRING", "nullable": True},
            id="anyof-single-nullable-collapses",
        ),
        pytest.param(
            {
                "anyOf": [{"type": "null"}, {"type": "integer", "minimum": 0}],
                "description": "age",
            },
            {"type": "INTEGER", "minimum": 0, "nullable": True, "description": "age"},
            id="anyof-nullable-preserves-parent-description",
        ),
        pytest.param(
            {"anyOf": [{"type": "string", "nullable": False}, {"type": "null"}], "nullable": False},
            {"type": "STRING", "nullable": True},
            id="anyof-null-branch-overrides-false-nullable",
        ),
        pytest.param(
            {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]},
            {"anyOf": [{"type": "STRING"}, {"type": "INTEGER"}], "nullable": True},
            id="anyof-multi-branch-nullable",
        ),
        pytest.param({"anyOf": [{"type": "null"}]}, {"nullable": True}, id="anyof-only-null"),
        pytest.param(
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            {"anyOf": [{"type": "STRING"}, {"type": "INTEGER"}]},
            id="anyof-non-null-preserved",
        ),
        pytest.param({"anyOf": "not-a-list"}, {}, id="anyof-non-list-dropped"),
        pytest.param(
            {"type": "object", "properties": {}},
            {"type": "OBJECT"},
            id="empty-object-properties-omitted",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {
                    "meta": {"type": "object", "properties": {}},
                    "tag": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "empty_nested_opt": {
                        "anyOf": [{"type": "object", "properties": {}}, {"type": "null"}]
                    },
                },
            },
            {
                "type": "OBJECT",
                "properties": {
                    "meta": {"type": "OBJECT"},
                    "tag": {"type": "STRING", "nullable": True},
                    "empty_nested_opt": {"type": "OBJECT", "nullable": True},
                },
            },
            id="nested-empty-properties-and-anyof-null",
        ),
    ],
)
def test_to_gemini_schema_null_anyof_and_empty_nested_properties(
    raw_schema: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert _to_gemini_schema(raw_schema) == expected


@pytest.mark.parametrize(
    ("extra_params", "expected_stops"),
    [
        pytest.param({"stopSequences": ["END", "HALT"]}, ["END", "HALT"], id="native-list"),
        pytest.param({"stopSequences": "END"}, ["END"], id="native-str"),
        pytest.param({"stop_sequences": ["STOP"]}, ["STOP"], id="snake-list"),
        pytest.param({"stop_sequences": "STOP"}, ["STOP"], id="snake-str"),
        pytest.param({"stop": ["DONE"]}, ["DONE"], id="openai-list"),
    ],
)
def test_generation_config_preserves_stop_sequence_keys(
    extra_params: dict[str, Any], expected_stops: list[str]
) -> None:
    cfg = _generation_config(
        temperature=0.0,
        max_tokens=128,
        response_format=None,
        extra_params=extra_params,
    )
    assert cfg["stopSequences"] == expected_stops
