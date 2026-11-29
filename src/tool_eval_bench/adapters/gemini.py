"""Native Gemini API adapter (https://ai.google.dev/api).

Speaks ``:generateContent`` / ``:streamGenerateContent`` directly rather than
going through Google's OpenAI compatibility layer.  The benchmark's internal
message and tool shapes stay OpenAI-flavoured — this adapter translates in both
directions so scenarios, evaluators, and reports are format-agnostic.

Translation notes that are not obvious from the shapes alone:

* System messages become ``systemInstruction``; Gemini's ``contents`` only
  accepts the ``user`` and ``model`` roles.
* Tool results go back as a ``user`` turn carrying ``functionResponse`` parts,
  matched to their call by name and id.
* Gemini 3 returns a ``thoughtSignature`` alongside a function call and requires
  it to be echoed back on the next request, so it round-trips through
  ``ProviderToolCall.extra_content``.
* JSON Schema is narrowed to the subset the API's ``Schema`` accepts; leaving
  ``additionalProperties`` or ``$schema`` in a declaration is rejected with a
  400 rather than ignored.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from tool_eval_bench.adapters.http_retry import (
    PreEventLines,
    RetryingHTTPAdapter,
    SseDataBuffer,
    stream_error_is_infrastructure,
)
from tool_eval_bench.adapters.wire_format import gemini_generate_url
from tool_eval_bench.domain.adapters import (
    RETRYABLE_STATUS_CODES,
    BackendAdapter,
    ChatCompletionResult,
    ProviderToolCall,
)
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage
from tool_eval_bench.utils.urls import redact_url as _redact_url

logger = logging.getLogger(__name__)


def _finish_reason(value: Any) -> str | None:
    """Map Gemini's finishReason onto the OpenAI vocabulary the runner reads."""
    if not value:
        return None
    reason = str(value).upper()
    if reason == "MAX_TOKENS":
        return "length"
    if reason == "STOP":
        return "stop"
    return reason.lower()


def _sse_payload(line: str) -> str | None:
    """Return the payload from an SSE data line.

    The optional space after ``data:`` is part of the SSE grammar, not a
    requirement.  Google and compatible gateways have emitted both
    ``data: {...}`` and ``data:{...}`` forms.
    """
    if not line.startswith("data:"):
        return None
    payload = line[5:]
    return payload[1:] if payload.startswith(" ") else payload


# Keys of the OpenAPI-derived ``Schema`` the API accepts in a function
# declaration.  Anything else (``additionalProperties``, ``$schema``,
# ``default``, ``exclusiveMinimum``, …) is a 400, so it is dropped.
_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "format",
        "title",
        "description",
        "nullable",
        "enum",
        "items",
        "properties",
        "required",
        "anyOf",
        "propertyOrdering",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
    }
)

# OpenAI sampling knobs that have a direct generationConfig equivalent.
_GENERATION_CONFIG_ALIASES: dict[str, str] = {
    "top_p": "topP",
    "topP": "topP",
    "top_k": "topK",
    "topK": "topK",
    "seed": "seed",
    "stop": "stopSequences",
    "presence_penalty": "presencePenalty",
    "frequency_penalty": "frequencyPenalty",
}

# Request-level keys a caller may set through --backend-kwargs; passed through
# untouched so Gemini-only features stay reachable.
_PASSTHROUGH_REQUEST_KEYS: frozenset[str] = frozenset(
    {"safetySettings", "cachedContent", "toolConfig", "labels"}
)

_TOOL_CHOICE_MODES: dict[str, str] = {
    "auto": "AUTO",
    "none": "NONE",
    "required": "ANY",
    "any": "ANY",
}


def _thought_signature(extra_content: Any) -> str | None:
    """Pull a thought signature out of whichever shape it round-tripped in.

    The native API nests it on the part; Google's OpenAI compatibility layer
    reports it under a provider extension.  Accept both so a trace recorded
    through one format can be replayed through the other.
    """
    if not isinstance(extra_content, dict):
        return None
    for container in (extra_content, extra_content.get("google"), extra_content.get("gemini")):
        if not isinstance(container, dict):
            continue
        for key in ("thoughtSignature", "thought_signature"):
            value = container.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _to_gemini_schema(schema: Any) -> Any:
    """Narrow a JSON Schema to the subset accepted by a function declaration."""
    if isinstance(schema, list):
        return [_to_gemini_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    converted: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _SCHEMA_KEYS:
            continue
        if key == "type" and isinstance(value, str):
            converted[key] = value.upper()
        elif key == "properties" and isinstance(value, dict):
            converted[key] = {name: _to_gemini_schema(sub) for name, sub in value.items()}
        elif key in ("items", "anyOf"):
            converted[key] = _to_gemini_schema(value)
        else:
            converted[key] = value
    return converted


def _to_gemini_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Convert OpenAI tool definitions into a single Gemini ``Tool`` entry."""
    if not tools:
        return None
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        func = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(func, dict) or not func.get("name"):
            continue
        declaration: dict[str, Any] = {"name": func["name"]}
        if func.get("description"):
            declaration["description"] = func["description"]
        parameters = func.get("parameters")
        # An empty object schema is rejected; omit parameters for no-arg tools.
        if isinstance(parameters, dict) and parameters.get("properties"):
            declaration["parameters"] = _to_gemini_schema(parameters)
        declarations.append(declaration)
    if not declarations:
        return None
    return [{"functionDeclarations": declarations}]


def _to_tool_config(tool_choice: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """Map an OpenAI ``tool_choice`` onto ``functionCallingConfig``."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        mode = _TOOL_CHOICE_MODES.get(tool_choice.lower())
        if mode is None:
            return None
        return {"functionCallingConfig": {"mode": mode}}
    func = tool_choice.get("function") if isinstance(tool_choice, dict) else None
    name = func.get("name") if isinstance(func, dict) else None
    if not name:
        return None
    return {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [name]}}


def _tool_result_response(content: Any, name: str) -> dict[str, Any]:
    """Wrap a tool result in the object ``functionResponse.response`` requires."""
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return {"result": content}
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    return {"result": content}


def _to_gemini_contents(
    messages: list[ChatMessage],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Split OpenAI-style messages into ``contents`` plus ``systemInstruction``."""
    contents: list[dict[str, Any]] = []
    system_texts: list[str] = []
    # Tool results reference a call id; Gemini matches on the function name, so
    # keep the mapping from the assistant turn that requested the call.
    call_names: dict[str, str] = {}

    def append(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        # Consecutive same-role turns (parallel tool results) merge into one.
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
            return
        contents.append({"role": role, "parts": parts})

    for message in messages:
        role = message.get("role")
        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""

        if role == "system":
            if content:
                system_texts.append(content)
            continue

        if role == "user":
            append("user", [{"text": content}] if content else [])
            continue

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            raw_tool_calls = message.get("tool_calls")
            tool_calls_list = raw_tool_calls if isinstance(raw_tool_calls, list) else []
            msg_signature = _thought_signature(message.get("extra_content"))
            if content:
                text_part: dict[str, Any] = {"text": content}
                if not tool_calls_list and msg_signature:
                    text_part["thoughtSignature"] = msg_signature
                parts.append(text_part)
            elif not tool_calls_list and msg_signature:
                parts.append({"text": "", "thoughtSignature": msg_signature})
            for idx, call in enumerate(tool_calls_list):
                if not isinstance(call, dict):
                    continue
                func = call.get("function") or {}
                name = func.get("name") or "unknown_tool"
                call_id = call.get("id")
                if call_id:
                    call_names[call_id] = name
                raw_args = func.get("arguments")
                if isinstance(raw_args, dict):
                    args = raw_args
                else:
                    try:
                        parsed = json.loads(raw_args or "{}")
                    except (json.JSONDecodeError, TypeError):
                        parsed = {}
                    args = parsed if isinstance(parsed, dict) else {}
                function_call: dict[str, Any] = {"name": name, "args": args}
                if call_id:
                    function_call["id"] = call_id
                part: dict[str, Any] = {"functionCall": function_call}
                signature = _thought_signature(call.get("extra_content")) or (
                    msg_signature if idx == 0 else None
                )
                if signature:
                    part["thoughtSignature"] = signature
                parts.append(part)
            append("model", parts)
            continue

        if role in ("tool", "function"):
            call_id = message.get("tool_call_id")
            name = message.get("name") or call_names.get(call_id or "", "unknown_tool")
            response: dict[str, Any] = {
                "name": name,
                "response": _tool_result_response(raw_content, name),
            }
            if call_id:
                response["id"] = call_id
            # Function results are attributed to the user side of the turn.
            append("user", [{"functionResponse": response}])
            continue

        if content:
            append("user", [{"text": content}])

    system_instruction = {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
    return contents, system_instruction


def _generation_config(
    *,
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None,
    extra_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build ``generationConfig`` from the benchmark's sampling options."""
    config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }

    if response_format:
        kind = response_format.get("type")
        if kind in ("json_object", "json_schema"):
            config["responseMimeType"] = "application/json"
        schema = response_format.get("json_schema")
        if isinstance(schema, dict) and isinstance(schema.get("schema"), dict):
            config["responseSchema"] = _to_gemini_schema(schema["schema"])

    for key, value in (extra_params or {}).items():
        if key in _PASSTHROUGH_REQUEST_KEYS:
            continue
        if key == "generationConfig" and isinstance(value, dict):
            config.update(value)
        elif key == "thinkingConfig" and isinstance(value, dict):
            config["thinkingConfig"] = value
        elif key == "chat_template_kwargs" and isinstance(value, dict):
            # --no-think: the OpenAI-side switch maps onto a zero thinking budget.
            if value.get("enable_thinking") is False:
                config["thinkingConfig"] = {"thinkingBudget": 0}
        elif key in _GENERATION_CONFIG_ALIASES:
            mapped = _GENERATION_CONFIG_ALIASES[key]
            config[mapped] = (
                [value] if mapped == "stopSequences" and isinstance(value, str) else value
            )
        elif key in ("max_tokens", "max_completion_tokens", "maxOutputTokens"):
            config["maxOutputTokens"] = value
        elif key == "temperature":
            config["temperature"] = value
        else:
            logger.debug("Dropping option %r: no native Gemini equivalent", key)

    return config


def _completion_tokens(usage: dict[str, Any]) -> int | None:
    """Generated tokens, thinking included, or None when usage reports neither.

    ``candidatesTokenCount`` leaves out ``thoughtsTokenCount``.  Thought tokens
    are generated and billed as output, and the OpenAI-compatible and Anthropic
    adapters count reasoning in their completion tokens, so Gemini does too.
    """
    candidates = usage.get("candidatesTokenCount")
    thoughts = usage.get("thoughtsTokenCount")
    if candidates is None and thoughts is None:
        return None
    return (candidates or 0) + (thoughts or 0)


def _stream_error(error: object) -> tuple[int, str]:
    """HTTP status and message for an in-stream ``error`` value."""
    if not isinstance(error, dict):
        return 500, str(error)[:200]
    code = error.get("code")
    status = code if isinstance(code, int) and 400 <= code <= 599 else 500
    return status, str(error.get("message") or error)[:200]


def _stream_error_result(
    chunk: dict[str, Any], elapsed_ms: float, ttft_ms: float | None
) -> ChatCompletionResult:
    """The result for a chunk that reports an error after HTTP 200.

    Partial text and calls are discarded, as the OpenAI-compatible adapter
    does, so the failure is not graded as the model's answer.
    """
    status, message = _stream_error(chunk["error"])
    return ChatCompletionResult(
        content=f"[server error {status}] {message}",
        raw_response=chunk,
        elapsed_ms=elapsed_ms,
        ttft_ms=ttft_ms,
        transport_error_status=status,
        transport_error_is_infrastructure=stream_error_is_infrastructure(status),
    )


@dataclass
class _Chunks:
    """What a sequence of GenerateContentResponse chunks adds up to."""

    texts: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    tool_calls: list[ProviderToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    raw_finish_reason: str | None = None
    block_reason: str | None = None
    thought_signature: str | None = None

    def add(self, chunk: dict[str, Any]) -> bool:
        """Merge one chunk; return whether it carried generated output."""
        usage_meta = chunk.get("usageMetadata")
        if isinstance(usage_meta, dict) and usage_meta:
            for key, value in usage_meta.items():
                if value is not None:
                    self.usage[key] = value
        prompt_feedback = chunk.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            self.block_reason = str(prompt_feedback["blockReason"])
        candidates = chunk.get("candidates")
        if (
            not isinstance(candidates, list)
            or not candidates
            or not isinstance(candidates[0], dict)
        ):
            return False
        raw_reason = candidates[0].get("finishReason")
        if raw_reason:
            self.raw_finish_reason = str(raw_reason)
            self.finish_reason = _finish_reason(raw_reason)
        cand_content = candidates[0].get("content")
        parts = cand_content.get("parts") if isinstance(cand_content, dict) else []
        texts, thoughts, calls, part_sig = _parse_parts(parts if isinstance(parts, list) else [])
        if part_sig:
            self.thought_signature = part_sig
        self.texts.extend(texts)
        self.thoughts.extend(thoughts)
        self.tool_calls.extend(calls)
        # Native Gemini thinking chunks are generated output even though they
        # are not visible answer text.
        return bool(texts or thoughts or calls)

    def result(self, elapsed_ms: float, ttft_ms: float | None = None) -> ChatCompletionResult:
        content = "".join(self.texts)
        if not content and not self.tool_calls:
            reason = self.raw_finish_reason or self.block_reason
            if reason and reason != "STOP":
                content = f"[no content: {reason}]"
        return ChatCompletionResult(
            content=content,
            tool_calls=_assign_call_ids(self.tool_calls),
            raw_response={},
            elapsed_ms=elapsed_ms,
            ttft_ms=ttft_ms,
            reasoning="".join(self.thoughts) or None,
            message_extra_content=(
                {"thoughtSignature": self.thought_signature} if self.thought_signature else None
            ),
            prompt_tokens=self.usage.get("promptTokenCount"),
            completion_tokens=_completion_tokens(self.usage),
            finish_reason=self.finish_reason,
        )


def _parse_parts(
    parts: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[ProviderToolCall], str | None]:
    """Split candidate parts into text, reasoning, tool calls, and turn signature."""
    texts: list[str] = []
    thoughts: list[str] = []
    tool_calls: list[ProviderToolCall] = []
    part_signature: str | None = None
    for part in parts:
        if not isinstance(part, dict):
            continue
        call = part.get("functionCall")
        if isinstance(call, dict):
            signature = part.get("thoughtSignature") or part.get("thought_signature")
            raw_args = call.get("args")
            if raw_args is None:
                args_str = "{}"
            elif isinstance(raw_args, str):
                args_str = raw_args or "{}"
            else:
                args_str = json.dumps(raw_args)
            tool_calls.append(
                ProviderToolCall(
                    # Ids are optional in the API; a stable one is assigned once
                    # the whole response (or stream) has been collected.
                    id=str(call.get("id") or ""),
                    name=str(call.get("name") or "unknown_tool"),
                    arguments_str=args_str,
                    extra_content=(
                        {"thoughtSignature": signature}
                        if isinstance(signature, str) and signature
                        else None
                    ),
                )
            )
            continue
        sig = part.get("thoughtSignature") or part.get("thought_signature")
        if isinstance(sig, str) and sig:
            part_signature = sig
        text = part.get("text")
        if not isinstance(text, str) or not text:
            continue
        if part.get("thought"):
            thoughts.append(text)
        else:
            texts.append(text)
    return texts, thoughts, tool_calls, part_signature


def _assign_call_ids(tool_calls: list[ProviderToolCall]) -> list[ProviderToolCall]:
    """Give every call an id, since the API only sends one for some models."""
    for index, call in enumerate(tool_calls):
        if not call.id:
            call.id = f"tool_call_{index + 1}"
    return tool_calls


class GeminiAdapter(RetryingHTTPAdapter, BackendAdapter):
    """Adapter for the native Gemini generateContent API.

    Shares the OpenAI adapter's retry, rate-limit, and connection handling; only
    the wire format differs.
    """

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        api_key: str | None = None,
        base_url: str = "",
        extra_params: dict[str, Any] | None = None,
        stream: bool = False,
        response_format: dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = True,
        conversation_id: str | None = None,
    ) -> ChatCompletionResult:
        contents, system_instruction = _to_gemini_contents(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": _generation_config(
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                extra_params=extra_params,
            ),
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction

        declarations = _to_gemini_tools(tools)
        if declarations:
            payload["tools"] = declarations
            tool_config = _to_tool_config(tool_choice)
            if tool_config:
                payload["toolConfig"] = tool_config

        for key in _PASSTHROUGH_REQUEST_KEYS:
            if extra_params and key in extra_params:
                payload[key] = extra_params[key]

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key
        headers = self._request_headers(headers, conversation_id)

        url = gemini_generate_url(base_url, model, stream=stream)
        req_timeout = httpx.Timeout(timeout_seconds)

        async def attempt() -> ChatCompletionResult:
            await self._rate_limits.acquire()
            client = self._get_client()
            if stream:
                return await self._stream_request(client, url, payload, headers, req_timeout)
            return await self._non_stream_request(client, url, payload, headers, req_timeout)

        return await self._with_retries(attempt, url=url)

    async def _non_stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict,
        headers: dict,
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        started = time.perf_counter()
        response = await client.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            graceful = self._graceful_error(exc, url, elapsed_ms, exc.response.text)
            if graceful is None:
                raise
            return graceful
        try:
            data = response.json()
        except Exception as exc:
            data = None
            logger.warning("Malformed JSON in response from %s: %s", _redact_url(url), exc)
        parsed = self._parse_unstreamed(data, elapsed_ms)
        if parsed is not None:
            return parsed
        return ChatCompletionResult(
            content="[malformed response]",
            tool_calls=[],
            raw_response={},
            elapsed_ms=elapsed_ms,
            malformed=True,
        )

    async def _stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict,
        headers: dict,
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        """Stream SSE chunks, measuring TTFT on the first content part."""
        started = time.perf_counter()
        ttft_ms: float | None = None
        chunks = _Chunks()
        # Whether a line parsed as an SSE event, and the lines before the
        # first one, which may be a plain JSON body.
        saw_event = False
        unparsed_lines = PreEventLines()

        async with client.stream(
            "POST", url, json=payload, headers=headers, timeout=timeout
        ) as response:
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000
                body = (await exc.response.aread()).decode("utf-8", errors="replace")
                graceful = self._graceful_error(exc, url, elapsed_ms, body)
                if graceful is None:
                    raise
                return graceful

            # A native endpoint or gateway may ignore the streaming request
            # and return a regular JSON completion with HTTP 200.  Parse it as
            # a valid non-streamed response instead of dropping the body.
            response_headers = getattr(response, "headers", None)
            content_type = str(
                response_headers.get("content-type", "text/event-stream")
                if response_headers is not None
                else "text/event-stream"
            )
            if "text/event-stream" not in content_type.lower():
                json_body = await response.aread()
                try:
                    data = json.loads(json_body)
                except (json.JSONDecodeError, TypeError):
                    pass
                else:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    parsed = self._parse_unstreamed(data, elapsed_ms)
                    if parsed is not None:
                        return parsed
                    logger.warning(
                        "Malformed non-SSE JSON from %s: expected response object or chunk list",
                        _redact_url(url),
                    )
                    return ChatCompletionResult(
                        content="[malformed response]",
                        tool_calls=[],
                        raw_response={},
                        elapsed_ms=elapsed_ms,
                        malformed=True,
                    )

            sse_buffer = SseDataBuffer()
            async for raw_line in response.aiter_lines():
                line = raw_line.rstrip("\r")
                if not saw_event:
                    unparsed_lines.add(line)
                sse_data = _sse_payload(line)
                if sse_data is None:
                    if line == "" or line.startswith(("event:", "id:", "retry:")):
                        sse_buffer.reset()
                    continue
                chunk_str = sse_data.strip()
                if not chunk_str:
                    sse_buffer.reset()
                    continue
                if chunk_str == "[DONE]":
                    sse_buffer.reset()
                    saw_event = True
                    break
                parsed_chunk = sse_buffer.push_data(sse_data)
                if not isinstance(parsed_chunk, dict):
                    continue
                chunk = parsed_chunk
                saw_event = True

                if chunk.get("error") is not None:
                    # After HTTP 200 Gemini can still fail mid-stream with a
                    # ``{"error": {...}}`` chunk.
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    return _stream_error_result(chunk, elapsed_ms, ttft_ms)
                if chunks.add(chunk) and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000

        elapsed_ms = (time.perf_counter() - started) * 1000
        if not saw_event:
            # A server that ignored alt=sse can still label a plain JSON
            # response as an event stream. Anything else with no SSE event,
            # an empty body, a comment-only stream, or a proxy's HTML page,
            # would be graded as an empty answer, so flag it the way the
            # non-streamed path does.
            data = unparsed_lines.json()
            parsed = self._parse_unstreamed(data, elapsed_ms)
            if parsed is not None:
                return parsed
            logger.warning("Malformed stream from %s: no SSE data event", _redact_url(url))
            return ChatCompletionResult(
                content="[malformed response]",
                tool_calls=[],
                raw_response={},
                elapsed_ms=elapsed_ms,
                malformed=True,
            )
        return chunks.result(elapsed_ms, ttft_ms)

    def _parse_unstreamed(self, data: Any, elapsed_ms: float) -> ChatCompletionResult | None:
        """Parse a whole JSON body, or return None when it is not a response.

        ``streamGenerateContent`` without ``alt=sse`` answers with a JSON array
        of GenerateContentResponse chunks, merged here as the SSE path would.
        """
        if isinstance(data, dict):
            return self._parse_response(data, elapsed_ms)
        if not isinstance(data, list) or not any(isinstance(item, dict) for item in data):
            return None
        chunks = _Chunks()
        for chunk in data:
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error") is not None:
                return _stream_error_result(chunk, elapsed_ms, None)
            chunks.add(chunk)
        return chunks.result(elapsed_ms)

    @staticmethod
    def _graceful_error(
        exc: httpx.HTTPStatusError,
        url: str,
        elapsed_ms: float,
        body: str,
    ) -> ChatCompletionResult | None:
        """Return a soft result for a 4xx, or None when the error must propagate.

        A 400 usually means the model produced arguments the API will not accept
        in the next request's history — the scenario should record that and move
        on.  5xx and rate-limit statuses are infrastructure and must be retried.
        """
        status = exc.response.status_code
        if status >= 500 or status in RETRYABLE_STATUS_CODES:
            return None
        snippet = body[:200].strip()
        logger.warning("Gemini API returned %d for %s: %s", status, _redact_url(url), snippet)
        return ChatCompletionResult(
            content=f"[server error {status}] {snippet}",
            tool_calls=[],
            raw_response={},
            elapsed_ms=elapsed_ms,
            transport_error_status=status,
        )

    @staticmethod
    def _parse_response(data: dict, elapsed_ms: float) -> ChatCompletionResult:
        if data.get("error") is not None:
            return _stream_error_result(data, elapsed_ms, None)
        raw_candidates = data.get("candidates")
        candidates = raw_candidates if isinstance(raw_candidates, list) else []

        parts: list[dict[str, Any]] = []
        first_candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        if first_candidate:
            cand_content = first_candidate.get("content")
            raw_parts = cand_content.get("parts") if isinstance(cand_content, dict) else []
            parts = raw_parts if isinstance(raw_parts, list) else []
        texts, thoughts, tool_calls, part_sig = _parse_parts(parts)

        content = "".join(texts)
        if not content and not tool_calls:
            # A blocked prompt or a candidate cut short returns no parts at all;
            # surface the reason instead of an empty, unexplained turn.
            prompt_feedback = data.get("promptFeedback")
            reason = first_candidate.get("finishReason") or (
                prompt_feedback.get("blockReason") if isinstance(prompt_feedback, dict) else None
            )
            if reason and reason != "STOP":
                content = f"[no content: {reason}]"

        raw_usage = data.get("usageMetadata")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        return ChatCompletionResult(
            content=content,
            tool_calls=_assign_call_ids(tool_calls),
            raw_response=data,
            elapsed_ms=elapsed_ms,
            reasoning="".join(thoughts) or None,
            message_extra_content={"thoughtSignature": part_sig} if part_sig else None,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=_completion_tokens(usage),
            finish_reason=_finish_reason(first_candidate.get("finishReason"))
            if first_candidate
            else None,
        )
