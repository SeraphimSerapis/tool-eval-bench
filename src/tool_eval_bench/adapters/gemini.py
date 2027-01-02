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
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from tool_eval_bench.adapters.http_retry import (
    RetryingHTTPAdapter,
    stream_error_is_infrastructure,
)
from tool_eval_bench.adapters.wire_format import gemini_generate_url
from tool_eval_bench.domain.adapters import (
    BackendAdapter,
    ChatCompletionResult,
    ProviderToolCall,
    optional_token_count,
)
from tool_eval_bench.domain.effort import gemini_thinking_config_for_effort
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage
from tool_eval_bench.utils.headers import wire_format_headers
from tool_eval_bench.utils.json_repair import (
    parse_finite_float,
    parse_finite_json_object,
    reject_non_finite_constant,
)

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


def _coerce_reason(value: Any) -> str | None:
    """Coerce a truthy Gemini finishReason or blockReason value to ``str``."""
    return str(value) if value else None


def _resolve_empty_turn(
    *,
    content: str,
    tool_calls: list[ProviderToolCall],
    reasoning: str | None,
    raw_finish_reason: str | None,
    block_reason: str | None,
    finish_reason: str | None,
) -> tuple[str, str | None]:
    """Resolve marker content and finish_reason when a Gemini turn has no output.

    A blocked prompt can arrive with ``finishReason="STOP"`` (any case) or no
    candidates at all.  When there is no visible text, tool call, or reasoning,
    promote ``block_reason`` over empty or ``STOP`` finish reasons so the block
    is never masked as a normal empty stop.
    """
    if content or tool_calls:
        return content, finish_reason
    is_stop_or_empty = not raw_finish_reason or raw_finish_reason.upper() == "STOP"
    if not reasoning and block_reason and is_stop_or_empty:
        reason: str | None = block_reason
        finish_reason = _finish_reason(reason)
    else:
        reason = raw_finish_reason or block_reason
    if reason and reason.upper() != "STOP":
        content = f"[no content: {reason}]"
    return content, finish_reason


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
    "stop_sequences": "stopSequences",
    "stopSequences": "stopSequences",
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


_SCHEMA_CONTENT_KEYS: frozenset[str] = frozenset({"type", "anyOf", "enum", "properties", "items"})


def _is_null_schema(schema: Any) -> bool:
    """Return whether a converted Gemini schema node represents only JSON null."""
    return (
        isinstance(schema, dict)
        and schema.get("nullable") is True
        and not (_SCHEMA_CONTENT_KEYS & schema.keys())
    )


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
        if key == "type":
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized == "null":
                    converted["nullable"] = True
                elif normalized:
                    converted[key] = normalized.upper()
            elif isinstance(value, list):
                raw_types = [t.strip().lower() for t in value if isinstance(t, str) and t.strip()]
                has_null = "null" in raw_types
                non_null = list(dict.fromkeys(t for t in raw_types if t != "null"))
                if len(non_null) == 1:
                    converted["type"] = non_null[0].upper()
                elif len(non_null) > 1:
                    converted.setdefault("anyOf", [{"type": t.upper()} for t in non_null])
                if has_null:
                    converted["nullable"] = True
        elif key == "properties":
            if isinstance(value, dict) and value:
                converted[key] = {name: _to_gemini_schema(sub) for name, sub in value.items()}
        elif key == "items":
            converted[key] = _to_gemini_schema(value)
        elif key == "anyOf":
            if not isinstance(value, list):
                continue
            branches = [_to_gemini_schema(branch) for branch in value]
            has_null = any(_is_null_schema(branch) for branch in branches)
            non_null_branches = [branch for branch in branches if not _is_null_schema(branch)]
            if has_null:
                converted["nullable"] = True
            if has_null and len(non_null_branches) == 1 and isinstance(non_null_branches[0], dict):
                for sub_key, sub_val in non_null_branches[0].items():
                    if sub_key != "nullable":
                        converted.setdefault(sub_key, sub_val)
            elif non_null_branches:
                converted[key] = non_null_branches
        elif key == "nullable":
            converted[key] = True if converted.get("nullable") is True else value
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


def _tool_result_response(content: Any) -> dict[str, Any]:
    """Wrap a tool result in the object ``functionResponse.response`` requires."""
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(
                content,
                parse_constant=reject_non_finite_constant,
                parse_float=parse_finite_float,
            )
        except (ValueError, TypeError, RecursionError):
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
                args = parse_finite_json_object(func.get("arguments"))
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
                "response": _tool_result_response(raw_content),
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
    model: str = "",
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

    params = extra_params or {}
    # Translate --effort / reasoning_effort first so explicit thinkingConfig or
    # generationConfig keys from --backend-kwargs still win without merging
    # mutually exclusive thinkingLevel and thinkingBudget fields.
    # CLI --effort and matrix mode validate strictly up front via effort_extra_params;
    # raw unvalidated reasoning_effort values (e.g. from --backend-kwargs on an alias)
    # are logged and dropped rather than crashing mid-request.
    if params.get("reasoning_effort") is not None:
        try:
            config["thinkingConfig"] = gemini_thinking_config_for_effort(
                str(params["reasoning_effort"]), model=model
            )
        except ValueError as exc:
            logger.warning("Dropping reasoning_effort=%r: %s", params["reasoning_effort"], exc)

    for key, value in params.items():
        if key in _PASSTHROUGH_REQUEST_KEYS or key == "reasoning_effort":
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
    candidates = optional_token_count(usage.get("candidatesTokenCount"))
    thoughts = optional_token_count(usage.get("thoughtsTokenCount"))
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

    ttft_ms: float | None = None
    texts: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    tool_calls: list[ProviderToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    raw_finish_reason: str | None = None
    block_reason: str | None = None
    thought_signature: str | None = None
    _terminated: bool = False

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

    def consume(self, chunk: dict[str, Any], started: float) -> ChatCompletionResult | None:
        if self._terminated:
            return None
        if chunk.get("error") is not None:
            self._terminated = True
            return _stream_error_result(chunk, (time.perf_counter() - started) * 1000, self.ttft_ms)
        if self.add(chunk) and self.ttft_ms is None:
            self.ttft_ms = (time.perf_counter() - started) * 1000
        return None

    def finalize(self, elapsed_ms: float, *, saw_done: bool = False) -> ChatCompletionResult:
        return self.result(elapsed_ms, self.ttft_ms)

    def result(self, elapsed_ms: float, ttft_ms: float | None = None) -> ChatCompletionResult:
        reasoning = "".join(self.thoughts) or None
        content, finish_reason = _resolve_empty_turn(
            content="".join(self.texts),
            tool_calls=self.tool_calls,
            reasoning=reasoning,
            raw_finish_reason=self.raw_finish_reason,
            block_reason=self.block_reason,
            finish_reason=self.finish_reason,
        )
        return ChatCompletionResult(
            content=content,
            tool_calls=_assign_call_ids(self.tool_calls),
            raw_response={},
            elapsed_ms=elapsed_ms,
            ttft_ms=ttft_ms,
            reasoning=reasoning,
            message_extra_content=(
                {"thoughtSignature": self.thought_signature} if self.thought_signature else None
            ),
            prompt_tokens=optional_token_count(self.usage.get("promptTokenCount")),
            completion_tokens=_completion_tokens(self.usage),
            finish_reason=finish_reason,
            cached_tokens=optional_token_count(self.usage.get("cachedContentTokenCount")),
            reasoning_tokens=optional_token_count(self.usage.get("thoughtsTokenCount")),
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
    """Return calls with synthetic ids filled in on copies, leaving inputs untouched."""
    return [
        call if call.id else replace(call, id=f"tool_call_{index + 1}")
        for index, call in enumerate(tool_calls)
    ]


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
                model=model,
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

        headers = wire_format_headers("gemini", api_key, content_type="application/json")

        return await self._execute_chat(
            url=gemini_generate_url(base_url, model, stream=stream),
            payload=payload,
            headers=headers,
            timeout_seconds=timeout_seconds,
            conversation_id=conversation_id,
            request_fn=self._stream_request if stream else self._non_stream_request,
        )

    async def _non_stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        return await self._execute_json_request(
            client,
            url,
            payload,
            headers,
            parse_body=self._parse_unstreamed,
            timeout=timeout,
            error_label="Gemini API",
            target_logger=logger,
        )

    async def _stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        """Stream SSE chunks, measuring TTFT on the first content part."""
        return await self._execute_sse_stream(
            client,
            url,
            payload,
            headers,
            make_accumulator=_Chunks,
            parse_fallback_body=self._parse_unstreamed,
            timeout=timeout,
            error_label="Gemini API",
            target_logger=logger,
        )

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

        prompt_feedback = data.get("promptFeedback")
        block_reason = _coerce_reason(
            prompt_feedback.get("blockReason") if isinstance(prompt_feedback, dict) else None
        )
        raw_finish_reason = _coerce_reason(first_candidate.get("finishReason"))
        reasoning = "".join(thoughts) or None
        content, finish_reason = _resolve_empty_turn(
            content="".join(texts),
            tool_calls=tool_calls,
            reasoning=reasoning,
            raw_finish_reason=raw_finish_reason,
            block_reason=block_reason,
            finish_reason=_finish_reason(raw_finish_reason),
        )

        raw_usage = data.get("usageMetadata")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        return ChatCompletionResult(
            content=content,
            tool_calls=_assign_call_ids(tool_calls),
            raw_response=data,
            elapsed_ms=elapsed_ms,
            reasoning=reasoning,
            message_extra_content={"thoughtSignature": part_sig} if part_sig else None,
            prompt_tokens=optional_token_count(usage.get("promptTokenCount")),
            completion_tokens=_completion_tokens(usage),
            finish_reason=finish_reason,
            cached_tokens=optional_token_count(usage.get("cachedContentTokenCount")),
            reasoning_tokens=optional_token_count(usage.get("thoughtsTokenCount")),
        )
