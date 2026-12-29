"""Native Anthropic Messages API adapter (https://platform.claude.com/docs/en/api/messages).

Speaks ``POST /v1/messages`` directly instead of Anthropic's OpenAI compatibility
layer.  That also covers gateways which expose the Messages API in front of
other models (OpenCode Zen, LiteLLM's ``/v1/messages`` route, Bedrock's Mantle
endpoint).  The benchmark's internal message and tool shapes stay
OpenAI-flavoured — this adapter translates in both directions so scenarios,
evaluators, and reports are format-agnostic.

Translation notes that are not obvious from the shapes alone:

* System messages become the top-level ``system`` string; ``messages`` only
  accepts the ``user`` and ``assistant`` roles.
* Tool calls are ``tool_use`` content blocks on the assistant turn.  Tool
  results go back as ``tool_result`` blocks on a ``user`` turn, and parallel
  results merge into one turn: the API requires every ``tool_use`` to be
  answered in the very next message.
* An assistant turn that carried thinking and a tool call must replay its
  thinking blocks verbatim (including the signature) on the next request, or
  the API rejects the history.  They round-trip through
  ``ChatCompletionResult.message_extra_content`` under ``{"anthropic": ...}``.
* ``response_format`` maps to ``output_config.format``.  The API rejects the
  numeric and string constraints JSON Schema allows, so they are stripped the
  same way the official SDKs strip them client-side.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import httpx

from tool_eval_bench.adapters.http_retry import (
    RetryingHTTPAdapter,
    stream_error_is_infrastructure,
)
from tool_eval_bench.adapters.wire_format import anthropic_messages_url
from tool_eval_bench.domain.adapters import (
    BackendAdapter,
    ChatCompletionResult,
    ProviderToolCall,
    optional_stream_index,
    optional_token_count,
)
from tool_eval_bench.domain.effort import anthropic_effort_payload
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage
from tool_eval_bench.domain.wire_hygiene import unique_json_object
from tool_eval_bench.utils.headers import ANTHROPIC_API_VERSION, wire_format_headers
from tool_eval_bench.utils.json_repair import (
    parse_finite_float,
    parse_finite_json_object,
    reject_non_finite_constant,
)
from tool_eval_bench.utils.openai_compat import sampling_retry_payload
from tool_eval_bench.utils.urls import redact_url as _redact_url

logger = logging.getLogger(__name__)

# Every request must name an API version; this is the only released one.
ANTHROPIC_VERSION = ANTHROPIC_API_VERSION

# Key under ``extra_content`` where an assistant turn's thinking blocks travel
# between requests.
_EXTRA_CONTENT_KEY = "anthropic"
_THINKING_BLOCKS_KEY = "thinking_blocks"

_STOP_REASONS: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}

# Schema keywords ``output_config.format`` rejects.  The SDKs drop them before
# sending and validate client-side; the benchmark's evaluators do the latter.
_UNSUPPORTED_FORMAT_KEYS: frozenset[str] = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
    }
)

# OpenAI sampling knobs with a direct Messages API equivalent.
_REQUEST_ALIASES: dict[str, str] = {
    "top_p": "top_p",
    "top_k": "top_k",
    "stop": "stop_sequences",
    "stop_sequences": "stop_sequences",
}

# Request-level keys a caller may set through --backend-kwargs; passed through
# untouched so Anthropic-only features stay reachable.
_PASSTHROUGH_REQUEST_KEYS: frozenset[str] = frozenset(
    {"thinking", "output_config", "metadata", "service_tier", "speed", "fallbacks"}
)

# Stream ``error`` events arrive on an HTTP 200, so the status the runner would
# have seen on a non-streamed request is reconstructed from the error type.
_STREAM_ERROR_STATUS: dict[str, int] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}


def _finish_reason(value: Any) -> str | None:
    """Map ``stop_reason`` onto the OpenAI vocabulary the runner reads."""
    if not value:
        return None
    reason = str(value)
    return _STOP_REASONS.get(reason, reason)


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Return tool-call arguments as a finite JSON object, degrading to empty on bad JSON."""
    return parse_finite_json_object(raw)


def _thinking_blocks(extra_content: Any) -> list[dict[str, Any]]:
    """Pull replayable thinking blocks out of a message's ``extra_content``."""
    if not isinstance(extra_content, dict):
        return []
    container = extra_content.get(_EXTRA_CONTENT_KEY)
    if not isinstance(container, dict):
        return []
    blocks = container.get(_THINKING_BLOCKS_KEY)
    return [b for b in blocks if isinstance(b, dict)] if isinstance(blocks, list) else []


def _to_anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Convert OpenAI tool definitions into Messages API tool entries."""
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        func = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(func, dict) or not func.get("name"):
            continue
        entry: dict[str, Any] = {"name": func["name"]}
        if func.get("description"):
            entry["description"] = func["description"]
        parameters = func.get("parameters")
        # ``input_schema`` is required, even for a tool that takes no arguments.
        entry["input_schema"] = (
            parameters
            if isinstance(parameters, dict) and parameters
            else {"type": "object", "properties": {}}
        )
        converted.append(entry)
    return converted or None


def _to_tool_choice(
    tool_choice: str | dict[str, Any] | None,
    parallel_tool_calls: bool | None,
) -> dict[str, Any] | None:
    """Map an OpenAI ``tool_choice`` (plus the parallel flag) onto the API's."""
    choice: dict[str, Any] | None
    if tool_choice is None:
        choice = None
    elif isinstance(tool_choice, str):
        mode = tool_choice.lower()
        if mode in ("auto", "none"):
            choice = {"type": mode}
        elif mode in ("required", "any"):
            choice = {"type": "any"}
        else:
            choice = None
    else:
        func = tool_choice.get("function") if isinstance(tool_choice, dict) else None
        name = func.get("name") if isinstance(func, dict) else None
        choice = {"type": "tool", "name": name} if name else None
    if parallel_tool_calls is False:
        choice = choice or {"type": "auto"}
        if choice["type"] != "none":
            choice["disable_parallel_tool_use"] = True
    return choice


def _tool_result_content(content: Any) -> str:
    """Tool results are sent as text; the API accepts a plain string."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content)


def _to_anthropic_messages(
    messages: list[ChatMessage],
) -> tuple[list[dict[str, Any]], str | None]:
    """Split OpenAI-style messages into ``messages`` plus the ``system`` prompt."""
    converted: list[dict[str, Any]] = []
    system_texts: list[str] = []

    def append(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        # Consecutive same-role turns (parallel tool results) merge into one.
        if converted and converted[-1]["role"] == role:
            converted[-1]["content"].extend(blocks)
            return
        converted.append({"role": role, "content": blocks})

    for message in messages:
        role = message.get("role")
        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""

        if role == "system":
            if content:
                system_texts.append(content)
            continue

        if role == "user":
            append("user", [{"type": "text", "text": content}] if content else [])
            continue

        if role == "assistant":
            # Thinking blocks must come first and be byte-identical to what the
            # API returned, signature included.
            blocks: list[dict[str, Any]] = list(_thinking_blocks(message.get("extra_content")))
            if content:
                blocks.append({"type": "text", "text": content})
            for call in message.get("tool_calls") or []:
                func = call.get("function") or {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or f"toolu_{len(blocks) + 1}",
                        "name": func.get("name") or "unknown_tool",
                        "input": _parse_arguments(func.get("arguments")),
                    }
                )
            append("assistant", blocks)
            continue

        if role in ("tool", "function"):
            result_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id") or "",
                "content": _tool_result_content(raw_content),
            }
            append("user", [result_block])
            continue

        if content:
            append("user", [{"type": "text", "text": content}])

    return converted, "\n\n".join(system_texts) or None


_SCHEMA_MAP_KEYS: frozenset[str] = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
_DATA_VALUE_KEYS: frozenset[str] = frozenset({"enum", "const", "default", "examples"})


def _strip_unsupported_format_keys(schema: Any) -> Any:
    """Drop the JSON Schema constraints ``output_config.format`` rejects."""
    if isinstance(schema, list):
        return [_strip_unsupported_format_keys(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_FORMAT_KEYS:
            continue
        if key in _DATA_VALUE_KEYS:
            cleaned[key] = value
        elif key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            cleaned[key] = {
                prop: _strip_unsupported_format_keys(sub) for prop, sub in value.items()
            }
        elif key == "dependencies" and isinstance(value, dict):
            cleaned[key] = {
                prop: _strip_unsupported_format_keys(sub) if isinstance(sub, dict) else sub
                for prop, sub in value.items()
            }
        else:
            cleaned[key] = _strip_unsupported_format_keys(value)
    return cleaned


def _to_output_format(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    """Map an OpenAI ``response_format`` onto ``output_config.format``.

    Only ``json_schema`` has an equivalent.  ``json_object`` carries no schema
    to constrain against, so it is left to the prompt.
    """
    if not response_format or response_format.get("type") != "json_schema":
        return None
    wrapper = response_format.get("json_schema")
    schema = wrapper.get("schema") if isinstance(wrapper, dict) else None
    if not isinstance(schema, dict):
        return None
    return {"type": "json_schema", "schema": _strip_unsupported_format_keys(schema)}


def _apply_extra_params(
    payload: dict[str, Any],
    headers: dict[str, str],
    extra_params: dict[str, Any] | None,
) -> None:
    """Fold ``--backend-kwargs`` into the request, translating OpenAI names."""
    params = extra_params or {}
    # Translate --effort / reasoning_effort first so explicit thinking or
    # output_config overrides in --backend-kwargs still win, while merging into
    # any existing output_config.format from response_format.
    # CLI --effort and matrix mode validate strictly up front via effort_extra_params;
    # raw unvalidated reasoning_effort values are logged and dropped instead of crashing.
    if params.get("reasoning_effort") is not None:
        try:
            translated = anthropic_effort_payload(str(params["reasoning_effort"]))
        except ValueError as exc:
            logger.warning("Dropping reasoning_effort=%r: %s", params["reasoning_effort"], exc)
        else:
            if "thinking" in translated:
                payload["thinking"] = translated["thinking"]
            if "output_config" in translated:
                payload.setdefault("output_config", {}).update(translated["output_config"])

    for key, value in params.items():
        if key == "reasoning_effort":
            continue
        if key in _PASSTHROUGH_REQUEST_KEYS:
            if key == "output_config" and isinstance(value, dict):
                payload.setdefault("output_config", {}).update(value)
            else:
                payload[key] = value
        elif key in _REQUEST_ALIASES:
            mapped = _REQUEST_ALIASES[key]
            payload[mapped] = (
                [value] if mapped == "stop_sequences" and isinstance(value, str) else value
            )
        elif key in ("max_tokens", "max_completion_tokens"):
            payload["max_tokens"] = value
        elif key == "temperature":
            payload["temperature"] = value
        elif key == "chat_template_kwargs" and isinstance(value, dict):
            # --no-think: the OpenAI-side switch maps onto disabled thinking.
            # Whether the model accepts that is the model's business.
            if value.get("enable_thinking") is False:
                payload["thinking"] = {"type": "disabled"}
        elif key == "betas" and isinstance(value, (list, tuple)):
            headers["anthropic-beta"] = ",".join(str(beta) for beta in value)
        else:
            logger.debug("Dropping option %r: no Messages API equivalent", key)


class _SamplingRetry(Exception):
    """Internal control-flow signal carrying a fresh payload without sampling knobs."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("retry without sampling parameters")
        self.payload = payload


class _BlockState(Enum):
    OPEN = "open"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class _ParsedArgs:
    data: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(self.data)


@dataclass(frozen=True, slots=True)
class _RawArgs:
    raw: str


@dataclass(slots=True)
class _StreamingArgs:
    fragments: list[str] = field(default_factory=list)
    initial: dict[str, Any] = field(default_factory=dict)


_ToolArgs = _ParsedArgs | _RawArgs | _StreamingArgs


@dataclass(slots=True)
class _TextBlock:
    _text_parts: list[str] = field(default_factory=list)
    state: _BlockState = _BlockState.OPEN

    def append_text(self, chunk: str) -> None:
        self._text_parts.append(chunk)

    @property
    def text(self) -> str:
        return "".join(self._text_parts)


@dataclass(slots=True)
class _ThinkingBlock:
    _thinking_parts: list[str] = field(default_factory=list)
    _signature_parts: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=lambda: {"type": "thinking", "thinking": ""})
    state: _BlockState = _BlockState.OPEN

    def append_thinking(self, chunk: str) -> None:
        self._thinking_parts.append(chunk)

    def append_signature(self, chunk: str) -> None:
        self._signature_parts.append(chunk)

    @property
    def thinking(self) -> str:
        return "".join(self._thinking_parts)

    @property
    def signature(self) -> str:
        return "".join(self._signature_parts)

    def to_replay_dict(self) -> dict[str, Any]:
        payload = dict(self.raw)
        payload["type"] = "thinking"
        payload["thinking"] = self.thinking
        if self._signature_parts or "signature" in self.raw:
            payload["signature"] = self.signature
        return payload


@dataclass(slots=True)
class _RedactedThinkingBlock:
    raw: dict[str, Any]
    state: _BlockState = _BlockState.OPEN


@dataclass(slots=True)
class _ToolUseBlock:
    id: str = ""
    name: str = ""
    args: _ToolArgs = field(default_factory=_StreamingArgs)
    state: _BlockState = _BlockState.OPEN


@dataclass(slots=True)
class _UnknownBlock:
    raw: dict[str, Any]
    state: _BlockState = _BlockState.OPEN


_StreamBlock = _TextBlock | _ThinkingBlock | _RedactedThinkingBlock | _ToolUseBlock | _UnknownBlock


def _parse_streamed_input_json(raw: str) -> _ParsedArgs | _RawArgs:
    """Parse streamed ``tool_use`` JSON into a validated object or raw fallback."""
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=unique_json_object,
            parse_constant=reject_non_finite_constant,
            parse_float=parse_finite_float,
        )
    except (ValueError, RecursionError):  # malformed, non-finite, duplicate key, or deep nesting
        return _RawArgs(raw=raw)
    if isinstance(parsed, dict):
        return _ParsedArgs(data=parsed)
    return _RawArgs(raw=raw)


def _resolve_tool_args(args: _ToolArgs) -> _ParsedArgs | _RawArgs:
    """Finalize streaming tool-use fragments into parsed object args or raw text."""
    if not isinstance(args, _StreamingArgs):
        return args
    raw = "".join(args.fragments)
    if not raw.strip():
        return _ParsedArgs(data=args.initial)
    return _parse_streamed_input_json(raw)


def _block_from_start(raw_block: Any) -> _StreamBlock:
    """Convert an SSE ``content_block_start`` payload into a typed ``_StreamBlock``."""
    if not isinstance(raw_block, dict):
        return _UnknownBlock(raw={})
    kind = raw_block.get("type")
    if kind == "text":
        block = _TextBlock()
        raw_text = raw_block.get("text")
        if isinstance(raw_text, str) and raw_text:
            block.append_text(raw_text)
        return block
    if kind == "thinking":
        raw_copy = dict(raw_block)
        raw_thinking = raw_copy.get("thinking")
        thinking = raw_thinking if isinstance(raw_thinking, str) else ""
        raw_copy["thinking"] = thinking
        signature = ""
        if "signature" in raw_copy:
            raw_sig = raw_copy.get("signature")
            signature = raw_sig if isinstance(raw_sig, str) else ""
            raw_copy["signature"] = signature
        thinking_block = _ThinkingBlock(raw=raw_copy)
        if thinking:
            thinking_block.append_thinking(thinking)
        if signature:
            thinking_block.append_signature(signature)
        return thinking_block
    if kind == "redacted_thinking":
        return _RedactedThinkingBlock(raw=dict(raw_block))
    if kind == "tool_use":
        raw_input = raw_block.get("input")
        initial = dict(raw_input) if isinstance(raw_input, dict) else {}
        return _ToolUseBlock(
            id=str(raw_block.get("id") or ""),
            name=str(raw_block.get("name") or ""),
            args=_StreamingArgs(initial=initial),
        )
    return _UnknownBlock(raw=dict(raw_block))


def _implicit_block_for_delta(delta_type: str) -> _StreamBlock | None:
    """Instantiate a block when an orphan delta arrives without ``content_block_start``."""
    if delta_type in ("thinking_delta", "signature_delta"):
        return _ThinkingBlock()
    if delta_type == "input_json_delta":
        return _ToolUseBlock()
    if delta_type == "text_delta":
        return _TextBlock()
    return None


def _parse_content_blocks(
    blocks: list[Any],
) -> tuple[list[str], list[str], list[ProviderToolCall], list[dict[str, Any]]]:
    """Split content blocks into text, reasoning, tool calls, and replayable thinking."""
    texts: list[str] = []
    thoughts: list[str] = []
    tool_calls: list[ProviderToolCall] = []
    thinking_blocks: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
        elif kind == "tool_use":
            raw_args = block.get("_raw_arguments")
            input_val = block.get("input")
            if isinstance(raw_args, str):
                args_str = raw_args
            elif input_val is None:
                args_str = "{}"
            elif isinstance(input_val, str):
                args_str = input_val
            else:
                args_str = json.dumps(input_val)
            tool_calls.append(
                ProviderToolCall(
                    id=str(block.get("id") or f"toolu_{len(tool_calls) + 1}"),
                    name=str(block.get("name") or "unknown_tool"),
                    arguments_str=args_str,
                )
            )
        elif kind == "thinking":
            thought = block.get("thinking")
            if isinstance(thought, str) and thought:
                thoughts.append(thought)
            thinking_blocks.append(block)
        elif kind == "redacted_thinking":
            thinking_blocks.append(block)
    return texts, thoughts, tool_calls, thinking_blocks


def _message_extra_content(thinking_blocks: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not thinking_blocks:
        return None
    return {_EXTRA_CONTENT_KEY: {_THINKING_BLOCKS_KEY: thinking_blocks}}


@dataclass
class _AnthropicStreamAccumulator:
    """Assemble Anthropic Messages API SSE events into a :class:`ChatCompletionResult`."""

    url: str
    ttft_ms: float | None = None
    blocks: dict[int, _StreamBlock] = field(default_factory=dict)
    _stopped_empty_indices: set[int] = field(default_factory=set)
    next_block_index: int = 0
    _terminated: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    raw_stop_reason: str | None = None
    stop_details: dict[str, Any] = field(default_factory=dict)

    def _stamp_ttft(self, started: float) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = (time.perf_counter() - started) * 1000

    def _open_block_index(self, event: dict[str, Any]) -> int:
        """The event's block index, or the latest block when it has no usable one."""
        index = optional_stream_index(event.get("index"))
        return next(reversed(self.blocks), 0) if index is None else index

    def _handle_delta(self, event: dict[str, Any], started: float) -> None:
        index = self._open_block_index(event)
        raw_delta = event.get("delta")
        delta = raw_delta if isinstance(raw_delta, dict) else {}
        delta_type = delta.get("type")
        if not isinstance(delta_type, str):
            return
        block = self.blocks.get(index)
        if block is None:
            if index in self._stopped_empty_indices:
                return
            created = _implicit_block_for_delta(delta_type)
            if created is None:
                return
            block = created
            self.blocks[index] = block
            self.next_block_index = max(self.next_block_index, index + 1)
        if block.state is _BlockState.STOPPED:
            return

        if delta_type == "text_delta" and isinstance(block, _TextBlock):
            delta_val = delta.get("text")
            if delta_val is None or str(delta_val) == "":
                return
            block.append_text(str(delta_val))
            self._stamp_ttft(started)
        elif delta_type == "thinking_delta" and isinstance(block, _ThinkingBlock):
            delta_val = delta.get("thinking")
            if delta_val is None or str(delta_val) == "":
                return
            block.append_thinking(str(delta_val))
            self._stamp_ttft(started)
        elif delta_type == "signature_delta" and isinstance(block, _ThinkingBlock):
            delta_val = delta.get("signature")
            if delta_val is not None:
                block.raw.setdefault("signature", "")
                block.append_signature(str(delta_val))
        elif delta_type == "input_json_delta" and isinstance(block, _ToolUseBlock):
            delta_val = delta.get("partial_json")
            if delta_val is None or str(delta_val) == "":
                return
            if not isinstance(block.args, _StreamingArgs):  # pragma: no cover - OPEN invariant
                return
            block.args.fragments.append(str(delta_val))
            self._stamp_ttft(started)

    def consume(self, event: dict[str, Any], started: float) -> ChatCompletionResult | None:
        if self._terminated:
            return None
        kind = event.get("type")
        if kind == "message_start":
            msg_obj = event.get("message")
            if isinstance(msg_obj, dict):
                msg_usage = msg_obj.get("usage")
                if isinstance(msg_usage, dict):
                    for key, value in msg_usage.items():
                        if value is not None:
                            self.usage[key] = value
                if msg_obj.get("stop_reason"):
                    self.raw_stop_reason = str(msg_obj["stop_reason"])
                    self.finish_reason = _finish_reason(self.raw_stop_reason)
                if isinstance(msg_obj.get("stop_details"), dict):
                    self.stop_details = msg_obj["stop_details"]
        elif kind == "content_block_start":
            explicit_index = optional_stream_index(event.get("index"))
            index = self.next_block_index if explicit_index is None else explicit_index
            self.next_block_index = max(self.next_block_index, index + 1)
            self._stopped_empty_indices.discard(index)
            block = _block_from_start(event.get("content_block"))
            self.blocks[index] = block
            if (
                isinstance(block, _ToolUseBlock)
                or (isinstance(block, _TextBlock) and block.text)
                or (isinstance(block, _ThinkingBlock) and block.thinking)
            ):
                self._stamp_ttft(started)
        elif kind == "content_block_delta":
            self._handle_delta(event, started)
        elif kind == "content_block_stop":
            index = self._open_block_index(event)
            block_opt = self.blocks.get(index)
            if block_opt is None:
                self._stopped_empty_indices.add(index)
            else:
                if isinstance(block_opt, _ToolUseBlock):
                    block_opt.args = _resolve_tool_args(block_opt.args)
                block_opt.state = _BlockState.STOPPED
        elif kind == "message_delta":
            delta_usage = event.get("usage")
            if isinstance(delta_usage, dict):
                for key, value in delta_usage.items():
                    if value is None:
                        continue
                    if (
                        key in ("input_tokens", "cache_read_input_tokens")
                        and value == 0
                        and (optional_token_count(self.usage.get(key)) or 0) > 0
                    ):
                        continue
                    self.usage[key] = value
            delta_obj = event.get("delta")
            if isinstance(delta_obj, dict):
                stop = delta_obj.get("stop_reason")
                if stop:
                    self.raw_stop_reason = str(stop)
                    self.finish_reason = _finish_reason(stop)
                if isinstance(delta_obj.get("stop_details"), dict):
                    self.stop_details = delta_obj["stop_details"]
        elif kind == "error":
            self._terminated = True
            raw_err = event.get("error") or {}
            err_obj = raw_err if isinstance(raw_err, dict) else {"message": str(raw_err)}
            error_type = str(err_obj.get("type") or "api_error")
            status = _STREAM_ERROR_STATUS.get(error_type, 500)
            message = str(err_obj.get("message") or "")[:200].strip()
            logger.warning(
                "Messages API stream error %s for %s: %s",
                error_type,
                _redact_url(self.url),
                message,
            )
            return ChatCompletionResult(
                content=f"[stream error {error_type}] {message}",
                tool_calls=[],
                raw_response={},
                elapsed_ms=(time.perf_counter() - started) * 1000,
                ttft_ms=self.ttft_ms,
                transport_error_status=status,
                transport_error_is_infrastructure=stream_error_is_infrastructure(status),
            )
        return None

    def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult:
        texts: list[str] = []
        thoughts: list[str] = []
        tool_calls: list[ProviderToolCall] = []
        thinking_blocks: list[dict[str, Any]] = []

        for index in sorted(self.blocks):
            block = self.blocks[index]
            if isinstance(block, _TextBlock):
                if block.text:
                    texts.append(block.text)
            elif isinstance(block, _ThinkingBlock):
                if block.thinking:
                    thoughts.append(block.thinking)
                thinking_blocks.append(block.to_replay_dict())
            elif isinstance(block, _RedactedThinkingBlock):
                thinking_blocks.append(dict(block.raw))
            elif isinstance(block, _ToolUseBlock):
                # A tool_use block whose stop event never arrived still has its fragments.
                resolved = _resolve_tool_args(block.args)
                block.args = resolved
                args_str = resolved.to_json() if isinstance(resolved, _ParsedArgs) else resolved.raw
                tool_calls.append(
                    ProviderToolCall(
                        id=block.id or f"toolu_{len(tool_calls) + 1}",
                        name=block.name or "unknown_tool",
                        arguments_str=args_str,
                    )
                )
            block.state = _BlockState.STOPPED

        content = "".join(texts)
        if not content and not tool_calls and self.raw_stop_reason == "refusal":
            category = self.stop_details.get("category")
            content = f"[no content: refusal{f' ({category})' if category else ''}]"

        return ChatCompletionResult(
            content=content,
            tool_calls=tool_calls,
            raw_response={},
            elapsed_ms=elapsed_ms,
            ttft_ms=self.ttft_ms,
            reasoning="".join(thoughts) or None,
            message_extra_content=_message_extra_content(thinking_blocks),
            prompt_tokens=optional_token_count(self.usage.get("input_tokens")),
            completion_tokens=optional_token_count(self.usage.get("output_tokens")),
            finish_reason=self.finish_reason,
            cached_tokens=optional_token_count(self.usage.get("cache_read_input_tokens")),
        )


class AnthropicAdapter(RetryingHTTPAdapter, BackendAdapter):
    """Adapter for the Anthropic Messages API.

    Shares the OpenAI adapter's retry, rate-limit, and connection handling; only
    the wire format differs.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # (url, model) pairs that rejected sampling parameters, so the retry
        # happens once per endpoint rather than once per request.
        self._sampling_rejected_endpoints: set[tuple[str, str]] = set()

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
        converted, system = _to_anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": converted,
            "max_tokens": max_tokens,
        }
        if system:
            payload["system"] = system

        declarations = _to_anthropic_tools(tools)
        if declarations:
            payload["tools"] = declarations
            choice = _to_tool_choice(tool_choice, parallel_tool_calls)
            if choice:
                payload["tool_choice"] = choice

        output_format = _to_output_format(response_format)
        if output_format:
            payload["output_config"] = {"format": output_format}

        headers = wire_format_headers("anthropic", api_key, content_type="application/json")

        payload["temperature"] = temperature
        _apply_extra_params(payload, headers, extra_params)
        url = anthropic_messages_url(base_url)

        if stream:
            payload["stream"] = True

        return await self._execute_chat(
            url=url,
            payload=payload,
            headers=headers,
            timeout_seconds=timeout_seconds,
            conversation_id=conversation_id,
            request_fn=self._stream_request if stream else self._non_stream_request,
        )

    @classmethod
    def _parse_json_dict(cls, data: Any, elapsed_ms: float) -> ChatCompletionResult | None:
        return cls._parse_response(data, elapsed_ms) if isinstance(data, dict) else None

    async def _run_with_sampling_fallback(
        self,
        payload: dict[str, Any],
        url: str,
        call: Callable[
            [dict[str, Any], Callable[[int, str], bool] | None],
            Awaitable[ChatCompletionResult],
        ],
    ) -> ChatCompletionResult:
        """Run a request once, retrying with a fresh payload copy if sampling knobs are rejected."""
        already_rejected = (url, str(payload.get("model", ""))) in self._sampling_rejected_endpoints
        initial_payload = (
            {k: v for k, v in payload.items() if k not in ("temperature", "top_p", "top_k")}
            if already_rejected
            else dict(payload)
        )

        def on_error(status: int, body: str) -> bool:
            next_payload = self._sampling_fallback_payload(initial_payload, url, status, body)
            if next_payload is None:
                return False
            raise _SamplingRetry(next_payload)

        try:
            return await call(initial_payload, None if already_rejected else on_error)
        except _SamplingRetry as retry:
            await self._rate_limits.acquire()
            return await call(retry.payload, None)

    async def _non_stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        return await self._run_with_sampling_fallback(
            payload,
            url,
            lambda req_payload, retry_on_error: self._execute_json_request(
                client,
                url,
                req_payload,
                headers,
                parse_body=self._parse_json_dict,
                timeout=timeout,
                retry_on_error=retry_on_error,
                error_label="Messages API",
                target_logger=logger,
            ),
        )

    async def _stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        """Stream SSE events, measuring TTFT on the first generated delta."""
        return await self._run_with_sampling_fallback(
            payload,
            url,
            lambda req_payload, retry_on_error: self._execute_sse_stream(
                client,
                url,
                req_payload,
                headers,
                make_accumulator=lambda: _AnthropicStreamAccumulator(url=url),
                parse_fallback_body=self._parse_json_dict,
                timeout=timeout,
                retry_on_error=retry_on_error,
                error_label="Messages API",
                target_logger=logger,
            ),
        )

    def _sampling_fallback_payload(
        self, payload: dict[str, Any], url: str, status: int, body: str
    ) -> dict[str, Any] | None:
        """Return a fresh payload without sampling knobs when an endpoint rejects them."""
        retry_payload = sampling_retry_payload(payload, status, body)
        if retry_payload is None:
            return None
        self._sampling_rejected_endpoints.add((url, str(payload.get("model", ""))))
        logger.info("Endpoint rejected sampling parameters; retrying without them")
        return retry_payload

    @staticmethod
    def _parse_response(data: dict, elapsed_ms: float) -> ChatCompletionResult:
        if data.get("type") == "error" or (
            data.get("error") is not None and not data.get("content")
        ):
            raw_err = data.get("error")
            err_obj = raw_err if isinstance(raw_err, dict) else {"message": str(raw_err or data)}
            error_type = str(err_obj.get("type") or "api_error")
            status = _STREAM_ERROR_STATUS.get(error_type, 500)
            message = str(err_obj.get("message") or "")[:200].strip()
            return ChatCompletionResult(
                content=f"[stream error {error_type}] {message}",
                tool_calls=[],
                raw_response=data,
                elapsed_ms=elapsed_ms,
                transport_error_status=status,
                transport_error_is_infrastructure=stream_error_is_infrastructure(status),
            )

        content_blocks = data.get("content") or []
        texts, thoughts, tool_calls, thinking_blocks = _parse_content_blocks(
            content_blocks if isinstance(content_blocks, list) else []
        )
        stop_reason = data.get("stop_reason")

        content = "".join(texts)
        if not content and not tool_calls and stop_reason == "refusal":
            # A classifier refusal returns HTTP 200 with no answer; name it
            # rather than grading an empty turn.
            details = data.get("stop_details") or {}
            category = details.get("category") if isinstance(details, dict) else None
            content = f"[no content: refusal{f' ({category})' if category else ''}]"

        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        return ChatCompletionResult(
            content=content,
            tool_calls=tool_calls,
            raw_response=data,
            elapsed_ms=elapsed_ms,
            reasoning="".join(thoughts) or None,
            message_extra_content=_message_extra_content(thinking_blocks),
            prompt_tokens=optional_token_count(usage.get("input_tokens")),
            completion_tokens=optional_token_count(usage.get("output_tokens")),
            finish_reason=_finish_reason(stop_reason),
            cached_tokens=optional_token_count(usage.get("cache_read_input_tokens")),
        )
