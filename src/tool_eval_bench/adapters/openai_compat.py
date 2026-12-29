"""OpenAI-compatible adapter for any /v1/chat/completions endpoint.

Works with vLLM, LiteLLM, llama.cpp, and any other server exposing
the OpenAI chat completions API with tool-calling support.
When stream=True, uses SSE to measure time-to-first-token (TTFT).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import httpx

from tool_eval_bench.adapters.http_retry import (
    DEFAULT_MAX_RATE_LIMIT_RETRIES,
    DEFAULT_MAX_RETRIES,
    RateLimitCoordinator,
    RateLimitStatus,
    RetryingHTTPAdapter,
    _backoff_delay,
    _rate_limit_delay,
    _retry_after_seconds,
    stream_error_is_infrastructure,
)
from tool_eval_bench.domain.adapters import (
    BackendAdapter,
    ChatCompletionResult,
    ProviderToolCall,
    extract_openai_usage_tokens,
    optional_stream_index,
    optional_token_count,
)
from tool_eval_bench.domain.effort import normalize_openai_effort_payload
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage
from tool_eval_bench.utils.headers import wire_format_headers
from tool_eval_bench.utils.json_repair import ScanState, repair_json_object
from tool_eval_bench.utils.openai_compat import completion_stream_error, max_tokens_retry_payload
from tool_eval_bench.utils.urls import chat_completions_url as _chat_completions_url

logger = logging.getLogger(__name__)


def _rejection_log_level(payload: dict[str, Any], status: int) -> int:
    """Quiet the rejection the orchestrator answers by retrying a weaker response_format."""
    if "response_format" in payload and status in (400, 422):
        return logging.DEBUG
    return logging.WARNING


def _is_pre_inference_backend_error(body: str) -> bool:
    """Return whether a 4xx body names a known failure before inference."""
    return "failed to initialize samplers" in body.lower()


class _ParameterFallbackRetry(Exception):
    """Internal signal carrying a replacement payload without mutating the caller's dict."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("parameter fallback retry")
        self.payload = payload


# Re-exported for callers and tests that reach for the retry policy through the
# adapter module it used to live in.
__all__ = [
    "DEFAULT_MAX_RATE_LIMIT_RETRIES",
    "DEFAULT_MAX_RETRIES",
    "OpenAICompatibleAdapter",
    "RateLimitCoordinator",
    "RateLimitStatus",
    "_backoff_delay",
    "_rate_limit_delay",
    "_retry_after_seconds",
]


def _extract_content_text(value: Any, *, reasoning: bool = False, joiner: str = "") -> str:
    """Extract text from a string, structured content/reasoning part list, or scalar."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if reasoning:
                if part_type in ("thinking", "reasoning") and isinstance(part.get("thinking"), str):
                    parts.append(part["thinking"])
                elif part_type in (
                    None,
                    "text",
                    "reasoning",
                    "reasoning_text",
                    "summary_text",
                ) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
            elif part_type == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return joiner.join(parts)
    return str(value)


def _repair_streamed_tool_args(s: str) -> str:
    """Repair truncated JSON from streamed tool-call arguments."""
    return repair_json_object(s)


def _has_complete_object_json(raw: str) -> bool:
    """Return whether *raw* parses as a complete JSON object (not an array or scalar)."""
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, RecursionError):
        return False
    return isinstance(parsed, dict)


class _IdOrigin(Enum):
    """Whether a streamed tool-call slot's ID came from the server or was synthesized locally."""

    SYNTHETIC = "synthetic"
    EXPLICIT = "explicit"


_JSON_WS = " \t\r\n"
_OBJ_TOKEN_RE = re.compile(r'["\\{}]')


class _ArgObjectState(Enum):
    """Incremental JSON object completeness state for one streamed tool-call slot."""

    BEFORE_OBJECT = "before_object"
    IN_OBJECT = "in_object"
    CLOSED = "closed"
    INVALID = "invalid"


class _StreamPhase(Enum):
    """Lifecycle phase for one OpenAI SSE stream accumulator."""

    STREAMING = "streaming"
    FAILED = "failed"
    FINALIZED = "finalized"


@dataclass(slots=True)
class _ToolCallSlot:
    """Mutable assembly state for one streamed tool-call slot."""

    id: str
    id_origin: _IdOrigin
    name: str = ""
    _arg_parts: list[str] = field(default_factory=list)
    extra_content: dict[str, Any] | None = None
    _obj_state: _ArgObjectState = field(
        default=_ArgObjectState.BEFORE_OBJECT, repr=False, compare=False
    )
    _brace_depth: int = field(default=0, repr=False, compare=False)
    _scan_state: ScanState = field(default=ScanState.OUTSIDE, repr=False, compare=False)
    _verified_complete: bool | None = field(default=None, repr=False, compare=False)

    def append_arguments(self, fragment: str) -> None:
        self._arg_parts.append(fragment)
        if self._obj_state is _ArgObjectState.INVALID or not fragment:
            return
        pos = 0
        n = len(fragment)
        if self._obj_state is _ArgObjectState.BEFORE_OBJECT:
            while pos < n and fragment[pos] in _JSON_WS:
                pos += 1
            if pos == n:
                return
            if fragment[pos] != "{":
                self._obj_state = _ArgObjectState.INVALID
                return
            self._obj_state = _ArgObjectState.IN_OBJECT
            self._brace_depth = 1
            self._scan_state = ScanState.OUTSIDE
            pos += 1
        if self._obj_state is _ArgObjectState.IN_OBJECT:
            if self._scan_state is ScanState.ESCAPED and pos < n:
                pos += 1
                self._scan_state = ScanState.IN_STRING
            while pos < n:
                match = _OBJ_TOKEN_RE.search(fragment, pos)
                if match is None:
                    pos = n
                    break
                ch = match.group(0)
                idx = match.start()
                if self._scan_state is ScanState.IN_STRING:
                    if ch == '"':
                        self._scan_state = ScanState.OUTSIDE
                        pos = idx + 1
                    elif ch == "\\":
                        if idx + 1 < n:
                            pos = idx + 2
                        else:
                            self._scan_state = ScanState.ESCAPED
                            pos = n
                    else:
                        pos = idx + 1
                else:
                    pos = idx + 1
                    if ch == '"':
                        self._scan_state = ScanState.IN_STRING
                    elif ch == "{":
                        self._brace_depth += 1
                    elif ch == "}":
                        self._brace_depth -= 1
                        if self._brace_depth == 0:
                            self._obj_state = _ArgObjectState.CLOSED
                            self._verified_complete = None
                            break
                    elif ch == "\\":
                        self._obj_state = _ArgObjectState.INVALID
                        return
        if self._obj_state is _ArgObjectState.CLOSED:
            while pos < n:
                if fragment[pos] not in _JSON_WS:
                    self._obj_state = _ArgObjectState.INVALID
                    self._verified_complete = None
                    return
                pos += 1

    @property
    def has_complete_object_json(self) -> bool:
        """Whether accumulated arguments form a complete JSON object, verified at most once."""
        if self._obj_state is not _ArgObjectState.CLOSED:
            return False
        if self._verified_complete is None:
            if _has_complete_object_json(self.arguments):
                self._verified_complete = True
            else:
                self._obj_state = _ArgObjectState.INVALID
                return False
        return self._verified_complete

    @property
    def has_arguments(self) -> bool:
        return bool(self._arg_parts)

    @property
    def arguments(self) -> str:
        return "".join(self._arg_parts)


def _has_arg_fragment(func: dict[str, Any]) -> bool:
    """Return whether a streamed tool-call delta carries a usable argument payload."""
    arg_fragment = func.get("arguments")
    if isinstance(arg_fragment, str):
        return arg_fragment != ""
    return arg_fragment is not None


def _starts_new_call(
    slot: _ToolCallSlot,
    func: dict[str, Any],
    incoming_id: str | None = None,
) -> bool:
    """Whether a delta with an unseen id at an occupied index is a separate call.

    Splits when the occupied slot holds a populated synthetic entry and the
    delta carries an explicit id and function name, or when the slot holds an
    explicit id, the delta carries a name or arguments, and either the delta
    names a function or the slot's arguments are already a complete JSON object.
    An empty synthetic preamble promotes in place instead of emitting a phantom
    ``unknown_tool``, a server that sends a fresh id on every fragment of one
    call still merges its fragments, and an id-only delta never opens an empty
    call.
    """
    if slot.id_origin is _IdOrigin.SYNTHETIC:
        return bool((slot.name or slot.has_arguments) and incoming_id and func.get("name"))
    if not func.get("name") and not _has_arg_fragment(func):
        return False
    if func.get("name"):
        return True
    return slot.has_complete_object_json


def _starts_new_unindexed_call(slot: _ToolCallSlot, func: dict[str, Any]) -> bool:
    """Whether an unindexed delta targeting *slot* should open a new slot.

    Keeps empty preambles and id-only deltas attached to *slot*, and appends
    unnamed argument fragments while *slot.arguments* is not yet a complete JSON
    object.  Allocates a new slot when a populated slot receives a function name
    or when a completed JSON object receives additional arguments.
    """
    has_name = bool(func.get("name"))
    has_args = _has_arg_fragment(func)
    if not has_name and not has_args:
        return False
    if not (slot.name or slot.has_arguments):
        return False
    if has_name:
        return True
    return slot.has_complete_object_json


def _starts_new_reused_index_call(slot: _ToolCallSlot, func: dict[str, Any]) -> bool:
    """Whether a delta reusing *slot*'s explicit index begins a separate call.

    Preserves empty preambles and merges gateways that repeat the same
    ``function.name`` on continuation chunks over incomplete arguments. Splits
    when the incoming name differs from *slot.name* or when *slot.arguments* is
    already a complete JSON object.
    """
    incoming_name = str(func["name"]) if func.get("name") else ""
    has_args = _has_arg_fragment(func)
    if not incoming_name and not has_args:
        return False
    if not (slot.name or slot.has_arguments):
        return False
    if incoming_name and slot.name and incoming_name != slot.name:
        return True
    return slot.has_complete_object_json


@dataclass
class _OpenAIStreamAccumulator:
    """Assemble OpenAI SSE chunks into a single :class:`ChatCompletionResult`."""

    ttft_ms: float | None = None
    content_parts: list[str] = field(default_factory=list)
    tool_calls_map: dict[int, _ToolCallSlot] = field(default_factory=dict)
    tool_call_indices_by_id: dict[str, int] = field(default_factory=dict)
    # Where a server's explicit index points after a split or out-of-order match.
    slot_for_index: dict[int, int] = field(default_factory=dict)
    next_tool_call_index: int = 0
    message_extra_content: dict[str, Any] | None = None
    reasoning_parts: list[str] = field(default_factory=list)
    stream_usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    _phase: _StreamPhase = _StreamPhase.STREAMING

    def _alloc_slot(self) -> int:
        while self.next_tool_call_index in self.tool_calls_map:
            self.next_tool_call_index += 1
        idx = self.next_tool_call_index
        self.next_tool_call_index += 1
        return idx

    def _latest_explicit_slot_for_id(self, call_id: str) -> int:
        prior_idx = self.tool_call_indices_by_id[call_id]
        for candidate_idx, candidate_slot in self.tool_calls_map.items():
            if candidate_slot.id_origin is _IdOrigin.EXPLICIT and candidate_slot.id == call_id:
                prior_idx = candidate_idx
        return prior_idx

    def _set_slot_explicit_id(self, idx: int, slot: _ToolCallSlot, call_id: str) -> None:
        """Assign an explicit *call_id* to *slot* while keeping explicit-ID lookup accurate."""
        previous_id = slot.id if slot.id_origin is _IdOrigin.EXPLICIT else None
        slot.id = call_id
        slot.id_origin = _IdOrigin.EXPLICIT
        if (
            previous_id is not None
            and previous_id != call_id
            and self.tool_call_indices_by_id.get(previous_id) == idx
        ):
            replacement = next(
                (
                    other_idx
                    for other_idx, other_slot in self.tool_calls_map.items()
                    if other_slot.id_origin is _IdOrigin.EXPLICIT and other_slot.id == previous_id
                ),
                None,
            )
            if replacement is not None:
                self.tool_call_indices_by_id[previous_id] = replacement
            else:
                del self.tool_call_indices_by_id[previous_id]
        self.tool_call_indices_by_id.setdefault(call_id, idx)

    def _resolve_slot_index(
        self,
        explicit_idx: Any,
        call_id: str | None,
        func: dict[str, Any],
    ) -> int:
        raw_idx = optional_stream_index(explicit_idx)
        if raw_idx is not None:
            if raw_idx in self.slot_for_index:
                idx = self.slot_for_index[raw_idx]
                slot = self.tool_calls_map.get(idx)
                if (
                    call_id
                    and slot is not None
                    and (slot.id_origin is _IdOrigin.SYNTHETIC or slot.id != call_id)
                ):
                    if call_id in self.tool_call_indices_by_id:
                        prior_idx = self._latest_explicit_slot_for_id(call_id)
                        prior_slot = self.tool_calls_map[prior_idx]
                        idx = (
                            self._alloc_slot()
                            if _starts_new_reused_index_call(prior_slot, func)
                            else prior_idx
                        )
                        self.slot_for_index[raw_idx] = idx
                    elif _starts_new_call(slot, func, call_id):
                        idx = self._alloc_slot()
                        self.slot_for_index[raw_idx] = idx
                elif slot is not None and _starts_new_reused_index_call(slot, func):
                    idx = self._alloc_slot()
                    self.slot_for_index[raw_idx] = idx
                return idx

            if call_id and call_id in self.tool_call_indices_by_id:
                prior_idx = self._latest_explicit_slot_for_id(call_id)
                prior_slot = self.tool_calls_map[prior_idx]
                # Parallel streamed calls at distinct indices can share one call_id;
                # allocate a new slot unless this is an id-bearing continuation over
                # incomplete object arguments without a function name.
                if _starts_new_unindexed_call(prior_slot, func):
                    idx = raw_idx if raw_idx not in self.tool_calls_map else self._alloc_slot()
                else:
                    idx = prior_idx
                self.slot_for_index[raw_idx] = idx
                return idx

            idx = raw_idx
            slot = self.tool_calls_map.get(idx)
            if slot is not None:
                if (
                    call_id
                    and (slot.id_origin is _IdOrigin.SYNTHETIC or slot.id != call_id)
                    and _starts_new_call(slot, func, call_id)
                ) or _starts_new_reused_index_call(slot, func):
                    idx = self._alloc_slot()
            self.slot_for_index[raw_idx] = idx
            return idx

        if call_id and call_id in self.tool_call_indices_by_id:
            prior_idx = self._latest_explicit_slot_for_id(call_id)
            prior_slot = self.tool_calls_map[prior_idx]
            if _starts_new_unindexed_call(prior_slot, func):
                return self._alloc_slot()
            return prior_idx
        if call_id:
            if self.tool_calls_map:
                last_idx = next(reversed(self.tool_calls_map))
                last_slot = self.tool_calls_map[last_idx]
                if last_slot.id_origin is _IdOrigin.SYNTHETIC and not (
                    last_slot.name or last_slot.has_arguments
                ):
                    return last_idx
            return self._alloc_slot()
        if self.tool_calls_map:
            last_idx = next(reversed(self.tool_calls_map))
            last_slot = self.tool_calls_map[last_idx]
            if not _starts_new_unindexed_call(last_slot, func):
                return last_idx
        return self._alloc_slot()

    def consume(self, chunk: dict[str, Any], started: float) -> ChatCompletionResult | None:
        if self._phase is not _StreamPhase.STREAMING:
            return None
        err_result = OpenAICompatibleAdapter._stream_error_result(
            chunk, (time.perf_counter() - started) * 1000, self.ttft_ms
        )
        if err_result is not None:
            self._phase = _StreamPhase.FAILED
            return err_result

        usage_chunk = chunk.get("usage")
        if isinstance(usage_chunk, dict) and usage_chunk:
            for key, value in usage_chunk.items():
                if value is None:
                    continue
                existing = self.stream_usage.get(key)
                if isinstance(value, dict) and isinstance(existing, dict):
                    for sub_k, sub_v in value.items():
                        if sub_v is not None:
                            existing[sub_k] = sub_v
                elif isinstance(value, dict):
                    self.stream_usage[key] = dict(value)
                else:
                    self.stream_usage[key] = value

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None

        if choices[0].get("finish_reason"):
            self.finish_reason = str(choices[0]["finish_reason"])
        raw_delta = choices[0].get("delta")
        delta = raw_delta if isinstance(raw_delta, dict) else {}
        raw_content = delta.get("content")
        raw_reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        content_text = _extract_content_text(raw_content) if raw_content else ""
        reasoning_text = (
            _extract_content_text(raw_reasoning, reasoning=True) if raw_reasoning else ""
        )

        if self.ttft_ms is None and (reasoning_text or content_text or delta.get("tool_calls")):
            self.ttft_ms = (time.perf_counter() - started) * 1000

        if content_text:
            self.content_parts.append(content_text)
        if reasoning_text:
            self.reasoning_parts.append(reasoning_text)

        raw_tc_deltas = delta.get("tool_calls")
        for tc_delta in raw_tc_deltas if isinstance(raw_tc_deltas, list) else []:
            if not isinstance(tc_delta, dict):
                continue
            raw_call_id = tc_delta.get("id")
            call_id = (
                str(raw_call_id) if raw_call_id is not None and str(raw_call_id) != "" else None
            )
            raw_func = tc_delta.get("function")
            func = raw_func if isinstance(raw_func, dict) else {}
            idx = self._resolve_slot_index(tc_delta.get("index"), call_id, func)

            slot = self.tool_calls_map.get(idx)
            if slot is None:
                slot = _ToolCallSlot(id=f"tool_call_{idx + 1}", id_origin=_IdOrigin.SYNTHETIC)
                self.tool_calls_map[idx] = slot
            if call_id:
                self._set_slot_explicit_id(idx, slot, call_id)
            if func.get("name"):
                slot.name = str(func["name"])
            arg_fragment = func.get("arguments")
            if isinstance(arg_fragment, str):
                if arg_fragment:
                    slot.append_arguments(arg_fragment)
            elif arg_fragment is not None:
                slot.append_arguments(json.dumps(arg_fragment))
            if isinstance(tc_delta.get("extra_content"), dict):
                slot.extra_content = tc_delta["extra_content"]

        if isinstance(delta.get("extra_content"), dict):
            self.message_extra_content = delta["extra_content"]
        return None

    def finalize(self, elapsed_ms: float, *, saw_done: bool) -> ChatCompletionResult:
        self._phase = _StreamPhase.FINALIZED
        content = "".join(self.content_parts)
        reasoning_str = "".join(self.reasoning_parts) or None
        skip_repair = self.finish_reason == "length" or (
            self.finish_reason is None and not saw_done
        )

        tool_calls: list[ProviderToolCall] = []
        for idx in sorted(self.tool_calls_map):
            tc = self.tool_calls_map[idx]
            raw_args = tc.arguments
            repaired_args = raw_args if skip_repair else _repair_streamed_tool_args(raw_args)
            if repaired_args != raw_args:
                logger.debug(
                    "Repaired streamed tool-call arguments for index %d: %.80s → %.80s",
                    idx,
                    raw_args,
                    repaired_args,
                )
            tool_calls.append(
                ProviderToolCall(
                    id=tc.id,
                    name=tc.name or "unknown_tool",
                    arguments_str=repaired_args,
                    extra_content=tc.extra_content,
                )
            )

        cached_tokens, reasoning_tokens = extract_openai_usage_tokens(self.stream_usage)
        return ChatCompletionResult(
            content=content,
            tool_calls=tool_calls,
            raw_response={},
            elapsed_ms=elapsed_ms,
            ttft_ms=self.ttft_ms,
            reasoning=reasoning_str,
            message_extra_content=self.message_extra_content,
            prompt_tokens=optional_token_count(self.stream_usage.get("prompt_tokens")),
            completion_tokens=optional_token_count(self.stream_usage.get("completion_tokens")),
            finish_reason=self.finish_reason,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )


def _normalize_tool_calls(raw_calls: list[dict] | None) -> list[ProviderToolCall]:
    if not raw_calls or not isinstance(raw_calls, list):
        return []
    result = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        func = call.get("function")
        if not isinstance(func, dict):
            func = {}
        args = func.get("arguments", "{}")
        if args is None:
            args_str = "{}"
        elif isinstance(args, str):
            args_str = args
        else:
            args_str = json.dumps(args)
        extra = call.get("extra_content")
        result.append(
            ProviderToolCall(
                id=str(call.get("id") or f"tool_call_{idx + 1}"),
                name=str(func.get("name") or "unknown_tool"),
                arguments_str=args_str,
                extra_content=extra if isinstance(extra, dict) else None,
            )
        )
    return result


class OpenAICompatibleAdapter(RetryingHTTPAdapter, BackendAdapter):
    """OpenAI-compatible adapter with connection reuse.

    Works with any server exposing /v1/chat/completions (vLLM, LiteLLM,
    llama.cpp, etc.).  The underlying httpx.AsyncClient is lazily created
    on first use and reused across all requests.
    Call ``aclose()`` when done (optional — Python GC handles cleanup).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._max_completion_tokens_endpoints: set[tuple[str, str]] = set()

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
        url = _chat_completions_url(base_url)
        endpoint = (url, model)
        token_key = (
            "max_completion_tokens"
            if endpoint in self._max_completion_tokens_endpoints
            else "max_tokens"
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            token_key: max_tokens,
            "temperature": temperature,
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
            if parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = parallel_tool_calls

        if response_format:
            payload["response_format"] = response_format

        if extra_params:
            payload.update(extra_params)
            normalize_openai_effort_payload(payload, base_url=base_url)
            if endpoint in self._max_completion_tokens_endpoints:
                if "max_tokens" in payload and "max_completion_tokens" not in extra_params:
                    payload["max_completion_tokens"] = payload.pop("max_tokens")
                else:
                    payload.pop("max_tokens", None)
            elif "max_completion_tokens" in extra_params:
                payload.pop("max_tokens", None)
            elif "max_tokens" in extra_params:
                payload.pop("max_completion_tokens", None)

        if stream:
            payload["stream"] = True
            # Usage is emitted by OpenAI-compatible servers in a final
            # stream chunk only when requested.  Preserve an explicit caller
            # mapping, including an intentional ``include_usage=False``.
            payload.setdefault("stream_options", {"include_usage": True})

        headers = wire_format_headers("openai", api_key, content_type="application/json")

        return await self._execute_chat(
            url=url,
            payload=payload,
            headers=headers,
            timeout_seconds=timeout_seconds,
            conversation_id=conversation_id,
            request_fn=self._stream_request if stream else self._non_stream_request,
        )

    def _normalize_token_key(self, payload: dict[str, Any], url: str) -> dict[str, Any]:
        endpoint = (url, str(payload.get("model", "")))
        if endpoint in self._max_completion_tokens_endpoints and "max_tokens" in payload:
            updated = dict(payload)
            updated["max_completion_tokens"] = updated.pop("max_tokens")
            return updated
        return dict(payload)

    def _retry_with_max_completion_tokens(
        self, payload: dict[str, Any], url: str, status: int, body: str
    ) -> dict[str, Any] | None:
        retry_payload = max_tokens_retry_payload(payload, status, body)
        if retry_payload is None:
            return None
        self._max_completion_tokens_endpoints.add((url, str(retry_payload.get("model", ""))))
        logger.info("Endpoint rejected max_tokens; retrying with max_completion_tokens")
        return retry_payload

    async def _execute_with_max_tokens_fallback(
        self,
        payload: dict[str, Any],
        url: str,
        execute: Callable[
            [dict[str, Any], Callable[[int, str], bool] | None],
            Awaitable[ChatCompletionResult],
        ],
    ) -> ChatCompletionResult:
        request_payload = self._normalize_token_key(payload, url)

        def on_error(status: int, body: str) -> bool:
            retry_payload = self._retry_with_max_completion_tokens(
                request_payload, url, status, body
            )
            if retry_payload is None:
                return False
            raise _ParameterFallbackRetry(retry_payload)

        try:
            return await execute(request_payload, on_error)
        except _ParameterFallbackRetry as retry:
            await self._rate_limits.acquire()
            return await execute(retry.payload, None)

    @classmethod
    def _parse_json_dict(cls, data: Any, elapsed_ms: float) -> ChatCompletionResult | None:
        return cls._parse_response(data, elapsed_ms) if isinstance(data, dict) else None

    async def _non_stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        async def _send(
            active_payload: dict[str, Any],
            retry_on_error: Callable[[int, str], bool] | None,
        ) -> ChatCompletionResult:
            return await self._execute_json_request(
                client,
                url,
                active_payload,
                headers,
                parse_body=self._parse_json_dict,
                timeout=timeout,
                retry_on_error=retry_on_error,
                error_label="Server",
                error_log_level=lambda status: _rejection_log_level(active_payload, status),
                is_infrastructure_error=_is_pre_inference_backend_error,
                target_logger=logger,
            )

        return await self._execute_with_max_tokens_fallback(payload, url, _send)

    async def _stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout | None = None,
    ) -> ChatCompletionResult:
        """Stream SSE response, measuring TTFT accurately."""

        async def _send(
            active_payload: dict[str, Any],
            retry_on_error: Callable[[int, str], bool] | None,
        ) -> ChatCompletionResult:
            return await self._execute_sse_stream(
                client,
                url,
                active_payload,
                headers,
                make_accumulator=_OpenAIStreamAccumulator,
                parse_fallback_body=self._parse_json_dict,
                timeout=timeout,
                retry_on_error=retry_on_error,
                error_label="Server",
                stream_error_label="Stream request",
                error_log_level=lambda status: _rejection_log_level(active_payload, status),
                is_infrastructure_error=_is_pre_inference_backend_error,
                handle_error_line=True,
                target_logger=logger,
            )

        return await self._execute_with_max_tokens_fallback(payload, url, _send)

    @staticmethod
    def _stream_error_result(
        data: dict[str, Any], elapsed_ms: float, ttft_ms: float | None = None
    ) -> ChatCompletionResult | None:
        error = completion_stream_error(data)
        if error is None:
            return None
        status, err_message = error
        details = data.get("error")
        context_overflow = (
            isinstance(details, dict) and details.get("code") == "context_length_exceeded"
        )
        return ChatCompletionResult(
            content=f"[server error {status}] {err_message}",
            raw_response=data,
            elapsed_ms=elapsed_ms,
            ttft_ms=ttft_ms,
            transport_error_status=status,
            transport_error_is_infrastructure=stream_error_is_infrastructure(
                status, context_overflow=context_overflow
            ),
        )

    @classmethod
    def _parse_response(cls, data: dict, elapsed_ms: float) -> ChatCompletionResult:
        err_result = cls._stream_error_result(data, elapsed_ms)
        if err_result is not None:
            return err_result

        choices = data.get("choices")

        message: dict[str, Any] = {}
        finish_reason: str | None = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            raw_message = choices[0].get("message")
            if isinstance(raw_message, dict):
                message = raw_message
            finish_reason = choices[0].get("finish_reason") or None

        raw_content = message.get("content")
        content = _extract_content_text(raw_content, joiner=" ")
        if isinstance(raw_content, list):
            content = content.strip()

        tool_calls = _normalize_tool_calls(message.get("tool_calls"))
        raw_reasoning = message.get("reasoning_content") or message.get("reasoning")
        reasoning_text: str | None = (
            _extract_content_text(raw_reasoning, reasoning=True)
            if raw_reasoning is not None
            else None
        )
        if isinstance(raw_reasoning, list) and not reasoning_text:
            reasoning_text = None

        # Extract token usage (most OpenAI-compatible servers include this)
        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        prompt_tokens = optional_token_count(usage.get("prompt_tokens"))
        completion_tokens = optional_token_count(usage.get("completion_tokens"))
        cached_tokens, reasoning_tokens = extract_openai_usage_tokens(usage)
        extra_content = message.get("extra_content")

        return ChatCompletionResult(
            content=content,
            tool_calls=tool_calls,
            raw_response=data,
            elapsed_ms=elapsed_ms,
            reasoning=reasoning_text,
            message_extra_content=extra_content if isinstance(extra_content, dict) else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=str(finish_reason) if finish_reason else None,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )
