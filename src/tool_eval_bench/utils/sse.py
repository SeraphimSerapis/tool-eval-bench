"""SSE payload, pre-event line buffering, and multi-line JSON frame assembly."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

# A stream with no SSE event is parsed as one JSON document, so adapters keep
# the lines arriving before the first event. Past this character budget, the
# body is too large to be a plain completion and collection stops.
MAX_PRE_EVENT_CHARS = 1 << 20
_STRUCT_TOKEN_RE = re.compile(r'["\\{}\[\]]')


class _PreEventState(Enum):
    COLLECTING = "collecting"
    OVERFLOWED = "overflowed"


class PreEventStatus(Enum):
    """Result classification for buffered pre-event lines."""

    EMPTY = "empty"
    PARSED = "parsed"
    INVALID = "invalid"
    OVERFLOWED = "overflowed"


@dataclass(frozen=True, slots=True)
class PreEventOutcome:
    """Typed result of parsing buffered pre-event lines."""

    status: PreEventStatus
    payload: Any = None


class _BufferState(Enum):
    IDLE = "idle"
    BUFFERING = "buffering"


class FrameStatus(Enum):
    """Result classification for one SSE ``data:`` feed or end-of-stream flush."""

    PARSED = "parsed"
    PENDING = "pending"
    DROPPED_OVERFLOW = "dropped_overflow"


@dataclass(frozen=True, slots=True)
class FrameResult:
    """Typed result emitted by :meth:`SseDataBuffer.feed_result` and :meth:`SseDataBuffer.flush`."""

    status: FrameStatus
    payload: Any = None


def sse_payload(line: str) -> str | None:
    """Return the payload from an SSE ``data:`` line, tolerating a missing space."""
    if not line.startswith("data:"):
        return None
    payload = line[5:]
    return payload[1:] if payload.startswith(" ") else payload


_sse_payload = sse_payload


def parse_sse_error_field(value: str) -> object:
    """Parse a non-standard ``error:`` SSE field as JSON when valid, else text."""
    text = value.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return text


class PreEventLines:
    """The lines a stream sent before its first SSE event, up to ``limit`` characters.

    Once the limit is passed the buffer stops collecting and drops what it
    holds, so ``json()`` returns None and ``outcome()`` reports ``OVERFLOWED``
    unless an SSE event arrives later.
    """

    def __init__(self, limit: int = MAX_PRE_EVENT_CHARS) -> None:
        self._lines: list[str] = []
        self._chars = 0
        self._limit = limit
        self._state = _PreEventState.COLLECTING

    @property
    def overflowed(self) -> bool:
        """Whether pre-event collection exceeded ``limit`` and dropped buffered lines."""
        return self._state is _PreEventState.OVERFLOWED

    def add(self, line: str) -> None:
        if self._state is _PreEventState.OVERFLOWED:
            return
        self._chars += len(line) + 1
        if self._chars > self._limit:
            self._state = _PreEventState.OVERFLOWED
            self._lines.clear()
            self._chars = 0
            return
        self._lines.append(line)

    def outcome(self) -> PreEventOutcome:
        """Classify the collected lines as empty, parsed JSON, invalid JSON, or overflowed."""
        if self._state is _PreEventState.OVERFLOWED:
            return PreEventOutcome(PreEventStatus.OVERFLOWED)
        if not self._lines:
            return PreEventOutcome(PreEventStatus.EMPTY)
        try:
            payload = json.loads("\n".join(self._lines))
        except (json.JSONDecodeError, RecursionError):
            return PreEventOutcome(PreEventStatus.INVALID)
        return PreEventOutcome(PreEventStatus.PARSED, payload)

    def json(self) -> Any:
        """The collected lines as one JSON document, or None if they do not parse."""
        result = self.outcome()
        return result.payload if result.status is PreEventStatus.PARSED else None


class SseDataBuffer:
    """Assemble JSON objects from single-line or multi-line SSE ``data:`` fields."""

    def __init__(self, limit: int = MAX_PRE_EVENT_CHARS) -> None:
        self._lines: list[str] = []
        self._chars = 0
        self._limit = limit
        self._state = _BufferState.IDLE
        self._stack: list[str] = []
        self._in_string = False
        self._escaped = False
        self._tail_char = ""
        self._struct_broken = False

    def reset(self) -> None:
        self._lines.clear()
        self._chars = 0
        self._state = _BufferState.IDLE
        self._stack.clear()
        self._in_string = False
        self._escaped = False
        self._tail_char = ""
        self._struct_broken = False

    def _scan_fragment(self, text: str) -> None:
        """Advance incremental JSON structural state across one ``data:`` line."""
        stripped_tail = text.rstrip()
        if stripped_tail:
            self._tail_char = stripped_tail[-1]
        pos = 0
        n = len(text)
        if self._escaped and n > 0:
            pos = 1
            self._escaped = False
        while pos < n:
            match = _STRUCT_TOKEN_RE.search(text, pos)
            if match is None:
                break
            ch = match.group(0)
            idx = match.start()
            if self._in_string:
                if ch == '"':
                    self._in_string = False
                    pos = idx + 1
                elif ch == "\\":
                    if idx + 1 < n:
                        pos = idx + 2
                    else:
                        self._escaped = True
                        pos = n
                else:
                    pos = idx + 1
            else:
                pos = idx + 1
                if ch == '"':
                    self._in_string = True
                elif ch in ("{", "["):
                    self._stack.append(ch)
                elif ch == "}":
                    if self._stack and self._stack[-1] == "{":
                        self._stack.pop()
                    else:
                        self._struct_broken = True
                elif ch == "]":
                    if self._stack and self._stack[-1] == "[":
                        self._stack.pop()
                    else:
                        self._struct_broken = True

    def _try_solo_dict_recovery(
        self,
        payload: str,
        *,
        prev_tail: str,
        prev_in_string: bool,
        prev_container: str,
        force_allow: bool = False,
    ) -> dict[str, Any] | None:
        """Recover a standalone JSON object frame when *payload* replaces a truncated prefix."""
        stripped = payload.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return None
        if not force_allow and payload[:1].isspace():
            # Indented continuations after ``:``, ``[``, or an array ``,`` extend
            # the enclosing pretty-printed frame rather than starting a new one.
            if not prev_in_string and (
                prev_tail in ":[" or (prev_tail == "," and prev_container == "[")
            ):
                return None
        try:
            solo = json.loads(payload)
        except (json.JSONDecodeError, RecursionError):
            return None
        return solo if isinstance(solo, dict) else None

    def feed_result(self, payload: str) -> FrameResult:
        """Feed one ``data:`` line's payload and return a typed frame status."""
        if self._state is _BufferState.IDLE:
            try:
                return FrameResult(FrameStatus.PARSED, json.loads(payload))
            except RecursionError:
                return FrameResult(FrameStatus.PENDING)
            except json.JSONDecodeError:
                if payload.lstrip().startswith("{"):
                    line_chars = len(payload) + 1
                    if line_chars > self._limit:
                        return FrameResult(FrameStatus.DROPPED_OVERFLOW)
                    self._lines.append(payload)
                    self._chars = line_chars
                    self._state = _BufferState.BUFFERING
                    self._scan_fragment(payload)
                return FrameResult(FrameStatus.PENDING)

        prev_tail = self._tail_char
        prev_in_string = self._in_string
        prev_container = self._stack[-1] if self._stack else ""
        self._scan_fragment(payload)

        force_solo = False
        if not self._stack and not self._in_string and not self._struct_broken:
            combined = "\n".join([*self._lines, payload])
            try:
                parsed = json.loads(combined)
            except RecursionError:
                self.reset()
                return FrameResult(FrameStatus.PENDING)
            except json.JSONDecodeError as exc:
                force_solo = exc.pos < len(combined)
            else:
                self.reset()
                return FrameResult(FrameStatus.PARSED, parsed)

        solo = self._try_solo_dict_recovery(
            payload,
            prev_tail=prev_tail,
            prev_in_string=prev_in_string,
            prev_container=prev_container,
            force_allow=force_solo,
        )
        if solo is not None:
            self.reset()
            return FrameResult(FrameStatus.PARSED, solo)

        next_chars = self._chars + len(payload) + 1
        if next_chars > self._limit:
            self.reset()
            return FrameResult(FrameStatus.DROPPED_OVERFLOW)
        self._chars = next_chars
        self._lines.append(payload)
        return FrameResult(FrameStatus.PENDING)

    def flush(self) -> FrameResult:
        """Finalize any buffered partial frame at end-of-stream and reset to idle."""
        if self._state is _BufferState.IDLE:
            return FrameResult(FrameStatus.PENDING)
        combined = "\n".join(self._lines)
        self.reset()
        try:
            parsed = json.loads(combined)
        except (json.JSONDecodeError, RecursionError):
            return FrameResult(FrameStatus.DROPPED_OVERFLOW)
        return FrameResult(FrameStatus.PARSED, parsed)

    def push_data(self, payload: str) -> Any:
        """Feed one ``data:`` line's payload; return parsed JSON when complete, else None."""
        result = self.feed_result(payload)
        return result.payload if result.status is FrameStatus.PARSED else None
