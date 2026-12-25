"""SSE payload, pre-event line buffering, and multi-line JSON frame assembly."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

# A stream with no SSE event is parsed as one JSON document, so adapters keep
# the lines arriving before the first event. Past this character budget, the
# body is too large to be a plain completion and collection stops.
MAX_PRE_EVENT_CHARS = 1 << 20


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

    def reset(self) -> None:
        self._lines.clear()
        self._chars = 0
        self._state = _BufferState.IDLE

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
                return FrameResult(FrameStatus.PENDING)

        combined = "\n".join([*self._lines, payload])
        try:
            parsed = json.loads(combined)
        except RecursionError:
            self.reset()
            return FrameResult(FrameStatus.PENDING)
        except json.JSONDecodeError as exc:
            # A buffer ending in ``:``, ``[`` or ``,`` that is still a valid
            # prefix is ambiguous: the new line may continue it or be a fresh
            # frame after a truncated one (servers often omit the blank line
            # between events). Pretty-printed continuations are indented, so
            # only an indented line keeps extending the buffer; an unindented
            # standalone object is emitted as its own frame.
            tail = "".join(self._lines).rstrip()[-1:]
            if exc.pos < len(combined) or tail not in "[,:" or not payload[:1].isspace():
                try:
                    solo = json.loads(payload)
                except (json.JSONDecodeError, RecursionError):
                    solo = None
                if isinstance(solo, dict):
                    self.reset()
                    return FrameResult(FrameStatus.PARSED, solo)
            next_chars = self._chars + len(payload) + 1
            if next_chars > self._limit:
                self.reset()
                return FrameResult(FrameStatus.DROPPED_OVERFLOW)
            self._chars = next_chars
            self._lines.append(payload)
            return FrameResult(FrameStatus.PENDING)
        self.reset()
        return FrameResult(FrameStatus.PARSED, parsed)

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
