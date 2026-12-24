"""SSE payload, pre-event line buffering, and multi-line JSON frame assembly."""

from __future__ import annotations

import json
from typing import Any

# A stream with no SSE event is parsed as one JSON document, so adapters keep
# the lines arriving before the first event. Past this character budget, the
# body is too large to be a plain completion and collection stops.
MAX_PRE_EVENT_CHARS = 1 << 20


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
    holds, so ``json()`` returns None and the caller reports the stream as
    malformed unless an SSE event arrives later.
    """

    def __init__(self, limit: int = MAX_PRE_EVENT_CHARS) -> None:
        self._lines: list[str] = []
        self._chars = 0
        self._limit = limit
        self.overflowed = False

    def add(self, line: str) -> None:
        if self.overflowed:
            return
        self._chars += len(line) + 1
        if self._chars > self._limit:
            self.overflowed = True
            self._lines.clear()
            return
        self._lines.append(line)

    def json(self) -> Any:
        """The collected lines as one JSON document, or None if they do not parse."""
        if self.overflowed:
            return None
        try:
            return json.loads("\n".join(self._lines))
        except (json.JSONDecodeError, RecursionError):
            return None


class SseDataBuffer:
    """Assemble JSON objects from single-line or multi-line SSE ``data:`` fields."""

    def __init__(self, limit: int = MAX_PRE_EVENT_CHARS) -> None:
        self._lines: list[str] = []
        self._chars = 0
        self._limit = limit

    def reset(self) -> None:
        self._lines.clear()
        self._chars = 0

    def push_data(self, payload: str) -> Any:
        """Feed one ``data:`` line's payload; return parsed JSON when complete, else None."""
        if not self._lines:
            try:
                return json.loads(payload)
            except RecursionError:
                return None
            except json.JSONDecodeError:
                if payload.lstrip().startswith("{") and len(payload) <= self._limit:
                    self._lines.append(payload)
                    self._chars = len(payload)
                return None

        combined = "\n".join([*self._lines, payload])
        try:
            parsed = json.loads(combined)
        except RecursionError:
            self.reset()
            return None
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
                    return solo
            self._chars += len(payload) + 1
            if self._chars > self._limit:
                self.reset()
            else:
                self._lines.append(payload)
            return None
        self.reset()
        return parsed
