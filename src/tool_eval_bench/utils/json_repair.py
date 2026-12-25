"""Best-effort repair of truncated JSON object strings."""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class ScanState(Enum):
    """Quoted-string scanner state eliminating impossible escaped-outside combinations."""

    OUTSIDE = "outside"
    IN_STRING = "in_string"
    ESCAPED = "escaped"


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def repair_json_object(
    s: str,
    *,
    fallback: str | None = None,
    reject_non_finite: bool = False,
) -> str:
    """Repair truncated JSON into a valid JSON object string when possible.

    Empty or whitespace-only inputs become ``"{}"``. Valid JSON objects are
    returned unchanged. Non-object JSON values or unrepairable inputs return
    ``fallback`` when provided, or ``s`` when ``fallback is None``.
    """
    if not s or not s.strip():
        return "{}"

    parse_constant = _reject_non_finite_constant if reject_non_finite else None
    fail_return = s if fallback is None else fallback

    try:
        parsed = json.loads(s, parse_constant=parse_constant)
    except (json.JSONDecodeError, ValueError, RecursionError):
        pass
    else:
        if isinstance(parsed, dict):
            return s
        logger.warning("JSON tool-call arguments were not an object: %.80s", s)
        return fail_return

    repaired = s
    stack: list[str] = []
    state = ScanState.OUTSIDE
    for char in s:
        if state is ScanState.ESCAPED:
            state = ScanState.IN_STRING
            continue
        if state is ScanState.IN_STRING:
            if char == "\\":
                state = ScanState.ESCAPED
            elif char == '"':
                state = ScanState.OUTSIDE
            continue

        if char == '"':
            state = ScanState.IN_STRING
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]":
            if not stack or stack[-1] != char:
                logger.warning("Could not repair truncated JSON object: %.80s", s)
                return fail_return
            stack.pop()

    # Close an unfinished escape before closing the string so a trailing
    # backslash does not escape the appended quote.
    if state is ScanState.ESCAPED:
        repaired += '\\"'
    elif state is ScanState.IN_STRING:
        repaired += '"'
    repaired += "".join(reversed(stack))

    try:
        parsed = json.loads(repaired, parse_constant=parse_constant)
    except (json.JSONDecodeError, ValueError, RecursionError):
        logger.warning("Could not repair truncated JSON object: %.80s", s)
        return fail_return

    if isinstance(parsed, dict):
        return repaired
    logger.warning("Could not repair truncated JSON into an object: %.80s", s)
    return fail_return
