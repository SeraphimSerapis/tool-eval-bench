"""Best-effort repair of truncated JSON object strings."""

from __future__ import annotations

import json
import logging
import math
import re
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_TRUNCATED_LITERAL_RE = re.compile(
    r"(?<=[\s,:\[{])(?:"
    r"t(?:ru?)?"
    r"|f(?:a(?:ls?)?)?"
    r"|n(?:ul?)?"
    r"|-"
    r"|-?(?:0|[1-9]\d*)(?:\.|(?:\.\d+)?[eE][+-]?)"
    r")$"
)
_HIGH_SURROGATE_TAIL_RE = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}$")


def _strip_trailing_high_surrogates(text: str) -> str:
    """Drop trailing unescaped UTF-16 high-surrogate escapes (``\\uD800``–``\\uDBFF``)."""
    while (match := _HIGH_SURROGATE_TAIL_RE.search(text)) is not None:
        idx = match.start()
        backslashes = 0
        while idx - 1 - backslashes >= 0 and text[idx - 1 - backslashes] == "\\":
            backslashes += 1
        if backslashes % 2 != 0:
            break
        text = text[:idx]
    return text


class ScanState(Enum):
    """Quoted-string scanner state eliminating impossible escaped-outside combinations."""

    OUTSIDE = "outside"
    IN_STRING = "in_string"
    ESCAPED = "escaped"


def reject_non_finite_constant(token: str) -> Any:
    """Reject ``NaN``, ``Infinity``, and ``-Infinity`` JSON constants."""
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


_reject_non_finite_constant = reject_non_finite_constant


def parse_finite_float(token: str) -> float:
    """Parse a JSON float literal and reject values overflowing to ``±inf``."""
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float not allowed: {token}")
    return val


def parse_finite_json_object(raw: Any) -> dict[str, Any]:
    """Return *raw* as a finite JSON-serializable object, degrading to ``{}`` otherwise."""
    if isinstance(raw, dict):
        try:
            json.dumps(raw, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            return {}
        return raw
    try:
        parsed = json.loads(
            raw or "{}",
            parse_constant=reject_non_finite_constant,
            parse_float=parse_finite_float,
        )
    except (ValueError, TypeError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _strip_trailing_string(text: str) -> str | None:
    """Strip a complete trailing JSON string literal, handling escaped quotes."""
    if not text.endswith('"'):
        return None
    idx = len(text) - 2
    while idx >= 0:
        if text[idx] == '"':
            backslashes = 0
            probe = idx - 1
            while probe >= 0 and text[probe] == "\\":
                backslashes += 1
                probe -= 1
            if backslashes % 2 == 0:
                return text[:idx]
        idx -= 1
    return None


def _trim_truncated_tail(text: str, stack: list[str]) -> str:
    """Trim trailing commas, dangling keys/colons, and truncated literals."""
    trimmed = text
    in_object = bool(stack) and stack[-1] == "}"
    while True:
        stripped = trimmed.rstrip()
        if stripped != trimmed:
            trimmed = stripped
            continue
        if trimmed.endswith(","):
            trimmed = trimmed[:-1]
            continue
        literal = _TRUNCATED_LITERAL_RE.search(trimmed)
        if literal is not None:
            trimmed = trimmed[: literal.start()]
            continue
        if in_object:
            if trimmed.endswith(":"):
                without_key = _strip_trailing_string(trimmed[:-1].rstrip())
                if without_key is not None:
                    trimmed = without_key
                    continue
            elif trimmed.endswith('"'):
                without_key = _strip_trailing_string(trimmed)
                if without_key is not None and without_key.rstrip().endswith(("{", ",")):
                    trimmed = without_key
                    continue
        break
    return trimmed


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

    parse_constant = reject_non_finite_constant if reject_non_finite else None
    parse_float = parse_finite_float if reject_non_finite else None
    fail_return = s if fallback is None else fallback

    try:
        parsed = json.loads(s, parse_constant=parse_constant, parse_float=parse_float)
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
    unicode_escape_idx: int | None = None
    unicode_hex_left = 0
    for idx, char in enumerate(s):
        if state is ScanState.ESCAPED:
            if char == "u":
                unicode_escape_idx = idx - 1
                unicode_hex_left = 4
            state = ScanState.IN_STRING
            continue
        if state is ScanState.IN_STRING:
            if unicode_hex_left > 0:
                if char in _HEX_DIGITS:
                    unicode_hex_left -= 1
                    if unicode_hex_left == 0:
                        unicode_escape_idx = None
                    continue
                unicode_escape_idx = None
                unicode_hex_left = 0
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

    # Drop an incomplete trailing \uXXXX escape or unpaired high surrogate, or
    # close an unfinished escape before closing the string so a trailing
    # backslash does not escape the quote.
    if state is ScanState.ESCAPED:
        stripped = _strip_trailing_high_surrogates(repaired[:-1])
        repaired = stripped + '"' if stripped != repaired[:-1] else repaired + '\\"'
    elif state is ScanState.IN_STRING:
        if unicode_escape_idx is not None:
            repaired = repaired[:unicode_escape_idx]
        repaired = _strip_trailing_high_surrogates(repaired) + '"'

    closing = "".join(reversed(stack))
    candidate = repaired + closing
    try:
        parsed = json.loads(candidate, parse_constant=parse_constant, parse_float=parse_float)
    except RecursionError:
        logger.warning("Could not repair truncated JSON object: %.80s", s)
        return fail_return
    except (json.JSONDecodeError, ValueError):
        if not stack:
            logger.warning("Could not repair truncated JSON object: %.80s", s)
            return fail_return
        candidate = _trim_truncated_tail(repaired, stack) + closing
        if candidate == "{}":
            logger.warning("Could not repair truncated JSON object: %.80s", s)
            return fail_return
        try:
            parsed = json.loads(candidate, parse_constant=parse_constant, parse_float=parse_float)
        except (json.JSONDecodeError, ValueError, RecursionError):
            logger.warning("Could not repair truncated JSON object: %.80s", s)
            return fail_return

    if isinstance(parsed, dict):
        return candidate
    logger.warning("Could not repair truncated JSON into an object: %.80s", s)
    return fail_return
