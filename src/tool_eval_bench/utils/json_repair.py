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
_HIGH_SURROGATE_NIBBLES = frozenset("89abAB")
_LITERAL_DELIMITERS = frozenset(",:[{")
_TRUNCATED_LITERAL_END_CHARS = frozenset("trufalsn-+.eE")
_TRUNCATED_LITERAL_TOKEN_RE = re.compile(
    r"t(?:ru?)?"
    r"|f(?:a(?:ls?)?)?"
    r"|n(?:ul?)?"
    r"|-"
    r"|-?(?:0|[1-9]\d*)(?:\.|(?:\.\d+)?[eE][+-]?)"
)


def _strip_trailing_high_surrogates(text: str) -> str:
    """Drop trailing unescaped UTF-16 high-surrogate escapes (``\\uD800``–``\\uDBFF``)."""
    end = len(text)
    while end >= 6:
        idx = end - 6
        if (
            text[idx] != "\\"
            or text[idx + 1] != "u"
            or text[idx + 2] not in ("d", "D")
            or text[idx + 3] not in _HIGH_SURROGATE_NIBBLES
            or text[idx + 4] not in _HEX_DIGITS
            or text[idx + 5] not in _HEX_DIGITS
        ):
            break
        probe = idx - 1
        while probe >= 0 and text[probe] == "\\":
            probe -= 1
        if (idx - 1 - probe) % 2 != 0:
            break
        end = idx
    return text[:end]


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


def _find_trailing_string_start(text: str, end: int) -> int | None:
    """Return the opening quote offset of a complete trailing JSON string literal."""
    if end <= 0 or text[end - 1] != '"':
        return None
    idx = end - 2
    while idx >= 0:
        if text[idx] == '"':
            probe = idx - 1
            while probe >= 0 and text[probe] == "\\":
                probe -= 1
            if (idx - 1 - probe) % 2 == 0:
                return idx
            idx = probe
            continue
        idx -= 1
    return None


def _trim_truncated_tail(text: str, stack: list[str]) -> str:
    """Trim trailing commas, dangling keys/colons, and truncated literals."""
    end = len(text)
    in_object = bool(stack) and stack[-1] == "}"
    while True:
        while end > 0 and text[end - 1].isspace():
            end -= 1
        last = text[end - 1 : end]
        if last == ",":
            end -= 1
            continue
        if last in _TRUNCATED_LITERAL_END_CHARS:
            token_start = end - 1
            while token_start > 0 and not (
                text[token_start - 1].isspace() or text[token_start - 1] in _LITERAL_DELIMITERS
            ):
                token_start -= 1
            if token_start > 0 and _TRUNCATED_LITERAL_TOKEN_RE.fullmatch(text, token_start, end):
                end = token_start
                continue
        if in_object:
            if last == ":":
                key_end = end - 1
                while key_end > 0 and text[key_end - 1].isspace():
                    key_end -= 1
                key_start = _find_trailing_string_start(text, key_end)
                if key_start is not None:
                    end = key_start
                    continue
            elif last == '"':
                key_start = _find_trailing_string_start(text, end)
                if key_start is not None:
                    before_key = key_start
                    while before_key > 0 and text[before_key - 1].isspace():
                        before_key -= 1
                    if before_key > 0 and text[before_key - 1] in "{,":
                        end = before_key
                        continue
        break
    return text[:end]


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
