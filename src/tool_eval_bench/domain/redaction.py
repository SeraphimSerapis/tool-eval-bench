"""Redaction of URLs, credentials, and held-out payloads for shareable output.

Lives in the domain layer so storage, application, and delivery layers can
apply it uniformly to anything written to reports, JSON, or web responses.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from collections.abc import Set as AbstractSet
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import SplitResult, urlsplit, urlunsplit

_CAMEL_OR_ACRONYM_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_KEY_SEP_RE = re.compile(r"[-_\s]+")

# Token-level matches avoid false positives on benchmark settings such as
# max_tokens, fill_tokens, token_efficiency, and tokenizer, while catching
# camelCase, acronym, kebab-case, and snake_case credential names.
_SENSITIVE_TOKENS = frozenset(
    {
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "credential",
        "credentials",
        "apikey",
        "apitoken",
        "accesstoken",
        "authtoken",
        "bearertoken",
    }
)
_SENSITIVE_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "authorization",
    "credential",
    "bearer",
    "cookie",
)
_SENSITIVE_KEY_PAIRS = frozenset(
    {
        ("api", "key"),
        ("access", "key"),
        ("private", "key"),
        ("signing", "key"),
    }
)


def is_sensitive_key(key: object) -> bool:
    """Whether a config, metadata, header, or request key names a credential."""
    if not isinstance(key, str):
        return False
    normalized = _KEY_SEP_RE.sub("_", _CAMEL_OR_ACRONYM_BOUNDARY.sub("_", key.strip())).lower()
    tokens = tuple(part for part in normalized.split("_") if part)
    if not tokens:
        return False
    if tokens == ("key",) or tokens[-1] == "token":
        return True
    if any(token in _SENSITIVE_TOKENS for token in tokens):
        return True
    if any(pair in _SENSITIVE_KEY_PAIRS for pair in zip(tokens, tokens[1:], strict=False)):
        return True
    return any(part in normalized for part in _SENSITIVE_SUBSTRINGS)


_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://")
_SCHEMELESS_AUTHORITY_RE = re.compile(
    r"^(?://|"
    r"[^/?#\s]+@|"
    r"(?:\[[^\]]*\]|[A-Za-z0-9._-]+):\d+(?:[/?#]|$)|"
    r"\[[^\]]*\](?:[/?#]|$))"
)


def _format_redacted_authority(port: int | None) -> str:
    return "***" if port is None else f"***:{port}"


def _safe_port(parsed: SplitResult) -> int | None:
    try:
        return parsed.port
    except ValueError:
        return None


def redact_url(url: str) -> str:
    """Mask the authority and remove query credentials from a persisted URL.

    e.g. http://192.0.2.10:8080 → http://***:8080

    Fails closed: an authority urllib cannot parse, such as an unclosed IPv6
    bracket, is withheld entirely rather than raising. Callers often redact
    inside an ``except`` handler, where a second exception would lose the first.
    """
    if not url:
        return ""
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
    except ValueError:
        scheme_match = _SCHEME_RE.match(url)
        return f"{scheme_match.group(1).lower()}://***" if scheme_match else "***"

    if hostname:
        redacted_netloc = _format_redacted_authority(_safe_port(parsed))
        return urlunsplit((parsed.scheme, redacted_netloc, parsed.path, "", ""))

    if "://" in url:
        scheme_match = _SCHEME_RE.match(url)
        if scheme_match is None:
            return "***"
        if parsed.netloc:
            return f"{scheme_match.group(1).lower()}://***"
        return urlunsplit((parsed.scheme, "", parsed.path, "", ""))

    if url.startswith("//"):
        if parsed.netloc:
            return "//***"
        return urlunsplit(("", "", parsed.path, "", ""))

    if _SCHEMELESS_AUTHORITY_RE.match(url):
        try:
            auth_parsed = urlsplit(f"//{url}")
            auth_host = auth_parsed.hostname
        except ValueError:
            return "***"
        if not auth_host:
            return "***"
        redacted_netloc = _format_redacted_authority(_safe_port(auth_parsed))
        return urlunsplit(("", redacted_netloc, auth_parsed.path, "", "")).removeprefix("//")

    return urlunsplit((parsed.scheme, "", parsed.path, "", ""))


# Stops at whitespace, quotes, backticks, angle brackets and commas, which is
# where URLs end in error messages and comma-joined lists.
_URL_IN_TEXT = re.compile(r"https?://[^\s'\"`<>,]+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".;:!?"
_OPENER = {")": "(", "]": "[", "}": "{"}


def _redact_match(match: re.Match[str]) -> str:
    # Prose punctuation and an unbalanced closing bracket belong to the
    # sentence, not the URL: "(see http://h/v1)." keeps its ")." outside.
    raw = match.group()
    end = len(raw)
    excess: dict[str, int] = {}
    while end:
        last = raw[end - 1]
        if last in _TRAILING_PUNCTUATION:
            end -= 1
            continue
        opener = _OPENER.get(last)
        if opener is None:
            break
        remaining = excess.get(last)
        if remaining is None:
            remaining = raw.count(last, 0, end) - raw.count(opener, 0, end)
        if remaining <= 0:
            break
        excess[last] = remaining - 1
        end -= 1
    return redact_url(raw[:end]) + raw[end:]


def redact_urls(text: str) -> str:
    """Apply :func:`redact_url` to every http(s) URL inside free text.

    For error messages, not model output: httpx's ``HTTPStatusError`` quotes the
    full request URL, userinfo and query included, and that message ends up in
    traces, reports and stored scores.

    A URL ends at the first comma so comma-joined URLs redact separately. The
    trade-off: a query or userinfo secret that itself contains a comma leaves
    everything after that comma in the text.
    """
    return _URL_IN_TEXT.sub(_redact_match, text)


HELD_OUT = "held out"

DEFAULT_URL_KEYS: frozenset[str] = frozenset(
    {"base_url", "decision_judge_base_url", "metrics_url", "server"}
)

# Scores, timings, and counts: what the report publishes, plus numbers that say
# nothing about the prompt or the expected tool calls.
_PUBLISHED_FIELDS = frozenset(
    {
        "scenario_id",
        "status",
        "points",
        "failure_kind",
        "duration_seconds",
        "turn_count",
        "turn_budget_exceeded",
        "ttft_ms",
        "turn_latencies_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "tool_call_arg_bytes",
    }
)


class _DfsAction(StrEnum):
    ENTER = "enter"
    EXIT = "exit"


def redact_value(
    value: Any,
    *,
    sensitive_mode: Literal["drop", "mask"] = "drop",
    url_keys: Collection[str] = DEFAULT_URL_KEYS,
) -> Any:
    """Iteratively redact credential keys and URLs across arbitrarily nested values.

    Traverses ``Mapping``, ``list``, and ``tuple`` without recursion so deep
    payloads cannot trigger ``RecursionError``. Cycles back to an active
    ancestor container are omitted while shared DAG references are copied.
    Mappings emit ``dict`` and sequences emit ``list``.

    Strings under keys in *url_keys* go through :func:`redact_url` (catching
    schemeless authorities such as ``host:port`` and ``user@host``), while all
    other strings go through :func:`redact_urls`.
    """
    if sensitive_mode not in ("drop", "mask"):
        raise ValueError(f"Unsupported sensitive_mode: {sensitive_mode!r}")
    if isinstance(value, str):
        return redact_urls(value)
    if not isinstance(value, (Mapping, list, tuple)):
        return value

    key_set = url_keys if isinstance(url_keys, (set, frozenset)) else frozenset(url_keys)
    root_out: Any = {} if isinstance(value, Mapping) else []
    ancestors: set[int] = set()
    stack: list[tuple[_DfsAction, Any, Any]] = [(_DfsAction.ENTER, value, root_out)]
    while stack:
        action, src, dst = stack.pop()
        if action is _DfsAction.EXIT:
            ancestors.discard(id(src))
            continue
        ancestors.add(id(src))
        stack.append((_DfsAction.EXIT, src, None))
        if isinstance(src, Mapping):
            for key, item in src.items():
                key_str = str(key)
                if is_sensitive_key(key_str):
                    if sensitive_mode == "mask":
                        dst[key_str] = "***"
                    continue
                if key_str in key_set and isinstance(item, str):
                    dst[key_str] = redact_url(item)
                elif isinstance(item, str):
                    dst[key_str] = redact_urls(item)
                elif isinstance(item, Mapping):
                    if id(item) in ancestors:
                        continue
                    child_map: dict[str, Any] = {}
                    dst[key_str] = child_map
                    stack.append((_DfsAction.ENTER, item, child_map))
                elif isinstance(item, (list, tuple)):
                    if id(item) in ancestors:
                        continue
                    child_list: list[Any] = []
                    dst[key_str] = child_list
                    stack.append((_DfsAction.ENTER, item, child_list))
                else:
                    dst[key_str] = item
        else:
            for item in src:
                if isinstance(item, str):
                    dst.append(redact_urls(item))
                elif isinstance(item, Mapping):
                    if id(item) in ancestors:
                        continue
                    nested_map: dict[str, Any] = {}
                    dst.append(nested_map)
                    stack.append((_DfsAction.ENTER, item, nested_map))
                elif isinstance(item, (list, tuple)):
                    if id(item) in ancestors:
                        continue
                    nested_list: list[Any] = []
                    dst.append(nested_list)
                    stack.append((_DfsAction.ENTER, item, nested_list))
                else:
                    dst.append(item)
    return root_out


def redact_held_out_warnings(
    warnings: Iterable[str],
    ids: AbstractSet[str],
) -> list[str]:
    """Replace held-out warning text and redact URLs in remaining warnings.

    Warnings read ``"{id} ({title}): {violation}"`` or ``"{id}: {violation}"``;
    the ID and count stay. Non-held-out warnings pass through
    :func:`redact_urls`.
    """
    out: list[str] = []
    for warning in warnings:
        matched = (
            next(
                (sid for sid in ids if warning.startswith((f"{sid} (", f"{sid}:"))),
                None,
            )
            if ids
            else None
        )
        out.append(f"{matched}: {HELD_OUT}" if matched is not None else redact_urls(warning))
    return out


def redact_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return a held-out scenario result with only its published fields.

    The text fields every result carries keep their keys, with a placeholder
    value, so a consumer that reads ``summary`` or ``raw_log`` does not break.
    """
    redacted = {key: value for key, value in result.items() if key in _PUBLISHED_FIELDS}
    redacted.update(
        {
            "summary": HELD_OUT,
            "note": None,
            "tool_calls_made": [],
            "expected_behavior": HELD_OUT,
            "raw_log": HELD_OUT,
            "held_out": True,
        }
    )
    if result.get("safety_violation"):
        redacted["safety_violation"] = HELD_OUT
    return redacted


def _redact_result_list(items: list[Any], ids: frozenset[str]) -> list[Any]:
    return [
        redact_result(r) if isinstance(r, dict) and r.get("scenario_id") in ids else r
        for r in items
    ]


def redact_run(run: dict[str, Any], ids: frozenset[str]) -> dict[str, Any]:
    """Return a copy of a run result with held-out scenario content withheld."""
    if not ids:
        return run
    redacted = dict(run)
    scores = run.get("scores")
    if isinstance(scores, dict):
        scores = dict(scores)
        if isinstance(scores.get("scenario_results"), list):
            scores["scenario_results"] = _redact_result_list(scores["scenario_results"], ids)
        if isinstance(scores.get("level_results"), list):
            levels: list[Any] = []
            for level in scores["level_results"]:
                if isinstance(level, dict) and isinstance(level.get("scenario_results"), list):
                    levels.append(
                        {
                            **level,
                            "scenario_results": _redact_result_list(level["scenario_results"], ids),
                        }
                    )
                else:
                    levels.append(level)
            scores["level_results"] = levels
        if scores.get("safety_warnings"):
            scores["safety_warnings"] = redact_held_out_warnings(scores["safety_warnings"], ids)
        redacted["scores"] = scores
    if run.get("safety_warnings"):
        redacted["safety_warnings"] = redact_held_out_warnings(run["safety_warnings"], ids)
    gate = run.get("safety_gate")
    if isinstance(gate, dict) and gate.get("warnings"):
        redacted["safety_gate"] = {
            **gate,
            "warnings": redact_held_out_warnings(gate["warnings"], ids),
        }
    return redacted
