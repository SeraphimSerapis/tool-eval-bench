"""Detect unparsed tool-call markup in assistant text and suggest server flags.

When an OpenAI-compatible server runs without its chat-template tool parser,
models still emit their native tool-call tokens or raw JSON call objects, but
those tokens arrive in ``message.content`` with ``tool_calls`` empty.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Any


class ParserFamily(StrEnum):
    """Canonical tool-call parser family identifiers."""

    HERMES_QWEN = "hermes/qwen"
    QWEN3_CODER = "qwen3_coder"
    MISTRAL = "mistral"
    LLAMA3 = "llama3"
    DEEPSEEK = "deepseek"
    GEMMA4 = "gemma4"
    RAW_JSON = "raw_json"


class ParserConsensusKind(StrEnum):
    """Outcome of reconciling parser-family evidence across diagnostic notes."""

    UNKNOWN = "unknown"
    SINGLE = "single"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class ParserConsensus:
    """Reconciled parser-family consensus across diagnostic notes."""

    kind: ParserConsensusKind
    family: ParserFamily | None = None
    families: tuple[ParserFamily, ...] = ()

    def __post_init__(self) -> None:
        if self.kind is ParserConsensusKind.SINGLE:
            if self.family is None:
                raise ValueError("ParserConsensus(SINGLE) requires a family")
            if self.families != (self.family,):
                raise ValueError("ParserConsensus(SINGLE) requires families == (family,)")
        elif self.kind is ParserConsensusKind.UNKNOWN:
            if self.family is not None or self.families:
                raise ValueError("ParserConsensus(UNKNOWN) forbids family and families")
        elif self.kind is ParserConsensusKind.AMBIGUOUS:
            if self.family is not None or len(self.families) < 2:
                raise ValueError(
                    "ParserConsensus(AMBIGUOUS) requires family=None and at least 2 families"
                )


_QWEN3_CODER_FUNCTION_RE = re.compile(r"<function=[A-Za-z_][A-Za-z0-9_.-]*[ \t\r\n]*>")
_GEMMA4_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_])call:[A-Za-z_][A-Za-z0-9_.-]*(?::[A-Za-z_][A-Za-z0-9_.-]*)?\{"
)
_FENCED_TOOL_CALL_RE = re.compile(r"```tool_calls?\b")
_JSON_OPEN_RE = re.compile(r"[\[{]")
_JSON_WS_RE = re.compile(r"[ \t\r\n]*+")
_JSON_STRING_RE = re.compile(r'"(?:[^"\\\x00-\x1f]++|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*+"')
_JSON_PRIMITIVE_RE = re.compile(r"true|false|null|-?(?:0|[1-9]\d*+)(?:\.\d++)?(?:[eE][+-]?\d++)?")


class _JsonExpect(IntEnum):
    OBJ_KEY_OR_END = 0
    OBJ_KEY = 1
    OBJ_COLON = 2
    OBJ_VALUE = 3
    OBJ_COMMA_OR_END = 4
    ARR_VALUE_OR_END = 5
    ARR_VALUE = 6
    ARR_COMMA_OR_END = 7


_PIPE_CONTROL_TOKEN_RE = re.compile(
    r"^(?:<\|[^\s<>]{1,64}\|>|<\|[^\s<>]{2,64}>|<[^\s<>]{2,64}\|>|<｜[^\s<>]{1,64}｜>)$"
)
_ANGLE_CONTROL_TOKEN_RE = re.compile(r"^</?[A-Za-z][A-Za-z0-9_.:-]{2,63}>$")
_BRACKET_CONTROL_TOKEN_RE = re.compile(r"^\[/?[A-Z][A-Z0-9_.:-]{2,63}\]$")

# Standard HTML/Markdown element names that should never be flagged as leaked
# chat-template control tokens even if a tokenizer marks them special.
_COMMON_HTML_TAGS: frozenset[str] = frozenset(
    {
        "article",
        "aside",
        "audio",
        "blockquote",
        "body",
        "button",
        "canvas",
        "code",
        "col",
        "colgroup",
        "del",
        "details",
        "dialog",
        "div",
        "figure",
        "figcaption",
        "footer",
        "form",
        "head",
        "header",
        "html",
        "iframe",
        "img",
        "input",
        "ins",
        "kbd",
        "label",
        "legend",
        "link",
        "main",
        "mark",
        "meta",
        "nav",
        "noscript",
        "option",
        "path",
        "pre",
        "script",
        "section",
        "select",
        "small",
        "source",
        "span",
        "strong",
        "style",
        "sub",
        "summary",
        "sup",
        "svg",
        "table",
        "tbody",
        "textarea",
        "tfoot",
        "thead",
        "title",
        "var",
        "video",
    }
)

_LITERAL_MARKERS: tuple[tuple[str, str, ParserFamily], ...] = (
    ("<|tool_calls_begin|>", "<|tool_calls_begin|>", ParserFamily.DEEPSEEK),
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁begin｜>", ParserFamily.DEEPSEEK),
    ("<|tool_call_begin|>", "<|tool_call_begin|>", ParserFamily.DEEPSEEK),
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁begin｜>", ParserFamily.DEEPSEEK),
    ("<|python_tag|>", "<|python_tag|>", ParserFamily.LLAMA3),
    ("[TOOL_CALLS]", "[TOOL_CALLS]", ParserFamily.MISTRAL),
    ("<|tool_call|>", "<|tool_call|>", ParserFamily.HERMES_QWEN),
    ("<|tool_call>", "<|tool_call>", ParserFamily.GEMMA4),
    ("<tool_call|>", "<tool_call|>", ParserFamily.GEMMA4),
    ("<channel|>", "<channel|>", ParserFamily.GEMMA4),
    ("<turn|>", "<turn|>", ParserFamily.GEMMA4),
)

# Built-in chat-template, turn, channel, and tool-call control tokens checked
# even when no local HuggingFace tokenizer.json is available.
BUILTIN_TEMPLATE_LEAK_TOKENS: frozenset[str] = frozenset(
    {
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|tool_call|>",
        "<|/tool_call|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|python_tag|>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|tool_declaration>",
        "<tool_declaration|>",
        "[INST]",
        "[/INST]",
        "[TOOL_CALLS]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "<|tool_calls_begin|>",
        "<|tool_calls_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_end|>",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁call▁end｜>",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
    }
)

PARSER_FLAG_BY_FAMILY: dict[ParserFamily, str] = {
    ParserFamily.HERMES_QWEN: "hermes",
    ParserFamily.QWEN3_CODER: "qwen3_coder",
    ParserFamily.MISTRAL: "mistral",
    ParserFamily.LLAMA3: "llama3_json",
    ParserFamily.DEEPSEEK: "deepseek_v3",
    ParserFamily.GEMMA4: "gemma4",
}


@dataclass(frozen=True)
class UnparsedToolCallMatch:
    """Raw tool-call markup or JSON call payload detected in assistant text."""

    marker: str
    parser_family: ParserFamily
    tool_name: str | None = None

    def display_marker(self, *, held_out: bool = False) -> str:
        """Return a marker safe for traces and reports, redacting held-out tool names."""
        if held_out:
            if self.parser_family == ParserFamily.RAW_JSON:
                return "raw JSON tool call"
            if self.tool_name is not None:
                return f"{self.parser_family} tool call"
        return self.marker


def unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects, including nested duplicate keys."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def advertised_tool_names(tools: Sequence[Mapping[str, Any]] | None) -> set[str]:
    """Extract advertised function names from a scenario's tool schema list."""
    if not tools:
        return set()
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        fn = tool.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name")
            if isinstance(name, str) and name:
                names.add(name)
                continue
        top_name = tool.get("name")
        if isinstance(top_name, str) and top_name:
            names.add(top_name)
    return names


def _looks_like_json_schema(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("type") == "object"
        and isinstance(value.get("properties"), Mapping)
    )


def _match_json_call_object(obj: Any, advertised_names: set[str]) -> str | None:
    if not isinstance(obj, Mapping):
        return None

    name = obj.get("name")
    if isinstance(name, str) and name in advertised_names:
        has_args = "arguments" in obj and isinstance(obj["arguments"], (Mapping, str, type(None)))
        has_params = (
            "parameters" in obj
            and isinstance(obj["parameters"], (Mapping, str, type(None)))
            and not _looks_like_json_schema(obj["parameters"])
        )
        is_fn_envelope = (
            obj.get("type") == "function"
            and "description" not in obj
            and not _looks_like_json_schema(obj.get("parameters"))
        )
        if has_args or has_params or is_fn_envelope:
            return name

    fn = obj.get("function")
    if isinstance(fn, Mapping):
        fn_name = fn.get("name")
        if isinstance(fn_name, str) and fn_name in advertised_names:
            has_fn_args = "arguments" in fn and isinstance(
                fn["arguments"], (Mapping, str, type(None))
            )
            has_fn_params = (
                "parameters" in fn
                and isinstance(fn["parameters"], (Mapping, str, type(None)))
                and not _looks_like_json_schema(fn["parameters"])
            )
            is_wrapped_fn = (
                obj.get("type") == "function"
                and "description" not in fn
                and not _looks_like_json_schema(fn.get("parameters"))
            )
            if has_fn_args or has_fn_params or is_wrapped_fn:
                return fn_name

    return None


def _match_json_tool_call_value(data: Any, advertised_names: set[str]) -> str | None:
    direct = _match_json_call_object(data, advertised_names)
    if direct is not None:
        return direct

    if isinstance(data, Mapping):
        single_tc = data.get("tool_call")
        if single_tc is not None:
            matched = _match_json_call_object(single_tc, advertised_names)
            if matched is not None:
                return matched
        tc_list = data.get("tool_calls")
        if isinstance(tc_list, list):
            for item in tc_list:
                matched = _match_json_call_object(item, advertised_names)
                if matched is not None:
                    return matched
        return None

    if isinstance(data, list):
        for item in data:
            matched = _match_json_call_object(item, advertised_names)
            if matched is not None:
                return matched

    return None


def _iter_json_spans(text: str) -> Iterable[tuple[int, int]]:
    """Yield disjoint RFC-8259 JSON object/array ``(start, end)`` spans in O(N) time."""
    n = len(text)
    pos = 0
    starts: list[int] = []
    states: list[_JsonExpect] = []
    pending_closed: list[tuple[int, int]] = []
    after_str_start: int | None = None

    while True:
        if not states:
            match = _JSON_OPEN_RE.search(text, pos)
            if match is None:
                break
            pos = match.start()
            after_str_start = None
            starts.append(pos)
            states.append(
                _JsonExpect.OBJ_KEY_OR_END if text[pos] == "{" else _JsonExpect.ARR_VALUE_OR_END
            )
            pos += 1
            continue

        ws = _JSON_WS_RE.match(text, pos)
        if ws is not None:
            pos = ws.end()
        if pos >= n:
            break

        state = states[-1]
        ch = text[pos]
        close_char = (
            "}"
            if state in (_JsonExpect.OBJ_KEY_OR_END, _JsonExpect.OBJ_COMMA_OR_END)
            else "]"
            if state in (_JsonExpect.ARR_VALUE_OR_END, _JsonExpect.ARR_COMMA_OR_END)
            else ""
        )
        if ch == close_char:
            after_str_start = None
            pos += 1
            span_start = starts.pop()
            states.pop()
            if not states:
                pending_closed.clear()
                yield (span_start, pos)
            else:
                while pending_closed and pending_closed[-1][0] >= span_start:
                    pending_closed.pop()
                pending_closed.append((span_start, pos))
            continue

        failed = False
        if state in (_JsonExpect.OBJ_KEY_OR_END, _JsonExpect.OBJ_KEY):
            if ch == '"':
                str_m = _JSON_STRING_RE.match(text, pos)
                if str_m is not None:
                    after_str_start = pos + 1
                    states[-1] = _JsonExpect.OBJ_COLON
                    pos = str_m.end()
                    continue
                after_str_start = pos + 1
            failed = True
        elif state is _JsonExpect.OBJ_COLON:
            if ch == ":":
                after_str_start = None
                states[-1] = _JsonExpect.OBJ_VALUE
                pos += 1
                continue
            failed = True
        elif state in (_JsonExpect.OBJ_COMMA_OR_END, _JsonExpect.ARR_COMMA_OR_END):
            if ch == ",":
                after_str_start = None
                states[-1] = (
                    _JsonExpect.OBJ_KEY
                    if state is _JsonExpect.OBJ_COMMA_OR_END
                    else _JsonExpect.ARR_VALUE
                )
                pos += 1
                continue
            failed = True
        else:
            next_parent = (
                _JsonExpect.OBJ_COMMA_OR_END
                if state is _JsonExpect.OBJ_VALUE
                else _JsonExpect.ARR_COMMA_OR_END
            )
            if ch == "{":
                after_str_start = None
                states[-1] = next_parent
                starts.append(pos)
                states.append(_JsonExpect.OBJ_KEY_OR_END)
                pos += 1
                continue
            if ch == "[":
                after_str_start = None
                states[-1] = next_parent
                starts.append(pos)
                states.append(_JsonExpect.ARR_VALUE_OR_END)
                pos += 1
                continue
            if ch == '"':
                str_m = _JSON_STRING_RE.match(text, pos)
                if str_m is not None:
                    after_str_start = pos + 1
                    states[-1] = next_parent
                    pos = str_m.end()
                    continue
                after_str_start = pos + 1
                failed = True
            else:
                prim_m = _JSON_PRIMITIVE_RE.match(text, pos)
                if prim_m is not None:
                    after_str_start = None
                    states[-1] = next_parent
                    pos = prim_m.end()
                    continue
                failed = True

        if failed:
            if pending_closed:
                yield from pending_closed
                pending_closed.clear()
            starts.clear()
            states.clear()
            if after_str_start is not None:
                pos = after_str_start
                after_str_start = None
            elif ch not in "{[":
                pos += 1

    if pending_closed:
        yield from pending_closed


def _detect_raw_json_call(text: str, advertised_names: set[str]) -> str | None:
    if not advertised_names:
        return None
    for start, end in _iter_json_spans(text):
        try:
            parsed = json.loads(text[start:end])
        except (json.JSONDecodeError, ValueError, RecursionError):
            continue
        matched = _match_json_tool_call_value(parsed, advertised_names)
        if matched is not None:
            return matched
    return None


# Fold ASCII A-Z only so every index in the folded string matches ``text`` 1:1
# (str.lower() expands characters like U+0130 'İ' -> 'i\u0307', shifting slices).
_ASCII_LOWER_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)


def strip_closed_think_blocks(text: str) -> str:
    """Remove closed <think>...</think> blocks in one linear pass.

    Intentionally kept separate from ``parse_thinking``: unclosed ``<think>``
    blocks must remain intact so stray reasoning tags are still caught as leaks,
    and ASCII-only lowercasing preserves 1:1 slice indices across expanding
    Unicode characters such as ``İ``.
    """
    lower = text.translate(_ASCII_LOWER_TABLE)
    if "</think>" not in lower:
        return text
    out: list[str] = []
    cursor = 0
    search_from = 0
    text_len = len(text)
    while search_from < text_len:
        open_idx = lower.find("<think", search_from)
        if open_idx == -1:
            break
        after = open_idx + 6
        if after >= text_len:
            break
        next_ch = text[after]
        if next_ch == ">":
            tag_end = after + 1
        elif next_ch.isspace():
            gt = text.find(">", after + 1)
            if gt == -1:
                break
            tag_end = gt + 1
        else:
            search_from = after
            continue
        close_idx = lower.find("</think>", tag_end)
        if close_idx == -1:
            break
        out.append(text[cursor:open_idx])
        cursor = close_idx + 8
        search_from = cursor
    if cursor == 0:
        return text
    out.append(text[cursor:])
    return "".join(out)


def is_control_special_token(token: str) -> bool:
    """Return whether *token* matches chat-template/control delimiter syntax.

    Accepts angle-delimited pipe tokens (``<|...|>``, ``<|...>``, ``<...|>``,
    and fullwidth ``<｜...｜>``), non-HTML angle tokens of length >= 5
    (such as ``<start_of_turn>``, ``<end_of_turn>``, ``<eos>``), and uppercase
    bracketed control tokens of length >= 5 (such as ``[INST]``, ``[/INST]``,
    ``[TOOL_CALLS]``). Plain words, single characters, short fragments
    (length < 4), and standard HTML/Markdown tags are rejected to avoid
    false positives in normal assistant prose.
    """
    if len(token) < 4 or any(ch.isspace() for ch in token):
        return False
    if _PIPE_CONTROL_TOKEN_RE.fullmatch(token):
        return True
    if _BRACKET_CONTROL_TOKEN_RE.fullmatch(token):
        return True
    if _ANGLE_CONTROL_TOKEN_RE.fullmatch(token):
        tag = token.lstrip("</").rstrip(">").lower()
        return tag not in _COMMON_HTML_TAGS
    return False


def detect_special_token_leak(
    content: str | None,
    special_tokens: Iterable[str],
    *,
    strip_think: bool = True,
) -> list[str]:
    """Return sorted unique control/special tokens leaked into assistant content.

    Closed ``<think>...</think>`` blocks are stripped before scanning so normal
    inline reasoning tags are not misclassified as template leaks, while stray
    unclosed reasoning tags or leaked turn/channel/tool delimiters are caught.
    """
    if not content:
        return []
    cleaned = strip_closed_think_blocks(content) if strip_think else content
    if not cleaned:
        return []
    eligible = sorted(
        {
            token
            for token in special_tokens
            if isinstance(token, str) and is_control_special_token(token)
        }
    )
    return [token for token in eligible if token in cleaned]


def _has_tool_tag(
    text: str,
    open_tag: str,
    close_tag: str,
    *,
    allow_nested_tool_call: bool = False,
) -> bool:
    """Check for a closed tool-call XML block or an unclosed tag before payload start."""
    first_open = text.find(open_tag)
    if first_open == -1:
        return False
    open_len = len(open_tag)
    if text.find(close_tag, first_open + open_len) != -1:
        return True
    n = len(text)
    prefixes: tuple[str, ...] = (
        ("{", "[", "<function=", "<tool_call>", "<tool_call ")
        if allow_nested_tool_call
        else ("{", "[", "<function=")
    )
    idx = first_open
    while idx != -1:
        pos = idx + open_len
        while pos < n and text[pos].isspace():
            pos += 1
        if text.startswith(prefixes, pos):
            return True
        idx = text.find(open_tag, idx + open_len)
    return False


def _detect_parser_marker_cleaned(cleaned: str) -> UnparsedToolCallMatch | None:
    if not cleaned.strip():
        return None

    for needle, marker, family in _LITERAL_MARKERS:
        if needle in cleaned:
            return UnparsedToolCallMatch(marker=marker, parser_family=family)

    if _QWEN3_CODER_FUNCTION_RE.search(cleaned):
        return UnparsedToolCallMatch(
            marker="<function=...>", parser_family=ParserFamily.QWEN3_CODER
        )

    if _GEMMA4_CALL_RE.search(cleaned):
        return UnparsedToolCallMatch(marker="call:<name>{...}", parser_family=ParserFamily.GEMMA4)

    if _FENCED_TOOL_CALL_RE.search(cleaned):
        return UnparsedToolCallMatch(marker="```tool_call", parser_family=ParserFamily.HERMES_QWEN)

    if _has_tool_tag(cleaned, "<tool_call>", "</tool_call>"):
        return UnparsedToolCallMatch(marker="<tool_call>", parser_family=ParserFamily.HERMES_QWEN)

    if _has_tool_tag(cleaned, "<tool_calls>", "</tool_calls>", allow_nested_tool_call=True):
        return UnparsedToolCallMatch(marker="<tool_calls>", parser_family=ParserFamily.HERMES_QWEN)

    return None


def detect_parser_marker(
    content: str | None,
    *,
    strip_think: bool = True,
) -> UnparsedToolCallMatch | None:
    """Detect native tool-call or channel parser markers regardless of advertised tools."""
    if not content:
        return None
    cleaned = strip_closed_think_blocks(content) if strip_think else content
    return _detect_parser_marker_cleaned(cleaned)


def detect_unparsed_tool_call(
    content: str | None,
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    strip_think: bool = True,
) -> UnparsedToolCallMatch | None:
    """Detect raw tool-call markup or JSON tool-call envelopes leaked into content."""
    if not content or not tools:
        return None
    cleaned = strip_closed_think_blocks(content) if strip_think else content
    if not cleaned.strip():
        return None

    marker_match = _detect_parser_marker_cleaned(cleaned)
    if marker_match is not None:
        return marker_match

    advertised = advertised_tool_names(tools)
    matched_tool = _detect_raw_json_call(cleaned, advertised)
    if matched_tool is not None:
        return UnparsedToolCallMatch(
            marker=f'raw JSON call to "{matched_tool}"',
            parser_family=ParserFamily.RAW_JSON,
            tool_name=matched_tool,
        )

    return None


def infer_parser_family_from_text(text: str | None) -> ParserFamily | None:
    """Recover the parser family from a stored diagnostic note when unambiguous."""
    if not text:
        return None
    for needle, _, family in _LITERAL_MARKERS:
        if needle in text:
            return family
    if "<function=...>" in text:
        return ParserFamily.QWEN3_CODER
    if "call:<name>{...}" in text or _GEMMA4_CALL_RE.search(text):
        return ParserFamily.GEMMA4
    if "```tool_call" in text or "<tool_call>" in text or "<tool_calls>" in text:
        return ParserFamily.HERMES_QWEN
    if 'raw JSON call to "' in text or "raw JSON tool call" in text:
        return ParserFamily.RAW_JSON
    return None


def resolve_parser_consensus(notes: Sequence[str | None]) -> ParserConsensus:
    """Reconcile parser-family evidence across diagnostic notes."""
    specific: set[ParserFamily] = set()
    saw_raw_json = False
    for note in notes:
        family = infer_parser_family_from_text(note)
        if family is None:
            continue
        if family is ParserFamily.RAW_JSON:
            saw_raw_json = True
        else:
            specific.add(family)
    if len(specific) == 1:
        sole = next(iter(specific))
        return ParserConsensus(kind=ParserConsensusKind.SINGLE, family=sole, families=(sole,))
    if len(specific) > 1:
        return ParserConsensus(
            kind=ParserConsensusKind.AMBIGUOUS,
            family=None,
            families=tuple(sorted(specific, key=lambda fam: fam.value)),
        )
    if saw_raw_json:
        return ParserConsensus(
            kind=ParserConsensusKind.SINGLE,
            family=ParserFamily.RAW_JSON,
            families=(ParserFamily.RAW_JSON,),
        )
    return ParserConsensus(kind=ParserConsensusKind.UNKNOWN)


def dominant_parser_family(notes: Sequence[str | None]) -> ParserFamily | None:
    """Return a single parser family when observed diagnostics agree on one."""
    return resolve_parser_consensus(notes).family


def format_tool_parser_advice(
    backend: str | None = None,
    engine_name: str | None = None,
    parser_family: str | None = None,
) -> str:
    """Format concrete server-flag guidance for enabling tool-call parsing."""
    suggested = "<parser>"
    if parser_family:
        try:
            suggested = PARSER_FLAG_BY_FAMILY.get(ParserFamily(parser_family), "<parser>")
        except ValueError:
            suggested = "<parser>"
    tokens = {
        (backend or "").strip().lower(),
        (engine_name or "").strip().lower(),
    }
    if "vllm" in tokens:
        return (
            "Enable server-side tool parsing on vLLM with "
            f"--enable-auto-tool-choice --tool-call-parser {suggested}."
        )
    if "sglang" in tokens:
        return f"Enable server-side tool parsing on SGLang with --tool-call-parser {suggested}."
    if tokens & {"llamacpp", "llama.cpp", "llama_cpp"}:
        return "Enable chat-template tool parsing on llama.cpp with --jinja."
    return (
        "Enable server-side tool parsing, such as "
        f"--enable-auto-tool-choice --tool-call-parser {suggested} on vLLM, "
        f"--tool-call-parser {suggested} on SGLang, or --jinja on llama.cpp."
    )
