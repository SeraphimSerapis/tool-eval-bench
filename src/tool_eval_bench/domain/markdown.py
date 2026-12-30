"""Shared hardened Markdown sanitization and fencing helpers.

Used by both ``storage.reports`` and ``plugins`` so untrusted model outputs,
prompts, errors, labels, and tool names receive identical HTML escaping,
control/bidi character neutralization, dynamic backtick fencing, and multiline
blockquote prefixing across every report writer.
"""

from __future__ import annotations

import html
import re
import unicodedata


def safe_label_text(label: str) -> str:
    """Make control, format, and bidi characters visible without mutating metadata."""
    visible: list[str] = []
    for char in label:
        if char == "\n":
            visible.append(r"\n")
        elif char == "\r":
            visible.append(r"\r")
        elif char == "\t":
            visible.append(r"\t")
        elif unicodedata.category(char).startswith("C"):
            visible.append(f"\\u{ord(char):04x}")
        else:
            visible.append(char)
    return "".join(visible)


def safe_multiline_text(text: str) -> str:
    """Neutralize hostile control/bidi characters while preserving newlines and tabs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    visible: list[str] = []
    for char in normalized:
        if char in ("\n", "\t"):
            visible.append(char)
        elif unicodedata.category(char).startswith("C"):
            visible.append(f"\\u{ord(char):04x}")
        else:
            visible.append(char)
    return "".join(visible)


def truncate_inline_text(value: object, max_len: int | None = None) -> str:
    """Collapse line breaks to single spaces and optionally truncate with an ellipsis."""
    if value is None:
        return ""
    cleaned = re.sub(r"[\r\n]+", " ", str(value)).strip()
    if max_len is not None and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned


def safe_inline_text(value: object, max_len: int | None = None) -> str:
    """Collapse, truncate, and neutralize control chars for inline fenced-code text."""
    return safe_label_text(truncate_inline_text(value, max_len))


def markdown_label(label: str, *, table_cell: bool = False) -> str:
    """Render a label as inert inline HTML for Markdown reports."""
    visible = html.escape(safe_label_text(label), quote=False)
    if table_cell:
        visible = visible.replace("|", "&#124;")
    return f"<code>{visible}</code>"


def markdown_table_cell(value: object) -> str:
    """Render untrusted report text as one inert Markdown table cell."""
    text = safe_label_text(str(value))
    return html.escape(text, quote=False).replace("|", "&#124;").replace("\\n", "<br>")


def markdown_inline_cell(value: object, max_len: int | None = None) -> str:
    """Collapse newlines, truncate before escaping, and render an inert table cell."""
    return markdown_table_cell(truncate_inline_text(value, max_len))


def code_cell(value: object) -> str:
    """Render an identifier as a code span inside a Markdown table cell.

    GFM splits table cells on ``|`` even inside code spans, unless the pipe is
    written ``\\|``. Entities would show literally inside the code span.
    Values containing backticks use a longer backtick delimiter so an embedded
    backtick cannot close the code span early.
    """
    text = safe_label_text(str(value)).replace("|", "\\|")
    if "`" not in text:
        return f"`{text}`"
    longest = max(len(run) for run in re.findall(r"`+", text))
    fence = "`" * (longest + 1)
    if text.startswith("`") or text.endswith("`"):
        return f"{fence} {text} {fence}"
    return f"{fence}{text}{fence}"


def markdown_heading(value: object) -> str:
    """Render an untrusted heading label without allowing extra Markdown lines."""
    return html.escape(safe_label_text(str(value)), quote=False).replace("\\n", " ")


def markdown_blockquote(text: object) -> list[str]:
    """Render untrusted text as a Markdown blockquote with every line prefixed."""
    normalized = "" if text is None else str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return [">"]
    lines: list[str] = []
    for raw_line in normalized.split("\n"):
        escaped = html.escape(safe_label_text(raw_line), quote=False)
        lines.append(f"> {escaped}" if escaped else ">")
    return lines


def code_fence(content: str, *, language: str = "") -> list[str]:
    """Wrap *content* in a backtick fence longer than any backtick run inside it."""
    longest = max((len(match) for match in re.findall(r"`+", content)), default=0)
    fence = "`" * max(3, longest + 1)
    if not content:
        return [f"{fence}{language}", fence]
    return [f"{fence}{language}", content, fence]


def trace_block(raw_log: str) -> list[str]:
    """Return a Markdown fence long enough to preserve a complete raw trace."""
    return code_fence(raw_log or "(empty trace)", language="text")
