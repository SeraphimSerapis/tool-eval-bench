"""Shared linear-time LaTeX ``\\boxed{...}`` and wrapper-unwrapping helpers for plugins."""

from __future__ import annotations

import re

# Single-argument LaTeX text, font, and operator wrappers that style an answer
# without changing its value. Multi-argument commands such as ``\textcolor`` or
# math semantics such as ``\overline`` are deliberately excluded.
LATEX_FONT_COMMANDS: tuple[str, ...] = (
    "text",
    "textrm",
    "textsf",
    "texttt",
    "textbf",
    "textit",
    "textnormal",
    "textup",
    "mathrm",
    "mathbf",
    "mathsf",
    "mathtt",
    "mathit",
    "mathnormal",
    "boldsymbol",
    "bm",
    "operatorname",
    "mbox",
    "emph",
)

_FONT_CMD_ALT = "|".join(LATEX_FONT_COMMANDS)
LATEX_FONT_CMD_RE_STR = rf"\\(?:{_FONT_CMD_ALT})"

# Zero-argument LaTeX spacing, delimiter-sizing, math-style, and legacy font
# switches that carry no answer content. Control words end before any non-ASCII
# letter (TeX control-word lexing), so ``\displaystyle42`` and ``{\bf42}`` match.
LATEX_SPACE_RE = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|scriptstyle|scriptscriptstyle"
    r"|qquad|quad|bfseries|rmfamily|sffamily|ttfamily|itshape|normalfont"
    r"|rm|bf|it|sf|tt)(?![A-Za-z])"
    r"|\\[,;:! ]|~"
)

_BOXED_TOKEN_RE = re.compile(r"\\boxed[ \t]*\{|\{|\}")
_FONT_WRAPPER_TOKEN_RE = re.compile(rf"\\(?:{_FONT_CMD_ALT})[ \t]*\{{|\{{|\}}")
_BOXED_AND_FONT_WRAPPER_TOKEN_RE = re.compile(rf"\\(?:boxed|{_FONT_CMD_ALT})[ \t]*\{{|\{{|\}}")

_MATH_DELIMITERS: tuple[tuple[str, str], ...] = (
    (r"\(", r"\)"),
    (r"\[", r"\]"),
    ("$$", "$$"),
    ("$", "$"),
)


def iter_boxed(text: str) -> list[str]:
    """Extract outermost balanced ``\\boxed{...}`` bodies in linear time, skipping unclosed braces."""
    if r"\boxed" not in text:
        return []
    stack: list[tuple[bool, int]] = []
    closed_spans: list[tuple[int, int]] = []
    for match in _BOXED_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok.startswith(r"\boxed"):
            stack.append((True, match.end()))
        elif tok == "{":
            if stack:
                stack.append((False, match.end()))
        elif stack:
            is_boxed, body_start = stack.pop()
            if is_boxed:
                closed_spans.append((body_start, match.start()))
    if not closed_spans:
        return []
    # Keep only outermost closed \boxed{...} spans in left-to-right order so
    # nested \boxed{\boxed{42}} yields the outer body (matching recursive brace
    # matching) while an unclosed outer \boxed{... \boxed{42} still yields "42".
    closed_spans.sort(key=lambda span: (span[0], -span[1]))
    results: list[str] = []
    max_end = -1
    for start, end in closed_spans:
        if start >= max_end:
            results.append(text[start:end])
            max_end = end
    return results


def _preceded_by_latex_command(text: str, pos: int) -> bool:
    """Return True when ``text[:pos]`` ends with a LaTeX control word such as ``\\quad``."""
    idx = pos
    while idx > 0 and text[idx - 1].isascii() and text[idx - 1].isalpha():
        idx -= 1
    return idx < pos and idx > 0 and text[idx - 1] == "\\"


def unwrap_latex_wrappers(text: str, *, include_boxed: bool = False) -> str:
    """Strip balanced LaTeX font/text wrappers (and optionally ``\\boxed``) in one linear pass."""
    if "\\" not in text or "{" not in text:
        return text
    pattern = _BOXED_AND_FONT_WRAPPER_TOKEN_RE if include_boxed else _FONT_WRAPPER_TOKEN_RE
    stack: list[tuple[bool, int, int]] = []
    edits: list[tuple[int, int, str]] = []
    for match in pattern.finditer(text):
        tok = match.group(0)
        if tok == "{":
            if stack:
                stack.append((False, match.start(), match.end()))
        elif tok == "}":
            if stack:
                is_wrapper, open_start, open_end = stack.pop()
                if is_wrapper:
                    need_space = _preceded_by_latex_command(text, open_start)
                    edits.append((open_start, open_end, " " if need_space else ""))
                    edits.append((match.start(), match.end(), ""))
        else:
            stack.append((True, match.start(), match.end()))
    if not edits:
        return text
    edits.sort(key=lambda item: item[0])
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        out.append(text[cursor:start])
        if replacement:
            out.append(replacement)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _strip_outer_delimited(text: str, *, boxed: bool) -> str:
    """Peel balanced whole-string ``{...}`` or ``\\boxed{...}`` layers in one linear pass."""
    cleaned = text.strip()
    n = len(cleaned)
    prefix_ends: list[int] = []
    pos = 0
    while pos < n:
        if boxed:
            if not cleaned.startswith(r"\boxed", pos):
                break
            probe = pos + 6
            while probe < n and cleaned[probe] in " \t":
                probe += 1
            if probe >= n or cleaned[probe] != "{":
                break
            pos = probe + 1
        else:
            if cleaned[pos] != "{":
                break
            pos += 1
        prefix_ends.append(pos)
        while pos < n and cleaned[pos].isspace():
            pos += 1
    if not prefix_ends:
        return cleaned
    suffix_starts: list[int] = []
    end = n
    while end > pos:
        probe = end
        while probe > pos and cleaned[probe - 1].isspace():
            probe -= 1
        if probe <= pos or cleaned[probe - 1] != "}":
            break
        suffix_starts.append(probe - 1)
        end = probe - 1
    k = min(len(prefix_ends), len(suffix_starts))
    if k == 0:
        return cleaned
    depth = k
    min_depth = k
    for ch in cleaned[prefix_ends[k - 1] : suffix_starts[k - 1]]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < min_depth:
                min_depth = depth
    if depth != k or min_depth <= 0:
        return cleaned
    return cleaned[prefix_ends[min_depth - 1] : suffix_starts[min_depth - 1]].strip()


def strip_outer_braces(text: str) -> str:
    """Peel balanced whole-string ``{...}`` grouping layers in one linear pass."""
    return _strip_outer_delimited(text, boxed=False)


def strip_outer_boxed(text: str) -> str:
    """Peel balanced whole-string ``\\boxed{...}`` wrapper layers in one linear pass."""
    return _strip_outer_delimited(text, boxed=True)


def strip_matching_math_delimiters(text: str) -> str:
    """Strip one outer layer of matching math delimiters (``\\(\\)``, ``\\[\\]``, ``$$``, ``$``)."""
    cleaned = text.strip()
    for opener, closer in _MATH_DELIMITERS:
        if (
            len(cleaned) >= len(opener) + len(closer)
            and cleaned.startswith(opener)
            and cleaned.endswith(closer)
        ):
            return cleaned[len(opener) : -len(closer)].strip()
    return cleaned


def unwrap_boxed_body(raw_body: str) -> str:
    """Normalize a balanced ``\\boxed{...}`` body in linear time.

    Strips nested ``\\boxed{...}`` and LaTeX font/text wrappers, collapses LaTeX
    spacing/style switches, peels balanced whole-string ``{...}`` grouping layers,
    removes one matching pair of math delimiters, and peels any newly exposed
    whole-string ``{...}`` layers.
    """
    cleaned = unwrap_latex_wrappers(raw_body, include_boxed=True)
    cleaned = LATEX_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = strip_outer_braces(cleaned)
    cleaned = strip_matching_math_delimiters(cleaned)
    return strip_outer_braces(cleaned)
