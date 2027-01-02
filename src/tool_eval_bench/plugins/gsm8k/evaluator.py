"""GSM8K answer evaluator — extract and compare numeric answers.

Handles multiple answer-extraction strategies:
1. Standard ``#### N`` marker (used by models that follow GSM8K format)
2. LaTeX ``\\boxed{N}``, "The answer is N", then the last standalone number (fallbacks)
3. Normalises commas, LaTeX digit grouping, dollar signs, percent signs, units, and whitespace
4. Reads a fraction given as the answer as its value
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from tool_eval_bench.domain.plugin import strip_thinking
from tool_eval_bench.plugins._latex import (
    LATEX_SPACE_RE as _LATEX_SPACE_RE,
)
from tool_eval_bench.plugins._latex import (
    iter_boxed as _iter_boxed,
)
from tool_eval_bench.plugins._latex import (
    strip_matching_math_delimiters as _strip_matching_math_delimiters,
)
from tool_eval_bench.plugins._latex import (
    strip_outer_boxed as _strip_outer_boxed,
)
from tool_eval_bench.plugins._latex import (
    strip_outer_braces as _strip_outer_braces,
)
from tool_eval_bench.plugins._latex import (
    unwrap_boxed_body as _unwrap_boxed_body,
)
from tool_eval_bench.plugins._latex import (
    unwrap_latex_wrappers as _unwrap_latex_font_commands,
)

# One whole number.  The trailing lookahead stops a backtrack from shortening
# "25" to "2" when a later rule rejects what follows, and the minus sign must
# touch the digits (or currency symbol) so a markdown bullet ("- 18") is not
# read as a sign.  A trailing "%" or unit is left in place and simply not part
# of the number.
_CURRENCY = r"[$€£¥]"
_SIGN_CURRENCY = rf"(?:[+-]?{_CURRENCY}?|{_CURRENCY}[+-])"
_NONEMPTY_SIGN_CURRENCY = rf"(?:[+-]{_CURRENCY}?|{_CURRENCY}[+-]?)"
_NONEMPTY_PREFIX_RE = re.compile(rf"^({_NONEMPTY_SIGN_CURRENCY})\s+([+-])?")
_SCI_EXP_PART = r"(?:[eE][+-]?\d+(?![A-Za-z]))"
_NUMBER = (
    rf"{_SIGN_CURRENCY}"
    r"(?:(?:\d{1,3}(?:[ \t]++\d{3}(?!\d|[ \t]*+/[ \t]*+\d))++|\d[\d,]*+)(?:\.\d+)?|\.\d+)"
    rf"{_SCI_EXP_PART}?(?![\d.,]*\d|[ \t]*\\[cdt]?frac(?:\{{|[ \t]*\d))"
)
_SCI_OP = r"(?:\\(?:times|cdot)(?![A-Za-z])|×|\*(?!\*))"
_SCI_POW10 = rf"{_SCI_OP}[ \t]*10\^(?:\{{\s*([+-]?\d+)\s*\}}|([+-]?\d+))"
_LATEX_SCI_TOKEN = rf"(?:{_NUMBER}[ \t]*{_SCI_OP}[ \t]*10\^(?:\{{\s*[+-]?\d+\s*\}}|[+-]?\d+)|{_SIGN_CURRENCY}10\^(?:\{{\s*[+-]?\d+\s*\}}|[+-]?\d+))"
_LATEX_SCI_RE = re.compile(rf"^\s*({_NUMBER})[ \t]*{_SCI_POW10}\s*$")
_LATEX_POW10_RE = re.compile(
    rf"^\s*({_SIGN_CURRENCY})10\^(?:\{{\s*([+-]?\d+)\s*\}}|([+-]?\d+))\s*$"
)

# "1/2", "3 / 4", or the mixed "5 1/2" / "5 1 / 2".  A zero denominator is not
# a fraction, and neither is a date such as 12/25/2020 or 12 / 25 / 2020.
_UNSIGNED = r"(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_WHOLE = r"\d+(?:,\d{3})*"
_FRACTION = (
    rf"{_SIGN_CURRENCY}(?:{_WHOLE}[ \t]+)?{_UNSIGNED}"
    rf"[ \t]*+/[ \t]*+(?=[\d.,]*[1-9]){_UNSIGNED}(?![\d.,]*\d|[ \t]*+/(?![ \t]*+[A-Za-z]))"
)
_LATEX_FRAC_ARG = rf"(?:\{{\s*[+-]?{_UNSIGNED}\s*\}}|[ \t]*\d)"
_LATEX_FRAC_DEN = rf"(?:\{{\s*[+-]?{_UNSIGNED}\s*\}}|[ \t]*\d(?!\d|\.\d))"
_LATEX_FRACTION = rf"\\[cdt]?frac{_LATEX_FRAC_ARG}{_LATEX_FRAC_DEN}"
_LATEX_FRACTION_SUB_RE = re.compile(
    rf"\\[cdt]?frac"
    rf"(?:\{{\s*([+-]?{_UNSIGNED})\s*\}}|[ \t]*(\d))"
    rf"(?:\{{\s*([+-]?{_UNSIGNED})\s*\}}|[ \t]*(\d)(?!\d|\.\d))"
)
_LATEX_QUANTITY = rf"(?:{_NONEMPTY_SIGN_CURRENCY}[ \t]*+)?(?:{_WHOLE}[ \t]*)?{_LATEX_FRACTION}"
_LATEX_LEAD = rf"{_LATEX_QUANTITY}(?!\s*(?:\\(?:times|cdot|div)\b|[+\-*/×÷^=]))"

# Digit groups in LaTeX: "70{,}000", "70\,000", "70\ 000" and "70,\!000" are all 70,000.
_LATEX_GROUPS_RE = re.compile(r"(?<![\d.])\d{1,3}(?:(?:\{,\}|\\[, ]|,\\!)\d{3})+(?!\d)")
_LATEX_SEPARATOR_RE = re.compile(r"\{,\}|\\[, ]|,\\!")
# A unit in words after the number: "18 dollars", "18\,cm", "42 km/h", "42 m/s^2",
# "42 ft^{2}", "1.5 \times 10^{3} kg", "72°F", "72^\circ\text{C}", "42 person-hours",
# "$42/hour", "18/day".
_UNIT_EXP = r"(?:\^[ \t]*+(?:\{[ \t]*+[+-]?\d++[ \t]*+\}|[+-]?\d++)|[²³])"
_DEGREE_UNIT = r"(?:[°℃℉]|\^[ \t]*+(?:\{[ \t]*+\\circ[ \t]*+\}|\\circ)|\\degree\b)"
_UNIT_WORD = r"[A-Za-z]++(?:-[A-Za-z]++)*+"
_UNIT_RE = re.compile(
    rf"(?<=[\d}}])(?:\s|~|\\[,;: ])*+"
    rf"(?:(?:{_DEGREE_UNIT}|(?:/[ \t]*+)?{_UNIT_WORD})(?:{_UNIT_WORD}|[\s~./]++|\\[,;: ]|{_UNIT_EXP})*+)?\Z"
)
_MATH_OPEN = r"(?:\$\$?[ \t]*+|(?:\\\(|\\\[)\s*+)?"
_LATEX_STYLE_PREFIX = r"(?:\\(?:displaystyle|textstyle)\b[ \t]*+)*+"

_MARKER_RE = re.compile(r"####\s*([^\n]+)")
_ARITH_OP_TAIL = (
    r"(?![ \t]*(?:\\(?:times|cdot|div)\b|[+\-×÷=]|\^(?!\{?[ \t]*\\circ)|\*(?!\*))"
    r"|[ \t]+/(?![ \t]*+[A-Za-z])|/(?![A-Za-z])[^=\n]*=)"
)
_MARKER_LEAD_RE = re.compile(
    rf"^\s*{_MATH_OPEN}({_LATEX_LEAD}|{_LATEX_SCI_TOKEN}|(?:{_FRACTION}|{_NUMBER}){_ARITH_OP_TAIL})"
)
_BOXED_ASSIGN_RE = re.compile(r"(?:=|\\approx\b|≈)")
_BOXED_PERCENT_RE = re.compile(r"(?<=[\d}])[ \t]*%(?=\s|\.?\Z)")
# "The final answer is: 18", "Correct answer is 18", and "**Answer:** 18".
# A same-line calculation ("9 * 2 = 18") or a newline-introduced numbered list
# ("**Answer:**\n1. ...") is skipped so its first number is not read as the answer.
_EMPH = r"[*_`]*+"
_ANSWER_RE = re.compile(
    rf"(?:"
    rf"\b(?:the\s+(?:(?:final|correct)\s+)?|(?:final|correct)\s+)answer\s+is{_EMPH}\s*+:?"
    rf"|\banswer{_EMPH}\s*+[:=]"
    rf"){_EMPH}(\s*+)[*_`]*{_MATH_OPEN}{_LATEX_STYLE_PREFIX}"
    rf"({_LATEX_QUANTITY}|{_LATEX_SCI_TOKEN}|{_FRACTION}|{_NUMBER})",
    re.IGNORECASE,
)
# Rest-of-line calculation ending in "=" before any clause break (., ;, :, dashes, unattached "(").
# Disjoint first-char branches + possessive quantifier keep scanning strictly linear.
_SAME_LINE_CALC_RE = re.compile(
    r"(?:[^=\n.,;:(\u2013\u2014+\-*/×÷^]|,(?=\d)|\.(?=\d)|[+\-*/×÷^](?:[ \t]*+\([^=\n)]*\))?)*+="
)
_PROSE_CLAUSE_BREAK_RE = re.compile(
    r"\b(?:because|since|as|where|when|while|given|if|so|thus|hence|therefore|meaning|which|that)\b",
    re.IGNORECASE,
)
_CALC_OP_RE = re.compile(
    r"(?:\\(?:times|cdot|div)\b|[+\-×÷^]|/(?![A-Za-z])|\*"
    r"|(?:\\?%[ \t]++|\b(?:percent[ \t]++)?)of\b"
    r"|\b(?:plus|minus|times|divided|multiplied|per|over)\b)",
    re.IGNORECASE,
)
_BARE_DIGIT_RE = re.compile(r"(?<![A-Za-z])\d")
_LIST_ITEM_TAIL_RE = re.compile(rf"{_EMPH}[.):]{_EMPH}[ \t]++\S")
_NUMBERED_LIST_STEP2_RE = re.compile(r"(?<!\d)2[.)][ \t]+\S")
# Standalone numbers: not glued to a word, a decimal point, or a fraction slash.
# LaTeX and plain fractions stay intact so their denominators never stand alone.
_STANDALONE_RE = re.compile(
    rf"(?:(?<![\w.,/])(?:{_NONEMPTY_SIGN_CURRENCY}[ \t]*+)?(?:{_WHOLE}[ \t]*)?)?{_LATEX_FRACTION}"
    rf"|(?<![\w.,/]){_LATEX_SCI_TOKEN}(?![ \t]*+/(?![ \t]*+[A-Za-z]))"
    rf"|(?<![\w.,/]){_FRACTION}"
    rf"|(?<![\w./]){_NUMBER}(?![ \t]*+/(?![ \t]*+[A-Za-z]))"
)
_THOUSANDS_SPACE_RE = re.compile(r"^\d{1,3}(?:[ \t]+\d{3})+(?:\.\d+)?$")
_NUMBER_PREFIX_RE = re.compile(rf"^(?:[+-]?{_CURRENCY}?|{_CURRENCY}[+-]?)\s*")


@dataclass(slots=True)
class EvalResult:
    """Result of evaluating a single GSM8K response."""

    correct: bool
    extracted_answer: float | None
    ground_truth: float
    extraction_method: str  # "marker", "boxed", "answer_pattern", "last_number", "none"


def _eval_power10(coeff: float, exp_str: str) -> float | None:
    exp = int(exp_str)
    if abs(exp) > 308:
        return None
    val = coeff * (10.0**exp)
    return val if math.isfinite(val) else None


def _normalize_gsm8k_boxed_body(raw: str) -> str:
    """Unwrap a GSM8K ``\\boxed{...}`` body, handling escaped percents and Markdown emphasis."""
    unwrapped = _unwrap_boxed_body(raw)
    cleaned = unwrapped.replace(r"\%", "%").strip().strip("*_`").strip()
    if cleaned != unwrapped:
        cleaned = _unwrap_boxed_body(cleaned)
    return cleaned


def _parse_marker(raw: str) -> float | None:
    cleaned = _LATEX_SPACE_RE.sub(" ", raw).replace(r"\%", "%").strip().strip("*_`")
    inner = _strip_outer_braces(_strip_matching_math_delimiters(cleaned))
    unboxed = _strip_outer_boxed(inner)
    if unboxed != inner:
        return _parse_boxed(unboxed)
    num = _parse_number(inner)
    if num is None:
        num = _parse_quantity(inner)
    if num is not None:
        return num
    lead = _MARKER_LEAD_RE.match(inner)
    if lead is not None:
        if _LIST_ITEM_TAIL_RE.match(inner, lead.end()):
            return None
        return _parse_quantity(lead.group(1))
    return None


def _parse_boxed_value(value: str) -> float | None:
    cleaned = _strip_math_delimiters(value)
    cleaned = _BOXED_PERCENT_RE.sub("", cleaned, count=1).strip()
    num = _parse_number(cleaned)
    return num if num is not None else _parse_quantity(cleaned)


def _parse_boxed(raw: str) -> float | None:
    unwrapped = _normalize_gsm8k_boxed_body(raw)
    num = _parse_boxed_value(unwrapped)
    if num is not None:
        return num
    assigns = list(_BOXED_ASSIGN_RE.finditer(unwrapped))
    if assigns:
        rhs = _normalize_gsm8k_boxed_body(unwrapped[assigns[-1].end() :])
        return _parse_boxed_value(rhs)
    return None


def _strip_math_delimiters(text: str) -> str:
    return _strip_matching_math_delimiters(text).strip("$").strip()


def _collapse_prefix(match: re.Match[str]) -> str:
    """Collapse whitespace between a leading sign/currency prefix and a rewritten fraction."""
    prefix, inner_sign = match.group(1), match.group(2)
    if not inner_sign:
        return prefix
    currency = "".join(ch for ch in prefix if ch not in "+-")
    neg = ("-" in prefix) ^ (inner_sign == "-")
    return f"{'-' if neg else ''}{currency}"


def _parse_quantity(raw: str) -> float | None:
    """Parse text that is exactly one number, scientific term, or fraction, optionally with a unit."""
    text = _LATEX_FRACTION_SUB_RE.sub(_plain_fraction, raw)
    text = _strip_math_delimiters(text)
    text = _NONEMPTY_PREFIX_RE.sub(_collapse_prefix, _UNIT_RE.sub("", text.rstrip(".")))
    if sci_match := _LATEX_SCI_RE.fullmatch(text):
        coeff = _parse_number(sci_match.group(1))
        exp_str = sci_match.group(2) or sci_match.group(3)
        return _eval_power10(coeff, exp_str) if coeff is not None else None
    if pow_match := _LATEX_POW10_RE.fullmatch(text):
        sign = -1.0 if "-" in pow_match.group(1) else 1.0
        exp_str = pow_match.group(2) or pow_match.group(3)
        return _eval_power10(sign, exp_str)
    if re.fullmatch(_NUMBER, text):
        return _parse_number(text)
    if not re.fullmatch(_FRACTION, text):
        return None
    # "-5 1/2" is -(5 + 1/2), so the sign is applied last.
    whole, numerator, denominator = (
        _parse_number(part)
        for part in re.split(r"[\s/]+", f"0 {text.replace('-', '').replace('+', '')}")[-3:]
    )
    if whole is None or numerator is None or not denominator:
        return None  # A runaway string of digits overflows a float.
    value = whole + numerator / denominator
    if not math.isfinite(value):
        return None
    return -value if "-" in text else value


def _plain_fraction(match: re.Match[str]) -> str:
    r"""Rewrite ``\frac{1}{2}`` or ``\frac12`` as `` 1/2``; the space keeps ``5\frac{1}{2}`` mixed."""
    raw_num: str = match.group(1) or match.group(2)
    raw_den: str = match.group(3) or match.group(4)
    neg = raw_num.startswith("-") ^ raw_den.startswith("-")
    num = raw_num.lstrip("+-")
    den = raw_den.lstrip("+-")
    return f" {'-' if neg else ''}{num}/{den}"


def _is_same_line_calc(text: str, pos: int) -> bool:
    """Return True when *text* from *pos* continues an arithmetic expression into ``=``."""
    calc = _SAME_LINE_CALC_RE.match(text, pos)
    if calc is None:
        return False
    prefix = calc.group(0)
    if _PROSE_CLAUSE_BREAK_RE.search(prefix):
        return False
    body = prefix[:-1].lstrip("*_`")
    first_op = _CALC_OP_RE.search(body)
    before_op = body[: first_op.start()] if first_op is not None else body
    return _BARE_DIGIT_RE.search(before_op) is None


def _preceded_by_numeric_slash(text: str, pos: int) -> bool:
    """Return True when *pos* follows ``<digit> /`` across horizontal whitespace."""
    idx = pos
    while idx > 0 and text[idx - 1] in " \t":
        idx -= 1
    if idx == 0 or text[idx - 1] != "/":
        return False
    idx -= 1
    while idx > 0 and text[idx - 1] in " \t":
        idx -= 1
    return idx > 0 and text[idx - 1].isdigit()


_GSM8K_TRANS = str.maketrans(
    {
        "\u2212": "-",  # Mathematical minus
        "\ufe63": "-",  # Small hyphen-minus
        "\uff0d": "-",  # Fullwidth hyphen-minus
        "\u00a0": " ",  # No-break space
        "\u2002": " ",  # En space
        "\u2003": " ",  # Em space
        "\u2007": " ",  # Figure space
        "\u2009": " ",  # Thin space
        "\u202f": " ",  # Narrow no-break space
        "\uff1a": ":",  # Fullwidth colon
    }
)


def extract_answer(text: str) -> tuple[float | None, str]:
    """Extract a numeric answer from the model's response.

    Returns ``(number, method)`` where *method* indicates how the
    answer was found.  Returns ``(None, "none")`` if no number could
    be extracted.

    The ``####`` marker takes its first parseable match, as lm-eval's
    strict-match does: a model that keeps generating after its answer often
    invents the next few-shot exemplar, complete with its own ``####`` line.
    The fallbacks take their last match, because a model that corrects itself
    in prose ends with the answer it settled on.
    """
    text = strip_thinking(text, fallback_to_thought=True) or ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_GSM8K_TRANS)
    text = text.replace(r"\$", "$")
    text = _LATEX_GROUPS_RE.sub(lambda m: _LATEX_SEPARATOR_RE.sub(",", m.group()), text)
    text = _unwrap_latex_font_commands(text)

    # Strategy 1: the first ``#### N`` marker that parses.  A markdown heading
    # such as "#### Step 1" is also a marker, but not a number, so it is skipped.
    for match in _MARKER_RE.finditer(text):
        num = _parse_marker(match.group(1))
        if num is not None:
            return num, "marker"

    # Strategy 2: the last balanced LaTeX ``\boxed{N}`` answer.
    for body in reversed(_iter_boxed(text)):
        num = _parse_boxed(body)
        if num is not None:
            return num, "boxed"

    # Strategy 3: the last "the answer is N" phrase
    last_step2_start: int | None = None
    for match in reversed(list(_ANSWER_RE.finditer(text))):
        sep, raw_num = match.group(1), match.group(2)
        end_pos = match.end()
        if not raw_num.endswith(",") and _is_same_line_calc(text, end_pos):
            continue
        if raw_num == "1" and _LIST_ITEM_TAIL_RE.match(text, end_pos):
            if "\n" in sep:
                continue
            if last_step2_start is None:
                last_step2_start = -1
                for step2 in _NUMBERED_LIST_STEP2_RE.finditer(text):
                    last_step2_start = step2.start()
            if last_step2_start >= end_pos:
                continue
        num = _parse_quantity(raw_num)
        if num is not None:
            return num, "answer_pattern"

    # Strategy 4: the last standalone number in the text.  If that one cannot be
    # read, an earlier number is not the answer either.
    for match in reversed(list(_STANDALONE_RE.finditer(text))):
        if _preceded_by_numeric_slash(text, match.start()):
            continue
        num = _parse_quantity(match.group())
        if num is not None:
            return num, "last_number"
        break

    return None, "none"


def _parse_number(s: str) -> float | None:
    """Parse a numeric string, keeping thousands-group spaces without merging separate numbers."""
    s = _strip_math_delimiters(s)
    if not s:
        return None
    prefix = _NUMBER_PREFIX_RE.match(s)
    sign = "-" if prefix and "-" in prefix.group(0) else ""
    body = s[prefix.end() :] if prefix else s
    # Remove trailing period that isn't decimal (e.g. "42.")
    if body.endswith("."):
        body = body[:-1]
    if not body:
        return None
    if re.search(r"\s", body):
        if not _THOUSANDS_SPACE_RE.fullmatch(body):
            return None
        body = re.sub(r"[ \t]+", "", body)
    else:
        body = body.replace(",", "")
    try:
        val = float(sign + body)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def evaluate_answer(
    model_response: str,
    ground_truth: float,
    *,
    tolerance: float = 1e-5,
) -> EvalResult:
    """Compare the model's extracted answer against the ground truth.

    Uses absolute tolerance for integers and relative tolerance for
    floating-point answers.
    """
    extracted, method = extract_answer(model_response)

    if extracted is None:
        return EvalResult(
            correct=False,
            extracted_answer=None,
            ground_truth=ground_truth,
            extraction_method=method,
        )

    # For integer ground truths, require exact match (after rounding)
    if ground_truth == int(ground_truth):
        correct = math.isclose(extracted, ground_truth, abs_tol=tolerance)
    else:
        # For floats, use relative tolerance
        correct = math.isclose(extracted, ground_truth, rel_tol=1e-3, abs_tol=tolerance)

    return EvalResult(
        correct=correct,
        extracted_answer=extracted,
        ground_truth=ground_truth,
        extraction_method=method,
    )
