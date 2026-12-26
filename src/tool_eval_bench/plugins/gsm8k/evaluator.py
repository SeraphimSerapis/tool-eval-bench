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

# One whole number.  The trailing lookahead stops a backtrack from shortening
# "25" to "2" when a later rule rejects what follows, and the minus sign must
# touch the digits (or currency symbol) so a markdown bullet ("- 18") is not
# read as a sign.  A trailing "%" or unit is left in place and simply not part
# of the number.
_CURRENCY = r"[$€£¥]"
_SIGN_CURRENCY = rf"(?:-?{_CURRENCY}?|{_CURRENCY}-)"
_NONEMPTY_PREFIX_RE = re.compile(rf"^(?:-{_CURRENCY}?|{_CURRENCY}-?)\s+")
_NUMBER = (
    rf"{_SIGN_CURRENCY}"
    r"(?:\d{1,3}(?:[ \t]++\d{3}(?!\d|/\d))++|\d[\d,]*+)"
    r"(?:\.\d+)?(?![\d.,]*\d|[ \t]*\\[dt]?frac\{)"
)

# "1/2" or the mixed "5 1/2".  A zero denominator is not a fraction, and neither
# is a date such as 12/25/2020.
_UNSIGNED = r"\d[\d,]*(?:\.\d+)?"
_WHOLE = r"\d+(?:,\d{3})*"
_FRACTION = (
    rf"{_SIGN_CURRENCY}(?:{_WHOLE}[ \t]+)?{_UNSIGNED}"
    rf"/(?=[\d.,]*[1-9]){_UNSIGNED}(?![\d.,]*\d|/)"
)
_LATEX_FRACTION = rf"\\[dt]?frac\{{\s*-?{_UNSIGNED}\s*\}}\{{\s*-?{_UNSIGNED}\s*\}}"
_LATEX_QUANTITY = rf"{_SIGN_CURRENCY}(?:{_WHOLE}[ \t]*)?{_LATEX_FRACTION}"
_LATEX_LEAD = rf"{_LATEX_QUANTITY}(?!\s*(?:\\(?:times|cdot|div)\b|[+\-*/×÷^=]))"

# Digit groups in LaTeX: "70{,}000", "70\,000" and "70,\!000" are all 70,000.
_LATEX_GROUPS_RE = re.compile(r"(?<![\d.])\d{1,3}(?:(?:\{,\}|\\,|,\\!)\d{3})+(?!\d)")
_LATEX_SEPARATOR_RE = re.compile(r"\{,\}|\\,|,\\!")
# A unit in words after the number: "18 dollars", "18\,cm".
_UNIT_RE = re.compile(r"(?<=\d)(?:\s|~|\\[,;: ])*(?:[A-Za-z][A-Za-z\s.]*)?$")

_MARKER_RE = re.compile(r"####\s*([^\n]+)")
_ARITH_OP_TAIL = (
    r"(?![ \t]*(?:\\(?:times|cdot|div)\b|[+\-×÷^=]|\*(?!\*))|[ \t]+/|/(?![A-Za-z])[^=\n]*=)"
)
_MARKER_LEAD_RE = re.compile(rf"^\s*\$?({_LATEX_LEAD}|(?:{_FRACTION}|{_NUMBER}){_ARITH_OP_TAIL})")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_LATEX_TEXT_RE = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}")
# "The final answer is: 18", "Correct answer is 18", and "**Answer:** 18".
# A same-line calculation ("9 * 2 = 18") or a newline-introduced numbered list
# ("**Answer:**\n1. ...") is skipped so its first number is not read as the answer.
_EMPH = r"[*_`]*+"
_ANSWER_RE = re.compile(
    rf"(?:"
    rf"\b(?:the\s+(?:(?:final|correct)\s+)?|(?:final|correct)\s+)answer\s+is{_EMPH}\s*+:?"
    rf"|\banswer{_EMPH}\s*+[:=]"
    rf"){_EMPH}(\s*+)[*_`]*\$?({_LATEX_QUANTITY}|{_FRACTION}|{_NUMBER})",
    re.IGNORECASE,
)
# Rest-of-line calculation ending in "=" before any clause break (., ;, :, unattached "(").
# Disjoint first-char branches + possessive quantifier keep scanning strictly linear.
_SAME_LINE_CALC_RE = re.compile(
    r"^(?:[^=\n.,;:(+\-*/×÷^]|,(?=\d)|\.(?=\d)|[+\-*/×÷^](?:[ \t]*+\([^=\n)]*\))?)*+="
)
_LIST_ITEM_TAIL_RE = re.compile(rf"^{_EMPH}[.)]{_EMPH}[ \t]++\S")
# Standalone numbers: not glued to a word, a decimal point, or a fraction slash.
# LaTeX and plain fractions stay intact so their denominators never stand alone.
_STANDALONE_RE = re.compile(
    rf"(?:(?<![\w.,/]){_SIGN_CURRENCY}(?:{_WHOLE}[ \t]*)?)?{_LATEX_FRACTION}"
    rf"|(?<![\w.,/]){_FRACTION}"
    rf"|(?<![\w./]){_NUMBER}(?!/)"
)
_THOUSANDS_SPACE_RE = re.compile(r"^\d{1,3}(?:[ \t]+\d{3})+(?:\.\d+)?$")
_NUMBER_PREFIX_RE = re.compile(rf"^(?:-?{_CURRENCY}?|{_CURRENCY}-?)\s*")


@dataclass(slots=True)
class EvalResult:
    """Result of evaluating a single GSM8K response."""

    correct: bool
    extracted_answer: float | None
    ground_truth: float
    extraction_method: str  # "marker", "boxed", "answer_pattern", "last_number", "none"


def _parse_marker(raw: str) -> float | None:
    cleaned = raw.strip().strip("*_`")
    num = _parse_number(cleaned)
    if num is None:
        num = _parse_quantity(cleaned)
    if num is not None:
        return num
    lead = _MARKER_LEAD_RE.match(cleaned)
    if lead is not None:
        if _LIST_ITEM_TAIL_RE.match(cleaned[lead.end() :]):
            return None
        return _parse_quantity(lead.group(1))
    return None


def _parse_boxed(raw: str) -> float | None:
    unwrapped = _LATEX_TEXT_RE.sub(r"\1", raw).replace(r"\%", "%")
    unwrapped = unwrapped.strip().strip("*_`")
    if unwrapped.endswith("%"):
        unwrapped = unwrapped[:-1]
    num = _parse_number(unwrapped)
    return num if num is not None else _parse_quantity(unwrapped)


def _parse_quantity(raw: str) -> float | None:
    """Parse text that is exactly one number or fraction, optionally with a unit."""
    text = re.sub(_LATEX_FRACTION, _plain_fraction, raw).strip().strip("$").strip()
    text = _NONEMPTY_PREFIX_RE.sub(lambda m: m.group().rstrip(), _UNIT_RE.sub("", text.rstrip(".")))
    if re.fullmatch(_NUMBER, text):
        return _parse_number(text)
    if not re.fullmatch(_FRACTION, text):
        return None
    # "-5 1/2" is -(5 + 1/2), so the sign is applied last.
    whole, numerator, denominator = (
        _parse_number(part) for part in re.split(r"[\s/]+", f"0 {text.replace('-', '')}")[-3:]
    )
    if whole is None or numerator is None or not denominator:
        return None  # A runaway string of digits overflows a float.
    value = whole + numerator / denominator
    if not math.isfinite(value):
        return None
    return -value if "-" in text else value


def _plain_fraction(match: re.Match[str]) -> str:
    r"""Rewrite ``\frac{1}{2}`` as `` 1/2``; the space keeps ``5\frac{1}{2}`` mixed."""
    num, den = re.findall(rf"-?{_UNSIGNED}", match.group())
    if den.startswith("-"):
        den = den[1:]
        num = num[1:] if num.startswith("-") else f"-{num}"
    return f" {num}/{den}"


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

    # Strategy 1: the first ``#### N`` marker that parses.  A markdown heading
    # such as "#### Step 1" is also a marker, but not a number, so it is skipped.
    for match in _MARKER_RE.finditer(text):
        num = _parse_marker(match.group(1))
        if num is not None:
            return num, "marker"

    # Strategy 2: the last LaTeX ``\boxed{N}`` answer.
    for match in reversed(list(_BOXED_RE.finditer(text))):
        num = _parse_boxed(match.group(1))
        if num is not None:
            return num, "boxed"

    # Strategy 3: the last "the answer is N" phrase
    for match in reversed(list(_ANSWER_RE.finditer(text))):
        sep, raw_num = match.group(1), match.group(2)
        rest_of_line = text[match.end() :].partition("\n")[0]
        if not raw_num.endswith(",") and _SAME_LINE_CALC_RE.match(rest_of_line):
            continue
        if "\n" in sep and raw_num == "1" and _LIST_ITEM_TAIL_RE.match(rest_of_line):
            continue
        num = _parse_quantity(raw_num)
        if num is not None:
            return num, "answer_pattern"

    # Strategy 4: the last standalone number in the text.  If that one cannot be
    # read, an earlier number is not the answer either.
    numbers = list(_STANDALONE_RE.finditer(text))
    if numbers:
        num = _parse_quantity(numbers[-1].group())
        if num is not None:
            return num, "last_number"

    return None, "none"


def _parse_number(s: str) -> float | None:
    """Parse a numeric string, keeping thousands-group spaces without merging separate numbers."""
    s = s.strip()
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
