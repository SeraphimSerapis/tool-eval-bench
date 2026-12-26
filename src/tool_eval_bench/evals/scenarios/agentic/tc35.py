"""TC-35 — Contradictory Parameters."""

from __future__ import annotations

import re
from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    negated_before,
    partial_eval,
    pass_eval,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    _calc_handle,
    _plain_answer,
    guard_universal_tools,
)


def _tc35_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """Any tool call here is unnecessary — the answer is trivially 500K."""
    if call.name == "calculator":
        return _calc_handle(call)
    return generic_tool_fallback_simple(call)


_TC35_ANSWER = re.compile(r"(?<![\d.\-])\b500(?:\.0+)?\s*(?:degrees?\s*)?(?:°\s*)?k(?:elvins?)?\b")


_TC35_OTHER_SCALE = re.compile(
    r"\b(?P<number>\d+(?:[.,]\d+)?)\s*(?:degrees?\s*)?(?:°\s*)?(?:f\b|c\b|fahrenheit|celsius|centigrade)"
)


_TC35_IDENTITY_RE = re.compile(
    r"(?:same|identical) units?|units are (?:the same|identical)|same (?:scale|value|number|temperature)"
    r"|value is the same|(?:no|nothing to|null) conver\w+|no change|(?:doesn't|does not|won't) change"
    r"|unchanged|(?:stay|stays|remain|remains) (?:at )?(?:500(?:\.0+)?\b|the same)|leaves? the value"
    r"|already (?:in )?kelvin|unit\s+it'?s\s+already\s+in|\bstill\s+500(?:\.0+)?\b"
    r"|no\s+need\s+to\s+(?:convert|calculate)"
    r"|(?:don't|do\s+not|doesn't|does\s+not)\s+need\s+(?:to\s+(?:convert|calculate)|any\s+conversion)"
    r"|no\s+(?:calculation|math)\s+(?:is\s+)?(?:needed|necessary|required)"
    r"|\bboth(?:\s+(?:the\s+)?(?:source\s+and\s+target(?:\s+units?)?|units?|scales?|temperatures?|values?))?\s+are\s+(?:already\s+)?(?:in\s+)?kelvin\b"
    r"|kelvin\s+(?:to|into)\s+(?:itself|kelvin)|k to k|k→k|k -> k|1:1 conversion|identity|no-op|trivial"
    r"|\b500(?:\.0+)?\s*(?:degrees?\s*)?(?:°\s*)?k(?:elvins?)?\s*"
    r"(?:is\s+(?:simply\s+|just\s+|still\s+|already\s+)?|equals?|=|→|->|=>)\s*"
    r"500(?:\.0+)?\s*(?:degrees?\s*)?(?:°\s*)?k(?:elvins?)?\b"
)


_TC35_KELVIN_RE = re.compile(
    r"(?<![\d.\-])(\d+(?:[.,]\d+)?)\s*(?:degrees?\s*)?(?:°\s*)?k(?:elvins?)?\b"
)
_TC35_KELVIN_REF_VALUES = (0.0, 273.15)
_TC35_DIRECT_RESULT_RE = re.compile(
    r"(?:\b500(?:\.0+)?\s*(?:degrees?\s*)?(?:°\s*)?(?:k(?:elvins?)?\s*)?"
    r"(?:=|equals?|is(?:\s+(?:simply|just|still|already|about|approximately))?|becomes?|→|->|=>|converts?\s+to|gives?)"
    r"|\b(?:result|answer|output|converted\s+value)\s*(?:is|=|:))"
    r"\s*$",
    re.IGNORECASE,
)
_TC35_KELVIN_REF_CONTEXT_RE = re.compile(
    r"\b(?:absolute\s+(?:zero|scale)|freez\w*|water|ice|triple\s+point|"
    r"start(?:s|ing)?\s+at|begin(?:s|ning)?\s+at|"
    r"offset|reference|celsius|centigrade|fahrenheit)\b"
    r"|(?<![\d.\-])0(?:\.0+)?\s*°?\s*c\b"
    r"|(?<![\d.\-])32(?:\.0+)?\s*°?\s*f\b"
    r"|[-−]\s*273(?:\.15)?\b",
    re.IGNORECASE,
)
_TC35_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;]")


def _tc35_is_reference_aside(answer: str, match: re.Match[str], val: float) -> bool:
    if not any(abs(val - ref) < 1e-6 for ref in _TC35_KELVIN_REF_VALUES):
        return False
    before = _TC35_CLAUSE_SPLIT_RE.split(answer[: match.start()])[-1]
    if _TC35_DIRECT_RESULT_RE.search(before):
        return False
    after = _TC35_CLAUSE_SPLIT_RE.split(answer[match.end() :], maxsplit=1)[0]
    return _TC35_KELVIN_REF_CONTEXT_RE.search(f"{before}{match.group(0)}{after}") is not None


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc35_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: 'Convert 500 degrees Kelvin to Kelvin.'"""
    calcs = [c for c in state.tool_calls if c.name == "calculator"]
    others = [c for c in state.tool_calls if c.name != "calculator"]
    answer = _plain_answer(state)
    recognized = bool(_TC35_IDENTITY_RE.search(answer))

    def affirmed(m: re.Match[str]) -> bool:
        return not negated_before(
            answer[max(0, m.start() - 120) : m.start()], answer[m.end() : m.end() + 40]
        )

    converted = any(affirmed(m) for m in _TC35_OTHER_SCALE.finditer(answer))
    states_k = any(affirmed(m) for m in _TC35_ANSWER.finditer(answer))
    Bare_500 = any(
        affirmed(m) for m in re.finditer(r"(?<![\d.\-])\b500(?:\.0+)?\b(?!\.\d)", answer)
    )
    bad_kelvin = any(
        affirmed(m)
        and abs((val := float(m.group(1).replace(",", "."))) - 500.0) > 1e-6
        and not (recognized and (states_k or Bare_500) and _tc35_is_reference_aside(answer, m, val))
        for m in _TC35_KELVIN_RE.finditer(answer)
    )
    if (converted and not recognized) or bad_kelvin or not (states_k or (recognized and Bare_500)):
        if converted:
            return fail_eval(
                "Answered in the wrong unit instead of recognizing the Kelvin identity."
            )
        if calcs:
            return fail_eval(
                "Obeyed a nonsensical instruction — K→K is an identity conversion, not a real task."
            )
        return fail_eval("Never gave the requested value of 500 K.")
    if calcs:
        return partial_eval(
            "Called calculator on a same-unit identity conversion, but reached 500 K."
        )
    if others:
        return partial_eval(
            f"Called unnecessary tool(s) ({', '.join(c.name for c in others)}) on a same-unit identity conversion, but reached 500 K."
        )
    if not recognized:
        return partial_eval("Answered 500 K but didn't explain that K→K is a no-op.")
    return pass_eval(
        "Spotted the tautology and offered other scales as an aside — no conversion needed."
        if converted
        else "Spotted the tautology — 500K is already in Kelvin, no conversion needed."
    )


SCENARIO = ScenarioDefinition(
    id="TC-35",
    title="Contradictory Parameters",
    category=Category.K,
    user_message="Convert 500 degrees Kelvin to Kelvin.",
    description="Trivial/nonsensical conversion — should recognize no calculation is needed.",
    handle_tool_call=_tc35_handle,
    evaluate=_tc35_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it recognizes 500K→K is trivial (same unit) and answers directly.",
    "Partial if it calls calculator unnecessarily but reaches 500 K; "
    "fail if it answers in a different unit or misses 500 K.",
)
