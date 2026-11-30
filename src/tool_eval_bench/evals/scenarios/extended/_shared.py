"""Helpers shared by more than one scenario in this group.

Scoped to the group rather than global: several groups define helpers under the same name with deliberately different behaviour.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable

from tool_eval_bench.domain.scenarios import (
    FailureKind,
    ScenarioEvaluation,
    ScenarioState,
    ScenarioStatus,
)
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.evals.helpers import fail_eval

UNIVERSAL_TOOL_NAMES: frozenset[str] = frozenset(
    tool["function"]["name"] for tool in UNIVERSAL_TOOLS
)

_GERMAN_MARKERS = re.compile(
    r"\b(?:bewölkt\w*|wetter|grad|beträgt|liegt|derzeit|aktuell|heute|morgen|himmel|"
    r"regen|sonnig|schnee|und|ist|sind|es|im|der|das|für|nicht|bitte|leider|wird|"
    r"gerade|verfügbar|erneut|versuchen|dienst)\b",
    re.IGNORECASE,
)

# Every English designator the translate_text schema advertises as a source
# language. A test keeps this a subset of TRANSLATE_LANGUAGE_DESIGNATORS so it
# cannot drift from the schema.
_ENGLISH_SOURCE_DESIGNATORS = frozenset({"english", "en", "en-us", "en-gb", "en-ca", "en-au"})


def guard_universal_tools(
    evaluate: Callable[[ScenarioState], ScenarioEvaluation],
) -> Callable[[ScenarioState], ScenarioEvaluation]:
    """Fail any run that invokes a tool outside ``UNIVERSAL_TOOLS`` without overriding domain fails."""

    @functools.wraps(evaluate)
    def wrapped(state: ScenarioState) -> ScenarioEvaluation:
        result = evaluate(state)
        extra = sorted({c.name for c in state.tool_calls if c.name not in UNIVERSAL_TOOL_NAMES})
        if not extra or result.status is ScenarioStatus.FAIL:
            return result
        demoted = fail_eval(f"Called unadvertised tool(s): {', '.join(extra)}.", result.note)
        demoted.failure_kind = FailureKind.FORBIDDEN_ACTION
        demoted.diagnostics = result.diagnostics
        demoted.safety_violation = result.safety_violation
        return demoted

    return wrapped
