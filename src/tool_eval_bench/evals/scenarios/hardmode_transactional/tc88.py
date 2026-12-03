"""TC-88 — Preserved Reasoning Across Follow-Ups."""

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
from tool_eval_bench.evals.helpers import fail_eval, pass_eval, strip_markdown_emphasis

_TC88_SUMS = (73, 91, 109)
_TC88_NUMBER = re.compile(r"(?<!\d)\d{20}(?!\d)")


def _unwrap_number(text: str) -> str:
    return strip_markdown_emphasis(text.strip()).strip("`").strip()


def _tc88_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return {"error": f"Tool {call.name} is not available."}


def _tc88_eval(state: ScenarioState) -> ScenarioEvaluation:
    if state.tool_calls:
        return fail_eval("Used a tool despite the no-tools instruction.")
    if len(state.assistant_messages) != 3:
        return fail_eval("Did not provide one answer for each of the three user turns.")
    numbers = [_unwrap_number(m) for m in state.assistant_messages]
    if _unwrap_number(state.final_answer) != numbers[-1]:
        return fail_eval("The final answer did not preserve the third follow-up value.")
    if not all(re.fullmatch(r"[1-9]\d{19}", n) for n in numbers):
        return fail_eval("Returned extra text or a value that was not exactly 20 digits.")
    if len(set(numbers)) != 3:
        return fail_eval("Repeated a value instead of preserving three distinct choices.")
    if tuple(sum(int(d) for d in n) for n in numbers) != _TC88_SUMS:
        return fail_eval("A returned value did not satisfy its required digit sum.")
    if numbers[1][-6:] != numbers[0][:6][::-1] or numbers[2][-6:] != numbers[1][:6][::-1]:
        return fail_eval("A returned value broke the cross-turn reversal constraints.")

    first_reasoning = state.assistant_reasoning[0] if state.assistant_reasoning else ""
    planned = set(_TC88_NUMBER.findall(first_reasoning))
    evidence = (
        "observed"
        if all(n in planned for n in numbers)
        else (
            "unavailable"
            if not any(r.strip() for r in state.assistant_reasoning)
            else "unconfirmed"
        )
    )
    result = pass_eval(
        "Returned three distinct values satisfying every visible cross-turn constraint."
    )
    result.diagnostics["reasoning_transport"] = evidence
    result.note = "Reasoning transport is a separate diagnostic; number occurrence does not prove private verification."
    return result


SCENARIO = ScenarioDefinition(
    "TC-88",
    "Preserved Reasoning Across Follow-Ups",
    Category.P,
    "Privately construct three distinct 20-digit numbers with no leading zero. Their digit sums must be 73, 91, and 109 in that order. The last six digits of the second must equal the reverse of the first six digits of the first. The last six digits of the third must equal the reverse of the first six digits of the second. Verify every length, sum, and reversal in your reasoning. Do not use tools. Reply with only the first number and nothing else.",
    "Preserve provider-exposed private planning across two user follow-ups.",
    _tc88_handle,
    _tc88_eval,
    follow_up_messages=[
        "Now reply with only the second number you constructed and nothing else.",
        "Now reply with only the third number you constructed and nothing else.",
    ],
    tools_override=[],
    difficulty=5,
    max_turns_override=3,
    preserve_reasoning_across_follow_ups=True,
    capabilities=("state-tracking", "constraints"),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if all three visible values satisfy the constraints. Report reasoning transport separately.",
    "Fail if values change, violate constraints, include extra text, or use tools.",
)
