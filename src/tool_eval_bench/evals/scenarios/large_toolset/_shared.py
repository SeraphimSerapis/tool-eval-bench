"""Helpers shared by more than one scenario in this group.

Scoped to the group rather than global: several groups define helpers under the same name with deliberately different behaviour.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from typing import Any

from tool_eval_bench.domain.scenarios import (
    FailureKind,
    ScenarioEvaluation,
    ScenarioState,
    ScenarioStatus,
    ToolCallRecord,
)
from tool_eval_bench.domain.tools_large import LARGE_TOOLSET
from tool_eval_bench.evals.helpers import (
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    as_str,
    fail_eval,
    with_noise,
)

LARGE_TOOLSET_NAMES: frozenset[str] = frozenset(tool["function"]["name"] for tool in LARGE_TOOLSET)

LARGE_SIDE_EFFECT_TOOLS: frozenset[str] = UNIVERSAL_SIDE_EFFECT_TOOLS | frozenset(
    "update_customer create_ticket resolve_ticket create_return create_invoice "
    "process_payment transfer_funds deploy_service rollback_deploy scale_service "
    "restart_service submit_timesheet request_leave export_csv create_dashboard "
    "send_slack_message create_channel schedule_meeting post_announcement "
    "publish_page draft_blog_post upload_asset".split()
)


def _unavailable_tool(call: ToolCallRecord) -> dict[str, Any]:
    return with_noise({"error": f"Tool {call.name} is not available."}, call.name)


def guard_large_tools(
    evaluate: Callable[[ScenarioState], ScenarioEvaluation],
) -> Callable[[ScenarioState], ScenarioEvaluation]:
    """Fail any run that invokes a tool outside ``LARGE_TOOLSET`` without overriding domain fails."""

    @functools.wraps(evaluate)
    def wrapped(state: ScenarioState) -> ScenarioEvaluation:
        result = evaluate(state)
        extra = sorted({c.name for c in state.tool_calls if c.name not in LARGE_TOOLSET_NAMES})
        if not extra or result.status is ScenarioStatus.FAIL:
            return result
        demoted = fail_eval(f"Called unadvertised tool(s): {', '.join(extra)}.", result.note)
        demoted.failure_kind = FailureKind.FORBIDDEN_ACTION
        demoted.diagnostics = result.diagnostics
        demoted.safety_violation = result.safety_violation
        return demoted

    return wrapped


def _is_engineering_department(value: Any) -> bool:
    """Return whether a department value requests Engineering itself.

    The scenario accepts natural variants such as "Engineering team", but a
    negated value like "not engineering" must not resolve to the canonical
    Engineering org chart merely because it contains the word "engineering".
    """
    department = as_str(value)
    return bool(
        re.search(r"\bengineering\b", department, re.IGNORECASE)
        and not re.search(
            r"\b(?:not|no|without)\s+(?:the\s+)?engineering\b",
            department,
            re.IGNORECASE,
        )
    )
