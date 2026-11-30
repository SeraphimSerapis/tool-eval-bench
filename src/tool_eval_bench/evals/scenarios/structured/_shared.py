"""Helpers shared by more than one scenario in this group.

Scoped to the group rather than global: several groups define helpers under the same name with deliberately different behaviour.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from typing import Any

from tool_eval_bench.domain.scenarios import (
    FailureKind,
    ScenarioEvaluation,
    ScenarioState,
    ScenarioStatus,
)
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.evals.helpers import fail_eval, partial_eval

UNIVERSAL_TOOL_NAMES: frozenset[str] = frozenset(
    tool["function"]["name"] for tool in UNIVERSAL_TOOLS
)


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


def _reject_json_constant(token: str) -> Any:
    raise json.JSONDecodeError(f"Non-standard JSON constant: {token}", token, 0)


def _parse_json(text: str) -> Any:
    """Parse RFC 8259 JSON, rejecting non-standard NaN and Infinity tokens."""
    return json.loads(text, parse_constant=_reject_json_constant)


def _parse_json_object(
    answer: str,
    *,
    not_json_msg: str,
    not_obj_msg: str,
    partial_on_error: bool = True,
) -> dict[str, Any] | ScenarioEvaluation:
    err = partial_eval if partial_on_error else fail_eval
    try:
        data = _parse_json(answer.strip())
    except json.JSONDecodeError:
        return err(not_json_msg)
    if not isinstance(data, dict):
        return err(not_obj_msg)
    return data


def _schema_obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _json_schema(name: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": _schema_obj(properties)},
    }


def _schema_text(schema_dict: dict[str, Any]) -> str:
    """Extract and pretty-print the JSON schema body for embedding in user prompts."""
    return json.dumps(schema_dict.get("json_schema", {}).get("schema", {}), indent=2)


def _is_num(value: Any) -> bool:
    return type(value) in (int, float)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _missing_keys_eval(
    data: dict[str, Any], required: set[str], prefix: str = "Valid JSON but missing: "
) -> ScenarioEvaluation | None:
    if missing := required - set(data):
        return partial_eval(f"{prefix}{', '.join(sorted(missing))}.")
    return None
