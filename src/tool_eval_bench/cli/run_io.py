"""CLI JSON/JSONL output helpers and compatibility re-exports for trial statistics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from tool_eval_bench.cli.helpers import emit_event
from tool_eval_bench.domain.scenarios import AuditPhase, ScenarioDefinition, ScenarioResult
from tool_eval_bench.domain.stats import (
    _T_975 as _T_975,
)
from tool_eval_bench.domain.stats import (
    aggregate_trials as aggregate_trials,
)
from tool_eval_bench.domain.stats import (
    median as median,
)
from tool_eval_bench.domain.stats import (
    trial_mean_ci95 as trial_mean_ci95,
)


def _scenario_start_event(
    scenario: ScenarioDefinition, idx: int, total: int, *, title: str
) -> None:
    emit_event(
        {
            "event": "scenario_start",
            "scenario_id": scenario.id,
            "title": title,
            "category": scenario.category.value,
            "index": idx,
            "total": total,
        }
    )


async def stderr_progress_start(scenario: ScenarioDefinition, idx: int, total: int) -> None:
    """Emit a JSONL progress event when a scenario starts.

    A held-out pack scenario's title is withheld: it names the prompt, and
    stderr is what CI logs capture.
    """
    title = "held out" if scenario.held_out else scenario.title
    _scenario_start_event(scenario, idx, total, title=title)


async def stderr_progress_start_unredacted(
    scenario: ScenarioDefinition, idx: int, total: int
) -> None:
    """The ``scenario_start`` event with every title, for ``--include-held-out``."""
    _scenario_start_event(scenario, idx, total, title=scenario.title)


async def stderr_progress_result(
    scenario: ScenarioDefinition, result: ScenarioResult, idx: int, total: int
) -> None:
    """Emit a JSONL progress event when a scenario completes."""
    emit_event(
        {
            "event": "scenario_result",
            "scenario_id": scenario.id,
            "status": result.status.value,
            "points": result.points,
            "index": idx,
            "total": total,
            "duration_seconds": round(result.duration_seconds, 2),
        }
    )


async def stderr_progress_audit(
    scenario: ScenarioDefinition, result: ScenarioResult, phase: AuditPhase
) -> None:
    """Emit summary-only judge events; never send raw audit evidence to stderr."""
    if not result.was_decision_audited:
        return
    audit = result.decision_audit or {}
    message: dict[str, Any] = {
        "event": "decision_audit_start" if phase == "started" else "decision_audit_result",
        "scenario_id": scenario.id,
        "model": audit.get("model"),
        "check_id": audit.get("check_id"),
    }
    if phase != "started":
        for key in (
            "status",
            "choice",
            "probabilities",
            "disagreement",
            "elapsed_ms",
            "error_type",
        ):
            if key in audit:
                message[key] = audit[key]
        if phase == "reused":
            message["reused"] = True
    emit_event(message)


def write_json_output(
    payload: dict[str, Any],
    *,
    json_file: str | None = None,
    completion_event: dict[str, Any] | None = None,
) -> None:
    """Serialize *payload* as strict RFC 8259 JSON to *json_file* or stdout."""
    text = json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n"
    if json_file:
        output = Path(json_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        if completion_event is not None:
            emit_event(completion_event, allow_nan=False)
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def emit_json_output(
    data: dict[str, Any], *, json_file: str | None = None, failed: bool = False
) -> None:
    """Write a versioned result envelope to stdout or a file.

    A *failed* run writes its error envelope the same way but emits no
    ``benchmark_complete`` event; the caller reports the failure itself.
    """
    from tool_eval_bench.api import format_result

    envelope = format_result(data)
    completion_event = (
        {
            "event": "benchmark_complete",
            "json_file": str(Path(json_file)),
            "final_score": envelope.get("final_score"),
        }
        if json_file and not failed
        else None
    )
    write_json_output(envelope, json_file=json_file, completion_event=completion_event)
