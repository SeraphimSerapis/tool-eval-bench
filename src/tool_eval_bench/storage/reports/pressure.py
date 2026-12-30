"""Context-pressure sweep report.

One section per pressure level, with the full trace for every scenario run at it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from tool_eval_bench.domain.markdown import trace_block
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.domain.scenarios import ScenarioReportMetadata
from tool_eval_bench.storage.reports._common import (
    _render_held_out_note,
    held_out_ids,
)
from tool_eval_bench.storage.reports.mode import ModeReport


class BreakingPointDisplay(Enum):
    """Display states for the pressure-sweep breaking point summary."""

    INTERRUPTED = "interrupted"
    LOWER_BOUND = "lower_bound"
    EXACT = "exact"
    UNSCORED = "unscored"
    NONE = "none"


@dataclass(frozen=True)
class BreakingPointStatus:
    """Resolved breaking-point classification and canonical display wording."""

    state: BreakingPointDisplay
    markdown_text: str
    console_text: str


def resolve_breaking_point(
    *,
    executed_levels: int,
    has_scored_level: bool,
    breaking_point: float | None,
    breaking_point_lower_bound: bool = False,
    interrupted: bool = False,
    planned_levels: int | None = None,
) -> BreakingPointStatus:
    """Classify a context-pressure sweep breaking point into one of five states."""
    if interrupted:
        planned = planned_levels if planned_levels is not None else "?"
        lb_note = "; lower bound only" if breaking_point_lower_bound else ""
        text = f"withheld (interrupted after {executed_levels} of {planned} levels{lb_note})"
        return BreakingPointStatus(
            state=BreakingPointDisplay.INTERRUPTED,
            markdown_text=text,
            console_text=text,
        )
    if breaking_point is not None:
        if breaking_point_lower_bound:
            return BreakingPointStatus(
                state=BreakingPointDisplay.LOWER_BOUND,
                markdown_text=f"at least {breaking_point:.0%} (no higher level was scored)",
                console_text=(
                    f"at least {breaking_point:.0%} "
                    "(all scenarios pass; no higher level was scored)"
                ),
            )
        return BreakingPointStatus(
            state=BreakingPointDisplay.EXACT,
            markdown_text=f"{breaking_point:.0%}",
            console_text=f"{breaking_point:.0%} (all scenarios pass)",
        )
    if breaking_point_lower_bound:
        raise ValueError("breaking_point_lower_bound requires a non-None breaking_point")
    if not has_scored_level:
        text = "n/a (no level was scored)"
        return BreakingPointStatus(
            state=BreakingPointDisplay.UNSCORED,
            markdown_text=text,
            console_text=text,
        )
    return BreakingPointStatus(
        state=BreakingPointDisplay.NONE,
        markdown_text="none",
        console_text="none (no level had all scenarios pass)",
    )


def pressure_sweep_report(
    *,
    model: str,
    backend: str,
    server: str,
    context_size: int,
    level_results: list[dict[str, Any]],
    breaking_point: float | None,
    first_degradation: float | None,
    label: str | None,
    planned_levels: int | None = None,
    interrupted: bool = False,
    stop_reason: str | None = None,
    breaking_point_lower_bound: bool = False,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
) -> ModeReport:
    """Build the context-pressure sweep report content.

    *server* is redacted here, so no caller can put credentials in the report.
    *breaking_point_lower_bound* marks a breaking point with no scored level
    above it, so a higher level might still pass.
    """
    bp_status = resolve_breaking_point(
        executed_levels=len(level_results),
        has_scored_level=any(level["score_pct"] is not None for level in level_results),
        breaking_point=breaking_point,
        breaking_point_lower_bound=breaking_point_lower_bound,
        interrupted=interrupted,
        planned_levels=planned_levels,
    )
    breaking_line = f"- **Breaking Point**: {bp_status.markdown_text}"
    header = [
        f"- **Backend**: {backend}",
        f"- **Server**: {redact_url(server)}",
        f"- **Context Window**: {context_size:,} tokens",
        f"- **Executed Levels**: {len(level_results)}",
        breaking_line,
        (
            f"- **First Degradation**: {first_degradation:.0%}"
            if first_degradation is not None
            else "- **First Degradation**: none"
        ),
    ]
    if stop_reason is not None:
        header.append(f"- **Stopped Early**: {stop_reason}")
    held_out = held_out_ids(scenario_metadata)
    seen_held_out: set[str] = set()
    markdown: list[str] = []
    for index, level in enumerate(level_results, start=1):
        fill_line = f"- **Fill Tokens**: {level['fill_tokens']:,}"
        if level.get("fill_tokens_estimated"):
            fill_line += " (target; not measured, the server has no compatible /tokenize)"
        score = level["score_pct"]
        excluded = set(level.get("excluded_scenarios") or ())
        markdown.extend(
            [
                f"## Level {index} — {level['ratio']:.0%}",
                "",
                fill_line,
                (
                    f"- **Pass Rate**: {score:.1f}%"
                    if score is not None
                    else "- **Pass Rate**: n/a (no scenario was scored)"
                ),
            ]
        )
        if level.get("excluded_count"):
            markdown.append(
                f"- **Excluded**: {level['excluded_count']} "
                "(infrastructure failures, not counted in the pass rate)"
            )
        if level.get("error"):
            markdown.append(f"- **Level Error**: {redact_urls(str(level['error']))}")
        markdown.append("")
        for scenario in level["scenario_results"]:
            sid = str(scenario["scenario_id"])
            status = str(scenario["status"])
            if sid in excluded:
                status += " (excluded from scoring)"
            if sid in held_out or scenario.get("held_out"):
                seen_held_out.add(sid)
                markdown.extend(
                    [
                        f"### {sid}",
                        "",
                        f"- **Status**: {status}",
                        f"- **Points**: {scenario['points']} / 2",
                        "",
                        "_Held-out scenario: title, summary, and trace withheld._",
                        "",
                    ]
                )
            else:
                markdown.extend(
                    [
                        f"### {sid}",
                        "",
                        f"- **Status**: {status}",
                        f"- **Points**: {scenario['points']} / 2",
                        f"- **Summary**: {scenario.get('summary') or ''}",
                        f"- **Expected**: {scenario.get('expected_behavior') or ''}",
                        "- **Tool Calls**: "
                        + (", ".join(scenario.get("tool_calls_made") or []) or "none"),
                        "",
                        "#### Full trace",
                        "",
                        *trace_block(scenario.get("raw_log", "")),
                        "",
                    ]
                )
    if seen_held_out:
        markdown.extend(_render_held_out_note(sorted(seen_held_out), scenario_packs))
        markdown.append("")
    return ModeReport(
        title="Context Pressure Sweep",
        display_name=model,
        mode="context-pressure-sweep",
        label=label,
        header=tuple(header),
        body=tuple(markdown),
    )
