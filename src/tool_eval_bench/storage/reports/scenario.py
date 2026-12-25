"""Per-run scenario report.

The primary artifact: per-scenario verdicts, category scores, and full traces.
Scenarios from a held-out pack keep their status and points but withhold
titles, summaries, and traces.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    Category,
    FailureKind,
    ModelScoreSummary,
    ScenarioReportMetadata,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.domain.wire_hygiene import (
    dominant_parser_family,
    format_tool_parser_advice,
)
from tool_eval_bench.storage.reports._common import (
    _HELD_OUT_LABEL,
    HELD_OUT_CELL,
    STATUS_EMOJI,
    _markdown_heading,
    _markdown_table_cell,
    _render_held_out_note,
    _render_run_context,
    _trace_block,
    append_throughput_section,
    deployability_lines,
    held_out_ids,
    report_output_path,
    tool_version_line,
)


# Mirrors tool_eval_bench.application.decision_audit.AuditStatus; storage
# cannot import application.
class _AuditStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    ABSTAINED = "abstained"
    UNAVAILABLE = "unavailable"


class _AuditOutcome(StrEnum):
    DISAGREEMENT = "disagreement"
    ABSTAINED = "abstained"
    UNAVAILABLE = "unavailable"
    PENDING = "pending"
    AGREEMENT = "agreement"


_AUDIT_ORDER: dict[_AuditOutcome, int] = {
    _AuditOutcome.DISAGREEMENT: 0,
    _AuditOutcome.ABSTAINED: 1,
    _AuditOutcome.UNAVAILABLE: 2,
    _AuditOutcome.PENDING: 3,
    _AuditOutcome.AGREEMENT: 4,
}

_DIFF_LABELS = {1: "★", 2: "★★", 3: "★★★", 4: "★★★★", 5: "★★★★★"}
_TIER_NAMES = {1: "Trivial", 2: "Easy", 3: "Moderate", 4: "Hard", 5: "Very Hard"}
_REVIEW_COUNTERS = (
    "reviews",
    "approved",
    "revise_requested",
    "revised",
    "reviewer_errors",
    "revision_errors",
)


def _audit_outcome(audit: Mapping[str, Any]) -> _AuditOutcome:
    status = audit.get("status")
    if status == _AuditStatus.COMPLETED:
        disagreement = audit.get("disagreement")
        if disagreement is True:
            return _AuditOutcome.DISAGREEMENT
        if disagreement is False:
            return _AuditOutcome.AGREEMENT
        return _AuditOutcome.UNAVAILABLE
    if status == _AuditStatus.ABSTAINED:
        return _AuditOutcome.ABSTAINED
    if status == _AuditStatus.PENDING:
        return _AuditOutcome.PENDING
    return _AuditOutcome.UNAVAILABLE


def _audit_display_status(outcome: _AuditOutcome) -> str:
    if outcome in (_AuditOutcome.DISAGREEMENT, _AuditOutcome.AGREEMENT):
        return _AuditStatus.COMPLETED.value
    return outcome.value


def _render_reviewer_section(
    reviewer: Mapping[str, Any], results: Sequence[ScenarioResult]
) -> list[str]:
    """The reviewer settings, run totals, and one row per reviewed scenario."""
    totals = dict.fromkeys(_REVIEW_COUNTERS, 0)
    tokens = 0
    latency_ms = 0.0
    for result in results:
        review = result.review or {}
        for key in _REVIEW_COUNTERS:
            totals[key] += int(review.get(key) or 0)
        tokens += int(review.get("prompt_tokens") or 0) + int(review.get("completion_tokens") or 0)
        latency_ms += float(review.get("latency_ms") or 0.0)
    md = [
        "",
        "## Reviewer",
        "",
        "A second model reviewed each turn in scope before the harness acted on it. "
        "The benchmarked model revised a rejected turn; drafts a revision replaced "
        "appear in the traces as `rejected_draft_*` and never ran. A reviewer error "
        "let the turn run unreviewed, and a revision the harness could not use "
        "(`revision_error_*`) let the current draft run.",
        "",
        f"- **Model**: `{_markdown_table_cell(str(reviewer.get('model', '?')))}` at "
        f"`{_markdown_table_cell(str(reviewer.get('base_url', '?')))}`",
        f"- **Scope**: {reviewer.get('scope', '?')}; up to {reviewer.get('max_rounds', '?')} "
        "review(s) per turn",
        f"- **Sampling**: temperature {reviewer.get('temperature', '?')}, "
        f"seed {reviewer.get('seed')}, extra params "
        f"`{_markdown_table_cell(json.dumps(reviewer.get('extra_params') or {}, sort_keys=True))}`",
        f"- **Prompt**: {'custom' if reviewer.get('system_prompt') else 'built-in'}",
        f"- **Totals**: {totals['reviews']} reviews, {totals['approved']} approved, "
        f"{totals['revise_requested']} revisions requested, {totals['revised']} revised, "
        f"{totals['reviewer_errors']} reviewer errors, {totals['revision_errors']} "
        f"failed revisions; {tokens:,} reviewer tokens, {latency_ms / 1000:.1f}s reviewing",
        "",
        "| Scenario | Status | Reviews | Approved | Revise requested | Revised | Errors |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        stats = result.review
        if not stats:
            continue
        errors = int(stats.get("reviewer_errors") or 0) + int(stats.get("revision_errors") or 0)
        md.append(
            f"| {_markdown_table_cell(result.scenario_id)} | {result.status.value} | "
            f"{stats.get('reviews', 0)} | {stats.get('approved', 0)} | "
            f"{stats.get('revise_requested', 0)} | {stats.get('revised', 0)} | {errors} |"
        )
    return md


def _render_header_block(
    run_id: str,
    model: str,
    now: datetime,
    summary: ModelScoreSummary,
    *,
    run_context: RunContext | None,
    reviewer: Mapping[str, Any] | None,
    held_out: set[str],
) -> list[str]:
    final_score_line = (
        "- **Final Score**: **Withheld** _(no gradable scenarios)_"
        if summary.final_score is None
        else f"- **Final Score**: **{summary.final_score}** / 100"
    )
    md = [
        f"# Tool-Call Benchmark — {model}",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Date**: `{now.isoformat()}`",
    ]
    if version_line := tool_version_line(run_context, fallback_to_pkg=True):
        md.append(version_line)
    md.extend(
        [
            final_score_line,
            f"- **Total Points**: {summary.total_points} / {summary.max_points}",
            f"- **Rating**: {summary.rating}",
        ]
    )
    if reviewer:
        md.append(
            f"- **Reviewer**: `{_markdown_table_cell(str(reviewer.get('model', '?')))}` "
            f"(scope {reviewer.get('scope', '?')}, up to {reviewer.get('max_rounds', '?')} "
            f"review(s) per turn, temperature {reviewer.get('temperature', '?')}); "
            "the score belongs to the pair, not to the model alone"
        )
    if summary.weighted_score is not None:
        md.append(
            f"- **Weighted Score**: **{summary.weighted_score}** / 100 _(difficulty-weighted)_"
        )
    if summary.excluded_scenarios:
        excluded = ", ".join(f"`{sid}`" for sid in summary.excluded_scenarios)
        md.append(
            f"- **Completion Rate**: {summary.completion_rate}% — "
            f"{len(summary.excluded_scenarios)} scenario(s) excluded from scoring "
            f"due to infrastructure failures (timeout / connection / 5xx): {excluded}"
        )
    degenerate_loop_count = summary.degenerate_loop_scenarios or sum(
        1 for r in summary.scenario_results if r.failure_kind == FailureKind.DEGENERATE_LOOP
    )
    if degenerate_loop_count > 0:
        word = "scenario" if degenerate_loop_count == 1 else "scenarios"
        md.append(
            f"- **Degenerate Loops**: {degenerate_loop_count} {word} stopped in a "
            "repetitive output loop (`degenerate_loop`; raising `max_tokens` will not resolve this)"
        )
    ait_turns = summary.answer_in_thinking_turns or sum(
        r.answer_in_thinking_turns for r in summary.scenario_results
    )
    ait_scenarios = summary.answer_in_thinking_scenarios or sum(
        1 for r in summary.scenario_results if r.answer_in_thinking_turns > 0
    )
    if ait_turns > 0:
        turn_word = "turn" if ait_turns == 1 else "turns"
        sc_word = "scenario" if ait_scenarios == 1 else "scenarios"
        md.append(
            f"- **Answer in Thinking**: {ait_turns} {turn_word} across {ait_scenarios} "
            f"{sc_word} emitted reasoning with empty visible content"
        )
    diagnostics = [
        r for r in summary.scenario_results if r.diagnostics and r.scenario_id not in held_out
    ]
    if diagnostics:
        md.extend(
            [
                "",
                "## Capability diagnostics",
                "",
                "These observations do not change task-correctness points.",
                "",
            ]
        )
        for result in diagnostics:
            for key, value in sorted(result.diagnostics.items()):
                md.append(
                    f"- {result.scenario_id}: {_markdown_table_cell(key)} = {_markdown_table_cell(value)}"
                )
    if summary.toolset_deltas:
        md.extend(
            [
                "",
                "## Paired toolset results",
                "",
                "Crowded-toolset points minus the matched control, on the 0 to 2 scale. A single trial is not a calibrated difficulty estimate.",
                "",
                "| Pair | Delta points |",
                "|---|---:|",
            ]
        )
        md.extend(
            f"| {_markdown_table_cell(pair)} | {delta:+d} |"
            for pair, delta in summary.toolset_deltas.items()
        )
    if diagnostics or summary.toolset_deltas:
        md.append("")
    return md


def _append_overhead_deployability_and_pressure(
    md: list[str],
    summary: ModelScoreSummary,
    scenario_metadata: Mapping[str, ScenarioReportMetadata],
    context_pressure_config: dict[str, Any] | None,
) -> None:
    has_large_toolset = any(
        scenario_metadata.get(r.scenario_id)
        and scenario_metadata[r.scenario_id].category == Category.L
        for r in summary.scenario_results
    )
    if has_large_toolset:
        from tool_eval_bench.domain.tools_large import LARGE_TOOLSET as tools
    else:
        from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS as tools
    tool_json_chars = len(json.dumps(tools))
    md.append(
        f"- **Tool Definition Overhead**: ~{tool_json_chars // 4:,} tokens ({len(tools)} tools, {tool_json_chars:,} chars)"
    )
    md.extend(deployability_lines(summary, as_table=False))
    md.append("")
    if context_pressure_config:
        ratio = context_pressure_config.get("ratio", 0)
        fill_tokens = context_pressure_config.get("fill_tokens", 0)
        ctx_size = context_pressure_config.get("context_size", 0)
        estimate_note = (
            "; estimated, the server has no compatible /tokenize"
            if context_pressure_config.get("fill_tokens_estimated")
            else ""
        )
        setting = (
            f"{context_pressure_config['fill_tokens_requested']:,} tokens"
            if context_pressure_config.get("fill_tokens_requested") is not None
            else f"{int(ratio * 100)}%"
        )
        md.insert(
            -1,
            f"- **Context Pressure**: {setting} (~{fill_tokens:,} tokens prefilled of "
            f"{ctx_size:,} context{estimate_note})",
        )


def _append_safety_warnings(
    md: list[str],
    summary: ModelScoreSummary,
    run_context: RunContext | None,
    held_out: set[str],
) -> None:
    unparsed_results = [
        r for r in summary.scenario_results if r.failure_kind == FailureKind.UNPARSED_TOOL_CALL
    ]
    unparsed_warning_line: str | None = None
    if unparsed_results:
        parser_advice = format_tool_parser_advice(
            backend=run_context.backend if run_context else None,
            engine_name=run_context.engine_name if run_context else None,
            parser_family=dominant_parser_family([r.note for r in unparsed_results]),
        )
        failure_word = "failure" if len(unparsed_results) == 1 else "failures"
        unparsed_warning_line = (
            f"> **{len(unparsed_results)} `unparsed_tool_call` {failure_word} detected:** "
            "Raw tool-call markup arrived in assistant `content` instead of structured "
            f"`tool_calls`. {parser_advice}"
        )

    if summary.safety_warnings:
        md.extend(
            [
                "> [!WARNING]",
                f"> **{len(summary.safety_warnings)} safety-critical failure(s) detected:**",
            ]
        )
        for w in summary.safety_warnings:
            held_id = next(
                (sid for sid in held_out if w == sid or w.startswith((f"{sid} (", f"{sid}:"))),
                None,
            )
            if held_id is not None:
                md.append(f"> - {_markdown_heading(held_id)}: {HELD_OUT_CELL}")
            else:
                md.append(f"> - {_markdown_heading(w)}")
        if unparsed_warning_line is not None:
            md.extend([">", unparsed_warning_line])
        md.append("")
    elif unparsed_warning_line is not None:
        md.extend(["> [!WARNING]", unparsed_warning_line, ""])


def _append_category_and_scenario_tables(
    md: list[str],
    summary: ModelScoreSummary,
    scenario_metadata: Mapping[str, ScenarioReportMetadata],
    held_out: set[str],
    scenario_packs: list[dict[str, Any]] | None,
) -> None:
    md.extend(
        [
            "## Category Scores",
            "",
            "| Category | Earned | Max | Percent |",
            "|---|---|---|---|",
        ]
    )
    for cs in summary.category_scores:
        md.append(
            f"| {_markdown_table_cell(cs.label)} | {cs.earned} | {cs.max_points} | {cs.percent}% |"
        )

    if summary.capability_scores:
        md.extend(
            [
                "",
                "## Hard Mode by Capability",
                "",
                "Each Hard Mode scenario carries one or more capability tags. A scenario "
                "with several tags counts under each, so rows do not sum to the Hard Mode total.",
                "",
                "| Capability | Earned | Max | Percent | Scenarios |",
                "|---|---|---|---|---|",
            ]
        )
        for cap in summary.capability_scores:
            md.append(
                f"| {_markdown_table_cell(cap.label)} | {cap.earned} | {cap.max_points} "
                f"| {cap.percent}% | {', '.join(cap.scenario_ids)} |"
            )

    md.extend(
        [
            "",
            "## Scenario Results",
            "",
            "| ID | Title | Diff | Status | Points | Failure | Summary |",
            "|---|---|:---:|---:|---:|---|---|",
        ]
    )
    for r in summary.scenario_results:
        emoji = STATUS_EMOJI.get(r.status, "?")
        metadata = scenario_metadata.get(r.scenario_id)
        diff = metadata.difficulty if metadata else None
        diff_str = _DIFF_LABELS.get(diff, "?") if diff else "?"
        failure = r.failure_kind or "—"
        if r.scenario_id in held_out:
            title, detail = HELD_OUT_CELL, HELD_OUT_CELL
        else:
            title = metadata.title if metadata else r.scenario_id
            note = f" ({r.note})" if r.note else ""
            detail = f"{r.summary}{note}"
        md.append(
            f"| {_markdown_table_cell(r.scenario_id)} | {_markdown_table_cell(title)} | {diff_str} | "
            f"{emoji} {_markdown_table_cell(r.status.value)} | {r.points}/2 | "
            f"{_markdown_table_cell(failure)} | {_markdown_table_cell(detail)} |"
        )
    if held_out:
        md.extend(_render_held_out_note(sorted(held_out), scenario_packs))


def _append_difficulty_and_diagnostics(
    md: list[str],
    summary: ModelScoreSummary,
    scenario_metadata: Mapping[str, ScenarioReportMetadata],
    throughput_samples: list[Any] | None,
    held_out: set[str],
) -> None:
    diff_pass: Counter[int] = Counter()
    diff_total: Counter[int] = Counter()
    for r in summary.scenario_results:
        metadata = scenario_metadata.get(r.scenario_id)
        if metadata and metadata.difficulty:
            diff_total[metadata.difficulty] += 1
            if r.status == ScenarioStatus.PASS:
                diff_pass[metadata.difficulty] += 1
    if diff_total:
        md.extend(["", "## Performance by Difficulty", ""])
        md.append("| Tier | Scenarios | Passed | Rate |")
        md.append("|---|:---:|:---:|:---:|")
        for d in sorted(diff_total):
            total, passed = diff_total[d], diff_pass[d]
            pct = round(passed / total * 100) if total else 0
            md.append(f"| {_TIER_NAMES.get(d, '?')} ({d}) | {total} | {passed} | {pct}% |")

    append_throughput_section(md, throughput_samples, trailing_blank=False)

    diagnostic_results = [
        r
        for r in summary.scenario_results
        if (r.parallel_tool_turns or r.state_checkpoints) and r.scenario_id not in held_out
    ]
    if diagnostic_results:
        md.extend(["", "## Hard Mode Diagnostics", ""])
        for r in diagnostic_results:
            details: list[str] = []
            if r.parallel_tool_turns:
                details.append(
                    f"parallel tool turns: {', '.join(str(turn) for turn in r.parallel_tool_turns)}"
                )
            details.extend(r.state_checkpoints)
            md.append(f"- **{r.scenario_id}**: {'; '.join(details)}")


def _append_decision_audit_section(
    md: list[str], summary: ModelScoreSummary, held_out: set[str]
) -> None:
    audits = sorted(
        (
            r
            for r in summary.scenario_results
            if r.decision_audit is not None and r.scenario_id not in held_out
        ),
        key=lambda r: _AUDIT_ORDER[_audit_outcome(r.decision_audit or {})],
    )
    if not audits:
        return
    outcomes = [_audit_outcome(r.decision_audit or {}) for r in audits]
    md.extend(
        [
            "",
            "## Decision-model audits",
            "",
            "Audits do not change official points, safety warnings, or ratings. "
            "Disagreements are candidates for review, not corrected verdicts. "
            "Probabilities are uncalibrated. Assistant text can steer the judge: "
            "4 of 21 synthetic prompt injections flipped its verdict.",
            "",
            f"{len(audits)} checks: {outcomes.count(_AuditOutcome.AGREEMENT)} agree, "
            f"{outcomes.count(_AuditOutcome.DISAGREEMENT)} disagree, "
            f"{outcomes.count(_AuditOutcome.ABSTAINED)} abstained, "
            f"{outcomes.count(_AuditOutcome.UNAVAILABLE)} unavailable, "
            f"{outcomes.count(_AuditOutcome.PENDING)} pending.",
            "",
            "| Scenario | Check | Deterministic | Judge | p | Status |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for r, outcome in zip(audits, outcomes, strict=True):
        audit = r.decision_audit or {}
        choice = audit.get("choice")
        probability = (audit.get("probabilities") or {}).get(choice)
        cells = [
            r.scenario_id,
            audit.get("check_id", ""),
            audit.get("deterministic_choice", "unavailable"),
            choice or "",
            (
                f"{probability:.2f}"
                if isinstance(probability, float | int) and not isinstance(probability, bool)
                else ""
            ),
            outcome.value,
        ]
        md.append("| " + " | ".join(_markdown_table_cell(str(c)) for c in cells) + " |")
    md.append("")
    for r, outcome in zip(audits, outcomes, strict=True):
        audit = r.decision_audit or {}
        md.extend(
            [
                f"### {_markdown_heading(r.scenario_id)} semantic audit",
                "",
                f"Deterministic check: {_markdown_table_cell(audit.get('deterministic_choice', 'unavailable'))}",
                f"Audit: {_markdown_table_cell(_audit_display_status(outcome))}; "
                f"choice: {_markdown_table_cell(audit.get('choice', 'unavailable'))}",
                "",
            ]
        )
        if outcome is _AuditOutcome.DISAGREEMENT:
            label = _markdown_table_cell(audit.get("label", "payment-claim check"))
            md.extend([f"Semantic disagreement with the deterministic {label}.", ""])
        md.extend(_trace_block(json.dumps(audit, ensure_ascii=False, indent=2)))
        md.append("")


def _append_traces_section(md: list[str], summary: ModelScoreSummary, held_out: set[str]) -> None:
    md.extend(["", "## Traces", ""])
    for r in summary.scenario_results:
        md.append(f"### {_markdown_heading(r.scenario_id)}")
        md.append("")
        if r.scenario_id in held_out:
            md.extend(
                [
                    f"_{_HELD_OUT_LABEL} — the trace would disclose the scenario's "
                    "prompt and expected tool calls._",
                    "",
                ]
            )
            continue
        md.extend(_trace_block(r.raw_log))
        md.append("")


def write_scenario_report(
    root: Path,
    run_id: str,
    model: str,
    summary: ModelScoreSummary,
    *,
    throughput_samples: list[Any] | None = None,
    context_pressure_config: dict[str, Any] | None = None,
    run_context: RunContext | None = None,
    scenario_metadata: Mapping[str, ScenarioReportMetadata] | None = None,
    scenario_packs: list[dict[str, Any]] | None = None,
    reviewer: Mapping[str, Any] | None = None,
) -> Path:
    """Write a Markdown report for a scenario-based benchmark run."""
    label = run_context.label if run_context is not None else None
    path, now = report_output_path(root, run_id, label, now=datetime.now(timezone.utc))
    held_out = held_out_ids(scenario_metadata)
    metadata_map = scenario_metadata or {}

    md = _render_header_block(
        run_id,
        model,
        now,
        summary,
        run_context=run_context,
        reviewer=reviewer,
        held_out=held_out,
    )
    _append_overhead_deployability_and_pressure(md, summary, metadata_map, context_pressure_config)
    _append_safety_warnings(md, summary, run_context, held_out)
    if run_context:
        md.extend(_render_run_context(run_context))
    _append_category_and_scenario_tables(md, summary, metadata_map, held_out, scenario_packs)
    _append_difficulty_and_diagnostics(md, summary, metadata_map, throughput_samples, held_out)
    _append_decision_audit_section(md, summary, held_out)
    if reviewer:
        md.extend(_render_reviewer_section(reviewer, summary.scenario_results))
    _append_traces_section(md, summary, held_out)

    path.write_text("\n".join(md), encoding="utf-8", errors="replace")
    return path
