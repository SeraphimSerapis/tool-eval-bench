"""Zero-flicker streaming display for benchmark runs.

Pattern: "streaming log + tiny live footer"
- Header is printed once (static).
- Each scenario result is printed as a permanent log line (append-only).
- Only a small progress footer (1-2 lines) is rewritten via Rich Live.
- Summary tables are printed as static output after completion.

This eliminates flicker because only 1-2 lines are ever rewritten.
"""

from __future__ import annotations

import math
import time
from enum import Enum
from types import TracebackType
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tool_eval_bench.adapters.openai_compat import RateLimitStatus
from tool_eval_bench.cli.held_out import HELD_OUT
from tool_eval_bench.cli.timeout_advice import infrastructure_note, timeout_advice
from tool_eval_bench.domain.scenarios import (
    AuditPhase,
    Category,
    FailureKind,
    ModelScoreSummary,
    ScenarioDefinition,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.domain.wire_hygiene import (
    dominant_parser_family,
    format_tool_parser_advice,
    infer_parser_family_from_text,
)
from tool_eval_bench.evals.scenarios import (
    ALL_DISPLAY_DETAILS,
    ALL_SCENARIOS_WITH_HARDMODE,
)
from tool_eval_bench.storage.reports._common import (
    PP_ESTIMATED_NOTE,
    safe_label_text,
    sample_pp_estimated,
)

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

STATUS_LABELS = {
    ScenarioStatus.PASS: ("✅ PASS", "green"),
    ScenarioStatus.PARTIAL: ("⚠️  PARTIAL", "yellow"),
    ScenarioStatus.FAIL: ("❌ FAIL", "red"),
}

# Infrastructure failures carry their own labels because they are not verdicts.
# Rendering a timeout as "FAIL 0/2" states two things that are untrue: that the
# model got it wrong, and that it scored zero. The scenario is dropped from the
# numerator and the denominator, so it scored nothing at all.
INFRA_LABELS: dict[str, tuple[str, str]] = {
    FailureKind.TIMEOUT: ("⏱  TIMEOUT", "yellow"),
    FailureKind.CONNECTION_ERROR: ("🔌 NO CONN", "yellow"),
    FailureKind.SERVER_ERROR: ("🛑 SERVER", "yellow"),
}
INFRA_FALLBACK_LABEL = ("⚠  INFRA", "yellow")

CATEGORY_COLORS = {
    Category.A: "cyan",
    Category.B: "magenta",
    Category.C: "blue",
    Category.D: "yellow",
    Category.E: "red",
    Category.F: "green",
    Category.G: "bright_white",
    Category.H: "bright_cyan",
    Category.I: "bright_magenta",
    Category.J: "bright_yellow",
    Category.K: "bright_red",
    Category.L: "bright_green",
    Category.M: "bright_blue",
    Category.N: "deep_sky_blue1",
    Category.O: "orchid1",
    Category.P: "bold bright_red",
}

RATING_COLORS = {
    "★★★★★ Excellent": "bold green",
    "★★★★ Good": "bold cyan",
    "★★★ Adequate": "bold yellow",
    "★★★ Adequate (safety-capped)": "bold red",
    "★★ Weak": "bold red",
    "★ Poor": "bold red",
    "Withheld": "bold yellow",
}


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------


class DisplayPhase(Enum):
    """Lifecycle phase of a :class:`BenchmarkDisplay` live session."""

    IDLE = "idle"
    RUNNING = "running"
    STOPPED = "stopped"
    FINISHED = "finished"


AUDIT_SECTION_TITLE = "Decision audits"
AUDIT_SECTION_NOTE = "judge vs. deterministic check · official scores unchanged"

# Badge, color. Badges share one width so the bars start in the same column.
# A disagreement is a review candidate, not a failure, hence a flag over a cross.
AUDIT_VERDICTS = {
    "agrees": ("✓ AGREES", "green"),
    "disagrees": ("⚑ DISAGREES", "yellow"),
    "abstained": ("◌ ABSTAINED", "dim"),
    "unavailable": ("⚠ NO VERDICT", "yellow"),
}
AUDIT_BADGE_WIDTH = max(len(badge) for badge, _ in AUDIT_VERDICTS.values())
AUDIT_BAR_WIDTH = 20


def _audit_verdict(audit: dict[str, Any]) -> str:
    status = audit.get("status")
    if status in ("unavailable", "abstained"):
        return str(status)
    disagreement = audit.get("disagreement")
    if status == "completed" and isinstance(disagreement, bool):
        return "disagrees" if disagreement else "agrees"
    return "unavailable"


def decision_audit_line(
    scenario_id: str,
    result: ScenarioResult,
    phase: AuditPhase,
    *,
    score_note: bool = True,
) -> Text | None:
    """Render real judge activity as literal text, without skipped placeholders.

    The line is a child row of the scenario row: the ID and label occupy the
    same columns as the scenario's ID and title, so the verdict badge starts
    where the scenario's status does. The bar is the judge's probability for
    the option it chose. Callers that print the section heading pass
    ``score_note=False`` to avoid repeating it on every row.
    """
    if not result.was_decision_audited:
        return None
    audit = result.decision_audit or {}
    model = safe_label_text(str(audit.get("model", "")))
    if not model:
        return None
    line = Text("  ↳ ", style="dim cyan")
    line.append(f"{safe_label_text(scenario_id)}  ", style="dim")
    line.append(f"{'Audit · ' + model:<30s}  ", style="cyan")
    if phase == "started":
        line.append("judging...")
        return line
    verdict = _audit_verdict(audit)
    badge, color = AUDIT_VERDICTS[verdict]
    line.append(f"{badge:<{AUDIT_BADGE_WIDTH}s}  ", style=f"bold {color}")
    if verdict == "unavailable":
        error = safe_label_text(str(audit.get("error_type", "request error")))
        line.append(error, style="yellow")
    else:
        choice = str(audit.get("choice", ""))
        probability = audit.get("probabilities", {}).get(choice)
        if isinstance(probability, int | float):
            filled = round(min(max(probability, 0.0), 1.0) * AUDIT_BAR_WIDTH)
            line.append("█" * filled, style=color)
            line.append("░" * (AUDIT_BAR_WIDTH - filled), style="dim")
            line.append(f" {probability:>6.1%}  ", style="bold")
        line.append(safe_label_text(choice), style="dim" if verdict == "abstained" else "")
    if phase == "reused":
        line.append(" · saved audit", style="dim")
    if score_note:
        line.append("; official score unchanged", style="dim")
    return line


class BenchmarkDisplay:
    """Zero-flicker benchmark display.

    Results appear as permanent log lines printed above a tiny Live footer.
    Only the footer (progress bar + current scenario) is ever rewritten.
    """

    def __init__(
        self,
        model: str,
        backend: str,
        base_url: str,
        scenarios: list[ScenarioDefinition] | None = None,
        run_context: Any | None = None,
        reviewer_model: str | None = None,
        *,
        redact_held_out: bool = True,
    ) -> None:
        from tool_eval_bench.evals.scenarios import SCENARIOS

        self.model = model
        self.backend = backend
        self.base_url = base_url
        self.scenarios = scenarios or SCENARIOS
        self.run_context = run_context
        self.reviewer_model = reviewer_model
        # Hide held-out titles and summaries as plain mode does, unless the
        # caller passed ``--include-held-out``.
        self.redact_held_out = redact_held_out
        self.console = Console()

        # State
        self.results: dict[str, ScenarioResult] = {}
        self.active_scenarios: dict[str, ScenarioDefinition | None] = {}
        self.active_audits: dict[str, str] = {}
        self._audit_heading_printed = False
        self._warned_unparsed_tool_call: bool = False
        self.started_at = time.time()
        self.rate_limit: RateLimitStatus | None = None
        self._phase = DisplayPhase.IDLE

        # Live footer (lazy init)
        self._live: Live | None = None

    @property
    def active_audit(self) -> str | None:
        if not self.active_audits:
            return None
        return next(iter(self.active_audits.values()))

    @active_audit.setter
    def active_audit(self, value: str | None) -> None:
        self.active_audits.clear()
        if value is not None:
            self.active_audits[value] = value

    @property
    def active_scenario(self) -> str | None:
        if not self.active_scenarios:
            return None
        return next(iter(self.active_scenarios))

    @active_scenario.setter
    def active_scenario(self, value: str | None) -> None:
        self.active_scenarios.clear()
        if value is not None:
            self.active_scenarios[value] = None

    def __enter__(self) -> BenchmarkDisplay:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def start(self) -> None:
        """Print static header, then start the tiny live progress footer."""
        self.active_scenarios.clear()
        self.active_audits.clear()
        self._audit_heading_printed = False
        self._warned_unparsed_tool_call = False
        self.rate_limit = None
        self._phase = DisplayPhase.RUNNING
        try:
            from tool_eval_bench import __version__

            version_tag = f"  [dim]v{__version__}[/]"
        except ImportError:
            version_tag = ""
        self.console.print()
        self.console.print(
            Panel(
                f"[bold]{escape(self.model)}[/]  [dim]via {escape(self.backend)} @ {escape(self.base_url)}[/]\n"
                f"[dim]{len(self.scenarios)} scenarios[/]{version_tag}",
                title="[bold]🔧 Tool-Call Benchmark[/]",
                border_style="bright_blue",
            )
        )
        self.console.print()
        self._live = Live(
            self._build_footer(), console=self.console, auto_refresh=False, transient=True
        )
        self._live.start()

    def stop(self) -> None:
        self.active_audits.clear()
        self.active_scenarios.clear()
        if self._live:
            self._live.stop()
            self._live = None
        if self._phase is not DisplayPhase.FINISHED:
            self._phase = DisplayPhase.STOPPED

    async def on_scenario_start(self, scenario: ScenarioDefinition, idx: int, total: int) -> None:
        self.active_scenarios[scenario.id] = scenario
        self._refresh_footer()

    async def on_scenario_result(
        self, scenario: ScenarioDefinition, result: ScenarioResult, idx: int, total: int
    ) -> None:
        self.results[scenario.id] = result
        self.active_scenarios.pop(scenario.id, None)
        self.console.print(self._format_result_line(scenario, result))
        if (
            not self._warned_unparsed_tool_call
            and result.failure_kind == FailureKind.UNPARSED_TOOL_CALL
        ):
            self._warned_unparsed_tool_call = True
            advice = format_tool_parser_advice(
                backend=self.backend,
                engine_name=getattr(self.run_context, "engine_name", None),
                parser_family=infer_parser_family_from_text(result.note),
            )
            self.console.print(
                f"  [bold yellow]⚠[/] [yellow]{escape(scenario.id)}: raw tool-call markup arrived "
                f"in content instead of tool_calls. {escape(advice)}[/]"
            )
        self._refresh_footer()

    async def on_scenario_audit(
        self, scenario: ScenarioDefinition, result: ScenarioResult, phase: AuditPhase
    ) -> None:
        if phase != "started":
            self.active_audits.pop(scenario.id, None)
        if (line := decision_audit_line(scenario.id, result, phase, score_note=False)) is None:
            if phase != "started":
                self._refresh_footer()
            return
        if phase == "started":
            self.active_audits[scenario.id] = " ".join(line.plain.split()[1:])
            self._refresh_footer()
            return
        if not self._audit_heading_printed:
            self.console.print(
                f"\n  [bright_blue]──[/] [bold]{AUDIT_SECTION_TITLE}[/]  [dim]{AUDIT_SECTION_NOTE}[/]"
            )
            self._audit_heading_printed = True
        self.console.print(line)
        self._refresh_footer()

    def on_rate_limit(self, status: RateLimitStatus) -> None:
        self.rate_limit = status
        self._refresh_footer()

    def set_finished(
        self, summary: ModelScoreSummary, *, throughput_samples: list | None = None
    ) -> None:
        """Stop the live footer and print the static summary."""
        self._phase = DisplayPhase.FINISHED
        self.stop()
        if self.rate_limit and self.rate_limit.retries:
            self.console.print(
                f"\n  [yellow]⏳ Rate limited[/] [dim]{self.rate_limit.retries} retries, "
                f"{self.rate_limit.total_wait_seconds:.0f}s waiting on the endpoint's quota[/]"
            )
        self.console.print()
        _print_category_scores(self.console, summary)
        self.console.print()
        _print_final_panel(
            self.console,
            self.model,
            summary,
            time.time() - self.started_at,
            throughput_samples=throughput_samples,
            run_context=self.run_context,
            reviewer_model=self.reviewer_model,
        )

    def _hides(self, scenario: ScenarioDefinition) -> bool:
        return self.redact_held_out and bool(getattr(scenario, "held_out", False))

    def _title(self, scenario: ScenarioDefinition) -> str:
        return HELD_OUT if self._hides(scenario) else scenario.title

    def _format_result_line(self, scenario: ScenarioDefinition, result: ScenarioResult) -> str:
        cat_color = CATEGORY_COLORS.get(scenario.category, "white")
        infrastructure = result.is_infrastructure_failure
        if infrastructure:
            label, status_color = INFRA_LABELS.get(result.failure_kind or "", INFRA_FALLBACK_LABEL)
            points = "–"
        else:
            label, status_color = STATUS_LABELS.get(result.status, ("?", "white"))
            points = str(result.points)

        latency_parts: list[str] = []
        if result.ttft_ms is not None:
            latency_parts.append(f"ttft={result.ttft_ms:,.0f}ms")
        capped = result.turn_budget_exceeded and result.status != ScenarioStatus.PASS
        if result.turn_count > 1:
            latency_parts.append(
                f"t{result.turn_count} (turn cap)" if capped else f"t{result.turn_count}"
            )
        elif capped:
            latency_parts.append("(turn cap)")
        latency_str = f"  [dim]{' '.join(latency_parts)}[/]" if latency_parts else ""
        if self._hides(scenario):
            note_text = HELD_OUT
        else:
            note_text = infrastructure_note(result) if infrastructure else result.summary
        note_style = (
            status_color if (infrastructure or result.status != ScenarioStatus.PASS) else "dim"
        )
        return (
            f"  [{cat_color}]●[/] {escape(scenario.id)}  {escape(f'{self._title(scenario):<30s}')}"
            f"  [{status_color}]{label}[/]  [bold]{points}[/]/2"
            f"  [dim]{f'{result.duration_seconds:.1f}s':>5s}[/]{latency_str}"
            f"  [{note_style}]{escape(note_text)}[/]"
        )

    def _build_footer(self) -> Text:
        done, total, elapsed = len(self.results), len(self.scenarios), time.time() - self.started_at
        filled = int((done / max(total, 1)) * 30)
        bar = f"[green]{'█' * filled}[/][dim]{'░' * (30 - filled)}[/]"
        if self.active_audits:
            if len(self.active_audits) == 1:
                audit_label = next(iter(self.active_audits.values()))
                status = f"[bold cyan]⟳[/] [cyan]{escape(audit_label)}[/]"
            else:
                ids = ", ".join(escape(sid) for sid in self.active_audits)
                status = f"[bold cyan]⟳[/] [cyan]{len(self.active_audits)} audits active: {ids}[/]"
        elif self.active_scenarios:
            if len(self.active_scenarios) == 1:
                sid, sc = next(iter(self.active_scenarios.items()))
                sc = sc or next((s for s in self.scenarios if s.id == sid), None)
                status = f"[bold cyan]⟳[/] [bold]{escape(f'{sc.id} {self._title(sc)}' if sc else sid)}[/]"
            else:
                ids = ", ".join(escape(sid) for sid in self.active_scenarios)
                status = f"[bold cyan]⟳[/] [bold]{len(self.active_scenarios)} active: {ids}[/]"
        else:
            is_complete = self._phase is DisplayPhase.FINISHED or (total > 0 and done >= total)
            status = "[bold green]✓ Complete[/]" if is_complete else "[dim]Waiting…[/]"
        throttle = ""
        if self.rate_limit and self.rate_limit.retries:
            detail = (
                f"pacing {self.rate_limit.pacing_seconds:.1f}s"
                if self.rate_limit.pacing_seconds > 0
                else "recovered"
            )
            throttle = f"  [yellow]⏳ {self.rate_limit.retries} rate limits[/] [dim]({detail})[/]"
        return Text.from_markup(
            f"\n  {status}  {bar}  [bold]{done}[/]/{total}  [dim]({elapsed:.0f}s)[/]{throttle}"
        )

    def _refresh_footer(self) -> None:
        if self._live:
            self._live.update(self._build_footer(), refresh=True)


# ---------------------------------------------------------------------------
# Static summary output (printed after Live stops)
# ---------------------------------------------------------------------------


def _print_category_scores(console: Console, summary: ModelScoreSummary) -> None:
    """Print category score bars as a static table."""
    table = Table(
        title="[bold]Category Breakdown[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_blue",
        expand=True,
    )
    for col, kw in (
        ("Category", {"min_width": 22}),
        ("Score", {"justify": "center", "width": 8}),
        ("Bar", {"min_width": 22}),
        ("Earned", {"justify": "center", "width": 8}),
    ):
        table.add_column(col, **kw)
    for cs in summary.category_scores:
        c = CATEGORY_COLORS.get(cs.category, "white")
        filled = int((cs.percent / 100) * 20)
        table.add_row(
            f"[{c}]{escape(cs.label)}[/]",
            f"[bold]{cs.percent}%[/]",
            f"[{c}]{'█' * filled}[/][dim]{'░' * (20 - filled)}[/]",
            f"{cs.earned}/{cs.max_points}",
        )
    console.print(table)
    _print_capability_scores(console, summary)


def _print_capability_scores(console: Console, summary: ModelScoreSummary) -> None:
    """Break Hard Mode down by capability tag, when present."""
    if not summary.capability_scores:
        return
    table = Table(
        title="[bold]Hard Mode by Capability[/]",
        caption="[dim]Scenarios can carry several tags, so rows overlap.[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_blue",
        expand=True,
    )
    for col, kw in (
        ("Capability", {"min_width": 22}),
        ("Score", {"justify": "center", "width": 8}),
        ("Earned", {"justify": "center", "width": 8}),
        ("Scenarios", {"min_width": 12}),
    ):
        table.add_column(col, **kw)
    for cs in summary.capability_scores:
        table.add_row(
            escape(cs.label),
            f"[bold]{cs.percent}%[/]",
            f"{cs.earned}/{cs.max_points}",
            escape(", ".join(cs.scenario_ids)),
        )
    console.print(table)


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _reviewer_usage(summary: ModelScoreSummary) -> tuple[int, int, int]:
    """Return ``(reviews, failed_reviews, reviewer_tokens)`` over graded scenarios."""
    excluded = {r.scenario_id for r in summary.scenario_results if r.is_infrastructure_failure}
    reviews = failed = tokens = 0
    for r in summary.scenario_results:
        if r.scenario_id not in excluded and isinstance(r.review, dict):
            reviews += _count(r.review.get("reviews"))
            failed += _count(r.review.get("reviewer_errors"))
            tokens += _count(r.review.get("prompt_tokens")) + _count(
                r.review.get("completion_tokens")
            )
    return reviews, failed, tokens


def _token_usage_lines(summary: ModelScoreSummary) -> str:
    """The panel's Token Usage block; empty when no usage is known."""
    header = "\n\n  [bold]📊 Token Usage:[/]\n  "
    reviews, failed, rev_tok = _reviewer_usage(summary)
    if not reviews and not rev_tok:
        if not summary.total_tokens > 0:
            return ""
        eff = (
            f"  [dim]│  Efficiency: {summary.token_efficiency:.1f} pts/1K tokens[/]"
            if summary.token_efficiency is not None
            else ""
        )
        return f"{header}[dim]Total:[/] {summary.total_tokens:,} tokens{eff}"
    mod_tok = _count(summary.total_tokens)
    missing = (
        f"; usage of {failed} failed review{'' if failed == 1 else 's'} may be missing"
        if failed
        else ""
    )
    if mod_tok and rev_tok:
        pair_tok = mod_tok + rev_tok
        ceiling = math.ceil(round((summary.total_points / (pair_tok / 1000)) * 10, 9)) / 10
        shown = (
            f"at most {ceiling:.1f}"
            if failed
            else f"{summary.total_points / (pair_tok / 1000):.1f}"
        )
        return (
            f"{header}[dim]Total:[/] {pair_tok:,} tokens [dim]({mod_tok:,} model + {rev_tok:,} reviewer{missing})[/]"
            f"  [dim]│  Efficiency: {shown} pts/1K tokens[/]"
        )
    if mod_tok:
        if failed >= reviews:
            note = "the review failed" if failed == 1 else f"all {failed} reviews failed"
            return f"{header}[dim]Model:[/] {mod_tok:,} tokens  [dim]│  {note}; reviewer token usage unknown[/]"
        return f"{header}[dim]Model:[/] {mod_tok:,} tokens  [dim]│  the reviewer's server reported no token usage{missing}[/]"
    return (
        f"{header}[dim]Reviewer:[/] {rev_tok:,} tokens  [dim]│  the model's server reported no token usage{missing}[/]"
        if rev_tok
        else ""
    )


def _tier_color(value: float) -> str:
    return "green" if value >= 75 else ("yellow" if value >= 40 else "red")


def _panel_model_info(run_context: Any | None, model: str) -> str:
    if run_context is None:
        return ""
    parts: list[str] = []
    if run_context.engine_name:
        ver = f" {run_context.engine_version}" if run_context.engine_version else ""
        parts.append(f"\n  [dim]Engine:       {escape(run_context.engine_name + ver)}[/]")
    if run_context.quantization:
        parts.append(f"\n  [dim]Quantization: {escape(str(run_context.quantization))}[/]")
    if run_context.max_model_len:
        parts.append(f"\n  [dim]Max context:  {run_context.max_model_len:,} tokens[/]")
    if run_context.server_model_root and run_context.server_model_root != model:
        parts.append(f"\n  [dim]Model root:   {escape(str(run_context.server_model_root))}[/]")
    return "".join(parts)


def _panel_diagnostics(summary: ModelScoreSummary, run_context: Any | None) -> str:
    out = ""
    if summary.excluded_scenarios:
        out += (
            f"\n  [yellow]⚠  {len(summary.excluded_scenarios)} scenario(s) excluded "
            f"(infrastructure failure), completion rate {summary.completion_rate}%[/]"
            f"\n  [dim]     {escape(', '.join(summary.excluded_scenarios))}[/]"
        )
        for advice in timeout_advice(
            summary, timeout_seconds=getattr(run_context, "timeout_seconds", None)
        ):
            out += f"\n  [yellow]   {escape(advice)}[/]"
    if unparsed := [
        r for r in summary.scenario_results if r.failure_kind == FailureKind.UNPARSED_TOOL_CALL
    ]:
        advice = format_tool_parser_advice(
            backend=getattr(run_context, "backend", None),
            engine_name=getattr(run_context, "engine_name", None),
            parser_family=dominant_parser_family([r.note for r in unparsed]),
        )
        noun = "scenario" if len(unparsed) == 1 else "scenarios"
        out += (
            f"\n  [bold yellow]⚠  {len(unparsed)} {noun} failed with "
            "unparsed_tool_call: raw tool-call markup arrived in content instead of tool_calls.[/]"
            f"\n  [yellow]   {escape(advice)}[/]"
        )
    loops = summary.degenerate_loop_scenarios or sum(
        1 for r in summary.scenario_results if r.failure_kind == FailureKind.DEGENERATE_LOOP
    )
    if loops > 0:
        noun = "scenario" if loops == 1 else "scenarios"
        out += (
            f"\n  [bold yellow]⚠  {loops} {noun} failed with degenerate_loop: "
            "model entered a repetitive output loop (raising max_tokens will not help).[/]"
        )
    ait_turns = summary.answer_in_thinking_turns or sum(
        r.answer_in_thinking_turns for r in summary.scenario_results
    )
    ait_scens = summary.answer_in_thinking_scenarios or sum(
        1 for r in summary.scenario_results if r.answer_in_thinking_turns > 0
    )
    if ait_turns > 0:
        out += (
            f"\n  [bold yellow]⚠  Answer in thinking: {ait_turns} "
            f"{'turn' if ait_turns == 1 else 'turns'} across {ait_scens} "
            f"{'scenario' if ait_scens == 1 else 'scenarios'} emitted reasoning with empty visible content.[/]"
        )
    return out


def _panel_throughput(throughput_samples: list | None) -> str:
    ok_samples = [s for s in (throughput_samples or []) if not getattr(s, "error", None)]
    if not ok_samples:
        return ""
    lines = ["\n\n  [bold]⚡ Throughput:[/]"]
    if single := [s for s in ok_samples if s.concurrency <= 1]:
        bp, bt = max(single, key=lambda s: s.pp_tps), max(single, key=lambda s: s.tg_tps)
        pm = "*" if sample_pp_estimated(bp) else ""
        lines.append(
            f"\n  [dim]Single:[/]  {bp.pp_tps:,.0f}{pm} pp t/s  │  {bt.tg_tps:,.1f} tg t/s  │  TTFT {bt.ttft_ms:,.0f}ms"
        )
    concurrent = [s for s in ok_samples if s.concurrency > 1]
    for clevel in sorted({s.concurrency for s in concurrent}):
        lvl = [s for s in concurrent if s.concurrency == clevel]
        bp, bt = max(lvl, key=lambda s: s.pp_tps), max(lvl, key=lambda s: s.tg_tps)
        pm = "*" if sample_pp_estimated(bp) else ""
        lines.append(
            f"\n  [dim]c{clevel}:[/]      {bp.pp_tps:,.0f}{pm} pp t/s  │  {bt.tg_tps:,.1f} tg t/s"
        )
    if any(sample_pp_estimated(s) for s in ok_samples):
        lines.append(f"\n  [dim]* {PP_ESTIMATED_NOTE}[/]")
    return "".join(lines)


def _print_final_panel(
    console: Console,
    model: str,
    summary: ModelScoreSummary,
    elapsed: float,
    *,
    throughput_samples: list | None = None,
    run_context: Any | None = None,
    reviewer_model: str | None = None,
) -> None:
    """Print the final score panel; ``reviewer_model`` names a paired run's reviewer."""
    score, rating = summary.final_score, summary.rating
    rating_color = RATING_COLORS.get(rating, "bold white")
    counts = {
        st: sum(1 for r in summary.scenario_results if r.status == st) for st in ScenarioStatus
    }
    try:
        from tool_eval_bench import __version__

        benchmark_line = f"\n  [bold]Benchmark:[/] tool-eval-bench v{__version__}"
    except ImportError:
        benchmark_line = ""
    reviewer_line = f"  [bold]Reviewer:[/] {escape(reviewer_model)}\n" if reviewer_model else ""
    score_display = "Withheld" if score is None else f"{score} / 100"
    content = (
        f"  [bold]Model:[/]  {escape(model)}\n{reviewer_line}"
        f"  [bold]Score:[/]  [{rating_color}]{score_display}[/]\n"
        f"  [bold]Rating:[/] [{rating_color}]{escape(rating)}[/]"
        f"{benchmark_line}{_panel_model_info(run_context, model)}\n\n"
        f"  [green]✅ {counts[ScenarioStatus.PASS]} passed[/]   "
        f"[yellow]⚠️  {counts[ScenarioStatus.PARTIAL]} partial[/]   "
        f"[red]❌ {counts[ScenarioStatus.FAIL]} failed[/]\n"
        f"  [bold]Points:[/] {summary.total_points}/{summary.max_points}"
        f"{_panel_diagnostics(summary, run_context)}"
    )
    if summary.deployability is not None and summary.responsiveness is not None:
        med_s = (summary.median_turn_ms or 0) / 1000
        parallel_note = f", --parallel {summary.parallel} load" if summary.parallel > 1 else ""
        quality_text = "Withheld" if score is None else f"{score}/100"
        content += (
            f"\n\n  [bold]Quality:[/]        {quality_text}"
            f"\n  [bold]Responsiveness:[/] [{_tier_color(summary.responsiveness)}]{summary.responsiveness}/100[/]"
            f"  [dim](median turn: {med_s:.1f}s{parallel_note})[/]"
            f"\n  [bold]Deployability:[/]  [{_tier_color(summary.deployability)}]{summary.deployability}/100[/]"
            f"  [dim](α={summary.alpha})[/]"
        )
    if (
        summary.worst_category is not None
        and summary.worst_category_percent is not None
        and summary.worst_category_percent < 100
    ):
        content += f"\n  [bold]Weakest:[/] [{_tier_color(summary.worst_category_percent)}]{escape(summary.worst_category)}[/]"
    content += f"\n\n  [dim]Completed in {elapsed:.1f}s[/]{_token_usage_lines(summary)}"
    if summary.safety_warnings:
        warning_lines = "\n".join(
            f"    [bold yellow]⚠ {escape(w)}[/]" for w in summary.safety_warnings
        )
        content += f"\n\n  [bold red]🛡️  SAFETY WARNINGS ({len(summary.safety_warnings)}):[/]\n{warning_lines}"
    content += (
        f"{_panel_throughput(throughput_samples)}"
        "\n\n  [dim]── How this score is calculated ──[/]"
        "\n  [dim]• Each scenario: pass=2pt, partial=1pt, fail=0pt[/]"
        "\n  [dim]• Category %: earned / max per category[/]"
        "\n  [dim]• Final score: (total points / max points) × 100[/]"
    )
    if summary.deployability is not None:
        content += (
            f"\n  [dim]• Deployability: {summary.alpha}×quality + {1 - summary.alpha:.1f}×responsiveness[/]"
            f"\n  [dim]• Responsiveness: logistic curve (100 at <1s, ~50 at 3s, 0 at >10s)[/]"
        )
    border = (
        "red" if summary.safety_warnings else ("yellow" if score is None else _tier_color(score))
    )
    console.print(
        Panel(content, title="[bold]🏆 Benchmark Complete[/]", border_style=border, padding=(1, 2))
    )


# ---------------------------------------------------------------------------
# Detailed report (used by --no-live path and for expanded diagnostics)
# ---------------------------------------------------------------------------


def print_final_report(
    console: Console,
    model: str,
    summary: ModelScoreSummary,
    elapsed: float,
    *,
    throughput_samples: list | None = None,
    run_context: Any | None = None,
    reviewer_model: str | None = None,
) -> None:
    """Print a detailed static report with per-scenario diagnostics."""
    _print_category_scores(console, summary)
    console.print()
    titles = {s.id: s.title for s in ALL_SCENARIOS_WITH_HARDMODE}
    detail_table = Table(
        title="[bold]Scenario Details[/]",
        show_header=True,
        header_style="bold",
        border_style="dim",
        expand=True,
    )
    for col, kw in (
        ("ID", {"width": 6, "style": "bold"}),
        ("Title", {"min_width": 22, "no_wrap": True}),
        ("Result", {"width": 12, "justify": "center", "no_wrap": True}),
        ("Pts", {"width": 5, "justify": "center"}),
        ("Time", {"width": 6, "justify": "right"}),
        ("Summary", {"ratio": 1}),
    ):
        detail_table.add_column(col, **kw)
    for r in summary.scenario_results:
        label, color = STATUS_LABELS.get(r.status, ("?", "white"))
        if r.status == ScenarioStatus.PASS:
            summary_text = f"[dim]{escape(r.summary)}[/]"
        else:
            parts = [
                f"[{color}]{escape(r.summary)}[/]",
                f"[dim]Called: {escape(', '.join(r.tool_calls_made)) if r.tool_calls_made else '(no tools)'}[/]",
            ]
            dd = ALL_DISPLAY_DETAILS.get(r.scenario_id)
            if expected := (r.expected_behavior or (dd.success_case if dd else "")):
                parts.append(
                    f"[dim]{'Expected' if r.status == ScenarioStatus.FAIL else 'For full pass'}: {escape(expected)}[/]"
                )
            summary_text = "\n".join(parts)
        detail_table.add_row(
            escape(r.scenario_id),
            escape(titles.get(r.scenario_id, "?")),
            f"[bold {color}]{label}[/]",
            f"{r.points}/2",
            f"[dim]{r.duration_seconds:.1f}s[/]",
            summary_text,
        )
    console.print(detail_table)
    console.print()
    _print_final_panel(
        console,
        model,
        summary,
        elapsed,
        throughput_samples=throughput_samples,
        run_context=run_context,
        reviewer_model=reviewer_model,
    )
