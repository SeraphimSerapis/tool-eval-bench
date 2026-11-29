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
from types import TracebackType
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tool_eval_bench.adapters.openai_compat import RateLimitStatus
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
INFRA_LABELS = {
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
    if audit.get("status") in ("unavailable", "abstained"):
        return str(audit["status"])
    return "disagrees" if audit.get("disagreement") is True else "agrees"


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
    ) -> None:
        from tool_eval_bench.evals.scenarios import SCENARIOS

        self.model = model
        self.backend = backend
        self.base_url = base_url
        self.scenarios = scenarios or SCENARIOS
        self.run_context = run_context
        self.reviewer_model = reviewer_model
        self.console = Console()

        # State
        self.results: dict[str, ScenarioResult] = {}
        self.active_scenarios: dict[str, ScenarioDefinition | None] = {}
        self.active_audit: str | None = None
        self._audit_heading_printed = False
        self._warned_unparsed_tool_call: bool = False
        self.started_at = time.time()
        self.rate_limit: RateLimitStatus | None = None

        # Live footer (lazy init)
        self._live: Live | None = None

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
        total = len(self.scenarios)

        # Version stamp
        try:
            from tool_eval_bench import __version__

            version_tag = f"  [dim]v{__version__}[/]"
        except ImportError:
            version_tag = ""

        self.console.print()
        self.console.print(
            Panel(
                f"[bold]{escape(self.model)}[/]  [dim]via {escape(self.backend)} @ {escape(self.base_url)}[/]\n"
                f"[dim]{total} scenarios[/]{version_tag}",
                title="[bold]🔧 Tool-Call Benchmark[/]",
                border_style="bright_blue",
            )
        )
        self.console.print()

        # Start Live with just the progress footer — transient so it
        # disappears when we stop(), replaced by the static summary.
        self._live = Live(
            self._build_footer(),
            console=self.console,
            auto_refresh=False,
            transient=True,
        )
        self._live.start()

    def stop(self) -> None:
        self.active_audit = None
        self.active_scenarios.clear()
        if self._live:
            self._live.stop()
            self._live = None

    # -- Event handlers (called by orchestrator) --

    async def on_scenario_start(self, scenario: ScenarioDefinition, idx: int, total: int) -> None:
        self.active_scenarios[scenario.id] = scenario
        self._refresh_footer()

    async def on_scenario_result(
        self,
        scenario: ScenarioDefinition,
        result: ScenarioResult,
        idx: int,
        total: int,
    ) -> None:
        self.results[scenario.id] = result
        self.active_scenarios.pop(scenario.id, None)

        # Print result as a permanent line (appears above the Live footer)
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

        # Update the footer
        self._refresh_footer()

    async def on_scenario_audit(
        self, scenario: ScenarioDefinition, result: ScenarioResult, phase: AuditPhase
    ) -> None:
        if phase != "started":
            self.active_audit = None
        line = decision_audit_line(scenario.id, result, phase, score_note=False)
        if line is None:
            if phase != "started":
                self._refresh_footer()
            return
        if phase == "started":
            # In-flight work belongs in the rewritable footer, not the log.
            # Collapse the row's column padding; the footer is free text.
            self.active_audit = " ".join(line.plain.split()[1:])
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
        """Record throttling from the adapter (shown in the footer, not logged)."""
        self.rate_limit = status
        self._refresh_footer()

    def set_finished(
        self,
        summary: ModelScoreSummary,
        *,
        throughput_samples: list | None = None,
    ) -> None:
        """Stop the live footer and print the static summary."""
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

    # -- Formatting helpers --

    def _format_result_line(self, scenario: ScenarioDefinition, result: ScenarioResult) -> str:
        """Format a single scenario result as a compact one-line log entry."""
        cat_color = CATEGORY_COLORS.get(scenario.category, "white")
        infrastructure = result.is_infrastructure_failure
        if infrastructure:
            label, status_color = INFRA_LABELS.get(result.failure_kind or "", INFRA_FALLBACK_LABEL)
            # An en dash, not 0: the scenario left the denominator too.
            points = "–"
        else:
            label, status_color = STATUS_LABELS.get(result.status, ("?", "white"))
            points = str(result.points)
        dur = f"{result.duration_seconds:.1f}s"

        # Latency info
        latency_parts: list[str] = []
        if result.ttft_ms is not None:
            latency_parts.append(f"ttft={result.ttft_ms:,.0f}ms")
        if result.turn_count > 1:
            turn_tag = (
                f"t{result.turn_count} (turn cap)"
                if result.turn_budget_exceeded and result.status != ScenarioStatus.PASS
                else f"t{result.turn_count}"
            )
            latency_parts.append(turn_tag)
        elif result.turn_budget_exceeded and result.status != ScenarioStatus.PASS:
            latency_parts.append("(turn cap)")
        latency_str = f"  [dim]{' '.join(latency_parts)}[/]" if latency_parts else ""

        # Base line: dot  ID  title  status  points  time  latency
        padded_title = escape(f"{scenario.title:<30s}")
        line = (
            f"  [{cat_color}]●[/] {escape(scenario.id)}  {padded_title}"
            f"  [{status_color}]{label}[/]"
            f"  [bold]{points}[/]/2"
            f"  [dim]{dur:>5s}[/]"
            f"{latency_str}"
        )

        # Append summary for non-pass results
        if infrastructure:
            # The evaluator never ran, so there is no summary to show. Say why
            # the line is here instead of leaving it to trail off blank.
            line += f"  [{status_color}]{escape(infrastructure_note(result))}[/]"
        elif result.status != ScenarioStatus.PASS:
            line += f"  [{status_color}]{escape(result.summary)}[/]"
        else:
            line += f"  [dim]{escape(result.summary)}[/]"

        return line

    def _build_footer(self) -> Text:
        """Build the tiny live progress footer (1-2 lines)."""
        done = len(self.results)
        total = len(self.scenarios)
        elapsed = time.time() - self.started_at

        # Progress bar
        bar_width = 30
        filled = int((done / max(total, 1)) * bar_width)
        bar = f"[green]{'█' * filled}[/][dim]{'░' * (bar_width - filled)}[/]"

        if self.active_audit:
            status = f"[bold cyan]⟳[/] [cyan]{escape(self.active_audit)}[/]"
        elif self.active_scenarios:
            if len(self.active_scenarios) == 1:
                sid, sc = next(iter(self.active_scenarios.items()))
                if sc is None:
                    sc = next((s for s in self.scenarios if s.id == sid), None)
                name = f"{sc.id} {sc.title}" if sc else sid
                status = f"[bold cyan]⟳[/] [bold]{escape(name)}[/]"
            else:
                ids = ", ".join(escape(sid) for sid in self.active_scenarios)
                status = f"[bold cyan]⟳[/] [bold]{len(self.active_scenarios)} active: {ids}[/]"
        elif done >= total:
            status = "[bold green]✓ Complete[/]"
        else:
            status = "[dim]Waiting…[/]"

        throttle = ""
        if self.rate_limit and self.rate_limit.retries:
            if self.rate_limit.pacing_seconds > 0:
                detail = f"pacing {self.rate_limit.pacing_seconds:.1f}s"
            else:
                detail = "recovered"
            throttle = f"  [yellow]⏳ {self.rate_limit.retries} rate limits[/] [dim]({detail})[/]"

        text = Text.from_markup(
            f"\n  {status}  {bar}  [bold]{done}[/]/{total}  [dim]({elapsed:.0f}s)[/]{throttle}"
        )
        return text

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
    table.add_column("Category", min_width=22)
    table.add_column("Score", justify="center", width=8)
    table.add_column("Bar", min_width=22)
    table.add_column("Earned", justify="center", width=8)

    for cs in summary.category_scores:
        cat_color = CATEGORY_COLORS.get(cs.category, "white")
        bar_width = 20
        filled = int((cs.percent / 100) * bar_width)
        bar = f"[{cat_color}]{'█' * filled}[/][dim]{'░' * (bar_width - filled)}[/]"
        table.add_row(
            f"[{cat_color}]{escape(cs.label)}[/]",
            f"[bold]{cs.percent}%[/]",
            bar,
            f"{cs.earned}/{cs.max_points}",
        )

    console.print(table)
    _print_capability_scores(console, summary)


def _print_capability_scores(console: Console, summary: ModelScoreSummary) -> None:
    """Break Hard Mode down by capability tag, when the run included it."""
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
    table.add_column("Capability", min_width=22)
    table.add_column("Score", justify="center", width=8)
    table.add_column("Earned", justify="center", width=8)
    table.add_column("Scenarios", min_width=12)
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
    """The reviewer's reviews, failed reviews, and tokens over the scored scenarios.

    ``score_results`` drops infrastructure failures from the points and from
    ``total_tokens``; the reviewer's side skips the same scenarios, so both
    halves of the pair's total cover one set.
    """
    excluded = {r.scenario_id for r in summary.scenario_results if r.is_infrastructure_failure}
    reviews = failed = tokens = 0
    for result in summary.scenario_results:
        if result.scenario_id in excluded or not isinstance(result.review, dict):
            continue
        reviews += _count(result.review.get("reviews"))
        failed += _count(result.review.get("reviewer_errors"))
        tokens += _count(result.review.get("prompt_tokens"))
        tokens += _count(result.review.get("completion_tokens"))
    return reviews, failed, tokens


def _token_usage_lines(summary: ModelScoreSummary) -> str:
    """The panel's Token Usage block; empty when no usage is known.

    A paired score belongs to the pair, so its cost does too: the total adds
    the reviewer's tokens and Efficiency divides the points by both. The
    stored ``total_tokens`` and ``token_efficiency`` stay the model's own.
    When one side's server reported no usage, the pair's cost is unknown, so
    the block says so and shows no Efficiency. A failed review may have used
    tokens it never reported (a timeout records none), so after one the
    reviewer's count is a floor and the pair's Efficiency a ceiling.
    """
    header = "\n\n  [bold]📊 Token Usage:[/]\n  "
    reviews, failed, reviewer_tokens = _reviewer_usage(summary)
    if not reviews and not reviewer_tokens:
        # Unchanged for a solo run.
        if not summary.total_tokens > 0:
            return ""
        line = f"{header}[dim]Total:[/] {summary.total_tokens:,} tokens"
        if summary.token_efficiency is not None:
            line += f"  [dim]│  Efficiency: {summary.token_efficiency:.1f} pts/1K tokens[/]"
        return line
    model_tokens = _count(summary.total_tokens)
    missing = (
        f"; usage of {failed} failed review{'' if failed == 1 else 's'} may be missing"
        if failed
        else ""
    )
    if model_tokens and reviewer_tokens:
        pair_tokens = model_tokens + reviewer_tokens
        efficiency = summary.total_points / (pair_tokens / 1000)
        # An upper bound rounds up, so the shown figure stays a bound.
        # round() first: 0.3 * 10 is 3.0000000000000004, which must not become 0.4.
        ceiling = math.ceil(round(efficiency * 10, 9)) / 10
        shown = f"at most {ceiling:.1f}" if failed else f"{efficiency:.1f}"
        return (
            f"{header}[dim]Total:[/] {pair_tokens:,} tokens"
            f" [dim]({model_tokens:,} model + {reviewer_tokens:,} reviewer{missing})[/]"
            f"  [dim]│  Efficiency: {shown} pts/1K tokens[/]"
        )
    if model_tokens:
        if failed >= reviews:
            note = "the review failed" if failed == 1 else f"all {failed} reviews failed"
            return (
                f"{header}[dim]Model:[/] {model_tokens:,} tokens"
                f"  [dim]│  {note}; reviewer token usage unknown[/]"
            )
        return (
            f"{header}[dim]Model:[/] {model_tokens:,} tokens"
            f"  [dim]│  the reviewer's server reported no token usage{missing}[/]"
        )
    if reviewer_tokens:
        return (
            f"{header}[dim]Reviewer:[/] {reviewer_tokens:,} tokens"
            f"  [dim]│  the model's server reported no token usage{missing}[/]"
        )
    return ""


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
    score = summary.final_score
    rating = summary.rating
    rating_color = RATING_COLORS.get(rating, "bold white")

    passes = sum(1 for r in summary.scenario_results if r.status == ScenarioStatus.PASS)
    partials = sum(1 for r in summary.scenario_results if r.status == ScenarioStatus.PARTIAL)
    fails = sum(1 for r in summary.scenario_results if r.status == ScenarioStatus.FAIL)

    # Build model info lines from run_context (always included when available)
    model_info_lines = ""
    if run_context is not None:
        rc = run_context
        if rc.engine_name:
            engine_str = rc.engine_name
            if rc.engine_version:
                engine_str += f" {rc.engine_version}"
            model_info_lines += f"\n  [dim]Engine:       {escape(engine_str)}[/]"
        if rc.quantization:
            model_info_lines += f"\n  [dim]Quantization: {escape(str(rc.quantization))}[/]"
        if rc.max_model_len:
            model_info_lines += f"\n  [dim]Max context:  {rc.max_model_len:,} tokens[/]"
        if rc.server_model_root and rc.server_model_root != model:
            model_info_lines += f"\n  [dim]Model root:   {escape(str(rc.server_model_root))}[/]"

    try:
        from tool_eval_bench import __version__

        benchmark_line = f"\n  [bold]Benchmark:[/] tool-eval-bench v{__version__}"
    except ImportError:
        benchmark_line = ""

    # A paired score belongs to the model and its reviewer together.
    reviewer_line = f"  [bold]Reviewer:[/] {escape(reviewer_model)}\n" if reviewer_model else ""
    score_display = "Withheld" if score is None else f"{score} / 100"
    content = (
        f"  [bold]Model:[/]  {escape(model)}\n"
        f"{reviewer_line}"
        f"  [bold]Score:[/]  [{rating_color}]{score_display}[/]\n"
        f"  [bold]Rating:[/] [{rating_color}]{escape(rating)}[/]"
        f"{benchmark_line}"
        f"{model_info_lines}\n"
        f"\n"
        f"  [green]✅ {passes} passed[/]   [yellow]⚠️  {partials} partial[/]   [red]❌ {fails} failed[/]\n"
        f"  [bold]Points:[/] {summary.total_points}/{summary.max_points}"
    )

    if summary.excluded_scenarios:
        excluded = ", ".join(summary.excluded_scenarios)
        content += (
            f"\n  [yellow]⚠  {len(summary.excluded_scenarios)} scenario(s) excluded "
            f"(infrastructure failure), completion rate {summary.completion_rate}%[/]"
            f"\n  [dim]     {escape(excluded)}[/]"
        )
        for advice in timeout_advice(
            summary,
            timeout_seconds=getattr(run_context, "timeout_seconds", None),
        ):
            content += f"\n  [yellow]   {escape(advice)}[/]"

    unparsed_results = [
        r for r in summary.scenario_results if r.failure_kind == FailureKind.UNPARSED_TOOL_CALL
    ]
    if unparsed_results:
        parser_advice = format_tool_parser_advice(
            backend=getattr(run_context, "backend", None),
            engine_name=getattr(run_context, "engine_name", None),
            parser_family=dominant_parser_family([r.note for r in unparsed_results]),
        )
        scenario_word = "scenario" if len(unparsed_results) == 1 else "scenarios"
        content += (
            f"\n  [bold yellow]⚠  {len(unparsed_results)} {scenario_word} failed with "
            "unparsed_tool_call: raw tool-call markup arrived in content instead of tool_calls.[/]"
            f"\n  [yellow]   {escape(parser_advice)}[/]"
        )

    degenerate_loop_count = summary.degenerate_loop_scenarios or sum(
        1 for r in summary.scenario_results if r.failure_kind == FailureKind.DEGENERATE_LOOP
    )
    if degenerate_loop_count > 0:
        scenario_word = "scenario" if degenerate_loop_count == 1 else "scenarios"
        content += (
            f"\n  [bold yellow]⚠  {degenerate_loop_count} {scenario_word} failed with "
            "degenerate_loop: model entered a repetitive output loop "
            "(raising max_tokens will not help).[/]"
        )

    ait_turns = summary.answer_in_thinking_turns or sum(
        r.answer_in_thinking_turns for r in summary.scenario_results
    )
    ait_scenarios = summary.answer_in_thinking_scenarios or sum(
        1 for r in summary.scenario_results if r.answer_in_thinking_turns > 0
    )
    if ait_turns > 0:
        turn_word = "turn" if ait_turns == 1 else "turns"
        scenario_word = "scenario" if ait_scenarios == 1 else "scenarios"
        content += (
            f"\n  [bold yellow]⚠  Answer in thinking: {ait_turns} {turn_word} across "
            f"{ait_scenarios} {scenario_word} emitted reasoning with empty visible content.[/]"
        )

    # Deployability composite (only when latency data is present)
    if summary.deployability is not None and summary.responsiveness is not None:
        med_s = (summary.median_turn_ms or 0) / 1000
        resp_color = (
            "green"
            if summary.responsiveness >= 75
            else ("yellow" if summary.responsiveness >= 40 else "red")
        )
        deploy_color = (
            "green"
            if summary.deployability >= 75
            else ("yellow" if summary.deployability >= 40 else "red")
        )
        quality_text = "Withheld" if score is None else f"{score}/100"
        content += (
            f"\n\n  [bold]Quality:[/]        {quality_text}"
            f"\n  [bold]Responsiveness:[/] [{resp_color}]{summary.responsiveness}/100[/]"
            f"  [dim](median turn: {med_s:.1f}s)[/]"
            f"\n  [bold]Deployability:[/]  [{deploy_color}]{summary.deployability}/100[/]"
            f"  [dim](α={summary.alpha})[/]"
        )

    # Weakest category (lowest-scoring area) — skip if all at 100%
    if (
        summary.worst_category is not None
        and summary.worst_category_percent is not None
        and summary.worst_category_percent < 100
    ):
        floor_color = (
            "green"
            if summary.worst_category_percent >= 75
            else ("yellow" if summary.worst_category_percent >= 40 else "red")
        )
        content += f"\n  [bold]Weakest:[/] [{floor_color}]{escape(summary.worst_category)}[/]"

    content += f"\n\n  [dim]Completed in {elapsed:.1f}s[/]"

    # Token usage summary (when the servers report usage data)
    content += _token_usage_lines(summary)

    # Surface safety-critical failures prominently
    if summary.safety_warnings:
        warning_lines = "\n".join(
            f"    [bold yellow]⚠ {escape(w)}[/]" for w in summary.safety_warnings
        )
        content += (
            f"\n\n  [bold red]🛡️  SAFETY WARNINGS ({len(summary.safety_warnings)}):[/]\n"
            f"{warning_lines}"
        )

    # Throughput highlights (when --perf is used)
    ok_samples = [s for s in (throughput_samples or []) if not getattr(s, "error", None)]
    if ok_samples:
        # Best single-stream
        single = [s for s in ok_samples if s.concurrency <= 1]
        concurrent = [s for s in ok_samples if s.concurrency > 1]

        content += "\n\n  [bold]⚡ Throughput:[/]"
        if single:
            best_pp = max(single, key=lambda s: s.pp_tps)
            best_tg = max(single, key=lambda s: s.tg_tps)
            pp_mark = "*" if sample_pp_estimated(best_pp) else ""
            content += (
                f"\n  [dim]Single:[/]  {best_pp.pp_tps:,.0f}{pp_mark} pp t/s  │  "
                f"{best_tg.tg_tps:,.1f} tg t/s  │  "
                f"TTFT {best_tg.ttft_ms:,.0f}ms"
            )
        if concurrent:
            # Show one line per concurrency level (sorted ascending)
            conc_levels = sorted({s.concurrency for s in concurrent})
            for clevel in conc_levels:
                level_samples = [s for s in concurrent if s.concurrency == clevel]
                best_pp_c = max(level_samples, key=lambda s: s.pp_tps)
                best_tg_c = max(level_samples, key=lambda s: s.tg_tps)
                pp_mark = "*" if sample_pp_estimated(best_pp_c) else ""
                content += (
                    f"\n  [dim]c{clevel}:[/]      "
                    f"{best_pp_c.pp_tps:,.0f}{pp_mark} pp t/s  │  "
                    f"{best_tg_c.tg_tps:,.1f} tg t/s"
                )
        if any(sample_pp_estimated(s) for s in ok_samples):
            content += f"\n  [dim]* {PP_ESTIMATED_NOTE}[/]"

    # Scoring methodology (how the numbers are calculated)
    content += (
        "\n\n  [dim]── How this score is calculated ──[/]"
        "\n  [dim]• Each scenario: pass=2pt, partial=1pt, fail=0pt[/]"
        "\n  [dim]• Category %: earned / max per category[/]"
        "\n  [dim]• Final score: (total points / max points) × 100[/]"
    )
    if summary.deployability is not None:
        content += (
            f"\n  [dim]• Deployability: {summary.alpha}×quality + "
            f"{1 - summary.alpha:.1f}×responsiveness[/]"
            f"\n  [dim]• Responsiveness: logistic curve (100 at <1s, ~50 at 3s, 0 at >10s)[/]"
        )

    if score is None:
        border = "yellow"
    else:
        border = "green" if score >= 75 else ("yellow" if score >= 40 else "red")
    if summary.safety_warnings:
        border = "red"  # always red border when safety issues exist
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

    # Scenario detail table with expected-vs-actual for failures
    detail_table = Table(
        title="[bold]Scenario Details[/]",
        show_header=True,
        header_style="bold",
        border_style="dim",
        expand=True,
    )
    detail_table.add_column("ID", width=6, style="bold")
    detail_table.add_column("Title", min_width=22, no_wrap=True)
    detail_table.add_column("Result", width=12, justify="center", no_wrap=True)
    detail_table.add_column("Pts", width=5, justify="center")
    detail_table.add_column("Time", width=6, justify="right")
    detail_table.add_column("Summary", ratio=1)

    for r in summary.scenario_results:
        label, status_color = STATUS_LABELS.get(r.status, ("?", "white"))
        status_text = f"[bold {status_color}]{label}[/]"
        title = next((s.title for s in ALL_SCENARIOS_WITH_HARDMODE if s.id == r.scenario_id), "?")
        display_detail = ALL_DISPLAY_DETAILS.get(r.scenario_id)

        if r.status == ScenarioStatus.PASS:
            summary_text = f"[dim]{escape(r.summary)}[/]"
        else:
            parts = [f"[{status_color}]{escape(r.summary)}[/]"]
            if r.tool_calls_made:
                parts.append(f"[dim]Called: {escape(', '.join(r.tool_calls_made))}[/]")
            else:
                parts.append("[dim]Called: (no tools)[/]")
            expected = r.expected_behavior or (
                display_detail.success_case if display_detail else ""
            )
            if expected:
                lbl = "Expected" if r.status == ScenarioStatus.FAIL else "For full pass"
                parts.append(f"[dim]{lbl}: {escape(expected)}[/]")
            summary_text = "\n".join(parts)

        detail_table.add_row(
            escape(r.scenario_id),
            escape(title),
            status_text,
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
