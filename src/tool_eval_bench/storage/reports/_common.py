"""Shared helpers for the Markdown report writers.

Path resolution, label sanitising, and the table and trace fragments that more
than one report type renders.
"""

from __future__ import annotations

import hashlib
import html
import os
import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.effort import extract_effort_label
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.scenarios import (
    ModelScoreSummary,
    ScenarioReportMetadata,
    ScenarioStatus,
)

STATUS_EMOJI: dict[ScenarioStatus, str] = {
    ScenarioStatus.PASS: "✅",
    ScenarioStatus.PARTIAL: "⚠️",
    ScenarioStatus.FAIL: "❌",
}

STATUS_SHORT: dict[ScenarioStatus, str] = {
    ScenarioStatus.PASS: "pass",
    ScenarioStatus.PARTIAL: "partial",
    ScenarioStatus.FAIL: "fail",
}

_HELD_OUT_LABEL = "held out"
#: What a report prints in place of a held-out scenario's title or summary.
HELD_OUT_CELL = f"_{_HELD_OUT_LABEL}_"


def held_out_ids(scenario_metadata: Mapping[str, ScenarioReportMetadata] | None) -> set[str]:
    """IDs whose titles, summaries, and traces a report must withhold.

    Every writer that prints per-scenario text goes through this, so a new
    writer cannot forget the redaction by reimplementing the lookup.
    """
    return {sid for sid, meta in (scenario_metadata or {}).items() if meta.held_out}


def _default_reports_root() -> str:
    """Resolve default reports root relative to the current working directory.

    Reports are written under ``./runs/`` in whichever directory the user
    invokes the CLI from — not relative to the installed package location
    (which would land inside ``.venv/``).
    """
    return str(Path.cwd() / "runs")


def slugify_label(label: str | None, *, max_length: int = 80) -> str:
    """Return a filesystem-safe slug of a run label for report filenames.

    Lowercases, collapses whitespace/punctuation to single dashes, and keeps
    ``.`` ``-`` ``_`` so version-like strings stay readable ("3.75" →
    "3.75"). Empty labels yield ``""`` so callers can fall back to plain
    run-ID filenames. Labels without an ASCII representation use a stable hash
    marker so every non-empty label still produces an identifiable file.
    """
    if not label:
        return ""
    normalized = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", normalized.lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-._")
    if not slug:
        digest = hashlib.sha256(label.encode("utf-8", errors="replace")).hexdigest()[:12]
        slug = f"label-{digest}"
    return slug[:max_length]


def safe_label_text(label: str) -> str:
    """Make control characters visible without changing persisted metadata."""
    visible: list[str] = []
    for char in label:
        if char == "\n":
            visible.append(r"\n")
        elif char == "\r":
            visible.append(r"\r")
        elif char == "\t":
            visible.append(r"\t")
        elif unicodedata.category(char).startswith("C"):
            visible.append(f"\\u{ord(char):04x}")
        else:
            visible.append(char)
    return "".join(visible)


def markdown_label(label: str, *, table_cell: bool = False) -> str:
    """Render a label as inert inline HTML for Markdown reports."""
    visible = html.escape(safe_label_text(label), quote=False)
    if table_cell:
        visible = visible.replace("|", "&#124;")
    return f"<code>{visible}</code>"


def report_filename(run_id: str, label: str | None, suffix: str = "") -> str:
    """Report file name: ``{run_id}--{slug}{suffix}.md``, or plain without a label.

    ``suffix`` is used for derived reports (e.g. ``_summary``), so the slug
    stays adjacent to the run ID: ``{run_id}--{slug}_summary.md``.
    """
    slug = slugify_label(label)
    if not slug:
        return f"{run_id}{suffix}.md"
    return f"{run_id}--{slug}{suffix}.md"


def report_output_path(
    root: Path,
    run_id: str,
    label: str | None,
    suffix: str = "",
    *,
    now: datetime | None = None,
) -> tuple[Path, datetime]:
    """Create ``root/YYYY/MM`` and return ``(report_path, utc_timestamp)``."""
    stamp = now if now is not None else datetime.now(timezone.utc)
    folder = root / f"{stamp.year:04d}" / f"{stamp.month:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / report_filename(run_id, label, suffix=suffix), stamp


def relative_report_path(target_path: str, folder: Path | None) -> str:
    """Point at *target_path* relative to *folder*, never by absolute path.

    The default reports root is absolute and reports are meant to be shared, so
    an absolute path would publish the user's home directory. Runs can straddle
    a month boundary, so a bare file name is not enough when *folder* is known.
    Falls back to the file name when *folder* is ``None`` or on different drives
    on Windows.
    """
    if folder is None:
        return Path(target_path).name
    try:
        return Path(os.path.relpath(target_path, folder)).as_posix()
    except ValueError:  # different drives on Windows
        return Path(target_path).name


def _trace_block(raw_log: str) -> list[str]:
    """Return a Markdown fence long enough to preserve a complete raw trace."""
    longest = max((len(match) for match in re.findall(r"`+", raw_log)), default=0)
    fence = "`" * max(3, longest + 1)
    return [f"{fence}text", raw_log or "(empty trace)", fence]


def _markdown_table_cell(value: object) -> str:
    """Render untrusted report text as one inert Markdown table cell."""
    text = safe_label_text(str(value))
    return html.escape(text, quote=False).replace("|", "&#124;").replace("\\n", "<br>")


def _code_cell(value: object) -> str:
    """Render an identifier as a code span inside a Markdown table cell.

    GFM splits table cells on ``|`` even inside code spans, unless the pipe is
    written ``\\|``. Entities would show literally inside the code span.
    Values containing backticks use a longer backtick delimiter so an embedded
    backtick cannot close the code span early.
    """
    text = safe_label_text(str(value)).replace("|", "\\|")
    if "`" not in text:
        return f"`{text}`"
    longest = max(len(run) for run in re.findall(r"`+", text))
    fence = "`" * (longest + 1)
    if text.startswith("`") or text.endswith("`"):
        return f"{fence} {text} {fence}"
    return f"{fence}{text}{fence}"


def _markdown_heading(value: object) -> str:
    """Render an untrusted heading label without allowing extra Markdown lines."""
    return html.escape(safe_label_text(str(value)), quote=False).replace("\\n", " ")


def _render_held_out_note(
    held_out_ids: list[str], scenario_packs: list[dict[str, Any]] | None
) -> list[str]:
    """Explain the redaction and attest to which pack produced the numbers.

    The content hash lets a reader confirm two reports were scored against the
    same held-out set — the check they would otherwise perform by reading the
    scenarios, which is exactly what must not be published.
    """
    md = [
        "",
        f"> **{len(held_out_ids)} held-out scenario(s)** — titles, summaries, and traces are "
        "withheld so publishing this report does not publish the scenarios. Statuses and "
        "points are scored identically to public scenarios.",
    ]
    for pack in scenario_packs or []:
        name = pack.get("name", "?")
        count = pack.get("scenario_count", "?")
        digest = pack.get("content_hash", "?")
        md.append(f"> - pack `{name}`: {count} scenario(s), content hash `{digest}`")
    return md


def format_version_string(ctx: RunContext | None, *, fallback_to_pkg: bool = False) -> str:
    """Return the bare version string (``vX.Y.Z [sha]``), or empty when unavailable."""
    if ctx is not None:
        version = f"v{ctx.tool_version}"
        return f"{version} {ctx.git_sha}" if ctx.git_sha else version
    if fallback_to_pkg:
        from tool_eval_bench import __version__

        return f"v{__version__}"
    return ""


def tool_version_line(ctx: RunContext | None, *, fallback_to_pkg: bool = False) -> str:
    """Return the ``tool-eval-bench`` version bullet for a report header, or empty string."""
    version = format_version_string(ctx, fallback_to_pkg=fallback_to_pkg)
    return f"- **tool-eval-bench**: `{version}`" if version else ""


def deployability_lines(summary: ModelScoreSummary, *, as_table: bool = False) -> list[str]:
    """Render deployability/quality/responsiveness as bullets or a Markdown table."""
    if summary.deployability is None:
        return []
    med_s = (summary.median_turn_ms or 0) / 1000
    quality_text = "Withheld" if summary.final_score is None else f"{summary.final_score} / 100"
    if as_table:
        median_turn_value = (
            f"{med_s:.1f}s (--parallel {summary.parallel} load)"
            if summary.parallel > 1
            else f"{med_s:.1f}s"
        )
        return [
            "## Deployability",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Quality | {quality_text} |",
            f"| Responsiveness | {summary.responsiveness} / 100 |",
            f"| Deployability | **{summary.deployability}** / 100 (α={summary.alpha}) |",
            f"| Median Turn | {median_turn_value} |",
            "",
        ]
    parallel_note = f", --parallel {summary.parallel} load" if summary.parallel > 1 else ""
    return [
        f"- **Deployability**: **{summary.deployability}** / 100 (α={summary.alpha})",
        f"- **Quality**: {quality_text}",
        f"- **Responsiveness**: {summary.responsiveness} / 100 (median turn: {med_s:.1f}s{parallel_note})",
    ]


def append_throughput_section(
    md: list[str],
    throughput_samples: Sequence[Any] | None,
    *,
    trailing_blank: bool = False,
) -> None:
    """Append the ``## Throughput Metrics`` table when successful samples exist."""
    ok_samples = [s for s in (throughput_samples or []) if not getattr(s, "error", None)]
    if not ok_samples:
        return
    md.extend(["", "## Throughput Metrics", ""])
    md.append("| Test | pp t/s | tg t/s | TTFT (ms) | Total (ms) | Tokens |")
    md.append("|---|---:|---:|---:|---:|---:|")
    append_benchy_throughput_rows(md, ok_samples)
    if trailing_blank:
        md.append("")


def _render_run_context(ctx: RunContext) -> list[str]:
    """Render RunContext as Markdown tables for embedding in reports."""
    return [*_render_run_parameters(ctx), *_render_engine_context(ctx)]


def _render_run_parameters(ctx: RunContext) -> list[str]:
    """Render the CLI parameters a scenario run was invoked with."""
    md: list[str] = []

    # -- Run Context table (Tier 2: CLI parameters) --
    md.extend(
        [
            "## Run Context",
            "",
            "| Parameter | Value |",
            "|---|---|",
        ]
    )
    if ctx.label:
        md.append(f"| **Label** | {markdown_label(ctx.label, table_cell=True)} |")
    md.extend(
        [
            f"| Backend | {ctx.backend} |",
            f"| Server | `{ctx.base_url}` |",
            f"| Model (API) | {_code_cell(ctx.model)} |",
        ]
    )
    if ctx.server_model_root and ctx.server_model_root != ctx.model:
        md.append(f"| Model (Root) | {_code_cell(ctx.server_model_root)} |")
    md.extend(
        [
            f"| Temperature | {ctx.temperature} |",
            f"| Seed | {ctx.seed if ctx.seed is not None else '—'} |",
            f"| Max Turns | {ctx.max_turns} |",
            f"| Timeout | {ctx.timeout_seconds}s |",
            f"| Scenarios | {ctx.scenario_selector} |",
            f"| Parallel | {ctx.parallel} {'(sequential)' if ctx.parallel <= 1 else ''} |",
            f"| Error Rate | {ctx.error_rate} |",
            f"| Thinking | {'enabled' if ctx.thinking_enabled else 'disabled'} |",
        ]
    )
    if effort_label := extract_effort_label(ctx.extra_params):
        md.append(f"| Reasoning Effort | {_code_cell(effort_label)} |")
    if ctx.max_tokens is not None:
        md.append(f"| Max Tokens | {ctx.max_tokens} |")
    if ctx.context_pressure is not None:
        md.append(f"| Context Pressure | {ctx.context_pressure:.0%} |")
    if ctx.system_prompt is not None:
        # Deliberately unattributed: --system-prompt and --system-prompt-file
        # produce the same run, and the file path is not recorded.
        md.append("| System Prompt | custom (built-in prompt replaced) |")
    if ctx.extra_params:
        import json as _json

        md.append(f"| Extra Params | {_code_cell(_json.dumps(ctx.extra_params))} |")
    md.append("")
    return md


def _render_engine_context(ctx: RunContext) -> list[str]:
    """Render the probed engine and host, which every report mode can share.

    Kept apart from the parameter table because the sweep and spec-bench modes
    run with their own temperature, timeout, and concurrency rather than the
    CLI values recorded in the context.
    """
    md: list[str] = []

    # -- Inference Engine table (Tier 3: best-effort) --
    has_engine_info = any(
        [
            ctx.engine_name,
            ctx.engine_version,
            ctx.max_model_len,
            ctx.quantization,
            ctx.gpu_count,
            ctx.slot_count,
            ctx.spec_decoding,
        ]
    )
    if has_engine_info:
        md.extend(
            [
                "## Inference Engine",
                "",
                "| Property | Value |",
                "|---|---|",
            ]
        )
        if ctx.engine_name:
            version_str = f" {ctx.engine_version}" if ctx.engine_version else ""
            md.append(f"| Engine | {ctx.engine_name}{version_str} |")
        if ctx.max_model_len:
            len_str = (
                f"{ctx.max_model_len:,}"
                if isinstance(ctx.max_model_len, int) and not isinstance(ctx.max_model_len, bool)
                else str(ctx.max_model_len)
            )
            md.append(f"| Max Model Length | {len_str} |")
        if ctx.quantization:
            md.append(f"| Quantization | {ctx.quantization} |")
        if ctx.gpu_count:
            md.append(f"| GPU Count | {ctx.gpu_count} |")
        if ctx.slot_count:
            md.append(f"| Server Slots | {ctx.slot_count} |")
        if ctx.spec_decoding:
            md.append(f"| Spec Decoding | {ctx.spec_decoding} |")
        md.extend(
            [
                f"| Host | `{ctx.hostname}` |",
                f"| Platform | `{ctx.platform_info}` |",
                f"| Python | {ctx.python_version} |",
                "",
            ]
        )
    else:
        # Minimal environment info even without engine probes
        md.extend(
            [
                "## Environment",
                "",
                "| Property | Value |",
                "|---|---|",
                f"| Host | `{ctx.hostname}` |",
                f"| Platform | `{ctx.platform_info}` |",
                f"| Python | {ctx.python_version} |",
                "",
            ]
        )

    return md


# Prose shared by the CLI table and every Markdown writer.
PP_ESTIMATED_NOTE = (
    "prefill estimated from e2e_ttft over the tokens counted by this benchmark phase. "
    "llama-benchy saw a response chunk before the first content token, so est_ppt "
    "can measure that early chunk instead of prefill (eugr/llama-benchy#33). "
    "The estimate includes network and queue time."
)


def sample_pp_estimated(sample: Any) -> bool:
    """Return whether this sample's prefill rate was derived from e2e_ttft.

    A missing attribute is a measured row. The identity check keeps test
    doubles that invent attributes from looking estimated.
    """
    return getattr(sample, "pp_estimated", False) is True


def benchy_row_label(sample: Any) -> str:
    """Return the Test column label for one llama-benchy row.

    The context-load row of an ``--enable-prefix-caching`` cell is prefixed
    ``ctx``; otherwise it would read the same as the inference row when
    ``pp`` equals the depth.
    """
    phase = "ctx " if getattr(sample, "is_context_prefill", False) is True else ""
    return f"{phase}pp{sample.label_pp} tg{sample.tg_tokens} @ d{sample.label_depth}"


def benchy_tokens_label(sample: Any) -> str:
    """Return the Tokens column: prompt plus observed output when known.

    ``tg_tokens`` is the configured limit. A model that stops early generates
    fewer, and llama-benchy's progress stream reports how many. A context-load
    row's prompt is the ``depth``-token context, not the ``pp``-token prompt
    the inference row sends after it.
    """
    observed = getattr(sample, "observed_tg_tokens", None)
    if isinstance(observed, int | float) and not isinstance(observed, bool):
        generated = f"{observed:.0f}" if float(observed).is_integer() else f"{observed:.1f}"
    else:
        generated = str(sample.tg_tokens)
    is_context_load = getattr(sample, "is_context_prefill", False) is True
    prompt = sample.label_depth if is_context_load else sample.pp_tokens
    return f"{prompt}+{generated}"


def append_benchy_throughput_rows(md: list[str], ok_samples: list[Any]) -> None:
    """Append prefill/decode table rows and the estimated-prefill footnote."""
    for sample in ok_samples:
        conc_label = f" c{sample.concurrency}" if sample.concurrency > 1 else ""
        label = f"{benchy_row_label(sample)}{conc_label}"
        pp_label = f"{sample.pp_tps:,.0f}"
        if sample_pp_estimated(sample):
            pp_label += "*"
        md.append(
            f"| {label} | {pp_label} | {sample.tg_tps:,.1f} "
            f"| {sample.ttft_ms:,.0f} | {sample.total_ms:,.0f} "
            f"| {benchy_tokens_label(sample)} |"
        )
    if any(sample_pp_estimated(sample) for sample in ok_samples):
        md.append("")
        md.append(f"\\* {PP_ESTIMATED_NOTE}")
