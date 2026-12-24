"""Speculative-decoding / MTP benchmark runner for the CLI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.application.mode_runs import ModeRun, finalize_mode_run
from tool_eval_bench.cli.headless import report_run_failed, report_run_saved
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.domain.redaction import redact_urls
from tool_eval_bench.domain.spec_decode import suggested_draft_window, window_utilization
from tool_eval_bench.runner.spec_detection import canonical_spec_method_hint
from tool_eval_bench.storage.reports.spec_decode import spec_decode_report


def load_spec_prompt_file(path: str | None) -> dict[str, str]:
    """Read a user workload for spec-bench: label to prompt text."""
    if not path:
        return {}
    prompts: dict[str, str] = {}
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        label, text = f"custom#{len(prompts) + 1}", line
        if line.startswith("{"):
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSON line: {exc}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
                raise ValueError(f"{path}:{number}: JSON line needs a string 'prompt'")
            text = record["prompt"]
            if isinstance(record.get("label"), str) and record["label"].strip():
                label = record["label"].strip()
        if label in prompts:
            raise ValueError(f"{path}:{number}: duplicate prompt label {label!r}")
        prompts[label] = text
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    return prompts


def _spec_bench_config(
    model: str,
    base_url: str,
    *,
    spec_method: str,
    runs: int,
    temperature: float,
    pp: int,
    tg: int,
    depths: list[int],
    prompt_types: list[str],
    baseline_tg_tps: float | None,
    custom_prompts: dict[str, str] | None,
) -> dict[str, Any]:
    """Build stored spec-bench config; custom prompts are hashed rather than stored verbatim."""
    config: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "mode": "spec-bench",
        "method": canonical_spec_method_hint(spec_method) or "auto",
        "runs": runs,
        "temperature": temperature,
        "pp": pp,
        "tg": tg,
        "depths": sorted(depths),
        "prompt_types": sorted(prompt_types),
        "baseline_tg_tps": baseline_tg_tps,
    }
    if selected := {k: v for k, v in (custom_prompts or {}).items() if k in prompt_types}:
        payload = json.dumps(selected, sort_keys=True, ensure_ascii=False).encode("utf-8")
        config["custom_prompts_sha256"] = hashlib.sha256(payload).hexdigest()
    return config


def _rate_color(pct: float) -> str:
    return "green" if pct >= 60 else ("yellow" if pct >= 40 else "red")


def _depth_label(d: int) -> str:
    if d == 0:
        return "0"
    return f"{d // 1024}K" if d >= 1024 and d % 1024 == 0 else f"{d:,}"


def _render_spec_results(
    console: Console,
    ok_samples: list[Any],
    *,
    per_position_acceptance: Any,
) -> None:
    from rich.table import Table

    has_speedup = any(s.speedup_ratio is not None for s in ok_samples)
    has_draft = any(s.draft_tps is not None for s in ok_samples)
    console.print()
    table = Table(
        title="[bold]Speculative Decoding Results[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_magenta",
    )
    cols: list[tuple[str, dict[str, Any]]] = [
        ("Prompt", {"no_wrap": True, "min_width": 10}),
        ("Depth", {"justify": "right", "no_wrap": True}),
        ("Eff t/s", {"justify": "right", "min_width": 7, "no_wrap": True}),
        ("α %", {"justify": "right", "min_width": 6, "no_wrap": True}),
        ("Waste", {"justify": "right", "min_width": 5, "no_wrap": True}),
        ("τ len", {"justify": "right", "min_width": 5, "no_wrap": True}),
    ]
    if has_draft:
        cols.extend(
            [
                ("Win", {"justify": "right", "no_wrap": True}),
                ("Draft t/s", {"justify": "right", "min_width": 9, "no_wrap": True}),
                ("Steps/s", {"justify": "right", "min_width": 7, "no_wrap": True}),
            ]
        )
    if has_speedup:
        cols.append(("Speed", {"justify": "right", "no_wrap": True}))
    cols.extend(
        [
            ("TTFT ms", {"justify": "right", "min_width": 7, "no_wrap": True}),
            ("Total ms", {"justify": "right", "min_width": 8, "no_wrap": True}),
        ]
    )
    for col, kw in cols:
        table.add_column(col, **kw)

    for s in ok_samples:
        row = [
            escape(s.prompt_type),
            _depth_label(s.depth),
            f"{s.effective_tg_tps:,.1f}",
            f"{s.acceptance_rate * 100:.1f}%" if s.acceptance_rate is not None else "—",
            f"{s.waste_ratio * 100:.0f}%" if s.waste_ratio is not None else "—",
            f"{s.acceptance_length:.1f}" if s.acceptance_length is not None else "—",
        ]
        if has_draft:
            row.extend(
                [
                    f"{s.draft_window:.0f}" if s.draft_window is not None else "—",
                    f"{s.draft_tps:,.1f}" if s.draft_tps is not None else "—",
                    f"{s.verify_steps_per_s:,.1f}" if s.verify_steps_per_s is not None else "—",
                ]
            )
        if has_speedup:
            row.append(f"{s.speedup_ratio:.2f}x" if s.speedup_ratio is not None else "—")
        row.extend([f"{s.ttft_ms:,.0f}", f"{s.total_ms:,.0f}"])
        table.add_row(*row)
    console.print(table)

    if not any(s.acceptance_rate is not None for s in ok_samples):
        console.print(
            "\n  [dim]ℹ Acceptance rate: not available (optional).[/]\n"
            "  [dim]  Effective t/s (shown above) is the primary metric and already captures MTP/spec-decode speedup.[/]\n"
            "  [dim]  For acceptance rate breakdown, ensure your server exposes /metrics with spec_decode counters[/]\n"
            "  [dim]  (vLLM: enabled by default at http://<host>:<port>/metrics; llama.cpp: start with --metrics flag).[/]"
        )
        return

    sources = {s.acceptance_source for s in ok_samples if s.acceptance_source}
    if sources in ({"response"}, {"timings"}):
        kind = "response metrics" if sources == {"response"} else "response timings"
        console.print(
            f"\n  [dim]Acceptance source:[/] per-request {kind} [green](exact, unaffected by concurrent traffic)[/]"
        )
    elif "prometheus" in sources:
        console.print(
            "\n  [dim]Acceptance source:[/] Prometheus counter deltas [yellow](server-wide; concurrent traffic skews per-request values)[/]\n"
            "  [dim]  vLLM can report exact per-request values: start the server with --per-request-spec-decode-metrics summary|detailed[/]"
        )

    step_arrays = [
        (s.per_step_accepted, s.per_step_drafted)
        for s in ok_samples
        if s.per_step_accepted is not None and s.per_step_drafted is not None
    ]
    if step_arrays and (per_pos := per_position_acceptance(step_arrays)):
        cells = [
            f"[dim]{pos}:[/][{_rate_color(r * 100)}]{r * 100:.0f}%[/{_rate_color(r * 100)}]"
            for pos, r in enumerate(per_pos)
        ]
        console.print(f"  [dim]Per-position acceptance:[/] {'  '.join(cells)}")

    best = max(ok_samples, key=lambda s: s.acceptance_rate or 0)
    worst = min(
        ok_samples,
        key=lambda s: s.acceptance_rate if s.acceptance_rate is not None else float("inf"),
    )
    if best.acceptance_rate is not None and worst.acceptance_rate is not None:
        console.print(
            f"\n  [dim]Highest acceptance:[/] [bold]{escape(best.prompt_type)}[/] ({best.acceptance_rate * 100:.1f}%)  "
            f"[dim]Lowest:[/] [bold]{escape(worst.prompt_type)}[/] ({worst.acceptance_rate * 100:.1f}%)"
        )

    if with_win := [
        s for s in ok_samples if s.draft_window is not None and s.acceptance_length is not None
    ]:
        avg_win = sum(s.draft_window for s in with_win) / len(with_win)
        avg_tau = sum(s.acceptance_length for s in with_win) / len(with_win)
        util = (window_utilization(avg_tau, avg_win) or 0.0) * 100
        avg_waste = (
            sum(s.waste_ratio for s in with_win if s.waste_ratio is not None) / len(with_win) * 100
        )
        u_style = "green" if util >= 50 else ("yellow" if util >= 25 else "red")
        console.print(
            f"  [dim]Draft window:[/] [{u_style}]{avg_tau - 1:.1f}/{avg_win:.0f} drafted positions accepted "
            f"({util:.0f}% utilization)[/{u_style}]  [dim]Avg waste: {avg_waste:.0f}%[/]"
        )
        if util < 50 and (optimal := suggested_draft_window(avg_tau, avg_win)) is not None:
            console.print(
                f"  [yellow]💡 Consider reducing num_speculative_tokens to ~{optimal} (currently ~{avg_win:.0f})[/]"
            )

    if not has_speedup and (with_steps := [s for s in ok_samples if s.verify_steps_per_s]):
        ceilings = [
            s.effective_tg_tps / s.verify_steps_per_s for s in with_steps if s.verify_steps_per_s
        ]
        console.print(
            f"  [dim]Speedup ceiling:[/] [bold]{min(ceilings):.1f}–{max(ceilings):.1f}x[/] "
            "[dim](eff t/s ÷ verify steps/s; the real figure needs --baseline-tgs from a run without speculation)[/]"
        )


def run_spec_bench(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    *,
    pp: int,
    tg: int,
    depths: list[int],
    spec_method: str = "auto",
    baseline_tg_tps: float | None = None,
    prompt_types: list[str] | None = None,
    metrics_url: str | None = None,
    runs: int = 1,
    temperature: float = 0.0,
    custom_prompts: dict[str, str] | None = None,
    output_dir: str | None = None,
    label: str | None = None,
    run_context: RunContext | None = None,
) -> list:
    """Run speculative decoding benchmark and display results."""
    from rich.panel import Panel

    from tool_eval_bench.adapters.measurement import HTTPMeasurementClient
    from tool_eval_bench.domain.spec_decode import per_position_acceptance
    from tool_eval_bench.runner.speculative import SpecDecodeSample, run_spec_bench

    prompt_types = prompt_types or ["filler", "code", "structured"]
    method_label = canonical_spec_method_hint(spec_method) or spec_method
    baseline_str = f"  baseline={baseline_tg_tps:.1f} t/s" if baseline_tg_tps else ""
    runs_str = f"  runs={runs}" if runs > 1 else ""
    console.print()
    console.print(
        Panel(
            f"[bold]{escape(display_name)}[/]\n"
            f"[dim]tg={tg}  depth={depths}  prompts={escape(str(prompt_types))}  method={escape(str(method_label))}"
            f"{runs_str}  temperature={temperature:g}{baseline_str}[/]",
            title="[bold]🔮 Speculative Decoding Benchmark[/]",
            border_style="bright_magenta",
        )
    )
    console.print()

    completed: list[SpecDecodeSample] = []

    async def on_sample(sample: SpecDecodeSample, idx: int, total: int) -> None:
        completed.append(sample)
        lbl = f"{escape(f'{sample.prompt_type:>10}')} @ d{sample.depth}"
        if sample.runs > 1:
            lbl += f" ×{sample.runs}"
        if sample.failed_runs and not sample.error:
            lbl += f" [yellow]({sample.failed_runs} failed)[/]"
        if sample.error:
            console.print(f"  [red]✗[/] {lbl} — {escape(redact_urls(sample.error))}")
            return
        parts = [
            f"  [green]✓[/] {lbl}",
            f"  [bold]{sample.effective_tg_tps:,.1f}[/] eff t/s",
            f"  [dim]{sample.tg_tps:,.1f} stream t/s[/]",
        ]
        if sample.acceptance_rate is not None:
            ar_pct = sample.acceptance_rate * 100
            st = _rate_color(ar_pct)
            parts.append(f"  [{st}]α={ar_pct:.1f}%[/{st}]")
            if sample.acceptance_rate_range is not None:
                lo, hi = sample.acceptance_rate_range
                parts.append(f"[dim] ({lo * 100:.0f}–{hi * 100:.0f})[/]")
        if sample.waste_ratio is not None:
            wr = sample.waste_ratio * 100
            wst = "green" if wr <= 20 else ("yellow" if wr <= 50 else "red")
            parts.append(f"  [{wst}]waste={wr:.0f}%[/{wst}]")
        if sample.acceptance_length is not None:
            parts.append(f"  [dim]τ={sample.acceptance_length:.1f}[/]")
        if sample.draft_window is not None:
            parts.append(f"  [dim]win={sample.draft_window:.0f}[/]")
        if sample.speedup_ratio is not None:
            sst = (
                "green"
                if sample.speedup_ratio >= 1.2
                else ("yellow" if sample.speedup_ratio >= 1.0 else "red")
            )
            parts.append(f"  [{sst}]{sample.speedup_ratio:.2f}x[/{sst}]")
        console.print("".join(parts))

    async def _run() -> None:
        await run_spec_bench(
            base_url,
            model,
            pp=pp,
            tg=tg,
            depths=depths,
            api_key=api_key,
            client_factory=HTTPMeasurementClient,
            spec_method=spec_method,
            baseline_tg_tps=baseline_tg_tps,
            prompt_types=prompt_types,
            on_sample=on_sample,
            metrics_url=metrics_url,
            runs=runs,
            temperature=temperature,
            custom_prompts=custom_prompts,
        )

    def _persist(*, stopped_early: bool) -> int:
        ok = [s for s in completed if not s.error]
        total_cells = len(depths) * len(prompt_types)
        failed_count = (len(completed) - len(ok)) + (
            max(0, total_cells - len(completed)) if stopped_early else 0
        )
        run = ModeRun(
            run_type="spec-bench",
            config=_spec_bench_config(
                model,
                base_url,
                spec_method=spec_method,
                runs=runs,
                temperature=temperature,
                pp=pp,
                tg=tg,
                depths=depths,
                prompt_types=prompt_types,
                baseline_tg_tps=baseline_tg_tps,
                custom_prompts=custom_prompts,
            ),
            scores={
                "samples": len(ok),
                "failed": failed_count,
                "failed_runs": sum(s.failed_runs for s in ok),
                "results": [s.to_result() for s in ok],
            },
            status="failed" if failed_count or stopped_early else "completed",
        )
        finalized = finalize_mode_run(
            run,
            spec_decode_report(
                display_name,
                ok,
                label=label,
                temperature=temperature,
                failed=failed_count,
                stopped_early=stopped_early,
            ),
            run_context=run_context,
            output_dir=output_dir,
        )
        report_run_saved(console, run, finalized)
        console.print(f"\n  [dim]📄 Report saved to {escape(str(finalized.report_path))}[/]")
        return failed_count

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        if completed:
            _persist(stopped_early=True)
        report_run_failed(console, "\n[bold red]Interrupted.[/]")
        sys.exit(1)
    except Exception as exc:
        if completed:
            _persist(stopped_early=True)
        report_run_failed(console, f"\n[bold red]Error: {escape(redact_urls(str(exc)))}[/]")
        sys.exit(1)

    if ok_samples := [s for s in completed if not s.error]:
        _render_spec_results(console, ok_samples, per_position_acceptance=per_position_acceptance)
    if failed_count := _persist(stopped_early=False):
        report_run_failed(
            console,
            f"[bold red]Speculative decoding benchmark failed in {failed_count} cell(s).[/]",
        )
    try:
        from tool_eval_bench import __version__

        console.print(f"  [dim]tool-eval-bench v{__version__}[/]")
    except ImportError:
        pass
    console.print()
    return completed
