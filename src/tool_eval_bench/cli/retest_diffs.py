"""Targeted multi-trial re-testing of discordant scenarios between two stored runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from tool_eval_bench.application.comparison import (
    _paired_bootstrap_ci95,
    build_run_comparison,
    compute_paired_comparison,
    exact_two_sided_sign_p_value,
    extract_result_maps,
    is_infrastructure_failure_dict,
)
from tool_eval_bench.application.run_queries import invocation_session, resolve_run
from tool_eval_bench.application.service import open_benchmark_service
from tool_eval_bench.cli.commands import resolve_packs
from tool_eval_bench.cli.headless import exit_invalid_arguments
from tool_eval_bench.cli.history import STATUS_SYMBOLS, _format_signed_pct
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS
from tool_eval_bench.domain.scenarios import ScenarioDefinition
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.utils.urls import redact_url, redact_urls, validate_http_url

DEFAULT_RETEST_TRIALS = 5
_DEFAULT_LOCAL_BASE_URL = "http://localhost:8000"


def resolve_discordant_scenarios_for_diff(
    run_id_a: str, run_id_b: str
) -> tuple[str, dict[str, Any], str, dict[str, Any], dict[str, Any]]:
    """Resolve two stored runs and compute their paired comparison payload."""
    pairs: list[tuple[str, dict[str, Any]]] = []
    for rid in (run_id_a, run_id_b):
        resolved = resolve_run(rid)
        if resolved is None:
            msg = (
                "No runs found in database for 'latest'"
                if rid.lower() == "latest"
                else f"Run '{rid}' not found in database"
            )
            raise ValueError(msg)
        run_id, record = resolved
        results = (record.get("scores") or {}).get("scenario_results")
        if not isinstance(results, list) or not results:
            raise ValueError(f"Run '{run_id}' has no scenario results to compare")
        pairs.append((run_id, record))
    (id_a, run_a), (id_b, run_b) = pairs
    return (
        id_a,
        run_a,
        id_b,
        run_b,
        build_run_comparison(run_a, run_b, bootstrap_samples=0)["paired_stats"],
    )


def _resolve_discordant_definitions(
    discordant_ids: Sequence[str], args: argparse.Namespace
) -> tuple[list[ScenarioDefinition], list[dict[str, Any]] | None]:
    """Resolve ScenarioDefinitions for discordant IDs from public + pack registries."""
    packs = resolve_packs(args)
    by_id = {s.id: s for s in ALL_SCENARIOS_WITH_HARDMODE}
    for pack in packs:
        by_id.update({s.id: s for s in pack.scenarios})
    if missing := [sid for sid in discordant_ids if sid not in by_id]:
        raise ValueError(
            f"Discordant scenarios not found in the public registry: {', '.join(missing)}. "
            "If they came from a held-out pack, pass --scenario-pack <DIR>."
        )
    return [by_id[sid] for sid in discordant_ids], [dict(p.to_dict()) for p in packs] or None


def apply_scenarios_from_diff(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console
) -> None:
    """Populate ``args.scenarios`` from ``--scenarios-from-diff <run_a> <run_b>``."""
    pair = getattr(args, "scenarios_from_diff", None)
    if not pair:
        return
    for conflict in ("scenarios", "resume", "compare"):
        if getattr(args, conflict, None):
            parser.error(f"--scenarios-from-diff cannot be combined with --{conflict}")
    try:
        id_a, _, id_b, _, paired = resolve_discordant_scenarios_for_diff(pair[0], pair[1])
    except ValueError as exc:
        parser.error(str(exc))

    discordant_ids = list(paired["discordant_scenario_ids"])
    if not discordant_ids:
        if getattr(args, "json", False):
            text = (
                json.dumps(
                    {
                        "event": "no_discordant_scenarios",
                        "run_a": id_a,
                        "run_b": id_b,
                        "discordant_scenario_ids": [],
                        "verdict": paired["verdict"],
                    },
                    indent=2,
                )
                + "\n"
            )
            if json_file := getattr(args, "json_file", None):
                from pathlib import Path

                out_path = Path(json_file)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
        else:
            console.print(
                f"\n  [green]Runs '{escape(id_a)}' and '{escape(id_b)}' have 0 discordant scenarios; nothing to re-run.[/]\n"
            )
        raise SystemExit(0)

    try:
        _resolve_discordant_definitions(discordant_ids, args)
    except ValueError as exc:
        parser.error(str(exc))
    args.scenarios = discordant_ids


def _extract_variant_setting(config: Mapping[str, Any], key: str) -> Any:
    """Read ``locale`` or ``variant_seed`` from config or ``scenario_variants``."""
    direct_key = "variant_seed" if key == "seed" else key
    if config.get(direct_key) is not None:
        return config[direct_key]
    if isinstance(variants := config.get("scenario_variants"), Mapping):
        for meta in variants.values():
            if isinstance(meta, Mapping) and meta.get(key) is not None:
                return meta[key]
    return None


def _opt_int(raw: Any, default: int | None = None, *, minimum: int | None = None) -> int | None:
    return (
        raw
        if isinstance(raw, int)
        and not isinstance(raw, bool)
        and (minimum is None or raw >= minimum)
        else default
    )


def _opt_float(raw: Any, default: float, *, positive: bool = False) -> float:
    return (
        float(raw)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and (not positive or raw > 0)
        else default
    )


def _build_side_kwargs(
    run_id: str,
    run_record: Mapping[str, Any],
    *,
    base_url: str,
    api_key: str | None,
    backend_override: str | None,
    scenarios: list[ScenarioDefinition],
    scenario_packs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Reconstruct ``BenchmarkService.run_benchmark`` kwargs from a stored run."""
    raw_cfg = run_record.get("config")
    cfg: Mapping[str, Any] = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    model = str(cfg.get("model") or run_record.get("model") or "").strip()
    if not model:
        raise ValueError(f"Stored run '{run_id}' has no model name in its config")
    if reviewer := cfg.get("reviewer"):
        name = reviewer.get("model", "?") if isinstance(reviewer, Mapping) else "?"
        raise ValueError(
            f"Stored run '{run_id}' was reviewed by {name}; --retest-diffs cannot reproduce a reviewer and would retest the model alone"
        )
    backend = str(backend_override or cfg.get("backend") or "unknown").lower()
    if backend not in ACCEPTED_BACKEND_LABELS:
        raise ValueError(f"Unsupported backend '{backend}'. Supported: {', '.join(BACKEND_LABELS)}")

    raw_locale, raw_ref_date, raw_extra = (
        _extract_variant_setting(cfg, "locale"),
        cfg.get("reference_date"),
        cfg.get("extra_params"),
    )
    return {
        "model": model,
        "backend": backend,
        "base_url": base_url,
        "api_key": api_key,
        "scenarios": list(scenarios),
        "temperature": _opt_float(cfg.get("temperature"), 0.0),
        "timeout_seconds": _opt_float(
            cfg.get("timeout_seconds"), DEFAULT_REQUEST_TIMEOUT_SECONDS, positive=True
        ),
        "max_turns": _opt_int(cfg.get("max_turns"), 8, minimum=1),
        "seed": _opt_int(cfg.get("seed")),
        "variant_seed": _opt_int(_extract_variant_setting(cfg, "seed")),
        "locale": str(raw_locale) if isinstance(raw_locale, str) and raw_locale else None,
        "reference_date": str(raw_ref_date)
        if isinstance(raw_ref_date, str) and raw_ref_date
        else None,
        "alpha": _opt_float(cfg.get("alpha"), 0.7),
        "extra_params": dict(raw_extra) if isinstance(raw_extra, Mapping) else None,
        "weight_by_difficulty": bool(cfg.get("weight_by_difficulty", False)),
        "system_prompt": raw_prompt
        if isinstance(raw_prompt := cfg.get("system_prompt"), str)
        else None,
        "scenario_packs": scenario_packs,
    }


def _summarize_side_trials(
    trial_runs: Sequence[Mapping[str, Any]], scenario_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Compute per-scenario mean points, Pass@k, and Pass^k across trials."""
    stats: dict[str, dict[str, Any]] = {}
    for sid in scenario_ids:
        points: list[int] = []
        passes: list[bool] = []
        for run in trial_runs:
            results = (run.get("scores") or {}).get("scenario_results") or []
            matched = next(
                (r for r in results if isinstance(r, Mapping) and str(r.get("scenario_id")) == sid),
                None,
            )
            if matched is None or is_infrastructure_failure_dict(matched):
                continue
            points.append(int(matched.get("points") or 0))
            passes.append(matched.get("status") == "pass")
        stats[sid] = (
            {
                "graded_trials": len(points),
                "mean_points": sum(points) / len(points),
                "points": points,
                "pass_at_k": any(passes),
                "pass_hat_k": all(passes),
            }
            if points
            else {
                "graded_trials": 0,
                "mean_points": None,
                "points": [],
                "pass_at_k": False,
                "pass_hat_k": False,
            }
        )
    return stats


def _trial_level_pct_deltas(
    runs_a: Sequence[Mapping[str, Any]],
    runs_b: Sequence[Mapping[str, Any]],
    scenario_ids: Sequence[str],
) -> list[float]:
    """Compute paired percentage-point deltas per trial index across discordant IDs."""
    deltas: list[float] = []
    for run_a, run_b in zip(runs_a, runs_b, strict=False):
        map_a = {
            str(r["scenario_id"]): r
            for r in ((run_a.get("scores") or {}).get("scenario_results") or [])
            if isinstance(r, Mapping) and "scenario_id" in r
        }
        map_b = {
            str(r["scenario_id"]): r
            for r in ((run_b.get("scores") or {}).get("scenario_results") or [])
            if isinstance(r, Mapping) and "scenario_id" in r
        }
        paired = compute_paired_comparison(map_a, map_b, scenario_ids, bootstrap_samples=0)
        if paired["shared_count"] > 0:
            deltas.append(float(paired["mean_pct_delta"]))
    return deltas


def _fail_retest(console: Console, args: argparse.Namespace, message: str) -> NoReturn:
    if getattr(args, "json", False):
        exit_invalid_arguments(message)
    console.print(f"\n[bold red]Error:[/] {escape(message)}\n")
    raise SystemExit(2)


def run_retest_diffs_command(args: argparse.Namespace, console: Console) -> None:
    """Execute ``compare <left> <right> --retest-diffs`` and print summary table."""
    if getattr(args, "json", False):
        exit_invalid_arguments("--retest-diffs does not support --json")
    compare_pair = getattr(args, "compare", None)
    if not compare_pair or len(compare_pair) != 2:
        _fail_retest(
            console, args, "--retest-diffs requires two run IDs via compare <left> <right>"
        )
    trials = getattr(args, "trials", DEFAULT_RETEST_TRIALS)
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        _fail_retest(console, args, f"--trials must be an integer >= 1, got {trials!r}")
    try:
        id_a, run_a, id_b, run_b, initial_paired = resolve_discordant_scenarios_for_diff(
            compare_pair[0], compare_pair[1]
        )
    except ValueError as exc:
        _fail_retest(console, args, str(exc))

    discordant_ids = list(initial_paired["discordant_scenario_ids"])
    if not discordant_ids:
        console.print(
            f"\n  [green]Runs '{escape(id_a)}' and '{escape(id_b)}' have no discordant scenarios to re-test.[/]\n"
        )
        return

    try:
        discordant_scenarios, scenario_packs = _resolve_discordant_definitions(discordant_ids, args)
        env_url = os.getenv("TOOL_EVAL_BASE_URL") or _DEFAULT_LOCAL_BASE_URL
        url_a = getattr(args, "base_url_a", None) or getattr(args, "base_url", None) or env_url
        url_b = getattr(args, "base_url_b", None) or getattr(args, "base_url", None) or env_url
        validate_http_url(url_a, what="Baseline A base URL")
        validate_http_url(url_b, what="Candidate B base URL")
        env_key = os.getenv("TOOL_EVAL_API_KEY") or None
        key_a = getattr(args, "api_key_a", None) or getattr(args, "api_key", None) or env_key
        key_b = getattr(args, "api_key_b", None) or getattr(args, "api_key", None) or env_key
        backend_override = getattr(args, "backend", None)
        kwargs_a, kwargs_b = (
            _build_side_kwargs(
                rid,
                rec,
                base_url=url,
                api_key=key,
                backend_override=backend_override,
                scenarios=discordant_scenarios,
                scenario_packs=scenario_packs,
            )
            for rid, rec, url, key in ((id_a, run_a, url_a, key_a), (id_b, run_b, url_b, key_b))
        )
    except ValueError as exc:
        _fail_retest(console, args, str(exc))

    redact = bool(getattr(args, "redact_url", False))
    disp_a, disp_b = (redact_url(u) if redact else u for u in (url_a, url_b))
    console.print(
        f"\n  [bold]Targeted Discordant Re-Test:[/] {len(discordant_scenarios)} scenarios, "
        f"{trials} {'trial' if trials == 1 else 'trials'} per side"
    )
    console.print(
        f"  [dim]A: {escape(kwargs_a['model'])} @ {escape(disp_a)}[/]\n  [dim]B: {escape(kwargs_b['model'])} @ {escape(disp_b)}[/]\n"
    )

    try:
        with (
            open_benchmark_service(getattr(args, "output_dir", None)) as service,
            invocation_session(uuid.uuid4().hex),
        ):

            async def _run_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                runs_a: list[dict[str, Any]] = []
                runs_b: list[dict[str, Any]] = []
                for label, kw, bucket in (
                    ("baseline A", kwargs_a, runs_a),
                    ("candidate B", kwargs_b, runs_b),
                ):
                    for idx in range(1, trials + 1):
                        console.print(f"  [dim]Running {label} trial {idx}/{trials}...[/]")
                        bucket.append(
                            await service.run_benchmark(
                                **{**kw, "scenarios": list(discordant_scenarios)}
                            )
                        )
                return runs_a, runs_b

            trial_runs_a, trial_runs_b = asyncio.run(_run_all())
    except KeyboardInterrupt:
        console.print("\n[bold red]Interrupted.[/]")
        sys.exit(1)
    except Exception as exc:
        detail = redact_urls(str(exc)) if redact else str(exc)
        console.print(f"\n[bold red]Error:[/] {escape(detail)}\n")
        sys.exit(1)

    _render_retest_summary(
        console,
        id_a=id_a,
        run_a=run_a,
        id_b=id_b,
        run_b=run_b,
        discordant_ids=discordant_ids,
        trial_runs_a=trial_runs_a,
        trial_runs_b=trial_runs_b,
        trials=trials,
    )


def _format_side_cell(stats: Mapping[str, Any]) -> str:
    if (mean := stats["mean_points"]) is None:
        return "[yellow]infra error[/]"
    return f"{mean:.2f}/2 ({'yes' if stats['pass_at_k'] else 'no'} / {'yes' if stats['pass_hat_k'] else 'no'})"


def _render_retest_summary(
    console: Console,
    *,
    id_a: str,
    run_a: Mapping[str, Any],
    id_b: str,
    run_b: Mapping[str, Any],
    discordant_ids: Sequence[str],
    trial_runs_a: Sequence[Mapping[str, Any]],
    trial_runs_b: Sequence[Mapping[str, Any]],
    trials: int,
) -> None:
    """Render the Paired Discordant Re-Test Summary Table and multi-trial verdict."""
    init_res_a = (run_a.get("scores") or {}).get("scenario_results") or []
    init_res_b = (run_b.get("scores") or {}).get("scenario_results") or []
    init_map_a, init_map_b, _ = extract_result_maps(init_res_a, init_res_b)
    stats_a = _summarize_side_trials(trial_runs_a, discordant_ids)
    stats_b = _summarize_side_trials(trial_runs_b, discordant_ids)

    table = Table(
        title=f"[bold]Paired Discordant Re-Test Summary (k={trials})[/]",
        show_header=True,
        header_style="bold",
        border_style="bright_cyan",
        expand=True,
    )
    for col, kw in (
        ("ID", {"width": 10, "no_wrap": True}),
        ("Initial A -> B", {"justify": "center", "min_width": 14}),
        ("A Mean (Pass@k / Pass^k)", {"justify": "center", "min_width": 22}),
        ("B Mean (Pass@k / Pass^k)", {"justify": "center", "min_width": 22}),
        ("Multi-Trial Δ", {"justify": "right", "min_width": 13}),
    ):
        table.add_column(col, **kw)

    scenario_mean_deltas: list[float] = []
    a_wins = b_wins = 0
    for sid in discordant_ids:
        ra, rb = init_map_a.get(sid) or {}, init_map_b.get(sid) or {}
        sa, sb = stats_a[sid], stats_b[sid]
        mean_a, mean_b = sa["mean_points"], sb["mean_points"]
        if mean_a is not None and mean_b is not None:
            diff_pts = mean_b - mean_a
            scenario_mean_deltas.append(diff_pts)
            if diff_pts > 1e-9:
                b_wins += 1
                delta_cell = f"[bold green]+{diff_pts:.2f}[/]"
            elif diff_pts < -1e-9:
                a_wins += 1
                delta_cell = f"[bold red]{diff_pts:.2f}[/]"
            else:
                delta_cell = "[dim]0.00[/]"
        else:
            delta_cell = "[yellow]excluded[/]"
        init_cell = (
            f"{STATUS_SYMBOLS.get(str(ra.get('status') or 'fail'), '?')} {int(ra.get('points') or 0)}/2 -> "
            f"{STATUS_SYMBOLS.get(str(rb.get('status') or 'fail'), '?')} {int(rb.get('points') or 0)}/2"
        )
        table.add_row(
            escape(sid), init_cell, _format_side_cell(sa), _format_side_cell(sb), delta_cell
        )

    console.print()
    console.print(table)

    if not scenario_mean_deltas:
        console.print(
            Panel(
                "  [yellow]Multi-trial verdict:[/] No gradable discordant scenarios completed without infrastructure errors.",
                border_style="yellow",
                padding=(0, 2),
            )
        )
        console.print()
        return

    mean_pct_delta = (sum(scenario_mean_deltas) / (2.0 * len(scenario_mean_deltas))) * 100.0
    trial_pct_deltas = _trial_level_pct_deltas(trial_runs_a, trial_runs_b, discordant_ids)
    ci_low, ci_high = _paired_bootstrap_ci95(
        trial_pct_deltas if len(trial_pct_deltas) >= 2 else (),
        mean_pct_delta=mean_pct_delta,
        bootstrap_samples=2000,
        seed=0,
    )
    trial_b_wins = sum(1 for d in trial_pct_deltas if d > 1e-9)
    trial_a_wins = sum(1 for d in trial_pct_deltas if d < -1e-9)
    scenario_sign_p = exact_two_sided_sign_p_value(a_wins, b_wins)
    trial_sign_p = exact_two_sided_sign_p_value(trial_a_wins, trial_b_wins)
    enough_trials = len(trial_pct_deltas) >= DEFAULT_RETEST_TRIALS
    confirmed_b = (
        (scenario_sign_p < 0.05 and b_wins > a_wins)
        or (trial_sign_p < 0.05 and trial_b_wins > trial_a_wins)
        or (enough_trials and all(d > 1e-9 for d in trial_pct_deltas))
    )
    confirmed_a = (
        (scenario_sign_p < 0.05 and a_wins > b_wins)
        or (trial_sign_p < 0.05 and trial_a_wins > trial_b_wins)
        or (enough_trials and all(d < -1e-9 for d in trial_pct_deltas))
    )

    if abs(mean_pct_delta) < 1e-9:
        verdict = "[dim]Multi-trial verdict:[/] Converged; multi-trial means match and the initial gap was single-run variance."
    elif confirmed_b and mean_pct_delta > 0:
        verdict = "[bold green]Multi-trial verdict:[/] Confirmed improvement; candidate B consistently outperforms baseline A on the discordant scenarios."
    elif confirmed_a and mean_pct_delta < 0:
        verdict = "[bold red]Multi-trial verdict:[/] Confirmed regression; candidate B consistently trails baseline A on the discordant scenarios."
    else:
        verdict = "[bold yellow]Multi-trial verdict:[/] Inconclusive across trials; variance still overlaps zero."

    summary_text = (
        f"  [bold]Discordant subset delta:[/] {_format_signed_pct(mean_pct_delta)} pts, "
        f"95% CI [{_format_signed_pct(ci_low)}, {_format_signed_pct(ci_high)}] pts, "
        f"{b_wins} B higher, {a_wins} A higher\n  {verdict}"
    )
    console.print(Panel(summary_text, border_style="bright_cyan", padding=(0, 2)))
    console.print()
