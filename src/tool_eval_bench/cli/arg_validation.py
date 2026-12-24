"""Argument normalization and pre-flight flag validation for CLI runs."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from datetime import datetime
from typing import Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.application.decision_audit import (
    check_decision_judge_url,
    decision_judge_config,
)
from tool_eval_bench.application.matrix import load_matrix_spec_file
from tool_eval_bench.cli import commands as _commands
from tool_eval_bench.cli.helpers import read_prompt_option
from tool_eval_bench.cli.modes import matrix_requested as _matrix_requested
from tool_eval_bench.cli.modes import mode_conflict as _mode_conflict
from tool_eval_bench.cli.modes import sends_system_prompt as _sends_system_prompt
from tool_eval_bench.cli.reviewer import prepare_reviewer_args, reviewer_requested
from tool_eval_bench.cli.scored_run import DECISION_JUDGE_BASE_URL_ENV, DECISION_JUDGE_MODEL_ENV
from tool_eval_bench.domain.effort import (
    deep_merge_extra_params,
    effort_extra_params,
    normalize_effort,
    normalize_effort_target,
    resolve_effort_override_conflicts,
)
from tool_eval_bench.domain.matrix import (
    DEFAULT_MAX_MATRIX_CELLS,
    MatrixPlan,
    parse_cell_spec,
    parse_effort_list,
    parse_float_list,
    plan_matrix_sweep,
)
from tool_eval_bench.domain.review import CONVERSATION_KEYS
from tool_eval_bench.domain.scenarios import Category

logger = logging.getLogger("tool_eval_bench.cli.dispatch")

_VALID_CATEGORIES = {c.value for c in Category}


def _runs_a_storage_command(args: argparse.Namespace) -> bool:
    """Whether the invocation only reads or manages stored runs."""
    offline_drift_diff = bool(getattr(args, "drift_diff", None)) or (
        not getattr(args, "drift", False)
        and bool(getattr(args, "drift_ref", None))
        and bool(getattr(args, "drift_cand", None))
    )
    return bool(
        args.history
        or args.leaderboard
        or args.export
        or args.compare
        or offline_drift_diff
        or getattr(args, "serve", False)
        or getattr(args, "card", None) is not None
        or getattr(args, "card_run", None)
        or getattr(args, "card_terminal", False)
        or getattr(args, "card_vs", None) is not None
        or getattr(args, "card_vs_run", None)
        or getattr(args, "delete", None) is not None
    )


def _judge_requested(args: argparse.Namespace) -> bool:
    return any(
        getattr(args, attr, None) is not None
        for attr in ("decision_judge", "decision_judge_base_url", "decision_judge_model")
    )


def _apply_decision_judge_env(args: argparse.Namespace) -> None:
    """Fill unset judge connection flags from ``TOOL_EVAL_DECISION_JUDGE_*`` when requested."""
    if not _judge_requested(args):
        return
    for attr, env in (
        ("decision_judge_base_url", DECISION_JUDGE_BASE_URL_ENV),
        ("decision_judge_model", DECISION_JUDGE_MODEL_ENV),
    ):
        if getattr(args, attr, None) is None:
            setattr(args, attr, os.getenv(env) or None)


def _resolve_system_prompt(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Materialize ``--system-prompt-file`` into canonical ``args.system_prompt``."""
    args.system_prompt = read_prompt_option(
        getattr(args, "system_prompt", None),
        getattr(args, "system_prompt_file", None),
        inline_flag="--system-prompt",
        file_flag="--system-prompt-file",
        parser=parser,
    )


def _drop_unused_system_prompt(args: argparse.Namespace, console: Console) -> None:
    """Ignore with a warning a system-prompt override for non-scenario modes."""
    if args.system_prompt is None or _sends_system_prompt(args):
        return
    msg = "--system-prompt applies only to tool-call scenarios and is ignored: this invocation runs none."
    if args.json:
        logger.warning(msg)
    else:
        console.print(f"\n  [yellow]⚠ {msg}[/]\n")
    args.system_prompt = None


def _parse_backend_kwargs_dict(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> dict[str, Any]:
    raw = getattr(args, "backend_kwargs", None)
    if not raw:
        return {}
    try:
        bk = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        parser.error(f"--backend-kwargs is not valid JSON: {exc}")
    if not isinstance(bk, dict):
        parser.error(f"--backend-kwargs must be a JSON object (dict), got {type(bk).__name__}")
    return bk


def _build_extra_params(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    *,
    wire_format: str = "openai",
    backend: str | None = None,
    base_url: str = "",
    model: str = "",
    include_effort: bool = True,
) -> dict[str, Any]:
    """Build extra_params from sampling, thinking, effort, and max-tokens flags."""
    extra: dict[str, Any] = {}
    if args.no_think:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    if include_effort and (raw_effort := getattr(args, "effort", None)) is not None:
        try:
            effort_overlay = effort_extra_params(
                raw_effort,
                wire_format=wire_format,
                backend=backend,
                base_url=base_url,
                model=model,
                effort_target=getattr(args, "effort_target", "auto"),
            )
        except ValueError as exc:
            parser.error(str(exc))
        extra = deep_merge_extra_params(extra, effort_overlay)
    for attr, key in (
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("repeat_penalty", "repetition_penalty"),
    ):
        if (val := getattr(args, attr)) is not None:
            extra[key] = val
    if (max_tokens := getattr(args, "max_tokens", None)) is not None:
        extra["max_tokens"] = max_tokens
    if bk := _parse_backend_kwargs_dict(args, parser):
        try:
            extra = resolve_effort_override_conflicts(extra, bk)
        except ValueError as exc:
            parser.error(str(exc))
    return extra


def _build_matrix_plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> MatrixPlan:
    """Parse and validate a matrix sweep specification before server contact."""
    base_bk = _parse_backend_kwargs_dict(args, parser)
    try:
        temperatures = (
            parse_float_list(args.matrix_temperatures)
            if getattr(args, "matrix_temperatures", None) is not None
            else None
        )
        efforts = (
            parse_effort_list(args.matrix_efforts)
            if getattr(args, "matrix_efforts", None) is not None
            else None
        )
        cell_specs = (
            [parse_cell_spec(spec) for spec in args.matrix_cell]
            if getattr(args, "matrix_cell", None)
            else None
        )
        matrix_doc = (
            load_matrix_spec_file(args.matrix_file)
            if getattr(args, "matrix_file", None) is not None
            else None
        )
        try:
            scenario_count: int | None = len(_commands.resolve_scenarios(args))
        except ValueError:
            scenario_count = None
        plan = plan_matrix_sweep(
            temperatures=temperatures,
            efforts=efforts,
            cell_specs=cell_specs,
            matrix_file_doc=matrix_doc,
            base_temperature=args.temperature,
            temperature_explicit=bool(getattr(args, "temperature_explicit", False)),
            base_effort=getattr(args, "effort", None),
            base_no_think=bool(args.no_think),
            base_max_tokens=getattr(args, "max_tokens", None),
            base_timeout=args.timeout,
            base_top_p=args.top_p,
            base_top_k=args.top_k,
            base_min_p=args.min_p,
            base_repeat_penalty=args.repeat_penalty,
            base_seed=args.seed,
            base_backend_kwargs=base_bk,
            trials=max(1, args.trials),
            max_cells=getattr(args, "matrix_max_cells", DEFAULT_MAX_MATRIX_CELLS),
            scenario_count=scenario_count,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return plan


def _validate_run_ranges(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Reject out-of-range run settings before any request (also rejects NaN)."""
    for flag, attr, minimum in (
        ("--max-turns", "max_turns", 1),
        ("--max-tokens", "max_tokens", 1),
        ("--matrix-max-cells", "matrix_max_cells", 1),
        ("--trials", "trials", 1),
        ("--spec-runs", "spec_runs", 1),
        ("--benchy-runs", "benchy_runs", 1),
        ("--pp", "pp", 1),
        ("--tg", "tg", 1),
        ("--context-size", "context_size", 1),
        ("--sweep-steps", "sweep_steps", 2),
        ("--needle-depths", "needle_depths", 1),
        ("--needle-lengths", "needle_lengths", 1),
        ("--gsm8k-limit", "gsm8k_limit", 0),
        ("--mmlu-limit", "mmlu_limit", 0),
        ("--mmlu-pro-limit", "mmlu_pro_limit", 0),
        ("--ifeval-limit", "ifeval_limit", 0),
        ("--toolscale-limit", "toolscale_limit", 0),
    ):
        if (val := getattr(args, attr, None)) is not None and val < minimum:
            parser.error(f"{flag} must be at least {minimum}, got {val}")

    for flag, attr, lo, hi in (
        ("--gsm8k-shots", "gsm8k_shots", 0, 8),
        ("--mmlu-shots", "mmlu_shots", 0, 5),
        ("--mmlu-pro-shots", "mmlu_pro_shots", 0, 5),
        ("--error-rate", "error_rate", 0.0, 1.0),
        ("--alpha", "alpha", 0.0, 1.0),
        ("--context-pressure", "context_pressure", 0.0, 1.0),
        ("--min-p", "min_p", 0.0, 1.0),
    ):
        if (val := getattr(args, attr, None)) is not None and not (lo <= val <= hi):
            parser.error(f"{flag} must be between {lo:g} and {hi:g}, got {val}")

    if (top_p := getattr(args, "top_p", None)) is not None and not (0.0 < top_p <= 1.0):
        parser.error(f"--top-p must be in (0, 1], got {top_p}")
    if (temp := getattr(args, "temperature", None)) is not None and (
        not math.isfinite(temp) or temp < 0
    ):
        parser.error(f"--temperature must be a finite number >= 0, got {temp}")
    for flag, attr in (
        ("--timeout", "timeout"),
        ("--repeat-penalty", "repeat_penalty"),
        ("--baseline-tgs", "baseline_tgs"),
        ("--spec-live-interval", "spec_live_interval"),
        ("--decision-live-interval", "decision_live_interval"),
    ):
        if (pos := getattr(args, attr, None)) is not None and (not math.isfinite(pos) or pos <= 0):
            parser.error(f"{flag} must be a finite number greater than 0, got {pos}")

    if (fill := getattr(args, "context_fill_tokens", None)) is not None:
        if fill < 1:
            parser.error(f"--context-fill-tokens must be at least 1, got {fill}")
        if getattr(args, "context_pressure", None) is not None:
            parser.error("--context-fill-tokens cannot be combined with --context-pressure")
        if getattr(args, "context_pressure_sweep", None) is not None:
            parser.error("--context-fill-tokens cannot be combined with --context-pressure-sweep")


def _prepare_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console
) -> None:
    """Normalize parsed flags before command routing or server discovery."""
    if args.json_file:
        args.json = True
    if args.json and (args.spec_live or args.decision_live):
        flag = "--spec-live" if args.spec_live else "--decision-live"
        parser.error(f"{flag} is an interactive monitor and cannot be combined with --json")
    if (conflict := _mode_conflict(args)) is not None:
        parser.error(conflict)

    _resolve_system_prompt(args, parser)
    _drop_unused_system_prompt(args, console)
    _validate_run_ranges(args, parser)

    if (raw_effort := getattr(args, "effort", None)) is not None:
        try:
            args.effort = normalize_effort(raw_effort)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        args.effort_target = normalize_effort_target(getattr(args, "effort_target", "auto"))
    except ValueError as exc:
        parser.error(str(exc))
    if args.no_think and (
        getattr(args, "effort", None) is not None
        or getattr(args, "matrix_efforts", None) is not None
    ):
        parser.error(
            "--no-think cannot be combined with --effort or --matrix-efforts; use --effort off"
        )
    if getattr(args, "matrix_fail_fast", False) and not _matrix_requested(args):
        parser.error(
            "--matrix-fail-fast requires matrix mode (--matrix-temperatures/--matrix-efforts/--matrix-cell/--matrix-file)"
        )

    matrix_plan: MatrixPlan | None = None
    if _matrix_requested(args):
        matrix_plan = _build_matrix_plan(args, parser)
        args._matrix_plan = matrix_plan

    # Fail fast when --effort-target is explicitly non-auto without any effort setting.
    if args.effort_target != "auto":
        has_effort = getattr(args, "effort", None) is not None or (
            matrix_plan is not None and matrix_plan.has_effort
        )
        if not has_effort:
            parser.error(
                f"--effort-target '{args.effort_target}' requires --effort, --matrix-efforts, "
                "or a matrix cell/file setting 'effort'"
            )

    _apply_decision_judge_env(args)

    judge_url = getattr(args, "decision_judge_base_url", None)
    judge_model = getattr(args, "decision_judge_model", None)
    try:
        if _judge_requested(args) and judge_url is None:
            raise ValueError(
                f"A decision judge requires --decision-judge-base-url or {DECISION_JUDGE_BASE_URL_ENV}"
            )
        if judge_url is not None and judge_model is None:
            check_decision_judge_url(judge_url)
        else:
            decision_judge_config(
                judge_url, judge_model, judge_set=getattr(args, "decision_judge", None)
            )
    except ValueError as exc:
        parser.error(str(exc))

    runs_scenarios = (
        getattr(args, "command", None) in {None, "run", "resume"}
        and _sends_system_prompt(args)
        and args.context_pressure_sweep is None
        and not _matrix_requested(args)
    )
    if judge_url is not None and not runs_scenarios:
        parser.error("Decision judge audits require a run or resume of tool-call scenarios")

    prepare_reviewer_args(args, parser)
    if reviewer_requested(args):
        if not runs_scenarios or getattr(args, "probe", False) or _runs_a_storage_command(args):
            parser.error("A reviewer requires a run or resume of tool-call scenarios")
        if getattr(args, "scenario_pack", None):
            parser.error(
                "A reviewer cannot be combined with --scenario-pack: it would receive the held-out scenarios"
            )
        if replaced := sorted(
            CONVERSATION_KEYS & _build_extra_params(args, parser, include_effort=False).keys()
        ):
            parser.error(
                f"--backend-kwargs {', '.join(replaced)} replaces the conversation, "
                "which would drop the reviewer's revision requests"
            )

    if args.resume and (not _sends_system_prompt(args) or args.context_pressure_sweep is not None):
        parser.error("--resume requires a run of tool-call scenarios")
    for flag, attr in (
        ("--check-tools", "check_tools"),
        ("--check-template", "check_template"),
        ("--check-cache", "check_cache"),
        ("--probe-quick", "probe_quick"),
        ("--probe-full", "probe_full"),
    ):
        if getattr(args, attr, False) and not args.probe:
            parser.error(f"{flag} requires probe or --probe")
    if getattr(args, "probe_quick", False) and getattr(args, "probe_full", False):
        parser.error("--probe-quick cannot be combined with --probe-full")
    if getattr(args, "doctor_quick", False) and not getattr(args, "doctor", False):
        parser.error("--doctor-quick requires doctor or --doctor")
    if (
        getattr(args, "drift", False)
        and not getattr(args, "drift_ref", None)
        and not getattr(args, "drift_diff", None)
    ):
        parser.error("--drift requires --drift-ref")
    if args.probe and (
        getattr(args, "doctor", False)
        or getattr(args, "drift", False)
        or getattr(args, "drift_capture", False)
        or getattr(args, "drift_ref", None)
        or getattr(args, "drift_diff", None)
    ):
        parser.error("--probe cannot be combined with --doctor or --drift")
    if getattr(args, "drift_capture", False) and (
        getattr(args, "drift_ref", None) or getattr(args, "drift_diff", None)
    ):
        parser.error("--drift-capture cannot be combined with --drift-ref or --drift-diff")
    if (
        getattr(args, "drift_cand", None)
        and not getattr(args, "drift_ref", None)
        and not getattr(args, "drift_diff", None)
    ):
        parser.error("--drift-cand requires --drift-ref or --drift-diff")
    if getattr(args, "retest_diffs", False) and not getattr(args, "compare", None):
        parser.error("--retest-diffs requires compare <left> <right> or --compare RUN_A RUN_B")
    for flag, attr in (
        ("--base-url-a", "base_url_a"),
        ("--base-url-b", "base_url_b"),
        ("--api-key-a", "api_key_a"),
        ("--api-key-b", "api_key_b"),
    ):
        if getattr(args, attr, None) is not None and not getattr(args, "retest_diffs", False):
            parser.error(f"{flag} requires --retest-diffs")
    if args.reference_date:
        try:
            if len(args.reference_date) != 10:
                raise ValueError("not YYYY-MM-DD")
            parsed_ref = datetime.strptime(args.reference_date, "%Y-%m-%d").date()
            if parsed_ref.year < 2 or parsed_ref.year > 9998:
                raise ValueError("reference date year out of supported range (0002-9998)")
        except ValueError:
            parser.error(
                f"Invalid --reference-date '{args.reference_date}'. Expected format: YYYY-MM-DD (e.g. 2026-03-20)"
            )


def _reject_unknown_categories(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if invalid := {c.upper() for c in args.categories or []} - _VALID_CATEGORIES:
        parser.error(
            f"Unknown categories: {', '.join(sorted(invalid))}. Valid: {', '.join(sorted(_VALID_CATEGORIES))}"
        )


def _validate_explicit_scenarios(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if (
        args.probe
        or getattr(args, "doctor", False)
        or getattr(args, "drift", False)
        or getattr(args, "drift_capture", False)
        or getattr(args, "drift_diff", None)
        or getattr(args, "drift_ref", None)
    ):
        return
    if args.scenario_pack and args.context_pressure_sweep is not None:
        parser.error(
            "--scenario-pack cannot be combined with --context-pressure-sweep: "
            "the sweep report publishes full traces"
        )
    try:
        resolved = _commands.resolve_scenarios(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not resolved and not getattr(args, "resume", None) and _sends_system_prompt(args):
        _reject_unknown_categories(args, parser)
        msg = "No scenarios matched the selected filters"
        if "P" in {c.upper() for c in args.categories or []} and not (
            args.hardmode or args.hardmode_only
        ):
            msg += "; Category P is Hard Mode, so add --hardmode"
        parser.error(msg)


def _validate_scenario_selection(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console
) -> None:
    """Reject a bad pack or category before making any server requests."""
    try:
        packs = _commands.resolve_packs(args)
        _commands.resolve_scenarios(args)
    except ValueError as exc:
        parser.error(str(exc))
    if packs and not args.json:
        names = ", ".join(f"{escape(p.name)} ({escape(p.content_hash)})" for p in packs)
        console.print(
            f"  [dim]🔒 Held-out packs: {names} — {sum(len(p.scenarios) for p in packs)} scenario(s)[/]"
        )
    if args.categories:
        _reject_unknown_categories(args, parser)
        from tool_eval_bench.domain.scenarios import CATEGORY_LABELS

        cat_names = ", ".join(
            f"{c.upper()} ({CATEGORY_LABELS[Category(c.upper())]})" for c in args.categories
        )
        if not args.json:
            console.print(
                f"  [dim]📋 Categories: {cat_names} ({len(_commands.resolve_scenarios(args))} scenarios)[/]"
            )


def _scenario_selector_label(args: argparse.Namespace) -> str:
    """Describe the scenario selection for the run report."""
    resolved = _commands.resolve_scenarios(args)
    if args.scenarios:
        return ", ".join(args.scenarios)
    if args.categories:
        return f"categories {', '.join(c.upper() for c in args.categories)} ({len(resolved)})"
    return f"{'short' if args.short else 'all'} ({len(resolved)})"
