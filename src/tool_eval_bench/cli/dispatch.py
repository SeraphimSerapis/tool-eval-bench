"""CLI dispatch router and mode execution for running benchmarks.

Defaults cascade:  .env file -> TOOL_EVAL_* env vars -> hardcoded fallbacks.
With --provider NAME (or TOOL_EVAL_PROVIDER), the TOOL_EVAL_<NAME>_* triple
replaces the generic base URL, API key, and model, so one .env can hold several
endpoints for A/B runs.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.application.resume import (  # noqa: F401
    result_requires_rerun as _resume_result_requires_rerun,
)
from tool_eval_bench.application.run_queries import invocation_session
from tool_eval_bench.application.service import BenchmarkService  # noqa: F401
from tool_eval_bench.cli import (
    arg_validation as _arg_validation,
)
from tool_eval_bench.cli import (
    compare_report as _compare_report,
)
from tool_eval_bench.cli import (
    helpers as _helpers,
)
from tool_eval_bench.cli import (
    local_commands as _local_commands,
)
from tool_eval_bench.cli import (
    modes as _modes,
)
from tool_eval_bench.cli import (
    perf_mode as _perf_mode,
)
from tool_eval_bench.cli import (
    plugin_runners as _plugin_runners,
)
from tool_eval_bench.cli import (
    pressure as _pressure_mod,
)
from tool_eval_bench.cli import (
    probe as _probe_mod,
)
from tool_eval_bench.cli import (
    resume_mode as _resume_mode,
)
from tool_eval_bench.cli import (
    scored_runners as _scored_runners,
)
from tool_eval_bench.cli import (
    session_setup as _session_setup,
)
from tool_eval_bench.cli import (
    spec_bench as _spec_bench_mod,
)
from tool_eval_bench.cli.commands import (  # noqa: F401
    resolve_scenarios as _resolve_scenarios,
)
from tool_eval_bench.cli.headless import (
    HeadlessConsole,
    emit_run_failed,
    headless_usage_errors,
    json_logging,
)
from tool_eval_bench.cli.helpers import (  # noqa: F401
    emit_headless_error as _headless_error,
)
from tool_eval_bench.cli.helpers import (  # noqa: F401
    metadata_for_storage as _metadata_for_storage,
)
from tool_eval_bench.cli.helpers import (  # noqa: F401
    parse_int_list as _parse_int_list,
)
from tool_eval_bench.cli.helpers import (  # noqa: F401
    parse_sweep_range as _parse_sweep_range,
)
from tool_eval_bench.cli.helpers import (  # noqa: F401
    persist_plugin_run as _persist_plugin_run,
)
from tool_eval_bench.cli.helpers import redact_url as _redact_url  # noqa: F401
from tool_eval_bench.cli.legacy_parser import _make_parser  # noqa: F401
from tool_eval_bench.cli.model_probe import (  # noqa: F401
    _detect_model,
    _probe_server,
)
from tool_eval_bench.cli.resume_mode import (  # noqa: F401
    _resume_config_mismatches,
)
from tool_eval_bench.cli.run_io import (  # noqa: F401
    aggregate_trials as _aggregate_trials,
)
from tool_eval_bench.cli.run_io import (  # noqa: F401
    emit_json_output as _emit_json_output,
)
from tool_eval_bench.cli.run_io import (  # noqa: F401
    stderr_progress_result as _stderr_progress_result,
)
from tool_eval_bench.cli.run_io import (  # noqa: F401
    stderr_progress_start as _stderr_progress_start,
)
from tool_eval_bench.cli.scored_runners import (  # noqa: F401
    _plain_verdict,
    _print_trials_summary,
    _report_model_label,
)
from tool_eval_bench.cli.server import (  # noqa: F401
    DISCOVERY_PORTS as _DISCOVERY_PORTS,
)
from tool_eval_bench.cli.server import (  # noqa: F401
    discover_server as _discover_server,
)
from tool_eval_bench.cli.session_setup import _PressureFill, _Target
from tool_eval_bench.runner.perf_presets import plan_perf
from tool_eval_bench.utils.urls import redact_urls as _redact_urls

logger = logging.getLogger(__name__)

# Set of argument dest names that are intentionally suppressed (not in ARGS_SCHEMA).
# Used by the drift-detection test in tests/test_api.py.
_HIDDEN_ARGS: frozenset[str] = frozenset({"command", "help"})


def _run_spec_bench_mode(target: _Target) -> bool:
    """Run the speculative-decoding benchmark. Returns True when the CLI is done."""
    args, console = target.args, target.console
    if args.spec_bench:
        # Spec-bench reads --pp, --tg, and --depth but ignores --perf-preset:
        # unset values keep the short grid it has always used.
        workload = plan_perf(
            "short",
            pp=args.pp,
            tg=args.tg,
            depths=None if args.depth is None else _parse_int_list(args.depth),
        )
        spec_prompts = [p.strip() for p in args.spec_prompts.split(",") if p.strip()]
        custom_prompts = _spec_bench_mod.load_spec_prompt_file(args.spec_prompt_file)
        # A file with no explicit selection runs every prompt in it.
        if custom_prompts and not any(label in custom_prompts for label in spec_prompts):
            spec_prompts = spec_prompts + list(custom_prompts)
        spec_samples = _spec_bench_mod.run_spec_bench(
            console,
            target.model,
            target.display_name,
            target.base_url,
            target.api_key,
            pp=workload.pp,
            tg=workload.tg,
            depths=workload.depths,
            spec_method=args.spec_method,
            baseline_tg_tps=args.baseline_tgs,
            prompt_types=spec_prompts,
            metrics_url=args.metrics_url,
            runs=args.spec_runs,
            temperature=args.temperature,
            custom_prompts=custom_prompts,
            output_dir=args.output_dir,
            label=args.label,
            run_context=target.run_context,
        )
        # Done unless accuracy plugins or the scored run still follow;
        # --skip-tool-eval drops only the scored run.
        if not _modes.any_plugin_selected(args) and (
            args.skip_tool_eval or (not args.perf and not args.perf_only)
        ):
            # The failed row and its run_failed message are already out; as with
            # --perf-only, only the last mode turns a failed cell into exit 1.
            if any(sample.error for sample in spec_samples):
                sys.exit(1)
            return True
    return False


def _run_pressure_sweep_mode(target: _Target) -> bool:
    """Run the context-pressure sweep. Returns True when the CLI is done."""
    args, console = target.args, target.console
    if args.context_pressure_sweep is not None:
        _pressure_mod.run_pressure_sweep(
            console,
            target.model,
            target.display_name,
            target.backend,
            target.base_url,
            target.api_key,
            args,
            display_url=target.display_url,
            extra_params=target.extra_params or None,
            label=args.label,
            run_context=target.run_context,
        )
        return True
    return False


def _run_spec_live_mode(target: _Target) -> None:
    """``--spec-live``: standalone live monitor (exits after session)."""
    args = target.args
    from tool_eval_bench.cli.spec_live_display import run_spec_live
    from tool_eval_bench.runner.spec_detection import canonical_spec_method_hint

    spec_method_hint = canonical_spec_method_hint(args.spec_method)

    try:
        asyncio.run(
            run_spec_live(
                target.base_url,
                api_key=target.api_key,
                metrics_url=args.metrics_url,
                model_name=target.display_name,
                poll_interval=args.spec_live_interval,
                spec_method=spec_method_hint,
                redact_endpoint=args.redact_url,
            )
        )
    except KeyboardInterrupt:
        pass


def _run_decision_live_mode(target: _Target) -> None:
    """``--decision-live``: standalone canary monitor (exits after session)."""
    args = target.args
    from tool_eval_bench.cli.decision_live_display import run_decision_live
    from tool_eval_bench.cli.helpers import adapter_options
    from tool_eval_bench.domain.decision import DecisionUnsupportedError
    from tool_eval_bench.plugins.decision.typed_decisions import DatasetIntegrityError

    try:
        asyncio.run(
            run_decision_live(
                target.base_url,
                model=target.model,
                api_key=target.api_key,
                metrics_url=args.metrics_url,
                display_url=target.display_url,
                interval=args.decision_live_interval,
                timeout_seconds=args.timeout,
                adapter_options=adapter_options(args),
            )
        )
    except KeyboardInterrupt:
        pass
    except (DecisionUnsupportedError, DatasetIntegrityError) as exc:
        detail = _redact_urls(str(exc)) if args.redact_url else str(exc)
        target.console.print(f"\n[bold red]Decision monitor error:[/] {escape(detail)}")
        sys.exit(1)


def _run_plugins_mode(target: _Target) -> bool:
    """Run the selected accuracy plugins. Returns True when the CLI is done."""
    args = target.args
    return _plugin_runners.run_selected_plugins(
        target.console,
        target.model,
        target.display_name,
        target.base_url,
        target.api_key,
        args,
        extra_params=target.extra_params or None,
        output_dir=args.output_dir,
        run_context=target.run_context,
    )


def _skip_tool_eval_mode(target: _Target) -> bool:
    """``--skip-tool-eval``: stop before the scenarios. Returns True when the CLI is done."""
    args = target.args
    if not args.skip_tool_eval:
        return False
    any_benchmark = (
        args.perf
        or args.perf_only
        or args.spec_bench
        or args.spec_live
        or _modes.any_plugin_selected(args)
    )
    if not any_benchmark:
        message = (
            "--skip-tool-eval has no effect without "
            "--perf, --perf-only, --spec-bench, --gsm8k, --mmlu, --mmlu-pro, --ifeval, "
            "--needle, --toolscale, or --decision-bench."
        )
        if args.json:
            logger.warning(message)
        else:
            target.console.print(f"\n  [yellow]⚠ {message}[/]\n")
    return True


def main() -> None:
    _helpers.load_dotenv_file()
    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.cli.parser import parse_cli_args

    parser, args = parse_cli_args(make_parser)

    console = Console()

    if getattr(args, "command", None) == "compare-report":
        _compare_report.run_compare_report_command(args, console)
        return

    # --json-file implies --json; _prepare_args records that on the namespace.
    headless = bool(args.json or args.json_file)
    if headless:
        headless_usage_errors(parser)
    with json_logging(headless):
        try:
            _run_cli(args, parser, console)
        except KeyboardInterrupt:
            # The runners handle an interrupt during the scenarios; this covers
            # the setup before them, so --json stderr stays JSON lines.
            if headless:
                emit_run_failed("interrupted")
            else:
                console.print("\n[bold red]Interrupted.[/]")
            sys.exit(1)


def _run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console) -> None:
    _arg_validation._prepare_args(args, parser, console)

    if getattr(args, "scenarios_from_diff", None):
        from tool_eval_bench.cli.retest_diffs import apply_scenarios_from_diff

        apply_scenarios_from_diff(args, parser, console)

    if _local_commands.handle_local_command(args, console):
        return

    if args.json:
        # stdout carries only the result envelope; see cli.headless.
        console = HeadlessConsole()
    _arg_validation._validate_explicit_scenarios(args, parser)
    args._session_id = uuid.uuid4().hex
    if args.resume and not args.probe:
        # _plan_resume reads the run again later; checking now keeps a bad
        # target from costing the preflight, warm-up, and any perf sweep.
        prev_run, _ = _resume_mode._load_resumable(args, console)
        args._session_id = _resume_mode._resumed_session_id(prev_run) or args._session_id
    # The RunContext carries the id into each row's metadata. The scope covers
    # a run whose context could not be built, which stores no metadata.
    with invocation_session(args._session_id):
        _run_session(args, parser, console)


def _run_session(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console
) -> None:
    """Run the benchmark modes of one invocation; ``_run_cli`` sets up its session."""
    endpoint = _session_setup._resolve_endpoint(args, parser, console)
    if args.probe:
        _probe_mod.run_probe_mode(args, console, endpoint, parser=parser)
        return
    if getattr(args, "doctor", False):
        from tool_eval_bench.cli.doctor import run_doctor_command

        run_doctor_command(args, console, endpoint, parser=parser)
        return

    target = _session_setup._resolve_target(args, parser, console, endpoint)
    if args.spec_live:
        _run_spec_live_mode(target)
        return
    if args.decision_live:
        _run_decision_live_mode(target)
        return
    if (
        getattr(args, "drift", False)
        or getattr(args, "drift_capture", False)
        or getattr(args, "drift_ref", None)
    ):
        from tool_eval_bench.cli.drift import run_drift_cli

        raw_route = getattr(args, "drift_route", None)
        eff_route = None if raw_route in (None, "auto") else raw_route
        run_drift_cli(
            args,
            console,
            base_url=target.base_url,
            model=target.model,
            api_key=target.api_key,
            backend=target.backend,
            route=eff_route,
            extra_params=target.extra_params,
            headers=dict(endpoint.probe_headers) or None,
            run_context=target.run_context,
        )
        return

    if _modes.matrix_requested(args):
        from tool_eval_bench.cli.matrix import prepare_matrix_wire_cells, run_matrix_sweep

        prepare_matrix_wire_cells(target)
        target = _session_setup._ready_target(target, endpoint.probe_headers)
        run_matrix_sweep(target, probe_headers=endpoint.probe_headers)
        return

    target = _session_setup._ready_target(target, endpoint.probe_headers)
    pressure: _PressureFill | None = None
    if args.resume and _modes.scored_run_follows(args):
        # Validate resume config before running --perf so a mismatch does not
        # discard completed throughput samples.
        pressure = _session_setup._prepare_context_pressure(target)
        _resume_mode._plan_resume(target, pressure)
        args._resume_planned = True
    throughput_samples, finished = _perf_mode._run_throughput_mode(target)
    if finished:
        return
    # --perf samples ride in the scored run's report. When no scored run
    # follows, save them on their own now, before a mode that may end the
    # process with sys.exit. A failed cell still exits 1, but only after that
    # mode has had its turn.
    perf_failed_count = 0
    if throughput_samples and not _modes.scored_run_follows(args):
        perf_failed_count = _perf_mode._save_throughput(target, throughput_samples)
        throughput_samples = []
    if _run_spec_bench_mode(target) or _run_pressure_sweep_mode(target):
        _perf_mode._exit_if_throughput_failed(target, perf_failed_count)
        return

    if pressure is None:
        pressure = _session_setup._prepare_context_pressure(target)
    if _modes.scored_run_follows(args):
        # Combined plugin flags (--gsm8k, --mmlu, --mmlu-pro, --ifeval, --needle,
        # --toolscale, --decision-bench) run after the tool-call scenarios, as
        # the CLI help states. Defer a --fail-on-safety exit (2) until any
        # requested plugins finish so they are not skipped.
        safety_exit: SystemExit | None = None
        try:
            _scored_runners._run_scored_mode(target, throughput_samples, pressure)
        except SystemExit as exc:
            if exc.code != 2 or not _modes.any_plugin_selected(args):
                raise
            safety_exit = exc
        _run_plugins_mode(target)
        if safety_exit is not None:
            raise safety_exit
        return

    if _run_plugins_mode(target) or _skip_tool_eval_mode(target):
        _perf_mode._exit_if_throughput_failed(target, perf_failed_count)
        return
    _scored_runners._run_scored_mode(target, throughput_samples, pressure)


if __name__ == "__main__":
    main()
