"""CLI dispatch router and mode execution for running benchmarks.

Defaults cascade:  .env file -> TOOL_EVAL_* env vars -> hardcoded fallbacks.
With --provider NAME (or TOOL_EVAL_PROVIDER), the TOOL_EVAL_<NAME>_* triple
replaces the generic base URL, API key, and model, so one .env can hold several
endpoints for A/B runs.
"""

from __future__ import annotations

import importlib
import logging
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse

    from rich.console import Console

    # Kept as an explicit import so the architecture boundary check verifies
    # cli.dispatch references application.service directly (never runner.service).
    from tool_eval_bench.application.service import BenchmarkService as BenchmarkService
    from tool_eval_bench.cli.session_setup import _PressureFill, _Target

logger = logging.getLogger(__name__)

# Set of argument dest names that are intentionally suppressed (not in ARGS_SCHEMA).
# Used by the drift-detection test in tests/test_api.py.
_HIDDEN_ARGS: frozenset[str] = frozenset({"command", "help"})

# PEP 562 lazy re-exports and submodule seams: name -> (module_path, attr_or_None).
# Keeps `import tool_eval_bench.cli.bench`, `--version`, and `<cmd> --help`
# from eagerly loading scenarios, orchestrator, httpx, resume, or rich.
_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "Console": ("rich.console", "Console"),
    "escape": ("rich.markup", "escape"),
    "_resume_result_requires_rerun": (
        "tool_eval_bench.application.resume",
        "result_requires_rerun",
    ),
    "invocation_session": ("tool_eval_bench.application.run_queries", "invocation_session"),
    "BenchmarkService": ("tool_eval_bench.application.service", "BenchmarkService"),
    "_arg_validation": ("tool_eval_bench.cli.arg_validation", None),
    "_compare_report": ("tool_eval_bench.cli.compare_report", None),
    "_helpers": ("tool_eval_bench.cli.helpers", None),
    "_local_commands": ("tool_eval_bench.cli.local_commands", None),
    "_modes": ("tool_eval_bench.cli.modes", None),
    "_perf_mode": ("tool_eval_bench.cli.perf_mode", None),
    "_plugin_runners": ("tool_eval_bench.cli.plugin_runners", None),
    "_pressure_mod": ("tool_eval_bench.cli.pressure", None),
    "_probe_mod": ("tool_eval_bench.cli.probe", None),
    "_resume_mode": ("tool_eval_bench.cli.resume_mode", None),
    "_scored_runners": ("tool_eval_bench.cli.scored_runners", None),
    "_session_setup": ("tool_eval_bench.cli.session_setup", None),
    "_spec_bench_mod": ("tool_eval_bench.cli.spec_bench", None),
    "_resolve_scenarios": ("tool_eval_bench.cli.commands", "resolve_scenarios"),
    "HeadlessConsole": ("tool_eval_bench.cli.headless", "HeadlessConsole"),
    "emit_run_failed": ("tool_eval_bench.cli.headless", "emit_run_failed"),
    "headless_usage_errors": ("tool_eval_bench.cli.headless", "headless_usage_errors"),
    "json_logging": ("tool_eval_bench.cli.headless", "json_logging"),
    "_headless_error": ("tool_eval_bench.cli.helpers", "emit_headless_error"),
    "_metadata_for_storage": ("tool_eval_bench.cli.helpers", "metadata_for_storage"),
    "_parse_int_list": ("tool_eval_bench.cli.helpers", "parse_int_list"),
    "_parse_sweep_range": ("tool_eval_bench.cli.helpers", "parse_sweep_range"),
    "_persist_plugin_run": ("tool_eval_bench.cli.helpers", "persist_plugin_run"),
    "_redact_url": ("tool_eval_bench.cli.helpers", "redact_url"),
    "_make_parser": ("tool_eval_bench.cli.legacy_parser", "_make_parser"),
    "_detect_model": ("tool_eval_bench.cli.model_probe", "_detect_model"),
    "_probe_server": ("tool_eval_bench.cli.model_probe", "_probe_server"),
    "_resume_config_mismatches": ("tool_eval_bench.cli.resume_mode", "_resume_config_mismatches"),
    "_aggregate_trials": ("tool_eval_bench.cli.run_io", "aggregate_trials"),
    "_emit_json_output": ("tool_eval_bench.cli.run_io", "emit_json_output"),
    "_stderr_progress_result": ("tool_eval_bench.cli.run_io", "stderr_progress_result"),
    "_stderr_progress_start": ("tool_eval_bench.cli.run_io", "stderr_progress_start"),
    "_plain_verdict": ("tool_eval_bench.cli.scored_runners", "_plain_verdict"),
    "_print_trials_summary": ("tool_eval_bench.cli.scored_runners", "_print_trials_summary"),
    "_report_model_label": ("tool_eval_bench.cli.scored_runners", "_report_model_label"),
    "_DISCOVERY_PORTS": ("tool_eval_bench.cli.server", "DISCOVERY_PORTS"),
    "_discover_server": ("tool_eval_bench.cli.server", "discover_server"),
    "_PressureFill": ("tool_eval_bench.cli.session_setup", "_PressureFill"),
    "_Target": ("tool_eval_bench.cli.session_setup", "_Target"),
    "plan_perf": ("tool_eval_bench.runner.perf_presets", "plan_perf"),
    "_redact_urls": ("tool_eval_bench.utils.urls", "redact_urls"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


def _lazy(name: str) -> Any:
    """Resolve a module attribute, honoring patches written into ``globals()``."""
    if name in globals():
        return globals()[name]
    return __getattr__(name)


def _make_legacy_parser() -> argparse.ArgumentParser:
    from tool_eval_bench.cli.legacy_parser import make_parser

    return make_parser()


def _run_spec_bench_mode(target: _Target) -> bool:
    """Run the speculative-decoding benchmark. Returns True when the CLI is done."""
    args, console = target.args, target.console
    plan = _lazy("_modes").resolve_execution_plan(args)
    if plan.run_spec_bench:
        # Spec-bench reads --pp, --tg, and --depth but ignores --perf-preset:
        # unset values keep the short grid it has always used.
        workload = _lazy("plan_perf")(
            "short",
            pp=args.pp,
            tg=args.tg,
            depths=None if args.depth is None else _lazy("_parse_int_list")(args.depth),
        )
        spec_prompts = [p.strip() for p in args.spec_prompts.split(",") if p.strip()]
        spec_bench_mod = _lazy("_spec_bench_mod")
        custom_prompts = spec_bench_mod.load_spec_prompt_file(args.spec_prompt_file)
        # A file with no explicit selection runs every prompt in it.
        if custom_prompts and not any(label in custom_prompts for label in spec_prompts):
            spec_prompts = spec_prompts + list(custom_prompts)
        spec_samples = spec_bench_mod.run_spec_bench(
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
        if not plan.run_plugins and (plan.skip_tool_eval or not plan.run_perf):
            # The failed row and its run_failed message are already out; as with
            # --perf-only, only the last mode turns a failed cell into exit 1.
            if any(sample.error for sample in spec_samples):
                sys.exit(1)
            return True
    return False


def _run_pressure_sweep_mode(target: _Target) -> bool:
    """Run the context-pressure sweep. Returns True when the CLI is done."""
    args, console = target.args, target.console
    if _lazy("_modes").resolve_execution_plan(args).run_pressure_sweep:
        _lazy("_pressure_mod").run_pressure_sweep(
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
    import asyncio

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
    import asyncio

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
        detail = _lazy("_redact_urls")(str(exc)) if args.redact_url else str(exc)
        target.console.print(f"\n[bold red]Decision monitor error:[/] {_lazy('escape')(detail)}")
        sys.exit(1)


def _run_plugins_mode(target: _Target) -> bool:
    """Run the selected accuracy plugins. Returns True when the CLI is done."""
    args = target.args
    return bool(
        _lazy("_plugin_runners").run_selected_plugins(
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
    )


def _skip_tool_eval_mode(target: _Target) -> bool:
    """``--skip-tool-eval``: stop before the scenarios. Returns True when the CLI is done."""
    args = target.args
    modes = _lazy("_modes")
    plan = modes.resolve_execution_plan(args)
    if not plan.skip_tool_eval:
        return False
    any_benchmark = (
        plan.run_perf
        or plan.perf_only
        or plan.run_spec_bench
        or plan.run_pressure_sweep
        or plan.run_plugins
        or plan.kind
        in {
            modes.InvocationKind.SPEC_LIVE,
            modes.InvocationKind.DECISION_LIVE,
            modes.InvocationKind.DRIFT_LIVE,
            modes.InvocationKind.MATRIX,
        }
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
    from tool_eval_bench.cli.parser import parse_cli_args

    parser, args = parse_cli_args(_make_legacy_parser)
    _lazy("_helpers").load_dotenv_file()

    console = _lazy("Console")()

    if getattr(args, "command", None) == "compare-report":
        _lazy("_compare_report").run_compare_report_command(args, console)
        return

    # --json-file implies --json; _prepare_args records that on the namespace.
    headless = bool(args.json or args.json_file)
    if headless:
        _lazy("headless_usage_errors")(parser)
    with _lazy("json_logging")(headless):
        try:
            _run_cli(args, parser, console)
        except KeyboardInterrupt:
            # The runners handle an interrupt during the scenarios; this covers
            # the setup before them, so --json stderr stays JSON lines.
            if headless:
                _lazy("emit_run_failed")("interrupted")
            else:
                console.print("\n[bold red]Interrupted.[/]")
            sys.exit(1)


def _run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console) -> None:
    arg_validation = _lazy("_arg_validation")
    arg_validation._prepare_args(args, parser, console)

    if getattr(args, "scenarios_from_diff", None):
        from tool_eval_bench.cli.retest_diffs import apply_scenarios_from_diff

        apply_scenarios_from_diff(args, parser, console)

    if _lazy("_local_commands").handle_local_command(args, console):
        return

    if args.json:
        # stdout carries only the result envelope; see cli.headless.
        console = _lazy("HeadlessConsole")()
    arg_validation._validate_explicit_scenarios(args, parser)
    import uuid

    args._session_id = uuid.uuid4().hex
    if args.resume and not args.probe:
        # _plan_resume reads the run again later; checking now keeps a bad
        # target from costing the preflight, warm-up, and any perf sweep.
        resume_mode = _lazy("_resume_mode")
        prev_run, _ = resume_mode._load_resumable(args, console)
        args._session_id = resume_mode._resumed_session_id(prev_run) or args._session_id
    # The RunContext carries the id into each row's metadata. The scope covers
    # a run whose context could not be built, which stores no metadata.
    with _lazy("invocation_session")(args._session_id):
        _run_session(args, parser, console)


def _run_session(
    args: argparse.Namespace, parser: argparse.ArgumentParser, console: Console
) -> None:
    """Run the benchmark modes of one invocation; ``_run_cli`` sets up its session."""
    modes = _lazy("_modes")
    plan = modes.resolve_execution_plan(args)
    kind = plan.kind
    if kind is modes.InvocationKind.LOCAL_COMMAND:
        raise AssertionError(
            f"Local command {plan.local_command!r} must be handled before _run_session"
        )
    session_setup = _lazy("_session_setup")
    endpoint = session_setup._resolve_endpoint(args, parser, console)
    if kind is modes.InvocationKind.PROBE:
        _lazy("_probe_mod").run_probe_mode(args, console, endpoint, parser=parser)
        return
    if kind is modes.InvocationKind.DOCTOR:
        from tool_eval_bench.cli.doctor import run_doctor_command

        run_doctor_command(args, console, endpoint, parser=parser)
        return

    target = session_setup._resolve_target(args, parser, console, endpoint)
    if kind is modes.InvocationKind.SPEC_LIVE:
        _run_spec_live_mode(target)
        return
    if kind is modes.InvocationKind.DECISION_LIVE:
        _run_decision_live_mode(target)
        return
    if kind is modes.InvocationKind.DRIFT_LIVE:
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

    if kind is modes.InvocationKind.MATRIX:
        from tool_eval_bench.cli.matrix import prepare_matrix_wire_cells, run_matrix_sweep

        prepare_matrix_wire_cells(target)
        target = session_setup._ready_target(target, endpoint.probe_headers)
        run_matrix_sweep(target, probe_headers=endpoint.probe_headers)
        return

    target = session_setup._ready_target(target, endpoint.probe_headers)
    pressure: _PressureFill | None = None
    if args.resume and plan.run_scored:
        # Validate resume config before running --perf so a mismatch does not
        # discard completed throughput samples.
        pressure = session_setup._prepare_context_pressure(target)
        _lazy("_resume_mode")._plan_resume(target, pressure)
    perf_mode = _lazy("_perf_mode")
    throughput_samples, finished = perf_mode._run_throughput_mode(target)
    if finished:
        return
    # --perf samples ride in the scored run's report. When no scored run
    # follows, save them on their own now, before a mode that may end the
    # process with sys.exit. A failed cell still exits 1, but only after that
    # mode has had its turn.
    perf_failed_count = 0
    if throughput_samples and not plan.run_scored:
        perf_failed_count = perf_mode._save_throughput(target, throughput_samples)
        throughput_samples = []
    if _run_spec_bench_mode(target) or _run_pressure_sweep_mode(target):
        perf_mode._exit_if_throughput_failed(target, perf_failed_count)
        return

    if pressure is None:
        pressure = session_setup._prepare_context_pressure(target)
    if plan.run_scored:
        # Combined plugin flags (--gsm8k, --mmlu, --mmlu-pro, --ifeval, --needle,
        # --toolscale, --decision-bench) run after the tool-call scenarios, as
        # the CLI help states. Defer a --fail-on-safety exit (2) until any
        # requested plugins finish so they are not skipped.
        safety_exit: SystemExit | None = None
        try:
            _lazy("_scored_runners")._run_scored_mode(target, throughput_samples, pressure)
        except SystemExit as exc:
            if exc.code != 2 or not plan.run_plugins:
                raise
            safety_exit = exc
        _run_plugins_mode(target)
        if safety_exit is not None:
            raise safety_exit
        return

    if _run_plugins_mode(target) or _skip_tool_eval_mode(target):
        perf_mode._exit_if_throughput_failed(target, perf_failed_count)
        return
    _lazy("_scored_runners")._run_scored_mode(target, throughput_samples, pressure)


if __name__ == "__main__":
    main()
