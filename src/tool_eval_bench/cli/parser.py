"""Subcommand parsing with permanent legacy CLI compatibility.

Translates the discoverable subcommand surface into the mature flat-parser
namespace so new and legacy invocations share identical validation and dispatch.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any

from tool_eval_bench.cli.command_registry import (
    COMMAND_REGISTRY,
    COMMAND_SPECS,
    KNOWN_COMMANDS,
    PLUGIN_FLAG_STEMS,
)

# (name, allowed_benchmarks, type_or_bool, metavar, rejection_overrides)
_PLUGIN_OPTION_SPECS: tuple[tuple[str, tuple[str, ...], Any, str | None, dict[str, str]], ...] = (
    (
        "shots",
        ("gsm8k", "mmlu", "mmlu-pro"),
        int,
        "N",
        {
            "ifeval": "--shots is not supported by the IFEval plugin",
            "needle": "--shots is not supported by the needle plugin",
            "decision": "--shots is not supported by the decision plugin",
            "toolscale": "--shots is not supported by the toolscale plugin",
        },
    ),
    (
        "limit",
        ("gsm8k", "mmlu", "mmlu-pro", "ifeval", "toolscale"),
        int,
        "N",
        {
            "needle": "--limit is not supported by the needle plugin; use --lengths/--depths",
            "decision": "--limit is not supported by the decision plugin",
        },
    ),
    ("shuffle", ("gsm8k",), bool, None, {"*": "--shuffle is only supported by the GSM8K plugin"}),
    (
        "subjects",
        ("mmlu", "mmlu-pro"),
        None,
        "LIST",
        {"*": "--subjects is only supported by the MMLU and MMLU-Pro plugins"},
    ),
    (
        "dataset",
        ("mmlu-pro",),
        None,
        "VARIANT",
        {"*": "--dataset is only supported by the mmlu-pro plugin"},
    ),
    ("depths", ("needle",), int, "N", {}),
    ("lengths", ("needle",), int, "N", {}),
    ("counts", ("toolscale",), None, "LIST", {}),
    ("similarity", ("toolscale",), None, "LIST", {}),
    ("cues", ("toolscale",), None, "LIST", {}),
    ("fillers", ("toolscale",), None, "LIST", {}),
    ("descriptions", ("toolscale",), None, "LIST", {}),
    ("catalog", ("toolscale",), None, "PATH", {}),
)

# Forward specs: (attr, legacy_flag, kind) where kind is "value" | "list" | "bool".
_COMPARE_RETEST_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("trials", "--trials", "value"),
    ("base_url", "--base-url", "value"),
    ("base_url_a", "--base-url-a", "value"),
    ("base_url_b", "--base-url-b", "value"),
    ("api_key", "--api-key", "value"),
    ("api_key_a", "--api-key-a", "value"),
    ("api_key_b", "--api-key-b", "value"),
    ("backend", "--backend", "value"),
    ("scenario_pack", "--scenario-pack", "list"),
    ("output_dir", "--output-dir", "value"),
    ("redact_url", "--redact-url", "bool"),
)
_CARD_FORWARD_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("run", "--card-run", "list"),
    ("hardware", "--card-hardware", "value"),
    ("output", "--card-output", "value"),
    ("png", "--card-png", "bool"),
    ("model", "--model", "value"),
    ("output_dir", "--output-dir", "value"),
)
_DELETE_FORWARD_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("status", "--delete-status", "list"),
    ("before", "--delete-before", "value"),
    ("model", "--model", "value"),
    ("dry_run", "--dry-run", "bool"),
    ("yes", "--yes", "bool"),
)

# Compact option row: (flags, kwargs_dict)
_COMPARE_OPTION_DEFS: tuple[tuple[tuple[str, ...], dict[str, Any]], ...] = (
    (("--report",), {"action": "store_true", "help": "Compare two Markdown reports"}),
    (
        ("--retest-diffs",),
        {
            "action": "store_true",
            "help": "Re-run discordant scenarios on both runs across multiple trials",
        },
    ),
    (("-o", "--output"), {"help": "Required with --report"}),
    (("--kind",), {"choices": ("auto", "summary", "tool-eval"), "default": "auto"}),
    (
        ("--trials",),
        {
            "type": int,
            "default": None,
            "metavar": "N",
            "help": "Trials per side for --retest-diffs (default: 5)",
        },
    ),
    (
        ("--base-url",),
        {"default": None, "metavar": "URL", "help": "Shared server base URL for --retest-diffs"},
    ),
    (
        ("--base-url-a",),
        {"default": None, "metavar": "URL", "help": "Baseline Run A server URL for --retest-diffs"},
    ),
    (
        ("--base-url-b",),
        {
            "default": None,
            "metavar": "URL",
            "help": "Candidate Run B server URL for --retest-diffs",
        },
    ),
    (
        ("--api-key",),
        {"default": None, "metavar": "KEY", "help": "Shared API key for --retest-diffs"},
    ),
    (
        ("--api-key-a",),
        {"default": None, "metavar": "KEY", "help": "Baseline Run A API key for --retest-diffs"},
    ),
    (
        ("--api-key-b",),
        {"default": None, "metavar": "KEY", "help": "Candidate Run B API key for --retest-diffs"},
    ),
    (
        ("--backend",),
        {
            "default": None,
            "metavar": "BACKEND",
            "help": "Override backend label for both --retest-diffs runs",
        },
    ),
    (
        ("--scenario-pack",),
        {
            "action": "append",
            "metavar": "DIR",
            "help": "Held-out YAML scenario pack directory for --retest-diffs (repeatable)",
        },
    ),
    (
        ("--output-dir",),
        {
            "default": None,
            "metavar": "DIR",
            "help": "Directory for --retest-diffs Markdown reports (default: ./runs/)",
        },
    ),
    (
        ("--redact-url",),
        {
            "action": "store_true",
            "help": "Mask server URLs in console output during --retest-diffs",
        },
    ),
)

_CARD_OPTION_DEFS: tuple[tuple[tuple[str, ...], dict[str, Any]], ...] = (
    (
        ("--run",),
        {
            "action": "append",
            "metavar": "RUN_ID",
            "help": "Use this stored run instead of a session (repeatable); works for runs stored before sessions existed",
        },
    ),
    (
        ("--hardware",),
        {"metavar": "TEXT", "help": "Hardware line for the card, e.g. 'RTX 5090 32GB'"},
    ),
    (
        ("--layout",),
        {
            "choices": ("portrait", "landscape"),
            "default": "portrait",
            "help": "Card layout; landscape suits a link preview (default: portrait)",
        },
    ),
    (
        ("-o", "--output"),
        {
            "metavar": "PATH",
            "help": "Card path or directory; a .png path also writes PNG (default: <output-dir>/cards/<model>-<YYYYMMDD-HHMM>-<fingerprint>.svg)",
        },
    ),
    (("--png",), {"action": "store_true", "help": "Also write PNG (needs tool-eval-bench[card])"}),
    (
        ("--scale",),
        {
            "type": float,
            "default": 2.0,
            "metavar": "N",
            "help": "PNG scale, 0.25 to 8 (default: 2)",
        },
    ),
    (
        ("--model",),
        {"metavar": "MODEL", "help": "With the default session, use this model's latest one"},
    ),
    (
        ("--output-dir",),
        {"metavar": "DIR", "help": "Root for the default card path (default: ./runs/)"},
    ),
)


def _forward_flags(args: argparse.Namespace, spec_map: Sequence[tuple[str, str, str]]) -> list[str]:
    """Translate parsed subcommand flags into legacy ``--flag[=value]`` tokens."""
    out: list[str] = []
    for attr, flag, kind in spec_map:
        value = getattr(args, attr)
        if kind == "bool":
            if value:
                out.append(flag)
        elif kind == "list":
            out.extend(f"{flag}={item}" for item in (value or ()))
        elif value is not None:
            out.append(f"{flag}={value}")
    return out


def _add_option_defs(
    parser: argparse.ArgumentParser, defs: Sequence[tuple[tuple[str, ...], dict[str, Any]]]
) -> None:
    for flags, kwargs in defs:
        parser.add_argument(*flags, **kwargs)


def _flag_action(source: argparse.Action) -> str | None:
    """Return ``store_true``/``store_false`` for a boolean flag, else ``None`` (via public ``Action.const``)."""
    if source.nargs != 0 or not isinstance(source.const, bool):
        return None
    return "store_true" if source.const else "store_false"


def _copy_legacy_options(parser: argparse.ArgumentParser, destinations: tuple[str, ...]) -> None:
    """Copy selected options from the canonical flat parser into focused help."""
    from tool_eval_bench.cli.legacy_parser import make_parser as make_legacy_parser

    wanted = set(destinations)
    for source in make_legacy_parser()._actions:
        if source.dest not in wanted or not source.option_strings:
            continue
        kwargs: dict[str, Any] = {
            "dest": source.dest,
            "default": source.default,
            "help": source.help,
            "required": source.required,
        }
        if (flag_action := _flag_action(source)) is not None:
            kwargs["action"] = flag_action
        else:
            kwargs.update(
                {"type": source.type, "choices": source.choices, "metavar": source.metavar}
            )
            if source.nargs is not None:
                kwargs["nargs"] = source.nargs
            if source.const is not None:
                kwargs["const"] = source.const
        parser.add_argument(*source.option_strings, **kwargs)


def _command_help(command: str, *, include_legacy_options: bool = True) -> argparse.ArgumentParser:
    """Return a focused help parser for *command*."""
    from tool_eval_bench.cli.legacy_parser import RUN_STATUSES, iso_date

    spec = COMMAND_REGISTRY[command]
    parser = argparse.ArgumentParser(
        prog=f"tool-eval-bench {command}", description=spec.description
    )
    if command == "plugin":
        parser.add_argument("benchmark", choices=spec.choices)
        _add_plugin_options(parser)
    elif command == "compare":
        parser.add_argument("left", help="Run ID, or Markdown report with --report")
        parser.add_argument("right", help="Run ID, or Markdown report with --report")
        _add_option_defs(parser, _COMPARE_OPTION_DEFS)
    elif command == "export":
        parser.add_argument("--format", choices=("csv", "json"), default="json")
        parser.add_argument("-o", "--output")
    elif command == "resume":
        parser.add_argument("run_id")
    elif command == "card":
        parser.add_argument(
            "session",
            nargs="?",
            default="latest",
            help="Session id or a unique prefix of at least 6 characters (default: latest)",
        )
        _add_option_defs(parser, _CARD_OPTION_DEFS)
    elif command == "delete":
        parser.add_argument("run_ids", nargs="*", metavar="RUN_ID", help="Runs to delete")
        _add_option_defs(
            parser,
            (
                (
                    ("--status",),
                    {
                        "action": "append",
                        "choices": RUN_STATUSES,
                        "metavar": "STATUS",
                        "help": f"Delete runs with this status (repeatable): {', '.join(RUN_STATUSES)}",
                    },
                ),
                (
                    ("--before",),
                    {
                        "type": iso_date,
                        "metavar": "DATE",
                        "help": "Delete runs stored before this UTC date (YYYY-MM-DD)",
                    },
                ),
                (("--model",), {"metavar": "MODEL", "help": "Delete only this model's runs"}),
                (
                    ("--dry-run",),
                    {
                        "action": "store_true",
                        "help": "List the runs that would be deleted and stop",
                    },
                ),
                (
                    ("-y", "--yes"),
                    {
                        "action": "store_true",
                        "help": "Do not ask for confirmation; required when stdin is not a terminal",
                    },
                ),
            ),
        )
    elif command == "compare-report":
        parser.add_argument("report_a", help="First Markdown report")
        parser.add_argument("report_b", help="Second Markdown report")
        parser.add_argument("-o", "--output", required=True, help="Output HTML path")
        parser.add_argument("--kind", choices=("auto", "summary", "tool-eval"), default="auto")
    if include_legacy_options:
        _copy_legacy_options(parser, spec.help_dests)
    return parser


def make_parser() -> argparse.ArgumentParser:
    """Build the discoverable top-level subcommand parser."""
    parser = argparse.ArgumentParser(
        prog="tool-eval-bench",
        description="Evaluate OpenAI-compatible models with tool and accuracy benchmarks",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    for spec in COMMAND_SPECS:
        subparsers.add_parser(spec.name, help=spec.description, add_help=False)
    return parser


def _add_plugin_options(parser: argparse.ArgumentParser) -> None:
    """The ``plugin`` subcommand's own options, translated by :func:`_plugin_argv`."""
    for name, _allowed, typ, metavar, _err in _PLUGIN_OPTION_SPECS:
        if typ is bool:
            parser.add_argument(f"--{name}", action="store_true")
        elif typ is not None:
            parser.add_argument(f"--{name}", type=typ, metavar=metavar)
        else:
            parser.add_argument(f"--{name}", metavar=metavar)


class _Token(str):
    """A distinct ``str`` object, so the token argparse picks can be found by identity."""


def _take_positional(
    argv: list[str], command: str, dest: str, *, plugin_options: bool = False
) -> tuple[str | None, list[str]]:
    """Split the token argparse assigns to positional *dest* out of *argv*."""
    from tool_eval_bench.cli.legacy_parser import make_parser as make_legacy_parser

    locator = argparse.ArgumentParser(prog=f"tool-eval-bench {command}", add_help=False)
    for source in make_legacy_parser()._actions:
        if not source.option_strings:
            continue
        if source.nargs == 0:
            locator.add_argument(*source.option_strings, dest=source.dest, action="store_true")
        else:
            locator.add_argument(*source.option_strings, dest=source.dest, nargs=source.nargs)
    if plugin_options:
        _add_plugin_options(locator)
    locator.add_argument(dest, nargs="?")
    tokens = [_Token(value) for value in argv]
    namespace, _ = locator.parse_known_args(tokens)
    value = getattr(namespace, dest)
    for index, token in enumerate(tokens):
        if token is value:
            start = index - 1 if index > 0 and argv[index - 1] == "--" else index
            return argv[index], argv[:start] + argv[index + 1 :]
    return None, argv


def _plugin_argv(argv: list[str]) -> list[str]:
    parser = _command_help("plugin", include_legacy_options=False)
    benchmark, rest = _take_positional(argv, "plugin", "benchmark", plugin_options=True)
    if benchmark is None:
        parser.error("the following arguments are required: benchmark")
    args, remainder = parser.parse_known_args([benchmark, *rest])
    prefix = "--" + PLUGIN_FLAG_STEMS[args.benchmark].replace("_", "-")
    translated = [f"{prefix}-only"]
    for name, allowed, typ, _metavar, overrides in _PLUGIN_OPTION_SPECS:
        value = getattr(args, name)
        if not (bool(value) if typ is bool else value is not None):
            continue
        if args.benchmark not in allowed:
            parser.error(
                overrides.get(args.benchmark)
                or overrides.get("*")
                or f"--{name} is only supported by the {allowed[0]} plugin"
            )
        translated.extend([f"{prefix}-{name}"] if typ is bool else [f"{prefix}-{name}", str(value)])
    return translated + remainder


def _compare_argv(argv: list[str]) -> list[str]:
    parser = _command_help("compare")
    args = parser.parse_args(argv)
    if args.report and args.retest_diffs:
        parser.error("--retest-diffs cannot be combined with --report")
    if not args.retest_diffs:
        for attr, flag, kind in _COMPARE_RETEST_FLAGS:
            val = getattr(args, attr)
            if val if kind == "bool" else val is not None:
                parser.error(f"{flag} requires --retest-diffs")
    if not args.report:
        if args.output:
            parser.error("--output requires --report")
        if args.kind != "auto":
            parser.error("--kind requires --report")
        if not args.retest_diffs:
            return ["--compare", args.left, args.right]
        trials = 5 if args.trials is None else args.trials
        return [
            "--compare",
            args.left,
            args.right,
            "--retest-diffs",
            f"--trials={trials}",
            *_forward_flags(args, _COMPARE_RETEST_FLAGS[1:]),
        ]
    if not args.output:
        parser.error("--output is required with --report")
    return ["compare-report", args.left, args.right, "--output", args.output, "--kind", args.kind]


def _export_argv(argv: list[str]) -> list[str]:
    args = _command_help("export").parse_args(argv)
    out = ["--export", args.format]
    if args.output:
        out.extend(("--export-output", args.output))
    return out


def _card_argv(argv: list[str]) -> list[str]:
    args = _command_help("card").parse_args(argv)
    return [
        f"--card={args.session}",
        "--card-layout",
        args.layout,
        "--card-scale",
        str(args.scale),
        *_forward_flags(args, _CARD_FORWARD_FLAGS),
    ]


def _delete_argv(argv: list[str]) -> list[str]:
    args = _command_help("delete").parse_args(argv)
    if any(rid.startswith("-") for rid in args.run_ids):
        base = [f"--delete={rid}" for rid in args.run_ids]
    else:
        base = ["--delete", *args.run_ids]
    return [*base, *_forward_flags(args, _DELETE_FORWARD_FLAGS)]


def translate_argv(argv: Sequence[str]) -> list[str]:
    """Translate a subcommand invocation into legacy flat-parser arguments."""
    values = list(argv)
    if not values or values[0] not in KNOWN_COMMANDS:
        return values
    command, rest = values[0], values[1:]
    if any(value in {"-h", "--help"} for value in rest):
        _command_help(command).parse_args(["--help"])
    spec = COMMAND_REGISTRY[command]
    if spec.translation == "passthrough":
        return rest
    if spec.translation == "prefix":
        return [*spec.legacy_prefix, *rest]
    if spec.translation == "alias":
        return values
    if spec.translation == "resume":
        run_id, remaining = _take_positional(rest, "resume", "run_id")
        if run_id is None:
            _command_help("resume").error("the following arguments are required: run_id")
        return [f"--resume={run_id}", *remaining]
    handlers = {
        "plugin": _plugin_argv,
        "compare": _compare_argv,
        "export": _export_argv,
        "card": _card_argv,
        "delete": _delete_argv,
    }
    if (handler := handlers.get(spec.translation)) is not None:
        return handler(rest)
    raise AssertionError(f"Unhandled command: {command}")


def _has_explicit_trials_flag(argv: Sequence[str]) -> bool:
    for token in argv:
        if token == "--":
            break
        if token == "--trials" or token.startswith("--trials="):
            return True
    return False


def parse_cli_args(
    legacy_parser_factory: Callable[[], argparse.ArgumentParser],
    argv: Sequence[str] | None = None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse new or legacy arguments into the legacy runtime namespace."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = legacy_parser_factory()
    args = parser.parse_args(translate_argv(raw_argv))
    if getattr(args, "retest_diffs", False) and not _has_explicit_trials_flag(raw_argv):
        args.trials = 5
    return parser, args
