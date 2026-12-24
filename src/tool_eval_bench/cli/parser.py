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
    ("layout", "--card-layout", "value"),
    ("output", "--card-output", "value"),
    ("png", "--card-png", "bool"),
    ("terminal", "--card-terminal", "bool"),
    ("vs", "--card-vs", "value"),
    ("vs_run", "--card-vs-run", "list"),
    ("model", "--model", "value"),
    ("output_dir", "--output-dir", "value"),
)
_DRIFT_SHARED_FORWARD_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("k", "--drift-k", "value"),
    ("repeats", "--drift-repeats", "value"),
    ("depths", "--drift-depths", "value"),
    ("strata", "--drift-strata", "value"),
    ("styles", "--drift-styles", "value"),
    ("route", "--drift-route", "value"),
    ("vocab_sha256", "--drift-vocab-sha256", "value"),
)
_DELETE_FORWARD_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("status", "--delete-status", "list"),
    ("before", "--delete-before", "value"),
    ("model", "--model", "value"),
    ("dry_run", "--dry-run", "bool"),
    ("yes", "--yes", "bool"),
)
_MATRIX_FORWARD_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("temperatures", "--matrix-temperatures", "value"),
    ("efforts", "--matrix-efforts", "value"),
    ("cell", "--matrix-cell", "list"),
    ("file", "--matrix-file", "value"),
    ("max_cells", "--matrix-max-cells", "value"),
    ("fail_fast", "--matrix-fail-fast", "bool"),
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
            "default": None,
            "help": "Card layout; defaults to portrait, or landscape with --vs",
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
        ("--terminal",),
        {
            "action": "store_true",
            "help": "Render a zero-dependency Unicode card directly to the terminal",
        },
    ),
    (
        ("--vs",),
        {
            "metavar": "SESSION",
            "help": "Compare against another stored session id or prefix on an A/B shootout card",
        },
    ),
    (
        ("--vs-run",),
        {
            "action": "append",
            "metavar": "RUN_ID",
            "help": "Compare against explicit stored run id(s) on an A/B shootout card (repeatable)",
        },
    ),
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
    if not destinations:
        return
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
    spec = COMMAND_REGISTRY[command]
    parser = argparse.ArgumentParser(
        prog=f"tool-eval-bench {command}",
        description=spec.description,
        allow_abbrev=(command != "matrix"),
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
        from tool_eval_bench.cli.legacy_parser import RUN_STATUSES, iso_date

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
    elif command == "probe":
        _add_option_defs(
            parser,
            (
                (
                    ("--quick",),
                    {
                        "action": "store_true",
                        "help": "Run reachability and quick cache/latency checks",
                    },
                ),
                (
                    ("--full",),
                    {
                        "action": "store_true",
                        "help": "Run reachability, tool-call, chat-template, and cache/latency checks",
                    },
                ),
            ),
        )
    elif command == "doctor":
        _add_option_defs(
            parser,
            (
                (
                    ("--quick",),
                    {
                        "action": "store_true",
                        "help": "Run probes quickly and skip the 12-scenario canary",
                    },
                ),
            ),
        )
    elif command == "drift":
        parser = _drift_help_parser(submode=None, include_legacy_options=False)
    elif command == "matrix":
        from tool_eval_bench.cli.legacy_parser import _positive_int
        from tool_eval_bench.domain.matrix import DEFAULT_MAX_MATRIX_CELLS

        _add_option_defs(
            parser,
            (
                (
                    ("--temperatures",),
                    {
                        "metavar": "LIST",
                        "help": "Comma-separated temperatures (e.g. 0.0,0.3,0.7,1.0)",
                    },
                ),
                (
                    ("--efforts",),
                    {
                        "metavar": "LIST",
                        "help": "Comma-separated reasoning effort levels (e.g. off,low,high)",
                    },
                ),
                (
                    ("--cell",),
                    {
                        "action": "append",
                        "metavar": "SPEC",
                        "help": "Explicit or linked cell spec (repeatable, e.g. 'effort=high,max_tokens=24576,timeout=240')",
                    },
                ),
                (
                    ("--file",),
                    {
                        "metavar": "PATH",
                        "help": "YAML or JSON matrix specification file (defaults, axes, cells)",
                    },
                ),
                (
                    ("--max-cells",),
                    {
                        "type": _positive_int,
                        "default": None,
                        "metavar": "N",
                        "help": f"Maximum expanded cells allowed (default: {DEFAULT_MAX_MATRIX_CELLS})",
                    },
                ),
                (
                    ("--fail-fast",),
                    {
                        "action": "store_true",
                        "help": "Stop the matrix sweep after the first rejected or errored cell",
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
        epilog=(
            "Quickstart:\n"
            "  tool-eval-bench doctor --model MODEL\n"
            "  tool-eval-bench COMMAND --help    Show options for a subcommand\n"
            "  tool-eval-bench --help-all        Show all flags including legacy flat options"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    for spec in COMMAND_SPECS:
        subparsers.add_parser(spec.name, help=spec.description, add_help=False)
    return parser


def _drift_help_parser(
    *, submode: str | None = None, include_legacy_options: bool = True
) -> argparse.ArgumentParser:
    """Build focused help/translation parser for ``drift`` and its submodes."""
    from tool_eval_bench.cli.legacy_parser import _positive_int

    spec = COMMAND_REGISTRY["drift"]
    if submode == "capture":
        parser = argparse.ArgumentParser(
            prog="tool-eval-bench drift capture",
            description="Capture a compressed reference KL drift pack (.kl.json.gz)",
        )
    elif submode == "diff":
        parser = argparse.ArgumentParser(
            prog="tool-eval-bench drift diff",
            description="Compare two saved KL drift packs offline without contacting a server",
        )
        parser.add_argument("ref", metavar="REF", help="Reference KL drift pack (.kl.json.gz)")
        parser.add_argument("cand", metavar="CAND", help="Candidate KL drift pack (.kl.json.gz)")
        parser.add_argument("--json", action="store_true", help="Emit JSON output")
        parser.add_argument("--json-file", metavar="PATH", help="Write JSON output to PATH")
        return parser
    else:
        parser = argparse.ArgumentParser(
            prog="tool-eval-bench drift",
            description=spec.description,
            epilog=(
                "Submodes:\n"
                "  tool-eval-bench drift capture -o ref.kl.json.gz [options]\n"
                "  tool-eval-bench drift --baseline ref.kl.json.gz [options]\n"
                "  tool-eval-bench drift diff ref.kl.json.gz cand.kl.json.gz [--json]"
            ),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument(
            "--baseline",
            "--ref",
            dest="ref",
            metavar="PATH",
            help="Saved reference KL drift pack (.kl.json.gz) to compare against live server",
        )
    _add_option_defs(
        parser,
        (
            (
                ("-o", "--output"),
                {
                    "metavar": "PATH",
                    "help": (
                        "Output KL drift pack path (.kl.json.gz)"
                        if submode == "capture"
                        else "Optional path to save captured candidate KL drift pack"
                    ),
                },
            ),
            (
                ("--k",),
                {
                    "type": _positive_int,
                    "metavar": "K",
                    "help": "Top-K logprobs per probe position (default: 20)",
                },
            ),
            (
                ("--repeats",),
                {
                    "type": _positive_int,
                    "metavar": "N",
                    "help": "Repeat captures per probe for repeatability baseline (default: 1)",
                },
            ),
            (
                ("--depths",),
                {
                    "metavar": "LIST",
                    "help": "Comma-separated context depths for capture (default: 0)",
                },
            ),
            (
                ("--strata",),
                {"metavar": "LIST", "help": "Comma-separated probe strata filter"},
            ),
            (
                ("--styles",),
                {"metavar": "LIST", "help": "Comma-separated template styles filter"},
            ),
            (
                ("--route",),
                {
                    "choices": (
                        "auto",
                        "openai_completions",
                        "llamacpp_native",
                        "openai_chat_turn_start",
                    ),
                    "help": "Force logprob route instead of auto-detecting",
                },
            ),
            (
                ("--vocab-sha256",),
                {"metavar": "SHA256", "help": "Override expected vocabulary SHA-256 fingerprint"},
            ),
        ),
    )
    if include_legacy_options:
        _copy_legacy_options(parser, spec.help_dests)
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
        "--card-scale",
        str(args.scale),
        *_forward_flags(args, _CARD_FORWARD_FLAGS),
    ]


def _probe_argv(argv: list[str]) -> list[str]:
    args, remainder = _command_help("probe", include_legacy_options=False).parse_known_args(argv)
    out = ["--probe"]
    if args.quick:
        out.append("--probe-quick")
    if args.full:
        out.append("--probe-full")
    return [*out, *remainder]


def _doctor_argv(argv: list[str]) -> list[str]:
    args, remainder = _command_help("doctor", include_legacy_options=False).parse_known_args(argv)
    out = ["--doctor"]
    if args.quick:
        out.append("--doctor-quick")
    return [*out, *remainder]


def _drift_argv(argv: list[str]) -> list[str]:
    if argv and argv[0] == "capture":
        parser = _drift_help_parser(submode="capture", include_legacy_options=False)
        args, remainder = parser.parse_known_args(argv[1:])
        out = ["--drift-capture"]
        if args.output:
            out.append(f"--drift-out={args.output}")
        return [*out, *_forward_flags(args, _DRIFT_SHARED_FORWARD_FLAGS), *remainder]
    if argv and argv[0] == "diff":
        parser = _drift_help_parser(submode="diff", include_legacy_options=False)
        args = parser.parse_args(argv[1:])
        out = ["--drift-diff", args.ref, args.cand]
        if args.json:
            out.append("--json")
        if args.json_file:
            out.append(f"--json-file={args.json_file}")
        return out
    parser = _drift_help_parser(submode=None, include_legacy_options=False)
    args, remainder = parser.parse_known_args(argv)
    if not args.ref:
        parser.error("expected `capture`, `diff REF CAND`, or `--baseline PATH`")
    out = ["--drift", f"--drift-ref={args.ref}"]
    if args.output:
        out.append(f"--drift-cand-out={args.output}")
    return [*out, *_forward_flags(args, _DRIFT_SHARED_FORWARD_FLAGS), *remainder]


def _delete_argv(argv: list[str]) -> list[str]:
    args = _command_help("delete").parse_args(argv)
    if any(rid.startswith("-") for rid in args.run_ids):
        base = [f"--delete={rid}" for rid in args.run_ids]
    else:
        base = ["--delete", *args.run_ids]
    return [*base, *_forward_flags(args, _DELETE_FORWARD_FLAGS)]


def _matrix_argv(argv: list[str]) -> list[str]:
    parser = _command_help("matrix", include_legacy_options=False)
    args, remainder = parser.parse_known_args(argv)
    translated = _forward_flags(args, _MATRIX_FORWARD_FLAGS)
    has_spec = bool(
        args.temperatures is not None
        or args.efforts is not None
        or args.cell
        or args.file is not None
        or _has_flag(
            remainder,
            "--matrix-temperatures",
            "--matrix-efforts",
            "--matrix-cell",
            "--matrix-file",
        )
    )
    if not has_spec:
        parser.error("matrix requires at least one of --temperatures, --efforts, --cell, or --file")
    return [*translated, *remainder]


def translate_argv(argv: Sequence[str]) -> list[str]:
    """Translate a subcommand invocation into legacy flat-parser arguments."""
    values = list(argv)
    if not values or values[0] not in KNOWN_COMMANDS:
        return values
    command, rest = values[0], values[1:]
    if command == "drift":
        if any(value in {"-h", "--help"} for value in rest):
            submode = rest[0] if rest and rest[0] in {"capture", "diff"} else None
            _drift_help_parser(submode=submode).parse_args(["--help"])
        return _drift_argv(rest)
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
        "probe": _probe_argv,
        "doctor": _doctor_argv,
        "matrix": _matrix_argv,
    }
    if (handler := handlers.get(spec.translation)) is not None:
        return handler(rest)
    raise AssertionError(f"Unhandled command: {command}")


def _pre_dashdash(argv: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for token in argv:
        if token == "--":
            break
        tokens.append(token)
    return tokens


def _has_flag(argv: Sequence[str], *names: str) -> bool:
    prefixes = tuple(f"{name}=" for name in names)
    name_set = set(names)
    return any(tok in name_set or tok.startswith(prefixes) for tok in _pre_dashdash(argv))


def _has_explicit_trials_flag(argv: Sequence[str]) -> bool:
    return _has_flag(argv, "--trials")


def parse_cli_args(
    legacy_parser_factory: Callable[[], argparse.ArgumentParser],
    argv: Sequence[str] | None = None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse new or legacy arguments into the legacy runtime namespace."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    pre_dash = _pre_dashdash(raw_argv)
    if not raw_argv or raw_argv[0] not in KNOWN_COMMANDS:
        if "--help-all" in pre_dash:
            rewritten = [
                "--help" if (idx < len(pre_dash) and tok == "--help-all") else tok
                for idx, tok in enumerate(raw_argv)
            ]
            parser = legacy_parser_factory()
            parser.parse_args(rewritten)
        elif "-h" in pre_dash or "--help" in pre_dash:
            sys.stdout.write(make_parser().format_help())
            sys.stdout.flush()
            raise SystemExit(0)
        elif raw_argv == ["--version"]:
            from tool_eval_bench import __version__

            sys.stdout.write(f"tool-eval-bench {__version__}\n")
            sys.stdout.flush()
            raise SystemExit(0)
    translated = translate_argv(raw_argv)
    parser = legacy_parser_factory()
    args = parser.parse_args(translated)
    if getattr(args, "retest_diffs", False) and not _has_explicit_trials_flag(raw_argv):
        args.trials = 5
    args.card_layout_explicit = _has_flag(raw_argv, "--layout", "--card-layout")
    args.parallel_explicit = _has_flag(raw_argv, "--parallel")
    args.temperature_explicit = _has_flag(raw_argv, "--temperature")
    return parser, args
