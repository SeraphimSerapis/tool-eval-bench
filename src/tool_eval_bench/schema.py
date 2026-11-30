"""Machine-readable argument schema for tool-eval-bench.

Consumed by external integrators (e.g. sparkrun recipe validation) to
validate ``benchmark.args`` without running the CLI.

Usage::

    from tool_eval_bench.api import ARGS_SCHEMA
    # or
    from tool_eval_bench.schema import ARGS_SCHEMA

The schema is a list of dicts, one per argument, with type, default,
choices, and description.  An argument whose value is optional also has
``const``, the value the bare flag takes.  This is NOT JSON Schema — it's a lightweight
format optimized for recipe validation and CLI introspection.

Every *public* parser argument (i.e. not decorated with
``help=argparse.SUPPRESS``) MUST appear here.  The drift-detection test
``tests/test_api.py::TestArgsSchema::test_all_parser_args_in_schema_or_hidden``
enforces this automatically — add new flags to ``cli/legacy_parser.py``.

Parser-internal destinations are listed in ``cli/bench._HIDDEN_ARGS`` and are
excluded from this schema.
"""

from __future__ import annotations

from typing import Any

from tool_eval_bench.cli.command_registry import commands_schema
from tool_eval_bench.cli.legacy_parser import build_args_schema

# Argument schema version — bump when adding/removing/renaming args.
SCHEMA_VERSION = "13"

COMMANDS_SCHEMA: dict[str, dict[str, Any]] = commands_schema()

ARGS_SCHEMA: list[dict[str, Any]] = build_args_schema()


def get_schema() -> dict[str, Any]:
    """Return the full args schema with version metadata."""
    return {
        "schema_version": SCHEMA_VERSION,
        "args": ARGS_SCHEMA,
        "commands": COMMANDS_SCHEMA,
    }
