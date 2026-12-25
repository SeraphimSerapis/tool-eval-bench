"""Withhold held-out scenario content from machine-readable output.

The Markdown report already withholds titles, summaries, and traces for
scenarios loaded from a ``--scenario-pack``. ``--json``, ``--json-file``, and
the JSONL progress events on stderr apply the same rule unless the user passes
``--include-held-out``, because JSON output is what CI pipelines upload and
publishing a held-out trace burns the scenario. Full results stay in SQLite.

Result fields are kept by allowlist, so a field added to ``ScenarioResult``
later is withheld by default instead of leaking until someone notices.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable

from tool_eval_bench.cli.commands import resolve_pack_scenarios
from tool_eval_bench.domain.redaction import (
    HELD_OUT as HELD_OUT,
)
from tool_eval_bench.domain.redaction import (
    redact_held_out_warnings,
)
from tool_eval_bench.domain.redaction import (
    redact_result as redact_result,
)
from tool_eval_bench.domain.redaction import (
    redact_run as redact_run,
)


def held_out_ids(args: argparse.Namespace) -> frozenset[str]:
    """IDs whose content JSON output must withhold; empty with ``--include-held-out``."""
    if getattr(args, "include_held_out", False):
        return frozenset()
    resumed = getattr(args, "_resume_scenarios", None) or ()
    return frozenset(scenario.id for scenario in resolve_pack_scenarios(args)) | frozenset(
        scenario.id for scenario in resumed if getattr(scenario, "held_out", False)
    )


def redact_warnings(warnings: Iterable[str], ids: frozenset[str]) -> list[str]:
    """Replace held-out warning text and redact URLs in remaining warnings."""
    return redact_held_out_warnings(warnings, ids)
