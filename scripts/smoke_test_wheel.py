#!/usr/bin/env python3
"""Smoke-test an installed tool-eval-bench wheel without hardcoded counts or commands."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import as_file, files
from pathlib import Path

from tool_eval_bench.cli.command_registry import COMMAND_REGISTRY
from tool_eval_bench.evals.scenarios import (
    ALL_DISPLAY_DETAILS,
    ALL_SCENARIOS,
    ALL_SCENARIOS_WITH_HARDMODE,
)
from tool_eval_bench.evals.yaml_loader import load_yaml_scenarios
from tool_eval_bench.storage.reports.card._fonts import font_file_names

_FONT_LICENCES = ("Inter-OFL.txt", "JetBrainsMono-OFL.txt", "SOURCES.txt")


def _require(condition: object, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _resolve_cli(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    exe_name = "tool-eval-bench.exe" if sys.platform == "win32" else "tool-eval-bench"
    sibling = Path(sys.executable).parent / exe_name
    if sibling.is_file():
        return sibling
    found = shutil.which("tool-eval-bench")
    if found is not None:
        return Path(found)
    raise SystemExit(f"Could not locate {exe_name} alongside {sys.executable} or on PATH")


def _run_cli(cli: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 -- installed CLI executable path
        [str(cli), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _check_command_help(cli: Path, command: str) -> None:
    proc = _run_cli(cli, command, "--help")
    # Unknown commands can return top-level help with exit code zero.
    expected = f"usage: tool-eval-bench {command} "
    if proc.returncode != 0 or not proc.stdout.startswith(expected):
        detail = (proc.stderr or proc.stdout).strip()[:200]
        raise SystemExit(f"Missing command help for {command!r} (rc={proc.returncode}): {detail}")


def smoke_test_wheel(cli: Path | None = None) -> None:
    """Validate CLI entry points, registered commands, scenarios, and bundled assets."""
    resolved = _resolve_cli(cli)

    version_proc = _run_cli(resolved, "--version")
    _require(
        version_proc.returncode == 0 and version_proc.stdout.strip(),
        f"--version failed (rc={version_proc.returncode}): {version_proc.stderr.strip()}",
    )
    print(version_proc.stdout.strip())

    help_proc = _run_cli(resolved, "--help")
    _require(
        help_proc.returncode == 0 and "usage: tool-eval-bench" in help_proc.stdout,
        f"--help failed (rc={help_proc.returncode}): {help_proc.stderr.strip()}",
    )

    commands = tuple(COMMAND_REGISTRY)
    _require(commands, "COMMAND_REGISTRY is empty")
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda cmd: _check_command_help(resolved, cmd), commands))

    standard_ids = {scenario.id for scenario in ALL_SCENARIOS}
    all_ids = {scenario.id for scenario in ALL_SCENARIOS_WITH_HARDMODE}
    _require(ALL_SCENARIOS, "no standard scenarios loaded")
    _require(len(standard_ids) == len(ALL_SCENARIOS), "duplicate standard scenario IDs")
    _require(len(all_ids) == len(ALL_SCENARIOS_WITH_HARDMODE), "duplicate scenario IDs")
    _require(standard_ids < all_ids, "hardmode scenarios must extend standard scenarios")
    _require(set(ALL_DISPLAY_DETAILS) == all_ids, "ALL_DISPLAY_DETAILS does not match scenario IDs")

    resource = files("tool_eval_bench.evals.yaml_scenarios").joinpath("weather.yaml")
    _require(resource.is_file(), "bundled weather.yaml is missing")
    with as_file(resource) as path:
        yaml_scenarios = load_yaml_scenarios(path.parent)
    _require(
        any(scenario.id == "YAML-01" for scenario in yaml_scenarios),
        "YAML-01 missing from bundled weather.yaml",
    )

    # PNG export loads these fonts by name, and the OFL requires its text to ship with them.
    fonts = files("tool_eval_bench.storage.reports.card").joinpath("fonts")
    declared_fonts = font_file_names()
    _require(declared_fonts, "no bundled card fonts are declared")
    missing = [
        name for name in (*declared_fonts, *_FONT_LICENCES) if not fonts.joinpath(name).is_file()
    ]
    _require(not missing, f"wheel is missing card font files: {missing}")

    print(
        f"wheel smoke test passed: {len(commands)} commands, "
        f"{len(ALL_SCENARIOS)} standard / {len(ALL_SCENARIOS_WITH_HARDMODE)} total scenarios, "
        f"{len(declared_fonts)} card fonts"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, help="Path to installed tool-eval-bench executable")
    args = parser.parse_args(argv)
    smoke_test_wheel(args.cli)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
