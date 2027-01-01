#!/usr/bin/env python3
"""Smoke-test an installed tool-eval-bench distribution without hardcoded counts or commands."""

from __future__ import annotations

import argparse
import ast
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import as_file, files
from pathlib import Path

from tool_eval_bench.cli.command_registry import COMMAND_REGISTRY
from tool_eval_bench.evals.locales import SUPPORTED_LOCALES, load_pack
from tool_eval_bench.evals.scenarios import (
    ALL_DISPLAY_DETAILS,
    ALL_SCENARIOS,
    ALL_SCENARIOS_WITH_HARDMODE,
)
from tool_eval_bench.evals.yaml_loader import load_yaml_scenarios
from tool_eval_bench.plugins.decision.typed_decisions import dataset_info, load_cases
from tool_eval_bench.plugins.toolscale.catalog import (
    BUILTIN_CATALOG_VERSION,
    load_builtin_catalog,
)
from tool_eval_bench.storage.reports.card._fonts import font_file_names

_BUNDLED_YAML_FILES = ("chained_lookup.yaml", "no_tool_needed.yaml", "weather.yaml")
_BUNDLED_YAML_IDS = frozenset({"YAML-01", "YAML-02", "YAML-03"})
_DECISION_VENDOR_FILES = ("LICENSE", "NOTICE", "manifest.json", "test.jsonl.gz")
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
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop("FORCE_COLOR", None)
    return subprocess.run(  # noqa: S603 -- installed CLI executable path
        [str(cli), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def _check_command_help(cli: Path, command: str) -> None:
    proc = _run_cli(cli, command, "--help")
    # Unknown commands can return top-level help with exit code zero.
    expected = f"usage: tool-eval-bench {command} "
    if proc.returncode != 0 or not proc.stdout.startswith(expected):
        detail = (proc.stderr or proc.stdout).strip()[:200]
        raise SystemExit(f"Missing command help for {command!r} (rc={proc.returncode}): {detail}")


def _declared_web_static_assets() -> tuple[str, ...]:
    """Read ``_STATIC_MIME_TYPES`` keys from ``web/app.py`` without importing optional ``[web]``."""
    app_resource = files("tool_eval_bench.web").joinpath("app.py")
    _require(app_resource.is_file(), "bundled web/app.py is missing")
    tree = ast.parse(
        app_resource.read_text(encoding="utf-8"), filename="tool_eval_bench/web/app.py"
    )
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "_STATIC_MIME_TYPES" for t in node.targets):
                value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "_STATIC_MIME_TYPES":
                value = node.value
        if value is None:
            continue
        parsed = ast.literal_eval(value)
        _require(
            isinstance(parsed, dict)
            and bool(parsed)
            and all(isinstance(k, str) and bool(k) for k in parsed),
            "_STATIC_MIME_TYPES in web/app.py must be a non-empty string mapping",
        )
        return tuple(sorted(parsed))
    raise SystemExit("Could not locate _STATIC_MIME_TYPES in bundled web/app.py")


def _check_bundled_assets() -> dict[str, int]:
    """Verify all 7 package-data groups declared in pyproject.toml are present and loadable."""
    # 1. evals/yaml_scenarios/*.yaml
    yaml_dir = files("tool_eval_bench.evals.yaml_scenarios")
    missing_yaml = [name for name in _BUNDLED_YAML_FILES if not yaml_dir.joinpath(name).is_file()]
    _require(not missing_yaml, f"distribution is missing bundled YAML scenarios: {missing_yaml}")
    yaml_files = sorted(
        entry.name
        for entry in yaml_dir.iterdir()
        if entry.name.endswith(".yaml") and entry.is_file()
    )
    _require(yaml_files, "no bundled YAML scenario files found")
    with as_file(yaml_dir.joinpath("weather.yaml")) as path:
        yaml_scenarios = load_yaml_scenarios(path.parent)
    loaded_yaml_ids = {scenario.id for scenario in yaml_scenarios}
    _require(
        len(yaml_scenarios) >= len(yaml_files) and _BUNDLED_YAML_IDS <= loaded_yaml_ids,
        f"bundled YAML scenarios failed to load expected IDs: {sorted(loaded_yaml_ids)}",
    )

    # 2. evals/locales/*.json
    locales_dir = files("tool_eval_bench.evals.locales")
    _require(SUPPORTED_LOCALES, "SUPPORTED_LOCALES is empty")
    missing_locales = [
        f"{locale}.json"
        for locale in SUPPORTED_LOCALES
        if not locales_dir.joinpath(f"{locale}.json").is_file()
    ]
    _require(not missing_locales, f"distribution is missing locale packs: {missing_locales}")
    for locale in SUPPORTED_LOCALES:
        pack = load_pack(locale)
        _require(isinstance(pack, dict) and bool(pack), f"bundled locale pack is empty: {locale}")

    # 3. plugins/decision/vendor/typed_decisions/*
    decision_dir = files("tool_eval_bench.plugins.decision").joinpath("vendor", "typed_decisions")
    missing_decision = [
        name
        for name in _DECISION_VENDOR_FILES
        if not decision_dir.joinpath(name).is_file() or not decision_dir.joinpath(name).read_bytes()
    ]
    _require(
        not missing_decision,
        f"distribution is missing typed_decisions vendor files: {missing_decision}",
    )
    info = dataset_info()
    _require(bool(info.dataset), "bundled typed_decisions manifest metadata is empty")
    decision_cases = load_cases()
    _require(bool(decision_cases), "bundled typed_decisions cases failed to load")

    # 4. plugins/toolscale/catalog/*.json
    catalog_name = f"v{BUILTIN_CATALOG_VERSION}.json"
    catalog_file = files("tool_eval_bench.plugins.toolscale").joinpath("catalog", catalog_name)
    _require(catalog_file.is_file(), f"distribution is missing toolscale catalog: {catalog_name}")
    catalog = load_builtin_catalog()
    _require(bool(catalog.tools), "bundled toolscale catalog loaded with no tools")

    # 5. web/static/*
    web_assets = _declared_web_static_assets()
    static_dir = files("tool_eval_bench.web.static")
    missing_static = [
        name
        for name in web_assets
        if not static_dir.joinpath(name).is_file() or not static_dir.joinpath(name).read_bytes()
    ]
    _require(not missing_static, f"distribution is missing web static assets: {missing_static}")

    # 6. py.typed (PEP 561 marker, intentionally empty)
    _require(
        files("tool_eval_bench").joinpath("py.typed").is_file(),
        "distribution is missing PEP 561 py.typed marker",
    )

    # 7. storage/reports/card/fonts/*.ttf and *.txt
    # PNG export loads these fonts by name, and the OFL requires its text to ship with them.
    fonts = files("tool_eval_bench.storage.reports.card").joinpath("fonts")
    declared_fonts = font_file_names()
    _require(declared_fonts, "no bundled card fonts are declared")
    missing_fonts = [
        name
        for name in (*declared_fonts, *_FONT_LICENCES)
        if not fonts.joinpath(name).is_file() or not fonts.joinpath(name).read_bytes()
    ]
    _require(not missing_fonts, f"distribution is missing card font files: {missing_fonts}")

    return {
        "yaml_scenarios": len(yaml_scenarios),
        "locales": len(SUPPORTED_LOCALES),
        "decision_cases": len(decision_cases),
        "toolscale_tools": len(catalog.tools),
        "web_assets": len(web_assets),
        "card_fonts": len(declared_fonts),
    }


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

    assets = _check_bundled_assets()

    print(
        f"package smoke test passed: {len(commands)} commands, "
        f"{len(ALL_SCENARIOS)} standard / {len(ALL_SCENARIOS_WITH_HARDMODE)} total scenarios, "
        f"{assets['yaml_scenarios']} yaml scenarios, {assets['locales']} locales, "
        f"{assets['decision_cases']} decision cases, {assets['toolscale_tools']} toolscale tools, "
        f"{assets['web_assets']} web assets, {assets['card_fonts']} card fonts"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, help="Path to installed tool-eval-bench executable")
    args = parser.parse_args(argv)
    smoke_test_wheel(args.cli)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
