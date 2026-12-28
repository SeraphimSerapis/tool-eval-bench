"""Guards the scenario counts quoted in prose against the live registries.

These numbers drifted silently once already: the CLI reference claimed 15
categories and 15 Hard Mode scenarios long after the registry had grown to 16
and 19.  Prose cannot be type-checked, so it is asserted instead.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from tool_eval_bench.domain.scenarios import Category
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS, ALL_SCENARIOS_WITH_HARDMODE

ROOT = Path(__file__).parents[1]

#: Prose files that quote registry sizes.  Update when a document moves.
DOCUMENTED_SOURCES = (
    ROOT / "docs" / "cli-reference.md",
    ROOT / "docs" / "methodology.md",
    ROOT / "docs" / "hard-mode.md",
    ROOT / "README.md",
    ROOT / "AGENTS.md",
)

CATEGORY_COUNT = len(list(Category))
STANDARD_COUNT = len(ALL_SCENARIOS)
HARDMODE_COUNT = len(ALL_SCENARIOS_WITH_HARDMODE) - len(ALL_SCENARIOS)
TOTAL_COUNT = len(ALL_SCENARIOS_WITH_HARDMODE)


def _existing_sources() -> list[Path]:
    return [path for path in DOCUMENTED_SOURCES if path.is_file()]


def test_documented_sources_are_present() -> None:
    assert _existing_sources(), "no prose sources found; DOCUMENTED_SOURCES is stale"


@pytest.mark.parametrize(
    ("pattern", "expected", "label"),
    [
        (r"across\s+(\d+)\s+categories", CATEGORY_COUNT, "category count"),
        (r"(\d+)\s+categories\s*\(A[–-]O\)", CATEGORY_COUNT - 1, "standard category count"),
        (r"(\d+)\s+Hard Mode scenarios", HARDMODE_COUNT, "Hard Mode scenario count"),
        (
            r"Category P contains\s+(\d+)\s+deterministic\s+scenarios",
            HARDMODE_COUNT,
            "Hard Mode scenario count",
        ),
        (r"(\d+)\s+standard deterministic scenarios", STANDARD_COUNT, "standard scenario count"),
        (r"(?:standard|default)\s+(\d+)-scenario", STANDARD_COUNT, "standard scenario count"),
        (r"(\d+)\s+scenarios\s+in\s+total", TOTAL_COUNT, "total scenario count"),
        (r"raising the total from\s+\d+\s+to\s+(\d+)", TOTAL_COUNT, "total scenario count"),
    ],
)
def test_prose_counts_match_the_registry(pattern: str, expected: int, label: str) -> None:
    """Every number quoted next to these phrases must match the live registry."""
    for path in _existing_sources():
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(pattern, text):
            quoted = int(match.group(1))
            assert quoted == expected, (
                f"{path.name} quotes {quoted} for the {label}; the registry has {expected}"
            )


def test_methodology_difficulty_table_matches_the_registry() -> None:
    """The per-tier counts in the methodology difficulty table must match the registry."""
    doc = (ROOT / "docs" / "methodology.md").read_text(encoding="utf-8")
    documented = {
        int(tier): int(count)
        for tier, count in re.findall(r"^\| ([1-5]) \| [A-Za-z ]+ \| (\d+) \|", doc, re.MULTILINE)
    }
    assert documented, "methodology.md difficulty table not found"
    assert documented == dict(Counter(s.difficulty for s in ALL_SCENARIOS_WITH_HARDMODE))


def test_architecture_doc_scenario_count_matches_registry() -> None:
    """docs/architecture.md quotes the total scenario count in its test architecture table."""
    doc = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    matches = re.findall(r"\|\s*(\d+)\s+scenarios,\s+milestones,", doc)
    assert matches, "architecture.md scenario count entry not found"
    assert all(int(count) == TOTAL_COUNT for count in matches)


def test_cli_reference_lists_public_flags_and_commands() -> None:
    """Every public ARG_GROUPS long flag and COMMAND_SPECS command appears in docs/cli-reference.md."""
    from tool_eval_bench.cli.command_registry import COMMAND_SPECS
    from tool_eval_bench.cli.legacy_parser import ARG_GROUPS

    cli_ref = (ROOT / "docs" / "cli-reference.md").read_text(encoding="utf-8")
    missing_flags = sorted(
        {
            flag
            for group in ARG_GROUPS
            for spec in group.specs
            if spec.schema_include
            for flag in (spec.flag if isinstance(spec.flag, tuple) else (spec.flag,))
            if flag.startswith("--") and flag not in cli_ref
        }
    )
    assert not missing_flags, f"Flags missing from docs/cli-reference.md: {missing_flags}"
    missing_cmds = sorted(spec.name for spec in COMMAND_SPECS if spec.name not in cli_ref)
    assert not missing_cmds, f"Commands missing from docs/cli-reference.md: {missing_cmds}"


def test_docs_backticked_src_paths_exist() -> None:
    """Literal backticked src/ paths in docs/*.md must exist in the repository."""
    missing: list[str] = []
    for path in sorted((ROOT / "docs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"`(src/[^`\s]+)`", text):
            raw = match.group(1)
            if "<" in raw or "*" in raw:
                continue
            if not (ROOT / raw).exists():
                missing.append(f"{path.name}: {raw}")
    assert not missing, f"Stale src/ paths in docs: {missing}"


@pytest.mark.parametrize(
    "doc_rel",
    [
        "README.md",
        "docs/architecture.md",
    ],
)
def test_documented_rubric_versions_match_source(doc_rel: str) -> None:
    """Quoted rubric versions in README.md and docs/architecture.md match domain/rubric.py."""
    from tool_eval_bench.domain.rubric import (
        EVAL_RUBRIC_VERSION,
        LOCALE_VERSION,
        NOISE_VERSION,
    )

    text = (ROOT / doc_rel).read_text(encoding="utf-8")
    expected = {
        "EVAL_RUBRIC_VERSION": EVAL_RUBRIC_VERSION,
        "LOCALE_VERSION": LOCALE_VERSION,
        "NOISE_VERSION": NOISE_VERSION,
    }
    for name, value in expected.items():
        matches = re.findall(rf"`{name}`\s+(?:currently\s+|\()?`\"(\d+)\"`", text)
        assert matches, f"{doc_rel} does not quote {name}"
        assert all(quoted == value for quoted in matches), (
            f"{doc_rel} quotes {name}={matches!r}; domain/rubric.py has {value!r}"
        )


def test_core_env_vars_are_documented() -> None:
    """Core TOOL_EVAL_* endpoint env vars appear in docs/cli-reference.md and .env.example."""
    cli_ref = (ROOT / "docs" / "cli-reference.md").read_text(encoding="utf-8")
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")

    core_connection_vars = (
        "TOOL_EVAL_PROVIDER",
        "TOOL_EVAL_BASE_URL",
        "TOOL_EVAL_HOST",
        "TOOL_EVAL_PORT",
        "TOOL_EVAL_BACKEND",
        "TOOL_EVAL_MODEL",
        "TOOL_EVAL_API_KEY",
    )
    cli_only_vars = (
        "TOOL_EVAL_HEADERS",
        "TOOL_EVAL_SESSION_HEADER",
        "TOOL_EVAL_ENV_FILE",
        "PYTHON_DOTENV_DISABLED",
    )

    missing_cli = [var for var in (*core_connection_vars, *cli_only_vars) if var not in cli_ref]
    assert not missing_cli, f"Env vars missing from docs/cli-reference.md: {missing_cli}"

    missing_env = [var for var in core_connection_vars if var not in env_example]
    assert not missing_env, f"Env vars missing from .env.example: {missing_env}"


def test_sqlite_schema_version_matches_docs() -> None:
    """SQLite SCHEMA_VERSION stays synchronized with docs/artifacts.md and docs/architecture.md."""
    from tool_eval_bench.storage._migrations import SCHEMA_VERSION

    artifacts = (ROOT / "docs" / "artifacts.md").read_text(encoding="utf-8")
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")

    art_matches = re.findall(r"currently schema version (\d+)", artifacts)
    arch_matches = re.findall(r"schema v(\d+)", architecture)
    assert art_matches == [str(SCHEMA_VERSION)]
    assert arch_matches == [str(SCHEMA_VERSION)]
    assert "MMLU-Pro" in artifacts

    api_doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    assert "| `status` |" in api_doc
    assert "| `safety_gate` |" in api_doc
