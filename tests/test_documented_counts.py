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


def _expand_braces(token: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", token)
    if not match:
        return [token]
    prefix, suffix = token[: match.start()], token[match.end() :]
    expanded: list[str] = []
    for part in match.group(1).split(","):
        expanded.extend(_expand_braces(prefix + part.strip() + suffix))
    return expanded


def _section_text_for_layer(architecture_doc: str, layer: str) -> str:
    headings = list(re.finditer(r"^### (.+)$", architecture_doc, re.MULTILINE))
    sections = {
        h.group(1): architecture_doc[
            h.end() : headings[i + 1].start() if i + 1 < len(headings) else len(architecture_doc)
        ]
        for i, h in enumerate(headings)
    }
    for title, body in sections.items():
        if title.startswith(f"`{layer}/`") and "&" not in title and "," not in title:
            return body
    if layer == "storage":
        body = sections["`storage/` & `compare_reports/`"]
        return "\n".join(line for line in body.splitlines() if line.startswith("- `storage/"))
    if layer == "compare_reports":
        body = sections["`storage/` & `compare_reports/`"]
        return "\n".join(
            line for line in body.splitlines() if line.startswith("- `compare_reports/`")
        )
    body = sections["`cli/`, `web/`, and `utils/`"]
    return "\n".join(line for line in body.splitlines() if line.startswith(f"- **`{layer}/`:**"))


@pytest.mark.parametrize(
    "layer",
    [
        "domain",
        "evals",
        "runner",
        "adapters",
        "plugins",
        "application",
        "storage",
        "compare_reports",
        "cli",
        "web",
        "utils",
    ],
)
def test_architecture_doc_lists_every_top_level_layer_module(layer: str) -> None:
    """Every top-level module in src/tool_eval_bench/<layer>/*.py appears in docs/architecture.md."""
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    section = _section_text_for_layer(architecture, layer)
    assert section.strip(), f"Section for {layer}/ not found in docs/architecture.md"

    documented: set[str] = set()
    for match in re.finditer(r"`([^`\s]+\.py)`", section):
        for expanded in _expand_braces(match.group(1)):
            if "/" not in expanded:
                documented.add(expanded)
            elif expanded.startswith(f"{layer}/") and expanded.count("/") == 1:
                documented.add(expanded.split("/", 1)[1])

    actual = sorted(
        p.name
        for p in (ROOT / "src" / "tool_eval_bench" / layer).glob("*.py")
        if p.name != "__init__.py"
    )
    missing = [name for name in actual if name not in documented]
    assert not missing, f"Modules missing from {layer}/ in docs/architecture.md: {missing}"


def test_args_schema_version_matches_docs() -> None:
    """tool_eval_bench.schema.SCHEMA_VERSION stays synchronized with docs/architecture.md and docs/api.md."""
    from tool_eval_bench.schema import SCHEMA_VERSION

    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    arch_matches = re.findall(r"`SCHEMA_VERSION`\s*\(currently\s+`\"(\d+)\"`\)", architecture)
    assert arch_matches == [SCHEMA_VERSION]

    api_doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    api_matches = re.findall(r'"schema_version":\s*"(\d+)"', api_doc)
    assert api_matches == [SCHEMA_VERSION]


def test_locales_doc_matches_locale_version() -> None:
    """Quoted LOCALE_VERSION values in docs/locales.md match domain/rubric.py."""
    from tool_eval_bench.domain.rubric import LOCALE_VERSION

    locales_doc = (ROOT / "docs" / "locales.md").read_text(encoding="utf-8")
    quoted_str = re.findall(r"currently\s+`\"(\d+)\"`", locales_doc)
    quoted_int = re.findall(r"re-exported as integer `(\d+)`", locales_doc)
    assert len(quoted_str) >= 2
    assert all(val == LOCALE_VERSION for val in quoted_str)
    assert quoted_int == [LOCALE_VERSION]


def test_extra_files_scenario_counts_match_registry() -> None:
    """Scenario counts in SKILL.md, docs/api.md, and pyproject.toml match the live registries."""
    skill_text = (ROOT / "skills" / "tool-eval-bench" / "SKILL.md").read_text(encoding="utf-8")
    skill_match = re.search(
        r"across\s+(\d+)\s+deterministic scenarios\s+\((\d+)\s+standard.*?plus\s+(\d+)\s+Hard Mode",
        skill_text,
    )
    assert skill_match is not None
    assert (int(skill_match.group(1)), int(skill_match.group(2)), int(skill_match.group(3))) == (
        TOTAL_COUNT,
        STANDARD_COUNT,
        HARDMODE_COUNT,
    )

    api_text = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    api_match = re.search(
        r"`ALL_SCENARIOS`\s+holds the\s+(\d+)\s+standard scenarios,\s*"
        r"`HARDMODE_SCENARIOS`\s+holds the\s+(\d+)\s+Hard Mode scenarios,\s*"
        r"and `ALL_SCENARIOS_WITH_HARDMODE` holds all\s+(\d+):",
        api_text,
    )
    assert api_match is not None
    assert (int(api_match.group(1)), int(api_match.group(2)), int(api_match.group(3))) == (
        STANDARD_COUNT,
        HARDMODE_COUNT,
        TOTAL_COUNT,
    )

    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject_match = re.search(r'description\s*=\s*"[^"]*:\s*(\d+)\s+scenarios,', pyproject_text)
    assert pyproject_match is not None
    assert int(pyproject_match.group(1)) == TOTAL_COUNT
