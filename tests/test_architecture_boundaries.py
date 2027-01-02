"""Regression tests for the repository's layered import boundaries."""

from __future__ import annotations

import ast
import functools
from collections.abc import Iterable
from pathlib import Path

import pytest

from tool_eval_bench.adapters.base import (
    BackendAdapter as LegacyBackendAdapter,
)
from tool_eval_bench.adapters.base import (
    ChatCompletionResult as LegacyChatCompletionResult,
)
from tool_eval_bench.adapters.base import (
    ProviderToolCall as LegacyProviderToolCall,
)
from tool_eval_bench.application.service import BenchmarkService as ApplicationBenchmarkService
from tool_eval_bench.domain.adapters import (
    BackendAdapter,
    ChatCompletionResult,
    ProviderToolCall,
)
from tool_eval_bench.runner.service import BenchmarkService as LegacyBenchmarkService

PACKAGE_ROOT = Path(__file__).parents[1] / "src" / "tool_eval_bench"

# These rules mirror docs/architecture.md. Entries include the current layer
# because imports between modules in the same package are always allowed.
LAYER_IMPORT_RULES: dict[str, frozenset[str]] = {
    "domain": frozenset({"domain"}),
    "evals": frozenset({"domain", "evals"}),
    "runner": frozenset({"domain", "evals", "runner", "utils"}),
    "plugins": frozenset({"domain", "plugins"}),
    "storage": frozenset({"domain", "storage"}),
    "application": frozenset(
        {"adapters", "application", "domain", "evals", "runner", "storage", "utils"}
    ),
    "adapters": frozenset({"adapters", "domain", "utils"}),
    "utils": frozenset({"domain", "utils"}),
    "compare_reports": frozenset({"compare_reports"}),
    "cli": frozenset(
        {
            "adapters",
            "api",
            "application",
            "cli",
            "compare_reports",
            "domain",
            "evals",
            "plugins",
            "runner",
            "storage",
            "utils",
            "web",
        }
    ),
    "web": frozenset(
        {
            "adapters",
            "application",
            "domain",
            "evals",
            "runner",
            "schema",
            "utils",
            "web",
        }
    ),
}

# Finer than the layer table: a layer may reach a package while still being
# barred from one module inside it. Keyed by the importing layer.
FORBIDDEN_MODULES: dict[str, frozenset[str]] = {
    # The delivery layer formats reports (storage.reports is a renderer), but
    # must not open the database. Connection lifetime, query shape, and the
    # write-then-persist ordering are the application layer's to own; a CLI
    # module that opens its own repository leaks a WAL connection on every
    # early return, which is exactly how it went wrong before.
    "cli": frozenset({"tool_eval_bench.storage.db"}),
}

# Compatibility modules may deliberately point against the normal dependency
# direction. Keep each exception exact so new imports cannot hide behind a
# broad package-level exemption.
COMPATIBILITY_IMPORT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {("runner/service.py", "application")}
)


def _is_internal_dotted(name: str) -> bool:
    return name == "tool_eval_bench" or name.startswith("tool_eval_bench.")


def _package_parts_for_relative_path(relative_path: str) -> tuple[str, ...]:
    rel = Path(relative_path)
    parent_parts = tuple(p for p in rel.parent.parts if p and p != ".")
    return ("tool_eval_bench", *parent_parts)


def _is_internal_module_path(dotted: str) -> bool:
    parts = dotted.split(".")
    if parts[0] != "tool_eval_bench":
        return False
    target = PACKAGE_ROOT.joinpath(*parts[1:])
    return target.is_dir() or target.with_suffix(".py").is_file()


def _resolve_import_from_base(node: ast.ImportFrom, relative_path: str | None) -> str | None:
    if node.level == 0:
        if node.module and _is_internal_dotted(node.module):
            return node.module
        return None
    if relative_path is None:
        return None
    pkg_parts = _package_parts_for_relative_path(relative_path)
    drop = node.level - 1
    if drop >= len(pkg_parts):
        return None
    base_parts = pkg_parts[: len(pkg_parts) - drop]
    if node.module:
        return ".".join([*base_parts, node.module])
    return ".".join(base_parts)


def _internal_imports_from_source(
    source: str,
    *,
    relative_path: str | None = None,
    filename: str = "<string>",
) -> frozenset[str]:
    tree = ast.parse(source, filename=filename)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = _resolve_import_from_base(node, relative_path)
            if base is not None:
                imports.add(base)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{base}.{alias.name}"
                    if _is_internal_module_path(candidate):
                        imports.add(candidate)
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names if _is_internal_dotted(alias.name))
    return frozenset(imports)


@functools.lru_cache(maxsize=None)
def _internal_imports(path: Path) -> frozenset[str]:
    relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
    return _internal_imports_from_source(
        path.read_text(encoding="utf-8"),
        relative_path=relative_path,
        filename=str(path),
    )


def _layer_import_violations(relative_path: str, layer: str, imports: Iterable[str]) -> list[str]:
    allowed_layers = LAYER_IMPORT_RULES[layer]
    violations: list[str] = []
    for imported in sorted(imports):
        parts = imported.split(".")
        imported_layer = parts[1] if len(parts) > 1 else ""
        if not imported_layer:
            continue
        if imported_layer in allowed_layers:
            continue
        if (relative_path, imported_layer) in COMPATIBILITY_IMPORT_ALLOWLIST:
            continue
        violations.append(f"{relative_path}: {imported}")
    return violations


def _forbidden_module_violations(
    relative_path: str, layer: str, imports: Iterable[str]
) -> list[str]:
    barred = FORBIDDEN_MODULES[layer]
    return [
        f"{relative_path}: {imported}"
        for imported in sorted(imports)
        if any(imported == mod or imported.startswith(f"{mod}.") for mod in barred)
    ]


@pytest.mark.parametrize("layer", sorted(LAYER_IMPORT_RULES))
def test_layer_import_boundaries_are_recursive_and_table_driven(layer: str) -> None:
    violations: list[str] = []
    for path in sorted((PACKAGE_ROOT / layer).rglob("*.py")):
        relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
        violations.extend(_layer_import_violations(relative_path, layer, _internal_imports(path)))

    assert violations == []


@pytest.mark.parametrize("layer", sorted(FORBIDDEN_MODULES))
def test_a_layer_cannot_reach_a_module_barred_to_it(layer: str) -> None:
    violations: list[str] = []
    for path in sorted((PACKAGE_ROOT / layer).rglob("*.py")):
        relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
        violations.extend(
            _forbidden_module_violations(relative_path, layer, _internal_imports(path))
        )

    assert violations == []


def _internal_import_symbols_from_source(
    source: str,
    *,
    relative_path: str | None = None,
    filename: str = "<string>",
) -> frozenset[tuple[str, str]]:
    tree = ast.parse(source, filename=filename)
    imports: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = _resolve_import_from_base(node, relative_path)
            if base is not None:
                imports.update((base, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            imports.update(
                (alias.name, "") for alias in node.names if _is_internal_dotted(alias.name)
            )
    return frozenset(imports)


def _internal_import_symbols(path: Path) -> frozenset[tuple[str, str]]:
    relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
    return _internal_import_symbols_from_source(
        path.read_text(encoding="utf-8"),
        relative_path=relative_path,
        filename=str(path),
    )


# Exact private cross-layer imports retained intentionally as compatibility shims.
# Any new private cross-layer import or attribute access fails CI.
PRIVATE_CROSS_LAYER_IMPORT_ALLOWLIST: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("cli/run_io.py", "tool_eval_bench.domain.stats", "_T_975"),
        ("utils/prometheus.py", "tool_eval_bench.domain.prometheus", "_split_metric_line"),
    }
)


def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _internal_private_attribute_accesses(
    source: str,
    filename: str = "<string>",
    *,
    relative_path: str | None = None,
) -> frozenset[tuple[str, str]]:
    """Return ``(module, attr)`` pairs for private attribute reads on imported internal modules."""
    tree = ast.parse(source, filename=filename)
    mod_bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_internal_dotted(alias.name):
                    local = alias.asname or alias.name.split(".")[0]
                    mod_bindings[local] = alias.name if alias.asname else "tool_eval_bench"
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from_base(node, relative_path)
            if base is not None:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{base}.{alias.name}"
                    if _is_internal_module_path(candidate):
                        mod_bindings[alias.asname or alias.name] = candidate

    def _resolve_module(expr: ast.expr) -> str | None:
        parts: list[str] = []
        cur: ast.expr = expr
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in mod_bindings:
            base = mod_bindings[cur.id]
            return ".".join([base, *reversed(parts)]) if parts else base
        return None

    accesses: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_private_name(node.attr):
            resolved = _resolve_module(node.value)
            if resolved is not None:
                accesses.add((resolved, node.attr))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and _is_private_name(node.args[1].value)
        ):
            resolved = _resolve_module(node.args[0])
            if resolved is not None:
                accesses.add((resolved, node.args[1].value))
    return frozenset(accesses)


def _is_private_cross_layer_import(relative_path: str, module: str, name: str) -> bool:
    parts = module.split(".")
    if parts[0] != "tool_eval_bench":
        return False
    if len(parts) < 2:
        if "/" not in relative_path or not _is_private_name(name):
            return False
        return (relative_path, module, name) not in PRIVATE_CROSS_LAYER_IMPORT_ALLOWLIST
    importing_layer = relative_path.split("/", 1)[0]
    imported_layer = parts[1]
    if importing_layer == imported_layer:
        return False
    is_private = any(_is_private_name(segment) for segment in parts[2:]) or _is_private_name(name)
    if not is_private:
        return False
    return (relative_path, module, name) not in PRIVATE_CROSS_LAYER_IMPORT_ALLOWLIST


def _private_cross_layer_symbol_violations(
    relative_path: str, symbols: Iterable[tuple[str, str]]
) -> list[str]:
    violations: list[str] = []
    for module, name in sorted(symbols):
        if _is_private_cross_layer_import(relative_path, module, name):
            target = f"{module}.{name}" if name else module
            violations.append(f"{relative_path}: {target}")
    return violations


def test_no_cross_layer_imports_of_private_internals() -> None:
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
        violations.extend(
            _private_cross_layer_symbol_violations(relative_path, _internal_import_symbols(path))
        )

    assert violations == []


def test_no_cross_layer_private_attribute_accesses() -> None:
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative_path = path.relative_to(PACKAGE_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        for module, attr in sorted(
            _internal_private_attribute_accesses(
                source, filename=str(path), relative_path=relative_path
            )
        ):
            if _is_private_cross_layer_import(relative_path, module, attr):
                violations.append(f"{relative_path}: {module}.{attr}")

    assert violations == []


@pytest.mark.parametrize(
    ("relative_path", "layer", "source", "expected_violations"),
    [
        pytest.param(
            "web/routes.py",
            "web",
            "from tool_eval_bench.storage import db\n",
            [
                "web/routes.py: tool_eval_bench.storage",
                "web/routes.py: tool_eval_bench.storage.db",
            ],
            id="submodule-import",
        ),
        pytest.param(
            "web/routes.py",
            "web",
            "from tool_eval_bench.storage import db as storage_db\n",
            [
                "web/routes.py: tool_eval_bench.storage",
                "web/routes.py: tool_eval_bench.storage.db",
            ],
            id="submodule-alias-import",
        ),
        pytest.param(
            "web/routes.py",
            "web",
            "from tool_eval_bench import storage\n",
            ["web/routes.py: tool_eval_bench.storage"],
            id="root-package-layer-import",
        ),
        pytest.param(
            "domain/models.py",
            "domain",
            "from tool_eval_bench import storage as s\n",
            ["domain/models.py: tool_eval_bench.storage"],
            id="root-package-layer-alias-import",
        ),
        pytest.param(
            "web/routes.py",
            "web",
            "from tool_eval_bench import __version__\n",
            [],
            id="root-package-non-module-symbol-allowed",
        ),
        pytest.param(
            "web/routes.py",
            "web",
            "from ..storage import db\n",
            [
                "web/routes.py: tool_eval_bench.storage",
                "web/routes.py: tool_eval_bench.storage.db",
            ],
            id="relative-parent-submodule-import",
        ),
        pytest.param(
            "web/routes.py",
            "web",
            "from .. import storage\n",
            ["web/routes.py: tool_eval_bench.storage"],
            id="relative-root-layer-import",
        ),
        pytest.param(
            "runner/orchestrator/loop.py",
            "runner",
            "from ...storage import db\n",
            [
                "runner/orchestrator/loop.py: tool_eval_bench.storage",
                "runner/orchestrator/loop.py: tool_eval_bench.storage.db",
            ],
            id="relative-nested-submodule-import",
        ),
        pytest.param(
            "cli/dispatch.py",
            "cli",
            "from . import _events\n",
            [],
            id="same-layer-relative-import-allowed",
        ),
        pytest.param(
            "storage/__init__.py",
            "storage",
            "from . import db\n",
            [],
            id="package-init-relative-import-allowed",
        ),
    ],
)
def test_ast_layer_boundary_catches_submodule_root_and_relative_imports(
    relative_path: str,
    layer: str,
    source: str,
    expected_violations: list[str],
) -> None:
    imports = _internal_imports_from_source(source, relative_path=relative_path)
    assert _layer_import_violations(relative_path, layer, imports) == expected_violations


@pytest.mark.parametrize(
    ("relative_path", "source", "expected_violations"),
    [
        pytest.param(
            "cli/history.py",
            "from tool_eval_bench.storage import db\n",
            ["cli/history.py: tool_eval_bench.storage.db"],
            id="submodule-import",
        ),
        pytest.param(
            "cli/history.py",
            "from tool_eval_bench.storage import db as storage_db\n",
            ["cli/history.py: tool_eval_bench.storage.db"],
            id="submodule-alias-import",
        ),
        pytest.param(
            "cli/history.py",
            "from ..storage import db\n",
            ["cli/history.py: tool_eval_bench.storage.db"],
            id="relative-submodule-import",
        ),
        pytest.param(
            "cli/history.py",
            "from ..storage import db as storage_db\n",
            ["cli/history.py: tool_eval_bench.storage.db"],
            id="relative-submodule-alias-import",
        ),
        pytest.param(
            "cli/history.py",
            "from ..storage.db import open_db\n",
            ["cli/history.py: tool_eval_bench.storage.db"],
            id="relative-direct-symbol-import",
        ),
        pytest.param(
            "cli/history.py",
            "from tool_eval_bench.storage import reports\n",
            [],
            id="allowed-sibling-submodule",
        ),
        pytest.param(
            "cli/history.py",
            "from ..storage import reports\n",
            [],
            id="allowed-relative-sibling-submodule",
        ),
    ],
)
def test_ast_forbidden_module_guard_catches_submodule_and_relative_imports(
    relative_path: str,
    source: str,
    expected_violations: list[str],
) -> None:
    imports = _internal_imports_from_source(source, relative_path=relative_path)
    assert _forbidden_module_violations(relative_path, "cli", imports) == expected_violations


@pytest.mark.parametrize(
    ("relative_path", "source", "expected_violations"),
    [
        pytest.param(
            "application/leaderboard.py",
            "from tool_eval_bench.storage import _migrations as mig\n",
            ["application/leaderboard.py: tool_eval_bench.storage._migrations"],
            id="submodule-alias-private-module",
        ),
        pytest.param(
            "application/leaderboard.py",
            "from ..storage import _migrations\n",
            ["application/leaderboard.py: tool_eval_bench.storage._migrations"],
            id="relative-private-submodule",
        ),
        pytest.param(
            "application/leaderboard.py",
            "from ..storage import _migrations as mig\n",
            ["application/leaderboard.py: tool_eval_bench.storage._migrations"],
            id="relative-private-submodule-alias",
        ),
        pytest.param(
            "application/leaderboard.py",
            "from ..storage._migrations import init_db\n",
            ["application/leaderboard.py: tool_eval_bench.storage._migrations.init_db"],
            id="relative-symbol-from-private-submodule",
        ),
        pytest.param(
            "runner/orchestrator/loop.py",
            "from ...evals.helpers import _text\n",
            ["runner/orchestrator/loop.py: tool_eval_bench.evals.helpers._text"],
            id="nested-relative-private-submodule",
        ),
        pytest.param(
            "cli/dispatch.py",
            "from tool_eval_bench import _resolve_version\n",
            ["cli/dispatch.py: tool_eval_bench._resolve_version"],
            id="root-package-private-symbol",
        ),
        pytest.param(
            "cli/dispatch.py",
            "from .. import _resolve_version\n",
            ["cli/dispatch.py: tool_eval_bench._resolve_version"],
            id="relative-root-package-private-symbol",
        ),
        pytest.param(
            "cli/dispatch.py",
            "from . import _internal\n",
            [],
            id="same-layer-relative-private-allowed",
        ),
        pytest.param(
            "__init__.py",
            "from . import _version\n",
            [],
            id="root-init-relative-private-allowed",
        ),
        pytest.param(
            "cli/run_io.py",
            "from ..domain.stats import _T_975\n",
            [],
            id="allowlisted-relative-private-symbol",
        ),
    ],
)
def test_ast_private_cross_layer_symbol_guard_catches_relative_and_root_imports(
    relative_path: str,
    source: str,
    expected_violations: list[str],
) -> None:
    symbols = _internal_import_symbols_from_source(source, relative_path=relative_path)
    assert _private_cross_layer_symbol_violations(relative_path, symbols) == expected_violations


def test_ast_single_dot_relative_imports_resolve_module_and_symbol() -> None:
    assert "tool_eval_bench.runner.speculative" in _internal_imports_from_source(
        "from . import speculative\n", relative_path="runner/throughput.py"
    )
    assert "tool_eval_bench.runner" in _internal_imports_from_source(
        "from . import _internal\n", relative_path="runner/spec_detection.py"
    )
    assert ("tool_eval_bench.cli", "_internal") in _internal_import_symbols_from_source(
        "from . import _internal\n", relative_path="cli/dispatch.py"
    )


@pytest.mark.parametrize(
    ("relative_path", "module", "name", "expected"),
    [
        ("cli/pressure.py", "tool_eval_bench.runner.context_pressure", "_MIN_FILL_TOKENS", True),
        ("runner/spec_live.py", "tool_eval_bench.utils.engine_probe", "_probe_json", True),
        ("cli/retest_diffs.py", "tool_eval_bench.application.comparison", "_helper", True),
        ("application/leaderboard.py", "tool_eval_bench.storage._migrations", "fn", True),
        ("runner/orchestrator/loop.py", "tool_eval_bench.evals.helpers", "_private", True),
        ("web/routes.py", "tool_eval_bench.cli._events", "emit_event", True),
        ("cli/plugin_accuracy.py", "tool_eval_bench.plugins._runner", "_private", True),
        (
            "cli/plugin_accuracy.py",
            "tool_eval_bench.plugins._runner",
            "accuracy_interval_text",
            True,
        ),
        ("application/run_queries.py", "tool_eval_bench.storage.db", "_default_db_path", True),
        ("cli/run_io.py", "tool_eval_bench.domain.stats", "_T_975", False),
        ("utils/prometheus.py", "tool_eval_bench.domain.prometheus", "_split_metric_line", False),
        ("storage/db.py", "tool_eval_bench.storage._migrations", "init_db", False),
        ("runner/spec_live.py", "tool_eval_bench.utils.engine_probe", "probe_json", False),
        ("application/run_queries.py", "tool_eval_bench.storage.db", "__name__", False),
    ],
)
def test_private_cross_layer_import_predicate(
    relative_path: str, module: str, name: str, expected: bool
) -> None:
    assert _is_private_cross_layer_import(relative_path, module, name) is expected


@pytest.mark.parametrize(
    ("relative_path", "source", "expected_violations"),
    [
        (
            "application/run_queries.py",
            "from tool_eval_bench.storage import db\nx = db._default_db_path()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "from tool_eval_bench import storage\nx = storage.db._default_db_path()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "from ..storage import db\nx = db._default_db_path()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "from .. import storage\nx = storage.db._default_db_path()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "import tool_eval_bench.storage.db as db_mod\nx = db_mod._default_db_path()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "import tool_eval_bench.storage.db\nx = tool_eval_bench.storage.db._default_db_path()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "from tool_eval_bench.storage import db\nx = getattr(db, '_default_db_path')()\n",
            ["application/run_queries.py: tool_eval_bench.storage.db._default_db_path"],
        ),
        (
            "application/run_queries.py",
            "from tool_eval_bench.storage import db\nx = db.default_db_path(); y = db.__name__\n",
            [],
        ),
        (
            "storage/other.py",
            "from tool_eval_bench.storage import db\nx = db._default_db_path()\n",
            [],
        ),
        (
            "storage/other.py",
            "from . import db\nx = db._default_db_path()\n",
            [],
        ),
    ],
)
def test_private_cross_layer_attribute_guard_detects_accesses(
    relative_path: str, source: str, expected_violations: list[str]
) -> None:
    violations = [
        f"{relative_path}: {module}.{attr}"
        for module, attr in sorted(
            _internal_private_attribute_accesses(source, relative_path=relative_path)
        )
        if _is_private_cross_layer_import(relative_path, module, attr)
    ]
    assert violations == expected_violations


def test_default_db_path_delegates_at_call_time_and_plugin_facade_reexports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tool_eval_bench import plugins
    from tool_eval_bench.application import run_queries
    from tool_eval_bench.plugins import _runner
    from tool_eval_bench.storage import db

    target = tmp_path / "custom.sqlite"
    monkeypatch.setattr(db, "_default_db_path", lambda: str(target))
    assert db.default_db_path() == str(target)
    assert run_queries.database_exists() is False
    target.write_bytes(b"")
    assert run_queries.database_exists() is True

    assert plugins.ItemOutcome is _runner.ItemOutcome
    assert plugins.accuracy_interval_text is _runner.accuracy_interval_text
    assert plugins.classify_item_outcome is _runner.classify_item_outcome


def test_legacy_adapter_contract_exports_preserve_identity() -> None:
    assert LegacyBackendAdapter is BackendAdapter
    assert LegacyChatCompletionResult is ChatCompletionResult
    assert LegacyProviderToolCall is ProviderToolCall


def test_legacy_runner_service_export_preserves_identity() -> None:
    assert LegacyBenchmarkService is ApplicationBenchmarkService


def test_throughput_does_not_import_the_speculative_benchmark() -> None:
    imports = _internal_imports(PACKAGE_ROOT / "runner" / "throughput.py")

    assert "tool_eval_bench.runner.speculative" not in imports


def test_spec_detection_does_not_depend_on_other_runners() -> None:
    imports = _internal_imports(PACKAGE_ROOT / "runner" / "spec_detection.py")

    assert all(not imported.startswith("tool_eval_bench.runner") for imported in imports)


@pytest.mark.parametrize(
    "name",
    [
        "SpecDecodeCounters",
        "SpecDecodeInfo",
        "detect_spec_decoding",
        "parse_prometheus_spec_metrics",
        "scrape_spec_metrics",
    ],
)
def test_spec_detection_compatibility_exports_preserve_identity(name: str) -> None:
    from tool_eval_bench.runner import spec_detection, speculative

    assert getattr(speculative, name) is getattr(spec_detection, name)


def test_shared_percentile_reexports_preserve_identity() -> None:
    from tool_eval_bench.cli import headless, helpers, run_io
    from tool_eval_bench.domain import stats as domain_stats
    from tool_eval_bench.plugins.decision.metrics import percentile as decision_percentile
    from tool_eval_bench.runner.throughput import percentile as throughput_percentile

    assert throughput_percentile is domain_stats.percentile
    assert decision_percentile is domain_stats.percentile
    assert run_io._T_975 is domain_stats._T_975
    assert run_io.median is domain_stats.median
    assert run_io.trial_mean_ci95 is domain_stats.trial_mean_ci95
    assert run_io.aggregate_trials is domain_stats.aggregate_trials
    assert headless.emit_event is helpers.emit_event


def test_first_party_dispatch_uses_application_service_directly() -> None:
    imports = _internal_imports(PACKAGE_ROOT / "cli" / "dispatch.py")

    assert "tool_eval_bench.application.service" in imports
    assert "tool_eval_bench.runner.service" not in imports


def test_no_test_module_patches_methods_onto_the_httpx_client_class() -> None:
    """Attaching to `httpx.AsyncClient` itself would silently shadow a future release.

    `tests/conftest.py` used to do this at import time for the whole session,
    so an httpx version adding a same-named method would have been overridden
    everywhere with nothing pointing at the cause.
    """
    tests_root = Path(__file__).parent
    violations: list[str] = []
    for path in sorted(tests_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "AsyncClient" not in text:
            continue
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "AsyncClient"
                    ):
                        violations.append(f"{path.relative_to(tests_root)}:{node.lineno}")

    assert violations == []


def test_no_module_reaches_for_a_private_argparse_action_class() -> None:
    """`argparse._StoreTrueAction` and friends are absent from `argparse.__all__`.

    `cli/parser.py` used to branch on them to decide how to recreate a flag in
    a focused help parser. `Action.const` is documented and says the same
    thing, so nothing needs the private classes any more.
    """
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "argparse" not in text:
            continue
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "argparse"
                and node.attr.startswith("_")
            ):
                violations.append(f"{path.relative_to(PACKAGE_ROOT).as_posix()}:{node.lineno}")

    assert violations == []


def test_critical_module_coverage_gate(tmp_path: Path) -> None:
    import json

    from scripts.check_module_coverage import MODULE_FLOORS, check_module_coverage

    def write(path: Path, pct: dict[str, float]) -> None:
        path.write_text(
            json.dumps({"files": {m: {"summary": {"percent_covered": p}} for m, p in pct.items()}}),
            encoding="utf-8",
        )

    ok = tmp_path / "ok.json"
    write(ok, MODULE_FLOORS)
    assert check_module_coverage(ok) == []

    bad = tmp_path / "bad.json"
    mods = dict(MODULE_FLOORS)
    missing = next(iter(mods))
    mods.pop(missing)
    low = next(iter(mods))
    mods[low] -= 0.01
    write(bad, mods)
    failures = check_module_coverage(bad)
    assert f"{missing}: absent from coverage report" in failures
    assert any(f.startswith(f"{low}:") for f in failures)

    win = tmp_path / "win.json"
    write(win, {m.replace("/", "\\"): f for m, f in MODULE_FLOORS.items()})
    assert check_module_coverage(win) == []


@pytest.mark.parametrize(
    "name",
    [
        "PrometheusSample",
        "PrometheusMetrics",
        "parse_labels",
        "_split_metric_line",
        "parse_prometheus_metrics",
        "metric_series",
        "sum_metric_values",
    ],
)
def test_prometheus_utils_reexports_preserve_domain_identity(name: str) -> None:
    from tool_eval_bench.domain import prometheus as domain_prom
    from tool_eval_bench.utils import prometheus as utils_prom

    assert getattr(utils_prom, name) is getattr(domain_prom, name)


def test_removed_unused_reexports_and_dead_bindings_stay_absent() -> None:
    import importlib

    absent = [
        ("tool_eval_bench.utils.sse", "_sse_payload"),
        ("tool_eval_bench.adapters.http_retry", "_sse_payload"),
        ("tool_eval_bench.runner.throughput", "_DEFAULT_CHARS_PER_TOKEN"),
        ("tool_eval_bench.runner.throughput", "_FILLER_PARAGRAPH"),
        ("tool_eval_bench.runner.throughput", "_is_return_token_ids_rejection"),
        ("tool_eval_bench.runner.throughput", "_sse_payload"),
        ("tool_eval_bench.runner.throughput", "CalibrationState"),
        ("tool_eval_bench.runner.throughput", "_build_depth_system_text"),
        ("tool_eval_bench.runner.throughput", "_build_exact_prompt"),
        ("tool_eval_bench.runner.throughput", "_build_filler_heuristic"),
        ("tool_eval_bench.runner.throughput", "_build_messages"),
        ("tool_eval_bench.runner.throughput", "_tokenize_text"),
        ("tool_eval_bench.runner.throughput", "_with_request_nonce"),
        ("tool_eval_bench.runner.throughput", "calibrate"),
        ("tool_eval_bench.runner.service", "RunSettings"),
        ("tool_eval_bench.runner.service", "build_run_config"),
        ("tool_eval_bench.runner.service", "_collect_metadata_safe"),
        ("tool_eval_bench.runner.spec_detection", "_parse_labels"),
        ("tool_eval_bench.runner.spec_live", "_detect_spec_method"),
        ("tool_eval_bench.runner.spec_live", "_select_gauge_series"),
        ("tool_eval_bench.runner.spec_live", "_parse_labels"),
        ("tool_eval_bench.runner.spec_live", "_extract_model_names"),
        ("tool_eval_bench.runner.spec_live", "_parse_prometheus_metrics"),
        ("tool_eval_bench.runner.spec_live", "metrics_url_from_base"),
        ("tool_eval_bench.runner.spec_metrics", "_extract_model_names"),
        ("tool_eval_bench.runner.spec_metrics", "_parse_prometheus_metrics"),
        ("tool_eval_bench.runner.context_pressure", "_RESERVED_FOR_OUTPUT"),
        ("tool_eval_bench.runner.context_pressure", "_RESERVED_FOR_SCENARIO"),
        ("tool_eval_bench.runner.context_pressure", "_TOKENS_PER_FILLER_CHUNK"),
        ("tool_eval_bench.runner.context_pressure", "_MIN_FILL_TOKENS"),
        ("tool_eval_bench.utils.engine_probe", "_ProbeSession"),
        ("tool_eval_bench.utils.engine_probe", "_probe_json"),
        ("tool_eval_bench.utils.engine_probe", "_auth_headers"),
        ("tool_eval_bench.utils.metadata", "_ProbeSession"),
        ("tool_eval_bench.utils.metadata", "_declared"),
        ("tool_eval_bench.utils.metadata", "backend_from_models"),
        ("tool_eval_bench.utils.metadata", "backend_from_response"),
        ("tool_eval_bench.utils.metadata", "detect_backend_from_metrics"),
        ("tool_eval_bench.utils.metadata", "_LLAMACPP_FTYPES"),
        ("tool_eval_bench.utils.metadata", "_guess_quantization"),
        ("tool_eval_bench.utils.metadata", "_llamacpp_quantization"),
        ("tool_eval_bench.utils.metadata", "_probe_get"),
        ("tool_eval_bench.utils.metadata", "_probe_litellm"),
        ("tool_eval_bench.utils.metadata", "_probe_props"),
        ("tool_eval_bench.utils.metadata", "_probe_vllm_version"),
        ("tool_eval_bench.utils.urls", "_bearer"),
        ("tool_eval_bench.utils.quantization", "_guess_quantization"),
        ("tool_eval_bench.utils.quantization", "_llamacpp_quantization"),
        ("tool_eval_bench.application.comparison", "_paired_bootstrap_ci95"),
        ("tool_eval_bench.cli.arg_validation", "_parse_backend_kwargs_dict"),
        ("tool_eval_bench.cli.arg_validation", "_build_extra_params"),
        ("tool_eval_bench.cli.held_out", "redact_result"),
        ("tool_eval_bench.cli.helpers", "with_config_fingerprint"),
        ("tool_eval_bench.cli.pressure", "_run_pressure_level"),
        ("tool_eval_bench.cli.server", "_is_model_listing"),
        ("tool_eval_bench.cli.server", "_probe_port"),
        ("tool_eval_bench.cli.server", "_headless_error"),
        ("tool_eval_bench.cli.server", "detect_backend_from_response"),
        ("tool_eval_bench.storage.db", "_sanitize_for_json"),
        ("tool_eval_bench.storage.db", "_SCHEMA_VERSION"),
        ("tool_eval_bench.storage.db", "_add_column"),
        ("tool_eval_bench.storage.db", "_json_dumps"),
        ("tool_eval_bench.storage.reports", "_render_run_context"),
        ("tool_eval_bench.storage.reports", "markdown_label"),
        ("tool_eval_bench.storage.reports", "report_filename"),
        ("tool_eval_bench.adapters.openai_compat", "RateLimitObserver"),
        ("tool_eval_bench.domain.review", "ReviewScope"),
        ("tool_eval_bench.web.app", "_sanitize_csv_cell"),
        ("tool_eval_bench.web.app", "_format_export_payload"),
        ("tool_eval_bench.web.app", "_MAX_DELETE_IDS"),
        ("tool_eval_bench.web.app", "_build_comparison_payload"),
        ("tool_eval_bench.cli.leaderboard", "_sanitize_csv_cell"),
        ("tool_eval_bench.web.sanitize", "is_sensitive_key"),
        ("tool_eval_bench.web.launcher", "probe_endpoint_models"),
    ]
    for module_name, attr in absent:
        mod = importlib.import_module(module_name)
        assert not hasattr(mod, attr), f"{module_name}.{attr} should stay removed"
