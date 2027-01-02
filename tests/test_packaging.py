"""Container and distribution packaging contracts that do not require Docker at test time."""

from __future__ import annotations

import fnmatch
import re
import tomllib
from pathlib import Path
from subprocess import run
from typing import Any

import pytest

from tool_eval_bench.utils.metadata import _git_env_without_repository

ROOT = Path(__file__).parents[1]


def _iter_workflow_steps(steps: list[object]) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        found.append(step)
        nested = step.get("parallel")
        if isinstance(nested, list):
            found.extend(_iter_workflow_steps(nested))
    return found


def test_bundled_yaml_scenarios_are_declared_as_package_data() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)

    package_data = config["tool"]["setuptools"]["package-data"]["tool_eval_bench"]

    assert "evals/yaml_scenarios/*.yaml" in package_data
    assert (ROOT / "src/tool_eval_bench/evals/yaml_scenarios/weather.yaml").is_file()


def test_all_seven_package_data_groups_are_declared_and_cover_tracked_assets() -> None:
    from tool_eval_bench.evals.locales import SUPPORTED_LOCALES
    from tool_eval_bench.plugins.toolscale.catalog import BUILTIN_CATALOG_VERSION
    from tool_eval_bench.storage.reports.card._fonts import font_file_names
    from tool_eval_bench.web.app import _STATIC_MIME_TYPES

    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)

    package_data = config["tool"]["setuptools"]["package-data"]["tool_eval_bench"]
    expected_globs = {
        "evals/yaml_scenarios/*.yaml",
        "evals/locales/*.json",
        "plugins/decision/vendor/typed_decisions/*",
        "plugins/toolscale/catalog/*.json",
        "web/static/*",
        "py.typed",
        "storage/reports/card/fonts/*.ttf",
        "storage/reports/card/fonts/*.txt",
    }
    assert expected_globs <= set(package_data)

    pkg_root = ROOT / "src" / "tool_eval_bench"
    for pattern in package_data:
        matches = [p for p in pkg_root.glob(pattern) if p.is_file()]
        assert matches, f"declared package-data glob matches no files: {pattern}"

    expected_files = [
        "evals/yaml_scenarios/chained_lookup.yaml",
        "evals/yaml_scenarios/no_tool_needed.yaml",
        "evals/yaml_scenarios/weather.yaml",
        *(f"evals/locales/{locale}.json" for locale in SUPPORTED_LOCALES),
        "plugins/decision/vendor/typed_decisions/LICENSE",
        "plugins/decision/vendor/typed_decisions/NOTICE",
        "plugins/decision/vendor/typed_decisions/manifest.json",
        "plugins/decision/vendor/typed_decisions/test.jsonl.gz",
        f"plugins/toolscale/catalog/v{BUILTIN_CATALOG_VERSION}.json",
        *(f"web/static/{name}" for name in _STATIC_MIME_TYPES),
        "py.typed",
        *(f"storage/reports/card/fonts/{name}" for name in font_file_names()),
        "storage/reports/card/fonts/Inter-OFL.txt",
        "storage/reports/card/fonts/JetBrainsMono-OFL.txt",
        "storage/reports/card/fonts/SOURCES.txt",
    ]
    for rel in expected_files:
        assert (pkg_root / rel).is_file(), f"missing bundled package asset: {rel}"

    tracked = run(  # noqa: S603 -- fixed git executable and repository-local path
        ["git", "-C", str(ROOT), "ls-files", "src/tool_eval_bench"],
        check=True,
        capture_output=True,
        env=_git_env_without_repository(),
        text=True,
        encoding="utf-8",
    )
    prefix = "src/tool_eval_bench/"
    uncovered = [
        rel
        for path in tracked.stdout.splitlines()
        if path.startswith(prefix)
        and not path.endswith(".py")
        and not any(
            fnmatch.fnmatchcase(rel := path.removeprefix(prefix), pattern)
            for pattern in package_data
        )
    ]
    assert uncovered == [], f"tracked non-.py assets omitted from package-data: {uncovered}"


def test_build_backend_supports_declared_spdx_license_expression() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)

    assert "setuptools>=77" in config["build-system"]["requires"]
    assert config["project"]["license"] == "MIT"


def test_docker_build_uses_git_only_in_the_builder_stage() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM python:3.12-slim@sha256:" in dockerfile
    assert dockerfile.count("python:3.12-slim@sha256:") == 2
    assert "FROM ghcr.io/astral-sh/uv:0.10.8@sha256:" in dockerfile
    assert "COPY .git ./.git" in dockerfile
    assert "COPY pyproject.toml uv.lock README.md ./" in dockerfile
    assert "uv sync --locked --no-dev --no-editable" in dockerfile
    assert "ARG BUILD_VERSION" in dockerfile
    assert "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TOOL_EVAL_BENCH" in dockerfile
    assert "COPY --from=build /opt/venv /opt/venv" in dockerfile
    assert "COPY --from=build /build/.git" not in dockerfile


def test_docker_runtime_is_unprivileged_and_owns_its_unmounted_outputs() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "USER tool-eval" in dockerfile
    assert "install -d --owner=tool-eval --group=tool-eval /app/data /app/runs" in dockerfile
    assert 'VOLUME ["/app/data", "/app/runs"]' in dockerfile


def test_docker_context_keeps_git_metadata_available_to_the_builder() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert ".git" not in ignored


def test_docker_context_excludes_host_build_artifacts() -> None:
    ignored = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    expected = {
        "dist/",
        "build/",
        "*.egg-info",
        "**/*.egg-info",
        "src/tool_eval_bench/_version.py",
    }
    assert expected <= ignored


def test_lockfile_is_tracked_and_not_ignored(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert "uv.lock" not in ignored
    assert (ROOT / "uv.lock").is_file()
    monkeypatch.setenv("GIT_DIR", str(ROOT / "not-the-repository"))
    tracked = run(  # noqa: S603 -- fixed git executable and repository-local path
        ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", "uv.lock"],
        check=False,
        capture_output=True,
        env=_git_env_without_repository(),
        text=True,
        encoding="utf-8",
    )
    assert tracked.returncode == 0, tracked.stderr


def test_compose_persists_reports_and_sqlite_history() -> None:
    compose = (ROOT / "docker-compose.yaml").read_text(encoding="utf-8")

    assert "./runs:/app/runs" in compose
    assert "./data:/app/data" in compose
    assert (
        'user: "${LOCAL_UID:?set LOCAL_UID to id -u}:${LOCAL_GID:?set LOCAL_GID to id -g}"'
        in compose
    )


def _manifest_commands(command: str) -> set[str]:
    lines = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    return {
        argument
        for line in lines
        if line.split(maxsplit=1)[:1] == [command]
        for argument in line.split()[1:]
    }


def test_sdist_drops_every_tracked_top_level_directory_but_src() -> None:
    # setuptools-scm adds every tracked file, so a new top-level directory
    # ships in the sdist unless MANIFEST.in prunes it.
    listed = run(  # noqa: S603 -- fixed git executable and repository-local path
        ["git", "-C", str(ROOT), "ls-files"],
        check=True,
        capture_output=True,
        env=_git_env_without_repository(),
        text=True,
        encoding="utf-8",
    )
    directories = {path.split("/")[0] for path in listed.stdout.splitlines() if "/" in path}

    assert "src" in directories
    assert directories - {"src"} == _manifest_commands("prune")


def test_sdist_keeps_the_files_a_source_build_reads() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    assert "*" in _manifest_commands("exclude")
    assert {"pyproject.toml", project["readme"], "LICENSE"} <= _manifest_commands("include")
    assert "src" not in _manifest_commands("prune")


class TestVersionConsistency:
    def test_init_version_is_pep440(self) -> None:
        from tool_eval_bench import __version__

        assert re.fullmatch(r"\d+\.\d+\.\d+(\.[a-z0-9]+)*(\+[a-zA-Z0-9.]+)?", __version__), (
            f"Not a PEP 440 version: {__version__}"
        )

    def test_version_is_derived_from_git_not_hardcoded(self) -> None:
        from tool_eval_bench import __version__

        pyproject = ROOT / "pyproject.toml"
        with pyproject.open("rb") as f:
            data = tomllib.load(f)
        assert "version" in data["project"]["dynamic"]
        assert "version" not in data["project"]
        assert "setuptools_scm" in data["tool"]
        if ".dev" not in __version__:
            pytest.skip("this is a tagged release build")
        assert "+g" in __version__, f"Dev build must identify its commit, got {__version__}"


def test_packaging_and_release_workflows_validate_sdist_and_prereleases() -> None:
    import yaml

    wf_dir = ROOT / ".github" / "workflows"
    ci = yaml.safe_load((wf_dir / "ci.yml").read_text(encoding="utf-8"))
    release = yaml.safe_load((wf_dir / "release.yml").read_text(encoding="utf-8"))
    publish = yaml.safe_load((wf_dir / "publish-pypi.yml").read_text(encoding="utf-8"))

    # PR packaging job builds both sdist and wheel (not --wheel only) before twine check.
    pkg_steps = _iter_workflow_steps(ci["jobs"]["packaging"]["steps"])
    pkg_runs = "\n".join(str(step.get("run", "")) for step in pkg_steps)
    assert "uv build --wheel" not in pkg_runs
    assert "uv build" in pkg_runs
    assert ".tar.gz" in pkg_runs and ".whl" in pkg_runs
    assert "twine check --strict dist/*" in pkg_runs

    # release.yml mirrors publish-pypi.yml dual-artifact checks and sets --prerelease for a/b/rc tags.
    for wf_name, wf in (("release.yml", release), ("publish-pypi.yml", publish)):
        build_runs = "\n".join(
            str(step.get("run", "")) for step in _iter_workflow_steps(wf["jobs"]["build"]["steps"])
        )
        assert ".tar.gz" in build_runs and ".whl" in build_runs, wf_name
        assert 'test "${#built[@]}" -eq 2' in build_runs, wf_name

    assert "prerelease" in release["jobs"]["build"].get("outputs", {})
    draft_runs = "\n".join(
        str(step.get("run", ""))
        for step in _iter_workflow_steps(release["jobs"]["draft-release"]["steps"])
    )
    assert "--prerelease" in draft_runs


def test_packaging_workflows_share_uv_tooling_sdist_smoke_tests_and_upload_guards() -> None:
    import yaml

    wf_dir = ROOT / ".github" / "workflows"
    workflows = {
        "ci.yml": (
            yaml.safe_load((wf_dir / "ci.yml").read_text(encoding="utf-8")),
            "packaging",
        ),
        "release.yml": (
            yaml.safe_load((wf_dir / "release.yml").read_text(encoding="utf-8")),
            "build",
        ),
        "publish-pypi.yml": (
            yaml.safe_load((wf_dir / "publish-pypi.yml").read_text(encoding="utf-8")),
            "build",
        ),
    }

    uv_pins: dict[str, tuple[str, str]] = {}
    for wf_name, (wf, job_name) in workflows.items():
        steps = _iter_workflow_steps(wf["jobs"][job_name]["steps"])
        uv_steps = [
            step
            for step in steps
            if isinstance(step.get("uses"), str)
            and str(step["uses"]).startswith("astral-sh/setup-uv@")
        ]
        assert len(uv_steps) == 1, f"{wf_name}:{job_name} must install uv via astral-sh/setup-uv"
        uses_ref = str(uv_steps[0]["uses"])
        sha = uses_ref.split("@", 1)[1]
        assert re.fullmatch(r"[0-9a-f]{40}", sha), f"{wf_name}: setup-uv must be SHA-pinned"
        uv_with = uv_steps[0].get("with")
        assert isinstance(uv_with, dict), wf_name
        assert uv_with.get("save-cache") is False, wf_name
        version = uv_with.get("version")
        assert isinstance(version, str) and version, wf_name
        uv_pins[wf_name] = (uses_ref, version)

        runs = "\n".join(str(step.get("run", "")) for step in steps)
        assert "uv build" in runs, wf_name
        assert "uv run --no-project --with twine python -m twine check --strict dist/*" in runs, (
            wf_name
        )
        assert "python -m pip install" not in runs, wf_name
        assert "python -m build" not in runs, wf_name
        assert "python -m venv" not in runs, wf_name

        wheel_match = re.search(
            r"uv pip install --python (\S+)/bin/python dist/\*\.whl",
            runs,
        )
        sdist_match = re.search(
            r"uv pip install --python (\S+)/bin/python dist/\*\.tar\.gz",
            runs,
        )
        assert wheel_match is not None, f"{wf_name} missing wheel smoke install"
        assert sdist_match is not None, f"{wf_name} missing sdist smoke install"
        wheel_venv = wheel_match.group(1)
        sdist_venv = sdist_match.group(1)
        assert wheel_venv != sdist_venv, (
            f"{wf_name} must smoke-test wheel and sdist in separate venvs"
        )
        for label, venv in (("wheel", wheel_venv), ("sdist", sdist_venv)):
            assert f"uv venv --python 3.13 {venv}" in runs, f"{wf_name} missing {label} venv"
            assert f"uv pip check --python {venv}/bin/python" in runs, (
                f"{wf_name} missing {label} pip check"
            )
            assert f"{venv}/bin/python scripts/smoke_test_wheel.py" in runs, (
                f"{wf_name} missing {label} smoke_test_wheel invocation"
            )

    # All three workflows stay pinned to the exact same setup-uv SHA and version as ci.yml.
    assert len(set(uv_pins.values())) == 1, f"setup-uv drift across workflows: {uv_pins}"

    # Release and PyPI upload-artifact steps must fail closed when expected outputs are absent.
    expected_uploads = {
        "release.yml": {"dist", "release-notes"},
        "publish-pypi.yml": {"python-dist"},
    }
    for wf_name, expected_names in expected_uploads.items():
        wf, job_name = workflows[wf_name]
        upload_steps = [
            step
            for step in _iter_workflow_steps(wf["jobs"][job_name]["steps"])
            if isinstance(step.get("uses"), str)
            and str(step["uses"]).startswith("actions/upload-artifact@")
        ]
        found_names: set[str] = set()
        for step in upload_steps:
            step_with = step.get("with")
            assert isinstance(step_with, dict), wf_name
            name = step_with.get("name")
            assert isinstance(name, str) and name, wf_name
            found_names.add(name)
            assert step_with.get("if-no-files-found") == "error", (
                f"{wf_name} upload-artifact {name!r} must set if-no-files-found: error"
            )
        assert expected_names <= found_names, f"{wf_name} uploads: {found_names}"


def test_packaging_ci_does_not_race_docker_and_uv_build() -> None:
    import yaml

    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    raw_steps = ci["jobs"]["packaging"]["steps"]
    all_steps = _iter_workflow_steps(raw_steps)

    assert any("docker build" in str(step.get("run", "")) for step in all_steps)
    assert any("uv build" in str(step.get("run", "")) for step in all_steps)

    def _parallel_groups(steps: list[object]) -> list[list[dict[str, object]]]:
        groups: list[list[dict[str, object]]] = []
        for step in steps:
            if not isinstance(step, dict):
                continue
            nested = step.get("parallel")
            if isinstance(nested, list):
                groups.append(_iter_workflow_steps(nested))
                groups.extend(_parallel_groups(nested))
        return groups

    for group in _parallel_groups(raw_steps):
        runs = "\n".join(str(step.get("run", "")) for step in group)
        assert not ("docker build" in runs and "uv build" in runs), (
            "ci.yml:packaging must not run `docker build` and `uv build` concurrently "
            "in the same working tree"
        )


def test_smoke_test_wheel_verifies_all_seven_asset_groups() -> None:
    import scripts.smoke_test_wheel as smoke_mod
    from tool_eval_bench.evals.locales import SUPPORTED_LOCALES
    from tool_eval_bench.storage.reports.card._fonts import font_file_names
    from tool_eval_bench.web.app import _STATIC_MIME_TYPES

    assert smoke_mod._declared_web_static_assets() == tuple(sorted(_STATIC_MIME_TYPES))

    counts = smoke_mod._check_bundled_assets()
    assert counts["yaml_scenarios"] >= 3
    assert counts["locales"] == len(SUPPORTED_LOCALES)
    assert counts["decision_cases"] > 0
    assert counts["toolscale_tools"] > 0
    assert counts["web_assets"] == len(_STATIC_MIME_TYPES)
    assert counts["card_fonts"] == len(font_file_names())


@pytest.mark.parametrize(
    ("target_package", "missing_parts", "expected_error"),
    [
        pytest.param(
            "tool_eval_bench.evals.yaml_scenarios",
            ("weather.yaml",),
            "YAML",
            id="yaml-scenarios",
        ),
        pytest.param(
            "tool_eval_bench.evals.locales",
            ("de.json",),
            "locale",
            id="locales",
        ),
        pytest.param(
            "tool_eval_bench.plugins.decision",
            ("vendor", "typed_decisions", "NOTICE"),
            "typed_decisions",
            id="decision-vendor",
        ),
        pytest.param(
            "tool_eval_bench.plugins.toolscale",
            ("catalog", "v1.json"),
            "toolscale catalog",
            id="toolscale-catalog",
        ),
        pytest.param(
            "tool_eval_bench.web.static",
            ("app.js",),
            "web static",
            id="web-static",
        ),
        pytest.param(
            "tool_eval_bench",
            ("py.typed",),
            "py.typed",
            id="py-typed",
        ),
        pytest.param(
            "tool_eval_bench.storage.reports.card",
            ("fonts", "Inter-OFL.txt"),
            "card font",
            id="card-fonts",
        ),
    ],
)
def test_smoke_test_wheel_fails_when_any_package_data_group_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    target_package: str,
    missing_parts: tuple[str, ...],
    expected_error: str,
) -> None:
    import scripts.smoke_test_wheel as smoke_mod

    real_files = smoke_mod.files

    class _MissingFile:
        def is_file(self) -> bool:
            return False

        def read_bytes(self) -> bytes:
            raise FileNotFoundError("simulated missing asset")

    class _FilteredTraversable:
        def __init__(self, inner: Any, prefix: tuple[str, ...] = ()) -> None:
            self._inner = inner
            self._prefix = prefix

        def joinpath(self, *descendants: str) -> Any:
            next_prefix = (*self._prefix, *descendants)
            if next_prefix == missing_parts:
                return _MissingFile()
            return _FilteredTraversable(self._inner.joinpath(*descendants), next_prefix)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    def _patched_files(package: str) -> Any:
        traversable = real_files(package)
        if package == target_package:
            return _FilteredTraversable(traversable)
        return traversable

    monkeypatch.setattr(smoke_mod, "files", _patched_files)

    with pytest.raises(SystemExit, match=expected_error):
        smoke_mod._check_bundled_assets()


def test_release_and_contributing_docs_match_sdist_and_bundled_asset_smoke_checks() -> None:
    import scripts.smoke_test_wheel as smoke_mod

    releasing = (ROOT / "RELEASING.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    # Local smoke-test instructions cover both wheel and sdist in separate clean venvs.
    wheel_match = re.search(
        r"uv pip install --python (\S+)/bin/python dist/\*\.whl",
        releasing,
    )
    sdist_match = re.search(
        r"uv pip install --python (\S+)/bin/python dist/\*\.tar\.gz",
        releasing,
    )
    assert wheel_match is not None, "RELEASING.md missing wheel smoke-test install"
    assert sdist_match is not None, "RELEASING.md missing sdist smoke-test install"
    wheel_venv = wheel_match.group(1)
    sdist_venv = sdist_match.group(1)
    assert wheel_venv != sdist_venv, "RELEASING.md must use distinct venvs for wheel and sdist"
    for label, venv in (("wheel", wheel_venv), ("sdist", sdist_venv)):
        assert re.search(rf"uv venv(?:\s+--python\s+\S+)?\s+{re.escape(venv)}\b", releasing), (
            f"RELEASING.md missing {label} venv creation"
        )
        assert f"uv pip check --python {venv}/bin/python" in releasing, (
            f"RELEASING.md missing {label} pip check"
        )
        assert f"{venv}/bin/python scripts/smoke_test_wheel.py" in releasing, (
            f"RELEASING.md missing {label} smoke_test_wheel.py invocation"
        )

    # Workflow summary reflects both wheel and sdist smoke tests (not wheel-only).
    assert "smoke-tests the wheel in a clean environment" not in releasing
    assert re.search(
        r"smoke-tests\s+both\s+the\s+wheel\s+and\s+sdist\s+in\s+separate\s+clean\s+environments",
        releasing,
    ), "RELEASING.md release.yml summary must mention both wheel and sdist smoke tests"

    # RELEASING.md documents all 7 package-data groups validated by scripts/smoke_test_wheel.py.
    assert "all 7 package-data groups" in releasing
    required_asset_mentions = (
        "tool_eval_bench.evals.yaml_scenarios",
        *smoke_mod._BUNDLED_YAML_FILES,
        "tool_eval_bench.evals.locales",
        "SUPPORTED_LOCALES",
        "typed_decisions",
        *smoke_mod._DECISION_VENDOR_FILES,
        "toolscale",
        "BUILTIN_CATALOG_VERSION",
        "tool_eval_bench.web.static",
        "_STATIC_MIME_TYPES",
        "py.typed",
        "font_file_names()",
        *smoke_mod._FONT_LICENCES,
    )
    missing_mentions = [token for token in required_asset_mentions if token not in releasing]
    assert not missing_mentions, f"RELEASING.md omits bundled asset checks: {missing_mentions}"

    # CONTRIBUTING.md describes PR packaging checks as covering Docker, wheel, and sdist.
    assert "Docker/wheel packaging checks" not in contributing
    assert re.search(
        r"Docker,\s+wheel,\s+and\s+sdist\s+packaging\s+checks",
        contributing,
    ), "CONTRIBUTING.md must describe Docker, wheel, and sdist packaging checks"


def test_hf_optional_dependency_and_lockfile_pin_patched_pyarrow() -> None:
    """Keep pyarrow >= 26.0.1 in [hf] and uv.lock (Brotli decoder CVE-2026-111497)."""
    with (ROOT / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)
    hf_deps = pyproject["project"]["optional-dependencies"]["hf"]
    assert "pyarrow>=26.0.1" in hf_deps

    with (ROOT / "uv.lock").open("rb") as fh:
        lock = tomllib.load(fh)
    pyarrow_versions = [
        pkg["version"] for pkg in lock.get("package", []) if pkg.get("name") == "pyarrow"
    ]
    assert pyarrow_versions, "pyarrow missing from uv.lock"
    for ver in pyarrow_versions:
        parts = tuple(int(p) for p in ver.split(".")[:3])
        assert parts >= (26, 0, 1), f"uv.lock resolves vulnerable pyarrow {ver}"


def test_smoke_test_wheel_handles_cp1252_and_strips_force_color(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sys

    import scripts.smoke_test_wheel as smoke_mod

    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    monkeypatch.setenv("FORCE_COLOR", "1")
    proc = smoke_mod._run_cli(
        Path(sys.executable),
        "-c",
        (
            "import os, sys; "
            "assert os.environ.get('PYTHONIOENCODING') == 'utf-8'; "
            "assert 'FORCE_COLOR' not in os.environ; "
            "print('help — detail ↳ ok')"
        ),
    )
    assert proc.returncode == 0, proc.stderr
    assert "help — detail ↳ ok" in proc.stdout

    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "FORCE_COLOR": "1"}
    smoke_proc = run(  # noqa: S603 -- fixed Python interpreter and repo script path
        [sys.executable, str(ROOT / "scripts" / "smoke_test_wheel.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert smoke_proc.returncode == 0, smoke_proc.stderr
    assert "package smoke test passed:" in smoke_proc.stdout


def test_release_notes_writes_utf8_under_cp1252_and_text_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import os
    import sys

    import scripts.release_notes as release_notes_mod

    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n\n## [9.9.9] — 2026-05-01\n\n- Fixed `↳` audit arrow & em dash — ok ✅\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    proc = run(  # noqa: S603 -- fixed Python interpreter and repo script path
        [
            sys.executable,
            str(ROOT / "scripts" / "release_notes.py"),
            "9.9.9",
            "--changelog",
            str(changelog),
        ],
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert proc.stdout.decode("utf-8").strip() == "- Fixed `↳` audit arrow & em dash — ok ✅"

    buf = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buf, encoding="cp1252"))
    monkeypatch.setattr(sys, "argv", ["release_notes.py", "9.9.9", "--changelog", str(changelog)])
    assert release_notes_mod.main() == 0
    assert buf.getvalue().decode("utf-8").strip() == "- Fixed `↳` audit arrow & em dash — ok ✅"

    text_out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", text_out)
    monkeypatch.setattr(sys, "argv", ["release_notes.py", "9.9.9", "--changelog", str(changelog)])
    assert release_notes_mod.main() == 0
    assert text_out.getvalue().strip() == "- Fixed `↳` audit arrow & em dash — ok ✅"
