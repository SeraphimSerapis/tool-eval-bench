"""Container packaging contracts that do not require Docker at test time."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from subprocess import run

import pytest

from tool_eval_bench.utils.metadata import _git_env_without_repository

ROOT = Path(__file__).parents[1]


def test_bundled_yaml_scenarios_are_declared_as_package_data() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)

    package_data = config["tool"]["setuptools"]["package-data"]["tool_eval_bench"]

    assert "evals/yaml_scenarios/*.yaml" in package_data
    assert (ROOT / "src/tool_eval_bench/evals/yaml_scenarios/weather.yaml").is_file()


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
    pkg_steps: list[dict[str, object]] = []
    for step in ci["jobs"]["packaging"]["steps"]:
        if isinstance(step, dict):
            pkg_steps.append(step)
            if isinstance(step.get("parallel"), list):
                pkg_steps.extend(sub for sub in step["parallel"] if isinstance(sub, dict))
    pkg_runs = "\n".join(str(step.get("run", "")) for step in pkg_steps)
    assert "uv build --wheel" not in pkg_runs
    assert "uv build" in pkg_runs
    assert ".tar.gz" in pkg_runs and ".whl" in pkg_runs
    assert "twine check --strict dist/*" in pkg_runs

    # release.yml mirrors publish-pypi.yml dual-artifact checks and sets --prerelease for a/b/rc tags.
    for wf_name, wf in (("release.yml", release), ("publish-pypi.yml", publish)):
        build_runs = "\n".join(
            str(step.get("run", ""))
            for step in wf["jobs"]["build"]["steps"]
            if isinstance(step, dict)
        )
        assert ".tar.gz" in build_runs and ".whl" in build_runs, wf_name
        assert 'test "${#built[@]}" -eq 2' in build_runs, wf_name

    assert "prerelease" in release["jobs"]["build"].get("outputs", {})
    draft_runs = "\n".join(
        str(step.get("run", ""))
        for step in release["jobs"]["draft-release"]["steps"]
        if isinstance(step, dict)
    )
    assert "--prerelease" in draft_runs
