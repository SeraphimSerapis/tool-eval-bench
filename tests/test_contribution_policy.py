"""Tests for the pull-request contribution policy."""

from __future__ import annotations

import ast
import json
import subprocess
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from scripts.check_contribution import _git_files, evaluate_policy, main
from tool_eval_bench.utils.metadata import _GIT_REPOSITORY_ENV_VARS

MISSING_FRAGMENT = (
    "Runtime or packaging files changed without a changelog fragment. Add "
    "changelog.d/<issue-or-+slug>.<type>.md, update the unreleased fragment this change "
    "amends, or ask a maintainer to apply the skip-changelog label."
)


def _event(
    *,
    fork: bool = False,
    maintainer_can_modify: bool = True,
    labels: tuple[str, ...] = (),
) -> dict:
    head_repo = "contributor/tool-eval-bench" if fork else "owner/tool-eval-bench"
    return {
        "pull_request": {
            "maintainer_can_modify": maintainer_can_modify,
            "head": {"repo": {"full_name": head_repo}},
            "base": {"repo": {"full_name": "owner/tool-eval-bench"}},
            "labels": [{"name": label} for label in labels],
        }
    }


def _fragment(name: str = "123.fixed.md") -> str:
    return f"changelog.d/{name}"


def test_source_change_requires_test_and_changelog() -> None:
    errors = evaluate_policy(
        event=_event(),
        changed_files={"src/tool_eval_bench/runner/service.py"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == [
        "Production Python changed without a tests/** change. Add regression coverage or ask "
        "a maintainer to apply the tests-not-needed label.",
        MISSING_FRAGMENT,
    ]


def test_source_change_with_required_artifacts_passes() -> None:
    fragment = _fragment()

    errors = evaluate_policy(
        event=_event(),
        changed_files={
            "src/tool_eval_bench/runner/service.py",
            "tests/test_service.py",
            fragment,
        },
        written_files={fragment},
        fragment_contents={fragment: "Fixed it.\n"},
    )

    assert errors == []


def test_changelog_fragment_must_be_valid_and_nonempty() -> None:
    invalid = _fragment("notes.md")
    empty = _fragment("124.fixed.md")

    errors = evaluate_policy(
        event=_event(),
        changed_files={invalid, empty},
        written_files={invalid, empty},
        fragment_contents={invalid: "Notes.\n", empty: " \n"},
    )

    assert errors == [
        "Changelog fragment is empty: changelog.d/124.fixed.md.",
        "Invalid changelog fragment name: changelog.d/notes.md. Use "
        "<issue-or-PR-number>.<type>.md or +<slug>.<type>.md.",
    ]


def test_generated_changelog_edit_is_rejected() -> None:
    errors = evaluate_policy(
        event=_event(),
        changed_files={"CHANGELOG.md"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == [
        "CHANGELOG.md is generated. Revert that edit and add a changelog.d/ fragment instead."
    ]


def test_maintainer_labels_allow_deliberate_exceptions() -> None:
    errors = evaluate_policy(
        event=_event(labels=("tests-not-needed", "skip-changelog")),
        changed_files={"src/tool_eval_bench/domain/models.py", "CHANGELOG.md"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == []


def test_fork_pull_request_requires_maintainer_edits() -> None:
    errors = evaluate_policy(
        event=_event(fork=True, maintainer_can_modify=False),
        changed_files={"docs/example.md"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == [
        "Fork pull requests must enable 'Allow edits from maintainers'. Enable it in the pull "
        "request sidebar, then rerun this check."
    ]


def test_fork_with_maintainer_edits_and_same_repo_branch_pass() -> None:
    fork_errors = evaluate_policy(
        event=_event(fork=True, maintainer_can_modify=True),
        changed_files={"docs/example.md"},
        written_files=set(),
        fragment_contents={},
    )
    same_repo_errors = evaluate_policy(
        event=_event(fork=False, maintainer_can_modify=False),
        changed_files={"docs/example.md"},
        written_files=set(),
        fragment_contents={},
    )

    assert fork_errors == []
    assert same_repo_errors == []


@pytest.mark.parametrize(
    "runtime_file",
    [
        "pyproject.toml",
        "uv.lock",
        "MANIFEST.in",
        "Dockerfile",
        "docker-compose.yaml",
        ".env.example",
    ],
)
def test_packaging_change_requires_changelog_but_not_python_test(runtime_file: str) -> None:
    errors = evaluate_policy(
        event=_event(),
        changed_files={runtime_file},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == [MISSING_FRAGMENT]


def test_checked_in_packaging_and_container_files_are_covered_by_runtime_files() -> None:
    from scripts.check_contribution import RUNTIME_FILES

    repo_root = Path(__file__).parents[1]
    for filename in (
        ".env.example",
        "Dockerfile",
        "MANIFEST.in",
        "docker-compose.yaml",
        "pyproject.toml",
        "uv.lock",
    ):
        assert (repo_root / filename).is_file(), filename
        assert filename in RUNTIME_FILES


def test_bot_pull_request_is_exempt_from_mechanical_rules() -> None:
    event = _event()
    event["pull_request"]["user"] = {"login": "dependabot[bot]", "type": "Bot"}

    errors = evaluate_policy(
        event=event,
        changed_files={"uv.lock", "src/tool_eval_bench/runner/service.py"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == []


def test_bot_login_fallback_when_type_is_missing() -> None:
    event = _event()
    event["pull_request"]["user"] = {"login": "renovate[bot]"}

    errors = evaluate_policy(
        event=event,
        changed_files={"uv.lock"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == []


def test_bot_pull_request_still_needs_maintainer_edits_on_forks() -> None:
    event = _event(fork=True, maintainer_can_modify=False)
    event["pull_request"]["user"] = {"login": "dependabot[bot]", "type": "Bot"}

    errors = evaluate_policy(
        event=event,
        changed_files={"uv.lock"},
        written_files=set(),
        fragment_contents={},
    )

    assert errors == [
        "Fork pull requests must enable 'Allow edits from maintainers'. Enable it in the pull "
        "request sidebar, then rerun this check."
    ]


def test_closed_pull_request_skips_diff(tmp_path, capsys) -> None:
    event_path = tmp_path / "event.json"
    event_path.write_text(
        json.dumps({"pull_request": {"state": "closed", "labels": []}}),
        encoding="utf-8",
    )

    assert main(["--event-path", str(event_path), "--root", str(tmp_path)]) == 0
    assert "skipped" in capsys.readouterr().out


def test_git_files_missing_sha_reports_git_error(tmp_path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)

    with pytest.raises(SystemExit, match="Cannot diff"):
        _git_files(tmp_path, "0" * 40, "1" * 40, diff_filter="ACDMR")


@pytest.fixture(autouse=True)
def _isolated_from_outer_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    # A pre-push hook in a linked worktree exports GIT_DIR. Inherited, it would
    # point these temporary repositories, and main()'s git calls, at the real one.
    for name in _GIT_REPOSITORY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _git(repo: Path, *args: str) -> str:
    # Arguments are literals from this file; no shell and no outside input.
    result = subprocess.run(  # noqa: S603
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-verify", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _policy_args_after(
    tmp_path: Path,
    change: Callable[[Path], object],
    *,
    release_on_base: bool = False,
) -> list[str]:
    """Build a base with an unreleased fragment, commit ``change`` on a branch, return argv.

    The branch always changes src/ and tests/, so only the changelog rule decides
    the result. With ``release_on_base`` the base branch moves on and deletes the
    fragment, as ``towncrier build`` does at release.
    """
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "changelog.d").mkdir()
    (repo / "src" / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests" / "test_feature.py").write_text("def test_it(): pass\n", encoding="utf-8")
    (repo / "changelog.d" / "README.md").write_text("How fragments work.\n", encoding="utf-8")
    (repo / "changelog.d" / "+feature.added.md").write_text(
        "Added the feature.\n", encoding="utf-8"
    )
    _git(repo, "init", "-q")
    fork_point = _commit(repo, "base")
    base = fork_point
    if release_on_base:
        (repo / "changelog.d" / "+feature.added.md").unlink()
        base = _commit(repo, "release")
        _git(repo, "checkout", "-q", fork_point)

    (repo / "src" / "feature.py").write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "tests" / "test_feature.py").write_text("def test_it(): assert 1\n", encoding="utf-8")
    change(repo / "changelog.d")
    head = _commit(repo, "head")

    event = _event()
    event["pull_request"]["base"]["sha"] = base
    event["pull_request"]["head"]["sha"] = head
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    return ["--event-path", str(event_path), "--root", str(repo)]


def _edit_fragment(text: str) -> Callable[[Path], object]:
    return lambda changelog: (changelog / "+feature.added.md").write_text(text, encoding="utf-8")


def test_editing_an_unreleased_fragment_satisfies_the_changelog_rule(tmp_path, capsys) -> None:
    argv = _policy_args_after(tmp_path, _edit_fragment("Added the renamed feature.\n"))

    assert main(argv) == 0
    assert "Contributor policy passed." in capsys.readouterr().out


def test_renaming_a_fragment_counts_as_adding_it(tmp_path, capsys) -> None:
    def retype(changelog: Path) -> None:
        (changelog / "+feature.added.md").rename(changelog / "+feature.changed.md")

    assert main(_policy_args_after(tmp_path, retype)) == 0
    assert "Contributor policy passed." in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda changelog: None, id="untouched"),
        pytest.param(lambda changelog: (changelog / "+feature.added.md").unlink(), id="deleted"),
        pytest.param(_edit_fragment("Added   the feature.\n\n"), id="whitespace-only"),
        pytest.param(_edit_fragment("Added the feature.\r\n"), id="line-endings-only"),
        pytest.param(
            lambda changelog: (changelog / "README.md").write_text("Edited.\n", encoding="utf-8"),
            id="readme",
        ),
    ],
)
def test_fragment_changes_that_do_not_satisfy_the_changelog_rule(
    tmp_path, capsys, change: Callable[[Path], object]
) -> None:
    assert main(_policy_args_after(tmp_path, change)) == 1
    assert MISSING_FRAGMENT in capsys.readouterr().out


def test_emptying_an_unreleased_fragment_is_rejected(tmp_path, capsys) -> None:
    assert main(_policy_args_after(tmp_path, _edit_fragment(" \n"))) == 1
    assert "Changelog fragment is empty: changelog.d/+feature.added.md." in (
        capsys.readouterr().out
    )


def test_editing_a_fragment_released_since_the_branch_point_is_rejected(tmp_path, capsys) -> None:
    argv = _policy_args_after(
        tmp_path, _edit_fragment("Added the renamed feature.\n"), release_on_base=True
    )

    assert main(argv) == 1
    out = capsys.readouterr().out
    assert "Changelog fragment changelog.d/+feature.added.md was already released." in out
    assert MISSING_FRAGMENT in out


def test_moving_a_module_out_of_src_still_counts_as_a_source_change(tmp_path, capsys) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    base = _commit(repo, "base")
    (repo / "lib").mkdir()
    (repo / "src" / "feature.py").rename(repo / "lib" / "feature.py")
    head = _commit(repo, "move")
    event = _event()
    event["pull_request"]["base"]["sha"] = base
    event["pull_request"]["head"]["sha"] = head
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")

    assert main(["--event-path", str(event_path), "--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "Production Python changed without a tests/** change." in out
    assert MISSING_FRAGMENT in out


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


def test_workflows_enforce_hygiene_contracts() -> None:
    workflows_dir = Path(__file__).parents[1] / ".github" / "workflows"
    workflows = sorted(workflows_dir.glob("*.yml"))
    assert workflows

    violations: list[str] = []
    for path in workflows:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), path.name
        permissions = data.get("permissions")
        if not isinstance(permissions, dict):
            violations.append(f"{path.name}: missing top-level permissions mapping")
        else:
            for scope, level in permissions.items():
                if level != "read":
                    violations.append(
                        f"{path.name}: top-level permission {scope}={level!r} exceeds read-only"
                    )

        jobs = data.get("jobs")
        assert isinstance(jobs, dict) and jobs, path.name
        for job_name, job in jobs.items():
            assert isinstance(job, dict), f"{path.name}:{job_name}"
            timeout = job.get("timeout-minutes")
            if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
                violations.append(f"{path.name}:{job_name}: missing positive timeout-minutes")
            steps = job.get("steps", [])
            if not isinstance(steps, list):
                continue
            for step in _iter_workflow_steps(steps):
                uses = step.get("uses")
                if isinstance(uses, str) and uses.startswith("actions/checkout@"):
                    step_with = step.get("with")
                    persist = (
                        step_with.get("persist-credentials")
                        if isinstance(step_with, dict)
                        else None
                    )
                    if persist is not False:
                        violations.append(
                            f"{path.name}:{job_name}: checkout step lacks persist-credentials: false"
                        )

    assert violations == []


_MAIN_CONCURRENCY_GROUP = (
    "${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.run_id || github.ref }}"
)


def _triggers_push_to_main(workflow: dict[object, object]) -> bool:
    on_block = workflow.get("on", workflow.get(True))
    if not isinstance(on_block, dict):
        return False
    push = on_block.get("push")
    if not isinstance(push, dict):
        return False
    branches = push.get("branches")
    return isinstance(branches, list) and "main" in branches


def test_main_push_workflows_isolate_concurrency_per_run() -> None:
    workflows_dir = Path(__file__).parents[1] / ".github" / "workflows"
    main_push_workflows: set[str] = set()

    for path in sorted(workflows_dir.glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), path.name
        if not _triggers_push_to_main(data):
            continue
        main_push_workflows.add(path.name)

        concurrency = data.get("concurrency")
        assert isinstance(concurrency, dict), f"{path.name}: missing concurrency mapping"
        assert concurrency.get("group") == _MAIN_CONCURRENCY_GROUP, path.name

        on_block = data.get("on", data.get(True))
        assert isinstance(on_block, dict), path.name
        if "pull_request" in on_block:
            assert concurrency.get("cancel-in-progress") == "${{ github.ref != 'refs/heads/main' }}"
        else:
            assert concurrency.get("cancel-in-progress") is False

    assert {"ci.yml", "codeql.yml", "test-extended.yml"} <= main_push_workflows


def test_pyproject_configures_pytest_timeout() -> None:
    pyproject_path = Path(__file__).parents[1] / "pyproject.toml"
    with pyproject_path.open("rb") as file:
        data = tomllib.load(file)

    runtime_deps = data["project"]["dependencies"]
    dev_deps = data["project"]["optional-dependencies"]["dev"]
    assert not any(dep.startswith("pytest-timeout") for dep in runtime_deps)
    assert any(dep.startswith("pytest-timeout") for dep in dev_deps)

    timeout = data["tool"]["pytest"]["ini_options"].get("timeout")
    assert not isinstance(timeout, bool) and isinstance(timeout, int) and timeout == 60


def test_codeql_workflow_contracts() -> None:
    codeql_path = Path(__file__).parents[1] / ".github" / "workflows" / "codeql.yml"
    data = yaml.safe_load(codeql_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    jobs = data.get("jobs")
    assert isinstance(jobs, dict)

    expected = {
        "analyze": ("Analyze Python", "python", "/language:python"),
        "analyze-actions": ("Analyze Actions", "actions", "/language:actions"),
        "analyze-javascript": (
            "Analyze JavaScript",
            "javascript-typescript",
            "/language:javascript-typescript",
        ),
    }
    assert set(expected) <= set(jobs)

    categories: list[str] = []
    for job_id, (expected_name, expected_lang, expected_category) in expected.items():
        job = jobs[job_id]
        assert isinstance(job, dict), job_id
        assert job.get("name") == expected_name
        assert job.get("runs-on") == "ubuntu-latest"
        assert job.get("permissions") == {
            "security-events": "write",
            "actions": "read",
            "contents": "read",
        }

        steps = _iter_workflow_steps(job.get("steps", []))
        init_steps = [
            step
            for step in steps
            if isinstance(step.get("uses"), str)
            and str(step["uses"]).startswith("github/codeql-action/init@")
        ]
        analyze_steps = [
            step
            for step in steps
            if isinstance(step.get("uses"), str)
            and str(step["uses"]).startswith("github/codeql-action/analyze@")
        ]
        assert len(init_steps) == 1, job_id
        assert len(analyze_steps) == 1, job_id

        init_with = init_steps[0].get("with")
        analyze_with = analyze_steps[0].get("with")
        assert isinstance(init_with, dict) and isinstance(analyze_with, dict)
        assert init_with.get("languages") == expected_lang
        assert init_with.get("config-file") == "./.github/codeql/codeql-config.yml"
        assert analyze_with.get("category") == expected_category
        categories.append(str(analyze_with["category"]))

    assert len(categories) == len(set(categories))


def _is_binary_mode(call: ast.Call, mode_pos: int | None) -> bool:
    mode_arg: ast.expr | None = None
    for kw in call.keywords:
        if kw.arg == "mode":
            mode_arg = kw.value
            break
    if mode_arg is None and mode_pos is not None and len(call.args) > mode_pos:
        mode_arg = call.args[mode_pos]
    return (
        isinstance(mode_arg, ast.Constant)
        and isinstance(mode_arg.value, str)
        and "b" in mode_arg.value
    )


def _has_encoding(call: ast.Call, encoding_pos: int | None = None) -> bool:
    if any(kw.arg == "encoding" for kw in call.keywords):
        return True
    return encoding_pos is not None and len(call.args) > encoding_pos


def _has_truthy_text_flag(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg in ("text", "universal_newlines"):
            if isinstance(kw.value, ast.Constant):
                if bool(kw.value.value):
                    return True
            else:
                return True
    return False


_NON_TEXT_OPEN_MODULES = frozenset(
    {
        "bz2",
        "codecs",
        "gzip",
        "lzma",
        "os",
        "sqlite3",
        "tarfile",
        "urllib",
        "webbrowser",
        "zipfile",
    }
)
_SUBPROCESS_TEXT_FUNCS = frozenset({"Popen", "check_output", "run"})


def test_no_unencoded_text_or_subprocess_calls() -> None:
    repo_root = Path(__file__).parents[1]
    targets = sorted(
        [
            *repo_root.glob("src/**/*.py"),
            *repo_root.glob("scripts/*.py"),
            *repo_root.glob("tests/**/*.py"),
        ]
    )
    violations: list[str] = []

    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(repo_root).as_posix()
        subprocess_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
                for alias in node.names:
                    if alias.name in _SUBPROCESS_TEXT_FUNCS:
                        subprocess_aliases.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "open":
                if not _is_binary_mode(node, 1) and not _has_encoding(node, 3):
                    violations.append(f"{rel}:{node.lineno}: open() without encoding")
            elif isinstance(func, ast.Attribute) and func.attr == "open":
                if isinstance(func.value, ast.Name) and func.value.id in _NON_TEXT_OPEN_MODULES:
                    continue
                is_io_open = isinstance(func.value, ast.Name) and func.value.id == "io"
                mode_pos = 1 if is_io_open else 0
                enc_pos = 3 if is_io_open else 2
                if not _is_binary_mode(node, mode_pos) and not _has_encoding(node, enc_pos):
                    violations.append(f"{rel}:{node.lineno}: .open() without encoding")
            elif isinstance(func, ast.Attribute) and func.attr == "NamedTemporaryFile":
                mode_kw = next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
                if (
                    isinstance(mode_kw, ast.Constant)
                    and isinstance(mode_kw.value, str)
                    and "b" not in mode_kw.value
                    and not _has_encoding(node)
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: text NamedTemporaryFile() without encoding"
                    )
            elif isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
                enc_pos = 0 if func.attr == "read_text" else 1
                if not _has_encoding(node, enc_pos):
                    violations.append(f"{rel}:{node.lineno}: .{func.attr}() without encoding")
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in _SUBPROCESS_TEXT_FUNCS
                and isinstance(func.value, ast.Name)
                and func.value.id == "subprocess"
            ) or (isinstance(func, ast.Name) and func.id in subprocess_aliases):
                if _has_truthy_text_flag(node) and not _has_encoding(node):
                    violations.append(f"{rel}:{node.lineno}: subprocess text mode without encoding")

    assert violations == []


def test_no_bare_sqlite_connect_context_managers() -> None:
    repo_root = Path(__file__).parents[1]
    targets = sorted(
        [
            *repo_root.glob("src/**/*.py"),
            *repo_root.glob("scripts/*.py"),
            *repo_root.glob("tests/**/*.py"),
        ]
    )
    violations: list[str] = []

    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(repo_root).as_posix()
        connect_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
                for alias in node.names:
                    if alias.name == "connect":
                        connect_aliases.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if not isinstance(node, (ast.With, ast.AsyncWith)):
                continue
            for item in node.items:
                expr = item.context_expr
                if not isinstance(expr, ast.Call):
                    continue
                func = expr.func
                is_sqlite_connect = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "connect"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "sqlite3"
                ) or (isinstance(func, ast.Name) and func.id in connect_aliases)
                if is_sqlite_connect:
                    violations.append(
                        f"{rel}:{node.lineno}: wrap sqlite3.connect() in contextlib.closing()"
                    )

    assert violations == []


def test_layer_coverage_gate(tmp_path: Path) -> None:
    from scripts.check_module_coverage import LAYER_FLOORS, check_layer_coverage

    def make_entry(
        covered_lines: int, num_statements: int, covered_branches: int = 0, num_branches: int = 0
    ) -> dict[str, dict[str, int]]:
        return {
            "summary": {
                "covered_lines": covered_lines,
                "num_statements": num_statements,
                "covered_branches": covered_branches,
                "num_branches": num_branches,
            }
        }

    ok_files = {f"{prefix}mod.py": make_entry(100, 100) for prefix in LAYER_FLOORS}
    ok_path = tmp_path / "ok.json"
    ok_path.write_text(json.dumps({"files": ok_files}), encoding="utf-8")
    assert check_layer_coverage(ok_path) == []

    # Windows backslash paths normalize identically.
    win_path = tmp_path / "win.json"
    win_path.write_text(
        json.dumps({"files": {k.replace("/", "\\"): v for k, v in ok_files.items()}}),
        encoding="utf-8",
    )
    assert check_layer_coverage(win_path) == []

    # Weighted calculation catches a large low-coverage file even beside a tiny 100% file.
    bad_files = dict(ok_files)
    missing_prefix = next(iter(LAYER_FLOORS))
    bad_files.pop(f"{missing_prefix}mod.py")
    weighted_prefix = "src/tool_eval_bench/runner/"
    bad_files[f"{weighted_prefix}tiny.py"] = make_entry(1, 1)
    bad_files[f"{weighted_prefix}mod.py"] = make_entry(90, 100, 0, 10)
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"files": bad_files}), encoding="utf-8")
    failures = check_layer_coverage(bad_path)
    assert f"{missing_prefix}: absent from coverage report" in failures
    assert any(failure.startswith(f"{weighted_prefix}:") for failure in failures)


def test_all_runtime_modules_are_guarded_by_coverage_floors() -> None:
    """Every non-excluded runtime module under src/tool_eval_bench/ has a module or layer floor."""
    from scripts.check_module_coverage import LAYER_FLOORS, MODULE_FLOORS

    repo_root = Path(__file__).parents[1]
    with (repo_root / "pyproject.toml").open("rb") as file:
        pyproject = tomllib.load(file)
    omitted = {
        entry.replace("\\", "/") for entry in pyproject["tool"]["coverage"]["run"].get("omit", [])
    }
    excluded_files = omitted | {"src/tool_eval_bench/_version.py"}
    excluded_names = {"__init__.py", "__main__.py"}

    unguarded: list[str] = []
    for path in sorted((repo_root / "src" / "tool_eval_bench").rglob("*.py")):
        if path.name in excluded_names:
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel in excluded_files:
            continue
        if rel in MODULE_FLOORS or any(rel.startswith(prefix) for prefix in LAYER_FLOORS):
            continue
        unguarded.append(rel)

    assert unguarded == [], f"Runtime modules without coverage floors: {unguarded}"


def test_live_canary_uses_uv_lock_and_exceeds_global_timeout() -> None:
    from tests import test_live_canary

    wf_path = Path(__file__).parents[1] / ".github" / "workflows" / "live-canary.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = _iter_workflow_steps(data["jobs"]["live-canary"]["steps"])
    uses_list = [str(step.get("uses", "")) for step in steps]
    runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert any(
        u.startswith("astral-sh/setup-uv@")
        and len(u.split("@", 1)[1]) == 40
        and all(c in "0123456789abcdef" for c in u.split("@", 1)[1])
        for u in uses_list
    )
    assert "uv sync --locked" in runs
    assert "uv run pytest" in runs
    assert "pip install" not in runs

    fn = test_live_canary.test_live_canary_covers_tool_safety_and_artifact_paths
    marks = getattr(fn, "pytestmark", [])
    timeout_marks = [m for m in marks if m.name == "timeout"]
    assert timeout_marks, "live canary must declare @pytest.mark.timeout(...)"
    timeout_val = (
        timeout_marks[0].args[0]
        if timeout_marks[0].args
        else timeout_marks[0].kwargs.get("timeout")
    )
    assert isinstance(timeout_val, (int, float)) and timeout_val > 60


def test_workflows_pin_third_party_actions_and_contributor_policy_checkout() -> None:
    workflows_dir = Path(__file__).parents[1] / ".github" / "workflows"
    workflows = sorted(workflows_dir.glob("*.yml"))
    assert workflows

    first_party_prefixes = ("actions/", "github/", "./")
    hex_chars = frozenset("0123456789abcdef")
    checked_third_party: list[str] = []
    violations: list[str] = []

    def _check_uses(location: str, uses: object) -> None:
        if not isinstance(uses, str) or uses.startswith(first_party_prefixes):
            return
        checked_third_party.append(f"{location}: {uses}")
        if "@" not in uses:
            violations.append(f"{location}: third-party action {uses!r} lacks @<sha>")
            return
        ref = uses.split("@", 1)[1]
        if len(ref) != 40 or not all(ch in hex_chars for ch in ref):
            violations.append(
                f"{location}: third-party action {uses!r} is not pinned to a 40-char commit SHA"
            )

    for path in workflows:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), path.name
        jobs = data.get("jobs", {})
        assert isinstance(jobs, dict)
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            _check_uses(f"{path.name}:{job_name}", job.get("uses"))
            steps = job.get("steps", [])
            if not isinstance(steps, list):
                continue
            for step in _iter_workflow_steps(steps):
                _check_uses(f"{path.name}:{job_name}", step.get("uses"))

    assert checked_third_party, "expected at least one third-party GitHub Action across workflows"
    assert violations == []

    policy_wf = yaml.safe_load(
        (workflows_dir / "contributor-policy.yml").read_text(encoding="utf-8")
    )
    policy_steps = _iter_workflow_steps(policy_wf["jobs"]["contributor-policy"]["steps"])
    checkout_steps = [
        step
        for step in policy_steps
        if isinstance(step.get("uses"), str) and step["uses"].startswith("actions/checkout@")
    ]
    assert len(checkout_steps) == 1
    checkout_with = checkout_steps[0].get("with")
    assert isinstance(checkout_with, dict)
    assert checkout_with.get("fetch-depth") == 0
    assert checkout_with.get("persist-credentials") is False
    for step in policy_steps:
        run_cmd = str(step.get("run", ""))
        assert "refs/pull/" not in run_cmd
        assert "git fetch" not in run_cmd
