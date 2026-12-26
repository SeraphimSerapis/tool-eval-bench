# Releasing tool-eval-bench

Checklist for publishing a new release.

## Pre-release

1. **Do not edit any version string.** Versions derive from git tags via `setuptools-scm`
   (`pyproject.toml` `dynamic = ["version"]`). Tagging in the Tagging section sets the version.

2. **Build the changelog from its fragments** (`towncrier` is invoked via `uvx` or an installed tool
   since it is not part of `[dev]`):
   ```bash
   uvx towncrier build --draft --version X.Y.Z   # preview, writes nothing
   uvx towncrier build --version X.Y.Z           # writes CHANGELOG.md and deletes fragments
   ```

   This inserts a dated `## [X.Y.Z]` release section into `CHANGELOG.md` and deletes the consumed
   files in `changelog.d/`. Review the draft before writing.

3. **Lint, format, type-check, and run the randomized suite:**
   ```bash
   .venv/bin/ruff check .
   .venv/bin/ruff format --check .
   .venv/bin/mypy
   for f in src/tool_eval_bench/web/static/*.js; do node --check "$f" || exit 1; done
   for seed in 104729 130363 155921; do
     env -u FORCE_COLOR .venv/bin/python -m pytest tests/ \
       --ignore=tests/test_llama_benchy.py -m "not live" \
       --randomly-seed="$seed"
   done
   ```

4. **Run coverage, per-module floors, and the `llama-benchy` integration:**
   ```bash
   uv sync --locked --extra dev --extra perf --extra card

   env -u FORCE_COLOR .venv/bin/python -m pytest tests/ \
     --ignore=tests/test_llama_benchy.py -m "not live" \
     --randomly-seed=104729 --cov=tool_eval_bench \
     --cov-report=term-missing --cov-report=json --cov-fail-under=80
   .venv/bin/python scripts/check_module_coverage.py coverage.json

   COVERAGE_FILE=.coverage.perf env -u FORCE_COLOR .venv/bin/python -m pytest \
     tests/test_llama_benchy.py tests/test_llama_benchy_redaction.py \
     -m "not live" --randomly-seed=181081 \
     --cov=tool_eval_bench.runner.llama_benchy \
     --cov-config=.coveragerc.perf --cov-report=term-missing --cov-fail-under=95
   ```

   Record any notable module-level coverage gaps in the release notes.

5. **Build and smoke-test the isolated wheel:**
   ```bash
   rm -rf /tmp/tool-eval-wheel-build /tmp/tool-eval-wheel-smoke
   uv build --wheel --out-dir /tmp/tool-eval-wheel-build
   uv venv /tmp/tool-eval-wheel-smoke
   uv pip install --python /tmp/tool-eval-wheel-smoke/bin/python /tmp/tool-eval-wheel-build/*.whl
   uv pip check --python /tmp/tool-eval-wheel-smoke/bin/python
   /tmp/tool-eval-wheel-smoke/bin/tool-eval-bench --version
   /tmp/tool-eval-wheel-smoke/bin/tool-eval-bench --help
   for command in run probe doctor drift bench matrix spec-live decision-live plugin compare compare-report history leaderboard export resume delete serve card; do
     /tmp/tool-eval-wheel-smoke/bin/tool-eval-bench "$command" --help >/dev/null
   done
   ```

   Verify via `importlib.resources` in `/tmp/tool-eval-wheel-smoke` that
   `weather.yaml` under `tool_eval_bench.evals.yaml_scenarios` loads and all bundled card fonts and
   licenses (`Inter-OFL.txt`, `JetBrainsMono-OFL.txt`, `SOURCES.txt`, plus
   `storage.reports.card._fonts.font_file_names()`) ship in the wheel.

## Tagging

```bash
git add -A
git commit -m "release: vX.Y.Z"
git tag vX.Y.Z
git push origin main --tags
```

Tag before building any artifact you intend to publish so `setuptools-scm` stamps the release version
rather than a `.dev` suffix.

## Release notes and publishing

Pushing the tag triggers `.github/workflows/release.yml`, which rebuilds and smoke-tests the wheel,
verifies packaged scenarios, and opens a **draft** GitHub release from `CHANGELOG.md` via
`scripts/release_notes.py`. Review the draft, add upgrade notes or known issues if needed, and
publish.

To generate release notes manually:

```bash
scripts/release_notes.py X.Y.Z > /tmp/notes.md
gh release create vX.Y.Z --title "vX.Y.Z" --notes-file /tmp/notes.md
```

Publishing the GitHub release starts `.github/workflows/publish-pypi.yml` when
`PYPI_PUBLISH_ON_RELEASE` is `true` (requiring approval in the `pypi` GitHub environment, using
PyPI Trusted Publishing OIDC). You can also dispatch `publish-pypi.yml` manually for `testpypi` or
`pypi`.

### One-time PyPI Trusted Publishing setup

Configured already for this repository; for a new repo or restoration:

1. Create `pypi` (with **Required reviewers** and deployment branch/tag rules for `main` and `v*`)
   and optional `testpypi` under GitHub Settings, Environments before running workflows so GitHub
   cannot auto-create unprotected environments.
2. Add a pending publisher at <https://pypi.org/manage/account/publishing/> (`SeraphimSerapis`,
   `tool-eval-bench`, workflow `publish-pypi.yml`, environment `pypi`), and optionally `testpypi` at
   TestPyPI.
3. Set repository variable `PYPI_PUBLISH_ON_RELEASE=true`. Optionally protect `v*` tags via GitHub
   Rulesets.

Keep links and screenshot URLs in `README.md` absolute so they render on PyPI as well as GitHub.

## Post-release

- `changelog.d/` is empty after `uvx towncrier build`; do not recreate an `## [Unreleased]` header.

## Live certification (required before major releases)

Run the full suite including Hard Mode against an authorized test backend so all 112 public
scenarios exercise the deployment (record commit, backend/model versions, command, and run ID
without credentials or private URLs):

```bash
tool-eval-bench run --backend vllm --base-url http://localhost:8000 --hardmode --seed 42
tool-eval-bench run --backend llamacpp --base-url http://localhost:8080 --hardmode --seed 42
tool-eval-bench run --backend litellm --base-url http://localhost:4000 --hardmode --seed 42
```
