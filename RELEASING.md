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
     .venv/bin/python -m pytest tests/ \
       --ignore=tests/test_llama_benchy.py -m "not live" \
       --randomly-seed="$seed"
   done
   ```

4. **Run coverage, per-module floors, and the `llama-benchy` integration:**
   ```bash
   uv sync --locked --extra dev --extra perf --extra card

   .venv/bin/python -m pytest tests/ \
     --ignore=tests/test_llama_benchy.py -m "not live" \
     --randomly-seed=104729 --cov=tool_eval_bench \
     --cov-report=term-missing --cov-report=json --cov-fail-under=80
   .venv/bin/python scripts/check_module_coverage.py coverage.json

   COVERAGE_FILE=.coverage.perf .venv/bin/python -m pytest \
     tests/test_llama_benchy.py tests/test_llama_benchy_redaction.py \
     -m "not live" --randomly-seed=181081 \
     --cov=tool_eval_bench.runner.llama_benchy \
     --cov-config=.coveragerc.perf --cov-report=term-missing --cov-fail-under=95
   ```

   Record any notable module-level coverage gaps in the release notes.

5. **Build both sdist and wheel, validate metadata, and smoke-test both isolated distributions:**
   ```bash
   rm -rf dist /tmp/tool-eval-wheel-smoke /tmp/tool-eval-sdist-smoke
   uv build
   uvx twine check --strict dist/*

   uv venv /tmp/tool-eval-wheel-smoke
   uv pip install --python /tmp/tool-eval-wheel-smoke/bin/python dist/*.whl
   uv pip check --python /tmp/tool-eval-wheel-smoke/bin/python
   /tmp/tool-eval-wheel-smoke/bin/python scripts/smoke_test_wheel.py

   uv venv /tmp/tool-eval-sdist-smoke
   uv pip install --python /tmp/tool-eval-sdist-smoke/bin/python dist/*.tar.gz
   uv pip check --python /tmp/tool-eval-sdist-smoke/bin/python
   /tmp/tool-eval-sdist-smoke/bin/python scripts/smoke_test_wheel.py
   ```

   `scripts/smoke_test_wheel.py` validates `--version`, `--help`, every command registered in
   `COMMAND_REGISTRY`, scenario registries, and all 7 package-data groups declared in
   `pyproject.toml`:
   - bundled YAML scenarios (`tool_eval_bench.evals.yaml_scenarios`: `chained_lookup.yaml`,
     `no_tool_needed.yaml`, `weather.yaml`, loaded via `load_yaml_scenarios`),
   - locale packs (`tool_eval_bench.evals.locales`: every `SUPPORTED_LOCALES` JSON file),
   - vendored `typed_decisions` files (`plugins/decision/vendor/typed_decisions/`: `LICENSE`,
     `NOTICE`, `manifest.json`, `test.jsonl.gz`),
   - built-in `toolscale` catalog (`plugins/toolscale/catalog/v<BUILTIN_CATALOG_VERSION>.json`),
   - web static assets (`tool_eval_bench.web.static`: every file declared in `_STATIC_MIME_TYPES`),
   - the PEP 561 `py.typed` marker (`tool_eval_bench/py.typed`), and
   - bundled card fonts and licenses (`storage/reports/card/fonts/`:
     `storage.reports.card._fonts.font_file_names()` plus `Inter-OFL.txt`,
     `JetBrainsMono-OFL.txt`, and `SOURCES.txt`).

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

Pushing the tag triggers `.github/workflows/release.yml`, which builds both the sdist (`.tar.gz`)
and wheel (`.whl`), verifies that `dist/` contains exactly those two version-matched artifacts and
passes `twine check --strict dist/*`, smoke-tests both the wheel and sdist in separate clean
environments via `scripts/smoke_test_wheel.py`, and opens a **draft** GitHub release from
`CHANGELOG.md` via `scripts/release_notes.py` (automatically passing `--prerelease` for `a`/`b`/`rc`
tags). Review the draft, add upgrade notes or known issues if needed, and publish.

To generate release notes manually:

```bash
scripts/release_notes.py X.Y.Z > /tmp/notes.md
gh release create vX.Y.Z --title "vX.Y.Z" --notes-file /tmp/notes.md
```

Publishing the GitHub release starts `.github/workflows/publish-pypi.yml` when
`PYPI_PUBLISH_ON_RELEASE` is `true`, uploading directly to PyPI via Trusted Publishing OIDC under
the `pypi` GitHub environment (restricted to `main` and `v*` tags). Reviewing and publishing the
draft GitHub release is the human gate before PyPI locks the version. You can also dispatch
`publish-pypi.yml` manually for `testpypi` or `pypi`.

### One-time PyPI Trusted Publishing setup

Configured already for this repository; for a new repo or restoration:

1. Create `pypi` (with deployment branch/tag rules for `main` and `v*`, and optional **Required
   reviewers** if you want a second manual approval click after publishing the GitHub release) and
   optional `testpypi` under GitHub Settings, Environments before running workflows so GitHub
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

Run the full suite including Hard Mode against an authorized test backend so all 117 public
scenarios exercise the deployment (record commit, backend/model versions, command, and run ID
without credentials or private URLs):

```bash
tool-eval-bench run --backend vllm --base-url http://localhost:8000 --hardmode --seed 42
tool-eval-bench run --backend llamacpp --base-url http://localhost:8080 --hardmode --seed 42
tool-eval-bench run --backend litellm --base-url http://localhost:4000 --hardmode --seed 42
```
