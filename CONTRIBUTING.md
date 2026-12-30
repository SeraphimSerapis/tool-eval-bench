# Contributing to tool-eval-bench

This guide covers setting up a development environment, running required checks, and preparing pull
requests. For full repository conventions and architecture invariants, see [`AGENTS.md`](AGENTS.md).

The benchmark is deterministic and auditable. Changes should preserve reproducible scoring without
inflating scores or hiding failure modes.

## Development setup

Supports Python 3.11 to 3.13. From a fresh checkout using `uv` (or `pip` in a `.venv`):

```bash
git clone https://github.com/SeraphimSerapis/tool-eval-bench.git
cd tool-eval-bench
uv sync --locked --extra dev --extra perf --extra card
```

Install the `[hf]` extra only when working on GSM8K, MMLU, or IFEval dataset loading; keep it
uninstalled when running `mypy` because `datasets` triggers `import-untyped` mismatches against CI.

Install `pre-commit` outside the project `[dev]` extra and activate hooks (the `post-checkout` hook
links the primary `.venv` into Git worktrees via `scripts/link_worktree_venv.py`):

```bash
uv tool install pre-commit
pre-commit install
```

Or run hooks ad hoc without installing globally via `uvx pre-commit run --all-files`.

## Checks and feedback loops

### Focused checks

```bash
.venv/bin/python -m pytest tests/test_evaluators_extended.py -k TC33
.venv/bin/python -m pytest tests/test_adapter.py
uvx pre-commit run --all-files
```

### Required quality bar

Always run Python checks with `.venv/bin/...` rather than system Python (system Python silently skips
`pytest-asyncio` tests); `tests/conftest.py` clears `FORCE_COLOR` automatically so Rich output
assertions stay clean:

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
for f in src/tool_eval_bench/web/static/*.js; do node --check "$f" || exit 1; done
.venv/bin/python -m pytest tests/ \
  -n auto --maxprocesses=4 \
  --ignore=tests/test_llama_benchy.py -m "not live" \
  --randomly-seed=104729 --cov=tool_eval_bench --cov-report=json --cov-fail-under=80
.venv/bin/python scripts/check_module_coverage.py coverage.json
```

That command matches the PR coverage job (`pytest-cov` combines worker data before checking
floors). Drop `-n auto --maxprocesses=4` (or pass `-n 0`) when checking for cross-test
shared-state bugs, as the Python 3.11 extended job does. When
editing `runner/llama_benchy.py`, also run the `.coveragerc.perf` gate (95% floor, seed `181081`;
command in [`AGENTS.md`](AGENTS.md)).

Pull requests run Python 3.13 on Linux (`seed=104729`) plus Docker, wheel, and sdist packaging
checks without a live endpoint; post-merge `test-extended` covers Python 3.11 and Windows. Run the
live canary only against an authorized OpenAI-compatible server:

```bash
TOOL_EVAL_CANARY_BASE_URL=http://host:port/v1 \
  .venv/bin/python -m pytest -m live tests/test_live_canary.py
```

## Pull request policy

`scripts/check_contribution.py` rejects mechanical omissions before maintainer review:

- Production Python changes (`src/**/*.py`) require a change under `tests/`.
- Runtime and packaging changes (`src/**`, `pyproject.toml`, `uv.lock`, `Dockerfile`, compose files,
  `.env.example`, `MANIFEST.in`) require a nonempty `changelog.d/<issue-or-+slug>.<type>.md`
  fragment or a visible text edit to an existing unreleased fragment (whitespace-only edits do not
  count).
- Record user-facing changes under `changelog.d/`; `towncrier` generates `CHANGELOG.md` at release.
- Fork pull requests must enable **Allow edits from maintainers** (note GitHub's
  [fork permission docs](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/allowing-changes-to-a-pull-request-branch-created-from-a-fork)).

Docs-only and test-only PRs do not need a changelog fragment. When `tests/` or changelog entries
genuinely do not apply, ask a maintainer to add `tests-not-needed` or `skip-changelog`.

## Changing code, scenarios, and changelogs

- **Scenarios and evaluators:** One file per scenario under `src/tool_eval_bench/evals/scenarios/<group>/tcNN.py` exporting `SCENARIO`, `DISPLAY`, and `difficulty` (1 to 5), with group helpers in `_shared.py` and no sibling imports across `tcNN.py` files (`tests/test_scenario_registry.py`). Follow [docs/adding-a-scenario.md](docs/adding-a-scenario.md) for `evals/helpers/`, `evals/milestones.py`, `@forbid_unrequested_side_effects`, the YAML subset, and updating `domain/rubric.py` (`EVAL_RUBRIC_VERSION` / `LOCALE_VERSION` / `NOISE_VERSION` and `RUBRIC_AST_FINGERPRINT` checked by `tests/test_rubric_cohorts.py`). Never weaken an evaluator just to inflate scores.
- **CLI flags and commands:** Declare flags via `ArgSpec` / `ARG_GROUPS` in `cli/legacy_parser.py`, register commands in `cli/command_registry.py`, bump `SCHEMA_VERSION` in `schema.py`, and run `.venv/bin/python scripts/update_compat_snapshots.py`.
- **Adapters and plugins:** Keep HTTP retries in `adapters/http_retry.py` and follow [docs/adding-an-adapter.md](docs/adding-an-adapter.md) and [docs/adding-a-plugin.md](docs/adding-a-plugin.md). Maintain the layer rules in [docs/architecture.md](docs/architecture.md) and `tests/test_architecture_boundaries.py`.
- **Changelog fragments:** `towncrier` is not in `[dev]`; create or preview fragments via `uvx towncrier` (or write `<issue-or-+slug>.<type>.md` by hand). Types, formatting rules, and draft commands live in [`changelog.d/README.md`](changelog.d/README.md):

```bash
uvx towncrier create --edit +short-slug.fixed.md
uvx towncrier build --draft --version 0.0.0
```

## Pull request checklist

- [ ] Scoped to one logical purpose with problem and impact explained
- [ ] Regression tests added/updated (pass, fail, and near-misses)
- [ ] `ruff check`, `ruff format --check`, `mypy`, `node --check`, and `pytest` + module coverage floors pass
- [ ] `domain/rubric.py` updated if `evals/` or `runner/orchestrator/` changed
- [ ] `README.md`, `docs/`, and `changelog.d/` fragment updated when applicable (no `CHANGELOG.md` edits)
- [ ] No secrets, live endpoints, or generated artifacts included; fork **Allow edits from maintainers** enabled
