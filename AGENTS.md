# AGENTS.md

Single-assistant deterministic tool-call benchmark covering 117 scenarios in total across 16
categories: 69 standard deterministic scenarios (TC-01 to TC-69, categories A-O) plus 48 Hard Mode
scenarios (TC-70 to TC-117, category P, opt-in via `--hardmode`, `--hardmode-only`, or explicit
`--scenarios` IDs). Also runs throughput, speculative-decoding, and context-pressure modes plus 7
plugins (`decision`, `gsm8k`, `ifeval`, `mmlu`, `mmlu-pro`, `needle`, `toolscale`).

## Architecture and context pointers

`tests/test_architecture_boundaries.py` enforces these recursive layer import rules under
`src/tool_eval_bench/`:

| Layer | Allowed internal imports | Verified modules and notes |
|---|---|---|
| `domain` | `domain` | Core types, `domain/engines.py`, `domain/rubric.py`, `domain/redaction.py`, `domain/wire_hygiene.py`, `domain/loop_detection.py`, `domain/markdown.py`, `domain/mode_summaries.py`, `domain/stats.py`, `domain/prometheus.py`. |
| `evals` | `domain`, `evals` | `evals/helpers/{_text,_intent,_state,_dates,_mocks,_schemas,_claims}.py`, `evals/milestones.py`, `evals/scenarios/`. |
| `plugins` | `domain`, `plugins` | `plugins/_runner.py`, `plugins/_mcq.py`, `plugins/hf_utils.py`, `plugins/toolscale/{plugin,aggregate,report}.py`. |
| `storage` | `domain`, `storage` | `storage/_migrations.py`, `storage/db.py`, `storage/reports/{_common,mode,scenario,summary}.py`, `storage/reports/card/`. |
| `utils` | `domain`, `utils` | `utils/{sse,json_repair,prometheus,model_discovery,engine_probe,quantization,fingerprint,metadata,urls,tokenizers}.py` (`utils/prometheus.py` re-exports `domain/prometheus.py`). |
| `adapters` | `domain`, `utils`, `adapters` | `adapters/{openai_compat,gemini,anthropic,systemone,factory,wire_format,http_retry,measurement,requests}.py`. |
| `runner` | `domain`, `evals`, `utils`, `runner` | `runner/orchestrator/{scenario_runner,loop,turn_handlers,batch,probes,review_hook,scoring,wire}.py`, `runner/{throughput,throughput_prompt,spec_live,spec_metrics,spec_detection,speculative}.py`; `spec_detection.py` imports no other `runner` module; `throughput.py` stays decoupled from `speculative.py`; `runner/service.py` is the sole allowlisted compatibility re-export of `application.service`. |
| `application` | `adapters`, `application`, `domain`, `evals`, `runner`, `storage`, `utils` | `application/{service,finalization,mode_runs,comparison,decision_audit,run_queries,run_deletion,leaderboard,card_data,run_config,run_context,validation}.py`. |
| `compare_reports` | `compare_reports` | Standalone leaf layer: `compare_reports/{_common,_html,summary,tool_eval}.py`. |
| `cli` | `adapters`, `api`, `application`, `cli`, `compare_reports`, `domain`, `evals`, `plugins`, `runner`, `storage`, `utils`, `web` (`FORBIDDEN_MODULES` bars `storage.db`) | `cli/{dispatch,legacy_parser,parser,scored_runners,_events,_live_tty}.py`. DB reads and deletes go through `application/run_queries.py` and `application/run_deletion.py`; `storage.reports` rendering is allowed. |
| `web` | `adapters`, `application`, `domain`, `evals`, `runner`, `schema`, `utils`, `web` | `web/{app,routes,launcher,probe,live,sanitize,security}.py`, `web/static/`. Must not import `cli`, `storage`, `plugins`, `compare_reports`, or `api`; DB reads and deletes go through `application/run_queries.py` and `application/run_deletion.py`. |

Read the matching pointer before editing:

- **Scenarios or evaluators:** `docs/adding-a-scenario.md`
- **Benchmark plugins:** `docs/adding-a-plugin.md`
- **Engines or wire adapters:** `src/tool_eval_bench/domain/engines.py`,
  `docs/adding-an-adapter.md`, `docs/backends.md`
- **Module map or data flow:** `docs/architecture.md`
- **Setup, PR checks, or releases:** `CONTRIBUTING.md`, `changelog.d/README.md`, `RELEASING.md`

## Non-obvious contracts

- **Self-contained scenarios.** Place each scenario in `evals/scenarios/<group>/tcNN.py` exporting
  `SCENARIO`, `DISPLAY`, and `difficulty` (1 to 5); group packages auto-discover files
  (`tests/test_scenario_registry.py`). Put group helpers in that group's `_shared.py` and keep
  scenario modules independent of sibling scenario modules, since identical helper names carry
  different semantics across groups.
- **Persisted run config.** Declare every persisted run key once in `application/run_config.py`
  (`RUN_CONFIG_FIELDS`) with explicit presence, fingerprint, cohort, and resume rules
  (`tests/test_run_config_schema.py`).
- **CLI flags and schema snapshots.** Declare CLI flags once via `ArgSpec` and `ARG_GROUPS` in
  `cli/legacy_parser.py` (generating `make_parser()` and `schema.py::ARGS_SCHEMA`), register
  public commands in `cli/command_registry.py`, bump `SCHEMA_VERSION` in `schema.py`, and
  regenerate snapshots with `.venv/bin/python scripts/update_compat_snapshots.py`
  (`tests/test_api.py`).
- **Stdlib `.env` and external dev tools.** `cli/helpers.py::load_dotenv_file()` loads `.env` using
  stdlib only (honoring `TOOL_EVAL_ENV_FILE`, then cwd/module parents, then the primary Git
  checkout root for linked worktrees). Invoke `pre-commit` and `towncrier` via `uvx` or
  `uv tool install` (omitted from `[dev]`).
- **Persistence order and redaction.** Write the Markdown report (`runs/YYYY/MM/`) before
  committing SQLite (`application/finalization.py`, `application/mode_runs.py`). Redact URLs and
  secrets via `domain/redaction.py`. Withhold held-out `--scenario-pack` titles, summaries, and
  traces from Markdown, JSON, and web responses while keeping full traces in SQLite.
- **Web static ES modules.** Register every `web/static/*.js` file in `_STATIC_MIME_TYPES` in
  `web/app.py`, use native ES module imports, and build DOM nodes programmatically without HTML
  sinks (`tests/test_web_history.py`, `tests/test_web_security.py`).
- **Documented counts.** `tests/test_documented_counts.py` asserts exact scenario and category
  counts in `README.md`, `AGENTS.md`, `docs/cli-reference.md`, `docs/methodology.md`,
  `docs/hard-mode.md`, `docs/api.md`, `skills/tool-eval-bench/SKILL.md`, and `pyproject.toml`,
  as well as module maps and schema/rubric versions in `docs/architecture.md`, `docs/api.md`, and
  `docs/locales.md`.

## Rubric AST gate (`src/tool_eval_bench/domain/rubric.py`)

`tests/test_rubric_cohorts.py::test_rubric_ast_fingerprint_matches_source` hashes the
docstring-stripped normalized AST of all `evals/**/*.py` and `runner/orchestrator/**/*.py` files
against `RUBRIC_AST_FINGERPRINT`. Docstrings, comments, and whitespace leave the digest unchanged.

- **Verdict-changing edit** (scoring logic, prompts, translations, or noise injection): bump
  `EVAL_RUBRIC_VERSION`, `LOCALE_VERSION` (single source in `domain/rubric.py`, imported as `int`
  by `evals/locales/__init__.py`), or `NOISE_VERSION`, then update `RUBRIC_AST_FINGERPRINT` from
  `compute_rubric_ast_fingerprint()`.
- **Verdict-preserving refactor** (renames, helper extraction, typing): update
  `RUBRIC_AST_FINGERPRINT` only and explain why verdicts stay unchanged in the PR description.

Leaderboard cohorts group runs on these three rubric versions, so treat bumps as deliberate
comparability boundaries.

## Testing discipline

- **Public-seam tests.** Drive scenarios via `SCENARIO.handle_tool_call` and `SCENARIO.evaluate`
  (or `tests/scenario_replay.py::replay()`, or `simulate_results()` from `tests/conftest.py`),
  adapters via deterministic `httpx` mock transports, and CLI/web/storage through public entry
  points. Assert observable verdicts, persisted state, and wire payloads.
- **Subsystem ownership.** Place regression tests in the subsystem's existing test file
  (`tests/test_orchestrator.py`, `tests/test_evaluator_contract.py`, `tests/test_adapter.py`)
  instead of adding catch-all or coverage-gap files under `tests/`.
- **Minimal, non-redundant cases.** Cover pass, partial, fail/false-positive, and exact regression
  inputs using `@pytest.mark.parametrize` for variants. Omit tautological constant/dataclass/stdlib
  assertions and mock-echo tests.
- **Coverage floors.** CI enforces 80% total branch coverage (`pyproject.toml`), 32 per-module
  floors (70% to 95%) and 12 package `LAYER_FLOORS` in `scripts/check_module_coverage.py`, and 95%
  on `runner/llama_benchy.py` (`.coveragerc.perf`). Close gaps by testing real failure modes and edge
  cases through public entry points or deleting unreachable dead code.
- **Deterministic and cross-platform.** Use `threading.Event` or mocked clocks instead of sleeps,
  deterministic HTTP mocks (mark live-server tests `@pytest.mark.live`; turn 1 streams SSE, so
  local HTTP mocks must handle `stream: true`), `encoding="utf-8"` on file I/O (Windows defaults to
  `cp1252`), `spawn` for multiprocessing, and order-independent tests (PRs run seed `104729`;
  `test-extended` runs Python 3.11 and Windows with different seeds). Keep `httpx.AsyncClient`
  unpatched at class level and use public `argparse.Action.const` attributes
  (`tests/test_architecture_boundaries.py`).

## Quality bar and environment traps

Run every Python check with `.venv/bin/...` (system Python silently skips `pytest-asyncio` tests):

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

- That command matches the PR coverage job (`pytest-cov` combines worker data before checking
  floors). Drop `-n auto --maxprocesses=4` (or pass `-n 0`) when hunting cross-test state leaks,
  as the post-merge Python 3.11 extended job does. Include `tests/test_adapter.py` (mock HTTP,
  no live server).
- When editing `runner/llama_benchy.py` (requires `[perf]`):

```bash
.venv/bin/python -m pytest \
  tests/test_llama_benchy.py tests/test_llama_benchy_redaction.py \
  -m "not live" --randomly-seed=181081 \
  --cov=tool_eval_bench.runner.llama_benchy --cov-config=.coveragerc.perf --cov-fail-under=95
```

- When changing dependencies in `pyproject.toml`, update `uv.lock` and verify with `uv lock --check`.
- **Environment traps.** `tests/conftest.py` automatically clears `FORCE_COLOR` (both in-process
  and in `utf8_subprocess_env()`) because `rich` treats even `FORCE_COLOR=0` as a forced terminal
  and would otherwise break `StringIO` assertions. Keep `[hf]` (`datasets`) uninstalled for
  `mypy` because `datasets` triggers `import-untyped` errors against CI's
  `type: ignore[import-not-found]` annotations.

## PR policy, commits, and changelog fragments

- **Automated PR gate (`scripts/check_contribution.py`).** Any `src/**/*.py` edit requires a
  `tests/**` change. Any runtime or packaging edit (`src/**`, `pyproject.toml`, `uv.lock`,
  `Dockerfile`, `compose.yaml`, `docker-compose.yml`, `docker-compose.yaml`, `.env.example`,
  `MANIFEST.in`) requires a nonempty `changelog.d/<issue-or-+slug>.<type>.md` fragment (`added`,
  `changed`, `fixed`, `removed`, `security`) or a visible edit to an unreleased fragment. Record
  changes in `changelog.d/`; `towncrier` generates `CHANGELOG.md` at release.
- **Commits.** Reference fixed GitHub issues in both subject (`(#N)`) and trailer (`Closes #N`).
- **Durable docs.** Update `README.md` for user-facing CLI or API changes, and log
  costly-to-reverse architectural decisions in `docs/decisions.md`.
