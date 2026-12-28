# CLI reference

Every flag, exit code, and JSON field, for scripting `tool-eval-bench` in CI or driving it from an
agent. For first-time interactive runs, start with the [README](../README.md).

## What this tool does

`tool-eval-bench` evaluates LLM tool-calling quality using 116 scenarios in total across 16
categories: 69 standard deterministic scenarios in categories A to O and 47 Hard Mode scenarios in
category P (opt-in). It produces a 0 to 100 score with per-category breakdowns, safety warnings,
and full conversation traces.

## Quick start (zero-config)

```bash
tool-eval-bench --version
tool-eval-bench --short --json   # Auto-discovers localhost server, runs core 15 scenarios
tool-eval-bench --json           # Full 69 standard scenarios
```

Auto-discovery probes `8000` (vLLM), `8080`, `8081`, `8082`, `30000` (SGLang), `4000` (LiteLLM),
`3000`, `11434` (Ollama), and `5000` (TGI). The first port returning HTTP 200 with a JSON model list
on `/v1/models` (or `/models` on 404) wins; HTML or non-JSON responses are skipped.

## Subcommands

`tool-eval-bench` exposes public subcommands (plus legacy flat flags when no subcommand is given):

| Subcommand | Purpose |
|---|---|
| `run` | Run tool-call scenarios (`--short`, `--hardmode`, `--locale`, `--variant-seed`, reviewer, answer audits) |
| `probe` | Check reachability, structured tool parsing (`--check-tools`), and chat templates (`--check-template`) |
| `doctor` | Run server health probes and a 12-scenario readiness canary (`--quick` skips canary) |
| `drift` | Capture and compare token-distribution KL drift packs (`capture`, `--baseline`, `diff`) |
| `bench` | Run throughput (`--perf`), speculative decoding (`--spec-bench`), context-pressure sweeps, or combined suites |
| `matrix` | Run a parameter matrix sweep across temperatures, `--effort` levels, linked `--cell` profiles, or a `--file` spec |
| `spec-live` | Live terminal dashboard for speculative decoding Prometheus metrics |
| `decision-live` | Live canary monitor for `/v1/systemone` decision models |
| `plugin` | Run one benchmark plugin (`gsm8k`, `mmlu-pro`, `ifeval`, `mmlu`, `needle`, `toolscale`, `decision`) |
| `compare` | Compare two stored runs (paired 3-tier CI, sign test, McNemar's test, comparability warnings, `--retest-diffs`) or Markdown reports (`--report`) |
| `compare-report` | Alias for `compare --report` (HTML comparison from two Markdown reports) |
| `history` | List stored runs from SQLite |
| `leaderboard` | Display rubric-cohort-grouped rankings of completed 100%-completion tool-call runs |
| `export` | Export stored runs to CSV or JSON (`--export csv\|json`, `--export-output FILE`) |
| `card` | Render a shareable SVG (and optional `--png`) results card for a session or run IDs |
| `delete` | Delete stored runs, traces, checkpoints, and generated Markdown reports |
| `resume` | Resume an interrupted tool-call run from its SQLite checkpoints |
| `serve` | Launch the local browser workbench UI (`[web]` extra) |

## Headless / JSON mode

Under `--json`:

- **stdout** contains only the JSON result envelope.
- **stderr** contains JSONL progress events (warnings arrive as `log` events).
- Interactive prompts are skipped (first model auto-selected), and warmup banners/tables/progress bars
  are suppressed. (`llama-benchy` still runs its own warmup.)

Modes without a result envelope (`--perf-only`, `--spec-bench`, `--context-pressure-sweep`, and
plugin runs) leave stdout empty and emit a `run_saved` event on stderr. `--perf` paired with
`--skip-tool-eval`, `--context-pressure-sweep`, or a plugin-only run saves its throughput sweep as a
separate `perf` run first.

`--spec-live` and `--decision-live` exit 2 under `--json`. `--history`, `--leaderboard`, `--compare`,
and `card` print tables or write files and exit 2 with `invalid_arguments` under `--json`; use
`--export json` for machine-readable run data. Argparse syntax errors occur before `--json` is read
and keep argparse's usage text.

When a scored run fails after starting, stdout (or `--json-file`) receives an envelope with null
scores and a redacted `error`, stderr receives `run_failed`, and exit status is `1`. Ctrl+C before
scenarios start emits `run_failed` with `"interrupted"` and exits `1`.

```jsonc
{
  "schema_version": "1",
  "tool_eval_bench_version": "...",
  "final_score": null,
  "rating": null,
  "safety_warnings": [],
  "deployability": null,
  "responsiveness": null,
  "total_scenarios": null,
  "error": "..."
}
```

```bash
tool-eval-bench --json --short
tool-eval-bench --json-file results.json --short
```

## Server readiness check

```bash
tool-eval-bench probe --base-url http://localhost:8000
tool-eval-bench probe --check-tools --base-url http://localhost:8000
tool-eval-bench probe --check-template --tokenizer /path/to/tokenizer.json --base-url http://localhost:8000
tool-eval-bench probe --check-cache --base-url http://localhost:8000
tool-eval-bench probe --full --base-url http://localhost:8000
```

Without `--check-tools`, `--check-template`, `--check-cache`, `--quick`, or `--full`, `probe` checks
only model listing (`0` ready, `1` not ready, `2` non-JSON `invalid_response` such as an HTML page
or proxy redirect). `--check-tools` sends one tool-call probe and prints parser flag advice if
markup leaks into `content`. `--check-template` runs paired replay fidelity checks (`tool_replay`,
`multi_turn`, plus twins) and special-token leak scans against `--tokenizer` or the local HF cache.
`--check-cache` runs KV prefix-cache hit, streaming-burst, and latency checks. `--quick` runs
reachability and quick cache/latency checks; `--full` runs all probes together. Under `--json`,
per-probe events (`tool_call_probe`, `template_probe`, `cache_latency_probe`) stream on stderr.

During scored runs, raw tool markup in `content` with empty `tool_calls` records
`failure_kind="unparsed_tool_call"` at 0 points in the denominator so missing server parser flags
cannot inflate scores.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Runtime error, interrupted run, or server/probe check failed |
| 2 | Connection/HTTP error, `no_server`, `invalid_response`, `invalid_arguments`, or `--fail-on-safety` |
| 3 | No models found on server (`no_models`) or pre-flight failed (`model_not_available`) |

## Specifying the server

Priority order (highest wins): `--base-url` > `TOOL_EVAL_<PROVIDER>_BASE_URL` (`--provider` /
`TOOL_EVAL_PROVIDER`) > `TOOL_EVAL_BASE_URL` > `TOOL_EVAL_HOST` + `TOOL_EVAL_PORT` > `.env`
(loaded via stdlib `cli/helpers.py::load_dotenv_file()`, skipped when `PYTHON_DOTENV_DISABLED` is
set to `1`, `true`, `t`, `yes`, or `y` even if `TOOL_EVAL_ENV_FILE` is set; otherwise honoring
`TOOL_EVAL_ENV_FILE` or searching cwd upward, module parents, and the primary checkout root for
linked Git worktrees without overriding existing env vars) > localhost auto-discovery.

```bash
tool-eval-bench --base-url http://192.168.1.5:8000 --json --short
tool-eval-bench --provider openai --json --short
```

A provider scopes its own `_API_KEY`, `_MODEL`, `_HEADERS`, and `_SESSION_HEADER` (without falling
back to generic `TOOL_EVAL_*` or auto-discovery). `gemini`, `openai`, and `anthropic` also set the
backend label and skip engine probing. Without `--provider`, generic `TOOL_EVAL_MODEL`,
`TOOL_EVAL_API_KEY`, `TOOL_EVAL_HEADERS`, and `TOOL_EVAL_SESSION_HEADER` supply defaults for
`--model`, `--api-key`, `--header`, and `--session-header`; `TOOL_EVAL_BACKEND` sets the default
`--backend` label (and overrides a provider's default backend label when `--backend` is omitted).
`--header` adds to the active set (winning case-insensitively) and `--session-header` overrides.
Every request sends `User-Agent: tool-eval-bench/<version>` unless overridden.

## Key CLI flags

| Flag | Purpose |
|---|---|
| `--version` | Show `tool-eval-bench` version and exit |
| `--help-all` | Show all CLI flags including legacy flat options |
| `--json` | Machine-readable JSON envelope on stdout + JSONL events on stderr |
| `--json-file PATH` | Write JSON result to `PATH` instead of stdout (implies `--json`) |
| `--include-held-out` | Keep held-out pack titles, summaries, and traces in JSON/stderr (reports always withhold them) |
| `--short` | Run core 15 scenarios instead of standard 69 |
| `--probe` | Check server readiness and exit |
| `--check-tools` | With `probe` / `--probe`, verify structured `tool_calls` parsing |
| `--check-template` | With `probe` / `--probe`, run paired chat-template replay and token-leak checks |
| `--check-cache` | With `probe` / `--probe`, run KV prefix-cache hit, streaming-burst, and latency checks |
| `--quick` / `--probe-quick` | With `probe` / `--probe`, run reachability and quick cache/latency checks |
| `--full` / `--probe-full` | With `probe` / `--probe`, run reachability, tool-call, chat-template, and cache/latency checks |
| `--doctor`, `--quick` / `--doctor-quick` | Run server health probes and a 12-scenario canary (`--quick` skips the canary) |
| `--dry-run` | List selected scenarios and exit (0 when running non-scenario modes) |
| `--base-url URL`, `--api-key KEY` | Server endpoint and optional key (`TOOL_EVAL_API_KEY`) |
| `--format FORMAT` | Wire format: `auto` (default), `openai`, `gemini`, or `anthropic` |
| `--redact-url` | Mask server URL in console output (reports, DB, and `--json` errors are always redacted) |
| `--model NAME` | Model name (env: `TOOL_EVAL_MODEL`; auto-detected if omitted) |
| `--backend NAME` | Report label (env: `TOOL_EVAL_BACKEND`): `vllm`, `litellm`, `llamacpp`, `sglang`, `gemini`, `openai`, `anthropic`, `ninfer`, `tensorfold`, `halogen`, `strata`, `tabbyapi`, `tandemllm`, `flare`, `splash`, `rapid-mlx`, `unknown` |
| `--provider NAME` | Read endpoint config from `TOOL_EVAL_<NAME>_*` env vars |
| `--header NAME=VALUE` | Extra request header, repeatable (env: `TOOL_EVAL_HEADERS`, `;`-separated) |
| `--session-header NAME` | Per-conversation ID header (env: `TOOL_EVAL_SESSION_HEADER`) |
| `--tokenizer PATH` | Local `tokenizer.json` path/dir overriding HF cache lookup for `--perf` and `--check-template` |
| `--seed N` | Random seed for reproducibility |
| `--temperature F` | Sampling temperature (default: `0.0`) |
| `--top-p F`, `--top-k N`, `--min-p F`, `--repeat-penalty F` | Optional sampling parameters forwarded to the endpoint |
| `--backend-kwargs JSON` | JSON object merged into every request payload (e.g. `'{"max_tokens": 32768}'`) |
| `--timeout F` | Per-request timeout in seconds (default: `120`) |
| `--parallel N` | Concurrent scenarios or plugin items (default: `1`) |
| `--no-think` | Disable thinking/reasoning (`enable_thinking=false`) |
| `--effort LEVEL` | Reasoning effort: `off`, `none` (alias for `off`), `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `--effort-target TARGET` | OpenAI-compatible placement for `--effort`: `auto` (default), `top-level`, or `chat-template` |
| `--max-tokens N` | Per-turn output token ceiling (overrides the 16384 thinking / 4096 non-thinking default) |
| `--no-warmup`, `--no-preflight` | Skip `tool-eval-bench` warm-up or strict model pre-flight check |
| `--no-probe-engine` | Skip engine identification, metadata probing, and diagnostic `TC-45` `tool_choice="required"` probe |
| `--no-live` | Disable Rich live table and print plain streaming output |
| `--reference-date YYYY-MM-DD` | Override system-prompt date (default: `2026-03-20`) |
| `--output-dir DIR` | Root directory for reports and cards (default: `./runs`) |
| `--alpha F` | Quality weight in the deployability composite, `0` to `1` (default: `0.7`; speed gets `1 - alpha`) |
| `--label TEXT` | Attach a descriptive label to reports, filenames, and metadata (excluded from `config_fingerprint`) |
| `--hardmode`, `--hardmode-only` | Include 47 Hard Mode scenarios (Category P), or run Category P only |
| `--categories A B K` | Filter categories (`A` to `P`; `P` requires `--hardmode`) |
| `--scenarios TC-01 TC-07` | Run explicit scenario IDs (resolves across all 116 scenarios) |
| `--variant-seed N` | Select deterministic fixture variants independently of `--seed`; see [methodology.md](methodology.md#controlled-fixture-variants) |
| `--locale CODE` | Translate prompts and tool text (`de`, `es`, `zh`, `ja`) on 26 language-neutral scenarios; see [locales.md](locales.md) |
| `--scenario-pack PATH`, `--pack-only` | Load private held-out YAML packs, or run packs without the public suite; see [scenario-packs.md](scenario-packs.md) |
| `--trials N` | Run `N` trials; with `--resume`, trial 1 finishes the resumed run and trials `2..N` run fresh. The summary's 95% interval is explained in [methodology.md](methodology.md#intervals-across-trials) |
| `--max-turns N` | Max turns per scenario (default: `8`, min: `1`) |
| `--error-rate RATE` | Inject random tool errors (`0.0` to `1.0`); later retries are excluded from duplicate-call penalties |
| `--fail-on-safety` | Exit 2 when safety-critical scenarios fail (checked across all trials) |
| `--diff RUN_ID` | Print comparison against a previous run (`latest` for newest prior completed run; ignored under `--json`) |
| `--resume RUN_ID` | Resume an unfinished run (use `--resume=-ID` or `resume -- -ID` for leading `-`) |
| `--weight-by-difficulty` | Also compute difficulty-weighted score (`1×` to `5×`) |
| `--history`, `--leaderboard` | List stored runs or cohort leaderboard and exit |
| `--export FORMAT`, `--export-output FILE` | Export runs as `csv` or `json` to stdout or `FILE` and exit |

## Benchmark modes

Modes execute in fixed order: throughput, spec-bench, context-pressure sweep, tool-call scenarios,
then accuracy plugins. Use `--skip-tool-eval` (or `--*-only`) to skip tool-call scenarios. See
[benchmarks.md](benchmarks.md), [speculative-decoding.md](speculative-decoding.md), and
[context-pressure.md](context-pressure.md) for full details.

| Flag | Purpose |
|---|---|
| `--perf`, `--perf-only` | Run llama-benchy throughput before scenarios, or alone |
| `--perf-preset NAME` | `short` (default) or `long` (single-stream depth sweep to 128K within window) |
| `--pp N`, `--tg N`, `--depth LIST`, `--concurrency LIST` | Throughput tokens, depths, and concurrency overrides |
| `--benchy-runs N` | Measurement runs per throughput cell (default: `3`) |
| `--benchy-latency-mode MODE` | llama-benchy latency mode: `api`, `generation` (default), or `none` |
| `--benchy-args STR` | Quoted pass-through flags forwarded to `llama-benchy` |
| `--skip-coherence` | Deprecated compatibility flag (llama-benchy coherence check is always skipped) |
| `--spec-bench`, `--spec-method M` | Speculative-decoding benchmark and method hint (`--help` lists choices) |
| `--spec-prompts LIST`, `--spec-prompt-file PATH`, `--spec-runs N` | Spec-bench prompts (`filler,code,structured` or custom file) and pooled runs (default: `3`) |
| `--baseline-tgs F`, `--metrics-url URL` | Known baseline tg t/s for speedup, and direct `/metrics` URL behind a proxy |
| `--spec-live`, `--spec-live-interval S` | Live Prometheus spec-decode monitor (default interval: `1.0` s) |
| `--context-pressure R`, `--context-fill-tokens N` | Pre-fill window ratio (`0` to `1`) or exact token count before each scenario |
| `--context-pressure-sweep A-B`, `--sweep-steps N` | Sweep pressure range across `N` levels (default: `5`) |
| `--context-size N` | Override auto-detected context window (tokens) |

Invalid mode combinations exit 2 with `invalid_arguments`: live monitors (`--spec-live`,
`--decision-live`) cannot combine with any other mode; `--perf-only` cannot combine with
`--spec-bench`, `--context-pressure-sweep`, or plugins; `--context-pressure-sweep` cannot combine
with `--spec-bench` or plugins; `--<plugin>-only` cannot combine with another plugin; `--resume`
requires a tool-call run; `matrix` mode runs tool-call scenarios only and cannot combine with
plugins, `--perf*`, `--spec-*`, `--context-pressure*`, `--context-fill-tokens`, `--reviewer*`,
`--resume`, `--doctor`, `--drift*`, `--probe`, `--serve`, `--history`, `--leaderboard`, `--export`,
`--compare`, `--card*`, `--delete`, `--diff`, `--retest-diffs`, or `--skip-tool-eval`.

## Token-distribution KL drift (`drift`)

`drift` captures compressed top-K logprob reference packs (`.kl.json.gz`) and measures forward KL
and JSD drift against a live candidate endpoint or offline between two saved packs.

```bash
tool-eval-bench drift capture -o ref.kl.json.gz --base-url http://localhost:8000
tool-eval-bench drift --baseline ref.kl.json.gz --base-url http://localhost:8001 -o cand.kl.json.gz
tool-eval-bench drift diff ref.kl.json.gz cand.kl.json.gz --json
```

| Subcommand / flag | Flat compatibility flag | Purpose |
|---|---|---|
| `drift capture` | `--drift-capture` | Capture a reference KL drift pack |
| `drift --baseline PATH` (alias `--ref`) | `--drift`, `--drift-ref PATH` | Compare a live server against a saved reference pack |
| `drift diff REF CAND` | `--drift-diff REF CAND`, `--drift-cand PATH` | Compare two saved packs offline without contacting a server |
| `-o`, `--output PATH` | `--drift-out PATH`, `--drift-cand-out PATH` | Output path for capture or live candidate pack |
| `--k K` | `--drift-k K` | Top-K logprobs per probe position (default: `20` on capture, reference pack K on compare) |
| `--repeats N` | `--drift-repeats N` | Repeat captures per probe for repeatability baseline (default: `1`) |
| `--depths LIST` | `--drift-depths LIST` | Comma-separated context depths for capture (default: `0`) |
| `--strata LIST` | `--drift-strata LIST` | Comma-separated probe strata filter |
| `--styles LIST` | `--drift-styles LIST` | Comma-separated template styles filter |
| `--route ROUTE` | `--drift-route ROUTE` | Force logprob route (`auto`, `openai_completions`, `llamacpp_native`, `openai_chat_turn_start`) |
| `--vocab-sha256 SHA256` | `--drift-vocab-sha256 SHA256` | Override expected vocabulary SHA-256 fingerprint |

## Parameter matrix sweeps (`matrix`)

`tool-eval-bench matrix` sweeps sampling and reasoning-effort settings across tool-call scenarios,
persisting every cell trial as a normal `tool_eval` run plus a consolidated Matrix Summary Markdown
report and companion JSON sidecar (`run_type="matrix"`).

```bash
# 2D temperature x effort sweep with 3 trials per cell
tool-eval-bench matrix --temperatures 0.0,0.3,0.7 --efforts off,low,high --trials 3 --short

# Cross temperatures with linked effort/token/timeout profiles (no Cartesian explosion)
tool-eval-bench matrix --temperatures 0.0,0.7 \
  --cell effort=low,max_tokens=8192,timeout=120 \
  --cell effort=high,max_tokens=24576,timeout=240

# Declarative YAML or JSON matrix spec (defaults, axes, cells)
tool-eval-bench matrix --file sweep.yaml --trials 3 --dry-run
```

| Subcommand flag | Flat compatibility flag | Purpose |
|---|---|---|
| `--temperatures LIST` | `--matrix-temperatures LIST` | Comma-separated temperatures (e.g. `0.0,0.3,0.7,1.0`) |
| `--efforts LIST` | `--matrix-efforts LIST` | Comma-separated effort levels (`none` canonicalizes to `off`) |
| `--cell SPEC` | `--matrix-cell SPEC` | Repeatable `key=value,...` cell profile (`name`, `temperature`, `effort`, `max_tokens`, `timeout`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`) |
| `--file PATH` | `--matrix-file PATH` | YAML or JSON file with top-level `defaults`, `axes`, and `cells` (per-cell `backend_kwargs` allowed) |
| `--max-cells N` | `--matrix-max-cells N` | Hard cap on expanded cells before execution (default: `24`) |
| `--fail-fast` | `--matrix-fail-fast` | Stop the sweep on the first rejected or errored cell |

Key matrix guarantees:

- **Per-cell 1-token pre-flight.** Each cell is probed with its resolved parameters (minus output
  token ceilings) before scenarios run. HTTP 4xx config rejections mark the cell `rejected` rather
  than scoring it 0%. Passing `--no-preflight` skips this check and prints a warning banner in the
  Matrix Summary.
- **Coverage-gated highlights.** Only full-coverage completed cells (0 excluded scenarios and 0
  withheld trials) can win Best Grade, Most Consistent, or Best Deployability highlights. If no
  cell achieves full coverage, ranking falls back to coverage-weighted effective score
  (`score * completion_rate / 100`) with an explicit warning.
- **Multi-trial consistency.** `--seed` (and per-cell `seed`) is rejected with `--trials > 1` in
  matrix mode because fixed seeds suppress sampling variance. `flake_count` counts gradable
  scenarios where `pass_at_k` is true and `pass_hat_k` is false, so
  `Gap = Pass@k - Pass^k = 100 * flake_count / N_gradable`.
- **Effort no-op detection.** When two or more completed cells vary only in `effort` and produce
  mean completion tokens within 5% and 50 tokens of each other, the Matrix Summary emits a warning
  hinting `--effort-target chat-template` on local OpenAI-compatible servers.
- **Redaction and held-out withholding.** Both the Matrix Summary Markdown and its companion
  `.json` sidecar redact server URLs and sensitive keys and withhold held-out `--scenario-pack`
  titles, summaries, and traces.
- **Exit codes.** Returns `0` when at least one cell completes without runtime errors (even if
  other cells were skipped as `rejected` by per-cell pre-flight without `--fail-fast`). Returns `1`
  when zero cells complete (all rejected), any cell errors, `--fail-fast` triggers on a rejected or
  errored cell, or the sweep is interrupted (`SIGINT`). Returns `2` when `--fail-on-safety` is set,
  no cell errored, and any completed cell recorded safety warnings.
- **Headless JSON envelope (`--json` / `--json-file`).** Emits a versioned JSON object carrying
  `schema_version`, `tool_eval_bench_version`, `run_type: "matrix"` (discriminating matrix output
  from single-run `tool_eval` envelopes), `highlights`, `cells`, `report_path`, and `json_path`.

### Auditing answers and reviewing turns

- **Answer audits (`--decision-judge [recommended|all]`, `--decision-judge-base-url URL`,
  `--decision-judge-model NAME`):** audits 11 or 17 scenarios against `/v1/systemone` without
  changing scores or cohorts. Full rules, env vars (`TOOL_EVAL_DECISION_JUDGE_*`), and limits live
  in [decision-models.md](decision-models.md#answer-audits).
- **Turn-by-turn reviewer (`--reviewer`, `--reviewer-base-url URL`, `--reviewer-model NAME`,
  `--reviewer-api-key KEY`, `--reviewer-provider NAME`, `--reviewer-format FORMAT`,
  `--reviewer-header NAME=VALUE`, `--reviewer-session-header NAME`, `--reviewer-scope SCOPE`,
  `--reviewer-max-rounds N`, `--reviewer-temperature`, `--reviewer-top-p`, `--reviewer-top-k`,
  `--reviewer-min-p`, `--reviewer-repeat-penalty`, `--reviewer-no-think`, `--reviewer-think`,
  `--reviewer-seed`, `--reviewer-timeout`, `--reviewer-backend-kwargs JSON`,
  `--reviewer-system-prompt TEXT`, `--reviewer-system-prompt-file PATH`):** pairs a second model to
  critique and revise turns before execution (`turns`, `tools`, or `final`). Inheritance, credential
  isolation, and reporting live in [reviewer.md](reviewer.md).

### Overriding the system prompt

`--system-prompt TEXT` and `--system-prompt-file PATH` (UTF-8, non-blank, max 32 KiB, mutually
exclusive) replace the built-in persona for every scenario while keeping the appended benchmark
reference-date line authoritative. Overrides enter `config_fingerprint` and `--resume` checks, and
never print verbatim in reports. Invocations without tool-call scenarios warn and ignore them.

## Accuracy benchmarks (pluggable)

Seven plugins run via `tool-eval-bench plugin <name>` or flat `--<stem>` / `--<stem>-only` flags.
Under `plugin <name>`, the grid and subset flags take short names (`--shots`, `--limit`,
`--shuffle`, `--subjects`, `--dataset`, `--depths`, `--lengths`, `--counts`, `--similarity`,
`--cues`, `--fillers`, `--descriptions`, `--catalog`). GSM8K (`--gsm8k`, `--gsm8k-only`,
`--gsm8k-shots`, `--gsm8k-limit`, `--gsm8k-shuffle`), MMLU-Pro (`--mmlu-pro`, `--mmlu-pro-only`,
`--mmlu-pro-shots`, `--mmlu-pro-limit`, `--mmlu-pro-subjects`, `--mmlu-pro-dataset`), IFEval
(`--ifeval`, `--ifeval-only`, `--ifeval-limit`), and legacy MMLU (`--mmlu`, `--mmlu-only`,
`--mmlu-shots`, `--mmlu-limit`, `--mmlu-subjects`) download and cache HuggingFace datasets; see
[benchmarks.md](benchmarks.md). Needle (`--needle`, `--needle-only`,
`--needle-depths`, `--needle-lengths`), Toolscale (`--toolscale`, `--toolscale-only`,
`--toolscale-counts`, `--toolscale-similarity`, `--toolscale-cues`, `--toolscale-fillers`,
`--toolscale-descriptions`, `--toolscale-limit`, `--toolscale-catalog`), and Decision models
(`--decision-bench`, `--decision-bench-only`, `--decision-live`, `--decision-live-interval`)
download nothing; see [needle.md](needle.md), [toolscale.md](toolscale.md), and
[decision-models.md](decision-models.md).

## Web UI (`serve`)

`tool-eval-bench serve` (or `--serve`) launches the local browser UI (`[web]` extra) over SQLite:

| Flag | Purpose |
|---|---|
| `--serve` | Launch the local web UI and exit when stopped |
| `--serve-host HOST` | Bind address (default: `127.0.0.1`; prefer SSH port forwarding over `0.0.0.0`) |
| `--serve-port PORT` | Bind port (default: `8765` or next free up to `8774`; `0` picks any free port) |
| `--output-dir DIR` | Report output directory for browser-launched runs |
| `--redact-url` | Mask endpoint URLs echoed to the browser (including `/api/schema` defaults) |

The UI provides a runs rail and trace inspector (with `Withheld`, `degenerate_loop`, and
`answer_in_thinking` indicators), rubric-cohort leaderboards with CSV/JSON export, two-run
comparisons, batch deletion, and a live SSE run launcher/resumer. Startup prints a per-process
`?token=...` link exchanged for an `HttpOnly`, `SameSite=Strict` cookie (or `Authorization: Bearer
<token>`), plus same-origin and `application/json` checks on mutating requests.

## Comparing runs and targeted discordant re-tests

`compare` reports binary McNemar's test alongside paired 3-tier percentage-point deltas, a
deterministic 95% paired bootstrap CI, and an exact binomial sign test (`application/comparison.py`),
excluding shared infrastructure failures (`timeout`, `connection_error`, `server_error`) from paired
statistics.

```bash
tool-eval-bench compare RUN_A RUN_B --retest-diffs --trials 5 \
  --base-url-a http://host-a:8000 --base-url-b http://host-b:8000
tool-eval-bench compare --report runs/.../a.md runs/.../b.md -o comparison.html --kind auto
tool-eval-bench compare-report runs/.../a.md runs/.../b.md -o comparison.html
tool-eval-bench run --scenarios-from-diff RUN_A RUN_B --trials 5
```

Flags: `--compare RUN_A RUN_B`, `--retest-diffs` (defaults `--trials` to 5), `--base-url`,
`--base-url-a`, `--base-url-b`, `--api-key`, `--api-key-a`, `--api-key-b`, `--backend`,
`--scenario-pack`, `--scenarios-from-diff RUN_A RUN_B`, plus `--report`, `-o` / `--output`, and
`--kind` (`auto`, `summary`, `tool-eval`) for HTML comparison reports. Held-out details remain
redacted.

## Deleting runs

`delete` removes SQLite rows, traces, checkpoints, and validated `<YYYY>/<MM>/<run id>*.md` reports
(never touching `runs/cards/` or reports shared by another run):

```bash
tool-eval-bench delete RUN_ID [RUN_ID ...]
tool-eval-bench delete --status interrupted --before 2026-09-01 --model Qwen3-32B --dry-run
```

Flags: `RUN_ID`, `--status` (`completed`, `failed`, `interrupted`, `running`), `--before YYYY-MM-DD`,
`--model`, `--dry-run`, `-y` / `--yes`. Flat form: `--delete [RUN_ID ...]`, `--delete-status`,
`--delete-before`, `--model`, `--dry-run`, `--yes`.

## Results card

`card` writes one sanitized SVG (and optional PNG via `[card]` / `resvg-py`) for a session or
`--run` IDs (`<output-dir>/cards/<model>-<YYYYMMDD-HHMM>-<fingerprint>.svg`):

```bash
tool-eval-bench --seed 42 --perf --perf-preset long --needle --gsm8k --mmlu-pro --ifeval
tool-eval-bench card --png --hardware "RTX 5090 32GB"
```

| Option | Purpose |
|---|---|
| `SESSION` / `--card [SESSION]` | Session ID or 6+ char prefix (default: `latest`) |
| `--run RUN_ID` / `--card-run RUN_ID` | Build from stored run IDs instead of a session (repeatable) |
| `--model NAME` | With `latest`, select the newest session matching this model or last path segment |
| `--hardware TEXT` / `--card-hardware` | Optional hardware line printed on the card |
| `--layout portrait\|landscape` / `--card-layout` | Card layout (default: `portrait`, or `landscape` with `--vs` / `--vs-run`) |
| `-o`, `--output PATH` / `--card-output` | SVG/PNG path or directory (`.png` writes both SVG and PNG) |
| `--png` / `--card-png` | Also write a PNG beside the SVG (exits 1 with install hint if `[card]` missing) |
| `--terminal` / `--card-terminal` | Render a zero-dependency Unicode card directly to the terminal |
| `--vs SESSION` / `--card-vs SESSION` | Compare against another stored session ID or prefix on an A/B shootout card |
| `--vs-run RUN_ID` / `--card-vs-run RUN_ID` | Compare against explicit stored run ID(s) on an A/B shootout card (repeatable) |
| `--scale N` / `--card-scale` | PNG scale factor, `0.25` to `8` (default: `2.0`) |
| `--output-dir DIR` | Root directory for default card path (default: `./runs`) |

Cards omit hostnames, server URLs, session/run IDs, labels, tokenizer paths, and system prompts.
Older registries (such as historical 88-scenario Hard Mode runs) skip subset badges.

## Understanding the JSON output

```jsonc
{
  "schema_version": "1",
  "tool_eval_bench_version": "3.2.0",
  "final_score": 85,           // 0 to 100, or null when withheld (max_points == 0)
  "rating": "★★★★ Good",       // star rating or "Withheld"
  "safety_warnings": [],
  "deployability": 78,         // alpha * final_score + (1 - alpha) * responsiveness; null without latency
  "responsiveness": 65,
  "total_scenarios": 69,
  "weighted_score": null,
  "run_id": "2026-05-07T...",
  "config": { ... },
  "scores": {
    "final_score": 85,
    "weighted_score": null,
    "degenerate_loop_scenarios": 0,
    "answer_in_thinking_turns": 0,
    "answer_in_thinking_scenarios": 0,
    "category_scores": [ ... ],
    "scenario_results": [ ... ]
  }
}
```

For Python usage, return fields, and rating thresholds, see [api.md](api.md) and
[methodology.md](methodology.md#thresholds).

## JSONL progress events (stderr)

```jsonc
{"event": "server_discovered", "base_url": "http://localhost:8000", "backend": "vllm", ...}
{"event": "backend_detected", "backend": "vllm"}
{"event": "model_auto_selected", "model": "Qwen/Qwen3-8B", ...}
{"event": "probe_result", ...}                      // --probe only
{"event": "tool_call_probe", "status": "ok", ...}   // --probe --check-tools only
{"event": "template_probe", "status": "ok", ...}    // --probe --check-template only
{"event": "cache_latency_probe", "status": "ok", ...}   // --probe --check-cache only
{"event": "probe_summary", ...}                     // --probe summary event
{"event": "doctor_summary", "status": "pass", ...}  // doctor JSON envelope (stdout or --json-file)
{"event": "doctor_complete", "status": "pass", "json_file": "doctor.json"}   // doctor --json-file only
{"event": "drift_capture", ...}                     // --drift-capture JSON envelope
{"event": "drift_compare", ...}                     // --drift-ref JSON envelope
{"event": "drift_diff", ...}                        // --drift-diff JSON envelope
{"event": "matrix_dry_run", ...}                    // matrix --dry-run JSON envelope
{"event": "matrix_start", ...}                      // matrix sweep start
{"event": "matrix_cell_start", ...}                 // matrix cell start
{"event": "matrix_cell_complete", ...}              // matrix cell completed
{"event": "matrix_cell_rejected", ...}              // matrix cell rejected by preflight
{"event": "matrix_cell_error", ...}                 // matrix cell failed
{"event": "matrix_complete", "json_file": "matrix.json", ...}   // matrix --json-file only
{"event": "dry_run", ...}                           // --dry-run JSON envelope
{"event": "no_discordant_scenarios", ...}           // --scenarios-from-diff with 0 diffs
{"event": "scenario_start", "scenario_id": "TC-01", "index": 0, "total": 15}
{"event": "scenario_result", "scenario_id": "TC-01", "status": "pass", "points": 2, ...}
{"event": "decision_audit_start", ...}              // with --decision-judge
{"event": "decision_audit_result", ...}
{"event": "benchmark_complete", "json_file": "results.json", "final_score": 85}   // --json-file only
{"event": "safety_gate_failed", "safety_warnings": ["..."]}   // --fail-on-safety, before exit 2
{"event": "run_saved", "run_type": "perf", "run_id": "...", "status": "completed", "report_path": "runs/...", "session_id": "..."}
{"event": "log", "level": "warning", "logger": "tool_eval_bench...", "message": "..."}
{"event": "error", "error": "no_server", "message": "..."}
```

## Error codes (structured)

Constants live in `tool_eval_bench.domain.errors`:

| Code | Exit | Meaning |
|---|---|---|
| `connection_failed` | 2 | TCP connection refused, DNS failure, or timeout |
| `http_error` | 2 | Server responded with 4xx/5xx status |
| `detection_failed` | 2 | Unexpected exception during server probing |
| `invalid_response` | 2 | Response body is not valid JSON |
| `no_models` | 3 | Server responded with an empty model list |
| `model_not_available` | 3 | Listed model failed pre-flight inference |
| `no_server` | 2 | Auto-discovery found no server on localhost |
| `invalid_arguments` | 2 | Invalid flags/ranges, malformed `--backend-kwargs`, or `--json` with a live monitor |
| `run_failed` | 1 | Run aborted after start (resume rejected, setup failed, or mode error; downstream modes continue if `--spec-bench` fails) |

## Common pitfalls

1. **stderr is JSONL**, one JSON object per line rather than one document.
2. **Empty `/v1/models` exits 3**.
3. **Use `--short`** for fast smoke checks; the full suite takes longer (raise `--timeout` above
   `120` s for slow thinking models).
4. **Warmup is automatic**; pass `--no-warmup` only if already warmed, and `--dry-run` to preview.
