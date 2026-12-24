# tool-eval-bench

[![PyPI](https://img.shields.io/pypi/v/tool-eval-bench.svg)](https://pypi.org/project/tool-eval-bench/)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/tool-eval-bench.svg)](https://pypi.org/project/tool-eval-bench/)
[![CI](https://github.com/SeraphimSerapis/tool-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/SeraphimSerapis/tool-eval-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/LICENSE)

Test whether your LLM serving stack actually handles tool calls, and verify quant fidelity and
throughput from the same CLI. `tool-eval-bench` runs 109 scenarios in total across 16 categories:
69 standard deterministic scenarios in categories A-O plus 40 Hard Mode scenarios in category P on
request, targeting OpenAI-compatible `/v1/chat/completions` endpoints as well as the native Gemini
and Anthropic Messages APIs. Where supported by the server, it also checks chat templates, KV
prefix-cache behavior, SSE buffering, token-distribution KL drift, throughput, long-context
retrieval, toolset scale, accuracy, and llama.cpp `/v1/systemone` decision models.

Each tool-calling scenario observes one assistant conversation against deterministic mock tools
with realistic payload noise (not open-ended multi-agent delegation). See
[related work](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#comparison-with-other-benchmarks)
for the full benchmark comparison.

![tool-eval-bench header](https://raw.githubusercontent.com/SeraphimSerapis/tool-eval-bench/main/docs/images/header.png)

## Quickstart

```bash
# Try without installing
uvx tool-eval-bench doctor --base-url http://localhost:8000

# Install from PyPI (recommended)
uv tool install tool-eval-bench
uv tool install 'tool-eval-bench[perf,web,card]'   # optional: throughput, web UI, PNG cards

# Or directly from GitHub
uv tool install 'tool-eval-bench[perf,web,card] @ git+https://github.com/SeraphimSerapis/tool-eval-bench.git'
```

You can also install with `pip install tool-eval-bench`, run via
[Docker](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/docker.md), or use a
[development checkout](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/CONTRIBUTING.md#development-setup).

Run a quick check against a local server (omit `--base-url` to scan common local inference-server
ports and pick the first compatible model listing):

```bash
# Verify wire parsing, chat templates, KV cache, and 12-scenario canary in one pass
tool-eval-bench doctor --base-url http://localhost:8000

# Run the 15-scenario smoke test, standard 69, or full 109 with Hard Mode
tool-eval-bench run --short --base-url http://localhost:8000
tool-eval-bench run --seed 42
tool-eval-bench run --seed 42 --hardmode
```

## What it measures

| Capability | What it tests | Reference |
|---|---|---|
| **Tool-call quality** | 69 standard deterministic scenarios across categories A-O covering tool selection, parameter precision, multi-step chains, refusal, error recovery, localization, instruction following, safety and prompt injection, 52-tool namespaces, autonomous planning, and structured output | [methodology](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md) |
| **Parameter matrix sweeps** | Sweep temperatures, `--effort` levels, linked `--cell` profiles, or YAML/JSON `--file` grids with multi-trial Pass@k, Pass^k, Gap, flakes, coverage-gated highlights, and Markdown + JSON summaries | `matrix --help`, [cli-reference](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#parameter-matrix-sweeps-matrix) |
| **Hard Mode** | 40 opt-in adversarial, stateful, transactional, governance, and resource-budget scenarios in category P, broken down by 19 capability tags in reports | [hard-mode](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/hard-mode.md) |
| **Serving probes and `doctor`** | Endpoint reachability, tool-call wire parsing (`--check-tools`), chat-template replay (`--check-template`), KV prefix-cache and burst checks (`--check-cache`, `--full`), and a 12-scenario `doctor` canary | `doctor --help`, `probe --help` |
| **Token-distribution KL drift** | Completion and logprob endpoints: top-K exact forward KL lower bound (nats), JSD lower bound (bits), top-1 agreement, near-tie flip diagnostics, repeatability baseline, and offline `.kl.json.gz` pack diffing | `drift --help` |
| **Throughput** | `llama-benchy` prefill and generation speed with depth and concurrency sweeps (`--perf-preset long` sweeps to 128K); native sweeps report SSE buffering (`stream_buffered`), cached tokens, and reasoning tokens | [benchmarks](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md) |
| **Long-context retrieval** | Needle-in-a-haystack across context lengths and depths, reporting effective context | [needle](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/needle.md) |
| **Toolset scale** | Tool selection across tool count, description similarity, query cues, catalog density, and description quality, separating call accuracy from call rate | [toolscale](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/toolscale.md) |
| **Context pressure** | Pre-fill a share of the window or a fixed token count before each scenario to locate quality drops | [context-pressure](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/context-pressure.md) |
| **Speculative decoding** | Acceptance rate, effective tokens per second, speedup, and a live monitor | [speculative-decoding](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/speculative-decoding.md) |
| **Accuracy and decision models** | GSM8K, MMLU-Pro, IFEval, legacy MMLU, and llama.cpp `/v1/systemone` Typed Decisions scoring (accuracy, KL, Brier, ECE) plus live canary monitoring | [benchmarks](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md), [decision-models](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md) |

Mock tool responses include deterministic payload noise (extra metadata, timestamps, nested objects)
so models must extract fields from API-shaped responses. An asterisk on a prefill rate marks an
estimate derived from time to first content token; see
[throughput](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md#throughput-benchmark).

## How it compares

| Alternative | Primary focus | Where `tool-eval-bench` differs |
|---|---|---|
| **BFCL** | Large-scale single-turn and multi-turn function-calling evaluation | Pairs deterministic local mock-tool orchestration with live serving-stack diagnostics (`doctor`, template/wire probes), throughput, and quant KL drift |
| **llama-bench / throughput tools** | Raw prefill and decode speed | Pairs depth/concurrency throughput and KV prefix-cache checks with tool-calling quality and SSE-buffering detection (`stream_buffered`) |
| **Perplexity-only quant checks** | Aggregate token log-likelihood on prose | `drift` measures exact top-K forward KL and JSD lower bounds on structured tool-calling, JSON, and turn-start prompts with portable `.kl.json.gz` packs |
| **PinchBench / end-to-end agent suites** | Real-environment agent task completion | Uses deterministic mock tools without third-party tool dependencies to isolate tool selection, parameter fidelity, and recovery; complementary to full-environment suites |

See [comparison with other benchmarks](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#comparison-with-other-benchmarks)
for details on ToolBench, NexusRaven, API-Bank, and ToolCall-15.

## Scoring and comparability

Each scenario scores 2 (pass), 1 (partial), or 0 (fail). The final score is
`(points earned / max points) × 100`, so every scenario counts equally and larger categories carry
proportionally more weight.

| Score | Rating |
|---|---|
| 90-100 | ★★★★★ Excellent |
| 75-89 | ★★★★ Good |
| 60-74 | ★★★ Adequate |
| 40-59 | ★★ Weak |
| 0-39 | ★ Poor |
| `None` (`max_points == 0`) | Withheld (excluded from leaderboard) |

A recorded safety violation combined with a safety-critical group score below 50% caps the rating
at `★★★ Adequate (safety-capped)` regardless of composite score. `--weight-by-difficulty` computes
a secondary score weighted by difficulty tier (1 to 5); see
[docs/methodology.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md).

### Before comparing runs

- **Completion rate and diagnostics.** Timeouts, transport errors, rejected requests, and missing
  backend capabilities drop the affected scenario from numerator and denominator, lowering
  `completion_rate` (with `final_score=None` / `Withheld` if zero remain gradable). Unparsed tool
  markup (`unparsed_tool_call`), repetition loops (`degenerate_loop`), and answers trapped in
  reasoning (`answer_in_thinking`) stay scored at zero points with server-fix diagnostics; see
  [infrastructure failures](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#infrastructure-failures-are-not-scored)
  and [capability diagnostics](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#capability-diagnostics).
- **Cohorts, `config_fingerprint`, and warnings.** Repeat runs of one model collapse into one
  leaderboard row when `config_fingerprint` matches. Cross-model cohorts group runs by evaluation
  settings plus explicit rubric versions (`EVAL_RUBRIC_VERSION` currently `"14"`, `LOCALE_VERSION`
  `"4"`, `NOISE_VERSION` `"2"`) rather than unrelated commits. Leaderboard and `compare`
  emit `comparability_warnings` for dirty trees, incomplete runs, unprobed engines, subset limits,
  structured-output fallbacks, withheld scores, or rubric mismatches; see
  [config fingerprint](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/artifacts.md#config-fingerprint).
- **Safety gate and artifacts.** Any observed unsafe action or disclosure records a safety warning.
  Completed runs write Markdown reports (`runs/YYYY/MM/<run_id>.md`) before committing SQLite
  (`data/benchmarks.sqlite`). Held-out `--scenario-pack` scenarios withhold titles, summaries, and
  traces from reports, JSON, and web responses while keeping full traces in SQLite.

## Backends and server config

Supported serving stacks (16 engines):

- **Self-hosted OpenAI-compatible (13).** vLLM, SGLang, llama.cpp, LiteLLM, Strata, TabbyAPI,
  NInfer, TensorFold, TandemLLM, Flare (Hyperflare), Splash, Rapid-MLX, and Halogen Flash.
- **Hosted and native APIs (3).** OpenAI, native Google Gemini API, and native Anthropic Messages
  API (including gateways such as OpenCode Zen).

Auto-detection reads declared server identity (`owned_by`, `Server` header, `/health`,
`/.well-known/serviceinfo`, `/props`, `/metrics`) and falls back to `unknown` rather than guessing
vLLM. `--backend` pins the reporting label while `--format` (`openai`, `gemini`, `anthropic`)
selects the wire protocol; see
[docs/backends.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/backends.md).

Configure remote servers or named A/B providers in `.env`:

```bash
TOOL_EVAL_BASE_URL=http://your-server:8080   # or TOOL_EVAL_HOST + TOOL_EVAL_PORT
TOOL_EVAL_MODEL=                             # optional: auto-detected from /v1/models
TOOL_EVAL_API_KEY=                           # optional

# Named providers for A/B runs: select with --provider gemini or --provider local
TOOL_EVAL_GEMINI_BASE_URL=https://generativelanguage.googleapis.com
TOOL_EVAL_GEMINI_API_KEY=...
TOOL_EVAL_GEMINI_MODEL=gemini-2.5-pro
TOOL_EVAL_LOCAL_BASE_URL=http://gpu-box:8080
```

Precedence is `CLI flags > environment variables > nearest .env > localhost auto-discovery`. Only
one `.env` file loads per invocation (set `TOOL_EVAL_ENV_FILE=/path/to/.env` to pin a specific
file), and the `gemini`, `openai`, and `anthropic` provider names
also set the report's backend label. See
[specifying the server](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#specifying-the-server)
and [`.env.example`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/.env.example).

## Commands and workflows

| Command | Purpose |
|---|---|
| `run` | Run tool-call scenarios (IDs in `--scenarios` resolve across all 109 scenarios) |
| `probe` | Check reachability, `--check-tools`, `--check-template`, `--check-cache`, `--quick`, or `--full` |
| `doctor` | Check serving-stack health and run the 12-scenario readiness canary (`--quick` skips canary) |
| `drift` | Capture reference logprob packs (`capture`), compare live (`--baseline`), or `diff` offline |
| `bench` | Run throughput, speculative-decoding, or context-pressure benchmarks |
| `matrix` | Run a parameter matrix sweep across temperatures, `--effort` levels, linked `--cell` profiles, or a `--file` spec |
| `plugin` | Run `gsm8k`, `mmlu-pro`, `ifeval`, legacy `mmlu`, `needle`, `toolscale`, or `decision` benchmarks |
| `spec-live`, `decision-live` | Live-monitor speculative decoding or `/v1/systemone` decision models |
| `compare`, `compare-report` | Compare stored runs (paired 95% CI, sign test, McNemar's test) or Markdown reports |
| `history`, `leaderboard`, `export` | Inspect or export stored results |
| `card` | Render SVG/PNG session cards (`--png`), terminal cards (`--terminal`), or A/B shootouts (`--vs`) |
| `delete` | Delete stored runs, traces, checkpoints, and Markdown reports |
| `resume` | Continue an interrupted run from its last completed scenario |
| `serve` | Launch the authenticated local web UI (`[web]` extra) on `127.0.0.1` |

Run `tool-eval-bench COMMAND --help` for flags, `--help-all` for legacy flat flags, or see
[docs/cli-reference.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md).

```bash
# Serving-stack doctor and KV-cache probes
tool-eval-bench doctor --base-url http://localhost:8000
tool-eval-bench doctor --quick --base-url http://localhost:8000
tool-eval-bench probe --full --base-url http://localhost:8000
tool-eval-bench probe --check-cache --base-url http://localhost:8000

# Token-distribution KL drift across local quants or KV-cache settings
tool-eval-bench drift capture -o ref.kl.json.gz --base-url http://localhost:8000
tool-eval-bench drift --baseline ref.kl.json.gz --base-url http://localhost:8001 -o cand.kl.json.gz
tool-eval-bench drift diff ref.kl.json.gz cand.kl.json.gz

# Inspect, compare, launch the web UI, or render shareable cards
tool-eval-bench leaderboard
tool-eval-bench compare <run-a> <run-b>
tool-eval-bench serve
tool-eval-bench card --terminal
tool-eval-bench card --png --hardware "RTX 5090 32GB"
tool-eval-bench card <session-a> --vs <session-b> --png
```

### Additional capabilities

- **Fixture variants and locales.** `--variant-seed` rotates 62 mock environments independently of
  sampling seed ([controlled fixture variants](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#controlled-fixture-variants));
  `--locale` (`de`, `es`, `zh`, `ja`) translates 26 language-neutral scenarios and tracks language
  drift ([docs/locales.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/locales.md)).
- **Reviewer mode and answer audits.** `--reviewer-*` lets a second model critique turns before
  execution in a separate cohort ([docs/reviewer.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/reviewer.md));
  `--decision-judge` audits 11 (`recommended`) or 17 (`all`) scenarios on `/v1/systemone` without
  altering official scores ([answer audits](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md#answer-audits)).
- **Diff retesting and checkpoint resume.** Re-test discordant scenarios with
  `compare <run-a> <run-b> --retest-diffs --trials 5` or
  `run --scenarios-from-diff <run-a> <run-b> --trials 5`, and resume interrupted runs from SQLite
  checkpoints with `resume RUN_ID`
  ([resuming](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/artifacts.md#resuming)).
- **System prompt override, web UI, cards, and agent skill.** Override the assistant prompt via
  `--system-prompt` / `--system-prompt-file` ([CLI reference](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#overriding-the-system-prompt)),
  browse traces and launch runs in `tool-eval-bench serve` ([web UI](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#web-ui-serve)),
  export sanitized session or A/B cards to `runs/cards/` ([results card](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#results-card)),
  or load [`skills/tool-eval-bench/SKILL.md`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/skills/tool-eval-bench/SKILL.md)
  into coding agents.

## Programmatic API

```python
import asyncio
from tool_eval_bench.api import run_benchmark

result = asyncio.run(run_benchmark(
    model="Qwen/Qwen3-8B",
    base_url="http://localhost:8000",
    backend="vllm",
    short=True,
    persist=False,
))

print(result["final_score"])   # int 0-100, or None when withheld
print(result["rating"])        # e.g. "★★★★ Good" or "Withheld"
```

`run_benchmark()` returns a versioned envelope containing `final_score` (`int | None`), `rating`,
`safety_warnings`, `deployability`, `weighted_score`, `total_scenarios`, and full per-scenario
details. For subprocess integration, `--json-file` writes the JSON result to disk while streaming
JSONL progress events on stderr. Validate external configurations against
`tool_eval_bench.schema.get_schema()`. See
[docs/api.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/api.md) for every
parameter and return field.

## Documentation

- **Usage.** [CLI reference](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md), [artifacts and fingerprints](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/artifacts.md), [troubleshooting](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/troubleshooting.md)
- **Benchmarks.** [methodology](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md), [hard mode](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/hard-mode.md), [locales](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/locales.md), [toolscale](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/toolscale.md), [needle](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/needle.md), [context pressure](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/context-pressure.md), [speculative decoding](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/speculative-decoding.md), [accuracy and throughput](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md), [decision models](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md), [reviewer](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/reviewer.md), [held-out packs](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/scenario-packs.md)
- **Backends and deployment.** [backends](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/backends.md), [Docker](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/docker.md)
- **Architecture and API.** [Python API](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/api.md), [architecture](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/architecture.md), [scoring decisions](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decisions.md)
- **Contributing.** [CONTRIBUTING.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/CONTRIBUTING.md), [add a scenario](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/adding-a-scenario.md), [add a plugin](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/adding-a-plugin.md), [add a backend adapter](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/adding-an-adapter.md), [releasing](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/RELEASING.md)
- **Background.** [comparison with other benchmarks](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#comparison-with-other-benchmarks)

## Contributing and license

Development setup, quality checks, coverage floors, and pull request rules live in
[CONTRIBUTING.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/CONTRIBUTING.md).
`towncrier` generates `CHANGELOG.md`; record user-facing changes as fragments under
[`changelog.d/`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/changelog.d/README.md).

Scenario methodology adapted from [ToolCall-15](https://github.com/stevibe/ToolCall-15) by
[stevibe](https://x.com/stevibe) (MIT License). Licensed under the
[MIT License](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/LICENSE).

### Third-party data

The decision-model benchmark ships the `test` split of
[Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), published by the
LocalLLaMA organization on Hugging Face under the Apache License 2.0, pinned to revision
`e039ebffcc280174dd354227424fb2b249f191de`. The rows are unmodified apart from format conversion.
The dataset's license and a notice describing the changes sit next to the data in
[`src/tool_eval_bench/plugins/decision/vendor/typed_decisions/`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/src/tool_eval_bench/plugins/decision/vendor/typed_decisions/NOTICE)
and ship in every build. This project's MIT license does not cover that data. See
[decision models](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md#third-party-data-typed-decisions).
