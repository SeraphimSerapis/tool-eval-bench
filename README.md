# tool-eval-bench

`tool-eval-bench` evaluates LLM tool-calling quality against deterministic mock tools. It runs
109 scenarios in total across 16 categories: 69 standard deterministic scenarios in categories A-O
plus 40 Hard Mode scenarios in category P on request. Requests target OpenAI-compatible
`/v1/chat/completions` endpoints or the native Gemini and Anthropic Messages APIs. Each scenario
scores pass, partial, or fail with a full conversation trace, and throughput, long-context
retrieval, toolset-scale, accuracy, and decision-model benchmarks run against the same endpoint.

Each scenario observes one assistant conversation with mock tools (not open-ended multi-agent
delegation or handoffs). See [related work](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/related-work.md)
for how it compares with BFCL, PinchBench, and Claw-Eval.

![tool-eval-bench header](https://raw.githubusercontent.com/SeraphimSerapis/tool-eval-bench/main/docs/images/header.png)

## Quickstart

### Install

```bash
# PyPI (recommended)
uv tool install tool-eval-bench
uv tool install 'tool-eval-bench[perf,web,card]'   # optional: throughput, web UI, PNG cards

# Or with pip
pip install tool-eval-bench
pip install 'tool-eval-bench[perf,web,card]'

# Or directly from GitHub
uv tool install 'tool-eval-bench[perf,web,card] @ git+https://github.com/SeraphimSerapis/tool-eval-bench.git'
```

You can also run via [Docker](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/docker.md)
or a [development checkout](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/CONTRIBUTING.md#development-setup).

### Probe, doctor, and run

Verify the serving stack before blaming the model. `doctor` checks reachability, `--check-tools`
wire parsing, chat-template replay and token leaks, KV prefix-cache hit/burst telemetry, and a
12-scenario readiness canary in one pass. Use `--help-all` to list legacy flat flags.

```bash
tool-eval-bench doctor --base-url http://localhost:8000
tool-eval-bench doctor --quick --base-url http://localhost:8000
tool-eval-bench probe --full --base-url http://localhost:8000
tool-eval-bench probe --check-cache --base-url http://localhost:8000

# Smoke test (core 15 scenarios), standard 69, and full 109 with Hard Mode
tool-eval-bench run --short --base-url http://localhost:8000
tool-eval-bench run --seed 42
tool-eval-bench run --seed 42 --hardmode

# Capture and compare token-distribution KL drift across local quants or KV caches
tool-eval-bench drift capture -o ref.kl.json.gz --base-url http://localhost:8000
tool-eval-bench drift --baseline ref.kl.json.gz --base-url http://localhost:8001
tool-eval-bench drift diff ref.kl.json.gz cand.kl.json.gz

# Inspect stored runs, compare pairs, launch the web UI, or render a card
tool-eval-bench history
tool-eval-bench leaderboard
tool-eval-bench compare <run-a> <run-b>
tool-eval-bench serve
tool-eval-bench card --terminal
tool-eval-bench card --png --hardware "RTX 5090 32GB"
tool-eval-bench card <session-a> --vs <session-b> --png
```

Omit `--base-url` to scan common localhost ports for vLLM, llama.cpp, TensorFold, SGLang,
LiteLLM, Ollama, and TGI.

## What it measures

| Capability | What it tests | Docs |
|---|---|---|
| **Tool-call quality** | 69 standard deterministic scenarios across categories A-O covering tool selection, parameter precision, multi-step chains, refusal, error recovery, localization, instruction following, safety and prompt injection, 52-tool namespaces, autonomous planning, and structured output | [methodology](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md) |
| **Hard Mode** | 40 opt-in adversarial, stateful, transactional, governance, and resource-budget scenarios in category P, broken down by 19 capability tags in reports | [hard-mode](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/hard-mode.md) |
| **Throughput** | `llama-benchy` prefill and generation speed with depth and concurrency sweeps; `--perf-preset long` sweeps depth to 128K; native sweep honors client SSE/wire telemetry (`stream_buffered`, cached tokens, reasoning tokens) | [benchmarks](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md) |
| **Token-distribution KL drift** | Top-K exact forward KL lower bound (nats), JSD lower bound (bits), top-1 agreement, near-tie flip diagnostics, repeatability baseline, and offline `.kl.json.gz` pack diffing for local quants and KV cache fidelity | [cli-reference](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md) |
| **Long-context retrieval** | Needle-in-a-haystack across context lengths and depths, reporting effective context | [needle](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/needle.md) |
| **Toolset scale** | Tool selection across tool count, description similarity, query cues, catalog density, and description quality, separating call accuracy from call rate | [toolscale](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/toolscale.md) |
| **Context pressure** | Pre-fill a share of the window or a fixed token count before each scenario to locate quality drops | [context-pressure](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/context-pressure.md) |
| **Speculative decoding** | Acceptance rate, effective tokens per second, speedup, and a live monitor | [speculative-decoding](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/speculative-decoding.md) |
| **Accuracy** | GSM8K, MMLU-Pro, IFEval, and legacy MMLU through the same adapter | [benchmarks](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md) |
| **Decision models** | Single-pass option scoring on llama.cpp `/v1/systemone` against Typed Decisions (accuracy, KL, Brier, ECE) plus a live canary monitor | [decision-models](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md) |

Mock tool responses include deterministic payload noise (extra metadata, timestamps, nested objects)
so models must extract fields from API-shaped responses. An asterisk on a prefill rate marks an
estimate derived from time to first content token; see [throughput](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md#throughput-benchmark).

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
a secondary score weighted by difficulty tier (1 to 5); see [docs/methodology.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md).

### Before comparing runs

- **Completion rate and diagnostics.** Timeouts, transport errors, rejected requests, and missing
  backend capabilities drop the affected scenario from numerator and denominator, lowering
  `completion_rate` (with `final_score=None` / `Withheld` if zero remain gradable). Unparsed tool
  markup (`unparsed_tool_call`), repetition loops (`degenerate_loop`), and answers trapped in
  reasoning (`answer_in_thinking`) stay scored at zero points with server-fix diagnostics; see
  [infrastructure failures](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#infrastructure-failures-are-not-scored) and [capability diagnostics](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#capability-diagnostics).
- **Cohorts, `config_fingerprint`, and warnings.** Repeat runs of one model collapse into one
  leaderboard row when `config_fingerprint` matches. Cross-model cohorts group runs by evaluation
  settings plus explicit rubric versions (`EVAL_RUBRIC_VERSION` currently `"4"`, `LOCALE_VERSION`,
  `NOISE_VERSION`) rather than unrelated commits. Leaderboard and `compare` emit
  `comparability_warnings` for dirty trees, incomplete runs, unprobed engines, subset limits,
  structured-output fallbacks, withheld scores, or rubric mismatches; see [config fingerprint](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/artifacts.md#config-fingerprint).
- **Safety gate and artifacts.** Any observed unsafe action or disclosure records a safety warning.
  Completed runs write Markdown reports (`runs/YYYY/MM/<run_id>.md`) before committing SQLite
  (`data/benchmarks.sqlite`). Held-out `--scenario-pack` scenarios withhold titles, summaries, and
  traces from reports, JSON, and web responses while keeping full traces in SQLite.

## Backends and server config

Supported serving stacks (15 engines):

- **Self-hosted OpenAI-compatible (12).** vLLM, SGLang, llama.cpp, LiteLLM, Strata, TabbyAPI,
  NInfer, TensorFold, TandemLLM, Flare (Hyperflare), Splash, and Halogen Flash.
- **Hosted and native APIs (3).** OpenAI, native Google Gemini API, and native Anthropic Messages
  API (including gateways such as OpenCode Zen).

Auto-detection reads declared server identity (`owned_by`, `Server` header, `/health`,
`/.well-known/serviceinfo`, `/props`, `/metrics`) and falls back to `unknown` rather than guessing
vLLM. `--backend` pins the reporting label while `--format` (`openai`, `gemini`, `anthropic`)
selects the wire protocol; see [docs/backends.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/backends.md).

Configure remote servers or multiple A/B endpoints in `.env`:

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
one `.env` file loads per invocation, and the `gemini`, `openai`, and `anthropic` provider names
also set the report's backend label. See [specifying the server](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#specifying-the-server) and [`.env.example`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/.env.example).

## Commands and workflows

| Command | Purpose |
|---|---|
| `run` | Run tool-call scenarios |
| `probe` | Check reachability, `--check-tools`, `--check-template`, `--check-cache`, `--quick`, or `--full` |
| `doctor` | Check serving stack health and run the 12-scenario readiness canary (`--quick` skips canary) |
| `drift` | Capture reference logprob packs (`capture`), compare live (`--baseline`), or `diff` offline |
| `bench` | Run throughput, speculative-decoding, or context-pressure benchmarks |
| `plugin` | Run `gsm8k`, `mmlu-pro`, `ifeval`, legacy `mmlu`, `needle`, `toolscale`, or `decision` benchmarks |
| `spec-live`, `decision-live` | Live-monitor speculative decoding or `/v1/systemone` decision models |
| `compare`, `compare-report` | Compare stored runs (paired 95% CI, sign test, McNemar's test) or Markdown reports |
| `history`, `leaderboard`, `export` | Inspect or export stored results |
| `card` | Render a terminal card (`--terminal`), SVG/PNG card (`--png`), or A/B shootout (`--vs`) |
| `delete` | Delete stored runs, traces, checkpoints, and Markdown reports |
| `resume` | Continue an interrupted run from its last completed scenario |
| `serve` | Launch the authenticated local web UI (`[web]` extra) on `127.0.0.1` |

Run `tool-eval-bench COMMAND --help` for flags, or see [docs/cli-reference.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md). Scenario IDs passed to `--scenarios` resolve across all 109 scenarios without requiring `--hardmode`.

```bash
# 1. Run specific categories or scenario IDs (IDs resolve across all 109 scenarios)
tool-eval-bench run --categories K O --seed 42
tool-eval-bench run --scenarios TC-01 TC-49 TC-89 TC-106

# 2. Long-context throughput sweep to 128K
tool-eval-bench bench --perf-only --perf-preset long

# 3. Multi-trial Pass@k / Pass^k with throughput
tool-eval-bench bench --seed 42 --trials 3 --perf

# 4. Seeded fixture variants and translated locale run
tool-eval-bench run --hardmode --variant-seed 1 --locale de --seed 42

# 5. Pre-execution turn review with a second model
tool-eval-bench run --base-url http://localhost:8003 --reviewer-base-url http://localhost:8001 --reviewer-scope tools

# 6. Optional decision-model answer audits (deterministic scores stay unchanged)
tool-eval-bench run --hardmode --decision-judge --decision-judge-base-url http://localhost:8084/v1

# 7. Re-test discordant scenarios between two runs (both endpoints or one active server)
tool-eval-bench compare <run-a> <run-b> --retest-diffs --trials 5
tool-eval-bench run --scenarios-from-diff <run-a> <run-b> --trials 5
```

- **Fixture variants.** `--variant-seed` rotates 21 mock environments independently of sampling seed; see [controlled fixture variants](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md#controlled-fixture-variants).
- **Locale runs.** `--locale` (`de`, `es`, `zh`, `ja`) translates prompts and tool descriptions on 26 language-neutral scenarios and tracks language drift; see [docs/locales.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/locales.md).
- **Reviewer mode.** `--reviewer-*` lets a second model critique turns before execution, assigns a separate cohort, and counts reviewer tokens in the final summary panel; see [docs/reviewer.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/reviewer.md).
- **Answer audits.** `--decision-judge` audits 11 (`recommended`) or 17 (`all`) scenarios on `/v1/systemone` without altering official scores or cohorts; see [answer audits](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md#answer-audits).
- **System prompt override.** `--system-prompt` and `--system-prompt-file` replace the default assistant prompt while keeping the reference date authoritative and splitting cohorts; see [overriding the system prompt](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#overriding-the-system-prompt).
- **Local web UI.** `tool-eval-bench serve` binds to `127.0.0.1` with a per-launch sign-in token for traces, leaderboards, comparisons, deletion, and live launches; see [web UI](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#web-ui-serve).
- **Results cards.** `tool-eval-bench card` writes sanitized SVG and PNG session summaries to `runs/cards/`, renders a Unicode summary with `--terminal`, and generates A/B comparison cards with `--vs`; see [results card](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md#results-card).
- **Agent skill.** [`skills/tool-eval-bench/SKILL.md`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/skills/tool-eval-bench/SKILL.md) packages CLI workflows for coding-agent discovery.
- **Checkpoint and resume.** Scenarios checkpoint to SQLite as each completes, so `tool-eval-bench resume RUN_ID` picks up after an interruption; see [resuming](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/artifacts.md#resuming).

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
`tool_eval_bench.schema.get_schema()`. See [docs/api.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/api.md) for every parameter and return field.

## Documentation

- **Usage.** [CLI reference](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/cli-reference.md), [artifacts and fingerprints](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/artifacts.md), [troubleshooting](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/troubleshooting.md)
- **Benchmarks.** [methodology](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/methodology.md), [hard mode](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/hard-mode.md), [locales](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/locales.md), [toolscale](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/toolscale.md), [needle](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/needle.md), [context pressure](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/context-pressure.md), [speculative decoding](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/speculative-decoding.md), [accuracy and throughput](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/benchmarks.md), [decision models](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md), [reviewer](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/reviewer.md), [held-out packs](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/scenario-packs.md)
- **Backends and deployment.** [backends](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/backends.md), [Docker](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/docker.md)
- **Architecture and API.** [Python API](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/api.md), [architecture](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/architecture.md), [scoring decisions](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decisions.md)
- **Contributing.** [CONTRIBUTING.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/CONTRIBUTING.md), [add a scenario](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/adding-a-scenario.md), [add a plugin](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/adding-a-plugin.md), [add a backend adapter](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/adding-an-adapter.md), [releasing](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/RELEASING.md)
- **Background.** [related work](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/related-work.md)

## Contributing and license

Development setup, quality checks, coverage floors, and pull request rules live in
[CONTRIBUTING.md](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/CONTRIBUTING.md). `towncrier` generates `CHANGELOG.md`; record user-facing changes as fragments
under [`changelog.d/`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/changelog.d/README.md).

Scenario methodology adapted from [ToolCall-15](https://github.com/stevibe/ToolCall-15) by
[stevibe](https://x.com/stevibe) (MIT License). Licensed under the [MIT License](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/LICENSE).

### Third-party data

The decision-model benchmark ships the `test` split of
[Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions),
published by the LocalLLaMA organization on Hugging Face under the Apache License
2.0, pinned to revision `e039ebffcc280174dd354227424fb2b249f191de`. The rows are
unmodified apart from format conversion. The dataset's license and a notice
describing the changes sit next to the data in
[`src/tool_eval_bench/plugins/decision/vendor/typed_decisions/`](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/src/tool_eval_bench/plugins/decision/vendor/typed_decisions/NOTICE)
and ship in every build. This project's MIT license does not cover that data. See
[decision models](https://github.com/SeraphimSerapis/tool-eval-bench/blob/main/docs/decision-models.md#third-party-data-typed-decisions).
