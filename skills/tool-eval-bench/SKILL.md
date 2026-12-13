---
name: tool-eval-bench
description: Benchmark local or hosted LLM endpoints with tool-eval-bench. Use when diagnosing tool-call parsers, chat templates, KV-cache or stream-buffering issues (doctor, probe), measuring token-distribution drift against a reference quant or baseline (drift capture, --baseline, diff), running tool-calling and Hard Mode evaluations, or rendering terminal Braille and A/B shootout cards (card --terminal, --vs --png).
---

# tool-eval-bench

Use `tool-eval-bench` to verify an endpoint's serving stack, measure tool-calling quality across 109 deterministic scenarios (69 standard in categories A through O plus 40 Hard Mode in category P), detect logprob distribution drift, and export terminal or A/B comparison cards.

## Fast checkup with doctor

Run `doctor` first on any unfamiliar server or quantized weights. It checks reachability and model resolution, structured `tool_calls` wire parsing, chat-template replay and token hygiene, a quick cache/latency/burst probe, and a 12-scenario canary covering tool selection, multi-step chaining, error recovery, refusal/safety, structured output, and Hard Mode.

```bash
tool-eval-bench doctor --base-url http://localhost:8000
tool-eval-bench doctor --quick --base-url http://localhost:8000
tool-eval-bench doctor --json --redact-url --base-url http://localhost:8000
```

- Pass `--quick` to run only the reachability, wire, template, and cache/latency probes without the 12-scenario canary.
- Under `--json`, read `stdout` for one strict `doctor_summary` JSON object (URLs are redacted) and treat `stderr` as JSONL progress lines.
- Exit code `0` means critical probes passed (warnings may still appear in the scorecard); exit code `1` means reachability, tool wire parsing, chat-template fidelity, or canary execution failed.

## Server and KV-cache probing

Before running a full suite or blaming model quality, isolate parser, template, and streaming behavior with `probe`.

```bash
tool-eval-bench probe --check-tools --check-template --check-cache --json --base-url http://localhost:8000
tool-eval-bench probe --probe-full --base-url http://localhost:8000
```

- `--check-tools` sends a `probe_ping` call and flags raw markup (such as `<tool_call>` or `[TOOL_CALLS]`) arriving in `content` instead of structured `tool_calls`, or empty `{}` arguments.
- `--check-template` runs paired `tool_replay` and `multi_turn` twin checks and scans replies for leaked control tokens. Pass `--tokenizer /path/to/tokenizer.json` on offline hosts without a cached Hugging Face tokenizer.
- `--check-cache` measures idle TTFT baseline, prefix-cache restoration speedup (`cached_tokens` hit rate and inferred KV block size when exposed), and SSE delta buffering.
- `--probe-full` runs tool, template, and full 4-term latency-fit probes together.
- Under `--json` with any extended check flag, `stdout` emits one `probe_summary` JSON envelope with redacted URLs while `stderr` streams per-probe JSONL events.

## Token-distribution KL drift

Measure quantization, KV-cache quantization, or hosted-provider drift without running full end-to-end tasks. Record a lossless BF16 or reference baseline once into a `.kl.json.gz` pack, then score candidates against the exact same prompt prefixes and token vocabulary.

```bash
# 1. Capture a reference distribution pack from a BF16/reference endpoint
tool-eval-bench drift capture -o bf16.kl.json.gz --base-url http://ref-host:8000

# 2. Compare a live quantized or remote candidate against the captured pack
tool-eval-bench drift --baseline bf16.kl.json.gz --base-url http://localhost:8000

# 3. Compare two captured packs strictly offline (no HTTP calls, no SQLite writes)
tool-eval-bench drift diff bf16.kl.json.gz fp8.kl.json.gz
```

- Drift capture requires neutral sampling (`temperature=1.0`, `top_p=1.0`, `stream=False`). Do not pass conflicting sampler overrides.
- Mid-turn completion probes target `/v1/completions` or llama.cpp `/completion`; only `chat_turn_start` probes use `/v1/chat/completions`. Endpoints that censor logprobs, renormalize top-K probabilities silently, or return raw logits fail capability preflight rather than reporting fake low KL.
- Inspect both `kl_lb_nats` (exact tail-safe lower bound) and `jsd_lb_bits`, along with `same_top1` and `ref_winner_in_cand_topk`, separated by stratum (`tool_select`, `tool_args_schema`, `tool_args_value`, `reasoning`, `prose`, `turn_start`).

## Benchmarks and A/B cards

Run the standard suite, Hard Mode, long-context throughput, or accuracy plugins, then render cards locally or for sharing.

```bash
# Scored tool-call runs
tool-eval-bench run --short --seed 42
tool-eval-bench run --hardmode --seed 42 --parallel 4

# Print a zero-dependency Unicode Braille card right in the terminal
tool-eval-bench card --terminal

# Render a side-by-side A/B shootout SVG and 2x PNG (needs tool-eval-bench[card])
tool-eval-bench card <baseline-session> --vs <candidate-session> --png --hardware "RTX 5090 32GB"
tool-eval-bench card --run <run-a> --vs-run <run-b> --terminal
```

- `card --terminal` writes nothing to disk unless `-o PATH` is passed and requires no optional `resvg-py` install.
- Comparison cards (`--vs` or `--vs-run`) default to `landscape` (1600x900) unless `--layout portrait` is passed explicitly, and attach paired 3-tier sign-test and McNemar statistics when both sides resolve completed `tool_eval` runs.
- Pass `--hardware TEXT` for the hardware chip on the card because hardware is never auto-detected.

## Common pitfalls to avoid

- **Thinking-mode parity.** Keep `--no-think` (or matching `chat_template_kwargs`) identical across A/B runs. Reasoning-enabled models spend output tokens inside thinking blocks, which can exhaust tight `max_tokens` limits or leave answers trapped in reasoning (`answer_in_thinking`). Record both settings clearly and never compare a `--no-think` run directly against a thinking-enabled run as an apples-to-apples quant delta.
- **Buffered tool-call streams.** Many serving stacks buffer SSE chunks until a tool call finishes parsing, delivering the entire payload in one or two bursts (`stream_buffered=True`). Client-measured TTFT and decode tok/s on buffered streams are artifacts of parser buffering unless reconciled with server `timings`. Check `doctor`, `probe --check-cache`, and `[buffered]` warnings on terminal cards before trusting tok/s comparisons.
- **KV-cache capacity vs advertised context.** Hybrid-attention and quantized-KV servers can advertise a large `max_model_len` while holding a smaller usable KV cache or clearing prefix blocks under load. Watch `cached_tokens` drop rates, inferred KV block sizes, and `--context-pressure` / `--perf-preset long` window-cap warnings (`capped at X by the Y window`) before diagnosing a model retrieval regression.
- **Comparability cohorts.** `tool-eval-bench` groups leaderboard and `compare` runs by `config_fingerprint` and rubric versions (`eval_rubric_version`, `locale_version`, `noise_version`). Keep `--seed`, `--temperature`, `--max-turns`, and scenario selections consistent across A/B comparisons, and check `comparability_warnings` before claiming a gain.
