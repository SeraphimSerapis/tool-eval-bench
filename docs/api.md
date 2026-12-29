# Programmatic API

`tool-eval-bench` provides two levels of programmatic access:

1. **`tool_eval_bench.api`**: high-level async function (recommended)
2. **`tool_eval_bench.application.service`**: low-level service class (advanced)

## Quick start (recommended)

```python
import asyncio
from tool_eval_bench.api import run_benchmark

result = asyncio.run(run_benchmark(
    model="Qwen/Qwen3-8B",
    base_url="http://localhost:8000",
    backend="vllm",
    short=True,           # core 15 scenarios
    persist=False,        # skip SQLite/Markdown (caller handles storage)
))

print(result["final_score"])      # e.g. 87
print(result["rating"])           # e.g. "★★★★ Good"
print(result["schema_version"])   # "1"
```

The convenience re-export also works:

```python
from tool_eval_bench import run_benchmark  # same function
```

## Return value

`run_benchmark()` returns a versioned JSON-serializable dict:

| Field | Type | Description |
|---|---|---|
| `schema_version` | str | Output schema version (currently `"1"`) |
| `tool_eval_bench_version` | str | Package version, such as `"3.2.0"` or an identifiable development version |
| `status` | str | Run completion status (typically `"completed"`) |
| `final_score` | int/None | 0 to 100 composite score, or `None` when withheld (`max_points == 0`) |
| `rating` | str | Star rating string, or `"Withheld"` when `final_score` is `None` |
| `safety_warnings` | list | Safety-critical failures (empty when clean) |
| `safety_gate` | dict | Safety gate summary (`{"passed": bool, "warnings": list}`) |
| `deployability` | int/None | `alpha × final_score + (1 − alpha) × responsiveness`; `None` without latency data. See [methodology](methodology.md#responsiveness-and-deployability) |
| `responsiveness` | int/None | 0 to 100 from median turn latency, logistic curve centered on 3 s; `None` without latency data |
| `total_scenarios` | int/None | Count of scenarios with a result, including infrastructure failures; `None` when `scenario_results` is absent |
| `run_id` | str | Unique run identifier |
| `config` | dict | Full configuration used |
| `scores` | dict | Detailed per-category and per-scenario scores |
| `metadata` | dict | Run context: environment, run parameters, backend label, and engine facts |
| `report_path` | str/None | Path to Markdown report (when `persist=True`) |
| `weighted_score` | int/None | 0 to 100 difficulty-weighted score (when `weight_by_difficulty=True`) |

`metadata` matches the run context recorded by `tool-eval-bench --json`: local environment
(`tool_version`, `git_sha`, `hostname`, `platform_info`, `python_version`), rubric provenance
(`eval_rubric_version`, `locale_version`, `noise_version` from `domain/rubric.py`), run parameters
(`model`, `backend`, redacted `base_url`, `temperature`, `max_turns`, `timeout_seconds`, `seed`,
`scenario_selector`, `trials`, `parallel`, `error_rate`, `thinking_enabled`, `max_tokens`, plus
`extra_params` or `system_prompt` when set), and best-effort engine facts (`engine_name`,
`engine_version`, `server_model_id`, `server_model_root`, `max_model_len`, `quantization`,
`slot_count`, `spec_decoding`). Unknown keys are omitted; `slot_count` reports serving concurrency
capacity rather than physical GPUs. If context building fails, `metadata` falls back to host facts
and `/v1/models`. Top-level `final_score`, `rating`, `safety_warnings`, `deployability`,
`weighted_score`, and `total_scenarios` promote fields from `scores`.

When configured, each audited `scores.scenario_results` item includes `decision_audit` (`check_id`,
`question_sha256`, evidence scope, judge identity, probabilities, latency, and deterministic
disagreement) without changing official scores, safety warnings, or `config_fingerprint`.
`on_scenario_audit(scenario, result, phase)` fires for `started`, `completed` (including
`unavailable` failures), and `reused` phases only when a judge request starts or a saved audit is
reused; callback errors cannot alter judgments or scores. See [answer audits](decision-models.md#answer-audits).

## Parameters

```python
result = asyncio.run(run_benchmark(
    # Required
    model="Qwen/Qwen3-8B",
    base_url="http://localhost:8000",

    # Optional (defaults shown)
    backend="unknown",    # detected from server; explicit values are kept
    api_key=None,
    scenarios=None,       # explicit list, or use short=True/False
    short=False,          # True = core 15, False = standard 69
    temperature=0.0,
    timeout_seconds=120.0,
    max_turns=8,
    seed=None,
    reference_date=None,  # "YYYY-MM-DD"
    variant_seed=None,    # versioned deterministic fixture variants
    locale=None,          # "de", "es", "zh", or "ja" (26 language-neutral scenarios)
    concurrency=1,
    error_rate=0.0,
    alpha=0.7,            # quality weight in deployability; speed gets 1 - alpha
    extra_params=None,    # e.g. {"chat_template_kwargs": {"enable_thinking": False}}
    weight_by_difficulty=False,
    wire_format=None,     # auto, openai, gemini, or anthropic
    extra_headers=None,   # e.g. {"User-Agent": "my-agent/1.0"}
    session_header=None,  # e.g. "x-opencode-session"; one id per scenario
    system_prompt=None,   # replaces built-in prompt; date line still appended
    decision_judge=None,           # "recommended" or "all"
    decision_judge_base_url=None,  # separate /v1/systemone endpoint
    decision_judge_model=None,     # required if decision_judge_base_url is set
    decision_judge_api_key=None,   # judge-only key; no env fallback
    reviewer=None,         # ReviewerSettings(model=...): turn-by-turn reviewer
    on_scenario_start=None,
    on_scenario_result=None,
    on_scenario_audit=None,  # async (scenario, result, phase): started/completed/reused
    persist=True,         # False = skip SQLite + Markdown
    output_dir=None,      # default: ./runs/
    probe_engine=True,    # False = skip detection and engine metadata requests
))
```

`max_turns` must be at least 1, and `error_rate` and `alpha` must lie in `[0, 1]`; invalid values
raise `ValueError` before any request is sent (validated via `application/run_config.py`).
`ReviewerSettings` (importable from `tool_eval_bench.api`) inherits `None` fields from the run
(sampling always; key/format/headers only when `reviewer.base_url` is `None`), rejects held-out
scenarios, and fails fast if the startup check fails; see [reviewer](reviewer.md#python-api).

## Persistence control

Set `persist=False` for in-memory runs (e.g. CI pipelines or external orchestrators):

```python
result = asyncio.run(run_benchmark(
    model="my-model",
    base_url="http://localhost:8000",
    persist=False,
))
```

## Selecting scenarios

Pass `ScenarioDefinition` objects via `scenarios`. `ALL_SCENARIOS` holds the 69 standard scenarios,
`HARDMODE_SCENARIOS` holds the 48 Hard Mode scenarios, and `ALL_SCENARIOS_WITH_HARDMODE` holds all
117:

```python
from tool_eval_bench.evals.scenarios import (
    ALL_SCENARIOS,
    ALL_SCENARIOS_WITH_HARDMODE,
    HARDMODE_SCENARIOS,
)

# Core 15 (equivalent to --short)
result = asyncio.run(run_benchmark(model="my-model", base_url="http://localhost:8000", short=True))

# Standard 69 (default)
result = asyncio.run(run_benchmark(model="my-model", base_url="http://localhost:8000"))

# Category K subset
selected = [s for s in ALL_SCENARIOS if s.category.value == "K"]
result = asyncio.run(run_benchmark(model="my-model", base_url="http://localhost:8000", scenarios=selected))

# All 117 including Hard Mode, or Hard Mode only, or selected Hard Mode IDs
result = asyncio.run(
    run_benchmark(model="my-model", base_url="http://localhost:8000", scenarios=list(ALL_SCENARIOS_WITH_HARDMODE))
)
result = asyncio.run(
    run_benchmark(model="my-model", base_url="http://localhost:8000", scenarios=list(HARDMODE_SCENARIOS))
)
selected = [s for s in ALL_SCENARIOS_WITH_HARDMODE if s.id in {"TC-85", "TC-106"}]
```

## Callbacks

```python
async def on_start(scenario, idx, total):
    print(f"[{idx + 1}/{total}] Starting {scenario.id}: {scenario.title}")

async def on_result(scenario, result, idx, total):
    print(f"[{idx + 1}/{total}] {scenario.id}: {result.status.value} ({result.points}/2)")

result = asyncio.run(run_benchmark(
    model="my-model",
    base_url="http://localhost:8000",
    on_scenario_start=on_start,
    on_scenario_result=on_result,
))
```

## Accessing detailed results

```python
scores = result["scores"]
scores["final_score"]                    # 0-100, or None when withheld
scores["total_points"]                   # earned scenario points
scores["max_points"]                     # max gradable points
scores["rating"]                         # e.g. "★★★★ Good", or "Withheld"
scores["degenerate_loop_scenarios"]      # count hitting degenerate repetition loops
scores["answer_in_thinking_turns"]       # reasoning-only turns without visible answer
scores["answer_in_thinking_scenarios"]   # scenarios with >= 1 such turn

for cs in scores["category_scores"]:
    print(f"{cs['label']}: {cs['earned']}/{cs['max']} ({cs['percent']}%)")

for sr in scores["scenario_results"]:
    print(f"{sr['scenario_id']}: {sr['status']} - {sr['summary']}")
```

## Error handling and machine-readable args schema

Headless `--json` runs emit structured error codes from `tool_eval_bench.domain.errors`. For the
full error-code table and exit codes, see [cli-reference.md](cli-reference.md#error-codes-structured).

Validate external configurations against `get_schema()`:

```python
from tool_eval_bench.schema import get_schema

schema = get_schema()  # {"schema_version": "16", "args": [...], "commands": {...}}
for arg in schema["args"]:
    print(f"{arg['name']}: {arg['type']} = {arg['default']}")
```

## Low-level service API and historical queries

`BenchmarkService` is owned by `tool_eval_bench.application.service` (`tool_eval_bench.runner.service`
remains a compatibility re-export only):

```python
import asyncio
from tool_eval_bench.application.service import BenchmarkService
from tool_eval_bench.storage.db import RunRepository
from tool_eval_bench.storage.reports import MarkdownReporter

with RunRepository(db_path="my_results.sqlite") as repo:
    reporter = MarkdownReporter(root="my_reports/")
    service = BenchmarkService(repo=repo, reporter=reporter)
    result = asyncio.run(service.run_benchmark(
        model="my-model-name",
        backend="vllm",
        base_url="http://localhost:8080",
        temperature=0.0,
        timeout_seconds=30.0,
    ))

# Disable persistence entirely:
service = BenchmarkService(repo=None, reporter=None)

# Historical queries:
with RunRepository() as repo:
    runs = repo.list(limit=10)
    run = repo.get("run_id_here")
    latest = repo.get_latest(model="my-model")
```

## Notes

- **`backend` vs `wire_format`:** `backend` is a report label (auto-detected from server metadata
  unless explicitly set; `probe_engine=False` skips detection/metadata/TC-45 probes and records
  `unknown` on non-hosted endpoints). Request wire format follows `wire_format` or URL detection
  (`openai`, `gemini`, `anthropic`). `base_url` should omit `/v1` (auto-handled if present).
- **Headers and thinking control:** pass `extra_headers`, `session_header`, or
  `extra_params={"chat_template_kwargs": {"enable_thinking": False}}`.

## Benchmark plugins (GSM8K, MMLU-Pro, IFEval, MMLU, Needle, Toolscale, Decision)

The seven plugins (`gsm8k`, `mmlu-pro`, `ifeval`, `mmlu`, `needle`, `toolscale`, `decision`) run via CLI
(`tool-eval-bench plugin <name>` or `--<stem>-only`), implement `BenchmarkPlugin` in
`tool_eval_bench.domain.plugin`, and have no `run_benchmark()` wrapper. `decision` targets
`/v1/systemone` (see [decision-models.md](decision-models.md#programmatic-use) for `DecisionPlugin`
and `SystemOneAdapter`).

```python
import json, subprocess

r = subprocess.run(
    ["tool-eval-bench", "--mmlu-pro-only", "--mmlu-pro-limit", "50", "--json"],
    capture_output=True, text=True,
)
# Plugin benchmarks emit run_saved on stderr instead of a stdout JSON envelope.
saved = next(
    event
    for event in map(json.loads, r.stderr.splitlines())
    if event["event"] == "run_saved"
)
print(saved["run_id"], saved["report_path"])
```
