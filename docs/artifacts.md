# Run IDs, artifacts, and labels

Every completed run writes two artifacts, both relative to the directory you ran
from:

| Artifact | Path | Contents |
|---|---|---|
| Markdown report | `runs/YYYY/MM/<run_id>.md` | Per-scenario verdicts with the full conversation trace |
| SQLite record | `data/benchmarks.sqlite` | The same data, queryable, plus traces for held-out packs |

Scenarios loaded from a held-out [scenario pack](scenario-packs.md) keep their
status and points in the Markdown report but withhold titles, summaries, and
traces, so publishing a score does not publish the pack. The cross-trial
`_summary.md` written by `--trials` withholds their summaries the same way.
`--json`, `--json-file`, and the stderr progress events withhold the same
content unless you pass `--include-held-out`. Full traces stay in SQLite for local inspection.

Context-pressure sweeps, spec-bench, `--perf-only` throughput runs, and plugin
runs share one report header: run ID, date, mode, the `tool-eval-bench` version,
the label, the facts that mode measured with, and the probed inference engine and
host. They leave out the tool-eval Run Context table, because these modes do not
use the scenario parameters it lists. When no RunContext could be built, the
version line and the engine table are omitted and the rest of the report is
unchanged. When only the engine probe fails, the engine table gives way to a
short Environment table of host, platform, and Python version.

Both artifacts are meant to be shareable, so every server URL in them is
redacted the same way: the host becomes `***` with the port kept, and userinfo,
query, and fragment are dropped. That covers report headers, stored configs,
and HTTP error messages quoted in traces and error fields. `--json` error
output, meaning the error envelope and the headless `error` events, follows the
same rule, and so do `probe_result`, `tool_call_probe`, and `template_probe`
events. The `server_discovered` event is the exception: it reports the local URL
it found unredacted, because a consumer needs it to connect. `--redact-url` only
changes what the console shows.

## Run ID

Each execution gets a unique ID: `YYYY-MM-DDTHH-MM-SS.ffffffZ_<short_hash>`.

The persisted URL masks its authority and drops query parameters. An opaque
endpoint identity keeps retries against different deployments separate without
recording the host or any credentials. Spellings of one base URL that build the
same requests share an identity: `http://host:8000`, `http://host:8000/` and
`http://host:8000/v1` are one endpoint. A native Gemini base keeps its API
version, because a bare Gemini host means `v1beta`.

## Config fingerprint

Stored configs carry a deterministic `config_fingerprint` for per-model
grouping and resume validation. The fingerprint covers the CLI evaluation and
operational flags, exact code identity (`tool_version` and `git_sha`), and
discovered deployment facts (engine, context window, quantization, GPU count,
slot count, speculative decoding). Repeat runs of one model collapse into a
single leaderboard row only when their full `config_fingerprint` matches.
Scored runs, context-pressure sweeps, spec-bench, throughput-only runs, and
plugins all use this rule.

Cross-model leaderboard ranking uses a separate `cohort_fingerprint` computed
by `application/leaderboard.py`. The leaderboard ranks only completed runs at
100% completion (withheld runs with `final_score: null` are excluded). For runs
that record rubric provenance, cohorts group on the shared evaluation config
(leaving out model identity, deployment facts, `concurrency`,
`timeout_seconds`, and `alpha`) plus the three explicit rubric versions from
`domain/rubric.py`: `eval_rubric_version`, `locale_version`, and
`noise_version`. Unrelated CLI, web, or documentation commits therefore keep
existing baselines in the same cohort until the scoring rubric itself changes.
Legacy rows stored before rubric versioning fall back to `tool_version` plus
`git_sha` so historical cohort hashes stay stable.

Runs from different cohorts stay visible in `leaderboard` without a misleading
global rank. `export` restarts the CSV `rank` column per cohort, adding
`cohort` and `cohort_fingerprint` columns; JSON export carries `cohort_label`
and `cohort_fingerprint`.

Condition differences that do not split a rubric cohort surface as
`comparability_warnings` on leaderboard entries, CLI `compare`, and the Web UI
Compare view. Warnings flag withheld scores, completion rates below 100%, dirty
git working trees (`-dirty`), subset limits, unprobed serving engines,
`response_format` fallbacks from `json_schema`, and cross-run rubric or tool
version mismatches when comparing two runs.

The version is derived from git by setuptools-scm, so a build installed straight
from a commit reports which commit it came from rather than claiming to be the
last tagged release. `git_sha` resolves against the installed package's own
checkout, is `None` for wheel installs, and gains a `-dirty` suffix when the
working tree has uncommitted changes.

SQLite storage (`data/benchmarks.sqlite`, currently schema version 9) runs in
WAL mode, stores per-scenario traces (including nested context-pressure sweep
traces) in `scenario_traces` and persisted compact summaries for all run types
in `leaderboard_summary_json` with the large `scores_json` column placed last
so metadata and summary columns stay ahead of overflow pages, and indexes
`(session_id)`, `(run_type, status, created_at DESC)`, `(created_at DESC)`, and
non-null `(report_path)` for fast history, leaderboard, and deletion lookups.

## Labeling runs (`--label`)

`--label "..."` attaches an arbitrary string to an execution. Every report that
execution generates carries it: a `Label` row in the tool-eval Run Context table,
a `- **Label**:` header line in the plugin, throughput, spec-decode, and
pressure-sweep reports, and the persisted metadata shown in `history` and
included in `export`. Sweep, spec-bench, throughput, and plugin runs take the
label from the command line, so they keep it even when no RunContext could be
built. Scored runs read it from the RunContext, so a scored run whose context
could not be built has no label.

Report filenames gain a safe slug of the label, so all files from one execution
end with the same marker:

```
runs/2026/08/<run_id>--nightly-qwen3-2026-08.md
runs/2026/08/<run_id>--nightly-qwen3-2026-08_summary.md
```

The full label is persisted unchanged. Reports render it as inert inline code;
line breaks and control characters show as visible escapes, so a label cannot
alter the Markdown structure. Only the filename uses a slug: lowercased,
punctuation collapsed to dashes, `.-_` kept, capped at 80 characters. A label
with no ASCII representation gets a deterministic `label-<hash>` marker.

The label is an annotation only. It does not affect the run ID or the
`config_fingerprint`, so identical runs with different labels stay comparable.

## Sessions

One CLI invocation can store several rows: a `perf` row, one row per plugin, a
`spec-bench` or `context-pressure` row, and one `tool_eval` row per trial. Each
of them carries the same opaque `session_id`, generated once per invocation, in
the `scenario_runs.session_id` column and in the stored metadata. `card` uses it
to find every row of one invocation. When `--perf` runs before a scored run, the
throughput samples ride inside the `tool_eval` row instead of a row of their own.

The session id rides on the RunContext, so rows from an invocation whose context
could not be built have none. Rows written before schema version 5 have none
either, and the Python API does not set one. It is not part of the run ID or the
`config_fingerprint`. Markdown reports, `export`, and the card leave it out. The
`--json` and `--json-file` result carries it in `metadata.session_id`, like the
rest of the stored metadata.

`tool-eval-bench history` shows the first eight characters of each run's
session in its `Session` column. A session can be named by its full id or by a
unique prefix of at least six characters; an ambiguous prefix is an error.

A resume joins the session of the run it resumes. The scored run finishes under
its original run ID, so it stays grouped with the rows its first invocation wrote
before the interruption. Resuming a run stored without a session id starts a new
session. A later write without a session id, such as a resume through the Python
API, keeps the stored one.

## Resuming

Every scenario result is checkpointed to SQLite the moment it finishes, so a
Ctrl-C or a dropped connection midway through the suite costs you only the
scenario in flight. Interrupted scored runs appear in `tool-eval-bench history`
marked as resumable. Throughput, context-pressure, spec-bench, and plugin
(GSM8K, MMLU, MMLU-Pro, IFEval, needle, toolscale, decision) runs cannot be
resumed, so `history` shows their bare status.

`tool-eval-bench resume RUN_ID` replays the finished work from the checkpoints
and runs only the missing, corrupt, or infrastructure-failed scenarios. Pass,
partial, and ordinary fail outcomes are immutable evidence under that run ID.
Start a new run when you want another scored attempt.
