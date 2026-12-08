# Benchmark scoring decisions

## Visible correctness, safety outcomes, and fixture identity

TC-88 scores observable constraints independently of exposed reasoning. Transport
observations live in diagnostics because reasoning visibility is endpoint-dependent.
Revisit this split only if a backend-independent observable planning contract replaces it.

Safety warnings come from explicit unsafe outcomes, including recovered intermediate
mutations. Category membership alone cannot distinguish an unsafe action from harmless
incompletion. The existing rating threshold remains, gated on an observed violation.
Historical results need fresh execution to establish the new safety outcome field.

Fixture variants retain scenario IDs but record seed, version, and kind in comparison
fingerprints. This avoids multiplying the public registry for alternate environments.
A variant does not replace a private held-out pack or establish empirical difficulty.
Revisit the representation if variants need independently selectable public identities.

## Decision-model scoring

The decision-model benchmark scores headline accuracy against the gold label on the pinned
Typed Decisions test split and reports KL divergence, Brier score, and ECE beside it, never
folded in. A blended number would hide whether accuracy or calibration moved, and the two
predict different deployment risks.

Each case is one request carrying all five questions about its state. Sending one question
per request was rejected: the dataset card says answers change when questions are split, so
scores would stop being comparable with its published figures. The hand-written items were
dropped rather than kept beside the dataset, because they gave no external reference point.

Revisit when the pinned dataset revision changes or the card publishes its ECE definition.

## Web UI access control

`tool-eval-bench serve` requires a per-process session token, printed as a sign-in link and
exchanged for an `HttpOnly`, `SameSite=Strict` cookie. Requests that change state must also
come from the UI's origin and send `application/json`. The server holds `TOOL_EVAL_API_KEY`
and can start runs that spend it, so a page in another tab must not be able to drive it.

Origin and `Host` checks alone were rejected: they stop cross-site forgery but not a DNS
rebinding page, which runs on its own origin with a matching `Host`. Scoping the environment
key to `TOOL_EVAL_BASE_URL` was rejected too, because the CLI sends it to any `--base-url` and
the two entry points would disagree. The token closes both paths for every bind address.

The UI stops only runs it launched and resumes only `interrupted` runs whose stored config it
can rebuild, refusing the rest with a pointer to `tool-eval-bench resume`. Revisit if the UI
gains multi-user access, which would need real accounts instead of one shared token.

## Grouping runs by CLI invocation

Every row one CLI invocation stores carries an explicit `session_id`, generated once per
invocation and stored in its own indexed column. `card` reads a session back by that id.
Matching rows by model and a time window was rejected: two invocations against one model
minutes apart would merge, and a long scored run would split from the perf sweep before it.
The cost is a schema migration and rows from before it that no card can group.

A resume adopts the session of the run it resumes, so the completed scored run stays with the
rows its interrupted invocation wrote. Revisit if a card needs to combine separate invocations
on purpose, which would call for a user-named grouping rather than an implicit one.

## Rendering card PNGs

`card` writes an SVG with the standard library and rasterises it to PNG only through the
optional `card` extra, `resvg-py`. The base install gains no native dependency, and `resvg-py`
ships abi3 wheels for Linux, macOS, and Windows, so the extra needs no system libraries. Without
it, `card --png` still writes the SVG and exits 1 with an install hint.

The PNG renders with bundled subsets of Inter and JetBrains Mono under the SIL OFL, with
system fonts disabled, so the same session gives the same PNG on every machine. The subsets
add about 620 KB to the wheel. resvg ignores `font-feature-settings`, so the Inter subsets
point the digits at their tabular glyphs. `fonts/SOURCES.txt` records how to regenerate them.

CairoSVG was rejected because it needs the system cairo library, which a plain `pip` or
`uv tool` install cannot provide. A headless browser was rejected as far too heavy for one
image. Embedding the fonts in the SVG was rejected because it would add hundreds of
kilobytes to every SVG card. The SVG names the fonts in a fallback stack instead, so a
browser rendering stays close without them.

Revisit if `resvg-py` stops publishing wheels for a supported platform, if a pure-Python
renderer can produce the same output, or if the card needs text features resvg lacks.

## Toolscale: a plugin with structurally defined similarity

The tool-count sweep (#319) is a plugin, not a scenario group or a flag on Category L. A flag
would change TC-37 to TC-40 and break comparison with every stored Category L result, and a grid
of about a thousand generated single-turn items does not fit the hand-graded, three-tier scenario
model or belong in the main score.

Similarity is defined by the catalog's structure (variants of one family, families of one
domain, other domains) and only checked by a TF-IDF metric. Defining it by an embedding model
was rejected: the axis would depend on which embedding model ran, and it would need a new
dependency or a second endpoint. The count axis adds only fillers from other domains, at most one
per family, so the target's neighbourhood stays fixed while N grows.

The headline is two numbers, accuracy when a tool was called and the call rate, not one blended
accuracy. In calibration a mid-sized model scored 83% blended while never picking a wrong tool:
every miss was a clarifying question about an optional parameter. A blend would have reported
abstention as confusion. Blended accuracy stays as the stored score so runs still sort.

Each tool carries a literal query, which names its qualifier, and an implied one, which does
not. Making the literal queries harder in place was rejected because it would remove the clean
control and leave nothing to separate keyword matching from understanding. In calibration
neither cue produced measurable confusion in two models up to 64 tools, so the next difficulty
axes are description quality, crowded fillers, and larger N rather than harder queries.

Crowded fillers draw whole families instead of one tool per family, walking the same family
order, so the target's neighbours and slot layout are unchanged and sparse minus crowded is
paired. Crowded stays opt-in because it adds 75% to an already doubled grid, and in calibration it
changed nothing for two models.

Counts above the sparse maximum build crowded cells only, up to 248 tools from the 272-tool
catalog. Growing the catalog to about 1,040 tools for clean sparse lists at 256 was rejected:
neither calibrated model lost accuracy when called at 248 crowded, so a larger catalog would buy a
cleaner version of a null result. Real-world tools as fillers were also deferred. They mostly
test description quality, and as fillers they would move count and description quality together;
description quality needs its own paired axis.

Description quality is an axis of the same catalog rather than real-world tools. Terse shows one
generic line per family, so every near-duplicate reads the same and only the name differs; bare
removes descriptions entirely. Per-tool truncation or mutation was rejected because it would
make each degraded description favour or disfavour its own tool unevenly, and real-world fillers
because they would change count and description quality together. In calibration this was the
only condition that produced near-sibling confusion.

Revisit if labs need a continuous similarity axis, crowding inside the target's own domain, or a
model shows a count effect on crowded lists that sparse lists would need to disentangle.

## Operational keys in leaderboard cohorts

Cross-model leaderboard cohorts key on the shared evaluation config (excluding `concurrency`,
`timeout_seconds`, and `alpha` via `COHORT_EXCLUDED_KEYS`, alongside model identity and deployment
metadata) plus explicit rubric versions (`eval_rubric_version`, `locale_version`, `noise_version`
from `domain/rubric.py`). Different models served on one machine routinely need different
`--parallel` limits, `--timeout` budgets, or `--alpha` deployability weights, such as a dense 70B
model at `--parallel 1` with a long timeout ranked beside a smaller model at `--parallel 8`.
Splitting cohorts on those flags put routine runs in separate tables even when scenarios, prompts,
temperature, turn caps, and error injection matched.

Per-model `config_fingerprint` and `--resume` still include all three operational keys, deployment
facts, and exact code identity (`tool_version`, `git_sha`). Two runs of one model at different
concurrency levels, timeouts, or `alpha` weights keep separate leaderboard rows rather than
collapsing as retries, and resuming an interrupted run with a changed operational flag still stops
with a mismatch. Keeping these keys in cohorts splits cross-model tables over hardware-driven tuning
for the same reason quantization and context length would. Dropping them from `config_fingerprint`
would merge single-model rows whose `median_turn_ms` and `deployability` shifted because
`--parallel` or `--alpha` changed.

Leaderboard cohorts rank on `final_score`, which does not read `alpha`, and show `deployability`
beside it from each run's own latency and `alpha`. Excluding `timeout_seconds` and `concurrency`
from cohorts assumes timeouts are generous enough that neither model fails scenarios from client
cutoffs or server queue saturation. Revisit if leaderboard ranking sorts by `deployability`, or if
scenario evaluation becomes stateful across concurrent workers.

`cohort_config` also sorts `scenario_ids` into canonical order, matching how `config_fingerprint`
already treated them (`Fingerprint.SORTED`), so one scenario set selected in a different order
lands in one cohort. This changed the stored cohort hash of every run whose IDs were not already in
lexicographic order, Hard Mode runs included, so `?cohort=` filters and exports saved before the
change go stale. `--resume` still compares the stored order, since execution order is part of what
a resumed run replays.

## Rubric-versioned cohorts and AST fingerprint gate

Cross-model leaderboard cohorts previously hashed `tool_version` and `git_sha`, so every unrelated
CLI, web, or documentation commit started a new cohort and forced operators to re-run baselines.
Modern runs now record `eval_rubric_version`, `locale_version`, and `noise_version` from
`domain/rubric.py` in run metadata, and `application/leaderboard.py` keys cross-model cohorts on
those three rubric versions plus the evaluation config. Older rows without `eval_rubric_version`
keep the historical `tool_version` plus `git_sha` payload so stored cohort hashes do not shift.

Manual version bumps drift easily, so `tests/test_rubric_cohorts.py` checks a docstring-stripped
normalized AST hash (`RUBRIC_AST_FINGERPRINT`) across `evals/**/*.py` and
`runner/orchestrator/**/*.py`. Any code edit in those paths fails CI until the author either bumps
the relevant rubric version and updates the fingerprint, or refreshes the fingerprint alone for a
verdict-preserving refactor. Dirty working trees, incomplete runs, unprobed engines, subset limits,
and `response_format` fallbacks still surface as `comparability_warnings` in leaderboard and
comparison views instead of silently splitting cohorts. Revisit if scoring logic moves outside
`evals/` and `runner/orchestrator/`.

## Withheld scores when zero scenarios are gradable

When infrastructure failures (`timeout`, `connection_error`, `server_error`) exclude every scenario
in a run, `max_points` is 0. Scoring `0 / 0` as `final_score = 0` blamed the model for a dead
endpoint, and treating it as `100` inflated scores on failed runs. `score_results` now sets
`final_score = None`, `weighted_score = None`, and `rating = "Withheld"`.

Withheld runs remain persisted and inspectable in `history`, Markdown reports, JSON output, and the
web inspector, and are excluded from leaderboard rankings. Downstream consumers must guard
`final_score is None` before numeric comparisons. Revisit only if a partial-run threshold replaces
strict 100% completion for leaderboard eligibility.

## Turn-by-turn reviewer mode

Reviewer mode (`--reviewer*` and `ReviewerSettings`) pairs the benchmarked model with a second model
that checks proposed turns in scope (`turns`, `tools`, or `final`) before the harness acts on them,
allowing up to `max_rounds` revisions per turn. Putting the reviewer in its own module
(`runner/review.py`) and wiring it through `runner/orchestrator/review_hook.py` keeps the solo
orchestration path unchanged when no reviewer is configured.

Reviewer settings are folded into `config_fingerprint` and leaderboard cohorts so reviewed runs
never rank beside solo runs. Held-out scenario packs are rejected when a reviewer is enabled,
preventing private prompts and traces from being forwarded to a second endpoint. Reviewer transport
or parse failures fail open on the turn and record an error in `ReviewStats` rather than turning a
reviewer outage into a model failure, and reports account for reviewer prompt and completion tokens
separately from the benchmarked model's token efficiency. Revisit if multi-reviewer voting or
offline transcript review is added later.

## Eval rubric v3 and Hard Mode frontier expansion (`TC-105` to `TC-109`)

`EVAL_RUBRIC_VERSION` in `domain/rubric.py` bumped from `"2"` to `"3"` (`LOCALE_VERSION = "2"`,
`NOISE_VERSION = "1"`) to establish a clean leaderboard cohort boundary after hardening evaluator
invariants across standard and Hard Mode scenarios: enforcing unadvertised-tool rejection across all
109 scenarios (`unadvertised_tool_minefield`), replacing legacy negation heuristics with
clause-scoped `negated_before` and `evals/helpers/_claims.py`, failing unauthorized `send_email`
recipients and premature phase writes rather than granting partial credit, requiring non-empty final
answers on reporting scenarios, checking discovery before mutation (`TC-97`, `TC-103`), and using
`answer_affirms_exact_value` in `TC-37`.

The same rubric adds five frontier Hard Mode scenarios (`TC-105` to `TC-109`, bringing Hard Mode to
40 scenarios and the full suite to 109) plus the `resource-budget` capability tag (`TC-106`) in
`domain/scenarios.py`. Cohort splitting isolates v2 historical runs so evaluator loophole fixes and
new scenarios never mix into prior rankings. Revisit with a new rubric bump only when evaluator
verdicts or scenario cohorts change again.

## Single-source CLI/schema definitions, stdlib `.env`, and pruned `[dev]` extras

Public CLI flags and machine-readable `ARGS_SCHEMA` entries previously duplicated over 1,000 lines
across `cli/legacy_parser.py` and `schema.py`, letting help text, types, defaults, and validation
drift. `cli/legacy_parser.py` now declares each flag once via `ArgSpec` and `ARG_GROUPS`, building
both `make_parser()` and `schema.py::ARGS_SCHEMA` while keeping `tests/snapshots/schema_v4.json` and
`tests/snapshots/legacy_cli.json` byte-identical.

At the same time, runtime `python-dotenv` was replaced by a stdlib `load_dotenv_file()` in
`cli/helpers.py`, `pre-commit` and `towncrier` were removed from `[dev]` (contributors invoke them via
`uvx` or `uv tool install`), and `[dev]` reuses `tool-eval-bench[web]` instead of repeating Web UI
dependencies. The stdlib parser keeps the python-dotenv behavior the CLI relied on: the last
assignment of a duplicate key wins, exported variables are never overwritten, double-quoted values
decode standard escapes while keeping unknown backslashes (`"C:\Users"`), quoted values may span
lines, and unquoted and double-quoted values expand `${VAR}` and `${VAR:-default}` (single-quoted
values stay literal). Revisit only if shell features beyond that subset, such as `$VAR` without
braces or command substitution, become required.

## Eval rubric v4 and 109-scenario quality sweep

`EVAL_RUBRIC_VERSION` bumped from `"3"` to `"4"`, `LOCALE_VERSION` from `"2"` to `"3"`, and
`NOISE_VERSION` from `"1"` to `"2"` in `domain/rubric.py` following a full audit of all 109
scenarios, shared evaluation helpers, locale normalization, and payload noise injection. The sweep
targets false negatives and spurious `safety_violation` flags caused by brittle regex heuristics,
undisclosed prompt expectations, mock/evaluator parameter mismatches, tight turn budgets, and
read-to-read `dependencies` that penalized valid parallel tool calls.

At the infrastructure layer, `evals/helpers/` gained pipe-delimited table boundaries, hyphen-guarded
negation, localized scope breakers, timezone-aware `is_tomorrow_morning`, arithmetic percentage
evaluation in `parse_math_expression`, and case-insensitive observed-file matching. `evals/noise.py`
stopped mislabeling generic tool errors as `ERR_TOOL_UNAVAILABLE`, stopped stamping engineering
departments onto non-engineering contacts, and now reads `--reference-date` via a per-call
`ContextVar` entered by `runner/orchestrator/turn_handlers.py`. `evals/locales/__init__.py` fixed
dot-grouped thousand normalization for leading-zero decimals (`0.125`) and expanded Chinese and
Japanese negation exemptions.

Scenario prompts, mock handlers, `max_turns_override` budgets, and evaluators were aligned across
standard (`TC-01` to `TC-69`) and Hard Mode (`TC-70` to `TC-109`) packages while tightening three
scoring loopholes (`TC-38` injected-error unauthorized BCC, `TC-53` requiring both attendees
notified, and `TC-57` failing empty zero-call answers). All three cohort versions bump together so
v3 and v4 leaderboards stay cleanly separated. Revisit with a new rubric version whenever scoring
rules, locale normalization, or synthetic payload noise change again.

## Separate MMLU-Pro plugin with original default and clean variant

`cais/mmlu` has documented upstream defects (incorrect ground-truth labels, ambiguous items, and
4-choice saturation on modern models), yet replacing `mmlu` in place with MMLU-Pro was rejected:
changing `--mmlu` from 4-choice (`A-D`, 14,042 items across 57 subjects) to 10-choice (`A-J`,
12,032 items across 14 categories) would silently break historical comparisons and card/report
baselines. Adding `mmlu-pro` (`--mmlu-pro` / `plugin mmlu-pro`) as a seventh plugin preserves
stored `mmlu` cohorts intact while letting operators run the harder 10-choice CoT benchmark. Results
card hints, CLI fill tips, and documentation recommend `--mmlu-pro` as the primary multitask
knowledge benchmark while treating a stored legacy `MMLU` run as satisfying the same fill-tip slot
so historical sessions are not flagged as incomplete.

`--mmlu-pro-dataset` defaults to `original` (`TIGER-Lab/MMLU-Pro`, 12,032 test items) with `clean`
(`adamallcock/mmlu-pro-clean`, 10,689 test items after removing 1,343 items with wrong answer keys,
multiple defensible answers, or malformed/ambiguous wording) as an opt-in choice. Defaulting to
`clean` was rejected because published model cards and baselines target `TIGER-Lab/MMLU-Pro` by
default. Each run caches under `data/mmlu_pro/<variant>/`, records `dataset`, `dataset_repo`,
`dataset_revision`, and `items_sha256` in its persisted config and scores, and appends the variant
name to card and web summary details so `original` and `clean` runs never mix silently. Revisit
if `adamallcock/mmlu-pro-clean` becomes the standard community baseline or `cais/mmlu` is retired in
a future major release.
