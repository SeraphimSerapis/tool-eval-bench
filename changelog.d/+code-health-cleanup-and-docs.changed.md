**Plugin report helpers, strict CLI JSON output, dead-code cleanup, and doc sync** extracts
`stratified_sample`, `render_error_analysis`, `render_failure_table`, and `render_failure_samples`
into `plugins/_runner.py` and migrates `gsm8k`, `ifeval`, `mmlu`, and `mmlu_pro` while preserving
existing report wording. All five CLI JSON emitters (`run_io`, `doctor`, `matrix`, `drift`,
`retest_diffs`) unify on strict RFC 8259 `write_json_output` (`allow_nan=False`, trailing newline).
`cli/arg_validation.py` and `cli/reviewer.py` share `parse_json_object_arg`, and
`cli/leaderboard.py` reuses canonical `CATEGORY_LABELS`. Removes unused `print_final_report`,
legacy throughput matrix-sweep helpers and `ThroughputSample.peak_tg_tps` (keeping
`fit_prefill_floor` and its helpers), and private `plugins/_thinking.py`; migrates internal
`RateLimitObserver`/`RateLimitStatus` imports directly to `adapters/http_retry.py`; and updates
`docs/architecture.md`, `docs/adding-a-plugin.md`, `docs/cli-reference.md`, `AGENTS.md`, and
`tests/test_documented_counts.py` to catch drift automatically.
