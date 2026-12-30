**Compact SQLite summaries for non-`tool_eval` runs and externalized context-pressure traces (schema v9)**:
Persisted compact run summaries in `leaderboard_summary_json` now cover all run types (`perf`, `spec-bench`,
`context-pressure`, `kl-drift`, `needle`, `matrix`, `gsm8k`, `mmlu`, `mmlu-pro`, `ifeval`, `toolscale`,
`decision`, and custom modes), guarded `tool_eval`-only SQL JSON projections in `list_web_summaries()` and
`list_session_summaries()`, and externalized nested `context-pressure` `level_results[].scenario_results[].raw_log`
traces into `scenario_traces` with lossless rehydration on `get()` / `get_many()`. Existing databases migrate
forward automatically to schema v9, eliminating multi-megabyte `scores_json` overflow scans on web run lists
and session sibling lookups.
