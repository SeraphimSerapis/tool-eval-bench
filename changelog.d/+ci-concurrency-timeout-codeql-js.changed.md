**CI reliability, per-test timeouts, and CodeQL JavaScript analysis** — isolated `main` branch
concurrency groups per run (`github.run_id`) in `ci.yml`, `test-extended.yml`, and `codeql.yml` so
consecutive merges no longer cancel intermediate `main` runs or queue behind stalled runs while PR
branches continue cancelling superseded runs; added `pytest-timeout` to the `dev` extra with a
60-second default per-test timeout (`timeout = 60`) in `pyproject.toml` so stalled tests fail fast
with thread stack traces; and added an `Analyze JavaScript` CodeQL job scanning the web UI ES
modules under `/language:javascript-typescript` while preserving the required `Analyze Python`
check name.
