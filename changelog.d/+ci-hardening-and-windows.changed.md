**CI hardening, layer coverage floors, and Windows I/O safety** tightens all GitHub Actions
workflows with least-privilege permissions, `persist-credentials: false`, explicit job timeouts,
and `actions` scanning in CodeQL. `release.yml` splits `build` and `draft-release` so write
permissions only exist during release creation, checks out the validated release tag on manual
dispatch, runs Python `3.13`, and adds concurrency cancellation. CI now runs `node --check` on web
static ES modules and verifies built wheels via shared `scripts/smoke_test_wheel.py` alongside
`twine check --strict`, while `dependency-audit.yml` scans all runtime extras (`web`, `card`,
`perf`, `hf`) with pinned `pip-audit==2.10.1`. `scripts/check_module_coverage.py` adds weighted
line-and-branch `LAYER_FLOORS` across all 11 package prefixes. Scripts and tests enforce explicit
UTF-8 text/subprocess encoding and `contextlib.closing()` around SQLite connections, backed by
AST and workflow hygiene tests.
