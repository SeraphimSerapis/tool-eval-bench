**Toolscale bootstrap, concurrent template probing, and shared HTTP probe caching** adds a
constant-value fast path and bounded pure-stdlib cached resample plans (`math.sumprod` on
Python 3.12+ with a Python 3.11 fallback, no NumPy dependency) to `bootstrap_mean_interval`, and
deduplicates repeated tool-set similarity checks and filler crowding in Toolscale aggregation.
Chat-template probe cases now run concurrently via `asyncio.gather` while preserving case order.
`collect_run_context` overlaps `git` SHA lookup with engine probing, and an explicit
loop-agnostic `ProbeOutcomeCache` shares probe outcomes and circuit state across backend
detection, run-context collection, and `web/probe.py` (reusing `/v1/models` responses and `Server`
headers) while keeping unreachable and silent servers short-circuited.
