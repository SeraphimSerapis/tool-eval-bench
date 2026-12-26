**Faster Toolscale bootstrap summaries and bounded plugin runner concurrency** — Toolscale's
percentile-bootstrap cache now covers catalogs up to 1,000,000 target-resamples (including the
built-in 68-family × 2,000-resample sweep) with an 8-entry LRU cap, interned float weight pools,
and endpoint-only division via `math.sumprod`, cutting post-run summary latency with bit-identical
intervals. The shared plugin runner `run_concurrent_items` now uses a bounded worker pool of
`min(max(1, concurrency), len(items))` tasks instead of eagerly spawning one task per item,
eliminating quadratic `asyncio.wait` overhead and bounding peak task memory across all benchmark
plugins while preserving ordering, `on_crash` fallback, and immediate abort/cancellation semantics.
