**Lazy scenario traces, incremental live observer DOM, and WCAG 2.2 accessibility fixes** adds
`GET /api/runs/{run_id}/scenarios/{scenario_id}/trace` (enforcing held-out and URL redaction),
optional `?include_traces=0` on run detail fetches (keeping `include_traces=1` defaults on
`/api/runs/{run_id}` and `/api/compare`), and SQL-projected sibling session summaries. The
inspector and compare views now expand rows lazily with in-flight request deduplication. The live
observer batches high-frequency updates with `requestAnimationFrame` and patches keyed DOM nodes
incrementally while keeping initial, stop, and terminal renders synchronous. Leaderboard rows
replace focusable `<tr>` handlers with a nested `<button type="button">` and `preserveFocus`,
`.chip` backgrounds composite over `var(--surface)` so all eight chip variants meet WCAG 2.2
contrast in dark and light modes, `.verdict` cards and `#cmp-discordant-selector` wrap cleanly on
narrow viewports, and category letters expose full accessible labels via shared `categoryLegend`
helpers.
