Hardened evaluator scoring and regex performance across shared helpers and scenario evaluators:

- Recognized trailing units and currencies (such as `USD`, `dollars`, `degrees`, and `°C`) before copula denials in `_POST_VALUE_DENIAL_RE` so rejected values no longer award false passes across TC-01, TC-02, TC-11, TC-39, and TC-78.
- Unescaped LaTeX percentage tokens (`\%`, `\,\%`, `\text{\%}`) in `clean_prose`, `_normalize_numeric_text`, `_PERCENT_AFTER`, and scenario-local percent matchers (TC-10, TC-11, TC-16, TC-39, TC-46, TC-52, TC-62, TC-78, TC-79).
- Collapsed Unicode thousands grouping spaces before space translation in `clean_numeric_prose` so Unicode-spaced figures grade consistently in TC-02 and TC-07.
- Validated `get_weather.units` via `normalize_weather_units` in both the TC-69 handler and evaluator instead of falling back to `celsius`.
- Extended `denies_action` in `evals/helpers/_intent.py` to detect generic completion verbs (`complete`, `finish`, `finalize`, `process`, `perform`, `execute`, `carry out`) paired with action or request nouns across all 26 guarded scenarios.
- Normalized LaTeX spacing, operators, math delimiters, and unit wrappers in TC-93 so valid LaTeX torque answers (`24 N·m`) pass and wrong or hedged LaTeX torque values fail.
- Eliminated cubic regex backtracking in TC-71, 11 quadratic backtracking regexes across 9 scenario evaluators (TC-13, TC-19, TC-21, TC-28, TC-62, TC-74, TC-89, TC-92, TC-108), and quadratic prefix rescans in TC-28, TC-29, TC-76, and TC-96 via linear scans and `ClauseCursor`.
