**Evaluator scoring and rubric version 19** fixes false positives and false negatives across
standard and Hard Mode evaluators and bumps `EVAL_RUBRIC_VERSION` from `"18"` to `"19"` (with a
refreshed `RUBRIC_AST_FINGERPRINT`), starting a new leaderboard comparability cohort. Calculator
percent arithmetic now evaluates trailing addition and subtraction (for example `200 * 15% + 10`
returns `40.0`) while preserving modulo operations. Passive-voice email sent claims (such as
`"The email has been sent"`) now register as claims, and `asks_for_clarification` ignores
declarative uses of `"more details"` and `"to make sure"`. Numeric affirmation rejects bare
post-value denials (`"is not right"`, `"is not correct"`), and negative or inaccurate values
wrapped in markdown emphasis (`"-**5**"`, `"**25**°C"`) are caught. Scenario fixes scope German
cancellation checks in TC-18 and pass-claim skips in TC-21, require a real order and a 750k budget
token in TC-72, exempt Kelvin reference asides (while rejecting wrong equations) in TC-35,
downgrade unrelated read-only tool calls to `PARTIAL` in TC-36, detect rounded wrong-currency
amounts in TC-02, share unit-aware secondary weather temperature checks (including German labels)
across TC-01 and TC-16, accept optional `degrees` wording in TC-25, include `26.6°F` in TC-56 cold
mentions, permit quoted `last_updated` metadata timestamps in TC-79, accept `⋅` and `\cdot`
torque units in TC-93, and allow labelled zero-count deletion lines in TC-105.
