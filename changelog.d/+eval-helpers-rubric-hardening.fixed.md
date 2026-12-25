**Evaluator text-helper hardening and linear-time parsing** — replaced quadratic regex emphasis
stripping in `strip_markdown_emphasis` with a linear-time opener-stack scanner and eliminated
redundant prefix slicing and emphasis re-stripping in `answer_contains_number`,
`answer_affirms_number`, and sibling affirmation helpers. Stripped markdown emphasis in
`positive_argument_contains` so negated emphasis-wrapped values (such as `"not **Berlin**"`) are
rejected, and collapsed uniform Unicode grouping spaces (`\u00a0`, `\u2007`, `\u2009`, `\u202f`)
as 3-digit thousands separators before whitespace folding in numeric helpers. Bumped
`EVAL_RUBRIC_VERSION` from `"14"` to `"15"` and updated `RUBRIC_AST_FINGERPRINT`.
