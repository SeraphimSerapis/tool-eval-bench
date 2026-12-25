YAML scenarios now reject the generic `{result: ok}` fallback when a call matches none of the
configured response rules, even if a different rule returns that response or omits it.
The evaluator uses the same argument defaults and first match as the handler. This change bumps
`EVAL_RUBRIC_VERSION` to `21`.
