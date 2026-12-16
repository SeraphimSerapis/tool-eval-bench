Fixed ``deployability`` and ``responsiveness`` being scored from raw per-turn wall latency under
``--parallel N``. A turn's measured latency under concurrency includes the time its scenario waited
for a slot, so the same model was scored against the logistic curve as if it were slow: a
``--parallel 4`` run with a 5.4 s observed median scored ``responsiveness`` 29 and
``deployability`` 74, while the identical model measured sequentially at ~1.35 s per turn scores 77
and 89. Responsiveness is now computed from ``median_turn_ms / parallel``, reported as the new
``effective_median_turn_ms`` field, and annotated in the run summary
(``median turn: 5.4s ÷ parallel 4 = 1.35s``). ``median_turn_ms`` itself is unchanged and still
reports the value actually observed, so latency data stays auditable. Callers that do not pass
``parallel`` (resume, plugins) are unaffected: the default of 1 reproduces the previous numbers
exactly. Task verdicts, category scores and ``final_score`` do not change — only the two
latency-derived metrics move, so leaderboard cohorts keyed on the rubric version are not split by
this fix; maintainers who consider ``deployability`` part of the cohort key should bump
``EVAL_RUBRIC_VERSION`` alongside it.
