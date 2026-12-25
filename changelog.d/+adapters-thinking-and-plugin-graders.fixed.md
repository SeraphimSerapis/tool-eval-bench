**Adapter URL/stream/JSON fixes, orphan think-tag stripping, and plugin graders** normalizes
OpenAI endpoint suffixes (`/chat/completions`, `/completions`, `/models`) in `utils/urls.py` so
full endpoint URLs like `https://api.anthropic.com/v1/chat/completions` no longer double-append
paths. OpenAI-compatible streaming and non-streaming parsers extract text from structured list
`content` and `reasoning` parts without stripping whitespace-only chunks, and `repair_json_object`
handles trailing commas, dangling keys or colons, incomplete `\uXXXX` escapes, and truncated
literals. Thinking stripping handles prompt-prefixed orphan closing `</think>` tags while
honoring `fallback_to_thought`. GSM8K stops concatenating whitespace-separated numbers, handles
trailing arithmetic operators after markers (preserving rates like `18/day`), and extracts
standalone plain fractions. MMLU and MMLU-Pro share consolidated MCQ cue extraction guarding the
article `A`, recognizing `\textbf`, and preferring explicit final-answer cues over earlier
option mentions. IFEval normalizes BCP-47 primary subtags, tightens `en`, `es`, `fr`, and
kana-based `ja` checks, adds word boundaries to constrained-response and postscript checks, and
rejects `NaN` and `Infinity` JSON values; Needle rejects decimal and negative matches on
digit-only needles. `escape_md_cell` normalizes line breaks, coerces non-strings, and truncates
before escaping pipes, and is shared by Decision and Toolscale tables.
