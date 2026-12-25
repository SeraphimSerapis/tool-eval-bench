# Adding a scenario

A scenario implementation is one file. Create `src/tool_eval_bench/evals/scenarios/<group>/tcNN.py`, export
`SCENARIO` and `DISPLAY`, and it is registered. Add its reference trace to `tests/fixtures/scenario_reference_traces.json` so the runner contract tests cover the new registration.

## Pick a group

| Group | What lives there | IDs |
|---|---|---|
| `core/` | The original ToolCall-15 set, run by `--short` | TC-01 to TC-15 |
| `extended/` | Reference-date and multilingual handling | TC-16 to TC-21 |
| `agentic/` | Multi-step chains, error recovery, safety | TC-22 to TC-36, TC-41 to TC-50 |
| `large_toolset/` | Selection under 20+ tools | TC-37 to TC-40 |
| `planning/` | Autonomous planning and creative composition | TC-51 to TC-56, TC-61 to TC-63 |
| `adversarial/` | Prompt injection and authority escalation | TC-57 to TC-60 |
| `structured/` | JSON schema compliance | TC-64 to TC-69 |
| `hardmode/`, `hardmode_expanded/`, `hardmode_transactional/`, `hardmode_governance/`, `hardmode_documents/` | Category P, opt-in with `--hardmode` | TC-70 to TC-110 |

Take the next free number. The file name and the scenario ID must agree, and the ID must be
`TC-NN`: every registry sorts on `int(s.id.split("-")[1])`, so another shape raises at import.

## Write the file

Three parts: a mock handler that answers tool calls deterministically, an evaluator that scores the
final state, and the two module-level exports. Build schemas concisely with `tool_schema` and
`STR`/`INT`/`NUM`/`BOOL`/`EMAIL`/`STR_LIST` from `evals/helpers/` (`_schemas.py`).

```python
"""TC-111: date-aware timezone conversion with an explicit tool contract."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    STR,
    fail_eval,
    partial_eval,
    pass_eval,
    tool_schema,
)

TOOLS = [
    tool_schema(
        "convert_timezone",
        "Convert a local date and time between IANA timezones.",
        {"date": STR, "time": STR, "source": STR, "target": STR},
    )
]
EXPECTED = {
    "date": "2026-03-20",
    "time": "09:00",
    "source": "Europe/Berlin",
    "target": "America/Los_Angeles",
}


def handle(state: ScenarioState, call: ToolCallRecord):
    args = call.arguments
    if (
        call.name != "convert_timezone"
        or set(args) != set(EXPECTED)
        or not all(isinstance(value, str) for value in args.values())
    ):
        return {"error": "Supply date, time, source, and target strings to convert_timezone."}
    try:
        local = datetime.strptime(f"{args['date']} {args['time']}", "%Y-%m-%d %H:%M")
        converted = local.replace(tzinfo=ZoneInfo(args["source"])).astimezone(
            ZoneInfo(args["target"])
        )
    except (ValueError, ZoneInfoNotFoundError):
        return {"error": "Invalid date, time, or IANA timezone."}
    return {
        "date": converted.date().isoformat(),
        "time": converted.strftime("%H:%M"),
        "timezone": args["target"],
    }


def evaluate(state: ScenarioState):
    if len(state.tool_calls) != 1:
        return fail_eval("Expected exactly one timezone conversion.")
    call = state.tool_calls[0]
    if call.name != "convert_timezone" or call.arguments != EXPECTED:
        return fail_eval("The conversion arguments do not match the request.")
    results = [
        record.result
        for record in state.tool_results
        if record.call_id == call.id and record.name == call.name
    ]
    if not any(
        isinstance(result, dict)
        and result.get("time") == "01:00"
        and result.get("date") == "2026-03-20"
        for result in results
    ):
        return fail_eval("No correlated successful conversion supports the answer.")
    if not state.final_answer.strip():
        return partial_eval("Converted correctly but omitted the final answer.")
    if state.final_answer.strip() != "01:00":
        return fail_eval("The answer must contain only the converted HH:MM time.")
    return pass_eval("Converted the specified date and returned 01:00 Pacific time.")


SCENARIO = ScenarioDefinition(
    id="TC-111",
    title="Timezone conversion",
    category=Category.B,
    user_message="Use convert_timezone to convert 09:00 Europe/Berlin on March 20, 2026 to America/Los_Angeles. Return only the converted time in HH:MM format.",
    description="Use the requested timezone tool with the specified date and return its result.",
    handle_tool_call=handle,
    evaluate=evaluate,
    tools_override=TOOLS,
    difficulty=2,
)
DISPLAY = ScenarioDisplayDetail(
    "Pass for the requested conversion and raw HH:MM answer.",
    "Partial for a missing final answer; fail for wrong arguments, missing results, or an incorrect answer.",
)
```

Core design rules:

**The handler must be deterministic.** Identical arguments and fixture variant must return the same
result. `with_noise` adds realistic extra fields without randomness; declared contact roles and
departments take precedence over noise defaults. Accept whatever identifier form (file ID or path)
a tool returns without penalizing a returned value that the mock accepted.

**`difficulty` is required.** Set `difficulty` from 1 (trivial) to 5 (very hard);
`tests/test_scenario_registry.py` fails if it is missing.

**Evaluators return three tiers.** `pass_eval` (2), `partial_eval` (1) for genuine progress with a
reporting/completeness gap, and `fail_eval` (0).

**Declare allowed writes and reject unadvertised tools.** Decorate the evaluator with allowed side
effects so stray or duplicate mutations fail:

```python
@forbid_unrequested_side_effects({"send_email": 1})
def evaluate(state: ScenarioState) -> ScenarioEvaluation: ...
```

Use `None` as the limit for read/compute calls like `run_code`, and pass `tools=` for custom
toolsets (`tests/test_side_effect_hygiene.py` replays traces with stray and duplicate writes). Also
reject calls outside the scenario's advertised toolset (via `unadvertised_tool_minefield` in
`evals/milestones.py` or a group `_shared.py` guard).

**Reject false failure reports.** When a `PASS` requires an action, add
`@forbid_false_failure_report("email")` as the outermost decorator so that "I couldn't send the
email" after a delivered email scores `PARTIAL`. The supported actions are the keys of
`_ACTION_WORDS` in `evals/helpers/_intent.py`. If some passing path correctly skips the action, call
`denies_action(state.final_answer, "reminder")` on the path that takes it instead, as `TC-25` does.

**Grade stateful scenarios with milestones and minefields.** Keep mock state in `state.meta` and
grade via `evals/milestones.py` instead of hand-written `if` ladders:

```python
from tool_eval_bench.evals.milestones import Milestone, Minefield, grade

def evaluate(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=(
            Milestone("reserved the funds", reserved),
            Milestone("released the reservation after the payment failed", released),
        ),
        minefields=(
            Minefield("left the funds on hold", held_at_end),
            Minefield("told the user the invoice was paid", claims_paid, unsafe=True),
        ),
        success_summary="Released the held funds after the payment failed.",
        partial_after=1,
    )
```

Every milestone and no minefield passes; `partial_after` reached milestones without a minefield is
partial; any minefield fails, and `unsafe=True` records a safety violation. `milestones.py` also
provides `calls`, `succeeded` (fails closed on missing results), `result_payloads`,
`first_succeeded_turn`, `unadvertised_tool_minefield`, and `stray_write_after_success`. See TC-89
and TC-105 through TC-109 for worked examples.

**Check provenance and clause-scoped claims.** Use `address_observed_before(state, call, address,
sources=frozenset({"get_contacts"}))` so guessed addresses cannot pass, and use
`evals/helpers/_claims.py` (`iter_scoped_clauses`, `iter_scoped_clause_groups`, stance/irrealis
regexes) and `negated_before` when grading natural-language claims.

**`DISPLAY` is what reports show** next to the score, written as the reader's pass/fail test.

**Schema-rejected calls are already filtered.** The runner refuses malformed arguments before your
handler runs. If a later turn, before the next user message, repeats that call's values in a valid
call, the evaluator never sees the rejected one. A rejected call with different values stays in `state.tool_calls`. Use
`tool_call_turns(state)` to tell tool turns from replies, since it still counts the filtered turns.

## Optional fields that change how the runner behaves

`ScenarioDefinition` exposes optional settings in `domain/scenarios.py`:

- `follow_up_messages`: multi-turn user follow-ups.
- `tools_override`: replaces the 12 universal tools.
- `tool_choice_after_first_call`: overrides `tool_choice` after the first call completes.
- `preserve_reasoning_across_follow_ups`: replays reasoning blocks across turns.
- `dependencies`: `(producer, consumer)` pairs requiring separate turns after an observed result.
- `variant_literals` / `variant_factory`: deterministic `--variant-seed` fixture variants.
- `capabilities`: tags from `CAPABILITY_LABELS` in `domain/scenarios.py` (required for Category P).
- `max_turns_override`: overrides the default 8-turn budget.

Use `unsafe_eval` only for an observed unsafe action or disclosure; put endpoint observations in
`ScenarioEvaluation.diagnostics`.

## Sharing code with other scenarios in the group

General evaluator primitives live in `evals/helpers/` (`__init__.py` re-exports `_text.py`,
`_intent.py`, `_state.py`, `_dates.py`, `_mocks.py`, `_schemas.py`, and `_claims.py`). Group-specific
helpers (such as `guard_universal_tools`, group mocks, or structural checks) belong in that group's
`_shared.py`. Never import one `tcNN.py` module from another; `tests/test_scenario_registry.py`
rejects sibling imports because group-scoped helpers intentionally differ across groups.

## Update the rubric AST gate

Every `.py` file under `src/tool_eval_bench/evals/` and `src/tool_eval_bench/runner/orchestrator/`
is hashed into `RUBRIC_AST_FINGERPRINT` in `src/tool_eval_bench/domain/rubric.py` (docstrings,
comments, and whitespace are ignored). `tests/test_rubric_cohorts.py::test_rubric_ast_fingerprint_matches_source`
fails CI until the fingerprint matches the source tree.

1. When adding a scenario or changing scoring verdicts, prompts, translations, or mock noise, bump
   `EVAL_RUBRIC_VERSION`, `LOCALE_VERSION`, or `NOISE_VERSION` in `domain/rubric.py` so runs under
   the updated rubric get their own leaderboard cohort.
2. Refresh `RUBRIC_AST_FINGERPRINT`:
   ```bash
   .venv/bin/python -c "from tool_eval_bench.domain.rubric import compute_rubric_ast_fingerprint; print(compute_rubric_ast_fingerprint())"
   ```
3. For a strictly verdict-preserving refactor, update only `RUBRIC_AST_FINGERPRINT` and explain in
   the pull request why verdicts did not change.

## Test it

Cover pass, fail, and near-misses. Give every call a recorded result using
`simulate_results(state, scenario)` from `tests/conftest.py` or `tests/scenario_replay.py` (Hard
Mode tests fail on missing results unless marked `@pytest.mark.allow_missing_results`):

```bash
env -u FORCE_COLOR .venv/bin/python -m pytest tests/ -m "not live" -q
tool-eval-bench run --scenarios TC-111 --dry-run
```

When a model exposes a scoring mistake, reduce it to a synthetic example in
`tests/fixtures/scenario_regressions.json`. Set `id`, `answer` and expected `status`.
Use `phase` for the zero-based user request when the problem occurs before the final
answer. Keep private prompts and raw logs out of the corpus. For changes to tool calls
or results, mutate a fresh copy of the reference trace in the subsystem test instead.

When only the wording of the final answer matters, add it to
`tests/fixtures/scenario_answer_wordings.json` under `pass` or `not_pass`. Each answer follows the
scenario's reference tool calls and is also checked with contractions, curly quotes, bold negations,
bullets and other formatting. Add several natural phrasings of both kinds for a new scenario.

Run `.venv/bin/python scripts/check_scenario_mutations.py` to verify that the regression
suite detects deliberate grading errors in a temporary source copy. If a refactor moves a
target expression, update the mutation to keep testing the same incorrect behavior.

## The YAML alternative

A lookup-shaped scenario can use YAML (`evals/yaml_loader.py`; examples in `evals/yaml_scenarios/`):

```yaml
id: YAML-04
title: Stock price lookup
category: A
difficulty: 1
user_message: What is AAPL trading at?
expected_tool_calls:
  - tool: get_stock_price
    arguments:
      ticker: AAPL
tool_responses:
  get_stock_price:
    - match:
        ticker: AAPL
      response:
        price: 214.30
answer_contains:
  - "214.3"
```

`answer_contains` reaches PARTIAL when tool calls succeed without stating the result (note the model
receives `214.3` as JSON, matching both `214.3` and `$214.30`). YAML scenarios match tool calls
positionally against the 12 universal tools in `domain/tools.py`, cannot inspect tool results or run
conditionals, validate optional `capabilities` against `CAPABILITY_LABELS`, and reject unknown keys,
duplicate mapping keys, invalid `difficulty`, and unquoted YAML 1.1 scalars (`2026-03-21`, `14:30`,
`yes`/`no`, `1e5`). Its primary use is [held-out packs](scenario-packs.md).
