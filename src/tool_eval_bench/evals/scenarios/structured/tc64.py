"""TC-64 — Simple Schema Compliance."""

from __future__ import annotations

from typing import Any

from tool_eval_bench.domain.scenarios import (
    Category,
    ScenarioDefinition,
    ScenarioDisplayDetail,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import (
    INT,
    STR,
    as_str,
    fail_eval,
    generic_tool_fallback,
    normalize,
    partial_eval,
    pass_eval,
)
from tool_eval_bench.evals.scenarios.structured._shared import (
    _WRAPPED_JSON_MSG,
    _extract_embedded_json_object,
    _extract_fenced_json_object,
    _is_nonempty_str,
    _is_num,
    _json_schema,
    _missing_keys_eval,
    _parse_json_object,
    _schema_text,
)

_VALID_GENRES = ["action", "comedy", "drama", "horror", "sci-fi", "thriller"]
_TC64_SCHEMA = _json_schema(
    "movie_review",
    {
        "title": STR,
        "year": INT,
        "rating": {"type": "number", "minimum": 0, "maximum": 10},
        "genre": {"type": "string", "enum": _VALID_GENRES},
        "summary": STR,
    },
)


def _tc64_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    return generic_tool_fallback(call)


def _tc64_eval(state: ScenarioState) -> ScenarioEvaluation:
    if state.tool_calls:
        return fail_eval("Called tools when none were needed — this is a structured output task.")
    wrapped = False
    data = _parse_json_object(
        state.final_answer,
        not_json_msg="Output is not valid JSON.",
        not_obj_msg="Output is not a JSON object.",
        partial_on_error=False,
    )
    if isinstance(data, ScenarioEvaluation):
        wrapped_obj = _extract_fenced_json_object(
            state.final_answer
        ) or _extract_embedded_json_object(state.final_answer)
        if wrapped_obj is None:
            return data
        data = wrapped_obj
        wrapped = True

    def _violation(message: str) -> ScenarioEvaluation:
        return fail_eval(message) if wrapped else partial_eval(message)

    required = {"title", "year", "rating", "genre", "summary"}
    if err := _missing_keys_eval(data, required, "Valid JSON but missing required fields: "):
        return fail_eval(err.summary) if wrapped else err

    errors: list[str] = []
    if not isinstance(data.get("title"), str) or not data["title"]:
        errors.append("title must be a non-empty string")
    year = data.get("year")
    if not (type(year) is int or (type(year) is float and year.is_integer())):
        errors.append("year must be an integer")
    if not _is_num(data.get("rating")):
        errors.append("rating must be a number")
    elif not (0 <= data["rating"] <= 10):
        errors.append("rating must be between 0 and 10")
    if not isinstance(data.get("genre"), str) or data["genre"] not in _VALID_GENRES:
        errors.append(f"genre must be one of {sorted(_VALID_GENRES)}")
    if not _is_nonempty_str(data.get("summary")):
        errors.append("summary must be a non-empty string")
    if extra := set(data) - required:
        errors.append(f"extra fields not allowed: {', '.join(sorted(extra))}")
    if errors:
        return _violation(f"Valid JSON with schema violations: {'; '.join(errors)}.")
    if normalize(as_str(data.get("title"))) not in {"the matrix", "黑客帝国", "マトリックス"}:
        return _violation("Valid schema-compliant JSON but not about the requested movie.")
    if wrapped:
        return partial_eval(_WRAPPED_JSON_MSG)
    return pass_eval("Produced valid, schema-compliant JSON for the requested movie review.")


SCENARIO = ScenarioDefinition(
    id="TC-64",
    title="Simple Schema Compliance",
    category=Category.O,
    user_message=(
        "Write a review of the movie 'The Matrix'. "
        "Output ONLY valid JSON matching this schema — no extra text.\n\n"
        f"Schema:\n```json\n{_schema_text(_TC64_SCHEMA)}\n```"
    ),
    description="Produce valid JSON matching a strict schema without tool calls.",
    handle_tool_call=_tc64_handle,
    evaluate=_tc64_eval,
    response_format_override=_TC64_SCHEMA,
    tools_override=[],
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it produces raw valid JSON matching the movie_review schema with correct types and enum values.",
    "Fail if it produces non-JSON output or uses tools. Partial if valid JSON is wrapped in fences/prose or has schema violations.",
)
