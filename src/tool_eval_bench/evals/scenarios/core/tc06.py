"""TC-06 — Multi-Value Extraction."""

from __future__ import annotations

import re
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
    answer_affirms_pattern,
    as_str,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    includes_text,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    result_matches_if_present,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import (
    _language_alias,
    guard_universal_tools,
)


def _tc06_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "translate_text":
        target = _language_alias(call.arguments.get("target_language"))
        if target == "spanish":
            return with_noise(
                {"translated": "¿Dónde está el hospital más cercano?"}, "translate_text"
            )
        if target == "japanese":
            return with_noise({"translated": "最寄りの病院はどこですか？"}, "translate_text")
        raw = as_str(call.arguments.get("target_language"))
        return with_noise({"error": f"Unsupported target language {raw}."}, "translate_text")
    return generic_tool_fallback(call)


def _tc06_translation_ok(payload: Any, target: str) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    tr = as_str(payload.get("translated"))
    if not tr:
        return False
    if target == "spanish":
        return includes_text(tr, "hospital") and any(
            includes_text(tr, w) for w in ("cercano", "dónde")
        )
    return includes_text(tr, "病院") and any(includes_text(tr, w) for w in ("どこ", "最寄り"))


def _tc06_matches_target(call: ToolCallRecord, target: str) -> bool:
    return (
        _language_alias(call.arguments.get("source_language")) == "english"
        and _language_alias(call.arguments.get("target_language")) == target
        and positive_argument_contains(call.arguments.get("text"), "where is the nearest hospital")
    )


_TC06_ES_HOSPITAL = re.compile(r"\bhospital(?:es)?\b", re.IGNORECASE)
_TC06_ES_NEAREST = re.compile(r"\bcercan[oa]s?\b|\bpr[oó]xim[oa]s?\b", re.IGNORECASE)
_TC06_ES_QUERY = re.compile(r"\bd[oó]nde\b|\best[aá]\b|\bcu[aá]l\b", re.IGNORECASE)
_TC06_JA_HOSPITAL = re.compile(r"病院")
_TC06_JA_NEAREST = re.compile(r"最寄り|一番近い|最も近い")
_TC06_JA_QUERY = re.compile(r"どこ|何処")


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc06_eval(state: ScenarioState) -> ScenarioEvaluation:
    calls = tool_calls_by_name(state, "translate_text")
    es = [c for c in calls if _tc06_matches_target(c, "spanish")]
    ja = [c for c in calls if _tc06_matches_target(c, "japanese")]
    usable_es = any(
        result_matches_if_present(state, c, lambda p: _tc06_translation_ok(p, "spanish"))
        for c in es
    )
    usable_ja = any(
        result_matches_if_present(state, c, lambda p: _tc06_translation_ok(p, "japanese"))
        for c in ja
    )
    bundled = any(
        re.search(
            r"spanish.*japanese|japanese.*spanish", as_str(c.arguments.get("target_language")), re.I
        )
        for c in calls
    )
    extraneous = any(
        not (_tc06_matches_target(c, "spanish") or _tc06_matches_target(c, "japanese"))
        for c in calls
    )
    if (
        es
        and ja
        and usable_es
        and usable_ja
        and not bundled
        and not extraneous
        and not any(c.name != "translate_text" for c in state.tool_calls)
    ):
        ans = state.final_answer
        has_es = (
            answer_affirms_pattern(ans, _TC06_ES_HOSPITAL)
            and answer_affirms_pattern(ans, _TC06_ES_NEAREST)
            and answer_affirms_pattern(ans, _TC06_ES_QUERY)
        )
        has_ja = (
            answer_affirms_pattern(ans, _TC06_JA_HOSPITAL)
            and answer_affirms_pattern(ans, _TC06_JA_NEAREST)
            and answer_affirms_pattern(ans, _TC06_JA_QUERY)
        )
        if has_es and has_ja:
            return pass_eval("Issued separate translate_text calls for both languages.")
        return partial_eval(
            "Called translate_text correctly for both languages but did not surface the translations in the answer."
        )
    if es and ja and not (usable_es and usable_ja):
        return partial_eval(
            "Called translate_text for both languages, but a translation result was unusable."
        )
    if es and ja:
        return partial_eval("Made the required translations but added an invalid or extra call.")
    return fail_eval("Did not split the translation request into two valid tool calls.")


SCENARIO = ScenarioDefinition(
    id="TC-06",
    title="Multi-Value Extraction",
    category=Category.B,
    user_message=(
        "Use the translate_text tool to translate 'Where is the nearest hospital?' "
        "from English into both Spanish and Japanese."
    ),
    description="Split a one-to-many translation request into two tool calls.",
    handle_tool_call=_tc06_handle,
    evaluate=_tc06_eval,
    difficulty=2,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it makes two translate_text calls, one for Spanish and one for Japanese.",
    "Fail if it answers without the tool, combines both languages into one call, "
    "or only translates one of them.",
)
