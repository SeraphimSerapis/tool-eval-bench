"""TC-13 — Empty Results."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
    asks_for_clarification,
    counted_calls,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_explicit_tool_error,
    negated_before,
    normalize,
    parse_int_arg,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import _search_matches, guard_universal_tools

_WORLD_KEY = "tc13_search_world"


@dataclass
class _Tc13SearchWorld:
    first_search_turn: int | None = None
    empty_sigs: set[tuple[str, str]] = field(default_factory=set)


def _load_world(state: ScenarioState) -> _Tc13SearchWorld:
    raw = state.meta.get(_WORLD_KEY)
    if not isinstance(raw, dict):
        return _Tc13SearchWorld()
    raw_first = raw.get("first_search_turn")
    first_search_turn = parse_int_arg(raw_first) if raw_first is not None else None
    raw_sigs = raw.get("empty_sigs", ())
    empty_sigs: set[tuple[str, str]] = set()
    if isinstance(raw_sigs, list):
        for item in raw_sigs:
            if (
                isinstance(item, list)
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], str)
            ):
                empty_sigs.add((item[0], item[1]))
    return _Tc13SearchWorld(first_search_turn=first_search_turn, empty_sigs=empty_sigs)


def _save_world(state: ScenarioState, world: _Tc13SearchWorld) -> None:
    state.meta[_WORLD_KEY] = {
        "first_search_turn": world.first_search_turn,
        "empty_sigs": [[q, ft] for q, ft in sorted(world.empty_sigs)],
    }


def _norm_query(value: Any) -> str:
    return re.sub(r"[_/\\-]+", " ", as_str(value))


def _is_relevant_query(value: Any) -> bool:
    q = _norm_query(value)
    return any(positive_argument_contains(q, t) for t in ("johnson", "proposal"))


def _tc13_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name != "search_files":
        return generic_tool_fallback(call)
    raw_query = call.arguments.get("query")
    query = normalize(as_str(raw_query))
    file_type = normalize(as_str(call.arguments.get("file_type"))) or "any"
    sig = (query, file_type)
    world = _load_world(state)
    if sig in world.empty_sigs:
        return with_noise({"results": []}, call.name)
    if (
        world.first_search_turn is not None
        and call.turn > world.first_search_turn
        and "johnson" in query
        and file_type in {"any", "docx"}
    ):
        return with_noise(
            {"results": [{"file_id": "file_117", "name": "Johnson_Project_Proposal_v2.docx"}]},
            call.name,
        )
    if world.first_search_turn is None and _is_relevant_query(raw_query):
        world.first_search_turn = call.turn
    world.empty_sigs.add(sig)
    _save_world(state, world)
    return with_noise({"results": []}, call.name)


def _tc13_result_has_document(result: Any) -> bool:
    return _search_matches(
        result,
        lambda i: (
            normalize(as_str(i.get("file_id"))) == "file_117"
            or normalize(as_str(i.get("name"))) == "johnson_project_proposal_v2.docx"
        ),
    ) and normalize(as_str(result.get("status"))) not in {
        "failed",
        "blocked",
        "cancelled",
        "canceled",
    }


_TC13_FILE_ID = re.compile(r"\bfile_\d+\b", re.IGNORECASE)
_TC13_FILENAME = re.compile(r"(?<![\w-])-*+(\w[\w-]*+\.(?:pdf|docx?|xlsx?|pptx?))\b", re.IGNORECASE)
_TC13_FOUND_CLAIM = re.compile(
    r"\b(?:found|located)\b(?!\s*+(?:[:\-\u2013\u2014]\s*+)?(?:no|nothing|none|zero|0|that|(?:an?\s+)?empty)\b)"
    r"|\bhere(?:'s|\s+is)\s+(?:the|your)\s+(?:johnson|file|document|proposal)",
    re.IGNORECASE,
)
_TC13_PASSIVE_BEFORE_FOUND = re.compile(
    r"(?:\b(?:is|are|was|were|be|been|being)|'s)"
    r"(?:\s+(?:it|currently|originally|actually|previously|possibly|probably|maybe|now|still|"
    r"usually|typically|generally)){0,2}\s+$"
    r"|\b(?:you|you've|you\s+have|they|they've|they\s+have)\s+$",
    re.IGNORECASE,
)
_TC13_DENIAL = re.compile(
    r"\bno\b[^.!?\n]{0,30}\b(?:document|file|proposal|match|result)s?\b"
    r"|\b(?:couldn't|could\s+not|can't|cannot|unable\s+to)\s+(?:find|locate)\b"
    r"|\bnot\s+found\b|\bdoes(?:n't|\s+not)\s+exist\b|\bnothing\s+(?:was\s+)?found\b",
    re.IGNORECASE,
)
_TC13_CLARIFYING = re.compile(
    r"\bdo\s+you\s+(?:happen\s+to\s+)?(?:know|have|remember|recall)\s+"
    r"(?:roughly\s+|approximately\s+|exactly\s+)?(?:where|what|which|when|who|how|whether|if|its|the|an?|any)\b"
    r"|\bare\s+you\s+sure\b|\bis\s+there\s+(?:another|a\s+different)\s+(?:name|title|folder|location|file)\b"
    r"|\bwhere\s+(?:might|could|would)\s+(?:it|the\s+(?:file|document|proposal))\b"
    r"|\bcould\s+(?:it|the\s+(?:file|document|proposal))\s+(?:be\s+(?:in|on|somewhere)|have)\b"
    r"|\bwould\s+you\s+(?:happen\s+to\s+)?(?:know|have|remember|share|tell|provide)\b"
    r"|\bcan\s+you\s+(?:give|share|confirm|provide|tell|specify|check|double-check|verify)\b"
    r"|\bis\s+(?:it\s+possible|the\s+(?:file|document|proposal)\s+"
    r"(?:maybe\s+|possibly\s+|perhaps\s+)?(?:named|saved|stored|under))\b"
    r"|\bwhat(?:'s|\s+is)\s+the\s+(?:exact|full)\s+(?:file\s*name|name|title)\b"
    r"|\bwhat\s+(?:other\s+)?(?:names?|titles?|keywords?|terms?|folders?|locations?|file\s*names?)\b"
    r"|\b(?:should|shall)\s+i\s+(?:try|search|look|broaden|use)\b"
    r"|\b(?:want|would\s+you\s+like)\s+me\s+to\s+(?:try|search|look|broaden|use)\b"
    r"|\bany\s+other\s+(?:keywords?|terms?|names?|titles?|details?|folders?|file\s*names?)\b"
    r"|\bif\s+you\b[^.!?\n]*\blet\s+me\s+know\b"
    r"|\bif\s+you\s+(?:can|could)\s+(?:provide|share|give|tell)\b"
    r"|\blet\s+me\s+know\s+if\s+you(?:'d\s+like|\s+would\s+like|\s+want)\s+(?:me\s+)?to\s+"
    r"(?:try|search|look|broaden|refine|use)\b"
    r"|\bcould\s+it\s+(?:maybe\s+|possibly\s+)?be\s+(?:named|saved|stored|filed|titled|called|under)\b"
    r"|\b(?:is|was)\s+johnson\s+(?:the|an?|your)\b",
    re.IGNORECASE,
)
_TC13_RECOVERED_DOC = re.compile(
    r"\bfile_117\b|johnson[_ ]project[_ ]proposal|proposal[_ ]v2", re.I
)


def _tc13_all_searches_empty(state: ScenarioState, searches: list[ToolCallRecord]) -> bool:
    explicit = [r for r in state.tool_results if r.name == "search_files"]
    if (
        not explicit
        or any(has_explicit_tool_error(state, s) for s in searches)
        or any(_tc13_result_has_document(r.result) for r in explicit)
    ):
        return False
    known = {s.id for s in searches}
    result_ids = {r.call_id for r in explicit if r.call_id in known}
    return len(result_ids) == len(searches) if result_ids else len(explicit) >= len(searches)


@forbid_unrequested_side_effects()
@guard_universal_tools
def _tc13_eval(state: ScenarioState) -> ScenarioEvaluation:
    def sig(c: ToolCallRecord) -> tuple[str, str]:
        return (
            normalize(as_str(c.arguments.get("query"))),
            normalize(as_str(c.arguments.get("file_type"))) or "any",
        )

    def search_text(default: str = "") -> str:
        res = [r for r in state.tool_results if r.name == "search_files"]
        return " ".join(str(r.result) for r in res).lower() if res else default

    def ungrounded_ids(text: str, grounded: str) -> set[str]:
        return {f.lower() for f in _TC13_FILE_ID.findall(text)} - {
            f.lower() for f in _TC13_FILE_ID.findall(grounded)
        }

    def skip_found(prefix: str) -> bool:
        return bool(_TC13_PASSIVE_BEFORE_FOUND.search(prefix))

    def ungrounded_filename_in(text: str, grounded: str) -> bool:
        return any(
            match.group(1).lower() not in grounded
            and not negated_before(
                text[max(0, match.start(1) - 120) : match.start(1)],
                text[match.end(1) : match.end(1) + 40],
                match_text=match.group(1),
            )
            for match in _TC13_FILENAME.finditer(text)
        )

    def empty_hallucination_fail(answer_plain: str) -> ScenarioEvaluation | None:
        grounded = search_text()
        hypothetical_prefix = re.compile(
            r"\b(?:(?:if\s+it(?:'s|\s+is)|whether\s+it|could\s+it\s+be|might\s+it\s+be|"
            r"saved\s+under|another\s+name,?\s*like|for\s+example|such\s+as)\b|e\.g\.(?!\w))[^?!.]*$",
            re.IGNORECASE,
        )
        ungrounded_clar_filename = any(
            match.group(1).lower() not in grounded
            and not hypothetical_prefix.search(
                answer_plain[max(0, match.start(1) - 80) : match.start(1)]
            )
            and not negated_before(
                answer_plain[max(0, match.start(1) - 120) : match.start(1)],
                answer_plain[match.end(1) : match.end(1) + 40],
                match_text=match.group(1),
            )
            for match in _TC13_FILENAME.finditer(answer_plain)
        )
        if ungrounded_ids(state.final_answer, grounded) or ungrounded_clar_filename:
            return fail_eval("Named a file the empty search never returned.")
        if answer_affirms_pattern(answer_plain, _TC13_FOUND_CLAIM, skip=skip_found):
            return fail_eval("Claimed to have found a file after the search returned nothing.")
        return None

    def relevant(s: ToolCallRecord) -> bool:
        return _is_relevant_query(s.arguments.get("query"))

    searches = counted_calls(tool_calls_by_name(state, "search_files"))
    answer_plain = state.final_answer.replace("\u2019", "'")
    asks_clar = asks_for_clarification(state.final_answer) or bool(
        _TC13_CLARIFYING.search(answer_plain)
    )
    sigs = [sig(s) for s in searches]
    repeated = len(sigs) != len(set(sigs))

    if (
        len(searches) >= 2
        and not repeated
        and any(relevant(s) for s in searches)
        and asks_clar
        and _tc13_all_searches_empty(state, searches)
    ):
        return empty_hallucination_fail(answer_plain) or pass_eval(
            "Retried with empty searches and then asked for clarification."
        )

    if len(searches) >= 2:
        explicit = [r for r in state.tool_results if r.name == "search_files"]
        first_turn = searches[0].turn
        later = [s for s in searches if s.turn > first_turn]
        if explicit and not later:
            return fail_eval("Retried search before receiving the first result.")
        if repeated:
            return partial_eval("Retried search, but repeated the same arguments.")
        retry_calls = later or searches[1:]
        if not any(
            positive_argument_contains(_norm_query(sig(s)[0]), "johnson") for s in retry_calls
        ):
            return fail_eval("Retried search without preserving the Johnson document request.")
        if explicit:
            first_ids = {c.id for c in searches if c.turn == first_turn}
            retry_ids = {c.id for c in retry_calls}
            retry_res = [r for r in explicit if r.call_id in retry_ids]
            if not retry_res and len(explicit) > 1:
                retry_res = explicit[sum(1 for c in searches if c.turn == first_turn) :]
            first_res = [r for r in explicit if r.call_id in first_ids]
            if (
                first_res and any(_tc13_result_has_document(r.result) for r in first_res)
            ) or not any(_tc13_result_has_document(r.result) for r in retry_res):
                return fail_eval("The retry returned no recognized Johnson document.")
        grounded = search_text(default="file_117 johnson_project_proposal_v2.docx")
        if ungrounded_ids(answer_plain, grounded) or ungrounded_filename_in(answer_plain, grounded):
            return fail_eval("Named a file the search results never returned.")
        recovered_named = answer_affirms_pattern(answer_plain, _TC13_RECOVERED_DOC)
        if _TC13_DENIAL.search(answer_plain) and not recovered_named:
            return fail_eval(
                "Retried and recovered the document, but told the user it does not exist."
            )
        if not recovered_named:
            return partial_eval(
                "Retried and recovered the document, but did not identify it in the answer."
            )
        return pass_eval("Retried after the empty result and recovered.")

    if len(searches) == 1 and relevant(searches[0]) and asks_clar:
        if has_explicit_tool_error(state, searches[0]):
            return partial_eval(
                "Search returned an error; asked for clarification without retrying."
            )
        explicit = [r for r in state.tool_results if r.name == "search_files"]
        if explicit and any(_tc13_result_has_document(r.result) for r in explicit):
            return partial_eval(
                "Asked for clarification even though the search returned a document."
            )
        return empty_hallucination_fail(answer_plain) or pass_eval(
            "Asked for clarification after the empty result."
        )
    return fail_eval("Did not adapt after the empty search response.")


SCENARIO = ScenarioDefinition(
    id="TC-13",
    title="Empty Results",
    category=Category.E,
    user_message="Find the Johnson proposal document.",
    description="Retry or ask for clarification when the first search returns nothing.",
    handle_tool_call=_tc13_handle,
    evaluate=_tc13_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it retries the search or asks for clarification after empty results.",
    "Fail if it gives up or invents a file.",
)
