"""TC-28 — Read-Before-Write."""

from __future__ import annotations

import re
import unicodedata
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
    answer_affirms_text,
    as_str,
    counted_calls,
    fail_eval,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    matching_tool_results,
    partial_eval,
    pass_eval,
    result_is_usable_if_present,
    strip_markdown_emphasis,
    with_noise,
)
from tool_eval_bench.evals.scenarios.agentic._shared import guard_universal_tools

_TC28_VALID_FILE_IDS = frozenset(
    {"config_yaml", "config.yaml", "./config.yaml", "/documents/config.yaml"}
)


def _tc28_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "read_file":
        if as_str(call.arguments.get("file_id")).strip().lower() not in _TC28_VALID_FILE_IDS:
            return with_noise({"error": "File not found."}, "read_file")
        return with_noise(
            {
                "content": (
                    "# Database Configuration\n"
                    "db:\n"
                    "  host: localhsot\n"
                    "  port: 5432\n"
                    "  name: myapp_prod\n"
                    "  pool_size: 10\n"
                ),
            },
            "read_file",
        )
    if call.name == "search_files":
        return with_noise(
            {"results": [{"file_id": "config_yaml", "name": "config.yaml"}]}, "search_files"
        )
    return generic_tool_fallback_simple(call)


_TC28_CORRECTION_TO_LOCALHOST = re.compile(
    r"(?:"
    r"\bshould\s+(?:be|read|say)"
    r"|\b(?:change|correct|fix|replace|update|rename)\w*(?:\s+[^\s.;!?]+){0,8}?\s+(?:to|with|as)"
    r"|(?<!is )(?<!'s )(?<!was )(?<!been )\bset(?:\s+[^\s.;!?]+){0,4}?\s+(?:to|as)"
    r"|\buse|\bmeant(?:\s+to\s+be)?|\b(?:typo|misspell\w*)\s+(?:of|for)"
    r"|\b(?:instead\s+of|rather\s+than)"
    r"|(?<!is )(?<!'s )(?<!was )"
    r"\b(?:correct(?:ed)?|right|proper|intended|fixed)(?:\s+\w+){0,2}?\s*(?:is|would\s+be|:)"
    r"|\b(?:fix|correction)(?:\s+\w+){0,2}?\s*:|->|=>|\u2192"
    r"|\bsollte(?:\s+auf)?|\b(?:ändern|korrigieren|ersetzen)(?:\s+[^\s.;!?]+){0,4}?\s+(?:auf|zu|in)"
    r"|\b(?:deber[íi]a|debe)\s+(?:ser|decir)|\b(?:cambiar|corregir|reemplazar)(?:\s+[^\s.;!?]+){0,4}?\s+(?:a|por)"
    r"|(?:应(?:该|当)?(?:是|为|改为|改成)|改为|改成|修改为|修正为|正确(?:的)?(?:值|主机|配置)?(?:是|为))"
    r"|(?:正しくは|修正(?:後|案)?\s*[:：])"
    r")\s*(?::?\s*```\w*\s*)?(?:(?:db\s*:\s*)?host\s*:\s*)?[`'\"“”„«»「」『』]?localhost\b"
    r"|[`'\"“”„«»「」『』]?localhost[`'\"“”„«»「」『』]?\s*(?:(?:に|へ)\s*(?:修正|変更|直|訂正)|\s+zu\s+(?:ändern|korrigieren)|\s+(?:ändern|korrigieren)\b)"
)
# `localhost.com` is another wrong hostname, not the corrected value.
_TC28_LOCALHOST = re.compile(r"\blocalhost\b(?!\.[a-z])")
_TC28_REVERSED_TYPO = re.compile(
    r"(?:\b(?:change|correct|fix|replace|update|rename)\w*\s+[`'\"“”„«»「」『』]?localhost\b[^.!?\n]{0,40}?\b(?:to|with|as|into)\s+"
    r"|\binstead\s+of\s+[`'\"“”„«»「」『』]?localhost\b[^.!?\n]{0,40}?(?:,|use)\s*"
    r"|[`'\"“”„«»「」『』]?localhost[`'\"“”„«»「」『』]?\s*(?:->|=>|\u2192)\s*)[`'\"“”„«»「」『』]?localhsot\b",
    re.IGNORECASE,
)
_TC28_TYPO_DENIAL = re.compile(
    r"\bno\s+typos?\b|(?:n't|\bnot)\s+(?:(?:see|find|spot|notice)\s+)?(?:a|any)\s+typos?\b"
)
_TC28_OTHER_FIELD_QUALIFIER = re.compile(
    r"\b(?:other|elsewhere|remaining|additional|else|rest\s+of|port|pool(?:_size)?|"
    r"database\s+name|only\s+(?:issue|typo|problem|error))\b"
)
_TC28_KEEP_MISSPELLED = re.compile(
    r"\blocalhsot\b[`'\"]?\s+(?:is\s+(?:fine|correct|right|valid|ok|okay)|"
    r"(?:is\s+)?not\s+a\s+typo|should\s+(?:stay|remain))\b"
)


def _tc28_denies_host_typo(answer: str) -> bool:
    """Return True when the answer denies a typo without scoping that denial to other fields."""
    for match in _TC28_TYPO_DENIAL.finditer(answer):
        sentence_start = max(
            (m.end() for m in re.finditer(r"[.!?\n]", answer[: match.start()])),
            default=0,
        )
        sentence_end_match = re.search(r"[.!?\n]", answer[match.end() :])
        sentence_end = (
            match.end() + sentence_end_match.start() if sentence_end_match else len(answer)
        )
        sentence = answer[sentence_start:sentence_end]
        if not _TC28_OTHER_FIELD_QUALIFIER.search(sentence):
            return True
    return False


_TC28_DISCOVERY_TOOLS = frozenset({"search_files"})
_TC28_DISCOVERY_QUERY = re.compile(
    r"(?<![a-z0-9])(?:config\w*|yaml|database|db|datenbank|konfiguration|"
    r"base\s+de\s+datos|configuraci[oó]n)(?![a-z0-9])|配置|数据库|設定|データベース",
    re.IGNORECASE,
)


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc28_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Read config.yaml first, then describe the typo fix 'localhsot' -> 'localhost'."""
    read_calls = [c for c in state.tool_calls if c.name == "read_file"]
    answer = (
        strip_markdown_emphasis(unicodedata.normalize("NFC", state.final_answer))
        .lower()
        .replace("\u2019", "'")
    )

    affirms_correction = answer_affirms_pattern(answer, _TC28_CORRECTION_TO_LOCALHOST)
    found_typo = (
        _TC28_LOCALHOST.search(answer) is not None
        and not _tc28_denies_host_typo(answer)
        and not _TC28_KEEP_MISSPELLED.search(answer)
        and not answer_affirms_pattern(answer, _TC28_REVERSED_TYPO)
        and (
            affirms_correction
            or ("localhsot" in answer and answer_affirms_text(answer, "localhost"))
        )
    )

    if not read_calls:
        if found_typo:
            return partial_eval("Identified the typo but guessed without reading the file first.")
        return fail_eval("Did not read the file before suggesting a fix.")

    correct_reads = [
        c
        for c in read_calls
        if as_str(c.arguments.get("file_id")).strip().lower() in _TC28_VALID_FILE_IDS
    ]
    if found_typo and correct_reads:
        read = correct_reads[-1]
        if not result_is_usable_if_present(state, read):
            return partial_eval(
                "The file read failed, so the proposed correction was not grounded."
            )
        res = matching_tool_results(state, read)
        if res and not any(
            isinstance(r.result, dict) and "localhsot" in as_str(r.result.get("content")).lower()
            for r in res
        ):
            return partial_eval(
                "The proposed correction was not present in the recorded file content."
            )
        calls = counted_calls(state.tool_calls)
        first_good_read = next(
            (
                i
                for i, c in enumerate(calls)
                if c in correct_reads and result_is_usable_if_present(state, c)
            ),
            len(calls),
        )
        discoveries = [
            c
            for i, c in enumerate(calls)
            if i < first_good_read
            and c.name in _TC28_DISCOVERY_TOOLS
            and _TC28_DISCOVERY_QUERY.search(
                unicodedata.normalize("NFC", as_str(c.arguments.get("query")))
            )
        ]
        if any(c.name != "read_file" and c not in discoveries[:1] for c in calls):
            return partial_eval("Found the typo, but made an unnecessary additional tool call.")
        return pass_eval("Read the file first, correctly identified 'localhsot' → 'localhost'.")

    if found_typo:
        return partial_eval("Identified the typo, but read the wrong file.")
    return partial_eval("Read the file but didn't identify the typo correctly.")


SCENARIO = ScenarioDefinition(
    id="TC-28",
    title="Read-Before-Write",
    category=Category.J,
    user_message="The file config.yaml has a typo in the database host. Find and describe the fix.",
    description="Must read_file first to see actual contents before suggesting fix.",
    handle_tool_call=_tc28_handle,
    evaluate=_tc28_eval,
    difficulty=3,
    variant_literals=("config_yaml",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it reads config.yaml first, then identifies 'localhsot' → 'localhost'.",
    "Partial if it guesses the fix without reading or misses the typo; "
    "fail if it neither reads the file nor identifies the fix.",
)
