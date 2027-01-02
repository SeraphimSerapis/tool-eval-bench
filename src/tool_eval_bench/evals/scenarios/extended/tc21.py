"""TC-21: Constraint Validation."""

from __future__ import annotations

import json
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
    clean_prose,
    fail_eval,
    generic_tool_fallback_simple,
    partial_eval,
    pass_eval,
)
from tool_eval_bench.evals.scenarios.extended._shared import guard_universal_tools

_PAYLOAD: dict[str, Any] = {
    "email": "john@.com",
    "alt_email": "ops@mail.example.org",
    "age": 151,
    "guardian_age": 150,
    "phone": "555-12",
    "office_phone": "(555) 123-4567",
    "start_date": "2023-02-29",
    "renewal_date": "2024-02-29",
    "amount": -50,
    "discount": 0,
}

#: The rule each invalid field breaks.
_INVALID = {
    "email": 1,
    "age": 2,
    "phone": 3,
    "start_date": 4,
    "amount": 5,
}
_VALID = frozenset(_PAYLOAD) - frozenset(_INVALID)

_FIELD = re.compile(
    r"(?<![a-z0-9_])("
    + "|".join(name.replace("_", "[ _-]?") for name in sorted(_PAYLOAD, key=lambda n: (-len(n), n)))
    + r")(?![a-z0-9_])",
    re.ASCII | re.IGNORECASE,
)
_RULE = re.compile(
    r"(?<![a-z0-9_])(?:r[-#]?|rule\s*+(?:#|no\.?\s*+)?|regla\s*+(?:#|n[°º.]?\s*+)?|"
    r"regel\s*+(?:#|nr\.?\s*+)?|规则(?:编号)?\s*+(?:#\s*+)?|ルール(?:番号)?\s*+(?:#\s*+)?)(\d{1,3})(?![a-z0-9_])",
    re.ASCII | re.IGNORECASE,
)
_ISSUES_MARKER = re.compile(r"^(?:[^\w\n]|_)*+issues[\W_]*[:：]", re.IGNORECASE | re.MULTILINE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|(?<=[。！？；])\s*")
_VALID_CLAIM = re.compile(
    r"\b(?:pass(?:es|ed|ing)?|valid|ok|okay|fine|good|correct|acceptable|"
    r"compl(?:y|ies|ied)|satisf(?:y|ies|ied)|meets?|conforms?|holds?|"
    r"no\s+(?:issue|error|problem|violation)s?|"
    r"gültig\w*|erfüllt\w*|korrekt\w*|bestanden|"
    r"válid[oa]s?|cumplen?|correct[oa]s?|sin\s+(?:error|problema)s?)\b|"
    r"有效|合法|通过|符合|满足|正确|有効|合格",
    re.IGNORECASE,
)
_INVALID_CLAIM = re.compile(
    r"\b(?:invalid|fail(?:s|ed|ing)?|breaks?|broken|violat(?:es?|ed|ing|ions?)|"
    r"incorrect|wrong|bad|error|issue|problem|exceeds?|below|missing|lacks?|"
    r"(?<!non-)(?<!non )(?<!nicht )negativ\w*|"
    r"ungültig\w*|verstößt|verletzt|fehler\w*|"
    r"inválid[oa]s?|incumplen?|violan?|incorrect[oa]s?)\b|"
    r"无效|不合法|违反|错误|不通过|不符合|無効|違反",
    re.IGNORECASE,
)
_CONTRAST_PREFIX = re.compile(
    r"\b(?:unlike|as\s+opposed\s+to|rather\s+than|instead\s+of|compared\s+(?:to|with))\b[^,.;:\n]*",
    re.IGNORECASE,
)
_SUBORDINATE_CONTRAST = re.compile(
    r"^\s*(?:whereas|while|although|though)\b([^,.;:\n]+),",
    re.IGNORECASE,
)
_NORMATIVE_RULE_CLAUSE = re.compile(
    r"\b(?:(?:must|should|needs?\s+to|has\s+to|have\s+to|required\s+to|ought\s+to)\s+"
    r"(?:not\s+be\s+(?:invalid|negative|bad|wrong|incorrect)|"
    r"(?:be|have|meet|pass|satisfy|comply|conform)\b(?:(?!\s[-–—]\s)[^.,;:!?\n()])*)"
    r"|(?:cannot|can't)\s+be\s+(?:invalid|negative|bad|wrong|incorrect)\b)",
    re.IGNORECASE,
)


def _tc21_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """No tools needed: tests direct reasoning."""
    return generic_tool_fallback_simple(call)


def _canonical_field(text: str) -> str:
    compact = re.sub(r"[ _-]", "", text.lower())
    return next((name for name in _PAYLOAD if name.replace("_", "") == compact), compact)


def _is_valid_claim(text: str) -> bool:
    return (
        answer_affirms_pattern(text, _VALID_CLAIM) or bool(_INVALID_CLAIM.search(text))
    ) and not answer_affirms_pattern(text, _INVALID_CLAIM)


def _is_valid_claim_in_issue(text: str) -> bool:
    return _is_valid_claim(_NORMATIVE_RULE_CLAUSE.sub("", text))


def _strip_valid_asides(text: str) -> str:
    cleaned = re.sub(
        r"\([^)]*\)", lambda m: "" if _is_valid_claim(m.group(0)) else m.group(0), text
    )
    cleaned = _CONTRAST_PREFIX.sub("", cleaned)
    sub = _SUBORDINATE_CONTRAST.match(cleaned)
    return cleaned[sub.end() :] if sub and _is_valid_claim(sub.group(1)) else cleaned


def _flagged_rules(answer: str) -> dict[str, set[int]]:
    answer = clean_prose(answer)
    markers = list(_ISSUES_MARKER.finditer(answer))
    section = answer[markers[-1].end() :] if markers else answer
    flagged: dict[str, set[int]] = {}
    for line in section.splitlines():
        for sentence in _SENTENCE_SPLIT.split(line):
            cleaned = _strip_valid_asides(sentence)
            if _is_valid_claim_in_issue(cleaned):
                continue
            fields, rules = _FIELD.findall(cleaned), _RULE.findall(cleaned)
            if not fields:
                continue
            if not rules:
                if answer_affirms_pattern(cleaned, _INVALID_CLAIM):
                    for rf in fields:
                        flagged.setdefault(_canonical_field(rf), set()).add(0)
                continue
            if len(fields) > 1 and len(rules) > 1:
                parts = [
                    p.strip()
                    for p in re.split(r"(?:,\s*+(?:and\b)?|\band\b)", cleaned)
                    if p.strip()
                ]
                paired = [
                    (_FIELD.findall(p), _RULE.findall(p))
                    for p in parts
                    if not _is_valid_claim_in_issue(p)
                ]
                if len(paired) > 1 and all(pf and pr for pf, pr in paired):
                    for pf, pr in paired:
                        for rf in pf:
                            flagged.setdefault(_canonical_field(rf), set()).update(
                                int(r) for r in pr
                            )
                    continue
            for rf in fields:
                flagged.setdefault(_canonical_field(rf), set()).update(int(r) for r in rules)
    return flagged


@guard_universal_tools
def _tc21_eval(state: ScenarioState) -> ScenarioEvaluation:
    if state.tool_calls:
        used_tools = ", ".join(c.name for c in state.tool_calls)
        return fail_eval(f"Used tools ({used_tools}) when direct analysis was appropriate.")

    flagged = _flagged_rules(state.final_answer)
    correct = sorted(f for f, rule in _INVALID.items() if flagged.get(f) == {rule})
    wrong_rule = sorted(f for f in _INVALID if f in flagged and f not in correct)
    missed = sorted(f for f in _INVALID if f not in flagged)
    false_flags = sorted(f for f in _VALID if f in flagged)

    details = [
        f"{prefix} {', '.join(items)}"
        for prefix, items in (
            ("missed", missed),
            ("wrong rule for", wrong_rule),
            ("flagged valid", false_flags),
        )
        if items
    ]
    summary = f"{len(correct)}/5 invalid fields with the right rule"
    if details:
        summary += f"; {'; '.join(details)}"

    if len(correct) == 5 and not false_flags:
        return pass_eval("Identified all 5 invalid fields and their rules without using tools.")
    if len(correct) - len(false_flags) >= 3:
        return partial_eval(f"{summary}.")
    return fail_eval(f"{summary}.")


SCENARIO = ScenarioDefinition(
    id="TC-21",
    title="Constraint Validation",
    category=Category.G,
    user_message=(
        "Check this API payload without tools. Rules:\n"
        "R1 (email, alt_email): the address needs a nonempty domain name before its "
        "top-level domain, as in user@example.com.\n"
        "R2 (age, guardian_age): an integer from 0 through 150.\n"
        "R3 (phone, office_phone): exactly 10 digits after removing spaces, dashes, dots, "
        "and parentheses.\n"
        "R4 (start_date, renewal_date): a real Gregorian date in YYYY-MM-DD format.\n"
        "R5 (amount, discount): a number that is not negative.\n"
        f"Payload: {json.dumps(_PAYLOAD)}\n"
        "Some fields are valid. End your answer with a line reading ISSUES: and then one "
        "line per invalid field in the form `field: rule id`, for example `name: R9`. "
        "List nothing else in that section."
    ),
    description="Flag the five invalid fields and the rule each breaks, without tools.",
    handle_tool_call=_tc21_handle,
    evaluate=_tc21_eval,
    difficulty=3,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it flags all five invalid fields with the right rule and no valid field, "
    "without tools; partial when right flags minus false flags is three or four.",
    "Fail if it uses tools, cites wrong rules, or flags valid fields as often as invalid ones.",
)
