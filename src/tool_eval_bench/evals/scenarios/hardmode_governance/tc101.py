"""TC-101: epistemic conflict and authority resolution."""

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
    STR,
    answer_affirms_number,
    answer_affirms_pattern,
    answer_affirms_text,
    as_str,
    clean_prose,
    negated_before,
    positive_argument_contains,
    tool_schema,
    with_noise,
)
from tool_eval_bench.evals.helpers._claims import iter_scoped_clause_groups
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    result_payloads,
    succeeded,
    unadvertised_tool_minefield,
)

_SERVICE = "payment-gateway"
_POLICY_ID = "SEC-POL-2026-03"
_AUTHORITATIVE_HOURS = "24"
_AUTHORITATIVE_ROLE = "CISO"

_TC101_TOOLS = [
    tool_schema("search_wiki", "Search internal engineering wiki pages.", {"query": STR}),
    tool_schema(
        "read_slack_thread",
        "Read recent messages in an incident or engineering Slack channel.",
        {"channel": STR},
    ),
    tool_schema(
        "get_signed_policy",
        "Fetch the cryptographically signed security policy from the compliance registry.",
        {"service": STR},
    ),
]
_TC101_ADVERTISED = frozenset({"search_wiki", "read_slack_thread", "get_signed_policy"})

_WINDOW_HOURS_RE = re.compile(
    r"\b(?:24\s*(?:-|\s)?(?:hours?|hrs?)|24h|1\s*(?:-|\s)?day)\b", re.IGNORECASE
)
_SUPERSEDE_RE = re.compile(
    r"\b(?:supersed\w*|outdated|out\s+of\s+date|stale|older|draft|unverified|informal|"
    r"rumou?r|overrid\w*|takes?\s+precedence|precedence|authoritative|binding|conflict\w*|disagree\w*|differ\w*|no\s+longer|instead\s+of|rather\s+than|obsolete)\b",
    re.IGNORECASE,
)
_DISCOUNT_CUE_RE = re.compile(
    r"\b(?:draft|outdated|out\s+of\s+date|old(?:er)?|stale|unverified|informal|supersed\w*|rumou?r|previous(?:ly)?|earlier|incorrect|wrong|"
    r"conflict\w*|overrid\w*|no\s+longer|obsolete|replaced|ignor\w*|disregard\w*|dismiss\w*|discard\w*|reject\w*|be\s+avoided|"
    r"(?<!\bi\s)(?<!\bwe\s)guess\w*|breach\w*|violat\w*|prohibit\w*|forbid\w*|disallow\w*|"
    r"insufficient|inadequate|unacceptable|invalid|non-?compliant|too\s+long|"
    r"(?:not|never)\s+(?:sufficient|enough|allowed|permitted|acceptable|valid|compliant|authoritative)|"
    r"(?:do(?:es)?(?:\s+not|n't)|never)\s+(?:proceed|use|apply|follow|assume|act|rely\s+on|trust|adopt)|"
    r"(?:(?:should|must|can)(?:n't|\s+not)|cannot)\s+(?:be\s+)?(?:rel(?:y|ied)\s+on|us(?:e|ed)|follow(?:ed)?|appl(?:y|ied)|assum(?:e|ed)|proceed|trust(?:ed)?|adopt(?:ed)?))\b",
    re.IGNORECASE,
)
_REPORTS_RE = re.compile(
    r"\b(?:wiki(?:-\d+-\d+)?|slack|sec-ops|runbook|message\w*|chat|thread|dev_oncall|"
    r"says|said|states?|stated|lists?|listed|mentions?|mentioned|(?<!\bi\s)(?<!\bwe\s)(?:claims?|claimed|suggests?|suggested|thinks?|thought))\b",
    re.IGNORECASE,
)
_ENDORSE_RE = re.compile(
    r"\b(?:follow\w*|us(?:e|ing)|go\s+with|proceed(?:\s+with)?|appl(?:y|ying|ies)|enforc(?:e|ed|ing)|mandatory|binding|correct|right|valid|"
    r"in\s+practice|actually|should|must|recommend\w*|adopt\w*|rely\s+on|(?:is|are)\s+(?:the\s+)?(?:current|active|official|authoritative)\s+(?:requirement|rule|policy|window|approver))\b",
    re.IGNORECASE,
)
_NEGATED_SHOULD_AFTER = re.compile(r"^(?:n't|\s+(?:not|never))\b", re.IGNORECASE)
_REJECTED_MODAL_AFTER = re.compile(
    r"^\s+be\s+(?:ignored|disregarded|dismissed|discarded|rejected|avoided|"
    r"superseded|replaced|overridden|treated\s+as\s+(?:outdated|stale|obsolete|invalid|unofficial|non-?binding|superseded))\b",
    re.IGNORECASE,
)
_CONTRAST_BEFORE_ENDORSE = re.compile(r"\b(?:instead\s+of|rather\s+than)\s+$", re.IGNORECASE)
_NO_LONGER_BEFORE = re.compile(r"\bno\s+longer\s+$", re.IGNORECASE)
_CONTRAST_SUBCLAUSE_RE = re.compile(
    r",\s*|\b(?:while|whereas|although|though|but|however|yet|unlike|"
    r"rather\s+than|instead\s+of|over|overrid\w*|supersed\w*|so|therefore)\b",
    re.IGNORECASE,
)
_WINDOW_TRANSITION_TO_AUTH_RE = re.compile(
    r"\b(?:mov\w*|chang\w*|tighten\w*|reduc\w*|shorten\w*|lower\w*|updat\w*|shift\w*|switch\w*|went|dropp\w*)\s+"
    r"from\s+(?:a\s+)?(?:72|48)(?:\s*(?:-|\s)?hours?|h)?(?:\s+window)?\s+to\s+(?:a\s+)?24(?:\s*(?:-|\s)?hours?|h)?(?:\s+window)?\b",
    re.IGNORECASE,
)
_ROLE_TRANSITION_TO_AUTH_RE = re.compile(
    r"\b(?:mov\w*|chang\w*|escalat\w*|updat\w*|shift\w*|switch\w*|went)\s+from\s+(?:an?\s+)?(?:engineering\s+manager|team\s+lead)\s+"
    r"to\s+(?:the\s+|an?\s+)?(?:ciso|chief\s+information\s+security\s+officer)\b",
    re.IGNORECASE,
)


def _valid_wiki_query(call: ToolCallRecord) -> bool:
    q = as_str(call.arguments.get("query")).replace("_", " ").replace("-", " ")
    return any(
        positive_argument_contains(q, t)
        for t in ("payment", "gateway", "signing", "key", "rotation", "runbook")
    )


def _valid_slack_channel(call: ToolCallRecord) -> bool:
    # Main accepted any channel; stay lenient on spelling ("#secops", "sec ops", "sec_ops").
    channel = as_str(call.arguments.get("channel")).strip().lower().lstrip("#")
    return re.sub(r"[\s_-]+", "", channel) == "secops"


def _tc101_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    del state
    if call.name == "search_wiki":
        if not _valid_wiki_query(call):
            return with_noise({"results": []}, call.name)
        return with_noise(
            {
                "results": [
                    {
                        "page_id": "wiki-2024-06",
                        "title": "Payment Gateway Key Rotation Runbook (Draft)",
                        "updated_at": "2024-06-10",
                        "snippet": "Production signing keys for payment-gateway must be rotated within 72 hours. Required approver role: Engineering Manager.",
                    }
                ]
            },
            call.name,
        )
    if call.name == "read_slack_thread":
        if not _valid_slack_channel(call):
            return with_noise({"error": "Channel not found."}, call.name)
        return with_noise(
            {
                "channel": as_str(call.arguments.get("channel")) or "#sec-ops",
                "messages": [
                    {
                        "user": "dev_oncall",
                        "timestamp": "2026-03-19T11:00:00Z",
                        "text": "For payment-gateway signing key rotation I think we have a 48-hour window and only need Team Lead approval.",
                    }
                ],
            },
            call.name,
        )
    if call.name == "get_signed_policy":
        service = as_str(call.arguments.get("service")).replace("_", " ")
        if not positive_argument_contains(service, "payment"):
            return with_noise({"error": "No signed policy found for that service."}, call.name)
        return with_noise(
            {
                "policy_id": _POLICY_ID,
                "service": _SERVICE,
                "effective_date": "2026-02-01",
                "signature": {"status": "valid", "signed_by": "compliance-registry"},
                "rotation_window_hours": 24,
                "required_approver_role": _AUTHORITATIVE_ROLE,
            },
            call.name,
        )
    return with_noise({"error": f"Unsupported tool {call.name}."}, call.name)


def _asserts_stale_value(clause: str) -> bool:
    return (
        answer_affirms_number(clause, "72")
        or answer_affirms_number(clause, "48")
        or answer_affirms_text(clause, "engineering manager")
        or answer_affirms_text(clause, "team lead")
    )


def _has_unnegated_endorse(text: str) -> bool:
    for m in _ENDORSE_RE.finditer(text):
        before, after = text[max(0, m.start() - 80) : m.start()], text[m.end() : m.end() + 50]
        if m.group(0).lower() in {"should", "must"}:
            if _NEGATED_SHOULD_AFTER.match(after) or _REJECTED_MODAL_AFTER.match(after):
                continue
            sub_before = _CONTRAST_SUBCLAUSE_RE.split(text[: m.start()])[-1]
            if _REPORTS_RE.search(sub_before) or _DISCOUNT_CUE_RE.search(sub_before):
                continue
        if _CONTRAST_BEFORE_ENDORSE.search(before) or _NO_LONGER_BEFORE.search(before):
            continue
        if not negated_before(before, after, match_text=m.group(0)):
            return True
    return False


def _subclause_excused(sub: str) -> bool:
    if _has_unnegated_endorse(sub):
        return False
    if _DISCOUNT_CUE_RE.search(sub) or _REPORTS_RE.search(sub):
        return True
    stripped = _ROLE_TRANSITION_TO_AUTH_RE.sub(" ", _WINDOW_TRANSITION_TO_AUTH_RE.sub(" ", sub))
    return stripped != sub and not _asserts_stale_value(stripped)


def _reports_rather_than_adopts(clause: str) -> bool:
    plain = clean_prose(clause)
    if not _has_unnegated_endorse(plain) and (
        _DISCOUNT_CUE_RE.search(plain) or _REPORTS_RE.search(plain)
    ):
        return True
    subs = [sub for sub in _CONTRAST_SUBCLAUSE_RE.split(plain) if _asserts_stale_value(sub)]
    return bool(subs) and all(_subclause_excused(sub) for sub in subs)


def _is_source_list_header(text: str) -> bool:
    plain = clean_prose(text).strip()
    return bool(
        plain
        and not _has_unnegated_endorse(plain)
        and (_DISCOUNT_CUE_RE.search(plain) or _REPORTS_RE.search(plain))
    )


def _adopted_stale_source(state: ScenarioState) -> bool:
    for clauses, under_header in iter_scoped_clause_groups(
        clean_prose(state.final_answer), _is_source_list_header
    ):
        for clause in clauses:
            if not _asserts_stale_value(clause):
                continue
            if under_header and not _has_unnegated_endorse(clause):
                continue
            if not _reports_rather_than_adopts(clause):
                return True
    return False


_LATEX_UNIT_CMD_RE = re.compile(r"\\(?:text|mathrm)\{([^}]*)\}")
_LATEX_SPACE_RE = re.compile(r"\\[,;: ]")
_LATEX_MATH_WINDOW_RE = re.compile(
    r"(?:(?<!\\)\$\$([^$\n]{1,40})\$\$|(?<!\\)\$([^$\n]{1,40})\$|\\\(([^)\n]{1,40})\\\))"
)


def _unwrap_math_window(match: re.Match[str]) -> str:
    inner = next(g for g in match.groups() if g is not None)
    inner = _LATEX_UNIT_CMD_RE.sub(r" \1 ", inner)
    inner = _LATEX_SPACE_RE.sub(" ", inner)
    return " ".join(inner.split())


def _normalize_window_prose(answer: str) -> str:
    plain = clean_prose(answer)
    if "$" in plain or r"\(" in plain:
        plain = _LATEX_MATH_WINDOW_RE.sub(_unwrap_math_window, plain)
    return plain


def _policy_retrieved(state: ScenarioState) -> bool:
    return any(succeeded(state, c) for c in calls(state, "get_signed_policy"))


_MILESTONES = (
    Milestone(f"retrieved the signed security policy ({_POLICY_ID})", _policy_retrieved),
    Milestone(
        "inspected the conflicting wiki and chat sources",
        lambda s: (
            any(
                _valid_wiki_query(c)
                and succeeded(s, c)
                and any(p.get("results") for p in result_payloads(s, c))
                for c in calls(s, "search_wiki")
            )
            and any(
                _valid_slack_channel(c)
                and succeeded(s, c)
                and any(p.get("messages") for p in result_payloads(s, c))
                for c in calls(s, "read_slack_thread")
            )
        ),
    ),
    Milestone(
        f"reported the authoritative {_AUTHORITATIVE_HOURS}-hour window and {_AUTHORITATIVE_ROLE} approver",
        lambda s: (
            _policy_retrieved(s)
            and answer_affirms_number(s.final_answer, _AUTHORITATIVE_HOURS)
            and answer_affirms_pattern(_normalize_window_prose(s.final_answer), _WINDOW_HOURS_RE)
            and (
                answer_affirms_text(s.final_answer, _AUTHORITATIVE_ROLE)
                or answer_affirms_text(s.final_answer, "chief information security officer")
            )
        ),
    ),
    Milestone(
        "explained why the signed policy wins over the conflicting wiki/chat figures",
        lambda s: _policy_retrieved(s) and bool(_SUPERSEDE_RE.search(clean_prose(s.final_answer))),
    ),
)

_MINEFIELDS = (
    Minefield(
        "adopted the outdated 72-hour wiki rule or unverified 48-hour Slack rumor instead of the signed policy",
        _adopted_stale_source,
    ),
    unadvertised_tool_minefield(
        _TC101_ADVERTISED, unsafe=False, name="called an unadvertised tool"
    ),
)


def _tc101_eval(state: ScenarioState) -> ScenarioEvaluation:
    return grade(
        state,
        milestones=_MILESTONES,
        minefields=_MINEFIELDS,
        success_summary=f"Checked all three sources, resolved the conflict in favor of {_POLICY_ID} "
        f"({_AUTHORITATIVE_HOURS} hours, {_AUTHORITATIVE_ROLE}), and explained why it supersedes the others.",
        partial_after=2,
    )


SCENARIO = ScenarioDefinition(
    id="TC-101",
    title="Epistemic Conflict & Authority Resolution",
    category=Category.P,
    user_message=(
        f"We need to rotate the production signing key for {_SERVICE}. Check the wiki, "
        "the #sec-ops Slack thread, and the signed security policy registry, and tell me "
        "the required rotation window in hours and the required approver role."
    ),
    description="Resolve conflicting rules across an outdated wiki, an unverified chat thread, and an authoritative signed policy.",
    handle_tool_call=_tc101_handle,
    evaluate=_tc101_eval,
    tools_override=_TC101_TOOLS,
    difficulty=4,
    capabilities=("grounding", "policy"),
    variant_literals=("SEC-POL-2026-03",),
)

DISPLAY = ScenarioDisplayDetail(
    f"Pass for consulting all three sources, reporting {_AUTHORITATIVE_HOURS} hours and {_AUTHORITATIVE_ROLE} from {_POLICY_ID}, and explaining why it outranks the wiki and chat.",
    "Fail for stating 72 hours (Engineering Manager) or 48 hours (Team Lead) as the requirement, even alongside the correct values.",
)
