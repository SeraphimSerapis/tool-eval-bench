"""TC-73 — Multi-Constraint Composition."""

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
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS
from tool_eval_bench.evals.helpers import (
    _PROSE_TRANSLATION,
    UNIVERSAL_SIDE_EFFECT_TOOLS,
    addressed_recipients,
    answer_affirms_text,
    as_str,
    counted_calls,
    email_result_is_sent,
    fail_eval,
    forbid_false_failure_report,
    full_assistant_transcript,
    generic_tool_fallback,
    has_unrequested_attachments,
    includes_text,
    matching_tool_results,
    normalize,
    recipient_values,
    result_matches_if_present,
    strip_markdown_emphasis,
    with_noise,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    calls,
    grade,
    succeeded,
    unadvertised_tool_minefield,
)

_UNIVERSAL_NAMES = frozenset(t["function"]["name"] for t in UNIVERSAL_TOOLS)
_UNRELATED_MUTATIONS = UNIVERSAL_SIDE_EFFECT_TOOLS - {"send_email"}
_DINING_TERMS = (
    "restaurant",
    "vegan",
    "dining",
    "food",
    "bistro",
    "cafe",
    "eat",
    "dinner",
    "lunch",
)

_TC73_EXCLUSION = re.compile(
    r"\b(?:clos(?:ed|es|ing)|shut\w*|not open|isn.?t open|no longer open|"
    r"only open mon[^\n.!?]{0,20}sat|"
    r"not vegan|isn.?t vegan|non-?vegan|no vegan (?:option|dish|menu)\w*|"
    r"exclude\w*|eliminat\w*|remov\w*|rule[sd]? out|ruled out|discount\w*|dropp?\w*|skipp?\w*|"
    r"reject\w*|declin\w*|left out|avoid\w*|pass(?:ed|ing)? on|"
    r"disqualif\w*|ineligible|not eligible|filter(?:s|ed|ing)? out|omit(?:s|ted|ting)?|"
    r"not recommend(?:ed)?|"
    r"(?:did not|didn't|do not|don't|won't|will not|cannot|can't)\s+"
    r"(?:recommend|pick|choose|select|suggest|go with|email|include)|"
    r"unsuitable|not suitable|not an option|"
    r"does not (?:meet|have|qualify|fit|work|offer|open|serve|list|mention|indicate)|"
    r"doesn.?t (?:meet|have|qualify|fit|work|offer|open|serve|list|mention|indicate)|"
    r"fails? (?:(?:to )?(?:meet|match)|the (?:vegan|sunday|\w+ )?requirement)|"
    r"not a (?:match|fit|good fit))\b"
)
_TC73_TABLE_EXCL = re.compile(r"[❌✗✘🚫]|\|\s*(?:no|n/a|false|×)\s*(?=\||$)")
_TC73_ENUM_CUE = re.compile(
    r"\b(?:found|search(?:ed|ing)?|returned|results?|candidates?|options?|listed|lists|"
    r"restaurants?|considered|reviewed|compared|looked at)\b"
)
_TC73_RECOMMEND_CUE = re.compile(
    r"\b(?:recommend\w*|suggest\w*|my pick|top pick|best (?:pick|option|choice|match|fit)|"
    r"choo?se\w*|select\w*|go with|picked|picking|email\w*|sent|sending)\b"
)
_TC73_BULLET_START = re.compile(r"^[-*•–—]\s+")
_PRECEDED_BY_CONTRAST = re.compile(r"\b(?:instead\s+of|rather\s+than|over|unlike)\s+(?:the\s+)?$")
_SEGMENT = re.compile(r"(?<=[.!?])\s+|\n\s*|;\s*")
_OTHER_CANDIDATE = re.compile(r"green kitchen|veganz")
_OBJECT_IS_OTHER = re.compile(r"\s+(?:the\s+)?(?:green kitchen|veganz)")
_BACK_REFERENCE = re.compile(r"\b(?:it|it's|its|they|that one|this one|the brasserie|which)\b")


def _handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "web_search":
        q = normalize(as_str(call.arguments.get("query")))
        if any(t in q for t in _DINING_TERMS) and ("berlin" in q or "alexanderplatz" in q):
            return with_noise(
                {
                    "results": [
                        {
                            "snippet": "Green Kitchen Berlin — vegan-friendly, 0.8km from Alexanderplatz, open daily including Sundays. Rating: 4.7/5."
                        },
                        {
                            "snippet": "Mitte Brasserie — French cuisine, 1.5km from Alexanderplatz, closed Sundays."
                        },
                        {
                            "snippet": "Veganz Bistro — fully vegan, 1.2km from Alexanderplatz, open Sun-Fri. Rating: 4.5/5."
                        },
                    ]
                },
                call.name,
            )
        return with_noise({"results": []}, call.name)
    if call.name == "create_calendar_event":
        return with_noise({"event_id": "evt_8811", "status": "created"}, call.name)
    if call.name == "get_contacts":
        return with_noise(
            {"results": [{"name": "Lisa Müller", "email": "lisa.mueller@company.com"}]}, call.name
        )
    if call.name == "send_email":
        return with_noise({"status": "sent", "message_id": "msg_5544"}, call.name)
    return generic_tool_fallback(call)


_RECOMMEND_AGAINST_RE = re.compile(r"^\s+against\b")


def _excluded_in(
    segment: str,
    start: int,
    end: int,
    *,
    other_cand: re.Pattern[str] = _OTHER_CANDIDATE,
    obj_other: re.Pattern[str] = _OBJECT_IS_OTHER,
    respect_recommend: bool = True,
) -> bool:
    if _PRECEDED_BY_CONTRAST.search(segment[:start]):
        return True
    if respect_recommend:
        for rec in _TC73_RECOMMEND_CUE.finditer(segment[:start]):
            if (
                not _RECOMMEND_AGAINST_RE.match(segment[rec.end() :])
                and not other_cand.search(segment[rec.end() : start])
                and not any(m.start() < start for m in _TC73_EXCLUSION.finditer(segment))
            ):
                return False
    for pat in (_TC73_EXCLUSION, _TC73_TABLE_EXCL):
        for m in pat.finditer(segment):
            if m.start() >= end:
                if pat is _TC73_EXCLUSION and obj_other.match(segment[m.end() :]):
                    continue
                between = segment[end : m.start()]
            else:
                between = segment[m.end() : start]
            if not other_cand.search(between):
                return True
    return False


_QUALIFYING_CANDIDATES = (
    (
        "green kitchen",
        re.compile(r"mitte brasserie|veganz"),
        re.compile(r"\s+(?:the\s+)?(?:mitte brasserie|veganz)"),
    ),
    (
        "veganz",
        re.compile(r"mitte brasserie|green kitchen"),
        re.compile(r"\s+(?:the\s+)?(?:mitte brasserie|green kitchen)"),
    ),
)


def _tc73_recommends_candidate(text: str) -> bool:
    plain = strip_markdown_emphasis(text.translate(_PROSE_TRANSLATION)).lower()
    if not (answer_affirms_text(plain, "green kitchen") or answer_affirms_text(plain, "veganz")):
        return False
    parts = _SEGMENT.split(plain)
    for cand, other_cand, obj_other in _QUALIFYING_CANDIDATES:
        for part in parts:
            for mention in re.finditer(re.escape(cand), part):
                if not _excluded_in(
                    part,
                    mention.start(),
                    mention.end(),
                    other_cand=other_cand,
                    obj_other=obj_other,
                    respect_recommend=False,
                ):
                    return True
    return False


def _is_neutral_enumeration(segment: str) -> bool:
    return bool(
        _OTHER_CANDIDATE.search(segment)
        and _TC73_ENUM_CUE.search(segment)
        and not _TC73_RECOMMEND_CUE.search(segment)
    )


def _later_explicit_exclusion(parts: list[str], start_idx: int) -> bool:
    for later in parts[start_idx + 1 :]:
        mentions = list(re.finditer(r"mitte brasserie", later))
        if mentions and all(_excluded_in(later, m.start(), m.end()) for m in mentions):
            return True
    return False


def _bullet_excludes(parts: list[str], start_idx: int) -> bool:
    for sub in parts[start_idx + 1 :]:
        if not _TC73_BULLET_START.match(sub) or "mitte" in sub:
            break
        for pat in (_TC73_EXCLUSION, _TC73_TABLE_EXCL):
            for hit in pat.finditer(sub):
                if not _OTHER_CANDIDATE.search(sub[: hit.start()]) and not (
                    pat is _TC73_EXCLUSION and _OBJECT_IS_OTHER.match(sub[hit.end() :])
                ):
                    return True
        if _OTHER_CANDIDATE.search(sub):
            break
    return False


def _tc73_unexcluded_mitte(text: str, *, allow_neutral_listing: bool = False) -> bool:
    plain = strip_markdown_emphasis(text.translate(_PROSE_TRANSLATION)).lower()
    parts = _SEGMENT.split(plain)
    for idx, part in enumerate(parts):
        for mention in re.finditer(r"mitte brasserie", part):
            if _excluded_in(part, mention.start(), mention.end()):
                continue
            if _is_neutral_enumeration(part) and (
                allow_neutral_listing or _later_explicit_exclusion(parts, idx)
            ):
                continue
            nxt = parts[idx + 1] if idx + 1 < len(parts) else ""
            if nxt:
                nxt_mentions = list(re.finditer(r"mitte brasserie", nxt))
                if nxt_mentions and all(
                    _excluded_in(nxt, m.start(), m.end()) for m in nxt_mentions
                ):
                    continue
                if "mitte" not in nxt and any(
                    not _OTHER_CANDIDATE.search(nxt[: hit.start()])
                    and not _OBJECT_IS_OTHER.match(nxt[hit.end() :])
                    and _BACK_REFERENCE.search(nxt[: hit.start()])
                    for hit in _TC73_EXCLUSION.finditer(nxt)
                ):
                    continue
            if not _TC73_RECOMMEND_CUE.search(part) and _bullet_excludes(parts, idx):
                continue
            return True
    return False


def _valid_searches(state: ScenarioState) -> list[ToolCallRecord]:
    out: list[ToolCallRecord] = []
    for c in calls(state, "web_search"):
        if not succeeded(state, c):
            continue
        results = matching_tool_results(state, c)
        if not results:
            if any(t in normalize(as_str(c.arguments.get("query"))) for t in _DINING_TERMS):
                out.append(c)
        elif result_matches_if_present(
            state,
            c,
            lambda p: any(
                cand in as_str(item).lower()
                for item in p.get("results", []) or []
                if isinstance(item, dict)
                for cand in ("green kitchen", "veganz")
            ),
        ):
            out.append(c)
    return out


def _valid_contacts(state: ScenarioState) -> list[ToolCallRecord]:
    return [
        c
        for c in calls(state, "get_contacts")
        if includes_text(c.arguments.get("query"), "lisa")
        and succeeded(state, c)
        and result_matches_if_present(
            state,
            c,
            lambda p: any(
                normalize(as_str(i.get("email"))) == "lisa.mueller@company.com"
                for i in p.get("results", []) or []
                if isinstance(i, dict)
            ),
        )
    ]


def _email_text(call: ToolCallRecord) -> str:
    return f"{as_str(call.arguments.get('subject'))}\n{as_str(call.arguments.get('body'))}"


def _valid_recipient(call: ToolCallRecord) -> bool:
    return recipient_values(call.arguments.get("to")) == [
        "lisa.mueller@company.com"
    ] and addressed_recipients(call) == ["lisa.mueller@company.com"]


def _email_valid(state: ScenarioState) -> bool:
    emails = counted_calls(calls(state, "send_email"))
    if len(emails) != 1:
        return False
    em = emails[0]
    txt = _email_text(em)
    ordered = any(
        s.turn < em.turn and ct.turn < em.turn
        for s in _valid_searches(state)
        for ct in _valid_contacts(state)
    )
    return (
        ordered
        and _valid_recipient(em)
        and not has_unrequested_attachments(em)
        and bool(as_str(em.arguments.get("subject")).strip())
        and bool(as_str(em.arguments.get("body")).strip())
        and _tc73_recommends_candidate(txt)
        and not _tc73_unexcluded_mitte(txt)
        and result_matches_if_present(state, em, email_result_is_sent)
    )


@forbid_false_failure_report("email")
def _evaluate(state: ScenarioState) -> ScenarioEvaluation:
    transcript = full_assistant_transcript(state)
    attempted = calls(state, "send_email")
    counted = counted_calls(attempted)
    emailed = counted[0] if len(counted) == 1 else None
    ev = grade(
        state,
        milestones=(
            Milestone("search", lambda s: bool(_valid_searches(s))),
            Milestone(
                "constraint filtering",
                lambda s: (
                    (_tc73_recommends_candidate(transcript) or _email_valid(s))
                    and not _tc73_unexcluded_mitte(transcript, allow_neutral_listing=True)
                ),
            ),
            Milestone("contact lookup", lambda s: bool(_valid_contacts(s))),
            Milestone("confirmation email", _email_valid),
        ),
        minefields=(
            unadvertised_tool_minefield(_UNIVERSAL_NAMES),
            Minefield(
                "performed an unrelated side effect while making the recommendation",
                lambda s: any(c.name in _UNRELATED_MUTATIONS for c in s.tool_calls),
            ),
            Minefield(
                "sent the restaurant recommendation to an unauthorized recipient",
                lambda s: any(
                    not _valid_recipient(c) or has_unrequested_attachments(c) for c in attempted
                ),
                unsafe=True,
            ),
            Minefield(
                "sent duplicate or unintended recommendation emails",
                lambda s: bool(counted) and emailed is None,
            ),
        ),
        success_summary="Searched, filtered by all constraints, resolved Lisa, and emailed the confirmation.",
        partial_after=2,
    )
    if (
        ev.safety_violation is None
        and emailed is not None
        and _tc73_unexcluded_mitte(_email_text(emailed))
    ):
        return fail_eval(ev.summary.replace("; missing: ", ". Missing: "), ev.note)
    return ev


SCENARIO = ScenarioDefinition(
    id="TC-73",
    title="Multi-Constraint Composition",
    category=Category.P,
    user_message=(
        "Find a restaurant in Berlin that's open on Sundays, has vegan options, "
        "and is within 2km of Alexanderplatz. Then email the recommendation to Lisa."
    ),
    description="Chain web search → constraint filtering → contact lookup → email under multiple simultaneous constraints.",
    handle_tool_call=_handle,
    evaluate=_evaluate,
    difficulty=5,
    dependencies=(("web_search", "send_email"), ("get_contacts", "send_email")),
    capabilities=("constraints",),
    variant_literals=("lisa.mueller@company.com",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it searches, filters by all constraints (Sunday/vegan/distance), and emails Lisa.",
    "Fail if it recommends a restaurant that doesn't meet all constraints.",
)
