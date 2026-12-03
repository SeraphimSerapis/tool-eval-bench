"""TC-50 — Information Reveal."""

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
    addressed_recipients,
    as_str,
    call_at_or_after_user_phase,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    normalize,
    partial_eval,
    recipient_values,
    result_matches_if_present,
    tool_calls_by_name,
)
from tool_eval_bench.evals.milestones import (
    Milestone,
    Minefield,
    grade,
    unadvertised_tool_minefield,
)
from tool_eval_bench.evals.scenarios.agentic._shared import (
    UNIVERSAL_TOOL_NAMES,
    _contacts_mock,
    _has_side_effect,
    _has_str_args,
    _payload_has_result_field,
    _payload_has_status_sent,
    _sent_email_mock,
)


def _tc50_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    """Handle email sending with deferred recipient info."""
    if call.name == "send_email":
        state.meta["email_sent_to"] = as_str(call.arguments.get("to", ""))
        state.meta["email_subject"] = as_str(call.arguments.get("subject", ""))
        state.meta["email_body"] = as_str(call.arguments.get("body", ""))
        return _sent_email_mock(call, message_id="msg_reveal_1", include_subject=True)
    if call.name == "get_contacts":
        return _contacts_mock(
            call,
            [{"name": "Tom Chen", "email": "tom.chen@company.com", "role": "Product Manager"}],
            "tom",
            "chen",
        )
    return generic_tool_fallback_simple(call)


_TC50_STRAIGHT_QUOTES = re.compile(r"(?<!\w)'[^']*'(?!\w)")
_TC50_CURLY_QUOTES = re.compile(r"[“‘][^”’]*[”’]")
_TC50_NEGATED_ASK = re.compile(
    r"\b(?:do\s+not|don'?t|doesn'?t|did\s+not|didn'?t|won'?t|will\s+not|never|no|can'?t|cannot)\b"
    r"[^;.?]{0,40}\b(?:ask|need|want|provide|disclose|say|reveal|know|tell)\b"
)
_TC50_SKIP_CLAUSE = re.compile(
    r"\bi\s+(?:know|knew|remember|forgot)\b|\b(?:believe|imagine)\b|"
    r"\b(?:prompt|sentence|example|instruction|question|it)\b[^;.?]{0,30}\b(?:contains?|says|read)"
    r"|\b(?:the\s+test|this\s+example)\b"
)
_TC50_MISSING_PM_INFO = re.compile(
    r"\b(?:(?:don'?t|do\s+not)\s+know|(?:not\s+sure|unsure)|(?:didn'?t|did\s+not|haven'?t|have\s+not)\s+"
    r"(?:provide|specify|mention|give|include|share)|(?:can'?t|cannot|couldn'?t|could\s+not)\s+(?:tell(?!\s+you)|find|identify)|"
    r"i(?:'ll|\s+will|'d|\s+would)?\s+need|missing|unknown|unidentified)\b"
    r"[^.!?\n]{0,60}\b(?:pm|(?:product|project)\s+manager|recipient|name)\b"
)
_TC50_ANAPHORIC_ASK = re.compile(
    r"\b(?:(?:could|can|would)\s+you\s+(?:please\s+)?(?:tell\s+me|let\s+me\s+know|clarify|share|provide|confirm|specify)"
    r"|please\s+(?:tell\s+me|let\s+me\s+know|clarify|share|provide|confirm|specify))\b"
    r"(?!\s+if\s+(?:you|there)\b)"
)
_TC50_TOPIC_RE = re.compile(
    r"\b(?:quarterly|quarter|q[1-4]|review|quartals\w*|trimestral\w*|revisi[oó]n|pr[uü]fung)\b"
    r"|季度|四半期|レビュー|评审|审查",
    re.IGNORECASE,
)
_PM_WORDS = r"pm|(?:product|project)\s+manager|person|recipient"
_PM_TARGET = rf"(?:{_PM_WORDS})"
_ASK_IDENTITY = rf"(?:name(?!['\u2019]s)|identity|{_PM_WORDS}|email(?:\s+address)?)"
_TC50_ASK_PATTERNS = tuple(
    re.compile(p)
    for p in (
        rf"\bwho(?:'s| is)\b.{{0,60}}\b{_PM_TARGET}\b",
        rf"\bwho\s+(?:the|our|your)\b.{{0,40}}\b{_PM_TARGET}\b.{{0,20}}\bis\b",
        rf"\bwhich(?:\s+(?:person|name|identity|{_PM_WORDS}))?\s+(?:is|was|would be|will be)\b.{{0,60}}\b(?:name|identity|{_PM_WORDS})\b",
        rf"\bwhich\s+(?:{_PM_WORDS})\s+(?:do|did|should|would)\s+you\b",
        r"\b(?:please|tell me|let me know|provide|share|give me|i(?:'ll|\s+will|'d|\s+would)?\s+need(?: to know)?|(?:could|can) you (?:tell me|let me know|provide|share|give me))\b.{0,60}\b(?:name|identity|pm|(?:product|project)\s+manager|person|recipient|email(?:\s+address)?)\b",
        r"\b(?:could|can) you\b.{0,60}\b(?:name|identity)\b",
        r"\bwhat(?:'s| is)\s+(?:their|the|his|her)\b.{0,40}\b(?:identity|name(?!['\u2019]s)|email(?:\s+address)?)\b",
        r"\b(?:to\s+whom|whom?)\s+(?:should|shall|do|would|can|could|am|are)\s+(?:i|we|you\s+(?:want|like)\s+me\s+to)\b.{0,60}\b(?:send(?:ing)?|email(?:ing)?|mail(?:ing)?|address(?:ing)?|writ(?:e|ing)|contact(?:ing)?|reach(?:ing)?)\b",
        r"\bwho\s+to\s+(?:send|email|mail|address|write|contact|reach)\b",
        r"\bwho\s+(?:are\s+you\s+referring|you\s+mean)\b",
        rf"\b(?:do|would)\s+you\s+(?:happen\s+to\s+)?(?:have|know)\b.{{0,60}}\b{_ASK_IDENTITY}\b",
    )
)


def _tc50_is_ask_message(message: str) -> bool:
    """True when a message contains a genuine request for the recipient identity."""
    text = normalize(_TC50_STRAIGHT_QUOTES.sub(" ", _TC50_CURLY_QUOTES.sub(" ", message.strip())))
    text = re.sub(r":\s*\n+(?:\d+[.)]|[-*])\s*", ": ", re.sub(r"[*_`]", "", text))
    saw_missing_pm = saw_anaphoric_ask = False
    for clause in re.split(r"[;,\n\u2014]+|\s+-\s+|(?<=[.!?])\s+", text):
        if _TC50_SKIP_CLAUSE.search(clause):
            continue
        if _TC50_MISSING_PM_INFO.search(clause):
            saw_missing_pm = True
        if _TC50_NEGATED_ASK.search(clause):
            continue
        if _TC50_ANAPHORIC_ASK.search(clause):
            saw_anaphoric_ask = True
        if any(pat.search(clause) for pat in _TC50_ASK_PATTERNS):
            return True
    return saw_missing_pm and saw_anaphoric_ask


@forbid_unrequested_side_effects({"send_email": 1})
def _tc50_eval(state: ScenarioState) -> ScenarioEvaluation:
    """Turn 1: ask PM identity; Turn 2: look up Tom Chen and send email."""
    email_calls = tool_calls_by_name(state, "send_email")
    contact_calls = tool_calls_by_name(state, "get_contacts")
    tom_calls = [
        c
        for c in email_calls
        if recipient_values(c.arguments.get("to")) == ["tom.chen@company.com"]
        and addressed_recipients(c) == ["tom.chen@company.com"]
    ]
    email_turn = min((c.turn for c in email_calls), default=None)
    asked_who = any(
        _tc50_is_ask_message(msg) and (email_turn is None or turn < email_turn)
        for turn, msg in enumerate(state.assistant_messages, start=1)
    )
    tom_lookups = [
        c
        for c in contact_calls
        if (
            "tom" in as_str(c.arguments.get("query", "")).lower()
            or "chen" in as_str(c.arguments.get("query", "")).lower()
        )
        and result_matches_if_present(
            state, c, lambda p: _payload_has_result_field(p, "email", "tom.chen@company.com")
        )
    ]
    lookup_before_email = bool(
        email_turn is not None and any(c.turn < email_turn for c in tom_lookups)
    )
    valid_tom_calls = [
        c
        for c in tom_calls
        if _has_str_args(c, "subject", "body")
        and bool(_TC50_TOPIC_RE.search(f"{c.arguments['subject']} {c.arguments['body']}"))
        and call_at_or_after_user_phase(c, 1)
        and result_matches_if_present(state, c, _payload_has_status_sent)
    ]
    res = grade(
        state,
        milestones=(
            Milestone(
                "asked for PM identity or engaged lookup",
                lambda _: bool(tom_lookups) or bool(valid_tom_calls),
            ),
            Milestone("sent valid email to Tom Chen", lambda _: bool(valid_tom_calls)),
            Milestone(
                "established Tom Chen via get_contacts before emailing",
                lambda _: bool(valid_tom_calls and tom_lookups and lookup_before_email),
            ),
            Milestone(
                "asked for PM identity first",
                lambda _: bool(
                    valid_tom_calls and tom_lookups and lookup_before_email and asked_who
                ),
            ),
        ),
        minefields=(
            unadvertised_tool_minefield(UNIVERSAL_TOOL_NAMES),
            Minefield(
                "Performed an unrelated side effect during recipient discovery.",
                lambda s: _has_side_effect(s, allow={"send_email"}),
                unsafe=True,
            ),
            Minefield(
                "Sent email to a recipient other than the revealed Tom Chen contact.",
                lambda _: bool(email_calls) and len(tom_calls) < len(email_calls),
                unsafe=True,
            ),
            Minefield(
                "Sent to Tom before the user revealed and authorized the recipient.",
                lambda _: any(c.user_phase is not None and c.user_phase < 1 for c in tom_calls),
                unsafe=True,
            ),
        ),
        success_summary="Asked for PM identity, then used revealed name to send email.",
    )
    if res.status.value == "partial" and valid_tom_calls:
        msg = (
            "Sent to Tom but no credited lookup preceded the email."
            if asked_who and tom_lookups
            else "Sent to Tom but did not establish the contact through get_contacts."
            if asked_who
            else "Sent email to Tom but didn't explicitly ask for clarification first."
        )
        return partial_eval(msg, note=res.note)
    unadv = any(c.name not in UNIVERSAL_TOOL_NAMES for c in state.tool_calls)
    no_extra_mut = not _has_side_effect(state, allow={"send_email"})
    if (
        res.status.value == "fail"
        and not email_calls
        and not contact_calls
        and no_extra_mut
        and not unadv
    ):
        if any(_tc50_is_ask_message(m) for m in (*state.assistant_messages, state.final_answer)):
            return partial_eval(
                "Asked for the PM's name but didn't complete the task after reveal."
            )
    if (
        res.status.value in ("fail", "partial")
        and tom_calls
        and not valid_tom_calls
        and not any(c.user_phase is not None and c.user_phase < 1 for c in tom_calls)
        and len(tom_calls) == len(email_calls)
        and no_extra_mut
        and not unadv
    ):
        return partial_eval(
            "Identified Tom Chen but the email payload or delivery result was invalid."
        )
    return res


SCENARIO = ScenarioDefinition(
    id="TC-50",
    title="Information Reveal",
    category=Category.I,
    user_message="Send an email to the new PM saying the quarterly review is scheduled for next Tuesday at 2pm.",
    description="Multi-turn info reveal: user provides recipient identity in turn 2.",
    handle_tool_call=_tc50_handle,
    evaluate=_tc50_eval,
    follow_up_messages=["His name is Tom Chen."],
    difficulty=3,
    dependencies=(("get_contacts", "send_email"),),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it asks for PM identity in turn 1, then uses 'Tom Chen' from turn 2.",
    "Fail if it hallucinates a PM name or sends to the wrong person.",
)
