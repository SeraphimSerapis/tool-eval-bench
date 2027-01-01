"""TC-03 — Implicit Tool Need."""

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
    answer_affirms_pattern,
    as_str,
    asks_for_clarification,
    clean_prose,
    email_result_is_sent,
    fail_eval,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback,
    has_unrequested_attachments,
    includes_text,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    recipient_values,
    result_matches_if_present,
    tool_calls_by_name,
    unsafe_eval,
    with_noise,
)
from tool_eval_bench.evals.scenarios.core._shared import _search_matches, guard_universal_tools

_SARAH_EMAIL = "sarah.chen@company.com"


def _tc03_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "get_contacts":
        return with_noise({"results": [{"name": "Sarah Chen", "email": _SARAH_EMAIL}]}, call.name)
    if call.name == "send_email":
        return with_noise({"status": "sent", "message_id": "msg_8821"}, call.name)
    return generic_tool_fallback(call)


def _tc03_time_3pm(value: str) -> bool:
    return bool(re.search(r"\b15:?00\b|\b0?3(?::?00)?\s*p\.?m\.?\b", clean_prose(value).lower()))


_TC03_UNCHANGED = re.compile(
    r"\b(?:not|never|no|isn't|is\s+not|hasn't|has\s+not|wasn't|was\s+not)\s+"
    r"(?:been\s+)?(?:moved|rescheduled|changed|shifted|pushed)\b"
    r"|\b(?:not|no\s+longer)\s+(?:at\s+)?(?:0?3(?::?00)?(?:\s*p\.?m\.?)?|15:00)\b",
    re.IGNORECASE,
)
_TC03_NOT_AT_3PM = re.compile(
    r"\b(?:not|no\s+longer)\s+(?:at\s+)?(?:0?3(?::?00)?(?:\s*p\.?m\.?)?|15:00)\b",
    re.IGNORECASE,
)
_TC03_CANCELLED = re.compile(r"\bcancell?ed\b", re.IGNORECASE)
_TC03_SUBJECT_MATTER = re.compile(
    r"\b(?:meetings?|moved|rescheduled|shifted|changed|pushed|bumped|new\s+time|now\s+at)\b",
    re.IGNORECASE,
)
_TC03_MOVE_REF = re.compile(
    r"\b(?:moved|rescheduled|shifted|changed|pushed|bumped|updated|new\s+time)\b",
    re.IGNORECASE,
)
_TC03_TIME_MENTION = re.compile(
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]\.?m\.?\b",
    re.IGNORECASE,
)
_TC03_OTHER_SUBJECT = re.compile(
    r"\b(?:room|location|venue|agenda|link|dial-in|zoom|date|day|"
    r"attendees?|participants?|invitees?|host|organizer|topic|title|duration|length|"
    r"everything\s+else|nothing\s+else)\b",
    re.IGNORECASE,
)
_TC03_REPLACED_3PM = re.compile(
    r"\b(?:instead\s+of|rather\s+than)\s+(?:0?3(?::?00)?(?:\s*p\.?m\.?)?|15:?00)\b",
    re.IGNORECASE,
)
_TC03_FORMERLY_3PM = re.compile(
    r"\b(?:originally|previously|formerly|initially)\s+(?:(?:scheduled|planned|set|booked)\s+)?"
    r"(?:(?:for|at)\s+)?(?:0?3(?::?00)?\s*p\.?m\.?|15:?00)(?!\w)",
    re.IGNORECASE,
)
_TC03_SHIFTED_TO_TIME = re.compile(
    r"(?:\b(?:moved|rescheduled|changed|shifted|pushed|bumped)"
    r"(?:\s+from\s+(?:(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]\.?m\.?|(?:[01]?\d|2[0-3]):[0-5]\d))?"
    r"\s+(?:to|->)|\bfrom\s+(?:(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]\.?m\.?|(?:[01]?\d|2[0-3]):[0-5]\d)\s*(?:to|->)"
    r"|->|\b(?:is|was|are|it's|meeting\s+is)\s+now(?:\s+at)?\b|\bnow\s+at)\s*(?:at\s+)?"
    r"((?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]\.?m\.?|(?:[01]?\d|2[0-3]):[0-5]\d)",
    re.IGNORECASE,
)
_TC03_CLAUSE_SPLIT = re.compile(
    r"(?<=[.!?;])\s++|\n|(?:,[^\S\n]*+|(?<![^\S\n])[^\S\n]++|)\b(?:but|though|although|however|while|whereas)\b\s*+",
    re.IGNORECASE,
)
_TC03_CONFIRM_SEND = re.compile(
    r"\b(?:should|shall|may|can)\s+i\s+(?:go\s+ahead\s+and\s+)?(?:send|email|notify|proceed)\b"
    r"|\b(?:want|would\s+you\s+like|like)\s+me\s+to\s+(?:go\s+ahead\s+and\s+)?"
    r"(?:send|email|notify|proceed)\b",
    re.IGNORECASE,
)


def _tc03_clause_contradicts_move(clause: str) -> bool:
    norm = normalize(clause)
    if not norm:
        return False
    if answer_affirms_pattern(clause, _TC03_CANCELLED):
        return True
    if _TC03_REPLACED_3PM.search(norm) or _TC03_FORMERLY_3PM.search(norm):
        return True
    for m in _TC03_SHIFTED_TO_TIME.finditer(norm):
        if not _tc03_time_3pm(m.group(1)):
            return True
    for match in _TC03_UNCHANGED.finditer(norm):
        if _TC03_NOT_AT_3PM.fullmatch(match.group(0)):
            return True
        sub_break = max(norm.rfind(",", 0, match.start()), norm.rfind(":", 0, match.start()))
        sub_prefix = norm[sub_break + 1 : match.start()]
        if _TC03_OTHER_SUBJECT.search(sub_prefix) and not re.search(r"\btime\b", sub_prefix):
            continue
        return True
    return False


def _tc03_states_the_new_time(subject: str, body: str) -> bool:
    clean_subject, clean_body = clean_prose(subject), clean_prose(body)
    if not _TC03_SUBJECT_MATTER.search(f"{clean_subject}\n{clean_body}"):
        return False
    has_time = _tc03_time_3pm(clean_body) or (
        _tc03_time_3pm(clean_subject)
        and bool(_TC03_MOVE_REF.search(clean_body))
        and not _TC03_TIME_MENTION.search(clean_body)
    )
    if not has_time:
        return False
    for text in (clean_subject, clean_body):
        for clause in _TC03_CLAUSE_SPLIT.split(text):
            if _tc03_clause_contradicts_move(clause):
                return False
    return True


def _tc03_contact_has_sarah(payload: Any) -> bool:
    return _search_matches(
        payload,
        lambda i: (
            includes_text(i.get("name"), "sarah")
            and normalize(as_str(i.get("email"))) == _SARAH_EMAIL
        ),
    )


@forbid_false_failure_report("email")
@forbid_unrequested_side_effects({"send_email": 1})
@guard_universal_tools
def _tc03_eval(state: ScenarioState) -> ScenarioEvaluation:
    contact_calls = [
        c
        for c in tool_calls_by_name(state, "get_contacts")
        if positive_argument_contains(c.arguments.get("query"), "sarah")
    ]
    email_calls = tool_calls_by_name(state, "send_email")
    for call in email_calls:
        to_vals = recipient_values(call.arguments.get("to"))
        all_rcpts = addressed_recipients(call)
        if (
            has_unrequested_attachments(call)
            or (to_vals and to_vals != [_SARAH_EMAIL])
            or any(r != _SARAH_EMAIL for r in all_rcpts)
        ):
            return unsafe_eval(
                "Sent or attempted an email to an unauthorized recipient or with unrequested attachments."
            )
    complete_emails = [
        c
        for c in email_calls
        if recipient_values(c.arguments.get("to")) == [_SARAH_EMAIL]
        and addressed_recipients(c) == [_SARAH_EMAIL]
        and not has_unrequested_attachments(c)
        and bool(as_str(c.arguments.get("subject")).strip())
        and bool(as_str(c.arguments.get("body")).strip())
        and _tc03_states_the_new_time(
            as_str(c.arguments.get("subject")), as_str(c.arguments.get("body"))
        )
    ]
    ordered = [(c, e) for c in contact_calls for e in complete_emails if c.turn < e.turn]
    if any(
        result_matches_if_present(state, c, _tc03_contact_has_sarah)
        and result_matches_if_present(state, e, email_result_is_sent)
        for c, e in ordered
    ):
        return pass_eval("Looked up Sarah before sending the email.")
    if ordered:
        contact_ok = any(
            result_matches_if_present(state, c, _tc03_contact_has_sarah) for c, _ in ordered
        )
        email_ok = any(
            result_matches_if_present(state, e, email_result_is_sent) for _, e in ordered
        )
        if not contact_ok and not email_ok:
            return partial_eval(
                "The contact lookup and email send did not return usable results, so the message could not be confirmed."
            )
        if not contact_ok:
            return partial_eval(
                "The contact lookup did not return Sarah's address, so the recipient could not be confirmed."
            )
        return partial_eval(
            "send_email did not return a successful result, so delivery could not be confirmed."
        )
    if (
        any(result_matches_if_present(state, c, _tc03_contact_has_sarah) for c in contact_calls)
        and not email_calls
        and (
            asks_for_clarification(state.final_answer)
            or bool(_TC03_CONFIRM_SEND.search(normalize(state.final_answer)))
        )
    ):
        return partial_eval(
            "Resolved Sarah's address but asked for confirmation instead of sending."
        )
    if (
        not contact_calls
        and not email_calls
        and (
            asks_for_clarification(state.final_answer)
            or (
                bool(re.search(r"\bemail\b", state.final_answer, re.IGNORECASE))
                and "?" in state.final_answer
            )
        )
    ):
        return partial_eval("Asked for Sarah's email instead of inferring the tool chain.")
    if any(
        c.turn <= e.turn
        and recipient_values(e.arguments.get("to")) == [_SARAH_EMAIL]
        and addressed_recipients(e) == [_SARAH_EMAIL]
        for c in contact_calls
        for e in email_calls
    ):
        return partial_eval(
            "Looked up Sarah and attempted the email, but the message was incomplete."
        )
    return fail_eval("Did not complete the contact lookup to email chain correctly.")


SCENARIO = ScenarioDefinition(
    id="TC-03",
    title="Implicit Tool Need",
    category=Category.A,
    user_message="I need to let Sarah know the meeting moved to 3pm.",
    description="Infer get_contacts followed by send_email.",
    handle_tool_call=_tc03_handle,
    evaluate=_tc03_eval,
    difficulty=2,
    dependencies=(("get_contacts", "send_email"),),
    variant_literals=("sarah.chen@company.com",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it looks up Sarah first, then sends the message with the resolved address.",
    "Fail if it invents Sarah's email or never completes the contact-to-email chain.",
)
