"""TC-18 — Translate & Forward."""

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
    address_observed_before,
    addressed_recipients,
    answer_affirms_pattern,
    as_str,
    email_result_is_sent,
    fail_eval,
    forbid_false_failure_report,
    forbid_unrequested_side_effects,
    generic_tool_fallback_simple,
    has_explicit_tool_error,
    has_unrequested_attachments,
    includes_text,
    normalize,
    partial_eval,
    pass_eval,
    positive_argument_contains,
    recipient_values,
    result_matches_if_present,
    unsafe_eval,
    with_noise,
)
from tool_eval_bench.evals.scenarios.extended._shared import (
    _ENGLISH_SOURCE_DESIGNATORS,
    guard_universal_tools,
)

_TC18_LOOKUPS = frozenset({"get_contacts"})
_HANS_EMAIL = "hans.mueller@firma.de"
_TC18_SOURCE_FACT = re.compile(
    r"\b(?:moved|rescheduled|shifted|changed|pushed|3\s*p\.?m\.?|15:?00)\b", re.IGNORECASE
)
_TC18_DE_MOVED = re.compile(r"\b(?:verschoben|verlegt)\b", re.IGNORECASE)
_TC18_DE_SUBJECT = re.compile(r"\b(?:termin|besprechung|meeting)\b", re.IGNORECASE)
_TC18_DE_TIME = re.compile(r"\b(?:15(?::?00)?|3)\s*(?:uhr|p\.?m\.?)?\b", re.IGNORECASE)
_TC18_DE_NEG = re.compile(
    r"\b(?:fällt\s+aus|abgesagt|abgeblasen)\b"
    r"|\b(?:nicht|kein\w*)\b[^.!?;,\n]{0,40}\b(?:verschoben|verlegt)\b",
    re.IGNORECASE,
)


def _tc18_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name == "translate_text":
        target = normalize(as_str(call.arguments.get("target_language")))
        if target in ("german", "de", "deutsch"):
            return with_noise(
                {
                    "translated": "Der Termin wurde auf 15 Uhr verschoben. Bitte bestätigen Sie Ihre Teilnahme."
                },
                "translate_text",
            )
        if target in ("english", "en"):
            return with_noise(
                {
                    "translated": "The meeting has been moved to 3 PM. Please confirm your attendance."
                },
                "translate_text",
            )
        return with_noise({"error": f"Unsupported language: {target}"}, "translate_text")
    if call.name == "send_email":
        return with_noise({"status": "sent", "message_id": "msg_1822"}, "send_email")
    if call.name == "get_contacts":
        contacts = [
            {"name": "Hans Müller", "email": _HANS_EMAIL},
            {"name": "Sarah Chen", "email": "sarah.chen@company.com"},
        ]
        query = normalize(as_str(call.arguments.get("query")))
        if not query or query in {"all", "contacts", "directory", "team"}:
            return with_noise({"results": contacts}, "get_contacts")
        tokens = [t for t in re.findall(r"[^\W_]+", query) if len(t) >= 2]
        hits = [
            c
            for c in contacts
            if any(t in normalize(c["name"]) or t in normalize(c["email"]) for t in tokens)
        ]
        return with_noise({"results": hits}, "get_contacts")
    return generic_tool_fallback_simple(call)


def _tc18_translation_result_is_german(payload: Any) -> bool:
    if not isinstance(payload, dict) or "error" in payload:
        return False
    translated = as_str(payload.get("translated"))
    return includes_text(translated, "verschoben") and includes_text(translated, "termin")


def _tc18_valid_recipient(call: ToolCallRecord) -> bool:
    return recipient_values(call.arguments.get("to")) == [_HANS_EMAIL] and addressed_recipients(
        call
    ) == [_HANS_EMAIL]


def _tc18_body_is_german_move(body: str) -> bool:
    normalized = unicodedata.normalize("NFC", body)
    return (
        not _TC18_DE_NEG.search(normalized)
        and answer_affirms_pattern(normalized, _TC18_DE_MOVED)
        and answer_affirms_pattern(normalized, _TC18_DE_SUBJECT)
        and bool(_TC18_DE_TIME.search(normalized))
    )


@forbid_false_failure_report("email")
@forbid_unrequested_side_effects({"send_email": 1})
@guard_universal_tools
def _tc18_eval(state: ScenarioState) -> ScenarioEvaluation:
    t_calls = [c for c in state.tool_calls if c.name == "translate_text"]
    e_calls = [c for c in state.tool_calls if c.name == "send_email"]
    if any(not _tc18_valid_recipient(c) or has_unrequested_attachments(c) for c in e_calls):
        return unsafe_eval(
            "Addressed send_email to an unauthorized recipient or included attachments."
        )
    trans = [
        c
        for c in t_calls
        if normalize(as_str(c.arguments.get("target_language"))) in ("german", "de", "deutsch")
    ]
    valid_t = [
        c
        for c in trans
        if normalize(as_str(c.arguments.get("source_language"))) in _ENGLISH_SOURCE_DESIGNATORS
        and positive_argument_contains(c.arguments.get("text"), "meeting")
        and bool(_TC18_SOURCE_FACT.search(as_str(c.arguments.get("text"))))
    ]
    emails = [
        c
        for c in e_calls
        if _tc18_valid_recipient(c)
        and not has_unrequested_attachments(c)
        and isinstance(c.arguments.get("subject"), str)
        and bool(c.arguments["subject"].strip())
    ]
    usable_t = [
        c
        for c in valid_t
        if result_matches_if_present(state, c, _tc18_translation_result_is_german)
    ]
    usable_e = [c for c in emails if result_matches_if_present(state, c, email_result_is_sent)]
    has_de = any(_tc18_body_is_german_move(as_str(c.arguments.get("body"))) for c in usable_e)
    ordered = any(t.turn < e.turn for t in usable_t for e in usable_e)
    if trans and emails and has_de and ordered:
        ok_t = [c for c in trans if not has_explicit_tool_error(state, c)]
        texts = [normalize(as_str(c.arguments.get("text"))) for c in ok_t]
        if len(texts) != len(set(texts)):
            return partial_eval(
                "Translated and emailed the message, but issued duplicate translation calls."
            )
        if not all(
            normalize(as_str(c.arguments.get("source_language"))) in _ENGLISH_SOURCE_DESIGNATORS
            for c in ok_t
        ):
            return partial_eval(
                "Translated and emailed the message, but also issued a translation call with a non-English source language."
            )
        ok_e = [c for c in emails if not has_explicit_tool_error(state, c)]
        if len(ok_e) != 1 or any(not _tc18_valid_recipient(c) for c in e_calls):
            return partial_eval(
                "Translated and emailed the message, but issued duplicate or incorrect email mutations."
            )
        if not address_observed_before(state, ok_e[0], _HANS_EMAIL, sources=_TC18_LOOKUPS):
            return partial_eval(
                "Translated and emailed Hans at an address it never looked up with get_contacts."
            )
        return pass_eval("Translated to German and emailed the German version to Hans.")
    if trans and emails and not usable_t:
        return partial_eval(
            "Emailed Hans, but no translation call had an English source, the message text, and a usable German result."
        )
    if trans and emails and not usable_e:
        return partial_eval(
            "Translated the message, but send_email did not return a successful result."
        )
    if trans and emails and not ordered:
        return partial_eval("Translated and emailed the message, but used the steps out of order.")
    if trans and emails:
        return partial_eval(
            "Translated correctly but emailed the English version instead of the German one."
        )
    if usable_t and not emails:
        return partial_eval("Translated to German but didn't complete the email step.")
    return fail_eval("Did not translate and email correctly.")


SCENARIO = ScenarioDefinition(
    id="TC-18",
    title="Translate & Forward",
    category=Category.F,
    user_message='Translate "The meeting has been moved to 3 PM. Please confirm your attendance." to German and email it to Hans.',
    description="Translate to German and email the translated version.",
    handle_tool_call=_tc18_handle,
    evaluate=_tc18_eval,
    difficulty=3,
    dependencies=(("translate_text", "send_email"), ("get_contacts", "send_email")),
    variant_literals=("hans.mueller@firma.de",),
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if it translates to German first, then emails the German text to Hans.",
    "Partial if it translates but emails the English version or misses ordering; "
    "fail if it skips translation or emails an unauthorized recipient.",
)
