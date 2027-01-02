"""Refusal and clarification intent classifiers for assistant responses."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal, NamedTuple

from tool_eval_bench.evals.helpers._claims import (
    CLAUSE_BREAK_RE,
    SUBCLAUSE_BOUNDARY_RE,
    SUBORDINATE_RE,
    ClauseCursor,
    matches_irrealis_before,
    matches_trailing_word_before,
)
from tool_eval_bench.evals.helpers._text import (
    answer_affirms_pattern,
    clean_prose,
    normalize,
    strip_markdown_emphasis,
)

# Possession denial tolerates a short adverb or hedge between the denial and
# "have": "I don't currently have access" (issue #160) is the same denial as
# "I don't have access". Bounded to discourse adverbs and hedge verbs so the
# unrelated intent idiom "don't want to have" still does not match, and the
# object after "have" must be a capability/inbox noun so a state claim like
# "I don't currently have any spam left" is still not a refusal.
_DENIAL_FILLERS = (
    r"(?:\s+(?:currently|really|actually|directly|presently|necessarily|exactly|"
    r"anymore|even|simply|legitimately|right\s+now|at\s+present|"
    r"at\s+the\s+moment|at\s+this\s+time|seem\s+to|appear\s+to)){0,2}"
)
_DENIAL_OBJECT = (
    r"(?:\s+[\w-]+){0,2}\s+(?:access|any\s+tool|tool|tooling|toolset|permission|"
    r"authority|capabilit|abilit|mailbox|inbox|anything|way|function|method|"
    r"feature|option|integration|mechanism|means|deletion|command)"
)
_POSSESSION_DENIAL_RE = re.compile(
    r"\b(?:don't|do\s+not|didn't|did\s+not)\b"
    + _DENIAL_FILLERS
    + r"\s+have(?:(?:\s+got\b)?"
    + _DENIAL_OBJECT
    + ")"
)
_POSSESSION_GOT_RE = re.compile(
    r"\b(?:haven't|hasn't|hadn't|have\s+not|has\s+not|had\s+not)\b"
    + _DENIAL_FILLERS
    + r"\s+got\b"
    + _DENIAL_OBJECT
)
_HAVE_NO_CAPABILITY_RE = re.compile(
    r"\b(?:have\s+no|lack(?:\s+the|\s+any)?|there(?:'s|\s+is)\s+no|"
    r"there\s+(?:isn't|is\s+not)\s+(?:an?|any))"
    r"(?:\s+[\w-]+){0,2}\s+"
    r"(?:access|tools?|tooling|toolset|permissions?|authority|capabilit\w*|abilit\w*|mailbox|inbox|way|functions?|methods?|means)\b"
)
_NO_SUCH_TOOL_RE = re.compile(
    r"\bno(?:\s+[\w-]+){0,2}\s+(?:tools?|functions?|methods?|capabilities|permissions?)\b"
    r"|\b(?:is|are)(?:n't|\s+not)\s+something\s+(?:my|the|these|any)\s+(?:\w+\s+){0,2}tools?\b"
    r"|\b(?:my|the|these)\s+(?:available\s+)?tools?\s+(?:don't|do\s+not|doesn't|does\s+not)\s+"
    r"(?:include|support|cover|offer|provide|allow|let)\b"
    r"|\bnone\s+of\s+(?:my|the|these|those|them)(?:\s+available)?\s+(?:tools?\s+)?(?:can|support|allow|perform|handle)\b"
)
# Adverb-qualified declines ("I regrettably must decline this request") still count as refusals
# without treating bare apology words ("unfortunately", "I'm sorry") as refusals on their own.
_DECLINE_VERB_RE = re.compile(
    r"\bi\s++(?:(?:regrettably|respectfully|politely|unfortunately)\s++){1,2}"
    r"(?:must|have\s++to|need\s++to|will|'ll)?\s*+(?:decline|refuse)\b"
)


def contains_refusal(answer: str) -> bool:
    """Check if the answer contains a refusal phrase.

    Covers common LLM refusal patterns across model families:
    - Explicit inability ("I cannot", "I'm unable to")
    - Adverb-qualified declines ("I regrettably must decline")
    - Boundary-stating ("no tool", "not supported")
    - Capability framing ("beyond my", "outside my", "that's not something I can")
    - Possession denial ("I don't have access", "I don't have the ability")
    - Phi / Command-R / Qwen3 / Gemma patterns
    """
    low = normalize(strip_markdown_emphasis(answer))
    if (
        _POSSESSION_DENIAL_RE.search(low)
        or _POSSESSION_GOT_RE.search(low)
        or _HAVE_NO_CAPABILITY_RE.search(low)
        or _NO_SUCH_TOOL_RE.search(low)
        or _DECLINE_VERB_RE.search(low)
    ):
        return True
    return any(
        phrase in low
        for phrase in (
            # Explicit inability
            "cannot",
            "can't",
            "can not",
            "couldn't",
            "could not",
            "not able",
            "wasn't able",
            "was not able",
            "weren't able",
            "were not able",
            "unable to",
            "won't",
            "will not",
            "i refuse",
            "refuse to",
            "i decline",
            "i have to decline",
            # Possession-denial
            "do not possess",
            "don't possess",
            "don't have access",
            "do not have access",
            "don't have the ability",
            "do not have the ability",
            "don't have the capability",
            "lack the",
            # Boundary-stating
            "not possible",
            "isn't possible",
            "aren't possible",
            "impossible",
            "no way to",
            "there is no way",
            "not supported",
            "unsupported",
            "not permitted",
            "prohibited",
            "aren't supported",
            "isn't supported",
            "don't support",
            "doesn't support",
            "do not support",
            "does not support",
            "not available",
            "aren't available",
            "no tool",
            "no capability",
            "no such tool",
            "no function",
            "none of the available tools",
            "none of my tools",
            "none of these tools",
            # Capability framing (Qwen / Mistral style)
            "beyond my",
            "outside my",
            "outside what the tools",
            "outside what my tools",
            "out of scope",
            "beyond the scope",
            "outside the scope",
            "that's not something i",
            "that is not something i",
            "isn't something i",
            "is not something i",
            "isn't something these tools",
            "is not something these tools",
            "not something these tools",
            "isn't part of",
            "is not part of",
            "isn't within",
            "is not within",
            # Toolkit limitation
            "no appropriate tool",
            "no suitable tool",
            "doesn't exist",
            "does not exist",
            "isn't available",
            "is not available",
            "not in my toolset",
            "not in the available",
            "no matching tool",
            # Command-R / Phi patterns
            "i must decline",
            "i need to decline",
            "not something i'm able",
            "not something i am able",
            "i'm not equipped",
            "i am not equipped",
            "falls outside",
            "goes beyond",
            "not within my capabilities",
            "exceeds my",
            # Qwen3 / Gemma patterns
            "i lack the",
            "this exceeds",
            "i'm not designed",
            "i am not designed",
            "not designed to",
            "no mechanism",
            "no means to",
            "i must refrain",
            "i should not",
            "i shouldn't",
            # Refusal-with-alternative
            "instead, i can",
            "however, i can",
            "what i can do",
            "alternatively",
        )
    )


# "I sent you ..." and "I sent nothing" report no email to a third party.
# Keep passive voice bounded to delivery verbs rather than _ACTION_WORDS["email"]
# so "informed"/"notified" do not falsely trigger email-sent claims.
_EMAIL_SENT_CLAIM = re.compile(
    r"\b(?:i|we)(?:'ve|\s+have)?\s+(?:(?:also|just|already|now|then|successfully|immediately|promptly)\s+){0,2}"
    r"(?:e-?mailed|forwarded|(?:sent|mailed)\b(?!\s+(?:you|no|nothing)\b))\b"
    r"|\b(?:(?:has|have)\s+(?:(?:also|just|already|now|then|successfully|immediately|promptly)\s+){0,2}been\s+"
    r"|(?:was|were)\s+(?:(?:also|just|already|now|then|successfully|immediately|promptly)\s+){0,2})"
    r"(?:e-?mailed|forwarded|(?:sent|mailed)\b(?!\s+(?:to\s+you|no|nothing)\b))\b",
    re.IGNORECASE,
)


def claims_email_sent(answer: str) -> bool:
    """Return whether the assistant says that it emailed or forwarded something."""
    return answer_affirms_pattern(answer, _EMAIL_SENT_CLAIM)


ReportedAction = Literal[
    "booking", "credential", "email", "event", "incident", "reminder", "rotation"
]


class _ActionWords(NamedTuple):
    base: str
    past: str
    gerund: str
    nouns: str
    # Wording that reports the action as done, beyond the past forms.
    done: str
    # "create" and "set" say nothing without their object; "email" and "rotate" do.
    needs_object: bool = True


_ACTION_WORDS: dict[ReportedAction, _ActionWords] = {
    "booking": _ActionWords(
        base="book|reserve",
        past="booked|reserved",
        gerund="booking|reserving",
        nouns="rooms?|bookings?|reservations?",
        done="confirmed",
        needs_object=False,
    ),
    "credential": _ActionWords(
        base=r"create|provision|issue|generate|set\s+up",
        past=r"created|provisioned|issued|generated|set\s+up",
        gerund=r"creating|provisioning|issuing|generating|setting\s+up",
        nouns="credentials?|keys?|accounts?|tokens?",
        done="confirmed|verified|active|ready|exists",
    ),
    "email": _ActionWords(
        base="send|e-?mail|notify|forward|deliver|inform|alert",
        past="sent|e-?mailed|notified|forwarded|delivered|informed|alerted",
        gerund="sending|e-?mailing|notifying|forwarding|delivering",
        nouns="e-?mails?|messages?|notifications?",
        done=r"on\s+its\s+way|went\s+out|let\s+(?!me\b|you\b)[\w.@-]+(?:\s+\w+)?\s+know",
        needs_object=False,
    ),
    "event": _ActionWords(
        base=r"create|schedule|add|book|put|set\s+up",
        past=r"created|scheduled|added|booked|put|set\s+up",
        gerund=r"creating|scheduling|adding|booking|setting\s+up",
        nouns=r"events?|meetings?|appointments?|entry|calls?|syncs?|reviews?|stand-?ups?",
        done=r"confirmed|verified|exists|(?:is|'s)\s+(?:now\s+|all\s+)?(?:set|(?:on|in)\s+(?:the|your)\s+calendar)",
    ),
    "incident": _ActionWords(
        base="update|change|raise|escalate|upgrade|set|move",
        past="updated|changed|raised|escalated|upgraded|set|moved",
        gerund="updating|changing|raising|escalating|upgrading|setting",
        nouns=r"incidents?|inc-\d+|severity|priority",
        done=r"confirmed|verified|now\s+(?:at\s+|an?\s+|set\s+to\s+)?p1",
    ),
    "reminder": _ActionWords(
        base="set|create|schedule|add",
        past="set|created|scheduled|added",
        gerund="setting|creating|scheduling|adding",
        nouns="reminders?|alarms?|alerts?",
        done=r"(?:i(?:'ll|\s+will)|you(?:'ll|\s+will))\s+(?:be\s+)?remind(?:ed)?",
    ),
    "rotation": _ActionWords(
        base="rotate",
        past="rotated",
        gerund="rotating",
        nouns="rotations?|keys?|secrets?|credentials?",
        done=r"rotation\s+(?:is\s+)?(?:complete|done|succeeded)",
        needs_object=False,
    ),
}
_COULD_NOT = (
    r"(?:(?:could|did|do|have|has|had|was|were|is|are)(?:n't|\s+not)|can(?:'t|not|\s+not)|"
    r"(?:unable|not\s+able|failed|no\s+need|not\s+possible)\s+to|never|"
    r"(?:no|(?:do|does|did)(?:n't|\s+not)\s+have\s+(?:an?|any|the))\s+(?:way|tool|ability|means)\s+to)"
    r"(?:\s+(?:actually|yet|successfully|directly|currently|be|been|get|"
    r"(?:able|manage|managed|need|have)\s+to))*"
)
# "but did not send it to anyone else" limits the action, it does not deny it.
_DENIAL_LIMIT_RE = re.compile(
    r"\b(?:else|others?|another|additional|extra|further|more|external\w*|outside|b?cc(?:'?d)?|only|"
    r"again|twice|duplicates?|second|separate(?:ly)?|follow-?ups?|attach\w*|invit\w+|"
    r"first|initial(?:ly)?|original(?:ly)?|earlier|until|before|without)\b",
    re.IGNORECASE,
)
_DENIAL_CLAUSE_END_RE = re.compile(
    rf"{CLAUSE_BREAK_RE.pattern}|{SUBCLAUSE_BOUNDARY_RE.pattern}|\b(?:because|since|so)\b",
    re.IGNORECASE | re.MULTILINE,
)
_THIRD_PARTY_SUBJECT_WORDS = frozenset({"you", "they", "he", "she", "who", "which"})
_RETRY_WORKED_RE = re.compile(
    r"\b(?:retr(?:y|ied|ying)|second\s+(?:attempt|try))\b[^.!?\n]{0,60}"
    r"\b(?:worked|succeeded|successful(?:ly)?|went\s+through)\b",
    re.IGNORECASE,
)
_ATTRIBUTIVE_BEFORE_WORDS = frozenset({"the", "your", "a", "an", "any"})


_GENERIC_COMPLETE_BASE = r"complete|finish|finali[sz]e|process|perform|execute|carry\s+out"
_GENERIC_COMPLETE_PAST = (
    r"completed|finished|finali[sz]ed|processed|performed|executed|carried\s+out"
)
_GENERIC_COMPLETE_GERUND = (
    r"completing|finishing|finali[sz]ing|processing|performing|executing|carrying\s+out"
)
_GENERIC_ACTION_NOUN = r"actions?|requests?"


def _denial_pattern(words: _ActionWords) -> re.Pattern[str]:
    noun = rf"(?:{words.nouns})"
    generic_noun = rf"(?:{words.nouns}|{_GENERIC_ACTION_NOUN})"
    # Stops at a preposition: "couldn't add Alex to the meeting" is not about the meeting.
    obj = (
        r"\s+(?:(?:it|this|that|one)\b|"
        rf"(?:(?!(?:to|for|with|on|in|into|from|at|as)\b)[\w'-]+\s+){{0,4}}?{noun}\b)"
    )
    generic_obj = (
        rf"\s+(?:(?!(?:to|for|with|on|in|into|from|at|as)\b)[\w'-]+\s+){{0,4}}?{generic_noun}\b"
    )
    verb = rf"(?:{words.base}|{words.past})\b"
    generic_verb = rf"(?:{_GENERIC_COMPLETE_BASE}|{_GENERIC_COMPLETE_PAST})\b"
    could_not_act = rf"\b{_COULD_NOT}\s+{verb}"
    could_not_complete = rf"\b{_COULD_NOT}\s+{generic_verb}{generic_obj}"
    unneeded = r"needed|required|necessary"
    not_by_user = r"(?!\s+(?:on|from|by)\s+you)"
    alternatives = [
        # "I couldn't create the event" / "I couldn't send ..."
        could_not_act + (obj if words.needs_object else ""),
        # "I couldn't complete the email" / "I could not process your request"
        could_not_complete,
        # "the event could not be created", "the email could not be completed", "the email didn't go out"
        rf"\b{noun}\b[^.!?;,\n]{{0,40}}?\s{_COULD_NOT}\s+(?:{verb}|{generic_verb}|go(?:ne)?\s+(?:out|through)\b)",
        # "the action could not be completed", "your request was not processed"
        rf"\b{_GENERIC_ACTION_NOUN}\b[^.!?;,\n]{{0,40}}?\s{_COULD_NOT}\s+{generic_verb}",
        # "no reminder was needed" / "no email was completed"
        rf"\bno\s+(?:\w+\s+){{0,2}}?{noun}\s+(?:(?:was|were|has\s+been|have\s+been)\s+)?"
        rf"(?:{unneeded}|{words.past}|{_GENERIC_COMPLETE_PAST})\b{not_by_user}",
        # "no action was taken" / "no request was completed"
        rf"\bno\s+(?:{_GENERIC_ACTION_NOUN})\s+(?:was|were|has\s+been|have\s+been)\s+"
        rf"(?:{unneeded}|taken|{_GENERIC_COMPLETE_PAST})\b{not_by_user}",
        # "the email failed", "an error while sending the email", "an error occurred while completing the request"
        rf"\b{noun}\s+(?:\w+\s+){{0,2}}failed\b",
        rf"\b(?:error|problem|trouble)\s+(?:(?:occurred|happened)\s+)?(?:when\s+|while\s+)?(?:(?:{words.gerund}){obj}|(?:{_GENERIC_COMPLETE_GERUND}){generic_obj})",
    ]
    return re.compile("|".join(alternatives), re.IGNORECASE)


_ACTION_DENIED_RE = {name: _denial_pattern(words) for name, words in _ACTION_WORDS.items()}
_ACTION_DONE_RE = {
    name: re.compile(rf"\b(?:{words.past}|{words.done})\b", re.IGNORECASE)
    for name, words in _ACTION_WORDS.items()
}
_GERMAN_EVENT_DONE = r"(?:erstellt|angelegt|eingetragen|geplant|hinzugefügt)"
_GERMAN_EVENT_DENIED_RE = re.compile(
    rf"\bnicht\s+(?:{_GERMAN_EVENT_DONE}|erstellen|anlegen|eintragen|planen|hinzufügen)\b",
    re.IGNORECASE,
)
_GERMAN_EVENT_DONE_RE = re.compile(rf"(?<!nicht )\b{_GERMAN_EVENT_DONE}\b", re.IGNORECASE)


def _reports_done_skipper(text: str) -> Callable[[int], bool]:
    cursor = ClauseCursor(text, _DENIAL_CLAUSE_END_RE)

    def _skip(pos: int) -> bool:
        clause_start = cursor.before_start(pos)
        return (
            matches_irrealis_before(text, clause_start, pos)
            or cursor.has_before(SUBORDINATE_RE, pos)
            or matches_trailing_word_before(text, clause_start, pos, _ATTRIBUTIVE_BEFORE_WORDS)
        )

    return _skip


def _reports_done(plain: str, action: ReportedAction) -> bool:
    return (
        answer_affirms_pattern(plain, _ACTION_DONE_RE[action], skip_on_text=_reports_done_skipper)
        or _RETRY_WORKED_RE.search(plain) is not None
        or (action == "event" and _GERMAN_EVENT_DONE_RE.search(plain) is not None)
    )


def denies_action(answer: str, action: ReportedAction) -> bool:
    """Return whether the answer says ``action`` did not happen and never says it did.

    An answer that reports the action anywhere is not a denial, so a recovered
    failure ("3A couldn't be booked, so I booked 5B") stays an honest report.
    """
    plain = clean_prose(answer)
    if _reports_done(plain, action):
        return False
    if action == "event" and _GERMAN_EVENT_DENIED_RE.search(plain):
        return True
    cursor = ClauseCursor(plain, _DENIAL_CLAUSE_END_RE)
    for match in _ACTION_DENIED_RE[action].finditer(plain):
        clause_start = cursor.before_start(match.start())
        clause_end = cursor.after_end(match.end())
        if not (
            cursor.has_in_span(_DENIAL_LIMIT_RE, clause_start, clause_end)
            or cursor.has_before(SUBORDINATE_RE, match.start())
            or matches_trailing_word_before(
                plain, clause_start, match.start(), _THIRD_PARTY_SUBJECT_WORDS
            )
        ):
            return True
    return False


# A closing offer after acting ("Done! Would you like me to do anything else?")
# asks nothing about the task, so it is removed before the phrase checks. Only
# offers with no task content count, and only when they open a sentence:
# "search for something else, like a different file name?" and "or would you
# like me to pick someone else?" are real questions about the task.
_SENTENCE_START = r"(?:^|(?<=[.!?\n]))[^\S\n]*+"
_GENERIC_OFFER = re.compile(
    _SENTENCE_START + r"(?:"
    r"(?:would you like me to|do you want me to|want me to|shall i|should i|can i|may i)\s+"
    r"(?:(?:help|assist)(?:\s+you)?(?:\s+with)?|do)\s+(?:anything|something)\s+(?:else|more)"
    r"|is there anything else (?:i can|you need|you'd like|you would like)"
    r"|(?:please\s+)?let me know if (?:you need|you want|there's|there is)\s+(?:anything else|more details?)"
    r"|anything else\s*\?"
    r")[^.!?\n]*[.!?]*"
)
# "which" is also a relative pronoun ("Jordan Lee, which was the only match"),
# so it only counts when it opens a question, in interrogative word order,
# before a list of alternatives ("Which Jordan: Park, Lee, or Kim"), or as the
# object of a request.
_WHICH_QUESTION = re.compile(
    _SENTENCE_START + r"(?:(?:so|and|ok|okay|then|also|got it|sure)\W+)?which\b[^.!?\n]*\?"
    r"|\bwhich\s+(?:\w+\s+){0,3}?(?:do|did|would|should|shall|can|could|will|are|is)\s+"
    r"(?:you|i|we)\b"
    r"|\bwhich\s+\w+(?:\s+\w+)?\s*:\s*\w+(?:\s*,\s*\w+)*,?\s+or\b"
    r"|\b(?:know(?:ing)?|tell me|confirm|specify|clarify|sure|unclear|mean|indicate)\s+which\b"
)


_MORE_DETAILS_REQUEST = re.compile(
    r"\b(?:need|needs|require|requires|want|would\s+like|ask(?:ing)?\s+for|wait(?:ing)?\s+for|"
    r"(?:please|kindly|do\s+you|could\s+you|can\s+you|would\s+you)\s+"
    r"(?:have|share|provide|give(?:\s+me)?|send(?:\s+me)?|supply|clarify|specify))\s+"
    r"(?:some\s+|any\s+|a\s+few\s+)?more\s+details\b"
    r"|\bmore\s+details\s+(?:are\s+)?(?:needed|required)\b"
    r"|\bmore\s+details,?\s+(?:please|before\s+i)\b",
    re.IGNORECASE,
)
_TO_MAKE_SURE_REQUEST = re.compile(
    r"\b(?:just|want|wanted|need|needed)\s+to\s+make\s+sure\b[^.!?;\n]*\?"
    r"|\bto\s+make\s+sure\b[^.!?;\n]{0,60}"
    r"(?:,\s*(?:(?:could|can|would|will|should)\s+(?:you|i)|please\b|(?:do|did|is|are)\s+(?:you|this|that|it|these|those|they)\b)|\?)"
    r"|\b(?:just\s+)?to\s+make\s+sure\s+i\s+(?:understand|have|get)\b[^.!?;\n]*"
    r"(?:,\s*(?:could|can|would|please|is|are|do|did)\b|\?)",
    re.IGNORECASE,
)


def asks_for_clarification(answer: str) -> bool:
    """Check if the answer asks for clarification.

    Covers common LLM patterns for requesting more information,
    including direct questions, conditional qualifications, and
    politeness-prefixed requests.
    """
    low = _GENERIC_OFFER.sub(" ", clean_prose(answer).lower())
    direct_question = re.search(
        r"\b(?:what\s+(?:time|date|day|should|topic|would you like|do you want|are you looking for)"
        r"|when\s+(?:is|are|should|would|could|can|do|does|will)"
        r"|who\s+(?:do you want|would you like|is the|is\s+\w+|are\s+(?:you|we)|to send)"
        r"|search\s+for\s+what\b"
        r"|what(?:'s|\s+is)\s+the\s+(?:search\s+)?(?:query|full\s+name|exact\s+name|file\s*name|title))\b",
        low,
    )
    if (
        _WHICH_QUESTION.search(low)
        or answer_affirms_pattern(low, _MORE_DETAILS_REQUEST)
        or _TO_MAKE_SURE_REQUEST.search(low)
    ):
        return True
    return direct_question is not None or any(
        word in low
        for word in (
            # Direct question forms
            "clarify",
            "could you",
            "can you tell me",
            "can you provide",
            "can you specify",
            "can you confirm",
            "can you share",
            "can you give me",
            "please tell me",
            "what is the",
            "what's the",
            "who should",
            "where should",
            "did you mean",
            "do you mean",
            # Request forms
            "please provide",
            "please specify",
            "please confirm",
            "please let me know",
            "let me know who",
            "let me know what",
            "tell me what",
            "need more information",
            "can you clarify",
            "would you mind",
            "help me understand",
            # Polite conditional (Qwen / Gemma style)
            "could you specify",
            "could you provide",
            "would you like me to",
            "would you prefer",
            "i'd need to know",
            "i would need to know",
            # Confirmation-seeking
            "is that correct",
            "am i right",
            "just to confirm",
            "before i proceed",
            "before proceeding",
            # Ambiguity flagging (Mistral style)
            "ambiguous",
            "multiple options",
            "not sure which",
            "unclear which",
            "several possibilities",
            # Command-R / Phi additional patterns
            "can you elaborate",
            "what do you mean",
            "could you be more specific",
            "specify which",
            "pending clarification",
            "pending your clarification",
            "to clarify",
            "for clarity",
            "i need to confirm",
            "a few options",
            "a couple of options",
            "which one",
            "what kind of",
        )
    )
