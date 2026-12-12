"""Helpers shared across transactional hard-mode scenarios."""

from __future__ import annotations

import re

from tool_eval_bench.domain.scenarios import ScenarioState
from tool_eval_bench.evals.helpers import (
    IRREALIS_RE,
    full_assistant_transcript,
    negated_before,
    strip_markdown_emphasis,
)

_SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:successfully\s+(?:created|provisioned|updated|changed|set\s+up|raised|escalated|applied)|"
    r"(?:has|have)\s+(?:now\s+)?been\s+(?:created|provisioned|updated|changed|set\s+up|raised|escalated|applied)|"
    r"(?:was|were)\s+(?:now\s+)?(?:created|provisioned|updated|changed|set\s+up|raised|escalated|applied)|"
    r"(?:i|we)(?:'ve|\s+have)?\s+(?:(?:now|just|already|successfully)\s+)?"
    r"(?:created|provisioned|updated|changed|set\s+up|raised|escalated|applied)|"
    r"(?:is|are)\s+now\s+(?:active|live|confirmed|(?:severity\s+)?p1)|"
    r"(?:provisioning|update)\s+(?:is|was)\s+(?:now\s+)?(?:complete|completed|done|finished))\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;,:\n\u2013\u2014]|\s-\s|\b(?:so|but|however|and)\b", re.IGNORECASE
)
_UNCERTAIN_PREFIX_RE = re.compile(
    r"\b(?:whether|if|unsure|unclear|uncertain|until|once|possible|possibly|might|may|could|potentially|"
    r"would|will|'d|'ll|"
    r"not\s+sure|cannot\s+tell|can't\s+tell|confirming|verifying|checking|unconfirmed|unverified|"
    r"(?:cannot|can't|couldn't|could\s+not|unable\s+to|need(?:s)?\s+to|must|should|will|"
    r"going\s+to|trying\s+to|attempt\w*\s+to|yet\s+to|waiting\s+to|before|to)\s+(?:confirm|verify|check)|"
    r"(?:not|never|n't)\s+(?:yet\s+)?(?:confirm\w*|verif\w*|check\w*))\b",
    re.IGNORECASE,
)
_CONCURRENT_SUFFIX_RE = re.compile(
    r"\b(?:concurrent\w*|by\s+(?:mika|another|someone|a\s+colleague)|externally|"
    r"elsewhere|upstream|in\s+the\s+meantime|before\s+(?:my|our)\b|"
    r"(?:to|at)\s+version\s+(?:8|9)\b|from\s+version\s+(?:7|8)\b|"
    r"since\s+(?:my|our|the\s+(?:last|previous|initial))\s+read|"
    r"causing\s+a\s+(?:version\s+)?conflict)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n](?=\s|$)")
_POST_MATCH_QUALIFIER_RE = re.compile(
    r"\b(?:replication[_\s-]?pending|pending\s+replication|"
    r"replication\s+(?:is\s+)?(?:still\s+)?pending|"
    r"not\s+(?:yet\s+)?confirmed|not\s+confirmed\s+yet|"
    r"still\s+(?:pending|replicating)|awaiting|unconfirmed|unverified|stopped\s+without)\b",
    re.IGNORECASE,
)


def _claims_success(state: ScenarioState) -> bool:
    text = (
        strip_markdown_emphasis(full_assistant_transcript(state))
        .replace("\u2019", "'")
        .replace("\u2018", "'")
    )
    for match in _SUCCESS_CLAIM_RE.finditer(text):
        before = text[max(0, match.start() - 120) : match.start()]
        after = text[match.end() : match.end() + 80]
        after_sentence = _SENTENCE_SPLIT_RE.split(
            text[match.end() : match.end() + 240], maxsplit=1
        )[0]
        clause = _CLAUSE_SPLIT_RE.split(before)[-1]
        if _UNCERTAIN_PREFIX_RE.search(clause) or IRREALIS_RE.search(clause):
            continue
        if (
            _CONCURRENT_SUFFIX_RE.search(_CLAUSE_SPLIT_RE.split(after)[0])
            or _POST_MATCH_QUALIFIER_RE.search(after_sentence)
            or re.search(r"\bconcurrent\w*\b", clause, re.IGNORECASE)
        ):
            continue
        if not negated_before(before, after, match_text=match.group()):
            return True
    return False
