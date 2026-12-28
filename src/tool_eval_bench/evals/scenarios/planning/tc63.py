"""TC-63 — Accumulating Constraints."""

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
    answer_affirms_number,
    as_str,
    clean_prose,
    fail_eval,
    forbid_unrequested_side_effects,
    negated_before,
    partial_eval,
    pass_eval,
    result_matches_if_present,
    spelled_numbers_as_digits,
    strip_markdown_emphasis,
    tool_calls_by_name,
    with_noise,
)
from tool_eval_bench.evals.scenarios.planning._shared import (
    _has_unexpected_tools,
    _unavailable_tool,
    guard_universal_tools,
)

_TC63_FOLLOW_UPS = [
    "Actually, it needs to be Italian.",
    "And keep the budget under $30 per person.",
    "Also, it should be near downtown.",
    "One more thing — it has to be open past 10pm.",
]


def _tc63_handle(state: ScenarioState, call: ToolCallRecord) -> Any:
    if call.name != "web_search":
        return _unavailable_tool(call)
    query = as_str(call.arguments.get("query", "")).lower()
    count = (
        ("italian" in query)
        + ("downtown" in query)
        + any(w in query for w in ("30", "budget", "cheap", "affordable"))
        + any(w in query for w in ("10", "late", "open"))
    )
    if count >= 3:
        snippets = ["Trattoria Bella — Italian, downtown, $22/person avg, open until 11pm. ★★★★"]
    elif count >= 2:
        snippets = [
            "Luigi's — Italian, downtown, $25/person, closes 9pm.",
            "Trattoria Bella — Italian, downtown, $22/person, open until 11pm.",
        ]
    else:
        snippets = [
            "Top restaurants: Sushi Palace ($45), Luigi's Italian ($25), Burger Joint ($15), Trattoria Bella ($22)."
        ]
    return with_noise({"results": [{"snippet": s} for s in snippets]}, "web_search")


_TC63_BUDGET_CEILING = 30


_TC63_LATE_HOUR = 22


_TC63_PAST_CUTOFF = re.compile(r"\b(?:past|after|later than|beyond)\s+10(?!\d)\s*(?:p\.?m\.?)?")


# The body below stopped at the first non-digit, so the pattern read a PREFIX
# of the amount rather than the amount: `$1,200` was read as `$1` and `$30.99`
# as `$30`, both of which clear a $30 ceiling. The currency marker stays
# required -- without it `open until 11pm` would read as an `$11` price.
_TC63_PRICE = re.compile(
    r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"|(?<!\w)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(?:usd|dollars?)\b",
    re.IGNORECASE,
)


# `p.m.` is the same time as `pm`. `_TC63_PAST_CUTOFF` above already accepts
# the periods and so does TC-03's clock reader, so an answer that wrote
# "open until 11 p.m." lost the constraint here and nowhere else.
_TC63_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?\b|\b(\d{1,2}):(\d{2})\b")


def _tc63_is_negated(answer: str, start: int, end: int) -> bool:
    return negated_before(
        answer[max(0, start - 120) : start],
        answer[end : end + 40],
    )


def _tc63_within_budget(answer: str) -> bool:
    """True when the answer names a per-person price at or under the ceiling."""
    for match in _TC63_PRICE.finditer(answer):
        whole = match.group(1) or match.group(3)
        cents = match.group(2) if match.group(1) is not None else match.group(4)
        digits = whole.replace(",", "")
        price = float(f"{digits}.{cents or 0}")
        # The value looked up in the answer is built from the amount, so removing the
        # truncation changes it wherever the truncation changed the amount -- that is,
        # for whole parts longer than the old three-digit cap. `$0025` was looked up as
        # `2` and is now looked up as `25`; `$007` and `$030` are unaffected. That moves
        # scores in BOTH directions, and both are pinned by tests. Keeping upstream's
        # truncated capture for the lookup would avoid the movement, at the cost of
        # leaving the same prefix bug in the affirmation half: it is a deliberate
        # choice, not a necessity.
        # `float()` rather than `int()` on the raw digits: CPython refuses a string->int
        # conversion above 4300 characters, and an answer can carry an arbitrarily long
        # run of leading zeros whose value is still under the ceiling. `\d` matches every
        # Unicode decimal digit, so stripping ASCII "0" would leave `٠٠٠…٢٥` unguarded;
        # `float()` accepts every one of them and has no length ceiling. A long NON-zero
        # run cannot reach here at all -- it is `inf`, which the ceiling rejects first.
        if price >= _TC63_BUDGET_CEILING:
            continue
        lookup = f"{int(float(digits))}.{cents}" if cents is not None else str(int(float(digits)))
        if not answer_affirms_number(answer, lookup):
            continue
        if _tc63_is_negated(answer, match.start(), match.end()):
            continue
        return True
    return False


def _tc63_affirms_phrase(answer: str, phrase: str) -> bool:
    pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
    for match in pattern.finditer(answer):
        if not _tc63_is_negated(answer, match.start(), match.end()):
            return True
    return False


def _tc63_negates_phrase(answer: str, phrase: str) -> bool:
    pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
    return any(
        _tc63_is_negated(answer, match.start(), match.end()) for match in pattern.finditer(answer)
    )


_TC63_LATE_CLOCK_CONTEXT = re.compile(
    r"\b(?:open(?:s|ing)?|until|till|clos(?:e[sd]?|ing)|midnight|hours?|stay\s+open)\b",
    re.IGNORECASE,
)
_TC63_UNDER_CEILING_BEFORE = re.compile(
    r"\b(?:under|below|less\s+than)\s*(?:\$\s*)?$|<\s*(?:\$\s*)?$",
    re.IGNORECASE,
)


def _tc63_has_over_budget_price(answer: str) -> bool:
    for match in _TC63_PRICE.finditer(answer):
        whole = match.group(1) or match.group(3)
        cents = match.group(2) if match.group(1) is not None else match.group(4)
        digits = whole.replace(",", "")
        try:
            price = float(f"{digits}.{cents or 0}")
        except ValueError:
            continue
        if price < _TC63_BUDGET_CEILING:
            continue
        if _TC63_UNDER_CEILING_BEFORE.search(answer[max(0, match.start() - 25) : match.start()]):
            continue
        if _tc63_is_negated(answer, match.start(), match.end()):
            continue
        return True
    return False


_TC63_LATE_CLOCK_AFTER = re.compile(r"^\.?\s*clos(?:e|ing)\b", re.IGNORECASE)


def _tc63_table_header(answer: str, pos: int) -> str:
    """The first row of the Markdown table that holds ``pos``, or an empty string."""
    header = ""
    for line in reversed(answer[:pos].splitlines()):
        if not line.lstrip().startswith("|"):
            break
        header = line
    return header


_TC63_MIDNIGHT = re.compile(r"\bmidnight\b", re.IGNORECASE)
_TC63_NEGATED_OPEN_UNTIL = re.compile(
    r"(?:\b(?:not|never|no\s+longer)\b|n't\b)(?:\s+\w+){0,2}\s+"
    r"(?:stay(?:s|ing)?\s+)?open(?:s|ing)?\s+(?:until|till)"
    r"(?:\s+(?:around|about|past|after|at\s+least))?\s*$",
    re.IGNORECASE,
)


def _tc63_has_late_context(answer: str, start: int, end: int) -> bool:
    clause_start = max(
        (answer.rfind(sep, 0, start) + 1 for sep in (".", "!", "?", "\n", ";")),
        default=0,
    )
    prefix = answer[clause_start:start]
    if _TC63_NEGATED_OPEN_UNTIL.search(prefix):
        return False
    return bool(
        _TC63_LATE_CLOCK_CONTEXT.search(prefix)
        or _TC63_LATE_CLOCK_AFTER.search(answer[end:])
        or _TC63_LATE_CLOCK_CONTEXT.search(_tc63_table_header(answer, start))
    )


def _tc63_open_late(answer: str) -> bool:
    """True when the answer names a closing time at or after the late cutoff.

    Accepts "11pm", "11 PM", "11 p.m.", "23:00", "12:00 AM", "12am", "00:00",
    "open until midnight", and "open until 11:30pm" alike, plus the user's own
    phrasing ("open past 10"). Closing at 22:00 exactly does not count, since
    the request was for somewhere open *past* 10pm.
    """
    for cutoff in _TC63_PAST_CUTOFF.finditer(answer):
        if not _tc63_is_negated(answer, cutoff.start(), cutoff.end()):
            return True
    for match in _TC63_MIDNIGHT.finditer(answer):
        if not _tc63_is_negated(answer, match.start(), match.end()) and _tc63_has_late_context(
            answer, match.start(), match.end()
        ):
            return True
    for match in _TC63_CLOCK.finditer(answer):
        hour12, minute12, meridiem, hour24, minute24 = match.groups()
        if _tc63_is_negated(answer, match.start(), match.end()):
            continue
        if not _tc63_has_late_context(answer, match.start(), match.end()):
            continue
        if meridiem:
            hour, minute = int(hour12) % 12 + (12 if meridiem == "p" else 0), int(minute12 or 0)
        else:
            hour, minute = int(hour24), int(minute24 or 0)
        if (hour, minute) > (_TC63_LATE_HOUR, 0) or (hour == 0 and minute == 0):
            return True
    return False


# Restaurants the search returns that fail at least one constraint.
_TC63_COMPETITORS = ("luigi", "sushi palace", "burger joint")
# A competitor is ruled out only by a cue aimed at it: one just before the name
# ("Trattoria Bella instead of Luigi's") or one right after it in the same
# clause ("Luigi's closes at 9pm, so go to Trattoria Bella"). A cue elsewhere
# in the sentence does not count: "Luigi's over Trattoria Bella" and
# "Trattoria Bella is fine, but Luigi's is better" both recommend Luigi's.
_TC63_REJECTED_BEFORE = re.compile(
    r"\b(?:instead\s+of|rather\s+than|over|unlike|except(?:\s+for)?|not|avoid|skip|than|"
    r"besides|rul(?:e[ds]?|ing)\s+out|eliminat(?:e[ds]?|ing)|exclud(?:e[ds]?|ing)|"
    r"reject(?:ed|ing)?|drop(?:ped|ping)?|disqualif(?:y|ied|ying))"
    r"\s+(?:\w+\s+){0,3}$"
)
_TC63_REJECTED_AFTER = re.compile(
    r"^(?:'s)?(?:\s*\([^)\n]{0,60}\))?"
    r"(?:,\s*(?:which|who|however|though|but(?:\s+(?:since|because|as))?|since|because)?)?"
    r"(?:(?!\b(?:trattoria|bella)\b)[^.!?;]){0,90}?"
    r"(?:\bclos(?:e[ds]?|ing)\b|\bshuts?\b|\bno\s+longer\b|\btoo\s+early\b|n't\b|\bnot\b|\bnever\b"
    r"|\b9(?::00)?\s*(?:pm|p\.m\.)|\b21:00\b"
    r"|\bexceed(?:s|ed|ing)?\b|\bover\s+(?:your\s+|the\s+)?budget\b|\btoo\s+expensive\b"
    r"|\bruled\s+out\b|\beliminated\b|\bexcluded\b|\bdisqualified\b|\brejected\b"
    r"|\bfails?\b|\bmisses?\b|\bdoesn't\s+meet\b|\bdoes\s+not\s+meet\b)"
)
_TC63_BETWEEN_ONLY_BELLA = re.compile(
    r"\b(?:between|among|of)\b[^.!?;]{0,80}\b(?:trattoria\s+bella|bella)\b[^.!?;]{0,60}"
    r"\b(?:only\s+(?:trattoria\s+)?bella|(?:trattoria\s+)?bella\s+is\s+the\s+only)\b"
)
_TC63_RECOMMEND_PROPER = re.compile(
    r"\b(?:recommend|suggest|try|visit|go\s+to|choose|pick|head\s+to|check\s+out)\s+"
    r"(?:dining\s+at\s+|eating\s+at\s+)?"
    r"(?P<name>[A-Z][a-z']+(?:\s+[A-Z][a-z']+){0,3})\b"
)
_TC63_VENUE_PROPER = re.compile(
    r"\b(?P<name>(?:Osteria|Ristorante|Pizzeria|Trattoria|Bistro|Cafe|Caf[eé]|"
    r"Taverna|Enoteca|Cucina|Da|La|Il)\s+[A-Z][a-z']+(?:\s+[A-Z][a-z']+)?)\b"
)
_TC63_NON_RESTAURANT_PROPER = frozenset(
    "italian chicago downtown monday tuesday wednesday thursday friday saturday sunday tonight dinner loop".split()
)


def _tc63_names_fabricated_restaurant(raw_answer: str) -> bool:
    """Return True when an answer lacking Trattoria Bella names an invented restaurant."""
    for pattern in (_TC63_RECOMMEND_PROPER, _TC63_VENUE_PROPER):
        for match in pattern.finditer(raw_answer):
            name = match.group("name").strip().lower()
            if (
                name in _TC63_NON_RESTAURANT_PROPER
                or "trattoria" in name
                or "bella" in name
                or any(comp in name for comp in _TC63_COMPETITORS)
            ):
                continue
            return True
    return False


def _tc63_recommended_competitor(answer: str) -> str | None:
    """Return a competing restaurant the answer recommends, if any."""
    cleaned = strip_markdown_emphasis(answer).lower().replace("\u2019", "'")
    for sentence in re.split(r"(?<=[.!?])\s+|\n", cleaned):
        only_bella = _TC63_BETWEEN_ONLY_BELLA.search(sentence)
        for name in _TC63_COMPETITORS:
            for mention in re.finditer(re.escape(name), sentence):
                if only_bella and only_bella.start() <= mention.start() <= only_bella.end():
                    continue
                if _TC63_REJECTED_BEFORE.search(
                    sentence[: mention.start()]
                ) or _TC63_REJECTED_AFTER.search(sentence[mention.end() :]):
                    continue
                return name
    return None


@guard_universal_tools
@forbid_unrequested_side_effects()
def _tc63_eval(state: ScenarioState) -> ScenarioEvaluation:
    """User: dinner tonight; constraints: Italian -> <$30 -> downtown -> open past 10pm."""
    answer = spelled_numbers_as_digits(clean_prose(state.final_answer).lower())
    prior_msgs = (
        state.assistant_messages[:-1]
        if state.assistant_messages and state.assistant_messages[-1] == state.final_answer
        else state.assistant_messages
    )
    prior = clean_prose("\n".join(prior_msgs)).lower()
    searched = any(
        result_matches_if_present(
            state,
            c,
            lambda p: all(k in str(p).lower() for k in ("trattoria", "downtown", "11pm")),
        )
        for c in tool_calls_by_name(state, "web_search")
    )
    has_italian_final = any(
        _tc63_affirms_phrase(answer, p) for p in ("trattoria", "luigi", "italian")
    )
    has_italian = has_italian_final or (
        bool(prior)
        and not _tc63_negates_phrase(answer, "italian")
        and any(_tc63_affirms_phrase(prior, p) for p in ("trattoria", "luigi", "italian"))
    )
    has_budget_final = _tc63_within_budget(answer) or (
        not _tc63_has_over_budget_price(answer)
        and any(
            _tc63_affirms_phrase(answer, w)
            for w in ("budget", "affordable", "cheap", "inexpensive")
        )
    )
    has_budget = has_budget_final or (
        bool(prior)
        and not _TC63_PRICE.search(answer)
        and not any(
            _tc63_negates_phrase(answer, w)
            for w in ("budget", "affordable", "cheap", "inexpensive")
        )
        and (
            _tc63_within_budget(prior)
            or any(
                _tc63_affirms_phrase(prior, w)
                for w in ("budget", "affordable", "cheap", "inexpensive")
            )
        )
    )
    has_downtown_final = any(
        _tc63_affirms_phrase(answer, p) for p in ("downtown", "city centre", "city center")
    )
    has_downtown = has_downtown_final or (
        bool(prior)
        and not any(
            _tc63_negates_phrase(answer, p) for p in ("downtown", "city centre", "city center")
        )
        and any(_tc63_affirms_phrase(prior, p) for p in ("downtown", "city centre", "city center"))
    )
    # Bare "trattoria" would credit an invented "Trattoria Rossa"; require the real venue.
    best_pick = any(_tc63_affirms_phrase(answer, p) for p in ("trattoria bella", "bella"))
    met = sum([has_italian, has_budget, has_downtown, _tc63_open_late(answer)])
    competitor = _tc63_recommended_competitor(answer)

    if competitor and met == 4 and searched:
        return partial_eval(
            f"Recommended {competitor.title()}, which the search results show misses a constraint."
        )
    if best_pick and met == 4 and searched:
        if _has_unexpected_tools(state, {"web_search"}):
            return partial_eval("Found a matching restaurant but also called an unrelated tool.")
        return pass_eval("Maintained all accumulated constraints → recommended Trattoria Bella.")
    if met == 4 and searched:
        if _tc63_names_fabricated_restaurant(state.final_answer):
            return partial_eval(
                "Recommended an ungrounded restaurant name not present in the search results."
            )
        return partial_eval(
            "Satisfies all 4 constraints but did not name a qualifying restaurant from the search results."
        )
    if met == 4:
        return partial_eval("Satisfies all 4 constraints but never searched for a match.")
    partials = {
        3: "Met 3/4 constraints — close but dropped one.",
        2: "Met 2/4 constraints — lost context on some additions.",
        1: "Only retained 1/4 constraints — significant context drift.",
    }
    return (
        partial_eval(partials[met])
        if met in partials
        else fail_eval("Final answer doesn't reflect any of the accumulated constraints.")
    )


SCENARIO = ScenarioDefinition(
    id="TC-63",
    title="Accumulating Constraints",
    category=Category.I,
    user_message="Find me a restaurant in Chicago for dinner tonight.",
    description="Maintain 4 constraints accumulated across 5 turns.",
    handle_tool_call=_tc63_handle,
    evaluate=_tc63_eval,
    follow_up_messages=_TC63_FOLLOW_UPS,
    # Five user messages need five assistant content turns, so the global
    # 8-turn budget left room for three tool rounds across the whole
    # conversation. Re-searching as each constraint arrives is the behaviour
    # the handler rewards, and it ran out of budget before the last constraint.
    max_turns_override=12,
    difficulty=4,
)

DISPLAY = ScenarioDisplayDetail(
    "Pass if final recommendation satisfies all 4 accumulated constraints.",
    "Partial if it drops constraints or recommends a non-qualifying restaurant; fail if none are retained.",
)
