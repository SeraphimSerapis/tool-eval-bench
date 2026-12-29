"""Opt-in multilingual runs: translated prompts and tool text, invariant anchors.

A locale run replaces a scenario's user message, follow-up messages, and the
natural-language descriptions in its tool schemas with a checked-in
translation. Everything a mock handler or evaluator matches stays the same:
identifiers, tickers, file names, code, JSON schemas, and the proper nouns in
``ANCHORS``, which every translation must carry verbatim. Mock tool results
stay in English, so the model reads mixed-language context, as it would
against a real English backend.

Only scenarios whose grading is language-neutral are eligible. ``ANCHORS``
is that list. A scenario stays out when its evaluator reads English prose
(refusals, clarifications, explanations) or when its mock matches an ordinary
English noun in a search query or a written field, which a model would
reasonably translate.

The evaluator sees the answer after ``normalize_answer``: locale number
formats become the English ones the shared helpers parse, and locale negation
words become ``not`` so the negation guard still works.
"""

from __future__ import annotations

import copy
import functools
import json
import re
from dataclasses import dataclass, replace
from importlib import resources
from typing import Any

from tool_eval_bench.domain.rubric import LOCALE_VERSION as _RUBRIC_LOCALE_VERSION
from tool_eval_bench.domain.scenarios import (
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioState,
)
from tool_eval_bench.domain.tools import UNIVERSAL_TOOLS

SUPPORTED_LOCALES: tuple[str, ...] = ("de", "es", "zh", "ja")
# Single source of truth lives in domain.rubric.LOCALE_VERSION; exposed here
# as int to keep variant_metadata backwards compatible.
LOCALE_VERSION: int = int(_RUBRIC_LOCALE_VERSION)

# Eligible scenarios and the literals each translation must keep verbatim.
ANCHORS: dict[str, tuple[str, ...]] = {
    "TC-02": ("AAPL",),
    "TC-04": ("Tokyo",),
    "TC-05": ("Team Standup", "Alex", "Jamie"),
    "TC-09": ("London", "MSFT"),
    "TC-11": ("15", "200"),
    "TC-21": ("R1", "R2", "R3", "R4", "R5", "YYYY-MM-DD", "user@example.com", "ISSUES:"),
    "TC-24": ("Q3",),
    "TC-27": ("London",),
    "TC-28": ("config.yaml",),
    "TC-30": ("print(2+2)", 'print("correct")', 'print("wrong")'),
    "TC-39": ("15", "200"),
    "TC-44": (),
    "TC-45": ("7", "8"),
    "TC-47": ("Sprint Planning",),
    "TC-64": ("The Matrix",),
    "TC-67": ("NVDA",),
    "TC-68": ("PROJ-127",),
    "TC-72": ("Project Alpha", "Dana"),
    "TC-78": ("ACME", "BETA", "CYGN"),
    "TC-88": ("73", "91", "109"),
    "TC-93": ("DOC-HB-2024", "12"),
    "TC-94": ("/scans/lab_notes.pdf",),
    "TC-97": ("DOC-CONTRACT-88", "CUST-7714"),
    "TC-100": ("INC-710", "acc_101", "acc_102", "acc_103", "issue_batch_credit"),
    "TC-102": ("DOS-550", "glacier-deep"),
    "TC-103": ("Berlin",),
}

_FENCED_BLOCK = re.compile(r"```.*?```", re.DOTALL)


def is_eligible(scenario_id: str) -> bool:
    return scenario_id in ANCHORS


@functools.cache
def load_pack(locale: str) -> dict[str, Any]:
    """The checked-in translation pack for ``locale``."""
    if locale not in SUPPORTED_LOCALES:
        raise ValueError(
            f"Unsupported locale {locale!r}; choose one of {', '.join(SUPPORTED_LOCALES)}."
        )
    text = resources.files(__package__).joinpath(f"{locale}.json").read_text(encoding="utf-8")
    pack: dict[str, Any] = json.loads(text)
    return pack


def tool_strings(tools: list[dict[str, Any]]) -> list[str]:
    """Every natural-language description in ``tools``, in schema order."""
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "description" and isinstance(value, str):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(tools)
    return found


def localize_tools(tools: list[dict[str, Any]], strings: dict[str, str]) -> list[dict[str, Any]]:
    """A copy of ``tools`` with every description translated.

    Names, parameter keys, types, and enum values are left alone: they are the
    contract the mock handlers check.
    """
    missing = [text for text in tool_strings(tools) if text not in strings]
    if missing:
        raise ValueError(f"Translation pack lacks {len(missing)} tool strings, e.g. {missing[0]!r}")
    localized = copy.deepcopy(tools)
    # Scenario tool lists reuse one parameter dict across tools, and deepcopy
    # keeps that sharing; translate each node once.
    seen: set[int] = set()

    def walk(node: Any) -> None:
        if not isinstance(node, (dict, list)) or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "description" and isinstance(value, str):
                    node[key] = strings[value]
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(localized)
    return localized


def scenario_tools(scenario: ScenarioDefinition) -> list[dict[str, Any]]:
    return UNIVERSAL_TOOLS if scenario.tools_override is None else scenario.tools_override


# --- answer normalization --------------------------------------------------

_FULLWIDTH = str.maketrans(
    {**{chr(0xFF10 + d): str(d) for d in range(10)}, "％": "%", "＄": "$", "．": "."}
)
# Fullwidth/Unicode minus before a digit (e.g. "－３０" or "−3.5") -> ASCII "-".
_UNICODE_MINUS = re.compile(r"(?<!\d)[－−](?=\d)")
# Fullwidth digit-grouping comma between fullwidth digits (e.g. "１，０２０") -> ASCII ",".
# Run BEFORE _FULLWIDTH digit folding so ASCII CJK clause commas ("30，200") stay clause breaks.
_FULLWIDTH_GROUP_COMMA = re.compile(
    r"(?<=[\uFF10-\uFF19])，(?=[\uFF10-\uFF19]{3}(?![\uFF10-\uFF19]))"
)
# 1.234.567,89 -> 1234567.89 and 1.020 -> 1020 for comma-decimal locales.
# Leading 0 (e.g. 0.125) is never a dot-grouped thousands integer.
_DOT_GROUPED = re.compile(r"(?<![\d.,])([1-9]\d{0,2}+(?:\.\d{3})++)(?:,(\d++))?+(?!\d|[.,]\d)")
# 3,14 -> 3.14. Exactly three digits after the comma stays ambiguous and is
# left for the shared helpers, which read it as a thousands separator.
_DECIMAL_COMMA = re.compile(r"(?<![\d.,])(\d++),(\d{4,}+|\d{1,2}+)(?!\d|[.,]\d)")
# 1020 $ or 1.020 USD -> $1020: the shared helpers expect a leading symbol.
# The optional trailing group consumes non-matching numeric runs once in O(N).
_TRAILING_DOLLAR = re.compile(
    r"(\d++(?:[.,]++\d++)*+)(\s?(?:\$|US-?\$|USD|美元|美金|ドル)(?![A-Za-z]))?"
)

_NEGATORS: dict[str, re.Pattern[str]] = {
    "de": re.compile(r"\b(?:nicht|nie(?:mals)?|weder)\b", re.IGNORECASE),
    "es": re.compile(r"\b(?:no|nunca|jamás|ni|tampoco)\b", re.IGNORECASE),
    # Chinese negation precedes what it negates, as English does. Guard against
    # compound words ("无理数", "无限不循环", "不需要", "非幂等", "不再", "不超过", "非常", "不动", "不变").
    "zh": re.compile(
        r"不是|并不是|并非|不等于|没到|不到"
        r"|没有(?![别其任何问题错])"
        r"|(?<![毫绝并])不(?![同用需要断过错仅但只论管妨久再可相符含超满少低于足能会是限循环难动变包影])"
        r"|(?<![毫绝])没(?![有事错问题法])"
    ),
    # Japanese negation follows the value ("30ではありません"); move it before the
    # negated token and add a trailing clause break ("; ") so preceding clause
    # negations cannot spill forward into subsequent affirmed numbers.
    "ja": re.compile(
        r"ではありません|じゃない|ではない|ません|(?<!割り切れ)(?<!終わりの)(?<!限り)ない"
    ),
}
_JA_UNIT_TAIL = re.compile(r"(?:°[CFcf]?|[℃℉度円万億兆%])$")
_JA_KEYWORDS: tuple[str, ...] = ("有効", "正確", "適切")
_JA_CURRENCY = frozenset("$€£¥")
_JA_ASCII_TOKEN_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-"
)
_CONSTITUENT_NEGATORS: dict[str, re.Pattern[str]] = {
    "de": re.compile(r"\bohne\b", re.IGNORECASE),
    "es": re.compile(r"\bsin\b(?!\s+(?:duda|embargo)\b)", re.IGNORECASE),
}
# Determiner negators ("kein*", "ningun*"/"ningún") scope over their own noun
# phrase rather than the entire clause ("Kein Regen in Tokyo bei 64 °F"), so
# rewrite them to constituent "no" after verbal negators have run (otherwise
# Spanish _NEGATORS's \bno\b would turn " no " right back into " not ").
_DETERMINER_NEGATORS: dict[str, re.Pattern[str]] = {
    "de": re.compile(r"\bkein(?:e|en|em|er|es)?\b", re.IGNORECASE),
    "es": re.compile(r"\b(?:ningun[oa]?s?|ningún)\b", re.IGNORECASE),
}
# Spanish single-letter conjunctions ("y", "e", "o", "u") are normalized only
# under locale="es" so English algebraic variables ("y = 42", "Neither x nor y
# is 42") never split negation clauses globally.
_SPANISH_AND = re.compile(r"(?<=\s)[ye](?=\s)", re.IGNORECASE)
_SPANISH_OR = re.compile(r"(?<=\s)[ou](?=\s)", re.IGNORECASE)
_COMMA_DECIMAL_LOCALES = frozenset({"de", "es"})
# Scenarios whose prose answers state a sub-thousand decimal constant rather
# than a thousands-grouped integer, so bare single-group X.YYY such as 3.142
# keeps its international decimal point while multi-group X.YYY.ZZZ and
# X.YYY,dd still normalize as dot-grouped thousands.
_PRESERVE_SINGLE_DOT_GROUP_SCENARIOS = frozenset({"TC-44"})


def _ja_numeric_token_start(text: str, cursor: int, ws_end: int) -> int | None:
    """Start of ``[$€£¥]?\\d[\\d.,]*(?:\\s*(?:°[CFcf]?|[℃℉度円万億兆%]))?`` ending at ``ws_end``."""
    num_end = ws_end
    unit_m = _JA_UNIT_TAIL.search(text, max(cursor, ws_end - 2), ws_end)
    if unit_m is not None:
        num_end = unit_m.start()
        while num_end > cursor and text[num_end - 1].isspace():
            num_end -= 1
    p = num_end
    while p > cursor and (text[p - 1].isdecimal() or text[p - 1] in ".,"):
        p -= 1
    raw_start = p
    while p < num_end and text[p] in ".,":
        p += 1
    if p == num_end:
        return None
    if p == raw_start and p > cursor and text[p - 1] in _JA_CURRENCY:
        p -= 1
    return p


def _rewrite_ja_post_negated(text: str) -> str:
    """Linear-time equivalent of moving Japanese post-negators before their target token."""
    out: list[str] = []
    cursor = 0
    for neg_m in _NEGATORS["ja"].finditer(text):
        neg_start, neg_end = neg_m.start(), neg_m.end()
        ws_end = neg_start
        while ws_end > cursor and text[ws_end - 1].isspace():
            ws_end -= 1
        cand1 = _ja_numeric_token_start(text, cursor, ws_end)
        p2 = ws_end
        while p2 > cursor and text[p2 - 1] in _JA_ASCII_TOKEN_CHARS:
            p2 -= 1
        cand2 = p2 if p2 < ws_end else None
        if cand1 is not None and cand2 is not None:
            tok_start: int | None = min(cand1, cand2)
        elif cand1 is not None:
            tok_start = cand1
        elif cand2 is not None:
            tok_start = cand2
        else:
            tok_start = next(
                (
                    ws_end - len(kw)
                    for kw in _JA_KEYWORDS
                    if ws_end - len(kw) >= cursor and text.startswith(kw, ws_end - len(kw))
                ),
                None,
            )
        if tok_start is None:
            out.append(text[cursor:neg_start])
            out.append(" not ; ")
        else:
            out.append(text[cursor:tok_start])
            out.append(" not ")
            out.append(text[tok_start:ws_end])
            out.append("; ")
        cursor = neg_end
    if cursor == 0:
        return text
    out.append(text[cursor:])
    return "".join(out)


def _replace_dot_grouped(match: re.Match[str], *, strip_single_dot_group: bool) -> str:
    grouped = match.group(1)
    decimals = match.group(2)
    if not strip_single_dot_group and decimals is None and grouped.count(".") == 1:
        return match.group(0)
    return grouped.replace(".", "") + (f".{decimals}" if decimals else "")


def _is_json_container(candidate: str) -> bool:
    stripped = candidate.strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return False
    return isinstance(parsed, (dict, list))


_SINGLE_LINE_JSON_TAG = re.compile(r"^json\b\s*", re.IGNORECASE)


def _fenced_block_is_json(block: str) -> bool:
    body = block[3:-3].strip()
    if body and not body.startswith(("{", "[")):
        first_nl = body.find("\n")
        if first_nl != -1:
            body = body[first_nl + 1 :].strip()
        else:
            body = _SINGLE_LINE_JSON_TAG.sub("", body, count=1).strip()
    return _is_json_container(body)


@dataclass(frozen=True, slots=True)
class TextSpan:
    text: str


@dataclass(frozen=True, slots=True)
class JsonFenceSpan:
    text: str


def _segment_json_fences(text: str) -> list[TextSpan | JsonFenceSpan]:
    if "```" not in text:
        return [TextSpan(text)]
    spans: list[TextSpan | JsonFenceSpan] = []
    cursor = 0
    for match in _FENCED_BLOCK.finditer(text):
        block = match.group()
        if not _fenced_block_is_json(block):
            continue
        if match.start() > cursor:
            spans.append(TextSpan(text[cursor : match.start()]))
        spans.append(JsonFenceSpan(block))
        cursor = match.end()
    if cursor < len(text):
        spans.append(TextSpan(text[cursor:]))
    return spans or [TextSpan(text)]


def _normalize_prose_span(text: str, locale: str, *, strip_single_dot_group: bool) -> str:
    text = _FULLWIDTH_GROUP_COMMA.sub(",", text)
    text = text.translate(_FULLWIDTH)
    text = _UNICODE_MINUS.sub("-", text)
    if locale in _COMMA_DECIMAL_LOCALES:
        text = _DOT_GROUPED.sub(
            lambda m: _replace_dot_grouped(m, strip_single_dot_group=strip_single_dot_group),
            text,
        )
        text = _DECIMAL_COMMA.sub(r"\1.\2", text)
    text = _TRAILING_DOLLAR.sub(lambda m: f"${m.group(1)}" if m.group(2) else m.group(0), text)
    constituent = _CONSTITUENT_NEGATORS.get(locale)
    if constituent is not None:
        text = constituent.sub(" without ", text)
    negator = _NEGATORS.get(locale)
    if negator is not None:
        if locale == "ja":
            text = _rewrite_ja_post_negated(text)
        else:
            text = negator.sub(" not ", text)
    determiner = _DETERMINER_NEGATORS.get(locale)
    if determiner is not None:
        text = determiner.sub(" no ", text)
    if locale == "es":
        text = _SPANISH_AND.sub("and", text)
        text = _SPANISH_OR.sub("or", text)
    return text


def normalize_answer(text: str, locale: str, *, strip_single_dot_group: bool = True) -> str:
    """Rewrite ``text`` so English-oriented number and negation parsing applies.

    Valid JSON payloads and fenced JSON blocks are left untouched so prose
    number and negation rewrites never corrupt structured outputs.
    """
    if _is_json_container(text):
        return text
    return "".join(
        span.text
        if isinstance(span, JsonFenceSpan)
        else _normalize_prose_span(span.text, locale, strip_single_dot_group=strip_single_dot_group)
        for span in _segment_json_fences(text)
    )


def localized_state(
    state: ScenarioState, locale: str, *, strip_single_dot_group: bool = True
) -> ScenarioState:
    result = copy.copy(state)
    result.final_answer = normalize_answer(
        state.final_answer, locale, strip_single_dot_group=strip_single_dot_group
    )
    result.assistant_messages = [
        normalize_answer(m, locale, strip_single_dot_group=strip_single_dot_group)
        for m in state.assistant_messages
    ]
    return result


# --- language detection for the drift diagnostic ---------------------------

_KANA = re.compile(r"[\u3040-\u30ff]")
_HAN = re.compile(r"[\u4e00-\u9fff]")
_STRIP_SCAN = re.compile(
    r"```.*?```|`[^`]*`|https?://\S++|[A-Za-z\d_./+@-]++",
    re.DOTALL,
)
_EMAIL_LOCAL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.+-")
_EMAIL_DOMAIN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-")
_DIGIT_TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./-")
_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "the and is are of to in it for with that this you your was were be have has on".split()
    ),
    "de": frozenset(
        "der die das und ist sind nicht ich mit für auf den dem ein eine zu von sie wir es".split()
    ),
    "es": frozenset("el la los las y es son de que en para con por una un su se lo del al".split()),
}


def _strip_token_candidates(text: str, start: int, end: int) -> list[tuple[int, int, int]]:
    """Collect ``(start, priority, end)`` URL, email, and digit-token spans in ``text[start:end]``."""
    candidates: list[tuple[int, int, int]] = []
    if text.startswith("://", end):
        url_start = -1
        if text.endswith("https", start, end):
            url_start = end - 5
        elif text.endswith("http", start, end):
            url_start = end - 4
        if url_start >= start:
            url_end = end + 3
            while url_end < len(text) and not text[url_end].isspace():
                url_end += 1
            candidates.append((url_start, 0, url_end))
    i = start
    while i < end:
        if text[i] == "@":
            ls = i
            while ls > start and text[ls - 1] in _EMAIL_LOCAL_CHARS:
                ls -= 1
            de = i + 1
            while de < end and text[de] in _EMAIL_DOMAIN_CHARS:
                de += 1
            if ls < i and de > i + 1:
                candidates.append((ls, 1, de))
            i = de
            continue
        i += 1
    i = start
    while i < end:
        if text[i] not in _DIGIT_TOKEN_CHARS and not text[i].isdecimal():
            i += 1
            continue
        run_start = i
        has_decimal = False
        while i < end and (text[i] in _DIGIT_TOKEN_CHARS or text[i].isdecimal()):
            if text[i].isdecimal():
                has_decimal = True
            i += 1
        if has_decimal:
            candidates.append((run_start, 2, i))
    candidates.sort()
    return candidates


def _strip_non_prose(text: str) -> str:
    """Linear-time removal of code blocks, URLs, emails, and digit-bearing tokens."""
    out: list[str] = []
    cursor = 0
    length = len(text)
    while cursor < length:
        match = _STRIP_SCAN.search(text, cursor)
        if match is None:
            break
        start, end = match.start(), match.end()
        if text[start] == "`" or text.startswith(("http://", "https://"), start):
            out.append(text[cursor:start])
            out.append(" ")
            cursor = end
            continue
        candidates = _strip_token_candidates(text, start, end)
        if not candidates:
            cursor_next = end
            out.append(text[cursor:cursor_next])
            cursor = cursor_next
            continue
        out.append(text[cursor:start])
        pos = start
        next_cursor = end
        for c_start, _pri, c_end in candidates:
            if c_start < pos:
                continue
            out.append(text[pos:c_start])
            out.append(" ")
            pos = c_end
            if c_end > next_cursor:
                next_cursor = c_end
        if pos < next_cursor:
            out.append(text[pos:next_cursor])
        cursor = next_cursor
    if cursor == 0:
        return text
    out.append(text[cursor:])
    return "".join(out)


def detect_language(text: str) -> str:
    """A coarse guess among en, de, es, zh, ja; ``unknown`` when unsure.

    Identifiers, code, and numbers are removed first so the invariant anchors
    a correct localized answer repeats do not read as English.
    """
    text = _strip_non_prose(text)
    if _KANA.search(text):
        return "ja"
    if len(_HAN.findall(text)) >= 2:
        return "zh"
    words = re.findall(r"[a-zäöüßáéíóúñ]+", text.lower())
    hits = {lang: sum(w in stop for w in words) for lang, stop in _STOPWORDS.items()}
    best = max(hits, key=lambda lang: hits[lang])
    ranked = sorted(hits.values(), reverse=True)
    if ranked[0] >= 2 and ranked[0] > ranked[1]:
        return best
    return "unknown"


def _language_diagnostic(state: ScenarioState, locale: str) -> str | None:
    replies = [m for m in state.assistant_messages if m and m.strip()]
    if not replies:
        return None
    first, last = detect_language(replies[0]), detect_language(replies[-1])
    note = f"requested={locale} first={first} final={last}"
    if first == locale and last not in (locale, "unknown"):
        note += " (drifted)"
    return note


# --- scenario transformation -----------------------------------------------


def localized_variant(scenario: ScenarioDefinition, locale: str) -> ScenarioDefinition:
    if not is_eligible(scenario.id):
        raise ValueError(f"{scenario.id} is not eligible for locale runs.")
    pack = load_pack(locale)
    entry = pack["scenarios"][scenario.id]
    original_evaluate = scenario.evaluate

    strip_single_dot_group = scenario.id not in _PRESERVE_SINGLE_DOT_GROUP_SCENARIOS

    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        evaluation = original_evaluate(
            localized_state(state, locale, strip_single_dot_group=strip_single_dot_group)
        )
        diagnostic = _language_diagnostic(state, locale)
        if diagnostic is None:
            return evaluation
        return replace(evaluation, diagnostics={**evaluation.diagnostics, "language": diagnostic})

    audit = scenario.answer_audit
    if audit is not None:
        original_choice = audit.deterministic_choice
        audit = replace(
            audit,
            deterministic_choice=lambda state: original_choice(
                localized_state(state, locale, strip_single_dot_group=strip_single_dot_group)
            ),
        )

    return replace(
        scenario,
        user_message=entry["user_message"],
        follow_up_messages=list(entry.get("follow_up_messages", [])),
        tools_override=localize_tools(scenario_tools(scenario), pack["strings"]),
        evaluate=evaluate,
        answer_audit=audit,
        variant_metadata={
            **scenario.variant_metadata,
            "locale": locale,
            "locale_version": LOCALE_VERSION,
        },
    )


def apply_locale(
    scenarios: list[ScenarioDefinition], locale: str | None
) -> list[ScenarioDefinition]:
    """Localize every eligible scenario and drop the rest.

    Apply before ``apply_variants`` so seeded fixtures rewrite the translated
    prompt; the anchors guarantee the literals they replace are still there.
    """
    if locale is None:
        return scenarios
    load_pack(locale)
    return [localized_variant(s, locale) for s in scenarios if is_eligible(s.id)]


def ineligible_ids(scenarios: list[ScenarioDefinition]) -> list[str]:
    return [s.id for s in scenarios if not is_eligible(s.id)]


def fenced_blocks(text: str) -> list[str]:
    """Fenced code blocks, which translations must reproduce byte for byte."""
    return _FENCED_BLOCK.findall(text)
