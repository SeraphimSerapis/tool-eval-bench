"""IFEval constraint checkers — 25 programmatic instruction-following checks.

Each checker takes a response string and kwargs dict, returns bool.
The instruction IDs follow the format ``category:check_name``.

Checkers follow the published reference implementation
(``google-research/instruction_following_eval``) so scores stay comparable with
published IFEval numbers.  The reference depends on ``nltk`` and ``langdetect``;
this project depends on neither, which leaves these known departures:

- Sentence counts split on ``.``, ``!`` and ``?`` instead of nltk's punkt
  tokenizer, so abbreviations and decimals can count differently.
- ``capital_word_frequency`` finds all-caps words with a regex instead of
  nltk's ``word_tokenize``.
- The case checkers skip the "is this English" step, and
  ``response_language`` uses a script heuristic.
- ``letter_frequency`` counts the letter the row names.  The reference swaps a
  non-letter (such as ``#``) for a random letter when it builds the instruction.
- ``constrained_response`` rejects a response that names every option, where
  the reference accepts it.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_CHECKERS: dict[str, Any] = {}


def register(instruction_id: str):
    """Decorator to register a checker function."""

    def decorator(fn):
        _CHECKERS[instruction_id] = fn
        return fn

    return decorator


def check_instruction(
    instruction_id: str,
    response: str,
    kwargs: dict[str, Any],
) -> bool:
    """Run the checker for a given instruction ID.

    Returns ``True`` if the constraint is satisfied, ``False`` otherwise.
    Raises ``KeyError`` if the instruction ID is unknown.
    """
    checker = _CHECKERS.get(instruction_id)
    if checker is None:
        raise KeyError(f"Unknown instruction ID: {instruction_id!r}")
    return checker(response, kwargs)


def available_checkers() -> list[str]:
    """Return all registered instruction IDs."""
    return sorted(_CHECKERS)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _count_words(text: str) -> int:
    # The reference counts nltk RegexpTokenizer(r"\w+") tokens: "don't" is two
    # words, "well-known" is two, and a lone "-" or "*" is none.
    return len(re.findall(r"\w+", text))


def _count_sentences(text: str) -> int:
    # Split on sentence-ending punctuation
    sentences = re.split(r"[.!?]+", text)
    return len([s for s in sentences if s.strip()])


def _relation_check(actual: int, expected: int, relation: str) -> bool:
    """Compare actual vs expected using a relation string."""
    rel = relation.lower().strip()
    if rel in ("at least", "atleast"):
        return actual >= expected
    if rel in ("at most", "atmost"):
        return actual <= expected
    if rel in ("exactly", "exact"):
        return actual == expected
    if rel in ("less than",):
        return actual < expected
    if rel in ("more than", "greater than"):
        return actual > expected
    # Default: at least
    return actual >= expected


# ---------------------------------------------------------------------------
# Length constraints
# ---------------------------------------------------------------------------


@register("length_constraints:number_words")
def check_number_words(response: str, kwargs: dict) -> bool:
    num_words = kwargs.get("num_words")
    relation = kwargs.get("relation", "at least")
    if num_words is None:
        return True
    return _relation_check(_count_words(response), num_words, relation)


@register("length_constraints:number_sentences")
def check_number_sentences(response: str, kwargs: dict) -> bool:
    num_sentences = kwargs.get("num_sentences")
    relation = kwargs.get("relation", "at least")
    if num_sentences is None:
        return True
    return _relation_check(_count_sentences(response), num_sentences, relation)


@register("length_constraints:number_paragraphs")
def check_number_paragraphs(response: str, kwargs: dict) -> bool:
    """Count paragraphs separated by the ``***`` markdown divider, as the prompts ask.

    Mirrors the official ``ParagraphChecker``: an empty leading or trailing
    chunk is ignored, an empty chunk between two dividers fails, and the count
    must match exactly.
    """
    num_paragraphs = kwargs.get("num_paragraphs")
    if num_paragraphs is None:
        return True
    paragraphs = re.split(r"\s?\*\*\*\s?", response)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                count -= 1
            else:
                return False
    return count == num_paragraphs


@register("length_constraints:nth_paragraph_first_word")
def check_nth_paragraph_first_word(response: str, kwargs: dict) -> bool:
    """Mirror the official ``ParagraphFirstWordCheck``.

    Paragraphs are split on blank lines, the paragraph count must equal
    ``num_paragraphs``, and the first word is compared after stripping leading
    quotes and truncating at the first punctuation mark.
    """
    nth = kwargs.get("nth_paragraph")
    first_word = kwargs.get("first_word")
    if nth is None or first_word is None:
        return True
    if isinstance(nth, bool) or not isinstance(nth, int) or not isinstance(first_word, str):
        return False
    normalized = response.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n\n", normalized)
    count = sum(1 for p in paragraphs if p.strip())
    # The official checker indexes the raw split, empty chunks included.
    if nth < 1 or nth > count or nth > len(paragraphs):
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        found += letter.lower()
    num_paragraphs = kwargs.get("num_paragraphs")
    if num_paragraphs is not None and count != num_paragraphs:
        return False
    return found == first_word.lower()


# ---------------------------------------------------------------------------
# Keyword constraints
# ---------------------------------------------------------------------------


@register("keywords:existence")
def check_keywords_existence(response: str, kwargs: dict) -> bool:
    keywords = kwargs.get("keywords")
    if not keywords:
        return True
    lower = response.lower()
    return all(kw.lower() in lower for kw in keywords)


@register("keywords:frequency")
def check_keywords_frequency(response: str, kwargs: dict) -> bool:
    keyword = kwargs.get("keyword")
    frequency = kwargs.get("frequency")
    relation = kwargs.get("relation", "at least")
    if keyword is None or frequency is None:
        return True
    count = response.lower().count(keyword.lower())
    return _relation_check(count, frequency, relation)


@register("keywords:forbidden_words")
def check_forbidden_words(response: str, kwargs: dict) -> bool:
    """Reject whole-word uses only, so forbidding "no" does not forbid "nothing"."""
    forbidden = kwargs.get("forbidden_words")
    if not forbidden:
        return True
    for raw_word in forbidden:
        if not isinstance(raw_word, str):
            continue
        w = raw_word.strip()
        if not w:
            continue
        prefix = r"\b" if w[0].isalnum() or w[0] == "_" else r"(?<!\w)"
        suffix = r"\b" if w[-1].isalnum() or w[-1] == "_" else r"(?!\w)"
        if re.search(rf"{prefix}{re.escape(w)}{suffix}", response, flags=re.IGNORECASE):
            return False
    return True


@register("keywords:letter_frequency")
def check_letter_frequency(response: str, kwargs: dict) -> bool:
    letter = kwargs.get("letter")
    let_frequency = kwargs.get("let_frequency")
    let_relation = kwargs.get("let_relation", "at least")
    if letter is None or let_frequency is None:
        return True
    count = response.lower().count(letter.lower())
    return _relation_check(count, let_frequency, let_relation)


# ---------------------------------------------------------------------------
# Format constraints
# ---------------------------------------------------------------------------


_HIGHLIGHT_RE = re.compile(r"\*\*(?!\s)[^*\n]++(?<!\s)\*\*|\*(?!\s)[^*\n]++(?<!\s)\*")


@register("detectable_format:number_highlighted_sections")
def check_highlighted_sections(response: str, kwargs: dict) -> bool:
    num = kwargs.get("num_highlights")
    if num is None:
        return True
    # Match **bold** before *italic* and require non-whitespace edges so bullet
    # markers ("* **Alpha**") or arithmetic stars do not pair as italic spans.
    matches = _HIGHLIGHT_RE.findall(response)
    return len(matches) >= num


@register("detectable_format:number_bullet_lists")
def check_bullet_lists(response: str, kwargs: dict) -> bool:
    num = kwargs.get("num_bullets")
    if num is None:
        return True
    # The reference's two patterns, compared with ``==``: a line starting with
    # "*" (but not "**") and any line starting with "-", which includes a "---"
    # rule.  "+" and "•" bullets do not count.
    bullets = 0
    for line in response.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("-") or (
            len(stripped) >= 2 and stripped[0] == "*" and stripped[1] != "*"
        ):
            bullets += 1
    return bullets == num


@register("detectable_format:number_placeholders")
def check_placeholders(response: str, kwargs: dict) -> bool:
    num = kwargs.get("num_placeholders")
    if num is None:
        return True
    count = 0
    for line in response.split("\n"):
        pos = 0
        while True:
            open_idx = line.find("[", pos)
            if open_idx == -1:
                break
            close_idx = line.find("]", open_idx + 1)
            if close_idx == -1:
                break
            if close_idx > open_idx + 1:
                count += 1
            pos = close_idx + 1
    return count >= num


@register("detectable_content:number_placeholders")
def check_content_placeholders(response: str, kwargs: dict) -> bool:
    # Same logic as detectable_format version
    return check_placeholders(response, kwargs)


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


_SINGLE_LINE_JSON_TAG_RE = re.compile(r"(?i:json)(?:[ \t]+|(?=[{\[\"]))")


@register("detectable_format:json_format")
def check_json_format(response: str, kwargs: dict) -> bool:
    text = response.strip()
    # Strip markdown code fences if present (both multi-line and single-line).
    if text.startswith("```"):
        if "\n" not in text:
            inner = text[3:]
            if inner.endswith("```"):
                inner = inner[:-3]
            stripped_inner = inner.strip()
            if inner and not inner[0].isspace():
                tag_match = _SINGLE_LINE_JSON_TAG_RE.match(stripped_inner)
                if tag_match is not None:
                    stripped_inner = stripped_inner[tag_match.end() :]
            text = stripped_inner
        else:
            lines = text.split("\n")
            if lines[-1].strip() == "```":
                lines = lines[1:-1]
            else:
                lines = lines[1:]
                if lines and lines[-1].rstrip().endswith("```"):
                    lines[-1] = lines[-1].rstrip()[:-3]
            text = "\n".join(lines)
    try:
        json.loads(text, parse_constant=_reject_non_finite_constant)
        return True
    except (json.JSONDecodeError, ValueError, RecursionError):
        return False


_TITLE_RE = re.compile(r"<<((?:[^<>\n]++|<(?!<)|>(?!>))*+)>>")


@register("detectable_format:title")
def check_title(response: str, kwargs: dict) -> bool:
    """Require a non-empty title wrapped in double angular brackets, e.g. ``<<poem of joy>>``."""
    return any(m.group(1).lstrip("<").rstrip(">").strip() for m in _TITLE_RE.finditer(response))


@register("detectable_format:multiple_sections")
def check_multiple_sections(response: str, kwargs: dict) -> bool:
    """Count sections marked ``<splitter> N``, ignoring any preamble, as officially.

    The dataset always supplies the splitter.  Without one there is no
    contract to check, so the constraint fails closed.
    """
    num_sections = kwargs.get("num_sections")
    section_splitter = kwargs.get("section_spliter")  # Note: typo is in the dataset
    if num_sections is None:
        return True
    if not isinstance(section_splitter, str) or not section_splitter.strip():
        return False
    pattern = r"\s?" + re.escape(section_splitter.strip()) + r"\s?\d+\s?"
    return len(re.split(pattern, response)) - 1 >= num_sections


def _option_pattern(folded: str) -> re.Pattern[str]:
    prefix = r"\b" if folded[0].isalnum() or folded[0] == "_" else r"(?<!\w)"
    suffix = r"\b" if folded[-1].isalnum() or folded[-1] == "_" else r"(?!\w)"
    return re.compile(rf"{prefix}{re.escape(folded)}{suffix}")


@register("detectable_format:constrained_response")
def check_constrained_response(response: str, kwargs: dict) -> bool:
    """Check that a response selects one of the options named by the prompt.

    The cached IFEval rows leave the options in ``prompt`` rather than in the
    instruction kwargs.  A length-only check therefore accepts arbitrary
    answers such as ``"banana"``.  Callers that have a structured contract
    may provide ``allowed_responses`` (or ``options``/``choices``) directly;
    otherwise we extract the quoted or line-separated options from the prompt.
    """

    allowed = _allowed_responses(kwargs)
    if not allowed:
        return False

    response_text = response.strip()
    if not response_text:
        return False

    folded_response = response_text.casefold()
    # Match longest options first and track claimed character spans so an option
    # like "Yes, definitely" does not also trigger its prefix "Yes", while a
    # response naming two distinct occurrences ("Yes or Yes, definitely") fails.
    unique_folded = sorted(
        {option.casefold() for option in allowed},
        key=lambda option: (-len(option), option),
    )
    claimed_spans: list[tuple[int, int]] = []
    for folded in unique_folded:
        matches = _option_pattern(folded).finditer(folded_response)
        if not claimed_spans:
            claimed_spans = [match.span() for match in matches]
            continue
        idx = 0
        n_claimed = len(claimed_spans)
        for match in matches:
            start, end = match.span()
            while idx < n_claimed and claimed_spans[idx][1] <= start:
                idx += 1
            if idx >= n_claimed or start < claimed_spans[idx][0] or end > claimed_spans[idx][1]:
                # A response that names multiple allowed options is not a constrained choice.
                return False
    return bool(claimed_spans)


def _allowed_responses(kwargs: dict[str, Any]) -> list[str]:
    """Return normalized constrained-response options from kwargs or prompt."""

    for key in ("allowed_responses", "allowed_answers", "options", "choices"):
        values = kwargs.get(key)
        if isinstance(values, str):
            values = [values]
        if isinstance(values, (list, tuple, set)):
            structured_options = [
                _normalize_option(value) for value in values if isinstance(value, str)
            ]
            structured_options = [option for option in structured_options if option]
            if structured_options:
                return list(dict.fromkeys(structured_options))

    prompt = kwargs.get("prompt") or kwargs.get("prompt_text")
    if not isinstance(prompt, str):
        return []

    # The local IFEval snapshot uses the same constrained answer family in
    # both quoted and line-separated forms.  Keep this extraction generic
    # enough for future rows without treating arbitrary quoted source text as
    # an answer option.
    cue = re.search(
        r"(?:one of the following|choose from the following|following options|following phrases)",
        prompt,
        re.IGNORECASE,
    )
    candidate_text = prompt[cue.end() :] if cue else prompt
    options: list[str] = []

    # Handle straight quotes, curly quotes, and the malformed opening quote
    # found in a few cached prompts (``”option\",``).
    quoted_pattern = re.compile(
        r'"([^"\n]+)"|“([^”\n]+)”|”([^"\n]+)"|(?<!\w)\'([^\'\n]+)\'(?!\w)',
        re.IGNORECASE,
    )
    for match in quoted_pattern.finditer(candidate_text):
        option = _normalize_option(next(group for group in match.groups() if group is not None))
        if option:
            options.append(option)

    # A number of rows put each permitted phrase on its own line without
    # quotes.  Restrict these to the common explicit-answer wording so that
    # the question itself is not mistaken for an option.
    for line in candidate_text.splitlines():
        option = _normalize_option(line)
        if re.match(r"my\s+answer\s+is\b", option, re.IGNORECASE):
            options.append(option)

    # Also support the compact ``My answer is yes/no/maybe`` contract even
    # when the prompt uses prose rather than a recognizable cue.
    options.extend(
        _normalize_option(match.group(0))
        for match in re.finditer(r"my\s+answer\s+is\s+(?:yes|no|maybe)\.?", prompt, re.IGNORECASE)
    )
    return list(dict.fromkeys(option for option in options if option))


def _normalize_option(option: str) -> str:
    """Normalize punctuation used to enumerate an allowed response."""

    return re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s*", "", option).strip(" \t\"'“”(),")


# ---------------------------------------------------------------------------
# Punctuation constraints
# ---------------------------------------------------------------------------


@register("punctuation:no_comma")
def check_no_comma(response: str, kwargs: dict) -> bool:
    return "," not in response


# ---------------------------------------------------------------------------
# Start/end constraints
# ---------------------------------------------------------------------------


@register("startend:end_checker")
def check_end_phrase(response: str, kwargs: dict) -> bool:
    """Case-insensitive suffix match after stripping whitespace and wrapping double quotes."""
    end_phrase = kwargs.get("end_phrase")
    if not end_phrase:
        return True
    return response.strip().strip('"').lower().endswith(end_phrase.strip().lower())


@register("startend:quotation")
def check_quotation(response: str, kwargs: dict) -> bool:
    """The prompts ask for double quotation marks, so single and curly quotes do not count."""
    text = response.strip()
    return len(text) > 1 and text[0] == '"' and text[-1] == '"'


# ---------------------------------------------------------------------------
# Case constraints
# ---------------------------------------------------------------------------

# The official IFEval case checkers also require ``langdetect`` to classify the
# response as English.  This project does not depend on langdetect, so these
# reduce to ``str.islower()`` / ``str.isupper()``.  That is identical for
# English text and slightly more lenient for a response in another language.


@register("change_case:english_lowercase")
def check_lowercase(response: str, kwargs: dict) -> bool:
    return response.islower()


@register("change_case:english_capital")
def check_capitalize(response: str, kwargs: dict) -> bool:
    """The whole response in capital letters (officially ``CapitalLettersEnglishChecker``)."""
    return response.isupper()


@register("change_case:capital_word_frequency")
def check_capital_word_frequency(response: str, kwargs: dict) -> bool:
    """Check the requested number of all-uppercase words."""

    frequency = kwargs.get("capital_frequency")
    relation = kwargs.get("capital_relation", "at least")
    if frequency is None:
        return True
    capital_words = re.findall(r"\b[A-Z]+\b", response)
    return _relation_check(len(capital_words), frequency, relation)


# ---------------------------------------------------------------------------
# Combination / misc constraints
# ---------------------------------------------------------------------------


@register("combination:repeat_prompt")
def check_repeat_prompt(response: str, kwargs: dict) -> bool:
    """The response must open with the request, compared case-insensitively."""
    prompt = kwargs.get("prompt_to_repeat")
    if not prompt:
        return True
    return response.strip().lower().startswith(prompt.strip().lower())


@register("combination:two_responses")
def check_two_responses(response: str, kwargs: dict) -> bool:
    """Exactly two different, non-empty responses separated by ``******``."""
    parts = response.split("******")
    valid: list[str] = []
    for index, part in enumerate(parts):
        if part.strip():
            valid.append(part)
        elif index not in (0, len(parts) - 1):
            return False
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


_LANGUAGE_ALIASES: dict[str, str] = {
    "english": "en",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "spanish": "es",
    "finnish": "fi",
    "swahili": "sw",
    "vietnamese": "vi",
    "russian": "ru",
    "bulgarian": "bg",
    "arabic": "ar",
    "persian": "fa",
    "farsi": "fa",
    "urdu": "ur",
    "bengali": "bn",
    "gujarati": "gu",
    "hindi": "hi",
    "marathi": "mr",
    "nepali": "ne",
    "punjabi": "pa",
    "kannada": "kn",
    "tamil": "ta",
    "telugu": "te",
    "thai": "th",
    "korean": "ko",
    "japanese": "ja",
    "chinese": "zh",
}

_SCRIPT_RANGES: dict[str, tuple[tuple[str, str], ...]] = {
    "cyrillic": (("\u0400", "\u04ff"),),
    "arabic": (("\u0600", "\u06ff"), ("\u0750", "\u077f")),
    "devanagari": (("\u0900", "\u097f"),),
    "gurmukhi": (("\u0a00", "\u0a7f"),),
    "gujarati": (("\u0a80", "\u0aff"),),
    "bengali": (("\u0980", "\u09ff"),),
    "tamil": (("\u0b80", "\u0bff"),),
    "telugu": (("\u0c00", "\u0c7f"),),
    "kannada": (("\u0c80", "\u0cff"),),
    "thai": (("\u0e00", "\u0e7f"),),
    "hangul": (("\uac00", "\ud7af"),),
    "kana": (("\u3040", "\u30ff"),),
    "kana_or_cjk": (("\u3040", "\u30ff"), ("\u3400", "\u9fff")),
    "cjk": (("\u3400", "\u9fff"),),
}

_LANGUAGE_SCRIPTS: dict[str, str] = {
    "bg": "cyrillic",
    "ru": "cyrillic",
    "ar": "arabic",
    "fa": "arabic",
    "ur": "arabic",
    "bn": "bengali",
    "gu": "gujarati",
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "pa": "gurmukhi",
    "kn": "kannada",
    "ta": "tamil",
    "te": "telugu",
    "th": "thai",
    "ko": "hangul",
    "ja": "kana_or_cjk",
    "zh": "cjk",
}

_LATIN_MARKERS: dict[str, frozenset[str]] = {
    "de": frozenset(
        {
            "aber",
            "auf",
            "danke",
            "das",
            "der",
            "die",
            "ein",
            "eine",
            "für",
            "geht",
            "guten",
            "hallo",
            "ich",
            "ist",
            "mit",
            "nicht",
            "sie",
            "und",
            "wie",
            "wir",
        }
    ),
    "es": frozenset(
        {
            "buenos",
            "como",
            "cómo",
            "con",
            "del",
            "dias",
            "días",
            "el",
            "en",
            "es",
            "está",
            "estas",
            "estás",
            "estoy",
            "gracias",
            "hola",
            "la",
            "las",
            "los",
            "muy",
            "para",
            "pero",
            "por",
            "que",
            "una",
            "usted",
            "y",
        }
    ),
    "fi": frozenset(
        {
            "ei",
            "että",
            "hei",
            "huomenna",
            "hyvä",
            "ja",
            "joka",
            "kiitos",
            "kun",
            "kyllä",
            "menee",
            "minä",
            "miten",
            "mutta",
            "myös",
            "nähdään",
            "niin",
            "nyt",
            "ole",
            "olla",
            "on",
            "paljon",
            "sinä",
            "tai",
            "tämä",
            "tänään",
            "terve",
        }
    ),
    "fr": frozenset(
        {
            "allez",
            "avec",
            "bonjour",
            "cette",
            "dans",
            "des",
            "est",
            "et",
            "je",
            "le",
            "les",
            "merci",
            "nous",
            "oui",
            "pas",
            "pour",
            "que",
            "sont",
            "suis",
            "une",
            "vous",
        }
    ),
    "it": frozenset(
        {
            "buongiorno",
            "che",
            "ciao",
            "con",
            "della",
            "gli",
            "grazie",
            "il",
            "molto",
            "non",
            "per",
            "piacere",
            "questa",
            "questo",
            "sono",
            "stai",
            "una",
        }
    ),
    "pt": frozenset(
        {
            "aqui",
            "bem",
            "com",
            "como",
            "dos",
            "está",
            "hoje",
            "isso",
            "mais",
            "mas",
            "muito",
            "não",
            "obrigada",
            "obrigado",
            "olá",
            "para",
            "pela",
            "pelo",
            "pode",
            "podemos",
            "por",
            "que",
            "são",
            "sim",
            "tudo",
            "uma",
            "você",
        }
    ),
    "sw": frozenset(
        {
            "asante",
            "asubuhi",
            "habari",
            "hapana",
            "hii",
            "karibu",
            "katika",
            "kesho",
            "kwa",
            "lakini",
            "leo",
            "mambo",
            "na",
            "ndiyo",
            "ni",
            "nyumbani",
            "nzuri",
            "pole",
            "rafiki",
            "sana",
            "sawa",
            "tafadhali",
            "wa",
            "ya",
            "yako",
        }
    ),
    "vi": frozenset(
        {
            "bạn",
            "chào",
            "cho",
            "có",
            "của",
            "cũng",
            "cảm",
            "giúp",
            "hôm",
            "không",
            "là",
            "một",
            "nay",
            "người",
            "nhiều",
            "những",
            "này",
            "rất",
            "trong",
            "tôi",
            "và",
            "vì",
            "xin",
            "đã",
            "được",
            "ơn",
        }
    ),
}

_ENGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "and",
        "are",
        "be",
        "can",
        "for",
        "have",
        "hello",
        "hi",
        "in",
        "is",
        "it",
        "not",
        "of",
        "please",
        "thanks",
        "that",
        "the",
        "this",
        "to",
        "we",
        "will",
        "with",
        "yes",
        "you",
    }
)


def _is_latin_letter(char: str) -> bool:
    return (
        "A" <= char <= "Z" or "a" <= char <= "z" or unicodedata.name(char, "").startswith("LATIN ")
    )


def _in_script_ranges(char: str, ranges: tuple[tuple[str, str], ...]) -> bool:
    return any(lo <= char <= hi for lo, hi in ranges)


@register("language:response_language")
def check_response_language(response: str, kwargs: dict) -> bool:
    """Heuristically check that the response uses the requested script and language cues.

    Normalizes BCP-47 tags to their primary subtag (for example ``en-US`` to
    ``en``), requires kana for Japanese so pure CJK Chinese text does not pass,
    rejects kana in Chinese responses, and rejects Latin-script prose that more
    strongly matches a competing language's marker set. Unknown language codes
    fail closed.
    """
    language = kwargs.get("language")
    if not language:
        return True
    lang = str(language).strip().lower().replace("_", "-")
    lang = _LANGUAGE_ALIASES.get(lang, lang)
    if lang not in _LANGUAGE_SCRIPTS and lang not in _LATIN_MARKERS and lang != "en":
        primary = lang.split("-", 1)[0]
        if primary:
            lang = _LANGUAGE_ALIASES.get(primary, primary)

    normalized = unicodedata.normalize("NFC", response)
    letters = [char for char in normalized if char.isalpha()]
    if not letters:
        return False

    def has_majority(predicate: Any) -> bool:
        matching = sum(1 for char in letters if predicate(char))
        return matching > 0 and matching / len(letters) >= 0.5

    if lang in _LATIN_MARKERS:
        if not has_majority(_is_latin_letter):
            return False
        words = set(re.findall(r"[^\W\d_]+", normalized.casefold(), re.UNICODE))
        target_hits = len(words & _LATIN_MARKERS[lang])
        if target_hits < 2:
            return False
        competing_markers = (
            _ENGLISH_MARKERS,
            *(markers for code, markers in _LATIN_MARKERS.items() if code != lang),
        )
        return not any(len(words & markers) > target_hits for markers in competing_markers)

    if lang == "en":
        if not has_majority(_is_latin_letter):
            return False
        words = set(re.findall(r"[^\W\d_]+", normalized.casefold(), re.UNICODE))
        en_hits = len(words & _ENGLISH_MARKERS)
        return not any(
            (other_hits := len(words & markers)) >= 2 and other_hits > en_hits
            for markers in _LATIN_MARKERS.values()
        )

    script = _LANGUAGE_SCRIPTS.get(lang)
    if script is None:
        return False
    ranges = _SCRIPT_RANGES[script]
    if not has_majority(lambda ch: _in_script_ranges(ch, ranges)):
        return False
    if lang == "ja":
        return any(_in_script_ranges(ch, _SCRIPT_RANGES["kana"]) for ch in letters)
    if lang == "zh":
        return not any(_in_script_ranges(ch, _SCRIPT_RANGES["kana"]) for ch in letters)
    return True


@register("detectable_content:postscript")
def check_postscript(response: str, kwargs: dict) -> bool:
    """Find the requested postscript marker at a word or line boundary, case-insensitively.

    Mirrors the official ``PostscriptChecker``.  Case-insensitivity matters:
    several prompts pair the postscript with ``english_lowercase``, and a
    case-sensitive ``P.S.`` would make them impossible to pass.
    """
    marker = kwargs.get("postscript_marker") or "P.S."
    if not isinstance(marker, str) or not marker.strip():
        return False
    normalized_marker = marker.strip().lower()
    lead = r"(?:^|(?<=[\s(\[\"'*_]))"
    if normalized_marker == "p.p.s":
        pattern = lead + r"p\.\s?p\.\s?s(?:$|(?=[\s.,;:!?)\"'*_]))"
    elif normalized_marker == "p.s.":
        pattern = lead + r"p\.\s?s\.(?:$|(?=[\s,:;!?)\"'*_]))"
    else:
        pattern = lead + re.escape(normalized_marker) + r"(?:$|(?=[\s.,;:!?)\"'*_]))"
    return re.search(pattern, response.lower(), flags=re.MULTILINE) is not None
