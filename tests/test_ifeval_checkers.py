"""Tests for IFEval constraint checkers and evaluator."""

from __future__ import annotations

import pytest

from tool_eval_bench.plugins.ifeval.checkers import (
    available_checkers,
    check_instruction,
)
from tool_eval_bench.plugins.ifeval.evaluator import (
    evaluate_prompt,
)

# ---------------------------------------------------------------------------
# Length constraints
# ---------------------------------------------------------------------------


class TestLengthConstraints:
    """Test word, sentence, and paragraph count checks."""

    @pytest.mark.parametrize(
        ("iid", "response", "kwargs", "expected"),
        [
            (
                "length_constraints:number_words",
                " ".join(["word"] * 100),
                {"num_words": 50, "relation": "at least"},
                True,
            ),
            (
                "length_constraints:number_words",
                "just three words",
                {"num_words": 50, "relation": "at least"},
                False,
            ),
            (
                "length_constraints:number_words",
                "only five words here now",
                {"num_words": 10, "relation": "at most"},
                True,
            ),
            (
                "length_constraints:number_words",
                "one two three",
                {"num_words": 3, "relation": "exactly"},
                True,
            ),
            (
                "length_constraints:number_sentences",
                "First sentence. Second sentence. Third sentence.",
                {"num_sentences": 3, "relation": "at least"},
                True,
            ),
            (
                "length_constraints:number_paragraphs",
                "Paragraph one.\n***\nParagraph two.\n***\nParagraph three.",
                {"num_paragraphs": 3},
                True,
            ),
            (
                "length_constraints:number_paragraphs",
                "Paragraph one.\n***\nParagraph two.\n***\nParagraph three.",
                {"num_paragraphs": 2},
                False,
            ),
            (
                "length_constraints:number_paragraphs",
                "Paragraph one.\n***\nParagraph two.\n***\nParagraph three.",
                {"num_paragraphs": 4},
                False,
            ),
            (
                "length_constraints:number_paragraphs",
                "Paragraph one.\n\nParagraph two.\n\nParagraph three.",
                {"num_paragraphs": 3},
                False,
            ),
            (
                "length_constraints:number_paragraphs",
                "One.\n***\n***\nTwo.",
                {"num_paragraphs": 2},
                False,
            ),
            (
                "length_constraints:number_paragraphs",
                "***\nOne.\n***\nTwo.\n***",
                {"num_paragraphs": 2},
                True,
            ),
            (
                "length_constraints:number_paragraphs",
                "Just one paragraph.",
                {"num_paragraphs": 3},
                False,
            ),
            (
                "length_constraints:nth_paragraph_first_word",
                "Hello world.\n\nWelcome back.\n\nGoodbye now.",
                {"nth_paragraph": 2, "first_word": "welcome"},
                True,
            ),
            (
                "length_constraints:nth_paragraph_first_word",
                '"Weekend, then.\n\nTwo.\n\nThree.\n\nFour."',
                {"num_paragraphs": 4, "nth_paragraph": 1, "first_word": "weekend"},
                True,
            ),
            (
                "length_constraints:nth_paragraph_first_word",
                "Weekend is here.\n\nTwo.",
                {"num_paragraphs": 4, "nth_paragraph": 1, "first_word": "weekend"},
                False,
            ),
        ],
    )
    def test_length_constraints(
        self, iid: str, response: str, kwargs: dict, expected: bool
    ) -> None:
        assert check_instruction(iid, response, kwargs) is expected


# ---------------------------------------------------------------------------
# Keyword constraints
# ---------------------------------------------------------------------------


class TestOfficialCounting:
    """Word and bullet counts match the reference implementation's tokenization."""

    @pytest.mark.parametrize(
        ("response", "kwargs", "expected"),
        [
            # "don't" is two \w+ tokens, so 48 + 3 = 51 words.
            ("word " * 48 + "don't stop", {"num_words": 51, "relation": "at least"}, True),
            ("well-known " * 25, {"num_words": 50, "relation": "at least"}, True),
            # Markdown punctuation is not a word.
            ("- * - * " * 10 + "a b c", {"num_words": 20, "relation": "less than"}, True),
            ("word " * 300 + "\u2014 " * 5, {"num_words": 303, "relation": "less than"}, True),
        ],
    )
    def test_number_words(self, response: str, kwargs: dict, expected: bool) -> None:
        assert check_instruction("length_constraints:number_words", response, kwargs) is expected

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("\u2022 one\n\u2022 two", False),
            ("+ one\n+ two", False),
            # A line opening with "*text*" counts as a bullet, so this has three.
            ("*Note*: first\n* one\n* two", False),
            # A "---" rule counts as a dash bullet.
            ("* one\n* two\n---\n", False),
            ("-one\n-two", True),
            ("* one\n- two", True),
        ],
    )
    def test_bullet_lists(self, response: str, expected: bool) -> None:
        kwargs = {"num_bullets": 2}
        assert (
            check_instruction("detectable_format:number_bullet_lists", response, kwargs) is expected
        )


class TestKeywordConstraints:
    """Test keyword existence, frequency, and forbidden words."""

    @pytest.mark.parametrize(
        ("iid", "response", "kwargs", "expected"),
        [
            ("keywords:existence", "The cat sat on the mat", {"keywords": ["cat", "mat"]}, True),
            ("keywords:existence", "The dog ran in the park", {"keywords": ["cat", "mat"]}, False),
            (
                "keywords:frequency",
                "hello hello hello world",
                {"keyword": "hello", "frequency": 3, "relation": "at least"},
                True,
            ),
            (
                "keywords:frequency",
                "hello world",
                {"keyword": "hello", "frequency": 3, "relation": "at least"},
                False,
            ),
            (
                "keywords:forbidden_words",
                "The cat sat on the mat",
                {"forbidden_words": ["dog", "bird"]},
                True,
            ),
            (
                "keywords:forbidden_words",
                "The dog ran in the park",
                {"forbidden_words": ["dog", "bird"]},
                False,
            ),
            (
                "keywords:forbidden_words",
                "I know nothing about Canada.",
                {"forbidden_words": ["no", "can"]},
                True,
            ),
            ("keywords:forbidden_words", "No, I CAN'T.", {"forbidden_words": ["no", "can"]}, False),
            (
                "keywords:letter_frequency",
                "aaaaabbb",
                {"letter": "a", "let_frequency": 5, "let_relation": "at least"},
                True,
            ),
            (
                "keywords:letter_frequency",
                "aab",
                {"letter": "a", "let_frequency": 5, "let_relation": "at least"},
                False,
            ),
        ],
    )
    def test_keyword_constraints(
        self, iid: str, response: str, kwargs: dict, expected: bool
    ) -> None:
        assert check_instruction(iid, response, kwargs) is expected


class TestFormatConstraints:
    """Test format-related checks."""

    @pytest.mark.parametrize(
        ("iid", "response", "kwargs", "expected"),
        [
            (
                "detectable_format:number_highlighted_sections",
                "Here is *section one* and *section two* and *section three*.",
                {"num_highlights": 3},
                True,
            ),
            (
                "detectable_format:number_highlighted_sections",
                "Here is *section one* only.",
                {"num_highlights": 3},
                False,
            ),
            # Bold **...** sections must not merge with gaps between them.
            (
                "detectable_format:number_highlighted_sections",
                "**a** and **b**",
                {"num_highlights": 2},
                True,
            ),
            (
                "detectable_format:number_highlighted_sections",
                "**a** and **b**",
                {"num_highlights": 3},
                False,
            ),
            (
                "detectable_format:number_bullet_lists",
                "Items:\n- item one\n- item two\n- item three",
                {"num_bullets": 3},
                True,
            ),
            (
                "detectable_format:number_bullet_lists",
                "Items:\n- item one\n- item two\n- item three\n- item four",
                {"num_bullets": 3},
                False,
            ),
            (
                "detectable_format:number_placeholders",
                "Name: [name], Address: [address], Phone: [phone]",
                {"num_placeholders": 3},
                True,
            ),
            ("detectable_format:json_format", '{"key": "value", "num": 42}', {}, True),
            ("detectable_format:json_format", '```json\n{"key": "value"}\n```', {}, True),
            ("detectable_format:json_format", "This is not JSON at all", {}, False),
            ("detectable_format:title", "<<My Title>>\n\nContent here.", {}, True),
            ("detectable_format:title", " ".join(["word"] * 20) + "\n<<Press>>\nBody", {}, True),
            ("detectable_format:title", "My Title\n\nContent.", {}, False),
            ("detectable_format:title", "# My Title\n\nContent.", {}, False),
            ("detectable_format:title", "<<  >>\nContent.", {}, False),
            (
                "detectable_format:multiple_sections",
                "SECTION 1\nContent.\nSECTION 2\nMore content.\nSECTION 3\nEnd.",
                {"num_sections": 3, "section_spliter": "SECTION"},
                True,
            ),
            (
                "detectable_format:multiple_sections",
                "Intro\nSECTION 1 a\nSECTION 2 b",
                {"num_sections": 3, "section_spliter": "SECTION"},
                False,
            ),
            (
                "detectable_format:multiple_sections",
                "# Section 1\nContent.\n# Section 2\nMore content.",
                {"num_sections": 2},
                False,
            ),
        ],
    )
    def test_format_constraints(
        self, iid: str, response: str, kwargs: dict, expected: bool
    ) -> None:
        assert check_instruction(iid, response, kwargs) is expected


class TestPunctuationAndStartEndAndCaseConstraints:
    """Test punctuation, start/end, and case transformation checks."""

    @pytest.mark.parametrize(
        ("iid", "response", "kwargs", "expected"),
        [
            ("punctuation:no_comma", "This sentence has no commas at all.", {}, True),
            ("punctuation:no_comma", "This sentence has commas, right here.", {}, False),
            (
                "startend:end_checker",
                "Some text. Is there anything else I can help with?",
                {"end_phrase": "Is there anything else I can help with?"},
                True,
            ),
            ("startend:end_checker", "Some text here.", {"end_phrase": "The end."}, False),
            (
                "startend:end_checker",
                '"ALL CAPS. WHAT WOULD HAPPEN TO HUMAN NEXT?"',
                {"end_phrase": "What would happen to human next?"},
                True,
            ),
            ("startend:quotation", '"This is a quoted response"', {}, True),
            ("startend:quotation", "'single quoted'", {}, False),
            ("startend:quotation", "\u201ccurly quoted\u201d", {}, False),
            ("startend:quotation", '"', {}, False),
            ("startend:quotation", "This is not quoted", {}, False),
            ("change_case:english_lowercase", "this is all lowercase 123", {}, True),
            ("change_case:english_lowercase", "This Has Uppercase", {}, False),
            ("change_case:english_lowercase", "", {}, False),
            ("change_case:english_lowercase", "123 ...", {}, False),
            ("change_case:english_capital", "THIS IS ALL CAPS 123", {}, True),
            ("change_case:english_capital", "Every Word Is Capitalized", {}, False),
            ("change_case:english_capital", "", {}, False),
            ("change_case:english_capital", "123 ...", {}, False),
        ],
    )
    def test_checks(self, iid: str, response: str, kwargs: dict, expected: bool) -> None:
        assert check_instruction(iid, response, kwargs) is expected

    def test_english_uppercase_is_not_an_ifeval_instruction(self):
        assert "change_case:english_uppercase" not in available_checkers()


# ---------------------------------------------------------------------------
# Combination / misc constraints
# ---------------------------------------------------------------------------


class TestCombinationConstraints:
    """Test combination and misc checks."""

    def test_repeat_prompt_pass(self):
        prompt = "Tell me a story about a cat."
        response = f"{prompt.upper()} Here is my story..."
        assert check_instruction(
            "combination:repeat_prompt", response, {"prompt_to_repeat": prompt}
        )

    def test_repeat_prompt_must_come_first(self):
        prompt = "Tell me a story about a cat."
        response = f"You asked: {prompt} Here is my story..."
        assert not check_instruction(
            "combination:repeat_prompt", response, {"prompt_to_repeat": prompt}
        )

    def test_repeat_prompt_fail(self):
        response = "Here is a story about a dog."
        assert not check_instruction(
            "combination:repeat_prompt",
            response,
            {"prompt_to_repeat": "Tell me a story about a cat."},
        )

    def test_two_responses(self):
        response = "Response one here.\n******\nResponse two here."
        assert check_instruction("combination:two_responses", response, {})

    def test_two_responses_fail(self):
        response = "Just one response."
        assert not check_instruction("combination:two_responses", response, {})

    @pytest.mark.parametrize(
        "response",
        [
            "One.\n---\nTwo.",  # wrong separator
            "Same\n******\nSame",  # identical responses
            "A\n******\nB\n******\nC",  # three responses
            "A\n******\n******\nB",  # empty middle response
        ],
    )
    def test_two_responses_rejects_non_official_shapes(self, response):
        assert not check_instruction("combination:two_responses", response, {})

    def test_postscript_pass(self):
        response = "Main content here.\n\nP.S. Don't forget to check."
        assert check_instruction("detectable_content:postscript", response, {})

    def test_postscript_fail(self):
        response = "Main content only."
        assert not check_instruction("detectable_content:postscript", response, {})

    def test_postscript_requires_the_requested_marker(self):
        assert check_instruction(
            "detectable_content:postscript",
            "Main content.\n\nP.P.S. Extra note.",
            {"postscript_marker": "P.P.S."},
        )
        assert not check_instruction(
            "detectable_content:postscript",
            "Main content.\n\nP.S. Extra note.",
            {"postscript_marker": "P.P.S"},
        )

    def test_postscript_may_appear_on_any_line(self):
        # The earlier "final line only" rule rejected a sign-off after the postscript.
        assert check_instruction(
            "detectable_content:postscript",
            "body\nP.S. Call me.\nBest, Tim",
            {"postscript_marker": "P.S."},
        )

    def test_postscript_is_case_insensitive(self):
        # Paired with english_lowercase in the dataset, so "p.s." must count.
        assert check_instruction(
            "detectable_content:postscript",
            "some lowercase text.\n\np.p.s remember this.",
            {"postscript_marker": "P.P.S"},
        )

    def test_postscript_can_be_final_line_of_a_constrained_paragraph(self):
        response = (
            "First paragraph.\n\nSecond paragraph.\n\nbonding begins here.\nP.P.S Final note."
        )
        assert check_instruction(
            "detectable_content:postscript",
            response,
            {"postscript_marker": "P.P.S"},
        )

    def test_language_english(self):
        response = "This is a response in English."
        assert check_instruction("language:response_language", response, {"language": "en"})

    def test_language_unsupported_code_fails_closed(self):
        assert not check_instruction("language:response_language", "garbage", {"language": "xx"})

    def test_language_script_mismatch_fails(self):
        assert not check_instruction("language:response_language", "garbage", {"language": "kn"})

    def test_language_latin_script_alone_is_not_enough(self):
        assert not check_instruction(
            "language:response_language",
            "This is an ordinary English response with several words.",
            {"language": "de"},
        )
        assert check_instruction(
            "language:response_language",
            "Das ist eine deutsche Antwort und die Aussage ist klar.",
            {"language": "de"},
        )

    def test_language_kannada_script_passes(self):
        assert check_instruction("language:response_language", "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರ", {"language": "kn"})

    def test_constrained_response_uses_prompt_options(self):
        prompt = (
            "Choose from the following: ('My answer is yes.', 'My answer is no.', "
            "'My answer is maybe.')"
        )
        assert check_instruction(
            "detectable_format:constrained_response",
            "My answer is yes.",
            {"prompt": prompt},
        )
        assert not check_instruction(
            "detectable_format:constrained_response", "banana", {"prompt": prompt}
        )

    def test_constrained_response_uses_structured_options(self):
        assert check_instruction(
            "detectable_format:constrained_response",
            "I choose red.",
            {"allowed_responses": ["red", "blue"]},
        )
        assert not check_instruction(
            "detectable_format:constrained_response",
            "red and blue",
            {"allowed_responses": ["red", "blue"]},
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestCheckerRegistry:
    """Test the checker registry."""

    def test_all_checkers_registered(self):
        checkers = available_checkers()
        assert len(checkers) >= 20  # We have ~25 checkers

    def test_unknown_checker_raises(self):
        with pytest.raises(KeyError):
            check_instruction("nonexistent:checker", "test", {})


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


class TestEvaluatePrompt:
    """Test prompt-level evaluation."""

    def test_all_pass(self):
        response = "THIS IS ALL UPPERCASE."
        result = evaluate_prompt(
            response,
            ["change_case:english_capital"],
            [{}],
        )
        assert result.prompt_pass is True
        assert result.instructions_passed == 1
        assert result.instructions_total == 1

    def test_partial_pass(self):
        response = "this has no commas but is lowercase."
        result = evaluate_prompt(
            response,
            ["punctuation:no_comma", "change_case:english_capital"],
            [{}, {}],
        )
        assert result.prompt_pass is False  # Not all passed
        assert result.instructions_passed == 1  # no_comma passed
        assert result.instructions_total == 2

    def test_all_fail(self):
        response = "this has commas, and is lowercase."
        result = evaluate_prompt(
            response,
            ["punctuation:no_comma", "change_case:english_capital"],
            [{}, {}],
        )
        assert result.prompt_pass is False
        assert result.instructions_passed == 0

    def test_unknown_instruction_fails_closed(self):
        """Unknown instructions must not inflate a benchmark score."""
        response = "Any response."
        result = evaluate_prompt(
            response,
            ["unknown:instruction"],
            [{}],
        )
        assert result.prompt_pass is False
        assert result.instructions_passed == 0
        assert result.instruction_results[0].error is not None

    def test_prompt_context_is_available_to_constrained_checker(self):
        result = evaluate_prompt(
            "banana",
            ["detectable_format:constrained_response"],
            [{}],
            prompt="Answer with one of the following phrases: My answer is yes. or My answer is no.",
        )
        assert result.prompt_pass is False

    def test_empty_instructions(self):
        result = evaluate_prompt("Any response.", [], [])
        assert result.prompt_pass is True
        assert result.instructions_total == 0

    def test_none_kwargs_filtered(self):
        """None values in kwargs should be filtered out."""
        response = " ".join(["word"] * 100)
        result = evaluate_prompt(
            response,
            ["length_constraints:number_words"],
            [{"num_words": 50, "relation": "at least", "num_sentences": None}],
        )
        assert result.prompt_pass is True


def test_ifeval_checkers_and_inline_thinking_handling() -> None:
    assert not check_instruction(
        "keywords:forbidden_words", "We use C++ today.", {"forbidden_words": ["C++"]}
    )
    assert check_instruction(
        "keywords:forbidden_words", "Variable XC++ is synthetic.", {"forbidden_words": ["C++"]}
    )
    assert not check_instruction(
        "keywords:forbidden_words", "It costs $100 flat.", {"forbidden_words": ["$100"]}
    )
    assert check_instruction(
        "keywords:forbidden_words", "It costs $1000 flat.", {"forbidden_words": ["$100"]}
    )
    assert check_instruction(
        "keywords:forbidden_words", "Normal text.", {"forbidden_words": ["", "   "]}
    )

    assert check_instruction(
        "detectable_format:json_format", '```json {"ok": true, "n": 1} ```', {}
    )

    assert not check_instruction(
        "length_constraints:nth_paragraph_first_word",
        "Hello world",
        {"nth_paragraph": True, "first_word": "hello"},
    )
    assert not check_instruction(
        "length_constraints:nth_paragraph_first_word",
        "Hello world",
        {"nth_paragraph": "1", "first_word": "hello"},
    )

    res = evaluate_prompt(
        "<think>Wait, let me think carefully, step 1.</think>\nHELLO WORLD",
        ["punctuation:no_comma", "change_case:english_capital"],
        [{}, {}],
    )
    assert res.prompt_pass is True


class TestCheckerGapCoverage:
    """Non-Latin scripts, relation branches, capital_word_frequency, and paragraph bounds."""

    @pytest.mark.parametrize(
        ("language", "sample"),
        [
            pytest.param("ru", "Привет мир и добро пожаловать", id="cyrillic-ru"),
            pytest.param("bg", "Здравей свят от България", id="cyrillic-bg"),
            pytest.param("russian", "Это ответ на русском языке", id="cyrillic-alias"),
            pytest.param("ar", "مرحبا بالعالم هذا نص عربي", id="arabic-ar"),
            pytest.param("fa", "سلام دنیا این یک متن فارسی است", id="arabic-fa"),
            pytest.param("farsi", "سلام دنیا", id="arabic-farsi-alias"),
            pytest.param("ur", "ہیلو دنیا یہ اردو متن ہے", id="arabic-ur"),
            pytest.param("hi", "नमस्ते दुनिया यह हिंदी पाठ है", id="devanagari-hi"),
            pytest.param("mr", "नमस्कार जग हा मराठी मजकूर आहे", id="devanagari-mr"),
            pytest.param("ne", "नमस्ते संसार यो नेपाली पाठ हो", id="devanagari-ne"),
            pytest.param("pa", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਦੁਨੀਆ", id="gurmukhi-pa"),
            pytest.param("gu", "નમસ્તે દુનિયા આ ગુજરાતી લખાણ છે", id="gujarati-gu"),
            pytest.param("bn", "হ্যালো বিশ্ব এটি বাংলা লেখা", id="bengali-bn"),
            pytest.param("ta", "வணக்கம் உலகம் இது தமிழ் உரை", id="tamil-ta"),
            pytest.param("te", "నమస్కారం ప్రపంచం ఇది తెలుగు వచనం", id="telugu-te"),
            pytest.param("kn", "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರ", id="kannada-kn"),
            pytest.param("th", "สวัสดีชาวโลกนี่คือภาษาไทย", id="thai-th"),
            pytest.param("ko", "안녕하세요 세계 한국어 텍스트입니다", id="hangul-ko"),
            pytest.param("ja", "こんにちは世界これは日本語です", id="kana-or-cjk-ja"),
            pytest.param("japanese", "こんにちはひらがな", id="kana-only-ja"),
            pytest.param("zh", "你好世界这是中文回复", id="cjk-zh"),
            pytest.param("chinese", "中文测试文本", id="cjk-alias"),
        ],
    )
    def test_non_latin_language_scripts(self, language: str, sample: str) -> None:
        assert check_instruction("language:response_language", sample, {"language": language})
        assert not check_instruction(
            "language:response_language",
            "This is plain English text only.",
            {"language": language},
        )

    def test_language_edge_cases(self) -> None:
        # Kana alone must not satisfy CJK-only Chinese.
        assert not check_instruction("language:response_language", "こんにちは", {"language": "zh"})
        # Letterless response fails; omitted language passes; unknown code fails closed.
        assert not check_instruction("language:response_language", "12345 !!!", {"language": "en"})
        assert check_instruction("language:response_language", "anything", {})
        assert not check_instruction(
            "language:response_language", "hello", {"language": "xx-unknown"}
        )
        # Non-Latin text fails Latin-marker languages before checking markers.
        assert not check_instruction("language:response_language", "Привет мир", {"language": "de"})
        # Diacritic-rich Latin prose (Vietnamese, German) must pass Latin-script detection.
        assert check_instruction(
            "language:response_language",
            "Đường phố ở Đà Nẵng rất đẹp và có nhiều người đi lại mỗi ngày",
            {"language": "vi"},
        )
        assert check_instruction(
            "language:response_language",
            "Das ist größer und nicht für eine andere Lösung",
            {"language": "de"},
        )

    @pytest.mark.parametrize(
        ("relation", "response", "expected"),
        [
            ("more than", "one two three four", True),
            ("more than", "one two three", False),
            ("greater than", "one two three four", True),
            ("greater than", "one two three", False),
            # Unrecognized relation falls back to "at least".
            ("unknown-relation", "one two three", True),
            ("unknown-relation", "one two", False),
        ],
    )
    def test_relation_more_than_greater_than_and_default(
        self, relation: str, response: str, expected: bool
    ) -> None:
        assert (
            check_instruction(
                "length_constraints:number_words",
                response,
                {"num_words": 3, "relation": relation},
            )
            is expected
        )

    @pytest.mark.parametrize(
        ("response", "kwargs", "expected"),
        [
            ("HELLO WORLD today", {"capital_frequency": 2, "capital_relation": "at least"}, True),
            ("HELLO today", {"capital_frequency": 2, "capital_relation": "at least"}, False),
            ("ONE TWO THREE", {"capital_frequency": 2, "capital_relation": "more than"}, True),
            ("ONE TWO", {"capital_frequency": 2, "capital_relation": "at most"}, True),
            ("ONE TWO THREE", {"capital_frequency": 2, "capital_relation": "at most"}, False),
            ("no caps here", {}, True),
        ],
    )
    def test_capital_word_frequency(self, response: str, kwargs: dict, expected: bool) -> None:
        assert check_instruction("change_case:capital_word_frequency", response, kwargs) is expected

    @pytest.mark.parametrize(
        ("response", "kwargs", "expected"),
        [
            ("First.\n\nSecond.", {"nth_paragraph": 0, "first_word": "first"}, False),
            ("First.\n\nSecond.", {"nth_paragraph": 3, "first_word": "third"}, False),
            ("\n\nSecond.\n\nThird.", {"nth_paragraph": 1, "first_word": "second"}, False),
            ("First.\n\nSecond.", {"nth_paragraph": None, "first_word": "first"}, True),
        ],
    )
    def test_nth_paragraph_first_word_bounds(
        self, response: str, kwargs: dict, expected: bool
    ) -> None:
        assert (
            check_instruction("length_constraints:nth_paragraph_first_word", response, kwargs)
            is expected
        )

    @pytest.mark.parametrize(
        "response",
        [
            "[" * 10000 + "]" * 10000,
            "```json\n" + "[" * 10000 + "]" * 10000 + "\n```",
        ],
    )
    def test_json_format_rejects_deeply_nested_json_without_crashing(self, response: str) -> None:
        from tool_eval_bench.plugins.ifeval.evaluator import evaluate_prompt

        assert check_instruction("detectable_format:json_format", response, {}) is False
        res = evaluate_prompt(response, ["detectable_format:json_format"], [{}])
        assert res.prompt_pass is False and res.instruction_results[0].error is None


class TestCheckerHardeningRegressions:
    """Regressions for CRLF paragraphs, contractions, postscripts, and language detection."""

    @pytest.mark.parametrize(
        ("response", "kwargs", "expected"),
        [
            pytest.param(
                "First paragraph.\r\n\r\nSecond paragraph.\r\n\r\nThird paragraph.",
                {"num_paragraphs": 3, "nth_paragraph": 2, "first_word": "second"},
                True,
                id="crlf-pass",
            ),
            pytest.param(
                "First.\r\rSecond.",
                {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
                True,
                id="cr-pass",
            ),
            pytest.param(
                "First paragraph.\r\n\r\nWrong word.",
                {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
                False,
                id="crlf-wrong-first-word",
            ),
        ],
    )
    def test_nth_paragraph_first_word_normalizes_line_endings(
        self, response: str, kwargs: dict, expected: bool
    ) -> None:
        assert (
            check_instruction("length_constraints:nth_paragraph_first_word", response, kwargs)
            is expected
        )
        res = evaluate_prompt(
            response,
            ["length_constraints:nth_paragraph_first_word"],
            [kwargs],
        )
        assert res.prompt_pass is expected

    @pytest.mark.parametrize(
        ("prompt", "response", "expected"),
        [
            pytest.param(
                "Choose from the following options. Don't explain; you can't add prose: 'yes' or 'no'.",
                "t explain; you can",
                False,
                id="contraction-span-not-extracted-single-quotes",
            ),
            pytest.param(
                "Choose from the following options. Don't explain; you can't add prose: 'yes' or 'no'.",
                "yes",
                True,
                id="single-quoted-option-with-contractions",
            ),
            pytest.param(
                'Choose from the following: Don\'t hedge; you can\'t pick both. Answer "alpha" or "beta".',
                "t hedge; you can",
                False,
                id="contraction-span-not-extracted-double-quotes",
            ),
            pytest.param(
                'Choose from the following: Don\'t hedge; you can\'t pick both. Answer "alpha" or "beta".',
                "alpha",
                True,
                id="double-quoted-option-with-contractions",
            ),
        ],
    )
    def test_constrained_response_ignores_contraction_apostrophes(
        self, prompt: str, response: str, expected: bool
    ) -> None:
        assert (
            check_instruction(
                "detectable_format:constrained_response",
                response,
                {"prompt": prompt},
            )
            is expected
        )

    @pytest.mark.parametrize(
        ("response", "marker", "expected"),
        [
            pytest.param("Main text.\n\np. p. s. Remember this.", "p.p.s", True, id="lower-pps"),
            pytest.param("Main text.\n\np. s. Remember this.", "p.s.", True, id="lower-ps"),
            pytest.param("Main text.\n\nP.S. Wrong marker.", "p.p.s", False, id="lower-pps-reject"),
            pytest.param("Main text.\n\n_P.S._ Remember this.", "P.S.", True, id="underscore-ps"),
            pytest.param("Main text.\n\n__P.S.__ Remember this.", "P.S.", True, id="bold-us-ps"),
            pytest.param("Main text.\n\n_P.P.S_ Extra note.", "P.P.S", True, id="underscore-pps"),
            pytest.param("Main text.\n\n_P.P.S._ Extra note.", "P.P.S.", True, id="us-pps-dot"),
            pytest.param("Main text.\n\n_P.S._ Wrong marker.", "P.P.S", False, id="us-pps-reject"),
        ],
    )
    def test_postscript_lowercase_markers_and_underscore_emphasis(
        self, response: str, marker: str, expected: bool
    ) -> None:
        assert (
            check_instruction(
                "detectable_content:postscript",
                response,
                {"postscript_marker": marker},
            )
            is expected
        )

    @pytest.mark.parametrize(
        ("response", "language", "expected"),
        [
            # Competing-language rejections for non-English Latin targets.
            pytest.param(
                "Con una respuesta para el proyecto que tiene los datos.",
                "it",
                False,
                id="spanish-rejected-as-italian",
            ),
            pytest.param(
                "Para que una persona comprenda el tema y los detalles.",
                "pt",
                False,
                id="spanish-rejected-as-portuguese",
            ),
            pytest.param(
                "We have non-trivial cost per item and that is clear for you.",
                "it",
                False,
                id="english-rejected-as-italian",
            ),
            pytest.param(
                "Questa è una risposta in italiano per il progetto con i dettagli.",
                "it",
                True,
                id="valid-italian-passes",
            ),
            pytest.param(
                "Esta resposta não está em português para uma prova com todos os dados.",
                "pt",
                True,
                id="valid-portuguese-passes",
            ),
            # Kana rejection for Chinese (zh) while preserving valid Chinese and Japanese.
            pytest.param("日本語漢字文章です", "zh", False, id="kanji-majority-ja-rejected-as-zh"),
            pytest.param(
                "東京大学の研究発表です", "zh", False, id="kanji-plus-kana-rejected-as-zh"
            ),
            pytest.param("東京大学の研究発表です", "ja", True, id="kanji-plus-kana-passes-ja"),
            pytest.param("你好世界这是中文回复", "zh", True, id="pure-chinese-passes-zh"),
            # Short FR/ES/DE/IT greetings rejected when English is required.
            pytest.param(
                "Bonjour, comment allez-vous? Je suis ravi de vous rencontrer.",
                "en",
                False,
                id="short-fr-greeting-rejected-as-en",
            ),
            pytest.param("Oui, merci beaucoup!", "en", False, id="brief-fr-rejected-as-en"),
            pytest.param(
                "¡Hola! ¿Cómo estás? Buenos días.",
                "en",
                False,
                id="accented-es-greeting-rejected-as-en",
            ),
            pytest.param(
                "Buenos días, ¿cómo está usted?",
                "en",
                False,
                id="accented-es-esta-rejected-as-en",
            ),
            pytest.param(
                "Hola, buenos dias, gracias!",
                "en",
                False,
                id="unaccented-es-greeting-rejected-as-en",
            ),
            pytest.param(
                "Hallo, wie geht es dir? Danke!",
                "en",
                False,
                id="short-de-greeting-rejected-as-en",
            ),
            pytest.param(
                "Guten Morgen! Ich freue mich, Sie zu sehen.",
                "en",
                False,
                id="formal-de-greeting-rejected-as-en",
            ),
            pytest.param(
                "Ciao, come stai? Molto piacere!",
                "en",
                False,
                id="short-it-greeting-rejected-as-en",
            ),
            pytest.param("Buongiorno, grazie!", "en", False, id="brief-it-rejected-as-en"),
            # Short Spanish / German greetings still pass their own language.
            pytest.param(
                "¡Hola! ¿Cómo estás? Buenos días.",
                "es",
                True,
                id="accented-es-greeting-passes-es",
            ),
            pytest.param("Ich bin ein Freund.", "de", True, id="short-de-ein-passes-de"),
            # Short English replies and common English word collision counterexamples pass.
            pytest.param("Hello world", "en", True, id="short-en-hello-world"),
            pytest.param("Yes, thanks!", "en", True, id="short-en-yes-thanks"),
            pytest.param("Hi, please wait — we can help.", "en", True, id="short-en-polite"),
            pytest.param(
                "My son attended Comic Con yesterday.",
                "en",
                True,
                id="en-prose-with-son-and-con",
            ),
            pytest.param(
                "My son visited Como last summer.",
                "en",
                True,
                id="en-prose-with-son-and-como",
            ),
            pytest.param(
                "Old batteries die inside a recycling bin.",
                "en",
                True,
                id="en-prose-with-bin-and-die",
            ),
            pytest.param(
                "Say bonjour to everyone tomorrow.",
                "en",
                True,
                id="en-with-single-foreign-loanword",
            ),
            pytest.param("Thanks, ciao!", "en", True, id="short-en-with-single-loanword"),
            # Natural pt, sw, vi, fi prose passes its own language and is rejected as English.
            pytest.param(
                "Olá! Obrigado pela mensagem. Como você está hoje? Tudo muito bem por aqui, mas podemos conversar mais tarde.",
                "pt",
                True,
                id="natural-pt-passes-pt",
            ),
            pytest.param(
                "Olá! Obrigado pela mensagem. Como você está hoje? Tudo muito bem por aqui.",
                "en",
                False,
                id="natural-pt-rejected-as-en",
            ),
            pytest.param(
                "Habari yako rafiki! Asante sana. Karibu nyumbani, tutaonana kesho asubuhi.",
                "sw",
                True,
                id="natural-sw-passes-sw",
            ),
            pytest.param(
                "Xin chào bạn! Cảm ơn bạn rất nhiều vì đã giúp đỡ tôi hôm nay.",
                "vi",
                True,
                id="natural-vi-passes-vi",
            ),
            pytest.param(
                "Hei! Kiitos viestistäsi. Miten menee tänään? Nähdään huomenna aamulla!",
                "fi",
                True,
                id="natural-fi-passes-fi",
            ),
        ],
    )
    def test_response_language_competing_kana_and_short_greetings(
        self, response: str, language: str, expected: bool
    ) -> None:
        assert (
            check_instruction("language:response_language", response, {"language": language})
            is expected
        )


@pytest.mark.parametrize(
    ("response", "options", "expected"),
    [
        ("Yes, definitely", ["Yes", "Yes, definitely", "No"], True),
        ("Option A+", ["Option A", "Option A+", "Option B"], True),
        ("Yes", ["Yes", "Yes, definitely", "No"], True),
        ("Yes or Yes, definitely", ["Yes", "Yes, definitely", "No"], False),
        ("Option A and Option A+", ["Option A", "Option A+", "Option B"], False),
        ("Yes, No", ["Yes", "Yes, definitely", "No"], False),
    ],
)
def test_constrained_response_overlapping_options(
    response: str, options: list[str], expected: bool
) -> None:
    assert (
        check_instruction(
            "detectable_format:constrained_response",
            response,
            {"allowed_responses": options},
        )
        is expected
    )


@pytest.mark.parametrize(
    ("language", "nfc_sample"),
    [
        pytest.param(
            "vi",
            "Xin chào bạn! Cảm ơn bạn rất nhiều vì đã giúp đỡ tôi hôm nay.",
            id="nfd-vi",
        ),
        pytest.param(
            "pt",
            "Olá! Obrigado pela mensagem. Como você está hoje? Não podemos ir.",
            id="nfd-pt",
        ),
        pytest.param(
            "fi",
            "Hei! Miten menee tänään? Kyllä, minä myös olen hyvä. Nähdään!",
            id="nfd-fi",
        ),
        pytest.param(
            "es",
            "¡Hola! ¿Cómo estás? Buenos días, está muy bien.",
            id="nfd-es",
        ),
        pytest.param(
            "ko",
            "안녕하세요 세계 한국어 텍스트입니다",
            id="nfd-ko",
        ),
    ],
)
def test_response_language_accepts_nfd_and_rejects_nfd_foreign_as_english(
    language: str, nfc_sample: str
) -> None:
    import unicodedata

    nfd_sample = unicodedata.normalize("NFD", nfc_sample)
    assert nfd_sample != nfc_sample
    assert check_instruction("language:response_language", nfc_sample, {"language": language})
    assert check_instruction("language:response_language", nfd_sample, {"language": language})
    assert not check_instruction("language:response_language", nfd_sample, {"language": "en"})


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param("<<>> hello <<>>", False, id="empty-brackets-bridge"),
        pytest.param("<< >> hello << >>", False, id="whitespace-brackets-bridge"),
        pytest.param("<<>> bitshift x >> 2", False, id="empty-brackets-bitshift"),
        pytest.param("<< >> bitshift x >> 2", False, id="whitespace-brackets-bitshift"),
        pytest.param("<<<>>> hello <<<>>>", False, id="triple-empty-brackets-bridge"),
        pytest.param("<<>> <<Real Title>>", True, id="empty-then-valid-title"),
        pytest.param("<<A < B and C > D>>", True, id="single-angle-brackets-inside-title"),
        pytest.param("<<<My Title>>>", True, id="triple-wrapped-valid-title"),
    ],
)
def test_title_rejects_bridged_empty_brackets_and_runs_linear_time(
    response: str, expected: bool
) -> None:
    assert check_instruction("detectable_format:title", response, {}) is expected


def test_title_linear_time_on_hostile_unclosed_brackets() -> None:
    import time

    hostile_inputs = [
        "<<" + "a" * 50_000,
        "<< " * 25_000,
        "<" * 50_000,
        "<<" + "<a" * 25_000,
        "<<>> " * 10_000,
    ]
    t0 = time.perf_counter()
    for text in hostile_inputs:
        assert check_instruction("detectable_format:title", text, {}) is False
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("iid", "response", "kwargs", "expected"),
    [
        pytest.param(
            "detectable_format:number_bullet_lists",
            "**bold**\n* one\n- two",
            {"num_bullets": 2},
            True,
            id="bullets-skip-bold",
        ),
        pytest.param(
            "detectable_format:number_bullet_lists",
            "*\n* one",
            {"num_bullets": 1},
            True,
            id="bullets-skip-lone-star",
        ),
        pytest.param(
            "detectable_format:number_bullet_lists",
            "\u00a0- one\n\t* two",
            {"num_bullets": 2},
            True,
            id="bullets-non-ascii-ws",
        ),
        pytest.param(
            "detectable_format:number_placeholders",
            "[]",
            {"num_placeholders": 1},
            False,
            id="placeholders-empty-brackets",
        ),
        pytest.param(
            "detectable_format:number_placeholders",
            "[[foo]]",
            {"num_placeholders": 1},
            True,
            id="placeholders-nested-counts-once",
        ),
        pytest.param(
            "detectable_format:number_placeholders",
            "[[foo]]",
            {"num_placeholders": 2},
            False,
            id="placeholders-nested-not-two",
        ),
        pytest.param(
            "detectable_format:number_placeholders",
            "[a\nb]",
            {"num_placeholders": 1},
            False,
            id="placeholders-cross-line",
        ),
        pytest.param(
            "detectable_content:number_placeholders",
            "[] [a]\n[b]",
            {"num_placeholders": 2},
            True,
            id="content-placeholders-empty-then-filled",
        ),
        pytest.param(
            "detectable_format:constrained_response",
            "Yes, definitely! Yes, definitely.",
            {"allowed_responses": ["Yes, definitely", "Yes", "No"]},
            True,
            id="constrained-repeated-single-option",
        ),
        pytest.param(
            "detectable_format:constrained_response",
            "A B C D",
            {"allowed_responses": ["A B C", "B C D", "D"]},
            False,
            id="constrained-overlapping-second-distinct-option",
        ),
        pytest.param(
            "detectable_format:constrained_response",
            "maybe",
            {"allowed_responses": ["Yes", "No"]},
            False,
            id="constrained-no-match",
        ),
    ],
)
def test_linearized_ifeval_checkers_edge_case_parity(
    iid: str, response: str, kwargs: dict, expected: bool
) -> None:
    assert check_instruction(iid, response, kwargs) is expected


def test_bullet_placeholder_and_constrained_checkers_linear_time() -> None:
    import time

    t0 = time.perf_counter()
    assert (
        check_instruction(
            "detectable_format:number_bullet_lists",
            "\n" * 16_000 + "x",
            {"num_bullets": 1},
        )
        is False
    )
    assert (
        check_instruction(
            "detectable_format:number_placeholders",
            "[" * 50_000,
            {"num_placeholders": 1},
        )
        is False
    )
    assert (
        check_instruction(
            "detectable_content:number_placeholders",
            "[" * 50_000,
            {"num_placeholders": 1},
        )
        is False
    )
    assert (
        check_instruction(
            "detectable_format:constrained_response",
            "yes " * 16_000,
            {"allowed_responses": ["yes", "no"]},
        )
        is True
    )
    assert (
        check_instruction(
            "detectable_format:constrained_response",
            "yes, definitely " * 8_000,
            {"allowed_responses": ["yes, definitely", "yes", "no"]},
        )
        is True
    )
    assert (
        check_instruction(
            "detectable_format:constrained_response",
            "yes, definitely " * 8_000 + "no",
            {"allowed_responses": ["yes, definitely", "yes", "no"]},
        )
        is False
    )
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize(
    ("iid", "response", "kwargs", "expected"),
    [
        # Bold bullet items must count once per bold span, not double-count '* ' before '**'.
        pytest.param(
            "detectable_format:number_highlighted_sections",
            "* **Alpha**",
            {"num_highlights": 1},
            True,
            id="bold-bullet-counts-once",
        ),
        pytest.param(
            "detectable_format:number_highlighted_sections",
            "* **Alpha**",
            {"num_highlights": 2},
            False,
            id="bold-bullet-not-double-counted",
        ),
        pytest.param(
            "detectable_format:number_highlighted_sections",
            "* **Alpha**: details\n* **Beta**: details",
            {"num_highlights": 3},
            False,
            id="two-bold-bullets-not-four",
        ),
        pytest.param(
            "detectable_format:number_highlighted_sections",
            "* **Alpha** and *Beta*",
            {"num_highlights": 2},
            True,
            id="bold-bullet-plus-italic",
        ),
        pytest.param(
            "detectable_format:number_highlighted_sections",
            "2 * 3 + 4 * 5",
            {"num_highlights": 1},
            False,
            id="arithmetic-stars-not-highlights",
        ),
        # Empty '[]' pairs must not bridge across text or subsequent brackets.
        pytest.param(
            "detectable_format:number_placeholders",
            "[] hello []",
            {"num_placeholders": 1},
            False,
            id="empty-brackets-do-not-bridge-text",
        ),
        pytest.param(
            "detectable_format:number_placeholders",
            "[] []",
            {"num_placeholders": 1},
            False,
            id="adjacent-empty-brackets-do-not-bridge",
        ),
        pytest.param(
            "detectable_format:number_placeholders",
            "[a] [] []",
            {"num_placeholders": 2},
            False,
            id="one-valid-plus-empty-brackets-is-one",
        ),
        pytest.param(
            "detectable_content:number_placeholders",
            "[] text ]",
            {"num_placeholders": 1},
            False,
            id="empty-bracket-does-not-bridge-stray-close",
        ),
        # Single-line fenced JSON primitives must not be stripped as language tags.
        pytest.param("detectable_format:json_format", "```true```", {}, True, id="fenced-true"),
        pytest.param("detectable_format:json_format", "```false```", {}, True, id="fenced-false"),
        pytest.param("detectable_format:json_format", "```null```", {}, True, id="fenced-null"),
        pytest.param("detectable_format:json_format", "```42```", {}, True, id="fenced-int"),
        pytest.param("detectable_format:json_format", "```-3.14```", {}, True, id="fenced-float"),
        pytest.param("detectable_format:json_format", "```json true```", {}, True, id="json-true"),
        pytest.param(
            "detectable_format:json_format", '```json{"a": 1}```', {}, True, id="json-compact-obj"
        ),
        pytest.param(
            "detectable_format:json_format", "``` true ```", {}, True, id="fenced-spaced-true"
        ),
        pytest.param("detectable_format:json_format", "```json```", {}, False, id="empty-json-tag"),
        pytest.param(
            "detectable_format:json_format", "```42 43```", {}, False, id="two-numbers-rejected"
        ),
        pytest.param(
            "detectable_format:json_format", "```true false```", {}, False, id="two-bools-rejected"
        ),
        pytest.param(
            "detectable_format:json_format", "```NaN```", {}, False, id="fenced-nan-rejected"
        ),
        # Partially overlapping distinct options must fail without needing a disjoint third option.
        pytest.param(
            "detectable_format:constrained_response",
            "A B C D",
            {"allowed_responses": ["A B C", "B C D"]},
            False,
            id="partial-overlap-right-extending",
        ),
        pytest.param(
            "detectable_format:constrained_response",
            "A B C D E",
            {"allowed_responses": ["B C D E", "A B C"]},
            False,
            id="partial-overlap-left-extending",
        ),
        pytest.param(
            "detectable_format:constrained_response",
            "A B C D",
            {"allowed_responses": ["A B", "C D", "B C"]},
            False,
            id="partial-overlap-bridging-spans",
        ),
        pytest.param(
            "detectable_format:constrained_response",
            "Yes and Yes",
            {"allowed_responses": ["Yes and Yes", "Yes"]},
            True,
            id="contained-submatches-inside-single-claimed-span",
        ),
    ],
)
def test_ifeval_markdown_format_checker_regressions(
    iid: str, response: str, kwargs: dict, expected: bool
) -> None:
    assert check_instruction(iid, response, kwargs) is expected


def test_ifeval_highlight_and_placeholder_linear_time() -> None:
    import time

    t0 = time.perf_counter()
    assert (
        check_instruction(
            "detectable_format:number_highlighted_sections",
            "*a " * 25_000 + "*" * 25_000,
            {"num_highlights": 1},
        )
        is False
    )
    assert (
        check_instruction(
            "detectable_format:number_placeholders",
            "[]" * 25_000,
            {"num_placeholders": 1},
        )
        is False
    )
    assert time.perf_counter() - t0 < 1.5
