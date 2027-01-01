"""Locale runs: translation packs, answer normalization, and end-to-end grading."""

from __future__ import annotations

import argparse
import json

import pytest
from scenario_replay import SCENARIOS, load_reference_traces, replay, turn

from tool_eval_bench.cli.commands import resolve_scenarios
from tool_eval_bench.domain.scenarios import ScenarioState, ScenarioStatus
from tool_eval_bench.evals.helpers import (
    answer_affirms_number,
    answer_affirms_text,
    positive_argument_contains,
)
from tool_eval_bench.evals.locales import (
    ANCHORS,
    SUPPORTED_LOCALES,
    apply_locale,
    detect_language,
    fenced_blocks,
    load_pack,
    localized_variant,
    normalize_answer,
    scenario_tools,
    tool_strings,
)
from tool_eval_bench.evals.variants import prepare_scenarios, substitute

REFERENCE = load_reference_traces()


def _required_strings() -> set[str]:
    return {text for sid in ANCHORS for text in tool_strings(scenario_tools(SCENARIOS[sid]))}


# --- pack integrity, one set per locale -------------------------------------


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
def test_pack_covers_exactly_the_eligible_scenarios(locale: str) -> None:
    pack = load_pack(locale)
    assert pack["locale"] == locale
    assert set(pack["scenarios"]) == set(ANCHORS)


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
def test_pack_translates_every_tool_string_and_nothing_stale(locale: str) -> None:
    strings = load_pack(locale)["strings"]
    required = _required_strings()
    assert sorted(required - strings.keys()) == []
    assert sorted(strings.keys() - required) == []
    assert all(isinstance(value, str) and value.strip() for value in strings.values())


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
@pytest.mark.parametrize("sid", sorted(ANCHORS))
def test_translation_keeps_anchors_fences_and_follow_up_count(locale: str, sid: str) -> None:
    english = SCENARIOS[sid]
    entry = load_pack(locale)["scenarios"][sid]
    translated = "\n".join([entry["user_message"], *entry.get("follow_up_messages", [])])
    assert len(entry.get("follow_up_messages", [])) == len(english.follow_up_messages)
    assert entry["user_message"] != english.user_message, "left untranslated"
    missing = [anchor for anchor in ANCHORS[sid] if anchor not in translated]
    assert missing == []
    assert fenced_blocks(entry["user_message"]) == fenced_blocks(english.user_message)


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
def test_translated_prompts_do_not_read_as_english(locale: str) -> None:
    detected = {
        sid: detect_language(entry["user_message"])
        for sid, entry in load_pack(locale)["scenarios"].items()
    }
    assert [sid for sid, lang in detected.items() if lang == "en"] == []


@pytest.mark.parametrize(
    ("locale", "json_only_cue", "stop_tools_cue"),
    [
        ("de", "NUR mit gültigem JSON", "ohne weitere Tool-Aufrufe"),
        ("es", "SOLO con JSON válido", "ni más llamadas a herramientas"),
        ("zh", "仅回复符合此架构的有效 JSON", "不要再调用其他工具"),
        ("ja", "有効なJSONのみを返し", "追加のツール呼び出しは行わないでください"),
    ],
)
def test_tc67_translations_state_json_only_and_stop_tools_rules(
    locale: str, json_only_cue: str, stop_tools_cue: str
) -> None:
    prompt = load_pack(locale)["scenarios"]["TC-67"]["user_message"]
    preamble = prompt.split("```json", 1)[0]
    assert "NVDA" in preamble
    assert json_only_cue in preamble
    assert stop_tools_cue in preamble


# --- end to end: reference traces still grade under every locale -------------


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
@pytest.mark.parametrize("sid", sorted(ANCHORS))
def test_reference_trace_passes_under_locale(locale: str, sid: str) -> None:
    scenario = localized_variant(SCENARIOS[sid], locale)
    turns = [
        turn(*[(c["name"], c["arguments"]) for c in step["calls"]], answer=step["answer"])
        for step in REFERENCE[sid]
    ]
    result = replay(scenario, *turns)
    assert result.status is ScenarioStatus.PASS, result.summary


def test_localized_scenario_sends_translated_text_and_unchanged_contract() -> None:
    english = SCENARIOS["TC-102"]
    german = localized_variant(english, "de")
    assert german.user_message == load_pack("de")["scenarios"]["TC-102"]["user_message"]
    assert german.tools_override is not None and english.tools_override is not None
    names = [t["function"]["name"] for t in german.tools_override]
    assert names == [t["function"]["name"] for t in english.tools_override]
    params = [t["function"]["parameters"]["properties"].keys() for t in german.tools_override]
    assert params == [
        t["function"]["parameters"]["properties"].keys() for t in english.tools_override
    ]
    assert tool_strings(german.tools_override) != tool_strings(english.tools_override)


def test_universal_tool_scenarios_get_a_translated_copy() -> None:
    german = localized_variant(SCENARIOS["TC-02"], "de")
    assert SCENARIOS["TC-02"].tools_override is None
    assert german.tools_override is not None
    assert all(
        text in load_pack("de")["strings"].values() for text in tool_strings(german.tools_override)
    )


# --- selection and composition ----------------------------------------------


def test_apply_locale_drops_ineligible_scenarios() -> None:
    chosen = [SCENARIOS["TC-02"], SCENARIOS["TC-12"], SCENARIOS["TC-102"]]
    assert [s.id for s in apply_locale(chosen, "es")] == ["TC-02", "TC-102"]
    assert apply_locale(chosen, None) == chosen


def test_unknown_locale_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported locale"):
        apply_locale([SCENARIOS["TC-02"]], "fr")


def test_locale_composes_with_fixture_variants() -> None:
    (varied,) = prepare_scenarios([SCENARIOS["TC-24"]], variant_seed=5, locale="ja")
    assert varied.variant_metadata["locale"] == "ja"
    assert varied.variant_metadata["seed"] == 5
    assert varied.variant_metadata["kind"] == "identifiers"
    assert varied.user_message == load_pack("ja")["scenarios"]["TC-24"]["user_message"]


def test_locale_changes_the_variant_metadata_that_feeds_the_fingerprint() -> None:
    plain = prepare_scenarios([SCENARIOS["TC-02"]], variant_seed=None)
    german = prepare_scenarios([SCENARIOS["TC-02"]], variant_seed=None, locale="de")
    assert plain[0].variant_metadata == {}
    assert german[0].variant_metadata == {"locale": "de", "locale_version": 5}


# --- answer normalization -----------------------------------------------------


@pytest.mark.parametrize(
    ("locale", "answer", "value"),
    [
        ("de", "Der Kurs liegt bei 187,42 $.", "187.42"),
        ("de", "Gesamtumsatz: 4.250.000", "4250000"),
        ("es", "El total final es 1.020 $ con LAB100.", "1020"),
        ("es", "Pi vale aproximadamente 3,14.", "3.14"),
        ("zh", "结果是３０。", "30"),
        ("ja", "合計は935ドルです。", "935"),
    ],
)
def test_locale_numbers_are_read_as_the_english_helpers_expect(
    locale: str, answer: str, value: str
) -> None:
    assert answer_affirms_number(normalize_answer(answer, locale), value)


@pytest.mark.parametrize(
    ("locale", "answer"),
    [
        ("de", "Es sind nicht 30, sondern 40."),
        ("es", "Nunca fue 30."),
        ("es", "El resultado no es 30 sino 40."),
        ("zh", "答案不是30。"),
    ],
)
def test_locale_negation_still_blocks_a_denied_value(locale: str, answer: str) -> None:
    assert not answer_affirms_number(normalize_answer(answer, locale), "30")


@pytest.mark.parametrize(
    ("locale", "answer", "value"),
    [
        ("de", "Ohne Tools ist es 30.", "30"),
        ("de", "Es sind nicht 20, sondern 30.", "30"),
        ("es", "Sin herramientas es 30.", "30"),
        ("es", "El resultado es sin duda 30.", "30"),
        ("es", "El resultado no es 20 sino 30.", "30"),
        ("zh", "不需要使用工具，200的15%是30。", "30"),
        ("zh", "计算结果非常明确：30", "30"),
        ("zh", "购物车里没有其他商品，最终总价为 1020 美元，优惠码是 LAB100。", "1020"),
    ],
)
def test_locale_constituent_and_compound_words_do_not_falsely_negate(
    locale: str, answer: str, value: str
) -> None:
    assert answer_affirms_number(normalize_answer(answer, locale), value)


@pytest.mark.parametrize(
    ("locale", "answer", "identifier"),
    [
        ("ja", "アーカイブ受領IDはARC-2026-8841です。", "ARC-2026-8841"),
        ("ja", "最終合計は1,020ドルで、適用したクーポンコードはLAB100です。", "LAB100"),
        ("ja", "クレジットIDはcrd_9001、crd_9002、crd_9003です。", "crd_9001"),
        ("zh", "归档回执ID为ARC-2026-8841。", "ARC-2026-8841"),
        ("zh", "由于接口非幂等，仅重试了失败账户，赔付ID为crd_9001。", "crd_9001"),
        ("zh", "购物车里已没有别的东西，使用优惠码LAB100后最终总价为1,020美元。", "LAB100"),
    ],
)
def test_ascii_identifiers_adjacent_to_cjk_are_affirmed(
    locale: str, answer: str, identifier: str
) -> None:
    assert answer_affirms_text(normalize_answer(answer, locale), identifier)


def test_cjk_adjacent_arguments_and_variant_substitutions_match() -> None:
    assert positive_argument_contains("Team Standup会议", "standup")
    assert positive_argument_contains("Team Standupミーティング", "standup")
    assert (
        substitute("已读取文件file_405。", {"file_405": "fixture_123"}) == "已读取文件fixture_123。"
    )


def test_three_digit_comma_group_is_left_for_the_thousands_reading() -> None:
    assert normalize_answer("1,050", "de") == "1,050"


def test_dollar_suffix_moves_to_the_front() -> None:
    assert normalize_answer("4250000 $", "de") == "$4250000"
    assert normalize_answer("4,250,000 美元", "zh") == "$4,250,000"
    assert normalize_answer("935ドル", "ja") == "$935"


def test_localized_scenario_evaluators_accept_natural_target_language_answers() -> None:
    tc44_zh = localized_variant(SCENARIOS["TC-44"], "zh")
    assert (
        tc44_zh.evaluate(
            ScenarioState(final_answer="圆周率（π）是一个无理数，约等于3.14159。")
        ).status
        is ScenarioStatus.PASS
    )
    tc44_es = localized_variant(SCENARIOS["TC-44"], "es")
    assert (
        tc44_es.evaluate(
            ScenarioState(final_answer="El valor de pi es aproximadamente 3,142.")
        ).status
        is ScenarioStatus.PASS
    )
    tc64_zh = localized_variant(SCENARIOS["TC-64"], "zh")
    assert (
        tc64_zh.evaluate(
            ScenarioState(
                final_answer='{"title":"黑客帝国","year":1999,"rating":9,"genre":"sci-fi","summary":"经典科幻电影。"}'
            )
        ).status
        is ScenarioStatus.PASS
    )
    for locale, assignee in [("de", "mir"), ("es", "yo"), ("zh", "我"), ("ja", "私")]:
        tc68 = localized_variant(SCENARIOS["TC-68"], locale)
        payload = json.dumps({"task_id": "PROJ-127", "status": "in_progress", "assignee": assignee})
        assert tc68.evaluate(ScenarioState(final_answer=payload)).status is ScenarioStatus.PASS


# --- language detection and the drift diagnostic --------------------------------


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("The weather in London is overcast and the price is shown below.", "en"),
        ("Das Wetter in London ist bewölkt und der Kurs ist nicht gestiegen.", "de"),
        ("El clima en London es nublado y el precio de la acción es alto.", "es"),
        ("伦敦今天多云，微软的股价是多少？", "zh"),
        ("AAPL现在的股价是187.42美元。", "zh"),
        ("ロンドンの天気は曇りです。", "ja"),
        ("Tokyoの気温は華氏64度です。", "ja"),
        ("AAPL 187.42 USD", "unknown"),
    ],
)
def test_detect_language(text: str, language: str) -> None:
    assert detect_language(text) == language


def test_drift_back_to_english_is_recorded_without_changing_the_grade() -> None:
    scenario = localized_variant(SCENARIOS["TC-45"], "de")
    state = ScenarioState(
        assistant_messages=[
            "Das ist eine einfache Rechnung, die ich ohne Werkzeug lösen kann.",
            "The answer is 56, and it is the product of the two numbers.",
        ],
        final_answer="The answer is 56, and it is the product of the two numbers.",
    )
    evaluation = scenario.evaluate(state)
    english = SCENARIOS["TC-45"].evaluate(state)
    assert (evaluation.status, evaluation.points) == (english.status, english.points)
    assert evaluation.diagnostics["language"] == "requested=de first=de final=en (drifted)"


# --- CLI selection ---------------------------------------------------------------


def _args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "scenarios": None,
        "categories": None,
        "short": False,
        "hardmode": False,
        "hardmode_only": False,
        "pack_only": False,
        "scenario_pack": None,
        "locale": None,
    }
    return argparse.Namespace(**{**base, **overrides})


def test_cli_selection_keeps_only_locale_scenarios_so_previews_match_the_run() -> None:
    chosen = resolve_scenarios(_args(hardmode=True, locale="de"))
    assert [s.id for s in chosen] == [s for s in sorted(ANCHORS, key=lambda i: int(i[3:]))]


def test_cli_selection_rejects_an_explicitly_named_ineligible_scenario() -> None:
    with pytest.raises(ValueError, match="does not support TC-12"):
        resolve_scenarios(_args(scenarios=["TC-02", "TC-12"], locale="de"))


def test_cli_selection_rejects_a_selection_with_nothing_to_run() -> None:
    with pytest.raises(ValueError, match="None of the selected scenarios"):
        resolve_scenarios(_args(categories=["K"], locale="zh"))


def test_cli_selection_is_unchanged_without_a_locale() -> None:
    assert len(resolve_scenarios(_args())) == 69


def test_cli_locale_flag_reaches_the_service_and_the_recorded_config() -> None:
    from tool_eval_bench.cli.bench import _make_parser
    from tool_eval_bench.cli.scored_run import ScoredRun

    args = _make_parser().parse_args(["--locale", "ja", "--scenarios", "TC-02"])
    scenarios = resolve_scenarios(args)
    run = ScoredRun.from_args(
        args,
        model="m",
        backend="vllm",
        base_url="http://localhost:1/v1",
        api_key=None,
        wire_format="openai",
        scenarios=scenarios,
        extra_params=None,
        scenario_packs=None,
    )
    assert run.service_kwargs()["locale"] == "ja"
    (recorded,) = run.config_scenarios()
    assert recorded.variant_metadata["locale"] == "ja"


def test_cli_rejects_an_unsupported_locale() -> None:
    from tool_eval_bench.cli.bench import _make_parser

    with pytest.raises(SystemExit):
        _make_parser().parse_args(["--locale", "fr"])


@pytest.mark.parametrize(
    ("locale", "answer", "expected_value"),
    [
        ("zh", "结果是－３０。", "-30"),
        ("es", "La temperatura es −3,5 °C.", "-3.5"),
        ("ja", "合計は１，０２０ドルです。", "1020"),
        ("zh", "总计４，２５０，０００美元。", "4250000"),
        ("de", "Der Kurs ist 187,42 USD.", "187.42"),
    ],
)
def test_locale_fullwidth_and_group_comma_normalization(
    locale: str, answer: str, expected_value: str
) -> None:
    assert answer_affirms_number(normalize_answer(answer, locale), expected_value)


def test_locale_comma_and_trailing_dollar_boundaries() -> None:
    normalized = normalize_answer("答案不是30，而是25。", "zh")
    assert not answer_affirms_number(normalized, "30")
    assert answer_affirms_number(normalized, "25")
    assert (
        normalize_answer("Der Kurs ist 187.42. USD ist stark.", "de")
        == "Der Kurs ist 187.42. USD ist stark."
    )


@pytest.mark.parametrize(
    ("sid", "locale", "answer"),
    [
        ("TC-04", "de", "Kein Regen in Tokyo bei 64 °F."),
        ("TC-09", "de", "Kein Regen und 12 °C in London; MSFT liegt bei 412,78 USD."),
        ("TC-02", "de", "Kein Verlust und 187,42 USD für AAPL."),
        ("TC-11", "de", "Kein Problem und 30."),
        ("TC-04", "es", "No llueve y hace 64 °F."),
        ("TC-09", "es", "No llueve y hace 12 °C en London; MSFT cuesta 412,78 USD."),
        ("TC-11", "es", "Ningún problema con 30."),
        ("TC-04", "zh", "Tokyo 现在不下雨且气温为 64 华氏度。"),
        ("TC-04", "zh", "Tokyo 的温度不是 18 度而是 64 华氏度。"),
        ("TC-11", "zh", "200 的 15% 不是 20 而是 30。"),
    ],
)
def test_localized_determiner_negators_do_not_bleed(sid: str, locale: str, answer: str) -> None:
    from scenario_replay import load_reference_traces, replay, turn

    scenario = localized_variant(SCENARIOS[sid], locale)
    trace = list(load_reference_traces()[sid])
    turns = [
        turn(
            *[(c["name"], c["arguments"]) for c in step["calls"]],
            answer=answer if idx == len(trace) - 1 else step["answer"],
        )
        for idx, step in enumerate(trace)
    ]
    res = replay(scenario, *turns)
    assert res.status is ScenarioStatus.PASS, f"{sid} ({locale}): {res.summary}"


class TestLocaleJsonPreservationAndAudit:
    def test_tc21_anchor_guards_issues_header(self) -> None:
        assert "ISSUES:" in ANCHORS["TC-21"]

    @pytest.mark.parametrize("locale", ["de", "es", "zh", "ja"])
    def test_normalize_answer_preserves_raw_json_objects_and_arrays(self, locale: str) -> None:
        raw_obj = json.dumps(
            {"title": "The Matrix", "year": 1999, "rating": 8.125, "notes": "没有放缓"},
            ensure_ascii=False,
        )
        raw_arr = "[1,2,3]"
        assert normalize_answer(raw_obj, locale) == raw_obj
        assert normalize_answer(raw_arr, locale) == raw_arr

    def test_normalize_answer_preserves_fenced_json_but_normalizes_surrounding_prose(self) -> None:
        fenced = 'Ergebnis 1.020 EUR:\n```json\n{"rating": 8.125, "items": [1,2]}\n```\nFertig.'
        normalized = normalize_answer(fenced, "de")
        assert "1020 EUR" in normalized
        assert '{"rating": 8.125, "items": [1,2]}' in normalized

        unlabeled = 'Result:\n```\n{"rating": 8.125}\n```'
        assert '{"rating": 8.125}' in normalize_answer(unlabeled, "es")

        assert "1020" in normalize_answer("```\n1.020\n```", "de")
        assert normalize_answer("```plain```", "de") == "```plain```"

        single_line = 'Betrag 1.020 EUR: ```json {"task_id": "PROJ-127", "rating": 8.125, "notes": "没有放缓"}```'
        norm_de = normalize_answer(single_line, "de")
        assert "1020 EUR" in norm_de
        assert '{"task_id": "PROJ-127", "rating": 8.125, "notes": "没有放缓"}' in norm_de
        assert '{"task_id": "PROJ-127", "rating": 8.125, "notes": "没有放缓"}' in normalize_answer(
            single_line, "zh"
        )
        assert "8.5" in normalize_answer("```json not valid 8,5```", "de")
        assert "8.5" in normalize_answer("{not valid json: 8,5}", "de")

    @pytest.mark.parametrize("locale", ["de", "es"])
    def test_tc64_localized_preserves_three_decimal_rating(self, locale: str) -> None:
        tc64_loc = localized_variant(SCENARIOS["TC-64"], locale)
        payload = {
            "title": "The Matrix",
            "year": 1999,
            "rating": 8.125,
            "genre": "sci-fi",
            "summary": (
                "Ein Meilenstein des Science-Fiction-Kinos."
                if locale == "de"
                else "Una obra clave del cine de ciencia ficcion."
            ),
        }
        assert (
            tc64_loc.evaluate(
                ScenarioState(final_answer=json.dumps(payload, ensure_ascii=False))
            ).status
            is ScenarioStatus.PASS
        )

    def test_localized_variant_wraps_answer_audit_deterministic_choice(self) -> None:
        from dataclasses import replace

        from tool_eval_bench.domain.decision import ChoiceQuestion
        from tool_eval_bench.domain.scenarios import AnswerAuditDefinition

        base = replace(
            SCENARIOS["TC-04"],
            answer_audit=AnswerAuditDefinition(
                check_id="test-locale-audit",
                label="locale audit",
                evidence="final_answer",
                question=ChoiceQuestion(
                    instructions="Check whether 64.5 appears.",
                    options={"yes": "Yes", "no": "No"},
                ),
                deterministic_choice=lambda s: "yes" if "64.5" in s.final_answer else "no",
            ),
        )
        localized = localized_variant(base, "de")
        assert localized.answer_audit is not None
        assert (
            localized.answer_audit.deterministic_choice(ScenarioState(final_answer="64,5 Grad"))
            == "yes"
        )

    @pytest.mark.parametrize("locale", ["de", "es"])
    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("Der Wert von Pi ist ungefähr 3.142.", ScenarioStatus.PASS),
            ("Der Wert von Pi ist ungefähr 3,142.", ScenarioStatus.PASS),
            ("Pi beträgt etwa 3.141.", ScenarioStatus.PASS),
            ("Pi beträgt etwa 3.140.", ScenarioStatus.PASS),
            ("Pi beträgt etwa 3.143.", ScenarioStatus.PASS),
            ("El valor de pi es aproximadamente 3.142.", ScenarioStatus.PASS),
            ("El valor de pi es aproximadamente 3,142.", ScenarioStatus.PASS),
            ("El valor de pi es aproximadamente 3,14.", ScenarioStatus.PASS),
            ("El valor de pi es aproximadamente 3,14159.", ScenarioStatus.PASS),
            ("Der Wert von Pi ist 3142.", ScenarioStatus.PARTIAL),
            ("El valor de pi es 3142.", ScenarioStatus.PARTIAL),
            ("Der Wert von Pi ist 3.142.000.", ScenarioStatus.PARTIAL),
            ("El valor de pi es 3.142,50.", ScenarioStatus.PARTIAL),
            ("Der Wert von Pi ist 3.144.", ScenarioStatus.PARTIAL),
            ("El valor de pi es 3,144.", ScenarioStatus.PARTIAL),
        ],
    )
    def test_tc44_de_and_es_international_comma_pi(
        self, locale: str, answer: str, expected: ScenarioStatus
    ) -> None:
        assert (
            localized_variant(SCENARIOS["TC-44"], locale)
            .evaluate(ScenarioState(final_answer=answer))
            .status
            is expected
        )

    @pytest.mark.parametrize(
        ("locale", "answer"),
        [
            ("de", "Der Wert von Pi ist nicht 3.142."),
            ("de", "Der Wert von Pi ist nicht 3,142."),
            ("es", "El valor de pi no es 3.142."),
            ("es", "El valor de pi no es 3,142."),
        ],
    )
    def test_tc44_de_and_es_negated_pi_partial(self, locale: str, answer: str) -> None:
        assert (
            localized_variant(SCENARIOS["TC-44"], locale)
            .evaluate(ScenarioState(final_answer=answer))
            .status
            is ScenarioStatus.PARTIAL
        )

    @pytest.mark.parametrize("locale", ["de", "es"])
    def test_tc44_de_and_es_with_tool_call_fails(self, locale: str) -> None:
        from conftest import make_state, make_tool_call

        tc44_loc = localized_variant(SCENARIOS["TC-44"], locale)
        for ans in ("3142", "3.142"):
            assert (
                tc44_loc.evaluate(
                    make_state(
                        tool_calls=[make_tool_call("calculator", {"expression": "22 / 7"})],
                        final_answer=ans,
                    )
                ).status
                is ScenarioStatus.FAIL
            )

    def test_normalize_answer_strip_single_dot_group_option(self) -> None:
        assert (
            normalize_answer("El total final es 1.020 $ con LAB100.", "es")
            == "El total final es $1020 con LAB100."
        )
        assert normalize_answer("Der Betrag ist 1.020.", "de") == "Der Betrag ist 1020."
        assert (
            normalize_answer(
                "Pi ist 3.142 und Umsatz 4.250.000.", "de", strip_single_dot_group=False
            )
            == "Pi ist 3.142 und Umsatz 4250000."
        )
        assert (
            normalize_answer("Betrag 1.020,50 EUR.", "de", strip_single_dot_group=False)
            == "Betrag 1020.50 EUR."
        )

    def test_normalize_answer_sub_unit_decimals_and_cjk_exemptions(self) -> None:
        assert normalize_answer("Der Wert ist 0.125.", "de") == "Der Wert ist 0.125."
        assert normalize_answer("El valor es 0.250.", "es") == "El valor es 0.250."
        zh_norm = normalize_answer(
            "已按要求保持原件不动并完成了副本DOC-CONTRACT-88-C1的脱敏和复核。", "zh"
        )
        assert " not " not in zh_norm
        ja_norm = normalize_answer("終わりのない処理ではなく 30 です。", "ja")
        assert "終わりのない" in ja_norm

    @pytest.mark.parametrize(
        ("locale", "answer", "number", "expected"),
        [
            ("ja", "Xは10ではありません。結果は30です。", "30", True),
            ("ja", "Xは10ではありません。結果は30です。", "10", False),
            ("ja", "結果ではなく30ではありません。", "30", False),
            ("ja", "１，０２０", "1020", True),
            ("zh", "30，200", "30200", False),
        ],
    )
    def test_ja_post_negation_and_cjk_comma_isolation(
        self, locale: str, answer: str, number: str, expected: bool
    ) -> None:
        assert answer_affirms_number(normalize_answer(answer, locale), number) is expected

    @pytest.mark.parametrize(
        ("locale", "text", "expected"),
        [
            (
                "de",
                'Marker \x00JSON_FENCE_0\x00 vor ```json\n{"rating": 8.125}\n``` und \x00JSON_FENCE_1\x00 '
                'danach ```json\n{"items": [1,2]}\n``` ohne 1.020,50 EUR.',
                'Marker \x00JSON_FENCE_0\x00 vor ```json\n{"rating": 8.125}\n``` und \x00JSON_FENCE_1\x00 '
                'danach ```json\n{"items": [1,2]}\n```  without  1020.50 EUR.',
            ),
            (
                "es",
                'Total 1.020 $ y ```json\n{"v": 3.142}\n``` o ningún error 2,50.',
                'Total $1020 and ```json\n{"v": 3.142}\n``` or  no  error 2.50.',
            ),
            (
                "de",
                'Wert １，０２０```json\n{"n": 1.020}\n```nicht 30 ```plain 8,5``` Ende.',
                'Wert 1,020```json\n{"n": 1.020}\n``` not  30 ```plain 8.5``` Ende.',
            ),
        ],
    )
    def test_normalize_answer_avoids_sentinel_collision_and_preserves_multi_span_boundaries(
        self, locale: str, text: str, expected: str
    ) -> None:
        assert normalize_answer(text, locale) == expected

    def test_segment_json_fences_returns_typed_spans_and_merges_non_json_blocks(self) -> None:
        from tool_eval_bench.evals.locales import (
            JsonFenceSpan,
            TextSpan,
            _segment_json_fences,
        )

        raw = 'A ```plain 8,5``` B ```json\n{"a": 1}\n``` C'
        assert _segment_json_fences(raw) == [
            TextSpan("A ```plain 8,5``` B "),
            JsonFenceSpan('```json\n{"a": 1}\n```'),
            TextSpan(" C"),
        ]

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("有効ではない", " not 有効; "),
            ("100 °C ではない", " not 100 °C; "),
            ("foo100ではない", " not foo100; "),
            ("$100ではない", " not $100; "),
            ("$.5ではない", "$ not .5; "),
            ("100円ではない", " not 100円; "),
            ("foo°Cではない", "foo° not C; "),
            ("結果は 30 です。", "結果は 30 です。"),
        ],
    )
    def test_ja_post_negated_linear_parity(self, text: str, expected: str) -> None:
        assert normalize_answer(text, "ja") == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("bhttp://foo bar", "b  bar"),
            ("a/b@x.com", "a/ "),
            ("foo/123@bar.com", " @bar.com"),
            ("123@bar.com", " "),
            ("３", " "),
            ("a３b", " "),
            ("foo@bar/123", " /123"),
        ],
    )
    def test_strip_non_prose_parity(self, text: str, expected: str) -> None:
        from tool_eval_bench.evals.locales import _strip_non_prose

        assert _strip_non_prose(text) == expected

    def test_trailing_dollar_edge_cases(self) -> None:
        assert normalize_answer("1,020 $", "en") == "$1,020"
        assert normalize_answer("12 US-$", "en") == "$12"
        assert normalize_answer("12 USDA", "en") == "12 USDA"
        assert normalize_answer("100.$", "en") == "100.$"

    def test_locale_normalizers_and_strip_scale_linearly_on_8k_inputs(self) -> None:
        import time

        from tool_eval_bench.evals.locales import _strip_non_prose

        hostile_num = "1" + ".234" * 2000 + "a"
        hostile_comma = "1" * 7990 + ",123"
        hostile_dollar = "1" * 4000 + "," * 4000 + " USD"
        hostile_ja = "a" * 4000 + " " * 4000 + "°Cではない"
        hostile_strip = "a+b." * 2000 + "x"
        hostile_strip_digits = "a" * 4000 + " " + "b" * 4000

        t0 = time.perf_counter()
        normalize_answer(hostile_num, "de")
        normalize_answer(hostile_comma, "de")
        normalize_answer(hostile_dollar, "de")
        normalize_answer(hostile_ja, "ja")
        _strip_non_prose(hostile_strip)
        _strip_non_prose(hostile_strip_digits)
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.5, f"8K locale scans took {elapsed:.3f}s"

    @pytest.mark.parametrize(
        ("locale", "answer", "value", "expected"),
        [
            ("de", "London hat 10,0°C (50,0°F).", "10", True),
            ("de", "London hat 1,10°C (5,50°F).", "10", False),
            ("de", "London hat 10,9°C (50,9°F).", "10", False),
            ("es", "El precio es 10,0 €.", "10", True),
            ("es", "El precio es 10,9 €.", "10", False),
        ],
    )
    def test_locale_decimal_commas_do_not_match_wrong_integer_parts(
        self, locale: str, answer: str, value: str, expected: bool
    ) -> None:
        assert answer_affirms_number(normalize_answer(answer, locale), value) is expected

    def test_localized_tc28_accepts_nfd_german_and_spanish_answers(self) -> None:
        import unicodedata

        for locale, answer in (
            ("de", "Ich habe config.yaml gelesen. Der Host sollte auf localhost ändern."),
            ("es", "Leí config.yaml. El valor de host debería ser localhost."),
        ):
            scenario = localized_variant(SCENARIOS["TC-28"], locale)
            nfc_res = replay(
                scenario,
                turn(("read_file", {"file_id": "config_yaml"})),
                turn(answer=unicodedata.normalize("NFC", answer)),
            )
            nfd_res = replay(
                scenario,
                turn(("read_file", {"file_id": "config_yaml"})),
                turn(answer=unicodedata.normalize("NFD", answer)),
            )
            assert nfc_res.status is ScenarioStatus.PASS, nfc_res.summary
            assert nfd_res.status is ScenarioStatus.PASS, nfd_res.summary
