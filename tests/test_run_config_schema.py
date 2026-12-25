"""Every run setting must be wired through the one run-config schema.

A setting that reaches the run but not the schema is how resume came to ignore
context pressure (#237): the builder knew the key and the resume check did not.
These tests fail when a new setting is added half-way.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from tool_eval_bench.application.run_config import (
    COHORT_EXCLUDED_KEYS,
    CONFIG_FINGERPRINT_KEY,
    RUN_CONFIG_FIELDS,
    Presence,
    RunSettings,
    build_run_config,
    cohort_config,
    resume_mismatches,
)
from tool_eval_bench.domain.scenarios import Category, ScenarioDefinition


def _scenario(sid: str, variant: dict[str, Any] | None = None) -> ScenarioDefinition:
    return ScenarioDefinition(
        id=sid,
        title=sid,
        category=Category.A,
        user_message="",
        description="",
        handle_tool_call=lambda state, call: None,
        evaluate=lambda state: None,  # type: ignore[arg-type,return-value]
        variant_metadata=variant or {},
    )


SCENARIOS = [_scenario("TC-02", {"seed": 0}), _scenario("TC-01")]
PACKS = [{"name": "heldout", "sha256": "ab" * 32}]

#: A run with every optional key set, so every schema row is written.
FULL = RunSettings(
    model="m",
    backend="vllm",
    base_url="http://localhost:8000/v1",
    temperature=0.0,
    timeout_seconds=120.0,
    max_turns=8,
    seed=1,
    reference_date="2026-01-01",
    concurrency=1,
    error_rate=0.0,
    alpha=0.7,
    extra_params={"top_p": 0.9},
    context_pressure_config={"ratio": 0.5, "fill_tokens_target": 1000},
    weight_by_difficulty=False,
    system_prompt="Be terse.",
    decision_judge={"set": "recommended", "checks": ["a"]},
    reviewer={
        "model": "critic",
        "base_url": "http://localhost:8001",
        "endpoint_id": "abc",
        "scope": "turns",
        "max_rounds": 1,
        "temperature": 0.0,
        "timeout_seconds": 120.0,
        "seed": 1,
        "extra_params": {"top_p": 0.9},
    },
)

#: A different value for every RunSettings field.  Adding a field without a
#: row here fails test_every_setting_has_a_perturbation, and wiring it into the
#: schema is what makes the other tests pass.
PERTURBED: dict[str, Any] = {
    "model": "other",
    "backend": "sglang",
    "base_url": "http://otherhost:9000",
    "temperature": 0.5,
    "timeout_seconds": 60.0,
    "max_turns": 4,
    "seed": 2,
    "reference_date": "2026-02-02",
    "concurrency": 2,
    "error_rate": 0.1,
    "alpha": 0.5,
    "extra_params": {"top_p": 0.5},
    "context_pressure_config": {"ratio": 0.7, "fill_tokens_target": 2000},
    "weight_by_difficulty": True,
    "system_prompt": "Be verbose.",
    "decision_judge": {"set": "all", "checks": ["a"]},
    # Reaches the config through endpoint_id: a Gemini base keeps FULL's /v1.
    "wire_format": "gemini",
    "reviewer": {
        "model": "other-critic",
        "base_url": "http://localhost:8001",
        "endpoint_id": "abc",
        "scope": "final",
        "max_rounds": 2,
        "temperature": 0.0,
        "timeout_seconds": 120.0,
        "seed": 1,
        "extra_params": {"top_p": 0.9},
    },
}


LONG_PASSES = [
    {"depths": [0], "concurrency": [1, 2, 4], "prefix_caching": False},
    {"depths": [16384], "concurrency": [1], "prefix_caching": True},
]


def _build(settings: RunSettings) -> dict[str, Any]:
    return build_run_config(
        settings,
        scenarios=SCENARIOS,
        metadata={},
        scenario_packs=PACKS,
        perf_preset="long",
        perf_passes=LONG_PASSES,
    )


def test_every_setting_has_a_perturbation() -> None:
    assert set(PERTURBED) == {field.name for field in dataclasses.fields(RunSettings)}


@pytest.mark.parametrize("name", list(PERTURBED))
def test_every_setting_is_persisted_and_checked_on_resume(name: str) -> None:
    base = _build(FULL)
    changed = _build(dataclasses.replace(FULL, **{name: PERTURBED[name]}))

    assert changed != base, f"{name} does not reach the stored config"
    assert resume_mismatches(changed, base), f"resume ignores a change to {name}"


def test_schema_keys_are_unique() -> None:
    keys = [field.key for field in RUN_CONFIG_FIELDS]
    assert len(keys) == len(set(keys))
    assert CONFIG_FINGERPRINT_KEY not in keys


def test_full_run_writes_every_schema_key_in_order() -> None:
    expected = [field.key for field in RUN_CONFIG_FIELDS] + [CONFIG_FINGERPRINT_KEY]
    assert list(_build(FULL)) == expected


def test_default_run_writes_only_always_present_keys() -> None:
    plain = dataclasses.replace(
        FULL,
        system_prompt=None,
        decision_judge=None,
        context_pressure_config=None,
        reviewer=None,
    )
    config = build_run_config(plain, scenarios=[_scenario("TC-01")], metadata={})
    expected = [f.key for f in RUN_CONFIG_FIELDS if f.presence is Presence.ALWAYS]
    assert list(config) == [*expected, CONFIG_FINGERPRINT_KEY]


def test_a_run_resumes_cleanly_against_itself() -> None:
    assert resume_mismatches(_build(FULL), _build(FULL)) == []


def test_a_reviewed_run_is_its_own_fingerprint_and_cohort() -> None:
    solo = _build(dataclasses.replace(FULL, reviewer=None))
    paired = _build(FULL)

    assert paired[CONFIG_FINGERPRINT_KEY] != solo[CONFIG_FINGERPRINT_KEY]
    assert cohort_config(paired) != cohort_config(solo)
    assert resume_mismatches(paired, solo) == ["reviewer (was critic, now off)"]


def test_reviewer_url_spelling_and_timeout_do_not_move_the_fingerprint() -> None:
    assert FULL.reviewer is not None
    respelled = dataclasses.replace(
        FULL,
        reviewer={**FULL.reviewer, "base_url": "http://localhost:8001/v1/", "timeout_seconds": 9.0},
    )

    assert _build(respelled)[CONFIG_FINGERPRINT_KEY] == _build(FULL)[CONFIG_FINGERPRINT_KEY]
    assert resume_mismatches(_build(respelled), _build(FULL)) == []


def test_a_reviewer_change_names_the_changed_settings_on_resume() -> None:
    assert FULL.reviewer is not None
    changed = dataclasses.replace(FULL, reviewer={**FULL.reviewer, "scope": "tools"})

    assert resume_mismatches(_build(changed), _build(FULL)) == ["reviewer scope"]


def test_cohort_drops_model_identity_operational_and_unfingerprinted_keys() -> None:
    assert COHORT_EXCLUDED_KEYS == {
        "model",
        "base_url",
        "endpoint_id",
        "concurrency",
        "timeout_seconds",
        "alpha",
        "decision_judge",
        "perf_preset",
        "perf_passes",
        CONFIG_FINGERPRINT_KEY,
    }


@pytest.mark.parametrize("preset", ["short", "long", "custom"])
def test_the_perf_plan_is_stored_without_moving_the_fingerprint_or_cohort(preset: str) -> None:
    scenarios = [_scenario("TC-01")]
    without = build_run_config(FULL, scenarios=scenarios, metadata={})
    with_plan = build_run_config(
        FULL, scenarios=scenarios, metadata={}, perf_preset=preset, perf_passes=LONG_PASSES
    )

    assert "perf_preset" not in without
    assert "perf_passes" not in without
    assert (with_plan["perf_preset"], with_plan["perf_passes"]) == (preset, LONG_PASSES)
    assert with_plan[CONFIG_FINGERPRINT_KEY] == without[CONFIG_FINGERPRINT_KEY]
    assert cohort_config(with_plan) == cohort_config(without)


def test_perf_preset_never_blocks_a_resume() -> None:
    # Throughput never changes the score, so a resume need not match the preset.
    assert resume_mismatches(_build(FULL), {**_build(FULL), "perf_preset": "short"}) == []
    stored = _build(FULL)
    del stored["perf_preset"]
    del stored["perf_passes"]
    assert resume_mismatches(stored, _build(FULL)) == []


def test_cohort_config_sorts_scenario_ids_to_match_config_fingerprint() -> None:
    from tool_eval_bench.utils.fingerprint import comparison_fingerprint

    a = build_run_config(FULL, scenarios=[_scenario("TC-02"), _scenario("TC-01")], metadata={})
    b = build_run_config(FULL, scenarios=[_scenario("TC-01"), _scenario("TC-02")], metadata={})

    assert a[CONFIG_FINGERPRINT_KEY] == b[CONFIG_FINGERPRINT_KEY]
    assert comparison_fingerprint(cohort_config(a), {}) == comparison_fingerprint(
        cohort_config(b), {}
    )
    assert cohort_config(a) == cohort_config(b)


def test_pressure_mode_treats_none_fill_tokens_requested_as_ratio() -> None:
    from tool_eval_bench.application.run_config import (
        _pressure_fingerprint,
        _pressure_mismatch,
        _pressure_mode,
        _pressure_setting,
    )

    assert _pressure_mode(None) == "off"
    assert _pressure_mode({}) == "off"
    assert _pressure_mode({"fill_tokens_requested": 10_000, "ratio": 0.5}) == "fixed_tokens"
    null_req = {
        "fill_tokens_requested": None,
        "ratio": 0.8,
        "fill_tokens_target": 24_000,
        "context_size": 32_768,
        "fill_tokens": 24_010,
    }
    assert _pressure_mode(null_req) == "ratio"
    assert _pressure_setting(null_req) == "0.8"

    fp = _pressure_fingerprint(null_req)
    assert "fill_tokens" not in fp
    assert fp["ratio"] == 0.8
    assert fp["context_size"] == 32_768

    fixed_fp = _pressure_fingerprint(
        {
            "fill_tokens_requested": 10_000,
            "ratio": 0.5,
            "context_size": 32_768,
            "fill_tokens": 10_005,
        }
    )
    assert "ratio" not in fixed_fp
    assert "context_size" not in fixed_fp

    other_ratio = {**null_req, "ratio": 0.5, "fill_tokens_target": 15_000}
    assert _pressure_mismatch(other_ratio, null_req) == "context_pressure ratio (was 0.5, now 0.8)"
    assert _pressure_mismatch("bad", null_req) == "context_pressure (was 'bad', now 0.8)"
    assert (
        _pressure_mismatch(
            {"ratio": 0.5, "fill_tokens_target": 15_000},
            {"ratio": 0.5, "fill_tokens_target": None},
        )
        == "context_pressure fill (was 15,000 tokens, now None; the context size changed)"
    )
