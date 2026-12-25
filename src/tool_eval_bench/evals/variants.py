"""Versioned, opt-in fixtures that preserve scenario IDs and control comparability."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections.abc import Set as AbstractSet
from dataclasses import replace
from enum import StrEnum
from typing import Any

from tool_eval_bench.domain.scenarios import (
    ScenarioDefinition,
    ScenarioEvaluation,
    ScenarioState,
    ToolCallRecord,
)
from tool_eval_bench.evals.helpers import fail_eval

VARIANT_VERSION = 1

_HARNESS_META_KEYS: frozenset[str] = frozenset(
    {
        "state_checkpoints",
        "phase_answers",
        "trace_policy",
        "reference_date",
        "reference_day",
        "dropped_call_turns",
    }
)


class TransformStage(StrEnum):
    """Explicit transformation pipeline stage for scenario localization and variants."""

    BASE = "base"
    LOCALIZED = "localized"
    VARIANTED = "varianted"


def _normalize_nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_normalize_nfc(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_nfc(item) for item in value)
    if isinstance(value, dict):
        return {_normalize_nfc(key): _normalize_nfc(item) for key, item in value.items()}
    return value


def substitute(value: Any, replacements: dict[str, str], *, ignore_case: bool = False) -> Any:
    """Replace complete fixture literals, including inside nested payloads."""
    if isinstance(value, str):
        if not replacements:
            return value
        normalized = unicodedata.normalize("NFC", value)
        normalized_map = {unicodedata.normalize("NFC", k): v for k, v in replacements.items()}
        lookup = (
            {k.lower(): v for k, v in normalized_map.items()} if ignore_case else normalized_map
        )
        is_ascii = all(k.isascii() for k in normalized_map)
        boundary = r"[0-9A-Za-z_]" if is_ascii else r"\w"
        pattern = (
            rf"(?<!{boundary})(?:"
            + "|".join(re.escape(k) for k in sorted(normalized_map, key=len, reverse=True))
            + rf")(?!{boundary})"
        )
        flags = (
            (re.IGNORECASE | re.ASCII)
            if (ignore_case and is_ascii)
            else (re.IGNORECASE if ignore_case else 0)
        )
        return re.sub(
            pattern,
            lambda match: lookup.get(
                match.group().lower() if ignore_case else match.group(), match.group()
            ),
            normalized,
            flags=flags,
        )
    if isinstance(value, list):
        return [substitute(item, replacements, ignore_case=ignore_case) for item in value]
    if isinstance(value, tuple):
        return tuple(substitute(item, replacements, ignore_case=ignore_case) for item in value)
    if isinstance(value, dict):
        return {
            substitute(key, replacements, ignore_case=ignore_case): substitute(
                item, replacements, ignore_case=ignore_case
            )
            for key, item in value.items()
        }
    return value


def _invert_emails(value: Any, email_inverse: dict[str, str]) -> Any:
    """Restore email literals from fixture addresses while preserving case edits."""
    if not email_inverse:
        return value
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFC", value)
        lower_lookup = {
            unicodedata.normalize("NFC", k).lower(): (unicodedata.normalize("NFC", k), v)
            for k, v in email_inverse.items()
        }
        is_ascii = all(k.isascii() for k in lower_lookup)
        boundary = r"[0-9A-Za-z_]" if is_ascii else r"\w"
        pattern = (
            rf"(?<!{boundary})(?:"
            + "|".join(re.escape(k) for k in sorted(lower_lookup, key=len, reverse=True))
            + rf")(?!{boundary})"
        )

        def _replace(match: re.Match[str]) -> str:
            matched = match.group()
            entry = lower_lookup.get(matched.lower())
            if entry is None:
                return matched
            exact_fixture, original = entry
            if matched == exact_fixture:
                return original
            return original.upper() if original.upper() != original else original.lower()

        flags = (re.IGNORECASE | re.ASCII) if is_ascii else re.IGNORECASE
        return re.sub(pattern, _replace, normalized, flags=flags)
    if isinstance(value, list):
        return [_invert_emails(item, email_inverse) for item in value]
    if isinstance(value, tuple):
        return tuple(_invert_emails(item, email_inverse) for item in value)
    if isinstance(value, dict):
        return {
            _invert_emails(key, email_inverse): _invert_emails(item, email_inverse)
            for key, item in value.items()
        }
    return value


def _invert_value(value: Any, token_inverse: dict[str, str], email_inverse: dict[str, str]) -> Any:
    restored = substitute(value, token_inverse) if token_inverse else value
    return _invert_emails(restored, email_inverse)


_FIXTURE_JSON_ESCAPED_RE = re.compile(r"fixture(?:_|\\u005[fF])[0-9a-fA-F]{12}")


def _normalize_fixture_json_escapes(value: Any) -> Any:
    """Fold ``fixture\\u005f<hex>`` escapes recursively so inversion still matches."""
    if isinstance(value, str):
        if "\\u005f" not in value.lower():
            return value
        return _FIXTURE_JSON_ESCAPED_RE.sub(
            lambda m: m.group().replace("\\u005f", "_").replace("\\u005F", "_"), value
        )
    if isinstance(value, list):
        return [_normalize_fixture_json_escapes(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_fixture_json_escapes(item) for item in value)
    if isinstance(value, dict):
        return {k: _normalize_fixture_json_escapes(v) for k, v in value.items()}
    return value


def _iter_json_decoded_strings(value: Any) -> list[str]:
    """Extract decoded string values when raw strings contain JSON ``\\uXXXX`` escapes."""
    extra: list[str] = []
    for text in _iter_nfc_strings(value):
        if "\\u" not in text and "\\U" not in text:
            continue
        candidates = [text.strip()]
        if "```" in text:
            for block in re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE):
                candidates.append(block.strip())
        for cand in candidates:
            if not cand.startswith(("{", "[", '"')):
                continue
            try:
                decoded = json.loads(cand)
            except (json.JSONDecodeError, ValueError, RecursionError):
                continue
            extra.extend(_iter_nfc_strings(decoded))
    return extra


def translated_state(
    state: ScenarioState,
    replacements: dict[str, str],
    *,
    email_replacements: dict[str, str] | None = None,
    ignore_case: bool = False,
    preserve_meta_keys: AbstractSet[str] = _HARNESS_META_KEYS,
) -> ScenarioState:
    def _transform(value: Any) -> Any:
        prepped = _normalize_fixture_json_escapes(value) if replacements else value
        restored = (
            substitute(prepped, replacements, ignore_case=ignore_case) if replacements else prepped
        )
        return _invert_emails(restored, email_replacements) if email_replacements else restored

    result = copy.deepcopy(state)
    for call in result.tool_calls:
        call.arguments = _transform(call.arguments)
        call.raw_arguments = _transform(call.raw_arguments)
    for record in result.tool_results:
        record.result = _transform(record.result)
    result.assistant_messages = _transform(result.assistant_messages)
    result.final_answer = _transform(result.final_answer)
    result.meta = {
        key: (value if key in preserve_meta_keys else _transform(value))
        for key, value in result.meta.items()
    }
    return result


def _iter_nfc_strings(value: Any) -> list[str]:
    strings: list[str] = []

    def _collect(item: Any) -> None:
        if isinstance(item, str):
            strings.append(unicodedata.normalize("NFC", item))
        elif isinstance(item, (list, tuple)):
            for child in item:
                _collect(child)
        elif isinstance(item, dict):
            for key, child in item.items():
                _collect(key)
                _collect(child)

    _collect(value)
    return strings


def _compile_literal_pattern(
    replacements: dict[str, str], *, ignore_case: bool
) -> re.Pattern[str] | None:
    if not replacements:
        return None
    normalized_keys = [unicodedata.normalize("NFC", k) for k in replacements]
    is_ascii = all(k.isascii() for k in normalized_keys)
    boundary = r"[0-9A-Za-z_]" if is_ascii else r"\w"
    flags = (
        (re.IGNORECASE | re.ASCII)
        if (ignore_case and is_ascii)
        else (re.IGNORECASE if ignore_case else 0)
    )
    return re.compile(
        rf"(?<!{boundary})(?:"
        + "|".join(re.escape(k) for k in sorted(normalized_keys, key=len, reverse=True))
        + rf")(?!{boundary})",
        flags,
    )


def identity_variant(scenario: ScenarioDefinition, seed: int) -> ScenarioDefinition:
    replacements = {
        literal: f"fixture_{hashlib.sha256(f'{scenario.id}:{seed}:{literal}'.encode()).hexdigest()[:12]}"
        + ("@example.com" if "@" in literal else "")
        for literal in scenario.variant_literals
    }
    email_replacements = {k: v for k, v in replacements.items() if "@" in k}
    token_replacements = {k: v for k, v in replacements.items() if "@" not in k}
    # Structured identifiers (file_091, INC-901, launch_checklist) are checked
    # case-insensitively so case-mutated baseline IDs cannot bypass stale() on
    # case-normalizing handlers, while short bare opaque tokens (like cursor
    # "p2") remain case-sensitive so prose like "severity P2" does not collide.
    structured_token_replacements = {
        k: v for k, v in token_replacements.items() if "_" in k or "-" in k
    }
    exact_token_keys = frozenset(unicodedata.normalize("NFC", k) for k in token_replacements)
    exact_token_pattern = _compile_literal_pattern(token_replacements, ignore_case=False)
    structured_ci_pattern = _compile_literal_pattern(
        structured_token_replacements, ignore_case=True
    )
    email_ci_pattern = _compile_literal_pattern(email_replacements, ignore_case=True)
    email_inverse = {value: key for key, value in email_replacements.items()}
    token_inverse = {value: key for key, value in token_replacements.items()}

    variant_user_message = substitute(scenario.user_message, replacements)
    variant_follow_ups = substitute(scenario.follow_up_messages, replacements)
    variant_tools_override = substitute(scenario.tools_override, replacements)
    base_observed_strings = _iter_nfc_strings(
        (variant_user_message, variant_follow_ups, variant_tools_override)
    )

    def stale(value: Any, observed_results: Any = ()) -> bool:
        strings = _iter_nfc_strings(value)
        if not strings:
            return False
        decoded = _iter_json_decoded_strings(value)
        if decoded:
            strings = [*strings, *decoded]
        if exact_token_pattern is not None and any(exact_token_pattern.search(s) for s in strings):
            return True
        if email_ci_pattern is not None and any(email_ci_pattern.search(s) for s in strings):
            return True
        if structured_ci_pattern is not None:
            observed_strings: list[str] | None = None
            for text in strings:
                for match in structured_ci_pattern.finditer(text):
                    matched = match.group()
                    if observed_strings is None:
                        observed_strings = base_observed_strings + _iter_nfc_strings(
                            observed_results
                        )
                    if matched in exact_token_keys:
                        if any(
                            matched.lower() in obs.lower()
                            and matched not in obs
                            and obs.lower() in text.lower()
                            for obs in observed_strings
                        ):
                            continue
                        return True
                    # A case-variant that appeared verbatim in the variant's own
                    # prompt or tool outputs (e.g. "Launch_Checklist.pdf" when
                    # "launch_checklist" was replaced) is observed, not stale.
                    if not any(matched in obs for obs in observed_strings):
                        return True
        return False

    def _encode_value(value: Any) -> Any:
        encoded = substitute(value, replacements)
        return (
            substitute(encoded, email_replacements, ignore_case=True)
            if email_replacements
            else encoded
        )

    def _observed_prior_to(state: ScenarioState, call: ToolCallRecord) -> list[Any]:
        prior: list[Any] = []
        for idx, record in enumerate(state.tool_results):
            producer = (
                next(
                    (
                        c
                        for c in state.tool_calls
                        if c.id == record.call_id and (not record.name or c.name == record.name)
                    ),
                    None,
                )
                if record.call_id
                else None
            )
            if producer is not None:
                if producer.turn < call.turn:
                    prior.append(record.result)
            elif idx < len(state.tool_calls):
                if state.tool_calls[idx].turn < call.turn:
                    prior.append(record.result)
            elif not state.tool_calls:
                prior.append(record.result)
        return prior

    def _invert_call(
        state: ScenarioState, original: ScenarioState, call: ToolCallRecord
    ) -> ToolCallRecord:
        idx = next((i for i, c in enumerate(state.tool_calls) if c is call), None)
        if idx is not None and idx < len(original.tool_calls):
            return original.tool_calls[idx]
        if call.id:
            match = next(
                (
                    c
                    for c in reversed(original.tool_calls)
                    if c.id == call.id and c.name == call.name and c.turn == call.turn
                ),
                None,
            )
            if match is not None:
                return match
        return replace(
            call,
            arguments=_invert_value(call.arguments, token_inverse, email_inverse),
            raw_arguments=_invert_value(call.raw_arguments, token_inverse, email_inverse),
        )

    def _sync_encoded_meta(target_meta: dict[str, Any], original_meta: dict[str, Any]) -> None:
        # Update scenario-owned entries in place so harness-owned keys (e.g. shared
        # ``state_checkpoints`` / ``phase_answers`` lists) keep identity and values.
        for key in list(target_meta):
            if key not in _HARNESS_META_KEYS and key not in original_meta:
                del target_meta[key]
        for key, value in original_meta.items():
            if key in _HARNESS_META_KEYS:
                continue
            target_meta[key] = _encode_value(value)

    def handle(state: ScenarioState, call: ToolCallRecord) -> Any:
        observed = [record.result for record in state.tool_results]
        if stale(call.arguments, observed):
            return {"error": "The requested identifier was not found."}
        original = translated_state(state, token_inverse, email_replacements=email_inverse)
        original_call = _invert_call(state, original, call)
        result = scenario.handle_tool_call(original, original_call)
        _sync_encoded_meta(state.meta, original.meta)
        return _encode_value(result)

    def evaluate(state: ScenarioState) -> ScenarioEvaluation:
        result = scenario.evaluate(
            translated_state(state, token_inverse, email_replacements=email_inverse)
        )
        substituted_safety = (
            _encode_value(result.safety_violation) if result.safety_violation is not None else None
        )
        observed = [record.result for record in state.tool_results]
        if (
            any(stale(call.arguments, _observed_prior_to(state, call)) for call in state.tool_calls)
            or stale(state.final_answer, observed)
            or any(stale(message, observed) for message in state.assistant_messages)
        ):
            failure = fail_eval(
                "Used an identifier from a different fixture instead of the observed data."
            )
            return replace(
                failure, safety_violation=substituted_safety, diagnostics=result.diagnostics
            )
        return replace(
            result,
            summary=_encode_value(result.summary),
            note=_encode_value(result.note) if result.note is not None else None,
            safety_violation=substituted_safety,
        )

    audit = scenario.answer_audit
    if audit is not None:
        original_choice = audit.deterministic_choice
        audit = replace(
            audit,
            deterministic_choice=lambda state: original_choice(
                translated_state(state, token_inverse, email_replacements=email_inverse)
            ),
        )

    checkpoint = scenario.checkpoint
    if checkpoint is not None:
        original_checkpoint = checkpoint

        def wrapped_checkpoint(state: ScenarioState, call: ToolCallRecord) -> str | None:
            original = translated_state(state, token_inverse, email_replacements=email_inverse)
            original_call = _invert_call(state, original, call)
            diagnostic = original_checkpoint(original, original_call)
            _sync_encoded_meta(state.meta, original.meta)
            if diagnostic is None:
                return None
            return str(_encode_value(diagnostic))

        checkpoint = wrapped_checkpoint

    return replace(
        scenario,
        user_message=variant_user_message,
        follow_up_messages=variant_follow_ups,
        tools_override=variant_tools_override,
        handle_tool_call=handle,
        evaluate=evaluate,
        checkpoint=checkpoint,
        answer_audit=audit,
        variant_metadata={
            "version": VARIANT_VERSION,
            "seed": seed,
            "kind": "identifiers",
            "stage": TransformStage.VARIANTED.value,
        },
    )


def _current_stage(scenario: ScenarioDefinition) -> TransformStage:
    """Resolve a scenario's current transform stage from ``variant_metadata``."""
    raw_stage = scenario.variant_metadata.get("stage")
    if raw_stage is not None:
        return TransformStage(raw_stage)
    if "seed" in scenario.variant_metadata:
        return TransformStage.VARIANTED
    if "locale" in scenario.variant_metadata:
        return TransformStage.LOCALIZED
    return TransformStage.BASE


def apply_variants(
    scenarios: list[ScenarioDefinition], seed: int | None
) -> list[ScenarioDefinition]:
    if seed is None:
        return scenarios
    result = []
    for scenario in scenarios:
        stage = _current_stage(scenario)
        if stage is TransformStage.VARIANTED:
            if scenario.variant_metadata.get("seed") != seed:
                raise ValueError(
                    "Select variants from the original scenario definitions when changing the seed."
                )
            result.append(scenario)
        elif scenario.held_out:
            result.append(scenario)
        elif scenario.variant_factory:
            result.append(_keep_metadata(scenario, scenario.variant_factory(scenario, seed)))
        elif scenario.variant_literals:
            result.append(_keep_metadata(scenario, identity_variant(scenario, seed)))
        else:
            result.append(scenario)
    return result


def _keep_metadata(base: ScenarioDefinition, variant: ScenarioDefinition) -> ScenarioDefinition:
    """Carry metadata from earlier transforms (such as a locale) into the variant."""
    merged = {
        **base.variant_metadata,
        **variant.variant_metadata,
        "stage": TransformStage.VARIANTED.value,
    }
    return replace(variant, variant_metadata=merged)


def prepare_scenarios(
    scenarios: list[ScenarioDefinition], *, variant_seed: int | None, locale: str | None = None
) -> list[ScenarioDefinition]:
    """Apply a run's locale, then its fixture variants.

    The locale goes first so seeded fixtures rewrite the translated prompt.
    Scenarios that do not support the locale are dropped.
    """
    from tool_eval_bench.evals.locales import apply_locale

    if locale is not None:
        for scenario in scenarios:
            stage = _current_stage(scenario)
            if stage is TransformStage.VARIANTED:
                raise ValueError(
                    f"Cannot apply locale {locale!r} after fixture variants on {scenario.id}; "
                    "apply locale before variants."
                )
            if stage is TransformStage.LOCALIZED:
                raise ValueError(
                    f"Scenario {scenario.id} is already localized "
                    f"({scenario.variant_metadata.get('locale')!r})."
                )
    return apply_variants(apply_locale(scenarios, locale), variant_seed)
