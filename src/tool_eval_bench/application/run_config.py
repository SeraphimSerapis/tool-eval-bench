"""The inputs that define a run's identity, and the persisted config built from them.

`BenchmarkService.run_benchmark` used to pass the same seventeen arguments to
`_build_run_config` twice, once before the run and once after merging resumed
results, differing only in the scenario list.  `RunSettings` captures the
parameters that do not change between those two calls so the second is a
one-liner.

Every persisted key is declared once, in :data:`RUN_CONFIG_FIELDS`, with the
rules that used to live in three places that had to agree: how the stored
config is built and fingerprinted, how ``--resume`` compares it with the
current flags, and which keys the leaderboard ignores when it groups different
models into one cohort.  Adding a key means adding a row, and the row has no
defaults, so it cannot be added without deciding each rule.

This is an internal composition helper.  The service's own keyword signature is
the published API and is unchanged; nothing here appears in it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from operator import attrgetter
from typing import Any, Literal

from tool_eval_bench.adapters.wire_format import detect_wire_format, resolve_wire_format
from tool_eval_bench.application.decision_audit import DecisionJudgeSet, decision_judge_config
from tool_eval_bench.application.reviewer import (
    reject_conversation_override,
    reject_held_out,
    reviewer_fingerprint_view,
    reviewer_mismatch,
    validate_reviewer,
)
from tool_eval_bench.domain.engines import ACCEPTED_BACKEND_LABELS, BACKEND_LABELS
from tool_eval_bench.domain.review import ReviewerSettings
from tool_eval_bench.domain.scenarios import ScenarioDefinition
from tool_eval_bench.evals.variants import prepare_scenarios
from tool_eval_bench.utils.fingerprint import comparison_fingerprint
from tool_eval_bench.utils.urls import (
    canonical_endpoint_path,
    endpoint_identity,
    legacy_endpoint_identities,
    validate_http_url,
)
from tool_eval_bench.utils.urls import redact_url as _redact_url

#: The key :func:`build_run_config` stores the fingerprint under.
CONFIG_FINGERPRINT_KEY = "config_fingerprint"


@dataclass(frozen=True)
class RunSettings:
    """Run parameters that determine the persisted config and its fingerprint.

    Frozen because two calls to :func:`build_run_config` within one run must see
    exactly the same values; a fingerprint that shifted mid-run would put the
    resumed half of a run in a different cohort from the first half.
    """

    model: str
    backend: str
    base_url: str
    temperature: float
    timeout_seconds: float
    max_turns: int
    seed: int | None
    reference_date: str | None
    concurrency: int
    error_rate: float
    alpha: float
    extra_params: dict[str, Any] | None
    context_pressure_config: dict[str, Any] | None
    weight_by_difficulty: bool
    system_prompt: str | None = None
    decision_judge: dict[str, Any] | None = None
    #: The ``--format`` choice; None or ``auto`` detects it from ``base_url``.
    #: Not stored itself; it decides how ``endpoint_id`` canonicalises the URL.
    wire_format: str | None = None
    #: The resolved reviewer block from ``application.reviewer.reviewer_config``,
    #: or None for a solo run.
    reviewer: dict[str, Any] | None = None


@dataclass(frozen=True)
class _Inputs:
    settings: RunSettings
    scenarios: list[ScenarioDefinition]
    scenario_packs: list[dict[str, Any]] | None
    perf_preset: str | None = None
    perf_passes: list[dict[str, Any]] | None = None


class Presence(Enum):
    """When a key is written to the stored config."""

    ALWAYS = "always"
    #: Optional keys added after runs were already stored.  Writing them only
    #: when set keeps a default run's config, and so its cohort, unchanged.
    WHEN_NOT_NONE = "when_not_none"
    WHEN_NONEMPTY = "when_nonempty"

    def keeps(self, value: Any) -> bool:
        if self is Presence.WHEN_NOT_NONE:
            return value is not None
        if self is Presence.WHEN_NONEMPTY:
            return bool(value)
        return True


class Fingerprint(Enum):
    """How a key contributes to ``config_fingerprint``."""

    INCLUDE = "include"
    #: Order-insensitive: the same scenarios in another order are one cohort.
    SORTED = "sorted"
    #: Stored for resume, but never splits a cohort.
    EXCLUDE = "exclude"


class Absent(Enum):
    """What a key missing from a stored run means to the resume check."""

    #: The run predates the key.  Validate only what it recorded.
    SKIP = "skip"
    #: The key is written only when set, so absence means the unset value.
    UNSET = "unset"


@dataclass(frozen=True)
class ResumeCheck:
    """How ``--resume`` compares a stored key with the current run's.

    ``describe(stored, current)`` returns a mismatch message, or None when the
    two are compatible.  Without it, any inequality reports the bare key.
    """

    absent: Absent
    unset: Any = None
    describe: Callable[[Any, Any], str | None] | None = None


@dataclass(frozen=True)
class ConfigField:
    """One persisted config key and every rule that applies to it.

    The classification attributes deliberately have no defaults.
    """

    key: str
    value: Callable[[_Inputs], Any]
    presence: Presence
    fingerprint: Fingerprint
    #: Names the model or endpoint under test.  The leaderboard cohort compares
    #: different models under the same conditions, so it drops these keys.
    identifies_model: bool
    #: None when resume does not compare the key.
    resume: ResumeCheck | None
    #: Projects the stored value to what an ``INCLUDE`` fingerprint hashes.
    #: None hashes the value exactly as stored.
    fingerprint_view: Callable[[Any], Any] | None = None


def _pressure_mode(cfg: dict[str, Any] | None) -> Literal["off", "fixed_tokens", "ratio"]:
    """Classify a context-pressure config dict into its active mode."""
    if not cfg:
        return "off"
    return "fixed_tokens" if cfg.get("fill_tokens_requested") is not None else "ratio"


def _pressure_mismatch(previous: Any, current: dict[str, Any] | None) -> str | None:
    """Name a context-pressure difference that would merge two fill levels into one run.

    A run without pressure persists no ``context_pressure`` key; the key has been
    written since the option existed, so absence always means "no pressure".

    The ratio and the fill target decide what the model sees. The detected
    ``context_size`` is not compared: a restarted server can report a slightly
    different KV capacity, and the fill target is quantised to whole filler
    chunks, so drift that leaves the fill unchanged must not block a resume.
    The calibrated ``fill_tokens`` is not compared either, because an unseeded
    run draws fresh filler and lands within the calibration tolerance, never
    on the same count twice.
    """
    if not previous and not current:
        return None
    if not isinstance(previous, dict) or not previous or not current:
        prev_label = (
            _pressure_setting(previous)
            if previous is None or isinstance(previous, dict)
            else repr(previous)
        )
        return f"context_pressure (was {prev_label}, now {_pressure_setting(current)})"
    prev_mode = _pressure_mode(previous)
    curr_mode = _pressure_mode(current)
    # A --context-fill-tokens run is identified by its token count; its
    # ratio is derived from the window and drifts with it.
    if prev_mode != curr_mode:
        return (
            f"context_pressure fill (was {_pressure_setting(previous)}, "
            f"now {_pressure_setting(current)})"
        )
    if curr_mode == "fixed_tokens":
        if previous.get("fill_tokens_requested") != current.get("fill_tokens_requested"):
            return (
                f"context_pressure fill (was {_pressure_setting(previous)}, "
                f"now {_pressure_setting(current)})"
            )
        return None
    if previous.get("ratio") != current.get("ratio"):
        return f"context_pressure ratio (was {previous.get('ratio')}, now {current.get('ratio')})"
    # Runs from before tokenizer calibration recorded no target.
    old_target = previous.get("fill_tokens_target")
    new_target = current.get("fill_tokens_target")
    if old_target is not None and old_target != new_target:
        new_label = (
            f"{new_target:,}"
            if isinstance(new_target, int) and not isinstance(new_target, bool)
            else str(new_target)
        )
        return (
            f"context_pressure fill (was {old_target:,} tokens, "
            f"now {new_label}; the context size changed)"
        )
    return None


def _pressure_setting(value: dict[str, Any] | None) -> str:
    """The pressure a run asked for: a ratio, a token count, or off."""
    mode = _pressure_mode(value)
    if mode == "off" or not value:
        return "off"
    if mode == "fixed_tokens":
        return f"{value['fill_tokens_requested']:,} tokens"
    return str(value.get("ratio"))


def _pressure_fingerprint(value: dict[str, Any]) -> dict[str, Any]:
    """The context-pressure block without its calibrated ``fill_tokens``.

    The ratio, fill target, and window decide what the model sees. The
    calibrated count differs on every unseeded run (see
    :func:`_pressure_mismatch`), so hashing it would put two otherwise identical
    pressure runs in separate cohorts.
    """
    dropped = {"fill_tokens"}
    if _pressure_mode(value) == "fixed_tokens":
        # A fixed fill sends the same filler whatever the window; the window
        # and the ratio derived from it do not change what the model sees.
        dropped |= {"ratio", "context_size"}
    return {key: item for key, item in value.items() if key not in dropped}


def _canonical_judge(config: Any) -> Any:
    """A judge config with its URL redacted and reduced to its request root."""
    if isinstance(config, dict) and isinstance(config.get("base_url"), str):
        return {**config, "base_url": canonical_endpoint_path(_redact_url(config["base_url"]))}
    return config


def _judge_mismatch(previous: Any, current: Any) -> str | None:
    """Name the judge difference a user must undo to resume, when it is a set or check."""
    # Runs audited before judge URLs were redacted stored the raw URL, and any
    # spelling of the same judge (with or without /v1 or a trailing slash)
    # sends requests to the same place. Compare the redacted canonical form on
    # both sides; endpoint_id still tells two hosts apart.
    previous, current = _canonical_judge(previous), _canonical_judge(current)
    if previous == current:
        return None
    if isinstance(previous, dict) and "set" not in previous:
        # Audited before judge sets existed, which meant TC-89 only. No set
        # reproduces that selection, so say why rather than name a bare key.
        return "decision_judge (a TC-89-only audit from an earlier version)"
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return "decision_judge"
    if previous["set"] != current["set"]:
        return f"decision_judge set (was {previous['set']}, now {current['set']})"
    old_checks = set(previous.get("checks") or [])
    new_checks = set(current.get("checks") or [])
    if old_checks == new_checks:
        # A URL or model change; the generic key already says enough.
        return "decision_judge"
    changes = []
    if removed := sorted(old_checks - new_checks):
        changes.append(f"was {', '.join(removed)}")
    if added := sorted(new_checks - old_checks):
        changes.append(f"now {', '.join(added)}")
    return f"decision_judge checks ({'; '.join(changes)})"


def _canonical_base_url(url: Any) -> Any:
    """Canonicalise a stored, redacted base URL the way endpoint identities are."""
    if not isinstance(url, str):
        return url
    return canonical_endpoint_path(url, wire_format=detect_wire_format(url))


def _base_url_mismatch(previous: Any, current: Any) -> str | None:
    """Ignore spellings of one base URL that build the same requests.

    A redacted URL hides the host, so a Gemini URL is canonicalised like an
    OpenAI one here. ``endpoint_id`` is compared too and keeps those apart.
    """
    if _canonical_base_url(previous) == _canonical_base_url(current):
        return None
    return "base_url"


# Older stored runs predate some always-written keys, so resume validates only
# the ones a run recorded.
_LEGACY = ResumeCheck(Absent.SKIP)


def _standard_field(
    key: str,
    value: Callable[[_Inputs], Any] | str,
    *,
    presence: Presence = Presence.ALWAYS,
    fingerprint: Fingerprint = Fingerprint.INCLUDE,
    identifies_model: bool = False,
    resume: ResumeCheck | None = _LEGACY,
    fingerprint_view: Callable[[Any], Any] | None = None,
) -> ConfigField:
    getter: Callable[[_Inputs], Any] = (
        attrgetter(f"settings.{value}") if isinstance(value, str) else value
    )
    return ConfigField(
        key=key,
        value=getter,
        presence=presence,
        fingerprint=fingerprint,
        identifies_model=identifies_model,
        resume=resume,
        fingerprint_view=fingerprint_view,
    )


#: The persisted config schema, in stored key order.
RUN_CONFIG_FIELDS: tuple[ConfigField, ...] = (
    _standard_field("model", "model", identifies_model=True),
    _standard_field("backend", "backend"),
    # endpoint_id already tells endpoints apart, and this redacted string keeps
    # spelling differences (a trailing slash, /v1) that the requests do not.
    _standard_field(
        "base_url",
        lambda i: _redact_url(i.settings.base_url),
        fingerprint=Fingerprint.EXCLUDE,
        identifies_model=True,
        resume=ResumeCheck(Absent.SKIP, describe=_base_url_mismatch),
    ),
    # Canonicalised under the format requests use: an explicit --format gemini
    # keeps a proxy's /v1 apart from its bare (v1beta) form.
    _standard_field(
        "endpoint_id",
        lambda i: endpoint_identity(
            i.settings.base_url,
            wire_format=resolve_wire_format(i.settings.wire_format, i.settings.base_url),
        ),
        identifies_model=True,
    ),
    _standard_field("temperature", "temperature"),
    _standard_field("timeout_seconds", "timeout_seconds"),
    _standard_field("max_turns", "max_turns"),
    _standard_field("seed", "seed"),
    _standard_field("reference_date", "reference_date"),
    # Derived from scenario_ids, which resume already compares.
    _standard_field("scenario_count", lambda i: len(i.scenarios), resume=None),
    # Resume compares the run order; the fingerprint does not.
    _standard_field(
        "scenario_ids", lambda i: [s.id for s in i.scenarios], fingerprint=Fingerprint.SORTED
    ),
    _standard_field("concurrency", "concurrency"),
    _standard_field("error_rate", "error_rate"),
    _standard_field("alpha", "alpha"),
    _standard_field("extra_params", "extra_params"),
    _standard_field("weight_by_difficulty", "weight_by_difficulty"),
    # Absent means the built-in prompt: resuming it with an override would
    # otherwise merge two personas into one result.
    _standard_field(
        "system_prompt",
        "system_prompt",
        presence=Presence.WHEN_NOT_NONE,
        resume=ResumeCheck(Absent.UNSET),
    ),
    # Audits never change official scores, so the judge stays out of the
    # fingerprint: judged and unjudged runs of one configuration are one cohort.
    # The stored config keeps it for the resume compatibility check.
    _standard_field(
        "decision_judge",
        "decision_judge",
        presence=Presence.WHEN_NOT_NONE,
        fingerprint=Fingerprint.EXCLUDE,
        resume=ResumeCheck(Absent.UNSET, describe=_judge_mismatch),
    ),
    # A reviewer changes what the model answers, so the pair is the system
    # under test: a reviewed run gets its own fingerprint and cohort, apart from
    # a solo run of the same model. The cohort keeps the reviewer's model,
    # endpoint, and settings, so different models ranked together share one
    # reviewer. Only the redacted URL and the timeout stay out of both.
    _standard_field(
        "reviewer",
        "reviewer",
        presence=Presence.WHEN_NOT_NONE,
        resume=ResumeCheck(Absent.UNSET, describe=reviewer_mismatch),
        fingerprint_view=reviewer_fingerprint_view,
    ),
    _standard_field(
        "scenario_variants",
        lambda i: {s.id: s.variant_metadata for s in i.scenarios if s.variant_metadata},
        presence=Presence.WHEN_NONEMPTY,
        resume=ResumeCheck(Absent.UNSET, unset={}),
    ),
    _standard_field(
        "context_pressure",
        "context_pressure_config",
        presence=Presence.WHEN_NONEMPTY,
        resume=ResumeCheck(Absent.UNSET, describe=_pressure_mismatch),
        fingerprint_view=_pressure_fingerprint,
    ),
    # Written only when set, so a missing key means the run had no packs.
    # Resuming such a run with a pack would score held-out scenarios under the
    # public run's identity.
    _standard_field(
        "scenario_packs",
        lambda i: i.scenario_packs,
        presence=Presence.WHEN_NONEMPTY,
        resume=ResumeCheck(Absent.UNSET),
    ),
    # The --perf-preset whose samples ride in this scored run's scores, for
    # readers such as the model card. Written only when --perf samples are
    # attached, so absence means no samples or a run from before presets.
    # "custom" means overrides changed the preset's grid. Throughput never
    # affects the score, so the preset stays out of the fingerprint and the
    # resume check.
    _standard_field(
        "perf_preset",
        lambda i: i.perf_preset,
        presence=Presence.WHEN_NOT_NONE,
        fingerprint=Fingerprint.EXCLUDE,
        resume=None,
    ),
    # The passes of a multi-pass --perf plan, the same list a --perf-only row
    # stores as "passes". Absent for a single-pass plan and without samples.
    _standard_field(
        "perf_passes",
        lambda i: i.perf_passes,
        presence=Presence.WHEN_NOT_NONE,
        fingerprint=Fingerprint.EXCLUDE,
        resume=None,
    ),
)

#: Operational execution settings kept in ``config_fingerprint`` and
#: ``--resume`` checks for per-model run identity, while excluded from
#: cross-model leaderboard cohorts.
_COHORT_OPERATIONAL_KEYS = frozenset({"concurrency", "timeout_seconds", "alpha"})

#: Keys the leaderboard drops to rank different models under the same
#: conditions: the ones naming the model or endpoint, operational execution
#: controls, the ones that never split a cohort, and the per-model fingerprint
#: itself.
COHORT_EXCLUDED_KEYS = frozenset(
    {
        CONFIG_FINGERPRINT_KEY,
        *_COHORT_OPERATIONAL_KEYS,
        *(
            field.key
            for field in RUN_CONFIG_FIELDS
            if field.identifies_model or field.fingerprint is Fingerprint.EXCLUDE
        ),
    }
)

_FINGERPRINT_VIEWS = {
    field.key: field.fingerprint_view
    for field in RUN_CONFIG_FIELDS
    if field.fingerprint_view is not None
}

_SORTED_FINGERPRINT_KEYS = frozenset(
    field.key for field in RUN_CONFIG_FIELDS if field.fingerprint is Fingerprint.SORTED
)


def cohort_config(config: dict[str, Any]) -> dict[str, Any]:
    """The part of a stored config that groups different models into one cohort.

    Drops :data:`COHORT_EXCLUDED_KEYS` and projects each field that declares a
    ``fingerprint_view``, so the cohort ignores what the fingerprint ignores.
    ``Fingerprint.SORTED`` list fields such as ``scenario_ids`` are sorted into
    canonical order, so two runs of the same scenario set share a cohort however
    the IDs were ordered on the command line. Keys only an older version stored
    are kept, so they still split cohorts.
    """
    comparable: dict[str, Any] = {}
    for key, value in config.items():
        if key in COHORT_EXCLUDED_KEYS:
            continue
        view = _FINGERPRINT_VIEWS.get(key)
        if view is not None and isinstance(value, dict):
            comparable[key] = view(value)
        elif key in _SORTED_FINGERPRINT_KEYS and isinstance(value, list):
            comparable[key] = sorted(value)
        else:
            comparable[key] = value
    return comparable


def validate_run_parameters(*, max_turns: int, error_rate: float, alpha: float) -> None:
    """Reject run settings that would complete with impossible numbers.

    ``max_turns < 1`` grades a placeholder answer without asking the model,
    ``error_rate`` is a probability, and ``alpha`` outside [0, 1] puts
    deployability outside 0-100. Written as ``0 <= x <= 1`` so NaN fails too.
    """
    if max_turns < 1:
        raise ValueError(f"max_turns must be at least 1, got {max_turns!r}")
    if not (0.0 <= error_rate <= 1.0):
        raise ValueError(f"error_rate must be between 0 and 1, got {error_rate!r}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}")


def parse_reference_date(reference_date: str | None, *, strict: bool = False) -> str | None:
    """Validate a ``YYYY-MM-DD`` date and return the weekday name, or None when unset.

    New input goes through ``strict=True`` (via :func:`validate_run_inputs`),
    which demands the zero-padded form. The lenient default also accepts the
    unpadded dates (``2026-3-5``) that older versions stored, so resuming such
    a run still works.
    """
    if not reference_date:
        return None
    try:
        if not isinstance(reference_date, str) or (strict and len(reference_date) != 10):
            raise ValueError("not YYYY-MM-DD")
        parsed_ref = datetime.strptime(reference_date, "%Y-%m-%d")
        if strict and (parsed_ref.year < 2 or parsed_ref.year > 9998):
            raise ValueError("reference date year out of supported range (0002-9998)")
        return parsed_ref.strftime("%A")
    except ValueError:
        raise ValueError(
            f"Invalid --reference-date '{reference_date}'. "
            "Expected format: YYYY-MM-DD (e.g. 2026-03-20)"
        ) from None


def validate_run_inputs(
    *,
    model: str,
    base_url: str,
    backend: str,
    wire_format: str | None,
    max_turns: int,
    concurrency: int,
    temperature: float,
    timeout_seconds: float,
    error_rate: float,
    alpha: float,
    seed: int | None,
    variant_seed: int | None,
    locale: str | None,
    reference_date: str | None,
    decision_judge: DecisionJudgeSet | None,
    decision_judge_base_url: str | None,
    decision_judge_model: str | None,
    decision_judge_api_key: str | None,
    resolved: list[ScenarioDefinition],
    reviewer: ReviewerSettings | None = None,
    extra_params: dict[str, Any] | None = None,
) -> None:
    """Validate benchmark run arguments before sending any probe or model requests."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string")
    validate_http_url(base_url, what="base_url")
    if backend and backend.lower() not in ACCEPTED_BACKEND_LABELS:
        raise ValueError(f"Unsupported backend: {backend}. Supported: {', '.join(BACKEND_LABELS)}")
    resolve_wire_format(wire_format, base_url)

    for name, val in (
        ("max_turns", max_turns),
        ("concurrency", concurrency),
        ("seed", seed),
        ("variant_seed", variant_seed),
    ):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
            raise ValueError(f"{name} must be an integer, got {val!r}")
    for name, num in (
        ("temperature", temperature),
        ("timeout_seconds", timeout_seconds),
        ("error_rate", error_rate),
        ("alpha", alpha),
    ):
        if isinstance(num, bool) or not isinstance(num, int | float):
            raise ValueError(f"{name} must be a number, got {num!r}")

    validate_run_parameters(max_turns=max_turns, error_rate=error_rate, alpha=alpha)
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency!r}")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(
            f"timeout_seconds must be a finite number greater than 0, got {timeout_seconds!r}"
        )
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")

    parse_reference_date(reference_date, strict=True)
    decision_judge_config(
        decision_judge_base_url,
        decision_judge_model,
        decision_judge_api_key,
        decision_judge,
    )

    if reviewer is not None:
        validate_reviewer(reviewer)
        reject_held_out(resolved)
        reject_conversation_override(extra_params)

    if not resolved:
        raise ValueError("No scenarios to run")
    if locale is not None or variant_seed is not None:
        preview = prepare_scenarios(resolved, variant_seed=variant_seed, locale=locale)
        if locale is not None and not preview:
            raise ValueError(f"None of the selected scenarios support --locale {locale}.")


def build_run_config(
    settings: RunSettings,
    *,
    scenarios: list[ScenarioDefinition],
    metadata: dict[str, Any],
    scenario_packs: list[dict[str, Any]] | None = None,
    perf_preset: str | None = None,
    perf_passes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the persisted config and its deterministic comparison fingerprint.

    The fingerprint decides which runs the leaderboard groups together, so the
    key set and value shapes here are a stored contract: changing them
    re-cohorts every historical run. ``perf_preset`` names the preset of the
    ``--perf`` samples attached to the run, or None when there are none, and
    ``perf_passes`` lists the passes of a multi-pass plan. Neither enters the
    fingerprint or the cohort.
    """
    inputs = _Inputs(settings, scenarios, scenario_packs, perf_preset, perf_passes)
    config: dict[str, Any] = {}
    fingerprint_config: dict[str, Any] = {}
    for field in RUN_CONFIG_FIELDS:
        value = field.value(inputs)
        if not field.presence.keeps(value):
            continue
        config[field.key] = value
        if field.fingerprint is Fingerprint.INCLUDE:
            view = field.fingerprint_view
            fingerprint_config[field.key] = view(value) if view is not None else value
        elif field.fingerprint is Fingerprint.SORTED:
            fingerprint_config[field.key] = sorted(value)
    config[CONFIG_FINGERPRINT_KEY] = comparison_fingerprint(fingerprint_config, metadata)
    return config


def resume_mismatches(
    previous: dict[str, Any],
    current: dict[str, Any],
    *,
    base_url: str | None = None,
    judge_base_url: str | None = None,
    wire_format: str | None = None,
) -> list[str]:
    """Name every scoring condition in which a stored run differs from the current one.

    Both arguments are configs from :func:`build_run_config` (``previous`` may
    come from an older version).  Messages follow stored key order.
    ``base_url`` is the current run's unredacted URL. With it, a run stored
    before endpoint identities were canonical still resumes under any spelling
    of the same endpoint; ``wire_format`` is the current ``--format`` choice,
    detected from ``base_url`` when None. ``judge_base_url`` is the current
    decision judge's unredacted URL and does the same for the judge.
    """
    previous = _with_current_endpoint_ids(
        previous, current, base_url, judge_base_url, wire_format=wire_format
    )
    mismatches: list[str] = []
    for field in RUN_CONFIG_FIELDS:
        check = field.resume
        if check is None:
            continue
        if check.absent is Absent.SKIP and field.key not in previous:
            continue
        old = previous.get(field.key, check.unset)
        new = current.get(field.key, check.unset)
        if check.describe is not None:
            message = check.describe(old, new)
        else:
            message = field.key if old != new else None
        if message is not None:
            mismatches.append(message)
    return mismatches


def _with_current_endpoint_ids(
    previous: dict[str, Any],
    current: dict[str, Any],
    base_url: str | None,
    judge_base_url: str | None,
    *,
    wire_format: str | None,
) -> dict[str, Any]:
    """Treat an identity the old algorithm computed for this endpoint as the current one.

    Identities used to keep ``/v1`` in the path. A run started before that
    changed must still resume under any spelling of the same server, and the
    stored hash cannot be recomputed, so every legacy identity a spelling of
    the current URL could have produced is accepted instead. The judge speaks
    the OpenAI format, and its stored config holds only a redacted URL, so the
    caller passes the judge's raw URL as ``judge_base_url``.
    """
    updated = dict(previous)
    stored = previous.get("endpoint_id")
    if base_url is not None and stored in legacy_endpoint_identities(
        base_url, wire_format=resolve_wire_format(wire_format, base_url)
    ):
        updated["endpoint_id"] = current.get("endpoint_id")
    old_judge, new_judge = previous.get("decision_judge"), current.get("decision_judge")
    if (
        isinstance(old_judge, dict)
        and isinstance(new_judge, dict)
        and judge_base_url is not None
        and old_judge.get("endpoint_id") in legacy_endpoint_identities(judge_base_url)
    ):
        updated["decision_judge"] = {**old_judge, "endpoint_id": new_judge.get("endpoint_id")}
    return updated
