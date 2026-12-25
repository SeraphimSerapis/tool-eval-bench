"""Scenario selection shared by CLI and web delivery layers."""

from __future__ import annotations

from collections.abc import Sequence

from tool_eval_bench.domain.scenarios import ScenarioDefinition


def resolve_scenarios(
    *,
    short: bool = False,
    scenarios: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    hardmode: bool = False,
    hardmode_only: bool = False,
    pack_scenarios: Sequence[ScenarioDefinition] = (),
    pack_only: bool = False,
    locale: str | None = None,
) -> list[ScenarioDefinition]:
    """Resolve scenarios from explicit filter parameters.

    Priority: ``scenarios`` (individual IDs) > ``categories`` > ``short`` > all.
    Explicit IDs resolve against the complete public registry, so naming a
    Hard Mode ID opts that scenario in without enabling the full Hard Mode
    suite. The default pool still excludes Hard Mode. ``hardmode_only`` runs
    Category P scenarios exclusively; ``hardmode`` adds Category P scenarios to
    whichever base set is selected. ``pack_scenarios`` appends held-out packs;
    ``pack_only`` runs those alone.
    """
    from tool_eval_bench.evals.scenarios import (
        ALL_SCENARIOS,
        ALL_SCENARIOS_WITH_HARDMODE,
        HARDMODE_SCENARIOS,
        SCENARIOS,
    )

    if pack_only:
        if not pack_scenarios:
            raise ValueError("--pack-only requires at least one --scenario-pack")
        base = list(pack_scenarios)
    elif hardmode_only:
        base = list(HARDMODE_SCENARIOS)
    elif scenarios:
        base = list(ALL_SCENARIOS_WITH_HARDMODE)
    elif short:
        base = list(SCENARIOS)
        if hardmode:
            base.extend(HARDMODE_SCENARIOS)
    elif hardmode:
        base = list(ALL_SCENARIOS_WITH_HARDMODE)
    else:
        base = list(ALL_SCENARIOS)

    # load_scenario_packs has already rejected IDs that collide with the
    # public suite, whatever the selection flags.
    if pack_scenarios and not pack_only:
        base.extend(pack_scenarios)

    if scenarios:
        requested = set(scenarios)
        known_ids = {scenario.id for scenario in base}
        unknown = sorted(requested - known_ids)
        if unknown:
            raise ValueError(f"Unknown scenarios: {', '.join(unknown)}")
        selected = [s for s in base if s.id in requested]
    elif categories:
        cats = {c.upper() for c in categories}
        selected = [s for s in base if s.category.value in cats]
    else:
        selected = base
    return _locale_subset(selected, locale=locale, explicit_scenarios=bool(scenarios))


def _locale_subset(
    selected: list[ScenarioDefinition],
    *,
    locale: str | None,
    explicit_scenarios: bool,
) -> list[ScenarioDefinition]:
    """Keep the scenarios ``locale`` supports, so previews and totals match the run.

    Explicitly named IDs that cannot run in a locale are an error rather than a
    silent skip.
    """
    if locale is None:
        return selected
    from tool_eval_bench.evals.locales import ineligible_ids, is_eligible

    if explicit_scenarios and (named := ineligible_ids(selected)):
        raise ValueError(
            f"--locale {locale} does not support {', '.join(named)}; see docs/locales.md."
        )
    kept = [s for s in selected if is_eligible(s.id)]
    if not kept:
        raise ValueError(f"None of the selected scenarios support --locale {locale}.")
    return kept
