"""The data a shareable results card renders.

A card summarises one benchmark session on a single image: speed, long-context
behaviour, retrieval, and tool-calling quality. ``application.card_data``
assembles a :class:`CardData` from stored runs and ``storage.reports.card``
renders it. Everything here is already safe to publish: no session id, run id,
hostname, or server URL belongs on a card, so none has a field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

CardLayout = Literal["portrait", "landscape"]


class NeedleCellOutcome(StrEnum):
    """Mutually exclusive outcome of one needle-in-a-haystack cell."""

    FOUND = "found"
    MISSED = "missed"
    ERROR = "error"


class SuiteMode(StrEnum):
    """Mutually exclusive suite classification for a card's tool-eval section."""

    PUBLIC = "public"
    PUBLIC_PLUS_HARDMODE = "public_plus_hardmode"
    HARDMODE_ONLY = "hardmode_only"
    SCENARIO_PACK = "scenario_pack"


@dataclass(frozen=True)
class PerfPoint:
    """One throughput cell, averaged over its measurement runs.

    ``tg_tps`` is per-request decode speed; ``tg_tps_total`` is the aggregate
    across all concurrent requests. ``ttft_ms`` is the cold time to first token.
    ``cached_ttft_ms`` is the time to first token when the depth prefix was
    already cached, and is ``None`` unless the sweep measured it.
    ``tg_estimated`` marks a per-request decode speed derived by dividing the
    aggregate by the concurrency because the run did not store a measured one.
    ``stream_buffered`` marks cells where the server buffered SSE response chunks.
    """

    depth: int
    concurrency: int
    pp_tps: float
    tg_tps: float
    tg_tps_total: float
    ttft_ms: float
    cached_ttft_ms: float | None = None
    pp_estimated: bool = False
    tg_estimated: bool = False
    stream_buffered: bool = False


@dataclass(frozen=True)
class PerfSummary:
    """Grouped throughput sweep summary derived from :class:`CardData`."""

    preset: str | None = None
    pp: int | None = None
    tg: int | None = None
    points: tuple[PerfPoint, ...] = ()
    failed_cells: int = 0
    incomplete: bool = False


@dataclass(frozen=True)
class NeedleCell:
    """One grid cell. An errored cell got no answer and has ``found=False``."""

    context_tokens: int
    depth_percent: float
    found: bool
    error: bool = False

    def __post_init__(self) -> None:
        if self.found and self.error:
            raise ValueError("NeedleCell cannot have both found=True and error=True")

    @property
    def outcome(self) -> NeedleCellOutcome:
        """Mutually exclusive outcome for this cell."""
        if self.error:
            return NeedleCellOutcome.ERROR
        if self.found:
            return NeedleCellOutcome.FOUND
        return NeedleCellOutcome.MISSED


@dataclass(frozen=True)
class NeedleSummary:
    """Needle-in-a-haystack retrieval grid.

    ``effective_context`` is the largest haystack retrieved at every depth, or
    ``None`` when no length passed at every depth. It is an estimate in
    tokens. ``cells`` holds every measured cell, including cells whose request
    errored, for example a context overflow. Those carry ``error=True`` and are
    counted in ``errors``, so a server failure never reads as a retrieval
    miss. ``accuracy`` is found cells over answered cells, so errors do not
    count against it; it is 0.0 when no cell was answered.
    """

    cells: tuple[NeedleCell, ...]
    accuracy: float
    effective_context: int | None
    errors: int = 0

    @property
    def accuracy_or_none(self) -> float | None:
        """Return ``accuracy`` when finite, or ``None`` when non-finite (e.g. NaN)."""
        return self.accuracy if math.isfinite(self.accuracy) else None


@dataclass(frozen=True)
class CategoryScore:
    """A tool-eval category, as a 0-100 percentage."""

    code: str
    name: str
    percent: float


@dataclass(frozen=True)
class ToolEvalSummary:
    """Tool-calling quality. ``score`` is 0-100.

    With ``trials`` above 1, ``score`` and category percentages are the mean
    across completed trials and the counts are per trial, rounded so they still
    sum to ``total``. ``total`` counts scored scenarios; ``excluded`` counts
    selected scenarios dropped from scoring after an infrastructure failure.

    ``suite_size`` is the scenario count of the suite the selection is compared
    against: the public suite, the public suite plus Hard Mode, or Hard Mode
    alone for ``hardmode_only``. A run is a subset when ``total + excluded`` is
    below it. ``None`` means unknown, for example a scenario pack or a run from
    an older registry, and then no subset mark is drawn. ``scenario_pack`` marks
    scenarios loaded from a ``--scenario-pack`` rather than the public suite.
    """

    score: float
    rating: str
    passed: int
    partial: int
    failed: int
    total: int
    categories: tuple[CategoryScore, ...] = ()
    safety_capped: bool = False
    hardmode: bool = False
    trials: int = 1
    suite_size: int | None = None
    excluded: int = 0
    hardmode_only: bool = False
    scenario_pack: bool = False
    #: The reviewer model of a paired run, whose score belongs to the pair.
    reviewer: str | None = None

    def __post_init__(self) -> None:
        if not self.hardmode and self.hardmode_only:
            raise ValueError("ToolEvalSummary cannot have hardmode=False and hardmode_only=True")
        if self.scenario_pack and self.hardmode_only:
            raise ValueError(
                "ToolEvalSummary cannot have scenario_pack=True and hardmode_only=True"
            )

    @property
    def suite_mode(self) -> SuiteMode:
        """Mutually exclusive suite classification for this summary."""
        if self.scenario_pack:
            return SuiteMode.SCENARIO_PACK
        if self.hardmode_only:
            return SuiteMode.HARDMODE_ONLY
        if self.hardmode:
            return SuiteMode.PUBLIC_PLUS_HARDMODE
        return SuiteMode.PUBLIC


@dataclass(frozen=True)
class AccuracyResult:
    """An external accuracy benchmark such as GSM8K. ``accuracy`` is 0-1.

    ``accuracy`` is correct answers over answered items, or NaN when every item
    errored. ``errors`` counts items whose request failed and ``items`` the
    items attempted, when known, so a card can say a score rests on only part
    of the set.
    """

    name: str
    accuracy: float
    detail: str | None = None
    errors: int = 0
    items: int | None = None

    @property
    def accuracy_or_none(self) -> float | None:
        """Return ``accuracy`` when finite, or ``None`` when non-finite (e.g. NaN)."""
        return self.accuracy if math.isfinite(self.accuracy) else None


@dataclass(frozen=True)
class DriftCardSummary:
    """Compact KL-drift telemetry summary rendered on cards when available."""

    mean_kl_nats: float | None
    p95_kl_nats: float | None
    jsd_bits: float | None = None
    tool_kl_nats: float | None = None
    same_top1_pct: float | None = None
    baseline_label: str | None = None
    verdict: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class CardData:
    """Everything one card shows. A ``None`` or empty section renders as not measured."""

    model: str
    tool_version: str
    created_at: str
    engine: str | None = None
    engine_version: str | None = None
    quantization: str | None = None
    hardware: str | None = None
    max_context: int | None = None
    perf_preset: str | None = None
    perf_pp: int | None = None
    perf_tg: int | None = None
    perf: tuple[PerfPoint, ...] = ()
    tool_eval: ToolEvalSummary | None = None
    needle: NeedleSummary | None = None
    accuracy: tuple[AccuracyResult, ...] = field(default_factory=tuple)
    seed: int | None = None
    # A short prefix of the config fingerprint, so a reader can tell whether two
    # cards measured the same configuration. It identifies a configuration, not
    # a person or a machine.
    fingerprint: str | None = None
    # Grid cells that produced no usable sample, and whether the sweep stopped
    # before its plan finished, for example an interrupted or failed depth pass.
    # A partial sweep must not read as a complete one.
    perf_failed_cells: int = 0
    perf_incomplete: bool = False
    drift: DriftCardSummary | None = None

    @property
    def perf_summary(self) -> PerfSummary | None:
        """Grouped throughput view, or ``None`` when no perf fields are populated."""
        if (
            self.perf_preset is None
            and self.perf_pp is None
            and self.perf_tg is None
            and not self.perf
            and self.perf_failed_cells == 0
            and not self.perf_incomplete
        ):
            return None
        return PerfSummary(
            preset=self.perf_preset,
            pp=self.perf_pp,
            tg=self.perf_tg,
            points=self.perf,
            failed_cells=self.perf_failed_cells,
            incomplete=self.perf_incomplete,
        )
