"""Card panel slot allocator, vertical/horizontal stackers, and missing-data hints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tool_eval_bench.storage.reports.card._primitives import HINT_H, GhostKind, missing_panel
from tool_eval_bench.storage.reports.card._theme import DECODE, GAP, PASS, PREFILL, TOOL, Box


@dataclass(frozen=True)
class Slot:
    """A panel (or a row of panels) and the height range it can use well.

    Space left once every data slot reaches its maximum goes to ``sink`` slots,
    else to data slots that are not ``rigid``, and only then to ``hint`` strips,
    which grow into placeholder panels when there is nothing else to show.
    """

    draw: Callable[[Box], str]
    min_h: float
    max_h: float
    sink: bool = False
    hint: bool = False
    rigid: bool = False
    floor: float | None = None

    @property
    def floor_h(self) -> float:
        return self.min_h if self.floor is None else min(self.floor, self.min_h)


def allocate(available: float, slots: list[Slot]) -> list[float]:
    heights = [s.min_h for s in slots]
    left = available - sum(heights)
    if left < 0:
        # Short on room: every slot gives up a share of its slack above its floor.
        slack = [s.min_h - s.floor_h for s in slots]
        if sum(slack) >= -left:
            ratio = -left / sum(slack)
            return [round(h - d * ratio) for h, d in zip(heights, slack, strict=True)]
        floors = [s.floor_h for s in slots]
        scale = available / sum(floors) if sum(floors) else 0.0
        return [round(h * scale) for h in floors]
    while left > 0.5:
        growable = [i for i, s in enumerate(slots) if not s.hint and heights[i] < s.max_h - 0.01]
        if not growable:
            break
        share = left / len(growable)
        for i in growable:
            add = min(share, slots[i].max_h - heights[i])
            heights[i] += add
            left -= add
    if left > 0.5:
        takers = (
            [i for i, s in enumerate(slots) if s.sink]
            or [i for i, s in enumerate(slots) if not s.hint and not s.rigid]
            or [i for i, s in enumerate(slots) if s.hint]
            or list(range(len(slots)))
        )
        for i in takers:
            heights[i] += left / len(takers)
    return [round(h) for h in heights]


def stack(box: Box, slots: list[Slot]) -> str:
    if not slots:
        return ""
    heights = allocate(box.h - GAP * (len(slots) - 1), slots)
    out = []
    y = box.y
    for slot, h in zip(slots, heights, strict=True):
        out.append(slot.draw(Box(box.x, y, box.w, h)))
        y += h + GAP
    return "".join(out)


def row(slots: list[Slot], weights: list[float] | None = None) -> Slot:
    """Side-by-side slots that share one height."""
    if len(slots) == 1:
        return slots[0]
    weights = weights or [1.0] * len(slots)

    def draw(box: Box) -> str:
        total = sum(weights)
        free = box.w - GAP * (len(slots) - 1)
        out = []
        x = box.x
        for slot, weight in zip(slots, weights, strict=True):
            w = round(free * weight / total)
            out.append(slot.draw(Box(x, box.y, w, box.h)))
            x += w + GAP
        return "".join(out)

    return Slot(
        draw,
        max(s.min_h for s in slots),
        max(s.max_h for s in slots),
        sink=any(s.sink for s in slots),
        hint=all(s.hint for s in slots),
        rigid=all(s.rigid for s in slots),
        floor=max(s.floor_h for s in slots),
    )


@dataclass(frozen=True)
class Hint:
    """Something the session did not measure and the flag that measures it."""

    title: str
    color: str
    message: str
    flags: tuple[str, ...]
    note: str
    ghost: GhostKind


SPEED_HINT = Hint(
    "SPEED",
    DECODE,
    "Speed not measured",
    ("--perf --perf-preset long",),
    "Decode, prefill, and TTFT by context",
    "line",
)
NEEDLE_HINT = Hint(
    "NEEDLE IN A HAYSTACK",
    PASS,
    "Retrieval not measured",
    ("--needle",),
    "A fact hidden at every depth",
    "heatmap",
)
# Only cards without speed numbers show this hint; with them, the tool-calling
# hero tile says it instead. Those cards come from a ``--gsm8k-only``-style run.
TOOL_HINT = Hint(
    "TOOL CALLING",
    TOOL,
    "Tool calling not scored",
    ("drop --*-only",),
    "Tool choice, chaining, recovery",
    "rows",
)
ACCURACY_HINT = Hint(
    "ACCURACY",
    PREFILL,
    "Accuracy not measured",
    ("--gsm8k", "--mmlu-pro", "--ifeval"),
    "Math, knowledge, instructions",
    "bars",
)
HINT_MIN_W = 300.0


def _hint_slot(hint: Hint) -> Slot:
    return Slot(
        lambda b: missing_panel(
            b,
            hint.title,
            hint.color,
            hint.message,
            hint.flags,
            note=hint.note,
            ghost_kind=hint.ghost,
        ),
        HINT_H,
        HINT_H,
        hint=True,
        rigid=True,
    )


def hint_rows(hints: list[Hint], width: float, *, alone: bool = False) -> list[Slot]:
    """Hint strips, up to three to a row, balanced across rows."""
    if not hints:
        return []
    per_row = 1 if alone else max(1, min(3, int((width + GAP) // (HINT_MIN_W + GAP))))
    rows = -(-len(hints) // per_row)
    size = -(-len(hints) // rows)
    return [row([_hint_slot(h) for h in hints[i : i + size]]) for i in range(0, len(hints), size)]
