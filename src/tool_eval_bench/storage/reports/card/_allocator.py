"""Card panel slot allocator and vertical/horizontal stackers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tool_eval_bench.storage.reports.card._theme import GAP, Box


@dataclass(frozen=True)
class Slot:
    """A panel (or a row of panels) and the height range it can use well.

    Space left once every slot reaches its maximum goes to ``sink`` slots,
    else to slots that are not ``rigid``, and finally evenly across all slots.
    """

    draw: Callable[[Box], str]
    min_h: float
    max_h: float
    sink: bool = False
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
        growable = [i for i, s in enumerate(slots) if heights[i] < s.max_h - 0.01]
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
            or [i for i, s in enumerate(slots) if not s.rigid]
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
        rigid=all(s.rigid for s in slots),
        floor=max(s.floor_h for s in slots),
    )
