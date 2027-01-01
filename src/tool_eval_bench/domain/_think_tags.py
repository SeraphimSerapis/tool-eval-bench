"""Shared linear-time ``<think...>`` opening-tag matching for domain parsers."""

from __future__ import annotations

# Fold ASCII A-Z only so every index in the folded string matches ``text`` 1:1
# (str.lower() expands characters like U+0130 'İ' -> 'i\u0307', shifting slices).
ASCII_LOWER_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)
OPEN_THINK_PREFIX = "<think"
CLOSE_THINK_TAG = "</think>"


def match_open_think_at(text: str, lower: str, start: int) -> int | None:
    """Return the index past an opening ``<think...>`` tag at *start*, or ``None``.

    Rejects candidate ``<think ...`` prefixes when an intervening ``<`` appears
    before the closing ``>``.
    """
    if not lower.startswith(OPEN_THINK_PREFIX, start):
        return None
    after = start + len(OPEN_THINK_PREFIX)
    if after >= len(text):
        return None
    next_ch = text[after]
    if next_ch == ">":
        return after + 1
    if next_ch.isspace():
        next_lt = text.find("<", after + 1)
        gt = text.find(">", after + 1, None if next_lt == -1 else next_lt)
        return gt + 1 if gt != -1 else None
    return None


def find_open_think(
    text: str,
    lower: str,
    start: int,
    *,
    stop_before: int | None = None,
) -> tuple[int, int] | None:
    """Find the first ``<think...>`` tag at or after *start* in linear time.

    Rejects candidate ``<think ...`` prefixes that encounter an intervening
    ``<`` before ``>`` or whose closing ``>`` does not precede *stop_before*.
    Advancing the scan cursor to the intervening ``<`` guarantees O(N) time.
    """
    text_len = len(text)
    limit = text_len if stop_before is None else min(stop_before, text_len)
    search_from = start
    while search_from < limit:
        open_idx = lower.find(OPEN_THINK_PREFIX, search_from, limit)
        if open_idx == -1:
            return None
        after = open_idx + len(OPEN_THINK_PREFIX)
        if after >= limit:
            return None
        next_ch = text[after]
        if next_ch == ">":
            return (open_idx, after + 1)
        if next_ch.isspace():
            next_lt = text.find("<", after + 1, limit)
            scan_end = limit if next_lt == -1 else next_lt
            gt = text.find(">", after + 1, scan_end)
            if gt != -1:
                return (open_idx, gt + 1)
            if next_lt == -1:
                return None
            search_from = next_lt
            continue
        search_from = after
    return None
