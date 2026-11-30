"""Helpers shared across expanded hard-mode scenarios."""

from __future__ import annotations

from typing import Any

from tool_eval_bench.evals.helpers import as_str, positive_argument_contains


def query_mentions(value: Any, term: str) -> bool:
    """Match a search term positively even inside snake_case file names."""
    return positive_argument_contains(as_str(value).replace("_", " "), term)
