"""Benchmark plugin package — pluggable benchmark modules.

Built-in plugins:
- ``tool-eval``: The 69-scenario tool-call quality benchmark (original).
- ``gsm8k``: Grade School Math 8K accuracy benchmark.
"""

from tool_eval_bench.plugins._runner import (
    ItemOutcome,
    accuracy_interval_text,
    classify_item_outcome,
)

__all__ = [
    "ItemOutcome",
    "accuracy_interval_text",
    "classify_item_outcome",
]
