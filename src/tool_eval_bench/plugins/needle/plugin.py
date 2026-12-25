"""Needle-in-a-haystack plugin: orchestrator and report rendering."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS
from tool_eval_bench.domain.plugin import (
    BenchmarkPlugin,
    BenchmarkResult,
    OnPluginProgress,
    final_answer_text,
    raise_for_transport_error,
)
from tool_eval_bench.plugins._runner import (
    ItemOutcome,
    accuracy_result_details,
    classify_item_outcome,
    escape_md_cell,
    item_outcome_fields,
    rating_for_score_thresholds,
    run_concurrent_items,
)
from tool_eval_bench.plugins.needle.haystack import (
    NeedleCase,
    build_needle_messages,
    grade_response,
)

logger = logging.getLogger(__name__)

_MAX_ANSWER_TOKENS = 256
_RETRY_ANSWER_TOKENS = 2048
_NEEDLE_THRESHOLDS = (98.0, 90.0, 75.0, 50.0)
_PASS_KEY = "found"


def _rating_for_accuracy(accuracy: float) -> str:
    return rating_for_score_thresholds(accuracy, _NEEDLE_THRESHOLDS)


def _needle_error_row(case: NeedleCase) -> dict[str, Any]:
    return {
        "cell_id": case.cell_id,
        "context_tokens": case.context_tokens,
        "depth_percent": case.depth_percent,
        "question": case.question,
        "expected": case.answer,
        **item_outcome_fields(ItemOutcome.ERROR, pass_key=_PASS_KEY),
        "model_response": "",
    }


class NeedlePlugin(BenchmarkPlugin):
    """Needle-in-a-haystack retrieval across a context-length/depth grid."""

    @property
    def name(self) -> str:
        return "needle"

    @property
    def description(self) -> str:
        return "Needle-in-a-haystack retrieval across context lengths and depths"

    async def run(
        self,
        adapter: BackendAdapter,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        seed: int | None = None,
        extra_params: dict[str, Any] | None = None,
        on_progress: OnPluginProgress | None = None,
        **kwargs: Any,
    ) -> BenchmarkResult:
        """Run every case in the grid and score retrieval accuracy."""
        cases: list[NeedleCase] = list(kwargs.get("cases") or [])
        concurrency: int = kwargs.get("concurrency", 1)
        context_size: int = kwargs.get("context_size", 0)

        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")

        total = len(cases)
        if total == 0:
            return BenchmarkResult(
                plugin_name="needle",
                score=0.0,
                score_label="0/0",
                rating=_rating_for_accuracy(0),
                details={"retrieved": 0, "total": 0},
            )

        total_tokens = 0
        t_start = time.monotonic()

        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)

        async def eval_one(idx: int, case: NeedleCase) -> dict[str, Any]:
            nonlocal total_tokens
            case_seed = None if seed is None else seed + idx
            content = ""
            truncated = False
            messages = await asyncio.to_thread(build_needle_messages, case, seed=case_seed)
            try:
                response = await adapter.chat_completion(
                    model=model,
                    messages=messages,
                    tools=None,
                    temperature=temperature,
                    max_tokens=_MAX_ANSWER_TOKENS,
                    timeout_seconds=timeout_seconds,
                    api_key=api_key,
                    base_url=base_url,
                    extra_params=extra or None,
                )
                raise_for_transport_error(response)
                total_tokens += (response.prompt_tokens or 0) + (response.completion_tokens or 0)
                answer_text = final_answer_text(response)
                if answer_text is None:
                    retry_budget = _RETRY_ANSWER_TOKENS
                    if context_size > 0 and response.prompt_tokens:
                        retry_budget = min(retry_budget, context_size - response.prompt_tokens)
                    if retry_budget > _MAX_ANSWER_TOKENS:
                        response = await adapter.chat_completion(
                            model=model,
                            messages=messages,
                            tools=None,
                            temperature=temperature,
                            max_tokens=retry_budget,
                            timeout_seconds=timeout_seconds,
                            api_key=api_key,
                            base_url=base_url,
                            extra_params=extra or None,
                        )
                        raise_for_transport_error(response)
                        total_tokens += (response.prompt_tokens or 0) + (
                            response.completion_tokens or 0
                        )
                        answer_text = final_answer_text(response)
                if answer_text is None:
                    truncated = True
                else:
                    content = answer_text
            except Exception as exc:
                logger.debug("Error on needle cell %s: %s", case.cell_id, exc)
                return _needle_error_row(case)

            if truncated:
                outcome = ItemOutcome.TRUNCATED
            else:
                outcome = (
                    ItemOutcome.CORRECT if grade_response(case, content) else ItemOutcome.WRONG
                )
            return {
                "cell_id": case.cell_id,
                "context_tokens": case.context_tokens,
                "depth_percent": case.depth_percent,
                "question": case.question,
                "expected": case.answer,
                **item_outcome_fields(outcome, pass_key=_PASS_KEY),
                "model_response": content[:500],
            }

        results = await run_concurrent_items(
            cases,
            concurrency=concurrency,
            plugin_name=self.name,
            evaluate_item=eval_one,
            on_crash=lambda case, _exc: _needle_error_row(case),
            on_progress=on_progress,
        )

        duration = time.monotonic() - t_start
        classified = [(r, classify_item_outcome(r, pass_key=_PASS_KEY)) for r in results]
        retrieved = sum(1 for _, o in classified if o is ItemOutcome.CORRECT)
        error_count = sum(1 for _, o in classified if o is ItemOutcome.ERROR)
        truncated_count = sum(1 for _, o in classified if o is ItemOutcome.TRUNCATED)
        accuracy = retrieved / total * 100

        lengths = sorted({c.context_tokens for c in cases})
        depths = sorted({c.depth_percent for c in cases})
        by_length = {
            str(length): _accuracy_of(r for r in results if r["context_tokens"] == length)
            for length in lengths
        }
        by_depth = {
            f"{depth:.2f}": _accuracy_of(r for r in results if r["depth_percent"] == depth)
            for depth in depths
        }

        return BenchmarkResult(
            plugin_name="needle",
            score=round(accuracy, 2),
            score_label=f"{accuracy:.1f}% ({retrieved}/{total} needles retrieved)",
            rating=_rating_for_accuracy(accuracy),
            details=accuracy_result_details(
                correct=retrieved,
                total=total,
                errors=error_count,
                truncated=truncated_count,
                correct_key="retrieved",
                extra={
                    "context_size": context_size,
                    "context_lengths": lengths,
                    "depths": depths,
                    "by_length": by_length,
                    "by_depth": by_depth,
                    "effective_context": _effective_context(lengths, by_length),
                    "cells": [
                        {
                            "context_tokens": r["context_tokens"],
                            "depth_percent": r["depth_percent"],
                            "found": o is ItemOutcome.CORRECT,
                            **({"error": True} if o is ItemOutcome.ERROR else {}),
                            **({"truncated": True} if o is ItemOutcome.TRUNCATED else {}),
                        }
                        for r, o in classified
                    ],
                },
            ),
            item_results=results,
            metadata={"dataset": "synthetic (generated locally)"},
            duration_seconds=round(duration, 2),
            total_tokens=total_tokens,
        )

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render the retrieval grid and the failing cells."""
        d = result.details
        lengths: list[int] = d.get("context_lengths", [])
        depths: list[float] = d.get("depths", [])
        effective = d.get("effective_context")

        lines = [
            "## Needle in a Haystack — Retrieval",
            "",
            f"**Retrieval Accuracy:** {d.get('accuracy', 0):.1f}% "
            f"({d.get('retrieved', 0)}/{d.get('total', 0)})",
            f"**Rating:** {result.rating}",
            f"**Context Window:** {d.get('context_size', 0):,} tokens",
            (
                f"**Effective Context:** ~{effective:,} tokens (estimated; largest fully retrieved length)"
                if effective
                else "**Effective Context:** none (no length retrieved every depth)"
            ),
            f"*{ESTIMATE_NOTE}*",
            f"**Duration:** {result.duration_seconds:.1f}s",
            f"**Tokens:** {result.total_tokens:,}",
            "",
        ]

        classified = [
            (r, classify_item_outcome(r, pass_key=_PASS_KEY)) for r in result.item_results
        ]
        if lengths and depths:
            found = {
                (r["context_tokens"], r["depth_percent"]): o is ItemOutcome.CORRECT
                for r, o in classified
            }
            lines.extend(
                [
                    "### Retrieval Grid",
                    "",
                    "Rows are needle depth, columns are haystack size.",
                    "",
                    "| Depth | " + " | ".join(estimated_size_label(n) for n in lengths) + " |",
                    "|---" * (len(lengths) + 1) + "|",
                ]
            )
            for depth in depths:
                cells = " | ".join(
                    "✅" if found.get((length, depth)) else "❌" for length in lengths
                )
                lines.append(f"| {depth:.0%} | {cells} |")
            lines.append("")

        by_length = d.get("by_length", {})
        if by_length:
            lines.extend(
                [
                    "### Accuracy by Haystack Size",
                    "",
                    "| Context (estimated tokens) | Accuracy |",
                    "|---|---:|",
                ]
            )
            for length in lengths:
                lines.append(f"| ~{length:,} | {by_length.get(str(length), 0):.1f}% |")
            lines.append("")

        failures = [(r, o) for r, o in classified if o is not ItemOutcome.CORRECT]
        if failures:
            truncated = [r for r, o in failures if o is ItemOutcome.TRUNCATED]
            lines.extend([f"### Missed Needles ({len(failures)} total)", ""])
            if truncated:
                lines.extend(
                    [
                        f"- **Truncated**: {len(truncated)}. The token budget ran out while "
                        "reasoning before an answer was written.",
                        "",
                    ]
                )
            lines.extend(["| Cell | Expected | Model response |", "|---|---|---|"])
            for f, o in failures:
                if o is ItemOutcome.ERROR:
                    response = "*(request failed)*"
                elif o is ItemOutcome.TRUNCATED:
                    response = "*(truncated)*"
                else:
                    response = escape_md_cell(f.get("model_response"), 120) or "*(empty)*"
                lines.append(f"| `{f['cell_id']}` | `{f['expected']}` | {response} |")
            lines.append("")

        return lines


ESTIMATE_NOTE = (
    "Haystack sizes are estimated at 4 characters per token. Common tokenizers "
    "pack more characters into each token, so the real prompts run 10-17% "
    "smaller than labelled."
)


def estimated_size_label(tokens: int) -> str:
    """Short grid label for a haystack size, marked as an estimate (``~126K``)."""
    return f"~{tokens // 1024}K"


def _accuracy_of(rows: Any) -> float:
    """Percentage of *rows* that retrieved their needle."""
    rows = list(rows)
    if not rows:
        return 0.0
    hits = sum(
        1 for r in rows if classify_item_outcome(r, pass_key=_PASS_KEY) is ItemOutcome.CORRECT
    )
    return round(hits / len(rows) * 100, 1)


def _effective_context(lengths: list[int], by_length: dict[str, float]) -> int | None:
    """Largest haystack size that retrieved the needle at every depth."""
    passing = [length for length in lengths if by_length.get(str(length), 0.0) >= 100.0]
    return max(passing) if passing else None
