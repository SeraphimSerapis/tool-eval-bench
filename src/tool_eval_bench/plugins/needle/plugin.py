"""Needle-in-a-haystack plugin — orchestrator and report rendering.

Implements ``BenchmarkPlugin`` for retrieval across a (context length x depth)
grid.  Unlike the dataset-backed plugins, every case is generated locally from
the shared filler pool, so the benchmark needs no download and no cache.
"""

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
from tool_eval_bench.plugins.needle.haystack import (
    NeedleCase,
    build_needle_messages,
    grade_response,
)

logger = logging.getLogger(__name__)

# A retrieved fact is short.  The initial budget covers a direct answer or brief
# thinking without paying for an essay; if a reasoning model exhausts it before
# writing an answer, one retry raises the cap up to _RETRY_ANSWER_TOKENS.
_MAX_ANSWER_TOKENS = 256
_RETRY_ANSWER_TOKENS = 2048


def _rating_for_accuracy(accuracy: float) -> str:
    if accuracy >= 98:
        return "★★★★★ Excellent"
    if accuracy >= 90:
        return "★★★★ Good"
    if accuracy >= 75:
        return "★★★ Adequate"
    if accuracy >= 50:
        return "★★ Weak"
    return "★ Poor"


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

        sem = asyncio.Semaphore(concurrency)
        results: list[dict[str, Any]] = [{} for _ in range(total)]
        retrieved = 0
        error_count = 0
        truncated_count = 0
        total_tokens = 0
        progress_counter = 0
        progress_lock = asyncio.Lock()
        progress_error: BaseException | None = None
        t_start = time.monotonic()

        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)

        async def eval_one(idx: int, case: NeedleCase) -> None:
            nonlocal retrieved, total_tokens, error_count, truncated_count, progress_counter
            nonlocal progress_error

            # Vary the haystack per cell so two cells never share a prefix the
            # server could serve from cache instead of actually reading.
            case_seed = None if seed is None else seed + idx

            content = ""
            truncated = False
            async with sem:
                # Building a 100K-token document is CPU work, not I/O; keep it
                # off the event loop and inside the semaphore so only active
                # concurrency slots allocate large haystacks at once.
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
                    total_tokens += (response.prompt_tokens or 0) + (
                        response.completion_tokens or 0
                    )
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
                        truncated_count += 1
                        content = ""
                    else:
                        content = answer_text
                    is_error = False
                except Exception as exc:
                    logger.debug("Error on needle cell %s: %s", case.cell_id, exc)
                    is_error = True
                    error_count += 1

            found = False if (is_error or truncated) else grade_response(case, content)
            if found:
                retrieved += 1

            result_dict: dict[str, Any] = {
                "cell_id": case.cell_id,
                "context_tokens": case.context_tokens,
                "depth_percent": case.depth_percent,
                "question": case.question,
                "expected": case.answer,
                "found": found,
                "is_error": is_error,
                "truncated": truncated,
                "model_response": content[:500],
            }

            if on_progress:
                async with progress_lock:
                    progress_counter += 1
                    try:
                        await on_progress(progress_counter, total, result_dict)
                    except BaseException as exc:
                        if progress_error is None:
                            progress_error = exc
                        raise

            results[idx] = result_dict

        tasks = [eval_one(i, case) for i, case in enumerate(cases)]
        gather_results = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in gather_results:
            if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                raise outcome
        if progress_error is not None:
            raise progress_error
        for i, exc in enumerate(gather_results):
            if isinstance(exc, BaseException):
                logger.error("Needle cell %s crashed: %s", cases[i].cell_id, exc)
                if not results[i]:
                    case = cases[i]
                    results[i] = {
                        "cell_id": case.cell_id,
                        "context_tokens": case.context_tokens,
                        "depth_percent": case.depth_percent,
                        "question": case.question,
                        "expected": case.answer,
                        "found": False,
                        "is_error": True,
                        "model_response": "",
                    }
                    error_count += 1

        duration = time.monotonic() - t_start
        accuracy = retrieved / total * 100
        answered = total - error_count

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
            details={
                "retrieved": retrieved,
                "total": total,
                "answered": answered,
                "errors": error_count,
                "truncated": truncated_count,
                "completion_rate": round(answered / total * 100, 2),
                "status": "incomplete" if error_count else "completed",
                "incomplete": error_count > 0,
                "accuracy": round(accuracy, 2),
                "context_size": context_size,
                "context_lengths": lengths,
                "depths": depths,
                "by_length": by_length,
                "by_depth": by_depth,
                "effective_context": _effective_context(lengths, by_length),
                # The stored row keeps details but not item_results, so this is
                # the only persisted copy of the grid. Coordinates and outcome
                # only: question and response text stay out of storage. An
                # errored or truncated cell is marked so a reader never
                # mistakes it for an ordinary retrieval miss.
                "cells": [
                    {
                        "context_tokens": r["context_tokens"],
                        "depth_percent": r["depth_percent"],
                        "found": r["found"],
                        **({"error": True} if r.get("is_error") else {}),
                        **({"truncated": True} if r.get("truncated") else {}),
                    }
                    for r in results
                ],
            },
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
                f"**Effective Context:** ~{effective:,} tokens (estimated; largest fully "
                "retrieved length)"
                if effective
                else "**Effective Context:** none (no length retrieved every depth)"
            ),
            f"*{ESTIMATE_NOTE}*",
            f"**Duration:** {result.duration_seconds:.1f}s",
            f"**Tokens:** {result.total_tokens:,}",
            "",
        ]

        if lengths and depths:
            found = {
                (r["context_tokens"], r["depth_percent"]): r["found"] for r in result.item_results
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

        failures = [r for r in result.item_results if not r.get("found")]
        if failures:
            truncated = [r for r in failures if r.get("truncated")]
            lines.extend(
                [
                    f"### Missed Needles ({len(failures)} total)",
                    "",
                ]
            )
            if truncated:
                lines.extend(
                    [
                        f"- **Truncated**: {len(truncated)}. The token budget ran out while "
                        "reasoning before an answer was written.",
                        "",
                    ]
                )
            lines.extend(
                [
                    "| Cell | Expected | Model response |",
                    "|---|---|---|",
                ]
            )
            for f in failures:
                response = (f.get("model_response") or "").replace("|", "\\|").replace("\n", " ")
                if len(response) > 120:
                    response = response[:117] + "…"
                if f.get("is_error"):
                    response = "*(request failed)*"
                elif f.get("truncated"):
                    response = "*(truncated)*"
                lines.append(
                    f"| `{f['cell_id']}` | `{f['expected']}` | {response or '*(empty)*'} |"
                )
            lines.append("")

        return lines


ESTIMATE_NOTE = (
    "Haystack sizes are estimated at 4 characters per token. Common tokenizers "
    "pack more characters into each token, so the real prompts run 10-17% "
    "smaller than labelled."
)
"""Caveat shown next to every needle size, in the console and the report."""


def estimated_size_label(tokens: int) -> str:
    """Short grid label for a haystack size, marked as an estimate (``~126K``)."""
    return f"~{tokens // 1024}K"


def _accuracy_of(rows: Any) -> float:
    """Percentage of *rows* that retrieved their needle."""
    rows = list(rows)
    if not rows:
        return 0.0
    return round(sum(1 for r in rows if r["found"]) / len(rows) * 100, 1)


def _effective_context(lengths: list[int], by_length: dict[str, float]) -> int | None:
    """Largest haystack size that retrieved the needle at every depth.

    This is the number worth quoting: a model advertising 128K that misses a
    needle at 32K does not have 128K of usable context, whatever the config
    says.  ``None`` means even the smallest length tested had a miss.
    """
    passing = [length for length in lengths if by_length.get(str(length), 0.0) >= 100.0]
    return max(passing) if passing else None
