"""GSM8K benchmark plugin: orchestrates the grade-school math evaluation."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS, ChatMessage
from tool_eval_bench.domain.plugin import (
    BenchmarkPlugin,
    BenchmarkResult,
    OnPluginProgress,
    final_answer_text,
    raise_for_transport_error,
)
from tool_eval_bench.domain.redaction import redact_urls
from tool_eval_bench.plugins._runner import (
    ItemOutcome,
    accuracy_interval_text,
    accuracy_result_details,
    classify_item_outcome,
    escape_md_cell,
    item_outcome_fields,
    rating_for_score_thresholds,
    render_prompt_response_sample,
    run_concurrent_items,
    wrap_collapsible_section,
)
from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem, dataset_revision, load_dataset
from tool_eval_bench.plugins.gsm8k.evaluator import evaluate_answer
from tool_eval_bench.plugins.gsm8k.prompts import build_messages
from tool_eval_bench.plugins.hf_utils import items_sha256

logger = logging.getLogger(__name__)

_GSM8K_THRESHOLDS = (90.0, 75.0, 60.0, 40.0)


def _rating_for_accuracy(accuracy: float) -> str:
    """Map GSM8K accuracy % to a star rating."""
    return rating_for_score_thresholds(accuracy, _GSM8K_THRESHOLDS)


def _gsm8k_error_row(item: GSM8KItem, exc: Exception) -> dict[str, Any]:
    return {
        "index": item.index,
        "question": item.question[:200],
        **item_outcome_fields(ItemOutcome.ERROR),
        "ground_truth": item.ground_truth,
        "extracted_answer": None,
        "extraction_method": "error",
        "error": redact_urls(str(exc)),
        "tokens": 0,
    }


class GSM8KPlugin(BenchmarkPlugin):
    """Grade School Math 8K benchmark plugin."""

    @property
    def name(self) -> str:
        return "gsm8k"

    @property
    def description(self) -> str:
        return "Grade School Math 8K — multi-step arithmetic reasoning accuracy"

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
        """Run GSM8K evaluation."""
        n_shots: int = kwargs.get("n_shots", 8)
        limit: int = kwargs.get("limit", 200)
        shuffle: bool = kwargs.get("shuffle", False)
        force_download: bool = kwargs.get("force_download", False)
        concurrency: int = kwargs.get("concurrency", 1)
        on_download_progress = kwargs.get("on_download_progress")
        preloaded = kwargs.get("_preloaded_items")

        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if limit < 0:
            raise ValueError("limit must be >= 0")
        if n_shots < 0:
            raise ValueError("n_shots must be >= 0")

        if preloaded is not None:
            all_items = list(preloaded)
        else:
            all_items = await asyncio.to_thread(
                load_dataset,
                force_download=force_download,
                on_progress=on_download_progress,
            )
        logger.info("Loaded %d GSM8K test questions", len(all_items))

        shuffle_seed: int | None = None
        if shuffle:
            shuffle_seed = seed if seed is not None else random.randrange(2**32)
            all_items = list(all_items)
            random.Random(shuffle_seed).shuffle(all_items)

        items = all_items[:limit] if limit > 0 else all_items
        total = len(items)
        if total == 0:
            raise ValueError("GSM8K selected no questions to evaluate")
        logger.info("Evaluating %d questions (n_shots=%d)", total, n_shots)

        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)

        t0 = time.monotonic()

        async def _eval(idx: int, item: GSM8KItem) -> dict[str, Any]:
            return await self._evaluate_one(
                adapter,
                item=item,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                n_shots=n_shots,
                extra_params=extra or None,
            )

        item_results = await run_concurrent_items(
            items,
            concurrency=concurrency,
            plugin_name=self.name,
            evaluate_item=_eval,
            on_crash=_gsm8k_error_row,
            on_progress=on_progress,
        )

        elapsed = time.monotonic() - t0
        outcomes = [classify_item_outcome(r) for r in item_results]
        error_count = sum(1 for o in outcomes if o is ItemOutcome.ERROR)
        correct_count = sum(1 for o in outcomes if o is ItemOutcome.CORRECT)
        truncated_count = sum(1 for o in outcomes if o is ItemOutcome.TRUNCATED)
        total_tokens = sum(r.get("tokens", 0) for r in item_results)
        accuracy = correct_count / total * 100

        return BenchmarkResult(
            plugin_name=self.name,
            score=accuracy,
            score_label=f"{accuracy:.1f}% ({correct_count}/{total})",
            rating=_rating_for_accuracy(accuracy),
            details=accuracy_result_details(
                correct=correct_count,
                total=total,
                errors=error_count,
                truncated=truncated_count,
                interval=True,
                extra={
                    "n_shots": n_shots,
                    "dataset_size": len(all_items),
                    "dataset_revision": dataset_revision(),
                    "items_sha256": items_sha256(items),
                    "limit": limit,
                    "shuffle": shuffle,
                    "shuffle_seed": shuffle_seed,
                },
            ),
            item_results=item_results,
            metadata={
                "dataset": "openai/gsm8k",
                "split": "test",
                "n_shots": n_shots,
            },
            duration_seconds=elapsed,
            total_tokens=total_tokens,
        )

    async def _evaluate_one(
        self,
        adapter: BackendAdapter,
        *,
        item: GSM8KItem,
        model: str,
        base_url: str,
        api_key: str | None,
        temperature: float,
        timeout_seconds: float,
        n_shots: int,
        extra_params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Evaluate a single GSM8K question."""
        messages: list[ChatMessage] = build_messages(item.question, n_shots=n_shots)
        try:
            result = await adapter.chat_completion(
                model=model,
                messages=messages,
                tools=None,
                temperature=temperature,
                max_tokens=1024,
                timeout_seconds=timeout_seconds,
                api_key=api_key,
                base_url=base_url,
                extra_params=extra_params,
            )
            raise_for_transport_error(result)
            response_text = final_answer_text(result)
            tokens = (result.prompt_tokens or 0) + (result.completion_tokens or 0)
        except Exception as exc:
            logger.debug("Error on question %d: %s", item.index, exc)
            return _gsm8k_error_row(item, exc)

        if response_text is None:
            return {
                "index": item.index,
                "question": item.question[:200],
                **item_outcome_fields(ItemOutcome.TRUNCATED),
                "ground_truth": item.ground_truth,
                "extracted_answer": None,
                "extraction_method": "truncated",
                "model_response": (result.reasoning or result.content or "")[:1000],
                "tokens": tokens,
            }

        eval_result = evaluate_answer(response_text, item.ground_truth)
        outcome = ItemOutcome.CORRECT if eval_result.correct else ItemOutcome.WRONG
        return {
            "index": item.index,
            "question": item.question[:200],
            **item_outcome_fields(outcome),
            "ground_truth": eval_result.ground_truth,
            "extracted_answer": eval_result.extracted_answer,
            "extraction_method": eval_result.extraction_method,
            "model_response": response_text[:1000],
            "tokens": tokens,
        }

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render GSM8K results as Markdown."""
        details = result.details
        interval = accuracy_interval_text(details)
        md: list[str] = [
            "## GSM8K — Grade School Math",
            "",
            f"- **Accuracy**: **{result.score:.1f}%** ({details['correct']}/{details['total']})",
            *([f"- **95% interval**: {interval}"] if interval else []),
            f"- **Rating**: {result.rating}",
            f"- **Few-shot examples**: {details.get('n_shots', 8)}-shot CoT",
            f"- **Dataset**: openai/gsm8k test ({details.get('dataset_size', '?')} total, "
            f"{details['total']} evaluated)",
            f"- **Duration**: {result.duration_seconds:.1f}s",
        ]
        if result.total_tokens > 0:
            md.append(f"- **Tokens consumed**: {result.total_tokens:,}")
        md.append("")

        methods: dict[str, int] = {}
        for item in result.item_results:
            m = item.get("extraction_method", "unknown")
            methods[m] = methods.get(m, 0) + 1
        if methods:
            md.extend(["### Answer Extraction Methods", "", "| Method | Count |", "|---|---:|"])
            for method, count in sorted(methods.items(), key=lambda x: -x[1]):
                md.append(f"| {method} | {count} |")
            md.append("")

        classified = [(r, classify_item_outcome(r)) for r in result.item_results]
        failures = [(r, o) for r, o in classified if o is not ItemOutcome.CORRECT]
        if not failures:
            return md

        errors = [r for r, o in failures if o is ItemOutcome.ERROR]
        no_extract = [
            r
            for r, o in failures
            if o is ItemOutcome.WRONG and r.get("extraction_method") == "none"
        ]
        wrong_answer = [
            r
            for r, o in failures
            if o is ItemOutcome.WRONG
            and r.get("extraction_method") != "none"
            and r.get("extracted_answer") is not None
        ]
        truncated = [r for r, o in failures if o is ItemOutcome.TRUNCATED]

        md.extend(
            [
                "### Error Analysis",
                "",
                f"- **Total failures**: {len(failures)} / {details['total']}",
            ]
        )
        if no_extract:
            md.append(
                f"- **No answer extracted**: {len(no_extract)} — model did not "
                "produce a recognizable numeric answer (no `#### N` marker, "
                "no 'the answer is N' pattern, no trailing number)"
            )
        if wrong_answer:
            md.append(
                f"- **Wrong answer**: {len(wrong_answer)} — model produced a "
                "numeric answer that didn't match the ground truth"
            )
        if truncated:
            md.append(
                f"- **Truncated**: {len(truncated)}. The token budget ran out while "
                "the model was still reasoning, before any answer."
            )
        if errors:
            md.append(f"- **Server errors**: {len(errors)} — timeouts or API failures")
        md.append("")

        table_rows = [
            "| # | Question (excerpt) | Ground Truth | Extracted | Method | Response (excerpt) |",
            "|---:|---|---:|---:|---|---|",
        ]
        for f, _ in failures:
            ext = f.get("extracted_answer")
            ext_str = f"{ext}" if ext is not None else "—"
            method = f.get("extraction_method", "?")
            question = escape_md_cell(f.get("question"), 120)
            resp = escape_md_cell(f.get("model_response"), 200)
            table_rows.append(
                f"| {f['index']} | {question} | {f['ground_truth']} | {ext_str} | {method} | {resp} |"
            )
        md.extend(
            wrap_collapsible_section(
                f"### Failed Questions ({len(failures)} total)", table_rows, len(failures)
            )
        )

        samples = [f for f, o in failures if o is not ItemOutcome.ERROR][:5]
        if samples:
            md.extend(["### Detailed Failure Samples", ""])
            for f in samples:
                ext = f.get("extracted_answer")
                ext_str = f"{ext}" if ext is not None else "(none)"
                md.extend(
                    [
                        f"#### Question #{f['index']}",
                        "",
                        f"**Expected:** {f['ground_truth']} · **Got:** {ext_str} · "
                        f"**Method:** {f.get('extraction_method', '?')}",
                        "",
                    ]
                )
                render_prompt_response_sample(
                    md,
                    label="Question",
                    text=f.get("question"),
                    response=f.get("model_response"),
                )

        return md
