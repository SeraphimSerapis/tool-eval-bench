"""GSM8K benchmark plugin — orchestrates the grade-school math evaluation.

Implements ``BenchmarkPlugin`` to:
1. Load the GSM8K test split (downloading from HuggingFace on first use)
2. Send each question to the model via the adapter (no tools)
3. Extract and compare numeric answers
4. Produce accuracy % and per-question results
"""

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
from tool_eval_bench.plugins.gsm8k.dataset import GSM8KItem, dataset_revision, load_dataset
from tool_eval_bench.plugins.gsm8k.evaluator import evaluate_answer
from tool_eval_bench.plugins.gsm8k.prompts import build_messages
from tool_eval_bench.plugins.hf_utils import items_sha256

logger = logging.getLogger(__name__)


def _rating_for_accuracy(accuracy: float) -> str:
    """Map GSM8K accuracy % to a star rating."""
    if accuracy >= 90:
        return "★★★★★ Excellent"
    if accuracy >= 75:
        return "★★★★ Good"
    if accuracy >= 60:
        return "★★★ Adequate"
    if accuracy >= 40:
        return "★★ Weak"
    return "★ Poor"


class GSM8KPlugin(BenchmarkPlugin):
    """Grade School Math 8K benchmark plugin.

    Configuration is passed via ``**kwargs`` to ``run()``:

    - ``n_shots`` (int): Number of few-shot CoT examples (default: 8, max 8).
    - ``limit`` (int): Max questions to evaluate (default: 200, 0 = all).
    - ``shuffle`` (bool): Shuffle question order (default: False).  The
      shuffle uses ``seed``; without one it draws a fresh seed and records it
      as ``details["shuffle_seed"]`` so the item set can be reproduced.
    - ``force_download`` (bool): Re-download dataset even if cached.
    """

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

        # Load dataset (or use preloaded items from the CLI layer)
        if preloaded is not None:
            all_items = list(preloaded)
        else:
            # A first-use download pages the HuggingFace REST API over a
            # synchronous client.  Off the event loop, so it cannot stall
            # anything else the caller has in flight.
            all_items = await asyncio.to_thread(
                load_dataset,
                force_download=force_download,
                on_progress=on_download_progress,
            )
        logger.info("Loaded %d GSM8K test questions", len(all_items))

        # Shuffle if requested.  An unseeded shuffle still draws a different
        # sample each run, but records the seed it drew: two such runs must not
        # look like the same configuration, and the sample stays reproducible.
        shuffle_seed: int | None = None
        if shuffle:
            shuffle_seed = seed if seed is not None else random.randrange(2**32)
            all_items = list(all_items)
            random.Random(shuffle_seed).shuffle(all_items)

        # Apply limit
        items = all_items[:limit] if limit > 0 else all_items
        total = len(items)
        if total == 0:
            raise ValueError("GSM8K selected no questions to evaluate")
        logger.info("Evaluating %d questions (n_shots=%d)", total, n_shots)

        # Build extra params
        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)

        t0 = time.monotonic()
        total_tokens = 0
        item_results: list[dict[str, Any]] = []
        correct_count = 0
        error_count = 0
        truncated_count = 0

        if concurrency <= 1:
            # Sequential path
            for idx, item in enumerate(items):
                result = await self._evaluate_one(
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
                item_results.append(result)
                if result.get("is_error"):
                    error_count += 1
                elif result["correct"]:
                    correct_count += 1
                if result.get("truncated"):
                    truncated_count += 1
                total_tokens += result.get("tokens", 0)

                if on_progress:
                    await on_progress(idx + 1, total, result)
        else:
            # Parallel path with semaphore
            sem = asyncio.Semaphore(concurrency)
            ordered: list[dict[str, Any] | None] = [None] * total
            progress_counter = 0
            progress_lock = asyncio.Lock()
            progress_error: BaseException | None = None

            async def _run_one(idx: int, item: GSM8KItem) -> None:
                nonlocal progress_counter, progress_error
                async with sem:
                    result = await self._evaluate_one(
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
                    if on_progress:
                        async with progress_lock:
                            progress_counter += 1
                            try:
                                await on_progress(progress_counter, total, result)
                            except BaseException as exc:
                                if progress_error is None:
                                    progress_error = exc
                                raise
                    ordered[idx] = result

            tasks = [_run_one(idx, item) for idx, item in enumerate(items)]
            gather_results = await asyncio.gather(*tasks, return_exceptions=True)
            for outcome in gather_results:
                if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                    raise outcome
            if progress_error is not None:
                raise progress_error
            for i, exc in enumerate(gather_results):
                if isinstance(exc, BaseException):
                    logger.error("GSM8K question %d crashed: %s", i, exc)
                    if ordered[i] is None:
                        item = items[i]
                        ordered[i] = {
                            "index": item.index,
                            "question": item.question[:200],
                            "correct": False,
                            "is_error": True,
                            "ground_truth": item.ground_truth,
                            "extracted_answer": None,
                            "extraction_method": "error",
                            "error": redact_urls(str(exc)),
                            "tokens": 0,
                        }

            for r in ordered:
                if r is not None:
                    item_results.append(r)
                    if r.get("is_error"):
                        error_count += 1
                    elif r["correct"]:
                        correct_count += 1
                    if r.get("truncated"):
                        truncated_count += 1
                    total_tokens += r.get("tokens", 0)

        elapsed = time.monotonic() - t0
        answered = total - error_count
        accuracy = correct_count / total * 100

        return BenchmarkResult(
            plugin_name=self.name,
            score=accuracy,
            score_label=f"{accuracy:.1f}% ({correct_count}/{total})",
            rating=_rating_for_accuracy(accuracy),
            details={
                "correct": correct_count,
                "total": total,
                "answered": answered,
                "errors": error_count,
                "completion_rate": round(answered / total * 100, 2),
                "status": "incomplete" if error_count else "completed",
                "incomplete": error_count > 0,
                "truncated": truncated_count,
                "accuracy": round(accuracy, 2),
                "n_shots": n_shots,
                "dataset_size": len(all_items),
                "dataset_revision": dataset_revision(),
                "items_sha256": items_sha256(items),
                "limit": limit,
                "shuffle": shuffle,
                "shuffle_seed": shuffle_seed,
            },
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
            return {
                "index": item.index,
                "question": item.question[:200],
                "correct": False,
                "is_error": True,
                "ground_truth": item.ground_truth,
                "extracted_answer": None,
                "extraction_method": "error",
                "error": redact_urls(str(exc)),
                "tokens": 0,
            }

        if response_text is None:
            return {
                "index": item.index,
                "question": item.question[:200],
                "correct": False,
                "truncated": True,
                "ground_truth": item.ground_truth,
                "extracted_answer": None,
                "extraction_method": "truncated",
                "model_response": (result.reasoning or result.content or "")[:1000],
                "tokens": tokens,
            }

        eval_result = evaluate_answer(response_text, item.ground_truth)

        return {
            "index": item.index,
            "question": item.question[:200],
            "correct": eval_result.correct,
            "ground_truth": eval_result.ground_truth,
            "extracted_answer": eval_result.extracted_answer,
            "extraction_method": eval_result.extraction_method,
            "model_response": response_text[:1000],  # Truncate for storage
            "tokens": tokens,
        }

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render GSM8K results as Markdown."""
        details = result.details
        md: list[str] = [
            "## GSM8K — Grade School Math",
            "",
            f"- **Accuracy**: **{result.score:.1f}%** ({details['correct']}/{details['total']})",
            f"- **Rating**: {result.rating}",
            f"- **Few-shot examples**: {details.get('n_shots', 8)}-shot CoT",
            f"- **Dataset**: openai/gsm8k test ({details.get('dataset_size', '?')} total, "
            f"{details['total']} evaluated)",
            f"- **Duration**: {result.duration_seconds:.1f}s",
        ]
        if result.total_tokens > 0:
            md.append(f"- **Tokens consumed**: {result.total_tokens:,}")
        md.append("")

        # Extraction method breakdown
        methods: dict[str, int] = {}
        for item in result.item_results:
            m = item.get("extraction_method", "unknown")
            methods[m] = methods.get(m, 0) + 1
        if methods:
            md.extend(
                [
                    "### Answer Extraction Methods",
                    "",
                    "| Method | Count |",
                    "|---|---:|",
                ]
            )
            for method, count in sorted(methods.items(), key=lambda x: -x[1]):
                md.append(f"| {method} | {count} |")
            md.append("")

        # Error analysis
        failures = [r for r in result.item_results if not r["correct"]]
        errors = [r for r in failures if r.get("is_error")]
        no_extract = [
            r for r in failures if not r.get("is_error") and r.get("extraction_method") == "none"
        ]
        wrong_answer = [
            r
            for r in failures
            if not r.get("is_error")
            and r.get("extraction_method") != "none"
            and r.get("extracted_answer") is not None
        ]

        if failures:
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
            truncated = [r for r in failures if r.get("truncated")]
            if truncated:
                md.append(
                    f"- **Truncated**: {len(truncated)}. The token budget ran out while "
                    "the model was still reasoning, before any answer."
                )
            if errors:
                md.append(f"- **Server errors**: {len(errors)} — timeouts or API failures")
            md.append("")

        # Full failures table (collapsible if > 30)
        if failures:
            use_details = len(failures) > 30
            md.append(f"### Failed Questions ({len(failures)} total)")
            md.append("")
            if use_details:
                md.append("<details>")
                md.append(f"<summary>Show all {len(failures)} failures</summary>")
                md.append("")

            md.extend(
                [
                    "| # | Question (excerpt) | Ground Truth | Extracted | Method "
                    "| Response (excerpt) |",
                    "|---:|---|---:|---:|---|---|",
                ]
            )
            for f in failures:
                gt = f["ground_truth"]
                ext = f.get("extracted_answer")
                ext_str = f"{ext}" if ext is not None else "—"
                method = f.get("extraction_method", "?")
                question = (
                    (f.get("question", "") or "").replace("|", "\\|").replace("\n", " ").strip()
                )
                if len(question) > 120:
                    question = question[:117] + "…"
                resp = (
                    (f.get("model_response", "") or "")
                    .replace("|", "\\|")
                    .replace("\n", " ")
                    .strip()
                )
                if len(resp) > 200:
                    resp = resp[:197] + "…"
                md.append(f"| {f['index']} | {question} | {gt} | {ext_str} | {method} | {resp} |")

            if use_details:
                md.append("")
                md.append("</details>")
            md.append("")

        # Detailed failure samples (up to 5) — full question + response
        non_error_failures = [f for f in failures if not f.get("is_error")]
        samples = non_error_failures[:5]
        if samples:
            md.extend(
                [
                    "### Detailed Failure Samples",
                    "",
                ]
            )
            for f in samples:
                gt = f["ground_truth"]
                ext = f.get("extracted_answer")
                ext_str = f"{ext}" if ext is not None else "(none)"
                method = f.get("extraction_method", "?")
                md.append(f"#### Question #{f['index']}")
                md.append("")
                md.append(f"**Expected:** {gt} · **Got:** {ext_str} · **Method:** {method}")
                md.append("")
                question = (f.get("question", "") or "").strip()
                md.append("**Question:**")
                md.append("")
                md.append(f"> {question}")
                md.append("")
                resp = (f.get("model_response", "") or "").strip()
                if resp:
                    md.append("**Model response:**")
                    md.append("")
                    md.append("```")
                    md.append(resp[:500])
                    md.append("```")
                else:
                    md.append("**Model response:** *(empty)*")
                md.append("")

        return md
