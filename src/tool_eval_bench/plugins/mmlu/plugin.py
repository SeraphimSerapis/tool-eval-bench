"""MMLU benchmark plugin: orchestrator and report rendering."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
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
from tool_eval_bench.plugins._runner import (
    ItemOutcome,
    accuracy_interval_text,
    accuracy_result_details,
    classify_item_outcome,
    escape_md_cell,
    item_outcome_fields,
    rating_for_score_thresholds,
    render_error_analysis,
    render_failure_samples,
    render_failure_table,
    run_concurrent_items,
    stratified_sample,
)
from tool_eval_bench.plugins.hf_utils import items_sha256
from tool_eval_bench.plugins.mmlu.dataset import (
    CATEGORIES,
    SUBJECT_CATEGORIES,
    MMLUItem,
    dataset_revision,
    load_dataset,
)
from tool_eval_bench.plugins.mmlu.evaluator import evaluate_answer
from tool_eval_bench.plugins.mmlu.prompts import build_messages

logger = logging.getLogger(__name__)

SAMPLING = "stratified"
_MMLU_THRESHOLDS = (85.0, 70.0, 55.0, 40.0)


def resolve_subjects(names: Iterable[str]) -> set[str]:
    """Expand subject and category names into a set of MMLU subjects."""
    categories = {cat.casefold(): cat for cat in CATEGORIES}
    expanded: set[str] = set()
    unknown: list[str] = []
    for raw in names:
        name = raw.strip()
        if not name:
            continue
        category = categories.get(name.casefold())
        if category is not None:
            expanded.update(subj for subj, cat in SUBJECT_CATEGORIES.items() if cat == category)
        elif name.casefold() in SUBJECT_CATEGORIES:
            expanded.add(name.casefold())
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(
            f"Unknown MMLU subject or category: {', '.join(unknown)}. "
            f"Categories: {', '.join(CATEGORIES)}. "
            f"Subjects: {', '.join(sorted(SUBJECT_CATEGORIES))}."
        )
    return expanded


def select_items(
    items: Sequence[MMLUItem],
    subjects: Iterable[str] | None = None,
    limit: int = 0,
) -> list[MMLUItem]:
    """Apply the subject filter, then a deterministic stratified ``limit``."""
    pool = list(items)
    if subjects:
        wanted = resolve_subjects(subjects)
        pool = [it for it in pool if it.subject in wanted]
    return stratified_sample(pool, lambda it: it.subject, limit)


def _rating_for_accuracy(accuracy: float) -> str:
    return rating_for_score_thresholds(accuracy, _MMLU_THRESHOLDS)


def _mmlu_error_row(item: MMLUItem) -> dict[str, Any]:
    return {
        "index": item.index,
        "subject": item.subject,
        "category": item.category,
        "question": item.question[:200],
        **item_outcome_fields(ItemOutcome.ERROR),
        "extracted_answer": None,
        "ground_truth": item.answer_letter,
        "extraction_method": "error",
        "model_response": "",
    }


class MMLUPlugin(BenchmarkPlugin):
    """MMLU benchmark: 14K multiple-choice questions across 57 subjects."""

    @property
    def name(self) -> str:
        return "mmlu"

    @property
    def description(self) -> str:
        return "Massive Multitask Language Understanding (14K questions, 57 subjects)"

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
        """Run MMLU evaluation."""
        n_shots: int = kwargs.get("n_shots", 5)
        limit: int = kwargs.get("limit", 0)
        subjects_filter: list[str] | None = kwargs.get("subjects", None)
        concurrency: int = kwargs.get("concurrency", 1)
        preloaded: dict | None = kwargs.get("_preloaded_items")

        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if limit < 0:
            raise ValueError("limit must be >= 0")
        if n_shots < 0:
            raise ValueError("n_shots must be >= 0")
        if subjects_filter:
            resolve_subjects(subjects_filter)

        if preloaded is not None:
            all_items = preloaded.get("test", [])
            dev_items = preloaded.get("dev", [])
        else:
            on_download = kwargs.get("on_download_progress")
            all_items = await asyncio.to_thread(load_dataset, "test", on_progress=on_download)
            dev_items = await asyncio.to_thread(load_dataset, "dev") if n_shots > 0 else []

        logger.info("Loaded %d MMLU test questions", len(all_items))

        all_items = select_items(all_items, subjects_filter, limit)
        total = len(all_items)
        if total == 0:
            raise ValueError("MMLU selected no questions to evaluate")
        logger.info("Evaluating %d questions (sampling=%s)", total, SAMPLING)

        dev_by_subject: dict[str, list[MMLUItem]] = defaultdict(list)
        for item in dev_items:
            dev_by_subject[item.subject].append(item)
        exemplars = [
            shot
            for subject in sorted({it.subject for it in all_items})
            for shot in dev_by_subject.get(subject, [])[:n_shots]
        ]

        total_tokens = 0
        t_start = time.monotonic()

        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)

        async def eval_one(idx: int, item: MMLUItem) -> dict[str, Any]:
            nonlocal total_tokens
            try:
                few_shots = dev_by_subject.get(item.subject, [])
                messages: list[ChatMessage] = build_messages(item, few_shots, n_shots=n_shots)
                response = await adapter.chat_completion(
                    model=model,
                    messages=messages,
                    tools=None,
                    temperature=temperature,
                    max_tokens=256,
                    timeout_seconds=timeout_seconds,
                    api_key=api_key,
                    base_url=base_url,
                    extra_params=extra or None,
                )
                raise_for_transport_error(response)
                content = final_answer_text(response)
                total_tokens += (response.prompt_tokens or 0) + (response.completion_tokens or 0)
            except Exception as exc:
                logger.debug("Error on question %d: %s", item.index, exc)
                return _mmlu_error_row(item)

            if content is None:
                return {
                    "index": item.index,
                    "subject": item.subject,
                    "category": item.category,
                    "question": item.question[:200],
                    **item_outcome_fields(ItemOutcome.TRUNCATED),
                    "extracted_answer": None,
                    "ground_truth": item.answer_letter,
                    "extraction_method": "truncated",
                    "model_response": (response.reasoning or response.content or "")[:1000],
                }

            eval_result = evaluate_answer(content, item.answer)
            outcome = ItemOutcome.CORRECT if eval_result.correct else ItemOutcome.WRONG
            return {
                "index": item.index,
                "subject": item.subject,
                "category": item.category,
                "question": item.question[:200],
                **item_outcome_fields(outcome),
                "extracted_answer": eval_result.extracted_answer,
                "ground_truth": eval_result.ground_truth_letter,
                "extraction_method": eval_result.extraction_method,
                "model_response": content[:1000],
            }

        results = await run_concurrent_items(
            all_items,
            concurrency=concurrency,
            plugin_name=self.name,
            evaluate_item=eval_one,
            on_crash=lambda item, _exc: _mmlu_error_row(item),
            on_progress=on_progress,
        )

        duration = time.monotonic() - t_start
        classified = [(r, classify_item_outcome(r)) for r in results]
        error_count = sum(1 for _, o in classified if o is ItemOutcome.ERROR)
        truncated_count = sum(1 for _, o in classified if o is ItemOutcome.TRUNCATED)
        correct_count = sum(1 for _, o in classified if o is ItemOutcome.CORRECT)
        accuracy = correct_count / total * 100

        cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
        method_counts: Counter[str] = Counter()
        for r, o in classified:
            cat = r.get("category", "Other")
            cat_stats[cat]["total"] += 1
            method_counts[r.get("extraction_method", "none")] += 1
            if o is ItemOutcome.CORRECT:
                cat_stats[cat]["correct"] += 1

        return BenchmarkResult(
            plugin_name="mmlu",
            score=round(accuracy, 2),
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
                    "dataset_size": 14042,
                    "sampling": SAMPLING,
                    "dataset_revision": dataset_revision(),
                    "items_sha256": items_sha256([*all_items, *exemplars]),
                    "categories": {
                        cat: {
                            "correct": s["correct"],
                            "total": s["total"],
                            "accuracy": round(s["correct"] / s["total"] * 100, 1)
                            if s["total"]
                            else 0,
                        }
                        for cat, s in sorted(cat_stats.items())
                    },
                    "extraction_methods": dict(method_counts),
                },
            ),
            item_results=results,
            metadata={"dataset": "cais/mmlu", "config": "all"},
            duration_seconds=round(duration, 2),
            total_tokens=total_tokens,
        )

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render Markdown report section for MMLU results."""
        d = result.details
        interval = accuracy_interval_text(d)
        lines = [
            "## MMLU — Massive Multitask Language Understanding",
            "",
            f"**Accuracy:** {result.score:.1f}% ({d['correct']}/{d['total']})",
            *([f"**95% Interval:** {interval}"] if interval else []),
            f"**Rating:** {result.rating}",
            f"**Duration:** {result.duration_seconds:.1f}s",
            f"**Tokens:** {result.total_tokens:,}",
            f"**Prompting:** {d.get('n_shots', 5)}-shot",
            "",
        ]

        cats = d.get("categories", {})
        if cats:
            lines.extend(
                [
                    "### Per-Category Accuracy",
                    "",
                    "| Category | Correct | Total | Accuracy |",
                    "|---|---|---|---|",
                ]
            )
            for cat in CATEGORIES:
                if cat in cats:
                    c = cats[cat]
                    lines.append(
                        f"| {cat} | {c['correct']} | {c['total']} | {c['accuracy']:.1f}% |"
                    )
            lines.append("")

        methods = d.get("extraction_methods", {})
        if methods:
            lines.extend(["### Extraction Methods", ""])
            for method, count in sorted(methods.items(), key=lambda x: -x[1]):
                lines.append(f"- **{method}**: {count}")
            lines.append("")

        classified = [(r, classify_item_outcome(r)) for r in result.item_results]
        failures = [(r, o) for r, o in classified if o is not ItemOutcome.CORRECT]
        if not failures:
            return lines

        lines.extend(
            render_error_analysis(
                failures,
                d["total"],
                no_extract_detail=" — model did not produce a recognizable A/B/C/D answer",
                wrong_detail=" — model chose the wrong option",
                truncated_detail=(
                    ". The token budget ran out while the model was still reasoning, "
                    "before any answer."
                ),
                error_detail=" — timeouts or API failures",
            )
        )
        lines.extend(
            render_failure_table(
                failures,
                heading_noun="Questions",
                headers=(
                    "#",
                    "Subject",
                    "Question (excerpt)",
                    "Expected",
                    "Got",
                    "Method",
                    "Response (excerpt)",
                ),
                alignments=("---",) * 7,
                row_builder=lambda f: (
                    f"{f['index']}",
                    f"{f.get('subject', '—')}",
                    escape_md_cell(f.get("question"), 120),
                    f"{f['ground_truth']}",
                    f"{f.get('extracted_answer') or '—'}",
                    f"{f.get('extraction_method', '—')}",
                    escape_md_cell(f.get("model_response"), 150),
                ),
            )
        )
        lines.extend(
            render_failure_samples(
                failures,
                heading_builder=lambda f: f"#### Question #{f['index']} ({f.get('subject', '?')})",
                meta_builder=lambda f: (
                    f"**Expected:** {f['ground_truth']} · "
                    f"**Got:** {f.get('extracted_answer') or '(none)'} · "
                    f"**Method:** {f.get('extraction_method', '?')}"
                ),
                prompt_label="Question",
                prompt_key="question",
            )
        )

        return lines
