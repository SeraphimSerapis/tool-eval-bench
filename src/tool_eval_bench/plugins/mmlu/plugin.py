"""MMLU benchmark plugin: orchestrator and report rendering."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Sequence
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS
from tool_eval_bench.domain.plugin import (
    BenchmarkPlugin,
    BenchmarkResult,
    OnPluginProgress,
)
from tool_eval_bench.plugins._mcq import (
    render_mcq_report_section,
    run_mcq_benchmark,
    validate_mcq_run_params,
)
from tool_eval_bench.plugins._runner import (
    rating_for_score_thresholds,
    stratified_sample,
)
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

        validate_mcq_run_params(concurrency=concurrency, limit=limit, n_shots=n_shots)
        if subjects_filter:
            resolve_subjects(subjects_filter)

        if preloaded is not None:
            all_items = preloaded.get("test", [])
            dev_items = preloaded.get("dev", [])
        else:
            on_download = kwargs.get("on_download_progress")
            if n_shots > 0:
                all_items, dev_items = await asyncio.gather(
                    asyncio.to_thread(load_dataset, "test", on_progress=on_download),
                    asyncio.to_thread(load_dataset, "dev"),
                )
            else:
                all_items = await asyncio.to_thread(load_dataset, "test", on_progress=on_download)
                dev_items = []

        logger.info("Loaded %d MMLU test questions", len(all_items))

        selected = select_items(all_items, subjects_filter, limit)
        if not selected:
            raise ValueError("MMLU selected no questions to evaluate")
        logger.info("Evaluating %d questions (sampling=%s)", len(selected), SAMPLING)

        return await run_mcq_benchmark(
            adapter,
            plugin_name=self.name,
            selected_items=selected,
            exemplar_pool=dev_items,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            seed=seed,
            extra_params=extra_params,
            max_tokens=256,
            n_shots=n_shots,
            concurrency=concurrency,
            on_progress=on_progress,
            id_key="index",
            get_id=lambda item: item.index,
            get_group=lambda item: item.subject,
            get_category=lambda item: item.category,
            get_question=lambda item: item.question,
            get_answer_letter=lambda item: item.answer_letter,
            build_messages=lambda item, few_shots, shots: build_messages(
                item, few_shots, n_shots=shots
            ),
            evaluate_item=lambda content, item: evaluate_answer(content, item.answer),
            rating_for_accuracy=_rating_for_accuracy,
            extra_details={
                "dataset_size": 14042,
                "sampling": SAMPLING,
                "dataset_revision": dataset_revision(),
            },
            metadata={"dataset": "cais/mmlu", "config": "all"},
        )

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render Markdown report section for MMLU results."""
        return render_mcq_report_section(
            result,
            heading="## MMLU — Massive Multitask Language Understanding",
            canonical_categories=CATEGORIES,
            no_extract_detail=" — model did not produce a recognizable A/B/C/D answer",
            wrong_detail=" — model chose the wrong option",
            error_detail=" — timeouts or API failures",
            group_column_header="Subject",
            group_key="subject",
            id_key="index",
            missing_marker="—",
        )
