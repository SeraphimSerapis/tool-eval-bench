"""MMLU-Pro benchmark plugin: orchestrator and report rendering."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Sequence
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    default_max_tokens,
)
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
from tool_eval_bench.plugins.mmlu_pro.dataset import (
    CATEGORIES,
    DEFAULT_DATASET,
    MMLUProItem,
    dataset_repo,
    dataset_revision,
    load_dataset,
    validate_dataset,
)
from tool_eval_bench.plugins.mmlu_pro.evaluator import evaluate_answer
from tool_eval_bench.plugins.mmlu_pro.prompts import build_messages

logger = logging.getLogger(__name__)

SAMPLING = "stratified"
_MMLU_PRO_THRESHOLDS = (80.0, 65.0, 50.0, 35.0)


def resolve_categories(names: Iterable[str]) -> set[str]:
    """Normalize and validate MMLU-Pro category names."""
    valid = {cat.casefold(): cat for cat in CATEGORIES}
    resolved: set[str] = set()
    unknown: list[str] = []
    for raw in names:
        name = raw.strip()
        if not name:
            continue
        normalized = " ".join(name.replace("_", " ").split()).casefold()
        canonical = valid.get(normalized)
        if canonical is not None:
            resolved.add(canonical)
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(
            f"Unknown MMLU-Pro category: {', '.join(unknown)}. Categories: {', '.join(CATEGORIES)}."
        )
    return resolved


def select_items(
    items: Sequence[MMLUProItem],
    subjects: Iterable[str] | None = None,
    limit: int = 0,
) -> list[MMLUProItem]:
    """Apply the category filter, then a deterministic proportional stratified ``limit``."""
    pool = list(items)
    subjects_list = list(subjects) if subjects is not None else None
    if subjects_list:
        wanted = resolve_categories(subjects_list)
        pool = [it for it in pool if it.category.casefold() in wanted]
    return stratified_sample(pool, lambda it: it.category, limit)


def _rating_for_accuracy(accuracy: float) -> str:
    return rating_for_score_thresholds(accuracy, _MMLU_PRO_THRESHOLDS)


class MMLUProPlugin(BenchmarkPlugin):
    """MMLU-Pro benchmark: 10-choice reasoning across 14 categories."""

    @property
    def name(self) -> str:
        return "mmlu-pro"

    @property
    def description(self) -> str:
        return "MMLU-Pro — 10-choice reasoning across 14 categories (original or clean)"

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
        """Run MMLU-Pro evaluation."""
        n_shots: int = kwargs.get("n_shots", 5)
        limit: int = kwargs.get("limit", 0)
        subjects_filter: Iterable[str] | None = kwargs.get("subjects", None)
        dataset: str = kwargs.get("dataset", DEFAULT_DATASET)
        concurrency: int = kwargs.get("concurrency", 1)
        preloaded: dict[str, Any] | None = kwargs.get("_preloaded_items")
        on_download = kwargs.get("on_download_progress")

        validate_mcq_run_params(concurrency=concurrency, limit=limit, n_shots=n_shots, max_shots=5)
        variant = validate_dataset(dataset)
        subjects_list = list(subjects_filter) if subjects_filter is not None else None
        if subjects_list:
            resolve_categories(subjects_list)

        if preloaded is not None:
            all_items = list(preloaded.get("test", []))
            val_items = list(preloaded.get("validation", []))
        else:
            if n_shots > 0:
                all_items, val_items = await asyncio.gather(
                    asyncio.to_thread(
                        load_dataset, "test", dataset=variant, on_progress=on_download
                    ),
                    asyncio.to_thread(load_dataset, "validation", dataset=variant),
                )
            else:
                all_items = await asyncio.to_thread(
                    load_dataset, "test", dataset=variant, on_progress=on_download
                )
                val_items = []

        dataset_size = len(all_items)
        logger.info("Loaded %d MMLU-Pro (%s) test questions", dataset_size, variant)

        selected = select_items(all_items, subjects_list, limit)
        if not selected:
            raise ValueError("MMLU-Pro selected no questions to evaluate")
        logger.info(
            "Evaluating %d questions (sampling=%s, variant=%s)", len(selected), SAMPLING, variant
        )

        repo = dataset_repo(variant)
        return await run_mcq_benchmark(
            adapter,
            plugin_name=self.name,
            selected_items=selected,
            exemplar_pool=val_items,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            seed=seed,
            extra_params=extra_params,
            max_tokens=default_max_tokens,
            n_shots=n_shots,
            concurrency=concurrency,
            on_progress=on_progress,
            id_key="question_id",
            get_id=lambda item: item.question_id,
            get_group=lambda item: item.category,
            get_category=lambda item: item.category,
            get_question=lambda item: item.question,
            get_answer_letter=lambda item: item.answer_letter,
            build_messages=lambda item, few_shots, shots: build_messages(
                item, few_shots, n_shots=shots
            ),
            evaluate_item=lambda content, item: evaluate_answer(
                content, item.answer_index, num_options=len(item.options)
            ),
            rating_for_accuracy=_rating_for_accuracy,
            extra_details={
                "dataset": variant,
                "dataset_repo": repo,
                "dataset_size": dataset_size,
                "sampling": SAMPLING,
                "dataset_revision": dataset_revision(variant),
            },
            metadata={"dataset": repo, "dataset_variant": variant, "config": "default"},
        )

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render Markdown report section for MMLU-Pro results."""
        d = result.details
        return render_mcq_report_section(
            result,
            heading="## MMLU-Pro — 10-Choice Multitask Reasoning",
            canonical_categories=CATEGORIES,
            dataset_line=(
                f"**Dataset:** {d.get('dataset_repo', 'TIGER-Lab/MMLU-Pro')} "
                f"({d.get('dataset', 'original')})"
            ),
            no_extract_detail=". Model did not produce a recognizable A-J answer.",
            wrong_detail=". Model chose the wrong option.",
            error_detail=". Timeouts or API failures.",
            group_column_header="Category",
            group_key="category",
            id_key="question_id",
            missing_marker="-",
        )
