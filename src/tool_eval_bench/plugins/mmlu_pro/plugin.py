"""MMLU-Pro benchmark plugin: orchestrator and report rendering."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter
from tool_eval_bench.domain.models import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ChatMessage,
    default_max_tokens,
)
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
from tool_eval_bench.plugins.hf_utils import items_sha256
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
    if limit <= 0 or limit >= len(pool):
        return pool

    by_category: Counter[str] = Counter(it.category for it in pool)
    total = len(pool)
    quotas: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    for category, count in by_category.items():
        quotas[category], remainder = divmod(count * limit, total)
        remainders.append((remainder, category))
    leftover = limit - sum(quotas.values())
    remainders.sort(key=lambda r: (-r[0], r[1]))
    for _, category in remainders[:leftover]:
        quotas[category] += 1

    taken: Counter[str] = Counter()
    selected: list[MMLUProItem] = []
    for it in pool:
        if taken[it.category] < quotas[it.category]:
            taken[it.category] += 1
            selected.append(it)
    return selected


def _rating_for_accuracy(accuracy: float) -> str:
    return rating_for_score_thresholds(accuracy, _MMLU_PRO_THRESHOLDS)


def _mmlu_pro_error_row(item: MMLUProItem, exc: Exception | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "question_id": item.question_id,
        "subject": item.category,
        "category": item.category,
        "question": item.question[:200],
        **item_outcome_fields(ItemOutcome.ERROR),
        "extracted_answer": None,
        "ground_truth": item.answer_letter,
        "extraction_method": "error",
        "model_response": "",
    }
    if exc is not None:
        row["error"] = redact_urls(str(exc))
    return row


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

        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if limit < 0:
            raise ValueError("limit must be >= 0")
        if isinstance(n_shots, bool) or not (0 <= n_shots <= 5):
            raise ValueError("n_shots must be between 0 and 5")
        variant = validate_dataset(dataset)
        subjects_list = list(subjects_filter) if subjects_filter is not None else None
        if subjects_list:
            resolve_categories(subjects_list)

        if preloaded is not None:
            all_items = list(preloaded.get("test", []))
            val_items = list(preloaded.get("validation", []))
        else:
            all_items = await asyncio.to_thread(
                load_dataset, "test", dataset=variant, on_progress=on_download
            )
            val_items = (
                await asyncio.to_thread(load_dataset, "validation", dataset=variant)
                if n_shots > 0
                else []
            )

        dataset_size = len(all_items)
        logger.info("Loaded %d MMLU-Pro (%s) test questions", dataset_size, variant)

        selected = select_items(all_items, subjects_list, limit)
        total = len(selected)
        if total == 0:
            raise ValueError("MMLU-Pro selected no questions to evaluate")
        logger.info("Evaluating %d questions (sampling=%s, variant=%s)", total, SAMPLING, variant)

        val_by_category: dict[str, list[MMLUProItem]] = defaultdict(list)
        for item in val_items:
            val_by_category[item.category].append(item)
        exemplars = [
            shot
            for category in sorted({it.category for it in selected})
            for shot in val_by_category.get(category, [])[:n_shots]
        ]

        total_tokens = 0
        t_start = time.monotonic()

        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)
        max_tokens = default_max_tokens(extra)

        async def eval_one(idx: int, item: MMLUProItem) -> dict[str, Any]:
            nonlocal total_tokens
            try:
                few_shots = val_by_category.get(item.category, [])
                messages: list[ChatMessage] = build_messages(item, few_shots, n_shots=n_shots)
                response = await adapter.chat_completion(
                    model=model,
                    messages=messages,
                    tools=None,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    api_key=api_key,
                    base_url=base_url,
                    extra_params=extra or None,
                )
                raise_for_transport_error(response)
                content = final_answer_text(response)
                total_tokens += (response.prompt_tokens or 0) + (response.completion_tokens or 0)
            except Exception as exc:
                logger.debug("Error on question %d: %s", item.question_id, exc)
                return _mmlu_pro_error_row(item, exc)

            if content is None:
                return {
                    "question_id": item.question_id,
                    "subject": item.category,
                    "category": item.category,
                    "question": item.question[:200],
                    **item_outcome_fields(ItemOutcome.TRUNCATED),
                    "extracted_answer": None,
                    "ground_truth": item.answer_letter,
                    "extraction_method": "truncated",
                    "model_response": (response.reasoning or response.content or "")[:1000],
                }

            eval_result = evaluate_answer(content, item.answer_index, num_options=len(item.options))
            outcome = ItemOutcome.CORRECT if eval_result.correct else ItemOutcome.WRONG
            return {
                "question_id": item.question_id,
                "subject": item.category,
                "category": item.category,
                "question": item.question[:200],
                **item_outcome_fields(outcome),
                "extracted_answer": eval_result.extracted_answer,
                "ground_truth": eval_result.ground_truth_letter,
                "extraction_method": eval_result.extraction_method,
                "model_response": content[:1000],
            }

        results = await run_concurrent_items(
            selected,
            concurrency=concurrency,
            plugin_name=self.name,
            evaluate_item=eval_one,
            on_crash=_mmlu_pro_error_row,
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
            cat = r.get("category", "other")
            cat_stats[cat]["total"] += 1
            method_counts[r.get("extraction_method", "none")] += 1
            if o is ItemOutcome.CORRECT:
                cat_stats[cat]["correct"] += 1

        repo = dataset_repo(variant)
        return BenchmarkResult(
            plugin_name="mmlu-pro",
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
                    "dataset": variant,
                    "dataset_repo": repo,
                    "dataset_size": dataset_size,
                    "sampling": SAMPLING,
                    "dataset_revision": dataset_revision(variant),
                    "items_sha256": items_sha256([*selected, *exemplars]),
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
            metadata={"dataset": repo, "dataset_variant": variant, "config": "default"},
            duration_seconds=round(duration, 2),
            total_tokens=total_tokens,
        )

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render Markdown report section for MMLU-Pro results."""
        d = result.details
        interval = accuracy_interval_text(d)
        lines = [
            "## MMLU-Pro — 10-Choice Multitask Reasoning",
            "",
            f"**Accuracy:** {result.score:.1f}% ({d['correct']}/{d['total']})",
            *([f"**95% Interval:** {interval}"] if interval else []),
            f"**Rating:** {result.rating}",
            f"**Dataset:** {d.get('dataset_repo', 'TIGER-Lab/MMLU-Pro')} ({d.get('dataset', 'original')})",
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
            ordered = [cat for cat in CATEGORIES if cat in cats]
            ordered.extend(cat for cat in sorted(cats) if cat not in ordered)
            for cat in ordered:
                c = cats[cat]
                lines.append(f"| {cat} | {c['correct']} | {c['total']} | {c['accuracy']:.1f}% |")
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

        lines.extend(
            ["### Error Analysis", "", f"- **Total failures**: {len(failures)} / {d['total']}"]
        )
        if no_extract:
            lines.append(
                f"- **No answer extracted**: {len(no_extract)}. Model did not "
                "produce a recognizable A-J answer."
            )
        if wrong_answer:
            lines.append(f"- **Wrong answer**: {len(wrong_answer)}. Model chose the wrong option.")
        if truncated:
            lines.append(
                f"- **Truncated**: {len(truncated)}. The token budget ran out while "
                "the model was still reasoning, before any answer."
            )
        if errors:
            lines.append(f"- **Server errors**: {len(errors)}. Timeouts or API failures.")
        lines.append("")

        table_rows = [
            "| # | Category | Question (excerpt) | Expected | Got | Method | Response (excerpt) |",
            "|---|---|---|---|---|---|---|",
        ]
        for f, _ in failures:
            qid = f.get("question_id", f.get("index", "?"))
            question = escape_md_cell(f.get("question"), 120)
            resp = escape_md_cell(f.get("model_response"), 150)
            table_rows.append(
                f"| {qid} | {f.get('category', '-')} | {question} "
                f"| {f['ground_truth']} | {f.get('extracted_answer') or '-'} "
                f"| {f.get('extraction_method', '-')} | {resp} |"
            )
        lines.extend(
            wrap_collapsible_section(
                f"### Failed Questions ({len(failures)} total)", table_rows, len(failures)
            )
        )

        samples = [f for f, o in failures if o is not ItemOutcome.ERROR][:5]
        if samples:
            lines.extend(["### Detailed Failure Samples", ""])
            for f in samples:
                qid = f.get("question_id", f.get("index", "?"))
                lines.extend(
                    [
                        f"#### Question #{qid} ({f.get('category', '?')})",
                        "",
                        f"**Expected:** {f['ground_truth']} · "
                        f"**Got:** {f.get('extracted_answer') or '(none)'} · "
                        f"**Method:** {f.get('extraction_method', '?')}",
                        "",
                    ]
                )
                render_prompt_response_sample(
                    lines,
                    label="Question",
                    text=f.get("question"),
                    response=f.get("model_response"),
                )

        return lines
