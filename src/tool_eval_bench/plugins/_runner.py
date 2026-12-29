"""Shared concurrent runner, rating, details, and report helpers for plugins."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Any, TypeVar

from tool_eval_bench.domain.plugin import OnPluginProgress
from tool_eval_bench.domain.redaction import redact_urls

logger = logging.getLogger(__name__)

ItemT = TypeVar("ItemT")
RowT = TypeVar("RowT")


class ItemOutcome(StrEnum):
    """Mutually exclusive terminal outcome for a scored plugin item."""

    CORRECT = "correct"
    WRONG = "wrong"
    TRUNCATED = "truncated"
    ERROR = "error"


# Toolscale splits wrong picks into finer-grained labels; keep them classified
# as WRONG when summarizing through the shared outcome contract.
_WRONG_OUTCOME_ALIASES = frozenset({"wrong_neighbour", "wrong_filler", "hallucinated", "no_call"})


def item_outcome_fields(
    outcome: ItemOutcome,
    *,
    pass_key: str = "correct",  # noqa: S107
) -> dict[str, Any]:
    """Emit canonical ``outcome`` alongside mutually exclusive legacy booleans."""
    return {
        "outcome": outcome.value,
        pass_key: outcome is ItemOutcome.CORRECT,
        "is_error": outcome is ItemOutcome.ERROR,
        "truncated": outcome is ItemOutcome.TRUNCATED,
    }


def classify_item_outcome(
    row: Mapping[str, Any],
    *,
    pass_key: str = "correct",  # noqa: S107
) -> ItemOutcome:
    """Classify a plugin item row into a single :class:`ItemOutcome`."""
    raw = row.get("outcome")
    if isinstance(raw, ItemOutcome):
        return raw
    if isinstance(raw, str):
        if raw in _WRONG_OUTCOME_ALIASES:
            return ItemOutcome.WRONG
        try:
            return ItemOutcome(raw)
        except ValueError:
            pass
    if row.get("is_error"):
        return ItemOutcome.ERROR
    if row.get("truncated"):
        return ItemOutcome.TRUNCATED
    if row.get(pass_key):
        return ItemOutcome.CORRECT
    return ItemOutcome.WRONG


_RATING_LABELS = (
    "★★★★★ Excellent",
    "★★★★ Good",
    "★★★ Adequate",
    "★★ Weak",
    "★ Poor",
)


def rating_for_score_thresholds(
    score: float,
    thresholds: tuple[float, float, float, float],
) -> str:
    """Map a percentage score to a 5-star rating label using four cutoffs."""
    for cutoff, label in zip(thresholds, _RATING_LABELS[:-1], strict=True):
        if score >= cutoff:
            return label
    return _RATING_LABELS[-1]


def wilson_interval(successes: float, total: float, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion, in percent.

    Wilson rather than the normal approximation because scores near 0% or 100%
    are common here, and the normal interval collapses to a point there. Counts
    may be fractional, for an effective sample size.
    """
    if not (math.isfinite(successes) and math.isfinite(total) and math.isfinite(z)):
        return (0.0, 0.0)
    if total <= 0 or z < 0:
        return (0.0, 0.0)
    p = min(1.0, max(0.0, successes / total))
    t = (z / total) * z
    if not math.isfinite(t):
        return (0.0, 100.0)
    denom = 1.0 + t
    centre = (p + t / 2) / denom
    half = math.hypot(math.sqrt(t * p * (1.0 - p)), t / 2) / denom
    lo = round(min(1.0, max(0.0, centre - half)) * 100, 1)
    hi = round(min(1.0, max(0.0, centre + half)) * 100, 1)
    return (lo, max(lo, hi))


def build_plugin_extra_params(
    *,
    seed: int | None = None,
    extra_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge optional *seed* and *extra_params* into a fresh adapter params dict."""
    extra: dict[str, Any] = {}
    if seed is not None:
        extra["seed"] = seed
    if extra_params:
        extra.update(extra_params)
    return extra


def completion_summary_fields(*, total: int, errors: int) -> dict[str, Any]:
    """Build standard completion/error summary fields for plugin ``details``."""
    answered = total - errors
    return {
        "total": total,
        "answered": answered,
        "errors": errors,
        "completion_rate": round(answered / total * 100, 2) if total else 0.0,
        "status": "incomplete" if errors else "completed",
        "incomplete": errors > 0,
    }


def accuracy_result_details(
    *,
    correct: int,
    total: int,
    errors: int,
    truncated: int = 0,
    correct_key: str = "correct",
    accuracy_key: str = "accuracy",
    interval: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standard completion/accuracy summary fields for ``BenchmarkResult.details``.

    Set ``interval`` when the score is one right-or-wrong result per independent
    question. It stores the 95% Wilson interval over the same ``correct`` and
    ``total`` as the score, so errored and truncated items count as misses in
    both. Leave it off for repeated items, designed grids, and weighted scores.
    """
    accuracy = (correct / total * 100) if total else 0.0
    details: dict[str, Any] = {
        correct_key: correct,
        **completion_summary_fields(total=total, errors=errors),
        "truncated": truncated,
        accuracy_key: round(accuracy, 2),
    }
    if interval and total > 0:
        details[f"{accuracy_key}_ci95"] = list(wilson_interval(correct, total))
    if extra:
        details.update(extra)
    return details


def accuracy_interval_text(
    details: Mapping[str, Any], *, accuracy_key: str = "accuracy"
) -> str | None:
    """The stored interval as ``"48.1% to 85.5%"``, or ``None`` when there is none."""
    interval = details.get(f"{accuracy_key}_ci95")
    if not interval:
        return None
    low, high = interval
    return f"{low:.1f}% to {high:.1f}%"


async def run_concurrent_items(
    items: Sequence[ItemT],
    *,
    concurrency: int,
    plugin_name: str,
    evaluate_item: Callable[[int, ItemT], Awaitable[RowT]],
    on_crash: Callable[[ItemT, Exception], RowT] | None = None,
    on_progress: OnPluginProgress | None = None,
    progress_total: int | None = None,
    progress_items: Callable[[RowT], Sequence[dict[str, Any]]] | None = None,
    abort_exceptions: tuple[type[BaseException], ...] = (),
) -> list[RowT]:
    """Evaluate *items* bounded by *concurrency*, preserving order and cancellation semantics.

    A fixed pool of ``min(max(1, concurrency), len(items))`` worker tasks pulls
    items lazily from an iterator so prompt construction and live tasks stay
    bounded by *concurrency*. ``CancelledError``, any non-``Exception``
    ``BaseException``, and any exception in ``abort_exceptions`` (or any
    exception when ``on_crash is None``) cancel all sibling workers immediately
    and re-raise.
    """
    total = len(items)
    if total == 0:
        return []
    effective_progress_total = total if progress_total is None else progress_total
    ordered: list[RowT | None] = [None] * total
    progress_counter = 0
    progress_lock = asyncio.Lock()
    work_iter = iter(enumerate(items))
    worker_count = min(max(1, concurrency), total)
    workers: list[asyncio.Task[None]] = []
    first_abort: BaseException | None = None

    def _cancel_workers(exclude: asyncio.Task[None] | None = None) -> None:
        for worker in workers:
            if worker is not exclude and not worker.done() and not worker.cancelling():
                worker.cancel()

    def _abort(exc: BaseException) -> None:
        nonlocal first_abort
        if first_abort is not None:
            return
        # Record the triggering failure before cancelling sibling workers so a
        # sibling's resulting CancelledError never masks it.
        first_abort = exc
        _cancel_workers(exclude=asyncio.current_task())

    async def _worker() -> None:
        nonlocal progress_counter
        for idx, item in work_iter:
            if first_abort is not None:
                return
            try:
                row = await evaluate_item(idx, item)
                ordered[idx] = row
                if on_progress is not None:
                    events = progress_items(row) if progress_items is not None else (row,)
                    async with progress_lock:
                        for event in events:
                            progress_counter += 1
                            try:
                                await on_progress(
                                    progress_counter,
                                    effective_progress_total,
                                    event,  # type: ignore[arg-type]
                                )
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                logger.warning(
                                    "%s progress callback failed: %s",
                                    plugin_name,
                                    redact_urls(str(exc)),
                                )
            except BaseException as exc:
                if (
                    on_crash is None
                    or not isinstance(exc, Exception)
                    or isinstance(exc, abort_exceptions)
                ):
                    _abort(exc)
                    raise
                logger.error("%s item %d crashed: %s", plugin_name, idx, exc)
                if ordered[idx] is None:
                    try:
                        ordered[idx] = on_crash(item, exc)
                    except BaseException as crash_exc:
                        _abort(crash_exc)
                        raise

    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers, return_exceptions=True)
    except BaseException:
        _cancel_workers()
        await asyncio.gather(*workers, return_exceptions=True)
        raise

    if first_abort is not None:
        raise first_abort

    return [row for row in ordered if row is not None]


def escape_md_cell(text: Any, max_len: int | None = None) -> str:
    """Normalize line breaks and pipes for Markdown table cells."""
    if text is None:
        return ""
    cleaned = re.sub(r"[\r\n]+", " ", str(text)).strip()
    if max_len is not None and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    # Escape after truncating so slicing never splits a backslash from its pipe.
    return cleaned.replace("|", "\\|")


def wrap_collapsible_section(
    heading: str,
    body_lines: Iterable[str],
    count: int,
    *,
    summary_noun: str = "failures",
    threshold: int = 30,
) -> list[str]:
    """Emit *heading* and *body_lines*, wrapping inside ``<details>`` above *threshold*."""
    lines: list[str] = [heading, ""]
    collapsible = count > threshold
    if collapsible:
        lines.extend(["<details>", f"<summary>Show all {count} {summary_noun}</summary>", ""])
    lines.extend(body_lines)
    if collapsible:
        lines.extend(["", "</details>"])
    lines.append("")
    return lines


def stratified_sample(
    items: Sequence[ItemT],
    key: Callable[[ItemT], str],
    limit: int,
) -> list[ItemT]:
    """Select up to *limit* items proportionally by *key*, preserving order."""
    if limit <= 0 or limit >= len(items):
        return list(items)

    counts: Counter[str] = Counter(key(it) for it in items)
    total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    for group, count in counts.items():
        quotas[group], remainder = divmod(count * limit, total)
        remainders.append((remainder, group))
    leftover = limit - sum(quotas.values())
    remainders.sort(key=lambda r: (-r[0], r[1]))
    for _, group in remainders[:leftover]:
        quotas[group] += 1

    taken: Counter[str] = Counter()
    selected: list[ItemT] = []
    for it in items:
        group = key(it)
        if taken[group] < quotas[group]:
            taken[group] += 1
            selected.append(it)
    return selected


def render_error_analysis(
    failures: Sequence[tuple[dict[str, Any], ItemOutcome]],
    total: int,
    *,
    total_label: str = "Total failures",
    no_extract_detail: str | None = None,
    wrong_label: str = "Wrong answer",
    wrong_detail: str,
    truncated_detail: str,
    error_detail: str,
) -> list[str]:
    """Render the shared Error Analysis bullet section for plugin reports."""
    errors = [r for r, o in failures if o is ItemOutcome.ERROR]
    truncated = [r for r, o in failures if o is ItemOutcome.TRUNCATED]
    if no_extract_detail is None:
        no_extract: list[dict[str, Any]] = []
        wrong_items = [r for r, o in failures if o is ItemOutcome.WRONG]
    else:
        no_extract = [
            r
            for r, o in failures
            if o is ItemOutcome.WRONG and r.get("extraction_method") == "none"
        ]
        wrong_items = [
            r
            for r, o in failures
            if o is ItemOutcome.WRONG
            and r.get("extraction_method") != "none"
            and r.get("extracted_answer") is not None
        ]

    lines = ["### Error Analysis", "", f"- **{total_label}**: {len(failures)} / {total}"]
    if no_extract and no_extract_detail is not None:
        lines.append(f"- **No answer extracted**: {len(no_extract)}{no_extract_detail}")
    if wrong_items:
        lines.append(f"- **{wrong_label}**: {len(wrong_items)}{wrong_detail}")
    if truncated:
        lines.append(f"- **Truncated**: {len(truncated)}{truncated_detail}")
    if errors:
        lines.append(f"- **Server errors**: {len(errors)}{error_detail}")
    lines.append("")
    return lines


def render_failure_table(
    failures: Sequence[tuple[dict[str, Any], ItemOutcome]],
    *,
    heading_noun: str,
    headers: Sequence[str],
    alignments: Sequence[str],
    row_builder: Callable[[dict[str, Any]], Sequence[str]],
    threshold: int = 30,
) -> list[str]:
    """Render a failed-item Markdown table wrapped in ``<details>`` above *threshold*."""
    table_rows = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(alignments) + "|",
    ]
    for item, _ in failures:
        table_rows.append("| " + " | ".join(row_builder(item)) + " |")
    return wrap_collapsible_section(
        f"### Failed {heading_noun} ({len(failures)} total)",
        table_rows,
        len(failures),
        threshold=threshold,
    )


def render_failure_samples(
    failures: Sequence[tuple[dict[str, Any], ItemOutcome]],
    *,
    heading_builder: Callable[[dict[str, Any]], str],
    meta_builder: Callable[[dict[str, Any]], str],
    prompt_label: str,
    prompt_key: str,
    extra_blocks: Callable[[dict[str, Any]], list[str]] | None = None,
    limit: int = 5,
) -> list[str]:
    """Render up to *limit* non-error failure samples with prompt and response excerpts."""
    samples = [f for f, o in failures if o is not ItemOutcome.ERROR][:limit]
    if not samples:
        return []
    lines: list[str] = ["### Detailed Failure Samples", ""]
    for f in samples:
        lines.extend([heading_builder(f), "", meta_builder(f), ""])
        if extra_blocks is not None:
            lines.extend(extra_blocks(f))
        render_prompt_response_sample(
            lines,
            label=prompt_label,
            text=f.get(prompt_key),
            response=f.get("model_response"),
        )
    return lines


def render_prompt_response_sample(
    lines: list[str],
    *,
    label: str,
    text: str | None,
    response: str | None,
) -> None:
    """Append a blockquote prompt/question and fenced response preview."""
    lines.extend([f"**{label}:**", "", f"> {(text or '').strip()}", ""])
    cleaned_resp = (response or "").strip()
    if cleaned_resp:
        lines.extend(["**Model response:**", "", "```", cleaned_resp[:500], "```"])
    else:
        lines.append("**Model response:** *(empty)*")
    lines.append("")
