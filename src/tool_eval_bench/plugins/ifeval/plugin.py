"""IFEval benchmark plugin: orchestrator and report rendering."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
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
    render_prompt_response_sample,
    run_concurrent_items,
    wrap_collapsible_section,
)
from tool_eval_bench.plugins.hf_utils import items_sha256
from tool_eval_bench.plugins.ifeval.dataset import IFEvalItem, dataset_revision, load_dataset
from tool_eval_bench.plugins.ifeval.evaluator import evaluate_prompt

logger = logging.getLogger(__name__)

_IFEVAL_THRESHOLDS = (85.0, 70.0, 55.0, 40.0)
_PASS_KEY = "prompt_pass"


def _rating_for_accuracy(accuracy: float) -> str:
    return rating_for_score_thresholds(accuracy, _IFEVAL_THRESHOLDS)


def _ifeval_error_row(item: IFEvalItem, *, reason: str = "error") -> dict[str, Any]:
    return {
        "key": item.key,
        "prompt": item.prompt[:200],
        **item_outcome_fields(ItemOutcome.ERROR, pass_key=_PASS_KEY),
        "instructions_passed": 0,
        "instructions_total": len(item.instruction_id_list),
        "instruction_details": [
            {"id": iid, "passed": False, "error": reason} for iid in item.instruction_id_list
        ],
        "model_response": "",
    }


class IFEvalPlugin(BenchmarkPlugin):
    """IFEval benchmark: 541 prompts with 25 constraint types."""

    @property
    def name(self) -> str:
        return "ifeval"

    @property
    def description(self) -> str:
        return "Instruction Following Evaluation (541 prompts, 25 constraint types)"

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
        """Run IFEval evaluation."""
        limit: int = kwargs.get("limit", 0)
        concurrency: int = kwargs.get("concurrency", 1)
        preloaded = kwargs.get("_preloaded_items")

        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if limit < 0:
            raise ValueError("limit must be >= 0")

        if preloaded is not None:
            all_items = list(preloaded)
        else:
            on_download = kwargs.get("on_download_progress")
            all_items = await asyncio.to_thread(load_dataset, on_progress=on_download)

        logger.info("Loaded %d IFEval prompts", len(all_items))
        if limit > 0:
            all_items = all_items[:limit]

        total = len(all_items)
        if total == 0:
            raise ValueError("IFEval selected no prompts to evaluate")

        total_tokens = 0
        t_start = time.monotonic()

        extra: dict[str, Any] = {}
        if seed is not None:
            extra["seed"] = seed
        if extra_params:
            extra.update(extra_params)

        async def eval_one(idx: int, item: IFEvalItem) -> dict[str, Any]:
            nonlocal total_tokens
            messages: list[ChatMessage] = [{"role": "user", "content": item.prompt}]
            try:
                response = await adapter.chat_completion(
                    model=model,
                    messages=messages,
                    tools=None,
                    temperature=temperature,
                    max_tokens=4096,
                    timeout_seconds=timeout_seconds,
                    api_key=api_key,
                    base_url=base_url,
                    extra_params=extra or None,
                )
                raise_for_transport_error(response)
                content = final_answer_text(response)
                total_tokens += (response.prompt_tokens or 0) + (response.completion_tokens or 0)
            except Exception as exc:
                logger.debug("Error on prompt %d: %s", item.key, exc)
                return _ifeval_error_row(item)

            if content is None:
                return {
                    "key": item.key,
                    "prompt": item.prompt[:200],
                    **item_outcome_fields(ItemOutcome.TRUNCATED, pass_key=_PASS_KEY),
                    "instructions_passed": 0,
                    "instructions_total": len(item.instruction_id_list),
                    "instruction_details": [
                        {"id": iid, "passed": False, "error": "truncated"}
                        for iid in item.instruction_id_list
                    ],
                    "model_response": (response.reasoning or response.content or "")[:1000],
                }

            eval_result = evaluate_prompt(
                content,
                item.instruction_id_list,
                item.kwargs,
                prompt=item.prompt,
            )
            outcome = ItemOutcome.CORRECT if eval_result.prompt_pass else ItemOutcome.WRONG
            return {
                "key": item.key,
                "prompt": item.prompt[:200],
                **item_outcome_fields(outcome, pass_key=_PASS_KEY),
                "instructions_passed": eval_result.instructions_passed,
                "instructions_total": eval_result.instructions_total,
                "instruction_details": [
                    {
                        "id": ir.instruction_id,
                        "passed": ir.passed,
                        "error": ir.error,
                    }
                    for ir in eval_result.instruction_results
                ],
                "model_response": content[:1000],
            }

        results = await run_concurrent_items(
            all_items,
            concurrency=concurrency,
            plugin_name=self.name,
            evaluate_item=eval_one,
            on_crash=lambda item, _exc: _ifeval_error_row(item),
            on_progress=on_progress,
        )

        duration = time.monotonic() - t_start
        outcomes = [classify_item_outcome(r, pass_key=_PASS_KEY) for r in results]
        prompts_passed = sum(1 for o in outcomes if o is ItemOutcome.CORRECT)
        error_count = sum(1 for o in outcomes if o is ItemOutcome.ERROR)
        truncated_count = sum(1 for o in outcomes if o is ItemOutcome.TRUNCATED)
        instructions_passed = sum(r.get("instructions_passed", 0) for r in results)
        instructions_total = sum(r.get("instructions_total", 0) for r in results)

        prompt_accuracy = prompts_passed / total * 100
        instruction_accuracy = (
            instructions_passed / instructions_total * 100 if instructions_total > 0 else 0
        )

        constraint_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
        for r in results:
            for detail in r.get("instruction_details", []):
                cid = detail["id"]
                constraint_stats[cid]["total"] += 1
                if detail["passed"]:
                    constraint_stats[cid]["passed"] += 1

        return BenchmarkResult(
            plugin_name="ifeval",
            score=round(prompt_accuracy, 2),
            score_label=(
                f"Prompt: {prompt_accuracy:.1f}% ({prompts_passed}/{total}) | "
                f"Instruction: {instruction_accuracy:.1f}% "
                f"({instructions_passed}/{instructions_total})"
            ),
            rating=_rating_for_accuracy(prompt_accuracy),
            details=accuracy_result_details(
                correct=prompts_passed,
                total=total,
                errors=error_count,
                truncated=truncated_count,
                interval=True,
                correct_key="prompts_passed",
                accuracy_key="prompt_accuracy",
                extra={
                    "instruction_accuracy": round(instruction_accuracy, 2),
                    "instructions_passed": instructions_passed,
                    "instructions_total": instructions_total,
                    "dataset_size": 541,
                    "dataset_revision": dataset_revision(),
                    "items_sha256": items_sha256(all_items),
                    "constraint_types": {
                        cid: {
                            "passed": s["passed"],
                            "total": s["total"],
                            "accuracy": round(s["passed"] / s["total"] * 100, 1)
                            if s["total"]
                            else 0,
                        }
                        for cid, s in sorted(constraint_stats.items())
                    },
                },
            ),
            item_results=results,
            metadata={"dataset": "google/IFEval"},
            duration_seconds=round(duration, 2),
            total_tokens=total_tokens,
        )

    def render_report_section(self, result: BenchmarkResult) -> list[str]:
        """Render Markdown report section for IFEval results."""
        d = result.details
        interval = accuracy_interval_text(d, accuracy_key="prompt_accuracy")
        lines = [
            "## IFEval — Instruction Following Evaluation",
            "",
            f"**Prompt-level Accuracy:** {d.get('prompt_accuracy', 0):.1f}% "
            f"({d['prompts_passed']}/{d['total']})",
            *([f"**Prompt-level 95% Interval:** {interval}"] if interval else []),
            f"**Instruction-level Accuracy:** {d.get('instruction_accuracy', 0):.1f}% "
            f"({d.get('instructions_passed', 0)}/{d.get('instructions_total', 0)})",
            f"**Rating:** {result.rating}",
            f"**Duration:** {result.duration_seconds:.1f}s",
            f"**Tokens:** {result.total_tokens:,}",
            "",
        ]

        ct = d.get("constraint_types", {})
        if ct:
            lines.extend(
                [
                    "### Per-Constraint Accuracy",
                    "",
                    "| Constraint | Passed | Total | Accuracy |",
                    "|---|---|---|---|",
                ]
            )
            for cid, stats in sorted(ct.items(), key=lambda x: x[1].get("accuracy", 0)):
                lines.append(
                    f"| `{cid}` | {stats['passed']} | {stats['total']} | {stats['accuracy']:.1f}% |"
                )
            lines.append("")

        classified = [
            (r, classify_item_outcome(r, pass_key=_PASS_KEY)) for r in result.item_results
        ]
        failures = [(r, o) for r, o in classified if o is not ItemOutcome.CORRECT]
        if not failures:
            return lines

        errors = [r for r, o in failures if o is ItemOutcome.ERROR]
        non_errors = [r for r, o in failures if o is ItemOutcome.WRONG]
        truncated = [r for r, o in failures if o is ItemOutcome.TRUNCATED]

        lines.extend(
            [
                "### Error Analysis",
                "",
                f"- **Total failed prompts**: {len(failures)} / {d['total']}",
            ]
        )
        if non_errors:
            lines.append(
                f"- **Constraint violations**: {len(non_errors)} — model "
                "responded but did not satisfy all instruction constraints"
            )
        if truncated:
            lines.append(
                f"- **Truncated**: {len(truncated)}. The token budget ran out while "
                "the model was still reasoning, before any response."
            )
        if errors:
            lines.append(f"- **Server errors**: {len(errors)} — timeouts or API failures")
        lines.append("")

        table_rows = [
            "| Key | Prompt (excerpt) | Instructions | Passed | Failed Constraints |",
            "|---|---|---:|---:|---|",
        ]
        for f, _ in failures:
            prompt = escape_md_cell(f.get("prompt"), 120)
            total_instr = f.get("instructions_total", 0)
            passed_instr = f.get("instructions_passed", 0)
            failed_ids = [
                d_item["id"] for d_item in f.get("instruction_details", []) if not d_item["passed"]
            ]
            failed_str = ", ".join(f"`{fid}`" for fid in failed_ids) if failed_ids else "—"
            table_rows.append(
                f"| {f['key']} | {prompt} | {total_instr} | {passed_instr} | {failed_str} |"
            )
        lines.extend(
            wrap_collapsible_section(
                f"### Failed Prompts ({len(failures)} total)", table_rows, len(failures)
            )
        )

        samples = [f for f, o in failures if o is not ItemOutcome.ERROR][:5]
        if samples:
            lines.extend(["### Detailed Failure Samples", ""])
            for f in samples:
                failed_items = [
                    d_item for d_item in f.get("instruction_details", []) if not d_item["passed"]
                ]
                lines.extend(
                    [
                        f"#### Prompt #{f['key']}",
                        "",
                        f"**Passed:** {f.get('instructions_passed', 0)}/"
                        f"{f.get('instructions_total', 0)} instructions",
                        "",
                    ]
                )
                if failed_items:
                    lines.extend(["**Failed constraints:**", ""])
                    for d_item in failed_items:
                        err = d_item.get("error", "")
                        err_str = f" — {err}" if err else ""
                        lines.append(f"- `{d_item['id']}`{err_str}")
                    lines.append("")
                render_prompt_response_sample(
                    lines,
                    label="Prompt",
                    text=f.get("prompt"),
                    response=f.get("model_response"),
                )

        return lines
