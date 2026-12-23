"""CLI runners for HuggingFace-backed accuracy benchmarks (GSM8K, MMLU, MMLU-Pro, IFEval)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape

from tool_eval_bench.cli import plugin_datasets as _plugin_datasets
from tool_eval_bench.cli.headless import report_run_failed
from tool_eval_bench.cli.plugin_lifecycle import (
    ProgressCallback,
    finalize_plugin_run,
    items_per_minute,
    print_plugin_banner,
    print_plugin_outcome,
    run_plugin_session,
)
from tool_eval_bench.cli.plugin_progress import (
    PluginProgressDisplay,
    final_tally_line,
    status_icon,
    tally_line,
    truncate,
)
from tool_eval_bench.domain.models import RunContext
from tool_eval_bench.plugins._runner import accuracy_interval_text


def dataset_identity(details: Mapping[str, Any]) -> dict[str, Any]:
    """Config keys that pin which dataset revision and items a run graded."""
    return {
        "dataset_revision": details.get("dataset_revision"),
        "items_sha256": details.get("items_sha256"),
    }


def _accuracy_metrics(score: float, details: Mapping[str, Any]) -> list[str]:
    return [
        f"- **Accuracy**: **{score:.1f}%**",
        f"- **Completion**: {details.get('completion_rate', 100.0):.1f}%",
    ]


def _interval_suffix(details: Mapping[str, Any], *, accuracy_key: str = "accuracy") -> str:
    """The score's stored 95% interval for the console line, or nothing without one."""
    text = accuracy_interval_text(details, accuracy_key=accuracy_key)
    return f" [dim]· 95% interval {text}[/]" if text else ""


@dataclass(frozen=True)
class _AccuracyHooks:
    mode: str
    title: str
    panel_title: str
    border_style: str
    subtitle: str
    total: int
    plugin: Any
    preloaded: Any
    run_kwargs: dict[str, Any]
    format_progress: Callable[[PluginProgressDisplay, int, dict[str, Any]], tuple[str, str]]
    format_finish: Callable[[Any], tuple[int, str]]
    print_summary: Callable[[Any], None]
    config_head: dict[str, Any]
    report_metrics: Callable[[Any], list[str]]
    config_tail: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None
    record_item: Callable[[PluginProgressDisplay, dict[str, Any]], None] | None = None


def _load_split(
    console: Console,
    *,
    name: str,
    noun: str,
    cache_path: Path,
    load: Callable[..., Any],
    cache_note: str,
    partial_name: str,
    loader: Callable[..., Any] | None = None,
) -> Any:
    items = (loader or _plugin_datasets.load_dataset_with_progress)(
        console,
        name=name,
        noun=noun,
        cache_path=cache_path,
        load=load,
        cache_note=cache_note,
        partial_path=Path("data") / partial_name,
    )
    if items is None:
        sys.exit(1)
    return items


def _qa_finish(res: Any, *, accent: str | None = None) -> tuple[int, str]:
    d = res.details
    total, errs = d["total"], d.get("errors", 0)
    kw = {"accent": accent} if accent is not None else {}
    return (
        total,
        final_tally_line(
            correct=d["correct"],
            wrong=total - d["correct"] - errs,
            errors=errs,
            score=res.score,
            rate=items_per_minute(total, res.duration_seconds),
            **kw,
        ),
    )


def _qa_progress(
    display: PluginProgressDisplay,
    current: int,
    info: dict[str, Any],
    *,
    accent: str | None = None,
    subject_tag: bool = False,
) -> tuple[str, str]:
    rate = display.rate_per_minute(current)
    tally = (
        tally_line(display.tally, rate=rate, accent=accent)
        if accent is not None
        else tally_line(display.tally, rate=rate)
    )
    subj_val = info.get("subject") or info.get("category") or "?"
    subj = f"[dim]{subj_val}[/]  " if subject_tag else ""
    line = (
        f"  {status_icon(info)} [bold]{info.get('extracted_answer', '?')}[/]"
        f"/{info.get('ground_truth', '?')} {subj}[dim italic]{truncate(info.get('question'))}[/]"
    )
    return tally, line


def _run_accuracy_plugin(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    hooks: _AccuracyHooks,
    *,
    extra_params: dict[str, Any] | None,
    output_dir: str | None,
    run_context: RunContext | None,
) -> None:
    from tool_eval_bench.adapters.factory import build_adapter
    from tool_eval_bench.cli.helpers import adapter_options

    parallel = args.parallel
    print_plugin_banner(
        console,
        title=hooks.panel_title,
        border_style=hooks.border_style,
        display_name=display_name,
        subtitle=hooks.subtitle,
        parallel=parallel,
    )
    adapter = build_adapter(base_url, max_concurrency=parallel, **adapter_options(args))
    seed = getattr(args, "seed", None)

    async def _run_plugin(on_progress: ProgressCallback) -> Any:
        return await hooks.plugin.run(
            adapter,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout_seconds=args.timeout,
            seed=seed,
            extra_params=extra_params,
            on_progress=on_progress,
            concurrency=parallel,
            _preloaded_items=hooks.preloaded,
            **hooks.run_kwargs,
        )

    result = run_plugin_session(
        console,
        benchmark_name=hooks.title,
        adapter=adapter,
        total=hooks.total,
        run_plugin=_run_plugin,
        format_progress=hooks.format_progress,
        format_finish=hooks.format_finish,
        record_item=hooks.record_item,
    )
    if result is None:
        return
    details = result.details
    console.print()
    hooks.print_summary(result)
    errs, total = details.get("errors", 0), details["total"]
    answered = details.get("answered", total - errs)
    err_line = (
        f"{errs} errors (counted in accuracy; {answered}/{total} answered)" if errs > 0 else None
    )
    print_plugin_outcome(
        console, result, error_line=err_line, truncated=details.get("truncated", 0)
    )
    finalize_plugin_run(
        console,
        mode=hooks.mode,
        title=hooks.title,
        display_name=display_name,
        result=result,
        config={
            "model": model,
            "base_url": base_url,
            "mode": hooks.mode,
            **hooks.config_head,
            "temperature": args.temperature,
            "seed": seed,
            **(hooks.config_tail(details) if hooks.config_tail else {}),
            "extra_params": extra_params or None,
            **dataset_identity(details),
        },
        report_metrics=hooks.report_metrics(result),
        report_lines=hooks.plugin.render_report_section(result),
        output_dir=output_dir,
        label=getattr(args, "label", None),
        run_context=run_context,
    )


def run_gsm8k_benchmark(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    extra_params: dict[str, Any] | None = None,
    output_dir: str | None = None,
    run_context: RunContext | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> None:
    """Run the GSM8K grade-school math benchmark and display results."""
    from tool_eval_bench.plugins.gsm8k.dataset import _find_cache_file, load_dataset
    from tool_eval_bench.plugins.gsm8k.plugin import GSM8KPlugin

    n_shots, limit, shuffle = args.gsm8k_shots, args.gsm8k_limit, args.gsm8k_shuffle
    items = _load_split(
        console,
        name="GSM8K",
        noun="questions",
        cache_path=_find_cache_file(),
        load=load_dataset,
        cache_note="data/gsm8k/test.jsonl",
        partial_name="gsm8k/test.partial.jsonl",
        loader=load_dataset_fn,
    )
    eval_total = min(limit, len(items)) if limit > 0 else len(items)
    hooks = _AccuracyHooks(
        mode="gsm8k",
        title="GSM8K",
        panel_title="📐 GSM8K — Grade School Math",
        border_style="bright_magenta",
        subtitle=f"{n_shots}-shot CoT · {'all 1319' if limit == 0 else limit} questions{' · shuffled' if shuffle else ''}",
        total=eval_total,
        plugin=GSM8KPlugin(),
        preloaded=items,
        run_kwargs={"n_shots": n_shots, "limit": limit, "shuffle": shuffle},
        format_progress=_qa_progress,
        format_finish=_qa_finish,
        print_summary=lambda res: console.print(
            f"  [bold]GSM8K Accuracy:[/] [bold magenta]{res.score:.1f}%[/] ({res.details['correct']}/{res.details['total']}){_interval_suffix(res.details)}"
        ),
        config_head={"n_shots": n_shots, "limit": limit},
        config_tail=lambda d: {
            "shuffle": shuffle,
            # An unseeded shuffle draws its own seed; persist it for fingerprinting & replay.
            "shuffle_seed": d.get("shuffle_seed"),
        },
        report_metrics=lambda res: _accuracy_metrics(res.score, res.details),
    )
    _run_accuracy_plugin(
        console,
        model,
        display_name,
        base_url,
        api_key,
        args,
        hooks,
        extra_params=extra_params,
        output_dir=output_dir,
        run_context=run_context,
    )


def _parse_subjects_filter(
    console: Console,
    subjects_str: str | None,
    *,
    title: str,
    resolver: Callable[[list[str]], Any],
    empty_msg: str,
) -> tuple[list[str] | None, str | None]:
    """Normalize and validate comma-separated subject/category filters."""
    if subjects_str is None:
        return None, None
    subjects_list = sorted({s.strip().lower() for s in subjects_str.split(",") if s.strip()})
    normalized = ",".join(subjects_list)
    try:
        if not subjects_list:
            raise ValueError(empty_msg)
        resolver(subjects_list)
    except ValueError as exc:
        report_run_failed(console, f"\n[bold red]{escape(title)} error:[/] {escape(str(exc))}")
        sys.exit(1)
    return subjects_list, normalized


def _print_category_summary(console: Console, title: str, accent: str, res: Any) -> None:
    """Print headline accuracy and per-category breakdown for MMLU / MMLU-Pro."""
    d = res.details
    console.print(
        f"  [bold]{title} Accuracy:[/] [bold {accent}]{res.score:.1f}%[/] ({d['correct']}/{d['total']}){_interval_suffix(d)}"
    )
    if cats := d.get("categories", {}):
        console.print(
            "  [dim]"
            + " · ".join(f"{cat}: {c['accuracy']:.1f}%" for cat, c in sorted(cats.items()))
            + "[/]"
        )


def run_mmlu_benchmark(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    extra_params: dict[str, Any] | None = None,
    output_dir: str | None = None,
    run_context: RunContext | None = None,
) -> None:
    """Run the MMLU benchmark and display results."""
    from tool_eval_bench.plugins.mmlu.dataset import _find_cache_file, load_dataset
    from tool_eval_bench.plugins.mmlu.plugin import (
        SAMPLING,
        MMLUPlugin,
        resolve_subjects,
        select_items,
    )

    n_shots, limit = args.mmlu_shots, args.mmlu_limit
    subjects_list, subjects_str = _parse_subjects_filter(
        console,
        args.mmlu_subjects,
        title="MMLU",
        resolver=resolve_subjects,
        empty_msg="--mmlu-subjects needs at least one subject or category",
    )

    test_items = _load_split(
        console,
        name="MMLU",
        noun="questions",
        cache_path=_find_cache_file("test"),
        load=lambda **kw: load_dataset("test", **kw),
        cache_note="data/mmlu/test.jsonl",
        partial_name="mmlu/test.partial.jsonl",
    )
    dev_items: Any = (
        _load_split(
            console,
            name="MMLU dev split",
            noun="few-shot examples",
            cache_path=_find_cache_file("dev"),
            load=lambda **kw: load_dataset("dev", **kw),
            cache_note="data/mmlu/dev.jsonl",
            partial_name="mmlu/dev.partial.jsonl",
        )
        if n_shots > 0
        else []
    )
    subjects_label = f" · subjects: {subjects_str}" if subjects_str else ""

    hooks = _AccuracyHooks(
        mode="mmlu",
        title="MMLU",
        panel_title="🧠 MMLU — Massive Multitask Language Understanding",
        border_style="bright_blue",
        subtitle=f"{n_shots}-shot · {'all 14042' if limit == 0 else f'{limit} stratified'} questions{subjects_label}",
        total=len(select_items(test_items, subjects_list, limit)),
        plugin=MMLUPlugin(),
        preloaded={"test": test_items, "dev": dev_items},
        run_kwargs={"n_shots": n_shots, "limit": limit, "subjects": subjects_list},
        format_progress=lambda d, c, i: _qa_progress(d, c, i, accent="blue", subject_tag=True),
        format_finish=lambda res: _qa_finish(res, accent="blue"),
        print_summary=lambda res: _print_category_summary(console, "MMLU", "blue", res),
        config_head={"n_shots": n_shots, "limit": limit, "sampling": SAMPLING},
        config_tail=lambda _d: {"subjects": subjects_str},
        report_metrics=lambda res: _accuracy_metrics(res.score, res.details),
    )
    _run_accuracy_plugin(
        console,
        model,
        display_name,
        base_url,
        api_key,
        args,
        hooks,
        extra_params=extra_params,
        output_dir=output_dir,
        run_context=run_context,
    )


def run_mmlu_pro_benchmark(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    extra_params: dict[str, Any] | None = None,
    output_dir: str | None = None,
    run_context: RunContext | None = None,
) -> None:
    """Run the MMLU-Pro benchmark and display results."""
    from tool_eval_bench.plugins.mmlu_pro.dataset import (
        _find_cache_file,
        dataset_repo,
        load_dataset,
        validate_dataset,
    )
    from tool_eval_bench.plugins.mmlu_pro.plugin import (
        SAMPLING,
        MMLUProPlugin,
        resolve_categories,
        select_items,
    )

    n_shots, limit = args.mmlu_pro_shots, args.mmlu_pro_limit
    try:
        variant = validate_dataset(args.mmlu_pro_dataset)
    except ValueError as exc:
        report_run_failed(console, f"\n[bold red]MMLU-Pro error:[/] {escape(str(exc))}")
        sys.exit(1)

    subjects_list, subjects_str = _parse_subjects_filter(
        console,
        args.mmlu_pro_subjects,
        title="MMLU-Pro",
        resolver=resolve_categories,
        empty_msg="--mmlu-pro-subjects needs at least one category",
    )

    test_items = _load_split(
        console,
        name=f"MMLU-Pro ({variant})",
        noun="questions",
        cache_path=_find_cache_file("test", dataset=variant),
        load=lambda **kw: load_dataset("test", dataset=variant, **kw),
        cache_note=f"data/mmlu_pro/{variant}/test.jsonl",
        partial_name=f"mmlu_pro/{variant}/test.partial.jsonl",
    )
    val_items: Any = (
        _load_split(
            console,
            name=f"MMLU-Pro ({variant}) validation split",
            noun="few-shot examples",
            cache_path=_find_cache_file("validation", dataset=variant),
            load=lambda **kw: load_dataset("validation", dataset=variant, **kw),
            cache_note=f"data/mmlu_pro/{variant}/validation.jsonl",
            partial_name=f"mmlu_pro/{variant}/validation.partial.jsonl",
        )
        if n_shots > 0
        else []
    )
    subjects_label = f" · categories: {subjects_str}" if subjects_str else ""
    total_label = f"all {len(test_items)}" if limit == 0 else f"{limit} stratified"

    hooks = _AccuracyHooks(
        mode="mmlu-pro",
        title="MMLU-Pro",
        panel_title="🧠 MMLU-Pro — 10-Choice Multitask Reasoning",
        border_style="bright_cyan",
        subtitle=f"{n_shots}-shot CoT · {total_label} questions · {variant}{subjects_label}",
        total=len(select_items(test_items, subjects_list, limit)),
        plugin=MMLUProPlugin(),
        preloaded={"test": test_items, "validation": val_items},
        run_kwargs={
            "n_shots": n_shots,
            "limit": limit,
            "subjects": subjects_list,
            "dataset": variant,
        },
        format_progress=lambda d, c, i: _qa_progress(d, c, i, accent="cyan", subject_tag=True),
        format_finish=lambda res: _qa_finish(res, accent="cyan"),
        print_summary=lambda res: _print_category_summary(console, "MMLU-Pro", "cyan", res),
        config_head={
            "n_shots": n_shots,
            "limit": limit,
            "sampling": SAMPLING,
            "dataset": variant,
            "dataset_repo": dataset_repo(variant),
        },
        config_tail=lambda _d: {"subjects": subjects_str},
        report_metrics=lambda res: _accuracy_metrics(res.score, res.details),
    )
    _run_accuracy_plugin(
        console,
        model,
        display_name,
        base_url,
        api_key,
        args,
        hooks,
        extra_params=extra_params,
        output_dir=output_dir,
        run_context=run_context,
    )


def run_ifeval_benchmark(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    extra_params: dict[str, Any] | None = None,
    output_dir: str | None = None,
    run_context: RunContext | None = None,
) -> None:
    """Run the IFEval instruction-following benchmark and display results."""
    from tool_eval_bench.plugins.ifeval.dataset import _find_cache_file, load_dataset
    from tool_eval_bench.plugins.ifeval.plugin import IFEvalPlugin

    limit = args.ifeval_limit
    items = _load_split(
        console,
        name="IFEval",
        noun="prompts",
        cache_path=_find_cache_file(),
        load=load_dataset,
        cache_note="data/ifeval/prompts.jsonl",
        partial_name="ifeval/prompts.partial.jsonl",
    )
    eval_total = min(limit, len(items)) if limit > 0 else len(items)
    instructions_passed = instructions_total = 0

    def _record_item(display: PluginProgressDisplay, info: dict[str, Any]) -> None:
        nonlocal instructions_passed, instructions_total
        display.tally.record({**info, "correct": info.get("prompt_pass")})
        instructions_passed += info.get("instructions_passed", 0)
        instructions_total += info.get("instructions_total", 0)

    def _progress(
        display: PluginProgressDisplay, current: int, info: dict[str, Any]
    ) -> tuple[str, str]:
        inst_pct = (
            (instructions_passed / instructions_total * 100) if instructions_total > 0 else 0.0
        )
        parts = [
            f"  [bold green]✓ {display.tally.correct}[/]",
            f"[bold red]✗ {display.tally.wrong}[/]",
        ]
        if display.tally.errors > 0:
            parts.append(f"[bold yellow]⚠ {display.tally.errors}[/]")
        parts += [
            "[dim]│[/]",
            f"[bold green]{display.tally.accuracy:.1f}%[/] prompt",
            f"[bold cyan]{inst_pct:.1f}%[/] instr",
            "[dim]│[/]",
            f"[dim]{display.rate_per_minute(current):.1f} p/min[/]",
        ]
        detail = (
            f"  {status_icon(info, key='prompt_pass')} [bold]{info.get('instructions_passed', 0)}[/]/"
            f"{info.get('instructions_total', 0)} constraints  [dim italic]{truncate(info.get('prompt'))}[/]"
        )
        return "  ".join(parts), detail

    def _finish(res: Any) -> tuple[int, str]:
        d = res.details
        errs = d.get("errors", 0)
        wrong = d["total"] - d["prompts_passed"] - errs
        err_part = f"[bold yellow]⚠ {errs} errors[/]  " if errs > 0 else ""
        return (
            d["total"],
            f"  [bold green]✓ {d['prompts_passed']}[/]  [bold red]✗ {wrong}[/]  {err_part}"
            f"[dim]│[/]  [bold green]{d['prompt_accuracy']:.1f}%[/] prompt  "
            f"[bold cyan]{d.get('instruction_accuracy', 0):.1f}%[/] instr  [dim]│[/]  "
            f"[dim]{items_per_minute(d['total'], res.duration_seconds):.1f} p/min[/]",
        )

    def _summary(res: Any) -> None:
        d = res.details
        console.print(
            f"  [bold]IFEval Prompt Accuracy:[/] [bold green]{d.get('prompt_accuracy', 0):.1f}%[/] "
            f"({d['prompts_passed']}/{d['total']})"
            f"{_interval_suffix(d, accuracy_key='prompt_accuracy')}"
        )
        console.print(
            f"  [bold]IFEval Instruction Accuracy:[/] [bold cyan]{d.get('instruction_accuracy', 0):.1f}%[/] "
            f"({d.get('instructions_passed', 0)}/{d.get('instructions_total', 0)})"
        )

    hooks = _AccuracyHooks(
        mode="ifeval",
        title="IFEval",
        panel_title="📋 IFEval — Instruction Following Evaluation",
        border_style="bright_green",
        subtitle=f"{'all 541' if limit == 0 else limit} prompts · 25 constraint types",
        total=eval_total,
        plugin=IFEvalPlugin(),
        preloaded=items,
        run_kwargs={"limit": limit},
        format_progress=_progress,
        format_finish=_finish,
        print_summary=_summary,
        config_head={"limit": limit},
        report_metrics=lambda res: [
            f"- **Prompt Accuracy**: **{res.details.get('prompt_accuracy', 0):.1f}%**",
            f"- **Instruction Accuracy**: **{res.details.get('instruction_accuracy', 0):.1f}%**",
            f"- **Completion**: {res.details.get('completion_rate', 100.0):.1f}%",
        ],
        record_item=_record_item,
    )
    _run_accuracy_plugin(
        console,
        model,
        display_name,
        base_url,
        api_key,
        args,
        hooks,
        extra_params=extra_params,
        output_dir=output_dir,
        run_context=run_context,
    )
