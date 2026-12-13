"""The ``card`` command: render stored runs as a shareable results card."""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from tool_eval_bench.application import run_queries
from tool_eval_bench.application.card_data import CardDataUnavailable, load_card_data
from tool_eval_bench.application.comparison import build_run_comparison
from tool_eval_bench.domain.card import CardData
from tool_eval_bench.storage.reports import _default_reports_root, slugify_label

_RENDERER_MODULE = "tool_eval_bench.storage.reports.card"
MIN_SCALE = 0.25
MAX_SCALE = 8.0
# File types a user might plausibly ask for that a card cannot be written as.
# Any other "suffix" is part of the name, as in ``Qwen3.5-27B``.
_OTHER_FILE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".gif", ".webp", ".avif", ".bmp", ".tif", ".tiff", ".heic", ".ico"}
    | {".pdf", ".eps", ".ps", ".html", ".htm", ".md", ".txt", ".json"}
)
# The fingerprint prefix in the default filename: enough to keep two
# configurations of one model on one day apart. It names a configuration, not
# a session, so the filename is as safe to share as the card.
_FILENAME_FINGERPRINT_CHARS = 8
_ACCURACY_FLAGS = (("GSM8K", "--gsm8k"), ("MMLU-Pro", "--mmlu-pro"), ("IFEval", "--ifeval"))
_CARD_RUN_TYPES = ("tool_eval", "perf", "needle", "gsm8k", "mmlu-pro", "mmlu", "ifeval")
_CARD_STATUSES = ("completed", "failed")


def _renderer() -> ModuleType:
    """Import the renderer on use, so the command module loads without it."""
    return importlib.import_module(_RENDERER_MODULE)


def card_timestamp(card: CardData) -> str:
    """``YYYYMMDD-HHMM`` of the newest run on the card, or ``undated`` without a readable one.

    The run time rather than now keeps a regenerated card on the same file. The
    time of day keeps two sessions of one configuration on one day apart: a
    later run that adds ``--needle`` leaves the tool-call fingerprint unchanged.
    """
    try:
        stamp = datetime.fromisoformat(card.created_at.replace("Z", "+00:00"))
    except ValueError:
        match = re.match(r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2}))?", card.created_at)
        if not match:
            return "undated"
        year, month, day, hour, minute = match.groups()
        date = f"{year}{month}{day}"
        return f"{date}-{hour}{minute}" if hour else date
    return stamp.strftime("%Y%m%d-%H%M")


def default_filename(card: CardData) -> str:
    """``<model>-<YYYYMMDD-HHMM>[-<fingerprint>].svg``, with the model name slugified."""
    parts = [slugify_label(card.model) or "model", card_timestamp(card)]
    if card.fingerprint:
        parts.append(card.fingerprint[:_FILENAME_FINGERPRINT_CHARS])
    return "-".join(parts) + ".svg"


def default_comparison_filename(left: CardData, right: CardData) -> str:
    """``<left>-vs-<right>-<YYYYMMDD-HHMM>[-<fp>].svg`` for an A/B shootout card."""
    slug_a = slugify_label(left.model) or "baseline"
    slug_b = slugify_label(right.model) or "candidate"
    parts = [f"{slug_a}-vs-{slug_b}", card_timestamp(right)]
    fp_a = (left.fingerprint or "")[:4]
    fp_b = (right.fingerprint or "")[:4]
    if fp_a or fp_b:
        parts.append(f"{fp_a or 'none'}-{fp_b or 'none'}")
    return "-".join(parts) + ".svg"


class CardOutputError(ValueError):
    """``-o`` names a file type the card cannot be written as."""


def _resolve_output_paths(
    default_name: str, *, output: str | None, output_dir: str | None, png: bool
) -> tuple[Path, Path | None]:
    if output:
        target = Path(output)
        if target.is_dir() or output.endswith(("/", "\\")):
            target = target / default_name
        suffix = target.suffix.lower()
        if suffix in _OTHER_FILE_SUFFIXES:
            raise CardOutputError(
                f"-o {output}: a card is written as .svg or .png, not {target.suffix}"
            )
        if suffix == ".png":
            return target.with_suffix(".svg"), target
        if suffix != ".svg":
            target = target.with_name(target.name + ".svg")
        return target, target.with_suffix(".png") if png else None
    svg = Path(output_dir or _default_reports_root()) / "cards" / default_name
    return svg, svg.with_suffix(".png") if png else None


def output_paths(
    card: CardData, *, output: str | None, output_dir: str | None, png: bool
) -> tuple[Path, Path | None]:
    """Return the SVG path and, when PNG is wanted, the PNG path.

    An ``-o`` path ending in ``.png`` asks for PNG by itself; the SVG goes
    beside it. An ``-o`` directory, or a path ending in a separator, gets the
    default filename inside it. A suffix naming another image or document type
    raises :class:`CardOutputError`. Any other name gets ``.svg`` appended, so a
    dotted model name such as ``Qwen3.5-27B`` keeps every character. Without
    ``-o`` the card lands in ``<output-dir>/cards/``.
    """
    return _resolve_output_paths(
        default_filename(card), output=output, output_dir=output_dir, png=png
    )


def fill_tip(card: CardData) -> str | None:
    """Name the flags that would fill the sections this card leaves empty."""
    flags: list[str] = []
    if not card.perf:
        flags.append("--perf --perf-preset long")
    if card.needle is None:
        flags.append("--needle")
    measured = {result.name for result in card.accuracy}
    if "MMLU" in measured:
        measured.add("MMLU-Pro")
    flags.extend(flag for name, flag in _ACCURACY_FLAGS if name not in measured)
    tip = f"add {' '.join(flags)} to the next run" if flags else ""
    if card.tool_eval is None:
        scenarios = "include the tool-call scenarios"
        tip = f"{tip} and {scenarios}" if tip else scenarios
    return f"To fill the empty sections, {tip}." if tip else None


def _card_has_data(card: CardData) -> bool:
    return bool(
        card.perf
        or card.tool_eval is not None
        or card.needle is not None
        or card.accuracy
        or card.drift is not None
    )


def _error(console: Console, message: str, code: int) -> SystemExit:
    console.print(f"[bold red]Error:[/] {escape(message)}")
    return SystemExit(code)


def _warn(console: Console, message: str) -> None:
    console.print(f"[yellow]Warning:[/] {escape(message)}")


def _session_argument(args: argparse.Namespace) -> str | None:
    """The SESSION the user named, or ``None`` for the default latest session."""
    session = args.card
    if session is None or session.strip().lower() == "latest":
        return None
    return str(session)


def _normalize_run_ids(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        return (raw,)
    return tuple(str(item) for item in raw)


def _resolve_layout(args: argparse.Namespace, *, comparison: bool) -> str:
    raw_layout = getattr(args, "card_layout", None)
    explicit = getattr(args, "card_layout_explicit", None)
    if raw_layout is None:
        return "landscape" if comparison else "portrait"
    if comparison and not explicit and raw_layout == "portrait":
        if not any(
            tok == "--layout"
            or tok.startswith("--layout=")
            or tok == "--card-layout"
            or tok.startswith("--card-layout=")
            for tok in sys.argv[1:]
        ):
            return "landscape"
    return str(raw_layout)


def _resolve_tool_eval_run(
    *,
    session: str | None,
    run_ids: Sequence[str],
    model: str | None,
) -> dict[str, Any] | None:
    if run_ids:
        unique_ids = list(dict.fromkeys(run_ids))
        fetched = run_queries.get_runs(unique_ids, include_traces=False)
        runs = [fetched[rid] for rid in unique_ids if rid in fetched]
    else:
        if session is None or session.strip().lower() == "latest":
            sid = run_queries.latest_session_id(
                model=model, run_types=list(_CARD_RUN_TYPES), statuses=_CARD_STATUSES
            )
        else:
            sid = run_queries.resolve_session_prefix(session.strip().lower())
        if sid is None:
            return None
        runs = run_queries.session_runs(sid)
    candidates = [
        run
        for run in runs
        if (run.get("run_type") or "tool_eval") == "tool_eval"
        and (run.get("status") or "completed") == "completed"
        and isinstance(run.get("scores"), Mapping)
        and run["scores"].get("scenario_results")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda run: str(run.get("created_at") or ""))


def _load_paired_comparison(
    *,
    left_session: str | None,
    left_runs: Sequence[str],
    left_model: str | None,
    right_session: str | None,
    right_runs: Sequence[str],
) -> dict[str, Any] | None:
    if not run_queries.database_exists():
        return None
    run_a = _resolve_tool_eval_run(session=left_session, run_ids=left_runs, model=left_model)
    run_b = _resolve_tool_eval_run(session=right_session, run_ids=right_runs, model=None)
    if run_a is None or run_b is None:
        return None
    return build_run_comparison(run_a, run_b, round_stats=False)


def _write_svg_and_png(
    *,
    svg: str,
    svg_path: Path,
    png_path: Path | None,
    scale: float,
    renderer: ModuleType,
    console: Console,
) -> bool:
    try:
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg, encoding="utf-8", newline="\n")
    except OSError as exc:
        raise _error(console, f"Could not write {svg_path}: {exc.strerror or exc}", 1) from None
    console.print(f"[bold green]✓[/] Card saved to {escape(str(svg_path))}")

    png_failed = False
    if png_path is not None:
        try:
            png = renderer.svg_to_png(svg, scale=scale)
            png_path.parent.mkdir(parents=True, exist_ok=True)
            png_path.write_bytes(png)
        except renderer.PngExportUnavailable:
            png_failed = True
            console.print("[bold red]PNG not written.[/] " + escape(renderer.INSTALL_HINT))
        except OSError as exc:
            png_failed = True
            _warn(console, f"PNG not written to {png_path}: {exc.strerror or exc}")
        except (ValueError, RuntimeError) as exc:
            png_failed = True
            _warn(console, f"PNG not written: the renderer failed: {exc}")
        else:
            console.print(f"[bold green]✓[/] PNG saved to {escape(str(png_path))}")
    elif (stale := svg_path.with_suffix(".png")).exists():
        _warn(
            console,
            f"{stale} is left from an earlier render and may not match this SVG; "
            "pass --png to refresh it",
        )
    return png_failed


def run_card_command(args: argparse.Namespace, console: Console) -> None:
    """Render a card from stored runs and write it to disk (or print to terminal)."""
    scale = args.card_scale
    if not MIN_SCALE <= scale <= MAX_SCALE:
        raise _error(
            console, f"--scale must be between {MIN_SCALE:g} and {MAX_SCALE:g}, got {scale:g}", 2
        )
    session = _session_argument(args)
    run_ids = _normalize_run_ids(getattr(args, "card_run", None))
    if session is not None and run_ids:
        raise _error(
            console,
            f"SESSION {session} and --run both pick the runs for a card; pass one of them",
            2,
        )
    if args.model and (session is not None or run_ids):
        chosen = "--run" if run_ids else "SESSION"
        _warn(console, f"--model only narrows the latest session; it is ignored with {chosen}")

    raw_vs = getattr(args, "card_vs", None)
    vs_session = (str(raw_vs).strip() or "latest") if raw_vs is not None else None
    vs_run_ids = _normalize_run_ids(getattr(args, "card_vs_run", None))
    is_comparison = vs_session is not None or bool(vs_run_ids)
    if vs_session is not None and vs_run_ids:
        raise _error(
            console,
            f"--vs {vs_session} and --vs-run both pick the candidate runs; pass one of them",
            2,
        )

    terminal = bool(getattr(args, "card_terminal", False))
    term_width = max(56, min(getattr(console, "width", 96) or 96, 96))
    layout = _resolve_layout(args, comparison=is_comparison)
    output_arg = getattr(args, "card_output", None)
    png_requested = bool(getattr(args, "card_png", False))

    try:
        card = load_card_data(
            session=session or "latest",
            run_ids=run_ids,
            model=args.model,
            hardware=args.card_hardware,
            warn=lambda message: _warn(console, message),
        )
        right_card = (
            load_card_data(
                session=vs_session or "latest",
                run_ids=vs_run_ids,
                model=None,
                hardware=None,
                warn=lambda message: _warn(console, message),
            )
            if is_comparison
            else None
        )
    except CardDataUnavailable as exc:
        raise _error(console, str(exc), 1) from None

    renderer = _renderer()
    if is_comparison and right_card is not None:
        multi_trial = (card.tool_eval is not None and card.tool_eval.trials > 1) or (
            right_card.tool_eval is not None and right_card.tool_eval.trials > 1
        )
        comparison = (
            None
            if multi_trial
            else _load_paired_comparison(
                left_session=session,
                left_runs=run_ids,
                left_model=args.model if session is None and not run_ids else None,
                right_session=vs_session,
                right_runs=vs_run_ids,
            )
        )
        if terminal:
            term = renderer.render_comparison_terminal_card(
                card, right_card, comparison=comparison, width=term_width, ansi=True
            )
            console.print(Text.from_ansi(term))
            if not output_arg:
                return
        try:
            svg_path, png_path = _resolve_output_paths(
                default_comparison_filename(card, right_card),
                output=output_arg,
                output_dir=args.output_dir,
                png=png_requested,
            )
        except CardOutputError as exc:
            raise _error(console, str(exc), 2) from None
        svg = renderer.render_comparison_card_svg(
            card, right_card, comparison=comparison, layout=layout
        )
        png_failed = _write_svg_and_png(
            svg=svg,
            svg_path=svg_path,
            png_path=png_path,
            scale=scale,
            renderer=renderer,
            console=console,
        )
        if png_failed:
            raise SystemExit(1)
        return

    if terminal:
        term = renderer.render_terminal_card(card, width=term_width, ansi=True)
        console.print(Text.from_ansi(term))
        if not output_arg:
            return

    try:
        svg_path, png_path = output_paths(
            card, output=output_arg, output_dir=args.output_dir, png=png_requested
        )
    except CardOutputError as exc:
        raise _error(console, str(exc), 2) from None
    svg = renderer.render_card_svg(card, layout=layout)
    png_failed = _write_svg_and_png(
        svg=svg,
        svg_path=svg_path,
        png_path=png_path,
        scale=scale,
        renderer=renderer,
        console=console,
    )

    if not _card_has_data(card):
        tip = fill_tip(card)
        if tip:
            console.print(f"[dim]Tip: {escape(tip)}[/]")
    if png_failed:
        # The SVG is written, but an explicit PNG request failed; scripts must see it.
        raise SystemExit(1)
