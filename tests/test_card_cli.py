"""The ``card`` command: argument translation, output paths, and the PNG fallback."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tool_eval_bench.application.card_data import CardDataUnavailable, ResolvedCardData
from tool_eval_bench.cli import card as card_cli
from tool_eval_bench.cli.legacy_parser import make_parser
from tool_eval_bench.cli.local_commands import handle_local_command
from tool_eval_bench.cli.parser import parse_cli_args, translate_argv
from tool_eval_bench.domain.card import (
    AccuracyResult,
    CardData,
    NeedleSummary,
    PerfPoint,
    ToolEvalSummary,
)

FULL_CARD = CardData(
    model="Qwen3-32B-AWQ",
    tool_version="3.1.0",
    created_at="2026-10-10T12:13:00+00:00",
    perf=(PerfPoint(0, 1, 1000.0, 50.0, 50.0, 200.0),),
    tool_eval=ToolEvalSummary(82.0, "★★★★ Good", 4, 1, 1, 6),
    needle=NeedleSummary(cells=(), accuracy=0.75, effective_context=1024),
    accuracy=(
        AccuracyResult("GSM8K", 0.9),
        AccuracyResult("MMLU", 0.7),
        AccuracyResult("IFEval", 0.8),
    ),
)
EMPTY_CARD = CardData(model="M", tool_version="3.1.0", created_at="not a date")


class _PngExportUnavailable(RuntimeError):
    pass


class _Renderer:
    """Stands in for ``storage.reports.card`` so these tests pin the CLI, not the drawing."""

    PngExportUnavailable = _PngExportUnavailable
    INSTALL_HINT = "pip install 'tool-eval-bench[card]'"

    def __init__(self, *, png: bool = True, png_error: Exception | None = None) -> None:
        self.png = png
        self.png_error = png_error
        self.layouts: list[str] = []
        self.scales: list[float] = []
        self.comparisons: list[Any] = []
        self.terminal_calls: list[tuple[str, int]] = []

    def render_card_svg(self, data: CardData, *, layout: str = "portrait") -> str:
        self.layouts.append(layout)
        return f"<svg>{data.model}</svg>"

    def render_comparison_card_svg(
        self, left: CardData, right: CardData, *, comparison: Any = None, layout: str = "landscape"
    ) -> str:
        self.layouts.append(layout)
        self.comparisons.append(comparison)
        return f"<svg>{left.model}-vs-{right.model}</svg>"

    def render_terminal_card(self, data: CardData, *, width: int = 96, ansi: bool = True) -> str:
        self.terminal_calls.append((data.model, width))
        return f"TERM:{data.model}:\u28ff"

    def render_comparison_terminal_card(
        self,
        left: CardData,
        right: CardData,
        comparison: Any = None,
        *,
        width: int = 96,
        ansi: bool = True,
    ) -> str:
        self.terminal_calls.append((f"{left.model} vs {right.model}", width))
        self.comparisons.append(comparison)
        return f"TERM-CMP:{left.model}-vs-{right.model}"

    def svg_to_png(self, svg: str, *, scale: float = 2.0) -> bytes:
        self.scales.append(scale)
        if self.png_error is not None:
            raise self.png_error
        if not self.png:
            raise _PngExportUnavailable("resvg-py is not installed")
        return b"\x89PNG" + svg.encode()


def _args(argv: list[str]) -> argparse.Namespace:
    return parse_cli_args(make_parser, argv)[1]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    *,
    card: CardData = FULL_CARD,
    renderer: _Renderer | None = None,
) -> tuple[str, _Renderer, dict[str, Any]]:
    renderer = renderer or _Renderer()
    loaded: dict[str, Any] = {}

    def load(**kwargs: Any) -> ResolvedCardData:
        loaded.update(kwargs)
        return ResolvedCardData(card)

    monkeypatch.setattr(card_cli, "load_resolved_card_data", load)
    monkeypatch.setattr(card_cli, "_renderer", lambda: renderer)
    console = Console(record=True, width=300)
    card_cli.run_card_command(_args(argv), console)
    return console.export_text(), renderer, loaded


class TestTranslation:
    def test_defaults(self) -> None:
        assert translate_argv(["card"]) == [
            "--card=latest",
            "--card-scale",
            "2.0",
        ]

    def test_vs_and_terminal_layout_translation(self) -> None:
        args_vs = _args(["card", "--vs", "sess-b", "--terminal"])
        assert (
            args_vs.card,
            args_vs.card_vs,
            args_vs.card_terminal,
            args_vs.card_layout_explicit,
        ) == ("latest", "sess-b", True, False)

        args_portrait = _args(["card", "--vs", "sess-b", "--layout", "portrait"])
        assert (args_portrait.card_layout, args_portrait.card_layout_explicit) == ("portrait", True)

    def test_every_option_reaches_the_flat_namespace(self) -> None:
        args = _args(
            [
                "card",
                "sess-1",
                "--run",
                "a",
                "--run",
                "b",
                "--hardware",
                "RTX 5090 32GB",
                "--layout",
                "landscape",
                "-o",
                "out.svg",
                "--png",
                "--scale",
                "3",
                "--model",
                "m",
                "--output-dir",
                "d",
            ]
        )
        assert args.card == "sess-1"
        assert args.card_run == ["a", "b"]
        assert args.card_hardware == "RTX 5090 32GB"
        assert args.card_layout == "landscape"
        assert args.card_output == "out.svg"
        assert args.card_png is True
        assert args.card_scale == 3.0
        assert args.model == "m"
        assert args.output_dir == "d"

    def test_flat_flag_defaults_to_latest(self) -> None:
        assert _args(["--card"]).card == "latest"
        assert _args([]).card is None

    def test_unknown_option_is_a_usage_error(self) -> None:
        with pytest.raises(SystemExit) as exc_info:
            translate_argv(["card", "--base-url", "http://x"])
        assert exc_info.value.code == 2

    def test_focused_help_is_card_specific(self) -> None:
        from tool_eval_bench.cli.parser import _command_help

        text = _command_help("card").format_help()
        assert "--hardware" in text
        assert "--png" in text
        assert "auto-detected" not in text
        assert "--base-url" not in text


class TestPaths:
    def test_default_path_uses_model_slug_and_run_time(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        text, renderer, loaded = _run(
            monkeypatch, ["card", "--output-dir", str(tmp_path), "--hardware", "H100"]
        )
        svg = tmp_path / "cards" / "qwen3-32b-awq-20261010-1213.svg"
        assert svg.read_text(encoding="utf-8") == "<svg>Qwen3-32B-AWQ</svg>"
        assert not svg.with_suffix(".png").exists()
        assert str(svg) in text
        assert renderer.layouts == ["portrait"]
        assert {key: value for key, value in loaded.items() if key != "warn"} == {
            "session": "latest",
            "run_ids": (),
            "model": None,
            "hardware": "H100",
        }

    def test_default_name_carries_the_fingerprint_prefix_not_the_session(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        card = dataclasses.replace(FULL_CARD, fingerprint="0123abcd99")
        _run(monkeypatch, ["card", "--output-dir", str(tmp_path)], card=card)
        assert (tmp_path / "cards" / "qwen3-32b-awq-20261010-1213-0123abcd.svg").exists()

    def test_default_root_is_runs_under_the_working_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _run(monkeypatch, ["card"], card=EMPTY_CARD)
        # An unparseable timestamp is not replaced by today's date.
        assert (tmp_path / "runs" / "cards" / "m-undated.svg").exists()

    @pytest.mark.parametrize(
        ("created_at", "expected"),
        [
            ("2026-10-10T12:13:00Z", "20261010-1213"),
            ("2026-06-02 08:25:16 garbage", "20260602-0825"),
            ("2026-06-02 garbage", "20260602"),
        ],
    )
    def test_card_timestamp_reads_the_run_timestamp(self, created_at: str, expected: str) -> None:
        card = dataclasses.replace(EMPTY_CARD, created_at=created_at)
        assert card_cli.card_timestamp(card) == expected

    def test_later_session_with_the_same_fingerprint_gets_its_own_file(self) -> None:
        # A second run the same day that only adds --needle keeps the tool-call
        # fingerprint, and used to overwrite the first card.
        first = dataclasses.replace(
            FULL_CARD, fingerprint="9aaa93e4ab", created_at="2026-10-26T13:30:00Z"
        )
        second = dataclasses.replace(first, created_at="2026-10-26T14:23:00Z")
        assert card_cli.default_filename(first) != card_cli.default_filename(second)
        assert card_cli.default_filename(second) == "qwen3-32b-awq-20261026-1423-9aaa93e4.svg"

    def test_output_directory_gets_the_default_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _run(monkeypatch, ["card", "-o", str(tmp_path)])
        assert (tmp_path / "qwen3-32b-awq-20261010-1213.svg").exists()

    def test_output_without_a_suffix_becomes_svg(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _run(monkeypatch, ["card", "-o", str(tmp_path / "mycard")])
        assert (tmp_path / "mycard.svg").exists()

    @pytest.mark.parametrize("name", ["Qwen3.5-27B", "qwen3.5", "card.v2"])
    def test_dotted_name_keeps_every_character(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
    ) -> None:
        _run(monkeypatch, ["card", "-o", str(tmp_path / name)])
        assert [p.name for p in tmp_path.iterdir()] == [f"{name}.svg"]

    def test_dotted_png_name_puts_the_svg_beside_it(self, tmp_path: Path) -> None:
        svg, png = card_cli.output_paths(
            EMPTY_CARD, output=str(tmp_path / "Qwen3.5-27B.png"), output_dir=None, png=False
        )
        assert (svg.name, png) == ("Qwen3.5-27B.svg", tmp_path / "Qwen3.5-27B.png")

    @pytest.mark.parametrize("name", ["card.PDF", "card.jpeg", "card.html"])
    def test_other_file_types_are_rejected(self, tmp_path: Path, name: str) -> None:
        with pytest.raises(card_cli.CardOutputError):
            card_cli.output_paths(
                EMPTY_CARD, output=str(tmp_path / name), output_dir=None, png=False
            )

    def test_unknown_suffix_is_a_usage_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with pytest.raises(SystemExit) as exc_info:
            _run(monkeypatch, ["card", "-o", str(tmp_path / "card.jpg")])
        assert exc_info.value.code == 2
        assert list(tmp_path.iterdir()) == []

    def test_stale_png_is_flagged(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        (tmp_path / "card.png").write_bytes(b"old")
        text, _, _ = _run(monkeypatch, ["card", "-o", str(tmp_path / "card.svg")])
        assert "card.png is left from an earlier render" in text
        assert (tmp_path / "card.png").read_bytes() == b"old"

    def test_png_beside_the_svg(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        out = tmp_path / "share" / "card.svg"
        text, renderer, _ = _run(
            monkeypatch, ["card", "-o", str(out), "--png", "--scale", "3", "--layout", "landscape"]
        )
        assert out.exists()
        assert out.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
        assert renderer.scales == [3.0]
        assert renderer.layouts == ["landscape"]
        assert "PNG saved to" in text

    def test_png_output_path_implies_png(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out = tmp_path / "card.PNG"
        _run(monkeypatch, ["card", "-o", str(out)])
        assert out.read_bytes().startswith(b"\x89PNG")
        assert out.with_suffix(".svg").exists()

    def test_run_ids_and_model_are_forwarded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _, _, loaded = _run(
            monkeypatch,
            ["card", "--run", "r1", "--run", "r2", "--model", "qwen", "-o", str(tmp_path / "c")],
        )
        assert loaded["run_ids"] == ("r1", "r2")
        assert loaded["model"] == "qwen"

    def test_model_is_flagged_when_ignored(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        text, _, _ = _run(
            monkeypatch, ["card", "--run", "r1", "--model", "qwen", "-o", str(tmp_path / "c")]
        )
        assert "--model only narrows the latest session; it is ignored with --run" in text

    def test_loader_warnings_are_printed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def load(*, warn: Any, **_: Any) -> ResolvedCardData:
            warn("The runs come from different engine versions [a, b]")
            return ResolvedCardData(FULL_CARD)

        monkeypatch.setattr(card_cli, "load_resolved_card_data", load)
        monkeypatch.setattr(card_cli, "_renderer", _Renderer)
        console = Console(record=True, width=300)
        card_cli.run_card_command(_args(["card", "-o", str(tmp_path / "c")]), console)
        assert "Warning: The runs come from different engine versions [a, b]" in (
            console.export_text()
        )

    def test_session_and_run_together_are_a_usage_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def load(**_: Any) -> ResolvedCardData:
            raise AssertionError("a conflicting selection must fail before any read")

        monkeypatch.setattr(card_cli, "load_resolved_card_data", load)
        console = Console(record=True, width=300)
        with pytest.raises(SystemExit) as exc_info:
            card_cli.run_card_command(_args(["card", "abcdef", "--run", "r1"]), console)
        assert exc_info.value.code == 2
        assert "pass one of them" in console.export_text()


class TestFallbacksAndErrors:
    @pytest.mark.parametrize("png_flag", [["--png"], []])
    def test_missing_resvg_writes_the_svg_then_exits_1(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, png_flag: list[str]
    ) -> None:
        out = tmp_path / ("card.svg" if png_flag else "card.png")
        monkeypatch.setattr(
            card_cli, "load_resolved_card_data", lambda **_: ResolvedCardData(EMPTY_CARD)
        )
        monkeypatch.setattr(card_cli, "_renderer", lambda: _Renderer(png=False))
        console = Console(record=True, width=300)
        with pytest.raises(SystemExit) as exc_info:
            card_cli.run_card_command(_args(["card", "-o", str(out), *png_flag]), console)
        assert exc_info.value.code == 1
        assert out.with_suffix(".svg").exists()
        assert not out.with_suffix(".png").exists()
        text = console.export_text()
        # The brackets survive Rich markup, so the command is copy-pasteable.
        assert "pip install 'tool-eval-bench[card]'" in text
        # The tip still prints before the exit.
        assert "Tip:" in text

    def test_no_runs_exits_1(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        def load(**_: Any) -> ResolvedCardData:
            raise CardDataUnavailable("No benchmark session found [here]")

        monkeypatch.setattr(card_cli, "load_resolved_card_data", load)
        console = Console(record=True, width=300)
        with pytest.raises(SystemExit) as exc_info:
            card_cli.run_card_command(_args(["card", "--output-dir", str(tmp_path)]), console)
        assert exc_info.value.code == 1
        assert "No benchmark session found [here]" in console.export_text()
        assert not (tmp_path / "cards").exists()

    @pytest.mark.parametrize(
        ("png_error", "message"),
        [
            (ValueError("scale too large"), "the renderer failed: scale too large"),
            (RuntimeError("resvg crashed"), "the renderer failed: resvg crashed"),
        ],
    )
    def test_renderer_failure_keeps_the_svg_and_exits_1(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, png_error: Exception, message: str
    ) -> None:
        out = tmp_path / "card.svg"
        with pytest.raises(SystemExit) as exc_info:
            _run(
                monkeypatch,
                ["card", "-o", str(out), "--png"],
                renderer=_Renderer(png_error=png_error),
            )
        assert exc_info.value.code == 1
        assert out.exists()
        assert not out.with_suffix(".png").exists()

    def test_unwritable_output_is_a_clean_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setattr(
            card_cli, "load_resolved_card_data", lambda **_: ResolvedCardData(FULL_CARD)
        )
        monkeypatch.setattr(card_cli, "_renderer", _Renderer)
        console = Console(record=True, width=300)
        with pytest.raises(SystemExit) as exc_info:
            card_cli.run_card_command(_args(["card", "-o", str(blocker / "card.svg")]), console)
        assert exc_info.value.code == 1
        assert "Could not write" in console.export_text()

    def test_unwritable_png_keeps_the_svg_and_exits_1(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "card.png").mkdir()
        with pytest.raises(SystemExit) as exc_info:
            _run(monkeypatch, ["card", "-o", str(tmp_path / "card.svg"), "--png"])
        assert exc_info.value.code == 1
        assert (tmp_path / "card.svg").exists()

    @pytest.mark.parametrize("scale", ["0.25", "8"])
    def test_scale_bounds_are_inclusive(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scale: str
    ) -> None:
        _, renderer, _ = _run(
            monkeypatch, ["card", "-o", str(tmp_path / "c.svg"), "--png", "--scale", scale]
        )
        assert renderer.scales == [float(scale)]

    @pytest.mark.parametrize("scale", ["0", "-1", "nan", "0.2", "8.5", "inf"])
    def test_bad_scale_is_a_usage_error(self, monkeypatch: pytest.MonkeyPatch, scale: str) -> None:
        def load(**_: Any) -> ResolvedCardData:
            raise AssertionError("a bad scale must fail before any read")

        monkeypatch.setattr(card_cli, "load_resolved_card_data", load)
        with pytest.raises(SystemExit) as exc_info:
            card_cli.run_card_command(_args(["card", "--scale", scale]), Console(record=True))
        assert exc_info.value.code == 2


class TestTip:
    def test_full_card_has_no_tip(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        text, _, _ = _run(monkeypatch, ["card", "-o", str(tmp_path / "c.svg")])
        assert "Tip" not in text

    def test_empty_card_names_every_missing_section(self) -> None:
        tip = card_cli.fill_tip(EMPTY_CARD)
        assert tip == (
            "To fill the empty sections, add --perf --perf-preset long --needle "
            "--gsm8k --mmlu-pro --ifeval to the next run and include the tool-call scenarios."
        )

    def test_each_missing_accuracy_benchmark_is_named(self) -> None:
        # GSM8K is on the card, so only the failed or skipped ones are suggested.
        card = dataclasses.replace(FULL_CARD, accuracy=(AccuracyResult("GSM8K", 0.9),))
        assert card_cli.fill_tip(card) == (
            "To fill the empty sections, add --mmlu-pro --ifeval to the next run."
        )

    def test_legacy_mmlu_and_mmlu_pro_both_satisfy_knowledge_slot_in_tip(self) -> None:
        with_pro = dataclasses.replace(
            FULL_CARD,
            accuracy=(
                AccuracyResult("GSM8K", 0.9),
                AccuracyResult("MMLU-Pro", 0.72),
                AccuracyResult("IFEval", 0.8),
            ),
        )
        assert card_cli.fill_tip(with_pro) is None
        assert card_cli.fill_tip(FULL_CARD) is None
        only_pro = dataclasses.replace(FULL_CARD, accuracy=(AccuracyResult("MMLU-Pro", 0.72),))
        assert card_cli.fill_tip(only_pro) == (
            "To fill the empty sections, add --gsm8k --ifeval to the next run."
        )
        only_legacy = dataclasses.replace(FULL_CARD, accuracy=(AccuracyResult("MMLU", 0.70),))
        assert card_cli.fill_tip(only_legacy) == (
            "To fill the empty sections, add --gsm8k --ifeval to the next run."
        )

    def test_only_tool_eval_missing(self) -> None:
        card = CardData(
            model="M",
            tool_version="1",
            created_at="",
            perf=FULL_CARD.perf,
            needle=FULL_CARD.needle,
            accuracy=FULL_CARD.accuracy,
        )
        assert card_cli.fill_tip(card) == (
            "To fill the empty sections, include the tool-call scenarios."
        )

    def test_tip_is_printed(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        text, _, _ = _run(monkeypatch, ["card", "-o", str(tmp_path / "c.svg")], card=EMPTY_CARD)
        assert "Tip: To fill the empty sections, add --perf --perf-preset long" in text


class TestLocalCommandRouting:
    def _handlers(self) -> dict[str, Any]:
        def unexpected(*_: Any, **__: Any) -> None:
            raise AssertionError("only the card handler should run")

        return {
            "resolve_scenarios": unexpected,
            "print_history": unexpected,
            "print_leaderboard": unexpected,
            "export_runs": unexpected,
            "compare_runs": unexpected,
        }

    @pytest.mark.parametrize("argv", [["card"], ["--card"], ["--card-run", "r1"]])
    def test_card_is_a_local_command(
        self, monkeypatch: pytest.MonkeyPatch, argv: list[str]
    ) -> None:
        calls: list[argparse.Namespace] = []
        monkeypatch.setattr(card_cli, "run_card_command", lambda args, _console: calls.append(args))
        assert handle_local_command(_args(argv), Console(record=True), **self._handlers())
        assert len(calls) == 1

    def test_json_is_rejected(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_info:
            handle_local_command(_args(["--card", "--json"]), Console(), **self._handlers())
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        assert "--card does not support --json" in captured.out + captured.err


def _store_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.conftest import open_repository

    monkeypatch.chdir(tmp_path)
    with open_repository() as repo:
        for run_type, scores in (
            ("needle", {"accuracy": 50.0, "effective_context": None, "cells": []}),
            ("gsm8k", {"accuracy": 80.0, "total": 20, "n_shots": 8}),
        ):
            repo.upsert_scenario_run(
                {
                    "run_id": f"run-{run_type}",
                    "run_type": run_type,
                    "config": {"model": "org/Tiny-1B", "base_url": "http://***:1"},
                    "scores": scores,
                    "metadata": {"session_id": "sess-e2e", "hostname": "box-private"},
                }
            )


def test_main_renders_a_stored_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """End to end through ``main()`` and the real renderer: stored rows in, a card out."""
    from tool_eval_bench.cli.dispatch import main

    _store_session(tmp_path, monkeypatch)
    # Simulate a missing [card] extra: the SVG is still written, then exit 1.
    monkeypatch.setitem(sys.modules, "resvg_py", None)
    monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card", "--png", "--hardware", "M3 Max"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    (svg,) = (tmp_path / "runs" / "cards").glob("tiny-1b-*.svg")
    text = svg.read_text(encoding="utf-8")
    assert text.lstrip().startswith("<svg")
    assert "Tiny-1B" in text
    assert "M3 Max" in text
    assert "box-private" not in text
    assert "sess-e2e" not in text
    assert not svg.with_suffix(".png").exists()


def test_real_png_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    from tool_eval_bench.cli.dispatch import main

    _store_session(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["tool-eval-bench", "card", "-o", str(tmp_path / "c.png"), "--scale", "1"]
    )
    main()
    assert (tmp_path / "c.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "c.svg").exists()


def test_card_in_an_empty_directory_creates_no_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tool_eval_bench.cli.dispatch import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "runs").exists()


class TestTerminalAndComparisonModes:
    def test_focused_card_with_real_data_suppresses_guilt_tip(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        focused = CardData(
            model="Qwen3-8B",
            tool_version="3.1.0",
            created_at="2026-10-10T12:13:00Z",
            tool_eval=ToolEvalSummary(90.0, "★★★★★ Excellent", 14, 1, 0, 15),
        )
        text, _, _ = _run(monkeypatch, ["card", "-o", str(tmp_path / "c.svg")], card=focused)
        assert "Tip:" not in text

    def test_terminal_mode_prints_without_writing_files(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        renderer = _Renderer(png=False)
        monkeypatch.setattr(
            card_cli, "load_resolved_card_data", lambda **_: ResolvedCardData(FULL_CARD)
        )
        monkeypatch.setattr(card_cli, "_renderer", lambda: renderer)
        args = _args(["card", "--output-dir", str(tmp_path)])
        args.card_terminal = True
        console = Console(record=True, width=120)
        card_cli.run_card_command(args, console)
        text = console.export_text()
        assert "TERM:Qwen3-32B-AWQ:\u28ff" in text
        assert renderer.terminal_calls == [("Qwen3-32B-AWQ", 96)]
        assert renderer.layouts == []
        assert not (tmp_path / "cards").exists()

    def test_terminal_mode_with_explicit_output_writes_svg(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out = tmp_path / "out.svg"
        renderer = _Renderer()
        monkeypatch.setattr(
            card_cli, "load_resolved_card_data", lambda **_: ResolvedCardData(FULL_CARD)
        )
        monkeypatch.setattr(card_cli, "_renderer", lambda: renderer)
        args = _args(["card", "-o", str(out)])
        args.card_terminal = True
        console = Console(record=True, width=80)
        card_cli.run_card_command(args, console)
        assert out.read_text(encoding="utf-8") == "<svg>Qwen3-32B-AWQ</svg>"
        assert renderer.terminal_calls == [("Qwen3-32B-AWQ", 80)]

    def test_comparison_defaults_to_landscape_and_rejects_both_vs_flags(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        card_a = dataclasses.replace(FULL_CARD, model="Baseline-A", fingerprint="aaaa1111")
        card_b = dataclasses.replace(FULL_CARD, model="Candidate-B", fingerprint="bbbb2222")
        calls: list[dict[str, Any]] = []

        def fake_load(**kwargs: Any) -> ResolvedCardData:
            calls.append(kwargs)
            return ResolvedCardData(card_a if len(calls) == 1 else card_b)

        renderer = _Renderer()
        monkeypatch.setattr(card_cli, "load_resolved_card_data", fake_load)
        monkeypatch.setattr(card_cli, "_renderer", lambda: renderer)
        monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card"])

        args = _args(["card", "sess-a", "--output-dir", str(tmp_path)])
        args.card_vs = "sess-b"
        console = Console(record=True, width=200)
        card_cli.run_card_command(args, console)
        assert renderer.layouts == ["landscape"]
        assert (
            tmp_path / "cards" / "baseline-a-vs-candidate-b-20261010-1213-aaaa-bbbb.svg"
        ).exists()

        # Explicit --layout portrait overrides comparison landscape default
        calls.clear()
        renderer.layouts.clear()
        monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card", "--layout", "portrait"])
        args_p = _args(["card", "sess-a", "--layout", "portrait", "-o", str(tmp_path / "p.svg")])
        args_p.card_vs = "sess-b"
        card_cli.run_card_command(args_p, console)
        assert renderer.layouts == ["portrait"]

        # Both --vs and --vs-run raises exit 2
        args_bad = _args(["card"])
        args_bad.card_vs = "sess-b"
        args_bad.card_vs_run = ["r2"]
        with pytest.raises(SystemExit) as exc_info:
            card_cli.run_card_command(args_bad, console)
        assert exc_info.value.code == 2

    def test_comparison_terminal_and_bad_output_and_png_failure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        card_a = dataclasses.replace(FULL_CARD, model="Model-A")
        card_b = dataclasses.replace(FULL_CARD, model="Model-B")
        seq = iter(ResolvedCardData(c) for c in (card_a, card_b, card_a, card_b, card_a, card_b))
        renderer = _Renderer(png=False)
        monkeypatch.setattr(card_cli, "load_resolved_card_data", lambda **_: next(seq))
        monkeypatch.setattr(card_cli, "_renderer", lambda: renderer)

        # Terminal comparison without -o
        args_t = _args(["card"])
        args_t.card_vs_run = "run-b"
        args_t.card_terminal = True
        console = Console(record=True, width=120)
        card_cli.run_card_command(args_t, console)
        assert "TERM-CMP:Model-A-vs-Model-B" in console.export_text()

        # Bad -o suffix on comparison
        args_bad = _args(["card", "-o", str(tmp_path / "cmp.pdf")])
        args_bad.card_vs = "sess-b"
        with pytest.raises(SystemExit) as exc_bad:
            card_cli.run_card_command(args_bad, console)
        assert exc_bad.value.code == 2

        # PNG failure on comparison writes SVG then exits 1
        args_png = _args(["card", "-o", str(tmp_path / "cmp.svg"), "--png"])
        args_png.card_vs = "sess-b"
        with pytest.raises(SystemExit) as exc_png:
            card_cli.run_card_command(args_png, console)
        assert exc_png.value.code == 1
        assert (tmp_path / "cmp.svg").exists()

    def test_comparison_resolves_paired_stats_from_sqlite(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from tests.conftest import open_repository

        monkeypatch.chdir(tmp_path)
        scens_a = [
            {
                "scenario_id": f"TC-0{i}",
                "title": f"Scenario {i}",
                "category": "A",
                "status": "fail" if i <= 6 else "pass",
                "points": 0 if i <= 6 else 2,
                "duration_seconds": 1.0,
            }
            for i in range(1, 8)
        ]
        scens_b = [
            {
                "scenario_id": f"TC-0{i}",
                "title": f"Scenario {i}",
                "category": "A",
                "status": "pass",
                "points": 2,
                "duration_seconds": 0.9,
            }
            for i in range(1, 8)
        ]
        with open_repository() as repo:
            repo.upsert_scenario_run(
                {
                    "run_id": "run-a",
                    "run_type": "tool_eval",
                    "status": "completed",
                    "config": {"model": "Model-A", "config_fingerprint": "fp-a"},
                    "scores": {
                        "final_score": 14.3,
                        "rating": "★ Poor",
                        "category_scores": [
                            {
                                "category": "A",
                                "label": "Tool Selection",
                                "percent": 14.3,
                                "pass_count": 1,
                                "partial_count": 0,
                                "fail_count": 6,
                            }
                        ],
                        "scenario_results": scens_a,
                    },
                    "metadata": {"session_id": "sess-aaaa11"},
                }
            )
            repo.upsert_scenario_run(
                {
                    "run_id": "run-b",
                    "run_type": "tool_eval",
                    "status": "completed",
                    "config": {"model": "Model-B", "config_fingerprint": "fp-b"},
                    "scores": {
                        "final_score": 100.0,
                        "rating": "★★★★★ Excellent",
                        "category_scores": [
                            {
                                "category": "A",
                                "label": "Tool Selection",
                                "percent": 100.0,
                                "pass_count": 7,
                                "partial_count": 0,
                                "fail_count": 0,
                            }
                        ],
                        "scenario_results": scens_b,
                    },
                    "metadata": {"session_id": "sess-bbbb22"},
                }
            )

        out = tmp_path / "shootout.svg"
        args = _args(["card", "sess-aaaa11", "-o", str(out)])
        args.card_vs = "sess-bbbb22"
        monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card"])
        console = Console(record=True, width=200)
        card_cli.run_card_command(args, console)
        svg = out.read_text(encoding="utf-8")
        assert "A/B SHOOTOUT" in svg
        assert "sign p=0.031" in svg
        assert "Model-A" in svg and "Model-B" in svg

        # Also test --run + --vs-run path
        out2 = tmp_path / "shootout-runs.svg"
        args2 = _args(["card", "--run", "run-a", "-o", str(out2)])
        args2.card_vs_run = ["run-b"]
        card_cli.run_card_command(args2, console)
        assert "sign p=0.031" in out2.read_text(encoding="utf-8")

        # Multi-trial session comparison suppresses conflicting single-trial paired p-value
        from tool_eval_bench.domain.card import DriftCardSummary

        left_mt = dataclasses.replace(
            FULL_CARD,
            model="MT-A",
            tool_eval=dataclasses.replace(FULL_CARD.tool_eval, trials=3),  # type: ignore[arg-type]
        )
        right_mt = dataclasses.replace(
            FULL_CARD,
            model="MT-B",
            tool_eval=dataclasses.replace(FULL_CARD.tool_eval, trials=3),  # type: ignore[arg-type]
        )
        mt_seq = iter(
            [
                ResolvedCardData(left_mt, tool_eval_run={"scores": {"scenario_results": scens_a}}),
                ResolvedCardData(right_mt, tool_eval_run={"scores": {"scenario_results": scens_b}}),
            ]
        )
        monkeypatch.setattr(card_cli, "load_resolved_card_data", lambda **_: next(mt_seq))
        monkeypatch.setattr(
            card_cli,
            "_renderer",
            lambda: card_cli.importlib.import_module("tool_eval_bench.storage.reports.card"),
        )
        out3 = tmp_path / "shootout-mt.svg"
        args3 = _args(["card", "sess-aaaa11", "-o", str(out3)])
        args3.card_vs = "sess-bbbb22"
        card_cli.run_card_command(args3, console)
        assert "sign p=" not in out3.read_text(encoding="utf-8")

        drift_only_card = dataclasses.replace(
            FULL_CARD,
            perf=(),
            tool_eval=None,
            needle=None,
            accuracy=(),
            drift=DriftCardSummary(mean_kl_nats=0.01, p95_kl_nats=0.03),
        )
        assert card_cli._card_has_data(drift_only_card) is True

    @pytest.mark.parametrize("mode", ["session", "run_ids", "latest"])
    def test_comparison_queries_once_per_side_and_keeps_summary_stats_parity(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
    ) -> None:
        import sqlite3
        from contextlib import closing

        from tests.conftest import open_repository
        from tool_eval_bench.application import run_queries

        monkeypatch.chdir(tmp_path)

        def _make_scenarios(pass_count: int) -> list[dict[str, Any]]:
            return [
                {
                    "scenario_id": f"TC-0{i}",
                    "title": f"Scenario {i}",
                    "category": "A",
                    "status": "pass" if i <= pass_count else "fail",
                    "points": 2 if i <= pass_count else 0,
                    "duration_seconds": 1.0,
                }
                for i in range(1, 8)
            ]

        def _make_run(
            run_id: str,
            model: str,
            session_id: str,
            pass_count: int,
            *,
            fp: str,
        ) -> dict[str, Any]:
            pct = round(pass_count * 100.0 / 7, 1)
            return {
                "run_id": run_id,
                "run_type": "tool_eval",
                "status": "completed",
                "config": {"model": model, "config_fingerprint": fp},
                "scores": {
                    "final_score": pct,
                    "rating": "★★★★ Good" if pct >= 80 else "★ Poor",
                    "category_scores": [
                        {
                            "category": "A",
                            "label": "Tool Selection",
                            "percent": pct,
                            "pass_count": pass_count,
                            "partial_count": 0,
                            "fail_count": 7 - pass_count,
                        }
                    ],
                    "scenario_results": _make_scenarios(pass_count),
                },
                "metadata": {"session_id": session_id},
            }

        with open_repository() as repo:
            repo.upsert_scenario_run(_make_run("run-a-old", "Model-A", "sess-aaaa11", 1, fp="fa1"))
            repo.upsert_scenario_run(_make_run("run-a-new", "Model-A", "sess-aaaa11", 6, fp="fa2"))
            repo.upsert_scenario_run(_make_run("run-b-old", "Model-B", "sess-bbbb22", 2, fp="fb1"))
            repo.upsert_scenario_run(_make_run("run-b-new", "Model-B", "sess-bbbb22", 7, fp="fb2"))

        with closing(sqlite3.connect(tmp_path / "data" / "benchmarks.sqlite")) as conn, conn:
            for rid, ts in (
                ("run-a-old", "2026-10-10T10:00:00+00:00"),
                ("run-a-new", "2026-10-10T12:00:00+00:00"),
                ("run-b-old", "2026-10-10T10:05:00+00:00"),
                ("run-b-new", "2026-10-10T12:05:00+00:00"),
            ):
                conn.execute("UPDATE scenario_runs SET created_at=? WHERE run_id=?", (ts, rid))

        query_counts: dict[str, int] = {
            "get_runs": 0,
            "session_runs": 0,
            "resolve_session_prefix": 0,
            "latest_session_id": 0,
        }
        for name in tuple(query_counts):
            orig = getattr(run_queries, name)

            def _wrap(fn: Any, key: str) -> Any:
                def _inner(*a: Any, **kw: Any) -> Any:
                    query_counts[key] += 1
                    return fn(*a, **kw)

                return _inner

            monkeypatch.setattr(run_queries, name, _wrap(orig, name))

        captured: list[tuple[CardData, CardData, Any]] = []

        class _SpyRenderer(_Renderer):
            def render_comparison_card_svg(
                self,
                left: CardData,
                right: CardData,
                *,
                comparison: Any = None,
                layout: str = "landscape",
            ) -> str:
                captured.append((left, right, comparison))
                return super().render_comparison_card_svg(
                    left, right, comparison=comparison, layout=layout
                )

        renderer = _SpyRenderer()
        monkeypatch.setattr(card_cli, "_renderer", lambda: renderer)
        monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card"])

        out = tmp_path / f"cmp-{mode}.svg"
        if mode == "session":
            args = _args(["card", "sess-aaaa11", "-o", str(out)])
            args.card_vs = "sess-bbbb22"
        elif mode == "run_ids":
            args = _args(["card", "--run", "run-a-old", "--run", "run-a-new", "-o", str(out)])
            args.card_vs_run = ["run-b-old", "run-b-new"]
        else:
            args = _args(["card", "--model", "Model-A", "-o", str(out)])
            args.card_vs = "latest"

        card_cli.run_card_command(args, Console(record=True, width=200))

        assert len(captured) == 1
        left_card, right_card, comparison = captured[0]
        assert left_card.tool_eval is not None and left_card.tool_eval.score == pytest.approx(85.7)
        assert right_card.tool_eval is not None and right_card.tool_eval.score == pytest.approx(
            100.0
        )
        assert comparison is not None
        assert comparison["run_a"]["run_id"] == "run-a-new"
        assert comparison["run_b"]["run_id"] == "run-b-new"
        assert comparison["summary"]["improved"] == 1
        assert comparison["summary"]["regressed"] == 0
        assert comparison["summary"]["unchanged"] == 6

        if mode == "run_ids":
            assert query_counts == {
                "get_runs": 2,
                "session_runs": 0,
                "resolve_session_prefix": 0,
                "latest_session_id": 0,
            }
        elif mode == "session":
            assert query_counts == {
                "get_runs": 0,
                "session_runs": 2,
                "resolve_session_prefix": 2,
                "latest_session_id": 0,
            }
        else:
            assert query_counts == {
                "get_runs": 0,
                "session_runs": 2,
                "resolve_session_prefix": 0,
                "latest_session_id": 2,
            }

    @pytest.mark.parametrize("empty_side", ["left", "right"])
    def test_comparison_does_not_fallback_when_newest_tool_eval_has_empty_scenario_results(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, empty_side: str
    ) -> None:
        import sqlite3
        from contextlib import closing

        from tests.conftest import open_repository

        monkeypatch.chdir(tmp_path)
        scens_poor = [
            {
                "scenario_id": f"TC-0{i}",
                "title": f"Scenario {i}",
                "category": "A",
                "status": "fail" if i <= 6 else "pass",
                "points": 0 if i <= 6 else 2,
                "duration_seconds": 1.0,
            }
            for i in range(1, 8)
        ]
        scens_perfect = [
            {
                "scenario_id": f"TC-0{i}",
                "title": f"Scenario {i}",
                "category": "A",
                "status": "pass",
                "points": 2,
                "duration_seconds": 0.9,
            }
            for i in range(1, 8)
        ]

        def _row(
            run_id: str,
            model: str,
            session_id: str,
            score: float,
            pass_count: int,
            scenario_results: list[dict[str, Any]],
            fp: str,
        ) -> dict[str, Any]:
            return {
                "run_id": run_id,
                "run_type": "tool_eval",
                "status": "completed",
                "config": {"model": model, "config_fingerprint": fp},
                "scores": {
                    "final_score": score,
                    "rating": "★★★★ Good" if score >= 80 else "★ Poor",
                    "category_scores": [
                        {
                            "category": "A",
                            "label": "Tool Selection",
                            "percent": score,
                            "pass_count": pass_count,
                            "partial_count": 0,
                            "fail_count": 7 - pass_count,
                        }
                    ],
                    "scenario_results": scenario_results,
                },
                "metadata": {"session_id": session_id},
            }

        with open_repository() as repo:
            if empty_side == "left":
                repo.upsert_scenario_run(
                    _row("run-a-old", "Model-A", "sess-aaaa11", 14.3, 1, scens_poor, "fa1")
                )
                repo.upsert_scenario_run(
                    _row("run-a-new", "Model-A", "sess-aaaa11", 85.7, 6, [], "fa2")
                )
                repo.upsert_scenario_run(
                    _row("run-b-new", "Model-B", "sess-bbbb22", 100.0, 7, scens_perfect, "fb2")
                )
            else:
                repo.upsert_scenario_run(
                    _row("run-a-new", "Model-A", "sess-aaaa11", 14.3, 1, scens_poor, "fa2")
                )
                repo.upsert_scenario_run(
                    _row("run-b-old", "Model-B", "sess-bbbb22", 100.0, 7, scens_perfect, "fb1")
                )
                repo.upsert_scenario_run(
                    _row("run-b-new", "Model-B", "sess-bbbb22", 85.7, 6, [], "fb2")
                )

        with closing(sqlite3.connect(tmp_path / "data" / "benchmarks.sqlite")) as conn, conn:
            for rid, ts in (
                ("run-a-old", "2026-10-10T10:00:00+00:00"),
                ("run-a-new", "2026-10-10T12:00:00+00:00"),
                ("run-b-old", "2026-10-10T10:05:00+00:00"),
                ("run-b-new", "2026-10-10T12:05:00+00:00"),
            ):
                conn.execute("UPDATE scenario_runs SET created_at=? WHERE run_id=?", (ts, rid))

        out = tmp_path / f"empty-{empty_side}.svg"
        args = _args(["card", "sess-aaaa11", "-o", str(out)])
        args.card_vs = "sess-bbbb22"
        monkeypatch.setattr(sys, "argv", ["tool-eval-bench", "card"])
        card_cli.run_card_command(args, Console(record=True, width=200))
        svg = out.read_text(encoding="utf-8")

        if empty_side == "left":
            assert "86 → 100" in svg
            assert "6/7 → 7/7 passed" in svg
        else:
            assert "14 → 86" in svg
            assert "1/7 → 6/7 passed" in svg
        assert "sign p=" not in svg
        assert "0 improved" not in svg
