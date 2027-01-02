"""Tests for the shareable card renderer in ``storage.reports.card``."""

from __future__ import annotations

import inspect
import math
import re
import struct
import sys
import types
import xml.etree.ElementTree as ET
from dataclasses import replace
from importlib import resources

import pytest

from tests.card_fixtures import (
    ALL,
    accuracy_only,
    all_errored_needle,
    compact_smarts,
    excluded_scenarios,
    extreme,
    full_long,
    hardmode_only,
    interrupted_long,
    needle_eleven_depths,
    needle_misses,
    needle_single_cell,
    no_single_stream,
    perf_short,
    real_sparse,
    scenario_pack,
    sparse_perf_accuracy,
    subset_3_of_69,
    tool_eval_only,
    window_capped_deep,
    window_capped_long,
)
from tool_eval_bench.domain.card import (
    AccuracyResult,
    CardData,
    CardLayout,
    CategoryScore,
    NeedleCell,
    NeedleSummary,
    PerfPoint,
    ToolEvalSummary,
)
from tool_eval_bench.runner import perf_presets
from tool_eval_bench.storage.reports.card import (
    INSTALL_HINT,
    PngExportUnavailable,
    render_card_svg,
    render_comparison_card_svg,
    render_comparison_terminal_card,
    render_terminal_card,
    svg_to_png,
)
from tool_eval_bench.storage.reports.card import (
    _data as card_data_mod,
)
from tool_eval_bench.storage.reports.card import (
    _format as fmt,
)
from tool_eval_bench.storage.reports.card._allocator import (
    Slot,
    allocate,
)
from tool_eval_bench.storage.reports.card._data import (
    accuracy_note,
    cached_ttft_label,
    concurrency_series,
    engine_label,
    is_subset,
    needs_caution,
    plottable,
    public_version,
    scope_label,
    score_details,
    ttft_note,
    window_capped,
)
from tool_eval_bench.storage.reports.card._fonts import (
    FAMILIES,
    font_file_names,
    text_width,
    unsupported_characters,
)
from tool_eval_bench.storage.reports.card._header import (
    CHIP_GAP,
    CHIP_PAD,
    REPO,
    _model_lines,
    chip_labels,
    footer_receipt,
    stamp_runs,
)
from tool_eval_bench.storage.reports.card._layout import scope_ids
from tool_eval_bench.storage.reports.card._needle_panel import _needle_heatmap
from tool_eval_bench.storage.reports.card._perf_panels import (
    _decode_callout,
    _span_extent,
)
from tool_eval_bench.storage.reports.card._primitives import (
    LABEL,
    bar_color,
    log_decades,
    log_step,
    nice_ticks,
    spaced_labels,
)
from tool_eval_bench.storage.reports.card._score_panels import (
    Hero,
    accuracy_panel,
    chip_runs_for,
    hero_tile,
    outcome_bar,
)
from tool_eval_bench.storage.reports.card._svg import (
    ELLIPSIS,
    Run,
    attrs,
    first_fit,
    num,
    runs_text,
    text,
)
from tool_eval_bench.storage.reports.card._theme import FAIL, GOOD, PARTIAL, PASS, TOOL, Box

SVG_NS = "{http://www.w3.org/2000/svg}"
LAYOUTS: tuple[CardLayout, ...] = ("portrait", "landscape")
SIZES = {"portrait": (1080, 1350), "landscape": (1600, 900)}
MINUS = "\u2212"
_FONT_OF = {family: key for key, family in FAMILIES.items()}
_DESCENDERS = set("gjpqy(),;_|/[]{}Q")


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)  # noqa: S314


def _texts(svg: str) -> list[str]:
    return ["".join(el.itertext()) for el in _parse(svg).iter(f"{SVG_NS}text")]


def _all_text(svg: str) -> str:
    return " | ".join(_texts(svg))


def _style(el: ET.Element, inherited: dict[str, str]) -> dict[str, str]:
    keys = ("font-size", "font-family", "font-weight", "letter-spacing")
    return {**inherited, **{k: el.get(k, "") for k in keys if el.get(k) is not None}}


def _text_box(el: ET.Element) -> tuple[str, tuple[float, float, float, float]]:
    base = _style(el, {"font-size": "16", "font-family": "", "font-weight": "400"})
    runs = [(el.text or "", base, 0.0)] + [
        (c.text or "", _style(c, base), float(c.get("dx") or 0)) for c in el
    ]
    width, size, descent = 0.0, 0.0, 0.0
    for chunk, st, dx in runs:
        px = float(st["font-size"])
        width += dx + text_width(
            chunk,
            px,
            font=_FONT_OF.get(st["font-family"], "sans"),
            weight=int(st["font-weight"]),
            tracking=float(st.get("letter-spacing") or 0),
        )  # type: ignore[arg-type]
        if chunk:
            size, descent = (
                max(size, px),
                max(descent, (0.21 if set(chunk) & _DESCENDERS else 0.02) * px),
            )
    x, y = float(el.get("x", 0)), float(el.get("y", 0))
    anchor = el.get("text-anchor", "start")
    x0 = x - width if anchor == "end" else x - width / 2 if anchor == "middle" else x
    return "".join(r[0] for r in runs), (x0, y - 0.73 * size, x0 + width, y + descent)


def _overlaps(svg: str) -> list[tuple[str, str]]:
    boxes = [
        (c, b) for c, b in (_text_box(el) for el in _parse(svg).iter(f"{SVG_NS}text")) if c.strip()
    ]
    return [
        (ca, cb)
        for i, (ca, a) in enumerate(boxes)
        for cb, b in boxes[i + 1 :]
        if a[0] < b[2] - 1 and b[0] < a[2] - 1 and a[1] < b[3] - 1 and b[1] < a[3] - 1
    ]


def _panels(svg: str, *, dashed: bool) -> list[tuple[float, float, float, float]]:
    return [
        tuple(float(el.get(k, 0)) for k in ("x", "y", "width", "height"))  # type: ignore[misc]
        for el in _parse(svg).iter(f"{SVG_NS}rect")
        if re.fullmatch(r"url\(#c[0-9a-f]{8}-panel\)", el.get("fill", ""))
        and (el.get("opacity") is not None) is dashed
    ]


def _degenerate() -> CardData:
    nan, inf = math.nan, math.inf
    return CardData(
        model="",
        tool_version="",
        created_at="",
        max_context=0,
        perf_pp=0,
        perf=(
            PerfPoint(0, 1, nan, 0.0, 0.0, inf, nan),
            PerfPoint(16384, 1, 0.0, 1.0, 0.0, 0.0, -5.0),
            PerfPoint(0, 4, 1.0, nan, inf, 1.0),
        ),
        tool_eval=ToolEvalSummary(
            score=nan,
            rating="",
            passed=0,
            partial=0,
            failed=0,
            total=0,
            categories=(CategoryScore("A", "x", nan), CategoryScore("B", "y", -40)),
            trials=0,
        ),
        needle=NeedleSummary(
            cells=(NeedleCell(0, nan, True), NeedleCell(-5, 0.5, False)),
            accuracy=nan,
            effective_context=None,
            errors=5,
        ),
        accuracy=(AccuracyResult("", nan), AccuracyResult("X", -0.5)),
    )


def _slot(
    min_h: float,
    max_h: float,
    sink: bool = False,
    *,
    rigid: bool = False,
    floor: float | None = None,
) -> Slot:
    return Slot(lambda box: "", min_h, max_h, sink, rigid=rigid, floor=floor)


def _chips_width(labels: list[str]) -> float:
    return sum(text_width(lbl, 14, weight=500) + 2 * CHIP_PAD for lbl in labels) + CHIP_GAP * max(
        len(labels) - 1, 0
    )


def _needle_cells(svg: str) -> list[ET.Element]:
    root = _parse(f'<svg xmlns="http://www.w3.org/2000/svg">{svg}</svg>')
    return [
        el
        for el in root.iter(f"{SVG_NS}rect")
        if el.get("fill") in (PASS, FAIL) and el.get("opacity") in ("0.72", "0.95")
    ]


EXPECTED_TEXT: dict[str, tuple[str, ...]] = {
    "a_full_long": (
        "LONG PRESET",
        "cached: +2K tokens on cached context",
        "cold, full context prefill",
        "402 ms",
        "97 scenarios",
        "tok/s max aggregate",
    ),
    "b_tool_eval_only": (
        "69 scenarios \u00b7 mean of 3 trials",
        "86",
        "56 pass",
        "Tool Selection",
        "Structured Output",
    ),
    "c_perf_short": (
        "SHORT PRESET",
        "--perf --perf-preset long",
        "The long preset charts decode and TTFT to 128K.",
        "198",
    ),
    "d_extreme": (
        "Per-depth grid not stored for this run \u00b7 1 errored",
        "estimated",
        f"{MINUS}99.9%",
        "tool-eval-bench v2.0.0.dev41",
    ),
    "e_needle_misses": (
        "35/43 found \u00b7 2 errored",
        "--perf --concurrency 1,2,4,8",
        "MMLU",
        "IFEval",
    ),
    "f_real_sparse": (
        "subset: 3 of 69 scenarios",
        "vLLM 0.21.1rc1.dev292",
        "24 of 28 errored",
        "GSM8K",
        "IFEval",
    ),
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", sorted(ALL))
def test_every_fixture_renders_valid_non_overlapping_svg(name: str, layout: CardLayout) -> None:
    svg = render_card_svg(ALL[name](), layout=layout)
    root = _parse(svg)
    w, h = SIZES[layout]
    assert root.tag == f"{SVG_NS}svg" and (
        root.get("width"),
        root.get("height"),
        root.get("viewBox"),
    ) == (str(w), str(h), f"0 0 {w} {h}")
    assert not re.search(r'="[^"]*\b(nan|inf)\b', svg, re.IGNORECASE)
    assert _overlaps(svg) == []
    assert svg.count("://") == 1 and re.findall(r"github\.com/[\w./-]+", svg) == [REPO]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", sorted(EXPECTED_TEXT))
def test_fixture_shows_expected_labels_and_hints(name: str, layout: CardLayout) -> None:
    text_cf = _all_text(render_card_svg(ALL[name](), layout=layout)).casefold()
    assert all(exp.casefold() in text_cf for exp in EXPECTED_TEXT[name])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_card_layout_contracts_across_both_orientations(layout: CardLayout) -> None:
    assert render_card_svg(full_long(), layout=layout) == render_card_svg(
        full_long(), layout=layout
    )
    footer = next(
        t
        for t in _texts(render_card_svg(full_long(), layout=layout))
        if t.startswith("tool-eval-bench v")
    )
    assert (
        footer == "tool-eval-bench v1.14.0 \u00b7 seed 42 \u00b7 cfg a1b2c3d4e5f6"
        and "preset" not in footer.lower()
    )

    hostile = "<script>alert('x')</script>&\"' \x00\x1b\x7f<foreignObject>"
    d_host = replace(
        full_long(),
        model=hostile,
        engine=hostile,
        quantization=hostile,
        hardware='<a href="https://evil.example">x</a>',
        fingerprint=hostile,
        tool_version=hostile,
        accuracy=(AccuracyResult(hostile, 0.5),),
    )
    s_host = render_card_svg(d_host, layout=layout)
    r_host = _parse(s_host)
    assert "<script" not in s_host and ("evil.example" not in s_host or "&lt;a href" in s_host)
    assert all(
        el.tag.removeprefix(SVG_NS) not in {"script", "foreignObject", "image", "a"}
        and not any("href" in k for k in el.attrib)
        for el in r_host.iter()
    )
    assert "<script>" in r_host.findtext(f"{SVG_NS}title", "")

    for data in (perf_short(), replace(perf_short(), accuracy=accuracy_only().accuracy)):
        t_perf = _all_text(render_card_svg(data, layout=layout))
        assert (
            "drop --perf-only" not in t_perf
            and "Tool calling not scored" not in t_perf
            and t_perf.count("TOOL CALLING") == 0
            and "DECODE" in t_perf
            and "PREFILL" in t_perf
        )
    t_acc = _all_text(render_card_svg(accuracy_only(), layout=layout))
    assert "drop --*-only" not in t_acc and "--perf-only" not in t_acc and "ACCURACY" in t_acc

    peak = max(concurrency_series(plottable(full_long())), key=lambda p: p.tg_tps_total)
    assert f"per request {fmt.rate(peak.tg_tps)}" in _all_text(
        render_card_svg(full_long(), layout=layout)
    )

    t_short = _all_text(render_card_svg(perf_short(), layout=layout))
    assert (
        "Short preset: depths 0 to 8K" in t_short
        and "--perf --perf-preset long" in t_short
        and "stopped" not in t_short.lower()
        and "Decode tok/s" not in t_short
    )

    hatch = re.compile(r'fill="url\(#c[0-9a-f]{8}-hatch\)"')
    assert hatch.search(render_card_svg(needle_misses(), layout=layout)) and not hatch.search(
        render_card_svg(full_long(), layout=layout)
    )

    t_ext = _all_text(render_card_svg(extreme(), layout=layout))
    assert (
        t_ext.count("Safety cap") == 1
        and "capped" in t_ext
        and extreme().model not in t_ext
        and ELLIPSIS in t_ext
    )

    s_deg = render_card_svg(_degenerate(), layout=layout)
    _parse(s_deg)
    assert not re.search(r"\b(nan|inf)\b", s_deg, re.IGNORECASE) and "unknown model" in _all_text(
        s_deg
    )

    t_c2 = _all_text(render_card_svg(no_single_stream(), layout=layout))
    assert "Not measured" not in t_c2.split("TOOL CALLING")[0]
    assert all(
        m in t_c2
        for m in (
            "per request at c=2, estimated",
            "per request at c=2 by context depth",
            "per request (est.)",
            "c=2 to 8",
        )
    )

    t_wc = _all_text(render_card_svg(window_capped_long(), layout=layout))
    assert (
        window_capped(plottable(window_capped_long()))
        and "capped at 16K by the 32K window" in t_wc
        and "--perf-preset long" not in t_wc
    )
    assert "capped at 64K by the 96K window" in _all_text(
        render_card_svg(window_capped_deep(), layout=layout)
    )

    for base in (full_long(), accuracy_only()):
        unm, zero = (
            _all_text(
                render_card_svg(
                    replace(base, accuracy=(AccuracyResult("GSM8K", v, errors=5, items=5),)),
                    layout=layout,
                )
            )
            for v in (math.nan, 0.0)
        )
        assert (
            "n/a" in unm
            and "errored" in unm
            and len(re.findall(r"(?<![\d.])0%", unm)) == len(re.findall(r"(?<![\d.])0%", zero)) - 1
        )

    t_int = _all_text(render_card_svg(interrupted_long(), layout=layout))
    assert (
        all(m in t_int for m in ("incomplete", "3 cells failed", "depth pass incomplete"))
        and "--perf-preset long" not in t_int
    )

    for d_sub in (subset_3_of_69(), real_sparse()):
        ts = _all_text(render_card_svg(d_sub, layout=layout))
        assert "subset: 3 of 69 scenarios" in ts and "Excellent" not in ts and "\u2605" not in ts

    s_sp = render_card_svg(sparse_perf_accuracy(), layout=layout)
    assert sum(w * h for _, _, w, h in _panels(s_sp, dashed=True)) < 0.25 * sum(
        w * h for _, _, w, h in _panels(s_sp, dashed=False)
    ) and "ACCURACY" in _all_text(s_sp)

    t_nm = _all_text(render_card_svg(needle_misses(), layout=layout))
    m_nm = re.search(r"35/43 found \u00b7 (\d+)%", t_nm)
    assert "35/43 found" in t_nm and (m_nm is None or m_nm.group(1) == "81")
    t_ae = _all_text(render_card_svg(all_errored_needle(), layout=layout))
    assert (
        "all 15 cells errored" in t_ae
        and "effective context" not in t_ae
        and "0% found" not in t_ae
        and all(c in t_ae for c in ("8K", "16K", "32K"))
    )

    s_fl = render_card_svg(full_long(), layout=layout)
    r_fl = _parse(s_fl)
    heroes = [
        el
        for el in r_fl.iter(f"{SVG_NS}text")
        if (el.text or "") == "151" and [c.text for c in el] == ["tok/s"]
    ]
    assert heroes
    y_lc = float(
        next(el for el in r_fl.iter(f"{SVG_NS}text") if (el.text or "") == "LONG CONTEXT").get(
            "y", 0
        )
    )
    assert next(p for p in _panels(s_fl, dashed=False) if p[1] < y_lc < p[1] + p[3])[3] >= 280
    assert (
        LABEL >= 13
        and min(float(el.get("font-size", 16)) for el in r_fl.iter() if el.get("font-size")) >= 12
    )


@pytest.mark.parametrize(
    ("layout", "build", "marker"),
    [
        (ly, b, m)
        for ly in LAYOUTS
        for b, m in (
            (hardmode_only, "Hard Mode only"),
            (scenario_pack, "scenario pack"),
            (excluded_scenarios, "3 excluded"),
        )
    ],
)
def test_suite_markers_are_rendered(build: object, marker: str, layout: CardLayout) -> None:
    t = _all_text(render_card_svg(build(), layout=layout))  # type: ignore[operator]
    assert marker in t and "subset" not in t


def test_single_layout_svg_and_png_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="unknown card layout"):
        render_card_svg(full_long(), layout="square")  # type: ignore[arg-type]

    for ly in LAYOUTS:
        ring_svg = render_card_svg(accuracy_only(), layout=ly)
        r_texts = _texts(ring_svg)
        assert all(
            r.name in r_texts and fmt.percent(r.accuracy) in r_texts
            for r in accuracy_only().accuracy
        )
        assert ring_svg.count("<circle") >= 2 * len(accuracy_only().accuracy)
    assert accuracy_panel(Box(0, 0, 468, 400), accuracy_only()).count("<circle") == 0

    te = extreme().tool_eval
    assert (
        te is not None
        and te.safety_capped
        and "Safety" not in outcome_bar(Box(0, 0, 400, 36), te)
        and "capped" not in outcome_bar(Box(0, 0, 400, 36), te)
    )
    assert "vLLM 0.21.1rc1.dev292" in _all_text(
        render_card_svg(real_sparse())
    ) and "g97e4022c6" not in _all_text(render_card_svg(real_sparse()))

    cleaned = plottable(_degenerate())
    assert [(p.depth, p.concurrency) for p in cleaned.perf] == [(16384, 1)] and cleaned.perf[
        0
    ].cached_ttft_ms is None
    assert (
        cleaned.needle is not None
        and cleaned.needle.cells == ()
        and plottable(full_long()) == full_long()
    )

    monkeypatch.setitem(sys.modules, "resvg_py", None)
    assert (
        "git+https://github.com/SeraphimSerapis/tool-eval-bench.git" in INSTALL_HINT
        and "tool-eval-bench[card]" in INSTALL_HINT
    )
    with pytest.raises(PngExportUnavailable, match=re.escape("tool-eval-bench[card]")) as caught:
        svg_to_png(render_card_svg(full_long()))
    assert str(caught.value) == INSTALL_HINT
    for bad_scale in (0, -1, math.nan):
        with pytest.raises(ValueError, match="scale"):
            svg_to_png("<svg/>", scale=bad_scale)

    calls: list[dict[str, object]] = []
    for model, fallback in (("gemma-3", False), ("\u901a\u4e49\u5343\u95ee", True)):
        calls.clear()
        monkeypatch.setitem(
            sys.modules,
            "resvg_py",
            types.SimpleNamespace(svg_to_bytes=lambda **kw: (calls.append(kw), b"png")[1]),
        )
        assert svg_to_png(render_card_svg(replace(full_long(), model=model))) == b"png"
        assert calls[0]["skip_system_fonts"] is not fallback

    fonts = resources.files("tool_eval_bench.storage.reports.card").joinpath("fonts")
    assert all(
        fonts.joinpath(n).read_bytes()[:4] in (b"\x00\x01\x00\x00", b"OTTO")
        for n in font_file_names()
    )
    licenses = [p.name for p in fonts.iterdir() if p.name.endswith(".txt")]
    assert sum("OFL" in n for n in licenses) == 2 and "SOURCES.txt" in licenses

    te_np = replace(
        full_long().tool_eval, score=99.6, categories=(CategoryScore("A", "Tool Selection", 99.7),)
    )  # type: ignore[type-var]
    t_np = _all_text(render_card_svg(replace(full_long(), tool_eval=te_np)))
    assert "99.6/100" in t_np and "100/100" not in t_np and "99.7" in t_np

    t_8k = _all_text(
        render_card_svg(
            replace(window_capped_long(), max_context=8192, perf=window_capped_long().perf[:1])
        )
    )
    assert "Long preset capped at 0 by the 8K window" in t_8k and "--perf-preset long" not in t_8k

    first, second = render_card_svg(full_long()), render_card_svg(tool_eval_only())
    assert len({re.findall(r'id="(c[0-9a-f]{8})-', s)[0] for s in (first, second)}) == 2
    for svg in (first, second):
        ids, refs = (
            set(re.findall(r'id="([\w-]+)"', svg)),
            set(re.findall(r"url\(#([\w-]+)\)", svg)),
        )
        assert len(set(re.findall(r'id="(c[0-9a-f]{8})-', svg))) == 1 and refs and refs <= ids
    assert render_card_svg(full_long()) == first

    ring_txt = _texts(render_card_svg(tool_eval_only()))
    assert "56/69" in ring_txt and not any(re.fullmatch(r"\d+(\.\d)?%", t) for t in ring_txt)
    assert "raw" not in inspect.signature(text).parameters
    assert num(float("nan")) == "0" and num(float("-inf")) == "0"
    raw_attr = "hi\x00\x1fthere"
    frag = (
        "<svg xmlns='http://www.w3.org/2000/svg'>"
        + text(float("nan"), float("inf"), "bad\x00\x07name", size=12, fill="#000\x01")
        + f"<g {attrs(data_label=raw_attr)}/></svg>"
    )
    ET.fromstring(frag)  # noqa: S314


@pytest.mark.parametrize(("scale", "expected"), [(1.0, (100, 50)), (2.0, (200, 100))])
def test_png_export_uses_scale(scale: float, expected: tuple[int, int]) -> None:
    pytest.importorskip("resvg_py")
    png = svg_to_png(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50" viewBox="0 0 100 50"><rect width="100" height="50" fill="#0B1020"/></svg>',
        scale=scale,
    )
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == expected


def test_formatting_and_data_helpers() -> None:
    for n, exp in [
        (0, "0"),
        (512, "512"),
        (4096, "4K"),
        (131072, "128K"),
        (100_000, "100K"),
        (123_456, "123.5K"),
        (1024 * 1024, "1M"),
        (1536 * 1024, "1.5M"),
        (2_000_000, "2M"),
        (999_999, "1M"),
        (999_499, "999.5K"),
    ]:
        assert fmt.tokens(n) == exp
    for v, exp in [
        (1234.4, "1,234"),
        (142.3, "142"),
        (12.34, "12.3"),
        (0.854, "0.85"),
        (-1, "n/a"),
    ]:
        assert fmt.rate(v) == exp
    assert fmt.rate(math.nan) == fmt.rate(math.inf) == "n/a"
    for ms, exp in [
        (5, ("5.0", "ms")),
        (850, ("850", "ms")),
        (999.6, ("1.0", "s")),
        (2400, ("2.4", "s")),
        (0, ("0", "ms")),
        (0.01, ("<0.1", "ms")),
        (412_000, ("6.9", "min")),
        (7_200_000, ("2.0", "h")),
        (1_234_567, ("20.6", "min")),
        (math.inf, ("n/a", "")),
        (-3, ("n/a", "")),
    ]:
        assert fmt.duration(ms) == exp
    for f, exp in [
        (0.712, "71%"),
        (1.0, "100%"),
        (0.0, "0%"),
        (0.9998, "99.9%"),
        (0.003, "0.3%"),
        (0.000001, "0.1%"),
        (7.0, "700%"),
        (-0.5, f"{MINUS}50%"),
        (math.nan, "n/a"),
    ]:
        assert fmt.percent(f) == exp
    for c, exp in [
        (0.12, "+12%"),
        (-0.32, f"{MINUS}32%"),
        (-0.9998, f"{MINUS}99.9%"),
        (math.inf, "n/a"),
    ]:
        assert fmt.signed_percent(c) == exp
    for v, exp in [
        (0, "0"),
        (2.5, "2.5"),
        (50, "50"),
        (1200, "1.2K"),
        (9000, "9K"),
        (12_000, "12K"),
        (999_600, "1M"),
        (2_500_000, "2.5M"),
    ]:
        assert fmt.axis_rate(v) == exp
    for v, exp in [
        (10, "10 ms"),
        (1000, "1 s"),
        (60_000, "1 min"),
        (600_000, "10 min"),
        (3.6e6, "1 h"),
    ]:
        assert fmt.axis_duration(v) == exp
    for v, exp in [
        (99.6, "99.6"),
        (99.96, "99.9"),
        (100.0, "100"),
        (0.4, "0.4"),
        (0.0, "0"),
        (86.4, "86"),
    ]:
        assert fmt.score(v) == exp
    for v, exp in [
        ("0.21.1rc1.dev292+g97e4022c6.d20260526", "0.21.1rc1.dev292"),
        ("0.1.dev19023+g1234abc", "0.1.dev19023"),
        ("0.25.2.dev0", "0.25.2.dev0"),
        ("2.0.0.dev41", "2.0.0.dev41"),
        ("0.11.0", "0.11.0"),
        ("b6750", "b6750"),
    ]:
        assert public_version(v) == exp
    assert (
        engine_label("vLLM", "0.12.0rc1.dev999+gdeadbeef") == "vLLM 0.12.0rc1.dev999"
        and engine_label("vLLM", None) == "vLLM"
        and engine_label(None, None) is None
    )

    for tot, exc, ss, sub in [
        (3, 0, 69, True),
        (69, 0, 69, False),
        (66, 3, 69, False),
        (69, 0, 97, True),
        (28, 0, 28, False),
        (3, 0, None, False),
    ]:
        assert (
            is_subset(ToolEvalSummary(80.0, "", tot, 0, 0, tot, suite_size=ss, excluded=exc)) is sub
        )

    te = tool_eval_only().tool_eval
    assert te is not None
    details = score_details(te, passed=True)
    assert (
        details[0] == "69 scenarios \u00b7 56 of 69 passed \u00b7 mean of 3 trials"
        and details[-1] == "69 scenarios"
        and all(d.startswith("69 scenarios") for d in details)
    )
    sparse, excl, hard, pack = (
        real_sparse().tool_eval,
        excluded_scenarios().tool_eval,
        hardmode_only().tool_eval,
        scenario_pack().tool_eval,
    )
    assert sparse is not None and scope_label(sparse) == "subset: 3 of 69 scenarios"
    assert (
        excl is not None
        and scope_label(excl) == "66 scenarios \u00b7 3 excluded"
        and needs_caution(excl)
        and not is_subset(excl)
    )
    assert (
        hard is not None
        and scope_label(hard) == "28 scenarios \u00b7 Hard Mode only"
        and "28 \u00b7 Hard Mode only" in score_details(hard)
    )
    assert (
        pack is not None
        and scope_label(pack) == "40 scenarios \u00b7 scenario pack"
        and not needs_caution(pack)
    )

    assert (
        ttft_note(full_long())[0]
        == "TTFT cold: full context prefill \u00b7 cached: +2K tokens on cached context"
    )
    assert all(
        "cached" not in n
        for n in ttft_note(
            replace(
                full_long(), perf=tuple(replace(p, cached_ttft_ms=None) for p in full_long().perf)
            )
        )
    )
    assert cached_ttft_label(full_long(), "402 ms")[0] == "cached, +2K new tokens: 402 ms"
    assert cached_ttft_label(replace(full_long(), perf_pp=None), "402 ms") == (
        "cached context: 402 ms",
        "cached: 402 ms",
    )

    for ch in ({"perf_failed_cells": 1}, {"max_context": 256 * 1024}):
        d = replace(window_capped_long(), **ch)
        assert not window_capped(plottable(d)) and "capped at" not in _all_text(render_card_svg(d))
    assert (
        card_data_mod.CHAT_TEMPLATE_HEADROOM == perf_presets.CHAT_TEMPLATE_HEADROOM
        and card_data_mod.LONG_PRESET_DEPTH == max(perf_presets.PRESET_DEFAULTS["long"].depths)
    )
    assert window_capped(plottable(replace(window_capped_long(), max_context=128 * 1024)))
    assert _decode_callout(
        [PerfPoint(0, 1, 1.0, 100.0, 100.0, 1.0), PerfPoint(65536, 1, 1.0, 30.0, 30.0, 1.0)]
    ) == (f"{MINUS}70%", "at 64K")
    for tiny in (0.001, 0.5):
        assert _decode_callout(
            [PerfPoint(0, 1, 1.0, tiny, tiny, 1.0), PerfPoint(65536, 1, 1.0, 30.0, 30.0, 1.0)]
        ) == ("30.0", "tok/s at 64K")

    capped_adequate = replace(
        full_long(),
        tool_eval=replace(
            full_long().tool_eval,
            score=88.0,
            rating="★★★ Adequate (safety-capped)",
            safety_capped=True,
        ),
    )
    capped_txt = _all_text(render_card_svg(capped_adequate, layout="portrait"))
    assert "Adequate" in capped_txt and "Ade…" not in capped_txt and "category" not in capped_txt
    narrow_hero = hero_tile(
        Box(0, 0, 212, 152),
        Hero("TOOL CALLING", TOOL, "95", "/100", stars=(5, "Outstanding"), capped=True),
        48.0,
    )
    assert ELLIPSIS in narrow_hero and "capped" in narrow_hero


def test_layout_chips_scales_and_panel_primitives() -> None:
    roomy = chip_labels(full_long(), 2000)
    assert roomy == ["vLLM 0.11.0", "FP8", "RTX PRO 6000 Blackwell 96GB", "256K context"]
    tw = _chips_width(roomy) - 20
    tight = chip_labels(full_long(), tw)
    assert tight[-1] == "256K ctx" and _chips_width(tight) <= tw
    ext_l = chip_labels(extreme(), 760)
    assert (
        len(ext_l) == 4
        and _chips_width(ext_l) <= 760
        and ext_l[1].endswith(ELLIPSIS)
        and ext_l[2].endswith(ELLIPSIS)
        and chip_labels(extreme(), 50) == []
    )

    pub = "tool-eval-bench v2.0.0.dev41 \u00b7 seed 2147483647 \u00b7 cfg ffffffffffff"
    rm = text_width(pub, 12, font="mono")
    sq = footer_receipt(extreme(), rm - 60)
    assert (
        footer_receipt(extreme(), 2000) == pub
        and footer_receipt(extreme(), rm) == pub
        and (sq.endswith(ELLIPSIS) or "cfg" in sq)
        and text_width(sq, 12, font="mono") <= rm - 60
    )
    assert (
        footer_receipt(replace(full_long(), seed=None, fingerprint=None), 2000)
        == "tool-eval-bench v1.14.0"
    )

    assert _model_lines("gemma-3-27b-it", 900, 64, 30, 2) == (64, ["gemma-3-27b-it"])
    sz2, l2 = _model_lines(extreme().model, 900, 64, 30, 2)
    assert (
        len(l2) == 2
        and all(text_width(ln, sz2, font="display", weight=700, tracking=-1.0) <= 900 for ln in l2)
        and l2[0].startswith("org-with-a-long-name/")
    )
    sz1, l1 = _model_lines(extreme().model, 600, 48, 30, 1)
    assert (
        sz1 == 30
        and len(l1) == 1
        and ELLIPSIS in l1[0]
        and l1[0].startswith("org")
        and text_width(l1[0], sz1, font="display", weight=700, tracking=-1.0) <= 600
    )

    assert text_width("", 14) == 0 and text_width("WWW", 14) > text_width("iii", 14)
    assert text_width("abc", 28) == pytest.approx(2 * text_width("abc", 14)) and text_width(
        "abc", 14, tracking=2
    ) == pytest.approx(text_width("abc", 14) + 6)
    assert (
        unsupported_characters("Qwen3 \u901a\u4e49 \u2605 \u00b7 \u00e9") == "\u901a\u4e49"
        and unsupported_characters("plain ascii") == ""
    )

    assert nice_ticks(1501) == [0, 500, 1000, 1500, 2000] and nice_ticks(0) == nice_ticks(
        math.nan
    ) == [0.0, 1.0]
    t9 = nice_ticks(9000)
    assert (
        t9[0] == 0
        and t9[-1] >= 9000
        and len({round(b - a, 6) for a, b in zip(t9, t9[1:], strict=False)}) == 1
    )
    assert (
        log_decades([40, 400_000]) == (1, 6)
        and log_decades([100]) == (2, 3)
        and log_decades([0, -1, math.nan]) == (0, 1)
    )
    assert (log_step(5, 200), log_step(5, 40), log_step(1, 5)) == (1, 3, 1)
    assert (
        spaced_labels([], []) == []
        and spaced_labels([5], [10]) == [True]
        and spaced_labels([0, 10, 20, 100], [30] * 4) == [True, False, False, True]
        and spaced_labels([0, 50, 100], [10] * 3) == [True, True, True]
    )

    assert allocate(300, [_slot(50, 100), _slot(50, 100, sink=True)]) == [100, 200]
    assert allocate(150, [_slot(50, 200), _slot(50, 60)]) == [90, 60] and allocate(
        300, [_slot(50, 100)]
    ) == [300]
    assert allocate(50, [_slot(50, 60), _slot(50, 60)]) == [25, 25] and allocate(
        180, [_slot(100, 200, floor=60), _slot(100, 200)]
    ) == [80, 100]
    assert allocate(400, [_slot(100, 150), _slot(88, 88, rigid=True)]) == [312, 88] and allocate(
        400, [_slot(100, 150, rigid=True), _slot(88, 88, rigid=True)]
    ) == [231, 169]
    assert allocate(
        400, [_slot(100, 150), _slot(100, 150, sink=True), _slot(88, 88, rigid=True)]
    ) == [150, 162, 88]

    assert (
        first_fit(["much longer wording", "short"], text_width("short", 14) + 1, 14) == "short"
        and first_fit(["fits easily"], 1000, 14) == "fits easily"
        and first_fit(["nothing here fits"], 40, 14).endswith(ELLIPSIS)
    )
    line = [(0.0, 0.0), (100.0, 100.0)]
    assert _span_extent([line], 20, 30) == (20, 30) and _span_extent([line], 200, 300) is None

    mmlu = real_sparse().accuracy[1]
    assert (
        accuracy_note(mmlu) == "28 of 14,042 q \u00b7 24 of 28 errored"
        and accuracy_note(mmlu, detail=False) == "24 of 28 errored"
        and "24 of 28 errored" in _all_text(render_card_svg(compact_smarts()))
    )

    c1 = _needle_cells(_needle_heatmap(Box(0, 0, 900, 300), needle_single_cell().needle))  # type: ignore[arg-type]
    assert len(c1) == 1 and float(c1[0].get("width", 0)) <= 160
    c11 = _needle_cells(_needle_heatmap(Box(0, 0, 420, 160), needle_eleven_depths().needle))  # type: ignore[arg-type]
    assert len(c11) == 22 and all(float(c.get("height", 0)) > 0 for c in c11)

    d_il = plottable(interrupted_long())
    assert "".join(r.content for r in stamp_runs(d_il, 2000)).startswith(
        "pp 2,048"
    ) and "incomplete \u00b7 3 cells failed" in "".join(r.content for r in stamp_runs(d_il, 2000))
    assert [r.content for r in stamp_runs(d_il, 300)] == ["incomplete \u00b7 3 cells failed"]

    acc = compact_smarts().accuracy
    r_ch = ["".join(r.content for r in runs) for runs in chip_runs_for(acc, 2000, 13)]
    t_ch = ["".join(r.content for r in runs) for runs in chip_runs_for(acc, 260, 13)]
    shown = sum(1 for c in t_ch if not c.startswith("+"))
    more = [c for c in t_ch if c.startswith("+")]
    assert (
        r_ch[0].startswith("GSM8K75%")
        and "24 of 28 errored" in r_ch[0]
        and (more == [f"+{len(acc) - shown} more"] or shown == len(acc))
    )
    assert (bar_color(92), bar_color(70), bar_color(45), bar_color(10)) == (
        PASS,
        GOOD,
        PARTIAL,
        FAIL,
    )
    assert chip_runs_for((AccuracyResult("MMLU", 0.25),), 2000, 13)[0][1].fill == FAIL

    svg_r = runs_text(0, 0, [Run("A", 13, "#fff", tracking=1.6), Run("b", 13, "#fff", gap=4)])
    assert 'letter-spacing="1.6"' in svg_r and 'letter-spacing="0"' in svg_r and 'dx="4"' in svg_r
    scoped = scope_ids(
        '<svg><defs><g id="panel"/></defs><rect fill="url(#panel)"/><text>url(#panel)</text></svg>'
    )
    assert "<text>url(#panel)</text>" in scoped and re.search(
        r'fill="url\(#c[0-9a-f]{8}-panel\)"', scoped
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "builder",
    [tool_eval_only, perf_short, accuracy_only, real_sparse],
    ids=["tool_eval_only", "perf_short", "accuracy_only", "real_sparse"],
)
def test_focused_cards_render_zero_dashed_ghost_boxes(builder: object, layout: CardLayout) -> None:
    data = builder()  # type: ignore[operator]
    svg = render_card_svg(data, layout=layout)
    text_all = _all_text(svg)
    for ghost_phrase in (
        "Not measured",
        "Not scored",
        "Speed not measured",
        "Retrieval not measured",
        "Accuracy not measured",
        "Tool calling not scored",
        "drop --perf-only",
        "drop --*-only",
    ):
        assert ghost_phrase not in text_all
    assert 'opacity="0.06"' not in svg
    if builder is perf_short:
        # depth_strip reports measured shallow depths (not a missing-mode ghost).
        assert len(_panels(svg, dashed=True)) <= 1
    else:
        assert _panels(svg, dashed=True) == []


def test_terminal_braille_card_and_drift_buffered_indicators() -> None:
    from tool_eval_bench.storage.reports.card._terminal import _display_width

    for name, builder in ALL.items():
        for ansi in (True, False):
            rendered = render_terminal_card(builder(), width=96, ansi=ansi)
            if not ansi:
                assert "\x1b" not in rendered
            for line_text in rendered.splitlines():
                assert _display_width(line_text) == 96, (name, ansi, line_text)

    plain = render_terminal_card(full_long(), width=96, ansi=False)
    assert any("\u2800" <= ch <= "\u28ff" for ch in plain)
    assert "Qwen3-Coder-30B-A3B-Instruct-FP8" in plain
    assert "LONG PRESET" in plain
    assert "CONCURRENCY" in plain
    assert "NEEDLE" in plain

    colored = render_terminal_card(full_long(), width=96, ansi=True)
    assert "\x1b[" in colored

    # Optional future attributes via getattr (stream_buffered + drift) + hostile escaping
    hostile_card = replace(
        extreme(),
        model="evil\x1b[31m<script>alert(1)</script>\x07",
        hardware="GPU\x1b[2JBox",
    )
    object.__setattr__(hostile_card, "stream_buffered", True)
    object.__setattr__(
        hostile_card,
        "drift",
        {
            "kl_mean": 0.0142,
            "kl_p95": 0.089,
            "jsd_bits": 0.011,
            "same_top1_pct": 0.962,
            "verdict": "low_drift",
            "note": "within tolerance",
        },
    )
    out_hostile = render_terminal_card(hostile_card, width=88, ansi=False)
    assert "\x1b" not in out_hostile
    assert "[buffered]" in out_hostile
    assert "KL 0.0142 nats" in out_hostile
    assert "Safety cap applied" in out_hostile
    assert "within tolerance" in out_hostile


@pytest.mark.parametrize("layout", LAYOUTS)
def test_comparison_svg_and_terminal_cards(layout: CardLayout) -> None:
    with pytest.raises(ValueError, match="unknown card layout"):
        render_comparison_card_svg(full_long(), extreme(), layout="square")  # type: ignore[arg-type]

    comparison = {
        "summary": {"improved": 8, "regressed": 2, "unchanged": 59},
        "paired_stats": {
            "shared_count": 69,
            "sign_p_value": 0.0215,
            "verdict": "significant_improvement",
            "ci95_low_pct": 1.8,
            "ci95_high_pct": 9.4,
        },
        "mcnemar": {"discordant_pairs": 10, "p_value": 0.019, "significant": True},
        "comparability_warnings": ["Quantization differs"],
    }

    pairs = [
        ("full_vs_extreme", full_long(), extreme()),
        ("tool_vs_sparse", tool_eval_only(), real_sparse()),
        ("perf_vs_perf", perf_short(), perf_short()),
        ("acc_vs_acc", accuracy_only(), accuracy_only()),
        ("asymmetric", full_long(), tool_eval_only()),
        ("degenerate", _degenerate(), _degenerate()),
    ]
    for label, left_card, right_card in pairs:
        svg = render_comparison_card_svg(
            left_card, right_card, comparison=comparison, layout=layout
        )
        root = _parse(svg)
        w, h = SIZES[layout]
        assert (root.get("width"), root.get("height")) == (str(w), str(h)), label
        assert not re.search(r'="[^"]*\b(nan|inf)\b', svg, re.IGNORECASE), label
        assert _overlaps(svg) == [], (label, layout)
        assert _panels(svg, dashed=True) == [], (label, layout)
        assert svg.count("://") == 1

    full_txt = _all_text(
        render_comparison_card_svg(full_long(), extreme(), comparison=comparison, layout=layout)
    )
    assert "A/B SHOOTOUT" in full_txt and "sign p=0.021" in full_txt

    hostile = "<script>alert('x')</script>&\"' \x00\x1b\x7f<foreignObject>"
    h_left = replace(
        full_long(),
        model=hostile,
        hardware='<a href="https://evil.example">x</a>',
        accuracy=(AccuracyResult(hostile, 0.5),),
    )
    h_svg = render_comparison_card_svg(h_left, extreme(), comparison=comparison, layout=layout)
    h_root = _parse(h_svg)
    assert "<script" not in h_svg
    assert all(
        el.tag.removeprefix(SVG_NS) not in {"script", "foreignObject", "image", "a"}
        and not any("href" in k for k in el.attrib)
        for el in h_root.iter()
    )
    assert _overlaps(h_svg) == []

    term_cmp = render_comparison_terminal_card(
        full_long(), extreme(), comparison=comparison, width=96, ansi=False
    )
    assert "A/B SHOOTOUT" in term_cmp
    assert "sign_p_value" not in term_cmp
    assert "significant_improvement" in term_cmp
    assert "Quantization differs" in term_cmp

    # F-08 regressions: <=1% same_top1_pct must NOT inflate by 100x, and inf KL renders explicitly
    from tool_eval_bench.domain.card import DriftCardSummary

    drift_low_top1 = replace(
        tool_eval_only(),
        drift=DriftCardSummary(
            mean_kl_nats=math.inf,
            p95_kl_nats=math.inf,
            jsd_bits=0.45,
            same_top1_pct=0.926,
            verdict="high drift",
        ),
    )
    term_low = render_terminal_card(drift_low_top1, width=96, ansi=False)
    assert "KL inf nats" in term_low
    assert "p95 inf" in term_low
    assert "top1 0.9%" in term_low
    assert "92.6%" not in term_low


def test_window_capped_unknown_context_and_count_only_needle_all_errored() -> None:
    # Unknown max_context must never claim a long sweep was window-capped.
    unknown_ctx = replace(window_capped_long(), max_context=None)
    assert not window_capped(plottable(unknown_ctx))
    assert "capped at" not in _all_text(render_card_svg(unknown_ctx))

    # Count-only needle with 0% accuracy across answered cells (errors < total) is NOT all-errored.
    answered_zero = replace(
        tool_eval_only(),
        needle=NeedleSummary(cells=(), accuracy=0.0, effective_context=None, errors=1),
    )
    txt_zero = _all_text(render_card_svg(answered_zero))
    assert "0%" in txt_zero and "1 errored" in txt_zero and "All 1 cells errored" not in txt_zero

    # Count-only needle with NaN accuracy (zero answered cells) IS all-errored.
    zero_answered = replace(
        tool_eval_only(),
        needle=NeedleSummary(cells=(), accuracy=math.nan, effective_context=None, errors=9),
    )
    txt_err = _all_text(render_card_svg(zero_answered))
    assert (
        "All 9 cells errored" in txt_err
        and "No needle was answered" in txt_err
        and "effective context" not in txt_err
    )


def _svg_text_fills(svg: str) -> dict[str, list[str]]:
    """Map stripped SVG <text> content to its list of fill colors."""
    fills: dict[str, list[str]] = {}
    for el in _parse(svg).iter():
        if el.tag == f"{SVG_NS}text":
            txt = "".join(el.itertext()).strip()
            fills.setdefault(txt, []).append(el.get("fill") or "")
    return fills


def _cmp_card(
    model: str,
    *,
    score: float | None = None,
    categories: tuple[CategoryScore, ...] = (),
    perf: tuple[PerfPoint, ...] = (),
    needle: NeedleSummary | None = None,
    accuracy: tuple[AccuracyResult, ...] = (),
) -> CardData:
    te = (
        ToolEvalSummary(
            score=score,
            rating="Good",
            passed=8,
            partial=1,
            failed=1,
            total=10,
            categories=categories,
        )
        if score is not None
        else None
    )
    return CardData(
        model=model,
        tool_version="0.21.0",
        created_at="2026-04-01T00:00:00Z",
        tool_eval=te,
        perf=perf,
        needle=needle,
        accuracy=accuracy,
    )


def test_comparison_deadbands_and_polarity_parity() -> None:
    from tool_eval_bench.storage.reports.card._terminal import (
        _C_FAIL,
        _C_MUTED,
        _C_PASS,
        _C_TEXT2,
    )
    from tool_eval_bench.storage.reports.card._theme import FAIL, MUTED, PASS, TEXT_2

    # Sub-deadband deltas must render neutral/muted in both SVG and terminal cards.
    left_sub = _cmp_card(
        "model-a",
        score=80.0,
        categories=(
            CategoryScore("A", "Alpha", 80.0),
            CategoryScore("B", "Beta", 80.0),
            CategoryScore("C", "Gamma", 80.0),
        ),
        perf=(
            PerfPoint(
                depth=0,
                concurrency=1,
                pp_tps=1024.0,
                tg_tps=128.0,
                tg_tps_total=128.0,
                ttft_ms=1024.0,
            ),
        ),
        needle=NeedleSummary(cells=(), accuracy=0.8000, effective_context=8192),
        accuracy=(AccuracyResult("GSM8K", 0.7000),),
    )
    right_sub = _cmp_card(
        "model-b",
        score=80.04,  # < 0.05 pts deadband -> 0.0 pts (neutral)
        categories=(
            CategoryScore("A", "Alpha", 80.4),  # < 0.5 deadband -> 0 (muted)
            CategoryScore("B", "Beta", 80.5),  # == 0.5 boundary -> +1 (better, never muted)
            CategoryScore("C", "Gamma", 79.5),  # == -0.5 boundary -> −1 (worse)
        ),
        perf=(
            PerfPoint(
                depth=0,
                concurrency=1,
                pp_tps=1028.0,  # +0.390625% (< 0.5% deadband) -> +0.4%
                tg_tps=128.5,  # +0.390625% (< 0.5% deadband) -> +0.4%
                tg_tps_total=128.5,
                ttft_ms=1020.0,  # -0.390625% (< 0.5% deadband) -> −0.4%
            ),
        ),
        needle=NeedleSummary(cells=(), accuracy=0.8004, effective_context=8192),  # 0.04 pp < 0.05
        accuracy=(AccuracyResult("GSM8K", 0.7004),),  # 0.04 pp < 0.05
    )

    svg = render_comparison_card_svg(left_sub, right_sub, layout="landscape")
    fills = _svg_text_fills(svg)
    assert TEXT_2 in fills["0.0 pts"]
    assert TEXT_2 in fills["+0.4%"]
    assert TEXT_2 in fills[f"{fmt.MINUS}0.4%"]
    assert MUTED in fills["0"]
    assert PASS in fills["+1"] and MUTED not in fills["+1"]
    assert FAIL in fills[f"{fmt.MINUS}1"]
    assert MUTED in fills["0 pp"] and PASS not in fills["0 pp"]

    term_ansi = render_comparison_terminal_card(left_sub, right_sub, width=96, ansi=True)
    by_label = {re.sub(r"\x1b\[[0-9;]*m", "", ln): ln for ln in term_ansi.splitlines()}
    tc_line = next(raw for plain, raw in by_label.items() if "Tool Calling" in plain)
    dec_line = next(raw for plain, raw in by_label.items() if "Decode" in plain)
    pre_line = next(raw for plain, raw in by_label.items() if "Prefill" in plain)
    ttft_line = next(raw for plain, raw in by_label.items() if "TTFT" in plain)
    ndl_line = next(raw for plain, raw in by_label.items() if "Needle" in plain)
    gsm_line = next(raw for plain, raw in by_label.items() if "GSM8K" in plain)
    cat_a_line = next(raw for plain, raw in by_label.items() if "Alpha" in plain)
    cat_b_line = next(raw for plain, raw in by_label.items() if "Beta" in plain)
    cat_c_line = next(raw for plain, raw in by_label.items() if "Gamma" in plain)

    assert "0.0 pts" in tc_line and f"{_C_TEXT2}0.0 pts" in tc_line
    assert f"{_C_TEXT2}+0.4%" in dec_line
    assert f"{_C_TEXT2}+0.4%" in pre_line
    assert f"{_C_TEXT2}{fmt.MINUS}0.4%" in ttft_line
    assert f"{_C_MUTED}0 pp" in ndl_line
    assert f"{_C_MUTED}    0 pp" in gsm_line
    assert f"{_C_MUTED}   0" in cat_a_line
    assert f"{_C_PASS}  +1" in cat_b_line and _C_MUTED not in cat_b_line.split("→")[1]
    assert f"{_C_FAIL}  {fmt.MINUS}1" in cat_c_line

    # Above-deadband regressions and improvements (including TTFT where lower is better)
    right_big = _cmp_card(
        "model-b",
        score=75.0,
        perf=(
            PerfPoint(
                depth=0,
                concurrency=1,
                pp_tps=921.6,  # -10%
                tg_tps=153.6,  # +20%
                tg_tps_total=153.6,
                ttft_ms=1228.8,  # +20% (higher TTFT = worse)
            ),
        ),
        needle=NeedleSummary(cells=(), accuracy=0.70, effective_context=4096),
        accuracy=(AccuracyResult("GSM8K", 0.80),),
    )
    svg_big = render_comparison_card_svg(left_sub, right_big, layout="landscape")
    fills_big = _svg_text_fills(svg_big)
    assert FAIL in fills_big[f"{fmt.MINUS}5.0 pts"]
    assert PASS in fills_big["+20%"]
    assert FAIL in fills_big[f"{fmt.MINUS}10%"]
    assert FAIL in fills_big["+20%"]  # TTFT higher = worse
    assert FAIL in fills_big[f"{fmt.MINUS}10.0 pp"]
    assert PASS in fills_big["+10.0 pp"]

    term_big = render_comparison_terminal_card(
        left_sub,
        right_big,
        comparison={"paired_stats": {"shared_count": 5, "sign_p_value": True}},
        width=96,
        ansi=True,
    )
    assert f"{_C_FAIL}{fmt.MINUS}5.0 pts" in term_big
    assert "p=" not in term_big
    assert f"{_C_PASS}+20%" in term_big
    assert f"{_C_FAIL}{fmt.MINUS}10%" in term_big
    assert f"{_C_FAIL}+20%" in term_big
    assert f"{_C_FAIL}{fmt.MINUS}10.0 pp" in term_big
    assert f"{_C_PASS}+10.0 pp" in term_big


@pytest.mark.parametrize("only_side", ["A", "B"])
def test_comparison_single_sided_labels_parity(only_side: str) -> None:
    populated = _cmp_card(
        "populated",
        score=88.0,
        categories=(CategoryScore("A", "Alpha", 88.0),),
        perf=(
            PerfPoint(
                depth=0,
                concurrency=1,
                pp_tps=1200.0,
                tg_tps=100.0,
                tg_tps_total=100.0,
                ttft_ms=250.0,
            ),
        ),
        needle=NeedleSummary(cells=(), accuracy=0.95, effective_context=32768),
        accuracy=(AccuracyResult("MMLU", 0.72),),
    )
    empty = _cmp_card("empty")
    left, right = (populated, empty) if only_side == "A" else (empty, populated)
    expected = f"{only_side} only"

    svg = render_comparison_card_svg(left, right, layout="landscape")
    fills = _svg_text_fills(svg)
    # Tool Calling, Decode, Prefill, TTFT all carry the single-sided label in SVG
    assert len(fills.get(expected, [])) == 4

    term = render_comparison_terminal_card(left, right, width=96, ansi=False)
    for prefix in ("Tool Calling", "Decode", "Prefill", "TTFT", "Needle"):
        row_line = next(ln for ln in term.splitlines() if prefix in ln)
        assert expected in row_line, (prefix, row_line)
    # Category and accuracy tables keep dash glyph when single-sided
    cat_line = next(ln for ln in term.splitlines() if "Alpha" in ln)
    acc_line = next(ln for ln in term.splitlines() if "MMLU" in ln)
    assert cat_line.rstrip("│ ").endswith("—")
    assert acc_line.rstrip("│ ").endswith("—")


def test_comparison_non_finite_empty_names_and_category_order_parity() -> None:
    from tool_eval_bench.storage.reports.card._compare_data import (
        category_delta,
        points_delta,
        pp_delta,
        relative_delta,
    )

    # Non-finite values and non-positive baselines on BOTH sides must render "—", never "nan" or "A only".
    left = _cmp_card(
        "base",
        score=math.nan,
        categories=(
            CategoryScore("D", "DeltaCat", 50.0),  # A-only -> sorted after shared
            CategoryScore("C", "CatSmall", 80.0),  # swing 5
            CategoryScore("B", "CatTieB", 70.0),  # swing 20, code B < Z
            CategoryScore("Z", "CatTieZ", 70.0),  # swing 20
            CategoryScore("N", "CatMissing", math.nan),  # non-finite -> swing 0
        ),
        perf=(
            PerfPoint(
                depth=0, concurrency=1, pp_tps=0.0, tg_tps=50.0, tg_tps_total=50.0, ttft_ms=0.0
            ),
        ),
        needle=NeedleSummary(cells=(), accuracy=math.nan, effective_context=None, errors=4),
        accuracy=(
            AccuracyResult("   ", 0.9),
            AccuracyResult("\x00\x1b", 0.8),
            AccuracyResult("GSM8K", math.nan),
        ),
    )
    right = _cmp_card(
        "cand",
        score=82.0,
        categories=(
            CategoryScore("C", "CatSmall", 85.0),
            CategoryScore("B", "CatTieB", 90.0),
            CategoryScore("Z", "CatTieZ", 50.0),
            CategoryScore("N", "CatMissing", 60.0),
            CategoryScore("E", "EchoCat", 40.0),  # B-only -> sorted after D
        ),
        perf=(
            PerfPoint(
                depth=0, concurrency=1, pp_tps=500.0, tg_tps=75.0, tg_tps_total=75.0, ttft_ms=120.0
            ),
        ),
        needle=NeedleSummary(cells=(), accuracy=0.90, effective_context=16384),
        accuracy=(
            AccuracyResult("   ", 0.5),
            AccuracyResult("GSM8K", 0.75),
        ),
    )

    svg = render_comparison_card_svg(left, right, layout="landscape")
    svg_txt = _all_text(svg)
    assert "nan" not in svg_txt.lower()
    assert "A only" not in svg_txt and "B only" not in svg_txt
    assert _overlaps(svg) == []

    term = render_comparison_terminal_card(left, right, width=96, ansi=False)
    assert "nan" not in term.lower()
    assert "A only" not in term and "B only" not in term
    # Non-finite needle renders "— → 90%" with "—" delta, not "n/a" or "nan pp"
    ndl_line = next(ln for ln in term.splitlines() if "Needle" in ln)
    assert "— → 90%" in ndl_line and ndl_line.rstrip("│ ").endswith("—")
    # Empty cleaned accuracy names are filtered out; only GSM8K appears under ACCURACY DELTAS
    acc_section = term.split("ACCURACY DELTAS")[1].split("tool-eval-bench")[0]
    acc_rows = [ln for ln in acc_section.splitlines() if "→" in ln]
    assert len(acc_rows) == 1 and "GSM8K" in acc_rows[0]

    # Category ordering must match identically in SVG and terminal: B, Z (swing 20), C (5), N (0/NaN), D, E (single-sided)
    expected_order = ["CatTieB", "CatTieZ", "CatSmall", "CatMissing", "DeltaCat", "EchoCat"]
    svg_positions = [svg_txt.index(name) for name in expected_order]
    term_positions = [term.index(name) for name in expected_order]
    assert svg_positions == sorted(svg_positions)
    assert term_positions == sorted(term_positions)

    # Empty-only accuracy cards suppress ACCURACY DELTAS and DELTA SUMMARY when no metrics exist
    empty_acc_a = _cmp_card("a", accuracy=(AccuracyResult("   ", 0.9),))
    empty_acc_b = _cmp_card("b", accuracy=(AccuracyResult("\x00", 0.8),))
    assert "ACCURACY DELTAS" not in _all_text(render_comparison_card_svg(empty_acc_a, empty_acc_b))
    empty_term = render_comparison_terminal_card(empty_acc_a, empty_acc_b, ansi=False)
    assert "ACCURACY DELTAS" not in empty_term and "DELTA SUMMARY" not in empty_term

    # Direct helper guards for both-None and non-finite/negative inputs
    assert points_delta(None, None) == ("—", "muted")
    assert relative_delta(math.inf, 10.0) == ("—", "muted")
    assert relative_delta(10.0, -1.0) == ("—", "muted")
    assert pp_delta(math.nan, 0.5) == ("—", "muted")
    assert category_delta(math.nan, 50.0) == ("—", "muted")


def test_terminal_single_card_shared_helper_parity() -> None:
    from tool_eval_bench.domain.card import CardData, NeedleCell, NeedleSummary
    from tool_eval_bench.storage.reports.card._data import split_model_org
    from tool_eval_bench.storage.reports.card._terminal import render_terminal_card

    # Multi-slash model dims the entire prefix up to the last slash.
    assert split_model_org("hf.co/Qwen/Qwen3-32B-GGUF") == ("hf.co/Qwen/", "Qwen3-32B-GGUF")
    card_ansi = render_terminal_card(
        CardData(
            model="hf.co/Qwen/Qwen3-32B-GGUF",
            created_at="2026-03-20T00:00:00Z",
            tool_version="0.1.0",
            needle=NeedleSummary(accuracy=math.nan, errors=4, effective_context=None, cells=()),
        ),
        width=96,
        ansi=True,
    )
    assert "hf.co/Qwen/\x1b[0m" in card_ansi
    assert "all 4 cells errored" in card_ansi
    assert "n/a found" not in card_ansi

    # Answered-but-failed needle grid reports <4K effective context callout in terminal card.
    failed_grid = render_terminal_card(
        CardData(
            model="org/model",
            created_at="2026-03-20T00:00:00Z",
            tool_version="0.1.0",
            needle=NeedleSummary(
                accuracy=0.0,
                errors=0,
                effective_context=None,
                cells=(
                    NeedleCell(context_tokens=4096, depth_percent=0.0, found=False, error=False),
                    NeedleCell(context_tokens=8192, depth_percent=0.5, found=False, error=False),
                ),
            ),
        ),
        width=96,
        ansi=False,
    )
    assert "<4K effective" in failed_grid
    assert "0/2 found (0%)" in failed_grid


def test_removed_card_panels_facade_and_layout_reexports_stay_absent() -> None:
    import importlib
    import importlib.util

    from tool_eval_bench.storage.reports.card import _layout

    assert importlib.util.find_spec("tool_eval_bench.storage.reports.card._panels") is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("tool_eval_bench.storage.reports.card._panels")

    assert set(_layout.__all__) == {"SIZES", "render", "scope_ids"}
    removed_layout_reexports = (
        "ACCURACY_HINT",
        "CHIP_GAP",
        "CHIP_PAD",
        "NEEDLE_HINT",
        "REPO",
        "SPEED_HINT",
        "TOOL_HINT",
        "Slot",
        "_model_lines",
        "allocate",
        "chip_labels",
        "footer_receipt",
        "hint_rows",
        "stamp_runs",
    )
    for name in removed_layout_reexports:
        assert name not in _layout.__all__, f"_layout.__all__ should not re-export {name}"

    removed_unused_bindings = (
        "ACCURACY_HINT",
        "CHIP_GAP",
        "CHIP_PAD",
        "NEEDLE_HINT",
        "REPO",
        "SPEED_HINT",
        "TOOL_HINT",
        "allocate",
        "chip_labels",
        "footer_receipt",
        "hint_rows",
        "stamp_runs",
    )
    for name in removed_unused_bindings:
        assert not hasattr(_layout, name), f"_layout.{name} should stay removed"

    from dataclasses import fields

    from tool_eval_bench.storage.reports.card import _allocator

    removed_allocator_hints = (
        "ACCURACY_HINT",
        "HINT_MIN_W",
        "Hint",
        "NEEDLE_HINT",
        "SPEED_HINT",
        "TOOL_HINT",
        "_hint_slot",
        "hint_rows",
    )
    for name in removed_allocator_hints:
        assert not hasattr(_allocator, name), f"_allocator.{name} should stay removed"
    assert "hint" not in {f.name for f in fields(_allocator.Slot)}


def test_svg_card_muted_text_meets_wcag_aa_contrast() -> None:
    from tool_eval_bench.storage.reports.card import _theme

    def _parse_hex(color: str) -> tuple[float, float, float]:
        hx = color.lstrip("#")
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))

    def _over(
        fg: tuple[float, float, float], alpha: float, bg: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (
            fg[0] * alpha + bg[0] * (1.0 - alpha),
            fg[1] * alpha + bg[1] * (1.0 - alpha),
            fg[2] * alpha + bg[2] * (1.0 - alpha),
        )

    def _rel_lum(rgb: tuple[float, float, float]) -> float:
        lin = [
            (c / 255.0) / 12.92 if (c / 255.0) <= 0.04045 else ((c / 255.0 + 0.055) / 1.055) ** 2.4
            for c in rgb
        ]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def _contrast(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
        l1, l2 = _rel_lum(fg), _rel_lum(bg)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    defs_root = ET.fromstring(_theme.defs(1600, 900))  # noqa: S314
    glow_stops: dict[str, tuple[tuple[float, float, float], float]] = {}
    panel_alpha = 0.82
    grid_alpha = 0.045
    for elem in defs_root.iter():
        tag = elem.tag.split("}")[-1]
        elem_id = elem.attrib.get("id", "")
        if tag == "radialGradient" and elem_id.startswith("glow"):
            stop = next(elem.iter("stop"))
            glow_stops[elem_id] = (
                _parse_hex(stop.attrib["stop-color"]),
                float(stop.attrib["stop-opacity"]),
            )
        elif tag == "linearGradient" and elem_id == "panel":
            stop = next(elem.iter("stop"))
            panel_alpha = float(stop.attrib["stop-opacity"])
        elif tag == "pattern" and elem_id == "grid":
            path = next(elem.iter("path"))
            grid_alpha = float(path.attrib["stroke-opacity"])
    assert set(glow_stops) == {"glowA", "glowB", "glowC"}

    bg_top = _parse_hex(_theme.BG_TOP)
    bg_bottom = _parse_hex(_theme.BG_BOTTOM)
    panel_top = _parse_hex(_theme.PANEL_TOP)
    panel_bottom = _parse_hex(_theme.PANEL_BOTTOM)
    stroke = _parse_hex(_theme.STROKE)
    muted = _parse_hex(_theme.MUTED)

    surfaces: dict[str, tuple[float, float, float]] = {
        "BG_BOTTOM": bg_bottom,
        "BG_TOP": bg_top,
        "PANEL_BOTTOM": panel_bottom,
        "PANEL_TOP": panel_top,
        "pill over PANEL_TOP": _over(stroke, 0.05, panel_top),
    }
    bg_top_grid = _over(stroke, grid_alpha, bg_top)
    for name, (glow_rgb, glow_alpha) in glow_stops.items():
        base = bg_bottom if name == "glowC" else bg_top
        glow_surface = _over(glow_rgb, glow_alpha, base)
        surfaces[f"{name} peak"] = glow_surface
        surfaces[f"grid + {name} peak"] = _over(glow_rgb, glow_alpha, bg_top_grid)
        panel_over = _over(panel_top, panel_alpha, glow_surface)
        surfaces[f"panel over {name} peak"] = panel_over
        surfaces[f"dashed panel over {name} peak"] = _over(
            panel_top, panel_alpha * 0.5, glow_surface
        )
        surfaces[f"pill over panel + {name} peak"] = _over(stroke, 0.05, panel_over)

    for surface_name, bg_rgb in surfaces.items():
        ratio = _contrast(muted, bg_rgb)
        assert ratio >= 4.5, f"MUTED {_theme.MUTED} contrast {ratio:.2f}:1 < 4.5 on {surface_name}"

    # Preserve clear visual hierarchy: FAINT < MUTED < TEXT_2 < TEXT.
    assert (
        _rel_lum(_parse_hex(_theme.FAINT))
        < _rel_lum(muted)
        < _rel_lum(_parse_hex(_theme.TEXT_2))
        < _rel_lum(_parse_hex(_theme.TEXT))
    )

    single_svg = render_card_svg(full_long())
    compare_svg = render_comparison_card_svg(full_long(), full_long())
    for label, svg in (("single", single_svg), ("comparison", compare_svg)):
        assert f'fill="{_theme.MUTED}"' in svg, f"{label} SVG missing MUTED text fills"
        assert "#6E788C" not in svg.upper(), f"{label} SVG still contains low-contrast #6E788C"
