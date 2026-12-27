"""Shared HTML document, section, and CLI entry helpers for comparison reports."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from tool_eval_bench.compare_reports._common import (
    card_labels,
    config_note,
    date_range_and_version,
    dname,
    esc,
    join_phrases,
    pct_cls,
    reviewer_suffix,
    short_label,
)

HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{page_title} \u2022 {title}</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&amp;family=Space+Grotesk:wght@500;600&amp;display=swap');
    :root{{--primary:#0f172a}}
    body{{font-family:'Inter',system-ui,sans-serif}}
    .font-display{{font-family:'Space Grotesk','Inter',system-ui,sans-serif;font-weight:600}}
    .score-card{{transition:transform .2s cubic-bezier(.4,0,.2,1)}}
    .metric-bar{{height:6px;background:linear-gradient(90deg,#64748b,#0ea47a);border-radius:9999px}}
    .comparison-table th{{font-weight:700;color:#1e2937}}
    .section-header{{font-size:1.05rem;letter-spacing:-.015em}}
    .verdict-win{{background:linear-gradient(135deg,#0ea47a,#15803d);color:#fff}}
    .model-label{{font-size:.75rem;font-weight:700;letter-spacing:.5px}}
    .stat-value{{font-feature-settings:"tnum"}}
    .light-card{{background:#fff;border:1px solid #94a3b8;box-shadow:0 2px 4px rgb(15 23 42 / .08)}}
    .diff-positive{{color:#15803d;font-weight:600}}
    .diff-negative{{color:#b91c1c;font-weight:600}}
    table{{border-collapse:separate;border-spacing:0}}
    .scenario-row:hover{{background-color:#f8fafc}}
    .winner-badge{{background:#15803d;color:#fff;font-size:.65rem;padding:1px 9px;border-radius:9999px;font-weight:700;letter-spacing:.5px}}
  </style>
</head>"""

HTML_FOOTER = "</body>\n</html>"


class ComparisonOutcome(StrEnum):
    """Canonical verdict state for a pair of compared benchmark reports."""

    WINNER = "winner"
    TIE = "tie"
    BOTH_WITHHELD = "both_withheld"


@dataclass(frozen=True)
class ComparisonPair:
    w: dict[str, Any]
    r: dict[str, Any]
    wl_raw: str
    rl_raw: str
    wl: str
    rl: str
    wd: str
    rd: str
    wdn: str
    rdn: str
    date_str: str
    ver: str
    outcome: ComparisonOutcome

    @property
    def tie(self) -> bool:
        return self.outcome is not ComparisonOutcome.WINNER

    @property
    def withheld_both(self) -> bool:
        return self.outcome is ComparisonOutcome.BOTH_WITHHELD


def prepare_comparison_pair(
    da: dict[str, Any],
    db: dict[str, Any],
    *,
    score_key: str,
    version_key: str,
    deepseek_alias: bool = False,
    strip_gguf: bool = False,
) -> ComparisonPair:
    def _key(d: dict[str, Any]) -> tuple[bool, float]:
        s = d.get(score_key)
        return (s is not None, float(s) if s is not None else -1.0)

    w, r = (da, db) if _key(da) >= _key(db) else (db, da)
    (wl_raw, wd), (rl_raw, rd) = (
        short_label(
            d["model_name"],
            d["model_api"],
            quantization=d.get("quantization") or "",
            deepseek_alias=deepseek_alias,
            strip_gguf=strip_gguf,
        )
        for d in (w, r)
    )
    if wl_raw == rl_raw:
        # Add the first detail that both reports have and that differs.
        w_details, r_details = (
            (
                d["model_api"].split("/")[-1],
                d["model_api"],
                (d.get("model_root") or "").split("/")[-1],
                d.get("model_root"),
                d.get("quantization"),
            )
            for d in (w, r)
        )
        for w_detail, r_detail in zip(w_details, r_details, strict=True):
            if w_detail and r_detail and w_detail != r_detail:
                wl_raw, rl_raw = f"{wl_raw} ({w_detail})", f"{rl_raw} ({r_detail})"
                break
    wl_raw += reviewer_suffix(w, short=True)
    rl_raw += reviewer_suffix(r, short=True)
    date_str, ver = date_range_and_version(da, db, version_key)
    ws, rs = w.get(score_key), r.get(score_key)
    if ws is None and rs is None:
        outcome = ComparisonOutcome.BOTH_WITHHELD
    elif ws == rs:
        outcome = ComparisonOutcome.TIE
    else:
        outcome = ComparisonOutcome.WINNER
    return ComparisonPair(
        w=w,
        r=r,
        wl_raw=wl_raw,
        rl_raw=rl_raw,
        wl=esc(wl_raw),
        rl=esc(rl_raw),
        wd=wd,
        rd=rd,
        wdn=dname(w),
        rdn=dname(r),
        date_str=date_str,
        ver=ver,
        outcome=outcome,
    )


def section_header(icon_cls: str, title_html: str, *, indent: str = "      ") -> str:
    return (
        f'{indent}<div class="section-header font-semibold mb-3 px-1 flex items-center gap-x-2 text-slate-800">\n'
        f'{indent}  <i class="fa-solid {icon_cls} text-slate-600"></i>\n'
        f"{indent}  <span>{title_html}</span>\n"
        f"{indent}</div>"
    )


def _model_card(
    label_html: str,
    display_name: str,
    subtitle: str,
    score_html: str,
    score_sub: str,
    pills: Sequence[tuple[str, str]],
    *,
    winner: bool,
) -> str:
    border = (
        "border-emerald-300 shadow-sm ring-1 ring-emerald-200" if winner else "border-slate-300"
    )
    title_cls = " text-emerald-900" if winner else ""
    sub_cls = "text-emerald-800" if winner else "text-slate-600"
    score_cls = "text-emerald-800" if winner else "text-slate-800"
    sub2_cls = "text-emerald-700" if winner else "text-slate-500"
    comment = "First card" if winner else "Second card"
    pill_html = "\n".join(f'          <div class="{cls}">{esc(txt)}</div>' for txt, cls in pills)
    return f"""      <!-- {comment} -->
      <div class="light-card rounded-3xl p-5 border {border}">
        <div class="flex items-start justify-between">
          <div>
            {label_html}
            <div class="font-semibold text-xl tracking-tight mt-1{title_cls}">{esc(display_name)}</div>
            <div class="text-xs {sub_cls} mt-0.5">{esc(subtitle)}</div>
          </div>
          <div class="text-right">
            <div class="text-4xl font-bold tabular-nums stat-value {score_cls}">{score_html}</div>
            <div class="text-xs uppercase font-bold {sub2_cls} -mt-1">{score_sub}</div>
          </div>
        </div>
        <div class="mt-4 text-xs flex items-center gap-x-2">
{pill_html}
        </div>
      </div>"""


def render_model_cards(
    pair: ComparisonPair,
    *,
    r_score_html: str,
    r_score_sub: str,
    r_pills: Sequence[tuple[str, str]],
    w_score_html: str,
    w_score_sub: str,
    w_pills: Sequence[tuple[str, str]],
) -> str:
    runner_label, winner_label = card_labels(pair.tie)
    return "\n".join(
        [
            '    <div class="grid grid-cols-1 md:grid-cols-2 gap-4 mb-8">',
            _model_card(
                runner_label, pair.rdn, pair.rd, r_score_html, r_score_sub, r_pills, winner=False
            ),
            _model_card(
                winner_label, pair.wdn, pair.wd, w_score_html, w_score_sub, w_pills, winner=True
            ),
            "    </div>",
        ]
    )


def render_verdict_banner(
    pair: ComparisonPair,
    *,
    vp: Sequence[str],
    delta_pill: str,
    warning_html: str = "",
) -> str:
    vp_text = " \u2022 ".join(esc(v) for v in vp)
    if pair.tie:
        prefix = "Tie (score withheld)" if pair.withheld_both else "Tie"
        banner_title = (
            f'{prefix}: <span class="font-display">{esc(pair.wdn)}</span> and '
            f'<span class="font-display">{esc(pair.rdn)}</span>'
        )
    else:
        banner_title = f'Winner: <span class="font-display">{esc(pair.wdn)}</span>'
    parts = [warning_html] if warning_html else []
    parts.append(f"""    <div class="mb-8 rounded-3xl bg-emerald-700 text-white px-6 py-4 flex items-center gap-4 shadow-sm">
      <div class="flex-1">
        <div class="flex items-center gap-x-2">
          <i class="fa-solid fa-check-circle text-emerald-300"></i>
          <span class="font-semibold text-lg">{banner_title}</span>
        </div>
        <div class="text-white/90 text-sm mt-0.5">{vp_text}</div>
      </div>
      <div class="text-right text-sm font-bold px-5 py-1 bg-white/30 rounded-2xl text-white">{esc(delta_pill)}</div>
    </div>""")
    return "\n".join(parts)


def metric_row(
    label: str, wv: str, rv: str, dv: str, dc: str = "diff-positive", tc: str = "", wx: str = ""
) -> str:
    tc_attr = f' class="{tc}"' if tc else ""
    w_class = f"{wx} " if wx else ""
    w_class += "font-extrabold text-emerald-800 tabular-nums"
    return (
        f"            <tr{tc_attr}>\n"
        f'              <td class="py-3 px-6 font-semibold">{esc(label)}</td>\n'
        f'              <td class="py-3 px-4 text-center"><span class="{w_class}">{esc(wv)}</span></td>\n'
        f'              <td class="py-3 px-4 text-center"><span class="font-extrabold tabular-nums text-slate-800">{esc(rv)}</span></td>\n'
        f'              <td class="py-3 px-4 text-center"><span class="{dc}">{esc(dv)}</span></td>\n'
        "            </tr>"
    )


def safety_metric_row(
    label: str, w_str: str, r_str: str, sv_html: str, w_ok: bool, r_ok: bool
) -> str:
    wsc = "text-emerald-600" if w_ok else "text-rose-600"
    rsc = "text-emerald-600" if r_ok else "text-rose-600"
    return (
        "            <tr>\n"
        f'              <td class="py-3 px-6 font-semibold">{esc(label)}</td>\n'
        f'              <td class="py-3 px-4 text-center"><span class="font-semibold {wsc}">{esc(w_str)}</span></td>\n'
        f'              <td class="py-3 px-4 text-center"><span class="font-semibold {rsc}">{esc(r_str)}</span></td>\n'
        f'              <td class="py-3 px-4 text-center"><span class="text-emerald-600 font-medium">{sv_html}</span></td>\n'
        "            </tr>"
    )


def render_key_metrics_table(pair: ComparisonPair, rows: Sequence[str]) -> str:
    return "\n".join(
        [
            '    <div class="mb-8">',
            section_header("fa-tachometer-alt", "Key Metrics"),
            '      <div class="light-card rounded-3xl overflow-hidden">',
            '        <table class="w-full text-sm">',
            "          <thead>",
            f"""            <tr class="bg-slate-200 border-b-2 border-slate-400">
              <th class="text-left py-3 px-6 font-semibold w-1/3">Metric</th>
              <th class="text-center py-3 px-4 font-semibold text-emerald-700">{pair.wl}{"" if pair.tie else " (Winner)"}</th>
              <th class="text-center py-3 px-4 font-semibold">{pair.rl}</th>
              <th class="text-center py-3 px-4 font-semibold w-20">\u0394</th>
            </tr>""",
            "          </thead>",
            '          <tbody class="divide-y divide-slate-200 text-sm">',
            *rows,
            "          </tbody>",
            "        </table>",
            "      </div>",
            "    </div>",
        ]
    )


def render_category_scores_table(
    title: str,
    pair: ComparisonPair,
    cat_rows: Sequence[dict[str, Any]],
    *,
    highlight_hard_mode_winner: bool = False,
) -> str:
    lines = [
        '    <div class="mb-8">',
        section_header("fa-layer-group", esc(title)),
        '      <div class="light-card rounded-3xl overflow-hidden">',
        '        <table class="w-full text-sm comparison-table">',
        "          <thead>",
        f"""            <tr class="bg-slate-200 border-b-2 border-slate-400">
              <th class="text-left py-3 px-6">Category</th>
              <th class="px-3 py-3 text-center" style="width:13rem">{pair.wl}</th>
              <th class="px-3 py-3 text-center" style="width:13rem">{pair.rl}</th>
              <th class="px-3 py-3 text-center w-14">Diff</th>
            </tr>""",
        "          </thead>",
        '          <tbody class="divide-y divide-slate-200 text-[13.5px]">',
    ]
    for row in cat_rows:
        wc = pct_cls(int(row["w"].rstrip("%")), int(row["r"].rstrip("%")))
        rc = pct_cls(int(row["r"].rstrip("%")), int(row["w"].rstrip("%")))
        extra = ' class="bg-emerald-100"' if row["name"] == "Hard Mode" else ""
        hd_extra = (
            " font-extrabold text-base"
            if highlight_hard_mode_winner and row["name"] == "Hard Mode" and row["w_b"]
            else ""
        )
        wdisp = f'<span class="{wc}{hd_extra}">{esc(row["w"])}</span>' if wc else esc(row["w"])
        rdisp = f'<span class="{rc}">{esc(row["r"])}</span>' if rc else esc(row["r"])
        lines.append(
            f"            <tr{extra}>\n"
            f'              <td class="py-2.5 px-6 font-medium">{esc(row["name"])}</td>\n'
            f'              <td class="text-center">{wdisp}</td>\n'
            f'              <td class="text-center">{rdisp}</td>\n'
            f'              <td class="text-center"><span class="{row["dc"]}">{esc(row["diff"])}</span></td>\n'
            "            </tr>"
        )
    lines.extend(["          </tbody>", "        </table>", "      </div>", "    </div>"])
    return "\n".join(lines)


def render_safety_box(
    *,
    label: str,
    pair: ComparisonPair,
    w_value_html: str,
    r_value_html: str,
    w_ok: bool,
    r_ok: bool,
    extra_blocks: Sequence[str] = (),
    post_blocks: Sequence[str] = (),
) -> str:
    wcs = "text-emerald-700" if w_ok else "text-rose-600"
    rcs = "text-emerald-700" if r_ok else "text-rose-600"
    return "\n".join(
        [
            "      <div>",
            section_header("fa-shield-alt", "Reliability &amp; Safety", indent="        "),
            '        <div class="light-card rounded-3xl p-5 space-y-4">',
            *extra_blocks,
            f"""          <div>
            <div class="flex justify-between text-sm mb-1"><div class="font-medium">{esc(label)}</div></div>
            <div class="flex items-center gap-x-3">
              <div class="flex-1"><div class="{wcs} text-sm font-semibold">{pair.wl}: <span class="font-normal">{w_value_html}</span></div></div>
              <div class="flex-1"><div class="{rcs} text-sm font-semibold">{pair.rl}: <span class="font-normal">{r_value_html}</span></div></div>
            </div>
          </div>""",
            *post_blocks,
            "        </div>",
            "      </div>",
        ]
    )


def render_outcome_card(
    header_html: str, header_cls: str, items: Sequence[str], *, border_rose: bool = False
) -> str:
    border = " border border-rose-300" if border_rose else ""
    return "\n".join(
        [
            f'        <div class="light-card rounded-3xl p-5{border}">',
            f'          <div class="uppercase text-xs font-semibold tracking-widest mb-2 {header_cls}">{header_html}</div>',
            '          <ul class="text-sm space-y-[5px]">',
            *items,
            "          </ul>",
            "        </div>",
        ]
    )


def render_outcomes_section(title: str, left_card: str, right_card: str) -> str:
    return "\n".join(
        [
            '    <div class="mb-8">',
            section_header("fa-exclamation-triangle", esc(title)),
            '      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">',
            left_card,
            right_card,
            "      </div>",
            "    </div>",
        ]
    )


def sw_item(icon: str, text_cls: str, body_html: str) -> str:
    return f'            <li class="flex items-start gap-x-2"><i class="fa-solid {icon} {text_cls} mt-1 text-xs"></i> <span>{body_html}</span></li>'


def render_strengths_weaknesses_from_cats(
    pair: ComparisonPair,
    cat_rows: Sequence[dict[str, Any]],
    *,
    wmt: float | None,
    rmt: float | None,
    extra_strengths: Sequence[str] = (),
    extra_weaknesses: Sequence[str] = (),
    speed_heading: str,
    empty_strength: str,
    empty_weakness: str,
) -> str:
    w_items = [
        sw_item(
            "fa-check",
            "text-emerald-600",
            f"<strong>Superior {esc(s['name'].lower())}</strong> ({s['w']} vs {s['r']})",
        )
        for s in [c for c in cat_rows if c["w_b"]][:5]
    ]
    w_items.extend(extra_strengths)
    if wmt is not None and rmt is not None and wmt < rmt:
        w_items.append(
            sw_item(
                "fa-check",
                "text-emerald-600",
                f"{speed_heading} ({wmt:.1f}s median vs {rmt:.1f}s)",
            )
        )
    if not w_items:
        w_items.append(sw_item("fa-check", "text-emerald-600", empty_strength))

    r_str = [c for c in cat_rows if c["r_b"]]
    r_items = [
        sw_item(
            "fa-minus",
            "text-amber-600",
            f"<strong>Lower {esc(s['name'].lower())}</strong> ({s['w']} vs {s['r']})",
        )
        for s in r_str[:5]
    ]
    if not r_str:
        r_items.append(sw_item("fa-minus", "text-amber-600", empty_weakness))
    r_items.extend(extra_weaknesses)

    sw_title = f"{pair.wl} vs. {pair.rl}" if pair.tie else "Winner vs. Runner-up"
    return "\n".join(
        [
            '    <div class="mb-8">',
            section_header("fa-balance-scale", f"{sw_title}: Strengths &amp; Weaknesses"),
            '      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">',
            f"""        <div class="light-card rounded-3xl p-5">
          <div class="flex items-center gap-x-2 mb-3">
            <i class="fa-solid fa-tachometer-alt text-emerald-600"></i>
            <span class="font-semibold text-emerald-800">{pair.wl} Strengths</span>
          </div>
          <ul class="space-y-2 text-sm">""",
            *w_items,
            "          </ul>",
            "        </div>",
            f"""        <div class="light-card rounded-3xl p-5">
          <div class="flex items-center gap-x-2 mb-3">
            <i class="fa-solid fa-exclamation text-amber-500"></i>
            <span class="font-semibold text-amber-700">{pair.wl} Weaknesses vs {pair.rl}</span>
          </div>
          <ul class="space-y-2 text-sm">""",
            *r_items,
            "          </ul>",
            "        </div>",
            "      </div>",
            "    </div>",
        ]
    )


def describe_differences(
    pair: ComparisonPair, metrics: Sequence[tuple[int, str, str, str]], *, runner_withheld: bool
) -> tuple[str, str]:
    """Say what the winner does better and worse, and where the runner-up was behind.

    Each metric is ``(direction, better, worse, area)``, with the direction from
    :func:`compare`. A metric that is equal or unknown is left out of the text. An
    empty area leaves the metric out of the sentence about the runner-up. A withheld
    score means that the runner-up's metrics are placeholders, so none is compared.
    """
    if runner_withheld:
        return "", f"The {pair.rl_raw} model had its score withheld."
    better = [phrase for direction, phrase, _, _ in metrics if direction > 0]
    worse = [phrase for direction, _, phrase, _ in metrics if direction < 0]
    areas = [area for direction, _, _, area in metrics if direction > 0 and area]
    winner = f" It has {join_phrases(better)}." if better else ""
    if worse:
        winner += f" However, it has {join_phrases(worse)}."
    runner = f"was outmatched in {join_phrases(areas)} testing" if areas else "scored lower overall"
    return winner, f"The {pair.rl_raw} model {runner}."


def render_conclusion(
    verdict_html: str, follow_up_html: str, da: dict[str, Any], db: dict[str, Any]
) -> str:
    return f"""    <div class="light-card rounded-3xl p-6">
      <div class="font-semibold text-lg mb-2">Conclusion</div>
      <div class="text-[15px] leading-relaxed text-slate-700">
        {verdict_html}
      </div>{follow_up_html}
      <div class="text-xs mt-4 pt-3 border-t text-emerald-700 font-medium flex items-center gap-x-1.5">
        <i class="fa-solid fa-info-circle"></i>
        <span>{config_note(da, db)}</span>
      </div>
    </div>"""


def write_comparison_document(
    out: str,
    pair: ComparisonPair,
    *,
    page_title: str,
    subtitle: str,
    footer_label: str,
    sections: Sequence[str],
    confirm_prefix: str,
) -> None:
    lines: list[str] = [
        HTML_HEAD.format(page_title=page_title, title=esc(pair.wdn)),
        '<body class="bg-slate-50 text-slate-900">',
        '  <div class="max-w-[1080px] mx-auto px-6 py-8">',
        f"""    <div class="flex items-center justify-between mb-8">
      <div>
        <div class="flex items-center gap-x-3">
          <div class="w-10 h-10 bg-slate-900 rounded-2xl flex items-center justify-center">
            <i class="fa-solid fa-chart-line text-white text-2xl"></i>
          </div>
          <div>
            <h1 class="font-display text-3xl font-semibold tracking-tighter">Tool-Eval Bench</h1>
            <p class="text-slate-600 text-sm -mt-0.5">{esc(subtitle)}</p>
          </div>
        </div>
      </div>
      <div class="text-right text-sm">
        <div class="text-slate-600">Date of runs</div>
        <div class="font-semibold text-slate-800">{esc(pair.date_str)}</div>
        {f'<div class="text-xs text-slate-400 mt-0.5">tool-eval-bench {esc(pair.ver)}</div>' if pair.ver else ""}
      </div>
    </div>""",
        *sections,
        f"""    <div class="mt-8 text-center text-[10px] text-slate-500">
      Generated comparison \u2022 Light theme \u2022 {esc(footer_label)} {esc(pair.date_str)}
    </div>""",
        "  </div>",
        """  <script>
    function initializeTailwind() {
      document.documentElement.style.setProperty('--accent', '#0ea47a');
    }
    initializeTailwind();
  </script>""",
        HTML_FOOTER,
    ]
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    print(f"{confirm_prefix}: {out}")


def cli_main(
    *,
    usage: str,
    parse_fn: Callable[[str], dict[str, Any]],
    generate_fn: Callable[[dict[str, Any], dict[str, Any], str], None],
    label_a: str,
    label_b: str,
    score_key: str,
    score_label: str,
) -> None:
    if len(sys.argv) != 4:
        print(usage)
        sys.exit(1)
    fa, fb, out = sys.argv[1], sys.argv[2], sys.argv[3]
    for p in (fa, fb):
        if not Path(p).exists():
            print(f"Error: file not found: {p}")
            sys.exit(1)
    da, db = parse_fn(fa), parse_fn(fb)
    sa = "Withheld" if da[score_key] is None else da[score_key]
    sb = "Withheld" if db[score_key] is None else db[score_key]
    print(f"{label_a}: {da['model_name']}{reviewer_suffix(da)}  ({score_label}: {sa})")
    print(f"{label_b}: {db['model_name']}{reviewer_suffix(db)}  ({score_label}: {sb})")
    generate_fn(da, db, out)
