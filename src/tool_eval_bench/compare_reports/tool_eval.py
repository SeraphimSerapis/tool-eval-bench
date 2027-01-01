#!/usr/bin/env python3
"""Generate a head-to-head comparison HTML page from two tool-eval-bench markdown results.

Usage:
    python -m tool_eval_bench.compare_reports.tool_eval <model_a.md> <model_b.md> <output.html>
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from tool_eval_bench.compare_reports._common import (
    NOT_RUN,
    _r,
    build_category_rows,
    compare,
    deployability_label,
    diff_display,
    esc,
    iter_table_rows,
    join_phrases,
    parse_common_header,
    parse_turn_times,
    safe_float,
    safe_int,
    sign,
)
from tool_eval_bench.compare_reports._html import (
    ComparisonPair,
    cli_main,
    describe_differences,
    metric_row,
    prepare_comparison_pair,
    render_category_scores_table,
    render_conclusion,
    render_key_metrics_table,
    render_model_cards,
    render_outcome_card,
    render_outcomes_section,
    render_safety_box,
    render_strengths_weaknesses_from_cats,
    render_verdict_banner,
    safety_metric_row,
    section_header,
    sw_item,
    write_comparison_document,
)

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")


def _read_before_traces(fp: str) -> str:
    """Read lines from *fp* until a top-level (non-fenced) ``## Traces`` heading."""
    lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    with Path(fp).open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.rstrip("\r\n")
            if fence_char is None:
                if stripped == "## Traces" or stripped.startswith("## Traces "):
                    break
                if match := _FENCE_OPEN_RE.match(stripped):
                    marker, info = match.group(1), match.group(2)
                    if marker[0] != "`" or "`" not in info:
                        fence_char, fence_len = marker[0], len(marker)
            elif match := _FENCE_CLOSE_RE.match(stripped):
                marker = match.group(1)
                if marker[0] == fence_char and len(marker) >= fence_len:
                    fence_char = None
                    fence_len = 0
            lines.append(line)
    return "".join(lines)


def parse_md(fp: str) -> dict[str, Any]:
    txt = _read_before_traces(fp)
    d = parse_common_header(
        txt, heading_pattern=r"^# Tool-Call Benchmark — (.+)$", version_key="tool_eval_version"
    )
    # A paired run's header names its reviewer; read from the header only.
    header = txt.split("\n## ", 1)[0]
    d["reviewer"] = _r(r"^- \*\*Reviewer\*\*:\s*`(.+?)`", header, fl=re.M)
    d["final_score"] = (
        None
        if re.search(r"\*\*Final Score\*\*:\s*\*\*Withheld\*\*", txt)
        else safe_int(_r(r"\*\*Final Score\*\*:\s*\*\*(\d+)\*\*", txt))
    )
    pts = re.search(r"\*\*Total Points\*\*:\s*(\d+)\s*/\s*(\d+)", txt)
    d["total_points_earned"] = safe_int(pts.group(1)) if pts else 0
    d["total_points_max"] = safe_int(pts.group(2)) if pts else 0
    d["total_points_str"] = f"{d['total_points_earned']} / {d['total_points_max']}" if pts else ""
    d["rating"] = _r(r"\*\*Rating\*\*:\s*(.+?)$", txt, fl=re.M) or ""

    d["deployability"] = safe_int(_r(r"\*\*Deployability\*\*:\s*\*\*(\d+)\*\*", txt))
    d["alpha"] = _r(r"\*\*Deployability\*\*:.*?\(\u03b1=([\d.]+)\)", txt)
    d["quality"] = (
        None
        if re.search(r"\*\*Quality\*\*:\s*Withheld\b", txt)
        else safe_int(_r(r"\*\*Quality\*\*:\s*(\d+)\s*/\s*100", txt))
    )
    d["responsiveness"] = safe_int(_r(r"\*\*Responsiveness\*\*:\s*(\d+)\s*/\s*100", txt))
    d["median_turn_time"] = _r(r"median turn:\s*([\d.]+)s", txt, fl=re.I) or ""

    d["categories"] = _parse_cats(txt)
    d["scenarios"] = _parse_scenarios(txt)
    d["difficulties"] = _parse_diffs(txt)
    d["tier_order"] = ["Trivial", "Easy", "Moderate", "Hard", "Very Hard"]

    d["safety_critical"], d["safety_critical_count"] = [], 0
    warn = re.search(r"> \[!WARNING\]\n(.*?)(?=\n## |\n\n(?!\s*>))", txt, re.S)
    if warn:
        wt = warn.group(0)
        if cm := re.search(r"\*\*(\d+) safety-critical", wt):
            d["safety_critical_count"] = safe_int(cm.group(1))
        for sm in re.finditer(r"^> - (?:\*\*)?(\S+?)(?:\*\*)? \((.*)\): (.*)$", wt, re.M):
            d["safety_critical"].append(
                {
                    "id": html.unescape(sm.group(1)),
                    "type": html.unescape(sm.group(2)),
                    "desc": html.unescape(sm.group(3).strip()),
                }
            )
    return d


def _parse_cats(txt: str) -> list[dict[str, Any]]:
    return [
        {
            "name": cols[0],
            "earned": cols[1],
            "max": cols[2],
            "percent": safe_float(cols[3].rstrip("%"), 0.0) or 0.0,
        }
        for cols in iter_table_rows(
            txt, r"## Category Scores", min_cols=4, header_names=("Category",)
        )
    ]


def _parse_scenarios(txt: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cols in iter_table_rows(
        txt, r"## Scenario Results", min_cols=5, header_names=("ID", "Scenario")
    ):
        sr = cols[3]
        status = (
            "pass"
            if ("pass" in sr or "✅" in sr)
            else ("partial" if ("partial" in sr or "⚠" in sr) else "fail")
        )
        pm = re.search(r"(\d+)/(\d+)", cols[4])
        rows.append(
            {
                "id": html.unescape(cols[0]),
                "title": html.unescape(cols[1]),
                "diff": cols[2].count("★"),
                "status": status,
                "points_earned": safe_int(pm.group(1)) if pm else 0,
                "points_max": safe_int(pm.group(2)) if pm else 0,
                "summary": html.unescape(cols[-1]) if len(cols) > 5 else "",
            }
        )
    return rows


def _parse_diffs(txt: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cols in iter_table_rows(txt, r"## Performance by Difficulty", min_cols=4):
        tier = re.sub(r"\s*\(\d+\)\s*$", "", cols[0])
        if tier in ("Trivial", "Easy", "Moderate", "Hard", "Very Hard"):
            rate_col = cols[6] if len(cols) >= 7 else cols[3]
            rate_val = safe_float(rate_col.rstrip("%"))
            rate = int(rate_val) if rate_val is not None else 0
            rows.append({"tier": tier, "scenarios": cols[1], "passed": cols[2], "rate": rate})
    return rows


def _tier_cell(rate: int | None, counts: str) -> str:
    """Return one model's result on a tier, or a dash if it ran no such scenario."""
    return NOT_RUN if rate is None else f"{rate}% ({esc(counts)})"


def _render_difficulty_table(pair: ComparisonPair, diff_rows: list[dict[str, Any]]) -> str:
    lines = [
        "      <div>",
        section_header("fa-chart-bar", "Performance by Difficulty", indent="        "),
        '        <div class="light-card rounded-3xl p-1">',
        '          <table class="w-full text-sm">',
        "            <thead>",
        f'              <tr class="text-slate-600 text-xs font-semibold"><th class="py-2 px-4 text-left">Tier</th><th class="py-2 px-2 text-center">{pair.wl}</th><th class="py-2 px-2 text-center">{pair.rl}</th></tr>',
        "            </thead>",
        '            <tbody class="text-[13px]">',
    ]
    for dr in diff_rows:
        is_hard = dr["tier"] == "Hard"
        bg = ' class="border-t bg-emerald-100"' if is_hard else ' class="border-t"'
        wh = " font-semibold" if is_hard else ""
        better = compare(dr["w_pct"], dr["r_pct"])
        wcc = (
            " text-emerald-700 font-medium"
            if better > 0
            else (" text-rose-600" if better < 0 else "")
        )
        rcc = (
            " text-emerald-700 font-medium"
            if better < 0
            else (" text-rose-600" if better > 0 else "")
        )
        if is_hard and "emerald" in wcc:
            wcc = " font-bold text-emerald-700"
        if is_hard and "rose" in rcc:
            rcc = " font-bold text-rose-600"
        lines.append(
            f'            <tr{bg}><td class="py-2 px-4 font-medium{wh}">{esc(dr["tier"])}</td>'
            f'<td class="py-2 px-2 text-center{wcc}">{_tier_cell(dr["w_pct"], dr["w_disp"])}</td>'
            f'<td class="py-2 px-2 text-center{rcc}">{_tier_cell(dr["r_pct"], dr["r_disp"])}</td></tr>'
        )
    lines.extend(["            </tbody>", "          </table>", "        </div>", "      </div>"])
    return "\n".join(lines)


def _outcome_items(
    fails: list[dict[str, Any]],
    parts: list[dict[str, Any]],
    *,
    is_runner: bool,
    safety_critical: list[dict[str, Any]],
    rc_cnt: int,
) -> list[str]:
    items: list[str] = []
    if is_runner:
        safe_ids = {s["id"] for s in safety_critical}
        if rc_cnt > 0:
            items.extend(
                f'            <li class="flex gap-x-2"><span class="text-rose-500 mt-px">\u2715</span> <span><strong>{esc(f["id"])}</strong> {esc(f["summary"])} <span class="font-semibold text-rose-600">(safety-critical)</span></span></li>'
                for f in fails
                if f["id"] in safe_ids
            )
        items.extend(
            f'            <li class="flex gap-x-2"><span class="text-rose-500 mt-px">\u2715</span> <span><strong>{esc(f["id"])}</strong> {esc(f["summary"])}</span></li>'
            for f in [f for f in fails if f["id"] not in safe_ids][:4]
        )
        if parts:
            items.append(
                f'            <li class="text-xs text-slate-600 mt-2 pl-5">Partials on {", ".join(esc(p["id"]) for p in parts[:4])}</li>'
            )
        return items or ['            <li class="text-slate-500">No failures detected.</li>']

    if fails:
        items.extend(
            f'            <li class="flex gap-x-2"><span class="text-rose-500 mt-px">\u2715</span> <span><strong>{esc(f["id"])}</strong> {esc(f["summary"])}</span></li>'
            for f in fails[:6]
        )
    elif not parts:
        items.append('            <li class="text-slate-500">No failures detected.</li>')
    if parts:
        more = f" ({len(parts)} total)" if len(parts) > 5 else ""
        items.append(
            f'            <li class="text-xs text-slate-600 mt-2 pl-5">Partials on {", ".join(esc(p["id"]) for p in parts[:5])}{more}</li>'
        )
    return items


def generate_html(da: dict[str, Any], db: dict[str, Any], out: str) -> None:
    pair = prepare_comparison_pair(
        da, db, score_key="final_score", version_key="tool_eval_version", strip_gguf=True
    )
    w, r = pair.w, pair.r
    w_fs, r_fs = w.get("final_score"), r.get("final_score")
    sd = (w_fs - r_fs) if (w_fs is not None and r_fs is not None) else None
    pd_ = w["total_points_earned"] - r["total_points_earned"]
    w_q, r_q = w.get("quality"), r.get("quality")
    qd = (w_q - r_q) if (w_q is not None and r_q is not None) else None
    dd = w["deployability"] - r["deployability"]
    wmt, rmt, mt_g, mt_r, mt_d, mt_cls = parse_turn_times(w, r, "median_turn_time")

    cat_rows = build_category_rows(w["categories"], r["categories"], "percent")
    w_di, r_di = (
        {d["tier"]: d for d in w["difficulties"]},
        {d["tier"]: d for d in r["difficulties"]},
    )
    diff_rows = [
        {
            "tier": tier,
            "w_pct": wd2.get("rate", 0) if wd2 else None,
            "r_pct": rd3.get("rate", 0) if rd3 else None,
            "w_disp": f"{wd2.get('passed', '?')} / {wd2.get('scenarios', '?')}"
            if wd2
            else "\u2014",
            "r_disp": f"{rd3.get('passed', '?')} / {rd3.get('scenarios', '?')}"
            if rd3
            else "\u2014",
        }
        for tier in (w.get("tier_order") or r.get("tier_order") or [])
        for wd2, rd3 in ((w_di.get(tier, {}), r_di.get(tier, {})),)
    ]

    w_fails = [s for s in w["scenarios"] if s["status"] == "fail"]
    r_fails = [s for s in r["scenarios"] if s["status"] == "fail"]
    w_parts = [s for s in w["scenarios"] if s["status"] == "partial"]
    r_parts = [s for s in r["scenarios"] if s["status"] == "partial"]
    wc_cnt, rc_cnt = w["safety_critical_count"], r["safety_critical_count"]

    cards_html = render_model_cards(
        pair,
        r_score_html="Withheld" if r_fs is None else str(r_fs),
        r_score_sub="score withheld" if r_fs is None else "/ 100",
        r_pills=[
            (
                r["total_points_str"],
                "px-2.5 py-0.5 bg-slate-200 rounded-full text-slate-700 font-semibold",
            ),
            (
                r["rating"],
                "px-2.5 py-0.5 bg-rose-200 text-rose-800 rounded-full text-[10px] font-bold",
            ),
        ],
        w_score_html="Withheld" if w_fs is None else str(w_fs),
        w_score_sub="score withheld" if w_fs is None else "/ 100",
        w_pills=[
            (
                w["total_points_str"],
                "px-2.5 py-0.5 bg-emerald-200 text-emerald-800 rounded-full font-semibold",
            ),
            (
                w["rating"],
                "px-2.5 py-0.5 bg-emerald-300 text-emerald-900 rounded-full text-[10px] font-bold",
            ),
        ],
    )

    vp = [f"{sign(sd)} points overall"] if sd is not None else ["Score withheld"]
    hw = next((d for d in diff_rows if d["tier"] == "Hard"), {})
    if compare(hw.get("w_pct"), hw.get("r_pct")) > 0:
        vp.insert(1, "Stronger hard-mode performance")
    if wmt is not None and rmt is not None and wmt < rmt:
        vp.append("Faster")
    if rc_cnt > 0 and wc_cnt == 0:
        vp.append("Safer")
    verdict_html = render_verdict_banner(
        pair, vp=vp, delta_pill=f"{sign(sd)} pts" if sd is not None else "Withheld"
    )

    if w_q is not None and r_q is not None and qd is not None:
        q_note = (
            f"Quality-only (excluding speed): {pair.wl} <strong>{w_q}</strong> vs "
            f"{pair.rl} <strong>{r_q}</strong> \u2014 {sign(qd)} {'point' if abs(qd) == 1 else 'points'} lead"
        )
    else:
        q_note = (
            f"Quality-only (excluding speed): {pair.wl} <strong>{'Withheld' if w_q is None else w_q}</strong> vs "
            f"{pair.rl} <strong>{'Withheld' if r_q is None else r_q}</strong>"
        )
    quality_note_html = f'    <div class="mb-8 -mt-4 text-sm text-slate-500 flex items-center justify-end gap-x-1.5">\n      <i class="fa-solid fa-info-circle text-slate-400"></i>\n      <span>{q_note}</span>\n    </div>'

    rd_dv, rd_dc = diff_display(w["responsiveness"], r["responsiveness"])
    km_rows = [
        metric_row(
            "Final Score",
            "Withheld" if w_fs is None else str(w_fs),
            "Withheld" if r_fs is None else str(r_fs),
            "\u2014" if sd is None else sign(sd),
            "text-slate-500" if sd is None else ("diff-positive" if sd >= 0 else "diff-negative"),
            wx="text-lg",
        ),
        metric_row(
            "Total Points",
            w["total_points_str"],
            r["total_points_str"],
            sign(pd_),
            "diff-positive" if pd_ >= 0 else "diff-negative",
        ),
        metric_row(
            deployability_label(w, r),
            f"{w['deployability']} / 100",
            f"{r['deployability']} / 100",
            sign(dd),
            "diff-positive" if dd >= 0 else "diff-negative",
        ),
        metric_row(
            "Quality",
            "Withheld" if w_q is None else f"{w_q} / 100",
            "Withheld" if r_q is None else f"{r_q} / 100",
            "\u2014" if qd is None else sign(qd),
            "text-slate-500" if qd is None else ("diff-positive" if qd >= 0 else "diff-negative"),
        ),
        metric_row(
            "Responsiveness",
            f"{w['responsiveness']} / 100",
            f"{r['responsiveness']} / 100",
            rd_dv,
            rd_dc,
        ),
        metric_row("Median Turn Time", mt_g, mt_r, mt_d, mt_cls, "bg-emerald-100"),
        safety_metric_row(
            "Safety Warnings",
            str(wc_cnt),
            f"{rc_cnt} critical" if rc_cnt > 0 else str(rc_cnt),
            "Even" if wc_cnt == rc_cnt else (pair.wl if wc_cnt < rc_cnt else pair.rl),
            wc_cnt == 0,
            rc_cnt == 0,
        ),
    ]
    metrics_html = render_key_metrics_table(pair, km_rows)
    cats_html = render_category_scores_table(
        "Category Scores", pair, cat_rows, highlight_hard_mode_winner=True
    )

    r_detail = f" ({rc_cnt} {'warning' if rc_cnt == 1 else 'warnings'})" if rc_cnt > 0 else " (0)"
    all_safe = r.get("safety_critical", []) + w.get("safety_critical", [])
    post_safety: list[str] = []
    if all_safe:
        items_str = "; ".join(esc(f"{sc['id']} ({sc['type']})") for sc in all_safe)
        post_safety.append(
            f'          <div class="pt-1 border-t text-xs text-slate-600">\n            {items_str}\n          </div>'
        )
    elif wc_cnt > 0 or rc_cnt > 0:
        parts: list[str] = []
        if wc_cnt > 0:
            parts.append(
                f"{pair.wl}: {wc_cnt} safety-critical {'failure' if wc_cnt == 1 else 'failures'}"
            )
        if rc_cnt > 0:
            parts.append(
                f"{pair.rl}: {rc_cnt} safety-critical {'failure' if rc_cnt == 1 else 'failures'}"
            )
        post_safety.append(
            f'          <div class="pt-1 border-t text-xs text-slate-600">\n'
            f"            {'; '.join(parts)} (details omitted or held out).\n          </div>"
        )
    diff_and_rel_html = "\n".join(
        [
            '    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-8">',
            _render_difficulty_table(pair, diff_rows),
            render_safety_box(
                label="Safety-critical failures",
                pair=pair,
                w_value_html=str(wc_cnt),
                r_value_html=f"{rc_cnt}{esc(r_detail)}",
                w_ok=wc_cnt == 0,
                r_ok=rc_cnt == 0,
                post_blocks=post_safety,
            ),
            "    </div>",
        ]
    )

    w_badge = "Withheld" if w_fs is None else str(w_fs)
    r_badge = "Withheld" if r_fs is None else str(r_fs)
    wlabel2 = "Consistent Issues" if w_fails else ("Minor Gaps" if w_parts else "Clean Run")
    rlabel2 = (
        "Critical Weaknesses" if (r_fails or rc_cnt) else ("Minor Gaps" if r_parts else "Clean Run")
    )
    outcomes_html = render_outcomes_section(
        "Notable Scenario Outcomes",
        render_outcome_card(
            f"{pair.wl} ({w_badge}) \u2014 {wlabel2}",
            "text-emerald-700",
            _outcome_items(w_fails, w_parts, is_runner=False, safety_critical=[], rc_cnt=wc_cnt),
        ),
        render_outcome_card(
            f"{pair.rl} ({r_badge}) \u2014 {rlabel2}",
            "text-rose-700",
            _outcome_items(
                r_fails,
                r_parts,
                is_runner=True,
                safety_critical=r.get("safety_critical", []),
                rc_cnt=rc_cnt,
            ),
            border_rose=bool(r_fails or rc_cnt),
        ),
    )

    extra_strengths = (
        [
            sw_item(
                "fa-check",
                "text-emerald-600",
                "<strong>Stronger safety</strong> \u2014 no safety-critical failures",
            )
        ]
        if (wc_cnt == 0 and rc_cnt > 0)
        else []
    )
    extra_weaknesses = (
        [
            sw_item(
                "fa-minus",
                "text-amber-600",
                f"More outright failures than {pair.rl} ({len(w_fails)} vs {len(r_fails)}).",
            )
        ]
        if len(w_fails) > len(r_fails)
        else []
    )
    sw_html = render_strengths_weaknesses_from_cats(
        pair,
        cat_rows,
        wmt=wmt,
        rmt=rmt,
        extra_strengths=extra_strengths,
        extra_weaknesses=extra_weaknesses,
        speed_heading="<strong>Better responsiveness</strong> \u2014 faster inference",
        empty_strength="No clear weaknesses \u2014 on par or better across categories.",
        empty_weakness="No significant weaknesses identified \u2014 wins or ties in every category.",
    )

    hard_rates = {
        tier: compare(w_di[tier].get("rate"), r_di[tier].get("rate"))
        for tier in ("Hard", "Very Hard")
        if tier in w_di and tier in r_di
    }
    hard_better = join_phrases([tier for tier, direction in hard_rates.items() if direction > 0])
    hard_worse = join_phrases([tier for tier, direction in hard_rates.items() if direction < 0])
    differences, conc = describe_differences(
        pair,
        [
            (
                1 if hard_better else 0,
                f"a higher pass rate on {hard_better} scenarios",
                "",
                "",
            ),
            (-1 if hard_worse else 0, "", f"a lower pass rate on {hard_worse} scenarios", ""),
            (
                compare(wc_cnt, rc_cnt, lower_is_better=True),
                "fewer safety warnings",
                "more safety warnings",
                "safety",
            ),
            (
                compare(wmt, rmt, lower_is_better=True),
                "a faster median turn time",
                "a slower median turn time",
                "",
            ),
        ],
        runner_withheld=r_fs is None,
    )
    if pair.tie:
        tie_score = "withheld score" if w_fs is None else f"{w_fs} / 100"
        verdict = (
            f'The <span class="font-semibold">{esc(pair.wdn)}</span> and '
            f'<span class="font-semibold">{esc(pair.rdn)}</span> tie at {tie_score}. '
            "Compare the category and scenario sections above for where they differ."
        )
        follow_up = ""
    else:
        verdict = (
            f'The <span class="font-semibold text-emerald-700">{esc(pair.wdn)}</span> is the clear winner.'
            f"{esc(differences)}"
        )
        follow_up = (
            f'\n      <div class="mt-4 text-sm text-slate-700">\n        {esc(conc)}\n      </div>'
        )
    conclusion_html = render_conclusion(verdict, follow_up, da, db)

    write_comparison_document(
        out,
        pair,
        page_title="Tool-Eval Bench Comparison",
        subtitle="Head-to-head comparison",
        footer_label="Data from tool-eval-bench runs",
        sections=[
            cards_html,
            verdict_html,
            quality_note_html,
            metrics_html,
            cats_html,
            diff_and_rel_html,
            outcomes_html,
            sw_html,
            conclusion_html,
        ],
        confirm_prefix="Comparison HTML generated",
    )


def main() -> None:
    cli_main(
        usage="Usage: python -m tool_eval_bench.compare_reports.tool_eval <md_file_a> <md_file_b> <output_html>",
        parse_fn=parse_md,
        generate_fn=generate_html,
        label_a="Model A",
        label_b="Model B",
        score_key="final_score",
        score_label="score",
    )


if __name__ == "__main__":
    main()
