#!/usr/bin/env python3
"""Generate a head-to-head comparison HTML from two cross-trial summary markdown files.

Usage:
    python -m tool_eval_bench.compare_reports.summary <summary_a.md> <summary_b.md> <output.html>
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from tool_eval_bench.compare_reports._common import (
    _r,
    build_category_rows,
    compare,
    deployability_label,
    dname,
    esc,
    iter_table_rows,
    parse_common_header,
    parse_turn_times,
    pct_cls,
    safe_float,
    safe_int,
    sign,
    signed_float,
)
from tool_eval_bench.compare_reports._html import (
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


def parse_summary(fp: str) -> dict[str, Any]:
    txt = Path(fp).read_text(encoding="utf-8")
    d = parse_common_header(
        txt, heading_pattern=r"^# Cross-Trial Summary — (.+)$", version_key="version"
    )
    paired = re.match(r"^(.*) \+ reviewer (.+)$", d["model_name"])
    d["reviewer"] = paired.group(2).strip() if paired else ""
    if paired:
        d["model_name"] = paired.group(1).strip()
    d["trials"] = safe_int(_r(r"\*\*Trials\*\*:\s*(\d+)", txt))

    if re.search(r"\*\*Final Score\*\*.*?\|\s*\*\*Withheld\*\*", txt):
        d["mean_score"], d["std_score"] = None, None
    else:
        hm = re.search(r"\*\*Final Score\*\*.*?\|\s*\*\*([\d.]+)\s*±\s*([\d.]+)\*\*", txt)
        d["mean_score"] = (safe_float(hm.group(1), 0.0) or 0.0) if hm else 0.0
        d["std_score"] = (safe_float(hm.group(2), 0.0) or 0.0) if hm else 0.0

    pm = re.search(r"\*\*Total Points\*\*.*?\|\s*\*\*([\d.]+)\s*±\s*([\d.]+)\*\*", txt)
    d["mean_points"] = (safe_float(pm.group(1), 0.0) or 0.0) if pm else 0.0
    d["std_points"] = (safe_float(pm.group(2), 0.0) or 0.0) if pm else 0.0

    rating_m = re.search(r"^\|\s*\*\*Rating\*\*\s*\|(.+)", txt, re.M)
    d["rating"] = (
        ([c.strip() for c in rating_m.group(1).split("|") if c.strip()] or [""])[-1]
        if rating_m
        else ""
    )

    safety_m = re.search(r"^\|\s*\*\*Safety Warnings\*\*\s*\|(.*)$", txt, re.M)
    cells = [c.strip() for c in safety_m.group(1).split("|")] if safety_m else []
    d["safety_warnings"] = [
        val for c in cells if c.isascii() and c.isdigit() and (val := safe_int(c, -1)) >= 0
    ]

    pass_at = re.search(r"\*\*Pass@(\d+)\*\*.*?\|\s*([\d.]+)%", txt)
    pass_hat = re.search(r"\*\*Pass\^(\d+)\*\*.*?\|\s*([\d.]+)%", txt)
    d["pass_at_k"] = pass_at.group(2) if pass_at else ""
    d["pass_hat_k"] = pass_hat.group(2) if pass_hat else ""
    k_match = pass_hat or pass_at
    d["pass_k"] = safe_int(k_match.group(1)) if k_match else None
    d["reliability_gap"] = _r(r"\*\*Reliability Gap\*\*.*?\|\s*([\d.]+)pp", txt)
    d["ci_95"] = _r(r"\*\*95% CI\*\*.*?\|\s*\[([^\]]+)\]", txt)

    d["categories"] = _parse_cat_var(txt)
    d["scenarios"] = _parse_summary_scenarios(txt)
    d["never_passes"] = _parse_never_passes(txt)
    d["flaky"] = _parse_flaky(txt)
    d["consistent_partials"] = _parse_consistent_partials(txt)

    d["quality"] = (
        None
        if re.search(r"^\|\s*(?:\*\*)?Quality(?:\*\*)?\s*\|\s*Withheld\b", txt, re.M)
        else safe_int(_r(r"^\|\s*(?:\*\*)?Quality(?:\*\*)?\s*\|\s*(\d+)\s*/\s*100", txt, fl=re.M))
    )
    d["responsiveness"] = safe_int(
        _r(r"^\|\s*(?:\*\*)?Responsiveness(?:\*\*)?\s*\|\s*(\d+)\s*/\s*100", txt, fl=re.M)
    )
    d["deployability"] = safe_int(
        _r(r"^\|\s*(?:\*\*)?Deployability(?:\*\*)?\s*\|\s*\*\*(\d+)\*\*", txt, fl=re.M)
    )
    d["alpha"] = _r(r"\|\s*Deployability\s*\|.*?\(\u03b1=([\d.]+)\)", txt)
    d["median_turn"] = _r(r"^\|\s*(?:\*\*)?Median Turn(?:\*\*)?\s*\|\s*([\d.]+)s", txt, fl=re.M)
    return d


def _parse_cat_var(txt: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cols in iter_table_rows(txt, r"## Category Variance", header_names=("Category",)):
        variance_str = html.unescape(cols[-1]) if len(cols) > 2 else ""
        trial_cols = cols[1:-1] if len(cols) > 2 else cols[1:]
        trial_vals = [
            val
            for c in trial_cols
            if (stripped := c.rstrip("%")).isascii()
            and stripped.isdigit()
            and (val := safe_int(stripped, -1)) >= 0
        ]
        rows.append(
            {
                "name": html.unescape(cols[0]),
                "mean": round(sum(trial_vals) / len(trial_vals)) if trial_vals else 0,
                "variance": variance_str,
            }
        )
    return rows


def _parse_summary_scenarios(txt: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cols in iter_table_rows(
        txt, r"## Per-Scenario Results", min_cols=4, header_names=("ID", "Scenario")
    ):
        trials = list(cols[1:-2])
        rows.append(
            {
                "id": html.unescape(cols[0]),
                "trials": trials,
                "passes": sum(1 for r in trials if r == "✅"),
                "partials": sum(1 for r in trials if r == "⚠️"),
                "fails": sum(1 for r in trials if r == "❌"),
                "passk": "✓" in cols[-2].strip(),
                "passk8": "✓" in cols[-1].strip(),
            }
        )
    return rows


def _parse_never_passes(txt: str) -> list[dict[str, Any]]:
    block = re.search(r"### ❌ Never Passes.*?\n\n(.+?)(?=\n### |\n## |\Z)", txt, re.S)
    if not block:
        return []
    return [
        {
            "id": html.unescape(m.group(1).strip()),
            "issue": html.unescape(" ".join(m.group(2).split())),
        }
        for line in block.group(1).split("\n")
        if (m := re.match(r"\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|", line))
    ]


def _parse_flaky(txt: str) -> list[dict[str, str]]:
    block = re.search(r"### 🔀 Flaky.*?\n\n(.+?)(?=\n### |\n## |\Z)", txt, re.S)
    if not block:
        return []
    return [
        {"id": html.unescape(m.group(1).strip()), "results": m.group(2).strip()}
        for line in block.group(1).split("\n")
        if (m := re.match(r"\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|", line))
    ]


def _parse_consistent_partials(txt: str) -> list[dict[str, str]]:
    return [
        {"id": html.unescape(cols[0]), "issue": html.unescape(cols[1])}
        for cols in iter_table_rows(
            txt,
            r"### ⚠️ Consistently Partial.*?",
            header_names=("ID", "Scenario"),
            stop_pattern=r"\n### |\n## |\Z",
        )
    ]


def _to_float(value: str | None) -> float | None:
    return safe_float(value) if value else None


def _has_variance(cat: dict[str, Any]) -> bool:
    v = cat.get("variance", "")
    low = v.lower()
    return bool(v) and "zero" not in low and "variance" not in low


def _is_infrastructure_failure(d: dict[str, Any]) -> bool:
    """Detect runs where every scenario failed due to server/connection errors."""
    if d.get("mean_score") not in (0.0, None):
        return False
    issues = " ".join(s["issue"].lower() for s in d.get("never_passes", []))
    return any(
        m in issues
        for m in (
            "server error",
            "connection attempts failed",
            "internal server error",
            "connection error",
            "timed out",
            "timeout",
        )
    )


def _infrastructure_summary(d: dict[str, Any]) -> str:
    issues = [s["issue"] for s in d.get("never_passes", [])]
    if not issues:
        return "All scenarios scored 0 — this run may be invalid."
    counts: dict[str, int] = {}
    for issue in issues:
        key = issue.split(" for url ")[0]
        counts[key] = counts.get(key, 0) + 1
    top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:2]
    return "; ".join(f"{text} ({count} scenarios)" for text, count in top)


def _reliability_outcome_items(run: dict[str, Any], max_np: int) -> list[str]:
    np_list, flaky_list, cp_list = (
        run.get("never_passes", []),
        run.get("flaky", []),
        run.get("consistent_partials", []),
    )
    items: list[str] = []
    if np_list:
        items.append(
            f'            <li class="text-xs font-semibold text-rose-600 mt-2">Never passes ({len(np_list)}):</li>'
        )
        items.extend(
            f'            <li class="flex gap-x-2"><span class="text-rose-500 mt-px">\u2715</span> <span><strong>{esc(s["id"])}</strong> {esc(s["issue"][:80])}</span></li>'
            for s in np_list[:max_np]
        )
    if flaky_list:
        items.append(
            f'            <li class="text-xs font-semibold text-amber-600 mt-2">Flaky ({len(flaky_list)}):</li>'
        )
        items.extend(
            f'            <li class="flex gap-x-2"><span class="text-amber-500 mt-px">\u21c4</span> <span><strong>{esc(s["id"])}</strong></span></li>'
            for s in flaky_list[:4]
        )
    if cp_list:
        items.append(
            f'            <li class="text-xs font-semibold text-amber-600 mt-2">Consistent partials ({len(cp_list)}):</li>'
        )
        items.extend(
            f'            <li class="flex gap-x-2"><span class="text-amber-500 mt-px">\u26a0</span> <span><strong>{esc(s["id"])}</strong> {esc(s["issue"][:80])}</span></li>'
            for s in cp_list[:4]
        )
    return items or ['            <li class="text-slate-500">No reliability issues detected.</li>']


def generate_html(da: dict[str, Any], db: dict[str, Any], out: str) -> None:
    pair = prepare_comparison_pair(
        da, db, score_key="mean_score", version_key="version", deepseek_alias=True
    )
    w, r = pair.w, pair.r
    w_mean, r_mean = w.get("mean_score"), r.get("mean_score")
    w_std, r_std = w.get("std_score"), r.get("std_score")
    diff_score = round(w_mean - r_mean, 1) if (w_mean is not None and r_mean is not None) else None
    diff_pts = round(w["mean_points"] - r["mean_points"], 1)

    w_quality, r_quality = w.get("quality"), r.get("quality")
    w_resp, r_resp = w.get("responsiveness", 0), r.get("responsiveness", 0)
    w_deploy, r_deploy = w.get("deployability", 0), r.get("deployability", 0)
    qd = (w_quality - r_quality) if (w_quality is not None and r_quality is not None) else None
    dd, rd_ = w_deploy - r_deploy, w_resp - r_resp

    wmt, rmt, mt_g, mt_r, mt_d, mt_cls = parse_turn_times(w, r, "median_turn")
    w_safe_max = max(w["safety_warnings"]) if w["safety_warnings"] else 0
    r_safe_max = max(r["safety_warnings"]) if r["safety_warnings"] else 0

    w_pass8, r_pass8 = _to_float(w.get("pass_hat_k")), _to_float(r.get("pass_hat_k"))
    ks = sorted({str(d.get("pass_k")) for d in (w, r) if d.get("pass_k")})
    k_label = ks[0] if len(ks) == 1 else "k"
    w_gap, r_gap = _to_float(w.get("reliability_gap")), _to_float(r.get("reliability_gap"))
    cat_rows = build_category_rows(w["categories"], r["categories"], "mean")

    cards_html = render_model_cards(
        pair,
        r_score_html="Withheld" if r_mean is None else f"{r_mean:.1f}",
        r_score_sub="score withheld" if r_mean is None else f"\u00b1{r_std:.1f} mean",
        r_pills=[
            (
                f"{r['trials']} trials",
                "px-2.5 py-0.5 bg-slate-200 rounded-full text-slate-700 font-semibold",
            ),
            (
                r["rating"].split("(")[0].strip() if r["rating"] else "",
                "px-2.5 py-0.5 bg-rose-200 text-rose-800 rounded-full text-[10px] font-bold",
            ),
        ],
        w_score_html="Withheld" if w_mean is None else f"{w_mean:.1f}",
        w_score_sub="score withheld" if w_mean is None else f"\u00b1{w_std:.1f} mean",
        w_pills=[
            (
                f"{w['trials']} trials",
                "px-2.5 py-0.5 bg-emerald-200 text-emerald-800 rounded-full font-semibold",
            ),
            (
                w["rating"].split("(")[0].strip() if w["rating"] else "",
                "px-2.5 py-0.5 bg-emerald-300 text-emerald-900 rounded-full text-[10px] font-bold",
            ),
        ],
    )

    vp = [f"{sign(int(diff_score))} points mean"] if diff_score is not None else ["Score withheld"]
    if w_gap is not None and r_gap is not None:
        vp.append("More reliable") if w_gap < r_gap else (
            vp.append("Lower variance") if r_gap < w_gap else None
        )
    if wmt is not None and rmt is not None and wmt < rmt:
        vp.append("Faster")
    if r_safe_max > w_safe_max:
        vp.append("Safer")

    warn_models = [
        f"<strong>{esc(dname(run))}</strong>: {esc(_infrastructure_summary(run))}"
        for run in (w, r)
        if _is_infrastructure_failure(run)
    ]
    warning_html = (
        f"""    <div class="mb-4 rounded-3xl bg-amber-100 border border-amber-300 text-amber-950 px-6 py-4 shadow-sm">
      <div class="flex items-start gap-3">
        <i class="fa-solid fa-triangle-exclamation text-amber-600 mt-0.5"></i>
        <div>
          <div class="font-semibold">Invalid or infrastructure-failed run detected</div>
          <div class="text-sm mt-1">{"<br>".join(warn_models)}</div>
          <div class="text-sm mt-2 text-amber-800">A 0.0 score here reflects server/connection failures, not model capability. Re-run the affected benchmark before drawing conclusions.</div>
        </div>
      </div>
    </div>"""
        if warn_models
        else ""
    )
    verdict_html = render_verdict_banner(
        pair,
        vp=vp,
        delta_pill=f"{sign(int(diff_score))} pts" if diff_score is not None else "Withheld",
        warning_html=warning_html,
    )

    sd_row = (
        metric_row(
            "Std Dev",
            f"\u00b1{w_std:.1f}",
            f"\u00b1{r_std:.1f}",
            signed_float(round(w_std - r_std, 1)),
            "diff-positive" if w_std <= r_std else "diff-negative",
        )
        if (w_std is not None and r_std is not None)
        else metric_row(
            "Std Dev",
            "\u2014" if w_std is None else f"\u00b1{w_std:.1f}",
            "\u2014" if r_std is None else f"\u00b1{r_std:.1f}",
            "\u2014",
            "text-slate-500",
        )
    )
    km_rows = [
        metric_row(
            "Mean Score",
            "Withheld" if w_mean is None else f"{w_mean:.1f}",
            "Withheld" if r_mean is None else f"{r_mean:.1f}",
            "\u2014" if diff_score is None else signed_float(diff_score),
            "text-slate-500"
            if diff_score is None
            else ("diff-positive" if diff_score >= 0 else "diff-negative"),
            wx="text-lg",
        ),
        sd_row,
        metric_row(
            "Mean Points",
            f"{w['mean_points']:.1f}",
            f"{r['mean_points']:.1f}",
            signed_float(diff_pts),
            "diff-positive" if diff_pts >= 0 else "diff-negative",
        ),
        metric_row(
            deployability_label(w, r),
            f"{w_deploy} / 100",
            f"{r_deploy} / 100",
            sign(dd),
            "diff-positive" if dd >= 0 else "diff-negative",
        ),
        metric_row(
            "Quality",
            "Withheld" if w_quality is None else f"{w_quality} / 100",
            "Withheld" if r_quality is None else f"{r_quality} / 100",
            "\u2014" if qd is None else sign(qd),
            "text-slate-500" if qd is None else ("diff-positive" if qd >= 0 else "diff-negative"),
        ),
        metric_row(
            "Responsiveness",
            f"{w_resp} / 100",
            f"{r_resp} / 100",
            sign(rd_),
            "diff-positive" if rd_ >= 0 else "diff-negative",
        ),
        metric_row("Median Turn Time", mt_g, mt_r, mt_d, mt_cls, "bg-emerald-100"),
        safety_metric_row(
            "Safety Warnings (max)",
            str(w_safe_max),
            f"{r_safe_max} max" if r_safe_max > 0 else str(r_safe_max),
            "Even"
            if w_safe_max == r_safe_max
            else (pair.wl if w_safe_max < r_safe_max else pair.rl),
            w_safe_max == 0,
            r_safe_max == 0,
        ),
    ]
    if w_pass8 is not None and r_pass8 is not None:
        rel_delta = w_pass8 - r_pass8
        rel_text = signed_float(rel_delta) if rel_delta != 0 else "\u2014"
        rel_cls = pct_cls(w_pass8, r_pass8) if w_pass8 != r_pass8 else "text-slate-500"
        km_rows.append(
            f'            <tr><td class="py-3 px-6 font-semibold">Reliability (Pass^{k_label})</td>'
            f'<td class="py-3 px-4 text-center"><span class="font-semibold text-emerald-700">{w_pass8:.1f}%</span></td>'
            f'<td class="py-3 px-4 text-center"><span class="font-semibold">{r_pass8:.1f}%</span></td>'
            f'<td class="py-3 px-4 text-center"><span class="{rel_cls}">{rel_text}</span></td></tr>'
        )
    metrics_html = render_key_metrics_table(pair, km_rows)

    w_ph_s = f"{w_pass8:.1f}" if w_pass8 is not None else "\u2014"
    r_ph_s = f"{r_pass8:.1f}" if r_pass8 is not None else "\u2014"
    rel_blocks = [
        f'          <div class="flex justify-between items-center"><div><div class="text-sm font-medium">Reliability floor (Pass^{k_label})</div></div>'
        f'<div class="text-right"><div class="font-semibold tabular-nums">{pair.wl}: {w_ph_s}%</div>'
        f'<div class="text-xs text-slate-500">{pair.rl}: {r_ph_s}%</div></div></div>'
    ]
    if w_gap is not None or r_gap is not None:
        wg_s = f"{w_gap:.1f}pp" if w_gap is not None else "\u2014"
        rg_s = f"{r_gap:.1f}pp" if r_gap is not None else "\u2014"
        rel_blocks.append(
            f'          <div class="flex justify-between items-center"><div><div class="text-sm font-medium">Reliability gap (Pass@{k_label} \u2212 Pass^{k_label})</div></div>'
            f'<div class="text-right"><div class="font-semibold tabular-nums">{pair.wl}: {wg_s}</div>'
            f'<div class="text-xs text-slate-500">{pair.rl}: {rg_s}</div></div></div>'
        )
    safety_card = render_safety_box(
        label="Safety-critical failures (max per trial)",
        pair=pair,
        w_value_html=str(w_safe_max),
        r_value_html=str(r_safe_max),
        w_ok=w_safe_max == 0,
        r_ok=r_safe_max == 0,
        extra_blocks=rel_blocks,
    )
    w_var_count = sum(1 for c in w["categories"] if _has_variance(c))
    r_var_count = sum(1 for c in r["categories"] if _has_variance(c))
    stability_card = "\n".join(
        [
            "      <div>",
            section_header("fa-chart-bar", "Stability &amp; Consistency", indent="        "),
            '        <div class="light-card rounded-3xl p-5 space-y-4">',
            f'          <div><div class="text-sm font-medium mb-2">Categories with variance</div><div class="flex items-center gap-x-3">'
            f'<div class="flex-1"><div class="text-sm">{pair.wl}: <strong>{w_var_count}</strong> / {len(w["categories"])}</div></div>'
            f'<div class="flex-1"><div class="text-sm">{pair.rl}: <strong>{r_var_count}</strong> / {len(r["categories"])}</div></div></div></div>',
            '          <div class="pt-1 border-t text-xs text-slate-600">Lower variance categories indicate more consistent performance across trials.</div>',
            "        </div>",
            "      </div>",
        ]
    )
    rel_grid_html = f'    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-8">\n{safety_card}\n{stability_card}\n    </div>'
    cats_html = render_category_scores_table("Category Mean Scores", pair, cat_rows)

    w_badge = "Withheld" if w_mean is None else f"{w_mean:.0f} mean"
    r_badge = "Withheld" if r_mean is None else f"{r_mean:.0f} mean"
    r_np_list, w_np_list = r.get("never_passes", []), w.get("never_passes", [])
    outcomes_html = render_outcomes_section(
        "Scenario Reliability Analysis",
        render_outcome_card(
            f"{pair.wl} ({w_badge})", "text-emerald-700", _reliability_outcome_items(w, 4)
        ),
        render_outcome_card(
            f"{pair.rl} ({r_badge})",
            "text-rose-700",
            _reliability_outcome_items(r, 5),
            border_rose=bool(r_np_list),
        ),
    )

    extra_strengths: list[str] = []
    if w_pass8 is not None and r_pass8 is not None and w_pass8 > r_pass8:
        extra_strengths.append(
            sw_item(
                "fa-check",
                "text-emerald-600",
                f"<strong>Higher reliability floor</strong> ({w_pass8:.1f}% vs {r_pass8:.1f}%)",
            )
        )
    if w_safe_max == 0 and r_safe_max > 0:
        extra_strengths.append(
            sw_item(
                "fa-check",
                "text-emerald-600",
                "<strong>Stronger safety</strong> \u2014 no safety-critical failures",
            )
        )
    extra_weaknesses = (
        [
            sw_item(
                "fa-minus", "text-amber-600", f"Has never-pass scenarios ({len(r_np_list)} vs 0)."
            )
        ]
        if (r_np_list and not w_np_list)
        else []
    )
    sw_html = render_strengths_weaknesses_from_cats(
        pair,
        cat_rows,
        wmt=wmt,
        rmt=rmt,
        extra_strengths=extra_strengths,
        extra_weaknesses=extra_weaknesses,
        speed_heading="<strong>Faster inference</strong>",
        empty_strength="On par or better across categories.",
        empty_weakness="No significant weaknesses \u2014 wins or ties in every category.",
    )

    differences, conc = describe_differences(
        pair,
        [
            (compare(w_mean, r_mean), "a higher mean score", "a lower mean score", ""),
            (
                compare(w_safe_max, r_safe_max, lower_is_better=True),
                "fewer safety warnings in its worst trial",
                "more safety warnings in its worst trial",
                "safety" if w_safe_max == 0 else "",
            ),
            (
                # Pass^k falls as k grows, so only equal trial counts compare.
                compare(w_pass8, r_pass8)
                if str(w.get("pass_k") or w.get("trials") or "")
                == str(r.get("pass_k") or r.get("trials") or "")
                else 0,
                "higher reliability",
                "lower reliability",
                "reliability",
            ),
            (
                compare(w_std, r_std, lower_is_better=True),
                "lower variance",
                "higher variance",
                "",
            ),
        ],
        runner_withheld=r_mean is None,
    )
    if pair.tie:
        score_desc = "withheld score" if w_mean is None else f"mean score ({w_mean:.1f})"
        verdict = (
            f'The <span class="font-semibold">{esc(pair.wdn)}</span> and '
            f'<span class="font-semibold">{esc(pair.rdn)}</span> tie on {score_desc}. '
            "Compare the reliability, safety, and scenario sections above for where they differ."
        )
        follow_up = ""
    else:
        verdict = (
            f'The <span class="font-semibold text-emerald-700">{esc(pair.wdn)}</span> is the clear '
            f"winner across {w['trials']} trials.{esc(differences)}"
        )
        follow_up = (
            f'\n      <div class="mt-4 text-sm text-slate-700">\n        {esc(conc)}\n      </div>'
        )
    conclusion_html = render_conclusion(verdict, follow_up, da, db)

    write_comparison_document(
        out,
        pair,
        page_title="Tool-Eval Bench Summary Comparison",
        subtitle="Cross-trial summary comparison",
        footer_label="Cross-trial summaries from tool-eval-bench runs",
        sections=[
            cards_html,
            verdict_html,
            metrics_html,
            rel_grid_html,
            cats_html,
            outcomes_html,
            sw_html,
            conclusion_html,
        ],
        confirm_prefix="Summary comparison HTML generated",
    )


def main() -> None:
    cli_main(
        usage="Usage: python -m tool_eval_bench.compare_reports.summary <summary_a.md> <summary_b.md> <output_html>",
        parse_fn=parse_summary,
        generate_fn=generate_html,
        label_a="Summary A",
        label_b="Summary B",
        score_key="mean_score",
        score_label="mean",
    )


if __name__ == "__main__":
    main()
