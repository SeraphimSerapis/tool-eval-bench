"""Formatting and parsing helpers shared by the comparison report generators.

Both generators render the same kinds of cell: a percentage, a signed delta, an
escaped label.  These live here so the two reports cannot drift apart on how a
header field or a number is parsed or displayed.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Sequence
from typing import Any


def safe_int(value: Any, default: int = 0) -> int:
    """Parse an integer from report text, returning *default* on malformed or huge digits."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else default
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(text)
    except (ValueError, OverflowError):
        return default


def safe_float(value: Any, default: float | None = None) -> float | None:
    """Parse a finite float from report text, returning *default* when invalid or non-finite."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (ValueError, TypeError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def _r(pat: str, txt: str, group: int = 1, fl: int = 0) -> str:
    m = re.search(pat, txt, fl)
    return m.group(group).strip() if m else ""


def _unwrap_code_span(text: str) -> str:
    m = re.fullmatch(r"(`+)(.*)\1", text, re.S)
    if not m:
        return text.strip("`")
    inner = m.group(2)
    return (
        inner[1:-1] if len(inner) >= 2 and inner.startswith(" ") and inner.endswith(" ") else inner
    )


def _tv(field: str, txt: str, strip_bt: bool = False) -> str:
    """Read the value cell of a two-column ``| Field | value |`` table row."""
    m = re.search(
        rf"(?:^|\|)[ \t]*(?:\*\*)?{re.escape(field)}(?:\*\*)?[ \t]*\|[ \t]*((?:\\\||[^|\n])*?)[ \t]*(?:\||$)",
        txt,
        re.M,
    )
    if not m:
        return ""
    v = html.unescape(m.group(1).strip().replace("\\|", "|"))
    return _unwrap_code_span(v) if strip_bt else v


def iter_table_rows(
    txt: str,
    heading: str,
    *,
    min_cols: int = 2,
    header_names: tuple[str, ...] = (),
    stop_pattern: str = r"\n## |\Z",
) -> list[list[str]]:
    """Extract stripped pipe-table cell lists beneath ``heading``."""
    block = re.search(rf"{heading}\n\n(.+?)(?={stop_pattern})", txt, re.S)
    if not block:
        return []
    rows: list[list[str]] = []
    for line in block.group(1).strip().split("\n"):
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cols = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cols) < min_cols or not cols[0] or cols[0].startswith("-"):
            continue
        if cols[0] in header_names or all(set(c) <= {":", "-"} for c in cols if c):
            continue
        rows.append(cols)
    return rows


def parse_common_header(txt: str, *, heading_pattern: str, version_key: str) -> dict[str, Any]:
    """Parse title, run metadata, and Run Context table fields shared across reports."""
    date = _r(r"\*\*Date\*\*:\s*`(.+?)`", txt)
    return {
        "model_name": _r(heading_pattern, txt, fl=re.M) or "Unknown",
        "run_id": _r(r"\*\*Run ID\*\*:\s*`(.+?)`", txt),
        "date": date,
        "date_short": date[:10] if date else "",
        version_key: _r(r"\*\*tool-eval-bench\*\*:\s*`(.+?)`", txt),
        "backend": _tv("Backend", txt),
        "model_api": _tv("Model (API)", txt, strip_bt=True),
        "model_root": _tv("Model (Root)", txt, strip_bt=True),
        "quantization": _tv("Quantization", txt),
        "temperature": _tv("Temperature", txt),
        "thinking": _tv("Thinking", txt),
    }


# A GGUF type such as Q4_K_M, Q4_0_4_8, IQ4_XS or TQ1_0, in lower case. An unknown
# suffix, as in Q4_K_XL2, is no match, rather than a match of the part before it.
_GGUF_TYPE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"t?q\d_[01](?:_\d_\d)?(?!_\d)"
    r"|q\d_k(?:_(?:xl|[sml])|(?!_[a-z]))"
    r"|iq\d_(?:xxs|xs|nl|[sm])(?!_\d)"
    r")(?![a-z0-9])"
)


def short_label(
    name: str,
    api: str,
    *,
    quantization: str = "",
    deepseek_alias: bool = False,
    strip_gguf: bool = False,
) -> tuple[str, str]:
    """Return ``(short_display_label, description)`` for a benchmarked model."""
    combined = f"{name} {api}".lower()
    if "nvfp4" in combined or ("nvidia" in combined and "fp4" in combined):
        return "NVFP4", "NVIDIA FP4 optimized (vLLM)"
    if "gguf" in combined:
        gguf_type = _GGUF_TYPE.search(combined)
        quant = gguf_type.group().upper() if gguf_type else quantization
        # Reports also record formats, such as plain "GGUF", which have no digit.
        if re.search(r"\d", quant):
            return f"GGUF {quant}", f"{quant} GGUF quantization"
    if deepseek_alias and "deepseek" in combined:
        return name.replace("deepseek-ai/", "").replace(
            "deepseek-v4-flash-dspark", "DeepSeek V4"
        ), name
    short = api.split("/")[-1] if api else name
    if strip_gguf:
        if short.endswith(".gguf"):
            return short.removesuffix(".gguf"), "GGUF quantized"
        return short, short
    return short, name


def date_range_and_version(
    da: dict[str, Any], db: dict[str, Any], version_key: str
) -> tuple[str, str]:
    """Format the shared date range and tool-eval-bench version string."""
    dates = sorted({d["date_short"] for d in (da, db) if d.get("date_short")})
    date_str = dates[0] if len(dates) == 1 else (f"{dates[0]} \u2014 {dates[-1]}" if dates else "")
    vs = sorted({d[version_key] for d in (da, db) if d.get(version_key)})
    return date_str, " / ".join(vs) if len(vs) > 1 else (vs[0] if vs else "")


def parse_turn_times(
    w: dict[str, Any], r: dict[str, Any], key: str
) -> tuple[float | None, float | None, str, str, str, str]:
    """Parse median turn time fields and format their table cells."""
    w_raw, r_raw = w.get(key) or "", r.get(key) or ""
    wmt = safe_float(w_raw) if w_raw else None
    rmt = safe_float(r_raw) if r_raw else None
    mt_g, mt_r, mt_d, mt_cls = turn_time_display(wmt, rmt, w_raw, r_raw)
    return wmt, rmt, mt_g, mt_r, mt_d, mt_cls


NOT_RUN = "\u2014"


def build_category_rows(
    w_cats: list[dict[str, Any]], r_cats: list[dict[str, Any]], value_key: str
) -> list[dict[str, Any]]:
    """Build normalized category comparison rows keyed on ``value_key``.

    A category that only one report contains was not run by the other model. It is
    shown as not run, and neither side is better: a missing result is not a 0%.
    """
    w_by_name = {c["name"]: c for c in w_cats}
    r_by_name = {c["name"]: c for c in r_cats}
    rows: list[dict[str, Any]] = []
    for name in dict.fromkeys([*w_by_name, *r_by_name]):
        wc, rc = w_by_name.get(name), r_by_name.get(name)
        wp = (safe_float(wc.get(value_key), 0.0) or 0.0) if wc is not None else None
        rp = (safe_float(rc.get(value_key), 0.0) or 0.0) if rc is not None else None
        if wp is None or rp is None:
            rows.append(
                {
                    "name": name,
                    "w": NOT_RUN if wp is None else f"{int(wp)}%",
                    "r": NOT_RUN if rp is None else f"{int(rp)}%",
                    "w_b": False,
                    "r_b": False,
                    "diff": NOT_RUN,
                    "dc": "text-slate-500",
                }
            )
            continue
        dv, dc = diff_display(wp, rp)
        rows.append(
            {
                "name": name,
                "w": f"{int(wp)}%",
                "r": f"{int(rp)}%",
                "w_b": wp > rp,
                "r_b": wp < rp,
                "diff": dv,
                "dc": dc,
            }
        )
    return rows


_COMPARED_SETTINGS = ("backend", "temperature", "thinking")


def config_note(da: dict[str, Any], db: dict[str, Any]) -> str:
    """Describe whether two runs used the same settings, as HTML-safe text."""
    differences, shared = [], []
    for key in _COMPARED_SETTINGS:
        a, b = da.get(key) or "", db.get(key) or ""
        if a != b:
            differences.append(
                f"{key} {esc(a or '?')} ({esc(dname(da))}) vs {esc(b or '?')} ({esc(dname(db))})"
            )
        elif a:
            shared.append(f"{key} {esc(a)}")
    if differences:
        return "The runs used different settings: " + "; ".join(differences) + "."
    if not shared:
        return "Neither report records the backend, temperature, or thinking setting."
    return "Both runs used the same " + ", ".join(shared) + "."


def deployability_label(da: dict[str, Any], db: dict[str, Any]) -> str:
    a, b = da.get("alpha") or "", db.get("alpha") or ""
    if a and a == b:
        return f"Deployability (\u03b1={a})"
    return f"Deployability (\u03b1={a} vs {b})" if (a and b) else "Deployability"


def card_labels(tie: bool) -> tuple[str, str]:
    if tie:
        tied = '<div class="model-label text-slate-600 tracking-widest">TIED</div>'
        return tied, tied
    runner = '<div class="model-label text-rose-700 tracking-widest">RUNNER-UP</div>'
    winner = (
        '<div class="flex items-center gap-x-2">\n'
        '              <span class="model-label text-emerald-700 tracking-widest">WINNER</span>\n'
        '              <span class="winner-badge"><i class="fa-solid fa-trophy mr-1"></i> BEST</span>\n'
        "            </div>"
    )
    return runner, winner


def reviewer_suffix(d: dict[str, Any], *, short: bool = False) -> str:
    reviewer = d.get("reviewer") or ""
    if not reviewer:
        return ""
    name = reviewer.rsplit("/", 1)[-1].split(":", 1)[0] if short else reviewer
    return f" + reviewer {name or reviewer}"


def dname(d: dict[str, Any]) -> str:
    return f"{d['model_api'] or d['model_name']}{reviewer_suffix(d)}"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def sign(v: int) -> str:
    return f"{'+' if v >= 0 else ''}{v}"


def signed_float(v: float) -> str:
    """Format a 1-decimal signed float without ``+-`` or ``-0.0``."""
    return f"{0.0 if v == 0 else v:+.1f}"


def compare(w: float | None, r: float | None, *, lower_is_better: bool = False) -> int:
    """Return 1 if the winner did better, -1 if it did worse, 0 if equal or unknown."""
    if w is None or r is None or not math.isfinite(w) or not math.isfinite(r) or w == r:
        return 0
    return 1 if (w < r) == lower_is_better else -1


def join_phrases(phrases: Sequence[str]) -> str:
    """Join phrases as prose: ``a``, ``a and b``, ``a, b, and c``."""
    if len(phrases) < 3:
        return " and ".join(phrases)
    return f"{', '.join(phrases[:-1])}, and {phrases[-1]}"


def pct_cls(w: float, r: float) -> str:
    return "font-semibold text-emerald-700" if w > r else ("text-rose-600" if w < r else "")


def diff_display(wp: float, rp: float) -> tuple[str, str]:
    if not (math.isfinite(wp) and math.isfinite(rp)):
        return "\u2014", "text-slate-500"
    dv = round(wp - rp)
    if dv > 0:
        return f"+{dv}", "diff-positive"
    if dv < 0:
        return f"{dv}", "diff-negative"
    return "\u2014", "text-slate-500"


def turn_time_display(
    wmt: float | None, rmt: float | None, winner_raw: Any, runner_raw: Any
) -> tuple[str, str, str, str]:
    if wmt is not None and rmt is not None:
        delta = wmt - rmt
        return (
            f"{wmt:.1f}s",
            f"{rmt:.1f}s",
            f"{delta:+.1f}s",
            "diff-positive" if delta <= 0 else "diff-negative",
        )
    return winner_raw or "\u2014", runner_raw or "\u2014", "\u2014", "text-slate-500"
