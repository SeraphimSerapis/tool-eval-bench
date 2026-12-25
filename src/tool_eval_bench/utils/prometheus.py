"""Single-pass Prometheus text exposition and label parser."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from tool_eval_bench.utils.json_repair import ScanState

PrometheusSample = tuple[dict[str, str], float]
PrometheusMetrics = dict[str, list[PrometheusSample]]

# Disjoint character classes inside the quoted value avoid exponential
# backtracking on unclosed quotes, while the lookbehind and possessive
# quantifier on the name prevent quadratic backtracking on long runs without '='.
_LABEL_PATTERN = re.compile(r'(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*+)="((?:[^"\\]|\\.)*)"')
_METRIC_NAME_RE = re.compile(r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)")
_VALUE_TAIL_RE = re.compile(
    r"^[ \t]+(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:[ \t]+.*)?$"
)


# One pass over escapes, so an escaped backslash followed by ``n`` stays a
# backslash and an ``n`` rather than turning into a newline.
_LABEL_ESCAPE = re.compile(r"\\(.)", re.DOTALL)


def _unescape_label(match: re.Match[str]) -> str:
    return "\n" if match.group(1) == "n" else match.group(1)


def parse_labels(raw_labels: str | None) -> dict[str, str]:
    """Parse quoted Prometheus labels without exponential backtracking."""
    if not raw_labels:
        return {}
    return {
        name: _LABEL_ESCAPE.sub(_unescape_label, value)
        for name, value in _LABEL_PATTERN.findall(raw_labels)
    }


def _split_metric_line(line: str) -> tuple[str, str | None, str] | None:
    """Split a non-comment Prometheus sample line into ``(name, raw_labels, rest)``."""
    name_match = _METRIC_NAME_RE.match(line)
    if name_match is None:
        return None
    name = name_match.group("name")
    pos = name_match.end()
    n = len(line)
    if pos >= n:
        return None
    if line[pos] != "{":
        return name, None, line[pos:]

    # Scan label block linearly while respecting quoted escapes so '}' inside a
    # label value does not prematurely terminate the block.
    idx = pos + 1
    state = ScanState.OUTSIDE
    while idx < n:
        ch = line[idx]
        if state is ScanState.ESCAPED:
            state = ScanState.IN_STRING
        elif state is ScanState.IN_STRING:
            if ch == "\\":
                state = ScanState.ESCAPED
            elif ch == '"':
                state = ScanState.OUTSIDE
        elif ch == '"':
            state = ScanState.IN_STRING
        elif ch == "}":
            return name, line[pos + 1 : idx], line[idx + 1 :]
        idx += 1
    return None


def parse_prometheus_metrics(text: str) -> PrometheusMetrics:
    """Parse Prometheus text exposition format in one linear pass.

    Returns ``{metric_name: [(labels, value), ...]}`` skipping comment lines,
    malformed lines, and non-finite (``NaN`` / ``Inf``) values.
    """
    parsed: PrometheusMetrics = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line[0] == "#":
            continue
        split = _split_metric_line(line)
        if split is None:
            continue
        name, raw_labels, rest = split
        value_match = _VALUE_TAIL_RE.match(rest)
        if value_match is None:
            continue
        try:
            val = float(value_match.group("value"))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        labels = parse_labels(raw_labels)
        parsed.setdefault(name, []).append((labels, val))
    return parsed


def metric_series(metrics: PrometheusMetrics | str, metric_name: str) -> list[PrometheusSample]:
    """Return all ``(labels, value)`` samples for *metric_name*."""
    parsed = parse_prometheus_metrics(metrics) if isinstance(metrics, str) else metrics
    return parsed.get(metric_name, [])


def first_metric_value(metrics: PrometheusMetrics | str, metric_name: str) -> float | None:
    """Return the first finite sample value for *metric_name*, or None."""
    series = metric_series(metrics, metric_name)
    return series[0][1] if series else None


def sum_metric_values(metrics: PrometheusMetrics | str, names: Iterable[str]) -> float | None:
    """Sum all finite sample values matching any name in *names*, or None when absent."""
    parsed = parse_prometheus_metrics(metrics) if isinstance(metrics, str) else metrics
    total = 0.0
    found = False
    for name in names:
        samples = parsed.get(name)
        if samples:
            found = True
            total += sum(val for _, val in samples)
    return total if found else None
