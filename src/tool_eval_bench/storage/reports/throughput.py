"""Standalone throughput report for runs that skip the tool-call scenarios."""

from __future__ import annotations

from typing import Any

from tool_eval_bench.domain.markdown import code_cell
from tool_eval_bench.domain.redaction import redact_url, redact_urls
from tool_eval_bench.storage.reports._common import append_benchy_throughput_rows
from tool_eval_bench.storage.reports.mode import ModeReport


def throughput_report(
    model: str,
    throughput_samples: list[Any],
    *,
    label: str | None,
    backend: str | None,
    server: str | None,
    served_model: str | None,
    model_root: str | None,
) -> ModeReport:
    """Build the throughput-only report content.

    ``model`` is the display name in the title; ``served_model`` is the model
    ID sent to the API.  A ``None`` fact is left out of the header.  ``server``
    is redacted here, so no caller can put credentials in the report.
    """
    header: list[str] = []
    if backend is not None:
        header.append(f"- **Backend**: {backend}")
    if server is not None:
        header.append(f"- **Server**: {redact_url(server)}")
    if served_model is not None:
        header.append(f"- **Model (API)**: `{served_model}`")
    if model_root and model_root != served_model:
        header.append(f"- **Model (Root)**: `{model_root}`")
    md: list[str] = []
    ok_samples = [s for s in throughput_samples if not getattr(s, "error", None)]
    if ok_samples:
        md.extend(["## Results", ""])
        md.append("| Test | pp t/s | tg t/s | TTFT (ms) | Total (ms) | Tokens |")
        md.append("|---|---:|---:|---:|---:|---:|")
        append_benchy_throughput_rows(md, ok_samples)
    else:
        md.extend(["## Results", "", "No successful measurements recorded.", ""])

    err_samples = [s for s in throughput_samples if getattr(s, "error", None)]
    if err_samples:
        md.extend(["", "## Errors", ""])
        for s in err_samples:
            md.append(f"- {code_cell(redact_urls(str(s.error)))}")
        md.append("")

    return ModeReport(
        title="Throughput Benchmark",
        display_name=model,
        mode="throughput-only",
        label=label,
        header=tuple(header),
        body=tuple(md),
    )
