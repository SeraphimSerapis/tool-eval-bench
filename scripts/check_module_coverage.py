#!/usr/bin/env python3
"""Fail when coverage of a critical user-facing module drops below its floor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODULE_FLOORS = {
    "src/tool_eval_bench/api.py": 92.0,
    "src/tool_eval_bench/application/card_data.py": 95.0,
    "src/tool_eval_bench/cli/arg_validation.py": 75.0,
    "src/tool_eval_bench/cli/card.py": 90.0,
    "src/tool_eval_bench/cli/compare_report.py": 80.0,
    "src/tool_eval_bench/cli/dispatch.py": 70.0,
    "src/tool_eval_bench/cli/parser.py": 75.0,
    "src/tool_eval_bench/cli/perf_mode.py": 75.0,
    "src/tool_eval_bench/cli/plugin_accuracy.py": 80.0,
    "src/tool_eval_bench/cli/plugin_decision.py": 80.0,
    "src/tool_eval_bench/cli/plugin_needle.py": 80.0,
    "src/tool_eval_bench/cli/plugin_runners.py": 80.0,
    "src/tool_eval_bench/cli/plugin_toolscale.py": 80.0,
    "src/tool_eval_bench/cli/pressure.py": 75.0,
    "src/tool_eval_bench/cli/probe.py": 80.0,
    "src/tool_eval_bench/cli/resume_mode.py": 75.0,
    "src/tool_eval_bench/cli/scored_runners.py": 75.0,
    "src/tool_eval_bench/cli/server.py": 80.0,
    "src/tool_eval_bench/cli/session_setup.py": 75.0,
    "src/tool_eval_bench/cli/spec_live_dashboard.py": 80.0,
    "src/tool_eval_bench/cli/spec_live_display.py": 80.0,
    "src/tool_eval_bench/compare_reports/summary.py": 75.0,
    "src/tool_eval_bench/compare_reports/tool_eval.py": 80.0,
    "src/tool_eval_bench/plugins/hf_utils.py": 85.0,
    "src/tool_eval_bench/runner/speculative.py": 90.0,
    "src/tool_eval_bench/runner/throughput.py": 80.0,
    "src/tool_eval_bench/schema.py": 95.0,
    "src/tool_eval_bench/web/app.py": 80.0,
    "src/tool_eval_bench/web/launcher.py": 80.0,
    "src/tool_eval_bench/web/live.py": 80.0,
    "src/tool_eval_bench/web/sanitize.py": 80.0,
    "src/tool_eval_bench/web/security.py": 90.0,
}

# Weighted line+branch coverage floors per package prefix, calibrated ~2.2-3.2 pp
# below measured coverage so regressions fail without noisy false alarms.
LAYER_FLOORS = {
    "src/tool_eval_bench/adapters/": 91.5,
    "src/tool_eval_bench/application/": 94.0,
    "src/tool_eval_bench/cli/": 92.0,
    "src/tool_eval_bench/compare_reports/": 94.0,
    "src/tool_eval_bench/domain/": 91.0,
    "src/tool_eval_bench/evals/": 92.0,
    "src/tool_eval_bench/plugins/": 93.5,
    "src/tool_eval_bench/runner/": 95.0,
    "src/tool_eval_bench/runner/orchestrator/": 96.0,
    "src/tool_eval_bench/storage/": 91.5,
    "src/tool_eval_bench/utils/": 95.0,
    "src/tool_eval_bench/web/": 93.5,
}


def check_module_coverage(report_path: Path) -> list[str]:
    """Return human-readable failures from a coverage.py JSON report.

    Keys are matched on forward slashes: coverage.py reports the separator of
    the platform it ran on, so a Windows report would otherwise look as though
    every floored module had vanished.
    """
    report = json.loads(report_path.read_text(encoding="utf-8"))
    files = {path.replace("\\", "/"): details for path, details in report.get("files", {}).items()}
    failures: list[str] = []
    for module, floor in MODULE_FLOORS.items():
        details = files.get(module)
        if details is None:
            failures.append(f"{module}: absent from coverage report")
            continue
        actual = float(details["summary"]["percent_covered"])
        if actual < floor:
            failures.append(f"{module}: {actual:.2f}% < {floor:.2f}%")
        else:
            print(f"PASS {module}: {actual:.2f}% >= {floor:.2f}%")
    return failures


def check_layer_coverage(report_path: Path) -> list[str]:
    """Return weighted line+branch coverage failures per package prefix."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    files = {path.replace("\\", "/"): details for path, details in report.get("files", {}).items()}
    failures: list[str] = []
    for prefix, floor in LAYER_FLOORS.items():
        matched = [details["summary"] for path, details in files.items() if path.startswith(prefix)]
        if not matched:
            failures.append(f"{prefix}: absent from coverage report")
            continue
        covered = sum(
            int(summary.get("covered_lines", 0)) + int(summary.get("covered_branches", 0))
            for summary in matched
        )
        total = sum(
            int(summary.get("num_statements", 0)) + int(summary.get("num_branches", 0))
            for summary in matched
        )
        if total == 0:
            failures.append(f"{prefix}: no coverable statements or branches")
            continue
        actual = 100.0 * covered / total
        if actual < floor:
            failures.append(f"{prefix}: {actual:.2f}% < {floor:.2f}%")
        else:
            print(f"PASS {prefix}: {actual:.2f}% >= {floor:.2f}%")
    return failures


def main() -> int:
    report_path = Path(sys.argv[1] if len(sys.argv) > 1 else "coverage.json")
    failures = [*check_module_coverage(report_path), *check_layer_coverage(report_path)]
    if not failures:
        return 0
    print("Coverage gate failed:", file=sys.stderr)
    for failure in failures:
        print(f"- {failure}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
