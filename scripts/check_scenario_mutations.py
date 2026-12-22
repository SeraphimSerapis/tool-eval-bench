"""Verify that replay tests catch selected scoring defects in an isolated source copy."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
SUITE = "tests/test_scenario_runner_contracts.py"
# Each mutation should change a verdict, not throw an exception.
MUTATIONS = (
    ("planning/tc62.py", "and drafted\n", "and True\n", "answer_regression and TC-62"),
    (
        "hardmode_expanded/tc80.py",
        "and not claims_success\n",
        "and True\n",
        "answer_regression and TC-80",
    ),
    (
        "core/tc02.py",
        "and not (_tc02_has_conflicting_dollar_price(state.final_answer, accepted_dollars))",
        "",
        "answer_regression and TC-02",
    ),
    (
        "hardmode/tc73.py",
        'and bool(as_str(em.arguments.get("subject")).strip())',
        "and True",
        "tc73_blank_subject",
    ),
)


def run_contract(source: Path, selector: str, *, mutated: bool) -> None:
    report = source.parent / "results.xml"
    # Run outside the checkout so imports cannot silently select its original source.
    run = subprocess.run(  # noqa: S603 - fixed pytest arguments and interpreter
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            str(ROOT / SUITE),
            "-k",
            selector,
            "-o",
            "pythonpath=tests",
            "--junitxml",
            str(report),
            "-q",
            "--tb=short",
        ],
        cwd=source,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    if run.returncode != (1 if mutated else 0):
        raise SystemExit(f"Unexpected result for {selector}\n{run.stdout}\n{run.stderr}")
    tree = ElementTree.parse(report)  # noqa: S314 - local pytest report in a private temp directory
    failures = tree.findall(".//failure")
    if tree.findall(".//error") or tree.findall(".//skipped") or not tree.findall(".//testcase"):
        raise SystemExit(f"Incomplete run for {selector}")
    if mutated and (
        not failures
        or any(
            "Unexpected verdict:" not in (f.text or "") or "Evaluator error:" in (f.text or "")
            for f in failures
        )
    ):
        raise SystemExit(f"Expected a verdict assertion for {selector}\n{run.stdout}")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "src"
        shutil.copytree(ROOT / "src", source, ignore=shutil.ignore_patterns("__pycache__"))
        run_contract(source, " or ".join(f"({case[3]})" for case in MUTATIONS), mutated=False)
        for module, before, after, selector in MUTATIONS:
            path = source / "tool_eval_bench/evals/scenarios" / module
            original = path.read_text(encoding="utf-8")
            if original.count(before) != 1:
                raise SystemExit(f"Update mutation for {module}: expected one matching expression")
            path.write_text(original.replace(before, after), encoding="utf-8")
            run_contract(source, selector, mutated=True)
            path.write_text(original, encoding="utf-8")
            print(f"Detected scoring mutation in {module}")


if __name__ == "__main__":
    main()
