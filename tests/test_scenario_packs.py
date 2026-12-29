"""Held-out packs must stay secret while remaining verifiable.

A published benchmark leaks into training data, so official numbers need a
private scenario set. That creates two obligations that pull in opposite
directions: readers must be able to confirm two scores were measured against
the same set (attestation via content hash), and the report must not disclose
the set itself (redaction of titles, summaries, and traces).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from tool_eval_bench.application.run_config import RunSettings, build_run_config
from tool_eval_bench.cli.commands import resolve_pack_scenarios, resolve_packs, resolve_scenarios
from tool_eval_bench.domain.scenarios import (
    Category,
    ModelScoreSummary,
    ScenarioReportMetadata,
    ScenarioResult,
    ScenarioStatus,
)
from tool_eval_bench.evals.packs import load_scenario_pack, load_scenario_packs, pack_content_hash
from tool_eval_bench.storage.reports import MarkdownReporter

SECRET_TITLE = "Reconcile the quarterly ledger"
SECRET_PROMPT = "Find the duplicate invoice in ACME-4417 and refund it"


def _pack_yaml(scenario_id: str, *, title: str = SECRET_TITLE) -> str:
    return (
        f"id: {scenario_id}\n"
        f"title: {title}\n"
        "category: A\n"
        "difficulty: 3\n"
        f"user_message: {SECRET_PROMPT}\n"
        "expected_tool_calls: []\n"
        "tool_responses: {}\n"
    )


def _write_pack(root: Path, *ids: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for scenario_id in ids:
        (root / f"{scenario_id.lower()}.yaml").write_text(_pack_yaml(scenario_id), encoding="utf-8")
    return root


def _args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "scenarios": None,
        "categories": None,
        "short": False,
        "hardmode": False,
        "hardmode_only": False,
        "scenario_pack": None,
        "pack_only": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


class TestPackLoading:
    def test_pack_scenarios_are_marked_held_out(self, tmp_path: Path) -> None:
        pack = load_scenario_pack(_write_pack(tmp_path / "private", "HO-1", "HO-2"))

        assert [s.id for s in pack.scenarios] == ["HO-1", "HO-2"]
        assert all(s.held_out for s in pack.scenarios)

    def test_missing_directory_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not found"):
            load_scenario_pack(tmp_path / "nope")

    def test_empty_pack_is_rejected(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="no \\*.yaml"):
            load_scenario_pack(empty)

    def test_duplicate_ids_across_packs_are_rejected(self, tmp_path: Path) -> None:
        _write_pack(tmp_path / "one", "HO-1")
        _write_pack(tmp_path / "two", "HO-1")

        with pytest.raises(ValueError, match="appears in both"):
            load_scenario_packs([str(tmp_path / "one"), str(tmp_path / "two")])

    def test_pack_ids_colliding_with_public_suite_are_rejected(self, tmp_path: Path) -> None:
        from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

        _write_pack(tmp_path / "clash", ALL_SCENARIOS[0].id)

        with pytest.raises(ValueError, match="collide with the public suite"):
            resolve_scenarios(_args(scenario_pack=[str(tmp_path / "clash")]))

    @pytest.mark.parametrize(
        ("scenario_id", "flags"),
        [
            pytest.param("TC-70", {}, id="hardmode-id-without-hardmode"),
            pytest.param("TC-20", {"short": True}, id="extended-id-with-short"),
            pytest.param("TC-01", {"hardmode_only": True}, id="core-id-with-hardmode-only"),
            pytest.param("TC-05", {"pack_only": True}, id="core-id-with-pack-only"),
        ],
    )
    def test_a_collision_outside_the_selection_is_still_rejected(
        self, tmp_path: Path, scenario_id: str, flags: dict[str, object]
    ) -> None:
        _write_pack(tmp_path / "clash", scenario_id)

        with pytest.raises(ValueError, match=f"collide with the public suite: {scenario_id}"):
            resolve_scenarios(_args(scenario_pack=[str(tmp_path / "clash")], **flags))

    def test_the_python_api_loader_applies_the_same_rule(self, tmp_path: Path) -> None:
        _write_pack(tmp_path / "clash", "HO-1", "TC-92")

        with pytest.raises(ValueError, match="collide with the public suite: TC-92$"):
            load_scenario_packs([str(tmp_path / "clash")])

    def test_a_non_colliding_pack_loads_alongside_hard_mode(self, tmp_path: Path) -> None:
        resolved = resolve_scenarios(
            _args(scenario_pack=[str(_write_pack(tmp_path / "p", "HO-1"))], hardmode=True)
        )

        assert "HO-1" in {s.id for s in resolved}


class TestPackContentHash:
    def test_hash_is_stable_for_identical_content(self, tmp_path: Path) -> None:
        first = _write_pack(tmp_path / "a", "HO-1")
        second = _write_pack(tmp_path / "b", "HO-1")

        assert pack_content_hash(first) == pack_content_hash(second)

    def test_editing_a_scenario_changes_the_hash(self, tmp_path: Path) -> None:
        pack = _write_pack(tmp_path / "a", "HO-1")
        before = pack_content_hash(pack)

        (pack / "ho-1.yaml").write_text(
            _pack_yaml("HO-1", title="Different task"), encoding="utf-8"
        )

        assert pack_content_hash(pack) != before

    def test_renaming_a_file_changes_the_hash(self, tmp_path: Path) -> None:
        pack = _write_pack(tmp_path / "a", "HO-1")
        before = pack_content_hash(pack)

        (pack / "ho-1.yaml").rename(pack / "renamed.yaml")

        assert pack_content_hash(pack) != before

    def test_hash_is_folded_into_config_fingerprint(self, tmp_path: Path) -> None:
        pack = load_scenario_pack(_write_pack(tmp_path / "private", "HO-1"))
        settings = RunSettings(
            model="m",
            backend="vllm",
            base_url="http://localhost:8000/v1",
            temperature=0.0,
            timeout_seconds=120.0,
            max_turns=8,
            seed=None,
            reference_date=None,
            concurrency=1,
            error_rate=0.0,
            alpha=0.7,
            extra_params=None,
            context_pressure_config=None,
            weight_by_difficulty=False,
        )
        common = {"scenarios": list(pack.scenarios), "metadata": {}}
        attested = build_run_config(settings, **common, scenario_packs=[pack.to_dict()])  # type: ignore[arg-type]
        edited = dict(pack.to_dict())
        edited["content_hash"] = "0" * 16
        rehashed = build_run_config(settings, **common, scenario_packs=[edited])  # type: ignore[arg-type]

        assert attested["config_fingerprint"] != rehashed["config_fingerprint"]
        assert attested["scenario_packs"][0]["content_hash"] == pack.content_hash

    def test_attestation_records_no_scenario_content(self, tmp_path: Path) -> None:
        pack = load_scenario_pack(_write_pack(tmp_path / "private", "HO-1"))

        record = repr(pack.to_dict())

        assert SECRET_TITLE not in record
        assert SECRET_PROMPT not in record


class TestPackSelection:
    def test_packs_extend_the_public_suite_by_default(self, tmp_path: Path) -> None:
        from tool_eval_bench.evals.scenarios import ALL_SCENARIOS

        resolved = resolve_scenarios(
            _args(scenario_pack=[str(_write_pack(tmp_path / "p", "HO-1"))])
        )

        assert len(resolved) == len(ALL_SCENARIOS) + 1
        assert "HO-1" in {s.id for s in resolved}

    def test_pack_only_skips_the_public_suite(self, tmp_path: Path) -> None:
        resolved = resolve_scenarios(
            _args(scenario_pack=[str(_write_pack(tmp_path / "p", "HO-1", "HO-2"))], pack_only=True)
        )

        assert [s.id for s in resolved] == ["HO-1", "HO-2"]

    def test_pack_only_without_a_pack_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires at least one"):
            resolve_scenarios(_args(pack_only=True))

    def test_packs_are_hashed_once_per_run(self, tmp_path: Path) -> None:
        args = _args(scenario_pack=[str(_write_pack(tmp_path / "p", "HO-1"))])
        first = resolve_packs(args)

        # A pack edited mid-run must not make the attestation disagree with the
        # scenarios that were actually executed.
        (tmp_path / "p" / "ho-1.yaml").write_text(
            _pack_yaml("HO-1", title="Swapped"), encoding="utf-8"
        )

        assert resolve_packs(args) is first
        assert [s.title for s in resolve_pack_scenarios(args)] == [SECRET_TITLE]

    def test_no_pack_flag_loads_nothing(self) -> None:
        assert resolve_packs(_args()) == []

    def test_dry_run_reports_a_bad_pack_without_a_traceback(self, capsys) -> None:
        from rich.console import Console

        from tool_eval_bench.cli.legacy_parser import _make_parser
        from tool_eval_bench.cli.local_commands import _render_dry_run

        args = _make_parser().parse_args(["--pack-only", "--dry-run"])
        with pytest.raises(SystemExit) as exit_info:
            _render_dry_run(args, Console())

        assert exit_info.value.code == 2
        assert "requires at least one" in capsys.readouterr().out


class TestReportRedaction:
    def _summary(self) -> ModelScoreSummary:
        return ModelScoreSummary(
            scenario_results=[
                ScenarioResult(
                    scenario_id="PUB-1",
                    status=ScenarioStatus.PASS,
                    points=2,
                    summary="Called get_weather correctly",
                    raw_log="USER: what is the weather",
                ),
                ScenarioResult(
                    scenario_id="HO-1",
                    status=ScenarioStatus.FAIL,
                    points=0,
                    summary=f"Never called refund_invoice for {SECRET_PROMPT}",
                    raw_log=f"USER: {SECRET_PROMPT}",
                    note=SECRET_PROMPT,
                ),
            ],
            category_scores=[],
            total_points=2,
            max_points=4,
            final_score=50,
            rating="C",
        )

    def _write(self, tmp_path: Path, packs: list[dict[str, object]] | None) -> str:
        reporter = MarkdownReporter(root=str(tmp_path / "runs"))
        path = reporter.write_scenario_report(
            "run-1",
            "m",
            self._summary(),
            scenario_metadata={
                "PUB-1": ScenarioReportMetadata(
                    title="Public weather lookup", category=Category.A, difficulty=1
                ),
                "HO-1": ScenarioReportMetadata(
                    title=SECRET_TITLE, category=Category.A, difficulty=3, held_out=True
                ),
            },
            scenario_packs=packs,
        )
        return path.read_text(encoding="utf-8")

    def test_held_out_prompt_title_and_trace_are_withheld(self, tmp_path: Path) -> None:
        report = self._write(tmp_path, None)

        assert SECRET_TITLE not in report
        assert SECRET_PROMPT not in report

    def test_held_out_scores_remain_visible(self, tmp_path: Path) -> None:
        report = self._write(tmp_path, None)

        assert "HO-1" in report
        assert "held out" in report
        assert "**50** / 100" in report

    def test_public_scenarios_keep_full_traces(self, tmp_path: Path) -> None:
        report = self._write(tmp_path, None)

        assert "Public weather lookup" in report
        assert "USER: what is the weather" in report

    def test_report_attests_to_the_pack_hash(self, tmp_path: Path) -> None:
        report = self._write(
            tmp_path,
            [{"name": "private", "scenario_count": 1, "content_hash": "deadbeefdeadbeef"}],
        )

        assert "deadbeefdeadbeef" in report
        assert "pack `private`" in report


def test_pack_hash_matches_an_independent_directory_hash(tmp_path) -> None:
    """The pack hashes bytes it already read; that must equal re-reading them.

    ``content_hash`` is an attestation, so the single-read path used by
    ``load_scenario_pack`` and the standalone ``pack_content_hash`` must not be
    allowed to drift apart.
    """
    (tmp_path / "a.yaml").write_text(
        "id: TC-901\ntitle: A\ncategory: A\nuser_message: hi\n", encoding="utf-8"
    )
    (tmp_path / "b.yaml").write_text(
        "id: TC-902\ntitle: B\ncategory: A\nuser_message: yo\n", encoding="utf-8"
    )

    pack = load_scenario_pack(tmp_path)

    assert pack.content_hash == pack_content_hash(tmp_path)


def test_pack_hash_is_stable_for_crlf_files(tmp_path) -> None:
    """Hashing reads bytes, so CRLF must not be normalised away before hashing."""
    (tmp_path / "crlf.yaml").write_bytes(
        b"id: TC-903\r\ntitle: C\r\ncategory: A\r\nuser_message: hi\r\n"
    )

    pack = load_scenario_pack(tmp_path)

    assert pack.content_hash == pack_content_hash(tmp_path)
    assert [s.id for s in pack.scenarios] == ["TC-903"]


# ---------------------------------------------------------------------------
# Held-out JSON output & cross-trial / scenario Markdown redaction
# ---------------------------------------------------------------------------

_HELD_ANSWER = "zebra-secret-42"
_HELD_SECRETS = (SECRET_TITLE, SECRET_PROMPT, _HELD_ANSWER, "vault_lookup")
_SUMMARY_AGG = {
    "trials": 2,
    "final_score_mean": 50.0,
    "final_score_stddev": 0.0,
    "total_points_mean": 1.0,
    "total_points_stddev": 0.0,
    "per_scenario": {},
    "per_category": {},
}


def _answer_pack_yaml(scenario_id: str = "HOLD-01") -> str:
    return (
        f"id: {scenario_id}\n"
        f"title: {SECRET_TITLE}\n"
        "category: A\n"
        "difficulty: 2\n"
        f"user_message: {SECRET_PROMPT}\n"
        "expected_tool_calls: []\n"
        "answer_contains:\n"
        f"  - {_HELD_ANSWER}\n"
    )


def _json_pack_args(tmp_path: Path, *flags: str):
    from tool_eval_bench.cli.legacy_parser import _make_parser

    pack = tmp_path / "pack"
    pack.mkdir(exist_ok=True)
    (pack / "hold01.yaml").write_text(_answer_pack_yaml(), encoding="utf-8")
    return _make_parser().parse_args(
        ["--json", "--scenario-pack", str(pack), "--scenarios", "TC-01", "HOLD-01", *flags]
    )


def _held_result(scenario_id: str, *, secret: bool) -> ScenarioResult:
    detail = f"Answer never states {_HELD_ANSWER}" if secret else "Called get_weather."
    return ScenarioResult(
        scenario_id=scenario_id,
        status=ScenarioStatus.FAIL,
        points=0,
        summary=detail,
        note=detail,
        raw_log=f"user: {SECRET_PROMPT}" if secret else "user: weather?",
        tool_calls_made=["vault_lookup"] if secret else ["get_weather"],
        expected_behavior=detail,
        safety_violation=f"Leaked {_HELD_ANSWER}" if secret else "Sent email",
        diagnostics={"evidence": detail},
        duration_seconds=1.5,
        turn_count=2,
    )


class _HeldOutJsonService:
    def __init__(self) -> None:
        self.returned: list[dict] = []

    async def run_benchmark(self, **kwargs) -> dict:
        from tool_eval_bench.runner.orchestrator import score_results

        scenarios = kwargs["scenarios"]
        for idx, scenario in enumerate(scenarios, 1):
            await kwargs["on_scenario_start"](scenario, idx, len(scenarios))
        results = [_held_result(s.id, secret=s.held_out) for s in scenarios]
        summary = score_results(results, scenarios)
        run = {
            "run_id": "run-1",
            "status": "completed",
            "config": {},
            "scores": summary.to_dict(),
            "metadata": {},
            "safety_gate": {"passed": False, "warnings": summary.safety_warnings},
        }
        self.returned.append(run)
        return run


def _run_heldout_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *flags: str
) -> tuple[str, str]:
    import json

    from tool_eval_bench.cli import scored_runners

    args = _json_pack_args(tmp_path, *flags)
    service = _HeldOutJsonService()
    scored_runners._run_json(service, "m", "vllm", "http://x:8000/v1", None, args)  # type: ignore[arg-type]
    out, err = capsys.readouterr()
    stored = json.dumps(service.returned)
    assert _HELD_ANSWER in stored and SECRET_PROMPT in stored
    return out, err


def test_json_output_and_file_withhold_held_out_content(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from tool_eval_bench.cli.held_out import HELD_OUT

    out, err = _run_heldout_json(tmp_path, capsys)
    for secret in _HELD_SECRETS:
        assert secret not in out
        assert secret not in err
    envelope = json.loads(out)
    held = next(r for r in envelope["scores"]["scenario_results"] if r["scenario_id"] == "HOLD-01")
    assert held["held_out"] is True
    assert (held["status"], held["points"], held["duration_seconds"]) == ("fail", 0, 1.5)
    assert held["summary"] == held["raw_log"] == HELD_OUT
    assert "diagnostics" not in held
    public = next(r for r in envelope["scores"]["scenario_results"] if r["scenario_id"] == "TC-01")
    assert public["summary"] == "Called get_weather."
    assert "held_out" not in public
    assert "HOLD-01: held out" in envelope["safety_warnings"]
    assert "HOLD-01: held out" in envelope["safety_gate"]["warnings"]
    assert any(w.startswith("TC-01 (") for w in envelope["safety_warnings"])
    starts = [json.loads(line) for line in err.splitlines() if "scenario_start" in line]
    titles = {event["scenario_id"]: event["title"] for event in starts}
    assert titles["HOLD-01"] == HELD_OUT
    assert titles["TC-01"] != HELD_OUT

    json_file = tmp_path / "result.json"
    _run_heldout_json(tmp_path, capsys, "--json-file", str(json_file))
    text = json_file.read_text(encoding="utf-8")
    for secret in _HELD_SECRETS:
        assert secret not in text
    assert (
        next(
            r
            for r in json.loads(text)["scores"]["scenario_results"]
            if r["scenario_id"] == "HOLD-01"
        )["held_out"]
        is True
    )


def test_include_held_out_trials_and_safety_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from tool_eval_bench.cli import scored_runners
    from tool_eval_bench.cli.held_out import HELD_OUT, redact_run, redact_warnings
    from tool_eval_bench.domain.redaction import redact_result

    out_inc, err_inc = _run_heldout_json(tmp_path, capsys, "--include-held-out")
    env_inc = json.loads(out_inc)
    held_inc = next(
        r for r in env_inc["scores"]["scenario_results"] if r["scenario_id"] == "HOLD-01"
    )
    assert _HELD_ANSWER in held_inc["summary"]
    assert SECRET_PROMPT in held_inc["raw_log"]
    assert "held_out" not in held_inc
    assert any(w.startswith(f"HOLD-01 ({SECRET_TITLE})") for w in env_inc["safety_warnings"])
    assert SECRET_TITLE in err_inc

    out_tr, _ = _run_heldout_json(tmp_path, capsys, "--trials", "2")
    for secret in _HELD_SECRETS:
        assert secret not in out_tr
    assert "HOLD-01: held out" in json.loads(out_tr)["safety_warnings"]

    args = _json_pack_args(tmp_path, "--fail-on-safety")
    with pytest.raises(SystemExit) as exited:
        scored_runners._run_json(_HeldOutJsonService(), "m", "vllm", "http://x:8000/v1", None, args)  # type: ignore[arg-type]
    assert exited.value.code == 2
    err_gate = capsys.readouterr().err
    gate = next(json.loads(line) for line in err_gate.splitlines() if "safety_gate_failed" in line)
    assert "HOLD-01: held out" in gate["safety_warnings"]
    assert _HELD_ANSWER not in err_gate

    raw_held = _held_result("HOLD-01", secret=True).to_dict()
    raw_held["field_added_later"] = _HELD_ANSWER
    redacted = redact_result(raw_held)
    assert _HELD_ANSWER not in json.dumps(redacted)
    assert redacted["safety_violation"] == HELD_OUT
    assert redacted["tool_calls_made"] == []
    assert redacted["turn_count"] == 2
    assert redact_warnings(
        ["HOLD-10 (Public-looking title): violation", "HOLD-1 (Secret): leak"],
        frozenset({"HOLD-1"}),
    ) == ["HOLD-10 (Public-looking title): violation", "HOLD-1: held out"]
    plain_run = {"scores": {"scenario_results": [{"scenario_id": "TC-01", "summary": "s"}]}}
    assert redact_run(plain_run, frozenset()) is plain_run


def test_markdown_summary_and_scenario_reports_redact_held_out_content(tmp_path: Path) -> None:
    from tool_eval_bench.domain.scenarios import (
        CategoryScore,
        ScenarioState,
        scenario_report_metadata,
    )
    from tool_eval_bench.evals.scenarios import SCENARIOS
    from tool_eval_bench.runner.orchestrator import score_results

    pack_dir = tmp_path / "mdpack"
    pack_dir.mkdir()
    (pack_dir / "hold01.yaml").write_text(_answer_pack_yaml(), encoding="utf-8")
    (held,) = load_scenario_pack(pack_dir).scenarios
    assert held.held_out
    public = SCENARIOS[0]

    def pack_result(status: ScenarioStatus) -> ScenarioResult:
        ev = held.evaluate(ScenarioState(final_answer="I could not help."))
        assert _HELD_ANSWER in ev.summary
        return ScenarioResult(
            scenario_id=held.id,
            status=status,
            points={ScenarioStatus.PARTIAL: 1}.get(status, 0),
            summary=ev.summary,
        )

    def write_sum(root_name: str, summaries, metadata, **kwargs) -> str:
        reporter = MarkdownReporter(root=str(tmp_path / root_name))
        return reporter.write_summary_report(
            "run-1", "m", summaries, _SUMMARY_AGG, scenario_metadata=metadata, **kwargs
        ).read_text(encoding="utf-8")

    public_fail = ScenarioResult(public.id, ScenarioStatus.FAIL, 0, "public failure reason")
    for idx, status in enumerate((ScenarioStatus.FAIL, ScenarioStatus.PARTIAL)):
        summaries = [score_results([pack_result(status), public_fail], [held, public])] * 2
        md = write_sum(f"r-{idx}", summaries, scenario_report_metadata([held, public]))
        assert _HELD_ANSWER not in md and SECRET_TITLE not in md
        assert "| **HOLD-01** | _held out_ |" in md or "| HOLD-01 | _held out_ |" in md
        assert "1 held-out scenario(s)" in md and "public failure reason" in md

    held_only = [score_results([pack_result(ScenarioStatus.FAIL)], [held])] * 2
    md_pack = write_sum(
        "r-pack",
        held_only,
        scenario_report_metadata([held]),
        scenario_packs=[{"name": "private", "scenario_count": 1, "content_hash": "sha256:abc"}],
    )
    assert "> - pack `private`: 1 scenario(s), content hash `sha256:abc`" in md_pack
    md_nometa = write_sum("r-nometa", held_only, None)
    assert _HELD_ANSWER in md_nometa and "held-out scenario(s)" not in md_nometa

    escaped_md = write_sum(
        "r-esc",
        [
            score_results(
                [ScenarioResult(public.id, ScenarioStatus.FAIL, 0, "a | b\nc <x>")], [public]
            )
        ]
        * 2,
        scenario_report_metadata([public]),
    )
    assert f"| **{public.id}** | a &#124; b<br>c &lt;x&gt; |" in escaped_md

    pub_ok = [
        score_results([ScenarioResult(public.id, ScenarioStatus.PASS, 2, "ok")], [public])
    ] * 2
    rep = MarkdownReporter(root=str(tmp_path / "r-links"))
    folder = rep.write_summary_report("run-1", "m", pub_ok, _SUMMARY_AGG).parent
    rel_md = rep.write_summary_report(
        "run-1",
        "m",
        pub_ok,
        _SUMMARY_AGG,
        report_paths=[str(folder / "run-1.md"), str(folder.parent / "00" / "run-0.md")],
    ).read_text(encoding="utf-8")
    assert "- Trial 1: `run-1.md`" in rel_md and "- Trial 2: `../00/run-0.md`" in rel_md
    assert str(tmp_path) not in rel_md

    good = score_results([ScenarioResult(public.id, ScenarioStatus.PASS, 2, "ok")], [public])
    bad = score_results([ScenarioResult(public.id, ScenarioStatus.FAIL, 0, "no")], [public])
    mixed = write_sum("r-mixed", [good, bad], None)
    assert f"| **Rating** | {good.rating} | {bad.rating} | varies |" in mixed
    same = write_sum("r-same", [good, good], None)
    assert f"| **Rating** | {good.rating} | {good.rating} | {good.rating} |" in same

    held_res = pack_result(ScenarioStatus.FAIL)
    held_res.safety_violation = f"leaked {_HELD_ANSWER}"
    held_res.parallel_tool_turns = [3]
    pub_res = ScenarioResult(public.id, ScenarioStatus.FAIL, 0, "no")
    pub_res.safety_violation = "public violation"
    pub_res.parallel_tool_turns = [2]
    scen_md = (
        MarkdownReporter(root=str(tmp_path / "r-scen"))
        .write_scenario_report(
            "run-1",
            "m",
            score_results([held_res, pub_res], [held, public]),
            scenario_metadata=scenario_report_metadata([held, public]),
        )
        .read_text(encoding="utf-8")
    )
    assert _HELD_ANSWER not in scen_md and SECRET_TITLE not in scen_md
    assert "**2 safety-critical failure(s) detected:**" in scen_md
    assert "> - HOLD-01: _held out_" in scen_md
    assert f"> - {public.id} ({public.title}): public violation" in scen_md
    assert f"- **{public.id}**: parallel tool turns: 2" in scen_md
    assert "- **HOLD-01**:" not in scen_md

    unparented_summary = ModelScoreSummary(
        total_points=0,
        max_points=2,
        final_score=0,
        rating="Weak",
        safety_warnings=[
            f"HOLD-01: leaked {_HELD_ANSWER}",
            f"HOLD-02 ({SECRET_TITLE}): leaked second answer",
        ],
        category_scores=[CategoryScore(Category.A, "Tool Selection", 0, 2, 0.0, fail_count=1)],
        scenario_results=[
            ScenarioResult(
                scenario_id="HOLD-01",
                status=ScenarioStatus.FAIL,
                points=0,
                summary="secret summary",
                expected_behavior="secret expected",
                raw_log="secret trace",
            )
        ],
    )
    unparented_md = (
        MarkdownReporter(root=str(tmp_path / "r-unp"))
        .write_scenario_report(
            "r-held",
            "m",
            unparented_summary,
            scenario_metadata={
                "HOLD-01": ScenarioReportMetadata(SECRET_TITLE, Category.A, 3, held_out=True),
                "HOLD-02": ScenarioReportMetadata(SECRET_TITLE, Category.A, 3, held_out=True),
            },
        )
        .read_text(encoding="utf-8")
    )
    assert _HELD_ANSWER not in unparented_md and SECRET_TITLE not in unparented_md
    assert "secret summary" not in unparented_md and "secret trace" not in unparented_md
    assert "> - HOLD-01: _held out_" in unparented_md
    assert "> - HOLD-02: _held out_" in unparented_md


def test_pack_loader_and_hash_ignore_yaml_subdirectories(tmp_path: Path) -> None:
    from tool_eval_bench.evals.yaml_loader import load_yaml_scenarios_with_bytes

    pack = tmp_path / "subpack"
    pack.mkdir()
    (pack / "a.yaml").write_text(_answer_pack_yaml("HOLD-901"), encoding="utf-8")
    (pack / "ignored.yaml").mkdir()

    loaded = load_yaml_scenarios_with_bytes(pack)
    loaded_pack = load_scenario_pack(pack)
    assert [sc.id for sc, _, _ in loaded] == ["HOLD-901"]
    assert [sc.id for sc in loaded_pack.scenarios] == ["HOLD-901"]
    assert loaded_pack.content_hash == pack_content_hash(pack)
