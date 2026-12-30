"""Typed-decisions item set: vendored data, wire shape, soft-gold metrics, summary, report."""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import math
import shutil
import tomllib
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts import vendor_typed_decisions as generator
from tool_eval_bench.adapters.systemone import SystemOneAdapter
from tool_eval_bench.domain.decision import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionBackend,
    DecisionQuestion,
    DecisionResult,
    DecisionUnsupportedError,
    ScoreAnswer,
    ScoreQuestion,
    YesNoAnswer,
    YesNoQuestion,
    question_from_wire,
)
from tool_eval_bench.plugins.decision.evaluator import answer_distribution, score_against_gold
from tool_eval_bench.plugins.decision.metrics import argmax, brier_score, kl_divergence
from tool_eval_bench.plugins.decision.plugin import DecisionPlugin
from tool_eval_bench.plugins.decision.typed_decisions import (
    WORKFLOWS,
    DatasetIntegrityError,
    GoldAnswer,
    TypedDecisionCase,
    dataset_info,
    load_cases,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "src/tool_eval_bench/plugins/decision/vendor/typed_decisions"


def _raw_rows() -> list[dict[str, Any]]:
    """Rows read straight from the vendored file, bypassing the loader."""
    text = gzip.decompress((DATA_DIR / "test.jsonl.gz").read_bytes()).decode("utf-8")
    return [json.loads(line) for line in text.splitlines()]


# ---------------------------------------------------------------------------
# Vendored data
# ---------------------------------------------------------------------------


def test_vendored_data_and_integrity_checks(tmp_path: Path) -> None:
    cases = load_cases()
    assert len(cases) == 400 and Counter(c.workflow for c in cases) == dict.fromkeys(WORKFLOWS, 100)
    assert all(len(c.questions) == 5 and set(c.gold) == set(c.questions) for c in cases)
    assert Counter(type(q).__name__ for c in cases for q in c.questions.values()) == {
        "YesNoQuestion": 600,
        "ChoiceQuestion": 600,
        "ScoreQuestion": 800,
    }
    for case in cases:
        for gold in case.gold.values():
            assert gold.probabilities[gold.label] == max(gold.probabilities.values())

    info = dataset_info()
    assert (
        info.dataset == generator.DATASET == "LocalLLaMA/typed-decisions"
        and info.revision == generator.REVISION
        and (info.split, info.license) == ("test", "Apache-2.0")
    )
    notice = (DATA_DIR / "NOTICE").read_text(encoding="utf-8")
    assert info.revision in notice and info.url in notice and "Apache License 2.0" in notice
    lic = (DATA_DIR / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0, January 2004" in lic

    with (ROOT / "pyproject.toml").open("rb") as file:
        patterns = tomllib.load(file)["tool"]["setuptools"]["package-data"]["tool_eval_bench"]
    assert {
        n
        for n in ("LICENSE", "NOTICE", "manifest.json", "test.jsonl.gz")
        if any(fnmatch.fnmatch(f"plugins/decision/vendor/typed_decisions/{n}", p) for p in patterns)
    } == {"LICENSE", "NOTICE", "manifest.json", "test.jsonl.gz"}

    def copy_data(sub: str) -> Path:
        t = tmp_path / sub
        shutil.copytree(DATA_DIR, t)
        return t

    def rewrite(d: Path, rows: list[dict[str, Any]], *, fix_hash: bool) -> None:
        jsonl = generator.encode_jsonl(rows)
        (d / "test.jsonl.gz").write_bytes(generator.gzip_deterministic(jsonl))
        if fix_hash:
            mp = d / "manifest.json"
            m = json.loads(mp.read_text(encoding="utf-8"))
            m["data"]["jsonl_sha256"] = hashlib.sha256(jsonl).hexdigest()
            mp.write_text(json.dumps(m), encoding="utf-8")

    assert len(load_cases(copy_data("ok"))) == 400  # type: ignore[arg-type]

    rows_hash = _raw_rows()
    rows_hash[7]["gold"]["urgency"]["label"] = "0"
    d_hash = copy_data("bad_hash")
    rewrite(d_hash, rows_hash, fix_hash=False)
    with pytest.raises(DatasetIntegrityError, match="sha256"):
        load_cases(d_hash)  # type: ignore[arg-type]

    for sub, mutator, pat in [
        ("drop_row", lambda rs: rs[1:], "399 rows, expected 400"),
        (
            "dup_id",
            lambda rs: [{**rs[0], "id": rs[0]["id"]}, {**rs[1], "id": rs[0]["id"]}, *rs[2:]],
            "duplicate case ids",
        ),
        (
            "drop_q",
            lambda rs: _drop_from_row(rs, drop_q=True),
            "does not have 5 questions with gold",
        ),
        (
            "drop_g",
            lambda rs: _drop_from_row(rs, drop_q=False),
            "does not have 5 questions with gold",
        ),
        (
            "no_gold",
            lambda rs: [*rs[:3], {k: v for k, v in rs[3].items() if k != "gold"}, *rs[4:]],
            "malformed",
        ),
    ]:
        d = copy_data(sub)
        rewrite(d, mutator(_raw_rows()), fix_hash=True)
        with pytest.raises(DatasetIntegrityError, match=pat):
            load_cases(d)  # type: ignore[arg-type]

    for idx, dmg in enumerate(
        [
            lambda b: b[: len(b) // 2],
            lambda b: b[:20] + bytes([b[20] ^ 0xFF]) + b[21:],
            lambda b: b"",
        ]
    ):
        d = copy_data(f"dmg_{idx}")
        p = d / "test.jsonl.gz"
        p.write_bytes(dmg(p.read_bytes()))
        with pytest.raises(DatasetIntegrityError):
            load_cases(d)  # type: ignore[arg-type]

    d_miss = copy_data("miss")
    (d_miss / "test.jsonl.gz").unlink()
    with pytest.raises(DatasetIntegrityError, match="unreadable"):
        load_cases(d_miss)  # type: ignore[arg-type]
    (d_miss / "manifest.json").unlink()
    for fn in (load_cases, dataset_info):
        with pytest.raises(DatasetIntegrityError, match="manifest is unreadable"):
            fn(d_miss)  # type: ignore[operator]

    for key in ("jsonl_sha256", "rows", "path"):
        d = copy_data(f"mkey_{key}")
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        del m["data"][key]
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(DatasetIntegrityError, match=key):
            load_cases(d)  # type: ignore[arg-type]

    for idx, content in enumerate(['{"split": "test"}', "[]", "not json"]):
        d = copy_data(f"mcon_{idx}")
        (d / "manifest.json").write_text(content, encoding="utf-8")
        with pytest.raises(DatasetIntegrityError, match="manifest"):
            dataset_info(d)  # type: ignore[arg-type]


def _drop_from_row(rows: list[dict[str, Any]], *, drop_q: bool) -> list[dict[str, Any]]:
    name = next(iter(rows[5]["questions"]))
    row = {**rows[5], "questions": dict(rows[5]["questions"]), "gold": dict(rows[5]["gold"])}
    if drop_q:
        del row["questions"][name]
    del row["gold"][name]
    return [*rows[:5], row, *rows[6:]]


def test_generator_and_wire_shapes() -> None:
    def row(**ov: Any) -> dict[str, Any]:
        return {
            "id": "customer_service_000001",
            "workflow": "customer_service",
            "split": "test",
            "state": '{"thread": []}',
            "questions": '{"q": {"type": "noul", "instructions": "i"}}',
            "gold": '{"q": {"label": "true", "probabilities": {"true": 1.0, "false": 0.0}}}',
            "factors": '{"tone": "calm"}',
            "label_agreement": "{}",
            "n_questions": 1,
            **ov,
        }

    [out] = generator.convert_rows([row()])
    assert (
        list(out) == ["id", "workflow", "state", "questions", "gold"]
        and out["state"] == {"thread": []}
        and out["questions"]["q"] == {"type": "noul", "instructions": "i"}
    )
    with pytest.raises(ValueError, match="not from the test split"):
        generator.convert_rows([row(split="train")])
    with pytest.raises(ValueError, match="questions is not a string"):
        generator.convert_rows([row(questions={"q": {}})])

    for r in _raw_rows():
        for raw in r["questions"].values():
            assert question_from_wire(raw).to_wire() == raw
    assert "criteria" not in YesNoQuestion("Is it?").to_wire()
    assert YesNoQuestion("Is it?", {"true": "a", "false": "b"}).to_wire()["criteria"] == {
        "true": "a",
        "false": "b",
    }
    for bad in [
        {"type": "choice", "instructions": "i", "criteria": ["a", "b"]},
        {"type": "choice", "instructions": "i", "criteria": {}},
        {"type": "score", "instructions": "i", "criteria": {"0": "a"}},
        {"type": "score", "instructions": "i", "criteria": []},
        {"type": "noul", "instructions": "i", "criteria": {"true": 1}},
        {"type": "choice", "criteria": {"a": "b"}},
        {"type": "rank", "instructions": "i"},
    ]:
        with pytest.raises(ValueError):
            question_from_wire(bad)


def _gold_answers_wire(case: TypedDecisionCase) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for name, question in case.questions.items():
        probs = dict(case.gold[name].probabilities)
        if isinstance(question, YesNoQuestion):
            answers[name] = {"type": "noul", "noul": probs["true"]}
        elif isinstance(question, ScoreQuestion):
            answers[name] = {"type": "score", "score": 0.0, "probabilities": probs}
        else:
            answers[name] = {"type": "choice", "choice": argmax(probs), "probabilities": probs}
    return answers


@pytest.mark.asyncio
async def test_wire_request_shape_and_soft_metrics() -> None:
    rows = _raw_rows()[:3] + _raw_rows()[100:101]
    by_id = {c.id: c for c in load_cases()}
    cases = [by_id[r["id"]] for r in rows]
    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        bodies.append(body)
        return httpx.Response(
            200,
            json={
                "answers": _gold_answers_wire(next(c for c in cases if c.state == body["state"]))
            },
        )

    adapter = SystemOneAdapter()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = await DecisionPlugin().run(adapter, model="d1", base_url="http://host:8084", cases=cases)
    assert [body for body in bodies] == [
        {"model": "d1", "state": r["state"], "questions": r["questions"]} for r in rows
    ]
    assert res.details["total"] == 5 * len(rows) and res.details["errors"] == 0

    assert kl_divergence({"a": 0.5, "b": 0.5}, {"a": 0.25, "b": 0.75}) == pytest.approx(
        0.5 * math.log(2) + 0.5 * math.log(2 / 3)
    )
    assert kl_divergence({"a": 0.3, "b": 0.7}, {"a": 0.3, "b": 0.7}) == pytest.approx(0.0)
    assert kl_divergence({"a": 1.0, "b": 0.0}, {"a": 0.5, "b": 0.5}) == pytest.approx(math.log(2))
    floor_exp = 0.5 * math.log(0.5) + 0.5 * math.log(0.5 / 1e-12)
    assert kl_divergence({"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 0.0}) == pytest.approx(floor_exp)
    assert kl_divergence({"a": 0.5, "b": 0.5}, {"a": 1.0}) == pytest.approx(
        floor_exp
    ) and math.isfinite(kl_divergence({"a": 0.5, "b": 0.5}, {}))

    assert brier_score({"a": 0.6, "b": 0.4}, {"a": 1.0, "b": 0.0}) == pytest.approx(0.32)
    assert brier_score({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}) == pytest.approx(2.0)
    assert brier_score({"a": 1.0}, {"a": 0.5, "x": 0.5}) == pytest.approx(0.5)

    q_tie, g_tie = (
        ChoiceQuestion("q", {"a": "", "b": ""}),
        GoldAnswer(label="b", probabilities={"a": 0.5, "b": 0.5}),
    )
    pa, pb = (
        score_against_gold(q_tie, ChoiceAnswer("a", {"a": 0.7, "b": 0.3}), g_tie),
        score_against_gold(q_tie, ChoiceAnswer("b", {"a": 0.3, "b": 0.7}), g_tie),
    )
    assert not pa.correct and pb.correct and pa.kl == pytest.approx(pb.kl)

    s_ptie = score_against_gold(
        ChoiceQuestion("q", {"b": "", "a": ""}),
        ChoiceAnswer("a", {"a": 0.5, "b": 0.5}),
        GoldAnswer("b", {"a": 0.1, "b": 0.9}),
    )
    assert s_ptie.predicted == "b" and s_ptie.correct and s_ptie.confidence == 0.5
    s_arg = score_against_gold(
        q_tie, ChoiceAnswer("a", {"a": 0.4, "b": 0.6}), GoldAnswer("b", {"a": 0.2, "b": 0.8})
    )
    assert s_arg.predicted == "b" and s_arg.correct

    assert answer_distribution(YesNoQuestion("q"), YesNoAnswer(0.25)) == {
        "true": 0.25,
        "false": 0.75,
    }
    assert answer_distribution(
        ScoreQuestion("q", ("x", "y", "z")), ScoreAnswer(1.0, {"0": 0.2, "1": 0.8, "9": 0.0})
    ) == {"0": 0.2, "1": 0.8, "2": 0.0}
    assert (
        score_against_gold(
            YesNoQuestion("q"), YesNoAnswer(0.5), GoldAnswer("true", {"true": 0.6, "false": 0.4})
        ).predicted
        == "true"
    )
    with pytest.raises(ValueError):
        answer_distribution(YesNoQuestion("q"), ChoiceAnswer("a", {"a": 1.0}))

    kl: list[float] = []
    brier: list[float] = []
    for case in load_cases():
        for name, q in case.questions.items():
            sc = score_against_gold(q, _uniform(q), case.gold[name])
            kl.append(sc.kl)
            brier.append(sc.brier)
    assert round(sum(kl) / len(kl), 3) == 0.444 and round(sum(brier) / len(brier), 3) == 0.238


def _uniform(question: DecisionQuestion) -> DecisionAnswer:
    if isinstance(question, ChoiceQuestion):
        return ChoiceAnswer("", {k: 1 / len(question.options) for k in question.options})
    if isinstance(question, ScoreQuestion):
        n = len(question.levels)
        return ScoreAnswer(0.0, {str(i): 1 / n for i in range(n)})
    return YesNoAnswer(0.5)


Answerer = Callable[[str, DecisionQuestion, GoldAnswer], DecisionAnswer]


def _echo_gold(_name: str, question: DecisionQuestion, gold: GoldAnswer) -> DecisionAnswer:
    probs = dict(gold.probabilities)
    if isinstance(question, YesNoQuestion):
        return YesNoAnswer(probs["true"])
    if isinstance(question, ScoreQuestion):
        return ScoreAnswer(0.0, probs)
    return ChoiceAnswer(argmax(probs), probs)


class FakeTypedBackend(DecisionBackend):
    def __init__(
        self,
        cases: list[TypedDecisionCase],
        answer: Answerer = _echo_gold,
        *,
        fail_ids: frozenset[str] = frozenset(),
        unsupported: bool = False,
    ) -> None:
        self._by_state = {json.dumps(c.state, sort_keys=True): c for c in cases}
        self.answer, self.fail_ids, self.unsupported, self.calls = answer, fail_ids, unsupported, 0

    async def aclose(self) -> None:
        return None

    async def decide(
        self,
        *,
        model: str,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float = 60.0,
        api_key: str | None = None,
        base_url: str = "",
    ) -> DecisionResult:
        self.calls += 1
        if self.unsupported:
            raise DecisionUnsupportedError("no endpoint")
        case = self._by_state[json.dumps(state, sort_keys=True)]
        if case.id in self.fail_ids:
            raise TimeoutError("synthetic")
        return DecisionResult(
            {n: self.answer(n, q, case.gold[n]) for n, q in questions.items()},
            input_tokens=100,
            elapsed_ms=40.0,
        )


def _hand_case(case_id: str, workflow: str) -> TypedDecisionCase:
    return TypedDecisionCase(
        id=case_id,
        workflow=workflow,
        state={"id": case_id},
        questions={
            "flag": YesNoQuestion("flag?"),
            "pick": ChoiceQuestion("pick?", {"a": "", "b": ""}),
            "level": ScoreQuestion("level?", ("low", "mid", "high")),
        },
        gold={
            "flag": GoldAnswer("true", {"false": 0.2, "true": 0.8}),
            "pick": GoldAnswer("b", {"a": 0.4, "b": 0.6}),
            "level": GoldAnswer("1", {"0": 0.2, "1": 0.6, "2": 0.2}),
        },
    )


def _right_on_yes_no_only(
    name: str, question: DecisionQuestion, gold: GoldAnswer
) -> DecisionAnswer:
    if isinstance(question, YesNoQuestion):
        return YesNoAnswer(0.9)
    if isinstance(question, ChoiceQuestion):
        return ChoiceAnswer("a", {"a": 0.9, "b": 0.1})
    return ScoreAnswer(0.0, {"0": 0.9, "1": 0.05, "2": 0.05})


async def _run(backend: DecisionBackend, **kwargs: Any) -> Any:
    return await DecisionPlugin().run(backend, model="m", base_url="u", **kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_plugin_run_summary_reports_and_failures() -> None:
    from tool_eval_bench.plugins.decision.plugin import NO_SUCCESSFUL_CASES, _rating

    cases = load_cases()
    backend = FakeTypedBackend(cases)
    r_full = await _run(backend)
    df = r_full.details
    assert backend.calls == 400 and (df["total"], df["cases"]) == (2000, 400)
    assert (
        df["dataset"] == "LocalLLaMA/typed-decisions"
        and df["dataset_revision"] == r_full.metadata["dataset_revision"] == generator.REVISION
    )
    assert (
        df["kl"] == 0.0
        and df["brier"] == 0.0
        and 2000 - 35 <= df["correct"] < 2000
        and r_full.total_tokens == 40_000
        and df["latency_ms"]["p50"] == 40.0
    )

    sub = [_hand_case("a1", "alpha"), _hand_case("a2", "alpha"), _hand_case("b1", "beta")]
    r_sub = await _run(FakeTypedBackend(sub, _right_on_yes_no_only), cases=sub)
    ds = r_sub.details
    assert (
        [*ds["by_type"]] == ["noul", "choice", "score"]
        and ds["by_type"]["noul"]["accuracy"] == 100.0
        and ds["by_type"]["choice"]["accuracy"] == 0.0
        and ds["by_type"]["score"]["correct"] == 0
    )
    assert (
        ds["by_workflow"]["alpha"]["correct"] == 2
        and ds["by_workflow"]["alpha"]["total"] == 6
        and ds["by_workflow"]["alpha"]["accuracy"] == 33.33
        and ds["by_workflow"]["beta"]["total"] == 3
    )
    assert set(ds["by_question"]) == {
        "alpha/flag",
        "alpha/pick",
        "alpha/level",
        "beta/flag",
        "beta/pick",
        "beta/level",
    }
    assert ds["by_type"]["noul"]["kl"] == pytest.approx(
        0.8 * math.log(0.8 / 0.9) + 0.2 * math.log(2), abs=1e-4
    )
    assert (
        ds["accuracy"] == pytest.approx(100 / 3, abs=0.01)
        and ds["calibration"]["ece"] == pytest.approx(0.9 - 1 / 3, abs=1e-3)
        and ds["calibration"]["high_confidence_errors"] == 6
    )

    pair = [_hand_case("a1", "alpha"), _hand_case("b1", "beta")]
    r_fail = await _run(FakeTypedBackend(pair, fail_ids=frozenset({"b1"})), cases=pair)
    d_fail = r_fail.details
    assert (
        d_fail["errors"] == 3
        and d_fail["incomplete"]
        and d_fail["status"] == "incomplete"
        and d_fail["error_kinds"] == {"TimeoutError": 3}
        and d_fail["accuracy"] == 50.0
    )
    assert (
        d_fail["by_workflow"]["beta"]["kl"] is None
        and d_fail["by_workflow"]["alpha"]["kl"] == d_fail["kl"]
        and r_fail.rating.startswith("★")
    )

    r_bad = await _run(
        FakeTypedBackend(
            pair, lambda n, q, g: YesNoAnswer(0.5) if n == "pick" else _echo_gold(n, q, g)
        ),
        cases=pair,
    )
    assert all(r["is_error"] for r in r_bad.item_results) and r_bad.details["error_kinds"] == {
        "ValueError": 6
    }

    with pytest.raises(DecisionUnsupportedError):
        await _run(FakeTypedBackend(pair[:1], unsupported=True), cases=pair[:1])

    seen: list[tuple[int, int]] = []

    async def on_prog(cur: int, tot: int, _info: dict[str, Any]) -> None:
        seen.append((cur, tot))

    await _run(FakeTypedBackend(pair), cases=pair, on_progress=on_prog, concurrency=2)
    assert seen == [(i, 6) for i in range(1, 7)]

    for bad_kw, exc_t, pat in [
        (dict(backend=object()), ValueError, "build_decision_adapter"),
        (dict(backend=FakeTypedBackend([]), cases=[], concurrency=0), ValueError, "concurrency"),
        (dict(backend=FakeTypedBackend([]), cases=[]), ValueError, "cases must not be empty"),
    ]:
        with pytest.raises(exc_t, match=pat):
            await _run(**bad_kw)  # type: ignore[arg-type]

    for acc, st in [(47.0, "★ "), (47.01, "★★ "), (73.49, "★★ "), (73.5, "★★★ "), (100.0, "★★★ ")]:
        assert _rating(acc, answered=1).startswith(st)

    r_all_err = await _run(FakeTypedBackend(pair, fail_ids=frozenset({"a1", "b1"})), cases=pair)
    assert (
        r_all_err.rating == NO_SUCCESSFUL_CASES
        and "★" not in r_all_err.rating
        and r_all_err.details["incomplete"]
    )

    plugin = DecisionPlugin()
    rep_ok = "\n".join(
        plugin.render_report_section(
            await plugin.run(
                FakeTypedBackend(pair, _right_on_yes_no_only), model="m", base_url="u", cases=pair
            )
        )
    )  # type: ignore[arg-type]
    assert all(
        s in rep_ok
        for s in (
            "LocalLLaMA/typed-decisions",
            generator.REVISION[:12],
            "Apache-2.0",
            "NOTICE",
            "agreement with that teacher, not correctness",
            "### By Question Type",
            "### By Workflow",
            "### By Question",
            "### Calibration",
            "### Latency",
            "### Disagreements with Gold",
            "### Full Trace",
            "a1/pick",
            "pred  a=0.900 b=0.100",
            "pred  true=0.900 false=0.100\n      gold  true=0.800 false=0.200",
        )
    )

    rep_err = "\n".join(
        plugin.render_report_section(
            await plugin.run(
                FakeTypedBackend(pair[:1], fail_ids=frozenset({"a1"})),
                model="m",
                base_url="u",
                cases=pair[:1],
            )
        )
    )  # type: ignore[arg-type]
    assert all(
        s in rep_err
        for s in (
            "**KL from gold:** n/a",
            "flag (noul)  ERROR  TimeoutError: synthetic",
            "**Rating:** Incomplete: no successful cases",
        )
    )
    assert "### Latency" not in rep_err and "### Calibration" not in rep_err


def test_decision_runner_success_and_error_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rich.console import Console

    import tool_eval_bench.adapters.factory as factory
    from tool_eval_bench.cli import plugin_decision
    from tool_eval_bench.plugins.decision import typed_decisions

    monkeypatch.setattr(
        factory, "build_decision_adapter", lambda **_kw: FakeTypedBackend(load_cases())
    )
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr("tool_eval_bench.application.run_queries.persist_run", persisted.append)
    con = Console(record=True, width=200)
    plugin_decision.run_decision_benchmark(
        con,
        "m",
        "Display",
        "http://h",
        None,
        argparse.Namespace(parallel=4, timeout=5.0, format=None),
        output_dir=str(tmp_path),
    )
    out = con.export_text()
    assert all(
        s in out
        for s in (
            "Accuracy by question type",
            "Accuracy by workflow",
            "Reliability",
            "decisions)",
            "LocalLLaMA/typed-decisions",
        )
    )
    [run] = persisted
    assert (
        run["run_type"] == "decision"
        and run["config"]["dataset"] == "LocalLLaMA/typed-decisions"
        and run["config"]["dataset_revision"]
        == run["scores"]["dataset_revision"]
        == generator.REVISION
        and run["config"]["config_fingerprint"]
    )
    [report] = list(tmp_path.rglob("*.md"))
    rep_txt = report.read_text(encoding="utf-8")
    assert "Third-party data" in rep_txt and generator.REVISION in rep_txt

    monkeypatch.setattr(
        factory, "build_decision_adapter", lambda **_kw: FakeTypedBackend([], unsupported=True)
    )
    c2 = Console(record=True, width=160)
    with pytest.raises(SystemExit):
        plugin_decision.run_decision_benchmark(
            c2,
            "m",
            "Display",
            "http://h",
            None,
            argparse.Namespace(parallel=1, timeout=5.0, format=None),
        )
    assert "no endpoint" in c2.export_text()

    def broken(*_a: Any) -> Any:
        raise DatasetIntegrityError("typed-decisions manifest is unreadable: gone")

    monkeypatch.setattr(typed_decisions, "dataset_info", broken)
    c3 = Console(record=True, width=160)
    with pytest.raises(SystemExit):
        plugin_decision.run_decision_benchmark(
            c3,
            "m",
            "Display",
            "http://h",
            None,
            argparse.Namespace(parallel=1, timeout=5.0, format=None),
        )
    assert "Decision error: typed-decisions manifest is unreadable" in c3.export_text()


class TestDecisionRunner:
    def test_data_that_fails_its_check_inside_the_run_exits_with_a_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from rich.console import Console

        import tool_eval_bench.adapters.factory as factory
        from tool_eval_bench.cli import plugin_decision
        from tool_eval_bench.plugins.decision import typed_decisions

        def broken(*_a: Any) -> Any:
            raise DatasetIntegrityError("typed-decisions data has sha256 abc")

        backend = FakeTypedBackend([])
        monkeypatch.setattr(typed_decisions, "load_cases", broken)
        monkeypatch.setattr(factory, "build_decision_adapter", lambda **_kw: backend)
        console = Console(record=True, width=160)
        with pytest.raises(SystemExit) as exit_info:
            plugin_decision.run_decision_benchmark(
                console,
                "m",
                "Display",
                "http://h",
                None,
                argparse.Namespace(parallel=1, timeout=5.0, format=None),
            )
        assert exit_info.value.code == 1
        output = console.export_text()
        assert "Decision error: typed-decisions data has sha256 abc" in output
        assert "Traceback" not in output and backend.calls == 0

    def test_another_revision_gets_another_fingerprint(self) -> None:
        from tool_eval_bench.utils.fingerprint import with_config_fingerprint

        config = {"model": "m", "base_url": "http://h", "mode": "decision"}
        a = with_config_fingerprint({**config, "dataset_revision": "aaa"})
        b = with_config_fingerprint({**config, "dataset_revision": "bbb"})
        assert a["config_fingerprint"] != b["config_fingerprint"]

    @pytest.mark.asyncio
    async def test_decision_plugin_error_row_redacts_credentialed_url(self) -> None:
        from tool_eval_bench.domain.decision import DecisionBackend
        from tool_eval_bench.plugins.decision.plugin import DecisionPlugin

        secret_base = "http://admin:s3cretP@ss@internal-llm.corp:8000/v1"
        secret_url = f"{secret_base}?api_key=sk-super-secret"

        class FailingDecisionBackend(DecisionBackend):
            async def decide(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError(
                    f"503 from {secret_base}/chat/completions?api_key=sk-super-secret"
                )

        case = load_cases()[0]
        res = await DecisionPlugin().run(
            FailingDecisionBackend(),  # type: ignore[arg-type]
            model="m",
            base_url=secret_url,
            cases=[case],
        )
        assert res.item_results
        err_msg = res.item_results[0]["error"]
        assert "s3cretP@ss" not in err_msg
        assert "sk-super-secret" not in err_msg
        assert "http://***:8000/v1/chat/completions" in err_msg


# ---------------------------------------------------------------------------
# Decision wire format, SystemOne adapter, calibration metrics & CLI
# ---------------------------------------------------------------------------


def test_decision_wire_format_and_systemone_url() -> None:
    from tool_eval_bench.domain.decision import YesNoAnswer, parse_answers
    from tool_eval_bench.utils.urls import systemone_url

    choice = ChoiceQuestion("Which team?", {"billing": "payments", "shipping": "delivery"})
    score = ScoreQuestion("How urgent?", ("can wait", "this week", "today", "now"))
    yes_no = YesNoQuestion("Is the customer angry?")
    assert choice.to_wire() == {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "payments", "shipping": "delivery"},
    }
    assert score.to_wire()["criteria"] == ["can wait", "this week", "today", "now"]
    assert yes_no.to_wire() == {"type": "noul", "instructions": "Is the customer angry?"}

    ans = parse_answers(
        {
            "answers": {
                "a": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.9}},
                "b": {"score": 2.04, "probabilities": {"0": 0.1, "2": 0.9}, "confidence": 0.5},
                "c": {"noul": 0.7},
            }
        },
        {"a": choice, "b": score, "c": yes_no},
    )
    assert ans["a"] == ChoiceAnswer("billing", {"billing": 0.9}, None)
    assert ans["b"] == ScoreAnswer(2.04, {"0": 0.1, "2": 0.9}, 0.5)
    assert ans["c"] == YesNoAnswer(0.7)

    for bad in (
        {},
        {"answers": []},
        {"answers": {}},
        {"answers": {"a": {"choice": "billing"}}},
        {"answers": {"a": {"choice": "billing", "probabilities": None}}},
    ):
        with pytest.raises(ValueError):
            parse_answers(bad, {"a": choice})
    assert (
        systemone_url("http://h:8080")
        == systemone_url("http://h:8080/v1/")
        == "http://h:8080/v1/systemone"
    )


@pytest.mark.asyncio
async def test_systemone_adapter_and_factory() -> None:
    from tool_eval_bench.adapters.factory import build_adapter, build_decision_adapter
    from tool_eval_bench.adapters.openai_compat import OpenAICompatibleAdapter
    from tool_eval_bench.domain.decision import (
        DecisionBackend,
        DecisionRequestError,
        DecisionUnsupportedError,
    )

    choice = ChoiceQuestion("Which team?", {"billing": "payments", "shipping": "delivery"})

    def make_ad(handler: Any) -> SystemOneAdapter:
        ad = SystemOneAdapter()
        ad._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
        return ad

    seen: dict[str, Any] = {}

    def ok(req: httpx.Request) -> httpx.Response:
        seen.update(
            {
                "url": str(req.url),
                "body": json.loads(req.content),
                "auth": req.headers.get("authorization"),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "laya",
                "answers": {
                    "q": {"type": "choice", "choice": "billing", "probabilities": {"billing": 1.0}}
                },
                "usage": {"input_tokens": 12, "output_tokens": 0},
            },
        )

    res = await make_ad(ok).decide(
        model="laya",
        state="charged twice",
        questions={"q": choice},
        api_key="secret",
        base_url="http://host:8084",
    )
    assert seen == {
        "url": "http://host:8084/v1/systemone",
        "body": {"model": "laya", "state": "charged twice", "questions": {"q": choice.to_wire()}},
        "auth": "Bearer secret",
    }
    assert (
        res.input_tokens == 12
        and res.elapsed_ms > 0
        and res.answers["q"] == ChoiceAnswer("billing", {"billing": 1.0}, None)
    )

    for status in (404, 405, 501):
        with pytest.raises(DecisionUnsupportedError, match="does not serve decision models"):
            await make_ad(lambda r, _s=status: httpx.Response(_s, text="nope")).decide(
                model="m", state="s", questions={"q": choice}, base_url="http://h"
            )
    with pytest.raises(DecisionRequestError, match="instructions"):
        await make_ad(lambda r: httpx.Response(400, text='{"error":"instructions"}')).decide(
            model="m", state="s", questions={"q": choice}, base_url="http://h"
        )
    with pytest.raises(ValueError, match="not a JSON object"):
        await make_ad(lambda r: httpx.Response(200, json=[1, 2])).decide(
            model="m", state="s", questions={"q": choice}, base_url="http://h"
        )

    da = build_decision_adapter(wire_format="gemini")
    assert isinstance(da, DecisionBackend) and isinstance(da, OpenAICompatibleAdapter)
    assert not isinstance(build_adapter("http://h:1"), DecisionBackend)


def test_decision_calibration_metrics_bar_and_registration() -> None:
    from rich.console import Console

    from tool_eval_bench.cli.legacy_parser import make_parser
    from tool_eval_bench.cli.parser import parse_cli_args
    from tool_eval_bench.cli.plugin_runners import run_selected_plugins
    from tool_eval_bench.plugins.decision.metrics import (
        ReliabilityBin,
        expected_calibration_error,
        percentile,
        reliability_bins,
    )
    from tool_eval_bench.plugins.decision.render import bar
    from tool_eval_bench.plugins.registry import available_plugins, get_plugin

    assert [(b.low, b.count) for b in reliability_bins([1.0, 0.0], [True, False], n_bins=10)] == [
        (0.0, 1),
        (0.9, 1),
    ]
    assert len(reliability_bins([0.95, 0.96], [True, True])) == 1
    with pytest.raises(ValueError):
        reliability_bins([0.5], [True, False])
    assert expected_calibration_error(reliability_bins([0.5, 0.5], [True, False])) == pytest.approx(
        0.0
    )
    assert expected_calibration_error(
        reliability_bins([0.95] * 4, [True, True, False, False])
    ) == pytest.approx(0.45)
    assert expected_calibration_error([]) == 0.0
    assert (
        percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)
        and percentile([7], 95) == 7
        and percentile([], 50) == 0.0
    )
    with pytest.raises(ValueError, match="n_bins"):
        reliability_bins([0.5], [True], n_bins=0)
    b_clamp = reliability_bins([-0.2, float("nan"), 1.2], [False, False, True], n_bins=10)
    assert (
        b_clamp[0].low == 0.0
        and b_clamp[0].count == 2
        and b_clamp[-1].low == pytest.approx(0.9)
        and b_clamp[-1].count == 1
    )
    b_inf = reliability_bins(
        [float("nan"), float("inf"), float("-inf"), 0.85], [False, True, False, True]
    )
    assert math.isfinite(expected_calibration_error(b_inf)) and all(
        math.isfinite(b.mean_confidence) for b in b_inf
    )
    hand = [ReliabilityBin(0.0, 0.5, 2, float("nan"), 0.5), ReliabilityBin(0.5, 1.0, 2, 0.8, 1.0)]
    assert math.isfinite(expected_calibration_error(hand)) and expected_calibration_error(
        hand
    ) == pytest.approx(0.2)

    assert bar(0.0) == "░" * 10 and bar(1.0) == "█" * 10 and bar(0.5) == "█" * 5 + "░" * 5
    assert bar(7.0) == "█" * 10 and bar(-1.0) == "░" * 10

    assert "decision" in available_plugins() and get_plugin("decision").name == "decision"
    assert (
        not parse_cli_args(make_parser, ["--short"])[1].decision_bench
        and not parse_cli_args(make_parser, ["--short"])[1].decision_bench_only
    )
    assert parse_cli_args(make_parser, ["plugin", "decision"])[1].decision_bench_only is True
    for bad_flag in ("--shots", "--limit"):
        with pytest.raises(SystemExit):
            parse_cli_args(make_parser, ["plugin", "decision", bad_flag, "3"])

    calls: list[str] = []
    stopped = run_selected_plugins(
        Console(),
        "m",
        "d",
        "u",
        None,
        parse_cli_args(make_parser, ["--needle", "--decision-bench-only"])[1],
        runners={
            n: (lambda *_a, _n=n, **_k: calls.append(_n))
            for n in ("gsm8k", "mmlu", "ifeval", "needle", "decision")
        },
        extra_params=None,
        output_dir=None,
        run_context=None,
    )
    assert calls == ["needle", "decision"] and stopped is True


@pytest.mark.asyncio
async def test_systemone_tolerates_malformed_usage_and_deep_json_and_kl_guards_inf() -> None:
    question = {"q": YesNoQuestion("yes or no?")}

    for raw_body in (
        b'{"answers": {"q": {"noul": 0.5}}, "usage": {"input_tokens": [1, 2]}}',
        b'{"answers": {"q": {"noul": 0.5}}, "usage": {"input_tokens": "abc"}}',
        b'{"answers": {"q": {"noul": 0.5}}, "usage": {"input_tokens": 1e309}}',
    ):
        adapter = SystemOneAdapter(max_retries=0)
        adapter._client = httpx.AsyncClient(  # noqa: SLF001
            transport=httpx.MockTransport(
                lambda req, body=raw_body: httpx.Response(
                    200, content=body, headers={"content-type": "application/json"}, request=req
                )
            )
        )
        try:
            res = await adapter.decide(
                model="m", state="s", questions=question, base_url="http://localhost:8000"
            )
        finally:
            await adapter.aclose()
        assert res.input_tokens == 0

    deep_adapter = SystemOneAdapter(max_retries=0)
    deep_adapter._client = httpx.AsyncClient(  # noqa: SLF001
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=b"[" * 10000 + b"]" * 10000,
                headers={"content-type": "application/json"},
                request=req,
            )
        )
    )
    try:
        with pytest.raises(ValueError, match="nesting limit"):
            await deep_adapter.decide(
                model="m", state="s", questions=question, base_url="http://localhost:8000"
            )
    finally:
        await deep_adapter.aclose()

    for bad_prob in (float("inf"), float("-inf"), float("nan")):
        kl = kl_divergence({"a": 0.8, "b": 0.2}, {"a": bad_prob, "b": 0.2})
        assert math.isfinite(kl)


def test_decision_report_sanitizes_hostile_markdown_and_uses_dynamic_fence() -> None:
    from tool_eval_bench.domain.plugin import BenchmarkResult
    from tool_eval_bench.plugins.decision.render import render_report

    hostile_res = BenchmarkResult(
        plugin_name="decision",
        score=50.0,
        score_label="50.0%",
        rating="★★",
        duration_seconds=1.2,
        total_tokens=100,
        details={
            "attribution": "Dataset A\n</details><script>alert(1)</script>\x1b[31m",
            "correct": 1,
            "total": 2,
            "answered": 1,
            "cases": 1,
            "errors": 1,
            "kl": 0.25,
            "brier": 0.1,
            "calibration": {
                "ece": 0.05,
                "mean_confidence": 0.8,
                "high_confidence_errors": 1,
                "bins": [],
            },
            "latency_ms": {"p50": 10.0, "p95": 20.0, "mean": 15.0},
            "by_type": {
                "choice|bad</details><script>": {
                    "correct": 0,
                    "total": 1,
                    "accuracy": 0.0,
                    "kl": 0.5,
                    "brier": 0.2,
                }
            },
            "by_workflow": {
                "wf\x1b[31m|x": {
                    "correct": 0,
                    "total": 1,
                    "accuracy": 0.0,
                    "kl": 0.5,
                    "brier": 0.2,
                }
            },
            "by_question": {
                "q\u202e|y": {
                    "correct": 0,
                    "total": 1,
                    "accuracy": 0.0,
                    "kl": 0.5,
                    "brier": 0.2,
                }
            },
        },
        item_results=[
            {
                "id": "case|1/q<script>",
                "case_id": "case|1",
                "state_preview": "pipe|kept\n```\n</details>\x1b[31m",
                "question": "pick",
                "question_type": "choice",
                "is_error": False,
                "correct": False,
                "gold": "a|b",
                "predicted": "c</details>",
                "confidence": 0.9,
                "kl": 0.5,
                "brier": 0.2,
                "distribution": {"a|b": 0.1, "c</details>": 0.9},
                "gold_distribution": {"a|b": 0.8, "c</details>": 0.2},
            },
            {
                "id": "case|1/err",
                "case_id": "case|1",
                "state_preview": "ignored",
                "question": "flag",
                "question_type": "noul",
                "is_error": True,
                "error": "boom\n```\n</details>\u202e",
            },
        ],
    )
    lines = render_report(hostile_res)
    rendered = "\n".join(lines)

    # Multiline attribution stays inside blockquote and HTML/control chars are neutralized.
    assert "> Data: Dataset A" in lines
    assert any(
        ln.startswith("> &lt;/details&gt;&lt;script&gt;alert(1)&lt;/script&gt;\\u001b[31m.")
        for ln in lines
    )
    # Table and mistake labels escape pipes, HTML tags, and control/bidi characters.
    assert "| choice&#124;bad&lt;/details&gt;&lt;script&gt; |" in rendered
    assert "| wf\\u001b[31m&#124;x |" in rendered
    assert "| q\\u202e&#124;y |" in rendered
    assert (
        "| case&#124;1/q&lt;script&gt; | a&#124;b | 0.80 | c&lt;/details&gt; | 0.90 |" in rendered
    )
    # Full Trace uses a dynamic 4-backtick fence and preserves literal pipes inside code blocks.
    trace_section = rendered.split("### Full Trace", 1)[1]
    assert "\n````\n" in trace_section and trace_section.rstrip().endswith("\n````\n\n</details>")
    assert "case|1  pipe|kept ``` </details>\\u001b[31m" in trace_section
    assert "pipe\\|kept" not in trace_section and "pipe&#124;kept" not in trace_section
    assert "ERROR  boom ``` </details>\\u202e" in trace_section

    # Empty trace list still renders a balanced empty fence cleanly.
    empty_res = BenchmarkResult(
        plugin_name="decision",
        score=0.0,
        score_label="0.0%",
        rating="",
        duration_seconds=0.1,
        total_tokens=0,
        details={**hostile_res.details, "attribution": "Clean"},
        item_results=[],
    )
    empty_trace = "\n".join(render_report(empty_res)).split("### Full Trace", 1)[1]
    assert "```\n```" in empty_trace
