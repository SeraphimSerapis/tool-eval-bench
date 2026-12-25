"""Optional answer audits, isolated from benchmark scoring and credentials."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from tool_eval_bench.domain.decision import (
    DECISION_JUDGE_SETS,
    DEFAULT_DECISION_JUDGE_SET,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionBackend,
    DecisionJudgeSet,
)
from tool_eval_bench.domain.scenarios import (
    AnswerAuditDefinition,
    AuditPhase,
    OnScenarioAudit,
    ScenarioDefinition,
    ScenarioResult,
    ScenarioState,
)
from tool_eval_bench.utils.urls import endpoint_identity, redact_url

logger = logging.getLogger(__name__)

AUDIT_TIMEOUT_SECONDS = 10.0
# ponytail: conservative byte cap for an 8k context; use tokenizer-aware sizing
# if longer inputs are needed. Server context rejections remain unavailable audits.
MAX_AUDIT_REQUEST_BYTES = 6000


class AuditStatus(StrEnum):
    """Persisted lifecycle states for an optional decision-model audit."""

    PENDING = "pending"
    COMPLETED = "completed"
    ABSTAINED = "abstained"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class PendingAudit:
    """Audit evidence awaiting a judge call, or interrupted after dispatch."""

    request_started: bool = False
    _extra: tuple[tuple[str, Any], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.request_started, bool):
            raise ValueError("PendingAudit.request_started must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out = dict(self._extra)
        out["status"] = AuditStatus.PENDING.value
        if self.request_started:
            out["request_started"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PendingAudit:
        if data.get("status") != AuditStatus.PENDING:
            raise ValueError(f"Expected status 'pending', got {data.get('status')!r}")
        return cls(
            request_started=bool(data.get("request_started", False)),
            _extra=tuple(data.items()),
        )


@dataclass(frozen=True, slots=True)
class CompletedAudit:
    """Completed judge audit carrying a strict boolean disagreement verdict."""

    disagreement: bool
    choice: str | None = None
    probabilities: Mapping[str, float] | None = None
    input_tokens: int | None = None
    request_started: bool = False
    _extra: tuple[tuple[str, Any], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.disagreement, bool):
            raise ValueError("CompletedAudit.disagreement must be a bool")
        if not isinstance(self.request_started, bool):
            raise ValueError("CompletedAudit.request_started must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out = dict(self._extra)
        out["status"] = AuditStatus.COMPLETED.value
        if self.choice is not None:
            out["choice"] = self.choice
        if self.probabilities is not None:
            out["probabilities"] = dict(self.probabilities)
        if self.input_tokens is not None:
            out["input_tokens"] = self.input_tokens
        out["disagreement"] = self.disagreement
        if self.request_started:
            out["request_started"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompletedAudit:
        if data.get("status") != AuditStatus.COMPLETED:
            raise ValueError(f"Expected status 'completed', got {data.get('status')!r}")
        disagreement = data.get("disagreement")
        if not isinstance(disagreement, bool):
            raise ValueError("Completed audit requires a boolean 'disagreement'")
        probs = data.get("probabilities")
        return cls(
            disagreement=disagreement,
            choice=data.get("choice"),
            probabilities=dict(probs) if isinstance(probs, Mapping) else None,
            input_tokens=data.get("input_tokens"),
            request_started=bool(data.get("request_started", False)),
            _extra=tuple(data.items()),
        )


@dataclass(frozen=True, slots=True)
class AbstainedAudit:
    """Completed judge audit that abstained (unclear or tied top probability)."""

    choice: str | None = None
    probabilities: Mapping[str, float] | None = None
    input_tokens: int | None = None
    request_started: bool = False
    _extra: tuple[tuple[str, Any], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.request_started, bool):
            raise ValueError("AbstainedAudit.request_started must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out = dict(self._extra)
        out["status"] = AuditStatus.ABSTAINED.value
        if self.choice is not None:
            out["choice"] = self.choice
        if self.probabilities is not None:
            out["probabilities"] = dict(self.probabilities)
        if self.input_tokens is not None:
            out["input_tokens"] = self.input_tokens
        out["disagreement"] = None
        if self.request_started:
            out["request_started"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AbstainedAudit:
        if data.get("status") != AuditStatus.ABSTAINED:
            raise ValueError(f"Expected status 'abstained', got {data.get('status')!r}")
        if data.get("disagreement") is not None:
            raise ValueError("Abstained audit must have disagreement=None")
        probs = data.get("probabilities")
        return cls(
            choice=data.get("choice"),
            probabilities=dict(probs) if isinstance(probs, Mapping) else None,
            input_tokens=data.get("input_tokens"),
            request_started=bool(data.get("request_started", False)),
            _extra=tuple(data.items()),
        )


@dataclass(frozen=True, slots=True)
class UnavailableAudit:
    """Audit that could not produce a verdict, with reason and dispatch flag."""

    error_type: str
    request_started: bool = False
    _extra: tuple[tuple[str, Any], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.error_type, str) or not self.error_type:
            raise ValueError("UnavailableAudit.error_type must be a non-empty string")
        if not isinstance(self.request_started, bool):
            raise ValueError("UnavailableAudit.request_started must be a bool")

    def to_dict(self) -> dict[str, Any]:
        out = dict(self._extra)
        out["status"] = AuditStatus.UNAVAILABLE.value
        out["error_type"] = self.error_type
        if self.request_started:
            out["request_started"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UnavailableAudit:
        if data.get("status") != AuditStatus.UNAVAILABLE:
            raise ValueError(f"Expected status 'unavailable', got {data.get('status')!r}")
        raw_error = data.get("error_type")
        error_type = raw_error if isinstance(raw_error, str) and raw_error else "UnknownError"
        return cls(
            error_type=error_type,
            request_started=bool(data.get("request_started", False)),
            _extra=tuple(data.items()),
        )


AuditRecord = PendingAudit | CompletedAudit | AbstainedAudit | UnavailableAudit


def audit_record_from_dict(data: Mapping[str, Any]) -> AuditRecord:
    """Parse a persisted audit dict into its typed record helper."""
    status = data.get("status")
    if status == AuditStatus.PENDING:
        return PendingAudit.from_dict(data)
    if status == AuditStatus.COMPLETED:
        return CompletedAudit.from_dict(data)
    if status == AuditStatus.ABSTAINED:
        return AbstainedAudit.from_dict(data)
    if status == AuditStatus.UNAVAILABLE:
        return UnavailableAudit.from_dict(data)
    raise ValueError(f"Unknown audit status: {status!r}")


def decision_judge_config(
    base_url: str | None,
    model: str | None,
    api_key: str | None = None,
    judge_set: str | None = None,
) -> dict[str, Any] | None:
    """Validate an independent connection without persisting its API key.

    Without ``judge_set`` a configured judge runs the ``recommended`` set.
    """
    if base_url is None:
        if model is not None or api_key is not None or judge_set is not None:
            raise ValueError("A decision judge requires a base URL and model")
        return None
    if not model or not model.strip():
        raise ValueError("A decision judge requires a model")
    if judge_set is None:
        judge_set = DEFAULT_DECISION_JUDGE_SET
    elif judge_set not in DECISION_JUDGE_SETS:
        raise ValueError(f"Decision judge set must be one of: {', '.join(DECISION_JUDGE_SETS)}")
    check_decision_judge_url(base_url)
    # The config is persisted and printed, so the host is masked like every
    # other server URL. Requests use the raw URL, which callers pass to
    # run_decision_audit separately; endpoint_id still tells two judges apart.
    return {
        "mode": "audit",
        "base_url": redact_url(base_url),
        "endpoint_id": endpoint_identity(base_url),
        "model": model.strip(),
        "set": judge_set,
    }


def check_decision_judge_url(base_url: str) -> None:
    """Raise ``ValueError`` unless ``base_url`` is a judge URL requests may be sent to."""
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
        valid = (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
            and not any(c.isspace() for c in base_url)
            and (port is None or port > 0)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            "Decision judge URL must be HTTP(S), without credentials, query, or fragment"
        )


def selected_audit(
    scenario: ScenarioDefinition, judge_set: DecisionJudgeSet
) -> AnswerAuditDefinition | None:
    """The scenario's audit if ``judge_set`` includes its tier; never for held-out packs."""
    definition = scenario.answer_audit
    if definition is None or scenario.held_out:
        return None
    if judge_set == "recommended" and definition.tier != "recommended":
        return None
    return definition


def with_selected_checks(
    config: dict[str, Any], scenarios: Iterable[ScenarioDefinition]
) -> dict[str, Any]:
    """Record which checks the run's scenarios select, so resume can compare them.

    A question version bump changes a ``check_id`` and therefore this list,
    which the resume compatibility check refuses like a URL or model change.
    """
    checks = sorted(
        definition.check_id
        for scenario in scenarios
        if (definition := selected_audit(scenario, config["set"])) is not None
    )
    return {**config, "checks": checks}


def audit_metadata(definition: AnswerAuditDefinition) -> dict[str, Any]:
    """Everything a later resume needs to judge saved evidence without current code."""
    return {
        "check_id": definition.check_id,
        "question": definition.question.to_wire(),
        "question_sha256": definition.question_sha256,
        "evidence": definition.evidence,
        "label": definition.label,
    }


def _has_text(messages: Iterable[str]) -> bool:
    return any(message.strip() for message in messages)


def _validate_saved_input_text(raw_input: Any) -> str | None:
    """Return an ``error_type`` when saved JSON ``input`` is malformed or blank."""
    if not isinstance(raw_input, str):
        return "MalformedAuditInput"
    try:
        parsed = json.loads(raw_input)
    except (json.JSONDecodeError, ValueError):
        return "MalformedAuditInput"
    if not isinstance(parsed, dict):
        return "MalformedAuditInput"
    messages = parsed.get("assistant_messages", [])
    if not isinstance(messages, list) or not all(isinstance(msg, str) for msg in messages):
        return "MalformedAuditInput"
    if not _has_text(messages):
        return "NoAssistantMessages"
    return None


def capture_decision_audit(
    scenario: ScenarioDefinition,
    state: ScenarioState,
    result: ScenarioResult,
    *,
    judge_set: DecisionJudgeSet,
) -> None:
    """Keep public assistant text, never reasoning or unrelated pack evidence."""
    definition = selected_audit(scenario, judge_set)
    if definition is None:
        return
    if definition.evidence == "final_answer":
        messages = [state.final_answer] if state.final_answer else []
    else:
        messages = list(state.assistant_messages)
        if state.final_answer and (not messages or messages[-1] != state.final_answer):
            messages.append(state.final_answer)
    base: dict[str, Any] = {
        **audit_metadata(definition),
        "input": json.dumps({"assistant_messages": messages}, ensure_ascii=False),
    }
    if not _has_text(messages):
        result.decision_audit = {
            **UnavailableAudit(error_type="NoAssistantMessages").to_dict(),
            **base,
        }
        return
    try:
        base["deterministic_choice"] = definition.deterministic_choice(state)
    except Exception as exc:  # noqa: BLE001 — an audit cannot fail the benchmark
        result.decision_audit = {
            **UnavailableAudit(error_type=type(exc).__name__).to_dict(),
            **base,
        }
        return
    result.decision_audit = {**PendingAudit().to_dict(), **base}


def refresh_saved_audit(audit: dict[str, Any], definition: AnswerAuditDefinition) -> dict[str, Any]:
    """Reuse a saved audit only if the current question produced it.

    This is defence in depth. Resume already refuses a changed set or
    ``check_id``, and the pinned hashes keep wording from changing without a
    version bump, so a mismatch here means one of those guards was bypassed.
    The saved evidence is then judged again with the current question,
    without rerunning the benchmark model. Evidence captured for a different
    scope, or a deterministic value the current options cannot express, is
    reported unavailable rather than compared.
    """
    if (audit.get("check_id"), audit.get("question_sha256")) == (
        definition.check_id,
        definition.question_sha256,
    ):
        return audit
    base: dict[str, Any] = {
        **audit_metadata(definition),
        **{key: audit[key] for key in ("input", "deterministic_choice") if key in audit},
    }
    if "input" not in audit:
        return {**UnavailableAudit(error_type="NoEvaluationEvidence").to_dict(), **base}
    if "deterministic_choice" not in audit:
        # No deterministic choice was recorded at capture; keep the error.
        raw_error = audit.get("error_type")
        error_type = raw_error if isinstance(raw_error, str) and raw_error else "StaleAuditEvidence"
        return {**UnavailableAudit(error_type=error_type).to_dict(), **base}
    if (
        audit.get("evidence", "messages") != definition.evidence
        or audit["deterministic_choice"] not in definition.question.options
    ):
        return {**UnavailableAudit(error_type="StaleAuditEvidence").to_dict(), **base}
    input_error = _validate_saved_input_text(audit["input"])
    if input_error is not None:
        return {**UnavailableAudit(error_type=input_error).to_dict(), **base}
    return {**PendingAudit().to_dict(), **base}


async def run_decision_audit(
    adapter: DecisionBackend,
    audit: dict[str, Any],
    *,
    config: dict[str, Any],
    base_url: str,
    api_key: str | None = None,
    on_progress: Callable[[AuditPhase], Awaitable[None]] | None = None,
) -> None:
    """Complete captured evidence in place; errors never become scenario failures.

    ``base_url`` is the judge's unredacted URL and is only used for the
    request. The audit records ``config["base_url"]``, which is redacted.
    """

    async def notify(phase: AuditPhase) -> None:
        if on_progress is not None:
            try:
                await on_progress(phase)
            except Exception as exc:  # noqa: BLE001 — progress cannot fail an audit
                logger.warning("Decision audit progress callback failed: %s", type(exc).__name__)

    audit.setdefault("elapsed_ms", 0.0)
    try:
        record = audit_record_from_dict(audit)
    except ValueError:
        return
    if not isinstance(record, PendingAudit):
        if isinstance(record, (CompletedAudit, AbstainedAudit)):
            await notify("reused")
        return
    if record.request_started:
        audit.update(
            UnavailableAudit(
                error_type="AuditInterrupted",
                request_started=True,
            ).to_dict()
        )
        return
    audit.update(model=config["model"], base_url=config["base_url"])
    request_started = False
    started = time.perf_counter()
    try:
        wire = audit["question"]
        question = ChoiceQuestion(instructions=wire["instructions"], options=wire["criteria"])
        payload = {
            "model": config["model"],
            "state": audit["input"],
            "questions": {audit["check_id"]: wire},
        }
        request_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        audit["request_bytes"] = request_bytes
        if request_bytes > MAX_AUDIT_REQUEST_BYTES:
            audit.update(
                UnavailableAudit(error_type="InputTooLarge", request_started=False).to_dict()
            )
            return
        request_started = True
        audit.update(PendingAudit(request_started=True).to_dict())
        await notify("started")
        decision = await asyncio.wait_for(
            adapter.decide(
                model=config["model"],
                state=audit["input"],
                questions={audit["check_id"]: question},
                timeout_seconds=AUDIT_TIMEOUT_SECONDS,
                api_key=api_key,
                base_url=base_url,
            ),
            timeout=AUDIT_TIMEOUT_SECONDS,
        )
        answer = decision.answers[audit["check_id"]]
        if not isinstance(answer, ChoiceAnswer):
            raise ValueError("Expected a choice answer")
        probabilities = dict(answer.probabilities)
        if (
            set(probabilities) != set(question.options)
            or answer.choice not in probabilities
            or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.001)
            or not math.isclose(
                probabilities[answer.choice], max(probabilities.values()), abs_tol=1e-9
            )
        ):
            raise ValueError("Invalid choice probabilities")
        top = max(probabilities.values())
        tied = sum(math.isclose(p, top, abs_tol=1e-9) for p in probabilities.values()) > 1
        abstained = answer.choice == "unclear" or tied
        outcome: AuditRecord = (
            AbstainedAudit(
                choice=answer.choice,
                probabilities=probabilities,
                input_tokens=decision.input_tokens,
                request_started=True,
            )
            if abstained
            else CompletedAudit(
                disagreement=bool(answer.choice != audit["deterministic_choice"]),
                choice=answer.choice,
                probabilities=probabilities,
                input_tokens=decision.input_tokens,
                request_started=True,
            )
        )
        audit.update(outcome.to_dict())
    except Exception as exc:  # noqa: BLE001 — unavailable is not a model failure
        # Exception text may contain credentials or server-echoed input.
        audit.update(
            UnavailableAudit(
                error_type=type(exc).__name__,
                request_started=request_started,
            ).to_dict()
        )
    finally:
        audit["elapsed_ms"] = (time.perf_counter() - started) * 1000
        if request_started and audit["status"] != AuditStatus.PENDING:
            await notify("completed")


async def run_post_run_audits(
    summary: Any,
    report_scenarios: Sequence[ScenarioDefinition],
    judge_config: dict[str, Any],
    *,
    judge_url: str,
    decision_judge_api_key: str | None,
    on_scenario_audit: OnScenarioAudit | None,
    audit_checkpoint: Callable[[ScenarioDefinition, ScenarioResult, int, int], Awaitable[None]]
    | None,
    selected_audit_fn: Callable[
        [ScenarioDefinition, DecisionJudgeSet], AnswerAuditDefinition | None
    ],
    build_adapter_fn: Callable[[], Any],
    run_audit_fn: Callable[..., Awaitable[None]] = run_decision_audit,
    concurrency: int = 1,
) -> None:
    """Audit pending scenarios after benchmark execution finishes."""
    scenario_by_id = {s.id: s for s in report_scenarios}
    audit_results = [
        (result, definition)
        for result in summary.scenario_results
        if (
            definition := selected_audit_fn(scenario_by_id[result.scenario_id], judge_config["set"])
        )
        is not None
    ]
    if not audit_results:
        return
    judge = build_adapter_fn()
    try:

        async def _audit_one(
            index: int, result: ScenarioResult, definition: AnswerAuditDefinition
        ) -> None:
            if result.decision_audit is None:
                result.decision_audit = {
                    **UnavailableAudit(error_type="NoEvaluationEvidence").to_dict(),
                    **audit_metadata(definition),
                }
            else:
                result.decision_audit = refresh_saved_audit(result.decision_audit, definition)
            scenario = scenario_by_id[result.scenario_id]
            await run_audit_fn(
                judge,
                result.decision_audit,
                config=judge_config,
                base_url=judge_url,
                api_key=decision_judge_api_key,
                on_progress=(
                    partial(on_scenario_audit, scenario, result)
                    if on_scenario_audit is not None
                    else None
                ),
            )
            if audit_checkpoint is not None:
                await audit_checkpoint(scenario, result, index, len(audit_results))

        if concurrency <= 1:
            for index, (result, definition) in enumerate(audit_results):
                await _audit_one(index, result, definition)
        else:
            sem = asyncio.Semaphore(concurrency)

            async def _bounded(
                index: int, result: ScenarioResult, definition: AnswerAuditDefinition
            ) -> None:
                async with sem:
                    await _audit_one(index, result, definition)

            await asyncio.gather(
                *(
                    _bounded(index, result, definition)
                    for index, (result, definition) in enumerate(audit_results)
                )
            )
    finally:
        try:
            await judge.aclose()
        except Exception as exc:  # noqa: BLE001 — cleanup cannot fail a run
            logger.warning("Could not close decision judge: %s", type(exc).__name__)
