"""Live run SSE hub and cross-process SQLite checkpoint tailing."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from tool_eval_bench.application.run_queries import run_progress
from tool_eval_bench.cli.held_out import HELD_OUT
from tool_eval_bench.domain.redaction import redact_urls
from tool_eval_bench.domain.scenarios import AuditPhase, ScenarioDefinition, ScenarioResult
from tool_eval_bench.web.sanitize import (
    is_public_scenario_id,
    sanitize_result,
    sanitize_run_for_web,
    stored_held_out_ids,
)

TERMINAL_EVENTS = frozenset({"run_complete", "run_interrupted", "stream_error", "stream_idle"})
_KNOWN_STORED_STATUSES = frozenset({"running", "completed", "interrupted", "failed"})

#: Finished sessions kept for late subscribers; older ones are dropped.
MAX_FINISHED_SESSIONS = 20
#: Per-subscriber SSE event buffer cap so a wedged browser tab cannot grow memory without bound.
MAX_SUBSCRIBER_QUEUE = 1024
#: Seconds between SSE comment frames, so proxies keep the stream open and a
#: dropped client is noticed even when the run is quiet.
HEARTBEAT_SECONDS = 15.0
#: A CLI run that writes no checkpoint for this long probably died without
#: marking itself interrupted; the tail stops instead of polling forever.
IDLE_TIMEOUT_SECONDS = 15 * 60.0

_HEARTBEAT_FRAME = ": keep-alive\n\n"
_PER_SCENARIO_EVENTS = frozenset({"scenario_start", "scenario_turn", "decision_audit"})


class SessionPhase(StrEnum):
    """Explicit lifecycle phase for an in-process live benchmark session."""

    PENDING = "pending"
    RUNNING = "running"
    STOPPING = "stopping"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"


_TERMINAL_PHASES = frozenset({SessionPhase.COMPLETED, SessionPhase.INTERRUPTED})
_ACTIVE_PHASES = frozenset({SessionPhase.PENDING, SessionPhase.RUNNING, SessionPhase.STOPPING})
_ALLOWED_SESSION_TRANSITIONS: dict[SessionPhase, frozenset[SessionPhase]] = {
    SessionPhase.PENDING: frozenset(
        {
            SessionPhase.RUNNING,
            SessionPhase.STOPPING,
            SessionPhase.COMPLETED,
            SessionPhase.INTERRUPTED,
        }
    ),
    SessionPhase.RUNNING: frozenset(
        {SessionPhase.STOPPING, SessionPhase.COMPLETED, SessionPhase.INTERRUPTED}
    ),
    SessionPhase.STOPPING: frozenset({SessionPhase.COMPLETED, SessionPhase.INTERRUPTED}),
    SessionPhase.COMPLETED: frozenset(),
    SessionPhase.INTERRUPTED: frozenset(),
}


class LeaseKind(StrEnum):
    """Mutually exclusive operation lease held on a run ID in the web hub."""

    LIVE = "live"
    RESUMING = "resuming"
    DELETING = "deleting"


@dataclass(frozen=True)
class RunLease:
    """Single active lease record for a run ID."""

    kind: LeaseKind
    session: LiveRunSession | None = None


class SubscriberState(StrEnum):
    """Lifecycle state of a single SSE subscriber queue."""

    ACTIVE = "active"
    OVERFLOWED = "overflowed"
    CLOSED = "closed"


class _SubscriberStream:
    """Bounded SSE subscriber queue with explicit active/overflowed/closed state."""

    def __init__(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self.queue = queue
        self.state = SubscriberState.ACTIVE

    def deliver(self, event: dict[str, Any], *, run_id: str, is_terminal: bool) -> bool:
        """Enqueue *event*, draining stale items on overflow so terminal notices deliver first."""
        if self.state is not SubscriberState.ACTIVE:
            return False
        try:
            self.queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            self.state = SubscriberState.OVERFLOWED
            self._drain()
            notice = (
                event
                if is_terminal
                else {
                    "event": "stream_error",
                    "run_id": run_id,
                    "error": "Subscriber fell behind; reconnect to resync",
                }
            )
            with suppress(asyncio.QueueFull):
                self.queue.put_nowait(notice)
            return False

    def close(self) -> None:
        self.state = SubscriberState.CLOSED

    def _drain(self) -> None:
        while not self.queue.empty():
            with suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()


class TailState(StrEnum):
    """State of the cross-process SQLite checkpoint tail loop."""

    INIT = "init"
    STREAMING = "streaming"
    TERMINAL = "terminal"


def format_sse(event_type: str, data: Mapping[str, Any]) -> str:
    """Format a single Server-Sent Events frame."""
    return f"event: {event_type}\ndata: {json.dumps(dict(data), default=str)}\n\n"


def _run_started_event(
    run_id: str,
    *,
    model: str,
    reviewer_model: str | None,
    backend: str,
    total: int,
    status: str,
    managed: bool,
) -> dict[str, Any]:
    return {
        "event": "run_started",
        "run_id": run_id,
        "model": model,
        "reviewer_model": reviewer_model,
        "backend": backend,
        "total": total,
        "status": status,
        "managed": managed,
    }


def _scenario_result_event(
    run_id: str,
    scenario_id: str | None,
    index: int,
    total: int,
    result: Mapping[str, Any],
    *,
    preserved: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "event": "scenario_result",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "index": index,
        "total": total,
        "result": dict(result),
    }
    if preserved:
        payload["preserved"] = True
    return payload


def _run_complete_event(run_id: str, sanitized: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "event": "run_complete",
        "run_id": run_id,
        "final_score": sanitized.get("final_score"),
        "rating": sanitized.get("rating"),
        "passes": sanitized.get("passes"),
        "partials": sanitized.get("partials"),
        "fails": sanitized.get("fails"),
    }


def _stream_idle_frame(run_id: str, message: str) -> str:
    return format_sse(
        "stream_idle",
        {"event": "stream_idle", "run_id": run_id, "message": message},
    )


@dataclass
class LiveRunSession:
    """In-memory state and subscriber queues for a web-managed benchmark run."""

    run_id: str
    model: str
    backend: str
    total: int
    phase: SessionPhase = SessionPhase.PENDING
    held_out: frozenset[str] = field(default_factory=frozenset)
    index_offset: int = 0
    #: The reviewer a paired run is scored with, or None for a solo run.
    reviewer_model: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    task: asyncio.Task[Any] | None = None
    persisted: bool = True
    _terminal_published: bool = field(default=False, init=False, repr=False)
    _subscriber_streams: dict[asyncio.Queue[dict[str, Any]], _SubscriberStream] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def is_terminal(self) -> bool:
        """Whether the session has reached a terminal phase."""
        return self.phase in _TERMINAL_PHASES

    @property
    def status(self) -> str:
        """Legacy status string derived from ``phase``."""
        if self.phase in _ACTIVE_PHASES:
            return "running"
        return self.phase.value

    @status.setter
    def status(self, value: str) -> None:
        if value == "running":
            if self.phase is SessionPhase.PENDING:
                self.transition(SessionPhase.RUNNING)
            elif self.phase not in _ACTIVE_PHASES:
                raise ValueError(f"Cannot set status 'running' from phase {self.phase}")
        elif value == "completed":
            if self.phase is not SessionPhase.COMPLETED:
                self.transition(SessionPhase.COMPLETED)
        elif value == "interrupted":
            if self.phase is not SessionPhase.INTERRUPTED:
                self.transition(SessionPhase.INTERRUPTED)
        else:
            raise ValueError(f"Unknown session status: {value!r}")

    @property
    def stopping(self) -> bool:
        """Whether cancellation has been requested while the session is still active."""
        return self.phase is SessionPhase.STOPPING

    @stopping.setter
    def stopping(self, value: bool) -> None:
        if value:
            self.request_stop()
        elif self.phase is SessionPhase.STOPPING:
            raise ValueError("Cannot clear stopping once stop has been requested")

    @property
    def is_live(self) -> bool:
        """Whether this server is still executing the run."""
        return not self.is_terminal and self.task is not None and not self.task.done()

    def transition(self, target: SessionPhase) -> None:
        """Advance ``phase`` to *target* if the transition is valid."""
        allowed = _ALLOWED_SESSION_TRANSITIONS[self.phase]
        if target not in allowed:
            raise ValueError(f"Invalid session phase transition: {self.phase} -> {target}")
        self.phase = target

    def attach_task(self, task: asyncio.Task[Any]) -> None:
        """Attach the execution task and transition ``PENDING -> RUNNING``."""
        if self.task is not None and self.task is not task:
            raise RuntimeError(f"Session '{self.run_id}' already has a task attached")
        self.task = task
        if self.phase is SessionPhase.PENDING:
            self.transition(SessionPhase.RUNNING)

    def request_stop(self) -> bool:
        """Move an active session to ``STOPPING``; return False if already stopping or done."""
        if self.phase in {SessionPhase.PENDING, SessionPhase.RUNNING}:
            self.transition(SessionPhase.STOPPING)
            return True
        return False

    def mark_persisted(self) -> None:
        """Record that the run row or final results have been committed to storage."""
        self.persisted = True

    def add_subscriber(self, queue: asyncio.Queue[dict[str, Any]]) -> _SubscriberStream:
        """Register *queue* wrapped in a tracked subscriber stream."""
        stream = _SubscriberStream(queue)
        self.subscribers.add(queue)
        self._subscriber_streams[queue] = stream
        return stream

    def remove_subscriber(self, stream: _SubscriberStream) -> None:
        """Close *stream* and remove it from active subscriber tracking."""
        stream.close()
        self.subscribers.discard(stream.queue)
        self._subscriber_streams.pop(stream.queue, None)

    def publish(self, event: dict[str, Any]) -> None:
        if self._terminal_published or self.is_terminal:
            return
        # Once a scenario has a result, its start, turn, and earlier audit events
        # only matter to a subscriber watching at the time. Dropping them keeps
        # replay history to one result per scenario plus the active one.
        if event.get("event") == "scenario_result":
            sid = event.get("scenario_id")
            self.history = [
                past
                for past in self.history
                if not (
                    past.get("event") in _PER_SCENARIO_EVENTS and past.get("scenario_id") == sid
                )
            ]
        self.history.append(event)
        is_terminal = event.get("event") in TERMINAL_EVENTS
        if is_terminal:
            self._terminal_published = True
        stale_queues = [q for q in self._subscriber_streams if q not in self.subscribers]
        for stale_q in stale_queues:
            self._subscriber_streams.pop(stale_q).close()
        for queue in list(self.subscribers):
            stream = self._subscriber_streams.get(queue)
            if stream is None:
                stream = _SubscriberStream(queue)
                self._subscriber_streams[queue] = stream
            if not stream.deliver(event, run_id=self.run_id, is_terminal=is_terminal):
                self.subscribers.discard(queue)
                self._subscriber_streams.pop(queue, None)


class LiveRunHub:
    """Registry of active and recently finished web-launched benchmark runs."""

    def __init__(self, *, max_finished: int = MAX_FINISHED_SESSIONS) -> None:
        self._sessions: dict[str, LiveRunSession] = {}
        self._leases: dict[str, RunLease] = {}
        self._max_finished = max_finished

    def _active_lease(self, run_id: str) -> RunLease | None:
        lease = self._leases.get(run_id)
        if lease is None:
            return None
        if lease.kind is LeaseKind.LIVE and (lease.session is None or lease.session.is_terminal):
            del self._leases[run_id]
            return None
        return lease

    def _release_live_lease(self, run_id: str, session: LiveRunSession) -> None:
        lease = self._leases.get(run_id)
        if lease is not None and lease.kind is LeaseKind.LIVE and lease.session is session:
            del self._leases[run_id]

    def get(self, run_id: str) -> LiveRunSession | None:
        return self._sessions.get(run_id)

    def lease_kind(self, run_id: str) -> LeaseKind | None:
        """Return the active lease kind for ``run_id``, or None if unleased."""
        lease = self._active_lease(run_id)
        return lease.kind if lease is not None else None

    def is_resuming(self, run_id: str) -> bool:
        return self.lease_kind(run_id) is LeaseKind.RESUMING

    def is_deleting(self, run_id: str) -> bool:
        return self.lease_kind(run_id) is LeaseKind.DELETING

    def claim_resume(self, run_id: str) -> bool:
        """Atomically mark ``run_id`` as resuming; return False if any active lease exists."""
        if self._active_lease(run_id) is not None:
            return False
        self._leases[run_id] = RunLease(LeaseKind.RESUMING)
        return True

    def release_resume(self, run_id: str) -> None:
        lease = self._leases.get(run_id)
        if lease is not None and lease.kind is LeaseKind.RESUMING:
            del self._leases[run_id]

    def delete_conflicts(self, run_ids: Iterable[str]) -> dict[str, LeaseKind]:
        """Map each conflicting ID in *run_ids* to its active lease kind."""
        unique_ids = list(dict.fromkeys(run_ids))
        return {
            rid: lease.kind for rid in unique_ids if (lease := self._active_lease(rid)) is not None
        }

    def claim_delete(self, run_ids: Iterable[str]) -> list[str]:
        """Mark *run_ids* as deleting unless any hold an active lease."""
        unique_ids = list(dict.fromkeys(run_ids))
        conflicts = self.delete_conflicts(unique_ids)
        if conflicts:
            return list(conflicts)
        for rid in unique_ids:
            self._leases[rid] = RunLease(LeaseKind.DELETING)
        return []

    def release_delete(self, run_ids: Iterable[str]) -> None:
        for run_id in run_ids:
            lease = self._leases.get(run_id)
            if lease is not None and lease.kind is LeaseKind.DELETING:
                del self._leases[run_id]

    def active_sessions(self) -> list[LiveRunSession]:
        return [s for s in self._sessions.values() if not s.is_terminal]

    def forget(self, *run_ids: str) -> None:
        """Drop finished sessions when runs are deleted from storage."""
        for run_id in run_ids:
            session = self._sessions.get(run_id)
            if session is not None and not session.is_live and session.is_terminal:
                self._active_lease(run_id)
                del self._sessions[run_id]

    def register(
        self,
        run_id: str,
        *,
        model: str,
        backend: str,
        total: int,
        held_out: frozenset[str] = frozenset(),
        preserved: list[dict[str, Any]] | None = None,
        reviewer_model: str | None = None,
        persisted: bool = True,
    ) -> LiveRunSession:
        """Start a session; ``preserved`` holds sanitized results a resume keeps.

        Replaying preserved results lets a viewer of a resumed run see its true
        progress rather than only the scenarios still to run.
        """
        existing = self._active_lease(run_id)
        if existing is not None:
            if existing.kind is LeaseKind.DELETING:
                raise RuntimeError(f"Cannot register run '{run_id}' while deletion is in progress")
            if existing.kind is LeaseKind.LIVE:
                raise RuntimeError(f"Run '{run_id}' already has an active live session")
        preserved_list = list(preserved or ())
        session = LiveRunSession(
            run_id=run_id,
            model=model,
            backend=backend,
            total=total,
            held_out=held_out,
            index_offset=len(preserved_list),
            reviewer_model=reviewer_model,
            persisted=persisted,
        )
        # Re-registering (a resume) promotes RESUMING -> LIVE and moves the run to the newest position.
        self._sessions.pop(run_id, None)
        self._sessions[run_id] = session
        self._leases[run_id] = RunLease(LeaseKind.LIVE, session=session)
        self._evict_finished()
        session.publish(
            _run_started_event(
                run_id,
                model=model,
                reviewer_model=reviewer_model,
                backend=backend,
                total=total,
                status="running",
                managed=True,
            )
        )
        for index, result in enumerate(preserved_list):
            session.publish(
                _scenario_result_event(
                    run_id, result.get("scenario_id"), index, total, result, preserved=True
                )
            )
        return session

    def _evict_finished(self) -> None:
        finished = [rid for rid, s in self._sessions.items() if s.is_terminal]
        for rid in finished[: max(0, len(finished) - self._max_finished)]:
            self._active_lease(rid)
            del self._sessions[rid]

    def make_callbacks(self, session: LiveRunSession) -> dict[str, Any]:
        """Build orchestrator callbacks that publish sanitized live events."""

        def _is_held_out(scenario: ScenarioDefinition) -> bool:
            return (
                scenario.held_out
                or scenario.id in session.held_out
                or not is_public_scenario_id(scenario.id)
            )

        async def on_scenario_start(scenario: ScenarioDefinition, idx: int, total: int) -> None:
            is_held_out = _is_held_out(scenario)
            session.publish(
                {
                    "event": "scenario_start",
                    "run_id": session.run_id,
                    "scenario_id": scenario.id,
                    "title": HELD_OUT if is_held_out else scenario.title,
                    "category": "held_out" if is_held_out else scenario.category.value,
                    "held_out": is_held_out,
                    "index": session.index_offset + idx,
                    # The session's total, not the orchestrator's: a resume
                    # executes only the remaining subset.
                    "total": session.total,
                }
            )

        async def on_scenario_turn(
            scenario: ScenarioDefinition, turn: int, turn_payload: dict[str, Any]
        ) -> None:
            is_held_out = _is_held_out(scenario)
            session.publish(
                {
                    "event": "scenario_turn",
                    "run_id": session.run_id,
                    "scenario_id": scenario.id,
                    "held_out": is_held_out,
                    "turn": turn,
                    "max_turns": turn_payload.get("max_turns"),
                    "latency_ms": turn_payload.get("latency_ms"),
                    "ttft_ms": turn_payload.get("ttft_ms"),
                    "content": "" if is_held_out else (turn_payload.get("content") or ""),
                    "tool_calls": [] if is_held_out else list(turn_payload.get("tool_calls") or []),
                    "tool_results": (
                        [] if is_held_out else list(turn_payload.get("tool_results") or [])
                    ),
                }
            )

        async def on_scenario_result(
            scenario: ScenarioDefinition, result: ScenarioResult, idx: int, total: int
        ) -> None:
            held = session.held_out | ({scenario.id} if _is_held_out(scenario) else frozenset())
            session.publish(
                _scenario_result_event(
                    session.run_id,
                    scenario.id,
                    session.index_offset + idx,
                    session.total,
                    sanitize_result(result.to_dict(), held),
                )
            )

        async def on_scenario_audit(
            scenario: ScenarioDefinition, result: ScenarioResult, phase: AuditPhase
        ) -> None:
            if not result.was_decision_audited:
                return
            is_held_out = _is_held_out(scenario)
            audit = result.decision_audit or {}
            session.publish(
                {
                    "event": "decision_audit",
                    "run_id": session.run_id,
                    "scenario_id": scenario.id,
                    "phase": phase,
                    "model": audit.get("model"),
                    "status": audit.get("status"),
                    "choice": None if is_held_out else audit.get("choice"),
                    "disagreement": audit.get("disagreement"),
                    "probabilities": None if is_held_out else audit.get("probabilities"),
                }
            )

        return {
            "on_scenario_start": on_scenario_start,
            "on_scenario_turn": on_scenario_turn,
            "on_scenario_result": on_scenario_result,
            "on_scenario_audit": on_scenario_audit,
        }

    def mark_complete(self, run_id: str, run_data: Mapping[str, Any]) -> None:
        session = self._sessions.get(run_id)
        if session is None or session.is_terminal:
            return
        sanitized = sanitize_run_for_web(run_data, include_traces=False)
        session.mark_persisted()
        session.publish(_run_complete_event(run_id, sanitized))
        session.transition(SessionPhase.COMPLETED)
        self._release_live_lease(run_id, session)
        self._evict_finished()

    def mark_interrupted(
        self, run_id: str, reason: str = "interrupted", *, persisted: bool = True
    ) -> None:
        session = self._sessions.get(run_id)
        if session is None or session.is_terminal:
            return
        if persisted:
            session.mark_persisted()
        session.publish(
            {
                "event": "run_interrupted",
                "run_id": run_id,
                # Exception text from httpx quotes the full request URL.
                "reason": redact_urls(reason),
                "persisted": persisted,
            }
        )
        session.transition(SessionPhase.INTERRUPTED)
        self._release_live_lease(run_id, session)
        self._evict_finished()


async def stream_run_events(
    hub: LiveRunHub,
    run_id: str,
    *,
    session: LiveRunSession | None = None,
    poll_interval: float = 1.0,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
    idle_timeout: float = IDLE_TIMEOUT_SECONDS,
    max_polls: int | None = None,
) -> AsyncIterator[str]:
    """Yield SSE frames for *run_id* from the in-memory hub or SQLite checkpoints."""
    resolved = session if session is not None else hub.get(run_id)
    stream = (
        _stream_session(resolved, heartbeat_seconds)
        if resolved is not None
        else _tail_stored_run(
            run_id,
            hub=hub,
            poll_interval=poll_interval,
            heartbeat_seconds=heartbeat_seconds,
            idle_timeout=idle_timeout,
            max_polls=max_polls,
        )
    )
    async for frame in stream:
        yield frame


async def _stream_session(session: LiveRunSession, heartbeat_seconds: float) -> AsyncIterator[str]:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=MAX_SUBSCRIBER_QUEUE)
    stream = session.add_subscriber(queue)
    try:
        for past in list(session.history):
            ev_type = str(past.get("event", "message"))
            yield format_sse(ev_type, past)
            if ev_type in TERMINAL_EVENTS:
                return
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
            except asyncio.TimeoutError:
                yield _HEARTBEAT_FRAME
                continue
            ev_type = str(event.get("event", "message"))
            yield format_sse(ev_type, event)
            if ev_type in TERMINAL_EVENTS:
                return
    finally:
        session.remove_subscriber(stream)


def _unseen_result_frames(
    items: Iterable[Mapping[str, Any]],
    *,
    run_id: str,
    total: int,
    seen: dict[str, str],
    indices: dict[str, int],
    sanitize_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> list[str]:
    frames: list[str] = []
    for raw in items:
        sid = str(raw.get("scenario_id") or "")
        if not sid:
            continue
        item = sanitize_fn(raw) if sanitize_fn is not None else dict(raw)
        sig = json.dumps(item, sort_keys=True, default=str)
        if seen.get(sid) == sig:
            continue
        seen[sid] = sig
        idx = indices.setdefault(sid, len(indices))
        frames.append(
            format_sse("scenario_result", _scenario_result_event(run_id, sid, idx, total, item))
        )
    return frames


async def _tail_stored_run(
    run_id: str,
    *,
    hub: LiveRunHub | None = None,
    poll_interval: float,
    heartbeat_seconds: float,
    idle_timeout: float,
    max_polls: int | None,
) -> AsyncIterator[str]:
    """Follow a run another process is writing, through its SQLite checkpoints."""
    seen_checkpoints: dict[str, str] = {}
    scenario_indices: dict[str, int] = {}
    state = TailState.INIT
    polls = 0
    last_progress = last_frame = time.monotonic()
    while state is not TailState.TERMINAL:
        if hub is not None and (live_session := hub.get(run_id)) is not None:
            async for frame in _stream_session(live_session, heartbeat_seconds):
                yield frame
            state = TailState.TERMINAL
            continue

        # SQLite reads block; keep them off the loop that runs web benchmarks.
        progress = await asyncio.to_thread(run_progress, run_id)
        if progress is None:
            yield format_sse(
                "stream_error", {"event": "stream_error", "error": f"Run '{run_id}' not found"}
            )
            state = TailState.TERMINAL
            continue

        run, checkpoints = progress
        held_out = stored_held_out_ids(run)
        config = run.get("config") or {}
        total = int(config.get("scenario_count") or 0)
        raw_status = run.get("status")
        status = str(raw_status).strip() if raw_status is not None else ""
        if not status:
            status = "completed"
        if status not in _KNOWN_STORED_STATUSES:
            yield format_sse(
                "stream_error",
                {
                    "event": "stream_error",
                    "run_id": run_id,
                    "error": f"Unknown stored run status: {status!r}",
                },
            )
            state = TailState.TERMINAL
            continue

        if state is TailState.INIT:
            state = TailState.STREAMING
            last_frame = time.monotonic()
            reviewer = config.get("reviewer")
            yield format_sse(
                "run_started",
                _run_started_event(
                    run_id,
                    model=run.get("model") or config.get("model", "unknown"),
                    reviewer_model=reviewer.get("model") if isinstance(reviewer, dict) else None,
                    backend=config.get("backend", "unknown"),
                    total=total,
                    status=status,
                    # Owned by another process: this server cannot stop it.
                    managed=False,
                ),
            )

        cp_frames = _unseen_result_frames(
            checkpoints,
            run_id=run_id,
            total=total,
            seen=seen_checkpoints,
            indices=scenario_indices,
            sanitize_fn=lambda cp, ho=held_out: sanitize_result(cp, ho),  # type: ignore[misc]
        )
        if cp_frames:
            last_progress = last_frame = time.monotonic()
            for frame in cp_frames:
                yield frame

        if status == "completed":
            sanitized_run = sanitize_run_for_web(run, include_traces=False)
            results = sanitized_run.get("scores", {}).get("scenario_results", [])
            for frame in _unseen_result_frames(
                results,
                run_id=run_id,
                total=total or len(results),
                seen=seen_checkpoints,
                indices=scenario_indices,
            ):
                yield frame
            yield format_sse("run_complete", _run_complete_event(run_id, sanitized_run))
            state = TailState.TERMINAL
            continue

        if status in {"interrupted", "failed"}:
            yield format_sse(
                "run_interrupted",
                {"event": "run_interrupted", "run_id": run_id, "reason": status},
            )
            state = TailState.TERMINAL
            continue

        now = time.monotonic()
        if now - last_progress >= idle_timeout:
            minutes = round(idle_timeout / 60)
            yield _stream_idle_frame(
                run_id,
                f"No scenario finished in {minutes} min. The run's process may have "
                "exited without marking it interrupted. Reconnect to keep watching.",
            )
            state = TailState.TERMINAL
            continue
        if now - last_frame >= heartbeat_seconds:
            last_frame = now
            yield _HEARTBEAT_FRAME

        polls += 1
        if max_polls is not None and polls >= max_polls:
            yield _stream_idle_frame(
                run_id, "Stream poll limit reached. Reconnect to keep watching."
            )
            state = TailState.TERMINAL
            continue
        await asyncio.sleep(poll_interval)
