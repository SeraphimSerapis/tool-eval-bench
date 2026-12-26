"""Read queries against stored runs.

The delivery layer renders history, diffs, and leaderboards; it does not open
the database to do it.  Every function here owns the repository's lifetime, so
a caller cannot leave a WAL connection behind by returning early.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.models import RUN_STATUS_COMPLETED
from tool_eval_bench.storage import db

# The CLI scopes one invocation's session with these; it may not import storage.
invocation_session = db.invocation_session
current_session_id = db.current_session_id


def _repository() -> db.RunRepository:
    """Open a repository, resolving the class at call time.

    Bound per call rather than at import so a test that patches
    ``storage.db.RunRepository`` reaches these queries.
    """
    return db.RunRepository()


def database_exists() -> bool:
    """Whether the run database exists, checked without creating it.

    Opening a repository creates ``data/benchmarks.sqlite``, so a read-only
    command such as ``card`` checks this first to leave an empty directory
    empty.  The path resolves as it does for the repository, from the current
    working directory at call time.
    """
    return Path(db._default_db_path()).is_file()


def recent_runs(
    limit: int = 15,
    *,
    model: str | None = None,
    run_type: str | None = None,
    status: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent runs, newest first.

    The filters narrow the query before ``limit`` applies, so a search finds an
    old run rather than only matches among the newest ``limit`` rows.
    """
    filters = {
        key: value
        for key, value in (
            ("model", model),
            ("run_type", run_type),
            ("status", status),
            ("search", search),
        )
        if value
    }
    with closing(_repository()) as repo:
        return repo.list(limit=limit, **filters)


def recent_run_summaries(
    limit: int = 15,
    *,
    model: str | None = None,
    run_type: str | None = None,
    status: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Return lightweight run rows without loading tool_eval scenario arrays."""
    filters = {
        key: value
        for key, value in (
            ("model", model),
            ("run_type", run_type),
            ("status", status),
            ("search", search),
        )
        if value
    }
    with closing(_repository()) as repo:
        return repo.list_web_summaries(limit=limit, **filters)


def recent_leaderboard_runs(limit: int = 500) -> list[dict[str, Any]]:
    """Return completed tool_eval runs with compact leaderboard score summaries."""
    with closing(_repository()) as repo:
        return repo.list_leaderboard_summaries(limit=limit)


def leaderboard_freshness(
    limit: int = 500,
) -> tuple[int, str | None, str | None, int, int | None]:
    """Return a covering-index cache-validation fingerprint for completed tool_eval runs."""
    with closing(_repository()) as repo:
        return repo.leaderboard_freshness(limit=limit)


def get_run(run_id: str, *, include_traces: bool = True) -> dict[str, Any] | None:
    """Return one stored run, or ``None`` when the id is unknown."""
    with closing(_repository()) as repo:
        return repo.get(run_id, include_traces=include_traces)


def get_scenario_trace(run_id: str, scenario_id: str) -> str | None:
    """Return one scenario's externalized raw trace, or ``None`` when absent."""
    with closing(_repository()) as repo:
        return repo.get_scenario_trace(run_id, scenario_id)


def get_runs(
    run_ids: Sequence[str],
    *,
    include_traces: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return stored runs matching *run_ids*, keyed by run ID, over one connection."""
    unique_ids = list(dict.fromkeys(run_ids))
    if not unique_ids:
        return {}
    with closing(_repository()) as repo:
        return repo.get_many(unique_ids, include_traces=include_traces)


def resolve_run(
    run_id: str,
    *,
    run_type: str | None = None,
    status: str | None = None,
    include_traces: bool = True,
) -> tuple[str, dict[str, Any]] | None:
    """Resolve a run id, accepting ``latest`` for the most recent run.

    Returns the resolved id alongside the run, or ``None`` when nothing
    matches, so a caller can tell "no runs at all" from "no such run" by
    checking which id it asked for. ``run_type`` and ``status`` narrow what
    ``latest`` may resolve to; an explicit id is returned as stored.
    """
    with closing(_repository()) as repo:
        if run_id.lower() == "latest":
            run = (
                repo.get_latest(run_type=run_type, status=status)
                if include_traces
                else repo.get_latest(run_type=run_type, status=status, include_traces=False)
            )
            return (run["run_id"], run) if run else None
        run = repo.get(run_id) if include_traces else repo.get(run_id, include_traces=False)
        return (run_id, run) if run else None


def scenario_results(run_id: str, *, include_traces: bool = False) -> list[dict[str, Any]] | None:
    """Return one run's per-scenario results, or ``None`` when the id is unknown.

    Traces are excluded by default: a diff reads points, status, and duration,
    and rehydrating raw logs for that costs a multi-megabyte read per run.
    """
    with closing(_repository()) as repo:
        return repo.get_scenario_results(run_id, include_traces=include_traces)


def _get_run_with_checkpoints(
    repo: Any, run_id: str, *, include_traces: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Read a run and its checkpoints from one snapshot when supported.

    Omits ``include_traces`` when ``True`` (matching ``resolve_run``) so legacy
    doubles whose ``get`` or ``get_with_checkpoints`` accepts only ``run_id``
    remain compatible. Falls back to separate ``get`` and ``get_checkpoints``
    calls only when ``get_with_checkpoints`` is absent; because those two reads
    are not atomic, if the first read saw a non-completed row and checkpoints
    are already empty, re-read the run row once so a concurrent finalization
    does not surface a stale status alongside cleared checkpoints.
    """
    kwargs: dict[str, bool] = {} if include_traces else {"include_traces": False}
    if "get_with_checkpoints" in dir(repo):
        return repo.get_with_checkpoints(run_id, **kwargs)
    run = repo.get(run_id, **kwargs)
    if run is None:
        return None
    checkpoints = repo.get_checkpoints(run_id)
    if not checkpoints and run.get("status") != RUN_STATUS_COMPLETED:
        refreshed = repo.get(run_id, **kwargs)
        if refreshed is not None and refreshed.get("status") == RUN_STATUS_COMPLETED:
            return refreshed, []
    return run, checkpoints


def resume_state(run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return a run and its checkpoints, for deciding whether it can resume."""
    with closing(_repository()) as repo:
        return _get_run_with_checkpoints(repo, run_id, include_traces=True)


def run_progress(
    run_id: str, *, include_traces: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return a run row and its checkpoints, for watching a run in progress.

    Traces are off by default because a live view polls this every second and
    needs only statuses and points.
    """
    with closing(_repository()) as repo:
        return _get_run_with_checkpoints(repo, run_id, include_traces=include_traces)


def persist_run(run_data: dict[str, Any]) -> None:
    """Write a completed run, surfacing mandatory-storage failures to the caller."""
    with _repository() as repo:
        repo.upsert_scenario_run(run_data)


def session_runs(session_id: str) -> list[dict[str, Any]]:
    """Return every run one CLI invocation stored, oldest first, without traces.

    Each dict is shaped like ``RunRepository.get()`` output, which includes
    ``session_id``.  An unknown id returns an empty list.
    """
    with closing(_repository()) as repo:
        return repo.list_session(session_id)


def session_run_summaries(
    session_id: str, *, exclude_run_id: str | None = None
) -> list[dict[str, Any]]:
    """Return lightweight session sibling rows without tool_eval blobs or config."""
    with closing(_repository()) as repo:
        return repo.list_session_summaries(session_id, exclude_run_id=exclude_run_id)


def latest_session_id(
    *,
    model: str | None = None,
    run_types: Collection[str] | None = None,
    statuses: Collection[str] | None = None,
) -> str | None:
    """Return the newest session with at least one run matching every filter.

    ``model`` matches the stored ``model`` column exactly or as its trailing
    path segments, so ``Qwen3-32B`` finds ``Qwen/Qwen3-32B``.  ``run_types``
    and ``statuses`` filter on ``run_type`` and ``status``.  ``None`` skips a
    filter and an empty collection matches nothing.  Returns ``None`` when no
    run qualifies, for example in a database written before schema v5.
    """
    with closing(_repository()) as repo:
        return repo.latest_session_id(model=model, run_types=run_types, statuses=statuses)


def resolve_session_prefix(prefix: str) -> str | None:
    """Resolve a full session id, or a unique prefix of at least six characters.

    ``history`` shows the first eight characters, which is enough to type.
    Returns ``None`` when nothing matches or the prefix is too short.

    Raises:
        ValueError: when the prefix matches more than one session.
    """
    with closing(_repository()) as repo:
        return repo.resolve_session_prefix(prefix)
