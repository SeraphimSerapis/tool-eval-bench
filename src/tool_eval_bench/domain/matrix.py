"""Pure domain model, parsing, and planning for parameter matrix sweeps.

Zero file I/O: YAML/JSON loading lives in ``application/matrix.py`` so this
module stays deterministic, pure, and strictly within the ``domain`` layer.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from tool_eval_bench.domain.effort import normalize_effort
from tool_eval_bench.domain.models import DEFAULT_REQUEST_TIMEOUT_SECONDS

#: Hard default cell cap to guard against combinatorial explosion.
DEFAULT_MAX_MATRIX_CELLS = 24

#: Keys allowed inside repeatable ``--matrix-cell`` / ``--cell`` specs.
ALLOWED_CELL_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "temperature",
        "effort",
        "max_tokens",
        "timeout",
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "seed",
    }
)

#: Keys allowed in a ``cells`` entry or ``defaults`` of a ``--matrix-file``.
ALLOWED_FILE_CELL_KEYS: frozenset[str] = ALLOWED_CELL_KEYS | {"backend_kwargs"}

#: Keys allowed under ``axes`` in a ``--matrix-file``.
ALLOWED_AXIS_KEYS: frozenset[str] = ALLOWED_CELL_KEYS - {"name"}

#: Top-level keys allowed in a v1 ``--matrix-file`` document.
ALLOWED_FILE_TOP_KEYS: frozenset[str] = frozenset({"defaults", "axes", "cells"})

#: Stable display/pivot order for cell dimensions.
DIMENSION_ORDER: tuple[str, ...] = (
    "temperature",
    "effort",
    "max_tokens",
    "timeout",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "seed",
    "backend_kwargs",
)

_PLURAL_AXIS_HINTS: dict[str, str] = {
    "temperatures": "temperature",
    "efforts": "effort",
    "timeouts": "timeout",
    "seeds": "seed",
}

CellStatus = Literal["completed", "rejected", "error", "interrupted"]


class MatrixCellStatus(StrEnum):
    """Explicit execution status enum for matrix sweep cells."""

    COMPLETED = "completed"
    REJECTED = "rejected"
    ERROR = "error"
    INTERRUPTED = "interrupted"


_VALID_CELL_STATUSES: frozenset[str] = frozenset(status.value for status in MatrixCellStatus)


# ---------------------------------------------------------------------------
# Strict value validators (reject YAML bool-as-int traps)
# ---------------------------------------------------------------------------


def _parse_strict_int(raw: Any, label: str, *, min_val: int | None = None) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be an integer, got boolean {raw!r}")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"{label} must be an integer, got empty string")
        try:
            val = int(text)
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer, got {raw!r}") from exc
    else:
        raise ValueError(f"{label} must be an integer, got {raw!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} must be at least {min_val}, got {val}")
    return val


def _parse_finite_float(
    raw: Any,
    label: str,
    *,
    min_val: float | None = None,
    gt_zero: bool = False,
    max_val: float | None = None,
) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a number, got boolean {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"{label} must be a number, got empty string")
        try:
            val = float(text)
        except ValueError as exc:
            raise ValueError(f"{label} must be a number, got {raw!r}") from exc
    else:
        raise ValueError(f"{label} must be a number, got {raw!r}")
    if not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number, got {raw!r}")
    if gt_zero and val <= 0:
        raise ValueError(f"{label} must be greater than 0, got {val:g}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} must be >= {min_val:g}, got {val:g}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{label} must be <= {max_val:g}, got {val:g}")
    return val


def _validate_cell_field(key: str, raw: Any, *, source: str) -> Any:
    label = f"{source}.{key}"
    if key == "name":
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{label} must be a non-empty string")
        return raw.strip()
    if key == "temperature":
        return _parse_finite_float(raw, label, min_val=0.0)
    if key == "effort":
        return normalize_effort(raw)
    if key == "max_tokens":
        return _parse_strict_int(raw, label, min_val=1)
    if key == "timeout":
        return _parse_finite_float(raw, label, gt_zero=True)
    if key == "top_p":
        return _parse_finite_float(raw, label, gt_zero=True, max_val=1.0)
    if key == "top_k":
        return _parse_strict_int(raw, label, min_val=0)
    if key == "min_p":
        return _parse_finite_float(raw, label, min_val=0.0, max_val=1.0)
    if key == "repeat_penalty":
        return _parse_finite_float(raw, label, gt_zero=True)
    if key == "seed":
        return _parse_strict_int(raw, label)
    if key == "backend_kwargs":
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label} must be an object/mapping, got {type(raw).__name__}")
        return dict(raw)
    raise ValueError(f"Unknown matrix key {key!r} in {source}")


# ---------------------------------------------------------------------------
# CLI & file spec parsers
# ---------------------------------------------------------------------------


def parse_float_list(raw: str, *, flag: str = "--matrix-temperatures") -> list[float]:
    """Parse a comma-separated list of non-negative finite floats."""
    items = [part.strip() for part in raw.split(",")]
    if not raw.strip() or any(not part for part in items):
        raise ValueError(
            f"{flag} must be a comma-separated list of temperatures (e.g. 0.0,0.3,0.7)"
        )
    return [_parse_finite_float(part, flag, min_val=0.0) for part in items]


def parse_effort_list(raw: str, *, flag: str = "--matrix-efforts") -> list[str]:
    """Parse a comma-separated list of effort levels, canonicalizing ``none`` -> ``off``."""
    items = [part.strip() for part in raw.split(",")]
    if not raw.strip() or any(not part for part in items):
        raise ValueError(
            f"{flag} must be a comma-separated list of effort levels (e.g. off,low,high)"
        )
    return [normalize_effort(part) for part in items]


def parse_cell_spec(spec: str) -> dict[str, Any]:
    """Parse one ``--matrix-cell`` / ``--cell`` ``key=value,...`` specification."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("--cell specification cannot be empty")
    parsed: dict[str, Any] = {}
    for raw_pair in spec.split(","):
        pair = raw_pair.strip()
        if not pair:
            raise ValueError(f"Empty item in --cell specification {spec!r}")
        if "=" not in pair:
            raise ValueError(
                f"Invalid --cell entry {pair!r} in {spec!r}; expected key=value "
                "(e.g. 'effort=high,max_tokens=24576,timeout=240')"
            )
        raw_key, raw_val = pair.split("=", 1)
        key = raw_key.strip().lower().replace("-", "_")
        if key not in ALLOWED_CELL_KEYS:
            raise ValueError(
                f"Unknown --cell key {raw_key.strip()!r}. "
                f"Allowed keys: {', '.join(sorted(ALLOWED_CELL_KEYS))}"
            )
        if key in parsed:
            raise ValueError(f"Duplicate key {key!r} inside --cell specification {spec!r}")
        parsed[key] = _validate_cell_field(key, raw_val.strip(), source="--cell")
    return parsed


def parse_matrix_document(
    doc: Any,
) -> tuple[dict[str, Any], dict[str, list[Any]], list[dict[str, Any]]]:
    """Validate a parsed ``--matrix-file`` mapping into ``(defaults, axes, cells)``."""
    if not isinstance(doc, Mapping):
        raise ValueError("Matrix file must contain a YAML/JSON mapping at the top level")
    unknown_top = sorted(set(doc.keys()) - ALLOWED_FILE_TOP_KEYS)
    if unknown_top:
        raise ValueError(
            f"Unsupported top-level key(s) in matrix file: {', '.join(unknown_top)}. "
            f"Allowed keys: {', '.join(sorted(ALLOWED_FILE_TOP_KEYS))}"
        )

    defaults: dict[str, Any] = {}
    raw_defaults = doc.get("defaults")
    if raw_defaults is not None:
        if not isinstance(raw_defaults, Mapping):
            raise ValueError("Matrix file 'defaults' must be a mapping")
        for raw_key, raw_val in raw_defaults.items():
            key = str(raw_key).strip().lower().replace("-", "_")
            if key == "name" or key not in ALLOWED_FILE_CELL_KEYS:
                raise ValueError(
                    f"Unsupported key {raw_key!r} in matrix file 'defaults'. "
                    f"Allowed keys: {', '.join(sorted(ALLOWED_FILE_CELL_KEYS - {'name'}))}"
                )
            defaults[key] = _validate_cell_field(key, raw_val, source="defaults")

    axes: dict[str, list[Any]] = {}
    raw_axes = doc.get("axes")
    if raw_axes is not None:
        if not isinstance(raw_axes, Mapping):
            raise ValueError("Matrix file 'axes' must be a mapping")
        for raw_key, raw_vals in raw_axes.items():
            key = str(raw_key).strip().lower().replace("-", "_")
            if key in _PLURAL_AXIS_HINTS:
                raise ValueError(
                    f"Unknown axis {raw_key!r} in matrix file; use singular '{_PLURAL_AXIS_HINTS[key]}'"
                )
            if key not in ALLOWED_AXIS_KEYS:
                raise ValueError(
                    f"Unsupported axis {raw_key!r} in matrix file. "
                    f"Allowed axes: {', '.join(sorted(ALLOWED_AXIS_KEYS))}"
                )
            if not isinstance(raw_vals, list) or not raw_vals:
                raise ValueError(f"Matrix file axis {key!r} must be a non-empty list")
            axes[key] = [_validate_cell_field(key, v, source=f"axes.{key}") for v in raw_vals]

    cells: list[dict[str, Any]] = []
    raw_cells = doc.get("cells")
    if raw_cells is not None:
        if not isinstance(raw_cells, list) or not raw_cells:
            raise ValueError("Matrix file 'cells' must be a non-empty list of mappings")
        for idx, entry in enumerate(raw_cells, start=1):
            if not isinstance(entry, Mapping) or not entry:
                raise ValueError(f"Matrix file cells[{idx}] must be a non-empty mapping")
            validated: dict[str, Any] = {}
            for raw_key, raw_val in entry.items():
                key = str(raw_key).strip().lower().replace("-", "_")
                if key not in ALLOWED_FILE_CELL_KEYS:
                    raise ValueError(
                        f"Unsupported key {raw_key!r} in matrix file cells[{idx}]. "
                        f"Allowed keys: {', '.join(sorted(ALLOWED_FILE_CELL_KEYS))}"
                    )
                validated[key] = _validate_cell_field(key, raw_val, source=f"cells[{idx}]")
            cells.append(validated)

    if not axes and not cells:
        raise ValueError("Matrix file must define at least one of 'axes' or 'cells'")

    return defaults, axes, cells


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MatrixCellSpec:
    """One resolved parameter cell in a matrix sweep."""

    cell_id: str
    label: str
    name: str | None = None
    temperature: float = 0.0
    effort: str | None = None
    max_tokens: int | None = None
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    seed: int | None = None
    backend_kwargs: dict[str, Any] = field(default_factory=dict)

    def dimension_value(self, key: str) -> Any:
        if key == "timeout":
            return self.timeout_seconds
        return getattr(self, key)

    def logical_key(self) -> str:
        """Canonical identity of all sampling/effort/timeout/backend_kwargs parameters."""
        return json.dumps(
            {
                "temperature": self.temperature,
                "effort": self.effort,
                "max_tokens": self.max_tokens,
                "timeout_seconds": self.timeout_seconds,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "min_p": self.min_p,
                "repeat_penalty": self.repeat_penalty,
                "seed": self.seed,
                "backend_kwargs": self.backend_kwargs,
            },
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass(frozen=True, slots=True)
class MatrixPlan:
    """Validated matrix execution plan ready for dry-run or execution."""

    cells: tuple[MatrixCellSpec, ...]
    varying_keys: tuple[str, ...]
    advisories: tuple[str, ...] = ()
    max_cells: int = DEFAULT_MAX_MATRIX_CELLS
    source: Literal["cli", "file"] = "cli"

    @property
    def has_effort(self) -> bool:
        return any(cell.effort is not None for cell in self.cells)


@dataclass(frozen=True, slots=True)
class MatrixCellMetrics:
    """Aggregated quality, reliability, coverage, and cost metrics for one cell."""

    final_score_mean: float | None
    final_score_stddev: float | None
    final_score_median: float | None
    final_score_ci95: tuple[float, float] | None
    total_points_mean: float | None
    total_points_stddev: float | None
    max_points: int
    rating: str
    pass_at_k: float | None
    pass_hat_k: float | None
    reliability_gap: float | None
    flake_count: int | None
    gradable_scenarios: int
    flaky_scenario_ids: tuple[str, ...]
    safety_passed: bool
    safety_warnings: tuple[str, ...]
    deployability_mean: float | None
    responsiveness_mean: float | None
    median_turn_ms: float | None
    total_tokens_mean: float | None
    completion_tokens_mean: float | None
    excluded_scenario_count: int
    withheld_trials: int
    completion_rate_mean: float
    full_coverage: bool


@dataclass(frozen=True, slots=True)
class CompletedCell:
    """Completed cell outcome with guaranteed aggregated metrics."""

    cell: MatrixCellSpec
    planned_trials: int
    trials_completed: int
    metrics: MatrixCellMetrics
    run_ids: tuple[str, ...] = ()
    report_paths: tuple[str, ...] = ()
    summary_report_path: str | None = None
    error: str | None = None
    http_status: int | None = None
    duration_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class RejectedCell:
    """Server-rejected cell outcome (no scored metrics)."""

    cell: MatrixCellSpec
    planned_trials: int
    trials_completed: int = 0
    run_ids: tuple[str, ...] = ()
    report_paths: tuple[str, ...] = ()
    summary_report_path: str | None = None
    error: str | None = None
    http_status: int | None = None
    duration_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class ErroredCell:
    """Errored cell outcome; may carry partial ``metrics`` from earlier completed trials."""

    cell: MatrixCellSpec
    planned_trials: int
    trials_completed: int
    run_ids: tuple[str, ...] = ()
    report_paths: tuple[str, ...] = ()
    summary_report_path: str | None = None
    metrics: MatrixCellMetrics | None = None
    error: str | None = None
    http_status: int | None = None
    duration_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class InterruptedCell:
    """Interrupted cell outcome; may carry partial ``metrics`` from earlier completed trials."""

    cell: MatrixCellSpec
    planned_trials: int
    trials_completed: int
    run_ids: tuple[str, ...] = ()
    report_paths: tuple[str, ...] = ()
    summary_report_path: str | None = None
    metrics: MatrixCellMetrics | None = None
    error: str | None = None
    http_status: int | None = None
    duration_seconds: float = 0.0


MatrixCellVariant = CompletedCell | RejectedCell | ErroredCell | InterruptedCell


@dataclass(frozen=True, slots=True)
class MatrixCellOutcome:
    """Execution outcome of one cell in a matrix sweep."""

    cell: MatrixCellSpec
    status: CellStatus | MatrixCellStatus
    planned_trials: int
    trials_completed: int
    run_ids: tuple[str, ...] = ()
    report_paths: tuple[str, ...] = ()
    summary_report_path: str | None = None
    metrics: MatrixCellMetrics | None = None
    error: str | None = None
    http_status: int | None = None
    duration_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in _VALID_CELL_STATUSES:
            raise ValueError(
                f"MatrixCellOutcome.status must be one of {sorted(_VALID_CELL_STATUSES)}, got {self.status!r}"
            )
        if self.status == MatrixCellStatus.COMPLETED and self.metrics is None:
            raise ValueError("MatrixCellOutcome(status='completed') requires metrics")
        if self.status == MatrixCellStatus.REJECTED and self.metrics is not None:
            raise ValueError("MatrixCellOutcome(status='rejected') forbids metrics")

    def as_variant(self) -> MatrixCellVariant:
        """Convert this outcome into its typed per-status variant dataclass."""
        status = MatrixCellStatus(self.status)
        if status is MatrixCellStatus.COMPLETED:
            if self.metrics is None:
                raise ValueError("MatrixCellOutcome(status='completed') requires metrics")
            return CompletedCell(
                cell=self.cell,
                planned_trials=self.planned_trials,
                trials_completed=self.trials_completed,
                metrics=self.metrics,
                run_ids=self.run_ids,
                report_paths=self.report_paths,
                summary_report_path=self.summary_report_path,
                error=self.error,
                http_status=self.http_status,
                duration_seconds=self.duration_seconds,
            )
        if status is MatrixCellStatus.REJECTED:
            return RejectedCell(
                cell=self.cell,
                planned_trials=self.planned_trials,
                trials_completed=self.trials_completed,
                run_ids=self.run_ids,
                report_paths=self.report_paths,
                summary_report_path=self.summary_report_path,
                error=self.error,
                http_status=self.http_status,
                duration_seconds=self.duration_seconds,
            )
        if status is MatrixCellStatus.ERROR:
            return ErroredCell(
                cell=self.cell,
                planned_trials=self.planned_trials,
                trials_completed=self.trials_completed,
                run_ids=self.run_ids,
                report_paths=self.report_paths,
                summary_report_path=self.summary_report_path,
                metrics=self.metrics,
                error=self.error,
                http_status=self.http_status,
                duration_seconds=self.duration_seconds,
            )
        return InterruptedCell(
            cell=self.cell,
            planned_trials=self.planned_trials,
            trials_completed=self.trials_completed,
            run_ids=self.run_ids,
            report_paths=self.report_paths,
            summary_report_path=self.summary_report_path,
            metrics=self.metrics,
            error=self.error,
            http_status=self.http_status,
            duration_seconds=self.duration_seconds,
        )


@dataclass(frozen=True, slots=True)
class MatrixHighlights:
    """Best-cell selections separating grade, consistency, and deployability.

    When ``all_failed_safety=True``, ``application.matrix.select_matrix_highlights``
    deliberately still populates ``best_*_cell_id`` from the eligible pool so
    reports can render fallback winners tagged ``[safety-capped]``.
    """

    best_grade_cell_id: str | None = None
    most_consistent_cell_id: str | None = None
    best_deployability_cell_id: str | None = None
    all_failed_safety: bool = False
    partial_coverage_fallback: bool = False
    tradeoff_note: str | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.best_grade_cell_id is None and (
            self.most_consistent_cell_id is not None
            or self.best_deployability_cell_id is not None
            or self.all_failed_safety
            or self.partial_coverage_fallback
        ):
            raise ValueError(
                "MatrixHighlights requires best_grade_cell_id when secondary winners "
                "or fallback/safety flags are set"
            )


# ---------------------------------------------------------------------------
# Auto-labeling & planning
# ---------------------------------------------------------------------------


def format_dimension_token(key: str, value: Any) -> str:
    """Format one parameter value as a compact label token."""
    if key == "temperature":
        return f"t={value:g}"
    if key == "effort":
        return f"effort={value if value is not None else 'default'}"
    if key == "max_tokens":
        return f"tok={value if value is not None else 'default'}"
    if key == "timeout":
        return f"timeout={value:g}s"
    if key == "top_p":
        return f"top_p={value:g}" if value is not None else "top_p=default"
    if key == "top_k":
        return f"top_k={value}" if value is not None else "top_k=default"
    if key == "min_p":
        return f"min_p={value:g}" if value is not None else "min_p=default"
    if key == "repeat_penalty":
        return f"rep={value:g}" if value is not None else "rep=default"
    if key == "seed":
        return f"seed={value}" if value is not None else "seed=none"
    if key == "backend_kwargs":
        if not value:
            return "kwargs=none"
        compact = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return f"kwargs={compact[:40]}"
    return f"{key}={value}"


def _build_cell_label(
    raw: Mapping[str, Any],
    *,
    varying_keys: Sequence[str],
    crossed_axis_keys: Sequence[str],
    unique_names: bool,
) -> str:
    name = raw.get("name")
    if name and unique_names and not crossed_axis_keys:
        return str(name)
    keys = list(crossed_axis_keys) if (name and unique_names) else list(varying_keys)
    parts = [format_dimension_token(key, raw[key]) for key in keys]
    dim_text = " ".join(parts)
    if name:
        return f"{name} ({dim_text})" if dim_text else str(name)
    return dim_text or "default"


def _backend_kwargs_conflicts(
    base_backend_kwargs: Mapping[str, Any],
    swept_keys: set[str],
) -> list[str]:
    """Return human-readable keys in base ``--backend-kwargs`` that collide with swept axes."""
    if not base_backend_kwargs or not swept_keys:
        return []
    conflicts: list[str] = []
    ctk = base_backend_kwargs.get("chat_template_kwargs")
    ctk_map = ctk if isinstance(ctk, Mapping) else {}
    if "temperature" in swept_keys and "temperature" in base_backend_kwargs:
        conflicts.append("temperature")
    if "effort" in swept_keys:
        if "reasoning_effort" in base_backend_kwargs:
            conflicts.append("reasoning_effort")
        if "reasoning_effort" in ctk_map:
            conflicts.append("chat_template_kwargs.reasoning_effort")
        if "enable_thinking" in ctk_map:
            conflicts.append("chat_template_kwargs.enable_thinking")
        if "thinking" in base_backend_kwargs:
            conflicts.append("thinking")
        if "thinkingConfig" in base_backend_kwargs:
            conflicts.append("thinkingConfig")
        out_cfg = base_backend_kwargs.get("output_config")
        if isinstance(out_cfg, Mapping) and "effort" in out_cfg:
            conflicts.append("output_config.effort")
    if "max_tokens" in swept_keys:
        for tok_key in ("max_tokens", "max_completion_tokens", "maxOutputTokens"):
            if tok_key in base_backend_kwargs:
                conflicts.append(tok_key)
    if "top_p" in swept_keys and ("top_p" in base_backend_kwargs or "topP" in base_backend_kwargs):
        conflicts.append("top_p")
    if "top_k" in swept_keys and ("top_k" in base_backend_kwargs or "topK" in base_backend_kwargs):
        conflicts.append("top_k")
    if "min_p" in swept_keys and "min_p" in base_backend_kwargs:
        conflicts.append("min_p")
    if "repeat_penalty" in swept_keys and "repetition_penalty" in base_backend_kwargs:
        conflicts.append("repetition_penalty")
    if "seed" in swept_keys and "seed" in base_backend_kwargs:
        conflicts.append("seed")
    return conflicts


def _value_signature(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def plan_matrix_sweep(
    *,
    temperatures: Sequence[float] | None = None,
    efforts: Sequence[str] | None = None,
    cell_specs: Sequence[Mapping[str, Any]] | None = None,
    matrix_file_doc: Mapping[str, Any] | None = None,
    base_temperature: float = 0.0,
    temperature_explicit: bool = False,
    base_effort: str | None = None,
    base_no_think: bool = False,
    base_max_tokens: int | None = None,
    base_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    base_top_p: float | None = None,
    base_top_k: int | None = None,
    base_min_p: float | None = None,
    base_repeat_penalty: float | None = None,
    base_seed: int | None = None,
    base_backend_kwargs: Mapping[str, Any] | None = None,
    trials: int = 1,
    max_cells: int = DEFAULT_MAX_MATRIX_CELLS,
    scenario_count: int | None = None,
) -> MatrixPlan:
    """Expand and validate a matrix specification into a bounded :class:`MatrixPlan`."""
    if max_cells < 1:
        raise ValueError(f"--matrix-max-cells must be at least 1, got {max_cells}")

    cli_specified = bool(temperatures or efforts or cell_specs)
    if matrix_file_doc is not None and cli_specified:
        raise ValueError(
            "--matrix-file cannot be combined with --matrix-temperatures, "
            "--matrix-efforts, or --matrix-cell"
        )

    defaults: dict[str, Any] = {}
    axes: dict[str, list[Any]] = {}
    explicit_cells: list[dict[str, Any]] = []
    source: Literal["cli", "file"]

    if matrix_file_doc is not None:
        source = "file"
        defaults, axes, explicit_cells = parse_matrix_document(matrix_file_doc)
    else:
        source = "cli"
        if temperatures:
            axes["temperature"] = list(temperatures)
        if efforts:
            axes["effort"] = [normalize_effort(e) for e in efforts]
        if cell_specs:
            explicit_cells = [dict(c) for c in cell_specs]
        if not axes and not explicit_cells:
            raise ValueError(
                "Matrix sweep requires at least one of --temperatures, --efforts, --cell, or --file"
            )

    # Reject overlap between axis keys and explicit cell keys.
    cell_keys_used = {key for entry in explicit_cells for key in entry if key != "name"}
    overlap = sorted(set(axes.keys()) & cell_keys_used)
    if overlap:
        raise ValueError(
            f"Key(s) {', '.join(overlap)} cannot appear in both matrix axes and --cell / cells"
        )

    swept_keys = set(axes.keys()) | cell_keys_used | set(defaults.keys())
    if temperature_explicit and ("temperature" in axes or "temperature" in cell_keys_used):
        raise ValueError(
            "--temperature cannot be combined with swept temperatures "
            "(--matrix-temperatures / matrix file temperature)"
        )
    if base_effort is not None and ("effort" in axes or "effort" in cell_keys_used):
        raise ValueError(
            "--effort cannot be combined with swept efforts (--matrix-efforts / matrix file effort)"
        )

    canonical_base_effort = normalize_effort(base_effort) if base_effort is not None else None
    has_any_effort = (
        canonical_base_effort is not None
        or "effort" in axes
        or "effort" in cell_keys_used
        or "effort" in defaults
    )
    if base_no_think and has_any_effort:
        raise ValueError(
            "--no-think cannot be combined with --effort, --matrix-efforts, "
            "or matrix cells setting effort; use effort=off instead"
        )

    # B4: Reject fixed seed when --trials > 1 in matrix mode (including inside backend_kwargs).
    def _has_seed_in_kwargs(kwargs: Any) -> bool:
        if not isinstance(kwargs, Mapping):
            return False
        if kwargs.get("seed") is not None:
            return True
        gen_cfg = kwargs.get("generationConfig")
        return isinstance(gen_cfg, Mapping) and gen_cfg.get("seed") is not None

    has_any_seed = (
        base_seed is not None
        or "seed" in axes
        or "seed" in cell_keys_used
        or "seed" in defaults
        or _has_seed_in_kwargs(base_backend_kwargs)
        or _has_seed_in_kwargs(defaults.get("backend_kwargs"))
        or any(_has_seed_in_kwargs(entry.get("backend_kwargs")) for entry in explicit_cells)
    )
    if trials > 1 and has_any_seed:
        raise ValueError(
            "--seed (or per-cell seed) cannot be combined with --trials > 1 in matrix mode: "
            "a fixed seed suppresses sampling variance and invalidates Pass@k, Pass^k, "
            "Gap, and flake metrics."
        )

    # Reject base --backend-kwargs setting any key actively swept by the matrix.
    bk_conflicts = _backend_kwargs_conflicts(base_backend_kwargs or {}, swept_keys)
    if bk_conflicts:
        raise ValueError(
            f"Base --backend-kwargs sets swept key(s) ({', '.join(bk_conflicts)}), "
            "which would silently clobber matrix cells. Remove them from --backend-kwargs "
            "or put per-cell overrides in a --matrix-file."
        )

    # Deduplicate each axis and explicit cell profile independently before expanding
    # the Cartesian product. Because axis keys and explicit cell keys are disjoint,
    # logical-key deduplication factors exactly across axes and profiles, letting
    # oversized specs fail fast without materializing all combinations.
    base_row: dict[str, Any] = {
        "name": None,
        "temperature": base_temperature,
        "effort": canonical_base_effort,
        "max_tokens": base_max_tokens,
        "timeout": base_timeout,
        "top_p": base_top_p,
        "top_k": base_top_k,
        "min_p": base_min_p,
        "repeat_penalty": base_repeat_penalty,
        "seed": base_seed,
        "backend_kwargs": {},
    }
    for key, value in defaults.items():
        if key == "backend_kwargs":
            base_row["backend_kwargs"] = dict(value)
        else:
            base_row[key] = value

    axis_keys = [key for key in DIMENSION_ORDER if key in axes]
    unique_axes: list[list[Any]] = []
    for axis_key in axis_keys:
        seen_vals: set[str] = set()
        deduped_vals: list[Any] = []
        for value in axes[axis_key]:
            sig = _value_signature(value)
            if sig not in seen_vals:
                seen_vals.add(sig)
                deduped_vals.append(value)
        unique_axes.append(deduped_vals)

    cell_profiles = explicit_cells if explicit_cells else [{}]
    unique_profiles: list[dict[str, Any]] = []
    seen_profiles: set[str] = set()
    for profile in cell_profiles:
        merged = dict(base_row)
        merged["backend_kwargs"] = dict(base_row["backend_kwargs"])
        for key, value in profile.items():
            if key == "backend_kwargs":
                merged["backend_kwargs"] = {**merged["backend_kwargs"], **value}
            else:
                merged[key] = value
        probe = MatrixCellSpec(
            cell_id="C00",
            label="",
            name=merged["name"],
            temperature=merged["temperature"],
            effort=merged["effort"],
            max_tokens=merged["max_tokens"],
            timeout_seconds=merged["timeout"],
            top_p=merged["top_p"],
            top_k=merged["top_k"],
            min_p=merged["min_p"],
            repeat_penalty=merged["repeat_penalty"],
            seed=merged["seed"],
            backend_kwargs=merged["backend_kwargs"],
        )
        profile_key = probe.logical_key()
        if profile_key not in seen_profiles:
            seen_profiles.add(profile_key)
            unique_profiles.append(merged)

    total_raw_cells = math.prod(len(axes[key]) for key in axis_keys) * len(cell_profiles)
    total_unique_cells = math.prod(len(vals) for vals in unique_axes) * len(unique_profiles)
    dup_count = total_raw_cells - total_unique_cells

    if total_unique_cells > max_cells:
        math_str = f"{total_unique_cells} cells x {trials} trial(s)"
        if scenario_count is not None:
            total_runs = total_unique_cells * trials * scenario_count
            math_str += f" x {scenario_count} scenarios = {total_runs:,} scenario runs"
        raise ValueError(
            f"Matrix sweep expands to {total_unique_cells} cells ({math_str}), "
            f"exceeding --max-cells {max_cells}. Reduce axes, use linked --cell profiles, "
            f"or pass --max-cells {total_unique_cells} to opt in."
        )

    advisories: list[str] = []
    if dup_count:
        advisories.append(
            f"Deduplicated {dup_count} identical cell(s) after normalizing effort aliases."
        )

    deduped_rows: list[dict[str, Any]] = []
    for combo in itertools.product(*unique_axes):
        for profile_row in unique_profiles:
            row = dict(profile_row)
            row["backend_kwargs"] = dict(profile_row["backend_kwargs"])
            for axis_key, axis_val in zip(axis_keys, combo, strict=True):
                row[axis_key] = axis_val
            deduped_rows.append(row)

    # Determine which dimensions vary across cells (for concise auto-labels and pivots).
    varying: list[str] = []
    for key in DIMENSION_ORDER:
        distinct = {_value_signature(row[key]) for row in deduped_rows}
        if len(distinct) > 1:
            varying.append(key)
    if not varying:
        # Single-cell matrix: label by whichever swept keys were explicitly set.
        varying = [key for key in DIMENSION_ORDER if key in swept_keys]

    profile_names = [profile["name"] for profile in cell_profiles if profile.get("name")]
    unique_names = len(profile_names) == len(set(profile_names)) and len(profile_names) == len(
        cell_profiles
    )
    crossed_axis_keys = [key for key in axis_keys if key in varying]

    cells: list[MatrixCellSpec] = []
    greedy_sampling_warned = False
    for idx, row in enumerate(deduped_rows, start=1):
        cell_id = f"C{idx:02d}"
        label = _build_cell_label(
            row,
            varying_keys=varying,
            crossed_axis_keys=crossed_axis_keys,
            unique_names=unique_names,
        )
        cell = MatrixCellSpec(
            cell_id=cell_id,
            label=label,
            name=row["name"],
            temperature=row["temperature"],
            effort=row["effort"],
            max_tokens=row["max_tokens"],
            timeout_seconds=row["timeout"],
            top_p=row["top_p"],
            top_k=row["top_k"],
            min_p=row["min_p"],
            repeat_penalty=row["repeat_penalty"],
            seed=row["seed"],
            backend_kwargs=dict(row["backend_kwargs"]),
        )
        cells.append(cell)
        if (
            not greedy_sampling_warned
            and cell.temperature == 0.0
            and (cell.top_p is not None or cell.top_k is not None or cell.min_p is not None)
        ):
            greedy_sampling_warned = True
            advisories.append(
                "One or more cells combine temperature=0.0 (greedy decoding) with "
                "top_p/top_k/min_p; truncation parameters usually have no effect at temperature 0."
            )

    return MatrixPlan(
        cells=tuple(cells),
        varying_keys=tuple(varying),
        advisories=tuple(advisories),
        max_cells=max_cells,
        source=source,
    )
