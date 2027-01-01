"""Shared numeric range validators for CLI flags and programmatic runs."""

from __future__ import annotations

import math
from typing import Any


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def validate_finite_non_negative(value: Any, label: str) -> None:
    """Require *value* to be a finite real number ``>= 0``."""
    if not _is_finite_number(value) or value < 0:
        raise ValueError(f"{label} must be a finite number >= 0, got {value!r}")


def validate_finite_positive(value: Any, label: str) -> None:
    """Require *value* to be a finite real number ``> 0``."""
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{label} must be a finite number greater than 0, got {value!r}")


def validate_unit_interval(value: Any, label: str) -> None:
    """Require *value* to be a finite real number in ``[0, 1]``."""
    if not _is_finite_number(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{label} must be between 0 and 1, got {value!r}")


def validate_open_zero_unit_interval(value: Any, label: str) -> None:
    """Require *value* to be a finite real number in ``(0, 1]``."""
    if not _is_finite_number(value) or not (0.0 < value <= 1.0):
        raise ValueError(f"{label} must be in (0, 1], got {value!r}")


def validate_sampling_ranges(
    *,
    temperature: Any = None,
    top_p: Any = None,
    min_p: Any = None,
    timeout: Any = None,
    repeat_penalty: Any = None,
    temperature_label: str = "--temperature",
    top_p_label: str = "--top-p",
    min_p_label: str = "--min-p",
    timeout_label: str = "--timeout",
    repeat_penalty_label: str = "--repeat-penalty",
) -> None:
    """Validate optional sampling and timeout options using caller-supplied labels."""
    if temperature is not None:
        validate_finite_non_negative(temperature, temperature_label)
    if top_p is not None:
        validate_open_zero_unit_interval(top_p, top_p_label)
    if min_p is not None:
        validate_unit_interval(min_p, min_p_label)
    if timeout is not None:
        validate_finite_positive(timeout, timeout_label)
    if repeat_penalty is not None:
        validate_finite_positive(repeat_penalty, repeat_penalty_label)
