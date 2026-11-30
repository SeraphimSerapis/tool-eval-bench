"""Compatibility re-exports for split scenario-loop modules."""

from __future__ import annotations

from tool_eval_bench.runner.orchestrator.batch import (
    _CallbackError,
    _tag_errors,
    _warm_pressure_cache,
    run_all_scenarios,
)
from tool_eval_bench.runner.orchestrator.scenario_runner import (
    _build_error_result,
    _build_transport_error_result,
    _evaluate_and_check_dependencies,
    _request_turn_with_format_fallback,
    _resolve_failure_kind,
    run_scenario,
)
from tool_eval_bench.runner.orchestrator.turn_handlers import (
    _emit_turn_notification,
    _handle_no_tool_turn,
    _handle_tool_calls_turn,
    _notify_turn,
    _record_length_or_loop_stop,
    _ScenarioLoopState,
)

__all__ = [
    "_CallbackError",
    "_ScenarioLoopState",
    "_build_error_result",
    "_build_transport_error_result",
    "_emit_turn_notification",
    "_evaluate_and_check_dependencies",
    "_handle_no_tool_turn",
    "_handle_tool_calls_turn",
    "_notify_turn",
    "_record_length_or_loop_stop",
    "_request_turn_with_format_fallback",
    "_resolve_failure_kind",
    "_tag_errors",
    "_warm_pressure_cache",
    "run_all_scenarios",
    "run_scenario",
]
