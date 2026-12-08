"""Shared lifecycle dispatch for external benchmark plugins."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from typing import Any

from rich.console import Console

from tool_eval_bench.cli import plugin_accuracy as _plugin_accuracy
from tool_eval_bench.cli import plugin_decision as _plugin_decision
from tool_eval_bench.cli import plugin_needle as _plugin_needle
from tool_eval_bench.cli import plugin_toolscale as _plugin_toolscale
from tool_eval_bench.cli.command_registry import PLUGIN_FLAG_STEMS
from tool_eval_bench.domain.models import RunContext

PluginRunner = Callable[..., None]

_DEFAULT_RUNNERS: dict[str, tuple[Any, str]] = {
    "gsm8k": (_plugin_accuracy, "run_gsm8k_benchmark"),
    "mmlu": (_plugin_accuracy, "run_mmlu_benchmark"),
    "mmlu-pro": (_plugin_accuracy, "run_mmlu_pro_benchmark"),
    "ifeval": (_plugin_accuracy, "run_ifeval_benchmark"),
    "needle": (_plugin_needle, "run_needle_benchmark"),
    "toolscale": (_plugin_toolscale, "run_toolscale_benchmark"),
    "decision": (_plugin_decision, "run_decision_benchmark"),
}


def run_selected_plugins(
    console: Console,
    model: str,
    display_name: str,
    base_url: str,
    api_key: str | None,
    args: argparse.Namespace,
    *,
    runners: Mapping[str, PluginRunner] | None = None,
    extra_params: dict[str, Any] | None,
    output_dir: str | None,
    run_context: RunContext | None,
) -> bool:
    """Run requested plugins in stable order and report an ``only`` stop.

    Plugin implementations retain their benchmark-specific loading, scoring,
    and rendering.  This function owns the common selection/invocation/stop
    lifecycle so combined and plugin-only modes cannot drift apart.
    """
    for name, stem in PLUGIN_FLAG_STEMS.items():
        selected = getattr(args, stem) or getattr(args, f"{stem}_only")
        if not selected:
            continue
        if runners is not None:
            runner = runners[name]
        else:
            mod, attr = _DEFAULT_RUNNERS[name]
            runner = getattr(mod, attr)
        runner(
            console,
            model,
            display_name,
            base_url,
            api_key,
            args,
            extra_params=extra_params,
            output_dir=output_dir,
            run_context=run_context,
        )
        if getattr(args, f"{stem}_only"):
            return True
    return False


__all__ = [
    "PluginRunner",
    "run_selected_plugins",
]
