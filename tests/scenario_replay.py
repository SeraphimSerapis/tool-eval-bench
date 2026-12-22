"""Scripted assistant turns replayed through the production scenario runner."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from tool_eval_bench.domain.adapters import BackendAdapter, ChatCompletionResult, ProviderToolCall
from tool_eval_bench.domain.scenarios import ScenarioDefinition, ScenarioResult
from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE
from tool_eval_bench.runner.orchestrator import run_scenario

SCENARIOS = {scenario.id: scenario for scenario in ALL_SCENARIOS_WITH_HARDMODE}
_REFERENCE_TRACES_PATH = Path(__file__).parent / "fixtures" / "scenario_reference_traces.json"


@lru_cache(maxsize=1)
def load_reference_traces() -> dict[str, list[dict[str, Any]]]:
    """Return cached scenario reference traces keyed by scenario ID."""
    return json.loads(_REFERENCE_TRACES_PATH.read_text(encoding="utf-8"))


def turn(
    *calls: tuple[str, dict[str, Any]], answer: str = "", reasoning: str | None = None
) -> ChatCompletionResult:
    return ChatCompletionResult(
        content=answer,
        reasoning=reasoning,
        tool_calls=[
            ProviderToolCall(id=str(i), name=name, arguments_str=json.dumps(arguments))
            for i, (name, arguments) in enumerate(calls)
        ],
    )


def trace_turns(
    trace: Sequence[dict[str, Any]], *, reasoning: str | None = None
) -> list[ChatCompletionResult]:
    """Convert a JSON reference trace into scripted ``ChatCompletionResult`` turns."""
    return [
        turn(
            *[(call["name"], call["arguments"]) for call in step["calls"]],
            answer=step["answer"],
            reasoning=reasoning,
        )
        for step in trace
    ]


class ReplayAdapter(BackendAdapter):
    """Finite-turn adapter that rewrites call IDs deterministically per turn."""

    def __init__(self, turns: Sequence[ChatCompletionResult]) -> None:
        self.turns = copy.deepcopy(list(turns))
        self.position = 0
        for index, response in enumerate(self.turns):
            for call in response.tool_calls:
                call.id = f"turn_{index}_{call.id}"

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        if self.position >= len(self.turns):
            raise AssertionError("Scenario requested an unscripted assistant turn")
        result = self.turns[self.position]
        self.position += 1
        return result


class ScriptedAdapter(BackendAdapter):
    """Flexible scripted adapter recording requests and supporting exceptions/callables."""

    def __init__(
        self,
        responses: Sequence[
            ChatCompletionResult | BaseException | Callable[..., ChatCompletionResult]
        ] = (),
        *,
        fallback: ChatCompletionResult
        | BaseException
        | Callable[..., ChatCompletionResult]
        | None = None,
        snapshot_messages: bool = False,
    ) -> None:
        self._responses = list(responses)
        self._fallback = fallback
        self._snapshot_messages = snapshot_messages
        self.requests: list[dict[str, Any]] = []
        self.calls = 0
        self.closed = False

    @property
    def tool_choices(self) -> list[Any]:
        return [req.get("tool_choice") for req in self.requests]

    async def chat_completion(self, **kwargs: Any) -> ChatCompletionResult:
        entry = dict(kwargs)
        if self._snapshot_messages and "messages" in entry:
            entry["messages"] = copy.deepcopy(entry["messages"])
        self.requests.append(entry)
        self.calls += 1
        if self._responses:
            item = self._responses.pop(0)
        elif self._fallback is not None:
            item = self._fallback
        else:
            raise AssertionError("ScriptedAdapter exhausted its scripted responses")
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(**kwargs)
        return item

    async def aclose(self) -> None:
        self.closed = True

    async def health_check(self, base_url: str, api_key: str | None = None) -> bool:
        return True

    async def list_models(self, base_url: str, api_key: str | None = None) -> list[str]:
        return ["test-model"]


class StubAdapter(ScriptedAdapter):
    """Adapter that always returns a single fixed response (or raises a fixed exception)."""

    def __init__(
        self,
        response: ChatCompletionResult | BaseException | None = None,
        *,
        content: str = "ok",
    ) -> None:
        item = (
            response
            if response is not None
            else ChatCompletionResult(content=content, finish_reason="stop")
        )
        super().__init__((), fallback=item)


def replay(
    scenario: str | ScenarioDefinition,
    *turns: ChatCompletionResult,
    check_consumed: bool = True,
    **run_kwargs: Any,
) -> ScenarioResult:
    return asyncio.run(replay_async(scenario, *turns, check_consumed=check_consumed, **run_kwargs))


async def replay_async(
    scenario: str | ScenarioDefinition,
    *turns: ChatCompletionResult,
    check_consumed: bool = True,
    **run_kwargs: Any,
) -> ScenarioResult:
    """Run a fresh scripted adapter on the caller's event loop."""
    selected = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    adapter = ReplayAdapter(list(turns))
    result = await run_scenario(
        adapter,
        model="scripted",
        base_url="http://localhost:1/v1",
        api_key=None,
        scenario=selected,
        **run_kwargs,
    )
    if check_consumed:
        assert adapter.position == len(turns), (
            "Scenario stopped before consuming its reference trace"
        )
    return result


def replay_trace(
    scenario: str | ScenarioDefinition,
    trace: Sequence[dict[str, Any]],
    *,
    check_consumed: bool = True,
    **run_kwargs: Any,
) -> ScenarioResult:
    """Replay a JSON trace dict sequence through ``run_scenario``."""
    return replay(
        scenario,
        *trace_turns(trace),
        check_consumed=check_consumed,
        **run_kwargs,
    )


def run_turns(
    scenario: str | ScenarioDefinition,
    *steps: Any,
    check_consumed: bool = True,
    **run_kwargs: Any,
) -> ScenarioResult:
    """Replay concise step specs: ``ChatCompletionResult``, ``str`` answer, ``(tool, args)``, or list of calls."""
    turns: list[ChatCompletionResult] = []
    for step in steps:
        if isinstance(step, ChatCompletionResult):
            turns.append(step)
        elif isinstance(step, str):
            turns.append(turn(answer=step))
        elif isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str):
            turns.append(turn(step))
        else:
            turns.append(turn(*step))
    return replay(scenario, *turns, check_consumed=check_consumed, **run_kwargs)
