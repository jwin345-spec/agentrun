"""A deterministic model for tests and offline demos.

Each script entry is either a final text answer or a list of tool calls. Entries can also be
callables that receive the transcript, so a test can assert on what the engine sent.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agentrun.llm.base import ModelTurn, ToolCall

_ids = itertools.count(1)


@dataclass(frozen=True, slots=True)
class Say:
    text: str


@dataclass(frozen=True, slots=True)
class Call:
    name: str
    input: Any
    id: str | None = None


Step = Say | list[Call] | Exception | Callable[[list[dict[str, Any]]], "Say | list[Call]"]


class ScriptedModel:
    name = "scripted"

    def __init__(self, script: Sequence[Step]) -> None:
        self._script = list(script)
        self.requests: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        self.requests.append([dict(m) for m in messages])
        if not self._script:
            raise AssertionError("ScriptedModel ran out of steps")
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            step = step(messages)
        if isinstance(step, Say):
            return ModelTurn(
                content=[{"type": "text", "text": step.text}],
                stop_reason="end_turn",
                model=self.name,
                input_tokens=10,
                output_tokens=5,
            )
        calls = [
            ToolCall(id=c.id or f"toolu_{next(_ids):04d}", name=c.name, input=c.input) for c in step
        ]
        content = [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls
        ]
        return ModelTurn(
            content=content,
            stop_reason="tool_use",
            model=self.name,
            input_tokens=10,
            output_tokens=5,
            tool_calls=calls,
        )
