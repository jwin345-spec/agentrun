"""Tool registry.

The model can only *request* a tool. Whether anything runs is decided here: the tool must
exist, its arguments must pass the declared schema, and execution is bounded by a timeout,
a retry policy and an output size limit. Anything the model sends is treated as untrusted
input.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError


class RetryableToolError(Exception):
    """Raised by a handler for transient failures (timeouts, 5xx from a dependency)."""


class ToolInputError(Exception):
    """The model asked for a tool that does not exist or sent invalid arguments."""


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Passed to every handler.

    ``idempotency_key`` is stable across retries and worker restarts for the same tool
    call, so a side-effecting handler can pass it to the downstream system and let that
    system deduplicate.
    """

    run_id: str
    tool_use_id: str
    attempt: int

    @property
    def idempotency_key(self) -> str:
        return f"{self.run_id}:{self.tool_use_id}"


Handler = Callable[[Any, ToolContext], Awaitable[Any]]


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Handler
    timeout_seconds: float = 10.0
    max_retries: int = 2
    # Safe to run again with the same input. Non-idempotent tools are never re-executed
    # automatically when the outcome of a previous attempt is unknown.
    idempotent: bool = True

    def schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def to_model_definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.schema()}


@dataclass(slots=True)
class ToolOutcome:
    ok: bool
    content: str
    attempts: int
    error_kind: str | None = None  # unknown_tool | invalid_input | timeout | error


@dataclass(slots=True)
class ToolRegistry:
    max_output_chars: int = 8000
    _tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def definitions(self) -> list[dict[str, Any]]:
        # Sorted so the request prefix is byte-stable between calls (prompt caching).
        return [self._tools[n].to_model_definition() for n in sorted(self._tools)]

    def validate(self, name: str, raw_input: Any) -> tuple[Tool, BaseModel]:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolInputError(
                f"unknown tool {name!r}; available: {', '.join(sorted(self._tools))}"
            )
        if not isinstance(raw_input, dict):
            raise ToolInputError("tool input must be a JSON object")
        try:
            return tool, tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ToolInputError(f"invalid input for {name}: {problems}") from exc

    async def execute(self, name: str, raw_input: Any, ctx: ToolContext) -> ToolOutcome:
        try:
            tool, args = self.validate(name, raw_input)
        except ToolInputError as exc:
            kind = "unknown_tool" if name not in self._tools else "invalid_input"
            return ToolOutcome(ok=False, content=str(exc), attempts=0, error_kind=kind)

        attempt = 0
        while True:
            attempt += 1
            try:
                result = await asyncio.wait_for(
                    tool.handler(args, ToolContext(ctx.run_id, ctx.tool_use_id, attempt)),
                    timeout=tool.timeout_seconds,
                )
                return ToolOutcome(ok=True, content=self._render(result), attempts=attempt)
            except (TimeoutError, RetryableToolError) as exc:
                kind = "timeout" if isinstance(exc, TimeoutError) else "error"
                if not tool.idempotent or attempt > tool.max_retries:
                    message = (
                        f"{name} timed out after {tool.timeout_seconds}s"
                        if kind == "timeout"
                        else f"{name} failed: {exc}"
                    )
                    return ToolOutcome(ok=False, content=message, attempts=attempt, error_kind=kind)
                await asyncio.sleep(min(0.05 * 2**attempt, 1.0))
            except Exception as exc:  # handler bug or permanent failure: report, don't retry
                return ToolOutcome(
                    ok=False,
                    content=f"{name} failed: {type(exc).__name__}: {exc}",
                    attempts=attempt,
                    error_kind="error",
                )

    def _render(self, result: Any) -> str:
        if isinstance(result, BaseModel):
            text = result.model_dump_json()
        elif isinstance(result, str):
            text = result
        else:
            text = json.dumps(result, default=str, sort_keys=True)
        if len(text) > self.max_output_chars:
            omitted = len(text) - self.max_output_chars
            text = f"{text[: self.max_output_chars]}\n[truncated {omitted} characters]"
        return text
