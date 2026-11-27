"""The agent loop.

A run alternates model calls and tool calls until the model answers without requesting a
tool. State lives in the database, not in this process: the transcript is saved after every
step, so if the worker dies the next worker to claim the run resumes from the last saved
point instead of starting over.

The one case that cannot be resumed blindly is a tool call that was started but never
recorded as finished. For idempotent tools the call is simply repeated. For tools with side
effects the engine does not guess: it tells the model the outcome is unknown and leaves the
decision (check first, ask the user, or stop) to the conversation.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agentrun.config import Settings
from agentrun.db import Run, utcnow
from agentrun.llm.base import ModelClient, PermanentModelError, ToolCall, TransientModelError
from agentrun.store import LeaseLost, Store
from agentrun.tools.registry import ToolContext, ToolRegistry

log = logging.getLogger("agentrun.engine")

UNKNOWN_OUTCOME = (
    "The previous attempt at this call was interrupted and its outcome is unknown. "
    "It was not retried automatically because {tool} has side effects. "
    "Verify the current state before calling it again."
)


def pending_tool_calls(transcript: list[dict[str, Any]]) -> list[ToolCall]:
    """Tool calls in the last assistant message that have no results yet."""
    if not transcript or transcript[-1].get("role") != "assistant":
        return []
    content = transcript[-1].get("content")
    if not isinstance(content, list):
        return []
    return [
        ToolCall(id=b["id"], name=b["name"], input=b.get("input"))
        for b in content
        if isinstance(b, dict) and b.get("type") == "tool_use"
    ]


class Engine:
    def __init__(
        self,
        store: Store,
        registry: ToolRegistry,
        model: ModelClient,
        settings: Settings,
    ) -> None:
        self.store = store
        self.registry = registry
        self.model = model
        self.settings = settings

    async def execute(self, run: Run, worker_id: str) -> None:
        try:
            await self._execute(run, worker_id)
        except LeaseLost:
            log.warning("lease lost, abandoning run", extra={"run_id": run.id, "worker": worker_id})

    async def _execute(self, run: Run, worker_id: str) -> None:
        if run.attempts > self.settings.max_attempts:
            await self.store.fail(run.id, worker_id, f"gave up after {run.attempts - 1} attempts")
            return

        transcript: list[dict[str, Any]] = list(run.transcript)
        steps = run.steps_taken
        tools = self.registry.definitions()

        while True:
            calls = pending_tool_calls(transcript)
            if calls:
                results = await self._run_tools(run, worker_id, calls)
                transcript.append({"role": "user", "content": results})
                await self.store.save_progress(
                    run.id, worker_id, transcript=transcript, steps_taken=steps
                )
                continue

            if steps >= run.max_steps:
                await self.store.fail(run.id, worker_id, f"step limit of {run.max_steps} reached")
                return

            steps += 1
            started = utcnow()
            step_id = await self.store.start_step(
                run.id,
                worker_id,
                kind="model",
                name=self.model.name,
                attempt=run.attempts,
                request={"message_count": len(transcript), "tools": [t["name"] for t in tools]},
            )
            try:
                turn = await self.model.complete(
                    system=run.system_prompt, messages=transcript, tools=tools
                )
            except TransientModelError as exc:
                await self.store.finish_step(
                    step_id, status="failed", started=started, error=str(exc)
                )
                delay = self.settings.retry_backoff_seconds * 2 ** (run.attempts - 1)
                await self.store.requeue(run.id, worker_id, delay_seconds=delay, error=str(exc))
                return
            except PermanentModelError as exc:
                await self.store.finish_step(
                    step_id, status="failed", started=started, error=str(exc)
                )
                await self.store.fail(run.id, worker_id, f"model error: {exc}")
                return

            await self.store.finish_step(
                step_id,
                status="succeeded",
                started=started,
                response={
                    "model": turn.model,
                    "stop_reason": turn.stop_reason,
                    "content": turn.content,
                    "usage": {
                        "input_tokens": turn.input_tokens,
                        "output_tokens": turn.output_tokens,
                    },
                },
            )
            transcript.append({"role": "assistant", "content": turn.content})
            await self.store.save_progress(
                run.id,
                worker_id,
                transcript=transcript,
                steps_taken=steps,
                input_tokens=turn.input_tokens,
                output_tokens=turn.output_tokens,
            )

            if turn.stop_reason == "refusal":
                await self.store.fail(run.id, worker_id, "the model declined this request")
                return
            if not turn.tool_calls:
                if turn.stop_reason == "max_tokens":
                    await self.store.fail(run.id, worker_id, "response truncated at max_tokens")
                    return
                await self.store.succeed(run.id, worker_id, turn.text)
                return

    async def _run_tools(
        self, run: Run, worker_id: str, calls: list[ToolCall]
    ) -> list[dict[str, Any]]:
        previous = await self.store.tool_steps(run.id, [c.id for c in calls])
        # All results go back in one user message, in the order the model asked for them.
        return list(
            await asyncio.gather(
                *(self._run_tool(run, worker_id, c, previous.get(c.id)) for c in calls)
            )
        )

    async def _run_tool(
        self, run: Run, worker_id: str, call: ToolCall, previous: Any
    ) -> dict[str, Any]:
        if previous is not None and previous.status in ("succeeded", "failed", "unknown"):
            # Finished before the crash but the transcript was not saved: reuse the result.
            response = previous.response or {}
            return _result(
                call.id,
                response.get("content", previous.error or ""),
                response.get("is_error", True),
            )

        tool = self.registry.get(call.name)
        if previous is not None and previous.status == "started" and tool and not tool.idempotent:
            message = UNKNOWN_OUTCOME.format(tool=call.name)
            await self.store.mark_step(previous.id, "unknown", message)
            return _result(call.id, message, True)

        started = utcnow()
        step_id = await self.store.start_step(
            run.id,
            worker_id,
            kind="tool",
            name=call.name,
            attempt=run.attempts,
            tool_use_id=call.id,
            request={"input": call.input},
        )
        outcome = await self.registry.execute(
            call.name, call.input, ToolContext(run_id=run.id, tool_use_id=call.id, attempt=1)
        )
        await self.store.finish_step(
            step_id,
            status="succeeded" if outcome.ok else "failed",
            started=started,
            response={
                "content": outcome.content,
                "is_error": not outcome.ok,
                "attempts": outcome.attempts,
            },
            error=None if outcome.ok else f"{outcome.error_kind}: {outcome.content}",
        )
        return _result(call.id, outcome.content, not outcome.ok)


def _result(tool_use_id: str, content: str, is_error: bool) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block
