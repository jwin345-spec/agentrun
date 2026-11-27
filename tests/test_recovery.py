"""Crash recovery and lease fencing.

These tests stage the database the way a crashed worker would leave it, then let a second
worker claim the run.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from agentrun.db import RunStatus, utcnow
from agentrun.llm.scripted import Call, Say
from agentrun.store import LeaseLost
from tests.conftest import Harness

TICKET_CALL = {
    "role": "assistant",
    "content": [
        {
            "type": "tool_use",
            "id": "toolu_ticket",
            "name": "create_support_ticket",
            "input": {"order_id": "A-1002", "summary": "Order has not shipped"},
        }
    ],
}
LOOKUP_CALL = {
    "role": "assistant",
    "content": [
        {
            "type": "tool_use",
            "id": "toolu_lookup",
            "name": "get_order_status",
            "input": {"order_id": "A-1002"},
        }
    ],
}


async def crash_mid_tool(h: Harness, assistant_msg: dict, *, tool_finished: bool = False) -> str:  # type: ignore[type-arg]
    """Simulate: worker 'dead' claimed the run, the model asked for a tool, the tool step was
    started (and maybe finished), then the process died before saving the tool result."""
    run = await h.submit()
    claimed = await h.store.claim("dead", h.settings.lease_seconds)
    assert claimed is not None and claimed.id == run.id
    transcript = [*claimed.transcript, assistant_msg]
    await h.store.save_progress(run.id, "dead", transcript=transcript, steps_taken=1)
    block = assistant_msg["content"][0]
    step_id = await h.store.start_step(
        run.id,
        "dead",
        kind="tool",
        name=block["name"],
        attempt=1,
        tool_use_id=block["id"],
        request={"input": block["input"]},
    )
    if tool_finished:
        await h.store.finish_step(
            step_id,
            status="succeeded",
            started=utcnow(),
            response={"content": '{"recorded": true}', "is_error": False, "attempts": 1},
        )
    await h.set(run.id, lease_expires_at=utcnow() - timedelta(seconds=1))
    return run.id


async def test_side_effecting_tool_with_unknown_outcome_is_not_repeated(h: Harness) -> None:
    run_id = await crash_mid_tool(h, TICKET_CALL)
    worker, model = h.worker([Say("I could not confirm whether the ticket was created.")])
    assert await worker.run_once()

    assert h.backend.tickets == {}  # never executed twice, and not executed blindly
    result = model.requests[0][-1]["content"][0]
    assert result["is_error"] is True
    assert "outcome is unknown" in result["content"]

    steps = await h.store.list_steps(run_id)
    assert [s.status for s in steps if s.kind == "tool"] == ["unknown"]
    done = await h.run(run_id)
    assert done.status == RunStatus.SUCCEEDED
    assert done.attempts == 2


async def test_idempotent_tool_is_simply_retried(h: Harness) -> None:
    run_id = await crash_mid_tool(h, LOOKUP_CALL)
    worker, model = h.worker([Say("Still processing.")])
    await worker.run_once()

    result = model.requests[0][-1]["content"][0]
    assert "is_error" not in result
    assert '"status": "processing"' in result["content"]
    tool_steps = [s for s in await h.store.list_steps(run_id) if s.kind == "tool"]
    assert [s.status for s in tool_steps] == ["started", "succeeded"]


async def test_finished_tool_result_is_reused_not_rerun(h: Harness) -> None:
    run_id = await crash_mid_tool(h, TICKET_CALL, tool_finished=True)
    worker, model = h.worker([Say("Ticket opened.")])
    await worker.run_once()

    assert h.backend.tickets == {}  # handler not called again
    assert model.requests[0][-1]["content"][0]["content"] == '{"recorded": true}'
    assert (await h.run(run_id)).status == RunStatus.SUCCEEDED


async def test_retried_ticket_creation_is_deduplicated_downstream(h: Harness) -> None:
    from agentrun.tools.registry import ToolContext

    tool = h.registry.get("create_support_ticket")
    assert tool is not None
    args = tool.input_model.model_validate(
        {"order_id": "A-1002", "summary": "Order has not shipped"}
    )
    first = await tool.handler(args, ToolContext("run", "toolu_1", 1))
    again = await tool.handler(args, ToolContext("run", "toolu_1", 2))
    assert again["ticket_id"] == first["ticket_id"]
    assert again["deduplicated"] is True
    assert len(h.backend.tickets) == 1


async def test_stale_worker_is_fenced_out(h: Harness) -> None:
    run = await h.submit()
    stale = await h.store.claim("stale", h.settings.lease_seconds)
    assert stale is not None
    await h.set(run.id, lease_expires_at=utcnow() - timedelta(seconds=1))

    fresh, _ = h.worker([Say("answer from the new owner")], worker_id="fresh")
    assert await fresh.run_once()

    # The stale worker wakes up and tries to write. Every write is rejected.
    with pytest.raises(LeaseLost):
        await h.store.save_progress(run.id, "stale", transcript=[], steps_taken=9)
    with pytest.raises(LeaseLost):
        await h.store.succeed(run.id, "stale", "stale answer")
    assert not await h.store.renew_lease(run.id, "stale", 30)

    done = await h.run(run.id)
    assert done.output == "answer from the new owner"
    assert done.steps_taken == 1


async def test_engine_abandons_run_when_lease_is_taken_over(h: Harness) -> None:
    run = await h.submit()
    worker, model = h.worker([Call("calculator", {"expression": "2+2"})], worker_id="victim")
    claimed = await h.store.claim("victim", 30)
    assert claimed is not None
    # Another worker takes the run over before the victim's first write.
    await h.set(run.id, lease_owner="thief", lease_expires_at=utcnow() + timedelta(minutes=1))
    await worker.engine.execute(claimed, "victim")  # must not raise
    assert model.requests == []  # stopped before spending a model call

    after = await h.run(run.id)
    assert after.lease_owner == "thief"
    assert after.status == RunStatus.RUNNING
    assert await h.store.list_steps(run.id) == []


async def test_two_workers_never_claim_the_same_run(h: Harness) -> None:
    import asyncio

    runs = [await h.submit(f"q{i}") for i in range(10)]
    claimed = await asyncio.gather(*(h.store.claim(f"w{i}", 30) for i in range(10)))
    ids = [r.id for r in claimed if r is not None]
    assert sorted(ids) == sorted(r.id for r in runs)
    assert len(set(ids)) == len(ids)
