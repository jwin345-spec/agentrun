from __future__ import annotations

from datetime import timedelta

from agentrun.db import RunStatus, utcnow
from agentrun.llm.base import PermanentModelError, TransientModelError
from agentrun.llm.scripted import Call, Say
from tests.conftest import Harness


async def test_tool_call_then_answer(h: Harness) -> None:
    run = await h.submit()
    worker, model = h.worker(
        [[Call("get_order_status", {"order_id": "A-1001"})], Say("It shipped with UPS, ETA Dec 2.")]
    )
    assert await worker.run_once()

    done = await h.run(run.id)
    assert done.status == RunStatus.SUCCEEDED
    assert done.output == "It shipped with UPS, ETA Dec 2."
    assert done.steps_taken == 2
    assert done.input_tokens == 20 and done.output_tokens == 10
    assert done.lease_owner is None

    steps = await h.store.list_steps(run.id)
    assert [(s.kind, s.status) for s in steps] == [
        ("model", "succeeded"),
        ("tool", "succeeded"),
        ("model", "succeeded"),
    ]
    assert '"carrier": "UPS"' in steps[1].response["content"]  # type: ignore[index]

    # The second model call saw the tool result in the right shape.
    tool_result = model.requests[1][-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == steps[1].tool_use_id
    assert "is_error" not in tool_result


async def test_invalid_tool_input_is_returned_to_the_model(h: Harness) -> None:
    run = await h.submit()
    worker, model = h.worker(
        [
            [Call("get_order_status", {"order_id": "1001"})],
            [Call("get_order_status", {"order_id": "A-1001"})],
            Say("Shipped."),
        ]
    )
    await worker.run_once()

    assert (await h.run(run.id)).status == RunStatus.SUCCEEDED
    first_result = model.requests[1][-1]["content"][0]
    assert first_result["is_error"] is True
    assert "order_id" in first_result["content"]


async def test_parallel_tool_calls_return_in_one_message(h: Harness) -> None:
    run = await h.submit("Status of A-1001 and A-1002?")
    worker, model = h.worker(
        [
            [
                Call("get_order_status", {"order_id": "A-1001"}, id="a"),
                Call("get_order_status", {"order_id": "A-1002"}, id="b"),
            ],
            Say("One shipped, one processing."),
        ]
    )
    await worker.run_once()
    assert (await h.run(run.id)).status == RunStatus.SUCCEEDED
    results = model.requests[1][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


async def test_step_limit(h: Harness) -> None:
    run = await h.submit(max_steps=2)
    loop = [Call("calculator", {"expression": "1+1"})]
    worker, _ = h.worker([loop, loop, loop])
    await worker.run_once()
    done = await h.run(run.id)
    assert done.status == RunStatus.FAILED
    assert done.error == "step limit of 2 reached"


async def test_transient_model_error_requeues_with_backoff(h: Harness) -> None:
    run = await h.submit()
    worker, _ = h.worker([TransientModelError("529 overloaded"), Say("done")])
    await worker.run_once()

    queued = await h.run(run.id)
    assert queued.status == RunStatus.QUEUED
    assert queued.available_at > utcnow() + timedelta(seconds=20)
    assert not await worker.run_once()  # backoff not elapsed

    await h.set(run.id, available_at=utcnow())
    assert await worker.run_once()
    done = await h.run(run.id)
    assert done.status == RunStatus.SUCCEEDED
    assert done.attempts == 2


async def test_permanent_model_error_fails_the_run(h: Harness) -> None:
    run = await h.submit()
    worker, _ = h.worker([PermanentModelError("401: invalid x-api-key")])
    await worker.run_once()
    done = await h.run(run.id)
    assert done.status == RunStatus.FAILED
    assert "401" in (done.error or "")


async def test_attempt_budget(h: Harness, with_settings) -> None:  # type: ignore[no-untyped-def]
    with_settings(max_attempts=1)
    run = await h.submit()
    await h.set(run.id, attempts=1)
    worker, _ = h.worker([])
    await worker.run_once()
    done = await h.run(run.id)
    assert done.status == RunStatus.FAILED
    assert done.error == "gave up after 1 attempts"


async def test_refusal_fails_cleanly(h: Harness) -> None:
    from agentrun.llm.base import ModelTurn

    class Refuses:
        name = "refuses"

        async def complete(self, **_: object) -> ModelTurn:
            return ModelTurn(content=[], stop_reason="refusal", model="x")

    from agentrun.engine import Engine
    from agentrun.worker import Worker

    run = await h.submit()
    worker = Worker(h.store, Engine(h.store, h.registry, Refuses(), h.settings), h.settings, "w")
    await worker.run_once()
    assert (await h.run(run.id)).error == "the model declined this request"
