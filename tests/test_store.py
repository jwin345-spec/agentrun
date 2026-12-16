from __future__ import annotations

import asyncio

import pytest

from agentrun.db import Run
from agentrun.store import IdempotencyConflict
from tests.conftest import Harness


async def create(h: Harness, fingerprint: str | None, input: str = "q") -> tuple[Run, bool]:
    return await h.store.create_run(
        input=input,
        system_prompt="test",
        model="scripted",
        max_steps=3,
        idempotency_key="k",
        request_fingerprint=fingerprint,
    )


async def test_concurrent_requests_with_one_key_create_one_run(h: Harness) -> None:
    results = await asyncio.gather(*(create(h, "a" * 64) for _ in range(5)))
    assert sum(created for _, created in results) == 1
    assert len({run.id for run, _ in results}) == 1


async def test_run_without_a_fingerprint_is_compared_by_input(h: Harness) -> None:
    original, _ = await create(h, None)  # as stored before fingerprints existed

    replayed, created = await create(h, "a" * 64)
    assert (replayed.id, created) == (original.id, False)
    with pytest.raises(IdempotencyConflict):
        await create(h, "a" * 64, input="other")
