from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from agentrun.config import Settings
from agentrun.db import Run, create_schema, make_engine, make_sessionmaker
from agentrun.engine import Engine
from agentrun.llm.scripted import ScriptedModel, Step
from agentrun.store import Store
from agentrun.tools.builtin import DemoBackend, register_builtin_tools
from agentrun.tools.registry import ToolRegistry
from agentrun.worker import Worker


@dataclass
class Harness:
    settings: Settings
    db: AsyncEngine
    sessions: async_sessionmaker[AsyncSession]
    store: Store
    registry: ToolRegistry
    backend: DemoBackend

    def worker(self, script: Sequence[Step], worker_id: str = "w1") -> tuple[Worker, ScriptedModel]:
        model = ScriptedModel(script)
        engine = Engine(self.store, self.registry, model, self.settings)
        return Worker(self.store, engine, self.settings, worker_id=worker_id), model

    async def submit(self, text: str = "Where is order A-1001?", **kw: object) -> Run:
        run, _ = await self.store.create_run(
            input=text,
            system_prompt="test",
            model="scripted",
            max_steps=int(kw.get("max_steps", self.settings.max_steps)),  # type: ignore[call-overload]
        )
        return run

    async def run(self, run_id: str) -> Run:
        found = await self.store.get_run(run_id)
        assert found is not None
        return found

    async def set(self, run_id: str, **values: object) -> None:
        async with self.sessions.begin() as s:
            await s.execute(update(Run).where(Run.id == run_id).values(**values))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        retry_backoff_seconds=30.0,
        lease_seconds=30.0,
        poll_interval_seconds=0.01,
    )


@pytest.fixture
async def h(settings: Settings) -> AsyncIterator[Harness]:
    db = make_engine(settings.database_url)
    await create_schema(db)
    sessions = make_sessionmaker(db)
    registry = ToolRegistry(max_output_chars=settings.tool_output_max_chars)
    backend = register_builtin_tools(registry)
    yield Harness(settings, db, sessions, Store(sessions), registry, backend)
    await db.dispose()


@pytest.fixture
def with_settings(h: Harness):  # type: ignore[no-untyped-def]
    def apply(**changes: object) -> None:
        h.settings = replace(h.settings, **changes)  # type: ignore[arg-type]

    return apply
