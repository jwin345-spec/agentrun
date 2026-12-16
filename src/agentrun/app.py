"""HTTP API and application wiring."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field

from agentrun.config import Settings
from agentrun.db import Run, Step, create_schema, make_engine, make_sessionmaker
from agentrun.engine import Engine
from agentrun.llm.base import ModelClient
from agentrun.store import IdempotencyConflict, Store
from agentrun.tools.builtin import register_builtin_tools
from agentrun.tools.registry import ToolRegistry
from agentrun.worker import Worker

log = logging.getLogger("agentrun")


class CreateRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: Annotated[str, Field(min_length=1, max_length=20_000)]
    system: Annotated[str | None, Field(max_length=20_000)] = None
    max_steps: Annotated[int | None, Field(ge=1, le=50)] = None

    def fingerprint(self) -> str:
        """Hash of what the client asked for, independent of key order and spacing.

        Server defaults are deliberately left out, so changing the configured system prompt
        or step limit does not turn an honest retry into a conflict.
        """
        canonical = json.dumps(self.model_dump(exclude_none=True), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


class RunView(BaseModel):
    id: str
    status: str
    input: str
    output: str | None
    error: str | None
    model: str
    steps_taken: int
    attempts: int
    input_tokens: int
    output_tokens: int
    created_at: datetime
    finished_at: datetime | None

    @classmethod
    def of(cls, run: Run) -> RunView:
        return cls.model_validate(run, from_attributes=True)


class StepView(BaseModel):
    seq: int
    kind: str
    status: str
    attempt: int
    name: str
    tool_use_id: str | None
    request: dict[str, Any]
    response: dict[str, Any] | None
    error: str | None
    started_at: datetime
    duration_ms: int | None

    @classmethod
    def of(cls, step: Step) -> StepView:
        return cls.model_validate(step, from_attributes=True)


def default_model(settings: Settings) -> ModelClient:
    from agentrun.llm.anthropic_client import AnthropicModel

    return AnthropicModel(
        settings.model, max_tokens=settings.model_max_tokens, effort=settings.model_effort
    )


def create_app(
    settings: Settings | None = None,
    *,
    model: ModelClient | None = None,
    registry: ToolRegistry | None = None,
    start_workers: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()
    db = make_engine(settings.database_url)
    store = Store(make_sessionmaker(db))
    if registry is None:
        registry = ToolRegistry(max_output_chars=settings.tool_output_max_chars)
        register_builtin_tools(registry)
    model_client = model or default_model(settings)
    engine = Engine(store, registry, model_client, settings)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings.create_schema:
            await create_schema(db)
        workers = [
            Worker(store, engine, settings) for _ in range(settings.workers if start_workers else 0)
        ]
        tasks = [asyncio.create_task(w.run_forever(), name=w.id) for w in workers]
        app.state.workers = workers
        try:
            yield
        finally:
            for w in workers:
                w.stop()
            if tasks:
                _, still_running = await asyncio.wait(
                    tasks, timeout=settings.shutdown_timeout_seconds
                )
                for t in still_running:
                    t.cancel()
            await db.dispose()

    app = FastAPI(title="agentrun", version="0.1.0", lifespan=lifespan)
    app.state.store = store
    app.state.engine = engine
    app.state.settings = settings

    @app.post("/runs", status_code=status.HTTP_202_ACCEPTED, response_model=RunView)
    async def create_run(
        body: CreateRun,
        response: Response,
        idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
    ) -> RunView:
        try:
            run, created = await store.create_run(
                input=body.input,
                system_prompt=body.system or settings.system_prompt,
                model=model_client.name,
                max_steps=body.max_steps or settings.max_steps,
                idempotency_key=idempotency_key,
                request_fingerprint=body.fingerprint(),
            )
        except IdempotencyConflict:
            raise HTTPException(
                409, "Idempotency-Key was already used with a different request"
            ) from None
        if not created:
            response.status_code = status.HTTP_200_OK
        response.headers["Location"] = f"/runs/{run.id}"
        return RunView.of(run)

    @app.get("/runs/{run_id}", response_model=RunView)
    async def get_run(run_id: str) -> RunView:
        run = await store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        return RunView.of(run)

    @app.get("/runs/{run_id}/steps", response_model=list[StepView])
    async def get_steps(run_id: str) -> list[StepView]:
        if await store.get_run(run_id) is None:
            raise HTTPException(404, "run not found")
        return [StepView.of(s) for s in await store.list_steps(run_id)]

    @app.get("/runs/{run_id}/transcript")
    async def get_transcript(run_id: str) -> list[Any]:
        run = await store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        return run.transcript

    @app.get("/tools")
    async def list_tools() -> list[dict[str, Any]]:
        return registry.definitions()

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
