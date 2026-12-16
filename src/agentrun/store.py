"""Data access for runs and steps.

Every write a worker makes while executing a run is *fenced*: it only applies if that
worker still holds the run's lease. A worker that stalled past its lease (GC pause, network
partition) and then wakes up cannot overwrite progress made by the worker that took over.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentrun.db import IdempotencyRecord, Run, RunStatus, Step, utcnow


class LeaseLost(Exception):
    """This worker no longer owns the run; stop working on it immediately."""


class IdempotencyConflict(Exception):
    """The idempotency key was already used with a different request body."""


class Store:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    # --- API side ---------------------------------------------------------------------

    async def create_run(
        self,
        *,
        input: str,
        system_prompt: str,
        model: str,
        max_steps: int,
        idempotency_key: str | None = None,
        request_fingerprint: str | None = None,
    ) -> tuple[Run, bool]:
        """Insert a queued run. Returns ``(run, created)``; replays return the original run.

        A key reused with a different ``input`` or ``request_fingerprint`` raises
        :class:`IdempotencyConflict`.
        """
        run = Run(
            id=str(uuid.uuid4()),
            status=RunStatus.QUEUED,
            input=input,
            system_prompt=system_prompt,
            model=model,
            max_steps=max_steps,
            idempotency_key=idempotency_key,
            transcript=[{"role": "user", "content": input}],
        )
        try:
            async with self._sessions.begin() as s:
                s.add(run)
                if idempotency_key is not None and request_fingerprint is not None:
                    await s.flush()  # the run row must exist before the row that references it
                    s.add(IdempotencyRecord(run_id=run.id, request_fingerprint=request_fingerprint))
            return run, True
        except IntegrityError:
            if idempotency_key is None:
                raise
            async with self._sessions() as s:
                existing = (
                    await s.execute(select(Run).where(Run.idempotency_key == idempotency_key))
                ).scalar_one()
                record = await s.get(IdempotencyRecord, existing.id)
            # A run stored without a fingerprint can only be compared by its input.
            changed = record is not None and record.request_fingerprint != request_fingerprint
            if changed or existing.input != input:
                raise IdempotencyConflict(idempotency_key) from None
            return existing, False

    async def get_run(self, run_id: str) -> Run | None:
        async with self._sessions() as s:
            return await s.get(Run, run_id)

    async def list_steps(self, run_id: str) -> list[Step]:
        async with self._sessions() as s:
            rows = await s.execute(select(Step).where(Step.run_id == run_id).order_by(Step.seq))
            return list(rows.scalars())

    # --- worker side ------------------------------------------------------------------

    async def claim(self, worker_id: str, lease_seconds: float) -> Run | None:
        """Atomically take the oldest runnable run: queued, or running with an expired lease."""
        now = utcnow()
        claimable = or_(
            and_(Run.status == RunStatus.QUEUED, Run.available_at <= now),
            and_(Run.status == RunStatus.RUNNING, Run.lease_expires_at < now),
        )
        async with self._sessions.begin() as s:
            # One statement, so the pick and the update are atomic: on PostgreSQL concurrent
            # claimers skip each other's locked rows, and SQLite serializes writers.
            pick = select(Run.id).where(claimable).order_by(Run.available_at).limit(1)
            if s.get_bind().dialect.name == "postgresql":
                pick = pick.with_for_update(skip_locked=True)
            result = await s.execute(
                update(Run)
                .where(Run.id == pick.scalar_subquery())
                .values(
                    status=RunStatus.RUNNING,
                    lease_owner=worker_id,
                    lease_expires_at=now + timedelta(seconds=lease_seconds),
                    attempts=Run.attempts + 1,
                )
                .returning(Run)
            )
            return result.scalar_one_or_none()

    async def renew_lease(self, run_id: str, worker_id: str, lease_seconds: float) -> bool:
        async with self._sessions.begin() as s:
            res = await s.execute(
                update(Run)
                .where(
                    Run.id == run_id, Run.lease_owner == worker_id, Run.status == RunStatus.RUNNING
                )
                .values(lease_expires_at=utcnow() + timedelta(seconds=lease_seconds))
            )
            return bool(res.rowcount)  # type: ignore[attr-defined]

    async def _fenced(self, s: AsyncSession, run_id: str, worker_id: str, **values: Any) -> None:
        res = await s.execute(
            update(Run)
            .where(Run.id == run_id, Run.lease_owner == worker_id, Run.status == RunStatus.RUNNING)
            .values(updated_at=utcnow(), **values)
        )
        if not res.rowcount:  # type: ignore[attr-defined]
            raise LeaseLost(run_id)

    async def save_progress(
        self,
        run_id: str,
        worker_id: str,
        *,
        transcript: list[Any],
        steps_taken: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        async with self._sessions.begin() as s:
            await self._fenced(
                s,
                run_id,
                worker_id,
                transcript=transcript,
                steps_taken=steps_taken,
                input_tokens=Run.input_tokens + input_tokens,
                output_tokens=Run.output_tokens + output_tokens,
            )

    async def start_step(
        self,
        run_id: str,
        worker_id: str,
        *,
        kind: str,
        name: str,
        attempt: int,
        request: dict[str, Any],
        tool_use_id: str | None = None,
    ) -> int:
        async with self._sessions.begin() as s:
            await self._fenced(s, run_id, worker_id)
            seq = (
                await s.execute(
                    select(func.coalesce(func.max(Step.seq), 0)).where(Step.run_id == run_id)
                )
            ).scalar_one() + 1
            step = Step(
                run_id=run_id,
                seq=seq,
                kind=kind,
                status="started",
                attempt=attempt,
                name=name,
                tool_use_id=tool_use_id,
                request=request,
            )
            s.add(step)
            await s.flush()
            return step.id

    async def finish_step(
        self,
        step_id: int,
        *,
        status: str,
        started: datetime,
        response: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        duration = int((utcnow() - started).total_seconds() * 1000)
        async with self._sessions.begin() as s:
            await s.execute(
                update(Step)
                .where(Step.id == step_id)
                .values(status=status, response=response, error=error, duration_ms=duration)
            )

    async def tool_steps(self, run_id: str, tool_use_ids: list[str]) -> dict[str, Step]:
        """Latest recorded step for each tool call, used when resuming after a crash."""
        async with self._sessions() as s:
            rows = await s.execute(
                select(Step)
                .where(Step.run_id == run_id, Step.tool_use_id.in_(tool_use_ids))
                .order_by(Step.seq)
            )
            return {step.tool_use_id: step for step in rows.scalars() if step.tool_use_id}

    async def mark_step(self, step_id: int, status: str, error: str) -> None:
        async with self._sessions.begin() as s:
            await s.execute(
                update(Step).where(Step.id == step_id).values(status=status, error=error)
            )

    async def succeed(self, run_id: str, worker_id: str, output: str) -> None:
        async with self._sessions.begin() as s:
            await self._fenced(
                s,
                run_id,
                worker_id,
                status=RunStatus.SUCCEEDED,
                output=output,
                error=None,
                finished_at=utcnow(),
                lease_owner=None,
                lease_expires_at=None,
            )

    async def fail(self, run_id: str, worker_id: str, error: str) -> None:
        async with self._sessions.begin() as s:
            await self._fenced(
                s,
                run_id,
                worker_id,
                status=RunStatus.FAILED,
                error=error,
                finished_at=utcnow(),
                lease_owner=None,
                lease_expires_at=None,
            )

    async def requeue(
        self, run_id: str, worker_id: str, *, delay_seconds: float, error: str
    ) -> None:
        async with self._sessions.begin() as s:
            await self._fenced(
                s,
                run_id,
                worker_id,
                status=RunStatus.QUEUED,
                error=error,
                available_at=utcnow() + timedelta(seconds=delay_seconds),
                lease_owner=None,
                lease_expires_at=None,
            )
