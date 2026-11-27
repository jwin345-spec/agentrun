"""Background workers that claim runs and drive them through the engine."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid

from agentrun.config import Settings
from agentrun.engine import Engine
from agentrun.store import Store

log = logging.getLogger("agentrun.worker")


class Worker:
    def __init__(
        self, store: Store, engine: Engine, settings: Settings, worker_id: str | None = None
    ):
        self.store = store
        self.engine = engine
        self.settings = settings
        self.id = worker_id or f"{settings.worker_id_prefix}-{uuid.uuid4().hex[:8]}"
        self._stopping = asyncio.Event()

    async def run_once(self) -> bool:
        """Claim and execute a single run. Returns False when nothing was claimable."""
        run = await self.store.claim(self.id, self.settings.lease_seconds)
        if run is None:
            return False
        log.info(
            "claimed run", extra={"run_id": run.id, "attempt": run.attempts, "worker": self.id}
        )
        heartbeat = asyncio.create_task(self._heartbeat(run.id))
        try:
            await self.engine.execute(run, self.id)
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat
        return True

    async def run_forever(self) -> None:
        while not self._stopping.is_set():
            try:
                worked = await self.run_once()
            except Exception:
                log.exception("worker loop error", extra={"worker": self.id})
                worked = False
            if not worked:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._stopping.wait(), self.settings.poll_interval_seconds
                    )

    def stop(self) -> None:
        """Finish the current run, then exit. A run still going at shutdown timeout is
        cancelled; its lease expires and another worker resumes it from the last saved step."""
        self._stopping.set()

    async def _heartbeat(self, run_id: str) -> None:
        interval = self.settings.lease_seconds / 3
        while True:
            await asyncio.sleep(interval)
            if not await self.store.renew_lease(run_id, self.id, self.settings.lease_seconds):
                return
