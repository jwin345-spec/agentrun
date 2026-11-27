"""Runtime configuration, read from ``AGENTRUN_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(f"AGENTRUN_{name}", default)


@dataclass(frozen=True, slots=True)
class Settings:
    database_url: str = "sqlite+aiosqlite:///./agentrun.db"
    model: str = "claude-opus-5-5"
    model_effort: str = "medium"
    model_max_tokens: int = 16000
    system_prompt: str = (
        "You are an operations assistant. Use the provided tools to look things up "
        "instead of guessing, and say so plainly when a tool fails."
    )

    # Execution limits applied to every run.
    max_steps: int = 12
    max_attempts: int = 3
    tool_output_max_chars: int = 8000

    # Worker behaviour.
    workers: int = 2
    lease_seconds: float = 30.0
    poll_interval_seconds: float = 0.5
    retry_backoff_seconds: float = 2.0
    shutdown_timeout_seconds: float = 10.0

    create_schema: bool = True
    worker_id_prefix: str = field(default_factory=lambda: os.environ.get("HOSTNAME", "local"))

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            database_url=_env("DATABASE_URL", d.database_url),
            model=_env("MODEL", d.model),
            model_effort=_env("MODEL_EFFORT", d.model_effort),
            model_max_tokens=int(_env("MODEL_MAX_TOKENS", str(d.model_max_tokens))),
            system_prompt=_env("SYSTEM_PROMPT", d.system_prompt),
            max_steps=int(_env("MAX_STEPS", str(d.max_steps))),
            max_attempts=int(_env("MAX_ATTEMPTS", str(d.max_attempts))),
            tool_output_max_chars=int(_env("TOOL_OUTPUT_MAX_CHARS", str(d.tool_output_max_chars))),
            workers=int(_env("WORKERS", str(d.workers))),
            lease_seconds=float(_env("LEASE_SECONDS", str(d.lease_seconds))),
            poll_interval_seconds=float(
                _env("POLL_INTERVAL_SECONDS", str(d.poll_interval_seconds))
            ),
            retry_backoff_seconds=float(
                _env("RETRY_BACKOFF_SECONDS", str(d.retry_backoff_seconds))
            ),
            shutdown_timeout_seconds=float(
                _env("SHUTDOWN_TIMEOUT_SECONDS", str(d.shutdown_timeout_seconds))
            ),
            create_schema=_env("CREATE_SCHEMA", "true").lower() == "true",
        )
