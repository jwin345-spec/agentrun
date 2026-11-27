"""Provider boundary.

The engine only sees :class:`ModelTurn`. Provider SDK types, error classes and retry rules
stay inside the adapter, so a provider outage or API change does not leak into run logic.
Messages use the Anthropic Messages content-block shape, which is also what gets persisted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass(frozen=True, slots=True)
class ModelTurn:
    content: list[dict[str, Any]]  # assistant content blocks, appended to the transcript as-is
    stop_reason: str | None
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text").strip()


class TransientModelError(Exception):
    """Rate limit, overload or network failure. The run is re-queued with backoff."""


class PermanentModelError(Exception):
    """Bad request, auth or permission failure. Retrying will not help; the run fails."""


class ModelClient(Protocol):
    name: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn: ...
