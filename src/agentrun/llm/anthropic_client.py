"""Claude adapter built on the official ``anthropic`` SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import anthropic

if TYPE_CHECKING:
    from anthropic.types.beta import BetaMessageParam, BetaOutputConfigParam, BetaToolParam

from agentrun.llm.base import ModelTurn, PermanentModelError, ToolCall, TransientModelError


class AnthropicModel:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        max_tokens: int = 16000,
        effort: str = "medium",
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.name = model
        self._max_tokens = max_tokens
        self._effort = effort
        # Credentials resolve from the environment (ANTHROPIC_API_KEY or an `ant auth` profile).
        self._client = client or anthropic.AsyncAnthropic()

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        try:
            response = await self._client.beta.messages.create(
                model=self.name,
                max_tokens=self._max_tokens,
                system=system,
                # Transcripts are stored as plain JSON; the SDK accepts them as message params.
                messages=cast("list[BetaMessageParam]", messages),
                tools=cast("list[BetaToolParam]", tools),
                thinking={"type": "adaptive"},
                output_config=cast("BetaOutputConfigParam", {"effort": self._effort}),
                # If a safety classifier declines, the API re-runs the turn on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except (
            anthropic.RateLimitError,
            anthropic.APIConnectionError,
            anthropic.InternalServerError,
        ) as exc:
            raise TransientModelError(str(exc)) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500 or exc.status_code in (408, 409, 429):
                raise TransientModelError(str(exc)) from exc
            raise PermanentModelError(f"{exc.status_code}: {exc.message}") from exc

        # Blocks are persisted and sent back unchanged on the next turn (thinking and
        # fallback blocks included), as the API requires.
        content = [block.model_dump(mode="json", exclude_none=True) for block in response.content]
        calls = [
            ToolCall(id=b.id, name=b.name, input=b.input)
            for b in response.content
            if b.type == "tool_use"
        ]
        return ModelTurn(
            content=content,
            stop_reason=response.stop_reason,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            tool_calls=calls,
        )
