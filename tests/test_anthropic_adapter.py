"""The Claude adapter against a mocked HTTP transport: request shape and error mapping."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest

from agentrun.llm.anthropic_client import AnthropicModel
from agentrun.llm.base import PermanentModelError, TransientModelError

TOOL_USE_RESPONSE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 120, "output_tokens": 40},
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "Checking the order."},
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "get_order_status",
            "input": {"order_id": "A-1001"},
        },
    ],
}


def model_with(handler: Any) -> AnthropicModel:
    client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicModel("claude-opus-5-5", effort="low", client=client)


async def test_request_shape_and_turn_parsing() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta", "")
        return httpx2.Response(200, json=TOOL_USE_RESPONSE)

    tools = [{"name": "get_order_status", "description": "d", "input_schema": {"type": "object"}}]
    turn = await model_with(handler).complete(
        system="sys", messages=[{"role": "user", "content": "hi"}], tools=tools
    )

    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "low"}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert body["tools"] == tools

    assert turn.stop_reason == "tool_use"
    assert turn.text == "Checking the order."
    assert [(c.id, c.name, c.input) for c in turn.tool_calls] == [
        ("toolu_1", "get_order_status", {"order_id": "A-1001"})
    ]
    # All blocks, thinking included, are kept so they can be sent back unchanged.
    assert [b["type"] for b in turn.content] == ["thinking", "text", "tool_use"]
    assert (turn.input_tokens, turn.output_tokens) == (120, 40)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, TransientModelError),
        (529, TransientModelError),
        (500, TransientModelError),
        (400, PermanentModelError),
        (401, PermanentModelError),
    ],
)
async def test_error_mapping(status: int, expected: type[Exception]) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status, json={"type": "error", "error": {"type": "x", "message": "boom"}}
        )

    with pytest.raises(expected):
        await model_with(handler).complete(system="s", messages=[], tools=[])
