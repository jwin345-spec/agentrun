from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from agentrun.tools.builtin import safe_eval
from agentrun.tools.registry import RetryableToolError, Tool, ToolContext, ToolRegistry

CTX = ToolContext(run_id="r1", tool_use_id="t1", attempt=1)


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


def make(handler, **kw) -> ToolRegistry:  # type: ignore[no-untyped-def]
    registry = ToolRegistry(max_output_chars=kw.pop("max_output_chars", 8000))
    registry.register(Tool(name="t", description="d", input_model=Empty, handler=handler, **kw))
    return registry


async def test_unknown_tool_is_reported_not_raised() -> None:
    registry = ToolRegistry()
    outcome = await registry.execute("rm_rf", {}, CTX)
    assert not outcome.ok
    assert outcome.error_kind == "unknown_tool"
    assert outcome.attempts == 0


async def test_invalid_arguments_never_reach_the_handler() -> None:
    called = False

    async def handler(args, ctx):  # type: ignore[no-untyped-def]
        nonlocal called
        called = True

    registry = make(handler)
    outcome = await registry.execute("t", {"unexpected": 1}, CTX)
    assert not outcome.ok
    assert outcome.error_kind == "invalid_input"
    assert "unexpected" in outcome.content
    assert not called

    outcome = await registry.execute("t", "not an object", CTX)
    assert outcome.error_kind == "invalid_input"


async def test_transient_failures_are_retried_for_idempotent_tools() -> None:
    attempts = []

    async def flaky(args, ctx):  # type: ignore[no-untyped-def]
        attempts.append(ctx.attempt)
        if len(attempts) < 3:
            raise RetryableToolError("upstream 503")
        return {"ok": True}

    outcome = await make(flaky, max_retries=2).execute("t", {}, CTX)
    assert outcome.ok
    assert outcome.attempts == 3
    assert attempts == [1, 2, 3]


async def test_side_effecting_tools_are_not_retried() -> None:
    calls = 0

    async def flaky(args, ctx):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        raise RetryableToolError("timeout talking to payments")

    outcome = await make(flaky, idempotent=False).execute("t", {}, CTX)
    assert not outcome.ok
    assert calls == 1


async def test_timeouts_are_enforced() -> None:
    async def slow(args, ctx):  # type: ignore[no-untyped-def]
        await asyncio.sleep(5)

    outcome = await make(slow, timeout_seconds=0.01, max_retries=0).execute("t", {}, CTX)
    assert outcome.error_kind == "timeout"


async def test_handler_bugs_become_tool_errors() -> None:
    async def broken(args, ctx):  # type: ignore[no-untyped-def]
        raise KeyError("missing")

    outcome = await make(broken).execute("t", {}, CTX)
    assert not outcome.ok
    assert outcome.attempts == 1
    assert "KeyError" in outcome.content


async def test_large_outputs_are_truncated() -> None:
    async def big(args, ctx):  # type: ignore[no-untyped-def]
        return "x" * 100

    outcome = await make(big, max_output_chars=10).execute("t", {}, CTX)
    assert outcome.content.startswith("x" * 10)
    assert "[truncated 90 characters]" in outcome.content


def test_duplicate_registration_is_rejected() -> None:
    async def h(args, ctx):  # type: ignore[no-untyped-def]
        return None

    registry = make(h)
    with pytest.raises(ValueError):
        registry.register(Tool(name="t", description="d", input_model=Empty, handler=h))


def test_definitions_are_sorted_and_schema_shaped() -> None:
    async def h(args, ctx):  # type: ignore[no-untyped-def]
        return None

    registry = ToolRegistry()
    for name in ("zeta", "alpha"):
        registry.register(Tool(name=name, description="d", input_model=Empty, handler=h))
    defs = registry.definitions()
    assert [d["name"] for d in defs] == ["alpha", "zeta"]
    assert defs[0]["input_schema"]["type"] == "object"
    assert defs[0]["input_schema"]["additionalProperties"] is False


@pytest.mark.parametrize(
    ("expr", "value"),
    [("1 + 2 * 3", 7.0), ("(12.5 * 4) / 2", 25.0), ("-2 ** 2", -4.0), ("7 // 2 + 7 % 2", 4.0)],
)
def test_safe_eval(expr: str, value: float) -> None:
    assert safe_eval(expr) == value


@pytest.mark.parametrize("expr", ["__import__('os')", "a + 1", "[1, 2]", "2 ** 1000", "'a' * 3"])
def test_safe_eval_rejects_anything_but_arithmetic(expr: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expr)
