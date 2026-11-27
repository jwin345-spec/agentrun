"""Example tools used by the demo server and the tests.

They stand in for real integrations: a pure function (``calculator``), a read-only lookup
(``get_order_status``) and a side-effecting write (``create_support_ticket``) that relies on
the idempotency key so a retried call never opens a second ticket.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from agentrun.tools.registry import Tool, ToolContext, ToolRegistry

# --- calculator -------------------------------------------------------------------------

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without ``eval``: only numbers and + - * / // % ** are allowed."""

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
        ):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError("exponent too large")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](visit(node.operand)))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return visit(ast.parse(expression, mode="eval"))


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: Annotated[
        str, Field(min_length=1, max_length=200, description="e.g. (12.5 * 4) / 3")
    ]


async def _calculator(args: CalculatorInput, ctx: ToolContext) -> dict[str, float]:
    return {"result": safe_eval(args.expression)}


# --- orders and tickets (in-memory stand-ins for real services) --------------------------


@dataclass
class DemoBackend:
    orders: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "A-1001": {"status": "shipped", "carrier": "UPS", "eta": "2026-12-02"},
            "A-1002": {"status": "processing", "carrier": None, "eta": None},
            "A-1003": {"status": "delivered", "carrier": "USPS", "eta": "2026-11-20"},
        }
    )
    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)  # idempotency key -> ticket

    def create_ticket(self, key: str, order_id: str, summary: str) -> dict[str, Any]:
        existing = self.tickets.get(key)
        if existing is not None:
            return {**existing, "deduplicated": True}
        ticket = {
            "ticket_id": f"T-{len(self.tickets) + 1:04d}",
            "order_id": order_id,
            "summary": summary,
        }
        self.tickets[key] = ticket
        return ticket


class OrderLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: Annotated[str, Field(pattern=r"^A-\d{4}$", description="Order id such as A-1001")]


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: Annotated[str, Field(pattern=r"^A-\d{4}$")]
    summary: Annotated[str, Field(min_length=5, max_length=500)]


def register_builtin_tools(
    registry: ToolRegistry, backend: DemoBackend | None = None
) -> DemoBackend:
    backend = backend or DemoBackend()

    async def get_order_status(args: OrderLookupInput, ctx: ToolContext) -> dict[str, Any]:
        order = backend.orders.get(args.order_id)
        return (
            {"order_id": args.order_id, "found": False}
            if order is None
            else {
                "order_id": args.order_id,
                "found": True,
                **order,
            }
        )

    async def create_support_ticket(args: TicketInput, ctx: ToolContext) -> dict[str, Any]:
        return backend.create_ticket(ctx.idempotency_key, args.order_id, args.summary)

    registry.register(
        Tool(
            name="calculator",
            description="Evaluate an arithmetic expression (+ - * / // % ** and parentheses).",
            input_model=CalculatorInput,
            handler=_calculator,
            timeout_seconds=2.0,
        )
    )
    registry.register(
        Tool(
            name="get_order_status",
            description="Look up the shipping status of an order by its id.",
            input_model=OrderLookupInput,
            handler=get_order_status,
        )
    )
    registry.register(
        Tool(
            name="create_support_ticket",
            description="Open a support ticket for an order when the customer asks for help.",
            input_model=TicketInput,
            handler=create_support_ticket,
            idempotent=False,
        )
    )
    return backend
