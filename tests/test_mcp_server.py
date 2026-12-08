from __future__ import annotations

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from mcp.shared.exceptions import MCPError  # noqa: E402
from pydantic import Field  # noqa: E402

from boundtools import AuditLog, Tool, ToolArgs, ToolRegistry, ToolResult  # noqa: E402
from boundtools.mcp_server import as_mcp_server  # noqa: E402


class LookupArgs(ToolArgs):
    order_id: str = Field(max_length=20)
    limit: int = Field(default=5, ge=1, le=50)


class LookupOrder(Tool[LookupArgs]):
    name = "lookup_order"
    description = "Look up an order by id."
    args_model = LookupArgs

    def run(self, args: LookupArgs) -> ToolResult:
        return ToolResult(
            summary=f"order {args.order_id} shipped", data={"id": args.order_id, "status": "shipped"}
        )


class RefundArgs(ToolArgs):
    order_id: str
    amount: float = Field(gt=0, le=500)


class RefundOrder(Tool[RefundArgs]):
    name = "refund_order"
    description = "Refund an order."
    args_model = RefundArgs
    read_only = False

    def __init__(self) -> None:
        self.refunded: list[str] = []

    def run(self, args: RefundArgs) -> ToolResult:
        self.refunded.append(args.order_id)
        return ToolResult(summary=f"refunded {args.amount}")


class Broken(Tool[LookupArgs]):
    name = "broken"
    description = "Always fails."
    args_model = LookupArgs

    def run(self, args: LookupArgs) -> ToolResult:
        raise RuntimeError("database unavailable")


def make(approve: bool | None = None) -> tuple[ToolRegistry, RefundOrder, AuditLog]:
    refund = RefundOrder()
    audit = AuditLog()
    approver = None if approve is None else (lambda tool, args: approve)
    registry = ToolRegistry([LookupOrder(), refund, Broken()], approver=approver, audit=audit)
    return registry, refund, audit


async def test_lists_tools_with_schemas_and_hints() -> None:
    registry, _, _ = make()
    async with Client(as_mcp_server(registry)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"lookup_order", "refund_order", "broken"}
    lookup = tools["lookup_order"]
    assert lookup.input_schema["additionalProperties"] is False
    assert lookup.input_schema["properties"]["limit"]["maximum"] == 50
    assert lookup.annotations is not None and lookup.annotations.read_only_hint is True
    refund_ann = tools["refund_order"].annotations
    assert refund_ann is not None and refund_ann.destructive_hint is True


async def test_successful_call_returns_text_and_structured_content() -> None:
    registry, _, audit = make()
    async with Client(as_mcp_server(registry)) as client:
        result = await client.call_tool("lookup_order", {"order_id": "A1"})
    assert not result.is_error
    assert result.content[0].text == "order A1 shipped"  # type: ignore[union-attr]
    assert result.structured_content == {"id": "A1", "status": "shipped"}
    assert audit[0].record["outcome"] == "ok"


async def test_invalid_arguments_come_back_as_tool_error() -> None:
    registry, _, audit = make()
    async with Client(as_mcp_server(registry)) as client:
        result = await client.call_tool("lookup_order", {"order_id": "A1", "limit": 999, "drop_table": True})
    assert result.is_error
    text = result.content[0].text  # type: ignore[union-attr]
    assert "limit" in text and "drop_table" in text
    assert audit[0].record["outcome"] == "invalid_args"


async def test_side_effect_tool_denied_without_approver() -> None:
    registry, refund, audit = make()
    async with Client(as_mcp_server(registry)) as client:
        result = await client.call_tool("refund_order", {"order_id": "A1", "amount": 10})
    assert result.is_error
    assert "no approver" in result.content[0].text  # type: ignore[union-attr]
    assert refund.refunded == []
    assert audit[0].record["outcome"] == "denied"


async def test_side_effect_tool_runs_when_approved() -> None:
    registry, refund, _ = make(approve=True)
    async with Client(as_mcp_server(registry)) as client:
        result = await client.call_tool("refund_order", {"order_id": "A1", "amount": 10})
    assert not result.is_error
    assert refund.refunded == ["A1"]


async def test_tool_exception_becomes_tool_error() -> None:
    registry, _, audit = make()
    async with Client(as_mcp_server(registry)) as client:
        result = await client.call_tool("broken", {"order_id": "A1"})
    assert result.is_error
    assert "database unavailable" in result.content[0].text  # type: ignore[union-attr]
    assert audit[0].record["outcome"] == "error"


async def test_unknown_tool_is_protocol_error() -> None:
    registry, _, audit = make()
    async with Client(as_mcp_server(registry)) as client:
        with pytest.raises(MCPError, match="unknown tool"):
            await client.call_tool("delete_everything", {})
    assert audit[0].record["outcome"] == "unknown_tool"


async def test_read_only_subset_hides_side_effect_tools() -> None:
    registry, _, _ = make(approve=True)
    async with Client(as_mcp_server(registry.read_only_subset())) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        with pytest.raises(MCPError):
            await client.call_tool("refund_order", {"order_id": "A1", "amount": 10})
    assert names == {"lookup_order", "broken"}
