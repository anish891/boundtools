from __future__ import annotations

import pytest
from pydantic import Field

from boundtools import (
    ApprovalDenied,
    AuditLog,
    Tool,
    ToolArgs,
    ToolArgsError,
    ToolRegistry,
    ToolResult,
    UnknownToolError,
)


class LookupArgs(ToolArgs):
    order_id: str = Field(min_length=1, max_length=20)
    limit: int = Field(default=5, ge=1, le=50)


class LookupOrder(Tool[LookupArgs]):
    name = "lookup_order"
    description = "Look up an order by id."
    args_model = LookupArgs

    def run(self, args: LookupArgs) -> ToolResult:
        return ToolResult(summary=f"order {args.order_id}", data={"id": args.order_id, "limit": args.limit})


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


class AsyncArgs(ToolArgs):
    q: str


class AsyncSearch(Tool[AsyncArgs]):
    name = "search"
    description = "Async search."
    args_model = AsyncArgs

    async def run(self, args: AsyncArgs) -> ToolResult:
        return ToolResult(summary=f"found {args.q}")


class Boom(Tool[AsyncArgs]):
    name = "boom"
    description = "Always fails."
    args_model = AsyncArgs

    def run(self, args: AsyncArgs) -> ToolResult:
        raise RuntimeError("kaboom")


def clock() -> str:
    return "2026-01-01T00:00:00+00:00"


def test_valid_call_returns_result_and_audits() -> None:
    audit = AuditLog()
    reg = ToolRegistry([LookupOrder()], audit=audit, clock=clock)
    result = reg.call("lookup_order", {"order_id": "  A1 "})
    assert result.data == {"id": "A1", "limit": 5}
    assert audit[0].record == {
        "ts": clock(),
        "tool": "lookup_order",
        "args": {"order_id": "A1", "limit": 5},
        "outcome": "ok",
        "summary": "order A1",
    }


def test_accepts_json_string_arguments() -> None:
    reg = ToolRegistry([LookupOrder()])
    assert reg.call("lookup_order", '{"order_id": "B2", "limit": 3}').data["limit"] == 3


def test_unknown_field_is_rejected() -> None:
    audit = AuditLog()
    reg = ToolRegistry([LookupOrder()], audit=audit)
    with pytest.raises(ToolArgsError) as err:
        reg.call("lookup_order", {"order_id": "A1", "drop_table": True})
    assert "drop_table" in str(err.value)
    assert audit[0].record["outcome"] == "invalid_args"


def test_out_of_range_value_is_rejected() -> None:
    reg = ToolRegistry([LookupOrder()])
    with pytest.raises(ToolArgsError, match="limit"):
        reg.call("lookup_order", {"order_id": "A1", "limit": 10_000})


def test_bad_json_is_rejected() -> None:
    reg = ToolRegistry([LookupOrder()])
    with pytest.raises(ToolArgsError, match="not valid JSON"):
        reg.call("lookup_order", "{order_id: A1")


def test_non_object_arguments_are_rejected() -> None:
    reg = ToolRegistry([LookupOrder()])
    with pytest.raises(ToolArgsError, match="JSON object"):
        reg.call("lookup_order", "[1, 2]")


def test_unknown_tool() -> None:
    audit = AuditLog()
    reg = ToolRegistry([LookupOrder()], audit=audit)
    with pytest.raises(UnknownToolError, match="lookup_order"):
        reg.call("delete_everything", {})
    assert audit[0].record["outcome"] == "unknown_tool"


def test_side_effect_tool_denied_without_approver() -> None:
    refund = RefundOrder()
    audit = AuditLog()
    reg = ToolRegistry([refund], audit=audit)
    with pytest.raises(ApprovalDenied, match="no approver"):
        reg.call("refund_order", {"order_id": "A1", "amount": 10})
    assert refund.refunded == []
    assert audit[0].record["outcome"] == "denied"


def test_side_effect_tool_runs_when_approved() -> None:
    refund = RefundOrder()
    seen = []

    def approve(tool: str, args: object) -> bool:
        seen.append((tool, args))
        return True

    reg = ToolRegistry([refund], approver=approve)
    reg.call("refund_order", {"order_id": "A1", "amount": 10})
    assert refund.refunded == ["A1"]
    assert seen[0][0] == "refund_order"


def test_side_effect_tool_denied_by_approver() -> None:
    refund = RefundOrder()
    reg = ToolRegistry([refund], approver=lambda tool, args: False)
    with pytest.raises(ApprovalDenied, match="denied"):
        reg.call("refund_order", {"order_id": "A1", "amount": 10})
    assert refund.refunded == []


def test_truthy_non_bool_approval_is_not_enough() -> None:
    reg = ToolRegistry([RefundOrder()], approver=lambda tool, args: "yes")  # type: ignore[arg-type,return-value]
    with pytest.raises(ApprovalDenied):
        reg.call("refund_order", {"order_id": "A1", "amount": 10})


def test_read_only_tools_skip_approver() -> None:
    def never(tool: str, args: object) -> bool:
        raise AssertionError("approver should not be called for read-only tools")

    reg = ToolRegistry([LookupOrder()], approver=never)
    reg.call("lookup_order", {"order_id": "A1"})


def test_read_only_subset() -> None:
    reg = ToolRegistry([LookupOrder(), RefundOrder()])
    assert reg.read_only_subset().names() == ["lookup_order"]


def test_duplicate_names_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([LookupOrder(), LookupOrder()])


def test_tool_errors_are_audited_and_reraised() -> None:
    audit = AuditLog()
    reg = ToolRegistry([Boom()], audit=audit)
    with pytest.raises(RuntimeError, match="kaboom"):
        reg.call("boom", {"q": "x"})
    assert audit[0].record["outcome"] == "error"
    assert "kaboom" in audit[0].record["error"]


def test_sync_call_refuses_async_tool() -> None:
    reg = ToolRegistry([AsyncSearch()])
    with pytest.raises(TypeError, match="acall"):
        reg.call("search", {"q": "x"})


async def test_acall_runs_async_tool() -> None:
    reg = ToolRegistry([AsyncSearch()])
    assert (await reg.acall("search", {"q": "shoes"})).summary == "found shoes"


async def test_acall_supports_async_approver() -> None:
    refund = RefundOrder()

    async def approve(tool: str, args: object) -> bool:
        return True

    reg = ToolRegistry([refund], approver=approve)
    await reg.acall("refund_order", {"order_id": "A1", "amount": 1})
    assert refund.refunded == ["A1"]


def test_spec_formats() -> None:
    reg = ToolRegistry([LookupOrder()])
    openai = reg.specs("openai")[0]
    assert openai["type"] == "function"
    assert openai["function"]["parameters"]["additionalProperties"] is False
    assert reg.specs("anthropic")[0]["input_schema"]["required"] == ["order_id"]
    assert reg.specs("mcp")[0]["inputSchema"]["properties"]["limit"]["maximum"] == 50


def test_tool_subclass_must_declare_attributes() -> None:
    with pytest.raises(TypeError, match="description"):

        class Incomplete(Tool[LookupArgs]):
            name = "incomplete"
            args_model = LookupArgs

            def run(self, args: LookupArgs) -> ToolResult:
                return ToolResult(summary="")
