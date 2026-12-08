"""Offline checks for the examples: no API key or network needed."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from boundtools import AuditLog, ToolRegistry

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tool_use(id: str, name: str, input: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


class ScriptedClient:
    """Stands in for anthropic.Anthropic(): returns scripted responses and records requests."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def test_claude_agent_loop_feeds_errors_back_and_gates_refunds() -> None:
    agent = load("claude_agent")
    audit = AuditLog()
    asked: list[str] = []

    def deny(tool: str, args: Any) -> bool:
        asked.append(tool)
        return False

    registry = ToolRegistry([agent.LookupOrder(), agent.RefundOrder()], approver=deny, audit=audit)
    client = ScriptedClient(
        [
            # 1. Bad order id: boundtools rejects it, the model gets the reason back.
            SimpleNamespace(
                stop_reason="tool_use", content=[tool_use("t1", "lookup_order", {"order_id": "1002"})]
            ),
            # 2. Two calls in one turn: a lookup and a refund (which the approver denies).
            SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    text("Let me check that order."),
                    tool_use("t2", "lookup_order", {"order_id": "A1002"}),
                    tool_use(
                        "t3", "refund_order", {"order_id": "A1002", "amount": 119.99, "reason": "damaged"}
                    ),
                ],
            ),
            # 3. Final answer.
            SimpleNamespace(stop_reason="end_turn", content=[text("Your refund is under review.")]),
        ]
    )

    answer = agent.run_agent(client, registry, "Order A1002 arrived broken.")

    assert answer == "Your refund is under review."
    first_request = client.requests[0]
    assert first_request["model"] == "claude-opus-5-5"
    assert {t["name"] for t in first_request["tools"]} == {"lookup_order", "refund_order"}

    bad_args_result = client.requests[1]["messages"][-1]["content"][0]
    assert bad_args_result["is_error"] is True and "order_id" in bad_args_result["content"]

    parallel_results = client.requests[2]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in parallel_results] == ["t2", "t3"]  # one message, both results
    assert "is_error" not in parallel_results[0]
    assert parallel_results[1]["is_error"] is True and "denied" in parallel_results[1]["content"]

    assert asked == ["refund_order"]
    assert agent.ORDERS["A1002"]["status"] == "delivered"  # nothing was refunded
    assert [e.record["outcome"] for e in audit] == ["invalid_args", "ok", "denied"]
    assert audit.verify() is None


def test_claude_agent_handles_refusal_and_turn_limit() -> None:
    agent = load("claude_agent")
    registry = ToolRegistry([agent.LookupOrder()])
    refused = ScriptedClient([SimpleNamespace(stop_reason="refusal", content=[])])
    assert agent.run_agent(refused, registry, "x") == "[the request was declined]"

    looping = ScriptedClient(
        [
            SimpleNamespace(
                stop_reason="tool_use", content=[tool_use(f"t{i}", "lookup_order", {"order_id": "A1001"})]
            )
            for i in range(3)
        ]
    )
    assert agent.run_agent(looping, registry, "x", max_turns=3) == "[stopped after 3 turns]"


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="needs the mcp extra")
async def test_mcp_example_over_stdio() -> None:
    from mcp import Client, StdioServerParameters

    params = StdioServerParameters(command=sys.executable, args=[str(EXAMPLES / "mcp_server.py")])
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        lookup = await client.call_tool("lookup_order", {"order_id": "A1001"})
        refund = await client.call_tool("refund_order", {"order_id": "A1001", "amount": 10, "reason": "test"})
    assert names == {"lookup_order", "refund_order"}
    assert not lookup.is_error and "Running shoes" in lookup.content[0].text  # type: ignore[union-attr]
    assert refund.is_error and "no approver" in refund.content[0].text  # type: ignore[union-attr]
