"""A customer-support agent on Claude whose tool calls all go through boundtools.

What to watch for when you run it:

* Claude only sees the registered tools, with schemas generated from the argument models.
* If Claude proposes bad arguments, boundtools rejects them and the error goes back as an
  ``is_error`` tool result, so Claude can correct itself.
* ``refund_order`` has side effects, so nothing happens until you approve it in the terminal.
* Every call, including refused ones, ends up in a hash-chained audit log printed at the end.

Run it:

    uv sync --extra examples
    ant auth login            # or: export ANTHROPIC_API_KEY=...
    uv run python examples/claude_agent.py "Order A1002 arrived broken. Can I get my money back?"
"""

from __future__ import annotations

import sys
from typing import Any

from pydantic import BaseModel, Field

from boundtools import AuditLog, BoundToolsError, Tool, ToolArgs, ToolRegistry, ToolResult

MODEL = "claude-opus-5-5"
SYSTEM = (
    "You are a support agent for an online shop. Use the tools to look up orders before answering. "
    "Refunds need human approval; if a refund is denied, tell the customer it is under review."
)

# A tiny in-memory "database" so the example runs without any other services.
ORDERS: dict[str, dict[str, Any]] = {
    "A1001": {"item": "Running shoes", "total": 84.97, "status": "delivered"},
    "A1002": {"item": "Camping tent", "total": 119.99, "status": "delivered"},
}


class LookupArgs(ToolArgs):
    order_id: str = Field(pattern=r"^A\d{4}$", description="Order id, e.g. A1001")


class LookupOrder(Tool[LookupArgs]):
    name = "lookup_order"
    description = "Look up an order's item, total and delivery status by order id."
    args_model = LookupArgs

    def run(self, args: LookupArgs) -> ToolResult:
        order = ORDERS.get(args.order_id)
        if order is None:
            return ToolResult(summary=f"No order {args.order_id} found.")
        return ToolResult(summary=f"Order {args.order_id}: {order}", data=order)


class RefundArgs(ToolArgs):
    order_id: str = Field(pattern=r"^A\d{4}$")
    amount: float = Field(gt=0, le=500, description="Refund amount in USD, at most the order total")
    reason: str = Field(max_length=200)


class RefundOrder(Tool[RefundArgs]):
    name = "refund_order"
    description = "Issue a refund for an order. Requires human approval."
    args_model = RefundArgs
    read_only = False

    def run(self, args: RefundArgs) -> ToolResult:
        order = ORDERS.get(args.order_id)
        if order is None or args.amount > order["total"]:
            raise ValueError("refund exceeds the order total")
        order["status"] = "refunded"
        return ToolResult(summary=f"Refunded ${args.amount:.2f} for {args.order_id}.")


def ask_in_terminal(tool: str, args: BaseModel) -> bool:
    answer = input(f"\n[approval] {tool} {args.model_dump()} - allow? [y/N] ")
    return answer.strip().lower() == "y"


def run_tool_calls(registry: ToolRegistry, content: list[Any]) -> list[dict[str, Any]]:
    """Run every tool_use block through the registry. All results go back in one user message."""
    results = []
    for block in content:
        if block.type != "tool_use":
            continue
        try:
            output = registry.call(block.name, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output.summary})
        except BoundToolsError as err:
            # Unknown tool, invalid arguments or a refused approval: tell the model exactly why.
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": str(err), "is_error": True}
            )
        except Exception as err:
            # The tool itself failed. boundtools has audited it; give the model a short reason only.
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"{block.name} failed: {err}",
                    "is_error": True,
                }
            )
    return results


def run_agent(client: Any, registry: ToolRegistry, task: str, *, max_turns: int = 20) -> str:
    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    for _ in range(max_turns):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=registry.specs("anthropic"),
            messages=messages,
            output_config={"effort": "medium"},
            # If a safety classifier declines, retry on a suitable fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        # Append the full content (not just text) so thinking and tool_use blocks are preserved.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            messages.append({"role": "user", "content": run_tool_calls(registry, response.content)})
            continue
        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason == "refusal":
            return "[the request was declined]"
        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "max_tokens":
            text += "\n[stopped: reached max_tokens]"
        return text
    return f"[stopped after {max_turns} turns]"


def main() -> None:
    import anthropic

    task = " ".join(sys.argv[1:]) or "Order A1002 arrived broken. Can I get my money back?"
    audit = AuditLog()
    registry = ToolRegistry([LookupOrder(), RefundOrder()], approver=ask_in_terminal, audit=audit)

    print(run_agent(anthropic.Anthropic(), registry, task))

    print("\n--- audit log ---")
    for i, entry in enumerate(audit):
        r = entry.record
        print(f"{i}  {r['outcome']:<12} {r['tool']:<14} {r['args']}  {entry.hash[:12]}")
    broken = audit.verify()
    print("chain intact" if broken is None else f"chain broken at entry {broken}")


if __name__ == "__main__":
    main()
