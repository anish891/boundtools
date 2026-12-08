"""Serve the support tools from claude_agent.py over MCP (stdio).

Any MCP client can then use them, with boundtools' validation, approval and audit applied on
the server side. Refunds are denied here because a stdio server has no terminal to ask in:
swap in your own approver (a ticket queue, a chat message, ...) to allow them.

Run it:

    uv sync --extra mcp
    # Claude Code:
    claude mcp add orders -- uv --directory /path/to/boundtools run python examples/mcp_server.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from claude_agent import LookupOrder, RefundOrder  # noqa: E402

from boundtools import AuditLog, ToolRegistry  # noqa: E402
from boundtools.mcp_server import run_stdio  # noqa: E402

if __name__ == "__main__":
    audit = AuditLog()
    registry = ToolRegistry([LookupOrder(), RefundOrder()], audit=audit)  # no approver: refunds denied
    try:
        asyncio.run(run_stdio(registry, "orders", instructions="Look up and refund shop orders."))
    finally:
        audit.to_jsonl(Path(__file__).with_name("orders-audit.jsonl"))
