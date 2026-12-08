# boundtools

**Strict, bounded tools for LLM agents.** The model can only pick a tool you registered and propose arguments. `boundtools` validates those arguments against a strict schema, requires approval before anything with side effects runs, and records every call (including refused and failed ones) in a tamper-evident, hash-chained audit log.

Works with any model or framework: it produces tool specs in OpenAI, Anthropic and MCP formats, and the only dependency is Pydantic. It can also serve your tools as an MCP server.

```bash
pip install boundtools          # core: Pydantic only
pip install "boundtools[mcp]"   # + MCP server adapter (MCP Python SDK 2.x)
```

## Why

Agent failures that matter in production are rarely "the model said something odd". More often they are:

- the model calls a tool that shouldn't exist, or invents arguments (`{"order_id": "A1", "drop_table": true}`)
- a value is out of range (`limit: 100000`)
- a tool with side effects runs without anyone agreeing to it
- afterwards, nobody can prove which calls happened, in what order

`boundtools` puts one small, testable layer between the model's proposal and your code.

## Quick start

```python
from pydantic import Field
from boundtools import AuditLog, Tool, ToolArgs, ToolRegistry, ToolResult


class LookupArgs(ToolArgs):  # unknown fields are rejected
    order_id: str = Field(max_length=20)
    limit: int = Field(default=5, ge=1, le=50)


class LookupOrder(Tool[LookupArgs]):
    name = "lookup_order"
    description = "Look up an order by id."
    args_model = LookupArgs

    def run(self, args: LookupArgs) -> ToolResult:
        return ToolResult(summary=f"order {args.order_id}", data={"status": "shipped"})


class RefundArgs(ToolArgs):
    order_id: str
    amount: float = Field(gt=0, le=500)


class RefundOrder(Tool[RefundArgs]):
    name = "refund_order"
    description = "Refund an order."
    args_model = RefundArgs
    read_only = False  # side effects -> needs approval

    def run(self, args: RefundArgs) -> ToolResult:
        ...  # call your payments API
        return ToolResult(summary=f"refunded {args.amount}")


def ask_human(tool: str, args) -> bool:
    return input(f"Run {tool} with {args.model_dump()}? [y/N] ").lower() == "y"


audit = AuditLog()
tools = ToolRegistry([LookupOrder(), RefundOrder()], approver=ask_human, audit=audit)

tools.specs("anthropic")  # or "openai" / "mcp": pass to your model
tools.call("lookup_order", '{"order_id": "A1"}')  # JSON string or dict
```

### What happens on a bad call

```python
from boundtools import ToolArgsError

try:
    tools.call("lookup_order", {"order_id": "A1", "limit": 10_000, "drop_table": True})
except ToolArgsError as err:
    print(err)
# invalid arguments for 'lookup_order': limit: Input should be less than or equal to 50;
# drop_table: Extra inputs are not permitted
```

The message is short and specific, so you can hand it back to the model as the tool result and let it correct itself.

| Situation | Raised | Audit `outcome` |
|---|---|---|
| Tool name not registered | `UnknownToolError` | `unknown_tool` |
| Bad JSON, unknown field, wrong type or out of range | `ToolArgsError` | `invalid_args` |
| Side-effect tool, no approver or approver said no | `ApprovalDenied` | `denied` |
| Tool raised | the original exception | `error` |
| Success | (returns `ToolResult`) | `ok` |

Side-effect tools are **denied by default** when no approver is configured. Only an approver returning exactly `True` lets them run.

## Async

Tools and approvers can be `async`. Use `await tools.acall(...)`; `call` refuses async tools with a clear error, so nothing gets silently skipped.

## Read-only mode

```python
safe = tools.read_only_subset()  # e.g. for an exploratory or untrusted session
safe.specs("openai")  # the model never even sees refund_order
```

## Audit log

Each entry stores `hash = SHA-256(previous_hash + canonical_json(record))`.

```python
audit.verify()  # None if intact, else index of the first broken entry
audit.head  # anchor this somewhere external (ticket, WORM storage)
audit.to_jsonl("audit.jsonl")
AuditLog.from_jsonl("audit.jsonl").verify()
```

This detects modified, deleted or re-ordered entries. It does not stop someone with write access who recomputes the whole chain. To guard against that, store `head` outside the system.

## Serve your tools over MCP

```python
import asyncio
from boundtools.mcp_server import run_stdio

asyncio.run(run_stdio(tools, "orders"))  # tools = the ToolRegistry from above
```

Any MCP client (Claude Code, Claude Desktop, Cursor, ...) can now list and call the tools, and every call still goes through the registry: validation, approval and the audit log happen **on the server side**, whatever the client does. Following the MCP spec, problems the model can fix (bad arguments, a refused approval, a tool error) return a result with `is_error: true`, and an unregistered tool name returns a protocol error. Read-only tools are marked with `readOnlyHint`, side-effect tools with `destructiveHint`.

Use `as_mcp_server(registry)` to get the server object for another transport (for example Streamable HTTP), or `as_mcp_server(registry.read_only_subset())` to expose only the safe tools.

## Examples

- [`examples/claude_agent.py`](examples/claude_agent.py): a support agent on Claude. It looks up orders, gets bad arguments rejected and corrects itself, and asks you in the terminal before any refund. It prints the audit log at the end.

  ```bash
  uv sync --extra examples
  ant auth login        # or: export ANTHROPIC_API_KEY=...
  uv run python examples/claude_agent.py "Order A1002 arrived broken. Can I get my money back?"
  ```

- [`examples/mcp_server.py`](examples/mcp_server.py): the same tools as an MCP server over stdio.

  ```bash
  uv sync --extra mcp
  claude mcp add orders -- uv --directory "$PWD" run python examples/mcp_server.py
  ```

Both examples are tested offline in `tests/test_examples.py`, with a scripted model client and a real stdio MCP session.

## Origin

Extracted from [GraphSentinel AI](https://github.com/anish891/graph_sentinel), a security-investigation agent whose tools, approvals and audit trail work this way.

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check . && uv run mypy
```

## License

MIT
