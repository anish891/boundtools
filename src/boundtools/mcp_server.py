"""Expose a ToolRegistry as an MCP server.

Requires the ``mcp`` extra (MCP Python SDK 2.x)::

    pip install "boundtools[mcp]"

Every ``tools/call`` request goes through ``ToolRegistry.acall``, so validation, approval for
side-effect tools and audit logging apply exactly as they do in-process. Following the MCP spec:

* problems the model can fix (invalid arguments, a refused approval, an error raised by the
  tool) come back as a result with ``is_error=True`` so the model can see them and retry;
* a tool name that isn't registered is a protocol error (JSON-RPC ``-32602``).
"""

from __future__ import annotations

from typing import Any

try:
    import mcp_types as types
    from mcp.server.lowlevel import Server
    from mcp.shared.exceptions import MCPError
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError('boundtools.mcp_server needs the MCP SDK: pip install "boundtools[mcp]"') from exc

from boundtools.registry import ApprovalDenied, ToolArgsError, ToolRegistry, UnknownToolError

__all__ = ["as_mcp_server", "list_tools", "run_stdio"]


def list_tools(registry: ToolRegistry) -> list[types.Tool]:
    """The registry's tools as MCP ``Tool`` objects, with read-only/destructive hints."""
    tools = []
    for spec in registry.specs("mcp"):
        tool = registry.get(spec["name"])
        assert tool is not None
        tools.append(
            types.Tool(
                name=spec["name"],
                description=spec["description"],
                input_schema=spec["inputSchema"],
                annotations=types.ToolAnnotations(
                    read_only_hint=tool.read_only,
                    destructive_hint=not tool.read_only,
                ),
            )
        )
    return tools


def as_mcp_server(
    registry: ToolRegistry,
    name: str = "boundtools",
    *,
    version: str = "",
    instructions: str | None = None,
) -> Server[Any]:
    """Build an MCP server whose tools are exactly the registry's tools."""
    tools = list_tools(registry)

    async def on_list_tools(ctx: Any, params: types.PaginatedRequestParams | None) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        try:
            result = await registry.acall(params.name, params.arguments or {})
        except UnknownToolError as exc:
            raise MCPError(types.INVALID_PARAMS, str(exc)) from None
        except (ToolArgsError, ApprovalDenied) as exc:
            return _error(str(exc))
        except Exception as exc:
            # The registry has already audited the failure; give the model a short reason.
            return _error(f"tool {params.name!r} failed: {type(exc).__name__}: {exc}")
        return types.CallToolResult(
            content=[types.TextContent(text=result.summary)],
            structured_content=result.data or None,
        )

    return Server(
        name,
        version=version,
        instructions=instructions,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def run_stdio(registry: ToolRegistry, name: str = "boundtools", **kwargs: Any) -> None:
    """Serve the registry over stdio, the transport desktop MCP clients launch servers with."""
    from mcp.server.stdio import stdio_server

    server = as_mcp_server(registry, name, **kwargs)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(text=message)], is_error=True)
