"""A fixed registry that validates, gates and audits every tool call."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from boundtools.audit import AuditLog
from boundtools.tool import Tool, ToolResult

SpecFormat = Literal["openai", "anthropic", "mcp"]
Approver = Callable[[str, BaseModel], bool | Awaitable[bool]]


class BoundToolsError(Exception):
    """Base class for errors raised by the registry."""


class UnknownToolError(BoundToolsError):
    def __init__(self, name: str, available: Iterable[str]) -> None:
        self.name = name
        super().__init__(f"unknown tool {name!r}; available: {', '.join(sorted(available)) or 'none'}")


class ToolArgsError(BoundToolsError):
    """The proposed arguments failed validation. ``str(err)`` is short enough to hand back to a model."""

    def __init__(self, tool: str, problems: list[str]) -> None:
        self.tool = tool
        self.problems = problems
        super().__init__(f"invalid arguments for {tool!r}: " + "; ".join(problems))


class ApprovalDenied(BoundToolsError):
    def __init__(self, tool: str, reason: str) -> None:
        self.tool = tool
        super().__init__(f"{tool!r} was not run: {reason}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ToolRegistry:
    """The complete, fixed set of tools an agent may use.

    Every call goes through the same path: look up the tool by name, validate the arguments
    against its strict model, ask the approver if the tool has side effects, run it, and append
    the outcome to the audit log (when one is given), including failed and refused calls.
    """

    def __init__(
        self,
        tools: Iterable[Tool[Any]],
        *,
        approver: Approver | None = None,
        audit: AuditLog | None = None,
        clock: Callable[[], str] = _utc_now,
    ) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name {tool.name!r}")
            self._tools[tool.name] = tool
        self._approver = approver
        self.audit = audit
        self._clock = clock

    # -- introspection -------------------------------------------------------------------

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self, format: SpecFormat = "openai") -> list[dict[str, Any]]:
        """Tool definitions to send to a model, in OpenAI, Anthropic or MCP shape."""
        out: list[dict[str, Any]] = []
        for t in self._tools.values():
            schema = t.json_schema()
            if format == "openai":
                out.append(
                    {
                        "type": "function",
                        "function": {"name": t.name, "description": t.description, "parameters": schema},
                    }
                )
            elif format == "anthropic":
                out.append({"name": t.name, "description": t.description, "input_schema": schema})
            elif format == "mcp":
                out.append({"name": t.name, "description": t.description, "inputSchema": schema})
            else:
                raise ValueError(f"unknown spec format {format!r}")
        return out

    def read_only_subset(self) -> ToolRegistry:
        """A registry with only the read-only tools, sharing this one's approver and audit log."""
        return ToolRegistry(
            [t for t in self._tools.values() if t.read_only],
            approver=self._approver,
            audit=self.audit,
            clock=self._clock,
        )

    # -- calling -------------------------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, Any] | str | None = None) -> ToolResult:
        """Validate, gate, run and audit a call to a synchronous tool."""
        tool, args = self._prepare(name, arguments)
        if not tool.read_only:
            approved = self._ask_approver(tool, args)
            if inspect.isawaitable(approved):
                _close(approved)
                raise TypeError("the approver is async; use `await registry.acall(...)`")
            self._enforce_approval(tool, args, approved)
        result = self._run(tool, args)
        if inspect.isawaitable(result):
            _close(result)
            raise TypeError(f"tool {name!r} is async; use `await registry.acall(...)`")
        return self._finish(tool, args, result)

    async def acall(self, name: str, arguments: Mapping[str, Any] | str | None = None) -> ToolResult:
        """Like ``call``, but awaits async tools and async approvers."""
        tool, args = self._prepare(name, arguments)
        if not tool.read_only:
            approved = self._ask_approver(tool, args)
            if inspect.isawaitable(approved):
                approved = await approved
            self._enforce_approval(tool, args, approved)
        result = self._run(tool, args)
        if inspect.isawaitable(result):
            try:
                result = await result
            except Exception as exc:
                self._record(tool.name, args.model_dump(mode="json"), "error", error=_describe(exc))
                raise
        return self._finish(tool, args, result)

    # -- internals -----------------------------------------------------------------------

    def _prepare(self, name: str, arguments: Mapping[str, Any] | str | None) -> tuple[Tool[Any], BaseModel]:
        tool = self._tools.get(name)
        if tool is None:
            self._record(name, _loggable(arguments), "unknown_tool")
            raise UnknownToolError(name, self._tools)

        raw: Any = {} if arguments is None else arguments
        if isinstance(raw, str):
            try:
                raw = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                problems = [f"arguments are not valid JSON ({exc.msg})"]
                self._record(name, _loggable(arguments), "invalid_args", error="; ".join(problems))
                raise ToolArgsError(name, problems) from None
        if not isinstance(raw, Mapping):
            problems = ["arguments must be a JSON object"]
            self._record(name, _loggable(arguments), "invalid_args", error=problems[0])
            raise ToolArgsError(name, problems)

        try:
            args = tool.args_model.model_validate(dict(raw))
        except ValidationError as exc:
            problems = [_format_error(e) for e in exc.errors()]
            self._record(name, _loggable(raw), "invalid_args", error="; ".join(problems))
            raise ToolArgsError(name, problems) from None
        return tool, args

    def _ask_approver(self, tool: Tool[Any], args: BaseModel) -> bool | Awaitable[bool]:
        if self._approver is None:
            return False
        return self._approver(tool.name, args)

    def _enforce_approval(self, tool: Tool[Any], args: BaseModel, approved: bool) -> None:
        if approved is True:
            return
        reason = (
            "no approver is configured for tools with side effects" if self._approver is None else "denied"
        )
        self._record(tool.name, args.model_dump(mode="json"), "denied", error=reason)
        raise ApprovalDenied(tool.name, reason)

    def _run(self, tool: Tool[Any], args: BaseModel) -> Any:
        try:
            return tool.run(args)
        except Exception as exc:
            self._record(tool.name, args.model_dump(mode="json"), "error", error=_describe(exc))
            raise

    def _finish(self, tool: Tool[Any], args: BaseModel, result: Any) -> ToolResult:
        if not isinstance(result, ToolResult):
            self._record(
                tool.name, args.model_dump(mode="json"), "error", error="tool did not return a ToolResult"
            )
            raise TypeError(f"tool {tool.name!r} returned {type(result).__name__}, expected ToolResult")
        self._record(tool.name, args.model_dump(mode="json"), "ok", summary=result.summary)
        return result

    def _record(self, tool: str, args: Any, outcome: str, **extra: Any) -> None:
        if self.audit is None:
            return
        self.audit.append({"ts": self._clock(), "tool": tool, "args": args, "outcome": outcome, **extra})


def _format_error(err: Mapping[str, Any]) -> str:
    loc = ".".join(str(p) for p in err.get("loc", ())) or "(arguments)"
    return f"{loc}: {err.get('msg', 'invalid')}"


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _loggable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, list, dict)):
        return value
    if isinstance(value, Mapping):
        return dict(value)
    return repr(value)


def _close(awaitable: Any) -> None:
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()
