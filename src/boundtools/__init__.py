"""Strict, bounded tools for LLM agents."""

from boundtools.audit import GENESIS_HASH, AuditEntry, AuditLog, canonical_json, chain_hash
from boundtools.registry import (
    ApprovalDenied,
    Approver,
    BoundToolsError,
    ToolArgsError,
    ToolRegistry,
    UnknownToolError,
)
from boundtools.tool import Tool, ToolArgs, ToolResult

__version__ = "0.1.0"

__all__ = [
    "GENESIS_HASH",
    "ApprovalDenied",
    "Approver",
    "AuditEntry",
    "AuditLog",
    "BoundToolsError",
    "Tool",
    "ToolArgs",
    "ToolArgsError",
    "ToolRegistry",
    "ToolResult",
    "UnknownToolError",
    "__version__",
    "canonical_json",
    "chain_hash",
]
