"""Tool primitives.

A model may only *select* a registered tool and *propose* arguments. The arguments are validated
against a strict Pydantic model (unknown fields rejected) before anything runs.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict


class ToolArgs(BaseModel):
    """Base class for tool arguments. Unknown fields are rejected and strings are stripped."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


@dataclass
class ToolResult:
    """What a tool returns: a short summary for the model plus structured data."""

    summary: str
    data: dict[str, Any] = field(default_factory=dict)


A = TypeVar("A", bound=ToolArgs)


class Tool(ABC, Generic[A]):
    """A single bounded capability.

    Subclasses set ``name``, ``description`` and ``args_model`` and implement ``run``, which may
    be a plain or an ``async`` method. Set ``read_only = False`` for anything with side effects;
    the registry then requires approval before running it.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    args_model: ClassVar[type[ToolArgs]]
    read_only: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        for attr in ("name", "description", "args_model"):
            if not hasattr(cls, attr):
                raise TypeError(f"{cls.__name__} must define class attribute {attr!r}")
        if not (isinstance(cls.args_model, type) and issubclass(cls.args_model, ToolArgs)):
            raise TypeError(f"{cls.__name__}.args_model must subclass boundtools.ToolArgs")

    @abstractmethod
    def run(self, args: A) -> Any:
        """Execute the tool. Return a ToolResult (or an awaitable of one)."""

    def json_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return schema
