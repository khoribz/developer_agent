"""Look tools up by name."""

import copy
import json
from collections.abc import Collection, Sequence
from typing import Any

from developer_agent.tools.base import Tool, ToolResult
from developer_agent.tools.output import truncate
from developer_agent.types import ToolSpec


class ToolRegistry:
    def __init__(
        self,
        tools: Sequence[Tool[Any]],
        max_output_bytes: int,
        *,
        indirect: Collection[str] = (),
    ) -> None:
        """`indirect` names tools that are reached through use_tool."""
        self._indirect = frozenset(indirect)
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool
        self._max_output_bytes = max_output_bytes
        self._specs: list[ToolSpec] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": json.loads(tool.schema_json()),
                },
            }
            for tool in self._tools.values()
        ]

    def specs(self) -> list[ToolSpec]:
        """The `tools` array of a request: the same content and order every time."""
        return copy.deepcopy(self._specs)

    def run(self, name: str, arguments: object) -> ToolResult:
        if tool := self._tools.get(name):
            return tool.run(arguments, self._max_output_bytes)
        if name in self._indirect:
            return ToolResult(
                f'{name} cannot be called directly: load("{name}"), then call it with '
                f'use_tool(name="{name}", arguments={{...}})',
                ok=False,
            )
        message = f"Unknown tool. Available tools: {', '.join(self._tools)}. Requested: {name}"
        return ToolResult(truncate(message, self._max_output_bytes, "use a listed name"), ok=False)
