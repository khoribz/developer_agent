"""The `load` and `use_tool` core tools.

Everything the model learns about a skill or a tool arrives as a tool result at the
end of the history, so the `tools` array and the system prompt never change.
"""

from collections.abc import Collection, Sequence
from typing import Any

from pydantic import Field

from developer_agent.skills.registry import SkillRegistry
from developer_agent.tools.base import Tool, ToolArgs, ToolError
from developer_agent.types import Message

MAX_NAME_CHARS = 100


class LoadArgs(ToolArgs):
    name: str = Field(min_length=1, description="Name of a skill or a tool from the catalog")


class UseToolArgs(ToolArgs):
    name: str = Field(min_length=1, description="Name of a loaded tool")
    arguments: dict[str, Any] = Field(description="Arguments that match the tool's schema")


class Loader:
    """Keeps track of what is in the history. Create one per run."""

    def __init__(
        self,
        skills: SkillRegistry,
        loadable: Sequence[Tool[Any]],
        core: Collection[str],
        max_output_bytes: int,
    ) -> None:
        self._max_output_bytes = max_output_bytes
        self._core = {*core, "load", "use_tool"}
        self._tools = {tool.name: tool for tool in loadable}
        self._skill_names = [skill.name for skill in skills]
        self._texts: dict[str, str] = {
            skill.name: f"Skill {skill.name}:\n\n{skill.body}" for skill in skills
        }
        for tool in loadable:
            if tool.name in self._texts or tool.name in self._core:
                raise ValueError(f"The name {tool.name} is used twice")
            self._texts[tool.name] = (
                f"Tool {tool.name}: {tool.description}\n"
                f'Call it with use_tool(name="{tool.name}", arguments={{...}}). '
                f"JSON Schema of the arguments:\n{tool.schema_json()}"
            )
        for name, text in self._texts.items():
            if len(text.encode()) > max_output_bytes:
                raise ValueError(f"The text of {name} is longer than max_tool_output_bytes")
        self._loaded: set[str] = set()

    def tools(self) -> list[Tool[Any]]:
        return [
            Tool("load", "load a skill or a tool schema by name", LoadArgs, self._load, core=True),
            Tool("use_tool", "call a loaded tool by name", UseToolArgs, self._use, core=True),
        ]

    def sync(self, messages: Sequence[Message]) -> str | None:
        """Recompute what is loaded after the history was rewritten.

        Something counts as loaded only if the whole text returned by `load` is there.
        Returns a message for the model if something it had loaded is gone.
        """
        load_calls = {
            call["id"]
            for message in messages
            if message["role"] == "assistant"
            for call in message.get("tool_calls") or []
            if call["function"]["name"] == "load"
        }
        results = {
            message["content"]
            for message in messages
            if message["role"] == "tool" and message["tool_call_id"] in load_calls
        }
        before = self._loaded
        self._loaded = {name for name, text in self._texts.items() if text in results}
        removed = sorted(before - self._loaded)
        if not removed:
            return None
        # The names come from the registry, not from the model or tool output
        return (
            "Compaction removed the texts of these loaded skills and tools: "
            f"{', '.join(removed)}. Call load again before you use one of them."
        )

    def _load(self, args: LoadArgs) -> str:
        if args.name in self._core:
            return f"{args.name} is always available; call it directly."
        if args.name not in self._texts:
            raise ToolError(
                f"Unknown name. Skills: {', '.join(self._skill_names)}. "
                f"Tools: {', '.join(self._tools)}. Requested: {args.name[:MAX_NAME_CHARS]}"
            )
        if args.name in self._loaded:
            return f"{args.name} is already loaded; its text is above in this conversation."
        self._loaded.add(args.name)
        return self._texts[args.name]

    def _use(self, args: UseToolArgs) -> str:
        name = args.name[:MAX_NAME_CHARS]
        if name in self._core:
            raise ToolError(f"{name} is not called through use_tool; call it directly")
        if name in self._skill_names:
            raise ToolError(f"{name} is a skill, not a tool: load it and follow its text")
        tool = self._tools.get(args.name)
        if tool is None:
            raise ToolError(f"Unknown tool {name}. Loadable tools: {', '.join(self._tools)}")
        if tool.name not in self._loaded:
            raise ToolError(f'{name} is not loaded. Call load("{name}") first to get its schema')
        result = tool.run(args.arguments, self._max_output_bytes)
        if not result.ok:
            raise ToolError(result.output)
        return result.output
