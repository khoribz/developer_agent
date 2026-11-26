"""Assemble the system prompt and the tools of one run."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from developer_agent.prompt import catalog_prompt, eager_prompt
from developer_agent.settings import HarnessSettings
from developer_agent.skills.registry import SkillRegistry
from developer_agent.tools.base import Tool
from developer_agent.tools.bash import bash_tool
from developer_agent.tools.files import file_tools
from developer_agent.tools.loader import Loader
from developer_agent.tools.registry import ToolRegistry
from developer_agent.tools.tests import run_tests_tool

type Mode = Literal["full", "eager"]


@dataclass(frozen=True)
class Toolset:
    system_prompt: str
    registry: ToolRegistry
    """The tools that are sent in the `tools` array."""
    loader: Loader | None
    """None in eager mode. Holds the state of one run."""


def build_toolset(
    workspace: Path,
    settings: HarnessSettings,
    mode: Mode,
    *,
    skills: SkillRegistry | None = None,
) -> Toolset:
    """`full` loads skills and tools on demand; `eager` sends all of them up front."""
    if skills is None:
        skills = SkillRegistry.packaged(settings.max_skill_bytes)
    core: list[Tool[Any]] = [bash_tool(workspace, settings)]
    loadable = [*file_tools(workspace, settings), run_tests_tool(workspace, settings)]
    limit = settings.max_tool_output_bytes
    if mode == "eager":
        return Toolset(eager_prompt(skills), ToolRegistry([*core, *loadable], limit), None)
    loader = Loader(skills, loadable, [tool.name for tool in core], limit)
    registry = ToolRegistry(
        [*core, *loader.tools()], limit, indirect=[tool.name for tool in loadable]
    )
    return Toolset(catalog_prompt(skills, loadable), registry, loader)
