"""Keep file tool paths inside the workspace."""

from pathlib import Path

from developer_agent.tools.base import ToolError


def resolve_inside(workspace: Path, path: str) -> Path:
    """Resolve `..` and symlinks, then require the result to be inside the workspace.

    This guards the file tools only: bash is not restricted.
    """
    if "\0" in path:
        raise ToolError("The path contains a null byte")
    root = workspace.resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ToolError(f"{path} is outside the workspace")
    return resolved
