"""Loadable tool that runs pytest in the workspace."""

import sys
from pathlib import Path

from pydantic import Field

from developer_agent.settings import HarnessSettings
from developer_agent.tools.base import Tool, ToolArgs, ToolError
from developer_agent.tools.bash import format_result
from developer_agent.tools.process import run_process
from developer_agent.tools.workspace import resolve_inside

HINT = "run one test file or one test"


class RunTestsArgs(ToolArgs):
    path: str = Field(
        default=".",
        min_length=1,
        description="Test file, directory or node id such as tests/test_a.py::test_b",
    )


def run_tests_tool(workspace: Path, settings: HarnessSettings) -> Tool[RunTestsArgs]:
    def run_tests(args: RunTestsArgs) -> str:
        file, separator, node = args.path.partition("::")
        # An absolute path cannot be mistaken for a pytest option
        target = f"{resolve_inside(workspace, file or '.')}{separator}{node}"
        limit = settings.max_tool_output_bytes
        result = run_process(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "--color=no",
                "-p",
                "no:cacheprovider",
                f"--rootdir={workspace.resolve()}",
                target,
            ],
            cwd=workspace,
            timeout=settings.tool_timeout_s,
            capture_limit=limit,
        )
        output = format_result(result, settings.tool_timeout_s, limit)
        if result.exit_code != 0:
            raise ToolError(output)
        return output

    return Tool(
        "run_tests",
        "run pytest and return a short report",
        RunTestsArgs,
        run_tests,
        narrow_hint=HINT,
    )
