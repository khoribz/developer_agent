"""The core shell tool.

The command is not sandboxed: it can read and change anything the user can.
"""

from pathlib import Path

from pydantic import Field

from developer_agent.settings import HarnessSettings
from developer_agent.tools.base import Tool, ToolArgs, ToolError
from developer_agent.tools.process import ProcessResult, run_process

HINT = "filter with grep, head or tail, or redirect to a file and read parts of it"
# Room for the exit code, stream labels and the timeout message
FRAME_BYTES = 200


class BashArgs(ToolArgs):
    command: str = Field(min_length=1, description="Shell command, run in the workspace")


def format_result(result: ProcessResult, timeout: float, max_bytes: int) -> str:
    if result.exit_code is None:
        status = (
            f"timed out after {timeout:g} s and was killed; output is partial, "
            "and side effects may have happened"
        )
    else:
        status = f"exit code: {result.exit_code}"
    # A short stream leaves its share of the limit to the other one
    budget = max(max_bytes - FRAME_BYTES, 0)
    streams = []
    for stream, other in ((result.stdout, result.stderr), (result.stderr, result.stdout)):
        share = max(budget // 2, budget - other.size)
        streams.append(stream.render(min(share, max_bytes), HINT))
    return f"{status}\nstdout:\n{streams[0]}\nstderr:\n{streams[1]}"


def bash_tool(workspace: Path, settings: HarnessSettings) -> Tool[BashArgs]:
    limit = settings.max_tool_output_bytes

    def run(args: BashArgs) -> str:
        if "\0" in args.command:
            raise ToolError("The command contains a null byte")
        result = run_process(
            ["/bin/bash", "-c", args.command],
            cwd=workspace,
            timeout=settings.tool_timeout_s,
            capture_limit=limit,
        )
        output = format_result(result, settings.tool_timeout_s, limit)
        if result.exit_code != 0:
            raise ToolError(output)
        return output

    return Tool("bash", "run a shell command", BashArgs, run, core=True, narrow_hint=HINT)
