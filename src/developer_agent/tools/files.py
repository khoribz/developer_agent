"""Loadable tools for reading, changing and searching files."""

import re
from pathlib import Path
from typing import Any

from pydantic import Field

from developer_agent.settings import HarnessSettings
from developer_agent.tools.base import Tool, ToolArgs, ToolError
from developer_agent.tools.process import run_process
from developer_agent.tools.workspace import resolve_inside

MAX_FILE_BYTES = 2_000_000
SKIPPED_DIRS = (".git", ".venv", "__pycache__")
PATH_FIELD = Field(min_length=1, description="Path relative to the workspace")


class ReadFileArgs(ToolArgs):
    path: str = PATH_FIELD
    start_line: int = Field(default=1, ge=1, description="First line, counted from 1")
    end_line: int | None = Field(default=None, ge=1, description="Last line, inclusive")


class WriteFileArgs(ToolArgs):
    path: str = PATH_FIELD
    content: str = Field(description="The whole new content of the file")


class EditFileArgs(ToolArgs):
    path: str = PATH_FIELD
    old: str = Field(min_length=1, description="Exact text that occurs once in the file")
    new: str = Field(description="Replacement text")


class GrepArgs(ToolArgs):
    pattern: str = Field(min_length=1, description="Extended regular expression")
    path: str = Field(default=".", min_length=1, description="File or directory to search")


def _read_text(file: Path, name: str) -> str:
    # is_file also rejects FIFOs and devices, which could block or never end
    if not file.is_file():
        raise ToolError(f"{name} is not a file")
    if file.stat().st_size > MAX_FILE_BYTES:
        raise ToolError(f"{name} is too large; use bash to read parts of it")
    try:
        # Bytes keep the line endings as they are
        return file.read_bytes().decode()
    except UnicodeDecodeError:
        raise ToolError(f"{name} is not UTF-8 text") from None


def file_tools(workspace: Path, settings: HarnessSettings) -> list[Tool[Any]]:
    def read_file(args: ReadFileArgs) -> str:
        lines = _read_text(resolve_inside(workspace, args.path), args.path).split("\n")
        if lines[-1] == "":
            lines.pop()
        last = len(lines) if args.end_line is None else min(args.end_line, len(lines))
        if args.end_line is not None and args.end_line < args.start_line:
            raise ToolError("end_line must not be smaller than start_line")
        if args.start_line > max(len(lines), 1):
            raise ToolError(f"{args.path} has {len(lines)} lines")
        numbered = "\n".join(
            f"{number}\t{lines[number - 1].removesuffix('\r')}"
            for number in range(args.start_line, last + 1)
        )
        if args.start_line == 1 and last == len(lines):
            return numbered
        return f"{numbered}\n[lines {args.start_line}-{last} of {len(lines)}]"

    def write_file(args: WriteFileArgs) -> str:
        file = resolve_inside(workspace, args.path)
        if file.exists() and not file.is_file():
            raise ToolError(f"{args.path} is not a file")
        file.parent.mkdir(parents=True, exist_ok=True)
        size = file.write_bytes(args.content.encode())
        return f"wrote {size} bytes to {args.path}"

    def edit_file(args: EditFileArgs) -> str:
        file = resolve_inside(workspace, args.path)
        text = _read_text(file, args.path)
        count = text.count(args.old)
        if count == 0:
            raise ToolError(
                f"The old text was not found in {args.path}; read the file and copy it exactly"
            )
        if count > 1:
            raise ToolError(
                f"The old text occurs {count} times in {args.path}; add surrounding lines"
            )
        file.write_bytes(text.replace(args.old, args.new).encode())
        return f"edited {args.path}"

    def grep(args: GrepArgs) -> str:
        target = resolve_inside(workspace, args.path)
        if "\0" in args.pattern:
            raise ToolError("The pattern contains a null byte")
        relative = target.relative_to(workspace.resolve())
        # A subprocess gives a timeout, which Python's re cannot
        result = run_process(
            [
                "grep",
                "-rnIE",
                *(f"--exclude-dir={name}" for name in SKIPPED_DIRS),
                "-e",
                args.pattern,
                "--",
                str(relative),
            ],
            cwd=workspace,
            timeout=settings.tool_timeout_s,
            capture_limit=settings.max_tool_output_bytes,
        )
        limit = settings.max_tool_output_bytes
        output = result.stdout.render(limit, "use a narrower pattern or path")
        if result.exit_code is None:
            raise ToolError(f"grep timed out; partial output:\n{output}")
        if result.exit_code == 1:
            return "no matches"
        if result.exit_code != 0:
            raise ToolError(f"grep failed: {result.stderr.render(limit, 'fix the pattern')}")
        # BSD and GNU grep prefix results of a "." search with "./"
        return re.sub(r"(?m)^\./", "", output) if str(relative) == "." else output

    return [
        Tool(
            "read_file",
            "read a file with line numbers, by range",
            ReadFileArgs,
            read_file,
            narrow_hint="pass start_line and end_line",
        ),
        Tool("write_file", "create or overwrite a file", WriteFileArgs, write_file),
        Tool("edit_file", "replace an exact string in a file", EditFileArgs, edit_file),
        Tool(
            "grep",
            "search files by regex",
            GrepArgs,
            grep,
            narrow_hint="use a narrower pattern or path",
        ),
    ]
