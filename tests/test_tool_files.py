import os
from pathlib import Path

import pytest

from developer_agent.settings import HarnessSettings
from developer_agent.tools.base import ToolResult
from developer_agent.tools.files import file_tools


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text("one\ntwo\nthree\n")
    (tmp_path / "outside.txt").write_text("OUTSIDE two\n")
    return root


def call(workspace: Path, name: str, /, **arguments: object) -> ToolResult:
    tools = {tool.name: tool for tool in file_tools(workspace, HarnessSettings())}
    return tools[name].run(arguments, 8192)


def test_file_tools_are_loadable_not_core(workspace: Path) -> None:
    tools = file_tools(workspace, HarnessSettings())

    assert [tool.name for tool in tools] == ["read_file", "write_file", "edit_file", "grep"]
    assert not any(tool.core for tool in tools)


def test_read_file_numbers_lines(workspace: Path) -> None:
    result = call(workspace, "read_file", path="pkg/mod.py")

    assert result == ToolResult("1\tone\n2\ttwo\n3\tthree", ok=True)


def test_read_file_returns_range(workspace: Path) -> None:
    result = call(workspace, "read_file", path="pkg/mod.py", start_line=2, end_line=2)

    assert result.output == "2\ttwo\n[lines 2-2 of 3]"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"path": "pkg/mod.py", "start_line": 9}, "has 3 lines"),
        ({"path": "pkg/mod.py", "start_line": 3, "end_line": 2}, "end_line"),
        ({"path": "absent.py"}, "not a file"),
        ({"path": "pkg"}, "not a file"),
    ],
)
def test_read_file_errors(workspace: Path, arguments: dict[str, object], expected: str) -> None:
    result = call(workspace, "read_file", **arguments)

    assert not result.ok
    assert expected in result.output


def test_read_file_rejects_binary_and_huge_files(workspace: Path) -> None:
    (workspace / "binary").write_bytes(b"\xff\xfe")
    (workspace / "huge").write_bytes(b"x" * 3_000_000)

    assert "not UTF-8" in call(workspace, "read_file", path="binary").output
    assert "too large" in call(workspace, "read_file", path="huge").output


def test_read_file_does_not_block_on_fifo(workspace: Path) -> None:
    os.mkfifo(workspace / "fifo")

    assert "not a file" in call(workspace, "read_file", path="fifo").output


def test_write_file_creates_parents_and_keeps_bytes(workspace: Path) -> None:
    result = call(workspace, "write_file", path="new/dir/a.txt", content="a\r\nб\n")

    assert result.ok
    assert (workspace / "new/dir/a.txt").read_bytes() == "a\r\nб\n".encode()


def test_absolute_path_inside_workspace_is_allowed(workspace: Path) -> None:
    assert call(workspace, "read_file", path=str(workspace / "pkg/mod.py")).ok


def test_edit_file_replaces_one_match_and_keeps_line_endings(workspace: Path) -> None:
    (workspace / "crlf.txt").write_bytes(b"a\r\nb\r\n")

    result = call(workspace, "edit_file", path="crlf.txt", old="b", new="c")

    assert result.ok
    assert (workspace / "crlf.txt").read_bytes() == b"a\r\nc\r\n"


@pytest.mark.parametrize(
    ("old", "expected"),
    [("absent", "not found"), ("o", "2 times"), ("", "at least 1 character")],
)
def test_edit_file_needs_exactly_one_match(workspace: Path, old: str, expected: str) -> None:
    before = (workspace / "pkg/mod.py").read_text()

    result = call(workspace, "edit_file", path="pkg/mod.py", old=old, new="X")

    assert not result.ok
    assert expected in result.output
    assert (workspace / "pkg/mod.py").read_text() == before


@pytest.mark.parametrize("path", ["../outside.txt", "pkg/../../outside.txt", "link", "linkdir/x"])
@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("read_file", {}),
        ("write_file", {"content": "hacked"}),
        ("edit_file", {"old": "two", "new": "hacked"}),
        ("grep", {"pattern": "two"}),
    ],
)
def test_paths_outside_workspace_are_rejected(
    workspace: Path, path: str, name: str, extra: dict[str, str]
) -> None:
    (workspace / "link").symlink_to(workspace.parent / "outside.txt")
    (workspace / "linkdir").symlink_to(workspace.parent)

    result = call(workspace, name, path=path, **extra)

    assert not result.ok
    assert "outside the workspace" in result.output
    assert (workspace.parent / "outside.txt").read_text() == "OUTSIDE two\n"
    assert not (workspace.parent / "x").exists()


def test_absolute_path_outside_workspace_is_rejected(workspace: Path) -> None:
    result = call(workspace, "read_file", path=str(workspace.parent / "outside.txt"))

    assert "outside the workspace" in result.output


def test_grep_finds_matches_with_line_numbers(workspace: Path) -> None:
    result = call(workspace, "grep", pattern="t(wo|hree)")

    assert result == ToolResult("pkg/mod.py:2:two\npkg/mod.py:3:three\n", ok=True)


def test_grep_does_not_follow_symlinks_out_of_workspace(workspace: Path) -> None:
    (workspace / "link").symlink_to(workspace.parent / "outside.txt")
    (workspace / "linkdir").symlink_to(workspace.parent)

    result = call(workspace, "grep", pattern="two")

    assert "OUTSIDE" not in result.output


def test_grep_skips_tool_directories(workspace: Path) -> None:
    (workspace / ".git").mkdir()
    (workspace / ".git" / "x").write_text("two\n")

    assert ".git" not in call(workspace, "grep", pattern="two").output


def test_grep_without_matches_is_not_a_failure(workspace: Path) -> None:
    assert call(workspace, "grep", pattern="zzz") == ToolResult("no matches", ok=True)


@pytest.mark.parametrize("pattern", ["--help", "-r"])
def test_grep_treats_pattern_as_pattern(workspace: Path, pattern: str) -> None:
    assert call(workspace, "grep", pattern=pattern).output == "no matches"


def test_grep_reports_bad_pattern(workspace: Path) -> None:
    result = call(workspace, "grep", pattern="(")

    assert not result.ok
    assert "grep failed" in result.output
