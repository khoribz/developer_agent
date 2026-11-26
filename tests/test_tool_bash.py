import os
import time
from pathlib import Path

import pytest

from developer_agent.settings import HarnessSettings
from developer_agent.tools.base import ToolResult
from developer_agent.tools.bash import bash_tool


def run(workspace: Path, command: str, timeout: float = 10, limit: int = 8192) -> ToolResult:
    tool = bash_tool(
        workspace, HarnessSettings(tool_timeout_s=timeout, max_tool_output_bytes=limit)
    )
    return tool.run({"command": command}, limit)


def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until_dead(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while is_alive(pid) and time.monotonic() < deadline:
        os.sched_yield()
    return not is_alive(pid)


def test_bash_is_a_core_tool(tmp_path: Path) -> None:
    assert bash_tool(tmp_path, HarnessSettings()).core


def test_runs_in_workspace(tmp_path: Path) -> None:
    (tmp_path / "marker.txt").write_text("")

    result = run(tmp_path, "ls")

    assert result.ok
    assert "exit code: 0" in result.output
    assert "marker.txt" in result.output


def test_failure_returns_exit_code_and_both_streams(tmp_path: Path) -> None:
    result = run(tmp_path, "echo out; echo err >&2; exit 3")

    assert not result.ok
    assert result.output == "exit code: 3\nstdout:\nout\n\nstderr:\nerr\n"


def test_stdin_is_closed(tmp_path: Path) -> None:
    assert run(tmp_path, "cat", timeout=5).ok


def test_environment_has_no_llm_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "marker-7f3a-llm")
    monkeypatch.setenv("OPENAI_API_KEY", "marker-7f3a-openai")
    monkeypatch.setenv("HARMLESS", "visible")

    result = run(tmp_path, "env")

    assert "HARMLESS=visible" in result.output
    assert "marker-7f3a" not in result.output
    assert "LLM_API_KEY=" not in result.output
    assert "OPENAI_API_KEY=" not in result.output


def test_timeout_kills_child_processes_and_keeps_partial_output(tmp_path: Path) -> None:
    started = time.monotonic()

    result = run(tmp_path, "sleep 30 & echo $! > pid; echo partial; wait", timeout=0.5)

    assert time.monotonic() - started < 5
    assert not result.ok
    assert "timed out after 0.5 s" in result.output
    assert "side effects" in result.output
    assert "partial" in result.output
    assert wait_until_dead(int((tmp_path / "pid").read_text()))


def test_background_process_does_not_hold_the_call(tmp_path: Path) -> None:
    started = time.monotonic()

    result = run(tmp_path, "sleep 30 & echo $! > pid; echo done", timeout=20)

    assert time.monotonic() - started < 5
    assert result.ok
    assert "done" in result.output
    assert wait_until_dead(int((tmp_path / "pid").read_text()))


def test_huge_output_is_capped(tmp_path: Path) -> None:
    result = run(
        tmp_path, "echo FIRST; head -c 5000000 /dev/zero | tr '\\0' x; echo LAST", limit=1000
    )

    assert len(result.output.encode()) <= 1000
    assert "FIRST" in result.output
    assert "LAST" in result.output
    assert "truncated" in result.output


def test_endless_output_ends_by_timeout(tmp_path: Path) -> None:
    result = run(tmp_path, "yes", timeout=0.5, limit=1000)

    assert "timed out" in result.output
    assert len(result.output.encode()) <= 1000


def test_long_stdout_does_not_hide_short_stderr(tmp_path: Path) -> None:
    result = run(
        tmp_path, "head -c 100000 /dev/zero | tr '\\0' x; echo WHY >&2; exit 1", limit=1000
    )

    assert "WHY" in result.output
    assert len(result.output.encode()) <= 1000


def test_invalid_utf8_does_not_crash(tmp_path: Path) -> None:
    assert run(tmp_path, "printf '\\377ok'").output.endswith("ok\nstderr:\n")


def test_null_byte_in_command_is_an_error_for_the_model(tmp_path: Path) -> None:
    assert not run(tmp_path, "echo \0").ok
