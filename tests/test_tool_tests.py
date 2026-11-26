from pathlib import Path

import pytest

from developer_agent.settings import HarnessSettings
from developer_agent.tools.base import ToolResult
from developer_agent.tools.tests import run_tests_tool

SUITE = """
def test_good():
    assert True


def test_bad():
    assert 1 + 1 == 3
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "test_sample.py").write_text(SUITE)
    return tmp_path


def call(workspace: Path, timeout: float = 30, /, **arguments: object) -> ToolResult:
    return run_tests_tool(workspace, HarnessSettings(tool_timeout_s=timeout)).run(arguments, 8192)


def test_reports_failures(workspace: Path) -> None:
    result = call(workspace)

    assert not result.ok
    assert "1 failed, 1 passed" in result.output
    assert "assert (1 + 1) == 3" in result.output


def test_runs_selected_test(workspace: Path) -> None:
    result = call(workspace, path="test_sample.py::test_good")

    assert result.ok
    assert "1 passed" in result.output


def test_leaves_no_cache_in_workspace(workspace: Path) -> None:
    call(workspace)

    assert not (workspace / ".pytest_cache").exists()


@pytest.mark.parametrize("path", ["..", "../x.py::test_a"])
def test_rejects_paths_outside_workspace(workspace: Path, path: str) -> None:
    assert "outside the workspace" in call(workspace, path=path).output


def test_option_cannot_be_passed_as_path(workspace: Path) -> None:
    result = call(workspace, path="--help")

    assert not result.ok
    assert "usage:" not in result.output


def test_hanging_test_times_out(tmp_path: Path) -> None:
    (tmp_path / "test_hang.py").write_text("import time\ndef test_x():\n    time.sleep(30)\n")

    result = call(tmp_path, 2)

    assert not result.ok
    assert "timed out" in result.output
