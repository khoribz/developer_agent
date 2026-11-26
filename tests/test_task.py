import pytest

import task


def test_call_tool_unknown_tool_returns_error() -> None:
    assert task.call_tool("nope", {}) == "Error: unknown tool 'nope'"


def test_call_tool_bad_arguments_returns_error() -> None:
    assert task.call_tool("bash", {"wrong": 1}).startswith("Error calling bash:")


def test_run_bash_reports_exit_code_and_stderr() -> None:
    result = task.run_bash("echo oops >&2; exit 3")

    assert result.startswith("Exit code: 3")
    assert "STDERR:\noops" in result


def test_agent_loop_stops_on_final_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(task, "call_llm", lambda messages: ("done", []))

    task.agent_loop("hi")

    assert "Agent finished" in capsys.readouterr().out
