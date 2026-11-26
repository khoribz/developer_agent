import json
import logging

import pytest
from pydantic import Field

from developer_agent.tools.base import Tool, ToolArgs, ToolError, ToolResult


class EchoArgs(ToolArgs):
    text: str
    times: int = Field(default=1, ge=1)


def echo(args: EchoArgs) -> str:
    return args.text * args.times


def make_tool() -> Tool[EchoArgs]:
    return Tool("echo", "repeat a text", EchoArgs, echo, narrow_hint="send less text")


def test_run_validates_and_calls_handler() -> None:
    assert make_tool().run({"text": "ab", "times": 2}, 100) == ToolResult("abab", ok=True)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({}, "text: Field required"),
        ({"text": "a", "extra": 1}, "extra: Extra inputs are not permitted"),
        ({"text": 5}, "text: Input should be a valid string"),
        ({"text": "a", "times": "2"}, "times: Input should be a valid integer"),
        ({"text": "a", "times": 0}, "times: Input should be greater than or equal to 1"),
        (["a"], "arguments:"),
        (None, "arguments:"),
    ],
)
def test_run_reports_bad_arguments(arguments: object, expected: str) -> None:
    result = make_tool().run(arguments, 1000)

    assert not result.ok
    assert result.output.startswith("Invalid arguments for echo")
    assert expected in result.output


def test_schema_is_stable_and_forbids_extra_fields() -> None:
    first, second = make_tool().schema_json(), make_tool().schema_json()

    assert first == second
    schema = json.loads(first)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["text"]
    assert first == json.dumps(schema, sort_keys=True)


def test_run_truncates_long_output_with_hint() -> None:
    result = make_tool().run({"text": "x", "times": 10_000}, 300)

    assert len(result.output.encode()) <= 300
    assert "send less text" in result.output


def test_tool_error_goes_to_the_model_and_is_truncated() -> None:
    def fail(args: EchoArgs) -> str:
        raise ToolError("bad " * 1000)

    result = Tool("echo", "d", EchoArgs, fail).run({"text": "a"}, 300)

    assert not result.ok
    assert result.output.startswith("bad ")
    assert len(result.output.encode()) <= 300


def test_os_error_is_reported_without_traceback() -> None:
    def fail(args: EchoArgs) -> str:
        raise PermissionError(13, "Permission denied", "locked.txt")

    result = Tool("echo", "d", EchoArgs, fail).run({"text": "a"}, 300)

    assert result == ToolResult("PermissionError: Permission denied: locked.txt", ok=False)


def test_unexpected_exception_is_logged_and_does_not_escape(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(args: EchoArgs) -> str:
        raise RuntimeError("boom")

    with caplog.at_level(logging.ERROR):
        result = Tool("echo", "d", EchoArgs, fail).run({"text": "a"}, 300)

    assert not result.ok
    assert "internal error" in result.output
    assert "RuntimeError: boom" in result.output
    assert "Traceback" not in result.output
    assert "Traceback" in caplog.text
