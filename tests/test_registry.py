import json

import pytest

from developer_agent.tools.base import Tool, ToolArgs
from developer_agent.tools.registry import ToolRegistry


class Args(ToolArgs):
    text: str


def tool(name: str) -> Tool[Args]:
    return Tool(name, f"about {name}", Args, lambda args: args.text)


def test_specs_keep_order_and_are_stable() -> None:
    registry = ToolRegistry([tool("b"), tool("a")], max_output_bytes=100)

    specs = registry.specs()

    assert [spec["function"]["name"] for spec in specs] == ["b", "a"]
    assert specs[0] == {
        "type": "function",
        "function": {
            "name": "b",
            "description": "about b",
            "parameters": json.loads(tool("b").schema_json()),
        },
    }
    assert json.dumps(specs) == json.dumps(registry.specs())


def test_changing_returned_specs_does_not_change_the_registry() -> None:
    registry = ToolRegistry([tool("a")], max_output_bytes=100)

    registry.specs()[0]["function"]["name"] = "changed"

    assert registry.specs()[0]["function"]["name"] == "a"


def test_run_dispatches_by_name() -> None:
    registry = ToolRegistry([tool("a")], max_output_bytes=100)

    assert registry.run("a", {"text": "x"}).output == "x"


def test_unknown_tool_lists_valid_names() -> None:
    registry = ToolRegistry([tool("a"), tool("b")], max_output_bytes=200)

    result = registry.run("../" + "z" * 1000, {})

    assert not result.ok
    assert "Available tools: a, b" in result.output
    assert len(result.output.encode()) <= 200


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="a"):
        ToolRegistry([tool("a"), tool("a")], max_output_bytes=100)
