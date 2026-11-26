import json
from pathlib import Path

import pytest

from developer_agent.loop import AgentLoop
from developer_agent.settings import PRICES, HarnessSettings
from developer_agent.skills.registry import Skill, SkillRegistry
from developer_agent.tools.base import ToolResult
from developer_agent.toolset import Toolset, build_toolset
from developer_agent.types import Message
from fakes import FakeClient, call, reply

LOADABLE = ["read_file", "write_file", "edit_file", "grep", "run_tests"]


@pytest.fixture
def toolset(tmp_path: Path) -> Toolset:
    (tmp_path / "a.txt").write_text("content of a\n")
    return build_toolset(tmp_path, HarnessSettings(), "full")


def load(toolset: Toolset, name: str) -> ToolResult:
    return toolset.registry.run("load", {"name": name})


def use(toolset: Toolset, name: str, arguments: object) -> ToolResult:
    return toolset.registry.run("use_tool", {"name": name, "arguments": arguments})


def names(toolset: Toolset) -> list[str]:
    return [spec["function"]["name"] for spec in toolset.registry.specs()]


def test_full_mode_sends_only_core_tools_and_a_catalog(toolset: Toolset) -> None:
    prompt = toolset.system_prompt

    assert names(toolset) == ["bash", "load", "use_tool"]
    for name in [*LOADABLE, "debugging", "python-testing"]:
        assert f"  {name} " in prompt
    assert "additionalProperties" not in prompt
    for skill in SkillRegistry.packaged(max_bytes=4096):
        assert skill.body not in prompt


def test_full_mode_is_deterministic(tmp_path: Path) -> None:
    first = build_toolset(tmp_path, HarnessSettings(), "full")
    second = build_toolset(tmp_path, HarnessSettings(), "full")

    assert first.system_prompt == second.system_prompt
    assert json.dumps(first.registry.specs()) == json.dumps(second.registry.specs())
    assert str(tmp_path) not in first.system_prompt


def test_eager_mode_sends_every_tool_and_skill_text(tmp_path: Path) -> None:
    toolset = build_toolset(tmp_path, HarnessSettings(), "eager")

    assert names(toolset) == ["bash", *LOADABLE]
    for skill in SkillRegistry.packaged(max_bytes=4096):
        assert skill.body in toolset.system_prompt
    assert toolset.loader is None


def test_load_returns_a_skill_text(toolset: Toolset) -> None:
    skill = SkillRegistry.packaged(max_bytes=4096).get("debugging")
    assert skill is not None

    result = load(toolset, "debugging")

    assert result.ok
    assert skill.body in result.output


def test_load_returns_a_tool_schema(toolset: Toolset) -> None:
    result = load(toolset, "edit_file")

    assert result.ok
    assert 'use_tool(name="edit_file"' in result.output
    schema = json.loads(result.output.splitlines()[-1])
    assert schema["required"] == ["path", "old", "new"]


def test_second_load_does_not_repeat_the_text(toolset: Toolset) -> None:
    first = load(toolset, "edit_file")

    second = load(toolset, "edit_file")

    assert second.ok
    assert "already loaded" in second.output
    assert len(second.output) < len(first.output)


@pytest.mark.parametrize("name", ["nope", "../skills/debugging", "debugging.md", "x" * 10_000])
def test_load_of_unknown_name_lists_valid_names(toolset: Toolset, name: str) -> None:
    result = load(toolset, name)

    assert not result.ok
    assert "debugging" in result.output
    assert "read_file" in result.output
    assert len(result.output) < 600


def test_load_of_a_core_tool_says_it_is_available(toolset: Toolset) -> None:
    result = load(toolset, "bash")

    assert result.ok
    assert "directly" in result.output


def test_use_tool_runs_a_loaded_tool(toolset: Toolset) -> None:
    load(toolset, "read_file")

    assert use(toolset, "read_file", {"path": "a.txt"}) == ToolResult("1\tcontent of a", ok=True)


def test_use_tool_requires_loading_first(toolset: Toolset, tmp_path: Path) -> None:
    result = use(toolset, "write_file", {"path": "new.txt", "content": "x"})

    assert not result.ok
    assert 'load("write_file")' in result.output
    assert not (tmp_path / "new.txt").exists()


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [({}, "path: Field required"), ({"path": "a.txt", "x": 1}, "x: Extra inputs")],
)
def test_use_tool_validates_arguments(toolset: Toolset, arguments: object, expected: str) -> None:
    load(toolset, "read_file")

    result = use(toolset, "read_file", arguments)

    assert not result.ok
    assert expected in result.output


def test_use_tool_rejects_arguments_that_are_not_an_object(toolset: Toolset) -> None:
    result = use(toolset, "read_file", '{"path": "a.txt"}')

    assert not result.ok
    assert "arguments" in result.output


def test_use_tool_keeps_the_failure_of_the_inner_tool(toolset: Toolset) -> None:
    load(toolset, "read_file")

    assert not use(toolset, "read_file", {"path": "absent"}).ok


@pytest.mark.parametrize(
    ("name", "expected"),
    [("bash", "directly"), ("debugging", "skill"), ("nope", "Loadable tools: read_file")],
)
def test_use_tool_explains_names_it_cannot_call(toolset: Toolset, name: str, expected: str) -> None:
    result = use(toolset, name, {})

    assert not result.ok
    assert expected in result.output


def test_calling_a_loadable_tool_directly_points_to_use_tool(toolset: Toolset) -> None:
    result = toolset.registry.run("read_file", {"path": "a.txt"})

    assert not result.ok
    assert "use_tool" in result.output


def run_loop(toolset: Toolset, client: FakeClient) -> None:
    loop = AgentLoop(client, toolset.registry, HarnessSettings(), PRICES["gpt-4o-mini"])
    assert loop.run(toolset.system_prompt, "task").status == "completed"


def test_loading_keeps_tools_and_message_prefix_unchanged(toolset: Toolset) -> None:
    client = FakeClient(
        reply(None, call("load", '{"name": "read_file"}')),
        reply(None, call("load", '{"name": "debugging"}')),
        reply(None, call("use_tool", '{"name": "read_file", "arguments": {"path": "a.txt"}}')),
        reply("done"),
    )

    run_loop(toolset, client)

    for previous, current in zip(client.requests, client.requests[1:], strict=False):
        assert json.dumps(current.tools) == json.dumps(previous.tools)
        prefix = current.messages[: len(previous.messages)]
        assert json.dumps(prefix) == json.dumps(previous.messages)
    assert "content of a" in client.requests[-1].messages[-1]["content"]


def history_after_loading(toolset: Toolset, *loaded: str) -> list[Message]:
    calls = [call("load", json.dumps({"name": name})) for name in loaded]
    client = FakeClient(reply(None, *calls), reply("done"))
    run_loop(toolset, client)
    return client.requests[-1].messages


def test_sync_keeps_only_what_is_still_in_history(toolset: Toolset) -> None:
    messages = history_after_loading(toolset, "read_file", "edit_file")
    assert toolset.loader is not None

    # Compaction removed the second result
    toolset.loader.sync(messages[:-1])

    assert "already loaded" in load(toolset, "read_file").output
    assert "already loaded" not in load(toolset, "edit_file").output


def test_sync_treats_a_trimmed_result_as_unloaded(toolset: Toolset) -> None:
    messages = history_after_loading(toolset, "read_file")
    messages[-1] = {**messages[-1], "content": messages[-1]["content"][:40] + " [trimmed]"}
    assert toolset.loader is not None

    toolset.loader.sync(messages)

    assert not use(toolset, "read_file", {"path": "a.txt"}).ok


def test_sync_ignores_the_same_text_from_another_tool(toolset: Toolset) -> None:
    messages = history_after_loading(toolset, "read_file")
    # The same text, but produced by bash: it did not come from load
    messages[-2]["tool_calls"][0]["function"]["name"] = "bash"
    assert toolset.loader is not None

    toolset.loader.sync(messages)

    assert not use(toolset, "read_file", {"path": "a.txt"}).ok


def test_loader_rejects_text_that_the_output_limit_would_cut(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_tool_output_bytes"):
        build_toolset(tmp_path, HarnessSettings(max_tool_output_bytes=200), "full")


def test_skill_and_tool_names_must_not_collide(tmp_path: Path) -> None:
    skills = SkillRegistry([Skill("grep", "d", "b")])

    with pytest.raises(ValueError, match="grep"):
        build_toolset(tmp_path, HarnessSettings(), "full", skills=skills)


def test_sync_names_what_was_removed_so_the_model_can_load_it_again(toolset: Toolset) -> None:
    messages = history_after_loading(toolset, "read_file", "debugging", "edit_file")
    assert toolset.loader is not None

    # Only the result of the last load stays in the history
    notice = toolset.loader.sync([*messages[:3], messages[-1]])

    assert notice is not None
    assert "load" in notice
    assert "debugging, read_file" in notice
    assert "edit_file" not in notice


def test_sync_says_nothing_when_nothing_was_removed(toolset: Toolset) -> None:
    messages = history_after_loading(toolset, "read_file")
    assert toolset.loader is not None

    assert toolset.loader.sync(messages) is None


def test_sync_does_not_repeat_a_notice(toolset: Toolset) -> None:
    messages = history_after_loading(toolset, "read_file")
    assert toolset.loader is not None

    assert toolset.loader.sync(messages[:2]) is not None
    assert toolset.loader.sync(messages[:2]) is None
