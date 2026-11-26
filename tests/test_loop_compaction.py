import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from developer_agent.events import CompactionEvent, Event, LLMCallEvent
from developer_agent.llm import ContextOverflowError
from developer_agent.loop import AgentLoop
from developer_agent.settings import HarnessSettings, ModelPrice
from developer_agent.tools.base import Tool, ToolArgs
from developer_agent.tools.registry import ToolRegistry
from developer_agent.toolset import build_toolset
from developer_agent.types import LLMResponse, Message, RunResult, Usage
from fakes import FakeClient, call, reply

PRICE = ModelPrice(input=1.0, cached_input=0.5, output=1.0)
SMALL = {
    "context_window": 4000,
    "low_ratio": 0.5,
    "tail_tokens": 800,
    "response_reserve_tokens": 200,
}


class Args(ToolArgs):
    size: int


def big(number: int, size: int = 2400, prompt: int = 100) -> LLMResponse:
    """A step whose tool result adds about size/3 tokens."""
    arguments = json.dumps({"size": size + number})
    return reply(
        None,
        call("big", arguments),
        usage=Usage(prompt_tokens=prompt, completion_tokens=10),
    )


class Harness:
    def __init__(
        self,
        *script: LLMResponse | Exception,
        compaction: bool = True,
        **settings: float,
    ) -> None:
        self.client = FakeClient(*script)
        self.settings = HarnessSettings.model_validate(SMALL | settings)
        self.events: list[Event] = []
        self.rewrites: list[list[Message]] = []
        self.compaction = compaction

    def run(self, task: str = "the task") -> RunResult:
        registry = ToolRegistry(
            [Tool("big", "d", Args, lambda args: "z" * args.size)], max_output_bytes=8192
        )
        loop = AgentLoop(
            self.client,
            registry,
            self.settings,
            PRICE,
            on_event=self.events.append,
            compaction=self.compaction,
            on_rewrite=self.rewritten,
        )
        return loop.run("system rules", task)

    def rewritten(self, messages: Sequence[Message]) -> None:
        # Returns None: nothing to tell the model
        self.rewrites.append(list(messages))

    @property
    def compactions(self) -> list[CompactionEvent]:
        return [event for event in self.events if isinstance(event, CompactionEvent)]


def test_no_compaction_below_the_threshold() -> None:
    harness = Harness(big(1, size=600, prompt=500), reply("done"))

    assert harness.run().status == "completed"
    assert harness.compactions == []


def test_compaction_starts_at_the_threshold_from_reported_usage() -> None:
    # 2900 reported + 10 completion + the result + 200 reserve passes high = 3000
    harness = Harness(big(1), big(2, prompt=2900), reply("done"))

    harness.run()

    [event] = harness.compactions
    assert event.step == 3
    assert event.before_tokens >= 3000


def test_trim_compaction_rewrites_history_once() -> None:
    harness = Harness(big(1), big(2), big(3, prompt=2000), big(4, size=100), reply("done"))

    result = harness.run()

    assert result.status == "completed"
    [event] = harness.compactions
    assert event.stage == "trim"
    assert event.after_tokens <= 2000
    requests = harness.client.requests
    broken = [
        index
        for index, (previous, current) in enumerate(zip(requests, requests[1:], strict=False))
        if json.dumps(current.messages[: len(previous.messages)]) != json.dumps(previous.messages)
    ]
    # Only the request that follows the compaction rewrites the prefix
    assert len(broken) == 1
    for request in requests:
        assert request.tools == requests[0].tools
        assert request.messages[:2] == requests[0].messages[:2]
    assert harness.rewrites == [requests[broken[0] + 1].messages]


def summary_script() -> list[LLMResponse]:
    # The last step reports a prompt near the threshold, as a server would by then
    steps = [
        reply("t" * 1500, call("big", '{"size": 1}'), usage=Usage(prompt, 10))
        for prompt in (100, 100, 100, 100, 2900)
    ]
    # Five long assistant messages: trimming outputs cannot help
    summary = reply("SUMMARY", usage=Usage(prompt_tokens=3000, completion_tokens=100))
    return [*steps, summary, reply("done")]


def test_summary_call_is_paid_for_but_is_not_a_step() -> None:
    harness = Harness(*summary_script())

    result = harness.run()

    assert result.status == "completed"
    assert result.steps == 6
    assert result.cost_usd == pytest.approx((5 * 110 + 2910 + 3100) / 1_000_000)
    calls = [event for event in harness.events if isinstance(event, LLMCallEvent)]
    assert [event.kind for event in calls] == ["step"] * 5 + ["summary", "step"]
    [event] = harness.compactions
    assert event.stage == "summary"
    assert event.summary_cost_usd == pytest.approx(0.0031)


def test_cost_limit_reached_by_the_summary_stops_the_run() -> None:
    harness = Harness(*summary_script(), max_cost_usd=0.004)

    result = harness.run()

    assert (result.status, result.reason, result.steps) == ("failed", "budget_exceeded", 5)


def test_usage_baseline_is_reset_after_compaction() -> None:
    harness = Harness(big(1), big(2), big(3, prompt=2900), big(4, size=10), reply("done"))

    harness.run()

    assert len(harness.compactions) == 1


def test_server_overflow_compacts_and_retries_once() -> None:
    overflow = ContextOverflowError("context_length_exceeded")
    harness = Harness(big(1), big(2), overflow, reply("done"))

    result = harness.run()

    assert result.status == "completed"
    assert result.steps == 3
    assert len(harness.compactions) == 1
    failed, retried = harness.client.requests[2:4]
    assert len(json.dumps(retried.messages)) < len(json.dumps(failed.messages))


def test_second_server_overflow_stops_the_run() -> None:
    overflow = ContextOverflowError("context_length_exceeded")
    harness = Harness(big(1), big(2), overflow, overflow)

    result = harness.run()

    assert (result.status, result.reason) == ("failed", "context_overflow")
    assert len(harness.client.requests) == 4


def test_context_that_cannot_fit_stops_without_a_request() -> None:
    harness = Harness()

    result = harness.run("x" * 20_000)

    assert (result.status, result.reason, result.steps) == ("failed", "context_overflow", 0)
    assert harness.client.requests == []
    assert [event.stage for event in harness.compactions] == ["failed"]


def test_without_compaction_the_window_is_still_enforced() -> None:
    harness = Harness(big(1, size=6000), big(2, size=6000, prompt=2500), compaction=False)

    result = harness.run()

    assert (result.status, result.reason, result.steps) == ("failed", "context_overflow", 2)
    assert harness.compactions == []
    assert "window" in (result.detail or "")


def test_without_compaction_a_server_overflow_is_not_retried() -> None:
    harness = Harness(ContextOverflowError("too long"), compaction=False)

    result = harness.run()

    assert (result.reason, result.detail, result.steps) == ("context_overflow", "too long", 1)
    assert len(harness.client.requests) == 1


def test_loader_forgets_what_compaction_removed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a\n")
    settings = HarnessSettings.model_validate(
        SMALL | {"context_window": 5000, "max_tool_output_bytes": 8192}
    )
    toolset = build_toolset(tmp_path, settings, "full")
    assert toolset.loader is not None
    filler = [
        reply("t" * 1800, call("bash", '{"command": "true"}'), usage=Usage(prompt, 10))
        for prompt in (100, 100, 100, 100, 3900)
    ]
    use = call("use_tool", '{"name": "read_file", "arguments": {"path": "a.txt"}}', "use")
    client = FakeClient(
        reply(None, call("load", '{"name": "read_file"}'), usage=Usage(100, 10)),
        *filler,
        reply("SUMMARY", usage=Usage(100, 10)),
        reply(None, use, usage=Usage(100, 10)),
        reply("done", usage=Usage(100, 10)),
    )
    events: list[Event] = []
    loop = AgentLoop(
        client,
        toolset.registry,
        settings,
        PRICE,
        on_event=events.append,
        on_rewrite=toolset.loader.sync,
    )

    assert loop.run(toolset.system_prompt, "task").status == "completed"

    assert [e.stage for e in events if isinstance(e, CompactionEvent)] == ["summary"]
    # The first request after compaction already says what has to be loaded again
    notice = client.requests[-2].messages[-1]
    assert notice["role"] == "user"
    assert "read_file" in notice["content"]
    assert client.requests[-1].messages[: len(client.requests[-2].messages)] == (
        client.requests[-2].messages
    )
    answer = client.requests[-1].messages[-1]
    assert answer["tool_call_id"] == "use"
    assert 'load("read_file")' in answer["content"]
