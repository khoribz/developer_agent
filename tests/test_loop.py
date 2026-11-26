import json
from typing import Any

import pytest

from developer_agent.events import Event, LLMCallEvent, RunFinishedEvent, ToolCallEvent
from developer_agent.llm import FatalLLMError, TransientLLMError
from developer_agent.loop import AgentLoop
from developer_agent.settings import HarnessSettings, ModelPrice
from developer_agent.tools.base import Tool, ToolArgs, ToolError
from developer_agent.tools.registry import ToolRegistry
from developer_agent.types import LLMResponse, Message, RunResult, Usage
from fakes import FakeClient, call, reply

# 100 prompt + 10 completion tokens cost 0.00011 dollars
PRICE = ModelPrice(input=1.0, cached_input=0.5, output=1.0)


class Args(ToolArgs):
    text: str


class Harness:
    def __init__(self, *script: LLMResponse | Exception, **settings: Any) -> None:
        self.executed: list[str] = []
        self.events: list[Event] = []
        self.client = FakeClient(*script)
        self.settings = HarnessSettings.model_validate(settings)

    def run(self) -> RunResult:
        def echo(args: Args) -> str:
            self.executed.append(args.text)
            return f"echo: {args.text}"

        def fail(args: Args) -> str:
            self.executed.append(args.text)
            raise ToolError(f"failed: {args.text}")

        registry = ToolRegistry(
            [Tool("echo", "d", Args, echo), Tool("fail", "d", Args, fail)], max_output_bytes=2000
        )
        loop = AgentLoop(self.client, registry, self.settings, PRICE, on_event=self.events.append)
        return loop.run("system rules", "the task")

    @property
    def last_messages(self) -> list[Message]:
        return self.client.requests[-1].messages


def args(text: str) -> str:
    return json.dumps({"text": text})


def tool_messages(messages: list[Message]) -> list[tuple[str, str]]:
    return [(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"]


def test_tool_call_then_final_answer() -> None:
    first = reply(None, call("echo", args("hi"), "a"))
    harness = Harness(first, reply("all done"))

    result = harness.run()

    assert result.status == "completed"
    assert result.answer == "all done"
    assert result.steps == 2
    assert result.cost_usd == pytest.approx(0.00022)
    assert harness.client.requests[0].messages == [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "the task"},
    ]
    assert harness.last_messages[2:] == [
        first.message,
        {"role": "tool", "tool_call_id": "a", "content": "echo: hi"},
    ]


def test_several_calls_make_one_assistant_message_and_ordered_results() -> None:
    first = reply(
        "working", call("echo", args("1"), "a"), call("nope", "{}", "b"), call("echo", "{}", "c")
    )
    harness = Harness(first, reply("done"))

    harness.run()

    messages = harness.last_messages
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "tool"]
    a, b, c = tool_messages(messages)
    assert a == ("a", "echo: 1")
    assert b[0] == "b"
    assert "Available tools: echo, fail" in b[1]
    assert c[0] == "c"
    assert "text: Field required" in c[1]


def test_each_request_extends_the_previous_one() -> None:
    harness = Harness(
        reply(None, call("echo", args("1"))),
        reply(None, call("fail", "{bad")),
        reply("cut", finish_reason="length"),
        reply("done"),
    )

    harness.run()

    requests = harness.client.requests
    for previous, current in zip(requests, requests[1:], strict=False):
        assert json.dumps(current.tools) == json.dumps(previous.tools)
        prefix = current.messages[: len(previous.messages)]
        assert json.dumps(prefix) == json.dumps(previous.messages)


@pytest.mark.parametrize("raw", ["{bad", "", "[1]", '"text"', "[" * 100_000])
def test_malformed_arguments_are_not_executed_or_replayed(raw: str) -> None:
    first = reply(None, call("echo", raw, "a"))
    harness = Harness(first, reply("done"))

    result = harness.run()

    assert result.status == "completed"
    assert harness.executed == []
    assistant = harness.last_messages[2]
    assert assistant["tool_calls"][0]["function"]["arguments"] == "{}"
    [(_, content)] = tool_messages(harness.last_messages)
    assert "not a valid JSON object" in content
    assert raw[:100] in content
    assert len(content) < 700
    # The response object itself stays as the server sent it
    assert first.message["tool_calls"][0]["function"]["arguments"] == raw


def test_cut_off_response_executes_nothing_and_asks_for_a_shorter_step() -> None:
    cut = reply(None, call("echo", args("x"), "a"), finish_reason="length")
    harness = Harness(cut, reply("done"))

    result = harness.run()

    assert result.status == "completed"
    assert harness.executed == []
    [(call_id, content)] = tool_messages(harness.last_messages)
    assert call_id == "a"
    assert "Not executed" in content
    assert "shorter" in content


@pytest.mark.parametrize("content", ["half a sent", None])
def test_cut_off_text_is_followed_by_a_user_request(content: str | None) -> None:
    harness = Harness(reply(content, finish_reason="length"), reply("done"))

    harness.run()

    assistant, user = harness.last_messages[2:]
    assert assistant == {"role": "assistant", "content": content or ""}
    assert user["role"] == "user"
    assert "shorter" in user["content"]


def test_too_many_cut_off_responses_stop_the_run() -> None:
    script = [reply("x", finish_reason="length") for _ in range(3)]
    harness = Harness(*script, max_length_retries=2)

    result = harness.run()

    assert (result.status, result.reason, result.steps) == ("failed", "length_limit", 3)


def test_cut_off_counter_resets_after_a_normal_response() -> None:
    cut = reply("x", finish_reason="length")
    harness = Harness(
        cut, reply(None, call("echo", args("1"))), cut, reply("done"), max_length_retries=1
    )

    assert harness.run().status == "completed"


@pytest.mark.parametrize(
    "response",
    [
        reply(None, finish_reason="content_filter"),
        reply(None, call("echo", args("x")), finish_reason="content_filter"),
        reply(None, refusal="I cannot help with that"),
    ],
)
def test_refusal_stops_without_executing(response: LLMResponse) -> None:
    harness = Harness(response)

    result = harness.run()

    assert result.status == "refused"
    assert harness.executed == []


def test_tool_calls_with_stop_reason_are_executed() -> None:
    harness = Harness(reply(None, call("echo", args("1")), finish_reason="stop"), reply("done"))

    harness.run()

    assert harness.executed == ["1"]


def test_unknown_finish_reason_fails() -> None:
    result = Harness(reply("x", finish_reason="weird")).run()

    assert (result.status, result.reason) == ("failed", "unexpected_finish_reason")


def test_step_limit_is_a_failure() -> None:
    script = [reply(None, call("echo", args(str(i)))) for i in range(3)]
    harness = Harness(*script, max_steps=3)

    result = harness.run()

    assert (result.status, result.reason, result.steps) == ("failed", "step_limit", 3)
    assert len(harness.client.requests) == 3


def test_cost_limit_stops_before_the_next_request() -> None:
    script = [reply(None, call("echo", args(str(i)))) for i in range(5)]
    harness = Harness(*script, max_cost_usd=0.0002)

    result = harness.run()

    assert (result.status, result.reason, result.steps) == ("failed", "budget_exceeded", 2)
    assert result.cost_usd == pytest.approx(0.00022)
    assert len(harness.client.requests) == 2


def test_final_answer_over_the_cost_limit_is_kept() -> None:
    expensive = reply("done", usage=Usage(prompt_tokens=10_000_000, completion_tokens=1))

    assert Harness(expensive).run().status == "completed"


def test_repeated_failing_call_warns_then_stops() -> None:
    same = [reply(None, call("fail", args("x"))) for _ in range(4)]
    harness = Harness(*same, repeat_warn_after=2, repeat_stop_after=4)

    result = harness.run()

    assert (result.status, result.reason, result.steps) == ("failed", "repeated_failure", 4)
    # The last results are never sent back, so read them from the events
    outputs = [e.result.output for e in harness.events if isinstance(e, ToolCallEvent)]
    assert ["same call has failed" in output for output in outputs] == [False, True, True, True]
    assert len(harness.executed) == 4


def test_key_order_does_not_hide_a_repeated_call() -> None:
    harness = Harness(
        reply(None, call("fail", '{"text": "x", "z": 1}')),
        reply(None, call("fail", '{"z":1,"text":"x"}')),
        repeat_warn_after=1,
        repeat_stop_after=2,
    )

    assert harness.run().reason == "repeated_failure"


@pytest.mark.parametrize("between", [("echo", "ok"), ("fail", "other")])
def test_a_different_call_resets_the_repeat_counter(between: tuple[str, str]) -> None:
    failing = reply(None, call("fail", args("x")))
    harness = Harness(
        failing,
        reply(None, call(between[0], args(between[1]))),
        failing,
        reply("done"),
        repeat_warn_after=2,
        repeat_stop_after=3,
    )

    assert harness.run().status == "completed"
    assert not any("same call has failed" in c for _, c in tool_messages(harness.last_messages))


def test_successful_repeats_are_allowed() -> None:
    same = [reply(None, call("echo", args("x"))) for _ in range(3)]
    harness = Harness(*same, reply("done"), repeat_warn_after=1, repeat_stop_after=2)

    assert harness.run().status == "completed"


def test_calls_after_the_stop_decision_still_get_results() -> None:
    batch = reply(
        None,
        call("fail", args("x"), "a"),
        call("fail", args("x"), "b"),
        call("echo", args("never"), "c"),
    )
    harness = Harness(batch, repeat_warn_after=1, repeat_stop_after=2)

    result = harness.run()

    assert result.reason == "repeated_failure"
    assert harness.executed == ["x", "x"]
    results = [e for e in harness.events if isinstance(e, ToolCallEvent)]
    assert [e.call.id for e in results] == ["a", "b", "c"]
    assert "Not executed" in results[-1].result.output


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (FatalLLMError("HTTP 401"), "llm_fatal"),
        (TransientLLMError("HTTP 500"), "llm_unavailable"),
    ],
)
def test_llm_errors_end_the_run_with_a_reason(error: Exception, reason: str) -> None:
    result = Harness(error).run()

    assert (result.status, result.reason, result.detail) == ("failed", reason, str(error))


def test_events_describe_the_run() -> None:
    harness = Harness(reply(None, call("echo", args("1"))), reply("done"))

    result = harness.run()

    kinds = [type(event) for event in harness.events]
    assert kinds == [LLMCallEvent, ToolCallEvent, LLMCallEvent, RunFinishedEvent]
    assert harness.events[-1] == RunFinishedEvent(result)
    first = harness.events[0]
    assert isinstance(first, LLMCallEvent)
    assert first.step == 1
    assert first.cost_usd == pytest.approx(0.00011)
    assert first.duration_s >= 0
