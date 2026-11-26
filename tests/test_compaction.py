import copy
import json

import pytest

from developer_agent.budget import Baseline, estimate_prompt_tokens, estimate_tokens
from developer_agent.compaction import CompactionOutcome, compact
from developer_agent.llm import ContextOverflowError, FatalLLMError, TransientLLMError
from developer_agent.settings import HarnessSettings
from developer_agent.types import LLMResponse, Message, ToolSpec
from fakes import FakeClient, call, reply

# high 3000, low 2000, tail 800
SETTINGS = HarnessSettings(
    context_window=4000, low_ratio=0.5, tail_tokens=800, response_reserve_tokens=200
)
TOOLS: list[ToolSpec] = [{"type": "function", "function": {"name": "bash"}}]
SYSTEM: Message = {"role": "system", "content": "system rules"}
TASK: Message = {"role": "user", "content": "the task, word for word"}


def turn(number: int, *, text: int = 0, output: int = 0, results: int = 1) -> list[Message]:
    """One assistant message with tool calls, followed by their results."""
    ids = [f"c{number}-{index}" for index in range(results)]
    assistant: Message = {
        "role": "assistant",
        "content": "t" * text or None,
        "tool_calls": [
            {"id": i, "type": "function", "function": {"name": "bash", "arguments": "{}"}}
            for i in ids
        ],
    }
    body = f"HEAD{number} " + "o" * output + f" TAIL{number}"
    return [assistant, *({"role": "tool", "tool_call_id": i, "content": body} for i in ids)]


def history(*turns: list[Message]) -> list[Message]:
    return [SYSTEM, TASK, *(message for item in turns for message in item)]


def run(
    messages: list[Message],
    *script: LLMResponse | Exception,
    settings: HarnessSettings = SETTINGS,
) -> tuple[CompactionOutcome, FakeClient]:
    client = FakeClient(*script)
    before = estimate_prompt_tokens(messages, TOOLS, settings, None)
    original = copy.deepcopy(messages)
    outcome = compact(client, settings, messages, TOOLS, before)
    assert messages == original, "the input must not be modified"
    return outcome, client


def assert_valid(messages: list[Message]) -> None:
    """Every call is answered right after its assistant message, and nothing else is."""
    waiting: list[str] = []
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] == waiting.pop(0)
        else:
            assert not waiting
            waiting = [item["id"] for item in message.get("tool_calls") or []]
    assert not waiting


def result_messages(outcome: CompactionOutcome) -> list[Message]:
    assert outcome.messages is not None
    assert outcome.messages[:2] == [SYSTEM, TASK]
    assert_valid(outcome.messages)
    return outcome.messages


def test_estimate_counts_bytes_with_a_margin() -> None:
    assert estimate_tokens("x" * 300) == pytest.approx(101, abs=1)
    assert estimate_tokens("я" * 300) > estimate_tokens("x" * 300)


def test_estimate_without_usage_counts_everything_and_the_reserve() -> None:
    messages = history(turn(1))

    expected = estimate_tokens(TOOLS) + sum(map(estimate_tokens, messages)) + 200

    assert estimate_prompt_tokens(messages, TOOLS, SETTINGS, None) == expected


def test_estimate_with_usage_adds_only_new_messages() -> None:
    messages = history(turn(1), turn(2))

    estimate = estimate_prompt_tokens(messages, TOOLS, SETTINGS, Baseline(1000, 5))

    assert estimate == 1000 + estimate_tokens(messages[-1]) + 200


def test_trimming_old_outputs_is_enough_without_a_llm_call() -> None:
    messages = history(turn(1, output=4000), turn(2, output=4000), turn(3, output=100))

    outcome, client = run(messages)

    assert outcome.stage == "trim"
    assert client.requests == []
    result = result_messages(outcome)
    assert len(result) == len(messages)
    for old in (result[3], result[5]):
        assert old["content"].startswith("HEAD")
        assert "TAIL" in old["content"]
        assert "truncated" in old["content"]
        assert len(old["content"].encode()) <= 400
    assert result[-2:] == messages[-2:]
    assert outcome.after_tokens <= SETTINGS.low_tokens < outcome.before_tokens


def long_history() -> list[Message]:
    # Long assistant texts cannot be trimmed, so the summary is needed
    return history(*(turn(number, text=1200, output=100) for number in range(1, 8)))


def test_summary_replaces_old_turns_and_keeps_the_tail() -> None:
    messages = long_history()

    outcome, client = run(messages, reply("SUMMARY OF WORK"))

    assert outcome.stage == "summary"
    result = result_messages(outcome)
    assert result[2]["role"] == "user"
    assert "SUMMARY OF WORK" in result[2]["content"]
    tail = result[3:]
    assert tail == messages[-len(tail) :]
    assert tail[0]["role"] == "assistant"
    assert sum(map(estimate_tokens, tail)) <= SETTINGS.tail_tokens
    assert outcome.after_tokens <= SETTINGS.low_tokens
    assert outcome.summary is not None
    assert outcome.summary.response.content == "SUMMARY OF WORK"


def test_summary_request_extends_the_current_history() -> None:
    messages = long_history()

    _, client = run(messages, reply("s"))

    [request] = client.requests
    assert request.tools == TOOLS
    assert json.dumps(request.messages[:-1]) == json.dumps(messages)
    instruction = request.messages[-1]
    assert instruction["role"] == "user"
    for part in ("Goal", "Done", "Files", "errors", "Next step", "do not call tools"):
        assert part.lower() in instruction["content"].lower()


@pytest.mark.parametrize(
    "answer",
    [
        FatalLLMError("HTTP 400"),
        TransientLLMError("HTTP 500"),
        ContextOverflowError("too long"),
        reply(None, call("bash")),
        reply("   "),
        reply("half a summa", finish_reason="length"),
        reply(None, finish_reason="content_filter"),
    ],
)
def test_failed_summary_falls_back_to_hard_trim_once(answer: LLMResponse | Exception) -> None:
    messages = long_history()

    outcome, client = run(messages, answer)

    assert outcome.stage == "hard_trim"
    assert outcome.problem
    assert len(client.requests) == 1
    result = result_messages(outcome)
    assert "removed" in result[2]["content"]
    assert result[3:] == messages[-len(result[3:]) :]
    assert outcome.after_tokens < SETTINGS.high_tokens


def test_summary_over_the_threshold_is_dropped() -> None:
    outcome, _ = run(long_history(), reply("s" * 9000))

    assert outcome.stage == "hard_trim"
    assert "s" * 100 not in json.dumps(result_messages(outcome))
    # The call was made and has to be paid for
    assert outcome.summary is not None


def test_summary_is_not_requested_when_it_cannot_fit_the_window() -> None:
    messages = history(*(turn(number, text=1500) for number in range(1, 12)))

    outcome, client = run(messages)

    assert client.requests == []
    assert outcome.stage == "hard_trim"


def test_fails_when_the_task_alone_does_not_fit() -> None:
    huge: Message = {"role": "user", "content": "x" * 20_000}
    messages = [SYSTEM, huge, *turn(1)]

    outcome, client = run(messages)

    assert outcome.stage == "failed"
    assert outcome.messages is None
    assert len(client.requests) == 0


def test_fails_when_there_is_nothing_to_remove() -> None:
    outcome, client = run(history(turn(1)))

    assert outcome.stage == "failed"
    assert client.requests == []


@pytest.mark.parametrize("tail_tokens", [100, 300, 500, 800, 1200])
def test_the_tail_never_splits_calls_from_results(tail_tokens: int) -> None:
    settings = SETTINGS.model_copy(update={"tail_tokens": tail_tokens})
    messages = history(
        *(turn(number, text=700, output=300, results=1 + number % 3) for number in range(1, 8))
    )

    outcome, _ = run(messages, reply("s"), settings=settings)

    result_messages(outcome)


def test_a_last_turn_larger_than_the_tail_is_kept_with_trimmed_outputs() -> None:
    messages = history(turn(1, text=3000), turn(2, text=3000), turn(3, output=1500, results=3))

    outcome, _ = run(messages, reply("s"))

    result = result_messages(outcome)
    assert result[-4] == messages[-4]
    assert all("truncated" in message["content"] for message in result[-3:])


def test_a_second_compaction_works_on_the_first_result() -> None:
    first, _ = run(long_history(), reply("FIRST SUMMARY"))
    grown = [
        *result_messages(first),
        *(m for number in range(20, 25) for m in turn(number, text=1200)),
    ]

    second, client = run(grown, reply("SECOND SUMMARY"))

    assert second.stage == "summary"
    assert "FIRST SUMMARY" in json.dumps(client.requests[0].messages)
    text = json.dumps(result_messages(second))
    assert "SECOND SUMMARY" in text
    assert "FIRST SUMMARY" not in text


def test_summary_over_the_target_but_under_the_threshold_is_kept() -> None:
    # About 1300 tokens of summary: the result misses low = 2000 and stays under high = 3000
    outcome, _ = run(long_history(), reply("s" * 4000))

    assert outcome.stage == "summary"
    assert "s" * 4000 in str(result_messages(outcome)[2]["content"])
    assert SETTINGS.low_tokens < outcome.after_tokens < SETTINGS.high_tokens
