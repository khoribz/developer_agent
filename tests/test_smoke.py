import json
from collections.abc import Sequence

import pytest

from developer_agent.settings import PRICES, HarnessSettings
from developer_agent.types import LLMResponse, Message, ToolSpec, Usage
from fakes import FakeClient, call, reply
from smoke import CODES, COMPACTION_SETTINGS, run_compaction_smoke, run_smoke

FIX = "def total(prices):\n    return sum(prices)\n"
SETTINGS = HarnessSettings(max_cost_usd=0.05, max_steps=15)
PRICE = PRICES["gpt-4o-mini"]


def write(path: str, content: str) -> str:
    arguments = {"path": path, "content": content}
    return json.dumps({"name": "write_file", "arguments": arguments})


def load_write() -> LLMResponse:
    return reply(None, call("load", '{"name": "write_file"}'))


def silent(line: str) -> None:
    pass


def test_smoke_passes_when_the_bug_is_fixed() -> None:
    client = FakeClient(
        load_write(), reply(None, call("use_tool", write("cart.py", FIX))), reply("fixed")
    )

    assert run_smoke(client, SETTINGS, PRICE, silent)


def test_smoke_fails_when_the_agent_only_claims_success() -> None:
    assert not run_smoke(FakeClient(reply("fixed")), SETTINGS, PRICE, silent)


def test_smoke_checks_with_its_own_copy_of_the_tests() -> None:
    weakened = write("test_cart.py", "def test_nothing():\n    pass\n")
    client = FakeClient(load_write(), reply(None, call("use_tool", weakened)), reply("fixed"))

    assert not run_smoke(client, SETTINGS, PRICE, silent)


class SummarizingClient(FakeClient):
    """Answers a summary request itself, whenever compaction decides to send one."""

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        if "Write the summary now" in str(messages[-1]["content"]):
            return reply("the codes read so far are kept")
        return super().complete(messages, tools)


def read_parts(prompt_of_last_read: int) -> list[LLMResponse]:
    load = reply(None, call("load", '{"name": "read_file"}'))
    reads = []
    for number, prompt in ((1, 100), (2, 100), (3, 100), (4, prompt_of_last_read)):
        arguments = {"name": "read_file", "arguments": {"path": f"part{number}.txt"}}
        reads.append(reply(None, call("use_tool", json.dumps(arguments)), usage=Usage(prompt, 10)))
    return [load, *reads]


def write_codes(codes: Sequence[int]) -> LLMResponse:
    text = " ".join(map(str, codes))
    return reply(None, call("bash", json.dumps({"command": f"echo {text} > codes.txt"})))


@pytest.mark.parametrize(
    ("last_prompt", "codes", "expected"),
    [(5800, CODES, True), (5800, CODES[:-1], False), (100, CODES, False)],
)
def test_compaction_smoke_needs_a_compaction_and_every_code(
    last_prompt: int, codes: tuple[int, ...], expected: bool
) -> None:
    client = SummarizingClient(*read_parts(last_prompt), write_codes(codes), reply("done"))

    assert run_compaction_smoke(client, COMPACTION_SETTINGS, PRICE, silent) is expected
