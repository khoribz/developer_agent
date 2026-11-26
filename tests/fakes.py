"""A scripted LLM client for tests."""

import copy
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

from developer_agent.types import LLMResponse, Message, ToolCall, ToolSpec, Usage

_ids = itertools.count(1)


def call(name: str, arguments: str = "{}", call_id: str | None = None) -> ToolCall:
    return ToolCall(id=call_id or f"call_{next(_ids)}", name=name, arguments=arguments)


def reply(
    content: str | None = None,
    *calls: ToolCall,
    finish_reason: str | None = None,
    usage: Usage | None = None,
    refusal: str | None = None,
) -> LLMResponse:
    message: Message = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    if calls:
        message["tool_calls"] = [
            {
                "id": item.id,
                "type": "function",
                "function": {"name": item.name, "arguments": item.arguments},
            }
            for item in calls
        ]
    return LLMResponse(
        content=content,
        tool_calls=calls,
        finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
        usage=usage or Usage(prompt_tokens=100, completion_tokens=10),
        message=message,
    )


@dataclass
class Request:
    messages: list[Message]
    tools: list[ToolSpec]


class FakeClient:
    """Plays back a script and records a copy of every request."""

    def __init__(self, *script: LLMResponse | Exception) -> None:
        self.script = list(script)
        self.requests: list[Request] = []

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMResponse:
        self.requests.append(Request(copy.deepcopy(list(messages)), copy.deepcopy(list(tools))))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
