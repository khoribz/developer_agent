"""Message history. It only grows; compaction alone replaces it."""

import copy
from collections.abc import Sequence

from developer_agent.types import Message


class History:
    def __init__(self, system_prompt: str, task: str) -> None:
        self._messages: list[Message] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ]

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    def replace(self, messages: Sequence[Message]) -> None:
        """Used by compaction. This is the only way sent messages change."""
        self._messages = list(messages)

    def add_assistant(self, message: Message) -> None:
        self._messages.append(copy.deepcopy(message))

    def add_tool_result(self, call_id: str, content: str) -> None:
        self._messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def add_user(self, content: str) -> None:
        self._messages.append({"role": "user", "content": content})
