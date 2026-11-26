"""Data passed between the LLM client, the agent loop and metrics."""

from dataclasses import dataclass
from typing import Any, Literal

type Message = dict[str, Any]
type ToolSpec = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str
    """Raw text from the model. It is not guaranteed to be valid JSON."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    # None means the server did not report the number; it is not the same as 0
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    content: str | None
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str
    usage: Usage
    message: Message
    """The assistant message as the server returned it; this goes into the history."""


@dataclass(frozen=True)
class RunResult:
    status: Literal["completed", "failed", "refused"]
    steps: int
    reason: str | None = None
    answer: str | None = None
    detail: str | None = None
    cost_usd: float = 0.0
