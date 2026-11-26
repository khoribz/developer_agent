"""What the agent loop reports to the console and to metrics."""

from dataclasses import dataclass
from typing import Literal

from developer_agent.compaction import Stage
from developer_agent.tools.base import ToolResult
from developer_agent.types import LLMResponse, RunResult, ToolCall


@dataclass(frozen=True)
class LLMCallEvent:
    step: int
    response: LLMResponse
    cost_usd: float
    duration_s: float
    kind: Literal["step", "summary"] = "step"


@dataclass(frozen=True)
class ToolCallEvent:
    step: int
    call: ToolCall
    result: ToolResult


@dataclass(frozen=True)
class CompactionEvent:
    step: int
    """The step whose request caused the compaction."""
    stage: Stage
    before_tokens: int
    after_tokens: int
    summary_cost_usd: float
    problem: str | None


@dataclass(frozen=True)
class RunFinishedEvent:
    result: RunResult


type Event = LLMCallEvent | ToolCallEvent | CompactionEvent | RunFinishedEvent
