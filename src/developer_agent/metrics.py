"""Write what a run cost and did to a JSONL file.

The events and fields match scripts/bench_baseline.py, so that one report reads
both agents. Only sizes and names are recorded: no prompts, tool arguments or tool
output, which could contain secrets or file contents.
"""

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TextIO

from developer_agent.events import (
    CompactionEvent,
    Event,
    LLMCallEvent,
    RunFinishedEvent,
    ToolCallEvent,
)
from developer_agent.settings import HarnessSettings
from developer_agent.types import ToolSpec

# Names come from the model, so their length is limited
MAX_NAME_CHARS = 100
MAX_DETAIL_CHARS = 500


class MetricsLog:
    def __init__(self, stream: TextIO, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._stream = stream
        self._clock = clock
        self._started = clock()
        self._tool_calls = 0
        self._tool_errors = 0

    def run_start(
        self, config: str, compaction: bool, task: str, settings: HarnessSettings
    ) -> None:
        self._write(
            {
                "event": "run_start",
                "config": config,
                "compaction": compaction,
                "task_sha256": hashlib.sha256(task.encode(errors="replace")).hexdigest(),
                "max_steps": settings.max_steps,
                "context_window": settings.context_window,
                "max_cost_usd": settings.max_cost_usd,
            }
        )

    def first_request(self, system_prompt: str, tools: Sequence[ToolSpec]) -> None:
        """Size of the part that every request repeats."""
        system = [{"role": "system", "content": system_prompt}]
        self._write(
            {
                "event": "first_request",
                "system_bytes": len(json.dumps(system, ensure_ascii=False).encode()),
                "tools_bytes": len(json.dumps(list(tools), ensure_ascii=False).encode()),
            }
        )

    def on_event(self, event: Event) -> None:
        match event:
            case LLMCallEvent(step, response, cost, duration, kind):
                usage = response.usage
                self._write(
                    {
                        "event": "llm_call",
                        "kind": kind,
                        "step": step,
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "cached_tokens": usage.cached_tokens,
                        "reasoning_tokens": usage.reasoning_tokens,
                        "cost_usd": cost,
                        "duration_s": round(duration, 3),
                        "finish_reason": response.finish_reason[:MAX_NAME_CHARS],
                        "tool_calls": len(response.tool_calls),
                    }
                )
            case ToolCallEvent(step, call, result):
                self._tool_calls += 1
                self._tool_errors += not result.ok
                self._write(
                    {
                        "event": "tool_call",
                        "step": step,
                        "name": call.name[:MAX_NAME_CHARS],
                        "target": _target(call.name, call.arguments),
                        "ok": result.ok,
                        "output_bytes": len(result.output.encode(errors="replace")),
                    }
                )
            case CompactionEvent(step, stage, before, after, cost, problem):
                self._write(
                    {
                        "event": "compaction",
                        "step": step,
                        "stage": stage,
                        "before_tokens": before,
                        "after_tokens": after,
                        "summary_cost_usd": cost,
                        "problem": problem[:MAX_DETAIL_CHARS] if problem else None,
                    }
                )
            case RunFinishedEvent(result):
                self._write(
                    {
                        "event": "run_end",
                        "status": result.status,
                        "reason": result.reason,
                        "detail": result.detail[:MAX_DETAIL_CHARS] if result.detail else None,
                        "steps": result.steps,
                        "tool_calls": self._tool_calls,
                        "tool_errors": self._tool_errors,
                        "cost_usd": result.cost_usd,
                        "duration_s": round(self._clock() - self._started, 3),
                    }
                )

    def _write(self, record: Mapping[str, Any]) -> None:
        # Flush each line: an interrupted run keeps what happened so far
        self._stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._stream.flush()


def _target(name: str, arguments: str) -> str | None:
    """The skill or tool that `load` and `use_tool` refer to."""
    if name not in ("load", "use_tool"):
        return None
    try:
        target = json.loads(arguments)["name"]
    except ValueError, KeyError, TypeError, RecursionError:
        return None
    return target[:MAX_NAME_CHARS] if isinstance(target, str) else None
