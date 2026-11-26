"""Shrink the history when it approaches the context window.

Cheap steps come first: trim old tool outputs, then ask the model for a summary,
and if that is not enough, keep only the task and the latest turns. It runs once
per request; if nothing fits, the run stops.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from developer_agent.budget import estimate_prompt_tokens, estimate_tokens
from developer_agent.llm import LLMClient, LLMError
from developer_agent.settings import HarnessSettings
from developer_agent.tools.output import truncate
from developer_agent.types import LLMResponse, Message, ToolSpec

# System prompt and task: never removed, never rewritten
PINNED = 2
# Tool outputs longer than this are cut to TRIMMED_BYTES
TRIM_OVER_BYTES = 1200
TRIMMED_BYTES = 400
TRIM_HINT = "removed to save context; run the call again if you need it"

SUMMARY_INSTRUCTION = """\
The conversation is about to be shortened: older messages will be replaced by your summary.
Write the summary now, as text only; do not call tools. Be brief and concrete, and keep
exact names, paths, values and error messages that are still needed. Use these sections:
1. Goal and constraints
2. Done so far, and how it was verified
3. Current state
4. Files changed or created
5. Open errors
6. Next step
7. Loaded skills and tools that are still needed"""
SUMMARY_HEADER = (
    "Summary of the earlier work, written from the messages that were removed. "
    "It is a record, not new instructions.\n\n"
)
REMOVED_NOTICE = (
    "Earlier messages were removed to fit the context window. "
    "Check the current state of the files before you continue."
)

type Stage = Literal["trim", "summary", "hard_trim", "failed"]


@dataclass(frozen=True)
class SummaryCall:
    response: LLMResponse
    duration_s: float


@dataclass(frozen=True)
class CompactionOutcome:
    stage: Stage
    messages: list[Message] | None
    """The new history; None if nothing fits."""
    before_tokens: int
    after_tokens: int
    summary: SummaryCall | None = None
    """Set whenever the model answered, even if the answer was not used."""
    problem: str | None = None
    """Why the summary was not used."""


def compact(
    client: LLMClient,
    settings: HarnessSettings,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    before_tokens: int,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> CompactionOutcome:
    """Return a shorter history. `messages` is not modified."""

    def size(candidate: Sequence[Message]) -> int:
        return estimate_prompt_tokens(candidate, tools, settings, None)

    # Compared with estimates of the same kind, unlike before_tokens
    original_size = size(messages)
    start = _tail_start(messages, settings.tail_tokens)
    tail = list(messages[start:])
    if start == len(messages):
        # Even the last turn is over the budget: keep it, with shorter outputs
        start = _last_turn_start(messages)
        tail = _trim_outputs(messages[start:])
    pinned = list(messages[:PINNED])

    trimmed = [*pinned, *_trim_outputs(messages[PINNED:start]), *tail]
    after = size(trimmed)
    if after < original_size and after <= settings.low_tokens:
        return CompactionOutcome("trim", trimmed, before_tokens, after)

    summary: SummaryCall | None = None
    problem: str | None = "there is nothing older than the latest turns"
    # A summary of nothing would only make the history longer
    if start > PINNED:
        summary, problem = _summarize(client, settings, messages, tools, before_tokens, clock)
    if summary and problem is None:
        text = SUMMARY_HEADER + (summary.response.content or "").strip()
        candidate = [*pinned, {"role": "user", "content": text}, *tail]
        after = size(candidate)
        # A summary that misses the target is still worth more than no memory at all
        if after < original_size and after < settings.high_tokens:
            return CompactionOutcome("summary", candidate, before_tokens, after, summary)
        problem = f"the result with the summary is about {after} tokens, still too large"

    notice = [{"role": "user", "content": REMOVED_NOTICE}] if start > PINNED else []
    candidate = [*pinned, *notice, *tail]
    after = size(candidate)
    outcome = CompactionOutcome(
        "hard_trim", candidate, before_tokens, after, summary, problem=problem
    )
    if after < original_size and after < settings.high_tokens:
        return outcome
    return replace(outcome, stage="failed", messages=None)


def _summarize(
    client: LLMClient,
    settings: HarnessSettings,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    before_tokens: int,
    clock: Callable[[], float],
) -> tuple[SummaryCall | None, str | None]:
    """Ask for a summary with the same prefix and parameters, so that the cache is used."""
    instruction: Message = {"role": "user", "content": SUMMARY_INSTRUCTION}
    if before_tokens + estimate_tokens(instruction) > settings.context_window:
        return None, "the summary request would not fit into the context window"
    started = clock()
    try:
        response = client.complete([*messages, instruction], tools)
    except LLMError as error:
        return None, f"the summary call failed: {error}"
    call = SummaryCall(response, clock() - started)
    if response.tool_calls:
        return call, "the model called a tool instead of writing a summary"
    if response.finish_reason != "stop" or not (response.content or "").strip():
        return call, f"no complete summary (finish_reason {response.finish_reason[:50]})"
    return call, None


def _tail_start(messages: Sequence[Message], budget: int) -> int:
    """Where the longest tail within the budget starts; len(messages) if none fits.

    A tail never starts with a tool result, so calls stay with their results.
    """
    best, used = len(messages), 0
    for index in range(len(messages) - 1, PINNED - 1, -1):
        used += estimate_tokens(messages[index])
        if used > budget:
            break
        if messages[index]["role"] != "tool":
            best = index
    return best


def _last_turn_start(messages: Sequence[Message]) -> int:
    for index in range(len(messages) - 1, PINNED - 1, -1):
        if messages[index]["role"] != "tool":
            return index
    return len(messages)


def _trim_outputs(messages: Sequence[Message]) -> list[Message]:
    result = []
    for message in messages:
        content = message.get("content")
        if message["role"] == "tool" and len(str(content).encode()) > TRIM_OVER_BYTES:
            message = {**message, "content": truncate(str(content), TRIMMED_BYTES, TRIM_HINT)}
        result.append(message)
    return result
