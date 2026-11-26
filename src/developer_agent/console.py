"""Human-readable progress of a run."""

from developer_agent.events import (
    CompactionEvent,
    Event,
    LLMCallEvent,
    RunFinishedEvent,
    ToolCallEvent,
)

MAX_ARGUMENT_CHARS = 200


def printable(text: str) -> str:
    """Drop control characters: model text must not send escape codes to the terminal."""
    return "".join(char for char in text if char.isprintable() or char in "\n\t")


def describe(event: Event) -> str:
    match event:
        case LLMCallEvent(step, response, cost, duration, kind):
            usage = response.usage
            return (
                f"step {step} ({kind}): {printable(response.finish_reason)}, "
                f"prompt {usage.prompt_tokens} (cached {usage.cached_tokens}), "
                f"completion {usage.completion_tokens}, ${cost:.6f}, {duration:.1f} s"
            )
        case ToolCallEvent(_, call, result):
            status = "ok" if result.ok else "FAILED"
            return f"  {printable(call.name)} {call.arguments[:MAX_ARGUMENT_CHARS]!r}: {status}"
        case CompactionEvent(_, stage, before, after, cost, problem):
            note = f", {printable(problem)}" if problem else ""
            return f"  compaction: {stage}, about {before} -> {after} tokens, ${cost:.6f}{note}"
        case RunFinishedEvent(result):
            return (
                f"result: {result.status}, reason {result.reason}, {result.steps} steps, "
                f"${result.cost_usd:.6f}\n{printable(result.detail or result.answer or '')}"
            )
