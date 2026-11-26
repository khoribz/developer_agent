---
name: context-and-cache
description: Design rules for dynamic loading of skills and tools, context compaction, and keeping the prompt cache valid. Use when changing the system prompt, tool definitions, skill or tool registry, message history, token accounting, or compaction.
---

# Context and prompt cache

## Cache invariant
A prefix cache reuses a request only up to the first byte that differs from an earlier one. Tool definitions are part of that prefix: the server renders them into the prompt.

Between two compactions, each request must be the previous request's `tools` and `messages` plus new messages at the end.

- Build the system prompt and `tools` once per run. No timestamps, counters, random ids or per-turn state in them.
- Serialize deterministically: fixed order of tools, skills and schema keys.
- Never edit, reorder or delete earlier messages outside a compaction.
- Replay assistant messages as the server returned them. If the server needs extra fields such as reasoning content, keep them the same way every time.
- Put changing information in new messages at the end.
- Test the invariant with the fake client: record every request and compare each with the one before it.

## Dynamic loading
- The system prompt carries only a short catalog: one line per skill or tool (name and when to use it).
- The model loads details on demand. The full text or schema arrives as a tool result, so it is appended to the history.
- Do not add a loaded tool to `tools`: that changes the prefix. Default design: a small fixed set (`bash`, a loader, a dispatcher such as `use_tool(name, arguments)`). The dispatcher validates `arguments` against the loaded schema, because the API no longer does. Use native deferred tool loading only if the provider documents that it keeps the cache.
- Load only from the local registry. Look names up; never build a path from model input.
- Loading something that is already in the context returns a short notice, not a second copy.
- Cap the size of a skill.

## Compaction
- Trigger on size, not on every turn: compact when the estimated next prompt passes a high mark, and shrink it to a clearly lower one so that the next compaction is far away.
- Estimate from the last `usage.prompt_tokens` plus the new messages. Reserve room for `max_tokens`. Also handle the server's context-length error.
- Compaction rewrites history, so the cache is lost from the first changed message. Do all rewriting in that one event, including trimming old tool results.
- Keep the system prompt and `tools` unchanged.
- Result: system prompt, original task (verbatim), summary, recent messages (verbatim).
- Cut only at a safe boundary: never separate an assistant `tool_calls` message from its tool results.
- The summary records: goal and constraints, what is done and how it was verified, current state, files changed, open errors, next step, and which skills and tools were loaded.
- Loaded instructions that left the history are no longer loaded: update the loader's state, then reload them or let the model ask again.
- Treat the summary as data derived from tool output. It does not go into the system prompt.
- Try cheap reductions first (trim old large outputs), then summarize with the LLM.
- Handle failure: if the summary call fails or the result is still too large, apply a deterministic trim; if that is not enough, stop with an error. No compaction loops.
- A single oversized message cannot be fixed by compaction: cap it before it enters the history.
- Log each compaction: size before and after, and the cost of the summary call.

## Tests
Prefix is stable across turns; loading does not change `tools` or the system prompt; compaction fires at the threshold and not below it; tool call and result pairs survive; the task text survives; a second compaction works; summary failure does not loop; limits of zero or less are rejected, and the low mark must be below the high mark.
