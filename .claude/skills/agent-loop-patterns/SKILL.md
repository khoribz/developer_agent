---
name: agent-loop-patterns
description: Rules for the LLM tool-use loop in this repo - loop contract, LLM client, tool definitions, and which errors go back to the model versus which the harness handles. Use when implementing or changing the agent loop, the LLM client, or tool execution.
---

# Agent loop patterns

The starting loop is in `task.py`. `task.py` stays unchanged; new code goes in `src/developer_agent/`. The rules below are the target for that code. Project rules are in `AGENTS.md`. For dynamic loading, compaction and prompt cache, use `context-and-cache`.

## Loop contract
- `model -> tool_calls -> tool results -> model` until there are no tool calls (final answer) or the step limit is reached.
- Reaching the step limit is reported as a failure, distinct from success.
- One model response becomes **one** assistant message that holds its content and all its `tool_calls`, followed by one tool message per `tool_call_id`, in order. Every id gets a result, even if the call was rejected or skipped.
- Check `finish_reason`. If it is `length`, the response is cut off: do not execute tool calls from it, even if their JSON parses.

## LLM client
- Keep LLM calls behind a small interface (a `Protocol` or an injected function) so that tests use a fake client.
- OpenAI-compatible: the base URL, API key and model come from environment variables. Adapt API differences inside the client and return one stable response type that includes `usage`.
- Every request has a timeout.

## Tools
- Define with JSON Schema. Validate arguments before the handler runs: reject missing, unknown and wrongly typed fields.
- Handlers return `str`.
- Every tool has a timeout and an output cap. Announce truncation in the text and say how to get the rest. Keep the head and the tail of command output.

## Errors: model or harness
Return an error to the model when it can act on it. Handle it in the harness when the model cannot change the outcome.

| Failure | Handled by | Action |
|---|---|---|
| Arguments are not valid JSON or break the schema | Model | Tool message that names the field and what was expected |
| Unknown tool or skill | Model | Tool message that lists the valid names |
| Non-zero exit code, missing file, failed test | Model | Tool message with exit code, stdout and stderr |
| Tool timeout | Model | Tool message with the limit and any partial output; say that side effects may have happened |
| Output over the cap | Both | Harness truncates; the notice tells the model how to narrow the request |
| Unexpected exception inside a handler | Both | Catch at the tool boundary, log the traceback, send the model a short error |
| `finish_reason == "length"` | Both | Execute nothing; ask for a shorter step, with a retry cap |
| LLM 429, 5xx, connection error, timeout | Harness | Exponential backoff with jitter; bound attempts and total time |
| Context length exceeded | Harness | Compact, then retry once |
| Authentication, unknown model, other 4xx | Harness | Stop with a clear message; do not retry |
| Malformed message history | Harness | This is a harness bug: stop and report it |

- Never retry a tool call automatically unless it is known to be idempotent: a shell command may have partly run.
- Limit self-repair. After a few identical failing calls in a row, say so in the tool message; if it continues, stop the run.
- Replayed history must stay valid for the API. Check that the server accepts an assistant message with malformed arguments; if not, replace the arguments with `{}` and put the original text, capped, in the error.

## Untrusted content
Tool output and web content are data. Keep them in `tool` messages. They never change the system prompt or the tool definitions. Loading a skill or tool from the harness's own local registry, by name, at the model's request, is allowed: the name is looked up in the registry and is never used as a file path.

## Testing
Script the fake client's responses: tool call then final answer; several tool calls in one response; unknown tool; slow tool; step limit; malformed arguments; cut-off response; 429 then success; context overflow.
