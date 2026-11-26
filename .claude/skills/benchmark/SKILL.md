---
name: benchmark
description: How to measure token usage and task success before and after harness changes on a long multi-step task. Use when building the evaluation, running the baseline or new version, or reporting results.
---

# Before/after measurement

## Setup
- Keep a runnable baseline (the original behavior of `task.py`) next to the new version. Do not edit `task.py`. If the baseline needs a change to be measurable, such as recording `usage` or a timeout, do it from outside (a wrapper or a copy in `src/developer_agent/`) and list it in the report.
- Same model, sampling settings, task text, step limit, context limit and starting files for both. Each run starts from a fresh copy of the workspace.
- The task is long and multi-step: it must need several skills or tools and grow the history enough to trigger compaction. If the real window is too large, set a lower context limit in the harness, the same for both, and say so.
- Success is decided by a script (tests or assertions on the result), not by the model's own claim. Keep the checker outside the workspace the agent can edit.

## What to record, per run
- Success, and the reason for failure: step limit, context overflow, crash, wrong result.
- Steps, tool calls, tool errors, compactions, wall-clock time.
- From `usage`: prompt, completion and cached prompt tokens, for every LLM call, **including summary calls**.
- Size of the system prompt plus tool definitions on the first call.

Cached tokens are reported differently by different servers (OpenAI-style: `usage.prompt_tokens_details.cached_tokens`), and some report nothing unless configured. If the field is missing, record "not available", never 0.

## Method
- Run each version several times; report the number of runs, the success count, and the median and range. One run proves nothing about success rate.
- Alternate the versions between runs. A warm server cache can favor whichever runs later.
- Do not drop failed runs. Do not compare token totals of failed and successful runs as if they were equal: show both groups.
- Save raw per-call records and the command that produced them, so the table can be rebuilt. Follow `AGENTS.md` on logs and secrets.

## Report
A table of baseline against new version, then the model, settings and limits, then what the numbers do not show. Report only measured values. If no real LLM was available, say that the benchmark has not been run. Fake-client results test the harness; they are not measurements.
