# AGENTS.md

Rules for coding agents working in this repository.

## Project

A coding-agent harness: an LLM tool-use loop. The starting point is `task.py`;
the task statement is in `TASK.md` (in Russian). Goals:

1. Dynamic loading of skills and tools, so that the system prompt does not carry
   every tool description at once.
2. Context compaction when the context window overflows.
3. Before/after measurements of token usage and task success on a long
   multi-step task.

Both mechanisms must keep the prompt cache usable: do not rewrite the message
prefix on every step.

## Layout

- `task.py` is the original agent. **Do not change it**: no refactoring, fixes or
  formatting. The only allowed change is safe loading of `.env`, which is done.
  Ruff skips this file.
- New code goes in `src/developer_agent/`. Tests go in `tests/`, helper scripts
  in `scripts/`.
- To change the agent's behavior, write the new version in `src/`. The rules
  below apply to that code, not to `task.py`.

## Python and uv

- Python **3.14**. Set `requires-python = ">=3.14"` and keep `.python-version` at `3.14`.
- Use **uv** for everything. Do not call `pip`, `poetry` or a bare `python`.
  - Install: `uv sync`
  - Run: `uv run <command>`
  - Add a dependency: `uv add <package>`; for development only: `uv add --dev <package>`
- `pyproject.toml` is the single source of configuration. Commit `uv.lock` and
  never edit it by hand.
- Prefer the standard library. Explain why each new dependency is needed.

## Code

- Add type hints to all function signatures. Use modern syntax: `list[str]`, `X | None`.
- Keep modules small, with one responsibility each.
- Put a timeout on every network and subprocess call, and a size limit on tool output.
- Tool errors that the model can fix go back to it as tool messages. They must
  not crash the loop.
- Catch narrow exceptions. A broad `except` is allowed only at a boundary, and it
  must report the error.

## Ruff

Ruff is both the linter and the formatter. Before finishing a change, run:

```bash
uv run ruff format .
uv run ruff check .
```

Fix the cause of a finding. Add `# noqa` only with a specific rule code and a
reason.

## mypy and pre-commit

- mypy runs in strict mode on `src/`, `scripts/` and `tests/`: `uv run mypy`.
  `task.py` is not type-checked.
- Fix the cause of a type error. Add `# type: ignore` only with a specific error
  code and a reason.
- pre-commit hooks run in CI. Do not install them as a local git hook: on Apple
  Silicon with an x86_64 git, Python starts as x86_64 and mypy fails to load.
- To run the hooks by hand: `uv run pre-commit run --all-files`.

## Tests

- Run with `uv run pytest`.
- Add tests for new behavior and for failure paths.
- Tests must not call a real LLM or use the network; use a fake LLM client.

## GitHub CI

- Workflows live in `.github/workflows/`.
- CI runs on every pull request and on pushes to `main`:
  1. `uv sync --locked`
  2. `uv run ruff format --check .`
  3. `uv run ruff check .`
  4. `uv run mypy`
  5. `uv run pytest`
  6. `uv run pre-commit run --all-files`
- Set up uv with `astral-sh/setup-uv`.
- CI needs no LLM API keys.
- Do not disable or weaken a check to make CI pass.

## Secrets and logs

- Get the LLM URL, API key and model name with
  `developer_agent.config.load_llm_settings`. It reads environment variables and
  `.env`. Never hardcode or print these values.
- Do not put secrets from `.env` into `os.environ`: commands run by the agent
  would inherit them. Do not read or print `.env`. `.env.example` lists the keys.
- Never commit `.env` or raw `*.jsonl` session logs.
- Export session logs with `uv run python scripts/export_session_log.py`, then
  review the result by hand before committing it.

## Working agreement

- Commit or push only when the user asks.
- Do not add `Co-Authored-By` trailers to commit messages.
- Report real results. Say which checks you ran and which you did not.
- Report measurements only from actual runs; never estimate or invent them.
- Parts of this setup (`pyproject.toml`, tests, CI) may not exist yet. Check
  before relying on them.
