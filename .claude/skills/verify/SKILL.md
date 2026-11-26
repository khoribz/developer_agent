---
name: verify
description: Run the quality gate (uv sync, ruff format, ruff check, mypy, pytest) and report the real results. Use before claiming any task is done, or after finishing a change.
---

# Verify

1. Run the same checks as CI:
   ```bash
   uv sync --locked
   uv run ruff format --check .
   uv run ruff check .
   uv run mypy
   uv run pytest
   ```
   If the format check fails, run `uv run ruff format .` and check again.
2. If `pyproject.toml`, `uv.lock` or tests do not exist yet, say which checks could not run. A skipped check has not passed.
3. Report the actual outcome: counts of passed and failed tests, and any ruff or mypy errors, quoted from the output.
4. If something fails, fix the cause, not the check. Do not weaken lint rules, add blanket `# noqa`, or skip tests unless the user agrees.
5. Re-run until green, then summarize what changed.

Say "done" only after all checks passed in a run from this session.
