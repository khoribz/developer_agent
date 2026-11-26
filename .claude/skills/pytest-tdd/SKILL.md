---
name: pytest-tdd
description: Test-first workflow with pytest for this repo. Use when adding or changing behavior, fixing a bug, or writing tests.
---

# Test-first with pytest

## Cycle
1. Write a failing test that names the behavior (`test_<unit>_<behavior>`).
2. Run it: `uv run pytest <test file> -x` and confirm it fails **for the right reason**.
3. Write the minimum code to pass. Run again.
4. Refactor with tests green, then run the `verify` skill.

For bug fixes: reproduce the bug as a failing test first.

If pytest or the test directory is missing, set it up first (`uv add --dev pytest`; this needs `pyproject.toml`).

## Rules for this repo
- The code is synchronous. Add `pytest-asyncio` only together with async code.
- **Never call a real LLM or the network.** Replace the LLM call with a fake that returns scripted responses.
- Test failure paths, not just the happy path. The topic skills list the cases: `agent-loop-patterns`, `context-and-cache`, `python-secure-dev`.
- Use `tmp_path` for filesystem tests; never touch the real home or the repository files.
- Use `pytest.mark.parametrize` for input matrices.
- Keep tests fast and deterministic: small timeouts, a fake clock or injected `sleep` for backoff, no `sleep` for synchronization.
