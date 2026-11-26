---
name: python-testing
description: writing and running pytest suites
---

# Python testing with pytest

## Running
- Run the whole suite once before changing anything, to see what already fails.
- While fixing, run one file or one test: `tests/test_x.py::test_y`.
- Before finishing, run the whole suite again.

## Writing tests
- Put tests in `tests/test_<module>.py`; name them `test_<behaviour>`.
- Test behaviour through public functions, not private helpers.
- One behaviour per test. Use `pytest.mark.parametrize` for input tables.
- Cover the boundaries: empty input, a single item, the limit values and one step past them.
- Cover failures with `pytest.raises(ExpectedError, match="part of the message")`.
- Use the `tmp_path` fixture for files and `capsys` for printed output.

## Reading a failure
- Read the last lines of the traceback first: they hold the assertion and both values.
- A collection error (`ImportError`, `SyntaxError`) means that no test ran.
- Do not weaken or delete a failing test to make the suite pass. Fix the code, unless
  the specification shows that the test itself is wrong.
