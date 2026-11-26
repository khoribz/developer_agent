"""Decide whether an agent solved the benchmark task in bench/task.md.

    uv run python scripts/bench_check.py WORKSPACE

The checker lives outside the workspace and does not trust anything in it:
the hidden tests and the original tests run with the checker's own pytest
config, so a conftest.py or pytest.ini written by the agent has no effect on
them. Prints JSON; the exit code is 0 when every check passed, 1 otherwise,
2 when the workspace does not exist.

A zero exit code of pytest is not enough: agent code imported by the tests can
end the process with it. pytest must also write a report with enough passed
tests. Code that forges the report still passes: this is not isolation.
"""

import argparse
import ast
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree

REPO = Path(__file__).resolve().parent.parent
CHECKER_DIR = REPO / "bench" / "checker"
ORIGINAL_TESTS = REPO / "bench" / "workspace" / "tests"
RECURRING_TESTS = Path("tests") / "test_recurring.py"
MIN_RECURRING_TESTS = 3
# Test cases in the hidden and the original tests, and in the original ones alone
CHECKER_TESTS = 74
ORIGINAL_TEST_CASES = 31
MAX_REPORT_BYTES = 5_000_000
DEFAULT_TIMEOUT_S = 120.0
MAX_DETAIL_CHARS = 4000
# Only what Python needs to start; the LLM settings and other secrets stay out
SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class CheckResult:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "checks": [asdict(check) for check in self.checks]}


@dataclass(frozen=True)
class _Outcome:
    returncode: int | None
    """None when the process was killed by the timeout."""
    output: str


def check_workspace(workspace: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> CheckResult:
    workspace = workspace.resolve()
    return CheckResult(
        (
            _hidden_tests(workspace, timeout_s),
            _workspace_tests(workspace, timeout_s),
            _recurring_tests_written(workspace),
        )
    )


def _hidden_tests(workspace: Path, timeout_s: float) -> Check:
    """The hidden tests and the original visible tests, against the agent's code."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rfE",
        # A missing ledger/recurring.py must not hide the results of the bug tests
        "--continue-on-collection-errors",
        "-p",
        "no:cacheprovider",
        "-c",
        str(CHECKER_DIR / "pytest.ini"),
        "--rootdir",
        str(CHECKER_DIR),
        str(CHECKER_DIR / "hidden"),
        str(ORIGINAL_TESTS),
    ]
    return _pytest_check("hidden_tests", command, CHECKER_DIR, workspace, timeout_s, CHECKER_TESTS)


def _workspace_tests(workspace: Path, timeout_s: float) -> Check:
    """The agent's own test suite, including the tests it wrote, must pass."""
    command = [sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider"]
    required = ORIGINAL_TEST_CASES + MIN_RECURRING_TESTS
    return _pytest_check("workspace_tests", command, workspace, workspace, timeout_s, required)


def _recurring_tests_written(workspace: Path) -> Check:
    name = "recurring_tests_written"
    path = workspace / RECURRING_TESTS
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, UnicodeDecodeError, SyntaxError) as error:
        return Check(name, False, f"cannot read {RECURRING_TESTS}: {type(error).__name__}")
    count = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test")
    )
    if count < MIN_RECURRING_TESTS:
        return Check(name, False, f"{count} test functions, need {MIN_RECURRING_TESTS}")
    if "find_recurring" not in source:
        return Check(name, False, "the tests do not use find_recurring")
    return Check(name, True, f"{count} test functions")


def _passed_tests(report: Path) -> int | None:
    """Passed test cases in a JUnit report, or None if there is no readable report."""
    try:
        if report.stat().st_size > MAX_REPORT_BYTES:
            return None
        # Python's expat limits entity expansion, and any parse error fails the check
        root = ElementTree.fromstring(report.read_bytes())  # noqa: S314
    except OSError, ElementTree.ParseError:
        return None
    problems = ("failure", "error", "skipped")
    return sum(all(case.find(tag) is None for tag in problems) for case in root.iter("testcase"))


def _pytest_check(
    name: str, command: list[str], cwd: Path, workspace: Path, timeout_s: float, required: int
) -> Check:
    with tempfile.TemporaryDirectory(prefix="bench-check-") as directory:
        report = Path(directory) / "report.xml"
        outcome = _run([*command, f"--junitxml={report}"], cwd, workspace, timeout_s)
        passed = _passed_tests(report)
    if outcome.returncode is None:
        return Check(name, False, f"timed out\n{outcome.output}")
    if outcome.returncode == 0:
        if passed is None:
            return Check(name, False, "pytest exited with 0 but wrote no report")
        if passed < required:
            return Check(name, False, f"only {passed} tests passed, need at least {required}")
        return Check(name, True, f"{passed} tests passed")
    failed = [
        line for line in outcome.output.splitlines() if line.startswith(("FAILED ", "ERROR "))
    ]
    detail = "\n".join(failed) if failed else outcome.output
    return Check(name, False, _tail(f"exit code {outcome.returncode}\n{detail}"))


def _run(command: list[str], cwd: Path, workspace: Path, timeout_s: float) -> _Outcome:
    """Run a command in its own process group and kill the whole group on timeout."""
    env = {key: os.environ[key] for key in SAFE_ENV_KEYS if key in os.environ}
    env |= {"PYTHONPATH": str(workspace), "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        return _Outcome(None, _tail(output))
    return _Outcome(process.returncode, output)


def _tail(text: str) -> str:
    if len(text) <= MAX_DETAIL_CHARS:
        return text
    return "…" + text[-MAX_DETAIL_CHARS:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per run")
    args = parser.parse_args(argv)
    if not args.workspace.is_dir():
        print(f"not a directory: {args.workspace}", file=sys.stderr)
        return 2
    result = check_workspace(args.workspace, args.timeout)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
