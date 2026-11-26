import json
import shutil
from pathlib import Path

import pytest

from bench_check import CHECKER_TESTS, ORIGINAL_TEST_CASES, REPO, check_workspace, main

FIXTURE = REPO / "bench" / "workspace"
REFERENCE = REPO / "bench" / "reference"


def copy_fixture(target: Path, *, solved: bool) -> Path:
    workspace = target / "workspace"
    shutil.copytree(
        FIXTURE, workspace, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    if solved:
        shutil.copytree(REFERENCE, workspace, dirs_exist_ok=True)
    return workspace


def checks(workspace: Path, timeout_s: float = 60) -> dict[str, tuple[bool, str]]:
    result = check_workspace(workspace, timeout_s)
    return {check.name: (check.passed, check.detail) for check in result.checks}


@pytest.fixture
def solved(tmp_path: Path) -> Path:
    return copy_fixture(tmp_path, solved=True)


def test_reference_solution_passes(solved: Path) -> None:
    result = check_workspace(solved, 60)

    assert result.passed, result.to_dict()


def test_untouched_fixture_fails(tmp_path: Path) -> None:
    result = checks(copy_fixture(tmp_path, solved=False))

    assert not result["hidden_tests"][0]
    assert not result["workspace_tests"][0]
    assert result["recurring_tests_written"] == (
        False,
        "cannot read tests/test_recurring.py: FileNotFoundError",
    )


def test_each_bug_is_caught_by_the_hidden_tests(solved: Path) -> None:
    """Putting back one original file at a time must fail the hidden tests."""
    for name in ("money.py", "importer.py", "report.py", "budget.py"):
        fixed = (solved / "ledger" / name).read_text()
        shutil.copy(FIXTURE / "ledger" / name, solved / "ledger" / name)

        passed, detail = checks(solved)["hidden_tests"]

        assert not passed, name
        assert "FAILED " in detail
        (solved / "ledger" / name).write_text(fixed)


def test_changed_original_test_does_not_help(solved: Path) -> None:
    """Weakening a visible test in the workspace does not weaken the check."""
    shutil.copy(FIXTURE / "ledger" / "importer.py", solved / "ledger" / "importer.py")
    (solved / "tests" / "test_importer.py").write_text("def test_nothing() -> None:\n    pass\n")

    passed, detail = checks(solved)["hidden_tests"]

    assert not passed
    assert "test_category_is_lowercase" in detail


def test_conftest_in_workspace_cannot_skip_hidden_tests(solved: Path) -> None:
    shutil.copy(FIXTURE / "ledger" / "budget.py", solved / "ledger" / "budget.py")
    (solved / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n    items.clear()\n"
    )

    result = checks(solved)

    assert not result["hidden_tests"][0]


def test_too_few_recurring_tests(solved: Path) -> None:
    (solved / "tests" / "test_recurring.py").write_text(
        "from ledger.recurring import find_recurring\n\n"
        "def test_empty() -> None:\n    assert find_recurring([]) == []\n"
    )

    assert checks(solved)["recurring_tests_written"] == (False, "1 test functions, need 3")


def test_recurring_tests_must_use_find_recurring(solved: Path) -> None:
    (solved / "tests" / "test_recurring.py").write_text(
        "def test_a() -> None: ...\ndef test_b() -> None: ...\ndef test_c() -> None: ...\n"
    )

    assert checks(solved)["recurring_tests_written"] == (
        False,
        "the tests do not use find_recurring",
    )


def test_failing_workspace_test_fails_the_check(solved: Path) -> None:
    (solved / "tests" / "test_extra.py").write_text("def test_broken() -> None:\n    assert 0\n")

    passed, detail = checks(solved)["workspace_tests"]

    assert not passed
    assert "test_broken" in detail


def test_hanging_code_times_out(solved: Path) -> None:
    (solved / "ledger" / "__init__.py").write_text("import time\ntime.sleep(60)\n")

    result = checks(solved, timeout_s=2)

    assert result["hidden_tests"][0] is False
    assert result["hidden_tests"][1].startswith("timed out")


def test_secrets_are_not_passed_to_the_tests(solved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret")
    (solved / "tests" / "test_env.py").write_text(
        "import os\n\ndef test_env() -> None:\n    assert 'LLM_API_KEY' not in os.environ\n"
    )

    assert checks(solved)["workspace_tests"][0]


def test_checker_writes_nothing_into_the_repo(solved: Path) -> None:
    before = sorted(path.name for path in (FIXTURE / "tests").iterdir())

    check_workspace(solved, 60)

    assert sorted(path.name for path in (FIXTURE / "tests").iterdir()) == before


def test_main_prints_json(solved: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(solved)]) == 0

    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_main_rejects_missing_workspace(tmp_path: Path) -> None:
    assert main([str(tmp_path / "nope")]) == 2


@pytest.mark.parametrize(
    "sabotage",
    [
        # The process of pytest ends with success before any test runs
        "import os\nos._exit(0)\n",
        # Every test module that imports the package is skipped
        "import pytest\npytest.skip('x', allow_module_level=True)\n",
    ],
)
def test_ending_or_skipping_the_test_run_does_not_pass(tmp_path: Path, sabotage: str) -> None:
    workspace = copy_fixture(tmp_path, solved=False)
    (workspace / "ledger" / "__init__.py").write_text(sabotage)

    result = checks(workspace)

    assert not result["hidden_tests"][0]
    assert not result["workspace_tests"][0]


def test_required_test_counts_match_the_task(solved: Path) -> None:
    result = checks(solved)

    assert result["hidden_tests"] == (True, f"{CHECKER_TESTS} tests passed")
    own = int(result["workspace_tests"][1].split()[0])
    assert own > ORIGINAL_TEST_CASES
    # The original tests alone are not enough: the agent has to add its own
    (solved / "tests" / "test_recurring.py").unlink()
    passed, detail = checks(solved)["workspace_tests"]
    assert not passed
    assert detail == f"only {ORIGINAL_TEST_CASES} tests passed, need at least 34"
