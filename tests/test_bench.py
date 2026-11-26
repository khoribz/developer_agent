import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from bench import CONFIGS, REPO, BenchOptions, Launch, build_command, main, run_benchmark
from bench_check import Check, CheckResult


def llm_call(cost: float) -> dict[str, Any]:
    return {"event": "llm_call", "kind": "step", "cost_usd": cost}


class FakeLaunch:
    """Writes the log an agent would write, and records how it was started."""

    def __init__(self, cost: float = 0.1, exit_code: int | None = 0) -> None:
        self.cost = cost
        self.exit_code = exit_code
        self.commands: list[list[str]] = []
        self.workspaces: list[Path] = []
        self.pristine: list[bool] = []
        self.transcript = "step 1\n"

    def __call__(self, argv: Sequence[str], transcript: Path, timeout_s: float) -> int | None:
        self.commands.append(list(argv))
        workspace = Path(option(argv, "--workspace"))
        self.workspaces.append(workspace)
        self.pristine.append(not (workspace / "ledger" / "recurring.py").exists())
        # The next run must not see this
        (workspace / "ledger" / "recurring.py").write_text("# written by the agent\n")
        transcript.write_text(self.transcript)
        log = Path(option(argv, "--log"))
        entries = [llm_call(self.cost), {"event": "run_end"}]
        log.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        return self.exit_code


def option(argv: Sequence[str], name: str) -> str:
    return argv[list(argv).index(name) + 1]


def passing(workspace: Path) -> CheckResult:
    return CheckResult((Check("hidden_tests", True),))


def bench(
    tmp_path: Path,
    launch: Launch,
    *,
    runs: int = 2,
    configs: str = "ABC",
    run_limit: float = 0.5,
    total_limit: float = 10.0,
) -> list[Path]:
    options = BenchOptions(tmp_path / "out", tuple(configs), runs, run_limit, total_limit)
    return run_benchmark(options, launch=launch, check=passing, report=lambda line: None)


def records(log: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_configurations_alternate_and_every_run_gets_a_fresh_copy(tmp_path: Path) -> None:
    launch = FakeLaunch()

    logs = bench(tmp_path, launch)

    assert [log.stem for log in logs] == ["A-1", "B-1", "C-1", "A-2", "B-2", "C-2"]
    assert launch.pristine == [True] * 6
    assert len(set(launch.workspaces)) == 6
    for workspace in launch.workspaces:
        assert not workspace.is_relative_to(REPO)
        assert not workspace.exists()


def test_check_result_and_run_facts_are_appended_to_the_log(tmp_path: Path) -> None:
    [log] = bench(tmp_path, FakeLaunch(exit_code=1), runs=1, configs="C")

    meta = records(log)[-1]
    assert meta == {
        "event": "bench_run",
        "bench_config": "C",
        "run": 1,
        "exit_code": 1,
        "check_passed": True,
        "checks": [{"name": "hidden_tests", "passed": True, "detail": ""}],
        "reads_benchmark_files": False,
    }


def test_a_transcript_that_mentions_the_answers_is_flagged(tmp_path: Path) -> None:
    launch = FakeLaunch()
    launch.transcript = "bash 'cat /x/bench/reference/ledger/money.py'\n"

    [log] = bench(tmp_path, launch, runs=1, configs="C")

    assert records(log)[-1]["reads_benchmark_files"] is True


def test_the_three_configurations_get_the_same_limits_and_task() -> None:
    commands = {
        config: build_command(config, Path("/w"), Path("/l.jsonl"), Path("/t.txt"), 0.25, "TASK")
        for config in CONFIGS
    }

    for command in commands.values():
        assert option(command, "--max-cost-usd") == "0.25"
        assert option(command, "--max-steps") == "40"
        assert option(command, "--context-window") == "24000"
    assert commands["A"][1].endswith("bench_baseline.py")
    assert "TASK" not in commands["A"]  # the wrapper reads bench/task.md itself
    assert commands["B"][-1] == commands["C"][-1] == "TASK"
    assert "--no-compaction" in commands["B"]
    assert option(commands["B"], "--mode") == "eager"
    assert "--no-compaction" not in commands["C"]
    assert option(commands["C"], "--mode") == "full"


def test_total_limit_shrinks_the_last_run_and_then_stops(tmp_path: Path) -> None:
    launch = FakeLaunch(cost=0.4)

    logs = bench(tmp_path, launch, run_limit=0.5, total_limit=1.0)

    assert len(logs) == 3
    limits = [float(option(command, "--max-cost-usd")) for command in launch.commands]
    assert limits == pytest.approx([0.5, 0.5, 0.2])


def test_a_configuration_error_stops_the_benchmark(tmp_path: Path) -> None:
    launch = FakeLaunch(exit_code=2)

    with pytest.raises(RuntimeError, match="configuration"):
        bench(tmp_path, launch)

    assert len(launch.commands) == 1


def test_a_run_killed_by_the_timeout_is_recorded(tmp_path: Path) -> None:
    [log] = bench(tmp_path, FakeLaunch(exit_code=None), runs=1, configs="A")

    assert records(log)[-1]["exit_code"] is None


def test_an_agent_that_crashes_stops_the_benchmark(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []

    def crash(argv: Sequence[str], transcript: Path, timeout_s: float) -> int | None:
        calls.append(argv)
        transcript.write_text("Traceback: ModuleNotFoundError\n")
        return 1

    with pytest.raises(RuntimeError, match="crashed"):
        bench(tmp_path, crash)

    assert len(calls) == 1


def test_unknown_cost_of_a_run_without_log_counts_as_its_limit(tmp_path: Path) -> None:
    def silent(argv: Sequence[str], transcript: Path, timeout_s: float) -> int | None:
        return None

    logs = bench(tmp_path, silent, run_limit=0.5, total_limit=1.0)

    assert len(logs) == 2


def test_existing_results_are_not_overwritten(tmp_path: Path) -> None:
    bench(tmp_path, FakeLaunch(), runs=1, configs="A")

    with pytest.raises(FileExistsError):
        bench(tmp_path, FakeLaunch(), runs=1, configs="A")


@pytest.mark.parametrize(
    "argv",
    [
        [],  # the total limit has no default: the runs cost money
        ["--total-cost-usd", "0"],
        ["--total-cost-usd", "1", "--runs", "0"],
        ["--total-cost-usd", "1", "--configs", "AZ"],
    ],
)
def test_wrong_arguments_exit_with_two(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(argv)

    assert error.value.code == 2
