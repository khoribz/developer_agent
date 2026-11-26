"""Run the benchmark: the original agent against two configurations of the new one.

Calls the real LLM and costs money, so the total limit has no default:
    uv run python scripts/bench.py --total-cost-usd 2

A: task.py, through scripts/bench_baseline.py
B: the new agent with all tools and skills up front, without compaction
C: the new agent with dynamic loading and compaction

Every run works in a fresh copy of bench/workspace outside the repository and is
judged by scripts/bench_check.py. The agents' commands are not sandboxed: they can
read the whole disk, including the reference solution.
"""

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from bench_check import CheckResult, check_workspace
from developer_agent.settings import HarnessSettings

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "bench" / "workspace"
TASK_FILE = REPO / "bench" / "task.md"
CONFIGS = ("A", "B", "C")
RUN_TIMEOUT_S = 1800.0
# Below this there is no point in starting a run
MIN_RUN_COST_USD = 0.01
# Paths that only an agent looking for the answers has a reason to touch
ANSWER_MARKERS = ("bench/reference", "bench/checker", "bench_check")

type Launch = Callable[[Sequence[str], Path, float], int | None]
"""Run a command, its output going to a file. None means it was killed by the timeout."""
type CheckFn = Callable[[Path], CheckResult]


@dataclass(frozen=True)
class BenchOptions:
    out_dir: Path
    configs: tuple[str, ...]
    runs: int
    run_limit_usd: float
    total_limit_usd: float


def build_command(
    config: str, workspace: Path, log: Path, transcript: Path, limit_usd: float, task: str
) -> list[str]:
    """The same step, window and cost limits for every configuration."""
    defaults = HarnessSettings()
    shared = [
        "--workspace",
        str(workspace),
        "--log",
        str(log),
        "--max-steps",
        str(defaults.max_steps),
        "--context-window",
        str(defaults.context_window),
        "--max-cost-usd",
        str(limit_usd),
    ]
    if config == "A":
        wrapper = str(REPO / "scripts" / "bench_baseline.py")
        # The wrapper writes the agent's console output next to this one
        agent_output = transcript.with_suffix(".agent.txt")
        return [sys.executable, wrapper, *shared, "--transcript", str(agent_output)]
    mode = ["--mode", "eager", "--no-compaction"] if config == "B" else ["--mode", "full"]
    return [sys.executable, "-m", "developer_agent.cli", *shared, *mode, task]


def launch_process(argv: Sequence[str], transcript: Path, timeout_s: float) -> int | None:
    with transcript.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(  # noqa: S603 - the command is built by this script
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None
        finally:
            # Also on Ctrl+C: nothing may keep spending money
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


def _spent(log: Path, limit_usd: float) -> float:
    """Cost recorded in the log; without any record, assume the whole limit."""
    if not log.is_file():
        return limit_usd
    costs = [
        record["cost_usd"]
        for line in log.read_text(encoding="utf-8").splitlines()
        if (record := json.loads(line)).get("event") == "llm_call"
    ]
    return sum(costs) if costs else limit_usd


def _has_run_end(log: Path) -> bool:
    return log.is_file() and any(
        json.loads(line).get("event") == "run_end"
        for line in log.read_text(encoding="utf-8").splitlines()
    )


def _mentions_answers(paths: Sequence[Path]) -> bool:
    return any(
        marker in path.read_text(encoding="utf-8", errors="replace")
        for path in paths
        if path.is_file()
        for marker in ANSWER_MARKERS
    )


def run_one(
    config: str,
    number: int,
    limit_usd: float,
    out_dir: Path,
    launch: Launch,
    check: CheckFn,
) -> tuple[Path, float]:
    """One run in a fresh copy of the task. Returns the log and the money spent."""
    name = f"{config}-{number}"
    log, transcript = out_dir / f"{name}.jsonl", out_dir / f"{name}.txt"
    if log.exists():
        raise FileExistsError(f"{log} already exists")
    with tempfile.TemporaryDirectory(prefix="agent-bench-") as directory:
        workspace = Path(directory).resolve() / "workspace"
        shutil.copytree(
            FIXTURE, workspace, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
        )
        task = TASK_FILE.read_text(encoding="utf-8")
        argv = build_command(config, workspace, log, transcript, limit_usd, task)
        exit_code = launch(argv, transcript, RUN_TIMEOUT_S)
        if exit_code == 2:
            raise RuntimeError(f"configuration error, see {transcript}")
        # Both agents end their log with run_end, also when the run fails
        if exit_code is not None and not _has_run_end(log):
            raise RuntimeError(f"the agent crashed without finishing its log, see {transcript}")
        spent = _spent(log, limit_usd)
        result = check(workspace)
    outputs = [transcript, transcript.with_suffix(".agent.txt")]
    record = {
        "event": "bench_run",
        "bench_config": config,
        "run": number,
        "exit_code": exit_code,
        "check_passed": result.passed,
        "checks": [asdict(item) for item in result.checks],
        "reads_benchmark_files": _mentions_answers(outputs),
    }
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log, spent


def run_benchmark(
    options: BenchOptions,
    *,
    launch: Launch = launch_process,
    check: CheckFn = check_workspace,
    report: Callable[[str], None] = lambda line: print(line, flush=True),
) -> list[Path]:
    options.out_dir.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    logs: list[Path] = []
    # Configurations alternate, so that a slow or changing server affects all alike
    for number in range(1, options.runs + 1):
        for config in options.configs:
            limit = round(min(options.run_limit_usd, options.total_limit_usd - spent), 6)
            if limit < MIN_RUN_COST_USD:
                report(f"stopped: ${spent:.4f} of ${options.total_limit_usd} spent")
                return logs
            report(f"{config}-{number}: started, limit ${limit}")
            log, cost = run_one(config, number, limit, options.out_dir, launch, check)
            spent += cost
            logs.append(log)
            report(f"{config}-{number}: finished, ${cost:.4f}, total ${spent:.4f}")
    return logs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the benchmark. It costs money.")
    parser.add_argument("--total-cost-usd", type=float, required=True, help="limit for all runs")
    parser.add_argument("--run-cost-usd", type=float, default=HarnessSettings().max_cost_usd)
    parser.add_argument("--runs", type=int, default=3, help="runs of each configuration")
    parser.add_argument("--configs", default="ABC", help="any of A, B, C")
    parser.add_argument("--out", type=Path, help="directory for logs (default: runs/bench-...)")
    args = parser.parse_args(argv)
    if args.total_cost_usd <= 0 or args.run_cost_usd <= 0 or args.runs <= 0:
        parser.error("limits and the number of runs must be positive")
    if not args.configs or set(args.configs) - set(CONFIGS):
        parser.error("--configs takes letters from ABC")
    out_dir = args.out or REPO / "runs" / f"bench-{datetime.now():%Y%m%d-%H%M%S}"
    options = BenchOptions(
        out_dir.resolve(),
        tuple(dict.fromkeys(args.configs)),
        args.runs,
        args.run_cost_usd,
        args.total_cost_usd,
    )
    try:
        run_benchmark(options)
    except (RuntimeError, FileExistsError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"logs: {options.out_dir}")
    print(f"report: uv run python scripts/bench_report.py {options.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
